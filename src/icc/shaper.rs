//! Matrix/TRC → matrix/TRC transforms on integer buffers (ICC.1:2022
//! Annex F.3 both ways), through tables built once per transform.
//!
//! The per-pixel route evaluates three tone curves, two 3 × 3 matrices
//! and three inverse tone curves. Here the tone curves are tabulated
//! per input code and the inverse curves are replaced by a search for
//! the output code among the curve's values at the code boundaries —
//! the same answer as rounding the inverse, without evaluating it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use super::curve::Curve;
use crate::mat3::{Mat3, mul3v};

/// Whether a curve never decreases over `[0, 1]`, so that its inverse
/// is a search among its values.
fn never_decreases(c: &Curve) -> bool {
    match c {
        Curve::Identity => true,
        Curve::Gamma(g) => g.is_finite() && *g > 0.0,
        Curve::Sampled(t) => t.windows(2).all(|w| w[0] <= w[1]),
        Curve::Parametric { .. } => {
            const STEPS: usize = 4096;
            let mut last = c.eval(0.0);
            (1..=STEPS).all(|k| {
                let y = c.eval(k as f64 / STEPS as f64);
                let ok = y >= last;
                last = y;
                ok
            })
        }
    }
}

/// The inverse of a tone curve as output codes `0..=max`: the code of a
/// linear value is the number of code boundaries `(k + ½) / max` whose
/// curve value does not exceed it.
#[derive(Debug)]
struct Encoder {
    /// `edges[k + 1] = curve((k + ½) / max)` for `k` in `0..max`, never
    /// decreasing, between `edges[0] = −∞` and `edges[max + 1] = +∞`:
    /// the code of `x` is the `c` with `edges[c] ≤ x < edges[c + 1]`.
    edges: Vec<f64>,
    /// `first[b]`: boundaries at or below `b / buckets`.
    first: Vec<u16>,
    buckets: f64,
    /// The curve's lowest and highest value.
    lowest: f64,
    highest: f64,
    /// The code of the highest value (Annex F.1: a flat run that ends
    /// at the end of the domain inverts to its lowest input).
    top: u16,
}

impl Encoder {
    fn new(curve: &Curve, max: usize) -> Option<Self> {
        if !never_decreases(curve) {
            return None;
        }
        let mut edges = Vec::with_capacity(max + 2);
        edges.push(f64::NEG_INFINITY);
        edges.extend((0..max).map(|k| curve.eval((k as f64 + 0.5) / max as f64)));
        let (lowest, highest) = (curve.eval(0.0), curve.eval(1.0));
        let inner = &edges[1..];
        let sane = inner.windows(2).all(|w| w[0] <= w[1])
            && inner.iter().all(|b| (lowest..=highest).contains(b))
            && lowest < highest;
        if !sane {
            return None;
        }
        edges.push(f64::INFINITY);
        // A power of two, so that `value · buckets` and `b / buckets`
        // are exact.
        let buckets = (max + 1).next_power_of_two().max(1 << 12);
        let mut first = Vec::with_capacity(buckets + 1);
        let mut at = 0usize;
        for b in 0..=buckets {
            let edge = b as f64 / buckets as f64;
            while at < max && edges[at + 1] <= edge {
                at += 1;
            }
            first.push(at as u16);
        }
        let top = (curve.eval_inverse(highest).clamp(0.0, 1.0) * max as f64).round() as u16;
        Some(Self {
            edges,
            first,
            buckets: buckets as f64,
            lowest,
            highest,
            top,
        })
    }

    /// The output code of a linear value (any `f64`, NaN included).
    #[inline]
    fn code(&self, linear: f64) -> u16 {
        // Values outside the curve's range go to its closest value.
        let x = if linear >= self.lowest {
            linear
        } else {
            self.lowest
        };
        if x >= self.highest {
            return self.top;
        }
        // `x < highest ≤ 1`, so the bucket has an upper edge. The code
        // lies in `from..=to`; guess it by the position in the bucket
        // (the curve is close to a straight line across one), then
        // settle the guess against its neighbouring boundaries.
        let at = x * self.buckets;
        let b = at as usize;
        let (from, to) = (self.first[b] as usize, self.first[b + 1] as usize);
        let mut c = from + ((at - b as f64) * (to - from) as f64) as usize;
        c += usize::from(self.edges[c + 1] <= x);
        c -= usize::from(self.edges[c] > x);
        if self.edges[c] <= x && x < self.edges[c + 1] {
            return c as u16;
        }
        // A bucket the curve bends through: search it.
        (from + self.edges[from + 1..to + 1].partition_point(|t| *t <= x)) as u16
    }
}

/// The tables for one sample depth: a decode table per source channel
/// and an encoder per destination channel (shared between channels
/// with equal curves).
#[derive(Debug)]
struct Tables {
    decode: Vec<Vec<f64>>,
    decode_of: [usize; 3],
    encode: Vec<Encoder>,
    encode_of: [usize; 3],
}

/// Index of each of three curves among the distinct ones.
fn distinct(curves: &[Curve; 3]) -> (Vec<&Curve>, [usize; 3]) {
    let mut unique: Vec<&Curve> = Vec::with_capacity(3);
    let mut of = [0; 3];
    for (c, curve) in curves.iter().enumerate() {
        of[c] = match unique.iter().position(|u| *u == curve) {
            Some(i) => i,
            None => {
                unique.push(curve);
                unique.len() - 1
            }
        };
    }
    (unique, of)
}

impl Tables {
    fn new(src: &[Curve; 3], dst: &[Curve; 3], max: usize) -> Option<Self> {
        let (enc_curves, encode_of) = distinct(dst);
        let encode = enc_curves
            .into_iter()
            .map(|c| Encoder::new(c, max))
            .collect::<Option<Vec<_>>>()?;
        let (dec_curves, decode_of) = distinct(src);
        let decode = dec_curves
            .into_iter()
            .map(|c| (0..=max).map(|k| c.eval(k as f64 / max as f64)).collect())
            .collect();
        Some(Self {
            decode,
            decode_of,
            encode,
            encode_of,
        })
    }
}

/// A matrix/TRC source into a matrix/TRC destination.
#[derive(Debug)]
pub(crate) struct Shaper {
    /// Source colorants (device linear → PCSXYZ).
    to_xyz: Mat3,
    /// ICC-absolute media-white ratios, applied in PCSXYZ.
    scale: Option<[f64; 3]>,
    /// Inverse destination colorants (PCSXYZ → device linear).
    from_xyz: Mat3,
    src: [Curve; 3],
    dst: [Curve; 3],
    /// Pixels seen so far on each integer path: the tables are built
    /// once the work is worth them.
    seen8: AtomicUsize,
    seen16: AtomicUsize,
    tables8: OnceLock<Option<Tables>>,
    tables16: OnceLock<Option<Tables>>,
}

/// Samples of an integer buffer.
pub(crate) trait Sample: Copy + Send + Sync {
    fn index(self) -> usize;
    fn from_code(code: u16) -> Self;
}

impl Sample for u8 {
    #[inline]
    fn index(self) -> usize {
        self as usize
    }
    #[inline]
    fn from_code(code: u16) -> Self {
        code as u8
    }
}

impl Sample for u16 {
    #[inline]
    fn index(self) -> usize {
        self as usize
    }
    #[inline]
    fn from_code(code: u16) -> Self {
        code
    }
}

impl Shaper {
    pub fn new(
        to_xyz: Mat3,
        src: &[Curve; 3],
        scale: Option<[f64; 3]>,
        from_xyz: Mat3,
        dst: &[Curve; 3],
    ) -> Arc<Self> {
        Arc::new(Self {
            to_xyz,
            scale,
            from_xyz,
            src: src.clone(),
            dst: dst.clone(),
            seen8: AtomicUsize::new(0),
            seen16: AtomicUsize::new(0),
            tables8: OnceLock::new(),
            tables16: OnceLock::new(),
        })
    }

    /// The tables for a buffer of `px` pixels of `max + 1` codes, or
    /// `None` while too few pixels have come by to pay for them, or
    /// when a destination curve has no inverse of this kind.
    fn tables(&self, max: usize, px: usize) -> Option<&Tables> {
        let (seen, cell, worth) = if max == 255 {
            (&self.seen8, &self.tables8, 256)
        } else {
            (&self.seen16, &self.tables16, 1 << 15)
        };
        if cell.get().is_none() {
            let total = seen.fetch_add(px, Ordering::Relaxed).saturating_add(px);
            if total < worth {
                return None;
            }
        }
        cell.get_or_init(|| Tables::new(&self.src, &self.dst, max))
            .as_ref()
    }

    /// Transform `px` RGB pixels of `max + 1` codes; `false` when the
    /// tables are not in use and the caller must take the general
    /// route.
    pub fn run<T: Sample>(&self, src: &[T], dst: &mut [T], px: usize, threads: usize) -> bool {
        let max = if size_of::<T>() == 1 { 255 } else { 65535 };
        let Some(t) = self.tables(max, px) else {
            return false;
        };
        let work = |src: &[T], dst: &mut [T]| {
            let dec = [0, 1, 2].map(|c| t.decode[t.decode_of[c]].as_slice());
            let enc = [0, 1, 2].map(|c| &t.encode[t.encode_of[c]]);
            for (s, d) in src
                .as_chunks::<3>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<3>().0)
            {
                let linear = [
                    dec[0][s[0].index()],
                    dec[1][s[1].index()],
                    dec[2][s[2].index()],
                ];
                let mut xyz = mul3v(&self.to_xyz, linear);
                if let Some(k) = &self.scale {
                    xyz = [xyz[0] * k[0], xyz[1] * k[1], xyz[2] * k[2]];
                }
                let out = mul3v(&self.from_xyz, xyz);
                d[0] = T::from_code(enc[0].code(out[0]));
                d[1] = T::from_code(enc[1].code(out[1]));
                d[2] = T::from_code(enc[2].code(out[2]));
            }
        };
        let (src, dst) = (&src[..px * 3], &mut dst[..px * 3]);
        let threads = threads.clamp(1, px.max(1));
        if threads == 1 {
            work(src, dst);
            return true;
        }
        let per = px.div_ceil(threads);
        std::thread::scope(|sc| {
            for (s, d) in src.chunks(per * 3).zip(dst.chunks_mut(per * 3)) {
                let work = &work;
                sc.spawn(move || work(s, d));
            }
        });
        true
    }
}
