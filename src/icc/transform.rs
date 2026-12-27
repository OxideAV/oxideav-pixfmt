//! Profile-to-profile colour transforms (ICC.1:2022 §6.2, §8.10, Annex F).

use super::IccError;
use super::curve::Curve;
use super::lut::{ClutInterpolation, Lut, simplex};
use super::mpe::Mpe;
use super::pcs::{self, PCS_WHITE, PcsKind};
use super::profile::{DataColorSpace, IccProfile, ProfileClass, RenderingIntent};
use super::shaper::Shaper;
use crate::mat3::{Mat3, invert3, mul3v};

/// Options for building an [`IccTransform`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct TransformOptions {
    /// Rendering intent (Table 23). Default: perceptual.
    pub intent: RenderingIntent,
    /// Worker threads for the buffer transforms (`0` and `1` both mean
    /// serial, the default). The output does not depend on it.
    pub threads: usize,
    /// How the profiles' colour lookup tables are interpolated.
    /// Default: multilinear.
    pub interpolation: ClutInterpolation,
    /// Rescale the black point of pre-version-4 perceptual tables (see
    /// [`TransformOptions::with_legacy_perceptual_black`]). Default:
    /// off.
    pub legacy_perceptual_black: bool,
    /// Map the source's black onto the destination's (see
    /// [`TransformOptions::with_black_point_compensation`]). Default:
    /// off.
    pub black_point_compensation: bool,
}

impl TransformOptions {
    /// Default options (perceptual intent).
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the rendering intent.
    pub fn with_intent(mut self, intent: RenderingIntent) -> Self {
        self.intent = intent;
        self
    }

    /// Run the buffer transforms on up to `threads` scoped threads.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Take the thread budget from an execution context.
    pub fn with_execution(self, execution: &oxideav_core::ExecutionContext) -> Self {
        self.with_threads(execution.threads)
    }

    /// Apply the black-point adjustment ICC.1:2022 §6.3.4.3 gives for
    /// perceptual transforms written before profile version 4.
    ///
    /// Version 4 perceptual tables place the black of their reference
    /// medium at the PCS value of Table 16 (PCSXYZ 0.003357, 0.003479,
    /// 0.002869 — `L*` 3.1373); earlier ones "frequently use zero".
    /// With this option, under the perceptual intent, an endpoint
    /// profile whose header version is below 4 and whose perceptual
    /// transform is a lookup table has its PCS values mapped linearly
    /// in XYZ so that zero lands on that black and the PCS white stays
    /// put (`Xp = Xt·(1 − Xb / Xi) + Xb` out of a source table, the
    /// inverse into a destination table). Two such profiles cancel
    /// out; a version 2 table meeting a version 4 one gets matching
    /// blacks. Matrix/TRC and grayTRC models are never adjusted. Off by
    /// default: the clause is advisory and a table may already use the
    /// version 4 black.
    pub fn with_legacy_perceptual_black(mut self, on: bool) -> Self {
        self.legacy_perceptual_black = on;
        self
    }

    /// Black-point compensation for the media-relative colorimetric
    /// intent: scale the connection space so that the source's black
    /// lands on the darkest colour the destination can make, instead of
    /// every source tone below the destination's black being clipped to
    /// it.
    ///
    /// The scaling is the one ICC.1:2022 §6.3.4.3 prescribes for
    /// adjusting a black point — "the white point should remain
    /// unchanged and all other values should be mapped linearly in
    /// XYZ" — with the blacks of the two profiles in place of the
    /// clause's fixed ones: per component `X′ = g·X + (1 − g)·Xw`, `Xw`
    /// the PCS white and `g = (1 − Yd) / (1 − Ys)` from the source and
    /// destination black luminances `Ys`, `Yd`.
    ///
    /// ICC.1 does not say how a profile's black is found. Here it is
    /// the luminance of what the profile returns for PCS black (PCS →
    /// device → PCS through the intent's own transforms), or, for a
    /// profile without a PCS → device transform, of the darkest corner
    /// of its device space. Blacks are taken as neutral, so greys stay
    /// grey. Matrix/TRC and grayTRC models have a zero black: between
    /// two of them nothing changes.
    ///
    /// The other intents are not affected (perceptual transforms carry
    /// their own black, §6.3.4.3 — see
    /// [`Self::with_legacy_perceptual_black`] for older profiles; the
    /// ICC-absolute white is not the PCS white). In a chain the blacks
    /// are those of the first and the last profile; a chain with a
    /// DeviceLink is not compensated. Off by default.
    pub fn with_black_point_compensation(mut self, on: bool) -> Self {
        self.black_point_compensation = on;
        self
    }

    /// Select how the profiles' integer colour lookup tables (`mft1`,
    /// `mft2`, `mAB `, `mBA `) are interpolated.
    pub fn with_interpolation(mut self, interpolation: ClutInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }
}

/// Device → PCS half of a transform.
#[derive(Clone, Debug)]
enum ToPcs {
    /// AToBx table; output decoded per the profile's PCS.
    Lut { lut: Lut, pcs: PcsKind },
    /// Annex F.3: `XYZ = M · TRC(device)`.
    Matrix { m: Mat3, curves: [Curve; 3] },
    /// Annex F.2: `connection = grayTRC(device)` scaled by the PCS white.
    Gray { curve: Curve, pcs: PcsKind },
    /// DToBx (`mpet`, §10.16): actual PCS values out (§6.3.4.2). With
    /// `absolute`, the tag is DToB3 and already ICC-absolute.
    Mpe {
        mpe: Mpe,
        pcs: PcsKind,
        absolute: bool,
    },
}

/// PCS → device half of a transform.
#[derive(Clone, Debug)]
enum FromPcs {
    Lut {
        lut: Lut,
        pcs: PcsKind,
    },
    /// Annex F.3 inverse (equations F.7–F.16).
    Matrix {
        inv: Mat3,
        curves: [Curve; 3],
    },
    /// Annex F.2 inverse (equation F.2).
    Gray {
        curve: Curve,
        pcs: PcsKind,
    },
    /// BToDx (`mpet`): actual PCS values in, unclipped device values
    /// out. With `absolute`, the tag is BToD3.
    Mpe {
        mpe: Mpe,
        pcs: PcsKind,
        absolute: bool,
    },
}

/// A colour transform from one profile's device space to another's,
/// through the PCS.
///
/// Built with [`IccTransform::new`]; the tag chosen on each side follows
/// the §8.10.2 precedence (the intent's AToBx / BToAx table, then the
/// `x = 0` table, then matrix/TRC or grayTRC), with the intent's own
/// float `DToBx` / `BToDx` (multiProcessElementsType) tag ahead of all
/// of them when it is present and evaluable. The ICC-absolute intent
/// uses DToB3 / BToD3 directly when present; otherwise it runs the
/// media-relative tables and rescales the PCS by the media white over
/// the PCS white (§6.2.3, equations 1–6).
#[derive(Clone, Debug)]
pub struct IccTransform {
    src: ToPcs,
    dst: FromPcs,
    /// A DeviceLink's DToB0 / AToB0, evaluated directly (`src` / `dst`
    /// unused).
    link: Option<Link>,
    /// Abstract / device profiles between `src` and `dst` (chains).
    mid: Vec<Mid>,
    /// The whole of a chain that contains DeviceLinks (`src`, `dst` and
    /// `mid` unused).
    steps: Vec<Step>,
    /// ICC-absolute scaling `src_wtpt / dst_wtpt`, applied in PCSXYZ.
    abs_scale: Option<[f64; 3]>,
    /// §6.3.4.3 black adjustment out of the source / into the
    /// destination (perceptual tables of pre-version-4 profiles).
    lift_src_black: bool,
    drop_dst_black: bool,
    /// Black-point compensation: per-component gain and offset in
    /// PCSXYZ, applied ahead of the destination.
    bpc: Option<([f64; 3], [f64; 3])>,
    in_ch: usize,
    out_ch: usize,
    in_space: DataColorSpace,
    out_space: DataColorSpace,
    threads: usize,
    /// Tables for the integer buffers of a plain matrix/TRC →
    /// matrix/TRC transform (shared by clones).
    shaper: Option<std::sync::Arc<Shaper>>,
}

/// A profile between the two endpoints of a chain.
#[derive(Clone, Debug)]
enum Mid {
    /// An Abstract profile (§8.8): a PCS → PCS table, the input in the
    /// header's colour space, the output in its PCS.
    Abstract {
        table: Link,
        input: PcsKind,
        output: PcsKind,
    },
    /// A device profile in the middle (e.g. a proofing target): PCS →
    /// device → PCS, with the ICC-absolute rescaling into it.
    Device {
        from: Box<FromPcs>,
        to: Box<ToPcs>,
        scale: Option<[f64; 3]>,
    },
}

/// One step of a chain that contains DeviceLink profiles. The value
/// travelling through such a chain is either a PCS colour or a set of
/// device values.
#[derive(Clone, Debug)]
enum Step {
    /// Device values → PCS.
    ToPcs(Box<ToPcs>),
    /// PCS → device values, with the ICC-absolute rescaling into it.
    FromPcs {
        from: Box<FromPcs>,
        scale: Option<[f64; 3]>,
    },
    /// A DeviceLink's or Abstract profile's table. `input` / `output`
    /// name the PCS encoding when that side is the connection space
    /// rather than plain device values.
    Table {
        table: Link,
        input: Option<PcsKind>,
        output: Option<PcsKind>,
    },
}

/// What a chain holds between two of its profiles.
#[derive(Clone, Copy)]
enum Carried {
    Nothing,
    /// A PCS colour relative to this media white.
    Pcs([f64; 3]),
    /// Device values of this colour space.
    Device(DataColorSpace),
}

/// The PCS encoding of a colour space that is a connection space.
fn as_pcs(space: DataColorSpace) -> Option<PcsKind> {
    match space {
        DataColorSpace::Xyz => Some(PcsKind::Xyz),
        DataColorSpace::Lab => Some(PcsKind::Lab),
        _ => None,
    }
}

/// The table of a DeviceLink: DToB0 when present and evaluable
/// (§8.10.3 a), else AToB0, with its channel counts checked.
fn link_table(
    link: &IccProfile,
    in_ch: usize,
    out_ch: usize,
    scheme: ClutInterpolation,
) -> Result<Link, IccError> {
    match &link.d2b[0] {
        Some(m) if m.in_ch == in_ch && m.out_ch == out_ch => Ok(Link::Mpe(m.clone())),
        _ => {
            let mut lut = link.a2b[0]
                .clone()
                .ok_or(IccError::Unsupported("DeviceLink without AToB0"))?;
            if lut.in_ch != in_ch || lut.out_ch != out_ch {
                return Err(IccError::Malformed("AToB0 channel counts"));
            }
            lut.set_interpolation(scheme);
            Ok(Link::Lut(lut))
        }
    }
}

/// Bring a PCS value of encoding `kind` to `want`, rescaling it in
/// PCSXYZ by `scale` (ICC-absolute media-white ratios) on the way.
fn connect(v: [f64; 3], kind: PcsKind, want: PcsKind, scale: Option<[f64; 3]>) -> [f64; 3] {
    match scale {
        Some(s) => {
            let xyz = if kind == PcsKind::Lab {
                pcs::lab_to_xyz(v)
            } else {
                v
            };
            let xyz = [xyz[0] * s[0], xyz[1] * s[1], xyz[2] * s[2]];
            if want == PcsKind::Lab {
                pcs::xyz_to_lab(xyz)
            } else {
                xyz
            }
        }
        None => match (kind, want) {
            (PcsKind::Xyz, PcsKind::Lab) => pcs::xyz_to_lab(v),
            (PcsKind::Lab, PcsKind::Xyz) => pcs::lab_to_xyz(v),
            _ => v,
        },
    }
}

/// The single table of a DeviceLink.
#[derive(Clone, Debug)]
enum Link {
    Lut(Lut),
    Mpe(Mpe),
    /// A whole transform sampled on a regular grid
    /// ([`IccTransform::precompute`]).
    Baked(Baked),
}

/// A transform tabulated on a regular grid over its input device space,
/// `out_ch` `f32` values per node, the first input channel varying
/// least rapidly; evaluated by simplex interpolation.
#[derive(Clone, Debug)]
struct Baked {
    grid: usize,
    in_ch: usize,
    out_ch: usize,
    data: Vec<f32>,
}

/// Upper bound on the `f32` values a precomputed table may hold (64 MiB).
const MAX_BAKED_VALUES: usize = 1 << 24;

impl Baked {
    /// Interpolate at normalised device values (clamped to `[0, 1]`).
    fn eval(&self, input: &[f64], out: &mut [f64]) {
        let mut x = [0f64; 4];
        for (d, v) in x.iter_mut().zip(input) {
            *d = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        }
        let grid = [self.grid; 4];
        simplex(
            &grid[..self.in_ch],
            self.out_ch,
            &self.data,
            &x[..self.in_ch],
            out,
        );
    }

    /// Interpolate from per-channel cell positions: `cell[c]` is the
    /// flat offset of the channel's lower grid point, `frac[c]` the
    /// fraction above it, `step[c]` the flat distance to its upper
    /// neighbour (0 at the last grid point).
    #[inline]
    fn eval_cell(&self, origin: usize, mut frac: [f32; 4], mut step: [usize; 4], out: &mut [f32]) {
        let n = self.in_ch;
        // Sort the (at most four) channels by descending fraction.
        for i in 1..n {
            let mut j = i;
            while j > 0 && frac[j - 1] < frac[j] {
                frac.swap(j - 1, j);
                step.swap(j - 1, j);
                j -= 1;
            }
        }
        let o = self.out_ch;
        let mut off = origin;
        let mut w = 1.0 - frac[0];
        for (a, &v) in out[..o].iter_mut().zip(&self.data[off..off + o]) {
            *a = w * v;
        }
        for k in 0..n {
            off += step[k];
            w = frac[k] - if k + 1 < n { frac[k + 1] } else { 0.0 };
            for (a, &v) in out[..o].iter_mut().zip(&self.data[off..off + o]) {
                *a += w * v;
            }
        }
    }

    /// The flat stride of input channel `c`.
    fn stride(&self, c: usize) -> usize {
        self.out_ch * self.grid.pow((self.in_ch - 1 - c) as u32)
    }

    /// Cell position of a normalised value on channel `c`:
    /// `(offset, fraction, step)`.
    #[inline]
    fn position(&self, c: usize, v: f32) -> (usize, f32, usize) {
        let g = self.grid;
        let pos = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) } * (g - 1) as f32;
        let i = (pos as usize).min(g - 1);
        let stride = self.stride(c);
        // At the last grid point there is no upper neighbour: the
        // fraction is zero and the step must not leave the table.
        let step = if i + 1 < g { stride } else { 0 };
        (i * stride, pos - i as f32, step)
    }

    /// Run a buffer: `pos(sample, channel)` gives the cell position.
    fn run<S, D>(
        &self,
        src: &[S],
        dst: &mut [D],
        threads: usize,
        pos: impl Fn(S, usize) -> (usize, f32, usize) + Sync,
        quant: impl Fn(f32) -> D + Sync,
    ) where
        S: Copy + Sync,
        D: Send,
    {
        let (ic, oc) = (self.in_ch, self.out_ch);
        let px = src.len() / ic;
        let work = |src: &[S], dst: &mut [D]| {
            let mut o = [0f32; 16];
            for (s, d) in src.chunks_exact(ic).zip(dst.chunks_exact_mut(oc)) {
                let mut origin = 0;
                let mut frac = [0f32; 4];
                let mut step = [0usize; 4];
                for c in 0..ic {
                    let (at, f, st) = pos(s[c], c);
                    origin += at;
                    frac[c] = f;
                    step[c] = st;
                }
                self.eval_cell(origin, frac, step, &mut o);
                for c in 0..oc {
                    d[c] = quant(o[c]);
                }
            }
        };
        let threads = threads.clamp(1, (px / 4096).max(1));
        if threads == 1 {
            work(src, &mut dst[..px * oc]);
            return;
        }
        let per = px.div_ceil(threads);
        std::thread::scope(|sc| {
            for (s, d) in src
                .chunks(per * ic)
                .zip(dst[..px * oc].chunks_mut(per * oc))
            {
                let work = &work;
                sc.spawn(move || work(s, d));
            }
        });
    }

    /// Per-code cell positions for an integer input of `max + 1` codes.
    fn code_positions(&self, max: usize) -> Vec<Vec<(usize, f32, usize)>> {
        (0..self.in_ch)
            .map(|c| {
                (0..=max)
                    .map(|k| {
                        // Exact rational position `k·(g − 1) / max`.
                        let num = k * (self.grid - 1);
                        let i = (num / max).min(self.grid - 1);
                        let stride = self.stride(c);
                        let step = if i + 1 < self.grid { stride } else { 0 };
                        (i * stride, (num - i * max) as f32 / max as f32, step)
                    })
                    .collect()
            })
            .collect()
    }
}

/// PCS perceptual black point, ICC.1:2022 §6.3.4.3 Table 16 (PCSXYZ).
const PERCEPTUAL_BLACK: [f64; 3] = [0.003357, 0.003479, 0.002869];

/// §6.3.4.3: `Xp = Xt·(1 − Xb / Xi) + Xb` — zero-based PCSXYZ onto the
/// perceptual reference medium's black, white unchanged.
fn lift_black(xyz: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for c in 0..3 {
        let (b, w) = (PERCEPTUAL_BLACK[c], PCS_WHITE[c]);
        out[c] = xyz[c] * (1.0 - b / w) + b;
    }
    out
}

/// The inverse of [`lift_black`].
fn drop_black(xyz: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for c in 0..3 {
        let (b, w) = (PERCEPTUAL_BLACK[c], PCS_WHITE[c]);
        out[c] = (xyz[c] - b) / (1.0 - b / w);
    }
    out
}

fn as_xyz(v: [f64; 3], kind: PcsKind) -> [f64; 3] {
    match kind {
        PcsKind::Xyz => v,
        PcsKind::Lab => pcs::lab_to_xyz(v),
    }
}

fn pcs_kind(p: &IccProfile) -> Result<PcsKind, IccError> {
    match p.header.pcs {
        DataColorSpace::Xyz => Ok(PcsKind::Xyz),
        DataColorSpace::Lab => Ok(PcsKind::Lab),
        _ => Err(IccError::Unsupported("PCS other than XYZ / Lab")),
    }
}

fn check_class(p: &IccProfile) -> Result<(), IccError> {
    match p.header.class {
        ProfileClass::DeviceLink => Err(IccError::Unsupported("DeviceLink profile as an endpoint")),
        ProfileClass::NamedColor => Err(IccError::Unsupported("NamedColor profile")),
        _ => Ok(()),
    }
}

fn device_channels(p: &IccProfile) -> Result<usize, IccError> {
    p.header
        .color_space
        .channels()
        .ok_or(IccError::Unsupported("unknown data colour space"))
}

fn pick_lut(tables: &[Option<Lut>; 3], intent: RenderingIntent) -> Option<&Lut> {
    tables[intent.table_index()].as_ref().or(tables[0].as_ref())
}

impl ToPcs {
    fn set_interpolation(&mut self, scheme: ClutInterpolation) {
        if let ToPcs::Lut { lut, .. } = self {
            lut.set_interpolation(scheme);
        }
    }

    fn build(p: &IccProfile, intent: RenderingIntent, ch: usize) -> Result<Self, IccError> {
        let pcs = pcs_kind(p)?;
        if let Some(mpe) = &p.d2b[intent.float_table_index()]
            && mpe.in_ch == ch
            && mpe.out_ch == 3
        {
            return Ok(ToPcs::Mpe {
                mpe: mpe.clone(),
                pcs,
                absolute: intent == RenderingIntent::AbsoluteColorimetric,
            });
        }
        if let Some(lut) = pick_lut(&p.a2b, intent) {
            if lut.in_ch != ch || lut.out_ch != 3 {
                return Err(IccError::Malformed("AToB channel counts"));
            }
            return Ok(ToPcs::Lut {
                lut: lut.clone(),
                pcs,
            });
        }
        if ch == 3
            && let (Some(m), Some(trc)) = (p.colorants, p.trc.as_ref())
        {
            return Ok(ToPcs::Matrix {
                m,
                curves: trc.clone(),
            });
        }
        if ch == 1
            && let Some(c) = p.gray_trc.as_ref()
        {
            return Ok(ToPcs::Gray {
                curve: c.clone(),
                pcs,
            });
        }
        Err(IccError::Unsupported(
            "no device-to-PCS transform in profile",
        ))
    }

    /// The per-channel curves applied first to the device values.
    fn first_curves(&self) -> Option<&[Curve]> {
        match self {
            ToPcs::Lut { lut, .. } => lut.first_curves(),
            ToPcs::Matrix { curves, .. } => Some(curves),
            ToPcs::Gray { curve, .. } => Some(core::slice::from_ref(curve)),
            ToPcs::Mpe { .. } => None,
        }
    }

    /// Returns the PCS value and its encoding. With `pre`, `d` already
    /// holds the output of [`Self::first_curves`].
    fn eval(&self, d: &[f64], pre: bool) -> ([f64; 3], PcsKind) {
        match self {
            ToPcs::Lut { lut, pcs } => {
                let mut n = [0.0; 3];
                lut.eval_from(d, &mut n, usize::from(pre));
                (pcs::decode_pcs(*pcs, lut.kind, n), *pcs)
            }
            ToPcs::Matrix { m, curves } => {
                let lin = if pre {
                    [d[0], d[1], d[2]]
                } else {
                    [
                        curves[0].eval(d[0]),
                        curves[1].eval(d[1]),
                        curves[2].eval(d[2]),
                    ]
                };
                (mul3v(m, lin), PcsKind::Xyz)
            }
            ToPcs::Gray { curve, pcs } => {
                let v = if pre { d[0] } else { curve.eval(d[0]) };
                match pcs {
                    PcsKind::Xyz => (
                        [v * PCS_WHITE[0], v * PCS_WHITE[1], v * PCS_WHITE[2]],
                        PcsKind::Xyz,
                    ),
                    PcsKind::Lab => ([v * 100.0, 0.0, 0.0], PcsKind::Lab),
                }
            }
            ToPcs::Mpe { mpe, pcs, .. } => {
                let mut n = [0.0; 3];
                mpe.eval(d, &mut n);
                (n, *pcs)
            }
        }
    }
}

impl FromPcs {
    fn set_interpolation(&mut self, scheme: ClutInterpolation) {
        if let FromPcs::Lut { lut, .. } = self {
            lut.set_interpolation(scheme);
        }
    }

    fn build(p: &IccProfile, intent: RenderingIntent, ch: usize) -> Result<Self, IccError> {
        let pcs = pcs_kind(p)?;
        if let Some(mpe) = &p.b2d[intent.float_table_index()]
            && mpe.in_ch == 3
            && mpe.out_ch == ch
        {
            return Ok(FromPcs::Mpe {
                mpe: mpe.clone(),
                pcs,
                absolute: intent == RenderingIntent::AbsoluteColorimetric,
            });
        }
        if let Some(lut) = pick_lut(&p.b2a, intent) {
            if lut.in_ch != 3 || lut.out_ch != ch {
                return Err(IccError::Malformed("BToA channel counts"));
            }
            return Ok(FromPcs::Lut {
                lut: lut.clone(),
                pcs,
            });
        }
        if ch == 3
            && let (Some(m), Some(trc)) = (p.colorants, p.trc.as_ref())
        {
            let inv = invert3(&m).ok_or(IccError::NotInvertible)?;
            return Ok(FromPcs::Matrix {
                inv,
                curves: trc.clone(),
            });
        }
        if ch == 1
            && let Some(c) = p.gray_trc.as_ref()
        {
            return Ok(FromPcs::Gray {
                curve: c.clone(),
                pcs,
            });
        }
        Err(IccError::Unsupported(
            "no PCS-to-device transform in profile",
        ))
    }

    fn wants(&self) -> PcsKind {
        match self {
            FromPcs::Lut { pcs, .. } | FromPcs::Gray { pcs, .. } | FromPcs::Mpe { pcs, .. } => *pcs,
            FromPcs::Matrix { .. } => PcsKind::Xyz,
        }
    }

    fn eval(&self, v: [f64; 3], out: &mut [f64]) {
        match self {
            FromPcs::Lut { lut, pcs } => {
                let mut n = pcs::encode_pcs(*pcs, lut.kind, v);
                for c in &mut n {
                    *c = c.clamp(0.0, 1.0);
                }
                lut.eval(&n, out);
            }
            FromPcs::Matrix { inv, curves } => {
                let lin = mul3v(inv, v);
                for c in 0..3 {
                    // F.8–F.16: clamp the linear value, then invert.
                    out[c] = curves[c].eval_inverse(lin[c].clamp(0.0, 1.0));
                }
            }
            FromPcs::Gray { curve, pcs } => {
                let conn = match pcs {
                    PcsKind::Xyz => v[1] / PCS_WHITE[1],
                    PcsKind::Lab => v[0] / 100.0,
                };
                out[0] = curve.eval_inverse(conn.clamp(0.0, 1.0));
            }
            FromPcs::Mpe { mpe, .. } => mpe.eval(&v, out),
        }
    }
}

/// The black of a profile, in PCSXYZ: what it returns for PCS black
/// when it has a PCS → device transform (`from`: PCS → device → PCS),
/// else the darkest corner of its device space — the lowest `Y` over
/// the corners of the device cube (all of them up to eight channels,
/// the two uniform ones beyond).
fn profile_black(to: &ToPcs, from: Option<&FromPcs>, ch: usize) -> [f64; 3] {
    let mut d = [0f64; 15];
    if let Some(from) = from {
        // PCS black is all zeros in PCSXYZ and in PCSLAB alike.
        from.eval([0.0; 3], &mut d);
        let (v, kind) = to.eval(&d[..ch], false);
        let xyz = as_xyz(v, kind);
        if xyz.iter().all(|c| c.is_finite()) {
            return xyz;
        }
    }
    let mut darkest = [0.0; 3];
    let mut lowest = f64::INFINITY;
    let corners: usize = if ch <= 8 { 1 << ch } else { 2 };
    for k in 0..corners {
        for (c, v) in d.iter_mut().enumerate().take(ch) {
            let bit = if ch <= 8 { (k >> c) & 1 } else { k };
            *v = bit as f64;
        }
        let (v, kind) = to.eval(&d[..ch], false);
        let xyz = as_xyz(v, kind);
        if xyz.iter().all(|c| c.is_finite()) && xyz[1] < lowest {
            (lowest, darkest) = (xyz[1], xyz);
        }
    }
    darkest
}

/// The §6.3.4.3 linear mapping in PCSXYZ that keeps the PCS white and
/// takes a neutral of luminance `from` to one of luminance `to`, as
/// per-component gain and offset; `None` when it is the identity.
fn black_scaling(from: f64, to: f64) -> Option<([f64; 3], [f64; 3])> {
    // A black is below mid grey, whatever a table claims.
    let (from, to) = (from.clamp(0.0, 0.5), to.clamp(0.0, 0.5));
    let gain = (1.0 - to) / (1.0 - from);
    if (gain - 1.0).abs() < 1e-9 {
        return None;
    }
    Some(([gain; 3], PCS_WHITE.map(|w| w * (1.0 - gain))))
}

/// The media white used for ICC-absolute scaling: the
/// `mediaWhitePointTag`, except for Display-class profiles, whose media
/// white is the PCS illuminant by definition (§9.2.36 "For displays,
/// the values specified shall be those of the PCS illuminant") — version
/// 2 display profiles commonly stored the unadapted display white there
/// instead, which would otherwise turn display white into a tinted
/// colour.
fn absolute_white(p: &IccProfile) -> [f64; 3] {
    if p.header.class == ProfileClass::Display {
        return PCS_WHITE;
    }
    p.white_point.unwrap_or(PCS_WHITE)
}

impl IccTransform {
    /// Build a transform from `src`'s device space to `dst`'s device
    /// space with the given intent.
    pub fn new(
        src: &IccProfile,
        dst: &IccProfile,
        intent: RenderingIntent,
    ) -> Result<Self, IccError> {
        Self::with_options(src, dst, TransformOptions::new().with_intent(intent))
    }

    /// Build a transform with explicit [`TransformOptions`].
    pub fn with_options(
        src: &IccProfile,
        dst: &IccProfile,
        opts: TransformOptions,
    ) -> Result<Self, IccError> {
        Self::chain(&[src, dst], opts)
    }

    /// Build a transform through a chain of profiles: the first one's
    /// device space to the last one's, through every profile in
    /// between. A middle profile is either an Abstract profile (§8.8;
    /// its DToB0 or AToB0 runs PCS → PCS, §8.10.3) or a device profile,
    /// which the colours pass through (PCS → device → PCS, e.g. to see
    /// a print simulation on a display). Every table follows the
    /// options' intent with the §8.10.2 precedence; under the
    /// ICC-absolute intent each step into a device profile rescales by
    /// the media whites of the device profiles on either side (§6.2.3),
    /// and an Abstract profile works on the values as they arrive.
    ///
    /// A DeviceLink profile (§8.6) may stand anywhere in the chain. It
    /// takes the device values of the profile before it, which must
    /// have the link's data colour space (that profile is then not
    /// passed back to the PCS), or starts the chain; a link whose input
    /// is `Lab ` / `XYZ ` takes the PCS colour instead. What follows a
    /// link reads its output: a device profile of the link's output
    /// colour space (device → PCS), another link, or — after a link
    /// that ends in `Lab ` / `XYZ ` — anything that reads the PCS. The
    /// chain must end in device values. Black adjustments
    /// ([`TransformOptions::with_legacy_perceptual_black`],
    /// [`TransformOptions::with_black_point_compensation`]) are not
    /// applied to a chain with a DeviceLink in it.
    ///
    /// The first and last profile cannot be Abstract, and no profile
    /// can be NamedColor; profiles that do not connect are
    /// [`IccError::Unsupported`]. A chain of two profiles is
    /// [`IccTransform::with_options`].
    pub fn chain(profiles: &[&IccProfile], opts: TransformOptions) -> Result<Self, IccError> {
        let [first, middle @ .., last] = profiles else {
            return Err(IccError::Unsupported("a chain needs at least two profiles"));
        };
        if profiles
            .iter()
            .any(|p| p.header.class == ProfileClass::DeviceLink)
        {
            return Self::chain_with_links(profiles, opts);
        }
        for p in [first, last] {
            check_class(p)?;
            if p.header.class == ProfileClass::Abstract {
                return Err(IccError::Unsupported("Abstract profile as an endpoint"));
            }
        }
        let intent = opts.intent;
        let absolute = intent == RenderingIntent::AbsoluteColorimetric;
        // The media white a PCS value is relative to, and the scaling
        // into a consumer (a DToB3 / BToD3 side is absolute already).
        let produced = |to: &ToPcs, p: &IccProfile| match to {
            ToPcs::Mpe { absolute: true, .. } => PCS_WHITE,
            _ => absolute_white(p),
        };
        let scale_into = |from: &FromPcs, p: &IccProfile, cur: [f64; 3]| {
            if !absolute {
                return Ok(None);
            }
            let w = match from {
                FromPcs::Mpe { absolute: true, .. } => PCS_WHITE,
                _ => absolute_white(p),
            };
            if w.iter().any(|&v| v <= 0.0) {
                return Err(IccError::Malformed("media white point"));
            }
            let k = [cur[0] / w[0], cur[1] / w[1], cur[2] / w[2]];
            Ok((k != [1.0; 3]).then_some(k))
        };
        let in_ch = device_channels(first)?;
        let out_ch = device_channels(last)?;
        let scheme = opts.interpolation;
        let mut s = ToPcs::build(first, intent, in_ch)?;
        s.set_interpolation(scheme);
        let mut cur = produced(&s, first);
        let mut mid = Vec::with_capacity(middle.len());
        for p in middle {
            match p.header.class {
                ProfileClass::Abstract => {
                    let input = match p.header.color_space {
                        DataColorSpace::Xyz => PcsKind::Xyz,
                        DataColorSpace::Lab => PcsKind::Lab,
                        _ => return Err(IccError::Malformed("Abstract profile input space")),
                    };
                    let output = pcs_kind(p)?;
                    let table = match &p.d2b[0] {
                        Some(m) if m.in_ch == 3 && m.out_ch == 3 => Link::Mpe(m.clone()),
                        _ => {
                            let l = p.a2b[0]
                                .clone()
                                .ok_or(IccError::Unsupported("Abstract profile without AToB0"))?;
                            if l.in_ch != 3 || l.out_ch != 3 {
                                return Err(IccError::Malformed("AToB0 channel counts"));
                            }
                            let mut l = l;
                            l.set_interpolation(scheme);
                            Link::Lut(l)
                        }
                    };
                    mid.push(Mid::Abstract {
                        table,
                        input,
                        output,
                    });
                }
                _ => {
                    check_class(p)?;
                    let ch = device_channels(p)?;
                    let mut from = FromPcs::build(p, intent, ch)?;
                    let mut to = ToPcs::build(p, intent, ch)?;
                    from.set_interpolation(scheme);
                    to.set_interpolation(scheme);
                    let scale = scale_into(&from, p, cur)?;
                    cur = produced(&to, p);
                    mid.push(Mid::Device {
                        from: Box::new(from),
                        to: Box::new(to),
                        scale,
                    });
                }
            }
        }
        let mut d = FromPcs::build(last, intent, out_ch)?;
        d.set_interpolation(scheme);
        let abs_scale = scale_into(&d, last, cur)?;
        let legacy = |p: &IccProfile, is_table: bool| {
            opts.legacy_perceptual_black
                && intent == RenderingIntent::Perceptual
                && p.header.version.0 < 4
                && is_table
        };
        let lift_src_black = legacy(first, matches!(s, ToPcs::Lut { .. }));
        let drop_dst_black = legacy(last, matches!(d, FromPcs::Lut { .. }));
        let bpc =
            if opts.black_point_compensation && intent == RenderingIntent::RelativeColorimetric {
                // Each end's black, through its own transforms both ways.
                let mut src_back = FromPcs::build(first, intent, in_ch).ok();
                let mut dst_back = ToPcs::build(last, intent, out_ch).ok();
                if let Some(f) = &mut src_back {
                    f.set_interpolation(scheme);
                }
                if let Some(t) = &mut dst_back {
                    t.set_interpolation(scheme);
                }
                let from = profile_black(&s, src_back.as_ref(), in_ch);
                let to = match &dst_back {
                    Some(t) => profile_black(t, Some(&d), out_ch),
                    None => [0.0; 3],
                };
                black_scaling(from[1], to[1])
            } else {
                None
            };
        let shaper = match (&s, &d) {
            (ToPcs::Matrix { m, curves }, FromPcs::Matrix { inv, curves: out })
                if mid.is_empty() && !lift_src_black && !drop_dst_black && bpc.is_none() =>
            {
                Some(Shaper::new(*m, curves, abs_scale, *inv, out))
            }
            _ => None,
        };
        Ok(Self {
            src: s,
            dst: d,
            link: None,
            mid,
            steps: Vec::new(),
            abs_scale,
            lift_src_black,
            drop_dst_black,
            bpc,
            in_ch,
            out_ch,
            in_space: first.header.color_space,
            out_space: last.header.color_space,
            threads: opts.threads.max(1),
            shaper,
        })
    }

    /// The colours of a NamedColor profile (§8.9) as device values of
    /// `dst`: every colour's PCS coordinates run through `dst`'s PCS →
    /// device transform for the options' intent. Returns
    /// `dst` channels per colour, normalised to `[0, 1]`, in list
    /// order.
    ///
    /// This is the approximation §8.9 describes for a device other than
    /// the one the list was made for; on that device the list's own
    /// coordinates ([`NamedColorList::device`](super::NamedColorList::device))
    /// are exact. The stored values are media-relative; under the
    /// ICC-absolute intent they are rescaled by the two profiles' media
    /// whites (§6.2.3).
    pub fn named_colors_to_device(
        named: &IccProfile,
        dst: &IccProfile,
        opts: TransformOptions,
    ) -> Result<Vec<f64>, IccError> {
        let list = named
            .named
            .as_ref()
            .ok_or(IccError::Unsupported("profile without a namedColor2Tag"))?;
        check_class(dst)?;
        if dst.header.class == ProfileClass::Abstract {
            return Err(IccError::Unsupported("Abstract profile as an endpoint"));
        }
        let ch = device_channels(dst)?;
        let mut from = FromPcs::build(dst, opts.intent, ch)?;
        from.set_interpolation(opts.interpolation);
        let scale = if opts.intent == RenderingIntent::AbsoluteColorimetric {
            let w = match &from {
                FromPcs::Mpe { absolute: true, .. } => PCS_WHITE,
                _ => absolute_white(dst),
            };
            if w.iter().any(|&v| v <= 0.0) {
                return Err(IccError::Malformed("media white point"));
            }
            let cur = named.white_point.unwrap_or(PCS_WHITE);
            let k = [cur[0] / w[0], cur[1] / w[1], cur[2] / w[2]];
            (k != [1.0; 3]).then_some(k)
        } else {
            None
        };
        let mut out = vec![0f64; list.len() * ch];
        let mut dev = [0f64; 15];
        for (i, o) in out.chunks_exact_mut(ch.max(1)).enumerate() {
            let Some((v, kind)) = list.pcs_value(i) else {
                break;
            };
            from.eval(connect(v, kind, from.wants(), scale), &mut dev);
            o.copy_from_slice(&dev[..ch]);
        }
        Ok(out)
    }

    /// A chain with DeviceLink profiles in it (§8.6): built as a list
    /// of steps over a value that is either a PCS colour or a set of
    /// device values.
    fn chain_with_links(
        profiles: &[&IccProfile],
        opts: TransformOptions,
    ) -> Result<Self, IccError> {
        let intent = opts.intent;
        let scheme = opts.interpolation;
        let absolute = intent == RenderingIntent::AbsoluteColorimetric;
        let mismatch = IccError::Unsupported("adjacent profiles of a chain do not connect");
        let mut steps = Vec::new();
        let mut carried = Carried::Nothing;
        let (mut in_ch, mut in_space) = (0, DataColorSpace::Xyz);
        let (mut out_ch, mut out_space) = (0, DataColorSpace::Xyz);
        for (i, p) in profiles.iter().enumerate() {
            let is_last = i + 1 == profiles.len();
            let space = p.header.color_space;
            match p.header.class {
                ProfileClass::NamedColor => {
                    return Err(IccError::Unsupported("NamedColor profile"));
                }
                ProfileClass::DeviceLink => {
                    let target = p.header.pcs;
                    let ic = device_channels(p)?;
                    let oc = target
                        .channels()
                        .ok_or(IccError::Unsupported("unknown output colour space"))?;
                    let input = match carried {
                        Carried::Nothing => {
                            (in_ch, in_space) = (ic, space);
                            None
                        }
                        Carried::Device(s) if s == space => None,
                        Carried::Device(_) => return Err(mismatch),
                        // A link that starts in a connection space takes
                        // the PCS colour.
                        Carried::Pcs(_) => Some(as_pcs(space).ok_or(mismatch.clone())?),
                    };
                    // Its output is a PCS colour only for a profile that
                    // follows and reads one.
                    let output = if is_last { None } else { as_pcs(target) };
                    steps.push(Step::Table {
                        table: link_table(p, ic, oc, scheme)?,
                        input,
                        output,
                    });
                    carried = match (output, carried) {
                        (Some(_), Carried::Pcs(w)) => Carried::Pcs(w),
                        (Some(_), _) => Carried::Pcs(PCS_WHITE),
                        (None, _) => Carried::Device(target),
                    };
                    (out_ch, out_space) = (oc, target);
                }
                ProfileClass::Abstract => {
                    let Carried::Pcs(_) = carried else {
                        return Err(IccError::Unsupported("Abstract profile as an endpoint"));
                    };
                    if is_last {
                        return Err(IccError::Unsupported("Abstract profile as an endpoint"));
                    }
                    let input =
                        as_pcs(space).ok_or(IccError::Malformed("Abstract profile input space"))?;
                    let output = pcs_kind(p)?;
                    let table = match &p.d2b[0] {
                        Some(m) if m.in_ch == 3 && m.out_ch == 3 => Link::Mpe(m.clone()),
                        _ => {
                            let mut l = p.a2b[0]
                                .clone()
                                .ok_or(IccError::Unsupported("Abstract profile without AToB0"))?;
                            if l.in_ch != 3 || l.out_ch != 3 {
                                return Err(IccError::Malformed("AToB0 channel counts"));
                            }
                            l.set_interpolation(scheme);
                            Link::Lut(l)
                        }
                    };
                    steps.push(Step::Table {
                        table,
                        input: Some(input),
                        output: Some(output),
                    });
                }
                _ => {
                    let ch = device_channels(p)?;
                    let white = |to: &ToPcs| match to {
                        ToPcs::Mpe { absolute: true, .. } => PCS_WHITE,
                        _ => absolute_white(p),
                    };
                    let reads_device = match carried {
                        Carried::Nothing => {
                            (in_ch, in_space) = (ch, space);
                            true
                        }
                        Carried::Device(s) if s == space => true,
                        Carried::Device(_) => return Err(mismatch),
                        Carried::Pcs(_) => false,
                    };
                    if reads_device {
                        if is_last {
                            return Err(IccError::Unsupported(
                                "a chain cannot end in the connection space",
                            ));
                        }
                        let mut to = ToPcs::build(p, intent, ch)?;
                        to.set_interpolation(scheme);
                        carried = Carried::Pcs(white(&to));
                        steps.push(Step::ToPcs(Box::new(to)));
                        continue;
                    }
                    let Carried::Pcs(cur) = carried else {
                        unreachable!()
                    };
                    let mut from = FromPcs::build(p, intent, ch)?;
                    from.set_interpolation(scheme);
                    let scale = if absolute {
                        let w = match &from {
                            FromPcs::Mpe { absolute: true, .. } => PCS_WHITE,
                            _ => absolute_white(p),
                        };
                        if w.iter().any(|&v| v <= 0.0) {
                            return Err(IccError::Malformed("media white point"));
                        }
                        let k = [cur[0] / w[0], cur[1] / w[1], cur[2] / w[2]];
                        (k != [1.0; 3]).then_some(k)
                    } else {
                        None
                    };
                    steps.push(Step::FromPcs {
                        from: Box::new(from),
                        scale,
                    });
                    (out_ch, out_space) = (ch, space);
                    carried = Carried::Device(space);
                    // The colours pass through a device profile in the
                    // middle and come back to the PCS, unless a
                    // DeviceLink for this very device follows.
                    let feeds_link = profiles.get(i + 1).is_some_and(|n| {
                        n.header.class == ProfileClass::DeviceLink && n.header.color_space == space
                    });
                    if !is_last && !feeds_link {
                        let mut to = ToPcs::build(p, intent, ch)?;
                        to.set_interpolation(scheme);
                        carried = Carried::Pcs(white(&to));
                        steps.push(Step::ToPcs(Box::new(to)));
                    }
                }
            }
        }
        if !matches!(carried, Carried::Device(_)) {
            return Err(IccError::Unsupported(
                "a chain cannot end in the connection space",
            ));
        }
        let id = Curve::Identity;
        Ok(Self {
            src: ToPcs::Gray {
                curve: id.clone(),
                pcs: PcsKind::Xyz,
            },
            dst: FromPcs::Gray {
                curve: id,
                pcs: PcsKind::Xyz,
            },
            link: None,
            mid: Vec::new(),
            steps,
            abs_scale: None,
            lift_src_black: false,
            drop_dst_black: false,
            bpc: None,
            in_ch,
            out_ch,
            in_space,
            out_space,
            threads: opts.threads.max(1),
            shaper: None,
        })
    }

    /// Run a chain built by [`Self::chain_with_links`].
    fn run_steps(&self, input: &[f64], output: &mut [f64]) {
        let mut dev = [0f64; 16];
        let mut next = [0f64; 16];
        for (d, v) in dev.iter_mut().zip(input).take(self.in_ch) {
            *d = *v;
        }
        let (mut v, mut kind) = ([0.0; 3], PcsKind::Xyz);
        for step in &self.steps {
            match step {
                Step::ToPcs(to) => (v, kind) = to.eval(&dev, false),
                Step::FromPcs { from, scale } => {
                    from.eval(connect(v, kind, from.wants(), *scale), &mut dev);
                }
                Step::Table {
                    table,
                    input,
                    output,
                } => {
                    let lut_kind = match table {
                        Link::Lut(l) => Some(l.kind),
                        _ => None,
                    };
                    if let Some(want) = input {
                        let x = connect(v, kind, *want, None);
                        // An integer table reads the encoded PCS, a
                        // float one the PCS values themselves.
                        let x = match lut_kind {
                            Some(k) => pcs::encode_pcs(*want, k, x).map(|c| c.clamp(0.0, 1.0)),
                            None => x,
                        };
                        dev[..3].copy_from_slice(&x);
                    }
                    match table {
                        Link::Lut(l) => l.eval(&dev, &mut next),
                        Link::Mpe(m) => m.eval(&dev, &mut next),
                        Link::Baked(b) => b.eval(&dev, &mut next),
                    }
                    match output {
                        Some(k) => {
                            let y = [next[0], next[1], next[2]];
                            v = match lut_kind {
                                Some(lk) => pcs::decode_pcs(*k, lk, y),
                                None => y,
                            };
                            kind = *k;
                        }
                        None => dev = next,
                    }
                }
            }
        }
        for (o, d) in output.iter_mut().zip(dev).take(self.out_ch) {
            *o = d;
        }
    }

    /// The single transform of a DeviceLink profile (§8.6): its DToB0
    /// (when present and evaluable, §8.10.3 a) or AToB0 table maps the
    /// header's data colour space straight to the colour space named in
    /// its PCS field.
    pub fn device_link(link: &IccProfile) -> Result<Self, IccError> {
        Self::device_link_with(link, TransformOptions::new())
    }

    /// [`Self::device_link`] with explicit options (threads and CLUT
    /// interpolation; a DeviceLink has a single table, so the intent
    /// is not used).
    pub fn device_link_with(link: &IccProfile, opts: TransformOptions) -> Result<Self, IccError> {
        if link.header.class != ProfileClass::DeviceLink {
            return Err(IccError::Unsupported("not a DeviceLink profile"));
        }
        let in_ch = device_channels(link)?;
        let out_ch = link
            .header
            .pcs
            .channels()
            .ok_or(IccError::Unsupported("unknown output colour space"))?;
        let lut = link_table(link, in_ch, out_ch, opts.interpolation)?;
        // Placeholders: never evaluated while `link` is set.
        let id = Curve::Identity;
        Ok(Self {
            src: ToPcs::Gray {
                curve: id.clone(),
                pcs: PcsKind::Xyz,
            },
            dst: FromPcs::Gray {
                curve: id,
                pcs: PcsKind::Xyz,
            },
            link: Some(lut),
            mid: Vec::new(),
            steps: Vec::new(),
            abs_scale: None,
            lift_src_black: false,
            drop_dst_black: false,
            bpc: None,
            in_ch,
            out_ch,
            in_space: link.header.color_space,
            out_space: link.header.pcs,
            threads: opts.threads.max(1),
            shaper: None,
        })
    }

    /// Tabulate this transform on a regular grid of `grid_points` per
    /// input channel and return a transform that interpolates the table
    /// instead of running the profiles — a device link built in memory.
    ///
    /// The table costs `grid_points^channels` evaluations of this
    /// transform once and makes every pixel a handful of table reads
    /// (simplex interpolation, [`ClutInterpolation::Tetrahedral`]),
    /// whatever the profiles contain. It is an approximation between
    /// grid points: 33 points for RGB and 17 for CMYK keep smooth
    /// transforms within a fraction of a ΔE (see the crate README for
    /// measured figures); grid points themselves are exact to `f32`.
    /// Inputs are clamped to `[0, 1]`.
    ///
    /// Supports 1 to 4 input channels and `2..=256` grid points, with
    /// at most 2²⁴ table values in total; anything else is
    /// [`IccError::Unsupported`]. The thread budget of this transform
    /// is used for the tabulation and kept by the result.
    pub fn precompute(&self, grid_points: usize) -> Result<Self, IccError> {
        let (ic, oc) = (self.in_ch, self.out_ch);
        if !(1..=4).contains(&ic) {
            return Err(IccError::Unsupported(
                "precomputed table for more than four input channels",
            ));
        }
        if !(2..=256).contains(&grid_points) {
            return Err(IccError::Unsupported("precomputed table grid size"));
        }
        let too_large = IccError::Unsupported("precomputed table too large");
        let Some(nodes) = grid_points.checked_pow(ic as u32) else {
            return Err(too_large);
        };
        if nodes.saturating_mul(oc) > MAX_BAKED_VALUES {
            return Err(too_large);
        }
        let mut data = vec![0f32; nodes * oc];
        let fill = |first: usize, part: &mut [f32]| {
            let mut i = [0f64; 15];
            let mut o = [0f64; 15];
            for (k, cell) in part.chunks_exact_mut(oc).enumerate() {
                let mut node = first + k;
                for c in (0..ic).rev() {
                    i[c] = (node % grid_points) as f64 / (grid_points - 1) as f64;
                    node /= grid_points;
                }
                self.pixel(&i, &mut o, false);
                for (d, v) in cell.iter_mut().zip(&o) {
                    *d = *v as f32;
                }
            }
        };
        let threads = self.threads.clamp(1, (nodes / 1024).max(1));
        if threads == 1 {
            fill(0, &mut data);
        } else {
            let per = nodes.div_ceil(threads);
            std::thread::scope(|sc| {
                for (n, part) in data.chunks_mut(per * oc).enumerate() {
                    let fill = &fill;
                    sc.spawn(move || fill(n * per, part));
                }
            });
        }
        let mut out = self.clone();
        out.mid.clear();
        out.steps.clear();
        out.shaper = None;
        out.link = Some(Link::Baked(Baked {
            grid: grid_points,
            in_ch: ic,
            out_ch: oc,
            data,
        }));
        Ok(out)
    }

    /// Whether this transform interpolates a precomputed table
    /// ([`Self::precompute`]).
    pub fn is_precomputed(&self) -> bool {
        matches!(self.link, Some(Link::Baked(_)))
    }

    /// Device channels consumed per pixel.
    pub fn input_channels(&self) -> usize {
        self.in_ch
    }

    /// Device channels produced per pixel.
    pub fn output_channels(&self) -> usize {
        self.out_ch
    }

    /// Source data colour space.
    pub fn input_color_space(&self) -> DataColorSpace {
        self.in_space
    }

    /// Destination data colour space.
    pub fn output_color_space(&self) -> DataColorSpace {
        self.out_space
    }

    /// Transform one pixel of normalised device values (`[0, 1]`, e.g.
    /// `code / 65535`). `input` must hold at least
    /// [`Self::input_channels`] values and `output` at least
    /// [`Self::output_channels`].
    pub fn transform_pixel(&self, input: &[f64], output: &mut [f64]) {
        self.pixel(input, output, false);
    }

    fn pixel(&self, input: &[f64], output: &mut [f64], pre: bool) {
        match &self.link {
            Some(Link::Lut(l)) => {
                l.eval_from(input, output, usize::from(pre));
                return;
            }
            Some(Link::Mpe(m)) => {
                m.eval(input, output);
                return;
            }
            Some(Link::Baked(b)) => {
                b.eval(input, output);
                return;
            }
            None => {}
        }
        if !self.steps.is_empty() {
            self.run_steps(input, output);
            return;
        }
        let (mut v, mut kind) = self.src.eval(input, pre);
        if self.lift_src_black {
            (v, kind) = (lift_black(as_xyz(v, kind)), PcsKind::Xyz);
        }
        for m in &self.mid {
            match m {
                Mid::Abstract {
                    table,
                    input,
                    output,
                } => {
                    let x = connect(v, kind, *input, None);
                    let mut y = [0.0; 3];
                    match table {
                        Link::Lut(l) => {
                            let n = pcs::encode_pcs(*input, l.kind, x).map(|c| c.clamp(0.0, 1.0));
                            l.eval(&n, &mut y);
                            y = pcs::decode_pcs(*output, l.kind, y);
                        }
                        Link::Mpe(mp) => mp.eval(&x, &mut y),
                        Link::Baked(bk) => bk.eval(&x, &mut y),
                    }
                    (v, kind) = (y, *output);
                }
                Mid::Device { from, to, scale } => {
                    let mut dev = [0f64; 15];
                    from.eval(connect(v, kind, from.wants(), *scale), &mut dev);
                    (v, kind) = to.eval(&dev, false);
                }
            }
        }
        if self.drop_dst_black {
            (v, kind) = (drop_black(as_xyz(v, kind)), PcsKind::Xyz);
        }
        if let Some((gain, offset)) = &self.bpc {
            let x = as_xyz(v, kind);
            v = [
                x[0] * gain[0] + offset[0],
                x[1] * gain[1] + offset[1],
                x[2] * gain[2] + offset[2],
            ];
            kind = PcsKind::Xyz;
        }
        let v = connect(v, kind, self.dst.wants(), self.abs_scale);
        self.dst.eval(v, output);
    }

    fn check_len(&self, src: usize, dst: usize) -> Result<usize, IccError> {
        if !src.is_multiple_of(self.in_ch) {
            return Err(IccError::BufferSize);
        }
        let px = src / self.in_ch;
        if dst < px * self.out_ch {
            return Err(IccError::BufferSize);
        }
        Ok(px)
    }

    /// Shared batch driver: optional pre-tabulated first-stage curves
    /// (`tables[c][code]`), split over `self.threads` scoped threads.
    #[allow(clippy::too_many_arguments)]
    fn run<S, D>(
        &self,
        src: &[S],
        dst: &mut [D],
        px: usize,
        norm: impl Fn(S) -> f64 + Sync,
        code: impl Fn(S) -> usize + Sync,
        tables: Option<&[Vec<f64>]>,
        quant: impl Fn(f64) -> D + Sync,
    ) where
        S: Copy + Sync,
        D: Send,
    {
        let (ic, oc) = (self.in_ch, self.out_ch);
        let work = |src: &[S], dst: &mut [D]| {
            let mut i = [0f64; 15];
            let mut o = [0f64; 15];
            for (s, d) in src.chunks_exact(ic).zip(dst.chunks_exact_mut(oc)) {
                match tables {
                    Some(t) => {
                        for c in 0..ic {
                            i[c] = t[c][code(s[c])];
                        }
                        self.pixel(&i, &mut o, true);
                    }
                    None => {
                        for c in 0..ic {
                            i[c] = norm(s[c]);
                        }
                        self.pixel(&i, &mut o, false);
                    }
                }
                for c in 0..oc {
                    d[c] = quant(o[c]);
                }
            }
        };
        let threads = self.threads.clamp(1, px.max(1));
        if threads == 1 {
            work(&src[..px * ic], &mut dst[..px * oc]);
            return;
        }
        let per = px.div_ceil(threads);
        std::thread::scope(|sc| {
            for (s, d) in src[..px * ic]
                .chunks(per * ic)
                .zip(dst[..px * oc].chunks_mut(per * oc))
            {
                let work = &work;
                sc.spawn(move || work(s, d));
            }
        });
    }

    /// Tabulate the first-stage curves for every input code `0..=max`.
    fn tables(&self, max: usize) -> Option<Vec<Vec<f64>>> {
        let curves = match &self.link {
            Some(Link::Lut(l)) => l.first_curves()?,
            Some(Link::Mpe(_) | Link::Baked(_)) => return None,
            None if !self.steps.is_empty() => return None,
            None => self.src.first_curves()?,
        };
        Some(
            curves
                .iter()
                .map(|c| (0..=max).map(|k| c.eval(k as f64 / max as f64)).collect())
                .collect(),
        )
    }

    /// Transform interleaved `f32` pixels (normalised device values).
    pub fn transform_f32(&self, src: &[f32], dst: &mut [f32]) -> Result<(), IccError> {
        let px = self.check_len(src.len(), dst.len())?;
        if let Some(Link::Baked(b)) = &self.link {
            let src = &src[..px * self.in_ch];
            b.run(src, dst, self.threads, |v, c| b.position(c, v), |v| v);
            return Ok(());
        }
        self.run(src, dst, px, |v| v as f64, |_| 0, None, |v| v as f32);
        Ok(())
    }

    /// Transform interleaved 16-bit pixels (`0..=65535` full scale).
    pub fn transform_u16(&self, src: &[u16], dst: &mut [u16]) -> Result<(), IccError> {
        let px = self.check_len(src.len(), dst.len())?;
        if let Some(Link::Baked(b)) = &self.link {
            let src = &src[..px * self.in_ch];
            b.run(
                src,
                dst,
                self.threads,
                |v, c| b.position(c, v as f32 / 65535.0),
                |v| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
            );
            return Ok(());
        }
        if let Some(shaper) = &self.shaper
            && shaper.run(src, dst, px, self.threads)
        {
            return Ok(());
        }
        // Tabulating 65536 codes per channel pays off on larger images.
        let tables = if px >= 1 << 15 {
            self.tables(65535)
        } else {
            None
        };
        self.run(
            src,
            dst,
            px,
            |v| v as f64 / 65535.0,
            |v| v as usize,
            tables.as_deref(),
            |v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16,
        );
        Ok(())
    }

    /// Transform interleaved 8-bit pixels (`0..=255` full scale).
    pub fn transform_u8(&self, src: &[u8], dst: &mut [u8]) -> Result<(), IccError> {
        let px = self.check_len(src.len(), dst.len())?;
        if let Some(Link::Baked(b)) = &self.link {
            let src = &src[..px * self.in_ch];
            let at = b.code_positions(255);
            b.run(
                src,
                dst,
                self.threads,
                |v, c| at[c][v as usize],
                |v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            );
            return Ok(());
        }
        if let Some(shaper) = &self.shaper
            && shaper.run(src, dst, px, self.threads)
        {
            return Ok(());
        }
        let tables = if px >= 256 { self.tables(255) } else { None };
        self.run(
            src,
            dst,
            px,
            |v| v as f64 / 255.0,
            |v| v as usize,
            tables.as_deref(),
            |v| (v.clamp(0.0, 1.0) * 255.0).round() as u8,
        );
        Ok(())
    }
}
