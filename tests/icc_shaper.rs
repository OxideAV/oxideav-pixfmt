//! The table route of matrix/TRC → matrix/TRC transforms on 8- and
//! 16-bit buffers must give the very codes of the per-pixel route
//! (tone curve, matrices, Annex F.1 inverse curve, rounding).
#![cfg(all(feature = "icc", not(miri)))]

use oxideav_pixfmt::icc::{
    Curve, DataColorSpace, IccProfile, IccProfileBuilder, IccTransform, ProfileClass,
    RenderingIntent, TransformOptions,
};

fn sig(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

/// A matrix/TRC profile with sRGB-like colorants and the given curves.
fn shaped(class: ProfileClass, white: [f64; 3], curves: [Curve; 3]) -> IccProfile {
    IccProfileBuilder::new(class, DataColorSpace::Rgb, DataColorSpace::Xyz)
        .with_xyz(sig(b"wtpt"), white)
        .with_xyz(sig(b"rXYZ"), [0.4361, 0.2225, 0.0139])
        .with_xyz(sig(b"gXYZ"), [0.3851, 0.7169, 0.0971])
        .with_xyz(sig(b"bXYZ"), [0.1431, 0.0606, 0.7141])
        .with_curve(sig(b"rTRC"), &curves[0])
        .with_curve(sig(b"gTRC"), &curves[1])
        .with_curve(sig(b"bTRC"), &curves[2])
        .build_profile()
        .unwrap()
}

fn sampled(n: usize, f: impl Fn(f64) -> f64) -> Curve {
    Curve::Sampled((0..n).map(|k| f(k as f64 / (n - 1) as f64)).collect())
}

fn profiles() -> Vec<(String, IccProfile)> {
    let d50 = [0.9642, 1.0, 0.8249];
    let mut v = vec![
        ("srgb".to_string(), IccProfile::srgb()),
        ("p3".to_string(), IccProfile::display_p3()),
        ("adobe".to_string(), IccProfile::adobe_rgb()),
        ("2020".to_string(), IccProfile::rec2020()),
        ("prophoto".to_string(), IccProfile::prophoto()),
    ];
    let same = |c: Curve| [c.clone(), c.clone(), c];
    // Sampled curves: fine, coarse, flat at the bottom, flat at the
    // top, with a flat run in the middle, with a lifted floor and a
    // lowered ceiling; and three different curves.
    v.push((
        "sampled-1024".into(),
        shaped(
            ProfileClass::Display,
            d50,
            same(sampled(1024, |x| x.powf(2.2))),
        ),
    ));
    v.push((
        "sampled-17".into(),
        shaped(
            ProfileClass::Display,
            d50,
            same(sampled(17, |x| x.powf(1.8))),
        ),
    ));
    v.push((
        "flat-bottom".into(),
        shaped(
            ProfileClass::Display,
            d50,
            same(sampled(256, |x| ((x - 0.05) / 0.95).max(0.0).powf(2.0))),
        ),
    ));
    v.push((
        "flat-top".into(),
        shaped(
            ProfileClass::Display,
            d50,
            same(sampled(256, |x| (x / 0.9).min(1.0).powf(2.0))),
        ),
    ));
    v.push((
        "flat-middle".into(),
        shaped(
            ProfileClass::Display,
            d50,
            same(sampled(64, |x| {
                if x < 0.4 {
                    x
                } else if x < 0.6 {
                    0.4
                } else {
                    0.4 + (x - 0.6) * 1.5
                }
            })),
        ),
    ));
    v.push((
        "floor-ceiling".into(),
        shaped(
            ProfileClass::Display,
            d50,
            same(sampled(33, |x| 0.03 + 0.9 * x * x)),
        ),
    ));
    v.push((
        "mixed".into(),
        shaped(
            ProfileClass::Input,
            [0.93, 0.97, 0.80],
            [
                Curve::Gamma(1.0),
                Curve::Identity,
                Curve::parametric(4, &[2.4, 0.9, 0.1, 0.07, 0.05, 0.01, 0.0035]).unwrap(),
            ],
        ),
    ));
    v.push((
        "output-white".into(),
        shaped(
            ProfileClass::Output,
            [0.85, 0.88, 0.70],
            same(Curve::Gamma(2.2)),
        ),
    ));
    for n in [
        "sRGB Profile.icc",
        "Display P3.icc",
        "AdobeRGB1998.icc",
        "Generic RGB Profile.icc",
        "ROMM RGB.icc",
        "ITU-2020.icc",
    ] {
        let path = format!("/System/Library/ColorSync/Profiles/{n}");
        if let Some(p) = std::fs::read(path)
            .ok()
            .and_then(|b| IccProfile::parse(&b).ok())
            && p.is_matrix_shaper()
        {
            v.push((format!("system {n}"), p));
        }
    }
    v
}

fn random(n: usize, seed: u32) -> Vec<u16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 16) as u16
        })
        .collect()
}

/// Per-pixel reference values, in codes, before rounding.
fn reference(t: &IccTransform, src: &[u16], max: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(src.len());
    for px in src.as_chunks::<3>().0 {
        let i = px.map(|v| v as f64 / max);
        let mut o = [0.0; 3];
        t.transform_pixel(&i, &mut o);
        out.extend(o.map(|v| v.clamp(0.0, 1.0) * max));
    }
    out
}

/// The first sample whose code is not the rounded reference. A
/// reference that sits on a rounding tie (`k + ½` to within rounding
/// noise, which piecewise-linear curves produce exactly) may go either
/// way: the per-pixel route itself is not consistent there.
fn first_difference(got: impl Iterator<Item = u16>, want: &[f64]) -> Option<usize> {
    got.zip(want).position(|(g, w)| {
        let tie = ((w - w.floor()) - 0.5).abs() < 1e-6;
        let ok = g as f64 == w.round() || (tie && (g as f64 - w).abs() < 0.5 + 1e-6);
        !ok
    })
}

#[test]
fn table_route_gives_the_codes_of_the_per_pixel_route() {
    let profiles = profiles();
    let mut pairs = 0;
    // The tables depend on the source curves and on the destination
    // curves separately: every profile is tried on each side against a
    // few partners rather than against every other one.
    let partner = |n: &str| &profiles.iter().find(|(name, _)| name == n).unwrap().1;
    let partners = ["srgb", "mixed", "output-white", "flat-top"];
    let mut cases: Vec<(&str, &IccProfile, &str, &IccProfile)> = Vec::new();
    for (n, p) in &profiles {
        for other in partners {
            cases.push((n, p, other, partner(other)));
            cases.push((other, partner(other), n, p));
        }
    }
    {
        for (na, a, nb, b) in cases {
            // ICC-absolute differs from media-relative only between
            // profiles with their own media white.
            let displays = a.header().class == ProfileClass::Display
                && b.header().class == ProfileClass::Display;
            for intent in [
                RenderingIntent::RelativeColorimetric,
                RenderingIntent::AbsoluteColorimetric,
            ] {
                if displays && intent == RenderingIntent::AbsoluteColorimetric {
                    continue;
                }
                let t = IccTransform::new(a, b, intent).unwrap();
                // 16 bits: the grey axis densely, then random colours.
                let mut src16: Vec<u16> = (0..=65535u32)
                    .step_by(31)
                    .flat_map(|v| [v as u16; 3])
                    .collect();
                src16.extend([0, 0, 0, 65535, 65535, 65535, 65535, 0, 0, 0, 65535, 65535]);
                src16.extend(random(3 * 8_000, 0x9E37_79B9 ^ pairs));
                let mut got16 = vec![0u16; src16.len()];
                t.transform_u16(&src16, &mut got16).unwrap();
                let want16 = reference(&t, &src16, 65535.0);
                let bad = first_difference(got16.iter().copied(), &want16);
                assert!(
                    bad.is_none(),
                    "{na} -> {nb} {intent:?} 16-bit: in {:?} got {:?} want {:?}",
                    bad.map(|i| &src16[i / 3 * 3..i / 3 * 3 + 3]),
                    bad.map(|i| got16[i]),
                    bad.map(|i| want16[i]),
                );
                // 8 bits: every grey, then random colours.
                let mut src8: Vec<u8> = (0..=255u8).flat_map(|v| [v; 3]).collect();
                src8.extend(
                    random(3 * 3_000, 0x1234_5678 ^ pairs)
                        .iter()
                        .map(|v| (v >> 8) as u8),
                );
                let mut got8 = vec![0u8; src8.len()];
                t.transform_u8(&src8, &mut got8).unwrap();
                let wide: Vec<u16> = src8.iter().map(|v| *v as u16).collect();
                let want8 = reference(&t, &wide, 255.0);
                let bad = first_difference(got8.iter().map(|v| *v as u16), &want8);
                assert!(
                    bad.is_none(),
                    "{na} -> {nb} {intent:?} 8-bit: in {:?} got {:?} want {:?}",
                    bad.map(|i| &src8[i / 3 * 3..i / 3 * 3 + 3]),
                    bad.map(|i| got8[i]),
                    bad.map(|i| want8[i]),
                );
                pairs += 1;
            }
        }
    }
    eprintln!("{pairs} transforms checked");
}

#[test]
fn rows_and_threads_give_the_codes_of_one_call() {
    let (a, b) = (IccProfile::srgb(), IccProfile::adobe_rgb());
    let src = random(3 * 70_000, 0xDEAD_BEEF);
    let whole = IccTransform::new(&a, &b, RenderingIntent::RelativeColorimetric).unwrap();
    let mut want = vec![0u16; src.len()];
    whole.transform_u16(&src, &mut want).unwrap();
    // Row by row on a fresh transform: the first rows go per pixel, the
    // later ones through the tables.
    let rows = IccTransform::new(&a, &b, RenderingIntent::RelativeColorimetric).unwrap();
    let mut got = vec![0u16; src.len()];
    for (s, d) in src.chunks(3 * 700).zip(got.chunks_mut(3 * 700)) {
        rows.transform_u16(s, d).unwrap();
    }
    assert_eq!(got, want);
    let opts = TransformOptions::new()
        .with_intent(RenderingIntent::RelativeColorimetric)
        .with_threads(5);
    let mt = IccTransform::with_options(&a, &b, opts).unwrap();
    got.fill(0);
    mt.transform_u16(&src, &mut got).unwrap();
    assert_eq!(got, want);
    // 8 bits, with a clone sharing the tables.
    let src8: Vec<u8> = src.iter().map(|v| (v >> 8) as u8).collect();
    let mut want8 = vec![0u8; src8.len()];
    whole.transform_u8(&src8, &mut want8).unwrap();
    let copy = whole.clone();
    let mut got8 = vec![0u8; src8.len()];
    for (s, d) in src8.chunks(3 * 33).zip(got8.chunks_mut(3 * 33)) {
        copy.transform_u8(s, d).unwrap();
    }
    assert_eq!(got8, want8);
    mt.transform_u8(&src8, &mut got8).unwrap();
    assert_eq!(got8, want8);
    // An identity transform returns its input.
    let id = IccTransform::new(&a, &a, RenderingIntent::RelativeColorimetric).unwrap();
    let all: Vec<u8> = (0..=255u8).flat_map(|v| [v, 255 - v, v ^ 0x55]).collect();
    let mut back = vec![0u8; all.len()];
    id.transform_u8(&all, &mut back).unwrap();
    assert_eq!(back, all);
    let mut back16 = vec![0u16; src.len()];
    id.transform_u16(&src, &mut back16).unwrap();
    assert_eq!(back16, src);
}
