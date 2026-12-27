//! Black-point compensation (`TransformOptions::with_black_point_compensation`):
//! the ICC.1:2022 §6.3.4.3 linear scaling in PCSXYZ with the blacks of
//! the two profiles.
#![cfg(feature = "icc")]

use oxideav_pixfmt::icc::{
    Curve, DataColorSpace, IccProfile, IccProfileBuilder, IccTransform, ProfileClass,
    RenderingIntent, TransformOptions, lab_to_xyz, xyz_to_lab,
};

fn sig(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

/// `L*` of the darkest colour of the synthetic printer below: 10, as
/// the 16-bit curve entry stores it.
const BLACK_L: f64 = 6554.0 / 65535.0 * 100.0;

/// A "printer" whose device values are PCSLAB with a lifted black:
/// device 0 is `L*` 10, device 1 is `L*` 100, linear in between; `a*` /
/// `b*` pass through.
fn lifted_printer() -> IccProfile {
    let lo = BLACK_L / 100.0;
    let id = Curve::Identity;
    let to_pcs = Curve::Sampled(vec![lo, 1.0]);
    // The inverse, flat below the black: 0 up to `lo`, then linear.
    let from_pcs = Curve::Sampled(
        (0..=10)
            .map(|k| ((k as f64 / 10.0 - lo) / (1.0 - lo)).max(0.0))
            .collect(),
    );
    IccProfileBuilder::new(
        ProfileClass::Output,
        DataColorSpace::Rgb,
        DataColorSpace::Lab,
    )
    .with_xyz(sig(b"wtpt"), [0.9642, 1.0, 0.8249])
    .with_tag(
        sig(b"A2B0"),
        IccProfileBuilder::b_curves_lut_tag(true, &[to_pcs, id.clone(), id.clone()]),
    )
    .with_tag(
        sig(b"B2A0"),
        IccProfileBuilder::b_curves_lut_tag(false, &[from_pcs, id.clone(), id]),
    )
    .build_profile()
    .unwrap()
}

fn opts(intent: RenderingIntent, bpc: bool) -> TransformOptions {
    TransformOptions::new()
        .with_intent(intent)
        .with_black_point_compensation(bpc)
}

fn run(t: &IccTransform, px: [f64; 3]) -> [f64; 3] {
    let mut o = [0.0; 3];
    t.transform_pixel(&px, &mut o);
    o
}

/// Table 12 / 13 normalisation of PCSLAB.
fn enc(lab: [f64; 3]) -> [f64; 3] {
    [
        lab[0] / 100.0,
        (lab[1] + 128.0) / 255.0,
        (lab[2] + 128.0) / 255.0,
    ]
}

const REL: RenderingIntent = RenderingIntent::RelativeColorimetric;

#[test]
fn compensation_maps_black_to_black_and_keeps_white() {
    let lab = IccProfile::lab_d50();
    let printer = lifted_printer();
    let plain = IccTransform::with_options(&lab, &printer, opts(REL, false)).unwrap();
    let comp = IccTransform::with_options(&lab, &printer, opts(REL, true)).unwrap();
    // Without compensation every tone below the printer's black clips.
    for l in [0.0, 3.0, 9.0] {
        assert!(run(&plain, enc([l, 0.0, 0.0]))[0].abs() < 1e-9);
    }
    // With it: X' = g·X + (1 − g)·Xw, g = 1 − Y(black).
    let yd = lab_to_xyz([BLACK_L, 0.0, 0.0])[1];
    let g = 1.0 - yd;
    for src in [
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [9.0, 0.0, 0.0],
        [50.0, 0.0, 0.0],
        [40.0, 30.0, -20.0],
        [80.0, -15.0, 60.0],
        [100.0, 0.0, 0.0],
    ] {
        let xyz = lab_to_xyz(src);
        let white = lab_to_xyz([100.0, 0.0, 0.0]);
        let want = xyz_to_lab([
            g * xyz[0] + (1.0 - g) * white[0],
            g * xyz[1] + (1.0 - g) * white[1],
            g * xyz[2] + (1.0 - g) * white[2],
        ]);
        let dev = run(&comp, enc(src));
        let want_dev = [
            (want[0] - BLACK_L) / (100.0 - BLACK_L),
            (want[1] + 128.0) / 255.0,
            (want[2] + 128.0) / 255.0,
        ];
        for c in 0..3 {
            assert!(
                // The inverse curve is a 16-bit table.
                (dev[c] - want_dev[c]).abs() < 1e-4,
                "{src:?}: {dev:?} vs {want_dev:?}"
            );
        }
    }
    // Black lands on the printer's black, white on its white, greys
    // stay grey and distinct.
    assert!(run(&comp, enc([0.0, 0.0, 0.0]))[0].abs() < 1e-4);
    assert!((run(&comp, enc([100.0, 0.0, 0.0]))[0] - 1.0).abs() < 1e-9);
    let (a, b) = (
        run(&comp, enc([3.0, 0.0, 0.0])),
        run(&comp, enc([9.0, 0.0, 0.0])),
    );
    assert!(a[0] > 1e-3 && b[0] > a[0] + 1e-3, "{a:?} {b:?}");
    assert!((a[1] - 128.0 / 255.0).abs() < 1e-6 && (a[2] - 128.0 / 255.0).abs() < 1e-6);
}

#[test]
fn compensation_out_of_a_lifted_source_reaches_black() {
    let lab = IccProfile::lab_d50();
    let printer = lifted_printer();
    let plain = IccTransform::with_options(&printer, &lab, opts(REL, false)).unwrap();
    let comp = IccTransform::with_options(&printer, &lab, opts(REL, true)).unwrap();
    let neutral = 128.0 / 255.0;
    assert!((run(&plain, [0.0, neutral, neutral])[0] - BLACK_L / 100.0).abs() < 1e-9);
    let black = run(&comp, [0.0, neutral, neutral]);
    assert!(black[0].abs() < 1e-4, "{black:?}");
    assert!((black[1] - neutral).abs() < 1e-6 && (black[2] - neutral).abs() < 1e-6);
    let white = run(&comp, [1.0, neutral, neutral]);
    assert!((white[0] - 1.0).abs() < 1e-9, "{white:?}");
    // There and back again is the identity where nothing clips.
    let there = IccTransform::with_options(&lab, &printer, opts(REL, true)).unwrap();
    for src in [[2.0, 0.0, 0.0], [35.0, 20.0, -40.0], [90.0, -5.0, 5.0]] {
        let back = run(&comp, run(&there, enc(src)));
        let want = enc(src);
        for c in 0..3 {
            assert!((back[c] - want[c]).abs() < 1e-4, "{src:?}: {back:?}");
        }
    }
}

#[test]
fn compensation_changes_nothing_when_the_blacks_agree_or_the_intent_is_not_relative() {
    let lab = IccProfile::lab_d50();
    let printer = lifted_printer();
    let srgb = IccProfile::srgb();
    let p3 = IccProfile::display_p3();
    let probes = [
        [0.0, 0.5, 0.5],
        [0.02, 0.4, 0.6],
        [0.3, 0.7, 0.2],
        [1.0, 0.5, 0.5],
    ];
    let same = |a: &IccProfile, b: &IccProfile, intent| {
        let off = IccTransform::with_options(a, b, opts(intent, false)).unwrap();
        let on = IccTransform::with_options(a, b, opts(intent, true)).unwrap();
        probes.iter().all(|p| run(&off, *p) == run(&on, *p))
    };
    // Matrix/TRC models have a zero black; equal blacks cancel.
    assert!(same(&srgb, &p3, REL));
    assert!(same(&printer, &printer, REL));
    // Only the media-relative colorimetric intent is compensated.
    for intent in [
        RenderingIntent::Perceptual,
        RenderingIntent::Saturation,
        RenderingIntent::AbsoluteColorimetric,
    ] {
        assert!(same(&lab, &printer, intent), "{intent:?}");
        assert!(same(&printer, &srgb, intent), "{intent:?}");
    }
    assert!(!same(&lab, &printer, REL));
    assert!(!same(&printer, &srgb, REL));
    // The buffer paths and a precomputed table carry it too.
    let t = IccTransform::with_options(&printer, &srgb, opts(REL, true)).unwrap();
    let mut out = [0u8; 3];
    t.transform_u8(&[0, 128, 128], &mut out).unwrap();
    assert_eq!(out, [0, 0, 0]);
    let mut out16 = [0u16; 3];
    t.precompute(17)
        .unwrap()
        .transform_u16(&[0, 32896, 32896], &mut out16)
        .unwrap();
    // (the neutral a* / b* sit between two nodes of the 17-point grid)
    assert!(out16.iter().all(|v| *v < 600), "{out16:?}");
    let plain = IccTransform::with_options(&printer, &srgb, opts(REL, false)).unwrap();
    plain.transform_u8(&[0, 128, 128], &mut out).unwrap();
    assert!(out.iter().all(|v| *v > 20), "{out:?}");
    let mut plain16 = [0u16; 3];
    plain
        .transform_u16(&[0, 32896, 32896], &mut plain16)
        .unwrap();
    assert!(plain16.iter().all(|v| *v > 6000), "{plain16:?}");
}
