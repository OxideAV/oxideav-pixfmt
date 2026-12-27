//! NamedColor profiles: the `namedColor2Type` list (ICC.1:2022 §8.9,
//! §10.17 Table 66) and its colours on another device.
#![cfg(feature = "icc")]

use oxideav_pixfmt::icc::{
    DataColorSpace, IccError, IccProfile, IccProfileBuilder, IccTransform, ProfileClass,
    RenderingIntent, TransformOptions,
};

fn sig(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

/// Legacy 16-bit PCSLAB (Tables 42 / 43): `L*` 100 = FF00h, `a*` / `b*`
/// 0 = 8000h, one unit = 256.
fn lab16(l: f64, a: f64, b: f64) -> [u16; 3] {
    [
        (l / 100.0 * 65280.0).round() as u16,
        ((a + 128.0) * 256.0).round() as u16,
        ((b + 128.0) * 256.0).round() as u16,
    ]
}

const COLOURS: [(&str, [f64; 3], [u16; 4]); 4] = [
    ("Paper", [100.0, 0.0, 0.0], [0, 0, 0, 0]),
    ("Warm Red", [55.0, 70.0, 52.0], [0, 52000, 58000, 0]),
    ("Deep Blue", [22.0, 18.0, -56.0], [65535, 50000, 0, 9000]),
    ("Mid Grey", [50.0, 0.0, 0.0], [0, 0, 0, 32768]),
];

fn named_lab(class: ProfileClass, device_coords: usize) -> IccProfileBuilder {
    let colours: Vec<(&str, [u16; 3], &[u16])> = COLOURS
        .iter()
        .map(|(n, lab, dev)| (*n, lab16(lab[0], lab[1], lab[2]), &dev[..]))
        .collect();
    IccProfileBuilder::new(class, DataColorSpace::Cmyk, DataColorSpace::Lab)
        .with_version(4, 0x40)
        .with_xyz(sig(b"wtpt"), [0.9642, 1.0, 0.8249])
        .with_tag(
            sig(b"ncl2"),
            IccProfileBuilder::named_color2_tag(
                0x1234_0000,
                "ACME ",
                " C",
                device_coords,
                &colours,
            ),
        )
}

#[test]
fn a_named_colour_list_reads_names_pcs_and_device_values() {
    let p = named_lab(ProfileClass::NamedColor, 4)
        .build_profile()
        .unwrap();
    let list = p.named_colors().expect("ncl2");
    assert_eq!(list.len(), 4);
    assert!(!list.is_empty());
    assert_eq!(list.vendor_flags(), 0x1234_0000);
    assert_eq!((list.prefix(), list.suffix()), ("ACME ", " C"));
    assert_eq!(list.device_channels(), 4);
    assert!(list.pcs_is_lab());
    for (i, (name, lab, dev)) in COLOURS.iter().enumerate() {
        assert_eq!(list.root_name(i), Some(*name));
        assert_eq!(list.name(i).unwrap(), format!("ACME {name} C"));
        assert_eq!(list.find(name), Some(i));
        assert_eq!(list.find(&format!("ACME {name} C")), Some(i));
        assert_eq!(list.device(i), Some(&dev[..]));
        assert_eq!(list.pcs_encoded(i), Some(lab16(lab[0], lab[1], lab[2])));
        let got = list.lab(i).unwrap();
        for c in 0..3 {
            // Within half a 16-bit step of `L*` (100 / 65280).
            assert!((got[c] - lab[c]).abs() < 1e-3, "{name}: {got:?}");
        }
    }
    // Table 14: the PCS white is X 0.9642, Y 1, Z 0.8249.
    let white = list.xyz(0).unwrap();
    for (w, want) in white.iter().zip([0.9642, 1.0, 0.8249]) {
        assert!((w - want).abs() < 1e-12);
    }
    assert_eq!(list.find("warm red"), None);
    assert_eq!(list.root_name(4), None);
    assert_eq!(list.lab(4), None);
    assert_eq!(list.device(4), None);
    // Without device coordinates only the PCS values are there.
    let bare = named_lab(ProfileClass::NamedColor, 0)
        .build_profile()
        .unwrap();
    let list = bare.named_colors().unwrap();
    assert_eq!((list.len(), list.device_channels()), (4, 0));
    assert_eq!(list.device(1), None);
    assert!((list.lab(1).unwrap()[1] - 70.0).abs() < 1e-9);
}

#[test]
fn pcsxyz_named_colours_use_the_u1fixed15_encoding() {
    // Table 11: 8000h = 1.0.
    let tag = IccProfileBuilder::named_color2_tag(
        0,
        "",
        "",
        3,
        &[
            ("white", [0x7B6B, 0x8000, 0x6996], &[65535, 65535, 65535]),
            ("half", [0x2000, 0x4000, 0x1000], &[1, 2, 3]),
        ],
    );
    let p = IccProfileBuilder::new(
        ProfileClass::NamedColor,
        DataColorSpace::Rgb,
        DataColorSpace::Xyz,
    )
    .with_tag(sig(b"ncl2"), tag)
    .build_profile()
    .unwrap();
    let list = p.named_colors().unwrap();
    assert!(!list.pcs_is_lab());
    assert_eq!(list.xyz(1), Some([0.25, 0.5, 0.125]));
    let lab = list.lab(0).unwrap();
    assert!((lab[0] - 100.0).abs() < 0.01 && lab[1].abs() < 0.02 && lab[2].abs() < 0.02);
    assert_eq!(list.device(1), Some(&[1u16, 2, 3][..]));
    assert_eq!(list.name(1).unwrap(), "half");
}

#[test]
fn a_named_colour_list_cannot_claim_more_than_its_tag_holds() {
    let good = named_lab(ProfileClass::NamedColor, 4).build();
    let p = IccProfile::parse(&good).unwrap();
    let e = p
        .tags()
        .iter()
        .find(|t| t.signature == sig(b"ncl2"))
        .unwrap();
    let at = e.offset as usize;
    // A count beyond the records present.
    for count in [5u32, 0x0100_0000, u32::MAX] {
        let mut bad = good.clone();
        bad[at + 12..at + 16].copy_from_slice(&count.to_be_bytes());
        assert_eq!(IccProfile::parse(&bad).err(), Some(IccError::Truncated));
    }
    // More device coordinates than a colour space has, or than fit.
    for coords in [16u32, 1 << 20, u32::MAX] {
        let mut bad = good.clone();
        bad[at + 16..at + 20].copy_from_slice(&coords.to_be_bytes());
        assert!(matches!(
            IccProfile::parse(&bad),
            Err(IccError::Malformed(_))
        ));
    }
    let mut bad = good.clone();
    bad[at + 16..at + 20].copy_from_slice(&15u32.to_be_bytes());
    assert_eq!(IccProfile::parse(&bad).err(), Some(IccError::Truncated));
    // Fewer colours than the data could hold is fine.
    let mut fewer = good.clone();
    fewer[at + 12..at + 16].copy_from_slice(&2u32.to_be_bytes());
    assert_eq!(
        IccProfile::parse(&fewer)
            .unwrap()
            .named_colors()
            .unwrap()
            .len(),
        2
    );
    // In another class the tag is not required: a broken one is ignored.
    let mut other = named_lab(ProfileClass::ColorSpace, 4).build();
    let q = IccProfile::parse(&other).unwrap();
    assert_eq!(q.named_colors().unwrap().len(), 4);
    let at = q
        .tags()
        .iter()
        .find(|t| t.signature == sig(b"ncl2"))
        .unwrap()
        .offset as usize;
    other[at + 12..at + 16].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(IccProfile::parse(&other).unwrap().named_colors().is_none());
    // Names are cut at the terminator and never read past 32 bytes.
    let mut unterminated = good.clone();
    for b in &mut unterminated[at + 84..at + 116] {
        *b = b'x';
    }
    let p = IccProfile::parse(&unterminated).unwrap();
    assert_eq!(
        p.named_colors().unwrap().root_name(0),
        Some(&"x".repeat(32)[..])
    );
}

#[test]
fn named_colours_render_through_a_destination_profile() {
    let named = named_lab(ProfileClass::NamedColor, 4)
        .build_profile()
        .unwrap();
    let srgb = IccProfile::srgb();
    let lab = IccProfile::lab_d50();
    for intent in [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
        RenderingIntent::Saturation,
        RenderingIntent::AbsoluteColorimetric,
    ] {
        let opts = TransformOptions::new().with_intent(intent);
        let got = IccTransform::named_colors_to_device(&named, &srgb, opts).unwrap();
        assert_eq!(got.len(), 4 * 3);
        // The same PCSLAB values through the CIELAB profile.
        let reference = IccTransform::new(&lab, &srgb, intent).unwrap();
        let list = named.named_colors().unwrap();
        for (i, (name, _, _)) in COLOURS.iter().enumerate() {
            let v = list.lab(i).unwrap();
            let enc = [v[0] / 100.0, (v[1] + 128.0) / 255.0, (v[2] + 128.0) / 255.0];
            let mut want = [0.0; 3];
            reference.transform_pixel(&enc, &mut want);
            for c in 0..3 {
                assert!(
                    (got[3 * i + c] - want[c]).abs() < 1e-9,
                    "{name} {intent:?}: {:?} vs {want:?}",
                    &got[3 * i..3 * i + 3]
                );
            }
        }
        // Paper white is display white, mid grey is neutral.
        assert!(got[..3].iter().all(|v| (v - 1.0).abs() < 1e-4), "{got:?}");
        assert!((got[9] - got[10]).abs() < 1e-4 && (got[10] - got[11]).abs() < 1e-4);
    }
    // Not a list, not a destination.
    let o = TransformOptions::new();
    assert!(IccTransform::named_colors_to_device(&srgb, &srgb, o).is_err());
    assert!(IccTransform::named_colors_to_device(&named, &named, o).is_err());
    // A NamedColor profile is not a transform endpoint.
    assert!(IccTransform::new(&named, &srgb, RenderingIntent::Perceptual).is_err());
}

/// The named-colour profile macOS ships, when present: parsed in full
/// and self-consistent (every stored device value is a web-safe step).
#[test]
fn system_named_colour_profile_parses() {
    let Ok(bytes) = std::fs::read("/Library/ColorSync/Profiles/WebSafeColors.icc") else {
        eprintln!("no system NamedColor profile; skipping");
        return;
    };
    let p = IccProfile::parse(&bytes).unwrap();
    assert_eq!(p.header().class, ProfileClass::NamedColor);
    let list = p.named_colors().expect("ncl2");
    eprintln!(
        "{} colours, {} device coordinates, prefix {:?} suffix {:?}, first {:?} {:?} {:?}",
        list.len(),
        list.device_channels(),
        list.prefix(),
        list.suffix(),
        list.name(0),
        list.lab(0),
        list.device(0)
    );
    assert!(!list.is_empty());
    for i in 0..list.len() {
        let lab = list.lab(i).unwrap();
        assert!((0.0..=100.5).contains(&lab[0]), "{i}: {lab:?}");
        assert_eq!(
            list.find(&list.name(i).unwrap()),
            list.find(list.root_name(i).unwrap())
        );
    }
    for (label, dst) in [
        ("synthesized sRGB", Some(IccProfile::srgb())),
        (
            "the system's Generic RGB profile",
            std::fs::read("/System/Library/ColorSync/Profiles/Generic RGB Profile.icc")
                .ok()
                .and_then(|b| IccProfile::parse(&b).ok()),
        ),
    ] {
        let Some(dst) = dst else { continue };
        let opts = TransformOptions::new().with_intent(RenderingIntent::RelativeColorimetric);
        let out = IccTransform::named_colors_to_device(&p, &dst, opts).unwrap();
        assert_eq!(out.len(), list.len() * 3);
        assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
        let mut worst: f64 = 0.0;
        for i in 0..list.len() {
            if let Some(d) = list.device(i) {
                for c in 0..3.min(d.len()) {
                    worst = worst.max((out[3 * i + c] - d[c] as f64 / 65535.0).abs());
                }
            }
        }
        eprintln!("PCS values on {label} vs the stored device values: worst {worst:.4}");
        // The list was made for a device close to the generic profile.
        if label.starts_with("the system") {
            assert!(worst < 0.05, "{worst}");
        }
    }
}
