//! Named colours: the `namedColor2Type` list of a NamedColor profile
//! (ICC.1:2022 §8.9, §9.2.37, §10.17 Table 66).

use super::IccError;
use super::lut::LutKind;
use super::pcs::{self, PcsKind};

/// Bytes before the first colour record (Table 66: signature, reserved,
/// vendor flag, count, device coordinate count, prefix, suffix).
const HEAD: usize = 84;
/// Root name (32 bytes) plus three 16-bit PCS coordinates.
const FIXED: usize = 38;
/// More device coordinates than any data colour space of Table 19 has.
const MAX_DEVICE_COORDS: usize = 15;

/// The colour list of a NamedColor profile (`ncl2`, ICC.1:2022 §10.17).
///
/// Every colour has a root name, a PCS value (media-relative
/// colorimetric, in the profile's PCS) and, when the list carries them,
/// the exact coordinates of the device the profile was made for. A
/// colour's full name is the list's prefix, its root name and the
/// list's suffix run together.
///
/// Obtained from [`IccProfile::named_colors`](super::IccProfile::named_colors).
#[derive(Clone, Debug, PartialEq)]
pub struct NamedColorList {
    vendor_flags: u32,
    prefix: String,
    suffix: String,
    pcs: PcsKind,
    device_coords: usize,
    names: Vec<String>,
    pcs_codes: Vec<[u16; 3]>,
    device: Vec<u16>,
}

/// A 32-byte, null-terminated name field. Bytes outside 7-bit ASCII
/// (which the type does not permit) are replaced.
fn name_field(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    b[..end]
        .iter()
        .map(|&c| {
            if c.is_ascii() {
                c as char
            } else {
                char::REPLACEMENT_CHARACTER
            }
        })
        .collect()
}

impl NamedColorList {
    /// Decode a `namedColor2Type` data element. `pcs` is the profile's
    /// PCS (the encoding of the PCS coordinates follows it).
    pub(crate) fn parse(t: &[u8], pcs: PcsKind) -> Result<Self, IccError> {
        if t.len() < HEAD {
            return Err(IccError::Truncated);
        }
        if &t[0..4] != b"ncl2" {
            return Err(IccError::Malformed("unexpected tag type"));
        }
        let word = |o: usize| u32::from_be_bytes([t[o], t[o + 1], t[o + 2], t[o + 3]]);
        let vendor_flags = word(8);
        let count = word(12) as usize;
        let device_coords = word(16) as usize;
        if device_coords > MAX_DEVICE_COORDS {
            return Err(IccError::Malformed("named colour device coordinates"));
        }
        let record = FIXED + 2 * device_coords;
        // The records must be present: the count is bounded by the tag.
        if count > (t.len() - HEAD) / record {
            return Err(IccError::Truncated);
        }
        let mut names = Vec::with_capacity(count);
        let mut pcs_codes = Vec::with_capacity(count);
        let mut device = Vec::with_capacity(count * device_coords);
        for r in t[HEAD..HEAD + count * record].chunks_exact(record) {
            names.push(name_field(&r[..32]));
            let code = |k: usize| u16::from_be_bytes([r[32 + 2 * k], r[33 + 2 * k]]);
            pcs_codes.push([code(0), code(1), code(2)]);
            device.extend((3..3 + device_coords).map(code));
        }
        Ok(Self {
            vendor_flags,
            prefix: name_field(&t[20..52]),
            suffix: name_field(&t[52..84]),
            pcs,
            device_coords,
            names,
            pcs_codes,
            device,
        })
    }

    /// Number of colours.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Whether the list holds no colour.
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// The vendor-specific flag word (bytes 8–11).
    pub fn vendor_flags(&self) -> u32 {
        self.vendor_flags
    }

    /// The prefix shared by every colour name.
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// The suffix shared by every colour name.
    pub fn suffix(&self) -> &str {
        &self.suffix
    }

    /// Device coordinates stored per colour (0 when the list has none).
    pub fn device_channels(&self) -> usize {
        self.device_coords
    }

    /// The root name of colour `index`.
    pub fn root_name(&self, index: usize) -> Option<&str> {
        self.names.get(index).map(String::as_str)
    }

    /// The full name of colour `index`: prefix, root name, suffix.
    pub fn name(&self, index: usize) -> Option<String> {
        let root = self.names.get(index)?;
        Some(format!("{}{}{}", self.prefix, root, self.suffix))
    }

    /// The index of the first colour whose full name, or failing that
    /// whose root name, is exactly `name`.
    pub fn find(&self, name: &str) -> Option<usize> {
        let full = name
            .strip_prefix(self.prefix.as_str())
            .and_then(|n| n.strip_suffix(self.suffix.as_str()));
        if let Some(root) = full
            && let Some(i) = self.names.iter().position(|n| n == root)
        {
            return Some(i);
        }
        self.names.iter().position(|n| n == name)
    }

    /// The stored 16-bit PCS coordinates of colour `index`: PCSXYZ
    /// (`8000h` = 1.0) or the legacy 16-bit PCSLAB encoding of Tables
    /// 42 / 43, by the profile's PCS.
    pub fn pcs_encoded(&self, index: usize) -> Option<[u16; 3]> {
        self.pcs_codes.get(index).copied()
    }

    /// Whether the PCS coordinates are PCSLAB (otherwise PCSXYZ).
    pub fn pcs_is_lab(&self) -> bool {
        self.pcs == PcsKind::Lab
    }

    /// Colour `index` in the connection space, with its encoding.
    pub(crate) fn pcs_value(&self, index: usize) -> Option<([f64; 3], PcsKind)> {
        let c = self.pcs_codes.get(index)?;
        let n = [
            c[0] as f64 / 65535.0,
            c[1] as f64 / 65535.0,
            c[2] as f64 / 65535.0,
        ];
        Some((pcs::decode_pcs(self.pcs, LutKind::Lut16, n), self.pcs))
    }

    /// Colour `index` as PCSLAB (`L*`, `a*`, `b*`; D50, media-relative).
    pub fn lab(&self, index: usize) -> Option<[f64; 3]> {
        let (v, kind) = self.pcs_value(index)?;
        Some(match kind {
            PcsKind::Lab => v,
            PcsKind::Xyz => pcs::xyz_to_lab(v),
        })
    }

    /// Colour `index` as PCSXYZ (D50, media-relative, `Y` = 1 at the
    /// media white).
    pub fn xyz(&self, index: usize) -> Option<[f64; 3]> {
        let (v, kind) = self.pcs_value(index)?;
        Some(match kind {
            PcsKind::Xyz => v,
            PcsKind::Lab => pcs::lab_to_xyz(v),
        })
    }

    /// The exact device coordinates of colour `index` (`0` = minimum,
    /// `FFFFh` = maximum of each coordinate), when the list has them.
    pub fn device(&self, index: usize) -> Option<&[u16]> {
        if self.device_coords == 0 || index >= self.names.len() {
            return None;
        }
        let at = index * self.device_coords;
        self.device.get(at..at + self.device_coords)
    }
}
