# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.17](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.16...v0.1.17) - 2027-01-01

### Other

- cross-check packed RGB endianness and integer Q16 colour conversions

## [0.1.16](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.15...v0.1.16) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.1.15](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.14...v0.1.15) - 2026-12-27

### Other

- measured figures of the matrix/TRC table route
- table route for matrix/TRC transforms on integer buffers; docs
- NamedColor profiles, DeviceLinks inside chains, black-point compensation

### Added

- *(icc)* NamedColor profiles (ICC.1:2022 §8.9): the `namedColor2Type` list (§10.17 Table 66) is parsed into `NamedColorList` — `IccProfile::named_colors()`; prefix / suffix, `root_name` / `name` / `find`, `pcs_encoded` / `lab` / `xyz` (PCSXYZ or the legacy 16-bit PCSLAB of Tables 42 / 43), `device` coordinates. The colour count and the device coordinate count are checked against the tag's own size before anything is allocated. `IccTransform::named_colors_to_device(&named, &dst, opts)` renders the list through another profile's PCS → device transform; `IccProfileBuilder::named_color2_tag` writes the tag. `tests/icc_named.rs` (#15)
- *(icc)* DeviceLink profiles inside `IccTransform::chain`, at any position: the chain carries either a PCS colour or device values; a link connects to the device profile before it (same data colour space) or, when it starts or ends in `Lab ` / `XYZ `, to the connection space; a device profile after a link reads the link's output. Chains that do not connect are `IccError::Unsupported` (#15)
- *(icc)* `TransformOptions::with_black_point_compensation(true)` for the media-relative colorimetric intent: the §6.3.4.3 linear scaling in PCSXYZ (PCS white fixed) from the source profile's black to the destination's, each black being what the profile returns for PCS black through its own transforms (or its darkest device corner when it has no PCS → device transform). Against the black-box validator's `-black-point-compensation` on the system CLUT printer profile: sRGB / Gray → CMYK within 0.038 ΔE2000, CMYK → sRGB / Gray within 0.60 (the 4-D table's interpolation residual). ISO 18619 is not staged, so the perceptual and saturation intents are left alone (#15)

### Performance

- *(icc)* matrix/TRC → matrix/TRC transforms on 8- and 16-bit buffers run through tables kept in the transform (built once, after its first 256 / 32 768 pixels, shared by clones): the tone curves per input code, and the output code found among the destination curve's values at the code boundaries instead of evaluating the Annex F.1 inverse per sample. Same codes as the per-pixel route (`tests/icc_shaper.rs`). sRGB → Display P3, 1 MP, serial, Apple M4 Max on a shared machine: 8-bit 48.8 → 8.4 ms, 16-bit 53.0 → 13.0 ms; on the host's threads 7.0 → 1.7 ms and 9.4 → 3.1 ms. The other paths of `icc_transform` and all of `colorspace_models` and `yuv_rgb` run the code they ran before

## [0.1.14](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.13...v0.1.14) - 2026-12-13

### Added

- *(icc)* opt-in black-point adjustment for pre-version-4 perceptual tables (ICC.1:2022 §6.3.4.3)
- *(icc)* tetrahedral CLUT interpolation, precomputed device-link tables, execution-budget hook, transform fuzz target
- *(colorspace)* ModelConverter — planned model-to-model conversions over f32 / f64 / 8-bit / 16-bit buffers
- *(colorspace)* CIELUV / LCh(uv), Jzazbz, scRGB, narrow-range Y'CbCr, PhotoYCC, Cineon log, named cone matrices; broadcast matrices from their standards

### Other

- update README examples to use current public APIs
- Repair rustdoc links and mark literal notation as code
- float comparisons that hold under Miri's perturbed powf; checked table-size arithmetic in IccTransform::precompute
- measured ModelConverter and ICC table speed in the README and changelog
- clippy 1.100 needless_range_loop — iterate planes and samples directly

### Added

- *(colorspace)* `ColorModel::Luv(_)` / `Lchuv(_)` (CIE 1976 L\*u\*v\*, CIE 15 §8.2.2; `xyz_to_luv` / `luv_to_xyz`), the hue-first cylindrical forms `HclAb(_)` / `HclUv(_)`, `Jzazbz(nits)` / `JzCzhz(nits)` (Safdar et al. 2017 on absolute D65 XYZ; `xyz_abs_to_jzazbz` / `jzazbz_to_xyz_abs`), `ScRgb` (IEC 61966-2-2), narrow-range `YCbCrLimited(_)` (H.273 equations 41–43 as 8-bit codes / 255), `PhotoYcc` (Kodak Photo CD; `linear_rgb_to_photoycc` / `photoycc_to_linear_rgb`), `Log(CineonLog)` (Cineon printing density, 685 / 95 / 0.6 / 0.002) and `LmsOf(ConeResponse)` with the CAT02, Bradford and Hunt–Pointer–Estevez matrices. All round-trip sRGB within ±1 LSB at 16 bits; analytic spot values for white, black, mid grey and the primaries in `tests/colorspace_models.rs`

- *(colorspace)* `ModelConverter`: a conversion between any two colour models planned once (matrices derived and inverted at construction, same-domain models fused into one 3 × 3) and run over interleaved `f64` / `f32` / 8-bit / 16-bit buffers, with `with_channels` (alpha / padding copied through), `with_gamut(GamutPolicy::Preserve | Clamp)`, and `with_threads` / `with_execution` (serial default, identical output). Integer buffers follow `ColorModel::component_ranges()`; a plain sRGB source is linearised through an exact per-code table and a plain sRGB destination encoded through a piecewise-linear table with error below 2e-6 (0.13 of a 16-bit code). `tests/colorspace_rows.rs`; `benches/colorspace_models.rs`

- *(icc)* `ClutInterpolation::Tetrahedral` via `TransformOptions::with_interpolation`: simplex interpolation of the integer CLUT tags for any number of inputs (the `n + 1` cell corners along the diagonal, ordered by descending fraction) next to the default multilinear; both exact on grid points. Brings the 9-point Generic CMYK table from 1.19 to 0.41 ΔE2000 of the black-box validator
- *(icc)* `IccTransform::precompute(grid)`: any transform with 1–4 input channels sampled on a regular grid into an in-memory device-link table (at most 2²⁴ values, built on the transform's thread budget) and run by simplex interpolation on 8-bit / 16-bit / `f32` buffers; `is_precomputed()`. Measured error against the exact transform in the README
- *(icc)* `TransformOptions::with_legacy_perceptual_black(true)`: the ICC.1:2022 §6.3.4.3 black-point adjustment for perceptual lookup tables of pre-version-4 profiles (zero-based PCS black mapped linearly in XYZ onto the Table 16 black, white unchanged; inverse into a destination table). Off by default
- *(icc)* `TransformOptions::with_execution(&ExecutionContext)`; `IccTransform::device_link_with(profile, options)`
- *(fuzz)* `icc_transform` harness: fuzz-chosen intent / interpolation / threads / table grid over a parsed profile as source, destination, chain member and DeviceLink, through every buffer path and the precomputed table
- *(bench)* `icc_transform` (matrix/TRC and CLUT profiles, exact / tetrahedral / precomputed, 1 MP and 12 MP)

### Performance

- *(colorspace)* `ModelConverter` against the per-colour `ColorModel::convert` loop, 1 MP serial (Apple M4 Max, shared machine, best of three): sRGB → XYZ 36.3 ms → 4.8 ms at 8 bits (29.6 ms `f32`), sRGB → CIELAB 83.9 → 13.9 ms (54.5 ms `f32`), CIELAB → sRGB 165 → 20.8 ms (44.6 ms `f32`), sRGB → Y′CbCr 8.6 → 2.4 ms `f32`; with the host's threads 1.1 / 2.4 / 2.8 / 0.7 ms
- *(icc)* precomputed tables, 1 MP 8-bit serial: sRGB → Display P3 98 → 22.7 ms, sRGB → Generic CMYK 118 → 28.7 ms, Generic CMYK → sRGB 294 → 36.6 ms (4.0 / 4.6 / 4.4 ms on the host's threads); tetrahedral interpolation alone 294 → 171 ms on the 4-D table

### Changed

- *(colorspace)* `ColorModel::Yuv`, `Yiq` and `YDbDr` are now built from the constants of their broadcast standards on the 0.299 / 0.587 / 0.114 luma (`U = 0.436·(B′ − Y′) / 0.886`, `V = 0.615·(R′ − Y′) / 0.701`; I / Q the 33° rotation; `Db = 1.505·(B′ − Y′)`, `Dr = −1.902·(R′ − Y′)`) instead of matrices measured from a black-box tool; values move by up to 5e-4. `ColorModel::Lms` is named as the CIECAM02 `M_CAT02` matrix (same numbers)

## [0.1.13](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.12...v0.1.13) - 2026-11-07

### Added

- *(icc)* IccTransform::chain — Abstract profiles and device profiles in the middle ([#15](https://github.com/OxideAV/oxideav-pixfmt/pull/15))
- *(icc)* multiProcessElementsType (DToBx / BToDx) float tags ([#15](https://github.com/OxideAV/oxideav-pixfmt/pull/15))
- *(colorspace)* HSV / HSB, HSI, HCL, HCLp, Y′IQ, Y′UV, Y′DbDr, Ohta and LMS colour models ([#15](https://github.com/OxideAV/oxideav-pixfmt/pull/15))

### Fixed

- *(icc)* bound the values an mpet tag may decode by its own size ([#15](https://github.com/OxideAV/oxideav-pixfmt/pull/15))

### Other

- *(colorspace)* CIEDE2000 identity within 1e-12, not exactly zero
- API hygiene: non_exhaustive option/info records + enums, hide kernel modules

### Added

- `ConvertOptions::new` plus `with_dither` / `with_palette` / `with_color_space` builders.
- `PaletteGenOptions::new` plus `with_strategy` / `with_max_colors` / `with_transparency` builders.
- *(colorspace)* `ColorModel::Hsv` (HSV / HSB), `Hsi`, `Hcl(_)`, `Hclp(_)`, `Yiq`, `Yuv`, `YDbDr`, `Ohta` and `Lms`, with `rgb_to_hsv` / `hsv_to_rgb`, `rgb_to_hsi` / `hsi_to_rgb`, `rgb_to_hcl` / `hcl_to_rgb` and the gamut-keeping `hclp_to_rgb`. Hue models from the Khronos Data Format 1.4 §5.5.8–5.5.11 hexagonal / angular hue; the Y′IQ / Y′UV / Y′DbDr / LMS matrices measured from black-box `magick -colorspace` output. All round-trip sRGB within ±1 LSB at 16 bits and match `magick -colorspace X` within 1e-6 (hue and broadcast models), 1e-5 (OHTA) and 1e-4 (LMS); `tests/colorspace_magick_crosscheck.rs` now checks the way back to sRGB too (#15)
- *(icc)* `multiProcessElementsType` evaluation (ICC.1:2022 §10.16): `DToB0..3` / `BToD0..3` float tags with `curf` segmented curves (`parf` function types 0–2 and `samf` sampled segments), `matf` matrices with offsets, float `clut` and the `bACS` / `eACS` pass-throughs, unclipped between elements. They take precedence over the integer tags (§8.10.2 a), §8.10.3 a) for a DeviceLink's `DToB0`); DToB3 / BToD3 are used as ICC-absolute without media-white rescaling; a tag with an unknown element or that does not parse is skipped and the integer tags are used. `IccProfile::has_float_to_pcs` / `has_float_from_pcs`. `tests/icc_mpet.rs` matches `magick -profile a -profile b` within 1 / 65535 (#15)
- *(icc)* `IccTransform::chain(&[&IccProfile], TransformOptions)`: transforms through more than two profiles. Abstract profiles (ICC.1:2022 §8.8) run their DToB0 / AToB0 PCS → PCS (§8.10.3), with Lab or XYZ on either side; device profiles in the middle are passed through (PCS → device → PCS, e.g. a print simulation); under ICC-absolute every step into a device profile rescales by the media whites around it (§6.2.3). `with_options` is the two-profile chain. A three-profile chain matches `magick -profile a -profile b -profile c` within 1 / 65535 (`tests/icc_chain.rs`) (#15)

### Changed

- `#[non_exhaustive]` on the `Dither`, `ColorSpace`, `PaletteStrategy` and `TransferFunction` enums and on the `FrameInfo`, `FormatInfo`, `ConvertOptions` and `PaletteGenOptions` records. Build them with `FrameInfo::new`, `FormatInfo::of`, `Default` / `new()` and the `with_*` builders. `RenderingIntent` stays exhaustive (ICC.1 Table 23 fixes its four values).
- `#[doc(hidden)]` on the internal kernel modules `cmyk`, `dither`, `float`, `gray`, `packed16`, `pal8`, `rgb` and `yuv`. They stay `pub` for the crate's tests and benches; reach the conversions through `convert` / `convert_with`.

## [0.1.12](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.11...v0.1.12) - 2026-10-24

### Added

- *(icc)* DeviceLink transforms, VideoFrame integration, threads and tabulated input curves
- *(colorspace)* ColorModel — linear sRGB, XYZ, xyY, Lab / LCh, Oklab / OkLCh, HSL, HWB, CMY / CMYK, gray, Y'PbPr / Y'CbCr
- *(icc)* ICC v2/v4 profile parsing and profile-to-profile transforms behind the `icc` feature
- *(convert)* core 0.1.41 packed RGB tier — 16-bit words + padded 32-bit layouts close the 82-format matrix

### Fixed

- unsafe blocks in x86_64 SIMD paths (edition 2024 unsafe_op_in_unsafe_fn)
- *(rgb)* enumerate the AVX2 fill-swizzle mask lanes (clippy 1.99 needless_range_loop on the x86_64 cfg)

### Other

- edition 2024, MSRV 1.95
- *(crosscheck)* the eight words and the padded layouts against the black-box validator; ordered dither on row bands
- the 82-format matrix, the packed 16-bit word rules and the padded layouts in the README and crate doc
- *(packed16)* monomorphised word kernels, branch-free fill swizzles, banded packed rows, alpha-less 8-bit pivot order

### Added

- *(icc)* new `icc` module behind the non-default `icc` feature (no new dependencies; the default build is unchanged): ICC v2 / v4 profile parsing and profile-to-profile transforms, clean-room from ICC.1:2022 (profile version 4.4). Header and tag table (§7.2 / §7.3), matrix/TRC and grayTRC models with the Annex F.1 inversion rules, `curv` and all five `para` functions, `mft1` / `mft2` (legacy 16-bit PCSLAB) / `mAB ` / `mBA ` LUTs with multilinear CLUTs, PCSXYZ ↔ PCSLAB (§6.4 / Annex A), the four rendering intents with the §8.10.2 tag fallback and ICC-absolute media-white scaling (§6.2.3; a display's media white is the PCS white per §9.2.36). `IccTransform::transform_{u8,u16,f32,pixel}` over RGB, CMYK, Gray, Lab, XYZ and n-colour device spaces (issue #15)
- *(icc)* `IccTransform::device_link` (a DeviceLink's AToB0, §8.6); `transform_frame` / `frame_profile` / `frame_formats` run a transform over packed gray / RGB / CMYK `VideoFrame`s (8-bit, 16-bit, f32; alpha carried or synthesised; the `BlobKind::ICC` blob replaced); `TransformOptions::with_threads` (scoped threads, identical output)
- *(icc)* the 8-bit and large 16-bit buffer paths tabulate the first-stage curves per input code and the CLUT walks only the cell's live dimensions: 1 MP 8-bit sRGB → P3 110 → 59 ms, sRGB → Generic CMYK 348 → 100 ms, Generic CMYK → sRGB 525 → 187 ms (serial, Apple M4 Max)
- *(icc)* `IccProfileBuilder` (profile writer) and synthesized v4 profiles: `IccProfile::srgb()`, `display_p3()`, `adobe_rgb()`, `rec2020()`, `prophoto()` (colorants Bradford-adapted to the D50 PCS per Annex E), `gray(curve)`, `lab_d50()`
- *(colorspace)* `ColorModel`: gamma-encoded sRGB ↔ linear sRGB, XYZ (D65 / Bradford D50), xyY, CIELAB and LCh(ab) (D65 or D50 white), Oklab, OkLCh, HSL, HWB, CMY, gray / linear gray, Y′PbPr and full-range Y′CbCr on `f64`; device CMYK with black generation / undercolour removal (`rgb_to_cmyk_with`, ISO 32000-2 §10.4.2) and the per-model building blocks. Round trips within ±1 LSB at 16 bits; `tests/colorspace_magick_crosscheck.rs` matches `magick -colorspace` within 1e-4 (issue #15)
- *(colorspace)* new module: `RgbPrimaries` (BT.709, BT.2020, Display P3, Adobe RGB, ProPhoto) with the Khronos Data Format §14 RGB → XYZ derivation, the linearised Bradford adaptation of ICC.1 Annex E, and `delta_e2000` (CSS Color 4 §20.2)
- *(tests)* `icc_profiles` (writer round trip, malformed-input errors, sRGB against the CSS Color 4 matrices, 16-bit matrix/TRC round trips, grayTRC model, absolute-intent scaling), `icc_lut_profiles` (synthesized `mAB ` / `mft2` / 8-bit-CLUT / 4-D CMYK profiles against the matrix model and round trips), and the black-box `icc_magick_crosscheck` (`magick -profile a -profile b`, CIEDE2000; see the README table)
- *(fuzz)* `icc_profile` harness: arbitrary bytes into the parser, transforms between whatever parses

- *(convert)* the twelve oxideav-core 0.1.41 packed RGB layouts join the closed matrix: the 16-bit `Rgb555Le/Be` / `Bgr555Le/Be` / `Rgb565Le/Be` / `Bgr565Le/Be` words and the padded `Rgbx` / `Bgrx` / `Xrgb` / `Xbgr`. A computed packed-RGB tier makes every pair between the twelve and the single-plane 8-bit family (`Rgb24` / `Bgr24` / `Rgba` / `Bgra` / `Argb` / `Abgr`), each other, `Gray8` and `Pal8` direct, and the padded four direct to and from every planar YUV(A) family member through the `Rgb24` engine. 82 formats, **all 82 × 81 = 6642 ordered pairs** convert (2368 direct, was 1820 of 4830); route-depth audit still at zero violations
- *(packed16)* new module: `Packed16Layout` (bit positions, green width, byte order; `of(PixelFormat)` and the eight constants), the replication widen (`(v << 3) | (v >> 2)`, `(v << 2) | (v >> 4)`) and truncating quantiser (`v >> 3`, `v >> 2`) — exact round trips, and a 5-5-5 ↔ 5-6-5 relayout byte-identical to staging through 8 bits — plus tight-row kernels. The 5-5-5 top bit is written 0 and ignored on read (the core ruling)
- *(packed16)* `ConvertOptions::dither` now reaches the 16-bit quantiser: `Bayer8x8` adds `(BAYER8[y & 7][x & 7] · (256 >> bits)) >> 6` before the truncation, `FloydSteinberg` diffuses the integer residual 7/16 right, 3/16 below-left, 5/16 below and the exact remainder below-right; both pinned bit-for-bit in `tests/packed16_words.rs`
- *(rgb)* `swizzle4_fill` / `rgb3_to_rgba4_fill` (constant fourth lane; AVX2 twins of the permutation paths) and the `RGBX_POS` / `BGRX_POS` / `XRGB_POS` / `XBGR_POS` positions; `Rgb3` / `Rgba4` derive `Debug` / `PartialEq` / `Eq`. The padding byte is written 0 and never read; a padded → alpha move synthesises opaque alpha
- *(format_info)* descriptors for the twelve (`bit_depth` 5 / 6 for the words — the widest component — and 8 for the padded four; no alpha)
- *(fuzz)* the geometry harness builds the twelve as sources (words at odd offsets on padded strides, junk padding bytes)
- *(tests)* `packed16_words` (16 tests: bit-layout pins against the core variant table, every word round-tripping through `Rgb24`, relayout parity with staging, the four-byte orders, `Gray8` / `Pal8` hops, both dither pins, odd widths on odd strides, thread parity, short planes), `padded_rgb` (9 tests), and two black-box validator crosschecks: the eight words widened to `rgb24` by both sides within ±2 with the pure-component words exact, and the padded layouts exact in both directions

### Performance

- *(packed16)* the word kernels are monomorphised on the green width, the word's byte order and the 8-bit side's byte order (`Rgb24` / `Bgr24`; `Rgba` / `Bgra` / `Argb` / `Abgr` positions, shared by the padded layouts), so the interleaved loads / stores vectorise: 12 MP `Rgb565Le → Rgb24` 7.8 → 1.2 ms serial (0.51 ms on the row bands), `→ Bgra` 8.7 → 1.6 ms, `Rgb24 → Rgb565Le` 1.9 → 1.3 ms (Apple M4 Max; `cargo bench --features bench --bench packed_rgb_12mp`)
- *(rgb)* the scalar 3 → 4 promote and the fill swizzles select the constant lane instead of branching per lane: 12 MP `Rgb24 → Bgrx` / `Rgb24 → Rgba` 10.1 → 1.2 ms serial on aarch64
- *(convert)* the historical swizzle / promote / demote / grey-broadcast rows and every `packed_map` row (Ya8 / Ya16Le / CMYK / deep packed) now run on the row-band driver: byte-identical, and threaded under a `ConvertContext` execution budget (`Bgrx → Rgb24` 2.6 → 0.57 ms at 12 MP with the host budget)
- *(packed16)* the ordered dither runs on row bands (its threshold is a function of the picture position only): 12 MP `Rgb24 → Rgb565Le` under `Bayer8x8` 13.7 ms serial → 1.8 ms with the host budget, same bytes; `quantise_rows_at` takes the band's first row
- *(convert)* an 8-bit RGB pivot order for alpha-less endpoints (`Rgb24` before `Rgba`): `Yuv420P → Rgb565Le` 10.3 → 4.8 ms serial / 1.0 ms threaded, same bytes (the synthesised alpha never reached the output)

### Fixed

- *(convert)* a front-door geometry gate on the source's first plane: a packed plane shorter than `plane_row_bytes × rows` at its stride is `Error::Invalid` on every route (the historical swizzle / promote / demote / grey-broadcast / palette row slicers indexed it unchecked and panicked)

### Changed

- edition 2024, MSRV 1.95
- *(deps)* `oxideav-core` minimum 0.1.41 (the twelve variants, `is_packed_rgb` / `is_rgb`)

## [0.1.11](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.10...v0.1.11) - 2026-10-17

### Added

- *(convert)* planar GBR(A) ↔ deep grey direct rows, alpha-less deep pivots, ladder-rule widen on GBR → packed-16
- *(convert)* palette alpha on Pal8 expansion, composed-lookup luma moves, 12 MP deep-grey bench, README rulings
- *(convert)* deep grey ↔ planar YUV(A) via the luma plane, packed-16 → family on a banded encoder; route-depth audit at zero
- *(convert)* deep grey ↔ packed deep RGB direct rows on the row-band engine

### Fixed

- *(convert)* mask over-range words before the composed luma lookup; miri-sized corpora for the round-476 suites

### Other

- *(lib)* the crate doc counts 1820 direct pairs after the GBR ↔ deep grey rows
- *(convert)* planar GBR(A) ↔ packed deep RGB rows on the row-band engine
- *(deep_gray)* float ↔ 16-bit grey gate (ramp exact, random within 1 LSB, YUV luma via float within 1 LSB of the direct route)
- *(deep_gray)* clippy manual_clamp on the luma-check width
- *(deep_gray)* shrink the round-476 corpora under miri
- *(route_depth)* route-depth audit over every ordered pair + `staged_pivot` route inspector

### Added

- *(convert)* `staged_pivot(src, dst)`: the intermediate format `convert()` stages a pair through (`None` for direct pairs), so callers and tests can inspect the planner's route
- *(convert)* deep grey ↔ packed deep RGB direct rows: `Gray10Le` / `Gray12Le` / `Gray16Le` → `Rgb48Le` / `Rgba64Le` (ladder widen to 16 bits, broadcast, opaque 65535 alpha) and `Rgb48Le` / `Rgba64Le` → `Gray10Le` / `Gray12Le` / `Gray16Le` (the Q30 full-range Y' row at 16 bits — within 1 LSB of the f64 projection, `r = g = b = v` gives `v` exactly — then truncation to the target width); `Ya16Le` ↔ `Gray10Le` / `Gray12Le`. Both packed rows run on the row-band engine. Closes 148 of the 320 audit violations (172 remain)
- *(gray)* `gray16le_to_rgb48le` / `gray16le_to_rgba64le`; *(yuv)* `rgb48le_to_gray16le` / `rgba64le_to_gray16le`
- *(convert)* computed rows `Gray10Le` / `Gray12Le` / `Gray16Le` ↔ **every** planar YUV(A) family member (8 / 10 / 12 / 16 bits, every siting, alpha or not) through the luma plane only: the luma is widened to the deeper of the two depths (exact ladder rule), range-moved there (H.273 equations 27–29 scaled by 2^(n−8); a full-range colour signal turns the move off) and narrowed to the target width; chroma is the exact neutral mid-code `1 << (bits − 1)`, alpha opaque full-scale. Row-banded. `Gray16Le ↔ Yuv444P16Le` rails: 0 ↔ 4096, 65535 ↔ 60160; every limited luma code round-trips exactly
- *(convert)* computed rows `Rgb48Le` / `Rgba64Le` → every planar family member: one banded 16-bit encode through the Q30 deep matrix with the chroma subsampled at 16 bits, then every plane narrowed to the member's depth — byte-identical to the historical two-step route through the 16-bit 4:4:4 tier. The existing `Rgb48Le → Yuv*P16Le` / `Rgba64Le → Yuva*P16Le` table rows now run on the same banded engine (`planar8::encode_deep`)
- *(route_depth)* the audit now asserts **zero** violations (320 → 0); direct pairs 1527 → 1760 of 4830
- *(convert)* computed rows planar GBR(A) (all ten ladder members) ↔ `Gray10Le` / `Gray12Le` / `Gray16Le`: ladder-widened planes through the 16-bit Y' row (then truncation) out, the grey word rescaled and broadcast in; direct pairs 1760 → 1820
- *(convert)* `Pal8 → Rgba` / `Bgra` / `Argb` / `Abgr` honour the palette-alpha side-channel (core 0.1.40 `VideoFrame::palette_alpha`): a transparent entry expands to alpha 0, entries the record does not cover (or a missing / malformed record) are opaque; `Pal8 → Rgb24` / `Bgr24` / `Gray8` drop alpha (documented rule). `Rgb(a) → Pal8` attaches the palette-alpha record next to the colour table when the `Palette` has non-opaque entries, so the frame stays self-describing. `oxideav-core` minimum is now `0.1.40` (same caret family)
- *(bench)* `deep_gray_12mp`: the round-476 routes at 4032×3024 next to the pre-round two-step routes, serial and threaded

### Fixed

- *(convert)* the deep grey ↔ YUV luma move indexed its composed lookup table with the raw source word, so a 10 / 12-bit sample with dirty padding bits (legal input: hostile frames, containers that leave the high bits set) panicked with an out-of-bounds index (found by the `convert_geometry` fuzz target on 2026-10-16). Every sample is now masked to the declared depth before the lookup, and the table is only composed for pictures with at least `2^bits` samples — smaller pictures evaluate the move per sample (same bytes). `tests/over_range.rs` pins all-`0xFFFF` pictures on every new deep route, both directions, serial and threaded
- *(tests)* the round-476 suites keep their full corpora natively and run a few pixels per representative member under miri; the all-pairs route-depth audit (planner only, no memory to check) is skipped there — the strict-provenance job had overrun GitHub's 6 h limit

### Changed

- *(convert)* `Gbrp10/12/14Le` / `Gbrap10/12/14Le` → `Rgb48Le` / `Rgba64Le` widen by the ladder rule (MSB replication, 10-bit peak 1023 → 65535) instead of a bare left shift (→ 65472); the way back is still truncation, so every round-trip stays exact and the rows now agree with every other widen in the crate (and with the new direct `Gbr* → Gray16Le` row)
- *(convert)* when neither endpoint carries alpha, staged deep routes pivot through the alpha-less deep members (`Rgb48Le` before `Rgba64Le`, `Yuv444P16Le` before `Yuva444P16Le`) — same bytes, one plane / word less per pixel
- *(convert)* the planar GBR(A) ↔ `Rgb48Le` / `Rgba64Le` rows run on the row-band engine (tight planes borrowed, bands on scoped threads): the staged `Gbrp10Le → Yuv420P10Le` route drops from 31.7 to 8.96 ms threaded at 12 MP
- *(convert)* the deep luma range moves (identity-coded planes and the new grey ↔ YUV rows) read a per-process lookup table built from the exact rounded-division formula instead of dividing per sample — same bytes, a third of the time

### Other

- *(route_depth)* route-depth audit over all 4830 ordered pairs: when both endpoints carry more than 8 bits per channel every intermediate must carry at least `min(src, dst)` bits, alpha must survive when both endpoints have it, no route may pivot through `Pal8`, and float ↔ float never pivots through an integer format. Census at the start of round 476: 1527 direct / 3303 staged pairs, **320 depth violations** (every one a deep endpoint pivoting through `Gray8`, `Rgb24` or `Rgba`), pinned as the known list while they are closed

## [0.1.10](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.9...v0.1.10) - 2026-10-04

### Other

- README examples use the current registry API

## [0.1.9](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.8...v0.1.9) - 2026-09-27

### Added

- *(convert)* row-band YUV↔RGB engine, odd dimensions, colour signalling, convert_with

### Other

- odd-geometry closure over every supported pair + matrix × range × depth cross-product
- README — 12 MP before/after table (serial + threaded), convert_with colour signalling, odd-dimension rule, fuzz coverage
- *(deep)* banded Q30 decode for every family member → Rgb48Le / Rgba64Le; parallel narrowing
- *(heif_12mp)* the production-HEIF conversion set at 4032×3024 through convert(), baseline recorded
- migrate release-plz to the org-level reusable shim (fixes the standalone job's missing-secret publish failure)

### Added

- *(convert)* `convert_with` + `ConvertContext` (`#[non_exhaustive]`, builder methods): a per-call colour-signal override (`oxideav_core::ColorSignal` range + matrix) and an `ExecutionContext` thread budget; `convert(..)` is `convert_with(.., &ConvertContext::default())`
- *(convert)* colour signalling: the source frame's `VideoFrame::color_signal()` record (YUV sources) and the context override select the YUV range and the H.273 matrix (1 BT.709, 4 FCC, 5/6 BT.601, 7 SMPTE ST 240, 9 BT.2020 NCL; 0 identity routes the planes as G, B, R through the planar GBR family; other code points reject with `Error::Unsupported` on YUV ↔ RGB hops). Full range now reaches `Yuva*` and the 10/12/16-bit layouts; unsignalled frames convert exactly as before
- *(convert)* odd dimensions on every subsampled planar / semi-planar layout, both directions: chroma planes are `ceil(w / wsub)` × `ceil(h / hsub)` (T.81 A.1.1), decode reuses the last chroma sample, encode / downsampling replicate the last column / row
- *(yuv)* exact NEON RGB24 → 4:4:4 / 4:2:2 / 4:2:0 encoders
- *(convert)* direct planar-family → `Rgb48Le` / `Rgba64Le` rows at every depth and siting (8 / 10 / 12 / 16 bits, alpha or not): one banded pass through the Q30 deep matrix instead of the staged widen-to-`Yuva444P16Le` route, byte-identical to it; the 16-bit table rows share the same engine

### Changed

- *(convert)* the 8-bit planar YUV(A) ↔ `Rgb24` / `Rgba` rows run on one row-band engine: tight planes borrowed instead of copied, RGBA interleaved in the decode pass, optional scoped-thread bands. Output is byte-identical (pinned against a per-pixel oracle in `tests/engine_identity.rs`)
- *(convert)* short / malformed planes are `Error::Invalid` everywhere instead of an index panic

### Other

- *(odd_geometry)* every `supports()` pair converts at odd sizes (1×1, 3×5, 7×3, 5×2, 2×7) with output planes at core's `plane_dimensions` geometry; threaded == serial at odd sizes
- *(color_signal)* BT.601 / 709 / 2020 × label / limited / full × 8 / 10 / 12-bit, alpha and `YuvJ*` layouts against the per-pixel oracle, on the 8-bit and deep-matrix rows
- *(heif_12mp)* bench: the production-HEIF conversion set at 4032×3024 through `convert()`, with the pre-round baseline recorded in the README

## [0.1.8](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.7...v0.1.8) - 2026-08-30

### Added

- *(float)* scene-referred F32 family — float <-> float, integer RGB/gray/GBR, and the 16-bit YUV tier
- *(yuv440)* 4:4:0 planar family joins the computed planar tier
- *(yuv)* full-precision deep matrix — 16-bit tier <-> deep packed RGB
- *(convert)* matrix closure — all 3660 ordered pairs now resolve
- *(convert)* CmykInverted rows — the inverted-ink convention
- *(convert)* Ya16Le rows — the deep grey+alpha companion
- *(convert)* Gbrap8 joins the byte-tier GBR(A) rows
- *(format_info)* descriptors for the three core 0.1.34 formats
- *(convert)* GBR alpha-crossing + Gray8 rows — every new-format pair reachable
- *(convert)* GBR(A) depth-ladder ends — Gbrp8 / Gbrp16Le / Gbrap16Le rows
- *(convert)* deep 4:2:0 Yuva trio joins the computed planar family
- *(format_info)* descriptors for the six core 0.1.33 formats

### Other

- *(matrix)* FormatInfo agrees with the core 0.1.35 plane-geometry helpers on every variant
- README + crate docs + CHANGELOG for the core 0.1.35 consumer wave
- *(pixel_ops)* 4:4:0 chroma resample + float-family cases
- fuzz + property coverage for the core 0.1.35 families; float surfaces ignore significant-bits records
- crate-doc + README + CHANGELOG for the round-438 work
- *(pixel_ops)* full-precision deep-matrix case
- *(convert_geometry)* cover the core 0.1.34 formats
- *(xcheck)* black-box validator coverage for the core 0.1.34 formats
- *(significant_bits)* side-channel coverage on the core 0.1.34 surfaces
- *(staged_matrix)* 61-format universe — floors up to 944 direct / 3568 total
- crate-doc + README + CHANGELOG for the core 0.1.33 conversion work
- *(pixel_ops)* deep 4:2:0 Yuva fused-convert case
- *(convert_geometry)* cover the core 0.1.33 formats
- *(xcheck)* black-box validator coverage for the core 0.1.33 formats
- *(significant_bits)* side-channel coverage on the core 0.1.33 surfaces

### Added

- Conversion coverage for the nine oxideav-core 0.1.35 pixel formats:
  - the 4:4:0 planar family `Yuv440P` / `Yuv440P10Le` / `Yuv440P12Le`
    / `Yuv440P16Le` (full-width, half-height chroma) joins the
    computed planar-family tier with a `(wsub 1, hsub 2)` descriptor:
    every ordered pair against the 24 existing planar YUV(A) members
    plus `Rgb24` / `Rgba` / `Gray8` is direct, `Yuv411P` ↔ `Yuv440P`
    get explicit rows, and `Yuv440P16Le` ↔ `Rgb48Le` rides the Q30 deep
    matrix. New `yuv::chroma_444_to_440` / `chroma_440_to_444` (and the
    `chroma16le_*` pair) are the only new kernels — every other siting
    move touching 4:4:0 composes them with the existing ones through a
    4:4:4 intermediate, which is bit-identical to a fused kernel.
    `FormatInfo` reports `ChromaSubsampling::C440`. Odd widths are
    legal; odd heights are rejected with `Error::Invalid`.
  - the scene-referred float family `GrayF32Le` / `RgbF32Le` /
    `RgbaF32Le` / `GbrpF32Le` / `GbrapF32Le`: a computed tier makes
    float ↔ float (never clamping — speculars, negative excursions and
    NaN payloads survive; gray broadcast; linear-light luminance under
    the selected primaries with neutral triples returned bit-exactly;
    alpha carry / drop / `1.0`), float ↔ eighteen integer shapes
    (`Gray8/10/12/16Le`, `Rgb24` / `Rgba` / `Rgb48Le` / `Rgba64Le`, the
    ten-member `Gbrp*` / `Gbrap*` ladder — pure normalisation
    `code / (2^bits − 1)` in, saturating round-to-nearest out with
    NaN → 0, every integer code round-tripping exactly, no transfer
    function applied) and float ↔ the 16-bit planar YUV(A) tier
    (packed 16-bit intermediate + deep matrix, so 8/10/12-bit YUV
    stages in through the exact widen) all direct. New `float` module
    with the sample / plane helpers. A significant-bits record on a
    float surface is ignored, like on `Pal8`.
- **Matrix**: 1478 direct / 4830 of 4830 ordered pairs over 70 formats
  (was 976 / 3660 over 61).
- Validation: `tests/yuv440.rs` and `tests/float_family.rs` (exact
  round trips, 4:4:4-composition pins, deep-matrix route pins, staged
  precision pins, geometry / stride / hostile-value rules), two new
  property sweeps, three black-box validator cross-checks, fuzz
  coverage of all nine formats (bounded local run: 199k executions,
  zero findings), and bench cases (444 → 440 34 GiB/s; float ↔ packed
  16-bit RGBA 2.5–2.8 GiB/s scalar).

- Conversion coverage for the three oxideav-core 0.1.34 pixel formats:
  - `Gbrap8` completes the byte tier of the GBR(A) ladder: pure-reorder
    hops to `Rgba` / `Rgb24`, exact ×257 hops to `Rgba64Le` / `Rgb48Le`
    (alpha carried, synthesised opaque, or dropped per the family
    convention), a direct `Gbrp8` ↔ `Gbrap8` alpha append/drop pair,
    and `Gray8` interop;
  - `Ya16Le` (packed 16-bit grey + alpha): twelve direct rows to
    `Ya8`, `Gray16Le`, `Gray8`, `Rgba64Le` (bit-exact broadcast +
    alpha carry; rounded-mean derivation back) and `Rgb24` / `Rgba`;
  - `CmykInverted`: RGB interop with the complement folded into the
    device formula (lossless RGB round-trip preserved) and
    `Cmyk` ↔ `CmykInverted` as the exact self-inverse per-byte
    complement.
- **Matrix closure** — every ordered pair of the 61 `PixelFormat`
  variants now converts (3660 of 3660; was 3224 of 3306). Twenty
  Gray8-hub rows (every 8-bit packed RGB order, both CMYK conventions,
  `Pal8`, packed 4:2:2 and the deep packed pair now have direct
  `Gray8` hops) plus a direct `Rgb48Le` ↔ `Rgba64Le` pair dissolve the
  old two-pivot islands; each new row is pinned byte-identical to the
  previously-staged route where one existed.
- **Full-precision deep matrix** — the 16-bit planar tier
  ({`Yuv`,`Yuva`} × {420,422,444} `P16Le`) ↔ `Rgb48Le` / `Rgba64Le`
  runs the k-coefficient construction in Q30/i64 directly over 16-bit
  samples (no 8-bit narrowing anywhere): limited-range offsets per the
  BT-series n-bit digital representation (2^(n−8) scaling, achromatic
  32768), chroma resampled at 16-bit precision, Yuva alpha word
  verbatim. The deep staged fallback now prefers the (new
  alpha-carrying) 16-bit YUV pivots whenever a deep endpoint is YUV
  carriage, so the 10/12-bit family reaches deep RGB losslessly —
  e.g. `Yuva420P10Le → Rgba64Le` keeps alpha as the exact MSB widen
  instead of an 8-bit truncation. Direct pairs: 976.
- Validation: f64-model parity for the Q30 kernels (±1 LSB at 16-bit
  scale, six matrix variants, both directions) with exact spec
  anchors; closure-row two-step parity and island-crossing tests;
  significant-bits side-channel pins on the three new surfaces; two
  bit-exact black-box validator cross-checks; fuzz coverage of the
  new formats (1.75 M bounded local executions, zero findings) and a
  deep-matrix bench case (~2.3 GiB/s scalar).

- Conversion coverage for the six oxideav-core 0.1.33 pixel formats:
  - the GBR(A) depth-ladder ends `Gbrp8` (byte planes), `Gbrp16Le` and
    `Gbrap16Le` (full-width LE16 words, all 16 bits significant) with
    direct hops to both deep packed formats (`Rgb48Le` / `Rgba64Le` —
    the 16-bit hop is a pure plane reorder, bit-exact both ways) and
    the 8-bit packed ones (`Rgb24` / `Rgba` — exact ×257 widen /
    top-byte narrow);
  - the deep 4:2:0 Yuva trio `Yuva420P10Le` / `Yuva420P12Le` /
    `Yuva420P16Le`, joining the computed planar-family tier: every
    ordered pair inside the now-complete 24-member uniform planar
    family ({Yuv,Yuva} × {420,422,444} × {8,10,12,16}) is a direct
    fused conversion, plus `Rgb24` / `Rgba` / `Gray8` interop.
- Alpha-crossing deep-packed GBR rows: every GBR(A) member converts
  directly to **both** `Rgb48Le` and `Rgba64Le` (missing alpha
  synthesised opaque full-scale, surplus alpha dropped), which closes
  the cross-alpha GBR ↔ GBR staged routes (e.g. `Gbrp8 → Gbrap12Le`).
- GBR(A) ↔ `Gray8` for the whole nine-member family: full-range
  luminance projection out (same kernel as the packed RGB → Gray8
  rows), MSB-replicated broadcast in — `r = g = b` content round-trips
  exactly, and the Gray8 pivot now rescues GBR ↔ Mono and
  GBR ↔ deep-grayscale routes.
- Pair coverage after the above: **3224 of 3306** ordered pairs
  reachable (912 direct) across the 58 formats — every ordered pair
  involving the six new formats resolves; floors pinned in the
  staged-matrix suite.
- Validation: reference-model + round-trip suites for the new rows,
  significant-bits side-channel pins on the new surfaces, four new
  black-box validator cross-checks (bit-exact where the conversion is
  pure plumbing), extended geometry fuzzing (824k executions, zero
  findings) and a deep 4:2:0 Yuva bench case.

## [0.1.7](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.6...v0.1.7) - 2026-07-19

### Added

- *(convert)* significant-bits side-channel policy — normalise, validate, never propagate
- *(convert)* computed planar-family tier — deep Yuva wiring + cross-depth/subsampling closure
- *(format_info)* descriptors for the six deep Yuva formats (core 0.1.31)
- *(convert)* wire the five core 0.1.30 pixel formats into the conversion matrix

### Other

- *(pixel_ops)* planar-family fused-convert group
- crate-doc + README refresh for the deep Yuva / planar-family / significant-bits work
- *(xcheck)* black-box validator coverage for the deep Yuva family
- *(convert_geometry)* deep Yuva sources + hostile significant-bits records
- *(pixel_ops)* 16-bit LE chroma resample group
- crate-doc + README refresh for the 16-bit / Yuva / palette side-channel work
- *(xcheck)* black-box validator coverage for Yuva444P <-> Rgba
- *(convert_geometry)* cover the five new formats + Pal8 palette side-channel
- *(yuva)* Yuva422P / Yuva444P family suite
- *(yuv16)* reference-model suite for the 16-bit planar YUV trio

### Added

- *(convert)* honour the per-plane significant-bits side-channel from
  oxideav-core 0.1.31: marked planes convert at their recorded depth
  (normalised to the surface's nominal depth by the MSB-replicating
  widen before dispatch — a `Yuv444P16Le` frame marked `[12, 10, 10]`
  converts as 12-bit luma + 10-bit chroma, not full-range 16); outputs
  are always nominal-depth and never carry a stale record; values of 0
  or above the surface's nominal depth reject with `Error::Invalid`;
  records on `Pal8` are ignored and compose with the palette
  side-channel
- *(convert)* computed planar-family dispatch tier: every ordered pair
  inside the uniform planar YUV(A) family ({Yuv,Yuva} × {420,422,444} ×
  {8,10,12,16}) is now a direct single-step conversion — depth move,
  chroma resample (performed at the deeper of the two depths) and alpha
  carry/drop/opaque-synthesis fused in one op — plus direct
  `Rgb24`/`Rgba`/`Gray8` interop for every family member. Closes the
  cross-depth + cross-subsampling gap (e.g. `Yuv420P10Le → Yuv422P12Le`)
  left by the previous round; ordered-pair coverage 1379/2070 →
  2480/2652 (714 direct), and every pair involving the six new deep Yuva
  formats resolves
- *(format_info)* descriptors for the six deep Yuva formats added in
  oxideav-core 0.1.31 (`Yuva422P10Le`/`12Le`/`16Le`,
  `Yuva444P10Le`/`12Le`/`16Le`): 4-plane planar, full-resolution alpha,
  16-bit LE words with 10/12/16 significant bits
- *(fuzz)* convert_geometry now builds the six deep Yuva formats as
  sources and attaches hostile significant-bits records (zero bits,
  above-nominal values, wrong lengths, composed with the Pal8 palette
  record) — the no-panic contract covers the whole side-channel policy

### Changed

- `Gray8` → deep planar YUV now synthesises chroma at the exact neutral
  mid-code `1 << (bits - 1)` (512 at 10 bits, 32768 at 16) instead of
  the widened 8-bit 128 the old staged route produced, and 8-bit ↔ deep
  cross-subsampling moves resample chroma at the deeper width before
  narrowing (previously quantised through an 8-bit pivot first)

## [0.1.6](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.5...v0.1.6) - 2026-07-09

### Added

- *(gbr)* planar GBR(A) <-> 8-bit packed RGB(A) direct rows (coverage 883 -> 1135)
- *(convert)* single-pivot staged fallback (883/1640 pairs reachable) + RGB->Gray8 projection
- *(convert)* Gray8 <-> YUV family (19 pairs) + complete bit-depth ladder (16 pairs)
- *(yuvj)* direct full-range YuvJ420P/422P/444P <-> Rgb24/Rgba conversions
- *(gbr)* wire planar GBR(A) ↔ packed deep-RGB into convert() dispatch
- *(yuv411)* wire Yuv411P into convert() dispatch + RGB encode/decode
- *(convert)* direct planar YUV ↔ planar YUV chroma resample
- *(yuva)* wire Yuva420P ↔ Yuv420P / Rgb24 / Rgba into convert() dispatch
- *(nv)* direct NV12 / NV21 ↔ Rgb24 / Rgba in the convert() dispatch
- *(ya8)* wire Ya8 ↔ Gray8 / Rgb24 / Rgba into the convert() dispatch
- *(yuv)* packed 4:2:2 (YUYV / UYVY) ↔ Yuv422P / RGB conversions

### Fixed

- *(yuv)* reject odd-dimension subsampled YUV→RGB + add convert_geometry fuzz target
- *(rgb48_to_rgb24)* AVX2 path wrote 4 bytes past dst — glibc abort

### Other

- *(miri)* keep the CI miri job fast and process-spawn-free
- README + crate-doc refresh for the round-399 conversion subsystem work
- *(depth)* bench suite for depth/gray plane primitives + 2.7x narrowing rescale
- *(xcheck)* black-box cross-validation against the ffmpeg CLI validator
- *(matrix)* f64 reference-model verification + BT.601/709 primary anchor pins
- add CI / crates.io / docs.rs / MIT-license badges
- add high-bit YUV variants to convert_geometry fuzz FORMATS
- high-bit YUV planar ↔ 8-bit bit-depth conversion (10/12-bit)
- *(miri)* shrink palette + property corpora under cfg(miri) — unhang the CI miri job
- *(yuv)* pin BT.2020 NCL black/primary anchor vectors + extreme-point invertibility
- drop release-plz.toml — use release-plz defaults across the workspace
- typed ChromaSubsampling view + is_chroma_subsampled
- *(alpha)* property sweep + Criterion suite for Porter-Duff primitives
- *(swizzle)* pin AVX2 over-store contract on swizzle3 / rgba4_to_rgb3
- Revert "tests: merge prop_* suite into tests/conversions.rs to avoid Linux SIMD abort"
- merge prop_* suite into tests/conversions.rs to avoid Linux SIMD abort
- gate criterion behind a `bench` feature to fix glibc abort in test binaries
- randomised property / round-trip suite for the conversion surface
- skip the heavy SIMD parity sweeps under miri
- trim 1001-pt sweeps to 201-pt under miri
- add BT.2020/2100 matrix + PQ/HLG/BT.1886 transfer functions
- cover GBR(A) 10/12/14-bit + Yuv422/444P12Le

### Fixed

- Out-of-bounds chroma read on subsampled planar YUV → packed RGB at
  odd dimensions. `Yuv420P` / `Yuv422P` / `Yuv411P` (and the `YuvJ*`
  full-range equivalents) → `Rgb24` / `Rgba` truncated the chroma plane
  size as `cw = w / wsub` / `ch = h / hsub`, so the decoder read one
  sample past the U/V planes for a trailing odd luma column or row (e.g.
  a 3×4 4:2:0 frame, or any 1×1 input) — a panic in debug builds, a
  silent OOB in release. `convert()` now rejects such geometry up front
  with `Error::Invalid`, mirroring the existing RGB → YUV divisibility
  guard. The other subsampled paths (NV12/NV21, packed 4:2:2, planar
  chroma resample, `Yuva420P`) already had this guard.

### Added

- Planar GBR(A) ↔ 8-bit packed RGB(A) direct conversions (12 new
  pairs): `Gbrp10/12/14Le` ↔ `Rgb24` and `Gbrap10/12/14Le` ↔ `Rgba`,
  folding the plane reorder and the bit-depth step into one pass
  (narrow = keep top 8 bits, widen = MSB replication, so 8-bit content
  round-trips exactly). Combined with the staged fallback this bridges
  the GBR families to the whole 8-bit ecosystem — YUV, gray, palette,
  packed 4:2:2 — lifting total reachable coverage from 883 to 1135 of
  the 1640 ordered pairs. The staged pivot order now also prefers the
  deep packed pivots whenever either endpoint carries more than 8
  significant bits, so deep → deep routes (e.g. `Gbrp10Le → Gbrp12Le`)
  never quantise through an 8-bit intermediate.

- `depth_gray` Criterion bench suite (`cargo bench --features bench
  --bench depth_gray`) covering the per-plane bit-depth primitives and
  the Gray8 luminance projection at 1080p, and a loop restructuring in
  `yuv::depth_rescale_le16_plane` that hoists the widen/narrow branch
  out of the per-sample body: the narrowing direction (12-bit → 10-bit)
  improves ~2.7× (12.9 → 34.4 GiB/s single-core), widening ~8%
  (10.9 → 11.7 GiB/s).

- Black-box cross-validation suite against the `ffmpeg` binary used as
  an opaque CLI validator (skips silently when no binary is on `PATH`,
  so CI stays self-contained). Five agreements pinned: limited-range
  4:4:4 → RGB under BT.601 and BT.709 (±2), RGB → limited 4:4:4 (±2
  per plane), the new direct full-range 4:4:4 → RGB path (±2),
  4:2:0 → RGB on upsampler-neutral flat-chroma fixtures (±2), and a
  bit-exact YUYV → planar 4:2:2 deinterleave.

- Independent f64 reference-model verification of the Q15 fixed-point
  colour matrices. A test-only f64 implementation built straight from
  the k-coefficient construction (BT.601-7 / BT.709-6 / BT.2020-2
  Table 4 NCL) and the 8-bit quantisation rules (Y' = 16 + 219·E'_Y,
  C' = 128 + 224·E'_C limited; identity full) now cross-checks encode
  AND decode for all six `ColorSpace` variants over a dense sweep —
  every channel within ±1 code. Classic limited-range primary anchors
  are pinned as literals (BT.601 red (81, 90, 240) / green (145, 54,
  34) / blue (41, 240, 110); BT.709 red (63, 102, 240) / green (173,
  42, 26) / blue (32, 240, 118)), plus full-range rails, gray-identity
  and ±2 round-trip properties.

- Single-pivot staged conversion fallback in `convert()`. When no
  direct `(src, dst)` table entry exists, the dispatcher now routes
  through one intermediate format, trying pivots in a fidelity-aware
  order: YUV pivots first when both endpoints are YUV carriage (so the
  route stays free of any colour matrix — e.g. `Yuyv422 → Yuv420P`
  keeps luma byte-exact), RGB pivots first otherwise with alpha-capable
  before alpha-less (`Yuva420P → Bgra` carries the alpha plane
  bit-exact) and deep before 8-bit where it matters (`Gbrp10Le ↔
  Gbrp12Le` round-trips exactly through `Rgb48Le`). Reachable
  `convert()` coverage jumps from 205 to 883 of the 1640 ordered format
  pairs; a matrix test pins both floors. New `supports(src, dst)` /
  `supports_direct(src, dst)` predicates let callers distinguish staged
  routes (which can round twice) from single-table-entry ones.

- Direct `Rgb24` / `Rgba` → `Gray8` luminance projection using the Y'
  row of the selected primaries at full range (r = g = b inputs map to
  themselves exactly), plus `Gray8` → `Bgr24` / `Bgra` / `Argb` /
  `Abgr` broadcasts (a gray broadcast is byte-identical for RGB and BGR
  orders; the alpha-first orders place the opaque byte up front). New
  low-level primitive `yuv::rgb24_to_gray8`.

- Complete bit-depth ladder (16 new `convert()` pairs). Cross-depth
  planar YUV 10 ↔ 12 bit (`Yuv420P10Le` ↔ `Yuv420P12Le` and the
  4:2:2 / 4:4:4 siblings, both directions) — previously a 10 ↔ 12 move
  had to stage through the 8-bit sibling and lose the low bits of both
  depths; the direct rescale widens with MSB replication (peak → peak,
  10 → 12 → 10 bit-exact) and narrows by truncation. And deep-grayscale
  wiring: `Gray10Le` / `Gray12Le` — until now the only `PixelFormat`
  variants with zero conversion coverage — join the ladder with
  `Gray8` ↔ `Gray10Le` / `Gray12Le` (8-bit values round-trip exactly),
  `Gray10Le` ↔ `Gray12Le`, and `Gray10Le` / `Gray12Le` ↔ `Gray16Le`.
  New low-level primitive `yuv::depth_rescale_le16_plane` exposes the
  per-plane width rescale over `&[u8]`.

- Gray8 ↔ YUV-family conversions (19 new `convert()` pairs). YUV →
  `Gray8` extracts the full-resolution luma plane from any planar
  (`Yuv420P` / `Yuv422P` / `Yuv444P` / `Yuv411P`), full-range (`YuvJ*`),
  semi-planar (`Nv12` / `Nv21`) or alpha-carrying (`Yuva420P`) source —
  rescaling limited 16..=235 luma onto the full Gray8 range and copying
  `YuvJ*` luma verbatim; chroma (and alpha) is never read, so odd
  dimensions are accepted even on subsampled layouts. `Gray8` → YUV
  synthesises neutral (128) chroma around the (range-compressed) gray
  plane for all seven planar targets plus NV12/NV21. No colour matrix is
  involved in either direction; the `YuvJ*` round-trip is bit-exact and
  the limited-range round-trip is within ±1.

- Direct full-range `YuvJ420P` / `YuvJ422P` / `YuvJ444P` ↔ `Rgb24` /
  `Rgba` conversions (12 new `convert()` pairs). The `YuvJ*` families
  carry full-range samples by definition, so these paths pin the matrix
  to full range — `ConvertOptions::color_space` still selects the
  primaries (BT.601 / BT.709 / BT.2020) but its range half is
  overridden by the format. Previously a caller had to stage through
  the limited-range sibling (`YuvJ* → Yuv* → RGB`), paying an extra
  255→219/224 range squeeze and its quantisation error both ways; the
  direct path costs a single fixed-point matrix and keeps the
  full-range 4:4:4 round-trip tight to ±2.

- Bit-depth conversion between the high-precision planar YUV variants
  (`Yuv420P10Le` / `Yuv422P10Le` / `Yuv444P10Le` and the 12-bit
  siblings) and their 8-bit counterparts (`Yuv420P` / `Yuv422P` /
  `Yuv444P`), in both directions and for all three subsampling layouts
  (12 new `convert()` pairs). Up-conversion places the 8-bit value in the
  high bits of the `bits`-significant 16-bit little-endian word and
  replicates its MSBs into the low slack, so peak white reaches full
  scale; down-conversion drops those low bits, making the
  8 → high → 8 round-trip exact. Subsampling and colour are untouched —
  this is pure per-plane storage-width scaling. New low-level primitives
  `yuv::depth_up_8_to_le16_plane` / `yuv::depth_down_le16_plane` expose
  the per-plane operation over `&[u8]`. No `ColorSpace` knob applies.

- New `convert_geometry` cargo-fuzz target under `fuzz/`. Rather than
  feeding arbitrary bytes at a parser, it *constructs* well-formed source
  frames at fuzzer-chosen small / odd / extra-stride-padded dimensions
  and drives every registered `(src, dst)` conversion, asserting none
  panics, overflows, or reads out of bounds. Wired into the daily fuzz CI
  workflow. (This target's first run surfaced the odd-dimension OOB fixed
  above.)

- BT.2020 NCL anchor-vector tests: black and the three primaries are now
  pinned against 8-bit codes hand-derived from BT.2020-2 Table 4 (NCL
  column) + Table 5 quantization, in both limited and full range (e.g.
  limited red → (74, 97, 240) with C'R = 0.7373/1.4746 = 0.5 exactly;
  limited blue C'B likewise lands exactly on code 240). A third test
  asserts encode → decode invertibility within ±2 LSB at the gamut
  extremes (black / white / primaries), covering the full-range Cr/Cb
  255-cap clip on saturated red/blue. Complements the existing gradient
  PSNR roundtrips, neutral-grey and white anchors from the original
  BT.2020 matrix landing.

- Planar GBR(A) ↔ packed deep-RGB conversions wired into the `convert()`
  dispatch table. Twelve new pairs land: `Gbrp10Le` / `Gbrp12Le` /
  `Gbrp14Le` ↔ `Rgb48Le` (six pairs) and `Gbrap10Le` / `Gbrap12Le` /
  `Gbrap14Le` ↔ `Rgba64Le` (six pairs). Until now every src/dst touching
  a GBR(A) variant returned `Error::Unsupported`, even though all six
  variants had `FormatInfo::of` arms and OxideAV-core enum discriminants
  (35–40) since 0.1.18. GBR is RGB carried as separate planes in G, B,
  R(, A) order, each sample a 16-bit little-endian word with only the low
  `bits` (10 / 12 / 14) significant — the layout used by MagicYUV,
  JPEG 2000, ProRes 4444 and lossless H.264 GBR mode. The conversion is a
  pure plane reorder (G, B, R(, A) planes ↔ packed R, G, B(, A) words)
  plus a `16 - bits` left-shift toward the 16-bit packed container (and
  the reverse right-shift on the way back). No colour matrix enters — it
  is bit-layout normalisation only, so no `ColorSpace` knob applies and
  no new colour-science coefficients are introduced. A `Gbrap*` source
  carrying fewer than four planes rejects with `Error::Invalid` (alpha
  plane missing). Two new helpers `convert::{rd16le, wr16le}` keep the
  16-bit LE word access in one place. Four new tests in
  `tests/conversions.rs` pin: the G/B/R plane→packed reorder + shift
  against hand-computed expected packed words (`Gbrp10Le → Rgb48Le`), the
  alpha plane reaching the fourth packed component (`Gbrap12Le →
  Rgba64Le`), the full bit-exact round-trip across all three bit depths
  for both the no-alpha and alpha families (the widen-then-narrow shift
  is exactly invertible because the source samples already fit in `bits`
  significant bits), and short-plane-count rejection on a `Gbrap*` source.
- `Yuv411P` (4:1:1 planar — luma at full resolution, chroma horizontally
  subsampled by 4) wired into the `convert()` dispatch table. Until now
  every src/dst with `Yuv411P` returned `Error::Unsupported`, even
  though the variant had a `FormatInfo::of` entry and an OxideAV-core
  enum discriminant since 0.1.5. Ten new pairs land:
  - `Yuv411P ↔ Yuv420P / Yuv422P / Yuv444P` (six pairs, chroma resample
    only — luma copied byte-for-byte, no RGB hop). The widening
    directions (411 → 444 / 422) broadcast each chroma sample
    horizontally to the four (or two) luma columns it covers; the
    shrinking directions (444 / 422 → 411) horizontally box-average four
    (or two) source samples per destination sample. 411 ↔ 420 combines
    a vertical pair-average with the horizontal step.
  - `Yuv411P ↔ Rgb24 / Rgba` under any `ColorSpace` (BT.601 / 709 /
    2020, limited or full range). The RGB encode/decode stages through
    a transient 4:4:4 chroma intermediate before calling the proven
    scalar 4:4:4 ↔ RGB matrix, so no new colour math enters the crate.
    The `→ Rgba` direction synthesises an opaque alpha plane (0xFF
    everywhere); the `Rgba → Yuv411P` encode ignores the source's alpha
    column.
  Width must be a multiple of 4 (4:1:1 has no representation for a 1-,
  2-, or 3-luma trailing column) — odd-by-4 widths reject with
  `Error::Invalid` instead of silently truncating. Six new
  `chroma_411_*` primitives in `yuv::` (`chroma_444_to_411`,
  `chroma_411_to_444`, `chroma_422_to_411`, `chroma_411_to_422`,
  `chroma_420_to_411`, `chroma_411_to_420`) are public so low-level
  callers can drive the chroma step directly. Ten new tests in
  `tests/conversions.rs` pin the luma byte-for-byte invariant on every
  direction, the chroma broadcast (411 → 444 / 422) and box-average
  (444 / 422 / 420 → 411) shapes against hand-computed expected values,
  the 411 ↔ 444 and 411 ↔ 422 round-trip bit-exactness (the widening
  step broadcasts identical samples so the shrink step averages them
  back to the original byte), an `Yuv411P` ↔ `Rgb24` round-trip PSNR
  floor above 30 dB on a synthetic luma ramp, opaque-alpha synthesis on
  `→ Rgba`, and odd-by-4 width rejection. Closes the long-standing gap
  the `FormatInfo::chroma_subsampling()` enum's `C411` variant was
  added for in `[Unreleased]` above.
- `FormatInfo::chroma_subsampling()` typed view returning a new
  `ChromaSubsampling` enum (`None` / `C444` / `C422` / `C420` / `C411` /
  `Other`), plus a `FormatInfo::is_chroma_subsampled()` predicate. Lets
  callers branch on the named 4:n:m scheme — e.g. picking a 4:2:0,
  4:2:2, or 4:4:4 dispatch path — without open-coding the
  `(chroma_w_sub, chroma_h_sub) == (2, 2)` etc. tuple checks at every
  call site. The mapping is derived from the same factor pair already
  carried on `FormatInfo`, so the answer agrees by construction with
  the raw fields; the enum is `#[non_exhaustive]` so future schemes
  (4:4:0, 4:1:0, …) can land without a breaking change.
- Direct planar YUV ↔ planar YUV conversions wired into the `convert()`
  dispatch — twelve new pairs that previously returned
  `Error::Unsupported`. The full Cartesian product on
  `(4:2:0, 4:2:2, 4:4:4)` for the limited-range planar family
  (`Yuv420P ↔ Yuv422P`, `Yuv420P ↔ Yuv444P`, `Yuv422P ↔ Yuv444P` in
  both directions, six pairs) plus the same six pairs on the full-range
  `YuvJ*` family. The new `ChromaResample` op copies the luma plane
  byte-for-byte and routes the chroma planes through the existing
  `yuv::chroma_*` primitives — no colour math, no RGB hop. Callers
  switching chroma subsampling without changing colour space (e.g. an
  H.264 4:2:2 source feeding a 4:2:0 encoder, or a 4:4:4 ProRes frame
  staging into a 4:2:0 codec) save an `Rgb24` intermediate's worth of
  buffer churn and avoid the round-trip rounding error two YUV↔RGB
  passes would accumulate. Eleven new tests in `tests/conversions.rs`
  pin: luma byte-for-byte copy on every direction, chroma row-duplicate
  (4:2:0 → 4:2:2) and 2×2-nearest (4:2:0 → 4:4:4) widen invariants,
  chroma pair-average / box-average shrink invariants (4:4:4 → 4:2:2,
  4:4:4 → 4:2:0, 4:2:2 → 4:2:0), the `Yuv420P ↔ Yuv422P` and
  `Yuv420P ↔ Yuv444P` round trips' bit-exactness (the widening step
  duplicates samples, so the shrink step averages identical values
  back to the original byte), the `YuvJ*` family yielding chroma bytes
  identical to the `Yuv*` family on the same input (confirms the
  resampler is colour-space-agnostic), and odd-height rejection on a
  4:2:0 source.
- `Yuva420P` (planar 4:2:0 YUV + a full-resolution alpha plane) wired
  into the `convert()` dispatch. Six new pairs land:
  - `Yuv420P → Yuva420P` (append a `0xFF`-filled luma-resolution alpha
    plane to the existing Y/U/V triple; Y/U/V copied byte-for-byte).
  - `Yuva420P → Yuv420P` (drop the trailing alpha plane).
  - `Yuva420P → Rgba` / `Yuva420P → Rgb24` (decode the YUV part through
    the existing 4:2:0 → RGB scalar/SIMD path; for `Rgba` the source's
    alpha plane is carried into the 4th destination byte bit-exact, no
    chroma-style averaging).
  - `Rgba → Yuva420P` (split the source's alpha column into the trailing
    plane bit-exact; YUV from the proven 4:2:0 encoder).
  - `Rgb24 → Yuva420P` (synthesise an opaque luma-resolution alpha
    plane).
  Odd width or height is rejected with `Error::Invalid` (4:2:0 has no
  representation for a half pixel). Seven new tests in
  `tests/conversions.rs` pin the alpha-plane bit-exactness invariant
  (`Yuva420P → Rgba`, `Rgba → Yuva420P`, and the
  `Rgba → Yuva420P → Rgba` round-trip's alpha column), check that the
  Rgb24 and Rgba destinations agree on the R/G/B columns, verify
  opaque-alpha synthesis on the `Rgb24 → Yuva420P` direction, lock in
  the `Yuv420P ↔ Yuva420P` lossless round-trip, and assert odd-size
  rejection. Without these paths, every `Yuva420P` source / destination
  through `convert()` returned `Error::Unsupported`.
- Direct `Nv12` / `Nv21` ↔ `Rgb24` / `Rgba` conversions wired into the
  `convert()` dispatch table. Previously the only NV path was via
  `Yuv420P`; the eight new pairs (`Nv12 → Rgb24`, `Nv12 → Rgba`,
  `Nv21 → Rgb24`, `Nv21 → Rgba`, `Rgb24 → Nv12`, `Rgb24 → Nv21`,
  `Rgba → Nv12`, `Rgba → Nv21`) save callers an explicit
  `Yuv420P` staging step. The fused path runs the proven planar
  4:2:0 encoder / decoder under the hood, so output bytes are
  bit-exact to the previous two-step route — the dispatch saves one
  intermediate `VideoFrame` allocation. Odd width or height is
  rejected with `Error::Invalid` (4:2:0 has no representation for a
  half pixel). Six new tests in `tests/yuv_rgb.rs` cross-check the
  direct path against the staged route, verify opaque alpha synthesis
  on the `→ Rgba` direction, and pin the Rgb24 round-trip PSNR above
  the same 30 dB floor as the planar 4:2:0 path.
- `Ya8` (grey + alpha, 2 bytes/pixel) conversion paths now wired into
  the `convert()` dispatch table — previously every entry returned
  `Error::Unsupported`. Six new pairs land: `Ya8 ↔ Gray8`,
  `Ya8 → Rgb24`, `Ya8 ↔ Rgba`, and `Rgb24 → Ya8`. The Gray-side paths
  are byte-stride helpers (drop / synthesise alpha as 255); the RGB
  paths broadcast luma to R = G = B and derive Y on the reverse leg as
  the rounded mean `(R + G + B + 1) / 3` so a `Ya8 → Rgba → Ya8`
  round-trip is bit-exact for inputs that came out of `Ya8` in the
  first place (R = G = B by construction). Helpers live in
  `crate::gray::{ya8_to_gray8, ya8_to_alpha8, gray8_to_ya8,
  ya8_to_rgb24, ya8_to_rgba, rgba_to_ya8, rgb24_to_ya8}`. Four new
  exact-roundtrip tests in `tests/conversions.rs` pin the broadcast
  + alpha invariants.
- `tests/alpha_property.rs` — 15-test PRNG-driven property sweep for the
  Porter-Duff primitives (`over_premul`, `over_straight`, `over_buffer`,
  `blit_alpha_mask`, `modulate_alpha`, `premultiply` / `unpremultiply`).
  Sweeps cover: opaque-source = replacement, transparent-source = no-op,
  premultiplied invariant (`C ≤ A`) preservation, alpha-formula accuracy
  (`out.a = src.a + dst.a × (1 - src.a)` within ±1 LSB), monotonicity in
  `src.a`, `over_buffer` element-wise parity with the per-pixel helpers,
  and an `~10k`-placement `blit_alpha_mask` leak-freedom check that pads
  the destination with sentinel bytes and asserts none are overwritten.
  Backstops the alpha module's previously hand-picked anchor cases.
- `benches/alpha.rs` — Criterion bench covering the Porter-Duff hot
  path: per-pixel `over_premul` / `over_straight` (1 Mpx inner loop),
  `over_buffer` at 1920×1080 (premul + straight), `blit_alpha_mask`
  with 16×16 (ASCII-glyph) and 64×64 (CJK-glyph) mask sizes, and bulk
  `premultiply` / `unpremultiply` / `modulate_alpha` (1 Mpx). Gated
  behind the existing `bench` feature; documents the scalar baseline a
  future SIMD pass would land against.
- Packed 4:2:2 conversions for `Yuyv422` (Y0 U0 Y1 V0) and `Uyvy422`
  (U0 Y0 V0 Y1). Both variants had `FormatInfo::of` entries since
  ~0.1.2 but no actual conversion path, so any caller hitting V4L2 /
  USB-webcam / DV / AVI feeds with `YUYV` or `UYVY` codec tags got
  `Error::Unsupported` from `convert()`. Now wired:
  - `Yuyv422` ↔ `Yuv422P` and `Uyvy422` ↔ `Yuv422P` — pure
    deinterleave / interleave shuffles with no colour math.
  - `Yuyv422` ↔ `Uyvy422` — two byte-swaps per 4-byte quad
    (`Y0 U` ↔ `U Y0`, `Y1 V` ↔ `V Y1`), exposed as the involutive
    `yuv::yuyv_uyvy_swap` helper.
  - `Yuyv422` / `Uyvy422` ↔ `Rgb24` / `Rgba` direct entries that
    bridge through the existing planar 4:2:2 colour math under any
    `ColorSpace` (BT.601/709/2020, limited/full). PSNR on a smooth
    gradient round-trip stays > 46 dB at BT.601 limited.
  - Odd widths are rejected with `Error::Invalid` (packed 4:2:2 has
    no representation for an unpaired luma sample) rather than
    silently truncating.
  - New `tests/packed_yuv422.rs` plus 3 unit tests in `yuv.rs` pin
    byte positions on hand-built 2×1 / 4×1 frames and check
    bit-exact planar↔packed round-trips on 16×8 / 32×16 random
    content. Total new test coverage: +13 tests.
- `FormatInfo::of` arms for the 6 high-bit-depth planar GBR(A) variants
  (`Gbrp10Le`, `Gbrap10Le`, `Gbrp12Le`, `Gbrap12Le`, `Gbrp14Le`,
  `Gbrap14Le`) added in `oxideav-core` 0.1.18, plus the previously
  missing `Yuv422P12Le` / `Yuv444P12Le`. Without these, dev/test
  consumers tripped the wildcard arm's `debug_assert!` and got a
  conservative single-plane fallback descriptor. Each new variant now
  reports the correct plane count, bit depth, alpha flag and planar
  layout. Tests pin every value.
- `YuvMatrix::BT2020` plus `ColorSpace::Bt2020Limited` /
  `ColorSpace::Bt2020Full` variants. The non-constant-luminance
  Y'CbCr matrix from ITU-R BT.2020-2 Table 4 (`kr = 0.2627,
  kb = 0.0593`) is now selectable via the same `ConvertOptions`
  path as the BT.601 / BT.709 matrices. The same coefficients
  cover BT.2100-3 Table 6 HDR signalling. Roundtrip tests pin
  PSNR > 38 dB (limited) and > 42 dB (full) on a synthetic gradient,
  and confirm neutral-grey (`R=G=B=128`) projects onto
  `Cb=Cr=128 ± 1` for both range modes.
- `transfer` module — opto-electronic / electro-optical transfer
  functions on `f32`, sourced clean-room from
  `docs/video/signal-metadata/`:
  - `bt709_oetf` / `bt709_inverse_oetf` (10-bit constants per
    BT.2020-2 Table 4).
  - `bt2020_12_oetf` / `bt2020_12_inverse_oetf` (12-bit precision).
  - `bt1886_eotf` / `bt1886_inverse_eotf` + `bt1886_eotf_with_levels`
    for non-zero black / non-unity peak white (BT.1886 Annex 1,
    γ = 2.40).
  - `pq_eotf` / `pq_inverse_eotf` (SMPTE ST 2084 / BT.2100-3 Table 4,
    peak 10 000 cd/m², constants m1, m2, c1, c2, c3 quoted in source).
  - `hlg_oetf` / `hlg_inverse_oetf` + `hlg_apply_ootf` /
    `hlg_inverse_ootf` (BT.2100-3 Table 5, with `a = 0.17883277,
    b = 0.28466892, c = 0.55991073`).
  - `hlg_system_gamma(l_w)` per BT.2100-3 Note 5f.
  Tests pin (a) round-trip OETF/EOTF identity to ±5e-5 across the
  unit interval, (b) spec anchor points (PQ E'=1 → 10 000 cd/m²;
  HLG E=1/12 → E'=0.5; BT.1886 V=1 → L=1), and (c) monotonicity
  across each curve.

### Fixed

- **`rgb48_to_rgb24` AVX2 path was writing 4 bytes past the end of `dst`
  on every call.** The SIMD inner loop stored a full 16-byte register
  every 2 pixels (advancing the destination cursor by 6) and only
  reserved a 2-pixel scalar tail (6 bytes), so the final iteration's
  10-byte spill ran 4 bytes past `dst[..pixels*3]`. On multi-row
  buffers the stomp landed in the next row (where it was promptly
  overwritten); on the **final** row the bytes went past the backing
  `Vec`'s allocation. When those happened to be glibc allocator
  metadata, malloc's `sysmalloc` assertion fired and aborted the
  process — observed on x86_64 Linux / Windows CI as
  `Fatal glibc error: malloc.c:2599 (sysmalloc): assertion failed`
  whenever a property-style sweep raised allocator churn enough to
  surface the corruption (commit `80e1d09` → reverted). Fix: enlarge
  the scalar-tail reserve from 2 to 6 pixels so the SIMD store's full
  16-byte footprint always fits inside the destination slice, and pin
  the contract with a regression unit test that runs `pixels = 1..=64`
  through tightly-sized `Vec` destinations plus an alloc-churn loop.
- **Pinned the over-store contract on the three sibling AVX2 swizzle
  paths that share the `rgb48_to_rgb24` bug shape.** `swizzle3`
  (15-byte advance, 16-byte store) and `rgba4_to_rgb3` (12-byte advance,
  16-byte store) emit a full register per iteration and rely on a
  reserved scalar tail (`pixels - 5` / `pixels - 4`) to keep the final
  store inside `dst`. Both were already correct, but had no regression
  test that would catch a shrunk tail reserve: the existing parity tests
  compare against an oversized scratch buffer, so a reintroduced over-run
  would stomp adjacent heap *without* failing a value assertion (exactly
  the silent-corruption mode that turned into a glibc `sysmalloc` abort
  for `rgb48_to_rgb24`). Added `src/rgb/swizzle_simd.rs` regression tests:
  tight-fit `dst` Vecs (backing allocation ends exactly at the output
  length) across `pixels = 1..=80`, plus a 2000-iteration alloc-churn
  loop that trips the allocator on any leaked over-write. `swizzle4` and
  `rgb3_to_rgba4` (store == advance, can't over-run) are covered too to
  lock in their read-side tail reserves. +5 unit tests; no API change.
- **CI miri job no longer hangs at its 6 h timeout.** The job (added
  2026-05-03) never went green: it hung first in `tests/palette.rs`
  (median-cut over a 256×256 random RGBA frame ≈ 65 k candidate colours,
  plus octree / Floyd–Steinberg roundtrips on 64–128 px frames) and would
  next have hung in `tests/property.rs` (loops of 100–500 random cases ×
  conversions, 50 000-pixel per-matrix sweeps, a 200 000-iteration
  premultiply sweep — the first property test alone needed ~7 min under
  the interpreter locally). Both files now shrink their corpus under
  `cfg(miri)` following the existing `tests/yuv_simd_parity.rs`
  convention — every test still runs and asserts under miri, only frame
  dimensions (palette: 256→24, 128→16, 64→8/16) and random case counts
  (property: 400/300/200/150→6-8, 50 k→400/matrix, 200 k→2 k, 500→10)
  shrink; statistical coverage stays the native run's job while miri
  exercises each code path's memory model. Native dimensions and counts
  are unchanged.

### Changed

- `criterion` is now an optional dependency behind a new `bench` feature
  (the two `[[bench]]` targets carry `required-features = ["bench"]`).
  Criterion pulls the `alloca` native crate, whose glibc allocator hooks
  abort the integration-test process on Linux (`Fatal glibc error:
  malloc.c sysmalloc assertion failed`). Keeping criterion off the
  default graph stops it linking into the test binaries; run benches with
  `cargo bench --features bench`. No library-API change.

### Added

- Re-introduce `tests/property.rs`: randomised xorshift PRNG sweep over
  the conversion surface (RGB swizzles, 3↔4 alpha promote/demote,
  8↔16-bit promote/demote, NV12/NV21↔Yuv420P interleave, YuvJ↔Yuv
  range rescale, panic-freedom, YUV↔RGB tolerance/PSNR floors,
  premul/unpremul bound). Originally landed in `80e1d09`, reverted in
  `6ea6cc7` because it exposed the `rgb48_to_rgb24` AVX2 overflow
  above. With that bug fixed the suite passes on every CI target.

## [0.1.5](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.4...v0.1.5) - 2026-05-03

### Other

- handle PixelFormat::Yuv411P
- replace never-match regex with semver_check = false

## [0.1.4](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.3...v0.1.4) - 2026-05-03

### Other

- add Porter-Duff over + glyph-mask blit primitives
- bump v4 -> v6
- add miri job (org-wide policy, custom CI variant)

### Added

- `alpha` module — Porter-Duff "over" composite primitives for RGBA
  buffers. Per-pixel `over_premul` / `over_straight`, `premultiply` /
  `unpremultiply`, `modulate_alpha`, full-buffer `over_buffer`, and
  glyph-style `blit_alpha_mask` (single-channel u8 mask × RGBA colour
  → RGBA framebuffer, with destination clipping). All re-exported from
  the crate root for the upcoming `oxideav-scribe` font crate and any
  future subtitle / overlay compositor. No new third-party deps.

## [0.1.3](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.2...v0.1.3) - 2026-05-02

### Other

- stay on 0.1.x during heavy dev (semver_check=false)
- drop redundant 'a lifetime on convert_in_place_if_same
- adopt slim VideoFrame shape
- pin release-plz to patch-only bumps

## [0.1.2](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.1...v0.1.2) - 2026-04-24

### Other

- bump criterion 0.5 → 0.8
- drop Cargo.lock — this crate is a library

## [0.1.1](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.1.0...v0.1.1) - 2026-04-19

### Other

- bump oxideav-core to 0.1.2
- add CMYK pixel format

## [0.0.5](https://github.com/OxideAV/oxideav-pixfmt/compare/v0.0.4...v0.0.5) - 2026-04-18

### Other

- rustfmt + clippy needless_range_loop / implicit_saturating_sub
- *(readme)* dual-track usage for standalone + oxideav callers
- *(yuv)* AVX2 RGB→YUV encode with pshufb load and chroma pair-sum
- AVX2 chroma upsample, gray→rgba, rgb48→rgb24, NV split
- *(rgb)* AVX2 pshufb swizzle — 7× on swizzle, promote, demote
- cover RGB swizzle, NV12, gray, deep-RGB, chroma resample
- add nightly job exercising --features nightly portable_simd
