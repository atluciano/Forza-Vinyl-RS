//! Native Forza binary encoders: `C_group`, `header` and thumbnails.
//!
//! These are pure encoders (no game files touched) used by the direct exporter
//! in `direct.rs`. Formats follow ForzaLiveryStudio's documentation and
//! `cgroup_codec.cpp` / `nested_payload.cpp` / `header_codec.cpp` /
//! `game_export.cpp` (AGPL-3.0):
//!
//! * `C_group`: `[u32 compressed_len][u32 uncompressed_len][zlib payload]`.
//!   The payload (generation 3, "gyvl" v1) is a standalone flat root group:
//!   `gyvl`, u32 1, u32 0, root transform marker 0x03 + 4 floats (0,0,1,0),
//!   counted child header `0x20 count blocks 00 00 bitmap[blocks]`, then one
//!   32-byte record per shape (`00 02` + shape payload) and a `00 01` closing
//!   pair. Shapes are written relative to the centre of the artwork bounds
//!   (same as FLS `centerArtwork = true`).
//! * `header`: metadata blob with UTF-16LE strings, creator tag, asset type
//!   field block, section prefix/marker/padding, shape count and a GUID.

use std::io::{Cursor, Write};

use flate2::write::ZlibEncoder;
use flate2::Compression;
use image::ImageFormat;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::model::{normalize_rotation, BackgroundMode, ShapeKind, ShapeLayer, VinylGroup};
use crate::raster::render_layers;
use crate::shapes::local_to_world;

/// Target Forza titles supported by the direct exporter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForzaTitle {
    Fh4,
    Fh5,
    Fh6,
}

impl ForzaTitle {
    pub const ALL: [ForzaTitle; 3] = [ForzaTitle::Fh4, ForzaTitle::Fh5, ForzaTitle::Fh6];

    pub fn label(self) -> &'static str {
        match self {
            ForzaTitle::Fh4 => "Forza Horizon 4",
            ForzaTitle::Fh5 => "Forza Horizon 5",
            ForzaTitle::Fh6 => "Forza Horizon 6",
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            ForzaTitle::Fh4 => "FH4",
            ForzaTitle::Fh5 => "FH5",
            ForzaTitle::Fh6 => "FH6",
        }
    }

    /// Native header format version for group assets.
    pub fn header_version(self) -> u32 {
        match self {
            ForzaTitle::Fh4 => 4,
            ForzaTitle::Fh5 => 6,
            ForzaTitle::Fh6 => 7,
        }
    }

    /// Executable names used to detect a running game.
    pub fn exe_names(self) -> &'static [&'static str] {
        match self {
            ForzaTitle::Fh4 => &["ForzaHorizon4.exe"],
            ForzaTitle::Fh5 => &["ForzaHorizon5.exe"],
            ForzaTitle::Fh6 => &["ForzaHorizon6.exe"],
        }
    }

    /// Steam application id.
    pub fn steam_appid(self) -> Option<u32> {
        match self {
            ForzaTitle::Fh4 => Some(1293830),
            ForzaTitle::Fh5 => Some(1551360),
            ForzaTitle::Fh6 => Some(2483190),
        }
    }

    /// WGS profile title suffix (folder name `u_<xuid>_<titleid>`).
    pub fn wgs_title_id(self) -> Option<&'static str> {
        match self {
            ForzaTitle::Fh4 => Some("000000000000000000000000765B6743"),
            ForzaTitle::Fh5 => Some("0000000000000000000000007900C3C7"),
            ForzaTitle::Fh6 => None,
        }
    }
}

#[derive(Debug, Error)]
pub enum NativeError {
    #[error("erro de E/S: {0}")]
    Io(#[from] std::io::Error),
    #[error("erro ao codificar: {0}")]
    Encode(String),
}

/// A fully encoded native group ready to be written into a save.
#[derive(Debug, Clone)]
pub struct NativeGroupAsset {
    /// Deflated `C_group` payload (wrapped with compressed/uncompressed lengths).
    pub c_group: Vec<u8>,
    /// Standalone `header` blob.
    pub header: Vec<u8>,
    /// Thumbnail image bytes (`thumb.png` except FH6 which uses `thumb.webp`).
    pub thumbnail: Vec<u8>,
    /// File extension for the thumbnail: "png" or "webp".
    pub thumbnail_ext: &'static str,
    /// Number of shapes in the payload.
    pub shape_count: u32,
}

/// Header flavour variants used by the different export paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderFlavour {
    /// `nativeHeader` for FH4/FH5 loose assets (fields block, trailing = 2 zero bytes + count + 16 zero bytes).
    Native,
    /// `buildGroupHeader` used by FLS for FH6 PGS folders: v7, has car id (0), no trailing.
    GroupV7,
    /// WGS append for FH5 groups: sectionPrefix[0] = 1, trailing cleared, SYSTEMTIME in field block.
    WgsFh5,
    /// WGS append for FH4 groups: TRAILING like native, SYSTEMTIME in field block.
    WgsFh4,
}

/// A local date/time snapshot (avoids recomputing "now" in the middle of an export).
#[derive(Debug, Clone, Copy)]
pub struct DateTimeParts {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub millisecond: u16,
    /// 0 = Sunday .. 6 = Saturday (SYSTEMTIME dayOfWeek % 7).
    pub day_of_week: u8,
}

/// Local time (falls back to UTC if the local offset is unavailable).
pub fn local_now() -> time::OffsetDateTime {
    time::OffsetDateTime::now_local().unwrap_or_else(|_| time::OffsetDateTime::now_utc())
}

impl DateTimeParts {
    pub fn now() -> Self {
        Self::from_offset(local_now())
    }

    pub fn from_offset(dt: time::OffsetDateTime) -> Self {
        Self {
            year: dt.year().clamp(0, 9999) as u16,
            month: dt.month() as u8,
            day: dt.day(),
            hour: dt.hour(),
            minute: dt.minute(),
            second: dt.second(),
            millisecond: (dt.millisecond().clamp(0, 999)) as u16,
            day_of_week: dt.weekday().number_days_from_sunday() as u8,
        }
    }

    pub fn stamp_compact(&self) -> String {
        format!(
            "{:04}{:02}{:02}{:02}{:02}{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }

    pub fn stamp_human(&self) -> String {
        format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }
}

/// Random 16-byte identifier (GUID / asset id).
pub fn random_id16() -> [u8; 16] {
    let mut id = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut id);
    id
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_utf16(out: &mut Vec<u8>, text: &str) -> usize {
    let units: Vec<u16> = text.encode_utf16().collect();
    for u in &units {
        push_u16(out, *u);
    }
    units.len()
}

/// Native geometry half extents used by FLS's `spriteHalfExtents` (all our
/// shapes have size <= 128; the triangle is slightly shorter vertically).
fn shape_half_extents(kind: ShapeKind) -> (f32, f32) {
    match kind {
        ShapeKind::Triangle => (64.0, 55.430_4),
        _ => (64.0, 64.0),
    }
}

/// Centre of the bounding box of all shape corners (FLS `shapesOrigin` with
/// `centerArtwork = true`).
pub fn artwork_origin(layers: &[ShapeLayer]) -> (f32, f32) {
    if layers.is_empty() {
        return (0.0, 0.0);
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for layer in layers {
        let (hx, hy) = shape_half_extents(layer.kind);
        for (lx, ly) in [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)] {
            let (wx, wy) = local_to_world(layer, lx, ly);
            min_x = min_x.min(wx);
            min_y = min_y.min(wy);
            max_x = max_x.max(wx);
            max_y = max_y.max(wy);
        }
    }
    ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5)
}

/// Builds the uncompressed generation-3 `C_group` payload (flat root group).
pub fn build_group_payload(group: &VinylGroup) -> Result<Vec<u8>, NativeError> {
    let count = group.layers.len();
    if count == 0 {
        return Err(NativeError::Encode("grupo sem camadas visíveis".into()));
    }
    if count > 65_535 {
        return Err(NativeError::Encode(format!("formas demais para o bitmap de filhos: {count}")));
    }
    let (origin_x, origin_y) = artwork_origin(&group.layers);
    let blocks = (count + 7) / 8;

    let mut out = Vec::with_capacity(32 + blocks + count * 32 + 2);
    // Standalone vinyl prefix (generation 3): "gyvl", version 1, reserved 0,
    // root transform marker 0x03 + px, py, scale, rotation.
    out.extend_from_slice(b"gyvl");
    push_u32(&mut out, 1);
    push_u32(&mut out, 0);
    out.push(0x03);
    push_f32(&mut out, 0.0);
    push_f32(&mut out, 0.0);
    push_f32(&mut out, 1.0);
    push_f32(&mut out, 0.0);
    // Root counted child header: marker 0x20, u16 count, u16 bitmap bytes,
    // 2 control bytes, bitmap (all shapes -> all zero bits).
    out.push(0x20);
    push_u16(&mut out, count as u16);
    push_u16(&mut out, blocks as u16);
    out.push(0x00);
    out.push(0x00);
    out.extend(std::iter::repeat(0u8).take(blocks));

    for (i, layer) in group.layers.iter().enumerate() {
        // Generation 3 root export (FLS `buildGroupPayload`): the first shape is
        // "bare" (31 bytes: just the 0x02 marker + payload, no state byte); the
        // following shapes carry the 0x00 state byte (32 bytes: 00 02 + payload).
        if i > 0 {
            out.push(0x00);
        }
        out.push(0x02);
        push_u16(&mut out, layer.kind.shape_id());
        push_f32(&mut out, normalize_rotation(layer.rotation));
        push_f32(&mut out, layer.x - origin_x);
        push_f32(&mut out, layer.y - origin_y);
        push_f32(&mut out, layer.scale_x);
        push_f32(&mut out, layer.scale_y);
        push_f32(&mut out, layer.skew);
        out.push(layer.color[2]); // B
        out.push(layer.color[1]); // G
        out.push(layer.color[0]); // R
        out.push(255); // A
    }
    // Root close: 0x00 + 0x01 (generation 3, no nested groups).
    out.push(0x00);
    out.push(0x01);
    Ok(out)
}

/// Wraps a payload with the `C_group` container: lengths + zlib stream.
pub fn deflate_container(payload: &[u8]) -> Result<Vec<u8>, NativeError> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(payload)
        .map_err(|e| NativeError::Encode(format!("falha ao comprimir zlib: {e}")))?;
    let compressed = encoder
        .finish()
        .map_err(|e| NativeError::Encode(format!("falha ao finalizar zlib: {e}")))?;
    let mut out = Vec::with_capacity(8 + compressed.len());
    push_u32(&mut out, compressed.len() as u32);
    push_u32(&mut out, payload.len() as u32);
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// Builds the `header` blob.
///
/// * `name` – display name shown in game (UTF-16LE).
/// * `shape_count` – number of layers (`typeValue` in the header).
/// * `title` – destination game (selects version 4 / 6 / 7 layout).
/// * `flavour` – export flavour (native loose, FH6 group header, WGS).
/// * `creator_tag` – 8 bytes (WGS profile identity; zeros otherwise).
/// * `guid` – 16-byte asset GUID.
/// * `creator_name` – optional creator display name.
/// * `now` – timestamp used for date and (WGS) SYSTEMTIME fields.
#[allow(clippy::too_many_arguments)]
pub fn build_group_header(
    name: &str,
    shape_count: u32,
    title: ForzaTitle,
    flavour: HeaderFlavour,
    creator_tag: [u8; 8],
    guid: [u8; 16],
    creator_name: &str,
    now: &DateTimeParts,
) -> Vec<u8> {
    let version: u32 = match flavour {
        HeaderFlavour::GroupV7 => 7,
        HeaderFlavour::WgsFh5 => 6,
        HeaderFlavour::WgsFh4 => 4,
        HeaderFlavour::Native => title.header_version(),
    };
    let has_car_id = matches!(flavour, HeaderFlavour::GroupV7);
    let wgs = matches!(flavour, HeaderFlavour::WgsFh5 | HeaderFlavour::WgsFh4);

    let mut field_block = [0u8; 16];
    // Asset type 2 = vinyl group (12..16), see FLS nativeHeader.
    field_block[12] = 2;
    if wgs || matches!(flavour, HeaderFlavour::Native) {
        // Real save headers carry the creation time in the first 12 bytes of the
        // field block as a SYSTEMTIME (same as FLS `setHeaderCreationTime`):
        // dayOfWeek%7, day, hour, minute, second, millisecond (u16 each).
        let vals = [
            now.day_of_week as u16 % 7,
            now.day as u16,
            now.hour as u16,
            now.minute as u16,
            now.second as u16,
            now.millisecond,
        ];
        for (i, v) in vals.iter().enumerate() {
            field_block[i * 2] = (*v & 0xff) as u8;
            field_block[i * 2 + 1] = (*v >> 8) as u8;
        }
    }

    let mut out = Vec::with_capacity(160);
    push_u32(&mut out, version);
    let name_units = name.encode_utf16().count();
    push_u32(&mut out, name_units as u32);
    push_utf16(&mut out, name);
    push_u32(&mut out, 0); // draft: empty description
    push_u16(&mut out, now.year);
    out.push(now.month);
    out.push(0); // day = 0 (draft header, same as FLS defaultDraftHeader)
    out.extend_from_slice(&field_block);
    out.extend_from_slice(&creator_tag);
    let creator_units = creator_name.encode_utf16().count();
    push_u32(&mut out, creator_units as u32);
    push_utf16(&mut out, creator_name);

    // Section prefix (28 bytes).
    let mut section_prefix = [0u8; 28];
    if matches!(flavour, HeaderFlavour::WgsFh5) {
        section_prefix[0] = 1;
    }
    out.extend_from_slice(&section_prefix);
    // Marker 01 02 + padding (3 zero bytes for v4/v6, 7 for v7).
    out.push(0x01);
    out.push(0x02);
    let padding_len = if version == 7 { 7 } else { 3 };
    out.extend(std::iter::repeat(0u8).take(padding_len));
    // typeValue = shape count; v7 (FH6 group) includes carId (0).
    push_u32(&mut out, shape_count);
    if has_car_id {
        push_u32(&mut out, 0);
    }
    out.extend_from_slice(&guid);

    // Trailing bytes.
    if version == 7 {
        // buildGroupHeader has no trailing bytes.
    } else if matches!(flavour, HeaderFlavour::WgsFh5) {
        // FH5 WGS group: trailing cleared.
    } else {
        // FH4/FH5 non-livery native trailing: 2 zero bytes + shape count + 16 zero bytes.
        out.push(0);
        out.push(0);
        push_u32(&mut out, shape_count);
        out.extend(std::iter::repeat(0u8).take(16));
    }
    out
}

fn encode_thumbnail(group: &VinylGroup, format: ImageFormat) -> Result<Vec<u8>, NativeError> {
    let img = render_layers(&group.layers, 256, BackgroundMode::Transparent);
    let mut buf = Vec::new();
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut Cursor::new(&mut buf), format)
        .map_err(|e| NativeError::Encode(format!("falha ao codificar miniatura: {e}")))?;
    Ok(buf)
}

/// Builds all native blobs for a group export (minus container naming).
///
/// `flavour` selects native loose (FH4/FH5), FH6 group (v7), or WGS headers.
#[allow(clippy::too_many_arguments)]
pub fn encode_group_asset(
    group: &VinylGroup,
    name: &str,
    title: ForzaTitle,
    flavour: HeaderFlavour,
    creator_tag: [u8; 8],
    creator_name: &str,
    guid: [u8; 16],
    now: &DateTimeParts,
) -> Result<NativeGroupAsset, NativeError> {
    let payload = build_group_payload(group)?;
    let c_group = deflate_container(&payload)?;
    let shape_count = group.layers.len() as u32;
    let header = build_group_header(name, shape_count, title, flavour, creator_tag, guid, creator_name, now);
    let (thumbnail, thumbnail_ext) = if title == ForzaTitle::Fh6 {
        (encode_thumbnail(group, ImageFormat::WebP)?, "webp")
    } else {
        (encode_thumbnail(group, ImageFormat::Png)?, "png")
    };
    Ok(NativeGroupAsset {
        c_group,
        header,
        thumbnail,
        thumbnail_ext,
        shape_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::ZlibDecoder;
    use image::RgbaImage;
    use std::io::Read;

    fn sample_group() -> VinylGroup {
        VinylGroup::new(
            "teste",
            vec![
                ShapeLayer {
                    kind: ShapeKind::Square,
                    x: 0.0,
                    y: 0.0,
                    scale_x: 2.0,
                    scale_y: 2.0,
                    rotation: 0.0,
                    skew: 0.0,
                    color: [10, 20, 30],
                },
                ShapeLayer {
                    kind: ShapeKind::Circle,
                    x: -30.0,
                    y: 40.0,
                    scale_x: 0.5,
                    scale_y: 0.25,
                    rotation: 45.0,
                    skew: 0.0,
                    color: [255, 128, 0],
                },
            ],
        )
    }

    fn now_parts() -> DateTimeParts {
        DateTimeParts {
            year: 2026,
            month: 12,
            day: 27,
            hour: 11,
            minute: 30,
            second: 15,
            millisecond: 500,
            day_of_week: 0,
        }
    }

    #[test]
    fn payload_layout_matches_generation_three_flat_root() {
        let group = sample_group();
        let payload = build_group_payload(&group).unwrap();
        assert_eq!(&payload[0..4], b"gyvl");
        assert_eq!(u32::from_le_bytes(payload[4..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(payload[8..12].try_into().unwrap()), 0);
        assert_eq!(payload[12], 0x03); // generation 3 transform marker
        assert_eq!(&payload[13..29], &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0]); // 0,0,1,0
        assert_eq!(payload[29], 0x20); // root counted group marker
        assert_eq!(u16::from_le_bytes(payload[30..32].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(payload[32..34].try_into().unwrap()), 1); // bitmap bytes
        assert_eq!(&payload[34..36], &[0, 0]); // control
        assert_eq!(payload[36], 0x00); // bitmap: both are shapes
        let layer_start = 0x24 + 1;
        // First record bare (31 bytes), second record framed (32 bytes), closing 2 bytes.
        assert_eq!(payload.len(), layer_start + 31 + 32 + 2);

        // Record 0 (bare): 02 + shape id 101, rotation 0, x/y relative to origin.
        let (ox, oy) = artwork_origin(&group.layers);
        let r0 = &payload[layer_start..layer_start + 31];
        assert_eq!(r0[0], 0x02);
        assert_eq!(u16::from_le_bytes(r0[1..3].try_into().unwrap()), 101);
        assert_eq!(f32::from_le_bytes(r0[3..7].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(r0[7..11].try_into().unwrap()), 0.0 - ox);
        assert_eq!(f32::from_le_bytes(r0[11..15].try_into().unwrap()), 0.0 - oy);
        assert_eq!(f32::from_le_bytes(r0[15..19].try_into().unwrap()), 2.0);
        assert_eq!(f32::from_le_bytes(r0[19..23].try_into().unwrap()), 2.0);
        assert_eq!(f32::from_le_bytes(r0[23..27].try_into().unwrap()), 0.0);
        assert_eq!(&r0[27..31], &[30, 20, 10, 255]); // BGRA = B30,G20,R10,A255

        // Record 1: 00 02 framed, circle 102, rotation 45.
        let r1 = &payload[layer_start + 31..layer_start + 63];
        assert_eq!(&r1[0..2], &[0x00, 0x02]);
        assert_eq!(u16::from_le_bytes(r1[2..4].try_into().unwrap()), 102);
        assert_eq!(f32::from_le_bytes(r1[4..8].try_into().unwrap()), 45.0);
        assert_eq!(f32::from_le_bytes(r1[8..12].try_into().unwrap()), -30.0 - ox);
        assert_eq!(f32::from_le_bytes(r1[12..16].try_into().unwrap()), 40.0 - oy);
        assert_eq!(&r1[28..32], &[0, 128, 255, 255]);

        // Closing pair.
        assert_eq!(&payload[payload.len() - 2..], &[0x00, 0x01]);
    }

    #[test]
    fn single_shape_is_centred_at_origin() {
        let group = VinylGroup::new(
            "um",
            vec![ShapeLayer {
                kind: ShapeKind::Square,
                x: 50.0,
                y: -20.0,
                scale_x: 1.0,
                scale_y: 1.0,
                rotation: 0.0,
                skew: 0.0,
                color: [1, 2, 3],
            }],
        );
        let payload = build_group_payload(&group).unwrap();
        let rec = &payload[0x24 + 1..]; // bare record: 02 + payload
        assert_eq!(f32::from_le_bytes(rec[7..11].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(rec[11..15].try_into().unwrap()), 0.0);
    }

    #[test]
    fn container_wraps_zlib_payload() {
        let group = sample_group();
        let payload = build_group_payload(&group).unwrap();
        let wrapped = deflate_container(&payload).unwrap();
        let comp_len = u32::from_le_bytes(wrapped[0..4].try_into().unwrap()) as usize;
        let uncomp_len = u32::from_le_bytes(wrapped[4..8].try_into().unwrap()) as usize;
        assert_eq!(uncomp_len, payload.len());
        assert_eq!(comp_len, wrapped.len() - 8);
        let mut out = Vec::new();
        ZlibDecoder::new(&wrapped[8..]).read_to_end(&mut out).unwrap();
        assert_eq!(out, payload);
    }

    #[test]
    fn fh5_header_fields() {
        let h = build_group_header(
            "minha-arte",
            1500,
            ForzaTitle::Fh5,
            HeaderFlavour::Native,
            [0; 8],
            [0xAB; 16],
            "",
            &now_parts(),
        );
        let mut off = 0usize;
        let version = u32::from_le_bytes(h[off..off + 4].try_into().unwrap());
        off += 4;
        assert_eq!(version, 6);
        let name_len = u32::from_le_bytes(h[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        let name_units: Vec<u16> = (0..name_len)
            .map(|i| u16::from_le_bytes(h[off + i * 2..off + i * 2 + 2].try_into().unwrap()))
            .collect();
        assert_eq!(String::from_utf16(&name_units).unwrap(), "minha-arte");
        off += name_len * 2;
        // description empty
        assert_eq!(u32::from_le_bytes(h[off..off + 4].try_into().unwrap()), 0);
        off += 4;
        assert_eq!(u16::from_le_bytes(h[off..off + 2].try_into().unwrap()), 2026);
        assert_eq!(h[off + 2], 12);
        assert_eq!(h[off + 3], 0);
        off += 4;
        assert_eq!(h[off + 12], 2); // vinyl group asset type
        off += 16; // field block
        assert_eq!(&h[off..off + 8], &[0; 8]); // creator tag
        off += 8;
        assert_eq!(u32::from_le_bytes(h[off..off + 4].try_into().unwrap()), 0); // creator name len
        off += 4;
        assert_eq!(&h[off..off + 28], &[0u8; 28]); // section prefix
        off += 28;
        assert_eq!(&h[off..off + 2], &[0x01, 0x02]); // marker
        off += 2;
        assert_eq!(&h[off..off + 3], &[0, 0, 0]); // padding v6
        off += 3;
        assert_eq!(u32::from_le_bytes(h[off..off + 4].try_into().unwrap()), 1500); // typeValue
        off += 4;
        assert_eq!(&h[off..off + 16], &[0xAB; 16]); // guid
        off += 16;
        assert_eq!(&h[off..off + 2], &[0, 0]);
        assert_eq!(u32::from_le_bytes(h[off + 2..off + 6].try_into().unwrap()), 1500);
        assert_eq!(&h[off + 6..off + 22], &[0u8; 16]);
        off += 22;
        assert_eq!(off, h.len());
    }

    #[test]
    fn fh6_group_header_has_car_id_and_no_trailing() {
        let h = build_group_header("x", 7, ForzaTitle::Fh6, HeaderFlavour::GroupV7, [0; 8], [1; 16], "", &now_parts());
        // Find the marker 01 02 after the section prefix.
        let prefix_pos = 4 + 4 + 2 + 4 + 4 + 16 + 8 + 4 + 28;
        assert_eq!(&h[prefix_pos..prefix_pos + 2], &[0x01, 0x02]);
        assert_eq!(&h[prefix_pos + 2..prefix_pos + 9], &[0u8; 7]);
        let type_off = prefix_pos + 9;
        assert_eq!(u32::from_le_bytes(h[type_off..type_off + 4].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(h[type_off + 4..type_off + 8].try_into().unwrap()), 0); // carId 0
        assert_eq!(&h[type_off + 8..type_off + 24], &[1u8; 16]);
        assert_eq!(type_off + 24, h.len()); // no trailing
    }

    #[test]
    fn thumbnails_encode() {
        let group = sample_group();
        let png = encode_thumbnail(&group, ImageFormat::Png).unwrap();
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        // WebP encoder may or may not be compiled in depending on image features.
        match encode_thumbnail(&group, ImageFormat::WebP) {
            Ok(webp) => assert!(webp.len() > 12 && &webp[0..4] == b"RIFF" && &webp[8..12] == b"WEBP"),
            Err(e) => eprintln!("webp indisponível: {e}"),
        }
    }

    #[test]
    fn empty_group_is_rejected() {
        let g = VinylGroup::new("vazio", vec![]);
        assert!(build_group_payload(&g).is_err());
    }

    #[test]
    fn unused_helpers() {
        // Keep imports used in test builds.
        let _img: RgbaImage = RgbaImage::new(1, 1);
    }
}
