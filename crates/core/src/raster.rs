//! Rasterizer for previews: paints the generated layers (back-to-front) on a
//! transparent or solid canvas with supersampling for anti-aliased edges.
//!
//! Uses compact `[u8; 4]` packed subpixels, analytical scanline spans
//! ([`ShapeScanline`]), and L2-resident tiled rendering parallelized with Rayon.

use image::RgbaImage;
use rayon::prelude::*;

use crate::model::{BackgroundMode, ShapeLayer, CANVAS_WORLD};
use crate::shapes::ShapeScanline;

/// Number of super-samples per axis used for a given output size.
pub fn supersample_factor(out_size: u32) -> u32 {
    if out_size >= 900 {
        2
    } else if out_size >= 300 {
        3
    } else {
        4
    }
}

struct PreparedLayer {
    scan: ShapeScanline,
    color: u32,
}

/// Renders `layers` into an RGBA image of `out_size x out_size` pixels.
///
/// * `BackgroundMode::Transparent` produces straight-alpha RGBA (unpainted
///   pixels are fully transparent).
/// * `BackgroundMode::Solid(rgb)` produces a fully opaque image.
pub fn render_layers(layers: &[ShapeLayer], out_size: u32, background: BackgroundMode) -> RgbaImage {
    let out = out_size.max(1);
    let ss = supersample_factor(out);
    let grid = out * ss;
    let px_size = CANVAS_WORLD / grid as f32;

    let bg_u32 = match background.solid_color() {
        Some(bg) => u32::from_ne_bytes([bg[0], bg[1], bg[2], 255]),
        None => 0u32,
    };
    let is_solid = !background.is_transparent();

    // Fast path: no layers at all.
    if layers.is_empty() {
        let mut raw = vec![0u8; (out * out * 4) as usize];
        if let Some(bg) = background.solid_color() {
            for px in raw.chunks_exact_mut(4) {
                px[0] = bg[0];
                px[1] = bg[1];
                px[2] = bg[2];
                px[3] = 255;
            }
        }
        return RgbaImage::from_raw(out, out, raw).expect("valid RGBA buffer size");
    }

    // Precompute analytical scanline clippers for all valid layers once.
    let prepared: Vec<PreparedLayer> = layers
        .iter()
        .filter_map(|l| {
            let scan = ShapeScanline::from_layer(l, grid, grid, px_size)?;
            let color = u32::from_ne_bytes([l.color[0], l.color[1], l.color[2], 255]);
            Some(PreparedLayer { scan, color })
        })
        .collect();

    // Precompute alpha LUT for k in 0..=(ss*ss).
    let ss_usize = ss as usize;
    let ss2 = ss_usize * ss_usize;
    let inv_ss2 = 1.0f32 / ss2 as f32;
    let mut alpha_lut = [0u8; 17];
    for k in 0..=ss2.min(16) {
        let a = (k as f32 * inv_ss2).clamp(0.0, 1.0);
        alpha_lut[k] = (a * 255.0).round() as u8;
    }

    // Tile size in output pixels: 64x64 -> 192x192x4B (144 KB) at ss=3,
    // 128x128x4B (64 KB) at ss=2, fitting inside each core's private L2 cache.
    const TILE_OUT: usize = 64;
    let out_usize = out as usize;
    let band_bytes = TILE_OUT * out_usize * 4;
    let max_tile_sub = TILE_OUT * ss_usize;
    let tile_buf_cap = max_tile_sub * max_tile_sub;

    let mut out_raw = vec![0u8; out_usize * out_usize * 4];

    out_raw
        .par_chunks_mut(band_bytes)
        .enumerate()
        .for_each_init(
            || (vec![0u32; tile_buf_cap], Vec::<usize>::with_capacity(prepared.len())),
            |(tile_buf, band_layers), (band_idx, band_out)| {
                let oy0 = band_idx * TILE_OUT;
                let band_h = band_out.len() / (out_usize * 4);
                let oy1 = oy0 + band_h;
                let gy0 = oy0 * ss_usize;
                let gy1 = oy1 * ss_usize;
                let sub_h = gy1 - gy0;

                // Filter layers that vertically overlap this band once.
                band_layers.clear();
                for (li, pl) in prepared.iter().enumerate() {
                    if pl.scan.y1 > gy0 && pl.scan.y0 < gy1 {
                        band_layers.push(li);
                    }
                }

                let mut ox0 = 0usize;
                while ox0 < out_usize {
                    let ox1 = (ox0 + TILE_OUT).min(out_usize);
                    let tile_w = ox1 - ox0;
                    let gx0 = ox0 * ss_usize;
                    let gx1 = ox1 * ss_usize;
                    let sub_w = gx1 - gx0;
                    let tile = &mut tile_buf[..sub_h * sub_w];
                    tile.fill(bg_u32);

                    for &li in band_layers.iter() {
                        let pl = &prepared[li];
                        if pl.scan.x1 <= gx0 || pl.scan.x0 >= gx1 {
                            continue;
                        }
                        let ry0 = pl.scan.y0.max(gy0);
                        let ry1 = pl.scan.y1.min(gy1);
                        let color = pl.color;
                        for py in ry0..ry1 {
                            if let Some((ix0, ix1)) = pl.scan.row_span_clipped(py, gx0, gx1) {
                                let row = (py - gy0) * sub_w;
                                tile[row + (ix0 - gx0)..row + (ix1 - gx0)].fill(color);
                            }
                        }
                    }

                    // Downsample the L1/L2-hot tile directly into the final RGBA band.
                    if is_solid {
                        downsample_tile_solid(
                            tile,
                            sub_w,
                            tile_w,
                            band_h,
                            ss_usize,
                            band_out,
                            out_usize,
                            ox0,
                        );
                    } else {
                        downsample_tile_transparent(
                            tile,
                            sub_w,
                            tile_w,
                            band_h,
                            ss_usize,
                            &alpha_lut,
                            band_out,
                            out_usize,
                            ox0,
                        );
                    }

                    ox0 = ox1;
                }
            },
        );

    RgbaImage::from_raw(out, out, out_raw).expect("valid RGBA buffer size")
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn downsample_tile_solid(
    tile: &[u32],
    sub_w: usize,
    tile_w: usize,
    tile_h: usize,
    ss: usize,
    band_out: &mut [u8],
    out_w: usize,
    ox0: usize,
) {
    match ss {
        2 => {
            for ly in 0..tile_h {
                let r0 = (ly * 2) * sub_w;
                let r1 = r0 + sub_w;
                let dst_row = (ly * out_w + ox0) * 4;
                for lx in 0..tile_w {
                    let sx = lx * 2;
                    let p00 = tile[r0 + sx].to_ne_bytes();
                    let p01 = tile[r0 + sx + 1].to_ne_bytes();
                    let p10 = tile[r1 + sx].to_ne_bytes();
                    let p11 = tile[r1 + sx + 1].to_ne_bytes();
                    let sr = p00[0] as u32 + p01[0] as u32 + p10[0] as u32 + p11[0] as u32;
                    let sg = p00[1] as u32 + p01[1] as u32 + p10[1] as u32 + p11[1] as u32;
                    let sb = p00[2] as u32 + p01[2] as u32 + p10[2] as u32 + p11[2] as u32;
                    let o = dst_row + lx * 4;
                    band_out[o] = ((sr + 2) >> 2) as u8;
                    band_out[o + 1] = ((sg + 2) >> 2) as u8;
                    band_out[o + 2] = ((sb + 2) >> 2) as u8;
                    band_out[o + 3] = 255;
                }
            }
        }
        3 => {
            for ly in 0..tile_h {
                let r0 = (ly * 3) * sub_w;
                let r1 = r0 + sub_w;
                let r2 = r1 + sub_w;
                let dst_row = (ly * out_w + ox0) * 4;
                for lx in 0..tile_w {
                    let sx = lx * 3;
                    let mut sr = 0u32;
                    let mut sg = 0u32;
                    let mut sb = 0u32;
                    for &base in &[r0 + sx, r1 + sx, r2 + sx] {
                        let a = tile[base].to_ne_bytes();
                        let b = tile[base + 1].to_ne_bytes();
                        let c = tile[base + 2].to_ne_bytes();
                        sr += a[0] as u32 + b[0] as u32 + c[0] as u32;
                        sg += a[1] as u32 + b[1] as u32 + c[1] as u32;
                        sb += a[2] as u32 + b[2] as u32 + c[2] as u32;
                    }
                    let o = dst_row + lx * 4;
                    band_out[o] = ((sr + 4) / 9) as u8;
                    band_out[o + 1] = ((sg + 4) / 9) as u8;
                    band_out[o + 2] = ((sb + 4) / 9) as u8;
                    band_out[o + 3] = 255;
                }
            }
        }
        _ => {
            let ss2 = (ss * ss) as u32;
            let half = ss2 >> 1;
            for ly in 0..tile_h {
                let dst_row = (ly * out_w + ox0) * 4;
                for lx in 0..tile_w {
                    let mut sr = 0u32;
                    let mut sg = 0u32;
                    let mut sb = 0u32;
                    for sy in 0..ss {
                        let row = (ly * ss + sy) * sub_w + lx * ss;
                        for sx in 0..ss {
                            let p = tile[row + sx].to_ne_bytes();
                            sr += p[0] as u32;
                            sg += p[1] as u32;
                            sb += p[2] as u32;
                        }
                    }
                    let o = dst_row + lx * 4;
                    band_out[o] = ((sr + half) / ss2) as u8;
                    band_out[o + 1] = ((sg + half) / ss2) as u8;
                    band_out[o + 2] = ((sb + half) / ss2) as u8;
                    band_out[o + 3] = 255;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn downsample_tile_transparent(
    tile: &[u32],
    sub_w: usize,
    tile_w: usize,
    tile_h: usize,
    ss: usize,
    alpha_lut: &[u8; 17],
    band_out: &mut [u8],
    out_w: usize,
    ox0: usize,
) {
    for ly in 0..tile_h {
        let dst_row = (ly * out_w + ox0) * 4;
        for lx in 0..tile_w {
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut k = 0u32;
            for sy in 0..ss {
                let row = (ly * ss + sy) * sub_w + lx * ss;
                for sx in 0..ss {
                    let v = tile[row + sx];
                    if v != 0 {
                        let p = v.to_ne_bytes();
                        sr += p[0] as u32;
                        sg += p[1] as u32;
                        sb += p[2] as u32;
                        k += 1;
                    }
                }
            }
            let o = dst_row + lx * 4;
            if k == 0 {
                band_out[o] = 0;
                band_out[o + 1] = 0;
                band_out[o + 2] = 0;
                band_out[o + 3] = 0;
            } else {
                let half = k >> 1;
                band_out[o] = ((sr + half) / k) as u8;
                band_out[o + 1] = ((sg + half) / k) as u8;
                band_out[o + 2] = ((sb + half) / k) as u8;
                band_out[o + 3] = alpha_lut[k as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ShapeKind, NATIVE_SIZE};

    fn layer(kind: ShapeKind, x: f32, y: f32, w: f32, h: f32, rot: f32, rgb: [u8; 3]) -> ShapeLayer {
        ShapeLayer::with_size(kind, x, y, w, h, rot, rgb)
    }

    #[test]
    fn empty_project_is_transparent() {
        let img = render_layers(&[], 64, BackgroundMode::Transparent);
        assert!(img.pixels().all(|p| p[3] == 0));
    }

    #[test]
    fn full_canvas_square_covers_everything() {
        // scale 2 -> 256 world units, exactly the canvas.
        let l = ShapeLayer {
            kind: ShapeKind::Square,
            x: 0.0,
            y: 0.0,
            scale_x: 2.0,
            scale_y: 2.0,
            rotation: 0.0,
            skew: 0.0,
            color: [200, 100, 50],
        };
        let img = render_layers(&[l], 32, BackgroundMode::Transparent);
        for p in img.pixels() {
            assert_eq!(p.0, [200, 100, 50, 255]);
        }
    }

    #[test]
    fn layers_paint_back_to_front() {
        let back = layer(ShapeKind::Square, 0.0, 0.0, 100.0, 100.0, 0.0, [255, 0, 0]);
        let front = layer(ShapeKind::Square, 0.0, 0.0, 50.0, 50.0, 0.0, [0, 255, 0]);
        let img = render_layers(&[back, front], 64, BackgroundMode::Transparent);
        // Centre pixel is the front layer (green), outer region is red.
        assert_eq!(img.get_pixel(32, 32).0[..3], [0, 255, 0]);
        assert_eq!(img.get_pixel(20, 32).0[..3], [255, 0, 0]);
    }

    #[test]
    fn circle_preview_matches_world_orientation() {
        // Circle in the upper half (positive world y = upper half of image).
        let l = layer(ShapeKind::Circle, 0.0, 60.0, 60.0, 60.0, 0.0, [0, 0, 255]);
        let img = render_layers(&[l], 64, BackgroundMode::Transparent);
        // World y=+60 maps to image y = (HALF - 60) / 256 * 64 = 17.
        assert!(img.get_pixel(32, 17)[3] > 200);
        assert_eq!(img.get_pixel(32, 50)[3], 0);
    }

    #[test]
    fn native_size_matches_full_canvas_scale() {
        assert_eq!(CANVAS_WORLD / NATIVE_SIZE, 2.0);
        let _ = layer(ShapeKind::Circle, 0.0, 0.0, 10.0, 10.0, 0.0, [0, 0, 0]);
    }

    #[test]
    fn tiled_render_matches_reference_float_renderer() {
        use crate::shapes::{contains_world};
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        let mut layers = Vec::new();
        for _ in 0..40 {
            let kind = ShapeKind::ALL[rng.gen_range(0..4)];
            layers.push(ShapeLayer {
                kind,
                x: rng.gen_range(-100.0..100.0),
                y: rng.gen_range(-100.0..100.0),
                scale_x: rng.gen_range(0.1..1.2),
                scale_y: rng.gen_range(0.1..1.2),
                rotation: rng.gen_range(0.0..360.0),
                skew: 0.0,
                color: [rng.gen(), rng.gen(), rng.gen()],
            });
        }

        for &(out, bg) in &[
            (150u32, BackgroundMode::Transparent),
            (150u32, BackgroundMode::Solid([20, 24, 38])),
        ] {
            let got = render_layers(&layers, out, bg);
            // Brute-force reference using exact world_to_local (no drift).
            let ss = supersample_factor(out);
            let grid = out * ss;
            let px_size = CANVAS_WORLD / grid as f32;
            let mut ref_buf = vec![[0.0f32; 4]; (grid * grid) as usize];
            if let Some(c) = bg.solid_color() {
                ref_buf.fill([c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0]);
            }
            for l in &layers {
                let col = [l.color[0] as f32 / 255.0, l.color[1] as f32 / 255.0, l.color[2] as f32 / 255.0, 1.0];
                let (min_x, min_y, max_x, max_y) = crate::shapes::world_aabb(l);
                let x0 = (((min_x + crate::model::HALF_CANVAS) / px_size).floor() as i32).max(0) as u32;
                let x1 = (((max_x + crate::model::HALF_CANVAS) / px_size).ceil() as i32).min(grid as i32).max(0) as u32;
                let y0 = (((crate::model::HALF_CANVAS - max_y) / px_size).floor() as i32).max(0) as u32;
                let y1 = (((crate::model::HALF_CANVAS - min_y) / px_size).ceil() as i32).min(grid as i32).max(0) as u32;
                for py in y0..y1 {
                    let wy = crate::model::HALF_CANVAS - (py as f32 + 0.5) * px_size;
                    for px in x0..x1 {
                        let wx = -crate::model::HALF_CANVAS + (px as f32 + 0.5) * px_size;
                        if contains_world(l, wx, wy) {
                            ref_buf[(py * grid + px) as usize] = col;
                        }
                    }
                }
            }
            let inv = 1.0 / (ss * ss) as f32;
            let mut diff_px = 0usize;
            let mut max_ch_diff = 0u8;
            for oy in 0..out {
                for ox in 0..out {
                    let mut acc = [0.0f32; 4];
                    for sy in 0..ss {
                        let row = ((oy * ss + sy) * grid) as usize;
                        for sx in 0..ss {
                            let p = ref_buf[row + (ox * ss + sx) as usize];
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                            acc[3] += p[3];
                        }
                    }
                    let a = acc[3] * inv;
                    let expected = if a <= 1e-4 {
                        [0u8; 4]
                    } else {
                        [
                            ((acc[0] * inv / a).clamp(0.0, 1.0) * 255.0).round() as u8,
                            ((acc[1] * inv / a).clamp(0.0, 1.0) * 255.0).round() as u8,
                            ((acc[2] * inv / a).clamp(0.0, 1.0) * 255.0).round() as u8,
                            (a.clamp(0.0, 1.0) * 255.0).round() as u8,
                        ]
                    };
                    let actual = got.get_pixel(ox, oy).0;
                    if actual != expected {
                        diff_px += 1;
                        for c in 0..4 {
                            max_ch_diff = max_ch_diff.max(actual[c].abs_diff(expected[c]));
                        }
                    }
                }
            }
            eprintln!("out={out} bg={bg:?}: diff_px={diff_px}/{} max_ch_diff={max_ch_diff}", out * out);
            assert!(
                max_ch_diff <= 1,
                "out={out} bg={bg:?}: max channel diff {max_ch_diff} (diff_px={diff_px})"
            );
            assert!(
                diff_px * 100 < (out * out) as usize * 2,
                "out={out} bg={bg:?}: too many differing pixels {diff_px}"
            );
        }
    }
}
