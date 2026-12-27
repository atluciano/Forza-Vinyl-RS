//! Rasterizer for previews: paints the generated layers (back-to-front) on a
//! transparent or solid canvas with supersampling for anti-aliased edges.

use image::{Rgba, RgbaImage};

use crate::model::{BackgroundMode, ShapeLayer, CANVAS_WORLD, HALF_CANVAS};
use crate::shapes::{contains_local, world_aabb};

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

    // Premultiplied RGBA in 0..1 space.
    let mut buf = vec![[0.0f32; 4]; (grid * grid) as usize];
    if let Some(bg) = background.solid_color() {
        let c = [bg[0] as f32 / 255.0, bg[1] as f32 / 255.0, bg[2] as f32 / 255.0, 1.0];
        buf.fill(c);
    }

    for layer in layers {
        paint_layer(&mut buf, grid, px_size, layer);
    }

    downsample(&buf, grid, out, ss)
}

fn paint_layer(buf: &mut [[f32; 4]], grid: u32, px_size: f32, layer: &ShapeLayer) {
    if layer.scale_x <= 0.0 || layer.scale_y <= 0.0 || !layer.scale_x.is_finite() || !layer.scale_y.is_finite() {
        return;
    }
    let (min_x, min_y, max_x, max_y) = world_aabb(layer);
    let g = grid as f32;

    // Pixel range [x0, x1) x [y0, y1) whose centres may be inside the layer.
    let fx0 = ((min_x + HALF_CANVAS) / px_size).floor();
    let fx1 = ((max_x + HALF_CANVAS) / px_size).ceil();
    let fy0 = ((HALF_CANVAS - max_y) / px_size).floor();
    let fy1 = ((HALF_CANVAS - min_y) / px_size).ceil();
    if fx1 <= 0.0 || fy1 <= 0.0 || fx0 >= g || fy0 >= g {
        return;
    }
    let x0 = fx0.max(0.0) as u32;
    let y0 = fy0.max(0.0) as u32;
    let x1 = (fx1.min(g) as u32).min(grid);
    let y1 = (fy1.min(g) as u32).min(grid);
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let color = [
        layer.color[0] as f32 / 255.0,
        layer.color[1] as f32 / 255.0,
        layer.color[2] as f32 / 255.0,
        1.0,
    ];

    // Incremental local coordinates (see shapes::world_to_local).
    let (sin, cos) = layer.rotation.to_radians().sin_cos();
    let inv_sx = 1.0 / layer.scale_x;
    let inv_sy = 1.0 / layer.scale_y;
    let skew = layer.skew;

    let wx0 = -HALF_CANVAS + (x0 as f32 + 0.5) * px_size;
    let wy0 = HALF_CANVAS - (y0 as f32 + 0.5) * px_size;

    // R^-1 * (p - T) at the first pixel of the bbox.
    let dx0 = wx0 - layer.x;
    let dy0 = wy0 - layer.y;
    let u0 = cos * dx0 + sin * dy0;
    let v0 = -sin * dx0 + cos * dy0;

    // Local increments for +1 pixel in x (world x += px_size):
    // u += cos*px, v += -sin*px, then local = S^-1 * Shear^-1 * (u, v).
    let du_dx = cos * px_size;
    let dv_dx = -sin * px_size;
    let dlx_dx = (du_dx - skew * dv_dx) * inv_sx;
    let dly_dx = dv_dx * inv_sy;
    // Per-row world step for +1 pixel in y (world y -= px_size):
    // u += -sin*px, v += -cos*px.
    let du_dy = -sin * px_size;
    let dv_dy = -cos * px_size;

    for py in y0..y1 {
        let row_off = (py - y0) as f32;
        let mut lx = (u0 + row_off * du_dy - skew * (v0 + row_off * dv_dy)) * inv_sx;
        let mut ly = (v0 + row_off * dv_dy) * inv_sy;
        let base = (py * grid) as usize;
        for px in x0..x1 {
            if contains_local(layer.kind, lx, ly) {
                buf[base + px as usize] = color;
            }
            lx += dlx_dx;
            ly += dly_dx;
        }
    }
}

fn downsample(buf: &[[f32; 4]], grid: u32, out: u32, ss: u32) -> RgbaImage {
    let mut img = RgbaImage::new(out, out);
    let inv = 1.0 / (ss * ss) as f32;
    for oy in 0..out {
        for ox in 0..out {
            let mut acc = [0.0f32; 4];
            for sy in 0..ss {
                let row = ((oy * ss + sy) * grid) as usize;
                for sx in 0..ss {
                    let p = buf[row + (ox * ss + sx) as usize];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    acc[3] += p[3];
                }
            }
            let a = acc[3] * inv;
            let px = if a <= 1e-4 {
                [0u8, 0, 0, 0]
            } else {
                // Buffer is premultiplied: divide by alpha to get straight colour.
                let r = (acc[0] * inv / a).clamp(0.0, 1.0);
                let g = (acc[1] * inv / a).clamp(0.0, 1.0);
                let b = (acc[2] * inv / a).clamp(0.0, 1.0);
                [
                    (r * 255.0).round() as u8,
                    (g * 255.0).round() as u8,
                    (b * 255.0).round() as u8,
                    (a.clamp(0.0, 1.0) * 255.0).round() as u8,
                ]
            };
            img.put_pixel(ox, oy, Rgba(px));
        }
    }
    img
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
}
