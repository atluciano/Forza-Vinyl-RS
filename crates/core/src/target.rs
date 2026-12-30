//! Image loading helpers and the working-resolution target canvas used by the
//! optimizer.
//!
//! The source image is fitted into a square canvas preserving its aspect ratio
//! (transparent margins). Pixel `(x, y)` of the working grid maps to world
//! coordinates with y pointing up:
//!
//! ```text
//! wx = -HALF_CANVAS + (x + 0.5) * px_size
//! wy =  HALF_CANVAS - (y + 0.5) * px_size
//! ```
//!
//! Besides the target colour, each working pixel stores a **weight** used by
//! the optimizer:
//! * paintable pixels (alpha >= cutoff, or every pixel in solid mode) get an
//!   importance `1 + edge_emphasis * edge` (Sobel edges of the target, slightly
//!   dilated) so shapes are spent on contours and line art instead of
//!   "mosaicking" flat areas;
//! * transparent pixels get a per-pixel spill cost
//!   `DEFAULT_SPILL_COST * (1 - alpha)^3`, so shapes can still refine the
//!   silhouette where the anti-aliased alpha is high without spilling into
//!   truly transparent regions.

use image::imageops::{self, FilterType};
use image::{Rgba, RgbaImage};

use crate::model::{BackgroundMode, CANVAS_WORLD, HALF_CANVAS};

/// Alpha cutoff used in transparent mode. Pixels with alpha >= cutoff are
/// paintable; pixels below stay transparent and shapes try to avoid them.
pub const ALPHA_CUTOFF: u8 = 128;

/// Default contour emphasis: weight of an edge pixel = 1 + 2.5 = 3.5x.
pub const DEFAULT_EDGE_EMPHASIS: f32 = 2.5;

/// Energy charged for painting a fully transparent pixel (transparent mode).
pub const DEFAULT_SPILL_COST: f32 = 3.0 * 255.0 * 255.0 * 3.0;

/// Resizes `src` to fit inside an `out_size x out_size` square (keeping the
/// aspect ratio) and centres it on a transparent canvas.
pub fn fit_rgba_to_square(src: &RgbaImage, out_size: u32, filter: FilterType) -> RgbaImage {
    let out_size = out_size.max(1);
    let (sw, sh) = (src.width(), src.height());
    if sw == 0 || sh == 0 {
        return RgbaImage::from_pixel(out_size, out_size, Rgba([0, 0, 0, 0]));
    }
    if sw == out_size && sh == out_size {
        return src.clone();
    }
    let scale = (out_size as f32 / sw as f32).min(out_size as f32 / sh as f32);
    let tw = ((sw as f32 * scale).round() as u32).clamp(1, out_size);
    let th = ((sh as f32 * scale).round() as u32).clamp(1, out_size);
    let resized = imageops::resize(src, tw, th, filter);
    let mut out = RgbaImage::from_pixel(out_size, out_size, Rgba([0, 0, 0, 0]));
    let ox = (out_size - tw) / 2;
    let oy = (out_size - th) / 2;
    imageops::replace(&mut out, &resized, ox as i64, oy as i64);
    out
}

/// Composites a straight-alpha RGBA image over a solid colour.
pub fn composite_on_solid(src: &RgbaImage, bg: [u8; 3]) -> RgbaImage {
    let mut out = RgbaImage::new(src.width(), src.height());
    for (dst, px) in out.pixels_mut().zip(src.pixels()) {
        let a = px[3] as u32;
        let inv = 255 - a;
        let r = (px[0] as u32 * a + bg[0] as u32 * inv + 127) / 255;
        let g = (px[1] as u32 * a + bg[1] as u32 * inv + 127) / 255;
        let b = (px[2] as u32 * a + bg[2] as u32 * inv + 127) / 255;
        *dst = Rgba([r as u8, g as u8, b as u8, 255]);
    }
    out
}

/// High quality "original" preview as it will sit inside the vinyl canvas.
pub fn source_preview(src: &RgbaImage, out_size: u32, background: BackgroundMode) -> RgbaImage {
    let fitted = fit_rgba_to_square(src, out_size, FilterType::Lanczos3);
    match background {
        BackgroundMode::Transparent => fitted,
        BackgroundMode::Solid(bg) => composite_on_solid(&fitted, bg),
    }
}

/// The target image at working resolution, in the optimizer's model.
#[derive(Clone)]
pub struct TargetCanvas {
    pub width: u32,
    pub height: u32,
    /// World units covered by one working pixel.
    pub px_size: f32,
    pub background: BackgroundMode,
    /// Target RGB (0..255 as f32) for paintable pixels.
    pub target_rgb: Vec<[f32; 3]>,
    /// Squared norm of `target_rgb` (unweighted, used for plain RMSE on state init).
    pub target_t2: Vec<f32>,
    /// Paintable pixels (true) vs. pixels that must stay transparent.
    pub opaque: Vec<bool>,
    /// Per-pixel optimizer weight: importance (paintable) or spill cost (transparent).
    pub weight: Vec<f32>,
    /// Number of paintable pixels.
    pub opaque_count: u32,
    /// Original source dimensions (for display).
    pub source_size: (u32, u32),
    /// Edge emphasis used to build `weight` (kept for diagnostics/tests).
    pub edge_emphasis: f32,
    /// Precomputed SoA arrays for branchless & SIMD scoring (0.0 on transparent pixels).
    pub(crate) soa_w: Vec<f32>,
    pub(crate) soa_wr: Vec<f32>,
    pub(crate) soa_wg: Vec<f32>,
    pub(crate) soa_wb: Vec<f32>,
    pub(crate) soa_wt2: Vec<f64>,
    pub(crate) soa_cov: Vec<u8>,
}

impl TargetCanvas {
    /// Builds the working target from a source RGBA image.
    ///
    /// `edge_emphasis` (0 disables) controls how much target contours/line art
    /// outweigh flat areas in the weighted error.
    pub fn from_source(src: &RgbaImage, work_res: u32, background: BackgroundMode, edge_emphasis: f32) -> Self {
        let width = work_res.max(16);
        let height = width;
        let fitted_owned;
        let fitted: &RgbaImage = if src.width() == width && src.height() == height {
            src
        } else {
            fitted_owned = fit_rgba_to_square(src, width, FilterType::CatmullRom);
            &fitted_owned
        };

        let n = (width * height) as usize;
        let is_trans = background.is_transparent();
        let mut target_rgb = Vec::with_capacity(n);
        let mut target_t2 = Vec::with_capacity(n);
        let mut lum = Vec::with_capacity(n);
        let mut opaque;
        let mut alpha_f;
        let opaque_count;

        let raw = fitted.as_raw();
        match background {
            BackgroundMode::Solid(bg) => {
                let bg0 = bg[0] as f32;
                let bg1 = bg[1] as f32;
                let bg2 = bg[2] as f32;
                const INV_255: f32 = 1.0 / 255.0;
                for px in raw.chunks_exact(4) {
                    let af = px[3] as f32 * INV_255;
                    let inv = 1.0 - af;
                    let r = px[0] as f32 * af + bg0 * inv;
                    let g = px[1] as f32 * af + bg1 * inv;
                    let b = px[2] as f32 * af + bg2 * inv;
                    target_rgb.push([r, g, b]);
                    target_t2.push(r * r + g * g + b * b);
                    lum.push(0.299 * r + 0.587 * g + 0.114 * b);
                }
                opaque = vec![true; n];
                alpha_f = Vec::new();
                opaque_count = n as u32;
            }
            BackgroundMode::Transparent => {
                opaque = Vec::with_capacity(n);
                alpha_f = Vec::with_capacity(n);
                let mut count = 0u32;
                for px in raw.chunks_exact(4) {
                    let a = px[3];
                    alpha_f.push(a as f32 / 255.0);
                    if a >= ALPHA_CUTOFF {
                        let r = px[0] as f32;
                        let g = px[1] as f32;
                        let b = px[2] as f32;
                        target_rgb.push([r, g, b]);
                        target_t2.push(r * r + g * g + b * b);
                        lum.push(0.299 * r + 0.587 * g + 0.114 * b);
                        opaque.push(true);
                        count += 1;
                    } else {
                        target_rgb.push([0.0, 0.0, 0.0]);
                        target_t2.push(0.0);
                        lum.push(0.0);
                        opaque.push(false);
                    }
                }
                opaque_count = count;
            }
        }

        // Sobel edge strength on the luminance of paintable pixels.
        let w = width as usize;
        let h = height as usize;
        let mut edge = vec![0.0f32; n];
        if w >= 3 && h >= 3 {
            if !is_trans {
                for y in 1..h - 1 {
                    let r_prev = (y - 1) * w;
                    let r_cur = y * w;
                    let r_next = (y + 1) * w;
                    for x in 1..w - 1 {
                        let tl = lum[r_prev + x - 1];
                        let t = lum[r_prev + x];
                        let tr = lum[r_prev + x + 1];
                        let l = lum[r_cur + x - 1];
                        let r = lum[r_cur + x + 1];
                        let bl = lum[r_next + x - 1];
                        let b = lum[r_next + x];
                        let br = lum[r_next + x + 1];
                        let gx = -tl + tr - 2.0 * l + 2.0 * r - bl + br;
                        let gy = -tl - 2.0 * t - tr + bl + 2.0 * b + br;
                        let mag = (gx * gx + gy * gy).sqrt() * 0.25;
                        edge[r_cur + x] = (mag / 90.0).clamp(0.0, 1.0);
                    }
                }
            } else {
                for y in 1..h - 1 {
                    let r_prev = (y - 1) * w;
                    let r_cur = y * w;
                    let r_next = (y + 1) * w;
                    for x in 1..w - 1 {
                        let i = r_cur + x;
                        if !opaque[i] {
                            continue;
                        }
                        let tl = lum[r_prev + x - 1];
                        let t = lum[r_prev + x];
                        let tr = lum[r_prev + x + 1];
                        let l = lum[r_cur + x - 1];
                        let r = lum[r_cur + x + 1];
                        let bl = lum[r_next + x - 1];
                        let b = lum[r_next + x];
                        let br = lum[r_next + x + 1];
                        let gx = -tl + tr - 2.0 * l + 2.0 * r - bl + br;
                        let gy = -tl - 2.0 * t - tr + bl + 2.0 * b + br;
                        let mag = (gx * gx + gy * gy).sqrt() * 0.25;
                        edge[i] = (mag / 90.0).clamp(0.0, 1.0);
                    }
                }
            }
        }
        // Separable 3x3 max dilation (reusing `lum` as horizontal pass scratch):
        // equivalent to max_{dy,dx in -1..=1} edge[(y+dy)*w + (x+dx)] because
        // `edge` is 0.0 on the 1px outer border.
        let mut edge_d = vec![0.0f32; n];
        if w >= 3 && h >= 3 {
            let tmp = &mut lum;
            tmp[..w].fill(0.0);
            tmp[(h - 1) * w..h * w].fill(0.0);
            for y in 1..h - 1 {
                let row = y * w;
                tmp[row] = 0.0;
                tmp[row + w - 1] = 0.0;
                for x in 1..w - 1 {
                    let i = row + x;
                    let m = edge[i - 1].max(edge[i]).max(edge[i + 1]);
                    tmp[i] = m;
                }
            }
            if !is_trans {
                for y in 1..h - 1 {
                    let r_prev = (y - 1) * w;
                    let r_cur = y * w;
                    let r_next = (y + 1) * w;
                    for x in 1..w - 1 {
                        edge_d[r_cur + x] = tmp[r_prev + x].max(tmp[r_cur + x]).max(tmp[r_next + x]);
                    }
                }
            } else {
                for y in 1..h - 1 {
                    let r_prev = (y - 1) * w;
                    let r_cur = y * w;
                    let r_next = (y + 1) * w;
                    for x in 1..w - 1 {
                        let i = r_cur + x;
                        if opaque[i] {
                            edge_d[i] = tmp[r_prev + x].max(tmp[i]).max(tmp[r_next + x]);
                        }
                    }
                }
            }
        }

        let gain = edge_emphasis.max(0.0);
        let mut weight = Vec::with_capacity(n);
        let mut soa_w = Vec::with_capacity(n);
        let mut soa_wr = Vec::with_capacity(n);
        let mut soa_wg = Vec::with_capacity(n);
        let mut soa_wb = Vec::with_capacity(n);
        let mut soa_wt2 = Vec::with_capacity(n);
        let is_trans = background.is_transparent();
        let mut soa_cov = if is_trans { Vec::with_capacity(n) } else { Vec::new() };
        if !is_trans {
            for i in 0..n {
                let w = 1.0 + gain * edge_d[i];
                let rgb = target_rgb[i];
                weight.push(w);
                soa_w.push(w);
                soa_wr.push(w * rgb[0]);
                soa_wg.push(w * rgb[1]);
                soa_wb.push(w * rgb[2]);
                soa_wt2.push(w as f64 * target_t2[i] as f64);
            }
        } else {
            for i in 0..n {
                if opaque[i] {
                    let w = 1.0 + gain * edge_d[i];
                    let rgb = target_rgb[i];
                    weight.push(w);
                    soa_w.push(w);
                    soa_wr.push(w * rgb[0]);
                    soa_wg.push(w * rgb[1]);
                    soa_wb.push(w * rgb[2]);
                    soa_wt2.push(w as f64 * target_t2[i] as f64);
                    soa_cov.push(1);
                } else {
                    let a = alpha_f[i].clamp(0.0, 1.0);
                    let k = 1.0 - a;
                    weight.push(DEFAULT_SPILL_COST * k * k * k);
                    soa_w.push(0.0);
                    soa_wr.push(0.0);
                    soa_wg.push(0.0);
                    soa_wb.push(0.0);
                    soa_wt2.push(0.0);
                    soa_cov.push(0);
                }
            }
        }

        Self {
            width,
            height,
            px_size: CANVAS_WORLD / width as f32,
            background,
            target_rgb,
            target_t2,
            opaque,
            weight,
            opaque_count,
            source_size: (src.width(), src.height()),
            edge_emphasis: edge_emphasis.max(0.0),
            soa_w,
            soa_wr,
            soa_wg,
            soa_wb,
            soa_wt2,
            soa_cov,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        (self.width * self.height) as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn index(&self, x: u32, y: u32) -> usize {
        (y * self.width + x) as usize
    }

    /// World coordinates of the centre of working pixel `(x, y)`.
    #[inline]
    pub fn pixel_center_world(&self, x: u32, y: u32) -> (f32, f32) {
        let wx = -HALF_CANVAS + (x as f32 + 0.5) * self.px_size;
        let wy = HALF_CANVAS - (y as f32 + 0.5) * self.px_size;
        (wx, wy)
    }

    /// Pixel coordinate containing world point `(wx, wy)` (may be outside the grid).
    #[inline]
    pub fn world_to_pixel(&self, wx: f32, wy: f32) -> (i32, i32) {
        let x = ((wx + HALF_CANVAS) / self.px_size).floor() as i32;
        let y = ((HALF_CANVAS - wy) / self.px_size).floor() as i32;
        (x, y)
    }

    /// Renders the source-fitted target at working resolution (RGBA, straight alpha).
    pub fn render_rgba(&self) -> RgbaImage {
        let mut img = RgbaImage::new(self.width, self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.index(x, y);
                let px = if self.opaque[i] {
                    let c = self.target_rgb[i];
                    Rgba([
                        c[0].round().clamp(0.0, 255.0) as u8,
                        c[1].round().clamp(0.0, 255.0) as u8,
                        c[2].round().clamp(0.0, 255.0) as u8,
                        255,
                    ])
                } else {
                    Rgba([0, 0, 0, 0])
                };
                img.put_pixel(x, y, px);
            }
        }
        img
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_with_alpha() -> RgbaImage {
        // 4x2 image: left half opaque red, right half transparent.
        let mut img = RgbaImage::new(4, 2);
        for y in 0..2 {
            for x in 0..4 {
                img.put_pixel(x, y, if x < 2 { Rgba([255, 0, 0, 255]) } else { Rgba([0, 0, 0, 0]) });
            }
        }
        img
    }

    #[test]
    fn transparent_mode_marks_opaque_pixels() {
        let t = TargetCanvas::from_source(&image_with_alpha(), 64, BackgroundMode::Transparent, 2.5);
        assert_eq!(t.width, 64);
        assert!(t.opaque_count > 0);
        assert!(t.opaque_count < 64 * 64);
        // Pixel (24, 32) is in the red half (left of centre), near the vertical middle.
        let (cx, cy) = t.pixel_center_world(24, 32);
        assert!(cx < 0.0, "cx={cx}");
        assert!((cy + 2.0).abs() < 1e-3, "cy={cy}");
        let idx = t.index(24, 32);
        assert!(t.opaque[idx]);
        assert!(t.target_rgb[idx][0] > 240.0, "red channel {}", t.target_rgb[idx][0]);
        assert!(t.target_rgb[idx][1] < 5.0);
        let idx2 = t.index(40, 32);
        assert!(!t.opaque[idx2]);
        // Fully transparent pixels are very expensive to paint.
        assert!((t.weight[idx2] - DEFAULT_SPILL_COST).abs() < 1.0);
        // Paintable pixels have importance >= 1.
        assert!(t.weight[idx] >= 1.0);
    }

    #[test]
    fn solid_mode_paints_everything() {
        let bg = [10, 20, 30];
        let t = TargetCanvas::from_source(&image_with_alpha(), 32, BackgroundMode::Solid(bg), 2.5);
        assert_eq!(t.opaque_count, 32 * 32);
        let idx = t.index(31, 0); // transparent margin -> background colour
        assert!((t.target_rgb[idx][0] - 10.0).abs() < 1e-3);
        assert!((t.target_rgb[idx][1] - 20.0).abs() < 1e-3);
        assert!((t.target_rgb[idx][2] - 30.0).abs() < 1e-3);
    }

    #[test]
    fn aspect_ratio_is_preserved_with_transparent_margins() {
        let img = RgbaImage::from_pixel(200, 100, Rgba([1, 2, 3, 255]));
        let fitted = fit_rgba_to_square(&img, 64, FilterType::Triangle);
        assert_eq!(fitted.dimensions(), (64, 64));
        // Top row must be transparent margin, middle must be opaque.
        assert_eq!(fitted.get_pixel(32, 2)[3], 0);
        assert_eq!(fitted.get_pixel(32, 32)[3], 255);
    }

    #[test]
    fn edges_receive_more_weight_than_flat_areas() {
        // Dark square on light background: interior vs border pixels.
        let mut img = RgbaImage::from_pixel(64, 64, Rgba([240, 240, 240, 255]));
        for y in 16..48 {
            for x in 16..48 {
                img.put_pixel(x, y, Rgba([20, 20, 20, 255]));
            }
        }
        let t = TargetCanvas::from_source(&img, 96, BackgroundMode::Solid([0, 0, 0]), 3.0);
        // Flat background pixel far from the square.
        let flat = t.index(8, 8);
        assert!((t.weight[flat] - 1.0).abs() < 1e-4, "flat weight {}", t.weight[flat]);
        // Pixel on the square border (left edge, image x=16 -> working x=24) should be boosted.
        let border = t.index(24, 48);
        assert!(t.weight[border] > 2.0, "border weight {}", t.weight[border]);
        // Zero edge emphasis disables the boost.
        let t0 = TargetCanvas::from_source(&img, 96, BackgroundMode::Solid([0, 0, 0]), 0.0);
        assert!((t0.weight[border] - 1.0).abs() < 1e-4);
    }
}
