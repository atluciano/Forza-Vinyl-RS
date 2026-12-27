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

use image::imageops::{self, FilterType};
use image::{Rgba, RgbaImage};

use crate::model::{BackgroundMode, CANVAS_WORLD, HALF_CANVAS};

/// Alpha cutoff used in transparent mode. Pixels with alpha >= cutoff are
/// paintable; pixels below stay transparent and shapes try to avoid them.
pub const ALPHA_CUTOFF: u8 = 128;

/// Resizes `src` to fit inside an `out_size x out_size` square (keeping the
/// aspect ratio) and centres it on a transparent canvas.
pub fn fit_rgba_to_square(src: &RgbaImage, out_size: u32, filter: FilterType) -> RgbaImage {
    let out_size = out_size.max(1);
    let (sw, sh) = (src.width(), src.height());
    if sw == 0 || sh == 0 {
        return RgbaImage::from_pixel(out_size, out_size, Rgba([0, 0, 0, 0]));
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
    /// Target RGB (straight, 0..255 as f32) for paintable pixels.
    pub target_rgb: Vec<[f32; 3]>,
    /// Squared norm of `target_rgb` (precomputed for the optimizer).
    pub target_t2: Vec<f32>,
    /// Paintable pixels (true) vs. pixels that must stay transparent.
    pub opaque: Vec<bool>,
    /// Number of paintable pixels.
    pub opaque_count: u32,
    /// Original source dimensions (for display).
    pub source_size: (u32, u32),
}

impl TargetCanvas {
    /// Builds the working target from a source RGBA image.
    pub fn from_source(src: &RgbaImage, work_res: u32, background: BackgroundMode) -> Self {
        let width = work_res.max(16);
        let height = width;
        let fitted = fit_rgba_to_square(src, width, FilterType::CatmullRom);

        let n = (width * height) as usize;
        let mut target_rgb = vec![[0.0f32; 3]; n];
        let mut target_t2 = vec![0.0f32; n];
        let mut opaque = vec![false; n];
        let mut opaque_count = 0u32;

        for (i, px) in fitted.pixels().enumerate() {
            let [r, g, b, a] = px.0;
            match background {
                BackgroundMode::Solid(bg) => {
                    let af = a as f32 / 255.0;
                    let inv = 1.0 - af;
                    let rgb = [
                        r as f32 * af + bg[0] as f32 * inv,
                        g as f32 * af + bg[1] as f32 * inv,
                        b as f32 * af + bg[2] as f32 * inv,
                    ];
                    target_rgb[i] = rgb;
                    target_t2[i] = rgb[0] * rgb[0] + rgb[1] * rgb[1] + rgb[2] * rgb[2];
                    opaque[i] = true;
                    opaque_count += 1;
                }
                BackgroundMode::Transparent => {
                    if a >= ALPHA_CUTOFF {
                        let rgb = [r as f32, g as f32, b as f32];
                        target_rgb[i] = rgb;
                        target_t2[i] = rgb[0] * rgb[0] + rgb[1] * rgb[1] + rgb[2] * rgb[2];
                        opaque[i] = true;
                        opaque_count += 1;
                    }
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
            opaque_count,
            source_size: (src.width(), src.height()),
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
        let t = TargetCanvas::from_source(&image_with_alpha(), 64, BackgroundMode::Transparent);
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
    }

    #[test]
    fn solid_mode_paints_everything() {
        let bg = [10, 20, 30];
        let t = TargetCanvas::from_source(&image_with_alpha(), 32, BackgroundMode::Solid(bg));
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
}
