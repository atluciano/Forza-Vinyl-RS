//! Native Forza shape geometry for ids 101-104.
//!
//! The canonical vertices come from ForzaLiveryStudio's
//! `assets/vector/shape_geometry.json.gz` (shapes `A_01`..`A_04`, in a native
//! 128x128 box centred at the origin, y up). The shapes are simple enough to
//! test analytically, so the rasterizer and scorer use exact formulas
//! instead of triangle meshes.

use crate::model::{ShapeKind, ShapeLayer, HALF_CANVAS, NATIVE_SIZE};

/// Half of the native 128 unit box.
pub const HALF_NATIVE: f32 = NATIVE_SIZE * 0.5;
const HALF_NATIVE_SQ: f32 = HALF_NATIVE * HALF_NATIVE;

/// Native triangle (shape 103): apex at the top, flat base.
const TRI_TOP: f32 = 55.430_39;
const TRI_BOTTOM: f32 = -55.430_412;
const TRI_HALF_WIDTH: f32 = 64.005_54;
/// `dx/dy` of the slanted sides (`half_width / (top - bottom) ~= 1/sqrt(3)`).
const TRI_SIDE_SLOPE: f32 = TRI_HALF_WIDTH / (TRI_TOP - TRI_BOTTOM);
const TRI_RHS: f32 = TRI_TOP * TRI_SIDE_SLOPE;

/// Canonical polygon vertices (native units) for non-curved shapes.
pub fn canonical_polygon(kind: ShapeKind) -> Option<&'static [(f32, f32)]> {
    match kind {
        ShapeKind::Square => Some(&[(-64.0, -64.0), (64.0, -64.0), (64.0, 64.0), (-64.0, 64.0)]),
        ShapeKind::Triangle => Some(&[
            (0.0, TRI_TOP),
            (TRI_HALF_WIDTH, TRI_BOTTOM),
            (-TRI_HALF_WIDTH, TRI_BOTTOM),
        ]),
        ShapeKind::RightTriangle => Some(&[(-64.0, -64.0), (-64.0, 64.0), (64.0, -64.0)]),
        ShapeKind::Circle => None,
    }
}

/// Tests a point in canonical (unscaled, unrotated) native coordinates.
#[inline]
pub fn contains_local(kind: ShapeKind, lx: f32, ly: f32) -> bool {
    match kind {
        ShapeKind::Square => lx >= -HALF_NATIVE && lx <= HALF_NATIVE && ly >= -HALF_NATIVE && ly <= HALF_NATIVE,
        ShapeKind::Circle => {
            lx * lx + ly * ly <= HALF_NATIVE * HALF_NATIVE
        }
        ShapeKind::Triangle => {
            ly >= TRI_BOTTOM
                && ly <= TRI_TOP
                && lx.abs() <= (TRI_TOP - ly) * TRI_SIDE_SLOPE
        }
        ShapeKind::RightTriangle => lx >= -HALF_NATIVE && ly >= -HALF_NATIVE && lx + ly <= 0.0,
    }
}

/// Inverse of the layer transform: world point -> canonical local coordinates.
///
/// Transform is `p = T * R * Shear * S * local`, so
/// `local = S^-1 * Shear^-1 * R^-1 * (p - T)`.
#[inline]
pub fn world_to_local(layer: &ShapeLayer, wx: f32, wy: f32) -> (f32, f32) {
    let (sin, cos) = layer.rotation.to_radians().sin_cos();
    let dx = wx - layer.x;
    let dy = wy - layer.y;
    // R^-1 * (p - T)
    let u = cos * dx + sin * dy;
    let v = -sin * dx + cos * dy;
    // Shear^-1 and S^-1 (Shear = [[1, skew], [0, 1]]).
    let ly = v / layer.scale_y;
    let lx = (u - layer.skew * v) / layer.scale_x;
    (lx, ly)
}

/// Forward transform: canonical local -> world.
#[inline]
pub fn local_to_world(layer: &ShapeLayer, lx: f32, ly: f32) -> (f32, f32) {
    // S
    let sx = layer.scale_x * lx;
    let sy = layer.scale_y * ly;
    // Shear
    let shx = sx + layer.skew * sy;
    let shy = sy;
    // R
    let (sin, cos) = layer.rotation.to_radians().sin_cos();
    let rx = cos * shx - sin * shy;
    let ry = sin * shx + cos * shy;
    (layer.x + rx, layer.y + ry)
}

/// Whether a world point is covered by the layer.
#[inline]
pub fn contains_world(layer: &ShapeLayer, wx: f32, wy: f32) -> bool {
    let (lx, ly) = world_to_local(layer, wx, wy);
    contains_local(layer.kind, lx, ly)
}

/// Conservative world-space axis aligned bounding box `(min_x, min_y, max_x, max_y)`.
pub fn world_aabb(layer: &ShapeLayer) -> (f32, f32, f32, f32) {
    let (sin, cos) = layer.rotation.to_radians().sin_cos();
    if layer.kind == ShapeKind::Circle && layer.skew == 0.0 {
        // Tight AABB of a rotated ellipse.
        let rx = (layer.scale_x * HALF_NATIVE).abs();
        let ry = (layer.scale_y * HALF_NATIVE).abs();
        let hx = ((rx * cos) * (rx * cos) + (ry * sin) * (ry * sin)).sqrt();
        let hy = ((rx * sin) * (rx * sin) + (ry * cos) * (ry * cos)).sqrt();
        return (layer.x - hx, layer.y - hy, layer.x + hx, layer.y + hy);
    }

    let ax = layer.scale_x * HALF_NATIVE;
    let ay = layer.scale_y * HALF_NATIVE;
    let hx = (cos * ax).abs() + ((cos * layer.skew - sin) * ay).abs();
    let hy = (sin * ax).abs() + ((sin * layer.skew + cos) * ay).abs();
    (layer.x - hx, layer.y - hy, layer.x + hx, layer.y + hy)
}

#[inline(always)]
fn safe_inv(v: f32) -> f32 {
    if v.abs() > 1e-12 {
        1.0 / v
    } else {
        0.0
    }
}

#[inline(always)]
fn clip_le_inv(t_min: &mut f32, t_max: &mut f32, a: f32, inv_b: f32, rhs: f32) -> bool {
    if inv_b > 0.0 {
        *t_max = (*t_max).min((rhs - a) * inv_b);
    } else if inv_b < 0.0 {
        *t_min = (*t_min).max((rhs - a) * inv_b);
    } else if a > rhs + 1e-3 {
        return false;
    }
    *t_min <= *t_max + 1e-3
}

#[inline(always)]
fn clip_ge_inv(t_min: &mut f32, t_max: &mut f32, a: f32, inv_b: f32, lhs: f32) -> bool {
    if inv_b > 0.0 {
        *t_min = (*t_min).max((lhs - a) * inv_b);
    } else if inv_b < 0.0 {
        *t_max = (*t_max).min((lhs - a) * inv_b);
    } else if a < lhs - 1e-3 {
        return false;
    }
    *t_min <= *t_max + 1e-3
}

#[inline(always)]
fn contains_square(lx: f32, ly: f32) -> bool {
    lx >= -HALF_NATIVE && lx <= HALF_NATIVE && ly >= -HALF_NATIVE && ly <= HALF_NATIVE
}

#[inline(always)]
fn contains_circle(lx: f32, ly: f32) -> bool {
    lx * lx + ly * ly <= HALF_NATIVE_SQ
}

#[inline(always)]
fn contains_triangle(lx: f32, ly: f32) -> bool {
    ly >= TRI_BOTTOM && ly <= TRI_TOP && lx.abs() <= (TRI_TOP - ly) * TRI_SIDE_SLOPE
}

#[inline(always)]
fn contains_right_triangle(lx: f32, ly: f32) -> bool {
    lx >= -HALF_NATIVE && ly >= -HALF_NATIVE && lx + ly <= 0.0
}

#[inline(always)]
fn refine_span(
    t_min: f32,
    t_max: f32,
    n: usize,
    x0: usize,
    lx0: f32,
    ly0: f32,
    dlx: f32,
    dly: f32,
    contains: impl Fn(f32, f32) -> bool,
) -> Option<(usize, usize)> {
    if t_max < -1e-3 || t_min > (n - 1) as f32 + 1e-3 {
        return None;
    }

    let mut i0 = (t_min.ceil().max(0.0) as usize).min(n);
    let mut i1 = ((t_max.floor() as isize + 1).clamp(0, n as isize)) as usize;

    if i0 > i1 {
        let mid = (0.5 * (t_min + t_max)).round().clamp(0.0, (n - 1) as f32) as usize;
        if contains(lx0 + mid as f32 * dlx, ly0 + mid as f32 * dly) {
            return Some((x0 + mid, x0 + mid + 1));
        } else {
            return None;
        }
    }

    while i0 > 0 && contains(lx0 + (i0 - 1) as f32 * dlx, ly0 + (i0 - 1) as f32 * dly) {
        i0 -= 1;
    }
    while i0 < i1 && !contains(lx0 + i0 as f32 * dlx, ly0 + i0 as f32 * dly) {
        i0 += 1;
    }
    if i0 >= i1 {
        if i1 < n && contains(lx0 + i1 as f32 * dlx, ly0 + i1 as f32 * dly) {
            i0 = i1;
            i1 += 1;
            while i1 < n && contains(lx0 + i1 as f32 * dlx, ly0 + i1 as f32 * dly) {
                i1 += 1;
            }
            return Some((x0 + i0, x0 + i1));
        }
        return None;
    }
    while i1 < n && contains(lx0 + i1 as f32 * dlx, ly0 + i1 as f32 * dly) {
        i1 += 1;
    }
    while i1 > i0 && !contains(lx0 + (i1 - 1) as f32 * dlx, ly0 + (i1 - 1) as f32 * dly) {
        i1 -= 1;
    }

    if i0 < i1 {
        Some((x0 + i0, x0 + i1))
    } else {
        None
    }
}

/// Precomputed analytical scanline clipper for any of the 4 convex primitives.
///
/// Computes the exact horizontal pixel span `[ix0, ix1)` covered on each row
/// `py in y0..y1` in O(1) time without per-pixel `contains_local` checks.
#[derive(Debug, Clone, Copy)]
pub struct ShapeScanline {
    pub kind: ShapeKind,
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
    lx_base: f32,
    ly_base: f32,
    dlx_dx: f32,
    dly_dx: f32,
    dlx_dy: f32,
    dly_dy: f32,
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    circle_a: f32,
}

impl ShapeScanline {
    /// Builds a scanline stepper for a shape on a `grid_w x grid_h` pixel grid
    /// with world pixel size `px`. Returns `None` if the shape is degenerate or
    /// falls completely outside the grid.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: ShapeKind,
        x: f32,
        y: f32,
        scale_x: f32,
        scale_y: f32,
        rotation: f32,
        skew: f32,
        grid_w: u32,
        grid_h: u32,
        px: f32,
    ) -> Option<Self> {
        if scale_x <= 0.0 || scale_y <= 0.0 || !scale_x.is_finite() || !scale_y.is_finite() {
            return None;
        }
        let (sin, cos) = rotation.to_radians().sin_cos();

        let (min_x, min_y, max_x, max_y) = if kind == ShapeKind::Circle && skew == 0.0 {
            let rx = (scale_x * HALF_NATIVE).abs();
            let ry = (scale_y * HALF_NATIVE).abs();
            let hx = ((rx * cos) * (rx * cos) + (ry * sin) * (ry * sin)).sqrt();
            let hy = ((rx * sin) * (rx * sin) + (ry * cos) * (ry * cos)).sqrt();
            (x - hx, y - hy, x + hx, y + hy)
        } else {
            let ax = scale_x * HALF_NATIVE;
            let ay = scale_y * HALF_NATIVE;
            let hx = (cos * ax).abs() + ((cos * skew - sin) * ay).abs();
            let hy = (sin * ax).abs() + ((sin * skew + cos) * ay).abs();
            (x - hx, y - hy, x + hx, y + hy)
        };

        let w = grid_w as i32;
        let h = grid_h as i32;
        let x0 = (((min_x + HALF_CANVAS) / px).floor() as i32).max(0);
        let x1 = (((max_x + HALF_CANVAS) / px).ceil() as i32).min(w);
        let y0 = (((HALF_CANVAS - max_y) / px).floor() as i32).max(0);
        let y1 = (((HALF_CANVAS - min_y) / px).ceil() as i32).min(h);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }

        let inv_sx = 1.0 / scale_x;
        let inv_sy = 1.0 / scale_y;
        let wx0 = -HALF_CANVAS + (x0 as f32 + 0.5) * px;
        let wy0 = HALF_CANVAS - (y0 as f32 + 0.5) * px;
        let dx0 = wx0 - x;
        let dy0 = wy0 - y;
        let u0 = cos * dx0 + sin * dy0;
        let v0 = -sin * dx0 + cos * dy0;
        let lx_base = (u0 - skew * v0) * inv_sx;
        let ly_base = v0 * inv_sy;

        let du_dx = cos * px;
        let dv_dx = -sin * px;
        let dlx_dx = (du_dx - skew * dv_dx) * inv_sx;
        let dly_dx = dv_dx * inv_sy;

        let du_dy = -sin * px;
        let dv_dy = -cos * px;
        let dlx_dy = (du_dy - skew * dv_dy) * inv_sx;
        let dly_dy = dv_dy * inv_sy;

        let (inv_a, inv_b, inv_c, circle_a) = match kind {
            ShapeKind::Square => (safe_inv(dlx_dx), safe_inv(dly_dx), 0.0, 0.0),
            ShapeKind::Circle => {
                let a = dlx_dx * dlx_dx + dly_dx * dly_dx;
                (safe_inv(a), 0.0, 0.0, a)
            }
            ShapeKind::Triangle => (
                safe_inv(dly_dx),
                safe_inv(dlx_dx + TRI_SIDE_SLOPE * dly_dx),
                safe_inv(-dlx_dx + TRI_SIDE_SLOPE * dly_dx),
                0.0,
            ),
            ShapeKind::RightTriangle => (
                safe_inv(dlx_dx),
                safe_inv(dly_dx),
                safe_inv(dlx_dx + dly_dx),
                0.0,
            ),
        };

        Some(Self {
            kind,
            x0: x0 as usize,
            x1: x1 as usize,
            y0: y0 as usize,
            y1: y1 as usize,
            lx_base,
            ly_base,
            dlx_dx,
            dly_dx,
            dlx_dy,
            dly_dy,
            inv_a,
            inv_b,
            inv_c,
            circle_a,
        })
    }

    #[inline]
    pub fn from_layer(layer: &ShapeLayer, grid_w: u32, grid_h: u32, px: f32) -> Option<Self> {
        Self::new(
            layer.kind,
            layer.x,
            layer.y,
            layer.scale_x,
            layer.scale_y,
            layer.rotation,
            layer.skew,
            grid_w,
            grid_h,
            px,
        )
    }

    #[inline(always)]
    fn span_square(&self, lx0: f32, ly0: f32, n: usize, n_last: f32) -> Option<(usize, usize)> {
        let mut t_min = 0.0f32;
        let mut t_max = n_last;
        if self.inv_a > 0.0 {
            t_min = t_min.max((-HALF_NATIVE - lx0) * self.inv_a);
            t_max = t_max.min((HALF_NATIVE - lx0) * self.inv_a);
        } else if self.inv_a < 0.0 {
            t_min = t_min.max((HALF_NATIVE - lx0) * self.inv_a);
            t_max = t_max.min((-HALF_NATIVE - lx0) * self.inv_a);
        } else if lx0.abs() > HALF_NATIVE + 1e-3 {
            return None;
        }
        if t_min > t_max + 1e-3 {
            return None;
        }
        if self.inv_b > 0.0 {
            t_min = t_min.max((-HALF_NATIVE - ly0) * self.inv_b);
            t_max = t_max.min((HALF_NATIVE - ly0) * self.inv_b);
        } else if self.inv_b < 0.0 {
            t_min = t_min.max((HALF_NATIVE - ly0) * self.inv_b);
            t_max = t_max.min((-HALF_NATIVE - ly0) * self.inv_b);
        } else if ly0.abs() > HALF_NATIVE + 1e-3 {
            return None;
        }
        if t_min > t_max + 1e-3 {
            return None;
        }
        refine_span(t_min, t_max, n, self.x0, lx0, ly0, self.dlx_dx, self.dly_dx, contains_square)
    }

    #[inline(always)]
    fn span_triangle(&self, lx0: f32, ly0: f32, n: usize, n_last: f32) -> Option<(usize, usize)> {
        let mut t_min = 0.0f32;
        let mut t_max = n_last;
        if !clip_ge_inv(&mut t_min, &mut t_max, ly0, self.inv_a, TRI_BOTTOM) {
            return None;
        }
        if !clip_le_inv(&mut t_min, &mut t_max, ly0, self.inv_a, TRI_TOP) {
            return None;
        }
        if !clip_le_inv(&mut t_min, &mut t_max, lx0 + TRI_SIDE_SLOPE * ly0, self.inv_b, TRI_RHS) {
            return None;
        }
        if !clip_le_inv(&mut t_min, &mut t_max, -lx0 + TRI_SIDE_SLOPE * ly0, self.inv_c, TRI_RHS) {
            return None;
        }
        refine_span(t_min, t_max, n, self.x0, lx0, ly0, self.dlx_dx, self.dly_dx, contains_triangle)
    }

    #[inline(always)]
    fn span_right_triangle(&self, lx0: f32, ly0: f32, n: usize, n_last: f32) -> Option<(usize, usize)> {
        let mut t_min = 0.0f32;
        let mut t_max = n_last;
        if !clip_ge_inv(&mut t_min, &mut t_max, lx0, self.inv_a, -HALF_NATIVE) {
            return None;
        }
        if !clip_ge_inv(&mut t_min, &mut t_max, ly0, self.inv_b, -HALF_NATIVE) {
            return None;
        }
        if !clip_le_inv(&mut t_min, &mut t_max, lx0 + ly0, self.inv_c, 0.0) {
            return None;
        }
        refine_span(
            t_min,
            t_max,
            n,
            self.x0,
            lx0,
            ly0,
            self.dlx_dx,
            self.dly_dx,
            contains_right_triangle,
        )
    }

    /// Returns the exact covered column range `(ix0, ix1)` (global x indices,
    /// `self.x0 <= ix0 < ix1 <= self.x1`) on scanline `py`, or `None` if empty.
    #[inline(always)]
    pub fn row_span(&self, py: usize) -> Option<(usize, usize)> {
        let row_off = (py - self.y0) as f32;
        let lx0 = self.lx_base + row_off * self.dlx_dy;
        let ly0 = self.ly_base + row_off * self.dly_dy;
        let n = self.x1 - self.x0;
        let n_last = (n - 1) as f32;
        match self.kind {
            ShapeKind::Square => self.span_square(lx0, ly0, n, n_last),
            ShapeKind::Circle => {
                let b = lx0 * self.dlx_dx + ly0 * self.dly_dx;
                let c = lx0 * lx0 + ly0 * ly0 - HALF_NATIVE_SQ;
                let disc = b * b - self.circle_a * c;
                if disc < -1e-2 * (b * b + self.circle_a * HALF_NATIVE_SQ) {
                    return None;
                }
                let s = disc.max(0.0).sqrt();
                let t_min = 0.0f32.max((-b - s) * self.inv_a);
                let t_max = n_last.min((-b + s) * self.inv_a);
                if t_min > t_max + 1e-3 {
                    return None;
                }
                refine_span(
                    t_min,
                    t_max,
                    n,
                    self.x0,
                    lx0,
                    ly0,
                    self.dlx_dx,
                    self.dly_dx,
                    contains_circle,
                )
            }
            ShapeKind::Triangle => self.span_triangle(lx0, ly0, n, n_last),
            ShapeKind::RightTriangle => self.span_right_triangle(lx0, ly0, n, n_last),
        }
    }

    /// Same as [`row_span`] but clipped to `[clip_x0, clip_x1)`.
    #[inline(always)]
    pub fn row_span_clipped(&self, py: usize, clip_x0: usize, clip_x1: usize) -> Option<(usize, usize)> {
        let (ix0, ix1) = self.row_span(py)?;
        let s0 = ix0.max(clip_x0);
        let s1 = ix1.min(clip_x1);
        if s0 < s1 {
            Some((s0, s1))
        } else {
            None
        }
    }
}

/// World-space size helpers used when building layers from a desired size.
impl ShapeLayer {
    /// Creates a layer whose full width/height (before rotation) is `width` x `height`
    /// world units.
    pub fn with_size(kind: ShapeKind, x: f32, y: f32, width: f32, height: f32, rotation: f32, color: [u8; 3]) -> Self {
        Self {
            kind,
            x,
            y,
            scale_x: width / NATIVE_SIZE,
            scale_y: height / NATIVE_SIZE,
            rotation,
            skew: 0.0,
            color,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(kind: ShapeKind, x: f32, y: f32, sx: f32, sy: f32, rot: f32) -> ShapeLayer {
        ShapeLayer {
            kind,
            x,
            y,
            scale_x: sx,
            scale_y: sy,
            rotation: rot,
            skew: 0.0,
            color: [255, 255, 255],
        }
    }

    #[test]
    fn square_local_test() {
        assert!(contains_local(ShapeKind::Square, 0.0, 0.0));
        assert!(contains_local(ShapeKind::Square, 64.0, -64.0));
        assert!(!contains_local(ShapeKind::Square, 64.1, 0.0));
    }

    #[test]
    fn triangle_local_test() {
        assert!(contains_local(ShapeKind::Triangle, 0.0, 0.0));
        assert!(contains_local(ShapeKind::Triangle, 0.0, 55.0));
        assert!(!contains_local(ShapeKind::Triangle, 40.0, 50.0));
        assert!(contains_local(ShapeKind::Triangle, 0.0, -55.0));
        assert!(contains_local(ShapeKind::Triangle, 63.0, -55.0));
        assert!(!contains_local(ShapeKind::Triangle, 63.0, 0.0));
        assert!(!contains_local(ShapeKind::Triangle, 0.0, -56.0));
    }

    #[test]
    fn right_triangle_local_test() {
        assert!(contains_local(ShapeKind::RightTriangle, -63.0, 63.0));
        assert!(contains_local(ShapeKind::RightTriangle, 0.0, -10.0));
        assert!(contains_local(ShapeKind::RightTriangle, -64.0, -64.0));
        assert!(!contains_local(ShapeKind::RightTriangle, 10.0, 10.0));
        assert!(!contains_local(ShapeKind::RightTriangle, 0.0, 1.0));
        assert!(!contains_local(ShapeKind::RightTriangle, 0.0, -65.0));
        assert!(!contains_local(ShapeKind::RightTriangle, -65.0, 0.0));
    }

    #[test]
    fn circle_is_a_unit_ellipse_under_scale() {
        let l = layer(ShapeKind::Circle, 10.0, -5.0, 2.0, 1.0, 0.0);
        // radius x = 128, radius y = 64
        assert!(contains_world(&l, 10.0 + 127.0, -5.0));
        assert!(!contains_world(&l, 10.0 + 129.0, -5.0));
        assert!(contains_world(&l, 10.0, -5.0 + 63.0));
        assert!(!contains_world(&l, 10.0, -5.0 + 65.0));
    }

    #[test]
    fn rotation_is_counter_clockwise_in_y_up_space() {
        // A tall thin square rotated +90 degrees becomes wide along x.
        let l = layer(ShapeKind::Square, 0.0, 0.0, 0.5, 2.0, 90.0);
        let (min_x, min_y, max_x, max_y) = world_aabb(&l);
        assert!((min_x + 128.0).abs() < 1e-3, "min_x={min_x}");
        assert!((max_x - 128.0).abs() < 1e-3, "max_x={max_x}");
        assert!((min_y + 32.0).abs() < 1e-3, "min_y={min_y}");
        assert!((max_y - 32.0).abs() < 1e-3, "max_y={max_y}");
        // Local top point (0, 64) maps to the left in world space.
        let (wx, wy) = local_to_world(&l, 0.0, 64.0);
        assert!((wx + 128.0).abs() < 1e-3, "wx={wx}");
        assert!(wy.abs() < 1e-3, "wy={wy}");
    }

    #[test]
    fn inverse_round_trip() {
        let l = layer(ShapeKind::Triangle, 3.0, -7.0, 0.8, 1.3, 33.0);
        let (wx, wy) = local_to_world(&l, 12.0, -20.0);
        let (lx, ly) = world_to_local(&l, wx, wy);
        assert!((lx - 12.0).abs() < 1e-3);
        assert!((ly + 20.0).abs() < 1e-3);
    }

    #[test]
    fn scanline_matches_bruteforce_all_shapes() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let mut rng = ChaCha8Rng::seed_from_u64(0x5CA1_11E5);
        let grid = 96u32;
        let px = (2.0 * HALF_CANVAS) / grid as f32;
        for kind in ShapeKind::ALL {
            for case in 0..200 {
                let x = rng.gen_range(-140.0..140.0);
                let y = rng.gen_range(-140.0..140.0);
                let sx = if case % 10 == 0 {
                    rng.gen_range(0.01..0.1)
                } else {
                    rng.gen_range(0.05..2.2)
                };
                let sy = if case % 11 == 0 {
                    rng.gen_range(0.01..0.1)
                } else {
                    rng.gen_range(0.05..2.2)
                };
                let rot = match case % 8 {
                    0 => 0.0,
                    1 => 90.0,
                    2 => 180.0,
                    3 => 270.0,
                    4 => 45.0,
                    _ => rng.gen_range(0.0..360.0),
                };
                let skew = if case % 5 == 0 { rng.gen_range(-0.6..0.6) } else { 0.0 };
                let l = ShapeLayer {
                    kind,
                    x,
                    y,
                    scale_x: sx,
                    scale_y: sy,
                    rotation: rot,
                    skew,
                    color: [255, 255, 255],
                };
                let (min_x, min_y, max_x, max_y) = world_aabb(&l);
                let ax0 = (((min_x + HALF_CANVAS) / px).floor() as i32).max(0) as usize;
                let ax1 = (((max_x + HALF_CANVAS) / px).ceil() as i32).min(grid as i32).max(0) as usize;
                let ay0 = (((HALF_CANVAS - max_y) / px).floor() as i32).max(0) as usize;
                let ay1 = (((HALF_CANVAS - min_y) / px).ceil() as i32).min(grid as i32).max(0) as usize;
                let scan = ShapeScanline::from_layer(&l, grid, grid, px);
                for py in ay0..ay1 {
                    let span = scan.and_then(|s| {
                        if py >= s.y0 && py < s.y1 {
                            s.row_span(py)
                        } else {
                            None
                        }
                    });
                    let wy = HALF_CANVAS - (py as f32 + 0.5) * px;
                    for px_i in ax0..ax1 {
                        let wx = -HALF_CANVAS + (px_i as f32 + 0.5) * px;
                        let expected = contains_world(&l, wx, wy);
                        let got = span.map_or(false, |(a, b)| px_i >= a && px_i < b);
                        if expected != got {
                            // Verify it's at most a 1-ULP boundary tie where lx_base + row*dy differs from direct world_to_local
                            let (lx, ly) = world_to_local(&l, wx, wy);
                            let boundary_dist = match kind {
                                ShapeKind::Square => (lx.abs() - HALF_NATIVE).abs().min((ly.abs() - HALF_NATIVE).abs()),
                                ShapeKind::Circle => (lx * lx + ly * ly - HALF_NATIVE_SQ).abs() / (2.0 * HALF_NATIVE),
                                ShapeKind::Triangle => (ly - TRI_BOTTOM)
                                    .abs()
                                    .min((ly - TRI_TOP).abs())
                                    .min((lx.abs() - (TRI_TOP - ly) * TRI_SIDE_SLOPE).abs()),
                                ShapeKind::RightTriangle => (lx + HALF_NATIVE)
                                    .abs()
                                    .min((ly + HALF_NATIVE).abs())
                                    .min((lx + ly).abs()),
                            };
                            assert!(
                                boundary_dist < 1e-3,
                                "mismatch kind={kind:?} case={case} ({px_i},{py}) expected={expected} got={got} span={span:?} dist={boundary_dist} layer={l:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
