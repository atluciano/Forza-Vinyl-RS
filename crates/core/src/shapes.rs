//! Native Forza shape geometry for ids 101-104.
//!
//! The canonical vertices come from ForzaLiveryStudio's
//! `assets/vector/shape_geometry.json.gz` (shapes `A_01`..`A_04`, in a native
//! 128x128 box centred at the origin, y up). The shapes are simple enough to
//! test analytically, so the rasterizer and the GPU kernel use exact formulas
//! instead of triangle meshes.

use crate::model::{ShapeKind, ShapeLayer, NATIVE_SIZE};

/// Half of the native 128 unit box.
pub const HALF_NATIVE: f32 = NATIVE_SIZE * 0.5;

/// Native triangle (shape 103): apex at the top, flat base.
const TRI_TOP: f32 = 55.430_39;
const TRI_BOTTOM: f32 = -55.430_412;
const TRI_HALF_WIDTH: f32 = 64.005_54;
/// `dx/dy` of the slanted sides (`half_width / (top - bottom) ~= 1/sqrt(3)`).
const TRI_SIDE_SLOPE: f32 = TRI_HALF_WIDTH / (TRI_TOP - TRI_BOTTOM);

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
        ShapeKind::RightTriangle => lx >= -HALF_NATIVE && ly <= HALF_NATIVE && lx + ly <= 0.0,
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
    if layer.kind == ShapeKind::Circle && layer.skew == 0.0 {
        // Tight AABB of a rotated ellipse.
        let (sin, cos) = layer.rotation.to_radians().sin_cos();
        let rx = (layer.scale_x * HALF_NATIVE).abs();
        let ry = (layer.scale_y * HALF_NATIVE).abs();
        let hx = ((rx * cos) * (rx * cos) + (ry * sin) * (ry * sin)).sqrt();
        let hy = ((rx * sin) * (rx * sin) + (ry * cos) * (ry * cos)).sqrt();
        return (layer.x - hx, layer.y - hy, layer.x + hx, layer.y + hy);
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let corners = [(-64.0, -64.0), (64.0, -64.0), (64.0, 64.0), (-64.0, 64.0)];
    for (lx, ly) in corners {
        let (wx, wy) = local_to_world(layer, lx, ly);
        min_x = min_x.min(wx);
        min_y = min_y.min(wy);
        max_x = max_x.max(wx);
        max_y = max_y.max(wy);
    }
    (min_x, min_y, max_x, max_y)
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
        assert!(!contains_local(ShapeKind::RightTriangle, 10.0, 10.0));
        assert!(!contains_local(ShapeKind::RightTriangle, 0.0, 1.0));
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
}
