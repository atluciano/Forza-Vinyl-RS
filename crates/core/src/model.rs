//! Core data model shared by the generator, exporters and GUI.
//!
//! Coordinate system (matches ForzaLiveryStudio's `.3so` scene and the Forza
//! native vinyl records):
//! * world units, y axis pointing **up**, origin at the centre;
//! * the vinyl group canvas spans `[-128, 128]` on both axes (`CANVAS_WORLD`);
//! * native Forza shapes (ids 101-104) live in a `128 x 128` local box centred
//!   at the origin (`NATIVE_SIZE`);
//! * rotation is in degrees, counter-clockwise;
//! * transform order is `T * R * Shear * S` (same as ForzaLiveryStudio).

use serde::{Deserialize, Serialize};

/// Size of the square vinyl-group canvas in world units.
pub const CANVAS_WORLD: f32 = 256.0;
/// Half extent of the canvas (`CANVAS_WORLD / 2`).
pub const HALF_CANVAS: f32 = CANVAS_WORLD * 0.5;
/// Width/height of the canonical native Forza shape geometry.
pub const NATIVE_SIZE: f32 = 128.0;

/// The four native Forza shapes used by the generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapeKind {
    Square,
    Circle,
    Triangle,
    RightTriangle,
}

impl ShapeKind {
    pub const ALL: [ShapeKind; 4] = [
        ShapeKind::Square,
        ShapeKind::Circle,
        ShapeKind::Triangle,
        ShapeKind::RightTriangle,
    ];

    /// Native Forza shape id (as used in `C_group` / FLS `visual.shape_id`).
    pub fn shape_id(self) -> u16 {
        match self {
            ShapeKind::Square => 101,
            ShapeKind::Circle => 102,
            ShapeKind::Triangle => 103,
            ShapeKind::RightTriangle => 104,
        }
    }

    pub fn from_shape_id(id: u16) -> Option<Self> {
        match id {
            101 => Some(ShapeKind::Square),
            102 => Some(ShapeKind::Circle),
            103 => Some(ShapeKind::Triangle),
            104 => Some(ShapeKind::RightTriangle),
            _ => None,
        }
    }

    /// Name used in `.3so` layer names and `shapes.json`.
    pub fn name(self) -> &'static str {
        match self {
            ShapeKind::Square => "Square",
            ShapeKind::Circle => "Circle",
            ShapeKind::Triangle => "Triangle",
            ShapeKind::RightTriangle => "Right triangle",
        }
    }

    /// Portuguese label for the GUI.
    pub fn label_pt(self) -> &'static str {
        match self {
            ShapeKind::Square => "Square (quadrado/retângulo)",
            ShapeKind::Circle => "Circle (círculo/elipse)",
            ShapeKind::Triangle => "Triangle (triângulo)",
            ShapeKind::RightTriangle => "Right triangle (triângulo retângulo)",
        }
    }

    /// Stable compact code (0..3) for hashing and deduplication.
    pub fn code(self) -> u32 {
        match self {
            ShapeKind::Square => 0,
            ShapeKind::Circle => 1,
            ShapeKind::Triangle => 2,
            ShapeKind::RightTriangle => 3,
        }
    }
}

/// One opaque vinyl layer. Layers are stored back-to-front (first = bottom).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeLayer {
    pub kind: ShapeKind,
    /// Centre in world units.
    pub x: f32,
    pub y: f32,
    /// Scale relative to the native 128x128 geometry (must be > 0).
    pub scale_x: f32,
    pub scale_y: f32,
    /// Counter-clockwise rotation in degrees.
    pub rotation: f32,
    /// Horizontal shear (`|skew| <= 1.0` in vectorized mode; `0.0` in iterative mode).
    pub skew: f32,
    /// sRGB colour, 0-255 (alpha is always 255 in the vinyl group).
    pub color: [u8; 3],
}

impl ShapeLayer {
    /// Lower-case `#rrggbb` colour string.
    pub fn color_hex(&self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.color[0], self.color[1], self.color[2])
    }
}

/// What sits behind the artwork in the generated vinyl group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackgroundMode {
    /// Transparent: shapes only cover the opaque parts of the source image.
    Transparent,
    /// Solid colour: the source image is composited over this colour and the
    /// whole square canvas is painted.
    Solid([u8; 3]),
}

impl BackgroundMode {
    pub fn is_transparent(self) -> bool {
        matches!(self, BackgroundMode::Transparent)
    }

    pub fn solid_color(self) -> Option<[u8; 3]> {
        match self {
            BackgroundMode::Transparent => None,
            BackgroundMode::Solid(rgb) => Some(rgb),
        }
    }
}

/// A generated vinyl group: the project name plus its layers (back-to-front).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VinylGroup {
    pub name: String,
    pub layers: Vec<ShapeLayer>,
}

impl VinylGroup {
    pub fn new(name: impl Into<String>, layers: Vec<ShapeLayer>) -> Self {
        Self {
            name: name.into(),
            layers,
        }
    }
}

/// Normalises an angle in degrees into `[0, 360)`.
pub fn normalize_rotation(degrees: f32) -> f32 {
    let mut r = degrees % 360.0;
    if r < 0.0 {
        r += 360.0;
    }
    if r >= 360.0 || !r.is_finite() {
        r = 0.0;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_ids_are_stable() {
        assert_eq!(ShapeKind::Square.shape_id(), 101);
        assert_eq!(ShapeKind::Circle.shape_id(), 102);
        assert_eq!(ShapeKind::Triangle.shape_id(), 103);
        assert_eq!(ShapeKind::RightTriangle.shape_id(), 104);
        for kind in ShapeKind::ALL {
            assert_eq!(ShapeKind::from_shape_id(kind.shape_id()), Some(kind));
        }
        assert_eq!(ShapeKind::from_shape_id(999), None);
    }

    #[test]
    fn rotation_normalisation() {
        assert_eq!(normalize_rotation(0.0), 0.0);
        assert_eq!(normalize_rotation(-90.0), 270.0);
        assert_eq!(normalize_rotation(450.0), 90.0);
        assert_eq!(normalize_rotation(360.0), 0.0);
    }
}
