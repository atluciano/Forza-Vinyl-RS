//! Small export helpers shared by the GUI and the CLI: `shapes.json` and PNG
//! previews.

use std::fs;
use std::io;
use std::path::Path;

use image::{ImageFormat, RgbaImage};
use serde_json::{json, Value};

use crate::model::{BackgroundMode, VinylGroup, CANVAS_WORLD, NATIVE_SIZE};
use crate::raster::render_layers;

/// Metadata attached to `shapes.json`.
#[derive(Debug, Clone, Default)]
pub struct ShapesMeta {
    pub source_name: String,
    pub preset: String,
    pub mode: String,
    pub shape_count_requested: usize,
    pub elapsed_ms: u64,
    pub rmse: f32,
    pub backend: String,
}

/// JSON document describing the generated layers in a tool-friendly way.
pub fn shapes_json(group: &VinylGroup, meta: &ShapesMeta) -> Value {
    let layers: Vec<Value> = group
        .layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            json!({
                "index": i,
                "shape": l.kind.name(),
                "shape_id": l.kind.shape_id(),
                "x": l.x,
                "y": l.y,
                "scale_x": l.scale_x,
                "scale_y": l.scale_y,
                "rotation_deg": l.rotation,
                "skew": l.skew,
                "color_rgb": l.color,
                "color_hex": l.color_hex(),
            })
        })
        .collect();

    json!({
        "generator": concat!("forza-vinyl-rs ", env!("CARGO_PKG_VERSION")),
        "name": group.name,
        "layer_count": group.layers.len(),
        "source": meta.source_name,
        "preset": meta.preset,
        "mode": meta.mode,
        "shape_count_requested": meta.shape_count_requested,
        "elapsed_ms": meta.elapsed_ms,
        "rmse": meta.rmse,
        "backend": meta.backend,
        "canvas": {
            "world": CANVAS_WORLD,
            "half_extent": CANVAS_WORLD * 0.5,
            "origin": "center",
            "y_axis": "up",
            "native_shape_size": NATIVE_SIZE,
            "rotation": "degrees_ccw",
            "transform_order": "translate * rotate * shear * scale",
            "layer_order": "back_to_front",
        },
        "layers": layers,
    })
}

pub fn write_shapes_json(group: &VinylGroup, meta: &ShapesMeta, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let text = serde_json::to_string_pretty(&shapes_json(group, meta))
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
    fs::write(path, text)
}

/// Saves an RGBA image as PNG (creating parent folders).
pub fn save_png(img: &RgbaImage, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    img.save_with_format(path, ImageFormat::Png)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))
}

/// Renders and saves the preview PNG for `group`.
pub fn write_preview_png(
    group: &VinylGroup,
    path: &Path,
    out_size: u32,
    background: BackgroundMode,
) -> io::Result<()> {
    let img = render_layers(&group.layers, out_size, background);
    save_png(&img, path)
}
