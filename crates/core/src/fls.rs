//! ForzaLiveryStudio `.3so` project writer.
//!
//! A `.3so` file is a gzip-compressed JSON document in FLS's scene schema.
//! The layout below mirrors `projectToJson()` / `sceneTreeToJson()` /
//! `shapeToJson()` from ForzaLiveryStudio 2.0.1 (AGPL-3.0):
//!
//! * top-level `format = "fls_editor_project"`, `version = 8`;
//! * `root.children` holds the layers, **painted in array order** (first child
//!   is the bottom layer), each with a transform `{x, y, scale_x, scale_y,
//!   rotation, skew}`, `opacity`, `visible`, `locked`, `mask`, a BGRA `color`
//!   array and `visual = {kind: "vector", shape_id}`.
//!
//! We only write plain shape nodes, which is everything a vinyl group needs.

use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value};
use thiserror::Error;

use crate::model::{normalize_rotation, ShapeLayer, VinylGroup};

/// `ProjectJsonFormat` in ForzaLiveryStudio's `project_codec.h`.
pub const FLS_PROJECT_FORMAT: &str = "fls_editor_project";
/// `ProjectJsonVersion` in ForzaLiveryStudio 2.0.1.
pub const FLS_PROJECT_VERSION: u32 = 8;

#[derive(Debug, Error)]
pub enum FlsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("not a gzip-compressed FLS project")]
    NotGzip,
    #[error("invalid FLS project: {0}")]
    Invalid(String),
}

/// Converts one layer into an FLS scene shape node.
pub fn shape_to_fls_json(layer: &ShapeLayer, index: usize) -> Value {
    let [r, g, b] = layer.color;
    json!({
        "kind": "shape",
        "id": format!("fvr_shape_{index:05}"),
        "name": layer.kind.name(),
        "transform": {
            "x": layer.x,
            "y": layer.y,
            "scale_x": layer.scale_x,
            "scale_y": layer.scale_y,
            "rotation": normalize_rotation(layer.rotation),
            "skew": layer.skew,
        },
        "opacity": 1.0,
        "visible": true,
        "locked": false,
        "mask": false,
        // FLS scene colours are BGRA (shapePreviewColor in layer_tree_model.cpp).
        "color": [b, g, r, 255],
        "visual": {
            "kind": "vector",
            "shape_id": layer.kind.shape_id(),
        },
    })
}

/// Builds the full `.3so` JSON document (not yet gzipped).
pub fn fls_project_json(group: &VinylGroup) -> Value {
    let children: Vec<Value> = group
        .layers
        .iter()
        .enumerate()
        .map(|(i, layer)| shape_to_fls_json(layer, i))
        .collect();

    json!({
        "format": FLS_PROJECT_FORMAT,
        "version": FLS_PROJECT_VERSION,
        "name": group.name,
        "source_folder": "",
        "is_livery": false,
        "horizontal_guidelines": [],
        "vertical_guidelines": [],
        "source_dec_prefix": "",
        "source_header": "",
        "root": { "children": children },
        "color_swatches": [],
    })
}

/// Encodes the group as a gzip-compressed `.3so` byte stream.
pub fn encode_3so(group: &VinylGroup) -> Result<Vec<u8>, FlsError> {
    let json = serde_json::to_vec_pretty(&fls_project_json(group))?;
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&json)?;
    Ok(encoder.finish()?)
}

/// Writes `<path>` as a `.3so` project.
pub fn write_3so(group: &VinylGroup, path: &Path) -> Result<(), FlsError> {
    let bytes = encode_3so(group)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, bytes)?;
    Ok(())
}

/// Decompresses and parses a `.3so` project (used by tests and tooling).
pub fn decode_3so(bytes: &[u8]) -> Result<Value, FlsError> {
    if bytes.len() < 2 || bytes[0] != 0x1f || bytes[1] != 0x8b {
        return Err(FlsError::NotGzip);
    }
    let mut decoder = GzDecoder::new(bytes);
    let mut json = Vec::new();
    decoder.read_to_end(&mut json)?;
    let value: Value = serde_json::from_slice(&json)?;
    validate_fls_document(&value)?;
    Ok(value)
}

/// Checks the minimal invariants a ForzaLiveryStudio project must satisfy.
pub fn validate_fls_document(value: &Value) -> Result<(), FlsError> {
    let format = value.get("format").and_then(Value::as_str).unwrap_or_default();
    if format != FLS_PROJECT_FORMAT {
        return Err(FlsError::Invalid(format!("unexpected format '{format}'")));
    }
    let version = value.get("version").and_then(Value::as_u64).unwrap_or(0);
    if version == 0 {
        return Err(FlsError::Invalid("missing project version".into()));
    }
    let children = value
        .get("root")
        .and_then(|r| r.get("children"))
        .and_then(Value::as_array)
        .ok_or_else(|| FlsError::Invalid("missing root.children".into()))?;
    for (i, child) in children.iter().enumerate() {
        let kind = child.get("kind").and_then(Value::as_str).unwrap_or_default();
        if kind != "shape" {
            return Err(FlsError::Invalid(format!("child {i} is not a shape node")));
        }
        let color = child.get("color").and_then(Value::as_array);
        if color.map(|c| c.len()) != Some(4) {
            return Err(FlsError::Invalid(format!("child {i} has no BGRA colour")));
        }
        let shape_id = child
            .get("visual")
            .and_then(|v| v.get("shape_id"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if shape_id == 0 {
            return Err(FlsError::Invalid(format!("child {i} has no shape_id")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ShapeKind;

    fn sample_group() -> VinylGroup {
        VinylGroup::new(
            "Teste",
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
                    x: -12.5,
                    y: 33.25,
                    scale_x: 0.5,
                    scale_y: 0.75,
                    rotation: 45.0,
                    skew: 0.0,
                    color: [255, 128, 0],
                },
            ],
        )
    }

    #[test]
    fn encodings_are_gzip_json_with_fls_schema() {
        let group = sample_group();
        let bytes = encode_3so(&group).unwrap();
        assert_eq!(&bytes[..2], &[0x1f, 0x8b]);
        let value = decode_3so(&bytes).unwrap();
        assert_eq!(value["format"], FLS_PROJECT_FORMAT);
        assert_eq!(value["version"], 8);
        assert_eq!(value["is_livery"], false);
        assert_eq!(value["name"], "Teste");
        let children = value["root"]["children"].as_array().unwrap();
        assert_eq!(children.len(), 2);

        // First layer: bottom, square 101, colour stored BGRA (B=30, G=20, R=10).
        assert_eq!(children[0]["kind"], "shape");
        assert_eq!(children[0]["visual"]["shape_id"], 101);
        assert_eq!(children[0]["color"], json!([30, 20, 10, 255]));
        assert_eq!(children[0]["transform"]["scale_x"], 2.0);
        assert_eq!(children[0]["opacity"], 1.0);

        // Second layer: circle 102 with negative/positive coordinates.
        assert_eq!(children[1]["visual"]["shape_id"], 102);
        assert_eq!(children[1]["color"], json!([0, 128, 255, 255]));
        assert_eq!(children[1]["transform"]["x"], -12.5);
        assert_eq!(children[1]["transform"]["y"], 33.25);
        assert_eq!(children[1]["transform"]["rotation"], 45.0);
    }

    #[test]
    fn rejects_garbage() {
        assert!(matches!(decode_3so(b"not gzip"), Err(FlsError::NotGzip)));
    }
}
