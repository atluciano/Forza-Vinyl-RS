//! End-to-end tests for the core pipeline: image -> geometrized layers ->
//! gzipped `.3so` project (checked independently of the library reader).

use std::io::Read;
use std::sync::atomic::AtomicBool;

use flate2::read::GzDecoder;
use forza_vinyl_core::export::{save_png, shapes_json, ShapesMeta};
use forza_vinyl_core::fls::{decode_3so, encode_3so, write_3so};
use forza_vinyl_core::gpu::GpuContext;
use forza_vinyl_core::model::{BackgroundMode, VinylGroup};
use forza_vinyl_core::raster::render_layers;
use forza_vinyl_core::{
    generate, GenerationConfig, QualityPreset, ShapeKind, ShapeSelection,
};
use image::{Rgba, RgbaImage};

fn sample_image(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let r = (255.0 * fx).round() as u8;
            let g = (255.0 * (1.0 - fy)).round() as u8;
            let b = (255.0 * (0.5 + 0.5 * (fx - fy).sin())).round() as u8;
            let dx = fx - 0.5;
            let dy = fy - 0.5;
            let a = if dx * dx + dy * dy < 0.18 { 255 } else { 0 };
            img.put_pixel(x, y, Rgba([r, g, b, a]));
        }
    }
    img
}

fn draft_config(background: BackgroundMode, shapes: usize) -> GenerationConfig {
    GenerationConfig {
        shape_count: shapes,
        seed: 99,
        preset: QualityPreset::Draft,
        enabled: ShapeSelection::all(),
        background,
        use_gpu: false,
        edge_emphasis: 2.5,
        smooth_bias: true,
        compact: false,
        auto_stop: false,
        structured: false,
    }
}

#[test]
fn pipeline_writes_gzip_3so_with_matching_layers() {
    let dir = std::env::temp_dir().join(format!("forza-vinyl-rs-it-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let img = sample_image(96, 72);
    let config = draft_config(BackgroundMode::Transparent, 36);
    let cancel = AtomicBool::new(false);
    let outcome = generate(&img, &config, None, &cancel, &mut |_| {});
    assert!(!outcome.layers.is_empty());

    let group = VinylGroup::new("teste-integracao", outcome.layers.clone());
    let path = dir.join("teste.3so");
    write_3so(&group, &path).unwrap();

    // 1) Real gzip container independent of our own decoder.
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..2], &[0x1f, 0x8b]);
    let mut json_text = String::new();
    GzDecoder::new(&bytes[..]).read_to_string(&mut json_text).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&json_text).unwrap();
    assert_eq!(doc["format"], "fls_editor_project");
    assert_eq!(doc["version"], 8);
    assert_eq!(doc["is_livery"], false);
    assert_eq!(doc["root"]["children"].as_array().unwrap().len(), group.layers.len());

    // 2) Every child mirrors one layer: shape id, BGRA colour, transform.
    let children = doc["root"]["children"].as_array().unwrap();
    for (i, (child, layer)) in children.iter().zip(group.layers.iter()).enumerate() {
        assert_eq!(child["kind"], "shape", "layer {i}");
        assert_eq!(child["visual"]["kind"], "vector");
        assert_eq!(child["visual"]["shape_id"], layer.kind.shape_id());
        let c = child["color"].as_array().unwrap();
        assert_eq!(c.len(), 4);
        assert_eq!(c[0].as_u64().unwrap() as u8, layer.color[2], "blue channel (BGRA)");
        assert_eq!(c[1].as_u64().unwrap() as u8, layer.color[1]);
        assert_eq!(c[2].as_u64().unwrap() as u8, layer.color[0], "red channel (BGRA)");
        assert_eq!(c[3].as_u64().unwrap(), 255);
        let t = &child["transform"];
        assert!((t["x"].as_f64().unwrap() as f32 - layer.x).abs() < 1e-3);
        assert!((t["y"].as_f64().unwrap() as f32 - layer.y).abs() < 1e-3);
        assert!((t["scale_x"].as_f64().unwrap() as f32 - layer.scale_x).abs() < 1e-4);
        assert!((t["scale_y"].as_f64().unwrap() as f32 - layer.scale_y).abs() < 1e-4);
        assert!((t["rotation"].as_f64().unwrap() as f32 - layer.rotation).abs() < 1e-2);
        assert_eq!(child["opacity"], 1.0);
        assert_eq!(child["visible"], true);
        assert_eq!(child["mask"], false);
        // Every id unique.
        assert!(children[..i].iter().all(|prev| prev["id"] != child["id"]));
    }

    // 3) Round trip through the library reader.
    let decoded = decode_3so(&bytes).unwrap();
    assert_eq!(decoded["root"]["children"].as_array().unwrap().len(), group.layers.len());

    // 4) Preview + shapes.json exports work and are non-trivial.
    let preview = render_layers(&group.layers, 128, BackgroundMode::Transparent);
    assert_eq!(preview.dimensions(), (128, 128));
    assert!(preview.pixels().any(|p| p[3] > 0));
    let preview_path = dir.join("teste.preview.png");
    save_png(&preview, &preview_path).unwrap();
    let png = std::fs::read(&preview_path).unwrap();
    assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);

    let meta = ShapesMeta {
        source_name: "sample.png".into(),
        preset: "draft".into(),
        seed: config.seed,
        shape_count_requested: 36,
        elapsed_ms: outcome.elapsed_ms,
        rmse: outcome.rmse,
        backend: "CPU".into(),
    };
    let json = shapes_json(&group, &meta);
    assert_eq!(json["layers"].as_array().unwrap().len(), group.layers.len());
    assert_eq!(json["canvas"]["world"], 256.0);
    assert_eq!(json["canvas"]["y_axis"], "up");
    assert_eq!(json["layers"][0]["shape_id"].is_u64(), true);

    // 5) Solid background mode also yields valid garbage-free .3so.
    let cfg_solid = draft_config(BackgroundMode::Solid([12, 34, 56]), 12);
    let solid = generate(&img, &cfg_solid, None, &cancel, &mut |_| {});
    let solid_group = VinylGroup::new("solido", solid.layers.clone());
    let solid_bytes = encode_3so(&solid_group).unwrap();
    assert!(decode_3so(&solid_bytes).is_ok());
    // With a solid background the first layer should cover (almost) the whole canvas.
    let first = &solid_group.layers[0];
    assert!(first.scale_x * first.scale_y > 1.0, "first layer should be a large background shape");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gpu_backend_end_to_end_when_available() {
    let ctx = match GpuContext::new_standalone() {
        Ok(ctx) => ctx,
        Err(err) => {
            eprintln!("pulando teste de GPU: {err}");
            return;
        }
    };
    let img = sample_image(80, 80);
    let mut config = draft_config(BackgroundMode::Solid([16, 16, 24]), 20);
    config.use_gpu = true;
    let cancel = AtomicBool::new(false);
    let outcome = generate(&img, &config, Some(&ctx), &cancel, &mut |_| {});
    assert!(outcome.backend_used.starts_with("GPU"), "backend: {}", outcome.backend_used);
    assert!(outcome.layers.len() >= 5);
    assert!(outcome.layers.iter().all(|l| matches!(l.kind, ShapeKind::Square | ShapeKind::Circle | ShapeKind::Triangle | ShapeKind::RightTriangle)));
    let group = VinylGroup::new("gpu", outcome.layers);
    assert!(decode_3so(&encode_3so(&group).unwrap()).is_ok());
}
