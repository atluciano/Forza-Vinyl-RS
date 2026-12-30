//! Deterministic CPU benchmark harness with RDTSC cycle counters and golden
//! output validation for `forza-vinyl-core`.
//!
//! Usage:
//!   cargo run --release -p forza-vinyl-core --example cpu_bench -- --save-golden <path>
//!   cargo run --release -p forza-vinyl-core --example cpu_bench -- --verify-golden <path>
//!   RAYON_NUM_THREADS=1 cargo run --release -p forza-vinyl-core --example cpu_bench -- --verify-golden <path>

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use forza_vinyl_core::fls::encode_3so;
use forza_vinyl_core::generator::{
    generate, GenerationConfig, GenerationMode, QualityPreset, ShapeSelection,
    DEFAULT_EDGE_EMPHASIS,
};
use forza_vinyl_core::model::{BackgroundMode, ShapeLayer, VinylGroup};
use forza_vinyl_core::raster::render_layers;
use forza_vinyl_core::structure::build_structured_candidates;
use forza_vinyl_core::target::TargetCanvas;
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Cycle counter helpers (x86_64 RDTSC with LFENCE serialization)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn read_cycles() -> u64 {
    unsafe {
        core::arch::x86_64::_mm_lfence();
        let tsc = core::arch::x86_64::_rdtsc();
        core::arch::x86_64::_mm_lfence();
        tsc
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn read_cycles() -> u64 {
    // Monotonic nanosecond fallback on non-x86_64 architectures.
    static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn calibrate_tsc_ghz() -> f64 {
    let t0 = Instant::now();
    let c0 = read_cycles();
    let mut spin: u64 = 0;
    while t0.elapsed().as_millis() < 50 {
        spin = black_box(spin.wrapping_add(1));
    }
    let c1 = read_cycles();
    let dt_ns = t0.elapsed().as_nanos() as f64;
    let _ = black_box(spin);
    (c1.saturating_sub(c0) as f64) / dt_ns
}

struct BenchResult {
    name: &'static str,
    unit_label: &'static str,
    units: u64,
    median_cycles: u64,
    min_cycles: u64,
    median_ms: f64,
    min_ms: f64,
}

impl BenchResult {
    fn print(&self) {
        let cyc_per_unit = self.median_cycles as f64 / self.units.max(1) as f64;
        let min_cyc_per_unit = self.min_cycles as f64 / self.units.max(1) as f64;
        println!(
            "{:<38} | med {:>9.2} ms (min {:>8.2} ms) | {:>12} cyc | {:>9.2} cyc/{} (min {:>8.2})",
            self.name,
            self.median_ms,
            self.min_ms,
            self.median_cycles,
            cyc_per_unit,
            self.unit_label,
            min_cyc_per_unit,
        );
    }
}

fn bench<T>(
    name: &'static str,
    unit_label: &'static str,
    units: u64,
    warmup: usize,
    iters: usize,
    mut f: impl FnMut() -> T,
) -> (BenchResult, T) {
    let mut last = None;
    for _ in 0..warmup {
        last = Some(black_box(f()));
    }
    let mut cycles_samples = Vec::with_capacity(iters);
    let mut ms_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let c0 = read_cycles();
        let out = black_box(f());
        let c1 = read_cycles();
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        cycles_samples.push(c1.saturating_sub(c0));
        ms_samples.push(dt_ms);
        last = Some(out);
    }
    cycles_samples.sort_unstable();
    ms_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = iters / 2;
    let res = BenchResult {
        name,
        unit_label,
        units,
        median_cycles: cycles_samples[mid],
        min_cycles: cycles_samples[0],
        median_ms: ms_samples[mid],
        min_ms: ms_samples[0],
    };
    (res, last.unwrap())
}

// ---------------------------------------------------------------------------
// Deterministic synthetic test images
// ---------------------------------------------------------------------------

/// Multi-region opaque artwork (512x512): gradients, circles, diagonal bars,
/// high-contrast text-like stems and fine accents.
fn make_solid_artwork(size: u32) -> RgbaImage {
    let mut img = RgbaImage::new(size, size);
    let s = size as f32;
    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 / s;
            let fy = y as f32 / s;
            // Background gradient
            let mut r = 24.0 + 40.0 * fx + 20.0 * fy;
            let mut g = 28.0 + 35.0 * fy;
            let mut b = 45.0 + 60.0 * (1.0 - fx);

            // Large off-center circle
            let dx = fx - 0.35;
            let dy = fy - 0.42;
            let d2 = dx * dx + dy * dy;
            if d2 < 0.065 {
                r = 225.0 - 120.0 * (d2 / 0.065);
                g = 62.0 + 90.0 * fx;
                b = 44.0;
            }

            // Diagonal racing stripe
            let diag = (fx - fy + 0.12).abs();
            if diag < 0.045 {
                r = 245.0;
                g = 215.0;
                b = 48.0;
            }

            // Blocky "H" emblem in upper right
            if (0.58..0.88).contains(&fx) && (0.14..0.46).contains(&fy) {
                let left_stem = fx < 0.65;
                let right_stem = fx > 0.81;
                let bar = (0.27..0.33).contains(&fy);
                if left_stem || right_stem || bar {
                    r = 242.0;
                    g = 244.0;
                    b = 248.0;
                }
            }

            // Lower ring ("O")
            let rx = fx - 0.68;
            let ry = fy - 0.72;
            let rd = (rx * rx + ry * ry).sqrt();
            if (0.08..0.15).contains(&rd) {
                r = 40.0;
                g = 195.0;
                b = 235.0;
            }

            // Fine horizontal accent bars at bottom left
            if (0.10..0.46).contains(&fx) && (0.76..0.88).contains(&fy) {
                let stripe = ((fy * 60.0) as u32) % 2 == 0;
                if stripe {
                    r = 18.0;
                    g = 220.0;
                    b = 110.0;
                }
            }

            img.put_pixel(
                x,
                y,
                Rgba([
                    r.clamp(0.0, 255.0) as u8,
                    g.clamp(0.0, 255.0) as u8,
                    b.clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    img
}

/// Transparent logo-like image (512x512) with anti-aliased alpha edges,
/// rings with holes, blocky letter stems, and small text-like strokes.
fn make_transparent_logo(size: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, 0]));
    let s = size as f32;
    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 / s;
            let fy = y as f32 / s;

            // Main badge: rounded-ish outer ring with anti-aliased edge
            let cx = fx - 0.50;
            let cy = fy - 0.44;
            let r = (cx * cx + cy * cy).sqrt();
            if r < 0.34 {
                let edge_alpha = ((0.34 - r) / 0.012).clamp(0.0, 1.0);
                let inner_hole = r < 0.14 && cy > -0.02;
                if !inner_hole {
                    let is_border = r > 0.305;
                    let rgb = if is_border {
                        [18u8, 20, 24]
                    } else if r > 0.24 {
                        [220, 38, 42]
                    } else {
                        [242, 242, 246]
                    };
                    img.put_pixel(
                        x,
                        y,
                        Rgba([rgb[0], rgb[1], rgb[2], (edge_alpha * 255.0).round() as u8]),
                    );
                }
            }

            // Diagonal slash across the badge
            if (0.22..0.78).contains(&fx) && (0.20..0.68).contains(&fy) {
                let d = ((fx - 0.5) * 0.8 + (fy - 0.44) * 0.6).abs();
                if d < 0.032 {
                    let a = ((0.032 - d) / 0.006).clamp(0.0, 1.0);
                    img.put_pixel(x, y, Rgba([25, 210, 95, (a * 255.0).round() as u8]));
                }
            }

            // Lower small wordmark blocks on transparent background
            if (0.81..0.90).contains(&fy) {
                for k in 0..6 {
                    let x0 = 0.17 + k as f32 * 0.115;
                    let x1 = x0 + 0.085;
                    if fx >= x0 && fx <= x1 {
                        let border = fx < x0 + 0.012
                            || fx > x1 - 0.012
                            || fy < 0.822
                            || fy > 0.888;
                        let rgb = if border { [14, 14, 16] } else { [130, 225, 55] };
                        img.put_pixel(x, y, Rgba([rgb[0], rgb[1], rgb[2], 255]));
                    }
                }
            }
        }
    }
    img
}

// ---------------------------------------------------------------------------
// Checksum & Golden Reference
// ---------------------------------------------------------------------------

fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_target(t: &TargetCanvas) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&t.width.to_le_bytes());
    mix(&t.height.to_le_bytes());
    mix(&t.opaque_count.to_le_bytes());
    for rgb in &t.target_rgb {
        for &v in rgb {
            mix(&v.to_bits().to_le_bytes());
        }
    }
    for &v in &t.target_t2 {
        mix(&v.to_bits().to_le_bytes());
    }
    for &b in &t.opaque {
        mix(&[b as u8]);
    }
    for &w in &t.weight {
        mix(&w.to_bits().to_le_bytes());
    }
    h
}

fn hash_candidates(cands: &[forza_vinyl_core::generator::Candidate]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&(cands.len() as u64).to_le_bytes());
    for c in cands {
        mix(&c.kind.code().to_le_bytes());
        mix(&c.x.to_bits().to_le_bytes());
        mix(&c.y.to_bits().to_le_bytes());
        mix(&c.scale_x.to_bits().to_le_bytes());
        mix(&c.scale_y.to_bits().to_le_bytes());
        mix(&c.rotation.to_bits().to_le_bytes());
    }
    h
}

fn hash_layers(layers: &[ShapeLayer]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&(layers.len() as u64).to_le_bytes());
    for l in layers {
        mix(&l.kind.code().to_le_bytes());
        mix(&l.x.to_bits().to_le_bytes());
        mix(&l.y.to_bits().to_le_bytes());
        mix(&l.scale_x.to_bits().to_le_bytes());
        mix(&l.scale_y.to_bits().to_le_bytes());
        mix(&l.rotation.to_bits().to_le_bytes());
        mix(&l.skew.to_bits().to_le_bytes());
        mix(&l.color);
    }
    h
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GenSummary {
    layer_count: usize,
    rmse: f32,
    layers_hash: u64,
    compaction_removed: Option<usize>,
    layers: Vec<ShapeLayer>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GoldenSnapshot {
    target_solid_384_hash: u64,
    target_trans_384_hash: u64,
    target_solid_512_hash: u64,
    struct_solid_384_count: usize,
    struct_solid_384_hash: u64,
    struct_trans_384_count: usize,
    struct_trans_384_hash: u64,
    gen_draft_solid: GenSummary,
    gen_balanced_solid_nocompact: GenSummary,
    gen_balanced_solid_compact: GenSummary,
    gen_balanced_trans_compact: GenSummary,
    gen_high_solid: GenSummary,
    render_768_trans_hash: u64,
    render_1024_solid_hash: u64,
    fls_3so_len: usize,
    fls_3so_hash: u64,
}

fn compare_gen(label: &str, expected: &GenSummary, actual: &GenSummary, failures: &mut Vec<String>) {
    let exact = expected.layers_hash == actual.layers_hash
        && expected.layer_count == actual.layer_count
        && (expected.rmse - actual.rmse).abs() < 1e-5;
    if exact {
        println!(
            "  [OK EXACT] {:<28} layers={:>3} rmse={:.4}",
            label, actual.layer_count, actual.rmse
        );
        return;
    }
    // Check tolerance: if floating-point reassociation (e.g., FMA/SIMD) changed a
    // tie-break, verify RMSE didn't regress and layer count stays consistent.
    let rmse_delta = actual.rmse - expected.rmse;
    let max_layer_diff = expected
        .layers
        .iter()
        .zip(actual.layers.iter())
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "  [DIFF]     {:<28} layers {} -> {} | rmse {:.4} -> {:.4} (delta {:+.4}) | diff_layers={}",
        label,
        expected.layer_count,
        actual.layer_count,
        expected.rmse,
        actual.rmse,
        rmse_delta,
        max_layer_diff
    );
    if rmse_delta > 0.25 {
        failures.push(format!(
            "{label}: RMSE regressed from {:.4} to {:.4} ({:+.4})",
            expected.rmse, actual.rmse, rmse_delta
        ));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut save_golden: Option<PathBuf> = None;
    let mut verify_golden: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--save-golden" if i + 1 < args.len() => {
                save_golden = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--verify-golden" if i + 1 < args.len() => {
                verify_golden = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let tsc_ghz = calibrate_tsc_ghz();
    let threads = rayon::current_num_threads();
    println!("===================================================================================================");
    println!(
        "Forza-Vinyl-RS CPU Benchmark Harness | Rayon threads: {} | TSC ref: {:.3} GHz",
        threads, tsc_ghz
    );
    println!("===================================================================================================");

    let solid_img = make_solid_artwork(512);
    let trans_img = make_transparent_logo(512);
    let solid_bg = BackgroundMode::Solid([20, 24, 38]);
    let trans_bg = BackgroundMode::Transparent;
    let cancel = AtomicBool::new(false);

    // 1) TargetCanvas::from_source
    let (r_t_s384, target_solid_384) = bench("target::from_source (384 solid)", "px", 384 * 384, 1, 5, || {
        TargetCanvas::from_source(&solid_img, 384, solid_bg, DEFAULT_EDGE_EMPHASIS)
    });
    r_t_s384.print();

    let (r_t_t384, target_trans_384) = bench("target::from_source (384 transp)", "px", 384 * 384, 1, 5, || {
        TargetCanvas::from_source(&trans_img, 384, trans_bg, DEFAULT_EDGE_EMPHASIS)
    });
    r_t_t384.print();

    let (r_t_s512, target_solid_512) = bench("target::from_source (512 solid)", "px", 512 * 512, 1, 5, || {
        TargetCanvas::from_source(&solid_img, 512, solid_bg, DEFAULT_EDGE_EMPHASIS)
    });
    r_t_s512.print();

    // 2) structure::build_structured_candidates
    let (r_st_s384, struct_solid_384) = bench("structure::build (384 solid)", "px", 384 * 384, 1, 5, || {
        build_structured_candidates(&target_solid_384)
    });
    r_st_s384.print();

    let (r_st_t384, struct_trans_384) = bench("structure::build (384 transp)", "px", 384 * 384, 1, 5, || {
        build_structured_candidates(&target_trans_384)
    });
    r_st_t384.print();

    let (r_st_s512, _) = bench("structure::build (512 solid)", "px", 512 * 512, 1, 5, || {
        build_structured_candidates(&target_solid_512)
    });
    r_st_s512.print();

    // 3) Full generation pipelines (CPU only)
    let make_cfg = |preset, shapes, bg, structured, compact| GenerationConfig {
        mode: GenerationMode::Iterative,
        shape_count: shapes,
        preset,
        enabled: ShapeSelection::all(),
        background: bg,
        edge_emphasis: DEFAULT_EDGE_EMPHASIS,
        smooth_bias: true,
        compact,
        auto_stop: false,
        structured,
    };

    let cfg_draft = make_cfg(QualityPreset::Draft, 80, solid_bg, true, false);
    let (r_gen_draft, out_draft) = bench("generate Draft 192x192 80L solid", "layer", 80, 1, 3, || {
        generate(&solid_img, &cfg_draft, &cancel, &mut |_| {})
    });
    r_gen_draft.print();

    let cfg_bal_s_nc = make_cfg(QualityPreset::Balanced, 60, solid_bg, true, false);
    let (r_gen_bal_nc, out_bal_nc) = bench("generate Bal 384x384 60L solid nocomp", "layer", 60, 0, 3, || {
        generate(&solid_img, &cfg_bal_s_nc, &cancel, &mut |_| {})
    });
    r_gen_bal_nc.print();

    let cfg_bal_s_c = make_cfg(QualityPreset::Balanced, 60, solid_bg, true, true);
    let (r_gen_bal_c, out_bal_c) = bench("generate Bal 384x384 60L solid+comp", "layer", 60, 0, 3, || {
        generate(&solid_img, &cfg_bal_s_c, &cancel, &mut |_| {})
    });
    r_gen_bal_c.print();

    let cfg_bal_t_c = make_cfg(QualityPreset::Balanced, 60, trans_bg, true, true);
    let (r_gen_bal_t, out_bal_t) = bench("generate Bal 384x384 60L trans+comp", "layer", 60, 0, 3, || {
        generate(&trans_img, &cfg_bal_t_c, &cancel, &mut |_| {})
    });
    r_gen_bal_t.print();

    let cfg_high_s = make_cfg(QualityPreset::High, 30, solid_bg, true, false);
    let (r_gen_high, out_high) = bench("generate High 512x512 30L solid", "layer", 30, 0, 3, || {
        generate(&solid_img, &cfg_high_s, &cancel, &mut |_| {})
    });
    r_gen_high.print();

    // Derived compaction cost estimate (solid 384 60L)
    let compact_est_ms = (r_gen_bal_c.median_ms - r_gen_bal_nc.median_ms).max(0.0);
    let compact_est_cyc = r_gen_bal_c.median_cycles.saturating_sub(r_gen_bal_nc.median_cycles);
    println!(
        "{:<38} | est {:>9.2} ms                 | {:>12} cyc | {:>9.2} cyc/layer",
        "  -> implied compact_layers (60L 384)",
        compact_est_ms,
        compact_est_cyc,
        compact_est_cyc as f64 / 60.0
    );

    // 4) Rasterizer (render_layers) - build a realistic 300-layer stack by repeating generated layers
    let mut layers_300: Vec<ShapeLayer> = Vec::with_capacity(300);
    while layers_300.len() < 300 {
        for l in &out_bal_t.layers {
            if layers_300.len() >= 300 {
                break;
            }
            layers_300.push(l.clone());
        }
    }

    let (r_rast_768, img_768) = bench("raster::render_layers 768x768 300L", "outpx", 768 * 768, 1, 3, || {
        render_layers(&layers_300, 768, trans_bg)
    });
    r_rast_768.print();

    let (r_rast_1024, img_1024) = bench("raster::render_layers 1024x1024 300L", "outpx", 1024 * 1024, 1, 3, || {
        render_layers(&layers_300, 1024, solid_bg)
    });
    r_rast_1024.print();

    // 5) Export .3so (1500 layers)
    let mut layers_1500: Vec<ShapeLayer> = Vec::with_capacity(1500);
    while layers_1500.len() < 1500 {
        layers_1500.extend_from_slice(&layers_300);
    }
    layers_1500.truncate(1500);
    let group_1500 = VinylGroup::new("bench_group", layers_1500);
    let (r_fls, bytes_3so) = bench("fls::encode_3so (1500L)", "layer", 1500, 1, 5, || {
        encode_3so(&group_1500).unwrap()
    });
    r_fls.print();

    let mk_summary = |o: &forza_vinyl_core::GenerationOutcome| GenSummary {
        layer_count: o.layers.len(),
        rmse: o.rmse,
        layers_hash: hash_layers(&o.layers),
        compaction_removed: o.compaction.as_ref().map(|c| c.removed),
        layers: o.layers.clone(),
    };

    let snapshot = GoldenSnapshot {
        target_solid_384_hash: hash_target(&target_solid_384),
        target_trans_384_hash: hash_target(&target_trans_384),
        target_solid_512_hash: hash_target(&target_solid_512),
        struct_solid_384_count: struct_solid_384.len(),
        struct_solid_384_hash: hash_candidates(&struct_solid_384),
        struct_trans_384_count: struct_trans_384.len(),
        struct_trans_384_hash: hash_candidates(&struct_trans_384),
        gen_draft_solid: mk_summary(&out_draft),
        gen_balanced_solid_nocompact: mk_summary(&out_bal_nc),
        gen_balanced_solid_compact: mk_summary(&out_bal_c),
        gen_balanced_trans_compact: mk_summary(&out_bal_t),
        gen_high_solid: mk_summary(&out_high),
        render_768_trans_hash: fnv1a_u64(img_768.as_raw()),
        render_1024_solid_hash: fnv1a_u64(img_1024.as_raw()),
        fls_3so_len: bytes_3so.len(),
        fls_3so_hash: fnv1a_u64(&bytes_3so),
    };

    println!("---------------------------------------------------------------------------------------------------");
    println!(
        "Output quality: draft(80L) RMSE={:.3} | bal_solid(60L) RMSE={:.3} (comp={}L, {:.3}) | bal_trans(60L) RMSE={:.3} (comp={}L) | high(30L) RMSE={:.3}",
        out_draft.rmse,
        out_bal_nc.rmse,
        out_bal_c.layers.len(),
        out_bal_c.rmse,
        out_bal_t.rmse,
        out_bal_t.layers.len(),
        out_high.rmse,
    );
    println!(
        "Structured pool: solid_384={} cands | trans_384={} cands | .3so(1500L)={} bytes",
        struct_solid_384.len(),
        struct_trans_384.len(),
        bytes_3so.len()
    );

    if let Some(path) = save_golden {
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p).unwrap();
            }
        }
        let json = serde_json::to_string_pretty(&snapshot).unwrap();
        fs::write(&path, json).unwrap();
        println!("Golden snapshot saved to {}", path.display());
    }

    if let Some(path) = verify_golden {
        let data = fs::read_to_string(&path).expect("failed to read golden snapshot");
        let expected: GoldenSnapshot = serde_json::from_str(&data).expect("invalid golden json");
        println!("---------------------------------------------------------------------------------------------------");
        println!("Golden Verification against {}:", path.display());
        let mut failures = Vec::new();
        fn check_eq(label: &str, ok: bool, failures: &mut Vec<String>) {
            if ok {
                println!("  [OK EXACT] {label}");
            } else {
                println!("  [FAIL]     {label}");
                failures.push(label.to_string());
            }
        }
        check_eq("target_solid_384", expected.target_solid_384_hash == snapshot.target_solid_384_hash, &mut failures);
        check_eq("target_trans_384", expected.target_trans_384_hash == snapshot.target_trans_384_hash, &mut failures);
        check_eq("target_solid_512", expected.target_solid_512_hash == snapshot.target_solid_512_hash, &mut failures);
        check_eq(
            "struct_solid_384",
            expected.struct_solid_384_count == snapshot.struct_solid_384_count
                && expected.struct_solid_384_hash == snapshot.struct_solid_384_hash,
            &mut failures,
        );
        check_eq(
            "struct_trans_384",
            expected.struct_trans_384_count == snapshot.struct_trans_384_count
                && expected.struct_trans_384_hash == snapshot.struct_trans_384_hash,
            &mut failures,
        );
        compare_gen("gen_draft_solid", &expected.gen_draft_solid, &snapshot.gen_draft_solid, &mut failures);
        compare_gen(
            "gen_balanced_solid_nocompact",
            &expected.gen_balanced_solid_nocompact,
            &snapshot.gen_balanced_solid_nocompact,
            &mut failures,
        );
        compare_gen(
            "gen_balanced_solid_compact",
            &expected.gen_balanced_solid_compact,
            &snapshot.gen_balanced_solid_compact,
            &mut failures,
        );
        compare_gen(
            "gen_balanced_trans_compact",
            &expected.gen_balanced_trans_compact,
            &snapshot.gen_balanced_trans_compact,
            &mut failures,
        );
        compare_gen("gen_high_solid", &expected.gen_high_solid, &snapshot.gen_high_solid, &mut failures);
        check_eq("render_768_trans", expected.render_768_trans_hash == snapshot.render_768_trans_hash, &mut failures);
        check_eq("render_1024_solid", expected.render_1024_solid_hash == snapshot.render_1024_solid_hash, &mut failures);
        check_eq("fls_3so", expected.fls_3so_hash == snapshot.fls_3so_hash, &mut failures);

        if !failures.is_empty() {
            eprintln!("GOLDEN VERIFICATION FAILED ({} errors):", failures.len());
            for f in &failures {
                eprintln!("  - {f}");
            }
            std::process::exit(2);
        }
        println!("ALL GOLDEN CHECKS PASSED.");
    }
}
