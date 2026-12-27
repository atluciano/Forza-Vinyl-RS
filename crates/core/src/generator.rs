//! Geometrize-style optimizer: rebuilds an image with opaque native Forza
//! shapes, back-to-front.
//!
//! Each layer runs a randomized search (many candidate shapes scored in
//! parallel) followed by a short local refinement of the best candidate. The
//! scoring is exact for the current canvas: for a candidate mask we compute the
//! optimal colour in closed form (mean of the target over the mask) and the
//! resulting squared-error gain. On the GPU path the random batch is scored by
//! a wgpu compute shader (see `gpu.rs`); refinement always runs on the CPU.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use image::RgbaImage;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gpu::{GpuContext, GpuScorer};
use crate::model::{normalize_rotation, BackgroundMode, ShapeKind, ShapeLayer, HALF_CANVAS, NATIVE_SIZE};
use crate::shapes::{contains_local, world_aabb};
use crate::target::TargetCanvas;

/// Extra energy charged per transparent pixel painted by a shape (transparent
/// background mode only). Keeps shapes inside the alpha silhouette.
pub const DEFAULT_SPILL_COST: f32 = 3.0 * 255.0 * 255.0 * 3.0;

/// Maximum number of layers accepted by the app / presets (Forza Horizon 6
/// vinyl group budget).
pub const MAX_SHAPES: usize = 3000;

/// Generation quality preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    Draft,
    Balanced,
    High,
}

impl QualityPreset {
    pub const ALL: [QualityPreset; 3] = [QualityPreset::Draft, QualityPreset::Balanced, QualityPreset::High];

    pub fn label_pt(self) -> &'static str {
        match self {
            QualityPreset::Draft => "Rascunho (rápido)",
            QualityPreset::Balanced => "Equilibrado",
            QualityPreset::High => "Alta qualidade (lento)",
        }
    }

    pub fn params(self) -> PresetParams {
        match self {
            QualityPreset::Draft => PresetParams {
                work_res: 160,
                candidates: 140,
                refine_rounds: 1,
                refine_trials: 12,
                gpu_batch: 512,
            },
            QualityPreset::Balanced => PresetParams {
                work_res: 256,
                candidates: 260,
                refine_rounds: 2,
                refine_trials: 16,
                gpu_batch: 1536,
            },
            QualityPreset::High => PresetParams {
                work_res: 352,
                candidates: 420,
                refine_rounds: 3,
                refine_trials: 22,
                gpu_batch: 3072,
            },
        }
    }
}

/// Numeric parameters derived from a [`QualityPreset`].
#[derive(Debug, Clone, Copy)]
pub struct PresetParams {
    /// Working resolution of the optimizer (square).
    pub work_res: u32,
    /// Random candidates per layer on the CPU path.
    pub candidates: u32,
    /// Local refinement rounds around the best candidate.
    pub refine_rounds: u32,
    /// Mutations evaluated per refinement round.
    pub refine_trials: u32,
    /// Random candidates per layer on the GPU path.
    pub gpu_batch: u32,
}

/// Which native primitives the optimizer may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapeSelection {
    pub square: bool,
    pub circle: bool,
    pub triangle: bool,
    pub right_triangle: bool,
}

impl Default for ShapeSelection {
    fn default() -> Self {
        Self::all()
    }
}

impl ShapeSelection {
    pub fn all() -> Self {
        Self {
            square: true,
            circle: true,
            triangle: true,
            right_triangle: true,
        }
    }

    pub fn is_enabled(&self, kind: ShapeKind) -> bool {
        match kind {
            ShapeKind::Square => self.square,
            ShapeKind::Circle => self.circle,
            ShapeKind::Triangle => self.triangle,
            ShapeKind::RightTriangle => self.right_triangle,
        }
    }

    pub fn set(&mut self, kind: ShapeKind, enabled: bool) {
        match kind {
            ShapeKind::Square => self.square = enabled,
            ShapeKind::Circle => self.circle = enabled,
            ShapeKind::Triangle => self.triangle = enabled,
            ShapeKind::RightTriangle => self.right_triangle = enabled,
        }
    }

    pub fn any(&self) -> bool {
        self.square || self.circle || self.triangle || self.right_triangle
    }

    /// Bitmask for the GPU path (bit 0 square, 1 circle, 2 triangle, 3 right triangle).
    pub fn mask(&self) -> u32 {
        (self.square as u32) | ((self.circle as u32) << 1) | ((self.triangle as u32) << 2) | ((self.right_triangle as u32) << 3)
    }
}

/// User-facing generation settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub shape_count: usize,
    pub seed: u64,
    pub preset: QualityPreset,
    pub enabled: ShapeSelection,
    pub background: BackgroundMode,
    /// Try to use the wgpu compute backend for the random candidate batch.
    pub use_gpu: bool,
}

impl GenerationConfig {
    pub fn new(background: BackgroundMode) -> Self {
        Self {
            shape_count: 1500,
            seed: 42,
            preset: QualityPreset::Balanced,
            enabled: ShapeSelection::all(),
            background,
            use_gpu: true,
        }
    }

    pub fn effective_shape_count(&self) -> usize {
        self.shape_count.clamp(1, MAX_SHAPES)
    }
}

/// Kind of candidate to evaluate (no colour: the optimal colour is computed
/// analytically by the scorer).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub kind: ShapeKind,
    pub x: f32,
    pub y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    /// Degrees, CCW.
    pub rotation: f32,
}

impl Candidate {
    pub fn to_layer(self, color: [u8; 3]) -> ShapeLayer {
        ShapeLayer {
            kind: self.kind,
            x: self.x,
            y: self.y,
            scale_x: self.scale_x,
            scale_y: self.scale_y,
            rotation: normalize_rotation(self.rotation),
            skew: 0.0,
            color,
        }
    }

    fn as_layer(self) -> ShapeLayer {
        ShapeLayer {
            kind: self.kind,
            x: self.x,
            y: self.y,
            scale_x: self.scale_x,
            scale_y: self.scale_y,
            rotation: self.rotation,
            skew: 0.0,
            color: [0, 0, 0],
        }
    }
}

/// Result of scoring a candidate against the current canvas.
#[derive(Debug, Clone, Copy, Default)]
pub struct CandidateScore {
    /// Reduction of total energy if this shape were applied (higher is better).
    pub gain: f32,
    /// Optimal colour, rounded to 8-bit RGB.
    pub color: [u8; 3],
    /// Optimal colour as float mean.
    pub mean: [f32; 3],
    /// Number of paintable pixels covered.
    pub covered: u32,
    /// Number of transparent pixels that would be painted.
    pub spill: u32,
}

impl CandidateScore {
    fn invalid(spill: u32) -> Self {
        Self {
            gain: f32::NEG_INFINITY,
            color: [0, 0, 0],
            mean: [0.0, 0.0, 0.0],
            covered: 0,
            spill,
        }
    }
}

/// Mutable optimizer state at working resolution (shared with `gpu.rs`).
pub(crate) struct CanvasState {
    /// Current canvas RGB (0..255 as f32) per pixel.
    pub canvas: Vec<[f32; 3]>,
    /// Painted flag per pixel (used for spill accounting in transparent mode).
    pub painted: Vec<bool>,
    /// Current squared error per pixel (plus spill cost on painted transparent pixels).
    pub err: Vec<f32>,
    /// Sum of `err` over all pixels.
    pub energy: f64,
    pub opaque_count: u32,
    pub spill_cost: f32,
}

impl CanvasState {
    pub fn new(target: &TargetCanvas) -> Self {
        let n = target.len();
        let spill_cost = DEFAULT_SPILL_COST;
        match target.background {
            BackgroundMode::Solid(bg) => {
                let bgf = [bg[0] as f32, bg[1] as f32, bg[2] as f32];
                let mut err = vec![0.0f32; n];
                let mut energy = 0.0f64;
                for i in 0..n {
                    let t = target.target_rgb[i];
                    let dr = bgf[0] - t[0];
                    let dg = bgf[1] - t[1];
                    let db = bgf[2] - t[2];
                    let e = dr * dr + dg * dg + db * db;
                    err[i] = e;
                    energy += e as f64;
                }
                Self {
                    canvas: vec![bgf; n],
                    painted: vec![true; n],
                    err,
                    energy,
                    opaque_count: n as u32,
                    spill_cost,
                }
            }
            BackgroundMode::Transparent => {
                let mut err = vec![0.0f32; n];
                let mut energy = 0.0f64;
                for i in 0..n {
                    if target.opaque[i] {
                        let e = target.target_t2[i];
                        err[i] = e;
                        energy += e as f64;
                    }
                }
                Self {
                    canvas: vec![[0.0; 3]; n],
                    painted: vec![false; n],
                    err,
                    energy,
                    opaque_count: target.opaque_count,
                    spill_cost,
                }
            }
        }
    }

    /// RMSE in 0..255 units over the paintable pixels (average over RGB channels).
    pub fn rmse(&self) -> f32 {
        if self.opaque_count == 0 {
            return 0.0;
        }
        ((self.energy.max(0.0)) / (3.0 * self.opaque_count as f64)).sqrt() as f32
    }
}

/// Progress report emitted while generating (throttled).
#[derive(Clone)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
    pub rmse: f32,
    pub elapsed_ms: u64,
    /// Working-resolution snapshot (RGBA8, `work_res x work_res`), useful for a
    /// live preview.
    pub snapshot: Arc<Vec<u8>>,
    pub work_res: u32,
}

/// Result of a generation run.
#[derive(Clone)]
pub struct GenerationOutcome {
    /// Layers back-to-front.
    pub layers: Vec<ShapeLayer>,
    pub rmse: f32,
    pub elapsed_ms: u64,
    pub cancelled: bool,
    /// True if the run produced the requested number of layers without stopping early.
    pub completed: bool,
    pub shape_count_requested: usize,
    pub work_res: u32,
    pub backend_used: String,
    pub gpu_error: Option<String>,
}

/// Alias kept for API symmetry with `BackendPreference` in the CLI/GUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendPreference {
    Auto,
    Cpu,
    Gpu,
}

/// Runs the optimizer on `source` and returns the generated layers.
///
/// * `gpu` – optional wgpu context (shared with egui when running in the GUI).
/// * `cancel` – checked at every layer boundary; partial results are returned.
/// * `on_progress` – called from the calling thread, throttled to ~15 Hz.
pub fn generate(
    source: &RgbaImage,
    config: &GenerationConfig,
    gpu: Option<&GpuContext>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(Progress),
) -> GenerationOutcome {
    let params = config.preset.params();
    let target = TargetCanvas::from_source(source, params.work_res, config.background);
    run_generation(&target, config, gpu, cancel, on_progress)
}

fn run_generation(
    target: &TargetCanvas,
    config: &GenerationConfig,
    gpu: Option<&GpuContext>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(Progress),
) -> GenerationOutcome {
    let start = Instant::now();
    let params = config.preset.params();
    let total = config.effective_shape_count();

    let mut enabled: Vec<ShapeKind> = ShapeKind::ALL
        .iter()
        .copied()
        .filter(|k| config.enabled.is_enabled(*k))
        .collect();
    if enabled.is_empty() {
        enabled = ShapeKind::ALL.to_vec();
    }

    let mut state = CanvasState::new(target);
    let mut layers: Vec<ShapeLayer> = Vec::with_capacity(total);
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut sampler = Sampler::new(target, enabled.clone());

    let mut gpu_error: Option<String> = None;
    let mut gpu_scorer: Option<GpuScorer> = None;
    let mut gpu_used = false;
    if config.use_gpu {
        match gpu {
            Some(ctx) => match GpuScorer::new(&ctx.device, &ctx.queue, target, &state) {
                Ok(scorer) => gpu_scorer = Some(scorer),
                Err(err) => gpu_error = Some(err),
            },
            None => gpu_error = Some("nenhum dispositivo GPU foi inicializado".to_string()),
        }
    }

    let mut cancelled = false;
    let mut last_report = Instant::now() - Duration::from_secs(1);

    for layer_idx in 0..total {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }

        sampler.rebuild(&state);

        // 1) Random candidate batch (scored by the GPU when available).
        let batch_n = if gpu_scorer.is_some() {
            params.gpu_batch.max(1) as usize
        } else {
            params.candidates.max(1) as usize
        };
        let mut cands: Vec<Candidate> = (0..batch_n)
            .map(|_| sampler.random_candidate(&mut rng, layer_idx, total))
            .collect();
        if layer_idx == 0 && !target.background.is_transparent() {
            // Deterministic full-canvas seed for solid backgrounds.
            cands.push(Candidate {
                kind: ShapeKind::Square,
                x: 0.0,
                y: 0.0,
                scale_x: 2.0,
                scale_y: 2.0,
                rotation: 0.0,
            });
        }

        let scores: Vec<CandidateScore> = if let Some(scorer) = gpu_scorer.as_mut() {
            match scorer.score_batch(&cands) {
                Ok(s) if s.len() == cands.len() => {
                    gpu_used = true;
                    s
                }
                Ok(_) => {
                    gpu_error = Some("resposta inesperada da GPU".to_string());
                    gpu_scorer = None;
                    score_batch_cpu(target, &state, &cands)
                }
                Err(err) => {
                    gpu_error = Some(err);
                    gpu_scorer = None;
                    score_batch_cpu(target, &state, &cands)
                }
            }
        } else {
            score_batch_cpu(target, &state, &cands)
        };

        let Some(best_idx) = best_index(&scores) else {
            break;
        };
        let mut best_cand = cands[best_idx];
        let mut best_score = scores[best_idx];
        if !(best_score.gain > 0.0) {
            break;
        }

        // 2) Local refinement on the CPU.
        for round in 0..params.refine_rounds {
            let mutants: Vec<Candidate> = (0..params.refine_trials.max(1))
                .map(|_| mutate_candidate(&mut rng, &best_cand, round, params.refine_rounds, target.px_size))
                .collect();
            let m_scores: Vec<CandidateScore> = mutants
                .par_iter()
                .map(|c| score_candidate_cpu(target, &state, c))
                .collect();
            if let Some(mi) = best_index(&m_scores) {
                if m_scores[mi].gain > best_score.gain + 1e-3 {
                    best_cand = mutants[mi];
                    best_score = m_scores[mi];
                }
            }
        }
        // 3) Apply the winner to the canvas and push the layer.
        let layer = ShapeLayer {
            kind: best_cand.kind,
            x: best_cand.x,
            y: best_cand.y,
            scale_x: best_cand.scale_x,
            scale_y: best_cand.scale_y,
            rotation: normalize_rotation(best_cand.rotation),
            skew: 0.0,
            color: best_score.color,
        };
        let applied = apply_candidate(target, &mut state, &best_cand, best_score.color);
        layers.push(layer);

        // 4) Keep the GPU copy of the canvas in sync (only the touched region).
        if let Some(bbox) = applied {
            if let Some(scorer) = gpu_scorer.as_mut() {
                if let Err(err) = scorer.sync_region(target, &state, bbox.0, bbox.1, bbox.2, bbox.3) {
                    gpu_error = Some(err);
                    gpu_scorer = None;
                }
            }
        }

        // 5) Throttled progress report.
        let done = layers.len();
        let now = Instant::now();
        if done == 1 || done == total || now.duration_since(last_report).as_millis() >= 60 {
            last_report = now;
            let snapshot = Arc::new(build_snapshot(target, &state));
            on_progress(Progress {
                done,
                total,
                rmse: state.rmse(),
                elapsed_ms: now.duration_since(start).as_millis() as u64,
                snapshot,
                work_res: target.width,
            });
        }
    }

    let elapsed_ms = start.elapsed().as_millis() as u64;
    let rmse = state.rmse();
    let completed = !cancelled && layers.len() >= total;

    let backend_used = if gpu_used && gpu_error.is_none() {
        format!("GPU (wgpu): {}", gpu.map(|g| g.adapter_name.as_str()).unwrap_or("desconhecida"))
    } else if gpu_used {
        format!(
            "GPU (wgpu) + CPU — fallback após erro: {}",
            gpu_error.as_deref().unwrap_or("desconhecido")
        )
    } else if config.use_gpu {
        format!(
            "CPU (rayon) — GPU indisponível: {}",
            gpu_error.as_deref().unwrap_or("motivo desconhecido")
        )
    } else {
        "CPU (rayon)".to_string()
    };

    GenerationOutcome {
        layers,
        rmse,
        elapsed_ms,
        cancelled,
        completed,
        shape_count_requested: total,
        work_res: target.width,
        backend_used,
        gpu_error,
    }
}

fn score_batch_cpu(target: &TargetCanvas, state: &CanvasState, cands: &[Candidate]) -> Vec<CandidateScore> {
    cands.par_iter().map(|c| score_candidate_cpu(target, state, c)).collect()
}

/// Index of the best positive-gain candidate (ties keep the earliest one).
fn best_index(scores: &[CandidateScore]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, s) in scores.iter().enumerate() {
        if s.covered == 0 || !s.gain.is_finite() || !(s.gain > 0.0) {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) if s.gain > scores[b].gain => best = Some(i),
            _ => {}
        }
    }
    best
}

/// Scores one candidate on the CPU (parallel-safe: only reads target/state).
pub(crate) fn score_candidate_cpu(target: &TargetCanvas, state: &CanvasState, c: &Candidate) -> CandidateScore {
    if c.scale_x <= 0.0 || c.scale_y <= 0.0 || !c.scale_x.is_finite() || !c.scale_y.is_finite() {
        return CandidateScore::invalid(0);
    }

    let layer = c.as_layer();
    let (min_x, min_y, max_x, max_y) = world_aabb(&layer);
    let px = target.px_size;
    let w = target.width as i32;
    let h = target.height as i32;
    let x0 = (((min_x + HALF_CANVAS) / px).floor() as i32).max(0);
    let x1 = (((max_x + HALF_CANVAS) / px).ceil() as i32).min(w);
    let y0 = (((HALF_CANVAS - max_y) / px).floor() as i32).max(0);
    let y1 = (((HALF_CANVAS - min_y) / px).ceil() as i32).min(h);
    if x0 >= x1 || y0 >= y1 {
        return CandidateScore::invalid(0);
    }

    let (sin, cos) = c.rotation.to_radians().sin_cos();
    let inv_sx = 1.0 / c.scale_x;
    let inv_sy = 1.0 / c.scale_y;

    let wx0 = -HALF_CANVAS + (x0 as f32 + 0.5) * px;
    let wy0 = HALF_CANVAS - (y0 as f32 + 0.5) * px;
    let dx0 = wx0 - c.x;

    // Local coordinates advance linearly with x inside a row (skew is 0 here).
    let dlx_dx = cos * px * inv_sx;
    let dly_dx = -sin * px * inv_sy;

    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut sum_t2 = 0.0f64;
    let mut err_before = 0.0f64;
    let mut spill = 0u32;
    let mut covered = 0u32;

    let kind = c.kind;
    let width = target.width as usize;

    for py in y0..y1 {
        let wy = wy0 - (py - y0) as f32 * px;
        let dy = wy - c.y;
        let mut lx = (cos * dx0 + sin * dy) * inv_sx;
        let mut ly = (-sin * dx0 + cos * dy) * inv_sy;
        let row = py as usize * width;
        for px_i in x0..x1 {
            if contains_local(kind, lx, ly) {
                let i = row + px_i as usize;
                if target.opaque[i] {
                    let t = target.target_rgb[i];
                    sum_r += t[0] as f64;
                    sum_g += t[1] as f64;
                    sum_b += t[2] as f64;
                    sum_t2 += target.target_t2[i] as f64;
                    err_before += state.err[i] as f64;
                    covered += 1;
                } else if !state.painted[i] {
                    spill += 1;
                }
            }
            lx += dlx_dx;
            ly += dly_dx;
        }
    }

    if covered == 0 {
        return CandidateScore::invalid(spill);
    }

    let n = covered as f64;
    let mean_r = sum_r / n;
    let mean_g = sum_g / n;
    let mean_b = sum_b / n;
    let after = sum_t2 - (sum_r * sum_r + sum_g * sum_g + sum_b * sum_b) / n;
    let gain = err_before - after - spill as f64 * state.spill_cost as f64;
    CandidateScore {
        gain: gain as f32,
        color: [
            mean_r.round().clamp(0.0, 255.0) as u8,
            mean_g.round().clamp(0.0, 255.0) as u8,
            mean_b.round().clamp(0.0, 255.0) as u8,
        ],
        mean: [mean_r as f32, mean_g as f32, mean_b as f32],
        covered,
        spill,
    }
}

/// Applies the candidate to the canvas. Returns the touched pixel rectangle
/// `(x0, y0, x1, y1)` with exclusive upper bounds, or `None` if nothing changed.
pub(crate) fn apply_candidate(
    target: &TargetCanvas,
    state: &mut CanvasState,
    c: &Candidate,
    color: [u8; 3],
) -> Option<(u32, u32, u32, u32)> {
    if c.scale_x <= 0.0 || c.scale_y <= 0.0 || !c.scale_x.is_finite() || !c.scale_y.is_finite() {
        return None;
    }
    let layer = c.as_layer();
    let (min_x, min_y, max_x, max_y) = world_aabb(&layer);
    let px = target.px_size;
    let w = target.width as i32;
    let h = target.height as i32;
    let x0 = (((min_x + HALF_CANVAS) / px).floor() as i32).max(0);
    let x1 = (((max_x + HALF_CANVAS) / px).ceil() as i32).min(w);
    let y0 = (((HALF_CANVAS - max_y) / px).floor() as i32).max(0);
    let y1 = (((HALF_CANVAS - min_y) / px).ceil() as i32).min(h);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }

    let (sin, cos) = c.rotation.to_radians().sin_cos();
    let inv_sx = 1.0 / c.scale_x;
    let inv_sy = 1.0 / c.scale_y;
    let dlx_dx = cos * px * inv_sx;
    let dly_dx = -sin * px * inv_sy;
    let wx0 = -HALF_CANVAS + (x0 as f32 + 0.5) * px;
    let wy0 = HALF_CANVAS - (y0 as f32 + 0.5) * px;

    let new_rgb = [color[0] as f32, color[1] as f32, color[2] as f32];
    let width = target.width as usize;
    let kind = c.kind;

    let mut touched: Option<(u32, u32, u32, u32)> = None;
    let mut energy = state.energy;

    for py in y0..y1 {
        let wy = wy0 - (py - y0) as f32 * px;
        let dy = wy - c.y;
        let mut lx = (cos * (wx0 - c.x) + sin * dy) * inv_sx;
        let mut ly = (-sin * (wx0 - c.x) + cos * dy) * inv_sy;
        let row = py as usize * width;
        for px_i in x0..x1 {
            if contains_local(kind, lx, ly) {
                let i = row + px_i as usize;
                let old_err = state.err[i] as f64;
                let changed;
                if target.opaque[i] {
                    let t = target.target_rgb[i];
                    let dr = t[0] - new_rgb[0];
                    let dg = t[1] - new_rgb[1];
                    let db = t[2] - new_rgb[2];
                    let new_err = dr * dr + dg * dg + db * db;
                    state.canvas[i] = new_rgb;
                    state.err[i] = new_err;
                    energy += new_err as f64 - old_err;
                    changed = true;
                } else if !state.painted[i] {
                    state.painted[i] = true;
                    state.canvas[i] = new_rgb;
                    let new_err = state.spill_cost;
                    state.err[i] = new_err;
                    energy += new_err as f64 - old_err;
                    changed = true;
                } else {
                    changed = false;
                }
                if changed {
                    let ux = px_i as u32;
                    let uy = py as u32;
                    touched = Some(match touched {
                        None => (ux, uy, ux + 1, uy + 1),
                        Some((a, b, c2, d)) => (a.min(ux), b.min(uy), c2.max(ux + 1), d.max(uy + 1)),
                    });
                }
            }
            lx += dlx_dx;
            ly += dly_dx;
        }
    }
    state.energy = energy;
    touched
}

/// Live preview snapshot from the optimizer state (RGBA8, straight alpha).
pub(crate) fn build_snapshot(target: &TargetCanvas, state: &CanvasState) -> Vec<u8> {
    let n = target.len();
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        if target.opaque[i] || state.painted[i] {
            let c = state.canvas[i];
            let o = i * 4;
            out[o] = c[0].round().clamp(0.0, 255.0) as u8;
            out[o + 1] = c[1].round().clamp(0.0, 255.0) as u8;
            out[o + 2] = c[2].round().clamp(0.0, 255.0) as u8;
            out[o + 3] = 255;
        }
    }
    out
}

/// Candidate sampler with error-weighted pixel selection.
struct Sampler<'a> {
    target: &'a TargetCanvas,
    enabled: Vec<ShapeKind>,
    weights: [f32; 4],
    cum_err: Vec<f64>,
    total_err: f64,
    paintable: Vec<u32>,
}

impl<'a> Sampler<'a> {
    fn new(target: &'a TargetCanvas, enabled: Vec<ShapeKind>) -> Self {
        let base = [0.28f32, 0.34, 0.24, 0.14];
        let mut weights = [0.0f32; 4];
        for k in &enabled {
            weights[k.gpu_code() as usize] = base[k.gpu_code() as usize];
        }
        let paintable = (0..target.len() as u32).filter(|&i| target.opaque[i as usize]).collect();
        Self {
            target,
            enabled,
            weights,
            cum_err: vec![0.0; target.len()],
            total_err: 0.0,
            paintable,
        }
    }

    fn rebuild(&mut self, state: &CanvasState) {
        let mut running = 0.0f64;
        for i in 0..self.cum_err.len() {
            if self.target.opaque[i] {
                let e = state.err[i];
                if e > 0.0 && e.is_finite() {
                    running += e as f64;
                }
            }
            self.cum_err[i] = running;
        }
        self.total_err = running;
    }

    fn pick_kind(&self, rng: &mut ChaCha8Rng) -> ShapeKind {
        let total: f32 = self.enabled.iter().map(|k| self.weights[k.gpu_code() as usize]).sum();
        if total <= 0.0 {
            return self.enabled[0];
        }
        let mut u = rng.gen::<f32>() * total;
        for k in &self.enabled {
            let w = self.weights[k.gpu_code() as usize];
            if u <= w {
                return *k;
            }
            u -= w;
        }
        *self.enabled.last().unwrap()
    }

    fn sample_weighted_index(&self, rng: &mut ChaCha8Rng) -> Option<usize> {
        if self.total_err <= 0.0 || self.paintable.is_empty() {
            return None;
        }
        let u = rng.gen::<f64>() * self.total_err;
        let idx = self.cum_err.partition_point(|&v| v <= u).min(self.cum_err.len() - 1);
        Some(idx)
    }

    fn uniform_paintable_index(&self, rng: &mut ChaCha8Rng) -> Option<usize> {
        if self.paintable.is_empty() {
            return None;
        }
        Some(self.paintable[rng.gen_range(0..self.paintable.len())] as usize)
    }

    fn random_candidate(&mut self, rng: &mut ChaCha8Rng, layer: usize, total: usize) -> Candidate {
        let target = self.target;
        let kind = self.pick_kind(rng);
        let px = target.px_size;

        // Centre: mostly error-weighted, sometimes uniform over the silhouette.
        let idx = if rng.gen::<f32>() < 0.78 {
            self.sample_weighted_index(rng)
                .or_else(|| self.uniform_paintable_index(rng))
                .unwrap_or(0)
        } else {
            self.uniform_paintable_index(rng).unwrap_or(0)
        };
        let pxi = idx as u32 % target.width;
        let pyi = idx as u32 / target.width;
        let (wx, wy) = target.pixel_center_world(pxi, pyi);
        let jitter = if rng.gen::<f32>() < 0.78 { 1.6 * px } else { 0.2 * px };
        let cx = (wx + (rng.gen::<f32>() - 0.5) * jitter).clamp(-HALF_CANVAS, HALF_CANVAS);
        let cy = (wy + (rng.gen::<f32>() - 0.5) * jitter).clamp(-HALF_CANVAS, HALF_CANVAS);

        // Characteristic size: larger early, smaller as the image converges.
        let p = if total > 1 { layer as f32 / (total - 1) as f32 } else { 0.0 };
        let ramp = p.powf(0.65);
        let mut r_max = 110.0 + (9.0 - 110.0) * ramp;
        if rng.gen::<f32>() < 0.12 {
            r_max = 110.0;
        }
        let h_min = 2.0f32;
        let half_long = (h_min.ln() + rng.gen::<f32>() * (r_max.ln() - h_min.ln())).exp();
        let long = 2.0 * half_long;
        let aspect = if rng.gen::<f32>() < 0.6 {
            1.0 + rng.gen::<f32>() * 0.3
        } else {
            1.0 + rng.gen::<f32>() * 1.2
        };
        let short = long / aspect;
        let (width, height) = if rng.gen::<bool>() { (short, long) } else { (long, short) };

        let rotation = if kind == ShapeKind::Square && rng.gen::<f32>() < 0.25 {
            (rng.gen_range(0..4) as f32) * 90.0 + (rng.gen::<f32>() - 0.5) * 4.0
        } else {
            rng.gen::<f32>() * 360.0
        };

        Candidate {
            kind,
            x: cx,
            y: cy,
            scale_x: width / NATIVE_SIZE,
            scale_y: height / NATIVE_SIZE,
            rotation,
        }
    }
}

/// Small local perturbation of the current best candidate.
fn mutate_candidate(rng: &mut ChaCha8Rng, base: &Candidate, round: u32, rounds: u32, px_size: f32) -> Candidate {
    let t = if rounds > 1 { round as f32 / (rounds - 1) as f32 } else { 0.0 };
    let factor = 1.0 - 0.55 * t; // 1.0 -> 0.45 over the rounds
    let mut c = *base;

    let pos = 2.0 * px_size * factor * (0.6 + rng.gen::<f32>() * 0.8);
    if rng.gen::<f32>() < 0.9 {
        c.x = (c.x + (rng.gen::<f32>() * 2.0 - 1.0) * pos).clamp(-HALF_CANVAS - 16.0, HALF_CANVAS + 16.0);
    }
    if rng.gen::<f32>() < 0.9 {
        c.y = (c.y + (rng.gen::<f32>() * 2.0 - 1.0) * pos).clamp(-HALF_CANVAS - 16.0, HALF_CANVAS + 16.0);
    }
    if rng.gen::<f32>() < 0.9 {
        let delta = (rng.gen::<f32>() * 2.0 - 1.0) * 0.13 * factor;
        c.scale_x = (c.scale_x * delta.exp()).clamp(0.006, 4.0);
    }
    if rng.gen::<f32>() < 0.9 {
        let delta = (rng.gen::<f32>() * 2.0 - 1.0) * 0.13 * factor;
        c.scale_y = (c.scale_y * delta.exp()).clamp(0.006, 4.0);
    }
    if rng.gen::<f32>() < 0.8 {
        c.rotation = normalize_rotation(c.rotation + (rng.gen::<f32>() * 2.0 - 1.0) * 9.0 * factor);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn synthetic_image(w: u32, h: u32) -> RgbaImage {
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let r = (255.0 * fx).round() as u8;
                let g = (255.0 * fy).round() as u8;
                let b = (255.0 * (1.0 - fx * fy)).round() as u8;
                let dx = fx - 0.5;
                let dy = fy - 0.5;
                let a = if dx * dx + dy * dy < 0.16 { 255 } else { 0 };
                img.put_pixel(x, y, Rgba([r, g, b, a]));
            }
        }
        img
    }

    fn draft_config(background: BackgroundMode) -> GenerationConfig {
        GenerationConfig {
            shape_count: 24,
            seed: 7,
            preset: QualityPreset::Draft,
            enabled: ShapeSelection::all(),
            background,
            use_gpu: false,
        }
    }

    fn run(source: &RgbaImage, config: &GenerationConfig) -> GenerationOutcome {
        let cancel = AtomicBool::new(false);
        generate(source, config, None, &cancel, &mut |_| {})
    }

    #[test]
    fn generates_valid_layers_and_reduces_error_solid() {
        let img = synthetic_image(64, 64);
        let config = draft_config(BackgroundMode::Solid([20, 20, 20]));
        let out = run(&img, &config);
        assert!(!out.cancelled);
        assert!(out.layers.len() >= 10, "only {} layers", out.layers.len());
        assert!(out.layers.len() <= 24);
        for l in &out.layers {
            assert!(l.x.is_finite() && l.y.is_finite());
            assert!(l.scale_x > 0.0 && l.scale_y > 0.0);
            assert!(l.rotation >= 0.0 && l.rotation < 360.0);
        }
        let target = TargetCanvas::from_source(&img, config.preset.params().work_res, config.background);
        let state = CanvasState::new(&target);
        assert!(out.rmse < state.rmse(), "rmse {} should improve over initial {}", out.rmse, state.rmse());
        assert!(out.backend_used.starts_with("CPU"));
    }

    #[test]
    fn generates_valid_layers_transparent() {
        let img = synthetic_image(64, 64);
        let config = draft_config(BackgroundMode::Transparent);
        let out = run(&img, &config);
        assert!(!out.cancelled);
        assert!(out.layers.len() >= 8, "only {} layers", out.layers.len());
        assert!(out.rmse < 120.0, "rmse too high: {}", out.rmse);
        // Shapes should nearly never cross into the transparent region: the
        // resulting layers must look like a disc (no opaque pixels far outside).
        let preview = crate::raster::render_layers(&out.layers, 64, BackgroundMode::Transparent);
        // Corner pixels of the canvas are transparent in the source, so they
        // must stay (almost) transparent in the generated group.
        assert!(preview.get_pixel(2, 2)[3] < 64, "corner painted: {:?}", preview.get_pixel(2, 2));
        // Centre is painted.
        assert!(preview.get_pixel(32, 32)[3] > 200);
    }

    #[test]
    fn same_seed_gives_identical_layers() {
        let img = synthetic_image(48, 48);
        let config = draft_config(BackgroundMode::Solid([0, 0, 0]));
        let a = run(&img, &config);
        let b = run(&img, &config);
        assert_eq!(a.layers.len(), b.layers.len());
        assert_eq!(a.layers, b.layers);
    }

    #[test]
    fn cancellation_before_start_returns_nothing() {
        let img = synthetic_image(48, 48);
        let config = draft_config(BackgroundMode::Solid([0, 0, 0]));
        let cancel = AtomicBool::new(true);
        let out = generate(&img, &config, None, &cancel, &mut |_| {});
        assert!(out.cancelled);
        assert!(out.layers.is_empty());
        assert!(!out.completed);
    }

    #[test]
    fn single_shape_selection_is_respected() {
        let img = synthetic_image(48, 48);
        let mut config = draft_config(BackgroundMode::Solid([0, 0, 0]));
        config.shape_count = 12;
        config.enabled = ShapeSelection {
            square: false,
            circle: true,
            triangle: false,
            right_triangle: false,
        };
        let out = run(&img, &config);
        assert!(!out.layers.is_empty());
        assert!(out.layers.iter().all(|l| l.kind == ShapeKind::Circle));
    }

    #[test]
    fn progress_is_reported_and_ends_at_total_or_early_stop() {
        let img = synthetic_image(48, 48);
        let config = draft_config(BackgroundMode::Solid([0, 0, 0]));
        let cancel = AtomicBool::new(false);
        let mut reports = Vec::new();
        let out = generate(&img, &config, None, &cancel, &mut |p| reports.push((p.done, p.rmse, p.snapshot.len())));
        assert!(!reports.is_empty());
        let last = reports.last().unwrap();
        assert_eq!(last.0, out.layers.len());
        assert_eq!(last.2, (out.work_res * out.work_res * 4) as usize);
    }
}
