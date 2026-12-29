//! Geometrize-style optimizer: rebuilds an image with opaque native Forza
//! shapes, back-to-front.
//!
//! Each layer runs a randomized search (many candidate shapes scored in
//! parallel) followed by a short local refinement of the best candidate. The
//! scoring is exact for the current canvas and is **weighted**:
//!
//! * paintable pixels carry an importance weight (contours / line art weigh
//!   more than flat areas) so the shape budget goes to structure instead of
//!   mosaicking smooth regions;
//! * transparent pixels carry a per-pixel spill cost that shrinks near the
//!   anti-aliased silhouette, so shapes can still refine edges;
//! * if no random candidate improves the canvas, a **rescue phase** tries
//!   progressively smaller candidates around the highest-error pixels before
//!   giving up, which avoids premature stops on logos and text.
//!
//! On the GPU path the random batch is scored by a wgpu compute shader (see
//! `gpu.rs`); refinement and rescue always run on the CPU.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use image::RgbaImage;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub use crate::target::{DEFAULT_EDGE_EMPHASIS, DEFAULT_SPILL_COST};
use crate::gpu::{GpuContext, GpuScorer};
use crate::model::{normalize_rotation, BackgroundMode, ShapeKind, ShapeLayer, HALF_CANVAS, NATIVE_SIZE};
use crate::shapes::{contains_local, world_aabb};
use crate::target::TargetCanvas;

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
    Ultra,
}

impl QualityPreset {
    pub const ALL: [QualityPreset; 4] = [
        QualityPreset::Draft,
        QualityPreset::Balanced,
        QualityPreset::High,
        QualityPreset::Ultra,
    ];

    pub fn label_pt(self) -> &'static str {
        match self {
            QualityPreset::Draft => "Rascunho (rápido)",
            QualityPreset::Balanced => "Equilibrado",
            QualityPreset::High => "Alta qualidade (lento)",
            QualityPreset::Ultra => "Ultra 1024 (muito lento)",
        }
    }

    pub fn params(self) -> PresetParams {
        match self {
            QualityPreset::Draft => PresetParams {
                work_res: 192,
                candidates: 140,
                refine_rounds: 1,
                refine_trials: 12,
                gpu_batch: 512,
                rescue_rounds: 3,
                rescue_batch: 192,
                rescue_trials: 10,
            },
            QualityPreset::Balanced => PresetParams {
                work_res: 384,
                candidates: 200,
                refine_rounds: 2,
                refine_trials: 14,
                gpu_batch: 2048,
                rescue_rounds: 4,
                rescue_batch: 320,
                rescue_trials: 12,
            },
            QualityPreset::High => PresetParams {
                work_res: 512,
                candidates: 260,
                refine_rounds: 2,
                refine_trials: 16,
                gpu_batch: 4096,
                rescue_rounds: 4,
                rescue_batch: 448,
                rescue_trials: 14,
            },
            // 1024x1024 working grid: ~4x the pixels of High (roughly 4x slower),
            // enough to keep full source resolution for ~1000 px wide artwork.
            QualityPreset::Ultra => PresetParams {
                work_res: 1024,
                candidates: 260,
                refine_rounds: 2,
                refine_trials: 16,
                gpu_batch: 4096,
                rescue_rounds: 4,
                rescue_batch: 448,
                rescue_trials: 14,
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
    /// Rescue attempts when the main batch finds no improving shape.
    pub rescue_rounds: u32,
    /// Candidates per rescue attempt.
    pub rescue_batch: u32,
    /// Refinement mutations per rescue attempt.
    pub rescue_trials: u32,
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
    /// How much contours / line art outweigh flat areas (0 disables).
    #[serde(default = "default_edge_emphasis")]
    pub edge_emphasis: f32,
    /// Prefer circles/squares over triangles (smoother look, fewer facets).
    #[serde(default = "default_true")]
    pub smooth_bias: bool,
    /// Remove low-contribution layers after generation (fewer layers, same look).
    #[serde(default = "default_true")]
    pub compact: bool,
    /// Stop adding layers when the gain becomes marginal (very small).
    #[serde(default = "default_true")]
    pub auto_stop: bool,
    /// Inject structure-aware candidates derived from the target image.
    #[serde(default = "default_true")]
    pub structured: bool,
}

/// Auto-stop threshold: stop when a layer improves the weighted energy by less
/// than this fraction of the initial energy.
const AUTO_STOP_GAIN_RATIO: f64 = 1e-6;

/// Compaction: layers whose removal costs at most this fraction of the average
/// layer contribution are pruned (with a guard on the resulting RMSE).
const COMPACTION_RATIO: f32 = 0.10;

/// Summary of the post-generation compaction pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionStats {
    pub before_count: usize,
    pub after_count: usize,
    pub removed: usize,
    pub before_rmse: f32,
    pub after_rmse: f32,
}

fn default_edge_emphasis() -> f32 {
    DEFAULT_EDGE_EMPHASIS
}

fn default_true() -> bool {
    true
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
            edge_emphasis: DEFAULT_EDGE_EMPHASIS,
            smooth_bias: true,
            compact: true,
            auto_stop: true,
            structured: true,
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
    /// Reduction of weighted energy if this shape were applied (higher is better).
    pub gain: f32,
    /// Optimal colour, rounded to 8-bit RGB.
    pub color: [u8; 3],
    /// Optimal (weighted) colour as float mean.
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
    /// Current *weighted* squared error per pixel (optimizer error).
    pub err: Vec<f32>,
    /// Sum of `err` over all pixels (weighted).
    pub energy: f64,
    /// Sum of unweighted squared error over paintable pixels (for RMSE display).
    pub plain_energy: f64,
    pub opaque_count: u32,
}

impl CanvasState {
    pub fn new(target: &TargetCanvas) -> Self {
        let n = target.len();
        match target.background {
            BackgroundMode::Solid(bg) => {
                let bgf = [bg[0] as f32, bg[1] as f32, bg[2] as f32];
                let mut err = vec![0.0f32; n];
                let mut energy = 0.0f64;
                let mut plain_energy = 0.0f64;
                for i in 0..n {
                    let t = target.target_rgb[i];
                    let dr = bgf[0] - t[0];
                    let dg = bgf[1] - t[1];
                    let db = bgf[2] - t[2];
                    let plain = dr * dr + dg * dg + db * db;
                    let weighted = target.weight[i] * plain;
                    err[i] = weighted;
                    energy += weighted as f64;
                    plain_energy += plain as f64;
                }
                Self {
                    canvas: vec![bgf; n],
                    painted: vec![true; n],
                    err,
                    energy,
                    plain_energy,
                    opaque_count: n as u32,
                }
            }
            BackgroundMode::Transparent => {
                let mut err = vec![0.0f32; n];
                let mut energy = 0.0f64;
                let mut plain_energy = 0.0f64;
                for i in 0..n {
                    if target.opaque[i] {
                        let weighted = target.weight[i] * target.target_t2[i];
                        err[i] = weighted;
                        energy += weighted as f64;
                        plain_energy += target.target_t2[i] as f64;
                    }
                }
                Self {
                    canvas: vec![[0.0; 3]; n],
                    painted: vec![false; n],
                    err,
                    energy,
                    plain_energy,
                    opaque_count: target.opaque_count,
                }
            }
        }
    }

    /// Unweighted RMSE in 0..255 units over the paintable pixels.
    pub fn rmse(&self) -> f32 {
        if self.opaque_count == 0 {
            return 0.0;
        }
        ((self.plain_energy.max(0.0)) / (3.0 * self.opaque_count as f64)).sqrt() as f32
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
    /// Present when the compaction pass removed at least one layer.
    pub compaction: Option<CompactionStats>,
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
    let target = TargetCanvas::from_source(source, params.work_res, config.background, config.edge_emphasis);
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
    let initial_energy = state.energy.max(1e-9);
    let mut layers: Vec<ShapeLayer> = Vec::with_capacity(total);
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut sampler = Sampler::new(target, enabled.clone(), config.smooth_bias);
    // Structure-aware candidates derived from the target image (rectangles for
    // bars/blocks, ellipses for round shapes, triangles for slanted shapes).
    let structured: Vec<Candidate> = if config.structured {
        crate::structure::build_structured_candidates(target)
            .into_iter()
            .filter(|c| enabled.contains(&c.kind))
            .collect()
    } else {
        Vec::new()
    };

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

    'layers: for layer_idx in 0..total {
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
            // Deterministic full-canvas seed for solid backgrounds (only using
            // an enabled primitive: square if possible, otherwise circle).
            let seed_kind = if enabled.contains(&ShapeKind::Square) {
                Some(ShapeKind::Square)
            } else if enabled.contains(&ShapeKind::Circle) {
                Some(ShapeKind::Circle)
            } else {
                None
            };
            if let Some(kind) = seed_kind {
                cands.push(Candidate {
                    kind,
                    x: 0.0,
                    y: 0.0,
                    scale_x: 2.0,
                    scale_y: 2.0,
                    rotation: 0.0,
                });
            }
        }
        // Inject structure-aware candidates: the 48 largest every layer plus a
        // rotating window over the rest so every structured proposal is scored
        // periodically without bloating each batch.
        if !structured.is_empty() {
            let always = 48.min(structured.len());
            cands.extend_from_slice(&structured[..always]);
            let rest = structured.len() - always;
            if rest > 0 {
                let take = 48.min(rest);
                let start = layer_idx.wrapping_mul(37) % rest;
                for k in 0..take {
                    cands.push(structured[always + (start + k) % rest]);
                }
            }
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

        let mut best: Option<(Candidate, CandidateScore)> = best_index(&scores).map(|i| (cands[i], scores[i]));
        if let Some((cand, score)) = best {
            if !(score.gain > 0.0) {
                best = None;
            } else {
                // 2) Local refinement on the CPU.
                let (rc, rs) = refine_candidate(
                    &mut rng,
                    target,
                    &state,
                    cand,
                    score,
                    params.refine_rounds,
                    params.refine_trials,
                );
                best = Some((rc, rs));
            }
        }

        // 2b) Rescue phase: no random candidate improved the canvas. Try
        // progressively smaller candidates around high-error pixels before
        // giving up, so small details (text, outlines) still get refined.
        if best.is_none() {
            let caps = [22.0f32, 11.0, 5.5, 2.8, 1.8];
            for attempt in 0..params.rescue_rounds.max(1) {
                let r_cap = caps[(attempt as usize).min(caps.len() - 1)];
                let rcands: Vec<Candidate> = (0..params.rescue_batch.max(1) as usize)
                    .map(|_| sampler.rescue_candidate(&mut rng, r_cap))
                    .collect();
                let rscores = score_batch_cpu(target, &state, &rcands);
                if let Some(bi) = best_index(&rscores) {
                    let (rc, rs) = refine_candidate(
                        &mut rng,
                        target,
                        &state,
                        rcands[bi],
                        rscores[bi],
                        1,
                        params.rescue_trials,
                    );
                    best = Some((rc, rs));
                    break;
                }
            }
        }

        // 2c) Last resort: tiny shapes planted on the highest weighted-error
        // pixels (text strokes, contour notches, small details).
        if best.is_none() {
            let micro = sampler.micro_candidates(&state, 8);
            if !micro.is_empty() {
                let mscores = score_batch_cpu(target, &state, &micro);
                if let Some(bi) = best_index(&mscores) {
                    best = Some((micro[bi], mscores[bi]));
                }
            }
        }

        let Some((best_cand, best_score)) = best else {
            // Truly converged: nothing in the search space improves the canvas.
            break 'layers;
        };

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

        // 6) Marginal-gain auto stop: once an accepted layer contributes less
        // than a tiny fraction of the initial energy, further layers are noise.
        let gain = best_score.gain as f64;
        if config.auto_stop && layers.len() >= 24 && gain < AUTO_STOP_GAIN_RATIO * initial_energy {
            break;
        }
    }

    let elapsed_ms = start.elapsed().as_millis() as u64;
    let before_rmse = state.rmse();
    let completed = !cancelled && layers.len() >= total;

    // Post-generation compaction: drop the layers with the smallest visible
    // contribution (stacked/redundant shapes) while guarding the RMSE.
    let mut compaction: Option<CompactionStats> = None;
    let mut layers = layers;
    if config.compact && layers.len() >= 12 {
        let (compacted, stats) = compact_layers(target, &layers, COMPACTION_RATIO, 12);
        if stats.removed > 0 {
            layers = compacted;
            compaction = Some(stats);
        }
    }
    let rmse = compaction.as_ref().map(|c| c.after_rmse).unwrap_or(before_rmse);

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
        compaction,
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
///
/// Weighted closed form:
/// * `c = Σ w·T / Σ w` over the paintable pixels inside the mask;
/// * `after = Σ w·||T||² − ||Σ w·T||² / Σ w`;
/// * `gain = Σ weighted_err − after − Σ spill_cost` over unpainted transparent
///   pixels inside the mask.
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

    let mut sw = 0.0f64;
    let mut sw_r = 0.0f64;
    let mut sw_g = 0.0f64;
    let mut sw_b = 0.0f64;
    let mut sw_t2 = 0.0f64;
    let mut werr = 0.0f64;
    let mut spill_cost = 0.0f64;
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
                    let w = target.weight[i] as f64;
                    let t = target.target_rgb[i];
                    sw += w;
                    sw_r += w * t[0] as f64;
                    sw_g += w * t[1] as f64;
                    sw_b += w * t[2] as f64;
                    sw_t2 += w * target.target_t2[i] as f64;
                    werr += state.err[i] as f64;
                    covered += 1;
                } else if !state.painted[i] {
                    spill_cost += target.weight[i] as f64;
                    spill += 1;
                }
            }
            lx += dlx_dx;
            ly += dly_dx;
        }
    }

    if covered == 0 || sw <= 0.0 {
        return CandidateScore::invalid(spill);
    }

    let mean_r = sw_r / sw;
    let mean_g = sw_g / sw;
    let mean_b = sw_b / sw;
    let after = sw_t2 - (sw_r * sw_r + sw_g * sw_g + sw_b * sw_b) / sw;
    let gain = werr - after - spill_cost;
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
    let mut plain_energy = state.plain_energy;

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
                    let old_c = state.canvas[i];
                    let old_plain = (t[0] - old_c[0]).powi(2) + (t[1] - old_c[1]).powi(2) + (t[2] - old_c[2]).powi(2);
                    let dr = t[0] - new_rgb[0];
                    let dg = t[1] - new_rgb[1];
                    let db = t[2] - new_rgb[2];
                    let new_plain = dr * dr + dg * dg + db * db;
                    let new_err = target.weight[i] * new_plain;
                    state.canvas[i] = new_rgb;
                    state.err[i] = new_err;
                    energy += new_err as f64 - old_err;
                    plain_energy += new_plain as f64 - old_plain as f64;
                    changed = true;
                } else if !state.painted[i] {
                    state.painted[i] = true;
                    state.canvas[i] = new_rgb;
                    let new_err = target.weight[i];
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
    state.plain_energy = plain_energy;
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

/// Local refinement around a promising candidate (CPU, parallel mutations).
fn refine_candidate(
    rng: &mut ChaCha8Rng,
    target: &TargetCanvas,
    state: &CanvasState,
    base: Candidate,
    base_score: CandidateScore,
    rounds: u32,
    trials: u32,
) -> (Candidate, CandidateScore) {
    let mut best_cand = base;
    let mut best_score = base_score;
    for round in 0..rounds.max(1) {
        let mutants: Vec<Candidate> = (0..trials.max(1))
            .map(|_| mutate_candidate(rng, &best_cand, round, rounds.max(1), target.px_size))
            .collect();
        let m_scores: Vec<CandidateScore> = mutants
            .par_iter()
            .map(|c| score_candidate_cpu(target, state, c))
            .collect();
        if let Some(mi) = best_index(&m_scores) {
            if m_scores[mi].gain > best_score.gain + 1e-3 {
                best_cand = mutants[mi];
                best_score = m_scores[mi];
            }
        }
    }
    (best_cand, best_score)
}

/// Candidate sampler with weighted pixel selection.
struct Sampler<'a> {
    target: &'a TargetCanvas,
    enabled: Vec<ShapeKind>,
    weights: [f32; 4],
    cum_err: Vec<f64>,
    total_err: f64,
    paintable: Vec<u32>,
    /// Smallest half-extent (world units) a candidate can have.
    h_min: f32,
    smooth_bias: bool,
}

impl<'a> Sampler<'a> {
    fn new(target: &'a TargetCanvas, enabled: Vec<ShapeKind>, smooth_bias: bool) -> Self {
        let (base, smooth) = if smooth_bias {
            ([0.32f32, 0.46, 0.16, 0.06], true)
        } else {
            ([0.28f32, 0.34, 0.24, 0.14], false)
        };
        let mut weights = [0.0f32; 4];
        for k in &enabled {
            weights[k.gpu_code() as usize] = base[k.gpu_code() as usize];
        }
        let paintable = (0..target.len() as u32).filter(|&i| target.opaque[i as usize]).collect();
        let h_min = (0.8 * target.px_size).max(0.8);
        let _ = smooth;
        Self {
            target,
            enabled,
            weights,
            cum_err: vec![0.0; target.len()],
            total_err: 0.0,
            paintable,
            h_min,
            smooth_bias,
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

    fn sample_center(&self, rng: &mut ChaCha8Rng, weighted_prob: f32, jitter_scale: f32) -> (f32, f32) {
        let target = self.target;
        let use_weighted = rng.gen::<f32>() < weighted_prob || self.paintable.is_empty();
        let idx = if use_weighted {
            self.sample_weighted_index(rng)
                .or_else(|| self.uniform_paintable_index(rng))
                .unwrap_or(0)
        } else {
            self.uniform_paintable_index(rng).unwrap_or(0)
        };
        let pxi = idx as u32 % target.width;
        let pyi = idx as u32 / target.width;
        let (wx, wy) = target.pixel_center_world(pxi, pyi);
        let jitter = jitter_scale * target.px_size;
        let cx = (wx + (rng.gen::<f32>() - 0.5) * jitter).clamp(-HALF_CANVAS, HALF_CANVAS);
        let cy = (wy + (rng.gen::<f32>() - 0.5) * jitter).clamp(-HALF_CANVAS, HALF_CANVAS);
        (cx, cy)
    }

    fn sample_size(&self, rng: &mut ChaCha8Rng, r_cap: f32) -> (f32, f32) {
        let r_cap = r_cap.max(self.h_min * 1.5);
        let half_long = (self.h_min.ln() + rng.gen::<f32>() * (r_cap.ln() - self.h_min.ln())).exp();
        let long = 2.0 * half_long;
        let (near, wide) = if self.smooth_bias { (0.25, 0.8) } else { (0.3, 1.2) };
        let aspect = if rng.gen::<f32>() < 0.6 {
            1.0 + rng.gen::<f32>() * near
        } else {
            1.0 + rng.gen::<f32>() * wide
        };
        let short = long / aspect;
        if rng.gen::<bool>() {
            (short, long)
        } else {
            (long, short)
        }
    }

    fn sample_rotation(&self, rng: &mut ChaCha8Rng, kind: ShapeKind) -> f32 {
        if kind == ShapeKind::Square && rng.gen::<f32>() < 0.25 {
            (rng.gen_range(0..4) as f32) * 90.0 + (rng.gen::<f32>() - 0.5) * 4.0
        } else {
            rng.gen::<f32>() * 360.0
        }
    }

    fn random_candidate(&mut self, rng: &mut ChaCha8Rng, layer: usize, total: usize) -> Candidate {
        let kind = self.pick_kind(rng);
        let (cx, cy) = self.sample_center(rng, 0.78, 1.6);

        // Size regime: coarse-to-fine ramp, an always-on detail band, and a
        // chance of any size for uncovered regions. Text/line art gets small
        // candidates from the very first layers.
        let p = if total > 1 { layer as f32 / (total - 1) as f32 } else { 0.0 };
        let ramp = p.powf(0.7);
        let u = rng.gen::<f32>();
        let r_cap = if u < 0.55 {
            105.0 + (11.0 - 105.0) * ramp
        } else if u < 0.80 {
            12.0
        } else {
            105.0
        };

        let (width, height) = self.sample_size(rng, r_cap);
        let rotation = self.sample_rotation(rng, kind);
        Candidate {
            kind,
            x: cx,
            y: cy,
            scale_x: width / NATIVE_SIZE,
            scale_y: height / NATIVE_SIZE,
            rotation,
        }
    }

    /// Small candidate concentrated on the error hotspots (rescue phase).
    fn rescue_candidate(&mut self, rng: &mut ChaCha8Rng, r_cap: f32) -> Candidate {
        let kind = self.pick_kind(rng);
        let (cx, cy) = self.sample_center(rng, 0.95, 0.8);
        let (width, height) = self.sample_size(rng, r_cap);
        let rotation = self.sample_rotation(rng, kind);
        Candidate {
            kind,
            x: cx,
            y: cy,
            scale_x: width / NATIVE_SIZE,
            scale_y: height / NATIVE_SIZE,
            rotation,
        }
    }

    /// Deterministic tiny shapes planted on the highest weighted-error pixels.
    fn micro_candidates(&self, state: &CanvasState, top_k: usize) -> Vec<Candidate> {
        let target = self.target;
        let mut pixels: Vec<(f32, usize)> = (0..target.len())
            .filter(|&i| target.opaque[i] && state.err[i] > 0.0)
            .map(|i| (state.err[i], i))
            .collect();
        if pixels.is_empty() {
            return Vec::new();
        }
        pixels.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        // Spread the picks out so they don't all land on the same blob.
        let mut picked: Vec<usize> = Vec::new();
        let min_dist = 2i32;
        for (_, idx) in pixels {
            let x = (idx as u32 % target.width) as i32;
            let y = (idx as u32 / target.width) as i32;
            if picked.iter().all(|&p| {
                let px = (p as u32 % target.width) as i32;
                let py = (p as u32 / target.width) as i32;
                (px - x).abs() > min_dist || (py - y).abs() > min_dist
            }) {
                picked.push(idx);
                if picked.len() >= top_k {
                    break;
                }
            }
        }
        let px = target.px_size;
        let sizes = [1.8 * px, 3.0 * px];
        let ratios = [1.0f32, 1.8, 0.55];
        let rotations = [0.0f32, 45.0, 90.0, 135.0];
        let mut out = Vec::new();
        for idx in picked {
            let (wx, wy) = target.pixel_center_world(idx as u32 % target.width, idx as u32 / target.width);
            for &kind in &self.enabled {
                for &long in &sizes {
                    for &ratio in &ratios {
                        let (w, h) = if ratio >= 1.0 { (long, long / ratio) } else { (long, long / ratio) };
                        for &rot in &rotations {
                            if kind != ShapeKind::Square && rot != 0.0 && rot != 90.0 {
                                continue;
                            }
                            out.push(Candidate {
                                kind,
                                x: wx,
                                y: wy,
                                scale_x: w / NATIVE_SIZE,
                                scale_y: h / NATIVE_SIZE,
                                rotation: rot,
                            });
                        }
                    }
                }
            }
        }
        out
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
        c.scale_x = (c.scale_x * delta.exp()).clamp(0.004, 4.0);
    }
    if rng.gen::<f32>() < 0.9 {
        let delta = (rng.gen::<f32>() * 2.0 - 1.0) * 0.13 * factor;
        c.scale_y = (c.scale_y * delta.exp()).clamp(0.004, 4.0);
    }
    if rng.gen::<f32>() < 0.8 {
        c.rotation = normalize_rotation(c.rotation + (rng.gen::<f32>() * 2.0 - 1.0) * 9.0 * factor);
    }
    c
}

/// Replays finished layers into a fresh `CanvasState` (for verification and
/// compaction).
fn replay_state(target: &TargetCanvas, layers: &[ShapeLayer]) -> CanvasState {
    let mut state = CanvasState::new(target);
    for l in layers {
        let c = Candidate {
            kind: l.kind,
            x: l.x,
            y: l.y,
            scale_x: l.scale_x,
            scale_y: l.scale_y,
            rotation: l.rotation,
        };
        apply_candidate(target, &mut state, &c, l.color);
    }
    state
}

/// Calls `f(index)` for every working-grid pixel covered by `layer` (same
/// pixel-centre test as the scorer, skew-aware).
fn for_each_layer_pixel(target: &TargetCanvas, layer: &ShapeLayer, mut f: impl FnMut(usize)) {
    if layer.scale_x <= 0.0 || layer.scale_y <= 0.0 || !layer.scale_x.is_finite() || !layer.scale_y.is_finite() {
        return;
    }
    let (min_x, min_y, max_x, max_y) = world_aabb(layer);
    let px = target.px_size;
    let w = target.width as i32;
    let h = target.height as i32;
    let x0 = (((min_x + HALF_CANVAS) / px).floor() as i32).max(0);
    let x1 = (((max_x + HALF_CANVAS) / px).ceil() as i32).min(w);
    let y0 = (((HALF_CANVAS - max_y) / px).floor() as i32).max(0);
    let y1 = (((HALF_CANVAS - min_y) / px).ceil() as i32).min(h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let (sin, cos) = layer.rotation.to_radians().sin_cos();
    let inv_sx = 1.0 / layer.scale_x;
    let inv_sy = 1.0 / layer.scale_y;
    let skew = layer.skew;
    let du_dx = cos * px;
    let dv_dx = -sin * px;
    let dlx_dx = (du_dx - skew * dv_dx) * inv_sx;
    let dly_dx = dv_dx * inv_sy;
    let wx0 = -HALF_CANVAS + (x0 as f32 + 0.5) * px;
    let wy0 = HALF_CANVAS - (y0 as f32 + 0.5) * px;
    let dx0 = wx0 - layer.x;
    let width = target.width as usize;
    for py in y0..y1 {
        let wy = wy0 - (py - y0) as f32 * px;
        let dy = wy - layer.y;
        let u = cos * dx0 + sin * dy;
        let v = -sin * dx0 + cos * dy;
        let mut lx = (u - skew * v) * inv_sx;
        let mut ly = v * inv_sy;
        let row = py as usize * width;
        for px_i in x0..x1 {
            if contains_local(layer.kind, lx, ly) {
                f(row + px_i as usize);
            }
            lx += dlx_dx;
            ly += dly_dx;
        }
    }
}

/// Removes low-contribution layers while keeping the plain RMSE within a small
/// tolerance of the original result.
///
/// For each round the visible owner (topmost active layer) and the layer right
/// below it are computed per pixel. The removal cost of a layer is the weighted
/// error increase on the pixels it owns when they fall back to the layer below
/// (or to the initial canvas when there is none). Layers whose cost is at most
/// `ratio` × average layer contribution are pruned in batches; every batch is
/// verified by replaying the remaining layers and measuring the real RMSE, and
/// is rolled back (halved) if the tolerance would be exceeded.
pub(crate) fn compact_layers(
    target: &TargetCanvas,
    layers: &[ShapeLayer],
    ratio: f32,
    max_rounds: usize,
) -> (Vec<ShapeLayer>, CompactionStats) {
    let initial_state = CanvasState::new(target);
    let initial_energy = initial_state.energy.max(1e-12);
    let before_state = replay_state(target, layers);
    let before_rmse = before_state.rmse();
    let before_count = layers.len();
    let base_energy = before_state.energy;
    let max_rmse_after = before_rmse * 1.015 + 1e-4;
    let avg_gain = ((initial_energy - base_energy).max(0.0)) / before_count.max(1) as f64;
    let threshold = ratio as f64 * avg_gain.max(initial_energy * 1e-9);

    let mut active = vec![true; layers.len()];
    let mut best_layers = layers.to_vec();
    let mut best_rmse = before_rmse;
    let n_pix = target.len();
    let mut costs = vec![f64::INFINITY; layers.len()];

    for _round in 0..max_rounds {
        let active_idx: Vec<usize> = (0..layers.len()).filter(|&i| active[i]).collect();
        if active_idx.len() <= 2 {
            break;
        }
        // Topmost and second-topmost active layer per pixel.
        let mut top = vec![u32::MAX; n_pix];
        let mut second = vec![u32::MAX; n_pix];
        for &li in active_idx.iter().rev() {
            for_each_layer_pixel(target, &layers[li], |p| {
                if top[p] == u32::MAX {
                    top[p] = li as u32;
                } else if second[p] == u32::MAX {
                    second[p] = li as u32;
                }
            });
        }
        for &li in &active_idx {
            costs[li] = 0.0;
        }
        for p in 0..n_pix {
            let ti = top[p];
            if ti == u32::MAX {
                continue;
            }
            let li = ti as usize;
            let top_color = layers[li].color;
            let below = if second[p] != u32::MAX {
                Some(layers[second[p] as usize].color)
            } else {
                None
            };
            let (cur_err, new_err) = if target.opaque[p] {
                let t = target.target_rgb[p];
                let w = target.weight[p] as f64;
                let dt = [
                    t[0] - top_color[0] as f32,
                    t[1] - top_color[1] as f32,
                    t[2] - top_color[2] as f32,
                ];
                let cur = w * (dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2]) as f64;
                let new = match below {
                    Some(c) => {
                        let dc = [t[0] - c[0] as f32, t[1] - c[1] as f32, t[2] - c[2] as f32];
                        w * (dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]) as f64
                    }
                    None => match target.background {
                        BackgroundMode::Solid(bg) => {
                            let dc = [t[0] - bg[0] as f32, t[1] - bg[1] as f32, t[2] - bg[2] as f32];
                            w * (dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]) as f64
                        }
                        BackgroundMode::Transparent => w * target.target_t2[p] as f64,
                    },
                };
                (cur, new)
            } else {
                // Transparent target: painting it costs `weight[p]`; dropping
                // the last layer over it restores transparency (cost 0).
                let cur = target.weight[p] as f64;
                let new = if below.is_some() { target.weight[p] as f64 } else { 0.0 };
                (cur, new)
            };
            costs[li] += new_err - cur_err;
        }

        if std::env::var_os("FVR_DEBUG_COMPACT").is_some() {
            let mut sorted: Vec<f64> = costs.iter().copied().filter(|c| c.is_finite()).collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let q = |p: f64| sorted.get(((sorted.len() as f64 * p) as usize).min(sorted.len().saturating_sub(1))).copied().unwrap_or(0.0);
            eprintln!(
                "[compact] round {} active={} threshold={:.3e} min={:.3e} p10={:.3e} median={:.3e} avg_gain={:.3e}",
                _round, active_idx.len(), threshold, q(0.0), q(0.10), q(0.50), avg_gain
            );
        }
        let mut eligible: Vec<(f64, usize)> = active_idx
            .iter()
            .filter(|&&li| costs[li] <= threshold)
            .map(|&li| (costs[li], li))
            .collect();
        if eligible.is_empty() {
            break;
        }
        eligible.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let max_batch = (((active_idx.len() as f32) * 0.30).ceil() as usize).max(1);
        eligible.truncate(max_batch);

        // Find the largest prefix of low-cost layers whose removal keeps the
        // real (replayed) RMSE within tolerance; halving search.
        let mut accepted = false;
        let mut take = eligible.len();
        while take > 0 {
            let mut trial = active.clone();
            for &(_, li) in eligible.iter().take(take) {
                trial[li] = false;
            }
            let trial_layers: Vec<ShapeLayer> = layers
                .iter()
                .enumerate()
                .filter(|(i, _)| trial[*i])
                .map(|(_, l)| l.clone())
                .collect();
            let trial_state = replay_state(target, &trial_layers);
            let trial_rmse = trial_state.rmse();
            if trial_rmse <= max_rmse_after {
                active = trial;
                best_layers = trial_layers;
                best_rmse = trial_rmse;
                accepted = true;
                break;
            }
            take /= 2;
        }
        if !accepted {
            break;
        }
    }

    let stats = CompactionStats {
        before_count,
        after_count: best_layers.len(),
        removed: before_count - best_layers.len(),
        before_rmse,
        after_rmse: best_rmse,
    };
    (best_layers, stats)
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
            edge_emphasis: DEFAULT_EDGE_EMPHASIS,
            smooth_bias: true,
            compact: false,
            auto_stop: false,
            structured: false,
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
        assert!(out.rmse < 60.0, "rmse too high: {}", out.rmse);
        assert!(out.layers.len() > 10);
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

    #[test]
    fn transparent_text_logo_does_not_stop_prematurely() {
        // Logo-like image: transparent background with opaque "letters" (black
        // outline blocks with white/green fills) and a small bold text row.
        let mut img = RgbaImage::from_pixel(160, 96, Rgba([0, 0, 0, 0]));
        // Big glyph blocks
        for (x0, x1) in [(18u32, 42u32), (52, 74), (84, 106), (116, 142)] {
            for y in 14..58 {
                for x in x0..x1 {
                    let border = x <= x0 + 2 || x >= x1 - 3 || y <= 16 || y >= 55;
                    img.put_pixel(x, y, if border { Rgba([1, 1, 1, 255]) } else { Rgba([235, 240, 235, 255]) });
                }
            }
        }
        // Small "ENERGY" word below: thin green letters with dark outline on transparent background.
        let word = [
            (30u32, 44u32), (48, 60), (64, 78), (82, 94), (98, 112), (116, 126),
        ];
        for (x0, x1) in word {
            for y in 68..82 {
                for x in x0..x1 {
                    let on = (y >= 70 && y <= 79) && (x >= x0 + 1 && x <= x1 - 2);
                    let is_border = on && (y <= 71 || y >= 78 || x <= x0 + 2 || x >= x1 - 3);
                    if on {
                        img.put_pixel(x, y, if is_border { Rgba([6, 6, 6, 255]) } else { Rgba([120, 200, 40, 255]) });
                    }
                }
            }
        }
        // Old risk: stop early when no candidate improves. Only Square+Circle
        // (like the user's Monster Energy run).
        let mut config = draft_config(BackgroundMode::Transparent);
        config.shape_count = 150;
        config.enabled = ShapeSelection {
            square: true,
            circle: true,
            triangle: true,
            right_triangle: false,
        };
        let out = run(&img, &config);
        assert!(
            out.layers.len() >= 100,
            "stopped too early: {} of 150 layers (rmse {})",
            out.layers.len(),
            out.rmse
        );
        // Preview keeps the transparent corners transparent.
        let preview = crate::raster::render_layers(&out.layers, 160, BackgroundMode::Transparent);
        assert_eq!(preview.get_pixel(2, 2)[3], 0);
    }

    #[test]
    fn edge_emphasis_keeps_rmse_definition_and_reduces_error() {
        let img = synthetic_image(64, 64);
        let mut config = draft_config(BackgroundMode::Solid([30, 30, 30]));
        config.shape_count = 30;
        config.edge_emphasis = 0.0;
        let out = run(&img, &config);
        assert!(out.layers.len() >= 10);
        assert!(out.rmse.is_finite() && out.rmse >= 0.0);
        let target = TargetCanvas::from_source(&img, config.preset.params().work_res, config.background, 0.0);
        let init = CanvasState::new(&target);
        assert!(out.rmse < init.rmse());
    }

    fn flat_h_image() -> RgbaImage {
        let mut img = RgbaImage::from_pixel(160, 96, Rgba([15, 15, 15, 255]));
        let white = Rgba([250, 250, 250, 255]);
        for y in 16..80 {
            for x in 20..44 {
                img.put_pixel(x, y, white);
            }
            for x in 76..100 {
                img.put_pixel(x, y, white);
            }
        }
        for y in 40..56 {
            for x in 44..76 {
                img.put_pixel(x, y, white);
            }
        }
        img
    }

    fn phase1_config(structured: bool, compact: bool, auto_stop: bool, shapes: usize) -> GenerationConfig {
        GenerationConfig {
            shape_count: shapes,
            seed: 7,
            preset: QualityPreset::Draft,
            enabled: ShapeSelection::all(),
            background: BackgroundMode::Solid([15, 15, 15]),
            use_gpu: false,
            edge_emphasis: DEFAULT_EDGE_EMPHASIS,
            smooth_bias: true,
            compact,
            auto_stop,
            structured,
        }
    }

    #[test]
    fn structured_candidates_improve_quality_per_layer() {
        let img = flat_h_image();
        let plain = run(&img, &phase1_config(false, false, false, 200));
        let smart = run(&img, &phase1_config(true, false, false, 200));
        assert_eq!(plain.layers.len(), 200);
        assert_eq!(smart.layers.len(), 200);
        assert!(
            smart.rmse < plain.rmse * 0.9,
            "structured {} should beat plain {} at the same layer count",
            smart.rmse,
            plain.rmse
        );
    }

    #[test]
    fn auto_stop_and_compaction_use_fewer_layers_with_similar_quality() {
        let img = flat_h_image();
        let full = run(&img, &phase1_config(true, false, false, 600));
        let smart = run(&img, &phase1_config(true, true, true, 600));
        assert_eq!(full.layers.len(), 600);
        assert!(
            smart.layers.len() < full.layers.len() / 2,
            "smart used {} of {} layers",
            smart.layers.len(),
            full.layers.len()
        );
        // On a flat 2-colour logo both values are tiny in absolute terms
        // (sub-1% of the 0..255 range); the smart run uses far fewer layers.
        assert!(
            smart.rmse <= full.rmse * 2.0 + 1.0,
            "smart rmse {} vs full {}",
            smart.rmse,
            full.rmse
        );
        assert!(smart.compaction.is_some());
    }

    #[test]
    fn compaction_removes_fully_covered_layers() {
        let img = flat_h_image();
        let target = TargetCanvas::from_source(&img, 160, BackgroundMode::Solid([15, 15, 15]), 2.5);
        let layers = vec![
            // Fully covered by the next layer: zero visible contribution.
            ShapeLayer::with_size(ShapeKind::Square, 0.0, 0.0, 256.0, 256.0, 0.0, [250, 250, 250]),
            ShapeLayer::with_size(ShapeKind::Square, 0.0, 0.0, 256.0, 256.0, 0.0, [15, 15, 15]),
            ShapeLayer::with_size(ShapeKind::Square, -50.0, 0.0, 40.0, 40.0, 0.0, [250, 250, 250]),
        ];
        let (compacted, stats) = compact_layers(&target, &layers, 0.10, 12);
        assert!(stats.removed >= 1, "removed {}", stats.removed);
        assert_eq!(compacted.len(), layers.len() - stats.removed);
        assert!((stats.after_rmse - stats.before_rmse).abs() < 1e-3);
    }
}
