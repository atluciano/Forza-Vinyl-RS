//! Deterministic discrete geometrizer & geometric vectorizer: rebuilds an image
//! with opaque native Forza shapes, back-to-front.
//!
//! Supports three deterministic CPU generation modes ([`GenerationMode`]):
//!
//! * [`GenerationMode::Iterative`]: multi-scale 2D error pyramid (`proposer.rs`)
//!   + AABB-cached structure-aware primitives (`structure.rs`) + Hooke-Jeeves
//!   pattern search refinement + deterministic rescue pass.
//! * [`GenerationMode::Vectorize`]: perceptual OKLab segmentation, containment
//!   hierarchy, exact primitive fitting (circles, ellipses, OBBs, rounded shapes,
//!   maximal bars), and `earcutr` triangulation mapped to `RightTriangle` + `skew`.
//! * [`GenerationMode::Hybrid`]: geometric vectorization as a clean base followed
//!   by the deterministic iterative optimizer over the residual error.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use image::RgbaImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub use crate::target::{DEFAULT_EDGE_EMPHASIS, DEFAULT_SPILL_COST};
use crate::model::{normalize_rotation, BackgroundMode, ShapeKind, ShapeLayer, HALF_CANVAS, NATIVE_SIZE};
use crate::proposer::DeterministicProposer;
use crate::shapes::ShapeScanline;
use crate::target::TargetCanvas;

/// Maximum number of layers accepted by the app / presets (Forza Horizon 6
/// vinyl group budget).
pub const MAX_SHAPES: usize = 3000;

/// Generation strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationMode {
    /// Deterministic discrete optimizer (error pyramid + 2D PCA + pattern search).
    #[default]
    Iterative,
    /// Pure geometric vectorization and primitive decomposition (minimal layers,
    /// ideal for logos, badges, typography and solid-color artwork).
    Vectorize,
    /// Geometric vectorization base followed by deterministic iterative
    /// refinement over the residual error (ideal for logos with gradients or shadows).
    Hybrid,
}

impl GenerationMode {
    pub const ALL: [GenerationMode; 3] = [
        GenerationMode::Iterative,
        GenerationMode::Vectorize,
        GenerationMode::Hybrid,
    ];

    pub fn label_pt(self) -> &'static str {
        match self {
            GenerationMode::Iterative => "Iterativo",
            GenerationMode::Vectorize => "Vetorizar",
            GenerationMode::Hybrid => "Híbrido",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            GenerationMode::Iterative => "iterative",
            GenerationMode::Vectorize => "vectorize",
            GenerationMode::Hybrid => "hybrid",
        }
    }
}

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
            QualityPreset::High => "Alta qualidade",
            QualityPreset::Ultra => "Ultra 1024",
        }
    }

    pub fn params(self) -> PresetParams {
        match self {
            QualityPreset::Draft => PresetParams {
                work_res: 192,
                hotspots: &[6, 5, 4, 3],
                refine_rounds: 4,
                rescue_rounds: 3,
                rescue_refine_rounds: 2,
            },
            QualityPreset::Balanced => PresetParams {
                work_res: 384,
                hotspots: &[8, 7, 6, 5, 4],
                refine_rounds: 5,
                rescue_rounds: 3,
                rescue_refine_rounds: 3,
            },
            QualityPreset::High => PresetParams {
                work_res: 512,
                hotspots: &[10, 9, 8, 6, 5],
                refine_rounds: 6,
                rescue_rounds: 3,
                rescue_refine_rounds: 3,
            },
            QualityPreset::Ultra => PresetParams {
                work_res: 1024,
                hotspots: &[10, 9, 8, 7, 6, 4],
                refine_rounds: 6,
                rescue_rounds: 3,
                rescue_refine_rounds: 3,
            },
        }
    }
}

/// Numeric parameters derived from a [`QualityPreset`].
#[derive(Debug, Clone, Copy)]
pub struct PresetParams {
    /// Working resolution of the optimizer (square).
    pub work_res: u32,
    /// Spatially separated hotspots selected per pyramid scale (fine to coarse).
    pub hotspots: &'static [usize],
    /// Deterministic Pattern Search refinement rounds around the best candidate.
    pub refine_rounds: u32,
    /// Deterministic rescue attempts when the main batch finds no improving shape.
    pub rescue_rounds: u32,
    /// Pattern Search refinement rounds applied to a winning rescue candidate.
    pub rescue_refine_rounds: u32,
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

    /// Compact bitmask (bit 0 square, 1 circle, 2 triangle, 3 right triangle).
    pub fn mask(&self) -> u32 {
        (self.square as u32) | ((self.circle as u32) << 1) | ((self.triangle as u32) << 2) | ((self.right_triangle as u32) << 3)
    }
}

/// User-facing generation settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    /// Generation strategy (`iterative`, `vectorize` or `hybrid`).
    #[serde(default)]
    pub mode: GenerationMode,
    pub shape_count: usize,
    pub preset: QualityPreset,
    pub enabled: ShapeSelection,
    pub background: BackgroundMode,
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
            mode: GenerationMode::Iterative,
            shape_count: 1500,
            preset: QualityPreset::Balanced,
            enabled: ShapeSelection::all(),
            background,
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

/// Mutable optimizer state at working resolution.
pub(crate) struct CanvasState {
    /// Current canvas RGB (0..255 as f32) per pixel.
    pub canvas: Vec<[f32; 3]>,
    /// Painted flag per pixel (used for spill accounting in transparent mode).
    pub painted: Vec<bool>,
    /// Current *weighted* squared error per pixel (optimizer error).
    pub err: Vec<f32>,
    /// Transparent mode only: `err[i]` on opaque pixels, `0.0` elsewhere.
    pub err_opaque: Vec<f32>,
    /// Transparent mode only: `target.weight[i]` on unpainted transparent pixels, `0.0` elsewhere.
    pub spill_w: Vec<f32>,
    /// Transparent mode only: `1` on unpainted transparent pixels, `0` elsewhere.
    pub spill_flag: Vec<u8>,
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
                    err_opaque: Vec::new(),
                    spill_w: Vec::new(),
                    spill_flag: Vec::new(),
                    energy,
                    plain_energy,
                    opaque_count: n as u32,
                }
            }
            BackgroundMode::Transparent => {
                let mut err = vec![0.0f32; n];
                let mut err_opaque = vec![0.0f32; n];
                let mut spill_w = vec![0.0f32; n];
                let mut spill_flag = vec![0u8; n];
                let mut energy = 0.0f64;
                let mut plain_energy = 0.0f64;
                for i in 0..n {
                    if target.opaque[i] {
                        let weighted = target.weight[i] * target.target_t2[i];
                        err[i] = weighted;
                        err_opaque[i] = weighted;
                        energy += weighted as f64;
                        plain_energy += target.target_t2[i] as f64;
                    } else {
                        spill_w[i] = target.weight[i];
                        spill_flag[i] = 1;
                    }
                }
                Self {
                    canvas: vec![[0.0; 3]; n],
                    painted: vec![false; n],
                    err,
                    err_opaque,
                    spill_w,
                    spill_flag,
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
    /// Present when the compaction pass removed at least one layer.
    pub compaction: Option<CompactionStats>,
}

/// A structure-aware candidate paired with its pixel-space AABB and cached score.
struct CachedStructured {
    cand: Candidate,
    /// Exclusive pixel-space AABB `(x0, y0, x1, y1)`.
    bbox: (u32, u32, u32, u32),
    score: CandidateScore,
    dirty: bool,
}

/// Runs the generator on `source` and returns the generated layers.
///
/// * `cancel` – checked at every layer boundary; partial results are returned.
/// * `on_progress` – called from the calling thread, throttled to ~15 Hz.
pub fn generate(
    source: &RgbaImage,
    config: &GenerationConfig,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(Progress),
) -> GenerationOutcome {
    let params = config.preset.params();
    let target = TargetCanvas::from_source(source, params.work_res, config.background, config.edge_emphasis);
    run_generation(&target, config, cancel, on_progress)
}

fn run_generation(
    target: &TargetCanvas,
    config: &GenerationConfig,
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
    let initial_energy_raw = state.energy;
    let initial_energy = initial_energy_raw.max(1e-9);
    let mut layers: Vec<ShapeLayer> = Vec::with_capacity(total);
    let mut cancelled = cancel.load(Ordering::Relaxed);

    // Pure vectorization or Hybrid initial geometric base.
    if !cancelled && matches!(config.mode, GenerationMode::Vectorize | GenerationMode::Hybrid) {
        let vec_layers = if config.mode == GenerationMode::Hybrid && total >= 12 {
            // Reserve at least 1/3 of the layer budget for iterative residual
            // refinement so complex images do not starve the second pass.
            let mut vec_cfg = config.clone();
            vec_cfg.shape_count = ((total * 2) / 3).max(1);
            crate::vectorizer::vectorize_target(target, &vec_cfg, cancel)
        } else {
            crate::vectorizer::vectorize_target(target, config, cancel)
        };
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
        }
        for layer in vec_layers {
            if layers.len() >= total {
                break;
            }
            apply_layer(target, &mut state, &layer);
            layers.push(layer);
        }

        // In Hybrid mode, compact redundant vectorized layers before the
        // iterative pass so freed budget goes into refining the residual.
        if config.mode == GenerationMode::Hybrid && config.compact && layers.len() >= 12 && !cancelled {
            let before_rmse = state.rmse();
            let (compacted, stats) = compact_layers_with_state(
                target,
                &layers,
                initial_energy_raw,
                state.energy,
                before_rmse,
                COMPACTION_RATIO,
                12,
            );
            if stats.removed > 0 {
                layers = compacted;
                state = CanvasState::new(target);
                for layer in &layers {
                    apply_layer(target, &mut state, layer);
                }
            }
        }

        if !layers.is_empty() {
            let snapshot = Arc::new(build_snapshot(target, &state));
            let progress_total = if config.mode == GenerationMode::Vectorize {
                layers.len()
            } else {
                total
            };
            on_progress(Progress {
                done: layers.len(),
                total: progress_total,
                rmse: state.rmse(),
                elapsed_ms: start.elapsed().as_millis() as u64,
                snapshot,
                work_res: target.width,
            });
        }

        if config.mode == GenerationMode::Vectorize {
            let elapsed_ms = start.elapsed().as_millis() as u64;
            let before_rmse = state.rmse();
            let mut compaction: Option<CompactionStats> = None;
            if config.compact && layers.len() >= 12 {
                let (compacted, stats) = compact_layers_with_state(
                    target,
                    &layers,
                    initial_energy_raw,
                    state.energy,
                    before_rmse,
                    COMPACTION_RATIO,
                    12,
                );
                if stats.removed > 0 {
                    layers = compacted;
                    compaction = Some(stats);
                }
            }
            let rmse = compaction.as_ref().map(|c| c.after_rmse).unwrap_or(before_rmse);
            return GenerationOutcome {
                layers,
                rmse,
                elapsed_ms,
                cancelled,
                completed: !cancelled,
                shape_count_requested: total,
                work_res: target.width,
                backend_used: "CPU (vetorização)".to_string(),
                compaction,
            };
        }
    }

    let remaining = total.saturating_sub(layers.len());
    let mut proposer = DeterministicProposer::new(
        target.width as usize,
        target.height as usize,
        enabled.clone(),
        config.smooth_bias,
    );
    proposer.rebuild_all(target, &state);

    // Structure-aware candidates derived from the target image with pixel-space
    // AABB invalidation caching: every layer sees 100% of the pool while only
    // re-scoring entries whose AABB intersects the newly painted region.
    let mut structured: Vec<CachedStructured> = if config.structured && remaining > 0 {
        crate::structure::build_structured_candidates(target)
            .into_iter()
            .filter(|c| enabled.contains(&c.kind))
            .filter_map(|cand| {
                let scan = ShapeScanline::new(
                    cand.kind,
                    cand.x,
                    cand.y,
                    cand.scale_x,
                    cand.scale_y,
                    cand.rotation,
                    0.0,
                    target.width,
                    target.height,
                    target.px_size,
                )?;
                Some(CachedStructured {
                    cand,
                    bbox: (scan.x0 as u32, scan.y0 as u32, scan.x1 as u32, scan.y1 as u32),
                    score: CandidateScore::invalid(0),
                    dirty: true,
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut last_report = Instant::now() - Duration::from_secs(1);

    // Reusable scratch buffers across layers (zero per-layer heap churn).
    let mut cands: Vec<Candidate> = Vec::with_capacity(512 + structured.len());
    let mut scores: Vec<CandidateScore> = Vec::with_capacity(512 + structured.len());
    let mut dirty_struct_idx: Vec<usize> = Vec::with_capacity(structured.len());
    let mut rcands: Vec<Candidate> = Vec::with_capacity(512);
    let mut rscores: Vec<CandidateScore> = Vec::with_capacity(512);
    let mut mutants: Vec<Candidate> = Vec::with_capacity(12);
    let mut m_scores: Vec<CandidateScore> = Vec::with_capacity(12);

    'layers: for layer_idx in 0..remaining {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }

        // 1) Deterministic multi-scale PCA candidate proposals.
        proposer.propose(target, &state, params.hotspots, layer_idx, &mut cands);
        let n_proposed = cands.len();

        // Append only dirty structured candidates so a single batch evaluates both.
        dirty_struct_idx.clear();
        for (si, entry) in structured.iter().enumerate() {
            if entry.dirty {
                dirty_struct_idx.push(si);
                cands.push(entry.cand);
            }
        }

        score_batch_cpu_into(target, &state, &cands, &mut scores);

        // Update cached structured scores for all dirty entries evaluated this layer.
        for (k, &si) in dirty_struct_idx.iter().enumerate() {
            structured[si].score = scores[n_proposed + k];
            structured[si].dirty = false;
        }

        // Select the global winner across proposed (order 0..n_proposed) and all
        // structured candidates (order n_proposed..), breaking exact ties by order.
        let mut best: Option<(usize, Candidate, CandidateScore)> = None;
        let consider = |best: &mut Option<(usize, Candidate, CandidateScore)>,
                        order: usize,
                        cand: Candidate,
                        score: CandidateScore| {
            if score.covered == 0 || !score.gain.is_finite() || !(score.gain > 0.0) {
                return;
            }
            match *best {
                None => *best = Some((order, cand, score)),
                Some((b_ord, _, b_sc))
                    if score.gain > b_sc.gain
                        || (score.gain == b_sc.gain && order < b_ord) =>
                {
                    *best = Some((order, cand, score));
                }
                _ => {}
            }
        };

        for pi in 0..n_proposed {
            consider(&mut best, pi, cands[pi], scores[pi]);
        }
        for (si, entry) in structured.iter().enumerate() {
            consider(&mut best, n_proposed + si, entry.cand, entry.score);
        }

        let mut best: Option<(Candidate, CandidateScore)> = best.map(|(_, c, s)| {
            // 2) Deterministic Pattern Search (Hooke-Jeeves) refinement on CPU.
            refine_candidate(
                target,
                &state,
                c,
                s,
                params.refine_rounds,
                &mut mutants,
                &mut m_scores,
            )
        });

        // 2b) Deterministic rescue phase: when no main/structured candidate
        // improves the canvas, plant fine micro-shapes on the highest-error
        // pixels (text strokes, thin outlines, small details).
        if best.is_none() {
            for attempt in 0..params.rescue_rounds.max(1) {
                proposer.rescue_candidates(target, &state, attempt, &mut rcands);
                if rcands.is_empty() {
                    break;
                }
                score_batch_cpu_into(target, &state, &rcands, &mut rscores);
                if let Some(bi) = best_index(&rscores) {
                    let (rc, rs) = refine_candidate(
                        target,
                        &state,
                        rcands[bi],
                        rscores[bi],
                        params.rescue_refine_rounds,
                        &mut mutants,
                        &mut m_scores,
                    );
                    best = Some((rc, rs));
                    break;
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

        // 4) Incrementally update the error pyramid and structured AABB cache.
        if let Some(bbox) = applied {
            proposer.update_bbox(
                target,
                &state,
                bbox.0 as usize,
                bbox.1 as usize,
                bbox.2 as usize,
                bbox.3 as usize,
            );
            for entry in &mut structured {
                if entry.bbox.0 < bbox.2
                    && entry.bbox.2 > bbox.0
                    && entry.bbox.1 < bbox.3
                    && entry.bbox.3 > bbox.1
                {
                    entry.dirty = true;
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
        if config.auto_stop
            && (config.mode == GenerationMode::Hybrid || layers.len() >= 24)
            && gain < AUTO_STOP_GAIN_RATIO * initial_energy
        {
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
        let (compacted, stats) = compact_layers_with_state(
            target,
            &layers,
            initial_energy_raw,
            state.energy,
            before_rmse,
            COMPACTION_RATIO,
            12,
        );
        if stats.removed > 0 {
            layers = compacted;
            compaction = Some(stats);
        }
    }
    let rmse = compaction.as_ref().map(|c| c.after_rmse).unwrap_or(before_rmse);

    let backend_used = match config.mode {
        GenerationMode::Hybrid => "CPU (híbrido: vetorização + rayon)".to_string(),
        _ => "CPU (rayon)".to_string(),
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
        compaction,
    }
}

fn score_batch_cpu_into(
    target: &TargetCanvas,
    state: &CanvasState,
    cands: &[Candidate],
    scores: &mut Vec<CandidateScore>,
) {
    scores.resize(cands.len(), CandidateScore::default());
    cands
        .par_iter()
        .zip(scores.par_iter_mut())
        .for_each(|(c, out)| {
            *out = score_candidate_cpu(target, state, c);
        });
}

fn score_batch_cpu_serial_into(
    target: &TargetCanvas,
    state: &CanvasState,
    cands: &[Candidate],
    scores: &mut Vec<CandidateScore>,
) {
    scores.clear();
    scores.extend(cands.iter().map(|c| score_candidate_cpu(target, state, c)));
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
    let Some(scan) = ShapeScanline::new(
        c.kind,
        c.x,
        c.y,
        c.scale_x,
        c.scale_y,
        c.rotation,
        0.0,
        target.width,
        target.height,
        target.px_size,
    ) else {
        return CandidateScore::invalid(0);
    };

    let width = target.width as usize;
    let sums = if !target.background.is_transparent() {
        crate::simd_score::accumulate_solid(
            &scan,
            width,
            &target.soa_w,
            &target.soa_wr,
            &target.soa_wg,
            &target.soa_wb,
            &target.soa_wt2,
            &state.err,
        )
    } else {
        crate::simd_score::accumulate_transparent(
            &scan,
            width,
            &target.soa_w,
            &target.soa_wr,
            &target.soa_wg,
            &target.soa_wb,
            &target.soa_wt2,
            &state.err_opaque,
            &state.spill_w,
            &target.soa_cov,
            &state.spill_flag,
        )
    };

    if sums.covered == 0 || sums.sw <= 0.0 {
        return CandidateScore::invalid(sums.spill);
    }

    let mean_r = sums.sw_r / sums.sw;
    let mean_g = sums.sw_g / sums.sw;
    let mean_b = sums.sw_b / sums.sw;
    let after = sums.sw_t2 - (sums.sw_r * sums.sw_r + sums.sw_g * sums.sw_g + sums.sw_b * sums.sw_b) / sums.sw;
    let gain = sums.werr - after - sums.spill_cost;
    CandidateScore {
        gain: gain as f32,
        color: [
            mean_r.round().clamp(0.0, 255.0) as u8,
            mean_g.round().clamp(0.0, 255.0) as u8,
            mean_b.round().clamp(0.0, 255.0) as u8,
        ],
        mean: [mean_r as f32, mean_g as f32, mean_b as f32],
        covered: sums.covered,
        spill: sums.spill,
    }
}

/// Applies an arbitrary [`ShapeLayer`] (including `skew`) to the canvas.
pub(crate) fn apply_layer(
    target: &TargetCanvas,
    state: &mut CanvasState,
    layer: &ShapeLayer,
) -> Option<(u32, u32, u32, u32)> {
    let scan = ShapeScanline::from_layer(layer, target.width, target.height, target.px_size)?;
    apply_scanline(target, state, &scan, layer.color)
}

/// Applies the candidate to the canvas. Returns the touched pixel rectangle
/// `(x0, y0, x1, y1)` with exclusive upper bounds, or `None` if nothing changed.
pub(crate) fn apply_candidate(
    target: &TargetCanvas,
    state: &mut CanvasState,
    c: &Candidate,
    color: [u8; 3],
) -> Option<(u32, u32, u32, u32)> {
    let scan = ShapeScanline::new(
        c.kind,
        c.x,
        c.y,
        c.scale_x,
        c.scale_y,
        c.rotation,
        0.0,
        target.width,
        target.height,
        target.px_size,
    )?;
    apply_scanline(target, state, &scan, color)
}

fn apply_scanline(
    target: &TargetCanvas,
    state: &mut CanvasState,
    scan: &ShapeScanline,
    color: [u8; 3],
) -> Option<(u32, u32, u32, u32)> {

    let new_rgb = [color[0] as f32, color[1] as f32, color[2] as f32];
    let width = target.width as usize;

    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut energy = state.energy;
    let mut plain_energy = state.plain_energy;

    if !target.background.is_transparent() {
        let target_rgb = target.target_rgb.as_slice();
        let weight = target.weight.as_slice();
        let canvas = state.canvas.as_mut_slice();
        let err = state.err.as_mut_slice();
        for py in scan.y0..scan.y1 {
            let Some((ix0, ix1)) = scan.row_span(py) else {
                continue;
            };
            let start = py * width + ix0;
            let end = py * width + ix1;
            for i in start..end {
                let t = target_rgb[i];
                let old_c = canvas[i];
                let odr = t[0] - old_c[0];
                let odg = t[1] - old_c[1];
                let odb = t[2] - old_c[2];
                let old_plain = odr * odr + odg * odg + odb * odb;
                let dr = t[0] - new_rgb[0];
                let dg = t[1] - new_rgb[1];
                let db = t[2] - new_rgb[2];
                let new_plain = dr * dr + dg * dg + db * db;
                let new_err = weight[i] * new_plain;
                let old_err = err[i] as f64;
                canvas[i] = new_rgb;
                err[i] = new_err;
                energy += new_err as f64 - old_err;
                plain_energy += new_plain as f64 - old_plain as f64;
            }
            let uy = py as u32;
            min_x = min_x.min(ix0 as u32);
            min_y = min_y.min(uy);
            max_x = max_x.max(ix1 as u32);
            max_y = max_y.max(uy + 1);
        }
    } else {
        for py in scan.y0..scan.y1 {
            let Some((ix0, ix1)) = scan.row_span(py) else {
                continue;
            };
            let row = py * width;
            let mut row_min_x = usize::MAX;
            let mut row_max_x = 0usize;
            for px_i in ix0..ix1 {
                let i = row + px_i;
                let old_err = state.err[i] as f64;
                if target.opaque[i] {
                    let t = target.target_rgb[i];
                    let old_c = state.canvas[i];
                    let odr = t[0] - old_c[0];
                    let odg = t[1] - old_c[1];
                    let odb = t[2] - old_c[2];
                    let old_plain = odr * odr + odg * odg + odb * odb;
                    let dr = t[0] - new_rgb[0];
                    let dg = t[1] - new_rgb[1];
                    let db = t[2] - new_rgb[2];
                    let new_plain = dr * dr + dg * dg + db * db;
                    let new_err = target.weight[i] * new_plain;
                    state.canvas[i] = new_rgb;
                    state.err[i] = new_err;
                    state.err_opaque[i] = new_err;
                    energy += new_err as f64 - old_err;
                    plain_energy += new_plain as f64 - old_plain as f64;
                    if row_min_x == usize::MAX {
                        row_min_x = px_i;
                    }
                    row_max_x = px_i + 1;
                } else if !state.painted[i] {
                    state.painted[i] = true;
                    state.canvas[i] = new_rgb;
                    let new_err = target.weight[i];
                    state.err[i] = new_err;
                    state.spill_w[i] = 0.0;
                    state.spill_flag[i] = 0;
                    energy += new_err as f64 - old_err;
                    if row_min_x == usize::MAX {
                        row_min_x = px_i;
                    }
                    row_max_x = px_i + 1;
                }
            }
            if row_min_x < row_max_x {
                let uy = py as u32;
                min_x = min_x.min(row_min_x as u32);
                min_y = min_y.min(uy);
                max_x = max_x.max(row_max_x as u32);
                max_y = max_y.max(uy + 1);
            }
        }
    }
    state.energy = energy;
    state.plain_energy = plain_energy;
    if min_x < max_x {
        Some((min_x, min_y, max_x, max_y))
    } else {
        None
    }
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

/// Minimum estimated pixel evaluations across a refinement round before
/// dispatching to Rayon (avoids thread wakeup/barrier overhead on small shapes).
const REFINE_PAR_PIXEL_THRESHOLD: f32 = 131_072.0;

/// Deterministic Hooke-Jeeves Pattern Search refinement around a promising candidate.
///
/// Each round evaluates 8-10 deterministic axis neighbors (`x ± step_pos`,
/// `y ± step_pos`, `scale_x * exp(±step_scale)`, `scale_y * exp(±step_scale)`,
/// and `rotation ± step_rot` unless the shape is an isotropic circle). When a
/// neighbor improves the gain, an extrapolated pattern move along the winning
/// direction is tested; otherwise all step sizes are halved.
fn refine_candidate(
    target: &TargetCanvas,
    state: &CanvasState,
    base: Candidate,
    base_score: CandidateScore,
    rounds: u32,
    mutants: &mut Vec<Candidate>,
    m_scores: &mut Vec<CandidateScore>,
) -> (Candidate, CandidateScore) {
    let mut best_cand = base;
    let mut best_score = base_score;
    let rounds_n = rounds.max(1);
    let px_size = target.px_size;
    let inv_px = 1.0 / px_size;
    let max_w = target.width as f32;
    let max_h = target.height as f32;

    let min_dim = (best_cand.scale_x.min(best_cand.scale_y) * NATIVE_SIZE).max(px_size);
    let mut step_pos = (2.0 * px_size).max(0.06 * min_dim);
    let mut step_scale = 0.14f32;
    let mut step_rot = 8.0f32;
    let min_step_pos = 0.25 * px_size;

    const POS_LIMIT: f32 = HALF_CANVAS + 16.0;

    for _round in 0..rounds_n {
        if step_pos < min_step_pos && step_scale < 0.015 {
            break;
        }
        mutants.clear();
        let c = best_cand;

        let mut push_pos = |dx: f32, dy: f32| {
            let mut m = c;
            m.x = (m.x + dx).clamp(-POS_LIMIT, POS_LIMIT);
            m.y = (m.y + dy).clamp(-POS_LIMIT, POS_LIMIT);
            mutants.push(m);
        };
        push_pos(step_pos, 0.0);
        push_pos(-step_pos, 0.0);
        push_pos(0.0, step_pos);
        push_pos(0.0, -step_pos);

        let scale_up = step_scale.exp();
        let scale_dn = (-step_scale).exp();
        {
            let mut m = c;
            m.scale_x = (m.scale_x * scale_up).clamp(0.004, 4.0);
            mutants.push(m);
            let mut m = c;
            m.scale_x = (m.scale_x * scale_dn).clamp(0.004, 4.0);
            mutants.push(m);
            let mut m = c;
            m.scale_y = (m.scale_y * scale_up).clamp(0.004, 4.0);
            mutants.push(m);
            let mut m = c;
            m.scale_y = (m.scale_y * scale_dn).clamp(0.004, 4.0);
            mutants.push(m);
        }

        let is_isotropic_circle =
            c.kind == ShapeKind::Circle && (c.scale_x - c.scale_y).abs() < 1e-3;
        if !is_isotropic_circle {
            let mut m = c;
            m.rotation = normalize_rotation(m.rotation + step_rot);
            mutants.push(m);
            let mut m = c;
            m.rotation = normalize_rotation(m.rotation - step_rot);
            mutants.push(m);
        }

        let est_w = (c.scale_x * NATIVE_SIZE * inv_px).min(max_w);
        let est_h = (c.scale_y * NATIVE_SIZE * inv_px).min(max_h);
        let est_work = est_w * est_h * mutants.len() as f32;
        if est_work < REFINE_PAR_PIXEL_THRESHOLD {
            score_batch_cpu_serial_into(target, state, mutants, m_scores);
        } else {
            score_batch_cpu_into(target, state, mutants, m_scores);
        }

        if let Some(mi) = best_index(m_scores) {
            if m_scores[mi].gain > best_score.gain + 1e-3 {
                let old = best_cand;
                let new = mutants[mi];
                best_cand = new;
                best_score = m_scores[mi];

                // Hooke-Jeeves pattern move: extrapolate along the winning step.
                let drot = ((new.rotation - old.rotation + 540.0) % 360.0) - 180.0;
                let extrap = Candidate {
                    kind: new.kind,
                    x: (new.x + (new.x - old.x)).clamp(-POS_LIMIT, POS_LIMIT),
                    y: (new.y + (new.y - old.y)).clamp(-POS_LIMIT, POS_LIMIT),
                    scale_x: (new.scale_x * (new.scale_x / old.scale_x)).clamp(0.004, 4.0),
                    scale_y: (new.scale_y * (new.scale_y / old.scale_y)).clamp(0.004, 4.0),
                    rotation: normalize_rotation(new.rotation + drot),
                };
                let extrap_score = score_candidate_cpu(target, state, &extrap);
                if extrap_score.covered > 0
                    && extrap_score.gain.is_finite()
                    && extrap_score.gain > best_score.gain + 1e-3
                {
                    best_cand = extrap;
                    best_score = extrap_score;
                }
                continue;
            }
        }

        step_pos *= 0.5;
        step_scale *= 0.5;
        step_rot *= 0.5;
    }
    (best_cand, best_score)
}

/// Replays finished layers into a fresh `CanvasState` (for verification and
/// compaction tests).
#[cfg(test)]
fn replay_state(target: &TargetCanvas, layers: &[ShapeLayer]) -> CanvasState {
    let mut state = CanvasState::new(target);
    for l in layers {
        apply_layer(target, &mut state, l);
    }
    state
}

/// Evaluates the unweighted RMSE of `active_indices` directly via top-down
/// strip-parallel rasterization with early-out, avoiding `CanvasState`
/// allocation and intermediate pixel overwrites.
fn eval_trial_rmse_parallel(
    target: &TargetCanvas,
    scans: &[Option<ShapeScanline>],
    colors_f32: &[[f32; 3]],
    active_indices: &[usize],
) -> f32 {
    if target.opaque_count == 0 {
        return 0.0;
    }
    const STRIP_H: usize = 16;
    let width = target.width as usize;
    let height = target.height as usize;
    let n_strips = (height + STRIP_H - 1) / STRIP_H;
    let bg = target.background;
    let target_rgb = target.target_rgb.as_slice();
    let target_t2 = target.target_t2.as_slice();
    let opaque = target.opaque.as_slice();

    let strip_energies: Vec<f64> = (0..n_strips)
        .into_par_iter()
        .map_init(
            || vec![u32::MAX; STRIP_H * width],
            |strip_top, s| {
                let sy0 = s * STRIP_H;
                let sy1 = (sy0 + STRIP_H).min(height);
                let strip_len = (sy1 - sy0) * width;
                let top = &mut strip_top[..strip_len];
                top.fill(u32::MAX);

                let mut remaining = strip_len;
                for &li in active_indices.iter().rev() {
                    let Some(scan) = scans[li] else {
                        continue;
                    };
                    if scan.y1 <= sy0 || scan.y0 >= sy1 {
                        continue;
                    }
                    let ry0 = scan.y0.max(sy0);
                    let ry1 = scan.y1.min(sy1);
                    let li_u32 = li as u32;
                    for py in ry0..ry1 {
                        if let Some((ix0, ix1)) = scan.row_span(py) {
                            let row = (py - sy0) * width;
                            for p in (row + ix0)..(row + ix1) {
                                if top[p] == u32::MAX {
                                    top[p] = li_u32;
                                    remaining -= 1;
                                }
                            }
                        }
                    }
                    if remaining == 0 {
                        break;
                    }
                }

                let base = sy0 * width;
                let mut plain_energy = 0.0f64;
                match bg {
                    BackgroundMode::Solid(bg_u8) => {
                        let bgf = [bg_u8[0] as f32, bg_u8[1] as f32, bg_u8[2] as f32];
                        for p in 0..strip_len {
                            let ti = top[p];
                            let c = if ti != u32::MAX {
                                colors_f32[ti as usize]
                            } else {
                                bgf
                            };
                            let t = target_rgb[base + p];
                            let dr = t[0] - c[0];
                            let dg = t[1] - c[1];
                            let db = t[2] - c[2];
                            plain_energy += (dr * dr + dg * dg + db * db) as f64;
                        }
                    }
                    BackgroundMode::Transparent => {
                        for p in 0..strip_len {
                            let gp = base + p;
                            if !opaque[gp] {
                                continue;
                            }
                            let ti = top[p];
                            if ti != u32::MAX {
                                let c = colors_f32[ti as usize];
                                let t = target_rgb[gp];
                                let dr = t[0] - c[0];
                                let dg = t[1] - c[1];
                                let db = t[2] - c[2];
                                plain_energy += (dr * dr + dg * dg + db * db) as f64;
                            } else {
                                plain_energy += target_t2[gp] as f64;
                            }
                        }
                    }
                }
                plain_energy
            },
        )
        .collect();

    let total_plain: f64 = strip_energies.iter().sum();
    ((total_plain.max(0.0)) / (3.0 * target.opaque_count as f64)).sqrt() as f32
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
#[cfg(test)]
pub(crate) fn compact_layers(
    target: &TargetCanvas,
    layers: &[ShapeLayer],
    ratio: f32,
    max_rounds: usize,
) -> (Vec<ShapeLayer>, CompactionStats) {
    let initial_state = CanvasState::new(target);
    let before_state = replay_state(target, layers);
    compact_layers_with_state(
        target,
        layers,
        initial_state.energy,
        before_state.energy,
        before_state.rmse(),
        ratio,
        max_rounds,
    )
}

fn compact_layers_with_state(
    target: &TargetCanvas,
    layers: &[ShapeLayer],
    initial_energy_raw: f64,
    base_energy: f64,
    before_rmse: f32,
    ratio: f32,
    max_rounds: usize,
) -> (Vec<ShapeLayer>, CompactionStats) {
    let initial_energy = initial_energy_raw.max(1e-12);
    let before_count = layers.len();
    let max_rmse_after = before_rmse * 1.015 + 1e-4;
    let avg_gain = ((initial_energy - base_energy).max(0.0)) / before_count.max(1) as f64;
    let threshold = ratio as f64 * avg_gain.max(initial_energy * 1e-9);
    let debug_compact = std::env::var_os("FVR_DEBUG_COMPACT").is_some();

    let scans: Vec<Option<ShapeScanline>> = layers
        .iter()
        .map(|l| ShapeScanline::from_layer(l, target.width, target.height, target.px_size))
        .collect();
    let colors_f32: Vec<[f32; 3]> = layers
        .iter()
        .map(|l| [l.color[0] as f32, l.color[1] as f32, l.color[2] as f32])
        .collect();

    const STRIP_H: usize = 16;
    let width = target.width as usize;
    let height = target.height as usize;
    let n_strips = (height + STRIP_H - 1) / STRIP_H;
    let n_layers = layers.len();
    let bg = target.background;
    let target_rgb = target.target_rgb.as_slice();
    let target_t2 = target.target_t2.as_slice();
    let opaque = target.opaque.as_slice();
    let weight = target.weight.as_slice();

    let mut active = vec![true; n_layers];
    let mut best_rmse = before_rmse;
    let mut costs = vec![f64::INFINITY; n_layers];
    let mut active_idx: Vec<usize> = Vec::with_capacity(n_layers);
    let mut eligible: Vec<(f64, usize)> = Vec::with_capacity(n_layers);
    let mut trial = vec![false; n_layers];
    let mut trial_idx: Vec<usize> = Vec::with_capacity(n_layers);

    for _round in 0..max_rounds {
        active_idx.clear();
        for i in 0..n_layers {
            if active[i] {
                active_idx.push(i);
            }
        }
        if active_idx.len() <= 2 {
            break;
        }

        // Compute topmost & second-topmost active layer and removal costs per
        // strip in parallel (strip buffers stay L1/L2 resident).
        let strip_costs: Vec<Vec<f64>> = (0..n_strips)
            .into_par_iter()
            .map_init(
                || (vec![u32::MAX; STRIP_H * width], vec![u32::MAX; STRIP_H * width]),
                |(strip_top, strip_second), s| {
                    let sy0 = s * STRIP_H;
                    let sy1 = (sy0 + STRIP_H).min(height);
                    let strip_len = (sy1 - sy0) * width;
                    let top = &mut strip_top[..strip_len];
                    let second = &mut strip_second[..strip_len];
                    top.fill(u32::MAX);
                    second.fill(u32::MAX);

                    let mut remaining_second = strip_len;
                    for &li in active_idx.iter().rev() {
                        let Some(scan) = scans[li] else {
                            continue;
                        };
                        if scan.y1 <= sy0 || scan.y0 >= sy1 {
                            continue;
                        }
                        let ry0 = scan.y0.max(sy0);
                        let ry1 = scan.y1.min(sy1);
                        let li_u32 = li as u32;
                        for py in ry0..ry1 {
                            if let Some((ix0, ix1)) = scan.row_span(py) {
                                let row = (py - sy0) * width;
                                for p in (row + ix0)..(row + ix1) {
                                    if top[p] == u32::MAX {
                                        top[p] = li_u32;
                                    } else if second[p] == u32::MAX {
                                        second[p] = li_u32;
                                        remaining_second -= 1;
                                    }
                                }
                            }
                        }
                        if remaining_second == 0 {
                            break;
                        }
                    }

                    let mut local_costs = vec![0.0f64; n_layers];
                    let base = sy0 * width;
                    match bg {
                        BackgroundMode::Solid(bg_u8) => {
                            let bgf = [bg_u8[0] as f32, bg_u8[1] as f32, bg_u8[2] as f32];
                            for p in 0..strip_len {
                                let ti = top[p];
                                if ti == u32::MAX {
                                    continue;
                                }
                                let li = ti as usize;
                                let gp = base + p;
                                let t = target_rgb[gp];
                                let w = weight[gp] as f64;
                                let top_c = colors_f32[li];
                                let d0 = t[0] - top_c[0];
                                let d1 = t[1] - top_c[1];
                                let d2 = t[2] - top_c[2];
                                let cur = w * (d0 * d0 + d1 * d1 + d2 * d2) as f64;
                                let si = second[p];
                                let below_c = if si != u32::MAX {
                                    colors_f32[si as usize]
                                } else {
                                    bgf
                                };
                                let e0 = t[0] - below_c[0];
                                let e1 = t[1] - below_c[1];
                                let e2 = t[2] - below_c[2];
                                let new = w * (e0 * e0 + e1 * e1 + e2 * e2) as f64;
                                local_costs[li] += new - cur;
                            }
                        }
                        BackgroundMode::Transparent => {
                            for p in 0..strip_len {
                                let ti = top[p];
                                if ti == u32::MAX {
                                    continue;
                                }
                                let li = ti as usize;
                                let gp = base + p;
                                let si = second[p];
                                if opaque[gp] {
                                    let t = target_rgb[gp];
                                    let w = weight[gp] as f64;
                                    let top_c = colors_f32[li];
                                    let d0 = t[0] - top_c[0];
                                    let d1 = t[1] - top_c[1];
                                    let d2 = t[2] - top_c[2];
                                    let cur = w * (d0 * d0 + d1 * d1 + d2 * d2) as f64;
                                    let new = if si != u32::MAX {
                                        let below_c = colors_f32[si as usize];
                                        let e0 = t[0] - below_c[0];
                                        let e1 = t[1] - below_c[1];
                                        let e2 = t[2] - below_c[2];
                                        w * (e0 * e0 + e1 * e1 + e2 * e2) as f64
                                    } else {
                                        w * target_t2[gp] as f64
                                    };
                                    local_costs[li] += new - cur;
                                } else if si == u32::MAX {
                                    // Dropping the last layer over a transparent pixel restores transparency.
                                    local_costs[li] -= weight[gp] as f64;
                                }
                            }
                        }
                    }
                    local_costs
                },
            )
            .collect();

        for &li in &active_idx {
            costs[li] = 0.0;
        }
        for sc in &strip_costs {
            for &li in &active_idx {
                costs[li] += sc[li];
            }
        }

        if debug_compact {
            let mut sorted: Vec<f64> = costs.iter().copied().filter(|c| c.is_finite()).collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let q = |p: f64| {
                sorted
                    .get(((sorted.len() as f64 * p) as usize).min(sorted.len().saturating_sub(1)))
                    .copied()
                    .unwrap_or(0.0)
            };
            eprintln!(
                "[compact] round {} active={} threshold={:.3e} min={:.3e} p10={:.3e} median={:.3e} avg_gain={:.3e}",
                _round,
                active_idx.len(),
                threshold,
                q(0.0),
                q(0.10),
                q(0.50),
                avg_gain
            );
        }

        eligible.clear();
        for &li in &active_idx {
            if costs[li] <= threshold {
                eligible.push((costs[li], li));
            }
        }
        if eligible.is_empty() {
            break;
        }
        eligible.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let max_batch = (((active_idx.len() as f32) * 0.30).ceil() as usize).max(1);
        eligible.truncate(max_batch);

        // Find the largest prefix of low-cost layers whose removal keeps the
        // real RMSE within tolerance; halving search.
        let mut accepted = false;
        let mut take = eligible.len();
        while take > 0 {
            trial.copy_from_slice(&active);
            for &(_, li) in eligible.iter().take(take) {
                trial[li] = false;
            }
            trial_idx.clear();
            for i in 0..n_layers {
                if trial[i] {
                    trial_idx.push(i);
                }
            }
            let trial_rmse = eval_trial_rmse_parallel(target, &scans, &colors_f32, &trial_idx);
            if trial_rmse <= max_rmse_after {
                active.copy_from_slice(&trial);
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

    let best_layers: Vec<ShapeLayer> = layers
        .iter()
        .enumerate()
        .filter(|(i, _)| active[*i])
        .map(|(_, l)| l.clone())
        .collect();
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
            mode: GenerationMode::Iterative,
            shape_count: 24,
            preset: QualityPreset::Draft,
            enabled: ShapeSelection::all(),
            background,
            edge_emphasis: DEFAULT_EDGE_EMPHASIS,
            smooth_bias: true,
            compact: false,
            auto_stop: false,
            structured: false,
        }
    }

    fn run(source: &RgbaImage, config: &GenerationConfig) -> GenerationOutcome {
        let cancel = AtomicBool::new(false);
        generate(source, config, &cancel, &mut |_| {})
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
    fn deterministic_without_seed() {
        let img = synthetic_image(48, 48);
        let config = draft_config(BackgroundMode::Solid([0, 0, 0]));
        let a = run(&img, &config);
        let b = run(&img, &config);
        assert_eq!(a.layers.len(), b.layers.len());
        assert_eq!(a.layers, b.layers);
        assert_eq!(a.rmse.to_bits(), b.rmse.to_bits());
    }

    #[test]
    fn cancellation_before_start_returns_nothing() {
        let img = synthetic_image(48, 48);
        let config = draft_config(BackgroundMode::Solid([0, 0, 0]));
        let cancel = AtomicBool::new(true);
        let out = generate(&img, &config, &cancel, &mut |_| {});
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
        let out = generate(&img, &config, &cancel, &mut |p| reports.push((p.done, p.rmse, p.snapshot.len())));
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
            mode: GenerationMode::Iterative,
            shape_count: shapes,
            preset: QualityPreset::Draft,
            enabled: ShapeSelection::all(),
            background: BackgroundMode::Solid([15, 15, 15]),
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
