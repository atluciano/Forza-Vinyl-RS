//! Forza Vinyl RS — desktop app.
//!
//! GUI (eframe/egui 0.38) around `forza-vinyl-core`: import an image, geometrize
//! it into native Forza shapes, preview the vinyl group on an empty canvas
//! (transparent / solid background, original vs. reconstructed vs. overlay)
//! and export `.3so` (ForzaLiveryStudio), `shapes.json` and preview PNGs.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

use eframe::egui::{
    self, Align, Align2, Color32, ColorImage, CornerRadius, FontId, Layout, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use image::RgbaImage;

use forza_vinyl_core::direct::{self, DetectedGame, ExportReport};
use forza_vinyl_core::export::{save_png, write_shapes_json, ShapesMeta};
use forza_vinyl_core::fls::write_3so;
use forza_vinyl_core::model::{BackgroundMode, VinylGroup};
use forza_vinyl_core::raster::render_layers;
use forza_vinyl_core::target::source_preview;
use forza_vinyl_core::{
    generate, CompactionStats, GenerationConfig, GenerationMode, GenerationOutcome, Progress,
    QualityPreset, ShapeKind, ShapeSelection, DEFAULT_EDGE_EMPHASIS, MAX_SHAPES,
};

const APP_TITLE: &str = "Forza Vinyl RS";
const DISPLAY_PREVIEW_RES: u32 = 768;
const EXPORT_PREVIEW_RES: u32 = 1024;
const ORIGINAL_PREVIEW_RES: u32 = 768;
const LEFT_PANEL_WIDTH: f32 = 368.0;

const ACCENT: Color32 = Color32::from_rgb(255, 118, 64);
const ACCENT_SOFT: Color32 = Color32::from_rgb(255, 168, 120);
const ACCENT_TEXT: Color32 = Color32::from_rgb(20, 14, 8);
const BG_PANEL: Color32 = Color32::from_rgb(18, 18, 24);
const BG_CARD: Color32 = Color32::from_rgb(28, 28, 37);
const BG_TRACK: Color32 = Color32::from_rgb(15, 15, 20);
const BORDER_CARD: Color32 = Color32::from_rgb(48, 48, 62);
const BG_CANVAS: Color32 = Color32::from_rgb(12, 12, 16);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(238, 238, 245);
const TEXT_WEAK: Color32 = Color32::from_rgb(152, 152, 168);
const OK_GREEN: Color32 = Color32::from_rgb(120, 220, 150);
const ERR_RED: Color32 = Color32::from_rgb(255, 120, 120);
const WARN_YELLOW: Color32 = Color32::from_rgb(255, 208, 110);

// ---------------------------------------------------------------------------
// Small state types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum CanvasDisplayBg {
    Checker,
    White,
    Black,
    Gray,
    Custom,
}

impl CanvasDisplayBg {
    fn key(self) -> &'static str {
        match self {
            CanvasDisplayBg::Checker => "checker",
            CanvasDisplayBg::White => "white",
            CanvasDisplayBg::Black => "black",
            CanvasDisplayBg::Gray => "gray",
            CanvasDisplayBg::Custom => "custom",
        }
    }

    fn from_key(s: &str) -> Self {
        match s {
            "white" => CanvasDisplayBg::White,
            "black" => CanvasDisplayBg::Black,
            "gray" => CanvasDisplayBg::Gray,
            "custom" => CanvasDisplayBg::Custom,
            _ => CanvasDisplayBg::Checker,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    Original,
    Reconstructed,
    Overlay,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BgMode {
    Transparent,
    Solid,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StatusKind {
    Info,
    Success,
    Error,
}

struct Status {
    text: String,
    kind: StatusKind,
}

impl Status {
    fn info(text: impl Into<String>) -> Self {
        Self { text: text.into(), kind: StatusKind::Info }
    }
    fn success(text: impl Into<String>) -> Self {
        Self { text: text.into(), kind: StatusKind::Success }
    }
    fn error(text: impl Into<String>) -> Self {
        Self { text: text.into(), kind: StatusKind::Error }
    }
    fn color(&self) -> Color32 {
        match self.kind {
            StatusKind::Info => TEXT_WEAK,
            StatusKind::Success => OK_GREEN,
            StatusKind::Error => ERR_RED,
        }
    }
}

#[derive(Clone)]
struct LoadedImage {
    path: PathBuf,
    file_name: String,
    stem: String,
    image: RgbaImage,
}

#[derive(Default)]
struct AppTextures {
    original: Option<TextureHandle>,
    reconstructed: Option<TextureHandle>,
    live: Option<TextureHandle>,
}

struct RunningJob {
    rx: Receiver<WorkerMsg>,
    cancel: Arc<AtomicBool>,
    fingerprint: u64,
    source_name: String,
    source_stem: String,
    config: GenerationConfig,
    done: usize,
    total: usize,
    rmse: f32,
    elapsed_ms: u64,
}

enum WorkerMsg {
    Progress(Progress),
    Done {
        outcome: GenerationOutcome,
        group: VinylGroup,
        preview: RgbaImage,
    },
}

struct ResultState {
    group: VinylGroup,
    rmse: f32,
    elapsed_ms: u64,
    backend: String,
    cancelled: bool,
    completed: bool,
    requested: usize,
    source_name: String,
    source_stem: String,
    config: GenerationConfig,
    fingerprint: u64,
    compaction: Option<CompactionStats>,
}

/// Persisted settings (`%APPDATA%/forza-vinyl-rs/settings.json`).
#[derive(serde::Serialize, serde::Deserialize, Default, Clone)]
struct PersistedSettings {
    #[serde(default)]
    fls_exe: Option<String>,
    #[serde(default)]
    last_dir: Option<String>,
    #[serde(default)]
    shape_count: Option<usize>,
    #[serde(default)]
    preset: Option<QualityPreset>,
    #[serde(default)]
    bg_mode: Option<String>,
    #[serde(default)]
    bg_color: Option<[u8; 3]>,
    #[serde(default)]
    mode: Option<GenerationMode>,
    #[serde(default)]
    enabled: Option<ShapeSelection>,
    #[serde(default)]
    display_bg: Option<String>,
    #[serde(default)]
    display_bg_custom: Option<[u8; 3]>,
    #[serde(default)]
    edge_emphasis: Option<f32>,
    #[serde(default)]
    smooth_bias: Option<bool>,
    #[serde(default)]
    compact: Option<bool>,
    #[serde(default)]
    auto_stop: Option<bool>,
    #[serde(default)]
    structured: Option<bool>,
    #[serde(default)]
    export_game_key: Option<String>,
}

struct UiConfig {
    mode: GenerationMode,
    shape_count: usize,
    preset: QualityPreset,
    enabled: ShapeSelection,
    bg_mode: BgMode,
    bg_color: [u8; 3],
    view_mode: ViewMode,
    display_bg: CanvasDisplayBg,
    display_bg_custom: [u8; 3],
    edge_emphasis: f32,
    smooth_bias: bool,
    compact: bool,
    auto_stop: bool,
    structured: bool,
}

impl UiConfig {
    fn background(&self) -> BackgroundMode {
        match self.bg_mode {
            BgMode::Transparent => BackgroundMode::Transparent,
            BgMode::Solid => BackgroundMode::Solid(self.bg_color),
        }
    }
}

#[derive(Default)]
struct Actions {
    open_image: bool,
    generate: bool,
    cancel: bool,
    save_3so: bool,
    save_preview: bool,
    save_json: bool,
    open_fls: bool,
    pick_fls: bool,
    clear_fls: bool,
    redetect_games: bool,
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

struct ForzaVinylApp {
    source: Option<LoadedImage>,
    config: UiConfig,
    job: Option<RunningJob>,
    result: Option<ResultState>,
    textures: AppTextures,
    fls_exe: Option<PathBuf>,
    last_dir: Option<PathBuf>,
    status: Status,
    zoom: f32,
    pan: Vec2,
    curtain: f32,
    dragging_curtain: bool,
    original_key: Option<(PathBuf, BgMode, [u8; 3])>,
    last_persisted_json: String,
    games: Vec<DetectedGame>,
    selected_game: Option<String>,
    export_confirm: Option<usize>,
    export_report: Option<ExportReport>,
}

impl ForzaVinylApp {
    fn new(cc: &eframe::CreationContext<'_>, initial_image: Option<PathBuf>) -> Self {
        let ctx = cc.egui_ctx.clone();
        install_theme(&ctx);

        let persisted = load_persisted_settings();
        let config = UiConfig {
            mode: persisted.mode.unwrap_or(GenerationMode::Iterative),
            shape_count: persisted.shape_count.unwrap_or(1500).clamp(1, MAX_SHAPES),
            preset: persisted.preset.unwrap_or(QualityPreset::Balanced),
            enabled: persisted.enabled.unwrap_or_else(ShapeSelection::all),
            bg_mode: match persisted.bg_mode.as_deref() {
                Some("solid") => BgMode::Solid,
                _ => BgMode::Transparent,
            },
            bg_color: persisted.bg_color.unwrap_or([24, 24, 30]),
            view_mode: ViewMode::Original,
            display_bg: CanvasDisplayBg::from_key(persisted.display_bg.as_deref().unwrap_or("checker")),
            display_bg_custom: persisted.display_bg_custom.unwrap_or([70, 70, 84]),
            edge_emphasis: persisted.edge_emphasis.unwrap_or(DEFAULT_EDGE_EMPHASIS).clamp(0.0, 8.0),
            smooth_bias: persisted.smooth_bias.unwrap_or(true),
            compact: persisted.compact.unwrap_or(true),
            auto_stop: persisted.auto_stop.unwrap_or(true),
            structured: persisted.structured.unwrap_or(true),
        };
        let fls_exe = persisted.fls_exe.as_ref().map(PathBuf::from).filter(|p| p.is_file());
        let last_dir = persisted.last_dir.as_ref().map(PathBuf::from).filter(|p| p.is_dir());

        // Detect installed Forza titles + saves once at startup (read-only).
        let games = direct::detect_installed_games();
        let selected_game = persisted
            .export_game_key
            .clone()
            .filter(|key| games.iter().any(|g| &g.key() == key))
            .or_else(|| games.iter().find(|g| g.has_save()).map(|g| g.key()));

        let status = Status::info(format!(
            "Pronto — motor determinístico em CPU ({} threads).",
            cpu_thread_count()
        ));

        let mut app = Self {
            source: None,
            config,
            job: None,
            result: None,
            textures: AppTextures::default(),
            fls_exe,
            last_dir,
            status,
            zoom: 1.0,
            pan: Vec2::ZERO,
            curtain: 0.5,
            dragging_curtain: false,
            original_key: None,
            last_persisted_json: String::new(),
            games,
            selected_game,
            export_confirm: None,
            export_report: None,
        };
        app.last_persisted_json = serde_json::to_string(&app.persisted_snapshot()).unwrap_or_default();
        if let Some(path) = initial_image {
            app.load_source(path, &ctx);
        }
        app
    }

    // -------------------- settings persistence --------------------

    fn persisted_snapshot(&self) -> PersistedSettings {
        PersistedSettings {
            fls_exe: self.fls_exe.as_ref().map(|p| p.to_string_lossy().to_string()),
            last_dir: self.last_dir.as_ref().map(|p| p.to_string_lossy().to_string()),
            shape_count: Some(self.config.shape_count),
            preset: Some(self.config.preset),
            bg_mode: Some(match self.config.bg_mode {
                BgMode::Transparent => "transparent".to_string(),
                BgMode::Solid => "solid".to_string(),
            }),
            bg_color: Some(self.config.bg_color),
            mode: Some(self.config.mode),
            enabled: Some(self.config.enabled),
            display_bg: Some(self.config.display_bg.key().to_string()),
            display_bg_custom: Some(self.config.display_bg_custom),
            edge_emphasis: Some(self.config.edge_emphasis),
            smooth_bias: Some(self.config.smooth_bias),
            compact: Some(self.config.compact),
            auto_stop: Some(self.config.auto_stop),
            structured: Some(self.config.structured),
            export_game_key: self.selected_game.clone(),
        }
    }

    fn persist_if_changed(&mut self) {
        let json = serde_json::to_string(&self.persisted_snapshot()).unwrap_or_default();
        if json != self.last_persisted_json {
            self.last_persisted_json = json.clone();
            if let Some(dir) = settings_dir() {
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::fs::write(dir.join("settings.json"), json);
            }
        }
    }

    // -------------------- generation config --------------------

    fn generation_config(&self) -> GenerationConfig {
        let mut enabled = self.config.enabled;
        if !enabled.any() {
            enabled = ShapeSelection::all();
        }
        GenerationConfig {
            mode: self.config.mode,
            shape_count: self.config.shape_count.clamp(1, MAX_SHAPES),
            preset: self.config.preset,
            enabled,
            background: self.config.background(),
            edge_emphasis: self.config.edge_emphasis.clamp(0.0, 8.0),
            smooth_bias: self.config.smooth_bias,
            compact: self.config.compact,
            auto_stop: self.config.auto_stop,
            structured: self.config.structured,
        }
    }

    fn config_fingerprint(config: &GenerationConfig) -> u64 {
        let mut h = DefaultHasher::new();
        format!(
            "{:?}|{}|{:?}|{:?}|{:?}|{}|{}|{}|{}|{}",
            config.mode,
            config.shape_count,
            config.preset,
            config.enabled,
            config.background,
            config.edge_emphasis,
            config.smooth_bias,
            config.compact,
            config.auto_stop,
            config.structured
        )
        .hash(&mut h);
        h.finish()
    }

    fn result_is_stale(&self) -> bool {
        match &self.result {
            Some(r) => r.fingerprint != Self::config_fingerprint(&self.generation_config()),
            None => false,
        }
    }

    // -------------------- image loading --------------------

    fn pick_and_load_image(&mut self, ctx: &egui::Context) {
        let mut dialog = rfd::FileDialog::new()
            .set_title("Abrir imagem")
            .add_filter("Imagens", &["png", "jpg", "jpeg", "webp", "bmp"])
            .add_filter("PNG", &["png"]);
        if let Some(dir) = &self.last_dir {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.load_source(path, ctx);
        }
    }

    fn load_source(&mut self, path: PathBuf, ctx: &egui::Context) {
        if self.job.is_some() {
            self.status = Status::error("Aguarde a geração atual terminar (ou cancele) antes de trocar a imagem.");
            return;
        }
        match load_rgba(&path) {
            Ok(image) => {
                let file_name = path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "imagem".to_string());
                let stem = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "vinyl".to_string());
                let (w, h) = (image.width(), image.height());
                self.last_dir = path.parent().map(|p| p.to_path_buf());
                self.source = Some(LoadedImage {
                    path,
                    file_name: file_name.clone(),
                    stem,
                    image,
                });
                self.result = None;
                self.textures.reconstructed = None;
                self.textures.live = None;
                self.original_key = None;
                self.config.view_mode = ViewMode::Original;
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
                self.sync_original_texture(ctx);
                self.status = Status::success(format!("Imagem carregada: {file_name} ({w}x{h})"));
            }
            Err(err) => {
                self.status = Status::error(format!("Não foi possível abrir a imagem: {err}"));
            }
        }
    }

    fn sync_original_texture(&mut self, ctx: &egui::Context) {
        let Some(src) = self.source.as_ref() else {
            self.original_key = None;
            return;
        };
        let key = (src.path.clone(), self.config.bg_mode, self.config.bg_color);
        if self.original_key.as_ref() == Some(&key) {
            return;
        }
        let preview = source_preview(&src.image, ORIGINAL_PREVIEW_RES, self.config.background());
        let color_img = ColorImage::from_rgba_unmultiplied([preview.width() as usize, preview.height() as usize], preview.as_raw());
        match &mut self.textures.original {
            Some(tex) => tex.set(color_img, TextureOptions::LINEAR),
            None => self.textures.original = Some(ctx.load_texture("original", color_img, TextureOptions::LINEAR)),
        }
        self.original_key = Some(key);
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        if let Some(path) = dropped.into_iter().next() {
            let ok = path
                .extension()
                .map(|e| matches!(e.to_string_lossy().to_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp"))
                .unwrap_or(false);
            if ok {
                self.load_source(path, ctx);
            } else {
                self.status = Status::error("Formato não suportado. Use PNG, JPG, WebP ou BMP.");
            }
        }
    }

    // -------------------- generation --------------------

    fn start_generation(&mut self, ctx: &egui::Context) {
        if self.job.is_some() {
            return;
        }
        let Some(src) = self.source.clone() else {
            self.status = Status::error("Abra uma imagem antes de geometrizar.");
            return;
        };
        let config = self.generation_config();
        let fingerprint = Self::config_fingerprint(&config);
        let project_name = sanitize_file_stem(&src.stem);
        let source_name = src.file_name.clone();
        let source_stem = src.stem.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<WorkerMsg>();
        let worker_ctx = ctx.clone();
        let worker_cancel = cancel.clone();
        let worker_config = config.clone();

        std::thread::spawn(move || {
            let progress_tx = tx.clone();
            let progress_ctx = worker_ctx.clone();
            let mut on_progress = move |p: Progress| {
                let _ = progress_tx.send(WorkerMsg::Progress(p));
                progress_ctx.request_repaint();
            };
            let outcome = generate(&src.image, &worker_config, &worker_cancel, &mut on_progress);
            let group = VinylGroup::new(project_name, outcome.layers.clone());
            let preview = if group.layers.is_empty() {
                RgbaImage::new(8, 8)
            } else {
                render_layers(&group.layers, DISPLAY_PREVIEW_RES, BackgroundMode::Transparent)
            };
            if tx.send(WorkerMsg::Done { outcome, group, preview }).is_ok() {
                worker_ctx.request_repaint();
            }
        });

        self.job = Some(RunningJob {
            rx,
            cancel,
            fingerprint,
            source_name,
            source_stem,
            config: config.clone(),
            done: 0,
            total: config.effective_shape_count(),
            rmse: 0.0,
            elapsed_ms: 0,
        });
        self.textures.live = None;
        self.config.view_mode = ViewMode::Reconstructed;
        self.dragging_curtain = false;
        self.status = Status::info("Geometrizando… isso pode levar alguns segundos.");
    }

    fn cancel_generation(&mut self) {
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Relaxed);
            self.status = Status::info("Cancelando… mantendo as formas já geradas.");
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        let mut done_msg: Option<(GenerationOutcome, VinylGroup, RgbaImage)> = None;
        let mut fail_msg: Option<String> = None;

        if let Some(job) = self.job.as_mut() {
            loop {
                match job.rx.try_recv() {
                    Ok(WorkerMsg::Progress(p)) => {
                        job.done = p.done;
                        job.total = p.total;
                        job.rmse = p.rmse;
                        job.elapsed_ms = p.elapsed_ms;
                        let img = ColorImage::from_rgba_unmultiplied([p.work_res as usize, p.work_res as usize], &p.snapshot);
                        match &mut self.textures.live {
                            Some(tex) => tex.set(img, TextureOptions::LINEAR),
                            None => self.textures.live = Some(ctx.load_texture("live", img, TextureOptions::LINEAR)),
                        }
                    }
                    Ok(WorkerMsg::Done { outcome, group, preview }) => {
                        done_msg = Some((outcome, group, preview));
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        fail_msg = Some("a thread de geração terminou inesperadamente".to_string());
                        break;
                    }
                }
            }
        }

        if let Some((outcome, group, preview)) = done_msg {
            let Some(job) = self.job.take() else { return };
            self.textures.live = None;
            if group.layers.is_empty() {
                if outcome.cancelled {
                    self.status = Status::info("Geração cancelada antes de produzir formas.");
                } else {
                    self.status = Status::error("Nenhuma forma foi gerada (imagem vazia?).");
                }
                return;
            }
            let img = ColorImage::from_rgba_unmultiplied([preview.width() as usize, preview.height() as usize], preview.as_raw());
            let tex = ctx.load_texture("reconstructed", img, TextureOptions::LINEAR);
            self.textures.reconstructed = Some(tex);
            self.config.view_mode = ViewMode::Reconstructed;

            let layers = group.layers.len();
            self.result = Some(ResultState {
                group,
                rmse: outcome.rmse,
                elapsed_ms: outcome.elapsed_ms,
                backend: outcome.backend_used.clone(),
                cancelled: outcome.cancelled,
                completed: outcome.completed,
                requested: outcome.shape_count_requested,
                source_name: job.source_name.clone(),
                source_stem: job.source_stem.clone(),
                config: job.config.clone(),
                fingerprint: job.fingerprint,
                compaction: outcome.compaction.clone(),
            });

            let secs = outcome.elapsed_ms as f64 / 1000.0;
            let compact_note = outcome
                .compaction
                .as_ref()
                .filter(|c| c.removed > 0)
                .map(|c| format!(" ({} → {} camadas após compactação)", c.before_count, c.after_count))
                .unwrap_or_default();
            self.status = if outcome.cancelled {
                Status::info(format!(
                    "Cancelado: {layers} formas parciais em {secs:.1}s{compact_note} — dá para exportar o resultado parcial."
                ))
            } else if outcome.completed {
                Status::success(format!(
                    "Pronto: {layers} formas em {secs:.1}s{compact_note} ({})",
                    short_backend(&outcome.backend_used)
                ))
            } else if layers < outcome.shape_count_requested && outcome.rmse > 0.0 {
                Status::success(format!(
                    "Pronto: {layers} formas (limite {}; parada por ganho marginal){compact_note} em {secs:.1}s.",
                    outcome.shape_count_requested
                ))
            } else {
                Status::success(format!(
                    "Convergiu com {layers}/{} formas em {secs:.1}s{compact_note} — erro restante baixo.",
                    outcome.shape_count_requested
                ))
            };
        } else if let Some(err) = fail_msg {
            self.job = None;
            self.textures.live = None;
            self.status = Status::error(format!("Falha na geração: {err}"));
        }
    }

    // -------------------- export actions --------------------

    fn default_export_stem(&self) -> String {
        let stem = self
            .result
            .as_ref()
            .map(|r| r.source_stem.clone())
            .or_else(|| self.source.as_ref().map(|s| s.stem.clone()))
            .unwrap_or_else(|| "vinyl".to_string());
        sanitize_file_stem(&stem)
    }

    fn default_export_dir(&self) -> PathBuf {
        self.last_dir.clone().unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
    }

    fn remember_dir(&mut self, path: &Path) {
        if let Some(parent) = path.parent() {
            self.last_dir = Some(parent.to_path_buf());
        }
    }

    fn action_save_3so(&mut self) {
        let Some(result) = &self.result else { return };
        let file_name = format!("{}.3so", self.default_export_stem());
        let mut dialog = rfd::FileDialog::new()
            .set_title("Salvar projeto ForzaLiveryStudio")
            .add_filter("ForzaLiveryStudio (.3so)", &["3so"])
            .set_file_name(&file_name)
            .set_directory(self.default_export_dir());
        if let Some(dir) = &self.last_dir {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else { return };
        let path = ensure_extension(path, "3so");
        let group = result.group.clone();
        let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        match write_3so(&group, &path) {
            Ok(()) => {
                self.remember_dir(&path);
                self.status = Status::success(format!("Projeto salvo: {} — abra no ForzaLiveryStudio e exporte para o jogo.", path.display()));
                let _ = name;
            }
            Err(err) => self.status = Status::error(format!("Erro ao salvar .3so: {err}")),
        }
    }

    fn action_save_preview(&mut self) {
        let Some(result) = &self.result else { return };
        let file_name = format!("{}.preview.png", self.default_export_stem());
        let mut dialog = rfd::FileDialog::new()
            .set_title("Salvar preview PNG (fundo transparente)")
            .add_filter("PNG", &["png"])
            .set_file_name(&file_name);
        if let Some(dir) = &self.last_dir {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else { return };
        let path = ensure_extension(path, "png");
        self.status = Status::info("Renderizando preview em 1024 px…");
        let img = render_layers(&result.group.layers, EXPORT_PREVIEW_RES, BackgroundMode::Transparent);
        match save_png(&img, &path) {
            Ok(()) => {
                self.remember_dir(&path);
                self.status = Status::success(format!("Preview salvo: {}", path.display()));
            }
            Err(err) => self.status = Status::error(format!("Erro ao salvar preview: {err}")),
        }
    }

    fn action_save_json(&mut self) {
        let Some(result) = &self.result else { return };
        let file_name = format!("{}.shapes.json", self.default_export_stem());
        let mut dialog = rfd::FileDialog::new()
            .set_title("Salvar shapes.json")
            .add_filter("JSON", &["json"])
            .set_file_name(&file_name);
        if let Some(dir) = &self.last_dir {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else { return };
        let path = ensure_extension(path, "json");
        let meta = ShapesMeta {
            source_name: result.source_name.clone(),
            preset: format!("{:?}", result.config.preset).to_lowercase(),
            mode: result.config.mode.key().to_string(),
            shape_count_requested: result.requested,
            elapsed_ms: result.elapsed_ms,
            rmse: result.rmse,
            backend: result.backend.clone(),
        };
        match write_shapes_json(&result.group, &meta, &path) {
            Ok(()) => {
                self.remember_dir(&path);
                self.status = Status::success(format!("shapes.json salvo: {}", path.display()));
            }
            Err(err) => self.status = Status::error(format!("Erro ao salvar shapes.json: {err}")),
        }
    }

    fn action_open_in_fls(&mut self) {
        let Some(result) = &self.result else { return };
        let Some(exe) = self.fls_exe.clone() else {
            self.status = Status::error("Selecione o executável do ForzaLiveryStudio primeiro.");
            return;
        };
        let temp_dir = std::env::temp_dir().join("forza-vinyl-rs");
        let _ = std::fs::create_dir_all(&temp_dir);
        let path = temp_dir.join(format!("{}.3so", self.default_export_stem()));
        if let Err(err) = write_3so(&result.group, &path) {
            self.status = Status::error(format!("Erro ao preparar o .3so: {err}"));
            return;
        }
        match std::process::Command::new(&exe).arg(&path).spawn() {
            Ok(_) => {
                self.status = Status::success(format!(
                    "Abrindo {} no ForzaLiveryStudio… No FLS use Export para gerar o container do jogo.",
                    path.display()
                ));
            }
            Err(err) => self.status = Status::error(format!("Não foi possível abrir o ForzaLiveryStudio: {err}")),
        }
    }

    fn action_pick_fls(&mut self) {
        let mut dialog = rfd::FileDialog::new().set_title("Selecionar ForzaLiveryStudio.exe").add_filter("Executável", &["exe"]);
        if let Some(exe) = &self.fls_exe {
            if let Some(dir) = exe.parent() {
                dialog = dialog.set_directory(dir);
            }
        }
        if let Some(path) = dialog.pick_file() {
            self.fls_exe = Some(path);
            self.status = Status::success("Executável do ForzaLiveryStudio configurado.");
        }
    }

    fn handle_actions(&mut self, actions: Actions, ctx: &egui::Context) {
        if actions.open_image {
            self.pick_and_load_image(ctx);
        }
        if actions.generate {
            self.start_generation(ctx);
        }
        if actions.cancel {
            self.cancel_generation();
        }
        if actions.save_3so {
            self.action_save_3so();
        }
        if actions.save_preview {
            self.action_save_preview();
        }
        if actions.save_json {
            self.action_save_json();
        }
        if actions.open_fls {
            self.action_open_in_fls();
        }
        if actions.pick_fls {
            self.action_pick_fls();
        }
        if actions.clear_fls {
            self.fls_exe = None;
            self.status = Status::info("Executável do ForzaLiveryStudio removido das configurações.");
        }
        if actions.redetect_games {
            self.games = direct::detect_installed_games();
            let selected_ok = self
                .selected_game
                .as_ref()
                .map(|k| self.games.iter().any(|g| &g.key() == k))
                .unwrap_or(false);
            if !selected_ok {
                self.selected_game = self.games.iter().find(|g| g.has_save()).map(|g| g.key());
            }
            let found: Vec<String> = self.games.iter().map(|g| g.display_name()).collect();
            self.status = if found.is_empty() {
                Status::info("Nenhum Forza Horizon instalado foi detectado (FH4, FH5 ou FH6).")
            } else {
                Status::success(format!("Jogos detectados: {}", found.join(" · ")))
            };
        }
    }

    /// Runs the direct export to the selected game (blocking, with backup).
    fn run_direct_export(&mut self, idx: usize) {
        let Some(game) = self.games.get(idx).cloned() else {
            return;
        };
        let Some(result) = self.result.as_ref() else {
            self.status = Status::error("Gere um grupo antes de exportar.");
            return;
        };
        self.status = Status::info(format!("Exportando para {}… (backup + escrita no save)", game.display_name()));
        match direct::export_group_to_game(&game, &result.group, &result.group.name) {
            Ok(report) => {
                self.status = Status::success(format!(
                    "Exportado para {} — container {} (backup em {}).",
                    game.display_name(),
                    report.container_name,
                    report
                        .backup_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "nenhum (arquivo novo)".to_string())
                ));
                self.export_report = Some(report);
            }
            Err(err) => {
                self.status = Status::error(format!("Falha na exportação direta: {err}"));
            }
        }
    }

    /// Confirmation and result windows for the direct export.
    fn export_dialogs(&mut self, ctx: &egui::Context) {
        if let Some(idx) = self.export_confirm {
            if let Some(game) = self.games.get(idx).cloned() {
                let mut confirm = false;
                let mut cancel = false;
                egui::Window::new("Exportar direto para o jogo")
                    .collapsible(false)
                    .resizable(false)
                    .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                    .show(ctx, |ui| {
                        ui.set_max_width(520.0);
                        ui.label(RichText::new(game.display_name()).strong().size(15.0).color(ACCENT_SOFT));
                        ui.add_space(4.0);
                        ui.label(RichText::new("Destino do save:").strong());
                        ui.label(RichText::new(game.save_label()).size(12.0));
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "• O jogo precisa estar fechado (o app recusa exportar com um Forza aberto).\n• Um backup dos arquivos atuais do save é feito antes de qualquer escrita.\n• Um container novo é criado; nenhum vinil existente é sobrescrito.\n• Exportação offline: nada é injetado no processo do jogo. Ainda assim, é uma ferramenta não oficial — use por sua conta e risco.",
                            )
                            .size(12.0)
                            .color(TEXT_WEAK),
                        );
                        if !game.note.is_empty() {
                            ui.add_space(4.0);
                            ui.label(RichText::new(&game.note).size(11.5).color(WARN_YELLOW));
                        }
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            let go = egui::Button::new(
                                RichText::new("Exportar para o jogo").strong().color(Color32::from_rgb(20, 14, 8)),
                            )
                            .fill(ACCENT);
                            if ui.add(go).clicked() {
                                confirm = true;
                            }
                            if ui.button("Cancelar").clicked() {
                                cancel = true;
                            }
                        });
                    });
                if confirm {
                    self.export_confirm = None;
                    self.run_direct_export(idx);
                } else if cancel {
                    self.export_confirm = None;
                }
            } else {
                self.export_confirm = None;
            }
        }

        if let Some(report) = self.export_report.clone() {
            let mut close = false;
            egui::Window::new("Exportação concluída")
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.set_max_width(560.0);
                    ui.label(RichText::new("Grupo exportado para o jogo").strong().size(15.0).color(OK_GREEN));
                    ui.add_space(4.0);
                    ui.label(format!("Jogo: {} ({})", report.title.label(), report.store.label()));
                    ui.label(format!("Container: {}", report.container_name));
                    ui.label(RichText::new(format!("Save: {}", report.save_dir.display())).size(12.0));
                    if let Some(backup) = &report.backup_dir {
                        ui.label(RichText::new(format!("Backup: {}", backup.display())).size(12.0));
                    }
                    ui.label(RichText::new(format!("Arquivos gravados: {}", report.files.len())).size(12.0));
                    ui.add_space(4.0);
                    ui.label(RichText::new(&report.note).size(12.0).color(WARN_YELLOW));
                    ui.add_space(8.0);
                    if ui.button("Fechar").clicked() {
                        close = true;
                    }
                });
            if close {
                self.export_report = None;
            }
        }
    }

    // -------------------- UI: top bar --------------------

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_centered(|ui| {
            ui.add_space(6.0);
            ui.label(RichText::new("FORZA").strong().size(19.0).color(Color32::WHITE));
            ui.add_space(-4.0);
            ui.label(RichText::new("VINYL RS").strong().size(19.0).color(ACCENT));

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(6.0);
                egui::Frame::new()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0, BORDER_CARD))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(egui::Margin::symmetric(10, 3))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("CPU · {} threads", cpu_thread_count()))
                                .size(12.0)
                                .color(OK_GREEN),
                        );
                    });
            });
        });
    }

    // -------------------- UI: status bar --------------------

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_centered(|ui| {
            ui.add_space(6.0);
            let color = self.status.color();
            ui.label(RichText::new(&self.status.text).size(12.0).color(color));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!("v{} · offline", forza_vinyl_core::VERSION))
                        .weak()
                        .size(11.5),
                );
            });
        });
    }

    // -------------------- UI: left side panel --------------------

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let mut actions = Actions::default();
        let running = self.job.is_some();

        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.add_space(10.0);
                ui.vertical(|ui| {
                    let inner_w = LEFT_PANEL_WIDTH - 24.0;
                    ui.set_width(inner_w);

                    // ---------- Card 1: Imagem ----------
                    ui_card(ui, |ui| {
                        ui.horizontal(|ui| {
                            section_title(ui, "IMAGEM");
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.add_enabled_ui(!running, |ui| {
                                    let btn_text = if self.source.is_some() { "Trocar…" } else { "Abrir imagem…" };
                                    let btn = egui::Button::new(RichText::new(btn_text).strong().size(12.5))
                                        .corner_radius(CornerRadius::same(6));
                                    if ui
                                        .add(btn)
                                        .on_hover_text("PNG, JPG, WebP ou BMP (ou arraste o arquivo para a janela)")
                                        .clicked()
                                    {
                                        actions.open_image = true;
                                    }
                                });
                            });
                        });

                        if let Some(src) = &self.source {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(&src.file_name).strong().color(TEXT_PRIMARY).size(13.0));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!("{}×{}", src.image.width(), src.image.height()))
                                            .size(11.5)
                                            .color(TEXT_WEAK),
                                    );
                                });
                            });
                        } else {
                            ui.label(
                                RichText::new("Arraste um PNG/JPG/WebP ou clique em Abrir imagem.")
                                    .size(12.0)
                                    .color(TEXT_WEAK),
                            );
                        }

                        ui.add_space(4.0);
                        ui.add_enabled_ui(!running, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Fundo").size(12.5).color(TEXT_WEAK));
                                ui.add_space(4.0);
                                let swatch_w = if self.config.bg_mode == BgMode::Solid { 46.0 } else { 0.0 };
                                let seg_w = (ui.available_width() - swatch_w).max(140.0);
                                segmented_bar(
                                    ui,
                                    &mut self.config.bg_mode,
                                    &[
                                        (
                                            BgMode::Transparent,
                                            "Transparente",
                                            "As formas cobrem só as áreas opacas do PNG; o resto fica transparente.",
                                        ),
                                        (
                                            BgMode::Solid,
                                            "Cor sólida",
                                            "A imagem é composta sobre a cor escolhida e o quadrado inteiro é pintado.",
                                        ),
                                    ],
                                    seg_w,
                                    26.0,
                                );
                                if self.config.bg_mode == BgMode::Solid {
                                    egui::color_picker::color_edit_button_srgb(ui, &mut self.config.bg_color);
                                }
                            });
                        });
                    });

                    ui.add_space(8.0);

                    // ---------- Card 2: Geração ----------
                    ui_card(ui, |ui| {
                        section_title(ui, "GERAÇÃO");

                        ui.add_enabled_ui(!running, |ui| {
                            // Full-width segmented mode selector.
                            let full_w = ui.available_width();
                            segmented_bar(
                                ui,
                                &mut self.config.mode,
                                &[
                                    (
                                        GenerationMode::Iterative,
                                        "Iterativo",
                                        "Otimizador determinístico — ideal para fotos, gradientes e ilustrações.",
                                    ),
                                    (
                                        GenerationMode::Vectorize,
                                        "Vetorizar",
                                        "Decomposição geométrica em mínimo de camadas — ideal para logos, brasões e letras.",
                                    ),
                                    (
                                        GenerationMode::Hybrid,
                                        "Híbrido",
                                        "Base vetorizada limpa + refinamento iterativo — ideal para logos com sombras ou gradientes.",
                                    ),
                                ],
                                full_w,
                                30.0,
                            );

                            let mode_hint = match self.config.mode {
                                GenerationMode::Iterative => "Fotos, gradientes e ilustrações gerais",
                                GenerationMode::Vectorize => "Logos, brasões e letras com o mínimo de camadas",
                                GenerationMode::Hybrid => "Base vetorial limpa + refinamento de sombras/detalhes",
                            };
                            ui.label(RichText::new(mode_hint).size(11.5).color(TEXT_WEAK));

                            ui.add_space(6.0);

                            // Qualidade
                            ui.horizontal(|ui| {
                                fixed_left_label(ui, 76.0, "Qualidade");
                                let combo_w = ui.available_width();
                                egui::ComboBox::from_id_salt("preset_combo")
                                    .width(combo_w)
                                    .selected_text(preset_label_with_res(self.config.preset))
                                    .show_ui(ui, |ui| {
                                        for preset in QualityPreset::ALL {
                                            ui.selectable_value(
                                                &mut self.config.preset,
                                                preset,
                                                preset_label_with_res(preset),
                                            );
                                        }
                                    });
                            });

                            ui.add_space(3.0);

                            // Limite de formas
                            let is_vec = self.config.mode == GenerationMode::Vectorize;
                            ui.horizontal(|ui| {
                                let lbl = if is_vec { "Máx. formas" } else { "Formas" };
                                fixed_left_label(ui, 76.0, lbl);
                                let val_w = 46.0;
                                let slider_w = (ui.available_width() - val_w - 8.0).max(80.0);
                                ui.scope(|ui| {
                                    ui.spacing_mut().slider_width = slider_w;
                                    ui.add(
                                        egui::Slider::new(&mut self.config.shape_count, 50..=MAX_SHAPES)
                                            .logarithmic(true)
                                            .show_value(false)
                                            .clamping(egui::SliderClamping::Always),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!("{}", self.config.shape_count))
                                            .strong()
                                            .size(13.0)
                                            .color(ACCENT_SOFT),
                                    );
                                });
                            });

                            ui.add_space(4.0);

                            // Collapsible advanced options (hidden by default to keep UI clean).
                            let custom_shapes = ShapeKind::ALL.iter().any(|&k| !self.config.enabled.is_enabled(k));
                            let adv_title = if custom_shapes {
                                "Opções avançadas  ·  personalizado"
                            } else {
                                "Opções avançadas"
                            };
                            egui::CollapsingHeader::new(RichText::new(adv_title).size(12.5).color(TEXT_WEAK))
                                .default_open(false)
                                .show(ui, |ui| {
                                    ui.add_space(2.0);
                                    ui.label(RichText::new("Primitivas nativas").size(12.0).color(ACCENT_SOFT));
                                    egui::Grid::new("primitives_grid")
                                        .num_columns(2)
                                        .spacing([8.0, 4.0])
                                        .show(ui, |ui| {
                                            for (idx, kind) in ShapeKind::ALL.iter().copied().enumerate() {
                                                let mut on = self.config.enabled.is_enabled(kind);
                                                let short = match kind {
                                                    ShapeKind::Square => "Square #101",
                                                    ShapeKind::Circle => "Circle #102",
                                                    ShapeKind::Triangle => "Triangle #103",
                                                    ShapeKind::RightTriangle => "Right tri. #104",
                                                };
                                                if ui
                                                    .checkbox(&mut on, RichText::new(short).size(12.0))
                                                    .on_hover_text(kind.label_pt())
                                                    .changed()
                                                {
                                                    self.config.enabled.set(kind, on);
                                                }
                                                if idx % 2 == 1 {
                                                    ui.end_row();
                                                }
                                            }
                                        });
                                    if !self.config.enabled.any() {
                                        ui.label(RichText::new("Nenhuma marcada: todas serão usadas.").weak().size(11.0));
                                    }

                                    ui.add_space(6.0);
                                    let iterative_opts = self.config.mode != GenerationMode::Vectorize;
                                    ui.add_enabled_ui(iterative_opts, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new("Contornos").size(12.0))
                                                .on_hover_text("Peso extra para bordas e letras no otimizador iterativo (0 desativa).");
                                            ui.add(
                                                egui::Slider::new(&mut self.config.edge_emphasis, 0.0..=5.0)
                                                    .fixed_decimals(1)
                                                    .show_value(true),
                                            );
                                        });
                                        ui.checkbox(
                                            &mut self.config.smooth_bias,
                                            RichText::new("Preferir formas suaves").size(12.0),
                                        )
                                        .on_hover_text("Prioriza círculos e quadrados nas propostas iterativas.");
                                        ui.checkbox(
                                            &mut self.config.structured,
                                            RichText::new("Propostas estruturadas").size(12.0),
                                        )
                                        .on_hover_text("Detecta barras, retângulos, elipses e furos diretamente da imagem.");
                                        ui.checkbox(
                                            &mut self.config.auto_stop,
                                            RichText::new("Parar com ganho marginal").size(12.0),
                                        )
                                        .on_hover_text("Interrompe automaticamente quando novas camadas melhoram muito pouco.");
                                    });
                                    ui.checkbox(
                                        &mut self.config.compact,
                                        RichText::new("Compactar camadas ao final").size(12.0),
                                    )
                                    .on_hover_text("Remove camadas redundantes preservando o RMSE.");
                                });
                        });

                        ui.add_space(8.0);

                        // Primary Generate / Progress CTA
                        if let Some(job) = &self.job {
                            let frac = if job.total > 0 { job.done as f32 / job.total as f32 } else { 0.0 };
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_width(ui.available_width())
                                    .animate(true)
                                    .text(format!("{} / {} formas", job.done, job.total)),
                            );
                            let secs = job.elapsed_ms as f32 / 1000.0;
                            let rate = if secs > 0.05 { job.done as f32 / secs } else { 0.0 };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("RMSE {:.2} · {:.1}s · {:.0}/s", job.rmse, secs, rate))
                                        .size(11.5)
                                        .color(ACCENT_SOFT),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui.button(RichText::new("Cancelar").strong().size(12.0)).clicked() {
                                        actions.cancel = true;
                                    }
                                });
                            });
                        } else {
                            let can_generate = self.source.is_some();
                            let stale = self.result_is_stale();
                            let label = if self.result.is_none() {
                                "Geometrizar"
                            } else if stale {
                                "Aplicar e regerar"
                            } else {
                                "Geometrizar novamente"
                            };
                            let text = RichText::new(label)
                                .strong()
                                .size(15.0)
                                .color(if can_generate { ACCENT_TEXT } else { Color32::from_gray(125) });
                            let fill = if can_generate { ACCENT } else { Color32::from_rgb(48, 48, 58) };
                            if full_width_cta(ui, text, fill, 38.0, can_generate, "").clicked() {
                                actions.generate = true;
                            }
                        }
                    });

                    ui.add_space(8.0);

                    // ---------- Card 3: Resultado e Exportação ----------
                    ui_card(ui, |ui| {
                        ui.horizontal(|ui| {
                            section_title(ui, "RESULTADO E EXPORTAÇÃO");
                            if let Some(res) = &self.result {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if self.result_is_stale() {
                                        badge_chip(ui, "alterado", WARN_YELLOW);
                                    } else if res.cancelled {
                                        badge_chip(ui, "parcial", WARN_YELLOW);
                                    } else if !res.completed && res.config.mode != GenerationMode::Vectorize {
                                        badge_chip(ui, "convergiu", OK_GREEN);
                                    }
                                });
                            }
                        });

                        if let Some(res) = &self.result {
                            let secs = res.elapsed_ms as f64 / 1000.0;
                            let total_w = ui.available_width();
                            let chip_w = (total_w - 12.0) / 3.0;
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let forms_tip = res
                                    .compaction
                                    .as_ref()
                                    .filter(|c| c.removed > 0)
                                    .map(|c| format!("Compactado: {} → {} camadas", c.before_count, c.after_count))
                                    .unwrap_or_else(|| format!("Modo: {}", res.config.mode.label_pt()));
                                metric_chip(ui, "FORMAS", &format!("{}", res.group.layers.len()), chip_w, &forms_tip);
                                metric_chip(ui, "RMSE", &format!("{:.2}", res.rmse), chip_w, "Erro médio (menor = mais fiel)");
                                metric_chip(ui, "TEMPO", &format!("{:.1}s", secs), chip_w, &res.backend);
                            });

                            ui.add_space(8.0);

                            // Direct export to game
                            ui.horizontal(|ui| {
                                let sel_text = self
                                    .selected_game
                                    .as_ref()
                                    .and_then(|k| self.games.iter().find(|g| &g.key() == k))
                                    .map(|g| g.display_name())
                                    .unwrap_or_else(|| "Nenhum Forza detectado".to_string());
                                let refresh_w = 30.0;
                                let combo_w = (ui.available_width() - refresh_w - 6.0).max(120.0);
                                egui::ComboBox::from_id_salt("export_game_combo")
                                    .width(combo_w)
                                    .selected_text(sel_text)
                                    .show_ui(ui, |ui| {
                                        for g in &self.games {
                                            let text = if g.has_save() {
                                                format!("{} — {}", g.title.label(), g.store.label())
                                            } else {
                                                format!("{} — {} (sem save)", g.title.label(), g.store.label())
                                            };
                                            ui.selectable_value(&mut self.selected_game, Some(g.key()), text);
                                        }
                                    });
                                if ui
                                    .add_sized([refresh_w, 24.0], egui::Button::new("↻"))
                                    .on_hover_text("Detectar jogos Forza instalados novamente")
                                    .clicked()
                                {
                                    actions.redetect_games = true;
                                }
                            });

                            let selected_idx: Option<usize> = self
                                .selected_game
                                .as_ref()
                                .and_then(|k| self.games.iter().position(|g| &g.key() == k));
                            if let Some(g) = selected_idx.and_then(|i| self.games.get(i)) {
                                if !g.has_save() && !g.note.is_empty() {
                                    ui.label(RichText::new(&g.note).color(WARN_YELLOW).size(11.0));
                                }
                            }

                            let can_export = selected_idx
                                .and_then(|i| self.games.get(i))
                                .map(|g| g.has_save())
                                .unwrap_or(false)
                                && !running;
                            let export_text = RichText::new("Exportar para o jogo")
                                .strong()
                                .size(13.5)
                                .color(if can_export { Color32::WHITE } else { Color32::from_gray(125) });
                            let export_fill = if can_export {
                                Color32::from_rgb(46, 128, 86)
                            } else {
                                Color32::from_rgb(48, 48, 58)
                            };
                            if full_width_cta(
                                ui,
                                export_text,
                                export_fill,
                                34.0,
                                can_export,
                                "Grava um container novo no save com backup automático (jogo fechado)",
                            )
                            .clicked()
                            {
                                if let Some(i) = selected_idx {
                                    self.export_confirm = Some(i);
                                }
                            }

                            ui.add_space(6.0);

                            // Compact file export row: .3so | PNG | JSON
                            ui.add_enabled_ui(!running, |ui| {
                                let row_w = ui.available_width();
                                let btn_w = (row_w - 12.0) / 3.0;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    if ui
                                        .add_sized(
                                            [btn_w, 30.0],
                                            egui::Button::new(RichText::new("Salvar .3so").strong().size(12.0))
                                                .fill(Color32::from_rgb(64, 46, 96))
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .on_hover_text("Projeto ForzaLiveryStudio (.3so)")
                                        .clicked()
                                    {
                                        actions.save_3so = true;
                                    }
                                    if ui
                                        .add_sized(
                                            [btn_w, 30.0],
                                            egui::Button::new(RichText::new("PNG").size(12.0))
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .on_hover_text("Salvar preview PNG 1024×1024 transparente")
                                        .clicked()
                                    {
                                        actions.save_preview = true;
                                    }
                                    if ui
                                        .add_sized(
                                            [btn_w, 30.0],
                                            egui::Button::new(RichText::new("JSON").size(12.0))
                                                .corner_radius(CornerRadius::same(6)),
                                        )
                                        .on_hover_text("Exportar camadas em shapes.json")
                                        .clicked()
                                    {
                                        actions.save_json = true;
                                    }
                                });

                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    match &self.fls_exe {
                                        Some(exe) => {
                                            let name = exe
                                                .file_name()
                                                .map(|s| s.to_string_lossy().to_string())
                                                .unwrap_or_default();
                                            if ui
                                                .button(RichText::new("Abrir no FLS").size(12.0))
                                                .on_hover_text(format!("Abrir .3so no {name}"))
                                                .clicked()
                                            {
                                                actions.open_fls = true;
                                            }
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                if ui.small_button("×").on_hover_text("Remover executável do FLS").clicked() {
                                                    actions.clear_fls = true;
                                                }
                                                if ui.small_button("trocar").on_hover_text("Alterar ForzaLiveryStudio.exe").clicked() {
                                                    actions.pick_fls = true;
                                                }
                                            });
                                        }
                                        None => {
                                            if ui
                                                .small_button("Configurar ForzaLiveryStudio.exe…")
                                                .on_hover_text("Opcional: permite abrir o .3so direto no ForzaLiveryStudio")
                                                .clicked()
                                            {
                                                actions.pick_fls = true;
                                            }
                                        }
                                    }
                                });
                            });
                        } else {
                            ui.label(
                                RichText::new("Clique em Geometrizar para ver camadas, RMSE e opções de exportação.")
                                    .size(12.0)
                                    .color(TEXT_WEAK),
                            );
                        }
                    });

                    ui.add_space(12.0);
                });
            });
        });

        self.handle_actions(actions, &ctx);
    }

    // -------------------- UI: central preview --------------------

    fn central_panel(&mut self, ui: &mut egui::Ui) {
        let running = self.job.is_some();
        let has_live = self.textures.live.is_some();
        let has_recon = self.result.is_some() || (running && has_live);

        // Clean top preview toolbar with high-visibility segmented controls.
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.add_space(12.0);
            if has_recon {
                segmented_bar(
                    ui,
                    &mut self.config.view_mode,
                    &[
                        (ViewMode::Original, "Original", "Imagem original ajustada ao canvas"),
                        (ViewMode::Reconstructed, "Reconstruído", "Preview vetorial das formas geradas"),
                        (ViewMode::Overlay, "Sobreposição", "Cortina arrastável comparando original e reconstruído"),
                    ],
                    286.0,
                    28.0,
                );
            } else {
                segmented_bar(
                    ui,
                    &mut self.config.view_mode,
                    &[(ViewMode::Original, "Original", "Imagem original ajustada ao canvas")],
                    98.0,
                    28.0,
                );
            }
            if running && has_live {
                ui.add_space(6.0);
                badge_chip(ui, "ao vivo", ACCENT);
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(12.0);
                if ui
                    .button(RichText::new("Ajustar").size(12.0))
                    .on_hover_text("Voltar ao zoom 100% e centralizar")
                    .clicked()
                {
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                }
                ui.label(RichText::new(format!("{:.0}%", self.zoom * 100.0)).color(TEXT_WEAK).size(12.0));
                ui.separator();
                if self.config.display_bg == CanvasDisplayBg::Custom {
                    egui::color_picker::color_edit_button_srgb(ui, &mut self.config.display_bg_custom);
                }
                segmented_bar(
                    ui,
                    &mut self.config.display_bg,
                    &[
                        (CanvasDisplayBg::Checker, "Xadrez", "Fundo quadriculado (transparência)"),
                        (CanvasDisplayBg::White, "Branco", "Fundo branco"),
                        (CanvasDisplayBg::Black, "Preto", "Fundo preto"),
                        (CanvasDisplayBg::Gray, "Cinza", "Fundo cinza neutro"),
                        (CanvasDisplayBg::Custom, "Cor", "Cor personalizada"),
                    ],
                    280.0,
                    26.0,
                );
                ui.label(RichText::new("Fundo").color(TEXT_WEAK).size(12.0));
            });
        });
        ui.add_space(4.0);

        // Keep view mode valid if the reconstructed texture disappeared.
        if !has_recon && self.config.view_mode != ViewMode::Original {
            self.config.view_mode = ViewMode::Original;
        }

        let avail = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::ZERO, BG_CANVAS);

        // Geometry of the square canvas.
        let margin = 30.0;
        let base_side = (rect.width().min(rect.height()) - margin * 2.0).max(48.0);
        let side = (base_side * self.zoom).clamp(24.0, 24000.0);
        let center = rect.center() + self.pan;
        let display = Rect::from_center_size(center, Vec2::splat(side));
        let divider_x = display.left() + display.width() * self.curtain.clamp(0.0, 1.0);
        let overlay = self.config.view_mode == ViewMode::Overlay;

        // Interaction: zoom with wheel, pan with drag, curtain in overlay mode.
        if response.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.01 {
                let factor = (scroll_y * 0.0018).exp();
                self.zoom = (self.zoom * factor).clamp(0.25, 12.0);
            }
        }
        let primary_drag = response.dragged_by(egui::PointerButton::Primary);
        let middle_drag = response.dragged_by(egui::PointerButton::Middle);
        let pointer_pos = ui.input(|i| i.pointer.interact_pos());
        if overlay && primary_drag {
            if response.drag_started() {
                if let Some(p) = pointer_pos {
                    self.dragging_curtain = (p.x - divider_x).abs() <= 30.0;
                }
            }
            if self.dragging_curtain {
                if let Some(p) = pointer_pos {
                    self.curtain = ((p.x - display.left()) / display.width()).clamp(0.0, 1.0);
                }
            } else {
                self.pan += response.drag_delta();
            }
        } else if primary_drag || middle_drag {
            self.pan += response.drag_delta();
        }
        if response.drag_stopped() || !primary_drag {
            self.dragging_curtain = false;
        }
        if primary_drag || middle_drag {
            ui.ctx().set_cursor_icon(if self.dragging_curtain { egui::CursorIcon::ResizeHorizontal } else { egui::CursorIcon::Grabbing });
        } else if overlay && response.hovered() {
            if let Some(p) = pointer_pos {
                if (p.x - divider_x).abs() <= 30.0 {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }
            }
        }

        // Recompute after interaction.
        let center = rect.center() + self.pan;
        let side = (base_side * self.zoom).clamp(24.0, 24000.0);
        let display = Rect::from_center_size(center, Vec2::splat(side));
        let divider_x = display.left() + display.width() * self.curtain.clamp(0.0, 1.0);
        let clip_display = rect.intersect(display);

        // Soft shadow around the canvas square.
        painter.rect_filled(display.expand(4.0), CornerRadius::same(8), Color32::from_black_alpha(90));

        if clip_display.width() > 0.5 && clip_display.height() > 0.5 {
            let p_disp = ui.painter().with_clip_rect(clip_display);

            // 1) canvas background (checker or solid display colour).
            match self.config.display_bg {
                CanvasDisplayBg::White => {
                    p_disp.rect_filled(clip_display, CornerRadius::ZERO, Color32::from_rgb(244, 244, 246));
                }
                CanvasDisplayBg::Black => {
                    p_disp.rect_filled(clip_display, CornerRadius::ZERO, Color32::from_rgb(8, 8, 10));
                }
                CanvasDisplayBg::Gray => {
                    p_disp.rect_filled(clip_display, CornerRadius::ZERO, Color32::from_rgb(126, 126, 132));
                }
                CanvasDisplayBg::Custom => {
                    let [r, g, b] = self.config.display_bg_custom;
                    p_disp.rect_filled(clip_display, CornerRadius::ZERO, Color32::from_rgb(r, g, b));
                }
                CanvasDisplayBg::Checker => {
                    paint_checker(&p_disp, display, clip_display);
                }
            }

            let recon_tex: Option<&TextureHandle> = if running {
                self.textures.live.as_ref().or(if self.result.is_some() { self.textures.reconstructed.as_ref() } else { None })
            } else {
                self.textures.reconstructed.as_ref()
            };
            let orig_tex = self.textures.original.as_ref();

            let mut drew_anything = false;
            let mut empty_hint: Option<&str> = None;
            match self.config.view_mode {
                ViewMode::Original => match orig_tex {
                    Some(tex) => {
                        draw_tex(&p_disp, tex, display);
                        drew_anything = true;
                    }
                    None => empty_hint = Some("Abra uma imagem PNG (ou arraste e solte)\npara geometrizar em um grupo de vinil do Forza."),
                },
                ViewMode::Reconstructed => match recon_tex {
                    Some(tex) => {
                        draw_tex(&p_disp, tex, display);
                        drew_anything = true;
                    }
                    None => {
                        empty_hint = Some(if running {
                            "Preparando o canvas…"
                        } else {
                            "Clique em Geometrizar para gerar o grupo de vinil."
                        });
                    }
                },
                ViewMode::Overlay => {
                    if let Some(orig) = orig_tex {
                        draw_tex(&p_disp, orig, display);
                        drew_anything = true;
                    }
                    if let Some(recon) = recon_tex {
                        let right = Rect::from_min_max(Pos2::new(divider_x, clip_display.top()), clip_display.max);
                        if right.width() > 0.5 {
                            let p_right = ui.painter().with_clip_rect(right);
                            draw_tex(&p_right, recon, display);
                        }
                        drew_anything = true;
                    }
                    if orig_tex.is_some() && recon_tex.is_some() {
                        // Divider + handle.
                        painter.line_segment(
                            [Pos2::new(divider_x, display.top()), Pos2::new(divider_x, display.bottom())],
                            Stroke::new(2.0, Color32::WHITE),
                        );
                        let handle_center = Pos2::new(divider_x, display.center().y);
                        painter.circle_filled(handle_center, 12.0, Color32::WHITE);
                        painter.circle_stroke(handle_center, 12.0, Stroke::new(1.5, Color32::from_gray(60)));
                        painter.text(handle_center, Align2::CENTER_CENTER, "◀▶", FontId::proportional(12.0), Color32::from_gray(30));

                        if display.width() > 240.0 {
                            pill(&painter, Pos2::new(display.left() + 10.0, display.top() + 10.0), Align2::LEFT_TOP, "ORIGINAL");
                            pill(&painter, Pos2::new(display.right() - 10.0, display.top() + 10.0), Align2::RIGHT_TOP, "RECONSTRUÍDO");
                        }
                    } else if orig_tex.is_none() {
                        empty_hint = Some("Abra uma imagem PNG (ou arraste e solte)\npara geometrizar em um grupo de vinil do Forza.");
                    } else if recon_tex.is_none() {
                        empty_hint = Some(if running {
                            "Preparando o canvas…"
                        } else {
                            "Clique em Geometrizar para comparar com a imagem original."
                        });
                    }
                }
            }

            if let Some(hint) = empty_hint {
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    hint,
                    FontId::proportional(16.0),
                    Color32::from_rgb(175, 175, 190),
                );
            }

            // Border on top of everything.
            if drew_anything || clip_display.width() > 1.0 {
                painter.rect_stroke(
                    display,
                    CornerRadius::same(2),
                    Stroke::new(1.0, Color32::from_gray(82)),
                    StrokeKind::Inside,
                );
            }
        }

        // Footer hints.
        let hint = if self.config.view_mode == ViewMode::Overlay {
            "Roda do mouse: zoom  ·  arraste a linha para comparar  ·  arraste fora da linha para mover  ·  botão direito/central também move"
        } else {
            "Roda do mouse: zoom  ·  arrastar: mover  ·  Ajustar: volta ao centro"
        };
        painter.text(
            Pos2::new(rect.center().x, rect.bottom() - 10.0),
            Align2::CENTER_BOTTOM,
            hint,
            FontId::proportional(11.5),
            Color32::from_rgb(120, 120, 136),
        );
    }
}

impl eframe::App for ForzaVinylApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_dropped_files(&ctx);
        self.poll_worker(&ctx);
        self.sync_original_texture(&ctx);

        egui::Panel::top("top_bar")
            .exact_size(46.0)
            .frame(egui::Frame::new().fill(BG_PANEL).inner_margin(egui::Margin::symmetric(8, 4)))
            .show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status_bar")
            .exact_size(28.0)
            .frame(egui::Frame::new().fill(Color32::from_rgb(18, 18, 24)).inner_margin(egui::Margin::symmetric(8, 3)))
            .show(ui, |ui| self.status_bar(ui));
        egui::Panel::left("controls")
            .resizable(false)
            .exact_size(LEFT_PANEL_WIDTH)
            .frame(egui::Frame::new().fill(BG_PANEL).inner_margin(egui::Margin::ZERO))
            .show(ui, |ui| self.side_panel(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_CANVAS).inner_margin(egui::Margin::ZERO))
            .show(ui, |ui| self.central_panel(ui));

        self.export_dialogs(&ctx);
        self.persist_if_changed();
        if self.job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(33));
        }
    }

    fn on_exit(&mut self) {
        self.persist_if_changed();
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn install_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::ThemePreference::Dark);
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = Color32::from_rgb(26, 26, 34);
    visuals.extreme_bg_color = Color32::from_rgb(14, 14, 19);
    visuals.faint_bg_color = Color32::from_rgb(30, 30, 38);
    visuals.override_text_color = None;
    visuals.selection.bg_fill = Color32::from_rgb(255, 118, 64);
    visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(24, 16, 10));
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(48, 48, 60));
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(40, 40, 51);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(40, 40, 51);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(58, 58, 72));
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(58, 58, 74);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(58, 58, 74);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(255, 118, 64));
    visuals.widgets.active.bg_fill = Color32::from_rgb(74, 66, 90);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(74, 66, 90);
    ctx.set_visuals(visuals);
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(8.0, 5.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        style.spacing.interact_size.y = 26.0;
        style.spacing.slider_width = 150.0;
        style.spacing.combo_width = 160.0;
        style.text_styles.insert(egui::TextStyle::Body, FontId::proportional(13.5));
        style.text_styles.insert(egui::TextStyle::Button, FontId::proportional(13.5));
        style.text_styles.insert(egui::TextStyle::Small, FontId::proportional(11.5));
        style.text_styles.insert(egui::TextStyle::Heading, FontId::proportional(18.0));
    });
}

fn section_title(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).strong().size(11.5).color(ACCENT));
}

fn preset_label_with_res(preset: QualityPreset) -> &'static str {
    match preset {
        QualityPreset::Draft => "Rascunho (192 px)",
        QualityPreset::Balanced => "Equilibrado (384 px)",
        QualityPreset::High => "Alta qualidade (512 px)",
        QualityPreset::Ultra => "Ultra (1024 px)",
    }
}

fn ui_card(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER_CARD))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

fn fixed_left_label(ui: &mut egui::Ui, width: f32, text: &str) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 24.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(RichText::new(text).size(13.0).color(TEXT_PRIMARY));
        },
    );
}

fn full_width_cta(
    ui: &mut egui::Ui,
    text: RichText,
    fill: Color32,
    height: f32,
    enabled: bool,
    tooltip: &str,
) -> egui::Response {
    let w = ui.available_width();
    let resp = ui
        .allocate_ui_with_layout(
            Vec2::new(w, height),
            Layout::centered_and_justified(egui::Direction::LeftToRight),
            |ui| {
                let btn = egui::Button::new(text)
                    .fill(fill)
                    .corner_radius(CornerRadius::same(8));
                ui.add_enabled(enabled, btn)
            },
        )
        .inner;
    if !tooltip.is_empty() {
        resp.on_hover_text(tooltip)
    } else {
        resp
    }
}

fn segmented_bar<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    value: &mut T,
    options: &[(T, &str, &str)],
    width: f32,
    height: f32,
) {
    if options.is_empty() {
        return;
    }
    egui::Frame::new()
        .fill(BG_TRACK)
        .stroke(Stroke::new(1.0, BORDER_CARD))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::same(2))
        .show(ui, |ui| {
            let inner_w = (width - 6.0).max(40.0);
            let seg_w = (inner_w - 2.0 * (options.len().saturating_sub(1)) as f32) / options.len() as f32;
            let seg_h = (height - 4.0).max(20.0);
            ui.allocate_ui_with_layout(
                Vec2::new(inner_w, seg_h),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(2.0, 0.0);
                    for &(opt, label, tooltip) in options {
                        let selected = *value == opt;
                        let text = if selected {
                            RichText::new(label).strong().size(12.5).color(ACCENT_TEXT)
                        } else {
                            RichText::new(label).size(12.5).color(Color32::from_rgb(206, 206, 222))
                        };
                        let btn = egui::Button::new(text)
                            .fill(if selected { ACCENT } else { Color32::TRANSPARENT })
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(6));
                        let resp = ui.add_sized([seg_w, seg_h], btn);
                        let resp = if !tooltip.is_empty() {
                            resp.on_hover_text(tooltip)
                        } else {
                            resp
                        };
                        if resp.clicked() {
                            *value = opt;
                        }
                    }
                },
            );
        });
}

fn metric_chip(ui: &mut egui::Ui, label: &str, value: &str, width: f32, tooltip: &str) {
    let resp = egui::Frame::new()
        .fill(BG_TRACK)
        .stroke(Stroke::new(1.0, BORDER_CARD))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(egui::Margin::symmetric(6, 6))
        .show(ui, |ui| {
            ui.set_width((width - 14.0).max(48.0));
            ui.vertical_centered(|ui| {
                ui.label(RichText::new(value).strong().size(15.0).color(Color32::WHITE));
                ui.label(RichText::new(label).size(10.0).color(TEXT_WEAK));
            });
        })
        .response;
    if !tooltip.is_empty() {
        resp.on_hover_text(tooltip);
    }
}

fn badge_chip(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 28))
        .stroke(Stroke::new(1.0, color))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::symmetric(7, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).strong().size(10.5).color(color));
        });
}

fn settings_dir() -> Option<PathBuf> {
    let appdata = std::env::var_os("APPDATA")?;
    Some(PathBuf::from(appdata).join("forza-vinyl-rs"))
}

fn load_persisted_settings() -> PersistedSettings {
    let Some(dir) = settings_dir() else { return PersistedSettings::default() };
    let path = dir.join("settings.json");
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).unwrap_or_default(),
        Err(_) => PersistedSettings::default(),
    }
}

fn load_rgba(path: &Path) -> Result<RgbaImage, String> {
    let reader = image::ImageReader::open(path)
        .map_err(|e| e.to_string())?
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let img = reader.decode().map_err(|e| e.to_string())?;
    Ok(img.to_rgba8())
}

fn sanitize_file_stem(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || c.is_control() { '_' } else { c })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.').trim();
    if trimmed.is_empty() {
        "vinyl".to_string()
    } else {
        trimmed.to_string()
    }
}

fn ensure_extension(mut path: PathBuf, ext: &str) -> PathBuf {
    let has = path
        .extension()
        .map(|e| e.to_string_lossy().eq_ignore_ascii_case(ext))
        .unwrap_or(false);
    if !has {
        let mut s = path.into_os_string();
        s.push(".");
        s.push(ext);
        path = PathBuf::from(s);
    }
    path
}

fn short_backend(backend: &str) -> &str {
    backend.split(" — ").next().unwrap_or(backend)
}

fn cpu_thread_count() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn draw_tex(painter: &egui::Painter, tex: &TextureHandle, rect: Rect) {
    painter.image(
        tex.id(),
        rect,
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
}

fn paint_checker(painter: &egui::Painter, display: Rect, clip: Rect) {
    let cell = 16.0f32;
    let c1 = Color32::from_rgb(52, 52, 60);
    let c2 = Color32::from_rgb(72, 72, 82);
    let total_cols = (display.width() / cell).ceil() as i32;
    let total_rows = (display.height() / cell).ceil() as i32;
    let col0 = (((clip.left() - display.left()) / cell).floor() as i32).max(0);
    let col1 = (((clip.right() - display.left()) / cell).ceil() as i32).min(total_cols);
    let row0 = (((clip.top() - display.top()) / cell).floor() as i32).max(0);
    let row1 = (((clip.bottom() - display.top()) / cell).ceil() as i32).min(total_rows);
    for row in row0..row1 {
        for col in col0..col1 {
            let r = Rect::from_min_size(
                Pos2::new(display.left() + col as f32 * cell, display.top() + row as f32 * cell),
                Vec2::splat(cell),
            );
            let color = if (row + col) & 1 == 0 { c1 } else { c2 };
            painter.rect_filled(r.intersect(clip), CornerRadius::ZERO, color);
        }
    }
}

fn pill(painter: &egui::Painter, anchor: Pos2, align: Align2, text: &str) {
    let font = FontId::proportional(11.0);
    let galley = painter.layout_no_wrap(text.to_string(), font.clone(), Color32::WHITE);
    let pad = Vec2::new(8.0, 4.0);
    let size = galley.size() + pad * 2.0;
    let rect = align.anchor_size(anchor, size);
    painter.rect_filled(rect, CornerRadius::same(6), Color32::from_black_alpha(150));
    painter.galley(rect.min + pad, galley, Color32::WHITE);
}

fn main() -> eframe::Result {
    // Optional: `forza-vinyl-gui.exe path\to\image.png` opens with that image loaded.
    let initial_image = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .filter(|p| p.is_file());

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(APP_TITLE)
            .with_inner_size([1320.0, 880.0])
            .with_min_inner_size([1040.0, 680.0]),
        ..Default::default()
    };
    eframe::run_native(
        APP_TITLE,
        options,
        Box::new(move |cc| Ok(Box::new(ForzaVinylApp::new(cc, initial_image)))),
    )
}
