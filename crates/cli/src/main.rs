//! Command line front-end: generate a `.3so` + previews + shapes.json from a PNG.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use clap::{Args, Parser, Subcommand, ValueEnum};
use forza_vinyl_core::export::{save_png, shapes_json, ShapesMeta};
use forza_vinyl_core::fls::write_3so;
use forza_vinyl_core::gpu::GpuContext;
use forza_vinyl_core::model::{BackgroundMode, ShapeKind, VinylGroup};
use forza_vinyl_core::raster::render_layers;
use forza_vinyl_core::target::source_preview;
use forza_vinyl_core::{generate, GenerationConfig, QualityPreset, ShapeSelection};

#[derive(Parser)]
#[command(name = "forza-vinyl-cli", version, about = "Geometrize an image into a Forza vinyl group (.3so for ForzaLiveryStudio)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate a vinyl group from an image
    Generate(GenerateArgs),
    /// Print information about the GPU backend that would be used
    GpuInfo,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PresetArg {
    Draft,
    Balanced,
    High,
    Ultra,
}

impl From<PresetArg> for QualityPreset {
    fn from(p: PresetArg) -> Self {
        match p {
            PresetArg::Draft => QualityPreset::Draft,
            PresetArg::Balanced => QualityPreset::Balanced,
            PresetArg::High => QualityPreset::High,
            PresetArg::Ultra => QualityPreset::Ultra,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackendArg {
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ShapeArg {
    Square,
    Circle,
    Triangle,
    #[value(name = "right-triangle", alias = "right_triangle")]
    RightTriangle,
}

#[derive(Args)]
struct GenerateArgs {
    /// Source image (PNG, JPEG, WebP, BMP)
    input: PathBuf,
    /// Output directory
    #[arg(short, long, default_value = "out")]
    out: PathBuf,
    /// Project / vinyl group name (defaults to the source file stem)
    #[arg(long)]
    name: Option<String>,
    /// Number of vinyl layers (1-3000)
    #[arg(long, default_value_t = 1500)]
    shapes: usize,
    /// Random seed (same seed = same result)
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Quality preset
    #[arg(long, value_enum, default_value_t = PresetArg::Balanced)]
    preset: PresetArg,
    /// "transparent" or a solid colour like "#1e1e1e" / "1e1e1e"
    #[arg(long, default_value = "transparent")]
    background: String,
    /// Restrict primitives, comma separated: square,circle,triangle,right-triangle
    #[arg(long, value_delimiter = ',')]
    only: Option<Vec<ShapeArg>>,
    /// Compute backend
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,
    /// How much contours / line art outweigh flat areas (0 disables)
    #[arg(long, default_value_t = 2.5)]
    edge_emphasis: f32,
    /// Do not prefer circles/squares over triangles
    #[arg(long)]
    no_smooth_bias: bool,
    /// Disable the post-generation layer compaction (fewer layers)
    #[arg(long)]
    no_compact: bool,
    /// Disable the marginal-gain auto stop
    #[arg(long)]
    no_auto_stop: bool,
    /// Disable structure-aware candidate proposals (for A/B comparison)
    #[arg(long)]
    no_structure: bool,
    /// Preview PNG size in pixels
    #[arg(long, default_value_t = 1024)]
    preview_size: u32,
    /// After generating, export directly into the detected save of this game key
    /// (e.g. "fh5-steam", "fh5-xbox", "fh4-xbox", "fh6-xbox", "fh6-steam").
    /// The game must be closed; a backup is written first.
    #[arg(long)]
    export_key: Option<String>,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("erro: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Generate(args) => cmd_generate(args),
        Command::GpuInfo => {
            match GpuContext::new_standalone() {
                Ok(ctx) => println!("GPU disponível: {}", ctx.label()),
                Err(err) => println!("GPU indisponível: {err}"),
            }
            Ok(())
        }
    }
}

fn parse_background(text: &str) -> Result<BackgroundMode, String> {
    let t = text.trim().to_ascii_lowercase();
    if t.is_empty() || t == "transparent" || t == "none" || t == "alpha" {
        return Ok(BackgroundMode::Transparent);
    }
    let hex = t.trim_start_matches('#');
    if hex.len() != 6 {
        return Err(format!("cor de fundo inválida '{text}' (use 'transparent' ou #rrggbb)"));
    }
    let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| format!("cor inválida: {text}"))?;
    let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| format!("cor inválida: {text}"))?;
    let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| format!("cor inválida: {text}"))?;
    Ok(BackgroundMode::Solid([r, g, b]))
}

fn sanitize_name(name: &str) -> String {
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

fn load_rgba(path: &Path) -> Result<image::RgbaImage, Box<dyn std::error::Error>> {
    let reader = image::ImageReader::open(path)?.with_guessed_format()?;
    let decoded = reader.decode()?;
    Ok(decoded.to_rgba8())
}

fn cmd_generate(args: GenerateArgs) -> Result<(), Box<dyn std::error::Error>> {
    if !args.input.is_file() {
        return Err(format!("arquivo não encontrado: {}", args.input.display()).into());
    }
    let source = load_rgba(&args.input)?;
    let background = parse_background(&args.background).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

    let stem = args
        .input
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "vinyl".to_string());
    let name = sanitize_name(args.name.as_deref().unwrap_or(&stem));

    let mut enabled = ShapeSelection {
        square: false,
        circle: false,
        triangle: false,
        right_triangle: false,
    };
    match &args.only {
        Some(list) if !list.is_empty() => {
            for s in list {
                enabled.set(
                    match s {
                        ShapeArg::Square => ShapeKind::Square,
                        ShapeArg::Circle => ShapeKind::Circle,
                        ShapeArg::Triangle => ShapeKind::Triangle,
                        ShapeArg::RightTriangle => ShapeKind::RightTriangle,
                    },
                    true,
                );
            }
        }
        _ => enabled = ShapeSelection::all(),
    }

    let preset: QualityPreset = args.preset.into();
    let params = preset.params();
    let config = GenerationConfig {
        shape_count: args.shapes,
        seed: args.seed,
        preset,
        enabled,
        background,
        use_gpu: !matches!(args.backend, BackendArg::Cpu),
        edge_emphasis: args.edge_emphasis.clamp(0.0, 10.0),
        smooth_bias: !args.no_smooth_bias,
        compact: !args.no_compact,
        auto_stop: !args.no_auto_stop,
        structured: !args.no_structure,
    };

    let gpu = if matches!(args.backend, BackendArg::Cpu) {
        None
    } else {
        match GpuContext::new_standalone() {
            Ok(ctx) => {
                println!("Backend GPU: {}", ctx.label());
                Some(ctx)
            }
            Err(err) => {
                if matches!(args.backend, BackendArg::Gpu) {
                    return Err(format!("GPU solicitada, mas indisponível: {err}").into());
                }
                println!("Aviso: GPU indisponível ({err}); usando CPU.");
                None
            }
        }
    };

    println!(
        "Imagem: {} ({}x{}) | canvas {}x{} | {} formas | preset {:?} | seed {} | fundo {:?}",
        args.input.display(),
        source.width(),
        source.height(),
        params.work_res,
        params.work_res,
        config.effective_shape_count(),
        preset,
        args.seed,
        background
    );

    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut last_decile = 0usize;
    let mut outcome = {
        let mut on_progress = |p: forza_vinyl_core::Progress| {
            let decile = p.done * 10 / p.total.max(1);
            if decile > last_decile || p.done == p.total {
                last_decile = decile;
                println!(
                    "[{:>3}%] {:>4}/{} formas | RMSE {:6.2} | {:5.1}s",
                    decile * 10,
                    p.done,
                    p.total,
                    p.rmse,
                    p.elapsed_ms as f64 / 1000.0
                );
            }
        };
        generate(&source, &config, gpu.as_ref(), &cancel, &mut on_progress)
    };
    let _ = started;

    if outcome.layers.is_empty() {
        return Err("nenhuma forma foi gerada (imagem vazia?)".into());
    }

    let group = VinylGroup::new(name.clone(), outcome.layers.clone());
    std::fs::create_dir_all(&args.out)?;

    let path_3so = args.out.join(format!("{name}.3so"));
    write_3so(&group, &path_3so)?;

    let meta = ShapesMeta {
        source_name: args.input.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        preset: format!("{preset:?}").to_lowercase(),
        seed: args.seed,
        shape_count_requested: config.effective_shape_count(),
        elapsed_ms: outcome.elapsed_ms,
        rmse: outcome.rmse,
        backend: outcome.backend_used.clone(),
    };
    let path_json = args.out.join(format!("{name}.shapes.json"));
    std::fs::write(&path_json, serde_json::to_string_pretty(&shapes_json(&group, &meta))?)?;

    let out_size = args.preview_size.clamp(64, 4096);
    let preview = render_layers(&group.layers, out_size, BackgroundMode::Transparent);
    let path_preview = args.out.join(format!("{name}.preview.png"));
    save_png(&preview, &path_preview)?;

    let target = source_preview(&source, out_size, background);
    let path_target = args.out.join(format!("{name}.target.png"));
    save_png(&target, &path_target)?;

    // Also save a copy of the .3so spec in JSON form for debugging/tools.
    let path_debug_json = args.out.join(format!("{name}.3so.json"));
    std::fs::write(
        &path_debug_json,
        serde_json::to_string_pretty(&forza_vinyl_core::fls::fls_project_json(&group))?,
    )?;

    println!();
    println!("Concluído em {:.1}s", outcome.elapsed_ms as f64 / 1000.0);
    println!(
        "Formas: {} / {} | RMSE {:.2} | backend: {}{}",
        outcome.layers.len(),
        outcome.shape_count_requested,
        outcome.rmse,
        outcome.backend_used,
        if outcome.cancelled { " | CANCELADO" } else if !outcome.completed { " | parada antecipada (ganho marginal/convergiu)" } else { "" }
    );
    if let Some(c) = &outcome.compaction {
        println!(
            "Compactação: {} → {} camadas ({} removidas) | RMSE {:.2} → {:.2}",
            c.before_count, c.after_count, c.removed, c.before_rmse, c.after_rmse
        );
    }
    if let Some(err) = &outcome.gpu_error {
        if !outcome.backend_used.starts_with("GPU (wgpu):") {
            println!("GPU: {err}");
        }
    }
    println!("Arquivos:");
    for p in [&path_3so, &path_json, &path_preview, &path_target, &path_debug_json] {
        println!("  {}", p.display());
    }

    if let Some(key) = &args.export_key {
        let games = forza_vinyl_core::direct::detect_installed_games();
        let Some(game) = games.into_iter().find(|g| g.key().eq_ignore_ascii_case(key)) else {
            let known: Vec<String> = forza_vinyl_core::direct::detect_installed_games()
                .iter()
                .map(|g| format!("{} ({})", g.key(), g.display_name()))
                .collect();
            return Err(format!(
                "jogo '{key}' não detectado. Detectados: {}",
                if known.is_empty() { "nenhum".to_string() } else { known.join(", ") }
            )
            .into());
        };
        let report = forza_vinyl_core::direct::export_group_to_game(&game, &group, &name)?;
        println!();
        println!("Exportação direta: {} — container {}", game.display_name(), report.container_name);
        println!("  Save: {}", report.save_dir.display());
        if let Some(backup) = &report.backup_dir {
            println!("  Backup: {}", backup.display());
        }
        println!("  Arquivos: {}", report.files.len());
        if !report.note.is_empty() {
            println!("  Obs.: {}", report.note);
        }
    }
    outcome.layers.clear();
    Ok(())
}
