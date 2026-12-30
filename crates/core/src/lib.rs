//! # forza-vinyl-core
//!
//! Geometrizes an image into Forza native vinyl shapes and exports the result
//! in ForzaLiveryStudio's `.3so` project format (plus `shapes.json` and PNG
//! previews). No game process is touched: the actual save export is done by
//! ForzaLiveryStudio opening the `.3so`.

pub mod direct;
pub mod export;
pub mod fls;
pub mod generator;
pub mod model;
pub mod native;
mod proposer;
pub mod raster;
pub mod shapes;
mod simd_score;
pub mod structure;
pub mod target;
pub mod vectorizer;

pub use generator::{
    generate, CompactionStats, GenerationConfig, GenerationMode, GenerationOutcome, Progress,
    QualityPreset, ShapeSelection, DEFAULT_SPILL_COST, MAX_SHAPES,
};
pub use target::DEFAULT_EDGE_EMPHASIS;
pub use model::{
    BackgroundMode, ShapeKind, ShapeLayer, VinylGroup, CANVAS_WORLD, HALF_CANVAS, NATIVE_SIZE,
};
pub use target::TargetCanvas;

/// Crate version (from Cargo.toml).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
