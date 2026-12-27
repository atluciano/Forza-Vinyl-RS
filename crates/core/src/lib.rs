//! # forza-vinyl-core
//!
//! Geometrizes an image into Forza native vinyl shapes and exports the result
//! in ForzaLiveryStudio's `.3so` project format (plus `shapes.json` and PNG
//! previews). No game process is touched: the actual save export is done by
//! ForzaLiveryStudio opening the `.3so`.

pub mod export;
pub mod fls;
pub mod generator;
pub mod gpu;
pub mod model;
pub mod raster;
pub mod shapes;
pub mod target;

pub use generator::{
    generate, BackendPreference, GenerationConfig, GenerationOutcome, Progress, QualityPreset,
    ShapeSelection, MAX_SHAPES,
};
pub use model::{
    BackgroundMode, ShapeKind, ShapeLayer, VinylGroup, CANVAS_WORLD, HALF_CANVAS, NATIVE_SIZE,
};
pub use target::TargetCanvas;

/// Crate version (from Cargo.toml).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
