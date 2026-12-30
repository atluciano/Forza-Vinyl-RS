//! Multi-scale 2D error pyramid and deterministic PCA candidate proposer.
//!
//! Replaces randomized Monte Carlo sampling with a fully deterministic,
//! data-driven candidate generator:
//!
//! 1. [`ErrorPyramid`] tracks the residual weighted error across dyadic block
//!    scales (`cell = 4, 8, 16, ...`) with O(dirty_area) incremental updates
//!    and zero floating-point drift.
//! 2. At each scale, non-maximum suppression picks the highest-error hotspots
//!    in a strict total order `(error desc, y asc, x asc)`.
//! 3. Local 2D PCA (both color-guided and raw residual error) around each
//!    hotspot estimates the centroid, principal axes and orientation of the
//!    error patch, emitting a compact, well-aligned fan of candidate shapes.

use std::cmp::Ordering;

use crate::generator::{CanvasState, Candidate};
use crate::model::{normalize_rotation, ShapeKind, HALF_CANVAS, NATIVE_SIZE};
use crate::target::TargetCanvas;

/// Base block size (pixels) of level 0 in the error pyramid.
const BASE_CELL: usize = 4;

/// Maximum block size (pixels) of the coarsest pyramid level.
const MAX_CELL: usize = 128;

/// One resolution level of [`ErrorPyramid`].
#[derive(Debug, Clone)]
pub(crate) struct PyramidLevel {
    pub cell: usize,
    pub gw: usize,
    pub gh: usize,
    pub sums: Vec<f64>,
}

/// Incremental 2D multi-scale error pyramid.
#[derive(Debug, Clone)]
pub(crate) struct ErrorPyramid {
    width: usize,
    height: usize,
    levels: Vec<PyramidLevel>,
}

impl ErrorPyramid {
    pub(crate) fn new(width: usize, height: usize) -> Self {
        let mut levels = Vec::new();
        let mut cell = BASE_CELL;
        let mut gw = width.div_ceil(cell).max(1);
        let mut gh = height.div_ceil(cell).max(1);
        levels.push(PyramidLevel {
            cell,
            gw,
            gh,
            sums: vec![0.0; gw * gh],
        });
        while cell < MAX_CELL && gw >= 12 && gh >= 12 {
            cell *= 2;
            gw = gw.div_ceil(2);
            gh = gh.div_ceil(2);
            levels.push(PyramidLevel {
                cell,
                gw,
                gh,
                sums: vec![0.0; gw * gh],
            });
        }
        Self {
            width,
            height,
            levels,
        }
    }

    #[inline]
    pub(crate) fn num_levels(&self) -> usize {
        self.levels.len()
    }

    #[inline]
    pub(crate) fn level(&self, idx: usize) -> &PyramidLevel {
        &self.levels[idx]
    }

    /// Recomputes every level from scratch from the per-pixel error buffer.
    pub(crate) fn rebuild_all(&mut self, err: &[f32]) {
        self.update_bbox(err, 0, 0, self.width, self.height);
    }

    /// Recomputes only the cells intersecting `[x0, x1) x [y0, y1)` and
    /// propagates exact sums up the pyramid.
    pub(crate) fn update_bbox(
        &mut self,
        err: &[f32],
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    ) {
        let x1 = x1.min(self.width);
        let y1 = y1.min(self.height);
        if x0 >= x1 || y0 >= y1 || self.levels.is_empty() {
            return;
        }

        // Level 0: direct sum of BASE_CELL x BASE_CELL pixel blocks.
        let mut cx0 = x0 / BASE_CELL;
        let mut cx1 = x1.div_ceil(BASE_CELL).min(self.levels[0].gw);
        let mut cy0 = y0 / BASE_CELL;
        let mut cy1 = y1.div_ceil(BASE_CELL).min(self.levels[0].gh);

        {
            let lvl0 = &mut self.levels[0];
            let w = self.width;
            let h = self.height;
            let gw = lvl0.gw;
            for gy in cy0..cy1 {
                let py0 = gy * BASE_CELL;
                let py1 = (py0 + BASE_CELL).min(h);
                let row_out = gy * gw;
                for gx in cx0..cx1 {
                    let px0 = gx * BASE_CELL;
                    let px1 = (px0 + BASE_CELL).min(w);
                    let mut sum = 0.0f64;
                    for py in py0..py1 {
                        let base = py * w;
                        for px in px0..px1 {
                            let e = err[base + px];
                            if e > 0.0 && e.is_finite() {
                                sum += e as f64;
                            }
                        }
                    }
                    lvl0.sums[row_out + gx] = sum;
                }
            }
        }

        // Higher levels: exact 2x2 child sums (zero drift).
        for l in 1..self.levels.len() {
            let (prev_slice, cur_slice) = self.levels.split_at_mut(l);
            let prev = &prev_slice[l - 1];
            let cur = &mut cur_slice[0];
            cx0 /= 2;
            cx1 = cx1.div_ceil(2).min(cur.gw);
            cy0 /= 2;
            cy1 = cy1.div_ceil(2).min(cur.gh);

            let pgw = prev.gw;
            let pgh = prev.gh;
            let cgw = cur.gw;
            for gy in cy0..cy1 {
                let py0 = gy * 2;
                let py1 = (py0 + 1).min(pgh - 1);
                let has_y1 = py0 + 1 < pgh;
                let row_out = gy * cgw;
                let prow0 = py0 * pgw;
                let prow1 = py1 * pgw;
                for gx in cx0..cx1 {
                    let px0 = gx * 2;
                    let has_x1 = px0 + 1 < pgw;
                    let mut sum = prev.sums[prow0 + px0];
                    if has_x1 {
                        sum += prev.sums[prow0 + px0 + 1];
                    }
                    if has_y1 {
                        sum += prev.sums[prow1 + px0];
                        if has_x1 {
                            sum += prev.sums[prow1 + px0 + 1];
                        }
                    }
                    cur.sums[row_out + gx] = sum;
                }
            }
        }
    }
}

/// Result of a local 2D weighted PCA over an error window (in pixel units).
#[derive(Debug, Clone, Copy)]
struct LocalPca {
    cx: f32,
    cy: f32,
    /// Major semi-axis (pixels), >= `r2`.
    r1: f32,
    /// Minor semi-axis (pixels).
    r2: f32,
    /// Axis-aligned horizontal/vertical semi-extents (pixels).
    rx_aa: f32,
    ry_aa: f32,
    /// Principal axis angle in world space (degrees, CCW, y-up).
    angle_deg: f32,
}

#[derive(Default)]
struct Moments {
    m0: f64,
    mx: f64,
    my: f64,
    mxx: f64,
    myy: f64,
    mxy: f64,
}

impl Moments {
    #[inline(always)]
    fn push(&mut self, w: f64, dx: f64, dy: f64) {
        self.m0 += w;
        self.mx += w * dx;
        self.my += w * dy;
        self.mxx += w * dx * dx;
        self.myy += w * dy * dy;
        self.mxy += w * dx * dy;
    }

    fn solve(&self, bx: f64, by: f64, min_r: f32, max_r: f32) -> Option<LocalPca> {
        if !(self.m0 > 1e-9) || !self.m0.is_finite() {
            return None;
        }
        let inv = 1.0 / self.m0;
        let mean_dx = self.mx * inv;
        let mean_dy = self.my * inv;
        let cxx = (self.mxx * inv - mean_dx * mean_dx).max(0.0);
        let cyy = (self.myy * inv - mean_dy * mean_dy).max(0.0);
        let cxy = self.mxy * inv - mean_dx * mean_dy;

        let tr = cxx + cyy;
        let diff = cxx - cyy;
        let disc = (diff * diff + 4.0 * cxy * cxy).sqrt();
        let lam1 = (0.5 * (tr + disc)).max(0.0);
        let lam2 = (0.5 * (tr - disc)).max(0.0);

        // Uniform ellipse of semi-axes (r1, r2) has eigenvalues r1^2/4, r2^2/4.
        let r1 = (2.0 * lam1.sqrt() as f32).clamp(min_r, max_r);
        let r2 = (2.0 * lam2.sqrt() as f32).clamp(min_r, r1);
        let rx_aa = (2.0 * cxx.sqrt() as f32).clamp(min_r, max_r);
        let ry_aa = (2.0 * cyy.sqrt() as f32).clamp(min_r, max_r);

        // Pixel space has y pointing down; world space has y pointing up, so
        // CCW world angle is the negation of pixel-space angle.
        let theta_px = 0.5 * (2.0 * cxy).atan2(diff);
        let angle_deg = normalize_rotation((-theta_px.to_degrees()) as f32);

        Some(LocalPca {
            cx: (bx + mean_dx) as f32,
            cy: (by + mean_dy) as f32,
            r1,
            r2,
            rx_aa,
            ry_aa,
            angle_deg,
        })
    }
}

/// Deterministic multi-scale PCA candidate proposer.
pub(crate) struct DeterministicProposer {
    pyramid: ErrorPyramid,
    /// Per-level per-cell exploration damping in `(0, 1]`. Cells explored without
    /// meaningful error reduction are damped so stubborn 1px edges never starve
    /// the rest of the image; cells whose error drops significantly reset to 1.0.
    damping: Vec<Vec<f32>>,
    /// Cells explored during the most recent `propose` call `(level, cell_idx)`.
    explored_cells: Vec<(usize, usize)>,
    enabled: Vec<ShapeKind>,
    has_square: bool,
    has_circle: bool,
    has_triangle: bool,
    has_right_triangle: bool,
    smooth_bias: bool,
    cell_scratch: Vec<(f64, u16, u16)>,
    hotspots_scratch: Vec<(u16, u16)>,
    pixel_scratch: Vec<(f32, u32)>,
}

impl DeterministicProposer {
    pub(crate) fn new(
        width: usize,
        height: usize,
        enabled: Vec<ShapeKind>,
        smooth_bias: bool,
    ) -> Self {
        let has_square = enabled.contains(&ShapeKind::Square);
        let has_circle = enabled.contains(&ShapeKind::Circle);
        let has_triangle = enabled.contains(&ShapeKind::Triangle);
        let has_right_triangle = enabled.contains(&ShapeKind::RightTriangle);
        let pyramid = ErrorPyramid::new(width, height);
        let damping: Vec<Vec<f32>> = (0..pyramid.num_levels())
            .map(|l| vec![1.0f32; pyramid.level(l).sums.len()])
            .collect();
        Self {
            pyramid,
            damping,
            explored_cells: Vec::with_capacity(64),
            enabled,
            has_square,
            has_circle,
            has_triangle,
            has_right_triangle,
            smooth_bias,
            cell_scratch: Vec::with_capacity(4096),
            hotspots_scratch: Vec::with_capacity(32),
            pixel_scratch: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn active_err<'a>(target: &TargetCanvas, state: &'a CanvasState) -> &'a [f32] {
        if target.background.is_transparent() {
            &state.err_opaque
        } else {
            &state.err
        }
    }

    pub(crate) fn rebuild_all(&mut self, target: &TargetCanvas, state: &CanvasState) {
        self.pyramid.rebuild_all(Self::active_err(target, state));
        for d in &mut self.damping {
            d.fill(1.0);
        }
        self.explored_cells.clear();
    }

    /// Updates the error pyramid over `dirty_bbox` and updates deterministic
    /// exploration damping:
    /// - hotspots explored on the previous layer are damped (`*= 0.45`) so
    ///   stubborn high-frequency edges yield to other improvable regions;
    /// - cells whose residual error genuinely dropped (`< 0.88 * old`) or rose
    ///   (`> 1.05 * old`) inside `dirty_bbox` reset their damping to `1.0`.
    pub(crate) fn update_bbox(
        &mut self,
        target: &TargetCanvas,
        state: &CanvasState,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    ) {
        // 1) Damp all hotspots explored on this layer.
        for &(l, ci) in &self.explored_cells {
            self.damping[l][ci] = (self.damping[l][ci] * 0.45).max(1e-4);
        }
        self.explored_cells.clear();

        let x1 = x1.min(self.pyramid.width);
        let y1 = y1.min(self.pyramid.height);
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        // 2) Snapshot old sums for cells touched by dirty_bbox, update pyramid,
        //    and reset damping where error meaningfully changed.
        let n_levels = self.pyramid.num_levels();
        let mut ranges: [(usize, usize, usize, usize); 8] = [(0, 0, 0, 0); 8];
        let mut cx0 = x0 / BASE_CELL;
        let mut cx1 = x1.div_ceil(BASE_CELL).min(self.pyramid.level(0).gw);
        let mut cy0 = y0 / BASE_CELL;
        let mut cy1 = y1.div_ceil(BASE_CELL).min(self.pyramid.level(0).gh);

        // Save old sums into a small flat buffer (typically < 400 cells).
        let mut old_sums: Vec<f64> = Vec::with_capacity(256);
        for l in 0..n_levels {
            let lvl = self.pyramid.level(l);
            ranges[l] = (cx0, cx1, cy0, cy1);
            let gw = lvl.gw;
            for gy in cy0..cy1 {
                let row = gy * gw;
                old_sums.extend_from_slice(&lvl.sums[row + cx0..row + cx1]);
            }
            cx0 /= 2;
            cx1 = cx1.div_ceil(2);
            cy0 /= 2;
            cy1 = cy1.div_ceil(2);
            if l + 1 < n_levels {
                let next = self.pyramid.level(l + 1);
                cx1 = cx1.min(next.gw);
                cy1 = cy1.min(next.gh);
            }
        }

        self.pyramid
            .update_bbox(Self::active_err(target, state), x0, y0, x1, y1);

        let mut cursor = 0usize;
        for l in 0..n_levels {
            let (rx0, rx1, ry0, ry1) = ranges[l];
            let lvl = self.pyramid.level(l);
            let gw = lvl.gw;
            let damp = &mut self.damping[l];
            for gy in ry0..ry1 {
                let row = gy * gw;
                for gx in rx0..rx1 {
                    let old_v = old_sums[cursor];
                    cursor += 1;
                    let idx = row + gx;
                    let new_v = lvl.sums[idx];
                    if new_v < old_v * 0.88 || new_v > old_v * 1.05 {
                        damp[idx] = 1.0;
                    }
                }
            }
        }
    }

    /// Selects up to `k` spatially separated hotspots from pyramid level `lvl_idx`.
    fn select_hotspots(&mut self, lvl_idx: usize, k: usize) {
        self.cell_scratch.clear();
        self.hotspots_scratch.clear();
        if k == 0 {
            return;
        }
        let lvl = self.pyramid.level(lvl_idx);
        let gw = lvl.gw;
        let gh = lvl.gh;

        // If every active cell at this level has been heavily damped, lift the
        // level proportionally while preserving relative exploration order.
        let mut max_damp = 0.0f32;
        for i in 0..lvl.sums.len() {
            if lvl.sums[i] > 0.0 {
                max_damp = max_damp.max(self.damping[lvl_idx][i]);
            }
        }
        if max_damp > 0.0 && max_damp < 0.02 {
            let boost = (1.0 / max_damp).min(64.0);
            for d in &mut self.damping[lvl_idx] {
                *d = (*d * boost).min(1.0);
            }
        }

        let damp = &self.damping[lvl_idx];
        for gy in 0..gh {
            let row = gy * gw;
            for gx in 0..gw {
                let idx = row + gx;
                let v = lvl.sums[idx];
                if v > 0.0 {
                    let eff = v * damp[idx] as f64;
                    self.cell_scratch.push((eff, gx as u16, gy as u16));
                }
            }
        }
        if self.cell_scratch.is_empty() {
            return;
        }

        let cmp = |a: &(f64, u16, u16), b: &(f64, u16, u16)| -> Ordering {
            b.0.total_cmp(&a.0)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.1.cmp(&b.1))
        };

        // Partition only the top M cells in O(N) so we never sort the full grid.
        let top_m = (k * 16).min(self.cell_scratch.len());
        if top_m < self.cell_scratch.len() {
            self.cell_scratch.select_nth_unstable_by(top_m - 1, cmp);
            self.cell_scratch.truncate(top_m);
        }
        self.cell_scratch.sort_unstable_by(cmp);

        // Greedy spatial NMS: require Chebyshev distance >= 2 cells so adjacent
        // cells on the same blob do not duplicate hotspots.
        let min_sep = if gw <= 8 && gh <= 8 { 1i32 } else { 2i32 };
        for &(_, gx, gy) in &self.cell_scratch {
            let gxi = gx as i32;
            let gyi = gy as i32;
            let far = self.hotspots_scratch.iter().all(|&(ax, ay)| {
                (gxi - ax as i32).abs() >= min_sep || (gyi - ay as i32).abs() >= min_sep
            });
            if far {
                self.hotspots_scratch.push((gx, gy));
                self.explored_cells.push((lvl_idx, gy as usize * gw + gx as usize));
                if self.hotspots_scratch.len() >= k {
                    break;
                }
            }
        }
    }

    /// Computes both color-guided and raw-error local 2D PCA around hotspot `(gx, gy)`
    /// at pyramid level `lvl_idx`.
    fn local_pca(
        &self,
        target: &TargetCanvas,
        err: &[f32],
        lvl_idx: usize,
        gx: usize,
        gy: usize,
    ) -> (Option<LocalPca>, Option<LocalPca>) {
        let lvl = self.pyramid.level(lvl_idx);
        let s = lvl.cell;
        let w = target.width as usize;
        let h = target.height as usize;

        let cell_x0 = gx * s;
        let cell_y0 = gy * s;
        let cell_x1 = (cell_x0 + s).min(w);
        let cell_y1 = (cell_y0 + s).min(h);
        if cell_x0 >= cell_x1 || cell_y0 >= cell_y1 {
            return (None, None);
        }

        let bx = 0.5 * (cell_x0 + cell_x1) as f64;
        let by = 0.5 * (cell_y0 + cell_y1) as f64;

        // Window of size 2*S x 2*S centered on the hotspot cell.
        let half_win = s;
        let wx0 = (bx as usize).saturating_sub(half_win);
        let wy0 = (by as usize).saturating_sub(half_win);
        let wx1 = ((bx as usize) + half_win).min(w);
        let wy1 = ((by as usize) + half_win).min(h);

        let min_r = (0.75f32).max(0.18 * s as f32);
        let max_r = (0.75 * w.max(h) as f32).min(2.2 * s as f32).max(min_r * 2.0);

        // Color similarity bandwidth squared (in RGB 0..255 space).
        const INV_COLOR_SIGMA2: f64 = 1.0 / (42.0 * 42.0);

        let mut raw_m = Moments::default();
        let mut col_m = Moments::default();

        if s <= 8 {
            // Direct pixel pass (<= 16x16 = 256 pixels).
            let mut seed_err = -1.0f32;
            let mut seed_rgb = [0.0f32; 3];
            for py in cell_y0..cell_y1 {
                let row = py * w;
                for px in cell_x0..cell_x1 {
                    let e = err[row + px];
                    if e > seed_err {
                        seed_err = e;
                        seed_rgb = target.target_rgb[row + px];
                    }
                }
            }
            if !(seed_err > 0.0) {
                return (None, None);
            }

            let sr = seed_rgb[0] as f64;
            let sg = seed_rgb[1] as f64;
            let sb = seed_rgb[2] as f64;

            for py in wy0..wy1 {
                let dy = (py as f64 + 0.5) - by;
                let row = py * w;
                for px in wx0..wx1 {
                    let e = err[row + px];
                    if !(e > 0.0) {
                        continue;
                    }
                    let ef = e as f64;
                    let dx = (px as f64 + 0.5) - bx;
                    raw_m.push(ef, dx, dy);

                    let c = target.target_rgb[row + px];
                    let dr = c[0] as f64 - sr;
                    let dg = c[1] as f64 - sg;
                    let db = c[2] as f64 - sb;
                    let d2 = dr * dr + dg * dg + db * db;
                    let sim = 1.0 / (1.0 + d2 * INV_COLOR_SIGMA2);
                    col_m.push(ef * sim, dx, dy);
                }
            }
        } else {
            // Coarse-scale pass over a sub-level of the pyramid (at most 16x16 = 256 sub-cells).
            // Level 0 (cell=4) for s=16,32; level 1 (cell=8) for s=64; level 2 (cell=16) for s=128.
            let sub_idx = if s <= 32 {
                0
            } else if s <= 64 {
                1.min(self.pyramid.num_levels() - 1)
            } else {
                2.min(self.pyramid.num_levels() - 1)
            };
            let sub = self.pyramid.level(sub_idx);
            let sc = sub.cell;
            let sgw = sub.gw;

            // Find the peak sub-cell inside the hotspot cell to seed color similarity.
            let scx0 = cell_x0 / sc;
            let scx1 = cell_x1.div_ceil(sc).min(sub.gw);
            let scy0 = cell_y0 / sc;
            let scy1 = cell_y1.div_ceil(sc).min(sub.gh);
            let mut seed_sum = -1.0f64;
            let mut seed_rgb = [0.0f32; 3];
            let mut has_seed_color = false;
            for sgy in scy0..scy1 {
                let srow = sgy * sgw;
                for sgx in scx0..scx1 {
                    let v = sub.sums[srow + sgx];
                    if v > seed_sum {
                        seed_sum = v;
                        let mx = (sgx * sc + sc / 2).min(w - 1);
                        let my = (sgy * sc + sc / 2).min(h - 1);
                        let pi = my * w + mx;
                        if target.opaque[pi] {
                            seed_rgb = target.target_rgb[pi];
                            has_seed_color = true;
                        }
                    }
                }
            }
            if !(seed_sum > 0.0) {
                return (None, None);
            }

            let wgx0 = wx0 / sc;
            let wgx1 = wx1.div_ceil(sc).min(sub.gw);
            let wgy0 = wy0 / sc;
            let wgy1 = wy1.div_ceil(sc).min(sub.gh);
            let half_sc = 0.5 * sc as f64;
            let sr = seed_rgb[0] as f64;
            let sg = seed_rgb[1] as f64;
            let sb = seed_rgb[2] as f64;

            for sgy in wgy0..wgy1 {
                let cy_sub = (sgy * sc) as f64 + half_sc;
                let dy = cy_sub - by;
                let my = (sgy * sc + sc / 2).min(h - 1);
                let srow = sgy * sgw;
                let prow = my * w;
                for sgx in wgx0..wgx1 {
                    let v = sub.sums[srow + sgx];
                    if !(v > 0.0) {
                        continue;
                    }
                    let cx_sub = (sgx * sc) as f64 + half_sc;
                    let dx = cx_sub - bx;
                    raw_m.push(v, dx, dy);

                    if has_seed_color {
                        let mx = (sgx * sc + sc / 2).min(w - 1);
                        let pi = prow + mx;
                        let sim = if target.opaque[pi] {
                            let c = target.target_rgb[pi];
                            let dr = c[0] as f64 - sr;
                            let dg = c[1] as f64 - sg;
                            let db = c[2] as f64 - sb;
                            let d2 = dr * dr + dg * dg + db * db;
                            1.0 / (1.0 + d2 * INV_COLOR_SIGMA2)
                        } else {
                            0.35
                        };
                        col_m.push(v * sim, dx, dy);
                    }
                }
            }
        }

        let pca_col = col_m.solve(bx, by, min_r, max_r);
        let pca_raw = raw_m.solve(bx, by, min_r, max_r);
        (pca_col, pca_raw)
    }

    #[inline]
    fn push_cand(
        out: &mut Vec<Candidate>,
        kind: ShapeKind,
        wx: f32,
        wy: f32,
        scale_x: f32,
        scale_y: f32,
        rotation: f32,
    ) {
        let sx = scale_x.clamp(0.004, 3.0);
        let sy = scale_y.clamp(0.004, 3.0);
        out.push(Candidate {
            kind,
            x: wx.clamp(-HALF_CANVAS, HALF_CANVAS),
            y: wy.clamp(-HALF_CANVAS, HALF_CANVAS),
            scale_x: sx,
            scale_y: sy,
            rotation: normalize_rotation(rotation),
        });
    }

    /// Emits a compact deterministic candidate fan for one hotspot PCA.
    #[allow(clippy::too_many_arguments)]
    fn emit_fan(
        &self,
        target: &TargetCanvas,
        pca: LocalPca,
        pca_raw: Option<LocalPca>,
        hotspot_rank: usize,
        k_hot: usize,
        scale_px: usize,
        out: &mut Vec<Candidate>,
    ) {
        let px = target.px_size;
        let wx = -HALF_CANVAS + pca.cx * px;
        let wy = HALF_CANVAS - pca.cy * px;
        let base_sx = (2.0 * pca.r1 * px) / NATIVE_SIZE;
        let base_sy = (2.0 * pca.r2 * px) / NATIVE_SIZE;
        let aa_sx = (2.0 * pca.rx_aa * px) / NATIVE_SIZE;
        let aa_sy = (2.0 * pca.ry_aa * px) / NATIVE_SIZE;
        let theta = pca.angle_deg;
        let is_trans = target.background.is_transparent();
        let only_triangles = !self.has_square && !self.has_circle;

        // Check how close theta is to an axis-aligned multiple of 90 degrees.
        let rem90 = theta % 90.0;
        let dist90 = rem90.min(90.0 - rem90);
        let near_axis = dist90 < 10.0;

        if self.has_square {
            let mults: &[f32] = if !self.has_circle && !self.has_triangle && !self.has_right_triangle {
                &[0.65, 0.90, 1.15, 1.45]
            } else if is_trans {
                &[0.68, 0.98]
            } else {
                &[0.78, 1.12]
            };
            for &m in mults {
                Self::push_cand(out, ShapeKind::Square, wx, wy, base_sx * m, base_sy * m, theta);
            }
            if scale_px == BASE_CELL && hotspot_rank < 6 {
                Self::push_cand(out, ShapeKind::Square, wx, wy, base_sx * 0.48, base_sy * 0.48, theta);
            }
            // Axis-aligned rectangle variant: huge win on bars, text, UI panels & frames.
            if !near_axis || hotspot_rank < 3 {
                let aa_m = if is_trans { 0.85 } else { 1.0 };
                Self::push_cand(out, ShapeKind::Square, wx, wy, aa_sx * aa_m, aa_sy * aa_m, 0.0);
            }
        }

        if self.has_circle {
            let mults: &[f32] = if !self.has_square && !self.has_triangle && !self.has_right_triangle {
                &[0.65, 0.90, 1.18, 1.50]
            } else if is_trans {
                &[0.70, 1.02]
            } else {
                &[0.82, 1.18]
            };
            for &m in mults {
                Self::push_cand(out, ShapeKind::Circle, wx, wy, base_sx * m, base_sy * m, theta);
            }
            if scale_px == BASE_CELL && hotspot_rank < 6 {
                Self::push_cand(out, ShapeKind::Circle, wx, wy, base_sx * 0.48, base_sy * 0.48, theta);
            }
            if hotspot_rank < 2 && !is_trans {
                Self::push_cand(out, ShapeKind::Circle, wx, wy, base_sx * 1.45, base_sy * 1.45, theta);
            }
        }

        if self.has_triangle {
            let emit_tri = only_triangles
                || !self.smooth_bias
                || hotspot_rank < k_hot.div_ceil(2);
            if emit_tri {
                let tsx = base_sx * 1.15;
                let tsy = base_sy * 1.25;
                Self::push_cand(out, ShapeKind::Triangle, wx, wy, tsx, tsy, theta);
                Self::push_cand(out, ShapeKind::Triangle, wx, wy, tsx, tsy, theta + 180.0);
                if only_triangles && !self.has_right_triangle {
                    Self::push_cand(out, ShapeKind::Triangle, wx, wy, tsx * 0.75, tsy * 0.75, theta + 90.0);
                    Self::push_cand(out, ShapeKind::Triangle, wx, wy, tsx * 0.75, tsy * 0.75, theta + 270.0);
                }
            }
        }

        if self.has_right_triangle {
            let emit_rt = only_triangles
                || !self.smooth_bias
                || hotspot_rank < k_hot.div_ceil(3);
            if emit_rt {
                let rsx = base_sx * 1.15;
                let rsy = base_sy * 1.15;
                let base_rot = if near_axis { 0.0 } else { theta };
                Self::push_cand(out, ShapeKind::RightTriangle, wx, wy, rsx, rsy, base_rot);
                Self::push_cand(out, ShapeKind::RightTriangle, wx, wy, rsx, rsy, base_rot + 90.0);
                Self::push_cand(out, ShapeKind::RightTriangle, wx, wy, rsx, rsy, base_rot + 180.0);
                Self::push_cand(out, ShapeKind::RightTriangle, wx, wy, rsx, rsy, base_rot + 270.0);
            }
        }

        // If raw-error PCA differs meaningfully from color-guided PCA (e.g. smooth
        // gradient regions), add 1-2 extra proposals covering the broader error patch.
        if let Some(raw) = pca_raw {
            let dist_sq = (raw.cx - pca.cx) * (raw.cx - pca.cx) + (raw.cy - pca.cy) * (raw.cy - pca.cy);
            let thresh = (0.18 * scale_px as f32).max(1.0);
            if dist_sq > thresh * thresh || (raw.r1 / pca.r1.max(0.5)) > 1.25 {
                let rwx = -HALF_CANVAS + raw.cx * px;
                let rwy = HALF_CANVAS - raw.cy * px;
                let rsx = (2.0 * raw.r1 * px) / NATIVE_SIZE;
                let rsy = (2.0 * raw.r2 * px) / NATIVE_SIZE;
                if self.has_circle {
                    Self::push_cand(out, ShapeKind::Circle, rwx, rwy, rsx, rsy, raw.angle_deg);
                }
                if self.has_square {
                    Self::push_cand(out, ShapeKind::Square, rwx, rwy, rsx * 0.95, rsy * 0.95, raw.angle_deg);
                }
            }
        }
    }

    /// Generates the main deterministic candidate batch for the current canvas state.
    pub(crate) fn propose(
        &mut self,
        target: &TargetCanvas,
        state: &CanvasState,
        hotspots_per_level: &[usize],
        layer_idx: usize,
        out: &mut Vec<Candidate>,
    ) {
        out.clear();
        self.explored_cells.clear();

        // Layer 0 solid-background full-canvas seed (deterministic).
        if layer_idx == 0 && !target.background.is_transparent() {
            let seed_kind = if self.has_square {
                Some(ShapeKind::Square)
            } else if self.has_circle {
                Some(ShapeKind::Circle)
            } else {
                None
            };
            if let Some(kind) = seed_kind {
                out.push(Candidate {
                    kind,
                    x: 0.0,
                    y: 0.0,
                    scale_x: 2.0,
                    scale_y: 2.0,
                    rotation: 0.0,
                });
            }
        }

        let err = Self::active_err(target, state);
        let n_levels = self.pyramid.num_levels();

        for l in 0..n_levels {
            let k_hot = hotspots_per_level
                .get(l)
                .copied()
                .unwrap_or_else(|| hotspots_per_level.last().copied().unwrap_or(4));
            if k_hot == 0 {
                continue;
            }
            self.select_hotspots(l, k_hot);
            let scale_px = self.pyramid.level(l).cell;
            let count = self.hotspots_scratch.len();
            for hi in 0..count {
                let (gx, gy) = self.hotspots_scratch[hi];
                let (pca_col, pca_raw) = self.local_pca(target, err, l, gx as usize, gy as usize);
                match (pca_col, pca_raw) {
                    (Some(col), raw) => {
                        self.emit_fan(target, col, raw, hi, count, scale_px, out);
                    }
                    (None, Some(raw)) => {
                        self.emit_fan(target, raw, None, hi, count, scale_px, out);
                    }
                    (None, None) => {}
                }
            }
        }
    }

    /// Deterministic rescue batch targeting the finest high-error pixels using
    /// O(N) `select_nth_unstable_by` selection (no full sort).
    pub(crate) fn rescue_candidates(
        &mut self,
        target: &TargetCanvas,
        state: &CanvasState,
        attempt: u32,
        out: &mut Vec<Candidate>,
    ) {
        out.clear();
        let err = Self::active_err(target, state);
        let n = target.len();
        let w = target.width;

        self.pixel_scratch.clear();
        for i in 0..n {
            let e = err[i];
            if e > 0.0 && e.is_finite() {
                self.pixel_scratch.push((e, i as u32));
            }
        }
        if self.pixel_scratch.is_empty() {
            return;
        }

        let cmp = |a: &(f32, u32), b: &(f32, u32)| -> Ordering {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        };

        let top_pool = 512usize.min(self.pixel_scratch.len());
        if top_pool < self.pixel_scratch.len() {
            self.pixel_scratch.select_nth_unstable_by(top_pool - 1, cmp);
            self.pixel_scratch.truncate(top_pool);
        }
        self.pixel_scratch.sort_unstable_by(cmp);

        // Pick spatially spread high-error pixels (relax NMS on later attempts).
        let (top_k, min_dist) = match attempt {
            0 => (12usize, 3i32),
            1 => (14usize, 2i32),
            _ => (16usize, 0i32),
        };
        let mut picked: Vec<u32> = Vec::with_capacity(top_k);
        for &(_, idx) in &self.pixel_scratch {
            if min_dist > 0 {
                let x = (idx % w) as i32;
                let y = (idx / w) as i32;
                let ok = picked.iter().all(|&p| {
                    let px = (p % w) as i32;
                    let py = (p / w) as i32;
                    (px - x).abs() > min_dist || (py - y).abs() > min_dist
                });
                if !ok {
                    continue;
                }
            }
            picked.push(idx);
            if picked.len() >= top_k {
                break;
            }
        }

        let px = target.px_size;
        let sizes: &[f32] = match attempt {
            0 => &[6.0 * px, 3.8 * px, 2.4 * px],
            1 => &[2.6 * px, 1.8 * px, 1.35 * px],
            _ => &[1.5 * px, 1.15 * px, 0.90 * px],
        };
        let ratios: &[f32] = if attempt < 2 { &[1.0, 1.8, 0.55] } else { &[1.0, 1.5] };
        let rotations: &[f32] = &[0.0, 45.0, 90.0, 135.0];

        for idx in picked {
            let (wx, wy) = target.pixel_center_world(idx % w, idx / w);
            for &kind in &self.enabled {
                for &long in sizes {
                    for &ratio in ratios {
                        let width = long;
                        let height = long / ratio;
                        let sx = (width / NATIVE_SIZE).clamp(0.004, 3.0);
                        let sy = (height / NATIVE_SIZE).clamp(0.004, 3.0);
                        for &rot in rotations {
                            if kind == ShapeKind::Circle && (ratio - 1.0).abs() < 1e-3 && rot != 0.0 {
                                continue;
                            }
                            if kind != ShapeKind::Square
                                && kind != ShapeKind::RightTriangle
                                && rot != 0.0
                                && rot != 90.0
                            {
                                continue;
                            }
                            out.push(Candidate {
                                kind,
                                x: wx,
                                y: wy,
                                scale_x: sx,
                                scale_y: sy,
                                rotation: rot,
                            });
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_pyramid_matches_full_scan() {
        let w = 130usize;
        let h = 130usize;
        let mut err: Vec<f32> = (0..w * h)
            .map(|i| ((i.wrapping_mul(37) % 1009) as f32) * 1.25)
            .collect();

        let mut inc = ErrorPyramid::new(w, h);
        inc.rebuild_all(&err);

        // Apply several overlapping dirty bounding boxes (including edge/corner boxes).
        let edits = [
            (0usize, 0usize, 13usize, 17usize, 0.0f32),
            (11, 15, 79, 83, 42.5),
            (64, 64, 130, 130, 1234.75),
            (3, 50, 4, 51, 99999.0),
            (125, 126, 130, 130, 0.0),
        ];

        for (x0, y0, x1, y1, val) in edits {
            for y in y0..y1 {
                for x in x0..x1 {
                    err[y * w + x] = val + ((x + y) % 7) as f32;
                }
            }
            inc.update_bbox(&err, x0, y0, x1, y1);

            let mut full = ErrorPyramid::new(w, h);
            full.rebuild_all(&err);

            assert_eq!(inc.num_levels(), full.num_levels());
            for l in 0..inc.num_levels() {
                let a = &inc.level(l).sums;
                let b = &full.level(l).sums;
                assert_eq!(a.len(), b.len());
                for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                    assert!(
                        (va - vb).abs() <= 1e-9 * vb.abs().max(1.0),
                        "level {l} cell {i} mismatch: inc={va} full={vb}"
                    );
                }
            }
        }
    }
}
