//! Pure-Rust geometric vectorization and primitive decomposition.
//!
//! Converts a [`TargetCanvas`] into a compact stack of native Forza
//! [`ShapeLayer`] primitives (`Square`, `Circle`, `Triangle`, `RightTriangle`
//! with `skew` in `[-1, 1]`) painted back-to-front:
//!
//! 1. Anti-aliasing aware color quantization in perceptual OKLab space,
//!    building palette centers strictly from interior low-gradient pixels and
//!    cleaning 1–2 px AA fringes and micro-islands.
//! 2. Connected-component extraction with a parent → hole → island containment
//!    tree (opaque holes are filled in the parent and painted over by children).
//! 3. Sub-pixel boundary tracing with sharp-corner preservation and closed
//!    Douglas-Peucker simplification.
//! 4. Exact primitive fitting validated by rasterized mask IoU and strict
//!    transparent-spill guards: circles/ellipses, minimum-area OBB rectangles,
//!    triangles, rounded rectangles/capsules, parent-color cutout arcs/C-shapes,
//!    and maximal inscribed rectangles.
//! 5. General polygon fallback using `earcutr` triangulation, parallelogram
//!    merging into `Square + skew`, and exact QR affine conversion of arbitrary
//!    triangles into `RightTriangle` (#104) with `|skew| <= 1.0`.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::generator::{GenerationConfig, QualityPreset, ShapeSelection};
use crate::model::{
    normalize_rotation, BackgroundMode, ShapeKind, ShapeLayer, HALF_CANVAS, NATIVE_SIZE,
};
use crate::shapes::ShapeScanline;
use crate::target::{TargetCanvas, DEFAULT_SPILL_COST};

const NO_LABEL: u8 = u8::MAX;
const NO_COMP: u32 = u32::MAX;
const MAX_PALETTE_COLORS: usize = 16;

/// Hard-spill weight threshold in transparent mode: any transparent pixel whose
/// spill weight exceeds this fraction of `DEFAULT_SPILL_COST` (roughly `alpha < 35`)
/// is treated as strictly off-limits for fitted primitives.
const HARD_SPILL_WEIGHT_FRAC: f32 = 0.65;

/// Canonical `Triangle` (#103) constants matching `shapes.rs`.
const TRI_TOP: f32 = 55.430_39;
const TRI_BOTTOM: f32 = -55.430_412;
const TRI_HALF_WIDTH: f32 = 64.005_54;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Pt {
    x: f32,
    y: f32,
}

impl Pt {
    #[inline]
    fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
    #[inline]
    fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }
    #[inline]
    fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    fn cross(self, o: Self) -> f32 {
        self.x * o.y - self.y * o.x
    }
    #[inline]
    fn len_sq(self) -> f32 {
        self.x * self.x + self.y * self.y
    }
    #[inline]
    fn len(self) -> f32 {
        self.len_sq().sqrt()
    }
}

// ---------------------------------------------------------------------------
// 1. OKLab color space & anti-aliasing aware segmentation
// ---------------------------------------------------------------------------

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let x = (c * (1.0 / 255.0)).clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts sRGB `[0..255]` to perceptual OKLab `(L, a, b)`.
#[inline]
pub(crate) fn srgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let lr = srgb_to_linear(r);
    let lg = srgb_to_linear(g);
    let lb = srgb_to_linear(b);

    let l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
    let m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
    let s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;

    let l_ = l.max(0.0).cbrt();
    let m_ = m.max(0.0).cbrt();
    let s_ = s.max(0.0).cbrt();

    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

#[inline]
fn oklab_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

#[inline]
fn oklab_bin_index(lab: [f32; 3]) -> usize {
    let bl = ((lab[0].clamp(0.0, 0.9999) * 16.0) as usize).min(15);
    let ba = ((((lab[1] + 0.4) / 0.8).clamp(0.0, 0.9999) * 16.0) as usize).min(15);
    let bb = ((((lab[2] + 0.4) / 0.8).clamp(0.0, 0.9999) * 16.0) as usize).min(15);
    (bl << 8) | (ba << 4) | bb
}

struct Segmentation {
    labels: Vec<u8>,
    centroids: Vec<[f32; 3]>,
}

/// Segments opaque pixels of `target` into clean perceptual OKLab regions while
/// filtering anti-aliased transition fringes and micro-islands.
fn segment_target(target: &TargetCanvas, min_island_area: usize) -> Segmentation {
    let w = target.width as usize;
    let h = target.height as usize;
    let n = w * h;
    let opaque_count = target.opaque_count as usize;
    if opaque_count == 0 || w == 0 || h == 0 {
        return Segmentation {
            labels: vec![NO_LABEL; n],
            centroids: Vec::new(),
        };
    }

    let mut oklab = vec![[0.0f32; 3]; n];
    for i in 0..n {
        if target.opaque[i] {
            let c = target.target_rgb[i];
            oklab[i] = srgb_to_oklab(c[0], c[1], c[2]);
        }
    }

    // Collect interior low-gradient pixels so anti-aliased edges and soft alpha
    // halos do not create phantom palette clusters.
    const GRAD_THRESH_SQ: f32 = 0.042 * 0.042;
    let mut interior_indices: Vec<usize> = Vec::with_capacity(opaque_count);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            if !target.opaque[i] {
                continue;
            }
            let touches_trans = (x > 0 && !target.opaque[i - 1])
                || (x + 1 < w && !target.opaque[i + 1])
                || (y > 0 && !target.opaque[i - w])
                || (y + 1 < h && !target.opaque[i + w]);
            if touches_trans {
                continue;
            }
            let c = oklab[i];
            let mut max_d2 = 0.0f32;
            if x > 0 {
                max_d2 = max_d2.max(oklab_dist_sq(c, oklab[i - 1]));
            }
            if x + 1 < w {
                max_d2 = max_d2.max(oklab_dist_sq(c, oklab[i + 1]));
            }
            if y > 0 {
                max_d2 = max_d2.max(oklab_dist_sq(c, oklab[i - w]));
            }
            if y + 1 < h {
                max_d2 = max_d2.max(oklab_dist_sq(c, oklab[i + w]));
            }
            if max_d2 <= GRAD_THRESH_SQ {
                interior_indices.push(i);
            }
        }
    }

    if interior_indices.len() < 16 {
        interior_indices.clear();
        for i in 0..n {
            if target.opaque[i] {
                interior_indices.push(i);
            }
        }
    }

    // 1) Quantized 3D OKLab histogram over interior pixels.
    let mut bins = vec![(0u64, [0.0f64; 3]); 4096];
    for &i in &interior_indices {
        let lab = oklab[i];
        let b = &mut bins[oklab_bin_index(lab)];
        b.0 += 1;
        b.1[0] += lab[0] as f64;
        b.1[1] += lab[1] as f64;
        b.1[2] += lab[2] as f64;
    }

    let mut bin_list: Vec<(usize, u64, [f32; 3])> = Vec::with_capacity(256);
    for (idx, &(cnt, sum)) in bins.iter().enumerate() {
        if cnt > 0 {
            let inv = 1.0 / cnt as f64;
            bin_list.push((
                idx,
                cnt,
                [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32],
            ));
        }
    }
    bin_list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 2) Deterministic frequency-ordered seed selection.
    const SEED_SEP_SQ: f32 = 0.068 * 0.068;
    let min_seed_support = ((interior_indices.len() / 1200).max(4)) as u64;
    let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(MAX_PALETTE_COLORS);
    for &(_, cnt, mean) in &bin_list {
        if centroids.len() >= MAX_PALETTE_COLORS {
            break;
        }
        if !centroids.is_empty() && cnt < min_seed_support {
            break;
        }
        let far = centroids
            .iter()
            .all(|&c| oklab_dist_sq(c, mean) >= SEED_SEP_SQ);
        if far {
            centroids.push(mean);
        }
    }
    if centroids.is_empty() {
        if let Some(&(_, _, mean)) = bin_list.first() {
            centroids.push(mean);
        } else {
            return Segmentation {
                labels: vec![NO_LABEL; n],
                centroids: Vec::new(),
            };
        }
    }

    // 3) Deterministic Lloyd k-means refinement on interior pixels.
    let mut sums = vec![[0.0f64; 3]; centroids.len()];
    let mut counts = vec![0u64; centroids.len()];
    for _ in 0..12 {
        sums.fill([0.0; 3]);
        counts.fill(0);
        for &i in &interior_indices {
            let lab = oklab[i];
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, &c) in centroids.iter().enumerate() {
                let d = oklab_dist_sq(lab, c);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            counts[best] += 1;
            sums[best][0] += lab[0] as f64;
            sums[best][1] += lab[1] as f64;
            sums[best][2] += lab[2] as f64;
        }
        let mut max_shift = 0.0f32;
        for ci in 0..centroids.len() {
            if counts[ci] > 0 {
                let inv = 1.0 / counts[ci] as f64;
                let next = [
                    (sums[ci][0] * inv) as f32,
                    (sums[ci][1] * inv) as f32,
                    (sums[ci][2] * inv) as f32,
                ];
                max_shift = max_shift.max(oklab_dist_sq(centroids[ci], next));
                centroids[ci] = next;
            }
        }
        if max_shift < 1e-7 {
            break;
        }
    }

    // 4) Drop empty clusters and merge pairs closer than DELTA_MERGE in OKLab.
    let mut active_clusters: Vec<([f32; 3], u64)> = centroids
        .into_iter()
        .zip(counts.into_iter())
        .filter(|&(_, cnt)| cnt > 0)
        .collect();
    const MERGE_DIST_SQ: f32 = 0.055 * 0.055;
    loop {
        let mut best_pair: Option<(usize, usize, f32)> = None;
        for i in 0..active_clusters.len() {
            for j in (i + 1)..active_clusters.len() {
                let d2 = oklab_dist_sq(active_clusters[i].0, active_clusters[j].0);
                if d2 < MERGE_DIST_SQ {
                    if best_pair.map(|p| d2 < p.2).unwrap_or(true) {
                        best_pair = Some((i, j, d2));
                    }
                }
            }
        }
        let Some((i, j, _)) = best_pair else {
            break;
        };
        let (ci, wi) = active_clusters[i];
        let (cj, wj) = active_clusters[j];
        let wtot = (wi + wj).max(1) as f64;
        let merged = [
            ((ci[0] as f64 * wi as f64 + cj[0] as f64 * wj as f64) / wtot) as f32,
            ((ci[1] as f64 * wi as f64 + cj[1] as f64 * wj as f64) / wtot) as f32,
            ((ci[2] as f64 * wi as f64 + cj[2] as f64 * wj as f64) / wtot) as f32,
        ];
        active_clusters[i] = (merged, wi + wj);
        active_clusters.remove(j);
    }
    // Canonical deterministic ordering: largest cluster first.
    active_clusters.sort_by(|a, b| b.1.cmp(&a.1));
    let centroids: Vec<[f32; 3]> = active_clusters.into_iter().map(|(c, _)| c).collect();

    // 5) Assign every opaque pixel to its nearest cluster in OKLab.
    let mut labels = vec![NO_LABEL; n];
    for i in 0..n {
        if !target.opaque[i] {
            continue;
        }
        let lab = oklab[i];
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for (ci, &c) in centroids.iter().enumerate() {
            let d = oklab_dist_sq(lab, c);
            if d < best_d {
                best_d = d;
                best = ci as u8;
            }
        }
        labels[i] = best;
    }

    if centroids.len() > 1 {
        // 6) Deterministic AA border cleanup (2 passes): reassign thin 1px
        // transition fringes / isolated specks to the nearest neighbor label.
        let mut next_labels = labels.clone();
        for _pass in 0..2 {
            next_labels.copy_from_slice(&labels);
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let i = row + x;
                    let cur = labels[i];
                    if cur == NO_LABEL {
                        continue;
                    }
                    let mut same8 = 0u8;
                    let mut total8 = 0u8;
                    let mut counts8 = [0u8; MAX_PALETTE_COLORS];
                    let y0 = y.saturating_sub(1);
                    let y1 = (y + 1).min(h - 1);
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(w - 1);
                    for ny in y0..=y1 {
                        let nrow = ny * w;
                        for nx in x0..=x1 {
                            if nx == x && ny == y {
                                continue;
                            }
                            let nl = labels[nrow + nx];
                            if nl != NO_LABEL {
                                total8 += 1;
                                counts8[nl as usize] += 1;
                                if nl == cur {
                                    same8 += 1;
                                }
                            }
                        }
                    }

                    // Isolated pixel or thin 1px fringe surrounded mostly by other labels.
                    if same8 <= 2 && total8 >= 3 {
                        let mut best_lbl = cur;
                        let mut best_cnt = same8;
                        let mut best_d2 = oklab_dist_sq(oklab[i], centroids[cur as usize]);
                        for (lbl, &cnt) in counts8.iter().enumerate().take(centroids.len()) {
                            if cnt == 0 || lbl as u8 == cur {
                                continue;
                            }
                            let d2 = oklab_dist_sq(oklab[i], centroids[lbl]);
                            if cnt > best_cnt + 1 || (cnt >= 3 && cnt > best_cnt && d2 < best_d2 * 1.35) {
                                best_cnt = cnt;
                                best_lbl = lbl as u8;
                                best_d2 = d2;
                            }
                        }
                        if best_lbl != cur {
                            next_labels[i] = best_lbl;
                            continue;
                        }
                    }

                    // 1px AA sandwich between two different neighbor colors on opposite sides.
                    if same8 <= 3 && x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                        let l_left = labels[i - 1];
                        let l_right = labels[i + 1];
                        let l_up = labels[i - w];
                        let l_down = labels[i + w];
                        let sandwich_h = l_left != NO_LABEL
                            && l_right != NO_LABEL
                            && l_left != cur
                            && l_right != cur
                            && l_left != l_right;
                        let sandwich_v = l_up != NO_LABEL
                            && l_down != NO_LABEL
                            && l_up != cur
                            && l_down != cur
                            && l_up != l_down;
                        if sandwich_h || sandwich_v {
                            let (a, b) = if sandwich_h { (l_left, l_right) } else { (l_up, l_down) };
                            let da = oklab_dist_sq(oklab[i], centroids[a as usize]);
                            let db = oklab_dist_sq(oklab[i], centroids[b as usize]);
                            next_labels[i] = if da <= db { a } else { b };
                        }
                    }
                }
            }
            std::mem::swap(&mut labels, &mut next_labels);
        }

        // 7) Absorb micro-islands and muddy 1px outer AA halos into their
        // dominant adjacent component.
        absorb_micro_and_halo_components(target, &mut labels, &oklab, &centroids, min_island_area);
    }

    Segmentation { labels, centroids }
}

/// Absorbs tiny connected components (`area < min_island_area`) and 1px-thin
/// muddy AA fringe components into their longest-border neighbor.
fn absorb_micro_and_halo_components(
    target: &TargetCanvas,
    labels: &mut [u8],
    oklab: &[[f32; 3]],
    centroids: &[[f32; 3]],
    min_island_area: usize,
) {
    let w = target.width as usize;
    let h = target.height as usize;
    let n = w * h;
    let mut visited = vec![0u8; n];
    let mut stack: Vec<(u16, u16)> = Vec::with_capacity(512);
    let mut comp_px: Vec<usize> = Vec::with_capacity(512);

    for sy in 0..h {
        let srow = sy * w;
        for sx in 0..w {
            let start = srow + sx;
            let lbl = labels[start];
            if visited[start] != 0 || lbl == NO_LABEL {
                continue;
            }
            visited[start] = 1;
            stack.clear();
            comp_px.clear();
            stack.push((sx as u16, sy as u16));

            let mut border_counts = [0u32; MAX_PALETTE_COLORS];
            let mut touches_trans = 0u32;
            let mut interior_px = 0u32;
            let mut dist_sum = 0.0f64;

            while let Some((ux, uy)) = stack.pop() {
                let x = ux as usize;
                let y = uy as usize;
                let p = y * w + x;
                comp_px.push(p);
                dist_sum += oklab_dist_sq(oklab[p], centroids[lbl as usize]).sqrt() as f64;

                let mut all_same = true;
                let neighbors: [(bool, usize, u16, u16); 4] = [
                    (x > 0, p.wrapping_sub(1), ux.wrapping_sub(1), uy),
                    (x + 1 < w, p + 1, ux + 1, uy),
                    (y > 0, p.wrapping_sub(w), ux, uy.wrapping_sub(1)),
                    (y + 1 < h, p + w, ux, uy + 1),
                ];
                for &(in_bounds, q, nx, ny) in &neighbors {
                    if !in_bounds {
                        continue;
                    }
                    let nl = labels[q];
                    if nl == lbl {
                        if visited[q] == 0 {
                            visited[q] = 1;
                            stack.push((nx, ny));
                        }
                    } else {
                        all_same = false;
                        if nl == NO_LABEL {
                            touches_trans += 1;
                        } else {
                            border_counts[nl as usize] += 1;
                        }
                    }
                }
                if all_same {
                    interior_px += 1;
                }
            }

            let area = comp_px.len();
            let mean_dist = dist_sum / area.max(1) as f64;
            let is_tiny = area < min_island_area;
            // Purely 1px-thin muddy AA halo clinging to transparency or another label.
            let is_muddy_halo = interior_px == 0
                && mean_dist > 0.095
                && (touches_trans > 0 || area < min_island_area * 4);

            if !is_tiny && !is_muddy_halo {
                continue;
            }

            let mut best_neighbor = NO_LABEL;
            let mut best_border = 0u32;
            for (nl, &bc) in border_counts.iter().enumerate().take(centroids.len()) {
                if bc > best_border {
                    best_border = bc;
                    best_neighbor = nl as u8;
                }
            }
            if best_neighbor != NO_LABEL {
                for &p in &comp_px {
                    labels[p] = best_neighbor;
                }
            } else if area < 4 && target.background.is_transparent() {
                // Tiny isolated alpha noise speck floating in transparency.
                for &p in &comp_px {
                    labels[p] = NO_LABEL;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Connected components, holes & containment tree
// ---------------------------------------------------------------------------

struct Region {
    id: usize,
    color: [u8; 3],
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    area: usize,
    filled_area: usize,
    /// Local mask (`bw * bh`) with opaque holes filled, transparent holes kept 0.
    filled_mask: Vec<u8>,
    has_transparent_holes: bool,
    parent: Option<usize>,
    children: Vec<usize>,
}

fn extract_region_tree(target: &TargetCanvas, labels: &[u8]) -> (Vec<Region>, Vec<u32>) {
    let w = target.width as usize;
    let h = target.height as usize;
    let n = w * h;
    let mut comp_id = vec![NO_COMP; n];
    let mut regions: Vec<Region> = Vec::new();
    let mut stack: Vec<(u16, u16)> = Vec::with_capacity(1024);
    let mut pixels: Vec<(u16, u16)> = Vec::with_capacity(1024);

    // 1) Extract 4-connected components.
    for sy in 0..h {
        let srow = sy * w;
        for sx in 0..w {
            let start = srow + sx;
            let lbl = labels[start];
            if lbl == NO_LABEL || comp_id[start] != NO_COMP {
                continue;
            }
            let id = regions.len();
            let id_u32 = id as u32;
            comp_id[start] = id_u32;
            stack.clear();
            pixels.clear();
            stack.push((sx as u16, sy as u16));
            let (mut bx0, mut by0, mut bx1, mut by1) = (sx, sy, sx + 1, sy + 1);

            while let Some((ux, uy)) = stack.pop() {
                pixels.push((ux, uy));
                let x = ux as usize;
                let y = uy as usize;
                if x < bx0 {
                    bx0 = x;
                }
                if y < by0 {
                    by0 = y;
                }
                if x + 1 > bx1 {
                    bx1 = x + 1;
                }
                if y + 1 > by1 {
                    by1 = y + 1;
                }
                let p = y * w + x;
                if x > 0 && comp_id[p - 1] == NO_COMP && labels[p - 1] == lbl {
                    comp_id[p - 1] = id_u32;
                    stack.push((ux - 1, uy));
                }
                if x + 1 < w && comp_id[p + 1] == NO_COMP && labels[p + 1] == lbl {
                    comp_id[p + 1] = id_u32;
                    stack.push((ux + 1, uy));
                }
                if y > 0 && comp_id[p - w] == NO_COMP && labels[p - w] == lbl {
                    comp_id[p - w] = id_u32;
                    stack.push((ux, uy - 1));
                }
                if y + 1 < h && comp_id[p + w] == NO_COMP && labels[p + w] == lbl {
                    comp_id[p + w] = id_u32;
                    stack.push((ux, uy + 1));
                }
            }

            // Compute clean interior RGB from eroded interior pixels (never AA borders).
            let mut sum_int = [0.0f64; 3];
            let mut cnt_int = 0u64;
            let mut sum_all = [0.0f64; 3];
            for &(ux, uy) in &pixels {
                let x = ux as usize;
                let y = uy as usize;
                let p = y * w + x;
                let c = target.target_rgb[p];
                sum_all[0] += c[0] as f64;
                sum_all[1] += c[1] as f64;
                sum_all[2] += c[2] as f64;

                let interior = (x == 0 || comp_id[p - 1] == id_u32)
                    && (x + 1 == w || comp_id[p + 1] == id_u32)
                    && (y == 0 || comp_id[p - w] == id_u32)
                    && (y + 1 == h || comp_id[p + w] == id_u32);
                if interior {
                    sum_int[0] += c[0] as f64;
                    sum_int[1] += c[1] as f64;
                    sum_int[2] += c[2] as f64;
                    cnt_int += 1;
                }
            }
            let (sr, sg, sb, denom) = if cnt_int >= 4 {
                (sum_int[0], sum_int[1], sum_int[2], cnt_int as f64)
            } else {
                (sum_all[0], sum_all[1], sum_all[2], pixels.len().max(1) as f64)
            };
            let color = [
                (sr / denom).round().clamp(0.0, 255.0) as u8,
                (sg / denom).round().clamp(0.0, 255.0) as u8,
                (sb / denom).round().clamp(0.0, 255.0) as u8,
            ];

            let bw = bx1 - bx0;
            let bh = by1 - by0;
            let mut mask = vec![0u8; bw * bh];
            for &(ux, uy) in &pixels {
                mask[(uy as usize - by0) * bw + (ux as usize - bx0)] = 1;
            }

            regions.push(Region {
                id,
                color,
                bx0,
                by0,
                bx1,
                by1,
                area: pixels.len(),
                filled_area: pixels.len(),
                filled_mask: mask,
                has_transparent_holes: false,
                parent: None,
                children: Vec::new(),
            });
        }
    }

    let num_regions = regions.len();
    if num_regions == 0 {
        return (regions, comp_id);
    }

    // 2) For each region, detect internal holes, fill opaque holes, and record
    // which other regions are strictly enclosed inside its holes.
    let is_trans = target.background.is_transparent();
    let mut enclosed_by: Vec<Vec<usize>> = vec![Vec::new(); num_regions];
    let mut outside: Vec<u8> = Vec::new();
    let mut hole_seen: Vec<u8> = Vec::new();
    let mut fstack: Vec<(u16, u16)> = Vec::new();
    let mut hole_px: Vec<(usize, usize)> = Vec::new();

    for r_idx in 0..num_regions {
        let bx0 = regions[r_idx].bx0;
        let by0 = regions[r_idx].by0;
        let bw = regions[r_idx].bx1 - bx0;
        let bh = regions[r_idx].by1 - by0;
        if bw < 3 || bh < 3 || regions[r_idx].area == bw * bh {
            continue;
        }

        // Padded (bw + 2) x (bh + 2) grid so outer border is guaranteed empty.
        let pw = bw + 2;
        let ph = bh + 2;
        outside.clear();
        outside.resize(pw * ph, 0);
        fstack.clear();
        outside[0] = 1;
        fstack.push((0, 0));

        let mask = &regions[r_idx].filled_mask;
        while let Some((ux, uy)) = fstack.pop() {
            let x = ux as usize;
            let y = uy as usize;
            let neighbors = [
                (x > 0, x.wrapping_sub(1), y),
                (x + 1 < pw, x + 1, y),
                (y > 0, x, y.wrapping_sub(1)),
                (y + 1 < ph, x, y + 1),
            ];
            for &(ok, nx, ny) in &neighbors {
                if !ok {
                    continue;
                }
                let pi = ny * pw + nx;
                if outside[pi] != 0 {
                    continue;
                }
                let is_inside_region =
                    nx >= 1 && nx <= bw && ny >= 1 && ny <= bh && mask[(ny - 1) * bw + (nx - 1)] != 0;
                if !is_inside_region {
                    outside[pi] = 1;
                    fstack.push((nx as u16, ny as u16));
                }
            }
        }

        // Group non-outside zero pixels inside (bw x bh) into 4-connected holes.
        hole_seen.clear();
        hole_seen.resize(bw * bh, 0);
        let mut filled_add = 0usize;
        let mut has_trans_hole = false;
        let mut newly_filled: Vec<usize> = Vec::new();

        for ly in 0..bh {
            for lx in 0..bw {
                let li = ly * bw + lx;
                if mask[li] != 0 || hole_seen[li] != 0 || outside[(ly + 1) * pw + (lx + 1)] != 0 {
                    continue;
                }
                hole_seen[li] = 1;
                fstack.clear();
                hole_px.clear();
                fstack.push((lx as u16, ly as u16));
                let mut hole_has_transparent = false;
                let mut inside_comps: Vec<usize> = Vec::new();

                while let Some((ux, uy)) = fstack.pop() {
                    let x = ux as usize;
                    let y = uy as usize;
                    hole_px.push((x, y));
                    let gx = bx0 + x;
                    let gy = by0 + y;
                    let gp = gy * w + gx;
                    let cid = comp_id[gp];
                    if cid == NO_COMP {
                        if is_trans {
                            hole_has_transparent = true;
                        }
                    } else if cid as usize != r_idx {
                        let c = cid as usize;
                        if !inside_comps.contains(&c) {
                            inside_comps.push(c);
                        }
                    }

                    let neighbors = [
                        (x > 0, x.wrapping_sub(1), y),
                        (x + 1 < bw, x + 1, y),
                        (y > 0, x, y.wrapping_sub(1)),
                        (y + 1 < bh, x, y + 1),
                    ];
                    for &(ok, nx, ny) in &neighbors {
                        if !ok {
                            continue;
                        }
                        let ni = ny * bw + nx;
                        if mask[ni] == 0
                            && hole_seen[ni] == 0
                            && outside[(ny + 1) * pw + (nx + 1)] == 0
                        {
                            hole_seen[ni] = 1;
                            fstack.push((nx as u16, ny as u16));
                        }
                    }
                }

                for &child_id in &inside_comps {
                    if !enclosed_by[child_id].contains(&r_idx) {
                        enclosed_by[child_id].push(r_idx);
                    }
                }

                if !hole_has_transparent {
                    for &(x, y) in &hole_px {
                        newly_filled.push(y * bw + x);
                    }
                    filled_add += hole_px.len();
                } else {
                    has_trans_hole = true;
                }
            }
        }

        if !newly_filled.is_empty() {
            let reg = &mut regions[r_idx];
            for idx in newly_filled {
                reg.filled_mask[idx] = 1;
            }
            reg.filled_area += filled_add;
        }
        regions[r_idx].has_transparent_holes = has_trans_hole;
    }

    // 3) Build direct parent pointers (tightest enclosing ancestor by filled_area).
    for child_id in 0..num_regions {
        let mut best_parent: Option<(usize, usize)> = None;
        for &anc in &enclosed_by[child_id] {
            let a_area = regions[anc].filled_area;
            if a_area > regions[child_id].filled_area {
                let better = match best_parent {
                    None => true,
                    Some((p_id, p_area)) => a_area < p_area || (a_area == p_area && anc < p_id),
                };
                if better {
                    best_parent = Some((anc, a_area));
                }
            }
        }
        if let Some((p_id, _)) = best_parent {
            regions[child_id].parent = Some(p_id);
            regions[p_id].children.push(child_id);
        }
    }

    // Deterministic sibling ordering: largest filled_area first, then top-left.
    let area_key: Vec<(usize, usize, usize, usize)> = regions
        .iter()
        .map(|r| (r.filled_area, r.by0, r.bx0, r.id))
        .collect();
    for reg in &mut regions {
        reg.children.sort_by(|&a, &b| {
            area_key[b]
                .0
                .cmp(&area_key[a].0)
                .then_with(|| area_key[a].1.cmp(&area_key[b].1))
                .then_with(|| area_key[a].2.cmp(&area_key[b].2))
                .then_with(|| area_key[a].3.cmp(&area_key[b].3))
        });
    }

    (regions, comp_id)
}

// ---------------------------------------------------------------------------
// 3. Sub-pixel boundary tracing & corner-preserving Douglas-Peucker
// ---------------------------------------------------------------------------

struct Contours {
    /// Outer loop (CCW in world y-up coordinates), simplified from raw crack runs.
    outer_crack: Vec<Pt>,
    /// Sub-pixel contour points (edge midpoints + preserved sharp corners) for fitting.
    outer_subpx: Vec<Pt>,
    /// Transparent hole loops (CW in world y-up coordinates).
    holes_subpx: Vec<Vec<Pt>>,
}

#[inline]
fn grid_corner_to_world(u: f32, v: f32, bx0: usize, by0: usize, px: f32) -> Pt {
    Pt::new(
        -HALF_CANVAS + (bx0 as f32 + u) * px,
        HALF_CANVAS - (by0 as f32 + v) * px,
    )
}

fn signed_area(poly: &[Pt]) -> f32 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0f64;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        s += (a.x as f64) * (b.y as f64) - (b.x as f64) * (a.y as f64);
    }
    (0.5 * s) as f32
}

/// Extracts exact pixel-grid boundary loops from `mask` (`bw x bh`).
/// Outer loops have positive signed area (CCW in world y-up); holes are CW.
fn extract_contours(mask: &[u8], bw: usize, bh: usize, bx0: usize, by0: usize, px: f32) -> Contours {
    // Store outgoing directed edges per grid corner `(u, v)` (`u in 0..=bw`, `v in 0..=bh`).
    // Every corner has at most 2 outgoing edges (degree 2 only at diagonal saddles).
    let gw = bw + 1;
    let gh = bh + 1;
    let gn = gw * gh;
    let mut out_count = vec![0u8; gn];
    let mut out_edges = vec![[(0u16, 0u16); 2]; gn];

    let mut add_edge = |u0: usize, v0: usize, u1: usize, v1: usize| {
        let idx = v0 * gw + u0;
        let c = out_count[idx] as usize;
        if c < 2 {
            out_edges[idx][c] = (u1 as u16, v1 as u16);
            out_count[idx] = (c + 1) as u8;
        }
    };

    for y in 0..bh {
        let row = y * bw;
        for x in 0..bw {
            if mask[row + x] == 0 {
                continue;
            }
            if y + 1 == bh || mask[(y + 1) * bw + x] == 0 {
                add_edge(x, y + 1, x + 1, y + 1); // bottom: right
            }
            if x + 1 == bw || mask[row + x + 1] == 0 {
                add_edge(x + 1, y + 1, x + 1, y); // right: up
            }
            if y == 0 || mask[(y - 1) * bw + x] == 0 {
                add_edge(x + 1, y, x, y); // top: left
            }
            if x == 0 || mask[row + x - 1] == 0 {
                add_edge(x, y, x, y + 1); // left: down
            }
        }
    }

    let mut used = vec![[false; 2]; gn];
    let mut loops_grid: Vec<Vec<(u16, u16)>> = Vec::new();

    for start_v in 0..gh {
        for start_u in 0..gw {
            let s_idx = start_v * gw + start_u;
            let deg = out_count[s_idx] as usize;
            for ei in 0..deg {
                if used[s_idx][ei] {
                    continue;
                }
                used[s_idx][ei] = true;
                let mut pts: Vec<(u16, u16)> = Vec::with_capacity(64);
                let mut cur_u = start_u as u16;
                let mut cur_v = start_v as u16;
                let (mut next_u, mut next_v) = out_edges[s_idx][ei];
                pts.push((cur_u, cur_v));

                let mut guard = 0usize;
                let max_steps = gn * 4 + 16;
                while (next_u as usize != start_u || next_v as usize != start_v) && guard < max_steps {
                    guard += 1;
                    let dx_in = next_u as i32 - cur_u as i32;
                    let dy_in = next_v as i32 - cur_v as i32;
                    cur_u = next_u;
                    cur_v = next_v;
                    pts.push((cur_u, cur_v));

                    let idx = cur_v as usize * gw + cur_u as usize;
                    let d = out_count[idx] as usize;
                    let mut chosen: Option<usize> = None;
                    if d == 1 {
                        if !used[idx][0] {
                            chosen = Some(0);
                        }
                    } else if d == 2 {
                        // At a checkerboard saddle, prefer the turn toward the
                        // interior pixel: `dx_in * dy_out - dy_in * dx_out == -1`.
                        for k in 0..2 {
                            if used[idx][k] {
                                continue;
                            }
                            let (nu, nv) = out_edges[idx][k];
                            let dx_out = nu as i32 - cur_u as i32;
                            let dy_out = nv as i32 - cur_v as i32;
                            if dx_in * dy_out - dy_in * dx_out == -1 {
                                chosen = Some(k);
                                break;
                            }
                        }
                        if chosen.is_none() {
                            for k in 0..2 {
                                if !used[idx][k] {
                                    chosen = Some(k);
                                    break;
                                }
                            }
                        }
                    }
                    let Some(k) = chosen else {
                        break;
                    };
                    used[idx][k] = true;
                    let (nu, nv) = out_edges[idx][k];
                    next_u = nu;
                    next_v = nv;
                }
                if pts.len() >= 4 {
                    loops_grid.push(pts);
                }
            }
        }
    }

    let mut outer_crack = Vec::new();
    let mut outer_subpx = Vec::new();
    let mut outer_area = -1.0f32;
    let mut holes_subpx = Vec::new();

    for loop_pts in loops_grid {
        let crack_world = collapse_collinear_grid(&loop_pts, bx0, by0, px);
        let subpx_world = grid_loop_to_subpx(&loop_pts, bx0, by0, px);
        let area = signed_area(&crack_world);
        if area > 0.0 {
            if area > outer_area {
                outer_area = area;
                outer_crack = crack_world;
                outer_subpx = subpx_world;
            }
        } else if area < -1e-4 && subpx_world.len() >= 3 {
            holes_subpx.push(subpx_world);
        }
    }

    Contours {
        outer_crack,
        outer_subpx,
        holes_subpx,
    }
}

/// Removes collinear intermediate points on axis-aligned pixel-crack loops.
fn collapse_collinear_grid(pts: &[(u16, u16)], bx0: usize, by0: usize, px: f32) -> Vec<Pt> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n / 2 + 4);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let cur = pts[i];
        let next = pts[(i + 1) % n];
        let dx1 = cur.0 as i32 - prev.0 as i32;
        let dy1 = cur.1 as i32 - prev.1 as i32;
        let dx2 = next.0 as i32 - cur.0 as i32;
        let dy2 = next.1 as i32 - cur.1 as i32;
        if dx1 * dy2 - dy1 * dx2 != 0 {
            out.push(grid_corner_to_world(cur.0 as f32, cur.1 as f32, bx0, by0, px));
        }
    }
    out
}

/// Converts a unit-step grid loop into sub-pixel contour points:
/// - consecutive straight runs of length >= 3 preserve exact sharp corners at their endpoints;
/// - curved/diagonal 1–2 px staircases use exact edge midpoints (Marching-Squares iso-0.5),
///   eliminating pixel staircasing bias.
fn grid_loop_to_subpx(pts: &[(u16, u16)], bx0: usize, by0: usize, px: f32) -> Vec<Pt> {
    let n = pts.len();
    if n < 4 {
        return collapse_collinear_grid(pts, bx0, by0, px);
    }

    // Group unit steps into maximal straight runs: (start_idx, dir_x, dir_y, len).
    let mut corner_indices: Vec<usize> = Vec::new();
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let cur = pts[i];
        let next = pts[(i + 1) % n];
        let dx1 = cur.0 as i32 - prev.0 as i32;
        let dy1 = cur.1 as i32 - prev.1 as i32;
        let dx2 = next.0 as i32 - cur.0 as i32;
        let dy2 = next.1 as i32 - cur.1 as i32;
        if dx1 * dy2 - dy1 * dx2 != 0 {
            corner_indices.push(i);
        }
    }
    let nc = corner_indices.len();
    if nc < 3 {
        return collapse_collinear_grid(pts, bx0, by0, px);
    }

    let mut run_len = vec![0usize; nc];
    for ci in 0..nc {
        let a = corner_indices[ci];
        let b = corner_indices[(ci + 1) % nc];
        run_len[ci] = if b > a { b - a } else { n - a + b };
    }

    let mut out: Vec<Pt> = Vec::with_capacity(n);
    for ci in 0..nc {
        let prev_len = run_len[(ci + nc - 1) % nc];
        let cur_len = run_len[ci];
        let idx = corner_indices[ci];
        let cur = pts[idx];

        // Preserve true geometric corners where two substantial straight runs meet.
        if prev_len >= 3 && cur_len >= 3 {
            out.push(grid_corner_to_world(cur.0 as f32, cur.1 as f32, bx0, by0, px));
        } else if cur_len >= 3 {
            // Start of a long straight run coming from a curve: keep midpoint of first step
            // plus corner anchor if prev_len >= 2.
            if prev_len >= 2 {
                out.push(grid_corner_to_world(cur.0 as f32, cur.1 as f32, bx0, by0, px));
            } else {
                let next = pts[(idx + 1) % n];
                out.push(grid_corner_to_world(
                    0.5 * (cur.0 as f32 + next.0 as f32),
                    0.5 * (cur.1 as f32 + next.1 as f32),
                    bx0,
                    by0,
                    px,
                ));
            }
        } else {
            // Curved / diagonal staircase: emit exact midpoint of each unit crack edge in this run.
            for step in 0..cur_len {
                let p0 = pts[(idx + step) % n];
                let p1 = pts[(idx + step + 1) % n];
                out.push(grid_corner_to_world(
                    0.5 * (p0.0 as f32 + p1.0 as f32),
                    0.5 * (p0.1 as f32 + p1.1 as f32),
                    bx0,
                    by0,
                    px,
                ));
            }
        }
    }

    // Remove consecutive near-duplicates.
    let mut dedup: Vec<Pt> = Vec::with_capacity(out.len());
    for p in out {
        if dedup.last().map(|&q| p.sub(q).len_sq() > 1e-6).unwrap_or(true) {
            dedup.push(p);
        }
    }
    if dedup.len() > 1 && dedup[0].sub(*dedup.last().unwrap()).len_sq() <= 1e-6 {
        dedup.pop();
    }
    dedup
}

#[inline]
fn point_segment_dist_sq(p: Pt, a: Pt, b: Pt) -> f32 {
    let ab = b.sub(a);
    let len2 = ab.len_sq();
    if len2 <= 1e-12 {
        return p.sub(a).len_sq();
    }
    let t = (p.sub(a).dot(ab) / len2).clamp(0.0, 1.0);
    let proj = Pt::new(a.x + t * ab.x, a.y + t * ab.y);
    p.sub(proj).len_sq()
}

fn dp_open(pts: &[Pt], eps_sq: f32, out: &mut Vec<Pt>) {
    if pts.len() <= 2 {
        out.extend_from_slice(pts);
        return;
    }
    let first = pts[0];
    let last = *pts.last().unwrap();
    let mut max_d2 = -1.0f32;
    let mut max_i = 0usize;
    for i in 1..(pts.len() - 1) {
        let d2 = point_segment_dist_sq(pts[i], first, last);
        if d2 > max_d2 {
            max_d2 = d2;
            max_i = i;
        }
    }
    if max_d2 > eps_sq {
        let mut left = Vec::new();
        let mut right = Vec::new();
        dp_open(&pts[..=max_i], eps_sq, &mut left);
        dp_open(&pts[max_i..], eps_sq, &mut right);
        out.extend_from_slice(&left[..left.len().saturating_sub(1)]);
        out.extend_from_slice(&right);
    } else {
        out.push(first);
        out.push(last);
    }
}

/// Simplifies a closed polygon with Douglas-Peucker while preserving sharp
/// corners (`interior/exterior turn angle < 145 deg`).
fn simplify_closed_polygon(pts: &[Pt], eps: f32) -> Vec<Pt> {
    let n = pts.len();
    if n <= 3 {
        return pts.to_vec();
    }
    let eps_sq = eps * eps;

    // Detect macro sharp corners over a chord window so pixel jitter doesn't
    // create false corners while real geometric corners (< 145 deg) are anchored.
    let win = (n / 24).clamp(1, 3);
    let cos_thresh = (145.0f32).to_radians().cos(); // ~ -0.819; sharper means dot > cos_thresh
    let mut anchors: Vec<usize> = Vec::new();
    for i in 0..n {
        let p_prev = pts[(i + n - win) % n];
        let p_cur = pts[i];
        let p_next = pts[(i + win) % n];
        let v1 = p_prev.sub(p_cur);
        let v2 = p_next.sub(p_cur);
        let l1 = v1.len();
        let l2 = v2.len();
        if l1 > 1e-5 && l2 > 1e-5 {
            let cos_a = (v1.dot(v2) / (l1 * l2)).clamp(-1.0, 1.0);
            if cos_a > cos_thresh {
                // Keep local sharpest point within a small neighborhood.
                let is_peak = if let Some(&last_a) = anchors.last() {
                    if i.saturating_sub(last_a) <= win {
                        let q_prev = pts[(last_a + n - win) % n];
                        let q_cur = pts[last_a];
                        let q_next = pts[(last_a + win) % n];
                        let w1 = q_prev.sub(q_cur);
                        let w2 = q_next.sub(q_cur);
                        let prev_cos = (w1.dot(w2) / (w1.len() * w2.len()).max(1e-8)).clamp(-1.0, 1.0);
                        if cos_a > prev_cos {
                            anchors.pop();
                            true
                        } else {
                            false
                        }
                    } else {
                        true
                    }
                } else {
                    true
                };
                if is_peak {
                    anchors.push(i);
                }
            }
        }
    }

    // If fewer than 2 anchors were found (e.g. smooth oval), split at the pair
    // of farthest vertices from vertex 0 and its antipode.
    if anchors.len() < 2 {
        let mut far1 = 0usize;
        let mut d1 = -1.0f32;
        for i in 1..n {
            let d = pts[i].sub(pts[0]).len_sq();
            if d > d1 {
                d1 = d;
                far1 = i;
            }
        }
        let mut far2 = 0usize;
        let mut d2 = -1.0f32;
        for i in 0..n {
            let d = pts[i].sub(pts[far1]).len_sq();
            if d > d2 {
                d2 = d;
                far2 = i;
            }
        }
        anchors.clear();
        if far1 != far2 {
            anchors.push(far1.min(far2));
            anchors.push(far1.max(far2));
        } else {
            anchors.push(0);
            anchors.push(n / 2);
        }
    }

    anchors.sort_unstable();
    anchors.dedup();

    let mut result: Vec<Pt> = Vec::with_capacity(anchors.len() * 4);
    let mut seg: Vec<Pt> = Vec::with_capacity(n);
    let mut simp: Vec<Pt> = Vec::with_capacity(n);
    let na = anchors.len();
    for ai in 0..na {
        let start = anchors[ai];
        let end = anchors[(ai + 1) % na];
        seg.clear();
        let mut idx = start;
        loop {
            seg.push(pts[idx]);
            if idx == end {
                break;
            }
            idx = (idx + 1) % n;
        }
        simp.clear();
        dp_open(&seg, eps_sq, &mut simp);
        if simp.len() > 1 {
            result.extend_from_slice(&simp[..simp.len() - 1]);
        }
    }

    if result.len() < 3 {
        // Never collapse a valid closed loop below 3 vertices.
        return vec![pts[0], pts[n / 3], pts[(2 * n) / 3]];
    }
    result
}

// ---------------------------------------------------------------------------
// 4. Exact affine triangle & parallelogram conversion
// ---------------------------------------------------------------------------

/// Converts an arbitrary triangle `(a, b, c)` in world coordinates into 1 or 2
/// `RightTriangle` (#104) layers with `|skew| <= 1.0`.
///
/// If the largest interior angle exceeds `135 deg`, the triangle is split along
/// the altitude from the obtuse vertex into two exact right triangles (`skew = 0`).
fn triangle_to_right_triangles(a: Pt, b: Pt, c: Pt, color: [u8; 3]) -> Vec<ShapeLayer> {
    let mut pts = [a, b, c];
    let cross2 = pts[1].sub(pts[0]).cross(pts[2].sub(pts[0]));
    if cross2.abs() < 1e-6 {
        return Vec::new();
    }
    // Ensure CCW orientation.
    if cross2 < 0.0 {
        pts.swap(1, 2);
    }

    // Measure cotangent of each interior angle: `cot(theta) = dot(u, v) / cross(u, v)`.
    let mut best_k = 0usize;
    let mut best_abs_cot = f32::INFINITY;
    let mut obtuse_k: Option<usize> = None;
    for k in 0..3 {
        let p0 = pts[k];
        let p1 = pts[(k + 1) % 3];
        let p2 = pts[(k + 2) % 3];
        let u = p1.sub(p0);
        let v = p2.sub(p0);
        let cr = u.cross(v);
        if cr <= 1e-7 {
            return Vec::new();
        }
        let cot = u.dot(v) / cr;
        if cot.abs() < best_abs_cot {
            best_abs_cot = cot.abs();
            best_k = k;
        }
        // `cot(theta) < -1.0` iff `theta > 135 deg`.
        if cot < -1.0 {
            obtuse_k = Some(k);
        }
    }

    if let Some(ok) = obtuse_k {
        // Split along the altitude from obtuse vertex `p_obt` to opposite side `(p_next, p_prev)`.
        let p_obt = pts[ok];
        let p_next = pts[(ok + 1) % 3];
        let p_prev = pts[(ok + 2) % 3];
        let edge = p_prev.sub(p_next);
        let edge_len2 = edge.len_sq();
        if edge_len2 > 1e-8 {
            let t = (p_obt.sub(p_next).dot(edge) / edge_len2).clamp(1e-4, 1.0 - 1e-4);
            let foot = p_next.add(edge.scale(t));
            let mut out = Vec::with_capacity(2);
            if let Some(l1) = affine_right_triangle_ccw(foot, p_obt, p_next, color) {
                out.push(l1);
            }
            if let Some(l2) = affine_right_triangle_ccw(foot, p_prev, p_obt, color) {
                out.push(l2);
            }
            return out;
        }
    }

    let p0 = pts[best_k];
    let p1 = pts[(best_k + 1) % 3];
    let p2 = pts[(best_k + 2) % 3];
    affine_right_triangle_ccw(p0, p1, p2, color).into_iter().collect()
}

/// Exact QR affine mapping of CCW triangle `(a, b, c)` to `ShapeKind::RightTriangle`.
fn affine_right_triangle_ccw(a: Pt, b: Pt, c: Pt, color: [u8; 3]) -> Option<ShapeLayer> {
    let e1 = b.sub(a).scale(1.0 / NATIVE_SIZE);
    let e2 = c.sub(a).scale(1.0 / NATIVE_SIZE);
    let scale_x = e1.len();
    if !(scale_x > 1e-5) || !scale_x.is_finite() {
        return None;
    }
    let r1 = Pt::new(e1.x / scale_x, e1.y / scale_x);
    let r2 = Pt::new(-r1.y, r1.x);
    let scale_y = r2.dot(e2);
    if !(scale_y > 1e-5) || !scale_y.is_finite() {
        return None;
    }
    let skew = (r1.dot(e2) / scale_y).clamp(-1.0, 1.0);
    let center = b.add(c).scale(0.5);
    let rotation = normalize_rotation(r1.y.atan2(r1.x).to_degrees());

    Some(ShapeLayer {
        kind: ShapeKind::RightTriangle,
        x: center.x,
        y: center.y,
        scale_x,
        scale_y,
        rotation,
        skew,
        color,
    })
}

/// Exact QR affine mapping of CCW parallelogram `(a, b, b+c-a, c)` to `ShapeKind::Square`.
fn affine_parallelogram_square(a: Pt, b: Pt, c: Pt, color: [u8; 3]) -> Option<ShapeLayer> {
    let (p0, p1, p2) = if b.sub(a).cross(c.sub(a)) >= 0.0 {
        (a, b, c)
    } else {
        (a, c, b)
    };
    let e1 = p1.sub(p0).scale(1.0 / NATIVE_SIZE);
    let e2 = p2.sub(p0).scale(1.0 / NATIVE_SIZE);
    let scale_x = e1.len();
    if !(scale_x > 1e-5) || !scale_x.is_finite() {
        return None;
    }
    let r1 = Pt::new(e1.x / scale_x, e1.y / scale_x);
    let r2 = Pt::new(-r1.y, r1.x);
    let scale_y = r2.dot(e2);
    if !(scale_y > 1e-5) || !scale_y.is_finite() {
        return None;
    }
    let skew = r1.dot(e2) / scale_y;
    if !skew.is_finite() || skew.abs() > 1.0 {
        return None;
    }
    let center = p1.add(p2).scale(0.5);
    let rotation = normalize_rotation(r1.y.atan2(r1.x).to_degrees());
    Some(ShapeLayer {
        kind: ShapeKind::Square,
        x: center.x,
        y: center.y,
        scale_x,
        scale_y,
        rotation,
        skew,
        color,
    })
}

/// Exact affine mapping of CCW triangle `(a, b, c)` to `ShapeKind::Triangle` (#103)
/// used when `RightTriangle` is disabled by the user.
fn triangle_to_iso_triangles(a: Pt, b: Pt, c: Pt, color: [u8; 3]) -> Vec<ShapeLayer> {
    let mut pts = [a, b, c];
    let cross2 = pts[1].sub(pts[0]).cross(pts[2].sub(pts[0]));
    if cross2.abs() < 1e-6 {
        return Vec::new();
    }
    if cross2 < 0.0 {
        pts.swap(1, 2);
    }
    let tri_h = TRI_TOP - TRI_BOTTOM;
    // Choose the base edge whose midpoint-to-apex vector has minimum |skew|.
    let mut best: Option<(f32, ShapeLayer)> = None;
    for k in 0..3 {
        let p0 = pts[k];
        let p1 = pts[(k + 1) % 3];
        let p2 = pts[(k + 2) % 3];
        let e1 = p1.sub(p0).scale(1.0 / (2.0 * TRI_HALF_WIDTH));
        let mid = p0.add(p1).scale(0.5);
        let e2 = p2.sub(mid).scale(1.0 / tri_h);
        let scale_x = e1.len();
        if !(scale_x > 1e-5) {
            continue;
        }
        let r1 = Pt::new(e1.x / scale_x, e1.y / scale_x);
        let r2 = Pt::new(-r1.y, r1.x);
        let scale_y = r2.dot(e2);
        if !(scale_y > 1e-5) {
            continue;
        }
        let skew = r1.dot(e2) / scale_y;
        if skew.is_finite() && skew.abs() <= 1.0 {
            let center = mid.sub(e2.scale(TRI_BOTTOM));
            let layer = ShapeLayer {
                kind: ShapeKind::Triangle,
                x: center.x,
                y: center.y,
                scale_x,
                scale_y,
                rotation: normalize_rotation(r1.y.atan2(r1.x).to_degrees()),
                skew,
                color,
            };
            if best.as_ref().map(|b| skew.abs() < b.0).unwrap_or(true) {
                best = Some((skew.abs(), layer));
            }
        }
    }
    if let Some((_, layer)) = best {
        return vec![layer];
    }
    // Split along longest-side altitude so both halves are right triangles (|skew| <= 0.6).
    let mut longest_k = 0usize;
    let mut longest_d2 = -1.0f32;
    for k in 0..3 {
        let d2 = pts[(k + 1) % 3].sub(pts[k]).len_sq();
        if d2 > longest_d2 {
            longest_d2 = d2;
            longest_k = k;
        }
    }
    let p0 = pts[longest_k];
    let p1 = pts[(longest_k + 1) % 3];
    let p2 = pts[(longest_k + 2) % 3];
    let edge = p1.sub(p0);
    let t = (p2.sub(p0).dot(edge) / edge.len_sq().max(1e-8)).clamp(0.1, 0.9);
    let foot = p0.add(edge.scale(t));
    let mut out = Vec::new();
    for tri in [(p0, foot, p2), (foot, p1, p2)] {
        let e1 = tri.1.sub(tri.0).scale(1.0 / (2.0 * TRI_HALF_WIDTH));
        let mid = tri.0.add(tri.1).scale(0.5);
        let e2 = tri.2.sub(mid).scale(1.0 / tri_h);
        let sx = e1.len();
        if sx > 1e-5 {
            let r1 = Pt::new(e1.x / sx, e1.y / sx);
            let r2 = Pt::new(-r1.y, r1.x);
            let sy = r2.dot(e2);
            if sy > 1e-5 {
                let skew = (r1.dot(e2) / sy).clamp(-1.0, 1.0);
                let center = mid.sub(e2.scale(TRI_BOTTOM));
                out.push(ShapeLayer {
                    kind: ShapeKind::Triangle,
                    x: center.x,
                    y: center.y,
                    scale_x: sx,
                    scale_y: sy,
                    rotation: normalize_rotation(r1.y.atan2(r1.x).to_degrees()),
                    skew,
                    color,
                });
            }
        }
    }
    out
}

/// Converts a triangle `(a, b, c)` into native layers respecting `enabled`.
fn emit_triangle(a: Pt, b: Pt, c: Pt, color: [u8; 3], enabled: ShapeSelection) -> Vec<ShapeLayer> {
    if enabled.right_triangle {
        triangle_to_right_triangles(a, b, c, color)
    } else if enabled.triangle {
        triangle_to_iso_triangles(a, b, c, color)
    } else {
        // Fallback when both triangle primitives are disabled: emit a thin
        // circle/square centered on the triangle's centroid.
        let cx = (a.x + b.x + c.x) / 3.0;
        let cy = (a.y + b.y + c.y) / 3.0;
        let area = 0.5 * b.sub(a).cross(c.sub(a)).abs();
        let r = (area / PI).sqrt().max(0.2);
        let kind = if enabled.square { ShapeKind::Square } else { ShapeKind::Circle };
        vec![ShapeLayer::with_size(kind, cx, cy, 2.0 * r, 2.0 * r, 0.0, color)]
    }
}

// ---------------------------------------------------------------------------
// 5. Mask IoU & Spill Evaluator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct FitEval {
    iou: f32,
    hard_spill: u32,
    soft_spill: u32,
}

/// Evaluates `layers` (painted in order; layers whose color matches `region.color`
/// set the mask to 1, while cutout layers with another color clear it back to 0)
/// against `region.filled_mask` on the target grid.
///
/// Also enforces zero painting on deeply transparent pixels (`hard_spill`) and,
/// when `allowed_cutout_comp` is `Some(parent_id)`, verifies that cutout layers
/// only touch pixels belonging to `region.id` or `parent_id`.
fn eval_layers_against_region(
    target: &TargetCanvas,
    region: &Region,
    comp_id: &[u32],
    layers: &[ShapeLayer],
    allowed_cutout_comp: Option<u32>,
    scratch: &mut Vec<u8>,
) -> Option<FitEval> {
    if layers.is_empty() {
        return None;
    }
    let w = target.width as usize;
    let h = target.height as usize;
    let is_trans = target.background.is_transparent();
    let hard_spill_thresh = DEFAULT_SPILL_COST * HARD_SPILL_WEIGHT_FRAC;

    // Determine padded evaluation box covering both the region bbox and all candidate layers.
    let mut ex0 = region.bx0;
    let mut ey0 = region.by0;
    let mut ex1 = region.bx1;
    let mut ey1 = region.by1;
    let mut scans: Vec<(ShapeScanline, bool)> = Vec::with_capacity(layers.len());
    for l in layers {
        let Some(scan) = ShapeScanline::from_layer(l, target.width, target.height, target.px_size)
        else {
            continue;
        };
        ex0 = ex0.min(scan.x0);
        ey0 = ey0.min(scan.y0);
        ex1 = ex1.max(scan.x1);
        ey1 = ey1.max(scan.y1);
        let is_fg = l.color == region.color;
        scans.push((scan, is_fg));
    }
    if scans.is_empty() {
        return None;
    }

    let ew = ex1 - ex0;
    let eh = ey1 - ey0;
    scratch.clear();
    scratch.resize(ew * eh, 0);

    let reg_id_u32 = region.id as u32;
    for &(scan, is_fg) in &scans {
        let val = u8::from(is_fg);
        for py in scan.y0..scan.y1 {
            if let Some((ix0, ix1)) = scan.row_span(py) {
                if !is_fg {
                    // Cutout layer: verify it never paints over an unrelated sibling or transparency.
                    let allowed = allowed_cutout_comp?;
                    let grow = py * w;
                    for gx in ix0..ix1 {
                        let cid = comp_id[grow + gx];
                        if cid != allowed && cid != reg_id_u32 {
                            return None;
                        }
                    }
                }
                let lrow = (py - ey0) * ew;
                scratch[lrow + (ix0 - ex0)..lrow + (ix1 - ex0)].fill(val);
            }
        }
    }

    let mut inter = 0u32;
    let mut union = 0u32;
    let mut hard_spill = 0u32;
    let mut soft_spill = 0u32;
    let bw = region.bx1 - region.bx0;

    for ly in 0..eh {
        let gy = ey0 + ly;
        let grow = gy * w;
        let lrow = ly * ew;
        let in_ry = gy >= region.by0 && gy < region.by1;
        let rrow = if in_ry { (gy - region.by0) * bw } else { 0 };
        for lx in 0..ew {
            let pred = scratch[lrow + lx] != 0;
            let gx = ex0 + lx;
            let truth = if in_ry && gx >= region.bx0 && gx < region.bx1 {
                region.filled_mask[rrow + (gx - region.bx0)] != 0
            } else {
                false
            };
            if pred && truth {
                inter += 1;
                union += 1;
            } else if pred || truth {
                union += 1;
                if pred && is_trans {
                    let gp = grow + gx;
                    if !target.opaque[gp] {
                        soft_spill += 1;
                        if target.weight[gp] >= hard_spill_thresh {
                            hard_spill += 1;
                        }
                    }
                }
            }
        }
    }

    let _ = h;
    Some(FitEval {
        iou: inter as f32 / union.max(1) as f32,
        hard_spill,
        soft_spill,
    })
}

/// Checks if a single primitive fit passes both IoU and transparent-spill guards.
#[inline]
fn fit_is_acceptable(eval: FitEval, min_iou: f32, max_soft_spill: u32) -> bool {
    eval.iou >= min_iou && eval.hard_spill == 0 && eval.soft_spill <= max_soft_spill
}

/// Short deterministic sub-pixel pattern search maximizing mask IoU (with zero hard spill)
/// for a single fitted Circle or Square layer.
fn refine_primitive_on_mask(
    target: &TargetCanvas,
    region: &Region,
    comp_id: &[u32],
    mut best: ShapeLayer,
    mut best_eval: FitEval,
    max_soft_spill: u32,
    scratch: &mut Vec<u8>,
) -> (ShapeLayer, FitEval) {
    let px = target.px_size;
    let mut step_pos = 0.75 * px;
    let mut step_scale = 0.025f32;
    let mut step_rot = 2.0f32;
    let is_iso_circle =
        best.kind == ShapeKind::Circle && (best.scale_x - best.scale_y).abs() < 1e-3;

    let is_better = |cand: FitEval, cur: FitEval| -> bool {
        if cand.hard_spill > 0 {
            return false;
        }
        if cur.hard_spill > 0 {
            return true;
        }
        if cand.soft_spill > max_soft_spill && cur.soft_spill <= max_soft_spill {
            return false;
        }
        if cand.iou > cur.iou + 1e-5 {
            return true;
        }
        (cand.iou - cur.iou).abs() <= 1e-5 && cand.soft_spill < cur.soft_spill
    };

    for _round in 0..3 {
        let mut improved = false;
        let base = best.clone();
        let mut trials: Vec<ShapeLayer> = Vec::with_capacity(12);

        for (dx, dy) in [(step_pos, 0.0), (-step_pos, 0.0), (0.0, step_pos), (0.0, -step_pos)] {
            let mut m = base.clone();
            m.x += dx;
            m.y += dy;
            trials.push(m);
        }
        let up = step_scale.exp();
        let dn = (-step_scale).exp();
        if is_iso_circle {
            let mut m1 = base.clone();
            m1.scale_x = (m1.scale_x * up).clamp(0.004, 4.0);
            m1.scale_y = m1.scale_x;
            trials.push(m1);
            let mut m2 = base.clone();
            m2.scale_x = (m2.scale_x * dn).clamp(0.004, 4.0);
            m2.scale_y = m2.scale_x;
            trials.push(m2);
        } else {
            for (fx, fy) in [(up, 1.0), (dn, 1.0), (1.0, up), (1.0, dn)] {
                let mut m = base.clone();
                m.scale_x = (m.scale_x * fx).clamp(0.004, 4.0);
                m.scale_y = (m.scale_y * fy).clamp(0.004, 4.0);
                trials.push(m);
            }
            for dr in [step_rot, -step_rot] {
                let mut m = base.clone();
                m.rotation = normalize_rotation(m.rotation + dr);
                trials.push(m);
            }
        }

        for cand in trials {
            if let Some(ev) = eval_layers_against_region(
                target,
                region,
                comp_id,
                std::slice::from_ref(&cand),
                None,
                scratch,
            ) {
                if is_better(ev, best_eval) {
                    best = cand;
                    best_eval = ev;
                    improved = true;
                }
            }
        }
        if !improved {
            step_pos *= 0.5;
            step_scale *= 0.5;
            step_rot *= 0.5;
        }
    }
    (best, best_eval)
}

// ---------------------------------------------------------------------------
// 6. Primitive Fitters (Circle/Ellipse, OBB, Triangle, Rounded Rect, C-Arc, Bars)
// ---------------------------------------------------------------------------

/// Algebraic Kåsa circle fit refined with 6 Gauss-Newton geometric iterations
/// so partial circular arcs (e.g. a 240° "C") produce an unbiased center and radius.
fn fit_circle_kasa(pts: &[Pt]) -> Option<(f32, f32, f32)> {
    let n = pts.len();
    if n < 6 {
        return None;
    }
    // Center coordinates first for numerical stability.
    let (mut mx, mut my) = (0.0f64, 0.0f64);
    for &p in pts {
        mx += p.x as f64;
        my += p.y as f64;
    }
    mx /= n as f64;
    my /= n as f64;

    let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
    let (mut sxz, mut syz, mut sz) = (0.0f64, 0.0f64, 0.0f64);
    for &p in pts {
        let u = p.x as f64 - mx;
        let v = p.y as f64 - my;
        let z = u * u + v * v;
        sxx += u * u;
        syy += v * v;
        sxy += u * v;
        sxz += u * z;
        syz += v * z;
        sz += z;
    }
    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1e-10 {
        return None;
    }
    let uc = 0.5 * (syy * sxz - sxy * syz) / det;
    let vc = 0.5 * (sxx * syz - sxy * sxz) / det;
    let r2 = uc * uc + vc * vc + sz / n as f64;
    if !(r2 > 1e-6) || !r2.is_finite() {
        return None;
    }
    let mut cx = mx + uc;
    let mut cy = my + vc;
    let mut r = r2.sqrt();

    // 6 geometric Gauss-Newton steps minimizing sum (dist(p, c) - r)^2.
    for _ in 0..6 {
        let (mut j00, mut j01, mut j02) = (0.0f64, 0.0f64, 0.0f64);
        let (mut j11, mut j12, mut j22) = (0.0f64, 0.0f64, 0.0f64);
        let (mut b0, mut b1, mut b2) = (0.0f64, 0.0f64, 0.0f64);
        for &p in pts {
            let dx = cx - p.x as f64;
            let dy = cy - p.y as f64;
            let d = (dx * dx + dy * dy).sqrt();
            if d < 1e-8 {
                continue;
            }
            let ux = dx / d;
            let uy = dy / d;
            let res = d - r;
            j00 += ux * ux;
            j01 += ux * uy;
            j02 -= ux;
            j11 += uy * uy;
            j12 -= uy;
            j22 += 1.0;
            b0 -= ux * res;
            b1 -= uy * res;
            b2 += res;
        }
        // Solve 3x3 symmetric normal equations with tiny Levenberg damping.
        j00 += 1e-6;
        j11 += 1e-6;
        j22 += 1e-6;
        let det3 = j00 * (j11 * j22 - j12 * j12)
            - j01 * (j01 * j22 - j12 * j02)
            + j02 * (j01 * j12 - j11 * j02);
        if det3.abs() < 1e-12 {
            break;
        }
        let inv = 1.0 / det3;
        let dx = inv
            * (b0 * (j11 * j22 - j12 * j12)
                - j01 * (b1 * j22 - j12 * b2)
                + j02 * (b1 * j12 - j11 * b2));
        let dy = inv
            * (j00 * (b1 * j22 - j12 * b2)
                - b0 * (j01 * j22 - j12 * j02)
                + j02 * (j01 * b2 - b1 * j02));
        let dr = inv
            * (j00 * (j11 * b2 - b1 * j12)
                - j01 * (j01 * b2 - b1 * j02)
                + b0 * (j01 * j12 - j11 * j02));
        if !dx.is_finite() || !dy.is_finite() || !dr.is_finite() {
            break;
        }
        cx += dx;
        cy += dy;
        r = (r + dr).max(1e-4);
        if dx * dx + dy * dy + dr * dr < 1e-10 {
            break;
        }
    }

    if !cx.is_finite() || !cy.is_finite() || !(r > 1e-4) {
        return None;
    }
    Some((cx as f32, cy as f32, r as f32))
}

/// Fits a circle or rotated ellipse to `region` using Kåsa circle fit and
/// 2nd-order mask moments.
fn try_fit_circle_or_ellipse(
    target: &TargetCanvas,
    region: &Region,
    comp_id: &[u32],
    contour_pts: &[Pt],
    min_iou: f32,
    max_soft_spill: u32,
    scratch: &mut Vec<u8>,
) -> Option<ShapeLayer> {
    let bw = region.bx1 - region.bx0;
    let bh = region.by1 - region.by0;
    let px = target.px_size;

    let mut candidates: Vec<ShapeLayer> = Vec::with_capacity(4);

    // 1) Kåsa algebraic circle on sub-pixel boundary points.
    if let Some((cx, cy, r)) = fit_circle_kasa(contour_pts) {
        let s = (2.0 * r / NATIVE_SIZE).clamp(0.004, 4.0);
        candidates.push(ShapeLayer {
            kind: ShapeKind::Circle,
            x: cx,
            y: cy,
            scale_x: s,
            scale_y: s,
            rotation: 0.0,
            skew: 0.0,
            color: region.color,
        });
    }

    // 2) 2nd-order central moments over the filled mask (exact for ellipses & circles).
    let (mut m0, mut mx, mut my) = (0.0f64, 0.0f64, 0.0f64);
    for ly in 0..bh {
        let wy = HALF_CANVAS - ((region.by0 + ly) as f32 + 0.5) * px;
        let row = ly * bw;
        for lx in 0..bw {
            if region.filled_mask[row + lx] != 0 {
                let wx = -HALF_CANVAS + ((region.bx0 + lx) as f32 + 0.5) * px;
                m0 += 1.0;
                mx += wx as f64;
                my += wy as f64;
            }
        }
    }
    if m0 >= 4.0 {
        let cx = mx / m0;
        let cy = my / m0;
        let (mut cxx, mut cyy, mut cxy) = (0.0f64, 0.0f64, 0.0f64);
        for ly in 0..bh {
            let dy = (HALF_CANVAS - ((region.by0 + ly) as f32 + 0.5) * px) as f64 - cy;
            let row = ly * bw;
            for lx in 0..bw {
                if region.filled_mask[row + lx] != 0 {
                    let dx = (-HALF_CANVAS + ((region.bx0 + lx) as f32 + 0.5) * px) as f64 - cx;
                    cxx += dx * dx;
                    cyy += dy * dy;
                    cxy += dx * dy;
                }
            }
        }
        cxx /= m0;
        cyy /= m0;
        cxy /= m0;
        let tr = cxx + cyy;
        let diff = cxx - cyy;
        let disc = (diff * diff + 4.0 * cxy * cxy).sqrt();
        let lam1 = (0.5 * (tr + disc)).max(1e-8);
        let lam2 = (0.5 * (tr - disc)).max(1e-8);
        let r1 = (2.0 * lam1.sqrt()) as f32;
        let r2 = (2.0 * lam2.sqrt()) as f32;
        let theta = normalize_rotation((0.5 * (2.0 * cxy).atan2(diff)).to_degrees() as f32);

        // Isotropic circle from area.
        let r_iso = ((m0 * (px as f64) * (px as f64)) / std::f64::consts::PI).sqrt() as f32;
        let s_iso = (2.0 * r_iso / NATIVE_SIZE).clamp(0.004, 4.0);
        candidates.push(ShapeLayer {
            kind: ShapeKind::Circle,
            x: cx as f32,
            y: cy as f32,
            scale_x: s_iso,
            scale_y: s_iso,
            rotation: 0.0,
            skew: 0.0,
            color: region.color,
        });

        // Rotated ellipse from principal axes.
        candidates.push(ShapeLayer {
            kind: ShapeKind::Circle,
            x: cx as f32,
            y: cy as f32,
            scale_x: (2.0 * r1 / NATIVE_SIZE).clamp(0.004, 4.0),
            scale_y: (2.0 * r2 / NATIVE_SIZE).clamp(0.004, 4.0),
            rotation: theta,
            skew: 0.0,
            color: region.color,
        });
    }

    let mut best: Option<(ShapeLayer, FitEval)> = None;
    for cand in candidates {
        if let Some(ev) = eval_layers_against_region(
            target,
            region,
            comp_id,
            std::slice::from_ref(&cand),
            None,
            scratch,
        ) {
            let better = match &best {
                None => true,
                Some((_, bev)) => {
                    if ev.hard_spill == 0 && bev.hard_spill > 0 {
                        true
                    } else if ev.hard_spill > 0 && bev.hard_spill == 0 {
                        false
                    } else {
                        ev.iou > bev.iou
                    }
                }
            };
            if better {
                best = Some((cand, ev));
            }
        }
    }

    let (best_layer, best_ev) = best?;
    if best_ev.iou < min_iou - 0.045 {
        return None;
    }
    let (refined, rev) = refine_primitive_on_mask(
        target,
        region,
        comp_id,
        best_layer,
        best_ev,
        max_soft_spill,
        scratch,
    );
    if fit_is_acceptable(rev, min_iou, max_soft_spill) {
        Some(refined)
    } else {
        None
    }
}

/// 2D Convex Hull via Andrew's monotone chain (CCW, no duplicates).
fn convex_hull(pts: &[Pt]) -> Vec<Pt> {
    if pts.len() <= 3 {
        return pts.to_vec();
    }
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| {
        a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y))
    });
    sorted.dedup_by(|a, b| a.sub(*b).len_sq() < 1e-8);
    if sorted.len() <= 2 {
        return sorted;
    }
    let mut lower: Vec<Pt> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 {
            let o = lower[lower.len() - 2];
            let a = lower[lower.len() - 1];
            if a.sub(o).cross(p.sub(o)) <= 0.0 {
                lower.pop();
            } else {
                break;
            }
        }
        lower.push(p);
    }
    let mut upper: Vec<Pt> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 {
            let o = upper[upper.len() - 2];
            let a = upper[upper.len() - 1];
            if a.sub(o).cross(p.sub(o)) <= 0.0 {
                upper.pop();
            } else {
                break;
            }
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

#[derive(Debug, Clone, Copy)]
struct Obb {
    cx: f32,
    cy: f32,
    width: f32,
    height: f32,
    rotation_deg: f32,
    area: f32,
}

/// Minimum-area Oriented Bounding Box via rotating calipers over convex hull edges.
fn minimum_area_obb(hull: &[Pt]) -> Option<Obb> {
    let n = hull.len();
    if n < 3 {
        return None;
    }
    let mut best: Option<Obb> = None;
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        let edge = b.sub(a);
        let len = edge.len();
        if len < 1e-6 {
            continue;
        }
        let ux = edge.x / len;
        let uy = edge.y / len;
        let vx = -uy;
        let vy = ux;

        let (mut min_u, mut max_u) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
        for &p in hull {
            let pu = p.x * ux + p.y * uy;
            let pv = p.x * vx + p.y * vy;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }
        let w = max_u - min_u;
        let h = max_v - min_v;
        let area = w * h;
        if best.map(|o| area < o.area).unwrap_or(true) {
            let cu = 0.5 * (min_u + max_u);
            let cv = 0.5 * (min_v + max_v);
            let cx = cu * ux + cv * vx;
            let cy = cu * uy + cv * vy;
            let rot = normalize_rotation(uy.atan2(ux).to_degrees());
            best = Some(Obb {
                cx,
                cy,
                width: w,
                height: h,
                rotation_deg: rot,
                area,
            });
        }
    }
    best
}

fn obb_to_square_layer(obb: Obb, color: [u8; 3]) -> ShapeLayer {
    ShapeLayer {
        kind: ShapeKind::Square,
        x: obb.cx,
        y: obb.cy,
        scale_x: (obb.width / NATIVE_SIZE).clamp(0.004, 4.0),
        scale_y: (obb.height / NATIVE_SIZE).clamp(0.004, 4.0),
        rotation: obb.rotation_deg,
        skew: 0.0,
        color,
    }
}

fn aabb_to_square_layer(region: &Region, px: f32) -> ShapeLayer {
    let left = -HALF_CANVAS + region.bx0 as f32 * px;
    let right = -HALF_CANVAS + region.bx1 as f32 * px;
    let top = HALF_CANVAS - region.by0 as f32 * px;
    let bottom = HALF_CANVAS - region.by1 as f32 * px;
    ShapeLayer::with_size(
        ShapeKind::Square,
        0.5 * (left + right),
        0.5 * (top + bottom),
        (right - left).max(px),
        (top - bottom).max(px),
        0.0,
        region.color,
    )
}

/// Tries to fit a single rotated or axis-aligned `Square` to `region`.
fn try_fit_obb_square(
    target: &TargetCanvas,
    region: &Region,
    comp_id: &[u32],
    obb: Option<Obb>,
    min_iou: f32,
    max_soft_spill: u32,
    scratch: &mut Vec<u8>,
) -> (Option<ShapeLayer>, f32) {
    let mut cands = Vec::with_capacity(2);
    cands.push(aabb_to_square_layer(region, target.px_size));
    if let Some(o) = obb {
        cands.push(obb_to_square_layer(o, region.color));
    }

    let mut best: Option<(ShapeLayer, FitEval)> = None;
    for cand in cands {
        if let Some(ev) = eval_layers_against_region(
            target,
            region,
            comp_id,
            std::slice::from_ref(&cand),
            None,
            scratch,
        ) {
            let better = match &best {
                None => true,
                Some((_, bev)) => {
                    if ev.hard_spill == 0 && bev.hard_spill > 0 {
                        true
                    } else if ev.hard_spill > 0 && bev.hard_spill == 0 {
                        false
                    } else {
                        ev.iou > bev.iou
                    }
                }
            };
            if better {
                best = Some((cand, ev));
            }
        }
    }

    let Some((best_layer, best_ev)) = best else {
        return (None, 0.0);
    };
    let raw_iou = best_ev.iou;
    if raw_iou < min_iou - 0.04 {
        return (None, raw_iou);
    }
    let (refined, rev) = refine_primitive_on_mask(
        target,
        region,
        comp_id,
        best_layer,
        best_ev,
        max_soft_spill,
        scratch,
    );
    if fit_is_acceptable(rev, min_iou, max_soft_spill) {
        (Some(refined), rev.iou)
    } else {
        (None, rev.iou.max(raw_iou))
    }
}

/// Tries to fit a single arbitrary triangle (`RightTriangle` + `skew`) if the
/// simplified contour approximates a triangle.
fn try_fit_triangle(
    target: &TargetCanvas,
    region: &Region,
    comp_id: &[u32],
    contour_pts: &[Pt],
    enabled: ShapeSelection,
    min_iou: f32,
    max_soft_spill: u32,
    scratch: &mut Vec<u8>,
) -> Option<Vec<ShapeLayer>> {
    if !enabled.right_triangle && !enabled.triangle {
        return None;
    }
    let px = target.px_size;
    let diag = (((region.bx1 - region.bx0).pow(2) + (region.by1 - region.by0).pow(2)) as f32).sqrt() * px;
    for &frac in &[0.03f32, 0.06, 0.10] {
        let simp = simplify_closed_polygon(contour_pts, (diag * frac).max(px));
        if simp.len() == 3 {
            let layers = emit_triangle(simp[0], simp[1], simp[2], region.color, enabled);
            if let Some(ev) =
                eval_layers_against_region(target, region, comp_id, &layers, None, scratch)
            {
                if fit_is_acceptable(ev, min_iou, max_soft_spill) {
                    return Some(layers);
                }
            }
        }
    }
    None
}

/// Builds a rounded rectangle (or stadium/capsule when `2*r ~= min(w, h)`) in
/// the OBB frame using `Square` + `Circle` primitives (3 to 6 layers).
fn build_rounded_rect_layers(obb: Obb, radius: f32, color: [u8; 3]) -> Vec<ShapeLayer> {
    let w = obb.width.max(0.0);
    let h = obb.height.max(0.0);
    let r = radius.clamp(0.0, 0.5 * w.min(h));
    let (sin, cos) = obb.rotation_deg.to_radians().sin_cos();
    let to_world = |lx: f32, ly: f32| -> (f32, f32) {
        (obb.cx + cos * lx - sin * ly, obb.cy + sin * lx + cos * ly)
    };

    let mut out = Vec::with_capacity(6);
    if 2.0 * r >= 0.94 * w.min(h) {
        // Capsule / stadium: 1 body rectangle + 2 end circles (3 layers).
        if w >= h {
            let body_w = (w - 2.0 * r).max(0.0);
            if body_w > 1e-3 {
                out.push(ShapeLayer::with_size(
                    ShapeKind::Square,
                    obb.cx,
                    obb.cy,
                    body_w,
                    h,
                    obb.rotation_deg,
                    color,
                ));
            }
            for sx in [-0.5 * body_w, 0.5 * body_w] {
                let (wx, wy) = to_world(sx, 0.0);
                out.push(ShapeLayer::with_size(
                    ShapeKind::Circle,
                    wx,
                    wy,
                    2.0 * r,
                    2.0 * r,
                    0.0,
                    color,
                ));
            }
        } else {
            let body_h = (h - 2.0 * r).max(0.0);
            if body_h > 1e-3 {
                out.push(ShapeLayer::with_size(
                    ShapeKind::Square,
                    obb.cx,
                    obb.cy,
                    w,
                    body_h,
                    obb.rotation_deg,
                    color,
                ));
            }
            for sy in [-0.5 * body_h, 0.5 * body_h] {
                let (wx, wy) = to_world(0.0, sy);
                out.push(ShapeLayer::with_size(
                    ShapeKind::Circle,
                    wx,
                    wy,
                    2.0 * r,
                    2.0 * r,
                    0.0,
                    color,
                ));
            }
        }
        return out;
    }

    // Standard rounded rectangle: 2 crossed rectangles + 4 corner circles (6 layers).
    let iw = (w - 2.0 * r).max(1e-3);
    let ih = (h - 2.0 * r).max(1e-3);
    out.push(ShapeLayer::with_size(
        ShapeKind::Square,
        obb.cx,
        obb.cy,
        iw,
        h,
        obb.rotation_deg,
        color,
    ));
    out.push(ShapeLayer::with_size(
        ShapeKind::Square,
        obb.cx,
        obb.cy,
        w,
        ih,
        obb.rotation_deg,
        color,
    ));
    let hx = 0.5 * iw;
    let hy = 0.5 * ih;
    for &(lx, ly) in &[(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)] {
        let (wx, wy) = to_world(lx, ly);
        out.push(ShapeLayer::with_size(
            ShapeKind::Circle,
            wx,
            wy,
            2.0 * r,
            2.0 * r,
            0.0,
            color,
        ));
    }
    out
}

/// Tries to fit a rounded rectangle or capsule (3–6 layers) when OBB IoU is
/// between 0.78 and `min_iou` and the shape is convex.
fn try_fit_rounded_rect(
    target: &TargetCanvas,
    region: &Region,
    comp_id: &[u32],
    obb: Obb,
    obb_iou: f32,
    hull_area: f32,
    min_iou: f32,
    max_soft_spill: u32,
    scratch: &mut Vec<u8>,
) -> Option<Vec<ShapeLayer>> {
    if obb_iou < 0.76 || obb_iou >= min_iou {
        return None;
    }
    let px = target.px_size;
    let area_world = region.filled_area as f32 * px * px;
    if hull_area <= 1e-4 || area_world / hull_area < 0.94 {
        return None;
    }
    let max_r = 0.5 * obb.width.min(obb.height);
    if max_r <= px * 1.05 {
        return None;
    }
    let deficit = (obb.area - area_world).max(0.0);
    let r_est = (deficit / (4.0 - PI)).sqrt().clamp(px, max_r);
    let mut best: Option<(Vec<ShapeLayer>, FitEval)> = None;
    for &mult in &[0.85f32, 1.0, 1.15] {
        let r = (r_est * mult).clamp(px, max_r);
        let layers = build_rounded_rect_layers(obb, r, region.color);
        if let Some(ev) = eval_layers_against_region(target, region, comp_id, &layers, None, scratch)
        {
            if fit_is_acceptable(ev, min_iou, max_soft_spill) {
                if best.as_ref().map(|b| ev.iou > b.1.iou).unwrap_or(true) {
                    best = Some((layers, ev));
                }
            }
        }
    }
    best.map(|(l, _)| l)
}

/// Largest all-nonzero rectangle in a binary mask (`bw x bh`) via histogram stack.
fn largest_inscribed_rect(
    mask: &[u8],
    bw: usize,
    bh: usize,
    heights: &mut Vec<usize>,
    stack: &mut Vec<(usize, usize)>,
) -> Option<(usize, usize, usize, usize)> {
    if bw == 0 || bh == 0 {
        return None;
    }
    heights.clear();
    heights.resize(bw, 0);
    let mut best = (0usize, 0usize, 0usize, 0usize);
    let mut best_area = 0usize;
    for row in 0..=bh {
        if row < bh {
            let rs = &mask[row * bw..row * bw + bw];
            for x in 0..bw {
                if rs[x] != 0 {
                    heights[x] += 1;
                } else {
                    heights[x] = 0;
                }
            }
        } else {
            heights.fill(0);
        }
        let bottom = if row < bh { row + 1 } else { bh };
        stack.clear();
        for x in 0..=bw {
            let cur = if x < bw { heights[x] } else { 0 };
            let mut start = x;
            while let Some(&(sx, sh)) = stack.last() {
                if sh <= cur {
                    break;
                }
                stack.pop();
                let area = sh * (x - sx);
                if area > best_area {
                    best_area = area;
                    best = (sx, bottom - sh, x, bottom);
                }
                start = sx;
            }
            if cur > 0 && stack.last().map(|&(_, sh)| sh < cur).unwrap_or(true) {
                stack.push((start, cur));
            }
        }
    }
    if best_area == 0 {
        None
    } else {
        Some(best)
    }
}

/// Tries to decompose a rectilinear region (e.g. letters `H`, `E`, `L`, `T`, `F`,
/// bars) into `<= 5` maximal inscribed rectangles in axis-aligned or OBB frame.
fn try_fit_maximal_rectangles(
    target: &TargetCanvas,
    region: &Region,
    comp_id: &[u32],
    obb: Option<Obb>,
    min_iou: f32,
    max_soft_spill: u32,
    scratch: &mut Vec<u8>,
) -> Option<Vec<ShapeLayer>> {
    const MAX_RECTS: usize = 5;
    let bw = region.bx1 - region.bx0;
    let bh = region.by1 - region.by0;
    let px = target.px_size;

    let mut heights = Vec::with_capacity(bw);
    let mut stack = Vec::with_capacity(bw + 1);

    // 1) Axis-aligned maximal inscribed rectangles.
    let mut work = region.filled_mask.clone();
    let mut aa_layers: Vec<ShapeLayer> = Vec::with_capacity(MAX_RECTS);
    for _ in 0..MAX_RECTS {
        let Some((x0, y0, x1, y1)) =
            largest_inscribed_rect(&work, bw, bh, &mut heights, &mut stack)
        else {
            break;
        };
        let rect_area = (x1 - x0) * (y1 - y0);
        if rect_area < 2 {
            break;
        }
        for yy in y0..y1 {
            work[yy * bw + x0..yy * bw + x1].fill(0);
        }
        let left = -HALF_CANVAS + (region.bx0 + x0) as f32 * px;
        let right = -HALF_CANVAS + (region.bx0 + x1) as f32 * px;
        let top = HALF_CANVAS - (region.by0 + y0) as f32 * px;
        let bottom = HALF_CANVAS - (region.by0 + y1) as f32 * px;
        aa_layers.push(ShapeLayer::with_size(
            ShapeKind::Square,
            0.5 * (left + right),
            0.5 * (top + bottom),
            right - left,
            top - bottom,
            0.0,
            region.color,
        ));
        if let Some(ev) =
            eval_layers_against_region(target, region, comp_id, &aa_layers, None, scratch)
        {
            if fit_is_acceptable(ev, min_iou, max_soft_spill) {
                return Some(aa_layers);
            }
        }
    }

    // 2) OBB-rotated maximal inscribed rectangles (when OBB is noticeably rotated).
    if let Some(o) = obb {
        let rem90 = o.rotation_deg % 90.0;
        let dist90 = rem90.min(90.0 - rem90);
        if dist90 > 4.0 && o.width > 4.0 * px && o.height > 4.0 * px {
            let rw = (o.width / px).ceil().clamp(2.0, 512.0) as usize;
            let rh = (o.height / px).ceil().clamp(2.0, 512.0) as usize;
            let (sin, cos) = o.rotation_deg.to_radians().sin_cos();
            let mut rmask = vec![0u8; rw * rh];
            let half_w = 0.5 * o.width;
            let half_h = 0.5 * o.height;
            let cell_w = o.width / rw as f32;
            let cell_h = o.height / rh as f32;
            for ry in 0..rh {
                let ly = half_h - (ry as f32 + 0.5) * cell_h;
                let row = ry * rw;
                for rx in 0..rw {
                    let lx = -half_w + (rx as f32 + 0.5) * cell_w;
                    let wx = o.cx + cos * lx - sin * ly;
                    let wy = o.cy + sin * lx + cos * ly;
                    let (gx, gy) = target.world_to_pixel(wx, wy);
                    if gx >= region.bx0 as i32
                        && gx < region.bx1 as i32
                        && gy >= region.by0 as i32
                        && gy < region.by1 as i32
                    {
                        let mx = (gx as usize) - region.bx0;
                        let my = (gy as usize) - region.by0;
                        if region.filled_mask[my * bw + mx] != 0 {
                            rmask[row + rx] = 1;
                        }
                    }
                }
            }
            let mut rot_layers: Vec<ShapeLayer> = Vec::with_capacity(MAX_RECTS);
            for _ in 0..MAX_RECTS {
                let Some((x0, y0, x1, y1)) =
                    largest_inscribed_rect(&rmask, rw, rh, &mut heights, &mut stack)
                else {
                    break;
                };
                if (x1 - x0) * (y1 - y0) < 2 {
                    break;
                }
                for yy in y0..y1 {
                    rmask[yy * rw + x0..yy * rw + x1].fill(0);
                }
                let lx0 = -half_w + x0 as f32 * cell_w;
                let lx1 = -half_w + x1 as f32 * cell_w;
                let ly0 = half_h - y1 as f32 * cell_h;
                let ly1 = half_h - y0 as f32 * cell_h;
                let lcx = 0.5 * (lx0 + lx1);
                let lcy = 0.5 * (ly0 + ly1);
                let wx = o.cx + cos * lcx - sin * lcy;
                let wy = o.cy + sin * lcx + cos * lcy;
                rot_layers.push(ShapeLayer::with_size(
                    ShapeKind::Square,
                    wx,
                    wy,
                    lx1 - lx0,
                    ly1 - ly0,
                    o.rotation_deg,
                    region.color,
                ));
                if let Some(ev) =
                    eval_layers_against_region(target, region, comp_id, &rot_layers, None, scratch)
                {
                    if fit_is_acceptable(ev, min_iou, max_soft_spill) {
                        return Some(rot_layers);
                    }
                }
            }
        }
    }

    None
}

/// Fits a concave open-ring / rounded-C / U-shaped region sitting inside an opaque
/// parent by painting a clean outer primitive (circle or rounded rectangle) followed
/// by 1–2 parent-colored cutout primitives (verified not to overwrite any sibling).
#[allow(clippy::too_many_arguments)]
fn try_fit_parent_cutout(
    target: &TargetCanvas,
    region: &Region,
    parent: &Region,
    comp_id: &[u32],
    contour_pts: &[Pt],
    hull: &[Pt],
    obb: Option<Obb>,
    enabled: ShapeSelection,
    min_iou: f32,
    max_soft_spill: u32,
    scratch: &mut Vec<u8>,
) -> Option<Vec<ShapeLayer>> {
    if !enabled.square || !enabled.circle {
        return None;
    }
    let px = target.px_size;
    let bw = region.bx1 - region.bx0;
    let bh = region.by1 - region.by0;
    let area_world = region.filled_area as f32 * px * px;
    let hull_area = signed_area(hull).abs();
    if hull_area <= 1e-4 || area_world / hull_area > 0.90 {
        return None;
    }

    let parent_id = parent.id as u32;
    let parent_color = parent.color;

    // Strategy A: Circular/open-ring arc (like a round "C"):
    // Fit outer circle to the sub-pixel convex hull vertices (outer arc), inner
    // circle to the inner concavity boundary, and 1 rectangle for the opening gap.
    let subpx_hull = convex_hull(contour_pts);
    if subpx_hull.len() >= 6 {
        if let Some((cx, cy, r_out)) = fit_circle_kasa(&subpx_hull) {
            if r_out > 3.0 * px {
                // Collect inner-arc points strictly inside the outer circle.
                let mut inner_pts: Vec<Pt> = contour_pts
                    .iter()
                    .copied()
                    .filter(|p| {
                        let d = ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt();
                        d < r_out - 2.0 * px
                    })
                    .collect();
                // Refine inner radius using median distance of the lower cluster.
                let mut inner_dists: Vec<f32> = inner_pts
                    .iter()
                    .map(|p| ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt())
                    .collect();
                inner_dists.sort_by(|a, b| a.total_cmp(b));
                let r_in_est = if inner_dists.len() >= 6 {
                    // Use the 25th percentile to avoid end-cap transition points.
                    let q = inner_dists[inner_dists.len() / 4];
                    inner_pts.retain(|p| {
                        let d = ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt();
                        (d - q).abs() <= 2.0 * px
                    });
                    if inner_pts.len() >= 4 {
                        let sum: f32 = inner_pts
                            .iter()
                            .map(|p| ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt())
                            .sum();
                        sum / inner_pts.len() as f32
                    } else {
                        q
                    }
                } else {
                    0.0
                };

                if r_in_est > 1.5 * px && r_in_est < r_out - 1.5 * px {
                    let outer_layer = ShapeLayer::with_size(
                        ShapeKind::Circle,
                        cx,
                        cy,
                        2.0 * r_out,
                        2.0 * r_out,
                        0.0,
                        region.color,
                    );
                    let inner_layer = ShapeLayer::with_size(
                        ShapeKind::Circle,
                        cx,
                        cy,
                        2.0 * r_in_est,
                        2.0 * r_in_est,
                        0.0,
                        parent_color,
                    );

                    // Compute remaining deficit mask inside the ring (`outer \ (inner U region)`),
                    // and extract ONLY its largest 4-connected component so 1px perimeter
                    // discretization fringes around the outer arc do not pollute the gap bbox.
                    let outer_scan = ShapeScanline::from_layer(
                        &outer_layer,
                        target.width,
                        target.height,
                        px,
                    );
                    let inner_scan = ShapeScanline::from_layer(
                        &inner_layer,
                        target.width,
                        target.height,
                        px,
                    );
                    if let (Some(os), Some(is)) = (outer_scan, inner_scan) {
                        let ow = os.x1 - os.x0;
                        let oh = os.y1 - os.y0;
                        let mut def_mask = vec![0u8; ow * oh];
                        let w = target.width as usize;
                        for py in os.y0..os.y1 {
                            let Some((ix0, ix1)) = os.row_span(py) else {
                                continue;
                            };
                            let in_span = if py >= is.y0 && py < is.y1 {
                                is.row_span(py)
                            } else {
                                None
                            };
                            let drow = (py - os.y0) * ow;
                            for gx in ix0..ix1 {
                                if let Some((a, b)) = in_span {
                                    if gx >= a && gx < b {
                                        continue;
                                    }
                                }
                                let in_reg = gx >= region.bx0
                                    && gx < region.bx1
                                    && py >= region.by0
                                    && py < region.by1
                                    && region.filled_mask[(py - region.by0) * bw + (gx - region.bx0)]
                                        != 0;
                                if !in_reg && comp_id[py * w + gx] == parent_id {
                                    def_mask[drow + (gx - os.x0)] = 1;
                                }
                            }
                        }

                        // Find the largest 4-connected component in `def_mask` (the opening gap).
                        let mut seen = vec![0u8; ow * oh];
                        let mut stk: Vec<(u16, u16)> = Vec::new();
                        let mut cur_comp: Vec<(usize, usize)> = Vec::new();
                        let mut best_gap: Vec<(usize, usize)> = Vec::new();
                        for sy in 0..oh {
                            for sx in 0..ow {
                                let si = sy * ow + sx;
                                if def_mask[si] == 0 || seen[si] != 0 {
                                    continue;
                                }
                                seen[si] = 1;
                                stk.clear();
                                cur_comp.clear();
                                stk.push((sx as u16, sy as u16));
                                while let Some((ux, uy)) = stk.pop() {
                                    let x = ux as usize;
                                    let y = uy as usize;
                                    cur_comp.push((os.x0 + x, os.y0 + y));
                                    let nbs = [
                                        (x > 0, x.wrapping_sub(1), y),
                                        (x + 1 < ow, x + 1, y),
                                        (y > 0, x, y.wrapping_sub(1)),
                                        (y + 1 < oh, x, y + 1),
                                    ];
                                    for &(ok, nx, ny) in &nbs {
                                        if ok {
                                            let ni = ny * ow + nx;
                                            if def_mask[ni] != 0 && seen[ni] == 0 {
                                                seen[ni] = 1;
                                                stk.push((nx as u16, ny as u16));
                                            }
                                        }
                                    }
                                }
                                if cur_comp.len() > best_gap.len() {
                                    std::mem::swap(&mut best_gap, &mut cur_comp);
                                }
                            }
                        }

                        if best_gap.len() >= 8 {
                            let mut gap_pts: Vec<Pt> = Vec::with_capacity(best_gap.len());
                            let mut gap_min_x = f32::INFINITY;
                            let mut gap_max_x = f32::NEG_INFINITY;
                            let mut gap_min_y = f32::INFINITY;
                            let mut gap_max_y = f32::NEG_INFINITY;
                            for &(gx, gy) in &best_gap {
                                let (wx, wy) = target.pixel_center_world(gx as u32, gy as u32);
                                gap_min_x = gap_min_x.min(wx - 0.5 * px);
                                gap_max_x = gap_max_x.max(wx + 0.5 * px);
                                gap_min_y = gap_min_y.min(wy - 0.5 * px);
                                gap_max_y = gap_max_y.max(wy + 0.5 * px);
                                gap_pts.push(Pt::new(wx, wy));
                            }

                            let mut gap_rects = Vec::with_capacity(3);
                            let gcx = 0.5 * (gap_min_x + gap_max_x);
                            let gcy = 0.5 * (gap_min_y + gap_max_y);
                            let gw = (gap_max_x - gap_min_x).max(px);
                            let gh = (gap_max_y - gap_min_y).max(px);
                            // Axis-aligned gap rect padded radially (into the inner circle and past
                            // the outer arc) without expanding tangentially into the arc tips.
                            let radial_horiz = (gcx - cx).abs() >= (gcy - cy).abs();
                            gap_rects.push(ShapeLayer::with_size(
                                ShapeKind::Square,
                                gcx,
                                gcy,
                                if radial_horiz { gw + 2.0 * px } else { gw },
                                if radial_horiz { gh } else { gh + 2.0 * px },
                                0.0,
                                parent_color,
                            ));
                            gap_rects.push(ShapeLayer::with_size(
                                ShapeKind::Square,
                                gcx,
                                gcy,
                                gw,
                                gh,
                                0.0,
                                parent_color,
                            ));
                            let gap_hull = convex_hull(&gap_pts);
                            if let Some(gap_obb) = minimum_area_obb(&gap_hull) {
                                gap_rects.push(ShapeLayer::with_size(
                                    ShapeKind::Square,
                                    gap_obb.cx,
                                    gap_obb.cy,
                                    gap_obb.width,
                                    gap_obb.height,
                                    gap_obb.rotation_deg,
                                    parent_color,
                                ));
                            }

                            let mut best_arc: Option<(Vec<ShapeLayer>, FitEval)> = None;
                            for gap_rect in gap_rects {
                                let cand = vec![outer_layer.clone(), inner_layer.clone(), gap_rect];
                                if let Some(ev) = eval_layers_against_region(
                                    target,
                                    region,
                                    comp_id,
                                    &cand,
                                    Some(parent_id),
                                    scratch,
                                ) {
                                    if best_arc.as_ref().map(|b| ev.iou > b.1.iou).unwrap_or(true) {
                                        best_arc = Some((cand, ev));
                                    }
                                }
                            }
                            if let Some((mut cand, mut best_ev)) = best_arc {
                                // Short sub-pixel refinement on outer/inner radii.
                                for &step in &[0.5 * px, 0.25 * px] {
                                    let ds = 2.0 * step / NATIVE_SIZE;
                                    for idx in [0usize, 1usize] {
                                        for &delta in &[ds, -ds] {
                                            let mut trial = cand.clone();
                                            let ns = (trial[idx].scale_x + delta).clamp(0.004, 4.0);
                                            trial[idx].scale_x = ns;
                                            trial[idx].scale_y = ns;
                                            if let Some(ev) = eval_layers_against_region(
                                                target,
                                                region,
                                                comp_id,
                                                &trial,
                                                Some(parent_id),
                                                scratch,
                                            ) {
                                                if ev.hard_spill == 0 && ev.iou > best_ev.iou + 1e-5 {
                                                    cand = trial;
                                                    best_ev = ev;
                                                }
                                            }
                                        }
                                    }
                                }
                                if fit_is_acceptable(best_ev, min_iou, max_soft_spill) {
                                    return Some(cand);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Strategy B: Rounded-rectangle C/U shape:
    // Outer rounded rectangle (AABB / OBB frame) + parent-colored inner cutout
    // (1–2 plain rectangles or inner rounded rectangle + mouth rectangle).
    let aabb_obb = {
        let left = -HALF_CANVAS + region.bx0 as f32 * px;
        let right = -HALF_CANVAS + region.bx1 as f32 * px;
        let top = HALF_CANVAS - region.by0 as f32 * px;
        let bottom = HALF_CANVAS - region.by1 as f32 * px;
        let w_w = (right - left).max(px);
        let h_w = (top - bottom).max(px);
        Obb {
            cx: 0.5 * (left + right),
            cy: 0.5 * (top + bottom),
            width: w_w,
            height: h_w,
            rotation_deg: 0.0,
            area: w_w * h_w,
        }
    };
    let mut frames: Vec<Obb> = Vec::with_capacity(2);
    frames.push(aabb_obb);
    if let Some(o) = obb {
        let rem90 = o.rotation_deg % 90.0;
        let dist90 = rem90.min(90.0 - rem90);
        if dist90 > 2.0 {
            frames.push(o);
        }
    }

    let rect_px_to_layer = |x0: usize, y0: usize, x1: usize, y1: usize| -> ShapeLayer {
        let left = -HALF_CANVAS + (region.bx0 + x0) as f32 * px;
        let right = -HALF_CANVAS + (region.bx0 + x1) as f32 * px;
        let top = HALF_CANVAS - (region.by0 + y0) as f32 * px;
        let bottom = HALF_CANVAS - (region.by0 + y1) as f32 * px;
        ShapeLayer::with_size(
            ShapeKind::Square,
            0.5 * (left + right),
            0.5 * (top + bottom),
            (right - left).max(px),
            (top - bottom).max(px),
            0.0,
            parent_color,
        )
    };

    let mut best_rr_cutout: Option<(Vec<ShapeLayer>, FitEval)> = None;
    let w = target.width as usize;

    for frame in frames {
        let min_side = frame.width.min(frame.height);
        let max_r = 0.5 * min_side;
        if max_r <= px * 1.05 {
            continue;
        }
        let is_axis_aligned = frame.rotation_deg.abs() < 1e-3;
        for &r_frac in &[0.14f32, 0.20, 0.25, 0.30, 0.36, 0.44] {
            let r = (min_side * r_frac).clamp(px, max_r);
            let outer_layers = build_rounded_rect_layers(frame, r, region.color);
            // Rasterize outer rounded rect on region's bbox to extract deficit mask.
            let mut outer_mask = vec![0u8; bw * bh];
            for l in &outer_layers {
                if let Some(scan) = ShapeScanline::from_layer(l, target.width, target.height, px) {
                    let ry0 = scan.y0.max(region.by0);
                    let ry1 = scan.y1.min(region.by1);
                    for py in ry0..ry1 {
                        if let Some((ix0, ix1)) =
                            scan.row_span_clipped(py, region.bx0, region.bx1)
                        {
                            let row = (py - region.by0) * bw;
                            outer_mask[row + (ix0 - region.bx0)..row + (ix1 - region.bx0)].fill(1);
                        }
                    }
                }
            }
            // Deficit = outer_mask \ region.filled_mask.
            let mut deficit = vec![0u8; bw * bh];
            let mut def_cnt = 0usize;
            let mut safe = true;
            for ly in 0..bh {
                let row = ly * bw;
                let grow = (region.by0 + ly) * w;
                for lx in 0..bw {
                    let i = row + lx;
                    if outer_mask[i] != 0 && region.filled_mask[i] == 0 {
                        if comp_id[grow + region.bx0 + lx] != parent_id {
                            safe = false;
                            break;
                        }
                        deficit[i] = 1;
                        def_cnt += 1;
                    }
                }
                if !safe {
                    break;
                }
            }
            if !safe || def_cnt < 8 {
                continue;
            }

            let mut consider = |cand: Vec<ShapeLayer>, scratch: &mut Vec<u8>| {
                if let Some(ev) = eval_layers_against_region(
                    target,
                    region,
                    comp_id,
                    &cand,
                    Some(parent_id),
                    scratch,
                ) {
                    if fit_is_acceptable(ev, min_iou, max_soft_spill) {
                        let better = match &best_rr_cutout {
                            None => true,
                            Some((bl, bev)) => {
                                if ev.iou > bev.iou + 0.004 {
                                    true
                                } else if (ev.iou - bev.iou).abs() <= 0.004 {
                                    cand.len() < bl.len()
                                        || (cand.len() == bl.len() && ev.iou > bev.iou)
                                } else {
                                    false
                                }
                            }
                        };
                        if better {
                            best_rr_cutout = Some((cand, ev));
                        }
                    }
                }
            };

            // Sub-strategy B1: up to 2 maximal inscribed rectangles (sharp inner cavity).
            {
                let mut heights = Vec::with_capacity(bw);
                let mut stack = Vec::with_capacity(bw + 1);
                let mut cand_layers = outer_layers.clone();
                let mut def_work = deficit.clone();
                for _ in 0..2 {
                    let Some((x0, y0, x1, y1)) =
                        largest_inscribed_rect(&def_work, bw, bh, &mut heights, &mut stack)
                    else {
                        break;
                    };
                    if (x1 - x0) * (y1 - y0) < 4 {
                        break;
                    }
                    for yy in y0..y1 {
                        def_work[yy * bw + x0..yy * bw + x1].fill(0);
                    }
                    cand_layers.push(rect_px_to_layer(x0, y0, x1, y1));
                    consider(cand_layers.clone(), scratch);
                }
            }

            // Sub-strategy B2: inner rounded cavity + opening mouth rectangle
            // (handles rounded-rectangle C / U with rounded inner corners cleanly).
            if is_axis_aligned {
                // Extract the largest 4-connected component of `deficit` so minor
                // outer-corner residuals do not skew the cavity/mouth bounds.
                let mut seen = vec![0u8; bw * bh];
                let mut stk: Vec<(u16, u16)> = Vec::new();
                let mut cur_comp: Vec<(usize, usize)> = Vec::new();
                let mut main_comp: Vec<(usize, usize)> = Vec::new();
                for sy in 0..bh {
                    for sx in 0..bw {
                        let si = sy * bw + sx;
                        if deficit[si] == 0 || seen[si] != 0 {
                            continue;
                        }
                        seen[si] = 1;
                        stk.clear();
                        cur_comp.clear();
                        stk.push((sx as u16, sy as u16));
                        while let Some((ux, uy)) = stk.pop() {
                            let x = ux as usize;
                            let y = uy as usize;
                            cur_comp.push((x, y));
                            let nbs = [
                                (x > 0, x.wrapping_sub(1), y),
                                (x + 1 < bw, x + 1, y),
                                (y > 0, x, y.wrapping_sub(1)),
                                (y + 1 < bh, x, y + 1),
                            ];
                            for &(ok, nx, ny) in &nbs {
                                if ok {
                                    let ni = ny * bw + nx;
                                    if deficit[ni] != 0 && seen[ni] == 0 {
                                        seen[ni] = 1;
                                        stk.push((nx as u16, ny as u16));
                                    }
                                }
                            }
                        }
                        if cur_comp.len() > main_comp.len() {
                            std::mem::swap(&mut main_comp, &mut cur_comp);
                        }
                    }
                }

                if main_comp.len() >= 16 {
                    let (mut dx0, mut dy0, mut dx1, mut dy1) = (bw, bh, 0usize, 0usize);
                    for &(x, y) in &main_comp {
                        dx0 = dx0.min(x);
                        dy0 = dy0.min(y);
                        dx1 = dx1.max(x + 1);
                        dy1 = dy1.max(y + 1);
                    }

                    // Determine cavity bbox + optional mouth rect by checking which
                    // outer edge of the region bbox the opening touches.
                    let mut cav_mouth: Option<((usize, usize, usize, usize), Option<(usize, usize, usize, usize)>)> = None;
                    if dx1 == bw {
                        // Open on the right (standard "C").
                        let (mut my0, mut my1) = (bh, 0usize);
                        for &(x, y) in &main_comp {
                            if x + 1 == bw {
                                my0 = my0.min(y);
                                my1 = my1.max(y + 1);
                            }
                        }
                        if my0 < my1 && (my1 - my0) < (dy1 - dy0) {
                            let mut cav_x1 = dx0;
                            for &(x, y) in &main_comp {
                                if y < my0 || y >= my1 {
                                    cav_x1 = cav_x1.max(x + 1);
                                }
                            }
                            if cav_x1 > dx0 + 2 {
                                cav_mouth = Some((
                                    (dx0, dy0, cav_x1, dy1),
                                    Some((cav_x1.saturating_sub(1), my0, bw, my1)),
                                ));
                            }
                        } else {
                            cav_mouth = Some(((dx0, dy0, dx1, dy1), None));
                        }
                    } else if dx0 == 0 {
                        // Open on the left (mirrored "C").
                        let (mut my0, mut my1) = (bh, 0usize);
                        for &(x, y) in &main_comp {
                            if x == 0 {
                                my0 = my0.min(y);
                                my1 = my1.max(y + 1);
                            }
                        }
                        if my0 < my1 && (my1 - my0) < (dy1 - dy0) {
                            let mut cav_x0 = dx1;
                            for &(x, y) in &main_comp {
                                if y < my0 || y >= my1 {
                                    cav_x0 = cav_x0.min(x);
                                }
                            }
                            if dx1 > cav_x0 + 2 {
                                cav_mouth = Some((
                                    (cav_x0, dy0, dx1, dy1),
                                    Some((0, my0, (cav_x0 + 1).min(bw), my1)),
                                ));
                            }
                        } else {
                            cav_mouth = Some(((dx0, dy0, dx1, dy1), None));
                        }
                    } else if dy0 == 0 {
                        // Open on the top ("U").
                        let (mut mx0, mut mx1) = (bw, 0usize);
                        for &(x, y) in &main_comp {
                            if y == 0 {
                                mx0 = mx0.min(x);
                                mx1 = mx1.max(x + 1);
                            }
                        }
                        if mx0 < mx1 && (mx1 - mx0) < (dx1 - dx0) {
                            let mut cav_y0 = dy1;
                            for &(x, y) in &main_comp {
                                if x < mx0 || x >= mx1 {
                                    cav_y0 = cav_y0.min(y);
                                }
                            }
                            if dy1 > cav_y0 + 2 {
                                cav_mouth = Some((
                                    (dx0, cav_y0, dx1, dy1),
                                    Some((mx0, 0, mx1, (cav_y0 + 1).min(bh))),
                                ));
                            }
                        } else {
                            cav_mouth = Some(((dx0, dy0, dx1, dy1), None));
                        }
                    } else if dy1 == bh {
                        // Open on the bottom ("n").
                        let (mut mx0, mut mx1) = (bw, 0usize);
                        for &(x, y) in &main_comp {
                            if y + 1 == bh {
                                mx0 = mx0.min(x);
                                mx1 = mx1.max(x + 1);
                            }
                        }
                        if mx0 < mx1 && (mx1 - mx0) < (dx1 - dx0) {
                            let mut cav_y1 = dy0;
                            for &(x, y) in &main_comp {
                                if x < mx0 || x >= mx1 {
                                    cav_y1 = cav_y1.max(y + 1);
                                }
                            }
                            if cav_y1 > dy0 + 2 {
                                cav_mouth = Some((
                                    (dx0, dy0, dx1, cav_y1),
                                    Some((mx0, cav_y1.saturating_sub(1), mx1, bh)),
                                ));
                            }
                        } else {
                            cav_mouth = Some(((dx0, dy0, dx1, dy1), None));
                        }
                    }

                    if let Some(((cx0, cy0, cx1, cy1), mouth_opt)) = cav_mouth {
                        let cw = cx1 - cx0;
                        let ch = cy1 - cy0;
                        if cw >= 3 && ch >= 3 {
                            let mut cav_px = 0usize;
                            for &(x, y) in &main_comp {
                                if x >= cx0 && x < cx1 && y >= cy0 && y < cy1 {
                                    cav_px += 1;
                                }
                            }
                            let cav_bbox_area = (cw * ch) as f32;
                            let cav_def_world = (cav_bbox_area - cav_px as f32).max(0.0) * px * px;
                            let cleft = -HALF_CANVAS + (region.bx0 + cx0) as f32 * px;
                            let cright = -HALF_CANVAS + (region.bx0 + cx1) as f32 * px;
                            let ctop = HALF_CANVAS - (region.by0 + cy0) as f32 * px;
                            let cbot = HALF_CANVAS - (region.by0 + cy1) as f32 * px;
                            let cav_obb = Obb {
                                cx: 0.5 * (cleft + cright),
                                cy: 0.5 * (ctop + cbot),
                                width: cright - cleft,
                                height: ctop - cbot,
                                rotation_deg: 0.0,
                                area: (cright - cleft) * (ctop - cbot),
                            };
                            let cav_max_r = 0.5 * cav_obb.width.min(cav_obb.height);
                            let r_in_est = (cav_def_world / (4.0 - PI)).sqrt();

                            // Try both plain rectangle cavity and rounded rectangle cavity.
                            let mouth_layer =
                                mouth_opt.map(|(mx0, my0, mx1, my1)| rect_px_to_layer(mx0, my0, mx1, my1));
                            {
                                let mut cand = outer_layers.clone();
                                cand.push(rect_px_to_layer(cx0, cy0, cx1, cy1));
                                if let Some(m) = &mouth_layer {
                                    cand.push(m.clone());
                                }
                                consider(cand, scratch);
                            }
                            if r_in_est >= 1.0 * px && cav_max_r > px {
                                for &mult in &[0.85f32, 1.0, 1.15] {
                                    let r_in = (r_in_est * mult).clamp(px, cav_max_r);
                                    let mut cand = outer_layers.clone();
                                    cand.extend(build_rounded_rect_layers(cav_obb, r_in, parent_color));
                                    if let Some(m) = &mouth_layer {
                                        cand.push(m.clone());
                                    }
                                    consider(cand, scratch);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some((layers, _)) = best_rr_cutout {
        return Some(layers);
    }

    None
}

// ---------------------------------------------------------------------------
// 7. General Polygon Fallback (earcutr + parallelogram merge)
// ---------------------------------------------------------------------------

fn triangulate_polygon_fallback(
    contours: &Contours,
    color: [u8; 3],
    enabled: ShapeSelection,
    eps: f32,
    px: f32,
) -> Vec<ShapeLayer> {
    let outer = simplify_closed_polygon(&contours.outer_subpx, eps);
    if outer.len() < 3 {
        return Vec::new();
    }

    let mut flat_pts: Vec<Pt> = Vec::with_capacity(outer.len() + 32);
    let mut coords: Vec<f64> = Vec::with_capacity(outer.len() * 2 + 64);
    let mut hole_indices: Vec<usize> = Vec::new();

    for &p in &outer {
        flat_pts.push(p);
        coords.push(p.x as f64);
        coords.push(p.y as f64);
    }
    for hole in &contours.holes_subpx {
        let sh = simplify_closed_polygon(hole, eps);
        if sh.len() < 3 {
            continue;
        }
        hole_indices.push(flat_pts.len());
        for &p in &sh {
            flat_pts.push(p);
            coords.push(p.x as f64);
            coords.push(p.y as f64);
        }
    }

    let indices = match earcutr::earcut(&coords, &hole_indices, 2) {
        Ok(idx) => idx,
        Err(_) => return Vec::new(),
    };
    if indices.len() < 3 {
        return Vec::new();
    }

    let min_tri_area = 0.25 * px * px;
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(indices.len() / 3);
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
        let area = 0.5 * flat_pts[i1].sub(flat_pts[i0]).cross(flat_pts[i2].sub(flat_pts[i0])).abs();
        if area >= min_tri_area {
            tris.push([i0, i1, i2]);
        }
    }

    let mut layers: Vec<ShapeLayer> = Vec::with_capacity(tris.len());
    let mut merged = vec![false; tris.len()];

    // Merge pairs of adjacent triangles that form a parallelogram/rectangle into
    // 1 `Square` (+ `skew` within [-1, 1]).
    if enabled.square && tris.len() >= 2 {
        let mut edge_map: HashMap<(usize, usize), Vec<(usize, usize)>> =
            HashMap::with_capacity(tris.len() * 3);
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            for &(u, v, opp) in &[(a, b, c), (b, c, a), (c, a, b)] {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_map.entry(key).or_default().push((ti, opp));
            }
        }
        let para_tol_sq = (0.35 * px) * (0.35 * px);
        // Iterate triangles in deterministic order.
        for ti in 0..tris.len() {
            if merged[ti] {
                continue;
            }
            let [a, b, c] = tris[ti];
            for &(u, v, opp1) in &[(a, b, c), (b, c, a), (c, a, b)] {
                let key = if u < v { (u, v) } else { (v, u) };
                let Some(adj) = edge_map.get(&key) else {
                    continue;
                };
                if adj.len() != 2 {
                    continue;
                }
                let (tj, opp2) = if adj[0].0 == ti { adj[1] } else { adj[0] };
                if tj <= ti || merged[tj] {
                    continue;
                }
                let pu = flat_pts[u];
                let pv = flat_pts[v];
                let pr = flat_pts[opp1];
                let ps = flat_pts[opp2];
                // Opposite sides of shared diagonal (pu, pv) and midpoint match:
                // pr + ps == pu + pv <=> parallelogram (pr, pu, ps, pv).
                let s1 = pv.sub(pu).cross(pr.sub(pu));
                let s2 = pv.sub(pu).cross(ps.sub(pu));
                if s1 * s2 >= 0.0 {
                    continue;
                }
                let diff = pr.add(ps).sub(pu.add(pv));
                if diff.len_sq() <= para_tol_sq {
                    if let Some(sq) = affine_parallelogram_square(pr, pu, pv, color) {
                        merged[ti] = true;
                        merged[tj] = true;
                        layers.push(sq);
                        break;
                    }
                }
            }
        }
    }

    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        if merged[ti] {
            continue;
        }
        layers.extend(emit_triangle(
            flat_pts[i0],
            flat_pts[i1],
            flat_pts[i2],
            color,
            enabled,
        ));
    }
    layers
}

// ---------------------------------------------------------------------------
// 8. Region Decomposition & Top-Level Vectorizer Pipeline
// ---------------------------------------------------------------------------

fn decompose_region(
    target: &TargetCanvas,
    regions: &[Region],
    region_idx: usize,
    comp_id: &[u32],
    enabled: ShapeSelection,
    eps_px: f32,
    scratch: &mut Vec<u8>,
) -> Vec<ShapeLayer> {
    let region = &regions[region_idx];
    let bw = region.bx1 - region.bx0;
    let bh = region.by1 - region.by0;
    let px = target.px_size;

    let contours = extract_contours(
        &region.filled_mask,
        bw,
        bh,
        region.bx0,
        region.by0,
        px,
    );
    if contours.outer_subpx.len() < 3 {
        return Vec::new();
    }

    let min_iou = if region.filled_area < 250 { 0.93 } else { 0.965 };
    let perim_est = contours.outer_subpx.len() as u32;
    let max_soft_spill = (perim_est / 16).max(3);

    // Regions with transparent holes cannot be represented by a single solid
    // convex primitive; go straight to hole-aware polygon decomposition.
    if !region.has_transparent_holes {
        // 1) Circle / Ellipse (1 layer).
        if enabled.circle {
            if let Some(circle) = try_fit_circle_or_ellipse(
                target,
                region,
                comp_id,
                &contours.outer_subpx,
                min_iou,
                max_soft_spill,
                scratch,
            ) {
                return vec![circle];
            }
        }

        let hull = convex_hull(&contours.outer_crack);
        let hull_area = signed_area(&hull).abs();
        let obb = minimum_area_obb(&hull);

        // 2) Rotated or axis-aligned Rectangle / OBB (1 layer).
        let mut obb_iou = 0.0f32;
        if enabled.square {
            let (sq_opt, iou) = try_fit_obb_square(
                target,
                region,
                comp_id,
                obb,
                min_iou,
                max_soft_spill,
                scratch,
            );
            obb_iou = iou;
            if let Some(sq) = sq_opt {
                return vec![sq];
            }
        }

        // 3) Arbitrary Triangle (1–2 layers via RightTriangle + skew).
        if let Some(tri_layers) = try_fit_triangle(
            target,
            region,
            comp_id,
            &contours.outer_subpx,
            enabled,
            min_iou,
            max_soft_spill,
            scratch,
        ) {
            return tri_layers;
        }

        // 4a) Rounded Rectangle / Capsule (3–6 layers).
        if enabled.square && enabled.circle {
            if let Some(o) = obb {
                if let Some(rr) = try_fit_rounded_rect(
                    target,
                    region,
                    comp_id,
                    o,
                    obb_iou,
                    hull_area,
                    min_iou,
                    max_soft_spill,
                    scratch,
                ) {
                    return rr;
                }
            }
        }

        // 4b) Maximal Inscribed Rectangles (<= 5 layers: H, E, L, T, F, bars).
        if enabled.square {
            if let Some(rects) = try_fit_maximal_rectangles(
                target,
                region,
                comp_id,
                obb,
                min_iou,
                max_soft_spill,
                scratch,
            ) {
                return rects;
            }
        }

        // 4c) Open-ring / Rounded-C / U cutout over opaque parent.
        if let Some(pid) = region.parent {
            if let Some(cutout) = try_fit_parent_cutout(
                target,
                region,
                &regions[pid],
                comp_id,
                &contours.outer_subpx,
                &hull,
                obb,
                enabled,
                min_iou,
                max_soft_spill,
                scratch,
            ) {
                return cutout;
            }
        }
    }

    // 5) General polygon fallback (earcutr + parallelogram merge -> RightTriangle/Square + skew).
    triangulate_polygon_fallback(&contours, region.color, enabled, eps_px * px, px)
}

fn preset_base_eps_px(preset: QualityPreset) -> f32 {
    match preset {
        QualityPreset::Draft => 1.35,
        QualityPreset::Balanced => 1.0,
        QualityPreset::High => 0.80,
        QualityPreset::Ultra => 0.65,
    }
}

/// Runs one full vectorization pass at a given `(min_island_area, eps_px)`.
fn vectorize_pass(
    target: &TargetCanvas,
    enabled: ShapeSelection,
    min_island_area: usize,
    eps_px: f32,
    cancel: &AtomicBool,
) -> Vec<ShapeLayer> {
    let seg = segment_target(target, min_island_area);
    if seg.centroids.is_empty() {
        return Vec::new();
    }
    let (regions, comp_id) = extract_region_tree(target, &seg.labels);
    if regions.is_empty() {
        return Vec::new();
    }

    let mut roots: Vec<usize> = regions
        .iter()
        .filter(|r| r.parent.is_none())
        .map(|r| r.id)
        .collect();
    roots.sort_by(|&a, &b| {
        regions[b]
            .filled_area
            .cmp(&regions[a].filled_area)
            .then_with(|| regions[a].by0.cmp(&regions[b].by0))
            .then_with(|| regions[a].bx0.cmp(&regions[b].bx0))
            .then_with(|| a.cmp(&b))
    });

    let mut layers: Vec<ShapeLayer> = Vec::with_capacity(regions.len() * 2);
    let mut skip_root_bg = vec![false; regions.len()];

    // In Solid background mode, emit a single clean full-canvas background square
    // when one or more root regions match the solid background color, avoiding
    // fragmented edge background polygons.
    if let BackgroundMode::Solid(bg) = target.background {
        if enabled.square {
            let bg_lab = srgb_to_oklab(bg[0] as f32, bg[1] as f32, bg[2] as f32);
            let mut any_bg_root = false;
            for &rid in &roots {
                let c = regions[rid].color;
                let lab = srgb_to_oklab(c[0] as f32, c[1] as f32, c[2] as f32);
                if oklab_dist_sq(lab, bg_lab) < 0.025 * 0.025 {
                    skip_root_bg[rid] = true;
                    any_bg_root = true;
                }
            }
            if any_bg_root {
                layers.push(ShapeLayer {
                    kind: ShapeKind::Square,
                    x: 0.0,
                    y: 0.0,
                    scale_x: 2.0,
                    scale_y: 2.0,
                    rotation: 0.0,
                    skew: 0.0,
                    color: bg,
                });
            }
        }
    }

    // Pre-order DFS traversal (Painter's algorithm: parents strictly before children).
    let mut dfs_stack: Vec<usize> = Vec::with_capacity(regions.len());
    for &rid in roots.iter().rev() {
        dfs_stack.push(rid);
    }

    let mut scratch: Vec<u8> = Vec::new();
    while let Some(rid) = dfs_stack.pop() {
        if cancel.load(AtomicOrdering::Relaxed) {
            break;
        }
        if !skip_root_bg[rid] {
            let region_layers = decompose_region(
                target,
                &regions,
                rid,
                &comp_id,
                enabled,
                eps_px,
                &mut scratch,
            );
            layers.extend(region_layers);
        }
        // Push children in reverse order so the largest child is popped first.
        for &cid in regions[rid].children.iter().rev() {
            dfs_stack.push(cid);
        }
    }

    layers
}

/// Vectorizes `target` into a minimal, deterministic stack of native Forza layers.
pub fn vectorize_target(
    target: &TargetCanvas,
    config: &GenerationConfig,
    cancel: &AtomicBool,
) -> Vec<ShapeLayer> {
    if target.opaque_count == 0 || cancel.load(AtomicOrdering::Relaxed) {
        return Vec::new();
    }
    let mut enabled = config.enabled;
    if !enabled.any() {
        enabled = ShapeSelection::all();
    }

    let max_layers = config.effective_shape_count();
    let base_eps = preset_base_eps_px(config.preset);
    let base_min_island = ((target.opaque_count as usize) / 2500).clamp(4, 18);

    // Progressive budget relaxation if the initial vectorization exceeds `max_layers`.
    let schedules = [
        (1.0f32, 1usize),
        (1.6, 2),
        (2.6, 4),
        (4.0, 8),
    ];
    let mut best_layers: Vec<ShapeLayer> = Vec::new();
    for &(eps_mult, area_mult) in &schedules {
        if cancel.load(AtomicOrdering::Relaxed) {
            break;
        }
        let candidate = vectorize_pass(
            target,
            enabled,
            base_min_island * area_mult,
            base_eps * eps_mult,
            cancel,
        );
        if candidate.len() <= max_layers {
            return candidate;
        }
        if best_layers.is_empty() || candidate.len() < best_layers.len() {
            best_layers = candidate;
        }
    }

    if best_layers.len() > max_layers {
        best_layers.truncate(max_layers);
    }
    best_layers
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::{generate, GenerationMode, DEFAULT_EDGE_EMPHASIS};
    use crate::raster::render_layers;
    use crate::shapes::{contains_world, local_to_world, HALF_NATIVE};
    use image::{Rgba, RgbaImage};

    /// Tests that arbitrary acute, right, and obtuse triangles map identically
    /// onto `RightTriangle` (#104) with `|skew| <= 1.0` and rasterize to the
    /// exact same pixel mask.
    #[test]
    fn affine_triangle_round_trip() {
        let cases = [
            // Right triangle
            (Pt::new(-40.0, -30.0), Pt::new(50.0, -30.0), Pt::new(-40.0, 60.0)),
            // Acute rotated triangle
            (Pt::new(-55.0, -20.0), Pt::new(48.0, -35.0), Pt::new(12.0, 62.0)),
            // Scalene triangle (clockwise input to verify orientation fix)
            (Pt::new(-60.0, 50.0), Pt::new(55.0, 10.0), Pt::new(-10.0, -65.0)),
            // Very obtuse triangle (> 150 deg) -> splits into 2 right triangles with skew = 0
            (Pt::new(-80.0, -10.0), Pt::new(80.0, -10.0), Pt::new(5.0, 12.0)),
            // Another obtuse triangle rotated
            (Pt::new(-70.0, -50.0), Pt::new(75.0, 45.0), Pt::new(-5.0, 8.0)),
        ];

        let grid = 128u32;
        let px = 256.0 / grid as f32;

        for (ci, &(a, b, c)) in cases.iter().enumerate() {
            let layers = triangle_to_right_triangles(a, b, c, [255, 200, 10]);
            assert!(!layers.is_empty() && layers.len() <= 2, "case {ci}: len={}", layers.len());
            for l in &layers {
                assert_eq!(l.kind, ShapeKind::RightTriangle);
                assert!(
                    l.skew.abs() <= 1.0 + 1e-6,
                    "case {ci}: |skew| > 1.0: {}",
                    l.skew
                );
                assert!(l.scale_x > 0.0 && l.scale_y > 0.0);
            }

            if layers.len() == 1 {
                // Single triangle: verify exact vertex round-trip via local_to_world.
                let l = &layers[0];
                let mapped = [
                    local_to_world(l, -HALF_NATIVE, -HALF_NATIVE),
                    local_to_world(l, HALF_NATIVE, -HALF_NATIVE),
                    local_to_world(l, -HALF_NATIVE, HALF_NATIVE),
                ];
                for v in [a, b, c] {
                    let min_d = mapped
                        .iter()
                        .map(|&(mx, my)| ((mx - v.x).powi(2) + (my - v.y).powi(2)).sqrt())
                        .fold(f32::INFINITY, f32::min);
                    assert!(
                        min_d < 1e-3,
                        "case {ci}: vertex {:?} not matched in {:?} (min_d={min_d})",
                        v,
                        mapped
                    );
                }
            }

            // Rasterized pixel coverage matches exact point-in-triangle test
            // (allowing floating-point boundary ties within 1e-3 world units of an edge).
            let point_in_tri = |p: Pt| -> bool {
                let d1 = b.sub(a).cross(p.sub(a));
                let d2 = c.sub(b).cross(p.sub(b));
                let d3 = a.sub(c).cross(p.sub(c));
                (d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0) || (d1 <= 0.0 && d2 <= 0.0 && d3 <= 0.0)
            };
            let min_edge_dist = |p: Pt| -> f32 {
                point_segment_dist_sq(p, a, b)
                    .min(point_segment_dist_sq(p, b, c))
                    .min(point_segment_dist_sq(p, c, a))
                    .sqrt()
            };
            let mut total_in = 0usize;
            let mut mismatches = 0usize;
            for py in 0..grid {
                let wy = HALF_CANVAS - (py as f32 + 0.5) * px;
                for px_i in 0..grid {
                    let wx = -HALF_CANVAS + (px_i as f32 + 0.5) * px;
                    let p = Pt::new(wx, wy);
                    let expected = point_in_tri(p);
                    let got = layers.iter().any(|l| contains_world(l, wx, wy));
                    if expected {
                        total_in += 1;
                    }
                    if expected != got && min_edge_dist(p) > 1e-2 {
                        mismatches += 1;
                    }
                }
            }
            assert!(
                total_in > 20 && mismatches == 0,
                "case {ci}: raster mismatch {mismatches} out of {total_in} inside pixels"
            );
        }
    }

    /// Synthetic "CH" circular badge logo on transparent background:
    /// yellow outer ring, black inner disc, yellow rounded "C" and blocky "H",
    /// plus a soft semi-transparent outer halo.
    fn make_ch_logo(size: u32) -> RgbaImage {
        let mut img = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, 0]));
        let s = size as f32;
        let yellow = [248u8, 206, 22];
        let black = [14u8, 14, 16];

        for y in 0..size {
            for x in 0..size {
                let fx = (x as f32 + 0.5) / s - 0.5;
                let fy = (y as f32 + 0.5) / s - 0.5;
                let r = (fx * fx + fy * fy).sqrt();

                let r_outer = 0.40;
                let r_inner = 0.34;

                if r > r_outer + 0.035 {
                    continue;
                }
                if r > r_outer {
                    // Soft semi-transparent outer shadow/halo (alpha < 100).
                    let t = 1.0 - (r - r_outer) / 0.035;
                    let a = (t * t * 90.0).round() as u8;
                    img.put_pixel(x, y, Rgba([20, 20, 20, a]));
                    continue;
                }

                // Anti-aliased outer edge of the yellow badge.
                let edge_a = ((r_outer - r) / (1.5 / s)).clamp(0.0, 1.0);
                let alpha = (edge_a * 255.0).round() as u8;

                // Blend across the ring/disc boundary.
                let ring_t = ((r - r_inner) / (1.5 / s)).clamp(0.0, 1.0);
                let mut col = [
                    (black[0] as f32 * (1.0 - ring_t) + yellow[0] as f32 * ring_t),
                    (black[1] as f32 * (1.0 - ring_t) + yellow[1] as f32 * ring_t),
                    (black[2] as f32 * (1.0 - ring_t) + yellow[2] as f32 * ring_t),
                ];

                // Letter "C" on the left half: circular arc centered at (-0.125, 0.0).
                let cx_c = fx + 0.125;
                let cy_c = fy;
                let rc = (cx_c * cx_c + cy_c * cy_c).sqrt();
                let in_c_ring = rc <= 0.135 && rc >= 0.082;
                let in_c_gap = cx_c > 0.035 && cy_c.abs() < 0.052;
                if in_c_ring && !in_c_gap {
                    col = [yellow[0] as f32, yellow[1] as f32, yellow[2] as f32];
                }

                // Letter "H" on the right half: two vertical stems + crossbar.
                let in_h_left = (0.045..=0.095).contains(&fx) && (-0.13..=0.13).contains(&fy);
                let in_h_right = (0.185..=0.235).contains(&fx) && (-0.13..=0.13).contains(&fy);
                let in_h_bar = (0.095..=0.185).contains(&fx) && (-0.025..=0.025).contains(&fy);
                if in_h_left || in_h_right || in_h_bar {
                    col = [yellow[0] as f32, yellow[1] as f32, yellow[2] as f32];
                }

                img.put_pixel(
                    x,
                    y,
                    Rgba([
                        col[0].round() as u8,
                        col[1].round() as u8,
                        col[2].round() as u8,
                        alpha,
                    ]),
                );
            }
        }
        img
    }

    #[test]
    fn ch_like_logo_uses_few_layers_with_clean_edges() {
        let img = make_ch_logo(384);
        let config = GenerationConfig {
            mode: GenerationMode::Vectorize,
            shape_count: 500,
            preset: QualityPreset::Balanced,
            enabled: ShapeSelection::all(),
            background: BackgroundMode::Transparent,
            edge_emphasis: DEFAULT_EDGE_EMPHASIS,
            smooth_bias: true,
            compact: true,
            auto_stop: true,
            structured: true,
        };
        let cancel = AtomicBool::new(false);
        let out = generate(&img, &config, &cancel, &mut |_| {});

        assert!(
            !out.layers.is_empty() && out.layers.len() <= 30,
            "expected <= 30 layers for CH logo, got {} (rmse {:.2})",
            out.layers.len(),
            out.rmse
        );
        assert!(
            out.rmse < 8.0,
            "expected RMSE < 8.0 for CH logo, got {:.2} ({} layers)",
            out.rmse,
            out.layers.len()
        );

        // Verify zero leakage outside the outer circular silhouette (no corner/edge slivers).
        let preview = render_layers(&out.layers, 384, BackgroundMode::Transparent);
        let s = 384.0f32;
        let mut outside_leaks = 0usize;
        for y in 0..384u32 {
            for x in 0..384u32 {
                let fx = (x as f32 + 0.5) / s - 0.5;
                let fy = (y as f32 + 0.5) / s - 0.5;
                let r = (fx * fx + fy * fy).sqrt();
                if r > 0.415 && preview.get_pixel(x, y)[3] > 0 {
                    outside_leaks += 1;
                }
            }
        }
        assert_eq!(
            outside_leaks, 0,
            "found {outside_leaks} leaked pixels outside circular logo boundary"
        );
    }

    #[test]
    fn vectorize_is_deterministic() {
        let img = make_ch_logo(256);
        let config = GenerationConfig {
            mode: GenerationMode::Vectorize,
            shape_count: 300,
            preset: QualityPreset::Draft,
            enabled: ShapeSelection::all(),
            background: BackgroundMode::Transparent,
            edge_emphasis: DEFAULT_EDGE_EMPHASIS,
            smooth_bias: true,
            compact: true,
            auto_stop: true,
            structured: true,
        };
        let cancel = AtomicBool::new(false);
        let a = generate(&img, &config, &cancel, &mut |_| {});
        let b = generate(&img, &config, &cancel, &mut |_| {});
        assert_eq!(a.layers, b.layers);
        assert_eq!(a.rmse.to_bits(), b.rmse.to_bits());
    }

    #[test]
    fn hybrid_mode_is_deterministic_and_refines_residual() {
        // Logo with a gradient inside the disc so Hybrid refines beyond Vectorize.
        let mut img = make_ch_logo(256);
        for y in 0..256u32 {
            for x in 0..256u32 {
                let px = img.get_pixel(x, y).0;
                if px[3] == 255 && px[0] < 30 && px[1] < 30 {
                    let g = ((x as f32 / 256.0) * 80.0) as u8;
                    let b = ((y as f32 / 256.0) * 90.0) as u8;
                    img.put_pixel(x, y, Rgba([15, g, b, 255]));
                }
            }
        }
        let mut cfg = GenerationConfig::new(BackgroundMode::Transparent);
        cfg.preset = QualityPreset::Draft;
        cfg.shape_count = 60;
        cfg.compact = false;
        cfg.auto_stop = false;

        cfg.mode = GenerationMode::Vectorize;
        let cancel = AtomicBool::new(false);
        let vec_out = generate(&img, &cfg, &cancel, &mut |_| {});

        cfg.mode = GenerationMode::Hybrid;
        let hyb_a = generate(&img, &cfg, &cancel, &mut |_| {});
        let hyb_b = generate(&img, &cfg, &cancel, &mut |_| {});

        assert_eq!(hyb_a.layers, hyb_b.layers);
        assert_eq!(hyb_a.rmse.to_bits(), hyb_b.rmse.to_bits());
        assert!(
            hyb_a.rmse <= vec_out.rmse,
            "hybrid rmse {:.2} should be <= vectorize rmse {:.2}",
            hyb_a.rmse,
            vec_out.rmse
        );
    }

    #[test]
    fn transparent_donut_hole_is_preserved() {
        // Yellow ring with a truly transparent center hole (no black disc).
        let mut img = RgbaImage::from_pixel(192, 192, Rgba([0, 0, 0, 0]));
        for y in 0..192u32 {
            for x in 0..192u32 {
                let dx = (x as f32 + 0.5) / 192.0 - 0.5;
                let dy = (y as f32 + 0.5) / 192.0 - 0.5;
                let r = (dx * dx + dy * dy).sqrt();
                if (0.20..=0.38).contains(&r) {
                    img.put_pixel(x, y, Rgba([245, 200, 30, 255]));
                }
            }
        }
        let mut cfg = GenerationConfig::new(BackgroundMode::Transparent);
        cfg.mode = GenerationMode::Vectorize;
        cfg.preset = QualityPreset::Draft;
        cfg.shape_count = 150;
        let cancel = AtomicBool::new(false);
        let out = generate(&img, &cfg, &cancel, &mut |_| {});
        assert!(!out.layers.is_empty());
        assert!(out.rmse < 18.0, "donut rmse too high: {:.2}", out.rmse);

        let preview = render_layers(&out.layers, 192, BackgroundMode::Transparent);
        // Center of transparent hole must stay transparent!
        assert_eq!(
            preview.get_pixel(96, 96)[3],
            0,
            "transparent donut hole was filled!"
        );
        // Outer corner must stay transparent!
        assert_eq!(preview.get_pixel(4, 4)[3], 0);
        // Ring body must be opaque!
        assert!(preview.get_pixel(96, 40)[3] > 200);
    }

    #[test]
    fn rounded_rect_ch_logo_uses_few_layers_with_clean_edges() {
        let size = 384u32;
        let s = size as f32;
        let mut img = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, 0]));
        let yellow = [248u8, 206, 22];
        let black = [14u8, 14, 16];

        let sd_rounded_box = |px: f32, py: f32, bx: f32, by: f32, r: f32| -> f32 {
            let qx = px.abs() - (bx - r);
            let qy = py.abs() - (by - r);
            (qx.max(0.0).hypot(qy.max(0.0))) + qx.max(qy).min(0.0) - r
        };

        for y in 0..size {
            let fy = (y as f32 + 0.5) / s - 0.5;
            for x in 0..size {
                let fx = (x as f32 + 0.5) / s - 0.5;
                let r = fx.hypot(fy);
                let r_outer = 0.40;
                let r_inner = 0.34;
                if r > r_outer + 0.035 {
                    continue;
                }
                if r > r_outer {
                    let t = 1.0 - (r - r_outer) / 0.035;
                    let a = (t * t * 90.0).round() as u8;
                    img.put_pixel(x, y, Rgba([20, 20, 20, a]));
                    continue;
                }
                let edge_a = ((r_outer - r) / (1.5 / s)).clamp(0.0, 1.0);
                let alpha = (edge_a * 255.0).round() as u8;
                let ring_t = ((r - r_inner) / (1.5 / s)).clamp(0.0, 1.0);
                let mut col = [
                    black[0] as f32 * (1.0 - ring_t) + yellow[0] as f32 * ring_t,
                    black[1] as f32 * (1.0 - ring_t) + yellow[1] as f32 * ring_t,
                    black[2] as f32 * (1.0 - ring_t) + yellow[2] as f32 * ring_t,
                ];

                let cx = fx + 0.125;
                let cy = fy;
                let d_out = sd_rounded_box(cx, cy, 0.115, 0.135, 0.055);
                let d_in = sd_rounded_box(cx, cy, 0.065, 0.082, 0.025);
                let in_gap = cx > 0.01 && cy.abs() < 0.052;
                if d_out <= 0.0 && d_in > 0.0 && !in_gap {
                    col = [yellow[0] as f32, yellow[1] as f32, yellow[2] as f32];
                }

                let in_h_left = (0.045..=0.095).contains(&fx) && (-0.135..=0.135).contains(&fy);
                let in_h_right = (0.185..=0.235).contains(&fx) && (-0.135..=0.135).contains(&fy);
                let in_h_bar = (0.095..=0.185).contains(&fx) && (-0.025..=0.025).contains(&fy);
                if in_h_left || in_h_right || in_h_bar {
                    col = [yellow[0] as f32, yellow[1] as f32, yellow[2] as f32];
                }

                img.put_pixel(
                    x,
                    y,
                    Rgba([
                        col[0].round() as u8,
                        col[1].round() as u8,
                        col[2].round() as u8,
                        alpha,
                    ]),
                );
            }
        }

        let mut cfg = GenerationConfig::new(BackgroundMode::Transparent);
        cfg.mode = GenerationMode::Vectorize;
        cfg.preset = QualityPreset::Balanced;
        cfg.shape_count = 300;
        let cancel = AtomicBool::new(false);
        let out = generate(&img, &cfg, &cancel, &mut |_| {});

        assert!(
            !out.layers.is_empty() && out.layers.len() <= 22,
            "expected <= 22 layers for rounded-rect CH logo, got {} (rmse {:.2})",
            out.layers.len(),
            out.rmse
        );
        assert!(
            out.rmse < 8.0,
            "expected RMSE < 8.0 for rounded-rect CH logo, got {:.2} ({} layers)",
            out.rmse,
            out.layers.len()
        );

        let preview = render_layers(&out.layers, size, BackgroundMode::Transparent);
        let mut outside_leaks = 0usize;
        for y in 0..size {
            for x in 0..size {
                let fx = (x as f32 + 0.5) / s - 0.5;
                let fy = (y as f32 + 0.5) / s - 0.5;
                if fx.hypot(fy) > 0.415 && preview.get_pixel(x, y)[3] > 0 {
                    outside_leaks += 1;
                }
            }
        }
        assert_eq!(outside_leaks, 0, "leaked {outside_leaks} pixels outside circular logo");
    }
}
