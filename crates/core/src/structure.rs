//! Structure-aware candidate proposals (Phase 1: "smart" candidates).
//!
//! The greedy geometrizer alone builds a flat letter "H" out of many random
//! ellipses/quadrilaterals because an exact axis-aligned rectangle only shows
//! up by luck. This module looks at the target image and proposes native
//! shapes that fit its structure directly:
//!
//! * palette quantization (4-bit RGB bins -> up to 8 dominant colours);
//! * connected components of each palette colour;
//! * **solid rectangles** via exact largest-rectangle extraction (histogram
//!   method) inside each component -> bars, blocks, letter stems, frames;
//! * **ellipses** fitted to component / hole bounding boxes -> round letters;
//! * **triangles** fitted to the bounding box of slanted components ->
//!   diagonals, A/N/V shapes;
//! * holes inside components (e.g. the hole of an "O") also produce ellipse /
//!   rectangle candidates, which lets the optimizer cover a ring with two
//!   shapes (outer ellipse + background-coloured hole).
//!
//! Candidates carry no colour: the scorer still computes the optimal weighted
//! mean colour and gain for the current canvas, so structured proposals compete
//! fairly with the other proposals on the CPU scorer.

use std::collections::HashSet;

use crate::generator::Candidate;
use crate::model::{ShapeKind, HALF_CANVAS, NATIVE_SIZE};
use crate::target::TargetCanvas;

const PALETTE_SIZE: usize = 8;
/// Max components per palette colour (largest first).
const MAX_COMPONENTS_PER_COLOR: usize = 48;
/// Max total candidates kept in the pool (largest bounding area first).
const MAX_POOL: usize = 1400;
/// Canonical triangle dimensions (see shapes.rs): width 128.011, height 110.8608.
const TRI_W: f32 = 128.011;
const TRI_H: f32 = 110.8608;

struct Entry {
    cand: Candidate,
    area_px: f32,
}

/// Encodes pixel `(x, y)` of a working-grid rectangle `[x0, x1) x [y0, y1)` as
/// an axis-aligned Square candidate in world coordinates.
#[inline]
fn rect_candidate(x0: usize, y0: usize, x1: usize, y1: usize, px: f32) -> Candidate {
    let left = -HALF_CANVAS + x0 as f32 * px;
    let right = -HALF_CANVAS + x1 as f32 * px;
    let top = HALF_CANVAS - y0 as f32 * px;
    let bottom = HALF_CANVAS - y1 as f32 * px;
    Candidate {
        kind: ShapeKind::Square,
        x: (left + right) * 0.5,
        y: (top + bottom) * 0.5,
        scale_x: (right - left) / NATIVE_SIZE,
        scale_y: (top - bottom) / NATIVE_SIZE,
        rotation: 0.0,
    }
}

#[inline]
fn bbox_center_world(bx0: usize, by0: usize, bx1: usize, by1: usize, px: f32) -> (f32, f32, f32, f32) {
    let left = -HALF_CANVAS + bx0 as f32 * px;
    let right = -HALF_CANVAS + bx1 as f32 * px;
    let top = HALF_CANVAS - by0 as f32 * px;
    let bottom = HALF_CANVAS - by1 as f32 * px;
    ((left + right) * 0.5, (top + bottom) * 0.5, right - left, top - bottom)
}

#[inline]
fn ellipse_for_bbox(bx0: usize, by0: usize, bx1: usize, by1: usize, px: f32) -> Candidate {
    let (cx, cy, w, h) = bbox_center_world(bx0, by0, bx1, by1, px);
    Candidate {
        kind: ShapeKind::Circle,
        x: cx,
        y: cy,
        scale_x: w / NATIVE_SIZE,
        scale_y: h / NATIVE_SIZE,
        rotation: 0.0,
    }
}

#[inline]
fn right_triangles_for_bbox(bx0: usize, by0: usize, bx1: usize, by1: usize, px: f32) -> [Candidate; 4] {
    let (cx, cy, w, h) = bbox_center_world(bx0, by0, bx1, by1, px);
    let mut out = [Candidate {
        kind: ShapeKind::RightTriangle,
        x: cx,
        y: cy,
        scale_x: w / NATIVE_SIZE,
        scale_y: h / NATIVE_SIZE,
        rotation: 0.0,
    }; 4];
    for (i, c) in out.iter_mut().enumerate() {
        c.rotation = 90.0 * i as f32;
    }
    out
}

#[inline]
fn iso_triangles_for_bbox(bx0: usize, by0: usize, bx1: usize, by1: usize, px: f32) -> [Candidate; 2] {
    let (cx, cy, w, h) = bbox_center_world(bx0, by0, bx1, by1, px);
    [
        Candidate {
            kind: ShapeKind::Triangle,
            x: cx,
            y: cy,
            scale_x: w / TRI_W,
            scale_y: h / TRI_H,
            rotation: 0.0,
        },
        Candidate {
            kind: ShapeKind::Triangle,
            x: cx,
            y: cy,
            scale_x: w / TRI_W,
            scale_y: h / TRI_H,
            rotation: 180.0,
        },
    ]
}

/// Largest all-nonzero rectangle in `mask` (`bw x bh`, row-major). Returns
/// `(x0, y0, x1, y1)` (exclusive upper bounds) or `None` if the mask is empty.
fn largest_rectangle(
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
            let row_slice = &mask[row * bw..row * bw + bw];
            for x in 0..bw {
                if row_slice[x] != 0 {
                    heights[x] += 1;
                } else {
                    heights[x] = 0;
                }
            }
        } else {
            // Sentinel row: flush remaining heights without advancing `bottom`.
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
                    // rectangle rows: [bottom - sh, bottom), cols: [sx, x)
                    best = (sx, bottom - sh, x, bottom);
                }
                start = sx;
            }
            if cur > 0 {
                if stack.last().map(|&(_, sh)| sh < cur).unwrap_or(true) {
                    stack.push((start, cur));
                }
            }
        }
    }
    if best_area == 0 {
        None
    } else {
        Some(best)
    }
}

struct Component {
    area: usize,
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    /// Local coordinates (x - bx0, y - by0) of all component pixels.
    local: Vec<(u16, u16)>,
}

/// Builds the structured candidate pool for a target image, sorted by bounding
/// area (largest first).
pub fn build_structured_candidates(target: &TargetCanvas) -> Vec<Candidate> {
    let w = target.width as usize;
    let h = target.height as usize;
    let n = w * h;
    let px = target.px_size;
    let opaque_count = target.opaque_count as usize;
    if opaque_count == 0 || w < 8 || h < 8 {
        return Vec::new();
    }

    let is_solid = !target.background.is_transparent();
    let target_rgb = target.target_rgb.as_slice();
    let opaque = target.opaque.as_slice();

    // ---- 1) Palette (top dominant 4-bit RGB bins via flat 4096-entry table) ----
    // key = (r>>4)<<8 | (g>>4)<<4 | (b>>4)
    let mut bins = vec![(0u64, [0.0f64; 3]); 4096];
    if is_solid {
        for &c in target_rgb.iter().take(n) {
            let r4 = (c[0].clamp(0.0, 255.0) as usize) >> 4;
            let g4 = (c[1].clamp(0.0, 255.0) as usize) >> 4;
            let b4 = (c[2].clamp(0.0, 255.0) as usize) >> 4;
            let e = &mut bins[(r4 << 8) | (g4 << 4) | b4];
            e.0 += 1;
            e.1[0] += c[0] as f64;
            e.1[1] += c[1] as f64;
            e.1[2] += c[2] as f64;
        }
    } else {
        for i in 0..n {
            if !opaque[i] {
                continue;
            }
            let c = target_rgb[i];
            let r4 = (c[0].clamp(0.0, 255.0) as usize) >> 4;
            let g4 = (c[1].clamp(0.0, 255.0) as usize) >> 4;
            let b4 = (c[2].clamp(0.0, 255.0) as usize) >> 4;
            let e = &mut bins[(r4 << 8) | (g4 << 4) | b4];
            e.0 += 1;
            e.1[0] += c[0] as f64;
            e.1[1] += c[1] as f64;
            e.1[2] += c[2] as f64;
        }
    }
    // Deterministic order: count descending, then bin key ascending.
    let mut bin_vec: Vec<(u32, u64, [f64; 3])> = Vec::with_capacity(256);
    for (k, &(cnt, sum)) in bins.iter().enumerate() {
        if cnt > 0 {
            bin_vec.push((k as u32, cnt, sum));
        }
    }
    bin_vec.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    let min_palette_count = ((opaque_count / 600).max(8)) as u64;
    let mut palette = [[0.0f32; 3]; PALETTE_SIZE];
    let mut k_colors = 0usize;
    for &(_, cnt, sum) in bin_vec.iter().take(PALETTE_SIZE) {
        if cnt >= min_palette_count {
            palette[k_colors] = [
                (sum[0] / cnt as f64) as f32,
                (sum[1] / cnt as f64) as f32,
                (sum[2] / cnt as f64) as f32,
            ];
            k_colors += 1;
        }
    }
    if k_colors == 0 {
        return Vec::new();
    }

    // ---- 2) Assign opaque pixels to nearest palette colour ----
    const NO_COLOR: u8 = u8::MAX;
    let mut assign = vec![NO_COLOR; n];
    if is_solid {
        for i in 0..n {
            let c = target_rgb[i];
            let mut best = 0u8;
            let mut best_d = f32::INFINITY;
            for pi in 0..k_colors {
                let pc = palette[pi];
                let dr = c[0] - pc[0];
                let dg = c[1] - pc[1];
                let db = c[2] - pc[2];
                let d = dr * dr + dg * dg + db * db;
                if d < best_d {
                    best_d = d;
                    best = pi as u8;
                }
            }
            assign[i] = best;
        }
    } else {
        for i in 0..n {
            if !opaque[i] {
                continue;
            }
            let c = target_rgb[i];
            let mut best = 0u8;
            let mut best_d = f32::INFINITY;
            for pi in 0..k_colors {
                let pc = palette[pi];
                let dr = c[0] - pc[0];
                let dg = c[1] - pc[1];
                let db = c[2] - pc[2];
                let d = dr * dr + dg * dg + db * db;
                if d < best_d {
                    best_d = d;
                    best = pi as u8;
                }
            }
            assign[i] = best;
        }
    }

    let min_area = (n / 6000).max(12);
    let min_hole_area = (n / 12000).max(6);

    let mut entries: Vec<Entry> = Vec::with_capacity(256);
    let mut seen: HashSet<(u8, i64, i64, i64, i64, i32)> = HashSet::with_capacity(512);

    // Always offer the whole canvas as an axis-aligned rectangle.
    {
        let cand = Candidate {
            kind: ShapeKind::Square,
            x: 0.0,
            y: 0.0,
            scale_x: 2.0,
            scale_y: 2.0,
            rotation: 0.0,
        };
        seen.insert((0, 0, 0, 200, 200, 0));
        entries.push(Entry { cand, area_px: n as f32 });
    }

    let mut push_candidate = |cand: Candidate, area_px: f32| {
        let rot = ((cand.rotation % 360.0) + 360.0) % 360.0;
        let sig = (
            cand.kind.code() as u8,
            (cand.x * 2.0).round() as i64,
            (cand.y * 2.0).round() as i64,
            (cand.scale_x * 100.0).round() as i64,
            (cand.scale_y * 100.0).round() as i64,
            (rot * 2.0).round() as i32 % 720,
        );
        if seen.insert(sig) {
            entries.push(Entry { cand, area_px });
        }
    };

    // ---- 3) Single-pass connected components grouped by palette colour ----
    let mut visited = vec![0u8; n];
    let mut comps_by_color: Vec<Vec<Component>> = (0..k_colors).map(|_| Vec::new()).collect();
    let mut stack: Vec<(u16, u16)> = Vec::with_capacity(1024);
    let mut pixels: Vec<(u16, u16)> = Vec::with_capacity(1024);
    let wm1 = w - 1;
    let hm1 = h - 1;

    for sy in 0..h {
        let row = sy * w;
        for sx in 0..w {
            let start = row + sx;
            let color = assign[start];
            if visited[start] != 0 || color == NO_COLOR {
                continue;
            }
            visited[start] = 1;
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
                if x > 0 {
                    let q = p - 1;
                    if visited[q] == 0 && assign[q] == color {
                        visited[q] = 1;
                        stack.push((ux - 1, uy));
                    }
                }
                if x < wm1 {
                    let q = p + 1;
                    if visited[q] == 0 && assign[q] == color {
                        visited[q] = 1;
                        stack.push((ux + 1, uy));
                    }
                }
                if y > 0 {
                    let q = p - w;
                    if visited[q] == 0 && assign[q] == color {
                        visited[q] = 1;
                        stack.push((ux, uy - 1));
                    }
                }
                if y < hm1 {
                    let q = p + w;
                    if visited[q] == 0 && assign[q] == color {
                        visited[q] = 1;
                        stack.push((ux, uy + 1));
                    }
                }
            }
            if pixels.len() >= min_area {
                let bx0_u16 = bx0 as u16;
                let by0_u16 = by0 as u16;
                let local: Vec<(u16, u16)> = pixels
                    .iter()
                    .map(|&(px_u, py_u)| (px_u - bx0_u16, py_u - by0_u16))
                    .collect();
                comps_by_color[color as usize].push(Component {
                    area: pixels.len(),
                    bx0,
                    by0,
                    bx1,
                    by1,
                    local,
                });
            }
        }
    }

    // Reusable scratch buffers across all components (zero per-component heap churn).
    let mut mask: Vec<u8> = Vec::new();
    let mut work: Vec<u8> = Vec::new();
    let mut heights: Vec<usize> = Vec::new();
    let mut rect_stack: Vec<(usize, usize)> = Vec::new();
    let mut outside: Vec<u8> = Vec::new();
    let mut fstack: Vec<(u16, u16)> = Vec::new();
    let mut hole_seen: Vec<u8> = Vec::new();
    let mut hstack: Vec<(u16, u16)> = Vec::new();

    for (color_idx, comps) in comps_by_color.iter_mut().enumerate() {
        comps.sort_by(|a, b| b.area.cmp(&a.area));
        comps.truncate(MAX_COMPONENTS_PER_COLOR);

        for comp in comps.iter() {
            let bw = comp.bx1 - comp.bx0;
            let bh = comp.by1 - comp.by0;
            if bw == 0 || bh == 0 {
                continue;
            }
            let b_len = bw * bh;
            let bbox_area = b_len as f32;
            let fill = comp.area as f32 / bbox_area;
            mask.clear();
            mask.resize(b_len, 0);
            for &(lx, ly) in &comp.local {
                mask[ly as usize * bw + lx as usize] = 1;
            }

            // 3a) Solid component -> bounding-box rectangle.
            if fill >= 0.74 {
                let cand = rect_candidate(comp.bx0, comp.by0, comp.bx1, comp.by1, px);
                push_candidate(cand, comp.area as f32);
            }

            // 3b) Maximal solid rectangles inside the component (bars, stems...).
            work.clear();
            work.extend_from_slice(&mask);
            let max_rects = 6usize;
            let rect_min_area = ((comp.area as f32) * 0.035).max(min_area as f32 * 0.6);
            for _ in 0..max_rects {
                let Some((x0, y0, x1, y1)) =
                    largest_rectangle(&work, bw, bh, &mut heights, &mut rect_stack)
                else {
                    break;
                };
                let area = (x1 - x0) * (y1 - y0);
                if (area as f32) < rect_min_area {
                    break;
                }
                for yy in y0..y1 {
                    work[yy * bw + x0..yy * bw + x1].fill(0);
                }
                let cand = rect_candidate(comp.bx0 + x0, comp.by0 + y0, comp.bx0 + x1, comp.by0 + y1, px);
                push_candidate(cand, area as f32);
            }

            // 3c) Ellipse fitted to the component bounding box (round shapes).
            let aspect = bw as f32 / bh as f32;
            if comp.area as f32 >= min_area as f32 * 3.0
                && fill >= 0.32
                && (0.2..=5.0).contains(&aspect)
            {
                let cand = ellipse_for_bbox(comp.bx0, comp.by0, comp.bx1, comp.by1, px);
                push_candidate(cand, comp.area as f32 * 0.9);
            }

            // 3d) Triangles fitted to the bounding box (slanted / pointed shapes).
            if comp.area as f32 >= min_area as f32 * 3.0
                && bw >= 5
                && bh >= 5
                && (0.22..=0.82).contains(&fill)
            {
                let (_, _, ww, hh) = bbox_center_world(comp.bx0, comp.by0, comp.bx1, comp.by1, px);
                let tri_area = ww * hh * 0.5 / (px * px);
                if flip_bool(color_idx, comp.bx0, comp.by0) {
                    let tris = iso_triangles_for_bbox(comp.bx0, comp.by0, comp.bx1, comp.by1, px);
                    push_candidate(tris[0], tri_area);
                    push_candidate(tris[1], tri_area);
                }
                if fill >= 0.28 {
                    let rts = right_triangles_for_bbox(comp.bx0, comp.by0, comp.bx1, comp.by1, px);
                    for rt in rts {
                        push_candidate(rt, tri_area);
                    }
                }
            }

            // 3e) Holes inside the component -> inner ellipses / rectangles.
            if fill < 0.97 && bw >= 4 && bh >= 4 {
                outside.clear();
                outside.resize(b_len, 0);
                fstack.clear();
                let seed = |x: usize, y: usize, outside: &mut [u8], fstack: &mut Vec<(u16, u16)>| {
                    let idx = y * bw + x;
                    if mask[idx] == 0 && outside[idx] == 0 {
                        outside[idx] = 1;
                        fstack.push((x as u16, y as u16));
                    }
                };
                for x in 0..bw {
                    seed(x, 0, &mut outside, &mut fstack);
                    seed(x, bh - 1, &mut outside, &mut fstack);
                }
                for y in 0..bh {
                    seed(0, y, &mut outside, &mut fstack);
                    seed(bw - 1, y, &mut outside, &mut fstack);
                }
                while let Some((ux, uy)) = fstack.pop() {
                    let x = ux as usize;
                    let y = uy as usize;
                    if x > 0 {
                        seed(x - 1, y, &mut outside, &mut fstack);
                    }
                    if x + 1 < bw {
                        seed(x + 1, y, &mut outside, &mut fstack);
                    }
                    if y > 0 {
                        seed(x, y - 1, &mut outside, &mut fstack);
                    }
                    if y + 1 < bh {
                        seed(x, y + 1, &mut outside, &mut fstack);
                    }
                }

                // Remaining zero pixels not connected to the border are holes.
                hole_seen.clear();
                hole_seen.resize(b_len, 0);
                for sy in 0..bh {
                    let srow = sy * bw;
                    for sx in 0..bw {
                        let si = srow + sx;
                        if mask[si] != 0 || outside[si] != 0 || hole_seen[si] != 0 {
                            continue;
                        }
                        hole_seen[si] = 1;
                        hstack.clear();
                        hstack.push((sx as u16, sy as u16));
                        let (mut hx0, mut hy0, mut hx1, mut hy1) = (sx, sy, sx + 1, sy + 1);
                        let mut hcount = 0usize;
                        while let Some((ux, uy)) = hstack.pop() {
                            let x = ux as usize;
                            let y = uy as usize;
                            hcount += 1;
                            if x < hx0 {
                                hx0 = x;
                            }
                            if y < hy0 {
                                hy0 = y;
                            }
                            if x + 1 > hx1 {
                                hx1 = x + 1;
                            }
                            if y + 1 > hy1 {
                                hy1 = y + 1;
                            }
                            let try_push = |nx: usize, ny: usize, seen_b: &mut [u8], stk: &mut Vec<(u16, u16)>| {
                                let ni = ny * bw + nx;
                                if mask[ni] == 0 && outside[ni] == 0 && seen_b[ni] == 0 {
                                    seen_b[ni] = 1;
                                    stk.push((nx as u16, ny as u16));
                                }
                            };
                            if x > 0 {
                                try_push(x - 1, y, &mut hole_seen, &mut hstack);
                            }
                            if x + 1 < bw {
                                try_push(x + 1, y, &mut hole_seen, &mut hstack);
                            }
                            if y > 0 {
                                try_push(x, y - 1, &mut hole_seen, &mut hstack);
                            }
                            if y + 1 < bh {
                                try_push(x, y + 1, &mut hole_seen, &mut hstack);
                            }
                        }
                        if hcount < min_hole_area {
                            continue;
                        }
                        let gx0 = comp.bx0 + hx0;
                        let gy0 = comp.by0 + hy0;
                        let gx1 = comp.bx0 + hx1;
                        let gy1 = comp.by0 + hy1;
                        let hbw = (gx1 - gx0) as f32;
                        let hbh = (gy1 - gy0) as f32;
                        let hfill = hcount as f32 / (hbw * hbh);
                        let e = ellipse_for_bbox(gx0, gy0, gx1, gy1, px);
                        push_candidate(e, hcount as f32);
                        if hfill >= 0.78 {
                            let r = rect_candidate(gx0, gy0, gx1, gy1, px);
                            push_candidate(r, hcount as f32);
                        }
                    }
                }
            }
        }
    }

    // Largest bounding areas first (stable: preserve insertion order on ties).
    entries.sort_by(|a, b| b.area_px.partial_cmp(&a.area_px).unwrap_or(std::cmp::Ordering::Equal));
    entries.truncate(MAX_POOL);
    entries.into_iter().map(|e| e.cand).collect()
}

/// Deterministic cheap coin flip so we don't propose isosceles triangles for
/// every slanted component (keeps the pool diverse without an RNG dependency).
fn flip_bool(color_idx: usize, x: usize, y: usize) -> bool {
    ((color_idx.wrapping_mul(31) ^ x.wrapping_mul(17) ^ y.wrapping_mul(13)) & 3) != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BackgroundMode, ShapeLayer};
    use crate::shapes::contains_world;
    use image::{Rgba, RgbaImage};

    /// White blocky "H" (two stems + crossbar) on a dark opaque background.
    fn hoonigan_like_stem_image() -> RgbaImage {
        let mut img = RgbaImage::from_pixel(200, 120, Rgba([20, 22, 24, 255]));
        let white = Rgba([245, 245, 245, 255]);
        for y in 20..100 {
            for x in 20..44 {
                img.put_pixel(x, y, white);
            }
            for x in 76..100 {
                img.put_pixel(x, y, white);
            }
        }
        for y in 50..70 {
            for x in 44..76 {
                img.put_pixel(x, y, white);
            }
        }
        img
    }

    #[test]
    fn structured_pool_finds_letter_h_bars() {
        let img = hoonigan_like_stem_image();
        let target = TargetCanvas::from_source(&img, 400, BackgroundMode::Solid([20, 22, 24]), 2.5);
        let pool = build_structured_candidates(&target);
        assert!(!pool.is_empty());
        let to_px = |x0: f32, y0: f32, x1: f32, y1: f32| -> ShapeLayer {
            ShapeLayer::with_size(ShapeKind::Square, x0, y0, x1, y1, 0.0, [245; 3])
        };
        let px = target.px_size;
        let world_x = |px_x: f32| -128.0 + px_x * px;
        let world_y = |px_y: f32| 128.0 - px_y * px;
        let find = |x0: f32, y0: f32, x1: f32, y1: f32| -> bool {
            let cx = (world_x(x0) + world_x(x1)) * 0.5;
            let cy = (world_y(y0) + world_y(y1)) * 0.5;
            let w = (world_x(x1) - world_x(x0)).abs();
            let h = (world_y(y1) - world_y(y0)).abs();
            pool.iter().any(|c| {
                c.kind == ShapeKind::Square
                    && (c.x - cx).abs() < 1.0
                    && (c.y - cy).abs() < 1.0
                    && (c.scale_x * 128.0 - w).abs() < 2.5
                    && (c.scale_y * 128.0 - h).abs() < 2.5
                    && c.rotation.abs() < 0.01
            })
        };
        assert!(find(40.0, 120.0, 88.0, 280.0), "left stem rectangle missing; pool={}", pool.len());
        assert!(find(152.0, 120.0, 200.0, 280.0), "right stem rectangle missing");
        assert!(find(88.0, 180.0, 152.0, 220.0), "crossbar rectangle missing");
        let _ = to_px;
    }

    #[test]
    fn structured_pool_finds_ring_outer_and_hole_ellipses() {
        let mut img = RgbaImage::from_pixel(120, 120, Rgba([15, 15, 15, 255]));
        for y in 0..120 {
            for x in 0..120 {
                let dx = (x as f32 - 60.0) / 36.0;
                let dy = (y as f32 - 60.0) / 36.0;
                let d = dx * dx + dy * dy;
                if (0.45..=1.0).contains(&d) {
                    img.put_pixel(x, y, Rgba([250, 250, 250, 255]));
                }
            }
        }
        let target = TargetCanvas::from_source(&img, 240, BackgroundMode::Solid([15, 15, 15]), 2.5);
        let pool = build_structured_candidates(&target);
        let ellipses: Vec<&Candidate> = pool.iter().filter(|c| c.kind == ShapeKind::Circle).collect();
        let has_scaled = |w_px: f32| {
            ellipses.iter().any(|c| {
                let w_world = 256.0 * w_px / 240.0;
                (c.scale_x * 128.0 - w_world).abs() < 6.0 && (c.scale_y * 128.0 - w_world).abs() < 6.0
            })
        };
        assert!(has_scaled(144.0), "outer ellipse missing; ellipses={}", ellipses.len());
        assert!(has_scaled(96.0), "hole ellipse missing; ellipses={}", ellipses.len());
        let outer = ellipses[0];
        let layer = outer.to_layer([250, 250, 250]);
        assert!(contains_world(&layer, layer.x, layer.y));
    }
}
