//! Runtime-dispatched AVX2 + FMA candidate scoring kernels (`__m256d`).
//!
//! Scanline spans `(start_idx, len)` are collected into a small stack buffer
//! before entering the `#[target_feature(enable = "avx2,fma")]` kernel so that
//! there are **zero function calls** inside the SIMD loop and all YMM
//! accumulators remain live in registers across all scanlines of the candidate.

use std::mem::MaybeUninit;

use crate::shapes::ShapeScanline;

/// Raw accumulated scoring sums for a single candidate.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ScoreSums {
    pub sw: f64,
    pub sw_r: f64,
    pub sw_g: f64,
    pub sw_b: f64,
    pub sw_t2: f64,
    pub werr: f64,
    pub spill_cost: f64,
    pub covered: u32,
    pub spill: u32,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(0);
    let v = CACHE.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    CACHE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

/// Accumulates solid-mode candidate sums across all scanlines of `scan`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_solid(
    scan: &ShapeScanline,
    width: usize,
    soa_w: &[f32],
    soa_wr: &[f32],
    soa_wg: &[f32],
    soa_wb: &[f32],
    soa_wt2: &[f64],
    err: &[f32],
) -> ScoreSums {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            const CHUNK: usize = 256;
            let mut spans: [MaybeUninit<(u32, u32)>; CHUNK] = [MaybeUninit::uninit(); CHUNK];
            let mut total = ScoreSums::default();
            let mut count = 0usize;

            for py in scan.y0..scan.y1 {
                if let Some((ix0, ix1)) = scan.row_span(py) {
                    let start = (py * width + ix0) as u32;
                    let len = (ix1 - ix0) as u32;
                    spans[count].write((start, len));
                    count += 1;
                    if count == CHUNK {
                        // SAFETY: `spans[..count]` initialized above; AVX2+FMA verified.
                        let slice = unsafe {
                            std::slice::from_raw_parts(spans.as_ptr() as *const (u32, u32), count)
                        };
                        let part = unsafe {
                            accumulate_solid_spans_avx2(
                                slice, soa_w, soa_wr, soa_wg, soa_wb, soa_wt2, err,
                            )
                        };
                        total.sw += part.sw;
                        total.sw_r += part.sw_r;
                        total.sw_g += part.sw_g;
                        total.sw_b += part.sw_b;
                        total.sw_t2 += part.sw_t2;
                        total.werr += part.werr;
                        total.covered += part.covered;
                        count = 0;
                    }
                }
            }
            if count > 0 {
                // SAFETY: `spans[..count]` initialized above; AVX2+FMA verified.
                let slice = unsafe {
                    std::slice::from_raw_parts(spans.as_ptr() as *const (u32, u32), count)
                };
                let part = unsafe {
                    accumulate_solid_spans_avx2(
                        slice, soa_w, soa_wr, soa_wg, soa_wb, soa_wt2, err,
                    )
                };
                total.sw += part.sw;
                total.sw_r += part.sw_r;
                total.sw_g += part.sw_g;
                total.sw_b += part.sw_b;
                total.sw_t2 += part.sw_t2;
                total.werr += part.werr;
                total.covered += part.covered;
            }
            return total;
        }
    }
    accumulate_solid_scalar(scan, width, soa_w, soa_wr, soa_wg, soa_wb, soa_wt2, err)
}

/// Accumulates transparent-mode candidate sums across all scanlines of `scan`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_transparent(
    scan: &ShapeScanline,
    width: usize,
    soa_w: &[f32],
    soa_wr: &[f32],
    soa_wg: &[f32],
    soa_wb: &[f32],
    soa_wt2: &[f64],
    err_opaque: &[f32],
    spill_w: &[f32],
    soa_cov: &[u8],
    spill_flag: &[u8],
) -> ScoreSums {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            const CHUNK: usize = 256;
            let mut spans: [MaybeUninit<(u32, u32)>; CHUNK] = [MaybeUninit::uninit(); CHUNK];
            let mut total = ScoreSums::default();
            let mut count = 0usize;

            for py in scan.y0..scan.y1 {
                if let Some((ix0, ix1)) = scan.row_span(py) {
                    let start = (py * width + ix0) as u32;
                    let len = (ix1 - ix0) as u32;
                    spans[count].write((start, len));
                    count += 1;
                    if count == CHUNK {
                        // SAFETY: `spans[..count]` initialized above; AVX2+FMA verified.
                        let slice = unsafe {
                            std::slice::from_raw_parts(spans.as_ptr() as *const (u32, u32), count)
                        };
                        let part = unsafe {
                            accumulate_transparent_spans_avx2(
                                slice, soa_w, soa_wr, soa_wg, soa_wb, soa_wt2, err_opaque,
                                spill_w, soa_cov, spill_flag,
                            )
                        };
                        total.sw += part.sw;
                        total.sw_r += part.sw_r;
                        total.sw_g += part.sw_g;
                        total.sw_b += part.sw_b;
                        total.sw_t2 += part.sw_t2;
                        total.werr += part.werr;
                        total.spill_cost += part.spill_cost;
                        total.covered += part.covered;
                        total.spill += part.spill;
                        count = 0;
                    }
                }
            }
            if count > 0 {
                // SAFETY: `spans[..count]` initialized above; AVX2+FMA verified.
                let slice = unsafe {
                    std::slice::from_raw_parts(spans.as_ptr() as *const (u32, u32), count)
                };
                let part = unsafe {
                    accumulate_transparent_spans_avx2(
                        slice, soa_w, soa_wr, soa_wg, soa_wb, soa_wt2, err_opaque, spill_w,
                        soa_cov, spill_flag,
                    )
                };
                total.sw += part.sw;
                total.sw_r += part.sw_r;
                total.sw_g += part.sw_g;
                total.sw_b += part.sw_b;
                total.sw_t2 += part.sw_t2;
                total.werr += part.werr;
                total.spill_cost += part.spill_cost;
                total.covered += part.covered;
                total.spill += part.spill;
            }
            return total;
        }
    }
    accumulate_transparent_scalar(
        scan,
        width,
        soa_w,
        soa_wr,
        soa_wg,
        soa_wb,
        soa_wt2,
        err_opaque,
        spill_w,
        soa_cov,
        spill_flag,
    )
}

#[allow(clippy::too_many_arguments)]
fn accumulate_solid_scalar(
    scan: &ShapeScanline,
    width: usize,
    soa_w: &[f32],
    soa_wr: &[f32],
    soa_wg: &[f32],
    soa_wb: &[f32],
    soa_wt2: &[f64],
    err: &[f32],
) -> ScoreSums {
    let mut s = ScoreSums::default();
    for py in scan.y0..scan.y1 {
        let Some((ix0, ix1)) = scan.row_span(py) else {
            continue;
        };
        let start = py * width + ix0;
        let len = ix1 - ix0;
        s.covered += len as u32;
        let w_s = &soa_w[start..start + len];
        let wr_s = &soa_wr[start..start + len];
        let wg_s = &soa_wg[start..start + len];
        let wb_s = &soa_wb[start..start + len];
        let wt2_s = &soa_wt2[start..start + len];
        let err_s = &err[start..start + len];
        for i in 0..len {
            s.sw += w_s[i] as f64;
            s.sw_r += wr_s[i] as f64;
            s.sw_g += wg_s[i] as f64;
            s.sw_b += wb_s[i] as f64;
            s.sw_t2 += wt2_s[i];
            s.werr += err_s[i] as f64;
        }
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn accumulate_transparent_scalar(
    scan: &ShapeScanline,
    width: usize,
    soa_w: &[f32],
    soa_wr: &[f32],
    soa_wg: &[f32],
    soa_wb: &[f32],
    soa_wt2: &[f64],
    err_opaque: &[f32],
    spill_w: &[f32],
    soa_cov: &[u8],
    spill_flag: &[u8],
) -> ScoreSums {
    let mut s = ScoreSums::default();
    for py in scan.y0..scan.y1 {
        let Some((ix0, ix1)) = scan.row_span(py) else {
            continue;
        };
        let start = py * width + ix0;
        let len = ix1 - ix0;
        let w_s = &soa_w[start..start + len];
        let wr_s = &soa_wr[start..start + len];
        let wg_s = &soa_wg[start..start + len];
        let wb_s = &soa_wb[start..start + len];
        let wt2_s = &soa_wt2[start..start + len];
        let err_s = &err_opaque[start..start + len];
        let spw_s = &spill_w[start..start + len];
        let cov_s = &soa_cov[start..start + len];
        let spf_s = &spill_flag[start..start + len];
        for i in 0..len {
            s.sw += w_s[i] as f64;
            s.sw_r += wr_s[i] as f64;
            s.sw_g += wg_s[i] as f64;
            s.sw_b += wb_s[i] as f64;
            s.sw_t2 += wt2_s[i];
            s.werr += err_s[i] as f64;
            s.spill_cost += spw_s[i] as f64;
            s.covered += cov_s[i] as u32;
            s.spill += spf_s[i] as u32;
        }
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_pd(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd(v, 1);
    let sum2 = _mm_add_pd(lo, hi);
    let hi64 = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, hi64))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum128_epu32(v: std::arch::x86_64::__m128i) -> u32 {
    use std::arch::x86_64::*;
    let hi64 = _mm_unpackhi_epi64(v, v);
    let sum2 = _mm_add_epi32(v, hi64);
    let hi32 = _mm_shuffle_epi32(sum2, 0x01);
    _mm_cvtsi128_si32(_mm_add_epi32(sum2, hi32)) as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_solid_spans_avx2(
    spans: &[(u32, u32)],
    soa_w: &[f32],
    soa_wr: &[f32],
    soa_wg: &[f32],
    soa_wb: &[f32],
    soa_wt2: &[f64],
    err: &[f32],
) -> ScoreSums {
    use std::arch::x86_64::*;

    let n = soa_w
        .len()
        .min(soa_wr.len())
        .min(soa_wg.len())
        .min(soa_wb.len())
        .min(soa_wt2.len())
        .min(err.len());

    let pw = soa_w.as_ptr();
    let pwr = soa_wr.as_ptr();
    let pwg = soa_wg.as_ptr();
    let pwb = soa_wb.as_ptr();
    let pwt2 = soa_wt2.as_ptr();
    let perr = err.as_ptr();

    // 2x unrolled independent YMM accumulator banks (12 YMMs total -> zero spills).
    let mut a0_w = _mm256_setzero_pd();
    let mut a1_w = _mm256_setzero_pd();
    let mut a0_r = _mm256_setzero_pd();
    let mut a1_r = _mm256_setzero_pd();
    let mut a0_g = _mm256_setzero_pd();
    let mut a1_g = _mm256_setzero_pd();
    let mut a0_b = _mm256_setzero_pd();
    let mut a1_b = _mm256_setzero_pd();
    let mut a0_t2 = _mm256_setzero_pd();
    let mut a1_t2 = _mm256_setzero_pd();
    let mut a0_e = _mm256_setzero_pd();
    let mut a1_e = _mm256_setzero_pd();

    let mut rem_w = 0.0f64;
    let mut rem_r = 0.0f64;
    let mut rem_g = 0.0f64;
    let mut rem_b = 0.0f64;
    let mut rem_t2 = 0.0f64;
    let mut rem_e = 0.0f64;
    let mut covered = 0u32;

    for &(start_u32, len_u32) in spans {
        let mut i = start_u32 as usize;
        let end = i + len_u32 as usize;
        debug_assert!(end <= n);
        if end > n {
            continue;
        }
        covered += len_u32;

        while i + 8 <= end {
            let i4 = i + 4;
            a0_w = _mm256_add_pd(a0_w, _mm256_cvtps_pd(_mm_loadu_ps(pw.add(i))));
            a1_w = _mm256_add_pd(a1_w, _mm256_cvtps_pd(_mm_loadu_ps(pw.add(i4))));
            a0_r = _mm256_add_pd(a0_r, _mm256_cvtps_pd(_mm_loadu_ps(pwr.add(i))));
            a1_r = _mm256_add_pd(a1_r, _mm256_cvtps_pd(_mm_loadu_ps(pwr.add(i4))));
            a0_g = _mm256_add_pd(a0_g, _mm256_cvtps_pd(_mm_loadu_ps(pwg.add(i))));
            a1_g = _mm256_add_pd(a1_g, _mm256_cvtps_pd(_mm_loadu_ps(pwg.add(i4))));
            a0_b = _mm256_add_pd(a0_b, _mm256_cvtps_pd(_mm_loadu_ps(pwb.add(i))));
            a1_b = _mm256_add_pd(a1_b, _mm256_cvtps_pd(_mm_loadu_ps(pwb.add(i4))));
            a0_t2 = _mm256_add_pd(a0_t2, _mm256_loadu_pd(pwt2.add(i)));
            a1_t2 = _mm256_add_pd(a1_t2, _mm256_loadu_pd(pwt2.add(i4)));
            a0_e = _mm256_add_pd(a0_e, _mm256_cvtps_pd(_mm_loadu_ps(perr.add(i))));
            a1_e = _mm256_add_pd(a1_e, _mm256_cvtps_pd(_mm_loadu_ps(perr.add(i4))));
            i += 8;
        }
        if i + 4 <= end {
            a0_w = _mm256_add_pd(a0_w, _mm256_cvtps_pd(_mm_loadu_ps(pw.add(i))));
            a0_r = _mm256_add_pd(a0_r, _mm256_cvtps_pd(_mm_loadu_ps(pwr.add(i))));
            a0_g = _mm256_add_pd(a0_g, _mm256_cvtps_pd(_mm_loadu_ps(pwg.add(i))));
            a0_b = _mm256_add_pd(a0_b, _mm256_cvtps_pd(_mm_loadu_ps(pwb.add(i))));
            a0_t2 = _mm256_add_pd(a0_t2, _mm256_loadu_pd(pwt2.add(i)));
            a0_e = _mm256_add_pd(a0_e, _mm256_cvtps_pd(_mm_loadu_ps(perr.add(i))));
            i += 4;
        }
        while i < end {
            rem_w += *pw.add(i) as f64;
            rem_r += *pwr.add(i) as f64;
            rem_g += *pwg.add(i) as f64;
            rem_b += *pwb.add(i) as f64;
            rem_t2 += *pwt2.add(i);
            rem_e += *perr.add(i) as f64;
            i += 1;
        }
    }

    ScoreSums {
        sw: hsum256_pd(_mm256_add_pd(a0_w, a1_w)) + rem_w,
        sw_r: hsum256_pd(_mm256_add_pd(a0_r, a1_r)) + rem_r,
        sw_g: hsum256_pd(_mm256_add_pd(a0_g, a1_g)) + rem_g,
        sw_b: hsum256_pd(_mm256_add_pd(a0_b, a1_b)) + rem_b,
        sw_t2: hsum256_pd(_mm256_add_pd(a0_t2, a1_t2)) + rem_t2,
        werr: hsum256_pd(_mm256_add_pd(a0_e, a1_e)) + rem_e,
        spill_cost: 0.0,
        covered,
        spill: 0,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_transparent_spans_avx2(
    spans: &[(u32, u32)],
    soa_w: &[f32],
    soa_wr: &[f32],
    soa_wg: &[f32],
    soa_wb: &[f32],
    soa_wt2: &[f64],
    err_opaque: &[f32],
    spill_w: &[f32],
    soa_cov: &[u8],
    spill_flag: &[u8],
) -> ScoreSums {
    use std::arch::x86_64::*;

    let n = soa_w
        .len()
        .min(soa_wr.len())
        .min(soa_wg.len())
        .min(soa_wb.len())
        .min(soa_wt2.len())
        .min(err_opaque.len())
        .min(spill_w.len())
        .min(soa_cov.len())
        .min(spill_flag.len());

    let pw = soa_w.as_ptr();
    let pwr = soa_wr.as_ptr();
    let pwg = soa_wg.as_ptr();
    let pwb = soa_wb.as_ptr();
    let pwt2 = soa_wt2.as_ptr();
    let perr = err_opaque.as_ptr();
    let pspw = spill_w.as_ptr();
    let pcov = soa_cov.as_ptr();
    let pspf = spill_flag.as_ptr();

    // 7 independent YMM f64 chains + 2 XMM u32 chains = 9 registers (zero spills).
    let mut a_w = _mm256_setzero_pd();
    let mut a_r = _mm256_setzero_pd();
    let mut a_g = _mm256_setzero_pd();
    let mut a_b = _mm256_setzero_pd();
    let mut a_t2 = _mm256_setzero_pd();
    let mut a_e = _mm256_setzero_pd();
    let mut a_spw = _mm256_setzero_pd();
    let mut a_cov = _mm_setzero_si128();
    let mut a_spf = _mm_setzero_si128();

    let mut rem_w = 0.0f64;
    let mut rem_r = 0.0f64;
    let mut rem_g = 0.0f64;
    let mut rem_b = 0.0f64;
    let mut rem_t2 = 0.0f64;
    let mut rem_e = 0.0f64;
    let mut rem_spw = 0.0f64;
    let mut rem_cov = 0u32;
    let mut rem_spf = 0u32;

    for &(start_u32, len_u32) in spans {
        let mut i = start_u32 as usize;
        let end = i + len_u32 as usize;
        debug_assert!(end <= n);
        if end > n {
            continue;
        }

        while i + 4 <= end {
            a_w = _mm256_add_pd(a_w, _mm256_cvtps_pd(_mm_loadu_ps(pw.add(i))));
            a_r = _mm256_add_pd(a_r, _mm256_cvtps_pd(_mm_loadu_ps(pwr.add(i))));
            a_g = _mm256_add_pd(a_g, _mm256_cvtps_pd(_mm_loadu_ps(pwg.add(i))));
            a_b = _mm256_add_pd(a_b, _mm256_cvtps_pd(_mm_loadu_ps(pwb.add(i))));
            a_t2 = _mm256_add_pd(a_t2, _mm256_loadu_pd(pwt2.add(i)));
            a_e = _mm256_add_pd(a_e, _mm256_cvtps_pd(_mm_loadu_ps(perr.add(i))));
            a_spw = _mm256_add_pd(a_spw, _mm256_cvtps_pd(_mm_loadu_ps(pspw.add(i))));

            let c4 = (pcov.add(i) as *const i32).read_unaligned();
            let s4 = (pspf.add(i) as *const i32).read_unaligned();
            a_cov = _mm_add_epi32(a_cov, _mm_cvtepu8_epi32(_mm_cvtsi32_si128(c4)));
            a_spf = _mm_add_epi32(a_spf, _mm_cvtepu8_epi32(_mm_cvtsi32_si128(s4)));
            i += 4;
        }
        while i < end {
            rem_w += *pw.add(i) as f64;
            rem_r += *pwr.add(i) as f64;
            rem_g += *pwg.add(i) as f64;
            rem_b += *pwb.add(i) as f64;
            rem_t2 += *pwt2.add(i);
            rem_e += *perr.add(i) as f64;
            rem_spw += *pspw.add(i) as f64;
            rem_cov += *pcov.add(i) as u32;
            rem_spf += *pspf.add(i) as u32;
            i += 1;
        }
    }

    ScoreSums {
        sw: hsum256_pd(a_w) + rem_w,
        sw_r: hsum256_pd(a_r) + rem_r,
        sw_g: hsum256_pd(a_g) + rem_g,
        sw_b: hsum256_pd(a_b) + rem_b,
        sw_t2: hsum256_pd(a_t2) + rem_t2,
        werr: hsum256_pd(a_e) + rem_e,
        spill_cost: hsum256_pd(a_spw) + rem_spw,
        covered: hsum128_epu32(a_cov) + rem_cov,
        spill: hsum128_epu32(a_spf) + rem_spf,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ShapeKind, HALF_CANVAS};

    #[test]
    fn avx2_matches_scalar_solid_and_transparent() {
        let w = 64u32;
        let n = (w * w) as usize;
        let px = (2.0 * HALF_CANVAS) / w as f32;
        let soa_w: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32 * 0.3).collect();
        let soa_wr: Vec<f32> = (0..n).map(|i| soa_w[i] * ((i * 13) % 256) as f32).collect();
        let soa_wg: Vec<f32> = (0..n).map(|i| soa_w[i] * ((i * 29) % 256) as f32).collect();
        let soa_wb: Vec<f32> = (0..n).map(|i| soa_w[i] * ((i * 47) % 256) as f32).collect();
        let soa_wt2: Vec<f64> = (0..n)
            .map(|i| soa_w[i] as f64 * ((i * 17) % 100000) as f64)
            .collect();
        let err: Vec<f32> = (0..n).map(|i| ((i * 31) % 50000) as f32).collect();
        let spill_w: Vec<f32> = (0..n).map(|i| if i % 5 == 0 { 1234.5 } else { 0.0 }).collect();
        let soa_cov: Vec<u8> = (0..n).map(|i| u8::from(i % 5 != 0)).collect();
        let spill_flag: Vec<u8> = (0..n).map(|i| u8::from(i % 5 == 0)).collect();

        for kind in ShapeKind::ALL {
            let scan = ShapeScanline::new(kind, 5.0, -7.0, 0.9, 0.7, 27.0, 0.0, w, w, px).unwrap();
            let s_sc = accumulate_solid_scalar(
                &scan,
                w as usize,
                &soa_w,
                &soa_wr,
                &soa_wg,
                &soa_wb,
                &soa_wt2,
                &err,
            );
            let s_av = accumulate_solid(
                &scan,
                w as usize,
                &soa_w,
                &soa_wr,
                &soa_wg,
                &soa_wb,
                &soa_wt2,
                &err,
            );
            assert_eq!(s_sc.covered, s_av.covered);
            assert!((s_sc.sw - s_av.sw).abs() <= 1e-6 * s_sc.sw.max(1.0));
            assert!((s_sc.sw_r - s_av.sw_r).abs() <= 1e-6 * s_sc.sw_r.max(1.0));
            assert!((s_sc.sw_g - s_av.sw_g).abs() <= 1e-6 * s_sc.sw_g.max(1.0));
            assert!((s_sc.sw_b - s_av.sw_b).abs() <= 1e-6 * s_sc.sw_b.max(1.0));
            assert!((s_sc.sw_t2 - s_av.sw_t2).abs() <= 1e-6 * s_sc.sw_t2.max(1.0));
            assert!((s_sc.werr - s_av.werr).abs() <= 1e-6 * s_sc.werr.max(1.0));

            let t_sc = accumulate_transparent_scalar(
                &scan,
                w as usize,
                &soa_w,
                &soa_wr,
                &soa_wg,
                &soa_wb,
                &soa_wt2,
                &err,
                &spill_w,
                &soa_cov,
                &spill_flag,
            );
            let t_av = accumulate_transparent(
                &scan,
                w as usize,
                &soa_w,
                &soa_wr,
                &soa_wg,
                &soa_wb,
                &soa_wt2,
                &err,
                &spill_w,
                &soa_cov,
                &spill_flag,
            );
            assert_eq!(t_sc.covered, t_av.covered);
            assert_eq!(t_sc.spill, t_av.spill);
            assert!((t_sc.sw - t_av.sw).abs() <= 1e-6 * t_sc.sw.max(1.0));
            assert!((t_sc.sw_t2 - t_av.sw_t2).abs() <= 1e-6 * t_sc.sw_t2.max(1.0));
            assert!((t_sc.spill_cost - t_av.spill_cost).abs() <= 1e-6 * t_sc.spill_cost.max(1.0));
        }
    }
}
