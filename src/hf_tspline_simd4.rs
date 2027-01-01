//! AVX2/FMA 4-Wide Analytic Ray-Packet Solvers for Hyper-Focal T-Spline Primitives.
//!
//! Leaf module (`fan_out = 2`: `ecstatica_core`, `hf_tspline_core`; `cycles = 0`).
//! Evaluates 4 coherent rays simultaneously in 128-bit/256-bit SIMD lanes (`__m128`) for:
//! - `RevolutionLathe`: 4-wide bounding-cylinder clip, 4/8 frustum conic quadratic spans, and top/bottom caps
//! - `SweptTube`: 4-wide dual chord-half closest-approach seeding + radial culling
//! - `SurfaceSheet` (planar parallelogram fast-path): 4-wide closed-form barycentric `(u, v, t)` solve

use crate::ecstatica_core::{dot3, sub3, NEAR_CLIP};
use crate::hf_tspline_core::{HfTSplineSoA, TSplineMatTag};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn rcp_nr_ps(x: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let r = _mm_rcp_ps(x);
    _mm_mul_ps(r, _mm_fnmadd_ps(x, r, _mm_set1_ps(2.0)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn rsqrt_nr_ps(x: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let r = _mm_rsqrt_ps(x);
    _mm_mul_ps(
        r,
        _mm_fnmadd_ps(_mm_mul_ps(_mm_set1_ps(0.5), x), _mm_mul_ps(r, r), _mm_set1_ps(1.5)),
    )
}

#[derive(Clone, Copy, Debug)]
pub struct LathePacket4Out {
    pub hit_mask: u8,
    pub best_t: [f32; 4],
    pub best_v: [f32; 4],
    pub is_cap: [u8; 4],
    pub cap_y_dir: [f32; 4],
    pub ro_loc: [f32; 3],
    pub rd_x: [f32; 4],
    pub rd_y: [f32; 4],
    pub rd_z: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct SweptTubeSeed4Out {
    pub hit_mask: u8,
    pub did_proj: bool,
    pub u: [f32; 4],
    pub t_est: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct SheetPlanar4Out {
    pub hit_mask: u8,
    pub t0: [f32; 4],
    pub u: [f32; 4],
    pub v: [f32; 4],
    pub den: [f32; 4],
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_lathe_4wide_scalar(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    t_lims: &[f32; 4],
    active_mask: u8,
    soa: &HfTSplineSoA,
    idx: usize,
) -> LathePacket4Out {
    let base = soa.cp0[idx];
    let cp3 = soa.cp3[idx];
    let y0 = cp3[0];
    let y1 = cp3[1].max(y0 + 0.02);
    let h = y1 - y0;
    let inv_h = 1.0 / h;
    let ax = soa.ax_x[idx];
    let ay = soa.ax_y[idx];
    let az = soa.ax_z[idx];
    let cs = soa.cross_shape[idx];
    let sx = cs[0].abs().max(0.15);
    let sz = cs[1].abs().max(0.15);
    let inv_sx = 1.0 / sx;
    let inv_sz = 1.0 / sz;

    let rel = sub3(ro, base);
    let ro_x = dot3(rel, ax) * inv_sx;
    let ro_y = dot3(rel, ay);
    let ro_z = dot3(rel, az) * inv_sz;

    let r9 = soa.lathe_r9[idx];
    let az_scale = soa.lathe_cone_params[idx][3];
    let is_cloth_drape = soa.mat[idx] == TSplineMatTag::TunicFabric && soa.detail_amp[idx] > 0.05;
    let bend = soa.axis_bend[idx];
    let has_bend = bend[0].abs() + bend[1].abs() > 1e-5;
    let r_env = soa.anchor_pad[idx]
        + if has_bend {
            bend[0].abs() * inv_sx + bend[1].abs() * inv_sz
        } else {
            0.0
        }
        + 0.04;
    let is_foliage_cutout =
        soa.mat[idx] == TSplineMatTag::FoliageSss && soa.detail_freq[idx] > 12.0;
    let n_spans = if is_foliage_cutout { 4usize } else { 8usize };
    let stride = if is_foliage_cutout { 2usize } else { 1usize };
    let dy_span = if is_foliage_cutout { h * 0.25 } else { h * 0.125 };
    let inv_dy_span = 1.0 / dy_span;

    let mut out = LathePacket4Out {
        hit_mask: 0,
        best_t: *t_lims,
        best_v: [0.5; 4],
        is_cap: [0; 4],
        cap_y_dir: [1.0; 4],
        ro_loc: [ro_x, ro_y, ro_z],
        rd_x: [0.0; 4],
        rd_y: [0.0; 4],
        rd_z: [0.0; 4],
    };

    for lane in 0..4usize {
        if (active_mask & (1u8 << lane)) == 0 {
            continue;
        }
        let rd = rds[lane];
        let rd_x = dot3(rd, ax) * inv_sx;
        let rd_y = dot3(rd, ay);
        let rd_z = dot3(rd, az) * inv_sz;
        out.rd_x[lane] = rd_x;
        out.rd_y[lane] = rd_y;
        out.rd_z[lane] = rd_z;

        let qa_c = rd_x * rd_x + rd_z * rd_z;
        let qb_c = ro_x * rd_x + ro_z * rd_z;
        let qc_c = ro_x * ro_x + ro_z * ro_z - r_env * r_env;
        let disc_c = qb_c * qb_c - qa_c * qc_c;
        if disc_c < 0.0 {
            continue;
        }
        let t_max = t_lims[lane];
        let (y_clip_lo, y_clip_hi) = if qa_c > 1e-7 {
            let sq_c = disc_c.sqrt();
            let tc0 = ((-qb_c - sq_c) / qa_c).max(NEAR_CLIP);
            let tc1 = ((-qb_c + sq_c) / qa_c).min(t_max);
            if tc0 >= tc1 {
                continue;
            }
            let ya = ro_y + rd_y * tc0;
            let yb = ro_y + rd_y * tc1;
            (ya.min(yb) - 0.04, ya.max(yb) + 0.04)
        } else {
            (y0, y1)
        };
        if y_clip_hi < y0 || y_clip_lo > y1 {
            continue;
        }

        let mut best_t = t_max;
        let mut best_v = 0.5_f32;
        let mut best_is_cap = 0u8;
        let mut best_cap_y = 1.0_f32;
        let rev_spans = rd_y < 0.0;

        for step in 0..n_spans {
            let k = if rev_spans { n_spans - 1 - step } else { step };
            let ya = y0 + (k as f32) * dy_span;
            let yb = ya + dy_span;
            if yb < y_clip_lo || ya > y_clip_hi {
                continue;
            }
            if best_t < t_max && rd_y.abs() > 1e-5 {
                let t_span_entry = if rev_spans {
                    (yb + 0.015 - ro_y) / rd_y
                } else {
                    (ya - 0.015 - ro_y) / rd_y
                };
                if t_span_entry > best_t {
                    break;
                }
            }
            let rk = k * stride;
            let ra = r9[rk] * az_scale;
            let rb = r9[rk + stride] * az_scale;
            let slope = (rb - ra) * inv_dy_span;
            let ry0 = ra + slope * (ro_y - ya);
            let dry = slope * rd_y;
            let (rox_b, rdx_b, roz_b, rdz_b) = if has_bend {
                let va = ((ya - y0) * inv_h).clamp(0.0, 1.0);
                let vb = ((yb - y0) * inv_h).clamp(0.0, 1.0);
                let cxa = bend[0] * va * va * inv_sx;
                let cxb = bend[0] * vb * vb * inv_sx;
                let cza = bend[1] * va * va * inv_sz;
                let czb = bend[1] * vb * vb * inv_sz;
                let sx_b = (cxb - cxa) * inv_dy_span;
                let sz_b = (czb - cza) * inv_dy_span;
                (
                    ro_x - cxa + sx_b * (ya - ro_y),
                    rd_x - sx_b * rd_y,
                    ro_z - cza + sz_b * (ya - ro_y),
                    rd_z - sz_b * rd_y,
                )
            } else {
                (ro_x, rd_x, ro_z, rd_z)
            };
            let qa = rdx_b * rdx_b + rdz_b * rdz_b - dry * dry;
            let qb = rox_b * rdx_b + roz_b * rdz_b - ry0 * dry;
            let qc = rox_b * rox_b + roz_b * roz_b - ry0 * ry0;
            let disc = qb * qb - qa * qc;
            if disc < 0.0 || qa.abs() < 1e-7 {
                continue;
            }
            let sq = disc.sqrt();
            let inv_qa = 1.0 / qa;
            for tc in [(-qb - sq) * inv_qa, (-qb + sq) * inv_qa] {
                if tc <= NEAR_CLIP || tc >= best_t {
                    continue;
                }
                let yh = ro_y + rd_y * tc;
                if yh >= ya - 0.012 && yh <= yb + 0.012 {
                    best_t = tc;
                    best_v = ((yh - y0) * inv_h).clamp(0.0, 1.0);
                    best_is_cap = 0;
                }
            }
        }

        if rd_y.abs() > 1e-5 {
            if !is_cloth_drape && r9[8] > 0.015 {
                let tt = (y1 - ro_y) / rd_y;
                if tt > NEAR_CLIP && tt < best_t {
                    let hx = ro_x + rd_x * tt - bend[0] * inv_sx;
                    let hz = ro_z + rd_z * tt - bend[1] * inv_sz;
                    let rr = r9[8] * az_scale;
                    if hx * hx + hz * hz <= rr * rr {
                        best_t = tt;
                        best_v = 1.0;
                        best_is_cap = 1;
                        best_cap_y = 1.0;
                    }
                }
            }
            if !is_cloth_drape && r9[0] > 0.015 {
                let tb = (y0 - ro_y) / rd_y;
                if tb > NEAR_CLIP && tb < best_t {
                    let hx = ro_x + rd_x * tb;
                    let hz = ro_z + rd_z * tb;
                    let rr = r9[0] * az_scale;
                    if hx * hx + hz * hz <= rr * rr {
                        best_t = tb;
                        best_v = 0.0;
                        best_is_cap = 1;
                        best_cap_y = -1.0;
                    }
                }
            }
        }

        if best_t < t_max {
            out.hit_mask |= 1u8 << lane;
            out.best_t[lane] = best_t;
            out.best_v[lane] = best_v;
            out.is_cap[lane] = best_is_cap;
            out.cap_y_dir[lane] = best_cap_y;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_lathe_4wide_avx2(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    t_lims: &[f32; 4],
    active_mask: u8,
    soa: &HfTSplineSoA,
    idx: usize,
) -> LathePacket4Out {
    use std::arch::x86_64::*;

    let base = soa.cp0[idx];
    let cp3 = soa.cp3[idx];
    let y0 = cp3[0];
    let y1 = cp3[1].max(y0 + 0.02);
    let h = y1 - y0;
    let inv_h = 1.0 / h;
    let ax = soa.ax_x[idx];
    let ay = soa.ax_y[idx];
    let az = soa.ax_z[idx];
    let cs = soa.cross_shape[idx];
    let sx = cs[0].abs().max(0.15);
    let sz = cs[1].abs().max(0.15);
    let inv_sx = 1.0 / sx;
    let inv_sz = 1.0 / sz;

    let rel = sub3(ro, base);
    let ro_x = dot3(rel, ax) * inv_sx;
    let ro_y = dot3(rel, ay);
    let ro_z = dot3(rel, az) * inv_sz;

    let r9 = soa.lathe_r9[idx];
    let az_scale = soa.lathe_cone_params[idx][3];
    let is_cloth_drape = soa.mat[idx] == TSplineMatTag::TunicFabric && soa.detail_amp[idx] > 0.05;
    let bend = soa.axis_bend[idx];
    let has_bend = bend[0].abs() + bend[1].abs() > 1e-5;
    let r_env = soa.anchor_pad[idx]
        + if has_bend {
            bend[0].abs() * inv_sx + bend[1].abs() * inv_sz
        } else {
            0.0
        }
        + 0.04;
    let is_foliage_cutout =
        soa.mat[idx] == TSplineMatTag::FoliageSss && soa.detail_freq[idx] > 12.0;
    let n_spans = if is_foliage_cutout { 4usize } else { 8usize };
    let stride = if is_foliage_cutout { 2usize } else { 1usize };
    let dy_span = if is_foliage_cutout { h * 0.25 } else { h * 0.125 };
    let inv_dy_span = 1.0 / dy_span;

    let mut out = LathePacket4Out {
        hit_mask: 0,
        best_t: *t_lims,
        best_v: [0.5; 4],
        is_cap: [0; 4],
        cap_y_dir: [1.0; 4],
        ro_loc: [ro_x, ro_y, ro_z],
        rd_x: [0.0; 4],
        rd_y: [0.0; 4],
        rd_z: [0.0; 4],
    };

    // SAFETY: Caller verified `cpu_has_avx2_fma()`; all stack arrays are 4x `f32`.
    {
        let rx = _mm_set_ps(rds[3][0], rds[2][0], rds[1][0], rds[0][0]);
        let ry = _mm_set_ps(rds[3][1], rds[2][1], rds[1][1], rds[0][1]);
        let rz = _mm_set_ps(rds[3][2], rds[2][2], rds[1][2], rds[0][2]);
        let t_lim_v = _mm_loadu_ps(t_lims.as_ptr());

        let rd_x4 = _mm_mul_ps(
            _mm_fmadd_ps(
                _mm_set1_ps(ax[0]),
                rx,
                _mm_fmadd_ps(_mm_set1_ps(ax[1]), ry, _mm_mul_ps(_mm_set1_ps(ax[2]), rz)),
            ),
            _mm_set1_ps(inv_sx),
        );
        let rd_y4 = _mm_fmadd_ps(
            _mm_set1_ps(ay[0]),
            rx,
            _mm_fmadd_ps(_mm_set1_ps(ay[1]), ry, _mm_mul_ps(_mm_set1_ps(ay[2]), rz)),
        );
        let rd_z4 = _mm_mul_ps(
            _mm_fmadd_ps(
                _mm_set1_ps(az[0]),
                rx,
                _mm_fmadd_ps(_mm_set1_ps(az[1]), ry, _mm_mul_ps(_mm_set1_ps(az[2]), rz)),
            ),
            _mm_set1_ps(inv_sz),
        );
        _mm_storeu_ps(out.rd_x.as_mut_ptr(), rd_x4);
        _mm_storeu_ps(out.rd_y.as_mut_ptr(), rd_y4);
        _mm_storeu_ps(out.rd_z.as_mut_ptr(), rd_z4);

        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let near_v = _mm_set1_ps(NEAR_CLIP);
        let eps_1e7 = _mm_set1_ps(1e-7);
        let eps_1e5 = _mm_set1_ps(1e-5);
        let sign_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFFu32 as i32));
        let ro_x_v = _mm_set1_ps(ro_x);
        let ro_y_v = _mm_set1_ps(ro_y);
        let ro_z_v = _mm_set1_ps(ro_z);
        let y0_v = _mm_set1_ps(y0);
        let y1_v = _mm_set1_ps(y1);
        let inv_h_v = _mm_set1_ps(inv_h);

        let qa_c = _mm_fmadd_ps(rd_x4, rd_x4, _mm_mul_ps(rd_z4, rd_z4));
        let qb_c = _mm_fmadd_ps(ro_x_v, rd_x4, _mm_mul_ps(ro_z_v, rd_z4));
        let qc_c = _mm_set1_ps(ro_x * ro_x + ro_z * ro_z - r_env * r_env);
        let disc_c = _mm_fmsub_ps(qb_c, qb_c, _mm_mul_ps(qa_c, qc_c));
        let disc_ok = _mm_cmpge_ps(disc_c, zero);

        let qa_gt = _mm_cmpgt_ps(qa_c, eps_1e7);
        let sq_c = _mm_sqrt_ps(_mm_max_ps(disc_c, zero));
        let inv_qa_c = rcp_nr_ps(_mm_blendv_ps(one, qa_c, qa_gt));
        let neg_qbc = _mm_sub_ps(zero, qb_c);
        let tc0 = _mm_max_ps(_mm_mul_ps(_mm_sub_ps(neg_qbc, sq_c), inv_qa_c), near_v);
        let tc1 = _mm_min_ps(_mm_mul_ps(_mm_add_ps(neg_qbc, sq_c), inv_qa_c), t_lim_v);
        let tc_ok = _mm_or_ps(_mm_andnot_ps(qa_gt, disc_ok), _mm_and_ps(qa_gt, _mm_cmplt_ps(tc0, tc1)));

        let ya_c = _mm_fmadd_ps(rd_y4, tc0, ro_y_v);
        let yb_c = _mm_fmadd_ps(rd_y4, tc1, ro_y_v);
        let pad04 = _mm_set1_ps(0.04);
        let ylo_c = _mm_blendv_ps(y0_v, _mm_sub_ps(_mm_min_ps(ya_c, yb_c), pad04), qa_gt);
        let yhi_c = _mm_blendv_ps(y1_v, _mm_add_ps(_mm_max_ps(ya_c, yb_c), pad04), qa_gt);
        let yrange_ok = _mm_and_ps(_mm_cmpge_ps(yhi_c, y0_v), _mm_cmple_ps(ylo_c, y1_v));
        let surv_v = _mm_and_ps(_mm_and_ps(disc_ok, tc_ok), yrange_ok);
        let surv_mask = ((_mm_movemask_ps(surv_v) & 0xF) as u8) & active_mask;
        if surv_mask == 0 {
            return out;
        }

        let mut ylo_arr = [0.0_f32; 4];
        let mut yhi_arr = [0.0_f32; 4];
        _mm_storeu_ps(ylo_arr.as_mut_ptr(), ylo_c);
        _mm_storeu_ps(yhi_arr.as_mut_ptr(), yhi_c);
        let mut clip_lo_all = y1;
        let mut clip_hi_all = y0;
        let mut sm = surv_mask;
        while sm != 0 {
            let l = sm.trailing_zeros() as usize;
            sm &= sm - 1;
            clip_lo_all = clip_lo_all.min(ylo_arr[l]);
            clip_hi_all = clip_hi_all.max(yhi_arr[l]);
        }

        let rdy_neg_m = ((_mm_movemask_ps(_mm_cmplt_ps(rd_y4, zero)) & 0xF) as u8) & surv_mask;
        let rev_spans = rdy_neg_m == surv_mask;
        let uniform_rdy = rev_spans || rdy_neg_m == 0;
        let surv_i32 = surv_mask as i32;
        let abs_rdy = _mm_and_ps(rd_y4, sign_abs_mask);
        let rdy_ok = _mm_cmpgt_ps(abs_rdy, eps_1e5);
        let inv_rdy4 = rcp_nr_ps(_mm_blendv_ps(one, rd_y4, rdy_ok));

        let mut best_t4 = t_lim_v;
        let mut best_v4 = _mm_set1_ps(0.5);
        let mut is_cap4 = zero;
        let mut cap_ydir4 = one;
        let pad012 = _mm_set1_ps(0.012);

        for step in 0..n_spans {
            let k = if rev_spans { n_spans - 1 - step } else { step };
            let ya = y0 + (k as f32) * dy_span;
            let yb = ya + dy_span;
            if yb < clip_lo_all || ya > clip_hi_all {
                continue;
            }
            if uniform_rdy {
                let have_hit_and_rdy = _mm_and_ps(_mm_cmplt_ps(best_t4, t_lim_v), rdy_ok);
                if (_mm_movemask_ps(have_hit_and_rdy) & surv_i32) == surv_i32 {
                    let entry_y = if rev_spans { yb + 0.015 } else { ya - 0.015 };
                    let t_entry4 = _mm_mul_ps(_mm_sub_ps(_mm_set1_ps(entry_y), ro_y_v), inv_rdy4);
                    if (_mm_movemask_ps(_mm_cmpgt_ps(t_entry4, best_t4)) & surv_i32) == surv_i32 {
                        break;
                    }
                }
            }
            let rk = k * stride;
            let ra = r9[rk] * az_scale;
            let rb = r9[rk + stride] * az_scale;
            let slope = (rb - ra) * inv_dy_span;
            let ry0 = ra + slope * (ro_y - ya);
            let dry4 = _mm_mul_ps(_mm_set1_ps(slope), rd_y4);

            let (rox_b, rdx_b4, roz_b, rdz_b4) = if has_bend {
                let va = ((ya - y0) * inv_h).clamp(0.0, 1.0);
                let vb = ((yb - y0) * inv_h).clamp(0.0, 1.0);
                let cxa = bend[0] * va * va * inv_sx;
                let cxb = bend[0] * vb * vb * inv_sx;
                let cza = bend[1] * va * va * inv_sz;
                let czb = bend[1] * vb * vb * inv_sz;
                let sx_b = (cxb - cxa) * inv_dy_span;
                let sz_b = (czb - cza) * inv_dy_span;
                (
                    ro_x - cxa + sx_b * (ya - ro_y),
                    _mm_sub_ps(rd_x4, _mm_mul_ps(_mm_set1_ps(sx_b), rd_y4)),
                    ro_z - cza + sz_b * (ya - ro_y),
                    _mm_sub_ps(rd_z4, _mm_mul_ps(_mm_set1_ps(sz_b), rd_y4)),
                )
            } else {
                (ro_x, rd_x4, ro_z, rd_z4)
            };

            let rox_b_v = _mm_set1_ps(rox_b);
            let roz_b_v = _mm_set1_ps(roz_b);
            let ry0_v = _mm_set1_ps(ry0);
            let qa4 = _mm_sub_ps(
                _mm_fmadd_ps(rdx_b4, rdx_b4, _mm_mul_ps(rdz_b4, rdz_b4)),
                _mm_mul_ps(dry4, dry4),
            );
            let qb4 = _mm_sub_ps(
                _mm_fmadd_ps(rox_b_v, rdx_b4, _mm_mul_ps(roz_b_v, rdz_b4)),
                _mm_mul_ps(ry0_v, dry4),
            );
            let qc_s = rox_b * rox_b + roz_b * roz_b - ry0 * ry0;
            let disc4 = _mm_fmsub_ps(qb4, qb4, _mm_mul_ps(qa4, _mm_set1_ps(qc_s)));
            let abs_qa4 = _mm_and_ps(qa4, sign_abs_mask);
            let in_clip = _mm_and_ps(
                _mm_cmpge_ps(_mm_set1_ps(yb), ylo_c),
                _mm_cmple_ps(_mm_set1_ps(ya), yhi_c),
            );
            let qa_ok = _mm_and_ps(
                in_clip,
                _mm_and_ps(_mm_cmpge_ps(disc4, zero), _mm_cmpgt_ps(abs_qa4, eps_1e7)),
            );
            if (_mm_movemask_ps(qa_ok) & surv_i32) == 0 {
                continue;
            }
            let sq4 = _mm_sqrt_ps(_mm_max_ps(disc4, zero));
            let inv_qa4 = rcp_nr_ps(_mm_blendv_ps(one, qa4, qa_ok));
            let neg_qb4 = _mm_sub_ps(zero, qb4);
            let span_ya_v = _mm_sub_ps(_mm_set1_ps(ya), pad012);
            let span_yb_v = _mm_add_ps(_mm_set1_ps(yb), pad012);

            for tc in [
                _mm_mul_ps(_mm_sub_ps(neg_qb4, sq4), inv_qa4),
                _mm_mul_ps(_mm_add_ps(neg_qb4, sq4), inv_qa4),
            ] {
                let yh = _mm_fmadd_ps(rd_y4, tc, ro_y_v);
                let in_tc = _mm_and_ps(_mm_cmpgt_ps(tc, near_v), _mm_cmplt_ps(tc, best_t4));
                let in_y = _mm_and_ps(_mm_cmpge_ps(yh, span_ya_v), _mm_cmple_ps(yh, span_yb_v));
                let accept = _mm_and_ps(qa_ok, _mm_and_ps(in_tc, in_y));
                if (_mm_movemask_ps(accept) & (surv_mask as i32)) != 0 {
                    best_t4 = _mm_blendv_ps(best_t4, tc, accept);
                    let v_cand = _mm_min_ps(
                        one,
                        _mm_max_ps(zero, _mm_mul_ps(_mm_sub_ps(yh, y0_v), inv_h_v)),
                    );
                    best_v4 = _mm_blendv_ps(best_v4, v_cand, accept);
                    is_cap4 = _mm_andnot_ps(accept, is_cap4);
                }
            }
        }

        if !is_cloth_drape {
            if r9[8] > 0.015 {
                let rr = r9[8] * az_scale;
                let tt = _mm_mul_ps(_mm_sub_ps(y1_v, ro_y_v), inv_rdy4);
                let hx = _mm_sub_ps(
                    _mm_fmadd_ps(rd_x4, tt, ro_x_v),
                    _mm_set1_ps(bend[0] * inv_sx),
                );
                let hz = _mm_sub_ps(
                    _mm_fmadd_ps(rd_z4, tt, ro_z_v),
                    _mm_set1_ps(bend[1] * inv_sz),
                );
                let r2 = _mm_fmadd_ps(hx, hx, _mm_mul_ps(hz, hz));
                let accept = _mm_and_ps(
                    _mm_and_ps(rdy_ok, _mm_cmple_ps(r2, _mm_set1_ps(rr * rr))),
                    _mm_and_ps(_mm_cmpgt_ps(tt, near_v), _mm_cmplt_ps(tt, best_t4)),
                );
                best_t4 = _mm_blendv_ps(best_t4, tt, accept);
                best_v4 = _mm_blendv_ps(best_v4, one, accept);
                is_cap4 = _mm_blendv_ps(is_cap4, one, accept);
                cap_ydir4 = _mm_blendv_ps(cap_ydir4, one, accept);
            }
            if r9[0] > 0.015 {
                let rr = r9[0] * az_scale;
                let tb = _mm_mul_ps(_mm_sub_ps(y0_v, ro_y_v), inv_rdy4);
                let hx = _mm_fmadd_ps(rd_x4, tb, ro_x_v);
                let hz = _mm_fmadd_ps(rd_z4, tb, ro_z_v);
                let r2 = _mm_fmadd_ps(hx, hx, _mm_mul_ps(hz, hz));
                let accept = _mm_and_ps(
                    _mm_and_ps(rdy_ok, _mm_cmple_ps(r2, _mm_set1_ps(rr * rr))),
                    _mm_and_ps(_mm_cmpgt_ps(tb, near_v), _mm_cmplt_ps(tb, best_t4)),
                );
                best_t4 = _mm_blendv_ps(best_t4, tb, accept);
                best_v4 = _mm_blendv_ps(best_v4, zero, accept);
                is_cap4 = _mm_blendv_ps(is_cap4, one, accept);
                cap_ydir4 = _mm_blendv_ps(cap_ydir4, _mm_set1_ps(-1.0), accept);
            }
        }

        let hit_v = _mm_cmplt_ps(best_t4, t_lim_v);
        out.hit_mask = ((_mm_movemask_ps(hit_v) & 0xF) as u8) & surv_mask;
        if out.hit_mask != 0 {
            let mut is_cap_f = [0.0_f32; 4];
            _mm_storeu_ps(out.best_t.as_mut_ptr(), best_t4);
            _mm_storeu_ps(out.best_v.as_mut_ptr(), best_v4);
            _mm_storeu_ps(is_cap_f.as_mut_ptr(), is_cap4);
            _mm_storeu_ps(out.cap_y_dir.as_mut_ptr(), cap_ydir4);
            for lane in 0..4usize {
                if (out.hit_mask & (1u8 << lane)) != 0 {
                    out.is_cap[lane] = if is_cap_f[lane] > 0.5 { 1 } else { 0 };
                }
            }
        }
    }
    out
}

/// Evaluates up to 4 rays simultaneously against a `RevolutionLathe` frustum envelope & caps.
#[inline]
pub fn eval_lathe_4wide(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    t_lims: &[f32; 4],
    active_mask: u8,
    soa: &HfTSplineSoA,
    idx: usize,
) -> LathePacket4Out {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            return unsafe { eval_lathe_4wide_avx2(ro, rds, t_lims, active_mask, soa, idx) };
        }
    }
    eval_lathe_4wide_scalar(ro, rds, t_lims, active_mask, soa, idx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_swept_tube_4wide_seed_avx2(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    t_lims: &[f32; 4],
    active_mask: u8,
    soa: &HfTSplineSoA,
    idx: usize,
) -> SweptTubeSeed4Out {
    use std::arch::x86_64::*;

    let mut out = SweptTubeSeed4Out {
        hit_mask: 0,
        did_proj: false,
        u: [0.0; 4],
        t_est: [0.0; 4],
    };
    let p0 = soa.cp0[idx];
    let p_mid = soa.anchors[idx][2];
    let p3 = soa.cp3[idx];
    let r_cull2 = soa.lathe_r9[idx][0];
    let r_cull = soa.lathe_r9[idx][1];
    {

        let rx = _mm_set_ps(rds[3][0], rds[2][0], rds[1][0], rds[0][0]);
        let ry = _mm_set_ps(rds[3][1], rds[2][1], rds[1][1], rds[0][1]);
        let rz = _mm_set_ps(rds[3][2], rds[2][2], rds[1][2], rds[0][2]);
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let half = _mm_set1_ps(0.5);
        let near_v = _mm_set1_ps(NEAR_CLIP);
        let eps6 = _mm_set1_ps(1e-6);

        let chord_l = sub3(p_mid, p0);
        let ch2_l = dot3(chord_l, chord_l).max(1e-8);
        let l0_l = sub3(ro, p0);
        let dlc_l = dot3(l0_l, chord_l);
        let d_rc_l = _mm_fmadd_ps(
            _mm_set1_ps(chord_l[0]),
            rx,
            _mm_fmadd_ps(_mm_set1_ps(chord_l[1]), ry, _mm_mul_ps(_mm_set1_ps(chord_l[2]), rz)),
        );
        let d_lr_l = _mm_fmadd_ps(
            _mm_set1_ps(l0_l[0]),
            rx,
            _mm_fmadd_ps(_mm_set1_ps(l0_l[1]), ry, _mm_mul_ps(_mm_set1_ps(l0_l[2]), rz)),
        );
        let denom_l = _mm_max_ps(_mm_sub_ps(_mm_set1_ps(ch2_l), _mm_mul_ps(d_rc_l, d_rc_l)), eps6);
        let tline_l = _mm_max_ps(
            _mm_mul_ps(
                _mm_fmsub_ps(d_rc_l, _mm_set1_ps(dlc_l), _mm_mul_ps(_mm_set1_ps(ch2_l), d_lr_l)),
                rcp_nr_ps(denom_l),
            ),
            near_v,
        );
        let inv_ch2_l = _mm_set1_ps(1.0 / ch2_l);
        let u_l = _mm_min_ps(
            one,
            _mm_max_ps(zero, _mm_mul_ps(_mm_fmadd_ps(tline_l, d_rc_l, _mm_set1_ps(dlc_l)), inv_ch2_l)),
        );
        let tray_l = _mm_max_ps(_mm_fmsub_ps(u_l, d_rc_l, d_lr_l), near_v);
        let dx_l = _mm_sub_ps(_mm_fmadd_ps(rx, tray_l, _mm_set1_ps(l0_l[0])), _mm_mul_ps(_mm_set1_ps(chord_l[0]), u_l));
        let dy_l = _mm_sub_ps(_mm_fmadd_ps(ry, tray_l, _mm_set1_ps(l0_l[1])), _mm_mul_ps(_mm_set1_ps(chord_l[1]), u_l));
        let dz_l = _mm_sub_ps(_mm_fmadd_ps(rz, tray_l, _mm_set1_ps(l0_l[2])), _mm_mul_ps(_mm_set1_ps(chord_l[2]), u_l));
        let d2_l = _mm_fmadd_ps(dx_l, dx_l, _mm_fmadd_ps(dy_l, dy_l, _mm_mul_ps(dz_l, dz_l)));

        let chord_r = sub3(p3, p_mid);
        let ch2_r = dot3(chord_r, chord_r).max(1e-8);
        let l0_r = sub3(ro, p_mid);
        let dlc_r = dot3(l0_r, chord_r);
        let d_rc_r = _mm_fmadd_ps(
            _mm_set1_ps(chord_r[0]),
            rx,
            _mm_fmadd_ps(_mm_set1_ps(chord_r[1]), ry, _mm_mul_ps(_mm_set1_ps(chord_r[2]), rz)),
        );
        let d_lr_r = _mm_fmadd_ps(
            _mm_set1_ps(l0_r[0]),
            rx,
            _mm_fmadd_ps(_mm_set1_ps(l0_r[1]), ry, _mm_mul_ps(_mm_set1_ps(l0_r[2]), rz)),
        );
        let denom_r = _mm_max_ps(_mm_sub_ps(_mm_set1_ps(ch2_r), _mm_mul_ps(d_rc_r, d_rc_r)), eps6);
        let tline_r = _mm_max_ps(
            _mm_mul_ps(
                _mm_fmsub_ps(d_rc_r, _mm_set1_ps(dlc_r), _mm_mul_ps(_mm_set1_ps(ch2_r), d_lr_r)),
                rcp_nr_ps(denom_r),
            ),
            near_v,
        );
        let inv_ch2_r = _mm_set1_ps(1.0 / ch2_r);
        let u_r = _mm_min_ps(
            one,
            _mm_max_ps(zero, _mm_mul_ps(_mm_fmadd_ps(tline_r, d_rc_r, _mm_set1_ps(dlc_r)), inv_ch2_r)),
        );
        let tray_r = _mm_max_ps(_mm_fmsub_ps(u_r, d_rc_r, d_lr_r), near_v);
        let dx_r = _mm_sub_ps(_mm_fmadd_ps(rx, tray_r, _mm_set1_ps(l0_r[0])), _mm_mul_ps(_mm_set1_ps(chord_r[0]), u_r));
        let dy_r = _mm_sub_ps(_mm_fmadd_ps(ry, tray_r, _mm_set1_ps(l0_r[1])), _mm_mul_ps(_mm_set1_ps(chord_r[1]), u_r));
        let dz_r = _mm_sub_ps(_mm_fmadd_ps(rz, tray_r, _mm_set1_ps(l0_r[2])), _mm_mul_ps(_mm_set1_ps(chord_r[2]), u_r));
        let d2_r = _mm_fmadd_ps(dx_r, dx_r, _mm_fmadd_ps(dy_r, dy_r, _mm_mul_ps(dz_r, dz_r)));

        let pick_l = _mm_cmple_ps(d2_l, d2_r);
        let mut u_4 = _mm_blendv_ps(
            _mm_fmadd_ps(u_r, half, half),
            _mm_mul_ps(u_l, half),
            pick_l,
        );
        let mut t_4 = _mm_blendv_ps(tray_r, tray_l, pick_l);
        let min_d2 = _mm_min_ps(d2_l, d2_r);

        let mut pass = if r_cull2 > 0.0 {
            _mm_cmple_ps(min_d2, _mm_set1_ps(r_cull2))
        } else {
            _mm_cmpeq_ps(zero, zero)
        };
        if r_cull > 0.0 {
            let rc_v = _mm_set1_ps(r_cull);
            let t_lim_v = _mm_loadu_ps(t_lims.as_ptr());
            let r_ok = _mm_and_ps(
                _mm_cmplt_ps(_mm_sub_ps(t_4, rc_v), t_lim_v),
                _mm_cmpgt_ps(_mm_add_ps(t_4, rc_v), near_v),
            );
            pass = _mm_and_ps(pass, r_ok);
        }
        let mut hm = ((_mm_movemask_ps(pass) & 0xF) as u8) & active_mask;
        if hm != 0 && soa.spine_tension[idx] <= 1e-5 {
            out.did_proj = true;
            let p1 = soa.cp1[idx];
            let p2 = soa.cp2[idx];
            let p0x = _mm_set1_ps(p0[0]);
            let p0y = _mm_set1_ps(p0[1]);
            let p0z = _mm_set1_ps(p0[2]);
            let p1x = _mm_set1_ps(p1[0]);
            let p1y = _mm_set1_ps(p1[1]);
            let p1z = _mm_set1_ps(p1[2]);
            let p2x = _mm_set1_ps(p2[0]);
            let p2y = _mm_set1_ps(p2[1]);
            let p2z = _mm_set1_ps(p2[2]);
            let p3x = _mm_set1_ps(p3[0]);
            let p3y = _mm_set1_ps(p3[1]);
            let p3z = _mm_set1_ps(p3[2]);
            let d10x = _mm_sub_ps(p1x, p0x);
            let d10y = _mm_sub_ps(p1y, p0y);
            let d10z = _mm_sub_ps(p1z, p0z);
            let d21x = _mm_sub_ps(p2x, p1x);
            let d21y = _mm_sub_ps(p2y, p1y);
            let d21z = _mm_sub_ps(p2z, p1z);
            let d32x = _mm_sub_ps(p3x, p2x);
            let d32y = _mm_sub_ps(p3y, p2y);
            let d32z = _mm_sub_ps(p3z, p2z);
            let rox = _mm_set1_ps(ro[0]);
            let roy = _mm_set1_ps(ro[1]);
            let roz = _mm_set1_ps(ro[2]);
            let three = _mm_set1_ps(3.0);
            let six = _mm_set1_ps(6.0);
            let eps8 = _mm_set1_ps(1e-8);
            let eps5 = _mm_set1_ps(1e-5);
            let proj_iters = if soa.lathe_r9[idx][2] < 0.012 { 1usize } else { 2usize };

            for _ in 0..proj_iters {
                let om = _mm_sub_ps(one, u_4);
                let om2 = _mm_mul_ps(om, om);
                let u2 = _mm_mul_ps(u_4, u_4);
                let b0 = _mm_mul_ps(om2, om);
                let b1 = _mm_mul_ps(three, _mm_mul_ps(om2, u_4));
                let b2 = _mm_mul_ps(three, _mm_mul_ps(om, u2));
                let b3 = _mm_mul_ps(u2, u_4);
                let w0 = _mm_mul_ps(three, om2);
                let w1 = _mm_mul_ps(six, _mm_mul_ps(om, u_4));
                let w2 = _mm_mul_ps(three, u2);

                let cx = _mm_fmadd_ps(p0x, b0, _mm_fmadd_ps(p1x, b1, _mm_fmadd_ps(p2x, b2, _mm_mul_ps(p3x, b3))));
                let cy = _mm_fmadd_ps(p0y, b0, _mm_fmadd_ps(p1y, b1, _mm_fmadd_ps(p2y, b2, _mm_mul_ps(p3y, b3))));
                let cz = _mm_fmadd_ps(p0z, b0, _mm_fmadd_ps(p1z, b1, _mm_fmadd_ps(p2z, b2, _mm_mul_ps(p3z, b3))));

                let tx = _mm_fmadd_ps(d10x, w0, _mm_fmadd_ps(d21x, w1, _mm_mul_ps(d32x, w2)));
                let ty = _mm_fmadd_ps(d10y, w0, _mm_fmadd_ps(d21y, w1, _mm_mul_ps(d32y, w2)));
                let tz = _mm_fmadd_ps(d10z, w0, _mm_fmadd_ps(d21z, w1, _mm_mul_ps(d32z, w2)));
                let t2 = _mm_fmadd_ps(tx, tx, _mm_fmadd_ps(ty, ty, _mm_mul_ps(tz, tz)));
                let t2_ok = _mm_cmpgt_ps(t2, eps8);
                let inv_tl = rsqrt_nr_ps(_mm_max_ps(t2, eps8));
                let thx = _mm_mul_ps(tx, inv_tl);
                let thy = _mm_mul_ps(ty, inv_tl);
                let thz = _mm_mul_ps(tz, inv_tl);

                let l0x = _mm_sub_ps(rox, cx);
                let l0y = _mm_sub_ps(roy, cy);
                let l0z = _mm_sub_ps(roz, cz);
                let d_rt = _mm_fmadd_ps(rx, thx, _mm_fmadd_ps(ry, thy, _mm_mul_ps(rz, thz)));
                let d_lt = _mm_fmadd_ps(l0x, thx, _mm_fmadd_ps(l0y, thy, _mm_mul_ps(l0z, thz)));
                let d_lr = _mm_fmadd_ps(l0x, rx, _mm_fmadd_ps(l0y, ry, _mm_mul_ps(l0z, rz)));
                let denom = _mm_max_ps(_mm_sub_ps(one, _mm_mul_ps(d_rt, d_rt)), eps5);
                let inv_den = rcp_nr_ps(denom);
                let t_next = _mm_max_ps(_mm_mul_ps(_mm_fmsub_ps(d_rt, d_lt, d_lr), inv_den), near_v);
                let s_tan = _mm_mul_ps(_mm_sub_ps(d_lt, _mm_mul_ps(d_rt, d_lr)), inv_den);
                let u_next = _mm_min_ps(one, _mm_max_ps(zero, _mm_fmadd_ps(s_tan, inv_tl, u_4)));
                t_4 = _mm_blendv_ps(t_4, t_next, t2_ok);
                u_4 = _mm_blendv_ps(u_4, u_next, t2_ok);
            }

            let om = _mm_sub_ps(one, u_4);
            let om2 = _mm_mul_ps(om, om);
            let u2 = _mm_mul_ps(u_4, u_4);
            let b0 = _mm_mul_ps(om2, om);
            let b1 = _mm_mul_ps(three, _mm_mul_ps(om2, u_4));
            let b2 = _mm_mul_ps(three, _mm_mul_ps(om, u2));
            let b3 = _mm_mul_ps(u2, u_4);
            let cx = _mm_fmadd_ps(p0x, b0, _mm_fmadd_ps(p1x, b1, _mm_fmadd_ps(p2x, b2, _mm_mul_ps(p3x, b3))));
            let cy = _mm_fmadd_ps(p0y, b0, _mm_fmadd_ps(p1y, b1, _mm_fmadd_ps(p2y, b2, _mm_mul_ps(p3y, b3))));
            let cz = _mm_fmadd_ps(p0z, b0, _mm_fmadd_ps(p1z, b1, _mm_fmadd_ps(p2z, b2, _mm_mul_ps(p3z, b3))));
            let l0x = _mm_sub_ps(rox, cx);
            let l0y = _mm_sub_ps(roy, cy);
            let l0z = _mm_sub_ps(roz, cz);
            let t_pt = _mm_max_ps(_mm_sub_ps(zero, _mm_fmadd_ps(l0x, rx, _mm_fmadd_ps(l0y, ry, _mm_mul_ps(l0z, rz)))), near_v);
            let px_d = _mm_fmadd_ps(rx, t_pt, l0x);
            let py_d = _mm_fmadd_ps(ry, t_pt, l0y);
            let pz_d = _mm_fmadd_ps(rz, t_pt, l0z);
            let d2_pt = _mm_fmadd_ps(px_d, px_d, _mm_fmadd_ps(py_d, py_d, _mm_mul_ps(pz_d, pz_d)));
            let radii = soa.radii[idx];
            let cs = soa.cross_shape[idx];
            let r_max = radii[0].max(radii[1]).max(radii[2]).max(radii[3])
                * cs[0].abs().max(cs[1].abs()).max(0.15)
                * (1.0 + cs[2].abs() + cs[3].abs())
                * 1.25
                + 0.05;
            pass = _mm_and_ps(pass, _mm_cmple_ps(d2_pt, _mm_set1_ps(r_max * r_max)));
            hm = ((_mm_movemask_ps(pass) & 0xF) as u8) & active_mask;
        }
        out.hit_mask = hm;
        _mm_storeu_ps(out.u.as_mut_ptr(), u_4);
        _mm_storeu_ps(out.t_est.as_mut_ptr(), t_4);
        out
    }
}

/// Evaluates dual chord-half closest-approach seeds + radial cull simultaneously across 4 rays for `SweptTube`.
#[inline]
pub fn eval_swept_tube_4wide_seed(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    t_lims: &[f32; 4],
    active_mask: u8,
    soa: &HfTSplineSoA,
    idx: usize,
) -> SweptTubeSeed4Out {
    let mut out = SweptTubeSeed4Out {
        hit_mask: 0,
        did_proj: false,
        u: [0.0; 4],
        t_est: [0.0; 4],
    };
    if active_mask == 0 {
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            return unsafe { eval_swept_tube_4wide_seed_avx2(ro, rds, t_lims, active_mask, soa, idx) };
        }
    }
    let p0 = soa.cp0[idx];
    let p_mid = soa.anchors[idx][2];
    let p3 = soa.cp3[idx];
    let r_cull2 = soa.lathe_r9[idx][0];
    let r_cull = soa.lathe_r9[idx][1];
    {
        let closest = |rd: [f32; 3], a: [f32; 3], b: [f32; 3]| -> (f32, f32, f32) {
            let ch = sub3(b, a);
            let ch2 = dot3(ch, ch).max(1e-8);
            let l0 = sub3(ro, a);
            let d_rc = dot3(rd, ch);
            let d_lc = dot3(l0, ch);
            let d_lr = dot3(l0, rd);
            let denom = (ch2 - d_rc * d_rc).max(1e-6);
            let t_line = ((d_rc * d_lc - ch2 * d_lr) / denom).max(NEAR_CLIP);
            let u = ((d_lc + t_line * d_rc) / ch2).clamp(0.0, 1.0);
            let t_ray = (u * d_rc - d_lr).max(NEAR_CLIP);
            let dx = l0[0] + rd[0] * t_ray - ch[0] * u;
            let dy = l0[1] + rd[1] * t_ray - ch[1] * u;
            let dz = l0[2] + rd[2] * t_ray - ch[2] * u;
            (u, t_ray, dx * dx + dy * dy + dz * dz)
        };
        for lane in 0..4usize {
            if (active_mask & (1u8 << lane)) == 0 {
                continue;
            }
            let (ul, tl, d2l) = closest(rds[lane], p0, p_mid);
            let (ur, tr, d2r) = closest(rds[lane], p_mid, p3);
            let (u, t_est, min_d2) = if d2l <= d2r {
                (ul * 0.5, tl, d2l)
            } else {
                (0.5 + ur * 0.5, tr, d2r)
            };
            if r_cull2 > 0.0 && min_d2 > r_cull2 {
                continue;
            }
            if r_cull > 0.0 && (t_est - r_cull >= t_lims[lane] || t_est + r_cull <= NEAR_CLIP) {
                continue;
            }
            out.hit_mask |= 1u8 << lane;
            out.u[lane] = u;
            out.t_est[lane] = t_est;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_surface_sheet_4wide_planar_avx2(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    t_lims: &[f32; 4],
    active_mask: u8,
    p0: [f32; 3],
    e10: [f32; 3],
    e01: [f32; 3],
    n_base: [f32; 3],
    num: f32,
    e10_2: f32,
    e01_2: f32,
    e10_01: f32,
    inv_det: f32,
) -> SheetPlanar4Out {
    use std::arch::x86_64::*;
    let mut out = SheetPlanar4Out {
        hit_mask: 0,
        t0: [0.0; 4],
        u: [0.0; 4],
        v: [0.0; 4],
        den: [0.0; 4],
    };
    {

        let rx = _mm_set_ps(rds[3][0], rds[2][0], rds[1][0], rds[0][0]);
        let ry = _mm_set_ps(rds[3][1], rds[2][1], rds[1][1], rds[0][1]);
        let rz = _mm_set_ps(rds[3][2], rds[2][2], rds[1][2], rds[0][2]);
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let near_v = _mm_set1_ps(NEAR_CLIP);
        let eps4 = _mm_set1_ps(1e-4);
        let uv_lo = _mm_set1_ps(-1e-4);
        let uv_hi = _mm_set1_ps(1.0 + 1e-4);
        let sign_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFFu32 as i32));

        let den4 = _mm_fmadd_ps(
            _mm_set1_ps(n_base[0]),
            rx,
            _mm_fmadd_ps(_mm_set1_ps(n_base[1]), ry, _mm_mul_ps(_mm_set1_ps(n_base[2]), rz)),
        );
        let den_ok = _mm_cmpge_ps(_mm_and_ps(den4, sign_abs_mask), eps4);
        let t_pl4 = _mm_div_ps(_mm_set1_ps(num), _mm_blendv_ps(one, den4, den_ok));
        let t_lim_v = _mm_loadu_ps(t_lims.as_ptr());
        let valid_t = _mm_and_ps(
            den_ok,
            _mm_and_ps(_mm_cmpgt_ps(t_pl4, near_v), _mm_cmplt_ps(t_pl4, t_lim_v)),
        );
        if (_mm_movemask_ps(valid_t) & (active_mask as i32)) == 0 {
            return out;
        }

        let rel_x4 = _mm_fmadd_ps(rx, t_pl4, _mm_set1_ps(ro[0] - p0[0]));
        let rel_y4 = _mm_fmadd_ps(ry, t_pl4, _mm_set1_ps(ro[1] - p0[1]));
        let rel_z4 = _mm_fmadd_ps(rz, t_pl4, _mm_set1_ps(ro[2] - p0[2]));
        let d_u4 = _mm_fmadd_ps(
            rel_x4,
            _mm_set1_ps(e10[0]),
            _mm_fmadd_ps(rel_y4, _mm_set1_ps(e10[1]), _mm_mul_ps(rel_z4, _mm_set1_ps(e10[2]))),
        );
        let d_v4 = _mm_fmadd_ps(
            rel_x4,
            _mm_set1_ps(e01[0]),
            _mm_fmadd_ps(rel_y4, _mm_set1_ps(e01[1]), _mm_mul_ps(rel_z4, _mm_set1_ps(e01[2]))),
        );
        let inv_det_v = _mm_set1_ps(inv_det);
        let uc4 = _mm_mul_ps(
            _mm_fmsub_ps(d_u4, _mm_set1_ps(e01_2), _mm_mul_ps(d_v4, _mm_set1_ps(e10_01))),
            inv_det_v,
        );
        let vc4 = _mm_mul_ps(
            _mm_fmsub_ps(_mm_set1_ps(e10_2), d_v4, _mm_mul_ps(_mm_set1_ps(e10_01), d_u4)),
            inv_det_v,
        );
        let in_uv = _mm_and_ps(
            _mm_and_ps(_mm_cmpge_ps(uc4, uv_lo), _mm_cmple_ps(uc4, uv_hi)),
            _mm_and_ps(_mm_cmpge_ps(vc4, uv_lo), _mm_cmple_ps(vc4, uv_hi)),
        );
        let pass = _mm_and_ps(valid_t, in_uv);
        out.hit_mask = ((_mm_movemask_ps(pass) & 0xF) as u8) & active_mask;
        if out.hit_mask != 0 {
            let u_cl = _mm_min_ps(one, _mm_max_ps(zero, uc4));
            let v_cl = _mm_min_ps(one, _mm_max_ps(zero, vc4));
            _mm_storeu_ps(out.t0.as_mut_ptr(), t_pl4);
            _mm_storeu_ps(out.u.as_mut_ptr(), u_cl);
            _mm_storeu_ps(out.v.as_mut_ptr(), v_cl);
            _mm_storeu_ps(out.den.as_mut_ptr(), den4);
        }
        return out;
    }
}

/// Evaluates up to 4 rays simultaneously against a planar `SurfaceSheet` (`lathe_r9[idx][0] < 1e-6`).
#[inline]
pub fn eval_surface_sheet_4wide_planar(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    t_lims: &[f32; 4],
    active_mask: u8,
    soa: &HfTSplineSoA,
    idx: usize,
) -> SheetPlanar4Out {
    let mut out = SheetPlanar4Out {
        hit_mask: 0,
        t0: [0.0; 4],
        u: [0.0; 4],
        v: [0.0; 4],
        den: [0.0; 4],
    };
    let sheet_p = soa.lathe_r9[idx];
    let inv_det = sheet_p[4];
    if active_mask == 0 || inv_det == 0.0 {
        return out;
    }
    let p0 = soa.cp0[idx];
    let p1 = soa.cp1[idx];
    let p2 = soa.cp2[idx];
    let e10 = sub3(p1, p0);
    let e01 = sub3(p2, p0);
    let n_base = soa.ax_y[idx];
    let num = dot3(sub3(p0, ro), n_base);
    let e10_2 = sheet_p[1];
    let e01_2 = sheet_p[2];
    let e10_01 = sheet_p[3];

    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            return unsafe {
                eval_surface_sheet_4wide_planar_avx2(
                    ro, rds, t_lims, active_mask, p0, e10, e01, n_base, num, e10_2, e01_2, e10_01, inv_det,
                )
            };
        }
    }
    {
        for lane in 0..4usize {
            if (active_mask & (1u8 << lane)) == 0 {
                continue;
            }
            let rd = rds[lane];
            let den = dot3(rd, n_base);
            if den.abs() < 1e-4 {
                continue;
            }
            let t_pl = num / den;
            if t_pl <= NEAR_CLIP || t_pl >= t_lims[lane] {
                continue;
            }
            let rel = [
                ro[0] + rd[0] * t_pl - p0[0],
                ro[1] + rd[1] * t_pl - p0[1],
                ro[2] + rd[2] * t_pl - p0[2],
            ];
            let d_u = dot3(rel, e10);
            let d_v = dot3(rel, e01);
            let uc = (d_u * e01_2 - d_v * e10_01) * inv_det;
            let vc = (e10_2 * d_v - e10_01 * d_u) * inv_det;
            if uc < -1e-4 || uc > 1.0 + 1e-4 || vc < -1e-4 || vc > 1.0 + 1e-4 {
                continue;
            }
            out.hit_mask |= 1u8 << lane;
            out.t0[lane] = t_pl;
            out.u[lane] = uc.clamp(0.0, 1.0);
            out.v[lane] = vc.clamp(0.0, 1.0);
            out.den[lane] = den;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cull_tspline_bounds_4wide_avx2(
    ocx: f32,
    ocy: f32,
    ocz: f32,
    cq: f32,
    rds: &[[f32; 3]; 4],
    max_ts: &[f32; 4],
) -> u8 {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let rx = _mm_set_ps(rds[3][0], rds[2][0], rds[1][0], rds[0][0]);
    let ry = _mm_set_ps(rds[3][1], rds[2][1], rds[1][1], rds[0][1]);
    let rz = _mm_set_ps(rds[3][2], rds[2][2], rds[1][2], rds[0][2]);
    let b = _mm_fmadd_ps(
        _mm_set1_ps(ocx),
        rx,
        _mm_fmadd_ps(_mm_set1_ps(ocy), ry, _mm_mul_ps(_mm_set1_ps(ocz), rz)),
    );
    let disc = _mm_sub_ps(_mm_mul_ps(b, b), _mm_set1_ps(cq));
    let ge_zero = _mm_cmpge_ps(disc, zero);
    let sq = _mm_sqrt_ps(_mm_max_ps(disc, zero));
    let neg_b = _mm_sub_ps(zero, b);
    let t0 = _mm_sub_ps(neg_b, sq);
    let t1 = _mm_add_ps(neg_b, sq);
    let mt = _mm_loadu_ps(max_ts.as_ptr());
    let valid = _mm_and_ps(
        ge_zero,
        _mm_and_ps(_mm_cmplt_ps(t0, mt), _mm_cmpgt_ps(t1, _mm_set1_ps(NEAR_CLIP))),
    );
    (_mm_movemask_ps(valid) & 0xF) as u8
}

/// 4-wide bounding-sphere packet culler across 4 rays (`mask` bits `0..3`).
/// Uses runtime-dispatched AVX2/FMA 128-bit packed `f32x4` intrinsics when supported.
#[inline(always)]
pub fn cull_tspline_bounds_4wide(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    max_ts: &[f32; 4],
    soa: &HfTSplineSoA,
    idx: usize,
) -> u8 {
    let ocx = ro[0] - soa.bound_x[idx];
    let ocy = ro[1] - soa.bound_y[idx];
    let ocz = ro[2] - soa.bound_z[idx];
    let br = soa.bound_r[idx];
    let cq = ocx * ocx + ocy * ocy + ocz * ocz - br * br;

    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            return unsafe { cull_tspline_bounds_4wide_avx2(ocx, ocy, ocz, cq, rds, max_ts) };
        }
    }
    let mut mask = 0u8;
    for lane in 0..4usize {
        let r = rds[lane];
        let b = ocx * r[0] + ocy * r[1] + ocz * r[2];
        let disc = b * b - cq;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            if (-b - sq) < max_ts[lane] && (-b + sq) > NEAR_CLIP {
                mask |= 1u8 << lane;
            }
        }
    }
    mask
}

// ============================================================================
// 8-Wide AVX2+FMA (__m256) Ray-Packet Solvers for Primary/Shadow Coherent Packets
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct SheetPlanar8Out {
    pub hit_mask: u8,
    pub t0: [f32; 8],
    pub u: [f32; 8],
    pub v: [f32; 8],
    pub den: [f32; 8],
}

#[derive(Clone, Copy, Debug)]
pub struct LathePacket8Out {
    pub hit_mask: u8,
    pub best_t: [f32; 8],
    pub best_v: [f32; 8],
    pub is_cap: [u8; 8],
    pub cap_y_dir: [f32; 8],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cull_tspline_bounds_8wide_avx2(
    oc_cq: [f32; 4],
    rds: &[[f32; 3]; 8],
    max_ts: &[f32; 8],
    active_mask: u8,
) -> u8 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let rx = _mm256_set_ps(
        rds[7][0], rds[6][0], rds[5][0], rds[4][0],
        rds[3][0], rds[2][0], rds[1][0], rds[0][0],
    );
    let ry = _mm256_set_ps(
        rds[7][1], rds[6][1], rds[5][1], rds[4][1],
        rds[3][1], rds[2][1], rds[1][1], rds[0][1],
    );
    let rz = _mm256_set_ps(
        rds[7][2], rds[6][2], rds[5][2], rds[4][2],
        rds[3][2], rds[2][2], rds[1][2], rds[0][2],
    );
    let b = _mm256_fmadd_ps(
        _mm256_set1_ps(oc_cq[0]),
        rx,
        _mm256_fmadd_ps(
            _mm256_set1_ps(oc_cq[1]),
            ry,
            _mm256_mul_ps(_mm256_set1_ps(oc_cq[2]), rz),
        ),
    );
    let disc = _mm256_sub_ps(_mm256_mul_ps(b, b), _mm256_set1_ps(oc_cq[3]));
    let ge_zero = _mm256_cmp_ps(disc, zero, _CMP_GE_OQ);
    let sq = _mm256_sqrt_ps(_mm256_max_ps(disc, zero));
    let neg_b = _mm256_sub_ps(zero, b);
    let t0 = _mm256_sub_ps(neg_b, sq);
    let t1 = _mm256_add_ps(neg_b, sq);
    let mt = _mm256_loadu_ps(max_ts.as_ptr());
    let valid = _mm256_and_ps(
        ge_zero,
        _mm256_and_ps(
            _mm256_cmp_ps(t0, mt, _CMP_LT_OQ),
            _mm256_cmp_ps(t1, _mm256_set1_ps(NEAR_CLIP), _CMP_GT_OQ),
        ),
    );
    ((_mm256_movemask_ps(valid) & 0xFF) as u8) & active_mask
}

/// 8-wide (`__m256` AVX2+FMA) bounding-sphere ray-packet culler using packed `oc_cq = [ocx, ocy, ocz, cq]`.
#[inline(always)]
pub fn cull_tspline_bounds_8wide(
    oc_cq: [f32; 4],
    rds: &[[f32; 3]; 8],
    max_ts: &[f32; 8],
    active_mask: u8,
) -> u8 {
    if active_mask == 0 {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            return unsafe { cull_tspline_bounds_8wide_avx2(oc_cq, rds, max_ts, active_mask) };
        }
    }
    let [ocx, ocy, ocz, cq] = oc_cq;
    let mut mask = 0u8;
    for lane in 0..8usize {
        if (active_mask & (1u8 << lane)) == 0 {
            continue;
        }
        let r = rds[lane];
        let b = ocx * r[0] + ocy * r[1] + ocz * r[2];
        let disc = b * b - cq;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            if (-b - sq) < max_ts[lane] && (-b + sq) > NEAR_CLIP {
                mask |= 1u8 << lane;
            }
        }
    }
    mask
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_sheet_planar_8wide_avx2(
    ro: [f32; 3],
    rds: &[[f32; 3]; 8],
    t_lims: &[f32; 8],
    active_mask: u8,
    p0: [f32; 3],
    e10: [f32; 3],
    e01: [f32; 3],
    n_base: [f32; 3],
    num: f32,
    e10_2: f32,
    e01_2: f32,
    e10_01: f32,
    inv_det: f32,
) -> SheetPlanar8Out {
    use std::arch::x86_64::*;
    let mut out = SheetPlanar8Out {
        hit_mask: 0,
        t0: [0.0; 8],
        u: [0.0; 8],
        v: [0.0; 8],
        den: [0.0; 8],
    };
    let rx = _mm256_set_ps(
        rds[7][0], rds[6][0], rds[5][0], rds[4][0],
        rds[3][0], rds[2][0], rds[1][0], rds[0][0],
    );
    let ry = _mm256_set_ps(
        rds[7][1], rds[6][1], rds[5][1], rds[4][1],
        rds[3][1], rds[2][1], rds[1][1], rds[0][1],
    );
    let rz = _mm256_set_ps(
        rds[7][2], rds[6][2], rds[5][2], rds[4][2],
        rds[3][2], rds[2][2], rds[1][2], rds[0][2],
    );
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let near_v = _mm256_set1_ps(NEAR_CLIP);
    let eps8 = _mm256_set1_ps(1e-4);
    let uv_lo = _mm256_set1_ps(-1e-4);
    let uv_hi = _mm256_set1_ps(1.0 + 1e-4);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));

    let den8 = _mm256_fmadd_ps(
        _mm256_set1_ps(n_base[0]),
        rx,
        _mm256_fmadd_ps(_mm256_set1_ps(n_base[1]), ry, _mm256_mul_ps(_mm256_set1_ps(n_base[2]), rz)),
    );
    let den_ok = _mm256_cmp_ps(_mm256_and_ps(den8, abs_mask), eps8, _CMP_GE_OQ);
    let t_pl8 = _mm256_div_ps(_mm256_set1_ps(num), _mm256_blendv_ps(one, den8, den_ok));
    let t_lim_v = _mm256_loadu_ps(t_lims.as_ptr());
    let valid_t = _mm256_and_ps(
        den_ok,
        _mm256_and_ps(
            _mm256_cmp_ps(t_pl8, near_v, _CMP_GT_OQ),
            _mm256_cmp_ps(t_pl8, t_lim_v, _CMP_LT_OQ),
        ),
    );
    if (_mm256_movemask_ps(valid_t) & (active_mask as i32)) == 0 {
        return out;
    }
    let rel_x8 = _mm256_fmadd_ps(rx, t_pl8, _mm256_set1_ps(ro[0] - p0[0]));
    let rel_y8 = _mm256_fmadd_ps(ry, t_pl8, _mm256_set1_ps(ro[1] - p0[1]));
    let rel_z8 = _mm256_fmadd_ps(rz, t_pl8, _mm256_set1_ps(ro[2] - p0[2]));
    let d_u8 = _mm256_fmadd_ps(
        rel_x8,
        _mm256_set1_ps(e10[0]),
        _mm256_fmadd_ps(rel_y8, _mm256_set1_ps(e10[1]), _mm256_mul_ps(rel_z8, _mm256_set1_ps(e10[2]))),
    );
    let d_v8 = _mm256_fmadd_ps(
        rel_x8,
        _mm256_set1_ps(e01[0]),
        _mm256_fmadd_ps(rel_y8, _mm256_set1_ps(e01[1]), _mm256_mul_ps(rel_z8, _mm256_set1_ps(e01[2]))),
    );
    let inv_det_v = _mm256_set1_ps(inv_det);
    let uc8 = _mm256_mul_ps(
        _mm256_fmsub_ps(d_u8, _mm256_set1_ps(e01_2), _mm256_mul_ps(d_v8, _mm256_set1_ps(e10_01))),
        inv_det_v,
    );
    let vc8 = _mm256_mul_ps(
        _mm256_fmsub_ps(_mm256_set1_ps(e10_2), d_v8, _mm256_mul_ps(_mm256_set1_ps(e10_01), d_u8)),
        inv_det_v,
    );
    let in_uv = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(uc8, uv_lo, _CMP_GE_OQ), _mm256_cmp_ps(uc8, uv_hi, _CMP_LE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(vc8, uv_lo, _CMP_GE_OQ), _mm256_cmp_ps(vc8, uv_hi, _CMP_LE_OQ)),
    );
    let pass = _mm256_and_ps(valid_t, in_uv);
    out.hit_mask = ((_mm256_movemask_ps(pass) & 0xFF) as u8) & active_mask;
    if out.hit_mask != 0 {
        let u_cl = _mm256_min_ps(one, _mm256_max_ps(zero, uc8));
        let v_cl = _mm256_min_ps(one, _mm256_max_ps(zero, vc8));
        _mm256_storeu_ps(out.t0.as_mut_ptr(), t_pl8);
        _mm256_storeu_ps(out.u.as_mut_ptr(), u_cl);
        _mm256_storeu_ps(out.v.as_mut_ptr(), v_cl);
        _mm256_storeu_ps(out.den.as_mut_ptr(), den8);
    }
    out
}

/// Evaluates up to 8 rays simultaneously against a planar `SurfaceSheet` using runtime-dispatched AVX2 `__m256`.
#[inline]
pub fn eval_sheet_planar_8wide(
    ro: [f32; 3],
    rds: &[[f32; 3]; 8],
    t_lims: &[f32; 8],
    active_mask: u8,
    soa: &HfTSplineSoA,
    idx: usize,
) -> SheetPlanar8Out {
    let mut out = SheetPlanar8Out {
        hit_mask: 0,
        t0: [0.0; 8],
        u: [0.0; 8],
        v: [0.0; 8],
        den: [0.0; 8],
    };
    let sheet_p = soa.lathe_r9[idx];
    let inv_det = sheet_p[4];
    if active_mask == 0 || inv_det == 0.0 {
        return out;
    }
    let p0 = soa.cp0[idx];
    let p1 = soa.cp1[idx];
    let p2 = soa.cp2[idx];
    let e10 = sub3(p1, p0);
    let e01 = sub3(p2, p0);
    let n_base = soa.ax_y[idx];
    let num = dot3(sub3(p0, ro), n_base);
    let e10_2 = sheet_p[1];
    let e01_2 = sheet_p[2];
    let e10_01 = sheet_p[3];

    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            return unsafe {
                eval_sheet_planar_8wide_avx2(
                    ro, rds, t_lims, active_mask, p0, e10, e01, n_base, num, e10_2, e01_2, e10_01, inv_det,
                )
            };
        }
    }
    let lo_rds = [rds[0], rds[1], rds[2], rds[3]];
    let hi_rds = [rds[4], rds[5], rds[6], rds[7]];
    let lo_lim = [t_lims[0], t_lims[1], t_lims[2], t_lims[3]];
    let hi_lim = [t_lims[4], t_lims[5], t_lims[6], t_lims[7]];
    let lo = eval_surface_sheet_4wide_planar(ro, &lo_rds, &lo_lim, active_mask & 0xF, soa, idx);
    let hi = eval_surface_sheet_4wide_planar(ro, &hi_rds, &hi_lim, (active_mask >> 4) & 0xF, soa, idx);
    out.hit_mask = lo.hit_mask | (hi.hit_mask << 4);
    out.t0[..4].copy_from_slice(&lo.t0);
    out.t0[4..].copy_from_slice(&hi.t0);
    out.u[..4].copy_from_slice(&lo.u);
    out.u[4..].copy_from_slice(&hi.u);
    out.v[..4].copy_from_slice(&lo.v);
    out.v[4..].copy_from_slice(&hi.v);
    out.den[..4].copy_from_slice(&lo.den);
    out.den[4..].copy_from_slice(&hi.den);
    out
}

/// Evaluates up to 8 rays simultaneously against a `RevolutionLathe` with 8-wide AVX2 bounding clip.
#[inline]
pub fn eval_lathe_8wide(
    ro: [f32; 3],
    rds: &[[f32; 3]; 8],
    t_lims: &[f32; 8],
    active_mask: u8,
    soa: &HfTSplineSoA,
    idx: usize,
) -> LathePacket8Out {
    let mut out = LathePacket8Out {
        hit_mask: 0,
        best_t: *t_lims,
        best_v: [0.5; 8],
        is_cap: [0; 8],
        cap_y_dir: [1.0; 8],
    };
    let ocx = ro[0] - soa.bound_x[idx];
    let ocy = ro[1] - soa.bound_y[idx];
    let ocz = ro[2] - soa.bound_z[idx];
    let br = soa.bound_r[idx] + 0.02;
    let cq = ocx * ocx + ocy * ocy + ocz * ocz - br * br;
    let mask8 = cull_tspline_bounds_8wide([ocx, ocy, ocz, cq], rds, t_lims, active_mask);
    if mask8 == 0 {
        return out;
    }
    if (mask8 & 0x0F) != 0 {
        let lo_rds = [rds[0], rds[1], rds[2], rds[3]];
        let lo_lim = [t_lims[0], t_lims[1], t_lims[2], t_lims[3]];
        let lo = eval_lathe_4wide(ro, &lo_rds, &lo_lim, mask8 & 0x0F, soa, idx);
        out.hit_mask |= lo.hit_mask;
        out.best_t[..4].copy_from_slice(&lo.best_t);
        out.best_v[..4].copy_from_slice(&lo.best_v);
        out.is_cap[..4].copy_from_slice(&lo.is_cap);
        out.cap_y_dir[..4].copy_from_slice(&lo.cap_y_dir);
    }
    if (mask8 >> 4) != 0 {
        let hi_rds = [rds[4], rds[5], rds[6], rds[7]];
        let hi_lim = [t_lims[4], t_lims[5], t_lims[6], t_lims[7]];
        let hi = eval_lathe_4wide(ro, &hi_rds, &hi_lim, mask8 >> 4, soa, idx);
        out.hit_mask |= hi.hit_mask << 4;
        out.best_t[4..].copy_from_slice(&hi.best_t);
        out.best_v[4..].copy_from_slice(&hi.best_v);
        out.is_cap[4..].copy_from_slice(&hi.is_cap);
        out.cap_y_dir[4..].copy_from_slice(&hi.cap_y_dir);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecstatica_core::FAR_VIEW_DIST;
    use crate::ecstatica_models::{ModelKind, ModelSceneState};
    use crate::hf_tspline_analytic::{
        intersect_revolution_lathe_analytic, intersect_surface_sheet_analytic,
        intersect_swept_tube_analytic,
    };
    use crate::hf_tspline_core::TSplinePatchKind;

    #[test]
    fn test_tspline_simd4_exact_scalar_parity() {
        let mut st = ModelSceneState::new(0, 0);
        let mut checked_lathe = 0usize;
        let mut checked_tube = 0usize;
        let mut checked_sheet = 0usize;

        for kind in [
            ModelKind::MaleUpperBody,
            ModelKind::OrganicFractalTree,
            ModelKind::SteamingTeapot,
        ] {
            st.switch_model(kind);
            st.time = 0.05;
            st.step(0.0);
            let cam = st.camera_frame(1280, 720);
            let ro = cam.eye;
            let t_lims = [FAR_VIEW_DIST; 4];

            let mut idx_lathe = None;
            let mut idx_tube = None;
            let mut idx_sheet = None;
            for pidx in 0..st.tsplines.count {
                match st.tsplines.kind[pidx] {
                    TSplinePatchKind::RevolutionLathe if idx_lathe.is_none() => idx_lathe = Some(pidx),
                    TSplinePatchKind::SweptTube if idx_tube.is_none() => idx_tube = Some(pidx),
                    TSplinePatchKind::SurfaceSheet if idx_sheet.is_none() && st.tsplines.lathe_r9[pidx][0] < 1e-6 => {
                        idx_sheet = Some(pidx)
                    }
                    _ => {}
                }
            }

            if let Some(pidx) = idx_lathe {
                let bc = st.tsplines.bound_c[pidx];
                let mut rds = [[0.0_f32; 3]; 4];
                for lane in 0..4usize {
                    let dx = (lane as f32 - 1.5) * 0.06;
                    let v = [bc[0] + dx - ro[0], bc[1] - ro[1], bc[2] - ro[2]];
                    let len = dot3(v, v).sqrt().max(1e-5);
                    rds[lane] = [v[0] / len, v[1] / len, v[2] / len];
                }
                let pkt = eval_lathe_4wide(ro, &rds, &t_lims, 0xF, &st.tsplines, pidx);
                let pkt_sc = eval_lathe_4wide_scalar(ro, &rds, &t_lims, 0xF, &st.tsplines, pidx);
                assert_eq!(pkt.hit_mask, pkt_sc.hit_mask, "lathe mask mismatch");
                for lane in 0..4usize {
                    if (pkt.hit_mask & (1u8 << lane)) != 0 {
                        assert!((pkt.best_t[lane] - pkt_sc.best_t[lane]).abs() < 2e-4);
                    }
                    let sc = intersect_revolution_lathe_analytic(ro, rds[lane], FAR_VIEW_DIST, &st.tsplines, pidx);
                    if sc.is_some() {
                        assert_ne!(pkt.hit_mask & (1u8 << lane), 0, "lathe packet missed scalar hit at lane={}", lane);
                    }
                }
                checked_lathe += 1;
            }

            if let Some(pidx) = idx_tube {
                let bc = st.tsplines.bound_c[pidx];
                let mut rds = [[0.0_f32; 3]; 4];
                for lane in 0..4usize {
                    let dy = (lane as f32 - 1.5) * 0.05;
                    let v = [bc[0] - ro[0], bc[1] + dy - ro[1], bc[2] - ro[2]];
                    let len = dot3(v, v).sqrt().max(1e-5);
                    rds[lane] = [v[0] / len, v[1] / len, v[2] / len];
                }
                let seed4 = eval_swept_tube_4wide_seed(ro, &rds, &t_lims, 0xF, &st.tsplines, pidx);
                for lane in 0..4usize {
                    let sc = intersect_swept_tube_analytic(ro, rds[lane], FAR_VIEW_DIST, &st.tsplines, pidx);
                    if sc.is_some() {
                        assert_ne!(seed4.hit_mask & (1u8 << lane), 0, "tube seed4 culled valid hit at lane={}", lane);
                    }
                }
                checked_tube += 1;
            }

            if let Some(pidx) = idx_sheet {
                let bc = st.tsplines.bound_c[pidx];
                let mut rds = [[0.0_f32; 3]; 4];
                for lane in 0..4usize {
                    let dx = (lane as f32 - 1.5) * 0.04;
                    let v = [bc[0] + dx - ro[0], bc[1] - ro[1], bc[2] - ro[2]];
                    let len = dot3(v, v).sqrt().max(1e-5);
                    rds[lane] = [v[0] / len, v[1] / len, v[2] / len];
                }
                let sh4 = eval_surface_sheet_4wide_planar(ro, &rds, &t_lims, 0xF, &st.tsplines, pidx);
                for lane in 0..4usize {
                    let sc = intersect_surface_sheet_analytic(ro, rds[lane], FAR_VIEW_DIST, &st.tsplines, pidx);
                    if let Some(hit) = sc {
                        assert_ne!(sh4.hit_mask & (1u8 << lane), 0, "planar sheet missed at lane={}", lane);
                        let _ = hit.t;
                    }
                }
                checked_sheet += 1;
            }
        }
        assert!(checked_lathe >= 2 && checked_tube >= 1 && checked_sheet >= 1);
    }

    #[test]
    fn test_tspline_8wide_avx2_matches_4wide_parity() {
        let mut st = ModelSceneState::new(0, 0);
        let mut tested = 0usize;
        for kind in [
            ModelKind::MaleUpperBody,
            ModelKind::OrganicFractalTree,
            ModelKind::SteamingTeapot,
        ] {
            st.switch_model(kind);
            st.time = 0.05;
            st.step(0.0);
            let ro = st.camera_frame(1280, 720).eye;
            let t8 = [FAR_VIEW_DIST; 8];
            let t4 = [FAR_VIEW_DIST; 4];

            if let Some(pidx) = (0..st.tsplines.count)
                .find(|&i| st.tsplines.kind[i] == TSplinePatchKind::RevolutionLathe)
            {
                let bc = st.tsplines.bound_c[pidx];
                let mut rds8 = [[0.0_f32; 3]; 8];
                for lane in 0..8usize {
                    let dx = (lane as f32 - 3.5) * 0.04;
                    let v = [bc[0] + dx - ro[0], bc[1] - ro[1], bc[2] - ro[2]];
                    let len = dot3(v, v).sqrt().max(1e-5);
                    rds8[lane] = [v[0] / len, v[1] / len, v[2] / len];
                }
                let ocx = ro[0] - st.tsplines.bound_x[pidx];
                let ocy = ro[1] - st.tsplines.bound_y[pidx];
                let ocz = ro[2] - st.tsplines.bound_z[pidx];
                let br = st.tsplines.bound_r[pidx];
                let cq = ocx * ocx + ocy * ocy + ocz * ocz - br * br;
                let c8 = cull_tspline_bounds_8wide([ocx, ocy, ocz, cq], &rds8, &t8, 0xFF);
                let c4_lo = cull_tspline_bounds_4wide(ro, &[rds8[0], rds8[1], rds8[2], rds8[3]], &t4, &st.tsplines, pidx);
                let c4_hi = cull_tspline_bounds_4wide(ro, &[rds8[4], rds8[5], rds8[6], rds8[7]], &t4, &st.tsplines, pidx);
                assert_eq!(c8, c4_lo | (c4_hi << 4));

                let l8 = eval_lathe_8wide(ro, &rds8, &t8, 0xFF, &st.tsplines, pidx);
                let l4_lo = eval_lathe_4wide(ro, &[rds8[0], rds8[1], rds8[2], rds8[3]], &t4, 0xF, &st.tsplines, pidx);
                let l4_hi = eval_lathe_4wide(ro, &[rds8[4], rds8[5], rds8[6], rds8[7]], &t4, 0xF, &st.tsplines, pidx);
                assert_eq!(l8.hit_mask, l4_lo.hit_mask | (l4_hi.hit_mask << 4));
                for lane in 0..4usize {
                    if (l4_lo.hit_mask & (1 << lane)) != 0 {
                        assert!((l8.best_t[lane] - l4_lo.best_t[lane]).abs() <= 1e-4);
                    }
                    if (l4_hi.hit_mask & (1 << lane)) != 0 {
                        assert!((l8.best_t[lane + 4] - l4_hi.best_t[lane]).abs() <= 1e-4);
                    }
                }
                tested += 1;
            }
            if let Some(pidx) = (0..st.tsplines.count)
                .find(|&i| st.tsplines.kind[i] == TSplinePatchKind::SurfaceSheet && st.tsplines.lathe_r9[i][0] < 1e-6)
            {
                let bc = st.tsplines.bound_c[pidx];
                let mut rds8 = [[0.0_f32; 3]; 8];
                for lane in 0..8usize {
                    let dx = (lane as f32 - 3.5) * 0.03;
                    let v = [bc[0] + dx - ro[0], bc[1] - ro[1], bc[2] - ro[2]];
                    let len = dot3(v, v).sqrt().max(1e-5);
                    rds8[lane] = [v[0] / len, v[1] / len, v[2] / len];
                }
                let s8 = eval_sheet_planar_8wide(ro, &rds8, &t8, 0xFF, &st.tsplines, pidx);
                let s4_lo = eval_surface_sheet_4wide_planar(ro, &[rds8[0], rds8[1], rds8[2], rds8[3]], &t4, 0xF, &st.tsplines, pidx);
                let s4_hi = eval_surface_sheet_4wide_planar(ro, &[rds8[4], rds8[5], rds8[6], rds8[7]], &t4, 0xF, &st.tsplines, pidx);
                assert_eq!(s8.hit_mask, s4_lo.hit_mask | (s4_hi.hit_mask << 4));
                for lane in 0..4usize {
                    if (s4_lo.hit_mask & (1 << lane)) != 0 {
                        assert!((s8.t0[lane] - s4_lo.t0[lane]).abs() <= 1e-4);
                    }
                    if (s4_hi.hit_mask & (1 << lane)) != 0 {
                        assert!((s8.t0[lane + 4] - s4_hi.t0[lane]).abs() <= 1e-4);
                    }
                }
                tested += 1;
            }
        }
        assert!(tested >= 3);
    }
}
