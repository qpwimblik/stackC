//! Closed-Form Analytic Tile-Binned Hyper-Focal T-Spline Engine (`HfTSplineAnalytic`).
//!
//! Generalizes Ecstatica's 1994 screen-space analytic projection trick to modern
//! multi-core **Hyper-Focal T-Spline Surfaces** with:
//! - **Zero triangles (`tris = 0`)**
//! - **Zero ellipsoids (`ellips = 0`)**
//! - **Zero ray marching (`march_steps = 0`)**
//!
//! Supported analytic C2 Hyper-Focal T-Spline primitives:
//! 1. `SweptTube`: Cubic rational B-spline spine + cubic B-spline radii + sculpted
//!    cross-section harmonics, intersected in `O(1)` via dual-seed closest approach +
//!    closed-form tangent-cylinder quadratic + hemisphere caps.
//! 2. `RevolutionLathe`: Hyper-Focal `asinh`-warped cubic B-spline meridian revolved
//!    around an arbitrary orthonormal axis with azimuthal sculpting lobes, intersected in
//!    `O(1)` via 4-span analytic frustum quadratics + single closed-form Hermite projection.
//! 3. `SurfaceSheet`: Cambered & curled bilinear T-spline patches with optional analytic
//!    botanical/petal trim (`SurfaceSheet`), intersected in `O(1)` via closed-form plane
//!    solve + analytic camber normal.
//! 4. `BicubicPatch`: Bilinear base + 3x3 biquadratic Hyper-Focal `asinh` height tensor
//!    (`height_grid`), intersected in `O(1)` via closed-form seed + 2-step analytic Newton
//!    with exact C2 normals and optional elliptical rim trim.
//!
//! Connected patches sharing a non-zero `blend_group` merge smoothly in Screen-Space Z
//! via C2 Hyper-Focal smooth-min (`smin_hf`), and shade with Full Hyper-Focal Lighting:
//! GGX + Kulla-Conty compensation, Confocal Dual-Pole caustic convergence, `S^3` Hopf
//! iridescence, Marschner anisotropic fiber sheen (`sc_top_runs_deep_calc` 21.2x LUT),
//! 3-zone Skin/Foliage/Porcelain SSS, analytic O(1) inter-patch shadows & AO, and
//! `asinh` Hyper-Focal IBL GI.

use crate::ecstatica_core::{
    add3, cross3, dot3, fast_atan2, fast_cos, fast_sin, mix3, mul3, noise3,
    norm3, smoothstep_f32, sub3, FAR_VIEW_DIST, NEAR_CLIP,
};
use crate::hyperfocal::{
    hf_asinh_fast_f32, hf_view_lod_f32,
};

pub use crate::hf_tspline_core::*;
pub use crate::hf_tspline_shade::{
    eval_4d_zonal_bounce_irradiance, eval_tspline_analytic_shadow_ao,
    shade_tspline_8x8_bilinear_fill, shade_tspline_hyperfocal,
};
pub use crate::hf_tspline_simd4::cull_tspline_bounds_4wide;

// ===========================================================================
// Closed-Form O(1) Analytic Ray-Patch Intersections (Zero Ray Marching!)
// ===========================================================================


#[inline(always)]
fn closest_ray_segment_u(ro: [f32; 3], rd: [f32; 3], a: [f32; 3], b: [f32; 3]) -> (f32, f32, f32) {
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
}

#[inline(always)]
fn aniso_cap_hit(
    ro: [f32; 3],
    rd: [f32; 3],
    c: [f32; 3],
    u_b: [f32; 3],
    v_b: [f32; 3],
    tan: [f32; 3],
    rx: f32,
    rz: f32,
    rt: f32,
    t_max: f32,
) -> Option<(f32, [f32; 3])> {
    if rx <= 0.002 || rz <= 0.002 || rt <= 0.002 {
        return None;
    }
    let irx = 1.0 / rx;
    let irz = 1.0 / rz;
    let irt = 1.0 / rt;
    let oc = sub3(ro, c);
    let ox = dot3(oc, u_b) * irx;
    let oz = dot3(oc, v_b) * irz;
    let ot = dot3(oc, tan) * irt;
    let dx = dot3(rd, u_b) * irx;
    let dz = dot3(rd, v_b) * irz;
    let dt = dot3(rd, tan) * irt;
    let a = dx * dx + dz * dz + dt * dt;
    if a <= 1e-8 {
        return None;
    }
    let b = ox * dx + oz * dz + ot * dt;
    let cq = ox * ox + oz * oz + ot * ot - 1.0;
    let disc = b * b - a * cq;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let t0 = (-b - sq) / a;
    let t1 = (-b + sq) / a;
    let t = if t0 > NEAR_CLIP { t0 } else { t1 };
    if t <= NEAR_CLIP || t >= t_max {
        return None;
    }
    let hx = (ox + dx * t) * irx;
    let hz = (oz + dz * t) * irz;
    let ht = (ot + dt * t) * irt;
    let n = norm3(add3(add3(mul3(u_b, hx), mul3(v_b, hz)), mul3(tan, ht)));
    Some((t, n))
}

#[inline(always)]
fn ortho_cap_frame(tan_raw: [f32; 3], ax_x: [f32; 3], ax_z: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let tl = dot3(tan_raw, tan_raw).sqrt();
    let tan = if tl > 1e-5 { mul3(tan_raw, 1.0 / tl) } else { [0.0, 1.0, 0.0] };
    let u_proj = sub3(ax_x, mul3(tan, dot3(ax_x, tan)));
    let u_b = if dot3(u_proj, u_proj) > 1e-5 {
        norm3(u_proj)
    } else {
        let alt = sub3(ax_z, mul3(tan, dot3(ax_z, tan)));
        if dot3(alt, alt) > 1e-5 {
            norm3(alt)
        } else if tan[0].abs() < 0.85 {
            norm3(cross3([1.0, 0.0, 0.0], tan))
        } else {
            norm3(cross3([0.0, 0.0, 1.0], tan))
        }
    };
    let v_b = cross3(tan, u_b);
    (u_b, v_b, tan)
}

/// Closed-form `O(1)` analytic ray-to-SweptTube intersection (`0` march steps).
#[inline]
pub fn intersect_swept_tube_analytic(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    intersect_swept_tube_impl::<true>(ro, rd, t_max, soa, idx)
}

#[inline]
fn intersect_swept_tube_impl<const CHECK_SPHERE: bool>(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    let br = soa.bound_r[idx];
    if CHECK_SPHERE {
        let bc = soa.bound_c[idx];
        let oc = sub3(ro, bc);
        let b_s = dot3(oc, rd);
        let c_s = dot3(oc, oc) - br * br;
        let d_s = b_s * b_s - c_s;
        if d_s < 0.0 {
            return None;
        }
        let sq_s = d_s.sqrt();
        if (-b_s - sq_s) >= t_max || (-b_s + sq_s) <= NEAR_CLIP {
            return None;
        }
    }

    let p0 = soa.cp0[idx];
    let p3 = soa.cp3[idx];

    // Seed u from precomputed dual chord-halves [P0..Pmid] & [Pmid..P3]
    let p_mid = soa.anchors[idx][2];
    let (u_l, t_l, d2_l) = closest_ray_segment_u(ro, rd, p0, p_mid);
    let (u_r, t_r, d2_r) = closest_ray_segment_u(ro, rd, p_mid, p3);
    let (u, t_est, min_d2) = if d2_l <= d2_r {
        (u_l * 0.5, t_l, d2_l)
    } else {
        (0.5 + u_r * 0.5, t_r, d2_r)
    };
    let r_cull2 = soa.lathe_r9[idx][0];
    if r_cull2 > 0.0 && min_d2 > r_cull2 {
        return None;
    }
    let r_cull = soa.lathe_r9[idx][1];
    if r_cull > 0.0 && (t_est - r_cull >= t_max || t_est + r_cull <= NEAR_CLIP) {
        return None;
    }

    intersect_swept_tube_from_seed(ro, rd, t_max, soa, idx, u, t_est, false)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn intersect_swept_tube_from_seed(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
    mut u: f32,
    mut t_est: f32,
    skip_proj: bool,
) -> Option<TSplineHit> {
    let p0 = soa.cp0[idx];
    let p3 = soa.cp3[idx];
    let p1 = soa.cp1[idx];
    let p2 = soa.cp2[idx];
    let radii = soa.radii[idx];
    let cs = soa.cross_shape[idx];
    let ecc_p = soa.ecc[idx];
    let foc_abs = soa.focus[idx].abs().max(0.20);
    let inv_af = soa.inv_asinh_focus[idx];
    let tj = soa.tjunc[idx];
    let tension = soa.spine_tension[idx];
    let twist = soa.twist[idx];
    let ax_x = soa.ax_x[idx];
    let ax_z = soa.ax_z[idx];

    // Algebraic 2x2 line-to-tangent projections onto C(u)
    if !skip_proj {
        let proj_iters = if soa.lathe_r9[idx][2] < 0.012 && tension <= 1e-5 { 1usize } else { 2usize };
        for _ in 0..proj_iters {
            let (cu, tv) = eval_hf_rational_spine_pt_tan(p0, p1, p2, p3, u, ecc_p, foc_abs, inv_af, tj, tension);
            let t2 = dot3(tv, tv);
            if t2 > 1e-8 {
                let inv_tl = 1.0 / t2.sqrt();
                let th = mul3(tv, inv_tl);
                let l0 = sub3(ro, cu);
                let d_rt = dot3(rd, th);
                let denom = (1.0 - d_rt * d_rt).max(1e-5);
                t_est = ((d_rt * dot3(l0, th) - dot3(l0, rd)) / denom).max(NEAR_CLIP);
                let s_tan = (dot3(l0, th) - d_rt * dot3(l0, rd)) / denom;
                u = (u + s_tan * inv_tl).clamp(0.0, 1.0);
            }
        }
    }

    let (c_hit, t_raw) = eval_hf_rational_spine_pt_tan(p0, p1, p2, p3, u, ecc_p, foc_abs, inv_af, tj, tension);
    let tan_len = dot3(t_raw, t_raw).sqrt().max(1e-5);
    let tan = mul3(t_raw, 1.0 / tan_len);
    let (r_base, dr_du) = eval_hf_meridian_r_dr_fast(radii, u, foc_abs, inv_af, tj);
    let sx = cs[0].abs().max(0.15);
    let sz = cs[1].abs().max(0.15);
    let has_harm = (cs[2].abs() + cs[3].abs()) > 1e-5;

    // Rotation-minimizing Bishop frame with optional helical twist
    let (u_b, v_b) = sample_bishop_frame(&soa.bishop_u[idx], u, tan, twist);

    let inv_sx = 1.0 / sx;
    let inv_sz = 1.0 / sz;
    let rel = sub3(ro, c_hit);
    let rx0 = dot3(rel, u_b) * inv_sx;
    let rz0 = dot3(rel, v_b) * inv_sz;
    let dx0 = dot3(rd, u_b) * inv_sx;
    let dz0 = dot3(rd, v_b) * inv_sz;

    let mut best_t = t_max;
    let mut best_n = [0.0_f32; 3];
    let mut best_u = u;
    let mut best_theta = 0.0_f32;
    let mut best_curv = (0.5 / r_base.max(0.02)).min(12.0);

    let qa = dx0 * dx0 + dz0 * dz0;
    let qb = rx0 * dx0 + rz0 * dz0;
    let r_eff = if has_harm { r_base * (1.0 + 0.05 * cs[2].abs()) } else { r_base };
    let qc = rx0 * rx0 + rz0 * rz0 - r_eff * r_eff;
    let disc = qb * qb - qa * qc;
    if qa > 1e-7 && disc >= 0.0 {
        let mut t_hit = (-qb - disc.sqrt()) / qa;
        if t_hit > NEAR_CLIP && t_hit < best_t {
            let mut hx = rx0 + dx0 * t_hit;
            let mut hz = rz0 + dz0 * t_hit;
            let mut theta = 0.0_f32;
            if has_harm {
                theta = fast_atan2(hz, hx);
                let r_harm = r_base * (1.0 + cs[2] * fast_cos(2.0 * theta) + cs[3] * fast_cos(3.0 * theta));
                if (r_harm - r_eff).abs() > 1e-5 {
                    let qc2 = rx0 * rx0 + rz0 * rz0 - r_harm * r_harm;
                    let disc2 = qb * qb - qa * qc2;
                    if disc2 >= 0.0 {
                        t_hit = (-qb - disc2.sqrt()) / qa;
                        hx = rx0 + dx0 * t_hit;
                        hz = rz0 + dz0 * t_hit;
                    }
                }
            }
            if t_hit > NEAR_CLIP && t_hit < best_t {
                let hp = add3(ro, mul3(rd, t_hit));
                let ax_off = dot3(sub3(hp, c_hit), tan);
                // Ensure hit lies genuinely along curved segment [0, 1] rather than flaring along tangent cylinder
                let u_hp = u + ax_off / tan_len.max(1e-4);
                let max_ax_off = tan_len * 0.18 + r_base * 0.45;
                if u_hp >= -0.02 && u_hp <= 1.02 && ax_off.abs() <= max_ax_off {
                    let mut refined_ok = false;
                    if ax_off.abs() > 0.015 {
                        let u_ref = u_hp.clamp(0.0, 1.0);
                        let (c_ref, t_raw_ref) = eval_hf_rational_spine_pt_tan(
                            p0, p1, p2, p3, u_ref, ecc_p, foc_abs, inv_af, tj, tension,
                        );
                        let tan_len_ref = dot3(t_raw_ref, t_raw_ref).sqrt().max(1e-5);
                        let tan_ref = mul3(t_raw_ref, 1.0 / tan_len_ref);
                        let (r_ref, dr_ref) = eval_hf_meridian_r_dr_fast(radii, u_ref, foc_abs, inv_af, tj);
                        let (u_b2, v_b2) = sample_bishop_frame(&soa.bishop_u[idx], u_ref, tan_ref, twist);
                        let rel2 = sub3(ro, c_ref);
                        let rx2 = dot3(rel2, u_b2) * inv_sx;
                        let rz2 = dot3(rel2, v_b2) * inv_sz;
                        let dx2 = dot3(rd, u_b2) * inv_sx;
                        let dz2 = dot3(rd, v_b2) * inv_sz;
                        let qa2 = dx2 * dx2 + dz2 * dz2;
                        let qb2 = rx2 * dx2 + rz2 * dz2;
                        let r_ref_eff = if has_harm { r_ref * (1.0 + 0.05 * cs[2].abs()) } else { r_ref };
                        let qc2 = rx2 * rx2 + rz2 * rz2 - r_ref_eff * r_ref_eff;
                        let disc2 = qb2 * qb2 - qa2 * qc2;
                        if qa2 > 1e-7 && disc2 >= 0.0 {
                            let mut t_hit2 = (-qb2 - disc2.sqrt()) / qa2;
                            if t_hit2 > NEAR_CLIP && t_hit2 < best_t {
                                let mut hx_r = rx2 + dx2 * t_hit2;
                                let mut hz_r = rz2 + dz2 * t_hit2;
                                let mut theta_r = 0.0_f32;
                                if has_harm {
                                    theta_r = fast_atan2(hz_r, hx_r);
                                    let r_harm2 = r_ref
                                        * (1.0 + cs[2] * fast_cos(2.0 * theta_r) + cs[3] * fast_cos(3.0 * theta_r));
                                    if (r_harm2 - r_ref_eff).abs() > 1e-5 {
                                        let qch = rx2 * rx2 + rz2 * rz2 - r_harm2 * r_harm2;
                                        let dch = qb2 * qb2 - qa2 * qch;
                                        if dch >= 0.0 {
                                            t_hit2 = (-qb2 - dch.sqrt()) / qa2;
                                            hx_r = rx2 + dx2 * t_hit2;
                                            hz_r = rz2 + dz2 * t_hit2;
                                        }
                                    }
                                }
                                if t_hit2 > NEAR_CLIP && t_hit2 < best_t {
                                    let hp2 = add3(ro, mul3(rd, t_hit2));
                                    let ax_off2 = dot3(sub3(hp2, c_ref), tan_ref);
                                    if ax_off2.abs() <= max_ax_off {
                                        let th_eval = if has_harm { theta_r } else { fast_atan2(hz_r, hx_r) };
                                        let twist_slp = if twist.abs() > 1e-4 {
                                            let d_h = -2.0 * cs[2] * fast_sin(2.0 * th_eval)
                                                - 3.0 * cs[3] * fast_sin(3.0 * th_eval);
                                            twist * (d_h * r_ref + 0.5 * (sz - sx) * fast_sin(2.0 * th_eval))
                                                / tan_len_ref
                                        } else {
                                            0.0
                                        };
                                        let hx2_n = hx_r * inv_sx;
                                        let hz2_n = hz_r * inv_sz;
                                        let slope2 = (dr_ref / tan_len_ref) - twist_slp;
                                        let mut nr2 = add3(mul3(u_b2, hx2_n), mul3(v_b2, hz2_n));
                                        if has_harm {
                                            let d_h = -2.0 * cs[2] * fast_sin(2.0 * th_eval)
                                                - 3.0 * cs[3] * fast_sin(3.0 * th_eval);
                                            let r_h_n = (1.0 + cs[2] * fast_cos(2.0 * th_eval) + cs[3] * fast_cos(3.0 * th_eval)).max(0.2);
                                            let tang_bias = -d_h / r_h_n;
                                            let (sth, cth) = (fast_sin(th_eval), fast_cos(th_eval));
                                            let h_tx = -tang_bias * sth;
                                            let h_tz = tang_bias * cth;
                                            nr2 = add3(nr2, add3(mul3(u_b2, h_tx), mul3(v_b2, h_tz)));
                                        }
                                        let nr2_l = dot3(nr2, nr2).sqrt().max(1e-5);
                                        let n_raw2 = norm3(sub3(mul3(nr2, 1.0 / nr2_l), mul3(tan_ref, slope2)));
                                        best_t = t_hit2;
                                        best_n = if dot3(n_raw2, rd) < 0.0 { n_raw2 } else { mul3(n_raw2, -1.0) };
                                        best_u = u_ref;
                                        best_theta = th_eval;
                                        best_curv = (0.5 / r_ref.max(0.02)).min(12.0);
                                        refined_ok = true;
                                    }
                                }
                            }
                        }
                    }
                    if !refined_ok {
                        let th_eval = if has_harm { theta } else { fast_atan2(hz, hx) };
                        let twist_slp = if twist.abs() > 1e-4 {
                            let d_h = -2.0 * cs[2] * fast_sin(2.0 * th_eval)
                                - 3.0 * cs[3] * fast_sin(3.0 * th_eval);
                            twist * (d_h * r_base + 0.5 * (sz - sx) * fast_sin(2.0 * th_eval))
                                / tan_len.max(1e-4)
                        } else {
                            0.0
                        };
                        let hx2 = hx * inv_sx;
                        let hz2 = hz * inv_sz;
                        let slope = (dr_du / tan_len.max(1e-4)) - twist_slp;
                        let mut nr = add3(mul3(u_b, hx2), mul3(v_b, hz2));
                        if has_harm {
                            let d_h = -2.0 * cs[2] * fast_sin(2.0 * th_eval)
                                - 3.0 * cs[3] * fast_sin(3.0 * th_eval);
                            let r_h_n = (1.0 + cs[2] * fast_cos(2.0 * th_eval) + cs[3] * fast_cos(3.0 * th_eval)).max(0.2);
                            let tang_bias = -d_h / r_h_n;
                            let (sth, cth) = (fast_sin(th_eval), fast_cos(th_eval));
                            let h_tx = -tang_bias * sth;
                            let h_tz = tang_bias * cth;
                            nr = add3(nr, add3(mul3(u_b, h_tx), mul3(v_b, h_tz)));
                        }
                        let nr_l = dot3(nr, nr).sqrt().max(1e-5);
                        let n_raw = norm3(sub3(mul3(nr, 1.0 / nr_l), mul3(tan, slope)));
                        best_t = t_hit;
                        best_n = if dot3(n_raw, rd) < 0.0 { n_raw } else { mul3(n_raw, -1.0) };
                        best_u = u_hp.clamp(0.0, 1.0);
                        best_theta = th_eval;
                    }
                }
            }
        }
    }

    // Anisotropic elliptic endcaps at u=0 and u=1 (no round spheres on flat ribbons; skip when tj < 0.0 for open hems)
    if tj >= 0.0 {
        let r0 = radii[0].max(0.002);
        let r1 = radii[3].max(0.002);
        let rt_mul = sx.min(sz);
        let r_scale_max = sx.max(sz);
        let is_round_cap = (sx - sz).abs() < 0.03;

        if r0 > 0.003 {
            let r_max0 = r0 * r_scale_max;
            let oc0 = sub3(ro, p0);
            let b0 = dot3(oc0, rd);
            let disc0 = b0 * b0 - (dot3(oc0, oc0) - r_max0 * r_max0);
            if disc0 >= 0.0 {
                let sq0 = disc0.sqrt();
                let t_s0 = -b0 - sq0;
                if t_s0 < best_t && (-b0 + sq0) > NEAR_CLIP {
                    if is_round_cap {
                        if t_s0 > NEAR_CLIP {
                            best_t = t_s0;
                            best_n = norm3(add3(oc0, mul3(rd, t_s0)));
                            best_u = 0.0;
                            best_curv = (1.0 / r_max0.max(0.02)).min(12.0);
                        }
                    } else {
                        let (_, t0_v) = eval_hf_rational_spine_pt_tan(p0, p1, p2, p3, 0.0, ecc_p, foc_abs, inv_af, tj, tension);
                        let (u0, v0, t0) = ortho_cap_frame(t0_v, ax_x, ax_z);
                        if let Some((tc0, nc0)) = aniso_cap_hit(ro, rd, p0, u0, v0, t0, r0 * sx, r0 * sz, r0 * rt_mul, best_t) {
                            best_t = tc0;
                            best_n = nc0;
                            best_u = 0.0;
                            best_curv = (1.0 / r_max0.max(0.02)).min(12.0);
                        }
                    }
                }
            }
        }
        if r1 > 0.003 {
            let r_max1 = r1 * r_scale_max;
            let oc1 = sub3(ro, p3);
            let b1 = dot3(oc1, rd);
            let disc1 = b1 * b1 - (dot3(oc1, oc1) - r_max1 * r_max1);
            if disc1 >= 0.0 {
                let sq1 = disc1.sqrt();
                let t_s1 = -b1 - sq1;
                if t_s1 < best_t && (-b1 + sq1) > NEAR_CLIP {
                    if is_round_cap {
                        if t_s1 > NEAR_CLIP {
                            best_t = t_s1;
                            best_n = norm3(add3(oc1, mul3(rd, t_s1)));
                            best_u = 1.0;
                            best_curv = (1.0 / r_max1.max(0.02)).min(12.0);
                        }
                    } else {
                        let (_, t1_v) = eval_hf_rational_spine_pt_tan(p0, p1, p2, p3, 1.0, ecc_p, foc_abs, inv_af, tj, tension);
                        let (u1, v1, t1) = ortho_cap_frame(t1_v, ax_x, ax_z);
                        if let Some((tc1, nc1)) = aniso_cap_hit(ro, rd, p3, u1, v1, t1, r1 * sx, r1 * sz, r1 * rt_mul, best_t) {
                            best_t = tc1;
                            best_n = nc1;
                            best_u = 1.0;
                            best_curv = (1.0 / r_max1.max(0.02)).min(12.0);
                        }
                    }
                }
            }
        }
    }

    if best_t < t_max {
        let pos = add3(ro, mul3(rd, best_t));
        Some(TSplineHit {
            t: best_t,
            pos,
            normal: best_n,
            u: best_u,
            v: best_theta,
            patch_idx: idx as u16,
            mean_curv: best_curv,
        })
    } else {
        let _ = t_est;
        None
    }
}

/// Closed-form `O(1)` analytic ray-to-RevolutionLathe intersection (`0` march steps, C2 normal).
#[inline]
pub fn intersect_revolution_lathe_analytic(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    intersect_revolution_lathe_impl::<true, true>(ro, rd, t_max, soa, idx)
}

#[inline]
fn intersect_revolution_lathe_impl<const CHECK_SPHERE: bool, const CHECK_CONE: bool>(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    let br = soa.bound_r[idx];
    if CHECK_SPHERE {
        let bc = soa.bound_c[idx];
        let oc = sub3(ro, bc);
        let b_s = dot3(oc, rd);
        let c_s = dot3(oc, oc) - br * br;
        let d_s = b_s * b_s - c_s;
        if d_s < 0.0 {
            return None;
        }
        let sq_s = d_s.sqrt();
        if (-b_s - sq_s) >= t_max || (-b_s + sq_s) <= NEAR_CLIP {
            return None;
        }
    }

    // Precomputed O(1) conical envelope reject before local-frame SoA loads and projections
    let [slope_max, cone_h, cone_pad, az_scale] = soa.lathe_cone_params[idx];
    if CHECK_CONE
        && ray_bounding_cone_reject(
            ro,
            rd,
            t_max,
            soa.lathe_cone_apex[idx],
            soa.lathe_cone_axis[idx],
            slope_max,
            cone_h,
            cone_pad,
        )
    {
        return None;
    }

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

    // Transform ray into local anisotropic axis frame
    let rel = sub3(ro, base);
    let ro_x = dot3(rel, ax) * inv_sx;
    let ro_y = dot3(rel, ay);
    let ro_z = dot3(rel, az) * inv_sz;
    let rd_x = dot3(rd, ax) * inv_sx;
    let rd_y = dot3(rd, ay);
    let rd_z = dot3(rd, az) * inv_sz;

    let r9 = soa.lathe_r9[idx];
    let is_cloth_drape = soa.mat[idx] == TSplineMatTag::TunicFabric && soa.detail_amp[idx] > 0.05;
    let bend = soa.axis_bend[idx];
    let has_bend = bend[0].abs() + bend[1].abs() > 1e-5;

    // Closed-form outer cylinder bounds clip frustum spans to [y_lo, y_hi] for speed & silhouette cleanliness
    let r_env = soa.anchor_pad[idx] + if has_bend { bend[0].abs() * inv_sx + bend[1].abs() * inv_sz } else { 0.0 } + 0.04;
    let qa_c = rd_x * rd_x + rd_z * rd_z;
    let qb_c = ro_x * rd_x + ro_z * rd_z;
    let qc_c = ro_x * ro_x + ro_z * ro_z - r_env * r_env;
    let disc_c = qb_c * qb_c - qa_c * qc_c;
    if disc_c < 0.0 {
        return None;
    }
    let (y_clip_lo, y_clip_hi) = if qa_c > 1e-7 {
        let sq_c = disc_c.sqrt();
        let tc0 = ((-qb_c - sq_c) / qa_c).max(NEAR_CLIP);
        let tc1 = ((-qb_c + sq_c) / qa_c).min(t_max);
        if tc0 >= tc1 {
            return None;
        }
        let ya = ro_y + rd_y * tc0;
        let yb = ro_y + rd_y * tc1;
        (ya.min(yb) - 0.04, ya.max(yb) + 0.04)
    } else {
        (y0, y1)
    };
    if y_clip_hi < y0 || y_clip_lo > y1 {
        return None;
    }

    let mut best_t = t_max;
    let mut best_v = 0.5_f32;
    let mut best_is_cap = false;
    let mut best_cap_y_dir = 1.0_f32;

    // Analytic frustum spans traversed front-to-back and clipped by [y_clip_lo, y_clip_hi] (exact O(1), zero marching!)
    let is_foliage_cutout = soa.mat[idx] == TSplineMatTag::FoliageSss && soa.detail_freq[idx] > 12.0;
    let n_spans = if is_foliage_cutout { 4usize } else { 8usize };
    let stride = if is_foliage_cutout { 2usize } else { 1usize };
    let dy_span = if is_foliage_cutout { h * 0.25 } else { h * 0.125 };
    let inv_dy_span = 1.0 / dy_span;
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
        let candidates = [(-qb - sq) * inv_qa, (-qb + sq) * inv_qa];
        for tc in candidates {
            if tc <= NEAR_CLIP || tc >= best_t {
                continue;
            }
            let yh = ro_y + rd_y * tc;
            if yh >= ya - 0.012 && yh <= yb + 0.012 {
                best_t = tc;
                best_v = ((yh - y0) * inv_h).clamp(0.0, 1.0);
                best_is_cap = false;
            }
        }
    }

    // Closed-form top and bottom circular cap discs when endpoints r9[0], r9[8] > 0.015 (skirts leave hem open)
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
                    best_is_cap = true;
                    best_cap_y_dir = 1.0;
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
                    best_is_cap = true;
                    best_cap_y_dir = -1.0;
                }
            }
        }
    }

    finish_lathe_hit(
        ro,
        rd,
        t_max,
        soa,
        idx,
        [ro_x, ro_y, ro_z],
        [rd_x, rd_y, rd_z],
        best_t,
        best_v,
        best_is_cap,
        best_cap_y_dir,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finish_lathe_hit(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
    ro_loc: [f32; 3],
    rd_loc: [f32; 3],
    best_t: f32,
    best_v: f32,
    is_cap: bool,
    cap_y_dir: f32,
) -> Option<TSplineHit> {
    if best_t >= t_max {
        return None;
    }
    let cp3 = soa.cp3[idx];
    let y0 = cp3[0];
    let y1 = cp3[1].max(y0 + 0.02);
    let inv_h = 1.0 / (y1 - y0);
    let ax = soa.ax_x[idx];
    let ay = soa.ax_y[idx];
    let az = soa.ax_z[idx];
    let cs = soa.cross_shape[idx];
    let inv_sx = 1.0 / cs[0].abs().max(0.15);
    let inv_sz = 1.0 / cs[1].abs().max(0.15);
    let bend = soa.axis_bend[idx];
    let [ro_x, ro_y, ro_z] = ro_loc;
    let [rd_x, rd_y, rd_z] = rd_loc;

    if is_cap {
        let pos = add3(ro, mul3(rd, best_t));
        let n_cap = mul3(ay, cap_y_dir);
        let n = if dot3(n_cap, rd) < 0.0 { n_cap } else { mul3(n_cap, -1.0) };
        let hx = ro_x + rd_x * best_t - if best_v > 0.5 { bend[0] * inv_sx } else { 0.0 };
        let hz = ro_z + rd_z * best_t - if best_v > 0.5 { bend[1] * inv_sz } else { 0.0 };
        return Some(TSplineHit {
            t: best_t,
            pos,
            normal: n,
            u: best_v,
            v: fast_atan2(hz, hx),
            patch_idx: idx as u16,
            mean_curv: 0.0,
        });
    }

    let r9 = soa.lathe_r9[idx];
    let radii = soa.radii[idx];
    let foc = soa.focus[idx];
    let tj = soa.tjunc[idx];
    let damp = soa.detail_amp[idx];
    let is_face = soa.mat[idx] == TSplineMatTag::SkinSss && damp > 0.25;
    let is_boulder = soa.mat[idx] == TSplineMatTag::MossStone && damp > 0.15;
    let is_cloth_drape = soa.mat[idx] == TSplineMatTag::TunicFabric && damp > 0.05;
    let nose_amp = if is_cloth_drape { 0.0 } else { cp3[2] };
    let cloth_twist = cp3[2];
    let az_scale = soa.lathe_cone_params[idx][3];
    let is_foliage_cutout = soa.mat[idx] == TSplineMatTag::FoliageSss && soa.detail_freq[idx] > 12.0;

    let mut foliage_lf = 1.0_f32;
    let mut foliage_micro = 0.5_f32;
    let mut pos_pre: Option<[f32; 3]> = None;
    if is_foliage_cutout {
        let yh_c = ro_y + rd_y * best_t;
        let vc = (yh_c - y0) * inv_h;
        if vc < -0.025 || vc > 1.025 {
            return None;
        }
        let p_cut = add3(ro, mul3(rd, best_t));
        let leaf_a = noise3([p_cut[0] * 7.8, p_cut[1] * 8.2, p_cut[2] * 7.8]);
        if leaf_a < 0.15 {
            return None;
        }
        let leaf_b = noise3([p_cut[0] * 19.5, p_cut[1] * 19.5, p_cut[2] * 19.5]);
        foliage_lf = leaf_a * 0.64 + leaf_b * 0.36;
        if foliage_lf < 0.39 {
            return None;
        }
        foliage_micro = leaf_b;
        pos_pre = Some(p_cut);
    }

    refine_lathe_meridian_hit(
        ro, rd, t_max, soa, idx, ro_x, ro_y, ro_z, rd_x, rd_y, rd_z,
        y0, inv_h, ax, ay, az, cs, inv_sx, inv_sz, r9, radii, foc, tj, damp, bend,
        is_face, is_boulder, is_cloth_drape, nose_amp, cloth_twist, az_scale,
        is_foliage_cutout, best_t, foliage_lf, foliage_micro, pos_pre,
    )
}

#[allow(clippy::too_many_arguments)]
fn refine_lathe_meridian_hit(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
    ro_x: f32,
    ro_y: f32,
    ro_z: f32,
    rd_x: f32,
    rd_y: f32,
    rd_z: f32,
    y0: f32,
    inv_h: f32,
    ax: [f32; 3],
    ay: [f32; 3],
    az: [f32; 3],
    cs: [f32; 4],
    inv_sx: f32,
    inv_sz: f32,
    r9: [f32; 9],
    radii: [f32; 4],
    foc: f32,
    tj: f32,
    damp: f32,
    bend: [f32; 2],
    is_face: bool,
    is_boulder: bool,
    is_cloth_drape: bool,
    nose_amp: f32,
    cloth_twist: f32,
    az_scale: f32,
    is_foliage_cutout: bool,
    best_t: f32,
    foliage_lf: f32,
    foliage_micro: f32,
    pos_pre: Option<[f32; 3]>,
) -> Option<TSplineHit> {
    // Adaptive hyper-focal LOD closed-form algebraic Newton projections onto the exact C2 T-spline meridian
    let foc_abs = foc.abs().max(0.20);
    let inv_af = soa.inv_asinh_focus[idx];
    let has_bend = bend[0].abs() + bend[1].abs() > 1e-5;
    let lod_n = hf_view_lod_f32(best_t, soa.ecc[idx], foc_abs);
    let newton_iters = if is_foliage_cutout {
        0
    } else if is_cloth_drape {
        5
    } else if lod_n < 0.35 || is_face {
        4
    } else if lod_n < 0.72 || has_bend {
        2
    } else {
        1
    };
    let fem_face = soa.detail_freq[idx] > 10.0;
    let has_lobes = (cs[2].abs() + cs[3].abs() + nose_amp.abs()) > 1e-4 || is_face || is_boulder || is_cloth_drape;
    let mut t_refined = best_t;
    for _ in 0..newton_iters {
        let yh_r = ro_y + rd_y * t_refined;
        let v_raw = (yh_r - y0) * inv_h;
        if v_raw < -0.08 || v_raw > 1.08 {
            return None;
        }
        let v_it = v_raw.clamp(0.0, 1.0);
        let v2 = v_it * v_it;
        let hx_r = (ro_x + rd_x * t_refined) - bend[0] * v2 * inv_sx;
        let hz_r = (ro_z + rd_z * t_refined) - bend[1] * v2 * inv_sz;
        let r_cyl = (hx_r * hx_r + hz_r * hz_r).sqrt().max(1e-4);
        let (rm, drm_dv) = eval_hf_meridian_r_dr_fast(radii, v_it, foc_abs, inv_af, tj);
        let cos_th = hx_r / r_cyl;
        let sin_th = hz_r / r_cyl;
        let (az_it, d_rel_dv, d_az_dth) = if has_lobes {
            let c2 = 2.0 * cos_th * cos_th - 1.0;
            let s2 = 2.0 * sin_th * cos_th;
            let c3 = cos_th * (4.0 * cos_th * cos_th - 3.0);
            let s3 = sin_th * (3.0 - 4.0 * sin_th * sin_th);
            let nb = smoothstep_f32(0.18, 0.44, v_it) * (1.0 - smoothstep_f32(0.46, 0.68, v_it));
            let front_w = cos_th.max(0.0);
            let nose_lobe = nose_amp * nb * (front_w * front_w * front_w);
            let (r_relief, rel_dv, rel_dth) = if is_face || is_boulder || is_cloth_drape {
                let theta_r = fast_atan2(hz_r, hx_r);
                if is_face {
                    eval_craniofacial_relief(v_it, theta_r, damp, fem_face)
                } else if is_boulder {
                    eval_granite_boulder_relief(v_it, theta_r, damp)
                } else {
                    eval_cloth_drape_relief(v_it, theta_r, cloth_twist, damp)
                }
            } else {
                (0.0, 0.0, 0.0)
            };
            let az_v = (1.0 + cs[2] * c2 + cs[3] * c3 + nose_lobe + r_relief).max(0.25);
            let d_th = -2.0 * cs[2] * s2
                - 3.0 * cs[3] * s3
                - 3.0 * nose_amp * nb * (front_w * front_w) * sin_th
                + rel_dth;
            (az_v, rel_dv, d_th)
        } else {
            (1.0, 0.0, 0.0)
        };
        let r_exact = rm * az_it;
        let dr_dy = if is_cloth_drape {
            (drm_dv * az_it + rm * d_rel_dv) * inv_h
        } else {
            drm_dv * inv_h * az_it
        };
        let f_err = r_cyl - r_exact;
        if f_err.abs() < 6e-4 {
            break;
        }
        let dcx_dy = 2.0 * bend[0] * v_it * inv_h * inv_sx;
        let dcz_dy = 2.0 * bend[1] * v_it * inv_h * inv_sz;
        let drdx_t = rd_x - dcx_dy * rd_y;
        let drdz_t = rd_z - dcz_dy * rd_y;
        let d_th_dt = if has_lobes {
            (cos_th * drdz_t - sin_th * drdx_t) / r_cyl
        } else {
            0.0
        };
        let df_dt_base = (cos_th * drdx_t + sin_th * drdz_t) - (drm_dv * inv_h * az_it) * rd_y;
        let df_dt_raw = (cos_th * drdx_t + sin_th * drdz_t) - dr_dy * rd_y - rm * d_az_dth * d_th_dt;
        let df_dt = if is_cloth_drape && (df_dt_raw.abs() < 0.08 || (f_err > 0.0 && df_dt_raw > -0.05)) {
            df_dt_base.min(-0.08)
        } else {
            df_dt_raw
        };
        if df_dt.abs() > 0.032 {
            let max_step = (rm * 0.34).max(0.02);
            let delta = (f_err / df_dt).clamp(-max_step, max_step);
            let t_min_bound = if is_cloth_drape { (best_t - 0.004).max(NEAR_CLIP) } else { NEAR_CLIP };
            let t_hi = (t_max - 1e-4).max(t_min_bound);
            t_refined = (t_refined - delta).clamp(t_min_bound, t_hi);
            if delta.abs() < 4e-4 {
                break;
            }
        }
    }

    let yh_f = ro_y + rd_y * t_refined;
    let v_raw_f = (yh_f - y0) * inv_h;
    if v_raw_f < -0.025 || v_raw_f > 1.025 {
        return None;
    }
    let pos = pos_pre.unwrap_or_else(|| add3(ro, mul3(rd, t_refined)));
    let v_f = v_raw_f.clamp(0.0, 1.0);
    let vf2 = v_f * v_f;
    let hx = (ro_x + rd_x * t_refined) - bend[0] * vf2 * inv_sx;
    let hz = (ro_z + rd_z * t_refined) - bend[1] * vf2 * inv_sz;
    let eval_lobes = has_lobes && !is_foliage_cutout;
    let th_f = if is_foliage_cutout {
        0.0
    } else if is_face
        || is_boulder
        || is_cloth_drape
        || matches!(soa.mat[idx], TSplineMatTag::WoodBark | TSplineMatTag::BambooStalk)
    {
        fast_atan2(hz, hx)
    } else {
        0.0
    };
    let rl_f = (hx * hx + hz * hz).sqrt().max(1e-4);
    let cth = hx / rl_f;
    let sth = hz / rl_f;
    let (rm_f, drm_f) = if is_foliage_cutout {
        let s_i = ((v_f * 8.0) as usize).min(7);
        let frac = (v_f * 8.0 - s_i as f32).clamp(0.0, 1.0);
        let ra = r9[s_i];
        let rb = r9[s_i + 1];
        (ra + (rb - ra) * frac, (rb - ra) * 8.0)
    } else {
        eval_hf_meridian_r_dr_fast(radii, v_f, foc_abs, inv_af, tj)
    };
    let nose_band = if eval_lobes {
        smoothstep_f32(0.18, 0.44, v_f) * (1.0 - smoothstep_f32(0.46, 0.68, v_f))
    } else {
        0.0
    };
    let fw_f = cth.max(0.0);
    let (r_rel_f, d_rel_dv, d_rel_dth) = if is_face {
        eval_craniofacial_relief(v_f, th_f, damp, fem_face)
    } else if is_boulder {
        eval_granite_boulder_relief(v_f, th_f, damp)
    } else if is_cloth_drape {
        eval_cloth_drape_relief(v_f, th_f, cloth_twist, damp)
    } else {
        (0.0, 0.0, 0.0)
    };
    let (c2_f, s2_f, c3_f, s3_f) = if eval_lobes {
        (
            2.0 * cth * cth - 1.0,
            2.0 * sth * cth,
            cth * (4.0 * cth * cth - 3.0),
            sth * (3.0 - 4.0 * sth * sth),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let az_mult = if eval_lobes {
        (1.0 + cs[2] * c2_f + cs[3] * c3_f + nose_amp * nose_band * (fw_f * fw_f * fw_f) + r_rel_f)
            .max(0.25)
    } else {
        1.0
    };
    let tol_rel = if is_cloth_drape {
        (rm_f * 0.34).max(0.085)
    } else {
        (rm_f * 0.16).max(0.035)
    };
    if eval_lobes && az_scale > 1.005 && (rl_f - rm_f * az_mult).abs() > tol_rel {
        return None;
    }
    let bias_lim = if is_cloth_drape { 0.72 } else { 0.68 };
    let (slp_y, tang_bias) = if eval_lobes {
        let d_az_dth = -2.0 * cs[2] * s2_f
            - 3.0 * cs[3] * s3_f
            - 3.0 * nose_amp * nose_band * (fw_f * fw_f) * sth
            + d_rel_dth;
        ((drm_f * az_mult + rm_f * d_rel_dv) * inv_h, (d_az_dth / az_mult).clamp(-bias_lim, bias_lim))
    } else {
        (drm_f * inv_h, 0.0)
    };
    let nx_l = (cth - tang_bias * sth) * inv_sx;
    let nz_l = (sth + tang_bias * cth) * inv_sz;
    let dcx_w = 2.0 * bend[0] * v_f * inv_h;
    let dcz_w = 2.0 * bend[1] * v_f * inv_h;
    let ny_l = -slp_y - nx_l * dcx_w - nz_l * dcz_w;
    let n_world_raw = norm3(add3(add3(mul3(ax, nx_l), mul3(ay, ny_l)), mul3(az, nz_l)));
    let n_world = if dot3(n_world_raw, rd) < 0.0 {
        n_world_raw
    } else {
        mul3(n_world_raw, -1.0)
    };
    if is_foliage_cutout {
        let ndv = (-dot3(n_world, rd)).clamp(0.0, 1.0);
        if foliage_lf < 0.39 + 0.22 * (1.0 - ndv) {
            return None;
        }
    }
    Some(TSplineHit {
        t: t_refined,
        pos,
        normal: n_world,
        u: if is_foliage_cutout { foliage_micro } else { v_f },
        v: if is_foliage_cutout { foliage_lf } else { th_f },
        patch_idx: idx as u16,
        mean_curv: (0.5 / (rm_f * az_mult).max(0.02)).min(12.0),
    })
}

/// Closed-form `O(1)` analytic ray-to-SurfaceSheet intersection (`0` march steps).
/// Supports cambered ribbons/tunics and organic silhouette trims (`radii[3]`:
/// `0` = quad sheet, `1` = oak/bamboo leaf, `2` = notched lotus pad, `3` = arched petal).
#[inline]
pub fn intersect_surface_sheet_analytic(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    intersect_surface_sheet_impl::<true>(ro, rd, t_max, soa, idx)
}

#[inline]
fn intersect_surface_sheet_impl<const CHECK_SPHERE: bool>(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    let br = soa.bound_r[idx];
    if CHECK_SPHERE {
        let bc = soa.bound_c[idx];
        let oc = sub3(ro, bc);
        let b_s = dot3(oc, rd);
        let c_s = dot3(oc, oc) - br * br;
        let d_s = b_s * b_s - c_s;
        if d_s < 0.0 {
            return None;
        }
        let sq_s = d_s.sqrt();
        if (-b_s - sq_s) >= t_max || (-b_s + sq_s) <= NEAR_CLIP {
            return None;
        }
    }

    let p0 = soa.cp0[idx];
    let p1 = soa.cp1[idx];
    let p2 = soa.cp2[idx];
    let p3 = soa.cp3[idx];
    let camber = soa.radii[idx][0];
    let curl = soa.radii[idx][1];
    let profile_kind = soa.radii[idx][3].round() as i32;

    let e10 = sub3(p1, p0);
    let e01 = sub3(p2, p0);
    let sheet_p = soa.lathe_r9[idx];

    let mut u = 0.0_f32;
    let mut v = 0.0_f32;
    let t0;
    let n_base;
    let den;
    let u_vec;
    let v_vec;

    if sheet_p[0] < 1e-6 {
        // Planar parallelogram fast-path: precomputed base normal & Gram matrix avoids basis/sqrt/det
        let inv_det = sheet_p[4];
        if inv_det == 0.0 {
            return None;
        }
        n_base = soa.ax_y[idx];
        den = dot3(rd, n_base);
        if den.abs() < 1e-4 {
            return None;
        }
        let t_pl = dot3(sub3(p0, ro), n_base) / den;
        if t_pl <= NEAR_CLIP || t_pl >= t_max {
            return None;
        }
        let rel = sub3(add3(ro, mul3(rd, t_pl)), p0);
        let e10_2 = sheet_p[1];
        let e01_2 = sheet_p[2];
        let e10_01 = sheet_p[3];
        let d_u = dot3(rel, e10);
        let d_v = dot3(rel, e01);
        let uc = (d_u * e01_2 - d_v * e10_01) * inv_det;
        let vc = (e10_2 * d_v - e10_01 * d_u) * inv_det;
        if uc < -1e-4 || uc > 1.0 + 1e-4 || vc < -1e-4 || vc > 1.0 + 1e-4 {
            return None;
        }
        u = uc.clamp(0.0, 1.0);
        v = vc.clamp(0.0, 1.0);
        t0 = t_pl;
        u_vec = e10;
        v_vec = e01;
    } else {
        // Exact closed-form bilinear patch S(u, v) = P00 + u*E10 + v*E01 + u*v*E11 intersection
        let e11 = sub3(sub3(p3, p1), e01);
        let up_h = if rd[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let o1 = norm3(cross3(up_h, rd));
        let o2 = cross3(rd, o1);

        let q00 = sub3(p0, ro);
        let qx = dot3(q00, o1);
        let qy = dot3(q00, o2);
        let ax = dot3(e10, o1);
        let ay = dot3(e10, o2);
        let bx = dot3(e01, o1);
        let by = dot3(e01, o2);
        let cx = dot3(e11, o1);
        let cy = dot3(e11, o2);

        let qa = cx * by - cy * bx;
        let qb = cx * qy - cy * qx + ax * by - ay * bx;
        let qc = ax * qy - ay * qx;

        let mut v_cands = [-1.0_f32; 2];
        let mut n_cands = 0usize;
        if qa.abs() < 1e-7 {
            if qb.abs() > 1e-8 {
                v_cands[0] = -qc / qb;
                n_cands = 1;
            }
        } else {
            let disc = qb * qb - 4.0 * qa * qc;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                let inv_2a = 0.5 / qa;
                v_cands[0] = (-qb - sq) * inv_2a;
                v_cands[1] = (-qb + sq) * inv_2a;
                n_cands = 2;
            }
        }

        let mut best_t0 = t_max;
        let mut found = false;
        for ci in 0..n_cands {
            let vc = v_cands[ci];
            if vc < -1e-4 || vc > 1.0 + 1e-4 {
                continue;
            }
            let dx = ax + vc * cx;
            let dy = ay + vc * cy;
            let uc = if dx.abs() >= dy.abs() {
                if dx.abs() > 1e-8 { -(qx + vc * bx) / dx } else { continue }
            } else if dy.abs() > 1e-8 {
                -(qy + vc * by) / dy
            } else {
                continue
            };
            if uc < -1e-4 || uc > 1.0 + 1e-4 {
                continue;
            }
            let u_cl = uc.clamp(0.0, 1.0);
            let v_cl = vc.clamp(0.0, 1.0);
            let s_uv = add3(
                add3(p0, mul3(e10, u_cl)),
                add3(mul3(e01, v_cl), mul3(e11, u_cl * v_cl)),
            );
            let tc = dot3(sub3(s_uv, ro), rd);
            if tc > NEAR_CLIP && tc < best_t0 {
                best_t0 = tc;
                u = u_cl;
                v = v_cl;
                found = true;
            }
        }
        if !found {
            return None;
        }

        u_vec = add3(e10, mul3(e11, v));
        v_vec = add3(e01, mul3(e11, u));
        let n_cr = cross3(u_vec, v_vec);
        let n_len = dot3(n_cr, n_cr).sqrt();
        if n_len < 1e-7 {
            return None;
        }
        n_base = mul3(n_cr, 1.0 / n_len);
        den = dot3(rd, n_base);
        if den.abs() < 1e-4 {
            return None;
        }
        t0 = best_t0;
    }

    finish_surface_sheet_hit(
        ro, rd, t_max, soa, idx, t0, u, v, den, n_base, u_vec, v_vec, camber, curl, profile_kind,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finish_surface_sheet_hit(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
    t0: f32,
    u: f32,
    v: f32,
    den: f32,
    n_base: [f32; 3],
    u_vec: [f32; 3],
    v_vec: [f32; 3],
    camber: f32,
    curl: f32,
    profile_kind: i32,
) -> Option<TSplineHit> {
    if profile_kind == 1 {
        // Pointed oak / bamboo leaf with subtle lobed edge (2 sqrtss replaces libm powf)
        let s = fast_sin(v * std::f32::consts::PI).max(0.0);
        let sq = s.sqrt();
        let s075 = (s * sq).sqrt();
        let lobe = 1.0 + 0.14 * fast_sin(v * 15.708);
        let half_w = (s075 * 0.5 * lobe).clamp(0.02, 0.52);
        if (u - 0.5).abs() > half_w {
            return None;
        }
    } else if profile_kind == 2 {
        // Circular notched lotus pad
        let dx = (u - 0.5) * 2.0;
        let dy = (v - 0.5) * 2.0;
        let r2 = dx * dx + dy * dy;
        let in_notch = v < 0.5 && (u - 0.5).abs() < 0.14 * (1.0 - v * 1.4).max(0.0);
        if r2 > 0.96 || in_notch {
            return None;
        }
    } else if profile_kind == 3 {
        // Tapered blossom petal / tunic drape
        let half_w = (0.18 + 0.34 * fast_sin(v * std::f32::consts::PI)).clamp(0.04, 0.5);
        if (u - 0.5).abs() > half_w {
            return None;
        }
    }

    // Analytic camber, edge curl & hyper-focal traveling-wave + cantilever sway lift
    let arch_b = 16.0 * u * (1.0 - u) * v * (1.0 - v);
    let edge_b = (2.0 * u - 1.0) * (2.0 * u - 1.0);
    let mut lift = camber * arch_b + curl * edge_b * v;
    let mut du_lift = camber * (1.0 - 2.0 * u) * 16.0 * v * (1.0 - v) + curl * 4.0 * (2.0 * u - 1.0) * v;
    let mut dv_lift = camber * (1.0 - 2.0 * v) * 16.0 * u * (1.0 - u) + curl * edge_b;
    let w_amp = soa.wave_amp[idx];
    let w_freq = soa.wave_freq[idx];
    if w_amp.abs() > 1e-5 {
        let foc = soa.focus[idx].abs().max(0.25);
        let w_phase = soa.wave_phase[idx];
        let vc = v.clamp(0.0, 1.0);
        let v2 = vc * vc;
        let xf = v2 * foc;
        let as_term = 1.0 + 0.35 * hf_asinh_fast_f32(xf);
        let sway = v2 * as_term;
        let dsway_dv = 2.0 * vc * as_term + (0.70 * v2 * vc * foc) / (1.0 + xf * xf).sqrt();
        let ku = w_freq * std::f32::consts::TAU;
        let kv = w_freq * std::f32::consts::PI;
        let ph = ku * u + kv * v + w_phase;
        let s_ph = fast_sin(ph);
        let c_ph = fast_cos(ph);
        lift += w_amp * sway * s_ph;
        du_lift += w_amp * sway * ku * c_ph;
        dv_lift += w_amp * (dsway_dv * s_ph + sway * kv * c_ph);
    }
    let den_safe = if den >= 0.0 { den.max(0.18) } else { den.min(-0.18) };
    let t_hit = (t0 + lift / den_safe).clamp(NEAR_CLIP, FAR_VIEW_DIST);
    if t_hit >= t_max {
        return None;
    }

    let d_su = add3(u_vec, mul3(n_base, du_lift));
    let d_sv = add3(v_vec, mul3(n_base, dv_lift));
    let n_cam_raw = norm3(cross3(d_su, d_sv));
    let n_hit = if dot3(n_cam_raw, rd) < 0.0 {
        n_cam_raw
    } else {
        mul3(n_cam_raw, -1.0)
    };
    let pos = add3(ro, mul3(rd, t_hit));
    let mean_curv = (camber.abs() * 8.0 + w_amp.abs() * w_freq * w_freq * 0.5).clamp(0.0, 12.0);
    Some(TSplineHit {
        t: t_hit,
        pos,
        normal: n_hit,
        u,
        v,
        patch_idx: idx as u16,
        mean_curv,
    })
}

#[inline(always)]
fn eval_biquad_height_and_grad(
    g: &[f32; 9],
    u: f32,
    v: f32,
    h_scale: f32,
    hf_k: f32,
    foc: f32,
    inv_af: f32,
    tension: f32,
    w_amp: f32,
    w_freq: f32,
    w_phase: f32,
) -> (f32, f32, f32, f32) {
    let (uh, duh_du) = if tension > 1e-5 {
        let xu = (2.0 * u - 1.0) * foc;
        let w = (0.5 + 0.5 * hf_asinh_fast_f32(xu) * inv_af).clamp(0.0, 1.0);
        let dw = (foc * inv_af) / (1.0 + xu * xu).sqrt().max(1e-4);
        (u + (w - u) * tension.clamp(0.0, 1.0), 1.0 + (dw - 1.0) * tension.clamp(0.0, 1.0))
    } else {
        (u, 1.0)
    };
    let (vh, dvh_dv) = if tension > 1e-5 {
        let xv = (2.0 * v - 1.0) * foc;
        let w = (0.5 + 0.5 * hf_asinh_fast_f32(xv) * inv_af).clamp(0.0, 1.0);
        let dw = (foc * inv_af) / (1.0 + xv * xv).sqrt().max(1e-4);
        (v + (w - v) * tension.clamp(0.0, 1.0), 1.0 + (dw - 1.0) * tension.clamp(0.0, 1.0))
    } else {
        (v, 1.0)
    };
    let ou = 1.0 - uh;
    let ov = 1.0 - vh;
    let bu = [ou * ou, 2.0 * uh * ou, uh * uh];
    let dbu = [-2.0 * ou, 2.0 * (1.0 - 2.0 * uh), 2.0 * uh];
    let bv = [ov * ov, 2.0 * vh * ov, vh * vh];
    let dbv = [-2.0 * ov, 2.0 * (1.0 - 2.0 * vh), 2.0 * vh];
    const D2B: [f32; 3] = [2.0, -4.0, 2.0];

    let mut h0 = 0.0_f32;
    let mut hu0 = 0.0_f32;
    let mut hv0 = 0.0_f32;
    let mut huu = 0.0_f32;
    let mut huv = 0.0_f32;
    let mut hvv = 0.0_f32;
    for j in 0..3usize {
        let row = j * 3;
        let bv_j = bv[j];
        let dbv_j = dbv[j];
        let d2bv_j = D2B[j];
        for i in 0..3usize {
            let w = g[row + i];
            h0 += w * bu[i] * bv_j;
            hu0 += w * dbu[i] * bv_j;
            hv0 += w * bu[i] * dbv_j;
            huu += w * D2B[i] * bv_j;
            huv += w * dbu[i] * dbv_j;
            hvv += w * bu[i] * d2bv_j;
        }
    }
    h0 *= h_scale;
    hu0 *= h_scale * duh_du;
    hv0 *= h_scale * dvh_dv;
    let mut mean_curv = (0.5 * ((huu * duh_du * duh_du).abs() + (hvv * dvh_dv * dvh_dv).abs())
        + 0.25 * (huv * duh_du * dvh_dv).abs())
        * h_scale.abs();

    if hf_k > 1e-4 {
        let x = hf_k * h0;
        let dh = 1.0 / (1.0 + x * x).sqrt();
        h0 = hf_asinh_fast_f32(x) / hf_k;
        hu0 *= dh;
        hv0 *= dh;
        mean_curv *= dh;
    }
    if w_amp.abs() > 1e-5 {
        let ku = w_freq * std::f32::consts::TAU;
        let kv = w_freq * std::f32::consts::PI;
        let ph = ku * u + kv * v + w_phase;
        let c_ph = fast_cos(ph);
        h0 += w_amp * fast_sin(ph);
        hu0 += w_amp * ku * c_ph;
        hv0 += w_amp * kv * c_ph;
        mean_curv += w_amp.abs() * w_freq * w_freq * 0.5;
    }
    (h0, hu0, hv0, mean_curv.clamp(0.0, 12.0))
}

/// Closed-form `O(1)` analytic ray-to-BicubicPatch intersection (`0` ray-marching steps):
/// closed-form base plane seed followed by adaptive closed-form analytic Newton refinements
/// over a 3x3 Hyper-Focal `asinh` height tensor (`height_grid`), yielding exact C2 normals.
#[inline]
pub fn intersect_bicubic_patch_analytic(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    intersect_bicubic_patch_impl::<true>(ro, rd, t_max, soa, idx)
}

#[inline]
fn intersect_bicubic_patch_impl<const CHECK_SPHERE: bool>(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    if !(t_max > NEAR_CLIP) {
        return None;
    }
    let br = soa.bound_r[idx];
    if CHECK_SPHERE {
        let bc = soa.bound_c[idx];
        let oc = sub3(ro, bc);
        let b_s = dot3(oc, rd);
        let c_s = dot3(oc, oc) - br * br;
        let d_s = b_s * b_s - c_s;
        if d_s < 0.0 {
            return None;
        }
        let sq_s = d_s.sqrt();
        if (-b_s - sq_s) >= t_max || (-b_s + sq_s) <= NEAR_CLIP {
            return None;
        }
    }

    let p00 = soa.cp0[idx];
    let p10 = soa.cp1[idx];
    let p01 = soa.cp2[idx];
    let p11 = soa.cp3[idx];
    let e_u = sub3(p10, p00);
    let e_v = sub3(p01, p00);
    let e_uv = sub3(sub3(p11, p10), e_v);
    let n_base = soa.ax_y[idx];
    let den0 = dot3(rd, n_base);
    if den0.abs() < 1e-4 {
        return None;
    }

    let g = &soa.lathe_r9[idx];
    let h_scale = if soa.radii[idx][0].abs() > 1e-5 {
        soa.radii[idx][0]
    } else {
        1.0
    };
    let edge_trim = soa.radii[idx][1];
    let hf_k = soa.radii[idx][2].max(0.0);
    let foc_abs = soa.focus[idx].abs().max(0.20);
    let inv_af = soa.inv_asinh_focus[idx];
    let tension = soa.spine_tension[idx];
    let w_amp = soa.wave_amp[idx];
    let w_freq = soa.wave_freq[idx];
    let w_phase = soa.wave_phase[idx];

    // Closed-form plane seed at base plane mid-height
    let seed_pt = add3(p00, mul3(n_base, g[4] * h_scale * 0.5));
    let mut t = (dot3(sub3(seed_pt, ro), n_base) / den0).clamp(NEAR_CLIP, t_max);
    let rel_hit = sub3(add3(ro, mul3(rd, t)), p00);
    let [eu2, ev2, euv, inv_det_b] = soa.lathe_cone_params[idx];
    if inv_det_b == 0.0 {
        return None;
    }
    let du0 = dot3(rel_hit, e_u);
    let dv0 = dot3(rel_hit, e_v);
    let u_seed = (du0 * ev2 - dv0 * euv) * inv_det_b;
    let v_seed = (eu2 * dv0 - euv * du0) * inv_det_b;
    if !(-0.28..=1.28).contains(&u_seed) || !(-0.28..=1.28).contains(&v_seed) {
        return None;
    }
    let mut u = u_seed.clamp(0.0, 1.0);
    let mut v = v_seed.clamp(0.0, 1.0);

    // 2 fixed closed-form analytic Newton steps + adaptive 3rd step for steep saddles/domes
    for step_i in 0..3usize {
        let (h, hu, hv, _) = eval_biquad_height_and_grad(
            g, u, v, h_scale, hf_k, foc_abs, inv_af, tension, w_amp, w_freq, w_phase,
        );
        let b_pt = add3(
            add3(p00, mul3(e_u, u)),
            add3(mul3(e_v, v), mul3(e_uv, u * v)),
        );
        let s_pt = add3(b_pt, mul3(n_base, h));
        let su = add3(add3(e_u, mul3(e_uv, v)), mul3(n_base, hu));
        let sv = add3(add3(e_v, mul3(e_uv, u)), mul3(n_base, hv));
        let f_res = sub3(add3(ro, mul3(rd, t)), s_pt);
        if step_i == 2 && dot3(f_res, f_res) <= 1e-4 {
            break;
        }
        let c_uv = cross3(su, sv);
        let det = dot3(rd, c_uv);
        if det.abs() < 1e-7 {
            break;
        }
        let inv_det = 1.0 / det;
        let dt = -dot3(f_res, c_uv) * inv_det;
        let du = dot3(rd, cross3(f_res, sv)) * inv_det;
        let dv = dot3(rd, cross3(su, f_res)) * inv_det;
        t = (t + dt.clamp(-br, br)).clamp(NEAR_CLIP, t_max + 0.5);
        u = (u + du.clamp(-0.45, 0.45)).clamp(-0.20, 1.20);
        v = (v + dv.clamp(-0.45, 0.45)).clamp(-0.20, 1.20);
    }

    if t <= NEAR_CLIP || t >= t_max || !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return None;
    }
    if edge_trim > 1e-4 {
        let eu = (u - 0.5) * 2.0;
        let ev = (v - 0.5) * 2.0;
        if eu * eu + ev * ev > edge_trim * edge_trim {
            return None;
        }
    }

    let (h, hu, hv, mean_curv) = eval_biquad_height_and_grad(
        g, u, v, h_scale, hf_k, foc_abs, inv_af, tension, w_amp, w_freq, w_phase,
    );
    let b_pt = add3(
        add3(p00, mul3(e_u, u)),
        add3(mul3(e_v, v), mul3(e_uv, u * v)),
    );
    let s_pt = add3(b_pt, mul3(n_base, h));
    let ray_p = add3(ro, mul3(rd, t));
    let err_v = sub3(ray_p, s_pt);
    if dot3(err_v, err_v) > (2.5e-3 * br * br).max(1e-5) {
        return None;
    }

    let su = add3(add3(e_u, mul3(e_uv, v)), mul3(n_base, hu));
    let sv = add3(add3(e_v, mul3(e_uv, u)), mul3(n_base, hv));
    let n_cr = cross3(su, sv);
    if dot3(n_cr, n_cr) < 1e-10 {
        return None;
    }
    let n_raw = norm3(n_cr);
    let n_hit = if dot3(n_raw, rd) <= 0.0 {
        n_raw
    } else {
        mul3(n_raw, -1.0)
    };
    Some(TSplineHit {
        t,
        pos: s_pt,
        normal: n_hit,
        u,
        v,
        patch_idx: idx as u16,
        mean_curv,
    })
}

#[inline]
pub fn intersect_tspline_patch_analytic(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    match soa.kind[idx] {
        TSplinePatchKind::SweptTube => intersect_swept_tube_impl::<true>(ro, rd, t_max, soa, idx),
        TSplinePatchKind::RevolutionLathe => intersect_revolution_lathe_impl::<true, true>(ro, rd, t_max, soa, idx),
        TSplinePatchKind::SurfaceSheet => intersect_surface_sheet_impl::<true>(ro, rd, t_max, soa, idx),
        TSplinePatchKind::BicubicPatch => intersect_bicubic_patch_impl::<true>(ro, rd, t_max, soa, idx),
    }
}

#[inline]
fn intersect_tspline_patch_no_sphere(
    ro: [f32; 3],
    rd: [f32; 3],
    t_max: f32,
    soa: &HfTSplineSoA,
    idx: usize,
) -> Option<TSplineHit> {
    match soa.kind[idx] {
        TSplinePatchKind::SweptTube => intersect_swept_tube_impl::<false>(ro, rd, t_max, soa, idx),
        TSplinePatchKind::RevolutionLathe => intersect_revolution_lathe_impl::<false, true>(ro, rd, t_max, soa, idx),
        TSplinePatchKind::SurfaceSheet => intersect_surface_sheet_impl::<false>(ro, rd, t_max, soa, idx),
        TSplinePatchKind::BicubicPatch => intersect_bicubic_patch_impl::<false>(ro, rd, t_max, soa, idx),
    }
}

// ===========================================================================
// Ecstatica Unified Z-Buffer `smin_hf` Pixel Resolver & Analytic Soft Shadow/AO
// ===========================================================================


#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_tile_tspline_pixel(
    ro: [f32; 3],
    rd: [f32; 3],
    max_t: f32,
    sub_bit: u16,
    tid: usize,
    soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
    ecc: f32,
    focus: f32,
) -> Option<TSplineResolvedPixel> {
    eval_tile_tspline_pixel_from(ro, rd, max_t, sub_bit, tid, soa, grid, ecc, focus, 0)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_tspline_hit(
    best: Option<TSplineResolvedPixel>,
    hit: TSplineHit,
    ro: [f32; 3],
    rd: [f32; 3],
    soa: &HfTSplineSoA,
    pidx: usize,
    ecc: f32,
    foc: f32,
    s_foc: f32,
    inv_denom: f32,
) -> Option<TSplineResolvedPixel> {
    let ca = soa.color_a[pidx];
    let cb = soa.color_b[pidx];
    let mut col = mix3(ca, cb, hit.u.clamp(0.0, 1.0));
    // Subtle 2-tone leaf / anatomical tint modulation on RevolutionLathe
    if (soa.kind[pidx] == TSplinePatchKind::RevolutionLathe || soa.kind[pidx] == TSplinePatchKind::BicubicPatch)
        && soa.mat[pidx] == TSplineMatTag::SkinSss
    {
        let cheek = smoothstep_f32(0.32, 0.56, hit.u) * (1.0 - smoothstep_f32(0.58, 0.78, hit.u));
        col = mix3(col, [0.90, 0.56, 0.48], cheek * 0.14);
    }

    let edge_cov = compute_analytic_subpixel_coverage(
        (-dot3(rd, hit.normal)).clamp(0.0, 1.0) / hit.mean_curv.max(0.5),
        hit.t,
        0.0014,
    )
    .clamp(0.35, 1.0);
    let cand = TSplineResolvedPixel {
        t: hit.t,
        pos: hit.pos,
        normal: hit.normal,
        albedo: col,
        rough: soa.rough[pidx],
        metal: soa.metal[pidx],
        sss: soa.sss[pidx],
        clearcoat: soa.clearcoat[pidx],
        emissive: soa.emissive[pidx],
        lineiness: soa.lineiness[pidx],
        detail_amp: soa.detail_amp[pidx],
        detail_freq: soa.detail_freq[pidx],
        u: hit.u,
        v: hit.v,
        mean_curv: hit.mean_curv,
        mat: soa.mat[pidx],
        patch_idx: hit.patch_idx,
        blend_group: soa.blend_group[pidx],
        did_hf_z_blend: false,
        edge_cov,
    };

    match best {
        None => Some(cand),
        Some(prev) => {
            if prev.blend_group != 0 && prev.blend_group == cand.blend_group {
                let bk = soa.blend_k[pidx].max(0.04);
                let dt = (prev.t - cand.t).abs();
                let nd_vis = dot3(rd, prev.normal).abs().max(dot3(rd, cand.normal).abs()).max(0.28);
                let d_perp = dt * nd_vis;
                let at_collar = prev.u < 0.14 || prev.u > 0.86 || cand.u < 0.14 || cand.u > 0.86;
                let n_coh = if at_collar { 0.05 } else { 0.15 };
                if d_perp < bk && dot3(prev.normal, cand.normal) > n_coh {
                    // Direct local C^2 cubic smooth-min in ray-t space (avoids 2x asinh + 1x sinh per blend).
                    let h = (0.5 + 0.5 * (cand.t - prev.t) / bk).clamp(0.0, 1.0);
                    let t_mix = cand.t + (prev.t - cand.t) * h;
                    let t_m = (t_mix - bk * h * (1.0 - h) * (1.0 / 3.0)).min(prev.t.min(cand.t));
                    let _ = (s_foc, inv_denom, ecc, foc);
                    let w = smoothstep_f32(-bk, bk, prev.t - cand.t);
                    let n_m = norm3(mix3(prev.normal, cand.normal, w));
                    let pick_cand = cand.t < prev.t;
                    Some(TSplineResolvedPixel {
                        t: t_m,
                        pos: add3(ro, mul3(rd, t_m)),
                        normal: n_m,
                        albedo: mix3(prev.albedo, cand.albedo, w),
                        rough: prev.rough + (cand.rough - prev.rough) * w,
                        metal: prev.metal + (cand.metal - prev.metal) * w,
                        sss: prev.sss + (cand.sss - prev.sss) * w,
                        clearcoat: prev.clearcoat + (cand.clearcoat - prev.clearcoat) * w,
                        emissive: prev.emissive + (cand.emissive - prev.emissive) * w,
                        lineiness: prev.lineiness + (cand.lineiness - prev.lineiness) * w,
                        detail_amp: if pick_cand { cand.detail_amp } else { prev.detail_amp },
                        detail_freq: if pick_cand { cand.detail_freq } else { prev.detail_freq },
                        u: if pick_cand { cand.u } else { prev.u },
                        v: if pick_cand { cand.v } else { prev.v },
                        mean_curv: prev.mean_curv + (cand.mean_curv - prev.mean_curv) * w,
                        mat: if pick_cand { cand.mat } else { prev.mat },
                        patch_idx: if pick_cand { cand.patch_idx } else { prev.patch_idx },
                        blend_group: prev.blend_group,
                        did_hf_z_blend: true,
                        edge_cov: (prev.edge_cov + (cand.edge_cov - prev.edge_cov) * w).clamp(0.35, 1.0),
                    })
                } else if cand.t < prev.t {
                    Some(cand)
                } else {
                    Some(prev)
                }
            } else if cand.t < prev.t {
                Some(cand)
            } else {
                Some(prev)
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_tile_tspline_pixel_from(
    ro: [f32; 3],
    rd: [f32; 3],
    max_t: f32,
    sub_bit: u16,
    tid: usize,
    soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
    ecc: f32,
    focus: f32,
    start_k: usize,
) -> Option<TSplineResolvedPixel> {
    let cnt = grid.tile_counts[tid] as usize;
    if cnt == 0 || start_k >= cnt {
        return None;
    }
    let base = tid * MAX_TILE_TSPLINES;
    let mut best: Option<TSplineResolvedPixel> = None;
    let foc = focus.abs().max(0.25);
    let s_foc = grid.s_foc;
    let inv_denom = grid.inv_z_denom;

    for k in start_k..cnt {
        let p_mask = grid.patch_submasks[base + k];
        if (p_mask & sub_bit) == 0 {
            continue;
        }
        let pidx = grid.tile_ids[base + k] as usize;
        if let Some(ref b) = best {
            let max_bk = if b.blend_group != 0 { grid.max_blend_k } else { 0.0 };
            if (grid.patch_min_z[pidx] - max_bk).max(NEAR_CLIP) >= b.t {
                break;
            }
        }
        let t_lim = if let Some(ref b) = best {
            let bk = if b.blend_group != 0 && b.blend_group == soa.blend_group[pidx] {
                b.t + soa.blend_k[pidx].max(0.04)
            } else {
                b.t
            };
            bk.min(max_t)
        } else {
            max_t
        };

        let [ocx, ocy, ocz, cq] = grid.patch_oc_cq[pidx];
        let b_s = ocx * rd[0] + ocy * rd[1] + ocz * rd[2];
        let d_s = b_s * b_s - cq;
        if d_s < 0.0 {
            continue;
        }
        let sq_s = d_s.sqrt();
        if (-b_s - sq_s) >= t_lim || (-b_s + sq_s) <= NEAR_CLIP {
            continue;
        }

        let Some(hit) = intersect_tspline_patch_no_sphere(ro, rd, t_lim, soa, pidx) else {
            continue;
        };

        best = accumulate_tspline_hit(best, hit, ro, rd, soa, pidx, ecc, foc, s_foc, inv_denom);
    }

    best
}

/// 4-wide horizontal packet evaluator using `cull_tspline_bounds_4wide` for active non-corner pixels.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_tile_tspline_row4(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    max_ts: &[f32; 4],
    active_mask: u8,
    sub_bit: u16,
    tid: usize,
    soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
    ecc: f32,
    focus: f32,
) -> [Option<TSplineResolvedPixel>; 4] {
    eval_tile_tspline_row4_lanes(
        ro,
        rds,
        max_ts,
        active_mask,
        [sub_bit; 4],
        tid,
        soa,
        grid,
        ecc,
        focus,
    )
}

#[inline(always)]
fn compute_packet_lane_t_lims(
    hit_mask: u8,
    bests: &[Option<TSplineResolvedPixel>; 4],
    max_ts: &[f32; 4],
    p_bgrp: u16,
    p_bk: f32,
) -> [f32; 4] {
    let mut out = *max_ts;
    let mut hm = hit_mask;
    while hm != 0 {
        let l = hm.trailing_zeros() as usize;
        hm &= hm - 1;
        if let Some(ref b) = bests[l] {
            let bk = if b.blend_group != 0 && b.blend_group == p_bgrp {
                b.t + p_bk
            } else {
                b.t
            };
            out[l] = bk.min(max_ts[l]);
        }
    }
    out
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn record_packet_lane_hit(
    lane: usize,
    hit: TSplineHit,
    ro: [f32; 3],
    rd: [f32; 3],
    max_t: f32,
    soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
    pidx: usize,
    ecc: f32,
    foc: f32,
    s_foc: f32,
    inv_denom: f32,
    bests: &mut [Option<TSplineResolvedPixel>; 4],
    hit_lanes: &mut u8,
    cur_hit_ts: &mut [f32; 4],
    any_blend: &mut bool,
    cur_t_lims: &mut [f32; 4],
) -> bool {
    let acc = accumulate_tspline_hit(
        bests[lane], hit, ro, rd, soa, pidx, ecc, foc, s_foc, inv_denom,
    );
    bests[lane] = acc;
    if let Some(ref b) = acc {
        *hit_lanes |= 1u8 << lane;
        cur_hit_ts[lane] = b.t;
        if b.blend_group != 0 {
            *any_blend = true;
        }
        let lim = b.t + if b.blend_group != 0 { grid.max_blend_k } else { 0.0 };
        let next_lim = lim.min(max_t);
        if next_lim < cur_t_lims[lane] {
            cur_t_lims[lane] = next_lim;
            return true;
        }
    }
    false
}

/// Analytical sub-pixel silhouette coverage from signed ray-to-surface clearance
/// relative to the pixel cone radius `t * px_cone_rad` (MSAA-grade edges at 1 ray/px).
#[inline]
pub fn compute_analytic_subpixel_coverage(signed_clearance: f32, t: f32, px_cone_rad: f32) -> f32 {
    let foot = (t.max(NEAR_CLIP) * px_cone_rad.max(1e-5)).max(1e-5);
    smoothstep_f32(-foot, foot, signed_clearance)
}

/// 4-wide packet evaluator with per-lane subquad masks, hoisted AVX2/FMA ray registers, and O(1) early-break.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_tile_tspline_row4_lanes(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    max_ts: &[f32; 4],
    active_mask: u8,
    sub_bits: [u16; 4],
    tid: usize,
    soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
    ecc: f32,
    focus: f32,
) -> [Option<TSplineResolvedPixel>; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn eval_inner_avx2(
            ro: [f32; 3],
            rds: &[[f32; 3]; 4],
            max_ts: &[f32; 4],
            active_mask: u8,
            sub_bits: [u16; 4],
            tid: usize,
            soa: &HfTSplineSoA,
            grid: &TSplineTileGrid,
            ecc: f32,
            focus: f32,
        ) -> [Option<TSplineResolvedPixel>; 4] {
            eval_tile_tspline_row4_lanes_impl::<true>(
                ro, rds, max_ts, active_mask, sub_bits, tid, soa, grid, ecc, focus,
            )
        }
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            return unsafe {
                eval_inner_avx2(
                    ro, rds, max_ts, active_mask, sub_bits, tid, soa, grid, ecc, focus,
                )
            };
        }
    }
    eval_tile_tspline_row4_lanes_impl::<false>(
        ro, rds, max_ts, active_mask, sub_bits, tid, soa, grid, ecc, focus,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_tile_tspline_row4_lanes_impl<const USE_AVX2: bool>(
    ro: [f32; 3],
    rds: &[[f32; 3]; 4],
    max_ts: &[f32; 4],
    active_mask: u8,
    sub_bits: [u16; 4],
    tid: usize,
    soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
    ecc: f32,
    focus: f32,
) -> [Option<TSplineResolvedPixel>; 4] {
    let mut bests: [Option<TSplineResolvedPixel>; 4] = [None; 4];
    let cnt = grid.tile_counts[tid] as usize;
    if cnt == 0 || active_mask == 0 {
        return bests;
    }
    let union_sub = (if (active_mask & 1) != 0 { sub_bits[0] } else { 0 })
        | (if (active_mask & 2) != 0 { sub_bits[1] } else { 0 })
        | (if (active_mask & 4) != 0 { sub_bits[2] } else { 0 })
        | (if (active_mask & 8) != 0 { sub_bits[3] } else { 0 });
    if union_sub == 0 {
        return bests;
    }
    let base = tid * MAX_TILE_TSPLINES;
    let foc = focus.abs().max(0.25);
    let s_foc = grid.s_foc;
    let inv_denom = grid.inv_z_denom;
    let mut cur_t_lims = *max_ts;
    let mut hit_lanes = 0u8;
    let mut cur_hit_ts = [0.0_f32; 4];
    let mut any_blend = false;
    let all_same_sub = sub_bits[0] == union_sub
        && sub_bits[1] == union_sub
        && sub_bits[2] == union_sub
        && sub_bits[3] == union_sub;

    #[cfg(target_arch = "x86_64")]
    // SAFETY: `__m128` is SSE2 (baseline x86_64); only used when `USE_AVX2 == true`.
    let (rx, ry, rz, zero, near_v, mut mt_v) = unsafe {
        use std::arch::x86_64::*;
        (
            _mm_set_ps(rds[3][0], rds[2][0], rds[1][0], rds[0][0]),
            _mm_set_ps(rds[3][1], rds[2][1], rds[1][1], rds[0][1]),
            _mm_set_ps(rds[3][2], rds[2][2], rds[1][2], rds[0][2]),
            _mm_setzero_ps(),
            _mm_set1_ps(NEAR_CLIP),
            _mm_loadu_ps(cur_t_lims.as_ptr()),
        )
    };

    for k in 0..cnt {
        let p_sub = grid.patch_submasks[base + k];
        if (p_sub & union_sub) == 0 {
            continue;
        }
        let pidx = grid.tile_ids[base + k] as usize;
        if (hit_lanes & active_mask) == active_mask {
            let max_bk = if any_blend { grid.max_blend_k } else { 0.0 };
            let max_hit_t = cur_hit_ts[0].max(cur_hit_ts[1]).max(cur_hit_ts[2]).max(cur_hit_ts[3]);
            if (grid.patch_min_z[pidx] - max_bk).max(NEAR_CLIP) >= max_hit_t {
                break;
            }
        }
        let lane_active = if all_same_sub {
            active_mask
        } else {
            let mut m = active_mask;
            for lane in 0..4usize {
                if (p_sub & sub_bits[lane]) == 0 {
                    m &= !(1u8 << lane);
                }
            }
            m
        };
        if lane_active == 0 {
            continue;
        }

        let hit_mask = if USE_AVX2 {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn cull_oc_cq_fma(
                    oc_cq: [f32; 4],
                    rx: std::arch::x86_64::__m128,
                    ry: std::arch::x86_64::__m128,
                    rz: std::arch::x86_64::__m128,
                    zero: std::arch::x86_64::__m128,
                    near_v: std::arch::x86_64::__m128,
                    mt_v: std::arch::x86_64::__m128,
                    lane_active: u8,
                ) -> u8 {
                    use std::arch::x86_64::*;
                    let [ocx, ocy, ocz, cq] = oc_cq;
                    let b = _mm_fmadd_ps(
                        _mm_set1_ps(ocx),
                        rx,
                        _mm_fmadd_ps(_mm_set1_ps(ocy), ry, _mm_mul_ps(_mm_set1_ps(ocz), rz)),
                    );
                    let disc = _mm_sub_ps(_mm_mul_ps(b, b), _mm_set1_ps(cq));
                    let ge_zero = _mm_cmpge_ps(disc, zero);
                    let ge_mask = ((_mm_movemask_ps(ge_zero) & 0xF) as u8) & lane_active;
                    if ge_mask == 0 {
                        0u8
                    } else {
                        let sq = _mm_sqrt_ps(_mm_max_ps(disc, zero));
                        let neg_b = _mm_sub_ps(zero, b);
                        let t0 = _mm_sub_ps(neg_b, sq);
                        let t1 = _mm_add_ps(neg_b, sq);
                        let valid = _mm_and_ps(
                            ge_zero,
                            _mm_and_ps(_mm_cmplt_ps(t0, mt_v), _mm_cmpgt_ps(t1, near_v)),
                        );
                        ((_mm_movemask_ps(valid) & 0xF) as u8) & lane_active
                    }
                }
                // SAFETY: caller verified runtime AVX2+FMA before instantiating `USE_AVX2 = true`.
                unsafe {
                    cull_oc_cq_fma(grid.patch_oc_cq[pidx], rx, ry, rz, zero, near_v, mt_v, lane_active)
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                cull_tspline_bounds_4wide(ro, rds, &cur_t_lims, soa, pidx) & lane_active
            }
        } else {
            cull_tspline_bounds_4wide(ro, rds, &cur_t_lims, soa, pidx) & lane_active
        };
        if hit_mask == 0 {
            continue;
        }
        let hit_mask = if soa.kind[pidx] == TSplinePatchKind::RevolutionLathe {
            let [slope_max, cone_h, cone_pad, _] = soa.lathe_cone_params[pidx];
            if hit_mask.count_ones() >= 2 {
                let rej = ray_bounding_cone_reject_4wide(
                    ro,
                    rds,
                    &cur_t_lims,
                    soa.lathe_cone_apex[pidx],
                    soa.lathe_cone_axis[pidx],
                    slope_max,
                    cone_h,
                    cone_pad,
                );
                hit_mask & !rej
            } else {
                let lane = hit_mask.trailing_zeros() as usize;
                if ray_bounding_cone_reject(
                    ro,
                    rds[lane],
                    cur_t_lims[lane],
                    soa.lathe_cone_apex[pidx],
                    soa.lathe_cone_axis[pidx],
                    slope_max,
                    cone_h,
                    cone_pad,
                ) {
                    0
                } else {
                    hit_mask
                }
            }
        } else {
            hit_mask
        };
        if hit_mask == 0 {
            continue;
        }
        let p_bgrp = soa.blend_group[pidx];
        let p_bk = soa.blend_k[pidx].max(0.04);
        let lane_t_lims = compute_packet_lane_t_lims(hit_mask, &bests, max_ts, p_bgrp, p_bk);
        let mut updated_lim = false;
        let lane_n = hit_mask.count_ones();
        let kind = soa.kind[pidx];
        if lane_n >= 2 && kind == TSplinePatchKind::RevolutionLathe {
            let pkt = crate::hf_tspline_simd4::eval_lathe_4wide(
                ro, rds, &lane_t_lims, hit_mask, soa, pidx,
            );
            let mut hm = pkt.hit_mask;
            while hm != 0 {
                let lane = hm.trailing_zeros() as usize;
                hm &= hm - 1;
                let Some(hit) = finish_lathe_hit(
                    ro,
                    rds[lane],
                    lane_t_lims[lane],
                    soa,
                    pidx,
                    pkt.ro_loc,
                    [pkt.rd_x[lane], pkt.rd_y[lane], pkt.rd_z[lane]],
                    pkt.best_t[lane],
                    pkt.best_v[lane],
                    pkt.is_cap[lane] != 0,
                    pkt.cap_y_dir[lane],
                ) else {
                    continue;
                };
                if record_packet_lane_hit(
                    lane, hit, ro, rds[lane], max_ts[lane], soa, grid, pidx, ecc, foc, s_foc,
                    inv_denom, &mut bests, &mut hit_lanes, &mut cur_hit_ts, &mut any_blend,
                    &mut cur_t_lims,
                ) {
                    updated_lim = true;
                }
            }
        } else if lane_n >= 2 && kind == TSplinePatchKind::SweptTube {
            let seed4 = crate::hf_tspline_simd4::eval_swept_tube_4wide_seed(
                ro, rds, &lane_t_lims, hit_mask, soa, pidx,
            );
            let mut hm = seed4.hit_mask;
            while hm != 0 {
                let lane = hm.trailing_zeros() as usize;
                hm &= hm - 1;
                let Some(hit) = intersect_swept_tube_from_seed(
                    ro,
                    rds[lane],
                    lane_t_lims[lane],
                    soa,
                    pidx,
                    seed4.u[lane],
                    seed4.t_est[lane],
                    seed4.did_proj,
                ) else {
                    continue;
                };
                if record_packet_lane_hit(
                    lane, hit, ro, rds[lane], max_ts[lane], soa, grid, pidx, ecc, foc, s_foc,
                    inv_denom, &mut bests, &mut hit_lanes, &mut cur_hit_ts, &mut any_blend,
                    &mut cur_t_lims,
                ) {
                    updated_lim = true;
                }
            }
        } else if lane_n >= 2
            && kind == TSplinePatchKind::SurfaceSheet
            && soa.lathe_r9[pidx][0] < 1e-6
            && soa.lathe_r9[pidx][4] != 0.0
        {
            let sh4 = crate::hf_tspline_simd4::eval_surface_sheet_4wide_planar(
                ro, rds, &lane_t_lims, hit_mask, soa, pidx,
            );
            let mut hm = sh4.hit_mask;
            if hm != 0 {
                let p0 = soa.cp0[pidx];
                let e10 = sub3(soa.cp1[pidx], p0);
                let e01 = sub3(soa.cp2[pidx], p0);
                let n_base = soa.ax_y[pidx];
                let camber = soa.radii[pidx][0];
                let curl = soa.radii[pidx][1];
                let profile_kind = soa.radii[pidx][3].round() as i32;
                while hm != 0 {
                    let lane = hm.trailing_zeros() as usize;
                    hm &= hm - 1;
                    let Some(hit) = finish_surface_sheet_hit(
                        ro, rds[lane], lane_t_lims[lane], soa, pidx, sh4.t0[lane], sh4.u[lane],
                        sh4.v[lane], sh4.den[lane], n_base, e10, e01, camber, curl, profile_kind,
                    ) else {
                        continue;
                    };
                    if record_packet_lane_hit(
                        lane, hit, ro, rds[lane], max_ts[lane], soa, grid, pidx, ecc, foc, s_foc,
                        inv_denom, &mut bests, &mut hit_lanes, &mut cur_hit_ts, &mut any_blend,
                        &mut cur_t_lims,
                    ) {
                        updated_lim = true;
                    }
                }
            }
        } else {
            let mut hm = hit_mask;
            while hm != 0 {
                let lane = hm.trailing_zeros() as usize;
                hm &= hm - 1;
                let t_lim = lane_t_lims[lane];
                let hit_opt = if kind == TSplinePatchKind::RevolutionLathe {
                    intersect_revolution_lathe_impl::<false, false>(ro, rds[lane], t_lim, soa, pidx)
                } else {
                    intersect_tspline_patch_no_sphere(ro, rds[lane], t_lim, soa, pidx)
                };
                let Some(hit) = hit_opt else {
                    continue;
                };
                if record_packet_lane_hit(
                    lane, hit, ro, rds[lane], max_ts[lane], soa, grid, pidx, ecc, foc, s_foc,
                    inv_denom, &mut bests, &mut hit_lanes, &mut cur_hit_ts, &mut any_blend,
                    &mut cur_t_lims,
                ) {
                    updated_lim = true;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if USE_AVX2 && updated_lim {
            // SAFETY: `cur_t_lims` is a valid 4-element `f32` array.
            mt_v = unsafe { std::arch::x86_64::_mm_loadu_ps(cur_t_lims.as_ptr()) };
        }
    }

    bests
}

#[cfg(test)]
mod analytic_coverage_tests {
    use super::compute_analytic_subpixel_coverage;

    #[test]
    fn analytic_subpixel_coverage_is_monotonic_unit_interval() {
        let mut prev = compute_analytic_subpixel_coverage(-0.25, 10.0, 0.002);
        assert!(prev >= 0.0 && prev <= 1.0);
        assert!(prev < 0.05);
        for step in -20..=20 {
            let clr = (step as f32) * 0.002;
            let cov = compute_analytic_subpixel_coverage(clr, 10.0, 0.002);
            assert!(cov >= 0.0 && cov <= 1.0, "cov out of range: {cov}");
            assert!(cov + 1e-6 >= prev, "non-monotonic at clr={clr}: {cov} < {prev}");
            prev = cov;
        }
        assert!(prev > 0.95);
    }
}

