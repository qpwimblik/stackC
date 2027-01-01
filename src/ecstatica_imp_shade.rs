//! Implicit surface sub-2x2 quad resolver and hyper-focal PBR pixel shader (`ecstatica_imp_shade`).
//!
//! Extracted from `ecstatica_tspline_pass` to keep every module under the 2200 non-test LOC
//! ceiling with zero dependency cycles and zero `.unwrap()` calls.

use std::f32::consts::PI;

use crate::ecstatica_core::{
    add3, cross3, dot3, mix3, mul3, norm3, smoothstep_f32, sub3, CameraFrame, LanternLight,
    RenderParams, SendSlicePtr, FAR_VIEW_DIST, NEAR_CLIP,
};
use crate::ecstatica_env::{fast_exp_neg_f32, sample_studio_env_refl};
use crate::hf_implicit_models::{HfImplicitHit, HfImplicitMat, HfImplicitPrecomp};
use crate::hyperfocal::{
    hf_aerial_perspective_fast_f32, hf_asinh_fast_f32, hf_clip_guard_f32, hf_hair_marschner_lobe,
};

#[derive(Clone, Copy)]
pub(crate) struct ImpGuideSample {
    pub(crate) hit: Option<HfImplicitHit>,
    pub(crate) near: bool,
    pub(crate) normal: [f32; 3],
    pub(crate) ao: f32,
    pub(crate) sh: f32,
    pub(crate) ao_valid: bool,
}

impl ImpGuideSample {
    pub(crate) const EMPTY: Self = Self {
        hit: None,
        near: false,
        normal: [0.0, 1.0, 0.0],
        ao: 1.0,
        sh: 1.0,
        ao_valid: false,
    };
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_imp_sub2_quad(
    pre: &HfImplicitPrecomp,
    cam: &CameraFrame,
    z_unified_ptr: SendSlicePtr<f32>,
    ro: [f32; 3],
    ro_c: [f32; 3],
    ro_c2: f32,
    br2: f32,
    guide_k: f32,
    warm_range: Option<(f32, f32)>,
    s00: ImpGuideSample,
    s10: ImpGuideSample,
    s01: ImpGuideSample,
    s11: ImpGuideSample,
    px0: usize,
    py0: usize,
    w: usize,
    h: usize,
) -> [(Option<HfImplicitHit>, [f32; 3], Option<(f32, f32)>); 16] {
    #[derive(Clone, Copy)]
    struct Pt2 {
        hit: Option<HfImplicitHit>,
        n: [f32; 3],
        near: bool,
    }
    let from_gs = |g: ImpGuideSample| Pt2 { hit: g.hit, n: g.normal, near: g.near };
    let mk_pt = |px: usize, py: usize| -> Pt2 {
        let rd = cam.ray_dir_px(px, py);
        // SAFETY: exclusive tile pixel ownership during pass C.
        let cur_z = unsafe { *z_unified_ptr.get_mut(py * w + px) };
        let (t_enter, t_exit) = if let Some((wt0, wt1)) = warm_range {
            (wt0.max(NEAR_CLIP), wt1.min(cur_z))
        } else {
            let b = dot3(ro_c, rd);
            let c = ro_c2 - br2;
            let disc = b * b - c;
            if disc <= 0.0 {
                return Pt2 { hit: None, n: [0.0; 3], near: false };
            }
            let sq = disc.sqrt();
            ((-b - sq).max(NEAR_CLIP), (-b + sq).min(FAR_VIEW_DIST).min(cur_z))
        };
        if t_enter >= t_exit {
            return Pt2 { hit: None, n: [0.0; 3], near: false };
        }
        let (gh, near_g) = pre.march_guide_hit(ro, rd, t_enter, t_exit, guide_k * 0.95);
        if let Some(eh) = gh {
            let ep = add3(ro, mul3(rd, eh.dist));
            let en = pre.calc_normal_for_mat(ep, eh.dist, eh.mat_tag);
            Pt2 { hit: Some(eh), n: en, near: true }
        } else {
            Pt2 { hit: None, n: [0.0; 3], near: near_g }
        }
    };
    let mut sub_res = [(None, [0.0; 3], None); 16];
    let p20 = mk_pt(px0 + 2, py0);
    let p02 = mk_pt(px0, py0 + 2);
    let p22 = mk_pt(px0 + 2, py0 + 2);
    let p42 = mk_pt((px0 + 4).min(w - 1), py0 + 2);
    let p24 = mk_pt(px0 + 2, (py0 + 4).min(h - 1));
    let sub_quads = [
        (0usize, 0usize, from_gs(s00), p20, p02, p22, Some((s00.ao, s00.sh))),
        (2, 0, p20, from_gs(s10), p22, p42, None),
        (0, 2, p02, p22, from_gs(s01), p24, None),
        (2, 2, p22, p42, p24, from_gs(s11), None),
    ];
    for &(ox, oy, q00, q10, q01, q11, ao_c) in &sub_quads {
        if let Some(ch) = q00.hit {
            sub_res[oy * 4 + ox] = (Some(ch), q00.n, ao_c);
        }
        if q00.hit.is_none()
            && q10.hit.is_none()
            && q01.hit.is_none()
            && q11.hit.is_none()
            && !q00.near
            && !q10.near
            && !q01.near
            && !q11.near
        {
            continue;
        }
        let mut sub_smooth = false;
        let mut very_smooth = false;
        let mut sub_warm: Option<(f32, f32)> = None;
        let mut smat = 0u16;
        if let (Some(a), Some(b), Some(c), Some(d)) = (q00.hit, q10.hit, q01.hit, q11.hit) {
            let min_t = a.dist.min(b.dist).min(c.dist).min(d.dist);
            let max_t = a.dist.max(b.dist).max(c.dist).max(d.dist);
            let dt = max_t - min_t;
            if dt < 0.85 {
                sub_warm = Some(((min_t - 0.14).max(NEAR_CLIP), (max_t + 0.14).min(FAR_VIEW_DIST)));
            }
            let max_dt = if matches!(a.mat_tag, 1 | 2 | 22 | 34 | 35) { 0.45 } else { 0.22 };
            let min_dot = if a.mat_tag == 21 { 0.62 } else { 0.78 };
            let d0 = dot3(q00.n, q11.n);
            let d1 = dot3(q10.n, q01.n);
            if a.mat_tag == b.mat_tag
                && a.mat_tag == c.mat_tag
                && a.mat_tag == d.mat_tag
                && dt < max_dt
                && d0 > min_dot
                && d1 > min_dot
            {
                sub_smooth = true;
                smat = a.mat_tag;
                if dt < 0.10 && d0 > 0.90 && d1 > 0.90 {
                    very_smooth = true;
                }
            }
        }
        for &(lx, ly) in &[(1usize, 0usize), (0usize, 1usize), (1usize, 1usize)] {
            let px = px0 + ox + lx;
            let py = py0 + oy + ly;
            let rd = cam.ray_dir_px(px, py);
            // SAFETY: exclusive tile pixel ownership during pass C.
            let cur_z = unsafe { *z_unified_ptr.get_mut(py * w + px) };
            if sub_smooth {
                if let (Some(a), Some(b), Some(c), Some(d)) = (q00.hit, q10.hit, q01.hit, q11.hit) {
                    let fx2 = (lx as f32) * 0.5;
                    let fy2 = (ly as f32) * 0.5;
                    let t_bi = (1.0 - fy2) * ((1.0 - fx2) * a.dist + fx2 * b.dist)
                        + fy2 * ((1.0 - fx2) * c.dist + fx2 * d.dist);
                    if t_bi >= cur_z {
                        continue;
                    }
                    let n_bi = norm3([
                        (1.0 - fy2) * ((1.0 - fx2) * q00.n[0] + fx2 * q10.n[0])
                            + fy2 * ((1.0 - fx2) * q01.n[0] + fx2 * q11.n[0]),
                        (1.0 - fy2) * ((1.0 - fx2) * q00.n[1] + fx2 * q10.n[1])
                            + fy2 * ((1.0 - fx2) * q01.n[1] + fx2 * q11.n[1]),
                        (1.0 - fy2) * ((1.0 - fx2) * q00.n[2] + fx2 * q10.n[2])
                            + fy2 * ((1.0 - fx2) * q01.n[2] + fx2 * q11.n[2]),
                    ]);
                    let skip_snap = very_smooth || matches!(smat, 1 | 2 | 21 | 22 | 30 | 34 | 35 | 38);
                    let h_out = if skip_snap {
                        let mut bh = a;
                        bh.dist = t_bi;
                        bh.local_p = add3(ro, mul3(rd, t_bi));
                        bh.aux = (1.0 - fy2) * ((1.0 - fx2) * a.aux + fx2 * b.aux)
                            + fy2 * ((1.0 - fx2) * c.aux + fx2 * d.aux);
                        bh
                    } else if let Some(sh) = pre.march_snapped(ro, rd, (t_bi - 0.020).max(NEAR_CLIP), cur_z) {
                        sh
                    } else {
                        let mut bh = a;
                        bh.dist = t_bi;
                        bh
                    };
                    sub_res[(oy + ly) * 4 + (ox + lx)] = (Some(h_out), n_bi, None);
                }
            } else {
                let b = dot3(ro_c, rd);
                let c = ro_c2 - br2;
                let disc = b * b - c;
                if disc <= 0.0 {
                    continue;
                }
                let sq = disc.sqrt();
                let te_full = (-b - sq).max(NEAR_CLIP);
                let tx_full = (-b + sq).min(FAR_VIEW_DIST);
                if te_full >= tx_full || te_full >= cur_z {
                    continue;
                }
                let z_cap = tx_full.min(cur_z);
                let hit_opt = if let Some((wt0, wt1)) = sub_warm {
                    let ws = wt0.max(te_full);
                    let we = wt1.min(z_cap);
                    if ws < we {
                        pre.march(ro, rd, ws, we).or_else(|| pre.march(ro, rd, te_full, z_cap))
                    } else {
                        pre.march(ro, rd, te_full, z_cap)
                    }
                } else {
                    pre.march(ro, rd, te_full, z_cap)
                };
                if let Some(eh) = hit_opt {
                    let ep = add3(ro, mul3(rd, eh.dist));
                    let en = pre.calc_normal_for_mat(ep, eh.dist, eh.mat_tag);
                    sub_res[(oy + ly) * 4 + (ox + lx)] = (Some(eh), en, None);
                }
            }
        }
    }
    sub_res
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn shade_implicit_hit_pixel(
    p: [f32; 3],
    rd: [f32; 3],
    t_hit: f32,
    mat: &HfImplicitMat,
    ao: f32,
    sh: f32,
    ndl_raw: f32,
    foc: f32,
    gnd_col: [f32; 3],
    aerial_col: [f32; 3],
    inv_pi: f32,
    coc_scale: f32,
    inv_asinh_far: f32,
    cam: &CameraFrame,
    rp: &RenderParams,
    lanterns: &[LanternLight],
) -> [f32; 4] {
    let mn = mat.normal;
    let malb = mat.albedo;
    let r_aa = mat.rough.clamp(0.025, 0.96);
    let mmetal = mat.metal;
    let clearcoat = mat.clearcoat;
    let v = mul3(rd, -1.0);
    let ndl = ndl_raw.max(0.0);
    let ndv_raw = dot3(mn, v);
    let ndv = ndv_raw.max(0.001);
    let f0 = mix3([0.04, 0.04, 0.04], malb, mmetal);

    let mut col = if ndl > 0.0 {
        let h_vec = norm3(add3(v, rp.sun_dir));
        let ndh = dot3(mn, h_vec).max(0.0);
        let vdh = dot3(v, h_vec).clamp(0.0, 1.0);

        let a = r_aa * r_aa;
        let a2 = a * a;
        let den = (ndh * ndh) * (a2 - 1.0) + 1.0;
        let d_ggx = a2 / (PI * den * den).max(1e-12);
        let om = 1.0 - vdh;
        let om5 = om * om * om * om * om;
        let fres = [f0[0] + (1.0 - f0[0]) * om5, f0[1] + (1.0 - f0[1]) * om5, f0[2] + (1.0 - f0[2]) * om5];
        let k_g = (r_aa + 1.0) * (r_aa + 1.0) * 0.125;
        let vis = 0.25 / ((ndv * (1.0 - k_g) + k_g) * (ndl * (1.0 - k_g) + k_g)).max(2.5e-4);
        let ggx_term = d_ggx * vis;
        let mut spec = [
            (fres[0] * ggx_term).min(4.2),
            (fres[1] * ggx_term).min(4.2),
            (fres[2] * ggx_term).min(4.2),
        ];
        if clearcoat > 0.02 {
            const CC_A2: f32 = 0.042 * 0.042 * 0.042 * 0.042;
            let cc_den = (ndh * ndh) * (CC_A2 - 1.0) + 1.0;
            let cc_d = CC_A2 / (PI * cc_den * cc_den).max(1e-12);
            let cc_val = (cc_d * (0.04 + 0.96 * om5) * 0.28 * clearcoat).min(3.5);
            spec[0] += cc_val;
            spec[1] += cc_val;
            spec[2] += cc_val;
        }
        if mat.hair_aniso {
            let up_h = if mn[1].abs() > 0.94 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let hair_t = norm3(cross3(mn, up_h));
            let (r_spec, trt_sheen) = hf_hair_marschner_lobe(dot3(hair_t, h_vec), ndv, rp.ecc, rp.focus);
            spec[0] += r_spec * 0.05 + malb[0] * trt_sheen * 0.22;
            spec[1] += r_spec * 0.04 + malb[1] * trt_sheen * 0.16;
            spec[2] += r_spec * 0.03 + malb[2] * trt_sheen * 0.10;
        }
        let direct_w = sh;
        [
            (((1.0 - fres[0]) * (1.0 - mmetal) * malb[0] * inv_pi + spec[0]) * rp.sun_col[0] * ndl) * direct_w,
            (((1.0 - fres[1]) * (1.0 - mmetal) * malb[1] * inv_pi + spec[1]) * rp.sun_col[1] * ndl) * direct_w,
            (((1.0 - fres[2]) * (1.0 - mmetal) * malb[2] * inv_pi + spec[2]) * rp.sun_col[2] * ndl) * direct_w,
        ]
    } else {
        [0.0; 3]
    };

    let h_warp = (0.5 + 0.5 * hf_asinh_fast_f32(mn[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
    let sky_amb = mix3(rp.sky_horizon, rp.sky_zenith, (h_warp * 0.82).clamp(0.0, 1.0));
    let amb = mul3(mix3(gnd_col, sky_amb, smoothstep_f32(-0.15, 0.85, h_warp)), 0.48);
    let m_diff = 1.0 - mmetal;
    col[0] += malb[0] * amb[0] * m_diff * ao;
    col[1] += malb[1] * amb[1] * m_diff * ao;
    col[2] += malb[2] * amb[2] * m_diff * ao;

    let env_gloss = ((1.0 - r_aa) * (1.0 - r_aa) + clearcoat * 0.58).clamp(0.0, 1.35);
    if env_gloss > 0.06 {
        let refl_dir = sub3(mul3(mn, 2.0 * ndv_raw), v);
        let env_refl = sample_studio_env_refl(refl_dir, rp);
        let ibl_spec_col = mix3(env_refl, amb, r_aa * r_aa);
        let om_v = 1.0 - ndv;
        let om_v2 = om_v * om_v;
        let om_v5 = om_v2 * om_v2 * om_v;
        let hair_damp = if mat.hair_aniso { 0.14 } else { 1.0 };
        let cc_boost = 1.0 + clearcoat * 0.72;
        let f_env_r = f0[0] + ((1.0 - r_aa).max(f0[0]) - f0[0]) * om_v5;
        let f_env_g = f0[1] + ((1.0 - r_aa).max(f0[1]) - f0[1]) * om_v5;
        let f_env_b = f0[2] + ((1.0 - r_aa).max(f0[2]) - f0[2]) * om_v5;
        col[0] += f_env_r * ibl_spec_col[0] * cc_boost * hair_damp * ao;
        col[1] += f_env_g * ibl_spec_col[1] * cc_boost * hair_damp * ao;
        col[2] += f_env_b * ibl_spec_col[2] * cc_boost * hair_damp * ao;
    }

    if mat.sss > 0.01 {
        let wrap = ((ndl_raw + 0.48) / 1.48).max(0.0);
        let back_dot = dot3(v, mul3(add3(rp.sun_dir, mul3(mn, 0.35)), -1.0)).max(0.0);
        let back = back_dot * back_dot * back_dot;
        let tb = (ndl_raw - 0.12) * 2.6;
        let term_band = fast_exp_neg_f32(tb * tb);
        let s_str = mat.sss * (wrap * 0.22 + back * 0.52 + term_band * 0.16) * (0.45 + 0.55 * ao);
        let (sr, sg, sb) = if mat.foliage_backlit {
            (0.95, 1.24, 0.48)
        } else if mat.skin_sss {
            (1.30, 0.72, 0.50)
        } else {
            (1.0, 1.0, 1.0)
        };
        col[0] += malb[0] * rp.sun_col[0] * s_str * sr;
        col[1] += malb[1] * rp.sun_col[1] * s_str * sg;
        col[2] += malb[2] * rp.sun_col[2] * s_str * sb;
    }

    if !lanterns.is_empty() {
        let shine = (28.0 + 96.0 * (1.0 - r_aa) + clearcoat * 72.0).clamp(16.0, 180.0);
        let l_spec_gain = if clearcoat > 0.02 || mmetal > 0.05 || r_aa < 0.74 {
            (0.045 * (1.0 - r_aa * 0.85) + 0.24 * clearcoat + 0.30 * mmetal).max(0.0)
        } else {
            0.0
        };
        let l_diff_w = (1.0 - 0.5 * mmetal) * 0.40;
        for lt in lanterns {
            let dl = sub3(lt.pos, p);
            let d2 = dot3(dl, dl);
            if d2 < lt.radius * lt.radius {
                let d = d2.sqrt().max(0.1);
                let ldir = mul3(dl, 1.0 / d);
                let w_f = 1.0 - d / lt.radius;
                let att = (w_f * w_f) * lt.intensity / (1.0 + 0.08 * d2);
                let l_ndl_raw = dot3(mn, ldir);
                let l_ndl = (l_ndl_raw + 0.22).max(0.0) / 1.22;
                let l_spec = if l_spec_gain > 0.0 && l_ndl_raw > 0.0 {
                    let lh = norm3(add3(v, ldir));
                    let ndlh = dot3(mn, lh);
                    if ndlh > 0.35 {
                        (ndlh.powf(shine) * l_spec_gain * l_ndl_raw).min(3.0)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let sp_tint = mix3([1.0, 1.0, 1.0], f0, mmetal);
                col[0] += (malb[0] * l_ndl * l_diff_w + sp_tint[0] * l_spec) * lt.col[0] * att * ao;
                col[1] += (malb[1] * l_ndl * l_diff_w + sp_tint[1] * l_spec) * lt.col[1] * att * ao;
                col[2] += (malb[2] * l_ndl * l_diff_w + sp_tint[2] * l_spec) * lt.col[2] * att * ao;
            }
        }
    }

    let fog_dist = hf_clip_guard_f32(t_hit, NEAR_CLIP, FAR_VIEW_DIST, rp.focus);
    let (mist_t, aerial_t) = hf_aerial_perspective_fast_f32(
        fog_dist, p[1].max(0.0), rp.fog_density, rp.ecc, rp.focus, inv_asinh_far,
    );
    let fogged = mix3(mix3(col, aerial_col, aerial_t), rp.fog_col, mist_t);
    let z_cam = (t_hit * dot3(rd, cam.fwd)).max(NEAR_CLIP);
    let coc = ((z_cam - rp.focal_dist) / z_cam) * coc_scale;
    [fogged[0], fogged[1], fogged[2], (coc * 95.0 * rp.dof_strength).clamp(-1.0, 1.0)]
}
