//! Implicit surface & closed-form analytic Hyper-Focal T-Spline tile shading passes (ecstatica_tspline_pass).

use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use crate::ecstatica_core::*;
use crate::ecstatica_env::eval_analytic_shadow_and_ao_capped;
use crate::ecstatica_imp_shade::{resolve_imp_sub2_quad, shade_implicit_hit_pixel, ImpGuideSample};
use crate::ecstatica_track::{snake8_tile_key, EllipsoidSoA, TileGrid};
use crate::hf_implicit_models::{HfImplicitHit, HfImplicitPass, HfImplicitPrecomp};
use crate::hf_tspline_analytic::{
    eval_tile_tspline_pixel, eval_tile_tspline_row4, eval_tile_tspline_row4_lanes,
    shade_tspline_8x8_bilinear_fill, shade_tspline_hyperfocal, HfTSplineSoA, TSplineMatTag,
    TSplineRenderStats, TSplineResolvedPixel, TSplineTileGrid,
};
#[cfg(test)]
use crate::hyperfocal::hf_asinh_fast_f32;

#[derive(Clone, Copy, Debug, Default)]
pub struct ImpPassStats {
    pub guide_ms: f64,
    pub fill_ms: f64,
    pub tile_ms: f64,
    pub max_tile_ms: f64,
    pub smooth_quads: u32,
    pub total_active_quads: u32,
    pub active_tiles: u32,
    pub total_tiles: u32,
}

pub(crate) struct HfImplicitGuidePre {
    pre: HfImplicitPrecomp,
    tile_jobs_n: usize,
    active_tile_n: usize,
    guide_ms: f64,
    fill_ms: f64,
}

pub(crate) struct ImpPassState {
    pub imp_guide: Vec<ImpGuideSample>,
    pub imp_guide_w: usize,
    pub imp_guide_h: usize,
    pub imp_tile_jobs: Vec<(u16, u8, u8)>,
    pub last_imp_stats: ImpPassStats,
}

impl ImpPassState {
    pub fn new(w: usize, h: usize, tiles_n: usize) -> Self {
        let tw = w.div_ceil(TILE_SIZE) * 4 + 1;
        let th = h.div_ceil(TILE_SIZE) * 4 + 1;
        Self {
            imp_guide: vec![ImpGuideSample::EMPTY; tw * th],
            imp_guide_w: tw,
            imp_guide_h: th,
            imp_tile_jobs: Vec::with_capacity(tiles_n),
            last_imp_stats: ImpPassStats::default(),
        }
    }

    pub fn resize(&mut self, w: usize, h: usize) {
        self.resize_imp_pass(w, h);
    }

    fn resize_imp_pass(&mut self, w: usize, h: usize) {
        let tw = w.div_ceil(TILE_SIZE) * 4 + 1;
        let th = h.div_ceil(TILE_SIZE) * 4 + 1;
        self.imp_guide_w = tw;
        self.imp_guide_h = th;
        self.imp_guide.resize(tw * th, ImpGuideSample::EMPTY);
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepass_hf_implicit_guide(
    ist: &mut ImpPassState,
    mesh_tile_full: &mut [u8],
    pool: &ParallelPool,
    cam: &CameraFrame,
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    rp: &RenderParams,
    imp: &HfImplicitPass,
) -> Option<HfImplicitGuidePre> {
    let w = cam.w;
    let h = cam.h;
    let tiles_x = grid.tiles_x;
    let tiles_y = grid.tiles_y;
    let pre = HfImplicitPrecomp::new(imp);

    // Conservative screen-space tile bounding box for the implicit hero sphere
    let rel = sub3(pre.bound_center, cam.eye);
    let cz_b = dot3(rel, cam.fwd);
    let rx_b = dot3(rel, cam.right);
    let ry_b = dot3(rel, cam.up);
    let (tx0, tx1, ty0, ty1) = if cz_b <= pre.bound_radius + NEAR_CLIP {
        (0usize, tiles_x.saturating_sub(1), 0usize, tiles_y.saturating_sub(1))
    } else {
        let z_safe = (cz_b - pre.bound_radius).max(0.25);
        let inv_zx = 1.0 / (z_safe * cam.aspect * cam.tan_half_fov);
        let inv_zy = 1.0 / (z_safe * cam.tan_half_fov);
        let cx_n = rx_b * (1.0 / (cz_b * cam.aspect * cam.tan_half_fov));
        let cy_n = ry_b * (1.0 / (cz_b * cam.tan_half_fov));
        let rad_x = (pre.bound_radius * 1.18) * inv_zx;
        let rad_y = (pre.bound_radius * 1.18) * inv_zy;
        let x_min = (((cx_n - rad_x) * 0.5 + 0.5) * (w as f32)).floor() as isize;
        let x_max = (((cx_n + rad_x) * 0.5 + 0.5) * (w as f32)).ceil() as isize;
        let y_min = ((0.5 - (cy_n + rad_y) * 0.5) * (h as f32)).floor() as isize;
        let y_max = ((0.5 - (cy_n - rad_y) * 0.5) * (h as f32)).ceil() as isize;
        let x0u = (x_min.clamp(0, w as isize - 1) as usize) / TILE_SIZE;
        let x1u = (x_max.clamp(0, w as isize - 1) as usize) / TILE_SIZE;
        let y0u = (y_min.clamp(0, h as isize - 1) as usize) / TILE_SIZE;
        let y1u = (y_max.clamp(0, h as isize - 1) as usize) / TILE_SIZE;
        (x0u, x1u.min(tiles_x - 1), y0u, y1u.min(tiles_y - 1))
    };
    if tx0 > tx1 || ty0 > ty1 {
        return None;
    }
    let span_tx = tx1 - tx0 + 1;
    let span_ty = ty1 - ty0 + 1;
    let tile_jobs_n = span_tx * span_ty;

    let gw = ist.imp_guide_w;
    let gh = ist.imp_guide_h;
    let gx0 = tx0 * 4;
    let gx1 = ((tx1 + 1) * 4).min(gw - 1);
    let gy0 = ty0 * 4;
    let gy1 = ((ty1 + 1) * 4).min(gh - 1);
    let span_gy = gy1 - gy0 + 1;

    let has_soa_caster = soa.count > 0 && soa.cast_shadow.iter().any(|&c| c != 0);
    let bc = pre.bound_center;
    let br2 = pre.bound_radius * pre.bound_radius;
    let ro = cam.eye;
    let ro_c = sub3(ro, bc);
    let ro_c2 = dot3(ro_c, ro_c);
    let fov_rad_px = 2.0 * cam.tan_half_fov / (h.max(1) as f32);
    let guide_k = 2.4 * fov_rad_px;

    let t_pass_a0 = Instant::now();
    let guide_ms;
    let fill_ms;
    {
        let imp_ptr = SendSlicePtr::new(&mut ist.imp_guide);

        // Pass A: Evaluate shared global step=4 guide grid BEFORE background shading
        pool.par_for(span_gy, 1, |js, je| {
            for r_i in js..je {
                let gy = gy0 + r_i;
                let cy = (gy * 4).min(h - 1);
                let even_y = (gy & 1) == 0;
                for gx in gx0..=gx1 {
                    let mut sample = ImpGuideSample::EMPTY;
                    let cx = (gx * 4).min(w - 1);
                    let rd = cam.ray_dir_px(cx, cy);
                    let b = dot3(ro_c, rd);
                    let c = ro_c2 - br2;
                    let disc = b * b - c;
                    if disc > 0.0 {
                        let sq = disc.sqrt();
                        let te = (-b - sq).max(NEAR_CLIP);
                        let tx_e = (-b + sq).min(FAR_VIEW_DIST);
                        if te < tx_e {
                            let (g_hit, g_near) = pre.march_guide_hit(ro, rd, te, tx_e, guide_k * 1.9);
                            sample.near = g_near;
                            if let Some(gh_hit) = g_hit {
                                let gp = add3(ro, mul3(rd, gh_hit.dist));
                                let gn = pre.calc_normal_for_mat(gp, gh_hit.dist, gh_hit.mat_tag);
                                sample.hit = Some(gh_hit);
                                sample.near = true;
                                sample.normal = gn;
                                if gh_hit.mat_tag == 38 {
                                    sample.ao = 0.92;
                                    sample.sh = 0.90;
                                    sample.ao_valid = true;
                                } else {
                                    let is_base = matches!(gh_hit.mat_tag, 1 | 2 | 22 | 34 | 35);
                                    if !is_base || (even_y && (gx & 1) == 0) {
                                        let ao_v = pre.calc_ao(gp, gn);
                                        let sh_v = if dot3(gn, rp.sun_dir) > -0.08 {
                                            pre.soft_shadow(gp, rp.sun_dir, 14.0)
                                        } else {
                                            0.18
                                        };
                                        let (e_sh, e_ao) = if has_soa_caster {
                                            eval_analytic_shadow_and_ao_capped(gp, gn, soa, grid, rp.sun_dir, 0, 4)
                                        } else {
                                            (1.0, 1.0)
                                        };
                                        sample.ao = ao_v.min(e_ao);
                                        sample.sh = sh_v.min(e_sh);
                                        sample.ao_valid = true;
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        imp_ptr.write(gy * gw + gx, sample);
                    }
                }
            }
        });
        guide_ms = t_pass_a0.elapsed().as_secs_f64() * 1000.0;
        let t_pass_b0 = Instant::now();

        let eval_odd_ao = |gx: usize, gy: usize, gh_hit: HfImplicitHit, gn: [f32; 3]| -> (f32, f32) {
            let cx = (gx * 4).min(w - 1);
            let cy = (gy * 4).min(h - 1);
            let rdc = cam.ray_dir_px(cx, cy);
            let gp = add3(ro, mul3(rdc, gh_hit.dist));
            let ao_v = pre.calc_ao(gp, gn);
            let sh_v = if dot3(gn, rp.sun_dir) > -0.08 {
                pre.soft_shadow(gp, rp.sun_dir, 14.0)
            } else {
                0.18
            };
            let (e_sh, e_ao) = if has_soa_caster {
                eval_analytic_shadow_and_ao_capped(gp, gn, soa, grid, rp.sun_dir, 0, 4)
            } else {
                (1.0, 1.0)
            };
            (ao_v.min(e_ao), sh_v.min(e_sh))
        };

        // Pass B1: Parallel horizontal midpoints on even rows (disjoint row writes)
        let n_even_rows = (gy1 - gy0) / 2 + 1;
        pool.par_for(n_even_rows, 1, |js, je| {
            for r_i in js..je {
                let gy = gy0 + r_i * 2;
                let r_off = gy * gw;
                let mut gx = gx0 + 1;
                while gx < gx1 {
                    let s = unsafe { *imp_ptr.get_mut(r_off + gx) };
                    if !s.ao_valid {
                        if let Some(gh_hit) = s.hit {
                            let sl = unsafe { *imp_ptr.get_mut(r_off + gx - 1) };
                            let sr = unsafe { *imp_ptr.get_mut(r_off + gx + 1) };
                            let (ao_f, sh_f) = if sl.ao_valid
                                && sr.ao_valid
                                && sl.hit.is_some_and(|h_l| h_l.mat_tag == gh_hit.mat_tag)
                                && sr.hit.is_some_and(|h_r| h_r.mat_tag == gh_hit.mat_tag)
                            {
                                ((sl.ao + sr.ao) * 0.5, (sl.sh + sr.sh) * 0.5)
                            } else {
                                eval_odd_ao(gx, gy, gh_hit, s.normal)
                            };
                            unsafe {
                                let ptr = imp_ptr.get_mut(r_off + gx);
                                ptr.ao = ao_f;
                                ptr.sh = sh_f;
                                ptr.ao_valid = true;
                            }
                        }
                    }
                    gx += 2;
                }
            }
        });

        // Pass B2: Parallel vertical midpoints & interior centers on odd rows (reads completed even rows only)
        let n_odd_rows = (gy1 - gy0) / 2;
        pool.par_for(n_odd_rows, 1, |js, je| {
            for r_i in js..je {
                let gy = gy0 + r_i * 2 + 1;
                let r_off = gy * gw;
                let r_up = (gy - 1) * gw;
                let r_dn = (gy + 1) * gw;
                for gx in gx0..=gx1 {
                    let s = unsafe { *imp_ptr.get_mut(r_off + gx) };
                    if !s.ao_valid {
                        if let Some(gh_hit) = s.hit {
                            let (ao_f, sh_f) = if (gx & 1) == 0 {
                                let su = unsafe { *imp_ptr.get_mut(r_up + gx) };
                                let sd = unsafe { *imp_ptr.get_mut(r_dn + gx) };
                                if su.ao_valid
                                    && sd.ao_valid
                                    && su.hit.is_some_and(|h_u| h_u.mat_tag == gh_hit.mat_tag)
                                    && sd.hit.is_some_and(|h_d| h_d.mat_tag == gh_hit.mat_tag)
                                {
                                    ((su.ao + sd.ao) * 0.5, (su.sh + sd.sh) * 0.5)
                                } else {
                                    eval_odd_ao(gx, gy, gh_hit, s.normal)
                                }
                            } else {
                                let c0 = unsafe { *imp_ptr.get_mut(r_up + gx - 1) };
                                let c1 = unsafe { *imp_ptr.get_mut(r_up + gx + 1) };
                                let c2 = unsafe { *imp_ptr.get_mut(r_dn + gx - 1) };
                                let c3 = unsafe { *imp_ptr.get_mut(r_dn + gx + 1) };
                                if c0.ao_valid
                                    && c1.ao_valid
                                    && c2.ao_valid
                                    && c3.ao_valid
                                    && c0.hit.is_some_and(|h0| h0.mat_tag == gh_hit.mat_tag)
                                    && c1.hit.is_some_and(|h1| h1.mat_tag == gh_hit.mat_tag)
                                    && c2.hit.is_some_and(|h2| h2.mat_tag == gh_hit.mat_tag)
                                    && c3.hit.is_some_and(|h3| h3.mat_tag == gh_hit.mat_tag)
                                {
                                    ((c0.ao + c1.ao + c2.ao + c3.ao) * 0.25, (c0.sh + c1.sh + c2.sh + c3.sh) * 0.25)
                                } else {
                                    eval_odd_ao(gx, gy, gh_hit, s.normal)
                                }
                            };
                            unsafe {
                                let ptr = imp_ptr.get_mut(r_off + gx);
                                ptr.ao = ao_f;
                                ptr.sh = sh_f;
                                ptr.ao_valid = true;
                            }
                        }
                    }
                }
            }
        });
        fill_ms = t_pass_b0.elapsed().as_secs_f64() * 1000.0;
    }

    // Priority + Snake8 tile queue AND opaque SDF interior mask (skips redundant background water/sky shading)
    let nt_total = tiles_x * tiles_y;
    mesh_tile_full[..nt_total].fill(0);
    ist.imp_tile_jobs.clear();
    let mut active_tile_n = 0usize;
    for ty in ty0..=ty1 {
        let base_gy = ty * 4;
        let full_y = (ty * TILE_SIZE + TILE_SIZE) <= h;
        for tx in tx0..=tx1 {
            let base_gx = tx * 4;
            let full_x = (tx * TILE_SIZE + TILE_SIZE) <= w;
            let t_id = ty * tiles_x + tx;
            let mut any_guide = false;
            let mut heavy_q = 0u32;
            let mut all_smooth = full_x && full_y && grid.ellip_counts[t_id] == 0 && grid.track_counts[t_id] == 0;
            for qy in 0..4 {
                let py0 = ty * TILE_SIZE + qy * 4;
                let r0 = (base_gy + qy).min(gh - 1) * gw;
                let r1 = (base_gy + qy + 1).min(gh - 1) * gw;
                for qx in 0..4 {
                    let px0 = tx * TILE_SIZE + qx * 4;
                    let c0 = (base_gx + qx).min(gw - 1);
                    let c1 = (base_gx + qx + 1).min(gw - 1);
                    let s00 = ist.imp_guide[r0 + c0];
                    let s10 = ist.imp_guide[r0 + c1];
                    let s01 = ist.imp_guide[r1 + c0];
                    let s11 = ist.imp_guide[r1 + c1];
                    if s00.near || s10.near || s01.near || s11.near || s00.hit.is_some() || s10.hit.is_some() || s01.hit.is_some() || s11.hit.is_some() {
                        any_guide = true;
                        let quad_is_smooth = if let (Some(h00), Some(h10), Some(h01), Some(h11)) = (s00.hit, s10.hit, s01.hit, s11.hit) {
                            if h00.mat_tag == h10.mat_tag && h00.mat_tag == h01.mat_tag && h00.mat_tag == h11.mat_tag {
                                let t_min = h00.dist.min(h10.dist).min(h01.dist).min(h11.dist);
                                let t_max = h00.dist.max(h10.dist).max(h01.dist).max(h11.dist);
                                let max_dt = if matches!(h00.mat_tag, 1 | 2 | 22 | 34 | 35) { 0.75 } else { 0.34 };
                                let min_dot = if h00.mat_tag == 21 { 0.56 } else { 0.74 };
                                (t_max - t_min) < max_dt
                                    && dot3(s00.normal, s11.normal) > min_dot
                                    && dot3(s10.normal, s01.normal) > min_dot
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !quad_is_smooth {
                            heavy_q += 1;
                            all_smooth = false;
                        } else if all_smooth {
                            if let (Some(h00), Some(h11)) = (s00.hit, s11.hit) {
                                let y00 = ro[1] + cam.ray_dir_px(px0, py0)[1] * h00.dist;
                                let y11 = ro[1] + cam.ray_dir_px((px0 + 4).min(w - 1), (py0 + 4).min(h - 1))[1] * h11.dist;
                                if y00 <= 0.04 || y11 <= 0.04 {
                                    all_smooth = false;
                                }
                            } else {
                                all_smooth = false;
                            }
                        }
                    } else {
                        all_smooth = false;
                    }
                }
            }
            if any_guide {
                active_tile_n += 1;
                let tier = if heavy_q >= 4 { 0u8 } else if heavy_q >= 1 { 1u8 } else { 2u8 };
                if tier == 0 {
                    for sub in 0..4u8 {
                        ist.imp_tile_jobs.push((t_id as u16, tier, sub));
                    }
                } else {
                    ist.imp_tile_jobs.push((t_id as u16, tier, 0xFF));
                }
                if all_smooth && heavy_q == 0 {
                    mesh_tile_full[t_id] = 1;
                }
            }
        }
    }
    ist.imp_tile_jobs.sort_by_cached_key(|&(tid, tier, sub)| {
        let t = tid as usize;
        (snake8_tile_key(t % tiles_x, t / tiles_x, tier), sub)
    });
    Some(HfImplicitGuidePre {
        pre,
        tile_jobs_n,
        active_tile_n,
        guide_ms,
        fill_ms,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shade_hf_implicit_pass_c(
    ist: &mut ImpPassState,
    hdr: &mut [[f32; 4]],
    hf_zbuf: &mut [f32],
    dof_band_active: &[AtomicBool],
    pool: &ParallelPool,
    cam: &CameraFrame,
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
    gpre: &HfImplicitGuidePre,
) {
    let w = cam.w;
    let h = cam.h;
    let tiles_x = grid.tiles_x;
    let pre = &gpre.pre;
    let gw = ist.imp_guide_w;
    let gh = ist.imp_guide_h;
    let check_dof = rp.dof_strength >= 0.02;
    let dof_active = &dof_band_active;
    let bh = dof_active.len();
    let bc = pre.bound_center;
    let br2 = pre.bound_radius * pre.bound_radius;
    let ro = cam.eye;
    let ro_c = sub3(ro, bc);
    let ro_c2 = dot3(ro_c, ro_c);
    let f_len = 0.042_f32;
    let coc_scale = f_len * f_len / (rp.aperture_fstop * 0.036 * (rp.focal_dist - f_len).max(0.1));
    let foc = rp.focus.abs().max(0.20);
    let gnd_col = mix3([0.14, 0.11, 0.08], mul3(rp.water_shallow, 0.26), 0.45);
    let aerial_col = mix3(rp.fog_col, rp.sky_zenith, 0.40);
    let inv_pi = 1.0 / PI;
    let fov_rad_px = 2.0 * cam.tan_half_fov / (h.max(1) as f32);
    let guide_k = 2.4 * fov_rad_px;
    let active_tile_n = gpre.active_tile_n;
    let tile_jobs_n = gpre.tile_jobs_n;
    let guide_ms = gpre.guide_ms;
    let fill_ms = gpre.fill_ms;
    let has_soa_caster = soa.count > 0 && soa.cast_shadow.iter().any(|&c| c != 0);

    let t_pass_c0 = Instant::now();
    let max_tile_us = AtomicU64::new(0);
    let smooth_q_cnt = AtomicU32::new(0);
    let total_q_cnt = AtomicU32::new(0);

    let z_unified_ptr = SendSlicePtr::new(hf_zbuf);
    let hdr_ptr = SendSlicePtr::new(hdr);
    let imp_ro = &ist.imp_guide;
    let imp_jobs_ro = &ist.imp_tile_jobs;

    // Pass C: Parallel priority-Snake8 tile/sub-tile shading with 4x4->2x2 warm-started refinement
    pool.par_for(imp_jobs_ro.len(), 1, |js, je| {
        let mut local_smooth_q = 0u32;
        let mut local_total_q = 0u32;
        for &(tid_u, _tier, sub) in &imp_jobs_ro[js..je] {
            let t_tile0 = Instant::now();
            let tid = tid_u as usize;
            let tx = tid % tiles_x;
            let ty = tid / tiles_x;
            let x0 = tx * TILE_SIZE;
            let x1 = (x0 + TILE_SIZE).min(w);
            let y0 = ty * TILE_SIZE;
            let y1 = (y0 + TILE_SIZE).min(h);
            let base_gx = tx * 4;
            let base_gy = ty * 4;
            let mut tile_dof = false;
            let (qy0, qy1, qx0, qx1) = if sub < 4 {
                let sy = (((sub >> 1) & 1) as usize) * 2;
                let sx = ((sub & 1) as usize) * 2;
                (sy, sy + 2, sx, sx + 2)
            } else {
                (0, 4, 0, 4)
            };

            for qy in qy0..qy1 {
                let py0 = y0 + qy * 4;
                if py0 >= y1 {
                    continue;
                }
                let py1 = (py0 + 4).min(y1);
                let inv_dy = 1.0 / ((y0 + (qy + 1) * 4).min(h - 1).saturating_sub(py0).max(1) as f32);
                let r0 = (base_gy + qy).min(gh - 1) * gw;
                let r1 = (base_gy + qy + 1).min(gh - 1) * gw;
                for qx in qx0..qx1 {
                    let px0 = x0 + qx * 4;
                    if px0 >= x1 {
                        continue;
                    }
                    let px1 = (px0 + 4).min(x1);
                    let inv_dx = 1.0 / ((x0 + (qx + 1) * 4).min(w - 1).saturating_sub(px0).max(1) as f32);
                    let c0 = (base_gx + qx).min(gw - 1);
                    let c1 = (base_gx + qx + 1).min(gw - 1);
                    let s00 = imp_ro[r0 + c0];
                    let s10 = imp_ro[r0 + c1];
                    let s01 = imp_ro[r1 + c0];
                    let s11 = imp_ro[r1 + c1];
                    if s00.hit.is_none()
                        && s10.hit.is_none()
                        && s01.hit.is_none()
                        && s11.hit.is_none()
                        && !(s00.near || s10.near || s01.near || s11.near)
                    {
                        continue;
                    }
                    local_total_q += 1;

                    let mut smooth_quad = false;
                    let (mut t00, mut t10, mut t01, mut t11) = (FAR_VIEW_DIST, FAR_VIEW_DIST, FAR_VIEW_DIST, FAR_VIEW_DIST);
                    let (mut ax00, mut ax10, mut ax01, mut ax11) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let mut quad_mat = 0u16;
                    let mut warm_range: Option<(f32, f32)> = None;
                    let as00 = (s00.ao, s00.sh);
                    let as10 = (s10.ao, s10.sh);
                    let as01 = (s01.ao, s01.sh);
                    let as11 = (s11.ao, s11.sh);
                    let mut ao_cache: [([f32; 3], f32, f32, f32); 6] = [([0.0; 3], 0.0, 1.0, 1.0); 6];
                    let mut ao_cache_len = 0usize;
                    for g in [s00, s10, s01, s11] {
                        if let Some(ch) = g.hit {
                            ao_cache[ao_cache_len] = (g.normal, ch.dist, g.ao, g.sh);
                            ao_cache_len += 1;
                        }
                    }
                    if let (Some(h00), Some(h10), Some(h01), Some(h11)) = (s00.hit, s10.hit, s01.hit, s11.hit) {
                        t00 = h00.dist;
                        t10 = h10.dist;
                        t01 = h01.dist;
                        t11 = h11.dist;
                        ax00 = h00.aux;
                        ax10 = h10.aux;
                        ax01 = h01.aux;
                        ax11 = h11.aux;
                        let t_min = t00.min(t10).min(t01).min(t11);
                        let t_max = t00.max(t10).max(t01).max(t11);
                        if (t_max - t_min) < 0.85 {
                            warm_range = Some(((t_min - 0.15).max(NEAR_CLIP), (t_max + 0.15).min(FAR_VIEW_DIST)));
                        }
                        let max_dt = if matches!(h00.mat_tag, 1 | 2 | 22 | 34 | 35) { 0.75 } else { 0.34 };
                        let min_dot = if h00.mat_tag == 21 { 0.56 } else { 0.74 };
                        if h00.mat_tag == h10.mat_tag
                            && h00.mat_tag == h01.mat_tag
                            && h00.mat_tag == h11.mat_tag
                            && (t_max - t_min) < max_dt
                            && dot3(s00.normal, s11.normal) > min_dot
                            && dot3(s10.normal, s01.normal) > min_dot
                        {
                            smooth_quad = true;
                            quad_mat = h00.mat_tag;
                            local_smooth_q += 1;
                        }
                    }

                    let use_sub2 = !smooth_quad && (px1 - px0 == 4) && (py1 - py0 == 4);
                    let sub_res = if use_sub2 {
                        resolve_imp_sub2_quad(
                            pre, cam, z_unified_ptr, ro, ro_c, ro_c2, br2, guide_k,
                            warm_range, s00, s10, s01, s11, px0, py0, w, h,
                        )
                    } else {
                        [(None, [0.0; 3], None); 16]
                    };

                    for py in py0..py1 {
                        let row = py * w;
                        let fy = (py - py0) as f32 * inv_dy;
                        let sy = py - py0;
                        for px in px0..px1 {
                            let rd = cam.ray_dir_px(px, py);
                            let pidx = row + px;
                            let cur_z = unsafe { *z_unified_ptr.get_mut(pidx) };
                            let is_corner = px == px0 && py == py0;
                            let (hit, geom_n, fx) = if use_sub2 {
                                let (sh_opt, sn, _) = sub_res[sy * 4 + (px - px0)];
                                let Some(sh_h) = sh_opt else {
                                    continue;
                                };
                                (sh_h, sn, 0.0_f32)
                            } else if is_corner {
                                let Some(gh_h) = s00.hit else {
                                    continue;
                                };
                                (gh_h, s00.normal, 0.0_f32)
                            } else if smooth_quad {
                                let fx = (px - px0) as f32 * inv_dx;
                                let t_bi = (1.0 - fy) * ((1.0 - fx) * t00 + fx * t10)
                                    + fy * ((1.0 - fx) * t01 + fx * t11);
                                if t_bi >= cur_z {
                                    continue;
                                }
                                let n_bi = norm3([
                                    (1.0 - fy) * ((1.0 - fx) * s00.normal[0] + fx * s10.normal[0])
                                        + fy * ((1.0 - fx) * s01.normal[0] + fx * s11.normal[0]),
                                    (1.0 - fy) * ((1.0 - fx) * s00.normal[1] + fx * s10.normal[1])
                                        + fy * ((1.0 - fx) * s01.normal[1] + fx * s11.normal[1]),
                                    (1.0 - fy) * ((1.0 - fx) * s00.normal[2] + fx * s10.normal[2])
                                        + fy * ((1.0 - fx) * s01.normal[2] + fx * s11.normal[2]),
                                ]);
                                let skip_snap = matches!(quad_mat, 1 | 2 | 21 | 22 | 30 | 34 | 35 | 38);
                                if skip_snap {
                                    if let Some(mut base_h) = s00.hit {
                                        base_h.dist = t_bi;
                                        base_h.local_p = add3(ro, mul3(rd, t_bi));
                                        base_h.aux = (1.0 - fy) * ((1.0 - fx) * ax00 + fx * ax10)
                                            + fy * ((1.0 - fx) * ax01 + fx * ax11);
                                        (base_h, n_bi, fx)
                                    } else {
                                        continue;
                                    }
                                } else if let Some(sh) = pre.march_snapped(ro, rd, (t_bi - 0.020).max(NEAR_CLIP), cur_z) {
                                    (sh, n_bi, fx)
                                } else if let Some(mut base_h) = s00.hit {
                                    base_h.dist = t_bi;
                                    base_h.mat_tag = quad_mat;
                                    (base_h, n_bi, fx)
                                } else {
                                    continue;
                                }
                            } else {
                                let b = dot3(ro_c, rd);
                                let c = ro_c2 - br2;
                                let disc = b * b - c;
                                if disc <= 0.0 {
                                    continue;
                                }
                                let sq = disc.sqrt();
                                let t_enter = (-b - sq).max(NEAR_CLIP);
                                let t_exit = (-b + sq).min(FAR_VIEW_DIST);
                                if t_enter >= t_exit || t_enter >= cur_z {
                                    continue;
                                }
                                let Some(eh) = pre.march(ro, rd, t_enter, t_exit.min(cur_z)) else {
                                    continue;
                                };
                                let ep = add3(ro, mul3(rd, eh.dist));
                                let en = pre.calc_normal_for_mat(ep, eh.dist, eh.mat_tag);
                                (eh, en, 0.0_f32)
                            };
                            let t_hit = hit.dist;
                            if t_hit >= cur_z {
                                continue;
                            }

                            let p = add3(ro, mul3(rd, t_hit));
                            let mat = pre.shade_material(hit, p, geom_n, t_hit);
                            let ndl_raw = dot3(mat.normal, rp.sun_dir);
                            let (ao_total, sh) = if is_corner {
                                (as00.0, if ndl_raw > 0.01 { as00.1 } else { 0.18 })
                            } else if smooth_quad {
                                let ao_bi = (1.0 - fy) * ((1.0 - fx) * as00.0 + fx * as10.0)
                                    + fy * ((1.0 - fx) * as01.0 + fx * as11.0);
                                let sh_bi = if ndl_raw > 0.01 {
                                    (1.0 - fy) * ((1.0 - fx) * as00.1 + fx * as10.1)
                                        + fy * ((1.0 - fx) * as01.1 + fx * as11.1)
                                } else {
                                    0.18
                                };
                                (ao_bi, sh_bi)
                            } else {
                                let mut hit_cache = None;
                                for ci in 0..ao_cache_len {
                                    let (ref_n, ref_t, ref_ao, ref_sh) = ao_cache[ci];
                                    if (t_hit - ref_t).abs() < 0.12 && dot3(geom_n, ref_n) > 0.82 {
                                        hit_cache = Some((ref_ao, ref_sh));
                                        break;
                                    }
                                }
                                if let Some((cached_ao, cached_sh)) = hit_cache {
                                    (cached_ao, if ndl_raw > 0.01 { cached_sh } else { 0.18 })
                                } else {
                                    let ao_v = pre.calc_ao(p, geom_n);
                                    let sh_v = if ndl_raw > 0.01 {
                                        pre.soft_shadow(p, rp.sun_dir, 14.0)
                                    } else {
                                        0.18
                                    };
                                    let (e_sh, e_ao) = if has_soa_caster {
                                        eval_analytic_shadow_and_ao_capped(p, mat.normal, soa, grid, rp.sun_dir, 0, 4)
                                    } else {
                                        (1.0, 1.0)
                                    };
                                    let c_sh = sh_v.min(e_sh);
                                    let c_ao = ao_v.min(e_ao);
                                    let slot = if ao_cache_len < 6 {
                                        let idx = ao_cache_len;
                                        ao_cache_len += 1;
                                        idx
                                    } else {
                                        5
                                    };
                                    ao_cache[slot] = (geom_n, t_hit, c_ao, c_sh);
                                    (c_ao, c_sh)
                                }
                            };
                            let ao = (ao_total * mat.ao_mult).clamp(0.20, 1.0);
                            let out_px = shade_implicit_hit_pixel(
                                p, rd, t_hit, &mat, ao, sh, ndl_raw, foc, gnd_col, aerial_col,
                                inv_pi, coc_scale, inv_asinh_far, cam, rp, lanterns,
                            );
                            if out_px[3].abs() >= 0.08 {
                                tile_dof = true;
                            }
                            unsafe {
                                z_unified_ptr.write(pidx, t_hit);
                                hdr_ptr.write(pidx, out_px);
                            }
                        }
                    }
                }
            }
            if check_dof && tile_dof {
                let by_end = ((y1 + 3) >> 2).min(bh);
                for by in (y0 >> 2)..by_end {
                    dof_active[by].store(true, Ordering::Relaxed);
                }
            }
            let tus = t_tile0.elapsed().as_micros() as u64;
            max_tile_us.fetch_max(tus, Ordering::Relaxed);
        }
        if local_smooth_q > 0 {
            smooth_q_cnt.fetch_add(local_smooth_q, Ordering::Relaxed);
        }
        if local_total_q > 0 {
            total_q_cnt.fetch_add(local_total_q, Ordering::Relaxed);
        }
    });
    let tile_ms = t_pass_c0.elapsed().as_secs_f64() * 1000.0;
    ist.last_imp_stats = ImpPassStats {
        guide_ms,
        fill_ms,
        tile_ms,
        max_tile_ms: (max_tile_us.load(Ordering::Relaxed) as f64) * 0.001,
        smooth_quads: smooth_q_cnt.load(Ordering::Relaxed),
        total_active_quads: total_q_cnt.load(Ordering::Relaxed),
        active_tiles: active_tile_n as u32,
        total_tiles: tile_jobs_n as u32,
    };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shade_hf_tspline_pass(
    tspline_grid: &TSplineTileGrid,
    last_tspline_stats: &mut TSplineRenderStats,
    hdr: &mut [[f32; 4]],
    hf_zbuf: &mut [f32],
    dof_band_active: &[AtomicBool],
    pool: &ParallelPool,
    cam: &CameraFrame,
    tsplines: &HfTSplineSoA,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
    bin_ms: f64,
) {
    let w = cam.w;
    let h = cam.h;
    let t_shade0 = Instant::now();
    let active_n = tspline_grid.active_tiles.len();
    if active_n == 0 || tsplines.count == 0 {
        *last_tspline_stats = TSplineRenderStats {
            bin_ms,
            shade_ms: 0.0,
            max_tile_ms: 0.0,
            active_tiles: 0,
            total_patches: tsplines.count as u32,
            visible_patches: tspline_grid.visible_count as u32,
            smooth_quads: 0,
            total_quads: 0,
            march_steps: 0,
            swar_bt_culled: tspline_grid.swar_bt_culled as u32,
            swar_bt_inside: tspline_grid.swar_bt_inside as u32,
            cascade_near: tspline_grid.cascade_near,
            cascade_mid: tspline_grid.cascade_mid,
            cascade_far: tspline_grid.cascade_far,
            quant_bits: tspline_grid.quant_bits,
            hf_z_blends: 0,
        };
        return;
    }
    let tiles_x = tspline_grid.tiles_x;
    let check_dof = rp.dof_strength >= 0.02;
    let dof_active = &dof_band_active;
    let bh = dof_active.len();
    let max_tile_us = AtomicU64::new(0);
    let smooth_q_cnt = AtomicU32::new(0);
    let total_q_cnt = AtomicU32::new(0);
    let hf_z_blend_cnt = AtomicU32::new(0);
    let tgrid_ro = &tspline_grid;

    // 3-tier cache-line-aligned adaptive tile splitting + LPT heaviest-first ordering
    // for Amdahl tile-tail elimination, preserving the exact 5x5 pre-pass corner grid
    // and background Z across split boundaries for zero visual seams.
    let mut split_corner_z: Vec<[f32; 25]> = Vec::new();
    let mut snapshot_tile_z = |tid_u32: u32| -> u32 {
        let tid = tid_u32 as usize;
        let tx = tid % tiles_x;
        let ty = tid / tiles_x;
        let x0 = tx * TILE_SIZE;
        let x1 = (x0 + TILE_SIZE).min(w);
        let y0 = ty * TILE_SIZE;
        let y1 = (y0 + TILE_SIZE).min(h);
        let mut cz = [FAR_VIEW_DIST; 25];
        for gy in 0..5usize {
            let py = (y0 + gy * 4).min(y1.saturating_sub(1));
            let row = py * w;
            for gx in 0..5usize {
                let px = (x0 + gx * 4).min(x1.saturating_sub(1));
                cz[gy * 5 + gx] = hf_zbuf[row + px];
            }
        }
        let slot = split_corner_z.len() as u32;
        split_corner_z.push(cz);
        slot
    };
    let mut weighted_jobs: Vec<(u32, u32, u32)> = Vec::with_capacity(active_n * 2);
    const HALF_STRIP_MASKS: [u16; 8] = [0x0003, 0x000C, 0x0030, 0x00C0, 0x0300, 0x0C00, 0x3000, 0xC000];
    const QUAD8_MASKS: [u16; 4] = [0x0033, 0x00CC, 0x3300, 0xCC00];
    for &tid_u32 in &tgrid_ro.active_tiles {
        let tid = tid_u32 as usize;
        let cnt = tgrid_ro.tile_counts[tid];
        let tsub = tgrid_ro.tile_submasks[tid];
        let tile_base = tid * crate::hf_tspline_analytic::MAX_TILE_TSPLINES;
        let mut cost_w = 0u32;
        for k in 0..(cnt as usize) {
            let pid = tgrid_ro.tile_ids[tile_base + k] as usize;
            cost_w += match tsplines.mat[pid] {
                TSplineMatTag::EyeCornea | TSplineMatTag::EyeIris | TSplineMatTag::Lips => 6,
                TSplineMatTag::SkinSss if tsplines.detail_amp[pid] > 0.25 => 5,
                TSplineMatTag::SkinSss => 2,
                TSplineMatTag::TunicFabric if tsplines.detail_amp[pid] > 0.05 => 4,
                TSplineMatTag::HairMarschner => 4,
                TSplineMatTag::FoliageSss if tsplines.detail_freq[pid] > 12.0 => 5,
                TSplineMatTag::FoliageSss => 3,
                TSplineMatTag::WoodBark if tsplines.detail_amp[pid] > 0.30 => 4,
                TSplineMatTag::WoodBark => 2,
                TSplineMatTag::TeaLiquid
                | TSplineMatTag::CanopyGlass
                | TSplineMatTag::PorcelainGlaze
                | TSplineMatTag::BrassRim
                | TSplineMatTag::BronzeGold => 3,
                _ => 1,
            };
        }
        if (cost_w >= 9 && tsub.count_ones() >= 3)
            || (cnt >= 5 && tsub.count_ones() >= 4)
        {
            let z_slot = snapshot_tile_z(tid_u32);
            for bi in 0..16u32 {
                if (tsub & (1u16 << bi)) != 0 {
                    weighted_jobs.push(((tid_u32 << 6) | (7 + bi), cost_w * 12, z_slot));
                }
            }
        } else if (cost_w >= 6 && tsub.count_ones() >= 3)
            || (cnt >= 4 && tsub.count_ones() >= 4)
        {
            let mut active_hs = [0u32; 8];
            let mut hs_cnt = 0usize;
            for (hi, &hsm) in HALF_STRIP_MASKS.iter().enumerate() {
                let sb = (tsub & hsm).count_ones();
                if sb > 0 {
                    active_hs[hi] = sb;
                    hs_cnt += 1;
                }
            }
            if hs_cnt >= 2 {
                let z_slot = snapshot_tile_z(tid_u32);
                for (hi, &sb) in active_hs.iter().enumerate() {
                    if sb > 0 {
                        weighted_jobs.push(((tid_u32 << 6) | ((23 + hi) as u32), cost_w * sb * 5, z_slot));
                    }
                }
            } else {
                weighted_jobs.push((tid_u32 << 6, cost_w * tsub.count_ones().max(1), u32::MAX));
            }
        } else if (cost_w >= 4 || cnt >= 3) && tsub.count_ones() >= 4 {
            let mut active_q = [0u32; 4];
            let mut q_cnt = 0usize;
            for (qi, &qm) in QUAD8_MASKS.iter().enumerate() {
                let sb = (tsub & qm).count_ones();
                if sb > 0 {
                    active_q[qi] = sb;
                    q_cnt += 1;
                }
            }
            if q_cnt >= 2 {
                let z_slot = snapshot_tile_z(tid_u32);
                for (qi, &sb) in active_q.iter().enumerate() {
                    if sb > 0 {
                        weighted_jobs.push(((tid_u32 << 6) | (31 + qi as u32), cost_w * sb * 3, z_slot));
                    }
                }
            } else {
                weighted_jobs.push((tid_u32 << 6, cost_w * tsub.count_ones().max(1), u32::MAX));
            }
        } else {
            weighted_jobs.push((tid_u32 << 6, cost_w * tsub.count_ones().max(1), u32::MAX));
        }
    }
    weighted_jobs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let hdr_ptr = SendSlicePtr::new(hdr);
    let z_ptr = SendSlicePtr::new(hf_zbuf);
    let split_cz_ref = &split_corner_z;
    pool.par_for(weighted_jobs.len(), 1, |js, je| {
        let mut local_smooth_q = 0u32;
        let mut local_total_q = 0u32;
        let mut local_z_blends = 0u32;
        let mut local_max_tile_us = 0u64;
        for ji in js..je {
            let t_tile0 = Instant::now();
            let (job, _, z_slot) = weighted_jobs[ji];
            let tile_cz = if z_slot != u32::MAX {
                Some(&split_cz_ref[z_slot as usize])
            } else {
                None
            };
            shade_tspline_tile_job(
                job, tiles_x, w, h, check_dof, bh, dof_active, hdr_ptr, z_ptr, tile_cz,
                cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far,
                &mut local_smooth_q, &mut local_total_q, &mut local_z_blends,
            );
            let tile_us = t_tile0.elapsed().as_micros() as u64;
            if tile_us > local_max_tile_us {
                local_max_tile_us = tile_us;
            }
        }
        if local_max_tile_us > 0 {
            max_tile_us.fetch_max(local_max_tile_us, Ordering::Relaxed);
        }
        if local_smooth_q > 0 {
            smooth_q_cnt.fetch_add(local_smooth_q, Ordering::Relaxed);
        }
        if local_total_q > 0 {
            total_q_cnt.fetch_add(local_total_q, Ordering::Relaxed);
        }
        if local_z_blends > 0 {
            hf_z_blend_cnt.fetch_add(local_z_blends, Ordering::Relaxed);
        }
    });

    *last_tspline_stats = TSplineRenderStats {
        bin_ms,
        shade_ms: t_shade0.elapsed().as_secs_f64() * 1000.0,
        max_tile_ms: (max_tile_us.load(Ordering::Relaxed) as f64) * 0.001,
        active_tiles: active_n as u32,
        total_patches: tsplines.count as u32,
        visible_patches: tspline_grid.visible_count as u32,
        smooth_quads: smooth_q_cnt.load(Ordering::Relaxed),
        total_quads: total_q_cnt.load(Ordering::Relaxed),
        march_steps: 0,
        swar_bt_culled: tspline_grid.swar_bt_culled as u32,
        swar_bt_inside: tspline_grid.swar_bt_inside as u32,
        cascade_near: tspline_grid.cascade_near,
        cascade_mid: tspline_grid.cascade_mid,
        cascade_far: tspline_grid.cascade_far,
        quant_bits: tspline_grid.quant_bits,
        hf_z_blends: hf_z_blend_cnt.load(Ordering::Relaxed),
    };
}

const fn build_corner_masks_5x5() -> [u16; 25] {
    let mut out = [0u16; 25];
    let mut gy = 0isize;
    while gy <= 4 {
        let mut gx = 0isize;
        while gx <= 4 {
            let mut m = 0u16;
            let mut dy = 0isize;
            while dy <= 1 {
                let qyy = gy - dy;
                if qyy >= 0 && qyy < 4 {
                    let mut dx = 0isize;
                    while dx <= 1 {
                        let qxx = gx - dx;
                        if qxx >= 0 && qxx < 4 {
                            m |= 1u16 << ((qyy as usize) * 4 + (qxx as usize));
                        }
                        dx += 1;
                    }
                }
                dy += 1;
            }
            out[(gy as usize) * 5 + (gx as usize)] = m;
            gx += 1;
        }
        gy += 1;
    }
    out
}

const CORNER_MASKS_5X5: [u16; 25] = build_corner_masks_5x5();

#[inline(always)]
fn tspline_is_slender(tsplines: &HfTSplineSoA, pid: usize, max_mid_r: f32) -> bool {
    if matches!(
        tsplines.kind[pid],
        crate::hf_tspline_core::TSplinePatchKind::RevolutionLathe
            | crate::hf_tspline_core::TSplinePatchKind::SweptTube
    ) {
        let r = tsplines.radii[pid];
        r[1].max(r[2]) < max_mid_r
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn try_shade_tile_8x8_fast_path(
    tid: usize, x0: usize, y0: usize, w: usize, t_sub: u16, tile_cnt: usize, tile_base: usize,
    qx_s: usize, qx_e: usize, qy_s: usize, qy_e: usize,
    xs: &[usize; 5], ys: &[usize; 5],
    c_hit: &mut [Option<TSplineResolvedPixel>; 25], c_hit_eval: &mut [bool; 25],
    c_ray: &mut [[f32; 3]; 25], c_shade: &mut [Option<[f32; 4]>; 25],
    hdr_ptr: SendSlicePtr<[f32; 4]>, z_ptr: SendSlicePtr<f32>,
    tile_corner_z: Option<&[f32; 25]>,
    cam: &CameraFrame, tsplines: &HfTSplineSoA, tgrid_ro: &TSplineTileGrid,
    rp: &RenderParams, lanterns: &[LanternLight], inv_asinh_far: f32,
    tile_dof: &mut bool, local_smooth_q: &mut u32, local_total_q: &mut u32,
) -> [bool; 4] {
    let mut done8 = [false; 4];
    let ro = cam.eye;
    const SUB8_MASKS: [u16; 4] = [0x0033, 0x00CC, 0x3300, 0xCC00];
    let bq_start = if qy_s >= 2 { 2 } else { 0 };
    let bq_end = if qy_e <= 2 { 2 } else { 4 };
    let bqx_start = qx_s >> 1;
    let bqx_end = (qx_e + 1) >> 1;
    for bq in bq_start..bq_end {
        let bq_x = bq & 1;
        if bq_x < bqx_start || bq_x >= bqx_end {
            continue;
        }
        let s8 = t_sub & SUB8_MASKS[bq];
        if s8 == 0 { done8[bq] = true; continue; }
        let bq_y = bq >> 1;
        let (gx0, gy0) = (bq_x * 2, bq_y * 2);
        let (gx2, gy2) = (gx0 + 2, gy0 + 2);
        let coords = [(gx0, gy0), (gx2, gy0), (gx0, gy2), (gx2, gy2)];
        let (mut rds, mut zs, mut subs) = ([[0.0_f32; 3]; 4], [0.0_f32; 4], [0u16; 4]);
        let (mut mask, mut m_cnt) = (0u8, 0usize);
        for (li, &(gx, gy)) in coords.iter().enumerate() {
            let ci = gy * 5 + gx;
            if !c_hit_eval[ci] {
                let (px, py) = (xs[gx], ys[gy]);
                zs[li] = if let Some(cz) = tile_corner_z {
                    cz[ci]
                } else {
                    // SAFETY: unsplit tile (`sub_mode == 0`) has exclusive access to `[x0..x1, y0..y1]`.
                    unsafe { *z_ptr.get_mut(py * w + px) }
                };
                rds[li] = cam.ray_dir_px(px, py);
                subs[li] = CORNER_MASKS_5X5[ci] & t_sub;
                mask |= 1u8 << li;
                m_cnt += 1;
            }
        }
        if m_cnt >= 2 && tile_cnt >= 1 {
            let batch = eval_tile_tspline_row4_lanes(
                ro, &rds, &zs, mask, subs, tid, tsplines, tgrid_ro, rp.ecc, rp.focus,
            );
            for (li, &(gx, gy)) in coords.iter().enumerate() {
                if (mask & (1u8 << li)) != 0 {
                    let ci = gy * 5 + gx;
                    c_ray[ci] = rds[li];
                    c_hit[ci] = batch[li];
                    c_hit_eval[ci] = true;
                }
            }
        } else if m_cnt > 0 {
            for (li, &(gx, gy)) in coords.iter().enumerate() {
                if (mask & (1u8 << li)) != 0 {
                    let ci = gy * 5 + gx;
                    c_ray[ci] = rds[li];
                    c_hit[ci] = eval_tile_tspline_pixel(
                        ro, rds[li], zs[li], subs[li], tid, tsplines, tgrid_ro, rp.ecc, rp.focus,
                    );
                    c_hit_eval[ci] = true;
                }
            }
        }
        let (c00, c20, c02, c22) = (gy0 * 5 + gx0, gy0 * 5 + gx2, gy2 * 5 + gx0, gy2 * 5 + gx2);
        match (c_hit[c00], c_hit[c20], c_hit[c02], c_hit[c22]) {
            (None, None, None, None) => {
                let mut coarse = true;
                for tk in 0..tile_cnt {
                    if (tgrid_ro.patch_submasks[tile_base + tk] & s8) != 0 {
                        let pid = tgrid_ro.tile_ids[tile_base + tk] as usize;
                        if tsplines.bound_r[pid] < 0.16 || tspline_is_slender(tsplines, pid, 0.065) { coarse = false; break; }
                    }
                }
                if coarse { *local_total_q += s8.count_ones(); done8[bq] = true; }
            }
            (Some(a), Some(b), Some(c), Some(d))
                if is_smooth_tspline_quad(&a, &b, &c, &d, 0.91, 0.84, 0.42, 0.08, 0.055) =>
            {
                if shade_tspline_8x8_bilinear_fill(
                    w, x0 + bq_x * 8, y0 + bq_y * 8, xs[gx0], ys[gy0], xs[gx2], ys[gy2],
                    &a, &b, &c, &d, c00, c20, c02, c22, c_ray, c_shade,
                    hdr_ptr, z_ptr, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far, tile_dof,
                ) {
                    let qn = s8.count_ones();
                    *local_total_q += qn;
                    *local_smooth_q += qn;
                    done8[bq] = true;
                }
            }
            _ => {}
        }
    }
    done8
}

#[allow(clippy::too_many_arguments)]
fn shade_tspline_tile_job(
    job: u32,
    tiles_x: usize,
    w: usize,
    h: usize,
    check_dof: bool,
    bh: usize,
    dof_active: &[AtomicBool],
    hdr_ptr: SendSlicePtr<[f32; 4]>,
    z_ptr: SendSlicePtr<f32>,
    tile_corner_z: Option<&[f32; 25]>,
    cam: &CameraFrame,
    tsplines: &HfTSplineSoA,
    tgrid_ro: &TSplineTileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
    local_smooth_q: &mut u32,
    local_total_q: &mut u32,
    local_z_blends: &mut u32,
) {
    let tid = (job >> 6) as usize;
    let sub_mode = (job & 63) as usize;
    let (qx_s, qx_e, qy_s, qy_e) = if (31..=34).contains(&sub_mode) {
        let bq = sub_mode - 31;
        let qxs = (bq & 1) * 2;
        let qys = (bq >> 1) * 2;
        (qxs, qxs + 2, qys, qys + 2)
    } else if (23..=30).contains(&sub_mode) {
        let hs = sub_mode - 23;
        let sy = hs >> 1;
        let qxs = (hs & 1) * 2;
        (qxs, qxs + 2, sy, sy + 1)
    } else if (7..=22).contains(&sub_mode) {
        let bi = sub_mode - 7;
        let qxs = bi & 3;
        let qys = bi >> 2;
        (qxs, qxs + 1, qys, qys + 1)
    } else if (3..=6).contains(&sub_mode) {
        let sy = sub_mode - 3;
        (0usize, 4usize, sy, sy + 1)
    } else if (1..=2).contains(&sub_mode) {
        let qys = (sub_mode - 1) * 2;
        (0usize, 4usize, qys, qys + 2)
    } else {
        (0usize, 4usize, 0usize, 4usize)
    };
    let ro = cam.eye;
    let tx = tid % tiles_x;
    let ty = tid / tiles_x;
    let x0 = tx * TILE_SIZE;
    let x1 = (x0 + TILE_SIZE).min(w);
    let y0 = ty * TILE_SIZE;
    let y1 = (y0 + TILE_SIZE).min(h);
    let sub_x0 = (x0 + qx_s * 4).min(x1);
    let sub_x1 = (x0 + qx_e * 4).min(x1);
    let sub_y0 = (y0 + qy_s * 4).min(y1);
    let sub_y1 = (y0 + qy_e * 4).min(y1);
    if sub_x0 >= sub_x1 || sub_y0 >= sub_y1 {
        return;
    }
    let t_sub = tgrid_ro.tile_submasks[tid];
    let tile_cnt = tgrid_ro.tile_counts[tid] as usize;
    let tile_base = tid * crate::hf_tspline_analytic::MAX_TILE_TSPLINES;
    let mut tile_dof = false;

    let mut xs = [x0; 5];
    for (g, slot) in xs.iter_mut().enumerate() {
        *slot = (x0 + g * 4).min(x1 - 1);
    }

    let mut ys = [y0; 5];
    for (g, slot) in ys.iter_mut().enumerate() {
        *slot = (y0 + g * 4).min(y1 - 1);
    }

    let mut c_hit: [Option<TSplineResolvedPixel>; 25] = [None; 25];
    let mut c_hit_eval = [false; 25];
    let mut c_ray: [[f32; 3]; 25] = [[0.0; 3]; 25];
    let mut c_shade: [Option<[f32; 4]>; 25] = [None; 25];

    let done8 = if (sub_mode == 0 || sub_mode == 1 || sub_mode == 2 || (31..=34).contains(&sub_mode))
        && tile_cnt <= 4
        && (x1 - x0) == 16
        && (y1 - y0) == 16
        && t_sub != 0
    {
        try_shade_tile_8x8_fast_path(
            tid, x0, y0, w, t_sub, tile_cnt, tile_base, qx_s, qx_e, qy_s, qy_e, &xs, &ys,
            &mut c_hit, &mut c_hit_eval, &mut c_ray, &mut c_shade,
            hdr_ptr, z_ptr, tile_corner_z, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far,
            &mut tile_dof, local_smooth_q, local_total_q,
        )
    } else {
        [false; 4]
    };

    for qy in qy_s..qy_e {
        let py0 = y0 + qy * 4;
        if py0 >= sub_y1 {
            continue;
        }
        let py1 = (py0 + 4).min(sub_y1);
        let gy1 = qy + 1;
        let cy1 = ys[gy1];
        for qx in qx_s..qx_e {
            if done8[(qy >> 1) * 2 + (qx >> 1)] {
                continue;
            }
            let px0 = x0 + qx * 4;
            if px0 >= sub_x1 {
                continue;
            }
            let sub_bit = 1u16 << (qy * 4 + qx);
            if (t_sub & sub_bit) == 0 {
                continue;
            }
            let px1 = (px0 + 4).min(sub_x1);
            *local_total_q += 1;

            let gx1 = qx + 1;
            let cx1 = xs[gx1];
            let corner_coords = [(qx, qy), (gx1, qy), (qx, gy1), (gx1, gy1)];
            let mut c_rds = [[0.0_f32; 3]; 4];
            let mut c_zs = [0.0_f32; 4];
            let mut c_subs = [0u16; 4];
            let mut c_mask = 0u8;
            let mut miss_cnt = 0usize;
            for (li, &(gx, gy)) in corner_coords.iter().enumerate() {
                if (0..li).any(|pi| corner_coords[pi] == (gx, gy)) {
                    continue;
                }
                let ci = gy * 5 + gx;
                if !c_hit_eval[ci] {
                    let px = xs[gx];
                    let py = ys[gy];
                    c_zs[li] = if let Some(cz) = tile_corner_z {
                        cz[ci]
                    } else {
                        // SAFETY: unsplit tile (`sub_mode == 0`) has exclusive access to `(px, py)` in `[x0..x1, y0..y1]`.
                        unsafe { *z_ptr.get_mut(py * w + px) }
                    };
                    c_rds[li] = cam.ray_dir_px(px, py);
                    c_subs[li] = CORNER_MASKS_5X5[ci] & t_sub;
                    c_mask |= 1u8 << li;
                    miss_cnt += 1;
                }
            }
            if miss_cnt >= 2 && tile_cnt >= 1 {
                let batch = eval_tile_tspline_row4_lanes(
                    ro, &c_rds, &c_zs, c_mask, c_subs, tid, tsplines, tgrid_ro, rp.ecc, rp.focus,
                );
                for (li, &(gx, gy)) in corner_coords.iter().enumerate() {
                    if (c_mask & (1u8 << li)) != 0 {
                        let ci = gy * 5 + gx;
                        c_ray[ci] = c_rds[li];
                        c_hit[ci] = batch[li];
                        c_hit_eval[ci] = true;
                    }
                }
            } else if miss_cnt > 0 {
                for (li, &(gx, gy)) in corner_coords.iter().enumerate() {
                    if (c_mask & (1u8 << li)) != 0 {
                        let ci = gy * 5 + gx;
                        c_ray[ci] = c_rds[li];
                        c_hit[ci] = eval_tile_tspline_pixel(
                            ro, c_rds[li], c_zs[li], c_subs[li], tid, tsplines, tgrid_ro, rp.ecc, rp.focus,
                        );
                        c_hit_eval[ci] = true;
                    }
                }
            }
            let c00 = qy * 5 + qx;
            let c10 = qy * 5 + gx1;
            let c01 = gy1 * 5 + qx;
            let c11 = gy1 * 5 + gx1;
            let (h00, r00) = (c_hit[c00], c_ray[c00]);
            let (h10, r10) = (c_hit[c10], c_ray[c10]);
            let (h01, r01) = (c_hit[c01], c_ray[c01]);
            let (h11, r11) = (c_hit[c11], c_ray[c11]);

            let all_coarse = if h00.is_none() && h10.is_none() && h01.is_none() && h11.is_none() {
                let mut coarse = true;
                for tk in 0..tile_cnt {
                    if (tgrid_ro.patch_submasks[tile_base + tk] & sub_bit) != 0 {
                        let pid = tgrid_ro.tile_ids[tile_base + tk] as usize;
                        if tsplines.bound_r[pid] < 0.14 || tspline_is_slender(tsplines, pid, 0.050) {
                            coarse = false;
                            break;
                        }
                    }
                }
                coarse
            } else {
                false
            };
            if all_coarse {
                continue;
            }

            let full4 = (px1 - px0) >= 2 && (py1 - py0) >= 2;
            let smooth_quad = if full4 {
                if let (Some(a), Some(b), Some(c), Some(d)) = (h00, h10, h01, h11) {
                    is_smooth_tspline_quad(&a, &b, &c, &d, 0.86, 0.78, 0.42, 0.08, 0.075)
                } else {
                    false
                }
            } else {
                false
            };

            let mut shade_corner = |gx: usize, gy: usize, hit: &TSplineResolvedPixel, rd_c: [f32; 3]| -> [f32; 4] {
                let ci = gy * 5 + gx;
                if let Some(sv) = c_shade[ci] {
                    sv
                } else {
                    let sv = shade_tspline_hyperfocal(hit, rd_c, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far);
                    c_shade[ci] = Some(sv);
                    sv
                }
            };

            if smooth_quad {
                if let (Some(a), Some(b), Some(c), Some(d)) = (h00, h10, h01, h11) {
                    *local_smooth_q += 1;
                    let s00 = shade_corner(qx, qy, &a, r00);
                    let s10 = shade_corner(gx1, qy, &b, r10);
                    let s01 = shade_corner(qx, gy1, &c, r01);
                    let s11 = shade_corner(gx1, gy1, &d, r11);
                    shade_tspline_quad_smooth(
                        w, px0, px1, py0, py1, cx1, cy1,
                        &a, &b, &c, &d, s00, s10, s01, s11,
                        hdr_ptr, z_ptr, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far, &mut tile_dof,
                    );
                }
            } else if px1 - px0 == 4
                && py1 - py0 == 4
                && (cx1 - px0 == 3 || cx1 - px0 == 4)
                && (cy1 - py0 == 3 || cy1 - py0 == 4)
            {
                shade_tspline_quad_adaptive_2x2(
                    tid, sub_bit, w, px0, py0, cx1, cy1, qx, qy, gx1, gy1,
                    h00, r00, h10, r10, h01, r01, h11, r11,
                    &mut shade_corner, hdr_ptr, z_ptr, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far,
                    &mut tile_dof, local_z_blends,
                );
            } else {
                for py in py0..py1 {
                    let row = py * w;
                    for px in px0..px1 {
                        let pidx = row + px;
                        let cur_z = unsafe { *z_ptr.get_mut(pidx) };
                        let mut corner_ci: Option<(usize, usize)> = None;
                        let rd;
                        let hit_opt = if px == px0 && py == py0 {
                            corner_ci = Some((qx, qy));
                            rd = r00;
                            h00
                        } else if px == cx1 && py == py0 {
                            corner_ci = Some((gx1, qy));
                            rd = r10;
                            h10
                        } else if px == px0 && py == cy1 {
                            corner_ci = Some((qx, gy1));
                            rd = r01;
                            h01
                        } else if px == cx1 && py == cy1 {
                            corner_ci = Some((gx1, gy1));
                            rd = r11;
                            h11
                        } else {
                            rd = cam.ray_dir_px(px, py);
                            let hp = eval_tile_tspline_pixel(
                                ro, rd, cur_z, sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus,
                            );
                            if let Some(ref hpx) = hp {
                                if hpx.did_hf_z_blend {
                                    *local_z_blends += 1;
                                }
                            }
                            hp
                        };
                        let Some(hit) = hit_opt else {
                            continue;
                        };
                        if hit.t >= cur_z {
                            continue;
                        }
                        let shaded = if let Some((cx, cy)) = corner_ci {
                            shade_corner(cx, cy, &hit, rd)
                        } else {
                            shade_tspline_hyperfocal(
                                &hit, rd, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far,
                            )
                        };
                        let pidx_shaded = if hit.edge_cov < 0.995 {
                            // SAFETY: `pidx` is uniquely owned by this tile worker.
                            let prev_hdr = unsafe { *hdr_ptr.get_mut(pidx) };
                            let a = hit.edge_cov;
                            let ia = 1.0 - a;
                            [
                                prev_hdr[0] * ia + shaded[0] * a,
                                prev_hdr[1] * ia + shaded[1] * a,
                                prev_hdr[2] * ia + shaded[2] * a,
                                shaded[3],
                            ]
                        } else {
                            shaded
                        };
                        if pidx_shaded[3].abs() >= 0.08 {
                            tile_dof = true;
                        }
                        unsafe {
                            z_ptr.write(pidx, hit.t);
                            hdr_ptr.write(pidx, pidx_shaded);
                        }
                    }
                }
            }
        }
    }
    if check_dof && tile_dof {
        let by_end = ((sub_y1 + 3) >> 2).min(bh);
        for by in (sub_y0 >> 2)..by_end {
            dof_active[by].store(true, Ordering::Relaxed);
        }
    }
    for ci in 0..25 {
        if c_hit_eval[ci] {
            if let Some(ref hpx) = c_hit[ci] {
                if hpx.did_hf_z_blend {
                    *local_z_blends += 1;
                }
            }
        }
    }
}

#[inline(always)]
fn is_smooth_tspline_quad(
    a: &TSplineResolvedPixel,
    b: &TSplineResolvedPixel,
    c: &TSplineResolvedPixel,
    d: &TSplineResolvedPixel,
    n_dot_std: f32,
    n_dot_foliage: f32,
    z_base: f32,
    z_rel: f32,
    planar_lim: f32,
) -> bool {
    let tmin = a.t.min(b.t).min(c.t).min(d.t);
    let tmax = a.t.max(b.t).max(c.t).max(d.t);
    let planar_err = ((a.t + d.t) - (b.t + c.t)).abs();
    let same_group = (a.patch_idx == b.patch_idx
        && a.patch_idx == c.patch_idx
        && a.patch_idx == d.patch_idx)
        || (a.blend_group != 0
            && a.blend_group == b.blend_group
            && a.blend_group == c.blend_group
            && a.blend_group == d.blend_group);
    let is_foliage_quad = a.mat == TSplineMatTag::FoliageSss
        && a.detail_freq > 12.0
        && b.mat == a.mat
        && c.mat == a.mat
        && d.mat == a.mat;
    let n_dot_min = if is_foliage_quad { n_dot_foliage } else { n_dot_std };
    (same_group || is_foliage_quad)
        && a.edge_cov >= 0.995
        && b.edge_cov >= 0.995
        && c.edge_cov >= 0.995
        && d.edge_cov >= 0.995
        && a.mat == b.mat
        && a.mat == c.mat
        && a.mat == d.mat
        && !matches!(a.mat, TSplineMatTag::EyeCornea | TSplineMatTag::EyeIris | TSplineMatTag::Lips)
        && (tmax - tmin) < (z_base + tmin * z_rel)
        && planar_err < planar_lim
        && dot3(a.normal, d.normal) > n_dot_min
        && dot3(b.normal, c.normal) > n_dot_min
}

#[allow(clippy::too_many_arguments)]
fn shade_tspline_quad_smooth(
    w: usize,
    px0: usize,
    px1: usize,
    py0: usize,
    py1: usize,
    cx1: usize,
    cy1: usize,
    a: &TSplineResolvedPixel,
    b: &TSplineResolvedPixel,
    c: &TSplineResolvedPixel,
    d: &TSplineResolvedPixel,
    s00: [f32; 4],
    s10: [f32; 4],
    s01: [f32; 4],
    s11: [f32; 4],
    hdr_ptr: SendSlicePtr<[f32; 4]>,
    z_ptr: SendSlicePtr<f32>,
    cam: &CameraFrame,
    tsplines: &HfTSplineSoA,
    tgrid_ro: &TSplineTileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
    tile_dof: &mut bool,
) {
    let ro = cam.eye;
    let max_dr = s00[0].max(s10[0]).max(s01[0]).max(s11[0]) - s00[0].min(s10[0]).min(s01[0]).min(s11[0]);
    let max_dg = s00[1].max(s10[1]).max(s01[1]).max(s11[1]) - s00[1].min(s10[1]).min(s01[1]).min(s11[1]);
    let max_db = s00[2].max(s10[2]).max(s01[2]).max(s11[2]) - s00[2].min(s10[2]).min(s01[2]).min(s11[2]);
    let max_rgb = s00[0].max(s00[1]).max(s00[2])
        .max(s10[0].max(s10[1]).max(s10[2]))
        .max(s01[0].max(s01[1]).max(s01[2]))
        .max(s11[0].max(s11[1]).max(s11[2]))
        .max(0.0);
    let max_d = max_dr.max(max_dg).max(max_db);
    let rel_d = max_d / (max_rgb + 0.14);
    let is_foliage = a.mat == TSplineMatTag::FoliageSss && a.detail_freq > 12.0;
    let n_dot_interp = if is_foliage { 0.78 } else { 0.86 };
    let d_lim_interp = if is_foliage || (a.clearcoat <= 0.02 && a.metal <= 0.05) { 0.26 } else { 0.22 };
    let shade_interp = rel_d < d_lim_interp
        && dot3(a.normal, d.normal) > n_dot_interp
        && dot3(b.normal, c.normal) > n_dot_interp;
    let inv_dx = 1.0 / ((cx1 - px0).max(1) as f32);
    let inv_dy = 1.0 / ((cy1 - py0).max(1) as f32);
    if !shade_interp && rel_d < 1.65 && (px1 - px0) == 4 && (py1 - py0) == 4 {
        let shade_bi = |mx: usize, my: usize| -> [f32; 4] {
            let fx = (mx - px0) as f32 * inv_dx;
            let fy = (my - py0) as f32 * inv_dy;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let t_bi = a.t * w00 + b.t * w10 + c.t * w01 + d.t * w11;
            let rd = cam.ray_dir_px(mx, my);
            let n_bi = norm3([
                a.normal[0] * w00 + b.normal[0] * w10 + c.normal[0] * w01 + d.normal[0] * w11,
                a.normal[1] * w00 + b.normal[1] * w10 + c.normal[1] * w01 + d.normal[1] * w11,
                a.normal[2] * w00 + b.normal[2] * w10 + c.normal[2] * w01 + d.normal[2] * w11,
            ]);
            let alb_bi = [
                a.albedo[0] * w00 + b.albedo[0] * w10 + c.albedo[0] * w01 + d.albedo[0] * w11,
                a.albedo[1] * w00 + b.albedo[1] * w10 + c.albedo[1] * w01 + d.albedo[1] * w11,
                a.albedo[2] * w00 + b.albedo[2] * w10 + c.albedo[2] * w01 + d.albedo[2] * w11,
            ];
            let interp = TSplineResolvedPixel {
                t: t_bi,
                pos: add3(ro, mul3(rd, t_bi)),
                normal: n_bi,
                albedo: alb_bi,
                rough: a.rough * w00 + b.rough * w10 + c.rough * w01 + d.rough * w11,
                metal: a.metal * w00 + b.metal * w10 + c.metal * w01 + d.metal * w11,
                sss: a.sss * w00 + b.sss * w10 + c.sss * w01 + d.sss * w11,
                clearcoat: a.clearcoat * w00 + b.clearcoat * w10 + c.clearcoat * w01 + d.clearcoat * w11,
                emissive: a.emissive * w00 + b.emissive * w10 + c.emissive * w01 + d.emissive * w11,
                lineiness: a.lineiness * w00 + b.lineiness * w10 + c.lineiness * w01 + d.lineiness * w11,
                detail_amp: a.detail_amp,
                detail_freq: a.detail_freq,
                u: a.u * w00 + b.u * w10 + c.u * w01 + d.u * w11,
                v: a.v * w00 + b.v * w10 + c.v * w01 + d.v * w11,
                mean_curv: a.mean_curv * w00 + b.mean_curv * w10 + c.mean_curv * w01 + d.mean_curv * w11,
                mat: a.mat,
                patch_idx: a.patch_idx,
                blend_group: a.blend_group,
                did_hf_z_blend: a.did_hf_z_blend,
                edge_cov: (a.edge_cov * w00 + b.edge_cov * w10 + c.edge_cov * w01 + d.edge_cov * w11).clamp(0.35, 1.0),
            };
            shade_tspline_hyperfocal(&interp, rd, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far)
        };
        let sm20 = shade_bi(px0 + 2, py0);
        let sm02 = shade_bi(px0, py0 + 2);
        let sm22 = shade_bi(px0 + 2, py0 + 2);
        let sm32 = shade_bi(cx1, py0 + 2);
        let sm23 = shade_bi(px0 + 2, cy1);
        let dx_c = cx1 - px0;
        let dy_c = cy1 - py0;
        let sub_grid = [
            (px0, px0 + 2, py0, py0 + 2, 0usize, 2usize, 0usize, 2usize, s00, sm20, sm02, sm22),
            (px0 + 2, px0 + 4, py0, py0 + 2, 2, dx_c, 0, 2, sm20, s10, sm22, sm32),
            (px0, px0 + 2, py0 + 2, py0 + 4, 0, 2, 2, dy_c, sm02, sm22, s01, sm23),
            (px0 + 2, px0 + 4, py0 + 2, py0 + 4, 2, dx_c, 2, dy_c, sm22, sm32, sm23, s11),
        ];
        for &(sx0, sx1, sy0, sy1, ux0, ux1, uy0, uy1, q00, q10, q01, q11) in &sub_grid {
            let inv_du = 1.0 / ((ux1 - ux0).max(1) as f32);
            let inv_dv = 1.0 / ((uy1 - uy0).max(1) as f32);
            for py in sy0..sy1 {
                let row = py * w;
                let fy_s = ((py - py0) - uy0) as f32 * inv_dv;
                let fy_q = (py - py0) as f32 * inv_dy;
                for px in sx0..sx1 {
                    let pidx = row + px;
                    let cur_z = unsafe { *z_ptr.get_mut(pidx) };
                    let fx_q = (px - px0) as f32 * inv_dx;
                    let w00_q = (1.0 - fx_q) * (1.0 - fy_q);
                    let w10_q = fx_q * (1.0 - fy_q);
                    let w01_q = (1.0 - fx_q) * fy_q;
                    let w11_q = fx_q * fy_q;
                    let t_bi = a.t * w00_q + b.t * w10_q + c.t * w01_q + d.t * w11_q;
                    if t_bi >= cur_z {
                        continue;
                    }
                    let fx_s = ((px - px0) - ux0) as f32 * inv_du;
                    let s00_w = (1.0 - fx_s) * (1.0 - fy_s);
                    let s10_w = fx_s * (1.0 - fy_s);
                    let s01_w = (1.0 - fx_s) * fy_s;
                    let s11_w = fx_s * fy_s;
                    let shaded = [
                        q00[0] * s00_w + q10[0] * s10_w + q01[0] * s01_w + q11[0] * s11_w,
                        q00[1] * s00_w + q10[1] * s10_w + q01[1] * s01_w + q11[1] * s11_w,
                        q00[2] * s00_w + q10[2] * s10_w + q01[2] * s01_w + q11[2] * s11_w,
                        q00[3] * s00_w + q10[3] * s10_w + q01[3] * s01_w + q11[3] * s11_w,
                    ];
                    if shaded[3].abs() >= 0.08 {
                        *tile_dof = true;
                    }
                    unsafe {
                        z_ptr.write(pidx, t_bi);
                        hdr_ptr.write(pidx, shaded);
                    }
                }
            }
        }
        return;
    }
    for py in py0..py1 {
        let row = py * w;
        let fy = (py - py0) as f32 * inv_dy;
        for px in px0..px1 {
            let pidx = row + px;
            let cur_z = unsafe { *z_ptr.get_mut(pidx) };
            let fx = (px - px0) as f32 * inv_dx;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let t_bi = a.t * w00 + b.t * w10 + c.t * w01 + d.t * w11;
            if t_bi >= cur_z {
                continue;
            }
            let shaded = if px == px0 && py == py0 {
                s00
            } else if shade_interp {
                [
                    s00[0] * w00 + s10[0] * w10 + s01[0] * w01 + s11[0] * w11,
                    s00[1] * w00 + s10[1] * w10 + s01[1] * w01 + s11[1] * w11,
                    s00[2] * w00 + s10[2] * w10 + s01[2] * w01 + s11[2] * w11,
                    s00[3] * w00 + s10[3] * w10 + s01[3] * w01 + s11[3] * w11,
                ]
            } else {
                let rd = cam.ray_dir_px(px, py);
                let n_bi = norm3([
                    a.normal[0] * w00 + b.normal[0] * w10 + c.normal[0] * w01 + d.normal[0] * w11,
                    a.normal[1] * w00 + b.normal[1] * w10 + c.normal[1] * w01 + d.normal[1] * w11,
                    a.normal[2] * w00 + b.normal[2] * w10 + c.normal[2] * w01 + d.normal[2] * w11,
                ]);
                let alb_bi = [
                    a.albedo[0] * w00 + b.albedo[0] * w10 + c.albedo[0] * w01 + d.albedo[0] * w11,
                    a.albedo[1] * w00 + b.albedo[1] * w10 + c.albedo[1] * w01 + d.albedo[1] * w11,
                    a.albedo[2] * w00 + b.albedo[2] * w10 + c.albedo[2] * w01 + d.albedo[2] * w11,
                ];
                let interp = TSplineResolvedPixel {
                    t: t_bi,
                    pos: add3(ro, mul3(rd, t_bi)),
                    normal: n_bi,
                    albedo: alb_bi,
                    rough: a.rough * w00 + b.rough * w10 + c.rough * w01 + d.rough * w11,
                    metal: a.metal * w00 + b.metal * w10 + c.metal * w01 + d.metal * w11,
                    sss: a.sss * w00 + b.sss * w10 + c.sss * w01 + d.sss * w11,
                    clearcoat: a.clearcoat * w00 + b.clearcoat * w10 + c.clearcoat * w01 + d.clearcoat * w11,
                    emissive: a.emissive * w00 + b.emissive * w10 + c.emissive * w01 + d.emissive * w11,
                    lineiness: a.lineiness * w00 + b.lineiness * w10 + c.lineiness * w01 + d.lineiness * w11,
                    detail_amp: a.detail_amp,
                    detail_freq: a.detail_freq,
                    u: a.u * w00 + b.u * w10 + c.u * w01 + d.u * w11,
                    v: a.v * w00 + b.v * w10 + c.v * w01 + d.v * w11,
                    mean_curv: a.mean_curv * w00 + b.mean_curv * w10 + c.mean_curv * w01 + d.mean_curv * w11,
                    mat: a.mat,
                    patch_idx: a.patch_idx,
                    blend_group: a.blend_group,
                    did_hf_z_blend: a.did_hf_z_blend,
                    edge_cov: (a.edge_cov * w00 + b.edge_cov * w10 + c.edge_cov * w01 + d.edge_cov * w11).clamp(0.35, 1.0),
                };
                shade_tspline_hyperfocal(
                    &interp, rd, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far,
                )
            };
            if shaded[3].abs() >= 0.08 {
                *tile_dof = true;
            }
            unsafe {
                z_ptr.write(pidx, t_bi);
                hdr_ptr.write(pidx, shaded);
            }
        }
    }
}

/// Adaptive 4x4 -> 2x2 sub-quad accelerator + 4-wide row packet culling (`cull_tspline_bounds_4wide`).
#[allow(clippy::too_many_arguments)]
fn shade_tspline_quad_adaptive_2x2(
    tid: usize,
    sub_bit: u16,
    w: usize,
    px0: usize,
    py0: usize,
    cx1: usize,
    cy1: usize,
    qx: usize,
    qy: usize,
    gx1: usize,
    gy1: usize,
    h00: Option<TSplineResolvedPixel>,
    r00: [f32; 3],
    h10: Option<TSplineResolvedPixel>,
    r10: [f32; 3],
    h01: Option<TSplineResolvedPixel>,
    r01: [f32; 3],
    h11: Option<TSplineResolvedPixel>,
    r11: [f32; 3],
    shade_corner: &mut dyn FnMut(usize, usize, &TSplineResolvedPixel, [f32; 3]) -> [f32; 4],
    hdr_ptr: SendSlicePtr<[f32; 4]>,
    z_ptr: SendSlicePtr<f32>,
    cam: &CameraFrame,
    tsplines: &HfTSplineSoA,
    tgrid_ro: &TSplineTileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
    tile_dof: &mut bool,
    local_z_blends: &mut u32,
) {
    let ro = cam.eye;
    let tile_cnt = tgrid_ro.tile_counts[tid];
    let dx_c = cx1 - px0;
    let dy_c = cy1 - py0;
    let h32_x = px0 + 3;
    let h23_y = py0 + 3;
    let mid_coords = [(px0 + 2, py0), (px0, py0 + 2), (px0 + 2, py0 + 2), (h32_x, py0 + 2)];
    let mut mid_rds = [[0.0_f32; 3]; 4];
    let mut mid_zs = [0.0_f32; 4];
    for i in 0..4usize {
        mid_rds[i] = cam.ray_dir_px(mid_coords[i].0, mid_coords[i].1);
        mid_zs[i] = unsafe { *z_ptr.get_mut(mid_coords[i].1 * w + mid_coords[i].0) };
    }
    let mid4 = if tile_cnt >= 1 {
        eval_tile_tspline_row4(
            ro, &mid_rds, &mid_zs, 0xF, sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus,
        )
    } else {
        [
            eval_tile_tspline_pixel(ro, mid_rds[0], mid_zs[0], sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus),
            eval_tile_tspline_pixel(ro, mid_rds[1], mid_zs[1], sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus),
            eval_tile_tspline_pixel(ro, mid_rds[2], mid_zs[2], sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus),
            eval_tile_tspline_pixel(ro, mid_rds[3], mid_zs[3], sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus),
        ]
    };
    let r23 = cam.ray_dir_px(px0 + 2, h23_y);
    let z23 = unsafe { *z_ptr.get_mut(h23_y * w + px0 + 2) };
    let h23 = eval_tile_tspline_pixel(ro, r23, z23, sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus);

    let (h20, h02, h22, h32) = (mid4[0], mid4[1], mid4[2], mid4[3]);
    let (r20, r02, r22, r32) = (mid_rds[0], mid_rds[1], mid_rds[2], mid_rds[3]);
    for hp in [&h20, &h02, &h22, &h32, &h23].into_iter().flatten() {
        if hp.did_hf_z_blend {
            *local_z_blends += 1;
        }
    }

    let mut mid_shade: [Option<[f32; 4]>; 5] = [None; 5];
    let mut shade_mid = |mi: usize, hit: &TSplineResolvedPixel, rd_m: [f32; 3]| -> [f32; 4] {
        if let Some(sv) = mid_shade[mi] {
            sv
        } else {
            let sv = shade_tspline_hyperfocal(hit, rd_m, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far);
            mid_shade[mi] = Some(sv);
            sv
        }
    };

    let mut handled_sub = [false; 4];
    let sub_defs = [
        (0usize, px0, px0 + 2, py0, py0 + 2, 0usize, 2usize, 0usize, 2usize, h00, r00, h20, r20, h02, r02, h22, r22, Some((qx, qy)), None, None, None, (-1i8, 0i8, 1i8, 2i8)),
        (1, px0 + 2, px0 + 4, py0, py0 + 2, 2, dx_c, 0, 2, h20, r20, h10, r10, h22, r22, h32, r32, None, Some((gx1, qy)), None, None, (0, -1, 2, 3)),
        (2, px0, px0 + 2, py0 + 2, py0 + 4, 0, 2, 2, dy_c, h02, r02, h22, r22, h01, r01, h23, r23, None, None, Some((qx, gy1)), None, (1, 2, -1, 4)),
        (3, px0 + 2, px0 + 4, py0 + 2, py0 + 4, 2, dx_c, 2, dy_c, h22, r22, h32, r32, h23, r23, h11, r11, None, None, None, Some((gx1, gy1)), (2, 3, 4, -1)),
    ];
    let any_all_none = sub_defs
        .iter()
        .any(|d| d.9.is_none() && d.11.is_none() && d.13.is_none() && d.15.is_none());
    let sub_coarse_skip = if any_all_none {
        let cnt = tile_cnt as usize;
        let base_t = tid * crate::hf_tspline_analytic::MAX_TILE_TSPLINES;
        let mut sub_coarse = true;
        for tk in 0..cnt {
            if (tgrid_ro.patch_submasks[base_t + tk] & sub_bit) != 0 {
                let pid = tgrid_ro.tile_ids[base_t + tk] as usize;
                if tsplines.bound_r[pid] < 0.08 || tspline_is_slender(tsplines, pid, 0.036) {
                    sub_coarse = false;
                    break;
                }
            }
        }
        sub_coarse
    } else {
        false
    };
    for &(si, sx0, sx1, sy0, sy1, ux0, ux1, uy0, uy1, a_o, ra, b_o, rb, c_o, rc, d_o, rd_d, ca, cb, cc, cd, (ma, mb, mc, md)) in &sub_defs {
        if sub_coarse_skip && a_o.is_none() && b_o.is_none() && c_o.is_none() && d_o.is_none() {
            handled_sub[si] = true;
            continue;
        }
        if let (Some(a), Some(b), Some(c), Some(d)) = (a_o, b_o, c_o, d_o) {
            if is_smooth_tspline_quad(&a, &b, &c, &d, 0.86, 0.78, 0.28, 0.07, 0.06) {
                handled_sub[si] = true;
                let s00 = if let Some((gx, gy)) = ca { shade_corner(gx, gy, &a, ra) } else { shade_mid(ma as usize, &a, ra) };
                let s10 = if let Some((gx, gy)) = cb { shade_corner(gx, gy, &b, rb) } else { shade_mid(mb as usize, &b, rb) };
                let s01 = if let Some((gx, gy)) = cc { shade_corner(gx, gy, &c, rc) } else { shade_mid(mc as usize, &c, rc) };
                let s11 = if let Some((gx, gy)) = cd { shade_corner(gx, gy, &d, rd_d) } else { shade_mid(md as usize, &d, rd_d) };
                let inv_du = 1.0 / ((ux1 - ux0).max(1) as f32);
                let inv_dv = 1.0 / ((uy1 - uy0).max(1) as f32);
                for py in sy0..sy1 {
                    let row = py * w;
                    let fy = ((py - py0) - uy0) as f32 * inv_dv;
                    for px in sx0..sx1 {
                        let pidx = row + px;
                        let cur_z = unsafe { *z_ptr.get_mut(pidx) };
                        let fx = ((px - px0) - ux0) as f32 * inv_du;
                        let w00 = (1.0 - fx) * (1.0 - fy);
                        let w10 = fx * (1.0 - fy);
                        let w01 = (1.0 - fx) * fy;
                        let w11 = fx * fy;
                        let t_bi = a.t * w00 + b.t * w10 + c.t * w01 + d.t * w11;
                        if t_bi >= cur_z {
                            continue;
                        }
                        let shaded = [
                            s00[0] * w00 + s10[0] * w10 + s01[0] * w01 + s11[0] * w11,
                            s00[1] * w00 + s10[1] * w10 + s01[1] * w01 + s11[1] * w11,
                            s00[2] * w00 + s10[2] * w10 + s01[2] * w01 + s11[2] * w11,
                            s00[3] * w00 + s10[3] * w10 + s01[3] * w01 + s11[3] * w11,
                        ];
                        if shaded[3].abs() >= 0.08 {
                            *tile_dof = true;
                        }
                        unsafe {
                            z_ptr.write(pidx, t_bi);
                            hdr_ptr.write(pidx, shaded);
                        }
                    }
                }
            }
        }
    }

    if handled_sub == [true, true, true, true] {
        return;
    }

    for py in py0..(py0 + 4) {
        let row = py * w;
        let ry = py - py0;
        let sub_row = if ry < 2 { 0 } else { 2 };
        if handled_sub[sub_row] && handled_sub[sub_row + 1] {
            continue;
        }
        let mut rds = [[0.0_f32; 3]; 4];
        let mut cur_zs = [0.0_f32; 4];
        let mut active_mask = 0u8;
        let mut cached_info: [(i8, Option<TSplineResolvedPixel>, [f32; 3]); 4] = [(-1, None, [0.0; 3]); 4];
        for lane in 0..4usize {
            let sq = sub_row + (lane >> 1);
            if handled_sub[sq] {
                continue;
            }
            let pidx = row + px0 + lane;
            // SAFETY: `(px0 + lane, py)` is uniquely owned by this subquad worker.
            let cur_z = unsafe { *z_ptr.get_mut(pidx) };
            cur_zs[lane] = cur_z;
            match (lane, ry) {
                (0, 0) => cached_info[lane] = ((qy * 5 + qx) as i8, h00, r00),
                (3, 0) if dx_c == 3 => cached_info[lane] = ((qy * 5 + gx1) as i8, h10, r10),
                (0, 3) if dy_c == 3 => cached_info[lane] = ((gy1 * 5 + qx) as i8, h01, r01),
                (3, 3) if dx_c == 3 && dy_c == 3 => cached_info[lane] = ((gy1 * 5 + gx1) as i8, h11, r11),
                (2, 0) => cached_info[lane] = (-3, h20, r20),
                (0, 2) => cached_info[lane] = (-4, h02, r02),
                (2, 2) => cached_info[lane] = (-5, h22, r22),
                (3, 2) => cached_info[lane] = (-6, h32, r32),
                (2, 3) => cached_info[lane] = (-7, h23, r23),
                _ => {
                    rds[lane] = cam.ray_dir_px(px0 + lane, py);
                    active_mask |= 1u8 << lane;
                }
            }
        }
        let pkt_hits = if active_mask.count_ones() >= 2 || (active_mask != 0 && tile_cnt >= 2) {
            eval_tile_tspline_row4(
                ro, &rds, &cur_zs, active_mask, sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus,
            )
        } else if active_mask != 0 {
            let mut res = [None; 4];
            for lane in 0..4usize {
                if (active_mask & (1u8 << lane)) != 0 {
                    res[lane] = eval_tile_tspline_pixel(
                        ro, rds[lane], cur_zs[lane], sub_bit, tid, tsplines, tgrid_ro, rp.ecc, rp.focus,
                    );
                }
            }
            res
        } else {
            [None; 4]
        };
        for lane in 0..4usize {
            let sq = sub_row + (lane >> 1);
            if handled_sub[sq] {
                continue;
            }
            let (ci_opt, ch, crd) = cached_info[lane];
            let (hit_opt, rd) = if ci_opt != -1 {
                (ch, crd)
            } else {
                if let Some(ref hpx) = pkt_hits[lane] {
                    if hpx.did_hf_z_blend {
                        *local_z_blends += 1;
                    }
                }
                (pkt_hits[lane], rds[lane])
            };
            let Some(hit) = hit_opt else {
                continue;
            };
            if hit.t >= cur_zs[lane] {
                continue;
            }
            let shaded = if ci_opt >= 0 {
                let ci = ci_opt as usize;
                shade_corner(ci % 5, ci / 5, &hit, rd)
            } else if ci_opt <= -3 {
                shade_mid((-3 - ci_opt) as usize, &hit, rd)
            } else {
                shade_tspline_hyperfocal(
                    &hit, rd, cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far,
                )
            };
            let pidx = row + px0 + lane;
            let out_shaded = if hit.edge_cov < 0.995 {
                // SAFETY: `pidx` is uniquely owned by this subquad worker.
                let prev_hdr = unsafe { *hdr_ptr.get_mut(pidx) };
                let a = hit.edge_cov;
                let ia = 1.0 - a;
                [
                    prev_hdr[0] * ia + shaded[0] * a,
                    prev_hdr[1] * ia + shaded[1] * a,
                    prev_hdr[2] * ia + shaded[2] * a,
                    shaded[3],
                ]
            } else {
                shaded
            };
            if out_shaded[3].abs() >= 0.08 {
                *tile_dof = true;
            }
            // SAFETY: `pidx` is uniquely owned by this subquad worker.
            unsafe {
                z_ptr.write(pidx, hit.t);
                hdr_ptr.write(pidx, out_shaded);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecstatica_models::{ModelKind, ModelSceneState};

    #[test]
    fn test_tspline_tile_split_zero_seam_parity() {
        let w = 1280usize;
        let h = 720usize;
        let mut st = ModelSceneState::new(0, 0);
        st.switch_model(ModelKind::OrganicFractalTree);
        st.time = 0.05;
        st.step(0.0);
        let cam = st.camera_frame(w, h);
        let rp = st.render_params(&cam);
        let inv_asinh_far = 1.0 / hf_asinh_fast_f32(4800.0 * 0.0014 * rp.focus.abs().max(0.25)).max(1e-4);

        let mut grid = TSplineTileGrid::new(w, h);
        grid.bin_tsplines(&cam, &st.tsplines, rp.ecc, rp.focus);
        let tid = grid
            .active_tiles
            .iter()
            .copied()
            .find(|&t| {
                let ti = t as usize;
                grid.tile_counts[ti] >= 5 && grid.tile_submasks[ti] == 0xFFFF
            })
            .expect("expected active 0xFFFF tile in OrganicFractalTree");

        let bh = h.div_ceil(4);
        let dof_active: Vec<AtomicBool> = (0..bh).map(|_| AtomicBool::new(false)).collect();
        let tx = (tid as usize) % grid.tiles_x;
        let ty = (tid as usize) / grid.tiles_x;
        let x0 = tx * TILE_SIZE;
        let y0 = ty * TILE_SIZE;

        let mut base_hdr = vec![[0.0_f32; 4]; w * h];
        let mut base_z = vec![FAR_VIEW_DIST; w * h];
        let mut cz = [FAR_VIEW_DIST; 25];
        for gy in 0..5usize {
            let py = (y0 + gy * 4).min(h - 1);
            for gx in 0..5usize {
                let px = (x0 + gx * 4).min(w - 1);
                cz[gy * 5 + gx] = base_z[py * w + px];
            }
        }

        let mut sq = 0u32;
        let mut tq = 0u32;
        let mut zb = 0u32;
        shade_tspline_tile_job(
            tid << 6,
            grid.tiles_x,
            w,
            h,
            false,
            bh,
            &dof_active,
            SendSlicePtr::new(&mut base_hdr),
            SendSlicePtr::new(&mut base_z),
            None,
            &cam,
            &st.tsplines,
            &grid,
            &rp,
            &st.lanterns,
            inv_asinh_far,
            &mut sq,
            &mut tq,
            &mut zb,
        );

        let run_modes = |modes: &[u32]| -> (Vec<[f32; 4]>, Vec<f32>) {
            let mut hdr = vec![[0.0_f32; 4]; w * h];
            let mut z = vec![FAR_VIEW_DIST; w * h];
            let hdr_p = SendSlicePtr::new(&mut hdr);
            let z_p = SendSlicePtr::new(&mut z);
            for &m in modes {
                let mut lsq = 0u32;
                let mut ltq = 0u32;
                let mut lzb = 0u32;
                shade_tspline_tile_job(
                    (tid << 6) | m,
                    grid.tiles_x,
                    w,
                    h,
                    false,
                    bh,
                    &dof_active,
                    hdr_p,
                    z_p,
                    Some(&cz),
                    &cam,
                    &st.tsplines,
                    &grid,
                    &rp,
                    &st.lanterns,
                    inv_asinh_far,
                    &mut lsq,
                    &mut ltq,
                    &mut lzb,
                );
            }
            (hdr, z)
        };

        let m_16x4: Vec<u32> = (3..=6).collect();
        let m_8x8: Vec<u32> = (31..=34).collect();
        let m_8x4: Vec<u32> = (23..=30).collect();
        let m_4x4: Vec<u32> = (7..=22).collect();
        for (name, modes) in [
            ("16x4", &m_16x4[..]),
            ("8x8", &m_8x8[..]),
            ("8x4", &m_8x4[..]),
            ("4x4", &m_4x4[..]),
        ] {
            let (hdr, _z) = run_modes(modes);
            let mut max_diff = 0.0_f32;
            for dy in 0..TILE_SIZE {
                let py = y0 + dy;
                if py >= h {
                    continue;
                }
                for dx in 0..TILE_SIZE {
                    let px = x0 + dx;
                    if px >= w {
                        continue;
                    }
                    let idx = py * w + px;
                    for c in 0..4usize {
                        let d = (hdr[idx][c] - base_hdr[idx][c]).abs();
                        if d > max_diff {
                            max_diff = d;
                        }
                    }
                }
            }
            assert!(
                max_diff < 1e-4,
                "tile split mode {} differed from unsplit: max_diff={}",
                name,
                max_diff
            );
        }
    }
}
