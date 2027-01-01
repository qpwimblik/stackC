//! Hyper-Focal T-Spline Surface Shading & Week-2 4D Light Transport (`HfTSplineShade`).
//!
//! Pure `std`, zero circular dependencies (imports only `hf_tspline_core`, `ecstatica_core`,
//! `hf_particulate`, `hyperfocal`). Implements:
//! - Compact O(1) **4D Zonal-Harmonic Bounce Irradiance Probe** (`eval_4d_zonal_bounce_irradiance`)
//! - **Distance-Widening Soft Penumbra Shadows & Cone AO** (`eval_tspline_shadow_ao_bounce`)
//! - **Curvature-Driven Pre-Integrated Skin SSS**, **Dual-Layer Snell Eye Refraction**,
//!   and **Tea/Glass Beer-Lambert Caustics** (`eval_material_micro_surface`)
//! - **Henyey-Greenstein Mie Backlit Mist** + GGX + Marschner + 4D Hopf Clearcoat (`shade_tspline_hyperfocal`).

use std::f32::consts::PI;

use crate::ecstatica_core::{
    add3, cross3, dot3, fast_atan2, fast_cos, fast_exp_neg, fast_sin, fbm2, mix3, mul3, noise3,
    norm3, smoothstep_f32, sub3, CameraFrame, LanternLight, RenderParams, SendSlicePtr,
    FAR_VIEW_DIST, NEAR_CLIP,
};
use crate::hf_particulate::{eval_particulate_fiber_grain, hf_fiber_preset_by_lineiness};
use crate::hf_tspline_core::{
    HfTSplineSoA, TSplineMatTag, TSplinePatchKind, TSplineResolvedPixel, TSplineTileGrid,
    MAX_SHADOW_CASTERS,
};
use crate::hyperfocal::{
    eval_hf_4d_glome_lighting_fast_f32, hf_aerial_perspective_fast_f32, hf_asinh_fast_f32,
    hf_clip_guard_f32, hf_hair_marschner_lobe, hf_macro_relief_f32, hf_wet_asphalt_fresnel_fast,
    hf_z_to_coc_f32,
};

const INV_PI: f32 = 1.0 / PI;
const PORCELAIN_SOFTBOX_DIR: [f32; 3] = [-0.45962407, 0.55954236, 0.68943614];

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_caster_precomp(
    c_idx: usize,
    d2: f32,
    inv_d: f32,
    ndr: f32,
    along: f32,
    d_perp_sq: f32,
    skip_patch: u16,
    skip_group: u16,
    grid: &TSplineTileGrid,
    prox_active: bool,
    ao_active: bool,
    sh_active: bool,
    sh: &mut f32,
    ao: &mut f32,
    bounce_rgb: &mut [f32; 3],
    bounce_weight_sum: &mut f32,
) {
    if grid.sh_pidx[c_idx] == skip_patch {
        return;
    }
    if skip_group != 0 && grid.sh_bgrp[c_idx] == skip_group && d2 < grid.sh_r2_self[c_idx] {
        return;
    }
    let r_occ = grid.sh_rocc[c_idx];
    let r_occ2 = grid.sh_rocc2[c_idx];
    let do_prox = prox_active && d2 < 3.5 * r_occ2;
    let do_ao = ao_active && ndr > 0.0 && d2 < 16.0 * r_occ2 + 1.0 && ndr * ndr > 0.0004 * d2;
    if do_prox || do_ao {
        if do_prox {
            let prox_w = smoothstep_f32(3.5 * r_occ2, 0.35 * r_occ2, d2);
            let dir_w = 0.35 + 0.65 * (-ndr * inv_d).clamp(0.0, 1.0);
            let bw = prox_w * dir_w * 0.48;
            bounce_rgb[0] += grid.sh_col_r[c_idx] * bw;
            bounce_rgb[1] += grid.sh_col_g[c_idx] * bw;
            bounce_rgb[2] += grid.sh_col_b[c_idx] * bw;
            *bounce_weight_sum += bw;
        }
        if do_ao {
            let ndo = ndr * inv_d;
            let solid = (r_occ2 / (d2 + r_occ2 * 0.5)) * ndo * 0.68;
            *ao = (*ao - solid).max(0.24);
        }
    }
    if sh_active && along > 0.04 {
        let contact_w = smoothstep_f32(0.03, 0.38, along);
        let penumbra_r = 0.026 + (0.082 + 0.118 * contact_w) * along;
        let r_eff = r_occ * 0.72;
        let edge_hi = r_eff + penumbra_r;
        if d_perp_sq < edge_hi * edge_hi {
            let d_perp = d_perp_sq.sqrt();
            let edge_lo = (r_eff - penumbra_r * 0.85).max(0.0);
            let occ = 1.0 - smoothstep_f32(edge_lo, edge_hi, d_perp);
            let dist_att = 1.0 / (1.0 + 0.055 * along * along);
            *sh = (*sh * (1.0 - 0.88 * occ * dist_att)).max(0.04);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_caster_shadow_ao_bounce(
    c_idx: usize,
    p: [f32; 3],
    n: [f32; 3],
    sun_dir: [f32; 3],
    skip_patch: u16,
    skip_group: u16,
    grid: &TSplineTileGrid,
    sh: &mut f32,
    ao: &mut f32,
    bounce_rgb: &mut [f32; 3],
    bounce_weight_sum: &mut f32,
) {
    if grid.sh_pidx[c_idx] == skip_patch {
        return;
    }
    let rel = [
        grid.sh_cx[c_idx] - p[0],
        grid.sh_cy[c_idx] - p[1],
        grid.sh_cz[c_idx] - p[2],
    ];
    let d2 = dot3(rel, rel).max(1e-4);
    let inv_d = 1.0 / d2.sqrt();
    let ndr = dot3(n, rel);
    let along = dot3(rel, sun_dir);
    let d_perp_sq = (d2 - along * along).max(0.0);
    accumulate_caster_precomp(
        c_idx, d2, inv_d, ndr, along, d_perp_sq, skip_patch, skip_group, grid,
        true, true, true, sh, ao, bounce_rgb, bounce_weight_sum,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_casters_avx2(
    p: [f32; 3],
    n: [f32; 3],
    sun_dir: [f32; 3],
    skip_patch: u16,
    skip_group: u16,
    grid: &TSplineTileGrid,
    max_c: usize,
    sh: &mut f32,
    ao: &mut f32,
    bounce_rgb: &mut [f32; 3],
    bounce_weight_sum: &mut f32,
) -> usize {
    use std::arch::x86_64::*;
    let mut ci = 0usize;
    let px8 = _mm256_set1_ps(p[0]);
    let py8 = _mm256_set1_ps(p[1]);
    let pz8 = _mm256_set1_ps(p[2]);
    let nx8 = _mm256_set1_ps(n[0]);
    let ny8 = _mm256_set1_ps(n[1]);
    let nz8 = _mm256_set1_ps(n[2]);
    let sx8 = _mm256_set1_ps(sun_dir[0]);
    let sy8 = _mm256_set1_ps(sun_dir[1]);
    let sz8 = _mm256_set1_ps(sun_dir[2]);
    let z8 = _mm256_setzero_ps();
    let eps8 = _mm256_set1_ps(1e-4);
    let k35_8 = _mm256_set1_ps(3.5);
    let k16_8 = _mm256_set1_ps(16.0);
    let k1_8 = _mm256_set1_ps(1.0);
    let half8 = _mm256_set1_ps(0.5);
    let one_half8 = _mm256_set1_ps(1.5);
    let k0004_8 = _mm256_set1_ps(0.0004);
    let k04_8 = _mm256_set1_ps(0.04);
    let k072_8 = _mm256_set1_ps(0.72);
    let k026_8 = _mm256_set1_ps(0.026);
    let k20_8 = _mm256_set1_ps(0.20);

    while ci + 8 <= max_c {
        let rel_x = _mm256_sub_ps(_mm256_loadu_ps(grid.sh_cx.as_ptr().add(ci)), px8);
        let rel_y = _mm256_sub_ps(_mm256_loadu_ps(grid.sh_cy.as_ptr().add(ci)), py8);
        let rel_z = _mm256_sub_ps(_mm256_loadu_ps(grid.sh_cz.as_ptr().add(ci)), pz8);
        let rocc = _mm256_loadu_ps(grid.sh_rocc.as_ptr().add(ci));
        let rocc2 = _mm256_loadu_ps(grid.sh_rocc2.as_ptr().add(ci));

        let d2_raw = _mm256_fmadd_ps(rel_x, rel_x, _mm256_fmadd_ps(rel_y, rel_y, _mm256_mul_ps(rel_z, rel_z)));
        let d2 = _mm256_max_ps(d2_raw, eps8);
        let ndr = _mm256_fmadd_ps(nx8, rel_x, _mm256_fmadd_ps(ny8, rel_y, _mm256_mul_ps(nz8, rel_z)));
        let along = _mm256_fmadd_ps(sx8, rel_x, _mm256_fmadd_ps(sy8, rel_y, _mm256_mul_ps(sz8, rel_z)));

        let prox_m = if *bounce_weight_sum < 0.99 {
            _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(d2, _mm256_mul_ps(k35_8, rocc2)))
        } else {
            0
        };
        let ao_m = if *ao > 0.245 {
            let ao_ok = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GT_OQ>(ndr, z8),
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OQ>(d2, _mm256_fmadd_ps(k16_8, rocc2, k1_8)),
                    _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_mul_ps(ndr, ndr), _mm256_mul_ps(k0004_8, d2)),
                ),
            );
            _mm256_movemask_ps(ao_ok)
        } else {
            0
        };

        let (sh_m, d_perp_sq) = if *sh > 0.05 {
            let dp2 = _mm256_max_ps(_mm256_sub_ps(d2, _mm256_mul_ps(along, along)), z8);
            let pen_hi = _mm256_fmadd_ps(k20_8, along, k026_8);
            let edge_hi = _mm256_fmadd_ps(k072_8, rocc, pen_hi);
            let sh_ok = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GT_OQ>(along, k04_8),
                _mm256_cmp_ps::<_CMP_LT_OQ>(dp2, _mm256_mul_ps(edge_hi, edge_hi)),
            );
            (_mm256_movemask_ps(sh_ok), dp2)
        } else {
            (0, z8)
        };

        let mut active = (prox_m | ao_m | sh_m) & 0xFF;
        if active != 0 {
            let mut d2_arr = [0.0_f32; 8];
            let mut inv_d_arr = [0.0_f32; 8];
            let mut ndr_arr = [0.0_f32; 8];
            let mut along_arr = [0.0_f32; 8];
            let mut dperp_arr = [0.0_f32; 8];
            _mm256_storeu_ps(d2_arr.as_mut_ptr(), d2);
            if (prox_m | ao_m) != 0 {
                let r = _mm256_rsqrt_ps(d2);
                let inv_d8 = _mm256_mul_ps(
                    r,
                    _mm256_fnmadd_ps(_mm256_mul_ps(half8, d2), _mm256_mul_ps(r, r), one_half8),
                );
                _mm256_storeu_ps(inv_d_arr.as_mut_ptr(), inv_d8);
                _mm256_storeu_ps(ndr_arr.as_mut_ptr(), ndr);
            }
            if sh_m != 0 {
                _mm256_storeu_ps(along_arr.as_mut_ptr(), along);
                _mm256_storeu_ps(dperp_arr.as_mut_ptr(), d_perp_sq);
            }
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let bit = 1 << lane;
                accumulate_caster_precomp(
                    ci + lane, d2_arr[lane], inv_d_arr[lane], ndr_arr[lane], along_arr[lane], dperp_arr[lane],
                    skip_patch, skip_group, grid,
                    (prox_m & bit) != 0, (ao_m & bit) != 0, (sh_m & bit) != 0,
                    sh, ao, bounce_rgb, bounce_weight_sum,
                );
            }
        }
        if *sh <= 0.12 && *ao <= 0.245 && *bounce_weight_sum >= 0.99 {
            return max_c;
        }
        ci += 8;
    }

    if ci + 4 <= max_c {
        let px = _mm_set1_ps(p[0]);
        let py = _mm_set1_ps(p[1]);
        let pz = _mm_set1_ps(p[2]);
        let nx = _mm_set1_ps(n[0]);
        let ny = _mm_set1_ps(n[1]);
        let nz = _mm_set1_ps(n[2]);
        let sx = _mm_set1_ps(sun_dir[0]);
        let sy = _mm_set1_ps(sun_dir[1]);
        let sz = _mm_set1_ps(sun_dir[2]);
        let zero = _mm_setzero_ps();
        let eps_d2 = _mm_set1_ps(1e-4);
        let k35 = _mm_set1_ps(3.5);
        let k16 = _mm_set1_ps(16.0);
        let k1 = _mm_set1_ps(1.0);
        let half4 = _mm_set1_ps(0.5);
        let one_half4 = _mm_set1_ps(1.5);
        let k0004 = _mm_set1_ps(0.0004);
        let k04 = _mm_set1_ps(0.04);
        let k072 = _mm_set1_ps(0.72);
        let k026 = _mm_set1_ps(0.026);
        let k20 = _mm_set1_ps(0.20);

        while ci + 4 <= max_c {
            let rel_x = _mm_sub_ps(_mm_loadu_ps(grid.sh_cx.as_ptr().add(ci)), px);
            let rel_y = _mm_sub_ps(_mm_loadu_ps(grid.sh_cy.as_ptr().add(ci)), py);
            let rel_z = _mm_sub_ps(_mm_loadu_ps(grid.sh_cz.as_ptr().add(ci)), pz);
            let rocc = _mm_loadu_ps(grid.sh_rocc.as_ptr().add(ci));
            let rocc2 = _mm_loadu_ps(grid.sh_rocc2.as_ptr().add(ci));

            let d2_raw = _mm_fmadd_ps(rel_x, rel_x, _mm_fmadd_ps(rel_y, rel_y, _mm_mul_ps(rel_z, rel_z)));
            let d2 = _mm_max_ps(d2_raw, eps_d2);
            let ndr = _mm_fmadd_ps(nx, rel_x, _mm_fmadd_ps(ny, rel_y, _mm_mul_ps(nz, rel_z)));
            let along = _mm_fmadd_ps(sx, rel_x, _mm_fmadd_ps(sy, rel_y, _mm_mul_ps(sz, rel_z)));

            let prox_m = if *bounce_weight_sum < 0.99 {
                _mm_movemask_ps(_mm_cmplt_ps(d2, _mm_mul_ps(k35, rocc2)))
            } else {
                0
            };
            let ao_m = if *ao > 0.245 {
                let ao_ok = _mm_and_ps(
                    _mm_cmpgt_ps(ndr, zero),
                    _mm_and_ps(
                        _mm_cmplt_ps(d2, _mm_fmadd_ps(k16, rocc2, k1)),
                        _mm_cmpgt_ps(_mm_mul_ps(ndr, ndr), _mm_mul_ps(k0004, d2)),
                    ),
                );
                _mm_movemask_ps(ao_ok)
            } else {
                0
            };

            let (sh_m, d_perp_sq) = if *sh > 0.05 {
                let dp2 = _mm_max_ps(_mm_sub_ps(d2, _mm_mul_ps(along, along)), zero);
                let pen_hi = _mm_fmadd_ps(k20, along, k026);
                let edge_hi = _mm_fmadd_ps(k072, rocc, pen_hi);
                let sh_ok = _mm_and_ps(
                    _mm_cmpgt_ps(along, k04),
                    _mm_cmplt_ps(dp2, _mm_mul_ps(edge_hi, edge_hi)),
                );
                (_mm_movemask_ps(sh_ok), dp2)
            } else {
                (0, zero)
            };

            let mut active = (prox_m | ao_m | sh_m) & 0xF;
            if active != 0 {
                let mut d2_arr = [0.0_f32; 4];
                let mut inv_d_arr = [0.0_f32; 4];
                let mut ndr_arr = [0.0_f32; 4];
                let mut along_arr = [0.0_f32; 4];
                let mut dperp_arr = [0.0_f32; 4];
                _mm_storeu_ps(d2_arr.as_mut_ptr(), d2);
                if (prox_m | ao_m) != 0 {
                    let r = _mm_rsqrt_ps(d2);
                    let inv_d4 = _mm_mul_ps(
                        r,
                        _mm_fnmadd_ps(_mm_mul_ps(half4, d2), _mm_mul_ps(r, r), one_half4),
                    );
                    _mm_storeu_ps(inv_d_arr.as_mut_ptr(), inv_d4);
                    _mm_storeu_ps(ndr_arr.as_mut_ptr(), ndr);
                }
                if sh_m != 0 {
                    _mm_storeu_ps(along_arr.as_mut_ptr(), along);
                    _mm_storeu_ps(dperp_arr.as_mut_ptr(), d_perp_sq);
                }
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let bit = 1 << lane;
                    accumulate_caster_precomp(
                        ci + lane, d2_arr[lane], inv_d_arr[lane], ndr_arr[lane], along_arr[lane], dperp_arr[lane],
                        skip_patch, skip_group, grid,
                        (prox_m & bit) != 0, (ao_m & bit) != 0, (sh_m & bit) != 0,
                        sh, ao, bounce_rgb, bounce_weight_sum,
                    );
                }
            }
            if *sh <= 0.12 && *ao <= 0.245 && *bounce_weight_sum >= 0.99 {
                return max_c;
            }
            ci += 4;
        }
    }
    ci
}

#[inline(always)]
fn eval_tspline_shadow_ao_bounce(
    p: [f32; 3],
    n: [f32; 3],
    sun_dir: [f32; 3],
    skip_patch: u16,
    skip_group: u16,
    grid: &TSplineTileGrid,
    max_casters: usize,
) -> (f32, f32, [f32; 3]) {
    let mut sh = 1.0_f32;
    let mut ao = 1.0_f32;
    let mut bounce_rgb = [0.0_f32; 3];
    let mut bounce_weight_sum = 0.0_f32;
    let max_c = grid.sh_count.min(max_casters);
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut ci = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            ci = unsafe {
                eval_casters_avx2(
                    p, n, sun_dir, skip_patch, skip_group, grid, max_c,
                    &mut sh, &mut ao, &mut bounce_rgb, &mut bounce_weight_sum,
                )
            };
        }
    }

    for ci in ci..max_c {
        accumulate_caster_shadow_ao_bounce(
            ci, p, n, sun_dir, skip_patch, skip_group, grid,
            &mut sh, &mut ao, &mut bounce_rgb, &mut bounce_weight_sum,
        );
        if sh <= 0.12 && ao <= 0.245 && bounce_weight_sum >= 0.99 {
            break;
        }
    }
    if p[1] < 0.28 {
        let floor_w = 1.0 - smoothstep_f32(0.0, 0.28, p[1]);
        ao *= 0.68 + 0.32 * smoothstep_f32(0.0, 0.28, p[1]);
        let fw = 0.55 * floor_w;
        bounce_rgb[0] = bounce_rgb[0].max(grid.bounce_dn[0] * fw);
        bounce_rgb[1] = bounce_rgb[1].max(grid.bounce_dn[1] * fw);
        bounce_rgb[2] = bounce_rgb[2].max(grid.bounce_dn[2] * fw);
    }
    let b_norm = if bounce_weight_sum > 1.0 { 1.0 / bounce_weight_sum } else { 1.0 };
    (
        sh.clamp(0.10, 1.0),
        ao.clamp(0.18, 1.0),
        [
            (bounce_rgb[0] * b_norm).clamp(0.0, 1.15),
            (bounce_rgb[1] * b_norm).clamp(0.0, 1.15),
            (bounce_rgb[2] * b_norm).clamp(0.0, 1.15),
        ],
    )
}

/// Closed-form `O(1)` analytic inter-patch cone penumbra soft shadow and solid-angle AO.
#[inline]
pub fn eval_tspline_analytic_shadow_ao(
    p: [f32; 3],
    n: [f32; 3],
    sun_dir: [f32; 3],
    skip_patch: u16,
    skip_group: u16,
    _soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
) -> (f32, f32) {
    let (sh, ao, _) =
        eval_tspline_shadow_ao_bounce(p, n, sun_dir, skip_patch, skip_group, grid, MAX_SHADOW_CASTERS);
    (sh, ao)
}

/// Compact O(1) 4D Zonal-Harmonic Bounce Irradiance combining environment albedo,
/// upper/lower scene harmonic bands (`bounce_up`/`bounce_dn`/`bounce_l0`), and
/// near-field caster color bleed modulated by 4D conjugate caustic concentration.
#[inline]
pub fn eval_4d_zonal_bounce_irradiance(
    mn: [f32; 3],
    bounce_rgb: [f32; 3],
    hf4_conj: f32,
    sh: f32,
    ao: f32,
    grid: &TSplineTileGrid,
    rp: &RenderParams,
) -> [f32; 3] {
    let env_floor = match rp.showcase_env {
        1 => [0.76, 0.65, 0.52],
        2 => [0.24, 0.44, 0.18],
        3 => [0.48, 0.37, 0.25],
        4 => [0.56, 0.24, 0.18],
        5 => [0.22, 0.42, 0.16],
        _ => [0.30, 0.36, 0.42],
    };
    let hemi_t = smoothstep_f32(-0.55, 0.55, mn[1]);
    let zh_band = mix3(grid.bounce_dn, grid.bounce_up, hemi_t);
    let scene_zh = mix3(grid.bounce_l0, zh_band, 0.65);
    let floor_zh = mix3(env_floor, scene_zh, 0.32);

    let down_w = ((-mn[1] * 0.5 + 0.5).clamp(0.0, 1.0)).powi(2);
    let conj_w = (0.72 + 0.28 * hf4_conj).clamp(0.65, 1.25);
    let shadow_bounce = 1.0 - 0.55 * sh;
    let ao_w = 0.55 + 0.45 * ao;

    let env_w = (0.145 * down_w) * conj_w * ao_w;
    let bleed_w = (0.125 * shadow_bounce) * conj_w * ao_w;
    [
        (floor_zh[0] * env_w + bounce_rgb[0] * bleed_w).min(0.24),
        (floor_zh[1] * env_w + bounce_rgb[1] * bleed_w).min(0.24),
        (floor_zh[2] * env_w + bounce_rgb[2] * bleed_w).min(0.24),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn noise3_grad_avx2(
    x0: u32, x1: u32, y0: u32, y1: u32, z0: u32, z1: u32,
    ux: f32, uy: f32, uz: f32, dux: f32, duy: f32, duz: f32,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let h_v = _mm256_setr_epi32(
        (x0 ^ y0 ^ z0) as i32,
        (x1 ^ y0 ^ z0) as i32,
        (x0 ^ y1 ^ z0) as i32,
        (x1 ^ y1 ^ z0) as i32,
        (x0 ^ y0 ^ z1) as i32,
        (x1 ^ y0 ^ z1) as i32,
        (x0 ^ y1 ^ z1) as i32,
        (x1 ^ y1 ^ z1) as i32,
    );
    let s13 = _mm256_xor_si256(h_v, _mm256_srli_epi32::<13>(h_v));
    let mul = _mm256_mullo_epi32(s13, _mm256_set1_epi32(1274126177u32 as i32));
    let masked = _mm256_and_si256(
        _mm256_xor_si256(mul, _mm256_srli_epi32::<16>(mul)),
        _mm256_set1_epi32(0x00ff_ffff),
    );
    let vals = _mm256_mul_ps(
        _mm256_cvtepi32_ps(masked),
        _mm256_set1_ps(1.0 / 16777216.0),
    );
    let lo = _mm256_castps256_ps128(vals);
    let hi = _mm256_extractf128_ps::<1>(vals);
    let evens = _mm_shuffle_ps::<0x88>(lo, hi);
    let odds = _mm_shuffle_ps::<0xDD>(lo, hi);
    let diffs = _mm_sub_ps(odds, evens);
    let rx = _mm_fmadd_ps(diffs, _mm_set1_ps(ux), evens);
    let mut r = [0.0_f32; 4];
    let mut d = [0.0_f32; 4];
    _mm_storeu_ps(r.as_mut_ptr(), rx);
    _mm_storeu_ps(d.as_mut_ptr(), diffs);
    let ry0 = r[0] + (r[1] - r[0]) * uy;
    let ry1 = r[2] + (r[3] - r[2]) * uy;
    let val = ry0 + (ry1 - ry0) * uz;
    let dx0 = d[0] + (d[1] - d[0]) * uy;
    let dx1 = d[2] + (d[3] - d[2]) * uy;
    let gx = (dx0 + (dx1 - dx0) * uz) * dux;
    let gy = ((r[1] - r[0]) * (1.0 - uz) + (r[3] - r[2]) * uz) * duy;
    let gz = (ry1 - ry0) * duz;
    (val, gx, gy, gz)
}

#[inline(always)]
fn noise3_val_grad_xyz(p: [f32; 3]) -> (f32, f32, f32, f32) {
    let fx0 = p[0].floor();
    let fy0 = p[1].floor();
    let fz0 = p[2].floor();
    let ix = fx0 as i32;
    let iy = fy0 as i32;
    let iz = fz0 as i32;
    let fx = p[0] - fx0;
    let fy = p[1] - fy0;
    let fz = p[2] - fz0;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let dux = 6.0 * fx * (1.0 - fx);
    let duy = 6.0 * fy * (1.0 - fy);
    let duz = 6.0 * fz * (1.0 - fz);

    let x0 = (ix as u32).wrapping_mul(374761393);
    let x1 = (ix.wrapping_add(1) as u32).wrapping_mul(374761393);
    let y0 = (iy as u32).wrapping_mul(668265263);
    let y1 = (iy.wrapping_add(1) as u32).wrapping_mul(668265263);
    let z0 = (iz as u32).wrapping_mul(2147483647);
    let z1 = (iz.wrapping_add(1) as u32).wrapping_mul(2147483647);

    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            return unsafe {
                noise3_grad_avx2(x0, x1, y0, y1, z0, z1, ux, uy, uz, dux, duy, duz)
            };
        }
    }
    {
        let h_v = |hx: u32, hy: u32, hz: u32| -> f32 {
            let mut h = hx ^ hy ^ hz;
            h = (h ^ (h >> 13)).wrapping_mul(1274126177);
            ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16777216.0)
        };
        let n000 = h_v(x0, y0, z0);
        let n100 = h_v(x1, y0, z0);
        let n010 = h_v(x0, y1, z0);
        let n110 = h_v(x1, y1, z0);
        let n001 = h_v(x0, y0, z1);
        let n101 = h_v(x1, y0, z1);
        let n011 = h_v(x0, y1, z1);
        let n111 = h_v(x1, y1, z1);
        let r0 = n000 + (n100 - n000) * ux;
        let r1 = n010 + (n110 - n010) * ux;
        let r2 = n001 + (n101 - n001) * ux;
        let r3 = n011 + (n111 - n011) * ux;
        let ry0 = r0 + (r1 - r0) * uy;
        let ry1 = r2 + (r3 - r2) * uy;
        let val = ry0 + (ry1 - ry0) * uz;
        let d0 = n100 - n000;
        let d1 = n110 - n010;
        let d2 = n101 - n001;
        let d3 = n111 - n011;
        let dx0 = d0 + (d1 - d0) * uy;
        let dx1 = d2 + (d3 - d2) * uy;
        let gx = (dx0 + (dx1 - dx0) * uz) * dux;
        let gy = ((r1 - r0) * (1.0 - uz) + (r3 - r2) * uz) * duy;
        let gz = (ry1 - ry0) * duz;
        (val, gx, gy, gz)
    }
}

#[inline(always)]
fn crackle_glaze_f32(p: [f32; 3]) -> f32 {
    let u = p[0] * 4.4 + p[2] * 2.9 + fast_sin(p[1] * 3.2) * 0.25;
    let v = p[1] * 4.4 - p[2] * 2.1 + fast_cos(p[0] * 3.1) * 0.25;
    let iu = u.floor();
    let iv = v.floor();
    let fu = u - iu;
    let fv = v - iv;
    let iiu = iu as i32;
    let iiv = iv as i32;
    let mut d1 = 8.0_f32;
    let mut d2 = 8.0_f32;
    let mut cell_dist = |dx: i32, dy: i32| {
        let h = (((iiu + dx).wrapping_mul(6971)) ^ ((iiv + dy).wrapping_mul(31337))) as u32;
        let h2 = h
            .wrapping_mul(h.wrapping_mul(60493).wrapping_add(19990303))
            .wrapping_add(1376312589);
        let jx = (h2 & 255) as f32 * (1.0 / 255.0);
        let jy = ((h2 >> 8) & 255) as f32 * (1.0 / 255.0);
        let rx = (dx as f32) + 0.18 + 0.64 * jx - fu;
        let ry = (dy as f32) + 0.18 + 0.64 * jy - fv;
        let d = rx * rx + ry * ry;
        if d < d1 {
            d2 = d1;
            d1 = d;
        } else if d < d2 {
            d2 = d;
        }
    };
    for dy in -1..=1 {
        for dx in -1..=1 {
            cell_dist(dx, dy);
        }
    }
    let diff = d2 - d1;
    if diff * diff >= 0.005184 * d2 {
        return 0.0;
    }
    let sd2 = d2.sqrt();
    let sd1 = if d1 > 0.0 { d1.sqrt() } else { 0.0 };
    let edge = (sd2 - sd1).max(0.0);
    (1.0 - smoothstep_f32(0.0, 0.036, edge)).clamp(0.0, 1.0)
}

#[inline]
fn eval_material_micro_surface(
    pix: &TSplineResolvedPixel,
    v: [f32; 3],
    soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
    rp: &RenderParams,
) -> ([f32; 3], [f32; 3], f32, f32, f32) {
    let p = pix.pos;
    let mut mn = pix.normal;
    let mut malb = pix.albedo;
    let mut r_aa = pix.rough.clamp(0.025, 0.96);
    if pix.mean_curv > 1e-4 {
        r_aa = (r_aa * r_aa + (pix.mean_curv * 0.025).min(0.14)).sqrt().clamp(0.025, 0.96);
    }
    let mut mat_ao = 1.0_f32;
    let pi = (pix.patch_idx as usize).min(soa.count.saturating_sub(1));
    let mut curvature_sss = 1.0_f32;

    let macro_w = grid.patch_macro_w[pix.patch_idx as usize];
    let macro_rel = if macro_w > 0.01
        && matches!(
            pix.mat,
            TSplineMatTag::SkinSss | TSplineMatTag::PorcelainGlaze | TSplineMatTag::CeramicHull
        ) {
        hf_macro_relief_f32(p, pix.t, NEAR_CLIP) * macro_w
    } else {
        0.0
    };

    match pix.mat {
        TSplineMatTag::SkinSss => {
            curvature_sss = ((0.14 / soa.bound_r[pi].max(0.035)) + pix.mean_curv * 0.08).clamp(0.25, 1.85);
            let (pore, gx, gy, gz) = noise3_val_grad_xyz([p[0] * 48.0, p[1] * 48.0, p[2] * 48.0]);
            let g_dot_n = gx * mn[0] + gy * mn[1] + gz * mn[2];
            let g_tan = [gx - mn[0] * g_dot_n, gy - mn[1] * g_dot_n, gz - mn[2] * g_dot_n];
            mn = norm3(add3(mn, mul3(g_tan, -0.032)));
            if pix.detail_amp > 0.25 {
                let abs_x = dot3(sub3(p, soa.cp0[pi]), soa.ax_z[pi]).abs();
                let flush_mal = smoothstep_f32(0.025, 0.095, abs_x) * smoothstep_f32(0.30, 0.56, pix.u) * (1.0 - smoothstep_f32(0.56, 0.72, pix.u));
                let nose_flush = (1.0 - smoothstep_f32(0.0, 0.055, abs_x)) * smoothstep_f32(0.28, 0.50, pix.u) * (1.0 - smoothstep_f32(0.52, 0.68, pix.u));
                let brow_gold = smoothstep_f32(0.58, 0.80, pix.u);
                let jaw_cool = 1.0 - smoothstep_f32(0.14, 0.36, pix.u);
                let jaw_w = if pix.detail_freq > 10.0 { 0.10 } else { 0.26 };
                malb = mix3(malb, [malb[0] * 1.05, malb[1] * 0.99, malb[2] * 0.84], brow_gold * 0.34);
                malb = mix3(malb, [0.84, 0.45, 0.37], (flush_mal * 0.30 + nose_flush * 0.20).clamp(0.0, 0.38));
                malb = mix3(malb, [malb[0] * 0.84, malb[1] * 0.86, malb[2] * 0.90], jaw_cool * jaw_w);
                let tzone = ((1.0 - smoothstep_f32(0.0, 0.08, abs_x)) * smoothstep_f32(0.32, 0.72, pix.u)).clamp(0.0, 1.0);
                r_aa = (r_aa - tzone * 0.09 + (pore - 0.5) * 0.065 + macro_rel * 0.025).clamp(0.24, 0.54);
            } else {
                r_aa = (r_aa + (pore - 0.5) * 0.06 + macro_rel * 0.025).clamp(0.28, 0.54);
            }
            malb = mix3(malb, [malb[0] * 1.06, malb[1] * 0.88, malb[2] * 0.80], (pore - 0.42).clamp(0.0, 0.38));
            let up_sh = smoothstep_f32(-0.55, 0.25, mn[1]);
            malb = mul3(malb, 0.86 + 0.16 * up_sh);
        }
        TSplineMatTag::HairMarschner => {
            let tangent = if soa.kind[pi] == TSplinePatchKind::SweptTube {
                let d_lock = sub3(soa.cp3[pi], soa.cp0[pi]);
                if dot3(d_lock, d_lock) > 1e-5 { norm3(d_lock) } else { [0.0, 1.0, 0.0] }
            } else {
                let r_side = norm3(cross3(mn, [0.0, 1.0, 0.0]));
                let t_flow = cross3(r_side, mn);
                if dot3(t_flow, t_flow) > 1e-5 { norm3(t_flow) } else { [0.0, 0.0, 1.0] }
            };
            let fg = eval_particulate_fiber_grain(
                p, tangent, 0.88, pix.lineiness.max(0.80), rp.time, rp.ecc, rp.focus, 22.0,
            );
            mn = norm3(add3(mn, mul3(tangent, fg.radial_offset * 0.22)));
            malb = mul3(malb, 0.72 + 0.44 * fg.grain);
            mat_ao = (0.64 + 0.36 * fg.clump_ao).clamp(0.48, 1.0);
        }
        TSplineMatTag::EyeCornea | TSplineMatTag::EyeIris => {
            let eye_fwd = {
                let df = sub3(soa.cp3[pi], soa.cp0[pi]);
                if dot3(df, df) > 1e-6 { norm3(df) } else { [0.0, 0.0, 1.0] }
            };
            // Dual-Layer Snell Cornea Refraction (IOR 1.376, eta_inv = 0.7267)
            let inv_ior = 0.7267_f32;
            let cos_i = dot3(mn, v).clamp(0.0, 1.0);
            let k_snell = (1.0 - inv_ior * inv_ior * (1.0 - cos_i * cos_i)).max(0.0);
            let v_refr = norm3(add3(mul3(v, inv_ior), mul3(mn, k_snell.sqrt() - inv_ior * cos_i)));
            let mn_iris = norm3(mix3(mn, add3(mn, mul3(sub3(eye_fwd, v_refr), 0.24)), 0.65));
            let gaze = dot3(mn_iris, eye_fwd).clamp(-1.0, 1.0);
            let iris_th = fast_atan2(mn_iris[1], mn_iris[0]);
            let fiber_rad = 0.5 + 0.5 * fast_cos(iris_th * 22.0 + noise3([p[0] * 180.0, p[1] * 180.0, p[2] * 180.0]) * 3.0);
            let radial = noise3([p[0] * 150.0, p[1] * 150.0, p[2] * 150.0]);
            let cb = soa.color_b[pi];
            if gaze > 0.935 {
                malb = [0.008, 0.009, 0.012];
            } else if gaze > 0.818 {
                let limbal = smoothstep_f32(0.818, 0.876, gaze);
                let collarette = smoothstep_f32(0.902, 0.934, gaze);
                let warm_eye = cb[0] > cb[2];
                let i_lo = if warm_eye { mul3(cb, 0.44) } else { [0.068, 0.142, 0.195] };
                let i_hi = if warm_eye { mul3(cb, 1.15) } else { [0.19, 0.36, 0.39] };
                let ring_tint = if warm_eye { [0.64, 0.46, 0.20] } else { [0.45, 0.34, 0.15] };
                let iris_base = mix3(i_lo, i_hi, radial * 0.55 + fiber_rad * 0.45);
                let iris_ring = mix3(iris_base, ring_tint, collarette * 0.58);
                let scatter = smoothstep_f32(-0.6, 0.5, -mn_iris[1]) * 0.30;
                malb = mix3([0.018, 0.026, 0.036], mul3(iris_ring, 1.0 + scatter), limbal);
            } else {
                let edge_ao = smoothstep_f32(0.24, 0.82, gaze);
                let meniscus = smoothstep_f32(-0.55, -0.18, mn[1]) * (1.0 - smoothstep_f32(-0.18, 0.12, mn[1])) * (1.0 - cos_i);
                malb = mix3([0.54, 0.46, 0.44], [0.79, 0.77, 0.75], edge_ao);
                malb = add3(malb, mul3([0.28, 0.30, 0.34], meniscus));
            }
            let lid_sh = smoothstep_f32(0.64, -0.18, mn[1]);
            mat_ao = (0.28 + 0.72 * lid_sh).clamp(0.28, 1.0);
            r_aa = 0.020;
        }
        TSplineMatTag::WoodBark => {
            if pix.detail_freq < 6.0 {
                let warp = fbm2(p[0] * 1.4, p[2] * 1.4) * 1.8;
                let ring = 0.5 + 0.5 * fast_sin((p[0] * 3.8 + p[2] * 1.9 + warp) * PI);
                let fine_f = noise3([p[0] * 16.0, p[1] * 4.0, p[2] * 5.0]);
                let wood = mix3(mul3(malb, 0.62), mul3(malb, 1.24), ring * 0.70 + fine_f * 0.30);
                let plank_x = (p[0] * 1.45).fract().abs();
                let seam = smoothstep_f32(0.0, 0.018, plank_x.min(1.0 - plank_x));
                malb = mul3(wood, 0.72 + 0.28 * seam);
                mat_ao = 0.84 + 0.16 * seam;
                r_aa = (r_aa + (1.0 - ring) * 0.06).clamp(0.14, 0.42);
            } else {
                let n1 = noise3([pix.v * 9.5 + fast_sin(p[1] * 3.2) * 0.48, p[1] * pix.detail_freq * 0.26, p[0] * 2.4]);
                let n2 = noise3([pix.v * 20.0, p[1] * pix.detail_freq * 0.62, p[2] * 2.4]);
                let deep = smoothstep_f32(0.18, 0.82, n1 * 0.64 + n2 * 0.36);
                let ring = norm3(cross3([0.0, 1.0, 0.0], mn));
                mn = norm3(add3(mn, mul3(ring, (deep - 0.5) * pix.detail_amp.max(0.48))));
                let moss_top = smoothstep_f32(0.36, 0.84, mn[1]) * smoothstep_f32(0.46, 0.84, n2);
                let bark_c = mix3(mul3(malb, 0.38), mul3(malb, 1.26), deep);
                malb = mix3(bark_c, [0.16, 0.34, 0.10], moss_top * 0.42);
                mat_ao = 0.46 + 0.54 * deep;
            }
        }
        TSplineMatTag::BambooStalk => {
            let node_p = ((p[1] * 1.72).fract() - 0.5).abs();
            let node_ring = 1.0 - smoothstep_f32(0.018, 0.065, node_p);
            let fib = 0.5 + 0.5 * fast_sin(pix.v * 26.0 + noise3([p[0] * 12.0, p[1] * 2.0, p[2] * 12.0]) * 2.5);
            malb = mix3(malb, mul3(malb, 1.18), fib * 0.25);
            malb = mix3(malb, [0.42, 0.48, 0.22], node_ring * 0.72);
            mat_ao = 1.0 - node_ring * 0.28;
            r_aa = (r_aa - node_ring * 0.08).clamp(0.18, 0.44);
        }
        TSplineMatTag::FoliageSss => {
            if pix.detail_freq > 12.0 {
                let lf_n = pix.v.clamp(0.0, 1.0);
                let micro = pix.u.clamp(0.0, 1.0);
                let nx_j = (lf_n - 0.5) * fast_sin(p[0] * 11.0);
                let nz_j = (micro - 0.5) * fast_cos(p[2] * 11.0);
                mn = norm3(add3(mn, [nx_j * 0.65, (lf_n - 0.5) * 0.36, nz_j * 0.65]));
                let dapple = (((lf_n - 0.35) * 1.45).clamp(0.0, 1.0) * 0.55 + micro * 0.45).clamp(0.0, 1.0);
                malb = mix3(mul3(malb, 0.48), [malb[0] * 1.36, malb[1] * 1.28, malb[2] * 0.84], dapple);
                mat_ao = (0.36 + 0.64 * dapple).clamp(0.32, 1.0);
                r_aa = 0.50;
            } else {
                let midrib = (1.0 - smoothstep_f32(0.0, 0.08, (pix.u - 0.5).abs())).max(0.0);
                let vein = 0.5 + 0.5 * fast_sin((pix.v * 14.0 - (pix.u - 0.5).abs() * 10.0) * PI);
                malb = mix3(malb, mul3(malb, 1.28), (midrib * 0.68 + vein * 0.26).clamp(0.0, 0.86));
                r_aa = (r_aa - vein * 0.06).clamp(0.22, 0.62);
            }
        }
        TSplineMatTag::PorcelainGlaze | TSplineMatTag::CeramicHull => {
            let cr = crackle_glaze_f32(p);
            let depth_glaze = smoothstep_f32(0.18, 0.92, mn[1].abs());
            let rim_warm = (1.0 - dot3(mn, v).clamp(0.0, 1.0)).powi(3);
            malb = mix3(malb, [malb[0] * 0.84, malb[1] * 0.97, malb[2] * 0.94], depth_glaze * 0.26);
            malb = mix3(malb, mul3(malb, 0.80), cr * 0.32);
            malb = mix3(malb, [malb[0] * 1.12, malb[1] * 1.08, malb[2] * 0.92], rim_warm * 0.14);
            malb = mul3(malb, 1.0 + macro_rel * 0.04);
            mat_ao = 1.0 - cr * 0.08;
        }
        TSplineMatTag::TunicFabric => {
            let up_t = if mn[1].abs() > 0.90 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let weave_t = norm3(cross3(mn, up_t));
            let fg = eval_particulate_fiber_grain(
                p, weave_t, 0.72, pix.lineiness.max(0.58), 0.0, rp.ecc, rp.focus, 26.0,
            );
            mn = norm3(add3(mn, mul3(weave_t, fg.radial_offset * 0.06)));
            malb = mul3(malb, 0.86 + 0.24 * fg.grain);
            let mut pleat_ao = 1.0_f32;
            if pix.detail_amp > 0.05 && soa.kind[pi] == TSplinePatchKind::RevolutionLathe {
                let tw = soa.cp3[pi][2];
                let fade = smoothstep_f32(0.04, 0.26, pix.u);
                let raw = 0.52 * fast_cos(5.0 * pix.v + tw * pix.u)
                    + 0.30 * fast_cos(9.0 * pix.v + 1.30 * tw * pix.u + 0.90)
                    + 0.18 * fast_cos(13.0 * pix.v - 0.55 * tw * pix.u + 2.05);
                let fold_t = smoothstep_f32(-0.78, 0.72, raw);
                pleat_ao = 1.0 - fade * (1.0 - fold_t) * 0.52;
                malb = mix3(mul3(malb, 0.58), mul3(malb, 1.12), fade * fold_t + (1.0 - fade));
            }
            let om_f = (1.0 - dot3(mn, v).clamp(0.0, 1.0)).powi(3);
            if pix.clearcoat > 0.15 {
                malb = mix3(malb, mul3(malb, 1.28), om_f * 0.35);
            } else {
                // Velvet/silk Charlie sheen tinted by fabric albedo (deep valleys, luminous fold crests)
                let sheen_tint = [malb[0] * 1.34 + 0.06, malb[1] * 1.22 + 0.03, malb[2] * 1.20 + 0.03];
                malb = mix3(malb, sheen_tint, om_f * 0.46);
            }
            mat_ao = (0.82 + 0.18 * fg.clump_ao) * pleat_ao;
        }
        TSplineMatTag::Lips => {
            curvature_sss = (0.14 / soa.bound_r[pi].max(0.035)).clamp(0.85, 1.85);
            let lip_n = noise3([p[0] * 90.0, p[1] * 90.0, p[2] * 90.0]);
            let crease = 0.5 + 0.5 * fast_cos(p[0] * 140.0 + lip_n * 2.0);
            mn = norm3(add3(mn, [0.0, (crease - 0.5) * 0.05, 0.0]));
            let corner_d = (pix.u - 0.5).abs() * 2.0;
            malb = mul3(malb, 0.90 + 0.16 * lip_n - 0.10 * corner_d * corner_d);
            mat_ao = (0.94 - 0.18 * corner_d * corner_d).clamp(0.72, 1.0);
            r_aa = r_aa.clamp(0.18, 0.34);
        }
        TSplineMatTag::MarblePlinth => {
            let v_marb = fbm2(p[0] * 1.8 + fbm2(p[2] * 2.2, p[1] * 1.4) * 1.6, p[1] * 1.2);
            let vein = (1.0 - (v_marb - 0.52).abs() * 12.0).clamp(0.0, 1.0);
            malb = mix3(malb, [0.58, 0.55, 0.52], vein * 0.35);
        }
        TSplineMatTag::MossStone => {
            let gr = noise3([p[0] * 7.5, p[1] * 7.5, p[2] * 7.5]);
            let cr = noise3([p[0] * 18.0, p[1] * 18.0, p[2] * 18.0]);
            let moss = smoothstep_f32(0.18, 0.80, mn[1]) * smoothstep_f32(0.30, 0.72, gr);
            let stone_tone = mix3(mul3(malb, 0.74), mul3(malb, 1.18), gr * 0.65 + cr * 0.35);
            malb = mix3(stone_tone, [0.15, 0.34, 0.09], moss * 0.72);
            mat_ao = 0.68 + 0.32 * (gr * 0.6 + cr * 0.4);
        }
        TSplineMatTag::TerraceStone | TSplineMatTag::SandstoneArch => {
            let gr = noise3([p[0] * 7.5, p[1] * 7.5, p[2] * 7.5]);
            malb = mix3(mul3(malb, 0.90), mul3(malb, 1.08), gr);
            mat_ao = 0.86 + 0.14 * gr;
        }
        TSplineMatTag::TeaLiquid | TSplineMatTag::CanopyGlass => {
            // Beer-Lambert depth absorption + dual-frequency animated caustic shimmer
            let c_cup = soa.cp0[pi];
            let rad_c = (p[0] - c_cup[0]).hypot(p[2] - c_cup[2]);
            let rip = 0.5 + 0.5 * fast_sin(rad_c * 34.0 - rp.time * 2.8);
            let depth = ((1.0 - rad_c.min(0.6) / 0.6).clamp(0.05, 1.0)) * (0.6 + 0.4 * (1.0 - dot3(mn, v).abs()));
            let c_wave = (0.5 + 0.5 * fast_sin(p[0] * 26.0 + rp.time * 1.9) * fast_cos(p[2] * 28.0 - rp.time * 1.4)).powi(4);
            let sun_hit = dot3(mn, rp.sun_dir).clamp(0.15, 1.0);
            if pix.mat == TSplineMatTag::TeaLiquid {
                let beer = [
                    fast_exp_neg(depth * 0.85),
                    fast_exp_neg(depth * 2.2),
                    fast_exp_neg(depth * 4.6),
                ];
                let absorbed = [malb[0] * beer[0] + 0.12 * (1.0 - beer[0]), malb[1] * beer[1] + 0.04 * (1.0 - beer[1]), malb[2] * beer[2]];
                malb = add3(absorbed, mul3([0.38, 0.24, 0.08], c_wave * sun_hit));
                mn = norm3([mn[0] + (p[0] - c_cup[0]) * 0.04 * rip, mn[1], mn[2] + (p[2] - c_cup[2]) * 0.04 * rip]);
                mat_ao = 0.76 + 0.24 * (1.0 - depth * 0.6);
            } else {
                let prism = [
                    fast_exp_neg(depth * 1.6),
                    fast_exp_neg(depth * 0.85),
                    fast_exp_neg(depth * 0.55),
                ];
                let glass_t = [malb[0] * prism[0], malb[1] * prism[1], malb[2] * prism[2]];
                malb = add3(glass_t, mul3([0.18, 0.28, 0.36], c_wave * sun_hit));
                mat_ao = 0.86 + 0.14 * (1.0 - depth * 0.4);
            }
        }
        _ => {}
    }

    (mn, malb, r_aa, mat_ao, curvature_sss)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_analytic_mist_shaft_vis_avx2(
    eye: [f32; 3],
    rd: [f32; 3],
    sun_dir: [f32; 3],
    max_d: f32,
    sh_cx: &[f32],
    sh_cy: &[f32],
    sh_cz: &[f32],
    sh_rocc: &[f32],
    sc_n: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let rd_s = dot3(rd, sun_dir);
    let rdx_p = rd[0] - sun_dir[0] * rd_s;
    let rdy_p = rd[1] - sun_dir[1] * rd_s;
    let rdz_p = rd[2] - sun_dir[2] * rd_s;
    let a = rdx_p * rdx_p + rdy_p * rdy_p + rdz_p * rdz_p;
    if a < 1e-6 {
        let mut lit = 1.0_f32;
        for ci in 0..sc_n {
            let ex = eye[0] - sh_cx[ci];
            let ey = eye[1] - sh_cy[ci];
            let ez = eye[2] - sh_cz[ci];
            let es = ex * sun_dir[0] + ey * sun_dir[1] + ez * sun_dir[2];
            if -es > 0.05 {
                let px = ex - sun_dir[0] * es;
                let py = ey - sun_dir[1] * es;
                let pz = ez - sun_dir[2] * es;
                let r_eff = sh_rocc[ci] * 0.72;
                if px * px + py * py + pz * pz < r_eff * r_eff {
                    lit = 0.15;
                    break;
                }
            }
        }
        return lit;
    }
    let inv_a = 1.0 / a;
    let v_eyex = _mm256_set1_ps(eye[0]);
    let v_eyey = _mm256_set1_ps(eye[1]);
    let v_eyez = _mm256_set1_ps(eye[2]);
    let v_sx = _mm256_set1_ps(sun_dir[0]);
    let v_sy = _mm256_set1_ps(sun_dir[1]);
    let v_sz = _mm256_set1_ps(sun_dir[2]);
    let v_rdx = _mm256_set1_ps(rdx_p);
    let v_rdy = _mm256_set1_ps(rdy_p);
    let v_rdz = _mm256_set1_ps(rdz_p);
    let v_inva = _mm256_set1_ps(inv_a);
    let v_rscale = _mm256_set1_ps(0.72);
    let v_zero = _mm256_setzero_ps();
    let v_maxd = _mm256_set1_ps(max_d);
    let v_rds = _mm256_set1_ps(rd_s);
    let v_eps = _mm256_set1_ps(0.05);
    let v_occ = _mm256_setzero_ps();
    let mut occ_v = v_occ;
    let mut ci = 0usize;
    while ci + 8 <= sc_n {
        let cx = _mm256_loadu_ps(sh_cx.as_ptr().add(ci));
        let cy = _mm256_loadu_ps(sh_cy.as_ptr().add(ci));
        let cz = _mm256_loadu_ps(sh_cz.as_ptr().add(ci));
        let ro = _mm256_mul_ps(_mm256_loadu_ps(sh_rocc.as_ptr().add(ci)), v_rscale);
        let ex = _mm256_sub_ps(v_eyex, cx);
        let ey = _mm256_sub_ps(v_eyey, cy);
        let ez = _mm256_sub_ps(v_eyez, cz);
        let es = _mm256_fmadd_ps(ez, v_sz, _mm256_fmadd_ps(ey, v_sy, _mm256_mul_ps(ex, v_sx)));
        let ux = _mm256_fnmadd_ps(v_sx, es, ex);
        let uy = _mm256_fnmadd_ps(v_sy, es, ey);
        let uz = _mm256_fnmadd_ps(v_sz, es, ez);
        let b = _mm256_fmadd_ps(uz, v_rdz, _mm256_fmadd_ps(uy, v_rdy, _mm256_mul_ps(ux, v_rdx)));
        let u2 = _mm256_fmadd_ps(uz, uz, _mm256_fmadd_ps(uy, uy, _mm256_mul_ps(ux, ux)));
        let c = _mm256_fnmadd_ps(ro, ro, u2);
        let disc = _mm256_fnmadd_ps(_mm256_set1_ps(a), c, _mm256_mul_ps(b, b));
        let pos_mask = _mm256_cmp_ps::<_CMP_GT_OQ>(disc, v_zero);
        let sq = _mm256_sqrt_ps(_mm256_max_ps(disc, v_zero));
        let mut t0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_sub_ps(v_zero, b), sq), v_inva);
        let mut t1 = _mm256_mul_ps(_mm256_sub_ps(sq, b), v_inva);
        t0 = _mm256_max_ps(t0, v_zero);
        t1 = _mm256_min_ps(t1, v_maxd);
        // Sun-side constraint: -es - t * rd_s > 0.05
        let num = _mm256_sub_ps(_mm256_sub_ps(v_zero, es), v_eps);
        let mut hi = t1;
        let mut lo = t0;
        let gt_rds = _mm256_cmp_ps::<_CMP_GT_OQ>(v_rds, _mm256_set1_ps(1e-5));
        let lt_rds = _mm256_cmp_ps::<_CMP_LT_OQ>(v_rds, _mm256_set1_ps(-1e-5));
        let inv_rds = _mm256_div_ps(_mm256_set1_ps(1.0), v_rds);
        let t_lim = _mm256_mul_ps(num, inv_rds);
        hi = _mm256_blendv_ps(hi, _mm256_min_ps(hi, t_lim), gt_rds);
        lo = _mm256_blendv_ps(lo, _mm256_max_ps(lo, t_lim), lt_rds);
        let flat_ok = _mm256_cmp_ps::<_CMP_GT_OQ>(num, v_zero);
        let flat_mask = _mm256_or_ps(gt_rds, lt_rds);
        let ok = _mm256_and_ps(pos_mask, _mm256_or_ps(flat_mask, flat_ok));
        let len = _mm256_max_ps(_mm256_sub_ps(hi, lo), v_zero);
        occ_v = _mm256_add_ps(occ_v, _mm256_and_ps(len, ok));
        ci += 8;
    }
    let mut lanes = [0.0_f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), occ_v);
    let mut occ_total = lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
    while ci < sc_n {
        let ex = eye[0] - sh_cx[ci];
        let ey = eye[1] - sh_cy[ci];
        let ez = eye[2] - sh_cz[ci];
        let es = ex * sun_dir[0] + ey * sun_dir[1] + ez * sun_dir[2];
        let ux = ex - sun_dir[0] * es;
        let uy = ey - sun_dir[1] * es;
        let uz = ez - sun_dir[2] * es;
        let b = ux * rdx_p + uy * rdy_p + uz * rdz_p;
        let r_eff = sh_rocc[ci] * 0.72;
        let c = ux * ux + uy * uy + uz * uz - r_eff * r_eff;
        let disc = b * b - a * c;
        if disc > 0.0 {
            let sq = disc.sqrt();
            let mut lo = ((-b - sq) * inv_a).max(0.0);
            let mut hi = ((-b + sq) * inv_a).min(max_d);
            let num = -es - 0.05;
            if rd_s > 1e-5 {
                hi = hi.min(num / rd_s);
            } else if rd_s < -1e-5 {
                lo = lo.max(num / rd_s);
            } else if num <= 0.0 {
                hi = lo;
            }
            if hi > lo {
                occ_total += hi - lo;
            }
        }
        ci += 1;
    }
    1.0 - (occ_total / max_d).clamp(0.0, 1.0) * 0.85
}

#[inline]
fn eval_analytic_mist_shaft_vis(
    eye: [f32; 3],
    rd: [f32; 3],
    sun_dir: [f32; 3],
    max_d: f32,
    grid: &TSplineTileGrid,
    sc_n: usize,
) -> f32 {
    if sc_n == 0 {
        return 1.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if sc_n >= 8 && crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA and `sc_n <= sh_*.len()`.
            return unsafe {
                eval_analytic_mist_shaft_vis_avx2(
                    eye, rd, sun_dir, max_d,
                    &grid.sh_cx, &grid.sh_cy, &grid.sh_cz, &grid.sh_rocc, sc_n,
                )
            };
        }
    }
    let rd_s = dot3(rd, sun_dir);
    let rdx_p = rd[0] - sun_dir[0] * rd_s;
    let rdy_p = rd[1] - sun_dir[1] * rd_s;
    let rdz_p = rd[2] - sun_dir[2] * rd_s;
    let a = rdx_p * rdx_p + rdy_p * rdy_p + rdz_p * rdz_p;
    if a < 1e-6 {
        for ci in 0..sc_n {
            let ex = eye[0] - grid.sh_cx[ci];
            let ey = eye[1] - grid.sh_cy[ci];
            let ez = eye[2] - grid.sh_cz[ci];
            let es = ex * sun_dir[0] + ey * sun_dir[1] + ez * sun_dir[2];
            if -es > 0.05 {
                let ux = ex - sun_dir[0] * es;
                let uy = ey - sun_dir[1] * es;
                let uz = ez - sun_dir[2] * es;
                let r_eff = grid.sh_rocc[ci] * 0.72;
                if ux * ux + uy * uy + uz * uz < r_eff * r_eff {
                    return 0.15;
                }
            }
        }
        return 1.0;
    }
    let inv_a = 1.0 / a;
    let mut occ_total = 0.0_f32;
    for ci in 0..sc_n {
        let ex = eye[0] - grid.sh_cx[ci];
        let ey = eye[1] - grid.sh_cy[ci];
        let ez = eye[2] - grid.sh_cz[ci];
        let es = ex * sun_dir[0] + ey * sun_dir[1] + ez * sun_dir[2];
        let ux = ex - sun_dir[0] * es;
        let uy = ey - sun_dir[1] * es;
        let uz = ez - sun_dir[2] * es;
        let b = ux * rdx_p + uy * rdy_p + uz * rdz_p;
        let r_eff = grid.sh_rocc[ci] * 0.72;
        let c = ux * ux + uy * uy + uz * uz - r_eff * r_eff;
        let disc = b * b - a * c;
        if disc > 0.0 {
            let sq = disc.sqrt();
            let mut lo = ((-b - sq) * inv_a).max(0.0);
            let mut hi = ((-b + sq) * inv_a).min(max_d);
            let num = -es - 0.05;
            if rd_s > 1e-5 {
                hi = hi.min(num / rd_s);
            } else if rd_s < -1e-5 {
                lo = lo.max(num / rd_s);
            } else if num <= 0.0 {
                hi = lo;
            }
            if hi > lo {
                occ_total += hi - lo;
            }
        }
    }
    1.0 - (occ_total / max_d).clamp(0.0, 1.0) * 0.85
}

/// Full Hyper-Focal Lighting evaluator for Analytic T-Spline Pixels.
/// Combines GGX + Kulla-Conty + Clearcoat + Marschner Hair/Fur (35.15x LUT) +
/// Confocal Dual-Pole Caustics + `S^3` Hopf Iridescence + Week-2 4D Zonal Bounce GI +
/// Curvature-Driven Pre-Integrated Skin SSS + Dual-Layer Eye Refraction + Mie Mist.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn shade_tspline_hyperfocal(
    pix: &TSplineResolvedPixel,
    rd: [f32; 3],
    cam: &CameraFrame,
    soa: &HfTSplineSoA,
    grid: &TSplineTileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
) -> [f32; 4] {
    let p = pix.pos;
    let v = mul3(rd, -1.0);
    let (mn, malb, r_aa, mat_ao, curvature_sss) = eval_material_micro_surface(pix, v, soa, grid, rp);
    let mmetal = pix.metal.clamp(0.0, 1.0);
    let clearcoat = pix.clearcoat.clamp(0.0, 1.0);

    if pix.emissive > 0.05 {
        let glow = mul3(malb, 1.0 + pix.emissive * 2.2);
        return [glow[0], glow[1], glow[2], 0.0];
    }

    let max_sh_casters = if pix.mat == TSplineMatTag::FoliageSss && pix.detail_freq > 12.0 {
        8
    } else if rp.showcase_env != 0 {
        16
    } else {
        MAX_SHADOW_CASTERS
    };
    let (sh, raw_ao, bounce_rgb) = eval_tspline_shadow_ao_bounce(
        p, mn, rp.sun_dir, pix.patch_idx, pix.blend_group, grid, max_sh_casters,
    );
    let joint_ao = if pix.did_hf_z_blend { 0.90 } else { 1.0 };
    let ao = (raw_ao * mat_ao * joint_ao).clamp(0.20, 1.0);
    let foc = rp.focus.abs().max(0.20);
    let need_hopf = clearcoat > 0.30
        || matches!(
            pix.mat,
            TSplineMatTag::PorcelainGlaze
                | TSplineMatTag::BlossomPetal
                | TSplineMatTag::CanopyGlass
                | TSplineMatTag::CeramicHull
                | TSplineMatTag::TeaLiquid
        );
    let hf4 = eval_hf_4d_glome_lighting_fast_f32(p, mn, v, rp.sun_dir, rp.kart_pos, rp.ecc, foc, need_hopf);
    let ndl_raw = dot3(mn, rp.sun_dir);
    let ndl = ndl_raw.max(0.0);
    let ndv_raw = dot3(mn, v);
    let ndv = ndv_raw.max(0.001);
    let inv_pi = INV_PI;
    let f0 = mix3([0.04, 0.04, 0.04], malb, mmetal);

    // 1-3. Direct-sun GGX + Kulla-Conty + Clearcoat + Eye Catchlight + Marschner Hair Sheen
    // Guarded on `ndl > 0.0` (exact bit-for-bit identity since direct `col` multiplies by `ndl`).
    let mut col = if ndl > 0.0 {
        let skip_ggx = pix.mat == TSplineMatTag::FoliageSss && clearcoat <= 0.02 && mmetal <= 0.01;
        let (h_vec, ndh, om5, fres, mut spec) = if skip_ggx {
            ([0.0_f32; 3], 0.0_f32, 0.0_f32, [0.04_f32; 3], [0.0_f32; 3])
        } else {
            let h_vec = norm3(add3(v, rp.sun_dir));
            let ndh = dot3(mn, h_vec).max(0.0);
            let vdh = dot3(v, h_vec).clamp(0.0, 1.0);
            let om_v = 1.0 - ndv;
            let a = (r_aa * r_aa + om_v * om_v * om_v * om_v * 0.018).clamp(0.000625, 0.9216);
            let r_spec_aa = a.sqrt();
            let a2 = a * a;
            let den = (ndh * ndh) * (a2 - 1.0) + 1.0;
            let d_ggx = a2 * inv_pi / (den * den).max(1e-12);
            let om = 1.0 - vdh;
            let om5 = om * om * om * om * om;
            let fres = [f0[0] + (1.0 - f0[0]) * om5, f0[1] + (1.0 - f0[1]) * om5, f0[2] + (1.0 - f0[2]) * om5];
            let k_g = (r_spec_aa + 1.0) * (r_spec_aa + 1.0) * 0.125;
            let vis = 0.25 / ((ndv * (1.0 - k_g) + k_g) * (ndl * (1.0 - k_g) + k_g)).max(2.5e-4);
            let ggx_term = d_ggx * vis;
            let kulla = [1.0 + f0[0] * r_spec_aa * 0.45, 1.0 + f0[1] * r_spec_aa * 0.45, 1.0 + f0[2] * r_spec_aa * 0.45];
            let spec = [
                (fres[0] * ggx_term * kulla[0]).min(4.2),
                (fres[1] * ggx_term * kulla[1]).min(4.2),
                (fres[2] * ggx_term * kulla[2]).min(4.2),
            ];
            (h_vec, ndh, om5, fres, spec)
        };

        // 2. Porcelain/Eye/Lacquer Fresnel Clearcoat
        if clearcoat > 0.02 {
            const CC_A2: f32 = 0.040 * 0.040 * 0.040 * 0.040;
            let cc_den = (ndh * ndh) * (CC_A2 - 1.0) + 1.0;
            let cc_d = CC_A2 * inv_pi / (cc_den * cc_den).max(1e-12);
            let cc_val = (cc_d * (0.04 + 0.96 * om5) * 0.30 * clearcoat).min(3.8);
            spec[0] += cc_val;
            spec[1] += cc_val;
            spec[2] += cc_val;
        }
        if matches!(pix.mat, TSplineMatTag::EyeCornea | TSplineMatTag::EyeIris) {
            let sec_dir = norm3([-rp.sun_dir[0] * 0.70, 0.42, rp.sun_dir[2] * 0.80]);
            let h_sec = norm3(add3(v, sec_dir));
            let catch_s = dot3(mn, h_sec).max(0.0).powi(64) * 0.42;
            spec[0] += catch_s;
            spec[1] += catch_s * 0.98;
            spec[2] += catch_s * 0.94;
        }

        // 3. Anisotropic Marschner Hair/Fur/Silk Sheen
        if pix.lineiness > 0.15 || pix.mat == TSplineMatTag::HairMarschner {
            let fiber_preset = hf_fiber_preset_by_lineiness(pix.lineiness.max(0.82));
            let pidx = (pix.patch_idx as usize).min(soa.count.saturating_sub(1));
            let lock_dir = if soa.kind[pidx] == TSplinePatchKind::SweptTube {
                sub3(soa.cp3[pidx], soa.cp0[pidx])
            } else {
                [0.0, 1.0, 0.0]
            };
            let t_proj = sub3(lock_dir, mul3(mn, dot3(lock_dir, mn)));
            let hair_t = if dot3(t_proj, t_proj) > 1e-4 {
                norm3(t_proj)
            } else {
                let up_h = if mn[1].abs() > 0.92 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                norm3(cross3(mn, up_h))
            };
            let (r_spec, trt_sheen) = hf_hair_marschner_lobe(dot3(hair_t, h_vec), ndv, fiber_preset.ecc.min(2.25), fiber_preset.focus);
            let lin_w = pix.lineiness.max(0.85);
            spec[0] += r_spec * 0.08 * lin_w + malb[0] * trt_sheen * 0.24 * lin_w;
            spec[1] += r_spec * 0.07 * lin_w + malb[1] * trt_sheen * 0.18 * lin_w;
            spec[2] += r_spec * 0.05 * lin_w + malb[2] * trt_sheen * 0.12 * lin_w;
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

    // 4. Hyper-Focal asinh IBL + 4D Zonal-Harmonic Bounce GI + 4D Geodesic Wrap
    let h_warp = (0.5 + 0.5 * hf_asinh_fast_f32(mn[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
    let sky_gain = grid.sky_scatter_lut[((mn[1].clamp(0.0, 1.0)) * 15.0) as usize];
    let gnd_col = mix3([0.14, 0.11, 0.08], mul3(rp.water_shallow, 0.26), 0.45);
    let sky_amb = mul3(mix3(rp.sky_horizon, rp.sky_zenith, (h_warp * 0.82).clamp(0.0, 1.0)), sky_gain);
    let amb = mul3(mix3(gnd_col, sky_amb, smoothstep_f32(-0.18, 0.85, h_warp)), 0.50);
    let m_diff = 1.0 - mmetal;
    let bounce_irr = eval_4d_zonal_bounce_irradiance(mn, bounce_rgb, hf4.conjugate_caustic, sh, ao, grid, rp);
    let bounce4 = mix3(gnd_col, rp.sun_glow_col, 0.35);
    let g4_w = hf4.geodesic_wrap * 0.10 * m_diff * ao;
    let m_bounce = 1.0 - mmetal * 0.85;
    col[0] += (malb[0] * amb[0] * m_diff * ao) + malb[0] * (bounce4[0] * g4_w + bounce_irr[0] * m_bounce);
    col[1] += (malb[1] * amb[1] * m_diff * ao) + malb[1] * (bounce4[1] * g4_w + bounce_irr[1] * m_bounce);
    col[2] += (malb[2] * amb[2] * m_diff * ao) + malb[2] * (bounce4[2] * g4_w + bounce_irr[2] * m_bounce);

    // 5. Env Fresnel + Wet/Glaze Clearcoat Fresnel + S^3 Hopf Iridescent & Confocal Caustic Sheen
    let env_gloss = ((1.0 - r_aa) * (1.0 - r_aa) + clearcoat * 0.58).clamp(0.0, 1.35);
    let om_v = (1.0 - ndv).clamp(0.0, 1.0);
    let f_env = if env_gloss > 0.05 || need_hopf {
        let asinh_foc = if rp.focus.abs() >= 0.20 {
            1.0 / rp.inv_asinh_focus.max(1e-5)
        } else {
            hf_asinh_fast_f32(foc)
        };
        let wet_fres = hf_wet_asphalt_fresnel_fast(ndv, 1.0 - r_aa, rp.ecc, asinh_foc);
        (om_v * om_v * om_v * om_v * 0.72 + wet_fres * 0.52).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if env_gloss > 0.05 {
        let refl_dir = sub3(mul3(mn, 2.0 * ndv_raw), v);
        let env_refl = if refl_dir[1] < 0.0 && rp.showcase_env != 0 {
            let gnd_refl = match rp.showcase_env {
                1 => [0.20, 0.18, 0.16],
                2 => [0.11, 0.16, 0.08],
                5 => [0.10, 0.18, 0.09],
                _ => [0.11, 0.068, 0.036],
            };
            mix3(rp.sky_horizon, gnd_refl, smoothstep_f32(0.0, -0.35, refl_dir[1]))
        } else {
            let r_w = (0.5 + 0.5 * hf_asinh_fast_f32(refl_dir[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
            let mut sky_r = mix3(rp.sky_horizon, rp.sky_zenith, r_w);
            if rp.showcase_env == 3 && pix.mat == TSplineMatTag::PorcelainGlaze {
                let sb = dot3(refl_dir, PORCELAIN_SOFTBOX_DIR).max(0.0);
                sky_r = add3(mul3(sky_r, 0.55), mul3([1.35, 1.30, 1.22], sb.powi(10)));
            }
            sky_r
        };
        let hair_damp = if pix.mat == TSplineMatTag::HairMarschner { 0.14 } else { 1.0 };
        let cc_boost = 1.0 + clearcoat * 0.65;
        let om_v2 = om_v * om_v;
        let om_v5 = om_v2 * om_v2 * om_v;
        let f_env_r = f0[0] + ((1.0 - r_aa).max(f0[0]) - f0[0]) * om_v5;
        let f_env_g = f0[1] + ((1.0 - r_aa).max(f0[1]) - f0[1]) * om_v5;
        let f_env_b = f0[2] + ((1.0 - r_aa).max(f0[2]) - f0[2]) * om_v5;
        let ibl_spec_col = mix3(env_refl, amb, r_aa * r_aa);
        col[0] += f_env_r * ibl_spec_col[0] * cc_boost * hair_damp * ao;
        col[1] += f_env_g * ibl_spec_col[1] * cc_boost * hair_damp * ao;
        col[2] += f_env_b * ibl_spec_col[2] * cc_boost * hair_damp * ao;
    }
    if need_hopf {
        let w_h = f_env * 0.12 * (0.4 + 0.6 * clearcoat);
        col[0] += hf4.hopf_tint[0] * w_h;
        col[1] += hf4.hopf_tint[1] * w_h;
        col[2] += hf4.hopf_tint[2] * w_h;
    }

    // 6. Curvature-Driven Pre-Integrated Skin / Foliage / Petal / Porcelain SSS + Silk Caustic
    if pix.sss > 0.01 {
        let wrap = ((ndl_raw + 0.48) / 1.48).max(0.0);
        let back_dot = dot3(v, mul3(add3(rp.sun_dir, mul3(mn, 0.35)), -1.0)).max(0.0);
        let back = back_dot * back_dot * back_dot;
        let term_band = fast_exp_neg(((ndl_raw - 0.12) * (2.6 / (0.65 + 0.35 * curvature_sss))).powi(2));
        let s_str = pix.sss * (wrap * 0.24 + back * 0.54 + term_band * 0.16 * curvature_sss + hf4.conjugate_caustic * 0.18) * (0.45 + 0.55 * ao);
        let (sr, sg, sb) = match pix.mat {
            TSplineMatTag::FoliageSss => (0.95, 1.24, 0.48),
            TSplineMatTag::SkinSss | TSplineMatTag::Lips => (1.42, 0.68, 0.44),
            TSplineMatTag::BlossomPetal => (1.22, 0.96, 1.06),
            _ => (1.0, 1.0, 1.0),
        };
        col[0] += malb[0] * rp.sun_col[0] * s_str * sr;
        col[1] += malb[1] * rp.sun_col[1] * s_str * sg;
        col[2] += malb[2] * rp.sun_col[2] * s_str * sb;
        if matches!(pix.mat, TSplineMatTag::SkinSss | TSplineMatTag::Lips) {
            let term_k = 13.0 / (0.65 + 0.45 * curvature_sss);
            let term_d = ndl_raw - 0.05;
            let t_gauss = fast_exp_neg(term_d * term_d * term_k);
            let sss_term = t_gauss * pix.sss * (0.34 + 0.26 * hf4.conjugate_caustic) * (0.45 + 0.55 * sh) * (0.78 + 0.22 * curvature_sss);
            let thin_edge = (0.32 - ndl_raw).clamp(0.0, 0.55) * (1.0 - ndv).powi(3) * pix.sss * 0.22 * curvature_sss;
            let warm_w = (sss_term + thin_edge) * (0.55 + 0.45 * ao);
            col[0] += malb[0] * rp.sun_col[0] * warm_w * 1.00;
            col[1] += malb[1] * rp.sun_col[1] * warm_w * 0.36;
            col[2] += malb[2] * rp.sun_col[2] * warm_w * 0.19;
        }
    }
    if pix.mat == TSplineMatTag::TunicFabric && pix.clearcoat > 0.15 {
        let silk_c4 = hf4.conjugate_caustic * 0.10 * ao;
        col[0] += malb[0] * rp.sun_glow_col[0] * silk_c4;
        col[1] += malb[1] * rp.sun_glow_col[1] * silk_c4;
        col[2] += malb[2] * rp.sun_glow_col[2] * silk_c4;
    }

    // 7. Confocal Dual-Pole & Multi-Lantern Studio Bounce
    let shine = (28.0 + 96.0 * (1.0 - r_aa) + clearcoat * 72.0).clamp(16.0, 180.0);
    let is_soft_fabric = pix.mat == TSplineMatTag::TunicFabric && clearcoat <= 0.02;
    let l_spec_gain = if pix.mat == TSplineMatTag::FoliageSss {
        0.0
    } else if is_soft_fabric {
        (0.045 * (1.0 - r_aa * 0.85)).max(0.0) * 0.22
    } else if clearcoat > 0.02 || mmetal > 0.05 || r_aa < 0.74 {
        (0.045 * (1.0 - r_aa * 0.85) + 0.24 * clearcoat + 0.30 * mmetal).max(0.0)
    } else {
        0.0
    };
    for lt in lanterns {
        let dl = sub3(lt.pos, p);
        let d2 = dot3(dl, dl);
        if d2 < lt.radius * lt.radius {
            let d = d2.sqrt().max(0.1);
            let inv_d = 1.0 / d;
            let ldir = mul3(dl, inv_d);
            let w_f = 1.0 - d / lt.radius;
            let att = (w_f * w_f) * lt.intensity / (1.0 + 0.08 * d2);
            let l_ndl_raw = dot3(mn, ldir);
            let l_ndl = (l_ndl_raw + 0.24).max(0.0) / 1.24;
            let l_spec = if l_spec_gain > 0.0 && l_ndl_raw > 0.0 {
                let lh = norm3(add3(v, ldir));
                let ndlh = dot3(mn, lh);
                if ndlh > 0.35 {
                    let om_lh = 1.0 - ndlh;
                    (fast_exp_neg(om_lh * (1.0 + 0.5 * om_lh) * shine) * l_spec_gain * l_ndl_raw).min(3.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let sp_tint = mix3([1.0, 1.0, 1.0], f0, mmetal);
            let sp_c = if is_soft_fabric { mix3([1.0, 1.0, 1.0], malb, 0.45) } else { sp_tint };
            col[0] += (malb[0] * l_ndl * (1.0 - 0.5 * mmetal) * 0.42 + sp_c[0] * l_spec) * lt.col[0] * att * ao;
            col[1] += (malb[1] * l_ndl * (1.0 - 0.5 * mmetal) * 0.42 + sp_c[1] * l_spec) * lt.col[1] * att * ao;
            col[2] += (malb[2] * l_ndl * (1.0 - 0.5 * mmetal) * 0.42 + sp_c[2] * l_spec) * lt.col[2] * att * ao;
        }
    }

    // 8. Henyey-Greenstein Mie Backlit Mist + Aerial Perspective + Unified Hyper-Focal DoF CoC
    let aerial_col = mix3(rp.fog_col, rp.sky_zenith, 0.40);
    let fog_dist = hf_clip_guard_f32(pix.t, NEAR_CLIP, FAR_VIEW_DIST, rp.focus);
    let (mut mist_t, aerial_t) = hf_aerial_perspective_fast_f32(
        fog_dist, p[1].max(0.0), rp.fog_density, rp.ecc, rp.focus, inv_asinh_far,
    );
    let part_w = grid.mist_part_gain * (0.35 + 0.65 * rp.mist_shafts);
    mist_t = (mist_t * (1.0 + 0.10 * part_w)).clamp(0.0, 0.85);
    let mut fog_col_mie = rp.fog_col;
    if rp.mist_shafts > 0.02 && mist_t > 1e-4 {
        let g_mie = 0.68_f32;
        let cos_th = dot3(rd, rp.sun_dir).clamp(-1.0, 1.0);
        let denom_m = (1.0 + g_mie * g_mie - 2.0 * g_mie * cos_th).max(0.08);
        let mie_hg = ((1.0 - g_mie * g_mie) / (4.0 * PI * denom_m * denom_m.sqrt())).clamp(0.0, 1.2);
        if mist_t * mie_hg * rp.mist_shafts > 0.004 {
            let max_d = pix.t.min(28.0).max(0.5);
            let sc_n = grid.sh_count.min(grid.sh_cx.len());
            let shaft_vis = eval_analytic_mist_shaft_vis(cam.eye, rd, rp.sun_dir, max_d, grid, sc_n);
            let mie_gain = mie_hg * rp.mist_shafts * 0.22 * shaft_vis;
            fog_col_mie = add3(fog_col_mie, mul3(rp.sun_glow_col, mie_gain));
        }
    }
    let fogged = mix3(mix3(col, aerial_col, aerial_t), fog_col_mie, mist_t);

    let z_cam = (pix.t * dot3(rd, cam.fwd)).max(NEAR_CLIP);
    let signed_coc = hf_z_to_coc_f32(z_cam, rp.focal_dist, rp.aperture_fstop, rp.dof_strength);

    [fogged[0], fogged[1], fogged[2], signed_coc]
}

/// Shades and bilinearly fills an 8x8 smooth T-Spline quadrant when corner tonal delta is low.
#[allow(clippy::too_many_arguments)]
pub fn shade_tspline_8x8_bilinear_fill(
    w: usize,
    sx0: usize,
    sy0: usize,
    ox0: usize,
    oy0: usize,
    ox1: usize,
    oy1: usize,
    a: &TSplineResolvedPixel,
    b: &TSplineResolvedPixel,
    c: &TSplineResolvedPixel,
    d: &TSplineResolvedPixel,
    c00: usize,
    c20: usize,
    c02: usize,
    c22: usize,
    c_ray: &[[f32; 3]; 25],
    c_shade: &mut [Option<[f32; 4]>; 25],
    hdr_ptr: SendSlicePtr<[f32; 4]>,
    z_ptr: SendSlicePtr<f32>,
    cam: &CameraFrame,
    tsplines: &HfTSplineSoA,
    tgrid_ro: &TSplineTileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
    tile_dof: &mut bool,
) -> bool {
    // Tighten 8x8 skip gate to prevent specular glint / normal-curvature / patch-seam popping.
    if a.patch_idx != b.patch_idx
        || a.patch_idx != c.patch_idx
        || a.patch_idx != d.patch_idx
        || a.edge_cov < 0.995
        || b.edge_cov < 0.995
        || c.edge_cov < 0.995
        || d.edge_cov < 0.995
        || a.rough <= 0.25
        || b.rough <= 0.25
        || c.rough <= 0.25
        || d.rough <= 0.25
        || dot3(a.normal, b.normal) < 0.96
        || dot3(a.normal, c.normal) < 0.96
        || dot3(a.normal, d.normal) < 0.96
    {
        return false;
    }
    let mut get_sc = |ci: usize, hit: &TSplineResolvedPixel| -> [f32; 4] {
        if let Some(sv) = c_shade[ci] {
            sv
        } else {
            let sv = shade_tspline_hyperfocal(
                hit, c_ray[ci], cam, tsplines, tgrid_ro, rp, lanterns, inv_asinh_far,
            );
            c_shade[ci] = Some(sv);
            sv
        }
    };
    let s00 = get_sc(c00, a);
    let s20 = get_sc(c20, b);
    let s02 = get_sc(c02, c);
    let s22 = get_sc(c22, d);
    let max_dr = s00[0].max(s20[0]).max(s02[0]).max(s22[0])
        - s00[0].min(s20[0]).min(s02[0]).min(s22[0]);
    let max_dg = s00[1].max(s20[1]).max(s02[1]).max(s22[1])
        - s00[1].min(s20[1]).min(s02[1]).min(s22[1]);
    let max_db = s00[2].max(s20[2]).max(s02[2]).max(s22[2])
        - s00[2].min(s20[2]).min(s02[2]).min(s22[2]);
    if max_dr.max(max_dg).max(max_db) >= 0.18 {
        return false;
    }
    let inv_dx = 1.0 / ((ox1 - ox0).max(1) as f32);
    let inv_dy = 1.0 / ((oy1 - oy0).max(1) as f32);
    for py in sy0..(sy0 + 8) {
        let row = py * w;
        let fy = (py - oy0) as f32 * inv_dy;
        for px in sx0..(sx0 + 8) {
            let pidx = row + px;
            // SAFETY: `pidx` is uniquely owned by this unsplit tile worker.
            let cur_z = unsafe { *z_ptr.get_mut(pidx) };
            let fx = (px - ox0) as f32 * inv_dx;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let t_bi = a.t * w00 + b.t * w10 + c.t * w01 + d.t * w11;
            if t_bi >= cur_z {
                continue;
            }
            let shaded = [
                s00[0] * w00 + s20[0] * w10 + s02[0] * w01 + s22[0] * w11,
                s00[1] * w00 + s20[1] * w10 + s02[1] * w01 + s22[1] * w11,
                s00[2] * w00 + s20[2] * w10 + s02[2] * w01 + s22[2] * w11,
                s00[3] * w00 + s20[3] * w10 + s02[3] * w01 + s22[3] * w11,
            ];
            if shaded[3].abs() >= 0.08 {
                *tile_dof = true;
            }
            // SAFETY: `pidx` is uniquely owned by this unsplit tile worker.
            unsafe {
                z_ptr.write(pidx, t_bi);
                hdr_ptr.write(pidx, shaded);
            }
        }
    }
    true
}
