//! Primary ray shading: showcase studio environments, sky/lagoon/track/ellipsoid, 2x2 & 4x4 adaptive blocks (ecstatica_ray_shade).

use std::f32::consts::PI;

use crate::ecstatica_core::*;
use crate::ecstatica_env::{
    eval_analytic_shadow_and_ao_capped, eval_distant_terrain_cached, eval_hyperfocal_pbr_with_lut,
    eval_road_pbr_fast, eval_sky_core, eval_sky_refl_lut, eval_volumetric_exhaust_and_motes,
    horizon_bin_idx_az, CameraHorizonCache, RenderCaches,
};
use crate::ecstatica_track::{
    intersect_track_segment_frame, intersect_track_segment_pre, smin_hyperfocal_fast,
    EllipsoidSoA, MaterialKind, TileGrid, TrackSpline, BOOST_PAD_S, MAX_TILE_ELLIPS,
    MAX_TILE_TRACK, SHADOW_GRID_N, SHADOW_WORLD_HALF, TRACK_NODES,
};
use crate::hf_tspline_core::hf_conic_polar_radius;
use crate::hyperfocal::{
    hf_aerial_perspective_fast_f32, hf_asinh_fast_f32, hf_clip_guard_f32, hf_fullview_cascade_f32,
    hf_macro_relief_f32, hf_road_micro_relief, hf_z_to_coc_f32,
};

#[inline]
pub(crate) fn cls_bucket(tag: u16) -> usize {
    match tag {
        0 | 1 | 5 => 0,
        2 | 4 => 1,
        6 | 7 => 2,
        _ => 3,
    }
}

#[inline]
pub(crate) fn shade_showcase_env_pixel(
    cam: &CameraFrame,
    ro: [f32; 3],
    rd: [f32; 3],
    rp: &RenderParams,
    lanterns: &[LanternLight],
    caches: &RenderCaches<'_>,
) -> ([f32; 4], u16, f32) {
    let env = rp.showcase_env;
    let foc = rp.focus.abs().max(0.20);
    let plane_t = if rd[1] < -1e-4 && ro[1] > 0.0 {
        -ro[1] / rd[1]
    } else {
        1e9
    };

    let (mut hdr_rgb, cls, depth_z): ([f32; 3], u16, f32) = match env {
        1 => shade_env_gallery(ro, rd, rp, lanterns, plane_t),
        2 => shade_env_meadow(ro, rd, rp, caches, foc, plane_t),
        4 => shade_env_ballroom(ro, rd, rp, lanterns, plane_t),
        5 => shade_env_garden(ro, rd, rp, lanterns, caches, foc, plane_t),
        _ => shade_env_sanctuary(ro, rd, rp, lanterns, plane_t),
    };

    if env == 2 || env == 5 {
        let sun_a = dot3(rd, rp.sun_dir).max(0.0);
        let beam_w = if rp.mood_id == 1 { 0.52 } else { 0.24 };
        hdr_rgb = add3(hdr_rgb, mul3(rp.sun_glow_col, sun_a.powi(6) * rp.mist_shafts * beam_w));
    }
    let z_cam = (depth_z * dot3(rd, cam.fwd)).max(NEAR_CLIP);
    let signed_coc = hf_z_to_coc_f32(z_cam, rp.focal_dist, rp.aperture_fstop, rp.dof_strength);
    ([hdr_rgb[0], hdr_rgb[1], hdr_rgb[2], signed_coc], cls, depth_z)
}

#[inline]
fn shade_env_gallery(
    ro: [f32; 3],
    rd: [f32; 3],
    rp: &RenderParams,
    lanterns: &[LanternLight],
    plane_t: f32,
) -> ([f32; 3], u16, f32) {
        // Scene 1: Architectural Classical Portrait Museum Gallery (Wall z=-5.4, Arched Niche, Clerestory Skylight, Travertine Floor)
        let wall_z = -5.4_f32;
        let wall_top_y = 5.15_f32;
        let wall_t = if rd[2] < -1e-4 && ro[2] > wall_z {
            (wall_z - ro[2]) / rd[2]
        } else {
            1e9
        };
        let wall_y = if wall_t > NEAR_CLIP && wall_t < 110.0 {
            ro[1] + rd[1] * wall_t
        } else {
            1e9
        };
        if plane_t > NEAR_CLIP && plane_t < 110.0 && plane_t <= wall_t {
            let p = add3(ro, mul3(rd, plane_t));
            let r2 = p[0] * p[0] + p[2] * p[2];
            let r_xz = r2.sqrt();
            let vein = fbm2(p[0] * 0.72 + 1.3, p[2] * 0.72 - 0.8);
            let gx = (p[0] * 1.15).fract().abs();
            let gz = (p[2] * 1.15).fract().abs();
            let seam_d = gx.min(1.0 - gx).min(gz.min(1.0 - gz));
            let grout = smoothstep_f32(0.0, 0.015, seam_d);
            let checker = (((p[0] * 1.15).floor() as i32 + (p[2] * 1.15).floor() as i32) & 1) as f32;
            let warm_trav = mix3([0.33, 0.27, 0.21], [0.45, 0.37, 0.28], vein);
            let alt_trav = mix3([0.24, 0.20, 0.16], [0.34, 0.28, 0.22], vein);
            let tile_base = mix3(warm_trav, alt_trav, checker * 0.62);
            let floor_col = mix3([0.15, 0.12, 0.09], tile_base, grout);
            // Contact shadow beneath center pedestal (r<1.65) and left/right columns
            let ao_ped = smoothstep_f32(1.15, 2.45, r_xz);
            let dz_col = p[2] + 2.35;
            let dz_col2 = dz_col * dz_col;
            let dx_cl = p[0] + 3.45;
            let dx_cr = p[0] - 3.45;
            let d_col_l2 = dx_cl * dx_cl + dz_col2;
            let d_col_r2 = dx_cr * dx_cr + dz_col2;
            let ao_col_l = if d_col_l2 < 4.0401 {
                smoothstep_f32(0.0, 1.45, (d_col_l2.sqrt() - 0.56).max(0.0))
            } else {
                1.0
            };
            let ao_col_r = if d_col_r2 < 4.0401 {
                smoothstep_f32(0.0, 1.45, (d_col_r2.sqrt() - 0.56).max(0.0))
            } else {
                1.0
            };
            let ao_cols = ao_col_l.min(ao_col_r);
            let wall_seam_ao = smoothstep_f32(0.0, 1.10, (p[2] - wall_z).abs());
            let sh_off_x = -rp.sun_dir[0] * 1.25;
            let sh_off_z = -rp.sun_dir[2] * 1.25;
            let dc_x = p[0] - sh_off_x;
            let dc_z = p[2] - sh_off_z;
            let d_cast2 = dc_x * dc_x + dc_z * dc_z;
            let sh_floor = if d_cast2 < 7.5625 {
                0.50 + 0.50 * smoothstep_f32(0.85, 2.75, d_cast2.sqrt())
            } else {
                1.0
            };
            let ao = (0.36 + 0.64 * ao_ped * ao_cols * (0.65 + 0.35 * wall_seam_ao)) * sh_floor;

            let ndv = (-rd[1]).clamp(0.0, 1.0);
            let om = 1.0 - ndv;
            let fres = 0.05 + 0.34 * (om * om * om * om);
            let wall_t_col = match rp.mood_id {
                2 => [0.09, 0.11, 0.17],
                1 => [0.27, 0.19, 0.13],
                _ => [0.24, 0.20, 0.16],
            };
            let mut lit = mul3(floor_col, (0.46 + 0.54 * rp.sun_col[0].min(1.6) * 0.56) * ao);
            for lt in lanterns {
                let dx = p[0] - lt.pos[0];
                let dz = p[2] - lt.pos[2];
                let d2 = dx * dx + lt.pos[1] * lt.pos[1] + dz * dz;
                if d2 < lt.radius * lt.radius {
                    let w_f = (1.0 - d2.sqrt() / lt.radius).max(0.0);
                    let sc = lt.intensity * w_f * w_f * 0.44;
                    lit = add3(lit, [
                        floor_col[0] * lt.col[0] * sc,
                        floor_col[1] * lt.col[1] * sc,
                        floor_col[2] * lt.col[2] * sc,
                    ]);
                }
            }
            let cyc_dist = smoothstep_f32(8.0, 28.0, r_xz);
            let studio = mix3(mix3(lit, wall_t_col, fres * 0.48), wall_t_col, cyc_dist);
            (studio, 4, plane_t)
        } else if wall_t > NEAR_CLIP && wall_t < 110.0 && wall_y < wall_top_y {
            // Architectural Gallery Back Wall with Dado Wainscoting, Molded Rail & Recessed Arched Portrait Niche
            let wp = add3(ro, mul3(rd, wall_t));
            let wx = wp[0];
            let wy = wp[1].max(0.0);
            let (w_dark, w_mid, w_hi) = match rp.mood_id {
                2 => ([0.055, 0.072, 0.118], [0.105, 0.130, 0.195], [0.21, 0.24, 0.34]),
                1 => ([0.14, 0.095, 0.068], [0.27, 0.195, 0.140], [0.44, 0.31, 0.21]),
                _ => ([0.135, 0.108, 0.088], [0.255, 0.212, 0.170], [0.40, 0.335, 0.255]),
            };
            let mut wall_c = if wy < 1.34 {
                // Classical Wainscoting Dado Rail (`y = 1.24..1.34`) & Dark Basalt Baseboard (`y < 0.26`)
                let dado = mix3(w_dark, w_mid, 0.45);
                let rail = 1.0 - smoothstep_f32(0.0, 0.055, (wy - 1.28).abs());
                let base_b = smoothstep_f32(0.28, 0.22, wy);
                let panel_cell = ((wx * 0.65).fract() - 0.5).abs();
                let panel_bev = smoothstep_f32(0.36, 0.42, panel_cell)
                    * smoothstep_f32(0.30, 0.38, wy)
                    * smoothstep_f32(1.22, 1.15, wy);
                let wc = mix3(dado, mul3(w_dark, 0.72), panel_bev * 0.45);
                let wc = mix3(wc, mul3(w_hi, 1.18), rail * 0.65);
                mix3(wc, mul3(w_dark, 0.45), base_b)
            } else {
                let plaster_tex = fbm2(wx * 1.15 + 0.7, wy * 1.15 - 0.4);
                let sdx = (wx - 0.38) * 0.36;
                let sdy = (wy - 2.38) * 0.42;
                let spot = fast_exp_neg((sdx * sdx + sdy * sdy) * 0.80);
                let beam = fast_exp_neg(((wx + 0.32 * wy - 1.15) * 0.72).powi(2)) * smoothstep_f32(0.6, 3.8, wy);
                let mut wc = mul3(
                    mix3(w_mid, w_hi, (spot * 0.78 + beam * 0.34).clamp(0.0, 1.0)),
                    0.90 + 0.15 * plaster_tex,
                );
                if wx.abs() < 1.92 {
                    let aw = wx.abs();
                    let niche_arch_y = 3.05 + (1.92 * 1.92 - aw * aw).max(0.0).sqrt() * 0.84;
                    if wy > 1.28 && wy < niche_arch_y {
                        let edge_d = (1.92 - aw).min((niche_arch_y - wy).max(0.0)).min(wy - 1.28);
                        let arch_ao = smoothstep_f32(0.0, 0.28, edge_d);
                        let arch_rim = 1.0 - smoothstep_f32(0.0, 0.070, edge_d);
                        let warm_back = fast_exp_neg((wx * 0.62).powi(2) + ((wy - 2.28) * 0.52).powi(2));
                        let niche_base = mix3(
                            mul3(w_dark, 0.74),
                            mix3(mul3(w_mid, 1.05), [0.44, 0.31, 0.19], 0.36),
                            warm_back * 0.78,
                        );
                        wc = mix3(mul3(w_dark, 0.56), niche_base, arch_ao);
                        wc = mix3(wc, [0.58, 0.46, 0.24], arch_rim * 0.45);
                    }
                }
                let pil_d = (wx + 4.55).abs().min((wx - 4.55).abs());
                if pil_d < 0.45 {
                    let flute = 0.5 + 0.5 * fast_cos(wx * 22.0);
                    let bev = smoothstep_f32(0.45, 0.35, pil_d);
                    wc = mix3(wc, mul3(w_mid, 0.86 + 0.20 * flute), bev * 0.72);
                }
                if wy > 4.84 {
                    let c_t = smoothstep_f32(4.84, 4.92, wy);
                    let c_step = 1.0 - smoothstep_f32(0.0, 0.04, (wy - 5.00).abs());
                    wc = mix3(wc, mul3(w_hi, 1.16), c_t * 0.65);
                    wc = mix3(wc, mul3(w_dark, 0.68), c_step * 0.42);
                }
                wc
            };
            // Floor/wall contact AO + gentle column wall shadows
            let bot_ao = 0.55 + 0.45 * smoothstep_f32(0.0, 0.65, wy);
            let col_sh = smoothstep_f32(0.25, 1.65, (wx + 3.45).abs()).min(smoothstep_f32(0.25, 1.65, (wx - 3.45).abs()));
            wall_c = mul3(wall_c, bot_ao * (0.76 + 0.24 * col_sh));
            (wall_c, 4, wall_t)
        } else {
            // Overhead vaulted gallery skylight / clerestory gradient above back wall
            let key_side = dot3(rd, norm3([0.36, 0.18, -0.92])).clamp(0.0, 1.0);
            let sky_g = match rp.mood_id {
                2 => [0.06, 0.08, 0.14],
                1 => [0.27, 0.20, 0.14],
                _ => [0.24, 0.21, 0.18],
            };
            let cyc = add3(sky_g, mul3([0.14, 0.11, 0.075], key_side * key_side));
            (cyc, 0, FAR_VIEW_DIST)
        }
}

#[inline]
fn shade_env_meadow(
    ro: [f32; 3],
    rd: [f32; 3],
    rp: &RenderParams,
    caches: &RenderCaches<'_>,
    foc: f32,
    plane_t: f32,
) -> ([f32; 3], u16, f32) {
    let t_time = rp.time;
        // Scene 2: Sunlit Ancient Woodland Meadow + Crystal Mossy Brook & 3-Depth Misty Treeline
        if plane_t > NEAR_CLIP && plane_t < 180.0 {
            let p = add3(ro, mul3(rd, plane_t));
            let r_xz = (p[0] * p[0] + p[2] * p[2]).sqrt();
            let fade_far = smoothstep_f32(180.0, 95.0, plane_t);
            let m1 = noise2(p[0] * 0.36 + 2.1, p[2] * 0.36 - 1.4);
            let (m2, turf, flowers) = if plane_t < 24.0 {
                let near_blade = smoothstep_f32(24.0, 18.0, plane_t);
                let m2_v = noise2(p[0] * 1.9 + 5.7, p[2] * 1.9 + 3.2);
                let blade_a = noise2(p[0] * 26.0 + m2_v * 1.5, p[2] * 9.0);
                let blade_b = noise2(p[0] * 10.0, p[2] * 28.0 - m2_v * 1.3);
                let turf_raw = (blade_a * 0.52 + blade_b * 0.48).clamp(0.0, 1.0);
                let turf_v = 0.5 + (turf_raw - 0.5) * near_blade;
                let fl_sp = noise2(p[0] * 17.5 + 3.1, p[2] * 17.5 - 2.4);
                let flowers_v = smoothstep_f32(0.84, 0.93, fl_sp)
                    * smoothstep_f32(2.2, 6.5, r_xz)
                    * (1.0 - smoothstep_f32(14.0, 24.0, r_xz))
                    * near_blade;
                (m2_v, turf_v, flowers_v)
            } else {
                (0.5, 0.5, 0.0)
            };
            let leaf_l = noise2(p[0] * 4.2 - 1.2, p[2] * 4.2 + 2.8);
            let meadow_var = m1 * 0.42 + m2 * 0.24 + turf * 0.34;
            let grass = mix3([0.070, 0.155, 0.038], [0.22, 0.36, 0.095], meadow_var);
            let moss_bed = mix3([0.095, 0.20, 0.052], [0.165, 0.29, 0.078], turf);
            let loam = mix3([0.11, 0.078, 0.044], [0.21, 0.145, 0.072], leaf_l * 0.55 + turf * 0.45);
            let near_moss = 1.0 - smoothstep_f32(1.5, 5.4, r_xz);
            let meadow_c = mix3(mix3(loam, grass, smoothstep_f32(0.18, 0.74, m1 * 0.72 + m2 * 0.28)), moss_bed, near_moss * 0.74);
            let floor_alb = mul3(meadow_c, 0.84 + 0.32 * turf);
            // Fallen golden-russet oak leaf litter around root canopy drip-line + wildflower clover flecks
            let fallen = smoothstep_f32(0.72, 0.88, leaf_l) * smoothstep_f32(11.0, 2.2, r_xz);
            let mut floor_c = mix3(floor_alb, [0.46, 0.32, 0.10], fallen * 0.66);
            floor_c = mix3(floor_c, [0.92, 0.80, 0.32], flowers * 0.72);

            // Meandering glistening woodland brook behind root knoll (z ~ -3.8.. -2.8)
            let brook_z = -3.65 + 0.85 * fast_sin(p[0] * 0.34 + 0.5) + 0.28 * fast_cos(p[0] * 0.85);
            let brook_d = (p[2] - brook_z).abs();
            let in_brook = smoothstep_f32(0.78, 0.28, brook_d) * smoothstep_f32(14.0, 4.0, plane_t.min(14.0));
            if brook_d < 1.15 && r_xz > 2.35 {
                let bank_stone = smoothstep_f32(1.12, 0.62, brook_d) * (1.0 - in_brook);
                let pebble = noise2(p[0] * 8.5, p[2] * 8.5);
                floor_c = mix3(floor_c, mix3([0.14, 0.16, 0.13], [0.24, 0.27, 0.20], pebble), bank_stone * 0.68);
                if in_brook > 0.02 {
                    let b_rip = 0.5 + 0.5 * fast_sin(p[0] * 3.8 + p[2] * 5.2 - t_time * 2.2) * fast_cos(p[0] * 6.2 - t_time * 1.4);
                    let ndv_b = (-rd[1]).clamp(0.05, 1.0);
                    let fres_b = 0.14 + 0.72 * (1.0 - ndv_b).powi(3);
                    let brook_col = mix3(
                        mix3([0.04, 0.11, 0.12], [0.10, 0.22, 0.24], b_rip),
                        mix3(rp.sky_horizon, rp.sun_col, 0.28),
                        fres_b * 0.55,
                    );
                    floor_c = mix3(floor_c, brook_col, in_brook * 0.88);
                }
            }

            // Grounded soft oak canopy & trunk shadow on woodland floor
            let sun_off_x = -rp.sun_dir[0] * 3.4;
            let sun_off_z = -rp.sun_dir[2] * 3.4;
            let d_can = (p[0] - sun_off_x).hypot(p[2] - sun_off_z);
            let dapple = 0.5 + 0.5 * fast_sin(p[0] * 1.65 + t_time * 0.85) * fast_cos(p[2] * 1.55 - t_time * 0.65);
            let sh_tree = (0.30 + 0.70 * smoothstep_f32(2.2, 6.2, d_can) + 0.26 * dapple * (1.0 - smoothstep_f32(2.0, 6.4, d_can))).clamp(0.28, 1.0);
            let mut ao_trunk = 0.34 + 0.66 * smoothstep_f32(1.2, 4.4, r_xz);
            if r_xz > 1.8 && r_xz < 6.0 {
                const BOULDER_AO: [(f32, f32, f32, f32, f32); 6] = [
                    (2.5109947, 1.1213412, 0.357, 0.9775, 0.95550625),
                    (0.3795164, 3.6503242, 0.4494, 1.2305, 1.51413025),
                    (-3.716288, 2.6939383, 0.5418, 1.4835, 2.20077225),
                    (-2.5108988, -1.1215558, 0.357, 0.9775, 0.95550625),
                    (-0.3798293, -3.6502917, 0.4494, 1.2305, 1.51413025),
                    (3.716057, -2.6942568, 0.5418, 1.4835, 2.20077225),
                ];
                for &(bx, bz, r0, r1, r1_sq) in &BOULDER_AO {
                    let dx = p[0] - bx;
                    let dz = p[2] - bz;
                    let d2 = dx * dx + dz * dz;
                    if d2 < r1_sq {
                        ao_trunk = ao_trunk.min(0.42 + 0.58 * smoothstep_f32(r0, r1, d2.sqrt()));
                    }
                }
            }
            let lit_floor = [
                floor_c[0] * (rp.sun_col[0] * 0.36 * sh_tree + rp.sky_zenith[0] * 0.24) * ao_trunk,
                floor_c[1] * (rp.sun_col[1] * 0.36 * sh_tree + rp.sky_zenith[1] * 0.26) * ao_trunk,
                floor_c[2] * (rp.sun_col[2] * 0.34 * sh_tree + rp.sky_zenith[2] * 0.26) * ao_trunk,
            ];
            let (mist_t, _) = hf_aerial_perspective_fast_f32(
                plane_t.min(FAR_VIEW_DIST), 0.0, rp.fog_density * 1.35, rp.ecc, foc, caches.inv_asinh_far,
            );
            let wooded_hz = mix3(rp.fog_col, [0.15, 0.23, 0.13], 0.48);
            let out_gnd = mix3(wooded_hz, mix3(lit_floor, rp.fog_col, mist_t), fade_far);
            (out_gnd, 4, plane_t)
        } else {
            let (mut sky_c, has_star) = eval_sky_core(rd, None, rp, caches.cloud_lut, true);
            if rd[1] < 0.24 {
                let az = fast_atan2(rd[2], rd[0]);
                // Distant hazy misty ridge behind forest treeline
                let far_h = 0.14 + 0.045 * fast_sin(az * 3.0 + 0.4) + 0.025 * noise2(az * 2.6, 1.1);
                if rd[1] < far_h + 0.02 {
                    let cov = smoothstep_f32(far_h + 0.02, far_h - 0.015, rd[1]);
                    sky_c = mix3(sky_c, mix3([0.16, 0.24, 0.22], rp.fog_col, 0.65), cov * 0.82);
                }
                // Mid woodland grove ridge
                let mid_h = 0.095 + 0.042 * (0.5 + 0.5 * fast_sin(az * 6.0 + 1.8)) + 0.028 * noise2(az * 5.2, 2.7);
                if rd[1] < mid_h + 0.015 {
                    let cov = smoothstep_f32(mid_h + 0.015, mid_h - 0.010, rd[1]);
                    sky_c = mix3(sky_c, mix3([0.11, 0.18, 0.11], rp.fog_col, 0.45), cov);
                }
                // Near scalloped forest crown silhouettes
                let near_h = 0.048 + 0.036 * (0.5 + 0.5 * fast_cos(az * 13.0 + 0.5)) + 0.018 * noise2(az * 11.0, 4.3);
                if rd[1] < near_h + 0.012 {
                    let cov = smoothstep_f32(near_h + 0.012, near_h - 0.008, rd[1]);
                    sky_c = mix3(sky_c, mix3([0.075, 0.135, 0.075], rp.fog_col, 0.26), cov);
                }
            }
            let cls = if has_star { 5 } else { 0 };
            (sky_c, cls, FAR_VIEW_DIST)
        }
}

#[inline]
fn shade_env_garden(
    ro: [f32; 3],
    rd: [f32; 3],
    rp: &RenderParams,
    lanterns: &[LanternLight],
    caches: &RenderCaches<'_>,
    foc: f32,
    plane_t: f32,
) -> ([f32; 3], u16, f32) {
    let t_time = rp.time;
    if plane_t > NEAR_CLIP && plane_t < 150.0 {
        let p = add3(ro, mul3(rd, plane_t));
        let fade_far = 1.0 - smoothstep_f32(28.0, 128.0, plane_t);
        let m1 = fbm2(p[0] * 0.38 + 1.4, p[2] * 0.38 - 0.9);
        let (m2, turf, clover, petals) = if plane_t < 24.0 {
            let near_blade = smoothstep_f32(24.0, 18.0, plane_t);
            let m2_v = noise2(p[0] * 2.2 + 4.3, p[2] * 2.2 + 2.7);
            let blade_a = noise2(p[0] * 15.0 + m2_v * 1.4, p[2] * 11.0);
            let blade_b = noise2(p[0] * 11.0, p[2] * 16.0 - m2_v * 1.2);
            let turf_raw = (blade_a * 0.52 + blade_b * 0.48).clamp(0.0, 1.0);
            let turf_v = 0.5 + (turf_raw - 0.5) * near_blade;
            let clover_sp = noise2(p[0] * 18.5 + 2.3, p[2] * 18.5 - 3.7);
            let clover_v = smoothstep_f32(0.85, 0.94, clover_sp)
                * smoothstep_f32(22.0, 5.0, plane_t.min(22.0))
                * near_blade;
            let petal_sp = noise2(p[0] * 13.0 - 4.1, p[2] * 13.0 + 5.2);
            let sx = p[0] - 3.45;
            let sz = p[2] + 2.05;
            let sd2 = sx * sx + sz * sz;
            let near_sakura = if sd2 < 33.64 {
                1.0 - smoothstep_f32(1.4, 5.8, sd2.sqrt())
            } else {
                0.0
            };
            let petals_v = smoothstep_f32(0.82, 0.93, petal_sp) * (0.25 + 0.75 * near_sakura) * near_blade;
            (m2_v, turf_v, clover_v, petals_v)
        } else {
            (0.5, 0.5, 0.0, 0.0)
        };

        // Rich micro-clover garden lawn
        let mut floor_c = mix3([0.082, 0.205, 0.062], [0.185, 0.345, 0.108], m1 * 0.55 + turf * 0.45);
        floor_c = mul3(floor_c, 0.86 + 0.28 * turf);

        // White clover & fallen cherry/rose petal flecks near lawn & path border
        floor_c = mix3(floor_c, [0.94, 0.95, 0.88], clover * 0.62);
        floor_c = mix3(floor_c, [0.96, 0.64, 0.74], petals * 0.68);

        // Curved mulched garden flowerbeds around maple, cherry, and behind archway
        let mpx = p[0] + 3.15;
        let mpz = p[2] + 1.35;
        let md2 = mpx * mpx + mpz * mpz;
        let bed_maple = if md2 < 7.84 {
            1.0 - smoothstep_f32(1.25, 2.35 + 0.35 * m2, md2.sqrt())
        } else {
            0.0
        };
        let cpx = p[0] - 3.55;
        let cpz = p[2] + 2.05;
        let cd2 = cpx * cpx + cpz * cpz;
        let bed_cherry = if cd2 < 7.84 {
            1.0 - smoothstep_f32(1.25, 2.40 + 0.30 * m2, cd2.sqrt())
        } else {
            0.0
        };
        let d_bed_back = if p[2] < -3.05 { (-3.05 - p[2]).min(2.2) } else { 0.0 };
        let bed_back = smoothstep_f32(-3.05, -3.55, p[2]) * (1.0 - smoothstep_f32(3.5, 6.2, p[0].abs()));
        let in_bed = bed_maple.max(bed_cherry).max(bed_back * (1.0 - smoothstep_f32(0.4, 1.4, d_bed_back) * 0.25));
        if in_bed > 0.01 {
            let mulch_tex = noise2(p[0] * 11.5, p[2] * 11.5);
            let mulch_col = mix3([0.095, 0.062, 0.038], [0.165, 0.112, 0.066], mulch_tex);
            floor_c = mix3(floor_c, mulch_col, in_bed * 0.90);
        }

        // Winding wet-moss flagstone stepping path leading through limestone archway (x=0 at z=-2.85)
        let path_cx = -0.45 * fast_sin((p[2] + 2.85) * 0.42);
        let path_d = (p[0] - path_cx).abs();
        let path_mask = (1.0 - smoothstep_f32(0.44, 0.74, path_d))
            * smoothstep_f32(5.4, 4.1, p[2])
            * smoothstep_f32(-6.2, -4.8, p[2]);
        let mut path_wet_spec = 0.0_f32;
        if path_mask > 0.01 {
            let u_p = (p[0] - path_cx) * 1.95 + 0.25 * noise2(p[0] * 2.4, p[2] * 2.4);
            let v_p = p[2] * 1.55 + 0.28 * noise2(p[0] * 1.8 + 3.1, p[2] * 1.8);
            let row = v_p.floor() as i32;
            let u_shift = u_p + if (row & 1) != 0 { 0.48 } else { 0.0 };
            let fu = u_shift.fract().abs();
            let fv = v_p.fract().abs();
            let seam = fu.min(1.0 - fu).min(fv.min(1.0 - fv));
            let slab_id = u_shift.floor() * 7.3 + (row as f32) * 13.7;
            let slab_tint = 0.5 + 0.5 * fast_sin(slab_id);
            let stone_grain = noise2(p[0] * 8.4 + slab_id, p[2] * 8.4 - slab_id);
            let stone_col = mix3(
                mix3([0.31, 0.29, 0.24], [0.46, 0.42, 0.35], slab_tint),
                [0.24, 0.26, 0.21],
                stone_grain * 0.28,
            );
            let moss_seam = mix3([0.085, 0.165, 0.068], [0.145, 0.245, 0.095], m2);
            let flag_mix = smoothstep_f32(0.032, 0.095, seam);
            let paver_c = mix3(moss_seam, stone_col, flag_mix);
            floor_c = mix3(floor_c, paver_c, path_mask * 0.94);
            path_wet_spec = path_mask * flag_mix * (0.35 + 0.65 * stone_grain);
        }

        // Sunken organic reflecting koi & lotus pond centered at [1.85, 0.0, -0.35]
        let pdx = (p[0] - 1.85) * (1.0 / 1.58);
        let pdz = (p[2] + 0.35) * (1.0 / 1.34);
        let p_r2 = pdx * pdx + pdz * pdz;
        let mut pond_water = 0.0_f32;
        let mut pond_spec = [0.0_f32; 3];
        if p_r2 < 1.96 {
            let p_ang = fast_atan2(pdz, pdx);
            let p_warp = 1.0 + 0.11 * fast_sin(p_ang * 2.0 + 0.5) + 0.055 * fast_cos(p_ang * 3.0 - 0.3);
            let r_pond = p_r2.sqrt() / p_warp;
            if r_pond < 1.18 {
                if r_pond >= 0.94 {
                    let rim_w = smoothstep_f32(1.18, 1.04, r_pond) * smoothstep_f32(0.92, 0.99, r_pond);
                    let rim_moss = smoothstep_f32(0.45, 0.78, m2);
                    let rim_stone = mix3([0.24, 0.23, 0.20], [0.36, 0.34, 0.29], noise2(p[0] * 7.0, p[2] * 7.0));
                    let coping = mix3(rim_stone, [0.11, 0.21, 0.08], rim_moss * 0.52);
                    floor_c = mix3(floor_c, coping, rim_w * 0.90);
                }
                if r_pond < 0.98 {
                    pond_water = smoothstep_f32(0.98, 0.90, r_pond);
                    let depth_t = smoothstep_f32(0.96, 0.36, r_pond);
                    let d_fount = (p[0] - 1.75).hypot(p[2] + 0.65);
                    let ring_rip = fast_sin(d_fount * 14.0 - t_time * 4.2) * (1.0 - smoothstep_f32(0.25, 2.4, d_fount));
                    let wind_rip = fast_sin(p[0] * 5.2 + p[2] * 4.4 - t_time * 1.9) * fast_cos(p[0] * 4.1 - p[2] * 5.8 + t_time * 1.4);
                    let rip = (ring_rip * 0.65 + wind_rip * 0.35) * 0.045;
                    let w_n = norm3([rip * 1.4, 1.0, rip * 1.1]);
                    let refl_d = sub3(rd, mul3(w_n, 2.0 * dot3(rd, w_n)));
                    let sky_r = mix3(
                        rp.sky_horizon,
                        rp.sky_zenith,
                        (0.5 + 0.5 * hf_asinh_fast_f32(refl_d[1].max(0.0) * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0),
                    );
                    // Canopy silhouette tint reflected near pond perimeter
                    let can_r = mix3(sky_r, [0.06, 0.14, 0.07], smoothstep_f32(0.32, 0.02, refl_d[1]) * 0.45);
                    let ndv_w = (-dot3(rd, w_n)).clamp(0.05, 1.0);
                    let fres_w = (0.10 + 0.84 * (1.0 - ndv_w).powi(4)).clamp(0.0, 1.0);
                    // Beer-Lambert shallow stone-pebble rim -> deep emerald-teal pond core
                    let pebble = noise2(p[0] * 14.0, p[2] * 14.0);
                    let shallow_bed = mix3([0.16, 0.19, 0.12], [0.24, 0.25, 0.17], pebble);
                    let deep_water = [0.024, 0.115, 0.105];
                    let trans_col = mix3(shallow_bed, deep_water, depth_t * 0.88);
                    let water_col = mix3(trans_col, can_r, fres_w * 0.82);
                    floor_c = mix3(floor_c, water_col, pond_water);
                    let sun_glint = dot3(refl_d, rp.sun_dir).clamp(0.0, 1.0).powi(48);
                    pond_spec = mul3(rp.sun_col, sun_glint * pond_water * 1.35);
                }
            }
        }

        // Grounded soft shadows + canopy dappled sunlight + stone arch/fountain/tree AO
        let dapple = 0.5 + 0.5 * fast_sin(p[0] * 1.8 + t_time * 0.65) * fast_cos(p[2] * 1.7 - t_time * 0.55);
        let dmx = p[0] + 3.15 + rp.sun_dir[0] * 1.9;
        let dmz = p[2] + 1.35 + rp.sun_dir[2] * 1.9;
        let dm2 = dmx * dmx + dmz * dmz;
        let sh_maple = if dm2 < 14.44 {
            let d_m_sh = dm2.sqrt();
            0.36 + 0.64 * smoothstep_f32(1.4, 3.8, d_m_sh) + 0.22 * dapple * (1.0 - smoothstep_f32(1.2, 3.8, d_m_sh))
        } else {
            1.0
        };
        let dcx = p[0] - 3.55 + rp.sun_dir[0] * 2.1;
        let dcz = p[2] + 2.05 + rp.sun_dir[2] * 2.1;
        let dc2 = dcx * dcx + dcz * dcz;
        let sh_cherry = if dc2 < 15.21 {
            let d_c_sh = dc2.sqrt();
            0.38 + 0.62 * smoothstep_f32(1.4, 3.9, d_c_sh) + 0.22 * dapple * (1.0 - smoothstep_f32(1.2, 3.9, d_c_sh))
        } else {
            1.0
        };
        let sh_total = (sh_maple.min(sh_cherry)).clamp(0.32, 1.0);

        let ao_rad = |cx: f32, cz: f32, r_max2: f32, r0: f32, r1: f32, base: f32, scale: f32| -> f32 {
            let dx = p[0] - cx;
            let dz = p[2] - cz;
            let d2 = dx * dx + dz * dz;
            if d2 < r_max2 {
                base + scale * smoothstep_f32(r0, r1, d2.sqrt())
            } else {
                1.0
            }
        };
        let ao_fount = ao_rad(1.75, -0.65, 1.69, 0.45, 1.30, 0.42, 0.58);
        let ao_arch_l = ao_rad(-1.45, -2.85, 0.9025, 0.28, 0.95, 0.46, 0.54);
        let ao_arch_r = ao_rad(1.45, -2.85, 0.9025, 0.28, 0.95, 0.46, 0.54);
        let ao_bench = ao_rad(-2.15, 0.85, 1.5625, 0.45, 1.25, 0.52, 0.48);
        let ao = ao_fount.min(ao_arch_l).min(ao_arch_r).min(ao_bench);

        let mut lantern_rad = [0.0_f32; 3];
        for lt in lanterns.iter() {
            let d2 = (p[0] - lt.pos[0]).powi(2) + (p[1] - lt.pos[1]).powi(2) + (p[2] - lt.pos[2]).powi(2);
            let r2 = (lt.radius * lt.radius).max(1.0);
            let att = lt.intensity / (1.0 + d2 * (5.2 / r2));
            lantern_rad[0] += lt.col[0] * att;
            lantern_rad[1] += lt.col[1] * att;
            lantern_rad[2] += lt.col[2] * att;
        }

        let hemi_sky = mix3(rp.sky_horizon, rp.sky_zenith, 0.42);
        let damp_h = norm3(sub3(rp.sun_dir, rd));
        let damp_spec = (damp_h[1].max(0.0)).powi(24) * path_wet_spec * 0.22;
        let l_floor_w = if rp.mood_id == 2 { 0.28 } else { 0.32 };
        let mut lit_floor = [
            floor_c[0] * (rp.sun_col[0] * 0.42 * sh_total + hemi_sky[0] * 0.24 + lantern_rad[0] * l_floor_w) * ao
                + pond_spec[0] * sh_total
                + rp.sun_col[0] * damp_spec,
            floor_c[1] * (rp.sun_col[1] * 0.41 * sh_total + hemi_sky[1] * 0.26 + lantern_rad[1] * l_floor_w) * ao
                + pond_spec[1] * sh_total
                + rp.sun_col[1] * damp_spec,
            floor_c[2] * (rp.sun_col[2] * 0.38 * sh_total + hemi_sky[2] * 0.28 + lantern_rad[2] * l_floor_w) * ao
                + pond_spec[2] * sh_total
                + rp.sun_col[2] * damp_spec,
        ];
        if rp.mood_id == 2 && pond_water > 0.05 {
            // Subtle golden lantern shimmer across dark twilight pond surface
            lit_floor = add3(lit_floor, mul3(lantern_rad, pond_water * 0.075));
        }

        let near_hedge_col = if rp.mood_id == 2 {
            mix3([0.042, 0.068, 0.074], rp.fog_col, 0.34)
        } else {
            mix3([0.072, 0.140, 0.070], rp.fog_col, 0.24)
        };
        // Gentle shaded estate woodland border as lawn recedes toward the hedgerow
        let far_lawn = smoothstep_f32(10.0, 42.0, plane_t);
        lit_floor = mix3(lit_floor, near_hedge_col, far_lawn * 0.78);
        let (mist_t, _) = hf_aerial_perspective_fast_f32(
            plane_t.min(FAR_VIEW_DIST), 0.0, rp.fog_density * 0.42, rp.ecc, foc, caches.inv_asinh_far,
        );
        let out_gnd = mix3(near_hedge_col, mix3(lit_floor, rp.fog_col, mist_t * 0.48), fade_far);
        let cls = if pond_water > 0.35 { 1 } else { 4 };
        (out_gnd, cls, plane_t)
    } else {
        let (mut sky_c, has_star) = eval_sky_core(rd, None, rp, caches.cloud_lut, true);
        if rd[1] < 0.21 {
            let az = fast_atan2(rd[2], rd[0]);
            // Layer 1: distant botanical hills
            let far_h = 0.12 + 0.038 * fast_sin(az * 3.0 + 0.6) + 0.020 * noise2(az * 2.5, 1.4);
            if rd[1] < far_h + 0.02 {
                let cov = smoothstep_f32(far_h + 0.02, far_h - 0.014, rd[1]);
                sky_c = mix3(sky_c, mix3([0.16, 0.23, 0.20], rp.fog_col, 0.66), cov * 0.80);
            }
            // Layer 2: mid cypress & flowering orchard ridge
            let mid_h = 0.082 + 0.036 * (0.5 + 0.5 * fast_sin(az * 7.0 + 1.1)) + 0.022 * noise2(az * 5.8, 2.9);
            if rd[1] < mid_h + 0.014 {
                let cov = smoothstep_f32(mid_h + 0.014, mid_h - 0.009, rd[1]);
                sky_c = mix3(sky_c, mix3([0.095, 0.165, 0.092], rp.fog_col, 0.42), cov);
            }
            // Layer 3: near manicured estate hedgerow (matches receding lawn color at horizon)
            let near_h = 0.042 + 0.026 * (0.5 + 0.5 * fast_cos(az * 14.0 + 0.8)) + 0.012 * noise2(az * 12.0, 4.7);
            if rd[1] < near_h + 0.010 {
                let cov = smoothstep_f32(near_h + 0.010, near_h - 0.007, rd[1]);
                let hedge_col = if rp.mood_id == 2 {
                    mix3([0.042, 0.068, 0.074], rp.fog_col, 0.34)
                } else {
                    mix3([0.072, 0.140, 0.070], rp.fog_col, 0.24)
                };
                sky_c = mix3(sky_c, hedge_col, cov);
            }
        }
        let cls = if has_star { 5 } else { 0 };
        (sky_c, cls, FAR_VIEW_DIST)
    }
}

#[inline]
fn shade_env_ballroom(
    ro: [f32; 3],
    rd: [f32; 3],
    rp: &RenderParams,
    lanterns: &[LanternLight],
    plane_t: f32,
) -> ([f32; 3], u16, f32) {
        // Scene 4: Grand Opera Ballroom Stage — Polished Herringbone Parquet, Gilded Conservatory Arches & Velvet Curtains
        let wall_z = -5.8_f32;
        let wall_top_y = 5.65_f32;
        let wall_t = if rd[2] < -1e-4 && ro[2] > wall_z {
            (wall_z - ro[2]) / rd[2]
        } else {
            1e9
        };
        let wall_y = if wall_t > NEAR_CLIP && wall_t < 110.0 {
            ro[1] + rd[1] * wall_t
        } else {
            1e9
        };
        if plane_t > NEAR_CLIP && plane_t < 110.0 && plane_t <= wall_t {
            let p = add3(ro, mul3(rd, plane_t));
            // Polished Herringbone Oak/Walnut Stage Parquet
            let hx = p[0] * 1.45;
            let hz = p[2] * 1.45;
            let cell_x = hx.floor() as i32;
            let cell_z = hz.floor() as i32;
            let fx = hx.fract().abs();
            let fz = hz.fract().abs();
            let odd = ((cell_x + cell_z) & 1) != 0;
            let (u_pl, v_pl) = if odd { ((fx * 3.0).fract(), fz) } else { ((fz * 3.0).fract(), fx) };
            let seam_fw = (plane_t * 0.007).clamp(0.018, 0.075);
            let seam = smoothstep_f32(0.0, seam_fw, u_pl.min(1.0 - u_pl).min(v_pl.min(1.0 - v_pl)));
            let grain = noise2(if odd { p[0] * 18.0 } else { p[0] * 4.5 }, if odd { p[2] * 4.5 } else { p[2] * 18.0 });
            let tone_id = (((cell_x.wrapping_mul(37) ^ cell_z.wrapping_mul(91)) & 3) as f32) * 0.25;
            let wood_dark = match rp.mood_id {
                1 => [0.060, 0.050, 0.070],
                _ => [0.088, 0.048, 0.024],
            };
            let wood_light = match rp.mood_id {
                1 => [0.120, 0.100, 0.130],
                _ => [0.185, 0.106, 0.052],
            };
            let plank_col = mix3(wood_dark, wood_light, (grain * 0.62 + tone_id * 0.38).clamp(0.0, 1.0));
            let mut floor_alb = mix3([0.052, 0.028, 0.015], plank_col, 0.62 + 0.38 * seam);
            // Inlaid gilded brass compass-ring medallion centered at dancer podium (r = 1.36..1.44)
            let r2_med = p[0] * p[0] + p[2] * p[2];
            let mut ring_w = 0.0f32;
            if r2_med > 1.75 && r2_med < 2.18 {
                let r_med = r2_med.sqrt();
                ring_w = 1.0 - smoothstep_f32(0.012, 0.036, (r_med - 1.40).abs());
                floor_alb = mix3(floor_alb, [0.58, 0.43, 0.18], ring_w * 0.88);
            }

            // Theatrical overhead follow-spot & crisp grounded contact shadow + skirt umbrella AO under dancer
            let dx_sp = p[0] - rp.kart_pos[0];
            let dz_sp = p[2] - rp.kart_pos[2];
            let d_spot2 = dx_sp * dx_sp + dz_sp * dz_sp;
            let spot_pool = fast_exp_neg(d_spot2 * 0.48);
            let (ao_foot, ao_skirt) = if d_spot2 < 0.6724 {
                let d_spot = d_spot2.sqrt();
                (0.10 + 0.90 * smoothstep_f32(0.03, 0.32, d_spot), 0.44 + 0.56 * smoothstep_f32(0.20, 0.82, d_spot))
            } else {
                (1.0, 1.0)
            };
            let sh_x = rp.kart_pos[0] - rp.sun_dir[0] * 0.64;
            let sh_z = rp.kart_pos[2] - rp.sun_dir[2] * 0.64;
            let dc_x = p[0] - sh_x;
            let dc_z = p[2] - sh_z;
            let d_cast2 = dc_x * dc_x + dc_z * dc_z;
            let sh_dancer = if d_cast2 < 1.1025 {
                0.28 + 0.72 * smoothstep_f32(0.18, 1.05, d_cast2.sqrt())
            } else {
                1.0
            };
            let dz_can = p[2] + 2.15;
            let dz_can2 = dz_can * dz_can;
            let dx_cl = p[0] + 2.35;
            let dx_cr = p[0] - 2.35;
            let d_cl2 = dx_cl * dx_cl + dz_can2;
            let d_cr2 = dx_cr * dx_cr + dz_can2;
            let ao_can_l = if d_cl2 < 0.64 { smoothstep_f32(0.14, 0.80, d_cl2.sqrt()) } else { 1.0 };
            let ao_can_r = if d_cr2 < 0.64 { smoothstep_f32(0.14, 0.80, d_cr2.sqrt()) } else { 1.0 };
            let wall_ao = smoothstep_f32(0.0, 1.15, (p[2] - wall_z).abs());
            let ao = ao_foot * ao_skirt * sh_dancer * (0.45 + 0.55 * ao_can_l.min(ao_can_r)) * (0.62 + 0.38 * wall_ao);

            let ndv = (-rd[1]).clamp(0.04, 1.0);
            let om = 1.0 - ndv;
            let fres = 0.08 + 0.44 * (om * om * om * om);
            // Real specular parquet reflection (windows, curtains, candelabra columns & tapered dancer silhouette)
            let refl_rd = [rd[0], -rd[1].min(-0.02), rd[2]];
            let mut refl_col = mix3(mul3(rp.sky_zenith, 0.24), mul3(rp.sky_horizon, 0.26), 0.45);
            if refl_rd[2] < -1e-4 && p[2] > wall_z {
                let rw_t = (wall_z - p[2]) / refl_rd[2];
                let rwx = p[0] + refl_rd[0] * rw_t;
                let rwy = refl_rd[1] * rw_t;
                if rwx.abs() > 3.62 {
                    refl_col = mix3(refl_col, [0.16, 0.018, 0.032], smoothstep_f32(3.62, 3.82, rwx.abs()));
                } else if rwy > 1.28 && rwy < 4.15 {
                    for &wcx in &[-2.1_f32, 0.0, 2.1] {
                        let dxw = (rwx - wcx).abs();
                        if dxw < 0.76 {
                            let arch_h = 3.25 + (0.76 * 0.76 - dxw * dxw).max(0.0).sqrt() * 0.88;
                            if rwy < arch_h {
                                let w_u = ((rwy - 1.28) / (arch_h - 1.28).max(0.2)).clamp(0.0, 1.0);
                                let sky_r = mix3(mul3(rp.sun_glow_col, 0.28), mul3(rp.sky_zenith, 0.35), w_u);
                                refl_col = mix3(refl_col, sky_r, 0.85);
                            }
                        }
                    }
                }
            }
            let inv_h_len2 = 1.0 / (refl_rd[0] * refl_rd[0] + refl_rd[2] * refl_rd[2]).max(1e-5);
            for &cx_c in &[-2.35_f32, 2.35] {
                let dx_c = cx_c - p[0];
                let dz_c = -2.15 - p[2];
                let tc = (dx_c * refl_rd[0] + dz_c * refl_rd[2]) * inv_h_len2;
                if tc > 0.0 && tc < 18.0 {
                    let cy_r = refl_rd[1] * tc;
                    if cy_r > 0.0 && cy_r < 2.85 {
                        let px_c = p[0] + refl_rd[0] * tc - cx_c;
                        let pz_c = p[2] + refl_rd[2] * tc + 2.15;
                        let dc2 = px_c * px_c + pz_c * pz_c;
                        if dc2 < 0.30 {
                            let col_m = fast_exp_neg(dc2 * 36.0) * smoothstep_f32(2.85, 0.15, cy_r);
                            let flame_m = if cy_r > 2.1 { 1.45 } else { 0.50 };
                            refl_col = add3(refl_col, mul3([0.88, 0.68, 0.34], col_m * flame_m * 0.56));
                        }
                    }
                }
            }
            let tr_d = ((rp.kart_pos[0] - p[0]) * refl_rd[0] + (rp.kart_pos[2] - p[2]) * refl_rd[2]) * inv_h_len2;
            if tr_d > 0.02 && tr_d < 4.5 {
                let y_d = refl_rd[1] * tr_d;
                if y_d > 0.02 && y_d < 1.72 {
                    let w_sil = if y_d < 0.32 {
                        0.055
                    } else if y_d < 0.96 {
                        let u_sk = ((0.96 - y_d) / 0.64).clamp(0.0, 1.0);
                        0.11 + u_sk * 0.36
                    } else if y_d < 1.40 {
                        0.11
                    } else {
                        0.09
                    };
                    let px_d = p[0] + refl_rd[0] * tr_d - rp.kart_pos[0];
                    let pz_d = p[2] + refl_rd[2] * tr_d - rp.kart_pos[2];
                    let d_p2 = px_d * px_d + pz_d * pz_d;
                    let w_lim = w_sil + 0.10;
                    if d_p2 < w_lim * w_lim {
                        let d_p = d_p2.sqrt();
                        let sil = smoothstep_f32(w_lim, w_sil * 0.30, d_p) * (1.0 - smoothstep_f32(0.4, 2.8, tr_d));
                        let dress_r = match rp.mood_id {
                            1 => [0.10, 0.22, 0.48],
                            2 => [0.48, 0.24, 0.28],
                            _ => [0.36, 0.032, 0.062],
                        };
                        let body_r = if y_d > 0.32 && y_d < 1.18 { dress_r } else { [0.46, 0.31, 0.24] };
                        refl_col = mix3(refl_col, body_r, sil * 0.90);
                    }
                }
            }
            refl_col = mul3(refl_col, (0.35 + 0.65 * ao_foot) * (0.62 + 0.38 * seam * grain));

            let base_lum = (0.28 + 0.78 * spot_pool) * (0.54 + 0.46 * rp.sun_col[0].min(1.5) * 0.62) * ao;
            let mut lit = mul3(floor_alb, base_lum);
            if ring_w > 0.01 {
                let fres_ring = (1.0 - (-rd[1]).clamp(0.0, 1.0)).powi(3);
                lit = add3(lit, mul3([0.45, 0.34, 0.14], ring_w * (0.14 + 0.28 * fres_ring)));
            }
            lit = add3(lit, mul3(rp.sun_glow_col, spot_pool * 0.055 * ao_foot * ao_skirt));
            for lt in lanterns {
                let dx = p[0] - lt.pos[0];
                let dz = p[2] - lt.pos[2];
                let d2 = dx * dx + lt.pos[1] * lt.pos[1] * 0.35 + dz * dz;
                if d2 < lt.radius * lt.radius {
                    let w_f = (1.0 - d2.sqrt() / lt.radius).max(0.0);
                    let sc = lt.intensity * w_f * w_f * 0.28;
                    lit = add3(lit, [
                        floor_alb[0] * lt.col[0] * sc,
                        floor_alb[1] * lt.col[1] * sc,
                        floor_alb[2] * lt.col[2] * sc,
                    ]);
                }
            }
            let stage_floor = mix3(lit, refl_col, fres * (0.48 + 0.32 * spot_pool));
            let fog_t = smoothstep_f32(9.0, 32.0, plane_t);
            // Class `5` keeps herringbone plank seams crisp (bypasses 16x16 coarse block skip)
            (mix3(stage_floor, mul3(rp.fog_col, 0.28), fog_t * 0.75), 5, plane_t)
        } else if wall_t > NEAR_CLIP && wall_t < 110.0 && wall_y < wall_top_y {
            // Grand Opera Back Wall: Gilded Dado, 3 Tall Twilight Conservatory Windows & Rich Velvet Curtains
            let wp = add3(ro, mul3(rd, wall_t));
            let wx = wp[0];
            let wy = wp[1].max(0.0);
            let spot_w = fast_exp_neg(((wx - rp.kart_pos[0]) * 0.32).powi(2) + ((wy - 2.3) * 0.42).powi(2));
            if wx.abs() >= 3.82 && wy <= 5.26 {
                let p1 = 0.5 + 0.5 * fast_sin(wx * 7.5 + (5.6 - wy) * 0.16);
                let p2 = 0.5 + 0.5 * fast_sin(wx * 15.2 - (5.6 - wy) * 0.11);
                let velvet_sheen = (p1 * 0.72 + p2 * 0.28).powi(2);
                let velvet = mix3([0.035, 0.004, 0.008], [0.34, 0.028, 0.052], velvet_sheen * 0.82 + 0.18 * spot_w);
                let bot_ao = 0.52 + 0.48 * smoothstep_f32(0.0, 0.72, wy);
                return (mul3(velvet, bot_ao), 5, wall_t);
            }
            let tex = fbm2(wx * 1.1 + 0.5, wy * 1.1 - 0.3);
            let (w_dark, w_mid, w_gold) = match rp.mood_id {
                1 => ([0.036, 0.048, 0.096], [0.076, 0.102, 0.172], [0.56, 0.46, 0.30]),
                2 => ([0.095, 0.082, 0.075], [0.205, 0.182, 0.160], [0.66, 0.54, 0.32]),
                _ => ([0.046, 0.030, 0.028], [0.102, 0.074, 0.062], [0.74, 0.56, 0.26]),
            };
            let mut wall_c = mul3(mix3(w_dark, w_mid, 0.45 + 0.55 * spot_w), 0.88 + 0.16 * tex);

            // 3 Tall Arched Twilight Conservatory Windows (`wx = -2.1, 0.0, +2.1`)
            let win_centers = [-2.1_f32, 0.0, 2.1];
            for &wcx in &win_centers {
                let dxw = (wx - wcx).abs();
                if dxw < 0.78 && wy > 1.28 {
                    let arch_h = 3.25 + (0.76 * 0.76 - dxw.min(0.76).powi(2)).max(0.0).sqrt() * 0.88;
                    if wy < arch_h {
                        let edge_d = (0.76 - dxw).min(arch_h - wy).min(wy - 1.28);
                        let mull_fw = (wall_t * 0.005).clamp(0.018, 0.048);
                        let mullion_x = smoothstep_f32(0.020, 0.020 + mull_fw, (dxw - 0.36).abs())
                            .min(smoothstep_f32(0.018, 0.018 + mull_fw, dxw));
                        let mullion_y = smoothstep_f32(
                            0.020,
                            0.020 + mull_fw,
                            ((wy - 1.28) * 1.15).fract().min(1.0 - ((wy - 1.28) * 1.15).fract()),
                        );
                        let win_h_u = ((wy - 1.28) / (arch_h - 1.28).max(0.2)).clamp(0.0, 1.0);
                        let top_sky = match rp.mood_id {
                            1 => [0.022, 0.050, 0.15],
                            2 => [0.09, 0.16, 0.32],
                            _ => [0.022, 0.032, 0.095],
                        };
                        let low_sky = match rp.mood_id {
                            1 => [0.14, 0.22, 0.42],
                            2 => [0.46, 0.36, 0.27],
                            _ => [0.22, 0.14, 0.12],
                        };
                        let mut pane_g = mix3(low_sky, top_sky, smoothstep_f32(0.0, 0.85, win_h_u));
                        let sky_bloom = fast_exp_neg(((wx - wcx) * 0.85).powi(2) + ((wy - 2.10) * 0.80).powi(2));
                        pane_g = add3(pane_g, mul3(rp.sun_glow_col, sky_bloom * 0.15));
                        let city_gl = fast_exp_neg(((wy - 1.46) * 5.2).powi(2))
                            * (0.5 + 0.5 * fast_sin(wx * 14.0 + 0.8) * fast_cos(wx * 23.0)).powi(3);
                        pane_g = add3(pane_g, mul3([1.0, 0.78, 0.42], city_gl * 0.22));
                        let cyp = 1.44 + 0.26 * (0.5 + 0.5 * fast_sin(wx * 3.8 + 1.2)) + 0.08 * fast_cos(wx * 8.4);
                        if wy < cyp {
                            let sil = smoothstep_f32(cyp + 0.06, cyp - 0.16, wy);
                            pane_g = mix3(pane_g, mul3(low_sky, 0.40), sil * 0.62);
                        }
                        let w_iron = mix3([0.09, 0.065, 0.05], w_gold, 0.28);
                        let frame_rim = 1.0 - smoothstep_f32(0.0, 0.075, edge_d);
                        let win_c = mix3(w_iron, pane_g, mullion_x * mullion_y);
                        wall_c = mix3(win_c, mul3(w_gold, 0.88), frame_rim);
                    }
                }
            }
            // Warm diagonal opera conservatory skylight shafts grazing wall & wainscot
            let shaft = fast_exp_neg(((wx + wy * 0.38 - 1.2) * 0.52).powi(2)) * 0.60
                + fast_exp_neg(((wx + wy * 0.38 + 0.9) * 0.52).powi(2)) * 0.46;
            wall_c = add3(wall_c, mul3(rp.sun_glow_col, shaft * 0.070 * smoothstep_f32(0.8, 3.6, wy)));
            // Fluted Classical Gilded Pilasters between Arches (`wx = +/-1.05, +/-3.15`) + Capital & Base Bands
            let pil_d = (wx.abs() - 1.05).abs().min((wx.abs() - 3.15).abs());
            if pil_d < 0.24 && wy > 1.25 && wy < 5.28 {
                let flute = 0.5 + 0.5 * fast_cos(wx * 28.0);
                let bev = smoothstep_f32(0.24, 0.16, pil_d);
                let cap_w = smoothstep_f32(4.92, 5.10, wy) + (1.0 - smoothstep_f32(1.30, 1.44, wy));
                let pil_c = mix3(mul3(w_mid, 0.88 + 0.24 * flute), mul3(w_gold, 0.86), cap_w.clamp(0.0, 1.0) * 0.62);
                wall_c = mix3(wall_c, pil_c, bev * 0.80);
            }
            // Paneled Wainscoting Dado (`wy < 1.28`)
            if wy < 1.28 {
                let rail = 1.0 - smoothstep_f32(0.0, 0.05, (wy - 1.24).abs());
                let panel_x = ((wx * 0.85).fract() - 0.5).abs();
                let panel_bev = smoothstep_f32(0.36, 0.43, panel_x) * smoothstep_f32(0.24, 0.32, wy) * smoothstep_f32(1.16, 1.08, wy);
                wall_c = mix3(w_dark, mul3(w_dark, 0.68), panel_bev * 0.52);
                wall_c = mix3(wall_c, mul3(w_gold, 0.82), rail * 0.70);
            }
            // Plush Multi-Pleated Crimson Velvet Opera Stage Curtains (`|wx| > 3.62`, zero rail bleed-through)
            if wx.abs() > 3.62 {
                let cur_w = smoothstep_f32(3.62, 3.82, wx.abs());
                let p1 = 0.5 + 0.5 * fast_sin(wx * 7.5 + (5.6 - wy) * 0.16);
                let p2 = 0.5 + 0.5 * fast_sin(wx * 15.2 - (5.6 - wy) * 0.11);
                let velvet_sheen = (p1 * 0.72 + p2 * 0.28).powi(2);
                let velvet = mix3([0.035, 0.004, 0.008], [0.34, 0.028, 0.052], velvet_sheen * 0.82 + 0.18 * spot_w);
                wall_c = mix3(wall_c, velvet, cur_w);
            }
            if wy > 5.26 {
                let c_t = smoothstep_f32(5.26, 5.38, wy);
                wall_c = mix3(wall_c, mul3(w_gold, 0.88), c_t * 0.72);
            }
            let bot_ao = 0.52 + 0.48 * smoothstep_f32(0.0, 0.72, wy);
            wall_c = mul3(wall_c, bot_ao);
            (wall_c, 5, wall_t)
        } else {
            let sky_up = mix3(mul3(rp.sky_zenith, 0.45), mul3(rp.sun_glow_col, 0.34), (1.0 - rd[1].abs()).clamp(0.0, 1.0));
            (sky_up, 0, FAR_VIEW_DIST)
        }
}

#[inline]
fn shade_env_sanctuary(
    ro: [f32; 3],
    rd: [f32; 3],
    rp: &RenderParams,
    lanterns: &[LanternLight],
    plane_t: f32,
) -> ([f32; 3], u16, f32) {
    let t_time = rp.time;
        // Scene 3: Warm Cedar & Shoji Tea Pavilion overlooking Shimmering Twilight Garden Pond
        if plane_t > NEAR_CLIP && plane_t < 140.0 {
            let p = add3(ro, mul3(rd, plane_t));
            if p[2] > -4.60 && p[0].abs() < 6.6 {
                // Oiled walnut-cedar veranda planks with crisp beveled edge rail
                let pz_plank = p[2] * (1.0 / 0.34);
                let plank_idx = pz_plank.floor();
                let seam_v = pz_plank.fract().abs();
                let groove = smoothstep_f32(0.0, 0.025, seam_v.min(1.0 - seam_v));
                let grain = noise2(p[0] * 2.8 + plank_idx * 3.1, p[2] * 22.0);
                let edge_beam = smoothstep_f32(-4.38, -4.44, p[2]);
                let deck_c = mix3([0.085, 0.050, 0.028], [0.18, 0.105, 0.056], grain);
                let planked = mix3(mix3([0.025, 0.015, 0.01], deck_c, groove), [0.06, 0.035, 0.02], edge_beam * 0.7);
                let r_tbl2 = (p[0] - 0.24).powi(2) + (p[2] - 0.18).powi(2);
                let ao_tbl = if r_tbl2 <= 5.76 {
                    0.35
                } else if r_tbl2 >= 17.64 {
                    1.0
                } else {
                    0.35 + 0.65 * smoothstep_f32(2.4, 4.2, r_tbl2.sqrt())
                };
                let mut lit = mul3(planked, (0.38 + 0.42 * rp.sun_col[0].min(1.5)) * ao_tbl);
                for lt in lanterns {
                    let dx = p[0] - lt.pos[0];
                    let dz = p[2] - lt.pos[2];
                    let d2 = dx * dx + dz * dz + 1.2;
                    let r_m = lt.radius * 0.95;
                    if d2 < r_m * r_m {
                        let w_f = 1.0 - d2.sqrt() / r_m;
                        lit = add3(lit, mul3(lt.col, w_f * w_f * lt.intensity * 0.16));
                    }
                }
                (lit, 4, plane_t)
            } else {
                // Shimmering twilight lake with anisotropic wind ripples & tall vertical stone-lantern reflections
                let rip_a = fast_sin(p[0] * 2.2 + p[2] * 0.7 + t_time * 1.45);
                let rip_b = fast_cos(p[0] * 4.8 - p[2] * 2.9 - t_time * 1.05);
                let rip = 0.5 + 0.3 * rip_a + 0.2 * rip_b;
                let ndv = (-rd[1]).clamp(0.04, 1.0);
                let fres_w = 0.08 + 0.72 * (1.0 - ndv).powi(3);
                let pond_base = mix3(mul3(rp.water_deep, 0.52), [0.055, 0.11, 0.16], rip);
                let sky_refl = mix3(rp.sky_horizon, rp.sky_zenith, 0.45);
                let mut pond_lit = mix3(pond_base, sky_refl, fres_w * 0.36);
                for &lx in &[-3.35_f32, 3.45] {
                    let dx = (p[0] - lx) + (rip_a * 0.16);
                    let dz = p[2] + 4.35;
                    let horiz_band = fast_exp_neg(dx * dx * 6.5);
                    let dist_w = (1.0 / (1.0 + dz.abs() * 0.12)).clamp(0.1, 1.0);
                    let sparkle = 0.65 + 0.55 * (rip_a * rip_b).max(0.0);
                    pond_lit = add3(pond_lit, mul3([1.0, 0.76, 0.36], horiz_band * dist_w * sparkle * 0.52));
                }
                let fog_t = smoothstep_f32(16.0, 92.0, plane_t);
                let pond_mist = mix3([0.042, 0.062, 0.088], rp.fog_col, 0.22);
                (mix3(pond_lit, pond_mist, fog_t * 0.85), 1, plane_t)
            }
        } else {
            // 3-depth misty Japanese ink-wash lake mountains + warm cedar/shoji lattice pavilion wings
            let abs_x_dir = rd[0].abs();
            let mut bg = mix3([0.10, 0.14, 0.20], mul3(rp.sky_zenith, 0.56), (rd[1] * 2.2).clamp(0.0, 1.0));
            if rd[1] < 0.275 {
                let az = fast_atan2(rd[2], rd[0]);
                // Far misty mountain peak ridge
                let far_m = 0.16 + 0.065 * fast_sin(az * 3.2 + 1.1) + 0.025 * fast_cos(az * 7.0);
                if rd[1] < far_m + 0.02 {
                    let cov = smoothstep_f32(far_m + 0.02, far_m - 0.015, rd[1]);
                    bg = mix3(bg, [0.09, 0.13, 0.16], cov * 0.75);
                }
                if rd[1] < 0.165 {
                    // Closer forested garden hill ridge
                    let near_m = 0.085 + 0.042 * fast_sin(az * 5.8 - 0.4) + 0.015 * noise2(az * 8.0, 1.2);
                    if rd[1] < near_m + 0.015 {
                        let cov = smoothstep_f32(near_m + 0.015, near_m - 0.010, rd[1]);
                        bg = mix3(bg, [0.055, 0.085, 0.085], cov * 0.88);
                    }
                }
            }
            // Warm backlit Shoji cedar-lattice kumiko screens flanking veranda sides (`abs(rd[0]) > 0.64`)
            if abs_x_dir > 0.64 && rd[1] > -0.04 && rd[1] < 0.48 {
                let shoji_w = smoothstep_f32(0.64, 0.72, abs_x_dir) * smoothstep_f32(0.48, 0.40, rd[1]);
                let gx = fast_sin(rd[0] * 26.0).abs();
                let gy = fast_sin(rd[1] * 30.0).abs();
                let stile = smoothstep_f32(0.64, 0.665, abs_x_dir) * (1.0 - smoothstep_f32(0.665, 0.69, abs_x_dir));
                let lattice = smoothstep_f32(0.12, 0.26, gx.min(gy));
                let glow_c = 0.86 + 0.18 * fast_sin(rd[1] * 3.2) + 0.10 * fast_cos(rd[0] * 4.0);
                let paper = mix3([0.070, 0.040, 0.022], [0.62 * glow_c, 0.44 * glow_c, 0.24 * glow_c], lattice * (1.0 - stile * 0.88));
                bg = mix3(bg, paper, shoji_w * 0.90);
            }
            (bg, 0, FAR_VIEW_DIST)
        }
}


#[inline]
pub(crate) fn shade_pure_sky_pixel(
    cam: &CameraFrame,
    px: usize,
    py: usize,
    rp: &RenderParams,
    caches: &RenderCaches<'_>,
) -> ([f32; 4], u16, f32) {
    let rd = cam.ray_dir_px(px, py);
    let (hdr_rgb, sky_has_star) = eval_sky_core(rd, None, rp, caches.cloud_lut, true);
    let sun_align = dot3(rd, rp.sun_dir).max(0.0);
    let s2 = sun_align * sun_align;
    let s4 = s2 * s2;
    let s12 = s4 * s4 * s4;
    let hz_mist = smoothstep_f32(0.075, 0.0, rd[1].max(0.0)) * 0.44;
    let shaft = s12 * rp.mist_shafts * 0.45;
    let fogged = add3(mix3(hdr_rgb, rp.fog_col, hz_mist), mul3(rp.sun_glow_col, shaft));
    let z_cam = (FAR_VIEW_DIST * dot3(rd, cam.fwd)).max(NEAR_CLIP);
    let f_len = 0.042_f32;
    let coc = ((z_cam - rp.focal_dist) / z_cam)
        * (f_len * f_len / (rp.aperture_fstop * 0.036 * (rp.focal_dist - f_len).max(0.1)));
    let signed_coc = (coc * 95.0 * rp.dof_strength).clamp(-1.0, 1.0);
    let cls = if sky_has_star { 5 } else { 0 };
    ([fogged[0], fogged[1], fogged[2], signed_coc], cls, FAR_VIEW_DIST)
}

struct EllipHitResolved {
    t: f32,
    n: [f32; 3],
    alb: [f32; 3],
    rough: f32,
    metal: f32,
    sss: f32,
    emit: f32,
    curv: f32,
    seam: f32,
    mat: u8,
    skip_grp: u16,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn resolve_ellip_hit(
    ro: [f32; 3],
    rd: [f32; 3],
    tile_idx: usize,
    grid: &TileGrid,
    soa: &EllipsoidSoA,
    rp: &RenderParams,
    best_e_id: usize,
    best_e_t: f32,
    best_t: f32,
) -> Option<EllipHitResolved> {
    let best_group = soa.blend_group[best_e_id];
    let smin_steps = if best_group == 0 || best_e_t >= 42.0 {
        0
    } else if best_e_t < 15.0 {
        4
    } else {
        2
    };
    let ec = grid.ellip_counts[tile_idx] as usize;
    let e_base = tile_idx * MAX_TILE_ELLIPS;
    let mut mc = 0usize;
    let mut members: [usize; 12] = [0; 12];
    if smin_steps > 0 {
        let p_hit = add3(ro, mul3(rd, best_e_t));
        let max_k = unsafe { *soa.blend_k.get_unchecked(best_e_id) };
        for k in 0..ec {
            let ei = unsafe { *grid.ellip_ids.get_unchecked(e_base + k) as usize };
            if unsafe { *soa.blend_group.get_unchecked(ei) } == best_group {
                let (cx, cy, cz, br_e) = unsafe {
                    (
                        *soa.cx.get_unchecked(ei),
                        *soa.cy.get_unchecked(ei),
                        *soa.cz.get_unchecked(ei),
                        *soa.bound_r.get_unchecked(ei),
                    )
                };
                let dx = p_hit[0] - cx;
                let dy = p_hit[1] - cy;
                let dz = p_hit[2] - cz;
                let br = br_e + max_k * 1.25;
                if dx * dx + dy * dy + dz * dz < br * br && mc < 12 {
                    members[mc] = ei;
                    mc += 1;
                }
            }
        }
    }
    if mc <= 1 {
        let p = add3(ro, mul3(rd, best_e_t));
        let q = soa.transform_dir(best_e_id, sub3(p, [soa.cx[best_e_id], soa.cy[best_e_id], soa.cz[best_e_id]]));
        let mat = soa.mat_id[best_e_id];
        return Some(EllipHitResolved {
            t: best_e_t,
            n: soa.transform_normal(best_e_id, q),
            alb: [soa.col_r[best_e_id], soa.col_g[best_e_id], soa.col_b[best_e_id]],
            rough: soa.rough[best_e_id],
            metal: soa.metal[best_e_id],
            sss: soa.sss[best_e_id],
            emit: soa.emissive[best_e_id],
            curv: soa.min_inv_r[best_e_id] * 0.42,
            seam: 0.0,
            mat,
            skip_grp: if mat == MaterialKind::GlassCanopy as u8 { best_group } else { 0 },
        });
    }
    let mut t_march = (best_e_t - soa.blend_k[best_e_id] * 0.42).max(NEAR_CLIP);
    let t_limit = (best_e_t + soa.bound_r[best_e_id] * 1.2).min(best_t);
    for _ in 0..smin_steps {
        let p = add3(ro, mul3(rd, t_march));
        let mut d_acc = soa.sd_only(members[0], p);
        for mi in 1..mc {
            let ei = members[mi];
            let di = soa.sd_only(ei, p);
            let (db, _) = smin_hyperfocal_fast(d_acc, di, soa.blend_k[ei], rp.smin_scale);
            d_acc = db;
        }
        if d_acc < 0.0025 {
            break;
        }
        t_march += d_acc * 0.92;
        if t_march > t_limit {
            break;
        }
    }
    let final_t = t_march.min(best_e_t);
    if final_t < NEAR_CLIP || final_t >= best_t {
        return None;
    }
    let p = add3(ro, mul3(rd, final_t));
    let tau = (soa.blend_k[best_e_id] * 0.16).max(0.025);
    let inv_tau = 1.0 / tau;
    let mut d_min = 1e9_f32;
    let mut ds = [0.0_f32; 12];
    let mut ns = [[0.0_f32; 3]; 12];
    for mi in 0..mc {
        let (di, ni) = soa.sd_and_normal(members[mi], p);
        ds[mi] = di;
        ns[mi] = ni;
        if di < d_min {
            d_min = di;
        }
    }
    let mut w_sum = 0.0_f32;
    let mut max_w = 0.0_f32;
    let mut n_acc = [0.0_f32; 3];
    let mut c_acc = [0.0_f32; 3];
    let mut r_acc = 0.0_f32;
    let mut m_acc = 0.0_f32;
    let mut s_acc = 0.0_f32;
    let mut e_acc = 0.0_f32;
    let mut cv_acc = 0.0_f32;
    for mi in 0..mc {
        let ei = members[mi];
        let w = fast_exp_neg((ds[mi] - d_min).max(0.0) * inv_tau);
        w_sum += w;
        if w > max_w {
            max_w = w;
        }
        n_acc = add3(n_acc, mul3(ns[mi], w));
        unsafe {
            c_acc[0] += *soa.col_r.get_unchecked(ei) * w;
            c_acc[1] += *soa.col_g.get_unchecked(ei) * w;
            c_acc[2] += *soa.col_b.get_unchecked(ei) * w;
            r_acc += *soa.rough.get_unchecked(ei) * w;
            m_acc += *soa.metal.get_unchecked(ei) * w;
            s_acc += *soa.sss.get_unchecked(ei) * w;
            e_acc += *soa.emissive.get_unchecked(ei) * w;
            cv_acc += *soa.min_inv_r.get_unchecked(ei) * 0.42 * w;
        }
    }
    let inv_w = 1.0 / w_sum.max(1e-6);
    let mat = soa.mat_id[best_e_id];
    let dom = (max_w * inv_w).clamp(0.0, 1.0);
    Some(EllipHitResolved {
        t: final_t,
        n: norm3(n_acc),
        alb: mul3(c_acc, inv_w),
        rough: r_acc * inv_w,
        metal: m_acc * inv_w,
        sss: s_acc * inv_w,
        emit: e_acc * inv_w,
        curv: cv_acc * inv_w,
        seam: ((1.0 - dom) * 2.2).clamp(0.0, 1.0),
        mat,
        skip_grp: if mat == MaterialKind::GlassCanopy as u8 { best_group } else { 0 },
    })
}

#[inline]
pub(crate) fn shade_pixel_ext(
    cam: &CameraFrame,
    px: usize,
    py: usize,
    tx: usize,
    ty: usize,
    grid: &TileGrid,
    soa: &EllipsoidSoA,
    track: &TrackSpline,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    caches: &RenderCaches<'_>,
    skip_ellips: bool,
    skip_track: bool,
    skip_vol: bool,
) -> ([f32; 4], u16, f32) {
    let rd = cam.ray_dir_px(px, py);
    let ro = cam.eye;
    if rp.showcase_env != 0 {
        let (hdr, cls, depth_z) = shade_showcase_env_pixel(cam, ro, rd, rp, lanterns, caches);
        if skip_ellips {
            return (hdr, cls, depth_z);
        }
        let tile_idx = ty * grid.tiles_x + tx;
        let ec = unsafe { *grid.ellip_counts.get_unchecked(tile_idx) as usize };
        if ec > 0 {
            let e_base = tile_idx * MAX_TILE_ELLIPS;
            let has_etmin = grid.ellip_cam_tmin.len() == soa.count;
            let mut best_e_t = depth_z;
            let mut best_e_id = usize::MAX;
            for k in 0..ec {
                let ei = unsafe { *grid.ellip_ids.get_unchecked(e_base + k) as usize };
                if has_etmin && unsafe { *grid.ellip_cam_tmin.get_unchecked(ei) } > best_e_t {
                    break;
                }
                let (rel, br, rel2, o, cam_c) = unsafe {
                    (
                        *grid.ellip_cam_rel.get_unchecked(ei),
                        *soa.bound_r.get_unchecked(ei),
                        *grid.ellip_cam_rel2.get_unchecked(ei),
                        *grid.ellip_cam_o.get_unchecked(ei),
                        *grid.ellip_cam_c.get_unchecked(ei),
                    )
                };
                let tc_proj = dot3(rel, rd);
                if tc_proj - br > best_e_t || tc_proj + br < NEAR_CLIP {
                    continue;
                }
                let r_pad = br + 0.04;
                if rel2 - tc_proj * tc_proj > r_pad * r_pad {
                    continue;
                }
                if let Some((t0, _t1)) = soa.ray_interval_pre(ei, o, cam_c, rd) {
                    let t_hit = t0.max(NEAR_CLIP);
                    if t_hit < best_e_t {
                        best_e_t = t_hit;
                        best_e_id = ei;
                    }
                }
            }
            if best_e_id != usize::MAX {
                if let Some(eh) = resolve_ellip_hit(ro, rd, tile_idx, grid, soa, rp, best_e_id, best_e_t, depth_z) {
                    let p_hit = add3(ro, mul3(rd, eh.t));
                    let view_dir = mul3(rd, -1.0);
                    let lit = eval_hyperfocal_pbr_with_lut(
                        p_hit, eh.n, view_dir, eh.alb, eh.rough, eh.metal, eh.sss, eh.emit, eh.curv, eh.seam,
                        eh.mat, eh.t, rp, soa, grid, lanterns, eh.skip_grp, caches.asinh_tbl,
                    );
                    let z_cam = (eh.t * dot3(rd, cam.fwd)).max(NEAR_CLIP);
                    let signed_coc = hf_z_to_coc_f32(z_cam, rp.focal_dist, rp.aperture_fstop, rp.dof_strength);
                    let e_cls = if eh.seam > 0.18 { u16::MAX } else { 100 + (best_e_id as u16) };
                    return ([lit[0], lit[1], lit[2], signed_coc], e_cls, eh.t);
                }
            }
        }
        return (hdr, cls, depth_z);
    }
    let tile_idx = ty * grid.tiles_x + tx;

    let mut best_t = FAR_VIEW_DIST + 100.0;
    let mut hit_kind = 0u8;
    let mut hit_n = [0.0_f32, 1.0, 0.0];
    let mut hit_alb = [0.8_f32, 0.8, 0.8];
    let mut hit_rough = 0.5_f32;
    let mut hit_metal = 0.0_f32;
    let mut hit_sss = 0.0_f32;
    let mut hit_emit = 0.0_f32;
    let mut hit_curv = 0.2_f32;
    let mut hit_seam = 0.0_f32;
    let mut hit_mat = 0u8;
    let mut hit_skip_grp = 0u16;
    let mut track_meta = (0.5_f32, 0.0_f32, false);
    let mut track_is_emissive = false;

    if !skip_track {
        let tc = unsafe { *grid.track_counts.get_unchecked(tile_idx) as usize };
        if tc > 0 {
            let t_base = tile_idx * MAX_TILE_TRACK;
            let use_frame_pre = grid.track_cam_pre.len() == track.segs.len();
            let has_tmin = grid.track_cam_tmin.len() == track.segs.len();
            for k in 0..tc {
                let si = unsafe { *grid.track_ids.get_unchecked(t_base + k) as usize };
                if has_tmin && unsafe { *grid.track_cam_tmin.get_unchecked(si) } > best_t {
                    break;
                }
                let hit = if use_frame_pre {
                    intersect_track_segment_frame(&track.segs, &grid.track_cam_pre, si, rd, best_t)
                } else {
                    intersect_track_segment_pre(&track.segs, si, ro, rd, best_t)
                };
                if let Some((t, tn, across, along, is_curb)) = hit {
                    if t >= NEAR_CLIP && t < best_t {
                        best_t = t;
                        hit_kind = 2;
                        hit_n = tn;
                        track_meta = (across, (si as f32 + along) / (TRACK_NODES as f32), is_curb);
                    }
                }
            }
        }
    }

    let mut best_e_t = best_t;
    let mut best_e_id = usize::MAX;

    if !skip_ellips {
        let ec = unsafe { *grid.ellip_counts.get_unchecked(tile_idx) as usize };
        let e_base = tile_idx * MAX_TILE_ELLIPS;
        let has_etmin = grid.ellip_cam_tmin.len() == soa.count;
        for k in 0..ec {
            let ei = unsafe { *grid.ellip_ids.get_unchecked(e_base + k) as usize };
            if has_etmin && unsafe { *grid.ellip_cam_tmin.get_unchecked(ei) } > best_e_t {
                break;
            }
            let (rel, br, rel2, o, cam_c) = unsafe {
                (
                    *grid.ellip_cam_rel.get_unchecked(ei),
                    *soa.bound_r.get_unchecked(ei),
                    *grid.ellip_cam_rel2.get_unchecked(ei),
                    *grid.ellip_cam_o.get_unchecked(ei),
                    *grid.ellip_cam_c.get_unchecked(ei),
                )
            };
            let tc_proj = dot3(rel, rd);
            if tc_proj - br > best_e_t {
                continue;
            }
            if tc_proj + br < NEAR_CLIP {
                continue;
            }
            let r_pad = br + 0.04;
            if rel2 - tc_proj * tc_proj > r_pad * r_pad {
                continue;
            }
            if let Some((t0, _t1)) = soa.ray_interval_pre(ei, o, cam_c, rd) {
                let t_hit = t0.max(NEAR_CLIP);
                if t_hit < best_e_t {
                    best_e_t = t_hit;
                    best_e_id = ei;
                }
            }
        }
    }

    if best_e_id != usize::MAX && best_e_t < best_t {
        if let Some(eh) = resolve_ellip_hit(ro, rd, tile_idx, grid, soa, rp, best_e_id, best_e_t, best_t) {
            best_t = eh.t;
            hit_kind = 3;
            hit_n = eh.n;
            hit_alb = eh.alb;
            hit_rough = eh.rough;
            hit_metal = eh.metal;
            hit_sss = eh.sss;
            hit_emit = eh.emit;
            hit_curv = eh.curv;
            hit_seam = eh.seam;
            hit_mat = eh.mat;
            hit_skip_grp = eh.skip_grp;
        }
    }

    // Lagoon water plane (`y = 0.0`) — check BEFORE distant terrain so water pixels skip terrain march
    let water_t = if rd[1] < -1e-4 && ro[1] > 0.0 {
        -ro[1] / rd[1]
    } else {
        1e9
    };
    if water_t > NEAR_CLIP && water_t < best_t && water_t < FAR_VIEW_DIST {
        best_t = water_t;
        hit_kind = 1;
    }

    // Distant Coastal Mountain Range (full 4,800u 3-ring horizon vista + true 3D coastal shoreline)
    let mut dist_terr: Option<(f32, [f32; 3])> = None;
    let mut az_cache: Option<f32> = None;
    if hit_kind == 0 || (hit_kind == 1 && best_t > 255.0) {
        if let Some((tt, tc_col)) = eval_distant_terrain_cached(
            ro,
            rd,
            best_t,
            rp,
            caches.terr_lut,
            caches.h_prof,
            caches.cam_horizon,
            &mut az_cache,
            17,
            cam.eye_r_xz,
        ) {
            best_t = tt;
            hit_kind = 0;
            dist_terr = Some((tt, tc_col));
        }
    }

    let view_dir = mul3(rd, -1.0);
    let mut sky_has_star = false;
    let mut hdr_rgb = if hit_kind == 0 {
        if let Some((_tt, terr_col)) = dist_terr {
            terr_col
        } else {
            let (sc, st) = eval_sky_core(rd, az_cache, rp, caches.cloud_lut, true);
            sky_has_star = st;
            sc
        }
    } else {
        [0.0; 3]
    };
    let mut depth_z = if dist_terr.is_some() { best_t } else { FAR_VIEW_DIST };

    if hit_kind == 1 {
        depth_z = best_t;
        hdr_rgb = shade_water_surface(ro, rd, best_t, view_dir, rp, soa, grid, lanterns, caches);
    } else if hit_kind == 2 {
        depth_z = best_t;
        let (t_col, t_emis) = shade_track_surface(ro, rd, best_t, hit_n, track_meta, view_dir, rp, soa, grid, lanterns);
        hdr_rgb = t_col;
        track_is_emissive = t_emis;
    } else if hit_kind == 3 {
        depth_z = best_t;
        let p = add3(ro, mul3(rd, best_t));
        let mut surf_n = hit_n;
        let mut surf_r = hit_rough;
        if best_t < 14.0 && hit_mat != MaterialKind::GlassCanopy as u8 {
            let (macro_w, _, _) = hf_fullview_cascade_f32(best_t, NEAR_CLIP, FAR_VIEW_DIST, rp.ecc, rp.focus);
            let mg = hf_macro_relief_f32(p, best_t, NEAR_CLIP) * macro_w;
            let amp = if hit_mat == MaterialKind::HairAniso as u8 { 0.012 } else { 0.018 };
            surf_n = norm3([surf_n[0] + mg * amp, surf_n[1], surf_n[2] - mg * amp * 0.8]);
            surf_r = (surf_r + mg * 0.022).clamp(0.05, 0.96);
        }
        hdr_rgb = eval_hyperfocal_pbr_with_lut(
            p,
            surf_n,
            view_dir,
            hit_alb,
            surf_r,
            hit_metal,
            hit_sss,
            hit_emit,
            hit_curv,
            hit_seam,
            hit_mat,
            best_t,
            rp,
            soa,
            grid,
            lanterns,
            hit_skip_grp,
            caches.asinh_tbl,
        );
    }

    let mut vol_touched = false;
    if !skip_vol && (grid.plume_mask[tile_idx] != 0 || grid.mote_mask[tile_idx] != 0) {
        let jitter = (((px.wrapping_mul(374761393) ^ py.wrapping_mul(668265263)) & 15) as f32) * (1.0 / 16.0) - 0.5;
        let (v_emit, v_trans) =
            eval_volumetric_exhaust_and_motes(ro, rd, depth_z, tile_idx, jitter, grid, rp);
        let v_sum = v_emit[0] + v_emit[1] + v_emit[2];
        if v_trans < 0.999 || v_sum > 1e-4 {
            hdr_rgb = add3(mul3(hdr_rgb, v_trans), v_emit);
            if v_sum > 0.035 || v_trans < 0.92 {
                vol_touched = true;
            }
        }
    }

    // Full-view-distance height-stratified hyper-focal aerial perspective (`NEAR_CLIP..FAR_VIEW_DIST`)
    let sun_align = dot3(rd, rp.sun_dir).max(0.0);
    let s2 = sun_align * sun_align;
    let s4 = s2 * s2;
    let s12 = s4 * s4 * s4;
    let fogged = if hit_kind != 0 || dist_terr.is_some() {
        let fog_dist = hf_clip_guard_f32(depth_z, NEAR_CLIP, FAR_VIEW_DIST, rp.focus);
        let hit_y = (ro[1] + rd[1] * depth_z).max(0.0);
        let (mist_t, aerial_t) = hf_aerial_perspective_fast_f32(
            fog_dist,
            hit_y,
            rp.fog_density,
            rp.ecc,
            rp.focus,
            caches.inv_asinh_far,
        );
        let aerial_col = mix3(rp.fog_col, rp.sky_zenith, 0.40);
        let shaft = s12 * rp.mist_shafts * (1.0 - fast_exp_neg(fog_dist * 0.008));
        let col = mix3(mix3(hdr_rgb, aerial_col, aerial_t), rp.fog_col, mist_t);
        add3(col, mul3(rp.sun_glow_col, shaft))
    } else {
        let hz_mist = smoothstep_f32(0.075, 0.0, rd[1].max(0.0)) * 0.44;
        let shaft = s12 * rp.mist_shafts * 0.45;
        add3(mix3(hdr_rgb, rp.fog_col, hz_mist), mul3(rp.sun_glow_col, shaft))
    };

    let z_cam = (depth_z * dot3(rd, cam.fwd)).max(NEAR_CLIP);
    let f_len = 0.042_f32;
    let coc = ((z_cam - rp.focal_dist) / z_cam)
        * (f_len * f_len / (rp.aperture_fstop * 0.036 * (rp.focal_dist - f_len).max(0.1)));
    let signed_coc = (coc * 95.0 * rp.dof_strength).clamp(-1.0, 1.0);
    let cls: u16 = if vol_touched {
        8
    } else if hit_kind == 3 {
        if hit_seam > 0.18 || best_e_id == usize::MAX {
            u16::MAX
        } else {
            100 + (best_e_id as u16)
        }
    } else if hit_kind == 2 {
        if track_is_emissive { 7 } else { 6 }
    } else if hit_kind == 1 {
        if best_t >= 42.0 { 2 } else { 4 }
    } else if dist_terr.is_some() {
        1
    } else if sky_has_star {
        5
    } else {
        0
    };

    ([fogged[0], fogged[1], fogged[2], signed_coc], cls, depth_z)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn shade_water_surface(
    ro: [f32; 3],
    rd: [f32; 3],
    best_t: f32,
    view_dir: [f32; 3],
    rp: &RenderParams,
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    lanterns: &[LanternLight],
    caches: &RenderCaches<'_>,
) -> [f32; 3] {
    let p = add3(ro, mul3(rd, best_t));
    let t = rp.time;
    let r_aa_amp = 1.0 / (1.0 + best_t * 0.032 + best_t * best_t * 0.00055);
    let wave_fade = smoothstep_f32(110.0, 74.0, best_t);
    let (wn, refl_dir) = if wave_fade <= 0.001 {
        ([0.0, 1.0, 0.0], [rd[0], -rd[1], rd[2]])
    } else {
        let mut nx = 0.024 * fast_cos(p[0] * 0.34 + t * 1.15) + 0.015 * fast_sin(p[2] * 0.58 - t * 0.92);
        let mut nz = 0.024 * fast_sin(p[2] * 0.32 + t * 1.02) + 0.015 * fast_cos(p[0] * 0.54 + t * 1.08);
        let w_amp = r_aa_amp * wave_fade;
        if w_amp >= 0.14 {
            nx += 0.010 * fast_cos((p[0] + p[2]) * 0.85 + t * 1.65);
            nz += 0.010 * fast_sin((p[0] - p[2]) * 0.82 - t * 1.55);
        }
        let n = norm3([nx * w_amp, 1.0, nz * w_amp]);
        let rd_dot = 2.0 * dot3(rd, n);
        (n, sub3(rd, mul3(n, rd_dot)))
    };
    let f1 = (1.0 - dot3(view_dir, wn).max(0.0)).clamp(0.0, 1.0);
    let fres = 0.03 + 0.62 * (f1 * f1 * f1 * f1);
    let refl_az = fast_atan2(refl_dir[2], refl_dir[0]);
    let mut refl_col = eval_sky_refl_lut(refl_dir, refl_az, rp, caches.cloud_lut);
    if refl_dir[1] > -0.02 && refl_dir[1] < 0.34 {
        let (rs, rd_dist, r_peak_h) = if let Some(ch) = caches.cam_horizon {
            let (b0, b1, bf) = CameraHorizonCache::bin_idx_az(refl_az);
            (
                ch.refl_slope[b0] + (ch.refl_slope[b1] - ch.refl_slope[b0]) * bf,
                ch.refl_dist[b0] + (ch.refl_dist[b1] - ch.refl_dist[b0]) * bf,
                ch.refl_peak_h[b0] + (ch.refl_peak_h[b1] - ch.refl_peak_h[b0]) * bf,
            )
        } else {
            let prof = caches.h_prof;
            let (b0, b1, bf) = horizon_bin_idx_az(refl_az);
            (
                prof.refl_slope[b0] + (prof.refl_slope[b1] - prof.refl_slope[b0]) * bf,
                prof.refl_dist[b0] + (prof.refl_dist[b1] - prof.refl_dist[b0]) * bf,
                prof.refl_peak_h[b0] + (prof.refl_peak_h[b1] - prof.refl_peak_h[b0]) * bf,
            )
        };
        if rs > 0.006 && refl_dir[1] < rs + 0.024 {
            let m_cov = smoothstep_f32(rs + 0.024, rs - 0.022, refl_dir[1]);
            let elev_frac = (refl_dir[1] / rs.max(0.01)).clamp(0.0, 1.0);
            let snow_w = smoothstep_f32(115.0, 240.0, r_peak_h) * smoothstep_f32(0.45, 0.92, elev_frac);
            let m_alb = mix3(mix3([0.16, 0.30, 0.20], [0.40, 0.42, 0.44], elev_frac), [0.84, 0.88, 0.94], snow_w * 0.72);
            let m_lit = mix3(mul3(rp.water_deep, 0.56), rp.sky_zenith, 0.54);
            let m_base = [
                m_alb[0] * (rp.sun_col[0] * 0.28 + m_lit[0] * 0.58),
                m_alb[1] * (rp.sun_col[1] * 0.28 + m_lit[1] * 0.58),
                m_alb[2] * (rp.sun_col[2] * 0.28 + m_lit[2] * 0.58),
            ];
            let (r_mist, r_aer) = hf_aerial_perspective_fast_f32(
                rd_dist, r_peak_h * elev_frac, rp.fog_density, rp.ecc, rp.focus, caches.inv_asinh_far,
            );
            let aerial_col = mix3(rp.fog_col, rp.sky_zenith, 0.40);
            let m_refl = mix3(mix3(m_base, aerial_col, r_aer), rp.fog_col, r_mist);
            refl_col = mix3(refl_col, m_refl, m_cov);
        }
    }
    let r_dist2 = p[0] * p[0] + p[2] * p[2];
    let depth_fac = if r_dist2 >= 215.0 * 215.0 { 1.0 } else { smoothstep_f32(28.0, 215.0, r_dist2.sqrt()) };
    let mut water_base = mix3(rp.water_shallow, rp.water_deep, depth_fac);
    if depth_fac < 0.55 && best_t < 82.0 {
        let shoal_fade = smoothstep_f32(82.0, 56.0, best_t);
        let shoal = noise2(p[0] * 0.045 + 3.1, p[2] * 0.045 - 1.9);
        water_base = mix3(water_base, mul3(rp.water_shallow, 1.12), (0.55 - depth_fac) * shoal * 0.45 * shoal_fade);
    }
    if depth_fac < 0.78 && best_t < 68.0 {
        let caust_fade = smoothstep_f32(68.0, 46.0, best_t);
        let wn_ang = fast_atan2(wn[2], wn[0]);
        let conic_r = hf_conic_polar_radius(0.85, rp.ecc.clamp(0.15, 1.85), wn_ang);
        let focus_gain = (0.75 + 0.45 * (1.0 / (0.6 + conic_r))).clamp(0.75, 1.35);
        let caust_raw = (noise2(p[0] * 0.55 + t * 0.65, p[2] * 0.55 - t * 0.55)
            - noise2(p[0] * 0.85 - t * 0.48, p[2] * 0.85 + t * 0.72)).abs();
        let caust = (1.0 - (caust_raw * 4.5).min(1.0)).powi(3) * (1.0 - depth_fac) * r_aa_amp * caust_fade * focus_gain;
        water_base = add3(water_base, mul3(rp.sun_col, caust * 0.14));
    }
    let (sh, ao) = if best_t < 58.0 {
        let max_c = if best_t > 24.0 { 4 } else { 10 };
        let (s_raw, a_raw) = eval_analytic_shadow_and_ao_capped(p, [0.0, 1.0, 0.0], soa, grid, rp.sun_dir, 0, max_c);
        let s_fade = smoothstep_f32(58.0, 38.0, best_t);
        (1.0 - (1.0 - s_raw) * s_fade, 1.0 - (1.0 - a_raw) * s_fade)
    } else {
        (1.0, 1.0)
    };
    if ao < 0.88 {
        let foam = smoothstep_f32(0.88, 0.45, ao) * (0.4 + 0.6 * noise2(p[0] * 1.4, p[2] * 1.4)) * r_aa_amp;
        water_base = mix3(water_base, [0.88, 0.94, 0.96], foam * 0.45);
    }
    if best_t < 88.0 && depth_fac < 0.42 {
        let r_sh = r_dist2.sqrt();
        let sw = fast_sin(r_sh * 0.52 - t * 1.65) * 0.5 + 0.5;
        let s_foam_fade = smoothstep_f32(88.0, 62.0, best_t);
        let shore_foam = smoothstep_f32(0.42, 0.06, depth_fac) * sw * sw * r_aa_amp * s_foam_fade * 0.24;
        water_base = mix3(water_base, [0.88, 0.94, 0.96], shore_foam);
    }
    let sun_h = norm3(add3(rp.sun_dir, view_dir));
    let dist_f = smoothstep_f32(20.0, 260.0, best_t);
    let alpha = 0.042 * (1.0 - dist_f) + 0.22 * dist_f;
    let a2 = alpha * alpha;
    let ndh = dot3(wn, sun_h).max(0.0);
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let spec_glint = ((a2 / (PI * denom * denom)) * 0.045 * (1.0 - 0.55 * dist_f)).min(3.5) * sh;
    if best_t < 240.0 {
        let mut glow_refl = [0.0_f32; 3];
        let use_grid = grid.lanterns.len() == lanterns.len()
            && !grid.lantern_cells.is_empty()
            && p[0].abs() < SHADOW_WORLD_HALF
            && p[2].abs() < SHADOW_WORLD_HALF;
        let mut accum_refl = |lt: &LanternLight| {
            let dx = p[0] - lt.pos[0];
            let dz = p[2] - lt.pos[2];
            let d2 = dx * dx + dz * dz;
            let r_max = lt.radius * 1.45;
            if d2 < r_max * r_max {
                let g_w = 1.0 - d2.sqrt() / r_max;
                glow_refl = add3(glow_refl, mul3(lt.col, g_w * g_w * lt.intensity * 0.30));
            }
        };
        if use_grid {
            let inv_cell = (SHADOW_GRID_N as f32) / (2.0 * SHADOW_WORLD_HALF);
            let gx = (((p[0] + SHADOW_WORLD_HALF) * inv_cell) as usize).min(SHADOW_GRID_N - 1);
            let gz = (((p[2] + SHADOW_WORLD_HALF) * inv_cell) as usize).min(SHADOW_GRID_N - 1);
            let mut lmask = grid.lantern_cells[gz * SHADOW_GRID_N + gx];
            while lmask != 0 {
                let li = lmask.trailing_zeros() as usize;
                lmask &= lmask - 1;
                accum_refl(&lanterns[li]);
            }
            if grid.lantern_overflow {
                for lt in &lanterns[32..] {
                    accum_refl(lt);
                }
            }
        } else {
            for lt in lanterns {
                accum_refl(lt);
            }
        }
        refl_col = add3(refl_col, glow_refl);
    }
    add3(
        mul3(mix3(water_base, refl_col, fres * 0.76), (0.72 + 0.28 * sh) * ao),
        mul3(rp.sun_col, spec_glint),
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn shade_track_surface(
    ro: [f32; 3],
    rd: [f32; 3],
    best_t: f32,
    hit_n: [f32; 3],
    track_meta: (f32, f32, bool),
    view_dir: [f32; 3],
    rp: &RenderParams,
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    lanterns: &[LanternLight],
) -> ([f32; 3], bool) {
    let p = add3(ro, mul3(rd, best_t));
    let (across, s_along, is_curb) = track_meta;
    let dist_c = (across - 0.5).abs() * 2.0;
    let (agg_att, tire_polish, curb_rumble_h) = hf_road_micro_relief(s_along, across, best_t, rp.ecc, rp.focus);
    let agg_c = if best_t < 48.0 { noise2(p[0] * 1.6, p[2] * 1.6) } else { 0.5 };
    let agg = if best_t < 32.0 { agg_c * 0.62 + noise2(p[0] * 9.5, p[2] * 9.5) * 0.38 } else { agg_c };
    let aa_high = 1.0 / (1.0 + best_t * 0.045);

    let (road_alb, road_rough, road_metal, road_n, road_emit) = if is_curb {
        let joint_u = (s_along * 340.0).fract();
        let seam = smoothstep_f32(0.06, 0.0, joint_u.min(1.0 - joint_u)) * aa_high;
        let g_v = 0.88 + 0.20 * agg_c;
        let c_col = mix3([0.46 * g_v, 0.44 * g_v, 0.40 * g_v], [0.28, 0.27, 0.25], seam * 0.55);
        (c_col, 0.58, 0.04, hit_n, 0.0_f32)
    } else {
        let (macro_w, _far_c, _tier) = hf_fullview_cascade_f32(best_t, NEAR_CLIP, FAR_VIEW_DIST, rp.ecc, rp.focus);
        let macro_g = if best_t < 14.0 { hf_macro_relief_f32(p, best_t, NEAR_CLIP) * macro_w } else { 0.0 };
        let groove_shade = 1.0 - 0.14 * tire_polish;
        let base_g = (0.21 + 0.09 * agg + macro_g * 0.018) * groove_shade;
        let mut col = [base_g * 0.96, base_g * 0.99, base_g * 1.06];
        let mut rgh = (0.56 * (1.0 - tire_polish) + 0.22 * tire_polish + macro_g * 0.035).clamp(0.14, 0.92);
        let mut met = 0.03 + 0.05 * tire_polish;
        let mut rn = hit_n;
        if agg_att > 0.08 {
            let bump = (agg - 0.5) * 0.09 * agg_att + macro_g * 0.032;
            rn = norm3([rn[0] + bump, rn[1], rn[2] - bump * 0.7]);
        }
        if best_t < 75.0 {
            let j_f = (s_along * 96.0).fract();
            let exp_j = smoothstep_f32(0.022, 0.005, j_f.min(1.0 - j_f)) * aa_high;
            if exp_j > 0.01 {
                col = mix3(col, [0.15, 0.16, 0.18], exp_j * 0.85);
                rgh = rgh * (1.0 - exp_j * 0.5) + 0.26 * (exp_j * 0.5);
                met = met.max(0.32 * exp_j);
            }
        }
        if dist_c > 0.83 {
            let k_blend = smoothstep_f32(0.83, 0.86, dist_c);
            let red_k = if best_t < 110.0 {
                let stripe_f = ((s_along * 260.0).fract() - 0.5).abs() * 2.0;
                mix3([0.55, 0.52, 0.46], mix3([0.74, 0.23, 0.17], [0.86, 0.83, 0.76], smoothstep_f32(0.42, 0.58, stripe_f)), aa_high)
            } else {
                [0.55, 0.52, 0.46]
            };
            col = mix3(col, red_k, k_blend);
            rgh = rgh * (1.0 - k_blend) + 0.52 * k_blend;
            rn = norm3([rn[0] + curb_rumble_h * 0.16, rn[1], rn[2] - curb_rumble_h * 0.10]);
        }
        let sh_line = smoothstep_f32(0.028, 0.008, (dist_c - 0.795).abs()) * aa_high;
        if sh_line > 0.01 {
            col = mix3(col, [0.86, 0.84, 0.78], sh_line * 0.88);
            rgh = rgh * (1.0 - sh_line * 0.35) + 0.36 * (sh_line * 0.35);
        }
        let mut em_c = 0.0_f32;
        if dist_c < 0.045 {
            let dash_u = (s_along * 175.0).fract();
            let dash_m = smoothstep_f32(0.024, 0.007, dist_c) * smoothstep_f32(0.58, 0.50, dash_u) * aa_high;
            if dash_m > 0.01 {
                col = mix3(col, [0.88, 0.84, 0.70], dash_m * 0.90);
                rgh = rgh * (1.0 - dash_m * 0.3) + 0.34 * (dash_m * 0.3);
            }
            if best_t < 75.0 {
                let cat_m = smoothstep_f32(0.018, 0.004, dist_c) * smoothstep_f32(0.08, 0.02, (dash_u - 0.04).abs()) * aa_high;
                if cat_m > 0.04 {
                    let pulse = (0.75 + 0.35 * ((s_along - rp.track_s_kart) * 44.0 * PI).cos().max(0.0))
                        * (1.0 + rp.harmony_pulse * 0.9);
                    let g_col = if rp.mood_id == 3 { [0.36, 1.08, 1.18] } else { [1.18, 0.92, 0.42] };
                    col = mix3(col, g_col, cat_m);
                    em_c = cat_m * pulse * 0.92;
                }
            }
        }
        (col, rgh, met, rn, em_c)
    };

    let mut col = eval_road_pbr_fast(
        p, road_n, view_dir, road_alb, road_rough, road_metal, tire_polish, is_curb, best_t, rp, soa, grid, lanterns,
    );
    if road_emit > 0.01 {
        let g_col = if rp.mood_id == 3 { [0.36, 1.08, 1.18] } else { [1.18, 0.92, 0.42] };
        col = add3(col, mul3(g_col, road_emit));
    }
    let mut pad_str_hit = 0.0_f32;
    if !is_curb && dist_c < 0.70 && best_t < 220.0 {
        let mut pad_strength = 0.0_f32;
        let pad_half = 0.0045_f32;
        for &ps in &BOOST_PAD_S {
            let mut ds = s_along - ps;
            if ds > 0.5 { ds -= 1.0; } else if ds < -0.5 { ds += 1.0; }
            if ds.abs() < pad_half {
                let chev = (ds / pad_half) - dist_c * 0.65 - (rp.time * 1.4).fract() * 2.0;
                let bars = smoothstep_f32(0.28, 0.72, (chev * std::f32::consts::TAU * 1.5).sin());
                let env = (1.0 - ds.abs() / pad_half) * (1.0 - dist_c / 0.70);
                pad_strength = pad_strength.max(bars * env);
            }
        }
        if pad_strength > 0.01 {
            let pad_col = mix3([0.24, 1.10, 1.25], [1.28, 0.98, 0.42], pad_strength);
            col = add3(col, mul3(pad_col, pad_strength * 0.95));
            pad_str_hit = pad_strength;
        }
    }
    (col, road_emit > 0.04 || pad_str_hit > 0.02)
}

#[inline]
pub(crate) fn shade_quad_2x2(
    cam: &CameraFrame,
    hdr_ptr: SendSlicePtr<[f32; 4]>,
    z_ptr: SendSlicePtr<f32>,
    w: usize,
    px: usize,
    py: usize,
    tx: usize,
    ty: usize,
    grid: &TileGrid,
    soa: &EllipsoidSoA,
    track: &TrackSpline,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    caches: &RenderCaches<'_>,
    skip_ellips: bool,
    skip_track: bool,
    skip_vol: bool,
    local_cls: &mut [usize; 4],
    tile_has_dof: &mut bool,
) {
    let row0 = py * w;
    let row1 = (py + 1) * w;
    let (c00, id00, z00) = shade_pixel_ext(cam, px, py, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol);
    let (c11, id11, z11) = shade_pixel_ext(cam, px + 1, py + 1, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol);
    local_cls[cls_bucket(id00)] += 1;
    let thresh = if id00 >= 100 { 0.036 } else if id00 == 8 { 0.055 } else if id00 == 7 { 0.024 } else if id00 == 6 { 0.072 } else { 0.036 };
    let diff = (c00[0] - c11[0]).abs() + (c00[1] - c11[1]).abs() + (c00[2] - c11[2]).abs();
    let (c10, z10, c01, z01) = if id00 == id11 && id00 != 5 && id00 != u16::MAX && diff < thresh {
        let mid = [
            0.5 * (c00[0] + c11[0]),
            0.5 * (c00[1] + c11[1]),
            0.5 * (c00[2] + c11[2]),
            0.5 * (c00[3] + c11[3]),
        ];
        let mz = 0.5 * (z00 + z11);
        (mid, mz, mid, mz)
    } else {
        let r10 = shade_pixel_ext(cam, px + 1, py, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol);
        let r01 = shade_pixel_ext(cam, px, py + 1, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol);
        (r10.0, r10.2, r01.0, r01.2)
    };
    if c00[3].abs() >= 0.08 || c10[3].abs() >= 0.08 || c01[3].abs() >= 0.08 || c11[3].abs() >= 0.08 {
        *tile_has_dof = true;
    }
    unsafe {
        hdr_ptr.write(row0 + px, c00);
        hdr_ptr.write(row0 + px + 1, c10);
        hdr_ptr.write(row1 + px, c01);
        hdr_ptr.write(row1 + px + 1, c11);
        z_ptr.write(row0 + px, z00);
        z_ptr.write(row0 + px + 1, z10);
        z_ptr.write(row1 + px, z01);
        z_ptr.write(row1 + px + 1, z11);
    }
}

#[inline]
pub(crate) fn shade_block_4x4(
    cam: &CameraFrame,
    hdr_ptr: SendSlicePtr<[f32; 4]>,
    z_ptr: SendSlicePtr<f32>,
    w: usize,
    px: usize,
    py: usize,
    tx: usize,
    ty: usize,
    grid: &TileGrid,
    soa: &EllipsoidSoA,
    track: &TrackSpline,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    caches: &RenderCaches<'_>,
    skip_ellips: bool,
    skip_track: bool,
    skip_vol: bool,
    seed_idx: u8,
    seed: ([f32; 4], u16, f32),
    local_total: &mut usize,
    local_interp: &mut usize,
    local_cls: &mut [usize; 4],
    tile_has_dof: &mut bool,
) {
    *local_total += 1;
    let (c00, t00, z00) = if seed_idx == 0 {
        seed
    } else {
        shade_pixel_ext(cam, px, py, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol)
    };
    local_cls[cls_bucket(t00)] += 4;
    let (c30, t30, z30) = if seed_idx == 1 {
        seed
    } else {
        shade_pixel_ext(cam, px + 3, py, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol)
    };
    let (c03, t03, z03) = if seed_idx == 2 {
        seed
    } else {
        shade_pixel_ext(cam, px, py + 3, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol)
    };
    let (c33, t33, z33) = if seed_idx == 3 {
        seed
    } else {
        shade_pixel_ext(cam, px + 3, py + 3, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol)
    };
    if c00[3].abs() >= 0.08 || c30[3].abs() >= 0.08 || c03[3].abs() >= 0.08 || c33[3].abs() >= 0.08 {
        *tile_has_dof = true;
    }

    let large_ellip = t00 >= 100 && t00 != u16::MAX && {
        let eid = (t00 - 100) as usize;
        eid < soa.bound_r.len() && soa.bound_r[eid] > 0.50
    };
    let far_band = py < (cam.h * 45) / 100;
    let track_overlap_miss = far_band && !skip_track && t00 != 6 && t00 != 7;
    let same_tag = !track_overlap_miss
        && t00 == t30
        && t00 == t03
        && t00 == t33
        && (t00 <= 2 || t00 == 4 || t00 == 6 || t00 == 8 || large_ellip);
    let block_thresh = if t00 == 0 {
        0.050
    } else if t00 >= 100 {
        0.024
    } else if t00 == 1 {
        0.028
    } else if t00 == 2 {
        0.030
    } else if t00 == 8 {
        0.048
    } else if t00 == 4 {
        0.034
    } else if t00 == 6 {
        0.062
    } else {
        0.030
    };
    let max_delta = if same_tag {
        let min_r = c00[0].min(c30[0]).min(c03[0]).min(c33[0]);
        let max_r = c00[0].max(c30[0]).max(c03[0]).max(c33[0]);
        let min_g = c00[1].min(c30[1]).min(c03[1]).min(c33[1]);
        let max_g = c00[1].max(c30[1]).max(c03[1]).max(c33[1]);
        let min_b = c00[2].min(c30[2]).min(c03[2]).min(c33[2]);
        let max_b = c00[2].max(c30[2]).max(c03[2]).max(c33[2]);
        (max_r - min_r).max(max_g - min_g).max(max_b - min_b)
    } else {
        1.0
    };
    if same_tag && max_delta < block_thresh {
        *local_interp += 1;
        let inv3 = 1.0 / 3.0_f32;
        for oy in 0..4usize {
            let v = (oy as f32) * inv3;
            let row = (py + oy) * w;
            let l = [
                c00[0] + (c03[0] - c00[0]) * v,
                c00[1] + (c03[1] - c00[1]) * v,
                c00[2] + (c03[2] - c00[2]) * v,
                c00[3] + (c03[3] - c00[3]) * v,
            ];
            let r = [
                c30[0] + (c33[0] - c30[0]) * v,
                c30[1] + (c33[1] - c30[1]) * v,
                c30[2] + (c33[2] - c30[2]) * v,
                c30[3] + (c33[3] - c30[3]) * v,
            ];
            let lz = z00 + (z03 - z00) * v;
            let rz = z30 + (z33 - z30) * v;
            for ox in 0..4usize {
                let (val, zv) = match (ox, oy) {
                    (0, 0) => (c00, z00),
                    (3, 0) => (c30, z30),
                    (0, 3) => (c03, z03),
                    (3, 3) => (c33, z33),
                    _ => {
                        let u = (ox as f32) * inv3;
                        (
                            [
                                l[0] + (r[0] - l[0]) * u,
                                l[1] + (r[1] - l[1]) * u,
                                l[2] + (r[2] - l[2]) * u,
                                l[3] + (r[3] - l[3]) * u,
                            ],
                            lz + (rz - lz) * u,
                        )
                    }
                };
                unsafe {
                    hdr_ptr.write(row + px + ox, val);
                    z_ptr.write(row + px + ox, zv);
                }
            }
        }
        return;
    }

    for sy in [0usize, 2usize] {
        let ry = py + sy;
        let r0 = ry * w;
        let r1 = (ry + 1) * w;
        for sx in [0usize, 2usize] {
            let rx = px + sx;
            let (b00, tag00, zb00) = if (sx, sy) == (0, 0) {
                (c00, t00, z00)
            } else {
                shade_pixel_ext(cam, rx, ry, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol)
            };
            let (b11, tag11, zb11) = if (sx, sy) == (2, 2) {
                (c33, t33, z33)
            } else {
                shade_pixel_ext(cam, rx + 1, ry + 1, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol)
            };
            let diff = (b00[0] - b11[0]).abs() + (b00[1] - b11[1]).abs() + (b00[2] - b11[2]).abs();
            let sub_thresh = if tag00 >= 100 { 0.036 } else if tag00 == 8 { 0.055 } else if tag00 == 6 { 0.072 } else if tag00 == 4 { 0.032 } else if tag00 == 7 { 0.018 } else { 0.036 };
            let force_full_2x2 = far_band && !skip_track && tag00 != 6 && tag00 != 7;
            let (b10, zb10, b01, zb01) = if !force_full_2x2 && tag00 == tag11 && tag00 != 5 && tag00 != u16::MAX && diff < sub_thresh {
                let mid = [
                    0.5 * (b00[0] + b11[0]),
                    0.5 * (b00[1] + b11[1]),
                    0.5 * (b00[2] + b11[2]),
                    0.5 * (b00[3] + b11[3]),
                ];
                let mz = 0.5 * (zb00 + zb11);
                (
                    if (sx, sy) == (2, 0) { c30 } else { mid },
                    if (sx, sy) == (2, 0) { z30 } else { mz },
                    if (sx, sy) == (0, 2) { c03 } else { mid },
                    if (sx, sy) == (0, 2) { z03 } else { mz },
                )
            } else {
                let (v10, dv10) = if (sx, sy) == (2, 0) {
                    (c30, z30)
                } else {
                    let r = shade_pixel_ext(cam, rx + 1, ry, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol);
                    (r.0, r.2)
                };
                let (v01, dv01) = if (sx, sy) == (0, 2) {
                    (c03, z03)
                } else {
                    let r = shade_pixel_ext(cam, rx, ry + 1, tx, ty, grid, soa, track, rp, lanterns, caches, skip_ellips, skip_track, skip_vol);
                    (r.0, r.2)
                };
                (v10, dv10, v01, dv01)
            };
            if b00[3].abs() >= 0.08 || b10[3].abs() >= 0.08 || b01[3].abs() >= 0.08 || b11[3].abs() >= 0.08 {
                *tile_has_dof = true;
            }
            unsafe {
                hdr_ptr.write(r0 + rx, b00);
                hdr_ptr.write(r0 + rx + 1, b10);
                hdr_ptr.write(r1 + rx, b01);
                hdr_ptr.write(r1 + rx + 1, b11);
                z_ptr.write(r0 + rx, zb00);
                z_ptr.write(r0 + rx + 1, zb10);
                z_ptr.write(r1 + rx, zb01);
                z_ptr.write(r1 + rx + 1, zb11);
            }
        }
    }
}

