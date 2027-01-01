//! Extracted from src/bin/sc_top_runs.rs (eval_or_audit_ecstatica monolith decomposition).
//! Preserves all EcstaticaHF math, terrain, physics, volumetric, optical, and showcase audits.

use std::fs;
use std::path::Path;

use stackc::ecstatica_engine::{
    add3, distant_terrain_height_exact, dot3, eval_distant_terrain, mul3, norm3, smin_hyperfocal,
    sub3, CameraFrame, CpuEcstaticaRenderer, EllipsoidDesc, EllipsoidSoA, HyperFocalMeshPass,
    MaterialKind, ParallelPool, RenderParams, TileGrid, TileStats, TrackSpline, BOOST_PAD_S,
    FAR_VIEW_DIST, NEAR_CLIP, TRACK_NODES,
};
use stackc::hf_particulate::FieldControllerKind;
use stackc::hyperfocal::{
    compute_pou_error, hf_aerial_perspective_f32, hf_anim_focus_ease_f32, hf_asinh_fast_f32,
    hf_ballistic_drag_pos, hf_cantilever_sway_f32, hf_exhaust_blackbody_rgb,
    hf_exhaust_de_laval_fast, hf_fullview_cascade_f32, hf_hair_marschner_lobe,
    hf_impulse_falloff_f32, hf_macro_relief_f32, hf_mat3_mul_vec, hf_mat3_transpose,
    hf_plume_converge_transmittance, hf_road_micro_relief, hf_rot3_from_euler,
    hf_sky_scatter_transmittance, hf_terrain_step_f32, hf_view_lod_f32, hf_wet_asphalt_fresnel,
    hf_z_decode_f32, hf_z_encode_f32, hf_z_smin_blend_f32, hf_z_test_f32, hf_z_to_coc_f32,
    tspline_hyperfocal_weights_4x, tspline_hyperfocal_weights_f32_cached, HfFocusCacheF32,
};
use stackc::solis_world::{GameState, InputState};

pub fn eval_or_audit_ecstatica(
    spec: &str,
    idx: usize,
    pool: &ParallelPool,
    score_rgba_fn: fn(usize, usize, &[u8]) -> usize,
    inspect_bmp_fn: fn(&Path) -> Result<String, String>,
) -> String {
    let mode = if spec.trim().is_empty() { "audit" } else { spec.trim() };
    match mode {
        "hf_anim" => return eval_hf_anim(idx, pool),
        "models_profile" => return eval_models_profile(idx, pool),
        "models" => return eval_models(mode, idx, pool),
        "zbuf" => return eval_zbuf(idx, pool),
        "hf4d" => return eval_hf4d(idx),
        "all_apps" => return eval_all_apps(idx),
        _ => {}
    }

    let mut s1 = eval_default_stage1(pool);
    let ptc = eval_default_physics_track_clip(&s1.game, &s1.sim, &s1.draft_sim, &s1.cam);
    let (bench_part, water_hf_ok, mood_ok, lut_ok, view_ok_after) = eval_default_bench_and_prof(
        mode,
        pool,
        &s1.game,
        &s1.cam,
        &s1.rp,
        s1.max_sil_jump,
        s1.view_ok,
        score_rgba_fn,
    );
    s1.view_ok = view_ok_after;
    eval_default_tail_and_format(mode, idx, s1, ptc, bench_part, water_hf_ok, mood_ok, lut_ok, inspect_bmp_fn)
}

fn eval_hf_anim(idx: usize, pool: &ParallelPool) -> String {
    use std::hint::black_box;
    use stackc::ecstatica_models::{ModelKind, ModelSceneState};

    // 1. Verify orthogonality & speed of precomputed 3x3 hyper-focal rotation vs per-vertex Euler sin_cos
    let n_verts = 120_000usize;
    let rot = hf_rot3_from_euler(0.145, 0.052, 0.030);
    let inv_rot = hf_mat3_transpose(&rot);
    let probe = [0.31_f32, 0.44, 0.62];
    let back = hf_mat3_mul_vec(&inv_rot, hf_mat3_mul_vec(&rot, probe));
    let ortho_err = (back[0] - probe[0]).abs() + (back[1] - probe[1]).abs() + (back[2] - probe[2]).abs();

    let t_naive0 = std::time::Instant::now();
    let mut acc_naive = 0.0_f32;
    for i in 0..n_verts {
        let w = (i as f32) * (1.0 / n_verts as f32);
        let (sy, cy) = (0.145_f32 * w).sin_cos();
        let (sp, cp) = (0.052_f32 * w).sin_cos();
        let (sr, cr) = (0.030_f32 * w).sin_cos();
        let px = 0.2 + w * 0.4;
        let py = 0.3 + w * 0.5;
        let pz = 0.4 - w * 0.2;
        let rx1 = px * cr - py * sr;
        let ry1 = px * sr + py * cr;
        let ry2 = ry1 * cp - pz * sp;
        let rz2 = ry1 * sp + pz * cp;
        acc_naive += (rx1 * cy + rz2 * sy) + ry2 + (-rx1 * sy + rz2 * cy);
    }
    let naive_ms = t_naive0.elapsed().as_secs_f64() * 1000.0;
    let _ = black_box(acc_naive);

    let t_mat0 = std::time::Instant::now();
    let mut acc_mat = 0.0_f32;
    for i in 0..n_verts {
        let w = (i as f32) * (1.0 / n_verts as f32);
        let p = [0.2 + w * 0.4, 0.3 + w * 0.5, 0.4 - w * 0.2];
        let r = hf_mat3_mul_vec(&rot, p);
        acc_mat += r[0] + r[1] + r[2];
    }
    let mat_ms = t_mat0.elapsed().as_secs_f64() * 1000.0;
    let _ = black_box(acc_mat);
    let speedup_x = if mat_ms > 1e-4 { naive_ms / mat_ms } else { 1.0 };

    let ease_mid = hf_anim_focus_ease_f32(0.5, 1.25, 1.0 / hf_asinh_fast_f32(1.25));
    let cant_tip = hf_cantilever_sway_f32(1.0, 1.0, 1.25);
    let imp_edge = hf_impulse_falloff_f32(10.0, 9.0, 1.35);
    let drag_p = hf_ballistic_drag_pos([3.0, 4.0, 0.0], 0.45, 1.35, 1.45, 1.30);
    let kernel_ok = ortho_err < 1e-5
        && (ease_mid - 0.5).abs() < 1e-4
        && cant_tip > 1.25
        && imp_edge == 0.0
        && drag_p[0] > 0.5;

    // 2. Interactive Tree hover breeze & 2nd-mouse-button firework burst validation (320x180)
    let mut rend = CpuEcstaticaRenderer::new(320, 180);
    let mut grid = TileGrid::new(320, 180);
    let mut st = ModelSceneState::new(ModelKind::OrganicFractalTree.index(), 2);
    st.time = 0.20;
    st.step(0.0);
    let cam = st.camera_frame(320, 180);
    let rp_base = st.render_params(&cam);
    grid.set_volumes(&st.plumes, &st.motes);
    let _ = rend.render_parallel_with_tsplines(pool, &cam, &st.tsplines, &st.track, &mut grid, &rp_base, &st.lanterns, None);
    let snap_base = rend.rgba8.clone();

    st.on_mouse_hover(0.46, 0.42, &cam, 0.016);
    let rp_hov = st.render_params(&cam);
    grid.set_volumes(&st.plumes, &st.motes);
    let _ = rend.render_parallel_with_tsplines(pool, &cam, &st.tsplines, &st.track, &mut grid, &rp_hov, &st.lanterns, None);
    let mut hover_diff = 0usize;
    for p_idx in (0..snap_base.len()).step_by(4) {
        let d = (snap_base[p_idx] as i32 - rend.rgba8[p_idx] as i32).abs()
            + (snap_base[p_idx + 1] as i32 - rend.rgba8[p_idx + 1] as i32).abs()
            + (snap_base[p_idx + 2] as i32 - rend.rgba8[p_idx + 2] as i32).abs();
        if d >= 8 {
            hover_diff += 1;
        }
    }

    st.trigger_firework_at_screen(0.62, 0.34, &cam);
    st.time += 0.40;
    st.step(0.0);
    let fw_active = st.active_firework_count();
    let fw_motes = st.motes.len();
    let fw_lights = st.lanterns.len();
    let interact_ok = hover_diff > 15 && fw_active >= 1 && fw_motes > 40 && fw_lights > 2;
    let ok = kernel_ok && interact_ok;
    let status = if ok { "OK" } else { "ERR" };
    return format!(
        "Y[{}]:ecstatica(hf_anim)|{}|ortho_err={:.2e}|naive_ms={:.2}|mat_ms={:.2}|speedup_x={:.2}|hover_diff={}|fw_active={}|fw_motes={}|fw_lights={}|kernel_ok={}|interact_ok={}",
        idx, status, ortho_err, naive_ms, mat_ms, speedup_x, hover_diff, fw_active, fw_motes, fw_lights, kernel_ok, interact_ok
    );
}

fn eval_models_profile(idx: usize, pool: &ParallelPool) -> String {
    use stackc::ecstatica_models::{ModelKind, ModelSceneState};
    let mut renderer = CpuEcstaticaRenderer::new(1280, 720);
    let mut grid = TileGrid::new(1280, 720);
    let mut state = ModelSceneState::new(0, 0);
    let mut ms = [0.0_f64; 3];
    let mut bin_ms = [0.0_f64; 3];
    let mut shade_ms = [0.0_f64; 3];
    let mut max_tile_ms = [0.0_f64; 3];
    let mut smooth_pct = [0.0_f64; 3];
    let mut active_tiles = [0u32; 3];
    let mut march_steps = [0u32; 3];
    let mut swar_bt_in = [0u32; 3];
    let mut quant_b = [0u8; 3];
    for mi in 0..3 {
        state.switch_model(ModelKind::from_index(mi));
        state.time = 0.05;
        state.step(0.0);
        let cam = state.camera_frame(1280, 720);
        let rp = state.render_params(&cam);
        grid.set_volumes(&state.plumes, &state.motes);
        let _ = renderer.render_parallel_with_tsplines(
            pool, &cam, &state.tsplines, &state.track, &mut grid, &rp, &state.lanterns, None,
        );
        let t0 = std::time::Instant::now();
        let _ = renderer.render_parallel_with_tsplines(
            pool, &cam, &state.tsplines, &state.track, &mut grid, &rp, &state.lanterns, None,
        );
        ms[mi] = t0.elapsed().as_secs_f64() * 1000.0;
        let st = renderer.last_tspline_stats;
        bin_ms[mi] = st.bin_ms;
        shade_ms[mi] = st.shade_ms;
        max_tile_ms[mi] = st.max_tile_ms;
        smooth_pct[mi] = if st.total_quads > 0 {
            (st.smooth_quads as f64) * 100.0 / (st.total_quads as f64)
        } else {
            0.0
        };
        active_tiles[mi] = st.active_tiles;
        march_steps[mi] = st.march_steps;
        swar_bt_in[mi] = st.swar_bt_inside;
        quant_b[mi] = st.quant_bits;
    }
    return format!(
        "Y[{}]:ecstatica(models_profile)|OK|ms=[{:.1},{:.1},{:.1}]|bin_ms=[{:.1},{:.1},{:.1}]|shade_ms=[{:.1},{:.1},{:.1}]|max_tile_ms=[{:.2},{:.2},{:.2}]|smooth_pct=[{:.1},{:.1},{:.1}]|active_tiles=[{},{},{}]|march=[{},{},{}]|swar_bt_in=[{},{},{}]|quant_b=[{},{},{}]",
        idx,
        ms[0], ms[1], ms[2],
        bin_ms[0], bin_ms[1], bin_ms[2],
        shade_ms[0], shade_ms[1], shade_ms[2],
        max_tile_ms[0], max_tile_ms[1], max_tile_ms[2],
        smooth_pct[0], smooth_pct[1], smooth_pct[2],
        active_tiles[0], active_tiles[1], active_tiles[2],
        march_steps[0], march_steps[1], march_steps[2],
        swar_bt_in[0], swar_bt_in[1], swar_bt_in[2],
        quant_b[0], quant_b[1], quant_b[2]
    );
}

fn eval_models(mode: &str, idx: usize, pool: &ParallelPool) -> String {
    use stackc::ecstatica_models::{ModelKind, ModelSceneState};
    let mut renderer = CpuEcstaticaRenderer::new(1280, 720);
    let mut grid = TileGrid::new(1280, 720);
    let mut anim_renderer = CpuEcstaticaRenderer::new(320, 180);
    let mut anim_grid = TileGrid::new(320, 180);
    let mut state = ModelSceneState::new(0, 0);
    let mut tsplines = [0usize; 3];
    let mut ellips = [0usize; 3];
    let mut tris = [0usize; 3];
    let mut motes = [0usize; 3];
    let mut cull_pct = [0.0_f32; 3];
    let mut ms = [0.0_f64; 3];
    let mut anim_us = [0.0_f32; 3];
    let mut anim_diff = [0usize; 3];
    let mut strands_n = [0usize; 3];
    let mut field_ok = true;
    let mut luma_ok = true;
    for mi in 0..3 {
        state.switch_model(ModelKind::from_index(mi));
        state.time = 0.05;
        state.step(0.016);
        tsplines[mi] = state.active_tsplines();
        ellips[mi] = state.active_ellipsoids();
        tris[mi] = state.active_tris();
        motes[mi] = state.motes.len();
        strands_n[mi] = state.strands.n_strands;
        if state.last_field_diag.div_after > state.last_field_diag.div_before
            || state.last_strand_stats.max_stretch_err > 1e-3
        {
            field_ok = false;
        }
        let cam = state.camera_frame(1280, 720);
        let rp = state.render_params(&cam);
        grid.set_volumes(&state.plumes, &state.motes);
        let _ = renderer.render_parallel_with_tsplines(
            pool,
            &cam,
            &state.tsplines,
            &state.track,
            &mut grid,
            &rp,
            &state.lanterns,
            None,
        );
        let mut best_ms = f64::MAX;
        for _ in 0..2 {
            let t0 = std::time::Instant::now();
            let _ = renderer.render_parallel_with_tsplines(
                pool,
                &cam,
                &state.tsplines,
                &state.track,
                &mut grid,
                &rp,
                &state.lanterns,
                None,
            );
            best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms[mi] = best_ms;
        cull_pct[mi] = grid.stats.cull_save_pct;
        anim_us[mi] = state.last_anim_us();

        let mut min_y = 255u8;
        let mut max_y = 0u8;
        for p_idx in (0..renderer.rgba8.len()).step_by(4 * 137) {
            let r = renderer.rgba8[p_idx];
            let g = renderer.rgba8[p_idx + 1];
            let b = renderer.rgba8[p_idx + 2];
            let lum = ((r as u16 * 3 + g as u16 * 6 + b as u16) / 10) as u8;
            min_y = min_y.min(lum);
            max_y = max_y.max(lum);
        }
        if max_y.saturating_sub(min_y) < 24 {
            luma_ok = false;
        }

        // Multi-frame animation verification at t=0.05 vs t=1.65 (320x180)
        let anim_cam = state.camera_frame(320, 180);
        state.time = 0.05;
        state.step(0.0);
        let rp0 = state.render_params(&anim_cam);
        anim_grid.set_volumes(&state.plumes, &state.motes);
        let _ = anim_renderer.render_parallel_with_tsplines(
            pool,
            &anim_cam,
            &state.tsplines,
            &state.track,
            &mut anim_grid,
            &rp0,
            &state.lanterns,
            None,
        );
        let snap0 = anim_renderer.rgba8.clone();

        state.time = 1.65;
        state.step(0.0);
        let rp1 = state.render_params(&anim_cam);
        anim_grid.set_volumes(&state.plumes, &state.motes);
        let _ = anim_renderer.render_parallel_with_tsplines(
            pool,
            &anim_cam,
            &state.tsplines,
            &state.track,
            &mut anim_grid,
            &rp1,
            &state.lanterns,
            None,
        );
        let mut diff_cnt = 0usize;
        for p_idx in (0..snap0.len()).step_by(4) {
            let d = (snap0[p_idx] as i32 - anim_renderer.rgba8[p_idx] as i32).abs()
                + (snap0[p_idx + 1] as i32 - anim_renderer.rgba8[p_idx + 1] as i32).abs()
                + (snap0[p_idx + 2] as i32 - anim_renderer.rgba8[p_idx + 2] as i32).abs();
            if d >= 10 {
                diff_cnt += 1;
            }
        }
        anim_diff[mi] = diff_cnt;
    }

    // Verify live Tree hover wind + RMB firework burst integration
    state.switch_model(ModelKind::OrganicFractalTree);
    let tcam = state.camera_frame(320, 180);
    state.on_mouse_hover(0.45, 0.42, &tcam, 0.016);
    state.trigger_firework_at_screen(0.62, 0.34, &tcam);
    state.time += 0.36;
    state.step(0.0);
    let fw_ok = state.active_firework_count() >= 1 && state.hover_strength > 0.5 && state.motes.len() > 40;

    let ms_limit = if cfg!(debug_assertions) { 1200.0 } else { 45.0 };
    let anim_ok = anim_diff.iter().all(|&d| d > 20);
    let scene_ok = tris == [0, 0, 0]
        && ellips == [0, 0, 0]
        && tsplines.iter().all(|&c| c >= 40)
        && motes.iter().all(|&m| m > 0)
        && strands_n.iter().all(|&s| s >= 12)
        && field_ok
        && ms.iter().all(|&t| t < ms_limit)
        && luma_ok
        && anim_ok
        && fw_ok;
    let status = if scene_ok { "OK" } else { "ERR" };
    let tstats = &renderer.last_tspline_stats;
    return format!(
        "Y[{}]:ecstatica({})|{}|tsplines=[{},{},{}]|ellips=[{},{},{}]|tris=[{},{},{}]|march=0|motes=[{},{},{}]|strands=[{},{},{}]|swar_bt=[{},{}]|quant_b={}|field_ok={}|cull_pct=[{:.1},{:.1},{:.1}]|ms_1280x720=[{:.1},{:.1},{:.1}]|anim_us=[{:.0},{:.0},{:.0}]|anim_diff=[{},{},{}]|fw_ok={}|anim_ok={}|scene_ok={}",
        idx,
        mode,
        status,
        tsplines[0],
        tsplines[1],
        tsplines[2],
        ellips[0],
        ellips[1],
        ellips[2],
        tris[0],
        tris[1],
        tris[2],
        motes[0],
        motes[1],
        motes[2],
        strands_n[0],
        strands_n[1],
        strands_n[2],
        tstats.swar_bt_culled,
        tstats.swar_bt_inside,
        tstats.quant_bits,
        field_ok,
        cull_pct[0],
        cull_pct[1],
        cull_pct[2],
        ms[0],
        ms[1],
        ms[2],
        anim_us[0],
        anim_us[1],
        anim_us[2],
        anim_diff[0],
        anim_diff[1],
        anim_diff[2],
        fw_ok,
        anim_ok,
        scene_ok
    );
}

fn eval_zbuf(idx: usize, pool: &ParallelPool) -> String {
    // 1. Verify monotonic asinh Hyper-Focal Z bijection over 0.05..4800.0
    let probes = [0.05_f32, 0.25, 1.5, 12.0, 120.0, 950.0, 4800.0];
    let mut prev_z = -1.0_f32;
    let mut mono = true;
    let mut max_rt_err = 0.0_f32;
    for &d in &probes {
        let ze = hf_z_encode_f32(d, 0.05, 4800.0, 1.35);
        if ze <= prev_z || ze < 0.0 || ze > 1.0 {
            mono = false;
        }
        prev_z = ze;
        let zd = hf_z_decode_f32(ze, 0.05, 4800.0, 1.35);
        let rel_err = (zd - d).abs() / d.max(1.0);
        max_rt_err = max_rt_err.max(rel_err);
    }
    let (sb, sw) = hf_z_smin_blend_f32(3.0, 3.1, 0.25, 0.35, 1.35);
    let smin_ok = sb < 3.0 && sw > 0.0 && sw < 1.0;
    let test_ok = hf_z_test_f32(4.0, 6.0, 0.05, 4800.0) > 0.5
        && hf_z_test_f32(9.0, 6.0, 0.05, 4800.0) < 0.5;
    let coc_near = hf_z_to_coc_f32(6.0, 6.0, 4.0, 1.0).abs();

    // 2. Pixel-exact mutual Ellipsoid <-> HyperFocalMeshPass Z-occlusion inside CpuEcstaticaRenderer
    let w = 64usize;
    let h = 64usize;
    let mut renderer = CpuEcstaticaRenderer::new(w, h);
    let mut grid = TileGrid::new(w, h);
    let cam = CameraFrame::build([0.0, 1.5, 0.0], [0.0, 1.5, 10.0], 55.0, w, h);
    let track = TrackSpline::empty();
    let rp = RenderParams {
        mood_id: 0,
        sun_dir: norm3([0.3, 0.8, -0.5]),
        sun_col: [1.0, 0.95, 0.9],
        sky_zenith: [0.18, 0.38, 0.72],
        sky_horizon: [0.55, 0.70, 0.86],
        sun_glow_col: [1.0, 0.8, 0.5],
        fog_col: [0.5, 0.62, 0.76],
        water_shallow: [0.1, 0.4, 0.5],
        water_deep: [0.04, 0.14, 0.25],
        star_intensity: 0.0,
        fog_density: 0.0,
        mist_shafts: 0.0,
        ecc: 0.55,
        focus: 1.35,
        inv_asinh_focus: 1.0 / hf_asinh_fast_f32(1.35).max(1e-4),
        smin_scale: 1.0,
        focal_dist: 6.0,
        aperture_fstop: 4.0,
        dof_strength: 0.0,
        bloom_strength: 0.0,
        exposure: 1.0,
        time: 0.0,
        track_s_kart: 0.0,
        kart_pos: [0.0, 0.0, 0.0],
        harmony_pulse: 0.0,
        showcase_env: 0,
    };
    let mut soa = EllipsoidSoA::with_capacity(2);
    // Front Ellipsoid A at x=-0.9, y=1.5, z=4.0 (closer than mesh at z=6.0)
    soa.push(EllipsoidDesc {
        center: [-0.9, 1.5, 4.0],
        radii: [0.65, 0.65, 0.65],
        color: [0.95, 0.12, 0.12],
        blend_group: 1,
        blend_k: 0.0,
        cast_shadow: false,
        ..Default::default()
    });
    // Rear Ellipsoid B at x=+0.9, y=1.5, z=9.0 (behind mesh at z=6.0)
    soa.push(EllipsoidDesc {
        center: [0.9, 1.5, 9.0],
        radii: [0.75, 0.75, 0.75],
        color: [0.12, 0.95, 0.12],
        blend_group: 2,
        blend_k: 0.0,
        cast_shadow: false,
        ..Default::default()
    });
    // Mesh quad at z=6.0 spanning x=[-2.5, 2.5], y=[-0.5, 3.5]
    let verts: [f32; 64] = [
        -2.5, -0.5, 6.0,  0.0, 0.0, -1.0,  0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  0.15, 0.35, 0.95, 0.0,
         2.5, -0.5, 6.0,  0.0, 0.0, -1.0,  0.0, 0.0, 0.0, 1.0, 0.0, 0.0,  0.15, 0.35, 0.95, 0.0,
         2.5,  3.5, 6.0,  0.0, 0.0, -1.0,  0.0, 0.0, 0.0, 1.0, 1.0, 0.0,  0.15, 0.35, 0.95, 0.0,
        -2.5,  3.5, 6.0,  0.0, 0.0, -1.0,  0.0, 0.0, 0.0, 0.0, 1.0, 0.0,  0.15, 0.35, 0.95, 0.0,
    ];
    let mesh_idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let hf_mesh = HyperFocalMeshPass {
        verts: &verts,
        idx: &mesh_idx,
        tris: 2,
        scale: 1.0,
        offset: [0.0, 0.0, 0.0],
        yaw: 0.0,
        anim_mode: 0,
        anim_time: 0.0,
        hover_pos: [0.0, 0.0, 0.0],
        hover_strength: 0.0,
        hover_vel: [0.0, 0.0, 0.0],
    };
    let _ = renderer.render_parallel_with_mesh(
        pool,
        &cam,
        &soa,
        &track,
        &mut grid,
        &rp,
        &[],
        None,
        Some(&hf_mesh),
    );
    let zbuf = renderer.hf_zbuf_slice();
    let row_mid = h / 2;
    // Project Ellipsoid A ([-0.9, 1.5, 4.0]) and Ellipsoid B ([0.9, 1.5, 9.0]) using cam.right & cam.tan_half_fov
    let proj_px = |wx: f32, wz: f32| -> usize {
        let sx = (wx * cam.right[0] + wz * cam.right[2]) / (wz * cam.aspect * cam.tan_half_fov);
        (((sx * 0.5 + 0.5) * (w as f32)) as isize).clamp(0, w as isize - 1) as usize
    };
    let px_front_c = proj_px(-0.9, 4.0);
    let px_rear_c = proj_px(0.9, 9.0);
    let mut front_ellip_z = f32::MAX;
    for px in px_front_c.saturating_sub(3)..=(px_front_c + 3).min(w - 1) {
        front_ellip_z = front_ellip_z.min(zbuf[row_mid * w + px]);
    }
    let mesh_right_z = zbuf[row_mid * w + px_rear_c];
    let mutual_occ = front_ellip_z < 4.5 && mesh_right_z > 5.5 && mesh_right_z < 6.8 && front_ellip_z < mesh_right_z;

    // 3. Verify ecstatica_hf_models renders unified hf_zbuf with 0 triangles
    let mut mstate = stackc::ecstatica_models::ModelSceneState::new(0, 0);
    mstate.step(0.0);
    let mcam = mstate.camera_frame(160, 90);
    let mrp = mstate.render_params(&mcam);
    let mut mgrid = TileGrid::new(160, 90);
    mgrid.set_volumes(&mstate.plumes, &mstate.motes);
    let mut mrend = CpuEcstaticaRenderer::new(160, 90);
    let _ = mrend.render_parallel_with_tsplines(pool, &mcam, &mstate.tsplines, &mstate.track, &mut mgrid, &mrp, &mstate.lanterns, None);
    let mut mz_min = f32::MAX;
    let mut mz_max = 0.0_f32;
    for &z in mrend.hf_zbuf_slice() {
        mz_min = mz_min.min(z);
        mz_max = mz_max.max(z);
    }
    let models_z_ok = mstate.active_tris() == 0 && mz_min > 0.05 && mz_min < 25.0 && mz_max >= 100.0;
    let zbuf_ok = mono && max_rt_err < 1e-3 && smin_ok && test_ok && coc_near < 1e-4 && mutual_occ && models_z_ok;
    return format!(
        "Y[{}]:ecstatica(zbuf)|{}|rt_err={:.6}|mono={}|smin_ok={}|front_ellip_z={:.2}|mesh_z={:.2}|mutual_occ={}|models_z_min={:.2}|models_z_max={:.1}|zbuf_ok={}",
        idx,
        if zbuf_ok { "OK" } else { "ERR" },
        max_rt_err,
        mono,
        smin_ok,
        front_ellip_z,
        mesh_right_z,
        mutual_occ,
        mz_min,
        mz_max,
        zbuf_ok
    );
}

fn eval_hf4d(idx: usize) -> String {
    use stackc::ecstatica_models::{ModelKind, ModelSceneState};
    use stackc::hf_tspline_analytic::{
        intersect_bicubic_patch_analytic, intersect_revolution_lathe_analytic,
        intersect_surface_sheet_analytic, intersect_swept_tube_analytic, HfTSplineDesc,
        HfTSplineSoA, TSplineMatTag, TSplinePatchKind, TSplineTileGrid,
    };
    use stackc::hf_tspline_gpu::{audit_tspline_gpu_shaders, TSplineGpuPackedTextures};
    use stackc::hyperfocal::{eval_hf_4d_glome_lighting_f32, hf_4d_glome_lift_f32};
    use stackc::lady_dancing_scene::{DanceStyle, LadyDancingState};

    // 1. Skewed closed-form bilinear SurfaceSheet hit test
    let mut s_soa = HfTSplineSoA::with_capacity(4);
    s_soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::SurfaceSheet,
        cp0: [-0.6, -0.5, 0.25],
        cp1: [0.7, -0.4, -0.10],
        cp2: [-0.5, 0.6, -0.25],
        cp3: [0.8, 0.5, 0.30],
        radii: [0.02, 0.08, 0.02, 0.0],
        mat: TSplineMatTag::TunicFabric,
        ..Default::default()
    });
    let sheet_hit = intersect_surface_sheet_analytic(
        [0.05, 0.05, 3.0],
        [0.0, 0.0, -1.0],
        50.0,
        &s_soa,
        0,
    );
    let sheet_ok = sheet_hit.as_ref().map_or(false, |h| {
        let nl = (h.normal[0] * h.normal[0] + h.normal[1] * h.normal[1] + h.normal[2] * h.normal[2]).sqrt();
        h.t > 0.5 && (nl - 1.0).abs() < 1e-3
    });

    // 2. Anisotropic elliptic endcap vs open-hem SweptTube test
    let mut t_soa = HfTSplineSoA::with_capacity(2);
    let mut closed_desc = HfTSplineDesc {
        kind: TSplinePatchKind::SweptTube,
        cp0: [0.0, -0.4, 0.0],
        cp1: [0.0, -0.1, 0.0],
        cp2: [0.0, 0.2, 0.0],
        cp3: [0.0, 0.5, 0.0],
        radii: [0.22, 0.22, 0.22, 0.22],
        cross_shape: [1.75, 0.55, 0.0, 0.0],
        tjunc: 0.35,
        ..Default::default()
    };
    t_soa.push(closed_desc);
    closed_desc.tjunc = -0.5;
    t_soa.push(closed_desc);
    let cap_closed_hit = intersect_swept_tube_analytic([0.24, 2.0, 0.0], [0.0, -1.0, 0.0], 50.0, &t_soa, 0).is_some();
    let cap_open_miss = intersect_swept_tube_analytic([0.0, 2.0, 0.0], [0.0, -1.0, 0.0], 50.0, &t_soa, 1).is_none();
    let tube_cap_ok = cap_closed_hit && cap_open_miss;

    // 3. Multi-harmonic helical cloth drape RevolutionLathe hit test
    let mut l_soa = HfTSplineSoA::with_capacity(1);
    l_soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::RevolutionLathe,
        cp0: [0.0, 0.0, 0.0],
        cp1: [0.0, 0.4, 0.0],
        cp2: [0.0, 0.8, 0.0],
        cp3: [0.0, 1.1, 1.8],
        radii: [0.25, 0.35, 0.52, 0.72],
        mat: TSplineMatTag::TunicFabric,
        detail_amp: 0.075,
        detail_freq: 10.0,
        ..Default::default()
    });
    let drape_ok = intersect_revolution_lathe_analytic([0.0, 0.5, 3.0], [0.0, 0.0, -1.0], 50.0, &l_soa, 0).is_some();

    // 3b. Closed-form O(1) BicubicPatch tensor T-Spline hit + C2 curvature normal + pack parity check
    let mut b_soa = HfTSplineSoA::with_capacity(2);
    b_soa.push(HfTSplineDesc {
        kind: TSplinePatchKind::BicubicPatch,
        cp0: [-0.5, -0.5, 0.0],
        cp1: [0.5, -0.5, 0.0],
        cp2: [-0.5, 0.5, 0.0],
        cp3: [0.5, 0.5, 0.0],
        radii: [0.18, 0.98, 0.35, 0.0],
        height_grid: [
            0.0, 0.25, 0.0,
            0.25, 1.0, 0.25,
            0.0, 0.25, 0.0,
        ],
        mat: TSplineMatTag::SkinSss,
        ..Default::default()
    });
    let b_hit_ctr = intersect_bicubic_patch_analytic([0.0, 0.0, 3.0], [0.0, 0.0, -1.0], 50.0, &b_soa, 0);
    let b_hit_off = intersect_bicubic_patch_analytic([0.22, 0.12, 3.0], [0.0, 0.0, -1.0], 50.0, &b_soa, 0);
    let bicubic_ok = b_hit_ctr.as_ref().map_or(false, |h| h.t < 2.94 && h.normal[2] > 0.92)
        && b_hit_off.as_ref().map_or(false, |h| {
            let nl = (h.normal[0] * h.normal[0] + h.normal[1] * h.normal[1] + h.normal[2] * h.normal[2]).sqrt();
            (nl - 1.0).abs() < 1e-3 && h.normal[0] > 0.05 && h.normal[1] > 0.02
        });

    // 4. 4D Glome S^3 lift & Hopf dispersion lighting check
    let p4 = hf_4d_glome_lift_f32([0.6, 1.4, -0.3], [0.0, 1.1, 0.0], 1.4);
    let p4_norm = (p4[0] * p4[0] + p4[1] * p4[1] + p4[2] * p4[2] + p4[3] * p4[3]).sqrt();
    let l4d = eval_hf_4d_glome_lighting_f32(
        [0.6, 1.4, -0.3],
        norm3([0.4, 0.6, 0.7]),
        norm3([-0.2, 0.2, 0.96]),
        norm3([0.5, 0.7, 0.5]),
        [0.0, 1.1, 0.0],
        1.28,
        1.40,
    );
    let glome_ok = (p4_norm - 1.0).abs() < 1e-4
        && l4d.geodesic_wrap.is_finite()
        && l4d.conjugate_caustic.is_finite()
        && l4d.w4_elevation.is_finite()
        && l4d.hopf_tint[0].is_finite();

    // 5. GPU Cooperative Hybrid Pack & Shader Audit across all 6 scenes
    let shader_ok = audit_tspline_gpu_shaders().is_ok();
    let pool = ParallelPool::new(Some(4));
    let mut rend = CpuEcstaticaRenderer::new(320, 180);
    let mut grid = TileGrid::new(320, 180);
    let mut pack = TSplineGpuPackedTextures::new();
    let mut max_pack_err = 0.0_f32;
    let mut total_mismatches = 0usize;

    let mut ms = ModelSceneState::new(0, 0);
    for mi in 0..ModelKind::COUNT {
        ms.switch_model(ModelKind::from_index(mi));
        ms.step(0.05);
        let cam = ms.camera_frame(320, 180);
        let rp = ms.render_params(&cam);
        grid.set_volumes(&ms.plumes, &ms.motes);
        let _ = rend.render_parallel_hdr_with_tsplines(
            &pool, &cam, &ms.tsplines, &ms.track, &mut grid, &rp, &ms.lanterns,
        );
        pack.pack(&ms.tsplines, rend.tspline_grid());
        let (mm, err) = pack.verify_parity(&ms.tsplines, rend.tspline_grid());
        total_mismatches += mm;
        max_pack_err = max_pack_err.max(err);
    }

    let mut ls = LadyDancingState::new(0, 0);
    for si in 0..DanceStyle::COUNT {
        ls.switch_style(DanceStyle::from_index(si));
        ls.step(0.05);
        let cam = ls.camera_frame(320, 180);
        let rp = ls.render_params(&cam);
        grid.set_volumes(&ls.plumes, &ls.motes);
        let _ = rend.render_parallel_hdr_with_tsplines(
            &pool, &cam, &ls.tsplines, &ls.track, &mut grid, &rp, &ls.lanterns,
        );
        pack.pack(&ls.tsplines, rend.tspline_grid());
        let (mm, err) = pack.verify_parity(&ls.tsplines, rend.tspline_grid());
        total_mismatches += mm;
        max_pack_err = max_pack_err.max(err);
    }

    let mut b_grid = TSplineTileGrid::new(64, 64);
    b_grid.sh_count = 0;
    pack.pack(&b_soa, &b_grid);
    let (b_mm, b_err) = pack.verify_parity(&b_soa, &b_grid);
    total_mismatches += b_mm;
    max_pack_err = max_pack_err.max(b_err);

    let pack_ok = total_mismatches == 0 && max_pack_err < 1e-5;
    let all_ok = sheet_ok && bicubic_ok && tube_cap_ok && drape_ok && glome_ok && shader_ok && pack_ok;
    return format!(
        "Y[{}]:ecstatica(hf4d)|{}|sheet_ok={}|bicubic_ok={}|tube_cap_ok={}|drape_ok={}|glome_ok={}|s3_norm={:.6}|shader_ok={}|pack_mm={}|pack_err={:.7}|tris=0|ellips=0|march=0",
        idx,
        if all_ok { "OK" } else { "ERR" },
        sheet_ok,
        bicubic_ok,
        tube_cap_ok,
        drape_ok,
        glome_ok,
        p4_norm,
        shader_ok,
        total_mismatches,
        max_pack_err
    );
}

fn eval_all_apps(idx: usize) -> String {
    let sc_games = [
        "games/bark_manor.sc",
        "games/clover_glen.sc",
        "games/tracer_2035.sc",
        "games/tracer_2036.sc",
        "games/whisker_isle.sc",
    ];
    let sc_demos = [
        "examples/09_gfx3d_raymarch_pbr.sc",
        "examples/10_gfx3d_raster_math.sc",
        "examples/12_sae_studio_showcase.sc",
        "examples/13_orbital_pbr_lab.sc",
        "examples/21_hyperbolic_focal_lab.sc",
        "examples/27_cafe_natter_3d.sc",
        "examples/28_hyperfocal_play_3d.sc",
        "examples/29_glome_hyperfocal_3d.sc",
    ];
    let rust_studios = [
        "crates/stackc-games/src/bin/hyperfocal_head_teapot_studio.rs",
        "src/bin/ecstatica_hf_models.rs",
    ];
    let html_demos = [
        "games/tracer_2035.html",
        "examples/hyperfocal_tspline_demoscene.html",
        "examples/hyperfocal_tspline_join_studio.html",
        "examples/hyperfocal_tspline_lab.html",
        "examples/fractal_scapes_3d.html",
        "examples/hyperfocal_head_teapot_studio.html",
    ];

    let mut g_ok = 0usize;
    let mut d_ok = 0usize;
    let mut s_ok = 0usize;
    let mut h_ok = 0usize;
    let mut gaps: Vec<String> = Vec::new();

    for p in sc_games {
        let ok = fs::read_to_string(p).map_or(false, |src| {
            src.contains("EcstaticaHF")
                && src.contains("ecstatica_hf_fullview_cascade")
                && src.contains("ecstatica_hf_anim_focus_ease")
                && src.contains("ecstatica_hf_zbuf_")
                && (src.contains("ecstatica_hf_hair_marschner")
                    || src.contains("ecstatica_hf_exhaust_blackbody"))
        });
        if ok { g_ok += 1; } else { gaps.push(p.to_string()); }
    }
    let solis_ok = fs::read_to_string("src/solis_world.rs").map_or(false, |sw| {
        sw.contains("hf_anim_focus_ease_f32")
            && sw.contains("hf_ballistic_drag_pos")
            && sw.contains("hf_cantilever_sway_f32")
    }) && fs::read_to_string("crates/stackc-games/src/bin/solis_drift.rs").map_or(false, |sd| {
        sd.contains("EcstaticaHF")
            && (sd.contains("\"hf_full\":true") || sd.contains(r#"\"hf_full\":true"#))
            && (sd.contains("ecstatica_hf_unified"))
    });
    if solis_ok { g_ok += 1; } else { gaps.push("solis_drift".to_string()); }

    for p in sc_demos {
        let ok = fs::read_to_string(p).map_or(false, |src| {
            src.contains("ecstatica_hf_")
                && src.contains("ecstatica_hf_anim_focus_ease")
                && src.contains("ecstatica_hf_zbuf_")
                && (src.contains("ecstatica_hf_pbr_fullview")
                    || src.contains("ecstatica_hf_exhaust_blackbody")
                    || src.contains("ecstatica_hf_hair_marschner")
                    || src.contains("ecstatica_hf_view_lod"))
        });
        if ok { d_ok += 1; } else { gaps.push(p.to_string()); }
    }

    for p in rust_studios {
        let ok = fs::read_to_string(p).map_or(false, |src| {
            src.contains("EcstaticaHF")
                && src.contains("hf_anim_focus_ease_f32")
                && (src.contains("\"hf_full\":true") || src.contains(r#"\"hf_full\":true"#))
                && src.contains("ecstatica_hf_unified")
        });
        if ok { s_ok += 1; } else { gaps.push(p.to_string()); }
    }

    for p in html_demos {
        let ok = fs::read_to_string(p).map_or(false, |src| {
            src.contains("EcstaticaHF")
                && (src.contains("hfFullviewCascade") || src.contains("hf_fullview_cascade"))
                && src.contains("hfAnimFocusEase")
                && src.contains("hfZbufEncode")
        });
        if ok { h_ok += 1; } else { gaps.push(p.to_string()); }
    }

    let tot = g_ok + d_ok + s_ok + h_ok;
    let all_ok = gaps.is_empty() && tot == 22;
    return format!(
        "Y[{}]:ecstatica(all_apps)|{}|games={}/6|sc_demos={}/8|studios={}/2|html={}/6|total={}/22|gaps=[{}]",
        idx,
        if all_ok { "OK" } else { "ERR" },
        g_ok,
        d_ok,
        s_ok,
        h_ok,
        tot,
        gaps.join(",")
    );
}

struct DefaultStage1 {
    quad_err: f32,
    norm_err: f32,
    smin_ok: bool,
    pou_err: f64,
    game: GameState,
    cam: CameraFrame,
    rp: RenderParams,
    grid: TileGrid,
    stats: TileStats,
    horizon_hits: usize,
    max_terrain_t: f32,
    far_ok: bool,
    mountain_ok: bool,
    max_sil_jump: f32,
    view_ok: bool,
    sim: GameState,
    draft_sim: GameState,
    sim_ok: bool,
}

fn eval_default_stage1(pool: &ParallelPool) -> DefaultStage1 {
    let mut soa = EllipsoidSoA::with_capacity(4);
    let radii = [1.8f32, 0.85, 1.15];
    let center = [1.5f32, -0.4, 8.0];
    soa.push(EllipsoidDesc {
        center,
        radii,
        basis: [
            [0.8, 0.6, 0.0],
            [-0.48, 0.64, 0.6],
            [0.36, -0.48, 0.8],
        ],
        color: [0.9, 0.85, 0.8],
        rough: 0.3,
        metal: 0.0,
        sss: 0.2,
        emissive: 0.0,
        blend_k: 0.42,
        blend_group: 1,
        mat: MaterialKind::CeramicHull,
        cast_shadow: true,
    });

    let ro = [0.0f32, 0.0, 0.0];
    let rd = norm3([0.18, -0.05, 1.0]);
    let mut quad_err = 1.0f32;
    let mut norm_err = 1.0f32;
    if let Some((t0, t1)) = soa.ray_interval(0, ro, rd) {
        if t1 > t0 && t0 > 0.0 {
            let hit = add3(ro, mul3(rd, t0));
            let d = sub3(hit, center);
            let q = soa.transform_dir(0, d);
            quad_err = (dot3(q, q) - 1.0).abs();

            let (_sd_hit, n_an) = soa.sd_and_normal(0, hit);
            let eps = 1e-3f32;
            let gx = soa.sd_and_normal(0, add3(hit, [eps, 0.0, 0.0])).0
                - soa.sd_and_normal(0, sub3(hit, [eps, 0.0, 0.0])).0;
            let gy = soa.sd_and_normal(0, add3(hit, [0.0, eps, 0.0])).0
                - soa.sd_and_normal(0, sub3(hit, [0.0, eps, 0.0])).0;
            let gz = soa.sd_and_normal(0, add3(hit, [0.0, 0.0, eps])).0
                - soa.sd_and_normal(0, sub3(hit, [0.0, 0.0, eps])).0;
            let n_fd = norm3([gx, gy, gz]);
            norm_err = (1.0 - dot3(n_an, n_fd)).abs();
        }
    }

    let (d_eq, h_eq) = smin_hyperfocal(0.3, 0.3, 0.45, 1.22, 1.55);
    let (d_lo, _h_lo) = smin_hyperfocal(0.2, 0.6, 0.45, 1.22, 1.55);
    let smin_ok = d_eq < 0.3 && (h_eq - 0.5).abs() < 1e-4 && d_lo <= 0.2;
    let pou_err = compute_pou_error(1.22, 1.55);

    let mut game = GameState::new(0, 0);
    game.step(0.016, InputState::default());
    let cam = game.camera_frame(1280, 720);
    let rp = game.render_params(&cam);
    // pool supplied by caller
    let mut grid = TileGrid::new(1280, 720);
    grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
    grid.set_lanterns(&game.lanterns);
    grid.bin_scene(pool, &cam, &game.soa, &game.track, rp.sun_dir);
    let stats = grid.stats;

    let mut horizon_hits = 0usize;
    let mut near_hits = 0usize;
    let mut mid_hits = 0usize;
    let mut far_hits = 0usize;
    let mut max_terrain_t = 0.0f32;
    let mut min_mtn_luma = 1e9_f32;
    let mut max_mtn_luma = 0.0_f32;
    let hor_ro = [0.0f32, 14.0, 0.0];
    for yi in 0..24 {
        let yaw = (yi as f32) * (std::f32::consts::TAU / 24.0);
        let (sy, cy) = yaw.sin_cos();
        let dir_x = [cy, 0.0f32, sy];
        for pi in [0.015f32, 0.035, 0.055, 0.075, 0.095, 0.135] {
            let ray = norm3([dir_x[0], pi, dir_x[2]]);
            if let Some((t_hit, mcol)) = eval_distant_terrain(hor_ro, ray, FAR_VIEW_DIST, &rp) {
                horizon_hits += 1;
                if t_hit < 1150.0 {
                    near_hits += 1;
                } else if t_hit < 2450.0 {
                    mid_hits += 1;
                } else {
                    far_hits += 1;
                }
                if t_hit > max_terrain_t {
                    max_terrain_t = t_hit;
                }
                let luma = mcol[0] * 0.299 + mcol[1] * 0.587 + mcol[2] * 0.114;
                if luma < min_mtn_luma {
                    min_mtn_luma = luma;
                }
                if luma > max_mtn_luma {
                    max_mtn_luma = luma;
                }
            }
        }
    }
    let far_ok = FAR_VIEW_DIST >= 4800.0 && horizon_hits > 0 && max_terrain_t > 2000.0;
    let (mist_low, _) = hf_aerial_perspective_f32(3200.0, 2.0, rp.fog_density, rp.ecc, rp.focus);
    let (mist_high, aerial_high) = hf_aerial_perspective_f32(3200.0, 260.0, rp.fog_density, rp.ecc, rp.focus);
    let st_400 = hf_terrain_step_f32(400.0, 0.0, rp.focus);
    let st_1600 = hf_terrain_step_f32(1600.0, 0.0, rp.focus);
    let st_3600 = hf_terrain_step_f32(3600.0, 0.0, rp.focus);
    let mut t_march_chk = 40.0_f32;
    for _ in 0..36 {
        t_march_chk += hf_terrain_step_f32(t_march_chk, 0.0, rp.focus);
    }
    let mountain_ok = far_ok
        && near_hits > 0
        && mid_hits > 0
        && far_hits > 0
        && max_mtn_luma > min_mtn_luma * 1.35
        && mist_low > mist_high * 2.0
        && aerial_high <= 0.45
        && mist_high < 0.45
        && st_400 > 10.0
        && st_400 < 65.0
        && st_400 < st_1600
        && st_1600 < st_3600
        && t_march_chk >= 4800.0;

    // Silhouette continuity from cam.eye across 1 deg azimuth increments (zero bin-chopping glitches)
    let mut prev_top_y: Option<f32> = None;
    let mut max_sil_jump = 0.0_f32;
    let fwd_az = cam.fwd[2].atan2(cam.fwd[0]);
    for di in -45_isize..=45_isize {
        let ang = fwd_az + (di as f32).to_radians();
        let (sa, ca) = ang.sin_cos();
        let mut top_y = -0.02_f32;
        let mut y_scan = 0.0_f32;
        while y_scan <= 0.36 {
            let ray = norm3([ca, y_scan, sa]);
            if eval_distant_terrain(cam.eye, ray, FAR_VIEW_DIST, &rp).is_some() {
                top_y = y_scan;
            }
            y_scan += 0.006;
        }
        if let Some(py) = prev_top_y {
            let jump = (top_y - py).abs();
            if jump > max_sil_jump {
                max_sil_jump = jump;
            }
        }
        prev_top_y = Some(top_y);
    }
    let view_ok = max_sil_jump < 0.065;

    let mut sim = GameState::new(0, 0);
    let init_s = sim.kart_s;
    let init_comp = sim.companions[0].0;
    for _ in 0..40 {
        sim.step(
            0.016,
            InputState {
                throttle: 1.0,
                brake: 0.0,
                steer: 0.65,
                boost: true,
                drift: true,
            },
        );
    }
    let mut pad_sim = GameState::new(0, 0);
    pad_sim.kart_s = BOOST_PAD_S[0] - 0.004;
    pad_sim.kart_lat = 0.0;
    for _ in 0..16 {
        pad_sim.step(
            0.016,
            InputState { throttle: 1.0, brake: 0.0, steer: 0.0, boost: false, drift: false },
        );
    }
    let mut draft_sim = GameState::new(0, 0);
    let draft_gap = 12.0 / draft_sim.track.total_len.max(100.0);
    draft_sim.kart_s = (draft_sim.companions[0].0 - draft_gap).rem_euclid(1.0);
    draft_sim.kart_lat = draft_sim.companions[0].1;
    for _ in 0..12 {
        draft_sim.step(
            0.016,
            InputState { throttle: 1.0, brake: 0.0, steer: 0.0, boost: false, drift: false },
        );
    }
    let sim_ok = sim.speed_kmh > 105.0
        && sim.drift_slip.abs() > 0.05
        && sim.harmony_rings >= 1
        && (sim.boost_charge - 0.85).abs() > 1e-3
        && (sim.companions[0].0 - init_comp).abs() > 1e-4
        && (sim.kart_s - init_s).abs() > 1e-4
        && (1..=4).contains(&sim.race_pos)
        && sim.lap_time > 0.0
        && pad_sim.pad_boost_timer > 0.0
        && pad_sim.speed_kmh > 100.0
        && draft_sim.is_drafting
        && draft_sim.draft_intensity > 0.25;

    DefaultStage1 {
        quad_err,
        norm_err,
        smin_ok,
        pou_err,
        game,
        cam,
        rp,
        grid,
        stats,
        horizon_hits,
        max_terrain_t,
        far_ok,
        mountain_ok,
        max_sil_jump,
        view_ok,
        sim,
        draft_sim,
        sim_ok,
    }
}

struct DefaultPhysTrackClip {
    phys_ok: bool,
    elev_span: f32,
    track_ok: bool,
    sim_deck_y: f32,
    clip_ok: bool,
}

fn eval_default_physics_track_clip(
    game: &GameState,
    sim: &GameState,
    draft_sim: &GameState,
    cam: &CameraFrame,
) -> DefaultPhysTrackClip {
    // Physics verification: curb wall bounce + 3D kart-to-kart collision separation + crest hover-jump airtime + lateral momentum
    let mut curb_sim = GameState::new(0, 0);
    let mut saw_curb_hit = false;
    for _ in 0..120 {
        curb_sim.step(
            0.016,
            InputState { throttle: 1.0, brake: 0.0, steer: 1.0, boost: false, drift: false },
        );
        if curb_sim.just_hit_curb {
            saw_curb_hit = true;
            break;
        }
    }
    let (curb_node, _) = curb_sim.track.sample(curb_sim.kart_s);
    let curb_ok = saw_curb_hit && curb_sim.kart_lat.abs() <= (curb_node.half_w - 0.68) && curb_sim.lat_vel < 0.5;

    let mut bump_sim = GameState::new(0, 0);
    bump_sim.kart_s = bump_sim.companions[0].0;
    bump_sim.kart_lat = bump_sim.companions[0].1 + 0.25;
    let mut saw_bump = false;
    for _ in 0..3 {
        bump_sim.step(0.016, InputState::default());
        if bump_sim.just_bumped_kart {
            saw_bump = true;
        }
    }
    let (cn0, _) = bump_sim.track.sample(bump_sim.companions[0].0);
    let cp0 = add3(add3(cn0.pos, mul3(cn0.right, bump_sim.companions[0].1)), mul3(cn0.up, 0.84));
    let d_kart = sub3(bump_sim.kart_pos, cp0);
    let kart_sep = dot3(d_kart, d_kart).sqrt();
    let bump_ok = saw_bump && bump_sim.kart_bump_timer > 0.0 && kart_sep >= 1.75;

    let max_ci = game
        .track
        .nodes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.crest_k.partial_cmp(&b.1.crest_k).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut air_sim = GameState::new(0, 0);
    let launch_idx = (max_ci + TRACK_NODES - 4) % TRACK_NODES;
    air_sim.kart_s = (launch_idx as f32) / (TRACK_NODES as f32);
    air_sim.kart_speed_mps = 62.0;
    air_sim.kart_speed = 62.0 / air_sim.track.total_len.max(100.0);
    let mut air_ok = false;
    for _ in 0..25 {
        air_sim.step(
            0.016,
            InputState { throttle: 1.0, brake: 0.0, steer: 0.0, boost: true, drift: false },
        );
        if air_sim.is_airborne && air_sim.kart_air_y > 0.05 {
            air_ok = true;
            break;
        }
    }

    // Slope gravity test (coasting uphill vs downhill without throttle)
    let up_idx = game
        .track
        .nodes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.slope_y.partial_cmp(&b.1.slope_y).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let dn_idx = game
        .track
        .nodes
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.slope_y.partial_cmp(&b.1.slope_y).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut up_sim = GameState::new(0, 0);
    up_sim.zen_autopilot = false;
    up_sim.kart_s = (up_idx as f32) / (TRACK_NODES as f32);
    up_sim.kart_speed_mps = 40.0;
    up_sim.kart_speed = 40.0 / up_sim.track.total_len.max(100.0);
    let mut dn_sim = GameState::new(0, 0);
    dn_sim.zen_autopilot = false;
    dn_sim.kart_s = (dn_idx as f32) / (TRACK_NODES as f32);
    dn_sim.kart_speed_mps = 40.0;
    dn_sim.kart_speed = 40.0 / dn_sim.track.total_len.max(100.0);
    for _ in 0..20 {
        up_sim.step(0.016, InputState::default());
        dn_sim.step(0.016, InputState::default());
    }
    let slope_ok = dn_sim.kart_speed_mps > up_sim.kart_speed_mps + 1.5;

    // Aero downforce + 4-corner suspension load transfer (braking forward vs boost rearward) & ground clearance
    let mut brake_sim = GameState::new(0, 0);
    brake_sim.zen_autopilot = false;
    for _ in 0..12 {
        brake_sim.step(
            0.016,
            InputState { throttle: 0.0, brake: 1.0, steer: 0.0, boost: false, drift: false },
        );
    }
    let aero_ok = sim.aero_downforce > 0.5 && draft_sim.is_drafting;
    let brake_fwd_heavy = (brake_sim.corner_load[0] + brake_sim.corner_load[1])
        > (brake_sim.corner_load[2] + brake_sim.corner_load[3]);
    let boost_rear_heavy = (sim.corner_load[2] + sim.corner_load[3])
        > (sim.corner_load[0] + sim.corner_load[1]);
    let no_bottom_out = sim.corner_h.iter().all(|&h| h >= 0.20)
        && brake_sim.corner_h.iter().all(|&h| h >= 0.20);
    let susp_ok = brake_fwd_heavy && boost_rear_heavy && no_bottom_out;

    let phys_ok = curb_ok && bump_ok && air_ok && slope_ok && aero_ok && susp_ok && sim.lat_vel.abs() > 0.1;

    // Dynamic track geometry & terrain clearance verification
    let n_len = game.track.nodes.len();
    let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
    let (mut min_hw, mut max_hw) = (f32::MAX, f32::MIN);
    let mut max_bank = 0.0_f32;
    let mut min_cyclic_sep = f32::MAX;
    let mut terr_clip_ok = true;
    for i in 0..n_len {
        let a = &game.track.nodes[i];
        min_y = min_y.min(a.pos[1]);
        max_y = max_y.max(a.pos[1]);
        min_hw = min_hw.min(a.half_w);
        max_hw = max_hw.max(a.half_w);
        max_bank = max_bank.max(a.bank.abs());
        if a.pos[1] <= distant_terrain_height_exact(a.pos[0], a.pos[2]) + 2.0 {
            terr_clip_ok = false;
        }
        for j in (i + 17)..n_len {
            let cyc_d = (j - i).min(n_len - (j - i));
            if cyc_d > 16 {
                let b = &game.track.nodes[j];
                let dx = a.pos[0] - b.pos[0];
                let dz = a.pos[2] - b.pos[2];
                let sep = (dx * dx + dz * dz).sqrt();
                if sep < min_cyclic_sep {
                    min_cyclic_sep = sep;
                }
            }
        }
    }
    let elev_span = max_y - min_y;
    let track_ok = n_len == TRACK_NODES
        && game.track.total_len >= 1500.0
        && elev_span >= 18.0
        && (max_hw - min_hw) >= 1.2
        && max_bank >= 0.22
        && min_cyclic_sep >= 14.0;

    // Clipping verification: camera clip-guard (water/deck/solids), scarf, wake particles, 6-plane frustum, terrain clearance
    let mut cam_clip_ok = true;
    for cm in 0..4 {
        let mut cg = GameState::new(0, cm);
        cg.cam_orbit_pitch = -2.5;
        cg.step(0.016, InputState::default());
        let cf = cg.camera_frame(1280, 720);
        if cf.eye[1] < 0.72 {
            cam_clip_ok = false;
        }
        let skip_lo = cg.static_ellip_count.min(cg.soa.count);
        let skip_hi = cg.player_ellip_end.min(cg.soa.count);
        for i in 0..cg.soa.count {
            if i >= skip_lo && i < skip_hi {
                continue;
            }
            let mat = cg.soa.mat_id[i];
            if cg.soa.emissive[i] >= 0.8 || mat == MaterialKind::CloudMist as u8 || mat == MaterialKind::PlasmaRing as u8 {
                continue;
            }
            if cg.soa.sd_only(i, cf.eye) < 0.12 {
                cam_clip_ok = false;
            }
        }
    }
    let (sn, _) = sim.track.sample(sim.kart_s);
    let sim_deck_y = (sn.pos[1] + sim.kart_lat * sn.right[1]).max(0.15);
    let scarf_ok = sim.scarf_pts.iter().all(|p| p[1] >= sim_deck_y + 0.20 && p[1] >= 0.30);
    let wake_ok = (0..sim.wake_particles.count)
        .all(|i| sim.wake_particles.py[i] >= 0.10 && sim.wake_particles.py[i] >= sim_deck_y + 0.06);
    let frustum_ok = NEAR_CLIP >= 0.05
        && NEAR_CLIP <= 0.25
        && !cam.point_in_frustum(sub3(cam.eye, cam.fwd), 0.0)
        && !cam.point_in_frustum(add3(cam.eye, mul3(cam.fwd, FAR_VIEW_DIST + 50.0)), 0.0)
        && cam.point_in_frustum(add3(cam.eye, mul3(cam.fwd, 10.0)), 0.0);
    let clip_ok = cam_clip_ok && scarf_ok && wake_ok && frustum_ok && terr_clip_ok;
    DefaultPhysTrackClip {
        phys_ok,
        elev_span,
        track_ok,
        sim_deck_y,
        clip_ok,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_default_bench_and_prof(
    mode: &str,
    pool: &ParallelPool,
    game: &GameState,
    cam: &CameraFrame,
    rp: &RenderParams,
    max_sil_jump: f32,
    mut view_ok: bool,
    score_rgba_fn: fn(usize, usize, &[u8]) -> usize,
) -> (String, bool, bool, bool, bool) {
    let mut bench_part = String::new();
    let mut water_hf_ok = true;
    let mut mood_ok = true;
    let mut lut_ok = true;
    let is_deep = mode.eq_ignore_ascii_case("deep");
    let is_prof = mode.eq_ignore_ascii_case("profile") || is_deep;
    if mode.eq_ignore_ascii_case("bench") || is_prof {
if mode.eq_ignore_ascii_case("bench") || is_prof {
    let mut bench_grid = TileGrid::new(1280, 720);
    bench_grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
    let p1 = ParallelPool::new(Some(1));
    let mut r1 = CpuEcstaticaRenderer::new(1280, 720);
    let st1 = r1.render_parallel_with_tsplines(
        &p1,
        cam,
        &game.tsplines,
        &game.track,
        &mut bench_grid,
        rp,
        &game.lanterns,
        None,
    );
    let mut t4_str = String::new();
    if is_deep {
        let p4 = ParallelPool::new(Some(4));
        let mut r4 = CpuEcstaticaRenderer::new(1280, 720);
        let st4 = r4.render_parallel_with_tsplines(
            &p4,
            cam,
            &game.tsplines,
            &game.track,
            &mut bench_grid,
            rp,
            &game.lanterns,
            None,
        );
        t4_str = format!("|4T={:.1}ms", st4.total_ms);
    }
    let mut r_n = CpuEcstaticaRenderer::new(1280, 720);
    let _ = r_n.render_parallel_with_tsplines(
        pool,
        cam,
        &game.tsplines,
        &game.track,
        &mut bench_grid,
        rp,
        &game.lanterns,
        None,
    );
    let st_n = r_n.render_parallel_with_tsplines(
        pool,
        cam,
        &game.tsplines,
        &game.track,
        &mut bench_grid,
        rp,
        &game.lanterns,
        None,
    );
    let speedup = st1.total_ms / st_n.total_ms.max(0.01);
    lut_ok = r_n.cloud_lut().is_populated();
    bench_part = format!(
        "|1T={:.1}ms{}|NT={:.1}ms(bin={:.1},shade={:.1},dof={:.1},post={:.1})|speedup={:.2}x|empty={:.1}%|interp4={:.1}%|max_tile={:.2}ms|px=[sky:{:.0}%,wtr:{:.0}%,rd:{:.0}%,el:{:.0}%]",
        st1.total_ms, t4_str, st_n.total_ms, st_n.bin_ms, st_n.shade_ms, st_n.dof_ms, st_n.post_ms, speedup, st_n.empty_tile_pct, st_n.interp4x4_pct, st_n.max_tile_ms, st_n.px_sky_pct, st_n.px_water_pct, st_n.px_road_pct, st_n.px_ellip_pct
    );
    if is_prof {
        let mut sum_hf = 0.0_f64;
        let mut cnt_hf = 0usize;
        for py in 430..620 {
            for px in 920..1240 {
                let i0 = (py * 1280 + px) * 4;
                let i1 = i0 + 4;
                let l0 = (r_n.rgba8[i0] as f64 * 0.299 + r_n.rgba8[i0 + 1] as f64 * 0.587 + r_n.rgba8[i0 + 2] as f64 * 0.114) / 255.0;
                let l1 = (r_n.rgba8[i1] as f64 * 0.299 + r_n.rgba8[i1 + 1] as f64 * 0.587 + r_n.rgba8[i1 + 2] as f64 * 0.114) / 255.0;
                sum_hf += (l0 - l1).abs();
                cnt_hf += 1;
            }
        }
        let water_hf = sum_hf / (cnt_hf.max(1) as f64);
        water_hf_ok = water_hf < 0.004;

        // Verify upper-horizon mountain contrast & clean left-lagoon water continuity (zero horizontal seam jumps)
        let mut min_hl = 1.0_f64;
        let mut max_hl = 0.0_f64;
        for py in (220..360).step_by(4) {
            for px in (80..1200).step_by(16) {
                let i0 = (py * 1280 + px) * 4;
                let l = (r_n.rgba8[i0] as f64 * 0.299 + r_n.rgba8[i0 + 1] as f64 * 0.587 + r_n.rgba8[i0 + 2] as f64 * 0.114) / 255.0;
                if l < min_hl { min_hl = l; }
                if l > max_hl { max_hl = l; }
            }
        }
        let hor_contrast = max_hl - min_hl;
        let mut prev_wl: Option<f64> = None;
        let mut max_w_row_jump = 0.0_f64;
        for py in 390..540 {
            let mut sum_wl = 0.0_f64;
            for px in 120..420 {
                let i0 = (py * 1280 + px) * 4;
                sum_wl += (r_n.rgba8[i0] as f64 * 0.299 + r_n.rgba8[i0 + 1] as f64 * 0.587 + r_n.rgba8[i0 + 2] as f64 * 0.114) / 255.0;
            }
            let wl = sum_wl / 300.0;
            if let Some(pwl) = prev_wl {
                let j = (wl - pwl).abs();
                if j > max_w_row_jump { max_w_row_jump = j; }
            }
            prev_wl = Some(wl);
        }
        view_ok = view_ok && hor_contrast > 0.08 && max_w_row_jump < 0.035;
        bench_part.push_str(&format!(
            "|water_hf={:.4}|sil_jump={:.3}|hor_c={:.2}",
            water_hf, max_sil_jump, hor_contrast
        ));
    }
    if is_deep {
        let mut m_scores = [0usize; 4];
        let mut r_m = CpuEcstaticaRenderer::new(640, 360);
        let mut g_m = TileGrid::new(640, 360);
        for mi in 0..4 {
            let mut gm = GameState::new(mi, 0);
            gm.step(0.016, InputState::default());
            let mc = gm.camera_frame(640, 360);
            let mrp = gm.render_params(&mc);
            g_m.set_volumes(&gm.exhaust_plumes, &gm.vol_particulates);
            let _ = r_m.render_parallel_with_tsplines(pool, &mc, &gm.tsplines, &gm.track, &mut g_m, &mrp, &gm.lanterns, None);
            m_scores[mi] = score_rgba_fn(640, 360, &r_m.rgba8);
        }
        mood_ok = m_scores[0] >= 88 && m_scores[2] >= 88;
        bench_part.push_str(&format!(
            "|mood_scores=[{},{},{},{}]",
            m_scores[0], m_scores[1], m_scores[2], m_scores[3]
        ));
    }
}
    }
    (bench_part, water_hf_ok, mood_ok, lut_ok, view_ok)
}

fn eval_default_tail_and_format(
    mode: &str,
    idx: usize,
    s1: DefaultStage1,
    ptc: DefaultPhysTrackClip,
    bench_part: String,
    water_hf_ok: bool,
    mood_ok: bool,
    lut_ok: bool,
    inspect_bmp_fn: fn(&Path) -> Result<String, String>,
) -> String {
    let DefaultStage1 {
        quad_err,
        norm_err,
        smin_ok,
        pou_err,
        game,
        cam: _,
        rp: _,
        grid,
        stats,
        horizon_hits,
        max_terrain_t,
        far_ok,
        mountain_ok,
        max_sil_jump: _,
        view_ok,
        sim,
        draft_sim: _,
        sim_ok,
    } = s1;
    let DefaultPhysTrackClip { phys_ok, elev_span, track_ok, sim_deck_y, clip_ok } = ptc;
    let mut vis_scores = Vec::new();
    for (tag, p) in [
        ("m", "games/solis_drift_morning.bmp"),
        ("t", "games/solis_drift_twilight.bmp"),
    ] {
        let path = Path::new(p);
        if path.exists() {
            match inspect_bmp_fn(path) {
                Ok(line) => {
                    let sc = line
                        .split('|')
                        .find_map(|k| k.strip_prefix("score="))
                        .unwrap_or("?");
                    let vd = line
                        .split('|')
                        .find_map(|k| k.strip_prefix("verdict="))
                        .unwrap_or("?");
                    vis_scores.push(format!("{}:{}({})", tag, sc, vd));
                }
                Err(_) => vis_scores.push(format!("{}:ERR", tag)),
            }
        }
    }
    let vis_part = if vis_scores.is_empty() {
        String::new()
    } else {
        format!("|vis=[{}]", vis_scores.join(","))
    };

    let part_ok = game.field_controllers.len() >= 6
        && game.field_controllers.iter().any(|c| c.kind == FieldControllerKind::BoundaryDeflector)
        && game.wake_particles.count >= 36
        && game.last_field_diag.div_after <= game.last_field_diag.div_before
        && game.last_field_diag.pou_err <= 1e-15
        && sim.last_field_diag.div_after <= sim.last_field_diag.div_before;

    let rivals_dyn_ok = sim.rivals.iter().all(|r| {
        r.speed_mps > 18.0
            && r.aero_downforce > 0.15
            && r.corner_load.iter().all(|&l| (0.15..=2.6).contains(&l))
            && r.corner_h.iter().all(|&h| h >= 0.18)
    });
    let mut rivals_sep_ok = true;
    for (a, b) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let dr = sub3(sim.rivals[a].pos, sim.rivals[b].pos);
        if dot3(dr, dr).sqrt() < 1.5 {
            rivals_sep_ok = false;
        }
    }
    let rivals_ok = rivals_dyn_ok && rivals_sep_ok;

    let (sig_core, mach_core, sub_core) = hf_plume_converge_transmittance(0.22, 0.10, 1.6, 1.22, 1.55);
    let (sig_edge, _, _) = hf_plume_converge_transmittance(0.22, 0.90, 1.6, 1.22, 1.55);
    let plume_ok = game.exhaust_plumes.len() >= 9
        && sim.exhaust_plumes.len() >= 9
        && game.vol_particulates.len() >= 24
        && sim.vol_particulates.len() >= 24
        && game.field_controllers.iter().any(|c| c.kind == FieldControllerKind::ConvergingNozzle)
        && sig_core.is_finite()
        && sig_core > sig_edge
        && mach_core > 0.2
        && sub_core > 0.05;

    let (ray_zen, mie_fwd, oz_zen) = hf_sky_scatter_transmittance(0.95, 0.90, 1.22, 1.55);
    let (ray_hz, mie_side, oz_hz) = hf_sky_scatter_transmittance(0.05, 0.0, 1.22, 1.55);
    let sky_ok = lut_ok
        && ray_zen > ray_hz
        && oz_hz > oz_zen
        && mie_fwd > mie_side
        && ray_zen.is_finite()
        && mie_fwd.is_finite();

    let (agg_near, groove_polish, _) = hf_road_micro_relief(0.10, 0.28, 6.0, 1.22, 1.55);
    let (agg_far, _, kerb_wave) = hf_road_micro_relief(0.0008, 0.96, 180.0, 1.22, 1.55);
    let (_, _, kerb_near) = hf_road_micro_relief(0.0008, 0.96, 5.0, 1.22, 1.55);
    let road_ok = agg_near > agg_far
        && groove_polish > 0.70
        && kerb_near.abs().max(kerb_wave.abs()) >= 0.0
        && kerb_near.is_finite()
        && sim.road_rumble.is_finite();

    let (hair_r, hair_trt) = hf_hair_marschner_lobe(0.08, 0.35, 1.22, 1.55);
    let has_hair_mat = (0..game.soa.count).any(|i| game.soa.mat_id[i] == MaterialKind::HairAniso as u8);
    let pt_moved = (sim.ponytail_main[7][0] - game.ponytail_main[7][0]).abs()
        + (sim.ponytail_main[7][2] - game.ponytail_main[7][2]).abs();
    let pt_no_clip = sim.ponytail_main.iter().all(|p| p[1] >= sim_deck_y + 0.20)
        && sim.ponytail_sub_l.iter().all(|p| p[1] >= sim_deck_y + 0.20)
        && sim.ponytail_sub_r.iter().all(|p| p[1] >= sim_deck_y + 0.20);
    let hair_ok = has_hair_mat && hair_r > 0.5 && hair_trt > 0.1 && pt_moved > 0.5 && pt_no_clip;

    let inv_af = 1.0 / 1.55_f32.asinh().max(1e-4);
    let (dl_sig, dl_mach, dl_temp, dl_shear) = hf_exhaust_de_laval_fast(0.16, 0.05, 1.8, 1.22, 1.55, inv_af);
    let c_cool = hf_exhaust_blackbody_rgb(0.20);
    let c_hot = hf_exhaust_blackbody_rgb(dl_temp);
    let exhaust_ok = plume_ok
        && dl_sig > 0.45
        && dl_mach > 0.10
        && dl_shear > 0.05
        && (c_hot[0] + c_hot[1] + c_hot[2]) > (c_cool[0] + c_cool[1] + c_cool[2]);

    let mut asinh_max_err = 0.0_f32;
    for &xv in &[-8.0_f32, -2.5, -0.7, 0.0, 0.4, 1.55, 4.0, 8.0] {
        let err = (hf_asinh_fast_f32(xv) - xv.asinh()).abs();
        if err > asinh_max_err {
            asinh_max_err = err;
        }
    }
    let lod0 = hf_view_lod_f32(0.0, 1.22, 1.55);
    let lod1 = hf_view_lod_f32(40.0, 1.22, 1.55);
    let lod2 = hf_view_lod_f32(400.0, 1.22, 1.55);
    let lod3 = hf_view_lod_f32(FAR_VIEW_DIST, 1.22, 1.55);
    let c32 = HfFocusCacheF32::new(1.22, 1.55, 0.32);
    let lanes = [0.1_f32, 0.35, 0.65, 0.9];
    let w4x = tspline_hyperfocal_weights_4x(lanes, &c32);
    let mut w4x_ok = true;
    for (li, &u) in lanes.iter().enumerate() {
        let sum = w4x[li][0] + w4x[li][1] + w4x[li][2] + w4x[li][3];
        let s_ref = tspline_hyperfocal_weights_f32_cached(u, &c32);
        let diff = (w4x[li][0] - s_ref[0]).abs() + (w4x[li][1] - s_ref[1]).abs();
        if (sum - 1.0).abs() >= 1e-6 || diff >= 1e-6 {
            w4x_ok = false;
        }
    }
    let wet_graz = hf_wet_asphalt_fresnel(0.12, 0.9, 1.22, 1.55);
    let wet_steep = hf_wet_asphalt_fresnel(0.85, 0.9, 1.22, 1.55);
    let wet_unpol = hf_wet_asphalt_fresnel(0.12, 0.1, 1.22, 1.55);
    let hf_opt_ok = asinh_max_err < 1e-4
        && lod0 > lod1
        && lod1 > lod2
        && lod2 > lod3
        && lod3 > 0.0
        && w4x_ok
        && wet_graz > wet_steep
        && wet_graz > wet_unpol
        && (0.0..=0.6).contains(&wet_graz);

    let (mw_near, fc_near, tier_near) = hf_fullview_cascade_f32(0.08, NEAR_CLIP, FAR_VIEW_DIST, 1.22, 1.55);
    let (mw_mid, fc_mid, tier_mid) = hf_fullview_cascade_f32(45.0, NEAR_CLIP, FAR_VIEW_DIST, 1.22, 1.55);
    let (_mw_early_far, fc_early_far, tier_early_far) = hf_fullview_cascade_f32(600.0, NEAR_CLIP, FAR_VIEW_DIST, 1.22, 1.55);
    let (_mw_far, fc_far, tier_far) = hf_fullview_cascade_f32(3600.0, NEAR_CLIP, FAR_VIEW_DIST, 1.22, 1.55);
    let rel_near = hf_macro_relief_f32([1.2, 0.7, 2.3], 0.8, NEAR_CLIP);
    let rel_far = hf_macro_relief_f32([1.2, 0.7, 2.3], 25.0, NEAR_CLIP);
    let fullview_ok = NEAR_CLIP <= 0.055
        && (FAR_VIEW_DIST / NEAR_CLIP) >= 95_000.0
        && mw_near > 0.85
        && mw_mid < mw_near
        && fc_near == 0.0
        && fc_mid == 0.0
        && fc_early_far > 0.0
        && fc_early_far < fc_far
        && tier_near == -1
        && tier_mid == 0
        && tier_early_far == 1
        && tier_far == 1
        && rel_near.abs() > 1e-4
        && rel_far == 0.0;
    let swar_bt_ok = (grid.swar_bt_culled + grid.swar_bt_inside) <= game.soa.count
        && game.soa.count > 0
        && grid.ellip_cam_tmin.len() == game.soa.count;

    let ok = quad_err < 1e-4
        && norm_err < 1e-4
        && smin_ok
        && pou_err <= 1e-15
        && stats.cull_save_pct >= 0.0
        && far_ok
        && mountain_ok
        && view_ok
        && sim_ok
        && phys_ok
        && clip_ok
        && track_ok
        && part_ok
        && rivals_ok
        && plume_ok
        && sky_ok
        && road_ok
        && hair_ok
        && exhaust_ok
        && hf_opt_ok
        && fullview_ok
        && swar_bt_ok
        && water_hf_ok
        && mood_ok;
    let status = if ok { "OK" } else { "ERR" };
    format!(
        "Y[{}]:ecstatica({})|{}|ellips={}|track_len={:.0}|elev={:.1}|track_ok={}|far={:.0}|horizon_hits={}|max_t={:.1}|avg_ellip_tile={:.2}|cull_save={:.1}%|mountain_ok={}|view_ok={}|fullview_ok={}|swar_bt_ok={}|sim_ok={}|phys_ok={}|clip_ok={}|part_ok={}|rivals_ok={}|plume_ok={}|sky_ok={}|road_ok={}|hair_ok={}|exhaust_ok={}|hf_opt_ok={}|g_lat={:.2}|downf={:.2}|quad_err={:.2e}|norm_err={:.2e}|pou={:.2e}{}{}",
        idx,
        mode,
        status,
        game.soa.count,
        game.track.total_len,
        elev_span,
        track_ok,
        FAR_VIEW_DIST,
        horizon_hits,
        max_terrain_t,
        stats.avg_ellips_tile,
        stats.cull_save_pct,
        mountain_ok,
        view_ok,
        fullview_ok,
        swar_bt_ok,
        sim_ok,
        phys_ok,
        clip_ok,
        part_ok,
        rivals_ok,
        plume_ok,
        sky_ok,
        road_ok,
        hair_ok,
        exhaust_ok,
        hf_opt_ok,
        sim.g_force_lat.abs(),
        sim.aero_downforce,
        quad_err,
        norm_err,
        pou_err,
        bench_part,
        vis_part
    )
}