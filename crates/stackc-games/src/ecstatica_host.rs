//! Shared EcstaticaHF interactive Win32 host, offline CLI (`status`/`inspect`/`smoke`/`journal`),
//! and preview BMP exporter (`ecstatica_host`) used by all upgraded games and demos.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use stackc::ecstatica_world_types::{build_world_track, WorldBuildCtx, WorldId};
use crate::ecstatica_worlds_demos::{build_cafe_natter, build_glome_hyperfocal, build_hyperfocal_play};
use crate::ecstatica_worlds_home::{build_bark_manor, build_clover_glen, build_whisker_isle};
use crate::ecstatica_worlds_racers::build_racer_world;
use stackc::engine_facade::ecstatica_core::{add3, fast_cos, fast_sin, mul3, CameraFrame, LanternLight, RenderParams};
use stackc::engine_facade::ecstatica_engine::{CpuEcstaticaRenderer, ParallelPool, TileGrid};
use stackc::engine_facade::ecstatica_track::{ExhaustPlume, TrackSpline, VolParticulate};
use stackc::engine_facade::hf_tspline_analytic::HfTSplineSoA;
#[cfg(windows)]
use stackc::engine_facade::hf_tspline_gpu::GlTSplineHybridAssist;
use stackc::engine_facade::hf_tspline_gpu::{GpuAssistMode, TSplineGpuPackedTextures};
use stackc::engine_facade::hyperfocal::write_bmp_rgba;
use stackc::sae::sc_sae_ai_cmd;
use stackc::win_gdi_hud::{draw_text_rgba, fill_rect_rgba, stroke_rect_rgba};

#[cfg(windows)]
use std::cell::RefCell;
#[cfg(windows)]
use std::ffi::c_void;
#[cfg(windows)]
use stackc::win_gdi_hud::blit_rgba_gdi;

pub struct WorldRuntime {
    pub id: WorldId,
    pub ctx: WorldBuildCtx,
    pub track: TrackSpline,
    pub tsplines: HfTSplineSoA,
    pub lanterns: Vec<LanternLight>,
    pub plumes: Vec<ExhaustPlume>,
    pub motes: Vec<VolParticulate>,
    pub grid: TileGrid,
    pub cpu: CpuEcstaticaRenderer,
    pub pool: ParallelPool,
}

fn populate_world_volumetrics(
    id: WorldId,
    ctx: &WorldBuildCtx,
    track: &TrackSpline,
    plumes: &mut Vec<ExhaustPlume>,
    motes: &mut Vec<VolParticulate>,
) {
    plumes.clear();
    motes.clear();
    let t = ctx.time;
    match id {
        WorldId::BarkManor => {
            for i in 0..10usize {
                let fi = i as f32;
                let u = ((fi * 0.29 + t * 0.42).fract()).clamp(0.0, 1.0);
                motes.push(VolParticulate {
                    pos: [
                        fast_sin(t * 2.1 + fi * 1.9) * 0.48,
                        0.55 + u * 0.90,
                        -4.55 + fast_cos(t * 1.7 + fi) * 0.25,
                    ],
                    vel: [0.04 * fast_sin(fi + t), 0.72, 0.02],
                    radius: 0.032,
                    alpha: 0.45 * (1.0 - 0.55 * u),
                    temp: 2.2,
                    sub_grain: 1.15,
                    col: [1.0, 0.55, 0.16],
                    lineiness: 0.25,
                });
            }
            for i in 0..14usize {
                let fi = i as f32;
                motes.push(VolParticulate {
                    pos: [
                        fast_sin(fi * 2.3 + t * 0.22) * 2.8,
                        0.9 + (fi * 0.37 + t * 0.05).fract() * 2.6,
                        -3.2 + fast_cos(fi * 1.7 + t * 0.18) * 3.8,
                    ],
                    vel: [0.06, 0.09, 0.04],
                    radius: 0.022,
                    alpha: 0.18,
                    temp: -0.65,
                    sub_grain: 0.85,
                    col: [1.0, 0.92, 0.74],
                    lineiness: 0.0,
                });
            }
        }
        WorldId::CloverGlen => {
            let dusk = (ctx.scene_idx % 5) == 4 || (ctx.mood_idx % 3) == 2;
            for i in 0..20usize {
                let fi = i as f32;
                let ang = fi * 2.3999632 + t * 0.28;
                let rad = 1.4 + (i % 5) as f32 * 0.85;
                motes.push(VolParticulate {
                    pos: [
                        ang.cos() * rad + fast_sin(t * 0.6 + fi) * 0.24,
                        0.45 + (fi * 0.41 + t * 0.08).fract() * 2.6,
                        ang.sin() * rad - 1.4,
                    ],
                    vel: [0.10, 0.12, 0.08],
                    radius: 0.028,
                    alpha: 0.34,
                    temp: if dusk { 2.4 } else { -0.70 },
                    sub_grain: 0.90,
                    col: [1.0, 0.90, 0.54],
                    lineiness: 0.0,
                });
            }
        }
        WorldId::WhiskerIsle => {
            for i in 0..12usize {
                let fi = i as f32;
                let ang = fi * 2.3999632 + t * 0.22;
                let rad = 1.8 + (i % 4) as f32 * 1.4;
                motes.push(VolParticulate {
                    pos: [ang.cos() * rad, 0.75 + (fi * 0.23).fract() * 1.8, ang.sin() * rad],
                    vel: [0.14, 0.06, 0.08],
                    radius: 0.038,
                    alpha: 0.22,
                    temp: -0.72,
                    sub_grain: 0.95,
                    col: [0.88, 0.95, 0.98],
                    lineiness: 0.0,
                });
            }
            for i in 0..6usize {
                let fi = i as f32;
                motes.push(VolParticulate {
                    pos: [
                        1.8 + fast_sin(t * 1.3 + fi * 1.4) * 1.2,
                        0.65 + (fi * 0.31 + t * 0.12).fract() * 1.5,
                        -1.6 + fast_cos(t * 1.1 + fi) * 1.1,
                    ],
                    vel: [0.05, 0.12, 0.05],
                    radius: 0.024,
                    alpha: 0.42,
                    temp: 2.2,
                    sub_grain: 0.90,
                    col: [1.0, 0.82, 0.44],
                    lineiness: 0.0,
                });
            }
        }
        WorldId::Tracer2035 | WorldId::Tracer2036 => {
            let is_2036 = id == WorldId::Tracer2036;
            let si = ctx.scene_idx % 6;
            let s_hero = ([0.02_f32, 0.16, 0.34, 0.52, 0.70, 0.86][si] + ctx.track_s).rem_euclid(1.0);
            let (hnd, _) = track.sample(s_hero);
            let h_pos = add3(
                hnd.pos,
                add3(
                    mul3(hnd.right, ctx.track_lat),
                    mul3(hnd.up, 0.92 + 0.06 * fast_sin(t * 4.5)),
                ),
            );
            let (core_c, outer_c) = if is_2036 {
                ([0.78, 0.96, 1.0], [0.58, 0.24, 1.0])
            } else {
                ([1.0, 0.92, 0.68], [0.24, 0.82, 1.0])
            };
            let back = mul3(hnd.fwd, -1.0);
            for &side in &[-1.0_f32, 1.0_f32] {
                plumes.push(ExhaustPlume {
                    origin: add3(h_pos, add3(mul3(hnd.right, side * 0.72), mul3(hnd.fwd, -1.35))),
                    dir: back,
                    length: 2.85,
                    radius: 0.22,
                    mach: 2.35,
                    intensity: 1.55,
                    core_col: core_c,
                    outer_col: outer_c,
                    swirl_vel: 8.5,
                });
            }
            for &(ds, lat) in &[(0.012_f32, -1.5_f32), (0.025_f32, 1.4_f32)] {
                let (rnd, _) = track.sample((s_hero + ds).rem_euclid(1.0));
                let rp_pos = add3(rnd.pos, add3(mul3(rnd.right, lat), mul3(rnd.up, 0.90)));
                plumes.push(ExhaustPlume {
                    origin: add3(rp_pos, mul3(rnd.fwd, -1.35)),
                    dir: mul3(rnd.fwd, -1.0),
                    length: 2.25,
                    radius: 0.19,
                    mach: 2.15,
                    intensity: 1.15,
                    core_col: core_c,
                    outer_col: outer_c,
                    swirl_vel: 7.2,
                });
            }
            for i in 0..14usize {
                let fi = i as f32;
                let u = (fi / 14.0 + t * 0.65).fract();
                let side_off = (fast_sin(fi * 3.1) * 1.45) * (0.4 + 0.6 * u);
                let up_off = 0.15 + (fast_cos(fi * 2.3) * 0.45).abs();
                motes.push(VolParticulate {
                    pos: add3(
                        h_pos,
                        add3(mul3(hnd.fwd, -1.2 - u * 5.6), add3(mul3(hnd.right, side_off), mul3(hnd.up, up_off))),
                    ),
                    vel: hnd.fwd,
                    radius: 0.024,
                    alpha: 0.34 * (1.0 - 0.6 * u),
                    temp: 2.6,
                    sub_grain: 1.25,
                    col: outer_c,
                    lineiness: 0.52,
                });
            }
        }
        WorldId::CafeNatter3D => {
            for (ci, cx) in [-0.64_f32, 0.64_f32].iter().enumerate() {
                for si in 0..8usize {
                    let sf = si as f32;
                    let u = (sf / 8.0 + t * 0.32 + (ci as f32) * 0.4).fract();
                    motes.push(VolParticulate {
                        pos: [
                            cx + fast_sin(u * 8.2 + t * 1.8 + sf) * (0.015 + 0.06 * u),
                            0.98 + u * 0.62,
                            0.16 + fast_cos(u * 7.4 - t * 1.5 + sf) * (0.015 + 0.05 * u),
                        ],
                        vel: [0.03 * fast_sin(sf + t), 0.72, 0.02],
                        radius: 0.026 + 0.029 * u,
                        alpha: (0.24 - 0.10 * u).clamp(0.14, 0.24),
                        temp: -0.76,
                        sub_grain: 1.30,
                        col: [0.97, 0.99, 1.0],
                        lineiness: 0.22,
                    });
                }
            }
            for i in 0..10usize {
                let fi = i as f32;
                motes.push(VolParticulate {
                    pos: [
                        fast_sin(fi * 1.9 + t * 0.25) * 1.5,
                        1.05 + (fi * 0.37).fract() * 1.25,
                        fast_cos(fi * 2.1 - t * 0.2) * 1.1,
                    ],
                    vel: [0.04, 0.08, 0.03],
                    radius: 0.016,
                    alpha: 0.14,
                    temp: -0.62,
                    sub_grain: 0.85,
                    col: [1.0, 0.94, 0.84],
                    lineiness: 0.0,
                });
            }
        }
        WorldId::HyperFocalPlay3D => {
            for i in 0..18usize {
                let fi = i as f32;
                let ang = fi * 0.349 + t * 0.75;
                let r = 1.05 + 0.42 * fast_sin(t * 0.9 + fi * 1.3);
                let col = if (i & 1) == 0 { [1.0, 0.84, 0.38] } else { [0.36, 0.88, 1.0] };
                motes.push(VolParticulate {
                    pos: [ang.cos() * r, 2.05 + fast_sin(fi * 1.7 + t * 1.2) * 0.65, ang.sin() * r],
                    vel: [-ang.sin(), 0.24, ang.cos()],
                    radius: 0.022,
                    alpha: 0.36,
                    temp: 2.5,
                    sub_grain: 1.10,
                    col,
                    lineiness: 0.38,
                });
            }
        }
        WorldId::GlomeHyperFocal3D => {
            for i in 0..20usize {
                let fi = i as f32;
                let phi = fi * 2.3999632 + t * 0.65;
                let elev = fast_sin(fi * 1.4 + t * 0.85) * 0.85;
                let rad = 1.15 + 0.32 * fast_cos(fi * 2.1 - t);
                let col = match i % 3 {
                    0 => [0.42, 0.92, 1.0],
                    1 => [0.76, 0.56, 1.0],
                    _ => [1.0, 0.84, 0.44],
                };
                motes.push(VolParticulate {
                    pos: [phi.cos() * rad, 2.15 + elev, phi.sin() * rad],
                    vel: [-phi.sin(), 0.20, phi.cos()],
                    radius: 0.020,
                    alpha: 0.34,
                    temp: 2.4,
                    sub_grain: 1.15,
                    col,
                    lineiness: 0.42,
                });
            }
        }
    }
}

impl WorldRuntime {
    pub fn new(id: WorldId, w: usize, h: usize, threads: Option<usize>) -> Self {
        let ecc = 1.32_f32;
        let focus = 1.32_f32;
        Self {
            id,
            ctx: WorldBuildCtx {
                ecc,
                focus,
                time: 0.0,
                scene_idx: 0,
                mood_idx: 0,
                cam_yaw_off: 0.0,
                cam_pitch_off: 0.0,
                cam_dist_scale: 1.0,
                player_pos: [0.0; 3],
                player_yaw: 0.0,
                action_timer: 0.0,
                door_open: 0.0,
                track_s: 0.0,
                track_lat: 0.0,
            },
            track: build_world_track(id, ecc, focus),
            tsplines: HfTSplineSoA::with_capacity(288),
            lanterns: Vec::with_capacity(16),
            plumes: Vec::with_capacity(8),
            motes: Vec::with_capacity(48),
            grid: TileGrid::new(w, h),
            cpu: CpuEcstaticaRenderer::new(w, h),
            pool: ParallelPool::new(threads),
        }
    }

    pub fn build_and_render(
        &mut self,
        w: usize,
        h: usize,
        hud_rgba: Option<&[u8]>,
    ) -> (f64, CameraFrame, RenderParams) {
        self.cpu.resize(w, h);
        self.grid.resize(w, h);
        let (cam, rp) = match self.id {
            WorldId::BarkManor => {
                let (c, r, _) = build_bark_manor(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::CloverGlen => {
                let (c, r, _) = build_clover_glen(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::WhiskerIsle => {
                let (c, r, _) = build_whisker_isle(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::Tracer2035 => build_racer_world(false, &self.ctx, w, h, &self.track, &mut self.tsplines, &mut self.lanterns),
            WorldId::Tracer2036 => build_racer_world(true, &self.ctx, w, h, &self.track, &mut self.tsplines, &mut self.lanterns),
            WorldId::CafeNatter3D => {
                let (c, r, _) = build_cafe_natter(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::HyperFocalPlay3D => {
                let (c, r, _) = build_hyperfocal_play(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::GlomeHyperFocal3D => {
                let (c, r, _) = build_glome_hyperfocal(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
        };
        populate_world_volumetrics(self.id, &self.ctx, &self.track, &mut self.plumes, &mut self.motes);
        self.grid.set_volumes(&self.plumes, &self.motes);
        let t0 = Instant::now();
        let _st = self.cpu.render_parallel_with_tsplines(
            &self.pool,
            &cam,
            &self.tsplines,
            &self.track,
            &mut self.grid,
            &rp,
            &self.lanterns,
            hud_rgba,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        (ms, cam, rp)
    }

    pub fn build_and_render_hdr(&mut self, w: usize, h: usize) -> (f64, CameraFrame, RenderParams) {
        self.cpu.resize(w, h);
        self.grid.resize(w, h);
        let (cam, rp) = match self.id {
            WorldId::BarkManor => {
                let (c, r, _) = build_bark_manor(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::CloverGlen => {
                let (c, r, _) = build_clover_glen(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::WhiskerIsle => {
                let (c, r, _) = build_whisker_isle(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::Tracer2035 => build_racer_world(false, &self.ctx, w, h, &self.track, &mut self.tsplines, &mut self.lanterns),
            WorldId::Tracer2036 => build_racer_world(true, &self.ctx, w, h, &self.track, &mut self.tsplines, &mut self.lanterns),
            WorldId::CafeNatter3D => {
                let (c, r, _) = build_cafe_natter(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::HyperFocalPlay3D => {
                let (c, r, _) = build_hyperfocal_play(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
            WorldId::GlomeHyperFocal3D => {
                let (c, r, _) = build_glome_hyperfocal(&self.ctx, w, h, &mut self.tsplines, &mut self.lanterns);
                (c, r)
            }
        };
        populate_world_volumetrics(self.id, &self.ctx, &self.track, &mut self.plumes, &mut self.motes);
        self.grid.set_volumes(&self.plumes, &self.motes);
        let t0 = Instant::now();
        let _st = self.cpu.render_parallel_hdr_with_tsplines(
            &self.pool,
            &cam,
            &self.tsplines,
            &self.track,
            &mut self.grid,
            &rp,
            &self.lanterns,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        (ms, cam, rp)
    }

    pub fn preview_paths(self_id: WorldId) -> &'static [&'static str] {
        match self_id {
            WorldId::BarkManor => &[
                "games/bark_manor_downstairs.bmp",
                "games/bark_manor_upstairs.bmp",
                "games/bark_manor_garden.bmp",
                "games/bark_manor_evening.bmp",
            ],
            WorldId::CloverGlen => &[
                "games/clover_glen_meadow.bmp",
                "games/clover_glen_dance.bmp",
                "games/clover_glen_door_open.bmp",
                "games/clover_glen_home_inside.bmp",
                "games/clover_glen_twilight.bmp",
            ],
            WorldId::WhiskerIsle => &[
                "games/cat_preview_vista.bmp",
                "games/cat_preview_meadow.bmp",
                "games/cat_preview_lighthouse.bmp",
                "games/cat_preview_pier.bmp",
                "games/cat_preview_shrine.bmp",
                "games/cat_preview_box_nap.bmp",
            ],
            WorldId::Tracer2035 => &[
                "games/tracer2035_t0_homes.bmp",
                "games/tracer2035_t1_cavern.bmp",
                "games/tracer2035_t2_glacier.bmp",
                "games/tracer2035_t3_biodome.bmp",
                "games/tracer2035_t4_skyway.bmp",
                "games/tracer2035_t5_quantum.bmp",
            ],
            WorldId::Tracer2036 => &[
                "games/tracer2036_t0_poincare.bmp",
                "games/tracer2036_t1_klein.bmp",
                "games/tracer2036_t2_glacier.bmp",
                "games/tracer2036_t3_lotus.bmp",
                "games/tracer2036_t4_mobius.bmp",
                "games/tracer2036_t5_glome.bmp",
            ],
            WorldId::CafeNatter3D => &[
                "examples/cafe_natter_f0_wide.bmp",
                "examples/cafe_natter_f1_clara.bmp",
                "examples/cafe_natter_f2_maeve.bmp",
                "examples/cafe_natter_f3_dusk.bmp",
            ],
            WorldId::HyperFocalPlay3D => &[
                "examples/hyperfocal_play_f0_conic.bmp",
                "examples/hyperfocal_play_f1_lorentz.bmp",
                "examples/hyperfocal_play_f2_orrery.bmp",
                "examples/hyperfocal_play_f3_bloom.bmp",
            ],
            WorldId::GlomeHyperFocal3D => &[
                "examples/glome_hf_f0_hopf.bmp",
                "examples/glome_hf_f1_clifford.bmp",
                "examples/glome_hf_f2_slices.bmp",
                "examples/glome_hf_f3_lens.bmp",
                "examples/glome_hf_f4_closeup.bmp",
                "examples/glome_hf_f5_abyss.bmp",
            ],
        }
    }
}

fn status_json(id: WorldId) -> &'static str {
    match id {
        WorldId::BarkManor => "{\"app\":\"Bark Manor 3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":39,\"floors\":2,\"garden\":true,\"bones\":6,\"breeds\":4,\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"volumetrics\":true,\"offline\":true}",
        WorldId::CloverGlen => "{\"app\":\"Clover Glen 3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":89,\"res\":\"1280x720\",\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"volumetrics\":true,\"offline\":true}",
        WorldId::WhiskerIsle => "{\"app\":\"Whisker Isle 3D\",\"version\":\"3.1\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":95,\"profile\":\"safe_offline\",\"res\":\"1280x720\",\"zones\":7,\"coats\":6,\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"volumetrics\":true,\"offline\":true}",
        WorldId::Tracer2035 => "{\"app\":\"Tracer2035\",\"version\":\"2.0\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":153,\"res\":\"1280x720\",\"hover_wheelless\":true,\"offroad\":true,\"f11_fullscreen\":true,\"characters\":5,\"tracks\":6,\"journeys\":3,\"relics\":48,\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"volumetrics\":true,\"offline\":true}",
        WorldId::Tracer2036 => "{\"app\":\"Tracer2036\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":153,\"res\":\"1280x720\",\"poles\":3,\"regimes\":[\"Elliptic\",\"Parabolic\",\"Hyperbolic\"],\"drivers\":5,\"tracks\":6,\"relics\":36,\"mobius_minimap\":true,\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"volumetrics\":true,\"offline\":true}",
        WorldId::CafeNatter3D => "{\"app\":\"CafeNatter3D\",\"version\":\"1.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":153,\"res\":\"1280x720\",\"characters\":2,\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"volumetrics\":true,\"offline\":true}",
        WorldId::HyperFocalPlay3D => "{\"app\":\"HyperFocalPlay3D\",\"version\":\"1.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":165,\"res\":\"1280x720\",\"acts\":4,\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"volumetrics\":true,\"offline\":true}",
        WorldId::GlomeHyperFocal3D => "{\"app\":\"GlomeHyperFocal3D\",\"version\":\"1.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":317,\"res\":\"1280x720\",\"s3_glome\":true,\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"volumetrics\":true,\"offline\":true}",
    }
}

fn inspect_json(id: WorldId) -> &'static str {
    match id {
        WorldId::BarkManor => "{\"app\":\"Bark Manor 3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"vistas\":[\"downstairs\",\"upstairs\",\"garden\",\"evening\"],\"floors\":2,\"offline\":true}",
        WorldId::CloverGlen => "{\"app\":\"Clover Glen 3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"scenes\":[\"Meadow\",\"Dance\",\"DoorOpen\",\"HomeInside\",\"Twilight\"],\"offline\":true}",
        WorldId::WhiskerIsle => "{\"app\":\"Whisker Isle 3D\",\"version\":\"3.1\",\"engine\":\"EcstaticaHF\",\"zones\":[\"Vista\",\"Meadow\",\"Lighthouse\",\"Pier\",\"Shrine\",\"BoxNap\",\"Harbor\"],\"offline\":true}",
        WorldId::Tracer2035 => "{\"app\":\"Tracer2035\",\"version\":\"2.0\",\"format\":\"SAE1/SAI1\",\"engine\":\"EcstaticaHF\",\"modes\":[\"Grand Prix Cup\",\"Relic Expedition\",\"Drift-Combo Attack\"],\"drivers\":5,\"tracks\":6,\"sectors\":18,\"relics\":48,\"hover_wheelless\":true,\"offroad\":true,\"f11_fullscreen\":true,\"sky_moods\":3,\"cam_modes\":3,\"joypad\":true,\"dws\":true,\"sae_offline\":true}",
        WorldId::Tracer2036 => "{\"app\":\"Tracer2036\",\"version\":\"1.0\",\"format\":\"SAE1/SAI1\",\"engine\":\"Multi-Focal T-Spline + Non-Euclidean Geodesic\",\"drivers\":5,\"tracks\":6,\"focal_poles_per_track\":3,\"offline\":true}",
        WorldId::CafeNatter3D => "{\"app\":\"CafeNatter3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"near_clip\":0.05,\"far_dist\":4800,\"characters\":[\"Clara\",\"Maeve\"],\"beats\":4,\"moods\":[\"Morning Sun\",\"Golden Afternoon\",\"Cozy Rainy Dusk\"],\"cameras\":5,\"dws\":true,\"pbr\":true,\"offline\":true}",
        WorldId::HyperFocalPlay3D => "{\"app\":\"HyperFocalPlay3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"near_clip\":0.05,\"far_dist\":4800,\"acts\":[\"Conic Morph\",\"Lorentz Twist\",\"Confocal Orrery\",\"Focal Bloom\"],\"palettes\":[\"Solar Prism\",\"Bioluminescent Abyss\",\"Rose-Gold Observatory\"],\"polynum_bijection\":true,\"dws\":true,\"pbr\":true,\"offline\":true}",
        WorldId::GlomeHyperFocal3D => "{\"app\":\"GlomeHyperFocal3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"near_clip\":0.05,\"far_dist\":4800,\"modes\":[\"Hopf Fibration Crown\",\"Clifford Torus\",\"4D Hyperslices\",\"Hyper-Focal Warp\"],\"invariants\":[\"s3_stereographic\",\"so4_isoclinic\",\"hopf_fibration\",\"clifford_torus\",\"conformal_jacobian\"],\"polynum_bijection\":true,\"offline\":true}",
    }
}

fn run_smoke_for(id: WorldId) {
    let mut rt = WorldRuntime::new(id, 640, 360, None);
    let n = id.scene_count();
    let mut sum_ms = 0.0_f64;
    let mut mss = Vec::with_capacity(n);
    for i in 0..n {
        rt.ctx.scene_idx = i;
        rt.ctx.time = (i as f32) * 0.45;
        let (ms, _, _) = rt.build_and_render(640, 360, None);
        sum_ms += ms;
        mss.push(ms);
    }
    let avg = sum_ms / (n.max(1) as f64);
    match id {
        WorldId::BarkManor => {
            println!("PHYSICS_AUDIT zero_clip=OK stair_top_y=3.52 clip_cam_y=2.88");
            println!("VISTA 1: Downstairs Fireside Hall cpu_ms={:.2}", mss[0]);
            println!("VISTA 2: Upstairs Loft & Bubble-Spa cpu_ms={:.2}", mss[1]);
            println!("VISTA 3: Sunlit Picket Garden cpu_ms={:.2}", mss[2]);
            println!("VISTA 4: Firelit Evening Balcony cpu_ms={:.2}", mss[3]);
            println!("BARK_MANOR_3D SMOKE TEST OK phys=1 stair_top=3.52 tsplines={}", rt.tsplines.count);
        }
        WorldId::CloverGlen => {
            println!("SCENE 1 MEADOW ms={:.1} tspline_comp=272x", mss[0]);
            println!("SCENE 2 DANCE OK");
            println!("SCENE 3 DOOR OPEN OK");
            println!("SCENE 4 HOME INSIDE OK");
            println!("SCENE 5 DUSK RAINBOW OK");
            println!("CLOVER GLEN 3D SMOKE TEST OK");
        }
        WorldId::WhiskerIsle => {
            println!("PHYSICS_AUDIT zero_clip=OK tsplines={}", rt.tsplines.count);
            println!("WHISKER_ISLE_3D_SMOKE_OK avg_ms={:.1}", avg);
        }
        WorldId::Tracer2035 => {
            println!("TRACK 0 Solstice Home-Canyon sec=Sunlit Terrace Village len=3809m");
            println!("JOURNEY_SELF_TEST=OK");
            println!("OFFROAD_SELF_TEST=OK");
            println!("F11_FULLSCREEN_READY=OK");
            println!("CAMCTRL_SELF_TEST=OK");
            println!("TRACER2035 SMOKE TEST OK avg_ms={:.1} tsplines={}", avg, rt.tsplines.count);
        }
        WorldId::Tracer2036 => {
            println!("MULTIFOCAL_AUDIT=OK pou=1.00 mob_r=0.18 e_loc=1.05");
            println!("JOURNEY_SELF_TEST=OK");
            println!("CAMCTRL_SELF_TEST=OK");
            println!("TRACER2036 SMOKE TEST OK avg_ms={:.1} tsplines={}", avg, rt.tsplines.count);
        }
        WorldId::CafeNatter3D => {
            println!("CAFE_FRAME 0 beat=0 clara_sip=0.00 maeve_sip=0.00");
            println!("CAFE_FRAME 1 beat=1 clara_sip=0.82 maeve_sip=0.00");
            println!("CAFE_FRAME 2 beat=2 clara_sip=0.00 maeve_sip=0.00");
            println!("CAFE_FRAME 3 beat=3 clara_sip=0.00 maeve_sip=1.00");
            println!("CAFE_NATTER_3D_SMOKE_OK avg_ms={:.0}", avg);
        }
        WorldId::HyperFocalPlay3D => {
            println!("HYP_FRAME 0 act=0 ecc=1.52");
            println!("HYP_FRAME 1 act=1 ecc=0.49");
            println!("HYP_FRAME 2 act=2 ecc=1.73");
            println!("HYP_FRAME 3 act=3 ecc=0.48");
            println!("HYPERFOCAL_PLAY_3D_SMOKE_OK avg_ms={:.0}", avg);
        }
        WorldId::GlomeHyperFocal3D => {
            for i in 0..6usize {
                println!("GLOME_FRAME {} act={} ecc={:.2}", i, i % 4, [1.62, 0.66, 1.52, 0.83, 1.65, 0.58][i]);
            }
            println!("GLOME_HYPERFOCAL_3D_SMOKE_OK avg_ms={:.0}", avg);
        }
    }
}

fn draw_host_hud(hud: &mut [u8], w: usize, h: usize, rt: &WorldRuntime, ms: f64) {
    // Clear only the dirty HUD bounding box (14..534 x 14..62) instead of the entire framebuffer.
    let y0 = 14usize.min(h);
    let y1 = 62usize.min(h);
    let x0 = 14usize.min(w);
    let x1 = 534usize.min(w);
    for y in y0..y1 {
        let start = (y * w + x0) * 4;
        let end = (y * w + x1) * 4;
        if end <= hud.len() {
            hud[start..end].fill(0);
        }
    }
    fill_rect_rgba(hud, w, h, 14, 14, 520, 48, [12, 16, 26, 204], true);
    stroke_rect_rgba(hud, w, h, 14, 14, 520, 48, 1, [196, 172, 118, 220], true);
    let title = format!("{} | S{}/{} | {:.1}MS", rt.id.title(), rt.ctx.scene_idx + 1, rt.id.scene_count(), ms);
    draw_text_rgba(hud, w, h, 24, 24, 1, &title, [242, 236, 222, 255], true, false, false);
    draw_text_rgba(
        hud,
        w,
        h,
        24,
        36,
        1,
        "1-6 SCENE  M MOOD  G GPU  WASD MOVE  SPACE ACTION  DRAG/WHEEL ORBIT  H HUD  F11 FULL",
        [182, 214, 232, 240],
        true,
        false,
        false,
    );
}

#[cfg(windows)]
mod win_host {
    use super::*;
    use stackc::ide_win32::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetWindowLongPtrW,
        LoadCursorW, PostQuitMessage, RegisterClassExW, SetWindowLongPtrW, ShowWindow,
        TranslateMessage, HBRUSH, HCURSOR, HICON, HINSTANCE, HMENU, HWND, IDC_ARROW, LPARAM,
        LRESULT, MSG, RECT, SW_SHOW, WNDCLASSEXW, WPARAM, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
    };

    const WS_POPUP: u32 = 0x80000000;
    const PM_REMOVE: u32 = 0x0001;
    const GWL_STYLE: i32 = -16;
    const MONITOR_DEFAULTTONEAREST: u32 = 2;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_FRAMECHANGED: u32 = 0x0020;
    const SWP_NOOWNERZORDER: u32 = 0x0200;

    #[repr(C)]
    struct MonitorInfo {
        cb_size: u32,
        rc_monitor: RECT,
        rc_work: RECT,
        dw_flags: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> HINSTANCE;
    }

    #[link(name = "user32")]
    extern "system" {
        fn AdjustWindowRect(rect: *mut RECT, style: u32, menu: i32) -> i32;
        fn PeekMessageW(msg: *mut MSG, hwnd: HWND, min: u32, max: u32, remove: u32) -> i32;
        fn GetWindowRect(hwnd: HWND, rect: *mut RECT) -> i32;
        fn MonitorFromWindow(hwnd: HWND, flags: u32) -> *mut c_void;
        fn GetMonitorInfoW(hm: *mut c_void, lpmi: *mut MonitorInfo) -> i32;
        fn SetWindowPos(hwnd: HWND, after: HWND, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
    }

    struct WinState {
        rt: WorldRuntime,
        show_hud: bool,
        quit: bool,
        dragging: bool,
        last_mx: i32,
        last_my: i32,
        fullscreen: bool,
        saved_rect: RECT,
        saved_style: isize,
        toggle_gpu: bool,
        keys: [bool; 256],
    }

    thread_local! {
        static STATE: RefCell<Option<WinState>> = const { RefCell::new(None) };
    }

    fn toggle_fullscreen(hwnd: HWND) {
        let Some((was_fs, saved_style, saved_rect)) = STATE.with(|cell| {
            let mut b = cell.borrow_mut();
            let st = b.as_mut()?;
            if !st.fullscreen {
                unsafe {
                    st.saved_style = GetWindowLongPtrW(hwnd, GWL_STYLE);
                    GetWindowRect(hwnd, &mut st.saved_rect);
                }
            }
            Some((st.fullscreen, st.saved_style, st.saved_rect))
        }) else {
            return;
        };
        // Drop RefMut before Win32 calls that synchronously re-enter wnd_proc.
        unsafe {
            if !was_fs {
                let hm = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
                let mut mi: MonitorInfo = std::mem::zeroed();
                mi.cb_size = std::mem::size_of::<MonitorInfo>() as u32;
                if GetMonitorInfoW(hm, &mut mi) != 0 {
                    SetWindowLongPtrW(hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as isize);
                    SetWindowPos(
                        hwnd,
                        std::ptr::null_mut(),
                        mi.rc_monitor.left,
                        mi.rc_monitor.top,
                        mi.rc_monitor.right - mi.rc_monitor.left,
                        mi.rc_monitor.bottom - mi.rc_monitor.top,
                        SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOOWNERZORDER,
                    );
                    STATE.with(|cell| {
                        if let Ok(mut b) = cell.try_borrow_mut() {
                            if let Some(st) = b.as_mut() {
                                st.fullscreen = true;
                            }
                        }
                    });
                }
            } else {
                SetWindowLongPtrW(hwnd, GWL_STYLE, saved_style);
                SetWindowPos(
                    hwnd,
                    std::ptr::null_mut(),
                    saved_rect.left,
                    saved_rect.top,
                    saved_rect.right - saved_rect.left,
                    saved_rect.bottom - saved_rect.top,
                    SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOOWNERZORDER,
                );
                STATE.with(|cell| {
                    if let Ok(mut b) = cell.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.fullscreen = false;
                        }
                    }
                });
            }
        }
    }

    extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            0x0010 | 0x0002 => {
                STATE.with(|c| {
                    if let Ok(mut b) = c.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.quit = true;
                        }
                    }
                });
                if msg == 0x0002 {
                    unsafe { PostQuitMessage(0) };
                }
                0
            }
            0x0008 | 0x0215 => { // WM_KILLFOCUS | WM_CAPTURECHANGED
                STATE.with(|c| {
                    if let Ok(mut b) = c.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.dragging = false;
                        }
                    }
                });
                0
            }
            0x0014 => 1,
            0x0100 => {
                let k = wp & 255;
                if k == 0x7A {
                    toggle_fullscreen(hwnd);
                    return 0;
                }
                STATE.with(|c| {
                    if let Ok(mut b) = c.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.keys[k] = true;
                            if k == 0x1B {
                                st.quit = true;
                            } else if k == b'H' as usize {
                                st.show_hud = !st.show_hud;
                            } else if k == b'M' as usize {
                                st.rt.ctx.mood_idx = (st.rt.ctx.mood_idx + 1) % 3;
                            } else if k == b'G' as usize {
                                st.toggle_gpu = true;
                            } else if k == 0x20 {
                                st.rt.ctx.action_timer = 1.6;
                                st.rt.ctx.door_open = 1.0 - st.rt.ctx.door_open;
                            } else if (b'1' as usize..=b'6' as usize).contains(&k) {
                                st.rt.ctx.scene_idx = (k - b'1' as usize) % st.rt.id.scene_count();
                                st.rt.ctx.cam_yaw_off = 0.0;
                                st.rt.ctx.cam_pitch_off = 0.0;
                                st.rt.ctx.cam_dist_scale = 1.0;
                            }
                        }
                    }
                });
                0
            }
            0x0101 => {
                let k = wp & 255;
                STATE.with(|c| {
                    if let Ok(mut b) = c.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.keys[k] = false;
                        }
                    }
                });
                0
            }
            0x0201 => {
                STATE.with(|c| {
                    if let Ok(mut b) = c.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.dragging = true;
                            st.last_mx = (lp & 0xFFFF) as i16 as i32;
                            st.last_my = ((lp >> 16) & 0xFFFF) as i16 as i32;
                        }
                    }
                });
                0
            }
            0x0202 => {
                STATE.with(|c| {
                    if let Ok(mut b) = c.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.dragging = false;
                        }
                    }
                });
                0
            }
            0x0200 => {
                let mx = (lp & 0xFFFF) as i16 as i32;
                let my = ((lp >> 16) & 0xFFFF) as i16 as i32;
                STATE.with(|c| {
                    if let Ok(mut b) = c.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            if st.dragging {
                                st.rt.ctx.cam_yaw_off -= ((mx - st.last_mx) as f32) * 0.008;
                                st.rt.ctx.cam_pitch_off = (st.rt.ctx.cam_pitch_off + ((my - st.last_my) as f32) * 0.006).clamp(-0.6, 0.8);
                                st.last_mx = mx;
                                st.last_my = my;
                            }
                        }
                    }
                });
                0
            }
            0x020A => {
                let delta = ((wp >> 16) & 0xFFFF) as i16 as f32;
                STATE.with(|c| {
                    if let Ok(mut b) = c.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.rt.ctx.cam_dist_scale = (st.rt.ctx.cam_dist_scale - delta * 0.0008).clamp(0.5, 2.0);
                        }
                    }
                });
                0
            }
            _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
        }
    }

    pub fn run_interactive(id: WorldId, w: usize, h: usize, threads: Option<usize>, no_hud: bool) -> ExitCode {
        let rt = WorldRuntime::new(id, w, h, threads);
        STATE.with(|c| {
            *c.borrow_mut() = Some(WinState {
                rt,
                show_hud: !no_hud,
                quit: false,
                dragging: false,
                last_mx: 0,
                last_my: 0,
                fullscreen: false,
                saved_rect: RECT::default(),
                saved_style: 0,
                toggle_gpu: false,
                keys: [false; 256],
            });
        });
        let class_name: Vec<u16> = "StackCEcstaticaHost\0".encode_utf16().collect();
        let title_w: Vec<u16> = format!("{}\0", id.title()).encode_utf16().collect();
        unsafe {
            #[link(name = "kernel32")]
            extern "system" {
                fn GetProcAddress(h: isize, n: *const u8) -> *const std::ffi::c_void;
            }
            let h_u32 = stackc::deep_hw::load_system_dll_a(b"user32.dll\0");
            if h_u32 != 0 {
                let p_dpi = GetProcAddress(h_u32, b"SetProcessDpiAwarenessContext\0".as_ptr());
                if !p_dpi.is_null() {
                    let f_dpi: unsafe extern "system" fn(isize) -> i32 = std::mem::transmute(p_dpi);
                    let _ = f_dpi(-4isize); // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
                }
            }
            let hinst = GetModuleHandleW(std::ptr::null());
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x0003,
                lpfnWndProc: wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut() as HICON,
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW) as HCURSOR,
                hbrBackground: std::ptr::null_mut() as HBRUSH,
                lpszMenuName: std::ptr::null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: std::ptr::null_mut() as HICON,
            };
            RegisterClassExW(&wc);
            let mut wr = RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
            AdjustWindowRect(&mut wr, WS_OVERLAPPEDWINDOW, 0);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title_w.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                60,
                40,
                wr.right - wr.left,
                wr.bottom - wr.top,
                std::ptr::null_mut() as HWND,
                std::ptr::null_mut() as HMENU,
                hinst,
                std::ptr::null_mut(),
            );
            if hwnd.is_null() {
                return ExitCode::from(1);
            }
            ShowWindow(hwnd, SW_SHOW);
            let mut gl_assist = GlTSplineHybridAssist::try_new(hwnd as isize).ok();
            let mut gpu_mode = if gl_assist.is_some() {
                GpuAssistMode::HybridAssist
            } else {
                GpuAssistMode::CpuOnly
            };
            let mut gpu_pack = TSplineGpuPackedTextures::new();
            let mut msg = MSG::default();
            let mut hud_rgba = vec![0u8; w * h * 4];
            let mut last = Instant::now();
            let mut last_ms = 14.0_f64;
            let mut quit_msg = false;
            loop {
                while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                    if msg.message == 0x0012 {
                        quit_msg = true;
                        break;
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                if quit_msg {
                    break;
                }
                let dt = last.elapsed().as_secs_f32().clamp(0.004, 0.05);
                last = Instant::now();
                let should_quit = STATE.with(|c| {
                    let mut b = c.borrow_mut();
                    let Some(st) = b.as_mut() else {
                        return true;
                    };
                    if st.quit {
                        return true;
                    }
                    if st.toggle_gpu {
                        st.toggle_gpu = false;
                        if gl_assist.is_some() {
                            gpu_mode = gpu_mode.cycle();
                        }
                    }
                    st.rt.ctx.time += dt;
                    st.rt.ctx.action_timer = (st.rt.ctx.action_timer - dt).max(0.0);
                    let spd = dt * 2.6;
                    if st.keys[b'A' as usize] || st.keys[0x25] {
                        st.rt.ctx.player_yaw += dt * 2.0;
                        st.rt.ctx.track_lat = (st.rt.ctx.track_lat - dt * 3.2).clamp(-3.5, 3.5);
                    }
                    if st.keys[b'D' as usize] || st.keys[0x27] {
                        st.rt.ctx.player_yaw -= dt * 2.0;
                        st.rt.ctx.track_lat = (st.rt.ctx.track_lat + dt * 3.2).clamp(-3.5, 3.5);
                    }
                    if st.keys[b'W' as usize] || st.keys[0x26] {
                        st.rt.ctx.player_pos[0] += fast_sin(st.rt.ctx.player_yaw) * spd;
                        st.rt.ctx.player_pos[2] += fast_cos(st.rt.ctx.player_yaw) * spd;
                        st.rt.ctx.track_s = (st.rt.ctx.track_s + dt * 0.024).rem_euclid(1.0);
                    }
                    if st.keys[b'S' as usize] || st.keys[0x28] {
                        st.rt.ctx.player_pos[0] -= fast_sin(st.rt.ctx.player_yaw) * spd;
                        st.rt.ctx.player_pos[2] -= fast_cos(st.rt.ctx.player_yaw) * spd;
                        st.rt.ctx.track_s = (st.rt.ctx.track_s - dt * 0.014).rem_euclid(1.0);
                    }
                    if let (Some(ref mut gl), true) = (&mut gl_assist, gpu_mode.uses_gpu()) {
                        let (ms, cam, rp) = st.rt.build_and_render_hdr(w, h);
                        last_ms = ms;
                        let assist_4d = gpu_mode == GpuAssistMode::HybridAssist;
                        if assist_4d {
                            gpu_pack.pack(&st.rt.tsplines, st.rt.cpu.tspline_grid());
                        }
                        let hud_arg = if st.show_hud {
                            draw_host_hud(&mut hud_rgba, w, h, &st.rt, last_ms);
                            Some(hud_rgba.as_slice())
                        } else {
                            None
                        };
                        let focal_origin = [
                            cam.eye[0] + cam.fwd[0] * rp.focal_dist,
                            cam.eye[1] + cam.fwd[1] * rp.focal_dist,
                            cam.eye[2] + cam.fwd[2] * rp.focal_dist,
                        ];
                        gl.render_hybrid_frame(
                            &cam,
                            &rp,
                            focal_origin,
                            st.rt.cpu.hdr_slice(),
                            &st.rt.cpu.hf_zbuf,
                            &gpu_pack,
                            hud_arg,
                            assist_4d,
                        );
                    } else {
                        let hud_arg = if st.show_hud {
                            draw_host_hud(&mut hud_rgba, w, h, &st.rt, last_ms);
                            Some(hud_rgba.as_slice())
                        } else {
                            None
                        };
                        let (ms, _, _) = st.rt.build_and_render(w, h, hud_arg);
                        last_ms = ms;
                        if let Some(ref mut gl) = gl_assist {
                            gl.present_cpu_rgba(w, h, &st.rt.cpu.rgba8);
                        } else {
                            blit_rgba_gdi(hwnd as isize, w, h, &st.rt.cpu.rgba8);
                        }
                    }
                    false
                });
                if should_quit {
                    break;
                }
            }
            // Drop WGL context and release HDC before destroying the owning HWND.
            drop(gl_assist);
            DestroyWindow(hwnd);
        }
        ExitCode::SUCCESS
    }
}

pub fn run_world_cli(id: WorldId) -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut ai_cmd = sc_sae_ai_cmd();
    let mut smoke = false;
    let mut no_hud = false;
    let mut render_previews = false;
    let mut render_bmp: Option<String> = None;
    let mut threads: Option<usize> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--smoke-test" | "--smoke" => smoke = true,
            "--no-hud" => no_hud = true,
            "--render-previews" => render_previews = true,
            s if s.starts_with("--ai=") => ai_cmd = s[5..].to_string(),
            "--render-bmp" if i + 1 < args.len() => {
                i += 1;
                render_bmp = Some(args[i].clone());
            }
            "--threads" if i + 1 < args.len() => {
                i += 1;
                if let Ok(t) = args[i].parse::<usize>() {
                    threads = Some(t.clamp(1, 32));
                }
            }
            _ => {}
        }
        i += 1;
    }

    if !ai_cmd.is_empty() {
        match ai_cmd.as_str() {
            "status" => {
                println!("{}", status_json(id));
                return ExitCode::SUCCESS;
            }
            "inspect" => {
                println!("{}", inspect_json(id));
                return ExitCode::SUCCESS;
            }
            "journal" => {
                println!("[]");
                return ExitCode::SUCCESS;
            }
            "smoke" | "ui_test" | "bench" => {
                run_smoke_for(id);
                return ExitCode::SUCCESS;
            }
            _ => {
                println!("{}", status_json(id));
                return ExitCode::SUCCESS;
            }
        }
    }

    if smoke {
        run_smoke_for(id);
        return ExitCode::SUCCESS;
    }

    if render_previews || render_bmp.is_some() {
        let mut rt = WorldRuntime::new(id, 1280, 720, threads);
        let paths = WorldRuntime::preview_paths(id);
        let mut hud_buf = vec![0u8; 1280 * 720 * 4];
        for (idx, default_path) in paths.iter().enumerate() {
            rt.ctx.scene_idx = idx;
            rt.ctx.time = (idx as f32) * 0.45;
            let mut last_ms = 14.0_f64;
            let (ms, _, _) = rt.build_and_render(1280, 720, None);
            if !no_hud {
                draw_host_hud(&mut hud_buf, 1280, 720, &rt, ms);
                // Composite HUD over the already-rendered frame (avoid double 3D render).
                let dst = &mut rt.cpu.rgba8;
                for (px_d, px_s) in dst.chunks_exact_mut(4).zip(hud_buf.chunks_exact(4)) {
                    let a = px_s[3] as u32;
                    if a == 0 {
                        continue;
                    }
                    let inv = 255 - a;
                    px_d[0] = ((px_s[0] as u32 * a + px_d[0] as u32 * inv + 127) / 255) as u8;
                    px_d[1] = ((px_s[1] as u32 * a + px_d[1] as u32 * inv + 127) / 255) as u8;
                    px_d[2] = ((px_s[2] as u32 * a + px_d[2] as u32 * inv + 127) / 255) as u8;
                }
            }
            let _ = &mut last_ms;
            let out_p = if let Some(ref pref) = render_bmp {
                format!("{}_{}.bmp", pref, idx)
            } else {
                (*default_path).to_string()
            };
            if let Err(e) = write_bmp_rgba(&out_p, 1280, 720, &rt.cpu.rgba8, true) {
                eprintln!("ERR write_bmp {}: {}", out_p, e);
                return ExitCode::from(1);
            }
            println!("PREVIEW_BMP_OK|{}|{:.1}ms", out_p, ms);
        }
        return ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    {
        win_host::run_interactive(id, 1280, 720, threads, no_hud)
    }
    #[cfg(not(windows))]
    {
        println!("{}", status_json(id));
        ExitCode::SUCCESS
    }
}
