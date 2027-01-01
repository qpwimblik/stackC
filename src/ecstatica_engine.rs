//! Evolved Ecstatica Analytic Ellipsoid + Hyper-Focal T-Spline Rendering Engine (EcstaticaHF v6.0).
//!
//! Slim orchestrator coordinating primary tile shading, mesh G-buffer / deferred PBR,
//! implicit & closed-form analytic Hyper-Focal T-Spline passes, DoF Bokeh, bloom, and ACES LUT post-processing.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

pub use crate::ecstatica_core::*;
pub use crate::ecstatica_env::*;
pub use crate::ecstatica_mesh_pass::HyperFocalMeshPass;
use crate::ecstatica_mesh_pass::{rasterize_hf_mesh_gbuffer, shade_hf_mesh_deferred, MeshPassState};
use crate::ecstatica_ray_shade::{cls_bucket, shade_block_4x4, shade_pure_sky_pixel, shade_pixel_ext, shade_quad_2x2};
pub use crate::ecstatica_track::*;
pub use crate::ecstatica_tspline_pass::ImpPassStats;
use crate::ecstatica_tspline_pass::{
    prepass_hf_implicit_guide, shade_hf_implicit_pass_c, shade_hf_tspline_pass, ImpPassState,
};
pub use crate::hf_implicit_models::{HfImplicitHit, HfImplicitPass};
pub use crate::hf_tspline_analytic::{
    eval_tile_tspline_pixel, eval_tile_tspline_row4, shade_tspline_hyperfocal, HfTSplineDesc,
    HfTSplineSoA, TSplineMatTag, TSplinePatchKind, TSplineRenderStats, TSplineResolvedPixel,
    TSplineTileGrid,
};
use crate::hyperfocal::{
    compute_pou_error, hf_select_quant_preset, hf_wet_asphalt_fresnel, hf_z_encode_f32,
    hf_z_to_coc_f32,
};

pub struct CpuTimingStats {
    pub bin_ms: f32,
    pub shade_ms: f32,
    pub dof_ms: f32,
    pub post_ms: f32,
    pub total_ms: f32,
    pub empty_tile_pct: f32,
    pub interp4x4_pct: f32,
    pub max_tile_ms: f32,
    pub px_sky_pct: f32,
    pub px_water_pct: f32,
    pub px_road_pct: f32,
    pub px_ellip_pct: f32,
}

const LUT_SIZE: usize = 4096;
const LUT_MAX_F: f32 = (LUT_SIZE - 1) as f32;

#[inline(always)]
fn iec_srgb_oetf(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline(always)]
fn ign_f32(px: f32, py: f32) -> f32 {
    let s = (px * 0.06711056 + py * 0.00583715).fract() * 52.9829189;
    s.fract()
}

#[inline(always)]
fn ign_tri_i32(px: usize, py: usize) -> i32 {
    let i1 = ign_f32(px as f32, py as f32);
    let i2 = ign_f32(px as f32 + 1.0, py as f32 + 1.0);
    ((i1 + i2 - 1.0) * 128.0) as i32
}


#[derive(Clone, Copy, Debug)]
pub struct HfEngineCapabilities {
    pub tspline_analytic: bool,
    pub swar_bt_cull: bool,
    pub morton23_snake: bool,
    pub hf_z_unified: bool,
    pub fullview_cascade: bool,
    pub macro_relief: bool,
    pub fiber_aniso_lut: bool,
    pub confocal_caustics: bool,
    pub hopf_s3_rim: bool,
    pub quant_bits: u8,
    pub pou_err: f64,
    pub zero_tris: bool,
    pub zero_ellips: bool,
    pub zero_march: bool,
}


pub struct CpuEcstaticaRenderer {
    pub w: usize,
    pub h: usize,
    hdr: Vec<[f32; 4]>,
    dof: Vec<[f32; 4]>,
    bloom_a: Vec<[f32; 4]>,
    bloom_b: Vec<[f32; 4]>,
    bloom_c: Vec<[f32; 4]>,
    bloom_d: Vec<[f32; 4]>,
    bloom_h_nz: Vec<bool>,
    bloom_v_nz: Vec<bool>,
    dof_band_active: Vec<AtomicBool>,
    dof_tile_min_neg: Vec<f32>,
    pub rgba8: Vec<u8>,
    aces_lut: Vec<u16>,
    vig_x: Vec<f32>,
    cloud_lut: SkyCloudLut,
    cam_horizon: CameraHorizonCache,
    pub hf_zbuf: Vec<f32>,
    mesh_st: MeshPassState,
    imp_st: ImpPassState,
    pub last_imp_stats: ImpPassStats,
    tspline_grid: TSplineTileGrid,
    pub last_tspline_stats: TSplineRenderStats,
}

impl CpuEcstaticaRenderer {
    pub fn new(w: usize, h: usize) -> Self {
        let bw = (w / 4).max(32);
        let bh = (h / 4).max(32);
        let bw2 = (bw / 2).max(16);
        let bh2 = (bh / 2).max(16);
        let tiles_n = w.div_ceil(TILE_SIZE) * h.div_ceil(TILE_SIZE);
        let mut aces_lut = Vec::with_capacity(LUT_SIZE);
        for i in 0..LUT_SIZE {
            let u = (i as f32) / LUT_MAX_F;
            let x = 0.5 * u / (1.0 - u).max(1e-5);
            let y = iec_srgb_oetf(aces_tonemap(x));
            aces_lut.push((y * 65280.0).round().clamp(0.0, 65280.0) as u16);
        }
        let inv_w = 1.0 / (w.max(1) as f32);
        let vig_x = (0..w)
            .map(|px| {
                let uvx = (px as f32 + 0.5) * inv_w - 0.5;
                uvx * uvx * 0.34
            })
            .collect();
        Self {
            w,
            h,
            hdr: vec![[0.0; 4]; w * h],
            dof: vec![[0.0; 4]; w * h],
            bloom_a: vec![[0.0; 4]; bw * bh],
            bloom_b: vec![[0.0; 4]; bw * bh],
            bloom_c: vec![[0.0; 4]; bw2 * bh2],
            bloom_d: vec![[0.0; 4]; bw2 * bh2],
            bloom_h_nz: vec![false; bh],
            bloom_v_nz: vec![false; bh],
            dof_band_active: (0..bh).map(|_| AtomicBool::new(false)).collect(),
            dof_tile_min_neg: vec![0.0; bw * bh],
            rgba8: vec![255; w * h * 4],
            aces_lut,
            vig_x,
            cloud_lut: SkyCloudLut::new(),
            cam_horizon: CameraHorizonCache::new(),
            hf_zbuf: vec![FAR_VIEW_DIST; w * h],
            mesh_st: MeshPassState::new(w, h, tiles_n),
            imp_st: ImpPassState::new(w, h, tiles_n),
            last_imp_stats: ImpPassStats::default(),
            tspline_grid: TSplineTileGrid::new(w, h),
            last_tspline_stats: TSplineRenderStats::default(),
        }
    }

    pub fn last_mesh_anim_us(&self) -> f32 {
        self.mesh_st.last_mesh_anim_us
    }

    pub fn resize(&mut self, w: usize, h: usize) {
        self.resize_renderer_buffers(w, h);
    }

    fn resize_renderer_buffers(&mut self, w: usize, h: usize) {
        if self.w != w || self.h != h {
            self.w = w;
            self.h = h;
            let bw = (w / 4).max(32);
            let bh = (h / 4).max(32);
            let bw2 = (bw / 2).max(16);
            let bh2 = (bh / 2).max(16);
            let tiles_n = w.div_ceil(TILE_SIZE) * h.div_ceil(TILE_SIZE);
            self.hdr.resize(w * h, [0.0; 4]);
            self.dof.resize(w * h, [0.0; 4]);
            self.bloom_a.resize(bw * bh, [0.0; 4]);
            self.bloom_b.resize(bw * bh, [0.0; 4]);
            self.bloom_c.resize(bw2 * bh2, [0.0; 4]);
            self.bloom_d.resize(bw2 * bh2, [0.0; 4]);
            self.bloom_h_nz.resize(bh, false);
            self.bloom_v_nz.resize(bh, false);
            self.dof_band_active.resize_with(bh, || AtomicBool::new(false));
            self.dof_tile_min_neg.resize(bw * bh, 0.0);
            self.rgba8.resize(w * h * 4, 255);
            self.hf_zbuf.resize(w * h, FAR_VIEW_DIST);
            self.mesh_st.resize(w, h, tiles_n);
            self.imp_st.resize(w, h);
            self.tspline_grid.resize(w, h);
            let inv_w = 1.0 / (w.max(1) as f32);
            self.vig_x.resize(w, 0.0);
            for (px, dst) in self.vig_x.iter_mut().enumerate() {
                let uvx = (px as f32 + 0.5) * inv_w - 0.5;
                *dst = uvx * uvx * 0.34;
            }
        }
    }

    pub fn last_mesh_tile_skip_pct(&self) -> f32 {
        if self.mesh_st.mesh_tile_full.is_empty() {
            return 0.0;
        }
        let full = self.mesh_st.mesh_tile_full.iter().filter(|&&v| v != 0).count();
        (full as f32) * 100.0 / (self.mesh_st.mesh_tile_full.len() as f32)
    }

    #[inline]
    pub fn cloud_lut(&self) -> &SkyCloudLut {
        &self.cloud_lut
    }

    #[inline]
    pub fn hf_zbuf_slice(&self) -> &[f32] {
        &self.hf_zbuf
    }

    #[inline]
    #[allow(dead_code)]
    fn lut_encode(&self, v: f32) -> u8 {
        let x = v.max(0.0);
        let u = x / (x + 0.5);
        let idx = (u * LUT_MAX_F).clamp(0.0, LUT_MAX_F) as usize;
        (self.aces_lut[idx] >> 8) as u8
    }
    pub fn hf_engine_capabilities(&self, ecc: f32, focus: f32) -> HfEngineCapabilities {
        let q = hf_select_quant_preset(self.tspline_grid.visible_count.max(1));
        let mut _w = 0.0_f32;
        let _wf = hf_wet_asphalt_fresnel(0.35, 0.85, ecc, focus);
        let _z = hf_z_encode_f32(10.0, NEAR_CLIP, FAR_VIEW_DIST, focus);
        _w = hf_z_to_coc_f32(10.0, 6.0, 2.8, 0.25);
        let _ = _wf + _z + _w;
        HfEngineCapabilities {
            tspline_analytic: true,
            swar_bt_cull: true,
            morton23_snake: true,
            hf_z_unified: true,
            fullview_cascade: true,
            macro_relief: true,
            fiber_aniso_lut: true,
            confocal_caustics: true,
            hopf_s3_rim: true,
            quant_bits: q.bits,
            pou_err: compute_pou_error(ecc as f64, focus as f64),
            zero_tris: true,
            zero_ellips: self.last_tspline_stats.total_patches > 0 || self.tspline_grid.visible_count > 0,
            zero_march: self.last_tspline_stats.march_steps == 0,
        }
    }

    #[inline]
    pub fn hdr_slice(&self) -> &[[f32; 4]] {
        &self.hdr
    }

    #[inline]
    pub fn tspline_grid(&self) -> &TSplineTileGrid {
        &self.tspline_grid
    }

    pub fn render_parallel(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        soa: &EllipsoidSoA,
        track: &TrackSpline,
        grid: &mut TileGrid,
        rp: &RenderParams,
        lanterns: &[LanternLight],
        hud_rgba: Option<&[u8]>,
    ) -> CpuTimingStats {
        self.render_parallel_core(pool, cam, soa, track, grid, rp, lanterns, hud_rgba, None, None, None, false)
    }

    pub fn render_parallel_with_mesh(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        soa: &EllipsoidSoA,
        track: &TrackSpline,
        grid: &mut TileGrid,
        rp: &RenderParams,
        lanterns: &[LanternLight],
        hud_rgba: Option<&[u8]>,
        hf_mesh: Option<&HyperFocalMeshPass<'_>>,
    ) -> CpuTimingStats {
        self.render_parallel_core(pool, cam, soa, track, grid, rp, lanterns, hud_rgba, hf_mesh, None, None, false)
    }

    pub fn render_parallel_with_implicit(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        soa: &EllipsoidSoA,
        track: &TrackSpline,
        grid: &mut TileGrid,
        rp: &RenderParams,
        lanterns: &[LanternLight],
        hud_rgba: Option<&[u8]>,
        hf_implicit: Option<&HfImplicitPass>,
    ) -> CpuTimingStats {
        self.render_parallel_core(pool, cam, soa, track, grid, rp, lanterns, hud_rgba, None, hf_implicit, None, false)
    }

    /// Zero-triangle, zero-ellipsoid, zero-ray-march Closed-Form Analytic Hyper-Focal T-Spline Render Pass.
    #[allow(clippy::too_many_arguments)]
    pub fn render_parallel_with_tsplines(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        tsplines: &HfTSplineSoA,
        track: &TrackSpline,
        grid: &mut TileGrid,
        rp: &RenderParams,
        lanterns: &[LanternLight],
        hud_rgba: Option<&[u8]>,
    ) -> CpuTimingStats {
        let empty_soa = EllipsoidSoA::with_capacity(0);
        self.render_parallel_core(
            pool,
            cam,
            &empty_soa,
            track,
            grid,
            rp,
            lanterns,
            hud_rgba,
            None,
            None,
            Some(tsplines),
            false,
        )
    }

    /// Hybrid CPU+GPU Analytic Hyper-Focal T-Spline Render Pass: populates `self.hdr` ([R,G,B,CoC])
    /// and `self.hf_zbuf` on CPU while skipping CPU DoF/Bloom/ACES post-processing for GPU offload.
    #[allow(clippy::too_many_arguments)]
    pub fn render_parallel_hdr_with_tsplines(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        tsplines: &HfTSplineSoA,
        track: &TrackSpline,
        grid: &mut TileGrid,
        rp: &RenderParams,
        lanterns: &[LanternLight],
    ) -> CpuTimingStats {
        let empty_soa = EllipsoidSoA::with_capacity(0);
        self.render_parallel_core(
            pool,
            cam,
            &empty_soa,
            track,
            grid,
            rp,
            lanterns,
            None,
            None,
            None,
            Some(tsplines),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_parallel_core(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        soa: &EllipsoidSoA,
        track: &TrackSpline,
        grid: &mut TileGrid,
        rp: &RenderParams,
        lanterns: &[LanternLight],
        hud_rgba: Option<&[u8]>,
        hf_mesh: Option<&HyperFocalMeshPass<'_>>,
        hf_implicit: Option<&HfImplicitPass>,
        hf_tsplines: Option<&HfTSplineSoA>,
        skip_cpu_post: bool,
    ) -> CpuTimingStats {
        self.resize(cam.w, cam.h);
        let has_hf_mesh = hf_mesh.is_some();
        let defer_vol = has_hf_mesh || hf_implicit.is_some() || hf_tsplines.is_some() || rp.showcase_env != 0;
        let t0 = Instant::now();
        grid.set_lanterns(lanterns);
        grid.bin_scene(pool, cam, soa, track, rp.sun_dir);
        let ts_bin_ms = if let Some(ts) = hf_tsplines {
            let tb0 = Instant::now();
            self.tspline_grid.bin_tsplines(cam, ts, rp.ecc, rp.focus);
            tb0.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        if let Some(mesh) = hf_mesh {
            rasterize_hf_mesh_gbuffer(&mut self.mesh_st, pool, cam, grid.tiles_x, grid.tiles_y, mesh);
        }
        let imp_guide_pre = hf_implicit.and_then(|imp| {
            prepass_hf_implicit_guide(
                &mut self.imp_st,
                &mut self.mesh_st.mesh_tile_full,
                pool,
                cam,
                soa,
                grid,
                rp,
                imp,
            )
        });
        let has_hf_implicit = imp_guide_pre.is_some();
        let need_cloud_lut = matches!(rp.showcase_env, 0 | 2 | 5);
        let need_cam_horizon = rp.showcase_env == 0;
        if need_cloud_lut {
            self.cloud_lut.update(pool, rp);
        }
        if need_cam_horizon {
            self.cam_horizon.update(pool, cam.eye, terrain_lut());
        }
        let t_bin = Instant::now();

        let tiles_x = grid.tiles_x;
        let num_tiles = grid.tiles_x * grid.tiles_y;
        let empty_tiles_cnt = AtomicUsize::new(0);
        let total_blocks_cnt = AtomicUsize::new(0);
        let interp4x4_cnt = AtomicUsize::new(0);
        let max_tile_us = AtomicU32::new(0);
        let w = cam.w;
        let h = cam.h;
        let bw = (w / 4).max(32);
        let bh = (h / 4).max(32);
        let check_dof = rp.dof_strength >= 0.02;
        if check_dof {
            for b in &self.dof_band_active {
                b.store(false, Ordering::Relaxed);
            }
        }
        let cls_sky_cnt = AtomicUsize::new(0);
        let cls_water_cnt = AtomicUsize::new(0);
        let cls_road_cnt = AtomicUsize::new(0);
        let cls_ellip_cnt = AtomicUsize::new(0);

        let inv_asinh_far = {
            let caches = RenderCaches::acquire(
                if need_cloud_lut { Some(&self.cloud_lut) } else { None },
                if need_cam_horizon { Some(&self.cam_horizon) } else { None },
                rp.focus,
            );
            let inv_far = caches.inv_asinh_far;
            let hdr_ptr = SendSlicePtr::new(&mut self.hdr);
            let z_ptr = SendSlicePtr::new(&mut self.hf_zbuf);
            let dof_active = &self.dof_band_active;
            let jobs = &grid.tile_jobs;
            let tile_full_ro = &self.mesh_st.mesh_tile_full;
            render_stage_primary_tiles(
                pool, cam, soa, track, grid, rp, lanterns, &caches,
                hdr_ptr, z_ptr, dof_active, jobs, tile_full_ro,
                has_hf_mesh, has_hf_implicit, defer_vol, check_dof, bh,
                &empty_tiles_cnt, &total_blocks_cnt, &interp4x4_cnt, &max_tile_us,
                &cls_sky_cnt, &cls_water_cnt, &cls_road_cnt, &cls_ellip_cnt,
            );
            inv_far
        };
        if let Some(ts) = hf_tsplines {
            shade_hf_tspline_pass(&self.tspline_grid, &mut self.last_tspline_stats, &mut self.hdr, &mut self.hf_zbuf, &self.dof_band_active, pool, cam, ts, rp, lanterns, inv_asinh_far, ts_bin_ms);
        }
        if let Some(mesh) = hf_mesh {
            shade_hf_mesh_deferred(&self.mesh_st, &mut self.hdr, &mut self.hf_zbuf, &self.dof_band_active, pool, cam, grid, rp, lanterns, inv_asinh_far, mesh);
        }
        if let Some(ref gpre) = imp_guide_pre {
            shade_hf_implicit_pass_c(&mut self.imp_st, &mut self.hdr, &mut self.hf_zbuf, &self.dof_band_active, pool, cam, soa, grid, rp, lanterns, inv_asinh_far, gpre); self.last_imp_stats = self.imp_st.last_imp_stats;
        }
        if defer_vol && (!grid.motes.is_empty() || !grid.plumes.is_empty()) {
            self.render_stage_deferred_vols(pool, cam, grid, rp, tiles_x);
        }
        let t_shade = Instant::now();
        if skip_cpu_post {
            return self.build_timing_stats(
                t0, t_bin, t_shade, t_shade, t_shade, num_tiles,
                &empty_tiles_cnt, &total_blocks_cnt, &interp4x4_cnt, &max_tile_us,
                &cls_sky_cnt, &cls_water_cnt, &cls_road_cnt, &cls_ellip_cnt,
            );
        }

        let t_dof_done = self.render_stage_dof_and_bloom_extract(pool, w, h, bw, bh, rp.dof_strength, t_shade);
        self.render_stage_bloom_and_tonemap(pool, w, h, bw, bh, check_dof, rp, hud_rgba);

        let t_end = Instant::now();
        self.build_timing_stats(
            t0, t_bin, t_shade, t_dof_done, t_end, num_tiles,
            &empty_tiles_cnt, &total_blocks_cnt, &interp4x4_cnt, &max_tile_us,
            &cls_sky_cnt, &cls_water_cnt, &cls_road_cnt, &cls_ellip_cnt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_timing_stats(
        &self,
        t0: Instant,
        t_bin: Instant,
        t_shade: Instant,
        t_dof: Instant,
        t_end: Instant,
        num_tiles: usize,
        empty_tiles_cnt: &AtomicUsize,
        total_blocks_cnt: &AtomicUsize,
        interp4x4_cnt: &AtomicUsize,
        max_tile_us: &AtomicU32,
        cls_sky_cnt: &AtomicUsize,
        cls_water_cnt: &AtomicUsize,
        cls_road_cnt: &AtomicUsize,
        cls_ellip_cnt: &AtomicUsize,
    ) -> CpuTimingStats {
        let e_tiles = empty_tiles_cnt.load(Ordering::Relaxed);
        let t_blocks = total_blocks_cnt.load(Ordering::Relaxed);
        let i_blocks = interp4x4_cnt.load(Ordering::Relaxed);
        let c_sky = cls_sky_cnt.load(Ordering::Relaxed);
        let c_wtr = cls_water_cnt.load(Ordering::Relaxed);
        let c_rd = cls_road_cnt.load(Ordering::Relaxed);
        let c_el = cls_ellip_cnt.load(Ordering::Relaxed);
        let c_tot = (c_sky + c_wtr + c_rd + c_el).max(1) as f32;
        CpuTimingStats {
            bin_ms: (t_bin - t0).as_secs_f32() * 1000.0,
            shade_ms: (t_shade - t_bin).as_secs_f32() * 1000.0,
            dof_ms: (t_dof - t_shade).as_secs_f32() * 1000.0,
            post_ms: (t_end - t_dof).as_secs_f32() * 1000.0,
            total_ms: (t_end - t0).as_secs_f32() * 1000.0,
            empty_tile_pct: 100.0 * (e_tiles as f32) / (num_tiles.max(1) as f32),
            interp4x4_pct: 100.0 * (i_blocks as f32) / (t_blocks.max(1) as f32),
            max_tile_ms: (max_tile_us.load(Ordering::Relaxed) as f32) * 0.001,
            px_sky_pct: 100.0 * (c_sky as f32) / c_tot,
            px_water_pct: 100.0 * (c_wtr as f32) / c_tot,
            px_road_pct: 100.0 * (c_rd as f32) / c_tot,
            px_ellip_pct: 100.0 * (c_el as f32) / c_tot,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_stage_primary_tiles(
    pool: &ParallelPool,
    cam: &CameraFrame,
    soa: &EllipsoidSoA,
    track: &TrackSpline,
    grid: &TileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    caches: &RenderCaches<'_>,
    hdr_ptr: SendSlicePtr<[f32; 4]>,
    z_ptr: SendSlicePtr<f32>,
    dof_active: &[AtomicBool],
    jobs: &[TileJob],
    tile_full_ro: &[u8],
    has_hf_mesh: bool,
    has_hf_implicit: bool,
    defer_vol: bool,
    check_dof: bool,
    bh: usize,
    empty_tiles_cnt: &AtomicUsize,
    total_blocks_cnt: &AtomicUsize,
    interp4x4_cnt: &AtomicUsize,
    max_tile_us: &AtomicU32,
    cls_sky_cnt: &AtomicUsize,
    cls_water_cnt: &AtomicUsize,
    cls_road_cnt: &AtomicUsize,
    cls_ellip_cnt: &AtomicUsize,
) {
    let w = cam.w;
    let h = cam.h;
    let tiles_x = grid.tiles_x;

        pool.par_for(jobs.len(), 1, |js, je| {
            let mut local_empty_tiles = 0usize;
            let mut local_total_blocks = 0usize;
            let mut local_interp4 = 0usize;
            let mut local_max_us = 0u32;
            let mut local_cls = [0usize; 4];
            for &job in &jobs[js..je] {
                let heavy_job = job.len == 1;
                let t_job = if heavy_job { Some(Instant::now()) } else { None };
                for ti in 0..(job.len as usize) {
                let t_id = job.ids[ti] as usize;
                let ec = grid.ellip_counts[t_id];
                let tc = grid.track_counts[t_id];
                let ty = t_id / tiles_x;
                let tx = t_id % tiles_x;
                let y0 = ty * TILE_SIZE;
                let y1 = (y0 + TILE_SIZE).min(h);
                let x0 = tx * TILE_SIZE;
                let x1 = (x0 + TILE_SIZE).min(w);
                if (has_hf_mesh || has_hf_implicit) && ec == 0 && tc == 0 && unsafe { *tile_full_ro.get_unchecked(t_id) } != 0 {
                    for py in y0..y1 {
                        let row = py * w;
                        for px in x0..x1 {
                            unsafe { z_ptr.write(row + px, FAR_VIEW_DIST); }
                        }
                    }
                    continue;
                }
                let mut tile_has_dof = false;

                let vc = !defer_vol && (grid.plume_mask[t_id] != 0 || grid.mote_mask[t_id] != 0);
                let is_empty_tile = ec == 0 && tc == 0 && !vc;
                if is_empty_tile {
                    local_empty_tiles += 1;
                }

                let full_tile = x1 - x0 == 16 && y1 - y0 == 16;
                if is_empty_tile && full_tile {
                    render_primary_empty_tile(
                        cam, hdr_ptr, z_ptr, dof_active, w, x0, y0, y1, tx, ty,
                        grid, soa, track, rp, lanterns, caches, check_dof, bh,
                        &mut local_total_blocks, &mut local_interp4, &mut local_cls, &mut tile_has_dof,
                    );
                    continue;
                } else if full_tile {
                    // Quadrants free of ellipsoids promote directly to 8x8 coherency before 4x4 sub-blocks
                    let e_sub = grid.ellip_submask[t_id];
                    let t_sub = grid.track_submask[t_id];
                    let v_sub = grid.vol_submask[t_id];
                    let only_sq = job.sub_quad;
                    for qy in [0usize, 8usize] {
                        let base_row = if qy == 0 { 0usize } else { 2usize };
                        for qx in [0usize, 8usize] {
                            let base_col = if qx == 0 { 0usize } else { 2usize };
                            if only_sq != 0 {
                                let sq_id = ((qy >> 3) << 1) | (qx >> 3);
                                if (sq_id as u8 + 1) != only_sq {
                                    continue;
                                }
                            }
                            let quad_mask = (if qy == 0 { 0x0033_u16 } else { 0x3300_u16 })
                                << (if qx == 0 { 0 } else { 2 });
                            if (e_sub & quad_mask) == 0 {
                                let px = x0 + qx;
                                let py = y0 + qy;
                                let skip_t_q = (t_sub & quad_mask) == 0;
                                let skip_v_q = defer_vol || (v_sub & quad_mask) == 0;
                                let (c00, t00, z00) = shade_pixel_ext(cam, px, py, tx, ty, grid, soa, track, rp, lanterns, caches, true, skip_t_q, skip_v_q);
                                let (c70, t70, z70) = shade_pixel_ext(cam, px + 7, py, tx, ty, grid, soa, track, rp, lanterns, caches, true, skip_t_q, skip_v_q);
                                let (c07, t07, z07) = shade_pixel_ext(cam, px, py + 7, tx, ty, grid, soa, track, rp, lanterns, caches, true, skip_t_q, skip_v_q);
                                let (c77, t77, z77) = shade_pixel_ext(cam, px + 7, py + 7, tx, ty, grid, soa, track, rp, lanterns, caches, true, skip_t_q, skip_v_q);
                                let far_band8 = py < (h * 45) / 100;
                                let track_miss_8 = far_band8 && !skip_t_q && t00 != 6 && t00 != 7;
                                let same8 = !track_miss_8
                                    && t00 == t70
                                    && t00 == t07
                                    && t00 == t77
                                    && (t00 <= 2 || t00 == 4 || t00 == 6 || t00 == 8);
                                let thresh8 = if t00 == 0 {
                                    0.048
                                } else if t00 == 8 {
                                    0.055
                                } else if t00 == 6 {
                                    0.056
                                } else if t00 == 2 {
                                    0.030
                                } else if t00 == 4 {
                                    0.028
                                } else {
                                    0.026
                                };
                                let max_delta = if same8 {
                                    let min_r = c00[0].min(c70[0]).min(c07[0]).min(c77[0]);
                                    let max_r = c00[0].max(c70[0]).max(c07[0]).max(c77[0]);
                                    let min_g = c00[1].min(c70[1]).min(c07[1]).min(c77[1]);
                                    let max_g = c00[1].max(c70[1]).max(c07[1]).max(c77[1]);
                                    let min_b = c00[2].min(c70[2]).min(c07[2]).min(c77[2]);
                                    let max_b = c00[2].max(c70[2]).max(c07[2]).max(c77[2]);
                                    (max_r - min_r).max(max_g - min_g).max(max_b - min_b)
                                } else {
                                    1.0
                                };
                                if same8 && max_delta < thresh8 {
                                    local_total_blocks += 4;
                                    local_interp4 += 4;
                                    local_cls[cls_bucket(t00)] += 16;
                                    if check_dof && (c00[3].abs() >= 0.08 || c70[3].abs() >= 0.08 || c07[3].abs() >= 0.08 || c77[3].abs() >= 0.08) {
                                        tile_has_dof = true;
                                    }
                                    let inv7 = 1.0 / 7.0_f32;
                                    for oy in 0..8usize {
                                        let v = (oy as f32) * inv7;
                                        let row = (py + oy) * w;
                                        let l = [
                                            (c07[0] - c00[0]).mul_add(v, c00[0]),
                                            (c07[1] - c00[1]).mul_add(v, c00[1]),
                                            (c07[2] - c00[2]).mul_add(v, c00[2]),
                                            (c07[3] - c00[3]).mul_add(v, c00[3]),
                                        ];
                                        let r = [
                                            (c77[0] - c70[0]).mul_add(v, c70[0]),
                                            (c77[1] - c70[1]).mul_add(v, c70[1]),
                                            (c77[2] - c70[2]).mul_add(v, c70[2]),
                                            (c77[3] - c70[3]).mul_add(v, c70[3]),
                                        ];
                                        let lz = (z07 - z00).mul_add(v, z00);
                                        let rz = (z77 - z70).mul_add(v, z70);
                                        for ox in 0..8usize {
                                            let u = (ox as f32) * inv7;
                                            let val = [
                                                (r[0] - l[0]).mul_add(u, l[0]),
                                                (r[1] - l[1]).mul_add(u, l[1]),
                                                (r[2] - l[2]).mul_add(u, l[2]),
                                                (r[3] - l[3]).mul_add(u, l[3]),
                                            ];
                                            let zv = (rz - lz).mul_add(u, lz);
                                            unsafe {
                                                hdr_ptr.write(row + px + ox, val);
                                                z_ptr.write(row + px + ox, zv);
                                            }
                                        }
                                    }
                                } else {
                                    let seeds = [
                                        (0u8, (c00, t00, z00)),
                                        (1u8, (c70, t70, z70)),
                                        (2u8, (c07, t07, z07)),
                                        (3u8, (c77, t77, z77)),
                                    ];
                                    let mut idx = 0usize;
                                    for sy in [0usize, 4usize] {
                                        for sx in [0usize, 4usize] {
                                            let (si, sd) = seeds[idx];
                                            idx += 1;
                                            let bit_4 = 1u16 << ((base_row + (sy >> 2)) * 4 + (base_col + (sx >> 2)));
                                            let skip_t_4 = (t_sub & bit_4) == 0;
                                            shade_block_4x4(
                                                cam, hdr_ptr, z_ptr, w, px + sx, py + sy, tx, ty, grid, soa, track, rp, lanterns, caches,
                                                true, skip_t_4, skip_v_q, si, sd, &mut local_total_blocks, &mut local_interp4, &mut local_cls, &mut tile_has_dof,
                                            );
                                        }
                                    }
                                }
                                continue;
                            }
                            for sy4 in base_row..(base_row + 2) {
                                let py4 = y0 + sy4 * 4;
                                for sx4 in base_col..(base_col + 2) {
                                    let px4 = x0 + sx4 * 4;
                                    let bit = 1u16 << (sy4 * 4 + sx4);
                                    let skip_e = (e_sub & bit) == 0;
                                    let skip_t = (t_sub & bit) == 0;
                                    let skip_v = defer_vol || (v_sub & bit) == 0;
                                    shade_block_4x4(
                                        cam, hdr_ptr, z_ptr, w, px4, py4, tx, ty, grid, soa, track, rp, lanterns, caches,
                                        skip_e, skip_t, skip_v, 255, ([0.0; 4], 0, FAR_VIEW_DIST), &mut local_total_blocks, &mut local_interp4, &mut local_cls, &mut tile_has_dof,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    let skip_e = ec == 0;
                    let skip_t = tc == 0;
                    let skip_v = !vc;
                    let mut py = y0;
                    while py < y1 {
                        let row0 = py * w;
                        if py + 1 >= y1 {
                            for px in x0..x1 {
                                let (v, _, zv) = shade_pixel_ext(cam, px, py, tx, ty, grid, soa, track, rp, lanterns, caches, skip_e, skip_t, skip_v);
                                if v[3].abs() >= 0.08 { tile_has_dof = true; }
                                unsafe {
                                    hdr_ptr.write(row0 + px, v);
                                    z_ptr.write(row0 + px, zv);
                                }
                            }
                            break;
                        }
                        let mut px = x0;
                        while px < x1 {
                            if px + 1 >= x1 {
                                let row1 = (py + 1) * w;
                                let (v0, _, z0) = shade_pixel_ext(cam, px, py, tx, ty, grid, soa, track, rp, lanterns, caches, skip_e, skip_t, skip_v);
                                let (v1, _, z1) = shade_pixel_ext(cam, px, py + 1, tx, ty, grid, soa, track, rp, lanterns, caches, skip_e, skip_t, skip_v);
                                if v0[3].abs() >= 0.08 || v1[3].abs() >= 0.08 { tile_has_dof = true; }
                                unsafe {
                                    hdr_ptr.write(row0 + px, v0);
                                    hdr_ptr.write(row1 + px, v1);
                                    z_ptr.write(row0 + px, z0);
                                    z_ptr.write(row1 + px, z1);
                                }
                                break;
                            }
                            shade_quad_2x2(
                                cam, hdr_ptr, z_ptr, w, px, py, tx, ty, grid, soa, track, rp, lanterns, caches, skip_e, skip_t, skip_v, &mut local_cls, &mut tile_has_dof,
                            );
                            px += 2;
                        }
                        py += 2;
                    }
                }
                if check_dof && tile_has_dof {
                    let by_end = ((y1 + 3) >> 2).min(bh);
                    for slot in &dof_active[(y0 >> 2)..by_end] {
                        slot.store(true, Ordering::Relaxed);
                    }
                }
                }
                if let Some(tj) = t_job {
                    let us = tj.elapsed().as_micros() as u32;
                    if us > local_max_us {
                        local_max_us = us;
                    }
                }
            }
            empty_tiles_cnt.fetch_add(local_empty_tiles, Ordering::Relaxed);
            total_blocks_cnt.fetch_add(local_total_blocks, Ordering::Relaxed);
            interp4x4_cnt.fetch_add(local_interp4, Ordering::Relaxed);
            max_tile_us.fetch_max(local_max_us, Ordering::Relaxed);
            cls_sky_cnt.fetch_add(local_cls[0], Ordering::Relaxed);
            cls_water_cnt.fetch_add(local_cls[1], Ordering::Relaxed);
            cls_road_cnt.fetch_add(local_cls[2], Ordering::Relaxed);
            cls_ellip_cnt.fetch_add(local_cls[3], Ordering::Relaxed);
        });
}

#[allow(clippy::too_many_arguments)]
fn render_primary_empty_tile(
    cam: &CameraFrame,
    hdr_ptr: SendSlicePtr<[f32; 4]>,
    z_ptr: SendSlicePtr<f32>,
    dof_active: &[AtomicBool],
    w: usize,
    x0: usize,
    y0: usize,
    y1: usize,
    tx: usize,
    ty: usize,
    grid: &TileGrid,
    soa: &EllipsoidSoA,
    track: &TrackSpline,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    caches: &RenderCaches<'_>,
    check_dof: bool,
    bh: usize,
    local_total_blocks: &mut usize,
    local_interp4: &mut usize,
    local_cls: &mut [usize; 4],
    tile_has_dof: &mut bool,
) {
    let sky_floor = caches.cam_horizon.map_or(0.45, |ch| ch.global_max_rd_y + 0.015);
    let min_bot_ry = cam.ray_dir_px(x0, y0 + 15)[1].min(cam.ray_dir_px(x0 + 15, y0 + 15)[1]);
    let min_top_ry = cam.ray_dir_px(x0, y0)[1].min(cam.ray_dir_px(x0 + 15, y0)[1]);
    let pure_sky = rp.showcase_env == 0 && min_bot_ry > sky_floor && min_top_ry > 0.001;
    let (s00, st00, sz00) = if pure_sky {
        shade_pure_sky_pixel(cam, x0, y0, rp, caches)
    } else {
        shade_pixel_ext(cam, x0, y0, tx, ty, grid, soa, track, rp, lanterns, caches, true, true, true)
    };
    let (s10, st10, sz10) = if pure_sky {
        shade_pure_sky_pixel(cam, x0 + 15, y0, rp, caches)
    } else {
        shade_pixel_ext(cam, x0 + 15, y0, tx, ty, grid, soa, track, rp, lanterns, caches, true, true, true)
    };
    let (s01, st01, sz01) = if pure_sky {
        shade_pure_sky_pixel(cam, x0, y0 + 15, rp, caches)
    } else {
        shade_pixel_ext(cam, x0, y0 + 15, tx, ty, grid, soa, track, rp, lanterns, caches, true, true, true)
    };
    let (s11, st11, sz11) = if pure_sky {
        shade_pure_sky_pixel(cam, x0 + 15, y0 + 15, rp, caches)
    } else {
        shade_pixel_ext(cam, x0 + 15, y0 + 15, tx, ty, grid, soa, track, rp, lanterns, caches, true, true, true)
    };
    let allow16 = st00 == st10
        && st00 == st01
        && st00 == st11
        && ((st00 == 0 && rp.star_intensity <= 0.01) || st00 == 1 || st00 == 2 || st00 == 4);
    if allow16 {
        let min_r = s00[0].min(s10[0]).min(s01[0]).min(s11[0]);
        let max_r = s00[0].max(s10[0]).max(s01[0]).max(s11[0]);
        let min_g = s00[1].min(s10[1]).min(s01[1]).min(s11[1]);
        let max_g = s00[1].max(s10[1]).max(s01[1]).max(s11[1]);
        let min_b = s00[2].min(s10[2]).min(s01[2]).min(s11[2]);
        let max_b = s00[2].max(s10[2]).max(s01[2]).max(s11[2]);
        let d16 = (max_r - min_r).max(max_g - min_g).max(max_b - min_b);
        let thresh16 = if st00 == 0 {
            0.044
        } else if st00 == 2 {
            0.028
        } else if st00 == 4 {
            if rp.showcase_env != 0 { 0.032 } else { 0.016 }
        } else {
            0.022
        };
        if d16 < thresh16 {
            *local_total_blocks += 16;
            *local_interp4 += 16;
            local_cls[cls_bucket(st00)] += 64;
            if check_dof && (s00[3].abs() >= 0.08 || s10[3].abs() >= 0.08 || s01[3].abs() >= 0.08 || s11[3].abs() >= 0.08) {
                *tile_has_dof = true;
            }
            let inv15 = 1.0 / 15.0_f32;
            for oy in 0..16usize {
                let v = (oy as f32) * inv15;
                let row = (y0 + oy) * w;
                let l = [
                    (s01[0] - s00[0]).mul_add(v, s00[0]),
                    (s01[1] - s00[1]).mul_add(v, s00[1]),
                    (s01[2] - s00[2]).mul_add(v, s00[2]),
                    (s01[3] - s00[3]).mul_add(v, s00[3]),
                ];
                let r = [
                    (s11[0] - s10[0]).mul_add(v, s10[0]),
                    (s11[1] - s10[1]).mul_add(v, s10[1]),
                    (s11[2] - s10[2]).mul_add(v, s10[2]),
                    (s11[3] - s10[3]).mul_add(v, s10[3]),
                ];
                let lz = (sz01 - sz00).mul_add(v, sz00);
                let rz = (sz11 - sz10).mul_add(v, sz10);
                for ox in 0..16usize {
                    let u = (ox as f32) * inv15;
                    let val = [
                        (r[0] - l[0]).mul_add(u, l[0]),
                        (r[1] - l[1]).mul_add(u, l[1]),
                        (r[2] - l[2]).mul_add(u, l[2]),
                        (r[3] - l[3]).mul_add(u, l[3]),
                    ];
                    let zv = (rz - lz).mul_add(u, lz);
                    unsafe {
                        hdr_ptr.write(row + x0 + ox, val);
                        z_ptr.write(row + x0 + ox, zv);
                    }
                }
            }
            if check_dof && *tile_has_dof {
                let by_end = ((y1 + 3) >> 2).min(bh);
                for by in (y0 >> 2)..by_end {
                    dof_active[by].store(true, Ordering::Relaxed);
                }
            }
            return;
        }
    }
    for qy in [0usize, 8usize] {
        let py = y0 + qy;
        for qx in [0usize, 8usize] {
            let px = x0 + qx;
            let (c00, t00, z00) = if qx == 0 && qy == 0 {
                (s00, st00, sz00)
            } else if pure_sky {
                shade_pure_sky_pixel(cam, px, py, rp, caches)
            } else {
                shade_pixel_ext(cam, px, py, tx, ty, grid, soa, track, rp, lanterns, caches, true, true, true)
            };
            let (c70, t70, z70) = if qx == 8 && qy == 0 {
                (s10, st10, sz10)
            } else if pure_sky {
                shade_pure_sky_pixel(cam, px + 7, py, rp, caches)
            } else {
                shade_pixel_ext(cam, px + 7, py, tx, ty, grid, soa, track, rp, lanterns, caches, true, true, true)
            };
            let (c07, t07, z07) = if qx == 0 && qy == 8 {
                (s01, st01, sz01)
            } else if pure_sky {
                shade_pure_sky_pixel(cam, px, py + 7, rp, caches)
            } else {
                shade_pixel_ext(cam, px, py + 7, tx, ty, grid, soa, track, rp, lanterns, caches, true, true, true)
            };
            let (c77, t77, z77) = if qx == 8 && qy == 8 {
                (s11, st11, sz11)
            } else if pure_sky {
                shade_pure_sky_pixel(cam, px + 7, py + 7, rp, caches)
            } else {
                shade_pixel_ext(cam, px + 7, py + 7, tx, ty, grid, soa, track, rp, lanterns, caches, true, true, true)
            };
            let same8 = t00 == t70 && t00 == t07 && t00 == t77 && (t00 <= 2 || t00 == 4);
            let thresh8 = if t00 == 0 {
                0.048
            } else if t00 == 2 {
                0.030
            } else if t00 == 4 {
                if rp.showcase_env != 0 { 0.042 } else { 0.024 }
            } else {
                0.026
            };
            let max_delta = if same8 {
                let min_r = c00[0].min(c70[0]).min(c07[0]).min(c77[0]);
                let max_r = c00[0].max(c70[0]).max(c07[0]).max(c77[0]);
                let min_g = c00[1].min(c70[1]).min(c07[1]).min(c77[1]);
                let max_g = c00[1].max(c70[1]).max(c07[1]).max(c77[1]);
                let min_b = c00[2].min(c70[2]).min(c07[2]).min(c77[2]);
                let max_b = c00[2].max(c70[2]).max(c07[2]).max(c77[2]);
                (max_r - min_r).max(max_g - min_g).max(max_b - min_b)
            } else {
                1.0
            };
            if same8 && max_delta < thresh8 {
                *local_total_blocks += 4;
                *local_interp4 += 4;
                local_cls[cls_bucket(t00)] += 16;
                if check_dof && (c00[3].abs() >= 0.08 || c70[3].abs() >= 0.08 || c07[3].abs() >= 0.08 || c77[3].abs() >= 0.08) {
                    *tile_has_dof = true;
                }
                let inv7 = 1.0 / 7.0_f32;
                for oy in 0..8usize {
                    let v = (oy as f32) * inv7;
                    let row = (py + oy) * w;
                    let l = [
                        (c07[0] - c00[0]).mul_add(v, c00[0]),
                        (c07[1] - c00[1]).mul_add(v, c00[1]),
                        (c07[2] - c00[2]).mul_add(v, c00[2]),
                        (c07[3] - c00[3]).mul_add(v, c00[3]),
                    ];
                    let r = [
                        (c77[0] - c70[0]).mul_add(v, c70[0]),
                        (c77[1] - c70[1]).mul_add(v, c70[1]),
                        (c77[2] - c70[2]).mul_add(v, c70[2]),
                        (c77[3] - c70[3]).mul_add(v, c70[3]),
                    ];
                    let lz = (z07 - z00).mul_add(v, z00);
                    let rz = (z77 - z70).mul_add(v, z70);
                    for ox in 0..8usize {
                        let u = (ox as f32) * inv7;
                        let val = [
                            (r[0] - l[0]).mul_add(u, l[0]),
                            (r[1] - l[1]).mul_add(u, l[1]),
                            (r[2] - l[2]).mul_add(u, l[2]),
                            (r[3] - l[3]).mul_add(u, l[3]),
                        ];
                        let zv = (rz - lz).mul_add(u, lz);
                        unsafe {
                            hdr_ptr.write(row + px + ox, val);
                            z_ptr.write(row + px + ox, zv);
                        }
                    }
                }
            } else {
                let seeds = [
                    (0u8, (c00, t00, z00)),
                    (1u8, (c70, t70, z70)),
                    (2u8, (c07, t07, z07)),
                    (3u8, (c77, t77, z77)),
                ];
                let mut idx = 0usize;
                for sy in [0usize, 4usize] {
                    for sx in [0usize, 4usize] {
                        let (seed_idx, seed) = seeds[idx];
                        idx += 1;
                        shade_block_4x4(
                            cam, hdr_ptr, z_ptr, w, px + sx, py + sy, tx, ty, grid, soa, track, rp, lanterns, caches,
                            true, true, true, seed_idx, seed, local_total_blocks, local_interp4, local_cls, tile_has_dof,
                        );
                    }
                }
            }
        }
    }
    if check_dof && *tile_has_dof {
        let by_end = ((y1 + 3) >> 2).min(bh);
        for by in (y0 >> 2)..by_end {
            dof_active[by].store(true, Ordering::Relaxed);
        }
    }
}

impl CpuEcstaticaRenderer {
    fn render_stage_deferred_vols(
        &mut self,
        pool: &ParallelPool,
        cam: &CameraFrame,
        grid: &TileGrid,
        rp: &RenderParams,
        tiles_x: usize,
    ) {
        let w = cam.w;
        let h = cam.h;
        {
            let z_ro = &self.hf_zbuf;
            let hdr_vol_ptr = SendSlicePtr::new(&mut self.hdr);
            let num_tiles_v = grid.tiles_x * grid.tiles_y;
            pool.par_for(num_tiles_v, 16, |ts, te| {
                for t_id in ts..te {
                    if grid.plume_mask[t_id] == 0 && grid.mote_mask[t_id] == 0 {
                        continue;
                    }
                    let ty = t_id / tiles_x;
                    let tx = t_id % tiles_x;
                    let y0 = ty * TILE_SIZE;
                    let y1 = (y0 + TILE_SIZE).min(h);
                    let x0 = tx * TILE_SIZE;
                    let x1 = (x0 + TILE_SIZE).min(w);
                    let allow_2x2_plume = rp.showcase_env != 0;
                    let mut soft_motes_only = (grid.plume_mask[t_id] == 0 || allow_2x2_plume)
                        && (grid.mote_mask[t_id] != 0 || grid.plume_mask[t_id] != 0);
                    if soft_motes_only {
                        let mut mm = grid.mote_mask[t_id];
                        while mm != 0 {
                            let mi = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            if mi < grid.motes.len() && grid.motes[mi].lineiness >= 0.35 {
                                soft_motes_only = false;
                                break;
                            }
                        }
                    }
                    if soft_motes_only && (x1 - x0) >= 2 && (y1 - y0) >= 2 {
                        let mut py = y0;
                        while py < y1 {
                            let mut px = x0;
                            while px < x1 {
                                let p00 = py * w + px;
                                let px1 = (px + 1).min(x1 - 1);
                                let py1 = (py + 1).min(y1 - 1);
                                let z00 = unsafe { *z_ro.get_unchecked(p00) }.min(FAR_VIEW_DIST);
                                let z10 = unsafe { *z_ro.get_unchecked(py * w + px1) }.min(FAR_VIEW_DIST);
                                let z01 = unsafe { *z_ro.get_unchecked(py1 * w + px) }.min(FAR_VIEW_DIST);
                                let z11 = unsafe { *z_ro.get_unchecked(py1 * w + px1) }.min(FAR_VIEW_DIST);
                                let z_min = z00.min(z10).min(z01).min(z11);
                                let z_max = z00.max(z10).max(z01).max(z11);
                                if (z_max - z_min) < 0.35 {
                                    let rd = cam.ray_dir_px(px, py);
                                    let jitter = (((px.wrapping_mul(374761393) ^ py.wrapping_mul(668265263)) & 15) as f32) * (1.0 / 16.0) - 0.5;
                                    let (v_emit, v_trans) = eval_volumetric_exhaust_and_motes(
                                        cam.eye, rd, z_min, t_id, jitter, grid, rp,
                                    );
                                    if v_trans < 0.999 || (v_emit[0] + v_emit[1] + v_emit[2]) > 1e-4 {
                                        for oy in 0..2usize {
                                            let yy = py + oy;
                                            if yy >= y1 { break; }
                                            for ox in 0..2usize {
                                                let xx = px + ox;
                                                if xx >= x1 { break; }
                                                let pidx = yy * w + xx;
                                                let cur = unsafe { *hdr_vol_ptr.get_mut(pidx) };
                                                unsafe {
                                                    hdr_vol_ptr.write(
                                                        pidx,
                                                        [
                                                            cur[0] * v_trans + v_emit[0],
                                                            cur[1] * v_trans + v_emit[1],
                                                            cur[2] * v_trans + v_emit[2],
                                                            cur[3],
                                                        ],
                                                    );
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    for oy in 0..2usize {
                                        let yy = py + oy;
                                        if yy >= y1 { break; }
                                        for ox in 0..2usize {
                                            let xx = px + ox;
                                            if xx >= x1 { break; }
                                            let pidx = yy * w + xx;
                                            let rd = cam.ray_dir_px(xx, yy);
                                            let ray_t_max = unsafe { *z_ro.get_unchecked(pidx) }.min(FAR_VIEW_DIST);
                                            let jitter = (((xx.wrapping_mul(374761393) ^ yy.wrapping_mul(668265263)) & 15) as f32) * (1.0 / 16.0) - 0.5;
                                            let (v_emit, v_trans) = eval_volumetric_exhaust_and_motes(
                                                cam.eye, rd, ray_t_max, t_id, jitter, grid, rp,
                                            );
                                            if v_trans < 0.999 || (v_emit[0] + v_emit[1] + v_emit[2]) > 1e-4 {
                                                let cur = unsafe { *hdr_vol_ptr.get_mut(pidx) };
                                                unsafe {
                                                    hdr_vol_ptr.write(
                                                        pidx,
                                                        [
                                                            cur[0] * v_trans + v_emit[0],
                                                            cur[1] * v_trans + v_emit[1],
                                                            cur[2] * v_trans + v_emit[2],
                                                            cur[3],
                                                        ],
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                px += 2;
                            }
                            py += 2;
                        }
                        continue;
                    }
                    for py in y0..y1 {
                        let row = py * w;
                        for px in x0..x1 {
                            let pidx = row + px;
                            let rd = cam.ray_dir_px(px, py);
                            let ray_t_max = unsafe { *z_ro.get_unchecked(pidx) }.min(FAR_VIEW_DIST);
                            let jitter = (((px.wrapping_mul(374761393) ^ py.wrapping_mul(668265263)) & 15) as f32) * (1.0 / 16.0) - 0.5;
                            let (v_emit, v_trans) = eval_volumetric_exhaust_and_motes(
                                cam.eye, rd, ray_t_max, t_id, jitter, grid, rp,
                            );
                            if v_trans < 0.999 || (v_emit[0] + v_emit[1] + v_emit[2]) > 1e-4 {
                                let cur = unsafe { *hdr_vol_ptr.get_mut(pidx) };
                                unsafe {
                                    hdr_vol_ptr.write(
                                        pidx,
                                        [
                                            cur[0] * v_trans + v_emit[0],
                                            cur[1] * v_trans + v_emit[1],
                                            cur[2] * v_trans + v_emit[2],
                                            cur[3],
                                        ],
                                    );
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    fn render_stage_dof_and_bloom_extract(
        &mut self,
        pool: &ParallelPool,
        w: usize,
        h: usize,
        bw: usize,
        bh: usize,
        dof_strength: f32,
        t_shade: Instant,
    ) -> Instant {
        let t_dof_done;
        if dof_strength < 0.02 {
            t_dof_done = t_shade;
            let hdr_ro = &self.hdr;
            let ba_ptr = SendSlicePtr::new(&mut self.bloom_a);
            pool.par_for(bh, 8, |by0, by1| {
                for by in by0..by1 {
                    let sy_base = by * 4;
                    for bx in 0..bw {
                        let sx_base = bx * 4;
                        let mut acc = [0.0_f32; 3];
                        let mut w_tot = 0.0_f32;
                        for dy in 0..4usize {
                            let sy = (sy_base + dy).min(h - 1);
                            let row = sy * w;
                            for dx in 0..4usize {
                                let sx = (sx_base + dx).min(w - 1);
                                let c = unsafe { *hdr_ro.get_unchecked(row + sx) };
                                let lum = (c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722).max(0.0);
                                let kw = 1.0 / (1.0 + lum);
                                acc[0] += c[0].max(0.0) * kw;
                                acc[1] += c[1].max(0.0) * kw;
                                acc[2] += c[2].max(0.0) * kw;
                                w_tot += kw;
                            }
                        }
                        let inv_w = if w_tot > 1e-6 { 1.0 / w_tot } else { 0.0 };
                        let p = [acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w];
                        let lum = p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722;
                        let ex = (lum - 0.96).max(0.0);
                        let thr = (ex * ex / (ex + 0.32).max(1e-4)) / lum.max(1e-4);
                        unsafe {
                            ba_ptr.write(by * bw + bx, [p[0] * thr, p[1] * thr, p[2] * thr, 0.0]);
                        }
                    }
                }
            });
        } else {
            // Per-4x4-tile min-negative-CoC pass for near-field foreground bleed
            let hdr_ro = &self.hdr;
            let dof_ptr = SendSlicePtr::new(&mut self.dof);
            let ba_ptr = SendSlicePtr::new(&mut self.bloom_a);
            let dof_active_ro = &self.dof_band_active;
            let tile_min_ptr = SendSlicePtr::new(&mut self.dof_tile_min_neg);
            pool.par_for(bh, 8, |by0, by1| {
                for by in by0..by1 {
                    let sy_base = by * 4;
                    let band_has = dof_active_ro[by].load(Ordering::Relaxed);
                    for bx in 0..bw {
                        let mut mn = 0.0_f32;
                        if band_has {
                            let sx_base = bx * 4;
                            for dy in 0..4usize {
                                let sy = (sy_base + dy).min(h - 1);
                                let row = sy * w;
                                for dx in 0..4usize {
                                    let sx = (sx_base + dx).min(w - 1);
                                    let coc = unsafe { (*hdr_ro.get_unchecked(row + sx))[3] };
                                    if coc < mn {
                                        mn = coc;
                                    }
                                }
                            }
                        }
                        unsafe { tile_min_ptr.write(by * bw + bx, mn); }
                    }
                }
            });
            let tile_min_ro = &self.dof_tile_min_neg;
            // IGN-rotated 8-tap Vogel disk (smooth, pop-free)
            let vogel8: [[f32; 2]; 8] = [
                [0.250, 0.000], [-0.320, 0.295], [0.038, -0.558], [0.520, 0.458],
                [-0.778, -0.136], [0.468, -0.730], [0.272, 0.892], [-0.902, 0.445],
            ];
            let max_rad = (0.006 * (h as f32)).clamp(3.0, 10.0);
            pool.par_for(bh, 4, |by0, by1| {
                let wf = (w - 1) as f32;
                let hf = (h - 1) as f32;
                for by in by0..by1 {
                    let mut band_near_bleed = false;
                    let by_lo = by.saturating_sub(1);
                    let by_hi = (by + 1).min(bh - 1);
                    let band_has_dof = dof_active_ro[by].load(Ordering::Relaxed);
                    if !band_has_dof {
                        for nby in by_lo..=by_hi {
                            if dof_active_ro[nby].load(Ordering::Relaxed) {
                                band_near_bleed = true;
                                break;
                            }
                        }
                    }
                    if band_has_dof || band_near_bleed {
                        let y0 = (by * 4).min(h);
                        let y1 = (y0 + 4).min(h);
                        for py in y0..y1 {
                            let row = py * w;
                            let pyf = py as f32;
                            for px in 0..w {
                                let c = unsafe { *hdr_ro.get_unchecked(row + px) };
                                let bx = (px >> 2).min(bw - 1);
                                let bx_lo = bx.saturating_sub(1);
                                let bx_hi = (bx + 1).min(bw - 1);
                                let mut min_neg = 0.0_f32;
                                for nby in by_lo..=by_hi {
                                    let nrow = nby * bw;
                                    for nbx in bx_lo..=bx_hi {
                                        let v = unsafe { *tile_min_ro.get_unchecked(nrow + nbx) };
                                        if v < min_neg {
                                            min_neg = v;
                                        }
                                    }
                                }
                                let coc_abs = c[3].abs();
                                let near_rad = (-min_neg).min(1.0);
                                let gather_coc = coc_abs.max(near_rad);
                                if gather_coc < 0.08 {
                                    if band_has_dof {
                                        unsafe { dof_ptr.write(row + px, c); }
                                    }
                                    continue;
                                }
                                let rad = gather_coc * max_rad;
                                let pxf = px as f32;
                                let ang = ign_f32(pxf, pyf) * (2.0 * std::f32::consts::PI);
                                let (sa, ca) = ang.sin_cos();
                                let is_bg = c[3] >= 0.0;
                                let mut acc = [c[0], c[1], c[2]];
                                let mut w_tot = 1.0_f32;
                                for tap in vogel8 {
                                    let rx = tap[0] * ca - tap[1] * sa;
                                    let ry = tap[0] * sa + tap[1] * ca;
                                    let sx = (pxf + rx * rad + 0.5).clamp(0.0, wf) as usize;
                                    let sy = (pyf + ry * rad + 0.5).clamp(0.0, hf) as usize;
                                    let sc = unsafe { *hdr_ro.get_unchecked(sy * w + sx) };
                                    let tap_w = if is_bg {
                                        if sc[3] < 0.0 {
                                            // Foreground bleed over background
                                            (-sc[3]).min(1.0) * 1.25
                                        } else if sc[3] >= c[3] - 0.05 {
                                            0.25 + 0.75 * sc[3].min(1.0)
                                        } else {
                                            0.0
                                        }
                                    } else {
                                        // Foreground center: accept foreground strongly, softly reject sharp bg
                                        0.20 + 0.80 * (-sc[3]).clamp(0.0, 1.0)
                                    };
                                    acc[0] += sc[0] * tap_w;
                                    acc[1] += sc[1] * tap_w;
                                    acc[2] += sc[2] * tap_w;
                                    w_tot += tap_w;
                                }
                                let inv = 1.0 / w_tot;
                                unsafe {
                                    dof_ptr.write(row + px, [acc[0] * inv, acc[1] * inv, acc[2] * inv, c[3]]);
                                }
                            }
                        }
                    }
                    let sy_base = by * 4;
                    let use_dof_buf = band_has_dof || band_near_bleed;
                    for bx in 0..bw {
                        let sx_base = bx * 4;
                        let mut acc = [0.0_f32; 3];
                        let mut w_tot = 0.0_f32;
                        for dy in 0..4usize {
                            let sy = (sy_base + dy).min(h - 1);
                            let row = sy * w;
                            for dx in 0..4usize {
                                let sx = (sx_base + dx).min(w - 1);
                                let c = if use_dof_buf && sy < h {
                                    let d_c = unsafe { *dof_ptr.get_mut(row + sx) };
                                    if band_has_dof || d_c[3] != 0.0 { d_c } else { unsafe { *hdr_ro.get_unchecked(row + sx) } }
                                } else {
                                    unsafe { *hdr_ro.get_unchecked(row + sx) }
                                };
                                let lum = (c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722).max(0.0);
                                let kw = 1.0 / (1.0 + lum);
                                acc[0] += c[0].max(0.0) * kw;
                                acc[1] += c[1].max(0.0) * kw;
                                acc[2] += c[2].max(0.0) * kw;
                                w_tot += kw;
                            }
                        }
                        let inv_w = if w_tot > 1e-6 { 1.0 / w_tot } else { 0.0 };
                        let p = [acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w];
                        let lum = p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722;
                        let ex = (lum - 0.96).max(0.0);
                        let thr = (ex * ex / (ex + 0.32).max(1e-4)) / lum.max(1e-4);
                        unsafe {
                            ba_ptr.write(by * bw + bx, [p[0] * thr, p[1] * thr, p[2] * thr, 0.0]);
                        }
                    }
                }
            });
            t_dof_done = Instant::now();
        }
        t_dof_done
    }

    #[allow(clippy::too_many_arguments)]
    fn render_stage_bloom_and_tonemap(
        &mut self,
        pool: &ParallelPool,
        w: usize,
        h: usize,
        bw: usize,
        bh: usize,
        check_dof: bool,
        rp: &RenderParams,
        hud_rgba: Option<&[u8]>,
    ) {
        let hdr_ro = &self.hdr;
        let dof_ro = &self.dof;
        let dof_active_ro = &self.dof_band_active;
        let bw2 = (bw / 2).max(16);
        let bh2 = (bh / 2).max(16);

        let ba_ro = &self.bloom_a;
        let bb_ptr = SendSlicePtr::new(&mut self.bloom_b);
        let bhnz_ptr = SendSlicePtr::new(&mut self.bloom_h_nz);
        let any_bloom_h = AtomicBool::new(false);
        let weights = [0.227027_f32, 0.1945946, 0.1216216, 0.054054, 0.016216];
        let use_avx2 = crate::ecstatica_core::cpu_has_avx2_fma();
        pool.par_for(bh, 16, |by0, by1| {
            let mut local_any_h = false;
            for by in by0..by1 {
                let row = by * bw;
                let mut row_nz = false;
                for bx in 0..bw {
                    let c = ba_ro[row + bx];
                    if c[0] + c[1] + c[2] > 1e-4 {
                        row_nz = true;
                        break;
                    }
                }
                unsafe { bhnz_ptr.write(by, row_nz); }
                if !row_nz {
                    for bx in 0..bw {
                        unsafe { bb_ptr.write(row + bx, [0.0; 4]); }
                    }
                    continue;
                }
                local_any_h = true;
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        bloom_blur_h_row_avx2(ba_ro, bb_ptr, row, bw, &weights);
                    }
                    continue;
                }
                for bx in 0..bw {
                    let c0 = ba_ro[row + bx];
                    let mut acc = [c0[0] * weights[0], c0[1] * weights[0], c0[2] * weights[0], 0.0];
                    for k in 1..5 {
                        let cp = ba_ro[row + (bx + k).min(bw - 1)];
                        let cm = ba_ro[row + bx.saturating_sub(k)];
                        let wk = weights[k];
                        acc[0] += (cp[0] + cm[0]) * wk;
                        acc[1] += (cp[1] + cm[1]) * wk;
                        acc[2] += (cp[2] + cm[2]) * wk;
                    }
                    unsafe { bb_ptr.write(row + bx, acc); }
                }
            }
            if local_any_h {
                any_bloom_h.store(true, Ordering::Relaxed);
            }
        });

        if any_bloom_h.load(Ordering::Relaxed) {
            let bb_ro = &self.bloom_b;
            let bhnz_ro = &self.bloom_h_nz;
            let ba_ptr2 = SendSlicePtr::new(&mut self.bloom_a);
            let bvnz_ptr = SendSlicePtr::new(&mut self.bloom_v_nz);
            pool.par_for(bh, 16, |by0, by1| {
                for by in by0..by1 {
                    let y_lo = by.saturating_sub(4);
                    let y_hi = (by + 4).min(bh - 1);
                    let mut any_v = false;
                    for sy in y_lo..=y_hi {
                        if bhnz_ro[sy] {
                            any_v = true;
                            break;
                        }
                    }
                    unsafe { bvnz_ptr.write(by, any_v); }
                    let row = by * bw;
                    if !any_v {
                        for bx in 0..bw {
                            unsafe { ba_ptr2.write(row + bx, [0.0; 4]); }
                        }
                        continue;
                    }
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            bloom_blur_v_row_avx2(bb_ro, ba_ptr2, by, bw, bh, &weights);
                        }
                        continue;
                    }
                    for bx in 0..bw {
                        let c0 = bb_ro[row + bx];
                        let mut acc = [c0[0] * weights[0], c0[1] * weights[0], c0[2] * weights[0], 0.0];
                        for k in 1..5 {
                            let cp = bb_ro[(by + k).min(bh - 1) * bw + bx];
                            let cm = bb_ro[by.saturating_sub(k) * bw + bx];
                            let wk = weights[k];
                            acc[0] += (cp[0] + cm[0]) * wk;
                            acc[1] += (cp[1] + cm[1]) * wk;
                            acc[2] += (cp[2] + cm[2]) * wk;
                        }
                        unsafe { ba_ptr2.write(row + bx, acc); }
                    }
                }
            });

            // 1/8-res pyramid level for wider, smoother bloom halo
            let ba_ro2 = &self.bloom_a;
            let bc_ptr = SendSlicePtr::new(&mut self.bloom_c);
            pool.par_for(bh2, 8, |y0, y1| {
                for y in y0..y1 {
                    let sy0 = (y * 2).min(bh - 1);
                    let sy1 = (sy0 + 1).min(bh - 1);
                    for x in 0..bw2 {
                        let sx0 = (x * 2).min(bw - 1);
                        let sx1 = (sx0 + 1).min(bw - 1);
                        let a = ba_ro2[sy0 * bw + sx0];
                        let b = ba_ro2[sy0 * bw + sx1];
                        let c = ba_ro2[sy1 * bw + sx0];
                        let d = ba_ro2[sy1 * bw + sx1];
                        unsafe {
                            bc_ptr.write(y * bw2 + x, [
                                0.25 * (a[0] + b[0] + c[0] + d[0]),
                                0.25 * (a[1] + b[1] + c[1] + d[1]),
                                0.25 * (a[2] + b[2] + c[2] + d[2]),
                                0.0,
                            ]);
                        }
                    }
                }
            });
            let bc_ro = &self.bloom_c;
            let bd_ptr = SendSlicePtr::new(&mut self.bloom_d);
            pool.par_for(bh2, 8, |y0, y1| {
                for y in y0..y1 {
                    let row = y * bw2;
                    for x in 0..bw2 {
                        let c0 = bc_ro[row + x];
                        let mut acc = [c0[0] * weights[0], c0[1] * weights[0], c0[2] * weights[0], 0.0];
                        for k in 1..5 {
                            let cp = bc_ro[row + (x + k).min(bw2 - 1)];
                            let cm = bc_ro[row + x.saturating_sub(k)];
                            let wk = weights[k];
                            acc[0] += (cp[0] + cm[0]) * wk;
                            acc[1] += (cp[1] + cm[1]) * wk;
                            acc[2] += (cp[2] + cm[2]) * wk;
                        }
                        unsafe { bd_ptr.write(row + x, acc); }
                    }
                }
            });
            let bd_ro = &self.bloom_d;
            let bc_ptr2 = SendSlicePtr::new(&mut self.bloom_c);
            pool.par_for(bh2, 8, |y0, y1| {
                for y in y0..y1 {
                    for x in 0..bw2 {
                        let c0 = bd_ro[y * bw2 + x];
                        let mut acc = [c0[0] * weights[0], c0[1] * weights[0], c0[2] * weights[0], 0.0];
                        for k in 1..5 {
                            let cp = bd_ro[(y + k).min(bh2 - 1) * bw2 + x];
                            let cm = bd_ro[y.saturating_sub(k) * bw2 + x];
                            let wk = weights[k];
                            acc[0] += (cp[0] + cm[0]) * wk;
                            acc[1] += (cp[1] + cm[1]) * wk;
                            acc[2] += (cp[2] + cm[2]) * wk;
                        }
                        unsafe { bc_ptr2.write(y * bw2 + x, acc); }
                    }
                }
            });
            // Blend 1/8-res halo into 1/4-res bloom_a
            let bc_ro2 = &self.bloom_c;
            let ba_ptr3 = SendSlicePtr::new(&mut self.bloom_a);
            pool.par_for(bh, 16, |by0, by1| {
                for by in by0..by1 {
                    let fy = ((by as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (bh2 - 1) as f32);
                    let iy0 = (fy as usize).min(bh2.saturating_sub(2));
                    let ty = fy - iy0 as f32;
                    for bx in 0..bw {
                        let fx = ((bx as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (bw2 - 1) as f32);
                        let ix0 = (fx as usize).min(bw2.saturating_sub(2));
                        let tx = fx - ix0 as f32;
                        let c00 = bc_ro2[iy0 * bw2 + ix0];
                        let c10 = bc_ro2[iy0 * bw2 + ix0 + 1];
                        let c01 = bc_ro2[(iy0 + 1) * bw2 + ix0];
                        let c11 = bc_ro2[(iy0 + 1) * bw2 + ix0 + 1];
                        let w00 = (1.0 - tx) * (1.0 - ty);
                        let w10 = tx * (1.0 - ty);
                        let w01 = (1.0 - tx) * ty;
                        let w11 = tx * ty;
                        let idx = by * bw + bx;
                        let cur = unsafe { *ba_ptr3.get_mut(idx) };
                        unsafe {
                            ba_ptr3.write(idx, [
                                cur[0] * 0.55 + (c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11) * 0.45,
                                cur[1] * 0.55 + (c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11) * 0.45,
                                cur[2] * 0.55 + (c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11) * 0.45,
                                0.0,
                            ]);
                        }
                    }
                }
            });
        } else {
            self.bloom_v_nz.fill(false);
        }

        let bloom_ro = &self.bloom_a;
        let bvnz_ro = &self.bloom_v_nz;
        let lut = &self.aces_lut;
        let vig_x_ro = &self.vig_x;
        let out_ptr = SendSlicePtr::new(&mut self.rgba8);
        let inv_h = 1.0 / (h as f32);
        let hud_opt = hud_rgba.filter(|b| b.len() == w * h * 4);
        let bw_max_idx = bw.saturating_sub(2);
        let bh_max_idx = bh.saturating_sub(2);
        let exposure = rp.exposure;
        pool.par_for(h, 16, |y0, y1| {
            for py in y0..y1 {
                let by_dof = (py >> 2).min(bh - 1);
                let src_buf = if check_dof && dof_active_ro[by_dof].load(Ordering::Relaxed) {
                    dof_ro
                } else {
                    hdr_ro
                };
                // Center-aligned quarter-res upsample
                let fby = ((py as f32 + 0.5) * 0.25 - 0.5).clamp(0.0, (bh - 1) as f32);
                let by0 = (fby as usize).min(bh_max_idx);
                let ty = (fby - by0 as f32).clamp(0.0, 1.0);
                let br0 = by0 * bw;
                let br1 = (by0 + 1).min(bh - 1) * bw;
                let row_has_bloom = bvnz_ro[by0] || bvnz_ro[(by0 + 1).min(bh - 1)];
                let uvy = (py as f32 + 0.5) * inv_h - 0.5;
                let row_d = py * w;
                let vig_y = uvy * uvy * 0.34;
                let row_base_vig = 1.0 - vig_y;
                let hud_band = hud_opt.filter(|_| py < 108 || py + 108 >= h);

                if !row_has_bloom && hud_band.is_none() {
                    for px in 0..w {
                        unsafe {
                            let vig = row_base_vig - *vig_x_ro.get_unchecked(px);
                            let src = *src_buf.get_unchecked(row_d + px);
                            let d = ign_tri_i32(px, py);
                            let packed = tonemap_pack_hdr4_pixel(src, exposure * vig, LUT_MAX_F, lut, d);
                            out_ptr.write_u32_unaligned((row_d + px) * 4, packed);
                        }
                    }
                    continue;
                }

                for px in 0..w {
                    let fbx = ((px as f32 + 0.5) * 0.25 - 0.5).clamp(0.0, (bw - 1) as f32);
                    let bx0 = (fbx as usize).min(bw_max_idx);
                    let tx = (fbx - bx0 as f32).clamp(0.0, 1.0);
                    let vig = row_base_vig - unsafe { *vig_x_ro.get_unchecked(px) };
                    let src = unsafe { *src_buf.get_unchecked(row_d + px) };
                    let (c00, c10, c01, c11) = unsafe {
                        (
                            *bloom_ro.get_unchecked(br0 + bx0),
                            *bloom_ro.get_unchecked(br0 + (bx0 + 1).min(bw - 1)),
                            *bloom_ro.get_unchecked(br1 + bx0),
                            *bloom_ro.get_unchecked(br1 + (bx0 + 1).min(bw - 1)),
                        )
                    };
                    let w00 = (1.0 - tx) * (1.0 - ty);
                    let w10 = tx * (1.0 - ty);
                    let w01 = (1.0 - tx) * ty;
                    let w11 = tx * ty;
                    let bl = [
                        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
                        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
                        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
                    ];
                    let rgb = [
                        src[0] + bl[0] * rp.bloom_strength,
                        src[1] + bl[1] * rp.bloom_strength,
                        src[2] + bl[2] * rp.bloom_strength,
                    ];
                    let d = ign_tri_i32(px, py);
                    let mut packed = tonemap_pack_rgb3_pixel(rgb, exposure * vig, LUT_MAX_F, lut, d);
                    let pidx = (row_d + px) * 4;
                    if let Some(hud) = hud_band {
                        let ha = hud[pidx + 3] as u32;
                        if ha > 0 {
                            let inv = 255 - ha;
                            let r = packed & 0xFF;
                            let g = (packed >> 8) & 0xFF;
                            let b = (packed >> 16) & 0xFF;
                            let rr = (hud[pidx] as u32 * ha + r * inv) / 255;
                            let gg = (hud[pidx + 1] as u32 * ha + g * inv) / 255;
                            let bb = (hud[pidx + 2] as u32 * ha + b * inv) / 255;
                            packed = rr | (gg << 8) | (bb << 16) | 0xFF00_0000;
                        }
                    }
                    unsafe {
                        out_ptr.write_u32_unaligned(pidx, packed);
                    }
                }
            }
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bloom_blur_h_row_avx2(
    src: &[[f32; 4]],
    dst: SendSlicePtr<[f32; 4]>,
    row: usize,
    bw: usize,
    weights: &[f32; 5],
) {
    use std::arch::x86_64::*;
    let w0 = _mm_set1_ps(weights[0]);
    let w1 = _mm_set1_ps(weights[1]);
    let w2 = _mm_set1_ps(weights[2]);
    let w3 = _mm_set1_ps(weights[3]);
    let w4 = _mm_set1_ps(weights[4]);
    let max_x = bw - 1;
    let ws = [w1, w2, w3, w4];
    for bx in 0..bw {
        let mut acc = _mm_mul_ps(_mm_loadu_ps(src.get_unchecked(row + bx).as_ptr()), w0);
        for (k, &wk) in ws.iter().enumerate() {
            let step = k + 1;
            let xp = (bx + step).min(max_x);
            let xm = bx.saturating_sub(step);
            let vp = _mm_loadu_ps(src.get_unchecked(row + xp).as_ptr());
            let vm = _mm_loadu_ps(src.get_unchecked(row + xm).as_ptr());
            acc = _mm_fmadd_ps(_mm_add_ps(vp, vm), wk, acc);
        }
        let mut out = [0.0_f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), acc);
        out[3] = 0.0;
        dst.write(row + bx, out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bloom_blur_v_row_avx2(
    src: &[[f32; 4]],
    dst: SendSlicePtr<[f32; 4]>,
    by: usize,
    bw: usize,
    bh: usize,
    weights: &[f32; 5],
) {
    use std::arch::x86_64::*;
    let w0 = _mm_set1_ps(weights[0]);
    let w1 = _mm_set1_ps(weights[1]);
    let w2 = _mm_set1_ps(weights[2]);
    let w3 = _mm_set1_ps(weights[3]);
    let w4 = _mm_set1_ps(weights[4]);
    let row = by * bw;
    let max_y = bh - 1;
    let rows_p = [
        (by + 1).min(max_y) * bw,
        (by + 2).min(max_y) * bw,
        (by + 3).min(max_y) * bw,
        (by + 4).min(max_y) * bw,
    ];
    let rows_m = [
        by.saturating_sub(1) * bw,
        by.saturating_sub(2) * bw,
        by.saturating_sub(3) * bw,
        by.saturating_sub(4) * bw,
    ];
    let ws = [w1, w2, w3, w4];
    for bx in 0..bw {
        let mut acc = _mm_mul_ps(_mm_loadu_ps(src.get_unchecked(row + bx).as_ptr()), w0);
        for k in 0..4usize {
            let vp = _mm_loadu_ps(src.get_unchecked(rows_p[k] + bx).as_ptr());
            let vm = _mm_loadu_ps(src.get_unchecked(rows_m[k] + bx).as_ptr());
            acc = _mm_fmadd_ps(_mm_add_ps(vp, vm), ws[k], acc);
        }
        let mut out = [0.0_f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), acc);
        out[3] = 0.0;
        dst.write(row + bx, out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tonemap_pack_hdr4_avx2(src: [f32; 4], scale: f32, lut_max_f: f32, lut: &[u16], dither: i32) -> u32 {
    use std::arch::x86_64::*;
    let v_src = _mm_loadu_ps(src.as_ptr());
    let v_mul = _mm_mul_ps(v_src, _mm_set1_ps(scale));
    // Note: x86 _mm_max_ps(a, b) / _mm_min_ps(a, b) return b when a is NaN.
    // Order operands so NaN -> 0.0 and +Inf -> 1e9 (maps cleanly to u=1.0 -> lut_max_f).
    let v_scaled = _mm_min_ps(_mm_max_ps(v_mul, _mm_setzero_ps()), _mm_set1_ps(1.0e9));
    // Rational curve index: u = x / (x + 0.5)
    let v_u = _mm_div_ps(v_scaled, _mm_add_ps(v_scaled, _mm_set1_ps(0.5)));
    let v_pos = _mm_min_ps(_mm_max_ps(_mm_mul_ps(v_u, _mm_set1_ps(lut_max_f)), _mm_setzero_ps()), _mm_set1_ps(lut_max_f));
    let v_idx = _mm_cvttps_epi32(v_pos);
    let ir = _mm_cvtsi128_si32(v_idx) as usize;
    let ig = _mm_extract_epi32::<1>(v_idx) as usize;
    let ib = _mm_extract_epi32::<2>(v_idx) as usize;
    let r = ((*lut.get_unchecked(ir) as i32 + dither).clamp(0, 65280) >> 8) as u32;
    let g = ((*lut.get_unchecked(ig) as i32 + dither).clamp(0, 65280) >> 8) as u32;
    let b = ((*lut.get_unchecked(ib) as i32 + dither).clamp(0, 65280) >> 8) as u32;
    r | (g << 8) | (b << 16) | 0xFF00_0000
}

#[inline(always)]
fn tonemap_pack_hdr4_pixel(src: [f32; 4], scale: f32, lut_max_f: f32, lut: &[u16], dither: i32) -> u32 {
    if (lut_max_f as usize) >= lut.len() {
        return 0xFF00_0000;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ecstatica_core::cpu_has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2+FMA, `lut_max_f < lut.len()`.
            return unsafe { tonemap_pack_hdr4_avx2(src, scale, lut_max_f, lut, dither) };
        }
    }
    let idx_of = |v: f32| -> usize {
        let x = (v * scale).max(0.0);
        if !x.is_finite() {
            return if x.is_nan() { 0 } else { lut_max_f as usize };
        }
        let u = x / (x + 0.5);
        (u * lut_max_f).clamp(0.0, lut_max_f) as usize
    };
    let r = ((lut[idx_of(src[0])] as i32 + dither).clamp(0, 65280) >> 8) as u32;
    let g = ((lut[idx_of(src[1])] as i32 + dither).clamp(0, 65280) >> 8) as u32;
    let b = ((lut[idx_of(src[2])] as i32 + dither).clamp(0, 65280) >> 8) as u32;
    r | (g << 8) | (b << 16) | 0xFF00_0000
}

#[inline(always)]
fn tonemap_pack_rgb3_pixel(rgb: [f32; 3], scale: f32, lut_max_f: f32, lut: &[u16], dither: i32) -> u32 {
    tonemap_pack_hdr4_pixel([rgb[0], rgb[1], rgb[2], 0.0], scale, lut_max_f, lut, dither)
}

#[cfg(test)]
mod tests {
    use super::{tonemap_pack_hdr4_pixel, tonemap_pack_rgb3_pixel, LUT_SIZE};

    #[test]
    fn tonemap_pack_simd_matches_scalar_and_handles_nan() {
        let mut lut = vec![0u16; LUT_SIZE];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = ((i * 65280) / (LUT_SIZE - 1)) as u16;
        }
        let lut_max = (LUT_SIZE - 1) as f32;
        let cases = [
            ([0.0_f32, 0.0, 0.0, 0.0], 1.0_f32),
            ([0.35, 0.72, 1.45, -0.5], 1.0),
            ([-2.0, 1e6, 0.001, 0.0], 1.2),
            ([f32::NAN, -0.1, f32::INFINITY, 1.0], 0.8),
        ];
        for (hdr, scale) in cases {
            let scalar = |v: f32| -> u32 {
                let x = (v * scale).max(0.0);
                let idx = if x.is_nan() {
                    0
                } else if !x.is_finite() {
                    lut_max as usize
                } else {
                    ((x / (x + 0.5)) * lut_max).clamp(0.0, lut_max) as usize
                };
                ((lut[idx] as i32).clamp(0, 65280) >> 8) as u32
            };
            let exp = scalar(hdr[0]) | (scalar(hdr[1]) << 8) | (scalar(hdr[2]) << 16) | 0xFF00_0000;
            assert_eq!(tonemap_pack_hdr4_pixel(hdr, scale, lut_max, &lut, 0), exp);
            assert_eq!(tonemap_pack_rgb3_pixel([hdr[0], hdr[1], hdr[2]], scale, lut_max, &lut, 0), exp);
        }
    }
}
