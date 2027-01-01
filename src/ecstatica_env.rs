//! Sky cloud LUT, distant terrain horizon cache, analytic shadow/AO, PBR shading & volumetrics (ecstatica_env).

use std::f32::consts::PI;
use std::sync::OnceLock;

use crate::ecstatica_core::*;
use crate::ecstatica_track::{
    EllipsoidSoA, MaterialKind, TileGrid, SHADOW_CELL_MAX, SHADOW_GRID_N, SHADOW_WORLD_HALF,
};
use crate::hyperfocal::{
    hf_asinh_fast_f32, hf_exhaust_blackbody_rgb, hf_exhaust_de_laval_fast,
    hf_hair_marschner_lobe, hf_macro_relief_f32, hf_sky_scatter_transmittance,
    hf_terrain_step_f32,
};

#[inline(always)]
pub(crate) fn fast_exp_neg_f32(x: f32) -> f32 {
    let t = x.max(0.0);
    1.0 / (1.0 + t * (1.0 + t * (0.5 + 0.16666667 * t)))
}

#[inline]
pub(crate) fn sample_studio_env_refl(rd: [f32; 3], rp: &RenderParams) -> [f32; 3] {
    let foc = rp.focus.abs().max(0.20);
    let r_warp = (0.5 + 0.5 * hf_asinh_fast_f32(rd[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
    let sky = mix3(rp.sky_horizon, rp.sky_zenith, r_warp);
    let dark_room = mul3(rp.sky_horizon, 0.18);
    let warm_floor = mix3([0.13, 0.095, 0.065], mul3(rp.water_shallow, 0.42), 0.35);
    let mut env = if rd[1] >= 0.0 {
        mix3(dark_room, sky, smoothstep_f32(0.02, 0.45, rd[1]))
    } else {
        mix3(dark_room, warm_floor, smoothstep_f32(-0.02, -0.42, rd[1]))
    };
    let w1 = smoothstep_f32(0.55, 0.92, rd[0] * 0.62 + rd[1] * 0.28 + rd[2] * 0.73);
    let w2 = smoothstep_f32(0.72, 0.97, -rd[0] * 0.48 + rd[1] * 0.72 + rd[2] * 0.50);
    let key_refl = mul3(rp.sun_col, w1 * 0.85 + w2 * 0.32);
    env[0] += key_refl[0];
    env[1] += key_refl[1];
    env[2] += key_refl[2];
    env
}

// ===========================================================================
// 6. Full-View-Distance Sky Clouds, Coastal Mountain Archipelago & Lagoon
// ===========================================================================

#[inline]
pub fn pbr_curvature_roughness_aa(rough: f32, curv: f32, ecc: f32) -> f32 {
    let r = rough.clamp(0.04, 1.0);
    let a2 = r * r;
    let kv = (curv.abs() * (0.14 + 0.04 * ecc.clamp(0.0, 3.0))).clamp(0.0, 0.65);
    (a2 + kv * kv * 0.35).min(1.0).sqrt().clamp(0.04, 1.0)
}

fn asinh_lut() -> &'static [f32] {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..=1024)
            .map(|i| (((i as f32) / 1024.0) * 4.0).asinh())
            .collect()
    })
}

#[inline]
pub fn asinh_fast_lut(x: f32, lut: &[f32]) -> f32 {
    let ax = x.abs();
    if ax >= 4.0 {
        return x.asinh();
    }
    let f = ax * 256.0;
    let idx = (f as usize).min(1023);
    let frac = f - (idx as f32);
    let v = lut[idx] + (lut[idx + 1] - lut[idx]) * frac;
    if x < 0.0 { -v } else { v }
}

/// Branchless bounded LUT `asinh(x)` for `|x| < 4.0` (used in `|n[1]| * focus` IBL).
#[inline]
pub fn asinh_fast_lut_bounded(x: f32, lut: &[f32]) -> f32 {
    let ax = x.abs().min(3.999);
    let f = ax * 256.0;
    let idx = (f as usize).min(1023);
    let frac = f - (idx as f32);
    let v = lut[idx] + (lut[idx + 1] - lut[idx]) * frac;
    if x < 0.0 { -v } else { v }
}

#[inline]
pub fn asinh_fast(x: f32) -> f32 {
    asinh_fast_lut(x, asinh_lut())
}

#[inline]
pub fn ao_hyperfocal_seam_fillet_lut(seam_w: f32, curv: f32, focus: f32, base_ao: f32, asinh_tbl: &[f32]) -> f32 {
    if seam_w <= 0.001 || seam_w >= 0.999 {
        return base_ao;
    }
    let s = seam_w.clamp(0.0, 1.0);
    let bell = 4.0 * s * (1.0 - s);
    let foc = focus.abs().max(0.20);
    let conc = (asinh_fast_lut(curv.abs() / foc, asinh_tbl) * 0.24).clamp(0.0, 0.30);
    (base_ao * (1.0 - bell * conc)).clamp(0.32, 1.0)
}

#[inline]
pub fn ao_hyperfocal_seam_fillet(seam_w: f32, curv: f32, focus: f32, base_ao: f32) -> f32 {
    ao_hyperfocal_seam_fillet_lut(seam_w, curv, focus, base_ao, asinh_lut())
}

#[inline]
pub fn aces_tonemap(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

const CLOUD_LUT_W: usize = 256;
const CLOUD_LUT_H: usize = 48;

pub struct SkyCloudLut {
    pub tex: Vec<[f32; 4]>,
    cached_mood: usize,
    cached_time: f32,
    cached_sun_dir: [f32; 3],
    cached_ecc: f32,
    cached_focus: f32,
}

impl SkyCloudLut {
    pub fn new() -> Self {
        Self {
            tex: vec![[0.0; 4]; CLOUD_LUT_W * CLOUD_LUT_H],
            cached_mood: usize::MAX,
            cached_time: -1e9,
            cached_sun_dir: [0.0; 3],
            cached_ecc: -1.0,
            cached_focus: -1.0,
        }
    }

    pub fn update(&mut self, pool: &ParallelPool, rp: &RenderParams) {
        let sun_same = (self.cached_sun_dir[0] - rp.sun_dir[0]).abs() < 1e-4
            && (self.cached_sun_dir[1] - rp.sun_dir[1]).abs() < 1e-4
            && (self.cached_sun_dir[2] - rp.sun_dir[2]).abs() < 1e-4;
        if self.cached_mood == rp.mood_id
            && (self.cached_time - rp.time).abs() < 0.12
            && sun_same
            && (self.cached_ecc - rp.ecc).abs() < 1e-3
            && (self.cached_focus - rp.focus).abs() < 1e-3
        {
            return;
        }
        self.cached_mood = rp.mood_id;
        self.cached_time = rp.time;
        self.cached_sun_dir = rp.sun_dir;
        self.cached_ecc = rp.ecc;
        self.cached_focus = rp.focus;
        let ptr = SendSlicePtr::new(&mut self.tex);
        pool.par_for(CLOUD_LUT_H, 4, |y0, y1| {
            let night_k = rp.star_intensity.clamp(0.0, 1.0);
            for iy in y0..y1 {
                let fy = (iy as f32) / ((CLOUD_LUT_H - 1) as f32);
                let up_r = (fy / (2.0 - fy)).clamp(0.0, 0.995);
                let r_xz = (1.0 - up_r * up_r).max(0.0).sqrt();
                for ix in 0..CLOUD_LUT_W {
                    let ang = ((ix as f32) / (CLOUD_LUT_W as f32)) * (2.0 * PI) - PI;
                    let (sz, sx) = ang.sin_cos();
                    let rdx = sx * r_xz;
                    let rdz = sz * r_xz;
                    let dot_sun = rdx * rp.sun_dir[0] + up_r * rp.sun_dir[1] + rdz * rp.sun_dir[2];
                    let sd = dot_sun.max(0.0);
                    let sd2 = sd * sd;
                    let sd4 = sd2 * sd2;

                    let (ray_t, mie_ph, ozone_hz) =
                        hf_sky_scatter_transmittance(up_r, dot_sun, rp.ecc, rp.focus);
                    let hz_t = (1.0 - ray_t) * (0.76 + 0.24 * (1.0 - ray_t));
                    let mut sky_rgb = mix3(rp.sky_zenith, rp.sky_horizon, hz_t);
                    sky_rgb = mix3(sky_rgb, rp.fog_col, ozone_hz * 0.42);
                    let anti_sun = (-dot_sun).clamp(0.0, 1.0);
                    let venus = anti_sun * anti_sun * smoothstep_f32(0.24, 0.0, up_r) * ozone_hz * (0.20 * (1.0 - night_k * 0.65));
                    sky_rgb = add3(sky_rgb, [1.0 * venus, 0.62 * venus, 0.56 * venus]);
                    let mie_gain = mie_ph * (0.16 + 0.14 * (1.0 - up_r * 0.65)) * (1.0 - night_k * 0.55);
                    sky_rgb = add3(sky_rgb, mul3(rp.sun_glow_col, mie_gain));

                    if night_k > 0.25 && up_r > 0.10 {
                        let mw_band = (1.0 - ((rdx * 0.65 + rdz * 0.76).abs() * 2.2).clamp(0.0, 1.0)).powi(2);
                        let mw_tex = fbm2(rdx * 3.8 + 4.1, rdz * 3.8 - 2.7);
                        let mw = mw_band * smoothstep_f32(0.38, 0.78, mw_tex) * night_k * 0.16;
                        sky_rgb = add3(sky_rgb, [0.46 * mw, 0.58 * mw, 0.84 * mw]);
                    }

                    let mut cloud_a = 0.0_f32;
                    if up_r > 0.018 {
                        // Domain-warped 3D perspective cumulus deck with self-shadowing along sun vector
                        let proj = 285.0 / (up_r + 0.058);
                        let wx = rdx * proj + rp.time * 1.4;
                        let wz = rdz * proj + rp.time * 0.6;
                        let warp_x = noise2(wx * 0.0022 - 1.4, wz * 0.0022 + 3.7) * 42.0;
                        let warp_z = noise2(wx * 0.0022 + 5.1, wz * 0.0022 - 2.2) * 42.0;
                        let px = (wx + warp_x) * 0.0045 + 2.3;
                        let pz = (wz + warp_z) * 0.0045 - 1.7;
                        let d_base = fbm2(px, pz) * 0.78 + noise2(px * 3.9 - 2.1, pz * 3.9 + 1.5) * 0.22;
                        let cov = ((d_base - 0.49) * 3.8).clamp(0.0, 1.0);
                        if cov > 0.004 {
                            let sx_step = rp.sun_dir[0] * 0.055;
                            let sz_step = rp.sun_dir[2] * 0.055;
                            let s1 = ((fbm2(px + sx_step, pz + sz_step) - 0.49) * 3.4).clamp(0.0, 1.0);
                            let s2 = ((fbm2(px + sx_step * 2.4, pz + sz_step * 2.4) - 0.49) * 3.4).clamp(0.0, 1.0);
                            let s3 = ((noise2(px + sx_step * 4.2, pz + sz_step * 4.2) - 0.49) * 3.2).clamp(0.0, 1.0);
                            let tau_sun = s1 * 0.55 + s2 * 0.85 + s3 * 1.15;
                            let sun_trans = fast_exp_neg_f32(tau_sun * 0.85);
                            let powder = 1.0 - fast_exp_neg_f32(cov * 2.8);
                            let silver = 0.28 + 0.72 * sd4 + 0.42 * (mie_ph * 0.35).min(1.0);
                            let top_lit = mul3(rp.sun_col, 0.36 * (0.28 + 0.72 * sun_trans) * (0.45 + 0.55 * powder) * (0.42 + 0.58 * silver));
                            let amb_top = mul3(rp.sky_zenith, 0.52 + 0.25 * up_r);
                            let bot_bounce = mix3(mul3(rp.fog_col, 0.68), mul3(rp.water_shallow, 0.44), 0.35);
                            let cloud_col = add3(mix3(bot_bounce, amb_top, 0.45 + 0.55 * sun_trans), top_lit);
                            let fade = smoothstep_f32(0.018, 0.22, up_r);
                            let a_c = cov * fade * 0.86;
                            sky_rgb = mix3(sky_rgb, cloud_col, a_c);
                            cloud_a = a_c;
                        }
                        if up_r > 0.07 {
                            let cir_proj = 540.0 / (up_r + 0.13);
                            let cir_x = rdx * cir_proj * 0.34 + rp.time * 0.5;
                            let cir_z = rdz * cir_proj * 1.18 - rp.time * 0.2;
                            let cir_r = noise2(cir_x * 0.0058 + 7.1, cir_z * 0.0058 - 3.4) * 0.65
                                + noise2(cir_x * 0.014 - 1.9, cir_z * 0.014 + 4.8) * 0.35;
                            let cir = ((cir_r - 0.56) * 2.7).clamp(0.0, 1.0);
                            if cir > 0.01 {
                                let c_fade = smoothstep_f32(0.07, 0.34, up_r) * 0.26 * (1.0 - cloud_a * 0.6);
                                let cir_col = mix3(rp.sky_zenith, rp.sun_col, 0.42 + 0.36 * sd2);
                                sky_rgb = mix3(sky_rgb, cir_col, cir * c_fade);
                                cloud_a = (cloud_a + cir * c_fade * (1.0 - cloud_a)).clamp(0.0, 0.94);
                            }
                        }
                    }
                    unsafe {
                        ptr.write(iy * CLOUD_LUT_W + ix, [sky_rgb[0], sky_rgb[1], sky_rgb[2], cloud_a]);
                    }
                }
            }
        });
    }

    #[inline]
    pub fn sample_az(&self, rd_y: f32, az: f32) -> [f32; 4] {
        let mut u = (az + PI) * ((0.5 / PI) * (CLOUD_LUT_W as f32));
        if u < 0.0 {
            u += CLOUD_LUT_W as f32;
        } else if u >= CLOUD_LUT_W as f32 {
            u -= CLOUD_LUT_W as f32;
        }
        let ix0 = (u as usize) % CLOUD_LUT_W;
        let ix1 = if ix0 + 1 == CLOUD_LUT_W { 0 } else { ix0 + 1 };
        let fx = u - (ix0 as f32);

        let rdy = rd_y.clamp(0.0, 0.995);
        let vy = (2.0 * rdy) / (1.0 + rdy);
        let fy = vy * ((CLOUD_LUT_H - 1) as f32);
        let iy0 = (fy as usize).min(CLOUD_LUT_H - 2);
        let ty = fy - (iy0 as f32);

        let r0 = iy0 * CLOUD_LUT_W;
        let r1 = r0 + CLOUD_LUT_W;
        let (c00, c10, c01, c11) = unsafe {
            (
                *self.tex.get_unchecked(r0 + ix0),
                *self.tex.get_unchecked(r0 + ix1),
                *self.tex.get_unchecked(r1 + ix0),
                *self.tex.get_unchecked(r1 + ix1),
            )
        };
        let a0 = [
            c00[0] + (c10[0] - c00[0]) * fx,
            c00[1] + (c10[1] - c00[1]) * fx,
            c00[2] + (c10[2] - c00[2]) * fx,
            c00[3] + (c10[3] - c00[3]) * fx,
        ];
        let a1 = [
            c01[0] + (c11[0] - c01[0]) * fx,
            c01[1] + (c11[1] - c01[1]) * fx,
            c01[2] + (c11[2] - c01[2]) * fx,
            c01[3] + (c11[3] - c01[3]) * fx,
        ];
        [
            a0[0] + (a1[0] - a0[0]) * ty,
            a0[1] + (a1[1] - a0[1]) * ty,
            a0[2] + (a1[2] - a0[2]) * ty,
            a0[3] + (a1[3] - a0[3]) * ty,
        ]
    }

    #[inline]
    pub fn is_populated(&self) -> bool {
        self.cached_mood != usize::MAX
    }

    #[inline]
    pub fn sample(&self, rd: [f32; 3]) -> [f32; 4] {
        self.sample_az(rd[1], fast_atan2(rd[2], rd[0]))
    }
}

#[inline]
pub(crate) fn eval_sky_core(
    rd: [f32; 3],
    az_opt: Option<f32>,
    rp: &RenderParams,
    cloud_lut: Option<&SkyCloudLut>,
    with_stars: bool,
) -> ([f32; 3], bool) {
    let up = rd[1].clamp(0.0, 1.0);
    let sd = dot3(rd, rp.sun_dir).max(0.0);
    let az_cached = if cloud_lut.is_some() || (with_stars && rp.star_intensity > 0.01 && rd[1] > 0.05) {
        Some(az_opt.unwrap_or_else(|| fast_atan2(rd[2], rd[0])))
    } else {
        az_opt
    };
    let mut cloud_occ = 0.0_f32;
    let mut col = if let Some(clut) = cloud_lut {
        let az = az_cached.unwrap_or_else(|| fast_atan2(rd[2], rd[0]));
        let s = clut.sample_az(rd[1], az);
        cloud_occ = s[3];
        if sd > 0.992 {
            let disk = smoothstep_f32(0.9965, 0.9997, sd) * (1.0 - cloud_occ * 0.72);
            let corona = smoothstep_f32(0.992, 0.9992, sd).powi(2) * (1.0 - cloud_occ * 0.45);
            let disk_gain = if rp.star_intensity > 0.4 { 1.4 } else { 2.8 };
            add3(
                [s[0], s[1], s[2]],
                add3(mul3(rp.sun_col, disk * disk_gain), mul3(rp.sun_glow_col, corona * 0.55)),
            )
        } else {
            [s[0], s[1], s[2]]
        }
    } else {
        let (ray_t, mie_ph, ozone_hz) = hf_sky_scatter_transmittance(up, sd, rp.ecc, rp.focus);
        let mut c = mix3(rp.sky_zenith, rp.sky_horizon, (1.0 - ray_t) * 0.85);
        c = mix3(c, rp.fog_col, ozone_hz * 0.42);
        c = add3(c, mul3(rp.sun_glow_col, mie_ph * 0.22 + smoothstep_f32(0.9985, 0.9997, sd) * 2.8));
        c
    };

    let mut has_star = false;
    if with_stars && rp.star_intensity > 0.01 && rd[1] > 0.05 && cloud_occ < 0.78 {
        let az = az_cached.unwrap_or_else(|| fast_atan2(rd[2], rd[0]));
        let su = az * 44.0 + rp.time * 0.01;
        let sv = rd[1] * 86.0;
        let fx = su - su.floor() - 0.5;
        let fy = sv - sv.floor() - 0.5;
        let dist = (fx * fx + fy * fy).sqrt();
        let h = hash21(su.floor(), sv.floor());
        if h > 0.915 {
            let twinkle = 0.72 + 0.28 * fast_sin(rp.time * 2.1 + h * 40.0);
            let vis = (1.0 - cloud_occ * 0.92).max(0.0);
            let s = (1.0 - smoothstep_f32(0.03, 0.16, dist))
                * rp.star_intensity
                * smoothstep_f32(0.05, 0.35, rd[1])
                * twinkle
                * vis;
            if s > 0.02 {
                has_star = true;
            }
            let temp_col = mix3([1.0, 0.88, 0.76], [0.80, 0.92, 1.0], (h - 0.915) * 11.7);
            col = add3(col, mul3(temp_col, s * 1.45));
        }
    }
    (col, has_star)
}

/// Evaluate Rayleigh/Mie sky + backlit cumulus & cirrus decks (via cached `SkyCloudLut`) + twilight stars.
#[inline]
pub fn eval_sky_ex_lut(rd: [f32; 3], rp: &RenderParams, cloud_lut: Option<&SkyCloudLut>) -> ([f32; 3], bool) {
    eval_sky_core(rd, None, rp, cloud_lut, true)
}

#[inline]
pub fn eval_sky_refl_lut(rd: [f32; 3], az: f32, rp: &RenderParams, cloud_lut: Option<&SkyCloudLut>) -> [f32; 3] {
    eval_sky_core(rd, Some(az), rp, cloud_lut, false).0
}

#[inline]
pub fn eval_sky_ex(rd: [f32; 3], rp: &RenderParams, with_clouds: bool) -> ([f32; 3], bool) {
    let _ = with_clouds;
    eval_sky_ex_lut(rd, rp, None)
}

#[inline]
pub fn eval_sky(rd: [f32; 3], rp: &RenderParams, with_clouds: bool) -> [f32; 3] {
    eval_sky_ex(rd, rp, with_clouds).0
}

const INNER_TERRAIN_LUT_N: usize = 320;
const INNER_TERRAIN_LUT_HALF: f32 = 1200.0;
const TERRAIN_LUT_N: usize = 384;
const TERRAIN_LUT_HALF: f32 = 4800.0;
const HORIZON_BINS: usize = 512;
const CAM_HORIZON_BINS: usize = 384;
const POLAR_R_STEPS: usize = 64;

pub(crate) struct TerrainLut {
    inner: Vec<f32>,
    outer: Vec<f32>,
}

pub(crate) struct HorizonProfile {
    max_slope: Vec<f32>,
    pub(crate) refl_slope: Vec<f32>,
    pub(crate) refl_dist: Vec<f32>,
    pub(crate) refl_peak_h: Vec<f32>,
    min_hit_r: Vec<f32>,
    max_global_slope: f32,
}

pub struct CameraHorizonCache {
    r_slices: [f32; POLAR_R_STEPS],
    slope_grid: Vec<f32>,
    max_slope: Vec<f32>,
    min_k: Vec<u8>,
    pub(crate) refl_slope: Vec<f32>,
    pub(crate) refl_dist: Vec<f32>,
    pub(crate) refl_peak_h: Vec<f32>,
    global_max_slope: f32,
    pub(crate) global_max_rd_y: f32,
    cached_eye: [f32; 3],
    valid: bool,
}

impl CameraHorizonCache {
    pub(crate) fn new() -> Self {
        Self {
            r_slices: [32.0; POLAR_R_STEPS],
            slope_grid: vec![-1.0; CAM_HORIZON_BINS * POLAR_R_STEPS],
            max_slope: vec![0.0; CAM_HORIZON_BINS],
            min_k: vec![0; CAM_HORIZON_BINS],
            refl_slope: vec![0.0; CAM_HORIZON_BINS],
            refl_dist: vec![900.0; CAM_HORIZON_BINS],
            refl_peak_h: vec![0.0; CAM_HORIZON_BINS],
            global_max_slope: 0.48,
            global_max_rd_y: 0.44,
            cached_eye: [f32::NAN; 3],
            valid: false,
        }
    }

    pub(crate) fn update(&mut self, pool: &ParallelPool, eye: [f32; 3], lut: &TerrainLut) {
        if self.valid {
            let dx = eye[0] - self.cached_eye[0];
            let dy = eye[1] - self.cached_eye[1];
            let dz = eye[2] - self.cached_eye[2];
            if dx * dx + dy * dy + dz * dz < 0.0025 {
                return;
            }
        }
        let eye_r_xz = (eye[0] * eye[0] + eye[2] * eye[2]).sqrt();
        let r_start = (244.0 - eye_r_xz).max(32.0);
        let span = (4780.0 - r_start).max(100.0);
        let inv_sinh = 1.0 / 1.85_f32.sinh();
        let mut r_slices = [32.0_f32; POLAR_R_STEPS];
        for (k, slot) in r_slices.iter_mut().enumerate() {
            let u = (k as f32) / ((POLAR_R_STEPS - 1) as f32);
            let w = (u * 1.85).sinh() * inv_sinh;
            *slot = r_start + w * span;
        }
        self.r_slices = r_slices;

        let mut raw_max_s = [-0.02_f32; CAM_HORIZON_BINS];
        let mut raw_min_k = [POLAR_R_STEPS as u8; CAM_HORIZON_BINS];
        let mut raw_refl_s = [0.0_f32; CAM_HORIZON_BINS];
        let mut raw_refl_d = [900.0_f32; CAM_HORIZON_BINS];
        let mut raw_refl_h = [0.0_f32; CAM_HORIZON_BINS];
        let p_grid = SendSlicePtr::new(&mut self.slope_grid);
        let p_max = SendSlicePtr::new(&mut raw_max_s);
        let p_min = SendSlicePtr::new(&mut raw_min_k);
        let p_rs = SendSlicePtr::new(&mut raw_refl_s);
        let p_rd = SendSlicePtr::new(&mut raw_refl_d);
        let p_rh = SendSlicePtr::new(&mut raw_refl_h);
        let d_ang = (2.0 * PI) / (CAM_HORIZON_BINS as f32);

        pool.par_for(CAM_HORIZON_BINS, 16, |bs, be| {
            for bi in bs..be {
                let ang = ((bi as f32) + 0.5) * d_ang - PI;
                let (dz, dx) = ang.sin_cos();
                let mut m_s = -0.15_f32;
                let mut m_k = POLAR_R_STEPS as u8;
                let mut r_s = 0.0_f32;
                let mut r_d = 900.0_f32;
                let mut r_h = 0.0_f32;
                let base = bi * POLAR_R_STEPS;
                for (k, &r_k) in r_slices.iter().enumerate() {
                    let px = eye[0] + dx * r_k;
                    let pz = eye[2] + dz * r_k;
                    let h = distant_terrain_height_lut(px, pz, lut);
                    if h > -2.5 && m_k == POLAR_R_STEPS as u8 {
                        m_k = k as u8;
                    }
                    let inv_r = 1.0 / r_k.max(1.0);
                    let sl = (h - eye[1]) * inv_r;
                    unsafe {
                        p_grid.write(base + k, sl);
                    }
                    if sl > m_s {
                        m_s = sl;
                    }
                    let rs = h.max(0.0) * inv_r;
                    if rs > r_s {
                        r_s = rs;
                        r_d = r_k;
                        r_h = h.max(0.0);
                    }
                }
                unsafe {
                    p_max.write(bi, m_s);
                    p_min.write(bi, m_k);
                    p_rs.write(bi, r_s);
                    p_rd.write(bi, r_d);
                    p_rh.write(bi, r_h);
                }
            }
        });

        let mut g_max = -0.02_f32;
        for bi in 0..CAM_HORIZON_BINS {
            let mut mx = -0.15_f32;
            let mut mn = POLAR_R_STEPS as u8;
            let mut s_rs = 0.0_f32;
            let mut s_rd = 0.0_f32;
            let mut s_rh = 0.0_f32;
            for k in -1_isize..=1 {
                let nb = ((bi as isize + k).rem_euclid(CAM_HORIZON_BINS as isize)) as usize;
                if raw_max_s[nb] > mx {
                    mx = raw_max_s[nb];
                }
                if raw_min_k[nb] < mn {
                    mn = raw_min_k[nb];
                }
                s_rs += raw_refl_s[nb];
                s_rd += raw_refl_d[nb];
                s_rh += raw_refl_h[nb];
            }
            self.max_slope[bi] = mx + 0.014;
            self.min_k[bi] = mn.saturating_sub(1);
            self.refl_slope[bi] = s_rs * (1.0 / 3.0);
            self.refl_dist[bi] = s_rd * (1.0 / 3.0);
            self.refl_peak_h[bi] = s_rh * (1.0 / 3.0);
            if self.max_slope[bi] > g_max {
                g_max = self.max_slope[bi];
            }
        }
        self.global_max_slope = g_max;
        self.global_max_rd_y = g_max / (1.0 + g_max * g_max).sqrt();
        self.cached_eye = eye;
        self.valid = true;
    }

    #[inline]
    pub(crate) fn bin_idx_az(az: f32) -> (usize, usize, f32) {
        let f = (az + PI) * ((CAM_HORIZON_BINS as f32) / (2.0 * PI)) - 0.5;
        let b0 = (f.floor() as isize).rem_euclid(CAM_HORIZON_BINS as isize) as usize;
        let b1 = (b0 + 1) % CAM_HORIZON_BINS;
        (b0, b1, f - f.floor())
    }
}

pub(crate) struct RenderCaches<'a> {
    pub(crate) terr_lut: &'a TerrainLut,
    pub(crate) h_prof: &'a HorizonProfile,
    pub(crate) cam_horizon: Option<&'a CameraHorizonCache>,
    pub(crate) inv_asinh_far: f32,
    pub(crate) asinh_tbl: &'a [f32],
    pub(crate) cloud_lut: Option<&'a SkyCloudLut>,
}

impl<'a> RenderCaches<'a> {
    #[inline]
    pub(crate) fn acquire(
        cloud_lut: Option<&'a SkyCloudLut>,
        cam_horizon: Option<&'a CameraHorizonCache>,
        focus: f32,
    ) -> Self {
        let foc = focus.abs().max(0.25);
        Self {
            terr_lut: terrain_lut(),
            h_prof: horizon_profile(),
            cam_horizon,
            inv_asinh_far: 1.0 / hf_asinh_fast_f32(4800.0 * 0.0014 * foc).max(1e-4),
            asinh_tbl: asinh_lut(),
            cloud_lut,
        }
    }
}

#[inline]
pub fn distant_terrain_height_exact(x: f32, z: f32) -> f32 {
    let r = (x * x + z * z).sqrt();
    if r < 250.0 {
        return -6.0;
    }
    let ang = z.atan2(x);
    let inner_env = smoothstep_f32(255.0, 420.0, r) * (1.0 - smoothstep_f32(760.0, 1080.0, r) * 0.72);
    let bay = (0.48 + 0.52 * (ang * 2.0 - 0.4).sin()).clamp(0.16, 1.0);
    let n_broad = fbm2(x * 0.0042 + 4.1, z * 0.0042 - 2.9);
    // C1 soft-abs primary and secondary granite ridges eliminate facet & crease seams
    let rv = 2.0 * noise2(x * 0.0095 - 1.7, z * 0.0095 + 6.3) - 1.0;
    let n_ridge = (1.0 - (rv * rv + 0.035).sqrt()).max(0.0);
    let dv = 2.0 * noise2(x * 0.021 + 3.3, z * 0.021 - 5.1) - 1.0;
    let n_det = (1.0 - (dv * dv + 0.04).sqrt()).max(0.0);
    let h_inner = (n_broad * 64.0 + n_ridge * n_ridge * 58.0 + n_det * n_det * 18.0 - 14.0) * inner_env * bay;

    // 2nd coastal ridge ring (r = 840..2380u)
    let outer_env = smoothstep_f32(840.0, 1320.0, r) * (1.0 - smoothstep_f32(2020.0, 2380.0, r));
    let h_outer = if outer_env > 0.001 {
        let o_broad = fbm2(x * 0.0021 - 6.7, z * 0.0021 + 3.1);
        let orv = 2.0 * noise2(x * 0.0048 + 2.5, z * 0.0048 - 4.9) - 1.0;
        let o_ridge = (1.0 - (orv * orv + 0.04).sqrt()).max(0.0);
        let odv = 2.0 * noise2(x * 0.011 - 4.2, z * 0.011 + 1.8) - 1.0;
        let o_det = (1.0 - (odv * odv + 0.04).sqrt()).max(0.0);
        let o_bay = (0.48 + 0.52 * (ang * 3.0 + 0.9).sin().abs()).clamp(0.34, 1.0);
        (o_broad * 182.0 + o_ridge * o_ridge * 142.0 + o_det * o_det * 34.0 - 15.0) * outer_env * o_bay
    } else {
        0.0
    };

    // 3rd distant 4,800u alpine snow-capped horizon ring (r = 2150..4720u, peaks up to ~590u)
    let far_env = smoothstep_f32(2150.0, 2980.0, r) * (1.0 - smoothstep_f32(4180.0, 4720.0, r));
    let h_far = if far_env > 0.001 {
        let f_broad = fbm2(x * 0.00105 + 11.3, z * 0.00105 - 7.8);
        let frv = 2.0 * noise2(x * 0.0024 - 4.1, z * 0.0024 + 8.7) - 1.0;
        let f_ridge = (1.0 - (frv * frv + 0.045).sqrt()).max(0.0);
        let fdv = 2.0 * noise2(x * 0.0052 + 7.4, z * 0.0052 - 3.6) - 1.0;
        let f_det = (1.0 - (fdv * fdv + 0.045).sqrt()).max(0.0);
        let f_bay = (0.50 + 0.50 * (ang * 2.0 + 1.35).cos()).clamp(0.44, 1.0);
        (f_broad * 470.0 + f_ridge * f_ridge * 340.0 + f_det * f_det * 85.0 - 16.0) * far_env * f_bay
    } else {
        0.0
    };

    h_inner.max(h_outer).max(h_far) - (1.0 - inner_env.max(outer_env).max(far_env)) * 4.0
}

pub(crate) fn terrain_lut() -> &'static TerrainLut {
    static LUT: OnceLock<TerrainLut> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut inner = vec![0.0_f32; INNER_TERRAIN_LUT_N * INNER_TERRAIN_LUT_N];
        let step_in = (2.0 * INNER_TERRAIN_LUT_HALF) / ((INNER_TERRAIN_LUT_N - 1) as f32);
        for iz in 0..INNER_TERRAIN_LUT_N {
            let z = -INNER_TERRAIN_LUT_HALF + (iz as f32) * step_in;
            for ix in 0..INNER_TERRAIN_LUT_N {
                let x = -INNER_TERRAIN_LUT_HALF + (ix as f32) * step_in;
                inner[iz * INNER_TERRAIN_LUT_N + ix] = distant_terrain_height_exact(x, z);
            }
        }
        let mut outer = vec![0.0_f32; TERRAIN_LUT_N * TERRAIN_LUT_N];
        let step_out = (2.0 * TERRAIN_LUT_HALF) / ((TERRAIN_LUT_N - 1) as f32);
        for iz in 0..TERRAIN_LUT_N {
            let z = -TERRAIN_LUT_HALF + (iz as f32) * step_out;
            for ix in 0..TERRAIN_LUT_N {
                let x = -TERRAIN_LUT_HALF + (ix as f32) * step_out;
                outer[iz * TERRAIN_LUT_N + ix] = distant_terrain_height_exact(x, z);
            }
        }
        TerrainLut { inner, outer }
    })
}

fn horizon_profile() -> &'static HorizonProfile {
    static PROF: OnceLock<HorizonProfile> = OnceLock::new();
    PROF.get_or_init(|| {
        let lut = terrain_lut();
        let mut raw_max = vec![0.0_f32; HORIZON_BINS];
        let mut raw_refl = vec![0.0_f32; HORIZON_BINS];
        let mut raw_rdist = vec![900.0_f32; HORIZON_BINS];
        let mut raw_rpeak = vec![0.0_f32; HORIZON_BINS];
        let mut raw_min_r = vec![4700.0_f32; HORIZON_BINS];
        for bi in 0..HORIZON_BINS {
            let ang = ((bi as f32) + 0.5) * (2.0 * PI / (HORIZON_BINS as f32)) - PI;
            let (dz, dx) = ang.sin_cos();
            let mut m_s = 0.0_f32;
            let mut r_s = 0.0_f32;
            let mut r_d = 900.0_f32;
            let mut r_p = 0.0_f32;
            let mut min_r = 4700.0_f32;
            let mut r = 252.0_f32;
            while r < 4720.0 {
                let h = distant_terrain_height_lut(dx * r, dz * r, lut);
                if h > -1.0 && r < min_r {
                    min_r = r;
                }
                // Account for camera orbit radius (up to ~170u) so standalone calls never notch off-origin ridges
                let s_bound = (h + 20.0) / (r - 170.0).max(95.0);
                if s_bound > m_s {
                    m_s = s_bound;
                }
                let rs = h.max(0.0) / r;
                if rs > r_s {
                    r_s = rs;
                    r_d = r;
                    r_p = h.max(0.0);
                }
                r += 20.0;
            }
            raw_max[bi] = m_s;
            raw_refl[bi] = r_s;
            raw_rdist[bi] = r_d;
            raw_rpeak[bi] = r_p;
            raw_min_r[bi] = min_r;
        }
        let mut max_slope = vec![0.0_f32; HORIZON_BINS];
        let mut refl_slope = vec![0.0_f32; HORIZON_BINS];
        let mut refl_dist = vec![900.0_f32; HORIZON_BINS];
        let mut refl_peak_h = vec![0.0_f32; HORIZON_BINS];
        let mut min_hit_r = vec![250.0_f32; HORIZON_BINS];
        let mut max_global_slope = 0.0_f32;
        for bi in 0..HORIZON_BINS {
            let mut mx = 0.0_f32;
            let mut mn_r = 4700.0_f32;
            let mut sum_rs = 0.0_f32;
            let mut sum_rd = 0.0_f32;
            let mut sum_rp = 0.0_f32;
            for k in -2_isize..=2 {
                let nb = ((bi as isize + k).rem_euclid(HORIZON_BINS as isize)) as usize;
                if raw_max[nb] > mx {
                    mx = raw_max[nb];
                }
                if raw_min_r[nb] < mn_r {
                    mn_r = raw_min_r[nb];
                }
                sum_rs += raw_refl[nb];
                sum_rd += raw_rdist[nb];
                sum_rp += raw_rpeak[nb];
            }
            max_slope[bi] = mx;
            if mx > max_global_slope {
                max_global_slope = mx;
            }
            refl_slope[bi] = sum_rs * 0.2;
            refl_dist[bi] = sum_rd * 0.2;
            refl_peak_h[bi] = sum_rp * 0.2;
            min_hit_r[bi] = (mn_r - 36.0).max(250.0);
        }
        HorizonProfile { max_slope, refl_slope, refl_dist, refl_peak_h, min_hit_r, max_global_slope }
    })
}

#[inline]
pub(crate) fn horizon_bin_idx_az(az: f32) -> (usize, usize, f32) {
    let ang = az + PI;
    let f = (ang / (2.0 * PI)) * (HORIZON_BINS as f32) - 0.5;
    let b0 = (f.floor() as isize).rem_euclid(HORIZON_BINS as isize) as usize;
    let b1 = (b0 + 1) % HORIZON_BINS;
    (b0, b1, f - f.floor())
}

#[inline]
fn horizon_bin_idx(dx: f32, dz: f32) -> (usize, usize, f32) {
    horizon_bin_idx_az(fast_atan2(dz, dx))
}

#[inline]
pub fn horizon_max_slope(dx: f32, dz: f32) -> f32 {
    let prof = horizon_profile();
    let (b0, b1, _) = horizon_bin_idx(dx, dz);
    prof.max_slope[b0].max(prof.max_slope[b1])
}

#[inline]
fn sample_lut_grid(x: f32, z: f32, lut: &[f32], n: usize, half: f32) -> f32 {
    let scale = ((n - 1) as f32) / (2.0 * half);
    let gx = ((x + half) * scale).clamp(0.0, (n - 2) as f32);
    let gz = ((z + half) * scale).clamp(0.0, (n - 2) as f32);
    let ix = gx as usize;
    let iz = gz as usize;
    let fx = gx - (ix as f32);
    let fz = gz - (iz as f32);
    let row0 = iz * n + ix;
    let row1 = row0 + n;
    let (h00, h10, h01, h11) = unsafe {
        (
            *lut.get_unchecked(row0),
            *lut.get_unchecked(row0 + 1),
            *lut.get_unchecked(row1),
            *lut.get_unchecked(row1 + 1),
        )
    };
    let a = h00 + (h10 - h00) * fx;
    let b = h01 + (h11 - h01) * fx;
    a + (b - a) * fz
}

/// Coastal & alpine horizon heightfield (`r = 250..4720u`), dual-resolution bilinear LUT (`4.7u` inner / `18.8u` outer).
#[inline]
fn distant_terrain_height_lut(x: f32, z: f32, lut: &TerrainLut) -> f32 {
    if x * x + z * z < 250.0 * 250.0 {
        return -6.0;
    }
    if x.abs() < 1180.0 && z.abs() < 1180.0 {
        sample_lut_grid(x, z, &lut.inner, INNER_TERRAIN_LUT_N, INNER_TERRAIN_LUT_HALF)
    } else {
        sample_lut_grid(x, z, &lut.outer, TERRAIN_LUT_N, TERRAIN_LUT_HALF)
    }
}

#[inline]
pub fn distant_terrain_height(x: f32, z: f32) -> f32 {
    distant_terrain_height_lut(x, z, terrain_lut())
}

#[inline]
fn distant_terrain_normal_3tap(x: f32, z: f32, lut: &TerrainLut) -> [f32; 3] {
    let e = if x.abs() < 1160.0 && z.abs() < 1160.0 { 6.0_f32 } else { 18.0_f32 };
    let h_c = distant_terrain_height_lut(x, z, lut);
    let hx = distant_terrain_height_lut(x + e, z, lut) - h_c;
    let hz = distant_terrain_height_lut(x, z + e, lut) - h_c;
    norm3([-hx, e, -hz])
}

#[inline]
pub fn distant_terrain_normal(x: f32, z: f32) -> [f32; 3] {
    let lut = terrain_lut();
    let e = if x.abs() < 1160.0 && z.abs() < 1160.0 { 6.0_f32 } else { 18.0_f32 };
    let hx = distant_terrain_height_lut(x + e, z, lut) - distant_terrain_height_lut(x - e, z, lut);
    let hz = distant_terrain_height_lut(x, z + e, lut) - distant_terrain_height_lut(x, z - e, lut);
    norm3([-hx, 2.0 * e, -hz])
}

#[inline]
fn shade_distant_terrain_hit(
    ro: [f32; 3],
    rd: [f32; 3],
    mut ta: f32,
    mut tb: f32,
    rp: &RenderParams,
    lut: &TerrainLut,
) -> (f32, [f32; 3]) {
    let n_bs = if tb <= 1400.0 { 3 } else { 2 };
    for _ in 0..n_bs {
        let tm = 0.5 * (ta + tb);
        let mx = ro[0] + rd[0] * tm;
        let my = ro[1] + rd[1] * tm;
        let mz = ro[2] + rd[2] * tm;
        if my - distant_terrain_height_lut(mx, mz, lut) > 0.0 {
            ta = tm;
        } else {
            tb = tm;
        }
    }
    let th = 0.5 * (ta + tb);
    let hx = ro[0] + rd[0] * th;
    let hy = ro[1] + rd[1] * th;
    let hz = ro[2] + rd[2] * th;
    let n = distant_terrain_normal_3tap(hx, hz, lut);
    let slope = n[1];
    let strata = 0.5 + 0.5 * fast_sin(hy * 0.22 + hx * 0.018 + hz * 0.014);
    let rock_col = mix3([0.36, 0.37, 0.39], [0.57, 0.53, 0.46], strata * (1.0 - smoothstep_f32(0.62, 0.90, slope)));
    let tree_var = 0.5 + 0.5 * fast_sin(hx * 0.032 - hz * 0.028);
    let forest_col = mix3([0.14, 0.31, 0.19], [0.22, 0.39, 0.23], tree_var);
    let snow_col = [0.90, 0.93, 0.98];
    let mut alb = mix3(
        rock_col,
        forest_col,
        smoothstep_f32(0.50, 0.80, slope) * (1.0 - smoothstep_f32(48.0, 92.0, hy)),
    );
    let snow_cov = (smoothstep_f32(108.0, 175.0, hy) * smoothstep_f32(0.36, 0.78, slope)
        + smoothstep_f32(220.0, 340.0, hy) * 0.78)
        .clamp(0.0, 0.96);
    alb = mix3(alb, snow_col, snow_cov);

    let ndl = dot3(n, rp.sun_dir).max(0.0);
    let hemi = 0.5 + 0.5 * n[1];
    let amb = mix3(mul3(rp.water_deep, 0.56), rp.sky_zenith, hemi * 0.82);
    let val_ao = 0.64 + 0.36 * smoothstep_f32(0.0, 140.0, hy);
    let crest = ndl * smoothstep_f32(95.0, 260.0, hy) * 0.24;
    let raw_col = [
        alb[0] * (rp.sun_col[0] * (ndl * 0.86 + crest) + amb[0] * (0.48 * val_ao)),
        alb[1] * (rp.sun_col[1] * (ndl * 0.86 + crest) + amb[1] * (0.48 * val_ao)),
        alb[2] * (rp.sun_col[2] * (ndl * 0.86 + crest) + amb[2] * (0.48 * val_ao)),
    ];
    let shore_mist = smoothstep_f32(14.0, 0.0, hy) * 0.42;
    (th, mix3(raw_col, rp.fog_col, shore_mist))
}

#[inline]
pub(crate) fn eval_distant_terrain_cached(
    ro: [f32; 3],
    rd: [f32; 3],
    max_t: f32,
    rp: &RenderParams,
    lut: &TerrainLut,
    prof: &HorizonProfile,
    cam_hor: Option<&CameraHorizonCache>,
    az_cache: &mut Option<f32>,
    steps: usize,
    origin_pad: f32,
) -> Option<(f32, [f32; 3])> {
    if rd[1] > 0.44 || rd[1] < -0.12 || ro[1] < 0.0 {
        return None;
    }
    let end_t = max_t.min(FAR_VIEW_DIST);
    if let Some(ch) = cam_hor {
        if rd[1] > ch.global_max_rd_y + 0.010 {
            return None;
        }
        let horiz = (rd[0] * rd[0] + rd[2] * rd[2]).sqrt().max(1e-5);
        let ray_s = rd[1] / horiz;
        if ray_s > ch.global_max_slope + 0.012 {
            return None;
        }
        let az = *az_cache.get_or_insert_with(|| fast_atan2(rd[2], rd[0]));
        let (b0, b1, bf) = CameraHorizonCache::bin_idx_az(az);
        if ray_s > ch.max_slope[b0].max(ch.max_slope[b1]) + 0.012 {
            return None;
        }
        let k_start = ch.min_k[b0].min(ch.min_k[b1]) as usize;
        let max_r = (end_t * horiz).min(FAR_VIEW_DIST);
        if k_start >= POLAR_R_STEPS || ch.r_slices[k_start] >= max_r {
            return None;
        }
        let inv_h = 1.0 / horiz;
        let row0 = b0 * POLAR_R_STEPS;
        let row1 = b1 * POLAR_R_STEPS;
        let mut prev_r = if k_start > 0 { ch.r_slices[k_start - 1] } else { ch.r_slices[0] * 0.5 };
        for k in k_start..POLAR_R_STEPS {
            let r_k = ch.r_slices[k];
            if r_k > max_r {
                break;
            }
            let (s0, s1) = unsafe {
                (
                    *ch.slope_grid.get_unchecked(row0 + k),
                    *ch.slope_grid.get_unchecked(row1 + k),
                )
            };
            let sl = s0 + (s1 - s0) * bf;
            if sl >= ray_s - 0.002 {
                let ta = (prev_r * inv_h).max(32.0);
                let tb = (r_k * inv_h).min(end_t);
                let px_b = ro[0] + rd[0] * tb;
                let py_b = ro[1] + rd[1] * tb;
                let pz_b = ro[2] + rd[2] * tb;
                let d_b = py_b - distant_terrain_height_lut(px_b, pz_b, lut);
                if d_b <= 0.0 {
                    return Some(shade_distant_terrain_hit(ro, rd, ta, tb, rp, lut));
                }
                let tm = 0.5 * (ta + tb);
                let px_m = ro[0] + rd[0] * tm;
                let py_m = ro[1] + rd[1] * tm;
                let pz_m = ro[2] + rd[2] * tm;
                if py_m - distant_terrain_height_lut(px_m, pz_m, lut) <= 0.0 {
                    return Some(shade_distant_terrain_hit(ro, rd, ta, tm, rp, lut));
                }
            }
            prev_r = r_k;
        }
        return None;
    }

    if rd[1] > prof.max_global_slope + 0.055 {
        return None;
    }
    let (b0, b1, _) = horizon_bin_idx(rd[0], rd[2]);
    let max_sl = prof.max_slope[b0].max(prof.max_slope[b1]);
    if rd[1] > max_sl + 0.055 {
        return None;
    }
    let mut t = (prof.min_hit_r[b0].min(prof.min_hit_r[b1]) - origin_pad).max(32.0);
    if t >= end_t {
        return None;
    }
    let mut prev_t = t;

    for _ in 0..steps {
        let px = ro[0] + rd[0] * t;
        let py = ro[1] + rd[1] * t;
        let pz = ro[2] + rd[2] * t;
        if py < -4.0 || (rd[1] > 0.0 && py > 660.0) {
            return None;
        }
        let h = distant_terrain_height_lut(px, pz, lut);
        let d = py - h;
        if d <= 0.0 {
            return Some(shade_distant_terrain_hit(ro, rd, prev_t, t, rp, lut));
        }
        prev_t = t;
        t += hf_terrain_step_f32(t, d, rp.focus);
        if t >= end_t {
            break;
        }
    }
    None
}

/// Raymarch distant coastal & alpine mountain archipelago (`r = 250..4720u`, max `t = 4,800u`).
#[inline]
pub fn eval_distant_terrain_steps(
    ro: [f32; 3],
    rd: [f32; 3],
    max_t: f32,
    rp: &RenderParams,
    steps: usize,
) -> Option<(f32, [f32; 3])> {
    let origin_pad = (ro[0] * ro[0] + ro[2] * ro[2]).sqrt();
    let mut az_tmp = None;
    eval_distant_terrain_cached(ro, rd, max_t, rp, terrain_lut(), horizon_profile(), None, &mut az_tmp, steps, origin_pad)
}

#[inline]
pub fn eval_distant_terrain(ro: [f32; 3], rd: [f32; 3], max_t: f32, rp: &RenderParams) -> Option<(f32, [f32; 3])> {
    eval_distant_terrain_steps(ro, rd, max_t, rp, 30)
}

pub fn eval_analytic_shadow_and_ao(
    p: [f32; 3],
    n: [f32; 3],
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    sun_dir: [f32; 3],
    skip_group: u16,
) -> (f32, f32) {
    eval_analytic_shadow_and_ao_capped(p, n, soa, grid, sun_dir, skip_group, usize::MAX)
}

#[inline]
pub fn eval_analytic_shadow_and_ao_capped(
    p: [f32; 3],
    n: [f32; 3],
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    sun_dir: [f32; 3],
    skip_group: u16,
    max_casters: usize,
) -> (f32, f32) {
    if p[0].abs() > SHADOW_WORLD_HALF || p[2].abs() > SHADOW_WORLD_HALF {
        return (1.0, 1.0);
    }
    let cell_sz = (2.0 * SHADOW_WORLD_HALF) / (SHADOW_GRID_N as f32);
    let inv_cell = 1.0 / cell_sz;
    let gx = (((p[0] + SHADOW_WORLD_HALF) * inv_cell).floor() as isize)
        .clamp(0, (SHADOW_GRID_N - 1) as isize) as usize;
    let gz = (((p[2] + SHADOW_WORLD_HALF) * inv_cell).floor() as isize)
        .clamp(0, (SHADOW_GRID_N - 1) as isize) as usize;
    let cid = gz * SHADOW_GRID_N + gx;
    let sc = (grid.shadow_counts[cid] as usize).min(max_casters);
    if sc == 0 {
        return (1.0, 1.0);
    }
    let base = cid * SHADOW_CELL_MAX;

    let mut sh = 1.0_f32;
    let mut ao = 1.0_f32;
    let ro = add3(p, mul3(n, 0.075));

    for k in 0..sc {
        let ei = unsafe { *grid.shadow_ids.get_unchecked(base + k) as usize };
        if skip_group != 0 && unsafe { *soa.blend_group.get_unchecked(ei) } == skip_group {
            continue;
        }
        let (cx, cy, cz, br) = unsafe {
            (
                *soa.cx.get_unchecked(ei),
                *soa.cy.get_unchecked(ei),
                *soa.cz.get_unchecked(ei),
                *soa.bound_r.get_unchecked(ei),
            )
        };
        if n[1] > 0.5 && cy + br < ro[1] - 0.12 {
            continue;
        }
        let rel = [cx - ro[0], cy - ro[1], cz - ro[2]];
        let d2 = dot3(rel, rel);
        let ndr = dot3(n, rel);
        if ndr > 0.0 {
            let ao_lim = br * 3.8 + 2.0;
            if d2 < ao_lim * ao_lim {
                let d = d2.sqrt().max(1e-4);
                let ndl = ndr / d;
                let br2 = br * br;
                let occ = (br2 / (d2 + br2 * 0.35)).clamp(0.0, 1.0) * ndl;
                ao *= (1.0 - occ * 0.42).clamp(0.35, 1.0);
            }
        }
        if sh >= 0.20 {
            let t_proj = dot3(rel, sun_dir);
            if t_proj > 0.02 && t_proj < 85.0 {
                let closest = [
                    rel[0] - sun_dir[0] * t_proj,
                    rel[1] - sun_dir[1] * t_proj,
                    rel[2] - sun_dir[2] * t_proj,
                ];
                let perp2 = dot3(closest, closest);
                let cone_pad = br + 0.12 * t_proj + 0.25;
                if perp2 < cone_pad * cone_pad {
                    let o = soa.transform_dir(ei, [-rel[0], -rel[1], -rel[2]]);
                    // Prevent self-shadowing artifacts inside the surface's own ellipsoid
                    if dot3(o, o) < 1.02 {
                        continue;
                    }
                    let (d, inv_a) = if ei < grid.ellip_sun_d.len() {
                        unsafe { (*grid.ellip_sun_d.get_unchecked(ei), *grid.ellip_sun_inv_a.get_unchecked(ei)) }
                    } else {
                        let sd_v = soa.transform_dir(ei, sun_dir);
                        (sd_v, 1.0 / dot3(sd_v, sd_v).max(1e-8))
                    };
                    let b = dot3(o, d);
                    let t_u = (-b * inv_a).max(0.0);
                    let q_min = [o[0] + d[0] * t_u, o[1] + d[1] * t_u, o[2] + d[2] * t_u];
                    let r_u2 = dot3(q_min, q_min);
                    let width = 0.18 + 0.022 * t_proj;
                    let pen_max = 0.88 + width;
                    if r_u2 < pen_max * pen_max {
                        let pen = ((r_u2.sqrt() - 0.88) / width).clamp(0.0, 1.0);
                        let s_val = pen * pen * (3.0 - 2.0 * pen);
                        sh = sh.min(0.18 + 0.82 * s_val);
                    }
                }
            }
        }
        if sh < 0.20 && ao <= 0.35 {
            break;
        }
    }
    (sh, ao.clamp(0.32, 1.0))
}

/// Apply photorealistic micro-surface detail (strata, moss, leaves, bark, clearcoat, fabric).
#[inline]
pub fn apply_photoreal_material(
    mat_id: u8,
    p: [f32; 3],
    n: [f32; 3],
    alb: [f32; 3],
    rough: f32,
    metal: f32,
    hit_t: f32,
) -> ([f32; 3], [f32; 3], f32, f32, f32) {
    let fade = 1.0 / (1.0 + hit_t * 0.024);
    let mut out_n = n;
    let mut out_alb = alb;
    let mut out_r = rough;
    let out_m = metal;
    let mut clearcoat = 0.0_f32;

    if fade < 0.06 {
        if mat_id == 0 {
            clearcoat = 0.55;
        }
        return (out_n, out_alb, out_r, out_m, clearcoat);
    }

    if mat_id == MaterialKind::CeramicHull as u8 {
        clearcoat = 0.85;
        if hit_t < 24.0 {
            let fl = (noise3(mul3(p, 18.0)) - 0.5) * 0.04 * fade;
            out_alb = [
                (alb[0] + fl).clamp(0.02, 1.0),
                (alb[1] + fl).clamp(0.02, 1.0),
                (alb[2] + fl).clamp(0.02, 1.0),
            ];
        }
    } else if mat_id == MaterialKind::TerraceStone as u8 {
        if n[1] > 0.94 && hit_t < 60.0 {
            let g2 = noise2(p[0] * 1.4, p[2] * 1.4);
            let bump = (g2 - 0.5) * 0.14 * fade;
            out_n = norm3([n[0] + bump, n[1], n[2] - bump * 0.7]);
            let stone_var = 0.90 + 0.20 * g2;
            out_alb = [
                (alb[0] * stone_var).clamp(0.03, 0.98),
                (alb[1] * stone_var).clamp(0.03, 0.98),
                (alb[2] * stone_var).clamp(0.03, 0.98),
            ];
        } else {
            let g_fast = noise3([p[0] * 0.85, p[1] * 2.1, p[2] * 0.85]);
            let (strata, grain) = if hit_t < 26.0 {
                (
                    g_fast * 0.65 + noise3([p[0] * 1.9, p[1] * 4.2, p[2] * 1.9]) * 0.35,
                    noise3([p[0] * 4.5, p[1] * 4.5, p[2] * 4.5]),
                )
            } else {
                (g_fast, g_fast)
            };
            let bump = ((strata - 0.5) * 0.28 + (grain - 0.5) * 0.14) * fade;
            out_n = norm3([n[0] + bump, n[1], n[2] - bump * 0.7]);
            let wet = 1.0 - smoothstep_f32(0.15, 0.85, p[1]);
            let stone_var = 0.86 + 0.28 * strata;
            out_alb = [
                (alb[0] * stone_var).clamp(0.03, 0.98),
                (alb[1] * stone_var).clamp(0.03, 0.98),
                (alb[2] * stone_var).clamp(0.03, 0.98),
            ];
            if p[1] > 0.75 && p[1] < 4.5 && n[1] > 0.72 && alb[1] > alb[0] * 0.92 {
                let grass = mix3([0.24, 0.44, 0.24], [0.36, 0.55, 0.30], grain);
                out_alb = mix3(out_alb, grass, smoothstep_f32(0.72, 0.88, n[1]) * 0.55);
            }
            if p[1] < 0.78 && rough > 0.45 {
                out_alb = mul3(out_alb, 1.0 - 0.32 * wet);
                out_r = rough * (1.0 - 0.62 * wet) + 0.12 * wet;
                clearcoat = wet * 0.55;
            }
        }
    } else if mat_id == MaterialKind::FoliageSss as u8 {
        let leaf = noise3([p[0] * 2.8, p[1] * 2.8, p[2] * 2.8]);
        let g2 = if hit_t < 28.0 {
            noise3([p[0] * 7.5, p[1] * 7.5, p[2] * 7.5])
        } else {
            leaf
        };
        let nx = (leaf - 0.5) * 0.42 * fade;
        let nz = (g2 - 0.5) * 0.42 * fade;
        out_n = norm3([n[0] + nx, n[1] + (leaf - 0.5) * 0.22 * fade, n[2] + nz]);
        let shade_var = 0.80 + 0.42 * leaf;
        out_alb = [
            (alb[0] * shade_var).clamp(0.02, 1.0),
            (alb[1] * shade_var).clamp(0.02, 1.0),
            (alb[2] * shade_var).clamp(0.02, 1.0),
        ];
    } else if mat_id == MaterialKind::SilkCloth as u8 {
        if hit_t < 24.0 {
            let weave = (fast_sin(p[0] * 38.0) * fast_cos(p[2] * 38.0)) * 0.04 * fade;
            out_alb = [
                (alb[0] + weave).clamp(0.02, 1.0),
                (alb[1] + weave).clamp(0.02, 1.0),
                (alb[2] + weave).clamp(0.02, 1.0),
            ];
        }
    } else if mat_id == MaterialKind::SkinSss as u8 {
        if hit_t < 16.0 {
            let pore = hf_macro_relief_f32(p, hit_t, NEAR_CLIP) * 0.015;
            out_n = norm3([n[0] + pore, n[1], n[2] - pore * 0.7]);
            let warm = 1.0 + pore * 1.4;
            out_alb = [
                (alb[0] * warm).clamp(0.02, 1.0),
                (alb[1] * (warm - 0.008 * pore)).clamp(0.02, 1.0),
                (alb[2] * (warm - 0.012 * pore)).clamp(0.02, 1.0),
            ];
        }
    } else if mat_id == MaterialKind::HairAniso as u8 {
        if hit_t < 26.0 {
            let groove = fast_sin((p[0] + p[2]) * 42.0 + p[1] * 18.0) * 0.14 * fade;
            out_n = norm3([n[0] + groove, n[1], n[2] - groove * 0.65]);
            let mel = 0.88 + 0.24 * noise3(mul3(p, 12.0));
            out_alb = [
                (alb[0] * mel).clamp(0.02, 1.0),
                (alb[1] * mel).clamp(0.02, 1.0),
                (alb[2] * mel).clamp(0.02, 1.0),
            ];
        }
    } else if mat_id == MaterialKind::WoodBark as u8 {
        let furrow = noise3([p[0] * 7.5, p[1] * 1.25, p[2] * 7.5]);
        let grain = if hit_t < 24.0 {
            noise3([p[0] * 21.0, p[1] * 3.8, p[2] * 21.0])
        } else {
            furrow
        };
        let bump = ((furrow - 0.5) * 0.52 + (grain - 0.5) * 0.22) * fade;
        out_n = norm3([n[0] + bump, n[1], n[2] - bump * 0.85]);
        let bark_v = 0.52 + 0.68 * furrow;
        out_alb = [
            (alb[0] * bark_v).clamp(0.02, 0.95),
            (alb[1] * bark_v).clamp(0.02, 0.95),
            (alb[2] * bark_v).clamp(0.02, 0.95),
        ];
        if p[1] < 2.10 && n[1] > 0.22 {
            let moss_w = smoothstep_f32(2.10, 0.95, p[1]) * smoothstep_f32(0.22, 0.82, n[1]) * 0.62;
            out_alb = mix3(out_alb, [0.068, 0.145, 0.038], moss_w);
        }
    }
    (out_n, out_alb, out_r, out_m, clearcoat)
}

/// Confocal elliptic/parabolic (`e < 1` / `e ~ 1`) fold-pair caustic PBR shading term.
/// Pure analytic dual-pole kernel (`fan_out = 0`, finite-guarded, clamped to `[0.0, 0.36]`).
#[inline]
pub fn hf_confocal_caustics_pbr_term(
    p: [f32; 3],
    n: [f32; 3],
    l: [f32; 3],
    ecc: f32,
    focus: f32,
) -> f32 {
    let e_clamped = ecc.clamp(0.15, 2.5);
    let c = (0.35 + 0.45 * e_clamped) / focus.abs().max(0.25);
    let dx1 = p[0] + c;
    let dx2 = p[0] - c;
    let z2 = p[2] * p[2];
    let r1 = (dx1 * dx1 + z2).sqrt();
    let r2 = (dx2 * dx2 + z2).sqrt();
    let inv_2c = 0.5 / c.max(1e-4);
    let xi = ((r1 + r2) * inv_2c).max(1.0);
    let eta = ((r1 - r2) * inv_2c).clamp(-1.0, 1.0);
    // Confocal fold-pair resonance sharpest for elliptic/parabolic regimes (e <= 1.2)
    let fold_center = if e_clamped < 1.0 { 0.62 * e_clamped } else { 0.72 / e_clamped };
    let dist_fold = (eta.abs() - fold_center).abs();
    let ridge = 1.0 / (1.0 + 18.0 * dist_fold * dist_fold);
    let ring = 1.0 / (1.0 + 0.28 * (xi - 1.0));
    let ndl = dot3(n, l).max(0.0);
    let regime_w = if e_clamped < 1.0 { 1.0 } else { 0.78 };
    let val = (ridge * ridge * ring * ndl * regime_w * 0.36).clamp(0.0, 0.36);
    if val.is_finite() { val } else { 0.0 }
}

pub(crate) fn eval_hyperfocal_pbr_with_lut(
    p: [f32; 3],
    n: [f32; 3],
    v: [f32; 3],
    alb: [f32; 3],
    rough: f32,
    metal: f32,
    sss: f32,
    emissive: f32,
    curv: f32,
    seam_w: f32,
    mat_id: u8,
    hit_t: f32,
    rp: &RenderParams,
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    lanterns: &[LanternLight],
    skip_shadow_group: u16,
    asinh_tbl: &[f32],
) -> [f32; 3] {
    if emissive > 0.01 {
        let fres = (1.0 - dot3(n, v).max(0.0)).powi(2);
        return mul3(alb, emissive * (1.0 + 0.35 * fres));
    }

    let (mn, malb, mrough, mmetal, clearcoat) =
        apply_photoreal_material(mat_id, p, n, alb, rough, metal, hit_t);

    let r_aa = pbr_curvature_roughness_aa(mrough, curv, rp.ecc);
    let (sh, base_ao) = if hit_t < 36.0 {
        let max_c = if hit_t > 16.0 { 3 } else { 8 };
        eval_analytic_shadow_and_ao_capped(p, mn, soa, grid, rp.sun_dir, skip_shadow_group, max_c)
    } else {
        (1.0, 1.0)
    };
    let ao = if seam_w <= 1e-4 {
        base_ao
    } else {
        ao_hyperfocal_seam_fillet_lut(seam_w, curv, rp.focus, base_ao, asinh_tbl)
    };

    let ndl = dot3(mn, rp.sun_dir).max(0.0);
    let ndv = dot3(mn, v).max(0.001);
    let h = norm3(add3(v, rp.sun_dir));
    let ndh = dot3(mn, h).max(0.0);
    let vdh = dot3(v, h).clamp(0.0, 1.0);

    let a = r_aa * r_aa;
    let a2 = a * a;
    let den = (ndh * ndh) * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (PI * den * den).max(1e-12);
    let om = 1.0 - vdh;
    let om5 = om * om * om * om * om;
    let f0 = mix3([0.04, 0.04, 0.04], malb, mmetal);
    let fres = [
        f0[0] + (1.0 - f0[0]) * om5,
        f0[1] + (1.0 - f0[1]) * om5,
        f0[2] + (1.0 - f0[2]) * om5,
    ];
    let k_g = (r_aa + 1.0) * (r_aa + 1.0) * 0.125;
    let vis = 0.25 / ((ndv * (1.0 - k_g) + k_g) * (ndl * (1.0 - k_g) + k_g)).max(2.5e-4);
    let ggx_term = d_ggx * vis;
    let kulla = [
        1.0 + f0[0] * (r_aa * 0.45),
        1.0 + f0[1] * (r_aa * 0.45),
        1.0 + f0[2] * (r_aa * 0.45),
    ];
    let mut spec = [
        fres[0] * ggx_term * kulla[0],
        fres[1] * ggx_term * kulla[1],
        fres[2] * ggx_term * kulla[2],
    ];

    // Dual-lobe automotive clearcoat specular on ceramic hulls & wet rock
    if clearcoat > 0.02 {
        let cc_a2 = 0.055_f32.powi(4);
        let cc_den = (ndh * ndh) * (cc_a2 - 1.0) + 1.0;
        let cc_d = cc_a2 / (PI * cc_den * cc_den).max(1e-12);
        let cc_f = 0.04 + 0.96 * om5;
        let cc_val = (cc_d * cc_f * 0.25 * clearcoat).min(6.0);
        spec[0] += cc_val;
        spec[1] += cc_val;
        spec[2] += cc_val;
    }

    // Anisotropic Marschner-inspired R + TRT lobe on character hair & ponytail
    if mat_id == MaterialKind::HairAniso as u8 {
        let up_h = if mn[1].abs() > 0.94 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let hair_t = norm3(cross3(mn, up_h));
        let (r_spec, trt_sheen) = hf_hair_marschner_lobe(dot3(hair_t, h), ndv, rp.ecc, rp.focus);
        spec[0] += r_spec * 0.42 + malb[0] * trt_sheen * 0.65;
        spec[1] += r_spec * 0.38 + malb[1] * trt_sheen * 0.45;
        spec[2] += r_spec * 0.34 + malb[2] * trt_sheen * 0.28;
    }

    let inv_pi = 1.0 / PI;
    let mut direct = [
        (((1.0 - fres[0]) * (1.0 - mmetal) * malb[0] * inv_pi + spec[0]) * rp.sun_col[0] * ndl) * sh,
        (((1.0 - fres[1]) * (1.0 - mmetal) * malb[1] * inv_pi + spec[1]) * rp.sun_col[1] * ndl) * sh,
        (((1.0 - fres[2]) * (1.0 - mmetal) * malb[2] * inv_pi + spec[2]) * rp.sun_col[2] * ndl) * sh,
    ];
    if clearcoat > 0.02 || sss > 0.05 {
        let caust = hf_confocal_caustics_pbr_term(p, mn, rp.sun_dir, rp.ecc, rp.focus)
            * clearcoat.max(sss * 0.65).min(1.0)
            * sh
            * ao
            * 0.35;
        direct[0] += caust * rp.sun_col[0] * 0.92;
        direct[1] += caust * rp.sun_col[1] * 0.98;
        direct[2] += caust * rp.sun_col[2] * 1.08;
    }

    // Hyper-Focal asinh-warped Hemisphere IBL using branchless hf_asinh_fast_f32
    let foc = rp.focus.abs().max(0.20);
    let h_warp = (0.5 + 0.5 * hf_asinh_fast_f32(mn[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
    let gnd_col = mul3(rp.water_shallow, 0.26);
    let sky_amb = mix3(rp.sky_horizon, rp.sky_zenith, (h_warp * 0.82).clamp(0.0, 1.0));
    let amb = mix3(gnd_col, sky_amb, smoothstep_f32(-0.15, 0.85, h_warp));

    let refl_dir = sub3(mul3(mn, 2.0 * dot3(mn, v)), v);
    let r_warp = (0.5 + 0.5 * hf_asinh_fast_f32(refl_dir[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
    let env_refl = mix3(rp.sky_horizon, rp.sky_zenith, r_warp);
    let om_v = 1.0 - ndv;
    let om_v2 = om_v * om_v;
    let om_v5 = om_v2 * om_v2 * om_v;
    let f_env = [
        f0[0] + ((1.0 - r_aa).max(f0[0]) - f0[0]) * om_v5,
        f0[1] + ((1.0 - r_aa).max(f0[1]) - f0[1]) * om_v5,
        f0[2] + ((1.0 - r_aa).max(f0[2]) - f0[2]) * om_v5,
    ];
    let ibl_spec_col = mix3(env_refl, amb, r_aa * r_aa);
    let cc_boost = 1.0 + clearcoat * 0.65;
    let ibl = [
        (malb[0] * amb[0] * (1.0 - mmetal) + f_env[0] * ibl_spec_col[0] * cc_boost)
            * kulla[0]
            * ao,
        (malb[1] * amb[1] * (1.0 - mmetal) + f_env[1] * ibl_spec_col[1] * cc_boost)
            * kulla[1]
            * ao,
        (malb[2] * amb[2] * (1.0 - mmetal) + f_env[2] * ibl_spec_col[2] * cc_boost)
            * kulla[2]
            * ao,
    ];

    let mut sss_col = [0.0_f32; 3];
    let eff_sss = (sss + seam_w * 0.14).clamp(0.0, 2.0);
    if eff_sss > 0.01 {
        let wrap = ((dot3(mn, rp.sun_dir) + 0.48) / 1.48).max(0.0);
        let back_dot = dot3(v, mul3(add3(rp.sun_dir, mul3(mn, 0.35)), -1.0)).max(0.0);
        let back = back_dot * back_dot * back_dot;
        let s_str = eff_sss * (wrap * 0.24 + back * 0.50) * (0.45 + 0.55 * sh);
        sss_col = [
            malb[0] * rp.sun_col[0] * s_str * 1.18,
            malb[1] * rp.sun_col[1] * s_str * 0.86,
            malb[2] * rp.sun_col[2] * s_str * 0.68,
        ];
    }

    let mut bounce = [0.0_f32; 3];
    if hit_t < 95.0 {
        let use_grid = grid.lanterns.len() == lanterns.len()
            && !grid.lantern_cells.is_empty()
            && p[0].abs() < SHADOW_WORLD_HALF
            && p[2].abs() < SHADOW_WORLD_HALF;
        let mut accum_lt = |lt: &LanternLight| {
            let dl = sub3(lt.pos, p);
            let d2 = dot3(dl, dl);
            if d2 < lt.radius * lt.radius {
                let d = d2.sqrt().max(0.1);
                let ldir = mul3(dl, 1.0 / d);
                let w = 1.0 - d / lt.radius;
                let att = (w * w) * lt.intensity / (1.0 + 0.08 * d2);
                let l_ndl = (dot3(mn, ldir) + 0.30).max(0.0) / 1.30;
                bounce[0] += malb[0] * lt.col[0] * att * l_ndl * 0.58;
                bounce[1] += malb[1] * lt.col[1] * att * l_ndl * 0.58;
                bounce[2] += malb[2] * lt.col[2] * att * l_ndl * 0.58;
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
                accum_lt(&lanterns[li]);
            }
            if grid.lantern_overflow {
                for lt in &lanterns[32..] {
                    accum_lt(lt);
                }
            }
        } else {
            for lt in lanterns {
                accum_lt(lt);
            }
        }
    }

    [
        direct[0] + ibl[0] + sss_col[0] + bounce[0],
        direct[1] + ibl[1] + sss_col[1] + bounce[1],
        direct[2] + ibl[2] + sss_col[2] + bounce[2],
    ]
}

#[allow(clippy::too_many_arguments)]
pub fn eval_hyperfocal_pbr(
    p: [f32; 3],
    n: [f32; 3],
    v: [f32; 3],
    alb: [f32; 3],
    rough: f32,
    metal: f32,
    sss: f32,
    emissive: f32,
    curv: f32,
    seam_w: f32,
    mat_id: u8,
    hit_t: f32,
    rp: &RenderParams,
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    lanterns: &[LanternLight],
    skip_shadow_group: u16,
) -> [f32; 3] {
    eval_hyperfocal_pbr_with_lut(
        p,
        n,
        v,
        alb,
        rough,
        metal,
        sss,
        emissive,
        curv,
        seam_w,
        mat_id,
        hit_t,
        rp,
        soa,
        grid,
        lanterns,
        skip_shadow_group,
        asinh_lut(),
    )
}

/// Specialized branch-free PBR + hyper-focal wet-sheen sky reflection evaluator for basalt-asphalt road deck (`hit_kind == 2`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_road_pbr_fast(
    p: [f32; 3],
    n: [f32; 3],
    v: [f32; 3],
    alb: [f32; 3],
    rough: f32,
    metal: f32,
    tire_polish: f32,
    is_curb: bool,
    hit_t: f32,
    rp: &RenderParams,
    soa: &EllipsoidSoA,
    grid: &TileGrid,
    lanterns: &[LanternLight],
) -> [f32; 3] {
    let r_aa = pbr_curvature_roughness_aa(rough, 0.15, rp.ecc);
    let (sh, ao) = if hit_t < 36.0 {
        let max_c = if hit_t > 16.0 { 3 } else { 6 };
        eval_analytic_shadow_and_ao_capped(p, n, soa, grid, rp.sun_dir, 0, max_c)
    } else {
        (1.0, 1.0)
    };

    let ndl = dot3(n, rp.sun_dir).max(0.0);
    let ndv = dot3(n, v).max(0.001);
    let h = norm3(add3(v, rp.sun_dir));
    let ndh = dot3(n, h).max(0.0);
    let vdh = dot3(v, h).clamp(0.0, 1.0);

    let a = r_aa * r_aa;
    let a2 = a * a;
    let den = (ndh * ndh) * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (PI * den * den).max(1e-12);
    let om = 1.0 - vdh;
    let om5 = om * om * om * om * om;
    let f0 = mix3([0.04, 0.04, 0.04], alb, metal);
    let fres = [
        f0[0] + (1.0 - f0[0]) * om5,
        f0[1] + (1.0 - f0[1]) * om5,
        f0[2] + (1.0 - f0[2]) * om5,
    ];
    let k_g = (r_aa + 1.0) * (r_aa + 1.0) * 0.125;
    let vis = 0.25 / ((ndv * (1.0 - k_g) + k_g) * (ndl * (1.0 - k_g) + k_g)).max(2.5e-4);
    let ggx_term = d_ggx * vis;
    let kulla = [
        1.0 + f0[0] * (r_aa * 0.45),
        1.0 + f0[1] * (r_aa * 0.45),
        1.0 + f0[2] * (r_aa * 0.45),
    ];
    let spec = [
        fres[0] * ggx_term * kulla[0],
        fres[1] * ggx_term * kulla[1],
        fres[2] * ggx_term * kulla[2],
    ];

    let inv_pi = 1.0 / PI;
    let direct = [
        (((1.0 - fres[0]) * (1.0 - metal) * alb[0] * inv_pi + spec[0]) * rp.sun_col[0] * ndl) * sh,
        (((1.0 - fres[1]) * (1.0 - metal) * alb[1] * inv_pi + spec[1]) * rp.sun_col[1] * ndl) * sh,
        (((1.0 - fres[2]) * (1.0 - metal) * alb[2] * inv_pi + spec[2]) * rp.sun_col[2] * ndl) * sh,
    ];

    let foc = rp.focus.abs().max(0.20);
    let h_warp = (0.5 + 0.5 * hf_asinh_fast_f32(n[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
    let gnd_col = mul3(rp.water_shallow, 0.26);
    let sky_amb = mix3(rp.sky_horizon, rp.sky_zenith, (h_warp * 0.82).clamp(0.0, 1.0));
    let amb = mix3(gnd_col, sky_amb, smoothstep_f32(-0.15, 0.85, h_warp));

    let refl_dir = sub3(mul3(n, 2.0 * dot3(n, v)), v);
    let r_warp = (0.5 + 0.5 * hf_asinh_fast_f32(refl_dir[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
    let env_refl = mix3(rp.sky_horizon, rp.sky_zenith, r_warp);
    let om_v = 1.0 - ndv;
    let om_v2 = om_v * om_v;
    let om_v5 = om_v2 * om_v2 * om_v;
    let f_env_s = om_v2 * om_v2;
    let f_env = [
        f0[0] + ((1.0 - r_aa).max(f0[0]) - f0[0]) * om_v5,
        f0[1] + ((1.0 - r_aa).max(f0[1]) - f0[1]) * om_v5,
        f0[2] + ((1.0 - r_aa).max(f0[2]) - f0[2]) * om_v5,
    ];
    let ibl_spec_col = mix3(env_refl, amb, r_aa * r_aa);
    let wet_f = if is_curb {
        0.0
    } else {
        let asinh_f = 1.0 / rp.inv_asinh_focus.max(1e-4);
        ((0.04 + 0.44 * f_env_s)
            * (0.32 + 0.68 * tire_polish.clamp(0.0, 1.0))
            * (0.88 + 0.08 * rp.ecc.clamp(0.0, 2.5))
            * (1.0 + 0.05 * asinh_f))
            .clamp(0.0, 0.54)
    };
    let sheen_gain = wet_f * (0.28 + 0.16 * sh) * (1.0 - r_aa * 0.55);
    let ibl = [
        (alb[0] * amb[0] * (1.0 - metal)
            + f_env[0] * ibl_spec_col[0]
            + env_refl[0] * sheen_gain)
            * kulla[0]
            * ao,
        (alb[1] * amb[1] * (1.0 - metal)
            + f_env[1] * ibl_spec_col[1]
            + env_refl[1] * sheen_gain)
            * kulla[1]
            * ao,
        (alb[2] * amb[2] * (1.0 - metal)
            + f_env[2] * ibl_spec_col[2]
            + env_refl[2] * sheen_gain)
            * kulla[2]
            * ao,
    ];

    let mut bounce = [0.0_f32; 3];
    if hit_t < 95.0 {
        let use_grid = grid.lanterns.len() == lanterns.len()
            && !grid.lantern_cells.is_empty()
            && p[0].abs() < SHADOW_WORLD_HALF
            && p[2].abs() < SHADOW_WORLD_HALF;
        let mut accum_lt = |lt: &LanternLight| {
            let dl = sub3(lt.pos, p);
            let d2 = dot3(dl, dl);
            if d2 < lt.radius * lt.radius {
                let d = d2.sqrt().max(0.1);
                let ldir = mul3(dl, 1.0 / d);
                let w = 1.0 - d / lt.radius;
                let att = (w * w) * lt.intensity / (1.0 + 0.08 * d2);
                let l_ndl = (dot3(n, ldir) + 0.30).max(0.0) / 1.30;
                bounce[0] += alb[0] * lt.col[0] * att * l_ndl * 0.58;
                bounce[1] += alb[1] * lt.col[1] * att * l_ndl * 0.58;
                bounce[2] += alb[2] * lt.col[2] * att * l_ndl * 0.58;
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
                accum_lt(&lanterns[li]);
            }
            if grid.lantern_overflow {
                for lt in &lanterns[32..] {
                    accum_lt(lt);
                }
            }
        } else {
            for lt in lanterns {
                accum_lt(lt);
            }
        }
    }

    [
        direct[0] + ibl[0] + bounce[0],
        direct[1] + ibl[1] + bounce[1],
        direct[2] + ibl[2] + bounce[2],
    ]
}

// ===========================================================================
// 7. 12-Core Parallel CPU Tiled EcstaticaHF Renderer (+ ACES LUT)
// ===========================================================================

#[derive(Default, Clone, Copy)]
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

#[inline]
pub(crate) fn eval_volumetric_exhaust_and_motes(
    ro: [f32; 3],
    rd: [f32; 3],
    depth_z: f32,
    tile_idx: usize,
    jitter: f32,
    grid: &TileGrid,
    rp: &RenderParams,
) -> ([f32; 3], f32) {
    let mut accum = [0.0_f32; 3];
    let mut trans = 1.0_f32;

    let use_plume_pre = grid.plume_pre.len() == grid.plumes.len();
    let mut pmask = grid.plume_mask[tile_idx];
    while pmask != 0 {
        let pi = pmask.trailing_zeros() as usize;
        pmask &= pmask - 1;
        if pi >= grid.plumes.len() {
            continue;
        }
        let pl = &grid.plumes[pi];
        let (dir, _oc, oc_d, oc_perp, c_cyl, r_bound) = if use_plume_pre {
            let pr = unsafe { *grid.plume_pre.get_unchecked(pi) };
            (pr.dir, pr.oc, pr.oc_d, pr.oc_perp, pr.c_cyl, pr.r_bound)
        } else {
            let d = pl.dir;
            let oc = sub3(ro, pl.origin);
            let oc_d = dot3(oc, d);
            let oc_perp = sub3(oc, mul3(d, oc_d));
            let rb = pl.radius.max(0.12) * 1.22;
            (d, oc, oc_d, oc_perp, dot3(oc_perp, oc_perp) - rb * rb, rb)
        };
        let d_o_d = dot3(rd, dir);
        let rd_perp = sub3(rd, mul3(dir, d_o_d));
        let len_p = pl.length.max(0.2);
        let rad_p = pl.radius.max(0.12);
        let a_cyl = dot3(rd_perp, rd_perp).max(1e-5);
        let b_cyl = dot3(oc_perp, rd_perp);
        let disc_cyl = b_cyl * b_cyl - a_cyl * c_cyl;
        if disc_cyl <= 0.0 {
            continue;
        }
        let sq_c = disc_cyl.sqrt();
        let inv_ac = 1.0 / a_cyl;
        let t_c0 = (-b_cyl - sq_c) * inv_ac;
        let t_c1 = (-b_cyl + sq_c) * inv_ac;
        let (ax_lo, ax_hi) = if d_o_d.abs() > 1e-4 {
            let t0 = -oc_d / d_o_d;
            let t1 = (len_p - oc_d) / d_o_d;
            if t0 < t1 { (t0 - 0.15, t1 + 0.15) } else { (t1 - 0.15, t0 + 0.15) }
        } else if oc_d < -r_bound || oc_d > len_p + r_bound {
            continue;
        } else {
            (NEAR_CLIP, depth_z)
        };
        let t_enter = t_c0.max(ax_lo).max(NEAR_CLIP);
        let t_exit = t_c1.min(ax_hi).min(depth_z);
        if t_exit <= t_enter {
            continue;
        }
        let span = t_exit - t_enter;
        let n_taps: usize = if t_enter < 14.0 { 3 } else { 2 };
        let dt_s = span / (n_taps as f32);
        let foc_p = rp.focus.abs().max(0.25);
        let ee_p = rp.ecc.clamp(0.0, 2.5);
        let with_swirl = t_enter < 18.0;
        let t_sw = rp.time * pl.swirl_vel;
        let subsonic_beam = pl.mach <= 0.05;
        let step_j = if subsonic_beam { 0.0 } else { jitter * 0.55 };
        for si in 0..n_taps {
            let ts = t_enter + ((si as f32) + 0.5 + step_j) * dt_s;
            let p = add3(ro, mul3(rd, ts));
            let rel = sub3(p, pl.origin);
            let ax = dot3(rel, dir);
            if ax < -0.12 || ax > len_p + 0.12 {
                continue;
            }
            let r_vec = sub3(rel, mul3(dir, ax));
            let r_dist = dot3(r_vec, r_vec).sqrt();
            let u = (ax / len_p).clamp(0.0, 1.0);
            if subsonic_beam {
                let cone_r = rad_p * (0.45 + 0.85 * u);
                let rn = r_dist / cone_r.max(0.08);
                let u_in = (u * 7.0).clamp(0.0, 1.0);
                let u_sm = u_in * u_in * (3.0 - 2.0 * u_in);
                let sigma = fast_exp_neg(rn * rn * 2.4) * u_sm * (1.0 - u * 0.72) * 0.95;
                if sigma < 0.006 {
                    continue;
                }
                let local_a = 1.0 - fast_exp_neg(sigma * dt_s * 0.90);
                let emit_s = pl.intensity * (0.48 + 0.52 * (1.0 - u));
                let tint = mix3(pl.outer_col, pl.core_col, (1.0 - u * 0.55).clamp(0.0, 1.0));
                accum = add3(accum, mul3(tint, trans * emit_s * local_a));
                trans *= 1.0 - (local_a * 0.22).clamp(0.0, 0.22);
            } else {
                let rn = r_dist / rad_p;
                let (sigma, mach_emit, temp_norm, shear_excite) =
                    hf_exhaust_de_laval_fast(u, rn, pl.mach, ee_p, foc_p, rp.inv_asinh_focus);
                if sigma + mach_emit < 0.008 {
                    continue;
                }
                let embedded_spark = if with_swirl {
                    let s1 = fast_sin(ax * 5.2 - t_sw + r_vec[0] * 6.0);
                    let s2 = fast_sin(ax * 8.4 - t_sw * 1.35 - r_vec[1] * 6.8);
                    (s1 * s2 - 0.14).max(0.0) * 2.05 * shear_excite
                } else {
                    0.0
                };
                let local_a = 1.0 - fast_exp_neg(sigma * dt_s * 1.40);
                let emit_s = pl.intensity * (0.44 + 0.56 * (1.0 - u));
                let bb_col = hf_exhaust_blackbody_rgb(temp_norm);
                let tint = mix3(pl.outer_col, pl.core_col, (mach_emit * 0.65 + (1.0 - u) * 0.45).clamp(0.0, 1.0));
                let c_mix = mix3(bb_col, tint, 0.34);
                let lum_s = emit_s * (local_a * 0.85 + (mach_emit * 0.72 + embedded_spark * 1.35) * dt_s);
                accum = add3(accum, mul3(c_mix, trans * lum_s));
                trans *= 1.0 - (local_a * 0.68).clamp(0.0, 0.68);
            }
            if trans < 0.08 {
                break;
            }
        }
    }

    let use_mote_pre = grid.mote_pre.len() == grid.motes.len();
    let mut mmask = grid.mote_mask[tile_idx];
    while mmask != 0 {
        let mi = mmask.trailing_zeros() as usize;
        mmask &= mmask - 1;
        if mi >= grid.motes.len() {
            continue;
        }
        let mt = &grid.motes[mi];
        let lin = mt.lineiness.clamp(0.0, 1.0);
        let (oc, c, r_eff, axis, half_len, r_cyl) = if use_mote_pre {
            let mr = unsafe { *grid.mote_pre.get_unchecked(mi) };
            (mr.oc, mr.c, mr.r_eff, mr.axis, mr.half_len, mr.r_cyl)
        } else {
            let oc = sub3(ro, mt.pos);
            let v2 = dot3(mt.vel, mt.vel);
            let ax = if v2 > 1e-6 { mul3(mt.vel, 1.0 / v2.sqrt()) } else { [0.0, 1.0, 0.0] };
            if lin > 0.05 {
                let rc = (mt.radius * (1.0 - 0.56 * lin)).max(0.012);
                let hl = (mt.radius * (1.0 + 4.8 * lin)).max(rc * 1.4);
                (oc, dot3(oc, oc) - (hl + rc * 1.35) * (hl + rc * 1.35), hl + rc * 1.35, ax, hl, rc)
            } else {
                let re = (mt.radius * 1.65).max(0.055);
                (oc, dot3(oc, oc) - re * re, re, ax, 0.0, re)
            }
        };
        let b = dot3(oc, rd);
        if b > r_eff {
            continue;
        }
        let disc = b * b - c;
        if disc <= 0.0 {
            continue;
        }
        if lin > 0.05 && half_len > 0.0 {
            let d_o_a = dot3(rd, axis);
            let oc_a = dot3(oc, axis);
            let denom = (1.0 - d_o_a * d_o_a).max(1e-5);
            let t_ray = (d_o_a * oc_a - b) / denom;
            let s_clamped = (oc_a + d_o_a * t_ray).clamp(-half_len, half_len);
            let t_hit = d_o_a * s_clamped - b;
            if t_hit <= NEAR_CLIP || t_hit >= depth_z {
                continue;
            }
            let q = sub3(add3(oc, mul3(rd, t_hit)), mul3(axis, s_clamped));
            let d2_perp = dot3(q, q);
            let r_outer = r_cyl * 1.45;
            if d2_perp >= r_outer * r_outer {
                continue;
            }
            let radial_n = (1.0 - d2_perp / (r_outer * r_outer)).clamp(0.0, 1.0);
            let ax_u = s_clamped / half_len;
            let ax_taper = (1.0 - ax_u * ax_u * 0.55).clamp(0.22, 1.0);
            let chord = radial_n.sqrt() * ax_taper;
            let bell = radial_n * ax_taper;
            let grain = (fast_sin(s_clamped * 3.5 + q[0] * 26.0 + q[2] * 26.0) * 0.5 + 0.5)
                * mt.sub_grain.clamp(0.15, 2.2);
            let a = (mt.alpha * bell * (0.58 + 0.52 * grain)).clamp(0.0, 0.85);
            if mt.temp < 0.0 {
                let steam_gain = -mt.temp;
                let sun_lit = 0.72 + 0.42 * dot3(rd, rp.sun_dir).max(0.0);
                accum = add3(accum, mul3(mt.col, trans * a * steam_gain * sun_lit));
                trans *= 1.0 - a * 0.56;
            } else if mt.temp > 1.5 {
                let pin = ((chord - 0.62) * 2.63).clamp(0.0, 1.0);
                let core = pin * pin * pin;
                let halo = bell * bell;
                let chroma_col = [
                    mt.col[0] * mt.col[0],
                    mt.col[1] * mt.col[1],
                    mt.col[2] * mt.col[2],
                ];
                let spark_col = mix3(chroma_col, [1.0, 0.97, 0.90], core * 0.58);
                let gain = ((mt.temp - 1.5) * 0.55 + 0.65).clamp(0.55, 2.35);
                let spark_a = (mt.alpha * (halo * 0.88 + core * 0.65) * (0.72 + 0.28 * grain)).clamp(0.0, 0.88);
                accum = add3(accum, mul3(spark_col, trans * spark_a * gain * (1.15 + 1.45 * core)));
                trans *= 1.0 - spark_a * 0.48;
            } else {
                // Solid/fiber filament (hair, fur, whiskers) with Hyper-Focal Marschner R + TRT sheen
                let n_cyl = if d2_perp > 1e-8 { mul3(q, 1.0 / d2_perp.sqrt()) } else { norm3(sub3([0.0, 1.0, 0.0], axis)) };
                let ndl_fib = (0.35 + 0.65 * (1.0 - dot3(axis, rp.sun_dir).powi(2)).sqrt()).clamp(0.25, 1.0);
                let ndv = dot3(n_cyl, mul3(rd, -1.0)).abs().max(0.08);
                let h_vec = norm3(sub3(rp.sun_dir, rd));
                let (r_spec, trt_sheen) = hf_hair_marschner_lobe(dot3(axis, h_vec), ndv, rp.ecc, rp.focus);
                let spec_c = [
                    mt.col[0] * (0.35 + mt.temp * 0.65) * ndl_fib + r_spec * 0.34 + mt.col[0] * trt_sheen * 0.55,
                    mt.col[1] * (0.35 + mt.temp * 0.65) * ndl_fib + r_spec * 0.30 + mt.col[1] * trt_sheen * 0.42,
                    mt.col[2] * (0.35 + mt.temp * 0.65) * ndl_fib + r_spec * 0.26 + mt.col[2] * trt_sheen * 0.28,
                ];
                let fib_a = (a * 1.15).clamp(0.0, 0.92);
                accum = add3(accum, mul3(spec_c, trans * fib_a));
                trans *= 1.0 - fib_a * 0.78;
            }
            if trans < 0.08 {
                break;
            }
            continue;
        }
        let sq = disc.sqrt();
        let t0 = (-b - sq).max(NEAR_CLIP);
        let t1 = (-b + sq).min(depth_z);
        if t1 <= t0 {
            continue;
        }
        let chord = ((t1 - t0) / (2.0 * r_eff)).clamp(0.0, 1.0);
        let mid_t = 0.5 * (t0 + t1);
        let pm = add3(ro, mul3(rd, mid_t));
        let grain = (fast_sin((pm[0] - mt.vel[0] * 0.04) * 9.0 + (pm[2] - mt.vel[2] * 0.04) * 9.0) * 0.5 + 0.5)
            * mt.sub_grain.clamp(0.15, 2.2);
        let bell = chord * chord;
        let a = (mt.alpha * bell * (0.52 + 0.58 * grain)).clamp(0.0, 0.72);
        if mt.temp < 0.0 {
            let steam_gain = -mt.temp;
            let sun_lit = 0.72 + 0.42 * dot3(rd, rp.sun_dir).max(0.0);
            accum = add3(accum, mul3(mt.col, trans * a * steam_gain * sun_lit));
            trans *= 1.0 - a * 0.56;
        } else if mt.temp > 1.5 {
            let pin = ((chord - 0.68) * 3.125).clamp(0.0, 1.0);
            let core = pin * pin * pin;
            let halo = bell * bell;
            let chroma_col = [
                mt.col[0] * mt.col[0],
                mt.col[1] * mt.col[1],
                mt.col[2] * mt.col[2],
            ];
            let spark_col = mix3(chroma_col, [1.0, 0.97, 0.90], core * 0.58);
            let gain = ((mt.temp - 1.5) * 0.55 + 0.65).clamp(0.55, 2.35);
            let spark_a = (mt.alpha * (halo * 0.85 + core * 0.65) * (0.72 + 0.28 * grain)).clamp(0.0, 0.88);
            accum = add3(accum, mul3(spark_col, trans * spark_a * gain * (1.15 + 1.45 * core)));
            trans *= 1.0 - spark_a * 0.48;
        } else {
            let spark_hdr = mt.temp * (0.65 + 1.35 * grain * chord);
            let spark_col = mix3(mt.col, hf_exhaust_blackbody_rgb(mt.temp), 0.55);
            accum = add3(accum, mul3(spark_col, trans * a * spark_hdr));
            trans *= 1.0 - a * 0.65;
        }
        if trans < 0.08 {
            break;
        }
    }

    (accum, trans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_confocal_caustics_pbr_bounded_and_fold_peaked() {
        let n = [0.0_f32, 1.0, 0.0];
        let l = [0.3_f32, 0.9, 0.2];
        let c = (0.35 + 0.45 * 0.8_f32) / 1.2_f32;
        let eta_fold = 0.62 * 0.8_f32;
        let on_fold = hf_confocal_caustics_pbr_term([eta_fold * c, 0.0, 0.0], n, l, 0.8, 1.2);
        let off_fold = hf_confocal_caustics_pbr_term([0.0, 0.0, 4.0], n, l, 0.8, 1.2);
        assert!(on_fold.is_finite() && (0.0..=0.36).contains(&on_fold));
        assert!(off_fold.is_finite() && (0.0..=0.36).contains(&off_fold));
        assert!(on_fold > off_fold, "expected fold peak {} > off {}", on_fold, off_fold);
        assert_eq!(hf_confocal_caustics_pbr_term([f32::NAN, 0.0, 0.0], n, l, 0.8, 1.2), 0.0);
    }
}

