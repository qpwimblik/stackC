//! Hyper-Focal mesh G-buffer rasterizer & deferred PBR shading pass (ecstatica_mesh_pass).

use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::ecstatica_core::*;
use crate::ecstatica_env::{apply_photoreal_material, fast_exp_neg_f32, sample_studio_env_refl};
use crate::ecstatica_track::{MaterialKind, TileGrid};
use crate::hyperfocal::{
    hf_aerial_perspective_fast_f32, hf_anim_focus_ease_f32, hf_asinh_fast_f32,
    hf_cantilever_sway_f32, hf_clip_guard_f32, hf_hair_marschner_lobe, hf_impulse_falloff_f32,
    hf_mat3_mul_vec, hf_mat3_transpose, hf_rot3_from_euler,
};

/// Hyper-focal T-spline / Catmull-Clark triangle mesh overlay rendered into `EcstaticaHF`
/// with parallel band rasterization, deferred per-pixel PBR shading, and depth-occluded
/// volumetric steam/pollen compositing.
pub struct HyperFocalMeshPass<'a> {
    pub verts: &'a [f32],
    pub idx: &'a [u32],
    pub tris: usize,
    pub scale: f32,
    pub offset: [f32; 3],
    pub yaw: f32,
    pub anim_mode: u8,
    pub anim_time: f32,
    pub hover_pos: [f32; 3],
    pub hover_vel: [f32; 3],
    pub hover_strength: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct HeadShadingCtx {
    inv_rot: [f32; 9],
    off: [f32; 3],
    scale_inv: f32,
    breath_y: f32,
}

pub(crate) struct MeshPassState {
    pub mesh_zbuf: Vec<f32>,
    pub mesh_tri_id: Vec<u32>,
    pub mesh_bary: Vec<[f32; 2]>,
    pub mesh_proj: Vec<[f32; 4]>,
    pub mesh_wp: Vec<[f32; 3]>,
    pub mesh_wn: Vec<[f32; 3]>,
    pub mesh_bands: Vec<Vec<u32>>,
    pub mesh_tile_full: Vec<u8>,
    pub mesh_row_span: Vec<[u16; 2]>,
    pub head_anim_active: bool,
    pub head_inv_rot: [f32; 9],
    pub head_scale_inv: f32,
    pub head_offset: [f32; 3],
    pub head_breath_y: f32,
    pub last_mesh_anim_us: f32,
}

impl MeshPassState {
    pub fn new(w: usize, h: usize, tiles_n: usize) -> Self {
        Self {
            mesh_zbuf: vec![0.0; w * h],
            mesh_tri_id: vec![u32::MAX; w * h],
            mesh_bary: vec![[0.0; 2]; w * h],
            mesh_proj: Vec::new(),
            mesh_wp: Vec::new(),
            mesh_wn: Vec::new(),
            mesh_bands: (0..48).map(|_| Vec::new()).collect(),
            mesh_tile_full: vec![0; tiles_n],
            mesh_row_span: vec![[u16::MAX, 0]; h],
            head_anim_active: false,
            head_inv_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            head_scale_inv: 1.0,
            head_offset: [0.0; 3],
            head_breath_y: 0.0,
            last_mesh_anim_us: 0.0,
        }
    }

    pub fn resize(&mut self, w: usize, h: usize, tiles_n: usize) {
        self.resize_mesh_pass(w, h, tiles_n);
    }

    fn resize_mesh_pass(&mut self, w: usize, h: usize, tiles_n: usize) {
        self.mesh_zbuf.resize(w * h, 0.0);
        self.mesh_tri_id.resize(w * h, u32::MAX);
        self.mesh_bary.resize(w * h, [0.0; 2]);
        self.mesh_tile_full.resize(tiles_n, 0);
        self.mesh_row_span.resize(h, [u16::MAX, 0]);
    }
}
#[inline]
pub(crate) fn ceramic_crackle_f32(p: [f32; 3]) -> f32 {
    // Fast 2x2x2 integer-hash 3D cellular Voronoi (F2 - F1) craquelure network
    let w = (noise3([p[0] * 2.2, p[1] * 2.2, p[2] * 2.2]) - 0.5) * 0.52;
    let sx = p[0] * 3.8 + w - 0.5;
    let sy = p[1] * 3.8 - w * 0.8 - 0.5;
    let sz = p[2] * 3.8 + w * 0.6 - 0.5;
    let ix = sx.floor();
    let iy = sy.floor();
    let iz = sz.floor();
    let fx = sx - ix;
    let fy = sy - iy;
    let fz = sz - iz;
    let iix = ix as i32;
    let iiy = iy as i32;
    let iiz = iz as i32;
    let mut d1 = 8.0_f32;
    let mut d2 = 8.0_f32;
    for dz in -1..=1 {
        let cz = (iiz + dz).wrapping_mul(1619);
        for dy in -1..=1 {
            let cy = (iiy + dy).wrapping_mul(31337) ^ cz;
            for dx in -1..=1 {
                let h = ((iix + dx).wrapping_mul(6971) ^ cy) as u32;
                let h2 = h.wrapping_mul(h.wrapping_mul(60493).wrapping_add(19990303)).wrapping_add(1376312589);
                let jx = (h2 & 255) as f32 * (1.0 / 255.0);
                let jy = ((h2 >> 8) & 255) as f32 * (1.0 / 255.0);
                let jz = ((h2 >> 16) & 255) as f32 * (1.0 / 255.0);
                let rx = (dx as f32) + 0.18 + 0.64 * jx - fx;
                let ry = (dy as f32) + 0.18 + 0.64 * jy - fy;
                let rz = (dz as f32) + 0.18 + 0.64 * jz - fz;
                let d = rx * rx + ry * ry + rz * rz;
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
    }
    let edge = (d2.sqrt() - d1.sqrt()).max(0.0);
    (1.0 - smoothstep_f32(0.0, 0.042, edge)).clamp(0.0, 1.0)
}


struct MeshMatEval {
    alb: [f32; 3],
    rough: f32,
    metal: f32,
    sss: f32,
    clearcoat: f32,
    ao: f32,
    n: [f32; 3],
    mat_id: u8,
    is_foliage: bool,
    is_hair: bool,
    hair_env_damp: f32,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_mesh_material_head(
    p: [f32; 3],
    mut n: [f32; 3],
    uv: [f32; 2],
    part: f32,
    z: [f32; 4],
    dist: f32,
    v: [f32; 3],
    head_ctx: Option<HeadShadingCtx>,
) -> MeshMatEval {
    let alb: [f32; 3];
    let rough: f32;
    let mut sss = 0.0_f32;
    let mut clearcoat = 0.0_f32;
    let ao;
    let mut mat_id = 255u8;
    let mut is_hair = false;
    let mut hair_env_damp = 1.0_f32;
    // Reconstruct canonical rigid head coordinates so micro-detail & hair stay locked as the head animates
    let hp = if let Some(hc) = head_ctx {
        let lx = (p[0] - hc.off[0]) * hc.scale_inv;
        let ly = (p[1] - hc.off[1]) * hc.scale_inv - hc.breath_y;
        let lz = (p[2] - hc.off[2]) * hc.scale_inv;
        if ly >= -0.38 {
            let o = hf_mat3_mul_vec(&hc.inv_rot, [lx, ly + 0.86, lz + 0.04]);
            [o[0], o[1] - 0.86, o[2] - 0.04]
        } else {
            [lx, ly, lz]
        }
    } else {
        [(p[0] * 1.282), (p[1] - 3.60) * 1.282, (p[2] * 1.282)]
    };
    let [hx, hy, hz] = hp;
    if part < 0.5 {
            // 0: Portrait Head + Neck — canonical head-space micro-pores, feathered hairline, directional brows & caruncle
            let n_tone = noise3([hx * 18.0, hy * 18.0, hz * 18.0]);
            let pore_hi = noise3([hx * 96.0, hy * 96.0, hz * 96.0]);
            let pore_fine = noise3([hx * 190.0, hy * 190.0, hz * 190.0]);
            let pore_fade = 1.0 / (1.0 + dist * 0.22);
            let lip_m = z[0].clamp(0.0, 1.0);
            let brow_raw = smoothstep_f32(0.12, 0.68, z[3]);

            // Directional angled eyebrow hairs flowing along arch tangent
            let brow_strand = if brow_raw > 0.04 {
                let sgn_x = if hx >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let b_u = hx * 175.0 - hy * 105.0 * sgn_x;
                let b_v = hy * 390.0;
                let bn1 = noise3([b_u, b_v, hz * 170.0]);
                let bn2 = noise3([b_u * 1.85 + 3.1, b_v * 1.65, hz * 280.0]);
                (0.58 + 0.42 * (bn1 * 0.62 + bn2 * 0.38)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let brow_m = (brow_raw * brow_strand).clamp(0.0, 1.0);

            // Feathered fine baby-hair hairline transition along canonical scalp border
            let wisp_m = if hy > 0.40 {
                let hr_xz = (hx * hx + hz * hz).sqrt().max(1e-4);
                let c_th = (hz / hr_xz).clamp(-1.0, 1.0);
                let s_th = (hx / hr_xz).clamp(-1.0, 1.0);
                let wp = 0.004 * (-(s_th / 0.16).powi(2)).exp() * smoothstep_f32(0.5, 0.95, c_th);
                let rc = 0.008 * (-((s_th.abs() - 0.46) * 3.0).powi(2)).exp() * smoothstep_f32(0.22, 0.88, c_th);
                let sb = 0.070 * (-((c_th - 0.26) * 3.6).powi(2)).exp() * smoothstep_f32(0.75, 0.98, s_th.abs());
                let hl_y = 0.654 - wp + rc - sb - 0.20 * smoothstep_f32(0.38, -0.65, c_th);
                let band = smoothstep_f32(hl_y - 0.042, hl_y + 0.036, hy);
                if band > 0.01 {
                    let wisp_n = noise3([hx * 220.0, hy * 58.0, hz * 220.0]);
                    (band * smoothstep_f32(0.28, 0.82, wisp_n + band * 0.36) * 0.64).clamp(0.0, 0.68)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let lip_crease = if lip_m > 0.04 {
                fast_sin(hx * 260.0 + pore_hi * 2.5) * 0.025 * lip_m
            } else {
                0.0
            };
            let fore_wrinkle = if hy > 0.46 && hy < 0.64 && hx.abs() < 0.30 && hz > 0.42 {
                let w_env = smoothstep_f32(0.30, 0.06, hx.abs())
                    * smoothstep_f32(0.46, 0.51, hy)
                    * smoothstep_f32(0.64, 0.58, hy);
                fast_sin(hy * 145.0 + (n_tone - 0.5) * 3.2) * 0.014 * w_env
            } else {
                0.0
            };
            let micro_b = ((pore_hi - 0.5) * 0.056 + (pore_fine - 0.5) * 0.034)
                * pore_fade
                * (1.0 - 0.72 * lip_m)
                * (1.0 - 0.70 * brow_raw);
            n = norm3([
                n[0] + micro_b + lip_crease,
                n[1] + micro_b * 0.65 + fore_wrinkle,
                n[2] - micro_b * 0.7,
            ]);

            let mottle = noise3([hx * 28.0, hy * 28.0, hz * 28.0]);
            let forehead_gold = smoothstep_f32(0.10, 0.52, hy) * smoothstep_f32(0.22, 0.60, hz);
            let periorbital = smoothstep_f32(0.30, 0.12, (hx.abs() - 0.155).abs())
                * smoothstep_f32(0.18, 0.27, hy)
                * smoothstep_f32(0.36, 0.27, hy)
                * smoothstep_f32(0.32, 0.52, hz)
                * 0.13;
            let mut base = [
                0.415 + 0.022 * (n_tone - 0.5) + 0.018 * (mottle - 0.5) + 0.022 * forehead_gold - 0.014 * (pore_fine - 0.5),
                0.232 + 0.014 * (n_tone - 0.5) + 0.010 * (mottle - 0.5) + 0.014 * forehead_gold - 0.010 * (pore_fine - 0.5),
                0.156 + 0.010 * (n_tone - 0.5) + 0.006 * (mottle - 0.5) - 0.008 * (pore_fine - 0.5),
            ];
            let freckle = smoothstep_f32(0.79, 0.94, pore_hi) * z[1].clamp(0.0, 1.0) * 0.12;
            base = mix3(base, [0.28, 0.14, 0.085], freckle);
            base = mul3(base, 1.0 - periorbital);

            // Inner tear-duct caruncle warmth
            let caruncle = if hz > 0.44 && hy > 0.244 && hy < 0.290 && hx.abs() > 0.082 && hx.abs() < 0.122 {
                smoothstep_f32(0.082, 0.102, hx.abs())
                    * smoothstep_f32(0.122, 0.102, hx.abs())
                    * smoothstep_f32(0.244, 0.266, hy)
                    * smoothstep_f32(0.290, 0.266, hy)
                    * 0.42
            } else {
                0.0
            };
            base = mix3(base, [0.56, 0.22, 0.18], caruncle);

            // Masculine directional beard/stubble follicles on jaw, chin & upper lip
            let jaw_zone = smoothstep_f32(-0.04, -0.34, hy)
                * smoothstep_f32(0.14, 0.44, hz)
                * (1.0 - lip_m);
            let stubble = if jaw_zone > 0.01 {
                let st_n = noise3([hx * 185.0, hy * 95.0, hz * 185.0]);
                let foll = smoothstep_f32(0.50, 0.86, st_n);
                (jaw_zone * (0.12 + 0.14 * foll)).clamp(0.0, 0.28)
            } else {
                0.0
            };
            base = mix3(base, [0.18, 0.145, 0.125], stubble);

            let blush = [0.46, 0.20, 0.15];
            let lip = [0.30, 0.132, 0.112];
            let brow_dark = [0.032, 0.020, 0.013];
            let c0 = mix3(base, blush, (z[1] * 0.18).clamp(0.0, 0.24));
            let c1 = mix3(c0, lip, (lip_m * 0.68).clamp(0.0, 0.76));
            let c2 = mix3(c1, brow_dark, wisp_m);
            alb = mix3(c2, brow_dark, brow_m * 0.88);

            let tzone = (1.0 - smoothstep_f32(0.0, 0.16, hx.abs()))
                * smoothstep_f32(-0.14, 0.44, hy)
                * smoothstep_f32(0.24, 0.62, hz);
            let lower_tear_glint = if hz > 0.46 && hy > 0.232 && hy < 0.256 && hx.abs() > 0.11 && hx.abs() < 0.30 {
                smoothstep_f32(0.232, 0.244, hy) * smoothstep_f32(0.256, 0.244, hy) * 0.20
            } else {
                0.0
            };
            let base_r = 0.69 - 0.14 * tzone + 0.04 * (pore_hi - 0.5);
            rough = (base_r * (1.0 - 0.10 * lip_m) + 0.88 * (brow_m + wisp_m * 0.5).clamp(0.0, 1.0)).clamp(0.48, 0.94);
            clearcoat = (0.09 * tzone * (1.0 - lip_m) * (1.0 - brow_m)).max(lower_tear_glint);
            sss = 0.60 * (1.0 - 0.92 * brow_m) * (1.0 - 0.22 * lip_m) * (1.0 - wisp_m * 0.7);
            ao = (z[2].clamp(0.18, 1.0).powf(1.28) * (1.0 - 0.30 * brow_m)).clamp(0.18, 1.0);
            mat_id = MaterialKind::SkinSss as u8;
        } else if part < 1.5 {
            // 1: Photoreal Cornea + Refractive Parallax Iris + Delicate Scleral Micro-Veins
            let ang = z[0] * PI;
            let iris_u = uv[0] + (v[0] * 0.015).clamp(-0.02, 0.02);
            if ang < 0.19 {
                alb = [0.004, 0.004, 0.007];
            } else if ang < 0.48 {
                let limbal = smoothstep_f32(0.36, 0.48, ang);
                let inner_gold = (1.0 - smoothstep_f32(0.19, 0.31, ang)) * 0.68;
                let fiber = 0.74 + 0.36 * (fast_sin(iris_u * 124.0) * 0.5 + 0.5)
                    + 0.16 * fast_cos(iris_u * 255.0 + ang * 20.0);
                let base_iris = mix3(
                    [0.046 * fiber, 0.105 * fiber, 0.152 * fiber],
                    [0.195 * fiber, 0.130 * fiber, 0.046 * fiber],
                    inner_gold,
                );
                alb = mix3(base_iris, [0.008, 0.018, 0.028], limbal * 0.92);
            } else {
                let corner_pink = smoothstep_f32(0.54, 0.88, ang);
                let vein_n = fast_sin(uv[0] * 48.0 + ang * 22.0).abs();
                let vein = smoothstep_f32(0.92, 0.99, vein_n) * smoothstep_f32(0.56, 0.84, ang) * 0.14;
                let scl_v = 0.93 + 0.07 * n[1].clamp(-1.0, 1.0);
                let s0 = mix3([0.64 * scl_v, 0.60 * scl_v, 0.56 * scl_v], [0.62, 0.42, 0.38], corner_pink * 0.34);
                alb = mix3(s0, [0.58, 0.24, 0.24], vein);
            }
            let lid_sh = 1.0 - smoothstep_f32(0.02, 0.66, n[1]) * 0.76;
            rough = 0.022;
            clearcoat = 1.0;
            mat_id = MaterialKind::CeramicHull as u8;
            ao = (0.94 * lid_sh).clamp(0.22, 1.0);
        } else if part < 2.5 {
            // 2: Layered 3D Swept Hair & Eyelashes — locked to canonical head coordinates
            let u_comb = uv[0] * 820.0 + hy * 64.0;
            let lock_v = 0.82 + 0.18 * noise3([hx * 20.0, hy * 12.0, hz * 20.0]);
            let strand_f = fast_sin(u_comb + noise3([hx * 26.0, hy * 18.0, hz * 26.0]) * 2.4);
            let micro_bump = strand_f * 0.024 + fast_sin(u_comb * 1.9) * 0.012;
            n = norm3([n[0] + micro_bump, n[1] + strand_f * 0.01, n[2] - micro_bump * 0.75]);
            let clump = (0.86 + 0.14 * strand_f) * lock_v;
            alb = [0.036 * clump, 0.022 * clump, 0.014 * clump];
            rough = 0.54;
            ao = z[2].clamp(0.22, 1.0).powf(1.24);
            hair_env_damp = 0.12;
            is_hair = true;
        } else {
            // 3: Anatomical Ears — velvety matte skin + realistic warm cartilage SSS
            alb = [0.45, 0.235, 0.16];
            rough = 0.64;
            sss = 0.85;
            ao = z[0].clamp(0.22, 1.0).powf(1.24);
            mat_id = MaterialKind::SkinSss as u8;
        }
    MeshMatEval {
        alb,
        rough,
        metal: 0.0,
        sss,
        clearcoat,
        ao,
        n,
        mat_id,
        is_foliage: false,
        is_hair,
        hair_env_damp,
    }
}

#[inline]
fn eval_mesh_material_body(
    p: [f32; 3],
    mut n: [f32; 3],
    uv: [f32; 2],
    z: [f32; 4],
    dist: f32,
) -> MeshMatEval {
    let alb: [f32; 3];
    let rough: f32;
    let mut metal = 0.0_f32;
    let mut sss = 0.0_f32;
    let mut clearcoat = 0.0_f32;
    let mut mat_id = 255u8;
    let g = z[1];
    let ao = z[0].clamp(0.18, 1.0).powf(1.32);
    if g < -0.5 {
        // Fingernails: rosy translucent nail bed + milky lunula + pale ivory tip
        let lun = ((1.0 - smoothstep_f32(0.06, 0.26, uv[1])) * z[3].clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let tip_f = smoothstep_f32(0.84, 0.96, uv[1]);
        let bed = mix3([0.49, 0.30, 0.24], [0.68, 0.61, 0.56], lun * 0.52);
        alb = mix3(bed, [0.74, 0.69, 0.62], tip_f * 0.82);
        rough = 0.22;
        clearcoat = 0.42;
        sss = 0.32;
    } else if g < 0.5 {
        // Hands & forearms: velvety pore-textured skin, dorsal vascular tone & knuckle warmth
        let pore = noise3([p[0] * 64.0, p[1] * 64.0, p[2] * 64.0]);
        let grain = noise3([p[0] * 112.0, p[1] * 112.0, p[2] * 112.0]);
        let pb = ((pore - 0.5) * 0.048 + (grain - 0.5) * 0.024) / (1.0 + dist * 0.18);
        n = norm3([n[0] + pb, n[1] + (grain - 0.5) * 0.02, n[2] - pb * 0.7]);
        let n_arm = noise3([p[0] * 12.0, p[1] * 12.0, p[2] * 12.0]);
        let mut hand_base = [
            0.415 + 0.022 * (n_arm - 0.5) + 0.012 * (pore - 0.5),
            0.232 + 0.012 * (n_arm - 0.5) + 0.008 * (pore - 0.5),
            0.156 + 0.008 * (n_arm - 0.5),
        ];
        let dorsum_w = smoothstep_f32(0.15, 0.75, n[1]);
        hand_base = mix3(hand_base, [0.36, 0.215, 0.165], dorsum_w * (n_arm - 0.5).max(0.0) * 0.35);
        let knk_warm = z[3].clamp(0.0, 0.65);
        alb = mix3(hand_base, [0.48, 0.21, 0.15], knk_warm * 0.48);
        rough = (0.60 + 0.05 * (grain - 0.5)).clamp(0.50, 0.74);
        sss = 0.58;
        mat_id = MaterialKind::SkinSss as u8;
    } else if g < 1.5 {
        // Indigo Chambray Overshirt: fine woven cotton twill yarn crosshatch (spot-free)
        let warp = fast_sin(uv[0] * 920.0 + uv[1] * 920.0);
        let weft = fast_cos(uv[0] * 920.0 - uv[1] * 460.0);
        let heather = noise3([p[0] * 18.0, p[1] * 18.0, p[2] * 18.0]);
        let weave_b = (warp * 0.55 + weft * 0.45) * 0.032;
        n = norm3([n[0] + weave_b, n[1] + weft * 0.014, n[2] - weave_b * 0.7]);
        let yarn = 0.92 + 0.08 * (warp * weft * 0.5 + 0.5) + 0.06 * (heather - 0.5);
        alb = [0.068 * yarn, 0.118 * yarn, 0.198 * yarn];
        rough = 0.90;
    } else if g < 2.5 {
        // Off-White Cotton Jersey Tee: ultra-fine soft cotton knit
        let rib = fast_sin(uv[0] * 2400.0);
        let knit = noise3([p[0] * 65.0, p[1] * 65.0, p[2] * 65.0]);
        let rib_b = rib * 0.012 + (knit - 0.5) * 0.02;
        n = norm3([n[0] + rib_b, n[1], n[2] - rib_b * 0.7]);
        let tone = 0.96 + 0.02 * rib + 0.03 * (knit - 0.5);
        alb = [0.50 * tone, 0.48 * tone, 0.44 * tone];
        rough = 0.92;
    } else if z[2] > 0.85 {
        // Brushed Antique Brass Buckle
        let brush = noise3([p[0] * 48.0, p[1] * 12.0, p[2] * 48.0]);
        alb = [0.68 + 0.06 * brush, 0.50 + 0.04 * brush, 0.21];
        rough = 0.24 + 0.08 * brush;
        metal = 0.92;
    } else if z[2] > 0.5 {
        // Oiled Grained Saddle Leather Belt
        let lgr = noise3([p[0] * 42.0, p[1] * 42.0, p[2] * 42.0]);
        let lb = (lgr - 0.5) * 0.09;
        n = norm3([n[0] + lb, n[1], n[2] - lb * 0.7]);
        alb = [0.055 * (0.85 + 0.3 * lgr), 0.028 * (0.85 + 0.3 * lgr), 0.014];
        rough = 0.44;
        clearcoat = 0.16;
    } else {
        // Dark Navy Collar Lining
        alb = [0.042, 0.068, 0.12];
        rough = 0.88;
    }
    MeshMatEval {
        alb,
        rough,
        metal,
        sss,
        clearcoat,
        ao,
        n,
        mat_id,
        is_foliage: false,
        is_hair: false,
        hair_env_damp: 1.0,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_mesh_material_scene(
    p: [f32; 3],
    mut n: [f32; 3],
    uv: [f32; 2],
    part: f32,
    z: [f32; 4],
    dist: f32,
    rp: &RenderParams,
) -> MeshMatEval {
    let alb: [f32; 3];
    let rough: f32;
    let mut metal = 0.0_f32;
    let mut sss = 0.0_f32;
    let mut clearcoat = 0.0_f32;
    let ao: f32;
    let mut mat_id = 255u8;
    let mut is_foliage = false;
    if part < 4.5 {
        // 4: Honed dark basalt gallery plinth
        let vein = noise3([p[0] * 2.2, p[1] * 2.2, p[2] * 2.2]);
        alb = mix3([0.052, 0.058, 0.072], [0.14, 0.15, 0.17], smoothstep_f32(0.58, 0.72, vein) * 0.45);
        rough = 0.34;
        clearcoat = 0.24;
        ao = 0.94;
    } else if part < 5.5 {
        // 5: Oral interior (teeth/mucosa)
        alb = [0.56, 0.48, 0.41];
        rough = 0.24;
        ao = 0.68;
    } else if part < 6.5 {
        return eval_mesh_material_body(p, n, uv, z, dist);
    } else if part < 14.0 {
        // 10..13: Song-Dynasty Jade-Sage Longquan Celadon, Hairline Craquelure, Edge-Break & Footring
        let unglazed = if part < 10.5 {
            smoothstep_f32(0.895, 0.858, p[1])
        } else {
            0.0
        };
        if unglazed > 0.5 {
            // Toasted iron-rich unglazed stoneware footring
            let clay_n = noise3([p[0] * 48.0, p[1] * 48.0, p[2] * 48.0]);
            let cb = (clay_n - 0.5) * 0.12;
            n = norm3([n[0] + cb, n[1], n[2] - cb * 0.7]);
            alb = [0.135 * (0.86 + 0.28 * clay_n), 0.088 * (0.86 + 0.28 * clay_n), 0.062];
            rough = 0.88;
        } else if z[1] > 0.32 {
            let brush = noise3([p[0] * 44.0, p[1] * 44.0, p[2] * 44.0]);
            alb = [0.76, 0.54 + 0.04 * brush, 0.19];
            rough = 0.18 + 0.08 * brush;
            metal = 0.94;
            clearcoat = 0.25;
        } else {
            let crack = if dist < 9.5 { ceramic_crackle_f32(p) } else { 0.0 };
            let crack_b = crack * 0.055;
            n = norm3([n[0] + crack_b, n[1], n[2] - crack_b * 0.7]);
            let pool = 0.88 + 0.20 * (1.0 - n[1].clamp(0.0, 1.0));
            let jade_base = [0.145 * pool, 0.215 * pool, 0.182 * pool];
            let edge_break = smoothstep_f32(0.62, 0.95, n[1]);
            let glazed = mix3(jade_base, [0.23, 0.245, 0.215], edge_break * 0.32);
            let cracked = mix3(glazed, [0.065, 0.055, 0.042], crack * 0.22);
            let dark = (1.0 - 0.82 * z[2].clamp(0.0, 1.0)).max(0.06);
            alb = mul3(cracked, dark);
            rough = 0.065;
            sss = 0.16;
            clearcoat = 0.98;
            mat_id = MaterialKind::CeramicHull as u8;
        }
        ao = (1.0 - z[3].clamp(0.0, 1.0) * 0.55).clamp(0.32, 1.0);
    } else if part < 20.5 {
        // 20: Rich Woodland Loam, Fallen Russet Oak Leaves, Velvet Moss & Weathered Granite Boulders
        let moss_w = z[0].clamp(0.0, 1.0);
        let rock_n = noise3([p[0] * 3.2, p[1] * 3.2, p[2] * 3.2]);
        let fine_n = noise3([p[0] * 14.0, p[1] * 14.0, p[2] * 14.0]);
        let gb = (fine_n - 0.5) * 0.14;
        n = norm3([n[0] + gb, n[1], n[2] - gb * 0.7]);
        let granite = mul3([0.155, 0.142, 0.132], 0.68 + 0.52 * rock_n);
        let loam = [0.052 + 0.024 * fine_n, 0.036 + 0.014 * fine_n, 0.020];
        let litter = smoothstep_f32(0.68, 0.86, fine_n) * (1.0 - moss_w * 0.45);
        let moss_cushion = [0.034 + 0.026 * rock_n, 0.102 + 0.038 * fine_n, 0.018];
        let forest_floor = mix3(loam, moss_cushion, (0.45 + 0.55 * rock_n).clamp(0.0, 1.0));
        let floor_with_litter = mix3(forest_floor, [0.115, 0.064, 0.024], litter * 0.48);
        alb = mix3(granite, floor_with_litter, moss_w);
        rough = 0.90;
        mat_id = MaterialKind::TerraceStone as u8;
        let shade_r = (p[0] * p[0] + p[2] * p[2]).sqrt();
        let dapple_dx = fast_sin(rp.time * 0.92) * 0.24;
        let dapple_dz = fast_cos(rp.time * 0.78) * 0.20;
        let dapple = 0.46 + 0.54 * noise3([(p[0] + dapple_dx) * 1.9, 0.5, (p[2] + dapple_dz) * 1.9]);
        let canopy_sh = mix3([1.0, 0.0, 0.0], [dapple, 0.0, 0.0], smoothstep_f32(5.2, 1.5, shade_r))[0];
        ao = (z[2] * canopy_sh).clamp(0.22, 1.0);
    } else if part < 21.5 {
        // 21: Deeply Fissured Weathered Oak Bark + Sage Lichen & Root Collar Moss
        let f1 = noise3([p[0] * 11.5, p[1] * 2.2, p[2] * 11.5]);
        let f2 = noise3([p[0] * 26.0, p[1] * 5.2, p[2] * 26.0]);
        let ridge = (1.0 - ((f1 - 0.5) * 2.2).abs()).clamp(0.0, 1.0).powi(2);
        let furrow = (1.0 - ridge) * 0.65 + (1.0 - f2) * 0.35;
        let bark_bump = ((f1 - 0.5) * 0.62 + (f2 - 0.5) * 0.32) / (1.0 + dist * 0.06);
        n = norm3([n[0] + bark_bump, n[1] + (f2 - 0.5) * 0.14, n[2] - bark_bump * 0.85]);

        let dark_crevice = [0.024, 0.017, 0.012];
        let weathered_ridge = [0.105, 0.078, 0.056];
        let mut bcol = mix3(dark_crevice, weathered_ridge, furrow * 0.92);
        // Subtle silver-grey oak outer plates & pale sage lichen spots
        let lichen = smoothstep_f32(0.76, 0.92, f1 * 0.6 + f2 * 0.4);
        bcol = mix3(bcol, [0.16, 0.175, 0.145], lichen * 0.42);
        // Root collar velvet moss climbing lower trunk (world y < 2.0)
        let moss_h = smoothstep_f32(2.05, 0.95, p[1]) * smoothstep_f32(0.15, 0.72, n[1].max(0.25));
        let moss_pat = moss_h * smoothstep_f32(0.32, 0.72, f2);
        bcol = mix3(bcol, [0.036, 0.095, 0.022], moss_pat * 0.78);
        alb = bcol;
        rough = 0.94;
        ao = (z[0] * (0.48 + 0.52 * furrow)).clamp(0.20, 1.0);
    } else if part < 22.5 {
        // 22: Hyper-Focal T-Spline Lobed Oak Leaves — realistic olive-emerald chlorophyll + crisp pinnate veins
        let u_blade = uv[0] * 2.0 - 1.0;
        let v_blade = uv[1];
        let midrib = (1.0 - smoothstep_f32(0.0, 0.095, hf_asinh_fast_f32(u_blade.abs() * 2.4))).clamp(0.0, 1.0);
        let v_pin = v_blade - 0.52 * u_blade.abs();
        let vein_wave = (fast_sin(v_pin * 34.0) * 0.5 + 0.5).powi(6);
        let lat_vein = vein_wave
            * (1.0 - u_blade.abs() * 0.65).max(0.0)
            * smoothstep_f32(0.06, 0.22, v_blade)
            * smoothstep_f32(0.96, 0.72, v_blade);
        let v_bump = (midrib * 0.16 + lat_vein * 0.10) * if u_blade >= 0.0 { 1.0 } else { -1.0 };
        n = norm3([n[0] + v_bump, n[1] + lat_vein * 0.08, n[2] - v_bump * 0.65]);

        let tier = z[0].clamp(0.0, 1.0);
        let seed_shift = (z[1] - 0.5) * 0.045;
        let deep = [0.012, 0.042, 0.009];
        let mid = [0.048 + seed_shift * 0.5, 0.128, 0.022];
        let sun = [0.118 + seed_shift, 0.212 + seed_shift * 0.4, 0.036];
        let mut lcol = if tier < 0.5 {
            mix3(deep, mid, tier * 2.0)
        } else {
            mix3(mid, sun, (tier - 0.5) * 2.0)
        };
        let v_weight = (midrib * 0.48 + lat_vein * 0.30).clamp(0.0, 0.60);
        lcol = mix3(lcol, [0.155, 0.245, 0.055], v_weight);
        alb = lcol;
        rough = 0.36;
        clearcoat = 0.24;
        sss = (0.76 + 0.45 * u_blade.abs() * z[3].clamp(0.0, 1.0)).clamp(0.5, 1.38);
        ao = z[2].clamp(0.20, 1.0);
        mat_id = MaterialKind::FoliageSss as u8;
        is_foliage = true;
    } else if part < 23.5 {
        // 23: Figured Dark Walnut & Ochre-Veined Travertine Stand with Soft Contact Shadow
        let contact_r = (p[0] * p[0] + p[2] * p[2]).sqrt();
        let contact_ao = smoothstep_f32(0.70, 1.18, contact_r).clamp(0.32, 1.0);
        if z[0] < 0.5 {
            let ring = 0.72 + 0.42 * noise3([p[0] * 4.5, p[1] * 14.0, p[2] * 4.5]);
            alb = [0.062 * ring, 0.030 * ring, 0.014 * ring];
            rough = 0.34;
            clearcoat = 0.35;
            mat_id = MaterialKind::WoodBark as u8;
        } else {
            let st = 0.85 + 0.28 * noise3([p[0] * 4.2, p[1] * 10.0, p[2] * 4.2]);
            alb = [0.32 * st, 0.28 * st, 0.23 * st];
            rough = 0.48;
            mat_id = MaterialKind::TerraceStone as u8;
        }
        ao = (z[2] * (0.45 + 0.55 * contact_ao)).clamp(0.28, 1.0);
    } else if part < 24.5 {
        // 24: Matching Jade-Sage Celadon Saucer, Teacup, Brushed Gold & Hot Brewed Oolong Tea
        if z[2] >= 0.5 {
            let r_meniscus = ((p[0] - 1.79).powi(2) + (p[2] - 1.12).powi(2)).sqrt() / 0.34;
            alb = mix3([0.11, 0.028, 0.004], [0.30, 0.105, 0.016], smoothstep_f32(0.42, 1.0, r_meniscus));
            rough = 0.03;
            clearcoat = 1.0;
            mat_id = MaterialKind::CeramicHull as u8;
            ao = 0.94;
        } else if z[1] > 0.4 {
            let brush = noise3([p[0] * 44.0, p[1] * 44.0, p[2] * 44.0]);
            alb = [0.76, 0.54 + 0.04 * brush, 0.19];
            rough = 0.20 + 0.08 * brush;
            metal = 0.94;
            ao = 0.94;
        } else {
            let crack = if dist < 9.5 { ceramic_crackle_f32(p) } else { 0.0 };
            let glazed = mix3([0.145, 0.215, 0.182], [0.065, 0.055, 0.042], crack * 0.34);
            alb = glazed;
            rough = 0.065;
            clearcoat = 0.98;
            mat_id = MaterialKind::CeramicHull as u8;
            ao = z[0].clamp(0.32, 1.0);
        }
    } else if part < 25.5 {
        // 25: Fluted Carved Limestone / Carrara Marble Gallery Pedestal Column
        let vein = noise3([p[0] * 3.1, p[1] * 2.4, p[2] * 3.1]);
        alb = mix3([0.38, 0.35, 0.31], [0.22, 0.20, 0.18], smoothstep_f32(0.56, 0.72, vein) * 0.48);
        rough = 0.38;
        clearcoat = 0.22;
        ao = z[0].clamp(0.30, 1.0);
    } else if part < 26.5 {
        // 26: Herringbone Amber Oak Parquet Studio Floor with Analytical Cast Shadow
        let gx = (p[0] * 1.9).floor();
        let gz = (p[2] * 1.9).floor();
        let fx = (p[0] * 1.9).fract().abs();
        let fz = (p[2] * 1.9).fract().abs();
        let seam = smoothstep_f32(0.0, 0.035, fx.min(1.0 - fx))
            * smoothstep_f32(0.0, 0.035, fz.min(1.0 - fz));
        let diag = ((gx as i32 + gz as i32) & 1) == 0;
        let grain_coord = if diag { p[0] * 24.0 } else { p[2] * 24.0 };
        let grain = 0.88 + 0.24 * noise3([grain_coord * 0.35, p[0] * 2.5, p[2] * 2.5]);
        let plank_var = 0.88 + 0.24 * ((gx * 12.9898 + gz * 78.233).sin().abs()).fract();
        let oak = mul3([0.24, 0.145, 0.068], grain * plank_var * (0.45 + 0.55 * seam));
        alb = oak;
        rough = 0.36;
        clearcoat = 0.24;
        mat_id = 255;
        // Analytical soft cast shadow from pedestal + bust onto oak floor
        let sh_t = 1.6_f32;
        let sh_x = p[0] + rp.sun_dir[0] * sh_t;
        let sh_z = p[2] + rp.sun_dir[2] * sh_t;
        let bust_sh = smoothstep_f32(0.75, 2.25, (sh_x * sh_x + sh_z * sh_z).sqrt());
        let ped_sh = smoothstep_f32(0.90, 1.65, (p[0] * p[0] + p[2] * p[2]).sqrt());
        ao = ((0.34 + 0.66 * bust_sh) * (0.38 + 0.62 * ped_sh)).clamp(0.24, 1.0);
    } else if part < 27.5 {
        // 27: Sunlit Venetian-Plaster Studio Alcove Wall & Stained Oak Baseboard
        if z[0] < 0.5 {
            let wash = 0.90 + 0.18 * noise3([p[0] * 1.4, p[1] * 1.4, p[2] * 1.4]);
            let pb = (wash - 0.99) * 0.22;
            n = norm3([n[0] + pb, n[1], n[2] - pb * 0.7]);
            alb = [0.42 * wash, 0.38 * wash, 0.33 * wash];
            rough = 0.78;
            mat_id = 255;
            ao = z[2].clamp(0.35, 1.0);
        } else {
            let grain = 0.85 + 0.25 * noise3([p[0] * 8.0, p[1] * 14.0, p[2] * 8.0]);
            alb = [0.135 * grain, 0.075 * grain, 0.032 * grain];
            rough = 0.42;
            clearcoat = 0.22;
            mat_id = 255;
            ao = z[2].clamp(0.35, 1.0);
        }
    } else if part < 28.5 {
        // 28: Hyper-Focal Meadow Grass Blades & Arching Woodland Fern Fronds
        let u_m = (uv[0] - 0.5).abs() * 2.0;
        let rib = 1.0 - smoothstep_f32(0.0, 0.22, u_m);
        n = norm3([n[0] + rib * 0.08, n[1], n[2] - rib * 0.08]);
        alb = mix3([0.025, 0.075, 0.015], [0.125, 0.255, 0.044], uv[1].clamp(0.0, 1.0));
        rough = 0.42;
        clearcoat = 0.22;
        sss = 0.78;
        ao = z[2].clamp(0.28, 1.0);
        mat_id = MaterialKind::FoliageSss as u8;
        is_foliage = true;
    } else if part < 29.5 {
        // 29: Hand-Planed Live-Edge Dark Walnut Teahouse Table with Soft Cast Shadow
        let grain = 0.78 + 0.36 * noise3([p[0] * 2.8, p[1] * 12.0, p[2] * 6.5]);
        alb = [0.105 * grain, 0.052 * grain, 0.024 * grain];
        rough = 0.36;
        clearcoat = 0.28;
        mat_id = 255;
        let caddy_sh = smoothstep_f32(0.40, 0.78, ((p[0] + 2.21).powi(2) + (p[2] - 1.03).powi(2)).sqrt());
        ao = (z[2] * (0.40 + 0.60 * caddy_sh)).clamp(0.26, 1.0);
    } else if part < 30.5 {
        // 30: Woven Bamboo Tea Runner Mat & Indigo Silk Edging with Contact Shadows
        if z[1] > 0.5 {
            let weave = 0.88 + 0.20 * fast_sin(p[0] * 105.0) * fast_cos(p[2] * 105.0);
            alb = [0.045 * weave, 0.068 * weave, 0.115 * weave];
            rough = 0.84;
            mat_id = MaterialKind::SilkCloth as u8;
        } else {
            let slat = 0.84 + 0.24 * fast_sin(p[0] * 92.0);
            let cord = 0.90 + 0.16 * fast_cos(p[2] * 18.0);
            alb = [0.36 * slat * cord, 0.255 * slat * cord, 0.125 * slat * cord];
            rough = 0.54;
            n = norm3([n[0] + fast_cos(p[0] * 92.0) * 0.08, n[1], n[2]]);
            mat_id = 255;
        }
        let r_pot = (p[0] * p[0] + p[2] * p[2]).sqrt();
        let pot_ao = smoothstep_f32(0.68, 1.24, r_pot);
        let cup_ao = smoothstep_f32(0.48, 0.86, ((p[0] - 1.79).powi(2) + (p[2] - 1.12).powi(2)).sqrt());
        let caddy_ao = smoothstep_f32(0.38, 0.72, ((p[0] + 2.21).powi(2) + (p[2] - 1.03).powi(2)).sqrt());
        ao = ((0.32 + 0.68 * pot_ao) * (0.36 + 0.64 * cup_ao) * (0.42 + 0.58 * caddy_ao)).clamp(0.24, 1.0);
    } else {
        // 31: Jade-Sage Celadon & 24k Gold Tea Caddy Canister OR Dark Cedar Teahouse Veranda Rail
        if z[2] > 0.5 {
            let ring = 0.82 + 0.28 * noise3([p[0] * 4.5, p[1] * 8.0, p[2] * 4.5]);
            alb = [0.115 * ring, 0.062 * ring, 0.028 * ring];
            rough = 0.48;
            clearcoat = 0.18;
            mat_id = 255;
            ao = z[0].clamp(0.35, 1.0);
        } else if z[1] > 0.4 {
            let brush = noise3([p[0] * 44.0, p[1] * 44.0, p[2] * 44.0]);
            alb = [0.76, 0.54 + 0.04 * brush, 0.19];
            rough = 0.20 + 0.08 * brush;
            metal = 0.94;
            ao = 0.94;
        } else {
            let crack = if dist < 9.5 { ceramic_crackle_f32(p) } else { 0.0 };
            alb = mix3([0.145, 0.215, 0.182], [0.065, 0.055, 0.042], crack * 0.34);
            rough = 0.065;
            clearcoat = 0.98;
            mat_id = MaterialKind::CeramicHull as u8;
            ao = z[0].clamp(0.34, 1.0);
        }
    }
    MeshMatEval {
        alb,
        rough,
        metal,
        sss,
        clearcoat,
        ao,
        n,
        mat_id,
        is_foliage,
        is_hair: false,
        hair_env_damp: 1.0,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn shade_hyperfocal_mesh_pixel(
    p: [f32; 3],
    geom_n: [f32; 3],
    uv: [f32; 2],
    part: f32,
    z: [f32; 4],
    cz: f32,
    cam: &CameraFrame,
    grid: &TileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
    head_ctx: Option<HeadShadingCtx>,
) -> [f32; 4] {
    let mut v = sub3(cam.eye, p);
    let dist = (dot3(v, v)).sqrt().max(1e-4);
    v = mul3(v, 1.0 / dist);
    let mut n = geom_n;
    if dot3(n, v) < 0.0 {
        n = mul3(n, -1.0);
    }
    let m_eval = if part < 3.5 {
        eval_mesh_material_head(p, n, uv, part, z, dist, v, head_ctx)
    } else {
        eval_mesh_material_scene(p, n, uv, part, z, dist, rp)
    };
    let n = m_eval.n;
    let alb = m_eval.alb;
    let rough = m_eval.rough;
    let metal = m_eval.metal;
    let sss = m_eval.sss;
    let clearcoat = m_eval.clearcoat;
    let ao = m_eval.ao;
    let mat_id = m_eval.mat_id;
    let is_foliage = m_eval.is_foliage;
    let is_hair = m_eval.is_hair;
    let hair_env_damp = m_eval.hair_env_damp;

    let (mn, malb, mrough, mmetal, mcoat) =
        apply_photoreal_material(mat_id, p, n, alb, rough, metal, dist);
    let clearcoat = clearcoat.max(mcoat);
    let r_aa = mrough.clamp(0.025, 0.96);

    let ndl_raw = dot3(mn, rp.sun_dir);
    let ndl = ndl_raw.max(0.0);
    let ndv = dot3(mn, v).max(0.001);
    let h = norm3(add3(v, rp.sun_dir));
    let ndh = dot3(mn, h).max(0.0);
    let vdh = dot3(v, h).clamp(0.0, 1.0);

    let a = r_aa * r_aa;
    let a2 = a * a;
    let den = (ndh * ndh) * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (PI * den * den).max(1e-5);
    let om = 1.0 - vdh;
    let om5 = om * om * om * om * om;
    let f0 = mix3([0.04, 0.04, 0.04], malb, mmetal);
    let fres = [
        f0[0] + (1.0 - f0[0]) * om5,
        f0[1] + (1.0 - f0[1]) * om5,
        f0[2] + (1.0 - f0[2]) * om5,
    ];
    let k_g = (r_aa + 1.0) * (r_aa + 1.0) * 0.125;
    let g = (ndv / (ndv * (1.0 - k_g) + k_g)) * (ndl / (ndl * (1.0 - k_g) + k_g));
    let spec_den = (4.0 * ndv * ndl).max(0.001);
    let mut spec = [
        (fres[0] * d_ggx * g / spec_den).min(4.2),
        (fres[1] * d_ggx * g / spec_den).min(4.2),
        (fres[2] * d_ggx * g / spec_den).min(4.2),
    ];
    if clearcoat > 0.02 {
        let cc_a2 = 0.042_f32.powi(4);
        let cc_den = (ndh * ndh) * (cc_a2 - 1.0) + 1.0;
        let cc_d = cc_a2 / (PI * cc_den * cc_den).max(1e-5);
        let cc_f = 0.04 + 0.96 * om5;
        let cc_val = (cc_d * cc_f * 0.28 * clearcoat).min(3.5);
        spec[0] += cc_val;
        spec[1] += cc_val;
        spec[2] += cc_val;
    }
    if is_hair || mat_id == MaterialKind::HairAniso as u8 {
        let up_h = if mn[1].abs() > 0.94 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let hair_t = norm3(cross3(mn, up_h));
        let (r_spec, trt_sheen) = hf_hair_marschner_lobe(dot3(hair_t, h), ndv, rp.ecc, rp.focus);
        spec[0] += r_spec * 0.042 + malb[0] * trt_sheen * 0.20;
        spec[1] += r_spec * 0.036 + malb[1] * trt_sheen * 0.14;
        spec[2] += r_spec * 0.030 + malb[2] * trt_sheen * 0.09;
    }

    let inv_pi = 1.0 / PI;
    let mut col = [
        (((1.0 - fres[0]) * (1.0 - mmetal) * malb[0] * inv_pi + spec[0]) * rp.sun_col[0] * ndl) * ao,
        (((1.0 - fres[1]) * (1.0 - mmetal) * malb[1] * inv_pi + spec[1]) * rp.sun_col[1] * ndl) * ao,
        (((1.0 - fres[2]) * (1.0 - mmetal) * malb[2] * inv_pi + spec[2]) * rp.sun_col[2] * ndl) * ao,
    ];

    // Hyper-Focal asinh-warped hemisphere IBL + physically-based window/studio reflections
    let foc = rp.focus.abs().max(0.20);
    let h_warp = (0.5 + 0.5 * hf_asinh_fast_f32(mn[1] * foc) * rp.inv_asinh_focus).clamp(0.0, 1.0);
    let gnd_col = mix3([0.14, 0.11, 0.08], mul3(rp.water_shallow, 0.26), 0.45);
    let sky_amb = mix3(rp.sky_horizon, rp.sky_zenith, (h_warp * 0.82).clamp(0.0, 1.0));
    let amb = mul3(mix3(gnd_col, sky_amb, smoothstep_f32(-0.15, 0.85, h_warp)), 0.48);
    let m_diff = 1.0 - 0.62 * mmetal;
    col[0] += malb[0] * amb[0] * m_diff * ao;
    col[1] += malb[1] * amb[1] * m_diff * ao;
    col[2] += malb[2] * amb[2] * m_diff * ao;
    let env_gloss = ((1.0 - r_aa) * (1.0 - r_aa) + clearcoat * 0.58).clamp(0.0, 1.35);
    if env_gloss > 0.06 {
        let refl_dir = sub3(mul3(mn, 2.0 * dot3(mn, v)), v);
        let env_refl = sample_studio_env_refl(refl_dir, rp);
        let om_v = 1.0 - ndv;
        let f_env = om_v * om_v * om_v * om_v * hair_env_damp * env_gloss;
        let cc_boost = 1.0 + clearcoat * 0.72;
        col[0] += (f0[0] + env_refl[0] * 0.42 * cc_boost) * f_env * ao;
        col[1] += (f0[1] + env_refl[1] * 0.42 * cc_boost) * f_env * ao;
        col[2] += (f0[2] + env_refl[2] * 0.42 * cc_boost) * f_env * ao;
    }

    // Skin Pre-Integrated Terminator + Botanical Leaf Margin SSS
    if sss > 0.01 {
        let wrap = ((ndl_raw + 0.48) / 1.48).max(0.0);
        let back_dot = dot3(v, mul3(add3(rp.sun_dir, mul3(mn, 0.35)), -1.0)).max(0.0);
        let back = back_dot * back_dot * back_dot;
        let term_band = fast_exp_neg_f32(((ndl_raw - 0.12) * 2.6).powi(2));
        let s_str = sss * (wrap * 0.22 + back * 0.54 + term_band * 0.18) * (0.45 + 0.55 * ao);
        let (sr, sg, sb) = if is_foliage { (0.95, 1.24, 0.48) } else { (1.36, 0.72, 0.50) };
        col[0] += malb[0] * rp.sun_col[0] * s_str * sr;
        col[1] += malb[1] * rp.sun_col[1] * s_str * sg;
        col[2] += malb[2] * rp.sun_col[2] * s_str * sb;
    }

    // Studio Gallery Point Lights (diffuse + physically roughness-gated crisp lantern highlight)
    let shine = (28.0 + 96.0 * (1.0 - r_aa) + clearcoat * 72.0).clamp(16.0, 180.0);
    let l_spec_gain = if clearcoat > 0.02 || mmetal > 0.05 || r_aa < 0.74 {
        (0.045 * (1.0 - r_aa * 0.85) + 0.24 * clearcoat + 0.30 * mmetal).max(0.0)
    } else {
        0.0
    };
    for lt in lanterns {
        let dl = sub3(lt.pos, p);
        let d2 = dot3(dl, dl);
        if d2 < lt.radius * lt.radius {
            let d = d2.sqrt().max(0.1);
            let ldir = mul3(dl, 1.0 / d);
            let w_f = 1.0 - d / lt.radius;
            let att = (w_f * w_f) * lt.intensity / (1.0 + 0.08 * d2);
            let l_ndl = (dot3(mn, ldir) + 0.22).max(0.0) / 1.22;
            let l_spec = if l_spec_gain > 0.0 {
                let lh = norm3(add3(v, ldir));
                let ndlh = dot3(mn, lh);
                if ndlh > 0.35 {
                    (ndlh.powf(shine) * l_spec_gain * dot3(mn, ldir).max(0.0)).min(3.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            col[0] += (malb[0] * l_ndl * (1.0 - 0.5 * mmetal) * 0.40 + lt.col[0] * l_spec) * lt.col[0] * att * ao;
            col[1] += (malb[1] * l_ndl * (1.0 - 0.5 * mmetal) * 0.40 + lt.col[1] * l_spec) * lt.col[1] * att * ao;
            col[2] += (malb[2] * l_ndl * (1.0 - 0.5 * mmetal) * 0.40 + lt.col[2] * l_spec) * lt.col[2] * att * ao;
        }
    }
    let _ = grid;

    let fog_dist = hf_clip_guard_f32(dist, NEAR_CLIP, FAR_VIEW_DIST, rp.focus);
    let (mist_t, aerial_t) = hf_aerial_perspective_fast_f32(
        fog_dist,
        p[1].max(0.0),
        rp.fog_density,
        rp.ecc,
        rp.focus,
        inv_asinh_far,
    );
    let aerial_col = mix3(rp.fog_col, rp.sky_zenith, 0.40);
    let fogged = mix3(mix3(col, aerial_col, aerial_t), rp.fog_col, mist_t);

    let f_len = 0.042_f32;
    let coc = ((cz.max(NEAR_CLIP) - rp.focal_dist) / cz.max(NEAR_CLIP))
        * (f_len * f_len / (rp.aperture_fstop * 0.036 * (rp.focal_dist - f_len).max(0.1)));
    let signed_coc = (coc * 95.0 * rp.dof_strength).clamp(-1.0, 1.0);
    [fogged[0], fogged[1], fogged[2], signed_coc]
}

pub(crate) fn rasterize_hf_mesh_gbuffer(
    ms: &mut MeshPassState,
    pool: &ParallelPool,
    cam: &CameraFrame,
    tiles_x: usize,
    tiles_y: usize,
    mesh: &HyperFocalMeshPass<'_>,
) {
    let w = cam.w;
    let h = cam.h;
    let wf = w as f32;
    let hf = h as f32;
    let v_count = mesh.verts.len() / 16;
    let num_tiles = tiles_x * tiles_y;
    ms.mesh_tile_full.resize(num_tiles, 0);
    ms.mesh_row_span.resize(h, [u16::MAX, 0]);
    if v_count == 0 || mesh.tris == 0 {
        ms.mesh_tile_full.fill(0);
        return;
    }
    ms.mesh_proj.resize(v_count, [0.0; 4]);
    ms.mesh_wp.resize(v_count, [0.0; 3]);
    ms.mesh_wn.resize(v_count, [0.0, 1.0, 0.0]);

    let fast_unrotated = mesh.yaw.abs() < 1e-6;
    let (sy, cy) = if fast_unrotated { (0.0, 1.0) } else { mesh.yaw.sin_cos() };
    let t_anim0 = Instant::now();
    let sc = mesh.scale;
    let off = mesh.offset;
    let verts = mesh.verts;
    let anim_mode = mesh.anim_mode;
    let anim_t = mesh.anim_time;
    let hover_loc = [
        (mesh.hover_pos[0] - off[0]) / sc.max(1e-5),
        (mesh.hover_pos[1] - off[1]) / sc.max(1e-5),
        (mesh.hover_pos[2] - off[2]) / sc.max(1e-5),
    ];
    let hover_vel = mesh.hover_vel;
    let hover_str = mesh.hover_strength.clamp(0.0, 2.5);
    let hover_rad2 = 3.2_f32 * 3.2_f32;
    let grass_rad2 = 2.6_f32 * 2.6_f32;

    // Precompute frame animation matrices & scalars ONCE before parallel vertex transform
    let m1_breath = 0.5 + 0.5 * fast_sin(anim_t * 1.45);
    let m1_head_yaw = 0.145 * fast_sin(anim_t * 0.65) + 0.032 * fast_sin(anim_t * 1.42);
    let m1_head_pitch = 0.052 * fast_sin(anim_t * 0.85 + 0.6) + 0.015 * m1_breath;
    let m1_head_roll = 0.030 * fast_sin(anim_t * 0.51 - 0.4);
    let m1_head_rot = hf_rot3_from_euler(m1_head_yaw, m1_head_pitch, m1_head_roll);
    let m1_breath_y = 0.018 * m1_breath;
    let m1_inv_asinh = 1.0 / hf_asinh_fast_f32(1.25).max(1e-4);
    if anim_mode == 1 && fast_unrotated {
        ms.head_anim_active = true;
        ms.head_inv_rot = hf_mat3_transpose(&m1_head_rot);
        ms.head_scale_inv = 1.0 / sc.max(1e-5);
        ms.head_offset = off;
        ms.head_breath_y = m1_breath_y;
    } else {
        ms.head_anim_active = false;
    }

    let m1_eye_yaw = 0.082 * fast_sin(anim_t * 1.15) + 0.032 * fast_sin(anim_t * 2.70);
    let (m1_sey, m1_cey) = m1_eye_yaw.sin_cos();
    let m1_bp = (anim_t * 0.36).fract();
    let m1_blink = smoothstep_f32(0.88, 0.945, m1_bp) * smoothstep_f32(1.0, 0.955, m1_bp);
    let m1_arm_y = fast_sin(anim_t * 1.45 - 0.35);
    let m1_arm_x = fast_cos(anim_t * 0.92 + 0.20);
    let m1_finger_flex = fast_sin(anim_t * 1.95 + 0.8);

    let m3_simmer_s = 0.5 + 0.5 * fast_sin(anim_t * 2.10);
    let m3_simmer = m3_simmer_s * m3_simmer_s;
    let m3_lid_dy = 0.008 + 0.018 * m3_simmer * (0.5 + 0.5 * fast_sin(anim_t * 14.5));
    let m3_lid_rx = 0.028 * m3_simmer * fast_sin(anim_t * 11.2);
    let m3_lid_rz = 0.022 * m3_simmer * fast_cos(anim_t * 13.4);

    let inv_sx = 1.0 / (cam.aspect * cam.tan_half_fov).max(1e-5);
    let inv_sy = 1.0 / cam.tan_half_fov.max(1e-5);

    let proj_ptr = SendSlicePtr::new(&mut ms.mesh_proj);
    let wp_ptr = SendSlicePtr::new(&mut ms.mesh_wp);
    let wn_ptr = SendSlicePtr::new(&mut ms.mesh_wn);
    pool.par_for(v_count, 512, |vs, ve| {
        for vi in vs..ve {
            let b = vi * 16;
            let mut vx = verts[b];
            let mut vy = verts[b + 1];
            let mut vz = verts[b + 2];
            let mut nx = verts[b + 3];
            let mut ny = verts[b + 4];
            let mut nz = verts[b + 5];

            if anim_mode == 1 {
                let part = verts[b + 11];
                if part > 5.5 && part < 6.5 {
                    // Torso chest breathing + subtle forearm/hand idle motion
                    let w_chest = smoothstep_f32(-3.15, -1.35, vy) * smoothstep_f32(-0.55, -1.05, vy);
                    vy += 0.022 * m1_breath * w_chest;
                    vz += 0.020 * m1_breath * w_chest * smoothstep_f32(0.0, 0.45, vz);
                    if vy < -1.95 && vz > 0.76 {
                        let w_arm = smoothstep_f32(0.76, 1.05, vz) * smoothstep_f32(-1.95, -2.25, vy);
                        let w_tip = smoothstep_f32(1.06, 1.48, vz);
                        let side_s = if vx >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                        vy += (0.058 * m1_arm_y + 0.025 * m1_finger_flex * w_tip) * w_arm;
                        vx += side_s * 0.028 * m1_arm_x * w_arm;
                        vz += 0.018 * m1_arm_y * w_arm;
                    }
                } else if part < 3.5 || (part > 4.5 && part < 5.5) {
                    // Eyes gaze saccade + periodic blink + precomputed-matrix neck-blended head expression
                    if part > 0.5 && part < 1.5 {
                        let ecx = if vx >= 0.0 { 0.205_f32 } else { -0.205_f32 };
                        let ex = vx - ecx;
                        let ez = vz - 0.436;
                        vx = ecx + ex * m1_cey + ez * m1_sey;
                        vz = 0.436 - ex * m1_sey + ez * m1_cey;
                        let rnx = nx * m1_cey + nz * m1_sey;
                        let rnz = -nx * m1_sey + nz * m1_cey;
                        nx = rnx;
                        nz = rnz;
                    } else if m1_blink > 0.01 {
                        if part < 0.5 && vz > 0.40 && vy > 0.258 && vy < 0.324 {
                            let ax = vx.abs();
                            if ax > 0.085 && ax < 0.328 {
                                let lid_w = smoothstep_f32(0.085, 0.145, ax)
                                    * smoothstep_f32(0.328, 0.285, ax)
                                    * smoothstep_f32(0.258, 0.278, vy)
                                    * smoothstep_f32(0.324, 0.295, vy);
                                vy -= 0.034 * m1_blink * lid_w;
                            }
                        } else if part > 1.5 && part < 2.5 && verts[b + 15] > 0.72 {
                            vy -= 0.034 * m1_blink;
                        }
                    }

                    if vy >= -0.38 {
                        let r = hf_mat3_mul_vec(&m1_head_rot, [vx, vy + 0.86, vz + 0.04]);
                        let nr = hf_mat3_mul_vec(&m1_head_rot, [nx, ny, nz]);
                        vx = r[0];
                        vy = -0.86 + r[1] + m1_breath_y;
                        vz = -0.04 + r[2];
                        nx = nr[0];
                        ny = nr[1];
                        nz = nr[2];
                    } else if vy > -0.92 {
                        let u_h = ((vy + 0.92) / 0.54).clamp(0.0, 1.0);
                        let w_head = hf_anim_focus_ease_f32(u_h, 1.25, m1_inv_asinh);
                        let rel = [vx, vy + 0.86, vz + 0.04];
                        let rot_r = hf_mat3_mul_vec(&m1_head_rot, rel);
                        let rot_n = hf_mat3_mul_vec(&m1_head_rot, [nx, ny, nz]);
                        vx = rel[0] + (rot_r[0] - rel[0]) * w_head;
                        vy = -0.86 + rel[1] + (rot_r[1] - rel[1]) * w_head + m1_breath_y;
                        vz = -0.04 + rel[2] + (rot_r[2] - rel[2]) * w_head;
                        nx = nx + (rot_n[0] - nx) * w_head;
                        ny = ny + (rot_n[1] - ny) * w_head;
                        nz = nz + (rot_n[2] - nz) * w_head;
                    }
                }
            } else if anim_mode == 2 {
                let part = verts[b + 11];
                if part > 20.5 && part < 22.5 {
                    // Hyper-focal cantilever wind sway + interactive cursor wind vortex
                    let h_w = ((vy - 1.55) / 3.90).clamp(0.0, 1.0);
                    if h_w > 1e-4 {
                        let gust = 0.68 + 0.32 * fast_sin(anim_t * 1.05 + vx * 0.24 + vz * 0.20);
                        let sway_k = hf_cantilever_sway_f32(h_w, gust, 1.25);
                        let mut sx = (0.21 * fast_sin(anim_t * 1.32 + vy * 0.32) + 0.08 * fast_sin(anim_t * 2.65 + vx * 0.78)) * sway_k;
                        let mut sz = 0.14 * fast_cos(anim_t * 1.06 + vz * 0.34) * sway_k;
                        let mut sy = -0.025 * (sx.abs() + sz.abs());
                        let mut h_imp = 0.0_f32;
                        if hover_str > 0.01 {
                            let dx = vx - hover_loc[0];
                            let dy = vy - hover_loc[1];
                            let dz = vz - hover_loc[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            h_imp = hf_impulse_falloff_f32(d2, hover_rad2, 1.35) * hover_str * (0.28 + 0.72 * h_w);
                            if h_imp > 1e-4 {
                                let inv_d = 1.0 / (d2.sqrt().max(0.25));
                                sx += (hover_vel[0] * 0.11 + dx * inv_d * 0.34) * h_imp;
                                sz += (hover_vel[2] * 0.11 + dz * inv_d * 0.34) * h_imp;
                                sy += (hover_vel[1] * 0.07 + 0.10) * h_imp;
                            }
                        }
                        let is_leaf = part > 21.5;
                        let v_leaf = if is_leaf { verts[b + 10] } else { 0.0 };
                        if is_leaf && v_leaf > 0.02 {
                            let phase = vx * 3.7 + vz * 4.3 + verts[b + 13] * 9.0;
                            let mut flut = 0.078 * v_leaf * fast_sin(anim_t * 5.2 + phase) * gust;
                            if h_imp > 1e-4 {
                                flut += 0.14 * h_imp * v_leaf * fast_sin(anim_t * 11.5 + phase);
                            }
                            vx += sx + nx * flut;
                            vy += sy + ny * flut;
                            vz += sz + nz * flut;
                            let nrm_d = norm3([nx + flut * 1.65, ny + flut * 0.95, nz - flut * 1.15]);
                            nx = nrm_d[0];
                            ny = nrm_d[1];
                            nz = nrm_d[2];
                        } else {
                            vx += sx;
                            vy += sy;
                            vz += sz;
                        }
                    }
                } else if part > 27.5 && part < 28.5 {
                    // Root-pinned rolling meadow breeze + cursor ripple parting grass & ferns
                    let vg = verts[b + 10];
                    if vg > 0.02 {
                        let bend = vg * vg;
                        let wave = 0.65 * fast_sin(anim_t * 2.7 - vx * 0.78 - vz * 0.56)
                            + 0.35 * fast_sin(anim_t * 4.4 + vx * 1.85 + vz * 1.45);
                        let gust = 0.72 + 0.28 * fast_sin(anim_t * 0.95 + vx * 0.35);
                        vx += 0.145 * bend * wave * gust;
                        vz += 0.095 * bend * wave * gust;
                        vy -= 0.028 * bend * wave * wave;
                        if hover_str > 0.01 {
                            let dx = vx - hover_loc[0];
                            let dz = vz - hover_loc[2];
                            let d2 = dx * dx + dz * dz;
                            let h_imp = hf_impulse_falloff_f32(d2, grass_rad2, 1.35) * hover_str * bend;
                            if h_imp > 1e-4 {
                                let inv_d = 1.0 / (d2.sqrt().max(0.20));
                                vx += dx * inv_d * 0.24 * h_imp;
                                vz += dz * inv_d * 0.24 * h_imp;
                                vy -= 0.05 * h_imp;
                            }
                        }
                    }
                }
            } else if anim_mode == 3 {
                let part = verts[b + 11];
                if part > 10.5 && part < 11.5 {
                    // Simmering celadon teapot lid rhythmic tremor & lift
                    let dy = vy - 0.08;
                    vx += -dy * m3_lid_rz;
                    vy += m3_lid_dy + vx * m3_lid_rz - vz * m3_lid_rx;
                    vz += dy * m3_lid_rx;
                    let nrm_r = norm3([nx - ny * m3_lid_rz, ny + nx * m3_lid_rz - nz * m3_lid_rx, nz + ny * m3_lid_rx]);
                    nx = nrm_r[0];
                    ny = nrm_r[1];
                    nz = nrm_r[2];
                } else if part > 23.5 && part < 24.5 && verts[b + 14] >= 0.5 {
                    // Hot amber tea capillary thermal ripples centered around [1.66, -1.11, 1.04]
                    let dx = vx - 1.66;
                    let dz = vz - 1.04;
                    let rad = (dx * dx + dz * dz).sqrt();
                    let damp = smoothstep_f32(0.32, 0.04, rad);
                    let (sr, cr) = (rad * 44.0 - anim_t * 5.4).sin_cos();
                    let cross_w = fast_cos(vx * 26.0 + vz * 22.0 + anim_t * 3.9);
                    vy += (0.005 * sr + 0.0028 * cross_w) * damp;
                    if rad > 1e-4 {
                        let tilt = 0.18 * cr * damp / rad;
                        let nrm_t = norm3([nx - dx * tilt, ny, nz - dz * tilt]);
                        nx = nrm_t[0];
                        ny = nrm_t[1];
                        nz = nrm_t[2];
                    }
                }
            }

            let (wp, wn) = if fast_unrotated {
                (
                    [vx * sc + off[0], vy * sc + off[1], vz * sc + off[2]],
                    [nx, ny, nz],
                )
            } else {
                let lx = vx * sc;
                let ly = vy * sc;
                let lz = vz * sc;
                (
                    [lx * cy + lz * sy + off[0], ly + off[1], -lx * sy + lz * cy + off[2]],
                    norm3([nx * cy + nz * sy, ny, -nx * sy + nz * cy]),
                )
            };

            let rel = sub3(wp, cam.eye);
            let cz = dot3(rel, cam.fwd);
            let iz = if cz > NEAR_CLIP { 1.0 / cz } else { 0.0 };
            let sx = (dot3(rel, cam.right) * iz * inv_sx * 0.5 + 0.5) * wf;
            let sy_p = (0.5 - dot3(rel, cam.up) * iz * inv_sy * 0.5) * hf;
            unsafe {
                wp_ptr.write(vi, wp);
                wn_ptr.write(vi, wn);
                proj_ptr.write(vi, [sx, sy_p, cz, iz]);
            }
        }
    });
    ms.last_mesh_anim_us = t_anim0.elapsed().as_secs_f32() * 1_000_000.0;
    rasterize_mesh_bands(ms, pool, w, h, wf, hf, tiles_x, tiles_y, mesh);
}

fn rasterize_mesh_bands(
    ms: &mut MeshPassState,
    pool: &ParallelPool,
    w: usize,
    h: usize,
    wf: f32,
    hf: f32,
    tiles_x: usize,
    tiles_y: usize,
    mesh: &HyperFocalMeshPass<'_>,
) {
    let num_bands = 48usize.min(h.max(1));
    ms.mesh_bands.resize_with(num_bands, Vec::new);
    for b in &mut ms.mesh_bands {
        b.clear();
    }
    let band_h = (h + num_bands - 1) / num_bands;
    let idx_slice = mesh.idx;
    let proj_ro = &ms.mesh_proj;
    for ti in 0..mesh.tris {
        let b3 = ti * 3;
        let p0 = proj_ro[idx_slice[b3] as usize];
        let p1 = proj_ro[idx_slice[b3 + 1] as usize];
        let p2 = proj_ro[idx_slice[b3 + 2] as usize];
        if p0[2] <= NEAR_CLIP || p1[2] <= NEAR_CLIP || p2[2] <= NEAR_CLIP {
            continue;
        }
        let min_x = p0[0].min(p1[0]).min(p2[0]);
        let max_x = p0[0].max(p1[0]).max(p2[0]);
        let min_y = p0[1].min(p1[1]).min(p2[1]);
        let max_y = p0[1].max(p1[1]).max(p2[1]);
        if max_x < 0.0 || min_x >= wf || max_y < 0.0 || min_y >= hf {
            continue;
        }
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() < 1e-4 {
            continue;
        }
        let iy0 = (min_y.floor() as isize).clamp(0, h as isize - 1) as usize;
        let iy1 = (max_y.ceil() as isize).clamp(0, h as isize - 1) as usize;
        let b0 = iy0 / band_h;
        let b1 = (iy1 / band_h).min(num_bands - 1);
        for bi in b0..=b1 {
            ms.mesh_bands[bi].push(ti as u32);
        }
    }

    let z_ptr = SendSlicePtr::new(&mut ms.mesh_zbuf);
    let tid_ptr = SendSlicePtr::new(&mut ms.mesh_tri_id);
    let bary_ptr = SendSlicePtr::new(&mut ms.mesh_bary);
    let span_ptr = SendSlicePtr::new(&mut ms.mesh_row_span);
    let bands_ro = &ms.mesh_bands;

    pool.par_for(num_bands, 1, |bs, be| {
        for bi in bs..be {
            let y0 = bi * band_h;
            let y1 = (y0 + band_h).min(h);
            if y0 >= y1 {
                continue;
            }
            for py in y0..y1 {
                let row = py * w;
                unsafe {
                    span_ptr.write(py, [u16::MAX, 0]);
                }
                for px in 0..w {
                    unsafe {
                        z_ptr.write(row + px, 0.0);
                        tid_ptr.write(row + px, u32::MAX);
                    }
                }
            }
            for &t_u32 in &bands_ro[bi] {
                let b3 = (t_u32 as usize) * 3;
                let i0 = idx_slice[b3] as usize;
                let i1 = idx_slice[b3 + 1] as usize;
                let i2 = idx_slice[b3 + 2] as usize;
                let q0 = proj_ro[i0];
                let q1 = proj_ro[i1];
                let q2 = proj_ro[i2];
                let (x0, y0f, iz0) = (q0[0], q0[1], q0[3]);
                let (x1, y1f, iz1) = (q1[0], q1[1], q1[3]);
                let (x2, y2f, iz2) = (q2[0], q2[1], q2[3]);
                let inv_a = 1.0 / ((x1 - x0) * (y2f - y0f) - (y1f - y0f) * (x2 - x0));
                let min_x = (x0.min(x1).min(x2).floor() as isize).max(0) as usize;
                let max_x = (x0.max(x1).max(x2).ceil() as isize).min(w as isize - 1);
                let min_y = (y0f.min(y1f).min(y2f).floor() as isize).max(y0 as isize) as usize;
                let max_y = (y0f.max(y1f).max(y2f).ceil() as isize).min(y1 as isize - 1);
                if (min_x as isize) > max_x || (min_y as isize) > max_y {
                    continue;
                }
                let max_xu = max_x as usize;
                let max_yu = max_y as usize;

                let dw0_dx = (y1f - y2f) * inv_a;
                let dw0_dy = (x2 - x1) * inv_a;
                let dw1_dx = (y2f - y0f) * inv_a;
                let dw1_dy = (x0 - x2) * inv_a;
                let diz_dx = dw0_dx * (iz0 - iz2) + dw1_dx * (iz1 - iz2);
                let diz_dy = dw0_dy * (iz0 - iz2) + dw1_dy * (iz1 - iz2);

                let pfx0 = min_x as f32 + 0.5;
                let pfy0 = min_y as f32 + 0.5;
                let mut row_w0 = ((x1 - pfx0) * (y2f - pfy0) - (y1f - pfy0) * (x2 - pfx0)) * inv_a;
                let mut row_w1 = ((x2 - pfx0) * (y0f - pfy0) - (y2f - pfy0) * (x0 - pfx0)) * inv_a;
                let mut row_iz = row_w0 * iz0 + row_w1 * iz1 + (1.0 - row_w0 - row_w1) * iz2;

                for py in min_y..=max_yu {
                    let row = py * w;
                    let mut w0 = row_w0;
                    let mut w1 = row_w1;
                    let mut iz = row_iz;
                    let mut entered = false;
                    let mut row_hit = false;
                    let mut hit_x0 = u16::MAX;
                    let mut hit_x1 = 0u16;
                    for px in min_x..=max_xu {
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                            entered = true;
                            let pidx = row + px;
                            let cur_iz = unsafe { *z_ptr.get_mut(pidx) };
                            if iz > cur_iz {
                                unsafe {
                                    z_ptr.write(pidx, iz);
                                    tid_ptr.write(pidx, t_u32);
                                    bary_ptr.write(pidx, [w0, w1]);
                                }
                                if !row_hit {
                                    hit_x0 = px as u16;
                                    row_hit = true;
                                }
                                hit_x1 = px as u16;
                            }
                        } else if entered {
                            break;
                        }
                        w0 += dw0_dx;
                        w1 += dw1_dx;
                        iz += diz_dx;
                    }
                    if row_hit {
                        unsafe {
                            let sp = span_ptr.get_mut(py);
                            if hit_x0 < sp[0] {
                                sp[0] = hit_x0;
                            }
                            if hit_x1 > sp[1] {
                                sp[1] = hit_x1;
                            }
                        }
                    }
                    row_w0 += dw0_dy;
                    row_w1 += dw1_dy;
                    row_iz += diz_dy;
                }
            }
        }
    });

    // Build 16x16 early-Z full-coverage tile mask so Pass 1B skips covered background raytracing
    let tid_ro = &ms.mesh_tri_id;
    let full_ptr = SendSlicePtr::new(&mut ms.mesh_tile_full);
    pool.par_for(tiles_y, 1, |ty0, ty1| {
        for ty in ty0..ty1 {
            let py0 = ty * TILE_SIZE;
            let py1 = (py0 + TILE_SIZE).min(h);
            for tx in 0..tiles_x {
                let px0 = tx * TILE_SIZE;
                let px1 = (px0 + TILE_SIZE).min(w);
                let mut all_cov = true;
                'tile_chk: for py in py0..py1 {
                    let row = py * w;
                    for px in px0..px1 {
                        if unsafe { *tid_ro.get_unchecked(row + px) } == u32::MAX {
                            all_cov = false;
                            break 'tile_chk;
                        }
                    }
                }
                unsafe {
                    full_ptr.write(ty * tiles_x + tx, if all_cov { 1 } else { 0 });
                }
            }
        }
    });
}

pub(crate) fn shade_hf_mesh_deferred(
    ms: &MeshPassState,
    hdr: &mut [[f32; 4]],
    hf_zbuf: &mut [f32],
    dof_band_active: &[AtomicBool],
    pool: &ParallelPool,
    cam: &CameraFrame,
    grid: &TileGrid,
    rp: &RenderParams,
    lanterns: &[LanternLight],
    inv_asinh_far: f32,
    mesh: &HyperFocalMeshPass<'_>,
) {
    let w = cam.w;
    let h = cam.h;
    if mesh.verts.is_empty() || mesh.tris == 0 {
        return;
    }
    let num_bands = 48usize.min(h.max(1));
    let band_h = (h + num_bands - 1) / num_bands;
    let z_ro = &ms.mesh_zbuf;
    let tid_ro = &ms.mesh_tri_id;
    let bary_ro = &ms.mesh_bary;
    let span_ro = &ms.mesh_row_span;
    let proj_ro = &ms.mesh_proj;
    let wp_ro = &ms.mesh_wp;
    let wn_ro = &ms.mesh_wn;
    let idx_slice = mesh.idx;
    let verts = mesh.verts;
    let hdr_ptr = SendSlicePtr::new(hdr);
    let z_unified_ptr = SendSlicePtr::new(hf_zbuf);
    let check_dof = rp.dof_strength >= 0.02;
    let dof_active = &dof_band_active;
    let bh = dof_active.len();

    let head_ctx = if ms.head_anim_active {
        Some(HeadShadingCtx {
            inv_rot: ms.head_inv_rot,
            off: ms.head_offset,
            scale_inv: ms.head_scale_inv,
            breath_y: ms.head_breath_y,
        })
    } else {
        None
    };
    pool.par_for(num_bands, 1, |bs, be| {
        for bi in bs..be {
            let y0 = bi * band_h;
            let y1 = (y0 + band_h).min(h);
            for py in y0..y1 {
                let sp = span_ro[py];
                if sp[0] > sp[1] {
                    continue;
                }
                let row = py * w;
                let mut row_dof = false;
                let xs = sp[0] as usize;
                let xe = (sp[1] as usize).min(w - 1);
                for px in xs..=xe {
                    let pidx = row + px;
                    let tid = unsafe { *tid_ro.get_unchecked(pidx) };
                    if tid == u32::MAX {
                        continue;
                    }
                    let b3 = (tid as usize) * 3;
                    let i0 = idx_slice[b3] as usize;
                    let i1 = idx_slice[b3 + 1] as usize;
                    let i2 = idx_slice[b3 + 2] as usize;
                    let bw = unsafe { *bary_ro.get_unchecked(pidx) };
                    let iz0 = proj_ro[i0][3];
                    let iz1 = proj_ro[i1][3];
                    let iz2 = proj_ro[i2][3];
                    let pw0 = (bw[0] * iz0).max(0.0);
                    let pw1 = (bw[1] * iz1).max(0.0);
                    let pw2 = ((1.0 - bw[0] - bw[1]) * iz2).max(0.0);
                    let pw_sum = (pw0 + pw1 + pw2).max(1e-7);
                    let a0 = pw0 / pw_sum;
                    let a1 = pw1 / pw_sum;
                    let a2 = pw2 / pw_sum;

                    let wp0 = wp_ro[i0];
                    let wp1 = wp_ro[i1];
                    let wp2 = wp_ro[i2];
                    let p = [
                        wp0[0] * a0 + wp1[0] * a1 + wp2[0] * a2,
                        wp0[1] * a0 + wp1[1] * a1 + wp2[1] * a2,
                        wp0[2] * a0 + wp1[2] * a1 + wp2[2] * a2,
                    ];
                    let wn0 = wn_ro[i0];
                    let wn1 = wn_ro[i1];
                    let wn2 = wn_ro[i2];
                    let n = norm3([
                        wn0[0] * a0 + wn1[0] * a1 + wn2[0] * a2,
                        wn0[1] * a0 + wn1[1] * a1 + wn2[1] * a2,
                        wn0[2] * a0 + wn1[2] * a1 + wn2[2] * a2,
                    ]);

                    let b0 = i0 * 16;
                    let b1 = i1 * 16;
                    let b2 = i2 * 16;
                    let uv = [
                        verts[b0 + 9] * a0 + verts[b1 + 9] * a1 + verts[b2 + 9] * a2,
                        verts[b0 + 10] * a0 + verts[b1 + 10] * a1 + verts[b2 + 10] * a2,
                    ];
                    let z = [
                        verts[b0 + 12] * a0 + verts[b1 + 12] * a1 + verts[b2 + 12] * a2,
                        verts[b0 + 13] * a0 + verts[b1 + 13] * a1 + verts[b2 + 13] * a2,
                        verts[b0 + 14] * a0 + verts[b1 + 14] * a1 + verts[b2 + 14] * a2,
                        verts[b0 + 15] * a0 + verts[b1 + 15] * a1 + verts[b2 + 15] * a2,
                    ];
                    let part = verts[b0 + 11];
                    let iz = unsafe { *z_ro.get_unchecked(pidx) };
                    let cz = 1.0 / iz.max(1e-6);
                    let rd = cam.ray_dir_px(px, py);
                    let cos_fwd = dot3(rd, cam.fwd).max(0.1);
                    let mesh_ray_t = (cz / cos_fwd).min(FAR_VIEW_DIST);
                    let cur_z = unsafe { *z_unified_ptr.get_mut(pidx) };
                    if mesh_ray_t >= cur_z {
                        continue;
                    }
                    let shaded = shade_hyperfocal_mesh_pixel(
                        p, n, uv, part, z, cz, cam, grid, rp, lanterns, inv_asinh_far, head_ctx,
                    );
                    if shaded[3].abs() >= 0.08 {
                        row_dof = true;
                    }
                    unsafe {
                        z_unified_ptr.write(pidx, mesh_ray_t);
                        hdr_ptr.write(pidx, shaded);
                    }
                }
                if check_dof && row_dof {
                    let by = (py >> 2).min(bh - 1);
                    dof_active[by].store(true, Ordering::Relaxed);
                }
            }
        }
    });
}

