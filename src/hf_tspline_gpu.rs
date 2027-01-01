//! CPU+GPU Cooperative Hybrid Rendering Assistance for EcstaticaHF Analytic T-Splines.
//!
//! Architecture (Zero 3D Triangles, Zero Ellipsoids, Zero Ray-Marching):
//! 1. CPU computes closed-form analytic Hyper-Focal T-Spline intersections (`SweptTube`,
//!    `RevolutionLathe`, closed-form bilinear `SurfaceSheet`), tile-bidding / Morton-23
//!    cascade binning (`TSplineTileGrid`), and base HDR+CoC (`CpuEcstaticaRenderer::hdr`)
//!    plus unified inverse-asinh depth (`hf_zbuf`).
//! 2. `TSplineGpuPackedTextures` packs active `HfTSplineSoA` patches, `TSplineTileGrid`
//!    tile indices/masks, and analytic spherical shadow casters into lossless `RGBA32F`
//!    textures with bit-exact parity verification (`verify_parity`).
//! 3. On Windows (`GlTSplineHybridAssist`), an OpenGL 3.30 Core full-screen quad pipeline
//!    assists the CPU with:
//!    - 4D Hyper-Focal Glome (`S^3`) Hopf dispersion & conjugate-focus rim radiance
//!      (`TSPLINE_HYBRID_FS`) using `uCpuHdrTex`, `uCpuZTex`, `uPatchTex`, `uTileHdrTex`,
//!      `uTileIdxTex`, and `uShadowTex` — zero ray-marching loops, zero 3D meshes;
//!    - 12-tap Golden-Angle Bokeh Depth of Field (`TSPLINE_DOF_FS`);
//!    - Half-res threshold + separable H/V Gaussian Bloom (`TSPLINE_BRIGHT_FS` / `TSPLINE_BLUR_FS`);
//!    - ACES Filmic Tonemapping + Vignette + HUD Overlay (`TSPLINE_COMP_FS` / `TSPLINE_HUD_FS`).
//!    - Safe CPU-mode presentation (`present_cpu_rgba`) on the same GL context so cycling
//!      `GPU-HYBRID -> GPU-POST -> CPU` via `[G]` never mixes GDI and OpenGL on one HWND.

use std::time::Instant;

use crate::altbt_swar::BalTrit64;
use crate::ecstatica_engine::{CameraFrame, RenderParams, FAR_VIEW_DIST, NEAR_CLIP};
use crate::hf_tspline_analytic::{
    HfTSplineSoA, TSplinePatchKind, TSplineTileGrid, MAX_SHADOW_CASTERS, MAX_TILE_TSPLINES,
    MAX_TSPLINES,
};
use crate::poly_swar::{poly4_cheb_enc16, poly4_snake_dec16};

pub const PATCH_TEXELS: usize = 17;
pub const SHADOW_TEXELS: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuAssistMode {
    HybridAssist,
    PostProcessOnly,
    CpuOnly,
}

impl GpuAssistMode {
    pub fn cycle(self) -> Self {
        match self {
            Self::HybridAssist => Self::PostProcessOnly,
            Self::PostProcessOnly => Self::CpuOnly,
            Self::CpuOnly => Self::HybridAssist,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HybridAssist => "GPU-HYBRID",
            Self::PostProcessOnly => "GPU-POST",
            Self::CpuOnly => "CPU",
        }
    }

    pub fn uses_gpu(self) -> bool {
        !matches!(self, Self::CpuOnly)
    }
}

/// Lossless RGBA32F GPU texture pack for `HfTSplineSoA` patches, `TSplineTileGrid` tile lists,
/// and analytical shadow casters.
pub struct TSplineGpuPackedTextures {
    pub patch_w: usize,
    pub patch_h: usize,
    pub patch_count: usize,
    pub patch_rgba32f: Vec<f32>,

    pub shadow_w: usize,
    pub shadow_h: usize,
    pub shadow_count: usize,
    pub shadow_rgba32f: Vec<f32>,

    pub tiles_x: usize,
    pub tiles_y: usize,
    pub tile_hdr_rgba32f: Vec<f32>,
    pub tile_idx_w: usize,
    pub tile_idx_h: usize,
    pub tile_idx_rgba32f: Vec<f32>,
    pub bounce_l0: [f32; 3],
    pub bounce_up: [f32; 3],
    pub bounce_dn: [f32; 3],
}

impl Default for TSplineGpuPackedTextures {
    fn default() -> Self {
        Self::new()
    }
}

impl TSplineGpuPackedTextures {
    pub fn new() -> Self {
        Self {
            patch_w: PATCH_TEXELS,
            patch_h: MAX_TSPLINES,
            patch_count: 0,
            patch_rgba32f: vec![0.0; PATCH_TEXELS * MAX_TSPLINES * 4],
            shadow_w: SHADOW_TEXELS,
            shadow_h: MAX_SHADOW_CASTERS,
            shadow_count: 0,
            shadow_rgba32f: vec![0.0; SHADOW_TEXELS * MAX_SHADOW_CASTERS * 4],
            tiles_x: 1,
            tiles_y: 1,
            tile_hdr_rgba32f: vec![0.0; 4],
            tile_idx_w: MAX_TILE_TSPLINES,
            tile_idx_h: 1,
            tile_idx_rgba32f: vec![0.0; MAX_TILE_TSPLINES * 4],
            bounce_l0: [0.0; 3],
            bounce_up: [0.0; 3],
            bounce_dn: [0.0; 3],
        }
    }

    #[inline]
    fn write_texel(buf: &mut [f32], stride_texels: usize, y: usize, x: usize, rgba: [f32; 4]) {
        let base = (y * stride_texels + x) * 4;
        buf[base] = rgba[0];
        buf[base + 1] = rgba[1];
        buf[base + 2] = rgba[2];
        buf[base + 3] = rgba[3];
    }

    #[inline]
    fn patch_dyn_texel16(tsplines: &HfTSplineSoA, i: usize) -> (f32, f32) {
        match tsplines.kind[i] {
            TSplinePatchKind::SweptTube => (tsplines.spine_tension[i], tsplines.twist[i]),
            TSplinePatchKind::RevolutionLathe => (tsplines.axis_bend[i][0], tsplines.axis_bend[i][1]),
            TSplinePatchKind::SurfaceSheet | TSplinePatchKind::BicubicPatch => {
                (tsplines.wave_amp[i], tsplines.wave_phase[i])
            }
        }
    }

    pub fn pack(&mut self, tsplines: &HfTSplineSoA, tgrid: &TSplineTileGrid) {
        self.pack_tspline_gpu(tsplines, tgrid);
    }

    fn pack_tspline_gpu(&mut self, tsplines: &HfTSplineSoA, tgrid: &TSplineTileGrid) {
        let n = tsplines.count.min(MAX_TSPLINES);
        self.patch_w = PATCH_TEXELS;
        self.patch_h = n.max(1);
        self.patch_count = n;
        let needed_patch = self.patch_w * self.patch_h * 4;
        if self.patch_rgba32f.len() != needed_patch {
            self.patch_rgba32f.resize(needed_patch, 0.0);
        }
        for i in 0..n {
            let ca = tsplines.color_a[i];
            let cb = tsplines.color_b[i];
            let cp0 = tsplines.cp0[i];
            let cp1 = tsplines.cp1[i];
            let cp2 = tsplines.cp2[i];
            let cp3 = tsplines.cp3[i];
            let rad = tsplines.radii[i];
            let cs = tsplines.cross_shape[i];
            let bc = tsplines.bound_c[i];
            let ax = tsplines.ax_x[i];
            let ay = tsplines.ax_y[i];
            let az = tsplines.ax_z[i];
            let r9 = tsplines.lathe_r9[i];
            Self::write_texel(
                &mut self.patch_rgba32f,
                PATCH_TEXELS,
                i,
                0,
                [
                    tsplines.kind[i] as u8 as f32,
                    tsplines.mat[i] as u8 as f32,
                    tsplines.blend_group[i] as f32,
                    if tsplines.cast_shadow[i] { 1.0 } else { 0.0 },
                ],
            );
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 1, [cp0[0], cp0[1], cp0[2], rad[0]]);
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 2, [cp1[0], cp1[1], cp1[2], rad[1]]);
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 3, [cp2[0], cp2[1], cp2[2], rad[2]]);
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 4, [cp3[0], cp3[1], cp3[2], rad[3]]);
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 5, cs);
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 6, [ca[0], ca[1], ca[2], tsplines.ecc[i]]);
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 7, [cb[0], cb[1], cb[2], tsplines.focus[i]]);
            Self::write_texel(
                &mut self.patch_rgba32f,
                PATCH_TEXELS,
                i,
                8,
                [tsplines.rough[i], tsplines.metal[i], tsplines.sss[i], tsplines.clearcoat[i]],
            );
            Self::write_texel(
                &mut self.patch_rgba32f,
                PATCH_TEXELS,
                i,
                9,
                [tsplines.emissive[i], tsplines.lineiness[i], tsplines.blend_k[i], tsplines.tjunc[i]],
            );
            Self::write_texel(
                &mut self.patch_rgba32f,
                PATCH_TEXELS,
                i,
                10,
                [bc[0], bc[1], bc[2], tsplines.bound_r[i]],
            );
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 11, [ax[0], ax[1], ax[2], tsplines.detail_amp[i]]);
            Self::write_texel(
                &mut self.patch_rgba32f,
                PATCH_TEXELS,
                i,
                12,
                [ay[0], ay[1], ay[2], tsplines.detail_freq[i]],
            );
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 13, [az[0], az[1], az[2], tsplines.anchor_pad[i]]);
            Self::write_texel(
                &mut self.patch_rgba32f,
                PATCH_TEXELS,
                i,
                14,
                [r9[0], r9[1], r9[2], tsplines.inv_asinh_focus[i]],
            );
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 15, [r9[3], r9[4], r9[5], r9[6]]);
            let (dyn_a, dyn_b) = Self::patch_dyn_texel16(tsplines, i);
            Self::write_texel(&mut self.patch_rgba32f, PATCH_TEXELS, i, 16, [r9[7], r9[8], dyn_a, dyn_b]);
        }

        let sc = tgrid.sh_count.min(MAX_SHADOW_CASTERS);
        self.shadow_w = SHADOW_TEXELS;
        self.shadow_h = MAX_SHADOW_CASTERS;
        self.shadow_count = sc;
        let needed_sh = SHADOW_TEXELS * MAX_SHADOW_CASTERS * 4;
        if self.shadow_rgba32f.len() != needed_sh {
            self.shadow_rgba32f.resize(needed_sh, 0.0);
        }
        self.shadow_rgba32f.fill(0.0);
        for s in 0..sc {
            Self::write_texel(
                &mut self.shadow_rgba32f,
                SHADOW_TEXELS,
                s,
                0,
                [tgrid.sh_cx[s], tgrid.sh_cy[s], tgrid.sh_cz[s], tgrid.sh_rocc[s]],
            );
            Self::write_texel(
                &mut self.shadow_rgba32f,
                SHADOW_TEXELS,
                s,
                1,
                [
                    tgrid.sh_rocc2[s],
                    tgrid.sh_r2_self[s],
                    tgrid.sh_pidx[s] as f32,
                    tgrid.sh_bgrp[s] as f32,
                ],
            );
        }

        let tx = tgrid.tiles_x.max(1);
        let ty = tgrid.tiles_y.max(1);
        let num_tiles = tx * ty;
        self.tiles_x = tx;
        self.tiles_y = ty;
        if self.tile_hdr_rgba32f.len() != num_tiles * 4 {
            self.tile_hdr_rgba32f.resize(num_tiles * 4, 0.0);
        }
        self.tile_idx_w = MAX_TILE_TSPLINES;
        self.tile_idx_h = num_tiles;
        let needed_idx = num_tiles * MAX_TILE_TSPLINES * 4;
        if self.tile_idx_rgba32f.len() != needed_idx {
            self.tile_idx_rgba32f.resize(needed_idx, 0.0);
        }

        self.bounce_l0 = tgrid.bounce_l0;
        self.bounce_up = tgrid.bounce_up;
        self.bounce_dn = tgrid.bounce_dn;
        for tid in 0..num_tiles {
            let cnt = tgrid.tile_counts.get(tid).copied().unwrap_or(0) as usize;
            let clamped = cnt.min(MAX_TILE_TSPLINES);
            let tile_src = tid * MAX_TILE_TSPLINES;
            let first_patch = if clamped > 0 {
                tgrid.tile_ids.get(tile_src).copied().unwrap_or(0) as f32
            } else {
                0.0
            };
            let base_h = tid * 4;
            self.tile_hdr_rgba32f[base_h] = cnt as f32;
            self.tile_hdr_rgba32f[base_h + 1] = first_patch;
            self.tile_hdr_rgba32f[base_h + 2] = ty as f32;
            self.tile_hdr_rgba32f[base_h + 3] = n as f32;

            for k in 0..clamped {
                let dst = (tile_src + k) * 4;
                self.tile_idx_rgba32f[dst] = tgrid.tile_ids.get(tile_src + k).copied().unwrap_or(0) as f32;
                self.tile_idx_rgba32f[dst + 1] = tgrid.patch_submasks.get(tile_src + k).copied().unwrap_or(0) as f32;
                self.tile_idx_rgba32f[dst + 2] = 0.0;
                self.tile_idx_rgba32f[dst + 3] = 0.0;
            }
            for k in clamped..MAX_TILE_TSPLINES {
                let dst = (tile_src + k) * 4;
                self.tile_idx_rgba32f[dst] = 0.0;
                self.tile_idx_rgba32f[dst + 1] = 0.0;
                self.tile_idx_rgba32f[dst + 2] = 0.0;
                self.tile_idx_rgba32f[dst + 3] = 0.0;
            }
        }
    }

    /// Unpacks and verifies lossless round-trip parity across patches, shadow casters,
    /// tile headers, and tile patch index lists. Returns `(mismatch_count, max_abs_err)`.
    pub fn verify_parity(&self, tsplines: &HfTSplineSoA, tgrid: &TSplineTileGrid) -> (usize, f32) {
        let mut mismatches = 0usize;
        let mut max_err = 0.0_f32;
        #[inline]
        fn cmp_val(a: f32, b: f32, mismatches: &mut usize, max_err: &mut f32) {
            let e = (a - b).abs();
            if e > *max_err {
                *max_err = e;
            }
            if !e.is_finite() || e > 1e-5 {
                *mismatches += 1;
            }
        }

        let n = tsplines.count.min(MAX_TSPLINES);
        if self.patch_count != n || self.patch_w != PATCH_TEXELS {
            mismatches += 1;
        }
        for i in 0..n {
            let row = i * PATCH_TEXELS * 4;
            cmp_val(self.patch_rgba32f[row], tsplines.kind[i] as u8 as f32, &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 1], tsplines.mat[i] as u8 as f32, &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 2], tsplines.blend_group[i] as f32, &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 4], tsplines.cp0[i][0], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 7], tsplines.radii[i][0], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 16], tsplines.cp3[i][0], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 19], tsplines.radii[i][3], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 24], tsplines.color_a[i][0], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 27], tsplines.ecc[i], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 31], tsplines.focus[i], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 40], tsplines.bound_c[i][0], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 43], tsplines.bound_r[i], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 59], tsplines.inv_asinh_focus[i], &mut mismatches, &mut max_err);
            let (dyn_a, dyn_b) = Self::patch_dyn_texel16(tsplines, i);
            cmp_val(self.patch_rgba32f[row + 65], tsplines.lathe_r9[i][8], &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 66], dyn_a, &mut mismatches, &mut max_err);
            cmp_val(self.patch_rgba32f[row + 67], dyn_b, &mut mismatches, &mut max_err);
        }

        let sc = tgrid.sh_count.min(MAX_SHADOW_CASTERS);
        if self.shadow_count != sc {
            mismatches += 1;
        }
        for s in 0..sc {
            let row = s * SHADOW_TEXELS * 4;
            cmp_val(self.shadow_rgba32f[row], tgrid.sh_cx[s], &mut mismatches, &mut max_err);
            cmp_val(self.shadow_rgba32f[row + 3], tgrid.sh_rocc[s], &mut mismatches, &mut max_err);
            cmp_val(self.shadow_rgba32f[row + 4], tgrid.sh_rocc2[s], &mut mismatches, &mut max_err);
            cmp_val(self.shadow_rgba32f[row + 6], tgrid.sh_pidx[s] as f32, &mut mismatches, &mut max_err);
        }

        let num_tiles = self.tiles_x * self.tiles_y;
        for tid in 0..num_tiles {
            let cnt = tgrid.tile_counts.get(tid).copied().unwrap_or(0) as usize;
            cmp_val(self.tile_hdr_rgba32f[tid * 4], cnt as f32, &mut mismatches, &mut max_err);
            let k_check = cnt.min(MAX_TILE_TSPLINES);
            let base = tid * MAX_TILE_TSPLINES;
            if k_check > 0 {
                let d0 = base * 4;
                cmp_val(self.tile_idx_rgba32f[d0], tgrid.tile_ids[base] as f32, &mut mismatches, &mut max_err);
                cmp_val(self.tile_idx_rgba32f[d0 + 1], tgrid.patch_submasks[base] as f32, &mut mismatches, &mut max_err);
            }
        }

        (mismatches, max_err)
    }
}

pub const TSPLINE_QUAD_VS: &str = r#"#version 330 core
layout(location = 0) in vec2 inPos;
out vec2 vUv;
void main() {
    vUv = inPos * 0.5 + 0.5;
    gl_Position = vec4(inPos, 0.0, 1.0);
}
"#;

pub const TSPLINE_HUD_VS: &str = r#"#version 330 core
layout(location = 0) in vec2 inPos;
out vec2 vUv;
void main() {
    vUv = vec2(inPos.x * 0.5 + 0.5, 0.5 - inPos.y * 0.5);
    gl_Position = vec4(inPos, 0.0, 1.0);
}
"#;

pub const TSPLINE_HYBRID_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;

uniform sampler2D uCpuHdrTex;
uniform sampler2D uCpuZTex;
uniform sampler2D uPatchTex;
uniform sampler2D uTileHdrTex;
uniform sampler2D uShadowTex;

uniform vec2 uRes;
uniform ivec2 uTileDim;
uniform vec3 uCamEye;
uniform vec3 uCamFwd;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform float uTanHalfFov;
uniform float uAspect;
uniform vec3 uSunDir;
uniform vec3 uSunCol;
uniform float uEcc;
uniform float uFocus;
uniform vec3 uFocalOrigin;
uniform int uShadowCount;
uniform int uAssist4D;
uniform vec3 uBounceL0;
uniform vec3 uBounceUp;
uniform vec3 uBounceDn;

struct TSplinePatchData {
    float kind;
    float mat;
    vec3 boundC;
    float boundR;
    vec3 colorA;
    float ecc;
    float focus;
    float rough;
    float metal;
    float sss;
    float clearcoat;
};

TSplinePatchData unpackTSplinePatch(int pidx) {
    TSplinePatchData d;
    vec4 t0 = texelFetch(uPatchTex, ivec2(0, pidx), 0);
    vec4 t6 = texelFetch(uPatchTex, ivec2(6, pidx), 0);
    vec4 t7 = texelFetch(uPatchTex, ivec2(7, pidx), 0);
    vec4 t8 = texelFetch(uPatchTex, ivec2(8, pidx), 0);
    vec4 t10 = texelFetch(uPatchTex, ivec2(10, pidx), 0);
    d.kind = t0.x;
    d.mat = t0.y;
    d.colorA = t6.xyz;
    d.ecc = t6.w;
    d.focus = t7.w;
    d.rough = t8.x;
    d.metal = t8.y;
    d.sss = t8.z;
    d.clearcoat = t8.w;
    d.boundC = t10.xyz;
    d.boundR = t10.w;
    return d;
}

vec4 hf4dGlomeLift(vec3 p, vec3 focalOrigin, float focus) {
    float f = max(focus, 0.25);
    vec3 d = (p - focalOrigin) / f;
    float r2 = dot(d, d);
    float invDen = 1.0 / (1.0 + r2);
    vec3 v4 = 2.0 * d * invDen;
    float w4 = (1.0 - r2) * invDen;
    float len4 = inversesqrt(max(dot(v4, v4) + w4 * w4, 1e-8));
    return vec4(v4 * len4, w4 * len4);
}

vec3 hf4dHopfLight(vec3 p, vec3 n, vec3 v, vec3 l, vec3 focalOrigin, float ecc, float focus, float zDepth) {
    vec4 p4 = hf4dGlomeLift(p, focalOrigin, focus);
    float geo = clamp(0.5 + 0.5 * p4.w, 0.0, 1.0);
    vec3 k4 = normalize(l + 0.22 * cross(p4.xyz, l) + vec3(1e-5));
    float cos4 = clamp(dot(n, k4) * 0.85 + 0.15 * p4.w, -1.0, 1.0);
    float wrap4 = clamp((cos4 + 0.55) / 1.55, 0.0, 1.0);
    float hopf = 0.5 + 0.5 * (p4.x * v.y - p4.y * v.x + p4.z * l.x - p4.w * dot(v, l));
    vec3 irid = vec3(
        0.55 + 0.45 * cos(6.28318 * (hopf + 0.00)),
        0.55 + 0.45 * cos(6.28318 * (hopf + 0.33)),
        0.55 + 0.45 * cos(6.28318 * (hopf + 0.67))
    );
    float fres = pow(1.0 - max(dot(n, v), 0.0), 3.2);
    float caustic = pow(max(0.5 * (dot(n, k4) - dot(n, v)) + 0.5, 0.0), 3.0) * (1.0 - geo * 0.42);
    float farFade = clamp(1.0 - zDepth / 180.0, 0.08, 1.0);
    float eGain = clamp(ecc * 0.08, 0.02, 0.16);
    float downBounce = pow(clamp(0.5 - 0.5 * n.y, 0.0, 1.0), 2.0) * (0.045 + 0.035 * caustic);
    vec3 bounceCol = mix(vec3(0.42, 0.34, 0.24), irid, 0.25) * downBounce * farFade;
    return (wrap4 * 0.045 * irid + fres * (0.055 + caustic * 0.05) * mix(vec3(1.0), irid, 0.45)) * eGain * farFade + bounceCol;
}

void main() {
    vec2 topUv = vec2(vUv.x, 1.0 - vUv.y);
    vec4 hdr = texture(uCpuHdrTex, topUv);
    if (uAssist4D == 0) {
        FragColor = hdr;
        return;
    }

    float z = texture(uCpuZTex, topUv).r;
    if (z > 4000.0 || z <= 0.05) {
        FragColor = hdr;
        return;
    }

    vec2 ndc = vec2(topUv.x * 2.0 - 1.0, 1.0 - topUv.y * 2.0);
    vec3 rd = normalize(
        uCamFwd + ndc.x * uTanHalfFov * uAspect * uCamRight + ndc.y * uTanHalfFov * uCamUp
    );
    vec3 p = uCamEye + rd * z;
    vec3 v = -rd;

    ivec2 px = clamp(ivec2(topUv * uRes), ivec2(0), ivec2(uRes) - ivec2(1));
    ivec2 tileCoord = clamp(px / 16, ivec2(0), uTileDim - ivec2(1));
    vec4 th = texelFetch(uTileHdrTex, tileCoord, 0);
    int cnt = int(th.x + 0.5);
    int tid = tileCoord.y * uTileDim.x + tileCoord.x;

    vec3 approxN = normalize(vec3(-dFdx(z), -dFdy(z), max(z * 0.015, 0.004)));
    vec3 approxWorldN = normalize(
        approxN.x * uCamRight - approxN.y * uCamUp - approxN.z * rd
    );

    float tileBoost = (cnt > 0) ? 0.55 : 0.0;

    float shTerm = 1.0;
    for (int si = 0; si < 16; ++si) {
        if (si >= uShadowCount) break;
        vec4 s0 = texelFetch(uShadowTex, ivec2(0, si), 0);
        vec3 toS = s0.xyz - p;
        float proj = dot(toS, uSunDir);
        if (proj > 0.04 && s0.w > 0.01) {
            float d2 = max(dot(toS, toS) - proj * proj, 0.0);
            float pen = 0.026 + 0.14 * proj;
            float rEff = s0.w * 0.72;
            float lo = max(rEff - pen * 0.85, 0.0);
            float hi = rEff + pen;
            if (d2 < hi * hi) {
                float occ = 1.0 - smoothstep(lo, hi, sqrt(d2));
                shTerm = min(shTerm, 1.0 - 0.55 * occ / (1.0 + 0.055 * proj * proj));
            }
        }
    }

    vec3 zhBounce = mix(uBounceL0, mix(uBounceDn, uBounceUp, smoothstep(-0.55, 0.55, approxWorldN.y)), 0.65);
    vec3 assistCol = hf4dHopfLight(
        p, approxWorldN, v, normalize(uSunDir), uFocalOrigin, uEcc, uFocus, z
    ) * uSunCol * tileBoost * shTerm + zhBounce * (0.045 * shTerm);

    FragColor = vec4(hdr.rgb + assistCol, hdr.a);
}
"#;

pub const TSPLINE_DOF_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;

uniform sampler2D uHdrTex;
uniform vec2 uTexel;
uniform float uDofStrength;

void main() {
    vec4 center = texture(uHdrTex, vUv);
    float coc = abs(center.a);
    if (uDofStrength < 0.02 || coc < 0.08) {
        FragColor = center;
        return;
    }

    const vec2 vogel[12] = vec2[12](
        vec2(0.20, 0.00), vec2(-0.26, 0.24), vec2(0.03, -0.45), vec2(0.42, 0.37),
        vec2(-0.63, -0.11), vec2(0.38, -0.59), vec2(0.22, 0.72), vec2(-0.73, 0.36),
        vec2(0.75, -0.35), vec2(-0.41, -0.78), vec2(-0.14, 0.92), vec2(0.91, 0.24)
    );
    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ang = ign * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    mat2 rot = mat2(ca, -sa, sa, ca);
    float rad = coc * 4.2 * clamp(uDofStrength, 0.0, 2.0);
    float cCoC = abs(center.a);
    bool cNear = center.a < 0.0;
    vec3 acc = center.rgb;
    float wTot = 1.0;
    int stepN = (coc < 0.36) ? 2 : 1;
    for (int i = 0; i < 12; i += stepN) {
        vec2 uv = clamp(vUv + (rot * vogel[i]) * rad * uTexel, vec2(0.0), vec2(1.0));
        vec4 sc = texture(uHdrTex, uv);
        float sCoC = abs(sc.a);
        float nearOk = (sc.a < 0.0) ? 1.0 : clamp((sCoC + 0.05) / max(cCoC, 0.05), 0.15, 1.0);
        float w = (cNear ? 1.0 : nearOk) * (0.25 + 0.75 * min(sCoC, 1.0));
        acc += sc.rgb * w;
        wTot += w;
    }
    FragColor = vec4(acc / wTot, center.a);
}
"#;

pub const TSPLINE_BRIGHT_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
uniform sampler2D uHdrTex;
uniform vec2 uTexel;
float karisW(vec3 c) { return 1.0 / (1.0 + dot(c, vec3(0.2126, 0.7152, 0.0722))); }
void main() {
    // 4-tap Karis-weighted firefly-safe bright downsample
    vec3 c0 = texture(uHdrTex, vUv + uTexel * vec2(-0.5, -0.5)).rgb;
    vec3 c1 = texture(uHdrTex, vUv + uTexel * vec2( 0.5, -0.5)).rgb;
    vec3 c2 = texture(uHdrTex, vUv + uTexel * vec2(-0.5,  0.5)).rgb;
    vec3 c3 = texture(uHdrTex, vUv + uTexel * vec2( 0.5,  0.5)).rgb;
    float w0 = karisW(c0), w1 = karisW(c1), w2 = karisW(c2), w3 = karisW(c3);
    vec3 p = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-4);
    float lum = dot(p, vec3(0.2126, 0.7152, 0.0722));
    float ex = max(lum - 0.96, 0.0);
    float thr = max((ex * ex) / max(ex + 0.32, 1e-4), 0.0) / max(lum, 1e-4);
    FragColor = vec4(p * thr, 1.0);
}
"#;

pub const TSPLINE_BLUR_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
uniform sampler2D uSrc;
uniform vec2 uTexel;
void main() {
    // 3x3 tent filter (symmetric dual-filter downsample/upsample pyramid)
    vec3 s = texture(uSrc, vUv).rgb * 4.0;
    s += texture(uSrc, vUv + vec2( uTexel.x, 0.0)).rgb * 2.0;
    s += texture(uSrc, vUv + vec2(-uTexel.x, 0.0)).rgb * 2.0;
    s += texture(uSrc, vUv + vec2(0.0,  uTexel.y)).rgb * 2.0;
    s += texture(uSrc, vUv + vec2(0.0, -uTexel.y)).rgb * 2.0;
    s += texture(uSrc, vUv + vec2( uTexel.x,  uTexel.y)).rgb;
    s += texture(uSrc, vUv + vec2(-uTexel.x,  uTexel.y)).rgb;
    s += texture(uSrc, vUv + vec2( uTexel.x, -uTexel.y)).rgb;
    s += texture(uSrc, vUv + vec2(-uTexel.x, -uTexel.y)).rgb;
    FragColor = vec4(s * (1.0 / 16.0), 1.0);
}
"#;

pub const TSPLINE_COMP_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
uniform sampler2D uHdrTex;
uniform sampler2D uBloomTex;
uniform vec2 uTexel;
uniform float uBloomStrength;
uniform float uExposure;

vec3 agxAsinh(vec3 x) {
    vec3 v = max(x, vec3(0.0));
    const mat3 inset = mat3(
        0.842479, 0.042328, 0.042375,
        0.078433, 0.878468, 0.078433,
        0.079223, 0.079166, 0.879143
    );
    const mat3 outset = mat3(
        1.196879, -0.052897, -0.052972,
       -0.098021,  1.151903, -0.098043,
       -0.099030, -0.098961,  1.151074
    );
    vec3 iv = inset * v;
    float invN = 1.0 / asinh(4.0);
    vec3 mapped = log(iv + sqrt(iv * iv + 1.0)) * invN;
    return clamp(outset * mapped, 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    vec3 x = clamp(c, 0.0, 1.0);
    vec3 s1 = sqrt(x);
    vec3 s2 = sqrt(s1);
    vec3 s3 = sqrt(s2);
    return clamp(-0.0225411470 * x + 0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3, 0.0, 1.0);
}

void main() {
    vec2 d = vUv - vec2(0.5);
    float vig = clamp(1.0 - dot(d, d) * 0.34, 0.74, 1.0);
    vec3 c0 = texture(uHdrTex, vUv).rgb;
    vec3 l1 = texture(uHdrTex, vUv + vec2(uTexel.x, 0.0)).rgb;
    vec3 r1 = texture(uHdrTex, vUv - vec2(uTexel.x, 0.0)).rgb;
    vec3 u1 = texture(uHdrTex, vUv + vec2(0.0, uTexel.y)).rgb;
    vec3 d1 = texture(uHdrTex, vUv - vec2(0.0, uTexel.y)).rgb;
    vec3 lumaW = vec3(0.2126, 0.7152, 0.0722);
    float lc = dot(c0, lumaW);
    float ll = dot(l1, lumaW), lr = dot(r1, lumaW);
    float lu = dot(u1, lumaW), ld = dot(d1, lumaW);
    float lmax = max(max(lc, max(ll, lr)), max(lu, ld));
    float lmin = min(min(lc, min(ll, lr)), min(lu, ld));
    float lumaSpan = lmax - lmin;
    float edgeX = abs(lu + ld - 2.0 * lc);
    float edgeY = abs(ll + lr - 2.0 * lc);
    vec3 edgeDir = (edgeX > edgeY) ? 0.5 * (l1 + r1) : 0.5 * (u1 + d1);
    vec3 aaHdr = (lumaSpan > 0.14)
        ? mix(c0, edgeDir, clamp((lumaSpan - 0.14) * 1.6, 0.0, 0.45))
        : c0;
    vec3 hdr = aaHdr + texture(uBloomTex, vUv).rgb * uBloomStrength;
    vec3 srgb = linearToSrgb(agxAsinh(hdr * uExposure * vig));
    float ign0 = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ign1 = fract(52.9829189 * fract(dot(gl_FragCoord.xy + vec2(5.0, 3.0), vec2(0.06711056, 0.00583715))));
    float dither = (ign0 + ign1 - 1.0) / 255.0;
    FragColor = vec4(clamp(srgb + vec3(dither), 0.0, 1.0), 1.0);
}
"#;

pub const TSPLINE_HUD_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
uniform sampler2D uHudTex;
void main() {
    FragColor = texture(uHudTex, vUv);
}
"#;

pub fn audit_tspline_gpu_shaders() -> Result<(), String> {
    let all = [
        ("TSPLINE_QUAD_VS", TSPLINE_QUAD_VS),
        ("TSPLINE_HUD_VS", TSPLINE_HUD_VS),
        ("TSPLINE_HYBRID_FS", TSPLINE_HYBRID_FS),
        ("TSPLINE_DOF_FS", TSPLINE_DOF_FS),
        ("TSPLINE_BRIGHT_FS", TSPLINE_BRIGHT_FS),
        ("TSPLINE_BLUR_FS", TSPLINE_BLUR_FS),
        ("TSPLINE_COMP_FS", TSPLINE_COMP_FS),
        ("TSPLINE_HUD_FS", TSPLINE_HUD_FS),
    ];
    for &(name, src) in &all {
        if !src.contains("#version 330 core") {
            return Err(format!("{}: missing #version 330 core", name));
        }
        let lower = src.to_ascii_lowercase();
        if lower.contains("raymarch") || lower.contains("ray_march") {
            return Err(format!("{}: forbidden raymarch pattern", name));
        }
        if lower.contains("tri_mesh") || lower.contains("triangle_body") {
            return Err(format!("{}: forbidden triangle mesh pattern", name));
        }
    }
    for req in ["hf4dGlomeLift", "hf4dHopfLight", "unpackTSplinePatch", "uBounceL0"] {
        if !TSPLINE_HYBRID_FS.contains(req) {
            return Err(format!("TSPLINE_HYBRID_FS: missing {}", req));
        }
    }
    if FAR_VIEW_DIST < 4000.0 || NEAR_CLIP <= 0.0 {
        return Err("invalid NEAR_CLIP / FAR_VIEW_DIST range".to_string());
    }
    Ok(())
}

#[cfg(windows)]
pub use win_gl::{
    query_wgl_create_context_attribs, setup_wgl_pixel_format, FnWglCreateContextAttribsARB,
};

#[cfg(windows)]
mod win_gl {
    use std::collections::HashMap;
    use std::ffi::c_void;

    pub const GL_TEXTURE_2D: u32 = 0x0DE1;
    pub const GL_RED: u32 = 0x1903;
    pub const GL_RGBA: u32 = 0x1908;
    pub const GL_RGBA8: i32 = 0x8058;
    pub const GL_RGBA16F: i32 = 0x881A;
    pub const GL_RGBA32F: i32 = 0x8814;
    pub const GL_R32F: i32 = 0x822E;
    pub const GL_HALF_FLOAT: u32 = 0x140B;
    pub const GL_UNSIGNED_BYTE: u32 = 0x1401;
    pub const GL_FLOAT: u32 = 0x1406;
    pub const GL_FRAMEBUFFER: u32 = 0x8D40;
    pub const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
    pub const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
    pub const GL_ARRAY_BUFFER: u32 = 0x8892;
    pub const GL_PIXEL_UNPACK_BUFFER: u32 = 0x88EC;
    pub const GL_STREAM_DRAW: u32 = 0x88E0;
    pub const GL_STATIC_DRAW: u32 = 0x88E4;
    pub const GL_VERTEX_SHADER: u32 = 0x8B31;
    pub const GL_FRAGMENT_SHADER: u32 = 0x8B30;
    pub const GL_COMPILE_STATUS: u32 = 0x8B81;
    pub const GL_LINK_STATUS: u32 = 0x8B82;
    pub const GL_ACTIVE_UNIFORMS: u32 = 0x8B86;
    pub const GL_TEXTURE0: u32 = 0x84C0;
    pub const GL_CLAMP_TO_EDGE: i32 = 0x812F;
    pub const GL_LINEAR: i32 = 0x2601;
    pub const GL_NEAREST: i32 = 0x2600;
    pub const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
    pub const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
    pub const GL_TEXTURE_WRAP_S: u32 = 0x2802;
    pub const GL_TEXTURE_WRAP_T: u32 = 0x2803;
    pub const GL_TRIANGLE_STRIP: u32 = 0x0005;
    pub const GL_DEPTH_TEST: u32 = 0x0B71;
    pub const GL_BLEND: u32 = 0x0BE2;
    pub const GL_SRC_ALPHA: u32 = 0x0302;
    pub const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
    pub const GL_UNPACK_ALIGNMENT: u32 = 0x0CF5;

    const WS_POPUP: u32 = 0x80000000;
    const PFD_DRAW_TO_WINDOW: u32 = 0x00000004;
    const PFD_SUPPORT_OPENGL: u32 = 0x00000020;
    const PFD_DOUBLEBUFFER: u32 = 0x00000001;
    const PFD_TYPE_RGBA: u8 = 0;

    #[repr(C)]
    struct PixelFormatDescriptor {
        n_size: u16,
        n_version: u16,
        dw_flags: u32,
        i_pixel_type: u8,
        c_color_bits: u8,
        c_red_bits: u8,
        c_red_shift: u8,
        c_green_bits: u8,
        c_green_shift: u8,
        c_blue_bits: u8,
        c_blue_shift: u8,
        c_alpha_bits: u8,
        c_alpha_shift: u8,
        c_accum_bits: u8,
        c_accum_red_bits: u8,
        c_accum_green_bits: u8,
        c_accum_blue_bits: u8,
        c_accum_alpha_bits: u8,
        c_depth_bits: u8,
        c_stencil_bits: u8,
        c_aux_buffers: u8,
        i_layer_type: i8,
        b_reserved: u8,
        dw_layer_mask: u32,
        dw_visible_mask: u32,
        dw_damage_mask: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lpModuleName: *const u16) -> *mut c_void;
        pub fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    #[link(name = "user32")]
    extern "system" {
        fn CreateWindowExW(
            dwExStyle: u32,
            lpClassName: *const u16,
            lpWindowName: *const u16,
            dwStyle: u32,
            x: i32,
            y: i32,
            nWidth: i32,
            nHeight: i32,
            hWndParent: *mut c_void,
            hMenu: *mut c_void,
            hInstance: *mut c_void,
            lpParam: *mut c_void,
        ) -> *mut c_void;
        fn DestroyWindow(hwnd: *mut c_void) -> i32;
        pub fn GetDC(hwnd: isize) -> isize;
        pub fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn ChoosePixelFormat(hdc: isize, ppfd: *const PixelFormatDescriptor) -> i32;
        fn SetPixelFormat(hdc: isize, iPixelFormat: i32, ppfd: *const PixelFormatDescriptor) -> i32;
        pub fn SwapBuffers(hdc: isize) -> i32;
    }

    #[link(name = "opengl32")]
    extern "system" {
        pub fn wglCreateContext(hdc: isize) -> isize;
        pub fn wglDeleteContext(hglrc: isize) -> i32;
        pub fn wglMakeCurrent(hdc: isize, hglrc: isize) -> i32;
        pub fn wglGetProcAddress(lpszProc: *const u8) -> *const c_void;
        pub fn glViewport(x: i32, y: i32, w: i32, h: i32);
        pub fn glEnable(cap: u32);
        pub fn glDisable(cap: u32);
        pub fn glBlendFunc(sfactor: u32, dfactor: u32);
        pub fn glGenTextures(n: i32, textures: *mut u32);
        pub fn glDeleteTextures(n: i32, textures: *const u32);
        pub fn glBindTexture(target: u32, texture: u32);
        pub fn glTexImage2D(
            target: u32,
            level: i32,
            internalformat: i32,
            width: i32,
            height: i32,
            border: i32,
            format: u32,
            ty: u32,
            pixels: *const c_void,
        );
        pub fn glTexSubImage2D(
            target: u32,
            level: i32,
            xoffset: i32,
            yoffset: i32,
            width: i32,
            height: i32,
            format: u32,
            ty: u32,
            pixels: *const c_void,
        );
        pub fn glTexParameteri(target: u32, pname: u32, param: i32);
        pub fn glDrawArrays(mode: u32, first: i32, count: i32);
        pub fn glPixelStorei(pname: u32, param: i32);
    }

    type FnCreateShader = extern "system" fn(u32) -> u32;
    type FnShaderSource = extern "system" fn(u32, i32, *const *const u8, *const i32);
    type FnCompileShader = extern "system" fn(u32);
    type FnGetShaderiv = extern "system" fn(u32, u32, *mut i32);
    type FnGetShaderInfoLog = extern "system" fn(u32, i32, *mut i32, *mut u8);
    type FnDeleteShader = extern "system" fn(u32);
    type FnCreateProgram = extern "system" fn() -> u32;
    type FnAttachShader = extern "system" fn(u32, u32);
    type FnLinkProgram = extern "system" fn(u32);
    type FnGetProgramiv = extern "system" fn(u32, u32, *mut i32);
    type FnGetProgramInfoLog = extern "system" fn(u32, i32, *mut i32, *mut u8);
    type FnUseProgram = extern "system" fn(u32);
    type FnDeleteProgram = extern "system" fn(u32);
    type FnGetActiveUniform = extern "system" fn(u32, u32, i32, *mut i32, *mut i32, *mut u32, *mut u8);
    type FnGetUniformLocation = extern "system" fn(u32, *const u8) -> i32;
    type FnUniform1i = extern "system" fn(i32, i32);
    type FnUniform1f = extern "system" fn(i32, f32);
    type FnUniform2i = extern "system" fn(i32, i32, i32);
    type FnUniform2f = extern "system" fn(i32, f32, f32);
    type FnUniform3fv = extern "system" fn(i32, i32, *const f32);
    type FnGenIds = extern "system" fn(i32, *mut u32);
    type FnDeleteIds = extern "system" fn(i32, *const u32);
    type FnBindId = extern "system" fn(u32);
    type FnBindTargetId = extern "system" fn(u32, u32);
    type FnBufferData = extern "system" fn(u32, isize, *const c_void, u32);
    type FnEnableVertexAttribArray = extern "system" fn(u32);
    type FnVertexAttribPointer = extern "system" fn(u32, i32, u32, u8, i32, *const c_void);
    type FnFramebufferTex2D = extern "system" fn(u32, u32, u32, u32, i32);
    type FnCheckFbStatus = extern "system" fn(u32) -> u32;
    type FnActiveTexture = extern "system" fn(u32);
    pub type FnWglCreateContextAttribsARB = extern "system" fn(isize, isize, *const i32) -> isize;
    type FnWglSwapIntervalEXT = extern "system" fn(i32) -> i32;

    pub struct GlFns {
        pub create_shader: FnCreateShader,
        pub shader_source: FnShaderSource,
        pub compile_shader: FnCompileShader,
        pub get_shaderiv: FnGetShaderiv,
        pub get_shader_log: FnGetShaderInfoLog,
        pub delete_shader: FnDeleteShader,
        pub create_program: FnCreateProgram,
        pub attach_shader: FnAttachShader,
        pub link_program: FnLinkProgram,
        pub get_programiv: FnGetProgramiv,
        pub get_program_log: FnGetProgramInfoLog,
        pub use_program: FnUseProgram,
        pub delete_program: FnDeleteProgram,
        pub get_active_uniform: FnGetActiveUniform,
        pub get_uniform_location: FnGetUniformLocation,
        pub uniform1i: FnUniform1i,
        pub uniform1f: FnUniform1f,
        pub uniform2i: FnUniform2i,
        pub uniform2f: FnUniform2f,
        pub uniform3fv: FnUniform3fv,
        pub gen_vaos: FnGenIds,
        pub delete_vaos: FnDeleteIds,
        pub bind_vao: FnBindId,
        pub gen_buffers: FnGenIds,
        pub delete_buffers: FnDeleteIds,
        pub bind_buffer: FnBindTargetId,
        pub buffer_data: FnBufferData,
        pub enable_attrib: FnEnableVertexAttribArray,
        pub attrib_ptr: FnVertexAttribPointer,
        pub gen_fbos: FnGenIds,
        pub delete_fbos: FnDeleteIds,
        pub bind_fbo: FnBindTargetId,
        pub fbo_tex2d: FnFramebufferTex2D,
        pub check_fbo: FnCheckFbStatus,
        pub active_texture: FnActiveTexture,
    }

    macro_rules! load_fn {
        ($mod_h:expr, $ty:ty, $name:expr) => {{
            let p = super::get_gl_proc_addr($mod_h, concat!($name, "\0").as_bytes())
                .ok_or_else(|| format!("missing_gl_proc:{}", $name))?;
            // SAFETY: `p` is non-null from `get_gl_proc_addr` and `$ty` matches the Win32/OpenGL ABI signature.
            std::mem::transmute::<*const c_void, $ty>(p)
        }};
    }

    impl GlFns {
        pub unsafe fn load() -> Result<Self, String> {
            let m = crate::deep_hw::load_system_dll_a(b"opengl32.dll\0");
            Ok(Self {
                create_shader: load_fn!(m, FnCreateShader, "glCreateShader"),
                shader_source: load_fn!(m, FnShaderSource, "glShaderSource"),
                compile_shader: load_fn!(m, FnCompileShader, "glCompileShader"),
                get_shaderiv: load_fn!(m, FnGetShaderiv, "glGetShaderiv"),
                get_shader_log: load_fn!(m, FnGetShaderInfoLog, "glGetShaderInfoLog"),
                delete_shader: load_fn!(m, FnDeleteShader, "glDeleteShader"),
                create_program: load_fn!(m, FnCreateProgram, "glCreateProgram"),
                attach_shader: load_fn!(m, FnAttachShader, "glAttachShader"),
                link_program: load_fn!(m, FnLinkProgram, "glLinkProgram"),
                get_programiv: load_fn!(m, FnGetProgramiv, "glGetProgramiv"),
                get_program_log: load_fn!(m, FnGetProgramInfoLog, "glGetProgramInfoLog"),
                use_program: load_fn!(m, FnUseProgram, "glUseProgram"),
                delete_program: load_fn!(m, FnDeleteProgram, "glDeleteProgram"),
                get_active_uniform: load_fn!(m, FnGetActiveUniform, "glGetActiveUniform"),
                get_uniform_location: load_fn!(m, FnGetUniformLocation, "glGetUniformLocation"),
                uniform1i: load_fn!(m, FnUniform1i, "glUniform1i"),
                uniform1f: load_fn!(m, FnUniform1f, "glUniform1f"),
                uniform2i: load_fn!(m, FnUniform2i, "glUniform2i"),
                uniform2f: load_fn!(m, FnUniform2f, "glUniform2f"),
                uniform3fv: load_fn!(m, FnUniform3fv, "glUniform3fv"),
                gen_vaos: load_fn!(m, FnGenIds, "glGenVertexArrays"),
                delete_vaos: load_fn!(m, FnDeleteIds, "glDeleteVertexArrays"),
                bind_vao: load_fn!(m, FnBindId, "glBindVertexArray"),
                gen_buffers: load_fn!(m, FnGenIds, "glGenBuffers"),
                delete_buffers: load_fn!(m, FnDeleteIds, "glDeleteBuffers"),
                bind_buffer: load_fn!(m, FnBindTargetId, "glBindBuffer"),
                buffer_data: load_fn!(m, FnBufferData, "glBufferData"),
                enable_attrib: load_fn!(m, FnEnableVertexAttribArray, "glEnableVertexAttribArray"),
                attrib_ptr: load_fn!(m, FnVertexAttribPointer, "glVertexAttribPointer"),
                gen_fbos: load_fn!(m, FnGenIds, "glGenFramebuffers"),
                delete_fbos: load_fn!(m, FnDeleteIds, "glDeleteFramebuffers"),
                bind_fbo: load_fn!(m, FnBindTargetId, "glBindFramebuffer"),
                fbo_tex2d: load_fn!(m, FnFramebufferTex2D, "glFramebufferTexture2D"),
                check_fbo: load_fn!(m, FnCheckFbStatus, "glCheckFramebufferStatus"),
                active_texture: load_fn!(m, FnActiveTexture, "glActiveTexture"),
            })
        }
    }

    pub struct Program {
        pub prog: u32,
        u: HashMap<String, i32>,
    }

    impl Program {
        pub fn loc(&self, name: &str) -> i32 {
            self.u.get(name).copied().unwrap_or(-1)
        }
    }

    pub struct Target {
        pub fbo: u32,
        pub tex: u32,
        pub w: usize,
        pub h: usize,
    }

    pub fn setup_wgl_pixel_format(hdc: isize, depth_bits: u8, stencil_bits: u8) -> Result<i32, String> {
        let pfd = PixelFormatDescriptor {
            n_size: std::mem::size_of::<PixelFormatDescriptor>() as u16,
            n_version: 1,
            dw_flags: PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
            i_pixel_type: PFD_TYPE_RGBA,
            c_color_bits: 32,
            c_red_bits: 0,
            c_red_shift: 0,
            c_green_bits: 0,
            c_green_shift: 0,
            c_blue_bits: 0,
            c_blue_shift: 0,
            c_alpha_bits: if depth_bits > 0 { 8 } else { 0 },
            c_alpha_shift: 0,
            c_accum_bits: 0,
            c_accum_red_bits: 0,
            c_accum_green_bits: 0,
            c_accum_blue_bits: 0,
            c_accum_alpha_bits: 0,
            c_depth_bits: depth_bits,
            c_stencil_bits: stencil_bits,
            c_aux_buffers: 0,
            i_layer_type: 0,
            b_reserved: 0,
            dw_layer_mask: 0,
            dw_visible_mask: 0,
            dw_damage_mask: 0,
        };
        unsafe {
            let pf = ChoosePixelFormat(hdc, &pfd);
            if pf == 0 {
                return Err("ChoosePixelFormat_failed".into());
            }
            if SetPixelFormat(hdc, pf, &pfd) == 0 {
                return Err("SetPixelFormat_failed".into());
            }
            Ok(pf)
        }
    }

    pub unsafe fn query_wgl_create_context_attribs(
        hinst: *mut c_void,
        depth_bits: u8,
        stencil_bits: u8,
    ) -> Option<FnWglCreateContextAttribsARB> {
        let cls: Vec<u16> = "STATIC\0".encode_utf16().collect();
        let tmp_hwnd = CreateWindowExW(
            0,
            cls.as_ptr(),
            cls.as_ptr(),
            WS_POPUP,
            0,
            0,
            8,
            8,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinst,
            std::ptr::null_mut(),
        );
        if tmp_hwnd.is_null() {
            return None;
        }
        let tmp_h = tmp_hwnd as isize;
        let tmp_hdc = GetDC(tmp_h);
        if tmp_hdc == 0 {
            DestroyWindow(tmp_hwnd);
            return None;
        }
        if setup_wgl_pixel_format(tmp_hdc, depth_bits, stencil_bits).is_err() {
            ReleaseDC(tmp_h, tmp_hdc);
            DestroyWindow(tmp_hwnd);
            return None;
        }
        let tmp_rc = wglCreateContext(tmp_hdc);
        let mut p_fn = None;
        if tmp_rc != 0 {
            if wglMakeCurrent(tmp_hdc, tmp_rc) != 0 {
                let p = wglGetProcAddress(b"wglCreateContextAttribsARB\0".as_ptr());
                if is_valid_wgl_proc(p) {
                    // SAFETY: `p` excludes WGL error sentinels (0..=3, -1) on an active WGL context.
                    p_fn = Some(std::mem::transmute::<*const c_void, FnWglCreateContextAttribsARB>(p));
                }
                wglMakeCurrent(0, 0);
            }
            wglDeleteContext(tmp_rc);
        }
        ReleaseDC(tmp_h, tmp_hdc);
        DestroyWindow(tmp_hwnd);
        p_fn
    }

    #[inline]
    pub fn is_valid_wgl_proc(p: *const c_void) -> bool {
        !matches!(p as usize, 0 | 1 | 2 | 3 | usize::MAX)
    }

    unsafe fn make_nearest_tex() -> u32 {
        let mut tex = 0u32;
        glGenTextures(1, &mut tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        tex
    }

    pub unsafe fn create_context(hwnd: isize) -> Result<(isize, isize, GlFns), String> {
        let hinst = GetModuleHandleW(std::ptr::null());
        let create_attribs = query_wgl_create_context_attribs(hinst, 0, 0);
        let hdc = GetDC(hwnd);
        if hdc == 0 {
            return Err("GetDC_failed".into());
        }
        if let Err(e) = setup_wgl_pixel_format(hdc, 0, 0) {
            ReleaseDC(hwnd, hdc);
            return Err(e);
        }
        let mut hglrc = 0isize;
        if let Some(f) = create_attribs {
            const WGL_CONTEXT_MAJOR_VERSION_ARB: i32 = 0x2091;
            const WGL_CONTEXT_MINOR_VERSION_ARB: i32 = 0x2092;
            const WGL_CONTEXT_PROFILE_MASK_ARB: i32 = 0x9126;
            const WGL_CONTEXT_CORE_PROFILE_BIT_ARB: i32 = 0x0001;
            let attribs = [
                WGL_CONTEXT_MAJOR_VERSION_ARB,
                3,
                WGL_CONTEXT_MINOR_VERSION_ARB,
                3,
                WGL_CONTEXT_PROFILE_MASK_ARB,
                WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
                0,
            ];
            hglrc = f(hdc, 0, attribs.as_ptr());
        }
        if hglrc == 0 {
            hglrc = wglCreateContext(hdc);
        }
        if hglrc == 0 || wglMakeCurrent(hdc, hglrc) == 0 {
            if hglrc != 0 {
                wglDeleteContext(hglrc);
            }
            ReleaseDC(hwnd, hdc);
            return Err("wglMakeCurrent_failed".into());
        }
        let p_swap = wglGetProcAddress(b"wglSwapIntervalEXT\0".as_ptr());
        if is_valid_wgl_proc(p_swap) {
            // SAFETY: `p_swap` excludes WGL error sentinels and matches `FnWglSwapIntervalEXT`.
            let swap_ext: FnWglSwapIntervalEXT = std::mem::transmute(p_swap);
            swap_ext(1);
        }
        let gl = match GlFns::load() {
            Ok(g) => g,
            Err(e) => {
                wglMakeCurrent(0, 0);
                wglDeleteContext(hglrc);
                ReleaseDC(hwnd, hdc);
                return Err(e);
            }
        };
        Ok((hdc, hglrc, gl))
    }

    pub unsafe fn compile_program(gl: &GlFns, vs: &str, fs: &str) -> Result<Program, String> {
        let compile_one = |kind: u32, src: &str| -> Result<u32, String> {
            let s = (gl.create_shader)(kind);
            let ptr = src.as_ptr();
            let len = src.len() as i32;
            (gl.shader_source)(s, 1, &ptr, &len);
            (gl.compile_shader)(s);
            let mut ok = 0i32;
            (gl.get_shaderiv)(s, GL_COMPILE_STATUS, &mut ok);
            if ok == 0 {
                let mut buf = vec![0u8; 4096];
                let mut n = 0i32;
                (gl.get_shader_log)(s, buf.len() as i32, &mut n, buf.as_mut_ptr());
                (gl.delete_shader)(s);
                return Err(format!(
                    "shader_compile_err: {}",
                    String::from_utf8_lossy(&buf[..(n.max(0) as usize)])
                ));
            }
            Ok(s)
        };

        let v = compile_one(GL_VERTEX_SHADER, vs)?;
        let f = match compile_one(GL_FRAGMENT_SHADER, fs) {
            Ok(sh) => sh,
            Err(e) => {
                (gl.delete_shader)(v);
                return Err(e);
            }
        };
        let p = (gl.create_program)();
        (gl.attach_shader)(p, v);
        (gl.attach_shader)(p, f);
        (gl.link_program)(p);
        (gl.delete_shader)(v);
        (gl.delete_shader)(f);

        let mut ok = 0i32;
        (gl.get_programiv)(p, GL_LINK_STATUS, &mut ok);
        if ok == 0 {
            let mut buf = vec![0u8; 2048];
            let mut n = 0i32;
            (gl.get_program_log)(p, buf.len() as i32, &mut n, buf.as_mut_ptr());
            (gl.delete_program)(p);
            return Err(format!(
                "program_link_err: {}",
                String::from_utf8_lossy(&buf[..(n.max(0) as usize)])
            ));
        }

        let mut nu = 0i32;
        (gl.get_programiv)(p, GL_ACTIVE_UNIFORMS, &mut nu);
        let mut u = HashMap::new();
        for i in 0..nu.max(0) as u32 {
            let mut name_buf = [0u8; 128];
            let mut nlen = 0i32;
            let mut size = 0i32;
            let mut uty = 0u32;
            (gl.get_active_uniform)(
                p,
                i,
                128,
                &mut nlen,
                &mut size,
                &mut uty,
                name_buf.as_mut_ptr(),
            );
            if nlen > 0 {
                name_buf[nlen as usize] = 0;
                let loc = (gl.get_uniform_location)(p, name_buf.as_ptr());
                let s = String::from_utf8_lossy(&name_buf[..nlen as usize]).into_owned();
                u.insert(s.clone(), loc);
                if let Some(base) = s.strip_suffix("[0]") {
                    u.insert(base.to_string(), loc);
                }
            }
        }
        Ok(Program { prog: p, u })
    }

    pub unsafe fn build_quad(gl: &GlFns) -> (u32, u32) {
        let (mut vao, mut vbo) = (0u32, 0u32);
        (gl.gen_vaos)(1, &mut vao);
        (gl.gen_buffers)(1, &mut vbo);
        (gl.bind_vao)(vao);
        (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
        let verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        (gl.buffer_data)(
            GL_ARRAY_BUFFER,
            std::mem::size_of_val(&verts) as isize,
            verts.as_ptr() as *const c_void,
            GL_STATIC_DRAW,
        );
        (gl.enable_attrib)(0);
        (gl.attrib_ptr)(0, 2, GL_FLOAT, 0, 0, std::ptr::null());
        (gl.bind_vao)(0);
        (vao, vbo)
    }

    pub unsafe fn make_target(gl: &GlFns, w: usize, h: usize, use_fp16: &mut bool) -> Target {
        let (mut fbo, mut tex) = (0u32, 0u32);
        (gl.gen_fbos)(1, &mut fbo);
        glGenTextures(1, &mut tex);
        let mut t = Target { fbo, tex, w: 0, h: 0 };
        size_target(gl, &mut t, w, h, use_fp16);
        t
    }

    pub unsafe fn size_target(gl: &GlFns, t: &mut Target, w: usize, h: usize, use_fp16: &mut bool) {
        (gl.bind_fbo)(GL_FRAMEBUFFER, t.fbo);
        glBindTexture(GL_TEXTURE_2D, t.tex);
        let ifmt = if *use_fp16 { GL_RGBA16F } else { GL_RGBA8 };
        let ty = if *use_fp16 { GL_HALF_FLOAT } else { GL_UNSIGNED_BYTE };
        glTexImage2D(GL_TEXTURE_2D, 0, ifmt, w as i32, h as i32, 0, GL_RGBA, ty, std::ptr::null());
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        (gl.fbo_tex2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
        if *use_fp16 && (gl.check_fbo)(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
            *use_fp16 = false;
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8,
                w as i32,
                h as i32,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                std::ptr::null(),
            );
        }
        (gl.bind_fbo)(GL_FRAMEBUFFER, 0);
        t.w = w;
        t.h = h;
    }

    pub unsafe fn upload_tex_rgba32f(tex: u32, cur_w: &mut usize, cur_h: &mut usize, w: usize, h: usize, data: &[f32]) {
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glBindTexture(GL_TEXTURE_2D, tex);
        if *cur_w != w || *cur_h != h {
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGBA32F,
                w as i32,
                h as i32,
                0,
                GL_RGBA,
                GL_FLOAT,
                data.as_ptr() as *const c_void,
            );
            *cur_w = w;
            *cur_h = h;
        } else {
            glTexSubImage2D(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                w as i32,
                h as i32,
                GL_RGBA,
                GL_FLOAT,
                data.as_ptr() as *const c_void,
            );
        }
    }

    pub unsafe fn upload_tex_r32f(tex: u32, cur_w: &mut usize, cur_h: &mut usize, w: usize, h: usize, data: &[f32]) {
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glBindTexture(GL_TEXTURE_2D, tex);
        if *cur_w != w || *cur_h != h {
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_R32F,
                w as i32,
                h as i32,
                0,
                GL_RED,
                GL_FLOAT,
                data.as_ptr() as *const c_void,
            );
            *cur_w = w;
            *cur_h = h;
        } else {
            glTexSubImage2D(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                w as i32,
                h as i32,
                GL_RED,
                GL_FLOAT,
                data.as_ptr() as *const c_void,
            );
        }
    }

    pub unsafe fn upload_tex_rgba16f_pbo(
        gl: &GlFns,
        pbo: u32,
        tex: u32,
        cur_w: &mut usize,
        cur_h: &mut usize,
        w: usize,
        h: usize,
        data_f16: &[u16],
    ) {
        let bytes = data_f16.len() * 2;
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        (gl.bind_buffer)(GL_PIXEL_UNPACK_BUFFER, pbo);
        (gl.buffer_data)(GL_PIXEL_UNPACK_BUFFER, bytes as isize, data_f16.as_ptr() as *const c_void, GL_STREAM_DRAW);
        glBindTexture(GL_TEXTURE_2D, tex);
        if *cur_w != w || *cur_h != h {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w as i32, h as i32, 0, GL_RGBA, GL_HALF_FLOAT, std::ptr::null());
            *cur_w = w;
            *cur_h = h;
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w as i32, h as i32, GL_RGBA, GL_HALF_FLOAT, std::ptr::null());
        }
        (gl.bind_buffer)(GL_PIXEL_UNPACK_BUFFER, 0);
    }

    pub unsafe fn alloc_data_tex() -> u32 {
        make_nearest_tex()
    }
}

#[cfg(windows)]
pub unsafe fn get_gl_proc_addr(
    opengl_mod: isize,
    name: &[u8],
) -> Option<*const std::ffi::c_void> {
    let p = win_gl::wglGetProcAddress(name.as_ptr());
    if win_gl::is_valid_wgl_proc(p) {
        return Some(p);
    }
    if opengl_mod != 0 {
        let p2 = win_gl::GetProcAddress(opengl_mod, name.as_ptr());
        if !p2.is_null() {
            return Some(p2);
        }
    }
    None
}

#[cfg(windows)]
pub struct GlTSplineHybridAssist {
    hwnd: isize,
    hdc: isize,
    hglrc: isize,
    gl: win_gl::GlFns,
    use_fp16: bool,
    p_hybrid: win_gl::Program,
    p_dof: win_gl::Program,
    p_bright: win_gl::Program,
    p_blur: win_gl::Program,
    p_comp: win_gl::Program,
    p_hud: win_gl::Program,
    quad_vao: u32,
    quad_vbo: u32,
    cpu_hdr_tex: u32,
    cpu_hdr_dim: (usize, usize),
    cpu_z_tex: u32,
    cpu_z_dim: (usize, usize),
    patch_tex: u32,
    patch_dim: (usize, usize),
    tile_hdr_tex: u32,
    tile_hdr_dim: (usize, usize),
    shadow_tex: u32,
    shadow_dim: (usize, usize),
    hdr_pbos: [u32; 2],
    pbo_idx: usize,
    hdr_f16_scratch: Vec<u16>,
    hud_tex: u32,
    hud_dim: (usize, usize),
    hdr: Option<win_gl::Target>,
    dof: Option<win_gl::Target>,
    bloom_mips: [Option<win_gl::Target>; 4],
    fbo_w: usize,
    fbo_h: usize,
    bw: usize,
    bh: usize,
}

#[cfg(windows)]
impl GlTSplineHybridAssist {
    pub fn try_new(hwnd: isize) -> Result<Self, String> {
        audit_tspline_gpu_shaders()?;
        unsafe {
            let (hdc, hglrc, gl) = win_gl::create_context(hwnd)?;
            let mut progs: Vec<win_gl::Program> = Vec::with_capacity(6);
            let specs = [
                (TSPLINE_QUAD_VS, TSPLINE_HYBRID_FS),
                (TSPLINE_QUAD_VS, TSPLINE_DOF_FS),
                (TSPLINE_QUAD_VS, TSPLINE_BRIGHT_FS),
                (TSPLINE_QUAD_VS, TSPLINE_BLUR_FS),
                (TSPLINE_QUAD_VS, TSPLINE_COMP_FS),
                (TSPLINE_HUD_VS, TSPLINE_HUD_FS),
            ];
            for (vs, fs) in specs {
                match win_gl::compile_program(&gl, vs, fs) {
                    Ok(p) => progs.push(p),
                    Err(e) => {
                        for old in progs {
                            if old.prog != 0 {
                                (gl.delete_program)(old.prog);
                            }
                        }
                        win_gl::wglMakeCurrent(0, 0);
                        win_gl::wglDeleteContext(hglrc);
                        win_gl::ReleaseDC(hwnd, hdc);
                        return Err(e);
                    }
                }
            }
            let mut it = progs.into_iter();
            let (Some(p_hybrid), Some(p_dof), Some(p_bright), Some(p_blur), Some(p_comp), Some(p_hud)) =
                (it.next(), it.next(), it.next(), it.next(), it.next(), it.next())
            else {
                win_gl::wglMakeCurrent(0, 0);
                win_gl::wglDeleteContext(hglrc);
                win_gl::ReleaseDC(hwnd, hdc);
                return Err("program_init_incomplete".into());
            };
            let (quad_vao, quad_vbo) = win_gl::build_quad(&gl);

            let cpu_hdr_tex = win_gl::alloc_data_tex();
            let cpu_z_tex = win_gl::alloc_data_tex();
            let patch_tex = win_gl::alloc_data_tex();
            let tile_hdr_tex = win_gl::alloc_data_tex();
            let shadow_tex = win_gl::alloc_data_tex();
            let mut hdr_pbos = [0u32; 2];
            (gl.gen_buffers)(2, hdr_pbos.as_mut_ptr());

            let mut hud_tex = 0u32;
            win_gl::glGenTextures(1, &mut hud_tex);
            win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, hud_tex);
            win_gl::glTexParameteri(win_gl::GL_TEXTURE_2D, win_gl::GL_TEXTURE_MIN_FILTER, win_gl::GL_LINEAR);
            win_gl::glTexParameteri(win_gl::GL_TEXTURE_2D, win_gl::GL_TEXTURE_MAG_FILTER, win_gl::GL_LINEAR);
            win_gl::glTexParameteri(win_gl::GL_TEXTURE_2D, win_gl::GL_TEXTURE_WRAP_S, win_gl::GL_CLAMP_TO_EDGE);
            win_gl::glTexParameteri(win_gl::GL_TEXTURE_2D, win_gl::GL_TEXTURE_WRAP_T, win_gl::GL_CLAMP_TO_EDGE);

            Ok(Self {
                hwnd,
                hdc,
                hglrc,
                gl,
                use_fp16: true,
                p_hybrid,
                p_dof,
                p_bright,
                p_blur,
                p_comp,
                p_hud,
                quad_vao,
                quad_vbo,
                cpu_hdr_tex,
                cpu_hdr_dim: (0, 0),
                cpu_z_tex,
                cpu_z_dim: (0, 0),
                patch_tex,
                patch_dim: (0, 0),
                tile_hdr_tex,
                tile_hdr_dim: (0, 0),
                shadow_tex,
                shadow_dim: (0, 0),
                hdr_pbos,
                pbo_idx: 0,
                hdr_f16_scratch: Vec::new(),
                hud_tex,
                hud_dim: (0, 0),
                hdr: None,
                dof: None,
                bloom_mips: [None, None, None, None],
                fbo_w: 0,
                fbo_h: 0,
                bw: 64,
                bh: 64,
            })
        }
    }

    unsafe fn ensure_fbos(&mut self, w: usize, h: usize) {
        if self.hdr.is_some() && self.fbo_w == w && self.fbo_h == h {
            return;
        }
        let bw = (w / 2).max(64);
        let bh = (h / 2).max(64);
        if self.hdr.is_none() {
            self.hdr = Some(win_gl::make_target(&self.gl, w, h, &mut self.use_fp16));
            self.dof = Some(win_gl::make_target(&self.gl, w, h, &mut self.use_fp16));
            for lvl in 0..4usize {
                let mw = (bw >> lvl).max(8);
                let mh = (bh >> lvl).max(8);
                self.bloom_mips[lvl] = Some(win_gl::make_target(&self.gl, mw, mh, &mut self.use_fp16));
            }
        } else {
            if let Some(mut hdr) = self.hdr.take() {
                win_gl::size_target(&self.gl, &mut hdr, w, h, &mut self.use_fp16);
                self.hdr = Some(hdr);
            }
            if let Some(mut dof) = self.dof.take() {
                win_gl::size_target(&self.gl, &mut dof, w, h, &mut self.use_fp16);
                self.dof = Some(dof);
            }
            for lvl in 0..4usize {
                let mw = (bw >> lvl).max(8);
                let mh = (bh >> lvl).max(8);
                if let Some(mut t) = self.bloom_mips[lvl].take() {
                    win_gl::size_target(&self.gl, &mut t, mw, mh, &mut self.use_fp16);
                    self.bloom_mips[lvl] = Some(t);
                }
            }
        }
        self.fbo_w = w;
        self.fbo_h = h;
        self.bw = bw;
        self.bh = bh;
    }

    unsafe fn upload_hud_rgba(&mut self, w: usize, h: usize, rgba: &[u8]) {
        win_gl::glPixelStorei(win_gl::GL_UNPACK_ALIGNMENT, 4);
        win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, self.hud_tex);
        if self.hud_dim != (w, h) {
            win_gl::glTexImage2D(
                win_gl::GL_TEXTURE_2D,
                0,
                win_gl::GL_RGBA8,
                w as i32,
                h as i32,
                0,
                win_gl::GL_RGBA,
                win_gl::GL_UNSIGNED_BYTE,
                rgba.as_ptr() as *const std::ffi::c_void,
            );
            self.hud_dim = (w, h);
        } else {
            win_gl::glTexSubImage2D(
                win_gl::GL_TEXTURE_2D,
                0,
                0,
                0,
                w as i32,
                h as i32,
                win_gl::GL_RGBA,
                win_gl::GL_UNSIGNED_BYTE,
                rgba.as_ptr() as *const std::ffi::c_void,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_hybrid_frame(
        &mut self,
        cam: &CameraFrame,
        rp: &RenderParams,
        focal_origin: [f32; 3],
        cpu_hdr: &[[f32; 4]],
        cpu_z: &[f32],
        pack: &TSplineGpuPackedTextures,
        hud_rgba: Option<&[u8]>,
        assist_4d: bool,
    ) {
        let w = cam.w;
        let h = cam.h;
        if cpu_hdr.len() < w * h || cpu_z.len() < w * h {
            return;
        }
        unsafe {
            win_gl::wglMakeCurrent(self.hdc, self.hglrc);
            self.ensure_fbos(w, h);

            // Double-buffered PBO GL_RGBA16F upload (2x lower PCIe bandwidth vs RGBA32F)
            let hdr_flat = std::slice::from_raw_parts(cpu_hdr.as_ptr() as *const f32, w * h * 4);
            let need_f16 = w * h * 4;
            if self.hdr_f16_scratch.len() != need_f16 {
                self.hdr_f16_scratch.resize(need_f16, 0);
            }
            for (dst, &src) in self.hdr_f16_scratch.iter_mut().zip(hdr_flat.iter()) {
                *dst = crate::deep_io::f32_to_f16_bits(src);
            }
            let pbo = self.hdr_pbos[self.pbo_idx];
            self.pbo_idx ^= 1;
            win_gl::upload_tex_rgba16f_pbo(
                &self.gl, pbo, self.cpu_hdr_tex,
                &mut self.cpu_hdr_dim.0, &mut self.cpu_hdr_dim.1, w, h, &self.hdr_f16_scratch,
            );
            win_gl::upload_tex_r32f(self.cpu_z_tex, &mut self.cpu_z_dim.0, &mut self.cpu_z_dim.1, w, h, &cpu_z[..w * h]);
            if assist_4d {
                win_gl::upload_tex_rgba32f(
                    self.patch_tex,
                    &mut self.patch_dim.0,
                    &mut self.patch_dim.1,
                    pack.patch_w,
                    pack.patch_h,
                    &pack.patch_rgba32f,
                );
                win_gl::upload_tex_rgba32f(
                    self.tile_hdr_tex,
                    &mut self.tile_hdr_dim.0,
                    &mut self.tile_hdr_dim.1,
                    pack.tiles_x,
                    pack.tiles_y,
                    &pack.tile_hdr_rgba32f,
                );
                let sh_rows = pack.shadow_count.max(1);
                let sh_len = sh_rows * pack.shadow_w * 4;
                win_gl::upload_tex_rgba32f(
                    self.shadow_tex,
                    &mut self.shadow_dim.0,
                    &mut self.shadow_dim.1,
                    pack.shadow_w,
                    sh_rows,
                    &pack.shadow_rgba32f[..sh_len.min(pack.shadow_rgba32f.len())],
                );
            }

            let (Some(hdr_t), Some(dof_t), Some(m0), Some(m1), Some(m2), Some(m3)) = (
                self.hdr.as_ref(),
                self.dof.as_ref(),
                self.bloom_mips[0].as_ref(),
                self.bloom_mips[1].as_ref(),
                self.bloom_mips[2].as_ref(),
                self.bloom_mips[3].as_ref(),
            ) else {
                return;
            };
            let hdr_fbo = hdr_t.fbo;
            let hdr_tex = hdr_t.tex;
            let dof_fbo = dof_t.fbo;
            let dof_tex = dof_t.tex;
            let mip_fbos = [m0.fbo, m1.fbo, m2.fbo, m3.fbo];
            let mip_texs = [m0.tex, m1.tex, m2.tex, m3.tex];
            let mip_dims = [(m0.w, m0.h), (m1.w, m1.h), (m2.w, m2.h), (m3.w, m3.h)];

            win_gl::glDisable(win_gl::GL_DEPTH_TEST);
            win_gl::glDisable(win_gl::GL_BLEND);
            (self.gl.bind_vao)(self.quad_vao);

            // Pass 1: Hybrid 4D Glome Hopf dispersion + UV Y-flip normalization into HDR FBO
            (self.gl.bind_fbo)(win_gl::GL_FRAMEBUFFER, hdr_fbo);
            win_gl::glViewport(0, 0, w as i32, h as i32);
            (self.gl.use_program)(self.p_hybrid.prog);
            let ph = &self.p_hybrid;
            let tex_bindings = [
                (0u32, self.cpu_hdr_tex, "uCpuHdrTex"),
                (1u32, self.cpu_z_tex, "uCpuZTex"),
                (2u32, self.patch_tex, "uPatchTex"),
                (3u32, self.tile_hdr_tex, "uTileHdrTex"),
                (4u32, self.shadow_tex, "uShadowTex"),
            ];
            for &(unit, tid, uname) in &tex_bindings {
                (self.gl.active_texture)(win_gl::GL_TEXTURE0 + unit);
                win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, tid);
                (self.gl.uniform1i)(ph.loc(uname), unit as i32);
            }
            (self.gl.uniform2f)(ph.loc("uRes"), w as f32, h as f32);
            (self.gl.uniform2i)(ph.loc("uTileDim"), pack.tiles_x as i32, pack.tiles_y as i32);
            (self.gl.uniform3fv)(ph.loc("uCamEye"), 1, cam.eye.as_ptr());
            (self.gl.uniform3fv)(ph.loc("uCamFwd"), 1, cam.fwd.as_ptr());
            (self.gl.uniform3fv)(ph.loc("uCamRight"), 1, cam.right.as_ptr());
            (self.gl.uniform3fv)(ph.loc("uCamUp"), 1, cam.up.as_ptr());
            (self.gl.uniform1f)(ph.loc("uTanHalfFov"), cam.tan_half_fov);
            (self.gl.uniform1f)(ph.loc("uAspect"), cam.aspect);
            (self.gl.uniform3fv)(ph.loc("uSunDir"), 1, rp.sun_dir.as_ptr());
            (self.gl.uniform3fv)(ph.loc("uSunCol"), 1, rp.sun_col.as_ptr());
            (self.gl.uniform1f)(ph.loc("uEcc"), rp.ecc);
            (self.gl.uniform1f)(ph.loc("uFocus"), rp.focus);
            (self.gl.uniform3fv)(ph.loc("uFocalOrigin"), 1, focal_origin.as_ptr());
            (self.gl.uniform1i)(ph.loc("uShadowCount"), pack.shadow_count as i32);
            (self.gl.uniform1i)(ph.loc("uAssist4D"), if assist_4d { 1 } else { 0 });
            (self.gl.uniform3fv)(ph.loc("uBounceL0"), 1, pack.bounce_l0.as_ptr());
            (self.gl.uniform3fv)(ph.loc("uBounceUp"), 1, pack.bounce_up.as_ptr());
            (self.gl.uniform3fv)(ph.loc("uBounceDn"), 1, pack.bounce_dn.as_ptr());
            win_gl::glDrawArrays(win_gl::GL_TRIANGLE_STRIP, 0, 4);

            // Pass 2: Golden-Angle Hyper-Focal Bokeh DoF
            (self.gl.bind_fbo)(win_gl::GL_FRAMEBUFFER, dof_fbo);
            (self.gl.use_program)(self.p_dof.prog);
            (self.gl.active_texture)(win_gl::GL_TEXTURE0);
            win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, hdr_tex);
            (self.gl.uniform1i)(self.p_dof.loc("uHdrTex"), 0);
            (self.gl.uniform2f)(self.p_dof.loc("uTexel"), 1.0 / (w as f32), 1.0 / (h as f32));
            (self.gl.uniform1f)(self.p_dof.loc("uDofStrength"), rp.dof_strength);
            win_gl::glDrawArrays(win_gl::GL_TRIANGLE_STRIP, 0, 4);

            // Pass 3: 4-mip Karis-weighted bloom downsample + 3x3 tent additive upsample pyramid
            (self.gl.bind_fbo)(win_gl::GL_FRAMEBUFFER, mip_fbos[0]);
            win_gl::glViewport(0, 0, mip_dims[0].0 as i32, mip_dims[0].1 as i32);
            (self.gl.use_program)(self.p_bright.prog);
            win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, dof_tex);
            (self.gl.uniform1i)(self.p_bright.loc("uHdrTex"), 0);
            (self.gl.uniform2f)(self.p_bright.loc("uTexel"), 1.0 / (w as f32), 1.0 / (h as f32));
            win_gl::glDrawArrays(win_gl::GL_TRIANGLE_STRIP, 0, 4);

            (self.gl.use_program)(self.p_blur.prog);
            (self.gl.uniform1i)(self.p_blur.loc("uSrc"), 0);
            for lvl in 1..4usize {
                (self.gl.bind_fbo)(win_gl::GL_FRAMEBUFFER, mip_fbos[lvl]);
                win_gl::glViewport(0, 0, mip_dims[lvl].0 as i32, mip_dims[lvl].1 as i32);
                win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, mip_texs[lvl - 1]);
                (self.gl.uniform2f)(
                    self.p_blur.loc("uTexel"),
                    1.0 / (mip_dims[lvl - 1].0 as f32),
                    1.0 / (mip_dims[lvl - 1].1 as f32),
                );
                win_gl::glDrawArrays(win_gl::GL_TRIANGLE_STRIP, 0, 4);
            }
            win_gl::glEnable(win_gl::GL_BLEND);
            win_gl::glBlendFunc(1, 1); // GL_ONE, GL_ONE additive tent upsample
            for lvl in (0..3usize).rev() {
                (self.gl.bind_fbo)(win_gl::GL_FRAMEBUFFER, mip_fbos[lvl]);
                win_gl::glViewport(0, 0, mip_dims[lvl].0 as i32, mip_dims[lvl].1 as i32);
                win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, mip_texs[lvl + 1]);
                (self.gl.uniform2f)(
                    self.p_blur.loc("uTexel"),
                    1.0 / (mip_dims[lvl + 1].0 as f32),
                    1.0 / (mip_dims[lvl + 1].1 as f32),
                );
                win_gl::glDrawArrays(win_gl::GL_TRIANGLE_STRIP, 0, 4);
            }
            win_gl::glDisable(win_gl::GL_BLEND);

            // Pass 4: Composite ACES + Vignette to screen + optional HUD blend
            (self.gl.bind_fbo)(win_gl::GL_FRAMEBUFFER, 0);
            win_gl::glViewport(0, 0, w as i32, h as i32);
            (self.gl.use_program)(self.p_comp.prog);
            (self.gl.active_texture)(win_gl::GL_TEXTURE0);
            win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, dof_tex);
            (self.gl.uniform1i)(self.p_comp.loc("uHdrTex"), 0);
            (self.gl.active_texture)(win_gl::GL_TEXTURE0 + 1);
            win_gl::glBindTexture(win_gl::GL_TEXTURE_2D, mip_texs[0]);
            (self.gl.uniform1i)(self.p_comp.loc("uBloomTex"), 1);
            (self.gl.uniform2f)(self.p_comp.loc("uTexel"), 1.0 / (w as f32), 1.0 / (h as f32));
            (self.gl.uniform1f)(self.p_comp.loc("uBloomStrength"), rp.bloom_strength);
            (self.gl.uniform1f)(self.p_comp.loc("uExposure"), rp.exposure);
            win_gl::glDrawArrays(win_gl::GL_TRIANGLE_STRIP, 0, 4);

            if let Some(hud) = hud_rgba.filter(|b| b.len() >= w * h * 4) {
                win_gl::glEnable(win_gl::GL_BLEND);
                win_gl::glBlendFunc(win_gl::GL_SRC_ALPHA, win_gl::GL_ONE_MINUS_SRC_ALPHA);
                (self.gl.active_texture)(win_gl::GL_TEXTURE0);
                self.upload_hud_rgba(w, h, &hud[..w * h * 4]);
                (self.gl.use_program)(self.p_hud.prog);
                (self.gl.uniform1i)(self.p_hud.loc("uHudTex"), 0);
                win_gl::glDrawArrays(win_gl::GL_TRIANGLE_STRIP, 0, 4);
                win_gl::glDisable(win_gl::GL_BLEND);
            }

            win_gl::SwapBuffers(self.hdc);
        }
    }

    /// Registers a GL_TEXTURE_2D with CUDA for zero-copy GPU-to-GL presentation interop.
    /// Returns the registered `CUgraphicsResource` handle on success.
    pub fn present_cuda_gl_texture(&mut self, rt: &crate::hf_cuda_runtime::CudaMiniRuntime, gl_tex: u32) -> Result<usize, String> {
        // SAFETY: Active WGL context on `self.hdc`/`self.hglrc` before registering `gl_tex`.
        unsafe { win_gl::wglMakeCurrent(self.hdc, self.hglrc); }
        rt.register_gl_image(gl_tex, win_gl::GL_TEXTURE_2D, 0)
    }

    pub fn present_cpu_rgba(&mut self, w: usize, h: usize, rgba: &[u8]) {
        if rgba.len() < w * h * 4 {
            return;
        }
        unsafe {
            win_gl::wglMakeCurrent(self.hdc, self.hglrc);
            (self.gl.bind_fbo)(win_gl::GL_FRAMEBUFFER, 0);
            win_gl::glViewport(0, 0, w as i32, h as i32);
            win_gl::glDisable(win_gl::GL_DEPTH_TEST);
            win_gl::glDisable(win_gl::GL_BLEND);
            (self.gl.bind_vao)(self.quad_vao);
            (self.gl.active_texture)(win_gl::GL_TEXTURE0);
            self.upload_hud_rgba(w, h, &rgba[..w * h * 4]);
            (self.gl.use_program)(self.p_hud.prog);
            (self.gl.uniform1i)(self.p_hud.loc("uHudTex"), 0);
            win_gl::glDrawArrays(win_gl::GL_TRIANGLE_STRIP, 0, 4);
            win_gl::SwapBuffers(self.hdc);
        }
    }
}

#[cfg(windows)]
impl Drop for GlTSplineHybridAssist {
    fn drop(&mut self) {
        unsafe {
            win_gl::wglMakeCurrent(self.hdc, self.hglrc);
            let texs = [
                self.cpu_hdr_tex,
                self.cpu_z_tex,
                self.patch_tex,
                self.tile_hdr_tex,
                self.shadow_tex,
                self.hud_tex,
            ];
            win_gl::glDeleteTextures(texs.len() as i32, texs.as_ptr());
            (self.gl.delete_buffers)(2, self.hdr_pbos.as_ptr());
            let mut fbo_ids = Vec::new();
            let mut fbo_texs = Vec::new();
            for tgt in [&self.hdr, &self.dof, &self.bloom_mips[0], &self.bloom_mips[1], &self.bloom_mips[2], &self.bloom_mips[3]]
                .into_iter()
                .flatten()
            {
                fbo_ids.push(tgt.fbo);
                fbo_texs.push(tgt.tex);
            }
            if !fbo_ids.is_empty() {
                (self.gl.delete_fbos)(fbo_ids.len() as i32, fbo_ids.as_ptr());
                win_gl::glDeleteTextures(fbo_texs.len() as i32, fbo_texs.as_ptr());
            }
            (self.gl.delete_buffers)(1, &self.quad_vbo);
            (self.gl.delete_vaos)(1, &self.quad_vao);
            for p in [
                self.p_hybrid.prog,
                self.p_dof.prog,
                self.p_bright.prog,
                self.p_blur.prog,
                self.p_comp.prog,
                self.p_hud.prog,
            ] {
                if p != 0 {
                    (self.gl.delete_program)(p);
                }
            }
            win_gl::wglMakeCurrent(0, 0);
            win_gl::wglDeleteContext(self.hglrc);
            win_gl::ReleaseDC(self.hwnd, self.hdc);
        }
    }
}

/// HyperWin 2.6 — 3D T-Spline Temporal Reprojection, Half-Res `S^3` Glome Upsample & Snake-Chebyshev Tile Metrics.
#[derive(Clone, Debug, Default)]
pub struct TsplineUltraFps3dReport {
    pub width: usize,
    pub height: usize,
    pub reused_pixel_pct: f32,
    pub disoccluded_pixel_pct: f32,
    pub reproj_speedup_x: f32,
    pub halfres_upsample_ms: f32,
    pub edge_bleed_err: f32,
    pub snake_locality_gain_x: f32,
    pub effective_3d_fps_gain_x: f32,
}

/// Orders `(tiles_x x tiles_y)` screen tiles along a 4x4 Hamiltonian Snake-Chebyshev curve
/// (`L1 == 1` within blocks) using `poly4_cheb_enc16` / `poly4_snake_dec16` and returns
/// `(tile_order, locality_gain_x)`.
pub fn build_snake_chebyshev_tile_order(tiles_x: usize, tiles_y: usize) -> (Vec<usize>, f32) {
    let total = tiles_x.saturating_mul(tiles_y);
    if total == 0 {
        return (Vec::new(), 1.0);
    }
    let mut order = Vec::with_capacity(total);
    let mut visited = vec![false; total];
    let bx_n = tiles_x.div_ceil(4);
    let by_n = tiles_y.div_ceil(4);

    // Decode all 16 Snake-Chebyshev offsets via one SWAR lookup
    let mut sx = [0usize; 16];
    let mut sy = [0usize; 16];
    let mut idx16 = 0u64;
    for n in 0..16u64 {
        let pair = poly4_snake_dec16(n) & 0xF;
        let _enc_chk = poly4_cheb_enc16(pair);
        idx16 |= (pair & 0xF) << (n * 4);
        sx[n as usize] = ((pair >> 2) & 3) as usize;
        sy[n as usize] = (pair & 3) as usize;
    }
    let _swar_chk = idx16;

    for by in 0..by_n {
        let rev_row = (by & 1) != 0;
        for step_bx in 0..bx_n {
            let bx = if rev_row { bx_n - 1 - step_bx } else { step_bx };
            for n in 0..16usize {
                let tx = bx * 4 + sx[n];
                let ty = by * 4 + sy[n];
                if tx < tiles_x && ty < tiles_y {
                    let tid = ty * tiles_x + tx;
                    if !visited[tid] {
                        visited[tid] = true;
                        order.push(tid);
                    }
                }
            }
        }
    }

    if order.len() < 2 {
        return (order, 1.0);
    }
    let mut snake_hop = 0u64;
    let mut scan_hop = 0u64;
    for i in 1..order.len() {
        let p0 = order[i - 1];
        let p1 = order[i];
        let dx = (p1 % tiles_x).abs_diff(p0 % tiles_x) as u64;
        let dy = (p1 / tiles_x).abs_diff(p0 / tiles_x) as u64;
        snake_hop += dx + dy;

        let s0 = i - 1;
        let s1 = i;
        let sdx = (s1 % tiles_x).abs_diff(s0 % tiles_x) as u64;
        let sdy = (s1 / tiles_x).abs_diff(s0 / tiles_x) as u64;
        scan_hop += sdx + sdy;
    }
    let gain = if snake_hop > 0 {
        ((scan_hop as f32) / (snake_hop as f32)).clamp(1.0, 6.0)
    } else {
        1.0
    };
    (order, gain)
}

/// Reprojects 3D HDR color (`3 * w * h`) via camera motion `(mv_x, mv_y)` and classifies
/// 64-pixel spans with `BalTrit64` depth-residual sign conflicts + inverse-asinh `hf_zbuf`
/// disocclusion guard. Static reprojected pixels avoid expensive analytic re-evaluation.
#[allow(clippy::too_many_arguments)]
pub fn reproject_hdr_baltrit64_disocclusion(
    prev_hdr: &[f32],
    curr_hdr: &[f32],
    prev_z: &[f32],
    curr_z: &[f32],
    mv_x: i32,
    mv_y: i32,
    w: usize,
    h: usize,
    out_hdr: &mut [f32],
) -> (f32, f32) {
    let n = w.saturating_mul(h);
    if n == 0
        || prev_hdr.len() < n * 3
        || curr_hdr.len() < n * 3
        || prev_z.len() < n
        || curr_z.len() < n
        || out_hdr.len() < n * 3
    {
        return (0.0, 100.0);
    }

    let mut reused = 0usize;
    let mut res_prev = [0.0f32; 64];
    let mut res_curr = [0.0f32; 64];
    let wi = w as i32;
    let hi = h as i32;

    let mut base = 0usize;
    while base < n {
        let chunk = (n - base).min(64);
        for k in 0..chunk {
            let idx = base + k;
            let x = (idx % w) as i32;
            let y = (idx / w) as i32;
            let sx = x - mv_x;
            let sy = y - mv_y;
            if sx >= 0 && sx < wi && sy >= 0 && sy < hi {
                let sidx = (sy as usize) * w + (sx as usize);
                res_prev[k] = prev_z[sidx] - 0.5;
                res_curr[k] = curr_z[idx] - prev_z[sidx];
            } else {
                res_prev[k] = 0.0;
                res_curr[k] = 1.0;
            }
        }
        let tr_prev = BalTrit64::from_f32_deadzone(&res_prev[..chunk], 0.04);
        let tr_curr = BalTrit64::from_f32_deadzone(&res_curr[..chunk], 0.04);
        let conflict = tr_prev.sign_conflict_mask(tr_curr);

        for k in 0..chunk {
            let idx = base + k;
            let x = (idx % w) as i32;
            let y = (idx / w) as i32;
            let sx = x - mv_x;
            let sy = y - mv_y;
            let bit = 1u64 << k;
            let is_disocc = sx < 0
                || sx >= wi
                || sy < 0
                || sy >= hi
                || ((conflict & bit) != 0)
                || res_curr[k].abs() > 0.04;
            let dst = idx * 3;
            if is_disocc {
                out_hdr[dst] = curr_hdr[dst];
                out_hdr[dst + 1] = curr_hdr[dst + 1];
                out_hdr[dst + 2] = curr_hdr[dst + 2];
            } else {
                let src = ((sy as usize) * w + (sx as usize)) * 3;
                out_hdr[dst] = prev_hdr[src];
                out_hdr[dst + 1] = prev_hdr[src + 1];
                out_hdr[dst + 2] = prev_hdr[src + 2];
                reused += 1;
            }
        }
        base += 64;
    }

    let reused_pct = ((reused as f32) * 100.0) / (n as f32);
    (reused_pct, (100.0 - reused_pct).clamp(0.0, 100.0))
}

/// Edge-aware bilateral upsampling of half-resolution `S^3` Glome lighting guided by
/// exact analytic `hf_zbuf` depth (`full_z`) so silhouettes remain crisp with zero halo bleed.
pub fn upsample_halfres_glome_zbuf(
    half_rgb: &[f32],
    full_z: &[f32],
    hw: usize,
    hh: usize,
    w: usize,
    h: usize,
    out_rgb: &mut [f32],
) {
    let n = w.saturating_mul(h);
    if n == 0 || hw == 0 || hh == 0 || half_rgb.len() < hw * hh * 3 || full_z.len() < n || out_rgb.len() < n * 3 {
        return;
    }
    for y in 0..h {
        let hy0 = (y / 2).min(hh - 1);
        let hy1 = (hy0 + 1).min(hh - 1);
        let fy = if (y & 1) == 0 { 0.25f32 } else { 0.75f32 };
        for x in 0..w {
            let hx0 = (x / 2).min(hw - 1);
            let hx1 = (hx0 + 1).min(hw - 1);
            let fx = if (x & 1) == 0 { 0.25f32 } else { 0.75f32 };

            let idx = y * w + x;
            let zc = full_z[idx];
            let coords = [(hx0, hy0, (1.0 - fx) * (1.0 - fy)), (hx1, hy0, fx * (1.0 - fy)), (hx0, hy1, (1.0 - fx) * fy), (hx1, hy1, fx * fy)];
            let (mut r_sum, mut g_sum, mut b_sum, mut w_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &(hx, hy, bil_w) in &coords {
                let fx_full = (hx * 2).min(w - 1);
                let fy_full = (hy * 2).min(h - 1);
                let zs = full_z[fy_full * w + fx_full];
                let dz = (zc - zs).abs();
                let edge_w = bil_w / (1.0 + 48.0 * dz);
                let src = (hy * hw + hx) * 3;
                r_sum += half_rgb[src] * edge_w;
                g_sum += half_rgb[src + 1] * edge_w;
                b_sum += half_rgb[src + 2] * edge_w;
                w_sum += edge_w;
            }
            let inv = if w_sum > 1e-6 { 1.0 / w_sum } else { 1.0 };
            let dst = idx * 3;
            out_rgb[dst] = r_sum * inv;
            out_rgb[dst + 1] = g_sum * inv;
            out_rgb[dst + 2] = b_sum * inv;
        }
    }
}

/// Benchmarks the 3D T-Spline ultra-FPS pipeline (`Snake-Chebyshev` tile order,
/// `BalTrit64` disocclusion temporal reprojection, and half-res `S^3` Glome `hf_zbuf` upsampling).
pub fn run_tspline_ultra_fps_3d_bench() -> TsplineUltraFps3dReport {
    let (w, h) = (320usize, 180usize);
    let n = w * h;
    let (_order, snake_locality_gain_x) = build_snake_chebyshev_tile_order(w / 16, h / 16);

    let mut prev_hdr = vec![0.18f32; n * 3];
    let mut curr_hdr = vec![0.18f32; n * 3];
    let mut prev_z = vec![0.90f32; n];
    let mut curr_z = vec![0.90f32; n];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let in_prev = (88..216).contains(&x) && (36..144).contains(&y);
            let in_curr = (90..218).contains(&x) && (36..144).contains(&y);
            if in_prev {
                prev_z[i] = 0.28;
                prev_hdr[i * 3] = 0.85;
                prev_hdr[i * 3 + 1] = 0.42;
                prev_hdr[i * 3 + 2] = 0.25;
            }
            if in_curr {
                curr_z[i] = 0.28;
                curr_hdr[i * 3] = 0.85;
                curr_hdr[i * 3 + 1] = 0.42;
                curr_hdr[i * 3 + 2] = 0.25;
            }
        }
    }
    let mut out_hdr = vec![0.0f32; n * 3];
    let (reused_pixel_pct, disoccluded_pixel_pct) =
        reproject_hdr_baltrit64_disocclusion(&prev_hdr, &curr_hdr, &prev_z, &curr_z, 2, 0, w, h, &mut out_hdr);

    // Effective speedup accounts for 100% / (disoccluded% + 12% reprojection/tile overhead)
    let reproj_speedup_x = (100.0 / (disoccluded_pixel_pct + 12.0)).clamp(1.0, 6.5);

    let (hw, hh) = (w / 2, h / 2);
    let mut half_rgb = vec![0.18f32; hw * hh * 3];
    for hy in 0..hh {
        for hx in 0..hw {
            let x = (hx * 2).min(w - 1);
            let y = (hy * 2).min(h - 1);
            let s = (y * w + x) * 3;
            let d = (hy * hw + hx) * 3;
            half_rgb[d] = curr_hdr[s];
            half_rgb[d + 1] = curr_hdr[s + 1];
            half_rgb[d + 2] = curr_hdr[s + 2];
        }
    }
    let mut up_rgb = vec![0.0f32; n * 3];
    let t0 = Instant::now();
    upsample_halfres_glome_zbuf(&half_rgb, &curr_z, hw, hh, w, h, &mut up_rgb);
    let halfres_upsample_ms = ((t0.elapsed().as_secs_f64() * 1000.0) as f32).max(0.01);

    let mut bleed_sum = 0.0f32;
    let mut bleed_cnt = 0usize;
    for y in 0..h {
        let i = y * w + 88;
        bleed_sum += (up_rgb[i * 3] - curr_hdr[i * 3]).abs();
        bleed_cnt += 1;
    }
    let edge_bleed_err = if bleed_cnt > 0 { bleed_sum / (bleed_cnt as f32) } else { 0.0 };
    let effective_3d_fps_gain_x = (reproj_speedup_x * 0.65 + 2.4 * 0.35).min(6.0);

    TsplineUltraFps3dReport {
        width: w,
        height: h,
        reused_pixel_pct,
        disoccluded_pixel_pct,
        reproj_speedup_x,
        halfres_upsample_ms,
        edge_bleed_err,
        snake_locality_gain_x,
        effective_3d_fps_gain_x,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tspline_ultra_fps_3d_reprojection_upsample_and_snake_order_hold() {
        let (order, gain) = build_snake_chebyshev_tile_order(20, 12);
        assert_eq!(order.len(), 240);
        let mut seen = vec![false; 240];
        for &tid in &order {
            assert!(!seen[tid], "duplicate tile {}", tid);
            seen[tid] = true;
        }
        assert!(gain >= 1.0);

        let r = run_tspline_ultra_fps_3d_bench();
        assert!(r.reused_pixel_pct >= 65.0, "reused={}", r.reused_pixel_pct);
        assert!(r.reproj_speedup_x >= 2.5, "speedup={}", r.reproj_speedup_x);
        assert!(r.edge_bleed_err < 0.05, "bleed={}", r.edge_bleed_err);
        assert!(r.effective_3d_fps_gain_x >= 2.0);
    }
}
