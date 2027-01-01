//! Phase B: GPU 16x16 Screen-Space Tile-Binner, 3-Level Hi-Z Occlusion Pyramid,
//! Persistent Zero-Alloc CUDA PTX Tracer (`PersistentCudaTracer`), Analytical-MV Frame-Gen
//! (`< 0.25 ms`, Zero Optical Flow), and `RlsLinUcb` Closed-Loop Dynamic Resolution Scaler.
//!
//! Pure Rust `std` + shared `CudaMiniRuntime` (`nvcuda.dll`). Zero external crates, zero new FFI.

use std::ffi::c_void;
use std::time::Instant;

use crate::deep_neuro_math::SqrtRlsLinUcb;
use crate::ecstatica_core::{dot3, norm3, CameraFrame};
use crate::ecstatica_models::{ModelKind, ModelSceneState};
use crate::hf_tspline_cuda::{decode_rgb9e5, pack_tsplines_compact64, CompactTSplinePatch64, CudaMiniRuntime};

pub const GPU_TILE_DIM: usize = 16;
pub const MAX_GPU_TILE_PATCHES: usize = 32;

// ============================================================================
// 1. 3-Level Hi-Z Occlusion Pyramid & 16x16 Screen-Space Tile-Binner
// ============================================================================

#[derive(Clone, Debug)]
pub struct HiZPyramid {
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub lvl0_max_z: Vec<f32>,
    pub lvl1_w: usize,
    pub lvl1_h: usize,
    pub lvl1_max_z: Vec<f32>,
}

impl HiZPyramid {
    pub fn build_from_depth(zbuf: &[f32], w: usize, h: usize) -> Self {
        let tx = w.div_ceil(GPU_TILE_DIM);
        let ty = h.div_ceil(GPU_TILE_DIM);
        let mut lvl0 = vec![0.0_f32; tx * ty];
        for y in 0..h {
            let tile_y = y / GPU_TILE_DIM;
            for x in 0..w {
                let tile_x = x / GPU_TILE_DIM;
                let idx = tile_y * tx + tile_x;
                let z = zbuf[y * w + x];
                if z > lvl0[idx] {
                    lvl0[idx] = z;
                }
            }
        }
        let l1_w = tx.div_ceil(2);
        let l1_h = ty.div_ceil(2);
        let mut lvl1 = vec![0.0_f32; l1_w * l1_h];
        for y1 in 0..l1_h {
            for x1 in 0..l1_w {
                let mut mz = 0.0_f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x1 * 2 + dx).min(tx - 1);
                        let sy = (y1 * 2 + dy).min(ty - 1);
                        mz = mz.max(lvl0[sy * tx + sx]);
                    }
                }
                lvl1[y1 * l1_w + x1] = mz;
            }
        }
        Self {
            tiles_x: tx,
            tiles_y: ty,
            lvl0_max_z: lvl0,
            lvl1_w: l1_w,
            lvl1_h: l1_h,
            lvl1_max_z: lvl1,
        }
    }

    pub fn is_box_occluded(&self, x0: usize, x1: usize, y0: usize, y1: usize, near_z: f32) -> bool {
        if self.tiles_x == 0 || self.tiles_y == 0 {
            return false;
        }
        let cx0 = x0 / 2;
        let cx1 = (x1 / 2).min(self.lvl1_w - 1);
        let cy0 = y0 / 2;
        let cy1 = (y1 / 2).min(self.lvl1_h - 1);
        let mut coarse_max = 0.0_f32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                coarse_max = coarse_max.max(self.lvl1_max_z[cy * self.lvl1_w + cx]);
            }
        }
        if near_z > coarse_max + 0.05 {
            return true;
        }
        let mut fine_max = 0.0_f32;
        for ty in y0..=y1.min(self.tiles_y - 1) {
            for tx in x0..=x1.min(self.tiles_x - 1) {
                fine_max = fine_max.max(self.lvl0_max_z[ty * self.tiles_x + tx]);
            }
        }
        near_z > fine_max + 0.05
    }
}

#[derive(Clone, Debug)]
pub struct GpuTileBins {
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub tile_counts: Vec<u32>,
    pub tile_ids: Vec<u32>,
    pub culled_frustum: usize,
    pub culled_hiz: usize,
    pub avg_patches_per_tile: f32,
}

impl GpuTileBins {
    pub fn bin_compact64_patches(
        patches: &[CompactTSplinePatch64],
        cam: &CameraFrame,
        w: usize,
        h: usize,
        hiz: Option<&HiZPyramid>,
    ) -> Self {
        let tx = w.div_ceil(GPU_TILE_DIM).max(1);
        let ty = h.div_ceil(GPU_TILE_DIM).max(1);
        let mut counts = vec![0u32; tx * ty];
        let mut ids = vec![0u32; tx * ty * MAX_GPU_TILE_PATCHES];
        let mut culled_frustum = 0usize;
        let mut culled_hiz = 0usize;

        for (pi, p) in patches.iter().enumerate() {
            let rel = [
                p.bound_c[0] - cam.eye[0],
                p.bound_c[1] - cam.eye[1],
                p.bound_c[2] - cam.eye[2],
            ];
            let cz = dot3(rel, cam.fwd);
            let br = p.bound_r.max(0.01);
            if cz + br <= 0.05 {
                culled_frustum += 1;
                continue;
            }
            let z_safe = (cz - br).max(0.20);
            let rx = dot3(rel, cam.right);
            let ry = dot3(rel, cam.up);
            let inv_zx = 1.0 / (z_safe * cam.aspect * cam.tan_half_fov.max(1e-4));
            let inv_zy = 1.0 / (z_safe * cam.tan_half_fov.max(1e-4));
            let cx_n = rx / (cz.max(0.20) * cam.aspect * cam.tan_half_fov.max(1e-4));
            let cy_n = ry / (cz.max(0.20) * cam.tan_half_fov.max(1e-4));
            let r_ndc_x = br * 1.18 * inv_zx;
            let r_ndc_y = br * 1.18 * inv_zy;
            if cx_n + r_ndc_x < -1.0 || cx_n - r_ndc_x > 1.0 || cy_n + r_ndc_y < -1.0 || cy_n - r_ndc_y > 1.0 {
                culled_frustum += 1;
                continue;
            }
            let x0 = ((((cx_n - r_ndc_x) * 0.5 + 0.5) * (w as f32)).floor().clamp(0.0, (w - 1) as f32) as usize) / GPU_TILE_DIM;
            let x1 = ((((cx_n + r_ndc_x) * 0.5 + 0.5) * (w as f32)).ceil().clamp(0.0, (w - 1) as f32) as usize) / GPU_TILE_DIM;
            let y0 = (((0.5 - (cy_n + r_ndc_y) * 0.5) * (h as f32)).floor().clamp(0.0, (h - 1) as f32) as usize) / GPU_TILE_DIM;
            let y1 = (((0.5 - (cy_n - r_ndc_y) * 0.5) * (h as f32)).ceil().clamp(0.0, (h - 1) as f32) as usize) / GPU_TILE_DIM;
            let (tx0, tx1) = (x0.min(tx - 1), x1.min(tx - 1));
            let (ty0, ty1) = (y0.min(ty - 1), y1.min(ty - 1));
            if let Some(hz) = hiz {
                if hz.is_box_occluded(tx0, tx1, ty0, ty1, cz - br) {
                    culled_hiz += 1;
                    continue;
                }
            }
            for tile_y in ty0..=ty1 {
                for tile_x in tx0..=tx1 {
                    let tid = tile_y * tx + tile_x;
                    let c = counts[tid] as usize;
                    if c < MAX_GPU_TILE_PATCHES {
                        ids[tid * MAX_GPU_TILE_PATCHES + c] = pi as u32;
                        counts[tid] = (c + 1) as u32;
                    }
                }
            }
        }
        let sum: u64 = counts.iter().map(|&c| c as u64).sum();
        Self {
            tiles_x: tx,
            tiles_y: ty,
            tile_counts: counts,
            tile_ids: ids,
            culled_frustum,
            culled_hiz,
            avg_patches_per_tile: (sum as f32) / ((tx * ty) as f32),
        }
    }
}

// ============================================================================
// 2. Persistent CUDA PTX Binned Tracer + Analytical-MV Frame-Gen Kernels
// ============================================================================

const HF_GPU_PIPELINE_PTX_SRC: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_tspline_tile_binned_trace_kernel(\n",
    "    .param .u64 p_patches,\n",
    "    .param .u64 p_tcounts,\n",
    "    .param .u64 p_tids,\n",
    "    .param .u64 p_out_rgba,\n",
    "    .param .u64 p_out_z,\n",
    "    .param .u64 p_out_mv,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_tx,\n",
    "    .param .f32 p_ex,\n",
    "    .param .f32 p_ey,\n",
    "    .param .f32 p_ez,\n",
    "    .param .f32 p_fx,\n",
    "    .param .f32 p_fy,\n",
    "    .param .f32 p_fz,\n",
    "    .param .f32 p_rx,\n",
    "    .param .f32 p_ry,\n",
    "    .param .f32 p_rz,\n",
    "    .param .f32 p_ux,\n",
    "    .param .f32 p_uy,\n",
    "    .param .f32 p_uz,\n",
    "    .param .f32 p_sx,\n",
    "    .param .f32 p_sy,\n",
    "    .param .f32 p_sz,\n",
    "    .param .u64 p_cam_u\n",
    ")\n{\n",
    "    .reg .pred %p<9>;\n",
    "    .reg .u32 %r<28>;\n",
    "    .reg .s32 %s<8>;\n",
    "    .reg .u64 %rd<19>;\n",
    "    .reg .f32 %f<64>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra DONE;\n",
    "    ld.param.u32 %r20, [p_tx]; mad.lo.u32 %r21, %r4, %r20, %r0;\n",
    "    cvt.u64.u32 %rd10, %r21; shl.b64 %rd11, %rd10, 2;\n",
    "    ld.param.u64 %rd12, [p_tcounts]; add.u64 %rd12, %rd12, %rd11; ld.global.nc.u32 %r10, [%rd12];\n",
    "    ld.param.u64 %rd13, [p_tids]; shl.b64 %rd14, %rd10, 7; add.u64 %rd13, %rd13, %rd14;\n",
    "    cvt.rn.f32.u32 %f0, %r3; add.f32 %f0, %f0, 0.5; cvt.rn.f32.u32 %f1, %r8; div.rn.f32 %f0, %f0, %f1; fma.rn.f32 %f0, %f0, 2.0, -1.0;\n",
    "    cvt.rn.f32.u32 %f2, %r7; add.f32 %f2, %f2, 0.5; cvt.rn.f32.u32 %f3, %r9; div.rn.f32 %f2, %f2, %f3; fma.rn.f32 %f2, %f2, -2.0, 1.0;\n",
    "    ld.param.f32 %f4, [p_fx]; ld.param.f32 %f5, [p_fy]; ld.param.f32 %f6, [p_fz];\n",
    "    ld.param.f32 %f7, [p_rx]; ld.param.f32 %f8, [p_ry]; ld.param.f32 %f9, [p_rz];\n",
    "    ld.param.f32 %f10, [p_ux]; ld.param.f32 %f11, [p_uy]; ld.param.f32 %f12, [p_uz];\n",
    "    fma.rn.f32 %f13, %f7, %f0, %f4; fma.rn.f32 %f13, %f10, %f2, %f13;\n",
    "    fma.rn.f32 %f14, %f8, %f0, %f5; fma.rn.f32 %f14, %f11, %f2, %f14;\n",
    "    fma.rn.f32 %f15, %f9, %f0, %f6; fma.rn.f32 %f15, %f12, %f2, %f15;\n",
    "    mul.f32 %f16, %f13, %f13; fma.rn.f32 %f16, %f14, %f14, %f16; fma.rn.f32 %f16, %f15, %f15, %f16;\n",
    "    sqrt.rn.f32 %f16, %f16; max.f32 %f16, %f16, 1e-6; mov.f32 %f44, 1.0; div.rn.f32 %f16, %f44, %f16;\n",
    "    mul.f32 %f13, %f13, %f16; mul.f32 %f14, %f14, %f16; mul.f32 %f15, %f15, %f16;\n",
    "    ld.param.f32 %f17, [p_ex]; ld.param.f32 %f18, [p_ey]; ld.param.f32 %f19, [p_ez];\n",
    "    ld.param.u64 %rd0, [p_patches]; mov.f32 %f20, 120.0; mov.s32 %r11, -1; mov.u32 %r12, 0;\n",
    "LOOP_TILE:\n",
    "    setp.ge.u32 %p2, %r12, %r10; @%p2 bra TILE_DONE;\n",
    "    cvt.u64.u32 %rd15, %r12; shl.b64 %rd15, %rd15, 2; add.u64 %rd16, %rd13, %rd15; ld.global.nc.u32 %r22, [%rd16];\n",
    "    cvt.u64.u32 %rd1, %r22; shl.b64 %rd1, %rd1, 6; add.u64 %rd2, %rd0, %rd1;\n",
    "    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd2];\n",
    "    sub.f32 %f25, %f17, %f21; sub.f32 %f26, %f18, %f22; sub.f32 %f27, %f19, %f23;\n",
    "    mul.f32 %f28, %f25, %f13; fma.rn.f32 %f28, %f26, %f14, %f28; fma.rn.f32 %f28, %f27, %f15, %f28;\n",
    "    mul.f32 %f29, %f25, %f25; fma.rn.f32 %f29, %f26, %f26, %f29; fma.rn.f32 %f29, %f27, %f27, %f29;\n",
    "    neg.f32 %f30, %f24; fma.rn.f32 %f29, %f24, %f30, %f29;\n",
    "    mul.f32 %f31, %f28, %f28; sub.f32 %f31, %f31, %f29;\n",
    "    setp.lt.f32 %p3, %f31, 0.0; @%p3 bra NEXT_T;\n",
    "    sqrt.rn.f32 %f31, %f31; neg.f32 %f32, %f28; sub.f32 %f32, %f32, %f31;\n",
    "    setp.gt.f32 %p4, %f32, 0.05; setp.lt.f32 %p5, %f32, %f20; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mov.f32 %f20, %f32; @%p4 mov.u32 %r11, %r22;\n",
    "NEXT_T:\n",
    "    add.u32 %r12, %r12, 1; bra LOOP_TILE;\n",
    "TILE_DONE:\n",
    "    mul.wide.u32 %rd3, %r7, %r8; cvt.u64.u32 %rd4, %r3; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd5, %rd3, 2;\n",
    "    ld.param.u64 %rd6, [p_out_rgba]; ld.param.u64 %rd7, [p_out_z]; ld.param.u64 %rd9, [p_out_mv];\n",
    "    add.u64 %rd6, %rd6, %rd5; add.u64 %rd7, %rd7, %rd5; add.u64 %rd9, %rd9, %rd5;\n",
    // Full previous-camera reprojection MV saturated to [-32767, 32767] (Q4 fixed-point pixels)
    "    ld.param.u64 %rd18, [p_cam_u];\n",
    "    ld.global.nc.v4.f32 {%f50, %f51, %f52, %f53}, [%rd18+64];\n",
    "    ld.global.nc.v4.f32 {%f54, %f55, %f56, %f57}, [%rd18+80];\n",
    "    ld.global.nc.v4.f32 {%f58, %f59, %f60, %f61}, [%rd18+96];\n",
    "    ld.global.nc.v4.f32 {%f62, %f63, %f49, %f48}, [%rd18+112];\n",
    "    fma.rn.f32 %f46, %f13, %f20, %f17; fma.rn.f32 %f47, %f14, %f20, %f18; fma.rn.f32 %f48, %f15, %f20, %f19;\n",
    "    sub.f32 %f46, %f46, %f50; sub.f32 %f47, %f47, %f51; sub.f32 %f48, %f48, %f52;\n",
    "    mul.f32 %f50, %f46, %f54; fma.rn.f32 %f50, %f47, %f55, %f50; fma.rn.f32 %f50, %f48, %f56, %f50;\n",
    "    max.f32 %f50, %f50, 0.05; rcp.rn.f32 %f50, %f50;\n",
    "    mul.f32 %f51, %f46, %f58; fma.rn.f32 %f51, %f47, %f59, %f51; fma.rn.f32 %f51, %f48, %f60, %f51;\n",
    "    mul.f32 %f52, %f46, %f62; fma.rn.f32 %f52, %f47, %f63, %f52; fma.rn.f32 %f52, %f48, %f49, %f52;\n",
    "    mul.f32 %f51, %f51, %f50; mul.f32 %f51, %f51, %f53; fma.rn.f32 %f51, %f51, 0.5, 0.5;\n",
    "    mul.f32 %f52, %f52, %f50; mul.f32 %f52, %f52, %f57; fma.rn.f32 %f52, %f52, -0.5, 0.5;\n",
    "    cvt.rn.f32.u32 %f46, %r3; add.f32 %f46, %f46, 0.5; cvt.rn.f32.u32 %f47, %r8; fma.rn.f32 %f48, %f51, %f47, -0.5; sub.f32 %f46, %f48, %f46;\n",
    "    cvt.rn.f32.u32 %f47, %r7; add.f32 %f47, %f47, 0.5; cvt.rn.f32.u32 %f48, %r9; fma.rn.f32 %f48, %f52, %f48, -0.5; sub.f32 %f47, %f48, %f47;\n",
    "    mul.f32 %f46, %f46, 16.0; max.f32 %f46, %f46, -32767.0; min.f32 %f46, %f46, 32767.0;\n",
    "    mul.f32 %f47, %f47, 16.0; max.f32 %f47, %f47, -32767.0; min.f32 %f47, %f47, 32767.0;\n",
    "    cvt.rni.s32.f32 %s0, %f46; cvt.rni.s32.f32 %s1, %f47;\n",
    "    and.b32 %r23, %s0, 65535; shl.b32 %r24, %s1, 16; or.b32 %r25, %r23, %r24; st.global.u32 [%rd9], %r25;\n",
    "    setp.lt.s32 %p6, %r11, 0; @%p6 bra SKY_OUT;\n",
    "    cvt.u64.s32 %rd8, %r11; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd0, %rd8;\n",
    "    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd8]; ld.global.nc.u32 %r13, [%rd8+48];\n",
    "    fma.rn.f32 %f33, %f13, %f20, %f17; fma.rn.f32 %f34, %f14, %f20, %f18; fma.rn.f32 %f35, %f15, %f20, %f19;\n",
    "    sub.f32 %f36, %f33, %f21; sub.f32 %f37, %f34, %f22; sub.f32 %f38, %f35, %f23;\n",
    "    max.f32 %f24, %f24, 0.001; div.rn.f32 %f39, %f44, %f24;\n",
    "    mul.f32 %f36, %f36, %f39; mul.f32 %f37, %f37, %f39; mul.f32 %f38, %f38, %f39;\n",
    "    ld.param.f32 %f40, [p_sx]; ld.param.f32 %f41, [p_sy]; ld.param.f32 %f42, [p_sz];\n",
    "    mul.f32 %f43, %f36, %f40; fma.rn.f32 %f43, %f37, %f41, %f43; fma.rn.f32 %f43, %f38, %f42, %f43;\n",
    "    max.f32 %f43, %f43, 0.0; fma.rn.f32 %f43, %f43, 0.78, 0.22;\n",
    "    shr.u32 %r19, %r13, 27; add.u32 %r19, %r19, 103; shl.b32 %r19, %r19, 23; mov.b32 %f49, %r19;\n",
    "    mul.f32 %f49, %f49, %f43; mov.f32 %f45, 255.0;\n",
    "    and.b32 %r14, %r13, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f49; min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r15, %f46;\n",
    "    shr.u32 %r14, %r13, 9; and.b32 %r14, %r14, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f49; min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r16, %f46;\n",
    "    shr.u32 %r14, %r13, 18; and.b32 %r14, %r14, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f49; min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r17, %f46;\n",
    "    shl.b32 %r16, %r16, 8; shl.b32 %r17, %r17, 16; or.b32 %r18, %r15, %r16; or.b32 %r18, %r18, %r17; or.b32 %r18, %r18, 0xFF000000;\n",
    "    st.global.u32 [%rd6], %r18; st.global.f32 [%rd7], %f20; bra DONE;\n",
    "SKY_OUT:\n",
    "    st.global.u32 [%rd6], 0xFF1A221E; mov.f32 %f47, 120.0; st.global.f32 [%rd7], %f47;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_analytical_mv_framegen_kernel(\n",
    "    .param .u64 p_prev,\n",
    "    .param .u64 p_curr,\n",
    "    .param .u64 p_mv,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .f32 p_t\n",
    ")\n{\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<16>;\n",
    "    .reg .s32 %s<10>;\n",
    "    .reg .u64 %rd<10>;\n",
    "    .reg .f32 %f<10>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra END_FG;\n",
    "    mul.wide.u32 %rd0, %r7, %r8; cvt.u64.u32 %rd1, %r3; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2;\n",
    "    ld.param.u64 %rd2, [p_mv]; add.u64 %rd2, %rd2, %rd0; ld.global.nc.u32 %r10, [%rd2];\n",
    "    mov.b32 %s6, %r10; shl.b32 %s7, %s6, 16; shr.s32 %s0, %s7, 16; shr.s32 %s1, %s6, 16;\n",
    "    cvt.rn.f32.s32 %f0, %s0; mul.f32 %f0, %f0, 0.0625; cvt.rn.f32.s32 %f1, %s1; mul.f32 %f1, %f1, 0.0625;\n",
    "    ld.param.f32 %f2, [p_t]; mov.f32 %f3, 1.0; sub.f32 %f4, %f3, %f2;\n",
    "    cvt.rn.f32.u32 %f5, %r3; cvt.rn.f32.u32 %f6, %r7;\n",
    "    fma.rn.f32 %f7, %f0, %f2, %f5; cvt.rni.s32.f32 %s2, %f7;\n",
    "    fma.rn.f32 %f8, %f1, %f2, %f6; cvt.rni.s32.f32 %s3, %f8;\n",
    "    sub.s32 %s4, %r8, 1; sub.s32 %s5, %r9, 1;\n",
    "    max.s32 %s2, %s2, 0; min.s32 %s2, %s2, %s4; max.s32 %s3, %s3, 0; min.s32 %s3, %s3, %s5;\n",
    "    mul.wide.s32 %rd3, %s3, %r8; cvt.s64.s32 %rd4, %s2; add.s64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2;\n",
    "    ld.param.u64 %rd5, [p_prev]; add.u64 %rd5, %rd5, %rd3; ld.global.nc.u32 %r11, [%rd5];\n",
    "    neg.f32 %f0, %f0; neg.f32 %f1, %f1;\n",
    "    fma.rn.f32 %f7, %f0, %f4, %f5; cvt.rni.s32.f32 %s6, %f7;\n",
    "    fma.rn.f32 %f8, %f1, %f4, %f6; cvt.rni.s32.f32 %s7, %f8;\n",
    "    max.s32 %s6, %s6, 0; min.s32 %s6, %s6, %s4; max.s32 %s7, %s7, 0; min.s32 %s7, %s7, %s5;\n",
    "    mul.wide.s32 %rd3, %s7, %r8; cvt.s64.s32 %rd4, %s6; add.s64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2;\n",
    "    ld.param.u64 %rd6, [p_curr]; add.u64 %rd6, %rd6, %rd3; ld.global.nc.u32 %r12, [%rd6];\n",
    "    and.b32 %r13, %r11, 255; and.b32 %r14, %r12, 255; cvt.rn.f32.u32 %f7, %r13; cvt.rn.f32.u32 %f8, %r14; sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; cvt.rni.u32.f32 %r15, %f7;\n",
    "    shr.u32 %r13, %r11, 8; and.b32 %r13, %r13, 255; shr.u32 %r14, %r12, 8; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f7, %r13; cvt.rn.f32.u32 %f8, %r14; sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; cvt.rni.u32.f32 %r13, %f7; shl.b32 %r13, %r13, 8; or.b32 %r15, %r15, %r13;\n",
    "    shr.u32 %r13, %r11, 16; and.b32 %r13, %r13, 255; shr.u32 %r14, %r12, 16; and.b32 %r14, %r14, 255; cvt.rn.f32.u32 %f7, %r13; cvt.rn.f32.u32 %f8, %r14; sub.f32 %f8, %f8, %f7; fma.rn.f32 %f7, %f8, %f2, %f7; cvt.rni.u32.f32 %r13, %f7; shl.b32 %r13, %r13, 16; or.b32 %r15, %r15, %r13;\n",
    "    or.b32 %r15, %r15, 0xFF000000; ld.param.u64 %rd7, [p_out]; add.u64 %rd7, %rd7, %rd0; st.global.u32 [%rd7], %r15;\n",
    "END_FG:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_hiz_reduce_tile16_kernel(\n",
    "    .param .u64 p_z,\n",
    "    .param .u64 p_hiz0,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_tx\n",
    ")\n{\n",
    "    .shared .align 4 .b8 sm_z[32];\n",
    "    .reg .pred %p<4>;\n",
    "    .reg .u32 %r<16>;\n",
    "    .reg .u64 %rd<6>;\n",
    "    .reg .f32 %f<4>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
    "    mad.lo.u32 %r10, %r6, 16, %r2;\n",
    "    mov.f32 %f0, 0.0;\n",
    "    setp.lt.u32 %p0, %r3, %r8; setp.lt.u32 %p1, %r7, %r9; and.pred %p0, %p0, %p1;\n",
    "    @%p0 ld.param.u64 %rd0, [p_z]; @%p0 mad.lo.u32 %r11, %r7, %r8, %r3;\n",
    "    @%p0 cvt.u64.u32 %rd1, %r11; @%p0 shl.b64 %rd1, %rd1, 2; @%p0 add.u64 %rd0, %rd0, %rd1;\n",
    "    @%p0 ld.global.nc.f32 %f0, [%rd0];\n",
    "    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; max.f32 %f0, %f0, %f1;\n",
    "    shfl.sync.bfly.b32 %f1, %f0, 8,  31, 0xffffffff; max.f32 %f0, %f0, %f1;\n",
    "    shfl.sync.bfly.b32 %f1, %f0, 4,  31, 0xffffffff; max.f32 %f0, %f0, %f1;\n",
    "    shfl.sync.bfly.b32 %f1, %f0, 2,  31, 0xffffffff; max.f32 %f0, %f0, %f1;\n",
    "    shfl.sync.bfly.b32 %f1, %f0, 1,  31, 0xffffffff; max.f32 %f0, %f0, %f1;\n",
    "    and.b32 %r11, %r10, 31; shr.u32 %r13, %r10, 5; mov.u32 %r12, sm_z;\n",
    "    setp.eq.u32 %p2, %r11, 0;\n",
    "    @%p2 shl.b32 %r14, %r13, 2; @%p2 add.u32 %r14, %r12, %r14; @%p2 st.shared.f32 [%r14], %f0;\n",
    "    bar.sync 0;\n",
    "    setp.lt.u32 %p3, %r10, 8; @!%p3 bra H2_END;\n",
    "    shl.b32 %r14, %r10, 2; add.u32 %r14, %r12, %r14; ld.shared.f32 %f0, [%r14];\n",
    "    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xff; max.f32 %f0, %f0, %f1;\n",
    "    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xff; max.f32 %f0, %f0, %f1;\n",
    "    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xff; max.f32 %f0, %f0, %f1;\n",
    "    setp.eq.u32 %p2, %r10, 0; @!%p2 bra H2_END;\n",
    "    ld.param.u32 %r8, [p_tx]; mad.lo.u32 %r11, %r4, %r8, %r0;\n",
    "    ld.param.u64 %rd2, [p_hiz0]; cvt.u64.u32 %rd3, %r11; shl.b64 %rd3, %rd3, 2; add.u64 %rd2, %rd2, %rd3;\n",
    "    st.global.f32 [%rd2], %f0;\n",
    "H2_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_analytical_mv_fg_curved_hudlock_kernel(\n",
    "    .param .u64 p_prev,\n",
    "    .param .u64 p_curr,\n",
    "    .param .u64 p_z0,\n",
    "    .param .u64 p_z1,\n",
    "    .param .u64 p_mv,\n",
    "    .param .u64 p_accel,\n",
    "    .param .u64 p_hud,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_bw,\n",
    "    .param .u64 p_t_ptr\n",
    ")\n{\n",
    "    .reg .pred %p<6>;\n",
    "    .reg .u16 %rs<2>;\n",
    "    .reg .u32 %r<28>;\n",
    "    .reg .s32 %s<14>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    .reg .f32 %f<52>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra CFG_END;\n",
    "    mad.lo.u32 %r10, %r7, %r8, %r3; cvt.u64.u32 %rd0, %r10; shl.b64 %rd1, %rd0, 2;\n",
    "    ld.param.u32 %r11, [p_bw]; shr.u32 %r12, %r3, 2; shr.u32 %r13, %r7, 2;\n",
    "    mad.lo.u32 %r14, %r13, %r11, %r12; cvt.u64.u32 %rd2, %r14;\n",
    "    ld.param.u64 %rd3, [p_hud]; add.u64 %rd3, %rd3, %rd2; ld.global.nc.u8 %rs0, [%rd3];\n",
    "    setp.ne.u16 %p2, %rs0, 0; @!%p2 bra CFG_WARP;\n",
    "    ld.param.u64 %rd4, [p_curr]; add.u64 %rd4, %rd4, %rd1; ld.global.nc.u32 %r15, [%rd4];\n",
    "    ld.param.u64 %rd5, [p_out]; add.u64 %rd5, %rd5, %rd1; st.global.u32 [%rd5], %r15; bra CFG_END;\n",
    "CFG_WARP:\n",
    "    ld.param.u64 %rd6, [p_mv]; add.u64 %rd6, %rd6, %rd1; ld.global.nc.u32 %r16, [%rd6];\n",
    "    mov.b32 %s0, %r16; shl.b32 %s1, %s0, 16; shr.s32 %s2, %s1, 16; shr.s32 %s3, %s0, 16;\n",
    "    cvt.rn.f32.s32 %f0, %s2; mul.f32 %f0, %f0, 0.0625;\n",
    "    cvt.rn.f32.s32 %f1, %s3; mul.f32 %f1, %f1, 0.0625;\n",
    "    // Curved 3-frame PGA3D acceleration offset (-0.5 * t * (1 - t); equals -0.125 at t=0.5)\n",
    "    ld.param.u64 %rd15, [p_t_ptr]; ld.global.nc.f32 %f4, [%rd15]; mov.f32 %f5, 1.0; sub.f32 %f6, %f5, %f4;\n",
    "    shl.b64 %rd7, %rd0, 3; ld.param.u64 %rd8, [p_accel]; add.u64 %rd8, %rd8, %rd7;\n",
    "    ld.global.nc.v2.f32 {%f2, %f3}, [%rd8];\n",
    "    mul.f32 %f46, %f4, %f6; mul.f32 %f46, %f46, -0.5;\n",
    "    fma.rn.f32 %f0, %f2, %f46, %f0; fma.rn.f32 %f1, %f3, %f46, %f1;\n",
    "    sub.s32 %s4, %r8, 1; sub.s32 %s5, %r9, 1;\n",
    "    cvt.rn.f32.u32 %f7, %r3; cvt.rn.f32.u32 %f8, %r7;\n",
    "    cvt.rn.f32.s32 %f9, %s4; cvt.rn.f32.s32 %f10, %s5;\n",
    "    // Bilinear sample prev at (x + dx*t, y + dy*t)\n",
    "    fma.rn.f32 %f11, %f0, %f4, %f7; max.f32 %f11, %f11, 0.0; min.f32 %f11, %f11, %f9;\n",
    "    fma.rn.f32 %f12, %f1, %f4, %f8; max.f32 %f12, %f12, 0.0; min.f32 %f12, %f12, %f10;\n",
    "    cvt.rmi.s32.f32 %s6, %f11; cvt.rmi.s32.f32 %s7, %f12;\n",
    "    cvt.rn.f32.s32 %f13, %s6; sub.f32 %f13, %f11, %f13;\n",
    "    cvt.rn.f32.s32 %f14, %s7; sub.f32 %f14, %f12, %f14;\n",
    "    add.s32 %s8, %s6, 1; min.s32 %s8, %s8, %s4; add.s32 %s9, %s7, 1; min.s32 %s9, %s9, %s5;\n",
    "    ld.param.u64 %rd9, [p_prev];\n",
    "    mad.lo.s32 %r17, %s7, %r8, %s6; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd9, %rd10; ld.global.nc.u32 %r18, [%rd11];\n",
    "    mad.lo.s32 %r17, %s7, %r8, %s8; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd9, %rd10; ld.global.nc.u32 %r19, [%rd11];\n",
    "    mad.lo.s32 %r17, %s9, %r8, %s6; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd9, %rd10; ld.global.nc.u32 %r20, [%rd11];\n",
    "    mad.lo.s32 %r17, %s9, %r8, %s8; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd9, %rd10; ld.global.nc.u32 %r21, [%rd11];\n",
    "    // 2x2 min-depth z0 across prev bilinear footprint\n",
    "    ld.param.u64 %rd12, [p_z0];\n",
    "    mad.lo.s32 %r17, %s7, %r8, %s6; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd12, %rd10; ld.global.nc.f32 %f15, [%rd11];\n",
    "    mad.lo.s32 %r17, %s7, %r8, %s8; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd12, %rd10; ld.global.nc.f32 %f46, [%rd11]; min.f32 %f15, %f15, %f46;\n",
    "    mad.lo.s32 %r17, %s9, %r8, %s6; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd12, %rd10; ld.global.nc.f32 %f46, [%rd11]; min.f32 %f15, %f15, %f46;\n",
    "    mad.lo.s32 %r17, %s9, %r8, %s8; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd12, %rd10; ld.global.nc.f32 %f46, [%rd11]; min.f32 %f15, %f15, %f46;\n",
    "    // Linearize 4 sRGB taps (c^2) BEFORE bilinear interp\n",
    "    and.b32 %r22, %r18, 255; cvt.rn.f32.u32 %f16, %r22; mul.f32 %f16, %f16, 0f3B808081; mul.f32 %f16, %f16, %f16;\n",
    "    and.b32 %r22, %r19, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17; sub.f32 %f17, %f17, %f16; fma.rn.f32 %f16, %f17, %f13, %f16;\n",
    "    and.b32 %r22, %r20, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17;\n",
    "    and.b32 %r22, %r21, 255; cvt.rn.f32.u32 %f18, %r22; mul.f32 %f18, %f18, 0f3B808081; mul.f32 %f18, %f18, %f18; sub.f32 %f18, %f18, %f17; fma.rn.f32 %f17, %f18, %f13, %f17;\n",
    "    sub.f32 %f17, %f17, %f16; fma.rn.f32 %f19, %f17, %f14, %f16;\n",
    "    shr.u32 %r22, %r18, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f16, %r22; mul.f32 %f16, %f16, 0f3B808081; mul.f32 %f16, %f16, %f16;\n",
    "    shr.u32 %r22, %r19, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17; sub.f32 %f17, %f17, %f16; fma.rn.f32 %f16, %f17, %f13, %f16;\n",
    "    shr.u32 %r22, %r20, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17;\n",
    "    shr.u32 %r22, %r21, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f18, %r22; mul.f32 %f18, %f18, 0f3B808081; mul.f32 %f18, %f18, %f18; sub.f32 %f18, %f18, %f17; fma.rn.f32 %f17, %f18, %f13, %f17;\n",
    "    sub.f32 %f17, %f17, %f16; fma.rn.f32 %f20, %f17, %f14, %f16;\n",
    "    shr.u32 %r22, %r18, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f16, %r22; mul.f32 %f16, %f16, 0f3B808081; mul.f32 %f16, %f16, %f16;\n",
    "    shr.u32 %r22, %r19, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17; sub.f32 %f17, %f17, %f16; fma.rn.f32 %f16, %f17, %f13, %f16;\n",
    "    shr.u32 %r22, %r20, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17;\n",
    "    shr.u32 %r22, %r21, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f18, %r22; mul.f32 %f18, %f18, 0f3B808081; mul.f32 %f18, %f18, %f18; sub.f32 %f18, %f18, %f17; fma.rn.f32 %f17, %f18, %f13, %f17;\n",
    "    sub.f32 %f17, %f17, %f16; fma.rn.f32 %f21, %f17, %f14, %f16;\n",
    "    // Bilinear sample curr at (x - dx*(1-t), y - dy*(1-t))\n",
    "    neg.f32 %f0, %f0; neg.f32 %f1, %f1;\n",
    "    fma.rn.f32 %f11, %f0, %f6, %f7; max.f32 %f11, %f11, 0.0; min.f32 %f11, %f11, %f9;\n",
    "    fma.rn.f32 %f12, %f1, %f6, %f8; max.f32 %f12, %f12, 0.0; min.f32 %f12, %f12, %f10;\n",
    "    cvt.rmi.s32.f32 %s6, %f11; cvt.rmi.s32.f32 %s7, %f12;\n",
    "    cvt.rn.f32.s32 %f13, %s6; sub.f32 %f13, %f11, %f13;\n",
    "    cvt.rn.f32.s32 %f14, %s7; sub.f32 %f14, %f12, %f14;\n",
    "    add.s32 %s8, %s6, 1; min.s32 %s8, %s8, %s4; add.s32 %s9, %s7, 1; min.s32 %s9, %s9, %s5;\n",
    "    ld.param.u64 %rd9, [p_curr];\n",
    "    mad.lo.s32 %r17, %s7, %r8, %s6; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd9, %rd10; ld.global.nc.u32 %r18, [%rd11];\n",
    "    mad.lo.s32 %r17, %s7, %r8, %s8; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd9, %rd10; ld.global.nc.u32 %r19, [%rd11];\n",
    "    mad.lo.s32 %r17, %s9, %r8, %s6; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd9, %rd10; ld.global.nc.u32 %r20, [%rd11];\n",
    "    mad.lo.s32 %r17, %s9, %r8, %s8; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd9, %rd10; ld.global.nc.u32 %r21, [%rd11];\n",
    "    // 2x2 min-depth z1 across curr bilinear footprint\n",
    "    ld.param.u64 %rd13, [p_z1];\n",
    "    mad.lo.s32 %r17, %s7, %r8, %s6; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd13, %rd10; ld.global.nc.f32 %f22, [%rd11];\n",
    "    mad.lo.s32 %r17, %s7, %r8, %s8; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd13, %rd10; ld.global.nc.f32 %f46, [%rd11]; min.f32 %f22, %f22, %f46;\n",
    "    mad.lo.s32 %r17, %s9, %r8, %s6; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd13, %rd10; ld.global.nc.f32 %f46, [%rd11]; min.f32 %f22, %f22, %f46;\n",
    "    mad.lo.s32 %r17, %s9, %r8, %s8; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd13, %rd10; ld.global.nc.f32 %f46, [%rd11]; min.f32 %f22, %f22, %f46;\n",
    "    and.b32 %r22, %r18, 255; cvt.rn.f32.u32 %f16, %r22; mul.f32 %f16, %f16, 0f3B808081; mul.f32 %f16, %f16, %f16;\n",
    "    and.b32 %r22, %r19, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17; sub.f32 %f17, %f17, %f16; fma.rn.f32 %f16, %f17, %f13, %f16;\n",
    "    and.b32 %r22, %r20, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17;\n",
    "    and.b32 %r22, %r21, 255; cvt.rn.f32.u32 %f18, %r22; mul.f32 %f18, %f18, 0f3B808081; mul.f32 %f18, %f18, %f18; sub.f32 %f18, %f18, %f17; fma.rn.f32 %f17, %f18, %f13, %f17;\n",
    "    sub.f32 %f17, %f17, %f16; fma.rn.f32 %f23, %f17, %f14, %f16;\n",
    "    shr.u32 %r22, %r18, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f16, %r22; mul.f32 %f16, %f16, 0f3B808081; mul.f32 %f16, %f16, %f16;\n",
    "    shr.u32 %r22, %r19, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17; sub.f32 %f17, %f17, %f16; fma.rn.f32 %f16, %f17, %f13, %f16;\n",
    "    shr.u32 %r22, %r20, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17;\n",
    "    shr.u32 %r22, %r21, 8; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f18, %r22; mul.f32 %f18, %f18, 0f3B808081; mul.f32 %f18, %f18, %f18; sub.f32 %f18, %f18, %f17; fma.rn.f32 %f17, %f18, %f13, %f17;\n",
    "    sub.f32 %f17, %f17, %f16; fma.rn.f32 %f24, %f17, %f14, %f16;\n",
    "    shr.u32 %r22, %r18, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f16, %r22; mul.f32 %f16, %f16, 0f3B808081; mul.f32 %f16, %f16, %f16;\n",
    "    shr.u32 %r22, %r19, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17; sub.f32 %f17, %f17, %f16; fma.rn.f32 %f16, %f17, %f13, %f16;\n",
    "    shr.u32 %r22, %r20, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f17, %r22; mul.f32 %f17, %f17, 0f3B808081; mul.f32 %f17, %f17, %f17;\n",
    "    shr.u32 %r22, %r21, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f18, %r22; mul.f32 %f18, %f18, 0f3B808081; mul.f32 %f18, %f18, %f18; sub.f32 %f18, %f18, %f17; fma.rn.f32 %f17, %f18, %f13, %f17;\n",
    "    sub.f32 %f17, %f17, %f16; fma.rn.f32 %f25, %f17, %f14, %f16;\n",
    "    sub.f32 %f26, %f15, %f22; abs.f32 %f26, %f26; min.f32 %f27, %f15, %f22; max.f32 %f27, %f27, 0.05; mul.f32 %f27, %f27, 0.14;\n",
    "    setp.gt.f32 %p3, %f26, %f27; setp.ge.f32 %p4, %f15, %f22;\n",
    "    @%p3 selp.f32 %f28, %f19, %f23, %p4; @%p3 selp.f32 %f29, %f20, %f24, %p4; @%p3 selp.f32 %f30, %f21, %f25, %p4;\n",
    "    @%p3 bra CFG_PACK;\n",
    "    sub.f32 %f23, %f23, %f19; fma.rn.f32 %f28, %f23, %f4, %f19;\n",
    "    sub.f32 %f24, %f24, %f20; fma.rn.f32 %f29, %f24, %f4, %f20;\n",
    "    sub.f32 %f25, %f25, %f21; fma.rn.f32 %f30, %f25, %f4, %f21;\n",
    "CFG_PACK:\n",
    "    max.f32 %f28, %f28, 0.0; min.f32 %f28, %f28, 1.0;\n",
    "    max.f32 %f29, %f29, 0.0; min.f32 %f29, %f29, 1.0;\n",
    "    max.f32 %f30, %f30, 0.0; min.f32 %f30, %f30, 1.0;\n",
    "    sqrt.rn.f32 %f47, %f28; sqrt.rn.f32 %f48, %f47; sqrt.rn.f32 %f49, %f48;\n",
    "    mul.f32 %f28, %f28, -0.0225411470; fma.rn.f32 %f28, %f47, 0.662002687, %f28; fma.rn.f32 %f28, %f48, 0.684122060, %f28; fma.rn.f32 %f28, %f49, -0.323583601, %f28;\n",
    "    sqrt.rn.f32 %f47, %f29; sqrt.rn.f32 %f48, %f47; sqrt.rn.f32 %f49, %f48;\n",
    "    mul.f32 %f29, %f29, -0.0225411470; fma.rn.f32 %f29, %f47, 0.662002687, %f29; fma.rn.f32 %f29, %f48, 0.684122060, %f29; fma.rn.f32 %f29, %f49, -0.323583601, %f29;\n",
    "    sqrt.rn.f32 %f47, %f30; sqrt.rn.f32 %f48, %f47; sqrt.rn.f32 %f49, %f48;\n",
    "    mul.f32 %f30, %f30, -0.0225411470; fma.rn.f32 %f30, %f47, 0.662002687, %f30; fma.rn.f32 %f30, %f48, 0.684122060, %f30; fma.rn.f32 %f30, %f49, -0.323583601, %f30;\n",
    "    mul.f32 %f50, %f7, 0.06711056; fma.rn.f32 %f50, %f8, 0.00583715, %f50; cvt.rmi.f32.f32 %f51, %f50; sub.f32 %f50, %f50, %f51;\n",
    "    mul.f32 %f50, %f50, 52.9829189; cvt.rmi.f32.f32 %f51, %f50; sub.f32 %f50, %f50, %f51; sub.f32 %f50, %f50, 0.5;\n",
    "    fma.rn.f32 %f28, %f28, 255.0, %f50; max.f32 %f28, %f28, 0.0; min.f32 %f28, %f28, 255.0; cvt.rni.u32.f32 %r23, %f28;\n",
    "    fma.rn.f32 %f29, %f29, 255.0, %f50; max.f32 %f29, %f29, 0.0; min.f32 %f29, %f29, 255.0; cvt.rni.u32.f32 %r24, %f29;\n",
    "    fma.rn.f32 %f30, %f30, 255.0, %f50; max.f32 %f30, %f30, 0.0; min.f32 %f30, %f30, 255.0; cvt.rni.u32.f32 %r25, %f30;\n",
    "    shl.b32 %r24, %r24, 8; shl.b32 %r25, %r25, 16; or.b32 %r26, %r23, %r24; or.b32 %r26, %r26, %r25; or.b32 %r26, %r26, 0xFF000000;\n",
    "    ld.param.u64 %rd14, [p_out]; add.u64 %rd14, %rd14, %rd1; st.global.u32 [%rd14], %r26;\n",
    "CFG_END:\n",
    "    ret;\n",
    "}\n\0"
);

pub struct PersistentCudaTracer {
    rt: CudaMiniRuntime,
    module: usize,
    fn_trace_binned: usize,
    fn_mv_fg: usize,
    fn_hiz: usize,
    fn_curved_fg: usize,
    stream: usize,
    pub w: usize,
    pub h: usize,
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub max_patches: usize,
    d_patches: u64,
    d_tcounts: u64,
    d_tids: u64,
    d_rgba: u64,
    d_z: u64,
    d_z_prev: u64,
    d_hiz0: u64,
    d_mv: u64,
    d_accel: u64,
    d_hud: u64,
    d_prev: u64,
    d_fg: u64,
    d_cam_u: u64,
    d_fg_tphase: u64,
    hiz_graph: usize,
    hiz_graph_exec: usize,
    fg_graph: usize,
    fg_graph_exec: usize,
    pub graph_used: bool,
}

impl PersistentCudaTracer {
    pub fn new(w: usize, h: usize, max_patches: usize) -> Result<Self, String> {
        let rt = CudaMiniRuntime::new()?;
        let module = rt.load_ptx_module(HF_GPU_PIPELINE_PTX_SRC.as_bytes())?;
        let fn_trace_binned = rt.get_fn(module, b"hf_tspline_tile_binned_trace_kernel\0")?;
        let fn_mv_fg = rt.get_fn(module, b"hf_analytical_mv_framegen_kernel\0")?;
        let fn_hiz = rt.get_fn(module, b"hf_hiz_reduce_tile16_kernel\0")?;
        let fn_curved_fg = rt.get_fn(module, b"hf_analytical_mv_fg_curved_hudlock_kernel\0")?;
        let stream = rt.create_stream().unwrap_or(0);
        let tiles_x = w.div_ceil(GPU_TILE_DIM).max(1);
        let tiles_y = h.div_ceil(GPU_TILE_DIM).max(1);
        let n_pix = (w * h).max(1);
        let n_tiles = tiles_x * tiles_y;
        let bw = w.div_ceil(4);
        let bh = h.div_ceil(4);
        let mut s = Self {
            d_patches: rt.alloc_u64(max_patches.max(1) * 64)?,
            d_tcounts: rt.alloc_u64(n_tiles * 4)?,
            d_tids: rt.alloc_u64(n_tiles * MAX_GPU_TILE_PATCHES * 4)?,
            d_rgba: rt.alloc_u64(n_pix * 4)?,
            d_z: rt.alloc_u64(n_pix * 4)?,
            d_z_prev: rt.alloc_u64(n_pix * 4)?,
            d_hiz0: rt.alloc_u64(n_tiles * 4)?,
            d_mv: rt.alloc_u64(n_pix * 4)?,
            d_accel: rt.alloc_u64(n_pix * 8)?,
            d_hud: rt.alloc_u64(bw * bh)?,
            d_prev: rt.alloc_u64(n_pix * 4)?,
            d_fg: rt.alloc_u64(n_pix * 4)?,
            d_cam_u: rt.alloc_u64(128)?,
            d_fg_tphase: rt.alloc_u64(16)?,
            rt, module, fn_trace_binned, fn_mv_fg, fn_hiz, fn_curved_fg, stream,
            w, h, tiles_x, tiles_y, max_patches: max_patches.max(1),
            hiz_graph: 0, hiz_graph_exec: 0, fg_graph: 0, fg_graph_exec: 0, graph_used: false,
        };
        s.capture_gpu_pipe_graphs(0.5);
        Ok(s)
    }

    fn capture_gpu_pipe_graphs(&mut self, t_phase: f32) {
        if self.stream == 0 || !self.rt.supports_cuda_graphs() { return; }
        let g = [self.tiles_x as u32, self.tiles_y as u32, 1];
        let b = [GPU_TILE_DIM as u32, GPU_TILE_DIM as u32, 1];
        let (mut pz, mut phz, mut pw, mut ph, mut ptx) = (self.d_z, self.d_hiz0, self.w as u32, self.h as u32, self.tiles_x as u32);
        let mut prm_h: [*mut c_void; 5] = [
            &mut pz as *mut _ as *mut c_void, &mut phz as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void, &mut ph as *mut _ as *mut c_void, &mut ptx as *mut _ as *mut c_void,
        ];
        let mut ok_h = false;
        if self.rt.begin_stream_capture(self.stream).is_ok() {
            // SAFETY: Buffers sized for `w*h` depth and `tiles_x*tiles_y` Hi-Z.
            let l_ok = unsafe { self.rt.launch_kernel_on_stream(self.fn_hiz, g, b, 0, self.stream, &mut prm_h).is_ok() };
            if let Ok(gr) = self.rt.end_stream_capture(self.stream) {
                if l_ok {
                    if let Ok(ex) = self.rt.instantiate_graph(gr) {
                        self.hiz_graph = gr; self.hiz_graph_exec = ex; ok_h = true;
                    } else { self.rt.destroy_graph(gr); }
                } else { self.rt.destroy_graph(gr); }
            }
        }
        let (mut p0, mut p1, mut pz0, mut pz1, mut pmv, mut pac, mut phu, mut pou) =
            (self.d_prev, self.d_rgba, self.d_z_prev, self.d_z, self.d_mv, self.d_accel, self.d_hud, self.d_fg);
        let (mut bw, mut pt_ptr) = (self.w.div_ceil(4) as u32, self.d_fg_tphase);
        let _ = self.rt.htod_slice(self.d_fg_tphase, &[t_phase]);
        let mut prm_f: [*mut c_void; 12] = [
            &mut p0 as *mut _ as *mut c_void, &mut p1 as *mut _ as *mut c_void,
            &mut pz0 as *mut _ as *mut c_void, &mut pz1 as *mut _ as *mut c_void,
            &mut pmv as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
            &mut phu as *mut _ as *mut c_void, &mut pou as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void, &mut ph as *mut _ as *mut c_void,
            &mut bw as *mut _ as *mut c_void, &mut pt_ptr as *mut _ as *mut c_void,
        ];
        let mut ok_f = false;
        if self.rt.begin_stream_capture(self.stream).is_ok() {
            // SAFETY: Buffers sized for `w*h` pixels and `bw*bh` HUD mask.
            let l_ok = unsafe { self.rt.launch_kernel_on_stream(self.fn_curved_fg, g, b, 0, self.stream, &mut prm_f).is_ok() };
            if let Ok(gr) = self.rt.end_stream_capture(self.stream) {
                if l_ok {
                    if let Ok(ex) = self.rt.instantiate_graph(gr) {
                        self.fg_graph = gr; self.fg_graph_exec = ex; ok_f = true;
                    } else { self.rt.destroy_graph(gr); }
                } else { self.rt.destroy_graph(gr); }
            }
        }
        self.graph_used = ok_h && ok_f;
    }

    pub fn build_hiz_gpu(&self, iters: u32) -> Result<f32, String> {
        let n_it = iters.max(1);
        let t0 = Instant::now();
        for _ in 0..n_it {
            if self.hiz_graph_exec == 0 {
                return Err("Hi-Z CUDA graph not initialized".to_string());
            }
            self.rt.launch_graph(self.hiz_graph_exec, self.stream)?;
        }
        if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
        Ok((t0.elapsed().as_secs_f32() * 1000.0) / (n_it as f32))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_curved_hudlock_fg(
        &self,
        prev_rgba: &[u32],
        curr_rgba: &[u32],
        z0: &[f32],
        z1: &[f32],
        mvbuf: &[u32],
        accel: &[[f32; 2]],
        hud_mask: &[u8],
        iters: u32,
    ) -> Result<(Vec<u32>, f32), String> {
        self.synthesize_curved_hudlock_fg_at_phase(
            prev_rgba, curr_rgba, z0, z1, mvbuf, accel, hud_mask, 0.5, iters,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_curved_hudlock_fg_at_phase(
        &self,
        prev_rgba: &[u32],
        curr_rgba: &[u32],
        z0: &[f32],
        z1: &[f32],
        mvbuf: &[u32],
        accel: &[[f32; 2]],
        hud_mask: &[u8],
        t_phase: f32,
        iters: u32,
    ) -> Result<(Vec<u32>, f32), String> {
        self.rt.htod_slice(self.d_prev, prev_rgba)?;
        self.rt.htod_slice(self.d_rgba, curr_rgba)?;
        self.rt.htod_slice(self.d_z_prev, z0)?;
        self.rt.htod_slice(self.d_z, z1)?;
        self.rt.htod_slice(self.d_mv, mvbuf)?;
        self.rt.htod_slice(self.d_accel, accel)?;
        self.rt.htod_slice(self.d_hud, hud_mask)?;
        self.rt.htod_slice(self.d_fg_tphase, &[t_phase.clamp(0.0, 1.0)])?;
        let n_it = iters.max(1);
        let t0 = Instant::now();
        for _ in 0..n_it {
            if self.fg_graph_exec == 0 {
                return Err("Curved HUD-Lock FG CUDA graph not initialized".to_string());
            }
            self.rt.launch_graph(self.fg_graph_exec, self.stream)?;
        }
        if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
        let ms = (t0.elapsed().as_secs_f32() * 1000.0) / (n_it as f32);
        let mut out = vec![0u32; self.w * self.h];
        self.rt.dtoh_slice(&mut out, self.d_fg)?;
        Ok((out, ms))
    }

    pub fn trace_binned_frame(
        &self,
        patches: &[CompactTSplinePatch64],
        bins: &GpuTileBins,
        cam: &CameraFrame,
        sun_dir: [f32; 3],
        cam_mv_px: [f32; 2],
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<u32>, f32), String> {
        let mut prev_cam = *cam;
        let sx = cam.aspect * cam.tan_half_fov;
        let sy = cam.tan_half_fov;
        let dx_w = -cam_mv_px[0] * (2.0 * sx / (self.w.max(1) as f32));
        let dy_w = cam_mv_px[1] * (2.0 * sy / (self.h.max(1) as f32));
        for k in 0..3 {
            prev_cam.eye[k] -= cam.right[k] * dx_w + cam.up[k] * dy_w;
        }
        self.trace_binned_frame_with_prev_cam(patches, bins, cam, &prev_cam, sun_dir)
    }

    pub fn trace_binned_frame_with_prev_cam(
        &self,
        patches: &[CompactTSplinePatch64],
        bins: &GpuTileBins,
        cam: &CameraFrame,
        prev_cam: &CameraFrame,
        sun_dir: [f32; 3],
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<u32>, f32), String> {
        let count = patches.len().min(self.max_patches);
        self.rt.htod_slice(self.d_patches, &patches[..count])?;
        self.rt.htod_slice(self.d_tcounts, &bins.tile_counts)?;
        self.rt.htod_slice(self.d_tids, &bins.tile_ids)?;
        let sx = cam.aspect * cam.tan_half_fov;
        let sy = cam.tan_half_fov;
        let psx = (prev_cam.aspect * prev_cam.tan_half_fov).max(1e-4);
        let psy = prev_cam.tan_half_fov.max(1e-4);
        let cam_u: [f32; 32] = [
            cam.eye[0], cam.eye[1], cam.eye[2], 0.0,
            cam.fwd[0], cam.fwd[1], cam.fwd[2], 0.0,
            cam.right[0] * sx, cam.right[1] * sx, cam.right[2] * sx, 0.0,
            cam.up[0] * sy, cam.up[1] * sy, cam.up[2] * sy, 0.0,
            prev_cam.eye[0], prev_cam.eye[1], prev_cam.eye[2], 1.0 / psx,
            prev_cam.fwd[0], prev_cam.fwd[1], prev_cam.fwd[2], 1.0 / psy,
            prev_cam.right[0], prev_cam.right[1], prev_cam.right[2], 0.0,
            prev_cam.up[0], prev_cam.up[1], prev_cam.up[2], 0.0,
        ];
        self.rt.htod_slice(self.d_cam_u, &cam_u)?;
        let sun = norm3(sun_dir);
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5) =
            (self.d_patches, self.d_tcounts, self.d_tids, self.d_rgba, self.d_z, self.d_mv);
        let (mut pw, mut ph, mut ptx) = (self.w as u32, self.h as u32, self.tiles_x as u32);
        let (mut ex, mut ey, mut ez) = (cam.eye[0], cam.eye[1], cam.eye[2]);
        let (mut fx, mut fy, mut fz) = (cam.fwd[0], cam.fwd[1], cam.fwd[2]);
        let (mut rx, mut ry, mut rz) = (cam.right[0] * sx, cam.right[1] * sx, cam.right[2] * sx);
        let (mut ux, mut uy, mut uz) = (cam.up[0] * sy, cam.up[1] * sy, cam.up[2] * sy);
        let (mut snx, mut sny, mut snz) = (sun[0], sun[1], sun[2]);
        let mut p_cam_u = self.d_cam_u;
        let mut params: [*mut c_void; 25] = [
            &mut p0 as *mut u64 as *mut c_void,
            &mut p1 as *mut u64 as *mut c_void,
            &mut p2 as *mut u64 as *mut c_void,
            &mut p3 as *mut u64 as *mut c_void,
            &mut p4 as *mut u64 as *mut c_void,
            &mut p5 as *mut u64 as *mut c_void,
            &mut pw as *mut u32 as *mut c_void,
            &mut ph as *mut u32 as *mut c_void,
            &mut ptx as *mut u32 as *mut c_void,
            &mut ex as *mut f32 as *mut c_void,
            &mut ey as *mut f32 as *mut c_void,
            &mut ez as *mut f32 as *mut c_void,
            &mut fx as *mut f32 as *mut c_void,
            &mut fy as *mut f32 as *mut c_void,
            &mut fz as *mut f32 as *mut c_void,
            &mut rx as *mut f32 as *mut c_void,
            &mut ry as *mut f32 as *mut c_void,
            &mut rz as *mut f32 as *mut c_void,
            &mut ux as *mut f32 as *mut c_void,
            &mut uy as *mut f32 as *mut c_void,
            &mut uz as *mut f32 as *mut c_void,
            &mut snx as *mut f32 as *mut c_void,
            &mut sny as *mut f32 as *mut c_void,
            &mut snz as *mut f32 as *mut c_void,
            &mut p_cam_u as *mut u64 as *mut c_void,
        ];
        let t0 = Instant::now();
        // SAFETY: Argument pointers match PTX parameters and persistent device buffers match `w*h` and `tiles`.
        unsafe {
            self.rt.launch_kernel(
                self.fn_trace_binned,
                [self.tiles_x as u32, self.tiles_y as u32, 1],
                [GPU_TILE_DIM as u32, GPU_TILE_DIM as u32, 1],
                0,
                &mut params,
            )?;
        }
        self.rt.sync()?;
        let gpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let n_pix = self.w * self.h;
        let mut rgba = vec![0u32; n_pix];
        let mut zbuf = vec![0.0_f32; n_pix];
        let mut mvbuf = vec![0u32; n_pix];
        self.rt.dtoh_slice(&mut rgba, self.d_rgba)?;
        self.rt.dtoh_slice(&mut zbuf, self.d_z)?;
        self.rt.dtoh_slice(&mut mvbuf, self.d_mv)?;
        Ok((rgba, zbuf, mvbuf, gpu_ms))
    }

    pub fn synthesize_analytical_mv_frame(
        &self,
        prev_rgba: &[u32],
        curr_rgba: &[u32],
        mvbuf: &[u32],
        t_phase: f32,
    ) -> Result<(Vec<u32>, f32), String> {
        self.rt.htod_slice(self.d_prev, prev_rgba)?;
        self.rt.htod_slice(self.d_rgba, curr_rgba)?;
        self.rt.htod_slice(self.d_mv, mvbuf)?;
        let (mut p0, mut p1, mut p2, mut p3) = (self.d_prev, self.d_rgba, self.d_mv, self.d_fg);
        let (mut pw, mut ph, mut pt) = (self.w as u32, self.h as u32, t_phase);
        let mut params: [*mut c_void; 7] = [
            &mut p0 as *mut u64 as *mut c_void,
            &mut p1 as *mut u64 as *mut c_void,
            &mut p2 as *mut u64 as *mut c_void,
            &mut p3 as *mut u64 as *mut c_void,
            &mut pw as *mut u32 as *mut c_void,
            &mut ph as *mut u32 as *mut c_void,
            &mut pt as *mut f32 as *mut c_void,
        ];
        let t0 = Instant::now();
        // SAFETY: Argument pointers match PTX parameters and persistent buffers hold `w*h` pixels.
        unsafe {
            self.rt.launch_kernel(
                self.fn_mv_fg,
                [self.tiles_x as u32, self.tiles_y as u32, 1],
                [GPU_TILE_DIM as u32, GPU_TILE_DIM as u32, 1],
                0,
                &mut params,
            )?;
        }
        self.rt.sync()?;
        let fg_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut out = vec![0u32; self.w * self.h];
        self.rt.dtoh_slice(&mut out, self.d_fg)?;
        Ok((out, fg_ms))
    }
}

impl Drop for PersistentCudaTracer {
    fn drop(&mut self) {
        if self.hiz_graph_exec != 0 { self.rt.destroy_graph_exec(self.hiz_graph_exec); }
        if self.hiz_graph != 0 { self.rt.destroy_graph(self.hiz_graph); }
        if self.fg_graph_exec != 0 { self.rt.destroy_graph_exec(self.fg_graph_exec); }
        if self.fg_graph != 0 { self.rt.destroy_graph(self.fg_graph); }
        if self.stream != 0 { self.rt.destroy_stream(self.stream); }
        self.rt.free(self.d_patches);
        self.rt.free(self.d_tcounts);
        self.rt.free(self.d_tids);
        self.rt.free(self.d_rgba);
        self.rt.free(self.d_z);
        self.rt.free(self.d_z_prev);
        self.rt.free(self.d_hiz0);
        self.rt.free(self.d_mv);
        self.rt.free(self.d_accel);
        self.rt.free(self.d_hud);
        self.rt.free(self.d_prev);
        self.rt.free(self.d_fg);
        self.rt.free(self.d_cam_u);
        self.rt.free(self.d_fg_tphase);
        self.rt.unload_module(self.module);
    }
}

/// Exact CPU reference matching `hf_analytical_mv_fg_curved_hudlock_kernel` (`round_ties_even`).
#[allow(clippy::too_many_arguments)]
pub fn analytical_mv_curved_fg_cpu_ref(
    prev_rgba: &[u32],
    curr_rgba: &[u32],
    z0: &[f32],
    z1: &[f32],
    mvbuf: &[u32],
    accel: &[[f32; 2]],
    hud_mask: &[u8],
    w: usize,
    h: usize,
    t_phase: f32,
) -> Vec<u32> {
    let bw = w.div_ceil(4);
    let mut out = vec![0u32; w * h];
    let wm = (w - 1) as f32;
    let hm = (h - 1) as f32;
    let bilerp = |buf: &[u32], zbuf: &[f32], sx: f32, sy: f32| -> ([f32; 3], f32) {
        let cx = sx.clamp(0.0, wm);
        let cy = sy.clamp(0.0, hm);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let fx = cx - x0 as f32;
        let fy = cy - y0 as f32;
        let p00 = buf[y0 * w + x0];
        let p10 = buf[y0 * w + x1];
        let p01 = buf[y1 * w + x0];
        let p11 = buf[y1 * w + x1];
        let zmin = zbuf[y0 * w + x0]
            .min(zbuf[y0 * w + x1])
            .min(zbuf[y1 * w + x0])
            .min(zbuf[y1 * w + x1]);
        let mut rgb = [0.0_f32; 3];
        for (ch, sh) in [0u32, 8, 16].iter().enumerate() {
            let v00 = (((p00 >> sh) & 255) as f32 / 255.0).powi(2);
            let v10 = (((p10 >> sh) & 255) as f32 / 255.0).powi(2);
            let v01 = (((p01 >> sh) & 255) as f32 / 255.0).powi(2);
            let v11 = (((p11 >> sh) & 255) as f32 / 255.0).powi(2);
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            rgb[ch] = top + (bot - top) * fy;
        }
        (rgb, zmin)
    };
    let srgb_oetf = |c: f32| -> f32 {
        let x = c.clamp(0.0, 1.0);
        let s1 = x.sqrt();
        let s2 = s1.sqrt();
        let s3 = s2.sqrt();
        -0.0225411470 * x + 0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3
    };
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if hud_mask[(y >> 2) * bw + (x >> 2)] != 0 {
                out[idx] = curr_rgba[idx];
                continue;
            }
            let m = mvbuf[idx];
            let dx = ((m & 0xFFFF) as i16 as f32) * 0.0625 - 0.125 * accel[idx][0];
            let dy = (((m >> 16) & 0xFFFF) as i16 as f32) * 0.0625 - 0.125 * accel[idx][1];
            let (s0, dz0) = bilerp(prev_rgba, z0, x as f32 + dx * t_phase, y as f32 + dy * t_phase);
            let (s1, dz1) = bilerp(curr_rgba, z1, x as f32 - dx * (1.0 - t_phase), y as f32 - dy * (1.0 - t_phase));
            let lin = if (dz0 - dz1).abs() > dz0.min(dz1).max(0.05) * 0.14 {
                if dz0 >= dz1 { s0 } else { s1 }
            } else {
                [
                    s0[0] * (1.0 - t_phase) + s1[0] * t_phase,
                    s0[1] * (1.0 - t_phase) + s1[1] * t_phase,
                    s0[2] * (1.0 - t_phase) + s1[2] * t_phase,
                ]
            };
            let ign = (((x as f32 * 0.06711056 + y as f32 * 0.00583715).fract()) * 52.9829189).fract() - 0.5;
            let r8 = (srgb_oetf(lin[0]) * 255.0 + ign).clamp(0.0, 255.0).round_ties_even() as u32;
            let g8 = (srgb_oetf(lin[1]) * 255.0 + ign).clamp(0.0, 255.0).round_ties_even() as u32;
            let b8 = (srgb_oetf(lin[2]) * 255.0 + ign).clamp(0.0, 255.0).round_ties_even() as u32;
            out[idx] = 0xFF00_0000 | (b8 << 16) | (g8 << 8) | r8;
        }
    }
    out
}

pub fn trace_tile_binned_cpu_ref(
    patches: &[CompactTSplinePatch64],
    bins: &GpuTileBins,
    cam: &CameraFrame,
    sun_dir: [f32; 3],
    w: usize,
    h: usize,
) -> (Vec<u32>, Vec<f32>) {
    let n = w * h;
    let mut out_rgba = vec![0xFF1A_221Eu32; n];
    let mut out_z = vec![120.0_f32; n];
    let sx = cam.aspect * cam.tan_half_fov;
    let sy = cam.tan_half_fov;
    let rx_v = [cam.right[0] * sx, cam.right[1] * sx, cam.right[2] * sx];
    let uy_v = [cam.up[0] * sy, cam.up[1] * sy, cam.up[2] * sy];
    let sun = norm3(sun_dir);
    for py in 0..h {
        let ty = py / GPU_TILE_DIM;
        let ny = 1.0 - (((py as f32) + 0.5) / (h as f32)) * 2.0;
        for px in 0..w {
            let tx = px / GPU_TILE_DIM;
            let tid = ty * bins.tiles_x + tx;
            let cnt = bins.tile_counts[tid] as usize;
            let base = tid * MAX_GPU_TILE_PATCHES;
            let nx = (((px as f32) + 0.5) / (w as f32)) * 2.0 - 1.0;
            let rd = norm3([
                cam.fwd[0] + rx_v[0] * nx + uy_v[0] * ny,
                cam.fwd[1] + rx_v[1] * nx + uy_v[1] * ny,
                cam.fwd[2] + rx_v[2] * nx + uy_v[2] * ny,
            ]);
            let mut best_t = 120.0_f32;
            let mut best_i: i32 = -1;
            for k in 0..cnt {
                let pi = bins.tile_ids[base + k] as usize;
                let p = &patches[pi];
                let ocx = cam.eye[0] - p.bound_c[0];
                let ocy = cam.eye[1] - p.bound_c[1];
                let ocz = cam.eye[2] - p.bound_c[2];
                let b = ocx * rd[0] + ocy * rd[1] + ocz * rd[2];
                let cq = ocx * ocx + ocy * ocy + ocz * ocz - p.bound_r * p.bound_r;
                let disc = b * b - cq;
                if disc >= 0.0 {
                    let t = -b - disc.sqrt();
                    if t > 0.05 && t < best_t {
                        best_t = t;
                        best_i = pi as i32;
                    }
                }
            }
            if best_i >= 0 {
                let p = &patches[best_i as usize];
                let inv_r = 1.0 / p.bound_r.max(0.001);
                let nrm = [
                    (cam.eye[0] + rd[0] * best_t - p.bound_c[0]) * inv_r,
                    (cam.eye[1] + rd[1] * best_t - p.bound_c[1]) * inv_r,
                    (cam.eye[2] + rd[2] * best_t - p.bound_c[2]) * inv_r,
                ];
                let ndl = (nrm[0] * sun[0] + nrm[1] * sun[1] + nrm[2] * sun[2]).max(0.0);
                let lit = ndl * 0.78 + 0.22;
                let rgb = decode_rgb9e5(p.color_a_rgb9e5);
                let r8 = ((rgb[0] * lit).min(1.0) * 255.0).round() as u32;
                let g8 = ((rgb[1] * lit).min(1.0) * 255.0).round() as u32;
                let b8 = ((rgb[2] * lit).min(1.0) * 255.0).round() as u32;
                out_rgba[py * w + px] = r8 | (g8 << 8) | (b8 << 16) | 0xFF00_0000;
                out_z[py * w + px] = best_t;
            }
        }
    }
    (out_rgba, out_z)
}

pub fn analytical_mv_framegen_cpu_ref(
    prev_rgba: &[u32],
    curr_rgba: &[u32],
    mvbuf: &[u32],
    w: usize,
    h: usize,
    t_phase: f32,
) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    let wi = (w as i32) - 1;
    let hi = (h as i32) - 1;
    for y in 0..h {
        for x in 0..w {
            let m = mvbuf[y * w + x];
            let dx = ((m & 0xFFFF) as i16 as f32) * 0.0625;
            let dy = (((m >> 16) & 0xFFFF) as i16 as f32) * 0.0625;
            let sx0 = ((x as f32) + dx * t_phase).round().clamp(0.0, wi as f32) as usize;
            let sy0 = ((y as f32) + dy * t_phase).round().clamp(0.0, hi as f32) as usize;
            let sx1 = ((x as f32) - dx * (1.0 - t_phase)).round().clamp(0.0, wi as f32) as usize;
            let sy1 = ((y as f32) - dy * (1.0 - t_phase)).round().clamp(0.0, hi as f32) as usize;
            let c0 = prev_rgba[sy0 * w + sx0];
            let c1 = curr_rgba[sy1 * w + sx1];
            let mut px = 0xFF00_0000u32;
            for sh in [0u32, 8, 16] {
                let v0 = ((c0 >> sh) & 255) as f32;
                let v1 = ((c1 >> sh) & 255) as f32;
                let v = (v0 + (v1 - v0) * t_phase).round().clamp(0.0, 255.0) as u32;
                px |= v << sh;
            }
            out[y * w + x] = px;
        }
    }
    out
}

// ============================================================================
// 3. Closed-Loop Unconditionally SPD SqrtRlsLinUcb<8> Dynamic Resolution Scaler
// ============================================================================

#[derive(Clone, Debug)]
pub struct DynamicResScaler {
    rls: SqrtRlsLinUcb<8>,
    pub current_scale: f32,
    pub budget_ms: f32,
}

impl DynamicResScaler {
    pub fn new(budget_ms: f32) -> Self {
        Self {
            rls: SqrtRlsLinUcb::new([-0.8, 0.4, 0.2, 0.15, -0.25, 0.2, -0.15, -0.3], 0.5, 0.5, 0.94),
            current_scale: 0.78,
            budget_ms: budget_ms.max(2.0),
        }
    }

    pub fn is_spd(&self) -> bool {
        self.rls.d.iter().all(|&v| v > 0.0)
    }

    pub fn update_drs_scale(&mut self, last_gpu_ms: f32, active_tiles_ratio: f32) -> f32 {
        self.update_drs_full(last_gpu_ms, active_tiles_ratio, 0.5, 0.5, 0.45, 0.65, 0.5)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_drs_full(
        &mut self,
        last_gpu_ms: f32,
        active_tiles_ratio: f32,
        hiz_cull_pct: f32,
        vrs_save_pct: f32,
        vram_load: f32,
        temp_margin: f32,
        jitter_ms: f32,
    ) -> f32 {
        let ratio = (last_gpu_ms / self.budget_ms).clamp(0.1, 3.0);
        let feat = [
            ratio as f64,
            self.current_scale as f64,
            active_tiles_ratio as f64,
            hiz_cull_pct.clamp(0.0, 1.0) as f64,
            vram_load.clamp(0.0, 1.0) as f64,
            (vrs_save_pct.clamp(0.0, 1.0) + temp_margin.clamp(0.0, 1.0)) as f64 * 0.5,
            (jitter_ms / self.budget_ms).clamp(0.0, 1.0) as f64,
            1.0,
        ];
        let target = if ratio <= 0.90 { 1.0 } else { 0.0 };
        let (prob, _, _) = self.rls.predict_with_ucb(&feat, 0.1);
        let _ = self.rls.update_bierman(&feat, target);
        if ratio > 1.02 {
            let step = ((ratio - 1.0) * 0.14).clamp(0.02, 0.10);
            self.current_scale = (self.current_scale - step).clamp(0.50, 1.0);
        } else if ratio < 0.85 && prob > 0.45 {
            self.current_scale = (self.current_scale + 0.03).clamp(0.50, 1.0);
        }
        self.current_scale
    }
}

// ============================================================================
// 4. Unified GPU Pipeline Benchmark & Unit Tests
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct GpuPipelineBenchReport {
    pub total_patches: usize,
    pub avg_tile_patches: f32,
    pub hiz_culled_patches: usize,
    pub cuda_ran: bool,
    pub binned_trace_ms: f32,
    pub binned_mrays_per_sec: f32,
    pub binned_parity_u8: u8,
    pub mv_fg_ms: f32,
    pub mv_fg_parity_u8: u8,
    pub drs_settled_scale: f32,
    // GameRender Ultra 5.0 fields
    pub graph_used: bool,
    pub gpu_hiz_ms: f32,
    pub curved_fg_ms: f32,
    pub curved_fg_parity_u8: u8,
    pub curved_fg_hud_exact: bool,
    pub drs_spd_active: bool,
}

pub fn run_gpu_pipeline_bench() -> GpuPipelineBenchReport {
    let (w, h) = (960usize, 540usize);
    let mut st = ModelSceneState::new(0, 0);
    st.switch_model(ModelKind::SteamingTeapot);
    st.time = 0.05;
    st.step(0.0);
    let cam = st.camera_frame(w, h);
    let patches = pack_tsplines_compact64(&st.tsplines);
    let sun = [0.45_f32, 0.75, 0.48];
    let bins = GpuTileBins::bin_compact64_patches(&patches, &cam, w, h, None);

    let mut cuda_ran = false;
    let mut binned_ms = 0.0_f32;
    let mut binned_mrays = 0.0_f32;
    let mut binned_parity = 0u8;
    let mut fg_ms = 0.0_f32;
    let mut fg_parity = 0u8;
    let mut hiz_culled = 0usize;
    let mut graph_used = false;
    let mut gpu_hiz_ms = 0.0_f32;
    let mut curved_fg_ms = 0.0_f32;
    let mut curved_fg_parity = 0u8;
    let mut curved_hud_exact = false;

    if let Ok(tracer) = PersistentCudaTracer::new(w, h, patches.len().max(64)) {
        graph_used = tracer.graph_used;
        if let Ok((gpu_rgba, gpu_z, mvbuf, ms)) = tracer.trace_binned_frame(&patches, &bins, &cam, sun, [2.0, -1.0]) {
            let (cpu_rgba, _) = trace_tile_binned_cpu_ref(&patches, &bins, &cam, sun, w, h);
            for (&g, &c) in gpu_rgba.iter().zip(cpu_rgba.iter()).step_by(16) {
                for sh in [0, 8, 16] {
                    let gv = ((g >> sh) & 0xFF) as i32;
                    let cv = ((c >> sh) & 0xFF) as i32;
                    binned_parity = binned_parity.max((gv - cv).unsigned_abs() as u8);
                }
            }
            let hiz = HiZPyramid::build_from_depth(&gpu_z, w, h);
            let bins_hiz = GpuTileBins::bin_compact64_patches(&patches, &cam, w, h, Some(&hiz));
            hiz_culled = bins_hiz.culled_hiz;
            cuda_ran = true;
            binned_ms = ms;
            binned_mrays = ((w * h) as f32) / (ms.max(0.005) * 1000.0);

            if let Ok(hms) = tracer.build_hiz_gpu(16) {
                gpu_hiz_ms = hms;
            }
            if let Ok((gpu_fg, f_ms)) = tracer.synthesize_analytical_mv_frame(&gpu_rgba, &gpu_rgba, &mvbuf, 0.5) {
                let cpu_fg = analytical_mv_framegen_cpu_ref(&gpu_rgba, &gpu_rgba, &mvbuf, w, h, 0.5);
                for (&g, &c) in gpu_fg.iter().zip(cpu_fg.iter()).step_by(16) {
                    for sh in [0, 8, 16] {
                        let gv = ((g >> sh) & 0xFF) as i32;
                        let cv = ((c >> sh) & 0xFF) as i32;
                        fg_parity = fg_parity.max((gv - cv).unsigned_abs() as u8);
                    }
                }
                fg_ms = f_ms;
            }
            // Curved linear-light HUD-lock FG via CUDA Graph
            let bw = w.div_ceil(4);
            let bh = h.div_ceil(4);
            let mut hud_mask = vec![0u8; bw * bh];
            for by in 0..8 {
                for bx in 0..16 {
                    hud_mask[by * bw + bx] = 1;
                }
            }
            let accel = vec![[1.2_f32, -0.8]; w * h];
            if let Ok((c_gpu, c_ms)) = tracer.synthesize_curved_hudlock_fg(&gpu_rgba, &gpu_rgba, &gpu_z, &gpu_z, &mvbuf, &accel, &hud_mask, 16) {
                let c_cpu = analytical_mv_curved_fg_cpu_ref(&gpu_rgba, &gpu_rgba, &gpu_z, &gpu_z, &mvbuf, &accel, &hud_mask, w, h, 0.5);
                let mut h_ok = true;
                for y in (0..h).step_by(12) {
                    for x in (0..w).step_by(16) {
                        let i = y * w + x;
                        if hud_mask[(y >> 2) * bw + (x >> 2)] != 0 && c_gpu[i] != gpu_rgba[i] {
                            h_ok = false;
                        }
                        for sh in [0, 8, 16] {
                            let gv = ((c_gpu[i] >> sh) & 0xFF) as i32;
                            let cv = ((c_cpu[i] >> sh) & 0xFF) as i32;
                            curved_fg_parity = curved_fg_parity.max((gv - cv).unsigned_abs() as u8);
                        }
                    }
                }
                curved_fg_ms = c_ms;
                curved_hud_exact = h_ok;
            }
        }
    }

    let mut drs = DynamicResScaler::new(6.6);
    for _ in 0..8 {
        let _ = drs.update_drs_scale(8.8, 0.55);
    }

    GpuPipelineBenchReport {
        total_patches: patches.len(),
        avg_tile_patches: bins.avg_patches_per_tile,
        hiz_culled_patches: hiz_culled,
        cuda_ran,
        binned_trace_ms: binned_ms,
        binned_mrays_per_sec: binned_mrays,
        binned_parity_u8: binned_parity,
        mv_fg_ms: fg_ms,
        mv_fg_parity_u8: fg_parity,
        drs_settled_scale: drs.current_scale,
        graph_used,
        gpu_hiz_ms,
        curved_fg_ms,
        curved_fg_parity_u8: curved_fg_parity,
        curved_fg_hud_exact: curved_hud_exact,
        drs_spd_active: drs.is_spd(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_pipeline_binned_hiz_drs_and_mv_fg_verify() {
        let z = vec![2.0_f32; 32 * 32];
        let hiz = HiZPyramid::build_from_depth(&z, 32, 32);
        assert!(hiz.is_box_occluded(0, 1, 0, 1, 5.0));
        assert!(!hiz.is_box_occluded(0, 1, 0, 1, 1.5));

        let rep = run_gpu_pipeline_bench();
        println!(
            "GPU_PIPE_V5|graph={}|hiz_ms={:.3}|curved_fg_ms={:.3}|cfg_diff={}|hud_ok={}|drs={:.2}(spd={})",
            rep.graph_used, rep.gpu_hiz_ms, rep.curved_fg_ms, rep.curved_fg_parity_u8,
            rep.curved_fg_hud_exact, rep.drs_settled_scale, rep.drs_spd_active
        );
        assert!(rep.total_patches > 0);
        assert!(rep.drs_spd_active);
        assert!(rep.drs_settled_scale < 0.78 && rep.drs_settled_scale >= 0.50);
        if rep.cuda_ran {
            assert!(rep.graph_used, "GPU pipeline CUDA Graph should be active");
            assert!(rep.binned_parity_u8 <= 2, "binned trace parity={}", rep.binned_parity_u8);
            assert!(rep.mv_fg_parity_u8 <= 1, "analytical MV fg parity={}", rep.mv_fg_parity_u8);
            assert!(rep.curved_fg_parity_u8 <= 1, "curved FG parity={}", rep.curved_fg_parity_u8);
            assert!(rep.curved_fg_hud_exact, "curved FG HUD lock must be exact");
        }
    }
}
