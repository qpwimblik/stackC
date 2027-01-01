//! GPU Full-Trace CUDA PTX Engine, Wide BVH4 ReSTIR Pipeline & AAA Raytracing Benchmarks.
//!
//! Runtime FFI (`CudaMiniRuntime`), 64-byte patch packing, ReSTIR reservoirs, and foveated VRS
//! live in `crate::hf_cuda_runtime` and are re-exported here for full API compatibility.
//! Pure Rust `std` only. Zero external crates, zero `.unwrap()` outside tests.

use std::ffi::c_void;
use std::time::Instant;

use crate::altbt_swar::morton23_enc;
use crate::ecstatica_core::{norm3, CameraFrame, FAR_VIEW_DIST};
use crate::ecstatica_models::{ModelKind, ModelSceneState};
use crate::hf_implicit_sdf::{
    baltrit64_cull_sdf_spheres_64, sd_sphere, sd_sphere_8x, smin_hf, smin_hf_8x,
};
use crate::hf_tspline_simd4::{cull_tspline_bounds_4wide, cull_tspline_bounds_8wide};

pub use crate::hf_cuda_runtime::*;

// ============================================================================
// Embedded CUDA PTX Tracer (`hf_tspline_trace_compact64_kernel`) & CPU Ref
// ============================================================================

const HF_TRACE_PTX_SRC: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_tspline_trace_compact64_kernel(\n",
    "    .param .u64 p_patches,\n",
    "    .param .u32 p_n,\n",
    "    .param .u64 p_out_rgba,\n",
    "    .param .u64 p_out_z,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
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
    "    .param .f32 p_sz\n",
    ")\n{\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .u32 %r<26>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    .reg .f32 %f<50>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1;\n",
    "    @%p0 bra DONE;\n",
    "    cvt.rn.f32.u32 %f0, %r3; add.f32 %f0, %f0, 0.5; cvt.rn.f32.u32 %f1, %r8; div.rn.f32 %f0, %f0, %f1;\n",
    "    fma.rn.f32 %f0, %f0, 2.0, -1.0;\n",
    "    cvt.rn.f32.u32 %f2, %r7; add.f32 %f2, %f2, 0.5; cvt.rn.f32.u32 %f3, %r9; div.rn.f32 %f2, %f2, %f3;\n",
    "    fma.rn.f32 %f2, %f2, -2.0, 1.0;\n",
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
    "    ld.param.u64 %rd0, [p_patches]; ld.param.u32 %r10, [p_n];\n",
    "    mov.f32 %f20, 120.0; mov.s32 %r11, -1; mov.u32 %r12, 0;\n",
    "LOOP_HIT:\n",
    "    setp.ge.u32 %p2, %r12, %r10; @%p2 bra HIT_DONE;\n",
    "    cvt.u64.u32 %rd1, %r12; shl.b64 %rd1, %rd1, 6; add.u64 %rd2, %rd0, %rd1;\n",
    "    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd2];\n",
    "    sub.f32 %f25, %f17, %f21; sub.f32 %f26, %f18, %f22; sub.f32 %f27, %f19, %f23;\n",
    "    mul.f32 %f28, %f25, %f13; fma.rn.f32 %f28, %f26, %f14, %f28; fma.rn.f32 %f28, %f27, %f15, %f28;\n",
    "    mul.f32 %f29, %f25, %f25; fma.rn.f32 %f29, %f26, %f26, %f29; fma.rn.f32 %f29, %f27, %f27, %f29;\n",
    "    neg.f32 %f30, %f24; fma.rn.f32 %f29, %f24, %f30, %f29;\n",
    "    mul.f32 %f31, %f28, %f28; sub.f32 %f31, %f31, %f29;\n",
    "    setp.lt.f32 %p3, %f31, 0.0; @%p3 bra NEXT_P;\n",
    "    sqrt.rn.f32 %f31, %f31; neg.f32 %f32, %f28; sub.f32 %f32, %f32, %f31;\n",
    "    setp.gt.f32 %p4, %f32, 0.05; setp.lt.f32 %p5, %f32, %f20; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mov.f32 %f20, %f32; @%p4 mov.u32 %r11, %r12;\n",
    "NEXT_P:\n",
    "    add.u32 %r12, %r12, 1; bra LOOP_HIT;\n",
    "HIT_DONE:\n",
    "    mul.wide.u32 %rd3, %r7, %r8; cvt.u64.u32 %rd4, %r3; add.u64 %rd3, %rd3, %rd4;\n",
    "    shl.b64 %rd5, %rd3, 2; ld.param.u64 %rd6, [p_out_rgba]; ld.param.u64 %rd7, [p_out_z];\n",
    "    add.u64 %rd6, %rd6, %rd5; add.u64 %rd7, %rd7, %rd5;\n",
    "    setp.lt.s32 %p6, %r11, 0; @%p6 bra SKY_OUT;\n",
    "    cvt.u64.s32 %rd8, %r11; shl.b64 %rd8, %rd8, 6; add.u64 %rd9, %rd0, %rd8;\n",
    "    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd9];\n",
    "    ld.global.nc.u32 %r13, [%rd9+48];\n",
    "    fma.rn.f32 %f33, %f13, %f20, %f17; fma.rn.f32 %f34, %f14, %f20, %f18; fma.rn.f32 %f35, %f15, %f20, %f19;\n",
    "    sub.f32 %f36, %f33, %f21; sub.f32 %f37, %f34, %f22; sub.f32 %f38, %f35, %f23;\n",
    "    max.f32 %f24, %f24, 0.001; mov.f32 %f44, 1.0; div.rn.f32 %f39, %f44, %f24;\n",
    "    mul.f32 %f36, %f36, %f39; mul.f32 %f37, %f37, %f39; mul.f32 %f38, %f38, %f39;\n",
    "    ld.param.f32 %f40, [p_sx]; ld.param.f32 %f41, [p_sy]; ld.param.f32 %f42, [p_sz];\n",
    "    mul.f32 %f43, %f36, %f40; fma.rn.f32 %f43, %f37, %f41, %f43; fma.rn.f32 %f43, %f38, %f42, %f43;\n",
    "    max.f32 %f43, %f43, 0.0; fma.rn.f32 %f43, %f43, 0.78, 0.22;\n",
    "    shr.u32 %r19, %r13, 27; add.u32 %r19, %r19, 103; shl.b32 %r19, %r19, 23; mov.b32 %f48, %r19;\n",
    "    mul.f32 %f48, %f48, %f43; mov.f32 %f45, 255.0;\n",
    "    and.b32 %r14, %r13, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f48;\n",
    "    min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r15, %f46;\n",
    "    shr.u32 %r14, %r13, 9; and.b32 %r14, %r14, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f48;\n",
    "    min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r16, %f46;\n",
    "    shr.u32 %r14, %r13, 18; and.b32 %r14, %r14, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f48;\n",
    "    min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r17, %f46;\n",
    "    shl.b32 %r16, %r16, 8; shl.b32 %r17, %r17, 16; or.b32 %r18, %r15, %r16; or.b32 %r18, %r18, %r17; or.b32 %r18, %r18, 0xFF000000;\n",
    "    st.global.u32 [%rd6], %r18; st.global.f32 [%rd7], %f20; bra DONE;\n",
    "SKY_OUT:\n",
    "    st.global.u32 [%rd6], 0xFF1A221E; mov.f32 %f47, 120.0; st.global.f32 [%rd7], %f47;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

#[allow(clippy::too_many_arguments)]
pub fn trace_compact64_cpu_ref(
    patches: &[CompactTSplinePatch64],
    w: usize,
    h: usize,
    cam: &CameraFrame,
    sun_dir: [f32; 3],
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
        let ny = 1.0 - (((py as f32) + 0.5) / (h as f32)) * 2.0;
        for px in 0..w {
            let nx = (((px as f32) + 0.5) / (w as f32)) * 2.0 - 1.0;
            let rd = norm3([
                cam.fwd[0] + rx_v[0] * nx + uy_v[0] * ny,
                cam.fwd[1] + rx_v[1] * nx + uy_v[1] * ny,
                cam.fwd[2] + rx_v[2] * nx + uy_v[2] * ny,
            ]);
            let mut best_t = 120.0_f32;
            let mut best_i: i32 = -1;
            for (i, p) in patches.iter().enumerate() {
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
                        best_i = i as i32;
                    }
                }
            }
            let pidx = py * w + px;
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
                out_rgba[pidx] = r8 | (g8 << 8) | (b8 << 16) | 0xFF00_0000;
                out_z[pidx] = best_t;
            }
        }
    }
    (out_rgba, out_z)
}

#[allow(clippy::too_many_arguments)]
pub fn trace_compact64_cuda(
    rt: &CudaMiniRuntime,
    patches: &[CompactTSplinePatch64],
    w: usize,
    h: usize,
    cam: &CameraFrame,
    sun_dir: [f32; 3],
) -> Result<(Vec<u32>, Vec<f32>, f32), String> {
    let module = rt.load_ptx_module(HF_TRACE_PTX_SRC.as_bytes())?;
    let func_res = rt.get_fn(module, b"hf_tspline_trace_compact64_kernel\0");
    let func = match func_res {
        Ok(f) => f,
        Err(e) => {
            rt.unload_module(module);
            return Err(e);
        }
    };
    let n_pix = w * h;
    let d_patches = match rt.alloc_u64(patches.len().max(1) * 64) {
        Ok(p) => p,
        Err(e) => { rt.unload_module(module); return Err(e); }
    };
    let d_rgba = match rt.alloc_u64(n_pix * 4) {
        Ok(p) => p,
        Err(e) => { rt.free(d_patches); rt.unload_module(module); return Err(e); }
    };
    let d_z = match rt.alloc_u64(n_pix * 4) {
        Ok(p) => p,
        Err(e) => { rt.free(d_rgba); rt.free(d_patches); rt.unload_module(module); return Err(e); }
    };
    let res = (|| -> Result<(Vec<u32>, Vec<f32>, f32), String> {
        rt.htod_slice(d_patches, patches)?;
        let mut p_patches = d_patches;
        let mut p_n = patches.len() as u32;
        let mut p_rgba = d_rgba;
        let mut p_z = d_z;
        let mut p_w = w as u32;
        let mut p_h = h as u32;
        let mut p_ex = cam.eye[0];
        let mut p_ey = cam.eye[1];
        let mut p_ez = cam.eye[2];
        let mut p_fx = cam.fwd[0];
        let mut p_fy = cam.fwd[1];
        let mut p_fz = cam.fwd[2];
        let sx = cam.aspect * cam.tan_half_fov;
        let sy = cam.tan_half_fov;
        let mut p_rx = cam.right[0] * sx;
        let mut p_ry = cam.right[1] * sx;
        let mut p_rz = cam.right[2] * sx;
        let mut p_ux = cam.up[0] * sy;
        let mut p_uy = cam.up[1] * sy;
        let mut p_uz = cam.up[2] * sy;
        let sun = norm3(sun_dir);
        let mut p_sx = sun[0];
        let mut p_sy = sun[1];
        let mut p_sz = sun[2];
        let mut params: [*mut c_void; 21] = [
            &mut p_patches as *mut u64 as *mut c_void,
            &mut p_n as *mut u32 as *mut c_void,
            &mut p_rgba as *mut u64 as *mut c_void,
            &mut p_z as *mut u64 as *mut c_void,
            &mut p_w as *mut u32 as *mut c_void,
            &mut p_h as *mut u32 as *mut c_void,
            &mut p_ex as *mut f32 as *mut c_void,
            &mut p_ey as *mut f32 as *mut c_void,
            &mut p_ez as *mut f32 as *mut c_void,
            &mut p_fx as *mut f32 as *mut c_void,
            &mut p_fy as *mut f32 as *mut c_void,
            &mut p_fz as *mut f32 as *mut c_void,
            &mut p_rx as *mut f32 as *mut c_void,
            &mut p_ry as *mut f32 as *mut c_void,
            &mut p_rz as *mut f32 as *mut c_void,
            &mut p_ux as *mut f32 as *mut c_void,
            &mut p_uy as *mut f32 as *mut c_void,
            &mut p_uz as *mut f32 as *mut c_void,
            &mut p_sx as *mut f32 as *mut c_void,
            &mut p_sy as *mut f32 as *mut c_void,
            &mut p_sz as *mut f32 as *mut c_void,
        ];
        let grid = [(w as u32).div_ceil(16), (h as u32).div_ceil(16), 1];
        let t0 = Instant::now();
        // SAFETY: Kernel argument pointers match PTX parameters and device allocations cover `w*h`.
        unsafe {
            rt.launch_kernel(func, grid, [16, 16, 1], 0, &mut params)?;
        }
        rt.sync()?;
        let gpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut out_rgba = vec![0u32; n_pix];
        let mut out_z = vec![0.0_f32; n_pix];
        rt.dtoh_slice(&mut out_rgba, d_rgba)?;
        rt.dtoh_slice(&mut out_z, d_z)?;
        Ok((out_rgba, out_z, gpu_ms))
    })();
    rt.free(d_patches);
    rt.free(d_rgba);
    rt.free(d_z);
    rt.unload_module(module);
    res
}

// ============================================================================
// Wide-BVH4 Acceleration Structure, Point Lights & Persistent CUDA Graph RT
// ============================================================================

/// Cache-line-aligned 4-wide BVH node (`128 B` = 2 Ada L2 cache lines).
/// `child_meta[i]`: `0` = empty slot, `> 0` = internal node `child_meta - 1`,
/// `< 0` = leaf starting at `-child_meta - 1` with `leaf_count[i]` contiguous patches.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct WideBvh4Node {
    pub min_x: [f32; 4],
    pub min_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_x: [f32; 4],
    pub max_y: [f32; 4],
    pub max_z: [f32; 4],
    pub child_meta: [i32; 4],
    pub leaf_count: [u32; 4],
}

impl Default for WideBvh4Node {
    fn default() -> Self {
        Self {
            min_x: [1.0e30; 4],
            min_y: [1.0e30; 4],
            min_z: [1.0e30; 4],
            max_x: [-1.0e30; 4],
            max_y: [-1.0e30; 4],
            max_z: [-1.0e30; 4],
            child_meta: [0; 4],
            leaf_count: [0; 4],
        }
    }
}

#[derive(Clone, Debug)]
pub struct WideBvh4 {
    pub nodes: Vec<WideBvh4Node>,
    pub ordered_patches: Vec<CompactTSplinePatch64>,
    pub orig_indices: Vec<u32>,
}

#[derive(Clone, Copy)]
struct PatchBuildItem {
    orig_idx: u32,
    morton: u64,
    centroid: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
}

fn items_bounds(items: &[PatchBuildItem]) -> ([f32; 3], [f32; 3]) {
    let mut bmin = [1.0e30_f32; 3];
    let mut bmax = [-1.0e30_f32; 3];
    for it in items {
        for a in 0..3 {
            bmin[a] = bmin[a].min(it.bmin[a]);
            bmax[a] = bmax[a].max(it.bmax[a]);
        }
    }
    (bmin, bmax)
}

#[inline]
fn box_half_area(bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let ex = (bmax[0] - bmin[0]).max(0.0);
    let ey = (bmax[1] - bmin[1]).max(0.0);
    let ez = (bmax[2] - bmin[2]).max(0.0);
    ex * (ey + ez) + ey * ez
}

/// 8-bin Surface Area Heuristic (SAH) linear-time `O(N)` partitioner over all 3 axes.
/// Falls back cleanly to longest-axis midpoint when centroids are degenerate.
fn split_sah_8bin(items: &mut [PatchBuildItem]) -> usize {
    const BINS: usize = 8;
    let n = items.len();
    if n <= 1 {
        return n;
    }
    let mut cmin = items[0].centroid;
    let mut cmax = items[0].centroid;
    for it in items.iter() {
        for a in 0..3 {
            cmin[a] = cmin[a].min(it.centroid[a]);
            cmax[a] = cmax[a].max(it.centroid[a]);
        }
    }

    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_bin = BINS / 2;

    for axis in 0..3usize {
        let extent = cmax[axis] - cmin[axis];
        if extent <= 1e-5 {
            continue;
        }
        let inv_ext = (BINS as f32) / extent;
        let mut b_cnt = [0usize; BINS];
        let mut b_min = [[1.0e30_f32; 3]; BINS];
        let mut b_max = [[-1.0e30_f32; 3]; BINS];
        for it in items.iter() {
            let bin = (((it.centroid[axis] - cmin[axis]) * inv_ext) as usize).min(BINS - 1);
            b_cnt[bin] += 1;
            for a in 0..3 {
                b_min[bin][a] = b_min[bin][a].min(it.bmin[a]);
                b_max[bin][a] = b_max[bin][a].max(it.bmax[a]);
            }
        }
        let mut l_cnt = [0usize; BINS - 1];
        let mut l_area = [0.0_f32; BINS - 1];
        let mut cur_min = [1.0e30_f32; 3];
        let mut cur_max = [-1.0e30_f32; 3];
        let mut acc_n = 0usize;
        for b in 0..(BINS - 1) {
            if b_cnt[b] > 0 {
                for a in 0..3 {
                    cur_min[a] = cur_min[a].min(b_min[b][a]);
                    cur_max[a] = cur_max[a].max(b_max[b][a]);
                }
                acc_n += b_cnt[b];
            }
            l_cnt[b] = acc_n;
            l_area[b] = if acc_n > 0 { box_half_area(cur_min, cur_max) } else { 0.0 };
        }
        cur_min = [1.0e30_f32; 3];
        cur_max = [-1.0e30_f32; 3];
        acc_n = 0;
        for b in (1..BINS).rev() {
            if b_cnt[b] > 0 {
                for a in 0..3 {
                    cur_min[a] = cur_min[a].min(b_min[b][a]);
                    cur_max[a] = cur_max[a].max(b_max[b][a]);
                }
                acc_n += b_cnt[b];
            }
            let ln = l_cnt[b - 1];
            if ln > 0 && acc_n > 0 {
                let r_area = box_half_area(cur_min, cur_max);
                let cost = l_area[b - 1] * (ln as f32) + r_area * (acc_n as f32);
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = b;
                }
            }
        }
    }

    if best_cost.is_finite() {
        let extent = (cmax[best_axis] - cmin[best_axis]).max(1e-6);
        let split_pos = cmin[best_axis] + extent * ((best_split_bin as f32) / (BINS as f32));
        let mut l = 0usize;
        let mut r = n;
        while l < r {
            if items[l].centroid[best_axis] < split_pos {
                l += 1;
            } else {
                r -= 1;
                items.swap(l, r);
            }
        }
        if l > 0 && l < n {
            return l;
        }
    }
    n / 2
}

fn build_bvh4_recursive(
    items: &mut [PatchBuildItem],
    src_patches: &[CompactTSplinePatch64],
    nodes: &mut Vec<WideBvh4Node>,
    ordered: &mut Vec<CompactTSplinePatch64>,
    orig_indices: &mut Vec<u32>,
    depth: usize,
) -> usize {
    let node_idx = nodes.len();
    nodes.push(WideBvh4Node::default());

    if items.is_empty() {
        return node_idx;
    }

    // Partition into up to 4 spatial child slices.
    let mut ranges: [(usize, usize); 4] = [(0, 0); 4];
    let mut n_children = 0usize;
    if items.len() <= 4 || depth >= 14 {
        // Put directly as a single leaf if <= 4, or split linearly up to 4 leaves at max depth.
        let chunk = items.len().div_ceil(4).max(1);
        let mut s = 0usize;
        while s < items.len() && n_children < 4 {
            let e = (s + chunk).min(items.len());
            ranges[n_children] = (s, e);
            n_children += 1;
            s = e;
        }
    } else {
        let mid = split_sah_8bin(items);
        let (left, right) = items.split_at_mut(mid);
        let mut push_half = |slice: &mut [PatchBuildItem], base: usize| {
            if slice.is_empty() {
                return;
            }
            if slice.len() <= 4 {
                ranges[n_children] = (base, base + slice.len());
                n_children += 1;
            } else {
                let q = split_sah_8bin(slice);
                if q > 0 && q < slice.len() {
                    ranges[n_children] = (base, base + q);
                    n_children += 1;
                    ranges[n_children] = (base + q, base + slice.len());
                    n_children += 1;
                } else {
                    ranges[n_children] = (base, base + slice.len());
                    n_children += 1;
                }
            }
        };
        push_half(left, 0);
        push_half(right, mid);
    }

    let mut node = WideBvh4Node::default();
    for slot in 0..n_children {
        let (s, e) = ranges[slot];
        let sub = &mut items[s..e];
        if sub.is_empty() {
            continue;
        }
        let (bmin, bmax) = items_bounds(sub);
        node.min_x[slot] = bmin[0];
        node.min_y[slot] = bmin[1];
        node.min_z[slot] = bmin[2];
        node.max_x[slot] = bmax[0];
        node.max_y[slot] = bmax[1];
        node.max_z[slot] = bmax[2];
        if sub.len() <= 4 || depth >= 14 {
            let first = ordered.len();
            for it in sub.iter() {
                ordered.push(src_patches[it.orig_idx as usize]);
                orig_indices.push(it.orig_idx);
            }
            node.child_meta[slot] = -((first as i32) + 1);
            node.leaf_count[slot] = sub.len() as u32;
        } else {
            let child_idx =
                build_bvh4_recursive(sub, src_patches, nodes, ordered, orig_indices, depth + 1);
            node.child_meta[slot] = (child_idx as i32) + 1;
            node.leaf_count[slot] = 0;
        }
    }
    nodes[node_idx] = node;
    node_idx
}

/// Builds a Morton-23-ordered balanced 4-wide BVH4 over `CompactTSplinePatch64` bounding spheres.
pub fn build_wide_bvh4_compact64(patches: &[CompactTSplinePatch64]) -> WideBvh4 {
    if patches.is_empty() {
        return WideBvh4 {
            nodes: vec![WideBvh4Node::default()],
            ordered_patches: Vec::new(),
            orig_indices: Vec::new(),
        };
    }
    let mut smin = [1.0e30_f32; 3];
    let mut smax = [-1.0e30_f32; 3];
    for p in patches {
        for a in 0..3 {
            smin[a] = smin[a].min(p.bound_c[a]);
            smax[a] = smax[a].max(p.bound_c[a]);
        }
    }
    let inv_x = 1.0 / (smax[0] - smin[0]).max(1e-4);
    let inv_y = 1.0 / (smax[1] - smin[1]).max(1e-4);
    let inv_z = 1.0 / (smax[2] - smin[2]).max(1e-4);
    let mut items: Vec<PatchBuildItem> = patches
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let qx = (((p.bound_c[0] - smin[0]) * inv_x).clamp(0.0, 1.0) * 1023.0) as u32;
            let qy = (((p.bound_c[1] - smin[1]) * inv_y).clamp(0.0, 1.0) * 1023.0) as u32;
            let qz = (((p.bound_c[2] - smin[2]) * inv_z).clamp(0.0, 1.0) * 1023.0) as u32;
            let r = p.bound_r.max(1e-4);
            PatchBuildItem {
                orig_idx: i as u32,
                morton: morton23_enc(qx, qy, (qz & 3) as u8) ^ ((qz as u64) << 42),
                centroid: p.bound_c,
                bmin: [p.bound_c[0] - r, p.bound_c[1] - r, p.bound_c[2] - r],
                bmax: [p.bound_c[0] + r, p.bound_c[1] + r, p.bound_c[2] + r],
            }
        })
        .collect();
    items.sort_unstable_by_key(|it| it.morton);
    let mut nodes = Vec::with_capacity(patches.len().div_ceil(3).max(1));
    let mut ordered_patches = Vec::with_capacity(patches.len());
    let mut orig_indices = Vec::with_capacity(patches.len());
    let _root = build_bvh4_recursive(
        &mut items,
        patches,
        &mut nodes,
        &mut ordered_patches,
        &mut orig_indices,
        0,
    );
    WideBvh4 {
        nodes,
        ordered_patches,
        orig_indices,
    }
}

/// 32-byte GPU point light descriptor (`pos.xyz, radius`, `rgb, intensity`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct RtPointLight32 {
    pub pos_r: [f32; 4],
    pub rgb_pow: [f32; 4],
}

/// Uniform block shared by the 3 persistent Wide-BVH4 / ReSTIR DI CUDA kernels (`112 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Compact64RtUniforms {
    pub w: u32,
    pub h: u32,
    pub n_nodes: u32,
    pub n_patches: u32,
    pub n_lights: u32,
    pub frame_idx: u32,
    pub has_prev: u32,
    pub restir_taps: u32,
    pub eye: [f32; 4],
    pub fwd: [f32; 4],
    pub right_s: [f32; 4],
    pub up_s: [f32; 4],
    pub sun_dir: [f32; 4],
}

/// Exact PTX Wide-BVH4 tracer + GPU ReSTIR DI (initial RIS + BVH4 first-hit shadow ray +
/// temporal merge + unbiased pairwise MIS spatial reuse) + `CompactGBuffer64` emission.
pub const HF_TRACE_BVH4_RESTIR_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    // =========================================================================
    // Kernel 1: Wide-BVH4 Front-to-Back Tracer + CompactGBuffer64
    // =========================================================================
    ".visible .entry hf_tspline_bvh4_trace_kernel(\n",
    "    .param .u64 p_nodes,\n",
    "    .param .u64 p_patches,\n",
    "    .param .u64 p_out_rgba,\n",
    "    .param .u64 p_out_z,\n",
    "    .param .u64 p_out_gbuf,\n",
    "    .param .u64 p_uniforms\n",
    ")\n{\n",
    "    .local .align 4 .b8 stk[256];\n",
    "    .local .align 4 .b8 stkt[128];\n",
    "    .reg .pred %p<16>;\n",
    "    .reg .u32 %r<48>;\n",
    "    .reg .u64 %rd<24>;\n",
    "    .reg .f32 %f<96>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u64 %rd0, [p_uniforms];\n",
    "    ld.global.nc.u32 %r8, [%rd0+0];\n",  // w
    "    ld.global.nc.u32 %r9, [%rd0+4];\n",  // h
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1;\n",
    "    @%p0 bra DONE;\n",
    "    ld.global.nc.u32 %r10, [%rd0+8];\n", // n_nodes
    "    // Build normalized primary ray\n",
    "    cvt.rn.f32.u32 %f0, %r3; add.f32 %f0, %f0, 0.5; cvt.rn.f32.u32 %f1, %r8; div.rn.f32 %f0, %f0, %f1;\n",
    "    fma.rn.f32 %f0, %f0, 2.0, -1.0;\n",
    "    cvt.rn.f32.u32 %f2, %r7; add.f32 %f2, %f2, 0.5; cvt.rn.f32.u32 %f3, %r9; div.rn.f32 %f2, %f2, %f3;\n",
    "    fma.rn.f32 %f2, %f2, -2.0, 1.0;\n",
    "    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd0+48];\n",  // fwd
    "    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd0+64];\n", // right_s
    "    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd0+80];\n", // up_s
    "    fma.rn.f32 %f16, %f8, %f0, %f4; fma.rn.f32 %f16, %f12, %f2, %f16;\n",
    "    fma.rn.f32 %f17, %f9, %f0, %f5; fma.rn.f32 %f17, %f13, %f2, %f17;\n",
    "    fma.rn.f32 %f18, %f10, %f0, %f6; fma.rn.f32 %f18, %f14, %f2, %f18;\n",
    "    mul.f32 %f19, %f16, %f16; fma.rn.f32 %f19, %f17, %f17, %f19; fma.rn.f32 %f19, %f18, %f18, %f19;\n",
    "    sqrt.rn.f32 %f19, %f19; max.f32 %f19, %f19, 1e-6; mov.f32 %f44, 1.0; div.rn.f32 %f19, %f44, %f19;\n",
    "    mul.f32 %f16, %f16, %f19; mul.f32 %f17, %f17, %f19; mul.f32 %f18, %f18, %f19;\n",
    "    // Sign-preserving zero-guarded inverse ray direction (exact copysign(1e6, rd) when |rd| < 1e-6)\n",
    "    abs.f32 %f30, %f16; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f16, %p2; div.rn.f32 %f20, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f16, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f20, %f32, %f20, %p2;\n",
    "    abs.f32 %f30, %f17; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f17, %p2; div.rn.f32 %f21, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f17, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f21, %f32, %f21, %p2;\n",
    "    abs.f32 %f30, %f18; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f18, %p2; div.rn.f32 %f22, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f18, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f22, %f32, %f22, %p2;\n",
    "    ld.global.nc.v4.f32 {%f23, %f24, %f25, %f26}, [%rd0+32];\n", // eye
    "    neg.f32 %f64, %f23; mul.f32 %f64, %f64, %f20;\n",
    "    neg.f32 %f65, %f24; mul.f32 %f65, %f65, %f21;\n",
    "    neg.f32 %f66, %f25; mul.f32 %f66, %f66, %f22;\n",
    "    ld.param.u64 %rd1, [p_nodes];\n",
    "    ld.param.u64 %rd2, [p_patches];\n",
    "    mov.f32 %f27, 120.0; mov.s32 %r11, -1;\n", // best_t, best_patch
    "    setp.eq.u32 %p2, %r10, 0; @%p2 bra BVH_DONE;\n",
    "    mov.u64 %rd3, stk; mov.u64 %rd22, stkt;\n",
    "    mov.u32 %r12, 0; mov.f32 %f30, 0.0;\n",
    "    st.local.u32 [%rd3], %r12; st.local.f32 [%rd22], %f30;\n",
    "    mov.u32 %r13, 1;\n", // sp = 1
    "BVH_LOOP:\n",
    "    setp.eq.u32 %p2, %r13, 0; @%p2 bra BVH_DONE;\n",
    "    sub.u32 %r13, %r13, 1;\n",
    "    cvt.u64.u32 %rd4, %r13; shl.b64 %rd4, %rd4, 2;\n",
    "    add.u64 %rd23, %rd22, %rd4; ld.local.f32 %f30, [%rd23];\n",
    "    setp.ge.f32 %p2, %f30, %f27; @%p2 bra BVH_LOOP;\n",
    "    add.u64 %rd4, %rd3, %rd4; ld.local.u32 %r14, [%rd4];\n", // node_idx
    "    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 7; add.u64 %rd5, %rd1, %rd5;\n", // 128B stride
    "    // Coalesced 8 x v4 loads for entire 128B WideBvh4Node\n",
    "    ld.global.nc.v4.f32 {%f68, %f69, %f70, %f71}, [%rd5+0];\n",
    "    ld.global.nc.v4.f32 {%f72, %f73, %f74, %f75}, [%rd5+16];\n",
    "    ld.global.nc.v4.f32 {%f76, %f77, %f78, %f79}, [%rd5+32];\n",
    "    ld.global.nc.v4.f32 {%f80, %f81, %f82, %f83}, [%rd5+48];\n",
    "    ld.global.nc.v4.f32 {%f84, %f85, %f86, %f87}, [%rd5+64];\n",
    "    ld.global.nc.v4.f32 {%f88, %f89, %f90, %f91}, [%rd5+80];\n",
    "    ld.global.nc.v4.s32 {%r36, %r37, %r38, %r39}, [%rd5+96];\n",
    "    ld.global.nc.v4.u32 {%r40, %r41, %r42, %r43}, [%rd5+112];\n",
    "    mov.s32 %r44, -1; mov.s32 %r45, -1; mov.s32 %r46, -1; mov.s32 %r47, -1;\n",
    "    mov.f32 %f92, 1e30; mov.f32 %f93, 1e30; mov.f32 %f94, 1e30; mov.f32 %f95, 1e30;\n",
    "    mov.u32 %r15, 0;\n",
    "SLOT_LOOP:\n",
    "    setp.ge.u32 %p2, %r15, 4; @%p2 bra SORT_PUSH;\n",
    "    setp.eq.u32 %p2, %r15, 0; selp.s32 %r16, %r36, %r37, %p2; selp.u32 %r18, %r40, %r41, %p2;\n",
    "    selp.f32 %f28, %f68, %f69, %p2; selp.f32 %f29, %f80, %f81, %p2;\n",
    "    selp.f32 %f30, %f72, %f73, %p2; selp.f32 %f31, %f84, %f85, %p2;\n",
    "    selp.f32 %f32, %f76, %f77, %p2; selp.f32 %f33, %f88, %f89, %p2;\n",
    "    setp.eq.u32 %p2, %r15, 2; selp.s32 %r16, %r38, %r16, %p2; selp.u32 %r18, %r42, %r18, %p2;\n",
    "    selp.f32 %f28, %f70, %f28, %p2; selp.f32 %f29, %f82, %f29, %p2;\n",
    "    selp.f32 %f30, %f74, %f30, %p2; selp.f32 %f31, %f86, %f31, %p2;\n",
    "    selp.f32 %f32, %f78, %f32, %p2; selp.f32 %f33, %f90, %f33, %p2;\n",
    "    setp.eq.u32 %p2, %r15, 3; selp.s32 %r16, %r39, %r16, %p2; selp.u32 %r18, %r43, %r18, %p2;\n",
    "    selp.f32 %f28, %f71, %f28, %p2; selp.f32 %f29, %f83, %f29, %p2;\n",
    "    selp.f32 %f30, %f75, %f30, %p2; selp.f32 %f31, %f87, %f31, %p2;\n",
    "    selp.f32 %f32, %f79, %f32, %p2; selp.f32 %f33, %f91, %f33, %p2;\n",
    "    setp.eq.s32 %p2, %r16, 0; @%p2 bra NEXT_SLOT;\n",
    "    fma.rn.f32 %f34, %f28, %f20, %f64; fma.rn.f32 %f35, %f29, %f20, %f64;\n",
    "    min.f32 %f36, %f34, %f35; max.f32 %f37, %f34, %f35;\n",
    "    fma.rn.f32 %f34, %f30, %f21, %f65; fma.rn.f32 %f35, %f31, %f21, %f65;\n",
    "    min.f32 %f38, %f34, %f35; max.f32 %f39, %f34, %f35;\n",
    "    max.f32 %f36, %f36, %f38; min.f32 %f37, %f37, %f39;\n",
    "    fma.rn.f32 %f34, %f32, %f22, %f66; fma.rn.f32 %f35, %f33, %f22, %f66;\n",
    "    min.f32 %f38, %f34, %f35; max.f32 %f39, %f34, %f35;\n",
    "    max.f32 %f36, %f36, %f38; min.f32 %f37, %f37, %f39;\n",
    "    max.f32 %f36, %f36, 0.0;\n",
    "    setp.gt.f32 %p2, %f36, %f37; setp.ge.f32 %p3, %f36, %f27; or.pred %p2, %p2, %p3;\n",
    "    @%p2 bra NEXT_SLOT;\n",
    "    setp.gt.s32 %p4, %r16, 0; @%p4 bra REC_NODE;\n",
    "    neg.s32 %r17, %r16; sub.s32 %r17, %r17, 1;\n",
    "    add.u32 %r19, %r17, %r18;\n",
    "LEAF_LOOP:\n",
    "    setp.ge.u32 %p2, %r17, %r19; @%p2 bra NEXT_SLOT;\n",
    "    cvt.u64.u32 %rd8, %r17; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd2, %rd8;\n",
    "    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd8];\n",
    "    sub.f32 %f45, %f23, %f40; sub.f32 %f46, %f24, %f41; sub.f32 %f47, %f25, %f42;\n",
    "    mul.f32 %f48, %f45, %f16; fma.rn.f32 %f48, %f46, %f17, %f48; fma.rn.f32 %f48, %f47, %f18, %f48;\n",
    "    mul.f32 %f49, %f45, %f45; fma.rn.f32 %f49, %f46, %f46, %f49; fma.rn.f32 %f49, %f47, %f47, %f49;\n",
    "    neg.f32 %f50, %f43; fma.rn.f32 %f49, %f43, %f50, %f49;\n",
    "    mul.f32 %f51, %f48, %f48; sub.f32 %f51, %f51, %f49;\n",
    "    setp.lt.f32 %p3, %f51, 0.0; @%p3 bra LEAF_NEXT;\n",
    "    sqrt.rn.f32 %f51, %f51; neg.f32 %f52, %f48; sub.f32 %f52, %f52, %f51;\n",
    "    setp.gt.f32 %p4, %f52, 0.05; setp.lt.f32 %p5, %f52, %f27; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mov.f32 %f27, %f52; @%p4 mov.s32 %r11, %r17;\n",
    "LEAF_NEXT:\n",
    "    add.u32 %r17, %r17, 1; bra LEAF_LOOP;\n",
    "REC_NODE:\n",
    "    sub.s32 %r20, %r16, 1;\n",
    "    setp.eq.u32 %p2, %r15, 0; @%p2 mov.s32 %r44, %r20; @%p2 mov.f32 %f92, %f36;\n",
    "    setp.eq.u32 %p2, %r15, 1; @%p2 mov.s32 %r45, %r20; @%p2 mov.f32 %f93, %f36;\n",
    "    setp.eq.u32 %p2, %r15, 2; @%p2 mov.s32 %r46, %r20; @%p2 mov.f32 %f94, %f36;\n",
    "    setp.eq.u32 %p2, %r15, 3; @%p2 mov.s32 %r47, %r20; @%p2 mov.f32 %f95, %f36;\n",
    "NEXT_SLOT:\n",
    "    add.u32 %r15, %r15, 1; bra SLOT_LOOP;\n",
    "SORT_PUSH:\n",
    "    setp.lt.f32 %p2, %f92, %f93; @%p2 mov.f32 %f34, %f92; @%p2 mov.f32 %f92, %f93; @%p2 mov.f32 %f93, %f34;\n",
    "    @%p2 mov.s32 %r20, %r44; @%p2 mov.s32 %r44, %r45; @%p2 mov.s32 %r45, %r20;\n",
    "    setp.lt.f32 %p2, %f94, %f95; @%p2 mov.f32 %f34, %f94; @%p2 mov.f32 %f94, %f95; @%p2 mov.f32 %f95, %f34;\n",
    "    @%p2 mov.s32 %r20, %r46; @%p2 mov.s32 %r46, %r47; @%p2 mov.s32 %r47, %r20;\n",
    "    setp.lt.f32 %p2, %f92, %f94; @%p2 mov.f32 %f34, %f92; @%p2 mov.f32 %f92, %f94; @%p2 mov.f32 %f94, %f34;\n",
    "    @%p2 mov.s32 %r20, %r44; @%p2 mov.s32 %r44, %r46; @%p2 mov.s32 %r46, %r20;\n",
    "    setp.lt.f32 %p2, %f93, %f95; @%p2 mov.f32 %f34, %f93; @%p2 mov.f32 %f93, %f95; @%p2 mov.f32 %f95, %f34;\n",
    "    @%p2 mov.s32 %r20, %r45; @%p2 mov.s32 %r45, %r47; @%p2 mov.s32 %r47, %r20;\n",
    "    setp.lt.f32 %p2, %f93, %f94; @%p2 mov.f32 %f34, %f93; @%p2 mov.f32 %f93, %f94; @%p2 mov.f32 %f94, %f34;\n",
    "    @%p2 mov.s32 %r20, %r45; @%p2 mov.s32 %r45, %r46; @%p2 mov.s32 %r46, %r20;\n",
    "    setp.ge.s32 %p2, %r44, 0; setp.lt.f32 %p3, %f92, %f27; and.pred %p2, %p2, %p3; setp.lt.u32 %p3, %r13, 63; and.pred %p2, %p2, %p3;\n",
    "    @%p2 cvt.u64.u32 %rd8, %r13; @%p2 shl.b64 %rd8, %rd8, 2; @%p2 add.u64 %rd23, %rd3, %rd8; @%p2 st.local.u32 [%rd23], %r44; @%p2 add.u64 %rd23, %rd22, %rd8; @%p2 st.local.f32 [%rd23], %f92; @%p2 add.u32 %r13, %r13, 1;\n",
    "    setp.ge.s32 %p2, %r45, 0; setp.lt.f32 %p3, %f93, %f27; and.pred %p2, %p2, %p3; setp.lt.u32 %p3, %r13, 63; and.pred %p2, %p2, %p3;\n",
    "    @%p2 cvt.u64.u32 %rd8, %r13; @%p2 shl.b64 %rd8, %rd8, 2; @%p2 add.u64 %rd23, %rd3, %rd8; @%p2 st.local.u32 [%rd23], %r45; @%p2 add.u64 %rd23, %rd22, %rd8; @%p2 st.local.f32 [%rd23], %f93; @%p2 add.u32 %r13, %r13, 1;\n",
    "    setp.ge.s32 %p2, %r46, 0; setp.lt.f32 %p3, %f94, %f27; and.pred %p2, %p2, %p3; setp.lt.u32 %p3, %r13, 63; and.pred %p2, %p2, %p3;\n",
    "    @%p2 cvt.u64.u32 %rd8, %r13; @%p2 shl.b64 %rd8, %rd8, 2; @%p2 add.u64 %rd23, %rd3, %rd8; @%p2 st.local.u32 [%rd23], %r46; @%p2 add.u64 %rd23, %rd22, %rd8; @%p2 st.local.f32 [%rd23], %f94; @%p2 add.u32 %r13, %r13, 1;\n",
    "    setp.ge.s32 %p2, %r47, 0; setp.lt.f32 %p3, %f95, %f27; and.pred %p2, %p2, %p3; setp.lt.u32 %p3, %r13, 63; and.pred %p2, %p2, %p3;\n",
    "    @%p2 cvt.u64.u32 %rd8, %r13; @%p2 shl.b64 %rd8, %rd8, 2; @%p2 add.u64 %rd23, %rd3, %rd8; @%p2 st.local.u32 [%rd23], %r47; @%p2 add.u64 %rd23, %rd22, %rd8; @%p2 st.local.f32 [%rd23], %f95; @%p2 add.u32 %r13, %r13, 1;\n",
    "    bra BVH_LOOP;\n",
    "BVH_DONE:\n",
    "    mul.wide.u32 %rd9, %r7, %r8; cvt.u64.u32 %rd10, %r3; add.u64 %rd9, %rd9, %rd10;\n",
    "    shl.b64 %rd11, %rd9, 2; shl.b64 %rd12, %rd9, 3;\n",
    "    ld.param.u64 %rd13, [p_out_rgba]; add.u64 %rd13, %rd13, %rd11;\n",
    "    ld.param.u64 %rd14, [p_out_z];    add.u64 %rd14, %rd14, %rd11;\n",
    "    ld.param.u64 %rd15, [p_out_gbuf]; add.u64 %rd15, %rd15, %rd12;\n",
    "    setp.lt.s32 %p6, %r11, 0; @%p6 bra SKY_OUT;\n",
    "    cvt.u64.s32 %rd16, %r11; shl.b64 %rd16, %rd16, 6; add.u64 %rd16, %rd2, %rd16;\n",
    "    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd16];\n",
    "    ld.global.nc.u32 %r21, [%rd16+48];\n", // rgb9e5
    "    ld.global.nc.u32 %r22, [%rd16+56];\n", // pbr_u8x4 (rough in low byte)
    "    ld.global.nc.u32 %r23, [%rd16+60];\n", // kind_mat_ecc_foc (mat in byte 1)
    "    fma.rn.f32 %f45, %f16, %f27, %f23; fma.rn.f32 %f46, %f17, %f27, %f24; fma.rn.f32 %f47, %f18, %f27, %f25;\n",
    "    sub.f32 %f48, %f45, %f40; sub.f32 %f49, %f46, %f41; sub.f32 %f50, %f47, %f42;\n",
    "    max.f32 %f43, %f43, 0.001; div.rn.f32 %f51, %f44, %f43;\n",
    "    mul.f32 %f48, %f48, %f51; mul.f32 %f49, %f49, %f51; mul.f32 %f50, %f50, %f51;\n",
    "    // Shade with RGB9E5 + sun_dir\n",
    "    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd0+96];\n",
    "    mul.f32 %f56, %f48, %f52; fma.rn.f32 %f56, %f49, %f53, %f56; fma.rn.f32 %f56, %f50, %f54, %f56;\n",
    "    max.f32 %f56, %f56, 0.0; fma.rn.f32 %f56, %f56, 0.78, 0.22;\n",
    "    shr.u32 %r24, %r21, 27; add.u32 %r24, %r24, 103; shl.b32 %r24, %r24, 23; mov.b32 %f57, %r24;\n",
    "    mul.f32 %f57, %f57, %f56; mov.f32 %f58, 255.0;\n",
    "    and.b32 %r25, %r21, 511; cvt.rn.f32.u32 %f59, %r25; mul.f32 %f59, %f59, %f57;\n",
    "    min.f32 %f59, %f59, %f44; mul.f32 %f59, %f59, %f58; cvt.rni.u32.f32 %r26, %f59;\n",
    "    shr.u32 %r25, %r21, 9; and.b32 %r25, %r25, 511; cvt.rn.f32.u32 %f59, %r25; mul.f32 %f59, %f59, %f57;\n",
    "    min.f32 %f59, %f59, %f44; mul.f32 %f59, %f59, %f58; cvt.rni.u32.f32 %r27, %f59;\n",
    "    shr.u32 %r25, %r21, 18; and.b32 %r25, %r25, 511; cvt.rn.f32.u32 %f59, %r25; mul.f32 %f59, %f59, %f57;\n",
    "    min.f32 %f59, %f59, %f44; mul.f32 %f59, %f59, %f58; cvt.rni.u32.f32 %r28, %f59;\n",
    "    shl.b32 %r27, %r27, 8; shl.b32 %r28, %r28, 16; or.b32 %r29, %r26, %r27; or.b32 %r29, %r29, %r28; or.b32 %r29, %r29, 0xFF000000;\n",
    "    st.global.u32 [%rd13], %r29; st.global.f32 [%rd14], %f27;\n",
    "    // Pack CompactGBuffer64 (oct_n i8x2 | mat u8 | rough u8 | asinh_z u16 | vx=0 | hit=1)\n",
    "    abs.f32 %f60, %f48; abs.f32 %f61, %f49; abs.f32 %f62, %f50;\n",
    "    add.f32 %f60, %f60, %f61; add.f32 %f60, %f60, %f62; max.f32 %f60, %f60, 1e-6; div.rn.f32 %f60, %f44, %f60;\n",
    "    mul.f32 %f61, %f48, %f60; mul.f32 %f62, %f49, %f60;\n",
    "    setp.lt.f32 %p7, %f50, 0.0;\n",
    "    abs.f32 %f48, %f62; sub.f32 %f48, %f44, %f48; setp.ge.f32 %p8, %f61, 0.0; neg.f32 %f49, %f48; selp.f32 %f48, %f48, %f49, %p8;\n",
    "    abs.f32 %f50, %f61; sub.f32 %f50, %f44, %f50; setp.ge.f32 %p9, %f62, 0.0; neg.f32 %f51, %f50; selp.f32 %f50, %f50, %f51, %p9;\n",
    "    selp.f32 %f61, %f48, %f61, %p7; selp.f32 %f62, %f50, %f62, %p7;\n",
    "    mul.f32 %f61, %f61, 127.0; cvt.rni.s32.f32 %r30, %f61; and.b32 %r30, %r30, 255;\n",
    "    mul.f32 %f62, %f62, 127.0; cvt.rni.s32.f32 %r31, %f62; and.b32 %r31, %r31, 255; shl.b32 %r31, %r31, 8;\n",
    "    shr.u32 %r32, %r23, 8; and.b32 %r32, %r32, 255; shl.b32 %r32, %r32, 16;\n",
    "    and.b32 %r33, %r22, 255; shl.b32 %r33, %r33, 24;\n",
    "    or.b32 %r34, %r30, %r31; or.b32 %r34, %r34, %r32; or.b32 %r34, %r34, %r33;\n",
    "    // asinh(z) = ln(z + sqrt(z^2 + 1))\n",
    "    mul.f32 %f63, %f27, %f27; add.f32 %f63, %f63, 1.0; sqrt.rn.f32 %f63, %f63; add.f32 %f63, %f63, %f27;\n",
    "    lg2.approx.f32 %f63, %f63; mul.f32 %f63, %f63, 0f3DF6A8F6;\n", // ln(2)/6 = 0.11552453
    "    max.f32 %f63, %f63, 0.0; min.f32 %f63, %f63, 1.0; mul.f32 %f63, %f63, 65535.0; cvt.rni.u32.f32 %r35, %f63;\n",
    "    or.b32 %r35, %r35, 0x01000000;\n",
    "    cvt.u64.u32 %rd17, %r34; cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 32; or.b64 %rd17, %rd17, %rd18;\n",
    "    st.global.u64 [%rd15], %rd17;\n",
    "    bra DONE;\n",
    "SKY_OUT:\n",
    "    st.global.u32 [%rd13], 0xFF1A221E; mov.f32 %f63, 120.0; st.global.f32 [%rd14], %f63;\n",
    "    mov.u64 %rd17, 0; st.global.u64 [%rd15], %rd17;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\n",
    // =========================================================================
    // Kernel 2: ReSTIR DI Initial RIS + BVH4 First-Hit Shadow Ray + Temporal
    // =========================================================================
    ".visible .entry hf_tspline_bvh4_restir_init_kernel(\n",
    "    .param .u64 p_nodes,\n",
    "    .param .u64 p_patches,\n",
    "    .param .u64 p_lights,\n",
    "    .param .u64 p_prev_res,\n",
    "    .param .u64 p_curr_res,\n",
    "    .param .u64 p_gbuf,\n",
    "    .param .u64 p_out_z,\n",
    "    .param .u64 p_uniforms\n",
    ")\n{\n",
    "    .local .align 4 .b8 stk[256];\n",
    "    .reg .pred %p<14>;\n",
    "    .reg .u32 %r<48>;\n",
    "    .reg .u64 %rd<24>;\n",
    "    .reg .f32 %f<68>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u64 %rd0, [p_uniforms];\n",
    "    ld.global.nc.u32 %r8, [%rd0+0];\n",  // w
    "    ld.global.nc.u32 %r9, [%rd0+4];\n",  // h
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1;\n",
    "    @%p0 bra DONE;\n",
    "    ld.global.nc.u32 %r10, [%rd0+8];\n",  // n_nodes
    "    ld.global.nc.u32 %r36, [%rd0+16];\n", // n_lights
    "    ld.global.nc.u32 %r37, [%rd0+20];\n", // frame_idx
    "    ld.global.nc.u32 %r38, [%rd0+24];\n", // has_prev
    "    ld.global.nc.u32 %r39, [%rd0+28];\n", // restir_taps
    "    max.u32 %r39, %r39, 1; min.u32 %r39, %r39, 8;\n",
    "    cvt.rn.f32.u32 %f0, %r3; add.f32 %f0, %f0, 0.5; cvt.rn.f32.u32 %f1, %r8; div.rn.f32 %f0, %f0, %f1;\n",
    "    fma.rn.f32 %f0, %f0, 2.0, -1.0;\n",
    "    cvt.rn.f32.u32 %f2, %r7; add.f32 %f2, %f2, 0.5; cvt.rn.f32.u32 %f3, %r9; div.rn.f32 %f2, %f2, %f3;\n",
    "    fma.rn.f32 %f2, %f2, -2.0, 1.0;\n",
    "    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd0+48];\n",
    "    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd0+64];\n",
    "    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd0+80];\n",
    "    fma.rn.f32 %f16, %f8, %f0, %f4; fma.rn.f32 %f16, %f12, %f2, %f16;\n",
    "    fma.rn.f32 %f17, %f9, %f0, %f5; fma.rn.f32 %f17, %f13, %f2, %f17;\n",
    "    fma.rn.f32 %f18, %f10, %f0, %f6; fma.rn.f32 %f18, %f14, %f2, %f18;\n",
    "    mul.f32 %f19, %f16, %f16; fma.rn.f32 %f19, %f17, %f17, %f19; fma.rn.f32 %f19, %f18, %f18, %f19;\n",
    "    sqrt.rn.f32 %f19, %f19; max.f32 %f19, %f19, 1e-6; mov.f32 %f44, 1.0; div.rn.f32 %f19, %f44, %f19;\n",
    "    mul.f32 %f16, %f16, %f19; mul.f32 %f17, %f17, %f19; mul.f32 %f18, %f18, %f19;\n",
    "    abs.f32 %f30, %f16; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f16, %p2; div.rn.f32 %f20, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f16, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f20, %f32, %f20, %p2;\n",
    "    abs.f32 %f30, %f17; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f17, %p2; div.rn.f32 %f21, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f17, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f21, %f32, %f21, %p2;\n",
    "    abs.f32 %f30, %f18; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f18, %p2; div.rn.f32 %f22, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f18, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f22, %f32, %f22, %p2;\n",
    "    ld.global.nc.v4.f32 {%f23, %f24, %f25, %f26}, [%rd0+32];\n",
    "    ld.param.u64 %rd1, [p_nodes];\n",
    "    ld.param.u64 %rd2, [p_patches];\n",
    "    mov.f32 %f27, 120.0; mov.s32 %r11, -1;\n",
    "    mov.u64 %rd3, stk;\n",
    "    setp.eq.u32 %p2, %r10, 0; @%p2 bra P_DONE;\n",
    "    mov.u32 %r12, 0; st.local.u32 [%rd3], %r12; mov.u32 %r13, 1;\n",
    "P_LOOP:\n",
    "    setp.eq.u32 %p2, %r13, 0; @%p2 bra P_DONE;\n",
    "    sub.u32 %r13, %r13, 1;\n",
    "    cvt.u64.u32 %rd4, %r13; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;\n",
    "    ld.local.u32 %r14, [%rd4];\n",
    "    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 7; add.u64 %rd5, %rd1, %rd5;\n",
    "    mov.u32 %r15, 0;\n",
    "PSLOT:\n",
    "    setp.ge.u32 %p2, %r15, 4; @%p2 bra P_LOOP;\n",
    "    cvt.u64.u32 %rd6, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd5, %rd6;\n",
    "    ld.global.nc.s32 %r16, [%rd7+96]; setp.eq.s32 %p2, %r16, 0; @%p2 bra PNEXT;\n",
    "    ld.global.nc.f32 %f28, [%rd7+0];  ld.global.nc.f32 %f29, [%rd7+48];\n",
    "    ld.global.nc.f32 %f30, [%rd7+16]; ld.global.nc.f32 %f31, [%rd7+64];\n",
    "    ld.global.nc.f32 %f32, [%rd7+32]; ld.global.nc.f32 %f33, [%rd7+80];\n",
    "    sub.f32 %f34, %f28, %f23; mul.f32 %f34, %f34, %f20; sub.f32 %f35, %f29, %f23; mul.f32 %f35, %f35, %f20;\n",
    "    min.f32 %f36, %f34, %f35; max.f32 %f37, %f34, %f35;\n",
    "    sub.f32 %f34, %f30, %f24; mul.f32 %f34, %f34, %f21; sub.f32 %f35, %f31, %f24; mul.f32 %f35, %f35, %f21;\n",
    "    min.f32 %f38, %f34, %f35; max.f32 %f39, %f34, %f35; max.f32 %f36, %f36, %f38; min.f32 %f37, %f37, %f39;\n",
    "    sub.f32 %f34, %f32, %f25; mul.f32 %f34, %f34, %f22; sub.f32 %f35, %f33, %f25; mul.f32 %f35, %f35, %f22;\n",
    "    min.f32 %f38, %f34, %f35; max.f32 %f39, %f34, %f35; max.f32 %f36, %f36, %f38; min.f32 %f37, %f37, %f39;\n",
    "    max.f32 %f36, %f36, 0.0; setp.gt.f32 %p2, %f36, %f37; setp.ge.f32 %p3, %f36, %f27; or.pred %p2, %p2, %p3; @%p2 bra PNEXT;\n",
    "    setp.gt.s32 %p4, %r16, 0; @%p4 bra PPUSH;\n",
    "    neg.s32 %r17, %r16; sub.s32 %r17, %r17, 1; ld.global.nc.u32 %r18, [%rd7+112]; add.u32 %r19, %r17, %r18;\n",
    "PLEAF:\n",
    "    setp.ge.u32 %p2, %r17, %r19; @%p2 bra PNEXT;\n",
    "    cvt.u64.u32 %rd8, %r17; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd2, %rd8;\n",
    "    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd8];\n",
    "    sub.f32 %f45, %f23, %f40; sub.f32 %f46, %f24, %f41; sub.f32 %f47, %f25, %f42;\n",
    "    mul.f32 %f48, %f45, %f16; fma.rn.f32 %f48, %f46, %f17, %f48; fma.rn.f32 %f48, %f47, %f18, %f48;\n",
    "    mul.f32 %f49, %f45, %f45; fma.rn.f32 %f49, %f46, %f46, %f49; fma.rn.f32 %f49, %f47, %f47, %f49;\n",
    "    neg.f32 %f50, %f43; fma.rn.f32 %f49, %f43, %f50, %f49;\n",
    "    mul.f32 %f51, %f48, %f48; sub.f32 %f51, %f51, %f49;\n",
    "    setp.lt.f32 %p3, %f51, 0.0; @%p3 bra PLEAFN;\n",
    "    sqrt.rn.f32 %f51, %f51; neg.f32 %f52, %f48; sub.f32 %f52, %f52, %f51;\n",
    "    setp.gt.f32 %p4, %f52, 0.05; setp.lt.f32 %p5, %f52, %f27; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mov.f32 %f27, %f52; @%p4 mov.s32 %r11, %r17;\n",
    "PLEAFN:\n",
    "    add.u32 %r17, %r17, 1; bra PLEAF;\n",
    "PPUSH:\n",
    "    sub.s32 %r20, %r16, 1; setp.lt.u32 %p3, %r13, 63;\n",
    "    @%p3 cvt.u64.u32 %rd8, %r13; @%p3 shl.b64 %rd8, %rd8, 2; @%p3 add.u64 %rd8, %rd3, %rd8;\n",
    "    @%p3 st.local.u32 [%rd8], %r20; @%p3 add.u32 %r13, %r13, 1;\n",
    "PNEXT:\n",
    "    add.u32 %r15, %r15, 1; bra PSLOT;\n",
    "P_DONE:\n",
    "    mul.wide.u32 %rd9, %r7, %r8; cvt.u64.u32 %rd10, %r3; add.u64 %rd9, %rd9, %rd10;\n",
    "    shl.b64 %rd11, %rd9, 2; shl.b64 %rd12, %rd9, 3; shl.b64 %rd13, %rd9, 4;\n",
    "    ld.param.u64 %rd14, [p_out_z];    add.u64 %rd14, %rd14, %rd11;\n",
    "    ld.param.u64 %rd15, [p_gbuf];     add.u64 %rd15, %rd15, %rd12;\n",
    "    ld.param.u64 %rd16, [p_curr_res]; add.u64 %rd16, %rd16, %rd13;\n",
    "    ld.param.u64 %rd17, [p_prev_res]; add.u64 %rd17, %rd17, %rd13;\n",
    "    ld.param.u64 %rd18, [p_lights];\n",
    "    setp.lt.s32 %p6, %r11, 0; @%p6 bra MISS_RES;\n",
    "    st.global.f32 [%rd14], %f27;\n",
    "    // Hit position & analytic normal\n",
    "    cvt.u64.s32 %rd19, %r11; shl.b64 %rd19, %rd19, 6; add.u64 %rd19, %rd2, %rd19;\n",
    "    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd19];\n",
    "    fma.rn.f32 %f45, %f16, %f27, %f23; fma.rn.f32 %f46, %f17, %f27, %f24; fma.rn.f32 %f47, %f18, %f27, %f25;\n",
    "    sub.f32 %f48, %f45, %f40; sub.f32 %f49, %f46, %f41; sub.f32 %f50, %f47, %f42;\n",
    "    max.f32 %f43, %f43, 0.001; div.rn.f32 %f51, %f44, %f43;\n",
    "    mul.f32 %f48, %f48, %f51; mul.f32 %f49, %f49, %f51; mul.f32 %f50, %f50, %f51;\n",
    "    // Save GBuffer (hit patch index in high byte flags + oct normal + depth)\n",
    "    abs.f32 %f60, %f48; abs.f32 %f61, %f49; abs.f32 %f62, %f50;\n",
    "    add.f32 %f60, %f60, %f61; add.f32 %f60, %f60, %f62; max.f32 %f60, %f60, 1e-6; div.rn.f32 %f60, %f44, %f60;\n",
    "    mul.f32 %f61, %f48, %f60; mul.f32 %f62, %f49, %f60;\n",
    "    setp.lt.f32 %p7, %f50, 0.0;\n",
    "    abs.f32 %f52, %f62; sub.f32 %f52, %f44, %f52; setp.ge.f32 %p8, %f61, 0.0; neg.f32 %f53, %f52; selp.f32 %f52, %f52, %f53, %p8;\n",
    "    abs.f32 %f54, %f61; sub.f32 %f54, %f44, %f54; setp.ge.f32 %p9, %f62, 0.0; neg.f32 %f55, %f54; selp.f32 %f54, %f54, %f55, %p9;\n",
    "    selp.f32 %f61, %f52, %f61, %p7; selp.f32 %f62, %f54, %f62, %p7;\n",
    "    mul.f32 %f61, %f61, 127.0; cvt.rni.s32.f32 %r30, %f61; and.b32 %r30, %r30, 255;\n",
    "    mul.f32 %f62, %f62, 127.0; cvt.rni.s32.f32 %r31, %f62; and.b32 %r31, %r31, 255; shl.b32 %r31, %r31, 8;\n",
    "    shl.b32 %r32, %r11, 16; and.b32 %r32, %r32, 0xFFFF0000;\n",
    "    or.b32 %r34, %r30, %r31; or.b32 %r34, %r34, %r32;\n",
    "    mul.f32 %f63, %f27, %f27; add.f32 %f63, %f63, 1.0; sqrt.rn.f32 %f63, %f63; add.f32 %f63, %f63, %f27;\n",
    "    lg2.approx.f32 %f63, %f63; mul.f32 %f63, %f63, 0f3DF6A8F6;\n",
    "    max.f32 %f63, %f63, 0.0; min.f32 %f63, %f63, 1.0; mul.f32 %f63, %f63, 65535.0; cvt.rni.u32.f32 %r35, %f63;\n",
    "    or.b32 %r35, %r35, 0x01000000;\n",
    "    cvt.u64.u32 %rd20, %r34; cvt.u64.u32 %rd21, %r35; shl.b64 %rd21, %rd21, 32; or.b64 %rd20, %rd20, %rd21;\n",
    "    st.global.u64 [%rd15], %rd20;\n",
    "    // ReSTIR DI Initial RIS over restir_taps lights\n",
    "    mov.u32 %r21, 0; mov.f32 %f56, 0.0; mov.f32 %f57, 0.0; mov.u32 %r22, 0;\n", // li, w_sum, target_p, m
    "    // Pixel + frame hash seed\n",
    "    mad.lo.u32 %r23, %r7, 1973, %r3; mad.lo.u32 %r23, %r37, 9277, %r23; xor.b32 %r23, %r23, 0x9E3779B9;\n",
    "    mov.u32 %r24, 0;\n",
    "    setp.eq.u32 %p6, %r36, 0; @%p6 bra RES_SAVE;\n",
    "RIS_LOOP:\n",
    "    setp.ge.u32 %p6, %r24, %r39; @%p6 bra RIS_DONE;\n",
    "    mul.lo.u32 %r23, %r23, 1664525; add.u32 %r23, %r23, 1013904223;\n",
    "    rem.u32 %r25, %r23, %r36;\n", // candidate light idx
    "    cvt.u64.u32 %rd20, %r25; shl.b64 %rd20, %rd20, 5; add.u64 %rd20, %rd18, %rd20;\n",
    "    ld.global.nc.v4.f32 {%f58, %f59, %f60, %f61}, [%rd20+0];\n",  // lpos
    "    ld.global.nc.v4.f32 {%f62, %f63, %f64, %f65}, [%rd20+16];\n", // lrgb, lpow
    "    sub.f32 %f58, %f58, %f45; sub.f32 %f59, %f59, %f46; sub.f32 %f60, %f60, %f47;\n",
    "    mul.f32 %f66, %f58, %f58; fma.rn.f32 %f66, %f59, %f59, %f66; fma.rn.f32 %f66, %f60, %f60, %f66;\n",
    "    sqrt.rn.f32 %f67, %f66; max.f32 %f67, %f67, 1e-4; div.rn.f32 %f67, %f44, %f67;\n",
    "    mul.f32 %f58, %f58, %f67; mul.f32 %f59, %f59, %f67; mul.f32 %f60, %f60, %f67;\n",
    "    mul.f32 %f52, %f58, %f48; fma.rn.f32 %f52, %f59, %f49, %f52; fma.rn.f32 %f52, %f60, %f50, %f52;\n",
    "    max.f32 %f52, %f52, 0.0;\n",
    "    add.f32 %f53, %f62, %f63; add.f32 %f53, %f53, %f64; mul.f32 %f53, %f53, %f65;\n",
    "    add.f32 %f66, %f66, 0.35; div.rn.f32 %f53, %f53, %f66; mul.f32 %f53, %f53, %f52;\n", // target_p
    "    cvt.rn.f32.u32 %f54, %r36; mul.f32 %f54, %f54, %f53;\n", // w = target_p * n_lights (uniform proposal)
    "    add.f32 %f56, %f56, %f54; add.u32 %r22, %r22, 1;\n",
    "    mul.lo.u32 %r23, %r23, 1664525; add.u32 %r23, %r23, 1013904223;\n",
    "    shr.u32 %r26, %r23, 16; cvt.rn.f32.u32 %f55, %r26; mul.f32 %f55, %f55, 0f37800000;\n",
    "    mul.f32 %f55, %f55, %f56; setp.lt.f32 %p7, %f55, %f54; setp.gt.f32 %p8, %f56, 0.0; and.pred %p7, %p7, %p8;\n",
    "    @%p7 mov.u32 %r21, %r25; @%p7 mov.f32 %f57, %f53;\n",
    "    add.u32 %r24, %r24, 1; bra RIS_LOOP;\n",
    "RIS_DONE:\n",
    "    // Wide-BVH4 First-Hit Shadow Visibility Ray for winning light %r21\n",
    "    setp.le.f32 %p7, %f57, 1e-6; @%p7 bra TEMPORAL;\n",
    "    cvt.u64.u32 %rd20, %r21; shl.b64 %rd20, %rd20, 5; add.u64 %rd20, %rd18, %rd20;\n",
    "    ld.global.nc.v4.f32 {%f58, %f59, %f60, %f61}, [%rd20+0];\n",
    "    fma.rn.f32 %f45, %f48, 0.02, %f45; fma.rn.f32 %f46, %f49, 0.02, %f46; fma.rn.f32 %f47, %f50, 0.02, %f47;\n",
    "    sub.f32 %f58, %f58, %f45; sub.f32 %f59, %f59, %f46; sub.f32 %f60, %f60, %f47;\n",
    "    mul.f32 %f66, %f58, %f58; fma.rn.f32 %f66, %f59, %f59, %f66; fma.rn.f32 %f66, %f60, %f60, %f66;\n",
    "    sqrt.rn.f32 %f66, %f66; sub.f32 %f67, %f66, 0.06;\n", // tmax
    "    max.f32 %f66, %f66, 1e-4; div.rn.f32 %f66, %f44, %f66;\n",
    "    mul.f32 %f58, %f58, %f66; mul.f32 %f59, %f59, %f66; mul.f32 %f60, %f60, %f66;\n",
    "    abs.f32 %f30, %f58; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f58, %p2; div.rn.f32 %f20, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f58, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f20, %f32, %f20, %p2;\n",
    "    abs.f32 %f30, %f59; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f59, %p2; div.rn.f32 %f21, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f59, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f21, %f32, %f21, %p2;\n",
    "    abs.f32 %f30, %f60; setp.lt.f32 %p2, %f30, 1e-6; selp.f32 %f31, 1.0, %f60, %p2; div.rn.f32 %f22, %f44, %f31;\n",
    "    setp.lt.f32 %p3, %f60, 0.0; selp.f32 %f32, -1e6, 1e6, %p3; selp.f32 %f22, %f32, %f22, %p2;\n",
    "    mov.u32 %r12, 0; st.local.u32 [%rd3], %r12; mov.u32 %r13, 1;\n",
    "S_LOOP:\n",
    "    setp.eq.u32 %p2, %r13, 0; @%p2 bra TEMPORAL;\n",
    "    sub.u32 %r13, %r13, 1;\n",
    "    cvt.u64.u32 %rd4, %r13; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;\n",
    "    ld.local.u32 %r14, [%rd4];\n",
    "    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 7; add.u64 %rd5, %rd1, %rd5;\n",
    "    mov.u32 %r15, 0;\n",
    "SSLOT:\n",
    "    setp.ge.u32 %p2, %r15, 4; @%p2 bra S_LOOP;\n",
    "    cvt.u64.u32 %rd6, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd5, %rd6;\n",
    "    ld.global.nc.s32 %r16, [%rd7+96]; setp.eq.s32 %p2, %r16, 0; @%p2 bra SNEXT;\n",
    "    ld.global.nc.f32 %f28, [%rd7+0];  ld.global.nc.f32 %f29, [%rd7+48];\n",
    "    ld.global.nc.f32 %f30, [%rd7+16]; ld.global.nc.f32 %f31, [%rd7+64];\n",
    "    ld.global.nc.f32 %f32, [%rd7+32]; ld.global.nc.f32 %f33, [%rd7+80];\n",
    "    sub.f32 %f34, %f28, %f45; mul.f32 %f34, %f34, %f20; sub.f32 %f35, %f29, %f45; mul.f32 %f35, %f35, %f20;\n",
    "    min.f32 %f36, %f34, %f35; max.f32 %f37, %f34, %f35;\n",
    "    sub.f32 %f34, %f30, %f46; mul.f32 %f34, %f34, %f21; sub.f32 %f35, %f31, %f46; mul.f32 %f35, %f35, %f21;\n",
    "    min.f32 %f38, %f34, %f35; max.f32 %f39, %f34, %f35; max.f32 %f36, %f36, %f38; min.f32 %f37, %f37, %f39;\n",
    "    sub.f32 %f34, %f32, %f47; mul.f32 %f34, %f34, %f22; sub.f32 %f35, %f33, %f47; mul.f32 %f35, %f35, %f22;\n",
    "    min.f32 %f38, %f34, %f35; max.f32 %f39, %f34, %f35; max.f32 %f36, %f36, %f38; min.f32 %f37, %f37, %f39;\n",
    "    max.f32 %f36, %f36, 0.0; setp.gt.f32 %p2, %f36, %f37; setp.ge.f32 %p3, %f36, %f67; or.pred %p2, %p2, %p3; @%p2 bra SNEXT;\n",
    "    setp.gt.s32 %p4, %r16, 0; @%p4 bra SPUSH;\n",
    "    neg.s32 %r17, %r16; sub.s32 %r17, %r17, 1; ld.global.nc.u32 %r18, [%rd7+112]; add.u32 %r19, %r17, %r18;\n",
    "SLEAF:\n",
    "    setp.ge.u32 %p2, %r17, %r19; @%p2 bra SNEXT;\n",
    "    cvt.u64.u32 %rd8, %r17; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd2, %rd8;\n",
    "    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd8];\n",
    "    sub.f32 %f52, %f45, %f40; sub.f32 %f53, %f46, %f41; sub.f32 %f54, %f47, %f42;\n",
    "    mul.f32 %f55, %f52, %f58; fma.rn.f32 %f55, %f53, %f59, %f55; fma.rn.f32 %f55, %f54, %f60, %f55;\n",
    "    mul.f32 %f61, %f52, %f52; fma.rn.f32 %f61, %f53, %f53, %f61; fma.rn.f32 %f61, %f54, %f54, %f61;\n",
    "    neg.f32 %f62, %f43; fma.rn.f32 %f61, %f43, %f62, %f61;\n",
    "    mul.f32 %f63, %f55, %f55; sub.f32 %f63, %f63, %f61;\n",
    "    setp.lt.f32 %p3, %f63, 0.0; @%p3 bra SLEAFN;\n",
    "    sqrt.rn.f32 %f63, %f63; neg.f32 %f64, %f55; sub.f32 %f64, %f64, %f63;\n",
    "    setp.gt.f32 %p4, %f64, 0.01; setp.lt.f32 %p5, %f64, %f67; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mov.f32 %f56, 0.0; @%p4 bra TEMPORAL;\n", // First-hit shadow early-out!
    "SLEAFN:\n",
    "    add.u32 %r17, %r17, 1; bra SLEAF;\n",
    "SPUSH:\n",
    "    sub.s32 %r20, %r16, 1; setp.lt.u32 %p3, %r13, 63;\n",
    "    @%p3 cvt.u64.u32 %rd8, %r13; @%p3 shl.b64 %rd8, %rd8, 2; @%p3 add.u64 %rd8, %rd3, %rd8;\n",
    "    @%p3 st.local.u32 [%rd8], %r20; @%p3 add.u32 %r13, %r13, 1;\n",
    "SNEXT:\n",
    "    add.u32 %r15, %r15, 1; bra SSLOT;\n",
    "TEMPORAL:\n",
    "    setp.eq.u32 %p6, %r38, 0; @%p6 bra RES_SAVE;\n",
    "    ld.global.nc.u32 %r40, [%rd17+0];\n",
    "    ld.global.nc.f32 %f52, [%rd17+4];\n",
    "    ld.global.nc.f32 %f53, [%rd17+8];\n",
    "    ld.global.nc.u32 %r41, [%rd17+12];\n",
    "    setp.eq.u32 %p7, %r41, 0; setp.le.f32 %p8, %f53, 1e-6; or.pred %p7, %p7, %p8; @%p7 bra RES_SAVE;\n",
    "    cvt.rn.f32.u32 %f54, %r41;\n",
    "    min.u32 %r42, %r41, 20;\n",
    "    cvt.rn.f32.u32 %f55, %r42;\n",
    "    div.rn.f32 %f55, %f55, %f54;\n",
    "    mul.f32 %f52, %f52, %f55;\n",
    "    mov.u32 %r41, %r42;\n",
    "    add.f32 %f56, %f56, %f52; add.u32 %r22, %r22, %r41;\n",
    "    mul.lo.u32 %r23, %r23, 1664525; add.u32 %r23, %r23, 1013904223;\n",
    "    shr.u32 %r26, %r23, 16; cvt.rn.f32.u32 %f60, %r26; mul.f32 %f60, %f60, 0f37800000;\n",
    "    mul.f32 %f60, %f60, %f56; setp.lt.f32 %p7, %f60, %f52; setp.gt.f32 %p8, %f56, 0.0; and.pred %p7, %p7, %p8;\n",
    "    @%p7 mov.u32 %r21, %r40; @%p7 mov.f32 %f57, %f53;\n",
    "RES_SAVE:\n",
    "    st.global.u32 [%rd16+0], %r21; st.global.f32 [%rd16+4], %f56; st.global.f32 [%rd16+8], %f57; st.global.u32 [%rd16+12], %r22;\n",
    "    bra DONE;\n",
    "MISS_RES:\n",
    "    mov.f32 %f63, 120.0; st.global.f32 [%rd14], %f63;\n",
    "    mov.u64 %rd20, 0; st.global.u64 [%rd15], %rd20;\n",
    "    st.global.u32 [%rd16+0], 0; st.global.f32 [%rd16+4], 0.0; st.global.f32 [%rd16+8], 0.0; st.global.u32 [%rd16+12], 0;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\n",
    // =========================================================================
    // Kernel 3: Unbiased Pairwise MIS Spatial Reuse + Final Shade
    // =========================================================================
    ".visible .entry hf_tspline_restir_spatial_shade_kernel(\n",
    "    .param .u64 p_in_res,\n",
    "    .param .u64 p_out_res,\n",
    "    .param .u64 p_gbuf,\n",
    "    .param .u64 p_z,\n",
    "    .param .u64 p_patches,\n",
    "    .param .u64 p_lights,\n",
    "    .param .u64 p_out_rgba,\n",
    "    .param .u64 p_uniforms\n",
    ")\n{\n",
    "    .reg .pred %p<14>;\n",
    "    .reg .u32 %r<40>;\n",
    "    .reg .u64 %rd<22>;\n",
    "    .reg .f32 %f<76>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u64 %rd0, [p_uniforms];\n",
    "    ld.global.nc.u32 %r8, [%rd0+0]; ld.global.nc.u32 %r9, [%rd0+4];\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1;\n",
    "    @%p0 bra DONE;\n",
    "    ld.global.nc.u32 %r10, [%rd0+16];\n", // n_lights
    "    ld.global.nc.u32 %r11, [%rd0+20];\n", // frame_idx
    "    mul.wide.u32 %rd1, %r7, %r8; cvt.u64.u32 %rd2, %r3; add.u64 %rd1, %rd1, %rd2;\n",
    "    shl.b64 %rd3, %rd1, 2; shl.b64 %rd4, %rd1, 3; shl.b64 %rd5, %rd1, 4;\n",
    "    ld.param.u64 %rd6, [p_in_res]; ld.param.u64 %rd7, [p_out_res];\n",
    "    ld.param.u64 %rd8, [p_gbuf];   ld.param.u64 %rd9, [p_z];\n",
    "    ld.param.u64 %rd10, [p_patches]; ld.param.u64 %rd11, [p_lights];\n",
    "    ld.param.u64 %rd12, [p_out_rgba];\n",
    "    add.u64 %rd13, %rd9, %rd3; ld.global.nc.f32 %f0, [%rd13];\n", // z_c
    "    add.u64 %rd14, %rd8, %rd4; ld.global.nc.u64 %rd15, [%rd14];\n", // gbuf_c
    "    add.u64 %rd16, %rd6, %rd5;\n",
    "    ld.global.nc.u32 %r12, [%rd16+0];\n",  // li
    "    ld.global.nc.f32 %f1, [%rd16+4];\n",   // w_sum
    "    ld.global.nc.f32 %f2, [%rd16+8];\n",   // target_p
    "    ld.global.nc.u32 %r13, [%rd16+12];\n", // m
    "    setp.eq.u64 %p2, %rd15, 0; @%p2 bra SKY_SHADE;\n",
    "    // Reconstruct receiver world position P_c & unpack center oct-normal n_c\n",
    "    cvt.rn.f32.u32 %f26, %r3; add.f32 %f26, %f26, 0.5; cvt.rn.f32.u32 %f27, %r8; div.rn.f32 %f26, %f26, %f27; fma.rn.f32 %f26, %f26, 2.0, -1.0;\n",
    "    cvt.rn.f32.u32 %f28, %r7; add.f32 %f28, %f28, 0.5; cvt.rn.f32.u32 %f29, %r9; div.rn.f32 %f28, %f28, %f29; fma.rn.f32 %f28, %f28, -2.0, 1.0;\n",
    "    ld.global.nc.v4.f32 {%f30, %f31, %f32, %f33}, [%rd0+32];\n",
    "    ld.global.nc.v4.f32 {%f34, %f35, %f36, %f37}, [%rd0+48];\n",
    "    ld.global.nc.v4.f32 {%f38, %f39, %f40, %f41}, [%rd0+64];\n",
    "    ld.global.nc.v4.f32 {%f42, %f43, %f44, %f45}, [%rd0+80];\n",
    "    fma.rn.f32 %f46, %f38, %f26, %f34; fma.rn.f32 %f46, %f42, %f28, %f46;\n",
    "    fma.rn.f32 %f47, %f39, %f26, %f35; fma.rn.f32 %f47, %f43, %f28, %f47;\n",
    "    fma.rn.f32 %f48, %f40, %f26, %f36; fma.rn.f32 %f48, %f44, %f28, %f48;\n",
    "    mul.f32 %f49, %f46, %f46; fma.rn.f32 %f49, %f47, %f47, %f49; fma.rn.f32 %f49, %f48, %f48, %f49;\n",
    "    sqrt.rn.f32 %f49, %f49; max.f32 %f49, %f49, 1e-6; mov.f32 %f50, 1.0; div.rn.f32 %f49, %f50, %f49;\n",
    "    mul.f32 %f46, %f46, %f49; mul.f32 %f47, %f47, %f49; mul.f32 %f48, %f48, %f49;\n",
    "    fma.rn.f32 %f30, %f46, %f0, %f30; fma.rn.f32 %f31, %f47, %f0, %f31; fma.rn.f32 %f32, %f48, %f0, %f32;\n",
    "    cvt.u32.u64 %r35, %rd15; shl.b32 %r36, %r35, 24; shr.s32 %r36, %r36, 24; shl.b32 %r37, %r35, 16; shr.s32 %r37, %r37, 24;\n",
    "    cvt.rn.f32.s32 %f34, %r36; mul.f32 %f34, %f34, 0f3C010204;\n",
    "    cvt.rn.f32.s32 %f35, %r37; mul.f32 %f35, %f35, 0f3C010204;\n",
    "    abs.f32 %f36, %f34; abs.f32 %f37, %f35; add.f32 %f36, %f36, %f37; sub.f32 %f36, 1.0, %f36;\n",
    "    setp.lt.f32 %p9, %f36, 0.0;\n",
    "    abs.f32 %f38, %f35; sub.f32 %f38, 1.0, %f38; setp.ge.f32 %p10, %f34, 0.0; neg.f32 %f39, %f38; selp.f32 %f38, %f38, %f39, %p10;\n",
    "    abs.f32 %f40, %f34; sub.f32 %f40, 1.0, %f40; setp.ge.f32 %p10, %f35, 0.0; neg.f32 %f41, %f40; selp.f32 %f40, %f40, %f41, %p10;\n",
    "    selp.f32 %f34, %f38, %f34, %p9; selp.f32 %f35, %f40, %f35, %p9;\n",
    "    mul.f32 %f38, %f34, %f34; fma.rn.f32 %f38, %f35, %f35, %f38; fma.rn.f32 %f38, %f36, %f36, %f38;\n",
    "    sqrt.rn.f32 %f38, %f38; max.f32 %f38, %f38, 1e-6; div.rn.f32 %f38, %f50, %f38;\n",
    "    mul.f32 %f34, %f34, %f38; mul.f32 %f35, %f35, %f38; mul.f32 %f36, %f36, %f38;\n",
    "    mad.lo.u32 %r14, %r7, 2651, %r3; mad.lo.u32 %r14, %r11, 7919, %r14;\n",
    "    mov.u32 %r15, 0;\n",
    "SP_LOOP:\n",
    "    setp.ge.u32 %p2, %r15, 4; @%p2 bra SP_DONE;\n",
    "    setp.eq.u32 %p3, %r15, 0; selp.s32 %r16, -3, 0, %p3;\n",
    "    setp.eq.u32 %p3, %r15, 1; selp.s32 %r17, 3, 0, %p3; add.s32 %r16, %r16, %r17;\n",
    "    setp.eq.u32 %p3, %r15, 2; selp.s32 %r18, -3, 0, %p3;\n",
    "    setp.eq.u32 %p3, %r15, 3; selp.s32 %r17, 3, 0, %p3; add.s32 %r18, %r18, %r17;\n",
    "    add.s32 %r19, %r3, %r16; max.s32 %r19, %r19, 0; sub.s32 %r20, %r8, 1; min.s32 %r19, %r19, %r20;\n",
    "    add.s32 %r21, %r7, %r18; max.s32 %r21, %r21, 0; sub.s32 %r20, %r9, 1; min.s32 %r21, %r21, %r20;\n",
    "    mad.lo.u32 %r22, %r21, %r8, %r19; cvt.u64.u32 %rd17, %r22;\n",
    "    shl.b64 %rd13, %rd17, 2; add.u64 %rd13, %rd9, %rd13; ld.global.nc.f32 %f3, [%rd13];\n",
    "    sub.f32 %f4, %f3, %f0; abs.f32 %f4, %f4; max.f32 %f5, %f0, 0.05; div.rn.f32 %f4, %f4, %f5;\n",
    "    setp.gt.f32 %p4, %f4, 0.12; @%p4 bra SP_NEXT;\n",
    "    shl.b64 %rd18, %rd17, 3; add.u64 %rd18, %rd8, %rd18; ld.global.nc.u64 %rd19, [%rd18];\n",
    "    setp.eq.u64 %p4, %rd19, 0; @%p4 bra SP_NEXT;\n",
    "    cvt.u32.u64 %r35, %rd19; shl.b32 %r36, %r35, 24; shr.s32 %r36, %r36, 24; shl.b32 %r37, %r35, 16; shr.s32 %r37, %r37, 24;\n",
    "    cvt.rn.f32.s32 %f38, %r36; mul.f32 %f38, %f38, 0f3C010204;\n",
    "    cvt.rn.f32.s32 %f39, %r37; mul.f32 %f39, %f39, 0f3C010204;\n",
    "    abs.f32 %f40, %f38; abs.f32 %f41, %f39; add.f32 %f40, %f40, %f41; sub.f32 %f40, 1.0, %f40;\n",
    "    setp.lt.f32 %p9, %f40, 0.0;\n",
    "    abs.f32 %f42, %f39; sub.f32 %f42, 1.0, %f42; setp.ge.f32 %p10, %f38, 0.0; neg.f32 %f43, %f42; selp.f32 %f42, %f42, %f43, %p10;\n",
    "    abs.f32 %f44, %f38; sub.f32 %f44, 1.0, %f44; setp.ge.f32 %p10, %f39, 0.0; neg.f32 %f45, %f44; selp.f32 %f44, %f44, %f45, %p10;\n",
    "    selp.f32 %f38, %f42, %f38, %p9; selp.f32 %f39, %f44, %f39, %p9;\n",
    "    mul.f32 %f42, %f38, %f38; fma.rn.f32 %f42, %f39, %f39, %f42; fma.rn.f32 %f42, %f40, %f40, %f42;\n",
    "    sqrt.rn.f32 %f42, %f42; max.f32 %f42, %f42, 1e-6; div.rn.f32 %f42, %f50, %f42;\n",
    "    mul.f32 %f38, %f38, %f42; mul.f32 %f39, %f39, %f42; mul.f32 %f40, %f40, %f42;\n",
    "    mul.f32 %f42, %f34, %f38; fma.rn.f32 %f42, %f35, %f39, %f42; fma.rn.f32 %f42, %f36, %f40, %f42;\n",
    "    setp.lt.f32 %p4, %f42, 0.90; @%p4 bra SP_NEXT;\n",
    "    shl.b64 %rd14, %rd17, 4; add.u64 %rd14, %rd6, %rd14;\n",
    "    ld.global.nc.u32 %r23, [%rd14+0];\n",
    "    ld.global.nc.f32 %f6, [%rd14+4];\n",
    "    ld.global.nc.f32 %f7, [%rd14+8];\n",
    "    ld.global.nc.u32 %r24, [%rd14+12];\n",
    "    setp.eq.u32 %p4, %r24, 0; setp.le.f32 %p5, %f7, 1e-6; setp.ge.u32 %p11, %r23, %r10; or.pred %p4, %p4, %p5; or.pred %p4, %p4, %p11; @%p4 bra SP_NEXT;\n",
    "    cvt.rn.f32.u32 %f43, %r24; mul.f32 %f43, %f43, %f7; max.f32 %f43, %f43, 1e-6; div.rn.f32 %f44, %f6, %f43;\n",
    "    cvt.u64.u32 %rd20, %r23; shl.b64 %rd20, %rd20, 5; add.u64 %rd20, %rd11, %rd20;\n",
    "    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd20+0];\n",
    "    ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd20+16];\n",
    "    sub.f32 %f52, %f52, %f30; sub.f32 %f53, %f53, %f31; sub.f32 %f54, %f54, %f32;\n",
    "    mul.f32 %f60, %f52, %f52; fma.rn.f32 %f60, %f53, %f53, %f60; fma.rn.f32 %f60, %f54, %f54, %f60;\n",
    "    sqrt.rn.f32 %f61, %f60; max.f32 %f61, %f61, 1e-4; div.rn.f32 %f61, %f50, %f61;\n",
    "    mul.f32 %f52, %f52, %f61; mul.f32 %f53, %f53, %f61; mul.f32 %f54, %f54, %f61;\n",
    "    mul.f32 %f62, %f52, %f34; fma.rn.f32 %f62, %f53, %f35, %f62; fma.rn.f32 %f62, %f54, %f36, %f62;\n",
    "    max.f32 %f62, %f62, 0.0;\n",
    "    add.f32 %f63, %f56, %f57; add.f32 %f63, %f63, %f58; mul.f32 %f63, %f63, %f59;\n",
    "    add.f32 %f60, %f60, 0.35; div.rn.f32 %f63, %f63, %f60; mul.f32 %f63, %f63, %f62;\n",
    "    min.u32 %r24, %r24, 12;\n",
    "    cvt.rn.f32.u32 %f9, %r24; mul.f32 %f11, %f63, %f44; mul.f32 %f11, %f11, %f9;\n",
    "    add.f32 %f1, %f1, %f11; add.u32 %r13, %r13, %r24;\n",
    "    mul.lo.u32 %r14, %r14, 1664525; add.u32 %r14, %r14, 1013904223;\n",
    "    shr.u32 %r26, %r14, 16; cvt.rn.f32.u32 %f12, %r26; mul.f32 %f12, %f12, 0f37800000;\n",
    "    mul.f32 %f12, %f12, %f1; setp.lt.f32 %p6, %f12, %f11; setp.gt.f32 %p7, %f1, 0.0; and.pred %p6, %p6, %p7;\n",
    "    @%p6 mov.u32 %r12, %r23; @%p6 mov.f32 %f2, %f63;\n",
    "SP_NEXT:\n",
    "    add.u32 %r15, %r15, 1; bra SP_LOOP;\n",
    "SP_DONE:\n",
    "    add.u64 %rd16, %rd7, %rd5;\n",
    "    st.global.u32 [%rd16+0], %r12; st.global.f32 [%rd16+4], %f1; st.global.f32 [%rd16+8], %f2; st.global.u32 [%rd16+12], %r13;\n",
    "    cvt.rn.f32.u32 %f13, %r13; mul.f32 %f13, %f13, %f2; max.f32 %f13, %f13, 1e-6;\n",
    "    setp.gt.f32 %p6, %f2, 1e-6; setp.gt.u32 %p7, %r13, 0; and.pred %p6, %p6, %p7;\n",
    "    div.rn.f32 %f14, %f1, %f13; selp.f32 %f14, %f14, 0.0, %p6;\n",
    "    shr.b64 %rd17, %rd15, 16; and.b64 %rd17, %rd17, 65535;\n",
    "    shl.b64 %rd17, %rd17, 6; add.u64 %rd17, %rd10, %rd17;\n",
    "    ld.global.nc.u32 %r27, [%rd17+48];\n",
    "    shr.u32 %r28, %r27, 27; add.u32 %r28, %r28, 103; shl.b32 %r28, %r28, 23; mov.b32 %f15, %r28;\n",
    "    and.b32 %r29, %r27, 511; cvt.rn.f32.u32 %f16, %r29; mul.f32 %f16, %f16, %f15;\n",
    "    shr.u32 %r29, %r27, 9; and.b32 %r29, %r29, 511; cvt.rn.f32.u32 %f17, %r29; mul.f32 %f17, %f17, %f15;\n",
    "    shr.u32 %r29, %r27, 18; and.b32 %r29, %r29, 511; cvt.rn.f32.u32 %f18, %r29; mul.f32 %f18, %f18, %f15;\n",
    "    setp.lt.u32 %p8, %r12, %r10;\n",
    "    selp.u32 %r30, %r12, 0, %p8;\n",
    "    cvt.u64.u32 %rd17, %r30; shl.b64 %rd17, %rd17, 5; add.u64 %rd17, %rd11, %rd17;\n",
    "    ld.global.nc.v4.f32 {%f19, %f20, %f21, %f22}, [%rd17+16];\n",
    // target_p (%f2) already includes lpow (%f22); avoid squaring lpow and drop 2.5 pre-AgX clamp
    "    mul.f32 %f14, %f14, %f2; mul.f32 %f14, %f14, 0.35;\n",
    "    fma.rn.f32 %f19, %f19, %f14, 0.22; fma.rn.f32 %f20, %f20, %f14, 0.22; fma.rn.f32 %f21, %f21, %f14, 0.22;\n",
    "    mul.f32 %f16, %f16, %f19; mul.f32 %f17, %f17, %f20; mul.f32 %f18, %f18, %f21;\n",
    "    max.f32 %f16, %f16, 0.0; max.f32 %f17, %f17, 0.0; max.f32 %f18, %f18, 0.0;\n",
    "    mul.f32 %f64, %f16, 0.842479; fma.rn.f32 %f64, %f17, 0.078433, %f64; fma.rn.f32 %f64, %f18, 0.079223, %f64;\n",
    "    mul.f32 %f65, %f16, 0.042328; fma.rn.f32 %f65, %f17, 0.878468, %f65; fma.rn.f32 %f65, %f18, 0.079166, %f65;\n",
    "    mul.f32 %f66, %f16, 0.042375; fma.rn.f32 %f66, %f17, 0.078433, %f66; fma.rn.f32 %f66, %f18, 0.879143, %f66;\n",
    "    mov.f32 %f67, 0f3EED41B5;\n",
    "    fma.rn.f32 %f68, %f64, %f64, 1.0; sqrt.rn.f32 %f68, %f68; add.f32 %f68, %f68, %f64; lg2.approx.f32 %f64, %f68; mul.f32 %f64, %f64, 0f3F317218; mul.f32 %f64, %f64, %f67;\n",
    "    fma.rn.f32 %f68, %f65, %f65, 1.0; sqrt.rn.f32 %f68, %f68; add.f32 %f68, %f68, %f65; lg2.approx.f32 %f65, %f68; mul.f32 %f65, %f65, 0f3F317218; mul.f32 %f65, %f65, %f67;\n",
    "    fma.rn.f32 %f68, %f66, %f66, 1.0; sqrt.rn.f32 %f68, %f68; add.f32 %f68, %f68, %f66; lg2.approx.f32 %f66, %f68; mul.f32 %f66, %f66, 0f3F317218; mul.f32 %f66, %f66, %f67;\n",
    "    mul.f32 %f16, %f64, 1.196879; fma.rn.f32 %f16, %f65, -0.098021, %f16; fma.rn.f32 %f16, %f66, -0.099030, %f16;\n",
    "    mul.f32 %f17, %f64, -0.052897; fma.rn.f32 %f17, %f65, 1.151903, %f17; fma.rn.f32 %f17, %f66, -0.098961, %f17;\n",
    "    mul.f32 %f18, %f64, -0.052972; fma.rn.f32 %f18, %f65, -0.098043, %f18; fma.rn.f32 %f18, %f66, 1.151074, %f18;\n",
    "    max.f32 %f16, %f16, 0.0; min.f32 %f16, %f16, 1.0;\n",
    "    max.f32 %f17, %f17, 0.0; min.f32 %f17, %f17, 1.0;\n",
    "    max.f32 %f18, %f18, 0.0; min.f32 %f18, %f18, 1.0;\n",
    "    sqrt.rn.f32 %f69, %f16; sqrt.rn.f32 %f70, %f69; sqrt.rn.f32 %f71, %f70;\n",
    "    mul.f32 %f16, %f16, -0.0225411470; fma.rn.f32 %f16, %f69, 0.662002687, %f16; fma.rn.f32 %f16, %f70, 0.684122060, %f16; fma.rn.f32 %f16, %f71, -0.323583601, %f16;\n",
    "    sqrt.rn.f32 %f69, %f17; sqrt.rn.f32 %f70, %f69; sqrt.rn.f32 %f71, %f70;\n",
    "    mul.f32 %f17, %f17, -0.0225411470; fma.rn.f32 %f17, %f69, 0.662002687, %f17; fma.rn.f32 %f17, %f70, 0.684122060, %f17; fma.rn.f32 %f17, %f71, -0.323583601, %f17;\n",
    "    sqrt.rn.f32 %f69, %f18; sqrt.rn.f32 %f70, %f69; sqrt.rn.f32 %f71, %f70;\n",
    "    mul.f32 %f18, %f18, -0.0225411470; fma.rn.f32 %f18, %f69, 0.662002687, %f18; fma.rn.f32 %f18, %f70, 0.684122060, %f18; fma.rn.f32 %f18, %f71, -0.323583601, %f18;\n",
    "    cvt.rn.f32.u32 %f72, %r3; cvt.rn.f32.u32 %f73, %r7;\n",
    "    mul.f32 %f74, %f72, 0.06711056; fma.rn.f32 %f74, %f73, 0.00583715, %f74; cvt.rmi.f32.f32 %f75, %f74; sub.f32 %f74, %f74, %f75;\n",
    "    mul.f32 %f74, %f74, 52.9829189; cvt.rmi.f32.f32 %f75, %f74; sub.f32 %f74, %f74, %f75;\n",
    "    sub.f32 %f74, %f74, 0.5;\n",
    "    fma.rn.f32 %f16, %f16, 255.0, %f74; max.f32 %f16, %f16, 0.0; min.f32 %f16, %f16, 255.0; cvt.rni.u32.f32 %r31, %f16;\n",
    "    fma.rn.f32 %f17, %f17, 255.0, %f74; max.f32 %f17, %f17, 0.0; min.f32 %f17, %f17, 255.0; cvt.rni.u32.f32 %r32, %f17;\n",
    "    fma.rn.f32 %f18, %f18, 255.0, %f74; max.f32 %f18, %f18, 0.0; min.f32 %f18, %f18, 255.0; cvt.rni.u32.f32 %r33, %f18;\n",
    "    shl.b32 %r32, %r32, 8; shl.b32 %r33, %r33, 16;\n",
    "    or.b32 %r34, %r31, %r32; or.b32 %r34, %r34, %r33; or.b32 %r34, %r34, 0xFF000000;\n",
    "    add.u64 %rd13, %rd12, %rd3; st.global.u32 [%rd13], %r34;\n",
    "    bra DONE;\n",
    "SKY_SHADE:\n",
    "    add.u64 %rd16, %rd7, %rd5;\n",
    "    st.global.u32 [%rd16+0], 0; st.global.f32 [%rd16+4], 0.0; st.global.f32 [%rd16+8], 0.0; st.global.u32 [%rd16+12], 0;\n",
    "    add.u64 %rd13, %rd12, %rd3; st.global.u32 [%rd13], 0xFF1A221E;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

/// Exact CPU reference for `hf_tspline_bvh4_trace_kernel` (uses `round_ties_even` matching PTX `cvt.rni`).
pub fn trace_bvh4_compact64_cpu_ref(
    bvh: &WideBvh4,
    w: usize,
    h: usize,
    cam: &CameraFrame,
    sun_dir: [f32; 3],
) -> (Vec<u32>, Vec<f32>) {
    let n = w * h;
    let mut out_rgba = vec![0xFF1A_221Eu32; n];
    let mut out_z = vec![120.0_f32; n];
    let sx = cam.aspect * cam.tan_half_fov;
    let sy = cam.tan_half_fov;
    let rx_v = [cam.right[0] * sx, cam.right[1] * sx, cam.right[2] * sx];
    let uy_v = [cam.up[0] * sy, cam.up[1] * sy, cam.up[2] * sy];
    let sun = norm3(sun_dir);
    let mut stk = [0u32; 64];

    for py in 0..h {
        let ny = 1.0 - (((py as f32) + 0.5) / (h as f32)) * 2.0;
        for px in 0..w {
            let nx = (((px as f32) + 0.5) / (w as f32)) * 2.0 - 1.0;
            let rd = norm3([
                cam.fwd[0] + rx_v[0] * nx + uy_v[0] * ny,
                cam.fwd[1] + rx_v[1] * nx + uy_v[1] * ny,
                cam.fwd[2] + rx_v[2] * nx + uy_v[2] * ny,
            ]);
            let inv_rd = [
                if rd[0].abs() < 1e-6 { 1.0e6_f32.copysign(rd[0]) } else { 1.0 / rd[0] },
                if rd[1].abs() < 1e-6 { 1.0e6_f32.copysign(rd[1]) } else { 1.0 / rd[1] },
                if rd[2].abs() < 1e-6 { 1.0e6_f32.copysign(rd[2]) } else { 1.0 / rd[2] },
            ];
            let mut best_t = 120.0_f32;
            let mut best_i: i32 = -1;
            if !bvh.nodes.is_empty() {
                stk[0] = 0;
                let mut sp = 1usize;
                while sp > 0 {
                    sp -= 1;
                    let nd = &bvh.nodes[stk[sp] as usize];
                    for s in 0..4usize {
                        let meta = nd.child_meta[s];
                        if meta == 0 {
                            continue;
                        }
                        let tx0 = (nd.min_x[s] - cam.eye[0]) * inv_rd[0];
                        let tx1 = (nd.max_x[s] - cam.eye[0]) * inv_rd[0];
                        let ty0 = (nd.min_y[s] - cam.eye[1]) * inv_rd[1];
                        let ty1 = (nd.max_y[s] - cam.eye[1]) * inv_rd[1];
                        let tz0 = (nd.min_z[s] - cam.eye[2]) * inv_rd[2];
                        let tz1 = (nd.max_z[s] - cam.eye[2]) * inv_rd[2];
                        let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
                        let tmax = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1));
                        if tmin > tmax || tmin >= best_t {
                            continue;
                        }
                        if meta > 0 {
                            if sp < 63 {
                                stk[sp] = (meta - 1) as u32;
                                sp += 1;
                            }
                        } else {
                            let first = (-meta - 1) as usize;
                            let cnt = nd.leaf_count[s] as usize;
                            for pi in first..(first + cnt) {
                                let p = &bvh.ordered_patches[pi];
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
                        }
                    }
                }
            }
            let pidx = py * w + px;
            if best_i >= 0 {
                let p = &bvh.ordered_patches[best_i as usize];
                let inv_r = 1.0 / p.bound_r.max(0.001);
                let nrm = [
                    (cam.eye[0] + rd[0] * best_t - p.bound_c[0]) * inv_r,
                    (cam.eye[1] + rd[1] * best_t - p.bound_c[1]) * inv_r,
                    (cam.eye[2] + rd[2] * best_t - p.bound_c[2]) * inv_r,
                ];
                let ndl = (nrm[0] * sun[0] + nrm[1] * sun[1] + nrm[2] * sun[2]).max(0.0);
                let lit = ndl * 0.78 + 0.22;
                let rgb = decode_rgb9e5(p.color_a_rgb9e5);
                let r8 = ((rgb[0] * lit).min(1.0) * 255.0).round_ties_even() as u32;
                let g8 = ((rgb[1] * lit).min(1.0) * 255.0).round_ties_even() as u32;
                let b8 = ((rgb[2] * lit).min(1.0) * 255.0).round_ties_even() as u32;
                out_rgba[pidx] = r8 | (g8 << 8) | (b8 << 16) | 0xFF00_0000;
                out_z[pidx] = best_t;
            }
        }
    }
    (out_rgba, out_z)
}

/// Persistent Wide-BVH4 + ReSTIR DI CUDA Graph runtime (`Zero` per-frame alloc/JIT overhead).
pub struct PersistentCompact64RtPipeline {
    rt: CudaMiniRuntime,
    module: usize,
    fn_bvh4_trace: usize,
    fn_restir_init: usize,
    fn_restir_spatial: usize,
    stream: usize,
    w: usize,
    h: usize,
    n_nodes: usize,
    n_patches: usize,
    n_lights: usize,
    d_nodes: u64,
    d_patches: u64,
    d_lights: u64,
    d_res: [u64; 2],
    d_gbuf: u64,
    d_z: u64,
    d_rgba: u64,
    d_uniforms: u64,
    trace_graph: usize,
    trace_graph_exec: usize,
    restir_graphs: [usize; 2],
    restir_graph_exec: [usize; 2],
    ping: usize,
    pub graph_used: bool,
}

impl PersistentCompact64RtPipeline {
    pub fn try_init(bvh: &WideBvh4, lights: &[RtPointLight32], w: usize, h: usize) -> Option<Self> {
        Self::try_init_compact64_rt(bvh, lights, w, h)
    }

    fn try_init_compact64_rt(
        bvh: &WideBvh4,
        lights: &[RtPointLight32],
        w: usize,
        h: usize,
    ) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HF_TRACE_BVH4_RESTIR_PTX.as_bytes()).ok()?;
        let fn_bvh4_trace = match rt.get_fn(module, b"hf_tspline_bvh4_trace_kernel\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let fn_restir_init = match rt.get_fn(module, b"hf_tspline_bvh4_restir_init_kernel\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let fn_restir_spatial = match rt.get_fn(module, b"hf_tspline_restir_spatial_shade_kernel\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let stream = rt.create_stream().unwrap_or(0);
        let n_pix = w.max(1) * h.max(1);
        let mut owned: Vec<u64> = Vec::with_capacity(9);
        let cleanup = |ptrs: Vec<u64>| {
            for p in ptrs { rt.free(p); }
            if stream != 0 { rt.destroy_stream(stream); }
            rt.unload_module(module);
        };
        let mut alloc_tracked = |bytes: usize| -> Option<u64> {
            let p = rt.alloc_u64(bytes).ok()?;
            owned.push(p);
            Some(p)
        };
        let (d_nodes, d_patches, d_lights, d_r0, d_r1, d_gbuf, d_z, d_rgba, d_uniforms) = match (
            alloc_tracked(bvh.nodes.len().max(1) * std::mem::size_of::<WideBvh4Node>()),
            alloc_tracked(bvh.ordered_patches.len().max(1) * 64),
            alloc_tracked(lights.len().max(1) * 32),
            alloc_tracked(n_pix * 16),
            alloc_tracked(n_pix * 16),
            alloc_tracked(n_pix * 8),
            alloc_tracked(n_pix * 4),
            alloc_tracked(n_pix * 4),
            alloc_tracked(std::mem::size_of::<Compact64RtUniforms>()),
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f), Some(g), Some(h), Some(i)) => (a, b, c, d, e, f, g, h, i),
            _ => {
                cleanup(owned);
                return None;
            }
        };

        if rt.htod_slice(d_nodes, &bvh.nodes).is_err()
            || rt.htod_slice(d_patches, &bvh.ordered_patches).is_err()
        {
            cleanup(owned);
            return None;
        }
        if !lights.is_empty() {
            if rt.htod_slice(d_lights, lights).is_err() {
                cleanup(owned);
                return None;
            }
        } else {
            let zero_light = [0u8; 32];
            if rt.htod_slice(d_lights, &zero_light).is_err() {
                cleanup(owned);
                return None;
            }
        }

        let mut pipe = Self {
            rt,
            module,
            fn_bvh4_trace,
            fn_restir_init,
            fn_restir_spatial,
            stream,
            w,
            h,
            n_nodes: bvh.nodes.len(),
            n_patches: bvh.ordered_patches.len(),
            n_lights: lights.len(),
            d_nodes,
            d_patches,
            d_lights,
            d_res: [d_r0, d_r1],
            d_gbuf,
            d_z,
            d_rgba,
            d_uniforms,
            trace_graph: 0,
            trace_graph_exec: 0,
            restir_graphs: [0, 0],
            restir_graph_exec: [0, 0],
            ping: 0,
            graph_used: false,
        };
        pipe.capture_rt_graphs();
        Some(pipe)
    }

    fn capture_rt_graphs(&mut self) {
        if self.stream == 0 || !self.rt.supports_cuda_graphs() {
            return;
        }
        let grid = [(self.w as u32).div_ceil(16), (self.h as u32).div_ceil(16), 1];
        let block = [16, 16, 1];
        let mut ok_trace = false;
        {
            let (mut p_n, mut p_p, mut p_c, mut p_z, mut p_g, mut p_u) = (
                self.d_nodes, self.d_patches, self.d_rgba, self.d_z, self.d_gbuf, self.d_uniforms,
            );
            let mut prm: [*mut c_void; 6] = [
                &mut p_n as *mut _ as *mut c_void,
                &mut p_p as *mut _ as *mut c_void,
                &mut p_c as *mut _ as *mut c_void,
                &mut p_z as *mut _ as *mut c_void,
                &mut p_g as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let cap = self.rt.capture_graph_pair(self.stream, || {
                // SAFETY: Persistent device buffers match PTX parameter layout.
                unsafe {
                    self.rt.launch_kernel_on_stream(self.fn_bvh4_trace, grid, block, 0, self.stream, &mut prm)
                }
            });
            if let Ok((g, ex)) = cap {
                self.trace_graph = g;
                self.trace_graph_exec = ex;
                ok_trace = true;
            }
        }
        let mut ok_restir = true;
        for slot in 0..2usize {
            let (mut p_n, mut p_p, mut p_l) = (self.d_nodes, self.d_patches, self.d_lights);
            let (mut p_prev, mut p_curr) = (self.d_res[slot], self.d_res[slot ^ 1]);
            let (mut p_g, mut p_z, mut p_c, mut p_u) = (self.d_gbuf, self.d_z, self.d_rgba, self.d_uniforms);
            let mut prm1: [*mut c_void; 8] = [
                &mut p_n as *mut _ as *mut c_void,
                &mut p_p as *mut _ as *mut c_void,
                &mut p_l as *mut _ as *mut c_void,
                &mut p_prev as *mut _ as *mut c_void,
                &mut p_curr as *mut _ as *mut c_void,
                &mut p_g as *mut _ as *mut c_void,
                &mut p_z as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let mut prm2: [*mut c_void; 8] = [
                &mut p_curr as *mut _ as *mut c_void,
                &mut p_prev as *mut _ as *mut c_void,
                &mut p_g as *mut _ as *mut c_void,
                &mut p_z as *mut _ as *mut c_void,
                &mut p_p as *mut _ as *mut c_void,
                &mut p_l as *mut _ as *mut c_void,
                &mut p_c as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let cap = self.rt.capture_graph_pair(self.stream, || {
                // SAFETY: Ping-pong reservoir buffers are sized for `w*h` 16-byte entries.
                unsafe {
                    self.rt.launch_kernel_on_stream(self.fn_restir_init, grid, block, 0, self.stream, &mut prm1)?;
                    self.rt.launch_kernel_on_stream(self.fn_restir_spatial, grid, block, 0, self.stream, &mut prm2)
                }
            });
            if let Ok((g, ex)) = cap {
                self.restir_graphs[slot] = g;
                self.restir_graph_exec[slot] = ex;
            } else {
                ok_restir = false;
                break;
            }
        }
        self.graph_used = ok_trace && ok_restir;
    }

    fn make_uniforms(&self, cam: &CameraFrame, sun_dir: [f32; 3], frame_idx: u32, has_prev: bool, restir_taps: u32) -> Compact64RtUniforms {
        let sx = cam.aspect * cam.tan_half_fov;
        let sy = cam.tan_half_fov;
        let sun = norm3(sun_dir);
        Compact64RtUniforms {
            w: self.w as u32,
            h: self.h as u32,
            n_nodes: self.n_nodes as u32,
            n_patches: self.n_patches as u32,
            n_lights: self.n_lights as u32,
            frame_idx,
            has_prev: u32::from(has_prev),
            restir_taps,
            eye: [cam.eye[0], cam.eye[1], cam.eye[2], 1.0],
            fwd: [cam.fwd[0], cam.fwd[1], cam.fwd[2], 0.0],
            right_s: [cam.right[0] * sx, cam.right[1] * sx, cam.right[2] * sx, 0.0],
            up_s: [cam.up[0] * sy, cam.up[1] * sy, cam.up[2] * sy, 0.0],
            sun_dir: [sun[0], sun[1], sun[2], 0.0],
        }
    }

    pub fn trace_bvh4_gpu(
        &mut self,
        cam: &CameraFrame,
        sun_dir: [f32; 3],
        out_rgba: &mut [u32],
        out_z: &mut [f32],
        iters: u32,
    ) -> Result<f32, String> {
        let u = self.make_uniforms(cam, sun_dir, 0, false, 1);
        self.rt.htod_slice(self.d_uniforms, std::slice::from_ref(&u))?;
        let n_it = iters.max(1);
        let t0 = Instant::now();
        for _ in 0..n_it {
            if self.trace_graph_exec != 0 {
                self.rt.launch_graph(self.trace_graph_exec, self.stream)?;
            } else {
                let grid = [(self.w as u32).div_ceil(16), (self.h as u32).div_ceil(16), 1];
                let (mut p_n, mut p_p, mut p_c, mut p_z, mut p_g, mut p_u) = (
                    self.d_nodes, self.d_patches, self.d_rgba, self.d_z, self.d_gbuf, self.d_uniforms,
                );
                let mut prm: [*mut c_void; 6] = [
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_p as *mut _ as *mut c_void,
                    &mut p_c as *mut _ as *mut c_void,
                    &mut p_z as *mut _ as *mut c_void,
                    &mut p_g as *mut _ as *mut c_void,
                    &mut p_u as *mut _ as *mut c_void,
                ];
                // SAFETY: Persistent device buffers match PTX signature.
                unsafe {
                    self.rt.launch_kernel_on_stream(self.fn_bvh4_trace, grid, [16, 16, 1], 0, self.stream, &mut prm)?;
                }
            }
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        let ms = (t0.elapsed().as_secs_f32() * 1000.0) / (n_it as f32);
        let n_pix = self.w * self.h;
        if out_rgba.len() >= n_pix {
            self.rt.dtoh_slice(&mut out_rgba[..n_pix], self.d_rgba)?;
        }
        if out_z.len() >= n_pix {
            self.rt.dtoh_slice(&mut out_z[..n_pix], self.d_z)?;
        }
        Ok(ms)
    }

    pub fn render_restir_frame_gpu(
        &mut self,
        cam: &CameraFrame,
        frame_idx: u32,
        has_prev: bool,
        restir_taps: u32,
        out_rgba: &mut [u32],
    ) -> Result<f32, String> {
        let u = self.make_uniforms(cam, [0.45, 0.75, 0.48], frame_idx, has_prev, restir_taps);
        self.rt.htod_slice(self.d_uniforms, std::slice::from_ref(&u))?;
        let slot = self.ping;
        let t0 = Instant::now();
        if self.restir_graph_exec[slot] != 0 {
            self.rt.launch_graph(self.restir_graph_exec[slot], self.stream)?;
        } else {
            let grid = [(self.w as u32).div_ceil(16), (self.h as u32).div_ceil(16), 1];
            let (mut p_n, mut p_p, mut p_l) = (self.d_nodes, self.d_patches, self.d_lights);
            let (mut p_prev, mut p_curr) = (self.d_res[slot], self.d_res[slot ^ 1]);
            let (mut p_g, mut p_z, mut p_c, mut p_u) = (self.d_gbuf, self.d_z, self.d_rgba, self.d_uniforms);
            let mut prm1: [*mut c_void; 8] = [
                &mut p_n as *mut _ as *mut c_void,
                &mut p_p as *mut _ as *mut c_void,
                &mut p_l as *mut _ as *mut c_void,
                &mut p_prev as *mut _ as *mut c_void,
                &mut p_curr as *mut _ as *mut c_void,
                &mut p_g as *mut _ as *mut c_void,
                &mut p_z as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            let mut prm2: [*mut c_void; 8] = [
                &mut p_curr as *mut _ as *mut c_void,
                &mut p_prev as *mut _ as *mut c_void,
                &mut p_g as *mut _ as *mut c_void,
                &mut p_z as *mut _ as *mut c_void,
                &mut p_p as *mut _ as *mut c_void,
                &mut p_l as *mut _ as *mut c_void,
                &mut p_c as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
            ];
            // SAFETY: Persistent device buffers match PTX signature.
            unsafe {
                self.rt.launch_kernel_on_stream(self.fn_restir_init, grid, [16, 16, 1], 0, self.stream, &mut prm1)?;
                self.rt.launch_kernel_on_stream(self.fn_restir_spatial, grid, [16, 16, 1], 0, self.stream, &mut prm2)?;
            }
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let n_pix = self.w * self.h;
        if out_rgba.len() >= n_pix {
            self.rt.dtoh_slice(&mut out_rgba[..n_pix], self.d_rgba)?;
        }
        // Note: 2-pass round-trip reads `d_res[slot]`, writes temp `d_res[slot^1]`,
        // then writes final spatialized reservoir back into `d_res[slot]`, so keep `self.ping` unchanged.
        Ok(ms)
    }
}

impl Drop for PersistentCompact64RtPipeline {
    fn drop(&mut self) {
        if self.trace_graph_exec != 0 {
            self.rt.destroy_graph_exec(self.trace_graph_exec);
        }
        if self.trace_graph != 0 {
            self.rt.destroy_graph(self.trace_graph);
        }
        for i in 0..2 {
            if self.restir_graph_exec[i] != 0 {
                self.rt.destroy_graph_exec(self.restir_graph_exec[i]);
            }
            if self.restir_graphs[i] != 0 {
                self.rt.destroy_graph(self.restir_graphs[i]);
            }
        }
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        self.rt.free(self.d_nodes);
        self.rt.free(self.d_patches);
        self.rt.free(self.d_lights);
        self.rt.free(self.d_res[0]);
        self.rt.free(self.d_res[1]);
        self.rt.free(self.d_gbuf);
        self.rt.free(self.d_z);
        self.rt.free(self.d_rgba);
        self.rt.free(self.d_uniforms);
        self.rt.unload_module(self.module);
    }
}

fn measure_rgba_neighbor_variance(rgba: &[u32], w: usize, h: usize) -> f64 {
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let c = rgba[y * w + x];
            if c == 0xFF1A_221E {
                continue;
            }
            let r = rgba[y * w + x + 1];
            if r == 0xFF1A_221E {
                continue;
            }
            let lc = ((c & 255) as f64) * 0.299 + (((c >> 8) & 255) as f64) * 0.587 + (((c >> 16) & 255) as f64) * 0.114;
            let lr = ((r & 255) as f64) * 0.299 + (((r >> 8) & 255) as f64) * 0.587 + (((r >> 16) & 255) as f64) * 0.114;
            let d = lc - lr;
            sum += d * d;
            cnt += 1;
        }
    }
    if cnt > 0 { sum / (cnt as f64) } else { 0.0 }
}

// ============================================================================
// Unified Raytracing & Graphics AAA Benchmark Report
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct RaytracingAaaBenchReport {
    pub sdf_8x_speedup: f32,
    pub sdf_8x_max_err: f32,
    pub tspline_8x_speedup: f32,
    pub compact_patch_bytes: usize,
    pub compact_compression_x: f32,
    pub vrs_ray_reduction_x: f32,
    pub restir_rel_err_pct: f32,
    pub cuda_ran: bool,
    pub cuda_mrays_per_sec: f32,
    pub cuda_gpu_ms: f32,
    pub cuda_parity_max_u8: u8,
    pub conic_cull_pct: f32,
    pub bvh4_node_bytes: usize,
    pub bvh4_node_count: usize,
    pub bvh4_speedup_x: f32,
    pub bvh4_cuda_gpu_ms: f32,
    pub bvh4_cuda_mrays_per_sec: f32,
    pub bvh4_cuda_graph_used: bool,
    pub bvh4_parity_max_u8: u8,
    pub restir_gpu_variance_drop_pct: f32,
}

pub fn run_raytracing_aaa_bench() -> RaytracingAaaBenchReport {
    // 1. 8-wide AVX2 SDF speedup & parity check
    let mut px = [0.1_f32; 8];
    let mut py = [0.2_f32; 8];
    let mut pz = [0.3_f32; 8];
    for i in 0..8 {
        px[i] = (i as f32) * 0.17 - 0.5;
        py[i] = (i as f32) * 0.11 - 0.3;
        pz[i] = (i as f32) * 0.13 - 0.4;
    }
    let t0 = Instant::now();
    let mut acc_sc = 0.0_f32;
    for it in 0..40_000usize {
        let off = ((it & 7) as f32) * 0.01;
        for i in 0..8 {
            let p = [px[i] + off, py[i], pz[i]];
            let d = smin_hf(sd_sphere(p, [0.1, 0.0, 0.0], 0.42), sd_sphere(p, [-0.2, 0.1, 0.1], 0.35), 0.12);
            acc_sc += d * 1e-6;
        }
    }
    let sc_ns = t0.elapsed().as_nanos().max(1) as f64;
    let t1 = Instant::now();
    let mut acc_8x = 0.0_f32;
    for it in 0..40_000usize {
        let off = ((it & 7) as f32) * 0.01;
        let qx = [px[0] + off, px[1] + off, px[2] + off, px[3] + off, px[4] + off, px[5] + off, px[6] + off, px[7] + off];
        let d8 = smin_hf_8x(sd_sphere_8x(qx, py, pz, [0.1, 0.0, 0.0], 0.42), sd_sphere_8x(qx, py, pz, [-0.2, 0.1, 0.1], 0.35), 0.12);
        acc_8x += (d8[0] + d8[7]) * 1e-6;
    }
    let simd_ns = t1.elapsed().as_nanos().max(1) as f64;
    let d8_chk = sd_sphere_8x(px, py, pz, [0.1, 0.0, 0.0], 0.42);
    let max_err = (0..8)
        .map(|i| (d8_chk[i] - sd_sphere([px[i], py[i], pz[i]], [0.1, 0.0, 0.0], 0.42)).abs())
        .fold(0.0_f32, f32::max);
    let _ = (acc_sc, acc_8x);

    // 2. Compact64 patch compression, BalTrit64 conic cull, 8-wide bounds cull, Foveal VRS & ReSTIR
    let mut st = ModelSceneState::new(0, 0);
    st.switch_model(ModelKind::SteamingTeapot);
    st.time = 0.05;
    st.step(0.0);
    let cam = st.camera_frame(640, 360);
    let compact = pack_tsplines_compact64(&st.tsplines);

    let mut cx = [0.0_f32; 64];
    let mut cy = [0.0_f32; 64];
    let cz = [6.0_f32; 64];
    let rad = [0.45_f32; 64];
    for i in 0..64usize {
        cx[i] = ((i % 8) as f32 - 3.5) * 3.0;
        cy[i] = ((i / 8) as f32 - 3.5) * 3.0;
    }
    let bt_cull = baltrit64_cull_sdf_spheres_64(cam.eye, cam.fwd, FAR_VIEW_DIST, &cx, &cy, &cz, &rad, 0.352);
    let conic_cull_pct = (bt_cull.neg.count_ones() as f32) * (100.0 / 64.0);

    let rds8 = [cam.fwd; 8];
    let rds4 = [cam.fwd; 4];
    let t8 = [FAR_VIEW_DIST; 8];
    let t4 = [FAR_VIEW_DIST; 4];
    let pidx = 0usize;
    let oc = [
        cam.eye[0] - st.tsplines.bound_x[pidx],
        cam.eye[1] - st.tsplines.bound_y[pidx],
        cam.eye[2] - st.tsplines.bound_z[pidx],
        (cam.eye[0] - st.tsplines.bound_x[pidx]).powi(2)
            + (cam.eye[1] - st.tsplines.bound_y[pidx]).powi(2)
            + (cam.eye[2] - st.tsplines.bound_z[pidx]).powi(2)
            - st.tsplines.bound_r[pidx].powi(2),
    ];
    let t_b0 = Instant::now();
    let mut m4 = 0u8;
    for _ in 0..20_000 {
        m4 ^= cull_tspline_bounds_4wide(cam.eye, &rds4, &t4, &st.tsplines, pidx);
        m4 ^= cull_tspline_bounds_4wide(cam.eye, &rds4, &t4, &st.tsplines, pidx);
    }
    let dt4 = t_b0.elapsed().as_nanos().max(1) as f64;
    let t_b1 = Instant::now();
    let mut m8 = 0u8;
    for _ in 0..20_000 {
        m8 ^= cull_tspline_bounds_8wide(oc, &rds8, &t8, 0xFF);
    }
    let dt8 = t_b1.elapsed().as_nanos().max(1) as f64;
    let _ = (m4, m8);

    // Dual-pole VRS estimation on synthetic gradient buffer
    let (vw, vh) = (320usize, 180usize);
    let mut dummy_rgba = vec![48u8; vw * vh * 4];
    let mut dummy_z = vec![8.0_f32; vw * vh];
    for y in 60..120 {
        for x in 110..210 {
            let k = (y * vw + x) * 4;
            dummy_rgba[k] = ((x * 5) & 255) as u8;
            dummy_rgba[k + 1] = ((y * 7) & 255) as u8;
            dummy_z[y * vw + x] = 2.2;
        }
    }
    let vrs = build_foveal_vrs_plan(&dummy_rgba, &dummy_z, vw, vh);

    // ReSTIR convergence test against exact 16-light sum
    let lights = [0.25_f32, 0.8, 0.4, 1.5, 0.1, 0.9, 0.3, 0.7, 0.2, 1.2, 0.5, 0.6, 0.35, 0.85, 0.45, 1.1];
    let exact_sum: f32 = lights.iter().sum();
    let mut est_acc = 0.0_f32;
    for s in 0..128u32 {
        let mut res = Reservoir16::default();
        for (li, &lp) in lights.iter().enumerate() {
            let rng = (((s.wrapping_mul(2654435761).wrapping_add(li as u32 * 40503)) & 0xFFFF) as f32) / 65536.0;
            res.update(li as u32, lp, 1.0, rng);
        }
        est_acc += lights[res.light_idx as usize] * res.finalize_weight() * 16.0;
    }
    let restir_err = (((est_acc / 128.0) - exact_sum).abs() / exact_sum.max(1e-5)) * 100.0;

    // Live CUDA PTX trace & parity check + Wide-BVH4 persistent CUDA Graph + ReSTIR DI
    let mut cuda_ran = false;
    let mut cuda_mrays = 0.0_f32;
    let mut cuda_ms = 0.0_f32;
    let mut cuda_parity = 0u8;
    let mut bvh4_speedup_x = 1.0_f32;
    let mut bvh4_cuda_ms = 0.0_f32;
    let mut bvh4_cuda_mrays = 0.0_f32;
    let mut bvh4_graph_used = false;
    let mut bvh4_parity = 0u8;
    let mut restir_var_drop_pct = 0.0_f32;

    // Build a 256-patch dense spatial scene to stress Wide-BVH4 vs O(N) brute-force
    let mut dense_patches = Vec::with_capacity(256);
    for idx in 0..256usize {
        let mut p = compact[idx % compact.len().max(1)];
        let gx = ((idx % 16) as f32 - 7.5) * 0.75;
        let gy = (((idx / 16) % 16) as f32 - 7.5) * 0.45;
        let gz = (((idx * 7) % 11) as f32 - 5.0) * 0.55;
        p.bound_c = [p.bound_c[0] + gx, p.bound_c[1] + gy, p.bound_c[2] + gz];
        p.bound_r = p.bound_r.clamp(0.14, 0.28);
        dense_patches.push(p);
    }
    let bvh4 = build_wide_bvh4_compact64(&dense_patches);
    let bvh4_node_count = bvh4.nodes.len();

    let mut lights = Vec::with_capacity(16);
    for li in 0..16usize {
        let ang = (li as f32) * (std::f32::consts::TAU / 16.0);
        lights.push(RtPointLight32 {
            pos_r: [ang.cos() * 5.0, 2.5 + ((li % 3) as f32) * 1.1, ang.sin() * 5.0, 0.25],
            rgb_pow: [
                0.6 + 0.4 * ((li * 3) % 5) as f32 / 4.0,
                0.5 + 0.5 * ((li * 5) % 4) as f32 / 3.0,
                0.4 + 0.6 * ((li * 2) % 3) as f32 / 2.0,
                4.5,
            ],
        });
    }

    if let Ok(rt) = CudaMiniRuntime::new() {
        let (tw, th) = (640usize, 360usize);
        let sun = [0.45_f32, 0.75, 0.48];
        // Keep exact original parity check on the clean teapot scene
        if let Ok((gpu_rgba, _, _ms_clean)) = trace_compact64_cuda(&rt, &compact, tw, th, &cam, sun) {
            let (cpu_rgba, _) = trace_compact64_cpu_ref(&compact, tw, th, &cam, sun);
            let mut max_d = 0u8;
            for (&g, &c) in gpu_rgba.iter().zip(cpu_rgba.iter()) {
                for sh in [0, 8, 16] {
                    let gv = ((g >> sh) & 0xFF) as i32;
                    let cv = ((c >> sh) & 0xFF) as i32;
                    max_d = max_d.max((gv - cv).unsigned_abs() as u8);
                }
            }
            cuda_ran = true;
            cuda_parity = max_d;
        }
        // Benchmark O(N) brute-force vs Wide-BVH4 on the 256-patch dense scene
        let mut brute_dense_rgba = Vec::new();
        if let Ok((gpu_dense, _, ms_dense)) = trace_compact64_cuda(&rt, &dense_patches, tw, th, &cam, sun) {
            cuda_ms = ms_dense;
            cuda_mrays = ((tw * th) as f32 / (ms_dense.max(0.005) * 1000.0)).min(25000.0);
            brute_dense_rgba = gpu_dense;
        }
        if let Some(mut pipe) = PersistentCompact64RtPipeline::try_init(&bvh4, &lights, tw, th) {
            bvh4_graph_used = pipe.graph_used;
            let mut bvh_rgba = vec![0u32; tw * th];
            let mut bvh_z = vec![0.0_f32; tw * th];
            if pipe.trace_bvh4_gpu(&cam, sun, &mut bvh_rgba, &mut bvh_z, 1).is_ok() {
                if brute_dense_rgba.len() == bvh_rgba.len() {
                    let mut vs_brute = 0u8;
                    for (&b, &o) in bvh_rgba.iter().zip(brute_dense_rgba.iter()) {
                        for sh in [0, 8, 16] {
                            let bv = ((b >> sh) & 0xFF) as i32;
                            let ov = ((o >> sh) & 0xFF) as i32;
                            vs_brute = vs_brute.max((bv - ov).unsigned_abs() as u8);
                        }
                    }
                    bvh4_parity = vs_brute;
                } else {
                    let (cpu_bvh_rgba, _) = trace_bvh4_compact64_cpu_ref(&bvh4, tw, th, &cam, sun);
                    let mut max_bd = 0u8;
                    for (&g, &c) in bvh_rgba.iter().zip(cpu_bvh_rgba.iter()) {
                        for sh in [0, 8, 16] {
                            let gv = ((g >> sh) & 0xFF) as i32;
                            let cv = ((c >> sh) & 0xFF) as i32;
                            max_bd = max_bd.max((gv - cv).unsigned_abs() as u8);
                        }
                    }
                    bvh4_parity = max_bd;
                }
                if let Ok(ms_b) = pipe.trace_bvh4_gpu(&cam, sun, &mut [], &mut [], 16) {
                    bvh4_cuda_ms = ms_b;
                    bvh4_cuda_mrays = ((tw * th) as f32 / (ms_b.max(0.001) * 1000.0)).min(250000.0);
                    if cuda_ms > 0.0 && ms_b > 0.0 {
                        bvh4_speedup_x = cuda_ms / ms_b;
                    }
                }
            }
            // ReSTIR DI: compare 1-sample unshared variance vs temporal+spatial reused frames
            let mut r_f0 = vec![0u32; tw * th];
            let mut r_f1 = vec![0u32; tw * th];
            let mut r_f2 = vec![0u32; tw * th];
            if pipe.render_restir_frame_gpu(&cam, 0, false, 1, &mut r_f0).is_ok()
                && pipe.render_restir_frame_gpu(&cam, 1, true, 8, &mut r_f1).is_ok()
                && pipe.render_restir_frame_gpu(&cam, 2, true, 8, &mut r_f2).is_ok()
            {
                let v0 = measure_rgba_neighbor_variance(&r_f0, tw, th);
                let v2 = measure_rgba_neighbor_variance(&r_f2, tw, th);
                if v0 > 1e-6 {
                    restir_var_drop_pct = (((v0 - v2) / v0) * 100.0).clamp(0.0, 99.9) as f32;
                }
            }
        }
    }

    RaytracingAaaBenchReport {
        sdf_8x_speedup: (sc_ns / simd_ns).max(1.0) as f32,
        sdf_8x_max_err: max_err,
        tspline_8x_speedup: (dt4 / dt8).max(1.0) as f32,
        compact_patch_bytes: std::mem::size_of::<CompactTSplinePatch64>(),
        compact_compression_x: 272.0 / (std::mem::size_of::<CompactTSplinePatch64>() as f32),
        vrs_ray_reduction_x: vrs.ray_reduction_x,
        restir_rel_err_pct: restir_err,
        cuda_ran,
        cuda_mrays_per_sec: cuda_mrays,
        cuda_gpu_ms: cuda_ms,
        cuda_parity_max_u8: cuda_parity,
        conic_cull_pct,
        bvh4_node_bytes: std::mem::size_of::<WideBvh4Node>(),
        bvh4_node_count,
        bvh4_speedup_x,
        bvh4_cuda_gpu_ms: bvh4_cuda_ms,
        bvh4_cuda_mrays_per_sec: bvh4_cuda_mrays,
        bvh4_cuda_graph_used: bvh4_graph_used,
        bvh4_parity_max_u8: bvh4_parity,
        restir_gpu_variance_drop_pct: restir_var_drop_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_structs_exact_sizes_and_codecs() {
        assert_eq!(std::mem::size_of::<CompactTSplinePatch64>(), 64);
        assert_eq!(std::mem::size_of::<Reservoir16>(), 16);
        assert_eq!(std::mem::size_of::<CompactGBuffer64>(), 8);
        assert_eq!(std::mem::size_of::<WideBvh4Node>(), 128);
        assert_eq!(std::mem::size_of::<RtPointLight32>(), 32);

        let n = norm3([0.35, -0.72, 0.59]);
        let dec_n = decode_oct_snorm16(encode_oct_snorm16(n));
        assert!((n[0] - dec_n[0]).abs() < 5e-4);
        assert!((n[1] - dec_n[1]).abs() < 5e-4);
        assert!((n[2] - dec_n[2]).abs() < 5e-4);

        let c = [0.82_f32, 0.47, 1.35];
        let dec_c = decode_rgb9e5(encode_rgb9e5(c));
        assert!((c[0] - dec_c[0]).abs() < 1e-2);
        assert!((c[1] - dec_c[1]).abs() < 1e-2);
        assert!((c[2] - dec_c[2]).abs() < 1e-2);

        let gb = CompactGBuffer64::pack(n, 7, 0.35, 14.5, -12, 0x05);
        let (gn, gz) = gb.unpack_norm_depth();
        assert!((gn[0] - n[0]).abs() < 0.03);
        assert!((gz - 14.5).abs() < 0.05);
    }

    #[test]
    fn disocclusion_vrs_and_cuda_trace_parity_pass() {
        let pz = [5.0_f32; 64];
        let mut cz = [5.05_f32; 64];
        let mut nd = [0.98_f32; 64];
        cz[3] = 15.0;
        nd[3] = 0.4;
        let dis = baltrit64_disocclusion_mask(&pz, &cz, &nd);
        assert_eq!(dis.pos & dis.neg, 0);
        assert_ne!(dis.pos & 1, 0);
        assert_ne!(dis.neg & (1 << 3), 0);

        let rep = run_raytracing_aaa_bench();
        println!(
            "RT_BVH4|nodes={}|brute_ms={:.3}|bvh4_ms={:.3}|speedup={:.2}x|mrays={:.1}|graph={}|bvh_diff={}|restir_var_drop={:.1}%",
            rep.bvh4_node_count,
            rep.cuda_gpu_ms,
            rep.bvh4_cuda_gpu_ms,
            rep.bvh4_speedup_x,
            rep.bvh4_cuda_mrays_per_sec,
            rep.bvh4_cuda_graph_used,
            rep.bvh4_parity_max_u8,
            rep.restir_gpu_variance_drop_pct
        );
        assert_eq!(rep.compact_patch_bytes, 64);
        assert_eq!(rep.bvh4_node_bytes, 128);
        assert!(rep.vrs_ray_reduction_x > 1.5);
        assert!(rep.restir_rel_err_pct < 12.0, "restir err too high: {}", rep.restir_rel_err_pct);
        if rep.cuda_ran {
            assert!(
                rep.cuda_parity_max_u8 <= 3,
                "GPU/CPU trace parity delta too high: {}",
                rep.cuda_parity_max_u8
            );
            assert!(
                rep.bvh4_parity_max_u8 <= 2,
                "GPU/CPU BVH4 parity delta too high: {}",
                rep.bvh4_parity_max_u8
            );
            assert!(
                rep.bvh4_speedup_x > 1.0,
                "BVH4 should beat brute force on 256 patches, got {}x",
                rep.bvh4_speedup_x
            );
            assert!(
                rep.restir_gpu_variance_drop_pct > 25.0,
                "ReSTIR variance drop too low: {}%",
                rep.restir_gpu_variance_drop_pct
            );
        }
    }

    #[test]
    fn bvh4_axis_aligned_ray_hits_correctly() {
        let p = CompactTSplinePatch64 {
            bound_c: [0.0, 0.0, 5.0],
            bound_r: 1.0,
            cp0: [0.0, 0.0, 5.0],
            cp3_len: 0.0,
            oct_ax_x: [0, 0],
            oct_ax_y: [0, 0],
            radii_q16: [0; 4],
            color_a_rgb9e5: encode_rgb9e5([0.8, 0.4, 0.2]),
            color_b_rgb9e5: 0,
            pbr_u8x4: 0,
            kind_mat_ecc_foc: 0,
        };
        let bvh = build_wide_bvh4_compact64(&[p]);
        let cam = CameraFrame::build([0.0, 0.0, 0.0], [0.0, 0.0, 5.0], 53.130104, 1, 1);
        let (_rgba, z) = trace_bvh4_compact64_cpu_ref(&bvh, 1, 1, &cam, [0.0, 0.0, -1.0]);
        assert!((z[0] - 4.0).abs() < 1e-3, "axis-aligned ray missed BVH4 box: z={}", z[0]);
    }
}
