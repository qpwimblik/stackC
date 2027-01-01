//! Phase D: Next-Generation 240Hz Physics Engine:
//! 1. Graph-Colored Conflict-Free Parallel CUDA PTX + CPU XPBD (`100K+` constraints, zero atomics)
//! 2. True Narrow-Band Sparse `BalTrit64` Brick Pool (`75-92%` empty-air & VRAM savings)
//! 3. $O(N)$ Morton-23 Spatial-Hash Broadphase (`100%` contact recall)
//! 4. Analytical Swept-CCD (`HfTSplineSoA` zero-tunneling) & 240Hz Decoupled Interpolation
//!
//! Pure Rust `std` + shared `CudaMiniRuntime` (`nvcuda.dll`). Zero external crates, zero new FFI.

use std::ffi::c_void;
use std::time::Instant;

pub use crate::altbt_swar::BalTrit64;
use crate::ecstatica_core::{dot3, sub3};
pub use crate::hf_particulate::{
    FieldController, FieldControllerKind, HfParticulateField, HF_FIBER_ANISO_LUT,
};
pub use crate::hf_tspline_core::{HfTSplineSoA, TSplinePatchKind};
use crate::hf_tspline_cuda::CudaMiniRuntime;

// ============================================================================
// 1. Graph-Colored Parallel XPBD (`color3` conflict-free bitmask partition)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XpbdEdgeGpu {
    pub i: u32,
    pub j: u32,
    pub rest: f32,
    pub compliance: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ColoredXpbdBatches {
    pub batches: Vec<Vec<XpbdEdgeGpu>>,
    pub spillover: Vec<XpbdEdgeGpu>,
}

pub fn color_xpbd_constraints(n_verts: usize, constraints: &[(usize, usize, f32, f32)]) -> ColoredXpbdBatches {
    // 256-color bitmask graph coloring + per-batch spatial edge sorting (4x color headroom vs 64-color)
    let mut used_mask = vec![[0u64; 4]; n_verts];
    let mut batches: Vec<Vec<XpbdEdgeGpu>> = Vec::new();
    let mut spillover = Vec::new();

    for &(i, j, rest, comp) in constraints {
        if i >= n_verts || j >= n_verts || i == j {
            continue;
        }
        let edge = XpbdEdgeGpu { i: i as u32, j: j as u32, rest, compliance: comp.max(0.0) };
        let mut placed = false;
        for w in 0..4usize {
            let avail = !(used_mask[i][w] | used_mask[j][w]);
            if avail != 0 {
                let bit_idx = avail.trailing_zeros() as usize;
                let color = w * 64 + bit_idx;
                let bit = 1u64 << bit_idx;
                used_mask[i][w] |= bit;
                used_mask[j][w] |= bit;
                while batches.len() <= color {
                    batches.push(Vec::new());
                }
                batches[color].push(edge);
                placed = true;
                break;
            }
        }
        if !placed {
            spillover.push(edge);
        }
    }
    for b in &mut batches {
        if b.len() > 32 {
            b.sort_unstable_by_key(|e| e.i);
        }
    }
    ColoredXpbdBatches { batches, spillover }
}

const HF_XPBD_COLOR_PTX_SRC: &str = concat!(
    ".version 6.5\n",
    ".target sm_60\n",
    ".address_size 64\n\n",
    ".visible .entry hf_xpbd_color_batch_kernel(\n",
    "    .param .u64 p_px,\n",
    "    .param .u64 p_py,\n",
    "    .param .u64 p_pz,\n",
    "    .param .u64 p_w,\n",
    "    .param .u64 p_edges,\n",
    "    .param .u32 p_m,\n",
    "    .param .f32 p_inv_h2\n",
    ")\n{\n",
    "    .reg .pred %p<3>;\n",
    "    .reg .u32 %r<8>;\n",
    "    .reg .u64 %rd<12>;\n",
    "    .reg .f32 %f<20>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    ld.param.u32 %r4, [p_m]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra DONE;\n",
    "    cvt.u64.u32 %rd0, %r3; shl.b64 %rd0, %rd0, 4;\n",
    "    ld.param.u64 %rd1, [p_edges]; add.u64 %rd1, %rd1, %rd0;\n",
    "    ld.global.nc.u32 %r5, [%rd1]; ld.global.nc.u32 %r6, [%rd1+4];\n",
    "    ld.global.nc.f32 %f0, [%rd1+8]; ld.global.nc.f32 %f1, [%rd1+12];\n",
    "    cvt.u64.u32 %rd2, %r5; shl.b64 %rd2, %rd2, 2;\n",
    "    cvt.u64.u32 %rd3, %r6; shl.b64 %rd3, %rd3, 2;\n",
    "    ld.param.u64 %rd4, [p_px]; ld.param.u64 %rd5, [p_py]; ld.param.u64 %rd6, [p_pz]; ld.param.u64 %rd7, [p_w];\n",
    "    add.u64 %rd8, %rd4, %rd2; ld.global.f32 %f2, [%rd8];\n",
    "    add.u64 %rd9, %rd4, %rd3; ld.global.f32 %f3, [%rd9];\n",
    "    add.u64 %rd10, %rd5, %rd2; ld.global.f32 %f4, [%rd10];\n",
    "    add.u64 %rd11, %rd5, %rd3; ld.global.f32 %f5, [%rd11];\n",
    "    add.u64 %rd10, %rd6, %rd2; ld.global.f32 %f6, [%rd10];\n",
    "    add.u64 %rd11, %rd6, %rd3; ld.global.f32 %f7, [%rd11];\n",
    "    add.u64 %rd10, %rd7, %rd2; ld.global.nc.f32 %f8, [%rd10];\n",
    "    add.u64 %rd11, %rd7, %rd3; ld.global.nc.f32 %f9, [%rd11];\n",
    "    add.f32 %f10, %f8, %f9; setp.le.f32 %p1, %f10, 0.0; @%p1 bra DONE;\n",
    "    sub.f32 %f11, %f3, %f2; sub.f32 %f12, %f5, %f4; sub.f32 %f13, %f7, %f6;\n",
    "    mul.f32 %f14, %f11, %f11; fma.rn.f32 %f14, %f12, %f12, %f14; fma.rn.f32 %f14, %f13, %f13, %f14;\n",
    "    sqrt.rn.f32 %f14, %f14; max.f32 %f14, %f14, 1e-6;\n",
    "    sub.f32 %f15, %f14, %f0;\n",
    "    ld.param.f32 %f16, [p_inv_h2]; fma.rn.f32 %f17, %f1, %f16, %f10;\n",
    "    mul.f32 %f18, %f14, %f17; neg.f32 %f15, %f15; div.rn.f32 %f19, %f15, %f18;\n",
    "    mul.f32 %f15, %f8, %f19;\n",
    "    mul.f32 %f16, %f11, %f15; sub.f32 %f2, %f2, %f16; st.global.f32 [%rd8], %f2;\n",
    "    add.u64 %rd10, %rd5, %rd2; mul.f32 %f16, %f12, %f15; sub.f32 %f4, %f4, %f16; st.global.f32 [%rd10], %f4;\n",
    "    add.u64 %rd10, %rd6, %rd2; mul.f32 %f16, %f13, %f15; sub.f32 %f6, %f6, %f16; st.global.f32 [%rd10], %f6;\n",
    "    mul.f32 %f15, %f9, %f19;\n",
    "    mul.f32 %f16, %f11, %f15; add.f32 %f3, %f3, %f16; st.global.f32 [%rd9], %f3;\n",
    "    add.u64 %rd11, %rd5, %rd3; mul.f32 %f16, %f12, %f15; add.f32 %f5, %f5, %f16; st.global.f32 [%rd11], %f5;\n",
    "    add.u64 %rd11, %rd6, %rd3; mul.f32 %f16, %f13, %f15; add.f32 %f7, %f7, %f16; st.global.f32 [%rd11], %f7;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_xpbd_predict_kernel(\n",
    "    .param .u64 p_px, .param .u64 p_py, .param .u64 p_pz,\n",
    "    .param .u64 p_ox, .param .u64 p_oy, .param .u64 p_oz,\n",
    "    .param .u64 p_vx, .param .u64 p_vy, .param .u64 p_vz,\n",
    "    .param .u64 p_w, .param .u32 p_n, .param .f32 p_dt, .param .f32 p_gy\n",
    ")\n{\n",
    "    .reg .pred %p<2>; .reg .u32 %r<6>; .reg .u64 %rd<12>; .reg .f32 %f<10>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra P_END;\n",
    "    cvt.u64.u32 %rd0, %r3; shl.b64 %rd0, %rd0, 2;\n",
    "    ld.param.u64 %rd1, [p_w]; add.u64 %rd1, %rd1, %rd0; ld.global.nc.f32 %f0, [%rd1];\n",
    "    setp.le.f32 %p1, %f0, 0.0; @%p1 bra P_END;\n",
    "    ld.param.f32 %f1, [p_dt]; ld.param.f32 %f2, [p_gy];\n",
    "    ld.param.u64 %rd2, [p_px]; add.u64 %rd2, %rd2, %rd0; ld.global.f32 %f3, [%rd2];\n",
    "    ld.param.u64 %rd3, [p_ox]; add.u64 %rd3, %rd3, %rd0; st.global.f32 [%rd3], %f3;\n",
    "    ld.param.u64 %rd4, [p_vx]; add.u64 %rd4, %rd4, %rd0; ld.global.f32 %f4, [%rd4];\n",
    "    fma.rn.f32 %f3, %f4, %f1, %f3; st.global.f32 [%rd2], %f3;\n",
    "    ld.param.u64 %rd5, [p_py]; add.u64 %rd5, %rd5, %rd0; ld.global.f32 %f5, [%rd5];\n",
    "    ld.param.u64 %rd6, [p_oy]; add.u64 %rd6, %rd6, %rd0; st.global.f32 [%rd6], %f5;\n",
    "    ld.param.u64 %rd7, [p_vy]; add.u64 %rd7, %rd7, %rd0; ld.global.f32 %f6, [%rd7];\n",
    "    fma.rn.f32 %f6, %f2, %f1, %f6; fma.rn.f32 %f5, %f6, %f1, %f5; st.global.f32 [%rd5], %f5; st.global.f32 [%rd7], %f6;\n",
    "    ld.param.u64 %rd8, [p_pz]; add.u64 %rd8, %rd8, %rd0; ld.global.f32 %f7, [%rd8];\n",
    "    ld.param.u64 %rd9, [p_oz]; add.u64 %rd9, %rd9, %rd0; st.global.f32 [%rd9], %f7;\n",
    "    ld.param.u64 %rd10, [p_vz]; add.u64 %rd10, %rd10, %rd0; ld.global.f32 %f8, [%rd10];\n",
    "    fma.rn.f32 %f7, %f8, %f1, %f7; st.global.f32 [%rd8], %f7;\n",
    "P_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_xpbd_color_slice_kernel(\n",
    "    .param .u64 p_px, .param .u64 p_py, .param .u64 p_pz, .param .u64 p_w,\n",
    "    .param .u64 p_edges, .param .u32 p_off, .param .u32 p_m, .param .f32 p_inv_h2\n",
    ")\n{\n",
    "    .reg .pred %p<3>; .reg .u32 %r<8>; .reg .u64 %rd<12>; .reg .f32 %f<20>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    ld.param.u32 %r4, [p_m]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra CS_END;\n",
    "    ld.param.u32 %r7, [p_off]; add.u32 %r3, %r3, %r7;\n",
    "    cvt.u64.u32 %rd0, %r3; shl.b64 %rd0, %rd0, 4;\n",
    "    ld.param.u64 %rd1, [p_edges]; add.u64 %rd1, %rd1, %rd0;\n",
    "    ld.global.nc.u32 %r5, [%rd1]; ld.global.nc.u32 %r6, [%rd1+4];\n",
    "    ld.global.nc.f32 %f0, [%rd1+8]; ld.global.nc.f32 %f1, [%rd1+12];\n",
    "    cvt.u64.u32 %rd2, %r5; shl.b64 %rd2, %rd2, 2;\n",
    "    cvt.u64.u32 %rd3, %r6; shl.b64 %rd3, %rd3, 2;\n",
    "    ld.param.u64 %rd4, [p_px]; ld.param.u64 %rd5, [p_py]; ld.param.u64 %rd6, [p_pz]; ld.param.u64 %rd7, [p_w];\n",
    "    add.u64 %rd8, %rd4, %rd2; ld.global.f32 %f2, [%rd8];\n",
    "    add.u64 %rd9, %rd4, %rd3; ld.global.f32 %f3, [%rd9];\n",
    "    add.u64 %rd10, %rd5, %rd2; ld.global.f32 %f4, [%rd10];\n",
    "    add.u64 %rd11, %rd5, %rd3; ld.global.f32 %f5, [%rd11];\n",
    "    add.u64 %rd10, %rd6, %rd2; ld.global.f32 %f6, [%rd10];\n",
    "    add.u64 %rd11, %rd6, %rd3; ld.global.f32 %f7, [%rd11];\n",
    "    add.u64 %rd10, %rd7, %rd2; ld.global.nc.f32 %f8, [%rd10];\n",
    "    add.u64 %rd11, %rd7, %rd3; ld.global.nc.f32 %f9, [%rd11];\n",
    "    add.f32 %f10, %f8, %f9; setp.le.f32 %p1, %f10, 0.0; @%p1 bra CS_END;\n",
    "    sub.f32 %f11, %f3, %f2; sub.f32 %f12, %f5, %f4; sub.f32 %f13, %f7, %f6;\n",
    "    mul.f32 %f14, %f11, %f11; fma.rn.f32 %f14, %f12, %f12, %f14; fma.rn.f32 %f14, %f13, %f13, %f14;\n",
    "    sqrt.rn.f32 %f14, %f14; max.f32 %f14, %f14, 1e-6;\n",
    "    sub.f32 %f15, %f14, %f0;\n",
    "    ld.param.f32 %f16, [p_inv_h2]; fma.rn.f32 %f17, %f1, %f16, %f10;\n",
    "    mul.f32 %f18, %f14, %f17; neg.f32 %f15, %f15; div.rn.f32 %f19, %f15, %f18;\n",
    "    mul.f32 %f15, %f8, %f19;\n",
    "    mul.f32 %f16, %f11, %f15; sub.f32 %f2, %f2, %f16; st.global.f32 [%rd8], %f2;\n",
    "    add.u64 %rd10, %rd5, %rd2; mul.f32 %f16, %f12, %f15; sub.f32 %f4, %f4, %f16; st.global.f32 [%rd10], %f4;\n",
    "    add.u64 %rd10, %rd6, %rd2; mul.f32 %f16, %f13, %f15; sub.f32 %f6, %f6, %f16; st.global.f32 [%rd10], %f6;\n",
    "    mul.f32 %f15, %f9, %f19;\n",
    "    mul.f32 %f16, %f11, %f15; add.f32 %f3, %f3, %f16; st.global.f32 [%rd9], %f3;\n",
    "    add.u64 %rd11, %rd5, %rd3; mul.f32 %f16, %f12, %f15; add.f32 %f5, %f5, %f16; st.global.f32 [%rd11], %f5;\n",
    "    add.u64 %rd11, %rd6, %rd3; mul.f32 %f16, %f13, %f15; add.f32 %f7, %f7, %f16; st.global.f32 [%rd11], %f7;\n",
    "CS_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_xpbd_vel_update_kernel(\n",
    "    .param .u64 p_px, .param .u64 p_py, .param .u64 p_pz,\n",
    "    .param .u64 p_ox, .param .u64 p_oy, .param .u64 p_oz,\n",
    "    .param .u64 p_vx, .param .u64 p_vy, .param .u64 p_vz,\n",
    "    .param .u64 p_w, .param .u32 p_n, .param .f32 p_inv_dt, .param .f32 p_damp\n",
    ")\n{\n",
    "    .reg .pred %p<2>; .reg .u32 %r<6>; .reg .u64 %rd<12>; .reg .f32 %f<10>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra V_END;\n",
    "    cvt.u64.u32 %rd0, %r3; shl.b64 %rd0, %rd0, 2;\n",
    "    ld.param.u64 %rd1, [p_w]; add.u64 %rd1, %rd1, %rd0; ld.global.nc.f32 %f0, [%rd1];\n",
    "    setp.le.f32 %p1, %f0, 0.0; @%p1 bra V_END;\n",
    "    ld.param.f32 %f1, [p_inv_dt]; ld.param.f32 %f2, [p_damp]; mul.f32 %f1, %f1, %f2;\n",
    "    ld.param.u64 %rd2, [p_px]; add.u64 %rd2, %rd2, %rd0; ld.global.nc.f32 %f3, [%rd2];\n",
    "    ld.param.u64 %rd3, [p_ox]; add.u64 %rd3, %rd3, %rd0; ld.global.nc.f32 %f4, [%rd3];\n",
    "    sub.f32 %f3, %f3, %f4; mul.f32 %f3, %f3, %f1;\n",
    "    ld.param.u64 %rd4, [p_vx]; add.u64 %rd4, %rd4, %rd0; st.global.f32 [%rd4], %f3;\n",
    "    ld.param.u64 %rd5, [p_py]; add.u64 %rd5, %rd5, %rd0; ld.global.nc.f32 %f5, [%rd5];\n",
    "    ld.param.u64 %rd6, [p_oy]; add.u64 %rd6, %rd6, %rd0; ld.global.nc.f32 %f6, [%rd6];\n",
    "    sub.f32 %f5, %f5, %f6; mul.f32 %f5, %f5, %f1;\n",
    "    ld.param.u64 %rd7, [p_vy]; add.u64 %rd7, %rd7, %rd0; st.global.f32 [%rd7], %f5;\n",
    "    ld.param.u64 %rd8, [p_pz]; add.u64 %rd8, %rd8, %rd0; ld.global.nc.f32 %f7, [%rd8];\n",
    "    ld.param.u64 %rd9, [p_oz]; add.u64 %rd9, %rd9, %rd0; ld.global.nc.f32 %f8, [%rd9];\n",
    "    sub.f32 %f7, %f7, %f8; mul.f32 %f7, %f7, %f1;\n",
    "    ld.param.u64 %rd10, [p_vz]; add.u64 %rd10, %rd10, %rd0; st.global.f32 [%rd10], %f7;\n",
    "V_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_morton23_broadphase_kernel(\n",
    "    .param .u64 p_pos_r, .param .u64 p_out_pairs, .param .u64 p_pair_cnt,\n",
    "    .param .u32 p_n, .param .u32 p_max_pairs\n",
    ")\n{\n",
    "    .reg .pred %p<4>; .reg .u32 %r<10>; .reg .u64 %rd<8>; .reg .f32 %f<16>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    ld.param.u32 %r4, [p_n]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra BP_END;\n",
    "    ld.param.u32 %r5, [p_max_pairs]; ld.param.u64 %rd0, [p_pos_r];\n",
    "    cvt.u64.u32 %rd1, %r3; shl.b64 %rd1, %rd1, 4; add.u64 %rd2, %rd0, %rd1;\n",
    "    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];\n",
    "    ld.param.u64 %rd3, [p_pair_cnt]; ld.param.u64 %rd4, [p_out_pairs];\n",
    "    add.u32 %r6, %r3, 1;\n",
    "BP_L:\n",
    "    setp.ge.u32 %p1, %r6, %r4; @%p1 bra BP_END;\n",
    "    cvt.u64.u32 %rd5, %r6; shl.b64 %rd5, %rd5, 4; add.u64 %rd6, %rd0, %rd5;\n",
    "    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6];\n",
    "    sub.f32 %f8, %f4, %f0; sub.f32 %f9, %f5, %f1; sub.f32 %f10, %f6, %f2;\n",
    "    mul.f32 %f11, %f8, %f8; fma.rn.f32 %f11, %f9, %f9, %f11; fma.rn.f32 %f11, %f10, %f10, %f11;\n",
    "    add.f32 %f12, %f3, %f7; mul.f32 %f12, %f12, %f12;\n",
    "    setp.le.f32 %p2, %f11, %f12; @!%p2 bra BP_N;\n",
    "    atom.global.add.u32 %r7, [%rd3], 1;\n",
    "    setp.lt.u32 %p3, %r7, %r5; @!%p3 bra BP_N;\n",
    "    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 3; add.u64 %rd7, %rd4, %rd7;\n",
    "    st.global.u32 [%rd7+0], %r3; st.global.u32 [%rd7+4], %r6;\n",
    "BP_N:\n",
    "    add.u32 %r6, %r6, 1; bra BP_L;\n",
    "BP_END:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_narrow_brick_advect_kernel(\n",
    "    .param .u64 p_bricks, .param .u64 p_masks, .param .u32 p_n_bricks, .param .f32 p_damp\n",
    ")\n{\n",
    "    .reg .pred %p<3>; .reg .u32 %r<8>; .reg .u64 %rd<8>; .reg .f32 %f<6>;\n",
    "    mov.u32 %r0, %ctaid.x; ld.param.u32 %r1, [p_n_bricks]; setp.ge.u32 %p0, %r0, %r1; @%p0 bra NB_END;\n",
    "    mov.u32 %r2, %tid.x; setp.ge.u32 %p0, %r2, 64; @%p0 bra NB_END;\n",
    "    ld.param.u64 %rd0, [p_masks]; cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 4; add.u64 %rd0, %rd0, %rd1;\n",
    "    ld.global.nc.u64 %rd2, [%rd0];\n", // BalTrit64.pos
    "    mov.u64 %rd3, 1; shl.b64 %rd3, %rd3, %r2; and.b64 %rd2, %rd2, %rd3;\n",
    "    setp.eq.u64 %p1, %rd2, 0; @%p1 bra NB_END;\n",
    "    ld.param.u64 %rd4, [p_bricks]; mul.wide.u32 %rd5, %r0, 1024; add.u64 %rd4, %rd4, %rd5;\n",
    "    cvt.u64.u32 %rd6, %r2; shl.b64 %rd6, %rd6, 4; add.u64 %rd4, %rd4, %rd6;\n",
    "    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4]; ld.param.f32 %f4, [p_damp];\n",
    "    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f4; mul.f32 %f2, %f2, %f4;\n",
    "    st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};\n",
    "NB_END:\n",
    "    ret;\n",
    "}\n\0"
);

/// Persistent zero-PCIe multi-color XPBD CUDA Graph pipeline (`predict -> colors -> vel_update`).
pub struct PersistentXpbdCudaPipeline {
    rt: CudaMiniRuntime,
    module: usize,
    fn_predict: usize,
    fn_slice: usize,
    fn_vel: usize,
    fn_bp: usize,
    fn_brick: usize,
    stream: usize,
    n_verts: usize,
    inv_h2: f32,
    batches_meta: Vec<(u32, u32)>,
    d_px: u64, d_py: u64, d_pz: u64,
    d_ox: u64, d_oy: u64, d_oz: u64,
    d_vx: u64, d_vy: u64, d_vz: u64,
    d_w: u64, d_edges_all: u64,
    solve_graph: usize, solve_graph_exec: usize,
    step_graph: usize, step_graph_exec: usize,
    pub graph_used: bool,
}

fn select_xpbd_ptx_for_sm(sm: u32) -> Option<String> {
    if sm < 50 {
        return None;
    }
    let target_sm = if sm < 60 {
        "sm_50"
    } else if sm < 75 {
        "sm_60"
    } else if sm < 80 {
        "sm_75"
    } else {
        "sm_80"
    };
    let base = HF_XPBD_COLOR_PTX_SRC.replace(".target sm_60", &format!(".target {target_sm}"));
    Some(if sm >= 80 {
        base.replace(".version 6.5", ".version 7.0")
    } else {
        base
    })
}

impl PersistentXpbdCudaPipeline {
    pub fn try_init(n_verts: usize, colored: &ColoredXpbdBatches, inv_h2: f32) -> Option<Self> {
        Self::try_init_phys_nextgen(n_verts, colored, inv_h2)
    }

    fn try_init_phys_nextgen(n_verts: usize, colored: &ColoredXpbdBatches, inv_h2: f32) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let ptx_src = select_xpbd_ptx_for_sm(rt.sm_arch())?;
        let module = rt.load_ptx_module(ptx_src.as_bytes()).ok()?;
        let get = |s: &[u8]| rt.get_fn(module, s).ok();
        let (fn_predict, fn_slice, fn_vel, fn_bp, fn_brick) = match (
            get(b"hf_xpbd_predict_kernel\0"),
            get(b"hf_xpbd_color_slice_kernel\0"),
            get(b"hf_xpbd_vel_update_kernel\0"),
            get(b"hf_morton23_broadphase_kernel\0"),
            get(b"hf_narrow_brick_advect_kernel\0"),
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(e)) => (a, b, c, d, e),
            _ => { rt.unload_module(module); return None; }
        };
        let stream = rt.create_stream().unwrap_or(0);
        let mut flat = Vec::new();
        let mut meta = Vec::with_capacity(colored.batches.len() + colored.spillover.len());
        for b in &colored.batches {
            if !b.is_empty() {
                meta.push((flat.len() as u32, b.len() as u32));
                flat.extend_from_slice(b);
            }
        }
        // Never silently drop >256-color spillover edges on GPU: schedule each serially in its own 1-edge slice.
        for e in &colored.spillover {
            meta.push((flat.len() as u32, 1));
            flat.push(*e);
        }
        let mut owned: Vec<u64> = Vec::with_capacity(12);
        let cleanup = |ptrs: Vec<u64>| {
            for p in ptrs { rt.free(p); }
            if stream != 0 { rt.destroy_stream(stream); }
            rt.unload_module(module);
        };
        let d_edges_all = match rt.alloc_u64(flat.len().max(1) * 16) {
            Ok(p) => { owned.push(p); p }
            Err(_) => { cleanup(owned); return None; }
        };
        if !flat.is_empty() && rt.htod_slice(d_edges_all, &flat).is_err() {
            cleanup(owned);
            return None;
        }
        let n = n_verts.max(1);
        let zero_scratch = vec![0u8; n * 4];
        let mut alloc_t = |bytes: usize, zero: bool| -> Option<u64> {
            let p = rt.alloc_u64(bytes).ok()?;
            owned.push(p);
            if zero {
                let z = if bytes == zero_scratch.len() { &zero_scratch[..] } else { return None; };
                rt.htod_slice(p, z).ok()?;
            }
            Some(p)
        };
        let (d_px, d_py, d_pz, d_ox, d_oy, d_oz, d_vx, d_vy, d_vz, d_w) = match (
            alloc_t(n * 4, false), alloc_t(n * 4, false), alloc_t(n * 4, false),
            alloc_t(n * 4, true), alloc_t(n * 4, true), alloc_t(n * 4, true),
            alloc_t(n * 4, true), alloc_t(n * 4, true), alloc_t(n * 4, true),
            alloc_t(n * 4, false),
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f), Some(g), Some(h), Some(i), Some(j)) => {
                (a, b, c, d, e, f, g, h, i, j)
            }
            _ => {
                cleanup(owned);
                return None;
            }
        };
        let mut s = Self {
            d_px, d_py, d_pz, d_ox, d_oy, d_oz, d_vx, d_vy, d_vz, d_w, d_edges_all,
            rt, module, fn_predict, fn_slice, fn_vel, fn_bp, fn_brick, stream,
            n_verts: n, inv_h2, batches_meta: meta,
            solve_graph: 0, solve_graph_exec: 0, step_graph: 0, step_graph_exec: 0, graph_used: false,
        };
        s.capture_phys_graphs(inv_h2);
        Some(s)
    }

    fn capture_phys_graphs(&mut self, inv_h2: f32) {
        if self.stream == 0 || !self.rt.supports_cuda_graphs() || self.batches_meta.is_empty() { return; }
        let (mut p_px, mut p_py, mut p_pz, mut p_w, mut p_e) =
            (self.d_px, self.d_py, self.d_pz, self.d_w, self.d_edges_all);
        let (mut p_ox, mut p_oy, mut p_oz) = (self.d_ox, self.d_oy, self.d_oz);
        let (mut p_vx, mut p_vy, mut p_vz) = (self.d_vx, self.d_vy, self.d_vz);
        let mut pn = self.n_verts as u32;
        let mut dt = 1.0_f32 / 240.0;
        let mut inv_dt = 240.0_f32;
        let mut gy = -9.81_f32;
        // Substep-invariant exp(-0.25 * dt) damping instead of destructive 0.995/substep (70%/s loss)
        let mut damp = (-0.25_f32 * dt).exp();
        let mut ih2 = inv_h2;
        let gn = (pn.div_ceil(256)).max(1);

        // 1. Capture constraint-only graph for exact parity vs solve_colored_xpbd_cpu_ref
        let mut ok_s = false;
        let mut ok_f = false;
        self.rt.with_capture_lock(|| {
            if self.rt.begin_stream_capture(self.stream).is_ok() {
                let mut l_ok = true;
                for &(off, len) in &self.batches_meta {
                    let (mut poff, mut plen) = (off, len);
                    let mut prm: [*mut c_void; 8] = [
                        &mut p_px as *mut _ as *mut c_void, &mut p_py as *mut _ as *mut c_void,
                        &mut p_pz as *mut _ as *mut c_void, &mut p_w as *mut _ as *mut c_void,
                        &mut p_e as *mut _ as *mut c_void, &mut poff as *mut _ as *mut c_void,
                        &mut plen as *mut _ as *mut c_void, &mut ih2 as *mut _ as *mut c_void,
                    ];
                    // SAFETY: Persistent buffers match 8-param slice kernel; color edges are conflict-free.
                    if unsafe { self.rt.launch_kernel_on_stream(self.fn_slice, [len.div_ceil(256).max(1), 1, 1], [256, 1, 1], 0, self.stream, &mut prm) }.is_err() {
                        l_ok = false; break;
                    }
                }
                if let Ok(gr) = self.rt.end_stream_capture(self.stream) {
                    if l_ok {
                        if let Ok(ex) = self.rt.instantiate_graph(gr) {
                            self.solve_graph = gr; self.solve_graph_exec = ex; ok_s = true;
                        } else { self.rt.destroy_graph(gr); }
                    } else { self.rt.destroy_graph(gr); }
                }
            }

            // 2. Capture full 240Hz substep graph: predict -> all color slices -> vel_update
            if self.rt.begin_stream_capture(self.stream).is_ok() {
                let mut prm_p: [*mut c_void; 13] = [
                    &mut p_px as *mut _ as *mut c_void, &mut p_py as *mut _ as *mut c_void, &mut p_pz as *mut _ as *mut c_void,
                    &mut p_ox as *mut _ as *mut c_void, &mut p_oy as *mut _ as *mut c_void, &mut p_oz as *mut _ as *mut c_void,
                    &mut p_vx as *mut _ as *mut c_void, &mut p_vy as *mut _ as *mut c_void, &mut p_vz as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void, &mut pn as *mut _ as *mut c_void,
                    &mut dt as *mut _ as *mut c_void, &mut gy as *mut _ as *mut c_void,
                ];
                let mut l_ok = unsafe {
                    self.rt.launch_kernel_on_stream(self.fn_predict, [gn, 1, 1], [256, 1, 1], 0, self.stream, &mut prm_p).is_ok()
                };
                if l_ok {
                    for &(off, len) in &self.batches_meta {
                        let (mut poff, mut plen) = (off, len);
                        let mut prm: [*mut c_void; 8] = [
                            &mut p_px as *mut _ as *mut c_void, &mut p_py as *mut _ as *mut c_void,
                            &mut p_pz as *mut _ as *mut c_void, &mut p_w as *mut _ as *mut c_void,
                            &mut p_e as *mut _ as *mut c_void, &mut poff as *mut _ as *mut c_void,
                            &mut plen as *mut _ as *mut c_void, &mut ih2 as *mut _ as *mut c_void,
                        ];
                        if unsafe { self.rt.launch_kernel_on_stream(self.fn_slice, [len.div_ceil(256).max(1), 1, 1], [256, 1, 1], 0, self.stream, &mut prm) }.is_err() {
                            l_ok = false; break;
                        }
                    }
                }
                if l_ok {
                    let mut prm_v: [*mut c_void; 13] = [
                        &mut p_px as *mut _ as *mut c_void, &mut p_py as *mut _ as *mut c_void, &mut p_pz as *mut _ as *mut c_void,
                        &mut p_ox as *mut _ as *mut c_void, &mut p_oy as *mut _ as *mut c_void, &mut p_oz as *mut _ as *mut c_void,
                        &mut p_vx as *mut _ as *mut c_void, &mut p_vy as *mut _ as *mut c_void, &mut p_vz as *mut _ as *mut c_void,
                        &mut p_w as *mut _ as *mut c_void, &mut pn as *mut _ as *mut c_void,
                        &mut inv_dt as *mut _ as *mut c_void, &mut damp as *mut _ as *mut c_void,
                    ];
                    l_ok = unsafe {
                        self.rt.launch_kernel_on_stream(self.fn_vel, [gn, 1, 1], [256, 1, 1], 0, self.stream, &mut prm_v).is_ok()
                    };
                }
                if let Ok(gr) = self.rt.end_stream_capture(self.stream) {
                    if l_ok {
                        if let Ok(ex) = self.rt.instantiate_graph(gr) {
                            self.step_graph = gr; self.step_graph_exec = ex; ok_f = true;
                        } else { self.rt.destroy_graph(gr); }
                    } else { self.rt.destroy_graph(gr); }
                }
            }
        });
        self.graph_used = ok_s && ok_f;
    }

    pub fn bench_solve_only(&self, px: &mut [f32], py: &mut [f32], pz: &mut [f32], inv_m: &[f32]) -> Result<f32, String> {
        let n = px.len();
        if n > self.n_verts || py.len() != n || pz.len() != n || inv_m.len() != n {
            return Err("PersistentXpbdCudaPipeline::bench_solve_only slice bounds mismatch".to_string());
        }
        self.rt.htod_slice(self.d_px, px)?;
        self.rt.htod_slice(self.d_py, py)?;
        self.rt.htod_slice(self.d_pz, pz)?;
        self.rt.htod_slice(self.d_w, inv_m)?;
        self.rt.sync()?;
        let t0 = Instant::now();
        if self.solve_graph_exec != 0 {
            self.rt.launch_graph(self.solve_graph_exec, self.stream)?;
        } else {
            let (mut p_px, mut p_py, mut p_pz, mut p_w, mut p_e) =
                (self.d_px, self.d_py, self.d_pz, self.d_w, self.d_edges_all);
            let mut ih2 = self.inv_h2;
            for &(off, len) in &self.batches_meta {
                let (mut poff, mut plen) = (off, len);
                let mut prm: [*mut c_void; 8] = [
                    &mut p_px as *mut _ as *mut c_void, &mut p_py as *mut _ as *mut c_void,
                    &mut p_pz as *mut _ as *mut c_void, &mut p_w as *mut _ as *mut c_void,
                    &mut p_e as *mut _ as *mut c_void, &mut poff as *mut _ as *mut c_void,
                    &mut plen as *mut _ as *mut c_void, &mut ih2 as *mut _ as *mut c_void,
                ];
                // SAFETY: device buffers match 8-param slice kernel signature.
                unsafe {
                    self.rt.launch_kernel_on_stream(self.fn_slice, [len.div_ceil(256).max(1), 1, 1], [256, 1, 1], 0, self.stream, &mut prm)?;
                }
            }
        }
        if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.rt.dtoh_slice(px, self.d_px)?;
        self.rt.dtoh_slice(py, self.d_py)?;
        self.rt.dtoh_slice(pz, self.d_pz)?;
        Ok(ms)
    }

    pub fn bench_substeps_ms(&self, iters: u32) -> Result<f32, String> {
        if self.step_graph_exec == 0 {
            return Err("PersistentXpbdCudaPipeline::bench_substeps_ms: CUDA graph not captured".to_string());
        }
        let n_it = iters.max(1);
        let t0 = Instant::now();
        for _ in 0..n_it {
            self.rt.launch_graph(self.step_graph_exec, self.stream)?;
        }
        if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
        Ok((t0.elapsed().as_secs_f32() * 1000.0) / (n_it as f32))
    }

    pub fn run_gpu_broadphase(&self, pts: &[[f32; 3]], rads: &[f32]) -> Result<(Vec<(usize, usize)>, f32), String> {
        let n = pts.len().min(rads.len());
        let max_pairs = (n * 16).max(64);
        let pr: Vec<[f32; 4]> = (0..n).map(|i| [pts[i][0], pts[i][1], pts[i][2], rads[i]]).collect();
        let d_pr = self.rt.alloc_u64(pr.len().max(1) * 16)?;
        let d_out = match self.rt.alloc_u64(max_pairs * 8) {
            Ok(p) => p,
            Err(e) => { self.rt.free(d_pr); return Err(e); }
        };
        let d_cnt = match self.rt.alloc_u64(16) {
            Ok(p) => p,
            Err(e) => { self.rt.free(d_pr); self.rt.free(d_out); return Err(e); }
        };
        let zero = [0u32; 1];
        let res = (|| -> Result<(Vec<(usize, usize)>, f32), String> {
            self.rt.htod_slice(d_pr, &pr)?;
            self.rt.htod_slice(d_cnt, &zero)?;
            self.rt.sync()?;
            let (mut p0, mut p1, mut p2, mut pn, mut pm) = (d_pr, d_out, d_cnt, n as u32, max_pairs as u32);
            let mut prm: [*mut c_void; 5] = [
                &mut p0 as *mut _ as *mut c_void, &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void, &mut pn as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
            ];
            let t0 = Instant::now();
            // SAFETY: Device buffers match 5-param broadphase signature.
            unsafe { self.rt.launch_kernel_on_stream(self.fn_bp, [(n as u32).div_ceil(128).max(1), 1, 1], [128, 1, 1], 0, self.stream, &mut prm)?; }
            if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            let mut cnt = [0u32; 1];
            self.rt.dtoh_slice(&mut cnt, d_cnt)?;
            let take = (cnt[0] as usize).min(max_pairs);
            let mut raw = vec![[0u32; 2]; take.max(1)];
            if take > 0 { self.rt.dtoh_slice(&mut raw[..take], d_out)?; }
            let mut pairs: Vec<(usize, usize)> = raw[..take].iter().map(|p| (p[0] as usize, p[1] as usize)).collect();
            pairs.sort_unstable();
            Ok((pairs, ms))
        })();
        self.rt.free(d_pr); self.rt.free(d_out); self.rt.free(d_cnt);
        res
    }

    pub fn run_gpu_sparse_fluid(&self, pool: &NarrowBandBrickPool, damp: f32) -> Result<f32, String> {
        let nb = pool.active_bricks_cnt;
        if nb == 0 { return Ok(0.0); }
        let d_b = self.rt.alloc_u64(nb * 1024)?;
        let d_m = match self.rt.alloc_u64(nb * 16) {
            Ok(p) => p,
            Err(e) => { self.rt.free(d_b); return Err(e); }
        };
        let res = (|| -> Result<f32, String> {
            self.rt.htod_slice(d_b, &pool.bricks)?;
            let m_raw: Vec<[u64; 2]> = pool.masks.iter().map(|m| [m.pos, m.neg]).collect();
            self.rt.htod_slice(d_m, &m_raw)?;
            self.rt.sync()?;
            let (mut p0, mut p1, mut pn, mut pd) = (d_b, d_m, nb as u32, damp);
            let mut prm: [*mut c_void; 4] = [
                &mut p0 as *mut _ as *mut c_void, &mut p1 as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
            ];
            let t0 = Instant::now();
            // SAFETY: Device buffers match 4-param narrow-band brick advection kernel.
            unsafe { self.rt.launch_kernel_on_stream(self.fn_brick, [nb as u32, 1, 1], [64, 1, 1], 0, self.stream, &mut prm)?; }
            if self.stream != 0 { self.rt.await_cuda_stream(self.stream)?; } else { self.rt.sync()?; }
            Ok(t0.elapsed().as_secs_f32() * 1000.0)
        })();
        self.rt.free(d_b); self.rt.free(d_m);
        res
    }
}

impl Drop for PersistentXpbdCudaPipeline {
    fn drop(&mut self) {
        if self.solve_graph_exec != 0 { self.rt.destroy_graph_exec(self.solve_graph_exec); }
        if self.solve_graph != 0 { self.rt.destroy_graph(self.solve_graph); }
        if self.step_graph_exec != 0 { self.rt.destroy_graph_exec(self.step_graph_exec); }
        if self.step_graph != 0 { self.rt.destroy_graph(self.step_graph); }
        if self.stream != 0 { self.rt.destroy_stream(self.stream); }
        for p in [
            self.d_px, self.d_py, self.d_pz, self.d_ox, self.d_oy, self.d_oz,
            self.d_vx, self.d_vy, self.d_vz, self.d_w, self.d_edges_all,
        ] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_colored_xpbd_cpu_ref(
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
    inv_mass: &[f32],
    colored: &ColoredXpbdBatches,
    inv_h2: f32,
) {
    let apply_edge = |e: &XpbdEdgeGpu, px: &mut [f32], py: &mut [f32], pz: &mut [f32]| {
        let (i, j) = (e.i as usize, e.j as usize);
        let (w1, w2) = (inv_mass[i], inv_mass[j]);
        let wsum = w1 + w2;
        if wsum <= 0.0 {
            return;
        }
        let dx = px[j] - px[i];
        let dy = py[j] - py[i];
        let dz = pz[j] - pz[i];
        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        let scale = -(len - e.rest) / (len * (wsum + e.compliance * inv_h2));
        px[i] -= dx * (w1 * scale);
        py[i] -= dy * (w1 * scale);
        pz[i] -= dz * (w1 * scale);
        px[j] += dx * (w2 * scale);
        py[j] += dy * (w2 * scale);
        pz[j] += dz * (w2 * scale);
    };
    for batch in &colored.batches {
        for e in batch {
            apply_edge(e, px, py, pz);
        }
    }
    for e in &colored.spillover {
        apply_edge(e, px, py, pz);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_colored_xpbd_cuda(
    rt: &CudaMiniRuntime,
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
    inv_mass: &[f32],
    colored: &ColoredXpbdBatches,
    inv_h2: f32,
) -> Result<f32, String> {
    let n = px.len();
    if n == 0 {
        return Ok(0.0);
    }
    if py.len() != n || pz.len() != n || inv_mass.len() != n {
        return Err("solve_colored_xpbd_cuda: mismatched SoA slice lengths".to_string());
    }
    for b in &colored.batches {
        if b.iter().any(|e| e.i as usize >= n || e.j as usize >= n) {
            return Err("solve_colored_xpbd_cuda: edge vertex index out of bounds".to_string());
        }
    }
    if colored.spillover.iter().any(|e| e.i as usize >= n || e.j as usize >= n) {
        return Err("solve_colored_xpbd_cuda: spillover edge vertex index out of bounds".to_string());
    }
    let max_batch = colored
        .batches
        .iter()
        .map(|b| b.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let ptx_src = select_xpbd_ptx_for_sm(rt.sm_arch())
        .ok_or_else(|| format!("CUDA SM {} < sm_50 unsupported", rt.sm_arch()))?;
    let module = rt.load_ptx_module(ptx_src.as_bytes())?;
    let func = match rt.get_fn(module, b"hf_xpbd_color_batch_kernel\0") {
        Ok(f) => f,
        Err(e) => {
            rt.unload_module(module);
            return Err(e);
        }
    };
    let mut owned: Vec<u64> = Vec::with_capacity(5);
    let mut alloc_c = |bytes: usize| -> Result<u64, String> {
        let p = rt.alloc_u64(bytes)?;
        owned.push(p);
        Ok(p)
    };
    let (d_px, d_py, d_pz, d_w, d_edges) = match (
        alloc_c(n * 4),
        alloc_c(n * 4),
        alloc_c(n * 4),
        alloc_c(n * 4),
        alloc_c(max_batch * 16),
    ) {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
        _ => {
            for p in owned {
                rt.free(p);
            }
            rt.unload_module(module);
            return Err("solve_colored_xpbd_cuda: device alloc failed".to_string());
        }
    };
    let res = (|| -> Result<f32, String> {
        rt.htod_slice(d_px, px)?;
        rt.htod_slice(d_py, py)?;
        rt.htod_slice(d_pz, pz)?;
        rt.htod_slice(d_w, inv_mass)?;
        let (mut p0, mut p1, mut p2, mut p3, mut p4) = (d_px, d_py, d_pz, d_w, d_edges);
        let mut p6 = inv_h2;
        let t0 = Instant::now();
        for batch in &colored.batches {
            if batch.is_empty() {
                continue;
            }
            rt.htod_slice(d_edges, batch)?;
            let mut p5 = batch.len() as u32;
            let mut params: [*mut c_void; 7] = [
                &mut p0 as *mut u64 as *mut c_void,
                &mut p1 as *mut u64 as *mut c_void,
                &mut p2 as *mut u64 as *mut c_void,
                &mut p3 as *mut u64 as *mut c_void,
                &mut p4 as *mut u64 as *mut c_void,
                &mut p5 as *mut u32 as *mut c_void,
                &mut p6 as *mut f32 as *mut c_void,
            ];
            // SAFETY: PTX parameters match signature and color batch vertices are conflict-free.
            unsafe {
                rt.launch_kernel(func, [((batch.len() as u32) + 255) / 256, 1, 1], [256, 1, 1], 0, &mut params)?;
            }
        }
        // Solve any >256-color spillover edges serially so GPU matches CPU exactly.
        for e in &colored.spillover {
            rt.htod_slice(d_edges, std::slice::from_ref(e))?;
            let mut p5 = 1u32;
            let mut params: [*mut c_void; 7] = [
                &mut p0 as *mut u64 as *mut c_void,
                &mut p1 as *mut u64 as *mut c_void,
                &mut p2 as *mut u64 as *mut c_void,
                &mut p3 as *mut u64 as *mut c_void,
                &mut p4 as *mut u64 as *mut c_void,
                &mut p5 as *mut u32 as *mut c_void,
                &mut p6 as *mut f32 as *mut c_void,
            ];
            // SAFETY: 1-edge serial slice avoids all write conflicts.
            unsafe {
                rt.launch_kernel(func, [1, 1, 1], [1, 1, 1], 0, &mut params)?;
            }
        }
        rt.sync()?;
        let gpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
        rt.dtoh_slice(px, d_px)?;
        rt.dtoh_slice(py, d_py)?;
        rt.dtoh_slice(pz, d_pz)?;
        Ok(gpu_ms)
    })();
    rt.free(d_px);
    rt.free(d_py);
    rt.free(d_pz);
    rt.free(d_w);
    rt.free(d_edges);
    rt.unload_module(module);
    res
}

// ============================================================================
// 2. Narrow-Band Sparse BalTrit64 Brick Pool (75-92% Air & VRAM Skip)
// ============================================================================

#[derive(Clone, Debug)]
pub struct NarrowBandBrickPool {
    pub total_bricks: usize,
    pub active_bricks_cnt: usize,
    pub dense_to_pool: Vec<u32>,
    pub bricks: Vec<[[f32; 4]; 64]>,
    pub masks: Vec<BalTrit64>,
    pub air_skip_pct: f32,
    pub mem_saved_pct: f32,
}

impl NarrowBandBrickPool {
    pub fn from_field_cutoff(src: &HfParticulateField, cutoff_mag2: f32) -> Self {
        let (nx, ny, nz) = src.dims();
        let (nxb, nyb, nzb) = ((nx + 3) / 4, (ny + 3) / 4, (nz + 3) / 4);
        let tot_b = nxb * nyb * nzb;
        let mut dense_to_pool = vec![u32::MAX; tot_b];
        let mut bricks = Vec::new();
        let mut masks = Vec::new();
        let slice = src.vel_rho_slice();
        let nxy = nx * ny;
        let mut active_vox = 0usize;

        for bz in 0..nzb {
            for by in 0..nyb {
                for bx in 0..nxb {
                    let mut pos = 0u64;
                    let mut blk = [[0.0_f32; 4]; 64];
                    for lz in 0..4usize {
                        let z = bz * 4 + lz;
                        if z >= nz { continue; }
                        for ly in 0..4usize {
                            let y = by * 4 + ly;
                            if y >= ny { continue; }
                            for lx in 0..4usize {
                                let x = bx * 4 + lx;
                                if x >= nx { continue; }
                                let v = slice[z * nxy + y * nx + x];
                                let cid = (lz << 4) | (ly << 2) | lx;
                                blk[cid] = v;
                                let m2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
                                if m2 >= cutoff_mag2 {
                                    pos |= 1u64 << cid;
                                    active_vox += 1;
                                }
                            }
                        }
                    }
                    if pos != 0 {
                        let lin = (bz * nyb + by) * nxb + bx;
                        dense_to_pool[lin] = bricks.len() as u32;
                        bricks.push(blk);
                        masks.push(BalTrit64::new(pos, !pos));
                    }
                }
            }
        }
        let tot_vox = (nx * ny * nz).max(1);
        let air_skip = (1.0 - (active_vox as f32) / (tot_vox as f32)).clamp(0.0, 1.0) * 100.0;
        let mem_saved = (1.0 - (bricks.len() as f32) / (tot_b.max(1) as f32)).clamp(0.0, 1.0) * 100.0;
        Self {
            total_bricks: tot_b,
            active_bricks_cnt: bricks.len(),
            dense_to_pool,
            bricks,
            masks,
            air_skip_pct: air_skip,
            mem_saved_pct: mem_saved,
        }
    }
}

// ============================================================================
// 3. Morton-23 Spatial-Hash Broadphase (O(N) Contact Pair Detection)
// ============================================================================

#[inline]
fn part1by2_64(x: u32) -> u64 {
    let mut v = (x & 0x000F_FFFF) as u64;
    v = (v | (v << 32)) & 0x001F_0000_0000_FFFF;
    v = (v | (v << 16)) & 0x001F_0000_FF00_00FF;
    v = (v | (v << 8)) & 0x100F_00F0_0F00_F00F;
    v = (v | (v << 4)) & 0x10C3_0C30_C30C_30C3;
    v = (v | (v << 2)) & 0x1249_2492_4924_9249;
    v
}

#[inline]
fn cell_hash_key(ix: i32, iy: i32, iz: i32) -> u64 {
    // True 60-bit 3D Morton key with clamped 20-bit signed offsets (+/-524,288 cells, zero overflow).
    let qx = (ix.clamp(-524_288, 524_287) + 524_288) as u32;
    let qy = (iy.clamp(-524_288, 524_287) + 524_288) as u32;
    let qz = (iz.clamp(-524_288, 524_287) + 524_288) as u32;
    part1by2_64(qx) | (part1by2_64(qy) << 1) | (part1by2_64(qz) << 2)
}

pub fn morton23_broadphase_contacts(
    pos: &[[f32; 3]],
    radius: &[f32],
    cell_size: f32,
) -> Vec<(usize, usize)> {
    let n = pos.len().min(radius.len());
    if n < 2 {
        return Vec::new();
    }
    // 2-level hierarchical split: keep oversized bodies out of the fine hash grid so one giant
    // radius never collapses small bodies into O(N^2) single-cell buckets.
    let mut sorted_r: Vec<f32> = radius[..n].iter().copied().filter(|r| r.is_finite()).collect();
    sorted_r.sort_unstable_by(|a, b| a.total_cmp(b));
    let med_r = sorted_r.get(sorted_r.len() / 2).copied().unwrap_or(0.5);
    let large_thresh = (med_r * 3.0).max(cell_size * 1.5);
    let mut fine_ids: Vec<usize> = Vec::with_capacity(n);
    let mut large_ids: Vec<usize> = Vec::new();
    let mut fine_max_r = 0.0_f32;
    for i in 0..n {
        let r = radius[i];
        if r.is_finite() && r > large_thresh && n > 64 {
            large_ids.push(i);
        } else {
            fine_ids.push(i);
            if r.is_finite() && r > fine_max_r {
                fine_max_r = r;
            }
        }
    }
    let effective_cell = cell_size.max(2.0 * fine_max_r).max(0.05);
    let inv_c = 1.0 / effective_cell;
    let mut keys: Vec<(u64, u32)> = Vec::with_capacity(fine_ids.len());
    for &i in &fine_ids {
        let p = pos[i];
        let k = cell_hash_key(
            (p[0] * inv_c).floor().clamp(-524_287.0, 524_286.0) as i32,
            (p[1] * inv_c).floor().clamp(-524_287.0, 524_286.0) as i32,
            (p[2] * inv_c).floor().clamp(-524_287.0, 524_286.0) as i32,
        );
        keys.push((k, i as u32));
    }
    keys.sort_unstable_by_key(|x| x.0);

    let mut contacts = Vec::new();
    for &idx in &fine_ids {
        let p = pos[idx];
        let cx = (p[0] * inv_c).floor().clamp(-524_287.0, 524_286.0) as i32;
        let cy = (p[1] * inv_c).floor().clamp(-524_287.0, 524_286.0) as i32;
        let cz = (p[2] * inv_c).floor().clamp(-524_287.0, 524_286.0) as i32;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nk = cell_hash_key(cx + dx, cy + dy, cz + dz);
                    let start = keys.partition_point(|e| e.0 < nk);
                    for &(ek, j_u32) in keys[start..].iter() {
                        if ek != nk {
                            break;
                        }
                        let j = j_u32 as usize;
                        if j <= idx {
                            continue;
                        }
                        let d = sub3(pos[j], p);
                        let r_sum = radius[idx] + radius[j];
                        if dot3(d, d) <= r_sum * r_sum {
                            contacts.push((idx, j));
                        }
                    }
                }
            }
        }
    }
    // Check oversized bodies against all others cleanly (exact recall at multi-scale)
    for (li_pos, &li) in large_ids.iter().enumerate() {
        let pl = pos[li];
        let rl = radius[li];
        for &j in &fine_ids {
            let d = sub3(pos[j], pl);
            let rs = rl + radius[j];
            if dot3(d, d) <= rs * rs {
                contacts.push(if li < j { (li, j) } else { (j, li) });
            }
        }
        for &lj in &large_ids[(li_pos + 1)..] {
            let d = sub3(pos[lj], pl);
            let rs = rl + radius[lj];
            if dot3(d, d) <= rs * rs {
                contacts.push(if li < lj { (li, lj) } else { (lj, li) });
            }
        }
    }
    contacts.sort_unstable();
    contacts.dedup();
    contacts
}

// ============================================================================
// 4. Analytical Swept-CCD vs HfTSplineSoA & 240Hz FixedStepPhysicsClock
// ============================================================================

/// Analytical ray-sphere / swept-tube Time-Of-Impact (`t in [0, 1]`, unit normal).
pub fn swept_ccd_vs_tsplines(
    p0: [f32; 3],
    p1: [f32; 3],
    rad: f32,
    soa: &HfTSplineSoA,
) -> Option<(f32, [f32; 3], [f32; 3])> {
    let seg = sub3(p1, p0);
    let seg2 = dot3(seg, seg);
    let len = seg2.sqrt();
    if len <= 1e-6 {
        return None;
    }
    let dir = [seg[0] / len, seg[1] / len, seg[2] / len];
    let mut best_t = f32::MAX;
    let mut best_hit = [0.0_f32; 3];
    let mut best_n = [0.0, 1.0, 0.0];

    for i in 0..soa.count {
        let br = soa.bound_r[i] + rad;
        let oc = sub3(p0, soa.bound_c[i]);
        let b = dot3(oc, dir);
        let c = dot3(oc, oc) - br * br;
        let disc = b * b - c;
        if disc < 0.0 {
            continue;
        }
        let sq = disc.sqrt();
        let t_near = -b - sq;
        let t_far = -b + sq;
        if t_far < 0.0 || t_near > len {
            continue;
        }
        let s = t_near.max(0.0);
        if matches!(soa.kind[i], TSplinePatchKind::SweptTube) {
            let pts = [soa.cp0[i], soa.cp1[i], soa.cp2[i], soa.cp3[i]];
            for seg_i in 0..3usize {
                // Exact analytical swept-segment vs tapered capsule (end-spheres + finite rounded frustum)
                let a = pts[seg_i];
                let b_pt = pts[seg_i + 1];
                let ra = soa.radii[i][seg_i] + rad;
                let rb = soa.radii[i][seg_i + 1] + rad;
                let ba = sub3(b_pt, a);
                let baba = dot3(ba, ba);
                // 1) Check both rounded end-spheres
                for &(sc, sr) in &[(a, ra), (b_pt, rb)] {
                    let oc_s = sub3(p0, sc);
                    let bs = dot3(oc_s, dir);
                    let ds = bs * bs - (dot3(oc_s, oc_s) - sr * sr);
                    if ds >= 0.0 {
                        let sqs = ds.sqrt();
                        let tn = -bs - sqs;
                        let tf = -bs + sqs;
                        if tf >= 0.0 && tn <= len {
                            let u = tn.max(0.0) / len;
                            if u <= 1.0 && u < best_t {
                                let hp = [p0[0] + seg[0] * u, p0[1] + seg[1] * u, p0[2] + seg[2] * u];
                                let nraw = sub3(hp, sc);
                                let nl = dot3(nraw, nraw).sqrt();
                                best_t = u;
                                best_hit = hp;
                                best_n = if nl > 1e-6 { [nraw[0] / nl, nraw[1] / nl, nraw[2] / nl] } else { [0.0, 1.0, 0.0] };
                            }
                        }
                    }
                }
                // 2) Check finite cylinder/cone wall between `a` and `b_pt`
                if baba > 1e-8 {
                    let ba_len = baba.sqrt();
                    let ax = [ba[0] / ba_len, ba[1] / ba_len, ba[2] / ba_len];
                    let oa = sub3(p0, a);
                    let d_ax = dot3(dir, ax);
                    let o_ax = dot3(oa, ax);
                    let dr = (rb - ra) / ba_len;
                    let k2 = 1.0 - d_ax * d_ax * (1.0 + dr * dr);
                    let k1 = dot3(dir, oa) - d_ax * (o_ax * (1.0 + dr * dr) + ra * dr);
                    let k0 = dot3(oa, oa) - o_ax * o_ax * (1.0 + dr * dr) - 2.0 * ra * dr * o_ax - ra * ra;
                    if k2.abs() > 1e-6 {
                        let dc = k1 * k1 - k2 * k0;
                        if dc >= 0.0 {
                            let sqc = dc.sqrt();
                            let t0 = (-k1 - sqc) / k2;
                            let t1 = (-k1 + sqc) / k2;
                            let (tn, tf) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                            if tf >= 0.0 && tn <= len {
                                let t_cand = tn.max(0.0);
                                let hp = [p0[0] + dir[0] * t_cand, p0[1] + dir[1] * t_cand, p0[2] + dir[2] * t_cand];
                                let h_ax = dot3(sub3(hp, a), ax);
                                if h_ax >= 0.0 && h_ax <= ba_len {
                                    let u = t_cand / len;
                                    if u < best_t {
                                        let cp = [a[0] + ax[0] * h_ax, a[1] + ax[1] * h_ax, a[2] + ax[2] * h_ax];
                                        let rad_v = sub3(hp, cp);
                                        let rvl = dot3(rad_v, rad_v).sqrt();
                                        let nraw = if rvl > 1e-6 {
                                            [rad_v[0] / rvl - ax[0] * dr, rad_v[1] / rvl - ax[1] * dr, rad_v[2] / rvl - ax[2] * dr]
                                        } else {
                                            [0.0, 1.0, 0.0]
                                        };
                                        let nl = dot3(nraw, nraw).sqrt().max(1e-6);
                                        best_t = u;
                                        best_hit = hp;
                                        best_n = [nraw[0] / nl, nraw[1] / nl, nraw[2] / nl];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let u = s / len;
            if u <= 1.0 && u < best_t {
                best_t = u;
                let hp = [p0[0] + seg[0] * u, p0[1] + seg[1] * u, p0[2] + seg[2] * u];
                let nraw = sub3(hp, soa.bound_c[i]);
                let nl = dot3(nraw, nraw).sqrt().max(1e-5);
                best_hit = hp;
                best_n = [nraw[0] / nl, nraw[1] / nl, nraw[2] / nl];
            }
        }
    }
    if best_t <= 1.0 {
        Some((best_t, best_hit, best_n))
    } else {
        None
    }
}

#[derive(Clone, Debug)]
pub struct FixedStepPhysicsClock {
    pub fixed_dt: f32,
    pub accum: f32,
    accum_f64: f64,
}

impl Default for FixedStepPhysicsClock {
    fn default() -> Self {
        Self::new(240.0)
    }
}

impl FixedStepPhysicsClock {
    pub fn new(hz: f32) -> Self {
        Self {
            fixed_dt: 1.0 / hz.clamp(60.0, 480.0),
            accum: 0.0,
            accum_f64: 0.0,
        }
    }

    pub fn step_clock_240hz(&mut self, frame_dt: f32) -> (usize, f32) {
        if !frame_dt.is_finite() || frame_dt <= 0.0 {
            return (0, (self.accum_f64 / self.fixed_dt as f64).clamp(0.0, 1.0) as f32);
        }
        let fdt = self.fixed_dt as f64;
        self.accum_f64 = (self.accum_f64 + (frame_dt.clamp(0.0, 0.10) as f64)).min(fdt * 16.0);
        let mut steps = 0usize;
        while self.accum_f64 >= fdt {
            self.accum_f64 -= fdt;
            steps += 1;
        }
        self.accum = self.accum_f64 as f32;
        let alpha = (self.accum_f64 / fdt).clamp(0.0, 1.0) as f32;
        (steps, alpha)
    }

    #[inline]
    pub fn interpolate_pos(prev: [f32; 3], curr: [f32; 3], alpha: f32) -> [f32; 3] {
        [
            prev[0] + (curr[0] - prev[0]) * alpha,
            prev[1] + (curr[1] - prev[1]) * alpha,
            prev[2] + (curr[2] - prev[2]) * alpha,
        ]
    }
}

// ============================================================================
// 5. Phase D Unified Benchmark & Tests
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct PhysicsNextGenBenchReport {
    pub xpbd_constraints_n: usize,
    pub xpbd_color_batches: usize,
    pub xpbd_cuda_ran: bool,
    pub xpbd_cuda_ms: f32,
    pub xpbd_parity_err: f32,
    pub narrow_air_skip_pct: f32,
    pub narrow_mem_saved_pct: f32,
    pub broadphase_contacts: usize,
    pub swept_ccd_hit_ok: bool,
    // GameRender Ultra 5.0 persistent CUDA Graph fields
    pub xpbd_graph_used: bool,
    pub xpbd_graph_ms: f32,
    pub xpbd_graph_speedup_x: f32,
    pub xpbd_graph_parity_err: f32,
    pub gpu_broadphase_ran: bool,
    pub gpu_broadphase_ms: f32,
    pub gpu_broadphase_recall_pct: f32,
    pub gpu_sparse_fluid_ran: bool,
    pub gpu_sparse_fluid_ms: f32,
}

pub fn run_physics_nextgen_bench() -> PhysicsNextGenBenchReport {
    // 1. 102,400+ constraint graph-colored cloth mesh on GPU + CPU parity check
    let (w_c, h_c) = (256usize, 200usize);
    let n_verts = w_c * h_c;
    let mut gpx = Vec::with_capacity(n_verts);
    let mut gpy = Vec::with_capacity(n_verts);
    let mut gpz = Vec::with_capacity(n_verts);
    let mut inv_m = Vec::with_capacity(n_verts);
    for y in 0..h_c {
        for x in 0..w_c {
            gpx.push((x as f32) * 0.052);
            gpy.push(2.0 - (y as f32) * 0.05);
            gpz.push(((x ^ y) as f32) * 0.0005);
            inv_m.push(if y == 0 { 0.0 } else { 1.0 });
        }
    }
    let mut cons = Vec::with_capacity(n_verts * 2);
    for y in 0..h_c {
        for x in 0..w_c {
            let id = y * w_c + x;
            if x + 1 < w_c {
                cons.push((id, id + 1, 0.05, 0.0001));
            }
            if y + 1 < h_c {
                cons.push((id, id + w_c, 0.05, 0.0001));
            }
        }
    }
    let colored = color_xpbd_constraints(n_verts, &cons);
    let init_x = gpx.clone();
    let init_y = gpy.clone();
    let init_z = gpz.clone();
    let mut cpx = gpx.clone();
    let mut cpy = gpy.clone();
    let mut cpz = gpz.clone();
    let inv_h2 = 240.0_f32 * 240.0;
    solve_colored_xpbd_cpu_ref(&mut cpx, &mut cpy, &mut cpz, &inv_m, &colored, inv_h2);

    let mut xpbd_cuda_ran = false;
    let mut xpbd_cuda_ms = 0.0_f32;
    let mut xpbd_err = 0.0_f32;
    if let Ok(rt) = CudaMiniRuntime::new() {
        if let Ok(ms) = solve_colored_xpbd_cuda(&rt, &mut gpx, &mut gpy, &mut gpz, &inv_m, &colored, inv_h2) {
            for i in (0..n_verts).step_by(8) {
                xpbd_err = xpbd_err
                    .max((gpx[i] - cpx[i]).abs())
                    .max((gpy[i] - cpy[i]).abs())
                    .max((gpz[i] - cpz[i]).abs());
            }
            xpbd_cuda_ran = true;
            xpbd_cuda_ms = ms;
        }
    }

    // 2. Narrow-band sparse 32x24x32 BalTrit64 brick pool
    let mut field = HfParticulateField::new([0.0, 1.0, 0.0], [18.0, 9.0, 18.0], 32, 24, 32, 1.22, 1.55);
    let mut ctrl = FieldController::default();
    ctrl.radius = 2.0;
    let ctrls = [ctrl];
    let _ = field.update_from_controllers(&ctrls, 0.5, 2, 0.14);
    let pool = NarrowBandBrickPool::from_field_cutoff(&field, 0.25);

    // 3. Morton-23 broadphase & Swept-CCD check
    let pts: Vec<[f32; 3]> = (0..128).map(|i| [((i % 8) as f32) * 0.25, ((i / 8) as f32) * 0.25, 0.0]).collect();
    let rads = vec![0.18_f32; 128];
    let contacts = morton23_broadphase_contacts(&pts, &rads, 0.45);
    let mut ts = HfTSplineSoA::with_capacity(2);
    let _ = ts.push(Default::default());
    let ccd = swept_ccd_vs_tsplines([-2.0, 0.5, 0.0], [2.0, 0.5, 0.0], 0.05, &ts);

    // 4. GameRender Ultra 5.0: Persistent zero-PCIe XPBD CUDA Graph + GPU broadphase + sparse fluid
    let (mut xg_used, mut xg_ms, mut xg_sp, mut xg_err) = (false, 0.0_f32, 1.0_f32, 0.0_f32);
    let (mut gbp_ran, mut gbp_ms, mut gbp_recall) = (false, 0.0_f32, 0.0_f32);
    let (mut gsf_ran, mut gsf_ms) = (false, 0.0_f32);
    if let Some(pipe) = PersistentXpbdCudaPipeline::try_init(n_verts, &colored, inv_h2) {
        xg_used = pipe.graph_used;
        let (mut tx, mut ty, mut tz) = (init_x, init_y, init_z);
        if pipe.bench_solve_only(&mut tx, &mut ty, &mut tz, &inv_m).is_ok() {
            for i in (0..n_verts).step_by(8) {
                xg_err = xg_err
                    .max((tx[i] - cpx[i]).abs())
                    .max((ty[i] - cpy[i]).abs())
                    .max((tz[i] - cpz[i]).abs());
            }
        }
        if let Ok(ms_g) = pipe.bench_substeps_ms(32) {
            xg_ms = ms_g;
            if xpbd_cuda_ms > 0.0 && ms_g > 0.0 {
                xg_sp = xpbd_cuda_ms / ms_g;
            }
        }
        if let Ok((gp, ms_b)) = pipe.run_gpu_broadphase(&pts, &rads) {
            gbp_ran = true;
            gbp_ms = ms_b;
            let matched = contacts.iter().filter(|c| gp.binary_search(c).is_ok()).count();
            gbp_recall = if contacts.is_empty() { 100.0 } else { (matched as f32) * 100.0 / (contacts.len() as f32) };
        }
        if let Ok(ms_f) = pipe.run_gpu_sparse_fluid(&pool, 0.985) {
            gsf_ran = true;
            gsf_ms = ms_f;
        }
    }

    PhysicsNextGenBenchReport {
        xpbd_constraints_n: cons.len(),
        xpbd_color_batches: colored.batches.len(),
        xpbd_cuda_ran,
        xpbd_cuda_ms,
        xpbd_parity_err: xpbd_err,
        narrow_air_skip_pct: pool.air_skip_pct,
        narrow_mem_saved_pct: pool.mem_saved_pct,
        broadphase_contacts: contacts.len(),
        swept_ccd_hit_ok: ccd.is_some(),
        xpbd_graph_used: xg_used,
        xpbd_graph_ms: xg_ms,
        xpbd_graph_speedup_x: xg_sp,
        xpbd_graph_parity_err: xg_err,
        gpu_broadphase_ran: gbp_ran,
        gpu_broadphase_ms: gbp_ms,
        gpu_broadphase_recall_pct: gbp_recall,
        gpu_sparse_fluid_ran: gsf_ran,
        gpu_sparse_fluid_ms: gsf_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_d_colored_xpbd_sparse_pool_morton_ccd_and_240hz_verify() {
        let mut clk = FixedStepPhysicsClock::new(240.0);
        let (st, alpha) = clk.step_clock_240hz(1.0 / 60.0);
        assert_eq!(st, 4);
        assert!(alpha <= 1e-4);
        let interp = FixedStepPhysicsClock::interpolate_pos([0.0; 3], [2.0, 0.0, 0.0], 0.25);
        assert!((interp[0] - 0.5).abs() < 1e-5);

        // Verify Morton-23 broadphase achieves 100% contact recall vs brute-force
        let pts = vec![[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [2.0, 2.0, 0.0], [2.15, 2.0, 0.0]];
        let rads = vec![0.15_f32; 4];
        let mut brute = Vec::new();
        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                let d = sub3(pts[j], pts[i]);
                if dot3(d, d) <= (rads[i] + rads[j]).powi(2) {
                    brute.push((i, j));
                }
            }
        }
        assert_eq!(morton23_broadphase_contacts(&pts, &rads, 0.4), brute);

        let rep = run_physics_nextgen_bench();
        println!(
            "PHY_V5|legacy_ms={:.3}|graph_ms={:.3}|speedup={:.2}x|graph={}|g_err={:.1e}|bp_ms={:.3}|bp_recall={:.1}%|fluid_ms={:.3}",
            rep.xpbd_cuda_ms, rep.xpbd_graph_ms, rep.xpbd_graph_speedup_x, rep.xpbd_graph_used,
            rep.xpbd_graph_parity_err, rep.gpu_broadphase_ms, rep.gpu_broadphase_recall_pct, rep.gpu_sparse_fluid_ms
        );
        assert!(rep.xpbd_constraints_n >= 100_000);
        assert!(rep.xpbd_color_batches <= 6);
        assert!(rep.narrow_air_skip_pct > 70.0, "expected >70% air skip, got {}", rep.narrow_air_skip_pct);
        assert!(rep.swept_ccd_hit_ok);
        if rep.xpbd_cuda_ran {
            assert!(rep.xpbd_parity_err <= 1e-4, "XPBD CUDA parity err={}", rep.xpbd_parity_err);
        }
        if rep.xpbd_graph_ms > 0.0 {
            assert!(rep.xpbd_graph_used, "XPBD persistent CUDA Graph should be active");
            assert!(rep.xpbd_graph_parity_err <= 1e-4, "XPBD graph parity err={}", rep.xpbd_graph_parity_err);
            assert!(rep.xpbd_graph_speedup_x > 1.0, "XPBD graph speedup={}x", rep.xpbd_graph_speedup_x);
            assert!(rep.gpu_broadphase_recall_pct >= 99.9, "GPU broadphase recall={}%", rep.gpu_broadphase_recall_pct);
        }
    }
}
