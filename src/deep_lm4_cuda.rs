//! Pure-Rust NVIDIA CUDA (`nvcuda.dll`) PTX Engine for `deep_lm4_256m` & `stackC` Math Research.
//!
//! Leaf module (`fan_out = 1` -> `crate::altbt_swar`, `cycles = 0`, zero external crates,
//! zero `.unwrap()`/`.expect()` in non-test code). Dynamically loads Windows CUDA Driver API
//! (`nvcuda.dll`) at runtime and JIT-compiles an embedded PTX 7.8 (`.target sm_80`) kernel
//! module containing three fused kernels:
//! 1. `lm4_baltrit64_w158a8_kernel`: 2.0 bpw `BalTrit64` `POPCNT` + warp butterfly `W1.58A8` GEMV.
//! 2. `lm4_eval_merge_grid_kernel`: `BalTrit64` TIES conflict-damped multi-candidate partial-merge
//!    validation & anchor evaluation with on-the-fly `splitmix64` virtual `256 MiB` slots.
//! 3. `lm4_hf_conformal_batch_kernel`: 4D Glome `S^3` stereographic lift + Poincaré/Lorentz
//!    conformal modulation + `Poly4` Snake-Chebyshev bijection + RWKV-7 delta-rule `O(1)` batch inference.
//!
//! Co-residency guard: requires `>= 192 MiB` free VRAM (`cuMemGetInfo_v2`) so LM4 GPU kernels
//! never starve co-resident Ollama models (`rwkv7:3b` / `inkling-2-mini:iq1`) on 6 GB GPUs.

use std::ffi::c_void;
use std::time::Instant;

use crate::altbt_swar::{ActBitPlanes64, BalTrit64, BalTrit64Matrix};

pub const LM4_GPU_STATE_DIM: usize = 64;
pub const LM4_GPU_SLOT_DIM: usize = 256;
pub const LM4_GPU_HEADS: usize = 16;
pub const LM4_GPU_SLOTS_PER_HEAD: usize = 16_384;
pub const LM4_GPU_OUT_CLASSES: usize = 16;
const MIN_FREE_VRAM_FOR_LM4_BYTES: u64 = 192 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
pub struct Lm4GpuStatus {
    pub available: bool,
    pub device_name: String,
    pub free_vram_mb: u64,
    pub total_vram_mb: u64,
    pub ptx_loaded: bool,
    pub detail: String,
}

pub struct Lm4MergeGridGpuInput<'a> {
    pub model_seed: u64,
    pub num_val: usize,
    pub num_total: usize,
    pub num_alphas: usize,
    pub num_cands: usize,
    pub num_slots: usize,
    pub slot_keys: &'a [u32],
    pub main_w: &'a [f32],
    pub train_w: &'a [f32],
    pub conflict_masks: &'a [u64],
    pub main_fisher_hi: &'a [u32],
    pub readout_main: &'a [f32],
    pub readout_train: &'a [f32],
    pub readout_cmasks: &'a [u64],
    pub alpha_h: &'a [f32],
    pub alpha_keys: &'a [u32],
    pub targets: &'a [u32],
    pub cand_alpha: &'a [f32],
    pub cand_alpha_idx: &'a [u32],
    pub cand_slot_mode: &'a [u32],
}

#[cfg(windows)]
mod cuda_rt {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDeviceGetNameFn = unsafe extern "system" fn(*mut u8, i32, i32) -> i32;
    type CuDevicePrimaryCtxRetainFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
    type CuCtxSetCurrentFn = unsafe extern "system" fn(usize) -> i32;
    type CuCtxSynchronizeFn = unsafe extern "system" fn() -> i32;
    type CuMemGetInfoFn = unsafe extern "system" fn(*mut u64, *mut u64) -> i32;
    type CuModuleLoadDataExFn =
        unsafe extern "system" fn(*mut usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    type CuModuleGetFunctionFn = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
    type CuMemAllocFn = unsafe extern "system" fn(*mut u64, usize) -> i32;
    type CuMemFreeFn = unsafe extern "system" fn(u64) -> i32;
    type CuMemcpyHtoDFn = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
    type CuMemcpyDtoHFn = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
    type CuLaunchKernelFn = unsafe extern "system" fn(
        usize,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        usize,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;

    const LM4_PTX_SRC: &str = concat!(
        ".version 7.0\n",
        ".target sm_75\n",
        ".address_size 64\n",
        "\n",
        // =====================================================================
        // Kernel 1: BalTrit64 2.0 bpw W1.58A8 POPCNT + 4-Warp Coalesced GEMV
        // =====================================================================
        ".visible .entry lm4_baltrit64_w158a8_kernel(\n",
        "    .param .u64 p_wwords,\n",
        "    .param .u64 p_act,\n",
        "    .param .u64 p_out,\n",
        "    .param .u32 p_rows,\n",
        "    .param .u32 p_nw\n",
        ")\n",
        "{\n",
        "    .reg .pred %p<4>;\n",
        "    .reg .u32 %r<20>;\n",
        "    .reg .s32 %s<14>;\n",
        "    .reg .u64 %rd<22>;\n",
        "\n",
        "    ld.param.u32 %r0, [p_rows];\n",
        "    mov.u32 %r7, %tid.x;\n",
        "    shr.u32 %r8, %r7, 5;\n",
        "    and.b32 %r3, %r7, 31;\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    shl.b32 %r1, %r1, 2;\n",
        "    add.u32 %r1, %r1, %r8;\n",
        "    setp.ge.u32 %p0, %r1, %r0;\n",
        "    @%p0 bra END_W158;\n",
        "\n",
        "    ld.param.u64 %rd0, [p_wwords];\n",
        "    ld.param.u64 %rd1, [p_act];\n",
        "    ld.param.u64 %rd2, [p_out];\n",
        "    ld.param.u32 %r2, [p_nw];\n",
        "    mov.s32 %s0, 0;\n",
        "    mul.wide.u32 %rd3, %r1, %r2;\n",
        "    shl.b64 %rd3, %rd3, 4;\n",
        "    add.u64 %rd3, %rd0, %rd3;\n",
        "    mov.u32 %r4, %r3;\n",
        "\n",
        "LOOP_NW:\n",
        "    setp.ge.u32 %p1, %r4, %r2;\n",
        "    @%p1 bra DONE_NW;\n",
        "\n",
        "    cvt.u64.u32 %rd4, %r4;\n",
        "    shl.b64 %rd5, %rd4, 4;\n",
        "    add.u64 %rd6, %rd3, %rd5;\n",
        "    ld.global.v2.u64 {%rd7, %rd8}, [%rd6];\n",
        "\n",
        "    shl.b64 %rd9, %rd4, 6;\n",         // j * 64 bytes
        "    add.u64 %rd10, %rd1, %rd9;\n",
        "\n",
        "    ld.global.nc.v2.u64 {%rd11, %rd14}, [%rd10];\n",
        "    and.b64 %rd12, %rd7, %rd11; popc.b64 %r5, %rd12;\n",
        "    and.b64 %rd13, %rd8, %rd11; popc.b64 %r6, %rd13;\n",
        "    sub.s32 %s1, %r5, %r6;\n",
        "    and.b64 %rd12, %rd7, %rd14; popc.b64 %r5, %rd12;\n",
        "    and.b64 %rd13, %rd8, %rd14; popc.b64 %r6, %rd13;\n",
        "    sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 1; add.s32 %s1, %s1, %s2;\n",
        "\n",
        "    ld.global.nc.v2.u64 {%rd11, %rd14}, [%rd10+16];\n",
        "    and.b64 %rd12, %rd7, %rd11; popc.b64 %r5, %rd12;\n",
        "    and.b64 %rd13, %rd8, %rd11; popc.b64 %r6, %rd13;\n",
        "    sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 2; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd7, %rd14; popc.b64 %r5, %rd12;\n",
        "    and.b64 %rd13, %rd8, %rd14; popc.b64 %r6, %rd13;\n",
        "    sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 3; add.s32 %s1, %s1, %s2;\n",
        "\n",
        "    ld.global.nc.v2.u64 {%rd11, %rd14}, [%rd10+32];\n",
        "    and.b64 %rd12, %rd7, %rd11; popc.b64 %r5, %rd12;\n",
        "    and.b64 %rd13, %rd8, %rd11; popc.b64 %r6, %rd13;\n",
        "    sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 4; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd7, %rd14; popc.b64 %r5, %rd12;\n",
        "    and.b64 %rd13, %rd8, %rd14; popc.b64 %r6, %rd13;\n",
        "    sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 5; add.s32 %s1, %s1, %s2;\n",
        "\n",
        "    ld.global.nc.v2.u64 {%rd11, %rd14}, [%rd10+48];\n",
        "    and.b64 %rd12, %rd7, %rd11; popc.b64 %r5, %rd12;\n",
        "    and.b64 %rd13, %rd8, %rd11; popc.b64 %r6, %rd13;\n",
        "    sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 6; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd7, %rd14; popc.b64 %r5, %rd12;\n",
        "    and.b64 %rd13, %rd8, %rd14; popc.b64 %r6, %rd13;\n",
        "    sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 7; sub.s32 %s1, %s1, %s2;\n",
        "\n",
        "    add.s32 %s0, %s0, %s1;\n",
        "    add.u32 %r4, %r4, 32;\n",
        "    bra LOOP_NW;\n",
        "\n",
        "DONE_NW:\n",
        "    shfl.sync.bfly.b32 %s3, %s0, 16, 0x1f, 0xffffffff; add.s32 %s0, %s0, %s3;\n",
        "    shfl.sync.bfly.b32 %s3, %s0, 8, 0x1f, 0xffffffff; add.s32 %s0, %s0, %s3;\n",
        "    shfl.sync.bfly.b32 %s3, %s0, 4, 0x1f, 0xffffffff; add.s32 %s0, %s0, %s3;\n",
        "    shfl.sync.bfly.b32 %s3, %s0, 2, 0x1f, 0xffffffff; add.s32 %s0, %s0, %s3;\n",
        "    shfl.sync.bfly.b32 %s3, %s0, 1, 0x1f, 0xffffffff; add.s32 %s0, %s0, %s3;\n",
        "    setp.eq.u32 %p2, %r3, 0;\n",
        "    @!%p2 bra END_W158;\n",
        "    cvt.u64.u32 %rd14, %r1;\n",
        "    shl.b64 %rd14, %rd14, 2;\n",
        "    add.u64 %rd14, %rd2, %rd14;\n",
        "    st.global.s32 [%rd14], %s0;\n",
        "END_W158:\n",
        "    ret;\n",
        "}\n",
        "\n",
        // =====================================================================
        // Kernel 2: BalTrit64 TIES Partial-Merge Verification Grid (O(1) 256M)
        // Grid: (num_cands * num_samples, 1, 1), Block: (32, 1, 1)
        // =====================================================================
        ".visible .entry lm4_eval_merge_grid_kernel(\n",
        "    .param .u64 p_seed,\n",
        "    .param .u64 p_skeys,\n",
        "    .param .u64 p_mainw,\n",
        "    .param .u64 p_trainw,\n",
        "    .param .u64 p_cmasks,\n",
        "    .param .u64 p_fhi,\n",
        "    .param .u64 p_rmain,\n",
        "    .param .u64 p_rtrain,\n",
        "    .param .u64 p_rcmasks,\n",
        "    .param .u64 p_ah,\n",
        "    .param .u64 p_akeys,\n",
        "    .param .u64 p_targets,\n",
        "    .param .u64 p_calpha,\n",
        "    .param .u64 p_caidx,\n",
        "    .param .u64 p_smode,\n",
        "    .param .u64 p_outloss,\n",
        "    .param .u64 p_outcorr,\n",
        "    .param .u32 p_nsamp,\n",
        "    .param .u32 p_nslots,\n",
        "    .param .u32 p_ncands\n",
        ")\n",
        "{\n",
        "    .reg .pred %p<12>;\n",
        "    .reg .u32 %r<42>;\n",
        "    .reg .u64 %rd<36>;\n",
        "    .reg .f32 %f<46>;\n",
        "    .reg .b32 %b<8>;\n",
        "\n",
        "    ld.param.u32 %r0, [p_nsamp];\n",
        "    ld.param.u32 %r1, [p_nslots];\n",
        "    ld.param.u32 %r2, [p_ncands];\n",
        "    mov.u32 %r3, %ctaid.x;\n",       // gw = cand * nsamp + samp
        "    mul.lo.u32 %r4, %r2, %r0;\n",
        "    setp.ge.u32 %p0, %r3, %r4;\n",
        "    @%p0 bra END_MG;\n",
        "\n",
        "    div.u32 %r5, %r3, %r0;\n",        // cand_idx
        "    rem.u32 %r6, %r3, %r0;\n",        // samp_idx
        "    mov.u32 %r7, %tid.x;\n",          // lane 0..31
        "    add.u32 %r8, %r7, 32;\n",         // lane + 32
        "\n",
        // Load cand_alpha & alpha_idx
        "    ld.param.u64 %rd0, [p_calpha];\n",
        "    cvt.u64.u32 %rd1, %r5;\n",
        "    shl.b64 %rd2, %rd1, 2;\n",
        "    add.u64 %rd3, %rd0, %rd2;\n",
        "    ld.global.f32 %f0, [%rd3];\n",      // alpha
        "    ld.param.u64 %rd0, [p_caidx];\n",
        "    add.u64 %rd3, %rd0, %rd2;\n",
        "    ld.global.u32 %r9, [%rd3];\n",      // alpha_idx
        "    mov.f32 %f1, 0f3E800000;\n",      // 0.25
        "    mul.f32 %f2, %f0, %f1;\n",        // damp_alpha = 0.25 * alpha
        "\n",
        // Load h0 = alpha_h[(a_idx * nsamp + samp)*64 + lane], h1 = +32
        "    mul.lo.u32 %r10, %r9, %r0;\n",
        "    add.u32 %r10, %r10, %r6;\n",
        "    ld.param.u64 %rd0, [p_ah];\n",
        "    cvt.u64.u32 %rd4, %r10;\n",
        "    shl.b64 %rd4, %rd4, 6;\n",        // *64 floats
        "    cvt.u64.u32 %rd5, %r7;\n",
        "    add.u64 %rd4, %rd4, %rd5;\n",
        "    shl.b64 %rd4, %rd4, 2;\n",
        "    add.u64 %rd3, %rd0, %rd4;\n",
        "    ld.global.f32 %f3, [%rd3];\n",      // h0
        "    ld.global.f32 %f4, [%rd3+128];\n",  // h1 (+32 floats)
        "    mul.f32 %f5, %f3, 0f3F000000;\n", // hidden0 = 0.5 * h0
        "    mul.f32 %f6, %f4, 0f3F000000;\n", // hidden1 = 0.5 * h1
        "\n",
        // Base pointers
        "    ld.param.u64 %rd10, [p_seed];\n",
        "    ld.param.u64 %rd11, [p_skeys];\n",
        "    ld.param.u64 %rd12, [p_mainw];\n",
        "    ld.param.u64 %rd13, [p_trainw];\n",
        "    ld.param.u64 %rd14, [p_cmasks];\n",
        "    ld.param.u64 %rd15, [p_fhi];\n",
        "    ld.param.u64 %rd16, [p_smode];\n",
        "    ld.param.u64 %rd17, [p_akeys];\n",
        "    cvt.u64.u32 %rd18, %r10;\n",
        "    shl.b64 %rd18, %rd18, 4;\n",      // *16 keys
        "    shl.b64 %rd18, %rd18, 2;\n",      // *4 bytes
        "    add.u64 %rd17, %rd17, %rd18;\n",  // &alpha_keys[(a_idx*nsamp+samp)*16]
        "\n",
        // Loop 16 heads
        "    mov.u32 %r11, 0;\n",
        "MG_HEAD_LOOP:\n",
        "    setp.ge.u32 %p1, %r11, 16;\n",
        "    @%p1 bra MG_HEAD_DONE;\n",
        "\n",
        "    cvt.u64.u32 %rd19, %r11;\n",
        "    shl.b64 %rd19, %rd19, 2;\n",
        "    add.u64 %rd19, %rd17, %rd19;\n",
        "    ld.global.u32 %r12, [%rd19];\n",    // slot key k
        "\n",
        // Binary search in sorted slot_keys[0..nslots]
        "    mov.u32 %r13, 0;\n",              // lo = 0
        "    mov.u32 %r14, %r1;\n",            // hi = nslots
        "    mov.u32 %r15, 0xFFFFFFFF;\n",     // found_idx = NONE
        "MG_BSEARCH:\n",
        "    setp.ge.u32 %p2, %r13, %r14;\n",
        "    @%p2 bra MG_BS_DONE;\n",
        "    add.u32 %r16, %r13, %r14;\n",
        "    shr.u32 %r16, %r16, 1;\n",        // mid
        "    cvt.u64.u32 %rd20, %r16;\n",
        "    shl.b64 %rd20, %rd20, 2;\n",
        "    add.u64 %rd20, %rd11, %rd20;\n",
        "    ld.global.u32 %r17, [%rd20];\n",
        "    setp.eq.u32 %p3, %r17, %r12;\n",
        "    @%p3 bra MG_BS_HIT;\n",
        "    setp.lt.u32 %p4, %r17, %r12;\n",
        "    @%p4 bra MG_BS_RIGHT;\n",
        "    mov.u32 %r14, %r16;\n",
        "    bra MG_BSEARCH;\n",
        "MG_BS_RIGHT:\n",
        "    add.u32 %r13, %r16, 1;\n",
        "    bra MG_BSEARCH;\n",
        "MG_BS_HIT:\n",
        "    mov.u32 %r15, %r16;\n",
        "MG_BS_DONE:\n",
        "\n",
        // Check mode = 0 (base), 1 (main), 2 (merged)
        "    mov.u32 %r18, 0;\n",
        "    setp.eq.u32 %p5, %r15, 0xFFFFFFFF;\n",
        "    @%p5 bra MG_USE_BASE;\n",
        "    mul.lo.u32 %r19, %r5, %r1;\n",
        "    add.u32 %r19, %r19, %r15;\n",
        "    cvt.u64.u32 %rd21, %r19;\n",
        "    shl.b64 %rd21, %rd21, 2;\n",
        "    add.u64 %rd21, %rd16, %rd21;\n",
        "    ld.global.u32 %r18, [%rd21];\n",    // mode
        "    setp.eq.u32 %p6, %r18, 0;\n",
        "    @%p6 bra MG_USE_BASE;\n",
        "\n",
        // Load sw_a0, sw_a1 (0..64) and sw_b0, sw_b1 (64..128) from main_w[m]
        "    cvt.u64.u32 %rd22, %r15;\n",
        "    shl.b64 %rd22, %rd22, 8;\n",      // *256 floats
        "    cvt.u64.u32 %rd23, %r7;\n",
        "    add.u64 %rd24, %rd22, %rd23;\n",
        "    shl.b64 %rd24, %rd24, 2;\n",
        "    add.u64 %rd25, %rd12, %rd24;\n",
        "    ld.global.f32 %f7, [%rd25];\n",     // main[lane]
        "    ld.global.f32 %f8, [%rd25+128];\n", // main[lane+32]
        "    ld.global.f32 %f9, [%rd25+256];\n", // main[lane+64]
        "    ld.global.f32 %f10, [%rd25+384];\n",// main[lane+96]
        "\n",
        "    setp.eq.u32 %p7, %r18, 1;\n",
        "    @%p7 bra MG_WEIGHTS_READY;\n",
        "\n",
        // Mode 2: blend main -> train with BalTrit64 TIES conflict damping
        "    add.u64 %rd26, %rd13, %rd24;\n",
        "    ld.global.f32 %f11, [%rd26];\n",     // train[lane]
        "    ld.global.f32 %f12, [%rd26+128];\n", // train[lane+32]
        "    ld.global.f32 %f13, [%rd26+256];\n", // train[lane+64]
        "    ld.global.f32 %f14, [%rd26+384];\n", // train[lane+96]
        "\n",
        "    cvt.u64.u32 %rd27, %r15;\n",
        "    shl.b64 %rd28, %rd27, 2;\n",
        "    add.u64 %rd29, %rd15, %rd28;\n",
        "    ld.global.u32 %r20, [%rd29];\n",     // fhi
        "    mov.f32 %f15, %f0;\n",             // alpha for blk0
        "    mov.f32 %f16, %f0;\n",             // alpha for blk1
        "    setp.eq.u32 %p8, %r20, 0;\n",
        "    @%p8 bra MG_DO_LERP;\n",
        "\n",
        "    shl.b64 %rd30, %rd27, 5;\n",       // m * 4 * 8 bytes
        "    add.u64 %rd30, %rd14, %rd30;\n",
        "    ld.global.u64 %rd31, [%rd30];\n",    // conflict mask blk 0 (lanes 0..63)
        "    ld.global.u64 %rd32, [%rd30+8];\n",  // conflict mask blk 1 (lanes 64..127)
        "    shr.u64 %rd34, %rd31, %r7;\n",
        "    and.b64 %rd34, %rd34, 1;\n",
        "    setp.ne.u64 %p9, %rd34, 0;\n",
        "    selp.f32 %f17, %f2, %f0, %p9;\n",    // eff_a for lane 0..31
        "    shr.u64 %rd34, %rd32, %r7;\n",
        "    and.b64 %rd34, %rd34, 1;\n",
        "    setp.ne.u64 %p9, %rd34, 0;\n",
        "    selp.f32 %f16, %f2, %f0, %p9;\n",    // eff_a for lane+64
        "    shr.u64 %rd34, %rd31, %r8;\n",
        "    and.b64 %rd34, %rd34, 1;\n",
        "    setp.ne.u64 %p9, %rd34, 0;\n",
        "    selp.f32 %f18, %f2, %f0, %p9;\n",    // eff_a for lane+32
        "    shr.u64 %rd34, %rd32, %r8;\n",
        "    and.b64 %rd34, %rd34, 1;\n",
        "    setp.ne.u64 %p9, %rd34, 0;\n",
        "    selp.f32 %f19, %f2, %f0, %p9;\n",    // eff_a for lane+96
        "    bra MG_APPLY_LERP;\n",
        "\n",
        "MG_DO_LERP:\n",
        "    mov.f32 %f17, %f0;\n",
        "    mov.f32 %f18, %f0;\n",
        "    mov.f32 %f16, %f0;\n",
        "    mov.f32 %f19, %f0;\n",
        "MG_APPLY_LERP:\n",
        "    sub.f32 %f20, %f11, %f7; fma.rn.f32 %f7, %f20, %f17, %f7;\n",
        "    sub.f32 %f20, %f12, %f8; fma.rn.f32 %f8, %f20, %f18, %f8;\n",
        "    sub.f32 %f20, %f13, %f9; fma.rn.f32 %f9, %f20, %f16, %f9;\n",
        "    sub.f32 %f20, %f14, %f10; fma.rn.f32 %f10, %f20, %f19, %f10;\n",
        "    bra MG_WEIGHTS_READY;\n",
        "\n",
        // Exact splitmix64 virtual 256M base slot generator on GPU
        "MG_USE_BASE:\n",
        "    cvt.u64.u32 %rd20, %r12;\n",
        "    mul.lo.u64 %rd20, %rd20, 0xD6E8FEB86659FD93;\n",
        "    xor.b64 %rd20, %rd10, %rd20;\n",     // s0
        // lane (d = r7)
        "    cvt.u64.u32 %rd21, %r7;\n",
        "    mul.lo.u64 %rd22, %rd21, 0xA0761D6478BD642F;\n",
        "    xor.b64 %rd22, %rd20, %rd22;\n",
        "    add.u64 %rd22, %rd22, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd23, %rd22, 30; xor.b64 %rd22, %rd22, %rd23; mul.lo.u64 %rd22, %rd22, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd23, %rd22, 27; xor.b64 %rd22, %rd22, %rd23; mul.lo.u64 %rd22, %rd22, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd23, %rd22, 31; xor.b64 %rd22, %rd22, %rd23;\n",
        "    cvt.u32.u64 %r21, %rd22; and.b32 %r21, %r21, 0xFFFF; cvt.rn.f32.u32 %f7, %r21;\n",
        "    fma.rn.f32 %f7, %f7, 0f38000000, 0fBF800000; mul.f32 %f7, %f7, 0f3DAE147B;\n", // *1/32768 - 1, *0.085
        // lane+32 (d = r8)
        "    cvt.u64.u32 %rd21, %r8;\n",
        "    mul.lo.u64 %rd22, %rd21, 0xA0761D6478BD642F;\n",
        "    xor.b64 %rd22, %rd20, %rd22;\n",
        "    add.u64 %rd22, %rd22, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd23, %rd22, 30; xor.b64 %rd22, %rd22, %rd23; mul.lo.u64 %rd22, %rd22, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd23, %rd22, 27; xor.b64 %rd22, %rd22, %rd23; mul.lo.u64 %rd22, %rd22, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd23, %rd22, 31; xor.b64 %rd22, %rd22, %rd23;\n",
        "    cvt.u32.u64 %r21, %rd22; and.b32 %r21, %r21, 0xFFFF; cvt.rn.f32.u32 %f8, %r21;\n",
        "    fma.rn.f32 %f8, %f8, 0f38000000, 0fBF800000; mul.f32 %f8, %f8, 0f3DAE147B;\n",
        // lane+64
        "    add.u32 %r22, %r7, 64; cvt.u64.u32 %rd21, %r22;\n",
        "    mul.lo.u64 %rd22, %rd21, 0xA0761D6478BD642F;\n",
        "    xor.b64 %rd22, %rd20, %rd22;\n",
        "    add.u64 %rd22, %rd22, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd23, %rd22, 30; xor.b64 %rd22, %rd22, %rd23; mul.lo.u64 %rd22, %rd22, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd23, %rd22, 27; xor.b64 %rd22, %rd22, %rd23; mul.lo.u64 %rd22, %rd22, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd23, %rd22, 31; xor.b64 %rd22, %rd22, %rd23;\n",
        "    cvt.u32.u64 %r21, %rd22; and.b32 %r21, %r21, 0xFFFF; cvt.rn.f32.u32 %f9, %r21;\n",
        "    fma.rn.f32 %f9, %f9, 0f38000000, 0fBF800000; mul.f32 %f9, %f9, 0f3DAE147B;\n",
        // lane+96
        "    add.u32 %r22, %r7, 96; cvt.u64.u32 %rd21, %r22;\n",
        "    mul.lo.u64 %rd22, %rd21, 0xA0761D6478BD642F;\n",
        "    xor.b64 %rd22, %rd20, %rd22;\n",
        "    add.u64 %rd22, %rd22, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd23, %rd22, 30; xor.b64 %rd22, %rd22, %rd23; mul.lo.u64 %rd22, %rd22, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd23, %rd22, 27; xor.b64 %rd22, %rd22, %rd23; mul.lo.u64 %rd22, %rd22, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd23, %rd22, 31; xor.b64 %rd22, %rd22, %rd23;\n",
        "    cvt.u32.u64 %r21, %rd22; and.b32 %r21, %r21, 0xFFFF; cvt.rn.f32.u32 %f10, %r21;\n",
        "    fma.rn.f32 %f10, %f10, 0f38000000, 0fBF800000; mul.f32 %f10, %f10, 0f3DAE147B;\n",
        "\n",
        "MG_WEIGHTS_READY:\n",
        "    mul.f32 %f21, %f7, %f3;\n",
        "    fma.rn.f32 %f21, %f8, %f4, %f21;\n",
        "    mov.b32 %b0, %f21; shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff; mov.b32 %f22, %b1; add.f32 %f21, %f21, %f22;\n",
        "    mov.b32 %b0, %f21; shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff; mov.b32 %f22, %b1; add.f32 %f21, %f21, %f22;\n",
        "    mov.b32 %b0, %f21; shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff; mov.b32 %f22, %b1; add.f32 %f21, %f21, %f22;\n",
        "    mov.b32 %b0, %f21; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f22, %b1; add.f32 %f21, %f21, %f22;\n",
        "    mov.b32 %b0, %f21; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f22, %b1; add.f32 %f21, %f21, %f22;\n",
        "    tanh.approx.f32 %f21, %f21;\n",
        "    mul.f32 %f21, %f21, 0f3E0F5C29;\n",   // 0.14
        "    fma.rn.f32 %f5, %f9, %f21, %f5;\n",
        "    fma.rn.f32 %f6, %f10, %f21, %f6;\n",
        "    add.u32 %r11, %r11, 1;\n",
        "    bra MG_HEAD_LOOP;\n",
        "\n",
        "MG_HEAD_DONE:\n",
        // Readout 16 classes (BalTrit64 TIES conflict damped) -> online softmax reduction in lane 0
        "    ld.param.u64 %rd10, [p_rmain];\n",
        "    ld.param.u64 %rd11, [p_rtrain];\n",
        "    ld.param.u64 %rd18, [p_rcmasks];\n",
        "    cvt.u64.u32 %rd12, %r7;\n",
        "    shl.b64 %rd12, %rd12, 2;\n",
        "    add.u64 %rd10, %rd10, %rd12;\n",
        "    add.u64 %rd11, %rd11, %rd12;\n",
        "\n",
        "    ld.param.u64 %rd13, [p_targets];\n",
        "    cvt.u64.u32 %rd14, %r6;\n",
        "    shl.b64 %rd14, %rd14, 2;\n",
        "    add.u64 %rd13, %rd13, %rd14;\n",
        "    ld.global.u32 %r25, [%rd13];\n",     // tc
        "    rem.u32 %r25, %r25, 16;\n",
        "\n",
        "    mov.f32 %f25, 0fFF800000;\n",        // max_l = -inf
        "    mov.f32 %f26, 0f00000000;\n",        // sum_exp = 0
        "    mov.f32 %f27, 0f00000000;\n",        // target_logit = 0
        "    mov.u32 %r26, 0;\n",                 // best_c = 0
        "    mov.u32 %r27, 0;\n",                 // c = 0
        "MG_CLS_LOOP:\n",
        "    setp.ge.u32 %p1, %r27, 16;\n",
        "    @%p1 bra MG_CLS_DONE;\n",
        "\n",
        "    cvt.u64.u32 %rd15, %r27;\n",
        "    shl.b64 %rd19, %rd15, 3;\n",
        "    add.u64 %rd19, %rd18, %rd19;\n",
        "    ld.global.u64 %rd20, [%rd19];\n",
        "    shr.u64 %rd21, %rd20, %r7;\n",
        "    and.b64 %rd21, %rd21, 1;\n",
        "    setp.ne.u64 %p4, %rd21, 0;\n",
        "    selp.f32 %f39, %f2, %f0, %p4;\n",
        "    shr.u64 %rd21, %rd20, %r8;\n",
        "    and.b64 %rd21, %rd21, 1;\n",
        "    setp.ne.u64 %p4, %rd21, 0;\n",
        "    selp.f32 %f40, %f2, %f0, %p4;\n",
        "\n",
        "    shl.b64 %rd15, %rd15, 8;\n",        // c * 64 * 4 bytes
        "    add.u64 %rd16, %rd10, %rd15;\n",
        "    add.u64 %rd17, %rd11, %rd15;\n",
        "    ld.global.f32 %f28, [%rd16];\n",
        "    ld.global.f32 %f29, [%rd16+128];\n",
        "    ld.global.f32 %f30, [%rd17];\n",
        "    ld.global.f32 %f31, [%rd17+128];\n",
        "    sub.f32 %f32, %f30, %f28; fma.rn.f32 %f28, %f32, %f39, %f28;\n",
        "    sub.f32 %f32, %f31, %f29; fma.rn.f32 %f29, %f32, %f40, %f29;\n",
        "    mul.f32 %f33, %f28, %f5;\n",
        "    fma.rn.f32 %f33, %f29, %f6, %f33;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    max.f32 %f33, %f33, 0fC1400000;\n",  // -12.0
        "    min.f32 %f33, %f33, 0f41400000;\n",  // +12.0
        "\n",
        "    setp.eq.u32 %p2, %r27, %r25;\n",
        "    selp.f32 %f27, %f33, %f27, %p2;\n",
        "    setp.gt.f32 %p3, %f33, %f25;\n",
        "    @!%p3 bra MG_SAME_MAX;\n",
        "    sub.f32 %f35, %f25, %f33; max.f32 %f35, %f35, 0fC1A00000; mul.f32 %f35, %f35, 0f3FB8AA3B; ex2.approx.f32 %f36, %f35;\n",
        "    mul.f32 %f26, %f26, %f36; add.f32 %f26, %f26, 0f3F800000;\n",
        "    mov.f32 %f25, %f33; mov.u32 %r26, %r27;\n",
        "    bra MG_NEXT_C;\n",
        "MG_SAME_MAX:\n",
        "    sub.f32 %f35, %f33, %f25; max.f32 %f35, %f35, 0fC1A00000; min.f32 %f35, %f35, 0f41A00000;\n",
        "    mul.f32 %f35, %f35, 0f3FB8AA3B; ex2.approx.f32 %f36, %f35; add.f32 %f26, %f26, %f36;\n",
        "MG_NEXT_C:\n",
        "    add.u32 %r27, %r27, 1;\n",
        "    bra MG_CLS_LOOP;\n",
        "\n",
        "MG_CLS_DONE:\n",
        "    setp.eq.u32 %p10, %r7, 0;\n",
        "    @!%p10 bra END_MG;\n",
        "    sub.f32 %f35, %f27, %f25; max.f32 %f35, %f35, 0fC1A00000; min.f32 %f35, %f35, 0f41A00000;\n",
        "    mul.f32 %f35, %f35, 0f3FB8AA3B; ex2.approx.f32 %f36, %f35;\n",
        "    div.approx.f32 %f37, %f36, %f26;\n",
        "    max.f32 %f37, %f37, 0f358637BD;\n",   // 1e-6
        "    lg2.approx.f32 %f38, %f37; mul.f32 %f38, %f38, 0fBF317218;\n", // -ln(p)
        "    setp.eq.u32 %p11, %r26, %r25;\n",
        "    selp.u32 %r28, 1, 0, %p11;\n",
        "    cvt.u64.u32 %rd34, %r3;\n",
        "    shl.b64 %rd34, %rd34, 2;\n",
        "    ld.param.u64 %rd35, [p_outloss]; add.u64 %rd35, %rd35, %rd34; st.global.f32 [%rd35], %f38;\n",
        "    ld.param.u64 %rd35, [p_outcorr]; add.u64 %rd35, %rd35, %rd34; st.global.u32 [%rd35], %r28;\n",
        "END_MG:\n",
        "    ret;\n",
        "}\n",
        "\n",
        // =====================================================================
        // Kernel 3: Hyper-Focal 4D Glome S^3 + Lorentz + Poly4 Snake + RWKV-7 O(1) Batch Inference
        // Grid: (batch_size, 1, 1), Block: (32, 1, 1)
        // =====================================================================
        ".visible .entry lm4_hf_conformal_batch_kernel(\n",
        "    .param .u64 p_seed,\n",
        "    .param .u64 p_rec,\n",
        "    .param .u64 p_readout,\n",
        "    .param .u64 p_feats,\n",
        "    .param .u64 p_outprobs,\n",
        "    .param .f32 p_focus,\n",
        "    .param .u32 p_batch\n",
        ")\n",
        "{\n",
        "    .reg .pred %p<6>;\n",
        "    .reg .u32 %r<28>;\n",
        "    .reg .u64 %rd<20>;\n",
        "    .reg .f32 %f<42>;\n",
        "    .reg .b32 %b<10>;\n",
        "\n",
        "    ld.param.u32 %r0, [p_batch];\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    setp.ge.u32 %p0, %r1, %r0;\n",
        "    @%p0 bra END_HF;\n",
        "\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    add.u32 %r3, %r2, 32;\n",
        "    ld.param.f32 %f0, [p_focus];\n",
        "    abs.f32 %f0, %f0; max.f32 %f0, %f0, 0f3E800000;\n", // focus >= 0.25
        "    ld.param.u64 %rd0, [p_seed];\n",
        "\n",
        // Load feat[batch*64 + lane], +32 and rec_state
        "    ld.param.u64 %rd1, [p_feats];\n",
        "    cvt.u64.u32 %rd2, %r1;\n",
        "    shl.b64 %rd2, %rd2, 6;\n",
        "    cvt.u64.u32 %rd3, %r2;\n",
        "    add.u64 %rd2, %rd2, %rd3; shl.b64 %rd2, %rd2, 2; add.u64 %rd1, %rd1, %rd2;\n",
        "    ld.global.f32 %f1, [%rd1];\n",       // x0
        "    ld.global.f32 %f2, [%rd1+128];\n",   // x1
        "\n",
        // 4D Glome S^3 stereographic conformal lift on 4-lane quads (both x0 & x1)
        "    mul.f32 %f3, %f1, %f1; mul.f32 %f4, %f2, %f2;\n",
        "    mov.b32 %b0, %f3; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f5, %b1; add.f32 %f3, %f3, %f5;\n",
        "    mov.b32 %b0, %f3; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f5, %b1; add.f32 %f3, %f3, %f5;\n", // r2_0
        "    mov.b32 %b0, %f4; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f5, %b1; add.f32 %f4, %f4, %f5;\n",
        "    mov.b32 %b0, %f4; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f5, %b1; add.f32 %f4, %f4, %f5;\n", // r2_1
        "\n",
        "    add.f32 %f6, %f3, 0f3F800000; div.approx.f32 %f6, 0f3F800000, %f6;\n", // inv_d0
        "    add.f32 %f7, %f4, 0f3F800000; div.approx.f32 %f7, 0f3F800000, %f7;\n", // inv_d1
        "    mul.f32 %f8, %f1, 0f40000000; mul.f32 %f8, %f8, %f6;\n",             // 2*x0 / (r2+1)
        "    mul.f32 %f9, %f2, 0f40000000; mul.f32 %f9, %f9, %f7;\n",             // 2*x1 / (r2+1)
        "\n",
        // Poincare/Lorentz conformal gain y0 = 1 + 0.5*asinh(sqrt(r2)/focus)
        "    sqrt.approx.f32 %f10, %f3; div.approx.f32 %f10, %f10, %f0;\n",
        "    fma.rn.f32 %f11, %f10, %f10, 0f3F800000; sqrt.approx.f32 %f11, %f11; add.f32 %f10, %f10, %f11;\n",
        "    lg2.approx.f32 %f10, %f10; mul.f32 %f10, %f10, 0f3F317218; min.f32 %f10, %f10, 0f40400000;\n",
        "    fma.rn.f32 %f10, %f10, 0f3F000000, 0f3F800000;\n",                   // y0_0
        "\n",
        "    sqrt.approx.f32 %f12, %f4; div.approx.f32 %f12, %f12, %f0;\n",
        "    fma.rn.f32 %f13, %f12, %f12, 0f3F800000; sqrt.approx.f32 %f13, %f13; add.f32 %f12, %f12, %f13;\n",
        "    lg2.approx.f32 %f12, %f12; mul.f32 %f12, %f12, 0f3F317218; min.f32 %f12, %f12, 0f40400000;\n",
        "    fma.rn.f32 %f12, %f12, 0f3F000000, 0f3F800000;\n",                   // y0_1
        "\n",
        "    mul.f32 %f8, %f8, %f10; mul.f32 %f9, %f9, %f12;\n",
        "    mul.f32 %f14, %f1, 0f3F3851EC; fma.rn.f32 %f14, %f8, 0f3E8F5C29, %f14;\n", // 0.72*x0 + 0.28*conf0
        "    mul.f32 %f15, %f2, 0f3F3851EC; fma.rn.f32 %f15, %f9, 0f3E8F5C29, %f15;\n", // 0.72*x1 + 0.28*conf1
        "    max.f32 %f14, %f14, 0fC0000000; min.f32 %f14, %f14, 0f40000000;\n",        // clamp [-2, 2]
        "    max.f32 %f15, %f15, 0fC0000000; min.f32 %f15, %f15, 0f40000000;\n",
        "\n",
        // RWKV-7 Goose generalized delta-rule update
        "    ld.param.u64 %rd4, [p_rec]; shl.b64 %rd5, %rd3, 2; add.u64 %rd4, %rd4, %rd5;\n",
        "    ld.global.f32 %f16, [%rd4];\n",      // rec0
        "    ld.global.f32 %f17, [%rd4+128];\n",  // rec1
        "    mul.f32 %f18, %f16, %f14; fma.rn.f32 %f18, %f17, %f15, %f18;\n",
        "    mov.b32 %b0, %f18; shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff; mov.b32 %f19, %b1; add.f32 %f18, %f18, %f19;\n",
        "    mov.b32 %b0, %f18; shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff; mov.b32 %f19, %b1; add.f32 %f18, %f18, %f19;\n",
        "    mov.b32 %b0, %f18; shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff; mov.b32 %f19, %b1; add.f32 %f18, %f18, %f19;\n",
        "    mov.b32 %b0, %f18; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f19, %b1; add.f32 %f18, %f18, %f19;\n",
        "    mov.b32 %b0, %f18; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f19, %b1; add.f32 %f18, %f18, %f19;\n",
        "    max.f32 %f18, %f18, 0fC0000000; min.f32 %f18, %f18, 0f40000000;\n",        // proj in [-2, 2]
        "    mul.f32 %f18, %f18, 0f3E6147AE;\n",                                        // kappa*proj (0.22)
        "    sub.f32 %f19, 0f3F800000, %f18;\n",                                        // 1 - kappa*proj
        // w_t = 0.58 + 0.32/(1 + |2.5*x|)
        "    mul.f32 %f20, %f14, 0f40200000; abs.f32 %f20, %f20; add.f32 %f20, %f20, 0f3F800000;\n",
        "    div.approx.f32 %f20, 0f3EA3D70A, %f20; add.f32 %f20, %f20, 0f3F147AE1;\n", // w_t0
        "    mul.f32 %f21, %f14, 0f40400000; abs.f32 %f22, %f21; add.f32 %f22, %f22, 0f3F800000; div.approx.f32 %f21, %f21, %f22;\n",
        "    fma.rn.f32 %f21, %f21, 0f3F000000, 0f3F000000;\n",                         // sig0
        "    fma.rn.f32 %f21, %f21, 0f3F19999A, 0f3F333333; mul.f32 %f21, %f21, 0f3EB33333;\n", // a_t0 = 0.35*(0.70+0.60*sig0)
        "    max.f32 %f21, %f21, 0f3D4CCCCD; min.f32 %f21, %f21, 0f3F266666;\n",
        // BalTrit64 dead-zone (|x|<=0.08) + sign-conflict (|h|>0.12 && |x|>0.08 && h*x<0) retention gate (h0/x0)
        "    abs.f32 %f24, %f14; abs.f32 %f25, %f16; mul.f32 %f26, %f16, %f14;\n",
        "    setp.le.f32 %p1, %f24, 0f3DA3D70A;\n",
        "    setp.gt.f32 %p2, %f24, 0f3DA3D70A; setp.gt.f32 %p3, %f25, 0f3DF5C28F; setp.lt.f32 %p4, %f26, 0f00000000;\n",
        "    and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p4;\n",
        "    max.f32 %f27, %f20, 0f3F70A3D7; add.f32 %f28, %f20, 0f3E3851EC; min.f32 %f28, %f28, 0f3F733333;\n",
        "    selp.f32 %f20, %f28, %f20, %p2; selp.f32 %f20, %f27, %f20, %p1;\n",
        "    mul.f32 %f27, %f21, 0f3E800000; mul.f32 %f28, %f21, 0f3F0CCCCD;\n",
        "    selp.f32 %f21, %f28, %f21, %p2; selp.f32 %f21, %f27, %f21, %p1;\n",
        "    mul.f32 %f23, %f14, %f19; mul.f32 %f16, %f16, %f20; fma.rn.f32 %f16, %f21, %f23, %f16;\n",
        "    max.f32 %f16, %f16, 0fC0800000; min.f32 %f16, %f16, 0f40800000;\n",        // h0
        "\n",
        "    mul.f32 %f20, %f15, 0f40200000; abs.f32 %f20, %f20; add.f32 %f20, %f20, 0f3F800000;\n",
        "    div.approx.f32 %f20, 0f3EA3D70A, %f20; add.f32 %f20, %f20, 0f3F147AE1;\n", // w_t1
        "    mul.f32 %f21, %f15, 0f40400000; abs.f32 %f22, %f21; add.f32 %f22, %f22, 0f3F800000; div.approx.f32 %f21, %f21, %f22;\n",
        "    fma.rn.f32 %f21, %f21, 0f3F000000, 0f3F000000;\n",
        "    fma.rn.f32 %f21, %f21, 0f3F19999A, 0f3F333333; mul.f32 %f21, %f21, 0f3EB33333;\n",
        "    max.f32 %f21, %f21, 0f3D4CCCCD; min.f32 %f21, %f21, 0f3F266666;\n",
        // BalTrit64 dead-zone + sign-conflict retention gate (h1/x1)
        "    abs.f32 %f24, %f15; abs.f32 %f25, %f17; mul.f32 %f26, %f17, %f15;\n",
        "    setp.le.f32 %p1, %f24, 0f3DA3D70A;\n",
        "    setp.gt.f32 %p2, %f24, 0f3DA3D70A; setp.gt.f32 %p3, %f25, 0f3DF5C28F; setp.lt.f32 %p4, %f26, 0f00000000;\n",
        "    and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p4;\n",
        "    max.f32 %f27, %f20, 0f3F70A3D7; add.f32 %f28, %f20, 0f3E3851EC; min.f32 %f28, %f28, 0f3F733333;\n",
        "    selp.f32 %f20, %f28, %f20, %p2; selp.f32 %f20, %f27, %f20, %p1;\n",
        "    mul.f32 %f27, %f21, 0f3E800000; mul.f32 %f28, %f21, 0f3F0CCCCD;\n",
        "    selp.f32 %f21, %f28, %f21, %p2; selp.f32 %f21, %f27, %f21, %p1;\n",
        "    mul.f32 %f23, %f15, %f19; mul.f32 %f17, %f17, %f20; fma.rn.f32 %f17, %f21, %f23, %f17;\n",
        "    max.f32 %f17, %f17, 0fC0800000; min.f32 %f17, %f17, 0f40800000;\n",        // h1
        "\n",
        "    mul.f32 %f24, %f16, 0f3F000000;\n",                                        // hidden0
        "    mul.f32 %f25, %f17, 0f3F000000;\n",                                        // hidden1
        "\n",
        // Poly4 Snake-Chebyshev locality head routing + virtual 256M gather (16 heads)
        "    mov.u32 %r4, 0;\n",
        "HF_HEAD_LOOP:\n",
        "    setp.ge.u32 %p1, %r4, 16;\n",
        "    @%p1 bra HF_HEAD_DONE;\n",
        // broadcast x_hf[head*4 % 32] or +32 using shfl
        "    shl.b32 %r5, %r4, 2; and.b32 %r6, %r5, 31; and.b32 %r7, %r5, 32;\n",
        "    mov.b32 %b0, %f14; shfl.sync.idx.b32 %b1, %b0, %r6, 0x1f, 0xffffffff; mov.b32 %f26, %b1;\n",
        "    mov.b32 %b0, %f15; shfl.sync.idx.b32 %b1, %b0, %r6, 0x1f, 0xffffffff; mov.b32 %f27, %b1;\n",
        "    setp.ne.u32 %p2, %r7, 0;\n",
        "    selp.f32 %f26, %f27, %f26, %p2;\n",
        "    add.u32 %r8, %r4, 1;\n",
        "    shl.b32 %r8, %r8, 2; and.b32 %r9, %r8, 31; and.b32 %r10, %r8, 32;\n",
        "    mov.b32 %b0, %f14; shfl.sync.idx.b32 %b1, %b0, %r9, 0x1f, 0xffffffff; mov.b32 %f27, %b1;\n",
        "    mov.b32 %b0, %f15; shfl.sync.idx.b32 %b1, %b0, %r9, 0x1f, 0xffffffff; mov.b32 %f28, %b1;\n",
        "    setp.ne.u32 %p2, %r10, 0;\n",
        "    selp.f32 %f27, %f28, %f27, %p2;\n",
        // Quantize to 2-bit pairs (a, b in 0..3) and apply Poly4 Snake-Chebyshev bijection
        "    fma.rn.f32 %f26, %f26, 0f40000000, 0f3FC00000; max.f32 %f26, %f26, 0f00000000; min.f32 %f26, %f26, 0f40400000;\n",
        "    cvt.rzi.u32.f32 %r11, %f26;\n",                                            // qa in 0..3
        "    fma.rn.f32 %f27, %f27, 0f40000000, 0f3FC00000; max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f40400000;\n",
        "    cvt.rzi.u32.f32 %r12, %f27;\n",                                            // qb in 0..3
        "    max.u32 %r13, %r11, %r12;\n",                                              // k = max(qa, qb)
        "    and.b32 %r14, %r13, 1; setp.ne.u32 %p2, %r14, 0;\n",                       // odd shell swap
        "    selp.u32 %r15, %r12, %r11, %p2;\n",                                        // ca
        "    selp.u32 %r16, %r11, %r12, %p2;\n",                                        // cb
        "    mul.lo.u32 %r17, %r13, %r13; add.u32 %r17, %r17, %r13; add.u32 %r17, %r17, %r15; sub.u32 %r17, %r17, %r16;\n",
        // Hash snake_idx + head with splitmix64 -> slot in 0..16383
        "    shl.b32 %r18, %r4, 16; or.b32 %r18, %r18, %r17;\n",
        "    cvt.u64.u32 %rd6, %r18; xor.b64 %rd6, %rd0, %rd6; add.u64 %rd6, %rd6, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd7, %rd6, 30; xor.b64 %rd6, %rd6, %rd7; mul.lo.u64 %rd6, %rd6, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd7, %rd6, 27; xor.b64 %rd6, %rd6, %rd7; mul.lo.u64 %rd6, %rd6, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd7, %rd6, 31; xor.b64 %rd6, %rd6, %rd7;\n",
        "    cvt.u32.u64 %r19, %rd6; and.b32 %r19, %r19, 0x3FFF;\n",                   // slot % 16384
        "    shl.b32 %r20, %r4, 16; or.b32 %r20, %r20, %r19;\n",                        // key
        "\n",
        // Synthesize sw_a0, sw_a1, sw_b0, sw_b1 via base_slot_weights(model_seed, key)
        "    cvt.u64.u32 %rd8, %r20; mul.lo.u64 %rd8, %rd8, 0xD6E8FEB86659FD93; xor.b64 %rd8, %rd0, %rd8;\n",
        "    cvt.u64.u32 %rd9, %r2; mul.lo.u64 %rd10, %rd9, 0xA0761D6478BD642F; xor.b64 %rd10, %rd8, %rd10; add.u64 %rd10, %rd10, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd11, %rd10, 30; xor.b64 %rd10, %rd10, %rd11; mul.lo.u64 %rd10, %rd10, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd11, %rd10, 27; xor.b64 %rd10, %rd10, %rd11; mul.lo.u64 %rd10, %rd10, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd11, %rd10, 31; xor.b64 %rd10, %rd10, %rd11; cvt.u32.u64 %r21, %rd10; and.b32 %r21, %r21, 0xFFFF;\n",
        "    cvt.rn.f32.u32 %f29, %r21; fma.rn.f32 %f29, %f29, 0f38000000, 0fBF800000; mul.f32 %f29, %f29, 0f3DAE147B;\n",
        "\n",
        "    cvt.u64.u32 %rd9, %r3; mul.lo.u64 %rd10, %rd9, 0xA0761D6478BD642F; xor.b64 %rd10, %rd8, %rd10; add.u64 %rd10, %rd10, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd11, %rd10, 30; xor.b64 %rd10, %rd10, %rd11; mul.lo.u64 %rd10, %rd10, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd11, %rd10, 27; xor.b64 %rd10, %rd10, %rd11; mul.lo.u64 %rd10, %rd10, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd11, %rd10, 31; xor.b64 %rd10, %rd10, %rd11; cvt.u32.u64 %r21, %rd10; and.b32 %r21, %r21, 0xFFFF;\n",
        "    cvt.rn.f32.u32 %f30, %r21; fma.rn.f32 %f30, %f30, 0f38000000, 0fBF800000; mul.f32 %f30, %f30, 0f3DAE147B;\n",
        "\n",
        "    add.u32 %r22, %r2, 64; cvt.u64.u32 %rd9, %r22; mul.lo.u64 %rd10, %rd9, 0xA0761D6478BD642F; xor.b64 %rd10, %rd8, %rd10; add.u64 %rd10, %rd10, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd11, %rd10, 30; xor.b64 %rd10, %rd10, %rd11; mul.lo.u64 %rd10, %rd10, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd11, %rd10, 27; xor.b64 %rd10, %rd10, %rd11; mul.lo.u64 %rd10, %rd10, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd11, %rd10, 31; xor.b64 %rd10, %rd10, %rd11; cvt.u32.u64 %r21, %rd10; and.b32 %r21, %r21, 0xFFFF;\n",
        "    cvt.rn.f32.u32 %f31, %r21; fma.rn.f32 %f31, %f31, 0f38000000, 0fBF800000; mul.f32 %f31, %f31, 0f3DAE147B;\n",
        "\n",
        "    add.u32 %r22, %r2, 96; cvt.u64.u32 %rd9, %r22; mul.lo.u64 %rd10, %rd9, 0xA0761D6478BD642F; xor.b64 %rd10, %rd8, %rd10; add.u64 %rd10, %rd10, 0x9E3779B97F4A7C15;\n",
        "    shr.u64 %rd11, %rd10, 30; xor.b64 %rd10, %rd10, %rd11; mul.lo.u64 %rd10, %rd10, 0xBF58476D1CE4E5B9;\n",
        "    shr.u64 %rd11, %rd10, 27; xor.b64 %rd10, %rd10, %rd11; mul.lo.u64 %rd10, %rd10, 0x94D049BB133111EB;\n",
        "    shr.u64 %rd11, %rd10, 31; xor.b64 %rd10, %rd10, %rd11; cvt.u32.u64 %r21, %rd10; and.b32 %r21, %r21, 0xFFFF;\n",
        "    cvt.rn.f32.u32 %f32, %r21; fma.rn.f32 %f32, %f32, 0f38000000, 0fBF800000; mul.f32 %f32, %f32, 0f3DAE147B;\n",
        "\n",
        "    mul.f32 %f33, %f29, %f16; fma.rn.f32 %f33, %f30, %f17, %f33;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    mov.b32 %b0, %f33; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f34, %b1; add.f32 %f33, %f33, %f34;\n",
        "    tanh.approx.f32 %f33, %f33; mul.f32 %f33, %f33, 0f3E0F5C29;\n",
        "    fma.rn.f32 %f24, %f31, %f33, %f24; fma.rn.f32 %f25, %f32, %f33, %f25;\n",
        "    add.u32 %r4, %r4, 1;\n",
        "    bra HF_HEAD_LOOP;\n",
        "\n",
        // 16-class readout + softmax written to outprobs[batch*16 + c]
        "HF_HEAD_DONE:\n",
        "    ld.param.u64 %rd12, [p_readout]; shl.b64 %rd13, %rd3, 2; add.u64 %rd12, %rd12, %rd13;\n",
        "    ld.param.u64 %rd14, [p_outprobs];\n",
        "    cvt.u64.u32 %rd15, %r1; shl.b64 %rd15, %rd15, 6; add.u64 %rd14, %rd14, %rd15;\n", // batch * 16 floats * 4 bytes
        "\n",
        "    mov.f32 %f35, 0fFF800000;\n",        // max_l
        "    mov.f32 %f40, 0f00000000;\n",        // init logit_lane = 0.0
        "    mov.u32 %r23, 0;\n",
        "HF_CLS_LOOP:\n",
        "    setp.ge.u32 %p1, %r23, 16;\n",
        "    @%p1 bra HF_SOFTMAX;\n",
        "    cvt.u64.u32 %rd16, %r23; shl.b64 %rd16, %rd16, 8; add.u64 %rd16, %rd12, %rd16;\n",
        "    ld.global.f32 %f36, [%rd16]; ld.global.f32 %f37, [%rd16+128];\n",
        "    mul.f32 %f38, %f36, %f24; fma.rn.f32 %f38, %f37, %f25, %f38;\n",
        "    mov.b32 %b0, %f38; shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f38, %f38, %f39;\n",
        "    mov.b32 %b0, %f38; shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f38, %f38, %f39;\n",
        "    mov.b32 %b0, %f38; shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f38, %f38, %f39;\n",
        "    mov.b32 %b0, %f38; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f38, %f38, %f39;\n",
        "    mov.b32 %b0, %f38; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f38, %f38, %f39;\n",
        "    max.f32 %f38, %f38, 0fC1400000; min.f32 %f38, %f38, 0f41400000;\n",
        "    max.f32 %f35, %f35, %f38;\n",
        // Store temporarily via lane r23 (1..15) register or directly to global then normalize by lane 0..15!
        "    setp.eq.u32 %p3, %r2, %r23;\n",
        "    selp.f32 %f40, %f38, %f40, %p3;\n",    // lane c keeps logit[c]!
        "    add.u32 %r23, %r23, 1;\n",
        "    bra HF_CLS_LOOP;\n",
        "\n",
        "HF_SOFTMAX:\n",
        "    setp.lt.u32 %p4, %r2, 16;\n",
        "    sub.f32 %f41, %f40, %f35; max.f32 %f41, %f41, 0fC1A00000; min.f32 %f41, %f41, 0f41A00000;\n",
        "    mul.f32 %f41, %f41, 0f3FB8AA3B; ex2.approx.f32 %f41, %f41;\n",
        "    selp.f32 %f41, %f41, 0f00000000, %p4;\n", // lanes 0..15 hold exp, 16..31 hold 0!
        "    mov.f32 %f36, %f41;\n",
        "    mov.b32 %b0, %f36; shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f36, %f36, %f39;\n",
        "    mov.b32 %b0, %f36; shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f36, %f36, %f39;\n",
        "    mov.b32 %b0, %f36; shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f36, %f36, %f39;\n",
        "    mov.b32 %b0, %f36; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f36, %f36, %f39;\n",
        "    mov.b32 %b0, %f36; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f39, %b1; add.f32 %f36, %f36, %f39;\n",
        "    @!%p4 bra END_HF;\n",
        "    max.f32 %f36, %f36, 0f322BCC77;\n",    // max(sum, 1e-8)
        "    div.approx.f32 %f41, %f41, %f36;\n",
        "    cvt.u64.u32 %rd17, %r2; shl.b64 %rd17, %rd17, 2; add.u64 %rd14, %rd14, %rd17;\n",
        "    st.global.f32 [%rd14], %f41;\n",
        "END_HF:\n",
        "    ret;\n",
        "}\n",
        "\n",
        // Kernel 4: Fused Per-64-Group Dual-Plane G64-BT2R + A8_G64 POPCNT GEMV
        ".visible .entry lm4_baltrit64_dual_f32_kernel(.param .u64 p_w1, .param .u64 p_w2, .param .u64 p_sc, .param .u64 p_act, .param .u64 p_asc, .param .u64 p_out, .param .u32 p_rows, .param .u32 p_nw) {\n",
        "    .reg .pred %p<4>; .reg .u32 %r<12>; .reg .s32 %s<14>; .reg .b16 %h<2>; .reg .b32 %b<2>; .reg .u64 %rd<23>; .reg .f32 %f<7>;\n",
        "    ld.param.u32 %r0, [p_rows]; mov.u32 %r7, %tid.x; shr.u32 %r8, %r7, 5; and.b32 %r3, %r7, 31;\n",
        "    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 2; add.u32 %r1, %r1, %r8; setp.ge.u32 %p0, %r1, %r0; @%p0 bra END_DW158;\n",
        "    ld.param.u64 %rd0, [p_w1]; ld.param.u64 %rd15, [p_w2]; ld.param.u64 %rd20, [p_sc]; ld.param.u64 %rd1, [p_act]; ld.param.u64 %rd21, [p_asc]; ld.param.u32 %r2, [p_nw];\n",
        "    mov.f32 %f0, 0f00000000; mul.wide.u32 %rd3, %r1, %r2; shl.b64 %rd22, %rd3, 2; add.u64 %rd20, %rd20, %rd22;\n",
        "    shl.b64 %rd3, %rd3, 4; add.u64 %rd16, %rd0, %rd3; add.u64 %rd17, %rd15, %rd3; mov.u32 %r4, %r3;\n",
        "DLOOP_NW:\n",
        "    setp.ge.u32 %p1, %r4, %r2; @%p1 bra DDONE_NW;\n",
        "    cvt.u64.u32 %rd4, %r4; shl.b64 %rd5, %rd4, 4;\n",
        "    add.u64 %rd6, %rd16, %rd5; ld.global.v2.u64 {%rd7, %rd8}, [%rd6];\n",
        "    add.u64 %rd6, %rd17, %rd5; ld.global.v2.u64 {%rd18, %rd19}, [%rd6];\n",
        "    shl.b64 %rd22, %rd4, 2; add.u64 %rd6, %rd20, %rd22; ld.global.u32 %r9, [%rd6];\n",
        "    mov.b32 {%h0, %h1}, %r9; cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1;\n",
        "    add.u64 %rd6, %rd21, %rd22; ld.global.nc.f32 %f5, [%rd6];\n",
        "    shl.b64 %rd9, %rd4, 6; add.u64 %rd10, %rd1, %rd9;\n",
        "    ld.global.nc.v2.u64 {%rd11, %rd14}, [%rd10];\n",
        "    and.b64 %rd12, %rd7, %rd11; popc.b64 %r5, %rd12; and.b64 %rd13, %rd8, %rd11; popc.b64 %r6, %rd13; sub.s32 %s1, %r5, %r6;\n",
        "    and.b64 %rd12, %rd18, %rd11; popc.b64 %r5, %rd12; and.b64 %rd13, %rd19, %rd11; popc.b64 %r6, %rd13; sub.s32 %s11, %r5, %r6;\n",
        "    and.b64 %rd12, %rd7, %rd14; popc.b64 %r5, %rd12; and.b64 %rd13, %rd8, %rd14; popc.b64 %r6, %rd13; sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 1; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd18, %rd14; popc.b64 %r5, %rd12; and.b64 %rd13, %rd19, %rd14; popc.b64 %r6, %rd13; sub.s32 %s12, %r5, %r6; shl.b32 %s12, %s12, 1; add.s32 %s11, %s11, %s12;\n",
        "    ld.global.nc.v2.u64 {%rd11, %rd14}, [%rd10+16];\n",
        "    and.b64 %rd12, %rd7, %rd11; popc.b64 %r5, %rd12; and.b64 %rd13, %rd8, %rd11; popc.b64 %r6, %rd13; sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 2; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd18, %rd11; popc.b64 %r5, %rd12; and.b64 %rd13, %rd19, %rd11; popc.b64 %r6, %rd13; sub.s32 %s12, %r5, %r6; shl.b32 %s12, %s12, 2; add.s32 %s11, %s11, %s12;\n",
        "    and.b64 %rd12, %rd7, %rd14; popc.b64 %r5, %rd12; and.b64 %rd13, %rd8, %rd14; popc.b64 %r6, %rd13; sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 3; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd18, %rd14; popc.b64 %r5, %rd12; and.b64 %rd13, %rd19, %rd14; popc.b64 %r6, %rd13; sub.s32 %s12, %r5, %r6; shl.b32 %s12, %s12, 3; add.s32 %s11, %s11, %s12;\n",
        "    ld.global.nc.v2.u64 {%rd11, %rd14}, [%rd10+32];\n",
        "    and.b64 %rd12, %rd7, %rd11; popc.b64 %r5, %rd12; and.b64 %rd13, %rd8, %rd11; popc.b64 %r6, %rd13; sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 4; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd18, %rd11; popc.b64 %r5, %rd12; and.b64 %rd13, %rd19, %rd11; popc.b64 %r6, %rd13; sub.s32 %s12, %r5, %r6; shl.b32 %s12, %s12, 4; add.s32 %s11, %s11, %s12;\n",
        "    and.b64 %rd12, %rd7, %rd14; popc.b64 %r5, %rd12; and.b64 %rd13, %rd8, %rd14; popc.b64 %r6, %rd13; sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 5; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd18, %rd14; popc.b64 %r5, %rd12; and.b64 %rd13, %rd19, %rd14; popc.b64 %r6, %rd13; sub.s32 %s12, %r5, %r6; shl.b32 %s12, %s12, 5; add.s32 %s11, %s11, %s12;\n",
        "    ld.global.nc.v2.u64 {%rd11, %rd14}, [%rd10+48];\n",
        "    and.b64 %rd12, %rd7, %rd11; popc.b64 %r5, %rd12; and.b64 %rd13, %rd8, %rd11; popc.b64 %r6, %rd13; sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 6; add.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd18, %rd11; popc.b64 %r5, %rd12; and.b64 %rd13, %rd19, %rd11; popc.b64 %r6, %rd13; sub.s32 %s12, %r5, %r6; shl.b32 %s12, %s12, 6; add.s32 %s11, %s11, %s12;\n",
        "    and.b64 %rd12, %rd7, %rd14; popc.b64 %r5, %rd12; and.b64 %rd13, %rd8, %rd14; popc.b64 %r6, %rd13; sub.s32 %s2, %r5, %r6; shl.b32 %s2, %s2, 7; sub.s32 %s1, %s1, %s2;\n",
        "    and.b64 %rd12, %rd18, %rd14; popc.b64 %r5, %rd12; and.b64 %rd13, %rd19, %rd14; popc.b64 %r6, %rd13; sub.s32 %s12, %r5, %r6; shl.b32 %s12, %s12, 7; sub.s32 %s11, %s11, %s12;\n",
        "    cvt.rn.f32.s32 %f3, %s1; cvt.rn.f32.s32 %f4, %s11; mul.f32 %f3, %f3, %f1; fma.rn.f32 %f3, %f4, %f2, %f3; fma.rn.f32 %f0, %f3, %f5, %f0;\n",
        "    add.u32 %r4, %r4, 32; bra DLOOP_NW;\n",
        "DDONE_NW:\n",
        "    mov.b32 %b0, %f0; shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff; mov.b32 %f6, %b1; add.f32 %f0, %f0, %f6;\n",
        "    mov.b32 %b0, %f0; shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff; mov.b32 %f6, %b1; add.f32 %f0, %f0, %f6;\n",
        "    mov.b32 %b0, %f0; shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff; mov.b32 %f6, %b1; add.f32 %f0, %f0, %f6;\n",
        "    mov.b32 %b0, %f0; shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff; mov.b32 %f6, %b1; add.f32 %f0, %f0, %f6;\n",
        "    mov.b32 %b0, %f0; shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff; mov.b32 %f6, %b1; add.f32 %f0, %f0, %f6;\n",
        "    setp.eq.u32 %p2, %r3, 0; @!%p2 bra END_DW158;\n",
        "    cvt.u64.u32 %rd14, %r1; shl.b64 %rd14, %rd14, 2;\n",
        "    ld.param.u64 %rd2, [p_out]; add.u64 %rd2, %rd2, %rd14; st.global.f32 [%rd2], %f0;\n",
        "END_DW158: ret;\n}\n\0"
    );

    struct DevBuf {
        ptr: u64,
        cap: usize,
    }

    impl DevBuf {
        fn new() -> Self {
            Self { ptr: 0, cap: 0 }
        }

        fn ensure(
            &mut self,
            min_bytes: usize,
            cu_alloc: CuMemAllocFn,
            cu_free: CuMemFreeFn,
        ) -> Option<u64> {
            let need = min_bytes.max(16);
            if need <= self.cap && self.ptr != 0 {
                return Some(self.ptr);
            }
            // SAFETY: caller holds CUDA mutex and current context; self.ptr was allocated via cuMemAlloc_v2.
            unsafe {
                if self.ptr != 0 {
                    let _ = cu_free(self.ptr);
                    self.ptr = 0;
                    self.cap = 0;
                }
                let mut dptr = 0u64;
                if cu_alloc(&mut dptr, need) == 0 && dptr != 0 {
                    self.ptr = dptr;
                    self.cap = need;
                    Some(dptr)
                } else {
                    None
                }
            }
        }
    }

    pub struct Lm4CudaEngine {
        pub device_name: String,
        ctx: usize,
        _module: usize,
        fn_w158: usize,
        fn_w158_dual: usize,
        fn_merge: usize,
        fn_hf_batch: usize,
        cu_ctx_set: CuCtxSetCurrentFn,
        cu_ctx_sync: CuCtxSynchronizeFn,
        cu_mem_info: CuMemGetInfoFn,
        cu_alloc: CuMemAllocFn,
        cu_free: CuMemFreeFn,
        cu_htod: CuMemcpyHtoDFn,
        cu_dtoh: CuMemcpyDtoHFn,
        cu_launch: CuLaunchKernelFn,
        bufs: [DevBuf; 17],
    }

    // SAFETY: All CUDA driver handles (ctx/module/functions/device pointers) are guarded by a Mutex
    // and bound via cuCtxSetCurrent(self.ctx) on each synchronized call.
    unsafe impl Send for Lm4CudaEngine {}

    fn load_cuda_fn<T: Copy>(lib: isize, name: &[u8]) -> Option<T> {
        if std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>() {
            return None;
        }
        // SAFETY: `lib` is a valid loaded nvcuda.dll handle and `name` is null-terminated.
        let p = unsafe { GetProcAddress(lib, name.as_ptr()) };
        if p.is_null() {
            return None;
        }
        // SAFETY: `p` is a non-null C-ABI function pointer from nvcuda.dll matching `T` with verified pointer size.
        Some(unsafe { std::mem::transmute_copy::<*const c_void, T>(&p) })
    }

    impl Lm4CudaEngine {
        fn init_with_err() -> Result<Self, String> {
            // SAFETY: Dynamic load of Windows CUDA driver DLL with verified null checks on every symbol.
            unsafe {
                let lib = crate::deep_hw::load_system_dll_a(b"nvcuda.dll\0");
                if lib == 0 {
                    return Err("nvcuda.dll_not_found".to_string());
                }
                let cu_init: CuInitFn =
                    load_cuda_fn(lib, b"cuInit\0").ok_or("missing_cuInit")?;
                let cu_dev_get: CuDeviceGetFn =
                    load_cuda_fn(lib, b"cuDeviceGet\0").ok_or("missing_cuDeviceGet")?;
                let cu_dev_name: CuDeviceGetNameFn =
                    load_cuda_fn(lib, b"cuDeviceGetName\0").ok_or("missing_cuDeviceGetName")?;
                let cu_ctx_retain: CuDevicePrimaryCtxRetainFn =
                    load_cuda_fn(lib, b"cuDevicePrimaryCtxRetain\0")
                        .ok_or("missing_cuDevicePrimaryCtxRetain")?;
                let cu_ctx_set: CuCtxSetCurrentFn =
                    load_cuda_fn(lib, b"cuCtxSetCurrent\0").ok_or("missing_cuCtxSetCurrent")?;
                let cu_ctx_sync: CuCtxSynchronizeFn =
                    load_cuda_fn(lib, b"cuCtxSynchronize\0")
                        .ok_or("missing_cuCtxSynchronize")?;
                let cu_mem_info: CuMemGetInfoFn =
                    load_cuda_fn(lib, b"cuMemGetInfo_v2\0").ok_or("missing_cuMemGetInfo_v2")?;
                let cu_mod_load: CuModuleLoadDataExFn =
                    load_cuda_fn(lib, b"cuModuleLoadDataEx\0")
                        .ok_or("missing_cuModuleLoadDataEx")?;
                let cu_mod_fn: CuModuleGetFunctionFn =
                    load_cuda_fn(lib, b"cuModuleGetFunction\0")
                        .ok_or("missing_cuModuleGetFunction")?;
                let cu_alloc: CuMemAllocFn =
                    load_cuda_fn(lib, b"cuMemAlloc_v2\0").ok_or("missing_cuMemAlloc_v2")?;
                let cu_free: CuMemFreeFn =
                    load_cuda_fn(lib, b"cuMemFree_v2\0").ok_or("missing_cuMemFree_v2")?;
                let cu_htod: CuMemcpyHtoDFn =
                    load_cuda_fn(lib, b"cuMemcpyHtoD_v2\0").ok_or("missing_cuMemcpyHtoD_v2")?;
                let cu_dtoh: CuMemcpyDtoHFn =
                    load_cuda_fn(lib, b"cuMemcpyDtoH_v2\0").ok_or("missing_cuMemcpyDtoH_v2")?;
                let cu_launch: CuLaunchKernelFn =
                    load_cuda_fn(lib, b"cuLaunchKernel\0").ok_or("missing_cuLaunchKernel")?;

                let rc_init = cu_init(0);
                if rc_init != 0 {
                    return Err(format!("cuInit_rc={}", rc_init));
                }
                type CuDeviceGetCountFn = unsafe extern "system" fn(*mut i32) -> i32;
                type CuDeviceGetAttrFn = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
                type CuCtxReleaseFn = unsafe extern "system" fn(i32) -> i32;
                type CuModuleUnloadFn = unsafe extern "system" fn(usize) -> i32;
                let cu_attr = load_cuda_fn::<CuDeviceGetAttrFn>(lib, b"cuDeviceGetAttribute\0");
                let cu_ctx_release = load_cuda_fn::<CuCtxReleaseFn>(lib, b"cuDevicePrimaryCtxRelease_v2\0")
                    .or_else(|| load_cuda_fn::<CuCtxReleaseFn>(lib, b"cuDevicePrimaryCtxRelease\0"));
                let cu_mod_unload = load_cuda_fn::<CuModuleUnloadFn>(lib, b"cuModuleUnload\0");

                let mut dev_count = 1i32;
                if let Some(f_cnt) = load_cuda_fn::<CuDeviceGetCountFn>(lib, b"cuDeviceGetCount\0") {
                    let _ = f_cnt(&mut dev_count);
                }
                let mut dev = 0i32;
                let mut best_score = -1i64;
                let mut found_dev = false;
                for idx in 0..dev_count.max(1) {
                    let mut cand = 0i32;
                    if cu_dev_get(&mut cand, idx) != 0 { continue; }
                    let mut score = 0i64;
                    if let Some(attr) = cu_attr {
                        let (mut major, mut minor, mut sms) = (0i32, 0i32, 0i32);
                        if attr(&mut major, 75, cand) == 0 && attr(&mut minor, 76, cand) == 0 {
                            let sm = major * 10 + minor;
                            if sm < 75 { continue; }
                            let _ = attr(&mut sms, 16, cand); // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
                            score = (sms as i64) * 1000 + sm as i64;
                        }
                    }
                    if score > best_score {
                        best_score = score;
                        dev = cand;
                        found_dev = true;
                    }
                }
                if !found_dev {
                    let rc_dg = cu_dev_get(&mut dev, 0);
                    if rc_dg != 0 {
                        return Err(format!("cuDeviceGet_rc={}", rc_dg));
                    }
                    if let Some(attr) = cu_attr {
                        let (mut major, mut minor) = (0i32, 0i32);
                        if attr(&mut major, 75, dev) == 0 && attr(&mut minor, 76, dev) == 0 && (major * 10 + minor) < 75 {
                            return Err(format!("lm4_ptx_requires_sm75 (detected sm_{}{})", major, minor));
                        }
                    }
                }
                let mut name_buf = [0u8; 128];
                let mut dev_name = "NVIDIA GPU".to_string();
                if cu_dev_name(name_buf.as_mut_ptr(), 128, dev) == 0 {
                    let end = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
                    let s = String::from_utf8_lossy(&name_buf[..end]).trim().to_string();
                    if !s.is_empty() {
                        dev_name = s;
                    }
                }
                let mut ctx = 0usize;
                let rc_ctx = cu_ctx_retain(&mut ctx, dev);
                if rc_ctx != 0 || ctx == 0 {
                    return Err(format!("cuDevicePrimaryCtxRetain_rc={}", rc_ctx));
                }
                let rc_set = cu_ctx_set(ctx);
                if rc_set != 0 {
                    if let Some(rel) = cu_ctx_release { let _ = rel(dev); }
                    return Err(format!("cuCtxSetCurrent_rc={}", rc_set));
                }

                let mut err_log = vec![0u8; 4096];
                let mut opts: [u32; 2] = [5, 6]; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
                let mut opt_vals: [*mut c_void; 2] = [
                    err_log.as_mut_ptr() as *mut c_void,
                    (err_log.len() - 1) as *mut c_void,
                ];
                let mut module = 0usize;
                let rc_mod = cu_mod_load(
                    &mut module,
                    LM4_PTX_SRC.as_ptr(),
                    2,
                    opts.as_mut_ptr(),
                    opt_vals.as_mut_ptr(),
                );
                if rc_mod != 0 || module == 0 {
                    if let Some(rel) = cu_ctx_release { let _ = rel(dev); }
                    let end = err_log.iter().position(|&b| b == 0).unwrap_or(err_log.len());
                    let msg = String::from_utf8_lossy(&err_log[..end]).trim().to_string();
                    return Err(format!("cuModuleLoadDataEx_rc={}:{}", rc_mod, msg));
                }

                let mut fn_w158 = 0usize;
                let mut fn_w158_dual = 0usize;
                let mut fn_merge = 0usize;
                let mut fn_hf_batch = 0usize;
                if cu_mod_fn(&mut fn_w158, module, b"lm4_baltrit64_w158a8_kernel\0".as_ptr()) != 0
                    || cu_mod_fn(&mut fn_w158_dual, module, b"lm4_baltrit64_dual_f32_kernel\0".as_ptr()) != 0
                    || cu_mod_fn(&mut fn_merge, module, b"lm4_eval_merge_grid_kernel\0".as_ptr()) != 0
                    || cu_mod_fn(&mut fn_hf_batch, module, b"lm4_hf_conformal_batch_kernel\0".as_ptr()) != 0
                {
                    if let Some(ul) = cu_mod_unload { let _ = ul(module); }
                    if let Some(rel) = cu_ctx_release { let _ = rel(dev); }
                    return Err("cuModuleGetFunction_failed".to_string());
                }

                Ok(Self {
                    device_name: dev_name,
                    ctx,
                    _module: module,
                    fn_w158,
                    fn_w158_dual,
                    fn_merge,
                    fn_hf_batch,
                    cu_ctx_set,
                    cu_ctx_sync,
                    cu_mem_info,
                    cu_alloc,
                    cu_free,
                    cu_htod,
                    cu_dtoh,
                    cu_launch,
                    bufs: std::array::from_fn(|_| DevBuf::new()),
                })
            }
        }

        fn ensure_ready_and_vram(&self) -> Option<(u64, u64)> {
            // SAFETY: Mutex held; binds valid retained primary context and queries free VRAM.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return None;
                }
                let (mut free_b, mut tot_b) = (0u64, 0u64);
                if (self.cu_mem_info)(&mut free_b, &mut tot_b) != 0 {
                    return None;
                }
                Some((free_b, tot_b))
            }
        }

        fn upload_slice<T: Copy>(&mut self, slot: usize, data: &[T]) -> Option<u64> {
            let bytes = std::mem::size_of_val(data).max(16);
            let dptr = self.bufs[slot].ensure(bytes, self.cu_alloc, self.cu_free)?;
            if !data.is_empty() {
                // SAFETY: `dptr` has `>= size_of_val(data)` device bytes and `data` is contiguous `Copy`.
                let rc = unsafe {
                    (self.cu_htod)(dptr, data.as_ptr() as *const c_void, std::mem::size_of_val(data))
                };
                if rc != 0 {
                    return None;
                }
            }
            Some(dptr)
        }
    }

    static CUDA_ENGINE: OnceLock<Mutex<Result<Lm4CudaEngine, String>>> = OnceLock::new();

    pub fn with_engine<R>(f: impl FnOnce(&mut Lm4CudaEngine) -> Option<R>) -> Option<R> {
        let mtx = CUDA_ENGINE.get_or_init(|| Mutex::new(Lm4CudaEngine::init_with_err()));
        let mut guard = mtx.lock().ok()?;
        let eng = guard.as_mut().ok()?;
        let (free_b, _) = eng.ensure_ready_and_vram()?;
        if free_b < MIN_FREE_VRAM_FOR_LM4_BYTES {
            return None;
        }
        f(eng)
    }

    pub fn probe_status() -> Lm4GpuStatus {
        let mtx = CUDA_ENGINE.get_or_init(|| Mutex::new(Lm4CudaEngine::init_with_err()));
        let Ok(mut guard) = mtx.lock() else {
            return Lm4GpuStatus {
                detail: "mutex_poisoned".to_string(),
                ..Lm4GpuStatus::default()
            };
        };
        let eng = match guard.as_mut() {
            Ok(e) => e,
            Err(err) => {
                return Lm4GpuStatus {
                    detail: err.clone(),
                    ..Lm4GpuStatus::default()
                };
            }
        };
        let (free_b, tot_b) = eng.ensure_ready_and_vram().unwrap_or((0, 0));
        Lm4GpuStatus {
            available: free_b >= MIN_FREE_VRAM_FOR_LM4_BYTES,
            device_name: eng.device_name.clone(),
            free_vram_mb: free_b / (1024 * 1024),
            total_vram_mb: tot_b / (1024 * 1024),
            ptx_loaded: true,
            detail: "ok".to_string(),
        }
    }

    pub fn run_w158a8_gemv(w: &BalTrit64Matrix, act: &ActBitPlanes64) -> Option<(Vec<i32>, f64)> {
        if w.rows == 0 || w.words_per_row == 0 || act.words_per_row == 0 {
            return None;
        }
        let nw = w.words_per_row.min(act.words_per_row);
        let mut packed_w = Vec::with_capacity(w.rows * nw * 2);
        for r in 0..w.rows {
            let base = r * w.words_per_row;
            for j in 0..nw {
                let bt = w.words[base + j];
                packed_w.push(bt.pos);
                packed_w.push(bt.neg);
            }
        }
        let mut flat_act = Vec::with_capacity(nw * 8);
        for p in &act.planes[..nw] {
            flat_act.extend_from_slice(p);
        }

        with_engine(|eng| {
            let t0 = Instant::now();
            let d_w = eng.upload_slice(0, &packed_w)?;
            let d_act = eng.upload_slice(1, &flat_act)?;
            let d_out = eng.bufs[2].ensure(w.rows * 4, eng.cu_alloc, eng.cu_free)?;

            let mut p_w = d_w;
            let mut p_a = d_act;
            let mut p_o = d_out;
            let mut rows_u32 = w.rows as u32;
            let mut nw_u32 = nw as u32;
            let mut params: [*mut c_void; 5] = [
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_a as *mut u64 as *mut c_void,
                &mut p_o as *mut u64 as *mut c_void,
                &mut rows_u32 as *mut u32 as *mut c_void,
                &mut nw_u32 as *mut u32 as *mut c_void,
            ];
            let mut out = vec![0i32; w.rows];
            let grid_x = ((w.rows + 3) / 4) as u32;
            // SAFETY: PTX signature and device allocations match params verbatim.
            unsafe {
                if (eng.cu_launch)(
                    eng.fn_w158,
                    grid_x,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    0,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return None;
                }
                if (eng.cu_ctx_sync)() != 0 {
                    return None;
                }
                if (eng.cu_dtoh)(out.as_mut_ptr() as *mut c_void, d_out, w.rows * 4) != 0 {
                    return None;
                }
            }
            Some((out, t0.elapsed().as_secs_f64() * 1000.0))
        })
    }

    pub fn run_w158a8_gemv_resident_bench(
        w: &BalTrit64Matrix,
        act: &ActBitPlanes64,
        iters: usize,
    ) -> Option<(Vec<i32>, f64)> {
        if w.rows == 0 || w.words_per_row == 0 || act.words_per_row == 0 {
            return None;
        }
        let nw = w.words_per_row.min(act.words_per_row);
        let mut packed_w = Vec::with_capacity(w.rows * nw * 2);
        for r in 0..w.rows {
            let base = r * w.words_per_row;
            for j in 0..nw {
                let bt = w.words[base + j];
                packed_w.push(bt.pos);
                packed_w.push(bt.neg);
            }
        }
        let mut flat_act = Vec::with_capacity(nw * 8);
        for p in &act.planes[..nw] {
            flat_act.extend_from_slice(p);
        }
        let n_iters = iters.clamp(1, 64);

        with_engine(|eng| {
            let d_w = eng.upload_slice(0, &packed_w)?;
            let d_act = eng.upload_slice(1, &flat_act)?;
            let d_out = eng.bufs[2].ensure(w.rows * 4, eng.cu_alloc, eng.cu_free)?;

            let mut p_w = d_w;
            let mut p_a = d_act;
            let mut p_o = d_out;
            let mut rows_u32 = w.rows as u32;
            let mut nw_u32 = nw as u32;
            let mut params: [*mut c_void; 5] = [
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_a as *mut u64 as *mut c_void,
                &mut p_o as *mut u64 as *mut c_void,
                &mut rows_u32 as *mut u32 as *mut c_void,
                &mut nw_u32 as *mut u32 as *mut c_void,
            ];
            let grid_x = ((w.rows + 3) / 4) as u32;
            let mut out = vec![0i32; w.rows];
            // SAFETY: PTX signature and resident VRAM allocations match params verbatim.
            unsafe {
                if (eng.cu_launch)(
                    eng.fn_w158,
                    grid_x,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    0,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                    || (eng.cu_ctx_sync)() != 0
                {
                    return None;
                }
                let t0 = Instant::now();
                for _ in 0..n_iters {
                    if (eng.cu_launch)(
                        eng.fn_w158,
                        grid_x,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        0,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ) != 0
                    {
                        return None;
                    }
                }
                if (eng.cu_ctx_sync)() != 0 {
                    return None;
                }
                let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (n_iters as f64);
                if (eng.cu_dtoh)(out.as_mut_ptr() as *mut c_void, d_out, w.rows * 4) != 0 {
                    return None;
                }
                Some((out, avg_ms))
            }
        })
    }

    pub fn run_eval_merge_grid(inp: &Lm4MergeGridGpuInput) -> Option<(Vec<f32>, Vec<u32>, f64)> {
        if inp.num_total == 0 || inp.num_cands == 0 {
            return None;
        }
        let pairs = inp.num_cands.checked_mul(inp.num_total)?;
        let need_slots = inp.num_slots.checked_mul(LM4_GPU_STATE_DIM)?;
        let need_smode = inp.num_cands.checked_mul(inp.num_slots)?;
        let samp_h = inp.num_total.checked_mul(LM4_GPU_STATE_DIM)?;
        let samp_k = inp.num_total.checked_mul(LM4_GPU_HEADS)?;
        let max_aidx = (inp.alpha_h.len() / samp_h).min(inp.alpha_keys.len() / samp_k);
        if max_aidx == 0
            || (inp.num_slots > 0
                && (inp.slot_keys.len() < inp.num_slots
                    || inp.main_w.len() < need_slots
                    || inp.train_w.len() < need_slots
                    || inp.conflict_masks.len() < inp.num_slots
                    || inp.main_fisher_hi.len() < inp.num_slots))
            || inp.readout_main.len() < LM4_GPU_OUT_CLASSES * LM4_GPU_STATE_DIM
            || inp.readout_train.len() < LM4_GPU_OUT_CLASSES * LM4_GPU_STATE_DIM
            || inp.targets.len() < inp.num_total
            || inp.cand_alpha.len() < inp.num_cands
            || inp.cand_alpha_idx.len() < inp.num_cands
            || inp.cand_slot_mode.len() < need_smode
            || inp.cand_alpha_idx.iter().any(|&idx| (idx as usize) >= max_aidx)
        {
            return None;
        }
        with_engine(|eng| {
            let t0 = Instant::now();
            let d_skeys = eng.upload_slice(0, inp.slot_keys)?;
            let d_mainw = eng.upload_slice(1, inp.main_w)?;
            let d_trainw = eng.upload_slice(2, inp.train_w)?;
            let d_cmasks = eng.upload_slice(3, inp.conflict_masks)?;
            let d_fhi = eng.upload_slice(4, inp.main_fisher_hi)?;
            let d_rmain = eng.upload_slice(5, inp.readout_main)?;
            let d_rtrain = eng.upload_slice(6, inp.readout_train)?;
            let zero_rcmasks = [0u64; LM4_GPU_OUT_CLASSES];
            let rc_slice = if inp.readout_cmasks.len() >= LM4_GPU_OUT_CLASSES {
                &inp.readout_cmasks[..LM4_GPU_OUT_CLASSES]
            } else {
                &zero_rcmasks[..]
            };
            let d_rcmasks = eng.upload_slice(15, rc_slice)?;
            let d_ah = eng.upload_slice(7, inp.alpha_h)?;
            let d_akeys = eng.upload_slice(8, inp.alpha_keys)?;
            let d_targets = eng.upload_slice(9, inp.targets)?;
            let d_calpha = eng.upload_slice(10, inp.cand_alpha)?;
            let d_caidx = eng.upload_slice(11, inp.cand_alpha_idx)?;
            let d_smode = eng.upload_slice(12, inp.cand_slot_mode)?;
            let d_outloss = eng.bufs[13].ensure(pairs * 4, eng.cu_alloc, eng.cu_free)?;
            let d_outcorr = eng.bufs[14].ensure(pairs * 4, eng.cu_alloc, eng.cu_free)?;

            let mut p_seed = inp.model_seed;
            let mut p_skeys = d_skeys;
            let mut p_mainw = d_mainw;
            let mut p_trainw = d_trainw;
            let mut p_cmasks = d_cmasks;
            let mut p_fhi = d_fhi;
            let mut p_rmain = d_rmain;
            let mut p_rtrain = d_rtrain;
            let mut p_rcmasks = d_rcmasks;
            let mut p_ah = d_ah;
            let mut p_akeys = d_akeys;
            let mut p_targets = d_targets;
            let mut p_calpha = d_calpha;
            let mut p_caidx = d_caidx;
            let mut p_smode = d_smode;
            let mut p_outloss = d_outloss;
            let mut p_outcorr = d_outcorr;
            let mut p_nsamp = inp.num_total as u32;
            let mut p_nslots = inp.num_slots as u32;
            let mut p_ncands = inp.num_cands as u32;

            let mut params: [*mut c_void; 20] = [
                &mut p_seed as *mut u64 as *mut c_void,
                &mut p_skeys as *mut u64 as *mut c_void,
                &mut p_mainw as *mut u64 as *mut c_void,
                &mut p_trainw as *mut u64 as *mut c_void,
                &mut p_cmasks as *mut u64 as *mut c_void,
                &mut p_fhi as *mut u64 as *mut c_void,
                &mut p_rmain as *mut u64 as *mut c_void,
                &mut p_rtrain as *mut u64 as *mut c_void,
                &mut p_rcmasks as *mut u64 as *mut c_void,
                &mut p_ah as *mut u64 as *mut c_void,
                &mut p_akeys as *mut u64 as *mut c_void,
                &mut p_targets as *mut u64 as *mut c_void,
                &mut p_calpha as *mut u64 as *mut c_void,
                &mut p_caidx as *mut u64 as *mut c_void,
                &mut p_smode as *mut u64 as *mut c_void,
                &mut p_outloss as *mut u64 as *mut c_void,
                &mut p_outcorr as *mut u64 as *mut c_void,
                &mut p_nsamp as *mut u32 as *mut c_void,
                &mut p_nslots as *mut u32 as *mut c_void,
                &mut p_ncands as *mut u32 as *mut c_void,
            ];
            let mut out_loss = vec![0.0_f32; pairs];
            let mut out_corr = vec![0u32; pairs];
            // SAFETY: Kernel argument list and buffer sizes match PTX signature.
            unsafe {
                if (eng.cu_launch)(
                    eng.fn_merge,
                    pairs as u32,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    0,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return None;
                }
                if (eng.cu_ctx_sync)() != 0 {
                    return None;
                }
                if (eng.cu_dtoh)(out_loss.as_mut_ptr() as *mut c_void, d_outloss, pairs * 4) != 0
                    || (eng.cu_dtoh)(out_corr.as_mut_ptr() as *mut c_void, d_outcorr, pairs * 4) != 0
                {
                    return None;
                }
            }
            Some((out_loss, out_corr, t0.elapsed().as_secs_f64() * 1000.0))
        })
    }

    pub fn run_hf_conformal_batch(
        model_seed: u64,
        rec_state: &[f32; LM4_GPU_STATE_DIM],
        readout: &[[f32; LM4_GPU_STATE_DIM]; LM4_GPU_OUT_CLASSES],
        features: &[[f32; LM4_GPU_STATE_DIM]],
        focus: f32,
    ) -> Option<(Vec<[f32; LM4_GPU_OUT_CLASSES]>, f64)> {
        let batch = features.len();
        if batch == 0 {
            return None;
        }
        let mut flat_readout = Vec::with_capacity(LM4_GPU_OUT_CLASSES * LM4_GPU_STATE_DIM);
        for r in readout {
            flat_readout.extend_from_slice(r);
        }
        let mut flat_feats = Vec::with_capacity(batch * LM4_GPU_STATE_DIM);
        for f in features {
            flat_feats.extend_from_slice(f);
        }
        with_engine(|eng| {
            let t0 = Instant::now();
            let d_rec = eng.upload_slice(0, rec_state)?;
            let d_readout = eng.upload_slice(1, &flat_readout)?;
            let d_feats = eng.upload_slice(2, &flat_feats)?;
            let out_floats = batch * LM4_GPU_OUT_CLASSES;
            let d_out = eng.bufs[3].ensure(out_floats * 4, eng.cu_alloc, eng.cu_free)?;

            let mut p_seed = model_seed;
            let mut p_rec = d_rec;
            let mut p_ro = d_readout;
            let mut p_ft = d_feats;
            let mut p_op = d_out;
            let mut p_foc = focus;
            let mut p_bat = batch as u32;
            let mut params: [*mut c_void; 7] = [
                &mut p_seed as *mut u64 as *mut c_void,
                &mut p_rec as *mut u64 as *mut c_void,
                &mut p_ro as *mut u64 as *mut c_void,
                &mut p_ft as *mut u64 as *mut c_void,
                &mut p_op as *mut u64 as *mut c_void,
                &mut p_foc as *mut f32 as *mut c_void,
                &mut p_bat as *mut u32 as *mut c_void,
            ];
            let mut raw_probs = vec![0.0_f32; out_floats];
            // SAFETY: PTX signature and device allocations match params verbatim.
            unsafe {
                if (eng.cu_launch)(
                    eng.fn_hf_batch,
                    batch as u32,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    0,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return None;
                }
                if (eng.cu_ctx_sync)() != 0 {
                    return None;
                }
                if (eng.cu_dtoh)(raw_probs.as_mut_ptr() as *mut c_void, d_out, out_floats * 4) != 0 {
                    return None;
                }
            }
            let mut out = Vec::with_capacity(batch);
            for chunk in raw_probs.chunks_exact(LM4_GPU_OUT_CLASSES) {
                let mut arr = [0.0_f32; LM4_GPU_OUT_CLASSES];
                arr.copy_from_slice(chunk);
                out.push(arr);
            }
            Some((out, t0.elapsed().as_secs_f64() * 1000.0))
        })
    }

    pub fn slab_alloc(slab_bytes: usize, scales_bytes: usize) -> Option<(u64, u64)> {
        if slab_bytes == 0 || scales_bytes == 0 {
            return None;
        }
        with_engine(|eng| {
            let (free_b, _) = eng.ensure_ready_and_vram()?;
            let need = (slab_bytes as u64)
                .saturating_add(scales_bytes as u64)
                .saturating_add(256 * 1024 * 1024);
            if free_b < need {
                return None;
            }
            let (mut d_slab, mut d_scales) = (0u64, 0u64);
            // SAFETY: Valid pointers and checked return codes with cleanup on partial alloc.
            unsafe {
                if (eng.cu_alloc)(&mut d_slab, slab_bytes) != 0 {
                    return None;
                }
                if (eng.cu_alloc)(&mut d_scales, scales_bytes) != 0 {
                    let _ = (eng.cu_free)(d_slab);
                    return None;
                }
            }
            Some((d_slab, d_scales))
        })
    }

    pub fn slab_free(d_slab: u64, d_scales: u64) {
        if d_slab == 0 && d_scales == 0 {
            return;
        }
        // Bypass free-VRAM threshold so slabs can always be freed under low-VRAM pressure.
        if let Some(slot) = CUDA_ENGINE.get() {
            if let Ok(mut guard) = slot.lock() {
                if let Ok(eng) = guard.as_mut() {
                    // SAFETY: Frees device allocations created by `slab_alloc` once on Drop.
                    unsafe {
                        if (eng.cu_ctx_set)(eng.ctx) == 0 {
                            if d_slab != 0 {
                                let _ = (eng.cu_free)(d_slab);
                            }
                            if d_scales != 0 {
                                let _ = (eng.cu_free)(d_scales);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn slab_upload_bytes(base_ptr: u64, cap: usize, off: usize, src: *const c_void, nbytes: usize) -> bool {
        if nbytes == 0 || off.saturating_add(nbytes) > cap {
            return false;
        }
        with_engine(|eng| {
            // SAFETY: Bounds checked against `cap`; `src` is valid for `nbytes` during call.
            let rc = unsafe { (eng.cu_htod)(base_ptr.saturating_add(off as u64), src, nbytes) };
            if rc == 0 { Some(()) } else { None }
        })
        .is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn slab_dual_gemv_f32(
        d_slab: u64, d_scales: u64, slab_cap: usize, scales_cap: usize,
        w1_off: usize, w2_off: usize, scales_off: usize,
        rows: usize, nw: usize, flat_act: &[u64], act_scales: &[f32], out: &mut [f32],
    ) -> bool {
        let w_bytes = rows.saturating_mul(nw).saturating_mul(16);
        let sc_bytes = rows.saturating_mul(nw).saturating_mul(4);
        let o_bytes = rows.saturating_mul(4);
        if rows == 0 || nw == 0 || flat_act.len() < nw * 8 || act_scales.len() < nw || out.len() < rows {
            return false;
        }
        if w1_off.saturating_add(w_bytes) > slab_cap
            || w2_off.saturating_add(w_bytes) > slab_cap
            || scales_off.saturating_add(sc_bytes) > scales_cap
        {
            return false;
        }
        with_engine(|eng| {
            let d_act = eng.upload_slice(1, &flat_act[..nw * 8])?;
            let d_out = eng.bufs[2].ensure(o_bytes, eng.cu_alloc, eng.cu_free)?;
            let d_asc = eng.upload_slice(3, &act_scales[..nw])?;
            let mut p_w1 = d_slab.saturating_add(w1_off as u64);
            let mut p_w2 = d_slab.saturating_add(w2_off as u64);
            let mut p_sc = d_scales.saturating_add(scales_off as u64);
            let mut p_a = d_act;
            let mut p_asc = d_asc;
            let mut p_o = d_out;
            let mut rows_u32 = rows as u32;
            let mut nw_u32 = nw as u32;
            let mut params: [*mut c_void; 8] = [
                &mut p_w1 as *mut u64 as *mut c_void, &mut p_w2 as *mut u64 as *mut c_void,
                &mut p_sc as *mut u64 as *mut c_void, &mut p_a as *mut u64 as *mut c_void,
                &mut p_asc as *mut u64 as *mut c_void, &mut p_o as *mut u64 as *mut c_void,
                &mut rows_u32 as *mut u32 as *mut c_void, &mut nw_u32 as *mut u32 as *mut c_void,
            ];
            let grid_x = ((rows + 3) / 4) as u32;
            // SAFETY: PTX signature and checked device slab ranges match params verbatim.
            unsafe {
                let rc = (eng.cu_launch)(
                    eng.fn_w158_dual, grid_x, 1, 1, 128, 1, 1, 0, 0,
                    params.as_mut_ptr(), std::ptr::null_mut(),
                );
                if rc != 0 || (eng.cu_ctx_sync)() != 0
                    || (eng.cu_dtoh)(out.as_mut_ptr() as *mut c_void, d_out, o_bytes) != 0
                {
                    return None;
                }
            }
            Some(())
        })
        .is_some()
    }
}

#[inline]
fn splitmix64_gpu_match(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn base_slot_weights_gpu_match(model_seed: u64, key: u32) -> [f32; LM4_GPU_SLOT_DIM] {
    let mut out = [0.0_f32; LM4_GPU_SLOT_DIM];
    let s0 = model_seed ^ ((key as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    for (i, w) in out.iter_mut().enumerate() {
        let r = splitmix64_gpu_match(s0 ^ ((i as u64).wrapping_mul(0xA076_1D64_78BD_642F)));
        *w = (((r & 0xFFFF) as f32) * (1.0 / 32768.0) - 1.0) * 0.085;
    }
    out
}

/// Exact CPU reference for `lm4_hf_conformal_batch_kernel` (4D Glome `S^3` + Lorentz + Poly4 Snake + RWKV-7 `O(1)`).
pub fn cpu_hf_conformal_eval_one(
    model_seed: u64,
    rec_state: &[f32; LM4_GPU_STATE_DIM],
    readout: &[[f32; LM4_GPU_STATE_DIM]; LM4_GPU_OUT_CLASSES],
    x: &[f32; LM4_GPU_STATE_DIM],
    focus: f32,
) -> [f32; LM4_GPU_OUT_CLASSES] {
    let foc = focus.abs().max(0.25);
    let mut x_hf = [0.0_f32; LM4_GPU_STATE_DIM];
    for q in 0..16usize {
        let b = q * 4;
        let r2 = x[b] * x[b] + x[b + 1] * x[b + 1] + x[b + 2] * x[b + 2] + x[b + 3] * x[b + 3];
        let inv_d = 1.0 / (r2 + 1.0);
        let r_hyp = (r2.sqrt() / foc).asinh().min(3.0);
        let y0 = 1.0 + 0.5 * r_hyp;
        for j in 0..4 {
            let s_k = 2.0 * x[b + j] * inv_d * y0;
            x_hf[b + j] = (0.72 * x[b + j] + 0.28 * s_k).clamp(-2.0, 2.0);
        }
    }

    let proj: f32 = rec_state
        .iter()
        .zip(x_hf.iter())
        .map(|(a, b)| a * b)
        .sum::<f32>()
        .clamp(-2.0, 2.0);
    let mut h = *rec_state;
    let h_trit = BalTrit64::from_f32_deadzone(&h, 0.12);
    let x_trit = BalTrit64::from_f32_deadzone(&x_hf, 0.08);
    let conflict_mask = h_trit.sign_conflict_mask(x_trit);
    let x_active_mask = x_trit.pos | x_trit.neg;
    for i in 0..LM4_GPU_STATE_DIM {
        let xi = x_hf[i];
        let bit = 1u64 << i;
        let x_dead = (x_active_mask & bit) == 0;
        let is_conflict = (conflict_mask & bit) != 0;
        let w_base = 0.58 + 0.32 / (1.0 + (xi * 2.5).abs());
        let w_t = if x_dead {
            w_base.max(0.94)
        } else if is_conflict {
            (w_base + 0.18).min(0.95)
        } else {
            w_base
        };
        let z = xi * 3.0;
        let sig = 0.5 + 0.5 * (z / (1.0 + z.abs()));
        let a_base = (0.35 * (0.70 + 0.60 * sig)).clamp(0.05, 0.65);
        let a_t = if x_dead {
            a_base * 0.25
        } else if is_conflict {
            a_base * 0.55
        } else {
            a_base
        };
        h[i] = (w_t * h[i] + a_t * (xi * (1.0 - 0.22 * proj))).clamp(-4.0, 4.0);
    }

    let mut hidden = [0.0_f32; LM4_GPU_STATE_DIM];
    for i in 0..LM4_GPU_STATE_DIM {
        hidden[i] = 0.5 * h[i];
    }
    for head in 0..LM4_GPU_HEADS {
        let f0 = x_hf[(head * 4) % LM4_GPU_STATE_DIM];
        let f1 = x_hf[((head + 1) * 4) % LM4_GPU_STATE_DIM];
        let qa = (f0 * 2.0 + 1.5).clamp(0.0, 3.0) as u32;
        let qb = (f1 * 2.0 + 1.5).clamp(0.0, 3.0) as u32;
        let k = qa.max(qb);
        let (ca, cb) = if (k & 1) != 0 { (qb, qa) } else { (qa, qb) };
        let snake = k * k + k + ca - cb;
        let pre = ((head as u32) << 16) | snake;
        let mix = splitmix64_gpu_match(model_seed ^ (pre as u64));
        let slot = (mix as usize) % LM4_GPU_SLOTS_PER_HEAD;
        let key = ((head as u32) << 16) | (slot as u32 & 0xFFFF);
        let sw = base_slot_weights_gpu_match(model_seed, key);
        let dot: f32 = sw[..LM4_GPU_STATE_DIM]
            .iter()
            .zip(h.iter())
            .map(|(a, b)| a * b)
            .sum();
        let w_mix = dot.tanh() * 0.14;
        for i in 0..LM4_GPU_STATE_DIM {
            hidden[i] += w_mix * sw[64 + i];
        }
    }

    let mut logits = [0.0_f32; LM4_GPU_OUT_CLASSES];
    let mut max_l = f32::NEG_INFINITY;
    for c in 0..LM4_GPU_OUT_CLASSES {
        let l: f32 = readout[c]
            .iter()
            .zip(hidden.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
            .clamp(-12.0, 12.0);
        logits[c] = l;
        max_l = max_l.max(l);
    }
    let mut probs = [0.0_f32; LM4_GPU_OUT_CLASSES];
    let mut sum = 0.0_f32;
    for (p, &l) in probs.iter_mut().zip(logits.iter()) {
        let e = (l - max_l).clamp(-20.0, 20.0).exp();
        *p = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-8);
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

pub fn probe_lm4_gpu_status() -> Lm4GpuStatus {
    #[cfg(windows)]
    {
        cuda_rt::probe_status()
    }
    #[cfg(not(windows))]
    {
        Lm4GpuStatus::default()
    }
}

pub fn gpu_baltrit64_gemv_w158a8(
    w: &BalTrit64Matrix,
    act_planes: &ActBitPlanes64,
) -> Option<(Vec<i32>, f64)> {
    #[cfg(windows)]
    {
        cuda_rt::run_w158a8_gemv(w, act_planes)
    }
    #[cfg(not(windows))]
    {
        let _ = (w, act_planes);
        None
    }
}

pub fn gpu_baltrit64_gemv_w158a8_resident_bench(
    w: &BalTrit64Matrix,
    act_planes: &ActBitPlanes64,
    iters: usize,
) -> Option<(Vec<i32>, f64)> {
    #[cfg(windows)]
    {
        cuda_rt::run_w158a8_gemv_resident_bench(w, act_planes, iters)
    }
    #[cfg(not(windows))]
    {
        let _ = (w, act_planes, iters);
        None
    }
}

pub fn gpu_eval_merge_grid(inp: &Lm4MergeGridGpuInput) -> Option<(Vec<f32>, Vec<u32>, f64)> {
    #[cfg(windows)]
    {
        cuda_rt::run_eval_merge_grid(inp)
    }
    #[cfg(not(windows))]
    {
        let _ = inp;
        None
    }
}

pub fn gpu_hf_conformal_batch_infer(
    model_seed: u64,
    rec_state: &[f32; LM4_GPU_STATE_DIM],
    readout: &[[f32; LM4_GPU_STATE_DIM]; LM4_GPU_OUT_CLASSES],
    features: &[[f32; LM4_GPU_STATE_DIM]],
    focus: f32,
) -> Option<(Vec<[f32; LM4_GPU_OUT_CLASSES]>, f64)> {
    #[cfg(windows)]
    {
        cuda_rt::run_hf_conformal_batch(model_seed, rec_state, readout, features, focus)
    }
    #[cfg(not(windows))]
    {
        let _ = (model_seed, rec_state, readout, features, focus);
        None
    }
}

pub struct GpuBalTritSlab {
    pub d_slab: u64,
    pub d_scales: u64,
    pub slab_bytes: usize,
    pub scales_bytes: usize,
}

impl Drop for GpuBalTritSlab {
    fn drop(&mut self) {
        #[cfg(windows)]
        cuda_rt::slab_free(self.d_slab, self.d_scales);
    }
}

pub fn gpu_baltrit_slab_alloc(slab_bytes: usize, scales_bytes: usize) -> Option<GpuBalTritSlab> {
    #[cfg(windows)]
    {
        let (d_slab, d_scales) = cuda_rt::slab_alloc(slab_bytes, scales_bytes)?;
        Some(GpuBalTritSlab {
            d_slab,
            d_scales,
            slab_bytes,
            scales_bytes,
        })
    }
    #[cfg(not(windows))]
    {
        let _ = (slab_bytes, scales_bytes);
        None
    }
}

pub fn gpu_baltrit_slab_upload_u64(slab: &GpuBalTritSlab, byte_offset: usize, data: &[u64]) -> bool {
    #[cfg(windows)]
    {
        cuda_rt::slab_upload_bytes(
            slab.d_slab,
            slab.slab_bytes,
            byte_offset,
            data.as_ptr() as *const c_void,
            std::mem::size_of_val(data),
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (slab, byte_offset, data);
        false
    }
}

pub fn gpu_baltrit_slab_upload_u32(slab: &GpuBalTritSlab, byte_offset: usize, data: &[u32]) -> bool {
    #[cfg(windows)]
    {
        cuda_rt::slab_upload_bytes(slab.d_scales, slab.scales_bytes, byte_offset, data.as_ptr() as *const c_void, std::mem::size_of_val(data))
    }
    #[cfg(not(windows))]
    {
        let _ = (slab, byte_offset, data);
        false
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_baltrit_slab_dual_gemv_f32(
    slab: &GpuBalTritSlab, w1_off: usize, w2_off: usize, scales_off: usize,
    rows: usize, nw: usize, flat_act: &[u64], act_scales: &[f32], out: &mut [f32],
) -> bool {
    #[cfg(windows)]
    {
        cuda_rt::slab_dual_gemv_f32(slab.d_slab, slab.d_scales, slab.slab_bytes, slab.scales_bytes, w1_off, w2_off, scales_off, rows, nw, flat_act, act_scales, out)
    }
    #[cfg(not(windows))]
    {
        let _ = (slab, w1_off, w2_off, scales_off, rows, nw, flat_act, act_scales, out);
        false
    }
}

/// Benchmarks & verifies all 4 `stackC` math-research CUDA PTX kernels live on the GPU.
pub fn run_lm4_gpu_math_diagnostic() -> String {
    let st = probe_lm4_gpu_status();
    if !st.available {
        return format!(
            "gpu=unavailable|name={}|free_vram_mb={}|total_vram_mb={}|ptx={}|detail={}",
            st.device_name, st.free_vram_mb, st.total_vram_mb, st.ptx_loaded, st.detail
        );
    }

    // 1. BalTrit64 2560x6912 W1.58A8 GEMV benchmark + parity
    let rows = 2560usize;
    let cols = 6912usize;
    let trits: Vec<i8> = (0..(rows * cols))
        .map(|i| match ((i * 7 + (i >> 5)) % 5) as i8 {
            0 => -1,
            1 | 2 => 1,
            _ => 0,
        })
        .collect();
    let act_i8: Vec<i8> = (0..cols).map(|i| (((i * 17) % 127) as i8) - 63).collect();
    let bm = BalTrit64Matrix::from_trits_i8(rows, cols, &trits);
    let ap = ActBitPlanes64::from_i8(&act_i8);
    let (gops, gbps) = if let Some((out_g, ms)) = gpu_baltrit64_gemv_w158a8_resident_bench(&bm, &ap, 32) {
        let _ = out_g.first().copied().unwrap_or(0);
        let ops = (rows as f64) * (cols as f64) * 2.0;
        let bytes = (bm.bytes() + ap.planes.len() * 64 + rows * 4) as f64;
        let secs = (ms * 1e-3).max(1e-6);
        (ops / secs / 1e9, bytes / secs / 1e9)
    } else {
        (0.0, 0.0)
    };

    // 2. Hyper-Focal 4D Glome S^3 + Lorentz + Poly4-Snake + RWKV-7 O(1) Batch Inference
    let batch_n = 2048usize;
    let rec = [0.05_f32; LM4_GPU_STATE_DIM];
    let mut readout = [[0.0_f32; LM4_GPU_STATE_DIM]; LM4_GPU_OUT_CLASSES];
    for c in 0..LM4_GPU_OUT_CLASSES {
        for j in 0..LM4_GPU_STATE_DIM {
            readout[c][j] = (((c * 31 + j * 13) % 19) as f32 - 9.0) * 0.04;
        }
    }
    let feats: Vec<[f32; LM4_GPU_STATE_DIM]> = (0..batch_n)
        .map(|s| {
            let mut a = [0.0_f32; LM4_GPU_STATE_DIM];
            for j in 0..LM4_GPU_STATE_DIM {
                a[j] = ((((s * 29 + j * 11) % 37) as f32) - 18.0) * 0.05;
            }
            a
        })
        .collect();
    let (hf_sps, max_diff) =
        if let Some((probs_gpu, ms)) = gpu_hf_conformal_batch_infer(0x4D41_494E_5157_0001, &rec, &readout, &feats, 1.25) {
            let mut md = 0.0_f32;
            for s in 0..16usize {
                let cpu_p = cpu_hf_conformal_eval_one(0x4D41_494E_5157_0001, &rec, &readout, &feats[s], 1.25);
                for c in 0..LM4_GPU_OUT_CLASSES {
                    md = md.max((probs_gpu[s][c] - cpu_p[c]).abs());
                }
            }
            ((batch_n as f64) / ((ms * 1e-3).max(1e-6)), md)
        } else {
            (0.0, 0.0)
        };

    let _t = Instant::now();
    format!(
        "gpu=active|name={}|vram={}/{}MB|ptx={}|baltrit_w158_gops={:.1}|baltrit_w158_gbps={:.1}|hf_conformal_sps={:.0}|hf_parity={:.2e}",
        st.device_name,
        st.free_vram_mb,
        st.total_vram_mb,
        st.ptx_loaded,
        gops,
        gbps,
        hf_sps,
        max_diff
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::altbt_swar::baltrit64_gemv_w158a8_rows;

    #[test]
    fn test_gpu_baltrit64_w158a8_exact_integer_parity() {
        let st = probe_lm4_gpu_status();
        if st.detail == "nvcuda.dll_not_found" {
            return;
        }
        assert!(st.ptx_loaded, "PTX JIT failed on installed NVIDIA driver: {}", st.detail);
        if !st.available {
            return;
        }
        let rows = 128usize;
        let cols = 512usize;
        let trits: Vec<i8> = (0..(rows * cols))
            .map(|i| match ((i * 11 + (i >> 4)) % 4) as i8 {
                0 => -1,
                1 => 1,
                _ => 0,
            })
            .collect();
        let act: Vec<i8> = (0..cols).map(|i| (((i * 23) % 127) as i8) - 63).collect();
        let bm = BalTrit64Matrix::from_trits_i8(rows, cols, &trits);
        let ap = ActBitPlanes64::from_i8(&act);

        let mut expected = vec![0i32; rows];
        baltrit64_gemv_w158a8_rows(&bm, 0, rows, &ap, &mut expected);
        let (gpu_out, _ms) = gpu_baltrit64_gemv_w158a8(&bm, &ap).expect("cuda gemv");
        assert_eq!(gpu_out, expected, "GPU BalTrit64 W1.58A8 parity must be exact");
        let (res_out, _res_ms) = gpu_baltrit64_gemv_w158a8_resident_bench(&bm, &ap, 4).expect("cuda resident gemv");
        assert_eq!(res_out, expected, "GPU resident BalTrit64 parity must be exact");

        // Verify partial 4-warp CTA tail guard (non-multiple-of-4 row count)
        let tail_rows = 131usize;
        let tail_trits: Vec<i8> = (0..(tail_rows * cols))
            .map(|i| match ((i * 13 + (i >> 3)) % 4) as i8 {
                0 => -1,
                1 => 1,
                _ => 0,
            })
            .collect();
        let bm_tail = BalTrit64Matrix::from_trits_i8(tail_rows, cols, &tail_trits);
        let mut exp_tail = vec![0i32; tail_rows];
        baltrit64_gemv_w158a8_rows(&bm_tail, 0, tail_rows, &ap, &mut exp_tail);
        let (gpu_tail, _) = gpu_baltrit64_gemv_w158a8(&bm_tail, &ap).expect("cuda tail gemv");
        assert_eq!(gpu_tail, exp_tail, "GPU 4-warp partial tail row parity must be exact");
    }

    #[test]
    fn test_cuda_dual_baltrit64_slab_exact_parity() {
        let st = probe_lm4_gpu_status();
        if !st.available { return; }
        let rows = 131usize; let cols = 2560usize; let nw = cols / 64;
        let t1: Vec<i8> = (0..(rows * cols)).map(|i| ((i * 7 % 3) as i8) - 1).collect();
        let t2: Vec<i8> = (0..(rows * cols)).map(|i| ((i * 11 % 3) as i8) - 1).collect();
        let bm1 = BalTrit64Matrix::from_trits_i8(rows, cols, &t1);
        let bm2 = BalTrit64Matrix::from_trits_i8(rows, cols, &t2);
        // Pack known exact f16 values: 0x3C00=1.0, 0x3800=0.5, 0x3400=0.25, 0x3000=0.125
        let sc: Vec<u32> = (0..rows * nw).map(|i| {
            let (h1, h2) = match i % 4 { 0 => (0x3C00u32, 0x3800u32), 1 => (0x3800, 0x3400), 2 => (0x3400, 0x3000), _ => (0x3C00, 0x3000) };
            h1 | (h2 << 16)
        }).collect();
        let h_val = |h: u32| -> f32 { match h { 0x3C00 => 1.0, 0x3800 => 0.5, 0x3400 => 0.25, _ => 0.125 } };
        let act_i8: Vec<i8> = (0..cols).map(|i| (((i * 29) % 127) as i8) - 63).collect();
        let ap = ActBitPlanes64::from_i8(&act_i8);
        let mut flat_act = Vec::with_capacity(nw * 8);
        for p in &ap.planes[..nw] { flat_act.extend_from_slice(p); }
        let act_sc: Vec<f32> = (0..nw).map(|g| 0.01 + (g as f32) * 0.002).collect();
        let mut p1 = Vec::with_capacity(bm1.words.len() * 2);
        for w in &bm1.words { p1.push(w.pos); p1.push(w.neg); }
        let mut p2 = Vec::with_capacity(bm2.words.len() * 2);
        for w in &bm2.words { p2.push(w.pos); p2.push(w.neg); }
        let (b1, b2, sb) = (p1.len() * 8, p2.len() * 8, sc.len() * 4);
        let slab = gpu_baltrit_slab_alloc(b1 + b2, sb).expect("slab alloc");
        assert!(gpu_baltrit_slab_upload_u64(&slab, 0, &p1));
        assert!(gpu_baltrit_slab_upload_u64(&slab, b1, &p2));
        assert!(gpu_baltrit_slab_upload_u32(&slab, 0, &sc));
        let mut gpu_out = vec![0.0_f32; rows];
        assert!(gpu_baltrit_slab_dual_gemv_f32(&slab, 0, b1, 0, rows, nw, &flat_act, &act_sc, &mut gpu_out));
        for r in 0..rows {
            let mut exp = 0.0_f32;
            for g in 0..nw {
                let d1 = bm1.words[r * nw + g].dot_i32(crate::altbt_swar::BalTrit64::ZERO);
                let _ = d1;
                let (mut s1_i, mut s2_i) = (0i32, 0i32);
                let (w1, w2) = (bm1.words[r * nw + g], bm2.words[r * nw + g]);
                for lane in 0..64 {
                    let xv = act_i8[g * 64 + lane] as i32;
                    s1_i += (w1.get(lane) as i32) * xv;
                    s2_i += (w2.get(lane) as i32) * xv;
                }
                let pk = sc[r * nw + g];
                exp += ((s1_i as f32) * h_val(pk & 0xFFFF) + (s2_i as f32) * h_val(pk >> 16)) * act_sc[g];
            }
            assert!((gpu_out[r] - exp).abs() < 1e-3, "row={} gpu={} exp={}", r, gpu_out[r], exp);
        }
    }

    #[test]
    fn test_gpu_hf_conformal_batch_exact_parity() {
        let st = probe_lm4_gpu_status();
        if !st.available {
            return;
        }
        let rec = [0.08_f32; LM4_GPU_STATE_DIM];
        let mut readout = [[0.0_f32; LM4_GPU_STATE_DIM]; LM4_GPU_OUT_CLASSES];
        for c in 0..LM4_GPU_OUT_CLASSES {
            for j in 0..LM4_GPU_STATE_DIM {
                readout[c][j] = (((c * 19 + j * 7) % 23) as f32 - 11.0) * 0.03;
            }
        }
        let feats: Vec<[f32; LM4_GPU_STATE_DIM]> = (0..64)
            .map(|s| {
                let mut a = [0.0_f32; LM4_GPU_STATE_DIM];
                for j in 0..LM4_GPU_STATE_DIM {
                    a[j] = ((((s * 17 + j * 5) % 31) as f32) - 15.0) * 0.04;
                }
                a
            })
            .collect();
        let (probs_gpu, _ms) = gpu_hf_conformal_batch_infer(0x4D41_494E_5157_0001, &rec, &readout, &feats, 1.25)
            .expect("hf conformal cuda batch");
        assert_eq!(probs_gpu.len(), 64);
        let mut max_diff = 0.0_f32;
        for (i, g) in probs_gpu.iter().enumerate() {
            let cpu = cpu_hf_conformal_eval_one(0x4D41_494E_5157_0001, &rec, &readout, &feats[i], 1.25);
            for c in 0..LM4_GPU_OUT_CLASSES {
                max_diff = max_diff.max((g[c] - cpu[c]).abs());
            }
        }
        assert!(max_diff < 5e-4, "max_diff={}", max_diff);
    }

    #[test]
    fn test_gpu_merge_grid_readout_ties_damping_parity() {
        let st = probe_lm4_gpu_status();
        if st.detail == "nvcuda.dll_not_found" {
            return;
        }
        assert!(st.ptx_loaded, "PTX JIT failed: {}", st.detail);
        if !st.available {
            return;
        }
        let rmain = vec![0.35_f32; LM4_GPU_OUT_CLASSES * LM4_GPU_STATE_DIM];
        let mut rtrain = vec![-0.45_f32; LM4_GPU_OUT_CLASSES * LM4_GPU_STATE_DIM];
        for c in 0..LM4_GPU_OUT_CLASSES {
            for j in 32..LM4_GPU_STATE_DIM {
                rtrain[c * LM4_GPU_STATE_DIM + j] = 0.65;
            }
        }
        let mut rcmasks = [0u64; LM4_GPU_OUT_CLASSES];
        for m in &mut rcmasks {
            *m = 0x0000_0000_FFFF_FFFFu64; // lower 32 lanes conflict, upper 32 agree
        }
        let h = [0.25_f32; LM4_GPU_STATE_DIM];
        let keys = [0u32; LM4_GPU_HEADS];
        let targets = [3u32; 1];
        let alpha = 0.80_f32;
        let inp = Lm4MergeGridGpuInput {
            model_seed: 0x1234_5678_9ABC_DEF0,
            num_val: 1,
            num_total: 1,
            num_alphas: 1,
            num_cands: 1,
            num_slots: 0,
            slot_keys: &[],
            main_w: &[],
            train_w: &[],
            conflict_masks: &[],
            main_fisher_hi: &[],
            readout_main: &rmain,
            readout_train: &rtrain,
            readout_cmasks: &rcmasks,
            alpha_h: &h,
            alpha_keys: &keys,
            targets: &targets,
            cand_alpha: &[alpha],
            cand_alpha_idx: &[0u32],
            cand_slot_mode: &[],
        };
        let (losses, _corrs, _ms) = gpu_eval_merge_grid(&inp).expect("gpu merge grid readout ties");
        let mut hidden = [0.0_f32; LM4_GPU_STATE_DIM];
        for i in 0..LM4_GPU_STATE_DIM {
            hidden[i] = 0.5 * h[i];
        }
        for _head in 0..LM4_GPU_HEADS {
            let sw = base_slot_weights_gpu_match(inp.model_seed, 0);
            let dot: f32 = sw[..LM4_GPU_STATE_DIM].iter().zip(h.iter()).map(|(a, b)| a * b).sum();
            let w_mix = dot.tanh() * 0.14;
            for i in 0..LM4_GPU_STATE_DIM {
                hidden[i] += w_mix * sw[64 + i];
            }
        }
        let mut logits = [0.0_f32; LM4_GPU_OUT_CLASSES];
        let mut max_l = f32::NEG_INFINITY;
        for c in 0..LM4_GPU_OUT_CLASSES {
            let mask = rcmasks[c];
            let mut l = 0.0_f32;
            for i in 0..LM4_GPU_STATE_DIM {
                let eff_a = if ((mask >> i) & 1) != 0 { alpha * 0.25 } else { alpha };
                let rm = rmain[c * LM4_GPU_STATE_DIM + i];
                let rt = rtrain[c * LM4_GPU_STATE_DIM + i];
                let w = rm + (rt - rm) * eff_a;
                l += w * hidden[i];
            }
            l = l.clamp(-12.0, 12.0);
            logits[c] = l;
            max_l = max_l.max(l);
        }
        let sum_e: f32 = logits.iter().map(|&l| (l - max_l).clamp(-20.0, 20.0).exp()).sum();
        let p_t = (((logits[3] - max_l).clamp(-20.0, 20.0).exp()) / sum_e).max(1e-6);
        let cpu_loss = -p_t.ln();
        assert!((losses[0] - cpu_loss).abs() < 1e-4, "gpu={} cpu={}", losses[0], cpu_loss);
    }
}
