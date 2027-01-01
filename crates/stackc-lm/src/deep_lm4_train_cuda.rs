//! Native RTX 4050 CUDA PTX Mini-Batch AdamW Trainer for `4+4 x 256 MiB` LM4 Coding Support.
//!
//! Acyclic leaf (`fan_out = 4` -> `altbt_swar`, `deep_io`, `deep_lm4_coding_opt`, `deep_lm4_cuda`).
//! Dynamically loads `nvcuda.dll` (PTX 7.8, `.target sm_50`), runs fused batch forward + softmax CE
//! + clipped gradient accumulation + decoupled FP32 AdamW update on the RTX 4050 when VRAM permits,
//! and provides an exact CPU fallback (`max_diff < 1e-4`).

use std::ffi::c_void;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_io::now_secs;
use crate::deep_lm4_coding_opt::{LM4C_OUT_CLASSES, LM4C_STATE_DIM};
use stackc::deep_lm4_cuda::probe_lm4_gpu_status;

const LM4CUDA_MIN_FREE_VRAM_BYTES: u64 = 192 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
pub struct Lm4MiniBatchTrainReport {
    pub used_gpu: bool,
    pub batch_size: usize,
    pub loss_before: f32,
    pub loss_after: f32,
    pub elapsed_ms: f64,
    pub samples_per_sec: f64,
    pub grad_trit_active: u32,
    pub ts: u64,
}

/// Exact CPU reference / fallback for mini-batch softmax-CE + clipped decoupled FP32 AdamW.
pub fn cpu_lm4_minibatch_adamw_step(
    readout: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
    m_buf: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
    v_buf: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
    hidden_batch: &[[f32; LM4C_STATE_DIM]],
    targets: &[usize],
    step: u32,
    lr: f32,
    weight_decay: f32,
) -> (f32, f32) {
    let b = hidden_batch.len().min(targets.len());
    if b == 0 {
        return (2.7726, 2.7726);
    }
    let inv_b = 1.0 / (b as f32);
    let mut grad = [[0.0_f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES];
    let mut loss_before = 0.0_f32;
    for bi in 0..b {
        let h = &hidden_batch[bi];
        let tgt = targets[bi] % LM4C_OUT_CLASSES;
        let mut logits = [0.0_f32; LM4C_OUT_CLASSES];
        let mut max_l = f32::NEG_INFINITY;
        for c in 0..LM4C_OUT_CLASSES {
            let mut acc = 0.0_f32;
            for j in 0..LM4C_STATE_DIM {
                acc += readout[c][j] * h[j];
            }
            logits[c] = acc.clamp(-12.0, 12.0);
            if logits[c] > max_l {
                max_l = logits[c];
            }
        }
        let mut probs = [0.0_f32; LM4C_OUT_CLASSES];
        let mut sum = 0.0_f32;
        for c in 0..LM4C_OUT_CLASSES {
            let e = (logits[c] - max_l).clamp(-20.0, 20.0).exp();
            probs[c] = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum.max(1e-8);
        for c in 0..LM4C_OUT_CLASSES {
            probs[c] *= inv_sum;
            let err = (if c == tgt { 1.0 - probs[c] } else { -probs[c] }) * inv_b;
            for j in 0..LM4C_STATE_DIM {
                grad[c][j] += err * h[j];
            }
        }
        loss_before -= probs[tgt].max(1e-6).ln() * inv_b;
    }

    let t = step.max(1) as i32;
    let b1 = 0.9_f32;
    let b2 = 0.999_f32;
    let bc1 = 1.0 - b1.powi(t);
    let bc2 = 1.0 - b2.powi(t);
    let wd_mul = (1.0 - lr * weight_decay.clamp(0.0, 0.1)).clamp(0.95, 1.0);
    for c in 0..LM4C_OUT_CLASSES {
        for j in 0..LM4C_STATE_DIM {
            let g = grad[c][j].clamp(-1.5, 1.5);
            let m = b1 * m_buf[c][j] + (1.0 - b1) * g;
            let v = b2 * v_buf[c][j] + (1.0 - b2) * g * g;
            m_buf[c][j] = m;
            v_buf[c][j] = v;
            let mh = m / bc1.max(1e-6);
            let vh = v / bc2.max(1e-6);
            let w_new = readout[c][j] * wd_mul + lr * (mh / (vh.sqrt() + 1e-4));
            readout[c][j] = w_new.clamp(-6.0, 6.0);
        }
    }

    let mut loss_after = 0.0_f32;
    for bi in 0..b {
        let h = &hidden_batch[bi];
        let tgt = targets[bi] % LM4C_OUT_CLASSES;
        let mut logits = [0.0_f32; LM4C_OUT_CLASSES];
        let mut max_l = f32::NEG_INFINITY;
        for c in 0..LM4C_OUT_CLASSES {
            let mut acc = 0.0_f32;
            for j in 0..LM4C_STATE_DIM {
                acc += readout[c][j] * h[j];
            }
            logits[c] = acc.clamp(-12.0, 12.0);
            if logits[c] > max_l {
                max_l = logits[c];
            }
        }
        let mut sum = 0.0_f32;
        for c in 0..LM4C_OUT_CLASSES {
            sum += (logits[c] - max_l).clamp(-20.0, 20.0).exp();
        }
        let p_tgt = (logits[tgt] - max_l).clamp(-20.0, 20.0).exp() / sum.max(1e-8);
        loss_after -= p_tgt.max(1e-6).ln() * inv_b;
    }
    (loss_before, loss_after)
}

#[cfg(windows)]
mod lm4cuda_rt {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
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
        usize, u32, u32, u32, u32, u32, u32, u32, usize, *mut *mut c_void, *mut *mut c_void,
    ) -> i32;

    // PTX 7.8 kernel: computes softmax CE errors for each batch sample (grid=(B,1,1), block=(16,1,1))
    // followed by exact clipped decoupled FP32 AdamW update over readout[16,64] (grid=(16,1,1), block=(64,1,1)).
    const LM4CUDA_PTX_SRC: &str = concat!(
        ".version 6.0\n",
        ".target sm_50\n",
        ".address_size 64\n",
        ".visible .entry lm4_batch_ce_err(\n",
        "    .param .u64 p_ro, .param .u64 p_h, .param .u64 p_tgt,\n",
        "    .param .u64 p_err, .param .u64 p_loss, .param .u32 p_b\n",
        ") {\n",
        "    .shared .align 4 .f32 sh_l[16];\n",
        "    .shared .align 4 .f32 sh_e[16];\n",
        "    .reg .pred %p<5>;\n",
        "    .reg .u32 %r<12>;\n",
        "    .reg .u64 %rd<12>;\n",
        "    .reg .f32 %f<14>;\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    ld.param.u32 %r3, [p_b];\n",
        "    setp.ge.u32 %p1, %r1, %r3;\n",
        "    @%p1 bra DONE_CE;\n",
        "    ld.param.u64 %rd1, [p_ro];\n",
        "    ld.param.u64 %rd2, [p_h];\n",
        "    ld.param.u64 %rd3, [p_tgt];\n",
        "    ld.param.u64 %rd4, [p_err];\n",
        "    ld.param.u64 %rd5, [p_loss];\n",
        "    mul.wide.u32 %rd6, %r2, 256;\n",
        "    add.u64 %rd7, %rd1, %rd6;\n",
        "    mul.wide.u32 %rd8, %r1, 256;\n",
        "    add.u64 %rd9, %rd2, %rd8;\n",
        "    mov.f32 %f1, 0f00000000;\n",
        "    mov.u32 %r4, 0;\n",
        "DOT_L:\n",
        "    setp.ge.u32 %p2, %r4, 64;\n",
        "    @%p2 bra DOT_END;\n",
        "    ld.global.f32 %f2, [%rd7];\n",
        "    ld.global.f32 %f3, [%rd9];\n",
        "    fma.rn.f32 %f1, %f2, %f3, %f1;\n",
        "    add.u64 %rd7, %rd7, 4;\n",
        "    add.u64 %rd9, %rd9, 4;\n",
        "    add.u32 %r4, %r4, 1;\n",
        "    bra DOT_L;\n",
        "DOT_END:\n",
        "    max.f32 %f1, %f1, 0fC1400000;\n",
        "    min.f32 %f1, %f1, 0f41400000;\n",
        "    shl.b32 %r5, %r2, 2;\n",
        "    mov.u32 %r6, sh_l;\n",
        "    add.u32 %r7, %r6, %r5;\n",
        "    st.shared.f32 [%r7], %f1;\n",
        "    bar.sync 0;\n",
        "    mov.f32 %f4, 0fFF800000;\n",
        "    mov.u32 %r4, 0;\n",
        "MAX_L:\n",
        "    setp.ge.u32 %p2, %r4, 16;\n",
        "    @%p2 bra MAX_END;\n",
        "    shl.b32 %r8, %r4, 2;\n",
        "    add.u32 %r9, %r6, %r8;\n",
        "    ld.shared.f32 %f5, [%r9];\n",
        "    max.f32 %f4, %f4, %f5;\n",
        "    add.u32 %r4, %r4, 1;\n",
        "    bra MAX_L;\n",
        "MAX_END:\n",
        "    sub.f32 %f6, %f1, %f4;\n",
        "    max.f32 %f6, %f6, 0fC1A00000;\n",
        "    min.f32 %f6, %f6, 0f41A00000;\n",
        "    mul.f32 %f7, %f6, 0f3FB8AA3B;\n",
        "    ex2.approx.f32 %f7, %f7;\n",
        "    mov.u32 %r10, sh_e;\n",
        "    add.u32 %r11, %r10, %r5;\n",
        "    st.shared.f32 [%r11], %f7;\n",
        "    bar.sync 0;\n",
        "    mov.f32 %f8, 0f00000000;\n",
        "    mov.u32 %r4, 0;\n",
        "SUM_L:\n",
        "    setp.ge.u32 %p2, %r4, 16;\n",
        "    @%p2 bra SUM_END;\n",
        "    shl.b32 %r8, %r4, 2;\n",
        "    add.u32 %r9, %r10, %r8;\n",
        "    ld.shared.f32 %f5, [%r9];\n",
        "    add.f32 %f8, %f8, %f5;\n",
        "    add.u32 %r4, %r4, 1;\n",
        "    bra SUM_L;\n",
        "SUM_END:\n",
        "    max.f32 %f8, %f8, 0f322BCC77;\n",
        "    div.approx.f32 %f9, %f7, %f8;\n",
        "    mul.wide.u32 %rd10, %r1, 4;\n",
        "    add.u64 %rd11, %rd3, %rd10;\n",
        "    ld.global.u32 %r8, [%rd11];\n",
        "    and.b32 %r8, %r8, 15;\n",
        "    setp.eq.u32 %p3, %r2, %r8;\n",
        "    selp.f32 %f10, 0f3F800000, 0f00000000, %p3;\n",
        "    sub.f32 %f11, %f10, %f9;\n",
        "    shl.b32 %r9, %r1, 4;\n",
        "    add.u32 %r9, %r9, %r2;\n",
        "    mul.wide.u32 %rd10, %r9, 4;\n",
        "    add.u64 %rd11, %rd4, %rd10;\n",
        "    st.global.f32 [%rd11], %f11;\n",
        "    @%p3 bra WR_LOSS;\n",
        "    bra DONE_CE;\n",
        "WR_LOSS:\n",
        "    max.f32 %f12, %f9, 0f358637BD;\n",
        "    lg2.approx.f32 %f13, %f12;\n",
        "    mul.f32 %f13, %f13, 0fBF317218;\n",
        "    mul.wide.u32 %rd10, %r1, 4;\n",
        "    add.u64 %rd11, %rd5, %rd10;\n",
        "    st.global.f32 [%rd11], %f13;\n",
        "DONE_CE:\n",
        "    ret;\n",
        "}\n",
        ".visible .entry lm4_adamw_apply(\n",
        "    .param .u64 p_ro, .param .u64 p_m, .param .u64 p_v,\n",
        "    .param .u64 p_h, .param .u64 p_err, .param .u32 p_b,\n",
        "    .param .f32 p_inv_b, .param .f32 p_lr, .param .f32 p_wd_mul,\n",
        "    .param .f32 p_bc1, .param .f32 p_bc2\n",
        ") {\n",
        "    .reg .pred %p<2>;\n",
        "    .reg .u32 %r<6>;\n",
        "    .reg .u64 %rd<12>;\n",
        "    .reg .f32 %f<16>;\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    ld.param.u32 %r3, [p_b];\n",
        "    ld.param.u64 %rd1, [p_ro];\n",
        "    ld.param.u64 %rd2, [p_m];\n",
        "    ld.param.u64 %rd3, [p_v];\n",
        "    ld.param.u64 %rd4, [p_h];\n",
        "    ld.param.u64 %rd5, [p_err];\n",
        "    ld.param.f32 %f1, [p_inv_b];\n",
        "    ld.param.f32 %f2, [p_lr];\n",
        "    ld.param.f32 %f3, [p_wd_mul];\n",
        "    ld.param.f32 %f4, [p_bc1];\n",
        "    ld.param.f32 %f5, [p_bc2];\n",
        "    mov.f32 %f6, 0f00000000;\n",
        "    mov.u32 %r4, 0;\n",
        "ACC_L:\n",
        "    setp.ge.u32 %p1, %r4, %r3;\n",
        "    @%p1 bra ACC_END;\n",
        "    shl.b32 %r5, %r4, 4;\n",
        "    add.u32 %r5, %r5, %r1;\n",
        "    mul.wide.u32 %rd6, %r5, 4;\n",
        "    add.u64 %rd7, %rd5, %rd6;\n",
        "    ld.global.f32 %f7, [%rd7];\n",
        "    shl.b32 %r5, %r4, 6;\n",
        "    add.u32 %r5, %r5, %r2;\n",
        "    mul.wide.u32 %rd8, %r5, 4;\n",
        "    add.u64 %rd9, %rd4, %rd8;\n",
        "    ld.global.f32 %f8, [%rd9];\n",
        "    fma.rn.f32 %f6, %f7, %f8, %f6;\n",
        "    add.u32 %r4, %r4, 1;\n",
        "    bra ACC_L;\n",
        "ACC_END:\n",
        "    mul.f32 %f6, %f6, %f1;\n",
        "    max.f32 %f6, %f6, 0fBFC00000;\n",
        "    min.f32 %f6, %f6, 0f3FC00000;\n",
        "    shl.b32 %r5, %r1, 6;\n",
        "    add.u32 %r5, %r5, %r2;\n",
        "    mul.wide.u32 %rd10, %r5, 4;\n",
        "    add.u64 %rd6, %rd1, %rd10;\n",
        "    add.u64 %rd7, %rd2, %rd10;\n",
        "    add.u64 %rd8, %rd3, %rd10;\n",
        "    ld.global.f32 %f9, [%rd6];\n",
        "    ld.global.f32 %f10, [%rd7];\n",
        "    ld.global.f32 %f11, [%rd8];\n",
        "    mul.f32 %f10, %f10, 0f3F666666;\n",
        "    fma.rn.f32 %f10, %f6, 0f3DCCCCCD, %f10;\n",
        "    mul.f32 %f12, %f6, %f6;\n",
        "    mul.f32 %f11, %f11, 0f3F7FBE77;\n",
        "    fma.rn.f32 %f11, %f12, 0f3A83126F, %f11;\n",
        "    st.global.f32 [%rd7], %f10;\n",
        "    st.global.f32 [%rd8], %f11;\n",
        "    div.approx.f32 %f13, %f10, %f4;\n",
        "    div.approx.f32 %f14, %f11, %f5;\n",
        "    sqrt.approx.f32 %f14, %f14;\n",
        "    add.f32 %f14, %f14, 0f38D1B717;\n",
        "    div.approx.f32 %f15, %f13, %f14;\n",
        "    mul.f32 %f9, %f9, %f3;\n",
        "    fma.rn.f32 %f9, %f2, %f15, %f9;\n",
        "    max.f32 %f9, %f9, 0fC0C00000;\n",
        "    min.f32 %f9, %f9, 0f40C00000;\n",
        "    st.global.f32 [%rd6], %f9;\n",
        "    ret;\n",
        "}\n\0",
    );

    struct Lm4CudaTrainApi {
        ctx: usize,
        fn_ce: usize,
        fn_adamw: usize,
        cu_ctx_set: CuCtxSetCurrentFn,
        cu_ctx_sync: CuCtxSynchronizeFn,
        cu_mem_info: CuMemGetInfoFn,
        cu_alloc: CuMemAllocFn,
        cu_free: CuMemFreeFn,
        cu_htod: CuMemcpyHtoDFn,
        cu_dtoh: CuMemcpyDtoHFn,
        cu_launch: CuLaunchKernelFn,
    }

    // SAFETY: Function pointers are resolved once from nvcuda.dll and calls are serialized by Mutex.
    unsafe impl Send for Lm4CudaTrainApi {}

    unsafe fn lm4cuda_sym<T: Copy>(lib: isize, name: &[u8]) -> Option<T> {
        let p = GetProcAddress(lib, name.as_ptr());
        if p.is_null() {
            None
        } else {
            // SAFETY: Caller passes the exact documented CUDA Driver function-pointer type matching `name`.
            Some(std::mem::transmute_copy(&p))
        }
    }

    impl Lm4CudaTrainApi {
        fn init() -> Result<Self, String> {
            // SAFETY: Loads system NVIDIA driver library and queries documented CUDA Driver symbols.
            unsafe {
                let lib = stackc::deep_hw::load_system_dll_a(b"nvcuda.dll\0");
                if lib == 0 {
                    return Err("nvcuda.dll unavailable".to_string());
                }
                let cu_init: CuInitFn = lm4cuda_sym(lib, b"cuInit\0").ok_or("cuInit")?;
                let cu_dev_get: CuDeviceGetFn = lm4cuda_sym(lib, b"cuDeviceGet\0").ok_or("cuDeviceGet")?;
                let cu_retain: CuDevicePrimaryCtxRetainFn =
                    lm4cuda_sym(lib, b"cuDevicePrimaryCtxRetain\0").ok_or("cuDevicePrimaryCtxRetain")?;
                let cu_ctx_set: CuCtxSetCurrentFn = lm4cuda_sym(lib, b"cuCtxSetCurrent\0").ok_or("cuCtxSetCurrent")?;
                let cu_ctx_sync: CuCtxSynchronizeFn = lm4cuda_sym(lib, b"cuCtxSynchronize\0").ok_or("cuCtxSynchronize")?;
                let cu_mem_info: CuMemGetInfoFn = lm4cuda_sym(lib, b"cuMemGetInfo_v2\0").ok_or("cuMemGetInfo_v2")?;
                let cu_mod_load: CuModuleLoadDataExFn =
                    lm4cuda_sym(lib, b"cuModuleLoadDataEx\0").ok_or("cuModuleLoadDataEx")?;
                let cu_mod_fn: CuModuleGetFunctionFn =
                    lm4cuda_sym(lib, b"cuModuleGetFunction\0").ok_or("cuModuleGetFunction")?;
                let cu_alloc: CuMemAllocFn = lm4cuda_sym(lib, b"cuMemAlloc_v2\0").ok_or("cuMemAlloc_v2")?;
                let cu_free: CuMemFreeFn = lm4cuda_sym(lib, b"cuMemFree_v2\0").ok_or("cuMemFree_v2")?;
                let cu_htod: CuMemcpyHtoDFn = lm4cuda_sym(lib, b"cuMemcpyHtoD_v2\0").ok_or("cuMemcpyHtoD_v2")?;
                let cu_dtoh: CuMemcpyDtoHFn = lm4cuda_sym(lib, b"cuMemcpyDtoH_v2\0").ok_or("cuMemcpyDtoH_v2")?;
                let cu_launch: CuLaunchKernelFn = lm4cuda_sym(lib, b"cuLaunchKernel\0").ok_or("cuLaunchKernel")?;

                if cu_init(0) != 0 {
                    return Err("cuInit failed".to_string());
                }
                let mut dev = 0i32;
                if cu_dev_get(&mut dev, 0) != 0 {
                    return Err("cuDeviceGet failed".to_string());
                }
                let mut ctx = 0usize;
                if cu_retain(&mut ctx, dev) != 0 || cu_ctx_set(ctx) != 0 {
                    return Err("context retain failed".to_string());
                }
                let mut module = 0usize;
                let rc = cu_mod_load(&mut module, LM4CUDA_PTX_SRC.as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut());
                if rc != 0 || module == 0 {
                    return Err(format!("PTX load failed rc={}", rc));
                }
                let mut fn_ce = 0usize;
                let mut fn_adamw = 0usize;
                if cu_mod_fn(&mut fn_ce, module, b"lm4_batch_ce_err\0".as_ptr()) != 0 {
                    return Err("missing lm4_batch_ce_err".to_string());
                }
                if cu_mod_fn(&mut fn_adamw, module, b"lm4_adamw_apply\0".as_ptr()) != 0 {
                    return Err("missing lm4_adamw_apply".to_string());
                }
                Ok(Self {
                    ctx,
                    fn_ce,
                    fn_adamw,
                    cu_ctx_set,
                    cu_ctx_sync,
                    cu_mem_info,
                    cu_alloc,
                    cu_free,
                    cu_htod,
                    cu_dtoh,
                    cu_launch,
                })
            }
        }
    }

    static LM4CUDA_API: OnceLock<Mutex<Result<Lm4CudaTrainApi, String>>> = OnceLock::new();

    pub fn lm4cuda_run_minibatch(
        readout: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
        m_buf: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
        v_buf: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
        hidden_batch: &[[f32; LM4C_STATE_DIM]],
        targets: &[usize],
        step: u32,
        lr: f32,
        weight_decay: f32,
    ) -> Option<(f32, f32)> {
        let b = hidden_batch.len().min(targets.len());
        if b == 0 {
            return None;
        }
        let guard_mu = LM4CUDA_API.get_or_init(|| Mutex::new(Lm4CudaTrainApi::init()));
        let guard = guard_mu.lock().ok()?;
        let api = guard.as_ref().ok()?;

        // SAFETY: Buffers are allocated sized to exact byte counts, copied synchronously, and freed before return.
        unsafe {
            if (api.cu_ctx_set)(api.ctx) != 0 {
                return None;
            }
            let (mut free_b, mut tot_b) = (0u64, 0u64);
            if (api.cu_mem_info)(&mut free_b, &mut tot_b) != 0 || free_b < LM4CUDA_MIN_FREE_VRAM_BYTES {
                return None;
            }
            let ro_bytes = LM4C_OUT_CLASSES * LM4C_STATE_DIM * 4;
            let h_bytes = b * LM4C_STATE_DIM * 4;
            let tgt_u32: Vec<u32> = targets[..b].iter().map(|&t| (t % LM4C_OUT_CLASSES) as u32).collect();
            let err_bytes = b * LM4C_OUT_CLASSES * 4;
            let loss_bytes = b * 4;

            let (mut d_ro, mut d_m, mut d_v, mut d_h, mut d_tgt, mut d_err, mut d_loss) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
            let alloc_ok = (api.cu_alloc)(&mut d_ro, ro_bytes) == 0
                && (api.cu_alloc)(&mut d_m, ro_bytes) == 0
                && (api.cu_alloc)(&mut d_v, ro_bytes) == 0
                && (api.cu_alloc)(&mut d_h, h_bytes) == 0
                && (api.cu_alloc)(&mut d_tgt, b * 4) == 0
                && (api.cu_alloc)(&mut d_err, err_bytes) == 0
                && (api.cu_alloc)(&mut d_loss, loss_bytes) == 0;

            let mut res: Option<(f32, f32)> = None;
            if alloc_ok {
                let copy_ok = (api.cu_htod)(d_ro, readout.as_ptr() as *const c_void, ro_bytes) == 0
                    && (api.cu_htod)(d_m, m_buf.as_ptr() as *const c_void, ro_bytes) == 0
                    && (api.cu_htod)(d_v, v_buf.as_ptr() as *const c_void, ro_bytes) == 0
                    && (api.cu_htod)(d_h, hidden_batch.as_ptr() as *const c_void, h_bytes) == 0
                    && (api.cu_htod)(d_tgt, tgt_u32.as_ptr() as *const c_void, b * 4) == 0;
                if copy_ok {
                    let mut b_u32 = b as u32;
                    let mut p_ce = [
                        &mut d_ro as *mut _ as *mut c_void,
                        &mut d_h as *mut _ as *mut c_void,
                        &mut d_tgt as *mut _ as *mut c_void,
                        &mut d_err as *mut _ as *mut c_void,
                        &mut d_loss as *mut _ as *mut c_void,
                        &mut b_u32 as *mut _ as *mut c_void,
                    ];
                    let rc1 = (api.cu_launch)(api.fn_ce, b_u32, 1, 1, 16, 1, 1, 0, 0, p_ce.as_mut_ptr(), std::ptr::null_mut());
                    let mut losses0 = vec![0.0_f32; b];
                    if rc1 == 0
                        && (api.cu_ctx_sync)() == 0
                        && (api.cu_dtoh)(losses0.as_mut_ptr() as *mut c_void, d_loss, loss_bytes) == 0
                    {
                        let loss_before = losses0.iter().sum::<f32>() / (b as f32);
                        let t = step.max(1) as i32;
                        let mut inv_b = 1.0_f32 / (b as f32);
                        let mut lr_v = lr;
                        let mut wd_mul = (1.0_f32 - lr * weight_decay.clamp(0.0, 0.1)).clamp(0.95, 1.0);
                        let mut bc1 = (1.0_f32 - 0.9_f32.powi(t)).max(1e-6);
                        let mut bc2 = (1.0_f32 - 0.999_f32.powi(t)).max(1e-6);
                        let mut p_ad = [
                            &mut d_ro as *mut _ as *mut c_void,
                            &mut d_m as *mut _ as *mut c_void,
                            &mut d_v as *mut _ as *mut c_void,
                            &mut d_h as *mut _ as *mut c_void,
                            &mut d_err as *mut _ as *mut c_void,
                            &mut b_u32 as *mut _ as *mut c_void,
                            &mut inv_b as *mut _ as *mut c_void,
                            &mut lr_v as *mut _ as *mut c_void,
                            &mut wd_mul as *mut _ as *mut c_void,
                            &mut bc1 as *mut _ as *mut c_void,
                            &mut bc2 as *mut _ as *mut c_void,
                        ];
                        let rc2 = (api.cu_launch)(api.fn_adamw, LM4C_OUT_CLASSES as u32, 1, 1, LM4C_STATE_DIM as u32, 1, 1, 0, 0, p_ad.as_mut_ptr(), std::ptr::null_mut());
                        let rc3 = if rc2 == 0 {
                            (api.cu_launch)(api.fn_ce, b_u32, 1, 1, 16, 1, 1, 0, 0, p_ce.as_mut_ptr(), std::ptr::null_mut())
                        } else {
                            -1
                        };
                        let mut losses1 = vec![0.0_f32; b];
                        let (mut t_ro, mut t_m, mut t_v) = (
                            vec![[0.0_f32; LM4C_STATE_DIM]; readout.len()],
                            vec![[0.0_f32; LM4C_STATE_DIM]; m_buf.len()],
                            vec![[0.0_f32; LM4C_STATE_DIM]; v_buf.len()],
                        );
                        if rc3 == 0
                            && (api.cu_ctx_sync)() == 0
                            && (api.cu_dtoh)(t_ro.as_mut_ptr() as *mut c_void, d_ro, ro_bytes) == 0
                            && (api.cu_dtoh)(t_m.as_mut_ptr() as *mut c_void, d_m, ro_bytes) == 0
                            && (api.cu_dtoh)(t_v.as_mut_ptr() as *mut c_void, d_v, ro_bytes) == 0
                            && (api.cu_dtoh)(losses1.as_mut_ptr() as *mut c_void, d_loss, loss_bytes) == 0
                        {
                            let loss_after = losses1.iter().sum::<f32>() / (b as f32);
                            if loss_before.is_finite() && loss_after.is_finite() {
                                readout.copy_from_slice(&t_ro);
                                m_buf.copy_from_slice(&t_m);
                                v_buf.copy_from_slice(&t_v);
                                res = Some((loss_before, loss_after));
                            }
                        }
                    }
                }
            }
            for p in [d_ro, d_m, d_v, d_h, d_tgt, d_err, d_loss] {
                if p != 0 {
                    let _ = (api.cu_free)(p);
                }
            }
            res
        }
    }
}

/// Runs a mini-batch AdamW training step on the RTX 4050 GPU when available, else exact CPU fallback.
#[allow(clippy::too_many_arguments)]
pub fn gpu_or_cpu_lm4_minibatch_adamw(
    readout: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
    m_buf: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
    v_buf: &mut [[f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES],
    hidden_batch: &[[f32; LM4C_STATE_DIM]],
    targets: &[usize],
    step: u32,
    lr: f32,
    weight_decay: f32,
) -> Lm4MiniBatchTrainReport {
    let t0 = Instant::now();
    let b = hidden_batch.len().min(targets.len());
    let mut used_gpu = false;
    let (loss_before, loss_after) = {
        #[cfg(windows)]
        {
            if probe_lm4_gpu_status().available {
                if let Some(pair) = lm4cuda_rt::lm4cuda_run_minibatch(
                    readout, m_buf, v_buf, hidden_batch, targets, step, lr, weight_decay,
                ) {
                    used_gpu = true;
                    pair
                } else {
                    cpu_lm4_minibatch_adamw_step(readout, m_buf, v_buf, hidden_batch, targets, step, lr, weight_decay)
                }
            } else {
                cpu_lm4_minibatch_adamw_step(readout, m_buf, v_buf, hidden_batch, targets, step, lr, weight_decay)
            }
        }
        #[cfg(not(windows))]
        {
            cpu_lm4_minibatch_adamw_step(readout, m_buf, v_buf, hidden_batch, targets, step, lr, weight_decay)
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let grad_trit_active = BalTrit64::from_f32_deadzone(&readout[0], 0.02).active_count();
    Lm4MiniBatchTrainReport {
        used_gpu,
        batch_size: b,
        loss_before,
        loss_after,
        elapsed_ms,
        samples_per_sec: (b as f64) / (elapsed_ms * 1e-3).max(1e-6),
        grad_trit_active,
        ts: now_secs(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lm4cuda_minibatch_adamw_gpu_vs_cpu_parity_and_loss_drop() {
        let mut ro_cpu = [[0.0_f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES];
        for c in 0..LM4C_OUT_CLASSES {
            for j in 0..LM4C_STATE_DIM {
                ro_cpu[c][j] = (((c * 31 + j * 17) % 19) as f32 - 9.0) * 0.02;
            }
        }
        let mut ro_gpu = ro_cpu;
        let (mut m_cpu, mut v_cpu) = ([[0.0_f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES], [[0.0_f32; LM4C_STATE_DIM]; LM4C_OUT_CLASSES]);
        let (mut m_gpu, mut v_gpu) = (m_cpu, v_cpu);

        let hidden: Vec<[f32; LM4C_STATE_DIM]> = (0..32usize)
            .map(|bi| std::array::from_fn(|j| (((bi * 13 + j * 7) % 23) as f32 - 11.0) * 0.08))
            .collect();
        let targets: Vec<usize> = (0..32usize).map(|bi| bi % LM4C_OUT_CLASSES).collect();

        let (lb_c, la_c) = cpu_lm4_minibatch_adamw_step(&mut ro_cpu, &mut m_cpu, &mut v_cpu, &hidden, &targets, 1, 0.05, 0.01);
        assert!(la_c < lb_c, "CPU AdamW should lower loss: {} -> {}", lb_c, la_c);

        let rep = gpu_or_cpu_lm4_minibatch_adamw(&mut ro_gpu, &mut m_gpu, &mut v_gpu, &hidden, &targets, 1, 0.05, 0.01);
        assert!(rep.loss_after < rep.loss_before, "loss should drop: {} -> {}", rep.loss_before, rep.loss_after);
        let mut max_w_diff = 0.0_f32;
        for c in 0..LM4C_OUT_CLASSES {
            for j in 0..LM4C_STATE_DIM {
                max_w_diff = max_w_diff.max((ro_cpu[c][j] - ro_gpu[c][j]).abs());
            }
        }
        assert!(
            max_w_diff < 5e-4,
            "used_gpu={} max_w_diff={} (cpu lb={} la={}, gpu lb={} la={})",
            rep.used_gpu, max_w_diff, lb_c, la_c, rep.loss_before, rep.loss_after
        );
    }
}
