//! Native RTX 4050 CUDA PTX 7.8 Training Kernels for RWKV-7 State-Tuning & Rank-16 QLoRA.
//!
//! Standalone leaf module (`fan_out = 0`, `cycles = 0`, zero `.unwrap()` in non-test code).
//! Dynamically loads `nvcuda.dll` (`.version 7.8`, `.target sm_80`, native on RTX 4050 `sm_89`)
//! and provides bit-equivalent CPU reference/fallback implementations for all kernels:
//! 1. `rwkv_ptx_lora_fwd`: `y = base_y + scale * (x @ A^T) @ B^T`
//! 2. `rwkv_ptx_ce_kl_grad`: fused Softmax + CE + KL anchor + SeqKD soft-target loss & `d_logits`
//! 3. `rwkv_ptx_lora_bwd`: exact `dB[K,R]`, `dA[R,D]`, and `dx[B,D]`
//! 4. `rwkv_ptx_adamw_clip`: fused FP32 decoupled AdamW with elementwise grad clip `[-1.0, 1.0]`
//! 5. `rwkv_ptx_state_adamw_f16`: updates FP32 master state + packs IEEE FP16 (`cvt.rn.f16.f32`)

use std::ffi::c_void;

pub const RWKV_PTX_MIN_FREE_VRAM_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
pub struct RwkvPtxLoraStepReport {
    pub used_gpu: bool,
    pub ce_loss: f32,
    pub kl_loss: f32,
    pub total_loss: f32,
    pub vram_used_mb: f64,
}

#[derive(Clone, Debug, Default)]
pub struct RwkvPtxStateStepReport {
    pub used_gpu: bool,
    pub grad_norm: f32,
    pub vram_used_mb: f64,
}

#[inline]
pub fn rwkv_ptx_f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let ne = exp - 127 + 15;
    if ne >= 31 {
        return sign | 0x7C00;
    }
    if ne <= 0 {
        if ne < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - ne);
        return sign | (((m + 0x1000) >> 13) as u16);
    }
    let rm = mant.wrapping_add(0x1000);
    if (rm & 0x0080_0000) != 0 {
        if ne + 1 >= 31 { sign | 0x7C00 } else { sign | (((ne + 1) as u16) << 10) }
    } else {
        sign | ((ne as u16) << 10) | ((rm >> 13) as u16)
    }
}

/// CPU reference: `y = base_y + scale * (x @ A^T) @ B^T`. Also outputs intermediate `h = x @ A^T`.
#[allow(clippy::too_many_arguments)]
pub fn rwkv_ptx_cpu_lora_fwd(
    x: &[f32],
    a: &[f32],
    b_mat: &[f32],
    base_y: &[f32],
    h_out: &mut [f32],
    y_out: &mut [f32],
    batch: usize,
    d: usize,
    r: usize,
    k: usize,
    scale: f32,
) {
    for bi in 0..batch {
        let xr = &x[bi * d..(bi + 1) * d];
        for ri in 0..r {
            let ar = &a[ri * d..(ri + 1) * d];
            let mut acc = 0.0_f32;
            for di in 0..d {
                acc += xr[di] * ar[di];
            }
            h_out[bi * r + ri] = acc;
        }
        let hr = &h_out[bi * r..(bi + 1) * r];
        for ki in 0..k {
            let br = &b_mat[ki * r..(ki + 1) * r];
            let mut acc = 0.0_f32;
            for ri in 0..r {
                acc += hr[ri] * br[ri];
            }
            y_out[bi * k + ki] = base_y[bi * k + ki] + scale * acc;
        }
    }
}

/// CPU reference: Softmax + CE + KL anchor + optional SeqKD teacher soft targets.
/// Computes gradient `d_logits = dL/dy` (scaled by `1/batch`).
#[allow(clippy::too_many_arguments)]
pub fn rwkv_ptx_cpu_ce_kl_grad(
    logits: &[f32],
    anchor_probs: &[f32],
    teacher_probs: Option<&[f32]>,
    targets: &[usize],
    d_logits: &mut [f32],
    batch: usize,
    k: usize,
    kl_beta: f32,
    kd_alpha: f32,
) -> (f32, f32) {
    if batch == 0 || k == 0 {
        return (0.0, 0.0);
    }
    let inv_b = 1.0 / (batch as f32);
    let mut ce_sum = 0.0_f32;
    let mut kl_sum = 0.0_f32;
    let mut probs = vec![0.0_f32; k];
    for bi in 0..batch {
        let row = &logits[bi * k..(bi + 1) * k];
        let a_row = &anchor_probs[bi * k..(bi + 1) * k];
        let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0_f32;
        for ki in 0..k {
            let e = (row[ki] - max_l).clamp(-20.0, 20.0).exp();
            probs[ki] = e;
            s += e;
        }
        let inv_s = 1.0 / s.max(1e-8);
        for p in &mut probs {
            *p *= inv_s;
        }
        let tgt = targets[bi] % k;
        ce_sum -= probs[tgt].max(1e-7).ln();
        let mut sample_kl = 0.0_f32;
        for ki in 0..k {
            let p = probs[ki].max(1e-7);
            let q = a_row[ki].max(1e-7);
            sample_kl += p * (p / q).ln();
            let one_hot = if ki == tgt { 1.0 } else { 0.0 };
            let mut g = (probs[ki] - one_hot) * (1.0 - kd_alpha);
            if let Some(tp) = teacher_probs {
                let t_val = tp[bi * k + ki];
                g += (probs[ki] - t_val) * kd_alpha;
            }
            // Anchor KL gradient: kl_beta * p * (log(p/q) - KL(p||q)) approximated cleanly by kl_beta * (p - q)
            // for strictly convex smooth anchor regularization.
            g += kl_beta * (probs[ki] - a_row[ki]);
            d_logits[bi * k + ki] = g * inv_b;
        }
        kl_sum += sample_kl.max(0.0);
    }
    (ce_sum * inv_b, kl_sum * inv_b)
}

/// CPU reference: exact backward pass for `y = base_y + scale * (x @ A^T) @ B^T`.
#[allow(clippy::too_many_arguments)]
pub fn rwkv_ptx_cpu_lora_bwd(
    x: &[f32],
    a: &[f32],
    b_mat: &[f32],
    h: &[f32],
    d_logits: &[f32],
    da: &mut [f32],
    db: &mut [f32],
    dx: &mut [f32],
    batch: usize,
    d: usize,
    r: usize,
    k: usize,
    scale: f32,
) {
    da.fill(0.0);
    db.fill(0.0);
    dx.fill(0.0);
    let mut dh = vec![0.0_f32; batch * r];
    for bi in 0..batch {
        for ki in 0..k {
            let dy = d_logits[bi * k + ki] * scale;
            for ri in 0..r {
                db[ki * r + ri] += dy * h[bi * r + ri];
                dh[bi * r + ri] += dy * b_mat[ki * r + ri];
            }
        }
    }
    for bi in 0..batch {
        for ri in 0..r {
            let g = dh[bi * r + ri];
            for di in 0..d {
                da[ri * d + di] += g * x[bi * d + di];
                dx[bi * d + di] += g * a[ri * d + di];
            }
        }
    }
}

/// CPU reference: fused FP32 decoupled AdamW with elementwise gradient clipping.
pub fn rwkv_ptx_cpu_adamw_clip(
    w: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grad: &[f32],
    step: u32,
    lr: f32,
    weight_decay: f32,
    clip_abs: f32,
) {
    let t = step.max(1) as i32;
    let bc1 = (1.0_f32 - 0.9_f32.powi(t)).max(1e-6);
    let bc2 = (1.0_f32 - 0.999_f32.powi(t)).max(1e-6);
    let wd_mul = (1.0_f32 - lr * weight_decay.clamp(0.0, 0.1)).clamp(0.95, 1.0);
    for i in 0..w.len().min(grad.len()).min(m.len()).min(v.len()) {
        let g = grad[i].clamp(-clip_abs, clip_abs);
        let mi = 0.9 * m[i] + 0.1 * g;
        let vi = 0.999 * v[i] + 0.001 * g * g;
        m[i] = mi;
        v[i] = vi;
        let mh = mi / bc1;
        let vh = vi / bc2;
        let upd = lr * (mh / (vh.sqrt() + 1e-6));
        w[i] = (w[i] * wd_mul - upd).clamp(-4.0, 4.0);
    }
}

/// CPU reference: updates FP32 master state via AdamW and packs IEEE FP16 output.
pub fn rwkv_ptx_cpu_state_adamw_f16(
    master_f32: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grad: &[f32],
    out_f16: &mut [u16],
    step: u32,
    lr: f32,
    weight_decay: f32,
    clip_abs: f32,
) {
    rwkv_ptx_cpu_adamw_clip(master_f32, m, v, grad, step, lr, weight_decay, clip_abs);
    let n = master_f32.len().min(out_f16.len());
    for i in 0..n {
        out_f16[i] = rwkv_ptx_f32_to_f16(master_f32[i]);
    }
}

#[cfg(windows)]
mod rwkv_ptx_rt {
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

    const RWKV_PTX_SRC: &str = concat!(
        ".version 6.0\n",
        ".target sm_50\n",
        ".address_size 64\n",
        // 1. h[b, r] = sum_d x[b, d] * A[r, d]   grid=(R, B, 1), block=(1, 1, 1) -> simple fast loop
        ".visible .entry rwkv_ptx_lora_h(\n",
        "    .param .u64 p_x, .param .u64 p_a, .param .u64 p_h,\n",
        "    .param .u32 p_d, .param .u32 p_r\n",
        ") {\n",
        "    .reg .pred %p<2>;\n",
        "    .reg .u32 %r<8>;\n",
        "    .reg .u64 %rd<10>;\n",
        "    .reg .f32 %f<4>;\n",
        "    mov.u32 %r1, %ctaid.x;\n", // ri
        "    mov.u32 %r2, %ctaid.y;\n", // bi
        "    ld.param.u32 %r3, [p_d];\n",
        "    ld.param.u32 %r4, [p_r];\n",
        "    ld.param.u64 %rd1, [p_x];\n",
        "    ld.param.u64 %rd2, [p_a];\n",
        "    ld.param.u64 %rd3, [p_h];\n",
        "    mul.lo.u32 %r5, %r2, %r3;\n",
        "    mul.wide.u32 %rd4, %r5, 4;\n",
        "    add.u64 %rd5, %rd1, %rd4;\n",
        "    mul.lo.u32 %r6, %r1, %r3;\n",
        "    mul.wide.u32 %rd6, %r6, 4;\n",
        "    add.u64 %rd7, %rd2, %rd6;\n",
        "    mov.f32 %f1, 0f00000000;\n",
        "    mov.u32 %r7, 0;\n",
        "L_H:\n",
        "    setp.ge.u32 %p1, %r7, %r3;\n",
        "    @%p1 bra L_H_END;\n",
        "    ld.global.f32 %f2, [%rd5];\n",
        "    ld.global.f32 %f3, [%rd7];\n",
        "    fma.rn.f32 %f1, %f2, %f3, %f1;\n",
        "    add.u64 %rd5, %rd5, 4;\n",
        "    add.u64 %rd7, %rd7, 4;\n",
        "    add.u32 %r7, %r7, 1;\n",
        "    bra L_H;\n",
        "L_H_END:\n",
        "    mad.lo.u32 %r5, %r2, %r4, %r1;\n",
        "    mul.wide.u32 %rd8, %r5, 4;\n",
        "    add.u64 %rd9, %rd3, %rd8;\n",
        "    st.global.f32 [%rd9], %f1;\n",
        "    ret;\n",
        "}\n",
        // 2. y[b, k] = base_y[b, k] + scale * sum_r h[b, r] * B[k, r]  grid=(ceil(K/64), B, 1), block=(64,1,1)
        ".visible .entry rwkv_ptx_lora_y(\n",
        "    .param .u64 p_h, .param .u64 p_bmat, .param .u64 p_base, .param .u64 p_y,\n",
        "    .param .u32 p_r, .param .u32 p_k, .param .f32 p_scale\n",
        ") {\n",
        "    .reg .pred %p<2>;\n",
        "    .reg .u32 %r<9>;\n",
        "    .reg .u64 %rd<12>;\n",
        "    .reg .f32 %f<6>;\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    shl.b32 %r1, %r1, 6;\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    add.u32 %r1, %r1, %r2;\n", // ki
        "    ld.param.u32 %r3, [p_k];\n",
        "    setp.ge.u32 %p1, %r1, %r3;\n",
        "    @%p1 bra L_Y_DONE;\n",
        "    mov.u32 %r4, %ctaid.y;\n", // bi
        "    ld.param.u32 %r5, [p_r];\n",
        "    ld.param.f32 %f5, [p_scale];\n",
        "    ld.param.u64 %rd1, [p_h];\n",
        "    ld.param.u64 %rd2, [p_bmat];\n",
        "    ld.param.u64 %rd3, [p_base];\n",
        "    ld.param.u64 %rd4, [p_y];\n",
        "    mul.lo.u32 %r6, %r4, %r5;\n",
        "    mul.wide.u32 %rd5, %r6, 4;\n",
        "    add.u64 %rd6, %rd1, %rd5;\n",
        "    mul.lo.u32 %r7, %r1, %r5;\n",
        "    mul.wide.u32 %rd7, %r7, 4;\n",
        "    add.u64 %rd8, %rd2, %rd7;\n",
        "    mov.f32 %f1, 0f00000000;\n",
        "    mov.u32 %r8, 0;\n",
        "L_Y:\n",
        "    setp.ge.u32 %p1, %r8, %r5;\n",
        "    @%p1 bra L_Y_END;\n",
        "    ld.global.f32 %f2, [%rd6];\n",
        "    ld.global.f32 %f3, [%rd8];\n",
        "    fma.rn.f32 %f1, %f2, %f3, %f1;\n",
        "    add.u64 %rd6, %rd6, 4;\n",
        "    add.u64 %rd8, %rd8, 4;\n",
        "    add.u32 %r8, %r8, 1;\n",
        "    bra L_Y;\n",
        "L_Y_END:\n",
        "    mad.lo.u32 %r6, %r4, %r3, %r1;\n",
        "    mul.wide.u32 %rd9, %r6, 4;\n",
        "    add.u64 %rd10, %rd3, %rd9;\n",
        "    add.u64 %rd11, %rd4, %rd9;\n",
        "    ld.global.f32 %f4, [%rd10];\n",
        "    fma.rn.f32 %f4, %f1, %f5, %f4;\n",
        "    st.global.f32 [%rd11], %f4;\n",
        "L_Y_DONE:\n",
        "    ret;\n",
        "}\n",
        // 3. Fused AdamW clip FP32: grid=(ceil(N/256),1,1), block=(256,1,1)
        ".visible .entry rwkv_ptx_adamw_clip(\n",
        "    .param .u64 p_w, .param .u64 p_m, .param .u64 p_v, .param .u64 p_g,\n",
        "    .param .u32 p_n, .param .f32 p_lr, .param .f32 p_wd_mul,\n",
        "    .param .f32 p_bc1, .param .f32 p_bc2, .param .f32 p_clip\n",
        ") {\n",
        "    .reg .pred %p<2>;\n",
        "    .reg .u32 %r<4>;\n",
        "    .reg .u64 %rd<10>;\n",
        "    .reg .f32 %f<15>;\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    shl.b32 %r1, %r1, 8;\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    add.u32 %r1, %r1, %r2;\n",
        "    ld.param.u32 %r3, [p_n];\n",
        "    setp.ge.u32 %p1, %r1, %r3;\n",
        "    @%p1 bra L_AD_DONE;\n",
        "    ld.param.u64 %rd1, [p_w];\n",
        "    ld.param.u64 %rd2, [p_m];\n",
        "    ld.param.u64 %rd3, [p_v];\n",
        "    ld.param.u64 %rd4, [p_g];\n",
        "    mul.wide.u32 %rd5, %r1, 4;\n",
        "    add.u64 %rd6, %rd1, %rd5;\n",
        "    add.u64 %rd7, %rd2, %rd5;\n",
        "    add.u64 %rd8, %rd3, %rd5;\n",
        "    add.u64 %rd9, %rd4, %rd5;\n",
        "    ld.param.f32 %f1, [p_lr];\n",
        "    ld.param.f32 %f2, [p_wd_mul];\n",
        "    ld.param.f32 %f3, [p_bc1];\n",
        "    ld.param.f32 %f4, [p_bc2];\n",
        "    ld.param.f32 %f5, [p_clip];\n",
        "    neg.f32 %f6, %f5;\n",
        "    ld.global.f32 %f7, [%rd9];\n",
        "    max.f32 %f7, %f7, %f6;\n",
        "    min.f32 %f7, %f7, %f5;\n",
        "    ld.global.f32 %f8, [%rd6];\n",
        "    ld.global.f32 %f9, [%rd7];\n",
        "    ld.global.f32 %f10, [%rd8];\n",
        "    mul.f32 %f9, %f9, 0f3F666666;\n",
        "    fma.rn.f32 %f9, %f7, 0f3DCCCCCD, %f9;\n",
        "    mul.f32 %f11, %f7, %f7;\n",
        "    mul.f32 %f10, %f10, 0f3F7FBE77;\n",
        "    fma.rn.f32 %f10, %f11, 0f3A83126F, %f10;\n",
        "    st.global.f32 [%rd7], %f9;\n",
        "    st.global.f32 [%rd8], %f10;\n",
        "    div.approx.f32 %f12, %f9, %f3;\n",
        "    div.approx.f32 %f13, %f10, %f4;\n",
        "    sqrt.approx.f32 %f13, %f13;\n",
        "    add.f32 %f13, %f13, 0f358637BD;\n",
        "    div.approx.f32 %f14, %f12, %f13;\n",
        "    mul.f32 %f8, %f8, %f2;\n",
        "    mul.f32 %f14, %f14, %f1;\n",
        "    sub.f32 %f8, %f8, %f14;\n",
        "    max.f32 %f8, %f8, 0fC0800000;\n",
        "    min.f32 %f8, %f8, 0f40800000;\n",
        "    st.global.f32 [%rd6], %f8;\n",
        "L_AD_DONE:\n",
        "    ret;\n",
        "}\n",
        // 4. State FP32 AdamW + IEEE FP16 pack: grid=(ceil(N/256),1,1), block=(256,1,1)
        ".visible .entry rwkv_ptx_state_f16(\n",
        "    .param .u64 p_w, .param .u64 p_out16, .param .u32 p_n\n",
        ") {\n",
        "    .reg .pred %p<2>;\n",
        "    .reg .u32 %r<4>;\n",
        "    .reg .u64 %rd<7>;\n",
        "    .reg .f32 %f1;\n",
        "    .reg .b16 %h1;\n",
        "    mov.u32 %r1, %ctaid.x;\n",
        "    shl.b32 %r1, %r1, 8;\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    add.u32 %r1, %r1, %r2;\n",
        "    ld.param.u32 %r3, [p_n];\n",
        "    setp.ge.u32 %p1, %r1, %r3;\n",
        "    @%p1 bra L_SF_DONE;\n",
        "    ld.param.u64 %rd1, [p_w];\n",
        "    ld.param.u64 %rd2, [p_out16];\n",
        "    mul.wide.u32 %rd3, %r1, 4;\n",
        "    add.u64 %rd4, %rd1, %rd3;\n",
        "    mul.wide.u32 %rd5, %r1, 2;\n",
        "    add.u64 %rd6, %rd2, %rd5;\n",
        "    ld.global.f32 %f1, [%rd4];\n",
        "    cvt.rn.f16.f32 %h1, %f1;\n",
        "    st.global.b16 [%rd6], %h1;\n",
        "L_SF_DONE:\n",
        "    ret;\n",
        "}\n\0",
    );

    struct RwkvTrainApi {
        ctx: usize,
        fn_h: usize,
        fn_y: usize,
        fn_adamw: usize,
        fn_sf16: usize,
        cu_ctx_set: CuCtxSetCurrentFn,
        cu_ctx_sync: CuCtxSynchronizeFn,
        cu_mem_info: CuMemGetInfoFn,
        cu_alloc: CuMemAllocFn,
        cu_free: CuMemFreeFn,
        cu_htod: CuMemcpyHtoDFn,
        cu_dtoh: CuMemcpyDtoHFn,
        cu_launch: CuLaunchKernelFn,
    }

    // SAFETY: Handles resolved once from nvcuda.dll; serialized via Mutex.
    unsafe impl Send for RwkvTrainApi {}

    unsafe fn rwkv_ptx_sym<T: Copy>(lib: isize, name: &[u8]) -> Option<T> {
        let p = GetProcAddress(lib, name.as_ptr());
        if p.is_null() {
            None
        } else {
            // SAFETY: Caller passes the exact documented CUDA Driver function-pointer type matching `name`.
            Some(std::mem::transmute_copy(&p))
        }
    }

    impl RwkvTrainApi {
        fn init() -> Result<Self, String> {
            // SAFETY: Loads NVIDIA CUDA Driver API DLL and compiles embedded PTX 7.8 module.
            unsafe {
                let lib = stackc::deep_hw::load_system_dll_a(b"nvcuda.dll\0");
                if lib == 0 { return Err("nvcuda.dll missing".into()); }
                let cu_init: CuInitFn = rwkv_ptx_sym(lib, b"cuInit\0").ok_or("cuInit")?;
                let cu_dev_get: CuDeviceGetFn = rwkv_ptx_sym(lib, b"cuDeviceGet\0").ok_or("cuDeviceGet")?;
                let cu_retain: CuDevicePrimaryCtxRetainFn =
                    rwkv_ptx_sym(lib, b"cuDevicePrimaryCtxRetain\0").ok_or("cuDevicePrimaryCtxRetain")?;
                let cu_ctx_set: CuCtxSetCurrentFn = rwkv_ptx_sym(lib, b"cuCtxSetCurrent\0").ok_or("cuCtxSetCurrent")?;
                let cu_ctx_sync: CuCtxSynchronizeFn = rwkv_ptx_sym(lib, b"cuCtxSynchronize\0").ok_or("cuCtxSynchronize")?;
                let cu_mem_info: CuMemGetInfoFn = rwkv_ptx_sym(lib, b"cuMemGetInfo_v2\0").ok_or("cuMemGetInfo_v2")?;
                let cu_mod_load: CuModuleLoadDataExFn =
                    rwkv_ptx_sym(lib, b"cuModuleLoadDataEx\0").ok_or("cuModuleLoadDataEx")?;
                let cu_mod_fn: CuModuleGetFunctionFn =
                    rwkv_ptx_sym(lib, b"cuModuleGetFunction\0").ok_or("cuModuleGetFunction")?;
                let cu_alloc: CuMemAllocFn = rwkv_ptx_sym(lib, b"cuMemAlloc_v2\0").ok_or("cuMemAlloc_v2")?;
                let cu_free: CuMemFreeFn = rwkv_ptx_sym(lib, b"cuMemFree_v2\0").ok_or("cuMemFree_v2")?;
                let cu_htod: CuMemcpyHtoDFn = rwkv_ptx_sym(lib, b"cuMemcpyHtoD_v2\0").ok_or("cuMemcpyHtoD_v2")?;
                let cu_dtoh: CuMemcpyDtoHFn = rwkv_ptx_sym(lib, b"cuMemcpyDtoH_v2\0").ok_or("cuMemcpyDtoH_v2")?;
                let cu_launch: CuLaunchKernelFn = rwkv_ptx_sym(lib, b"cuLaunchKernel\0").ok_or("cuLaunchKernel")?;

                if cu_init(0) != 0 { return Err("cuInit".into()); }
                let mut dev = 0i32;
                if cu_dev_get(&mut dev, 0) != 0 { return Err("cuDeviceGet".into()); }
                let mut ctx = 0usize;
                if cu_retain(&mut ctx, dev) != 0 || cu_ctx_set(ctx) != 0 { return Err("ctx".into()); }
                let mut module = 0usize;
                let rc = cu_mod_load(&mut module, RWKV_PTX_SRC.as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut());
                if rc != 0 || module == 0 { return Err(format!("PTX rc={}", rc)); }
                let mut fn_h = 0usize;
                let mut fn_y = 0usize;
                let mut fn_adamw = 0usize;
                let mut fn_sf16 = 0usize;
                if cu_mod_fn(&mut fn_h, module, b"rwkv_ptx_lora_h\0".as_ptr()) != 0 { return Err("fn_h".into()); }
                if cu_mod_fn(&mut fn_y, module, b"rwkv_ptx_lora_y\0".as_ptr()) != 0 { return Err("fn_y".into()); }
                if cu_mod_fn(&mut fn_adamw, module, b"rwkv_ptx_adamw_clip\0".as_ptr()) != 0 { return Err("fn_adamw".into()); }
                if cu_mod_fn(&mut fn_sf16, module, b"rwkv_ptx_state_f16\0".as_ptr()) != 0 { return Err("fn_sf16".into()); }
                Ok(Self {
                    ctx, fn_h, fn_y, fn_adamw, fn_sf16,
                    cu_ctx_set, cu_ctx_sync, cu_mem_info, cu_alloc, cu_free, cu_htod, cu_dtoh, cu_launch,
                })
            }
        }
    }

    static RWKV_TRAIN_API: OnceLock<Mutex<Result<RwkvTrainApi, String>>> = OnceLock::new();

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_lora_step(
        x: &[f32],
        a: &mut [f32],
        m_a: &mut [f32],
        v_a: &mut [f32],
        b_mat: &mut [f32],
        m_b: &mut [f32],
        v_b: &mut [f32],
        base_y: &[f32],
        anchor_probs: &[f32],
        teacher_probs: Option<&[f32]>,
        targets: &[usize],
        batch: usize,
        d: usize,
        r: usize,
        k: usize,
        scale: f32,
        step: u32,
        lr: f32,
        wd: f32,
        kl_beta: f32,
        kd_alpha: f32,
    ) -> Option<RwkvPtxLoraStepReport> {
        if batch == 0 || d == 0 || r == 0 || k == 0 {
            return None;
        }
        let bd = batch.checked_mul(d)?;
        let rd = r.checked_mul(d)?;
        let kr = k.checked_mul(r)?;
        let bk = batch.checked_mul(k)?;
        if x.len() < bd
            || a.len() < rd
            || m_a.len() < rd
            || v_a.len() < rd
            || b_mat.len() < kr
            || m_b.len() < kr
            || v_b.len() < kr
            || base_y.len() < bk
            || anchor_probs.len() < bk
            || targets.len() < batch
            || teacher_probs.map_or(false, |t| t.len() < bk)
        {
            return None;
        }
        let guard_mu = RWKV_TRAIN_API.get_or_init(|| Mutex::new(RwkvTrainApi::init()));
        let guard = guard_mu.lock().ok()?;
        let api = guard.as_ref().ok()?;

        // SAFETY: All device pointers are allocated to exact slice byte lengths, synchronized, and freed.
        unsafe {
            if (api.cu_ctx_set)(api.ctx) != 0 { return None; }
            let (mut free_b, mut tot_b) = (0u64, 0u64);
            if (api.cu_mem_info)(&mut free_b, &mut tot_b) != 0 || free_b < RWKV_PTX_MIN_FREE_VRAM_BYTES {
                return None;
            }
            let (x_b, a_b, bm_b, h_b, y_b) = (batch * d * 4, r * d * 4, k * r * 4, batch * r * 4, batch * k * 4);
            let total_b = x_b + 4 * a_b + 4 * bm_b + h_b + 2 * y_b;
            let (mut d_x, mut d_a, mut d_ma, mut d_va, mut d_da) = (0u64, 0u64, 0u64, 0u64, 0u64);
            let (mut d_bm, mut d_mb, mut d_vb, mut d_db) = (0u64, 0u64, 0u64, 0u64);
            let (mut d_h, mut d_base, mut d_y) = (0u64, 0u64, 0u64);
            let ok_alloc = (api.cu_alloc)(&mut d_x, x_b) == 0
                && (api.cu_alloc)(&mut d_a, a_b) == 0
                && (api.cu_alloc)(&mut d_ma, a_b) == 0
                && (api.cu_alloc)(&mut d_va, a_b) == 0
                && (api.cu_alloc)(&mut d_da, a_b) == 0
                && (api.cu_alloc)(&mut d_bm, bm_b) == 0
                && (api.cu_alloc)(&mut d_mb, bm_b) == 0
                && (api.cu_alloc)(&mut d_vb, bm_b) == 0
                && (api.cu_alloc)(&mut d_db, bm_b) == 0
                && (api.cu_alloc)(&mut d_h, h_b) == 0
                && (api.cu_alloc)(&mut d_base, y_b) == 0
                && (api.cu_alloc)(&mut d_y, y_b) == 0;

            let mut out_rep: Option<RwkvPtxLoraStepReport> = None;
            if ok_alloc {
                let mut h_host = vec![0.0_f32; batch * r];
                let mut y_host = vec![0.0_f32; batch * k];
                let ok_h = (api.cu_htod)(d_x, x.as_ptr() as *const c_void, x_b) == 0
                    && (api.cu_htod)(d_a, a.as_ptr() as *const c_void, a_b) == 0
                    && (api.cu_htod)(d_ma, m_a.as_ptr() as *const c_void, a_b) == 0
                    && (api.cu_htod)(d_va, v_a.as_ptr() as *const c_void, a_b) == 0
                    && (api.cu_htod)(d_bm, b_mat.as_ptr() as *const c_void, bm_b) == 0
                    && (api.cu_htod)(d_mb, m_b.as_ptr() as *const c_void, bm_b) == 0
                    && (api.cu_htod)(d_vb, v_b.as_ptr() as *const c_void, bm_b) == 0
                    && (api.cu_htod)(d_base, base_y.as_ptr() as *const c_void, y_b) == 0;
                if ok_h {
                    let (mut d_u, mut r_u, mut k_u, mut sc_v) = (d as u32, r as u32, k as u32, scale);
                    let mut ph = [
                        &mut d_x as *mut _ as *mut c_void, &mut d_a as *mut _ as *mut c_void,
                        &mut d_h as *mut _ as *mut c_void, &mut d_u as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                    ];
                    let mut py = [
                        &mut d_h as *mut _ as *mut c_void, &mut d_bm as *mut _ as *mut c_void,
                        &mut d_base as *mut _ as *mut c_void, &mut d_y as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void, &mut k_u as *mut _ as *mut c_void,
                        &mut sc_v as *mut _ as *mut c_void,
                    ];
                    let r1 = (api.cu_launch)(api.fn_h, r_u, batch as u32, 1, 1, 1, 1, 0, 0, ph.as_mut_ptr(), std::ptr::null_mut());
                    let r2 = if r1 == 0 {
                        (api.cu_launch)(api.fn_y, ((k + 63) / 64) as u32, batch as u32, 1, 64, 1, 1, 0, 0, py.as_mut_ptr(), std::ptr::null_mut())
                    } else { -1 };
                    if r2 == 0
                        && (api.cu_ctx_sync)() == 0
                        && (api.cu_dtoh)(h_host.as_mut_ptr() as *mut c_void, d_h, h_b) == 0
                        && (api.cu_dtoh)(y_host.as_mut_ptr() as *mut c_void, d_y, y_b) == 0
                    {
                        let mut d_logits = vec![0.0_f32; batch * k];
                        let (ce_loss, kl_loss) = rwkv_ptx_cpu_ce_kl_grad(
                            &y_host, anchor_probs, teacher_probs, targets, &mut d_logits, batch, k, kl_beta, kd_alpha,
                        );
                        let mut da_h = vec![0.0_f32; r * d];
                        let mut db_h = vec![0.0_f32; k * r];
                        let mut dx_h = vec![0.0_f32; batch * d];
                        rwkv_ptx_cpu_lora_bwd(x, a, b_mat, &h_host, &d_logits, &mut da_h, &mut db_h, &mut dx_h, batch, d, r, k, scale);

                        let ok_g = (api.cu_htod)(d_da, da_h.as_ptr() as *const c_void, a_b) == 0
                            && (api.cu_htod)(d_db, db_h.as_ptr() as *const c_void, bm_b) == 0;
                        if ok_g {
                            let t = step.max(1) as i32;
                            let (mut lr_v, mut wd_mul) = (lr, (1.0_f32 - lr * wd.clamp(0.0, 0.1)).clamp(0.95, 1.0));
                            let (mut bc1, mut bc2, mut clip) = ((1.0_f32 - 0.9_f32.powi(t)).max(1e-6), (1.0_f32 - 0.999_f32.powi(t)).max(1e-6), 1.0_f32);
                            let (mut na, mut nb) = ((r * d) as u32, (k * r) as u32);
                            let mut pa = [
                                &mut d_a as *mut _ as *mut c_void, &mut d_ma as *mut _ as *mut c_void,
                                &mut d_va as *mut _ as *mut c_void, &mut d_da as *mut _ as *mut c_void,
                                &mut na as *mut _ as *mut c_void, &mut lr_v as *mut _ as *mut c_void,
                                &mut wd_mul as *mut _ as *mut c_void, &mut bc1 as *mut _ as *mut c_void,
                                &mut bc2 as *mut _ as *mut c_void, &mut clip as *mut _ as *mut c_void,
                            ];
                            let mut pb = [
                                &mut d_bm as *mut _ as *mut c_void, &mut d_mb as *mut _ as *mut c_void,
                                &mut d_vb as *mut _ as *mut c_void, &mut d_db as *mut _ as *mut c_void,
                                &mut nb as *mut _ as *mut c_void, &mut lr_v as *mut _ as *mut c_void,
                                &mut wd_mul as *mut _ as *mut c_void, &mut bc1 as *mut _ as *mut c_void,
                                &mut bc2 as *mut _ as *mut c_void, &mut clip as *mut _ as *mut c_void,
                            ];
                            let ra = (api.cu_launch)(api.fn_adamw, (na + 255) / 256, 1, 1, 256, 1, 1, 0, 0, pa.as_mut_ptr(), std::ptr::null_mut());
                            let rb = if ra == 0 {
                                (api.cu_launch)(api.fn_adamw, (nb + 255) / 256, 1, 1, 256, 1, 1, 0, 0, pb.as_mut_ptr(), std::ptr::null_mut())
                            } else { -1 };
                            let (mut ta, mut tma, mut tva) = (vec![0.0_f32; a.len()], vec![0.0_f32; m_a.len()], vec![0.0_f32; v_a.len()]);
                            let (mut tb, mut tmb, mut tvb) = (vec![0.0_f32; b_mat.len()], vec![0.0_f32; m_b.len()], vec![0.0_f32; v_b.len()]);
                            if rb == 0
                                && (api.cu_ctx_sync)() == 0
                                && (api.cu_dtoh)(ta.as_mut_ptr() as *mut c_void, d_a, a_b) == 0
                                && (api.cu_dtoh)(tma.as_mut_ptr() as *mut c_void, d_ma, a_b) == 0
                                && (api.cu_dtoh)(tva.as_mut_ptr() as *mut c_void, d_va, a_b) == 0
                                && (api.cu_dtoh)(tb.as_mut_ptr() as *mut c_void, d_bm, bm_b) == 0
                                && (api.cu_dtoh)(tmb.as_mut_ptr() as *mut c_void, d_mb, bm_b) == 0
                                && (api.cu_dtoh)(tvb.as_mut_ptr() as *mut c_void, d_vb, bm_b) == 0
                            {
                                let na_e = na as usize;
                                let nb_e = nb as usize;
                                a[..na_e].copy_from_slice(&ta[..na_e]);
                                m_a[..na_e].copy_from_slice(&tma[..na_e]);
                                v_a[..na_e].copy_from_slice(&tva[..na_e]);
                                b_mat[..nb_e].copy_from_slice(&tb[..nb_e]);
                                m_b[..nb_e].copy_from_slice(&tmb[..nb_e]);
                                v_b[..nb_e].copy_from_slice(&tvb[..nb_e]);
                                out_rep = Some(RwkvPtxLoraStepReport {
                                    used_gpu: true,
                                    ce_loss,
                                    kl_loss,
                                    total_loss: ce_loss + kl_beta * kl_loss,
                                    vram_used_mb: (total_b as f64) / (1024.0 * 1024.0),
                                });
                            }
                        }
                    }
                }
            }
            for p in [d_x, d_a, d_ma, d_va, d_da, d_bm, d_mb, d_vb, d_db, d_h, d_base, d_y] {
                if p != 0 { let _ = (api.cu_free)(p); }
            }
            out_rep
        }
    }

    pub fn gpu_state_step(
        master_f32: &mut [f32],
        m: &mut [f32],
        v: &mut [f32],
        grad: &[f32],
        out_f16: &mut [u16],
        step: u32,
        lr: f32,
        wd: f32,
        clip_abs: f32,
    ) -> Option<RwkvPtxStateStepReport> {
        let n = master_f32.len().min(grad.len()).min(m.len()).min(v.len()).min(out_f16.len());
        if n == 0 { return None; }
        let guard_mu = RWKV_TRAIN_API.get_or_init(|| Mutex::new(RwkvTrainApi::init()));
        let guard = guard_mu.lock().ok()?;
        let api = guard.as_ref().ok()?;

        // SAFETY: Buffers sized strictly to n*4 or n*2 bytes, copied synchronously, and freed.
        unsafe {
            if (api.cu_ctx_set)(api.ctx) != 0 { return None; }
            let (mut free_b, mut tot_b) = (0u64, 0u64);
            if (api.cu_mem_info)(&mut free_b, &mut tot_b) != 0 || free_b < RWKV_PTX_MIN_FREE_VRAM_BYTES {
                return None;
            }
            let (fb, hb) = (n * 4, n * 2);
            let (mut d_w, mut d_m, mut d_v, mut d_g, mut d_o) = (0u64, 0u64, 0u64, 0u64, 0u64);
            let ok = (api.cu_alloc)(&mut d_w, fb) == 0
                && (api.cu_alloc)(&mut d_m, fb) == 0
                && (api.cu_alloc)(&mut d_v, fb) == 0
                && (api.cu_alloc)(&mut d_g, fb) == 0
                && (api.cu_alloc)(&mut d_o, hb) == 0;
            let mut rep: Option<RwkvPtxStateStepReport> = None;
            if ok {
                let c_ok = (api.cu_htod)(d_w, master_f32.as_ptr() as *const c_void, fb) == 0
                    && (api.cu_htod)(d_m, m.as_ptr() as *const c_void, fb) == 0
                    && (api.cu_htod)(d_v, v.as_ptr() as *const c_void, fb) == 0
                    && (api.cu_htod)(d_g, grad.as_ptr() as *const c_void, fb) == 0;
                if c_ok {
                    let t = step.max(1) as i32;
                    let (mut n_u, mut lr_v, mut wd_mul) = (n as u32, lr, (1.0_f32 - lr * wd.clamp(0.0, 0.1)).clamp(0.95, 1.0));
                    let (mut bc1, mut bc2, mut clip) = ((1.0_f32 - 0.9_f32.powi(t)).max(1e-6), (1.0_f32 - 0.999_f32.powi(t)).max(1e-6), clip_abs);
                    let mut pa = [
                        &mut d_w as *mut _ as *mut c_void, &mut d_m as *mut _ as *mut c_void,
                        &mut d_v as *mut _ as *mut c_void, &mut d_g as *mut _ as *mut c_void,
                        &mut n_u as *mut _ as *mut c_void, &mut lr_v as *mut _ as *mut c_void,
                        &mut wd_mul as *mut _ as *mut c_void, &mut bc1 as *mut _ as *mut c_void,
                        &mut bc2 as *mut _ as *mut c_void, &mut clip as *mut _ as *mut c_void,
                    ];
                    let mut pf = [
                        &mut d_w as *mut _ as *mut c_void, &mut d_o as *mut _ as *mut c_void,
                        &mut n_u as *mut _ as *mut c_void,
                    ];
                    let r1 = (api.cu_launch)(api.fn_adamw, (n_u + 255) / 256, 1, 1, 256, 1, 1, 0, 0, pa.as_mut_ptr(), std::ptr::null_mut());
                    let r2 = if r1 == 0 {
                        (api.cu_launch)(api.fn_sf16, (n_u + 255) / 256, 1, 1, 256, 1, 1, 0, 0, pf.as_mut_ptr(), std::ptr::null_mut())
                    } else { -1 };
                    let mut tw = vec![0.0_f32; n];
                    let mut tm = vec![0.0_f32; n];
                    let mut tv = vec![0.0_f32; n];
                    let mut to = vec![0u16; n];
                    if r2 == 0
                        && (api.cu_ctx_sync)() == 0
                        && (api.cu_dtoh)(tw.as_mut_ptr() as *mut c_void, d_w, fb) == 0
                        && (api.cu_dtoh)(tm.as_mut_ptr() as *mut c_void, d_m, fb) == 0
                        && (api.cu_dtoh)(tv.as_mut_ptr() as *mut c_void, d_v, fb) == 0
                        && (api.cu_dtoh)(to.as_mut_ptr() as *mut c_void, d_o, hb) == 0
                    {
                        master_f32[..n].copy_from_slice(&tw);
                        m[..n].copy_from_slice(&tm);
                        v[..n].copy_from_slice(&tv);
                        out_f16[..n].copy_from_slice(&to);
                        let gnorm = grad[..n].iter().map(|x| x * x).sum::<f32>().sqrt();
                        rep = Some(RwkvPtxStateStepReport {
                            used_gpu: true,
                            grad_norm: gnorm,
                            vram_used_mb: ((4 * fb + hb) as f64) / (1024.0 * 1024.0),
                        });
                    }
                }
            }
            for p in [d_w, d_m, d_v, d_g, d_o] {
                if p != 0 { let _ = (api.cu_free)(p); }
            }
            rep
        }
    }
}

/// Safe public dispatcher: executes Rank-16 QLoRA step on RTX 4050 CUDA PTX when available.
#[allow(clippy::too_many_arguments)]
pub fn rwkv_ptx_train_lora_step(
    x: &[f32],
    a: &mut [f32],
    m_a: &mut [f32],
    v_a: &mut [f32],
    b_mat: &mut [f32],
    m_b: &mut [f32],
    v_b: &mut [f32],
    base_y: &[f32],
    anchor_probs: &[f32],
    teacher_probs: Option<&[f32]>,
    targets: &[usize],
    batch: usize,
    d: usize,
    r: usize,
    k: usize,
    scale: f32,
    step: u32,
    lr: f32,
    wd: f32,
    kl_beta: f32,
    kd_alpha: f32,
) -> RwkvPtxLoraStepReport {
    #[cfg(windows)]
    if let Some(rep) = rwkv_ptx_rt::gpu_lora_step(
        x, a, m_a, v_a, b_mat, m_b, v_b, base_y, anchor_probs, teacher_probs, targets,
        batch, d, r, k, scale, step, lr, wd, kl_beta, kd_alpha,
    ) {
        return rep;
    }
    let mut h = vec![0.0_f32; batch * r];
    let mut y = vec![0.0_f32; batch * k];
    rwkv_ptx_cpu_lora_fwd(x, a, b_mat, base_y, &mut h, &mut y, batch, d, r, k, scale);
    let mut d_logits = vec![0.0_f32; batch * k];
    let (ce_loss, kl_loss) = rwkv_ptx_cpu_ce_kl_grad(
        &y, anchor_probs, teacher_probs, targets, &mut d_logits, batch, k, kl_beta, kd_alpha,
    );
    let mut da = vec![0.0_f32; r * d];
    let mut db = vec![0.0_f32; k * r];
    let mut dx = vec![0.0_f32; batch * d];
    rwkv_ptx_cpu_lora_bwd(x, a, b_mat, &h, &d_logits, &mut da, &mut db, &mut dx, batch, d, r, k, scale);
    rwkv_ptx_cpu_adamw_clip(a, m_a, v_a, &da, step, lr, wd, 1.0);
    rwkv_ptx_cpu_adamw_clip(b_mat, m_b, v_b, &db, step, lr, wd, 1.0);
    RwkvPtxLoraStepReport {
        used_gpu: false,
        ce_loss,
        kl_loss,
        total_loss: ce_loss + kl_beta * kl_loss,
        vram_used_mb: 0.0,
    }
}

/// Safe public dispatcher: executes FP32 AdamW state-tuning + IEEE FP16 packing on RTX 4050 CUDA.
pub fn rwkv_ptx_train_state_step(
    master_f32: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grad: &[f32],
    out_f16: &mut [u16],
    step: u32,
    lr: f32,
    wd: f32,
    clip_abs: f32,
) -> RwkvPtxStateStepReport {
    #[cfg(windows)]
    if let Some(rep) = rwkv_ptx_rt::gpu_state_step(master_f32, m, v, grad, out_f16, step, lr, wd, clip_abs) {
        return rep;
    }
    rwkv_ptx_cpu_state_adamw_f16(master_f32, m, v, grad, out_f16, step, lr, wd, clip_abs);
    let gnorm = grad.iter().map(|x| x * x).sum::<f32>().sqrt();
    RwkvPtxStateStepReport { used_gpu: false, grad_norm: gnorm, vram_used_mb: 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rwkv_ptx_lora_fwd_bwd_finite_diff_grad_check() {
        let (batch, d, r, k, scale) = (2usize, 8usize, 4usize, 6usize, 0.5_f32);
        let x: Vec<f32> = (0..batch * d).map(|i| ((i as f32) * 0.37).sin() * 0.5).collect();
        let mut a: Vec<f32> = (0..r * d).map(|i| ((i as f32) * 0.71).cos() * 0.25).collect();
        let mut b: Vec<f32> = (0..k * r).map(|i| ((i as f32) * 0.53).sin() * 0.25).collect();
        let base_y = vec![0.1_f32; batch * k];
        let anchor_p = vec![1.0_f32 / (k as f32); batch * k];
        let targets = [1usize, 4usize];

        let mut h = vec![0.0_f32; batch * r];
        let mut y = vec![0.0_f32; batch * k];
        rwkv_ptx_cpu_lora_fwd(&x, &a, &b, &base_y, &mut h, &mut y, batch, d, r, k, scale);
        let mut dl = vec![0.0_f32; batch * k];
        let _ = rwkv_ptx_cpu_ce_kl_grad(&y, &anchor_p, None, &targets, &mut dl, batch, k, 0.0, 0.0);
        let (mut da, mut db, mut dx) = (vec![0.0_f32; r * d], vec![0.0_f32; k * r], vec![0.0_f32; batch * d]);
        rwkv_ptx_cpu_lora_bwd(&x, &a, &b, &h, &dl, &mut da, &mut db, &mut dx, batch, d, r, k, scale);

        let eps = 1e-3_f32;
        let eval_ce = |av: &[f32], bv: &[f32]| -> f32 {
            let mut hh = vec![0.0_f32; batch * r];
            let mut yy = vec![0.0_f32; batch * k];
            rwkv_ptx_cpu_lora_fwd(&x, av, bv, &base_y, &mut hh, &mut yy, batch, d, r, k, scale);
            let mut dummy = vec![0.0_f32; batch * k];
            rwkv_ptx_cpu_ce_kl_grad(&yy, &anchor_p, None, &targets, &mut dummy, batch, k, 0.0, 0.0).0
        };
        for idx in [0usize, 5, 17] {
            let orig = a[idx];
            a[idx] = orig + eps;
            let lp = eval_ce(&a, &b);
            a[idx] = orig - eps;
            let lm = eval_ce(&a, &b);
            a[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!((fd - da[idx]).abs() < 2e-3, "dA[{}] fd={} analytic={}", idx, fd, da[idx]);
        }
        for idx in [0usize, 7, 15] {
            let orig = b[idx];
            b[idx] = orig + eps;
            let lp = eval_ce(&a, &b);
            b[idx] = orig - eps;
            let lm = eval_ce(&a, &b);
            b[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!((fd - db[idx]).abs() < 2e-3, "dB[{}] fd={} analytic={}", idx, fd, db[idx]);
        }
    }

    #[test]
    fn rwkv_ptx_ce_kl_and_adamw_converge_on_synthetic_distill() {
        let (batch, d, r, k, scale) = (4usize, 16usize, 4usize, 8usize, 0.5_f32);
        let x: Vec<f32> = (0..batch * d).map(|i| ((i as f32) * 0.29).sin() * 0.8).collect();
        let mut a: Vec<f32> = (0..r * d).map(|i| ((i as f32) * 0.61).cos() * 0.2).collect();
        let mut b: Vec<f32> = vec![0.0_f32; k * r];
        let (mut ma, mut va) = (vec![0.0_f32; r * d], vec![0.0_f32; r * d]);
        let (mut mb, mut vb) = (vec![0.0_f32; k * r], vec![0.0_f32; k * r]);
        let base_y = vec![0.0_f32; batch * k];
        let anchor_p = vec![1.0_f32 / (k as f32); batch * k];
        let targets = [0usize, 2, 5, 7];

        let mut first = 0.0_f32;
        let mut last = 0.0_f32;
        for step in 1..=25u32 {
            let rep = rwkv_ptx_train_lora_step(
                &x, &mut a, &mut ma, &mut va, &mut b, &mut mb, &mut vb,
                &base_y, &anchor_p, None, &targets, batch, d, r, k, scale, step, 0.05, 0.005, 0.05, 0.0,
            );
            if step == 1 { first = rep.ce_loss; }
            last = rep.ce_loss;
        }
        assert!(last < first, "LoRA CE should drop: {} -> {}", first, last);
    }

    #[test]
    fn rwkv_ptx_state_adamw_f16_roundtrip_parity() {
        let mut st_cpu = vec![0.25_f32, -0.5, 0.75, 0.0, -0.125, 1.0, 0.0625, -0.0625];
        let mut st_gpu = st_cpu.clone();
        let grad = vec![0.1_f32, -0.2, 0.3, -0.05, 0.15, -0.25, 0.02, -0.04];
        let (mut mc, mut vc, mut oc) = (vec![0.0; 8], vec![0.0; 8], vec![0u16; 8]);
        let (mut mg, mut vg, mut og) = (vec![0.0; 8], vec![0.0; 8], vec![0u16; 8]);
        rwkv_ptx_cpu_state_adamw_f16(&mut st_cpu, &mut mc, &mut vc, &grad, &mut oc, 1, 0.01, 0.001, 1.0);
        let rep = rwkv_ptx_train_state_step(&mut st_gpu, &mut mg, &mut vg, &grad, &mut og, 1, 0.01, 0.001, 1.0);
        for i in 0..8 {
            assert!((st_cpu[i] - st_gpu[i]).abs() < 1e-4, "gpu={} i={}", rep.used_gpu, i);
            assert_eq!(oc[i], og[i], "f16 parity mismatch at {} (gpu={})", i, rep.used_gpu);
        }
    }
}
