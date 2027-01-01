//! Shared RWKV-7 CUDA driver FFI bindings, GPU descriptors, scratch layout, and hook registry.
//!
//! Extracted from `deep_rwkv7_cuda_graph` to keep every module under the 2200 LOC ceiling
//! with zero dependency cycles and zero `.unwrap()` calls in non-test code.

use std::sync::{Mutex, OnceLock};

pub use crate::deep_rwkv7_ptx_kernels::BT7M_V3_MAGIC;
pub use crate::deep_rwkv7_ptx_v4::BT7M_V4_MAGIC;
pub use crate::deep_rwkv7_ptx_v6::{BT7M_V5_MAGIC, BT7M_V6_MAGIC};
pub use crate::deep_rwkv7_ptx_v8::{BT7M_V7_MAGIC, BT7_CKP2_MAGIC, BT7_CKP_MAGIC, BT7_MED_MAGIC, BT7_SVD_MAGIC};

pub type Rwkv7NativeInferFn = fn(prompt: &str, max_tokens: usize, num_ctx: usize) -> Option<String>;
pub type Rwkv7NativeBatchInferFn = fn(prompts: &[String], max_tokens: usize) -> Option<Vec<String>>;
pub type Rwkv7NativeJsonInferFn = fn(prompt: &str, max_tokens: usize, num_ctx: usize) -> Option<String>;

static SLAB_RELEASER_HOOK: OnceLock<Mutex<Option<fn() -> bool>>> = OnceLock::new();
static NATIVE_INFER_HOOK: OnceLock<Mutex<Option<Rwkv7NativeInferFn>>> = OnceLock::new();
static NATIVE_BATCH_HOOK: OnceLock<Mutex<Option<Rwkv7NativeBatchInferFn>>> = OnceLock::new();
static NATIVE_JSON_HOOK: OnceLock<Mutex<Option<Rwkv7NativeJsonInferFn>>> = OnceLock::new();

/// Registers the process-wide `BT7M` GPU slab releaser without introducing module cycles.
pub fn register_rwkv7_gpu_slab_releaser(f: fn() -> bool) {
    let slot = SLAB_RELEASER_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = slot.lock() {
        *g = Some(f);
    }
}

/// Invokes the registered `BT7M` GPU slab releaser (if any) so Ollama can reclaim VRAM.
pub fn release_registered_rwkv7_gpu_slab() -> bool {
    if let Some(slot) = SLAB_RELEASER_HOOK.get() {
        if let Ok(g) = slot.lock() {
            if let Some(f) = *g {
                return f();
            }
        }
    }
    false
}

/// Registers the process-wide in-process native RWKV-7 inference hook (zero import cycles).
pub fn register_rwkv7_native_infer_hook(f: Rwkv7NativeInferFn) {
    let slot = NATIVE_INFER_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = slot.lock() {
        *g = Some(f);
    }
}

/// Returns true if an in-process native RWKV-7 hook has been registered.
pub fn has_registered_rwkv7_native_hook() -> bool {
    if let Some(slot) = NATIVE_INFER_HOOK.get() {
        if let Ok(g) = slot.lock() {
            return g.is_some();
        }
    }
    false
}

/// Attempts in-process native RWKV-7 inference without Ollama HTTP overhead.
pub fn try_invoke_registered_rwkv7_native(prompt: &str, max_tokens: usize, num_ctx: usize) -> Option<String> {
    let hook = { let g = NATIVE_INFER_HOOK.get()?.lock().ok()?; *g }?;
    hook(prompt, max_tokens, num_ctx)
}

pub fn register_rwkv7_native_batch_hook(f: Rwkv7NativeBatchInferFn) {
    let slot = NATIVE_BATCH_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = slot.lock() { *g = Some(f); }
}

pub fn try_invoke_registered_rwkv7_batch_native(prompts: &[String], max_tokens: usize) -> Option<Vec<String>> {
    let hook = { let g = NATIVE_BATCH_HOOK.get()?.lock().ok()?; *g }?;
    hook(prompts, max_tokens)
}

pub fn register_rwkv7_native_json_hook(f: Rwkv7NativeJsonInferFn) {
    let slot = NATIVE_JSON_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = slot.lock() { *g = Some(f); }
}

pub fn try_invoke_registered_rwkv7_native_json(prompt: &str, max_tokens: usize, num_ctx: usize) -> Option<String> {
    let hook = { let g = NATIVE_JSON_HOOK.get()?.lock().ok()?; *g }?;
    hook(prompt, max_tokens, num_ctx)
}

/// FNV-1a 64-bit hash over token IDs for the `O(1)` prefix-state LRU cache.
pub fn hash_token_prefix(toks: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in toks {
        for &b in &t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Byte-offset descriptor for one legacy `BT7M0002` RWKV-7 block inside VRAM allocations.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rwkv7LayerGpuDesc {
    pub an_w: usize, pub an_b: usize, pub an2_w: usize, pub an2_b: usize,
    pub lerp6: usize, pub w0: usize, pub a0: usize, pub v0: usize,
    pub kk_w: usize, pub ka_w: usize, pub rk_w: usize,
    pub ln_w: usize, pub ln_b: usize, pub cmix_lk: usize,
    pub w1: usize, pub w2: usize, pub a1: usize, pub a2: usize,
    pub v1: usize, pub v2: usize, pub g1: usize, pub g2: usize,
    pub wr: usize, pub ar: usize, pub vr: usize, pub gr: usize,
    pub tr_w1: usize, pub tr_w2: usize, pub tr_sc: usize,
    pub tk_w1: usize, pub tk_w2: usize, pub tk_sc: usize,
    pub tv_w1: usize, pub tv_w2: usize, pub tv_sc: usize,
    pub to_w1: usize, pub to_w2: usize, pub to_sc: usize,
    pub ck_w1: usize, pub ck_w2: usize, pub ck_sc: usize,
    pub cv_w1: usize, pub cv_w2: usize, pub cv_sc: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Rwkv7GlobalGpuDesc {
    pub d: usize,
    pub ffn: usize,
    pub n_layers: usize,
    pub head_size: usize,
    pub vocab: usize,
    pub emb_nw: usize, pub emb_nb: usize,
    pub out_nw: usize, pub out_nb: usize,
    pub lm_w1: usize, pub lm_w2: usize, pub lm_sc: usize,
}

/// Byte-offset descriptor for one `BT7M0003` (`G64-I4` + `Q8_32` + col-major `c_v`) block.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rwkv7V3LayerGpuDesc {
    pub an_w: usize, pub an_b: usize, pub an2_w: usize, pub an2_b: usize,
    pub lerp6: usize, pub w0: usize, pub a0: usize, pub v0: usize,
    pub kk_w: usize, pub ka_w: usize, pub rk_w: usize,
    pub ln_w: usize, pub ln_b: usize, pub cmix_lk: usize,
    pub w1_q: usize, pub w1_s: usize, pub w2_q: usize, pub w2_s: usize,
    pub a1_q: usize, pub a1_s: usize, pub a2_q: usize, pub a2_s: usize,
    pub v1_q: usize, pub v1_s: usize, pub v2_q: usize, pub v2_s: usize,
    pub g1_q: usize, pub g1_s: usize, pub g2_q: usize, pub g2_s: usize,
    pub wr: usize, pub ar: usize, pub vr: usize, pub gr: usize,
    pub tr_q: usize, pub tr_s: usize, pub tk_q: usize, pub tk_s: usize,
    pub tv_q: usize, pub tv_s: usize, pub to_q: usize, pub to_s: usize,
    pub ck_q: usize, pub ck_s: usize, pub cv_q: usize, pub cv_s: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Rwkv7V3GlobalGpuDesc {
    pub d: usize,
    pub ffn: usize,
    pub n_layers: usize,
    pub head_size: usize,
    pub vocab: usize,
    pub emb_q6k: usize,
    pub emb_nw: usize, pub emb_nb: usize,
    pub out_nw: usize, pub out_nb: usize,
    pub lm_q: usize, pub lm_s: usize,
}

/// Runtime telemetry reported by the `BT7M0003`/`BT7M0004` CUDA Graph engine.
#[derive(Clone, Debug, Default)]
pub struct Rwkv7V3Telemetry {
    pub is_v4: bool,
    pub is_v5: bool,
    pub is_v6: bool,
    pub is_v7: bool,
    pub coder_lora_active: bool,
    pub cuda_graph_captured: bool,
    pub chain4_captured: bool,
    pub l2_pinned: bool,
    pub lm_coarse_active: bool,
    pub lm_svd_active: bool,
    pub ck_pred_active: bool,
    pub medusa4_active: bool,
    pub prefix_cache_slots: usize,
    pub prefix_cache_in_vram: bool,
    pub last_cv_active: u32,
    pub last_cv_sparsity_pct: f32,
    pub last_ck_pred_skip_pct: f32,
    pub emb_resident_vram: bool,
    pub total_vram_mb: f64,
}

#[cfg(windows)]
pub mod ffi {
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};

    use crate::deep_rwkv7_ptx_kernels::RWKV7_V3_PTX_SRC;
    use crate::deep_rwkv7_ptx_v4::RWKV7_V4_PTX_SRC;
    pub use crate::deep_rwkv7_ptx_v5::RWKV7_V5_PTX_SRC;
    use crate::deep_rwkv7_ptx_v6::RWKV7_V6_PTX_SRC;
    use crate::deep_rwkv7_ptx_v7::RWKV7_V7_PTX_SRC;
    use crate::deep_rwkv7_ptx_v8::RWKV7_V8_PTX_SRC;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    pub type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    pub type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    pub type CuDevicePrimaryCtxRetainFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
    pub type CuCtxSetCurrentFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuCtxSyncFn = unsafe extern "system" fn() -> i32;
    pub type CuMemGetInfoFn = unsafe extern "system" fn(*mut u64, *mut u64) -> i32;
    pub type CuModLoadFn = unsafe extern "system" fn(*mut usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    pub type CuModGetFn = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
    pub type CuAllocFn = unsafe extern "system" fn(*mut u64, usize) -> i32;
    pub type CuFreeFn = unsafe extern "system" fn(u64) -> i32;
    pub type CuHtoDFn = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
    pub type CuDtoHFn = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
    pub type CuHtoDAsyncFn = unsafe extern "system" fn(u64, *const c_void, usize, usize) -> i32;
    pub type CuDtoHAsyncFn = unsafe extern "system" fn(*mut c_void, u64, usize, usize) -> i32;
    pub type CuDtoDAsyncFn = unsafe extern "system" fn(u64, u64, usize, usize) -> i32;
    pub type CuMemsetD8Fn = unsafe extern "system" fn(u64, u8, usize) -> i32;
    pub type CuMemsetD8AsyncFn = unsafe extern "system" fn(u64, u8, usize, usize) -> i32;
    pub type CuLaunchFn = unsafe extern "system" fn(
        usize, u32, u32, u32, u32, u32, u32, u32, usize, *mut *mut c_void, *mut *mut c_void,
    ) -> i32;
    pub type CuStreamCreateFn = unsafe extern "system" fn(*mut usize, u32) -> i32;
    pub type CuStreamDestroyFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuStreamSyncFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuStreamBeginCapFn = unsafe extern "system" fn(usize, u32) -> i32;
    pub type CuStreamEndCapFn = unsafe extern "system" fn(usize, *mut usize) -> i32;
    pub type CuGraphInstFlagsFn = unsafe extern "system" fn(*mut usize, usize, u64) -> i32;
    pub type CuGraphInstV2Fn = unsafe extern "system" fn(*mut usize, usize, *mut usize, *mut u8, usize) -> i32;
    pub type CuGraphLaunchFn = unsafe extern "system" fn(usize, usize) -> i32;
    pub type CuGraphExecDestroyFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuGraphDestroyFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuMemHostAllocFn = unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> i32;
    pub type CuMemFreeHostFn = unsafe extern "system" fn(*mut c_void) -> i32;
    pub type CuCtxSetLimitFn = unsafe extern "system" fn(u32, usize) -> i32;
    pub type CuStreamSetAttrFn = unsafe extern "system" fn(usize, u32, *const c_void) -> i32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuAccessPolicyWindow {
        base_ptr: u64,
        num_bytes: usize,
        hit_ratio: f32,
        hit_prop: u32,
        miss_prop: u32,
        _pad: [u64; 5],
    }

    pub const MAX_SPEC_B: usize = 8;

    pub unsafe fn load_fn<T>(lib: isize, name: &[u8]) -> Option<T> {
        let p = GetProcAddress(lib, name.as_ptr());
        if p.is_null() {
            return None;
        }
        // SAFETY: `p` is a non-null C-ABI function pointer from nvcuda.dll matching `T`.
        Some(std::mem::transmute_copy::<*const c_void, T>(&p))
    }

    pub struct Api {
        ctx: usize,
        _mod_v3: usize, _mod_v4: usize, _mod_v5: usize, _mod_v6: usize, _mod_v7: usize, _mod_v8: usize,
        // V3 fast kernels
        pub fn_embed: usize, pub fn_ln_lerp6: usize, pub fn_qkv: usize, pub fn_gemv: usize,
        pub fn_gemm: usize, pub fn_cv_sp: usize, pub fn_cv_bat: usize,
        pub fn_lora_dn: usize, pub fn_lora_up: usize, pub fn_wkv7: usize, pub fn_replay: usize,
        pub fn_ln2_cmix: usize, pub fn_out_ln: usize, pub fn_lm_arg: usize, pub fn_arg_red: usize,
        #[allow(dead_code)]
        pub fn_pack_g64: usize, pub fn_copy: usize,
        // V4 Ada sm_89 kernels
        pub fn_v4_ln_lerp6: usize, pub fn_v4_i3_gemv: usize, pub fn_v4_i3_gemm: usize,
        #[allow(dead_code)]
        pub fn_v4_mma: usize, pub fn_v4_lora_dn: usize, pub fn_v4_lora_up: usize,
        pub fn_v4_wkv7: usize, pub fn_v4_replay_all: usize,
        #[allow(dead_code)]
        pub fn_v4_cv_sp: usize,
        #[allow(dead_code)]
        pub fn_v4_cv_bat: usize, pub fn_v4_ln2_cmix: usize, pub fn_v4_out_ln: usize,
        pub fn_v4_lm_coarse: usize,
        #[allow(dead_code)]
        pub fn_v4_lm_refine: usize,
        pub fn_v4_chain_adv: usize,
        // V5 Ada sm_89 ultra-throughput kernels
        pub fn_v5_ln_only: usize, pub fn_v5_lerp6_q: usize, pub fn_v5_cmix_q: usize,
        pub fn_v5_i4_mma32: usize, pub fn_v5_i3_mma32: usize, pub fn_v5_lm_mma32: usize,
        pub fn_v5_lora_dn_bat: usize, pub fn_v5_lora_up_bat: usize,
        pub fn_v5_cv_mma: usize, pub fn_v5_cv_sp64: usize,
        // V6 Ada sm_89 WHT-64 + block-sparse c_v + coalesced 2-stage LM + rep penalty
        pub fn_v6_lerp6_wht: usize, pub fn_v6_cmix_wht: usize, pub fn_v6_wkv7_wht: usize,
        pub fn_v6_qkv_i3: usize, #[allow(dead_code)] pub fn_v6_ck_compact: usize, pub fn_v6_cv_mma_sp: usize,
        pub fn_v6_lm_exact_pen: usize, pub fn_v6_lm_mma32_pen: usize,
        pub fn_v6_ck_bitmask: usize, pub fn_v6_bitmask_scan: usize, pub fn_v6_cv_part_add: usize,
        pub fn_v6_cv_sp_f32_bat: usize,
        #[allow(dead_code)]
        pub fn_v6_ln_lerp6_b1: usize, pub fn_v6_ln2_cmix_b1: usize,
        pub fn_v6_lm_refine_pen: usize, pub fn_v6_coder_lora_bias: usize,
        // V7 Ada sm_89 fused c_k+bitmask, on-GPU rep_pen ring, batched LoRA+Gumbel LM head
        pub fn_v7_i3_ck_bm: usize, pub fn_v7_i4_ck_bm: usize,
        pub fn_v7_arg_push: usize, pub fn_v7_chain_adv: usize, pub fn_v7_lm_mma32_lora: usize,
        // V8 Ada sm_89 SVD coarse LM head, sparse c_k pre-gate predictor, mixed t_r/t_o I3
        pub fn_v8_q8_proj: usize, pub fn_v8_lm_svd_coarse: usize, pub fn_v8_ck_pred_mask: usize,
        pub fn_v8_ck_i3_sparse_bm: usize, pub fn_v8_ck_mask_bat: usize, pub fn_v8_qkv_r3_kv4: usize,
        pub fn_v8_zero_u32: usize, pub fn_v8_ck_1b_pred_mask: usize,
        // Driver fns
        pub cu_ctx_set: CuCtxSetCurrentFn, pub cu_ctx_sync: CuCtxSyncFn, pub cu_mem_info: CuMemGetInfoFn,
        pub cu_alloc: CuAllocFn, pub cu_free: CuFreeFn, pub cu_htod: CuHtoDFn, pub cu_dtoh: CuDtoHFn,
        pub cu_memset: CuMemsetD8Fn, pub cu_memset_async: Option<CuMemsetD8AsyncFn>, pub cu_launch: CuLaunchFn,
        pub cu_stream_create: Option<CuStreamCreateFn>, pub cu_stream_destroy: Option<CuStreamDestroyFn>,
        pub cu_stream_sync: Option<CuStreamSyncFn>, pub cu_begin_cap: Option<CuStreamBeginCapFn>,
        pub cu_end_cap: Option<CuStreamEndCapFn>, pub cu_graph_inst_flags: Option<CuGraphInstFlagsFn>,
        pub cu_graph_inst_v2: Option<CuGraphInstV2Fn>, pub cu_graph_launch: Option<CuGraphLaunchFn>,
        pub cu_graph_exec_destroy: Option<CuGraphExecDestroyFn>, pub cu_graph_destroy: Option<CuGraphDestroyFn>,
        pub cu_htod_async: Option<CuHtoDAsyncFn>, pub cu_dtoh_async: Option<CuDtoHAsyncFn>,
        pub cu_dtod_async: Option<CuDtoDAsyncFn>, pub cu_host_alloc: Option<CuMemHostAllocFn>,
        pub cu_host_free: Option<CuMemFreeHostFn>, pub cu_ctx_set_limit: Option<CuCtxSetLimitFn>,
        pub cu_stream_set_attr: Option<CuStreamSetAttrFn>,
    }
    // SAFETY: Protected by global Mutex; primary context bound before every CUDA driver call.
    unsafe impl Send for Api {}
    unsafe impl Sync for Api {}

    unsafe fn jit_ptx(cu_mload: CuModLoadFn, ptx: &str, label: &str) -> Result<usize, String> {
        let mut err = vec![0u8; 8192];
        let mut opts: [u32; 2] = [5, 6];
        let mut ov: [*mut c_void; 2] = [err.as_mut_ptr() as *mut c_void, (err.len() - 1) as *mut c_void];
        let mut m = 0usize;
        let rc = cu_mload(&mut m, ptx.as_ptr(), 2, opts.as_mut_ptr(), ov.as_mut_ptr());
        if rc != 0 || m == 0 {
            let end = err.iter().position(|&b| b == 0).unwrap_or(err.len());
            return Err(format!("{} PTX JIT rc={}: {}", label, rc, String::from_utf8_lossy(&err[..end]).trim()));
        }
        Ok(m)
    }

    impl Api {
        pub fn init() -> Result<Self, String> {
            // SAFETY: Loads system nvcuda.dll and initializes primary CUDA context + PTX modules.
            unsafe {
                let lib = stackc::deep_hw::load_system_dll_a(b"nvcuda.dll\0");
                if lib == 0 { return Err("no nvcuda.dll".into()); }
                let cu_init: CuInitFn = load_fn(lib, b"cuInit\0").ok_or("cuInit")?;
                let cu_dg: CuDeviceGetFn = load_fn(lib, b"cuDeviceGet\0").ok_or("cuDeviceGet")?;
                type CuDeviceGetAttrFn = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
                let cu_attr: Option<CuDeviceGetAttrFn> = load_fn(lib, b"cuDeviceGetAttribute\0");
                let cu_cr: CuDevicePrimaryCtxRetainFn = load_fn(lib, b"cuDevicePrimaryCtxRetain\0").ok_or("ctxRetain")?;
                let cu_ctx_set: CuCtxSetCurrentFn = load_fn(lib, b"cuCtxSetCurrent\0").ok_or("ctxSet")?;
                let cu_ctx_sync: CuCtxSyncFn = load_fn(lib, b"cuCtxSynchronize\0").ok_or("ctxSync")?;
                let cu_mem_info: CuMemGetInfoFn = load_fn(lib, b"cuMemGetInfo_v2\0").ok_or("memInfo")?;
                let cu_mload: CuModLoadFn = load_fn(lib, b"cuModuleLoadDataEx\0").ok_or("modLoad")?;
                let cu_mfn: CuModGetFn = load_fn(lib, b"cuModuleGetFunction\0").ok_or("modGetFn")?;
                let cu_alloc: CuAllocFn = load_fn(lib, b"cuMemAlloc_v2\0").ok_or("alloc")?;
                let cu_free: CuFreeFn = load_fn(lib, b"cuMemFree_v2\0").ok_or("free")?;
                let cu_htod: CuHtoDFn = load_fn(lib, b"cuMemcpyHtoD_v2\0").ok_or("htod")?;
                let cu_dtoh: CuDtoHFn = load_fn(lib, b"cuMemcpyDtoH_v2\0").ok_or("dtoh")?;
                let cu_memset: CuMemsetD8Fn = load_fn(lib, b"cuMemsetD8_v2\0").ok_or("memset")?;
                let cu_launch: CuLaunchFn = load_fn(lib, b"cuLaunchKernel\0").ok_or("launch")?;
                if cu_init(0) != 0 { return Err("cuInit failed".into()); }
                let mut dev = 0i32;
                if cu_dg(&mut dev, 0) != 0 { return Err("cuDeviceGet failed".into()); }
                if let Some(get_attr) = cu_attr {
                    let (mut major, mut minor) = (0i32, 0i32);
                    // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
                    if get_attr(&mut major, 75, dev) == 0 && get_attr(&mut minor, 76, dev) == 0 && major < 8 {
                        return Err(format!("rwkv7_v4_v8_requires_sm80 (detected sm_{}{})", major, minor));
                    }
                }
                let mut ctx = 0usize;
                if cu_cr(&mut ctx, dev) != 0 { return Err("ctx failed".into()); }
                type CuPrimaryCtxRelFn = unsafe extern "system" fn(i32) -> i32;
                let cu_ctx_rel: Option<CuPrimaryCtxRelFn> = load_fn(lib, b"cuDevicePrimaryCtxRelease_v2\0")
                    .or_else(|| load_fn(lib, b"cuDevicePrimaryCtxRelease\0"));
                if cu_ctx_set(ctx) != 0 {
                    if let Some(r) = cu_ctx_rel { let _ = r(dev); }
                    return Err("ctx set failed".into());
                }

                type CuModUnloadFn = unsafe extern "system" fn(usize) -> i32;
                let cu_munload: Option<CuModUnloadFn> = load_fn(lib, b"cuModuleUnload\0");
                let mut loaded_mods: Vec<usize> = Vec::with_capacity(6);
                let abort = |mods: Vec<usize>| {
                    if let Some(u) = cu_munload {
                        for m in mods { let _ = u(m); }
                    }
                    if let Some(r) = cu_ctx_rel {
                        let _ = r(dev);
                    }
                };
                let mv3 = match jit_ptx(cu_mload, RWKV7_V3_PTX_SRC, "v3") {
                    Ok(m) => { loaded_mods.push(m); m }
                    Err(e) => { abort(loaded_mods); return Err(e); }
                };
                let mv4 = match jit_ptx(cu_mload, RWKV7_V4_PTX_SRC, "v4") {
                    Ok(m) => { loaded_mods.push(m); m }
                    Err(e) => { abort(loaded_mods); return Err(e); }
                };
                let mv5 = match jit_ptx(cu_mload, RWKV7_V5_PTX_SRC, "v5") {
                    Ok(m) => { loaded_mods.push(m); m }
                    Err(e) => { abort(loaded_mods); return Err(e); }
                };
                let mv6 = match jit_ptx(cu_mload, RWKV7_V6_PTX_SRC, "v6") {
                    Ok(m) => { loaded_mods.push(m); m }
                    Err(e) => { abort(loaded_mods); return Err(e); }
                };
                let mv7 = match jit_ptx(cu_mload, RWKV7_V7_PTX_SRC, "v7").or_else(|_| {
                    let fb = RWKV7_V7_PTX_SRC
                        .replace(".version 7.8", ".version 7.5")
                        .replace(".target sm_89", ".target sm_80");
                    jit_ptx(cu_mload, &fb, "v7_sm80")
                }) {
                    Ok(m) => { loaded_mods.push(m); m }
                    Err(e) => { abort(loaded_mods); return Err(e); }
                };
                let mv8 = match jit_ptx(cu_mload, RWKV7_V8_PTX_SRC, "v8").or_else(|_| {
                    let fb = RWKV7_V8_PTX_SRC
                        .replace(".version 7.8", ".version 7.5")
                        .replace(".target sm_89", ".target sm_80");
                    jit_ptx(cu_mload, &fb, "v8_sm80")
                }) {
                    Ok(m) => { loaded_mods.push(m); m }
                    Err(e) => { abort(loaded_mods); return Err(e); }
                };
                let gf = |m: usize, nm: &[u8]| -> Result<usize, String> {
                    let mut f = 0usize;
                    if cu_mfn(&mut f, m, nm.as_ptr()) != 0 {
                        abort(loaded_mods.clone());
                        Err(format!("missing fn {:?}", nm))
                    } else {
                        Ok(f)
                    }
                };
                Ok(Self {
                    ctx, _mod_v3: mv3, _mod_v4: mv4, _mod_v5: mv5, _mod_v6: mv6, _mod_v7: mv7, _mod_v8: mv8,
                    fn_embed: gf(mv3, b"rwkv7_embed_q6k_ln_f32\0")?,
                    fn_ln_lerp6: gf(mv3, b"rwkv7_ln_lerp6_quant_i8_kernel\0")?,
                    fn_qkv: gf(mv3, b"rwkv7_g64_i4_qkv_gemv_kernel\0")?,
                    fn_gemv: gf(mv3, b"rwkv7_g64_i4_gemv_kernel\0")?,
                    fn_gemm: gf(mv3, b"rwkv7_g64_i4_gemm_batch_kernel\0")?,
                    fn_cv_sp: gf(mv3, b"rwkv7_cv_sparse_colmajor_kernel\0")?,
                    fn_cv_bat: gf(mv3, b"rwkv7_cv_batch_colmajor_kernel\0")?,
                    fn_lora_dn: gf(mv3, b"rwkv7_lora_q8_down_fused_kernel\0")?,
                    fn_lora_up: gf(mv3, b"rwkv7_lora_q8_up_fused_kernel\0")?,
                    fn_wkv7: gf(mv3, b"rwkv7_wkv7_head_smem_kernel\0")?,
                    fn_replay: gf(mv3, b"rwkv7_wkv7_replay_only_kernel\0")?,
                    fn_ln2_cmix: gf(mv3, b"rwkv7_ln2_cmix_quant_i8_kernel\0")?,
                    fn_out_ln: gf(mv3, b"rwkv7_out_ln_quant_i8_kernel\0")?,
                    fn_lm_arg: gf(mv3, b"rwkv7_lm_head_argmax_kernel\0")?,
                    fn_arg_red: gf(mv3, b"rwkv7_argmax_reduce_kernel\0")?,
                    fn_pack_g64: gf(mv3, b"rwkv7_pack_act_g64_i8_kernel\0")?,
                    fn_copy: gf(mv3, b"rwkv7_copy_f32_kernel\0")?,
                    fn_v4_ln_lerp6: gf(mv4, b"rwkv7_v4_ln_lerp6_quant_kernel\0")?,
                    fn_v4_i3_gemv: gf(mv4, b"rwkv7_v4_g64_i3_gemv_kernel\0")?,
                    fn_v4_i3_gemm: gf(mv4, b"rwkv7_v4_g64_i3_gemm_batch_kernel\0")?,
                    fn_v4_mma: gf(mv4, b"rwkv7_v4_g64_i4_gemm_mma_kernel\0")?,
                    fn_v4_lora_dn: gf(mv4, b"rwkv7_v4_lora_g32_i4_down_fused_kernel\0")?,
                    fn_v4_lora_up: gf(mv4, b"rwkv7_v4_lora_g32_i4_up_fused_kernel\0")?,
                    fn_v4_wkv7: gf(mv4, b"rwkv7_v4_wkv7_head_f16_kernel\0")?,
                    fn_v4_replay_all: gf(mv4, b"rwkv7_v4_wkv7_replay_all_f16_kernel\0")?,
                    fn_v4_cv_sp: gf(mv4, b"rwkv7_v4_cv_sparse_colmajor_kernel\0")?,
                    fn_v4_cv_bat: gf(mv4, b"rwkv7_v4_cv_batch_colmajor_kernel\0")?,
                    fn_v4_ln2_cmix: gf(mv4, b"rwkv7_v4_ln2_cmix_quant_kernel\0")?,
                    fn_v4_out_ln: gf(mv4, b"rwkv7_v4_out_ln_quant_kernel\0")?,
                    fn_v4_lm_coarse: gf(mv4, b"rwkv7_v4_lm_coarse_1b_kernel\0")?,
                    fn_v4_lm_refine: gf(mv4, b"rwkv7_v4_lm_refine_4k_kernel\0")?,
                    fn_v4_chain_adv: gf(mv4, b"rwkv7_v4_chain_advance_kernel\0")?,
                    fn_v5_ln_only: gf(mv5, b"rwkv7_v5_ln_only_kernel\0")?,
                    fn_v5_lerp6_q: gf(mv5, b"rwkv7_v5_lerp6_quant_par_kernel\0")?,
                    fn_v5_cmix_q: gf(mv5, b"rwkv7_v5_cmix_quant_par_kernel\0")?,
                    fn_v5_i4_mma32: gf(mv5, b"rwkv7_v5_g64_i4_gemm_mma32_kernel\0")?,
                    fn_v5_i3_mma32: gf(mv5, b"rwkv7_v5_g64_i3_gemm_mma32_kernel\0")?,
                    fn_v5_lm_mma32: gf(mv5, b"rwkv7_v5_lm_mma32_argmax_kernel\0")?,
                    fn_v5_lora_dn_bat: gf(mv5, b"rwkv7_v5_lora_g32_i4_down_batch_kernel\0")?,
                    fn_v5_lora_up_bat: gf(mv5, b"rwkv7_v5_lora_g32_i4_up_batch_kernel\0")?,
                    fn_v5_cv_mma: gf(mv5, b"rwkv7_v5_cv_mma_f16_kernel\0")?,
                    fn_v5_cv_sp64: gf(mv5, b"rwkv7_v5_cv_sparse64_decode_kernel\0")?,
                    fn_v6_lerp6_wht: gf(mv6, b"rwkv7_v6_lerp6_quant_wht_kernel\0")?,
                    fn_v6_cmix_wht: gf(mv6, b"rwkv7_v6_cmix_quant_wht_kernel\0")?,
                    fn_v6_wkv7_wht: gf(mv6, b"rwkv7_v6_wkv7_head_f16_wht_kernel\0")?,
                    fn_v6_qkv_i3: gf(mv6, b"rwkv7_v6_g64_i3_qkv_gemv_kernel\0")?,
                    fn_v6_ck_compact: gf(mv6, b"rwkv7_v6_ck_union_compact_kernel\0")?,
                    fn_v6_cv_mma_sp: gf(mv6, b"rwkv7_v6_cv_mma_f16_sparse_kernel\0")?,
                    fn_v6_lm_exact_pen: gf(mv6, b"rwkv7_v6_lm_exact_pen_kernel\0")?,
                    fn_v6_lm_mma32_pen: gf(mv6, b"rwkv7_v6_lm_mma32_pen_kernel\0")?,
                    fn_v6_ck_bitmask: gf(mv6, b"rwkv7_v6_ck_bitmask_kernel\0")?,
                    fn_v6_bitmask_scan: gf(mv6, b"rwkv7_v6_bitmask_scan_kernel\0")?,
                    fn_v6_cv_part_add: gf(mv6, b"rwkv7_v6_cv_part_add_kernel\0")?,
                    fn_v6_cv_sp_f32_bat: gf(mv6, b"rwkv7_v6_cv_sparse_f32_bat_kernel\0")?,
                    fn_v6_ln_lerp6_b1: gf(mv6, b"rwkv7_v6_ln_lerp6_wht_b1_kernel\0")?,
                    fn_v6_ln2_cmix_b1: gf(mv6, b"rwkv7_v6_ln2_cmix_wht_b1_kernel\0")?,
                    fn_v6_lm_refine_pen: gf(mv6, b"rwkv7_v6_lm_refine_pen_kernel\0")?,
                    fn_v6_coder_lora_bias: gf(mv6, b"rwkv7_v6_coder_lora_bias_kernel\0")?,
                    fn_v7_i3_ck_bm: gf(mv7, b"rwkv7_v7_i3_ck_bitmask_gemv_kernel\0")?,
                    fn_v7_i4_ck_bm: gf(mv7, b"rwkv7_v7_i4_ck_bitmask_gemv_kernel\0")?,
                    fn_v7_arg_push: gf(mv7, b"rwkv7_v7_argmax_push_recent_kernel\0")?,
                    fn_v7_chain_adv: gf(mv7, b"rwkv7_v7_chain_adv_recent_kernel\0")?,
                    fn_v7_lm_mma32_lora: gf(mv7, b"rwkv7_v7_lm_mma32_pen_lora_kernel\0")?,
                    fn_v8_q8_proj: gf(mv8, b"rwkv7_v8_q8_g64_proj_kernel\0")?,
                    fn_v8_lm_svd_coarse: gf(mv8, b"rwkv7_v8_lm_svd_coarse_kernel\0")?,
                    fn_v8_ck_pred_mask: gf(mv8, b"rwkv7_v8_ck_pred_mask_kernel\0")?,
                    fn_v8_ck_i3_sparse_bm: gf(mv8, b"rwkv7_v8_i3_ck_sparse_bm_kernel\0")?,
                    fn_v8_ck_mask_bat: gf(mv8, b"rwkv7_v8_ck_mask_bat_kernel\0")?,
                    fn_v8_qkv_r3_kv4: gf(mv8, b"rwkv7_v8_qkv_r3_kv4_kernel\0")?,
                    fn_v8_zero_u32: gf(mv8, b"rwkv7_v8_zero_u32_kernel\0")?,
                    fn_v8_ck_1b_pred_mask: gf(mv8, b"rwkv7_v8_ck_1b_pred_mask_kernel\0")?,
                    cu_ctx_set, cu_ctx_sync, cu_mem_info, cu_alloc, cu_free, cu_htod, cu_dtoh, cu_memset,
                    cu_memset_async: load_fn(lib, b"cuMemsetD8Async\0"), cu_launch,
                    cu_stream_create: load_fn(lib, b"cuStreamCreate\0"),
                    cu_stream_destroy: load_fn(lib, b"cuStreamDestroy_v2\0"),
                    cu_stream_sync: load_fn(lib, b"cuStreamSynchronize\0"),
                    cu_begin_cap: load_fn(lib, b"cuStreamBeginCapture_v2\0"),
                    cu_end_cap: load_fn(lib, b"cuStreamEndCapture\0"),
                    cu_graph_inst_flags: load_fn(lib, b"cuGraphInstantiateWithFlags\0"),
                    cu_graph_inst_v2: load_fn(lib, b"cuGraphInstantiate_v2\0"),
                    cu_graph_launch: load_fn(lib, b"cuGraphLaunch\0"),
                    cu_graph_exec_destroy: load_fn(lib, b"cuGraphExecDestroy\0"),
                    cu_graph_destroy: load_fn(lib, b"cuGraphDestroy\0"),
                    cu_htod_async: load_fn(lib, b"cuMemcpyHtoDAsync_v2\0"),
                    cu_dtoh_async: load_fn(lib, b"cuMemcpyDtoHAsync_v2\0"),
                    cu_dtod_async: load_fn(lib, b"cuMemcpyDtoDAsync_v2\0"),
                    cu_host_alloc: load_fn(lib, b"cuMemHostAlloc\0"),
                    cu_host_free: load_fn(lib, b"cuMemFreeHost\0"),
                    cu_ctx_set_limit: load_fn(lib, b"cuCtxSetLimit\0"),
                    cu_stream_set_attr: load_fn(lib, b"cuStreamSetAttribute\0"),
                })
            }
        }
    }

    pub static API: OnceLock<Mutex<Result<Api, String>>> = OnceLock::new();
    pub fn with_api<T, F: FnOnce(&Api) -> Option<T>>(f: F) -> Option<T> {
        let mut g = API.get_or_init(|| Mutex::new(Api::init())).lock().ok()?;
        let api = g.as_mut().ok()?;
        // SAFETY: Always bind the retained primary context before launching on current thread.
        if unsafe { (api.cu_ctx_set)(api.ctx) } != 0 { return None; }
        f(api)
    }

    #[inline]
    pub unsafe fn launch(
        api: &Api, f: usize, gx: u32, gy: u32, gz: u32, bx: u32, stream: usize, params: &mut [*mut c_void],
    ) -> bool {
        (api.cu_launch)(f, gx, gy, gz, bx, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) == 0
    }

    pub fn alloc_dev(bytes: usize) -> Option<u64> {
        if bytes == 0 { return None; }
        with_api(|api| {
            let mut ptr = 0u64;
            // SAFETY: api context is bound.
            if unsafe { (api.cu_alloc)(&mut ptr, bytes) } == 0 { Some(ptr) } else { None }
        })
    }
    pub fn check_free_vram(need_bytes: u64) -> bool {
        with_api(|api| {
            let (mut free_b, mut tot_b) = (0u64, 0u64);
            // SAFETY: api context is bound.
            if unsafe { (api.cu_mem_info)(&mut free_b, &mut tot_b) } == 0 && free_b >= need_bytes { Some(()) } else { None }
        }).is_some()
    }
    pub fn free_dev(ptr: u64) {
        if ptr != 0 { let _ = with_api(|api| {
            // SAFETY: pointer allocated by alloc_dev on same context.
            unsafe { let _ = (api.cu_free)(ptr); } Some(())
        }); }
    }
    pub(crate) fn htod_bytes(dst: u64, cap: usize, off: usize, src: *const c_void, nbytes: usize) -> bool {
        if nbytes == 0 || off.saturating_add(nbytes) > cap { return false; }
        // SAFETY: bounds checked against cap; sync stream 0 so CU_STREAM_NON_BLOCKING streams see completed writes.
        with_api(|api| if unsafe { (api.cu_htod)(dst + off as u64, src, nbytes) } == 0 && unsafe { (api.cu_ctx_sync)() } == 0 { Some(()) } else { None }).is_some()
    }
    pub(crate) fn dtoh_bytes(dst: *mut c_void, src: u64, nbytes: usize) -> bool {
        // SAFETY: caller provides valid writable dst buffer of size nbytes.
        with_api(|api| if unsafe { (api.cu_dtoh)(dst, src, nbytes) } == 0 { Some(()) } else { None }).is_some()
    }
    pub fn memset_zero(dst: u64, nbytes: usize) -> bool {
        // SAFETY: valid device pointer and size; sync stream 0 before any non-blocking stream reads dst.
        with_api(|api| if unsafe { (api.cu_memset)(dst, 0, nbytes) } == 0 && unsafe { (api.cu_ctx_sync)() } == 0 { Some(()) } else { None }).is_some()
    }
    pub fn memset_zero_stream(dst: u64, nbytes: usize, stream: usize) -> bool {
        with_api(|api| unsafe {
            if stream != 0 {
                if let Some(f) = api.cu_memset_async {
                    return if f(dst, 0, nbytes, stream) == 0 { Some(()) } else { None };
                }
            }
            if (api.cu_memset)(dst, 0, nbytes) == 0 && (api.cu_ctx_sync)() == 0 { Some(()) } else { None }
        }).is_some()
    }
    pub fn sync_stream(api: &Api, stream: usize) -> bool {
        // SAFETY: api context bound and stream created on same context (or 0).
        unsafe {
            if stream != 0 {
                if let Some(f) = api.cu_stream_sync { return f(stream) == 0; }
            }
            (api.cu_ctx_sync)() == 0
        }
    }
    pub fn pin_l2_window(stream: usize, ptr: u64, nbytes: usize) -> bool {
        with_api(|api| unsafe {
            let (Some(set_lim), Some(set_attr)) = (api.cu_ctx_set_limit, api.cu_stream_set_attr) else { return None; };
            // Best-effort CU_LIMIT_PERSISTING_L2_CACHE_SIZE (enum 6) = 11 MiB on RTX 4050 12 MiB L2.
            let _ = set_lim(6, 11 * 1024 * 1024);
            let win = CuAccessPolicyWindow {
                base_ptr: ptr, num_bytes: nbytes, hit_ratio: 1.0, hit_prop: 2, miss_prop: 0, _pad: [0; 5],
            };
            // CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
            if set_attr(stream, 1, &win as *const _ as *const c_void) == 0 { Some(()) } else { None }
        }).is_some()
    }

    // =========================================================================
    // V3 Scratch Layout Helper
    // =========================================================================
    #[derive(Clone, Copy)]
    pub struct V3Layout {
        pub p_tok_ids: u64, pub p_x: u64, pub p_norm_pad: u64,
        pub p_qr: u64, pub p_scr: u64, pub p_sumr: u64,
        pub p_qk: u64, pub p_sck: u64, pub p_sumk: u64,
        pub p_qv: u64, pub p_scv: u64, pub p_sumv: u64,
        pub p_qw: u64, pub p_scw: u64, pub p_sumw: u64,
        pub p_qa: u64, pub p_sca: u64, pub p_suma: u64,
        pub p_qvl: u64, pub p_scvl: u64, pub p_sumvl: u64,
        pub p_qg: u64, pub p_scg: u64, pub p_sumg: u64,
        pub p_r: u64, pub p_w: u64, pub p_k: u64, pub p_v: u64, pub p_a: u64, pub p_g: u64,
        pub p_vf: u64, pub p_lt: u64,
        pub p_qcur: u64, pub p_sccur: u64, pub p_sumcur: u64,
        pub p_ck: u64, pub p_aidx: u64, pub p_aval: u64, pub p_acnt: u64,
        pub p_amask: u64, pub p_cv_part: u64,
        pub p_logits: u64, pub p_pval: u64, pub p_pidx: u64, pub p_best: u64,
        pub p_lm_cand: u64,
        pub p_svd_z: u64, pub p_ck_z: u64, pub p_ck_pmask: u64, pub p_ck_pidx: u64, pub p_ck_pcnt: u64,
        pub p_json_mask: u64, pub p_lora_bias: u64, pub p_batch_temps: u64,
        pub p_chain_out: u64,
        pub p_recent: u64, pub p_rec_len: u64,
        pub p_sk: u64, pub p_sv: u64, pub p_sw: u64, pub p_skk: u64, pub p_sa: u64,
        pub p_att_ring: u64, pub p_ffn_ring: u64,
        pub total_bytes: usize,
    }

    impl V3Layout {
        pub fn build(base: u64, d: usize, f: usize, nl: usize, v: usize, max_b: usize) -> Self {
            let nw_d = d / 64;
            let n32_d = d / 32;
            let nw_f = f / 64;
            let n_lm_blocks = (v + 15) / 16;
            let mut off = 0usize;
            let mut take = |bytes: usize| -> u64 {
                let p = base + off as u64;
                off += (bytes + 15) & !15;
                p
            };
            let p_tok_ids = take(max_b * 4);
            let p_x = take(max_b * d * 4);
            let p_norm_pad = take((max_b * 2) * d * 4);
            let p_qr = take(max_b * d.max(f)); let p_scr = take(max_b * nw_d.max(nw_f) * 4); let p_sumr = take(max_b * nw_d.max(nw_f) * 4);
            let p_qk = take(max_b * d); let p_sck = take(max_b * nw_d * 4); let p_sumk = take(max_b * nw_d * 4);
            let p_qv = take(max_b * d); let p_scv = take(max_b * nw_d * 4); let p_sumv = take(max_b * nw_d * 4);
            let p_qw = take(max_b * d); let p_scw = take(max_b * n32_d * 4); let p_sumw = take(max_b * n32_d * 4);
            let p_qa = take(max_b * d); let p_sca = take(max_b * n32_d * 4); let p_suma = take(max_b * n32_d * 4);
            let p_qvl = take(max_b * d); let p_scvl = take(max_b * n32_d * 4); let p_sumvl = take(max_b * n32_d * 4);
            let p_qg = take(max_b * d); let p_scg = take(max_b * n32_d * 4); let p_sumg = take(max_b * n32_d * 4);
            let p_r = take(max_b * d * 4); let p_w = take(max_b * d * 4); let p_k = take(max_b * d * 4);
            let p_v = take(max_b * d * 4); let p_a = take(max_b * d * 4); let p_g = take(max_b * d * 4);
            let p_vf = take(max_b * d * 4); let p_lt = take(max_b * 1024 * 4);
            let p_qcur = take(max_b * d); let p_sccur = take(max_b * nw_d * 4); let p_sumcur = take(max_b * nw_d * 4);
            let p_ck = take(max_b * f * 4);
            let p_aidx = take(f * 4); let p_aval = take(f * 4); let p_acnt = take(16);
            let p_amask = take(((f + 31) / 32).max(16) * 4);
            let p_cv_part = take(4 * max_b * d * 4);
            let p_logits = take(v * 4);
            let p_pval = take(max_b * n_lm_blocks * 4); let p_pidx = take(max_b * n_lm_blocks * 4);
            let p_best = take(max_b * 4 + 16);
            let p_lm_cand = take(((v + 15) / 16) * 4 + 16);
            let p_svd_z = take(128 * 4);
            let p_ck_z = take(max_b * 64 * 4);
            let p_ck_pmask = take(max_b * ((f + 31) / 32) * 4);
            let p_ck_pidx = take(f * 4);
            let p_ck_pcnt = take(16);
            let p_json_mask = take(((v + 31) / 32) * 4 + 16);
            let p_lora_bias = take(max_b * 256 * 4 + 16);
            let p_batch_temps = take(max_b * 4 + 16);
            let p_chain_out = take(64);
            let p_recent = take(64 * 4);
            let p_rec_len = take(16);
            // Speculative replay ring: up to MAX_SPEC_B steps per layer
            let rep_sz = nl * MAX_SPEC_B * d * 4;
            let p_sk = take(rep_sz); let p_sv = take(rep_sz); let p_sw = take(rep_sz);
            let p_skk = take(rep_sz); let p_sa = take(rep_sz);
            let p_att_ring = take(rep_sz); let p_ffn_ring = take(rep_sz);
            Self {
                p_tok_ids, p_x, p_norm_pad, p_qr, p_scr, p_sumr, p_qk, p_sck, p_sumk, p_qv, p_scv, p_sumv,
                p_qw, p_scw, p_sumw, p_qa, p_sca, p_suma, p_qvl, p_scvl, p_sumvl, p_qg, p_scg, p_sumg,
                p_r, p_w, p_k, p_v, p_a, p_g, p_vf, p_lt,
                p_qcur, p_sccur, p_sumcur, p_ck, p_aidx, p_aval, p_acnt, p_amask, p_cv_part,
                p_logits, p_pval, p_pidx, p_best, p_lm_cand, p_svd_z, p_ck_z, p_ck_pmask, p_ck_pidx, p_ck_pcnt, p_json_mask, p_lora_bias, p_batch_temps, p_chain_out, p_recent, p_rec_len, p_sk, p_sv, p_sw, p_skk, p_sa,
                p_att_ring, p_ffn_ring, total_bytes: off,
            }
        }
    }

    // =========================================================================
    // Prefix State Cache (LRU up to 4 snapshots in VRAM or pinned RAM)
    // =========================================================================
    pub struct PrefixSlot {
        pub hash: u64,
        pub toks: Vec<u32>,
        pub last_used: u64,
        pub dev_ptr: u64,
        pub host_buf: Vec<u8>,
    }
}

/// Parsed rank-R SVD coarse LM head sidecar (`BT7SVD01`).
#[derive(Clone, Debug)]
pub struct SvdLmSidecar {
    pub vocab: usize,
    pub d: usize,
    pub rank: usize,
    pub b_q: Vec<u8>,
    pub b_s: Vec<u8>,
    pub q_q: Vec<u8>,
    pub q_s: Vec<u8>,
}

/// Parsed compact enabled-only 1-bit sign `c_k` pre-gate predictor sidecar (`BT7CKP02`).
#[derive(Clone, Debug)]
pub struct CkPredSidecar {
    pub n_layers: usize,
    pub d: usize,
    pub ffn: usize,
    pub nw32: usize,
    pub layer_slot: Vec<u8>,
    pub w1b: Vec<u8>,
    pub thr_i16: Vec<u8>,
}

/// Compact runtime `RWKV-Medusa-4` neural speculative drafter (`BT7MED01`).
#[derive(Clone, Debug)]
pub struct Medusa4Runtime {
    pub d: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub n_heads: usize,
    pub conf_thr: f32,
    pub vocab_map: Vec<u32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl Medusa4Runtime {
    /// Drafts up to `n_heads` speculative tokens from final hidden state `h[d]`.
    pub fn draft_from_hidden(&self, h: &[f32]) -> Vec<u32> {
        if h.len() < self.d || self.top_k == 0 || self.hidden == 0 { return Vec::new(); }
        let mut out = Vec::with_capacity(self.n_heads);
        let mut mid = vec![0.0_f32; self.hidden];
        for hd in 0..self.n_heads {
            let w1_base = hd * self.hidden * self.d;
            let b1_base = hd * self.hidden;
            for j in 0..self.hidden {
                let row = &self.w1[w1_base + j * self.d..w1_base + (j + 1) * self.d];
                let mut s = self.b1[b1_base + j];
                for i in 0..self.d { s += row[i] * h[i]; }
                mid[j] = s / (1.0 + (-s).exp());
            }
            let w2_base = hd * self.top_k * self.hidden;
            let b2_base = hd * self.top_k;
            let (mut best_k, mut best_l, mut second_l) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for k in 0..self.top_k {
                let row = &self.w2[w2_base + k * self.hidden..w2_base + (k + 1) * self.hidden];
                let mut s = self.b2[b2_base + k];
                for j in 0..self.hidden { s += row[j] * mid[j]; }
                if s > best_l { second_l = best_l; best_l = s; best_k = k; }
                else if s > second_l { second_l = s; }
            }
            let margin = best_l - second_l;
            if !best_l.is_finite() || margin < self.conf_thr { break; }
            out.push(self.vocab_map[best_k]);
        }
        out
    }
}

fn rd_sc_u32(b: &[u8], off: &mut usize) -> Option<u32> {
    if *off + 4 > b.len() { return None; }
    let v = u32::from_le_bytes([b[*off], b[*off + 1], b[*off + 2], b[*off + 3]]);
    *off += 4;
    Some(v)
}

fn rd_sc_vec(b: &[u8], off: &mut usize, n: usize) -> Option<Vec<u8>> {
    if *off + n > b.len() { return None; }
    let v = b[*off..*off + n].to_vec();
    *off += n;
    Some(v)
}

/// Loads `BT7SVD01` sidecar if present and dimensions match.
pub fn load_svd_lm_sidecar(path: &std::path::Path, vocab: usize, d: usize) -> Option<SvdLmSidecar> {
    let raw = std::fs::read(path).ok()?;
    if raw.len() < 20 || &raw[..8] != BT7_SVD_MAGIC { return None; }
    let mut off = 8usize;
    let (fv, fd, fr) = (rd_sc_u32(&raw, &mut off)? as usize, rd_sc_u32(&raw, &mut off)? as usize, rd_sc_u32(&raw, &mut off)? as usize);
    if fv != vocab || fd != d || fr == 0 || fr > 128 || fr % 4 != 0 || fd % 64 != 0 { return None; }
    let nw = fd / 64;
    let b_q = rd_sc_vec(&raw, &mut off, fr * nw * 64)?;
    let b_s = rd_sc_vec(&raw, &mut off, fr * nw * 2)?;
    let q_q = rd_sc_vec(&raw, &mut off, fv * fr)?;
    let q_s = rd_sc_vec(&raw, &mut off, fv * 2)?;
    Some(SvdLmSidecar { vocab: fv, d: fd, rank: fr, b_q, b_s, q_q, q_s })
}

/// Loads compact `BT7CKP02` 1-bit sign `c_k` predictor sidecar if present and dimensions match.
pub fn load_ck_pred_sidecar(path: &std::path::Path, n_layers: usize, d: usize, ffn: usize) -> Option<CkPredSidecar> {
    let raw = std::fs::read(path).ok()?;
    if raw.len() < 24 || &raw[..8] != BT7_CKP2_MAGIC { return None; }
    let mut off = 8usize;
    let (fl, fd, ff, nw32) = (
        rd_sc_u32(&raw, &mut off)? as usize, rd_sc_u32(&raw, &mut off)? as usize,
        rd_sc_u32(&raw, &mut off)? as usize, rd_sc_u32(&raw, &mut off)? as usize,
    );
    if fl != n_layers || fd != d || ff != ffn || nw32 != fd / 32 || fd % 32 != 0 { return None; }
    let layer_slot = rd_sc_vec(&raw, &mut off, fl)?;
    let n_en = layer_slot.iter().filter(|&&s| s != 0xFF).count();
    if n_en == 0 || layer_slot.iter().filter(|&&s| s != 0xFF).any(|&s| (s as usize) >= n_en) {
        return None;
    }
    let w1b_len = n_en.checked_mul(ff)?.checked_mul(nw32)?.checked_mul(4)?;
    let thr_len = n_en.checked_mul(ff)?.checked_mul(2)?;
    let w1b = rd_sc_vec(&raw, &mut off, w1b_len)?;
    let thr_i16 = rd_sc_vec(&raw, &mut off, thr_len)?;
    Some(CkPredSidecar { n_layers: fl, d: fd, ffn: ff, nw32, layer_slot, w1b, thr_i16 })
}

/// Loads `BT7MED01` sidecar if present and hidden dim matches.
pub fn load_medusa4_sidecar(path: &std::path::Path, d: usize) -> Option<Medusa4Runtime> {
    let raw = std::fs::read(path).ok()?;
    if raw.len() < 28 || &raw[..8] != BT7_MED_MAGIC { return None; }
    let mut off = 8usize;
    let fd = rd_sc_u32(&raw, &mut off)? as usize;
    let fh = rd_sc_u32(&raw, &mut off)? as usize;
    let fk = rd_sc_u32(&raw, &mut off)? as usize;
    let fnh = rd_sc_u32(&raw, &mut off)? as usize;
    let conf_thr = f32::from_bits(rd_sc_u32(&raw, &mut off)?);
    if fd != d || fh == 0 || fk == 0 || fnh == 0 || fnh > 6 { return None; }
    let vm_bytes = fk.checked_mul(4)?;
    if off.checked_add(vm_bytes)? > raw.len() { return None; }
    let mut vocab_map = Vec::with_capacity(fk);
    for _ in 0..fk { vocab_map.push(rd_sc_u32(&raw, &mut off)?); }
    let rd_f32s = |raw: &[u8], off: &mut usize, n: usize| -> Option<Vec<f32>> {
        let nb = n.checked_mul(4)?;
        let end = off.checked_add(nb)?;
        if end > raw.len() { return None; }
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let p = *off + i * 4;
            v.push(f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]));
        }
        *off = end;
        Some(v)
    };
    let w1_n = fnh.checked_mul(fh)?.checked_mul(fd)?;
    let b1_n = fnh.checked_mul(fh)?;
    let w2_n = fnh.checked_mul(fk)?.checked_mul(fh)?;
    let b2_n = fnh.checked_mul(fk)?;
    let w1 = rd_f32s(&raw, &mut off, w1_n)?;
    let b1 = rd_f32s(&raw, &mut off, b1_n)?;
    let w2 = rd_f32s(&raw, &mut off, w2_n)?;
    let b2 = rd_f32s(&raw, &mut off, b2_n)?;
    Some(Medusa4Runtime { d: fd, hidden: fh, top_k: fk, n_heads: fnh, conf_thr, vocab_map, w1, b1, w2, b2 })
}
