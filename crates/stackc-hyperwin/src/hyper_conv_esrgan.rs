//! Hyper Converter — Stage E1–E4: Native DirectML GPU Real-ESRGAN (`SRVGGNetCompact`)
//! Super-Resolution Engine (`onnxruntime.dll` DirectML v1.19.2 + `realesr-general-x4v3`).
//!
//! Pure Rust `std` + dynamic Windows `onnxruntime.dll` / `dxgi.dll` FFI. Zero Python,
//! zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, and zero
//! overwriting of Piper's CPU `bin\piper\onnxruntime.dll`.
//!
//! Integrates 4 verified `stackC` engines:
//! 1. DXGI NVIDIA discrete GPU selector (`vendor_id == 0x10DE`) + DirectML EP (`ORT_SEQUENTIAL`,
//!    `DisableMemPattern`, `ORT_ENABLE_ALL`).
//! 2. `HyperSAT` (`CdclSolver`) + `probe_lm4_gpu_status()` seamless tile planner with `pad = 16`
//!    and raised-cosine Hann overlap feathering.
//! 3. `BalTrit64` 64-way balanced-ternary static-tile cache skip (`mad < 1.2 && hamming <= 2`).
//! 4. `asinh` color/exposure lock + `SWAR21` Pareto auto-selector (`sw <= 1280 && sh <= 720` SDR).

use std::ffi::{c_char, c_void, CStr};
use std::path::{Path, PathBuf};

use stackc::altbt_swar::BalTrit64;
use stackc::deep_lm4_cuda::probe_lm4_gpu_status;
use stackc::deep_neuro_math::{swar21_pack_objectives, swar21_pareto_nondominated};
use stackc::hypersat::{enc_lit, CdclSolver};

pub const ESR_SCALE: usize = 4;
pub const ESR_MIN_MODEL_BYTES: u64 = 1_000_000;
pub const ESR_TILE_PAD: usize = 16;

#[derive(Clone, Debug)]
pub struct EsrganRuntimePaths {
    pub ort_dml_dll: PathBuf,
    pub model_fp16: Option<PathBuf>,
    pub model_fp32: Option<PathBuf>,
    pub preferred_model: PathBuf,
    pub use_fp16_model: bool,
}

/// Discovers the isolated DirectML ONNX Runtime DLL (`bin\ort_dml\onnxruntime.dll`)
/// and `realesr-general-x4v3` FP16/FP32 ONNX models under `%LOCALAPPDATA%\Programs\HyperVideo\`.
pub fn hc_esr_discover_runtime() -> Option<EsrganRuntimePaths> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .map(|p| p.join("Programs").join("HyperVideo"))?;
    let ort_dml_dll = base.join("bin").join("ort_dml").join("onnxruntime.dll");
    if !ort_dml_dll.is_file() {
        return None;
    }
    let models_dir = base.join("models").join("esrgan");
    let fp16_cand = models_dir.join("realesr-general-x4v3_fp16.onnx");
    let fp32_cand = models_dir.join("realesr-general-x4v3.onnx");
    let valid_file = |p: &Path| -> bool {
        std::fs::metadata(p).map(|m| m.is_file() && m.len() >= ESR_MIN_MODEL_BYTES).unwrap_or(false)
    };
    let model_fp16 = if valid_file(&fp16_cand) { Some(fp16_cand) } else { None };
    let model_fp32 = if valid_file(&fp32_cand) { Some(fp32_cand) } else { None };
    let (preferred_model, use_fp16_model) = if let Some(ref p) = model_fp16 {
        (p.clone(), true)
    } else if let Some(ref p) = model_fp32 {
        (p.clone(), false)
    } else {
        return None;
    };
    Some(EsrganRuntimePaths {
        ort_dml_dll,
        model_fp16,
        model_fp32,
        preferred_model,
        use_fp16_model,
    })
}

pub fn hc_esr_runtime_ready() -> bool {
    hc_esr_discover_runtime().is_some()
}

// ============================================================================
// Pure-Rust IEEE 754 binary16 <-> binary32 conversion
// ============================================================================

pub use stackc::deep_io::f32_to_f16_bits;

#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let fe = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | fe | (m << 13));
    }
    if exp == 31 {
        let fm = if mant == 0 { 0 } else { 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | fm);
    }
    let fe = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | fe | (mant << 13))
}

#[inline]
fn esr_u8_to_f16_lut() -> &'static [u16; 256] {
    static LUT: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0u16; 256];
        for i in 0..256 {
            t[i] = f32_to_f16_bits(i as f32 / 255.0);
        }
        t
    })
}

#[inline]
fn esr_f16_to_u8_lut() -> &'static [u8; 65536] {
    static LUT: std::sync::OnceLock<Box<[u8; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = Box::new([0u8; 65536]);
        for bits in 0..65536u32 {
            let v = f16_bits_to_f32(bits as u16);
            t[bits as usize] = if v.is_finite() {
                (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            } else if v > 0.0 {
                255
            } else {
                0
            };
        }
        t
    })
    .as_ref()
}

// ============================================================================
// DXGI discrete NVIDIA GPU adapter selector (vendor_id == 0x10DE)
// ============================================================================

#[cfg(windows)]
mod dxgi_sel {
    use super::*;

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u8; 8],
        flags: u32,
    }

    const IID_IDXGIFACTORY1: [u8; 16] = [
        0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d,
        0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87,
    ];

    #[link(name = "dxgi")]
    extern "system" {
        fn CreateDXGIFactory1(riid: *const [u8; 16], ppFactory: *mut *mut c_void) -> i32;
    }

    #[inline]
    unsafe fn ort_fn_ptr<T: Copy>(ptr: *const c_void) -> T {
        debug_assert!(!ptr.is_null());
        // SAFETY: `ptr` is a validated non-null COM/ORT vtable entry matching signature `T`.
        std::mem::transmute_copy::<*const c_void, T>(&ptr)
    }

    #[cfg(windows)]
    use crate::hyperwin_core::hw_com_release as com_release;

    pub fn select_nvidia_adapter() -> (i32, String) {
        let mut factory: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid GUID and non-null out pointer.
        let hr = unsafe { CreateDXGIFactory1(&IID_IDXGIFACTORY1, &mut factory) };
        if hr < 0 || factory.is_null() {
            return (0, "Default Adapter".to_string());
        }
        let mut best: Option<(i32, usize, u32, String)> = None;
        unsafe {
            let f_vtbl = *(factory as *const *const *const c_void);
            // IDXGIFactory1::EnumAdapters1 = vtable slot 12
            let enum_adapters1: extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                ort_fn_ptr(*f_vtbl.add(12));
            for idx in 0..16u32 {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                if enum_adapters1(factory, idx, &mut adapter) < 0 || adapter.is_null() {
                    break;
                }
                let a_vtbl = *(adapter as *const *const *const c_void);
                // IDXGIAdapter1::GetDesc1 = vtable slot 10
                let get_desc1: extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32 =
                    ort_fn_ptr(*a_vtbl.add(10));
                let mut desc = std::mem::zeroed::<DxgiAdapterDesc1>();
                if get_desc1(adapter, &mut desc) >= 0 && (desc.flags & 2) == 0 {
                    let end = desc.description.iter().position(|&c| c == 0).unwrap_or(128);
                    let name = String::from_utf16_lossy(&desc.description[..end]);
                    // Pick highest dedicated VRAM across NVIDIA, AMD, and Intel discrete GPUs;
                    // tie-break in favor of NVIDIA (0x10DE).
                    let take = match best.as_ref() {
                        None => true,
                        Some(b) => {
                            desc.dedicated_video_memory > b.1
                                || (desc.dedicated_video_memory == b.1
                                    && desc.vendor_id == 0x10DE
                                    && b.2 != 0x10DE)
                        }
                    };
                    if take {
                        best = Some((idx as i32, desc.dedicated_video_memory, desc.vendor_id, name));
                    }
                }
                com_release(adapter);
            }
            com_release(factory);
        }
        match best {
            Some((idx, _, _, name)) => (idx, name),
            None => (0, "Default Adapter".to_string()),
        }
    }
}

pub fn hc_esr_select_dxgi_adapter() -> (i32, String) {
    #[cfg(windows)]
    {
        dxgi_sel::select_nvidia_adapter()
    }
    #[cfg(not(windows))]
    {
        (0, "Unsupported".to_string())
    }
}

// ============================================================================
// DirectML GPU ONNX Runtime C-API FFI (header-verified vtable slots v1.19.2)
// ============================================================================

#[cfg(windows)]
pub(crate) use ort_dml::load_ort_dll_cached;

#[cfg(windows)]
mod ort_dml {
    use super::*;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(lp_lib_file_name: *const u16, h_file: isize, dw_flags: u32) -> isize;
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
    }

    pub(crate) fn load_ort_dll_cached(dll_path: &Path) -> Result<isize, String> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<HashMap<PathBuf, isize>>> = OnceLock::new();
        let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&h) = guard.get(dll_path) {
            return Ok(h);
        }
        let dll_str = dll_path.to_string_lossy();
        let dll_w = to_wide(&dll_str);
        // SAFETY: Valid null-terminated wide DLL path with LOAD_WITH_ALTERED_SEARCH_PATH.
        let h_lib = unsafe { LoadLibraryExW(dll_w.as_ptr(), 0, LOAD_WITH_ALTERED_SEARCH_PATH) };
        if h_lib == 0 {
            return Err(format!("LoadLibraryExW failed for {}", dll_str));
        }
        guard.insert(dll_path.to_path_buf(), h_lib);
        Ok(h_lib)
    }

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
    const ORT_API_VERSION_14: u32 = 14;
    const ORT_LOGGING_ERROR: i32 = 3;
    const ORT_SEQUENTIAL: i32 = 0;
    const ORT_ENABLE_ALL: i32 = 99;
    const ORT_ARENA_ALLOC: i32 = 1;
    const ORT_MEM_DEFAULT: i32 = 0;
    pub const ONNX_TENSOR_FLOAT: u32 = 1;
    pub const ONNX_TENSOR_FLOAT16: u32 = 10;

    // Header-verified 0-indexed `OrtApi` vtable slots from `onnxruntime_c_api.h` v1.19.2:
    const SLOT_GET_ERROR_MESSAGE: usize = 2;
    const SLOT_CREATE_ENV: usize = 3;
    const SLOT_CREATE_SESSION: usize = 7;
    const SLOT_RUN: usize = 9;
    const SLOT_CREATE_SESSION_OPTIONS: usize = 10;
    const SLOT_SET_SESSION_EXEC_MODE: usize = 13;
    const SLOT_DISABLE_MEM_PATTERN: usize = 17;
    const SLOT_SET_GRAPH_OPT_LEVEL: usize = 23;
    const SLOT_SESSION_GET_INPUT_TYPE_INFO: usize = 33;
    const SLOT_SESSION_GET_OUTPUT_TYPE_INFO: usize = 34;
    const SLOT_SESSION_GET_INPUT_NAME: usize = 36;
    const SLOT_SESSION_GET_OUTPUT_NAME: usize = 37;
    const SLOT_CREATE_TENSOR_WITH_DATA: usize = 49;
    const SLOT_GET_TENSOR_MUTABLE_DATA: usize = 51;
    const SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO: usize = 55;
    const SLOT_GET_TENSOR_ELEMENT_TYPE: usize = 60;
    const SLOT_GET_DIMENSIONS_COUNT: usize = 61;
    const SLOT_GET_DIMENSIONS: usize = 62;
    const SLOT_GET_ELEMENT_COUNT: usize = 64;
    const SLOT_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
    const SLOT_CREATE_CPU_MEMORY_INFO: usize = 69;
    const SLOT_ALLOCATOR_FREE: usize = 76;
    const SLOT_GET_ALLOCATOR_DEFAULT: usize = 78;
    const SLOT_RELEASE_ENV: usize = 92;
    const SLOT_RELEASE_STATUS: usize = 93;
    const SLOT_RELEASE_MEMORY_INFO: usize = 94;
    const SLOT_RELEASE_SESSION: usize = 95;
    const SLOT_RELEASE_VALUE: usize = 96;
    const SLOT_RELEASE_TYPE_INFO: usize = 98;
    const SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
    const SLOT_RELEASE_SESSION_OPTIONS: usize = 100;

    #[repr(C)]
    struct OrtApiBase {
        get_api: Option<unsafe extern "system" fn(version: u32) -> *const *const c_void>,
        get_version_string: Option<unsafe extern "system" fn() -> *const c_char>,
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub struct EsrganOrtSession {
        api: *const *const c_void,
        env: *mut c_void,
        opts: *mut c_void,
        session: *mut c_void,
        mem_info: *mut c_void,
        allocator: *mut c_void,
        input_name_c: Vec<u8>,
        output_name_c: Vec<u8>,
        pub input_elem_type: u32,
        pub output_elem_type: u32,
        pub static_in_hw: Option<(usize, usize)>,
        pub adapter_id: i32,
        pub adapter_name: String,
        scratch_f32: Vec<f32>,
        scratch_f16: Vec<u16>,
    }

    // SAFETY: Session is exclusively owned (&mut self on every call) by a single inference thread.
    unsafe impl Send for EsrganOrtSession {}

    impl EsrganOrtSession {
        #[inline]
        fn slot(&self, idx: usize) -> *const c_void {
            unsafe { *self.api.add(idx) }
        }

        #[inline]
        unsafe fn ort_slot_fn<T: Copy>(ptr: *const c_void) -> T {
            debug_assert!(!ptr.is_null());
            // SAFETY: `ptr` is a header-verified non-null OrtApi v14 function slot matching `T`.
            std::mem::transmute_copy::<*const c_void, T>(&ptr)
        }

        unsafe fn take_status_err(api: *const *const c_void, status: *mut c_void, ctx: &str) -> Result<(), String> {
            if status.is_null() {
                return Ok(());
            }
            let get_msg: unsafe extern "system" fn(*const c_void) -> *const c_char =
                Self::ort_slot_fn(*api.add(SLOT_GET_ERROR_MESSAGE));
            let rel: unsafe extern "system" fn(*mut c_void) =
                Self::ort_slot_fn(*api.add(SLOT_RELEASE_STATUS));
            let ptr = get_msg(status);
            let msg = if ptr.is_null() {
                "unknown ORT error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            };
            rel(status);
            Err(format!("{}: {}", ctx, msg))
        }

        unsafe fn inspect_tensor_type_info(
            api: *const *const c_void,
            session: *mut c_void,
            get_slot: usize,
        ) -> Result<(u32, Vec<i64>), String> {
            let get_ti: unsafe extern "system" fn(*const c_void, usize, *mut *mut c_void) -> *mut c_void =
                Self::ort_slot_fn(*api.add(get_slot));
            let mut ti: *mut c_void = std::ptr::null_mut();
            Self::take_status_err(api, get_ti(session, 0, &mut ti), "GetTypeInfo")?;
            let cast_fn: unsafe extern "system" fn(*const c_void, *mut *const c_void) -> *mut c_void =
                Self::ort_slot_fn(*api.add(SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO));
            let rel_ti: unsafe extern "system" fn(*mut c_void) =
                Self::ort_slot_fn(*api.add(SLOT_RELEASE_TYPE_INFO));
            let mut tinfo: *const c_void = std::ptr::null();
            let st_cast = cast_fn(ti, &mut tinfo);
            if !st_cast.is_null() || tinfo.is_null() {
                rel_ti(ti);
                Self::take_status_err(api, st_cast, "CastTypeInfoToTensorInfo")?;
                return Err("CastTypeInfoToTensorInfo returned null".to_string());
            }
            let get_et: unsafe extern "system" fn(*const c_void, *mut u32) -> *mut c_void =
                Self::ort_slot_fn(*api.add(SLOT_GET_TENSOR_ELEMENT_TYPE));
            let get_nd: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                Self::ort_slot_fn(*api.add(SLOT_GET_DIMENSIONS_COUNT));
            let get_dims: unsafe extern "system" fn(*const c_void, *mut i64, usize) -> *mut c_void =
                Self::ort_slot_fn(*api.add(SLOT_GET_DIMENSIONS));
            let mut etype: u32 = 0;
            let mut ndims: usize = 0;
            let st1 = get_et(tinfo, &mut etype);
            if !st1.is_null() {
                rel_ti(ti);
                Self::take_status_err(api, st1, "GetTensorElementType")?;
            }
            let st2 = get_nd(tinfo, &mut ndims);
            if !st2.is_null() {
                rel_ti(ti);
                Self::take_status_err(api, st2, "GetDimensionsCount")?;
            }
            let mut dims = vec![0i64; ndims.min(8)];
            if !dims.is_empty() {
                let st3 = get_dims(tinfo, dims.as_mut_ptr(), dims.len());
                if !st3.is_null() {
                    rel_ti(ti);
                    Self::take_status_err(api, st3, "GetDimensions")?;
                }
            }
            rel_ti(ti);
            Ok((etype, dims))
        }

        pub fn open(paths: &EsrganRuntimePaths, force_fp32: bool) -> Result<Self, String> {
            let model_path = if force_fp32 {
                paths.model_fp32.as_deref().unwrap_or(&paths.preferred_model)
            } else {
                &paths.preferred_model
            };
            let model_str = model_path.to_string_lossy();
            let model_w = to_wide(&model_str);
            let (adapter_id, adapter_name) = dxgi_sel::select_nvidia_adapter();

            let h_lib = load_ort_dll_cached(&paths.ort_dml_dll)?;
            let proc_base = unsafe { GetProcAddress(h_lib, b"OrtGetApiBase\0".as_ptr()) };
            let proc_dml = unsafe {
                GetProcAddress(h_lib, b"OrtSessionOptionsAppendExecutionProvider_DML\0".as_ptr())
            };
            if proc_base.is_null() || proc_dml.is_null() {
                return Err("onnxruntime.dll missing OrtGetApiBase or DML provider export".to_string());
            }

            let init_res = (|| -> Result<Self, String> {
                let api_base: *const OrtApiBase = unsafe {
                    let f: extern "system" fn() -> *const OrtApiBase = Self::ort_slot_fn(proc_base);
                    f()
                };
                if api_base.is_null() {
                    return Err("OrtGetApiBase returned null".to_string());
                }
                let get_api = unsafe { (*api_base).get_api }.ok_or("OrtApiBase::GetApi missing")?;
                let api = unsafe { get_api(ORT_API_VERSION_14) };
                if api.is_null() {
                    return Err("OrtApi v14 unavailable".to_string());
                }

                let mut env: *mut c_void = std::ptr::null_mut();
                let mut opts: *mut c_void = std::ptr::null_mut();
                let mut session: *mut c_void = std::ptr::null_mut();
                let mut mem_info: *mut c_void = std::ptr::null_mut();
                let mut allocator: *mut c_void = std::ptr::null_mut();

                unsafe {
                    let create_env: unsafe extern "system" fn(i32, *const c_char, *mut *mut c_void) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_CREATE_ENV));
                    Self::take_status_err(
                        api,
                        create_env(ORT_LOGGING_ERROR, b"hyper_esrgan\0".as_ptr() as *const c_char, &mut env),
                        "CreateEnv",
                    )?;
                    let create_opts: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_CREATE_SESSION_OPTIONS));
                    if let Err(e) = Self::take_status_err(api, create_opts(&mut opts), "CreateSessionOptions") {
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_ENV));
                        rel_env(env);
                        return Err(e);
                    }
                    // DirectML required options: sequential execution + disabled memory pattern + full graph opts
                    let set_exec: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_SET_SESSION_EXEC_MODE));
                    let _ = Self::take_status_err(api, set_exec(opts, ORT_SEQUENTIAL), "SetSessionExecutionMode");
                    let dis_mem: unsafe extern "system" fn(*mut c_void) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_DISABLE_MEM_PATTERN));
                    let _ = Self::take_status_err(api, dis_mem(opts), "DisableMemPattern");
                    let set_opt: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_SET_GRAPH_OPT_LEVEL));
                    let _ = Self::take_status_err(api, set_opt(opts, ORT_ENABLE_ALL), "SetGraphOptLevel");

                    // Append DirectML GPU EP targeting discrete NVIDIA adapter
                    let append_dml: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                        Self::ort_slot_fn(proc_dml);
                    if let Err(e) = Self::take_status_err(api, append_dml(opts, adapter_id), "AppendExecutionProvider_DML") {
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_SESSION_OPTIONS));
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_ENV));
                        rel_opts(opts);
                        rel_env(env);
                        return Err(e);
                    }

                    let create_sess: unsafe extern "system" fn(*const c_void, *const u16, *const c_void, *mut *mut c_void) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_CREATE_SESSION));
                    if let Err(e) = Self::take_status_err(api, create_sess(env, model_w.as_ptr(), opts, &mut session), "CreateSession") {
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_SESSION_OPTIONS));
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_ENV));
                        rel_opts(opts);
                        rel_env(env);
                        return Err(e);
                    }

                    let create_mi: unsafe extern "system" fn(i32, i32, *mut *mut c_void) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_CREATE_CPU_MEMORY_INFO));
                    let get_alloc: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_GET_ALLOCATOR_DEFAULT));
                    let mut init_pre_err: Option<String> = None;
                    if let Err(e) = Self::take_status_err(api, create_mi(ORT_ARENA_ALLOC, ORT_MEM_DEFAULT, &mut mem_info), "CreateCpuMemoryInfo") {
                        init_pre_err = Some(e);
                    } else if mem_info.is_null() {
                        init_pre_err = Some("CreateCpuMemoryInfo returned null".to_string());
                    } else if let Err(e) = Self::take_status_err(api, get_alloc(&mut allocator), "GetAllocatorWithDefaultOptions") {
                        init_pre_err = Some(e);
                    } else if allocator.is_null() {
                        init_pre_err = Some("GetAllocatorWithDefaultOptions returned null".to_string());
                    }
                    if let Some(e) = init_pre_err {
                        if !mem_info.is_null() {
                            let rel_mi: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_MEMORY_INFO));
                            rel_mi(mem_info);
                        }
                        let rel_sess: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_SESSION));
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_SESSION_OPTIONS));
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_ENV));
                        rel_sess(session);
                        rel_opts(opts);
                        rel_env(env);
                        return Err(e);
                    }

                    let get_in_name: unsafe extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_SESSION_GET_INPUT_NAME));
                    let get_out_name: unsafe extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_SESSION_GET_OUTPUT_NAME));
                    let alloc_free: unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void =
                        Self::ort_slot_fn(*api.add(SLOT_ALLOCATOR_FREE));

                    let mut in_ptr: *mut c_char = std::ptr::null_mut();
                    let mut out_ptr: *mut c_char = std::ptr::null_mut();
                    let post_res = (|| -> Result<(Vec<u8>, Vec<u8>, (u32, Vec<i64>), (u32, Vec<i64>)), String> {
                        Self::take_status_err(api, get_in_name(session, 0, allocator, &mut in_ptr), "GetInputName")?;
                        Self::take_status_err(api, get_out_name(session, 0, allocator, &mut out_ptr), "GetOutputName")?;
                        if in_ptr.is_null() || out_ptr.is_null() {
                            return Err("ORT returned null input/output tensor name".to_string());
                        }
                        let mut input_name_c = CStr::from_ptr(in_ptr).to_bytes().to_vec();
                        input_name_c.push(0);
                        let mut output_name_c = CStr::from_ptr(out_ptr).to_bytes().to_vec();
                        output_name_c.push(0);
                        let _ = alloc_free(allocator, in_ptr as *mut c_void);
                        in_ptr = std::ptr::null_mut();
                        let _ = alloc_free(allocator, out_ptr as *mut c_void);
                        out_ptr = std::ptr::null_mut();
                        let in_info = Self::inspect_tensor_type_info(api, session, SLOT_SESSION_GET_INPUT_TYPE_INFO)?;
                        let out_info = Self::inspect_tensor_type_info(api, session, SLOT_SESSION_GET_OUTPUT_TYPE_INFO)?;
                        Ok((input_name_c, output_name_c, in_info, out_info))
                    })();
                    let (input_name_c, output_name_c, (in_et, in_dims), (out_et, _)) = match post_res {
                        Ok(v) => v,
                        Err(e) => {
                            if !in_ptr.is_null() { let _ = alloc_free(allocator, in_ptr as *mut c_void); }
                            if !out_ptr.is_null() { let _ = alloc_free(allocator, out_ptr as *mut c_void); }
                            if !mem_info.is_null() { let f: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_MEMORY_INFO)); f(mem_info); }
                            let rel_sess: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_SESSION));
                            let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_SESSION_OPTIONS));
                            let rel_env: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(*api.add(SLOT_RELEASE_ENV));
                            rel_sess(session);
                            rel_opts(opts);
                            rel_env(env);
                            return Err(e);
                        }
                    };
                    let static_in_hw = if in_dims.len() == 4 && in_dims[2] > 0 && in_dims[3] > 0 {
                        Some((in_dims[3] as usize, in_dims[2] as usize))
                    } else {
                        None
                    };

                    Ok(Self {
                        api,
                        env,
                        opts,
                        session,
                        mem_info,
                        allocator,
                        input_name_c,
                        output_name_c,
                        input_elem_type: in_et,
                        output_elem_type: out_et,
                        static_in_hw,
                        adapter_id,
                        adapter_name,
                        scratch_f32: Vec::new(),
                        scratch_f16: Vec::new(),
                    })
                }
            })();

            init_res
        }

        /// Runs 4x Real-ESRGAN inference on an interleaved RGB24 tile `(tw x th)` -> `(tw*4 x th*4)`.
        pub fn upscale_tile_rgb(
            &mut self,
            src_rgb: &[u8],
            tw: usize,
            th: usize,
            dst_rgb: &mut Vec<u8>,
        ) -> Result<(), String> {
            let hw = tw * th;
            if src_rgb.len() < hw * 3 {
                return Err("upscale_tile_rgb src too small".to_string());
            }
            let shape: [i64; 4] = [1, 3, th as i64, tw as i64];
            let (in_ptr, in_bytes, elem_type) = if self.input_elem_type == ONNX_TENSOR_FLOAT16 {
                let u8_f16 = esr_u8_to_f16_lut();
                self.scratch_f16.resize(hw * 3, 0);
                for y in 0..th {
                    for x in 0..tw {
                        let p = y * tw + x;
                        let o = p * 3;
                        self.scratch_f16[p] = u8_f16[src_rgb[o] as usize];
                        self.scratch_f16[hw + p] = u8_f16[src_rgb[o + 1] as usize];
                        self.scratch_f16[hw * 2 + p] = u8_f16[src_rgb[o + 2] as usize];
                    }
                }
                (
                    self.scratch_f16.as_mut_ptr() as *mut c_void,
                    self.scratch_f16.len() * 2,
                    ONNX_TENSOR_FLOAT16,
                )
            } else {
                self.scratch_f32.resize(hw * 3, 0.0);
                for y in 0..th {
                    for x in 0..tw {
                        let p = y * tw + x;
                        let o = p * 3;
                        self.scratch_f32[p] = src_rgb[o] as f32 / 255.0;
                        self.scratch_f32[hw + p] = src_rgb[o + 1] as f32 / 255.0;
                        self.scratch_f32[hw * 2 + p] = src_rgb[o + 2] as f32 / 255.0;
                    }
                }
                (
                    self.scratch_f32.as_mut_ptr() as *mut c_void,
                    self.scratch_f32.len() * 4,
                    ONNX_TENSOR_FLOAT,
                )
            };

            let (ow, oh) = (tw * ESR_SCALE, th * ESR_SCALE);
            let ohw = ow * oh;
            dst_rgb.resize(ohw * 3, 0);

            unsafe {
                let create_tensor: unsafe extern "system" fn(
                    *const c_void,
                    *mut c_void,
                    usize,
                    *const i64,
                    usize,
                    u32,
                    *mut *mut c_void,
                ) -> *mut c_void = Self::ort_slot_fn(self.slot(SLOT_CREATE_TENSOR_WITH_DATA));
                let run_fn: unsafe extern "system" fn(
                    *mut c_void,
                    *const c_void,
                    *const *const c_char,
                    *const *const c_void,
                    usize,
                    *const *const c_char,
                    usize,
                    *mut *mut c_void,
                ) -> *mut c_void = Self::ort_slot_fn(self.slot(SLOT_RUN));
                let get_data: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void =
                    Self::ort_slot_fn(self.slot(SLOT_GET_TENSOR_MUTABLE_DATA));
                let rel_val: unsafe extern "system" fn(*mut c_void) =
                    Self::ort_slot_fn(self.slot(SLOT_RELEASE_VALUE));

                let mut in_tensor: *mut c_void = std::ptr::null_mut();
                Self::take_status_err(
                    self.api,
                    create_tensor(
                        self.mem_info,
                        in_ptr,
                        in_bytes,
                        shape.as_ptr(),
                        4,
                        elem_type,
                        &mut in_tensor,
                    ),
                    "CreateTensorWithDataAsOrtValue",
                )?;

                let in_names: [*const c_char; 1] = [self.input_name_c.as_ptr() as *const c_char];
                let out_names: [*const c_char; 1] = [self.output_name_c.as_ptr() as *const c_char];
                let in_vals: [*const c_void; 1] = [in_tensor as *const c_void];
                let mut out_vals: [*mut c_void; 1] = [std::ptr::null_mut()];
                let run_st = run_fn(
                    self.session,
                    std::ptr::null(),
                    in_names.as_ptr(),
                    in_vals.as_ptr(),
                    1,
                    out_names.as_ptr(),
                    1,
                    out_vals.as_mut_ptr(),
                );
                rel_val(in_tensor);
                Self::take_status_err(self.api, run_st, "OrtRun")?;
                let out_tensor = out_vals[0];
                if out_tensor.is_null() {
                    return Err("OrtRun returned null output tensor".to_string());
                }

                let mut raw_ptr: *mut c_void = std::ptr::null_mut();
                let gd_st = get_data(out_tensor, &mut raw_ptr);
                if !gd_st.is_null() || raw_ptr.is_null() {
                    rel_val(out_tensor);
                    Self::take_status_err(self.api, gd_st, "GetTensorMutableData")?;
                    return Err("GetTensorMutableData returned null".to_string());
                }

                let get_ti_fn: unsafe extern "system" fn(*const c_void, *mut *mut c_void) -> *mut c_void =
                    Self::ort_slot_fn(self.slot(SLOT_GET_TENSOR_TYPE_AND_SHAPE));
                let get_et_fn: unsafe extern "system" fn(*const c_void, *mut u32) -> *mut c_void =
                    Self::ort_slot_fn(self.slot(SLOT_GET_TENSOR_ELEMENT_TYPE));
                let get_cnt_fn: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                    Self::ort_slot_fn(self.slot(SLOT_GET_ELEMENT_COUNT));
                let rel_ti_fn: unsafe extern "system" fn(*mut c_void) =
                    Self::ort_slot_fn(self.slot(SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO));

                let mut ti_info: *mut c_void = std::ptr::null_mut();
                let mut out_et: u32 = 0;
                let mut out_elems: usize = 0;
                let s1 = Self::take_status_err(self.api, get_ti_fn(out_tensor, &mut ti_info), "GetTensorTypeAndShape");
                let s2 = if s1.is_ok() && !ti_info.is_null() {
                    Self::take_status_err(self.api, get_et_fn(ti_info, &mut out_et), "GetTensorElementType")
                } else {
                    Ok(())
                };
                let s3 = if s1.is_ok() && s2.is_ok() && !ti_info.is_null() {
                    Self::take_status_err(self.api, get_cnt_fn(ti_info, &mut out_elems), "GetTensorShapeElementCount")
                } else {
                    Ok(())
                };
                if !ti_info.is_null() {
                    rel_ti_fn(ti_info);
                }
                if let Err(e) = s1.and(s2).and(s3) {
                    rel_val(out_tensor);
                    return Err(e);
                }
                let expected_elems = match ohw.checked_mul(3) {
                    Some(v) => v,
                    None => {
                        rel_val(out_tensor);
                        return Err("output tensor element count overflow".to_string());
                    }
                };
                let expected_et = if self.output_elem_type == ONNX_TENSOR_FLOAT16 {
                    ONNX_TENSOR_FLOAT16
                } else {
                    ONNX_TENSOR_FLOAT
                };
                if out_et != expected_et || out_elems < expected_elems {
                    rel_val(out_tensor);
                    return Err(format!(
                        "ORT output tensor mismatch: elem_type={} (expected {}), elems={} (expected >= {})",
                        out_et, expected_et, out_elems, expected_elems
                    ));
                }

                if out_et == ONNX_TENSOR_FLOAT16 {
                    let f16_u8 = esr_f16_to_u8_lut();
                    // SAFETY: `raw_ptr` is non-null from ORT `GetTensorMutableData` and validated as f16 with >= `ohw * 3` elems.
                    let s = std::slice::from_raw_parts(raw_ptr as *const u16, expected_elems);
                    for p in 0..ohw {
                        let o = p * 3;
                        dst_rgb[o] = f16_u8[s[p] as usize];
                        dst_rgb[o + 1] = f16_u8[s[ohw + p] as usize];
                        dst_rgb[o + 2] = f16_u8[s[ohw * 2 + p] as usize];
                    }
                } else {
                    // SAFETY: `raw_ptr` is non-null from ORT `GetTensorMutableData` and validated as f32 with >= `ohw * 3` elems.
                    let s = std::slice::from_raw_parts(raw_ptr as *const f32, expected_elems);
                    for p in 0..ohw {
                        let o = p * 3;
                        let r = (s[p].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let g = (s[ohw + p].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let b = (s[ohw * 2 + p].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        dst_rgb[o] = r;
                        dst_rgb[o + 1] = g;
                        dst_rgb[o + 2] = b;
                    }
                }
                rel_val(out_tensor);
            }
            Ok(())
        }
    }

    impl Drop for EsrganOrtSession {
        fn drop(&mut self) {
            unsafe {
                if !self.mem_info.is_null() {
                    let f: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(self.slot(SLOT_RELEASE_MEMORY_INFO));
                    f(self.mem_info);
                }
                if !self.session.is_null() {
                    let f: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(self.slot(SLOT_RELEASE_SESSION));
                    f(self.session);
                }
                if !self.opts.is_null() {
                    let f: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(self.slot(SLOT_RELEASE_SESSION_OPTIONS));
                    f(self.opts);
                }
                if !self.env.is_null() {
                    let f: unsafe extern "system" fn(*mut c_void) = Self::ort_slot_fn(self.slot(SLOT_RELEASE_ENV));
                    f(self.env);
                }
                let _ = self.allocator;
            }
        }
    }
}

// ============================================================================
// HyperSAT Seamless Tile Planner
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EsrganTileSpec {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
    pub core_x0: usize,
    pub core_y0: usize,
    pub core_w: usize,
    pub core_h: usize,
}

#[derive(Clone, Debug)]
pub struct EsrganTilePlan {
    pub tile_w: usize,
    pub tile_h: usize,
    pub pad: usize,
    pub single_pass: bool,
    pub tiles: Vec<EsrganTileSpec>,
    pub free_vram_mb: u64,
    pub sat_mode_name: &'static str,
}

/// Uses `HyperSAT` (`CdclSolver`) + `probe_lm4_gpu_status()` to pick the largest VRAM-safe
/// seamless tile layout (single-pass for `<= 640x384` when `>= 1800 MB` VRAM is free).
pub fn hc_esr_plan_tiles_hypersat(
    sw: usize,
    sh: usize,
    static_in_hw: Option<(usize, usize)>,
) -> EsrganTilePlan {
    let free_vram_mb = probe_lm4_gpu_status().free_vram_mb;
    let (tw, th, pad, single_pass, sat_name) = if let Some((fw, fh)) = static_in_hw {
        let p = ESR_TILE_PAD.min(fw / 4).min(fh / 4);
        (fw, fh, p, sw <= fw && sh <= fh, "STATIC-FIXED")
    } else {
        // Vars: 1=single_pass, 2=tile_512x384, 3=tile_384x256, 4=tile_256x256
        // Exactly-one / at-least-one clause + VRAM feasibility unit clauses.
        let can_single = sw <= 640 && sh <= 384 && free_vram_mb >= 1800;
        let can_512 = free_vram_mb >= 1400;
        let can_384 = free_vram_mb >= 900;
        let clauses = vec![
            vec![enc_lit(1), enc_lit(2), enc_lit(3), enc_lit(4)],
            vec![enc_lit(-1), enc_lit(-2)],
            vec![enc_lit(-1), enc_lit(-3)],
            vec![enc_lit(-2), enc_lit(-3)],
        ];
        let active = vec![true; 4];
        let mut solver = CdclSolver::new(4, &clauses, &active);
        let candidates: [(i32, usize, usize, usize, bool, &'static str); 4] = [
            (1, sw, sh, 0, true, "SINGLE-PASS"),
            (2, 512, 384, ESR_TILE_PAD, false, "TILE-512x384"),
            (3, 384, 256, ESR_TILE_PAD, false, "TILE-384x256"),
            (4, 256, 256, ESR_TILE_PAD, false, "TILE-256x256"),
        ];
        let mut picked = candidates[3];
        for cand in candidates {
            let feasible = match cand.0 {
                1 => can_single,
                2 => can_512,
                3 => can_384,
                _ => true,
            };
            if !feasible {
                continue;
            }
            let q = solver.solve_with_assumptions(&[cand.0], 32);
            if q.verdict == "SAT" {
                picked = cand;
                break;
            }
        }
        (picked.1, picked.2, picked.3, picked.4, picked.5)
    };

    if single_pass && sw == tw && sh == th {
        return EsrganTilePlan {
            tile_w: sw,
            tile_h: sh,
            pad: 0,
            single_pass: true,
            tiles: vec![EsrganTileSpec {
                x0: 0, y0: 0, w: sw, h: sh,
                core_x0: 0, core_y0: 0, core_w: sw, core_h: sh,
            }],
            free_vram_mb,
            sat_mode_name: sat_name,
        };
    }

    let eff_w = tw.min(sw).max(16);
    let eff_h = th.min(sh).max(16);
    let p = pad.min(eff_w / 4).min(eff_h / 4);
    let step_x = eff_w.saturating_sub(2 * p).max(16);
    let step_y = eff_h.saturating_sub(2 * p).max(16);
    let mut tiles = Vec::new();

    let mut cy = 0usize;
    while cy < sh {
        let ch = step_y.min(sh - cy);
        let y0 = cy.saturating_sub(p);
        let th_cur = (eff_h.min(sh - y0)).max(ch);
        let y0 = (y0 + th_cur).min(sh).saturating_sub(th_cur);
        let mut cx = 0usize;
        while cx < sw {
            let cw = step_x.min(sw - cx);
            let x0 = cx.saturating_sub(p);
            let tw_cur = (eff_w.min(sw - x0)).max(cw);
            let x0 = (x0 + tw_cur).min(sw).saturating_sub(tw_cur);
            tiles.push(EsrganTileSpec {
                x0, y0, w: tw_cur, h: th_cur,
                core_x0: cx, core_y0: cy, core_w: cw, core_h: ch,
            });
            cx += cw;
        }
        cy += ch;
    }

    EsrganTilePlan {
        tile_w: eff_w,
        tile_h: eff_h,
        pad: p,
        single_pass: tiles.len() == 1,
        tiles,
        free_vram_mb,
        sat_mode_name: sat_name,
    }
}

// ============================================================================
// BalTrit64 Static-Tile Cache Signature + asinh Color/Exposure Lock
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
pub struct EsrganColorLock {
    pub gain_rgb: [f32; 3],
    pub contrast_rgb: [f32; 3],
    pub mean_rgb: [f32; 3],
}

impl EsrganColorLock {
    pub fn identity() -> Self {
        Self { gain_rgb: [1.0, 1.0, 1.0], contrast_rgb: [1.0, 1.0, 1.0], mean_rgb: [0.5, 0.5, 0.5] }
    }
}

fn tile_luma_mad_and_sig(prev: &[u8], cur: &[u8], w: usize, h: usize) -> (f32, BalTrit64) {
    let mut sum_diff = 0.0f64;
    let mut cnt = 0u64;
    // 8x8 grid sample for 64-lane BalTrit64 signature
    let mut grid = [0.0f32; 64];
    let mut gsum = 0.0f32;
    for gy in 0..8usize {
        let sy = (gy * h + h / 2) / 8;
        for gx in 0..8usize {
            let sx = (gx * w + w / 2) / 8;
            let o = (sy.min(h - 1) * w + sx.min(w - 1)) * 3;
            let lc = 0.2126 * cur[o] as f32 + 0.7152 * cur[o + 1] as f32 + 0.0722 * cur[o + 2] as f32;
            grid[gy * 8 + gx] = lc;
            gsum += lc;
            if prev.len() >= cur.len() {
                let lp = 0.2126 * prev[o] as f32 + 0.7152 * prev[o + 1] as f32 + 0.0722 * prev[o + 2] as f32;
                sum_diff += (lc - lp).abs() as f64;
                cnt += 1;
            }
        }
    }
    let mean = gsum / 64.0;
    let mut pos = 0u64;
    let mut neg = 0u64;
    for (i, &v) in grid.iter().enumerate() {
        let d = v - mean;
        if d > 4.0 {
            pos |= 1u64 << i;
        } else if d < -4.0 {
            neg |= 1u64 << i;
        }
    }
    let mad = if cnt > 0 { (sum_diff / cnt as f64) as f32 } else { 255.0 };
    (mad, BalTrit64 { pos, neg })
}

#[inline]
fn baltrit_hamming(a: BalTrit64, b: BalTrit64) -> u32 {
    ((a.pos ^ b.pos) | (a.neg ^ b.neg)).count_ones()
}

/// Computes an `asinh`-damped RGB color/exposure lock matching 4x ESRGAN output stats back to source.
pub fn hc_esr_compute_color_lock(
    src_rgb: &[u8],
    sw: usize,
    sh: usize,
    esr_rgb: &[u8],
    ew: usize,
    eh: usize,
) -> EsrganColorLock {
    if sw == 0 || sh == 0 || ew == 0 || eh == 0 {
        return EsrganColorLock::identity();
    }
    let step_x = (sw / 32).max(1);
    let step_y = (sh / 24).max(1);
    let (mut s_sum, mut s_sq, mut e_sum, mut e_sq) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
    let mut n = 0.0f64;
    let mut y = 0usize;
    while y < sh {
        let ey = (y * eh / sh).min(eh - 1);
        let mut x = 0usize;
        while x < sw {
            let ex = (x * ew / sw).min(ew - 1);
            let so = (y * sw + x) * 3;
            let eo = (ey * ew + ex) * 3;
            for c in 0..3 {
                let sv = src_rgb[so + c] as f64 / 255.0;
                let ev = esr_rgb[eo + c] as f64 / 255.0;
                s_sum[c] += sv;
                s_sq[c] += sv * sv;
                e_sum[c] += ev;
                e_sq[c] += ev * ev;
            }
            n += 1.0;
            x += step_x;
        }
        y += step_y;
    }
    if n < 1.0 {
        return EsrganColorLock::identity();
    }
    let mut lock = EsrganColorLock::identity();
    for c in 0..3 {
        let sm = s_sum[c] / n;
        let em = e_sum[c] / n;
        let sv = (s_sq[c] / n - sm * sm).max(1.0e-5).sqrt();
        let ev = (e_sq[c] / n - em * em).max(1.0e-5).sqrt();
        // Smooth asinh-bounded gain/contrast correction to prevent hue drift & flicker
        let raw_g = ((sm + 0.02) / (em + 0.02) - 1.0) as f32;
        let raw_c = (sv / ev - 1.0) as f32;
        lock.gain_rgb[c] = (1.0 + 0.14 * (raw_g * 3.0).asinh()).clamp(0.90, 1.12);
        lock.contrast_rgb[c] = (1.0 + 0.08 * (raw_c * 3.0).asinh()).clamp(0.92, 1.08);
        lock.mean_rgb[c] = em.clamp(0.0, 1.0) as f32;
    }
    lock
}

// ============================================================================
// SWAR21 Pareto Auto-Selector
// ============================================================================

/// Selects whether Real-ESRGAN DirectML GPU should auto-activate for the given clip.
/// Auto-enables for SDR clips with `sw <= 1280 && sh <= 720` when DirectML runtime & models exist.
pub fn hc_esr_pareto_should_enable(
    sw: usize,
    sh: usize,
    src_is_hdr: bool,
    runtime_ready: bool,
) -> bool {
    if !runtime_ready || src_is_hdr || sw > 1280 || sh > 720 {
        return false;
    }
    // Candidate 0 = AnalyticCUDA (fast, lower fine texture on <=720p SDR)
    // Candidate 1 = RealEsrganGpu (much higher perceptual detail on <=720p SDR)
    let p_cuda = swar21_pack_objectives(0.55, 0.98, 0.95);
    let p_esr = swar21_pack_objectives(0.96, 0.62, 0.72);
    let nd = swar21_pareto_nondominated(&[p_cuda, p_esr]);
    nd.get(1).copied().unwrap_or(false)
}

// ============================================================================
// Stateful Real-ESRGAN Frame Engine (Tile Stitching + BalTrit64 Cache)
// ============================================================================

struct TileCacheEntry {
    sig: BalTrit64,
    src_tile: Vec<u8>,
    out_tile: Vec<u8>,
}

pub struct EsrganFrameEngine {
    #[cfg(windows)]
    session: ort_dml::EsrganOrtSession,
    pub plan: EsrganTilePlan,
    pub model_is_fp16: bool,
    pub adapter_id: i32,
    pub adapter_name: String,
    tile_caches: Vec<Option<TileCacheEntry>>,
    tile_in_buf: Vec<u8>,
    tile_out_buf: Vec<u8>,
    accum_rgb: Vec<f32>,
    accum_w: Vec<f32>,
    pub tiles_total: u64,
    pub tiles_skipped: u64,
}

impl EsrganFrameEngine {
    #[cfg(windows)]
    pub fn try_init(sw: usize, sh: usize) -> Result<Self, String> {
        Self::try_init_esrgan_engine(sw, sh)
    }

    #[cfg(windows)]
    fn try_init_esrgan_engine(sw: usize, sh: usize) -> Result<Self, String> {
        let paths = hc_esr_discover_runtime()
            .ok_or_else(|| "DirectML ONNX Runtime or Real-ESRGAN models missing under %LOCALAPPDATA%\\Programs\\HyperVideo".to_string())?;
        let (session, model_is_fp16) = match ort_dml::EsrganOrtSession::open(&paths, false) {
            Ok(s) => (s, paths.use_fp16_model),
            Err(e_fp16) => {
                if paths.model_fp32.is_some() && paths.use_fp16_model {
                    let s = ort_dml::EsrganOrtSession::open(&paths, true)
                        .map_err(|e_fp32| format!("DML FP16 ({}) & FP32 ({}) failed", e_fp16, e_fp32))?;
                    (s, false)
                } else {
                    return Err(e_fp16);
                }
            }
        };
        let plan = hc_esr_plan_tiles_hypersat(sw, sh, session.static_in_hw);
        let tile_count = plan.tiles.len();
        let adapter_id = session.adapter_id;
        let adapter_name = session.adapter_name.clone();
        let mut tile_caches = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            tile_caches.push(None);
        }
        Ok(Self {
            session,
            plan,
            model_is_fp16,
            adapter_id,
            adapter_name,
            tile_caches,
            tile_in_buf: Vec::new(),
            tile_out_buf: Vec::new(),
            accum_rgb: Vec::new(),
            accum_w: Vec::new(),
            tiles_total: 0,
            tiles_skipped: 0,
        })
    }

    #[cfg(not(windows))]
    pub fn try_init(_sw: usize, _sh: usize) -> Result<Self, String> {
        Err("Real-ESRGAN DirectML requires Windows".to_string())
    }

    pub fn skip_ratio(&self) -> f32 {
        if self.tiles_total == 0 { 0.0 } else { self.tiles_skipped as f32 / self.tiles_total as f32 }
    }

    pub fn reset_cache(&mut self) {
        for c in &mut self.tile_caches {
            *c = None;
        }
    }

    /// Upscales one RGB24 frame `(sw x sh)` -> 4x RGB24 `(sw*4 x sh*4)` with `HyperSAT`
    /// cosine-feathered tile blending and `BalTrit64` static-tile cache reuse.
    #[cfg(windows)]
    pub fn upscale_frame_4x(
        &mut self,
        src_rgb: &[u8],
        sw: usize,
        sh: usize,
        scene_cut: bool,
        dst_rgb: &mut Vec<u8>,
    ) -> Result<EsrganColorLock, String> {
        if scene_cut {
            self.reset_cache();
        }
        let (ew, eh) = (sw * ESR_SCALE, sh * ESR_SCALE);
        dst_rgb.resize(ew * eh * 3, 0);

        if self.plan.tiles.len() == 1 && self.plan.tiles[0].w == sw && self.plan.tiles[0].h == sh {
            self.tiles_total += 1;
            let (mad, sig) = if let Some(ref entry) = self.tile_caches[0] {
                tile_luma_mad_and_sig(&entry.src_tile, src_rgb, sw, sh)
            } else {
                tile_luma_mad_and_sig(&[], src_rgb, sw, sh)
            };
            let hit = self.tile_caches[0]
                .as_ref()
                .map(|e| mad < 1.2 && baltrit_hamming(e.sig, sig) <= 2)
                .unwrap_or(false);
            if hit {
                if let Some(ref e) = self.tile_caches[0] {
                    dst_rgb.copy_from_slice(&e.out_tile);
                    self.tiles_skipped += 1;
                    return Ok(hc_esr_compute_color_lock(src_rgb, sw, sh, dst_rgb, ew, eh));
                }
            }
            self.session.upscale_tile_rgb(src_rgb, sw, sh, &mut self.tile_out_buf)?;
            dst_rgb.copy_from_slice(&self.tile_out_buf);
            self.tile_caches[0] = Some(TileCacheEntry {
                sig,
                src_tile: src_rgb[..sw * sh * 3].to_vec(),
                out_tile: self.tile_out_buf.clone(),
            });
            return Ok(hc_esr_compute_color_lock(src_rgb, sw, sh, dst_rgb, ew, eh));
        }

        // Multi-tile raised-cosine Hann overlap blending
        self.accum_rgb.clear();
        self.accum_rgb.resize(ew * eh * 3, 0.0);
        self.accum_w.clear();
        self.accum_w.resize(ew * eh, 0.0);
        let pad_out = (self.plan.pad * ESR_SCALE).max(1);

        let tiles = self.plan.tiles.clone();
        for (ti, t) in tiles.iter().enumerate() {
            self.tiles_total += 1;
            self.tile_in_buf.resize(t.w * t.h * 3, 0);
            for row in 0..t.h {
                let s_off = ((t.y0 + row) * sw + t.x0) * 3;
                let d_off = row * t.w * 3;
                self.tile_in_buf[d_off..d_off + t.w * 3]
                    .copy_from_slice(&src_rgb[s_off..s_off + t.w * 3]);
            }
            let (mad, sig) = if let Some(ref entry) = self.tile_caches[ti] {
                tile_luma_mad_and_sig(&entry.src_tile, &self.tile_in_buf, t.w, t.h)
            } else {
                tile_luma_mad_and_sig(&[], &self.tile_in_buf, t.w, t.h)
            };
            let hit = self.tile_caches[ti]
                .as_ref()
                .map(|e| mad < 1.2 && baltrit_hamming(e.sig, sig) <= 2)
                .unwrap_or(false);
            if hit {
                if let Some(ref e) = self.tile_caches[ti] {
                    self.tile_out_buf.resize(e.out_tile.len(), 0);
                    self.tile_out_buf.copy_from_slice(&e.out_tile);
                    self.tiles_skipped += 1;
                }
            } else {
                self.session.upscale_tile_rgb(&self.tile_in_buf, t.w, t.h, &mut self.tile_out_buf)?;
                self.tile_caches[ti] = Some(TileCacheEntry {
                    sig,
                    src_tile: self.tile_in_buf.clone(),
                    out_tile: self.tile_out_buf.clone(),
                });
            }

            let (otw, oth) = (t.w * ESR_SCALE, t.h * ESR_SCALE);
            let (ox0, oy0) = (t.x0 * ESR_SCALE, t.y0 * ESR_SCALE);
            let feather_l = t.x0 > 0;
            let feather_r = t.x0 + t.w < sw;
            let feather_t = t.y0 > 0;
            let feather_b = t.y0 + t.h < sh;

            for ry in 0..oth {
                let mut wy = 1.0f32;
                if feather_t && ry < pad_out {
                    let u = (ry as f32 + 0.5) / pad_out as f32;
                    wy = wy.min(0.5 - 0.5 * (u * std::f32::consts::PI).cos());
                }
                if feather_b && ry + pad_out >= oth {
                    let u = ((oth - 1 - ry) as f32 + 0.5) / pad_out as f32;
                    wy = wy.min(0.5 - 0.5 * (u * std::f32::consts::PI).cos());
                }
                let wy = wy.max(1.0e-4);
                let gy = oy0 + ry;
                for rx in 0..otw {
                    let mut wx = 1.0f32;
                    if feather_l && rx < pad_out {
                        let u = (rx as f32 + 0.5) / pad_out as f32;
                        wx = wx.min(0.5 - 0.5 * (u * std::f32::consts::PI).cos());
                    }
                    if feather_r && rx + pad_out >= otw {
                        let u = ((otw - 1 - rx) as f32 + 0.5) / pad_out as f32;
                        wx = wx.min(0.5 - 0.5 * (u * std::f32::consts::PI).cos());
                    }
                    let w = (wx * wy).max(1.0e-4);
                    let gp = gy * ew + (ox0 + rx);
                    let sp = (ry * otw + rx) * 3;
                    let dp = gp * 3;
                    self.accum_rgb[dp] += self.tile_out_buf[sp] as f32 * w;
                    self.accum_rgb[dp + 1] += self.tile_out_buf[sp + 1] as f32 * w;
                    self.accum_rgb[dp + 2] += self.tile_out_buf[sp + 2] as f32 * w;
                    self.accum_w[gp] += w;
                }
            }
        }

        for p in 0..(ew * eh) {
            let iw = 1.0 / self.accum_w[p].max(1.0e-6);
            let o = p * 3;
            dst_rgb[o] = (self.accum_rgb[o] * iw + 0.5).clamp(0.0, 255.0) as u8;
            dst_rgb[o + 1] = (self.accum_rgb[o + 1] * iw + 0.5).clamp(0.0, 255.0) as u8;
            dst_rgb[o + 2] = (self.accum_rgb[o + 2] * iw + 0.5).clamp(0.0, 255.0) as u8;
        }
        Ok(hc_esr_compute_color_lock(src_rgb, sw, sh, dst_rgb, ew, eh))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn esrgan_f16_roundtrip_and_tile_planner() {
        for &v in &[0.0f32, 0.25, 0.5, 0.75, 1.0, 0.00392, 0.996] {
            let rt = f16_bits_to_f32(f32_to_f16_bits(v));
            assert!((rt - v).abs() < 0.002, "f16 roundtrip {} -> {}", v, rt);
        }
        let p_small = hc_esr_plan_tiles_hypersat(640, 360, None);
        assert!(!p_small.tiles.is_empty());
        let p_1080 = hc_esr_plan_tiles_hypersat(1920, 1080, None);
        assert!(p_1080.tiles.len() >= 4, "expected tiled 1080p plan, got {}", p_1080.tiles.len());
        assert!(hc_esr_pareto_should_enable(640, 360, false, true));
        assert!(!hc_esr_pareto_should_enable(1920, 1080, false, true));
        assert!(!hc_esr_pareto_should_enable(640, 360, true, true));
        assert!(!hc_esr_pareto_should_enable(640, 360, false, false));
        println!(
            "ESRGAN_PLAN|640x360={} ({} tiles, free={}MB)|1920x1080={} ({} tiles)",
            p_small.sat_mode_name, p_small.tiles.len(), p_small.free_vram_mb,
            p_1080.sat_mode_name, p_1080.tiles.len()
        );
    }

    #[test]
    fn esrgan_live_directml_inference_and_baltrit_skip() {
        if !hc_esr_runtime_ready() {
            println!("ESRGAN_SKIP: runtime not installed");
            return;
        }
        let (sw, sh) = (320usize, 180usize);
        let mut eng = EsrganFrameEngine::try_init(sw, sh).expect("init EsrganFrameEngine DML");
        let mut src = vec![0u8; sw * sh * 3];
        for y in 0..sh {
            for x in 0..sw {
                let o = (y * sw + x) * 3;
                src[o] = ((x * 255) / sw) as u8;
                src[o + 1] = ((y * 255) / sh) as u8;
                src[o + 2] = if (x / 16 + y / 16) % 2 == 0 { 220 } else { 40 };
            }
        }
        let mut out = Vec::new();
        // Warmup run (builds DirectML metacommands)
        let lock0 = eng.upscale_frame_4x(&src, sw, sh, true, &mut out).expect("warmup esrgan");
        assert_eq!(out.len(), sw * 4 * sh * 4 * 3);
        let t0 = Instant::now();
        let _ = eng.upscale_frame_4x(&src, sw, sh, true, &mut out).expect("timed esrgan");
        let ms_infer = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let _ = eng.upscale_frame_4x(&src, sw, sh, false, &mut out).expect("cached skip esrgan");
        let ms_skip = t1.elapsed().as_secs_f64() * 1000.0;
        assert!(eng.tiles_skipped >= 1, "expected BalTrit64 static-tile cache hit");
        println!(
            "ESRGAN_DML_LIVE|adapter=[{}] {}|fp16={}|mode={}|infer={:.1}ms ({:.1}fps)|skip={:.2}ms|gain={:.3},{:.3},{:.3}",
            eng.adapter_id, eng.adapter_name, eng.model_is_fp16, eng.plan.sat_mode_name,
            ms_infer, 1000.0 / ms_infer.max(0.1), ms_skip,
            lock0.gain_rgb[0], lock0.gain_rgb[1], lock0.gain_rgb[2]
        );
    }
}
