//! HyperCutout Matte — 3-Tier Non-Blue-Screen Matting, Optional Depth-Anything-V2 3-Layer
//! Splitting, Tile-Culled Full-Resolution Fast Guided Filter, and 4D Glome `S^3` Temporal Lock.
//!
//! Tiers:
//! 1. **RVM DirectML/CPU** (`rvm_mobilenetv3_fp16.onnx` via zero-crate OrtApi v14 C-API)
//! 2. **Clean-Plate `S^3` Glome + Shadow-Invariant Chromaticity** (1-sec empty-room plate)
//! 3. **Pure-GPU / Zero-ML Adaptive Fallback** (border background model + UltraFace/saliency + skin + motion)
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `cycles = 0`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};

use stackc::altbt_swar::BalTrit64;
use stackc::deep_lm4_cuda::probe_lm4_gpu_status;
use stackc::hf_hypertsr_v2::lift_rgb_to_s3;
use stackc::hf_vision::detect_dual_pole_saliency;

use crate::hyper_conv_esrgan::hc_esr_select_dxgi_adapter;
use crate::hyper_cutout_core::{compute_active_boundary_tile_mask, CutoutManualMask, CutoutMatteMode};

/// Discovered optional ONNX runtime DLL & models for `hyper_cutout`.
#[derive(Clone, Debug, Default)]
pub struct CutoutModelPaths {
    pub ort_dll: Option<PathBuf>,
    pub is_dml_dll: bool,
    pub ultraface_onnx: Option<PathBuf>,
    pub rvm_onnx: Option<PathBuf>,
    pub depth_onnx: Option<PathBuf>,
}

fn find_first_existing(cands: &[PathBuf]) -> Option<PathBuf> {
    cands.iter().find(|p| p.is_file()).cloned()
}

/// Searches `%LOCALAPPDATA%\Programs\HyperCutout` and `%LOCALAPPDATA%\Programs\HyperVideo`
/// (reusing existing DirectML `onnxruntime.dll` and `version-RFB-320.onnx` if already installed).
pub fn discover_cutout_models() -> CutoutModelPaths {
    let mut out = CutoutModelPaths::default();
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    let hc_base = local.as_ref().map(|p| p.join("Programs").join("HyperCutout"));
    let hv_base = local.as_ref().map(|p| p.join("Programs").join("HyperVideo"));

    let mut dml_cands = Vec::new();
    let mut cpu_cands = Vec::new();
    let mut uf_cands = Vec::new();
    let mut rvm_cands = Vec::new();
    let mut depth_cands = Vec::new();

    if let Some(ed) = exe_dir.as_ref() {
        dml_cands.push(ed.join("bin").join("ort_dml").join("onnxruntime.dll"));
        dml_cands.push(ed.join("onnxruntime.dll"));
        cpu_cands.push(ed.join("bin").join("onnxruntime.dll"));
        uf_cands.push(ed.join("models").join("version-RFB-320.onnx"));
        rvm_cands.push(ed.join("models").join("rvm_mobilenetv3_fp16.onnx"));
        rvm_cands.push(ed.join("models").join("rvm_mobilenetv3_fp32.onnx"));
        depth_cands.push(ed.join("models").join("depth_anything_v2_vits.onnx"));
        depth_cands.push(ed.join("models").join("depth_anything_v2_vits_fp16.onnx"));
    }
    if let Some(hb) = hc_base.as_ref() {
        dml_cands.push(hb.join("bin").join("ort_dml").join("onnxruntime.dll"));
        cpu_cands.push(hb.join("bin").join("onnxruntime.dll"));
        uf_cands.push(hb.join("models").join("version-RFB-320.onnx"));
        rvm_cands.push(hb.join("models").join("rvm_mobilenetv3_fp16.onnx"));
        rvm_cands.push(hb.join("models").join("rvm_mobilenetv3_fp32.onnx"));
        depth_cands.push(hb.join("models").join("depth_anything_v2_vits.onnx"));
        depth_cands.push(hb.join("models").join("depth_anything_v2_vits_fp16.onnx"));
    }
    if let Some(vb) = hv_base.as_ref() {
        dml_cands.push(vb.join("bin").join("ort_dml").join("onnxruntime.dll"));
        cpu_cands.push(vb.join("bin").join("piper").join("onnxruntime.dll"));
        uf_cands.push(vb.join("models").join("lipsync").join("version-RFB-320.onnx"));
        rvm_cands.push(vb.join("models").join("matting").join("rvm_mobilenetv3_fp16.onnx"));
        rvm_cands.push(vb.join("models").join("matting").join("rvm_mobilenetv3_fp32.onnx"));
        depth_cands.push(vb.join("models").join("depth").join("depth_anything_v2_vits.onnx"));
    }

    if let Some(p) = find_first_existing(&dml_cands) {
        out.ort_dll = Some(p);
        out.is_dml_dll = true;
    } else if let Some(p) = find_first_existing(&cpu_cands) {
        out.ort_dll = Some(p);
        out.is_dml_dll = false;
    }
    out.ultraface_onnx = find_first_existing(&uf_cands);
    out.rvm_onnx = find_first_existing(&rvm_cands);
    out.depth_onnx = find_first_existing(&depth_cands);
    out
}

// ============================================================================
// Zero-Crate DirectML-First / CPU-Fallback ORT v14 Multi-Tensor Session
// ============================================================================

#[cfg(windows)]
mod ort_cutout {
    use super::*;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
    }

    use crate::hyper_conv_esrgan::load_ort_dll_cached as load_ort_library_cached;

    const ORT_API_VERSION_14: u32 = 14;
    const ORT_LOGGING_ERROR: i32 = 3;
    const ORT_SEQUENTIAL: i32 = 0;
    const ORT_ENABLE_ALL: i32 = 99;
    const ORT_ARENA_ALLOC: i32 = 1;
    const ORT_MEM_DEFAULT: i32 = 0;
    const ONNX_TENSOR_FLOAT: u32 = 1;
    const ONNX_TENSOR_FLOAT16: u32 = 10;

    const SLOT_GET_ERROR_MESSAGE: usize = 2;
    const SLOT_CREATE_ENV: usize = 3;
    const SLOT_CREATE_SESSION: usize = 7;
    const SLOT_RUN: usize = 9;
    const SLOT_CREATE_SESSION_OPTIONS: usize = 10;
    const SLOT_SET_SESSION_EXEC_MODE: usize = 13;
    const SLOT_DISABLE_MEM_PATTERN: usize = 17;
    const SLOT_SET_GRAPH_OPT_LEVEL: usize = 23;
    const SLOT_SET_INTRA_OP_THREADS: usize = 24;
    const SLOT_SESSION_GET_INPUT_COUNT: usize = 30;
    const SLOT_SESSION_GET_OUTPUT_COUNT: usize = 31;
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

    pub struct TensorOut {
        pub shape: Vec<i64>,
        pub data: Vec<f32>,
    }

    pub struct CutoutOrtSession {
        h_lib: isize,
        api: *const *const c_void,
        env: *mut c_void,
        opts: *mut c_void,
        session: *mut c_void,
        mem_info: *mut c_void,
        allocator: *mut c_void,
        pub input_names: Vec<String>,
        pub output_names: Vec<String>,
        pub input_elem_types: Vec<u32>,
        pub output_elem_types: Vec<u32>,
        pub using_dml: bool,
    }

    unsafe impl Send for CutoutOrtSession {}

    impl CutoutOrtSession {
        #[inline]
        unsafe fn fn_at<T: Copy>(api: *const *const c_void, slot: usize) -> T {
            let p = *api.add(slot);
            // SAFETY: Caller passes header-verified OrtApi v14 slot matching signature `T`.
            std::mem::transmute_copy::<*const c_void, T>(&p)
        }

        unsafe fn check_status(api: *const *const c_void, st: *mut c_void, ctx: &str) -> Result<(), String> {
            if st.is_null() {
                return Ok(());
            }
            let get_msg: unsafe extern "system" fn(*const c_void) -> *const c_char =
                Self::fn_at(api, SLOT_GET_ERROR_MESSAGE);
            let rel: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_STATUS);
            let ptr = get_msg(st);
            let msg = if ptr.is_null() {
                "unknown ORT error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            };
            rel(st);
            Err(format!("ORT {} failed: {}", ctx, msg))
        }

        fn open_with_ep(dll_path: &Path, model_path: &Path, try_dml: bool, adapter_id: i32) -> Result<Self, String> {
            let h_lib = load_ort_library_cached(dll_path)?;
            let proc_base = unsafe { GetProcAddress(h_lib, b"OrtGetApiBase\0".as_ptr()) };
            if proc_base.is_null() {
                return Err("OrtGetApiBase missing".to_string());
            }
            let proc_dml = if try_dml {
                let p = unsafe { GetProcAddress(h_lib, b"OrtSessionOptionsAppendExecutionProvider_DML\0".as_ptr()) };
                if p.is_null() { None } else { Some(p) }
            } else {
                None
            };

            let res = (|| -> Result<Self, String> {
                let api = unsafe {
                    // SAFETY: proc_base is a non-null export matching OrtGetApiBase ABI.
                    let get_base: extern "system" fn() -> *const OrtApiBase = std::mem::transmute_copy(&proc_base);
                    let base = get_base();
                    if base.is_null() {
                        return Err("OrtGetApiBase returned null".to_string());
                    }
                    let f = (*base).get_api.ok_or_else(|| "GetApi null".to_string())?;
                    let a = f(ORT_API_VERSION_14);
                    if a.is_null() {
                        return Err("GetApi(14) returned null".to_string());
                    }
                    a
                };

                let mut env: *mut c_void = std::ptr::null_mut();
                let mut opts: *mut c_void = std::ptr::null_mut();
                let mut session: *mut c_void = std::ptr::null_mut();
                let mut mem_info: *mut c_void = std::ptr::null_mut();
                let mut allocator: *mut c_void = std::ptr::null_mut();
                let mut using_dml = false;

                unsafe {
                    let create_env: unsafe extern "system" fn(i32, *const c_char, *mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_CREATE_ENV);
                    Self::check_status(
                        api,
                        create_env(ORT_LOGGING_ERROR, b"hyper_cutout\0".as_ptr() as *const c_char, &mut env),
                        "CreateEnv",
                    )?;
                    let create_opts: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_CREATE_SESSION_OPTIONS);
                    if let Err(e) = Self::check_status(api, create_opts(&mut opts), "CreateSessionOptions") {
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_ENV);
                        rel_env(env);
                        return Err(e);
                    }
                    let set_opt: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                        Self::fn_at(api, SLOT_SET_GRAPH_OPT_LEVEL);
                    let _ = Self::check_status(api, set_opt(opts, ORT_ENABLE_ALL), "SetGraphOptLevel");

                    if let Some(dml_sym) = proc_dml {
                        let set_exec: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                            Self::fn_at(api, SLOT_SET_SESSION_EXEC_MODE);
                        let dis_mem: unsafe extern "system" fn(*mut c_void) -> *mut c_void =
                            Self::fn_at(api, SLOT_DISABLE_MEM_PATTERN);
                        let _ = Self::check_status(api, set_exec(opts, ORT_SEQUENTIAL), "SetExecMode");
                        let _ = Self::check_status(api, dis_mem(opts), "DisableMemPattern");
                        let append_dml: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                            // SAFETY: dml_sym is non-null GetProcAddress matching extern "system" ABI.
                            std::mem::transmute_copy(&dml_sym);
                        if Self::check_status(api, append_dml(opts, adapter_id), "AppendDML").is_ok() {
                            using_dml = true;
                        }
                    }
                    if !using_dml {
                        let set_thr: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                            Self::fn_at(api, SLOT_SET_INTRA_OP_THREADS);
                        let thr = crate::hyper_cutout_core::hc_worker_threads().clamp(2, 8) as i32;
                        let _ = Self::check_status(api, set_thr(opts, thr), "SetIntraOpNumThreads");
                    }

                    let model_w = to_wide(&model_path.to_string_lossy());
                    let create_sess: unsafe extern "system" fn(*const c_void, *const u16, *const c_void, *mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_CREATE_SESSION);
                    if let Err(e) = Self::check_status(api, create_sess(env, model_w.as_ptr(), opts, &mut session), "CreateSession") {
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION_OPTIONS);
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_ENV);
                        rel_opts(opts);
                        rel_env(env);
                        return Err(e);
                    }

                    let create_mem: unsafe extern "system" fn(i32, i32, *mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_CREATE_CPU_MEMORY_INFO);
                    let get_alloc: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_GET_ALLOCATOR_DEFAULT);
                    let mut pre_err = None;
                    if let Err(e) = Self::check_status(api, create_mem(ORT_ARENA_ALLOC, ORT_MEM_DEFAULT, &mut mem_info), "CreateCpuMemoryInfo") {
                        pre_err = Some(e);
                    } else if mem_info.is_null() {
                        pre_err = Some("CreateCpuMemoryInfo returned null".to_string());
                    } else if let Err(e) = Self::check_status(api, get_alloc(&mut allocator), "GetAllocatorWithDefaultOptions") {
                        pre_err = Some(e);
                    } else if allocator.is_null() {
                        pre_err = Some("GetAllocatorWithDefaultOptions returned null".to_string());
                    }
                    if let Some(e) = pre_err {
                        if !mem_info.is_null() {
                            let rel_mi: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_MEMORY_INFO);
                            rel_mi(mem_info);
                        }
                        let rel_sess: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION);
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION_OPTIONS);
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_ENV);
                        rel_sess(session);
                        rel_opts(opts);
                        rel_env(env);
                        return Err(e);
                    }

                    let get_ic: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                        Self::fn_at(api, SLOT_SESSION_GET_INPUT_COUNT);
                    let get_oc: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                        Self::fn_at(api, SLOT_SESSION_GET_OUTPUT_COUNT);
                    let get_in: unsafe extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
                        Self::fn_at(api, SLOT_SESSION_GET_INPUT_NAME);
                    let get_on: unsafe extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
                        Self::fn_at(api, SLOT_SESSION_GET_OUTPUT_NAME);
                    let alloc_free: unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_ALLOCATOR_FREE);

                    let mut ic = 0usize;
                    let mut oc = 0usize;
                    if let Err(e) = Self::check_status(api, get_ic(session, &mut ic), "GetInputCount")
                        .and_then(|_| Self::check_status(api, get_oc(session, &mut oc), "GetOutputCount"))
                    {
                        let rel_mi: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_MEMORY_INFO);
                        let rel_sess: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION);
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION_OPTIONS);
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_ENV);
                        rel_mi(mem_info);
                        rel_sess(session);
                        rel_opts(opts);
                        rel_env(env);
                        return Err(e);
                    }
                    let mut input_names = Vec::with_capacity(ic);
                    for i in 0..ic {
                        let mut p: *mut c_char = std::ptr::null_mut();
                        if Self::check_status(api, get_in(session, i, allocator, &mut p), "GetInName").is_ok() && !p.is_null() {
                            input_names.push(CStr::from_ptr(p).to_string_lossy().into_owned());
                            let _ = Self::check_status(api, alloc_free(allocator, p as *mut c_void), "AllocatorFree");
                        }
                    }
                    let mut output_names = Vec::with_capacity(oc);
                    for i in 0..oc {
                        let mut p: *mut c_char = std::ptr::null_mut();
                        if Self::check_status(api, get_on(session, i, allocator, &mut p), "GetOutName").is_ok() && !p.is_null() {
                            output_names.push(CStr::from_ptr(p).to_string_lossy().into_owned());
                            let _ = Self::check_status(api, alloc_free(allocator, p as *mut c_void), "AllocatorFree");
                        }
                    }

                    let get_in_ti: unsafe extern "system" fn(*const c_void, usize, *mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_SESSION_GET_INPUT_TYPE_INFO);
                    let get_out_ti: unsafe extern "system" fn(*const c_void, usize, *mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_SESSION_GET_OUTPUT_TYPE_INFO);
                    let cast_ti: unsafe extern "system" fn(*const c_void, *mut *const c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO);
                    let get_et: unsafe extern "system" fn(*const c_void, *mut u32) -> *mut c_void =
                        Self::fn_at(api, SLOT_GET_TENSOR_ELEMENT_TYPE);
                    let rel_type_info: unsafe extern "system" fn(*mut c_void) =
                        Self::fn_at(api, SLOT_RELEASE_TYPE_INFO);

                    let mut input_elem_types = Vec::with_capacity(ic);
                    for i in 0..ic {
                        let mut ti: *mut c_void = std::ptr::null_mut();
                        let mut et = ONNX_TENSOR_FLOAT;
                        if Self::check_status(api, get_in_ti(session, i, &mut ti), "GetInTypeInfo").is_ok() && !ti.is_null() {
                            let mut tinfo: *const c_void = std::ptr::null();
                            if Self::check_status(api, cast_ti(ti, &mut tinfo), "CastTypeInfo").is_ok() && !tinfo.is_null() {
                                let _ = Self::check_status(api, get_et(tinfo, &mut et), "GetTensorElemType");
                            }
                            rel_type_info(ti);
                        }
                        input_elem_types.push(et);
                    }
                    let mut output_elem_types = Vec::with_capacity(oc);
                    for i in 0..oc {
                        let mut ti: *mut c_void = std::ptr::null_mut();
                        let mut et = ONNX_TENSOR_FLOAT;
                        if Self::check_status(api, get_out_ti(session, i, &mut ti), "GetOutTypeInfo").is_ok() && !ti.is_null() {
                            let mut tinfo: *const c_void = std::ptr::null();
                            let cast_st = cast_ti(ti, &mut tinfo);
                            if !cast_st.is_null() {
                                let _ = Self::check_status(api, cast_st, "CastTypeInfoToTensorInfo");
                            } else if !tinfo.is_null() {
                                let et_st = get_et(tinfo, &mut et);
                                if !et_st.is_null() {
                                    let _ = Self::check_status(api, et_st, "GetTensorElementType");
                                }
                            }
                            rel_type_info(ti);
                        }
                        output_elem_types.push(et);
                    }

                    Ok(Self {
                        h_lib,
                        api,
                        env,
                        opts,
                        session,
                        mem_info,
                        allocator,
                        input_names,
                        output_names,
                        input_elem_types,
                        output_elem_types,
                        using_dml,
                    })
                }
            })();
            res
        }

        pub fn load_dml_or_cpu(dll_path: &Path, model_path: &Path, allow_dml: bool, adapter_id: i32) -> Result<Self, String> {
            if allow_dml {
                if let Ok(s) = Self::open_with_ep(dll_path, model_path, true, adapter_id) {
                    return Ok(s);
                }
            }
            Self::open_with_ep(dll_path, model_path, false, 0)
        }

        pub fn run_multi_f32(&mut self, inputs: &[(&[i64], &[f32])]) -> Result<Vec<TensorOut>, String> {
            if inputs.len() != self.input_names.len() {
                return Err(format!("input count mismatch: got {}, expected {}", inputs.len(), self.input_names.len()));
            }
            let in_cstrings: Vec<CString> = self
                .input_names
                .iter()
                .map(|s| CString::new(s.as_str()).unwrap_or_default())
                .collect();
            let out_cstrings: Vec<CString> = self
                .output_names
                .iter()
                .map(|s| CString::new(s.as_str()).unwrap_or_default())
                .collect();
            let in_name_ptrs: Vec<*const c_char> = in_cstrings.iter().map(|s| s.as_ptr()).collect();
            let out_name_ptrs: Vec<*const c_char> = out_cstrings.iter().map(|s| s.as_ptr()).collect();

            unsafe {
                let create_t: unsafe extern "system" fn(*const c_void, *mut c_void, usize, *const i64, usize, u32, *mut *mut c_void) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_CREATE_TENSOR_WITH_DATA);
                let run_fn: unsafe extern "system" fn(*mut c_void, *const c_void, *const *const c_char, *const *const c_void, usize, *const *const c_char, usize, *mut *mut c_void) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_RUN);
                let rel_val: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_VALUE);
                let get_data: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_GET_TENSOR_MUTABLE_DATA);
                let get_info: unsafe extern "system" fn(*const c_void, *mut *mut c_void) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_GET_TENSOR_TYPE_AND_SHAPE);
                let get_dc: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_GET_DIMENSIONS_COUNT);
                let get_dims: unsafe extern "system" fn(*const c_void, *mut i64, usize) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_GET_DIMENSIONS);
                let get_ec: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_GET_ELEMENT_COUNT);
                let get_et: unsafe extern "system" fn(*const c_void, *mut u32) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_GET_TENSOR_ELEMENT_TYPE);
                let rel_ti: unsafe extern "system" fn(*mut c_void) =
                    Self::fn_at(self.api, SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO);

                // Keep converted FP16 backing buffers alive until after `SessionRun`.
                let mut fp16_inputs: Vec<Vec<u16>> = Vec::new();
                for (i, &(_, slice)) in inputs.iter().enumerate() {
                    let et = self.input_elem_types.get(i).copied().unwrap_or(ONNX_TENSOR_FLOAT);
                    if et == ONNX_TENSOR_FLOAT16 {
                        let converted: Vec<u16> = slice
                            .iter()
                            .map(|&v| crate::hyper_conv_esrgan::f32_to_f16_bits(v))
                            .collect();
                        fp16_inputs.push(converted);
                    } else {
                        fp16_inputs.push(Vec::new());
                    }
                }

                let mut in_vals: Vec<*mut c_void> = Vec::with_capacity(inputs.len());
                for (i, &(shape, slice)) in inputs.iter().enumerate() {
                    let et = self.input_elem_types.get(i).copied().unwrap_or(ONNX_TENSOR_FLOAT);
                    let mut val: *mut c_void = std::ptr::null_mut();
                    let st = if et == ONNX_TENSOR_FLOAT16 {
                        let hbuf = &fp16_inputs[i];
                        create_t(
                            self.mem_info,
                            hbuf.as_ptr() as *mut c_void,
                            std::mem::size_of_val(hbuf.as_slice()),
                            shape.as_ptr(),
                            shape.len(),
                            ONNX_TENSOR_FLOAT16,
                            &mut val,
                        )
                    } else {
                        create_t(
                            self.mem_info,
                            slice.as_ptr() as *mut c_void,
                            std::mem::size_of_val(slice),
                            shape.as_ptr(),
                            shape.len(),
                            ONNX_TENSOR_FLOAT,
                            &mut val,
                        )
                    };
                    if let Err(e) = Self::check_status(self.api, st, "CreateTensor") {
                        for v in in_vals {
                            rel_val(v);
                        }
                        return Err(e);
                    }
                    in_vals.push(val);
                }

                let mut out_vals: Vec<*mut c_void> = vec![std::ptr::null_mut(); out_name_ptrs.len()];
                let in_const: Vec<*const c_void> = in_vals.iter().map(|&p| p as *const c_void).collect();
                let st = run_fn(
                    self.session,
                    std::ptr::null(),
                    in_name_ptrs.as_ptr(),
                    in_const.as_ptr(),
                    in_const.len(),
                    out_name_ptrs.as_ptr(),
                    out_name_ptrs.len(),
                    out_vals.as_mut_ptr(),
                );
                for v in in_vals {
                    rel_val(v);
                }
                if let Err(e) = Self::check_status(self.api, st, "SessionRun") {
                    for v in out_vals {
                        if !v.is_null() {
                            rel_val(v);
                        }
                    }
                    return Err(e);
                }

                let mut results = Vec::with_capacity(out_vals.len());
                for oi in 0..out_vals.len() {
                    let v = out_vals[oi];
                    out_vals[oi] = std::ptr::null_mut();
                    if v.is_null() {
                        results.push(TensorOut { shape: Vec::new(), data: Vec::new() });
                        continue;
                    }
                    let mut ti: *mut c_void = std::ptr::null_mut();
                    let mut shape = Vec::new();
                    let mut elem_cnt = 0usize;
                    let mut elem_type = self.output_elem_types.get(oi).copied().unwrap_or(ONNX_TENSOR_FLOAT);
                    if Self::check_status(self.api, get_info(v, &mut ti), "GetTensorInfo").is_ok() && !ti.is_null() {
                        let _ = Self::check_status(self.api, get_et(ti, &mut elem_type), "GetTensorElemType");
                        let mut dc = 0usize;
                        let _ = Self::check_status(self.api, get_dc(ti, &mut dc), "GetDimsCount");
                        shape.resize(dc, 1);
                        if dc > 0 {
                            let _ = Self::check_status(self.api, get_dims(ti, shape.as_mut_ptr(), dc), "GetDims");
                        }
                        let _ = Self::check_status(self.api, get_ec(ti, &mut elem_cnt), "GetElemCount");
                        rel_ti(ti);
                    }
                    let mut dp: *mut c_void = std::ptr::null_mut();
                    let data = if elem_cnt > 0
                        && elem_cnt <= (isize::MAX as usize) / 4
                        && Self::check_status(self.api, get_data(v, &mut dp), "GetTensorData").is_ok()
                        && !dp.is_null()
                    {
                        if elem_type == ONNX_TENSOR_FLOAT16 {
                            let mut out = Vec::with_capacity(elem_cnt);
                            if (dp as usize) % std::mem::align_of::<u16>() == 0 {
                                // SAFETY: `dp` is non-null, aligned, and holds `elem_cnt` valid u16 elements.
                                let hslice = std::slice::from_raw_parts(dp as *const u16, elem_cnt);
                                out.extend(hslice.iter().map(|&h| crate::hyper_conv_esrgan::f16_bits_to_f32(h)));
                            } else {
                                let p = dp as *const u16;
                                for k in 0..elem_cnt {
                                    // SAFETY: unaligned read within `elem_cnt` ORT tensor elements.
                                    out.push(crate::hyper_conv_esrgan::f16_bits_to_f32(std::ptr::read_unaligned(p.add(k))));
                                }
                            }
                            out
                        } else if elem_type == ONNX_TENSOR_FLOAT {
                            if (dp as usize) % std::mem::align_of::<f32>() == 0 {
                                // SAFETY: `dp` is non-null, aligned, and holds `elem_cnt` valid f32 elements.
                                std::slice::from_raw_parts(dp as *const f32, elem_cnt).to_vec()
                            } else {
                                let p = dp as *const f32;
                                let mut out = Vec::with_capacity(elem_cnt);
                                for k in 0..elem_cnt {
                                    // SAFETY: unaligned read within `elem_cnt` ORT tensor elements.
                                    out.push(std::ptr::read_unaligned(p.add(k)));
                                }
                                out
                            }
                        } else {
                            rel_val(v);
                            for rem in &mut out_vals[oi + 1..] {
                                if !rem.is_null() {
                                    rel_val(*rem);
                                    *rem = std::ptr::null_mut();
                                }
                            }
                            return Err(format!("unsupported ORT output elem_type={elem_type}"));
                        }
                    } else {
                        Vec::new()
                    };
                    rel_val(v);
                    results.push(TensorOut { shape, data });
                }
                Ok(results)
            }
        }
    }

    impl Drop for CutoutOrtSession {
        fn drop(&mut self) {
            unsafe {
                let rel_mem: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_MEMORY_INFO);
                let rel_sess: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_SESSION);
                let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_SESSION_OPTIONS);
                let rel_env: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_ENV);
                if !self.mem_info.is_null() {
                    rel_mem(self.mem_info);
                }
                if !self.session.is_null() {
                    rel_sess(self.session);
                }
                if !self.opts.is_null() {
                    rel_opts(self.opts);
                }
                if !self.env.is_null() {
                    rel_env(self.env);
                }
                let _ = self.allocator;
                let _ = self.h_lib;
            }
        }
    }
}

// ============================================================================
// Optional Monocular Depth Inference (`depth_anything_v2_vits.onnx`)
// ============================================================================

/// Runs optional Depth-Anything-V2-Small on a picture background RGBA frame, returning
/// normalized depth in `[0..1]` (`0` = closest foreground, `1` = farthest background).
/// Returns `None` gracefully if the model is not installed.
pub fn estimate_picture_depth_if_available(bg_rgba: &[u8], w: usize, h: usize) -> Option<Vec<f32>> {
    #[cfg(not(windows))]
    {
        let _ = (bg_rgba, w, h);
        None
    }
    #[cfg(windows)]
    {
        let models = discover_cutout_models();
        let (ort_dll, depth_onnx) = (models.ort_dll?, models.depth_onnx?);
        let free_mb = probe_lm4_gpu_status().free_vram_mb;
        let allow_dml = models.is_dml_dll && (free_mb == 0 || free_mb >= 1200);
        let (adapter_id, _) = hc_esr_select_dxgi_adapter();
        let mut sess = ort_cutout::CutoutOrtSession::load_dml_or_cpu(&ort_dll, &depth_onnx, allow_dml, adapter_id).ok()?;

        const DW: usize = 518;
        const DH: usize = 518;
        let mut inp = vec![0.0f32; 3 * DW * DH];
        let mean = [0.485f32, 0.456f32, 0.406f32];
        let stdv = [0.229f32, 0.224f32, 0.225f32];
        for dy in 0..DH {
            let sy = (dy * h / DH).min(h.saturating_sub(1));
            for dx in 0..DW {
                let sx = (dx * w / DW).min(w.saturating_sub(1));
                let p = (sy * w + sx) * 4;
                let idx = dy * DW + dx;
                inp[idx] = (bg_rgba[p] as f32 / 255.0 - mean[0]) / stdv[0];
                inp[DW * DH + idx] = (bg_rgba[p + 1] as f32 / 255.0 - mean[1]) / stdv[1];
                inp[2 * DW * DH + idx] = (bg_rgba[p + 2] as f32 / 255.0 - mean[2]) / stdv[2];
            }
        }
        let shape = [1i64, 3, DH as i64, DW as i64];
        let outs = sess.run_multi_f32(&[(&shape, &inp)]).ok()?;
        let out0 = outs.first()?;
        if out0.data.len() < DW * DH {
            return None;
        }
        let raw = &out0.data[..DW * DH];
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in raw {
            if v.is_finite() {
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
        }
        let span = (mx - mn).max(1e-5);
        // Bilinear upsample + finite guard; Depth-Anything outputs disparity (larger = closer).
        let mut depth = vec![1.0f32; w * h];
        let norm_disp = |idx: usize| -> f32 {
            let v = raw[idx];
            if v.is_finite() { ((v - mn) / span).clamp(0.0, 1.0) } else { 0.0 }
        };
        let dw_m1 = (DW - 1) as f32;
        let dh_m1 = (DH - 1) as f32;
        let wm = w.max(1) as f32;
        let hm = h.max(1) as f32;
        for y in 0..h {
            let fy = (y as f32 / hm) * dh_m1;
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(DH - 1);
            let ty = fy - y0 as f32;
            let row0 = y0 * DW;
            let row1 = y1 * DW;
            for x in 0..w {
                let fx = (x as f32 / wm) * dw_m1;
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(DW - 1);
                let tx = fx - x0 as f32;
                let d00 = norm_disp(row0 + x0);
                let d10 = norm_disp(row0 + x1);
                let d01 = norm_disp(row1 + x0);
                let d11 = norm_disp(row1 + x1);
                let top = d00 * (1.0 - tx) + d10 * tx;
                let bot = d01 * (1.0 - tx) + d11 * tx;
                depth[y * w + x] = 1.0 - (top * (1.0 - ty) + bot * ty).clamp(0.0, 1.0);
            }
        }
        Some(depth)
    }
}

// ============================================================================
// Tile-Culled Fast Guided Filter & 4D Glome S^3 Temporal Alpha Stabilizer
// ============================================================================

/// Zero-allocation tile-culled full-res **3-channel RGB Color Guided Filter** (He et al. `3x3`
/// covariance solve) using caller-provided `src_scratch`. Snaps isoluminant hair/clothing edges
/// accurately where grayscale luma filters fail.
pub fn guided_filter_refine_alpha_with_scratch(
    alpha: &mut [f32],
    src_scratch: &mut Vec<f32>,
    guide_rgba: &[u8],
    tile_mask: &[u8],
    w: usize,
    h: usize,
) {
    let px = w * h;
    if w < 8 || h < 8 || alpha.len() < px || guide_rgba.len() < px * 4 {
        return;
    }
    src_scratch.resize(px, 0.0);
    src_scratch[..px].copy_from_slice(&alpha[..px]);
    let src = &src_scratch[..px];
    let tx_cnt = w.div_ceil(16);
    let ty_cnt = h.div_ceil(16);
    let eps = 0.0022f32;
    let inv255 = 1.0f32 / 255.0;

    let run_tile_rows = |dst_chunk: &mut [f32], ty_start: usize, ty_end: usize| {
        let base_y = ty_start * 16;
        for ty in ty_start..ty_end {
            for tx in 0..tx_cnt {
                if tile_mask.get(ty * tx_cnt + tx).copied().unwrap_or(2) != 2 {
                    continue;
                }
                let y0 = ty * 16;
                let y1 = (y0 + 16).min(h);
                let x0 = tx * 16;
                let x1 = (x0 + 16).min(w);

                for y in y0..y1 {
                    let wy0 = y.saturating_sub(2);
                    let wy1 = (y + 2).min(h - 1);
                    let dst_row = (y - base_y) * w;
                    for x in x0..x1 {
                        let i = y * w + x;
                        let a_c = src[i];
                        if a_c <= 0.005 || a_c >= 0.995 {
                            continue;
                        }
                        let wx0 = x.saturating_sub(2);
                        let wx1 = (x + 2).min(w - 1);

                        let (mut mr, mut mg, mut mb, mut mp) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        let (mut srr, mut srg, mut srb) = (0.0f32, 0.0f32, 0.0f32);
                        let (mut sgg, mut sgb, mut sbb) = (0.0f32, 0.0f32, 0.0f32);
                        let (mut crp, mut cgp, mut cbp) = (0.0f32, 0.0f32, 0.0f32);
                        let mut cnt = 0.0f32;
                        for ky in wy0..=wy1 {
                            let row = ky * w;
                            for kx in wx0..=wx1 {
                                let idx = row + kx;
                                let pxy = idx * 4;
                                let r = guide_rgba[pxy] as f32 * inv255;
                                let g = guide_rgba[pxy + 1] as f32 * inv255;
                                let b = guide_rgba[pxy + 2] as f32 * inv255;
                                let p = src[idx];
                                mr += r; mg += g; mb += b; mp += p;
                                srr += r * r; srg += r * g; srb += r * b;
                                sgg += g * g; sgb += g * b; sbb += b * b;
                                crp += r * p; cgp += g * p; cbp += b * p;
                                cnt += 1.0;
                            }
                        }
                        let inv_c = 1.0 / cnt.max(1.0);
                        mr *= inv_c; mg *= inv_c; mb *= inv_c; mp *= inv_c;
                        let a00 = (srr * inv_c - mr * mr) + eps;
                        let a01 = srg * inv_c - mr * mg;
                        let a02 = srb * inv_c - mr * mb;
                        let a11 = (sgg * inv_c - mg * mg) + eps;
                        let a12 = sgb * inv_c - mg * mb;
                        let a22 = (sbb * inv_c - mb * mb) + eps;
                        let v0 = crp * inv_c - mr * mp;
                        let v1 = cgp * inv_c - mg * mp;
                        let v2 = cbp * inv_c - mb * mp;

                        // Closed-form symmetric 3x3 cofactor inverse
                        let c00 = a11 * a22 - a12 * a12;
                        let c01 = -(a01 * a22 - a02 * a12);
                        let c02 = a01 * a12 - a02 * a11;
                        let c11 = a00 * a22 - a02 * a02;
                        let c12 = -(a00 * a12 - a01 * a02);
                        let c22 = a00 * a11 - a01 * a01;
                        let det = a00 * c00 + a01 * c01 + a02 * c02;
                        let px_c = i * 4;
                        let refined = if det.abs() >= 1e-8 {
                            let inv_d = 1.0 / det;
                            let ar = (c00 * v0 + c01 * v1 + c02 * v2) * inv_d;
                            let ag = (c01 * v0 + c11 * v1 + c12 * v2) * inv_d;
                            let ab = (c02 * v0 + c12 * v1 + c22 * v2) * inv_d;
                            let b_coef = mp - (ar * mr + ag * mg + ab * mb);
                            let rc = guide_rgba[px_c] as f32 * inv255;
                            let gc = guide_rgba[px_c + 1] as f32 * inv255;
                            let bc = guide_rgba[px_c + 2] as f32 * inv255;
                            (ar * rc + ag * gc + ab * bc + b_coef).clamp(0.0, 1.0)
                        } else {
                            a_c
                        };
                        dst_chunk[dst_row + x] = refined * 0.82 + a_c * 0.18;
                    }
                }
            }
        }
    };

    if ty_cnt >= 8 {
        let threads = crate::hyper_cutout_core::hc_worker_threads();
        let ty_per = ty_cnt.div_ceil(threads);
        let chunk_elems = ty_per * 16 * w;
        std::thread::scope(|s| {
            for (ti, chunk) in alpha[..px].chunks_mut(chunk_elems).enumerate() {
                let ty0 = ti * ty_per;
                let ty1 = (ty0 + ty_per).min(ty_cnt);
                if ty0 < ty1 {
                    s.spawn(move || run_tile_rows(chunk, ty0, ty1));
                }
            }
        });
    } else {
        run_tile_rows(&mut alpha[..px], 0, ty_cnt);
    }
}

/// Refines soft matte `alpha` strictly inside active-boundary `16x16` tiles.
pub fn guided_filter_refine_alpha(
    alpha: &mut [f32],
    guide_rgba: &[u8],
    tile_mask: &[u8],
    w: usize,
    h: usize,
) {
    let mut scratch = Vec::new();
    guided_filter_refine_alpha_with_scratch(alpha, &mut scratch, guide_rgba, tile_mask, w, h);
}

/// Zero-allocation 4D Glome `S^3` temporal alpha stabilizer skipping solid interior pixels.
pub fn temporal_s3_stabilize_alpha_with_scratch(
    alpha: &mut [f32],
    src_scratch: &mut Vec<f32>,
    prev_alpha: &[f32],
    curr_rgba: &[u8],
    prev_rgba: &[u8],
    w: usize,
    h: usize,
) {
    let px = w * h;
    if alpha.len() < px || prev_alpha.len() < px || curr_rgba.len() < px * 4 || prev_rgba.len() < px * 4 {
        return;
    }
    let inv255 = 1.0f32 / 255.0;
    src_scratch.resize(px, 0.0);
    src_scratch[..px].copy_from_slice(&alpha[..px]);
    let curr_copy = &src_scratch[..px];

    let run_rows = |dst_chunk: &mut [f32], y_start: usize| {
        let rows = dst_chunk.len() / w;
        for ry in 0..rows {
            let y = y_start + ry;
            if y == 0 || y + 1 >= h {
                continue;
            }
            let row = y * w;
            let dst_row = ry * w;
            for x in 1..w.saturating_sub(1) {
                let i = row + x;
                let ac = curr_copy[i];
                let ap = prev_alpha[i];
                // Skip solid unchanged background/interior pixels before lifting to S^3.
                if (ac <= 0.004 && ap <= 0.004) || (ac >= 0.996 && ap >= 0.996) {
                    continue;
                }
                if (ac - ap).abs() < 0.008 {
                    dst_chunk[dst_row + x] = ap;
                    continue;
                }
                let p = i * 4;
                let qc = lift_rgb_to_s3([
                    curr_rgba[p] as f32 * inv255,
                    curr_rgba[p + 1] as f32 * inv255,
                    curr_rgba[p + 2] as f32 * inv255,
                ]);
                let qp = lift_rgb_to_s3([
                    prev_rgba[p] as f32 * inv255,
                    prev_rgba[p + 1] as f32 * inv255,
                    prev_rgba[p + 2] as f32 * inv255,
                ]);
                let cos_sim = qc[0] * qp[0] + qc[1] * qp[1] + qc[2] * qp[2] + qc[3] * qp[3];
                if cos_sim > 0.92 {
                    let n0 = curr_copy[i - 1];
                    let n1 = curr_copy[i + 1];
                    let n2 = curr_copy[i - w];
                    let n3 = curr_copy[i + w];
                    let min_nb = ac.min(n0.min(n1.min(n2.min(n3))));
                    let max_nb = ac.max(n0.max(n1.max(n2.max(n3))));
                    let ap_clamped = ap.clamp(min_nb, max_nb);
                    let w_hist = if cos_sim > 0.985 { 0.65 } else { 0.35 };
                    dst_chunk[dst_row + x] = ac * (1.0 - w_hist) + ap_clamped * w_hist;
                }
            }
        }
    };

    if h >= 128 {
        let threads = crate::hyper_cutout_core::hc_worker_threads();
        let rows_per = h.div_ceil(threads);
        std::thread::scope(|s| {
            for (ti, chunk) in alpha[..px].chunks_mut(rows_per * w).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || run_rows(chunk, y0));
            }
        });
    } else {
        run_rows(&mut alpha[..px], 0);
    }
}

/// Stabilizes edge alpha temporally using 4D Glome `S^3` geodesic similarity (`lift_rgb_to_s3`)
/// plus local `[min_nb, max_nb]` clamping to eliminate outline boil with zero motion ghosting.
pub fn temporal_s3_stabilize_alpha(
    alpha: &mut [f32],
    prev_alpha: &[f32],
    curr_rgba: &[u8],
    prev_rgba: &[u8],
    w: usize,
    h: usize,
) {
    let mut scratch = Vec::new();
    temporal_s3_stabilize_alpha_with_scratch(alpha, &mut scratch, prev_alpha, curr_rgba, prev_rgba, w, h);
}

/// Averages multiple empty-room clean-plate RGBA frames into a noise-reduced static plate.
pub fn average_clean_plate_frames(frames: &[Vec<u8>]) -> Option<Vec<u8>> {
    let first = frames.first()?;
    let len = first.len();
    if len == 0 {
        return None;
    }
    let valid: Vec<&Vec<u8>> = frames.iter().filter(|f| f.len() == len).collect();
    if valid.is_empty() {
        return None;
    }
    if valid.len() == 1 {
        return Some(valid[0].clone());
    }
    let n = valid.len() as u32;
    let half = n / 2;
    let mut out = vec![0u8; len];
    for i in 0..len {
        let mut sum = 0u32;
        for f in &valid {
            sum += f[i] as u32;
        }
        out[i] = ((sum + half) / n).min(255) as u8;
    }
    Some(out)
}

/// Estimates `(orig_wall_srgb, fg_linear_luma_mean)` from sampled background (`alpha < 0.08`)
/// and foreground (`alpha > 0.85`) pixels for wall-spill unmixing and skin-safe exposure match.
pub fn estimate_orig_room_wall_rgb(
    frame_rgba: &[u8],
    alpha: &[f32],
    w: usize,
    h: usize,
) -> ([f32; 3], f32) {
    let px = w * h;
    if px == 0 || frame_rgba.len() < px * 4 || alpha.len() < px {
        return ([0.62, 0.60, 0.58], 0.24);
    }
    let step_x = (w / 48).max(1);
    let step_y = (h / 32).max(1);
    let inv255 = 1.0f32 / 255.0;
    let srgb_to_lin = |v: f32| -> f32 {
        let x = v.clamp(0.0, 1.0);
        x * x * (0.28 + 0.72 * x)
    };
    let mut bg_sum = [0.0f32; 3];
    let mut bg_cnt = 0.0f32;
    let mut fg_lum_sum = 0.0f32;
    let mut fg_cnt = 0.0f32;
    let mut y = 0usize;
    while y < h {
        let row = y * w;
        let mut x = 0usize;
        while x < w {
            let i = row + x;
            let a = alpha[i];
            let p = i * 4;
            let r = frame_rgba[p] as f32 * inv255;
            let g = frame_rgba[p + 1] as f32 * inv255;
            let b = frame_rgba[p + 2] as f32 * inv255;
            if a < 0.08 {
                bg_sum[0] += r;
                bg_sum[1] += g;
                bg_sum[2] += b;
                bg_cnt += 1.0;
            } else if a > 0.85 {
                let lr = srgb_to_lin(r);
                let lg = srgb_to_lin(g);
                let lb = srgb_to_lin(b);
                fg_lum_sum += 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
                fg_cnt += 1.0;
            }
            x += step_x;
        }
        y += step_y;
    }
    let wall = if bg_cnt >= 4.0 {
        [
            (bg_sum[0] / bg_cnt).clamp(0.0, 1.0),
            (bg_sum[1] / bg_cnt).clamp(0.0, 1.0),
            (bg_sum[2] / bg_cnt).clamp(0.0, 1.0),
        ]
    } else {
        // Fallback to top corners
        let p0 = 0usize;
        let p1 = (w.saturating_sub(1)) * 4;
        [
            (frame_rgba[p0] as f32 + frame_rgba[p1] as f32) * 0.5 * inv255,
            (frame_rgba[p0 + 1] as f32 + frame_rgba[p1 + 1] as f32) * 0.5 * inv255,
            (frame_rgba[p0 + 2] as f32 + frame_rgba[p1 + 2] as f32) * 0.5 * inv255,
        ]
    };
    let fg_luma = if fg_cnt >= 4.0 {
        (fg_lum_sum / fg_cnt).clamp(0.04, 0.85)
    } else {
        0.24
    };
    (wall, fg_luma)
}

/// Applies optional edge choke (`[-1..+1]`), Gaussian-like 3x3 feather (`[0..1]`), and
/// user manual mask overrides (`+2` force foreground `1.0`, `-2` exclude background `0.0`).
pub fn apply_alpha_choke_feather_and_mask(
    alpha: &mut [f32],
    w: usize,
    h: usize,
    choke: f32,
    feather: f32,
    manual_mask: Option<&CutoutManualMask>,
) {
    let px = w * h;
    if w < 3 || h < 3 || alpha.len() < px {
        return;
    }
    let ch = choke.clamp(-1.0, 1.0);
    let fe = feather.clamp(0.0, 1.0);
    if ch.abs() > 0.005 {
        // 4-neighbor morphological erode/dilate matching CUDA `hc_alpha_choke_feather_kernel`.
        let src_c = alpha[..px].to_vec();
        let k = ch.abs().min(1.0);
        let ik = 1.0 - k;
        let erode = ch >= 0.0;
        let run_choke = |dst_chunk: &mut [f32], y_start: usize| {
            let rows = dst_chunk.len() / w;
            for ry in 0..rows {
                let y = y_start + ry;
                let y_u = y.saturating_sub(1) * w;
                let y_d = (y + 1).min(h - 1) * w;
                let row = y * w;
                let dst_row = ry * w;
                for x in 0..w {
                    let c = src_c[row + x];
                    let l = src_c[row + x.saturating_sub(1)];
                    let r = src_c[row + (x + 1).min(w - 1)];
                    let u = src_c[y_u + x];
                    let d = src_c[y_d + x];
                    let m = if erode {
                        c.min(l).min(r).min(u).min(d)
                    } else {
                        c.max(l).max(r).max(u).max(d)
                    };
                    dst_chunk[dst_row + x] = (c * ik + m * k).clamp(0.0, 1.0);
                }
            }
        };
        if h >= 128 {
            let rows_per = h.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
            std::thread::scope(|s| {
                for (ti, chunk) in alpha[..px].chunks_mut(rows_per * w).enumerate() {
                    let y0 = ti * rows_per;
                    s.spawn(move || run_choke(chunk, y0));
                }
            });
        } else {
            run_choke(&mut alpha[..px], 0);
        }
    }
    if fe > 0.01 {
        let src = alpha[..px].to_vec();
        let mix_w = (fe * 0.72).clamp(0.0, 0.72);
        let run_rows = |dst_chunk: &mut [f32], y_start: usize| {
            let rows = dst_chunk.len() / w;
            for ry in 0..rows {
                let y = y_start + ry;
                if y == 0 || y + 1 >= h {
                    continue;
                }
                let row = y * w;
                let dst_row = ry * w;
                for x in 1..(w - 1) {
                    let i = row + x;
                    let c = src[i];
                    if (c <= 0.003 || c >= 0.997)
                        && (src[i - 1] - c).abs() < 0.02
                        && (src[i + 1] - c).abs() < 0.02
                        && (src[i - w] - c).abs() < 0.02
                        && (src[i + w] - c).abs() < 0.02
                    {
                        continue;
                    }
                    let blur = (c * 4.0
                        + (src[i - 1] + src[i + 1] + src[i - w] + src[i + w]) * 2.0
                        + src[i - w - 1]
                        + src[i - w + 1]
                        + src[i + w - 1]
                        + src[i + w + 1])
                        * (1.0 / 16.0);
                    dst_chunk[dst_row + x] = (c * (1.0 - mix_w) + blur * mix_w).clamp(0.0, 1.0);
                }
            }
        };
        if h >= 128 {
            let rows_per = h.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
            std::thread::scope(|s| {
                for (ti, chunk) in alpha[..px].chunks_mut(rows_per * w).enumerate() {
                    let y0 = ti * rows_per;
                    s.spawn(move || run_rows(chunk, y0));
                }
            });
        } else {
            run_rows(&mut alpha[..px], 0);
        }
    }
    if let Some(mask) = manual_mask {
        if !mask.is_empty() {
            let wf = w.max(1) as f32;
            let hf = h.max(1) as f32;
            for y in 0..h {
                let ny = y as f32 / hf;
                let row = y * w;
                for x in 0..w {
                    let nx = x as f32 / wf;
                    match mask.sample_at(nx, ny) {
                        2 => alpha[row + x] = 1.0,
                        -2 => alpha[row + x] = 0.0,
                        _ => {}
                    }
                }
            }
        }
    }
}

/// Coarse-grid (`160x90`) multi-person-safe topological matte regularizer:
/// 1. Connected-component BFS seeds from ALL detected faces PLUS any large high-confidence
///    foreground component (`>= 4%` area, mean alpha `>= 0.70`) so co-hosts/duets are preserved.
/// 2. Perimeter exterior BFS fills enclosed interior torso/clothing holes.
pub fn clean_matte_topology_inplace_multi(alpha: &mut [f32], w: usize, h: usize, faces: &[[f32; 4]]) {
    let px = w * h;
    if w < 16 || h < 16 || alpha.len() < px {
        return;
    }
    const GW: usize = 160;
    const GH: usize = 90;
    const GN: usize = GW * GH;
    let mut coarse = vec![0.0f32; GN];
    let mut counts = vec![0u32; GN];

    for y in 0..h {
        let gy = (y * GH / h).min(GH - 1);
        let row = y * w;
        let grow = gy * GW;
        for x in 0..w {
            let gx = (x * GW / w).min(GW - 1);
            coarse[grow + gx] += alpha[row + x].clamp(0.0, 1.0);
            counts[grow + gx] += 1;
        }
    }
    for i in 0..GN {
        if counts[i] > 0 {
            coarse[i] /= counts[i] as f32;
        }
    }

    // 1. Seed connected-component BFS from ALL detected faces
    let mut kept = vec![0u8; GN];
    let mut queue: Vec<usize> = Vec::with_capacity(GN / 2);
    for &face in faces {
        let ax0 = ((face[0] - 0.14).clamp(0.0, 1.0) * GW as f32) as usize;
        let ax1 = ((face[2] + 0.14).clamp(0.0, 1.0) * GW as f32).min((GW - 1) as f32) as usize;
        let ay0 = ((face[1] - 0.06).clamp(0.0, 1.0) * GH as f32) as usize;
        let ay1 = ((face[3] + 0.36).clamp(0.0, 1.0) * GH as f32).min((GH - 1) as f32) as usize;
        for gy in ay0..=ay1 {
            for gx in ax0..=ax1 {
                let idx = gy * GW + gx;
                if coarse[idx] >= 0.28 && kept[idx] == 0 {
                    kept[idx] = 1;
                    queue.push(idx);
                }
            }
        }
    }
    if queue.is_empty() {
        // Fallback: peak alpha cell inside central 60% of frame
        let mut best_i = (GH / 2) * GW + GW / 2;
        let mut best_v = 0.0f32;
        for gy in (GH / 5)..(GH * 4 / 5) {
            for gx in (GW / 5)..(GW * 4 / 5) {
                let idx = gy * GW + gx;
                if coarse[idx] > best_v {
                    best_v = coarse[idx];
                    best_i = idx;
                }
            }
        }
        if best_v < 0.20 {
            return;
        }
        kept[best_i] = 1;
        queue.push(best_i);
    }

    let mut head = 0usize;
    while head < queue.len() {
        let idx = queue[head];
        head += 1;
        let gx = idx % GW;
        let gy = idx / GW;
        if gx > 0 {
            let nb = idx - 1;
            if kept[nb] == 0 && coarse[nb] >= 0.16 { kept[nb] = 1; queue.push(nb); }
        }
        if gx + 1 < GW {
            let nb = idx + 1;
            if kept[nb] == 0 && coarse[nb] >= 0.16 { kept[nb] = 1; queue.push(nb); }
        }
        if gy > 0 {
            let nb = idx - GW;
            if kept[nb] == 0 && coarse[nb] >= 0.16 { kept[nb] = 1; queue.push(nb); }
        }
        if gy + 1 < GH {
            let nb = idx + GW;
            if kept[nb] == 0 && coarse[nb] >= 0.16 { kept[nb] = 1; queue.push(nb); }
        }
    }

    // 1b. Preserve any additional large high-confidence component (>= 4% area, mean alpha >= 0.70)
    // so co-hosts or large foreground props are never erased!
    let min_large_cells = GN / 25;
    let mut visited = kept.clone();
    let mut comp_cells: Vec<usize> = Vec::new();
    for start in 0..GN {
        if visited[start] != 0 || coarse[start] < 0.28 {
            continue;
        }
        comp_cells.clear();
        queue.clear();
        visited[start] = 1;
        queue.push(start);
        let mut sum_a = 0.0f32;
        let mut qh = 0usize;
        while qh < queue.len() {
            let idx = queue[qh];
            qh += 1;
            comp_cells.push(idx);
            sum_a += coarse[idx];
            let gx = idx % GW;
            let gy = idx / GW;
            if gx > 0 {
                let nb = idx - 1;
                if visited[nb] == 0 && coarse[nb] >= 0.16 { visited[nb] = 1; queue.push(nb); }
            }
            if gx + 1 < GW {
                let nb = idx + 1;
                if visited[nb] == 0 && coarse[nb] >= 0.16 { visited[nb] = 1; queue.push(nb); }
            }
            if gy > 0 {
                let nb = idx - GW;
                if visited[nb] == 0 && coarse[nb] >= 0.16 { visited[nb] = 1; queue.push(nb); }
            }
            if gy + 1 < GH {
                let nb = idx + GW;
                if visited[nb] == 0 && coarse[nb] >= 0.16 { visited[nb] = 1; queue.push(nb); }
            }
        }
        if comp_cells.len() >= min_large_cells && (sum_a / comp_cells.len() as f32) >= 0.70 {
            for &cidx in &comp_cells {
                kept[cidx] = 1;
            }
        }
    }

    // 2. Interior hole-fill BFS from perimeter border
    let mut exterior = vec![0u8; GN];
    queue.clear();
    for gx in 0..GW {
        for &gy in &[0usize, GH - 1] {
            let idx = gy * GW + gx;
            if (kept[idx] == 0 || coarse[idx] < 0.22) && exterior[idx] == 0 {
                exterior[idx] = 1;
                queue.push(idx);
            }
        }
    }
    for gy in 0..GH {
        for &gx in &[0usize, GW - 1] {
            let idx = gy * GW + gx;
            if (kept[idx] == 0 || coarse[idx] < 0.22) && exterior[idx] == 0 {
                exterior[idx] = 1;
                queue.push(idx);
            }
        }
    }
    head = 0;
    while head < queue.len() {
        let idx = queue[head];
        head += 1;
        let gx = idx % GW;
        let gy = idx / GW;
        if gx > 0 {
            let nb = idx - 1;
            if exterior[nb] == 0 && (kept[nb] == 0 || coarse[nb] < 0.28) { exterior[nb] = 1; queue.push(nb); }
        }
        if gx + 1 < GW {
            let nb = idx + 1;
            if exterior[nb] == 0 && (kept[nb] == 0 || coarse[nb] < 0.28) { exterior[nb] = 1; queue.push(nb); }
        }
        if gy > 0 {
            let nb = idx - GW;
            if exterior[nb] == 0 && (kept[nb] == 0 || coarse[nb] < 0.28) { exterior[nb] = 1; queue.push(nb); }
        }
        if gy + 1 < GH {
            let nb = idx + GW;
            if exterior[nb] == 0 && (kept[nb] == 0 || coarse[nb] < 0.28) { exterior[nb] = 1; queue.push(nb); }
        }
    }

    // Smooth `kept` and `filled` masks once with a 3x3 box pass
    let mut kept_s = vec![0.0f32; GN];
    let mut fill_s = vec![0.0f32; GN];
    for gy in 0..GH {
        let y0 = gy.saturating_sub(1);
        let y1 = (gy + 1).min(GH - 1);
        for gx in 0..GW {
            let x0 = gx.saturating_sub(1);
            let x1 = (gx + 1).min(GW - 1);
            let mut ks = 0.0f32;
            let mut fs = 0.0f32;
            let mut c = 0.0f32;
            for ky in y0..=y1 {
                for kx in x0..=x1 {
                    let nb = ky * GW + kx;
                    ks += kept[nb] as f32;
                    fs += if exterior[nb] == 0 { 1.0 } else { 0.0 };
                    c += 1.0;
                }
            }
            kept_s[gy * GW + gx] = ks / c;
            fill_s[gy * GW + gx] = fs / c;
        }
    }

    let kept_ref = kept_s.as_slice();
    let fill_ref = fill_s.as_slice();
    let run_rows = |chunk: &mut [f32], y_start: usize| {
        let rows = chunk.len() / w;
        for ry in 0..rows {
            let y = y_start + ry;
            let fy = (y as f32 / (h.max(1) as f32)) * (GH - 1) as f32;
            let gy0 = fy.floor() as usize;
            let gy1 = (gy0 + 1).min(GH - 1);
            let ty = fy - gy0 as f32;
            let dst_row = ry * w;
            for x in 0..w {
                let fx = (x as f32 / (w.max(1) as f32)) * (GW - 1) as f32;
                let gx0 = fx.floor() as usize;
                let gx1 = (gx0 + 1).min(GW - 1);
                let tx = fx - gx0 as f32;
                let i00 = gy0 * GW + gx0;
                let i10 = gy0 * GW + gx1;
                let i01 = gy1 * GW + gx0;
                let i11 = gy1 * GW + gx1;
                let k_top = kept_ref[i00] * (1.0 - tx) + kept_ref[i10] * tx;
                let k_bot = kept_ref[i01] * (1.0 - tx) + kept_ref[i11] * tx;
                let kept_f = k_top * (1.0 - ty) + k_bot * ty;

                let f_top = fill_ref[i00] * (1.0 - tx) + fill_ref[i10] * tx;
                let f_bot = fill_ref[i01] * (1.0 - tx) + fill_ref[i11] * tx;
                let fill_f = f_top * (1.0 - ty) + f_bot * ty;

                let a = chunk[dst_row + x];
                let mut na = a;
                if kept_f < 0.15 {
                    na *= (kept_f * 2.5).clamp(0.0, 1.0);
                }
                if fill_f > 0.80 {
                    na = na.max((fill_f * 0.96).clamp(0.0, 1.0));
                }
                chunk[dst_row + x] = na.clamp(0.0, 1.0);
            }
        }
    };
    if h >= 128 {
        let rows_per = h.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
        std::thread::scope(|s| {
            for (ti, chunk) in alpha[..px].chunks_mut(rows_per * w).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || run_rows(chunk, y0));
            }
        });
    } else {
        run_rows(&mut alpha[..px], 0);
    }
}

pub fn clean_matte_topology_inplace(alpha: &mut [f32], w: usize, h: usize, face: [f32; 4]) {
    clean_matte_topology_inplace_multi(alpha, w, h, &[face]);
}

/// Estimates per-channel auto-exposure & white-balance drift gain `[gr, gg, gb]` (`frame / plate`)
/// across 96 perimeter border pixels, rejecting occluded/foreground outliers (`S^3` dist > 0.22).
pub fn estimate_clean_plate_gain(
    frame_rgba: &[u8],
    plate_rgba: &[u8],
    w: usize,
    h: usize,
) -> [f32; 3] {
    let px = w * h;
    if w < 8 || h < 8 || frame_rgba.len() < px * 4 || plate_rgba.len() < px * 4 {
        return [1.0, 1.0, 1.0];
    }
    let inv255 = 1.0f32 / 255.0;
    let mut rs = Vec::with_capacity(96);
    let mut gs = Vec::with_capacity(96);
    let mut bs = Vec::with_capacity(96);

    let mut push_sample = |x: usize, y: usize| {
        let p = (y * w + x) * 4;
        let f = [frame_rgba[p] as f32 * inv255, frame_rgba[p + 1] as f32 * inv255, frame_rgba[p + 2] as f32 * inv255];
        let b = [plate_rgba[p] as f32 * inv255, plate_rgba[p + 1] as f32 * inv255, plate_rgba[p + 2] as f32 * inv255];
        if b[0] < 0.04 || b[1] < 0.04 || b[2] < 0.04 {
            return;
        }
        // Reject pixels whose chromaticity shifted strongly (likely a hand/object at the border)
        let sf = (f[0] + f[1] + f[2]).max(0.05);
        let sb = (b[0] + b[1] + b[2]).max(0.05);
        let chr_d = (f[0] / sf - b[0] / sb).abs() + (f[1] / sf - b[1] / sb).abs() + (f[2] / sf - b[2] / sb).abs();
        if chr_d > 0.16 {
            return;
        }
        let rr = (f[0] / b[0]).clamp(0.65, 1.50);
        let rg = (f[1] / b[1]).clamp(0.65, 1.50);
        let rb = (f[2] / b[2]).clamp(0.65, 1.50);
        let qf = lift_rgb_to_s3([f[0] / rr, f[1] / rg, f[2] / rb]);
        let qb = lift_rgb_to_s3(b);
        let d = (1.0 - (qf[0] * qb[0] + qf[1] * qb[1] + qf[2] * qb[2] + qf[3] * qb[3])).max(0.0).sqrt();
        if d <= 0.22 {
            rs.push(rr); gs.push(rg); bs.push(rb);
        }
    };

    for s in 0..48usize {
        let x = (s * w / 48).min(w - 1);
        push_sample(x, 2.min(h - 1));
    }
    for s in 0..24usize {
        let y = (s * (h * 3 / 4) / 24).min(h - 1);
        push_sample(2.min(w - 1), y);
        push_sample(w.saturating_sub(3), y);
    }

    let trimmed_med = |v: &mut Vec<f32>| -> f32 {
        if v.len() < 4 {
            return 1.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let lo = v.len() / 4;
        let hi = (v.len() * 3 / 4).max(lo + 1);
        let sum: f32 = v[lo..hi].iter().sum();
        (sum / (hi - lo) as f32).clamp(0.75, 1.35)
    };
    [trimmed_med(&mut rs), trimmed_med(&mut gs), trimmed_med(&mut bs)]
}

/// Pixel-exact clean-plate foreground color unmixing inside `0.02 < a < 0.96`:
/// solves `F = clamp((I - (1 - a) * B * gain) / max(a, 0.22), 0, 1)` to eliminate room halos.
pub fn unmix_fg_with_clean_plate(
    fg_rgba: &[u8],
    plate_rgba: &[u8],
    alpha: &[f32],
    gain: [f32; 3],
    strength: f32,
    out_fg: &mut Vec<u8>,
) {
    let need = fg_rgba.len().min(plate_rgba.len());
    let px = (need / 4).min(alpha.len());
    if px == 0 || strength <= 0.01 {
        return;
    }
    out_fg.resize(px * 4, 255);
    let st = strength.clamp(0.0, 1.0);
    let inv255 = 1.0f32 / 255.0;
    for i in 0..px {
        let p = i * 4;
        let a = alpha[i];
        if a <= 0.02 || a >= 0.96 {
            out_fg[p..p + 4].copy_from_slice(&fg_rgba[p..p + 4]);
            continue;
        }
        let oma = 1.0 - a;
        let inv_a = 1.0 / a.max(0.22);
        let wk = (st * oma * 0.88).clamp(0.0, 0.92);
        for c in 0..3 {
            let ic = fg_rgba[p + c] as f32 * inv255;
            let bc = (plate_rgba[p + c] as f32 * inv255 * gain[c]).clamp(0.0, 1.0);
            let fc = ((ic - oma * bc) * inv_a).clamp(0.0, 1.0);
            out_fg[p + c] = ((ic * (1.0 - wk) + fc * wk).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        out_fg[p + 3] = 255;
    }
}

/// Learns **12 multi-cluster background prototypes** (8 spatial perimeter zones + 4-cluster
/// K-means on 128 border pixels) and **4 foreground prototypes** (skin core, hair crown, upper
/// torso, lower torso) for GrabCut-style Zero-ML matting in complex multi-color rooms.
pub fn extract_adaptive_color_models(
    frame_rgba: &[u8],
    face: [f32; 4],
    w: usize,
    h: usize,
) -> ([[f32; 3]; 12], [[f32; 3]; 4]) {
    let mut bg_p = [[0.18f32, 0.20, 0.24]; 12];
    let mut fg_p = [[0.78f32, 0.60, 0.50], [0.18, 0.14, 0.12], [0.22, 0.34, 0.48], [0.20, 0.30, 0.44]];
    if w < 8 || h < 8 || frame_rgba.len() < w * h * 4 {
        return (bg_p, fg_p);
    }
    let inv255 = 1.0f32 / 255.0;
    let sample_rgb = |x: usize, y: usize| -> [f32; 3] {
        let p = (y.min(h - 1) * w + x.min(w - 1)) * 4;
        [frame_rgba[p] as f32 * inv255, frame_rgba[p + 1] as f32 * inv255, frame_rgba[p + 2] as f32 * inv255]
    };

    // 8 spatial perimeter zones (top L/C/R, left upper/lower, right upper/lower, far corner mix)
    let zones: [(usize, usize, usize, usize); 8] = [
        (0, w / 3, 1, (h / 10).max(2)),
        (w / 3, w * 2 / 3, 1, (h / 12).max(2)),
        (w * 2 / 3, w, 1, (h / 10).max(2)),
        (1, (w / 10).max(2), h / 6, h / 2),
        (1, (w / 10).max(2), h / 2, h * 5 / 6),
        (w.saturating_sub((w / 10).max(2)), w, h / 6, h / 2),
        (w.saturating_sub((w / 10).max(2)), w, h / 2, h * 5 / 6),
        (0, (w / 8).max(2), h.saturating_sub((h / 8).max(2)), h),
    ];
    for (zi, &(x0, x1, y0, y1)) in zones.iter().enumerate() {
        let mut sum = [0.0f32; 3];
        let mut cnt = 0.0f32;
        let sx = ((x1 - x0) / 4).max(1);
        let sy = ((y1 - y0) / 4).max(1);
        let mut y = y0;
        while y < y1 {
            let mut x = x0;
            while x < x1 {
                let c = sample_rgb(x, y);
                sum[0] += c[0]; sum[1] += c[1]; sum[2] += c[2];
                cnt += 1.0;
                x += sx;
            }
            y += sy;
        }
        if cnt > 0.0 {
            bg_p[zi] = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt];
        }
    }

    // Collect 128 border pixels for 4-cluster 2-iteration K-means (slots 8..12)
    let mut border = Vec::with_capacity(128);
    for s in 0..48usize {
        border.push(sample_rgb((s * w / 48).min(w - 1), 2.min(h - 1)));
    }
    for s in 0..40usize {
        let y = (s * h / 40).min(h - 1);
        border.push(sample_rgb(2.min(w - 1), y));
        border.push(sample_rgb(w.saturating_sub(3), y));
    }
    let mut centroids = [
        border[0],
        border[border.len() / 3],
        border[border.len() * 2 / 3],
        border[border.len() - 1],
    ];
    for _ in 0..2 {
        let mut csum = [[0.0f32; 3]; 4];
        let mut ccnt = [0.0f32; 4];
        for &c in &border {
            let mut best = 0usize;
            let mut bd = f32::INFINITY;
            for (k, ctr) in centroids.iter().enumerate() {
                let d = (c[0] - ctr[0]).powi(2) + (c[1] - ctr[1]).powi(2) + (c[2] - ctr[2]).powi(2);
                if d < bd { bd = d; best = k; }
            }
            csum[best][0] += c[0]; csum[best][1] += c[1]; csum[best][2] += c[2];
            ccnt[best] += 1.0;
        }
        for k in 0..4 {
            if ccnt[k] > 0.0 {
                centroids[k] = [csum[k][0] / ccnt[k], csum[k][1] / ccnt[k], csum[k][2] / ccnt[k]];
            }
        }
    }
    bg_p[8] = centroids[0];
    bg_p[9] = centroids[1];
    bg_p[10] = centroids[2];
    bg_p[11] = centroids[3];

    // 4 Foreground prototypes (skin core, hair crown, upper torso, lower torso)
    let fcx = ((face[0] + face[2]) * 0.5).clamp(0.15, 0.85);
    let fcy = ((face[1] + face[3]) * 0.5).clamp(0.12, 0.65);
    let fh = (face[3] - face[1]).clamp(0.16, 0.45);
    let avg_box = |cx: f32, cy: f32, rad: f32| -> [f32; 3] {
        let x0 = ((cx - rad).clamp(0.0, 0.99) * w as f32) as usize;
        let x1 = ((cx + rad).clamp(0.01, 1.0) * w as f32) as usize;
        let y0 = ((cy - rad).clamp(0.0, 0.99) * h as f32) as usize;
        let y1 = ((cy + rad).clamp(0.01, 1.0) * h as f32) as usize;
        let mut s = [0.0f32; 3];
        let mut n = 0.0f32;
        let step_x = ((x1 - x0) / 3).max(1);
        let step_y = ((y1 - y0) / 3).max(1);
        let mut y = y0;
        while y < y1 {
            let mut x = x0;
            while x < x1 {
                let c = sample_rgb(x, y);
                s[0] += c[0]; s[1] += c[1]; s[2] += c[2]; n += 1.0;
                x += step_x;
            }
            y += step_y;
        }
        if n > 0.0 { [s[0] / n, s[1] / n, s[2] / n] } else { [0.5, 0.45, 0.40] }
    };
    fg_p[0] = avg_box(fcx, fcy + fh * 0.02, 0.035);
    fg_p[1] = avg_box(fcx, (fcy - fh * 0.30).max(0.04), 0.030);
    fg_p[2] = avg_box(fcx, (fcy + fh * 0.95).min(0.90), 0.055);
    fg_p[3] = avg_box(fcx, (fcy + fh * 1.45).min(0.94), 0.060);

    // BG-prototype contamination guard: if an FG probe accidentally sampled background wall,
    // replace it with the cleanest foreground prototype.
    let mut q_bg = [[0.0f32; 4]; 12];
    for k in 0..12 { q_bg[k] = lift_rgb_to_s3(bg_p[k]); }
    let mut fg_d_bg = [0.0f32; 4];
    let mut best_clean = 0usize;
    let mut best_clean_d = -1.0f32;
    for m in 0..4 {
        let qf = lift_rgb_to_s3(fg_p[m]);
        let mut min_d = 2.0f32;
        for qb in &q_bg {
            let d2 = (1.0 - (qf[0] * qb[0] + qf[1] * qb[1] + qf[2] * qb[2] + qf[3] * qb[3])).max(0.0);
            if d2 < min_d { min_d = d2; }
        }
        let d = min_d.sqrt();
        fg_d_bg[m] = d;
        if d > best_clean_d {
            best_clean_d = d;
            best_clean = m;
        }
    }
    if best_clean_d >= 0.075 {
        for m in 0..4 {
            if fg_d_bg[m] < 0.075 {
                fg_p[m] = fg_p[best_clean];
            }
        }
    }
    (bg_p, fg_p)
}

// ============================================================================
// 3-Tier Cutout Matte Engine Output & Stateful Struct
// ============================================================================

#[derive(Clone, Debug)]
pub struct MatteFrameOutput {
    pub alpha: Vec<f32>,
    pub decontam_fgr: Option<Vec<u8>>,
    pub faces_norm: Vec<[f32; 4]>,
    pub head_offset: [f32; 2],
    pub fg_luma_mean: f32,
    pub orig_wall_rgb: [f32; 3],
    pub active_tier: &'static str,
    pub boundary_tile_pct: f32,
}

#[derive(Clone)]
struct RvmState {
    data: Vec<f32>,
    shape: Vec<i64>,
}

pub struct CutoutMatteEngine {
    pub mode: CutoutMatteMode,
    clean_plate_rgba: Option<Vec<u8>>,
    clean_plate_w: usize,
    clean_plate_h: usize,
    prev_alpha: Option<Vec<f32>>,
    prev_rgba: Option<Vec<u8>>,
    auto_bg_rgba: Vec<u8>,
    auto_bg_f32: Vec<f32>,
    auto_bg_conf: Vec<f32>,
    bg_protos: [[f32; 3]; 12],
    fg_protos: [[f32; 3]; 4],
    scratch_alpha: Vec<f32>,
    unmix_buf: Vec<u8>,
    uf_inp_buf: Vec<f32>,
    pub last_cp_gain: [f32; 3],
    #[cfg(windows)]
    rvm_sess: Option<ort_cutout::CutoutOrtSession>,
    rvm_rec: [RvmState; 4],
    rvm_last_dims: (usize, usize),
    #[cfg(windows)]
    uf_sess: Option<ort_cutout::CutoutOrtSession>,
    frame_ctr: u64,
    last_face: [f32; 4],
    last_faces: Vec<[f32; 4]>,
    pub active_model_note: String,
}

impl CutoutMatteEngine {
    pub fn new(mode: CutoutMatteMode) -> Self {
        Self::new_fast(mode, true)
    }

    /// Creates a matte engine with optional ORT/DirectML loading (`load_ort = false` skips
    /// ~240 ms DirectML cold init for synthetic demos, clean-plate fast paths, or benchmarks).
    pub fn new_fast(mode: CutoutMatteMode, load_ort: bool) -> Self {
        let mut active_model_note = "Pure-GPU Adaptive (zero downloads)".to_string();
        #[cfg(windows)]
        let mut rvm_sess = None;
        #[cfg(windows)]
        let mut uf_sess = None;

        #[cfg(windows)]
        if load_ort {
            let paths = discover_cutout_models();
            if let Some(ort_dll) = paths.ort_dll.as_ref() {
                let free_mb = probe_lm4_gpu_status().free_vram_mb;
                let allow_dml = paths.is_dml_dll && (free_mb == 0 || free_mb >= 1200);
                let (adapter_id, _) = hc_esr_select_dxgi_adapter();

                if matches!(mode, CutoutMatteMode::AutoBest | CutoutMatteMode::RvmDirectMl) {
                    if let Some(rvm_p) = paths.rvm_onnx.as_ref() {
                        if let Ok(s) = ort_cutout::CutoutOrtSession::load_dml_or_cpu(ort_dll, rvm_p, allow_dml, adapter_id) {
                            active_model_note = format!("RVM ({})", if s.using_dml { "DirectML GPU" } else { "CPU ORT" });
                            rvm_sess = Some(s);
                        }
                    }
                }
                if let Some(uf_p) = paths.ultraface_onnx.as_ref() {
                    if let Ok(s) = ort_cutout::CutoutOrtSession::load_dml_or_cpu(ort_dll, uf_p, allow_dml, adapter_id) {
                        if rvm_sess.is_none() {
                            active_model_note = format!("Adaptive + UltraFace ({})", if s.using_dml { "DirectML" } else { "CPU" });
                        }
                        uf_sess = Some(s);
                    }
                }
            }
        }
        #[cfg(not(windows))]
        let _ = load_ort;

        let z = RvmState { data: vec![0.0f32], shape: vec![1, 1, 1, 1] };
        Self {
            mode,
            clean_plate_rgba: None,
            clean_plate_w: 0,
            clean_plate_h: 0,
            prev_alpha: None,
            prev_rgba: None,
            auto_bg_rgba: Vec::new(),
            auto_bg_f32: Vec::new(),
            auto_bg_conf: Vec::new(),
            bg_protos: [[0.18, 0.20, 0.24]; 12],
            fg_protos: [[0.78, 0.60, 0.50], [0.18, 0.14, 0.12], [0.22, 0.34, 0.48], [0.20, 0.30, 0.44]],
            scratch_alpha: Vec::new(),
            unmix_buf: Vec::new(),
            uf_inp_buf: Vec::new(),
            last_cp_gain: [1.0, 1.0, 1.0],
            #[cfg(windows)]
            rvm_sess,
            rvm_rec: [z.clone(), z.clone(), z.clone(), z],
            rvm_last_dims: (0, 0),
            #[cfg(windows)]
            uf_sess,
            frame_ctr: 0,
            last_face: [0.36, 0.14, 0.64, 0.48],
            last_faces: vec![[0.36, 0.14, 0.64, 0.48]],
            active_model_note,
        }
    }

    /// Registers a 1-second averaged empty-room clean plate for Tier 2 `S^3` + shadow-invariant
    /// chromaticity keying.
    pub fn set_clean_plate(&mut self, plate_rgba: &[u8], w: usize, h: usize) {
        if w >= 8 && h >= 8 && plate_rgba.len() >= w * h * 4 {
            self.clean_plate_rgba = Some(plate_rgba[..w * h * 4].to_vec());
            self.clean_plate_w = w;
            self.clean_plate_h = h;
        }
    }

    pub fn clear_clean_plate(&mut self) {
        self.clean_plate_rgba = None;
        self.clean_plate_w = 0;
        self.clean_plate_h = 0;
        self.last_cp_gain = [1.0, 1.0, 1.0];
    }

    pub fn reset_temporal(&mut self) {
        self.prev_alpha = None;
        self.prev_rgba = None;
        self.auto_bg_f32.clear();
        self.auto_bg_conf.clear();
        self.last_cp_gain = [1.0, 1.0, 1.0];
        let z = RvmState { data: vec![0.0f32], shape: vec![1, 1, 1, 1] };
        self.rvm_rec = [z.clone(), z.clone(), z.clone(), z];
        self.rvm_last_dims = (0, 0);
        self.frame_ctr = 0;
    }

    /// Returns `true` when RVM neural matting is loaded and enabled for the current mode.
    pub fn has_rvm(&self) -> bool {
        #[cfg(windows)]
        {
            self.rvm_sess.is_some()
                && matches!(self.mode, CutoutMatteMode::AutoBest | CutoutMatteMode::RvmDirectMl)
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Returns `true` when the fast GPU Clean-Plate `S^3` kernel can replace CPU matting
    /// (i.e. a clean plate is registered and RVM neural matting is not active).
    pub fn can_use_gpu_clean_plate(&self) -> bool {
        !self.has_rvm()
            && self.clean_plate_rgba.is_some()
            && matches!(self.mode, CutoutMatteMode::AutoBest | CutoutMatteMode::CleanPlateS3)
    }

    /// Returns `true` when the 100% GPU Tier-3 Adaptive matte kernel can replace CPU matting.
    pub fn can_use_gpu_adaptive(&self) -> bool {
        !self.has_rvm()
            && (self.mode == CutoutMatteMode::PureGpuAdaptive
                || (self.mode == CutoutMatteMode::AutoBest && self.clean_plate_rgba.is_none()))
    }

    /// Exposes the registered clean plate buffer for GPU upload.
    pub fn clean_plate_slice(&self) -> Option<&[u8]> {
        self.clean_plate_rgba.as_deref()
    }

    /// Lightweight face & head-offset tracker used alongside the 100% GPU Clean-Plate fast path.
    pub fn detect_face_and_head_only(&mut self, frame_rgba: &[u8], w: usize, h: usize) -> ([f32; 4], [f32; 2]) {
        let face = self.detect_face_box(frame_rgba, w, h);
        let head_offset = [
            ((face[0] + face[2]) * 0.5 - 0.5).clamp(-0.5, 0.5),
            ((face[1] + face[3]) * 0.5 - 0.35).clamp(-0.5, 0.5),
        ];
        self.frame_ctr = self.frame_ctr.wrapping_add(1);
        (face, head_offset)
    }

    fn detect_face_box(&mut self, frame_rgba: &[u8], w: usize, h: usize) -> [f32; 4] {
        // Run UltraFace every 6 frames if available (low overhead + smooth tracking).
        #[cfg(windows)]
        if self.frame_ctr % 6 == 0 {
            if let Some(uf) = self.uf_sess.as_mut() {
                const UW: usize = 320;
                const UH: usize = 240;
                self.uf_inp_buf.resize(3 * UW * UH, 0.0);
                let inp = &mut self.uf_inp_buf[..3 * UW * UH];
                for dy in 0..UH {
                    let sy = (dy * h / UH).min(h.saturating_sub(1));
                    for dx in 0..UW {
                        let sx = (dx * w / UW).min(w.saturating_sub(1));
                        let p = (sy * w + sx) * 4;
                        let idx = dy * UW + dx;
                        inp[idx] = (frame_rgba[p] as f32 - 127.0) / 128.0;
                        inp[UW * UH + idx] = (frame_rgba[p + 1] as f32 - 127.0) / 128.0;
                        inp[2 * UW * UH + idx] = (frame_rgba[p + 2] as f32 - 127.0) / 128.0;
                    }
                }
                let shape = [1i64, 3, UH as i64, UW as i64];
                if let Ok(outs) = uf.run_multi_f32(&[(&shape, inp)]) {
                    if outs.len() >= 2 {
                        let scores = &outs[0].data;
                        let boxes = &outs[1].data;
                        let n = (scores.len() / 2).min(boxes.len() / 4);
                        let mut best_sc = 0.55f32;
                        let mut best_box = None;
                        let mut cands: Vec<(f32, [f32; 4])> = Vec::new();
                        for i in 0..n {
                            let sc = scores[i * 2 + 1];
                            if !sc.is_finite() || sc <= 0.55 {
                                continue;
                            }
                            let (bx0, by0, bx1, by1) = (boxes[i * 4], boxes[i * 4 + 1], boxes[i * 4 + 2], boxes[i * 4 + 3]);
                            if !bx0.is_finite() || !by0.is_finite() || !bx1.is_finite() || !by1.is_finite() {
                                continue;
                            }
                            let x0 = bx0.clamp(0.0, 1.0);
                            let y0 = by0.clamp(0.0, 1.0);
                            let x1 = bx1.clamp(0.0, 1.0);
                            let y1 = by1.clamp(0.0, 1.0);
                            if x1 <= x0 + 0.03 || y1 <= y0 + 0.03 {
                                continue;
                            }
                            let b = [x0, y0, x1, y1];
                            cands.push((sc, b));
                            if sc > best_sc {
                                best_sc = sc;
                                best_box = Some(b);
                            }
                        }
                        if let Some(nb) = best_box {
                            for k in 0..4 {
                                let prev = if self.last_face[k].is_finite() { self.last_face[k] } else { nb[k] };
                                self.last_face[k] = prev * 0.65 + nb[k] * 0.35;
                            }
                            cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                            let mut kept_faces: Vec<[f32; 4]> = vec![self.last_face];
                            for &(_, fb) in &cands {
                                let fcx = (fb[0] + fb[2]) * 0.5;
                                let fcy = (fb[1] + fb[3]) * 0.5;
                                let dup = kept_faces.iter().any(|kf| {
                                    ((kf[0] + kf[2]) * 0.5 - fcx).abs() < 0.08
                                        && ((kf[1] + kf[3]) * 0.5 - fcy).abs() < 0.08
                                });
                                if !dup && kept_faces.len() < 4 {
                                    kept_faces.push(fb);
                                }
                            }
                            self.last_faces = kept_faces;
                            return self.last_face;
                        }
                    }
                }
            }
        }

        // Fallback saliency pole update (every 6 frames).
        if self.frame_ctr % 6 == 0 {
            let sal = detect_dual_pole_saliency(frame_rgba, &[], w, h, 0.25);
            let cx = sal.pole1[0].clamp(0.20, 0.80);
            let cy = sal.pole1[1].clamp(0.15, 0.58);
            let cand = [(cx - 0.12).max(0.0), (cy - 0.16).max(0.0), (cx + 0.12).min(1.0), (cy + 0.18).min(1.0)];
            for k in 0..4 {
                self.last_face[k] = self.last_face[k] * 0.75 + cand[k] * 0.25;
            }
        }
        self.last_face
    }

    #[cfg(windows)]
    fn try_run_rvm(&mut self, frame_rgba: &[u8], w: usize, h: usize) -> Option<(Vec<f32>, Vec<u8>)> {
        let sess = self.rvm_sess.as_mut()?;
        if sess.input_names.len() < 6 {
            return None;
        }
        // Run RVM internally at aspect-preserving ~640px wide with ds_ratio=0.4 for finer hair.
        let rw = 640usize.min(w).max(64);
        let rh = (((rw * h) / w.max(1)) / 2 * 2).max(64).min(640);
        if self.rvm_last_dims != (rw, rh) {
            let z = RvmState { data: vec![0.0f32], shape: vec![1, 1, 1, 1] };
            self.rvm_rec = [z.clone(), z.clone(), z.clone(), z];
            self.rvm_last_dims = (rw, rh);
        }
        let mut src_t = vec![0.0f32; 3 * rw * rh];
        let inv255 = 1.0f32 / 255.0;
        for dy in 0..rh {
            let sy = (dy * h / rh).min(h - 1);
            for dx in 0..rw {
                let sx = (dx * w / rw).min(w - 1);
                let p = (sy * w + sx) * 4;
                let idx = dy * rw + dx;
                src_t[idx] = frame_rgba[p] as f32 * inv255;
                src_t[rw * rh + idx] = frame_rgba[p + 1] as f32 * inv255;
                src_t[2 * rw * rh + idx] = frame_rgba[p + 2] as f32 * inv255;
            }
        }
        let s_src = [1i64, 3, rh as i64, rw as i64];
        let s_ds = [1i64];
        let ds_ratio = [0.4f32];
        let outs = sess
            .run_multi_f32(&[
                (&s_src, &src_t),
                (&self.rvm_rec[0].shape, &self.rvm_rec[0].data),
                (&self.rvm_rec[1].shape, &self.rvm_rec[1].data),
                (&self.rvm_rec[2].shape, &self.rvm_rec[2].data),
                (&self.rvm_rec[3].shape, &self.rvm_rec[3].data),
                (&s_ds, &ds_ratio),
            ])
            .ok()?;
        if outs.len() < 6 {
            return None;
        }
        let fgr = &outs[0].data;
        let pha = &outs[1].data;
        if pha.len() < rw * rh || fgr.len() < 3 * rw * rh {
            return None;
        }
        for k in 0..4 {
            self.rvm_rec[k] = RvmState {
                data: outs[2 + k].data.clone(),
                shape: outs[2 + k].shape.clone(),
            };
        }

        // 4-thread bilinear upsample of alpha & decontaminated foreground to full resolution.
        let mut alpha_full = vec![0.0f32; w * h];
        let mut fgr_full = vec![255u8; w * h * 4];
        let plane = rw * rh;
        let upsample_rows = |a_dst: &mut [f32], f_dst: &mut [u8], y_start: usize| {
            let rows = a_dst.len() / w;
            for ry in 0..rows {
                let y = y_start + ry;
                let fy = (y as f32 / (h.max(1) as f32)) * (rh.saturating_sub(1) as f32);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(rh - 1);
                let ty = fy - y0 as f32;
                let arow = ry * w;
                let frow = arow * 4;
                for x in 0..w {
                    let fx = (x as f32 / (w.max(1) as f32)) * (rw.saturating_sub(1) as f32);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(rw - 1);
                    let tx = fx - x0 as f32;
                    let i00 = y0 * rw + x0;
                    let i10 = y0 * rw + x1;
                    let i01 = y1 * rw + x0;
                    let i11 = y1 * rw + x1;
                    let top = pha[i00] * (1.0 - tx) + pha[i10] * tx;
                    let bot = pha[i01] * (1.0 - tx) + pha[i11] * tx;
                    a_dst[arow + x] = (top * (1.0 - ty) + bot * ty).clamp(0.0, 1.0);

                    let px = frow + x * 4;
                    for ch in 0..3 {
                        let off = ch * plane;
                        let ct = fgr[off + i00] * (1.0 - tx) + fgr[off + i10] * tx;
                        let cb = fgr[off + i01] * (1.0 - tx) + fgr[off + i11] * tx;
                        f_dst[px + ch] = ((ct * (1.0 - ty) + cb * ty).clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                    f_dst[px + 3] = 255;
                }
            }
        };
        if h >= 128 {
            let rows_per = h.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
            std::thread::scope(|s| {
                let mut ait = alpha_full.chunks_mut(rows_per * w);
                let mut fit = fgr_full.chunks_mut(rows_per * w * 4);
                let mut ti = 0usize;
                while let (Some(ac), Some(fc)) = (ait.next(), fit.next()) {
                    let y0 = ti * rows_per;
                    s.spawn(move || upsample_rows(ac, fc, y0));
                    ti += 1;
                }
            });
        } else {
            upsample_rows(&mut alpha_full, &mut fgr_full, 0);
        }
        Some((alpha_full, fgr_full))
    }

    /// Multi-threaded Auto-Exposure/WB Compensated Clean-Plate `S^3` Glome + shadow-invariant
    /// chromaticity keying.
    fn compute_clean_plate_alpha(&self, frame_rgba: &[u8], gain: [f32; 3], w: usize, h: usize) -> Option<Vec<f32>> {
        let plate = self.clean_plate_rgba.as_ref()?;
        let px = w * h;
        if self.clean_plate_w != w || self.clean_plate_h != h || plate.len() < px * 4 {
            return None;
        }
        let inv255 = 1.0f32 / 255.0;
        let mut alpha = vec![0.0f32; px];
        let run_rows = |out: &mut [f32], y0: usize| {
            let rows = out.len() / w;
            for ry in 0..rows {
                let row = (y0 + ry) * w;
                let dst_row = ry * w;
                for x in 0..w {
                    let p = (row + x) * 4;
                    let f = [
                        frame_rgba[p] as f32 * inv255,
                        frame_rgba[p + 1] as f32 * inv255,
                        frame_rgba[p + 2] as f32 * inv255,
                    ];
                    let b = [
                        (plate[p] as f32 * inv255 * gain[0]).clamp(0.0, 1.0),
                        (plate[p + 1] as f32 * inv255 * gain[1]).clamp(0.0, 1.0),
                        (plate[p + 2] as f32 * inv255 * gain[2]).clamp(0.0, 1.0),
                    ];
                    let qf = lift_rgb_to_s3(f);
                    let qb = lift_rgb_to_s3(b);
                    let s3_dist = (1.0 - (qf[0] * qb[0] + qf[1] * qb[1] + qf[2] * qb[2] + qf[3] * qb[3]))
                        .max(0.0)
                        .sqrt();

                    let sum_f = (f[0] + f[1] + f[2]).max(0.05);
                    let sum_b = (b[0] + b[1] + b[2]).max(0.05);
                    let chr_d = (f[0] / sum_f - b[0] / sum_b).abs()
                        + (f[1] / sum_f - b[1] / sum_b).abs()
                        + (f[2] / sum_f - b[2] / sum_b).abs();
                    let lum_f = 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2];
                    let lum_b = 0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2];
                    let is_shadow = lum_f < lum_b && lum_f > lum_b * 0.42 && chr_d < 0.075;

                    let metric = if is_shadow {
                        chr_d * 1.6
                    } else {
                        s3_dist * 0.72 + chr_d * 0.85
                    };
                    out[dst_row + x] = ((metric - 0.055) / 0.14).clamp(0.0, 1.0);
                }
            }
        };
        if h >= 128 {
            let rows_per = h.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
            std::thread::scope(|s| {
                for (ti, chunk) in alpha.chunks_mut(rows_per * w).enumerate() {
                    let y0 = ti * rows_per;
                    s.spawn(move || run_rows(chunk, y0));
                }
            });
        } else {
            run_rows(&mut alpha, 0);
        }
        Some(alpha)
    }

    /// Zero-ML Multi-Cluster GrabCut-style adaptive matte: scores every pixel using the
    /// Log-Likelihood Ratio against 12 BG prototypes & 4 FG prototypes in `S^3` space +
    /// progressive auto-learned background plate + UltraFace/torso prior + skin + motion.
    fn compute_adaptive_gpu_alpha(
        &mut self,
        frame_rgba: &[u8],
        prev_rgba: Option<&[u8]>,
        face: [f32; 4],
        w: usize,
        h: usize,
    ) -> Vec<f32> {
        let inv255 = 1.0f32 / 255.0;
        let (bg_p, fg_p) = extract_adaptive_color_models(frame_rgba, face, w, h);
        self.bg_protos = bg_p;
        self.fg_protos = fg_p;

        let mut q_bg = [[0.0f32; 4]; 12];
        for k in 0..12 { q_bg[k] = lift_rgb_to_s3(bg_p[k]); }
        let mut q_fg = [[0.0f32; 4]; 4];
        for m in 0..4 { q_fg[m] = lift_rgb_to_s3(fg_p[m]); }

        // Quick 64-lane BalTrit64 motion check against previous frame.
        let mut blk = [0.0f32; 64];
        if let Some(prev) = prev_rgba {
            if prev.len() >= w * h * 4 {
                for b in 0..64usize {
                    let gx = ((b % 8) * w / 8 + w / 16).min(w - 1);
                    let gy = ((b / 8) * h / 8 + h / 16).min(h - 1);
                    let p = (gy * w + gx) * 4;
                    let d = (frame_rgba[p] as i32 - prev[p] as i32).abs()
                        + (frame_rgba[p + 1] as i32 - prev[p + 1] as i32).abs()
                        + (frame_rgba[p + 2] as i32 - prev[p + 2] as i32).abs();
                    blk[b] = d as f32;
                }
            }
        }
        let motion_trits = BalTrit64::from_f32_deadzone(&blk, 12.0);
        let motion_bits = motion_trits.pos | motion_trits.neg;

        let fcx = (face[0] + face[2]) * 0.5;
        let fcy = (face[1] + face[3]) * 0.5;
        let fw = (face[2] - face[0]).max(0.16);
        let fh = (face[3] - face[1]).max(0.22);
        let auto_ready = self.auto_bg_rgba.len() >= w * h * 4 && self.auto_bg_conf.len() >= w * h;
        let auto_bg = self.auto_bg_rgba.as_slice();
        let auto_conf = self.auto_bg_conf.as_slice();

        let mut alpha = vec![0.0f32; w * h];
        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;
        let run_rows = |out: &mut [f32], y0: usize| {
            let rows = out.len() / w;
            for ry in 0..rows {
                let y = y0 + ry;
                let ny = y as f32 / hf;
                let by = (y * 8 / h).min(7);
                let row = y * w;
                let dst_row = ry * w;
                for x in 0..w {
                    let nx = x as f32 / wf;
                    let bx = (x * 8 / w).min(7);
                    let i = row + x;
                    let p = i * 4;
                    let rgb = [
                        frame_rgba[p] as f32 * inv255,
                        frame_rgba[p + 1] as f32 * inv255,
                        frame_rgba[p + 2] as f32 * inv255,
                    ];
                    let q = lift_rgb_to_s3(rgb);

                    let mut d_bg = 2.0f32;
                    for qb in &q_bg {
                        let d2 = (1.0 - (q[0] * qb[0] + q[1] * qb[1] + q[2] * qb[2] + q[3] * qb[3])).max(0.0);
                        if d2 < d_bg { d_bg = d2; }
                    }
                    let d_bg = d_bg.sqrt();

                    let mut d_fg = 2.0f32;
                    for qf in &q_fg {
                        let d2 = (1.0 - (q[0] * qf[0] + q[1] * qf[1] + q[2] * qf[2] + q[3] * qf[3])).max(0.0);
                        if d2 < d_fg { d_fg = d2; }
                    }
                    let d_fg = d_fg.sqrt();
                    let llr_prob = (d_bg / (d_bg + d_fg + 0.03)).clamp(0.0, 1.0);
                    let bg_clear = ((d_bg - 0.035) / 0.105).clamp(0.0, 1.0);
                    let color_fg = llr_prob * 0.65 + bg_clear * 0.35;

                    let hx = (nx - fcx) / (fw * 0.85);
                    let hy = (ny - fcy) / (fh * 0.90);
                    let head_p = (1.42 - (hx * hx + hy * hy).sqrt()).clamp(0.0, 1.0);

                    let tx_d = (nx - fcx) / (fw * 1.65);
                    let ty_d = (ny - (fcy + fh * 1.45)) / (fh * 1.95);
                    let torso_p = (1.26 - (tx_d * tx_d + ty_d * ty_d).sqrt()).clamp(0.0, 1.0);
                    let prior = head_p.max(torso_p);

                    // Gate skin on d_bg > 0.085 so warm beige/tan room walls never trigger skin!
                    let skin = if d_bg > 0.085
                        && rgb[0] > 0.28
                        && rgb[0] > rgb[1] + 0.035
                        && rgb[1] > rgb[2] * 0.90
                        && (rgb[0] - rgb[2]) > 0.11
                    {
                        ((rgb[0] - rgb[2]) * 1.6).clamp(0.0, 0.28)
                    } else {
                        0.0
                    };
                    let mot = if (motion_bits & (1u64 << (by * 8 + bx))) != 0 { 0.16 } else { 0.0 };

                    let mut auto_cp = 0.0f32;
                    let mut auto_w = 0.0f32;
                    if auto_ready && auto_conf[i] > 0.35 {
                        let ab = [
                            auto_bg[p] as f32 * inv255,
                            auto_bg[p + 1] as f32 * inv255,
                            auto_bg[p + 2] as f32 * inv255,
                        ];
                        let qab = lift_rgb_to_s3(ab);
                        let da = (1.0 - (q[0] * qab[0] + q[1] * qab[1] + q[2] * qab[2] + q[3] * qab[3])).max(0.0).sqrt();
                        auto_cp = ((da - 0.06) / 0.16).clamp(0.0, 1.0);
                        auto_w = 0.35;
                    }

                    let base = color_fg * (0.42 + 0.58 * prior)
                        + prior * bg_clear * 0.22
                        + skin * prior
                        + mot * prior * bg_clear;
                    let score = base * (1.0 - auto_w) + auto_cp * auto_w;
                    out[dst_row + x] = ((score - 0.36) / 0.22).clamp(0.0, 1.0);
                }
            }
        };
        if h >= 128 {
            let rows_per = h.div_ceil(crate::hyper_cutout_core::hc_worker_threads());
            std::thread::scope(|s| {
                for (ti, chunk) in alpha.chunks_mut(rows_per * w).enumerate() {
                    let y0 = ti * rows_per;
                    s.spawn(move || run_rows(chunk, y0));
                }
            });
        } else {
            run_rows(&mut alpha, 0);
        }
        alpha
    }

    /// Runs the full 3-tier matte estimate + exposure/WB compensation + topology BFS cleanup +
    /// 3-channel RGB Color Guided Filter + `S^3` temporal stabilization + clean-plate unmixing.
    pub fn estimate_matte(
        &mut self,
        frame_rgba: &[u8],
        prev_rgba: Option<&[u8]>,
        w: usize,
        h: usize,
    ) -> MatteFrameOutput {
        let face = self.detect_face_box(frame_rgba, w, h);
        let head_offset = [((face[0] + face[2]) * 0.5 - 0.5).clamp(-0.5, 0.5), ((face[1] + face[3]) * 0.5 - 0.35).clamp(-0.5, 0.5)];
        let faces_norm = if self.last_faces.is_empty() {
            vec![face]
        } else {
            self.last_faces.clone()
        };

        let mut decontam_fgr = None;
        let mut active_tier: &'static str;
        let mut alpha: Vec<f32>;
        let mut used_cp_gain = None;

        #[cfg(windows)]
        let rvm_out = if matches!(self.mode, CutoutMatteMode::AutoBest | CutoutMatteMode::RvmDirectMl) {
            self.try_run_rvm(frame_rgba, w, h)
        } else {
            None
        };
        #[cfg(not(windows))]
        let rvm_out: Option<(Vec<f32>, Vec<u8>)> = None;

        if let Some((rvm_a, rvm_f)) = rvm_out {
            alpha = rvm_a;
            decontam_fgr = Some(rvm_f);
            active_tier = "RVM-DirectML";
            if let Some(plate) = self.clean_plate_rgba.as_deref() {
                let g = estimate_clean_plate_gain(frame_rgba, plate, w, h);
                self.last_cp_gain = g;
                used_cp_gain = Some(g);
                if let Some(cp_a) = self.compute_clean_plate_alpha(frame_rgba, g, w, h) {
                    for i in 0..alpha.len().min(cp_a.len()) {
                        alpha[i] = (alpha[i] * 0.72 + cp_a[i] * 0.28).clamp(0.0, 1.0);
                    }
                    active_tier = "RVM+CleanPlateS3";
                }
            }
        } else if matches!(self.mode, CutoutMatteMode::AutoBest | CutoutMatteMode::CleanPlateS3)
            && self.clean_plate_rgba.is_some()
        {
            let g = self
                .clean_plate_rgba
                .as_deref()
                .map(|pl| estimate_clean_plate_gain(frame_rgba, pl, w, h))
                .unwrap_or([1.0, 1.0, 1.0]);
            self.last_cp_gain = g;
            used_cp_gain = Some(g);
            alpha = self.compute_clean_plate_alpha(frame_rgba, g, w, h)
                .unwrap_or_else(|| self.compute_adaptive_gpu_alpha(frame_rgba, prev_rgba, face, w, h));
            active_tier = "CleanPlate-S3";
        } else {
            alpha = self.compute_adaptive_gpu_alpha(frame_rgba, prev_rgba, face, w, h);
            active_tier = "PureGPU-Adaptive";
        }

        // Topological BFS cleanup: preserve all detected people on neural RVM output (only
        // apply single-face + large-component cleanup on non-neural Clean-Plate / Adaptive tiers).
        if !matches!(active_tier, "RVM-DirectML" | "RVM+CleanPlateS3") {
            clean_matte_topology_inplace_multi(&mut alpha, w, h, &faces_norm);
        }

        // Tile-culled full-res 3-channel RGB Color Guided Filter (zero scratch allocs).
        let (tile_mask, boundary_tile_pct) = compute_active_boundary_tile_mask(&alpha, w, h);
        guided_filter_refine_alpha_with_scratch(
            &mut alpha,
            &mut self.scratch_alpha,
            frame_rgba,
            &tile_mask,
            w,
            h,
        );

        // 4D Glome S^3 temporal alpha lock (zero scratch allocs).
        if let (Some(pa), Some(pr)) = (self.prev_alpha.as_ref(), self.prev_rgba.as_deref().or(prev_rgba)) {
            if pa.len() == alpha.len() && pr.len() >= w * h * 4 {
                temporal_s3_stabilize_alpha_with_scratch(
                    &mut alpha,
                    &mut self.scratch_alpha,
                    pa,
                    frame_rgba,
                    pr,
                    w,
                    h,
                );
            }
        }

        // Progressive auto-background plate update on high-confidence background pixels (f32 EMA, zero u8 quantization stall!)
        let rgba_need = w * h * 4;
        if active_tier == "PureGPU-Adaptive" && frame_rgba.len() >= rgba_need {
            if self.auto_bg_rgba.len() != rgba_need || self.auto_bg_f32.len() != rgba_need || self.auto_bg_conf.len() != w * h {
                self.auto_bg_rgba = frame_rgba[..rgba_need].to_vec();
                self.auto_bg_f32 = frame_rgba[..rgba_need].iter().map(|&b| b as f32).collect();
                self.auto_bg_conf = vec![0.0f32; w * h];
            }
            for i in 0..(w * h) {
                if alpha[i] < 0.06 {
                    let p = i * 4;
                    let c = self.auto_bg_conf[i];
                    if c <= 0.01 {
                        self.auto_bg_rgba[p..p + 4].copy_from_slice(&frame_rgba[p..p + 4]);
                        for ch in 0..4 {
                            self.auto_bg_f32[p + ch] = frame_rgba[p + ch] as f32;
                        }
                        self.auto_bg_conf[i] = 0.25;
                    } else {
                        for ch in 0..3 {
                            let nv = self.auto_bg_f32[p + ch] * 0.88 + frame_rgba[p + ch] as f32 * 0.12;
                            self.auto_bg_f32[p + ch] = nv;
                            self.auto_bg_rgba[p + ch] = nv.round().clamp(0.0, 255.0) as u8;
                        }
                        self.auto_bg_conf[i] = (c + 0.10).min(1.0);
                    }
                }
            }
        }

        // Pixel-exact foreground color unmixing when a clean plate is active (CPU path)
        if decontam_fgr.is_none() {
            if let (Some(plate), Some(gain)) = (self.clean_plate_rgba.as_deref(), used_cp_gain) {
                unmix_fg_with_clean_plate(frame_rgba, plate, &alpha, gain, 0.82, &mut self.unmix_buf);
                if self.unmix_buf.len() >= rgba_need {
                    decontam_fgr = Some(self.unmix_buf[..rgba_need].to_vec());
                }
            }
        }

        // Reuse previous buffer allocation cleanly
        if let Some(pa) = self.prev_alpha.as_mut() {
            pa.resize(alpha.len(), 0.0);
            pa.copy_from_slice(&alpha);
        } else {
            self.prev_alpha = Some(alpha.clone());
        }
        if frame_rgba.len() >= rgba_need {
            if let Some(pr) = self.prev_rgba.as_mut() {
                pr.resize(rgba_need, 0);
                pr.copy_from_slice(&frame_rgba[..rgba_need]);
            } else {
                self.prev_rgba = Some(frame_rgba[..rgba_need].to_vec());
            }
        }
        self.frame_ctr = self.frame_ctr.wrapping_add(1);
        let (orig_wall_rgb, fg_luma_mean) = estimate_orig_room_wall_rgb(frame_rgba, &alpha, w, h);

        MatteFrameOutput {
            alpha,
            decontam_fgr,
            faces_norm,
            head_offset,
            fg_luma_mean,
            orig_wall_rgb,
            active_tier,
            boundary_tile_pct,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_plate_s3_rejects_shadow_and_keys_subject() {
        let (w, h) = (96usize, 72usize);
        let mut plate = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            plate[i * 4] = 180;
            plate[i * 4 + 1] = 185;
            plate[i * 4 + 2] = 195;
            plate[i * 4 + 3] = 255;
        }
        let mut frame = plate.clone();
        // Cast shadow on left (darker same chromaticity -> should stay near 0 alpha)
        for y in 20..50 {
            for x in 10..28 {
                let p = (y * w + x) * 4;
                frame[p] = 110;
                frame[p + 1] = 113;
                frame[p + 2] = 119;
            }
        }
        // Colored subject in center (should key cleanly near 1.0 alpha)
        for y in 16..58 {
            for x in 36..62 {
                let p = (y * w + x) * 4;
                frame[p] = 215;
                frame[p + 1] = 140;
                frame[p + 2] = 110;
            }
        }
        let mut eng = CutoutMatteEngine::new(CutoutMatteMode::CleanPlateS3);
        eng.set_clean_plate(&plate, w, h);
        let out = eng.estimate_matte(&frame, None, w, h);
        assert_eq!(out.active_tier, "CleanPlate-S3");
        let shadow_a = out.alpha[35 * w + 18];
        let subj_a = out.alpha[35 * w + 48];
        assert!(shadow_a < 0.25, "shadow should be rejected, got {shadow_a}");
        assert!(subj_a > 0.85, "subject should key high, got {subj_a}");
    }

    #[test]
    fn guided_filter_and_temporal_s3_stabilize() {
        let (w, h) = (64usize, 64usize);
        let mut guide = vec![20u8; w * h * 4];
        let mut alpha = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                guide[p + 3] = 255;
                if x >= 34 {
                    guide[p] = 220;
                    guide[p + 1] = 180;
                    guide[p + 2] = 150;
                    alpha[y * w + x] = 1.0;
                } else if x >= 30 {
                    guide[p] = 150;
                    guide[p + 1] = 120;
                    guide[p + 2] = 100;
                    alpha[y * w + x] = 0.45;
                }
            }
        }
        let (tm, pct) = compute_active_boundary_tile_mask(&alpha, w, h);
        assert!(pct > 0.0 && pct < 60.0);
        guided_filter_refine_alpha(&mut alpha, &guide, &tm, w, h);
        assert!(alpha[32 * w + 32] > alpha[32 * w + 30]);

        let prev_a = alpha.clone();
        temporal_s3_stabilize_alpha(&mut alpha, &prev_a, &guide, &guide, w, h);
        assert!((alpha[32 * w + 32] - prev_a[32 * w + 32]).abs() < 1e-4);
    }

    #[test]
    fn clean_plate_avg_wall_stats_and_choke_feather_mask() {
        let f1 = vec![100u8, 120, 140, 255];
        let f2 = vec![110u8, 130, 150, 255];
        let avg = average_clean_plate_frames(&[f1, f2]).expect("avg plate");
        assert_eq!(avg, vec![105, 125, 145, 255]);

        let (w, h) = (48usize, 32usize);
        let mut frame = vec![0u8; w * h * 4];
        let mut alpha = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                if x >= 16 && x < 32 && y >= 6 && y < 26 {
                    frame[p] = 210;
                    frame[p + 1] = 165;
                    frame[p + 2] = 135;
                    alpha[y * w + x] = 1.0;
                } else {
                    frame[p] = 160;
                    frame[p + 1] = 152;
                    frame[p + 2] = 144;
                }
                frame[p + 3] = 255;
            }
        }
        let (wall, fg_lum) = estimate_orig_room_wall_rgb(&frame, &alpha, w, h);
        assert!((wall[0] - 160.0 / 255.0).abs() < 0.03);
        assert!(fg_lum > 0.25 && fg_lum < 0.70);

        let mut mask = CutoutManualMask::default();
        mask.paint_circle(0.1, 0.1, 0.08, 2); // force FG
        mask.paint_circle(0.5, 0.5, 0.08, -2); // exclude BG
        apply_alpha_choke_feather_and_mask(&mut alpha, w, h, 0.3, 0.5, Some(&mask));
        assert_eq!(alpha[(0.1 * h as f32) as usize * w + (0.1 * w as f32) as usize], 1.0);
        assert_eq!(alpha[(0.5 * h as f32) as usize * w + (0.5 * w as f32) as usize], 0.0);
    }

    #[test]
    fn v14_effectiveness_color_guided_topology_exposure_drift_and_adaptive() {
        // 1. Isoluminant color edge snaps with 3-channel RGB Color Guided Filter
        let (w, h) = (64usize, 64usize);
        let mut guide = vec![0u8; w * h * 4];
        let mut alpha = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                if x >= 32 {
                    // Red (~luma 54)
                    guide[p] = 200; guide[p + 1] = 20; guide[p + 2] = 20;
                } else {
                    // Blue (~luma 54 isoluminant!)
                    guide[p] = 10; guide[p + 1] = 40; guide[p + 2] = 220;
                }
                guide[p + 3] = 255;
                alpha[y * w + x] = if x >= 33 { 1.0 } else if x >= 31 { 0.45 } else { 0.0 };
            }
        }
        let (tm, _) = compute_active_boundary_tile_mask(&alpha, w, h);
        guided_filter_refine_alpha(&mut alpha, &guide, &tm, w, h);
        assert!(alpha[32 * w + 32] > alpha[32 * w + 31] + 0.15, "isoluminant edge should snap: {} vs {}", alpha[32 * w + 32], alpha[32 * w + 31]);

        // 2. Topology BFS removes detached clutter island and fills enclosed torso hole
        let (tw, th) = (160usize, 90usize);
        let mut t_a = vec![0.0f32; tw * th];
        // Main subject block (center)
        for y in 18..82 {
            for x in 56..104 {
                t_a[y * tw + x] = 1.0;
            }
        }
        // Punch an enclosed torso hole
        for y in 46..58 {
            for x in 72..88 {
                t_a[y * tw + x] = 0.0;
            }
        }
        // Detached clutter island on left
        for y in 20..36 {
            for x in 10..24 {
                t_a[y * tw + x] = 1.0;
            }
        }
        clean_matte_topology_inplace(&mut t_a, tw, th, [0.40, 0.18, 0.60, 0.42]);
        assert!(t_a[28 * tw + 16] < 0.05, "detached clutter should be removed, got {}", t_a[28 * tw + 16]);
        assert!(t_a[52 * tw + 80] > 0.85, "enclosed torso hole should be filled, got {}", t_a[52 * tw + 80]);

        // 3. Clean-Plate S^3 with +12% auto-exposure drift achieves IoU >= 0.92
        let (ew, eh) = (160usize, 90usize);
        let mut plate = vec![0u8; ew * eh * 4];
        let mut frame = vec![0u8; ew * eh * 4];
        let mut gt = vec![false; ew * eh];
        for y in 0..eh {
            for x in 0..ew {
                let p = (y * ew + x) * 4;
                plate[p] = 155; plate[p + 1] = 148; plate[p + 2] = 138; plate[p + 3] = 255;
                // Simulate +12% exposure drift on background
                let br = (155.0f32 * 1.12).min(255.0) as u8;
                let bg = (148.0f32 * 1.12).min(255.0) as u8;
                let bb = (138.0f32 * 1.12).min(255.0) as u8;
                let dx = (x as f32 - 80.0) / 18.0;
                let dy = (y as f32 - 30.0) / 16.0;
                let in_head = dx * dx + dy * dy <= 1.0;
                let tx = (x as f32 - 80.0) / 30.0;
                let ty = (y as f32 - 66.0) / 28.0;
                let in_body = tx * tx + ty * ty <= 1.0;
                if in_head {
                    gt[y * ew + x] = true;
                    frame[p] = 220; frame[p + 1] = 170; frame[p + 2] = 140;
                } else if in_body {
                    gt[y * ew + x] = true;
                    frame[p] = 35; frame[p + 1] = 85; frame[p + 2] = 145;
                } else {
                    frame[p] = br; frame[p + 1] = bg; frame[p + 2] = bb;
                }
                frame[p + 3] = 255;
            }
        }
        let mut eng = CutoutMatteEngine::new_fast(CutoutMatteMode::CleanPlateS3, false);
        eng.set_clean_plate(&plate, ew, eh);
        let out_cp = eng.estimate_matte(&frame, None, ew, eh);
        let (mut inter, mut uni) = (0usize, 0usize);
        for i in 0..(ew * eh) {
            let pred = out_cp.alpha[i] >= 0.5;
            if pred && gt[i] { inter += 1; }
            if pred || gt[i] { uni += 1; }
        }
        let iou_cp = inter as f32 / uni.max(1) as f32;
        assert!(iou_cp >= 0.92, "CleanPlate +12% drift IoU too low: {iou_cp:.3}");

        // 4. Multi-color room (bright window + dark shelf + beige wall) Zero-ML Adaptive IoU >= 0.80
        let mut mc_frame = vec![0u8; ew * eh * 4];
        for y in 0..eh {
            for x in 0..ew {
                let p = (y * ew + x) * 4;
                if gt[y * ew + x] {
                    mc_frame[p] = frame[p];
                    mc_frame[p + 1] = frame[p + 1];
                    mc_frame[p + 2] = frame[p + 2];
                } else if x < 38 {
                    // Bright cyan-white window
                    mc_frame[p] = 225; mc_frame[p + 1] = 240; mc_frame[p + 2] = 250;
                } else if x > 122 {
                    // Dark espresso shelf
                    mc_frame[p] = 36; mc_frame[p + 1] = 28; mc_frame[p + 2] = 24;
                } else {
                    // Warm beige wall
                    mc_frame[p] = 166; mc_frame[p + 1] = 156; mc_frame[p + 2] = 144;
                }
                mc_frame[p + 3] = 255;
            }
        }
        let mut eng_ad = CutoutMatteEngine::new_fast(CutoutMatteMode::PureGpuAdaptive, false);
        let out_ad = eng_ad.estimate_matte(&mc_frame, None, ew, eh);
        let (mut inter_a, mut uni_a) = (0usize, 0usize);
        for i in 0..(ew * eh) {
            let pred = out_ad.alpha[i] >= 0.5;
            if pred && gt[i] { inter_a += 1; }
            if pred || gt[i] { uni_a += 1; }
        }
        let iou_ad = inter_a as f32 / uni_a.max(1) as f32;
        assert!(iou_ad >= 0.80, "Adaptive multi-color room IoU too low: {iou_ad:.3}");
    }
}
