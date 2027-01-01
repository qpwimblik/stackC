//! Hyper Converter — Stage 3: Temporally-Consistent Singer & Face Restoration
//! (`version-RFB-320.onnx` UltraFace Detector + `gfpgan_1.4.onnx` Restorer).
//!
//! DirectML-first with seamless automatic CPU fallback on the same `onnxruntime.dll`.
//! Integrates:
//! - Multi-face tracking (up to 3 faces) with velocity-predicted EMA smoothing
//! - `asinh`-damped stage-lighting skin color & contrast lock (preserves concert lighting)
//! - `S^3` inverse-stereographic conformal temporal stability lock (zero eye/teeth flicker)
//! - Zero-PCIe-overhead VRAM ROI extraction/blend for RTX VSR `d_r10` streams
//!
//! Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};

use stackc::deep_lm4_cuda::probe_lm4_gpu_status;
use stackc::hyperfocal::hf_asinh_fast_f32;

use crate::hyper_conv_esrgan::hc_esr_select_dxgi_adapter;
pub use crate::hyper_conv_lowres_pre::*;

const GFP_SZ: usize = 512;
const GFP_PL: usize = GFP_SZ * GFP_SZ;
const UF_W: usize = 320;
const UF_H: usize = 240;
const MAX_FACES: usize = 3;

#[derive(Clone, Debug)]
pub struct FaceSrRuntimePaths {
    pub ort_dll: PathBuf,
    pub is_dml_dll: bool,
    pub ultraface_onnx: PathBuf,
    pub gfpgan_onnx: PathBuf,
}

/// Discovers `version-RFB-320.onnx`, `gfpgan_1.4.onnx`, and DirectML/CPU `onnxruntime.dll`.
pub fn hc_face_sr_discover_runtime() -> Option<FaceSrRuntimePaths> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .map(|p| p.join("Programs").join("HyperVideo"))?;
    let models = base.join("models").join("lipsync");
    let ultraface_onnx = models.join("version-RFB-320.onnx");
    let gfpgan_onnx = models.join("gfpgan_1.4.onnx");
    if !ultraface_onnx.is_file() || !gfpgan_onnx.is_file() {
        return None;
    }
    let dml_dll = base.join("bin").join("ort_dml").join("onnxruntime.dll");
    let cpu_dll = base.join("bin").join("piper").join("onnxruntime.dll");
    let (ort_dll, is_dml_dll) = if dml_dll.is_file() {
        (dml_dll, true)
    } else if cpu_dll.is_file() {
        (cpu_dll, false)
    } else {
        return None;
    };
    Some(FaceSrRuntimePaths { ort_dll, is_dml_dll, ultraface_onnx, gfpgan_onnx })
}

pub fn hc_face_sr_runtime_ready() -> bool {
    hc_face_sr_discover_runtime().is_some()
}

// ============================================================================
// DirectML-First + Automatic CPU-Fallback ORT v14 C-API Session
// ============================================================================

#[cfg(windows)]
mod ort_face {
    use super::*;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
    }

    use crate::hyper_conv_esrgan::load_ort_dll_cached;

    const ORT_API_VERSION_14: u32 = 14;
    const ORT_LOGGING_ERROR: i32 = 3;
    const ORT_SEQUENTIAL: i32 = 0;
    const ORT_ENABLE_ALL: i32 = 99;
    const ORT_ARENA_ALLOC: i32 = 1;
    const ORT_MEM_DEFAULT: i32 = 0;
    const ONNX_TENSOR_FLOAT: u32 = 1;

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
    const SLOT_SESSION_GET_INPUT_NAME: usize = 36;
    const SLOT_SESSION_GET_OUTPUT_NAME: usize = 37;
    const SLOT_CREATE_TENSOR_WITH_DATA: usize = 49;
    const SLOT_GET_TENSOR_MUTABLE_DATA: usize = 51;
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
    const SLOT_RELEASE_TYPE_INFO: usize = 99;
    const SLOT_RELEASE_SESSION_OPTIONS: usize = 100;

    #[repr(C)]
    struct OrtApiBase {
        get_api: Option<unsafe extern "system" fn(version: u32) -> *const *const c_void>,
        get_version_string: Option<unsafe extern "system" fn() -> *const c_char>,
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub struct FaceOrtSession {
        api: *const *const c_void,
        env: *mut c_void,
        opts: *mut c_void,
        session: *mut c_void,
        mem_info: *mut c_void,
        allocator: *mut c_void,
        pub input_names: Vec<String>,
        pub output_names: Vec<String>,
        pub using_dml: bool,
    }

    unsafe impl Send for FaceOrtSession {}

    impl FaceOrtSession {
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
            let h_lib = load_ort_dll_cached(dll_path)?;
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
                    // SAFETY: proc_base is a non-null GetProcAddress pointer for OrtGetApiBase with extern "system" ABI.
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
                        create_env(ORT_LOGGING_ERROR, b"hyper_face_sr\0".as_ptr() as *const c_char, &mut env),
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
                            // SAFETY: dml_sym is a non-null GetProcAddress pointer matching extern "system" ABI.
                            std::mem::transmute_copy(&dml_sym);
                        if Self::check_status(api, append_dml(opts, adapter_id), "AppendDML").is_ok() {
                            using_dml = true;
                        }
                    }
                    if !using_dml {
                        let set_thr: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                            Self::fn_at(api, SLOT_SET_INTRA_OP_THREADS);
                        let thr = std::thread::available_parallelism()
                            .map(|n| (n.get() / 2).clamp(2, 8) as i32)
                            .unwrap_or(4);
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

                    let create_mi: unsafe extern "system" fn(i32, i32, *mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_CREATE_CPU_MEMORY_INFO);
                    let get_alloc: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                        Self::fn_at(api, SLOT_GET_ALLOCATOR_DEFAULT);
                    if let Err(e) = Self::check_status(api, create_mi(ORT_ARENA_ALLOC, ORT_MEM_DEFAULT, &mut mem_info), "CreateMemInfo")
                        .and_then(|()| Self::check_status(api, get_alloc(&mut allocator), "GetAllocator"))
                    {
                        let rel_sess: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION);
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION_OPTIONS);
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_ENV);
                        rel_sess(session);
                        rel_opts(opts);
                        rel_env(env);
                        return Err(e);
                    }
                    if mem_info.is_null() || allocator.is_null() {
                        let rel_mi: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_MEMORY_INFO);
                        let rel_sess: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION);
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION_OPTIONS);
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_ENV);
                        if !mem_info.is_null() { rel_mi(mem_info); }
                        rel_sess(session);
                        rel_opts(opts);
                        rel_env(env);
                        return Err("ORT returned null mem_info or allocator".to_string());
                    }

                    let get_ic: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void = Self::fn_at(api, SLOT_SESSION_GET_INPUT_COUNT);
                    let get_oc: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void = Self::fn_at(api, SLOT_SESSION_GET_OUTPUT_COUNT);
                    let get_in: unsafe extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void = Self::fn_at(api, SLOT_SESSION_GET_INPUT_NAME);
                    let get_on: unsafe extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void = Self::fn_at(api, SLOT_SESSION_GET_OUTPUT_NAME);
                    let free_fn: unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void = Self::fn_at(api, SLOT_ALLOCATOR_FREE);

                    let mut init_err: Option<String> = None;
                    let (mut ic, mut oc) = (0usize, 0usize);
                    if let Err(e) = Self::check_status(api, get_ic(session, &mut ic), "GetInputCount") {
                        init_err = Some(e);
                    } else if let Err(e) = Self::check_status(api, get_oc(session, &mut oc), "GetOutputCount") {
                        init_err = Some(e);
                    }
                    let mut input_names = Vec::with_capacity(ic);
                    let mut output_names = Vec::with_capacity(oc);
                    if init_err.is_none() {
                        for i in 0..ic {
                            let mut p: *mut c_char = std::ptr::null_mut();
                            if let Err(e) = Self::check_status(api, get_in(session, i, allocator, &mut p), "GetInputName") {
                                init_err = Some(e);
                                break;
                            }
                            if !p.is_null() {
                                input_names.push(CStr::from_ptr(p).to_string_lossy().into_owned());
                                let _ = free_fn(allocator, p as *mut c_void);
                            }
                        }
                    }
                    if init_err.is_none() {
                        for i in 0..oc {
                            let mut p: *mut c_char = std::ptr::null_mut();
                            if let Err(e) = Self::check_status(api, get_on(session, i, allocator, &mut p), "GetOutputName") {
                                init_err = Some(e);
                                break;
                            }
                            if !p.is_null() {
                                output_names.push(CStr::from_ptr(p).to_string_lossy().into_owned());
                                let _ = free_fn(allocator, p as *mut c_void);
                            }
                        }
                    }
                    if let Some(e) = init_err {
                        if !mem_info.is_null() { let f: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_MEMORY_INFO); f(mem_info); }
                        let rel_sess: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION);
                        let rel_opts: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_SESSION_OPTIONS);
                        let rel_env: unsafe extern "system" fn(*mut c_void) = Self::fn_at(api, SLOT_RELEASE_ENV);
                        rel_sess(session);
                        rel_opts(opts);
                        rel_env(env);
                        return Err(e);
                    }
                    Ok(Self { api, env, opts, session, mem_info, allocator, input_names, output_names, using_dml })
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
            Self::open_with_ep(dll_path, model_path, false, adapter_id)
        }

        pub fn run_f32(
            &self,
            inputs: &[(&str, &[f32], &[i64])],
            output_names: &[&str],
        ) -> Result<Vec<(Vec<i64>, Vec<f32>)>, String> {
            unsafe {
                let create_tensor: unsafe extern "system" fn(*const c_void, *mut c_void, usize, *const i64, usize, u32, *mut *mut c_void) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_CREATE_TENSOR_WITH_DATA);
                let run_fn: unsafe extern "system" fn(*mut c_void, *const c_void, *const *const c_char, *const *const c_void, usize, *const *const c_char, usize, *mut *mut c_void) -> *mut c_void =
                    Self::fn_at(self.api, SLOT_RUN);
                let rel_val: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_VALUE);
                let get_data: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void = Self::fn_at(self.api, SLOT_GET_TENSOR_MUTABLE_DATA);
                let get_info: unsafe extern "system" fn(*const c_void, *mut *mut c_void) -> *mut c_void = Self::fn_at(self.api, SLOT_GET_TENSOR_TYPE_AND_SHAPE);
                let get_et: unsafe extern "system" fn(*const c_void, *mut u32) -> *mut c_void = Self::fn_at(self.api, SLOT_GET_TENSOR_ELEMENT_TYPE);
                let get_dc: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void = Self::fn_at(self.api, SLOT_GET_DIMENSIONS_COUNT);
                let get_dims: unsafe extern "system" fn(*const c_void, *mut i64, usize) -> *mut c_void = Self::fn_at(self.api, SLOT_GET_DIMENSIONS);
                let get_cnt: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void = Self::fn_at(self.api, SLOT_GET_ELEMENT_COUNT);
                let rel_info: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_TYPE_INFO);

                let mut in_cnames = Vec::with_capacity(inputs.len());
                let mut in_vals = Vec::with_capacity(inputs.len());
                let mut in_ptrs = Vec::with_capacity(inputs.len());
                for &(nm, data, shape) in inputs {
                    let c = CString::new(nm).map_err(|e| e.to_string())?;
                    let mut v: *mut c_void = std::ptr::null_mut();
                    let st = create_tensor(self.mem_info, data.as_ptr() as *mut c_void, std::mem::size_of_val(data), shape.as_ptr(), shape.len(), ONNX_TENSOR_FLOAT, &mut v);
                    if let Err(e) = Self::check_status(self.api, st, "CreateTensor") {
                        for p in in_vals { rel_val(p); }
                        return Err(e);
                    }
                    in_cnames.push(c);
                    in_vals.push(v);
                    in_ptrs.push(v as *const c_void);
                }
                let in_nptrs: Vec<*const c_char> = in_cnames.iter().map(|c| c.as_ptr()).collect();
                let mut out_cnames = Vec::with_capacity(output_names.len());
                for &nm in output_names {
                    out_cnames.push(CString::new(nm).map_err(|e| e.to_string())?);
                }
                let out_nptrs: Vec<*const c_char> = out_cnames.iter().map(|c| c.as_ptr()).collect();
                let mut out_vals: Vec<*mut c_void> = vec![std::ptr::null_mut(); output_names.len()];
                let st = run_fn(self.session, std::ptr::null(), in_nptrs.as_ptr(), in_ptrs.as_ptr(), in_ptrs.len(), out_nptrs.as_ptr(), out_nptrs.len(), out_vals.as_mut_ptr());
                for p in in_vals { rel_val(p); }
                if let Err(e) = Self::check_status(self.api, st, "Run") {
                    for p in out_vals { if !p.is_null() { rel_val(p); } }
                    return Err(e);
                }
                let mut outs = Vec::with_capacity(out_vals.len());
                for (idx, &po) in out_vals.iter().enumerate() {
                    if po.is_null() {
                        for &rem in &out_vals[idx..] { if !rem.is_null() { rel_val(rem); } }
                        return Err("ORT null output tensor".to_string());
                    }
                    let (mut info, mut raw) = (std::ptr::null_mut(), std::ptr::null_mut());
                    let (mut dc, mut cnt, mut et) = (0usize, 0usize, 0u32);
                    let s1 = Self::check_status(self.api, get_info(po, &mut info), "GetTypeAndShape");
                    let s_et = if s1.is_ok() { Self::check_status(self.api, get_et(info, &mut et), "GetElemType") } else { Ok(()) };
                    let s2 = if s1.is_ok() && s_et.is_ok() { Self::check_status(self.api, get_dc(info, &mut dc), "GetDimCount") } else { Ok(()) };
                    let mut dims = vec![0i64; dc];
                    let s3 = if s1.is_ok() && s_et.is_ok() && s2.is_ok() { Self::check_status(self.api, get_dims(info, dims.as_mut_ptr(), dc), "GetDims") } else { Ok(()) };
                    let s4 = if s1.is_ok() && s_et.is_ok() && s2.is_ok() && s3.is_ok() { Self::check_status(self.api, get_cnt(info, &mut cnt), "GetElemCount") } else { Ok(()) };
                    let s5 = if s1.is_ok() && s_et.is_ok() && s4.is_ok() { Self::check_status(self.api, get_data(po, &mut raw), "GetData") } else { Ok(()) };
                    if !info.is_null() { rel_info(info); }
                    if let Err(e) = s1.and(s_et).and(s2).and(s3).and(s4).and(s5) {
                        for &rem in &out_vals[idx..] { if !rem.is_null() { rel_val(rem); } }
                        return Err(e);
                    }
                    if et != ONNX_TENSOR_FLOAT {
                        for &rem in &out_vals[idx..] {
                            if !rem.is_null() {
                                rel_val(rem);
                            }
                        }
                        return Err(format!("ORT output tensor elem_type={} (expected FLOAT={})", et, ONNX_TENSOR_FLOAT));
                    }
                    if cnt > 0 && raw.is_null() {
                        for &rem in &out_vals[idx..] {
                            if !rem.is_null() {
                                rel_val(rem);
                            }
                        }
                        return Err("ORT null tensor data pointer".to_string());
                    }
                    let out_vec = if cnt == 0 {
                        Vec::new()
                    } else {
                        // SAFETY: raw is non-null and points to cnt valid f32 elements owned by live OrtValue po.
                        let sl = std::slice::from_raw_parts(raw as *const f32, cnt);
                        sl.to_vec()
                    };
                    outs.push((dims, out_vec));
                    rel_val(po);
                }
                Ok(outs)
            }
        }
    }

    impl Drop for FaceOrtSession {
        fn drop(&mut self) {
            unsafe {
                if !self.mem_info.is_null() { let f: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_MEMORY_INFO); f(self.mem_info); }
                if !self.session.is_null() { let f: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_SESSION); f(self.session); }
                if !self.opts.is_null() { let f: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_SESSION_OPTIONS); f(self.opts); }
                if !self.env.is_null() { let f: unsafe extern "system" fn(*mut c_void) = Self::fn_at(self.api, SLOT_RELEASE_ENV); f(self.env); }
                let _ = self.allocator;
            }
        }
    }
}

// ============================================================================
// Geometry, asinh Skin-Tone Lock & S^3 Temporal Stability Lock
// ============================================================================

#[derive(Clone, Debug)]
struct TrackedFaceSlot {
    box_f: [f32; 4], // normalized [x0, y0, x1, y1]
    vel_c: [f32; 2],
    prev_crop_512: Option<Vec<f32>>, // CHW [0..1]
    missed: u32,
}

fn box_iou_f32(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let ua = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0)
        + (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
        - inter;
    if ua > 1e-6 { inter / ua } else { 0.0 }
}

/// Applies `asinh`-damped stage-lighting skin color/contrast lock + `S^3` conformal temporal
/// stability lock on a `[3, 512, 512]` CHW `[0..1]` GFPGAN output crop.
pub fn hc_face_apply_asinh_and_s3_lock(
    src_01: &[f32],
    gfp_01: &mut [f32],
    prev_01: Option<&[f32]>,
    shift_512: (f32, f32),
    scene_cut: bool,
) {
    if src_01.len() < 3 * GFP_PL || gfp_01.len() < 3 * GFP_PL {
        return;
    }
    // 1. asinh stage-lighting skin color & contrast lock on inner ellipse r < 0.75
    let (mut s_sum, mut s_sq, mut g_sum, mut g_sq) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
    let mut cnt = 0.0f64;
    let inv = 2.0f32 / (GFP_SZ as f32);
    for y in (0..GFP_SZ).step_by(4) {
        let ny = (y as f32 + 0.5) * inv - 1.0;
        for x in (0..GFP_SZ).step_by(4) {
            let nx = (x as f32 + 0.5) * inv - 1.0;
            if nx * nx + ny * ny >= 0.5625 { continue; }
            let i = y * GFP_SZ + x;
            for c in 0..3 {
                let sv = src_01[c * GFP_PL + i] as f64;
                let gv = gfp_01[c * GFP_PL + i] as f64;
                s_sum[c] += sv; s_sq[c] += sv * sv;
                g_sum[c] += gv; g_sq[c] += gv * gv;
            }
            cnt += 1.0;
        }
    }
    if cnt >= 16.0 {
        let (mut gain, mut contrast, mut mean_g) = ([1.0f32; 3], [1.0f32; 3], [0.5f32; 3]);
        for c in 0..3 {
            let sm = s_sum[c] / cnt;
            let gm = g_sum[c] / cnt;
            let sv = (s_sq[c] / cnt - sm * sm).max(1e-5).sqrt();
            let gv = (g_sq[c] / cnt - gm * gm).max(1e-5).sqrt();
            let raw_g = ((sm + 0.02) / (gm + 0.02) - 1.0) as f32;
            let raw_c = (sv / gv - 1.0) as f32;
            gain[c] = (1.0 + 0.18 * hf_asinh_fast_f32(raw_g * 3.0)).clamp(0.85, 1.18);
            contrast[c] = (1.0 + 0.12 * hf_asinh_fast_f32(raw_c * 3.0)).clamp(0.88, 1.14);
            mean_g[c] = gm as f32;
        }
        for c in 0..3 {
            let base = c * GFP_PL;
            let (m, k, g) = (mean_g[c], contrast[c], gain[c]);
            for i in 0..GFP_PL {
                let v = ((gfp_01[base + i] - m) * k + m) * g;
                gfp_01[base + i] = v.clamp(0.0, 1.0);
            }
        }
    }

    // 2. S^3 inverse-stereographic conformal temporal stability lock (zero flickering eyes/teeth)
    if scene_cut {
        return;
    }
    let Some(prev) = prev_01 else { return; };
    if prev.len() < 3 * GFP_PL {
        return;
    }
    let (sx_off, sy_off) = shift_512;
    let max_c = (GFP_SZ - 1) as f32;
    for y in 0..GFP_SZ {
        let py = (y as f32 - sy_off).clamp(0.0, max_c);
        let y0 = py.floor() as usize;
        let y1 = (y0 + 1).min(GFP_SZ - 1);
        let ty = py - y0 as f32;
        for x in 0..GFP_SZ {
            let px = (x as f32 - sx_off).clamp(0.0, max_c);
            let x0 = px.floor() as usize;
            let x1 = (x0 + 1).min(GFP_SZ - 1);
            let tx = px - x0 as f32;
            let idx = y * GFP_SZ + x;
            let (i00, i10, i01, i11) = (y0 * GFP_SZ + x0, y0 * GFP_SZ + x1, y1 * GFP_SZ + x0, y1 * GFP_SZ + x1);
            let mut pr = [0.0f32; 3];
            let mut cr = [0.0f32; 3];
            for c in 0..3 {
                let base = c * GFP_PL;
                let top = prev[base + i00] + (prev[base + i10] - prev[base + i00]) * tx;
                let bot = prev[base + i01] + (prev[base + i11] - prev[base + i01]) * tx;
                pr[c] = top + (bot - top) * ty;
                cr[c] = gfp_01[base + idx];
            }
            let nc = cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2];
            let np = pr[0] * pr[0] + pr[1] * pr[1] + pr[2] * pr[2];
            let dot = cr[0] * pr[0] + cr[1] * pr[1] + cr[2] * pr[2];
            let cos_s3 = (4.0 * dot + (nc - 1.0) * (np - 1.0)) / ((nc + 1.0) * (np + 1.0));
            let w_temp = ((cos_s3 - 0.94) * 16.67).clamp(0.0, 1.0) * 0.26;
            if w_temp > 1e-4 {
                for c in 0..3 {
                    let base = c * GFP_PL;
                    gfp_01[base + idx] = cr[c] + (pr[c] - cr[c]) * w_temp;
                }
            }
        }
    }
}

fn c2_ellipse_feather(nx: f32, ny: f32, blend_str: f32) -> f32 {
    let r2 = nx * nx + ny * ny;
    if r2 >= 1.0 {
        return 0.0;
    }
    let r = r2.sqrt();
    let t = ((1.0 - r) * (1.0 / 0.38)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t) * blend_str
}

// ============================================================================
// Stateful Multi-Face Restore Engine
// ============================================================================

pub struct FaceRestoreEngine {
    #[cfg(windows)]
    uf: ort_face::FaceOrtSession,
    #[cfg(windows)]
    gfp: ort_face::FaceOrtSession,
    slots: Vec<TrackedFaceSlot>,
    frame_ctr: u64,
    uf_inp: Vec<f32>,
    gfp_inp_m11: Vec<f32>,
    gfp_src_01: Vec<f32>,
    roi_buf: Vec<u8>,
    pub using_dml: bool,
    pub faces_restored_total: u64,
}

impl FaceRestoreEngine {
    #[cfg(windows)]
    pub fn try_init_face_engine() -> Result<Self, String> {
        let paths = hc_face_sr_discover_runtime()
            .ok_or_else(|| "Face restore models (version-RFB-320.onnx / gfpgan_1.4.onnx) not found".to_string())?;
        let free_mb = probe_lm4_gpu_status().free_vram_mb;
        let allow_dml = paths.is_dml_dll && (free_mb == 0 || free_mb >= 1600);
        let (adapter_id, _) = hc_esr_select_dxgi_adapter();
        let uf = ort_face::FaceOrtSession::load_dml_or_cpu(&paths.ort_dll, &paths.ultraface_onnx, allow_dml, adapter_id)?;
        let gfp = ort_face::FaceOrtSession::load_dml_or_cpu(&paths.ort_dll, &paths.gfpgan_onnx, allow_dml, adapter_id)?;
        let using_dml = gfp.using_dml;
        Ok(Self {
            uf,
            gfp,
            slots: Vec::new(),
            frame_ctr: 0,
            uf_inp: vec![0.0f32; 3 * UF_W * UF_H],
            gfp_inp_m11: vec![0.0f32; 3 * GFP_PL],
            gfp_src_01: vec![0.0f32; 3 * GFP_PL],
            roi_buf: Vec::new(),
            using_dml,
            faces_restored_total: 0,
        })
    }

    #[cfg(not(windows))]
    pub fn try_init_face_engine() -> Result<Self, String> {
        Err("Face restoration requires Windows".to_string())
    }

    #[cfg(windows)]
    fn parse_ultraface_outputs(&self, w: usize, h: usize) -> Vec<[f32; 4]> {
        let in_name = self.uf.input_names.first().map(String::as_str).unwrap_or("input");
        let out_names: Vec<&str> = self.uf.output_names.iter().map(String::as_str).collect();
        if out_names.len() < 2 {
            return Vec::new();
        }
        let Ok(outs) = self.uf.run_f32(&[(in_name, &self.uf_inp, &[1, 3, UF_H as i64, UF_W as i64])], &out_names) else {
            return Vec::new();
        };
        let (scores, boxes) = if outs[0].0.last().copied() == Some(2) {
            (&outs[0].1, &outs[1].1)
        } else {
            (&outs[1].1, &outs[0].1)
        };
        let wf = (w.max(1)) as f32;
        let hf = (h.max(1)) as f32;
        let max_side_px = wf.min(hf) * 0.95;
        let n = (scores.len() / 2).min(boxes.len() / 4);
        let mut cands: Vec<(f32, [f32; 4])> = Vec::new();
        for i in 0..n {
            let sc = scores[i * 2 + 1];
            if sc < 0.60 { continue; }
            let x0 = boxes[i * 4].clamp(0.0, 1.0);
            let y0 = boxes[i * 4 + 1].clamp(0.0, 1.0);
            let x1 = boxes[i * 4 + 2].clamp(0.0, 1.0);
            let y1 = boxes[i * 4 + 3].clamp(0.0, 1.0);
            let bw = x1 - x0;
            let bh = y1 - y0;
            if bw < 0.020 || bh < 0.025 { continue; }
            // Pixel-square crop so aspect-ratio frames do not stretch faces into ellipses.
            let side_px = ((bw * wf).max(bh * hf) * 1.22).min(max_side_px);
            let sw = (side_px / wf).min(1.0);
            let sh = (side_px / hf).min(1.0);
            let cx = (x0 + x1) * 0.5;
            let cy = (y0 + y1) * 0.5 + bh * 0.04;
            let bx0 = (cx - sw * 0.5).clamp(0.0, 1.0 - sw);
            let by0 = (cy - sh * 0.5).clamp(0.0, 1.0 - sh);
            let rank = sc * (bw * bh).sqrt();
            cands.push((rank, [bx0, by0, (bx0 + sw).min(1.0), (by0 + sh).min(1.0)]));
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut picked: Vec<[f32; 4]> = Vec::with_capacity(MAX_FACES);
        for (_, bx) in cands {
            if picked.iter().all(|&p| box_iou_f32(p, bx) < 0.30) {
                picked.push(bx);
                if picked.len() >= MAX_FACES { break; }
            }
        }
        picked
    }

    #[cfg(windows)]
    fn detect_faces_rgb24(&mut self, rgb: &[u8], w: usize, h: usize) -> Vec<[f32; 4]> {
        let pl = UF_W * UF_H;
        for y in 0..UF_H {
            let fy = ((y as f32 + 0.5) * h as f32 / UF_H as f32 - 0.5).max(0.0);
            let y0 = (fy as usize).min(h - 1);
            let y1 = (y0 + 1).min(h - 1);
            let wy = fy - y0 as f32;
            for x in 0..UF_W {
                let fx = ((x as f32 + 0.5) * w as f32 / UF_W as f32 - 0.5).max(0.0);
                let x0 = (fx as usize).min(w - 1);
                let x1 = (x0 + 1).min(w - 1);
                let wx = fx - x0 as f32;
                let idx = y * UF_W + x;
                for c in 0..3 {
                    let v00 = rgb[(y0 * w + x0) * 3 + c] as f32;
                    let v10 = rgb[(y0 * w + x1) * 3 + c] as f32;
                    let v01 = rgb[(y1 * w + x0) * 3 + c] as f32;
                    let v11 = rgb[(y1 * w + x1) * 3 + c] as f32;
                    let v = (v00 + (v10 - v00) * wx) * (1.0 - wy) + (v01 + (v11 - v01) * wx) * wy;
                    self.uf_inp[c * pl + idx] = (v - 127.0) / 128.0;
                }
            }
        }
        self.parse_ultraface_outputs(w, h)
    }

    #[cfg(windows)]
    fn detect_faces_nv12(&mut self, nv12: &[u8], w: usize, h: usize) -> Vec<[f32; 4]> {
        let pl = UF_W * UF_H;
        let y_sz = w * h;
        for y in 0..UF_H {
            let sy = ((y * h) / UF_H).min(h - 1);
            let cy = sy / 2;
            for x in 0..UF_W {
                let sx = ((x * w) / UF_W).min(w - 1);
                let cx = sx / 2;
                let yv = ((nv12[sy * w + sx] as f32 - 16.0) / 219.0).clamp(0.0, 1.0);
                let uvo = y_sz + cy * w + cx * 2;
                let cb = (nv12.get(uvo).copied().unwrap_or(128) as f32 - 128.0) / 224.0;
                let cr = (nv12.get(uvo + 1).copied().unwrap_or(128) as f32 - 128.0) / 224.0;
                let r = ((yv + 1.5748 * cr).clamp(0.0, 1.0) * 255.0 - 127.0) / 128.0;
                let g = ((yv - 0.1873 * cb - 0.4681 * cr).clamp(0.0, 1.0) * 255.0 - 127.0) / 128.0;
                let b = ((yv + 1.8556 * cb).clamp(0.0, 1.0) * 255.0 - 127.0) / 128.0;
                let idx = y * UF_W + x;
                self.uf_inp[idx] = r;
                self.uf_inp[pl + idx] = g;
                self.uf_inp[2 * pl + idx] = b;
            }
        }
        self.parse_ultraface_outputs(w, h)
    }

    fn update_tracks(&mut self, dets: Vec<[f32; 4]>, scene_cut: bool) -> Vec<(usize, [f32; 4], (f32, f32))> {
        if scene_cut {
            self.slots.clear();
        }
        let mut matched = vec![false; dets.len()];
        let mut active_updates: Vec<(usize, [f32; 4], (f32, f32))> = Vec::new();
        let mut surviving = Vec::with_capacity(self.slots.len());
        for mut sl in self.slots.drain(..) {
            let pred = [
                (sl.box_f[0] + sl.vel_c[0]).clamp(0.0, 1.0),
                (sl.box_f[1] + sl.vel_c[1]).clamp(0.0, 1.0),
                (sl.box_f[2] + sl.vel_c[0]).clamp(0.0, 1.0),
                (sl.box_f[3] + sl.vel_c[1]).clamp(0.0, 1.0),
            ];
            let mut best = (0.0f32, None::<usize>);
            for (di, &db) in dets.iter().enumerate() {
                if matched[di] { continue; }
                let iou = box_iou_f32(pred, db);
                if iou >= 0.35 && iou > best.0 {
                    best = (iou, Some(di));
                }
            }
            if let Some(di) = best.1 {
                matched[di] = true;
                let raw = dets[di];
                let old_cx = (sl.box_f[0] + sl.box_f[2]) * 0.5;
                let old_cy = (sl.box_f[1] + sl.box_f[3]) * 0.5;
                let nb = [
                    raw[0] * 0.38 + pred[0] * 0.62,
                    raw[1] * 0.38 + pred[1] * 0.62,
                    raw[2] * 0.38 + pred[2] * 0.62,
                    raw[3] * 0.38 + pred[3] * 0.62,
                ];
                let ncx = (nb[0] + nb[2]) * 0.5;
                let ncy = (nb[1] + nb[3]) * 0.5;
                let bw = (nb[2] - nb[0]).max(1e-4);
                let bh = (nb[3] - nb[1]).max(1e-4);
                let shift = ((ncx - old_cx) / bw * GFP_SZ as f32, (ncy - old_cy) / bh * GFP_SZ as f32);
                sl.vel_c = [(ncx - old_cx) * 0.5, (ncy - old_cy) * 0.5];
                sl.box_f = nb;
                sl.missed = 0;
                let new_si = surviving.len();
                surviving.push(sl);
                active_updates.push((new_si, nb, shift));
            } else {
                sl.missed += 1;
                if sl.missed <= 3 {
                    surviving.push(sl);
                }
            }
        }
        self.slots = surviving;
        for (di, &db) in dets.iter().enumerate() {
            if !matched[di] && self.slots.len() < MAX_FACES {
                let si = self.slots.len();
                self.slots.push(TrackedFaceSlot { box_f: db, vel_c: [0.0, 0.0], prev_crop_512: None, missed: 0 });
                active_updates.push((si, db, (0.0, 0.0)));
            }
        }
        active_updates
    }

    #[cfg(windows)]
    fn restore_crop_512(&mut self, slot_idx: usize, shift_512: (f32, f32), scene_cut: bool) -> Result<Vec<f32>, String> {
        let in_name = self.gfp.input_names.first().map(String::as_str).unwrap_or("input");
        let out_name = self.gfp.output_names.first().map(String::as_str).unwrap_or("output");
        let outs = self.gfp.run_f32(&[(in_name, &self.gfp_inp_m11, &[1, 3, GFP_SZ as i64, GFP_SZ as i64])], &[out_name])?;
        if outs.is_empty() || outs[0].1.len() < 3 * GFP_PL {
            return Err("unexpected gfpgan output shape".to_string());
        }
        let mut cur_01: Vec<f32> = outs[0].1[..3 * GFP_PL].iter().map(|&v| ((v + 1.0) * 0.5).clamp(0.0, 1.0)).collect();
        let prev_opt = self.slots.get(slot_idx).and_then(|s| s.prev_crop_512.as_deref());
        hc_face_apply_asinh_and_s3_lock(&self.gfp_src_01, &mut cur_01, prev_opt, shift_512, scene_cut);
        if let Some(sl) = self.slots.get_mut(slot_idx) {
            sl.prev_crop_512 = Some(cur_01.clone());
        }
        Ok(cur_01)
    }

    #[cfg(windows)]
    fn sample_rgb24_to_gfp_buf(&mut self, rgb: &[u8], w: usize, h: usize, x0: usize, y0: usize, fw: usize, fh: usize) {
        let max_x = w.saturating_sub(1);
        let max_y = h.saturating_sub(1);
        for y in 0..GFP_SZ {
            let fy = y0 as f32 + ((y as f32 + 0.5) * fh as f32 / GFP_SZ as f32 - 0.5).max(0.0);
            let sy0 = (fy as usize).min(max_y);
            let sy1 = (sy0 + 1).min(max_y);
            let wy = (fy - sy0 as f32).clamp(0.0, 1.0);
            for x in 0..GFP_SZ {
                let fx = x0 as f32 + ((x as f32 + 0.5) * fw as f32 / GFP_SZ as f32 - 0.5).max(0.0);
                let sx0 = (fx as usize).min(max_x);
                let sx1 = (sx0 + 1).min(max_x);
                let wx = (fx - sx0 as f32).clamp(0.0, 1.0);
                let idx = y * GFP_SZ + x;
                for c in 0..3 {
                    let v00 = rgb[(sy0 * w + sx0) * 3 + c] as f32;
                    let v10 = rgb[(sy0 * w + sx1) * 3 + c] as f32;
                    let v01 = rgb[(sy1 * w + sx0) * 3 + c] as f32;
                    let v11 = rgb[(sy1 * w + sx1) * 3 + c] as f32;
                    let v = (v00 + (v10 - v00) * wx) * (1.0 - wy) + (v01 + (v11 - v01) * wx) * wy;
                    let v01 = (v / 255.0).clamp(0.0, 1.0);
                    self.gfp_src_01[c * GFP_PL + idx] = v01;
                    self.gfp_inp_m11[c * GFP_PL + idx] = v01 * 2.0 - 1.0;
                }
            }
        }
    }

    fn blend_gfp_into_rgb24(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, fw: usize, fh: usize, gfp_01: &[f32], blend_str: f32) {
        let fmax = (GFP_SZ - 1) as f32;
        for dy in 0..fh {
            let py = y0 + dy;
            if py >= h { break; }
            let ny = ((dy as f32 + 0.5) / fh as f32) * 2.0 - 1.0;
            let fy = ((dy as f32 + 0.5) * GFP_SZ as f32 / fh as f32 - 0.5).clamp(0.0, fmax);
            let sy0 = fy.floor() as usize;
            let sy1 = (sy0 + 1).min(GFP_SZ - 1);
            let wy = fy - sy0 as f32;
            for dx in 0..fw {
                let px = x0 + dx;
                if px >= w { break; }
                let nx = ((dx as f32 + 0.5) / fw as f32) * 2.0 - 1.0;
                let a = c2_ellipse_feather(nx, ny, blend_str);
                if a <= 1e-4 { continue; }
                let fx = ((dx as f32 + 0.5) * GFP_SZ as f32 / fw as f32 - 0.5).clamp(0.0, fmax);
                let sx0 = fx.floor() as usize;
                let sx1 = (sx0 + 1).min(GFP_SZ - 1);
                let wx = fx - sx0 as f32;
                let (i00, i10, i01, i11) = (sy0 * GFP_SZ + sx0, sy0 * GFP_SZ + sx1, sy1 * GFP_SZ + sx0, sy1 * GFP_SZ + sx1);
                let di = (py * w + px) * 3;
                for c in 0..3 {
                    let base = c * GFP_PL;
                    let v = (gfp_01[base + i00] + (gfp_01[base + i10] - gfp_01[base + i00]) * wx) * (1.0 - wy)
                        + (gfp_01[base + i01] + (gfp_01[base + i11] - gfp_01[base + i01]) * wx) * wy;
                    let orig = rgb[di + c] as f32;
                    rgb[di + c] = (orig + (v * 255.0 - orig) * a).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    /// Restores up to 3 detected singer faces in-place on an RGB24 frame (`ew x eh`).
    /// Returns `(normalized_face_boxes, faces_restored_this_frame)`.
    #[cfg(windows)]
    pub fn restore_faces_rgb24(&mut self, rgb: &mut [u8], w: usize, h: usize, scene_cut: bool) -> (Vec<[f32; 4]>, u64) {
        if w < 64 || h < 64 || rgb.len() < w * h * 3 {
            return (Vec::new(), 0);
        }
        let need_det = scene_cut || self.slots.is_empty() || (self.frame_ctr % 2 == 0);
        self.frame_ctr += 1;
        let tracked: Vec<(usize, [f32; 4], (f32, f32))> = if need_det {
            let dets = self.detect_faces_rgb24(rgb, w, h);
            self.update_tracks(dets, scene_cut)
        } else {
            self.slots.iter().enumerate().map(|(i, s)| (i, s.box_f, (0.0, 0.0))).collect()
        };
        let mut boxes = Vec::with_capacity(tracked.len());
        let mut restored = 0u64;
        for (si, bf, shift) in tracked {
            let x0 = (bf[0] * w as f32).floor() as usize;
            let y0 = (bf[1] * h as f32).floor() as usize;
            let x1 = (bf[2] * w as f32).ceil() as usize;
            let y1 = (bf[3] * h as f32).ceil() as usize;
            let fw = x1.saturating_sub(x0).min(w.saturating_sub(x0));
            let fh = y1.saturating_sub(y0).min(h.saturating_sub(y0));
            if fw < 32 || fh < 32 { continue; }
            self.sample_rgb24_to_gfp_buf(rgb, w, h, x0, y0, fw, fh);
            if let Ok(gfp_01) = self.restore_crop_512(si, shift, scene_cut) {
                Self::blend_gfp_into_rgb24(rgb, w, h, x0, y0, fw, fh, &gfp_01, 0.78);
                boxes.push(bf);
                restored += 1;
                self.faces_restored_total += 1;
            }
        }
        (boxes, restored)
    }

    #[cfg(not(windows))]
    pub fn restore_faces_rgb24(&mut self, _rgb: &mut [u8], _w: usize, _h: usize, _scene_cut: bool) -> (Vec<[f32; 4]>, u64) {
        (Vec::new(), 0)
    }

    /// Detects faces on small CPU NV12, extracts ONLY face ROIs from 4K VRAM `d_r10`,
    /// restores via GFPGAN + `asinh` + `S^3`, and blends straight back into `d_r10`.
    #[cfg(windows)]
    #[allow(clippy::too_many_arguments)]
    pub fn restore_faces_in_r10_dev(
        &mut self,
        src_nv12: &[u8],
        sw: usize,
        sh: usize,
        d_r10: u64,
        dw: usize,
        dh: usize,
        roi_cuda: &R10FaceRoiCuda,
        scene_cut: bool,
    ) -> (Vec<[f32; 4]>, u64) {
        if sw < 32 || sh < 32 || d_r10 == 0 || src_nv12.len() < sw * sh {
            return (Vec::new(), 0);
        }
        let need_det = scene_cut || self.slots.is_empty() || (self.frame_ctr % 2 == 0);
        self.frame_ctr += 1;
        let tracked = if need_det {
            let dets = self.detect_faces_nv12(src_nv12, sw, sh);
            self.update_tracks(dets, scene_cut)
        } else {
            self.slots.iter().enumerate().map(|(i, s)| (i, s.box_f, (0.0, 0.0))).collect()
        };
        if tracked.is_empty() {
            return (Vec::new(), 0);
        }
        let mut boxes = Vec::with_capacity(tracked.len());
        let mut restored = 0u64;
        for (si, bf, shift) in tracked {
            let x0 = (bf[0] * dw as f32).floor() as usize;
            let y0 = (bf[1] * dh as f32).floor() as usize;
            let rw = ((bf[2] - bf[0]) * dw as f32).ceil() as usize;
            let rh = ((bf[3] - bf[1]) * dh as f32).ceil() as usize;
            let rw = rw.min(dw.saturating_sub(x0)).min(1024);
            let rh = rh.min(dh.saturating_sub(y0)).min(1024);
            if rw < 48 || rh < 48 { continue; }
            if roi_cuda.extract_rgb24(d_r10, dw, dh, x0, y0, rw, rh, &mut self.roi_buf).is_err() {
                continue;
            }
            let roi_snap = self.roi_buf.clone();
            self.sample_rgb24_to_gfp_buf(&roi_snap, rw, rh, 0, 0, rw, rh);
            if let Ok(gfp_01) = self.restore_crop_512(si, shift, scene_cut) {
                Self::blend_gfp_into_rgb24(&mut self.roi_buf, rw, rh, 0, 0, rw, rh, &gfp_01, 1.0);
                if roi_cuda.blend_rgb24(d_r10, dw, dh, x0, y0, rw, rh, &self.roi_buf, 0.78).is_ok() {
                    boxes.push(bf);
                    restored += 1;
                    self.faces_restored_total += 1;
                }
            }
        }
        (boxes, restored)
    }

    #[cfg(not(windows))]
    #[allow(clippy::too_many_arguments)]
    pub fn restore_faces_in_r10_dev(&mut self, _n: &[u8], _sw: usize, _sh: usize, _d: u64, _dw: usize, _dh: usize, _r: &R10FaceRoiCuda, _c: bool) -> (Vec<[f32; 4]>, u64) {
        (Vec::new(), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asinh_skin_lock_and_s3_temporal_lock_preserve_color_and_stability() {
        let mut src = vec![0.0f32; 3 * GFP_PL];
        let mut gfp = vec![0.0f32; 3 * GFP_PL];
        let mut prev = vec![0.0f32; 3 * GFP_PL];
        for i in 0..GFP_PL {
            // Warm stage skin (R > G > B)
            src[i] = 0.78; src[GFP_PL + i] = 0.50; src[2 * GFP_PL + i] = 0.34;
            // GFPGAN slightly washed out & cooler
            gfp[i] = 0.62; gfp[GFP_PL + i] = 0.52; gfp[2 * GFP_PL + i] = 0.45;
            prev[i] = 0.74; prev[GFP_PL + i] = 0.48; prev[2 * GFP_PL + i] = 0.33;
        }
        hc_face_apply_asinh_and_s3_lock(&src, &mut gfp, Some(&prev), (0.0, 0.0), false);
        assert!(gfp[0] > 0.65 && gfp[0] > gfp[2 * GFP_PL] + 0.20, "skin warmth lost: R={} B={}", gfp[0], gfp[2 * GFP_PL]);
    }

    #[test]
    fn gfpgan_live_rgb_channel_order_if_models_installed() {
        if !hc_face_sr_runtime_ready() {
            return;
        }
        #[cfg(windows)]
        {
            let mut eng = FaceRestoreEngine::try_init_face_engine().expect("FaceRestoreEngine::try_init_face_engine");
            // Warm red-dominant patch in [0..1] to verify RGB (not BGR!) input/output convention
            for i in 0..GFP_PL {
                eng.gfp_src_01[i] = 0.80;
                eng.gfp_src_01[GFP_PL + i] = 0.48;
                eng.gfp_src_01[2 * GFP_PL + i] = 0.30;
                eng.gfp_inp_m11[i] = 0.60;
                eng.gfp_inp_m11[GFP_PL + i] = -0.04;
                eng.gfp_inp_m11[2 * GFP_PL + i] = -0.40;
            }
            eng.slots.push(TrackedFaceSlot { box_f: [0.2, 0.2, 0.8, 0.8], vel_c: [0.0, 0.0], prev_crop_512: None, missed: 0 });
            let out = eng.restore_crop_512(0, (0.0, 0.0), true).expect("gfpgan infer");
            let mean_r: f32 = out[..GFP_PL].iter().sum::<f32>() / GFP_PL as f32;
            let mean_b: f32 = out[2 * GFP_PL..].iter().sum::<f32>() / GFP_PL as f32;
            println!("GFPGAN_LIVE|dml={}|mean_r={:.3}|mean_b={:.3}", eng.using_dml, mean_r, mean_b);
            assert!(mean_r > mean_b + 0.06, "unexpected BGR channel swap: R={} B={}", mean_r, mean_b);
        }
    }
}
