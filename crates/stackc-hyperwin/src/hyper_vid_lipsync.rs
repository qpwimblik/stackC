//! Hyper Video Lip-Sync — Stage 4: Pure-Rust Dynamic `onnxruntime.dll` (v1.14 C-API FFI)
//! `version-RFB-320.onnx` UltraFace Detector + `wav2lip_gan_96.onnx` Accurate Audio-Driven
//! Mouth/Lip-Sync Pass + 80-Band Log-Mel Spectrogram Extractor.
//!
//! Compact leaf module (`fan_out = 4` -> `stackc::hyperfocal`, `crate::hyper_conv_media`,
//! `crate::hyper_vid_runtime`, `crate::hyper_vid_speech`, `cycles = 0`, zero external crates,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`).

use std::ffi::{c_char, c_void, CStr, CString};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use stackc::hyperfocal::hf_asinh_fast_f32;

use crate::hyper_conv_media::{discover_media_tools, probe_media};
use crate::hyper_vid_runtime::HyperVideoRuntimePaths;
use crate::hyper_vid_speech::{hv_sp_read_wav_mono_f32, FrameViseme};

pub const HV_LS_WAV2LIP_FILE: &str = "wav2lip_gan_96.onnx";
pub const HV_LS_ULTRAFACE_FILE: &str = "version-RFB-320.onnx";
pub const HV_LS_GFPGAN_FILE: &str = "gfpgan_1.4.onnx";
pub const HV_LS_MEL_BANDS: usize = 80;
pub const HV_LS_MEL_WINDOW: usize = 16;
pub const HV_LS_FACE_SIZE: usize = 96;

pub fn hv_ls_model_paths(paths: &HyperVideoRuntimePaths) -> (PathBuf, PathBuf) {
    let dir = paths.root_dir.join("models").join("lipsync");
    (dir.join(HV_LS_WAV2LIP_FILE), dir.join(HV_LS_ULTRAFACE_FILE))
}

pub fn hv_ls_gfpgan_path(paths: &HyperVideoRuntimePaths) -> PathBuf {
    paths.root_dir.join("models").join("lipsync").join(HV_LS_GFPGAN_FILE)
}

#[derive(Clone, Copy, Debug)]
pub struct LipSyncOptions {
    pub enable_vad_gate: bool,
    pub enable_gfpgan: bool,
    pub speaker_slot: usize,
}

impl Default for LipSyncOptions {
    fn default() -> Self {
        Self {
            enable_vad_gate: true,
            enable_gfpgan: true,
            speaker_slot: 0,
        }
    }
}

// ============================================================================
// 1. Pure-Rust 80-Band Log-Mel Spectrogram (Wav2Lip 16 kHz Spec)
// ============================================================================

fn hv_ls_fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / (len as f32);
        let (wl_re, wl_im) = (ang.cos(), ang.sin());
        let mut i = 0usize;
        while i < n {
            let (mut w_re, mut w_im) = (1.0f32, 0.0f32);
            for k in 0..(len / 2) {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + len / 2] * w_re - im[i + k + len / 2] * w_im;
                let v_im = re[i + k + len / 2] * w_im + im[i + k + len / 2] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + len / 2] = u_re - v_re;
                im[i + k + len / 2] = u_im - v_im;
                let nw_re = w_re * wl_re - w_im * wl_im;
                w_im = w_re * wl_im + w_im * wl_re;
                w_re = nw_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn hv_ls_hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn hv_ls_mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn hv_ls_build_mel_bank(fft_size: usize, sr: f32) -> Vec<Vec<(usize, f32)>> {
    let n_freqs = fft_size / 2 + 1;
    let m_min = hv_ls_hz_to_mel(55.0);
    let m_max = hv_ls_hz_to_mel(7600.0);
    let mut pts = [0.0f32; HV_LS_MEL_BANDS + 2];
    for (i, p) in pts.iter_mut().enumerate() {
        let m = m_min + (m_max - m_min) * (i as f32 / (HV_LS_MEL_BANDS + 1) as f32);
        *p = hv_ls_mel_to_hz(m);
    }
    let mut bank = Vec::with_capacity(HV_LS_MEL_BANDS);
    for b in 0..HV_LS_MEL_BANDS {
        let (f0, f1, f2) = (pts[b], pts[b + 1], pts[b + 2]);
        let mut weights = Vec::new();
        for k in 0..n_freqs {
            let hz = (k as f32) * sr / (fft_size as f32);
            let w = if hz >= f0 && hz <= f1 && f1 > f0 {
                (hz - f0) / (f1 - f0)
            } else if hz > f1 && hz <= f2 && f2 > f1 {
                (f2 - hz) / (f2 - f1)
            } else {
                0.0
            };
            if w > 1e-6 {
                weights.push((k, w));
            }
        }
        bank.push(weights);
    }
    bank
}

/// Computes Wav2Lip-compatible 80-band log-mel frames (`80` frames/sec @ `16 kHz`).
pub fn hv_ls_compute_wav2lip_mel_16k(mono_16k: &[f32]) -> Vec<[f32; HV_LS_MEL_BANDS]> {
    const N_WIN: usize = 800;
    const HOP: usize = 200;
    const N_FFT: usize = 1024;
    if mono_16k.len() < 4 {
        return vec![[-4.0; HV_LS_MEL_BANDS]; HV_LS_MEL_WINDOW];
    }
    let mut pe = Vec::with_capacity(mono_16k.len());
    pe.push(mono_16k[0]);
    for i in 1..mono_16k.len() {
        pe.push(mono_16k[i] - 0.97 * mono_16k[i - 1]);
    }
    let mut hann = [0.0f32; N_WIN];
    for (i, h) in hann.iter_mut().enumerate() {
        *h = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32) / (N_WIN as f32)).cos();
    }
    let bank = hv_ls_build_mel_bank(N_FFT, 16_000.0);
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];
    let mut frames = Vec::new();
    let pad = N_WIN / 2;
    let total_steps = (pe.len() / HOP).max(1);

    for step in 0..total_steps {
        let center = step * HOP;
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..N_WIN {
            let si = center as isize + i as isize - pad as isize;
            if si >= 0 && (si as usize) < pe.len() {
                re[i] = pe[si as usize] * hann[i];
            }
        }
        hv_ls_fft_radix2(&mut re, &mut im);
        let mut mel = [-4.0f32; HV_LS_MEL_BANDS];
        for (b, weights) in bank.iter().enumerate() {
            let mut acc = 0.0f32;
            for &(k, w) in weights {
                let mag = (re[k] * re[k] + im[k] * im[k]).sqrt();
                acc += mag * w;
            }
            let db = 20.0 * acc.max(1e-5).log10() - 20.0;
            // Wav2Lip symmetric normalization into [-4.0, 4.0]
            let norm = (2.0 * 4.0 * ((db + 100.0) / 100.0) - 4.0).clamp(-4.0, 4.0);
            mel[b] = if norm.is_finite() { norm } else { -4.0 };
        }
        frames.push(mel);
    }
    frames
}

/// Packs a `[1, 1, 80, 16]` mel chunk aligned to `frame_idx` at video `fps`.
pub fn hv_ls_slice_mel_16(
    mels: &[[f32; HV_LS_MEL_BANDS]],
    frame_idx: usize,
    fps: u32,
) -> [f32; HV_LS_MEL_BANDS * HV_LS_MEL_WINDOW] {
    let mut out = [-4.0f32; HV_LS_MEL_BANDS * HV_LS_MEL_WINDOW];
    if mels.is_empty() {
        return out;
    }
    let start = ((80.0 / (fps.max(1) as f64)) * (frame_idx as f64)).floor() as usize;
    let max_start = mels.len().saturating_sub(HV_LS_MEL_WINDOW);
    let s0 = start.min(max_start);
    for b in 0..HV_LS_MEL_BANDS {
        for t in 0..HV_LS_MEL_WINDOW {
            let mi = (s0 + t).min(mels.len() - 1);
            out[b * HV_LS_MEL_WINDOW + t] = mels[mi][b];
        }
    }
    out
}

// ============================================================================
// 2. Dynamic Windows `onnxruntime.dll` v1.14 C-API FFI
// ============================================================================

#[cfg(windows)]
mod ort_ffi {
    use super::*;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(lpLibFileName: *const u16, hFile: isize, dwFlags: u32) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    const ORT_API_VERSION_14: u32 = 14;
    const ONNX_FLOAT: u32 = 1;
    const ORT_LOGGING_ERROR: i32 = 3;
    const ORT_ARENA_ALLOC: i32 = 1;
    const ORT_MEM_DEFAULT: i32 = 0;

    #[repr(C)]
    struct OrtApiBase {
        get_api: Option<unsafe extern "system" fn(version: u32) -> *const *const c_void>,
        get_version_string: Option<unsafe extern "system" fn() -> *const c_char>,
    }

    fn hv_ls_to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub struct HvOrtSession {
        api: *const *const c_void,
        env: *mut c_void,
        opts: *mut c_void,
        session: *mut c_void,
        mem_info: *mut c_void,
        allocator: *mut c_void,
        pub input_names: Vec<String>,
        pub output_names: Vec<String>,
    }

    impl HvOrtSession {
        fn slot(&self, idx: usize) -> *const c_void {
            unsafe { *self.api.add(idx) }
        }

        /// Loads a typed function pointer from the verified `OrtApi v1.14.1` vtable slot.
        /// # Safety
        /// Caller must pass a valid `OrtApi v1.14.1` slot index and matching `extern "system" fn` type.
        unsafe fn fn_slot<T: Copy>(&self, idx: usize) -> T {
            let p = self.slot(idx);
            // SAFETY: Caller guarantees `idx` and `T` match the verified OrtApi v1.14.1 table entry.
            std::mem::transmute_copy(&p)
        }

        fn check_status(&self, st: *mut c_void, ctx: &str) -> Result<(), String> {
            if st.is_null() {
                return Ok(());
            }
            let msg = unsafe {
                let get_msg: unsafe extern "system" fn(*const c_void) -> *const c_char =
                    self.fn_slot(2);
                let rel_st: unsafe extern "system" fn(*mut c_void) =
                    self.fn_slot(93);
                let p = get_msg(st);
                let s = if p.is_null() {
                    "unknown ORT error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                };
                rel_st(st);
                s
            };
            Err(format!("ORT {} failed: {}", ctx, msg))
        }

        pub fn hv_ls_load(dll_path: &Path, model_path: &Path, threads: i32) -> Result<Self, String> {
            // Never FreeLibrary(onnxruntime.dll) — its threadpool may stay live across sessions.
            let dll_w = hv_ls_to_wide(&dll_path.to_string_lossy());
            const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
            // SAFETY: NUL-terminated wide absolute DLL path; altered search path resolves sibling providers.
            let h_lib = unsafe { LoadLibraryExW(dll_w.as_ptr(), 0, LOAD_WITH_ALTERED_SEARCH_PATH) };
            if h_lib == 0 {
                return Err(format!("LoadLibraryExW failed for {}", dll_path.display()));
            }
            let sym = b"OrtGetApiBase\0";
            let proc = unsafe { GetProcAddress(h_lib, sym.as_ptr()) };
            if proc.is_null() {
                return Err("OrtGetApiBase not found in onnxruntime.dll".to_string());
            }
            let api = unsafe {
                let get_base: unsafe extern "system" fn() -> *const OrtApiBase =
                    // SAFETY: OrtGetApiBase symbol in onnxruntime.dll returns a non-owned static OrtApiBase*.
                    std::mem::transmute_copy(&proc);
                let base = get_base();
                if base.is_null() {
                    return Err("OrtGetApiBase returned null".to_string());
                }
                let Some(f) = (*base).get_api else {
                    return Err("OrtApiBase::GetApi null".to_string());
                };
                let p = f(ORT_API_VERSION_14);
                if p.is_null() {
                    return Err("OrtApiBase::GetApi(14) returned null".to_string());
                }
                p
            };

            let mut s = Self {
                api,
                env: std::ptr::null_mut(),
                opts: std::ptr::null_mut(),
                session: std::ptr::null_mut(),
                mem_info: std::ptr::null_mut(),
                allocator: std::ptr::null_mut(),
                input_names: Vec::new(),
                output_names: Vec::new(),
            };

            let log_id = CString::new("HyperVideoLS").map_err(|e| e.to_string())?;
            unsafe {
                let create_env: unsafe extern "system" fn(i32, *const c_char, *mut *mut c_void) -> *mut c_void =
                    s.fn_slot(3);
                let st_env = create_env(ORT_LOGGING_ERROR, log_id.as_ptr(), &mut s.env);
                s.check_status(st_env, "CreateEnv")?;

                let create_opts: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                    s.fn_slot(10);
                let st_opts = create_opts(&mut s.opts);
                s.check_status(st_opts, "CreateSessionOptions")?;

                let set_opt: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                    s.fn_slot(23);
                let st_opt = set_opt(s.opts, 99);
                let _ = s.check_status(st_opt, "SetGraphOptLevel");

                let set_thr: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void =
                    s.fn_slot(24);
                let st_thr = set_thr(s.opts, threads.clamp(1, 8));
                let _ = s.check_status(st_thr, "SetIntraOpNumThreads");

                let model_w = hv_ls_to_wide(&model_path.to_string_lossy());
                let create_sess: unsafe extern "system" fn(*const c_void, *const u16, *const c_void, *mut *mut c_void) -> *mut c_void =
                    s.fn_slot(7);
                let st_sess = create_sess(s.env, model_w.as_ptr(), s.opts, &mut s.session);
                s.check_status(st_sess, "CreateSession")?;

                let create_mem: unsafe extern "system" fn(i32, i32, *mut *mut c_void) -> *mut c_void =
                    s.fn_slot(69);
                let st_mem = create_mem(ORT_ARENA_ALLOC, ORT_MEM_DEFAULT, &mut s.mem_info);
                s.check_status(st_mem, "CreateCpuMemoryInfo")?;

                let get_alloc: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                    s.fn_slot(78);
                let st_alloc = get_alloc(&mut s.allocator);
                s.check_status(st_alloc, "GetAllocatorWithDefaultOptions")?;

                let get_ic: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                    s.fn_slot(30);
                let get_oc: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                    s.fn_slot(31);
                let get_in: unsafe extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
                    s.fn_slot(36);
                let get_on: unsafe extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
                    s.fn_slot(37);
                let alloc_free: unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    s.fn_slot(76);

                let mut ic = 0usize;
                let mut oc = 0usize;
                s.check_status(get_ic(s.session, &mut ic), "SessionGetInputCount")?;
                s.check_status(get_oc(s.session, &mut oc), "SessionGetOutputCount")?;
                for i in 0..ic {
                    let mut p_name: *mut c_char = std::ptr::null_mut();
                    s.check_status(get_in(s.session, i, s.allocator, &mut p_name), "SessionGetInputName")?;
                    if !p_name.is_null() {
                        s.input_names.push(CStr::from_ptr(p_name).to_string_lossy().into_owned());
                        let _ = alloc_free(s.allocator, p_name as *mut c_void);
                    }
                }
                for i in 0..oc {
                    let mut p_name: *mut c_char = std::ptr::null_mut();
                    s.check_status(get_on(s.session, i, s.allocator, &mut p_name), "SessionGetOutputName")?;
                    if !p_name.is_null() {
                        s.output_names.push(CStr::from_ptr(p_name).to_string_lossy().into_owned());
                        let _ = alloc_free(s.allocator, p_name as *mut c_void);
                    }
                }
            }
            Ok(s)
        }

        pub fn hv_ls_run_f32(
            &self,
            inputs: &[(&str, &[f32], &[i64])],
            output_names: &[&str],
        ) -> Result<Vec<(Vec<i64>, Vec<f32>)>, String> {
            let create_tensor: unsafe extern "system" fn(
                *const c_void, *mut c_void, usize, *const i64, usize, u32, *mut *mut c_void,
            ) -> *mut c_void = unsafe { self.fn_slot(49) };
            let run_fn: unsafe extern "system" fn(
                *mut c_void, *const c_void, *const *const c_char, *const *const c_void, usize,
                *const *const c_char, usize, *mut *mut c_void,
            ) -> *mut c_void = unsafe { self.fn_slot(9) };
            let rel_val: unsafe extern "system" fn(*mut c_void) =
                unsafe { self.fn_slot(96) };
            let get_data: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void =
                unsafe { self.fn_slot(51) };
            let get_info: unsafe extern "system" fn(*const c_void, *mut *mut c_void) -> *mut c_void =
                unsafe { self.fn_slot(65) };
            let get_et: unsafe extern "system" fn(*const c_void, *mut u32) -> *mut c_void =
                unsafe { self.fn_slot(60) };
            let get_dc: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                unsafe { self.fn_slot(61) };
            let get_dims: unsafe extern "system" fn(*const c_void, *mut i64, usize) -> *mut c_void =
                unsafe { self.fn_slot(62) };
            let get_cnt: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                unsafe { self.fn_slot(64) };
            let rel_info: unsafe extern "system" fn(*mut c_void) =
                unsafe { self.fn_slot(99) };

            let mut in_cnames = Vec::with_capacity(inputs.len());
            let mut in_vals: Vec<*mut c_void> = Vec::with_capacity(inputs.len());
            let mut in_vals_const: Vec<*const c_void> = Vec::with_capacity(inputs.len());
            for &(name, data, shape) in inputs {
                let cname = CString::new(name).map_err(|e| e.to_string())?;
                let mut val: *mut c_void = std::ptr::null_mut();
                let st = unsafe {
                    create_tensor(
                        self.mem_info,
                        data.as_ptr() as *mut c_void,
                        std::mem::size_of_val(data),
                        shape.as_ptr(),
                        shape.len(),
                        ONNX_FLOAT,
                        &mut val,
                    )
                };
                if let Err(e) = self.check_status(st, "CreateTensor") {
                    for p in in_vals {
                        unsafe { rel_val(p) };
                    }
                    return Err(e);
                }
                in_cnames.push(cname);
                in_vals.push(val);
                in_vals_const.push(val as *const c_void);
            }
            let in_name_ptrs: Vec<*const c_char> = in_cnames.iter().map(|c| c.as_ptr()).collect();

            let mut out_cnames = Vec::with_capacity(output_names.len());
            for &nm in output_names {
                out_cnames.push(CString::new(nm).map_err(|e| e.to_string())?);
            }
            let out_name_ptrs: Vec<*const c_char> = out_cnames.iter().map(|c| c.as_ptr()).collect();
            let mut out_vals: Vec<*mut c_void> = vec![std::ptr::null_mut(); output_names.len()];

            let st = unsafe {
                run_fn(
                    self.session,
                    std::ptr::null(),
                    in_name_ptrs.as_ptr(),
                    in_vals_const.as_ptr(),
                    in_vals_const.len(),
                    out_name_ptrs.as_ptr(),
                    out_name_ptrs.len(),
                    out_vals.as_mut_ptr(),
                )
            };
            for p in in_vals {
                unsafe { rel_val(p) };
            }
            if let Err(e) = self.check_status(st, "Run") {
                for p in out_vals {
                    if !p.is_null() {
                        unsafe { rel_val(p) };
                    }
                }
                return Err(e);
            }

            let mut results = Vec::with_capacity(out_vals.len());
            for (idx, &p_out) in out_vals.iter().enumerate() {
                if p_out.is_null() {
                    // SAFETY: Release any remaining non-null ORT output tensors owned by this call before returning.
                    unsafe {
                        for &rem in &out_vals[idx..] {
                            if !rem.is_null() {
                                rel_val(rem);
                            }
                        }
                    }
                    return Err("ORT returned null output tensor".to_string());
                }
                let mut info: *mut c_void = std::ptr::null_mut();
                let mut raw_ptr: *mut c_void = std::ptr::null_mut();
                let mut dc = 0usize;
                let mut elem_cnt = 0usize;
                let mut et = 0u32;
                unsafe {
                    let s1 = self.check_status(get_info(p_out, &mut info), "GetTensorTypeAndShape");
                    let s_et = if s1.is_ok() { self.check_status(get_et(info, &mut et), "GetTensorElementType") } else { Ok(()) };
                    let s2 = if s1.is_ok() && s_et.is_ok() { self.check_status(get_dc(info, &mut dc), "GetDimensionsCount") } else { Ok(()) };
                    let mut dims = vec![0i64; dc];
                    let s3 = if s1.is_ok() && s_et.is_ok() && s2.is_ok() { self.check_status(get_dims(info, dims.as_mut_ptr(), dc), "GetDimensions") } else { Ok(()) };
                    let s4 = if s1.is_ok() && s_et.is_ok() && s2.is_ok() && s3.is_ok() { self.check_status(get_cnt(info, &mut elem_cnt), "GetElementCount") } else { Ok(()) };
                    let s5 = if s1.is_ok() && s_et.is_ok() && s4.is_ok() { self.check_status(get_data(p_out, &mut raw_ptr), "GetTensorMutableData") } else { Ok(()) };
                    if !info.is_null() {
                        rel_info(info);
                    }
                    if let Err(e) = s1.and(s_et).and(s2).and(s3).and(s4).and(s5) {
                        for &rem in &out_vals[idx..] {
                            if !rem.is_null() {
                                rel_val(rem);
                            }
                        }
                        return Err(e);
                    }
                    if et != ONNX_FLOAT {
                        for &rem in &out_vals[idx..] {
                            if !rem.is_null() {
                                rel_val(rem);
                            }
                        }
                        return Err(format!("ORT output tensor elem_type={} (expected FLOAT={})", et, ONNX_FLOAT));
                    }
                    if elem_cnt > 0 && raw_ptr.is_null() {
                        for &rem in &out_vals[idx..] {
                            if !rem.is_null() {
                                rel_val(rem);
                            }
                        }
                        return Err("ORT returned null tensor data pointer".to_string());
                    }
                    let vec_out = if elem_cnt == 0 {
                        Vec::new()
                    } else {
                        // SAFETY: ORT returned valid non-null float32 tensor buffer of length `elem_cnt` owned until `rel_val(p_out)`.
                        std::slice::from_raw_parts(raw_ptr as *const f32, elem_cnt).to_vec()
                    };
                    results.push((dims, vec_out));
                    rel_val(p_out);
                }
            }
            Ok(results)
        }
    }

    impl Drop for HvOrtSession {
        fn drop(&mut self) {
            unsafe {
                if !self.mem_info.is_null() {
                    let f: unsafe extern "system" fn(*mut c_void) = self.fn_slot(94);
                    f(self.mem_info);
                }
                if !self.session.is_null() {
                    let f: unsafe extern "system" fn(*mut c_void) = self.fn_slot(95);
                    f(self.session);
                }
                if !self.opts.is_null() {
                    let f: unsafe extern "system" fn(*mut c_void) = self.fn_slot(100);
                    f(self.opts);
                }
                if !self.env.is_null() {
                    let f: unsafe extern "system" fn(*mut c_void) = self.fn_slot(92);
                    f(self.env);
                }
                // Keep onnxruntime.dll pinned for process lifetime to avoid ORT threadpool teardown crashes.
            }
        }
    }
}

// ============================================================================
// 3. Face Box Detection + Wav2Lip-GAN 96x96 Seamless Feather Blend
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct FaceBox {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub score: f32,
}

fn hv_ls_fallback_face_box(w: usize, h: usize) -> FaceBox {
    let side = (w.min(h) * 56) / 100;
    let cx = w / 2;
    let cy = (h * 42) / 100;
    let x0 = cx.saturating_sub(side / 2);
    let y0 = cy.saturating_sub(side / 2);
    FaceBox {
        x0,
        y0,
        x1: (x0 + side).min(w),
        y1: (y0 + side).min(h),
        score: 0.0,
    }
}

fn hv_ls_resize_rgb24_chw_affine(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    box_crop: Option<(usize, usize, usize, usize)>,
    dw: usize,
    dh: usize,
    out: &mut [f32],
    scale: f32,
    bias: f32,
) {
    let plane = dw.saturating_mul(dh);
    if dw == 0 || dh == 0 || sw == 0 || sh == 0 {
        return;
    }
    if rgb.len() < sw.saturating_mul(sh).saturating_mul(3) || out.len() < 3usize.saturating_mul(plane) {
        return;
    }
    let (cx0, cy0, cw, ch) = match box_crop {
        Some((x0, y0, x1, y1)) => (x0, y0, x1.saturating_sub(x0).max(1), y1.saturating_sub(y0).max(1)),
        None => (0, 0, sw, sh),
    };
    let max_sx = sw - 1;
    let max_sy = sh - 1;
    for y in 0..dh {
        let sy = (cy0 + (y * ch) / dh).min(max_sy);
        let row_src = sy * sw;
        let row_dst = y * dw;
        for x in 0..dw {
            let sx = (cx0 + (x * cw) / dw).min(max_sx);
            let p = (row_src + sx) * 3;
            let idx = row_dst + x;
            out[idx] = (rgb[p] as f32).mul_add(scale, bias);
            out[plane + idx] = (rgb[p + 1] as f32).mul_add(scale, bias);
            out[2 * plane + idx] = (rgb[p + 2] as f32).mul_add(scale, bias);
        }
    }
}

fn hv_ls_resize_rgb24_chw(
    rgb: &[u8],
    sw: usize,
    sh: usize,
    box_crop: Option<(usize, usize, usize, usize)>,
    dw: usize,
    dh: usize,
    out: &mut [f32],
    sub127_div128: bool,
) {
    let (scale, bias) = if sub127_div128 {
        (1.0f32 / 128.0, -127.0f32 / 128.0)
    } else {
        (1.0f32 / 255.0, 0.0)
    };
    hv_ls_resize_rgb24_chw_affine(rgb, sw, sh, box_crop, dw, dh, out, scale, bias);
}

#[cfg(windows)]
fn hv_ls_box_iou(a: &FaceBox, b: &FaceBox) -> f32 {
    let ix0 = a.x0.max(b.x0);
    let iy0 = a.y0.max(b.y0);
    let ix1 = a.x1.min(b.x1);
    let iy1 = a.y1.min(b.y1);
    let inter = (ix1.saturating_sub(ix0) * iy1.saturating_sub(iy0)) as f32;
    let ua = ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0)) as f32 - inter;
    if ua > 1.0 { inter / ua } else { 0.0 }
}

#[cfg(windows)]
fn hv_ls_detect_face_box_slot(
    uf: &ort_ffi::HvOrtSession,
    rgb: &[u8],
    w: usize,
    h: usize,
    prev: Option<FaceBox>,
    speaker_slot: usize,
) -> FaceBox {
    let mut input = vec![0.0f32; 3 * 240 * 320];
    hv_ls_resize_rgb24_chw(rgb, w, h, None, 320, 240, &mut input, true);
    let in_name = uf.input_names.first().map(String::as_str).unwrap_or("input");
    let out_names: Vec<&str> = uf.output_names.iter().map(String::as_str).collect();
    if out_names.len() < 2 {
        return prev.unwrap_or_else(|| hv_ls_fallback_face_box(w, h));
    }
    let Ok(outs) = uf.hv_ls_run_f32(&[(in_name, &input, &[1, 3, 240, 320])], &out_names) else {
        return prev.unwrap_or_else(|| hv_ls_fallback_face_box(w, h));
    };
    let (scores, boxes) = if outs[0].0.last().copied() == Some(2) {
        (&outs[0].1, &outs[1].1)
    } else {
        (&outs[1].1, &outs[0].1)
    };
    let n_priors = (scores.len() / 2).min(boxes.len() / 4);
    let mut cands: Vec<FaceBox> = Vec::new();
    for i in 0..n_priors {
        let sc = scores[i * 2 + 1];
        if sc <= 0.55 {
            continue;
        }
        let bx0 = (boxes[i * 4].clamp(0.0, 1.0) * w as f32) as usize;
        let by0 = (boxes[i * 4 + 1].clamp(0.0, 1.0) * h as f32) as usize;
        let bx1 = (boxes[i * 4 + 2].clamp(0.0, 1.0) * w as f32) as usize;
        let by1 = (boxes[i * 4 + 3].clamp(0.0, 1.0) * h as f32) as usize;
        let bw = bx1.saturating_sub(bx0);
        let bh = by1.saturating_sub(by0);
        if bw < 24 || bh < 24 {
            continue;
        }
        let side = (bw.max(bh) * 112 / 100).min(w.min(h));
        let cx = (bx0 + bx1) / 2;
        let cy = (by0 + by1) / 2 + bh / 20;
        let x0 = cx.saturating_sub(side / 2).min(w.saturating_sub(side));
        let y0 = cy.saturating_sub(side / 2).min(h.saturating_sub(side));
        cands.push(FaceBox { x0, y0, x1: (x0 + side).min(w), y1: (y0 + side).min(h), score: sc });
    }
    if cands.is_empty() {
        return prev.unwrap_or_else(|| hv_ls_fallback_face_box(w, h));
    }
    cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut picked: Vec<FaceBox> = Vec::with_capacity(2);
    for c in cands {
        if picked.iter().all(|p| hv_ls_box_iou(p, &c) < 0.30) {
            picked.push(c);
            if picked.len() >= 2 {
                break;
            }
        }
    }
    // Sort left-to-right so speaker_slot 0 = left face (CHAR_A), 1 = right face (CHAR_B)
    picked.sort_by_key(|f| f.x0);
    let raw = picked[speaker_slot.min(picked.len() - 1)];
    if let Some(p) = prev {
        let ema = |a: usize, b: usize| (a * 3 + b * 7) / 10;
        FaceBox { x0: ema(raw.x0, p.x0), y0: ema(raw.y0, p.y0), x1: ema(raw.x1, p.x1), y1: ema(raw.y1, p.y1), score: raw.score }
    } else {
        raw
    }
}

#[cfg(windows)]
fn hv_ls_gfpgan_restore_face(
    gfp: &ort_ffi::HvOrtSession,
    dst_rgb: &mut [u8],
    w: usize,
    h: usize,
    fb: FaceBox,
    inp: &mut [f32],
) {
    const SZ: usize = 512;
    const PL: usize = SZ * SZ;
    if inp.len() < 3 * PL {
        return;
    }
    hv_ls_resize_rgb24_chw_affine(
        dst_rgb,
        w,
        h,
        Some((fb.x0, fb.y0, fb.x1, fb.y1)),
        SZ,
        SZ,
        inp,
        2.0f32 / 255.0,
        -1.0,
    );
    let in_name = gfp.input_names.first().map(String::as_str).unwrap_or("input");
    let out_name = gfp.output_names.first().map(String::as_str).unwrap_or("output");
    let Ok(outs) = gfp.hv_ls_run_f32(&[(in_name, inp, &[1, 3, SZ as i64, SZ as i64])], &[out_name]) else {
        return;
    };
    let pred = &outs[0].1;
    if pred.len() < 3 * PL {
        return;
    }
    let fw = fb.x1.saturating_sub(fb.x0).max(1);
    let fh = fb.y1.saturating_sub(fb.y0).max(1);
    for dy in 0..fh {
        let py = fb.y0 + dy;
        if py >= h { break; }
        let ny = (dy as f32 / fh as f32) * 2.0 - 1.0;
        for dx in 0..fw {
            let px = fb.x0 + dx;
            if px >= w { break; }
            let nx = (dx as f32 / fw as f32) * 2.0 - 1.0;
            let r2 = nx * nx + ny * ny;
            if r2 >= 1.0 { continue; }
            let alpha = ((1.0 - r2).clamp(0.0, 1.0)) * 0.80;
            let sx = (dx * SZ / fw).min(SZ - 1);
            let sy = (dy * SZ / fh).min(SZ - 1);
            let si = sy * SZ + sx;
            let di = (py * w + px) * 3;
            for c in 0..3 {
                let pv = ((pred[c * PL + si] + 1.0) * 127.5).clamp(0.0, 255.0);
                let orig = dst_rgb[di + c] as f32;
                dst_rgb[di + c] = (orig + (pv - orig) * alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn hv_ls_blend_mouth_patch(
    dst_rgb: &mut [u8],
    w: usize,
    h: usize,
    fb: FaceBox,
    pred_chw: &[f32],
    auto_scale_255: bool,
) {
    let fw = fb.x1.saturating_sub(fb.x0).max(1);
    let fh = fb.y1.saturating_sub(fb.y0).max(1);
    let plane = HV_LS_FACE_SIZE * HV_LS_FACE_SIZE;
    let scale = if auto_scale_255 { 255.0f32 } else { 1.0f32 };
    let inv_asinh3 = 1.0f32 / hf_asinh_fast_f32(3.0);
    let fmax = (HV_LS_FACE_SIZE - 1) as f32;
    let inv_fw = fmax / (fw as f32);
    let inv_fh = fmax / (fh as f32);

    for dy in (fh * 44 / 100)..fh {
        let py = fb.y0 + dy;
        if py >= h {
            break;
        }
        let ny = ((dy as f32 / fh as f32) - 0.72) / 0.27;
        let fy = (dy as f32 * inv_fh).clamp(0.0, fmax);
        let sy0 = fy.floor() as usize;
        let sy1 = (sy0 + 1).min(HV_LS_FACE_SIZE - 1);
        let wy = fy - sy0 as f32;
        for dx in (fw * 10 / 100)..(fw * 90 / 100) {
            let px = fb.x0 + dx;
            if px >= w {
                break;
            }
            let nx = ((dx as f32 / fw as f32) - 0.50) / 0.38;
            let r2 = nx * nx + ny * ny;
            if r2 >= 1.0 {
                continue;
            }
            let edge = (1.0 - r2).clamp(0.0, 1.0);
            let alpha = (hf_asinh_fast_f32(edge * 3.0) * inv_asinh3).clamp(0.0, 1.0);
            let fx = (dx as f32 * inv_fw).clamp(0.0, fmax);
            let sx0 = fx.floor() as usize;
            let sx1 = (sx0 + 1).min(HV_LS_FACE_SIZE - 1);
            let wx = fx - sx0 as f32;
            let i00 = sy0 * HV_LS_FACE_SIZE + sx0;
            let i01 = sy0 * HV_LS_FACE_SIZE + sx1;
            let i10 = sy1 * HV_LS_FACE_SIZE + sx0;
            let i11 = sy1 * HV_LS_FACE_SIZE + sx1;
            let dst_idx = (py * w + px) * 3;
            for c in 0..3 {
                let base = c * plane;
                let top = pred_chw[base + i00] + (pred_chw[base + i01] - pred_chw[base + i00]) * wx;
                let bot = pred_chw[base + i10] + (pred_chw[base + i11] - pred_chw[base + i10]) * wx;
                let pv = ((top + (bot - top) * wy) * scale).clamp(0.0, 255.0);
                let orig = dst_rgb[dst_idx + c] as f32;
                dst_rgb[dst_idx + c] = (orig + (pv - orig) * alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct LipSyncClipReport {
    pub frames_processed: u64,
    pub faces_detected: u64,
    pub output_path: PathBuf,
    pub mean_abs_mouth_delta: f32,
}

/// Runs native zero-Python `version-RFB-320.onnx` + `wav2lip_gan_96.onnx` lip-sync with
/// optional VAD silence bypass, 2-face speaker slot selection, and `gfpgan_1.4.onnx` restoration.
#[cfg(windows)]
pub fn hv_ls_run_wav2lip_on_clip_ex(
    paths: &HyperVideoRuntimePaths,
    in_video: &Path,
    audio_16k_wav: &Path,
    out_video: &Path,
    visemes: Option<&[FrameViseme]>,
    opts: &LipSyncOptions,
) -> Result<LipSyncClipReport, String> {
    let tools = discover_media_tools()?;
    let (w2l_path, uf_path) = hv_ls_model_paths(paths);
    if !w2l_path.is_file() || !uf_path.is_file() {
        return Err("Missing wav2lip_gan_96.onnx or version-RFB-320.onnx under models\\lipsync".to_string());
    }
    let pr = probe_media(in_video)?;
    let vp = pr.video.ok_or_else(|| "input lip-sync clip has no video stream".to_string())?;
    let (w, h) = (vp.width as usize, vp.height as usize);
    let fps = vp.fps_f64().round().max(1.0) as u32;
    let frame_bytes = w * h * 3;

    let (_, mono_16k) = hv_sp_read_wav_mono_f32(audio_16k_wav)?;
    let mels = hv_ls_compute_wav2lip_mel_16k(&mono_16k);

    let uf_sess = ort_ffi::HvOrtSession::hv_ls_load(&paths.onnxruntime_dll, &uf_path, 4)?;
    let w2l_sess = ort_ffi::HvOrtSession::hv_ls_load(&paths.onnxruntime_dll, &w2l_path, 4)?;
    let gfp_path = hv_ls_gfpgan_path(paths);
    let gfp_sess = if opts.enable_gfpgan && gfp_path.is_file() {
        ort_ffi::HvOrtSession::hv_ls_load(&paths.onnxruntime_dll, &gfp_path, 4).ok()
    } else {
        None
    };
    if w2l_sess.input_names.len() < 2 || w2l_sess.output_names.is_empty() {
        return Err(format!("Unexpected wav2lip ONNX IO: {:?} -> {:?}", w2l_sess.input_names, w2l_sess.output_names));
    }
    let n0_low = w2l_sess.input_names[0].to_ascii_lowercase();
    let first_is_mel = n0_low.contains("source") || n0_low.contains("mel") || n0_low.contains("audio");
    let (mel_name, vid_name) = if first_is_mel {
        (w2l_sess.input_names[0].as_str(), w2l_sess.input_names[1].as_str())
    } else {
        (w2l_sess.input_names[1].as_str(), w2l_sess.input_names[0].as_str())
    };
    let out_name = w2l_sess.output_names[0].as_str();

    let mut dec_cmd = Command::new(&tools.ffmpeg);
    dec_cmd
        .args(["-v", "error", "-i"])
        .arg(in_video)
        .args(["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    {
        use std::os::windows::process::CommandExt;
        dec_cmd.creation_flags(0x0800_0000);
    }
    let mut dec = dec_cmd.spawn().map_err(|e| format!("lipsync ffmpeg decode failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing decode stdout".to_string())?;

    if let Some(parent) = out_video.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let mut enc_cmd = Command::new(&tools.ffmpeg);
    enc_cmd
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{}x{}", w, h), "-r", &fps.to_string(), "-i", "pipe:0", "-c:v", "utvideo", "-pix_fmt", "gbrp"])
        .arg(out_video)
        .stdin(Stdio::piped())
        .stderr(Stdio::null());
    {
        use std::os::windows::process::CommandExt;
        enc_cmd.creation_flags(0x0800_0000);
    }
    let mut enc = enc_cmd.spawn().map_err(|e| format!("lipsync ffmpeg encode failed: {}", e))?;
    let mut enc_in = enc.stdin.take().ok_or_else(|| "missing encode stdin".to_string())?;

    let mut rgb = vec![0u8; frame_bytes];
    let mut orig_copy = vec![0u8; frame_bytes];
    let mut ref_chw = vec![0.0f32; 3 * HV_LS_FACE_SIZE * HV_LS_FACE_SIZE];
    let mut vid_6chw = vec![0.0f32; 6 * HV_LS_FACE_SIZE * HV_LS_FACE_SIZE];
    let mut gfp_inp = if gfp_sess.is_some() {
        vec![0.0f32; 3 * 512 * 512]
    } else {
        Vec::new()
    };
    let mut prev_box: Option<FaceBox> = None;
    let mut frames = 0u64;
    let mut faces = 0u64;
    let mut delta_sum = 0.0f64;
    let plane = HV_LS_FACE_SIZE * HV_LS_FACE_SIZE;

    while dec_out.read_exact(&mut rgb).is_ok() {
        let speech_active = if opts.enable_vad_gate {
            visemes
                .and_then(|vs| vs.get(frames as usize))
                .map(|v| v.active_speech)
                .unwrap_or(true)
        } else {
            true
        };
        if !speech_active {
            enc_in.write_all(&rgb).map_err(|e| format!("lipsync pipe write failed: {}", e))?;
            frames += 1;
            continue;
        }
        let fb = hv_ls_detect_face_box_slot(&uf_sess, &rgb, w, h, prev_box, opts.speaker_slot);
        if fb.score >= 0.55 {
            faces += 1;
        }
        prev_box = Some(fb);

        hv_ls_resize_rgb24_chw(&rgb, w, h, Some((fb.x0, fb.y0, fb.x1, fb.y1)), HV_LS_FACE_SIZE, HV_LS_FACE_SIZE, &mut ref_chw, false);
        for c in 0..3 {
            for y in 0..HV_LS_FACE_SIZE {
                for x in 0..HV_LS_FACE_SIZE {
                    let i = c * plane + y * HV_LS_FACE_SIZE + x;
                    vid_6chw[i] = if y >= HV_LS_FACE_SIZE / 2 { 0.0 } else { ref_chw[i] };
                    vid_6chw[3 * plane + i] = ref_chw[i];
                }
            }
        }
        let mel = hv_ls_slice_mel_16(&mels, frames as usize, fps);
        let outs = w2l_sess.hv_ls_run_f32(
            &[
                (mel_name, &mel, &[1, 1, HV_LS_MEL_BANDS as i64, HV_LS_MEL_WINDOW as i64]),
                (vid_name, &vid_6chw, &[1, 6, HV_LS_FACE_SIZE as i64, HV_LS_FACE_SIZE as i64]),
            ],
            &[out_name],
        )?;
        let pred = &outs[0].1;
        if pred.len() >= 3 * plane {
            let max_v = pred.iter().copied().fold(0.0f32, f32::max);
            let scale_255 = max_v <= 1.5;
            orig_copy.copy_from_slice(&rgb);
            hv_ls_blend_mouth_patch(&mut rgb, w, h, fb, pred, scale_255);
            if let Some(ref gfp) = gfp_sess {
                hv_ls_gfpgan_restore_face(gfp, &mut rgb, w, h, fb, &mut gfp_inp);
            }
            let mut fdelta = 0.0f64;
            for i in 0..rgb.len() {
                fdelta += (rgb[i] as f64 - orig_copy[i] as f64).abs();
            }
            delta_sum += fdelta / (rgb.len().max(1) as f64);
        }
        enc_in.write_all(&rgb).map_err(|e| format!("lipsync pipe write failed: {}", e))?;
        frames += 1;
    }
    drop(enc_in);
    let _ = dec.wait();
    let st = enc.wait().map_err(|e| format!("lipsync encode wait failed: {}", e))?;
    if !st.success() {
        return Err("lipsync ffmpeg encode failed".to_string());
    }
    Ok(LipSyncClipReport {
        frames_processed: frames,
        faces_detected: faces,
        output_path: out_video.to_path_buf(),
        mean_abs_mouth_delta: (delta_sum / frames.max(1) as f64) as f32,
    })
}

/// Whole-film temporal `GFPGAN 1.4` face restoration (for silent/non-speaking beats).
/// Only runs on frames where `version-RFB-320.onnx` detects a real face (`score >= 0.58`),
/// with temporal EMA blending (`0.72` current + `0.28` previous) to eliminate face flicker.
#[cfg(windows)]
pub fn hv_ls_restore_faces_on_clip(
    paths: &HyperVideoRuntimePaths,
    in_video: &Path,
    out_video: &Path,
) -> Result<u64, String> {
    let (_, uf_path) = hv_ls_model_paths(paths);
    let gfp_path = hv_ls_gfpgan_path(paths);
    if !uf_path.is_file() || !gfp_path.is_file() {
        return Ok(0);
    }
    let tools = discover_media_tools()?;
    let pr = probe_media(in_video)?;
    let vp = pr.video.ok_or_else(|| "face restore input missing video".to_string())?;
    let (w, h) = (vp.width as usize, vp.height as usize);
    let fps = vp.fps_f64().round().max(1.0) as u32;
    let fsz = w * h * 3;

    let uf_sess = ort_ffi::HvOrtSession::hv_ls_load(&paths.onnxruntime_dll, &uf_path, 4)?;
    let gfp_sess = ort_ffi::HvOrtSession::hv_ls_load(&paths.onnxruntime_dll, &gfp_path, 4)?;

    let mut dec_cmd = Command::new(&tools.ffmpeg);
    dec_cmd
        .args(["-v", "error", "-i"])
        .arg(in_video)
        .args(["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    {
        use std::os::windows::process::CommandExt;
        dec_cmd.creation_flags(0x0800_0000);
    }
    let mut dec = dec_cmd.spawn().map_err(|e| format!("gfpgan decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing gfpgan decode stdout".to_string())?;

    if let Some(parent) = out_video.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let mut enc_cmd = Command::new(&tools.ffmpeg);
    enc_cmd
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{}x{}", w, h), "-r", &fps.to_string(), "-i", "pipe:0", "-c:v", "utvideo", "-pix_fmt", "gbrp"])
        .arg(out_video)
        .stdin(Stdio::piped())
        .stderr(Stdio::null());
    {
        use std::os::windows::process::CommandExt;
        enc_cmd.creation_flags(0x0800_0000);
    }
    let mut enc = enc_cmd.spawn().map_err(|e| format!("gfpgan encode spawn failed: {}", e))?;
    let mut enc_in = enc.stdin.take().ok_or_else(|| "missing gfpgan encode stdin".to_string())?;

    let mut rgb = vec![0u8; fsz];
    let mut prev_restored: Option<Vec<u8>> = None;
    let mut gfp_inp = vec![0.0f32; 3 * 512 * 512];
    let mut prev_box: Option<FaceBox> = None;
    let mut restored_frames = 0u64;

    while dec_out.read_exact(&mut rgb).is_ok() {
        let fb = hv_ls_detect_face_box_slot(&uf_sess, &rgb, w, h, prev_box, 0);
        if fb.score >= 0.58 {
            hv_ls_gfpgan_restore_face(&gfp_sess, &mut rgb, w, h, fb, &mut gfp_inp);
            if let (Some(ref pb), Some(ref prgb)) = (prev_box, &prev_restored) {
                let cx0 = (fb.x0 + fb.x1) as isize / 2;
                let cy0 = (fb.y0 + fb.y1) as isize / 2;
                let cx1 = (pb.x0 + pb.x1) as isize / 2;
                let cy1 = (pb.y0 + pb.y1) as isize / 2;
                let max_d = (fb.x1.saturating_sub(fb.x0)).max(24) as isize / 2;
                if (cx0 - cx1).abs() <= max_d && (cy0 - cy1).abs() <= max_d && prgb.len() == fsz {
                    for py in fb.y0..fb.y1.min(h) {
                        for px in fb.x0..fb.x1.min(w) {
                            let di = (py * w + px) * 3;
                            for c in 0..3 {
                                let v = rgb[di + c] as f32 * 0.72 + prgb[di + c] as f32 * 0.28;
                                rgb[di + c] = v.round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
            }
            if let Some(ref mut prgb) = prev_restored {
                prgb.copy_from_slice(&rgb);
            } else {
                prev_restored = Some(rgb.clone());
            }
            prev_box = Some(fb);
            restored_frames += 1;
        } else {
            prev_box = None;
        }
        enc_in.write_all(&rgb).map_err(|e| format!("gfpgan pipe write failed: {}", e))?;
    }
    drop(enc_in);
    let _ = dec.wait();
    let st = enc.wait().map_err(|e| format!("gfpgan encode wait failed: {}", e))?;
    if !st.success() {
        return Err("gfpgan face restore encode failed".to_string());
    }
    Ok(restored_frames)
}

/// Convenience wrapper running default VAD-gated Wav2Lip-GAN lip-sync without GFPGAN.
#[cfg(windows)]
pub fn hv_ls_run_wav2lip_on_clip(
    paths: &HyperVideoRuntimePaths,
    in_video: &Path,
    audio_16k_wav: &Path,
    out_video: &Path,
) -> Result<LipSyncClipReport, String> {
    hv_ls_run_wav2lip_on_clip_ex(
        paths,
        in_video,
        audio_16k_wav,
        out_video,
        None,
        &LipSyncOptions { enable_vad_gate: false, enable_gfpgan: false, speaker_slot: 0 },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_vid_runtime::{hv_rt_discover_runtime, hv_rt_synthesize_piper_wav};
    use crate::hyper_vid_speech::{hv_sp_resample_linear, hv_sp_write_wav_i16_mono};

    #[test]
    fn hv_ls_mel_extractor_produces_80_band_finite_frames() {
        let sr = 16_000usize;
        let mut sig = vec![0.0f32; sr];
        for (i, v) in sig.iter_mut().enumerate() {
            *v = 0.4 * (2.0 * std::f32::consts::PI * 320.0 * (i as f32 / sr as f32)).sin();
        }
        let mels = hv_ls_compute_wav2lip_mel_16k(&sig);
        assert!(mels.len() >= 70);
        assert!(mels.iter().flatten().all(|x| x.is_finite() && *x >= -4.01 && *x <= 4.01));
        let win = hv_ls_slice_mel_16(&mels, 5, 16);
        assert_eq!(win.len(), 80 * 16);
    }

    #[cfg(windows)]
    #[test]
    fn hv_ls_live_onnx_runtime_loads_ultraface_and_wav2lip_and_runs_clip() {
        let paths = hv_rt_discover_runtime().expect("Stage 1 runtime installed");
        let (w2l, uf) = hv_ls_model_paths(&paths);
        assert!(w2l.is_file(), "missing wav2lip_gan_96.onnx at {}", w2l.display());
        assert!(uf.is_file(), "missing version-RFB-320.onnx at {}", uf.display());

        let work = std::env::temp_dir().join("hv_ls_live_test");
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work).expect("mkdir");

        // Synthesize real spoken audio via Piper and resample to 16 kHz mono
        let raw_wav = work.join("say_raw.wav");
        let wav_16k = work.join("say_16k.wav");
        hv_rt_synthesize_piper_wav(&paths, "speaker_a", "Testing native lip sync.", &raw_wav).expect("piper");
        let (sr, mono) = hv_sp_read_wav_mono_f32(&raw_wav).expect("read wav");
        let mono16 = hv_sp_resample_linear(&mono, sr, 16_000);
        hv_sp_write_wav_i16_mono(&wav_16k, 16_000, &mono16).expect("write 16k");

        // Build 12-frame synthetic test clip (320x240 @ 16fps)
        let tools = discover_media_tools().expect("ffmpeg");
        let clip_in = work.join("face_in.avi");
        let clip_out = work.join("face_ls.avi");
        let st = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=16:duration=0.75", "-frames:v", "12", "-c:v", "mjpeg", "-q:v", "2"])
            .arg(&clip_in)
            .status()
            .expect("synth avi");
        assert!(st.success());

        let rep = hv_ls_run_wav2lip_on_clip(&paths, &clip_in, &wav_16k, &clip_out).expect("wav2lip run");
        assert_eq!(rep.frames_processed, 12);
        assert!(rep.mean_abs_mouth_delta > 0.0, "expected mouth patch blend delta > 0");
        let pr = probe_media(&clip_out).expect("ffprobe lipsync output");
        assert_eq!(pr.video.as_ref().map(|v| v.width), Some(320));

        // Verify VAD silence bypass skips all frames cleanly when inactive
        let silent_vis: Vec<FrameViseme> = (0..12)
            .map(|i| FrameViseme {
                frame_idx: i,
                active_speech: false,
                rms: 0.0,
                mouth_open: 0.0,
                zcr: 0.0,
                viseme: crate::hyper_vid_speech::VisemeClass::Silent,
            })
            .collect();
        let clip_vad = work.join("face_vad.avi");
        let rep_vad = hv_ls_run_wav2lip_on_clip_ex(
            &paths,
            &clip_in,
            &wav_16k,
            &clip_vad,
            Some(&silent_vis),
            &LipSyncOptions { enable_vad_gate: true, enable_gfpgan: false, speaker_slot: 0 },
        )
        .expect("vad-gated wav2lip");
        assert_eq!(rep_vad.frames_processed, 12);
        assert_eq!(rep_vad.mean_abs_mouth_delta, 0.0, "silent VAD frames must not be modified");

        // Verify GFPGAN 1.4 ONNX loads and runs cleanly through HvOrtSession if installed
        let gfp_path = hv_ls_gfpgan_path(&paths);
        if gfp_path.is_file() {
            let sess = ort_ffi::HvOrtSession::hv_ls_load(&paths.onnxruntime_dll, &gfp_path, 4)
                .expect("gfpgan_1.4.onnx load on ort 1.14");
            assert!(!sess.input_names.is_empty() && !sess.output_names.is_empty());
        }
        let _ = std::fs::remove_dir_all(&work);
    }
}
