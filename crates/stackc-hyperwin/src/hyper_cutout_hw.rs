//! HyperCutout Hardware Probing, FFmpeg Spawners, PTS-Exact Remux & Synthetic Benchmark.
//!
//! Extracted from `hyper_cutout_encode.rs` to eliminate the P1 coupling hub (`fan_out <= 8`)
//! and P2 monolith (`loc < 2200`). Strictly acyclic: never imports `hyper_cutout_encode`.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use stackc::bmp_d3d11_video::probe_display_and_gpu;
use stackc::hf_tspline_cuda::CudaMiniRuntime;

use crate::hyper_conv_dovi::wrap_hevc_annexb_to_mpegts;
use crate::hyper_conv_media::{discover_media_tools, ToolPaths};
use crate::hyper_cutout_comp_gpu::{
    probe_and_bench_d3d11_cutout, CudaCutoutCompositor, CutoutCompUniforms, D3d11CutoutBench,
};
use crate::hyper_cutout_core::{
    build_alpha_driven_qp_delta_map, hc_worker_threads, CutoutCodec, CutoutOpticalSettings,
    CutoutQpStats,
};
use crate::hyper_cutout_matte::{discover_cutout_models, CutoutModelPaths};
use crate::hyper_cutout_media_win::{hc_log_event, mf_encode_available, mf_probe_available};
use crate::hyperwin_cam_studio::probe_live_cameras_and_mf;
use crate::hyperwin_nvenc_master::probe_ada_nvenc_silicon;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub(crate) fn apply_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

// ============================================================================
// Hardware & FFmpeg Encoder Audit
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct FfmpegHwEncoders {
    pub hevc_nvenc: bool,
    pub hevc_amf: bool,
    pub hevc_qsv: bool,
    pub h264_nvenc: bool,
    pub h264_amf: bool,
    pub h264_qsv: bool,
}

impl FfmpegHwEncoders {
    pub fn summary(&self) -> String {
        let mut tags = Vec::new();
        if self.hevc_nvenc { tags.push("hevc_nvenc"); }
        if self.hevc_amf { tags.push("hevc_amf"); }
        if self.hevc_qsv { tags.push("hevc_qsv"); }
        if self.h264_nvenc { tags.push("h264_nvenc"); }
        if self.h264_amf { tags.push("h264_amf"); }
        if self.h264_qsv { tags.push("h264_qsv"); }
        if tags.is_empty() { "sw-only (libx265/libx264)".to_string() } else { tags.join(",") }
    }
}

static FF_ERR_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn make_ff_stderr_path() -> PathBuf {
    let seq = FF_ERR_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("hc_ff_err_{}_{}.log", std::process::id(), seq))
}

pub(crate) fn read_stderr_tail(path: &Path) -> String {
    let Ok(raw) = std::fs::read(path) else {
        return String::new();
    };
    let s = String::from_utf8_lossy(&raw);
    let trimmed = s.trim();
    if trimmed.len() > 400 {
        let mut s = trimmed.len() - 400;
        while s < trimmed.len() && !trimmed.is_char_boundary(s) {
            s += 1;
        }
        trimmed[s..].to_string()
    } else {
        trimmed.to_string()
    }
}

/// RAII guard that kills/waits an FFmpeg child process and deletes its stderr log on early drop.
pub(crate) struct ChildGuard {
    child: Option<Child>,
    stderr_log: Option<PathBuf>,
}

impl ChildGuard {
    pub(crate) fn new(child: Child, stderr_log: Option<PathBuf>) -> Self {
        Self { child: Some(child), stderr_log }
    }

    pub(crate) fn as_mut(&mut self) -> Option<&mut Child> {
        self.child.as_mut()
    }

    pub(crate) fn finish(mut self) -> Result<(), String> {
        let stderr_path = self.stderr_log.take();
        let res = if let Some(mut ch) = self.child.take() {
            drop(ch.stdin.take());
            let st = ch.wait().map_err(|e| format!("wait ffmpeg: {e}"))?;
            if !st.success() {
                let tail = stderr_path.as_deref().map(read_stderr_tail).unwrap_or_default();
                if tail.is_empty() {
                    Err(format!("ffmpeg exited with {st}"))
                } else {
                    Err(format!("ffmpeg exited with {st}: {tail}"))
                }
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        if let Some(p) = stderr_path {
            let _ = std::fs::remove_file(p);
        }
        res
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut ch) = self.child.take() {
            drop(ch.stdin.take());
            let _ = ch.kill();
            let _ = ch.wait();
        }
        if let Some(p) = self.stderr_log.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// RAII guard that removes a temporary bitstream/mux file unless disarmed.
pub(crate) struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    pub(crate) fn set_path(&mut self, path: PathBuf) {
        if self.active && self.path != path {
            let _ = std::fs::remove_file(&self.path);
        }
        self.path = path;
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Enumerates all non-software DXGI adapters and returns `(has_nvidia, has_amd, has_intel)`.
fn probe_dxgi_vendors() -> (bool, bool, bool) {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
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
            adapter_luid: [u32; 2],
            flags: u32,
        }
        #[repr(C)]
        struct Guid {
            d1: u32,
            d2: u16,
            d3: u16,
            d4: [u8; 8],
        }
        extern "system" {
            fn GetProcAddress(h: isize, name: *const u8) -> *const c_void;
        }
        unsafe {
            let h_dxgi = stackc::deep_hw::load_system_dll_a(b"dxgi.dll\0");
            if h_dxgi == 0 {
                return (false, false, false);
            }
            let p_create = GetProcAddress(h_dxgi, b"CreateDXGIFactory1\0".as_ptr());
            if p_create.is_null() {
                return (false, false, false);
            }
            type FnCreateFac = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
            type FnEnum1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type FnDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
            type FnRel = unsafe extern "system" fn(*mut c_void) -> u32;
            let iid = Guid {
                d1: 0x770AAE78,
                d2: 0xF26F,
                d3: 0x4DBA,
                d4: [0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87],
            };
            // SAFETY: `p_create` is non-null `CreateDXGIFactory1` from System32 `dxgi.dll`.
            let create_fac: FnCreateFac = std::mem::transmute_copy(&p_create);
            let mut fac: *mut c_void = std::ptr::null_mut();
            if create_fac(&iid, &mut fac) < 0 || fac.is_null() {
                return (false, false, false);
            }
            let fac_vt = *(fac as *const *const *const c_void);
            // SAFETY: IDXGIFactory1 vtable slots 12 (`EnumAdapters1`) and 2 (`Release`).
            let enum1: FnEnum1 = std::mem::transmute_copy(&*fac_vt.add(12));
            // SAFETY: IUnknown vtable slot 2 (`Release`).
            let rel_fac: FnRel = std::mem::transmute_copy(&*fac_vt.add(2));
            let (mut nv, mut amd, mut intel) = (false, false, false);
            for i in 0..16u32 {
                let mut ad: *mut c_void = std::ptr::null_mut();
                if enum1(fac, i, &mut ad) < 0 || ad.is_null() {
                    break;
                }
                let ad_vt = *(ad as *const *const *const c_void);
                // SAFETY: IDXGIAdapter1 vtable slots 10 (`GetDesc1`) and 2 (`Release`).
                let get_desc: FnDesc1 = std::mem::transmute_copy(&*ad_vt.add(10));
                // SAFETY: IUnknown vtable slot 2 (`Release`).
                let rel_ad: FnRel = std::mem::transmute_copy(&*ad_vt.add(2));
                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if get_desc(ad, &mut desc) >= 0 && (desc.flags & 2) == 0 {
                    match desc.vendor_id {
                        0x10DE => nv = true,
                        0x1002 => amd = true,
                        0x8086 => intel = true,
                        _ => {}
                    }
                }
                rel_ad(ad);
            }
            rel_fac(fac);
            (nv, amd, intel)
        }
    }
    #[cfg(not(windows))]
    {
        (false, false, false)
    }
}

fn verify_ffmpeg_encoder_1frame(ffmpeg: &Path, enc: &str) -> bool {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-hide_banner", "-v", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=black:s=256x256:d=0.04",
        "-frames:v", "1", "-c:v", enc, "-f", "null", "-",
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    apply_no_window(&mut cmd);
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

static FF_HW_CACHE: OnceLock<FfmpegHwEncoders> = OnceLock::new();

pub fn probe_ffmpeg_hw_encoders(tools: &ToolPaths) -> FfmpegHwEncoders {
    FF_HW_CACHE
        .get_or_init(|| {
            let mut cmd = Command::new(&tools.ffmpeg);
            cmd.args(["-hide_banner", "-encoders"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            apply_no_window(&mut cmd);
            let txt = cmd
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                .unwrap_or_default();
            // Gate FFmpeg encoder flags on ALL non-software DXGI adapters + real 1-frame test
            // so hybrid/multi-GPU machines detect every working encoder without false positives.
            let gpu_low = probe_display_and_gpu().adapter_name.to_ascii_lowercase();
            let (dx_nv, dx_amd, dx_intel) = probe_dxgi_vendors();
            let has_nv = dx_nv || probe_ada_nvenc_silicon().nvenc_dll_ok || gpu_low.contains("nvidia");
            let has_amd = dx_amd || gpu_low.contains("amd") || gpu_low.contains("radeon");
            let has_intel = dx_intel || gpu_low.contains("intel");
            let check = |present: bool, name: &str| {
                present && txt.contains(name) && verify_ffmpeg_encoder_1frame(&tools.ffmpeg, name)
            };
            FfmpegHwEncoders {
                hevc_nvenc: check(has_nv, "hevc_nvenc"),
                hevc_amf: check(has_amd, "hevc_amf"),
                hevc_qsv: check(has_intel, "hevc_qsv"),
                h264_nvenc: check(has_nv, "h264_nvenc"),
                h264_amf: check(has_amd, "h264_amf"),
                h264_qsv: check(has_intel, "h264_qsv"),
            }
        })
        .clone()
}

#[derive(Clone, Debug, Default)]
pub struct CutoutHardwareAudit {
    pub cuda_ok: bool,
    pub ada_nvenc_ok: bool,
    pub nvenc_api_ver: String,
    pub d3d11_adapter: String,
    pub d3d11_sm50_ok: bool,
    pub mf_decode_ok: bool,
    pub mf_encode_ok: bool,
    pub cpu_threads: usize,
    pub camera_name: String,
    pub ffmpeg_ok: bool,
    pub ffmpeg_path: String,
    pub ffmpeg_hw: FfmpegHwEncoders,
    pub models: CutoutModelPaths,
    pub summary: String,
}

pub fn probe_cutout_hardware() -> CutoutHardwareAudit {
    let cuda_ok = CudaMiniRuntime::new().is_ok();
    let nv = probe_ada_nvenc_silicon();
    let gpu = probe_display_and_gpu();
    let cam = probe_live_cameras_and_mf();
    let mf_decode_ok = mf_probe_available();
    let mf_encode_ok = mf_encode_available();
    let cpu_threads = hc_worker_threads();
    let tools = discover_media_tools().ok();
    let ffmpeg_hw = tools
        .as_ref()
        .map(probe_ffmpeg_hw_encoders)
        .unwrap_or_default();
    let models = discover_cutout_models();

    let summary = format!(
        "CUDA={} | NVENC={} (v{}) | D3D11 SM5.0={} ({}) | MF={}/{} | Threads={} | ORT={} (RVM={} Depth={} UF={}) | FFmpeg={} [{}] | Cam={}",
        cuda_ok,
        nv.hevc_10bit_p010_ok,
        nv.nvenc_api_ver,
        gpu.d3dcompiler_ok,
        gpu.adapter_name,
        mf_decode_ok,
        mf_encode_ok,
        cpu_threads,
        models.ort_dll.is_some(),
        models.rvm_onnx.is_some(),
        models.depth_onnx.is_some(),
        models.ultraface_onnx.is_some(),
        tools.is_some(),
        ffmpeg_hw.summary(),
        cam.primary_camera_name
    );

    CutoutHardwareAudit {
        cuda_ok,
        ada_nvenc_ok: nv.ada_8th_gen_hw && nv.hevc_10bit_p010_ok,
        nvenc_api_ver: nv.nvenc_api_ver,
        d3d11_adapter: gpu.adapter_name,
        d3d11_sm50_ok: gpu.d3dcompiler_ok,
        mf_decode_ok,
        mf_encode_ok,
        cpu_threads,
        camera_name: cam.primary_camera_name,
        ffmpeg_ok: tools.is_some(),
        ffmpeg_path: tools.map(|t| t.ffmpeg.display().to_string()).unwrap_or_default(),
        ffmpeg_hw,
        models,
        summary,
    }
}


pub(crate) fn remux_to_mp4(
    tools: &ToolPaths,
    raw_video: &Path,
    is_av1_ivf: bool,
    au_pts: &[u64],
    fps_num: u32,
    fps_den: u32,
    subject_audio_src: Option<&Path>,
    bg_audio_src: Option<&Path>,
    trim_in_s: f64,
    master_voice_lufs: bool,
    mix_bg_audio_db: Option<f32>,
    out_mp4: &Path,
) -> Result<(), String> {
    let ts_tmp = raw_video.with_extension("hc_tmp.ts");
    let _ts_guard = TempFileGuard::new(ts_tmp.clone());
    let use_ts = if !is_av1_ivf && !au_pts.is_empty() {
        match wrap_hevc_annexb_to_mpegts(raw_video, au_pts, fps_num.max(1), fps_den.max(1), &ts_tmp) {
            Ok(au_count) if au_count as usize == au_pts.len() => true,
            Ok(au_count) => {
                hc_log_event(
                    "WARN",
                    &format!(
                        "HEVC TS AU count mismatch (got {au_count}, expected {}); falling back to raw -r",
                        au_pts.len()
                    ),
                );
                false
            }
            Err(e) => {
                hc_log_event("WARN", &format!("HEVC TS wrap failed ({e}); falling back to raw -r"));
                false
            }
        }
    } else {
        false
    };

    let run_once = |with_voice_af: bool, with_bg_mix: bool| -> Result<(), String> {
        let mut cmd = Command::new(&tools.ffmpeg);
        cmd.args(["-v", "error", "-y", "-avoid_negative_ts", "make_zero"]);
        if use_ts {
            cmd.arg("-i").arg(&ts_tmp);
        } else {
            if !is_av1_ivf {
                cmd.args(["-r", &format!("{}/{}", fps_num.max(1), fps_den.max(1)), "-f", "hevc"]);
            }
            cmd.arg("-i").arg(raw_video);
        }
        if let Some(aud_src) = subject_audio_src {
            if trim_in_s > 0.02 {
                cmd.args(["-ss", &format!("{trim_in_s:.3}")]);
            }
            cmd.arg("-i").arg(aud_src);
            if with_bg_mix {
                if let Some(bg_aud) = bg_audio_src {
                    cmd.args(["-stream_loop", "-1", "-i"]).arg(bg_aud);
                    let db = mix_bg_audio_db.unwrap_or(-22.0).clamp(-48.0, 0.0);
                    let voice_chain = if with_voice_af {
                        format!("[1:a:0]{VOICE_MASTER_AF}[v0];")
                    } else {
                        "[1:a:0]anull[v0];".to_string()
                    };
                    let fc = format!(
                        "{voice_chain}[2:a:0]volume={db:.1}dB[b0];[v0][b0]amix=inputs=2:duration=first:dropout_transition=2[aout]"
                    );
                    cmd.args(["-filter_complex", &fc, "-map", "0:v:0", "-map", "[aout]"]);
                }
            } else {
                cmd.args(["-map", "0:v:0", "-map", "1:a:0?"]);
                if with_voice_af {
                    cmd.args(["-af", VOICE_MASTER_AF]);
                }
            }
            cmd.args(["-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest"]);
        } else {
            cmd.args(["-map", "0:v:0", "-c:v", "copy"]);
        }
        if !is_av1_ivf {
            // Required for Apple QuickTime / iOS / macOS / Chrome HEVC MP4 playback!
            cmd.args(["-tag:v", "hvc1"]);
        }
        cmd.args([
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-color_range", "tv",
            "-movflags", "+faststart",
        ])
        .arg(out_mp4)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
        apply_no_window(&mut cmd);
        let out = cmd.output().map_err(|e| format!("ffmpeg remux failed: {e}"))?;
        if !out.status.success() {
            let err_txt = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(format!("ffmpeg remux exited with {} ({err_txt})", out.status));
        }
        Ok(())
    };

    let want_bg = subject_audio_src.is_some() && bg_audio_src.is_some() && mix_bg_audio_db.is_some();
    let mut res = run_once(master_voice_lufs, want_bg);
    if res.is_err() && want_bg {
        // Retry keeping -14 LUFS voice master before disabling audio filters completely.
        res = run_once(master_voice_lufs, false);
    }
    if res.is_err() && master_voice_lufs {
        res = run_once(false, false);
    }
    res
}

fn media_has_audio_stream(tools: &ToolPaths, path: &Path) -> bool {
    let mut cmd = Command::new(&tools.ffprobe);
    cmd.args([
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "csv=p=0",
    ])
    .arg(path)
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    apply_no_window(&mut cmd);
    match cmd.output() {
        Ok(out) => out.status.success() && !String::from_utf8_lossy(&out.stdout).trim().is_empty(),
        Err(_) => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_alpha_webm_encoder(
    tools: &ToolPaths,
    out_webm: &Path,
    w: u32,
    h: u32,
    fps_num: u32,
    fps_den: u32,
    cq: u8,
    subject_audio_src: Option<&Path>,
    bg_audio_src: Option<&Path>,
    trim_in_s: f64,
    master_voice_lufs: bool,
    mix_bg_audio_db: Option<f32>,
) -> Result<(ChildGuard, String), String> {
    let q = cq.clamp(16, 40).to_string();
    let err_log = make_ff_stderr_path();
    let err_stdio = std::fs::File::create(&err_log)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba"])
        .args(["-s", &format!("{w}x{h}")])
        .args(["-r", &format!("{}/{}", fps_num.max(1), fps_den.max(1))])
        .args(["-i", "pipe:0"]);
    if let Some(aud) = subject_audio_src.filter(|p| media_has_audio_stream(tools, p)) {
        if trim_in_s > 0.02 {
            cmd.args(["-ss", &format!("{trim_in_s:.3}")]);
        }
        cmd.arg("-i").arg(aud);
        if let (Some(bg_aud), Some(db_raw)) = (bg_audio_src.filter(|p| media_has_audio_stream(tools, p)), mix_bg_audio_db) {
            cmd.args(["-stream_loop", "-1", "-i"]).arg(bg_aud);
            let db = db_raw.clamp(-48.0, 0.0);
            let voice_chain = if master_voice_lufs {
                format!("[1:a:0]{VOICE_MASTER_AF}[v0];")
            } else {
                "[1:a:0]anull[v0];".to_string()
            };
            let fc = format!(
                "{voice_chain}[2:a:0]volume={db:.1}dB[b0];[v0][b0]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            );
            cmd.args(["-filter_complex", &fc, "-map", "0:v:0", "-map", "[aout]"]);
        } else {
            cmd.args(["-map", "0:v:0", "-map", "1:a:0?"]);
            if master_voice_lufs {
                cmd.args(["-af", VOICE_MASTER_AF]);
            }
        }
        cmd.args(["-c:a", "libopus", "-b:a", "128k", "-shortest"]);
    }
    cmd.args([
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-b:v", "0",
        "-crf", &q,
        "-auto-alt-ref", "0",
        "-row-mt", "1",
        "-deadline", "realtime",
        "-cpu-used", "5",
    ])
    .arg(out_webm)
    .stdin(Stdio::piped())
    .stderr(err_stdio);
    apply_no_window(&mut cmd);
    let child = cmd.spawn().map_err(|e| {
        let _ = std::fs::remove_file(&err_log);
        format!("spawn alpha webm encoder failed: {e}")
    })?;
    Ok((ChildGuard::new(child, Some(err_log)), "FFmpeg VP9 Alpha (yuva420p)".to_string()))
}

fn h264_level_for(w: u32, h: u32, fps_num: u32, fps_den: u32) -> &'static str {
    let px = (w as u64).saturating_mul(h as u64);
    let fps = (fps_num.max(1) as f64) / (fps_den.max(1) as f64);
    if px <= 1920 * 1080 && fps <= 61.0 {
        "4.2"
    } else if px <= 3840 * 2160 && fps <= 31.0 {
        "5.1"
    } else {
        "5.2"
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_ffmpeg_video_encoder(
    tools: &ToolPaths,
    out_mp4: &Path,
    w: u32,
    h: u32,
    fps_num: u32,
    fps_den: u32,
    codec: CutoutCodec,
    cq: u8,
    subject_audio_src: Option<&Path>,
    bg_audio_src: Option<&Path>,
    trim_in_s: f64,
    master_voice_lufs: bool,
    mix_bg_audio_db: Option<f32>,
) -> Result<(ChildGuard, String), String> {
    let hw = probe_ffmpeg_hw_encoders(tools);
    let q = cq.clamp(12, 32).to_string();
    let err_log = make_ff_stderr_path();
    let err_stdio = std::fs::File::create(&err_log)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let (vcodec, extra_args): (&str, Vec<&str>) = match codec {
        CutoutCodec::FfmpegH264 => {
            if hw.h264_nvenc {
                ("h264_nvenc", vec!["-preset", "p5", "-rc", "vbr", "-cq", &q])
            } else if hw.h264_amf {
                ("h264_amf", vec!["-quality", "balanced", "-rc", "cqp", "-qp_i", &q, "-qp_p", &q])
            } else if hw.h264_qsv {
                ("h264_qsv", vec!["-preset", "fast", "-global_quality", &q])
            } else {
                ("libx264", vec!["-preset", "fast", "-crf", &q])
            }
        }
        _ => {
            if hw.hevc_nvenc {
                ("hevc_nvenc", vec!["-preset", "p5", "-rc", "vbr", "-cq", &q])
            } else if hw.hevc_amf {
                ("hevc_amf", vec!["-quality", "balanced", "-rc", "cqp", "-qp_i", &q, "-qp_p", &q])
            } else if hw.hevc_qsv {
                ("hevc_qsv", vec!["-preset", "fast", "-global_quality", &q])
            } else {
                ("libx265", vec!["-preset", "fast", "-crf", &q])
            }
        }
    };
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "nv12"])
        .args(["-s", &format!("{w}x{h}")])
        .args(["-r", &format!("{}/{}", fps_num.max(1), fps_den.max(1))])
        .args(["-i", "pipe:0"]);
    if let Some(aud) = subject_audio_src.filter(|p| media_has_audio_stream(tools, p)) {
        if trim_in_s > 0.02 {
            cmd.args(["-ss", &format!("{trim_in_s:.3}")]);
        }
        cmd.arg("-i").arg(aud);
        if let (Some(bg_aud), Some(db_raw)) = (bg_audio_src.filter(|p| media_has_audio_stream(tools, p)), mix_bg_audio_db) {
            cmd.args(["-stream_loop", "-1", "-i"]).arg(bg_aud);
            let db = db_raw.clamp(-48.0, 0.0);
            let voice_chain = if master_voice_lufs {
                format!("[1:a:0]{VOICE_MASTER_AF}[v0];")
            } else {
                "[1:a:0]anull[v0];".to_string()
            };
            let fc = format!(
                "{voice_chain}[2:a:0]volume={db:.1}dB[b0];[v0][b0]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            );
            cmd.args(["-filter_complex", &fc, "-map", "0:v:0", "-map", "[aout]"]);
        } else {
            cmd.args(["-map", "0:v:0", "-map", "1:a:0?"]);
            if master_voice_lufs {
                cmd.args(["-af", VOICE_MASTER_AF]);
            }
        }
        cmd.args(["-c:a", "aac", "-b:a", "256k", "-shortest"]);
    }
    cmd.args(["-c:v", vcodec]);
    cmd.args(&extra_args);
    if vcodec.contains("hevc") || vcodec == "libx265" {
        cmd.args(["-tag:v", "hvc1"]);
    } else if vcodec.contains("h264") || vcodec == "libx264" {
        let lvl = h264_level_for(w, h, fps_num, fps_den);
        cmd.args(["-profile:v", "high", "-level:v", lvl]);
    }
    cmd.args([
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-color_range", "tv",
        "-movflags", "+faststart",
    ])
    .arg(out_mp4)
    .stdin(Stdio::piped())
    .stderr(err_stdio);
    apply_no_window(&mut cmd);
    let child = cmd.spawn().map_err(|e| {
        let _ = std::fs::remove_file(&err_log);
        format!("spawn ffmpeg encoder failed: {e}")
    })?;
    Ok((ChildGuard::new(child, Some(err_log)), format!("FFmpeg {vcodec}")))
}


pub(crate) const VOICE_MASTER_AF: &str = "highpass=f=75,afftdn=nf=-25,loudnorm=I=-14:TP=-1.5:LRA=11";

#[derive(Clone, Debug, Default)]
pub struct CutoutBenchRow {
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub cuda_ms: f64,
    pub cuda_fps: f64,
    pub qp_gain_pct: f32,
}

#[derive(Clone, Debug, Default)]
pub struct CutoutBenchReport {
    pub hw: CutoutHardwareAudit,
    pub cuda_rows: Vec<CutoutBenchRow>,
    pub full_gpu_1080p_ms: f64,
    pub full_gpu_1080p_fps: f64,
    pub d3d11_1080p: D3d11CutoutBench,
    pub pic_qp_stats: CutoutQpStats,
    pub vid_qp_stats: CutoutQpStats,
    pub summary: String,
}

pub fn run_cutout_benchmark() -> CutoutBenchReport {
    let hw = probe_cutout_hardware();
    let mut cuda_rows = Vec::new();
    let opt = CutoutOpticalSettings::default();

    for &(label, w, h, has_l2) in &[
        ("1080p_Pic2", 1920u32, 1080u32, false),
        ("1080p_Pic3", 1920u32, 1080u32, true),
        ("4K_Pic3", 3840u32, 2160u32, true),
    ] {
        let (wu, hu) = (w as usize, h as usize);
        let fg = vec![180u8; wu * hu * 4];
        let bg = vec![60u8; wu * hu * 4];
        let mut alpha = vec![0.0f32; wu * hu];
        for y in (hu / 5)..hu {
            for x in (wu * 3 / 10)..(wu * 7 / 10) {
                alpha[y * wu + x] = 1.0;
            }
        }
        let (_, qs) = build_alpha_driven_qp_delta_map(
            &alpha,
            wu,
            hu,
            &[[0.4, 0.2, 0.6, 0.45]],
            32,
            true,
            opt.bg_bokeh,
        );
        let u = CutoutCompUniforms::from_settings(
            &opt,
            &Default::default(),
            [0.4, 0.2, 0.6, 0.45],
            [0.0, 0.0],
            1,
            has_l2,
            true,
        );
        if let Ok(mut cc) = CudaCutoutCompositor::try_new(wu, hu, true) {
            let l2_opt = if has_l2 { Some(bg.as_slice()) } else { None };
            let _ = cc.upload_bg_layers(&bg, &bg, l2_opt);
            let _ = cc.composite_to_dev_yuv(&fg, &alpha, &u, false);
            let t0 = Instant::now();
            for _ in 0..8 {
                let _ = cc.composite_to_dev_yuv(&fg, &alpha, &u, false);
            }
            let ms = (t0.elapsed().as_secs_f64() * 1000.0 / 8.0).max(0.01);
            cuda_rows.push(CutoutBenchRow {
                label: label.to_string(),
                width: w,
                height: h,
                cuda_ms: ms,
                cuda_fps: 1000.0 / ms,
                qp_gain_pct: qs.est_bitrate_gain_pct,
            });
        }
    }

    // Full GPU End-to-End 1080p Pipeline (CleanPlate S^3 + ColorGuided + Temporal + Unmix + AlphaQP + Comp in VRAM)
    let mut full_gpu_1080p_ms = 0.0f64;
    let mut full_gpu_1080p_fps = 0.0f64;
    if let Ok(mut cc) = CudaCutoutCompositor::try_new(1920, 1080, true) {
        let fg = vec![160u8; 1920 * 1080 * 4];
        let cp = vec![80u8; 1920 * 1080 * 4];
        let bg = vec![50u8; 1920 * 1080 * 4];
        let _ = cc.upload_clean_plate(&cp);
        let _ = cc.upload_bg_layers_wide(&bg, &bg, &bg, None);
        let u = CutoutCompUniforms::from_settings(
            &opt,
            &Default::default(),
            [0.4, 0.2, 0.6, 0.45],
            [0.0, 0.0],
            1,
            false,
            true,
        );
        let mut qp_tmp = Vec::new();
        // Warmup 2 frames (populates temporal prev frame)
        for _ in 0..2 {
            if let Ok(unmix) = cc.compute_clean_plate_matte_gpu_v14(&fg, [1.04, 1.0, 0.98], 0.70, 0.0, 0.0, None) {
                let _ = cc.compute_alpha_qp_and_stats_gpu([0.4, 0.2, 0.6, 0.45], 32, true, opt.bg_bokeh, &mut qp_tmp);
                let _ = cc.composite_from_dev_clean_yuv(&u, unmix, false);
            }
        }
        let t0 = Instant::now();
        let iters = 8usize;
        for _ in 0..iters {
            if let Ok(unmix) = cc.compute_clean_plate_matte_gpu_v14(&fg, [1.04, 1.0, 0.98], 0.70, 0.0, 0.0, None) {
                let _ = cc.compute_alpha_qp_and_stats_gpu([0.4, 0.2, 0.6, 0.45], 32, true, opt.bg_bokeh, &mut qp_tmp);
                let _ = cc.composite_from_dev_clean_yuv(&u, unmix, false);
            }
        }
        let ms = (t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64)).max(0.01);
        full_gpu_1080p_ms = ms;
        full_gpu_1080p_fps = 1000.0 / ms;
    }

    let d3d11_1080p = probe_and_bench_d3d11_cutout(1920, 1080);

    let (aw, ah) = (320usize, 180usize);
    let mut a_rep = vec![0.0f32; aw * ah];
    for y in 26..ah {
        for x in 108..212 {
            a_rep[y * aw + x] = 1.0;
        }
    }
    let (_, pic_qp_stats) = build_alpha_driven_qp_delta_map(
        &a_rep,
        aw,
        ah,
        &[[0.4, 0.16, 0.6, 0.45]],
        32,
        true,
        0.35,
    );
    let (_, vid_qp_stats) = build_alpha_driven_qp_delta_map(
        &a_rep,
        aw,
        ah,
        &[[0.4, 0.16, 0.6, 0.45]],
        32,
        false,
        0.35,
    );

    let summary = format!(
        "CUDA_rows={} | FullGPU_1080p={:.2}ms ({:.0}FPS) | D3D11_1080p={:.2}ms ({:.0}FPS) | AlphaQP_Gain: Pic={:.1}% Vid={:.1}%",
        cuda_rows.len(),
        full_gpu_1080p_ms,
        full_gpu_1080p_fps,
        d3d11_1080p.frame_ms,
        d3d11_1080p.fps,
        pic_qp_stats.est_bitrate_gain_pct,
        vid_qp_stats.est_bitrate_gain_pct,
    );

    CutoutBenchReport {
        hw,
        cuda_rows,
        full_gpu_1080p_ms,
        full_gpu_1080p_fps,
        d3d11_1080p,
        pic_qp_stats,
        vid_qp_stats,
        summary,
    }
}
