//! `budget_media_player.exe` — Ultra-Low-Budget 4K HDR10 HyperTSR + Optical Flow (Any-Hz)
//! + 96 kHz / 24-bit Hi-Fi Audio Media Player (Pure Rust, Zero External Crates, Zero CUDA).
//!
//! CLI:
//!   budget_media_player --audit       Probe GPU, display Hz/HDR10, WASAPI 24/96 & Media Foundation
//!   budget_media_player --bench       Run live 1080p->4K HDR10 SM5.0 + 96kHz/24-bit benchmark
//!   budget_media_player --demo        Launch GUI playing built-in HDR/Flow/96kHz live demo
//!   budget_media_player <file>        Launch GUI playing any video or audio file
//!   budget_media_player --version | --help

#![allow(non_snake_case, non_camel_case_types)]

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use stackc::bmp_audio::{
    probe_wasapi_default_endpoint, AudioAirPreset, HiFi96kUpsampler, WasapiPlayer,
};
use stackc::bmp_d3d11_video::{
    probe_display_and_gpu, run_budget_player_benchmark, verify_video_render_nv12,
    BudgetVideoConfig, D3d11BudgetRenderer,
};
use stackc::bmp_media::{
    open_media_file, probe_media_foundation, DecodedVideoFrame, MediaDecoder, MediaInfo,
    MediaPacket, SyntheticMediaSource,
};

const APP_VERSION: &str = "1.1.0";

fn print_bmp_help() {
    println!(
        "Budget Media Player v{APP_VERSION} — 4K HDR10 HyperTSR + Optical Flow + 96kHz/24-bit Player\n\
         Usage:\n\
           budget_media_player                  Open player window (drag & drop or Ctrl+O)\n\
           budget_media_player <file>           Open and play a video or audio file\n\
           budget_media_player --demo           Play built-in 24fps HDR/Optical-Flow/96kHz demo\n\
           budget_media_player --audit          Probe GPU, display Hz/HDR10, WASAPI & Media Foundation\n\
           budget_media_player --bench          Live D3D11 1080p->4K HDR10 + 96k/24b benchmark\n\
           budget_media_player --probe <file>   Open & decode first packets to verify playback\n\
           budget_media_player --verify-render <file>  Decode + GPU render + pixel readback check\n\
           budget_media_player --version | --help\n\
         Controls:\n\
           Space        Play / Pause            O / Ctrl+O   Open File\n\
           D            Built-in Live Demo      F11/Alt+Ent  Fullscreen (or double-click)\n\
           Left/Right   Seek -/+5s (Shift 30s)  Up/Down/Whl  Volume\n\
           M            Mute                    H            Toggle HDR10\n\
           T            Toggle HyperTSR         G            Toggle Optical Flow\n\
           A            Cycle Audio Air Mode    Q            Cycle Quality Tier\n\
           Esc          Exit Fullscreen / Quit"
    );
}

fn run_audit() -> ExitCode {
    let gpu = probe_display_and_gpu();
    let wa = probe_wasapi_default_endpoint();
    let mf = probe_media_foundation();
    println!("=== Budget Media Player v{APP_VERSION} Hardware & Runtime Audit ===");
    println!("GPU / Display    : {}", gpu.detail);
    println!("Screen Refresh   : {:.3} Hz ({:.3} ms period)", gpu.exact_hz, gpu.frame_period_ms);
    println!(
        "WASAPI Audio     : ok={} | mix={} Hz / {}b | excl_24b_96k={} | {}",
        wa.ok, wa.mix_rate_hz, wa.mix_bits, wa.exclusive_24b_96k_supported, wa.note
    );
    println!(
        "Media Foundation : mfplat={} | mfreadwrite={} | ffmpeg_fallback={} | {}",
        mf.mfplat_ok, mf.mfreadwrite_ok, mf.ffmpeg_fallback_available, mf.detail
    );
    ExitCode::SUCCESS
}

fn run_bmp_bench() -> ExitCode {
    match run_budget_player_benchmark() {
        Ok(b) => {
            println!("=== Budget Media Player v{APP_VERSION} Live 4K HDR10 + 96kHz/24-bit Benchmark ===");
            println!("Adapter          : {}", b.audit.detail);
            println!(
                "HLSL SM5/4       : {}/8 shaders compiled live via d3dcompiler",
                b.shaders_compiled
            );
            println!(
                "1080p->4K HDR10  : {}x{} | {:.2} ms/frame | {:.1} FPS (HyperTSR + 1/8-res Optical Flow)",
                b.offscreen_w, b.offscreen_h, b.gpu_4k_frame_ms, b.gpu_4k_fps
            );
            println!(
                "96 kHz / 24-bit  : avx2_fma={} | {:.1} us per 10ms block | {:.1}x realtime headroom | peak={:.2} dBFS",
                b.audio_avx2_used, b.audio_10ms_us, b.audio_realtime_headroom_x, b.audio_peak_dbfs
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("BENCH_ERR|{e}");
            ExitCode::FAILURE
        }
    }
}

fn run_bmp_probe(path: &Path) -> ExitCode {
    let mut dec = match open_media_file(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("PROBE_ERR|file={}|err={e}", path.display());
            return ExitCode::FAILURE;
        }
    };
    let info = dec.info().clone();
    let mut vid_cnt = 0usize;
    let mut aud_cnt = 0usize;
    let mut aud_samples = 0usize;
    let mut first_pts: Option<f64> = None;
    let mut last_err = String::new();
    for _ in 0..16 {
        match dec.read_next_packet() {
            Ok(MediaPacket::Video(v)) => {
                if first_pts.is_none() {
                    first_pts = Some(v.pts_s);
                }
                vid_cnt += 1;
            }
            Ok(MediaPacket::Audio(a)) => {
                if first_pts.is_none() {
                    first_pts = Some(a.pts_s);
                }
                aud_samples += a.interleaved_f32.len();
                aud_cnt += 1;
            }
            Ok(MediaPacket::Eof) => break,
            Err(e) => {
                last_err = e;
                break;
            }
        }
        if (vid_cnt >= 2 || !info.has_video) && (aud_cnt >= 2 || !info.has_audio) {
            break;
        }
    }
    println!(
        "PROBE_OK|backend={}|video={}({}x{}@{:.2}fps)|audio={}({}Hz/{}ch)|dur={:.2}s|vid_pkts={}|aud_pkts={}|aud_samples={}|first_pts={:.3}s|err={}",
        info.backend_name,
        info.has_video,
        info.width,
        info.height,
        info.fps_f64(),
        info.has_audio,
        info.audio_rate_hz,
        info.audio_channels,
        info.duration_s,
        vid_cnt,
        aud_cnt,
        aud_samples,
        first_pts.unwrap_or(0.0),
        if last_err.is_empty() { "none" } else { last_err.as_str() }
    );
    if vid_cnt == 0 && aud_cnt == 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn run_bmp_verify_render(path: &Path) -> ExitCode {
    let mut dec = match open_media_file(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("RENDER_ERR|file={}|err={e}", path.display());
            return ExitCode::FAILURE;
        }
    };
    let info = dec.info().clone();
    let mut vid_frame: Option<DecodedVideoFrame> = None;
    for _ in 0..32 {
        match dec.read_next_packet() {
            Ok(MediaPacket::Video(v)) => {
                vid_frame = Some(v);
                break;
            }
            Ok(MediaPacket::Audio(_)) => continue,
            Ok(MediaPacket::Eof) => break,
            Err(e) => {
                eprintln!("RENDER_ERR|file={}|err={e}", path.display());
                return ExitCode::FAILURE;
            }
        }
    }
    let Some(vf) = vid_frame else {
        eprintln!("RENDER_ERR|file={}|err=no video frame decoded", path.display());
        return ExitCode::FAILURE;
    };
    let y_mean = if vf.nv12_y.is_empty() {
        0.0
    } else {
        vf.nv12_y.iter().map(|&b| b as f64).sum::<f64>() / (vf.nv12_y.len() as f64)
    };
    let y_max = vf.nv12_y.iter().copied().max().unwrap_or(0);
    match verify_video_render_nv12(vf.width, vf.height, &vf.nv12_y, &vf.nv12_uv) {
        Ok((mean_luma, min_luma, max_luma)) => {
            println!(
                "RENDER_OK|file={}|backend={}|src={}x{}|y_mean={:.1}|y_max={}|mean_luma={:.2}|min={}|max={}",
                path.display(),
                info.backend_name,
                vf.width,
                vf.height,
                y_mean,
                y_max,
                mean_luma,
                min_luma,
                max_luma
            );
            if max_luma == 0 {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("RENDER_ERR|file={}|err={e}", path.display());
            ExitCode::FAILURE
        }
    }
}

#[derive(Default)]
struct SharedMediaState {
    info: MediaInfo,
    video_q: VecDeque<DecodedVideoFrame>,
    audio_clock_s: f64,
    wasapi_mode: String,
    spectrum_32: [f32; 32],
    last_error: String,
    eof: bool,
}

struct PlaybackSession {
    shared: Arc<Mutex<SharedMediaState>>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    seek_req: Arc<Mutex<Option<f64>>>,
    volume: Arc<Mutex<f32>>,
    muted: Arc<AtomicBool>,
    air_preset: Arc<Mutex<AudioAirPreset>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl PlaybackSession {
    fn start_source(
        mut dec: Box<dyn MediaDecoder>,
        init_vol: f32,
        init_muted: bool,
        init_air: AudioAirPreset,
    ) -> Self {
        let info = dec.info().clone();
        let shared = Arc::new(Mutex::new(SharedMediaState {
            info: info.clone(),
            wasapi_mode: "Initializing...".to_string(),
            ..Default::default()
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let seek_req = Arc::new(Mutex::new(None));
        let volume = Arc::new(Mutex::new(init_vol));
        let muted = Arc::new(AtomicBool::new(init_muted));
        let air_preset = Arc::new(Mutex::new(init_air));

        let sh_c = Arc::clone(&shared);
        let st_c = Arc::clone(&stop);
        let pa_c = Arc::clone(&paused);
        let sk_c = Arc::clone(&seek_req);
        let vl_c = Arc::clone(&volume);
        let mu_c = Arc::clone(&muted);
        let ar_c = Arc::clone(&air_preset);

        let worker = thread::spawn(move || {
            let mut wasapi = WasapiPlayer::open(false).ok();
            let mode_str = wasapi
                .as_ref()
                .map(|w| w.mode_label().to_string())
                .unwrap_or_else(|| "Silent (no audio device)".to_string());
            if let Some(ref mut w) = wasapi {
                w.set_volume(init_vol);
                w.set_mute(init_muted);
                w.start();
            }
            if let Ok(mut s) = sh_c.lock() {
                s.wasapi_mode = mode_str;
            }

            let wasapi_rate = wasapi
                .as_ref()
                .map(|w| w.output_rate_hz())
                .unwrap_or(96_000);
            let mut upsampler =
                HiFi96kUpsampler::with_target_rate(info.audio_rate_hz.max(8_000), wasapi_rate, init_air);
            let mut clock_base_s = 0.0_f64;
            let mut wall_origin = Instant::now();
            let mut pause_accum = Duration::ZERO;
            let mut pause_at: Option<Instant> = None;
            let mut clock_origin_wasapi = 0.0_f64;
            let mut audio_frames_written = 0u64;
            let mut media_pts_origin: Option<f64> = None;

            while !st_c.load(Ordering::Relaxed) {
                if pa_c.load(Ordering::Relaxed) {
                    if pause_at.is_none() {
                        pause_at = Some(Instant::now());
                        if let Some(ref mut w) = wasapi {
                            w.stop();
                        }
                    }
                    thread::sleep(Duration::from_millis(12));
                    continue;
                } else if let Some(t0) = pause_at.take() {
                    pause_accum += t0.elapsed();
                    if let Some(ref mut w) = wasapi {
                        w.start();
                    }
                }

                if let Ok(mut sq) = sk_c.lock() {
                    if let Some(target_s) = sq.take() {
                        let _ = dec.seek_seconds(target_s);
                        upsampler.reset();
                        clock_base_s = target_s.max(0.0);
                        wall_origin = Instant::now();
                        pause_accum = Duration::ZERO;
                        audio_frames_written = 0;
                        if let Some(ref mut w) = wasapi {
                            w.stop();
                            w.reset();
                            w.start();
                            clock_origin_wasapi = w.clock_seconds();
                        }
                        if let Ok(mut s) = sh_c.lock() {
                            s.video_q.clear();
                            s.audio_clock_s = clock_base_s;
                            s.eof = false;
                        }
                    }
                }

                if let Some(ref mut w) = wasapi {
                    if let Ok(v) = vl_c.lock() {
                        w.set_volume(*v);
                    }
                    w.set_mute(mu_c.load(Ordering::Relaxed));
                }
                if let Ok(ap) = ar_c.lock() {
                    upsampler.set_preset(*ap);
                }

                let cur_clock = if info.has_audio && audio_frames_written > 0 {
                    if let Some(ref w) = wasapi {
                        let wc = w.clock_seconds();
                        if wc > clock_origin_wasapi {
                            clock_base_s + (wc - clock_origin_wasapi)
                        } else {
                            clock_base_s + wall_origin.elapsed().saturating_sub(pause_accum).as_secs_f64()
                        }
                    } else {
                        clock_base_s + wall_origin.elapsed().saturating_sub(pause_accum).as_secs_f64()
                    }
                } else {
                    clock_base_s + wall_origin.elapsed().saturating_sub(pause_accum).as_secs_f64()
                };
                if let Ok(mut s) = sh_c.lock() {
                    s.audio_clock_s = cur_clock;
                }

                // Backpressure: keep bounded queue of 16 decoded NV12 frames so audio bursts never starve.
                let q_len = sh_c.lock().map(|s| s.video_q.len()).unwrap_or(0);
                if q_len >= 16 {
                    thread::sleep(Duration::from_millis(4));
                    continue;
                }

                match dec.read_next_packet() {
                    Ok(MediaPacket::Video(mut vf)) => {
                        let off = *media_pts_origin.get_or_insert(vf.pts_s);
                        vf.pts_s = (vf.pts_s - off).max(0.0);
                        if let Ok(mut s) = sh_c.lock() {
                            if vf.width > 0 && vf.height > 0 && (s.info.width != vf.width || s.info.height != vf.height) {
                                s.info.width = vf.width;
                                s.info.height = vf.height;
                            }
                            s.video_q.push_back(vf);
                        }
                    }
                    Ok(MediaPacket::Audio(ac)) => {
                        if media_pts_origin.is_none() {
                            media_pts_origin = Some(ac.pts_s);
                        }
                        upsampler.set_source_rate(ac.sample_rate_hz);
                        let blk = upsampler.process_interleaved(&ac.interleaved_f32, ac.channels);
                        if let Ok(mut s) = sh_c.lock() {
                            s.spectrum_32 = blk.spectrum_32;
                        }
                        if let Some(ref mut w) = wasapi {
                            let mut off = 0usize;
                            let total = blk.left_i24.len();
                            let out_sr = (w.output_rate_hz().max(8_000) as f64) / 1000.0;
                            let _ = out_sr;
                            while off < total && !st_c.load(Ordering::Relaxed) && !pa_c.load(Ordering::Relaxed) {
                                let wrote = w.write_block(&blk, off);
                                if wrote == 0 {
                                    thread::sleep(Duration::from_millis(2));
                                } else {
                                    off += wrote;
                                    audio_frames_written = audio_frames_written.saturating_add(wrote as u64);
                                }
                            }
                        } else {
                            let out_sr_ms = (wasapi_rate.max(8_000) as f64) / 1000.0;
                            let dur_ms = (blk.left_i24.len() as f64 / out_sr_ms).clamp(1.0, 40.0) as u64;
                            thread::sleep(Duration::from_millis(dur_ms));
                        }
                    }
                    Ok(MediaPacket::Eof) => {
                        if let Ok(mut s) = sh_c.lock() {
                            s.eof = true;
                        }
                        thread::sleep(Duration::from_millis(20));
                    }
                    Err(e) => {
                        if let Ok(mut s) = sh_c.lock() {
                            s.last_error = e;
                            s.eof = true;
                        }
                        break;
                    }
                }
            }
        });

        Self {
            shared,
            stop,
            paused,
            seek_req,
            volume,
            muted,
            air_preset,
            worker: Some(worker),
        }
    }

    fn stop_and_join(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(windows)]
mod gui {
    use super::*;
    use stackc::ide_win32::{to_wide, HWND, LPARAM, LRESULT, MSG, PAINTSTRUCT, RECT, WNDCLASSEXW, WPARAM};
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_POPUP: u32 = 0x8000_0000;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;
    const PM_REMOVE: u32 = 0x0001;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_PAINT: u32 = 0x000F;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const WM_LBUTTONDBLCLK: u32 = 0x0203;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WM_DROPFILES: u32 = 0x0233;
    const GWL_STYLE: i32 = -16;
    const SWP_FRAMECHANGED: u32 = 0x0020;
    const SWP_NOZORDER: u32 = 0x0004;
    const VK_RETURN: usize = 0x0D;
    const VK_ESCAPE: usize = 0x1B;
    const VK_SPACE: usize = 0x20;
    const VK_LEFT: usize = 0x25;
    const VK_UP: usize = 0x26;
    const VK_RIGHT: usize = 0x27;
    const VK_DOWN: usize = 0x28;
    const VK_SHIFT: i32 = 0x10;
    const VK_CONTROL: i32 = 0x11;
    const VK_F11: usize = 0x7A;
    const CS_DBLCLKS: u32 = 0x0008;

    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: u32,
        hwnd_owner: HWND,
        h_instance: *mut c_void,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: u32,
        n_filter_index: u32,
        lpstr_file: *mut u16,
        n_max_file: u32,
        lpstr_file_title: *mut u16,
        n_max_file_title: u32,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: u32,
        n_file_offset: u16,
        n_file_extension: u16,
        lpstr_def_ext: *const u16,
        l_cust_data: LPARAM,
        lpfn_hook: *mut c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: u32,
        flags_ex: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct MonitorInfo {
        cb_size: u32,
        rc_monitor: RECT,
        rc_work: RECT,
        dw_flags: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn LoadLibraryA(name: *const u8) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(
            ex: u32,
            cls: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: HWND,
            menu: *mut c_void,
            inst: *mut c_void,
            param: *mut c_void,
        ) -> HWND;
        fn DefWindowProcW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn PeekMessageW(msg: *mut MSG, hwnd: HWND, mn: u32, mx: u32, rem: u32) -> i32;
        fn TranslateMessage(msg: *const MSG) -> i32;
        fn DispatchMessageW(msg: *const MSG) -> LRESULT;
        fn PostQuitMessage(code: i32);
        fn SetWindowTextW(hwnd: HWND, text: *const u16) -> i32;
        fn GetClientRect(hwnd: HWND, rect: *mut RECT) -> i32;
        fn GetWindowRect(hwnd: HWND, rect: *mut RECT) -> i32;
        fn GetWindowLongW(hwnd: HWND, idx: i32) -> i32;
        fn SetWindowLongW(hwnd: HWND, idx: i32, val: i32) -> i32;
        fn SetWindowPos(hwnd: HWND, after: HWND, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
        fn GetSystemMetrics(idx: i32) -> i32;
        fn GetKeyState(vk: i32) -> i16;
        fn BeginPaint(hwnd: HWND, ps: *mut PAINTSTRUCT) -> *mut c_void;
        fn EndPaint(hwnd: HWND, ps: *const PAINTSTRUCT) -> i32;
        fn LoadCursorW(inst: *mut c_void, name: usize) -> *mut c_void;
        fn IsIconic(hwnd: HWND) -> i32;
        fn MonitorFromWindow(hwnd: HWND, flags: u32) -> *mut c_void;
        fn GetMonitorInfoW(hmon: *mut c_void, info: *mut MonitorInfo) -> i32;
        fn MessageBoxW(hwnd: HWND, text: *const u16, caption: *const u16, utype: u32) -> i32;
    }

    unsafe fn enable_per_monitor_dpi_v2() {
        let h_u32 = LoadLibraryA(b"user32.dll\0".as_ptr());
        if h_u32 == 0 {
            return;
        }
        let p = GetProcAddress(h_u32, b"SetProcessDpiAwarenessContext\0".as_ptr());
        if !p.is_null() {
            type FnDpi = unsafe extern "system" fn(*mut c_void) -> i32;
            // SAFETY: `p` is non-null `SetProcessDpiAwarenessContext` from `user32.dll`.
            let f: FnDpi = std::mem::transmute_copy(&p);
            let _ = f((-4isize) as *mut c_void); // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        }
    }

    #[link(name = "shell32")]
    extern "system" {
        fn DragAcceptFiles(hwnd: HWND, accept: i32);
        fn DragQueryFileW(hdrop: *mut c_void, idx: u32, buf: *mut u16, cch: u32) -> u32;
        fn DragFinish(hdrop: *mut c_void);
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(ofn: *mut OpenFileNameW) -> i32;
    }

    enum UiCmd {
        OpenFile(PathBuf),
        OpenDialog,
        Demo,
        TogglePause,
        ToggleFullscreen,
        SeekDelta(f64),
        VolDelta(f32),
        ToggleMute,
        ToggleHdr,
        ToggleHyperTsr,
        ToggleFlow,
        CycleAir,
        CycleQuality,
        Escape,
    }

    static CMD_Q: std::sync::OnceLock<Mutex<VecDeque<UiCmd>>> = std::sync::OnceLock::new();
    static PENDING_SIZE: std::sync::OnceLock<Mutex<Option<(u32, u32)>>> = std::sync::OnceLock::new();

    fn push_cmd(c: UiCmd) {
        if let Some(m) = CMD_Q.get() {
            if let Ok(mut q) = m.lock() {
                q.push_back(c);
            }
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            WM_PAINT => {
                let mut ps = std::mem::zeroed::<PAINTSTRUCT>();
                let _ = BeginPaint(hwnd, &mut ps);
                let _ = EndPaint(hwnd, &ps);
                0
            }
            WM_SIZE => {
                let w = (lp as usize & 0xFFFF) as u32;
                let h = ((lp as usize >> 16) & 0xFFFF) as u32;
                if w >= 64 && h >= 64 {
                    if let Some(m) = PENDING_SIZE.get() {
                        if let Ok(mut g) = m.lock() {
                            *g = Some((w, h));
                        }
                    }
                }
                0
            }
            WM_DROPFILES => {
                let hdrop = wp as *mut c_void;
                let mut buf = vec![0u16; 1024];
                let len = DragQueryFileW(hdrop, 0, buf.as_mut_ptr(), buf.len() as u32);
                DragFinish(hdrop);
                if len > 0 {
                    let s = String::from_utf16_lossy(&buf[..len as usize]);
                    push_cmd(UiCmd::OpenFile(PathBuf::from(s)));
                }
                0
            }
            WM_LBUTTONDBLCLK => {
                push_cmd(UiCmd::ToggleFullscreen);
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wp >> 16) & 0xFFFF) as u16 as i16;
                push_cmd(UiCmd::VolDelta(if delta > 0 { 0.05 } else { -0.05 }));
                0
            }
            WM_SYSKEYDOWN => {
                if wp == VK_RETURN {
                    push_cmd(UiCmd::ToggleFullscreen);
                    return 0;
                }
                DefWindowProcW(hwnd, msg, wp, lp)
            }
            WM_KEYDOWN => {
                let shift = (GetKeyState(VK_SHIFT) & 0x8000u16 as i16) != 0;
                let ctrl = (GetKeyState(VK_CONTROL) & 0x8000u16 as i16) != 0;
                match wp {
                    VK_SPACE => push_cmd(UiCmd::TogglePause),
                    VK_ESCAPE => push_cmd(UiCmd::Escape),
                    VK_F11 => push_cmd(UiCmd::ToggleFullscreen),
                    VK_LEFT => push_cmd(UiCmd::SeekDelta(if shift { -30.0 } else { -5.0 })),
                    VK_RIGHT => push_cmd(UiCmd::SeekDelta(if shift { 30.0 } else { 5.0 })),
                    VK_UP => push_cmd(UiCmd::VolDelta(0.05)),
                    VK_DOWN => push_cmd(UiCmd::VolDelta(-0.05)),
                    k if k == b'O' as usize || (ctrl && k == b'O' as usize) => push_cmd(UiCmd::OpenDialog),
                    k if k == b'D' as usize => push_cmd(UiCmd::Demo),
                    k if k == b'M' as usize => push_cmd(UiCmd::ToggleMute),
                    k if k == b'H' as usize => push_cmd(UiCmd::ToggleHdr),
                    k if k == b'T' as usize => push_cmd(UiCmd::ToggleHyperTsr),
                    k if k == b'G' as usize => push_cmd(UiCmd::ToggleFlow),
                    k if k == b'A' as usize => push_cmd(UiCmd::CycleAir),
                    k if k == b'Q' as usize => push_cmd(UiCmd::CycleQuality),
                    _ => return DefWindowProcW(hwnd, msg, wp, lp),
                }
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    fn show_open_dialog(hwnd: HWND) -> Option<PathBuf> {
        let mut buf = vec![0u16; 1024];
        let mut filter: Vec<u16> = "Media Files (*.mp4;*.mkv;*.mov;*.webm;*.avi;*.wmv;*.flv;*.ts;*.mp3;*.flac;*.wav;*.m4a;*.ogg;*.opus)\0*.mp4;*.m4v;*.mov;*.mkv;*.webm;*.avi;*.wmv;*.flv;*.ts;*.m2ts;*.mpg;*.mpeg;*.vob;*.3gp;*.ogv;*.mp3;*.flac;*.wav;*.m4a;*.aac;*.wma;*.ogg;*.opus;*.aiff;*.alac;*.ac3;*.dts;*.mka\0All Files (*.*)\0*.*\0\0"
            .encode_utf16()
            .collect();
        let title = to_wide("Open Video or Audio File");
        let mut ofn = unsafe { std::mem::zeroed::<OpenFileNameW>() };
        ofn.l_struct_size = std::mem::size_of::<OpenFileNameW>() as u32;
        ofn.hwnd_owner = hwnd;
        ofn.lpstr_filter = filter.as_mut_ptr();
        ofn.lpstr_file = buf.as_mut_ptr();
        ofn.n_max_file = buf.len() as u32;
        ofn.lpstr_title = title.as_ptr();
        ofn.flags = 0x0008_0000 | 0x0000_1000 | 0x0000_0800; // EXPLORER | FILEMUSTEXIST | PATHMUSTEXIST
        if unsafe { GetOpenFileNameW(&mut ofn) } != 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(PathBuf::from(String::from_utf16_lossy(&buf[..end])))
        } else {
            None
        }
    }

    fn fmt_time(sec: f64) -> String {
        let s = sec.max(0.0) as u64;
        format!("{:02}:{:02}", s / 60, s % 60)
    }

    pub fn run_bmp_gui(initial_file: Option<PathBuf>, start_demo: bool) -> ExitCode {
        unsafe { enable_per_monitor_dpi_v2() };
        let _ = CMD_Q.set(Mutex::new(VecDeque::new()));
        let _ = PENDING_SIZE.set(Mutex::new(None));

        let audit = probe_display_and_gpu();
        let mut cfg = BudgetVideoConfig {
            hdr10_enabled: audit.hdr10_active,
            hdr_peak_nits: audit.max_luminance_nits.clamp(400.0, 2000.0),
            ..BudgetVideoConfig::default()
        };

        let cls = to_wide("BudgetMediaPlayerWnd");
        let title = to_wide("Budget Media Player v1.1.0 — Drop Video/Audio or Press D for Demo / O to Open");
        let hwnd = unsafe {
            let inst = GetModuleHandleW(null());
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_DBLCLKS,
                lpfnWndProc: wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: inst,
                hIcon: null_mut(),
                hCursor: LoadCursorW(null_mut(), 32512), // IDC_ARROW
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: cls.as_ptr(),
                hIconSm: null_mut(),
            };
            RegisterClassExW(&wc);
            let h = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                1280,
                720,
                null_mut(),
                null_mut(),
                inst,
                null_mut(),
            );
            if !h.is_null() {
                DragAcceptFiles(h, 1);
            }
            h
        };
        if hwnd.is_null() {
            eprintln!("Failed to create window");
            return ExitCode::FAILURE;
        }

        let mut rc = RECT::default();
        unsafe { GetClientRect(hwnd, &mut rc) };
        let cw = (rc.right - rc.left).max(64) as u32;
        let ch = (rc.bottom - rc.top).max(64) as u32;
        let mut renderer = match D3d11BudgetRenderer::new(hwnd, cw, ch, audit.hdr10_active) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("D3D11 init failed: {e}");
                let cap = to_wide("Budget Media Player — Graphics Init Error");
                let msg = to_wide(&format!("Direct3D 11 initialization failed:\n\n{e}"));
                unsafe { MessageBoxW(hwnd, msg.as_ptr(), cap.as_ptr(), 0x10) };
                return ExitCode::FAILURE;
            }
        };

        let mut vol = 0.85f32;
        let mut muted = false;
        let mut air = AudioAirPreset::NaturalAir;
        let mut session: Option<PlaybackSession> = None;
        let mut prev_vid: Option<DecodedVideoFrame> = None;
        let mut curr_vid: Option<DecodedVideoFrame> = None;
        let mut fullscreen = false;
        let mut saved_rect = RECT::default();
        let mut saved_style = 0i32;

        let mut last_status = String::new();
        if let Some(p) = initial_file {
            match open_media_file(&p) {
                Ok(dec) => session = Some(PlaybackSession::start_source(dec, vol, muted, air)),
                Err(e) => {
                    eprintln!("OPEN_ERR|{}: {e}", p.display());
                    last_status = format!("ERROR opening {}: {e}", p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
                    let wt = to_wide(&format!("Budget Media Player | {last_status}"));
                    unsafe { SetWindowTextW(hwnd, wt.as_ptr()) };
                }
            }
        } else if start_demo {
            let demo = Box::new(SyntheticMediaSource::new(1280, 720, 24));
            session = Some(PlaybackSession::start_source(demo, vol, muted, air));
        }

        let start_wall = Instant::now();
        let mut last_title = Instant::now();
        let mut msg = MSG::default();

        'outer: loop {
            while unsafe { PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) } != 0 {
                if msg.message == 0x0012 {
                    break 'outer;
                }
                unsafe {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }

            if let Some(m) = PENDING_SIZE.get() {
                if let Ok(mut g) = m.lock() {
                    if let Some((w, h)) = g.take() {
                        let _ = renderer.resize(w, h);
                    }
                }
            }

            while let Some(cmd) = CMD_Q.get().and_then(|m| m.lock().ok().and_then(|mut q| q.pop_front())) {
                match cmd {
                    UiCmd::OpenFile(p) => {
                        if let Some(s) = session.take() {
                            s.stop_and_join();
                        }
                        prev_vid = None;
                        curr_vid = None;
                        renderer.reset_temporal_state();
                        match open_media_file(&p) {
                            Ok(dec) => {
                                last_status.clear();
                                session = Some(PlaybackSession::start_source(dec, vol, muted, air));
                            }
                            Err(e) => {
                                eprintln!("OPEN_ERR|{}: {e}", p.display());
                                last_status = format!(
                                    "ERROR opening {}: {e}",
                                    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
                                );
                                let wt = to_wide(&format!("Budget Media Player | {last_status}"));
                                unsafe { SetWindowTextW(hwnd, wt.as_ptr()) };
                            }
                        }
                    }
                    UiCmd::OpenDialog => {
                        if let Some(p) = show_open_dialog(hwnd) {
                            push_cmd(UiCmd::OpenFile(p));
                        }
                    }
                    UiCmd::Demo => {
                        if let Some(s) = session.take() {
                            s.stop_and_join();
                        }
                        prev_vid = None;
                        curr_vid = None;
                        renderer.reset_temporal_state();
                        let demo = Box::new(SyntheticMediaSource::new(1280, 720, 24));
                        session = Some(PlaybackSession::start_source(demo, vol, muted, air));
                    }
                    UiCmd::TogglePause => {
                        if let Some(ref s) = session {
                            let cur = s.paused.load(Ordering::Relaxed);
                            s.paused.store(!cur, Ordering::Relaxed);
                        }
                    }
                    UiCmd::ToggleFullscreen => {
                        fullscreen = !fullscreen;
                        unsafe {
                            if fullscreen {
                                saved_style = GetWindowLongW(hwnd, GWL_STYLE);
                                GetWindowRect(hwnd, &mut saved_rect);
                                SetWindowLongW(hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as i32);
                                let hmon = MonitorFromWindow(hwnd, 2); // MONITOR_DEFAULTTONEAREST
                                let mut mi = MonitorInfo {
                                    cb_size: std::mem::size_of::<MonitorInfo>() as u32,
                                    ..Default::default()
                                };
                                let (mx, my, mw, mh) = if !hmon.is_null() && GetMonitorInfoW(hmon, &mut mi) != 0 {
                                    (
                                        mi.rc_monitor.left,
                                        mi.rc_monitor.top,
                                        mi.rc_monitor.right - mi.rc_monitor.left,
                                        mi.rc_monitor.bottom - mi.rc_monitor.top,
                                    )
                                } else {
                                    (0, 0, GetSystemMetrics(0), GetSystemMetrics(1))
                                };
                                SetWindowPos(hwnd, null_mut(), mx, my, mw, mh, SWP_FRAMECHANGED | SWP_NOZORDER);
                            } else {
                                SetWindowLongW(hwnd, GWL_STYLE, saved_style);
                                SetWindowPos(
                                    hwnd,
                                    null_mut(),
                                    saved_rect.left,
                                    saved_rect.top,
                                    saved_rect.right - saved_rect.left,
                                    saved_rect.bottom - saved_rect.top,
                                    SWP_FRAMECHANGED | SWP_NOZORDER,
                                );
                            }
                        }
                    }
                    UiCmd::Escape => {
                        if fullscreen {
                            push_cmd(UiCmd::ToggleFullscreen);
                        } else {
                            break 'outer;
                        }
                    }
                    UiCmd::SeekDelta(dt) => {
                        if let Some(ref s) = session {
                            let cur = s.shared.lock().map(|st| st.audio_clock_s).unwrap_or(0.0);
                            if let Ok(mut sq) = s.seek_req.lock() {
                                *sq = Some((cur + dt).max(0.0));
                            }
                            prev_vid = None;
                            curr_vid = None;
                            renderer.reset_temporal_state();
                        }
                    }
                    UiCmd::VolDelta(dv) => {
                        vol = (vol + dv).clamp(0.0, 1.0);
                        if let Some(ref s) = session {
                            if let Ok(mut v) = s.volume.lock() {
                                *v = vol;
                            }
                        }
                    }
                    UiCmd::ToggleMute => {
                        muted = !muted;
                        if let Some(ref s) = session {
                            s.muted.store(muted, Ordering::Relaxed);
                        }
                    }
                    UiCmd::ToggleHdr => cfg.hdr10_enabled = !cfg.hdr10_enabled,
                    UiCmd::ToggleHyperTsr => cfg.hypertsr_enabled = !cfg.hypertsr_enabled,
                    UiCmd::ToggleFlow => cfg.optical_flow_enabled = !cfg.optical_flow_enabled,
                    UiCmd::CycleAir => {
                        air = air.cycle();
                        if let Some(ref s) = session {
                            if let Ok(mut a) = s.air_preset.lock() {
                                *a = air;
                            }
                        }
                    }
                    UiCmd::CycleQuality => cfg.quality = cfg.quality.cycle(),
                }
            }

            if unsafe { IsIconic(hwnd) } != 0 {
                thread::sleep(Duration::from_millis(16));
                continue;
            }

            if let Some(ref s) = session {
                let is_paused = s.paused.load(Ordering::Relaxed);
                let (has_video, bands, clock_s, info, wa_mode, err_str, due_frames) = {
                    let mut st = match s.shared.lock() {
                        Ok(g) => g,
                        Err(_) => continue,
                    };
                    let clk = st.audio_clock_s;
                    let mut popped = Vec::new();
                    let need_first = curr_vid.is_none();
                    while let Some(front) = st.video_q.front() {
                        if (need_first && popped.is_empty()) || front.pts_s <= clk + 0.005 {
                            if let Some(nf) = st.video_q.pop_front() {
                                popped.push(nf);
                            }
                        } else {
                            break;
                        }
                    }
                    (
                        st.info.has_video,
                        st.spectrum_32,
                        clk,
                        st.info.clone(),
                        st.wasapi_mode.clone(),
                        st.last_error.clone(),
                        popped,
                    )
                };

                // Upload outside the mutex; keep at most the latest 2 due frames so UI stays responsive.
                let start_idx = due_frames.len().saturating_sub(2);
                for nf in due_frames.into_iter().skip(start_idx) {
                    let _ = renderer.upload_nv12(nf.width, nf.height, &nf.nv12_y, &nf.nv12_uv);
                    prev_vid = curr_vid.take();
                    curr_vid = Some(nf);
                }

                if has_video && curr_vid.is_some() {
                    let t_frac = match (&prev_vid, &curr_vid) {
                        (Some(p), Some(c)) if c.pts_s > p.pts_s => {
                            ((clock_s - p.pts_s) / (c.pts_s - p.pts_s)).clamp(0.0, 1.0) as f32
                        }
                        _ => 1.0,
                    };
                    let _ = renderer.render_video(t_frac, &cfg);
                } else {
                    let prog = if info.duration_s > 0.0 {
                        (clock_s / info.duration_s) as f32
                    } else {
                        0.0
                    };
                    renderer.render_audio_vis(&bands, prog, start_wall.elapsed().as_secs_f32());
                }
                renderer.present(1);
                if is_paused {
                    thread::sleep(Duration::from_millis(16));
                }

                if last_title.elapsed() >= Duration::from_millis(250) {
                    last_title = Instant::now();
                    let hdr_lbl = if cfg.hdr10_enabled && renderer.hdr_swapchain_active() {
                        "HDR10"
                    } else {
                        "SDR"
                    };
                    let err_suffix = if err_str.is_empty() {
                        String::new()
                    } else {
                        format!(" | ERR: {err_str}")
                    };
                    let title_s = format!(
                        "Budget Media Player | {} | {}x{} -> {} | {:.0}Hz Flow:{} | HyperTSR:{} | {} ({}) | Vol:{:.0}%{} | {} / {}{}",
                        info.display_name,
                        info.width,
                        info.height,
                        hdr_lbl,
                        audit.exact_hz,
                        if cfg.optical_flow_enabled { "ON" } else { "OFF" },
                        if cfg.hypertsr_enabled { "ON" } else { "OFF" },
                        wa_mode,
                        air.label(),
                        vol * 100.0,
                        if muted { "[M]" } else { "" },
                        fmt_time(clock_s),
                        fmt_time(info.duration_s),
                        err_suffix,
                    );
                    let wtitle = to_wide(&title_s);
                    unsafe { SetWindowTextW(hwnd, wtitle.as_ptr()) };
                }
            } else {
                let mut idle_bands = [0.0f32; 32];
                let t = start_wall.elapsed().as_secs_f32();
                for (i, b) in idle_bands.iter_mut().enumerate() {
                    *b = 0.08 + 0.06 * ((t * 1.6 + (i as f32) * 0.35).sin().abs());
                }
                renderer.render_audio_vis(&idle_bands, 0.0, t);
                renderer.present(1);
                let _ = &last_status;
            }
        }

        if let Some(s) = session.take() {
            s.stop_and_join();
        }
        ExitCode::SUCCESS
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h" || a == "help") {
        print_bmp_help();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("budget_media_player {APP_VERSION}");
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--audit") {
        return run_audit();
    }
    if args.iter().any(|a| a == "--bench") {
        return run_bmp_bench();
    }
    if let Some(pos) = args.iter().position(|a| a == "--probe") {
        let Some(p) = args.get(pos + 1) else {
            eprintln!("Usage: budget_media_player --probe <media_file>");
            return ExitCode::FAILURE;
        };
        return run_bmp_probe(Path::new(p));
    }
    if let Some(pos) = args.iter().position(|a| a == "--verify-render") {
        let Some(p) = args.get(pos + 1) else {
            eprintln!("Usage: budget_media_player --verify-render <media_file>");
            return ExitCode::FAILURE;
        };
        return run_bmp_verify_render(Path::new(p));
    }
    let start_demo = args.iter().any(|a| a == "--demo");
    let init_file = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .filter(|p| Path::new(p).is_file());

    #[cfg(windows)]
    {
        gui::run_bmp_gui(init_file, start_demo)
    }
    #[cfg(not(windows))]
    {
        let _ = (init_file, start_demo);
        eprintln!("Budget Media Player GUI requires Windows");
        ExitCode::FAILURE
    }
}
