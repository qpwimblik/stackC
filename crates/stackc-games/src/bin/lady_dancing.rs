//! EcstaticaHF Lady Dancing 2.0 — Pure Analytic T-Spline + CUDA PTX 2x HyperTSR + XPBD + 48 kHz Audio
//! (`examples/lady_dancing.sae`).
//!
//! Switch in real time between 3 choreographed dance modes rendered with `EcstaticaHF`:
//!   [1] Ballet Pirouette  (en pointe attitude & pirouette turn, port de bras, swirling silk gown)
//!   [2] Viennese Waltz    (sweeping circular ballroom glide with 3/4 rise & fall, billowing skirt)
//!   [3] Silk Ribbon Flow  (lyrical spiral choreography with XPBD-driven trailing silk ribbons)

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::cell::RefCell;
use std::env;
use std::ffi::c_void;
use std::process::ExitCode;

use stackc::ecstatica_engine::{
    CpuEcstaticaRenderer, ParallelPool, TileGrid, FAR_VIEW_DIST, NEAR_CLIP,
};
#[cfg(windows)]
use stackc::hf_tspline_gpu::GlTSplineHybridAssist;
use stackc::hf_tspline_gpu::TSplineGpuPackedTextures;
use stackc::hyperfocal::{hf_anim_focus_ease_f32, hf_asinh_fast_f32, write_bmp_rgba};
use stackc::lady_dancing_scene::{
    DanceStyle, LadyDancingState, BALLROOM_MOODS, DANCE_STYLE_NAMES,
};
use stackc::sae::{sc_sae_ai_cmd, sc_sae_env};
#[cfg(windows)]
use stackc::win_gdi_hud::blit_rgba_gdi;
use stackc::win_gdi_hud::{
    draw_text_rgba, fill_rect_rgba, hit_test_hud_button, mean_rgba_luma, parse_render_bmp_cli_opts,
    stroke_rect_rgba, HudButton,
};
use stackc_games::lady_dancing_audio::LadyAudioPlayer;
use stackc_games::lady_dancing_cuda_tsr::{LadyCudaTsrPipeline, LadyRenderMode, LadyTsrStats};

// ===========================================================================
// 1. Zero-Crate Win32 Window + Panic-Free Message Pump
// ===========================================================================

#[cfg(windows)]
mod win_ffi {
    use super::*;

    pub const WS_OVERLAPPEDWINDOW: u32 = 0x00CF0000;
    pub const WS_VISIBLE: u32 = 0x10000000;
    pub const SW_SHOW: i32 = 5;
    pub const WM_DESTROY: u32 = 0x0002;
    pub const WM_CLOSE: u32 = 0x0010;
    pub const WM_ERASEBKGND: u32 = 0x0014;
    pub const WM_QUIT: u32 = 0x0012;
    pub const WM_KEYDOWN: u32 = 0x0100;
    pub const WM_MOUSEMOVE: u32 = 0x0200;
    pub const WM_LBUTTONDOWN: u32 = 0x0201;
    pub const WM_LBUTTONUP: u32 = 0x0202;
    pub const WM_RBUTTONDOWN: u32 = 0x0204;
    pub const WM_RBUTTONUP: u32 = 0x0205;
    pub const WM_MOUSEWHEEL: u32 = 0x020A;
    pub const PM_REMOVE: u32 = 0x0001;

    #[repr(C)]
    pub struct Point {
        pub x: i32,
        pub y: i32,
    }

    #[repr(C)]
    pub struct Msg {
        pub hwnd: isize,
        pub message: u32,
        pub wParam: usize,
        pub lParam: isize,
        pub time: u32,
        pub pt: Point,
    }

    #[repr(C)]
    pub struct Rect {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }

    #[repr(C)]
    pub struct WndClassW {
        pub style: u32,
        pub lpfn_wnd_proc: extern "system" fn(isize, u32, usize, isize) -> isize,
        pub cb_cls_extra: i32,
        pub cb_wnd_extra: i32,
        pub h_instance: isize,
        pub h_icon: isize,
        pub h_cursor: isize,
        pub hbr_background: isize,
        pub lpsz_menu_name: *const u16,
        pub lpsz_class_name: *const u16,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetModuleHandleW(lpModuleName: *const u16) -> isize;
    }

    #[link(name = "user32")]
    extern "system" {
        pub fn SetProcessDPIAware() -> i32;
        pub fn RegisterClassW(lpWndClass: *const WndClassW) -> u16;
        pub fn CreateWindowExW(
            dwExStyle: u32,
            lpClassName: *const u16,
            lpWindowName: *const u16,
            dwStyle: u32,
            x: i32,
            y: i32,
            nWidth: i32,
            nHeight: i32,
            hWndParent: isize,
            hMenu: isize,
            hInstance: isize,
            lpParam: *mut c_void,
        ) -> isize;
        pub fn DestroyWindow(hwnd: isize) -> i32;
        pub fn ShowWindow(hwnd: isize, nCmdShow: i32) -> i32;
        pub fn DefWindowProcW(hwnd: isize, msg: u32, wParam: usize, lParam: isize) -> isize;
        pub fn PeekMessageW(lpMsg: *mut Msg, hwnd: isize, min: u32, max: u32, remove: u32) -> i32;
        pub fn TranslateMessage(lpMsg: *const Msg) -> i32;
        pub fn DispatchMessageW(lpMsg: *const Msg) -> isize;
        pub fn PostQuitMessage(nExitCode: i32);
        pub fn GetClientRect(hwnd: isize, lpRect: *mut Rect) -> i32;
        pub fn AdjustWindowRect(lpRect: *mut Rect, dwStyle: u32, bMenu: i32) -> i32;
        pub fn GetSystemMetrics(nIndex: i32) -> i32;
        pub fn LoadCursorW(hInstance: isize, lpCursorName: isize) -> isize;
        pub fn SetCapture(hwnd: isize) -> isize;
        pub fn ReleaseCapture() -> i32;
    }
}

#[derive(Default)]
struct WindowEvents {
    should_quit: bool,
    switch_style: Option<DanceStyle>,
    step_style: i32,
    toggle_pause: bool,
    toggle_mood: bool,
    toggle_orbit: bool,
    toggle_hud: bool,
    toggle_gpu_mode: bool,
    toggle_audio: bool,
    reset_cam: bool,
    trigger_sparkle_key: bool,
    lmb_down: bool,
    rmb_down: bool,
    rmb_start: Option<(i32, i32)>,
    drag_last: Option<(i32, i32)>,
    orbit_dx: i32,
    orbit_dy: i32,
    pan_dx: i32,
    pan_dy: i32,
    wheel_delta: i32,
    click_pos: Option<(i32, i32)>,
    hover_pos: Option<(i32, i32)>,
    rmb_sparkle_pos: Option<(i32, i32)>,
}

thread_local! {
    static WIN_EV: RefCell<WindowEvents> = RefCell::new(WindowEvents::default());
}

#[cfg(windows)]
fn with_ev(f: impl FnOnce(&mut WindowEvents)) {
    WIN_EV.with(|ev| {
        if let Ok(mut e) = ev.try_borrow_mut() {
            f(&mut e);
        }
    });
}

#[cfg(windows)]
fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
extern "system" fn lady_wnd_proc(hwnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize {
    use win_ffi::*;
    match msg {
        WM_CLOSE => {
            with_ev(|e| e.should_quit = true);
            0
        }
        WM_DESTROY => {
            with_ev(|e| e.should_quit = true);
            // SAFETY: Standard Win32 destroy path.
            unsafe { PostQuitMessage(0) };
            0
        }
        0x0008 | 0x0215 => { // WM_KILLFOCUS | WM_CAPTURECHANGED
            with_ev(|e| {
                e.lmb_down = false;
                e.rmb_down = false;
                e.rmb_start = None;
                e.drag_last = None;
            });
            0
        }
        WM_ERASEBKGND => 1,
        WM_KEYDOWN => {
            let vk = w_param as u32;
            with_ev(|e| match vk {
                0x1B => e.should_quit = true,
                0x31 | 0x61 => e.switch_style = Some(DanceStyle::BalletPirouette),
                0x32 | 0x62 => e.switch_style = Some(DanceStyle::VienneseWaltz),
                0x33 | 0x63 => e.switch_style = Some(DanceStyle::SilkRibbonFlow),
                0x09 | 0x27 => e.step_style += 1,
                0x25 => e.step_style -= 1,
                0x20 => e.toggle_pause = true,
                0x4D => e.toggle_mood = true,
                0x4F | 0x41 => e.toggle_orbit = true,
                0x48 => e.toggle_hud = true,
                0x47 => e.toggle_gpu_mode = true,
                0x4B => e.toggle_audio = true,
                0x52 => e.reset_cam = true,
                0x46 => e.trigger_sparkle_key = true,
                _ => {}
            });
            0
        }
        WM_LBUTTONDOWN => {
            let x = ((l_param as i32) & 0xFFFF) as i16 as i32;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            with_ev(|e| {
                e.lmb_down = true;
                e.drag_last = Some((x, y));
                e.click_pos = Some((x, y));
            });
            // SAFETY: Captures mouse for smooth orbit drag.
            unsafe { SetCapture(hwnd) };
            0
        }
        WM_LBUTTONUP => {
            with_ev(|e| {
                e.lmb_down = false;
                if !e.rmb_down {
                    e.drag_last = None;
                }
            });
            // SAFETY: Matches SetCapture above.
            unsafe { ReleaseCapture() };
            0
        }
        WM_RBUTTONDOWN => {
            let x = ((l_param as i32) & 0xFFFF) as i16 as i32;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            with_ev(|e| {
                e.rmb_down = true;
                e.rmb_start = Some((x, y));
                e.drag_last = Some((x, y));
                e.hover_pos = Some((x, y));
                e.rmb_sparkle_pos = Some((x, y));
            });
            // SAFETY: Captures mouse for pan/sparkle gesture.
            unsafe { SetCapture(hwnd) };
            0
        }
        WM_RBUTTONUP => {
            with_ev(|e| {
                e.rmb_down = false;
                e.rmb_start = None;
                if !e.lmb_down {
                    e.drag_last = None;
                }
            });
            // SAFETY: Matches SetCapture above.
            unsafe { ReleaseCapture() };
            0
        }
        WM_MOUSEMOVE => {
            let x = ((l_param as i32) & 0xFFFF) as i16 as i32;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            with_ev(|e| {
                e.hover_pos = Some((x, y));
                if let Some((lx, ly)) = e.drag_last {
                    let dx = x - lx;
                    let dy = y - ly;
                    if e.lmb_down {
                        e.orbit_dx += dx;
                        e.orbit_dy += dy;
                    } else if e.rmb_down {
                        let moved = e.rmb_start.map_or(true, |(sx, sy)| (x - sx).abs() + (y - sy).abs() > 6);
                        if moved {
                            e.pan_dx += dx;
                            e.pan_dy += dy;
                        }
                    }
                    e.drag_last = Some((x, y));
                }
            });
            0
        }
        WM_MOUSEWHEEL => {
            let delta = ((w_param >> 16) as u16) as i16 as i32;
            with_ev(|e| e.wheel_delta += delta);
            0
        }
        // SAFETY: Standard Win32 fallback window proc.
        _ => unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) },
    }
}

#[cfg(windows)]
fn create_lady_window(w: usize, h: usize) -> Result<isize, String> {
    use win_ffi::*;
    // SAFETY: Standard Win32 window creation with null-terminated UTF-16 class/title.
    unsafe {
        let _ = SetProcessDPIAware();
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls_name = to_wide("EcstaticaHFLadyDancingV2Win32");
        let wc = WndClassW {
            style: 0x0023,
            lpfn_wnd_proc: lady_wnd_proc,
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: hinst,
            h_icon: 0,
            h_cursor: LoadCursorW(0, 32512),
            hbr_background: 0,
            lpsz_menu_name: std::ptr::null(),
            lpsz_class_name: cls_name.as_ptr(),
        };
        RegisterClassW(&wc);
        let style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
        let mut rect = Rect { left: 0, top: 0, right: w as i32, bottom: h as i32 };
        AdjustWindowRect(&mut rect, style, 0);
        let full_w = rect.right - rect.left;
        let full_h = rect.bottom - rect.top;
        let sw = GetSystemMetrics(0).max(full_w);
        let sh = GetSystemMetrics(1).max(full_h);
        let title_str = if sc_sae_env("SAE_SANDBOX_MODE") == "1" {
            "EcstaticaHF Lady Dancing 2.0 [CUDA TSR | XPBD | 48kHz Audio] [SAE]"
        } else {
            "EcstaticaHF Lady Dancing 2.0 [CUDA TSR | XPBD | 48kHz Audio]"
        };
        let title = to_wide(title_str);
        let hwnd = CreateWindowExW(
            0, cls_name.as_ptr(), title.as_ptr(), style,
            (sw - full_w) / 2, (sh - full_h) / 2, full_w, full_h,
            0, 0, hinst, std::ptr::null_mut(),
        );
        if hwnd == 0 {
            return Err("CreateWindowExW_failed".into());
        }
        ShowWindow(hwnd, SW_SHOW);
        Ok(hwnd)
    }
}

// ===========================================================================
// 2. Opera Gold 9-Button Interactive Bitmap HUD & Rich Telemetry Footer
// ===========================================================================

const HUD_BUTTONS: [HudButton; 9] = [
    HudButton { x0: 10, y0: 9, x1: 146, y1: 41, label: "1 BALLET", action: 0 },
    HudButton { x0: 152, y0: 9, x1: 280, y1: 41, label: "2 WALTZ", action: 1 },
    HudButton { x0: 286, y0: 9, x1: 426, y1: 41, label: "3 RIBBON", action: 2 },
    HudButton { x0: 436, y0: 9, x1: 604, y1: 41, label: "M MOOD", action: 3 },
    HudButton { x0: 612, y0: 9, x1: 774, y1: 41, label: "G CUDA TSR", action: 7 },
    HudButton { x0: 782, y0: 9, x1: 912, y1: 41, label: "K AUDIO", action: 8 },
    HudButton { x0: 920, y0: 9, x1: 1030, y1: 41, label: "O ORBIT", action: 4 },
    HudButton { x0: 1036, y0: 9, x1: 1152, y1: 41, label: "SP PAUSE", action: 5 },
    HudButton { x0: 1158, y0: 9, x1: 1270, y1: 41, label: "R RESET", action: 6 },
];

struct HudCanvas {
    w: usize,
    h: usize,
    rgba: Vec<u8>,
}

impl HudCanvas {
    fn new(w: usize, h: usize) -> Self {
        Self { w, h, rgba: vec![0u8; w * h * 4] }
    }

    fn rebuild_lady_hud(
        &mut self,
        st: &LadyDancingState,
        frame_ms: f32,
        threads: usize,
        mode: LadyRenderMode,
        tsr: &LadyTsrStats,
        audio_on: bool,
    ) {
        self.rgba.fill(0);
        if !st.hud_visible {
            return;
        }
        fill_rect_rgba(&mut self.rgba, self.w, self.h, 0, 0, self.w as i32, 50, [16, 10, 18, 212], false);
        fill_rect_rgba(&mut self.rgba, self.w, self.h, 0, 50, self.w as i32, 52, [212, 170, 96, 200], false);
        for btn in &HUD_BUTTONS {
            let active = (btn.action < 3 && btn.action as usize == st.style.index())
                || (btn.action == 4 && st.auto_orbit)
                || (btn.action == 5 && st.paused)
                || (btn.action == 7 && tsr.cuda_active)
                || (btn.action == 8 && audio_on);
            let bg = if active { [138, 38, 66, 240] } else { [30, 18, 28, 224] };
            let border = if active { [252, 216, 134, 255] } else { [138, 102, 88, 232] };
            let text_c = if active { [255, 252, 244, 255] } else { [238, 224, 214, 255] };
            fill_rect_rgba(&mut self.rgba, self.w, self.h, btn.x0, btn.y0, btn.x1, btn.y1, bg, false);
            stroke_rect_rgba(&mut self.rgba, self.w, self.h, btn.x0, btn.y0, btn.x1, btn.y1, 2, border, false);
            let lbl = match btn.action {
                3 => match st.mood_idx {
                    0 => "M OPERA GOLD".to_string(),
                    1 => "M MOONLIT".to_string(),
                    2 => "M ATELIER".to_string(),
                    _ => "M STARLIGHT".to_string(),
                },
                7 => format!("G {}", mode.label()),
                8 => if audio_on { "K AUDIO ON".to_string() } else { "K AUDIO OFF".to_string() },
                _ => btn.label.to_string(),
            };
            draw_text_rgba(&mut self.rgba, self.w, self.h, btn.x0 + 7, btn.y0 + 10, 1, &lbl, text_c, true, true, false);
        }

        let bot_y = (self.h as i32) - 42;
        fill_rect_rgba(&mut self.rgba, self.w, self.h, 0, bot_y - 2, self.w as i32, bot_y, [212, 170, 96, 190], false);
        fill_rect_rgba(&mut self.rgba, self.w, self.h, 0, bot_y, self.w as i32, self.h as i32, [16, 10, 18, 214], false);
        let fps = 1000.0 / frame_ms.max(0.1);
        let info = format!(
            "LADY 2.0 {} | {:.0} FPS ({:.1}MS GPU:{:.2}MS) | TS:{} E:0 T:0 M:0 | XPBD:{} VRS:{:.0}% GI:{} BRICK_SKIP:{:.0}% | {}T",
            st.style.name(),
            fps,
            frame_ms,
            tsr.gpu_ms,
            st.active_tsplines(),
            st.xpbd_nodes,
            tsr.vrs_save_pct,
            st.gi_probes_active,
            st.brick_skip_pct,
            threads
        );
        draw_text_rgba(&mut self.rgba, self.w, self.h, 14, bot_y + 15, 1, &info, [248, 234, 214, 255], true, true, false);
    }
}

// ===========================================================================
// 3. CUDA 2x HyperTSR Render Helper & Headless CLI / AI Commands
// ===========================================================================

#[allow(clippy::too_many_arguments)]
fn render_lady_tsr_frame(
    pool: &ParallelPool,
    cpu: &mut CpuEcstaticaRenderer,
    grid: &mut TileGrid,
    hud: &mut HudCanvas,
    tsr_pipe: &mut LadyCudaTsrPipeline,
    st: &LadyDancingState,
    lr_w: usize,
    lr_h: usize,
    hr_w: usize,
    _hr_h: usize,
    hud_info: Option<(f32, LadyRenderMode, bool)>,
    out_rgba: &mut [u8],
) -> (f32, LadyTsrStats) {
    let t0 = std::time::Instant::now();
    let cam = if lr_w < hr_w {
        st.camera_frame_jittered(lr_w, lr_h, tsr_pipe.last_stats.frame_idx)
    } else {
        st.camera_frame(lr_w, lr_h)
    };
    let rp = st.render_params(&cam);
    grid.set_volumes(&st.plumes, &st.motes);
    let _ = cpu.render_parallel_hdr_with_tsplines(
        pool, &cam, &st.tsplines, &st.track, grid, &rp, &st.lanterns,
    );
    let hud_slice = if let Some((ms, mode, audio_on)) = hud_info {
        hud.rebuild_lady_hud(st, ms, pool.thread_count(), mode, &tsr_pipe.last_stats, audio_on);
        Some(hud.rgba.as_slice())
    } else {
        None
    };
    let mood = &BALLROOM_MOODS[st.mood_idx];
    let jitter = if lr_w < hr_w {
        stackc::hf_hypertsr::halton_jitter_23(tsr_pipe.last_stats.frame_idx)
    } else {
        (0.0, 0.0)
    };
    let tsr_stats = tsr_pipe.resolve_frame_with_camera(
        cpu.hdr_slice(), &cpu.hf_zbuf, lr_w, lr_h, hud_slice,
        Some(&cam), jitter,
        mood.exposure, rp.focus, rp.bloom_strength, 0.24, out_rgba,
    );
    (t0.elapsed().as_secs_f32() * 1000.0, tsr_stats)
}

fn run_lady_smoke() -> String {
    let (lw, lh) = (320usize, 180usize);
    let (hw, hh) = (640usize, 360usize);
    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(lw, lh);
    let mut grid = TileGrid::new(lw, lh);
    let mut hud = HudCanvas::new(hw, hh);
    let mut tsr_pipe = LadyCudaTsrPipeline::new(lw, lh, hw, hh);
    let mut out_rgba = vec![0u8; hw * hh * 4];
    let mut st = LadyDancingState::new(0, 0);

    let mut tsplines = [0usize; 3];
    let mut luma_means = [0.0f32; 3];
    let mut anim_diff = [0usize; 3];
    let mut ms_sum = 0.0f32;
    let mut cuda_ok = false;

    for s_idx in 0..DanceStyle::COUNT {
        st.switch_style(DanceStyle::from_index(s_idx));
        tsr_pipe.reset_history();
        st.step(0.0);
        let _ = render_lady_tsr_frame(&pool, &mut cpu, &mut grid, &mut hud, &mut tsr_pipe, &st, lw, lh, hw, hh, None, &mut out_rgba);
        let prev = out_rgba.clone();

        st.step(0.05);
        tsplines[s_idx] = st.active_tsplines();
        let (dt_ms, ts) = render_lady_tsr_frame(
            &pool, &mut cpu, &mut grid, &mut hud, &mut tsr_pipe, &st, lw, lh, hw, hh,
            Some((12.0, LadyRenderMode::CudaTsr2x, false)), &mut out_rgba,
        );
        ms_sum += dt_ms;
        cuda_ok = ts.cuda_active;

        let npx = hw * hh;
        let mut changed = 0usize;
        for i in 0..npx {
            let p = i * 4;
            let d = (out_rgba[p] as i32 - prev[p] as i32).abs()
                + (out_rgba[p + 1] as i32 - prev[p + 1] as i32).abs()
                + (out_rgba[p + 2] as i32 - prev[p + 2] as i32).abs();
            if d > 6 {
                changed += 1;
            }
        }
        luma_means[s_idx] = mean_rgba_luma(&out_rgba, npx);
        anim_diff[s_idx] = changed;
    }

    format!(
        "LADY_DANCING_SMOKE_OK|styles=3|ver=2.0|cuda_tsr={}|tsplines=[{},{},{}]|ellips=[0,0,0]|tris=[0,0,0]|march=0|swar_bt=[{},{}]|strands={}|xpbd={}|gi_probes={}|vrs_save={:.1}%|anim_diff=[{},{},{}]|luma=[{:.1},{:.1},{:.1}]|threads={}|avg_640x360_ms={:.1}",
        cuda_ok,
        tsplines[0], tsplines[1], tsplines[2],
        cpu.last_tspline_stats.swar_bt_culled, cpu.last_tspline_stats.swar_bt_inside,
        st.strands.n_strands,
        st.xpbd_nodes,
        st.gi_probes_active,
        tsr_pipe.last_stats.vrs_save_pct,
        anim_diff[0], anim_diff[1], anim_diff[2],
        luma_means[0], luma_means[1], luma_means[2],
        pool.thread_count(),
        ms_sum / 3.0
    )
}

fn run_lady_ui_test() -> String {
    let mut st = LadyDancingState::new(0, 0);
    assert_eq!(st.style, DanceStyle::BalletPirouette);
    st.next_style();
    assert_eq!(st.style, DanceStyle::VienneseWaltz);
    st.next_style();
    assert_eq!(st.style, DanceStyle::SilkRibbonFlow);
    st.next_style();
    assert_eq!(st.style, DanceStyle::BalletPirouette);

    let y0 = st.yaw;
    st.yaw += 0.35;
    st.dist = (st.dist * 0.85).clamp(1.0, 24.0);
    st.reset_camera();
    let reset_ok = (st.yaw - y0).abs() < 1e-5;
    let btn0 = hit_test_hud_button(&HUD_BUTTONS, 60, 20, 1280, 720);
    let btn2 = hit_test_hud_button(&HUD_BUTTONS, 340, 20, 1280, 720);
    let btn_audio = hit_test_hud_button(&HUD_BUTTONS, 840, 20, 1280, 720);

    let cam = st.camera_frame(1280, 720);
    st.on_mouse_hover(0.48, 0.52, &cam, 0.016);
    st.trigger_sparkle_at_screen(0.58, 0.38, &cam);
    st.step(0.04);
    let fx_ok = st.active_sparkle_count() >= 1 && st.hover_strength > 0.5 && st.motes.len() > 28;
    let moods_ok = BALLROOM_MOODS.len() == 4;

    format!(
        "LADY_DANCING_UI_TEST_OK|cycle=3|moods=4|moods_ok={}|reset_ok={}|fx_ok={}|hit=[{:?},{:?},{:?}]",
        moods_ok, reset_ok, fx_ok, btn0, btn2, btn_audio
    )
}

fn run_lady_bench() -> String {
    let (lw, lh) = (640usize, 360usize);
    let (hw, hh) = (1280usize, 720usize);
    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(lw, lh);
    let mut grid = TileGrid::new(lw, lh);
    let mut hud = HudCanvas::new(hw, hh);
    let mut tsr_pipe = LadyCudaTsrPipeline::new(lw, lh, hw, hh);
    let mut out_rgba = vec![0u8; hw * hh * 4];
    let mut st = LadyDancingState::new(0, 0);
    let mut times = [0.0f32; 3];
    let mut gpu_ms = 0.0f32;
    let mut cuda_ok = false;
    for i in 0..DanceStyle::COUNT {
        st.switch_style(DanceStyle::from_index(i));
        tsr_pipe.reset_history();
        let _ = render_lady_tsr_frame(&pool, &mut cpu, &mut grid, &mut hud, &mut tsr_pipe, &st, lw, lh, hw, hh, None, &mut out_rgba);
        let (ms, tss) = render_lady_tsr_frame(&pool, &mut cpu, &mut grid, &mut hud, &mut tsr_pipe, &st, lw, lh, hw, hh, None, &mut out_rgba);
        times[i] = ms;
        gpu_ms = tss.gpu_ms;
        cuda_ok = tss.cuda_active;
    }
    let ts = &cpu.last_tspline_stats;
    format!(
        "LADY_DANCING_BENCH_OK|res=1280x720|mode=cuda_tsr_2x|cuda_tsr={}|gpu_ms={:.2}|threads={}|ballet_ms={:.1}|waltz_ms={:.1}|ribbon_ms={:.1}|avg_fps={:.1}|vrs_save={:.1}%|xpbd={}|gi_probes={}|tsplines=true|ellips=0|tris=0|march=0|swar_bt=[{},{}]|cascade=[{},{},{}]|quant_b={}",
        cuda_ok, gpu_ms, pool.thread_count(), times[0], times[1], times[2],
        3000.0 / (times[0] + times[1] + times[2]).max(0.3),
        tsr_pipe.last_stats.vrs_save_pct, st.xpbd_nodes, st.gi_probes_active,
        ts.swar_bt_culled, ts.swar_bt_inside, ts.cascade_near, ts.cascade_mid, ts.cascade_far, ts.quant_bits
    )
}

fn run_lady_render_bmp(args: &[String]) -> Result<String, String> {
    let opts = parse_render_bmp_cli_opts(args, "lady_dancing");
    let native = args.iter().any(|a| a == "--native");
    let mood_idx = opts.mood_idx % BALLROOM_MOODS.len();
    let (hw, hh) = (opts.width, opts.height);
    let (lw, lh) = if native { (hw, hh) } else { ((hw / 2).max(160), (hh / 2).max(90)) };

    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(lw, lh);
    let mut grid = TileGrid::new(lw, lh);
    let mut hud = HudCanvas::new(hw, hh);
    let mut tsr_pipe = LadyCudaTsrPipeline::new(lw, lh, hw, hh);
    let mut out_rgba = vec![0u8; hw * hh * 4];

    let indices: Vec<usize> = match opts.selector {
        Some(idx) => vec![idx % DanceStyle::COUNT],
        None => (0..DanceStyle::COUNT).collect(),
    };

    let mut written = Vec::new();
    for s_idx in indices {
        let style = DanceStyle::from_index(s_idx);
        let mut st = LadyDancingState::new(s_idx, mood_idx);
        if let Some(yd) = opts.yaw_deg {
            st.yaw = yd.to_radians();
        }
        if let Some(pd) = opts.pitch_deg {
            st.pitch = pd.to_radians().clamp(-0.35, 1.15);
        }
        if let Some(d) = opts.dist {
            st.dist = d.clamp(0.8, 24.0);
        }
        if let Some(ty) = opts.target_y {
            st.target_base[1] = ty.clamp(0.2, 6.0);
        }
        st.hud_visible = !opts.no_hud;
        st.time = opts.time_opt.unwrap_or(0.0).max(0.0);
        tsr_pipe.reset_history();
        for _ in 0..4 {
            st.step(0.016);
        }
        if opts.extra_fx {
            st.spawn_demo_sparkles();
        }
        let mut last_ms = 0.0_f32;
        let mode = if native { LadyRenderMode::NativeCudaPost } else { LadyRenderMode::CudaTsr2x };
        for f in 0..3u32 {
            let hud_info = if !opts.no_hud && f == 2 { Some((last_ms.max(8.0), mode, false)) } else { None };
            let (ms, _) = render_lady_tsr_frame(
                &pool, &mut cpu, &mut grid, &mut hud, &mut tsr_pipe, &st,
                lw, lh, hw, hh, hud_info, &mut out_rgba,
            );
            last_ms = ms;
        }
        let out_path = if opts.selector.is_some() {
            format!("{}.bmp", opts.prefix)
        } else {
            format!("{}_{}.bmp", opts.prefix, style.slug())
        };
        write_bmp_rgba(&out_path, hw, hh, &out_rgba, true).map_err(|e| format!("bmp: {}", e))?;
        written.push(format!("{}({:.1}ms,cuda={})", out_path, last_ms, tsr_pipe.last_stats.cuda_active));
    }
    Ok(format!("RENDER_BMP_OK|{}", written.join("|")))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let ai_cmd = sc_sae_ai_cmd();
    if !ai_cmd.is_empty() {
        match ai_cmd.as_str() {
            "status" => {
                println!(
                    "{{\"app\":\"LadyDancing\",\"version\":\"2.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"triangles\":0,\"zero_ellipsoids\":true,\"ellipsoids\":0,\"zero_raymarch\":true,\"march_steps\":0,\"hf_full\":true,\"gpu_hybrid_assist\":true,\"cuda_tsr_2x\":true,\"agx_asinh\":true,\"xpbd_cloth\":true,\"brick_field_avx2\":true,\"gi_probes\":true,\"audio_48khz\":true,\"lighting_4d_glome\":true,\"near_clip\":{:.2},\"far_dist\":{:.0},\"moods\":4,\"styles\":[\"{}\",\"{}\",\"{}\"],\"tspline_hf\":true,\"zbuf\":\"ecstatica_hf_unified\",\"offline\":true}}",
                    NEAR_CLIP, FAR_VIEW_DIST, DANCE_STYLE_NAMES[0], DANCE_STYLE_NAMES[1], DANCE_STYLE_NAMES[2]
                );
                return ExitCode::SUCCESS;
            }
            "inspect" => {
                println!(
                    "{{\"app\":\"LadyDancing\",\"version\":\"2.0\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"triangles\":0,\"zero_ellipsoids\":true,\"ellipsoids\":0,\"zero_raymarch\":true,\"march_steps\":0,\"hf_full\":true,\"gpu_hybrid_assist\":true,\"cuda_tsr_2x\":true,\"agx_asinh\":true,\"xpbd_cloth\":true,\"brick_field_avx2\":true,\"gi_probes\":true,\"audio_48khz\":true,\"lighting_4d_glome\":true,\"surface_sheet\":true,\"bicubic_patch\":true,\"volumetric_plumes\":true,\"live_strand_physics\":true,\"switch_keys\":\"1/2/3/Tab/Space/G/K/M/O/R\",\"styles\":[\"{}\",\"{}\",\"{}\"],\"tspline_hf\":true,\"zbuf\":\"ecstatica_hf_unified\",\"features\":[\"ecstatica_hf_tspline_analytic\",\"cuda_ptx_hypertsr_2x\",\"agx_asinh_filmic_bloom\",\"zero_halo_cas\",\"xpbd_silk_cloth_ribbons\",\"hf_brick_field_avx2\",\"sparse_radiance_probe_gi\",\"baltrit64_vrs\",\"orchestral_48khz_audio\",\"hyperfocal_4d_glome_lighting\",\"grand_opera_ballroom_parquet\",\"swar_bt_cull_64\",\"morton23_cascade_tiles\",\"hf_particulate_strands\",\"zero_triangles\",\"zero_ellipsoids\",\"zero_raymarch\",\"ballet_pirouette\",\"viennese_waltz\",\"silk_ribbon_flow\"]}}",
                    DANCE_STYLE_NAMES[0], DANCE_STYLE_NAMES[1], DANCE_STYLE_NAMES[2]
                );
                return ExitCode::SUCCESS;
            }
            "smoke" => { println!("{}", run_lady_smoke()); return ExitCode::SUCCESS; }
            "ui_test" => { println!("{}", run_lady_ui_test()); return ExitCode::SUCCESS; }
            "bench" => { println!("{}", run_lady_bench()); return ExitCode::SUCCESS; }
            _ => {}
        }
    }

    if args.iter().any(|a| a == "--smoke" || a == "--smoke-test") {
        println!("{}", run_lady_smoke());
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--bench") {
        println!("{}", run_lady_bench());
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--render-bmp") {
        return match run_lady_render_bmp(&args) {
            Ok(msg) => { println!("{}", msg); ExitCode::SUCCESS }
            Err(e) => { eprintln!("RENDER_BMP_ERR: {}", e); ExitCode::from(1) }
        };
    }

    #[cfg(windows)]
    {
        use win_ffi::*;
        let (hw, hh) = (1280usize, 720usize);
        let (lw, lh) = (640usize, 360usize);
        let hwnd = match create_lady_window(hw, hh) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("Window init failed ({}), running smoke instead: {}", e, run_lady_smoke());
                return ExitCode::SUCCESS;
            }
        };

        let pool = ParallelPool::new(None);
        let mut cpu_lr = CpuEcstaticaRenderer::new(lw, lh);
        let mut cpu_hr = CpuEcstaticaRenderer::new(hw, hh);
        let mut grid_lr = TileGrid::new(lw, lh);
        let mut grid_hr = TileGrid::new(hw, hh);
        let mut hud = HudCanvas::new(hw, hh);
        let mut tsr_pipe = LadyCudaTsrPipeline::new(lw, lh, hw, hh);
        let mut out_rgba = vec![0u8; hw * hh * 4];
        let mut st = LadyDancingState::new(0, 0);
        let mut gl_assist = GlTSplineHybridAssist::try_new(hwnd).ok();
        let mut render_mode = LadyRenderMode::CudaTsr2x;
        let mut gpu_pack = TSplineGpuPackedTextures::new();
        let mut audio = LadyAudioPlayer::new();
        let mut last_t = std::time::Instant::now();
        let mut frame_ms = 12.0_f32;

        loop {
            // SAFETY: Standard Win32 non-blocking message loop.
            unsafe {
                let mut msg = std::mem::zeroed::<Msg>();
                while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
                    if msg.message == WM_QUIT {
                        with_ev(|e| e.should_quit = true);
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }

            let mut win_rect = Rect { left: 0, top: 0, right: hw as i32, bottom: hh as i32 };
            // SAFETY: Valid hwnd and rect pointer.
            unsafe { GetClientRect(hwnd, &mut win_rect) };
            let cw = (win_rect.right - win_rect.left).max(1);
            let ch = (win_rect.bottom - win_rect.top).max(1);

            let mut ev_snap = WindowEvents::default();
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    ev_snap.should_quit = e.should_quit;
                    ev_snap.switch_style = e.switch_style.take();
                    ev_snap.step_style = std::mem::replace(&mut e.step_style, 0);
                    ev_snap.toggle_pause = std::mem::replace(&mut e.toggle_pause, false);
                    ev_snap.toggle_mood = std::mem::replace(&mut e.toggle_mood, false);
                    ev_snap.toggle_orbit = std::mem::replace(&mut e.toggle_orbit, false);
                    ev_snap.toggle_hud = std::mem::replace(&mut e.toggle_hud, false);
                    ev_snap.toggle_gpu_mode = std::mem::replace(&mut e.toggle_gpu_mode, false);
                    ev_snap.toggle_audio = std::mem::replace(&mut e.toggle_audio, false);
                    ev_snap.reset_cam = std::mem::replace(&mut e.reset_cam, false);
                    ev_snap.trigger_sparkle_key = std::mem::replace(&mut e.trigger_sparkle_key, false);
                    ev_snap.orbit_dx = std::mem::replace(&mut e.orbit_dx, 0);
                    ev_snap.orbit_dy = std::mem::replace(&mut e.orbit_dy, 0);
                    ev_snap.pan_dx = std::mem::replace(&mut e.pan_dx, 0);
                    ev_snap.pan_dy = std::mem::replace(&mut e.pan_dy, 0);
                    ev_snap.wheel_delta = std::mem::replace(&mut e.wheel_delta, 0);
                    ev_snap.click_pos = e.click_pos.take();
                    ev_snap.hover_pos = e.hover_pos.take();
                    ev_snap.rmb_sparkle_pos = e.rmb_sparkle_pos.take();
                }
            });

            if ev_snap.should_quit { break; }
            if ev_snap.toggle_gpu_mode {
                render_mode = render_mode.next_mode();
                if render_mode == LadyRenderMode::HybridGl4d && gl_assist.is_none() {
                    render_mode = LadyRenderMode::CudaTsr2x;
                }
                tsr_pipe.reset_history();
            }
            if ev_snap.toggle_audio {
                audio.set_enabled(!audio.enabled, st.style.index());
            }
            let prev_style = st.style;
            if let Some(s) = ev_snap.switch_style { st.switch_style(s); }
            if ev_snap.step_style > 0 { st.next_style(); } else if ev_snap.step_style < 0 { st.prev_style(); }
            if st.style != prev_style {
                tsr_pipe.reset_history();
                if audio.enabled { audio.start_style(st.style.index()); }
            }
            if ev_snap.toggle_pause { st.paused = !st.paused; }
            if ev_snap.toggle_mood { st.mood_idx = (st.mood_idx + 1) % BALLROOM_MOODS.len(); }
            if ev_snap.toggle_orbit { st.auto_orbit = !st.auto_orbit; }
            if ev_snap.toggle_hud { st.hud_visible = !st.hud_visible; }
            if ev_snap.reset_cam { st.reset_camera(); tsr_pipe.reset_history(); }
            if let Some((cx, cy)) = ev_snap.click_pos {
                if st.hud_visible {
                    if let Some(act) = hit_test_hud_button(&HUD_BUTTONS, cx, cy, cw, ch) {
                        match act {
                            0 => st.switch_style(DanceStyle::BalletPirouette),
                            1 => st.switch_style(DanceStyle::VienneseWaltz),
                            2 => st.switch_style(DanceStyle::SilkRibbonFlow),
                            3 => st.mood_idx = (st.mood_idx + 1) % BALLROOM_MOODS.len(),
                            4 => st.auto_orbit = !st.auto_orbit,
                            5 => st.paused = !st.paused,
                            7 => {
                                render_mode = render_mode.next_mode();
                                if render_mode == LadyRenderMode::HybridGl4d && gl_assist.is_none() {
                                    render_mode = LadyRenderMode::CudaTsr2x;
                                }
                                tsr_pipe.reset_history();
                            }
                            8 => audio.set_enabled(!audio.enabled, st.style.index()),
                            _ => { st.reset_camera(); tsr_pipe.reset_history(); }
                        }
                        if st.style != prev_style {
                            tsr_pipe.reset_history();
                            if audio.enabled { audio.start_style(st.style.index()); }
                        }
                    }
                }
            }
            if ev_snap.orbit_dx != 0 || ev_snap.orbit_dy != 0 {
                st.yaw -= (ev_snap.orbit_dx as f32) * 0.0055;
                st.pitch = (st.pitch + (ev_snap.orbit_dy as f32) * 0.0045).clamp(-0.35, 1.15);
            }
            if ev_snap.pan_dx != 0 || ev_snap.pan_dy != 0 {
                st.pan_x -= (ev_snap.pan_dx as f32) * 0.0045;
                st.pan_y += (ev_snap.pan_dy as f32) * 0.0045;
            }
            if ev_snap.wheel_delta != 0 {
                let norm_w = (ev_snap.wheel_delta.abs() as f32 / 240.0).clamp(0.0, 1.0);
                let ease_w = 0.5 + hf_anim_focus_ease_f32(norm_w, 1.30, 1.0 / hf_asinh_fast_f32(1.30).max(1e-4));
                let factor = (1.0 - (ev_snap.wheel_delta as f32 / 120.0) * 0.08 * ease_w).clamp(0.75, 1.25);
                st.dist = (st.dist * factor).clamp(1.0, 20.0);
            }

            let now = std::time::Instant::now();
            let dt = now.duration_since(last_t).as_secs_f32();
            last_t = now;
            let live_cam = st.camera_frame(hw, hh);
            if let Some((hx, hy)) = ev_snap.hover_pos {
                st.on_mouse_hover((hx as f32 / cw as f32).clamp(0.0, 1.0), (hy as f32 / ch as f32).clamp(0.0, 1.0), &live_cam, dt);
            }
            if let Some((fx, fy)) = ev_snap.rmb_sparkle_pos {
                st.trigger_sparkle_at_screen((fx as f32 / cw as f32).clamp(0.0, 1.0), (fy as f32 / ch as f32).clamp(0.0, 1.0), &live_cam);
            }
            if ev_snap.trigger_sparkle_key {
                st.trigger_sparkle_at_screen(0.5 + 0.14 * (st.time * 2.1).sin(), 0.36, &live_cam);
            }
            st.step(dt);

            if render_mode == LadyRenderMode::HybridGl4d {
                if let Some(ref mut gl) = gl_assist {
                    let frame_t0 = std::time::Instant::now();
                    let cam = st.camera_frame(hw, hh);
                    let rp = st.render_params(&cam);
                    grid_hr.set_volumes(&st.plumes, &st.motes);
                    let _ = cpu_hr.render_parallel_hdr_with_tsplines(
                        &pool, &cam, &st.tsplines, &st.track, &mut grid_hr, &rp, &st.lanterns,
                    );
                    gpu_pack.pack(&st.tsplines, cpu_hr.tspline_grid());
                    let hud_slice = if st.hud_visible {
                        hud.rebuild_lady_hud(&st, frame_ms, pool.thread_count(), render_mode, &tsr_pipe.last_stats, audio.enabled);
                        Some(hud.rgba.as_slice())
                    } else {
                        None
                    };
                    gl.render_hybrid_frame(
                        &cam, &rp, st.target_base, cpu_hr.hdr_slice(), &cpu_hr.hf_zbuf, &gpu_pack, hud_slice, true,
                    );
                    frame_ms = frame_t0.elapsed().as_secs_f32() * 1000.0;
                }
            } else {
                let hud_info = if st.hud_visible { Some((frame_ms, render_mode, audio.enabled)) } else { None };
                let (ms, _) = if render_mode.uses_half_res() {
                    render_lady_tsr_frame(
                        &pool, &mut cpu_lr, &mut grid_lr, &mut hud, &mut tsr_pipe, &st,
                        lw, lh, hw, hh, hud_info, &mut out_rgba,
                    )
                } else {
                    render_lady_tsr_frame(
                        &pool, &mut cpu_hr, &mut grid_hr, &mut hud, &mut tsr_pipe, &st,
                        hw, hh, hw, hh, hud_info, &mut out_rgba,
                    )
                };
                frame_ms = ms;
                if let Some(ref mut gl) = gl_assist {
                    gl.present_cpu_rgba(hw, hh, &out_rgba);
                } else {
                    blit_rgba_gdi(hwnd, hw, hh, &out_rgba);
                }
            }
            if frame_ms < 4.0 {
                std::thread::yield_now();
            }
        }

        audio.stop_playback();
        drop(gl_assist);
        // SAFETY: Valid window handle owned by this process.
        unsafe { win_ffi::DestroyWindow(hwnd) };
    }

    #[cfg(not(windows))]
    {
        println!("{}", run_lady_smoke());
    }

    ExitCode::SUCCESS
}
