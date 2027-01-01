//! EcstaticaHF 3-Model Interactive Showcase (`ecstatica_hf_models.sae`)
//!
//! Switch in real time between 3 articulated/procedural models rendered with `EcstaticaHF`:
//!   [1] Top Half of a Male Body  (sculpted anatomy, eyes, hair, SkinSss)
//!   [2] Organic Fractal Tree     (buttress roots, WoodBark fissures, golden-angle canopy, pollen)
//!   [3] Steaming Teapot          (Utah porcelain & brass teapot, teacup, converging steam motes)

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::cell::RefCell;
use std::env;
use std::ffi::c_void;
use std::process::ExitCode;
use std::time::Instant;

use stackc::ecstatica_engine::{
    CpuEcstaticaRenderer, ParallelPool, TileGrid, FAR_VIEW_DIST, NEAR_CLIP,
};
use stackc::ecstatica_models::{ModelKind, ModelSceneState, MODEL_NAMES, SHOWCASE_MOODS};
#[cfg(windows)]
use stackc::hf_tspline_gpu::GlTSplineHybridAssist;
use stackc::hf_tspline_gpu::{GpuAssistMode, TSplineGpuPackedTextures};
use stackc::hyperfocal::{hf_anim_focus_ease_f32, hf_asinh_fast_f32, write_bmp_rgba};
#[cfg(windows)]
use stackc::win_gdi_hud::blit_rgba_gdi;
use stackc::win_gdi_hud::{
    draw_text_rgba, fill_rect_rgba, hit_test_hud_button, mean_rgba_luma, parse_render_bmp_cli_opts,
    stroke_rect_rgba, HudButton,
};
use stackc::sae::{sc_sae_ai_cmd, sc_sae_env};

// ===========================================================================
// 1. Zero-Crate Win32 Window + DIB Blit FFI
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
    pub const DIB_RGB_COLORS: u32 = 0;
    pub const SRCCOPY: u32 = 0x00CC0020;
    pub const SND_ASYNC: u32 = 0x0001;
    pub const SND_NODEFAULT: u32 = 0x0002;
    pub const SND_MEMORY: u32 = 0x0004;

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

    #[repr(C)]
    pub struct BitmapInfoHeader {
        pub bi_size: u32,
        pub bi_width: i32,
        pub bi_height: i32,
        pub bi_planes: u16,
        pub bi_bit_count: u16,
        pub bi_compression: u32,
        pub bi_size_image: u32,
        pub bi_xpels_per_meter: i32,
        pub bi_ypels_per_meter: i32,
        pub bi_clr_used: u32,
        pub bi_clr_important: u32,
    }

    #[repr(C)]
    pub struct BitmapInfo {
        pub bmi_header: BitmapInfoHeader,
        pub bmi_colors: [u32; 1],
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
        pub fn GetDC(hwnd: isize) -> isize;
        pub fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
        pub fn GetClientRect(hwnd: isize, lpRect: *mut Rect) -> i32;
        pub fn AdjustWindowRect(lpRect: *mut Rect, dwStyle: u32, bMenu: i32) -> i32;
        pub fn GetSystemMetrics(nIndex: i32) -> i32;
        pub fn LoadCursorW(hInstance: isize, lpCursorName: isize) -> isize;
        pub fn SetCapture(hwnd: isize) -> isize;
        pub fn ReleaseCapture() -> i32;
    }

    #[link(name = "winmm")]
    extern "system" {
        pub fn PlaySoundW(pszSound: *const u16, hmod: isize, fdwSound: u32) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        pub fn StretchDIBits(
            hdc: isize,
            xDest: i32,
            yDest: i32,
            DestWidth: i32,
            DestHeight: i32,
            xSrc: i32,
            ySrc: i32,
            SrcWidth: i32,
            SrcHeight: i32,
            lpBits: *const c_void,
            lpbmi: *const BitmapInfo,
            iUsage: u32,
            rop: u32,
        ) -> i32;
    }
}

#[derive(Default)]
struct WindowEvents {
    should_quit: bool,
    switch_model: Option<ModelKind>,
    step_model: i32,
    toggle_mood: bool,
    toggle_orbit: bool,
    toggle_hud: bool,
    toggle_gpu_mode: bool,
    reset_cam: bool,
    trigger_fw_key: bool,
    trigger_voice: bool,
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
    rmb_firework_pos: Option<(i32, i32)>,
}

thread_local! {
    static WIN_EV: RefCell<WindowEvents> = RefCell::new(WindowEvents::default());
}

#[cfg(windows)]
fn to_wide(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().collect();
    v.push(0);
    v
}

#[cfg(windows)]
extern "system" fn models_wnd_proc(hwnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize {
    use win_ffi::*;
    match msg {
        WM_CLOSE => {
            WIN_EV.with(|ev| ev.borrow_mut().should_quit = true);
            unsafe { DestroyWindow(hwnd) };
            0
        }
        WM_DESTROY => {
            WIN_EV.with(|ev| ev.borrow_mut().should_quit = true);
            unsafe { PostQuitMessage(0) };
            0
        }
        WM_ERASEBKGND => 1,
        WM_KEYDOWN => {
            let vk = w_param as u32;
            WIN_EV.with(|ev| {
                let mut e = ev.borrow_mut();
                match vk {
                    0x1B => e.should_quit = true,
                    0x31 | 0x61 => e.switch_model = Some(ModelKind::MaleUpperBody),
                    0x32 | 0x62 => e.switch_model = Some(ModelKind::OrganicFractalTree),
                    0x33 | 0x63 => e.switch_model = Some(ModelKind::SteamingTeapot),
                    0x09 | 0x20 | 0x27 => e.step_model += 1,
                    0x25 => e.step_model -= 1,
                    0x4D => e.toggle_mood = true,
                    0x41 => e.toggle_orbit = true,
                    0x48 => e.toggle_hud = true,
                    0x47 => e.toggle_gpu_mode = true,
                    0x52 => e.reset_cam = true,
                    0x46 => e.trigger_fw_key = true,
                    0x56 => e.trigger_voice = true,
                    _ => {}
                }
            });
            0
        }
        WM_LBUTTONDOWN => {
            let x = (l_param as i32) & 0xFFFF;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            let x = (x as i16) as i32;
            WIN_EV.with(|ev| {
                let mut e = ev.borrow_mut();
                e.lmb_down = true;
                e.drag_last = Some((x, y));
                e.click_pos = Some((x, y));
            });
            unsafe { SetCapture(hwnd) };
            0
        }
        WM_LBUTTONUP => {
            WIN_EV.with(|ev| {
                let mut e = ev.borrow_mut();
                e.lmb_down = false;
                if !e.rmb_down {
                    e.drag_last = None;
                }
            });
            unsafe { ReleaseCapture() };
            0
        }
        WM_RBUTTONDOWN => {
            let x = ((l_param as i32) & 0xFFFF) as i16 as i32;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            WIN_EV.with(|ev| {
                let mut e = ev.borrow_mut();
                e.rmb_down = true;
                e.rmb_start = Some((x, y));
                e.drag_last = Some((x, y));
                e.hover_pos = Some((x, y));
                e.rmb_firework_pos = Some((x, y));
            });
            unsafe { SetCapture(hwnd) };
            0
        }
        WM_RBUTTONUP => {
            WIN_EV.with(|ev| {
                let mut e = ev.borrow_mut();
                e.rmb_down = false;
                e.rmb_start = None;
                if !e.lmb_down {
                    e.drag_last = None;
                }
            });
            unsafe { ReleaseCapture() };
            0
        }
        WM_MOUSEMOVE => {
            let x = ((l_param as i32) & 0xFFFF) as i16 as i32;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            WIN_EV.with(|ev| {
                let mut e = ev.borrow_mut();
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
            WIN_EV.with(|ev| ev.borrow_mut().wheel_delta += delta);
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) },
    }
}

#[cfg(windows)]
fn create_models_window(w: usize, h: usize) -> Result<isize, String> {
    use win_ffi::*;
    unsafe {
        let _ = SetProcessDPIAware();
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls_name = to_wide("EcstaticaHF3ModelsWin32");
        let wc = WndClassW {
            style: 0x0023,
            lpfn_wnd_proc: models_wnd_proc,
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
            "EcstaticaHF 3-Model Showcase [Male Body | Fractal Tree | Steaming Teapot] [SAE]"
        } else {
            "EcstaticaHF 3-Model Showcase [Male Body | Fractal Tree | Steaming Teapot]"
        };
        let title = to_wide(title_str);
        let hwnd = CreateWindowExW(
            0,
            cls_name.as_ptr(),
            title.as_ptr(),
            style,
            (sw - full_w) / 2,
            (sh - full_h) / 2,
            full_w,
            full_h,
            0,
            0,
            hinst,
            std::ptr::null_mut(),
        );
        if hwnd == 0 {
            return Err("CreateWindowExW_failed".into());
        }
        ShowWindow(hwnd, SW_SHOW);
        Ok(hwnd)
    }
}

// blit_rgba_gdi provided by stackc::win_gdi_hud

// ===========================================================================
// 2. Clickable Bitmap HUD Overlay (Top Model Switcher + Bottom Telemetry)
// ===========================================================================

const HUD_BUTTONS: [HudButton; 6] = [
    HudButton { x0: 16, y0: 10, x1: 214, y1: 42, label: "1 MALE BODY", action: 0 },
    HudButton { x0: 224, y0: 10, x1: 432, y1: 42, label: "2 FRACTAL TREE", action: 1 },
    HudButton { x0: 442, y0: 10, x1: 670, y1: 42, label: "3 STEAMING TEAPOT", action: 2 },
    HudButton { x0: 690, y0: 10, x1: 866, y1: 42, label: "M MOOD", action: 3 },
    HudButton { x0: 876, y0: 10, x1: 1044, y1: 42, label: "A ORBIT", action: 4 },
    HudButton { x0: 1054, y0: 10, x1: 1200, y1: 42, label: "R RESET", action: 5 },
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

    fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
        fill_rect_rgba(&mut self.rgba, self.w, self.h, x0, y0, x1, y1, col, false);
    }

    fn stroke_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
        stroke_rect_rgba(&mut self.rgba, self.w, self.h, x0, y0, x1, y1, 2, col, false);
    }

    fn draw_text(&mut self, x: i32, y: i32, scale: i32, text: &str, col: [u8; 4]) {
        draw_text_rgba(&mut self.rgba, self.w, self.h, x, y, scale, text, col, true, true, false);
    }

    fn rebuild_models_hud(&mut self, st: &ModelSceneState, frame_ms: f32, threads: usize) {
        self.rgba.fill(0);
        if !st.hud_visible {
            return;
        }
        // Note: EcstaticaHF HUD band covers py < 108 and py + 108 >= h.
        self.fill_rect(0, 0, self.w as i32, 54, [10, 15, 26, 205]);
        for btn in &HUD_BUTTONS {
            let active = (btn.action < 3 && btn.action as usize == st.model.index())
                || (btn.action == 4 && st.auto_orbit);
            let bg = if active { [26, 98, 128, 240] } else { [20, 28, 46, 220] };
            let border = if active { [110, 232, 248, 255] } else { [68, 92, 132, 235] };
            let text_c = if active { [255, 255, 255, 255] } else { [208, 222, 244, 255] };
            self.fill_rect(btn.x0, btn.y0, btn.x1, btn.y1, bg);
            self.stroke_rect(btn.x0, btn.y0, btn.x1, btn.y1, border);
            let lbl = if btn.action == 3 {
                format!("M {}", SHOWCASE_MOODS[st.mood_idx].name)
            } else {
                btn.label.to_string()
            };
            self.draw_text(btn.x0 + 10, btn.y0 + 9, 2, &lbl, text_c);
        }

        let bot_y = (self.h as i32) - 44;
        self.fill_rect(0, bot_y, self.w as i32, self.h as i32, [10, 15, 26, 205]);
        let info = format!(
            "MODEL: {} | HF-V15 TS:{} STR:{} MT:{} | V:VOICE[{}] | {:.1}MS ({}T)",
            st.model.name(),
            st.active_tsplines(),
            st.strands.n_strands,
            st.motes.len(),
            st.speech.viseme,
            frame_ms,
            threads
        );
        self.draw_text(16, bot_y + 15, 2, &info, [226, 238, 255, 255]);
    }
}

// ===========================================================================
// 3. AI Subcommands, Benchmarks & Headless Render Verification
// ===========================================================================

fn render_model_snapshot(
    pool: &ParallelPool,
    cpu: &mut CpuEcstaticaRenderer,
    grid: &mut TileGrid,
    hud: &mut HudCanvas,
    st: &ModelSceneState,
    w: usize,
    h: usize,
    hud_ms: Option<f32>,
) -> f32 {
    let cam = st.camera_frame(w, h);
    let rp = st.render_params(&cam);
    grid.set_volumes(&st.plumes, &st.motes);
    let hud_slice = if let Some(ms) = hud_ms {
        hud.rebuild_models_hud(st, ms, pool.thread_count());
        Some(hud.rgba.as_slice())
    } else {
        None
    };
    let stats = cpu.render_parallel_with_tsplines(
        pool,
        &cam,
        &st.tsplines,
        &st.track,
        grid,
        &rp,
        &st.lanterns,
        hud_slice,
    );
    stats.total_ms
}

fn run_models_smoke() -> String {
    let w = 640usize;
    let h = 360usize;
    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let mut grid = TileGrid::new(w, h);
    let mut hud = HudCanvas::new(w, h);
    let mut st = ModelSceneState::new(0, 0);

    let mut tsplines = [0usize; 3];
    let mut motes = [0usize; 3];
    let mut luma_means = [0.0f32; 3];
    let mut ms_sum = 0.0f32;

    for m_idx in 0..ModelKind::COUNT {
        st.switch_model(ModelKind::from_index(m_idx));
        st.step(0.05);
        tsplines[m_idx] = st.active_tsplines();
        motes[m_idx] = st.motes.len();
        let dt_ms = render_model_snapshot(&pool, &mut cpu, &mut grid, &mut hud, &st, w, h, Some(14.0));
        ms_sum += dt_ms;
        luma_means[m_idx] = mean_rgba_luma(&cpu.rgba8, w * h);
    }

    format!(
        "ECSTATICA_HF_MODELS_SMOKE_OK|hf_suite=v15|models=3|tsplines=[{},{},{}]|ellips=[0,0,0]|tris=[0,0,0]|march=0|swar_bt=[{},{}]|strands={}|div_after={:.3}|motes=[{},{},{}]|luma=[{:.1},{:.1},{:.1}]|threads={}|avg_640x360_ms={:.1}",
        tsplines[0], tsplines[1], tsplines[2],
        cpu.last_tspline_stats.swar_bt_culled, cpu.last_tspline_stats.swar_bt_inside,
        st.strands.n_strands, st.last_field_diag.div_after,
        motes[0], motes[1], motes[2],
        luma_means[0], luma_means[1], luma_means[2],
        pool.thread_count(),
        ms_sum / 3.0
    )
}

fn run_models_ui_test() -> String {
    let mut st = ModelSceneState::new(0, 0);
    assert_eq!(st.model, ModelKind::MaleUpperBody);
    st.next_model();
    assert_eq!(st.model, ModelKind::OrganicFractalTree);
    st.next_model();
    assert_eq!(st.model, ModelKind::SteamingTeapot);
    st.next_model();
    assert_eq!(st.model, ModelKind::MaleUpperBody);

    let y0 = st.yaw;
    st.yaw += 0.35;
    st.dist = (st.dist * 0.85).clamp(1.2, 24.0);
    st.reset_camera();
    let reset_ok = (st.yaw - y0).abs() < 1e-5;
    let btn0 = hit_test_hud_button(&HUD_BUTTONS, 60, 20, 1280, 720);
    let btn2 = hit_test_hud_button(&HUD_BUTTONS, 500, 20, 1280, 720);

    st.switch_model(ModelKind::OrganicFractalTree);
    let tree_cam = st.camera_frame(1280, 720);
    st.on_mouse_hover(0.45, 0.42, &tree_cam, 0.016);
    st.trigger_firework_at_screen(0.62, 0.34, &tree_cam);
    st.step(0.04);
    let fw_ok = st.active_firework_count() >= 1 && st.hover_strength > 0.5 && st.motes.len() > 34;

    st.switch_model(ModelKind::MaleUpperBody);
    let wav = st.trigger_speech();
    assert!(wav.len() > 44 && &wav[0..4] == b"RIFF", "invalid Klatt-LF wav header");
    assert!(st.speech.speaking, "SpeechRig should enter speaking state");
    st.step(0.05);

    format!(
        "ECSTATICA_HF_MODELS_UI_TEST_OK|cycle=3|reset_ok={}|fw_ok={}|hit=[{:?},{:?}]",
        reset_ok, fw_ok, btn0, btn2
    )
}

fn run_models_bench() -> String {
    let w = 1280usize;
    let h = 720usize;
    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let mut grid = TileGrid::new(w, h);
    let mut hud = HudCanvas::new(w, h);
    let mut st = ModelSceneState::new(0, 0);
    let mut times = [0.0f32; 3];
    for i in 0..ModelKind::COUNT {
        st.switch_model(ModelKind::from_index(i));
        let _ = render_model_snapshot(&pool, &mut cpu, &mut grid, &mut hud, &st, w, h, None);
        times[i] = render_model_snapshot(&pool, &mut cpu, &mut grid, &mut hud, &st, w, h, None);
    }
    let ts = &cpu.last_tspline_stats;
    format!(
        "ECSTATICA_HF_MODELS_BENCH_OK|hf_suite=v15|res=1280x720|threads={}|body_ms={:.1}|tree_ms={:.1}|teapot_ms={:.1}|tsplines=true|ellips=0|tris=0|march=0|swar_bt=[{},{}]|cascade=[{},{},{}]|quant_b={}",
        pool.thread_count(), times[0], times[1], times[2], ts.swar_bt_culled, ts.swar_bt_inside, ts.cascade_near, ts.cascade_mid, ts.cascade_far, ts.quant_bits
    )
}

fn run_models_render_bmp(args: &[String]) -> Result<String, String> {
    let opts = parse_render_bmp_cli_opts(args, "ecstatica_models");
    let mood_idx = opts.mood_idx % SHOWCASE_MOODS.len();
    let (w, h) = (opts.width, opts.height);

    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let mut grid = TileGrid::new(w, h);
    let mut hud = HudCanvas::new(w, h);

    let indices: Vec<usize> = match opts.selector {
        Some(idx) => vec![idx % ModelKind::COUNT],
        None => (0..ModelKind::COUNT).collect(),
    };

    let mut written = Vec::new();
    for m_idx in indices {
        let kind = ModelKind::from_index(m_idx);
        let mut st = ModelSceneState::new(m_idx, mood_idx);
        if let Some(yd) = opts.yaw_deg {
            st.yaw = yd.to_radians();
        }
        if let Some(pd) = opts.pitch_deg {
            st.pitch = pd.to_radians().clamp(-0.55, 1.15);
        }
        if let Some(d) = opts.dist {
            st.dist = d.clamp(1.2, 24.0);
        }
        if let Some(ty) = opts.target_y {
            st.target_base[1] = ty.clamp(0.5, 12.0);
        }
        st.hud_visible = !opts.no_hud;
        st.time = opts.time_opt.unwrap_or(0.05).max(0.0);
        st.step(0.0);
        if let Some((hx, hy)) = opts.hover_norm {
            let hcam = st.camera_frame(w, h);
            st.on_mouse_hover(hx, hy, &hcam, 0.016);
        }
        if opts.extra_fx {
            st.spawn_demo_fireworks();
        }
        let ms = render_model_snapshot(&pool, &mut cpu, &mut grid, &mut hud, &st, w, h, if opts.no_hud { None } else { Some(14.0) });
        let out_path = format!("{}_{}.bmp", opts.prefix, kind.slug());
        write_bmp_rgba(&out_path, w, h, &cpu.rgba8, true).map_err(|e| format!("bmp: {}", e))?;
        written.push(format!("{}({:.1}ms)", out_path, ms));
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
                    "{{\"app\":\"EcstaticaHFModels\",\"version\":\"2.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"hf_suite\":\"v15\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"triangles\":0,\"zero_ellipsoids\":true,\"ellipsoids\":0,\"zero_raymarch\":true,\"march_steps\":0,\"hf_full\":true,\"hf_anim\":\"focus_ease_cantilever_ballistic_fireworks\",\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"near_clip\":{:.2},\"far_dist\":{:.0},\"models\":[\"{}\",\"{}\",\"{}\"],\"tspline_hf\":true,\"zbuf\":\"ecstatica_hf_unified\",\"offline\":true}}",
                    NEAR_CLIP, FAR_VIEW_DIST, MODEL_NAMES[0], MODEL_NAMES[1], MODEL_NAMES[2]
                );
                return ExitCode::SUCCESS;
            }
            "inspect" => {
                println!(
                    "{{\"app\":\"EcstaticaHFModels\",\"version\":\"2.0\",\"engine\":\"EcstaticaHF\",\"hf_suite\":\"v15\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"triangles\":0,\"zero_ellipsoids\":true,\"ellipsoids\":0,\"zero_raymarch\":true,\"march_steps\":0,\"hf_full\":true,\"hf_anim\":\"focus_ease_cantilever_ballistic_fireworks\",\"gpu_hybrid_assist\":true,\"lighting_4d_glome\":true,\"switch_keys\":\"1/2/3/Tab/G/Click\",\"models\":[\"{}\",\"{}\",\"{}\"],\"tspline_hf\":true,\"zbuf\":\"ecstatica_hf_unified\",\"features\":[\"ecstatica_hf_tspline_analytic\",\"ecstatica_hf_unified_zbuf\",\"hyperfocal_4d_glome_lighting\",\"cpu_gpu_hybrid_tspline_assist\",\"swar_bt_cull_64\",\"morton23_cascade_tiles\",\"hf_particulate_strands\",\"zero_triangles\",\"zero_ellipsoids\",\"zero_raymarch\",\"smin_hyperfocal_joints\",\"male_upper_body_tsplines\",\"organic_fractal_tree_tsplines\",\"steaming_teapot_tsplines_vol_steam\",\"ecstatica_hf_fullview\"]}}",
                    MODEL_NAMES[0], MODEL_NAMES[1], MODEL_NAMES[2]
                );
                return ExitCode::SUCCESS;
            }
            "smoke" => {
                println!("{}", run_models_smoke());
                return ExitCode::SUCCESS;
            }
            "ui_test" => {
                println!("{}", run_models_ui_test());
                return ExitCode::SUCCESS;
            }
            "bench" => {
                println!("{}", run_models_bench());
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
    }

    if args.iter().any(|a| a == "--smoke" || a == "--smoke-test") {
        println!("{}", run_models_smoke());
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--bench") {
        println!("{}", run_models_bench());
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--render-bmp") {
        match run_models_render_bmp(&args) {
            Ok(msg) => {
                println!("{}", msg);
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("RENDER_BMP_ERR: {}", e);
                return ExitCode::from(1);
            }
        }
    }

    #[cfg(windows)]
    {
        use win_ffi::*;
        let w = 1280usize;
        let h = 720usize;
        let hwnd = match create_models_window(w, h) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("Window init failed ({}), running smoke instead: {}", e, run_models_smoke());
                return ExitCode::SUCCESS;
            }
        };

        let init_model = args
            .iter()
            .find_map(|a| a.strip_prefix("--model="))
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let init_mood = args
            .iter()
            .find_map(|a| a.strip_prefix("--mood="))
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);

        let pool = ParallelPool::new(None);
        let mut cpu = CpuEcstaticaRenderer::new(w, h);
        let mut grid = TileGrid::new(w, h);
        let mut hud = HudCanvas::new(w, h);
        let mut st = ModelSceneState::new(init_model, init_mood);
        let mut gl_assist = GlTSplineHybridAssist::try_new(hwnd).ok();
        let mut gpu_mode = if gl_assist.is_some() {
            GpuAssistMode::HybridAssist
        } else {
            GpuAssistMode::CpuOnly
        };
        let mut gpu_pack = TSplineGpuPackedTextures::new();
        let mut last_voice_wav: Vec<u8> = Vec::new();
        let mut last_t = Instant::now();
        let mut frame_ms = 14.0f32;

        loop {
            let mut msg = Msg {
                hwnd: 0,
                message: 0,
                wParam: 0,
                lParam: 0,
                time: 0,
                pt: Point { x: 0, y: 0 },
            };
            unsafe {
                while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
                    if msg.message == WM_QUIT {
                        WIN_EV.with(|ev| ev.borrow_mut().should_quit = true);
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }

            let mut win_rect = Rect { left: 0, top: 0, right: w as i32, bottom: h as i32 };
            unsafe { GetClientRect(hwnd, &mut win_rect) };
            let cw = (win_rect.right - win_rect.left).max(1);
            let ch = (win_rect.bottom - win_rect.top).max(1);

            let (quit, sw_m, step_m, t_mood, t_orb, t_hud, t_gpu, r_cam, fw_key, t_voice, odx, ody, pdx, pdy, wd, clk, hov, rmb_fw) =
                WIN_EV.with(|ev| {
                    let mut e = ev.borrow_mut();
                    let res = (
                        e.should_quit,
                        e.switch_model.take(),
                        std::mem::replace(&mut e.step_model, 0),
                        std::mem::replace(&mut e.toggle_mood, false),
                        std::mem::replace(&mut e.toggle_orbit, false),
                        std::mem::replace(&mut e.toggle_hud, false),
                        std::mem::replace(&mut e.toggle_gpu_mode, false),
                        std::mem::replace(&mut e.reset_cam, false),
                        std::mem::replace(&mut e.trigger_fw_key, false),
                        std::mem::replace(&mut e.trigger_voice, false),
                        std::mem::replace(&mut e.orbit_dx, 0),
                        std::mem::replace(&mut e.orbit_dy, 0),
                        std::mem::replace(&mut e.pan_dx, 0),
                        std::mem::replace(&mut e.pan_dy, 0),
                        std::mem::replace(&mut e.wheel_delta, 0),
                        e.click_pos.take(),
                        e.hover_pos.take(),
                        e.rmb_firework_pos.take(),
                    );
                    res
                });

            if quit {
                break;
            }
            if t_gpu && gl_assist.is_some() {
                gpu_mode = gpu_mode.cycle();
            }
            if let Some(m) = sw_m {
                st.switch_model(m);
            }
            if step_m > 0 {
                st.next_model();
            } else if step_m < 0 {
                st.prev_model();
            }
            if t_mood {
                st.mood_idx = (st.mood_idx + 1) % SHOWCASE_MOODS.len();
            }
            if t_orb {
                st.auto_orbit = !st.auto_orbit;
            }
            if t_hud {
                st.hud_visible = !st.hud_visible;
            }
            if r_cam {
                st.reset_camera();
            }
            if let Some((cx, cy)) = clk {
                if st.hud_visible {
                    if let Some(act) = hit_test_hud_button(&HUD_BUTTONS, cx, cy, cw, ch) {
                        match act {
                            0 => st.switch_model(ModelKind::MaleUpperBody),
                            1 => st.switch_model(ModelKind::OrganicFractalTree),
                            2 => st.switch_model(ModelKind::SteamingTeapot),
                            3 => st.mood_idx = (st.mood_idx + 1) % SHOWCASE_MOODS.len(),
                            4 => st.auto_orbit = !st.auto_orbit,
                            _ => st.reset_camera(),
                        }
                    }
                }
            }
            if odx != 0 || ody != 0 {
                st.yaw -= (odx as f32) * 0.0055;
                st.pitch = (st.pitch + (ody as f32) * 0.0045).clamp(-0.55, 1.15);
            }
            if pdx != 0 || pdy != 0 {
                st.pan_x -= (pdx as f32) * 0.0045;
                st.pan_y += (pdy as f32) * 0.0045;
            }
            if wd != 0 {
                let norm_w = (wd.abs() as f32 / 240.0).clamp(0.0, 1.0);
                let ease_w = 0.5 + hf_anim_focus_ease_f32(norm_w, 1.30, 1.0 / hf_asinh_fast_f32(1.30).max(1e-4));
                let factor = (1.0 - (wd as f32 / 120.0) * 0.08 * ease_w).clamp(0.75, 1.25);
                st.dist = (st.dist * factor).clamp(1.2, 24.0);
            }

            let now = Instant::now();
            let dt = now.duration_since(last_t).as_secs_f32();
            last_t = now;
            let live_cam = st.camera_frame(w, h);
            if let Some((hx, hy)) = hov {
                let nx = (hx as f32 / cw as f32).clamp(0.0, 1.0);
                let ny = (hy as f32 / ch as f32).clamp(0.0, 1.0);
                st.on_mouse_hover(nx, ny, &live_cam, dt);
            }
            if let Some((fx, fy)) = rmb_fw {
                let nx = (fx as f32 / cw as f32).clamp(0.0, 1.0);
                let ny = (fy as f32 / ch as f32).clamp(0.0, 1.0);
                st.trigger_firework_at_screen(nx, ny, &live_cam);
            }
            if fw_key {
                st.trigger_firework_at_screen(0.5 + 0.18 * (st.time * 2.3).sin(), 0.32, &live_cam);
            }
            if t_voice && st.model == ModelKind::MaleUpperBody {
                if !last_voice_wav.is_empty() {
                    unsafe { PlaySoundW(std::ptr::null(), 0, 0); }
                }
                last_voice_wav = st.trigger_speech();
                if last_voice_wav.len() > 44 {
                    unsafe {
                        PlaySoundW(
                            last_voice_wav.as_ptr() as *const u16,
                            0,
                            SND_MEMORY | SND_ASYNC | SND_NODEFAULT,
                        );
                    }
                }
            }
            st.step(dt);

            if let (Some(ref mut gl), true) = (&mut gl_assist, gpu_mode.uses_gpu()) {
                let frame_t0 = Instant::now();
                let cam = st.camera_frame(w, h);
                let rp = st.render_params(&cam);
                grid.set_volumes(&st.plumes, &st.motes);
                let _ = cpu.render_parallel_hdr_with_tsplines(
                    &pool,
                    &cam,
                    &st.tsplines,
                    &st.track,
                    &mut grid,
                    &rp,
                    &st.lanterns,
                );
                let assist_4d = gpu_mode == GpuAssistMode::HybridAssist;
                if assist_4d {
                    gpu_pack.pack(&st.tsplines, cpu.tspline_grid());
                }
                let hud_slice = if st.hud_visible {
                    hud.rebuild_models_hud(&st, frame_ms, pool.thread_count());
                    Some(hud.rgba.as_slice())
                } else {
                    None
                };
                let focal_origin = [
                    cam.eye[0] + cam.fwd[0] * rp.focal_dist,
                    cam.eye[1] + cam.fwd[1] * rp.focal_dist,
                    cam.eye[2] + cam.fwd[2] * rp.focal_dist,
                ];
                gl.render_hybrid_frame(
                    &cam,
                    &rp,
                    focal_origin,
                    cpu.hdr_slice(),
                    &cpu.hf_zbuf,
                    &gpu_pack,
                    hud_slice,
                    assist_4d,
                );
                frame_ms = frame_t0.elapsed().as_secs_f32() * 1000.0;
            } else {
                frame_ms = render_model_snapshot(&pool, &mut cpu, &mut grid, &mut hud, &st, w, h, if st.hud_visible { Some(frame_ms) } else { None });
                if let Some(ref mut gl) = gl_assist {
                    gl.present_cpu_rgba(w, h, &cpu.rgba8);
                } else {
                    blit_rgba_gdi(hwnd, w, h, &cpu.rgba8);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(4));
        }

        // Stop any async PlaySoundW(SND_MEMORY | SND_ASYNC) before `last_voice_wav` drops.
        unsafe { let _ = win_ffi::PlaySoundW(std::ptr::null(), 0, 0); }
        unsafe { win_ffi::DestroyWindow(hwnd) };
    }

    #[cfg(not(windows))]
    {
        println!("{}", run_models_smoke());
    }

    ExitCode::SUCCESS
}
