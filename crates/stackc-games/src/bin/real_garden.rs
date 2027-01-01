//! EcstaticaHF Real Garden Interactive Demo (`examples/real_garden.sae`)
//!
//! Photoreal zero-triangle, zero-ellipsoid, zero-ray-march botanical sanctuary:
//!   [1] Koi Pond & Arch      [2] Rose Pergola & Fountain
//!   [3] Maple & Lantern Path [4] Lotus & Koi Macro

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::cell::RefCell;
use std::env;
use std::ffi::c_void;
use std::process::ExitCode;
use std::time::Instant;

use stackc::ecstatica_engine::{
    CpuEcstaticaRenderer, ParallelPool, TileGrid, FAR_VIEW_DIST, NEAR_CLIP,
};
#[cfg(windows)]
use stackc::hf_tspline_gpu::GlTSplineHybridAssist;
use stackc::hf_tspline_gpu::{GpuAssistMode, TSplineGpuPackedTextures};
use stackc::hyperfocal::{hf_anim_focus_ease_f32, hf_asinh_fast_f32, write_bmp_rgba};
use stackc_games::real_garden_scene::{GardenSceneState, GardenVista, GARDEN_MOODS, VISTA_NAMES};
use stackc::sae::{sc_sae_ai_cmd, sc_sae_env};
#[cfg(windows)]
use stackc::win_gdi_hud::blit_rgba_gdi;
use stackc::win_gdi_hud::{
    draw_text_rgba, fill_rect_rgba, hit_test_hud_button, mean_rgba_luma, parse_render_bmp_cli_opts,
    stroke_rect_rgba, HudButton,
};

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
    switch_vista: Option<GardenVista>,
    step_vista: i32,
    toggle_mood: bool,
    toggle_orbit: bool,
    toggle_hud: bool,
    toggle_gpu_mode: bool,
    reset_cam: bool,
    lmb_down: bool,
    rmb_down: bool,
    drag_last: Option<(i32, i32)>,
    orbit_dx: i32,
    orbit_dy: i32,
    pan_dx: i32,
    pan_dy: i32,
    wheel_delta: i32,
    click_pos: Option<(i32, i32)>,
    hover_pos: Option<(i32, i32)>,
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
extern "system" fn garden_wnd_proc(hwnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize {
    use win_ffi::*;
    match msg {
        WM_CLOSE => {
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.should_quit = true;
                }
            });
            0
        }
        WM_DESTROY => {
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.should_quit = true;
                }
            });
            unsafe { PostQuitMessage(0) };
            0
        }
        0x0008 | 0x0215 => { // WM_KILLFOCUS | WM_CAPTURECHANGED
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.lmb_down = false;
                    e.rmb_down = false;
                    e.drag_last = None;
                }
            });
            0
        }
        WM_ERASEBKGND => 1,
        WM_KEYDOWN => {
            let vk = w_param as u32;
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    match vk {
                        0x1B => e.should_quit = true,
                        0x31 | 0x61 => e.switch_vista = Some(GardenVista::KoiPondArch),
                        0x32 | 0x62 => e.switch_vista = Some(GardenVista::RosePergolaFountain),
                        0x33 | 0x63 => e.switch_vista = Some(GardenVista::MapleLanternPath),
                        0x34 | 0x64 => e.switch_vista = Some(GardenVista::BotanicalMacro),
                        0x09 | 0x20 | 0x27 => e.step_vista += 1,
                        0x25 => e.step_vista -= 1,
                        0x4D => e.toggle_mood = true,
                        0x41 => e.toggle_orbit = true,
                        0x48 => e.toggle_hud = true,
                        0x47 => e.toggle_gpu_mode = true,
                        0x52 => e.reset_cam = true,
                        _ => {}
                    }
                }
            });
            0
        }
        WM_LBUTTONDOWN => {
            let x = ((l_param as i32) & 0xFFFF) as i16 as i32;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.lmb_down = true;
                    e.drag_last = Some((x, y));
                    e.click_pos = Some((x, y));
                }
            });
            unsafe { SetCapture(hwnd) };
            0
        }
        WM_LBUTTONUP => {
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.lmb_down = false;
                    if !e.rmb_down {
                        e.drag_last = None;
                    }
                }
            });
            unsafe { ReleaseCapture() };
            0
        }
        WM_RBUTTONDOWN => {
            let x = ((l_param as i32) & 0xFFFF) as i16 as i32;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.rmb_down = true;
                    e.drag_last = Some((x, y));
                    e.hover_pos = Some((x, y));
                }
            });
            unsafe { SetCapture(hwnd) };
            0
        }
        WM_RBUTTONUP => {
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.rmb_down = false;
                    if !e.lmb_down {
                        e.drag_last = None;
                    }
                }
            });
            unsafe { ReleaseCapture() };
            0
        }
        WM_MOUSEMOVE => {
            let x = ((l_param as i32) & 0xFFFF) as i16 as i32;
            let y = ((l_param as i32) >> 16) as i16 as i32;
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.hover_pos = Some((x, y));
                    if let Some((lx, ly)) = e.drag_last {
                        let dx = x - lx;
                        let dy = y - ly;
                        if e.lmb_down {
                            e.orbit_dx += dx;
                            e.orbit_dy += dy;
                        } else if e.rmb_down {
                            e.pan_dx += dx;
                            e.pan_dy += dy;
                        }
                        e.drag_last = Some((x, y));
                    }
                }
            });
            0
        }
        WM_MOUSEWHEEL => {
            let delta = ((w_param >> 16) as u16) as i16 as i32;
            WIN_EV.with(|ev| {
                if let Ok(mut e) = ev.try_borrow_mut() {
                    e.wheel_delta += delta;
                }
            });
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) },
    }
}

#[cfg(windows)]
fn create_garden_window(w: usize, h: usize) -> Result<isize, String> {
    use win_ffi::*;
    unsafe {
        let _ = SetProcessDPIAware();
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls_name = to_wide("EcstaticaHFRealGardenWin32");
        let wc = WndClassW {
            style: 0x0023,
            lpfn_wnd_proc: garden_wnd_proc,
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
            "EcstaticaHF Real Botanical Garden [Zero-Tri Analytic T-Splines] [SAE]"
        } else {
            "EcstaticaHF Real Botanical Garden [Zero-Tri Analytic T-Splines]"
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

const HUD_BUTTONS: [HudButton; 7] = [
    HudButton { x0: 14, y0: 10, x1: 184, y1: 42, label: "1 KOI POND", action: 0 },
    HudButton { x0: 192, y0: 10, x1: 378, y1: 42, label: "2 ROSE ARCH", action: 1 },
    HudButton { x0: 386, y0: 10, x1: 578, y1: 42, label: "3 MAPLE PATH", action: 2 },
    HudButton { x0: 586, y0: 10, x1: 770, y1: 42, label: "4 LOTUS MACRO", action: 3 },
    HudButton { x0: 786, y0: 10, x1: 992, y1: 42, label: "M MOOD", action: 4 },
    HudButton { x0: 1000, y0: 10, x1: 1126, y1: 42, label: "A ORBIT", action: 5 },
    HudButton { x0: 1134, y0: 10, x1: 1262, y1: 42, label: "R RESET", action: 6 },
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

    fn rebuild_garden_hud(&mut self, st: &GardenSceneState, frame_ms: f32, threads: usize, gpu_label: &str) {
        self.rgba.fill(0);
        if !st.hud_visible {
            return;
        }
        fill_rect_rgba(&mut self.rgba, self.w, self.h, 0, 0, self.w as i32, 52, [10, 18, 14, 205], false);
        for btn in &HUD_BUTTONS {
            let active = (btn.action < 4 && btn.action as usize == st.vista.index())
                || (btn.action == 5 && st.auto_orbit);
            let bg = if active { [30, 108, 72, 238] } else { [18, 30, 24, 220] };
            let border = if active { [138, 242, 168, 255] } else { [68, 108, 86, 235] };
            let text_c = if active { [255, 255, 255, 255] } else { [208, 234, 218, 255] };
            fill_rect_rgba(&mut self.rgba, self.w, self.h, btn.x0, btn.y0, btn.x1, btn.y1, bg, false);
            stroke_rect_rgba(&mut self.rgba, self.w, self.h, btn.x0, btn.y0, btn.x1, btn.y1, 2, border, false);
            let lbl = if btn.action == 4 {
                format!("M {}", GARDEN_MOODS[st.mood_idx].name)
            } else {
                btn.label.to_string()
            };
            draw_text_rgba(&mut self.rgba, self.w, self.h, btn.x0 + 8, btn.y0 + 9, 2, &lbl, text_c, true, true, false);
        }

        let bot_y = (self.h as i32) - 42;
        fill_rect_rgba(&mut self.rgba, self.w, self.h, 0, bot_y, self.w as i32, self.h as i32, [10, 18, 14, 205], false);
        let pk = st.patch_kind_counts();
        let info = format!(
            "VISTA: {} | TS:{} (T:{} L:{} S:{} B:{}) STR:{} MT:{} | {} | {:.1}MS ({}T) | TRI=0 ELL=0",
            st.vista.name(),
            st.active_tsplines(),
            pk[0], pk[1], pk[2], pk[3],
            st.strands.n_strands,
            st.motes.len(),
            gpu_label,
            frame_ms,
            threads
        );
        draw_text_rgba(&mut self.rgba, self.w, self.h, 14, bot_y + 13, 2, &info, [224, 246, 230, 255], true, true, false);
    }
}

fn render_garden_snapshot(
    pool: &ParallelPool,
    cpu: &mut CpuEcstaticaRenderer,
    grid: &mut TileGrid,
    hud: &mut HudCanvas,
    st: &GardenSceneState,
    w: usize,
    h: usize,
    hud_ms: Option<f32>,
) -> f32 {
    let cam = st.camera_frame(w, h);
    let rp = st.render_params(&cam);
    grid.set_volumes(&st.plumes, &st.motes);
    let hud_slice = if let Some(ms) = hud_ms {
        hud.rebuild_garden_hud(st, ms, pool.thread_count(), "CPU-HF");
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

fn run_garden_smoke() -> String {
    let w = 640usize;
    let h = 360usize;
    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let mut grid = TileGrid::new(w, h);
    let mut hud = HudCanvas::new(w, h);
    let mut st = GardenSceneState::new(0, 0);

    let mut tsplines = [0usize; 4];
    let mut motes = [0usize; 4];
    let mut luma_means = [0.0f32; 4];
    let mut ms_sum = 0.0f32;

    for v_idx in 0..GardenVista::COUNT {
        st.switch_vista(GardenVista::from_index(v_idx));
        st.step(0.05);
        tsplines[v_idx] = st.active_tsplines();
        motes[v_idx] = st.motes.len();
        let dt_ms = render_garden_snapshot(&pool, &mut cpu, &mut grid, &mut hud, &st, w, h, Some(16.0));
        ms_sum += dt_ms;
        luma_means[v_idx] = mean_rgba_luma(&cpu.rgba8, w * h);
    }

    let pk = st.patch_kind_counts();
    format!(
        "REAL_GARDEN_SMOKE_OK|vistas=4|tsplines=[{},{},{},{}]|kinds=[{},{},{},{}]|ellips=[0,0,0,0]|tris=[0,0,0,0]|march=0|swar_bt=[{},{}]|strands={}|div_after={:.3}|motes=[{},{},{},{}]|luma=[{:.1},{:.1},{:.1},{:.1}]|threads={}|avg_640x360_ms={:.1}",
        tsplines[0], tsplines[1], tsplines[2], tsplines[3],
        pk[0], pk[1], pk[2], pk[3],
        cpu.last_tspline_stats.swar_bt_culled, cpu.last_tspline_stats.swar_bt_inside,
        st.strands.n_strands, st.last_field_diag.div_after,
        motes[0], motes[1], motes[2], motes[3],
        luma_means[0], luma_means[1], luma_means[2], luma_means[3],
        pool.thread_count(),
        ms_sum / 4.0
    )
}

fn run_garden_ui_test() -> String {
    let mut st = GardenSceneState::new(0, 0);
    assert_eq!(st.vista, GardenVista::KoiPondArch);
    st.next_vista();
    assert_eq!(st.vista, GardenVista::RosePergolaFountain);
    st.next_vista();
    assert_eq!(st.vista, GardenVista::MapleLanternPath);
    st.next_vista();
    assert_eq!(st.vista, GardenVista::BotanicalMacro);
    st.next_vista();
    assert_eq!(st.vista, GardenVista::KoiPondArch);

    let m0 = st.mood_idx;
    st.cycle_mood();
    let mood_changed = st.mood_idx != m0;
    let y0 = st.yaw;
    st.yaw += 0.42;
    st.reset_camera();
    let reset_ok = (st.yaw - y0).abs() < 1e-5;
    let cam = st.camera_frame(1280, 720);
    st.on_mouse_hover(0.45, 0.48, &cam, 0.016);
    st.step(0.04);
    let pk = st.patch_kind_counts();
    let all_4_kinds = pk[0] > 0 && pk[1] > 0 && pk[2] > 0 && pk[3] > 0;
    let btn0 = hit_test_hud_button(&HUD_BUTTONS, 60, 20, 1280, 720);
    let btn3 = hit_test_hud_button(&HUD_BUTTONS, 650, 20, 1280, 720);

    format!(
        "REAL_GARDEN_UI_TEST_OK|cycle=4|mood_ok={}|reset_ok={}|all_4_kinds={}|hover_str={:.2}|hit=[{:?},{:?}]",
        mood_changed, reset_ok, all_4_kinds, st.hover_strength, btn0, btn3
    )
}

fn run_garden_bench() -> String {
    let w = 1280usize;
    let h = 720usize;
    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let mut grid = TileGrid::new(w, h);
    let mut hud = HudCanvas::new(w, h);
    let mut st = GardenSceneState::new(0, 0);
    let mut times = [0.0f32; 4];
    for i in 0..GardenVista::COUNT {
        st.switch_vista(GardenVista::from_index(i));
        let _ = render_garden_snapshot(&pool, &mut cpu, &mut grid, &mut hud, &st, w, h, None);
        times[i] = render_garden_snapshot(&pool, &mut cpu, &mut grid, &mut hud, &st, w, h, None);
    }
    let ts = &cpu.last_tspline_stats;
    format!(
        "REAL_GARDEN_BENCH_OK|res=1280x720|threads={}|koi_ms={:.1}|pergola_ms={:.1}|maple_ms={:.1}|macro_ms={:.1}|ellips=0|tris=0|march=0|swar_bt=[{},{}]|cascade=[{},{},{}]|quant_b={}",
        pool.thread_count(), times[0], times[1], times[2], times[3],
        ts.swar_bt_culled, ts.swar_bt_inside, ts.cascade_near, ts.cascade_mid, ts.cascade_far, ts.quant_bits
    )
}

fn run_garden_render_bmp(args: &[String]) -> Result<String, String> {
    let opts = parse_render_bmp_cli_opts(args, "real_garden");
    let mood_idx = opts.mood_idx % GARDEN_MOODS.len();
    let (w, h) = (opts.width, opts.height);

    let pool = ParallelPool::new(None);
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let mut grid = TileGrid::new(w, h);
    let mut hud = HudCanvas::new(w, h);

    let indices: Vec<usize> = match opts.selector {
        Some(idx) => vec![idx % GardenVista::COUNT],
        None => (0..GardenVista::COUNT).collect(),
    };

    let mut written = Vec::new();
    for v_idx in indices {
        let vista = GardenVista::from_index(v_idx);
        let mut st = GardenSceneState::new(v_idx, mood_idx);
        st.hud_visible = !opts.no_hud;
        st.time = opts.time_opt.unwrap_or(0.08).max(0.0);
        st.step(0.0);
        let ms = render_garden_snapshot(
            &pool,
            &mut cpu,
            &mut grid,
            &mut hud,
            &st,
            w,
            h,
            if opts.no_hud { None } else { Some(16.0) },
        );
        let out_path = format!("{}_{}.bmp", opts.prefix, vista.slug());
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
                    "{{\"app\":\"RealGarden\",\"version\":\"1.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"zero_triangles\":true,\"triangles\":0,\"zero_ellipsoids\":true,\"ellipsoids\":0,\"zero_raymarch\":true,\"march_steps\":0,\"gpu_hybrid_assist\":true,\"near_clip\":{:.2},\"far_dist\":{:.0},\"vistas\":[\"{}\",\"{}\",\"{}\",\"{}\"],\"moods\":[\"{}\",\"{}\",\"{}\"],\"offline\":true}}",
                    NEAR_CLIP, FAR_VIEW_DIST,
                    VISTA_NAMES[0], VISTA_NAMES[1], VISTA_NAMES[2], VISTA_NAMES[3],
                    GARDEN_MOODS[0].name, GARDEN_MOODS[1].name, GARDEN_MOODS[2].name
                );
                return ExitCode::SUCCESS;
            }
            "inspect" => {
                let st = GardenSceneState::new(0, 0);
                let pk = st.patch_kind_counts();
                println!(
                    "{{\"app\":\"RealGarden\",\"version\":\"1.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"renderer\":\"ecstatica_hf_tspline_analytic\",\"tsplines\":{},\"swept_tube\":{},\"revolution_lathe\":{},\"surface_sheet\":{},\"bicubic_patch\":{},\"strands\":{},\"motes\":{},\"zero_triangles\":true,\"zero_ellipsoids\":true,\"zero_raymarch\":true,\"showcase_env\":5,\"features\":[\"koi_pond_fresnel_beer_lambert\",\"rose_arch_pergola\",\"crimson_maple_sakura_sss\",\"bicubic_teak_bench_ferns\",\"yukimi_lantern_orbs\",\"4d_zonal_bounce\",\"avx2_4caster_shadows\"]}}",
                    st.active_tsplines(), pk[0], pk[1], pk[2], pk[3], st.strands.n_strands, st.motes.len()
                );
                return ExitCode::SUCCESS;
            }
            "smoke" => {
                println!("{}", run_garden_smoke());
                return ExitCode::SUCCESS;
            }
            "ui_test" => {
                println!("{}", run_garden_ui_test());
                return ExitCode::SUCCESS;
            }
            "bench" => {
                println!("{}", run_garden_bench());
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
    }

    if args.iter().any(|a| a == "--smoke" || a == "--smoke-test") {
        println!("{}", run_garden_smoke());
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--bench") {
        println!("{}", run_garden_bench());
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--render-bmp") {
        match run_garden_render_bmp(&args) {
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
        let hwnd = match create_garden_window(w, h) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("Window init failed ({}), running smoke instead: {}", e, run_garden_smoke());
                return ExitCode::SUCCESS;
            }
        };

        let init_vista = args
            .iter()
            .find_map(|a| a.strip_prefix("--vista="))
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
        let mut st = GardenSceneState::new(init_vista, init_mood);
        let mut gl_assist = GlTSplineHybridAssist::try_new(hwnd).ok();
        let mut gpu_mode = if gl_assist.is_some() {
            GpuAssistMode::HybridAssist
        } else {
            GpuAssistMode::CpuOnly
        };
        let mut gpu_pack = TSplineGpuPackedTextures::new();
        let mut last_t = Instant::now();
        let mut frame_ms = 18.0f32;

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

            let (quit, sw_v, step_v, t_mood, t_orb, t_hud, t_gpu, r_cam, odx, ody, pdx, pdy, wd, clk, hov) =
                WIN_EV.with(|ev| {
                    let mut e = ev.borrow_mut();
                    (
                        e.should_quit,
                        e.switch_vista.take(),
                        std::mem::replace(&mut e.step_vista, 0),
                        std::mem::replace(&mut e.toggle_mood, false),
                        std::mem::replace(&mut e.toggle_orbit, false),
                        std::mem::replace(&mut e.toggle_hud, false),
                        std::mem::replace(&mut e.toggle_gpu_mode, false),
                        std::mem::replace(&mut e.reset_cam, false),
                        std::mem::replace(&mut e.orbit_dx, 0),
                        std::mem::replace(&mut e.orbit_dy, 0),
                        std::mem::replace(&mut e.pan_dx, 0),
                        std::mem::replace(&mut e.pan_dy, 0),
                        std::mem::replace(&mut e.wheel_delta, 0),
                        e.click_pos.take(),
                        e.hover_pos.take(),
                    )
                });

            if quit {
                break;
            }
            if t_gpu && gl_assist.is_some() {
                gpu_mode = gpu_mode.cycle();
            }
            if let Some(v) = sw_v {
                st.switch_vista(v);
            }
            if step_v > 0 {
                st.next_vista();
            } else if step_v < 0 {
                st.prev_vista();
            }
            if t_mood {
                st.cycle_mood();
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
                            0..=3 => st.switch_vista(GardenVista::from_index(act as usize)),
                            4 => st.cycle_mood(),
                            5 => st.auto_orbit = !st.auto_orbit,
                            _ => st.reset_camera(),
                        }
                    }
                }
            }
            if odx != 0 || ody != 0 {
                st.yaw -= (odx as f32) * 0.0055;
                st.pitch = (st.pitch + (ody as f32) * 0.0045).clamp(-0.18, 1.15);
            }
            if pdx != 0 || pdy != 0 {
                st.pan_x -= (pdx as f32) * 0.0045;
                st.pan_y += (pdy as f32) * 0.0045;
            }
            if wd != 0 {
                let norm_w = (wd.abs() as f32 / 240.0).clamp(0.0, 1.0);
                let ease_w = 0.5 + hf_anim_focus_ease_f32(norm_w, 1.28, 1.0 / hf_asinh_fast_f32(1.28).max(1e-4));
                let factor = (1.0 - (wd as f32 / 120.0) * 0.08 * ease_w).clamp(0.75, 1.25);
                st.dist = (st.dist * factor).clamp(1.2, 20.0);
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
                    hud.rebuild_garden_hud(&st, frame_ms, pool.thread_count(), gpu_mode.label());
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
                frame_ms = render_garden_snapshot(
                    &pool,
                    &mut cpu,
                    &mut grid,
                    &mut hud,
                    &st,
                    w,
                    h,
                    if st.hud_visible { Some(frame_ms) } else { None },
                );
                if let Some(ref mut gl) = gl_assist {
                    gl.present_cpu_rgba(w, h, &cpu.rgba8);
                } else {
                    blit_rgba_gdi(hwnd, w, h, &cpu.rgba8);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(4));
        }

        drop(gl_assist);
        unsafe { win_ffi::DestroyWindow(hwnd) };
    }

    #[cfg(not(windows))]
    {
        println!("{}", run_garden_smoke());
    }

    ExitCode::SUCCESS
}
