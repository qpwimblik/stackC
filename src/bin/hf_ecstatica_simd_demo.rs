//! Interactive EcstaticaHF SIMD + S^3 Glome Conformal Vision Showcase (`examples/hf_ecstatica_simd_demo.sae`)
//!
//! Launches a live native Win32 3D viewport rendering pure-analytic T-splines with
//! zero ray-marching (`march=0`), interactive model switching, live `FOVEA` / `GLOME S3` /
//! `CONE` diagnostic overlays, Baseline vs Tuned `S^3` vision genome toggling, and
//! headless CLI oracle / BMP snapshot modes.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::cell::RefCell;
use std::env;
use std::process::ExitCode;

use stackc::deep_hw::probe_hardware;
use stackc::ecstatica_core::ParallelPool;
use stackc::ecstatica_models::ModelKind;
use stackc::hf_simd_demo::{
    DemoOverlayMode, HfSimdDemoEngine, ACT_OV_GLOME, DEMO_H, DEMO_TOOLBAR, DEMO_W,
};
use stackc::hyperfocal::write_bmp_rgba;
use stackc::sae::sc_sae_ai_cmd;
use stackc::win_gdi_hud::hit_test_hud_button;
#[cfg(windows)]
use stackc::win_tray_common::copy_text_to_clipboard;

#[cfg(windows)]
mod demo_win32 {
    use super::*;
    use stackc::ide_win32::{
        to_wide, BeginPaint, CreateWindowExW, DefWindowProcW, DispatchMessageW, EndPaint,
        GetClientRect, GetMessageW, GetModuleHandleW, InvalidateRect, KillTimer, LoadCursorW,
        PostQuitMessage, RegisterClassExW, SetTimer, ShowWindow, TranslateMessage, HWND, IDC_ARROW,
        LPARAM, LRESULT, MSG, PAINTSTRUCT, RECT, WNDCLASSEXW, WPARAM,
    };
    use stackc::win_gdi_hud::blit_rgba_gdi;

    const WM_DESTROY: u32 = 0x0002;
    const WM_PAINT: u32 = 0x000F;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_TIMER: u32 = 0x0113;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const SW_SHOW: i32 = 5;

    struct LiveGuiState {
        engine: HfSimdDemoEngine,
        pool: ParallelPool,
        dragging: bool,
        last_x: i32,
        last_y: i32,
    }

    thread_local! {
        static GUI_STATE: RefCell<Option<LiveGuiState>> = const { RefCell::new(None) };
    }

    fn unpack_xy(lparam: LPARAM) -> (i32, i32) {
        ((lparam & 0xFFFF) as i16 as i32, ((lparam >> 16) & 0xFFFF) as i16 as i32)
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_TIMER => {
                GUI_STATE.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        if !st.engine.paused {
                            st.engine.render_frame(&st.pool, 0.033);
                        }
                    }
                });
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_PAINT => {
                let mut ps = std::mem::zeroed::<PAINTSTRUCT>();
                let _hdc = BeginPaint(hwnd, &mut ps);
                GUI_STATE.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        let (px, _) = st.engine.render_frame(&st.pool, 0.0);
                        blit_rgba_gdi(hwnd as isize, DEMO_W, DEMO_H, px);
                    }
                });
                EndPaint(hwnd, &ps);
                0
            }
            WM_LBUTTONDOWN => {
                let (cx, cy) = unpack_xy(lparam);
                let mut r = RECT::default();
                GetClientRect(hwnd, &mut r);
                let cw = (r.right - r.left).max(1);
                let ch = (r.bottom - r.top).max(1);
                let hit = hit_test_hud_button(&DEMO_TOOLBAR, cx, cy, cw, ch);
                let mut exported_txt: Option<String> = None;
                GUI_STATE.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        if let Some(act) = hit {
                            if st.engine.apply_action(act) {
                                exported_txt = st.engine.export_snapshot().ok();
                            }
                            st.engine.render_frame(&st.pool, 0.0);
                        } else {
                            st.dragging = true;
                            st.last_x = cx;
                            st.last_y = cy;
                        }
                    }
                });
                if let Some(txt) = exported_txt {
                    copy_text_to_clipboard(hwnd as *mut std::ffi::c_void, &txt);
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_MOUSEMOVE => {
                let (cx, cy) = unpack_xy(lparam);
                let mut moved = false;
                GUI_STATE.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        if st.dragging {
                            let dx = (cx - st.last_x) as f32;
                            let dy = (cy - st.last_y) as f32;
                            st.last_x = cx;
                            st.last_y = cy;
                            st.engine.orbit_by(dx, dy);
                            st.engine.render_frame(&st.pool, 0.0);
                            moved = true;
                        }
                    }
                });
                if moved {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_LBUTTONUP => {
                GUI_STATE.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        st.dragging = false;
                    }
                });
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wparam >> 16) & 0xFFFF) as u16 as i16;
                GUI_STATE.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        st.engine.zoom_by((delta as f32) / 120.0);
                        st.engine.render_frame(&st.pool, 0.0);
                    }
                });
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_KEYDOWN => {
                let vk = (wparam & 0xFF) as u8;
                let mut exported_txt: Option<String> = None;
                GUI_STATE.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        match vk {
                            b'1' => st.engine.set_model(ModelKind::SteamingTeapot),
                            b'2' => st.engine.set_model(ModelKind::MaleUpperBody),
                            b'3' => st.engine.set_model(ModelKind::OrganicFractalTree),
                            b'V' => {
                                let next_ov = st.engine.overlay.next();
                                st.engine.overlay = next_ov;
                                st.engine.status_msg = format!("OVERLAY {}", next_ov.label());
                            }
                            b'G' => st.engine.use_opt_genome = !st.engine.use_opt_genome,
                            b'M' => st.engine.cycle_mood(),
                            b'R' => st.engine.reset_view(),
                            0x20 => st.engine.paused = !st.engine.paused,
                            b'E' => {
                                exported_txt = st.engine.export_snapshot().ok();
                            }
                            _ => {}
                        }
                        st.engine.render_frame(&st.pool, 0.0);
                    }
                });
                if let Some(txt) = exported_txt {
                    copy_text_to_clipboard(hwnd as *mut std::ffi::c_void, &txt);
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_DESTROY => {
                KillTimer(hwnd, 1);
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn launch_viewport(
        kind: ModelKind,
        overlay: DemoOverlayMode,
        opt_genome: bool,
        threads: Option<usize>,
    ) {
        let pool = ParallelPool::new(threads);
        let mut engine = HfSimdDemoEngine::new(DEMO_W, DEMO_H, kind, overlay);
        engine.use_opt_genome = opt_genome;
        engine.render_frame(&pool, 0.02);
        GUI_STATE.with(|cell| {
            *cell.borrow_mut() = Some(LiveGuiState {
                engine,
                pool,
                dragging: false,
                last_x: 0,
                last_y: 0,
            });
        });

        // SAFETY: Standard Win32 window creation using verified `ide_win32` bindings.
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let cls = to_wide("HfEcstaticaSimdDemoCls");
            let title = to_wide("stackC EcstaticaHF SIMD + S^3 Conformal Vision Demo");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x0003,
                lpfnWndProc: wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut(),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: std::ptr::null_mut(),
                lpszMenuName: std::ptr::null(),
                lpszClassName: cls.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                60,
                40,
                DEMO_W as i32 + 16,
                DEMO_H as i32 + 39,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            );
            if !hwnd.is_null() {
                ShowWindow(hwnd, SW_SHOW);
                SetTimer(hwnd, 1, 33, std::ptr::null());
                let mut msg = MSG::default();
                while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }
    }
}

fn parse_demo_cli_flags(args: &[String]) -> (ModelKind, DemoOverlayMode, bool, Option<usize>) {
    let mut kind = ModelKind::SteamingTeapot;
    let mut overlay = DemoOverlayMode::Fovea;
    let mut opt_genome = true;
    let mut req_t = None;
    for a in args {
        if let Some(v) = a.strip_prefix("--model=") {
            kind = match v.trim().to_ascii_lowercase().as_str() {
                "body" | "male" => ModelKind::MaleUpperBody,
                "tree" | "fractal" => ModelKind::OrganicFractalTree,
                _ => ModelKind::SteamingTeapot,
            };
        } else if let Some(v) = a.strip_prefix("--overlay=") {
            if let Some(ov) = DemoOverlayMode::from_str_opt(v) {
                overlay = ov;
            }
        } else if let Some(v) = a.strip_prefix("--genome=") {
            opt_genome = !v.trim().eq_ignore_ascii_case("base");
        } else if let Some(v) = a.strip_prefix("--threads=") {
            if let Ok(t) = v.parse::<usize>() {
                req_t = Some(t.clamp(1, 64));
            }
        }
    }
    (kind, overlay, opt_genome, req_t)
}

fn exec_simd_demo_probe(with_hud: bool) -> i32 {
    let pool = ParallelPool::new(Some(4));
    if !with_hud {
        let (_, compact) = HfSimdDemoEngine::run_demo_benchmark(&pool, true);
        println!("{}", compact);
        return if compact.contains("march_zero=true") { 0 } else { 1 };
    }
    let mut eng = HfSimdDemoEngine::new(
        DEMO_W,
        DEMO_H,
        ModelKind::SteamingTeapot,
        DemoOverlayMode::GlomeS3,
    );
    let (px, snap) = eng.render_frame(&pool, 0.02);
    let non_zero = px.iter().any(|&b| b > 20);
    let hit = hit_test_hud_button(&DEMO_TOOLBAR, 540, 62, DEMO_W as i32, DEMO_H as i32);
    println!(
        "HF_SIMD_DEMO_UI_TEST_OK|march={}|tiles={}|vis={:.2}|fov={:+.2}dB|btn_hit={:?}|px_ok={}",
        snap.march_steps,
        snap.active_tiles,
        snap.vision.overall_score,
        snap.vision.foveal_gain_db,
        hit,
        non_zero
    );
    if snap.march_steps == 0 && non_zero && hit == Some(ACT_OV_GLOME) {
        0
    } else {
        1
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let (kind, overlay, opt_genome, req_t) = parse_demo_cli_flags(&args);
    let ai_cmd = sc_sae_ai_cmd();

    if !ai_cmd.is_empty() {
        let code = match ai_cmd.as_str() {
            "status" | "inspect" => {
                let hw = probe_hardware(95, 50);
                println!(
                    "HF_SIMD_DEMO_STATUS|ok=true|cpu={}|threads={}|isa={}",
                    hw.cpu_brand, hw.logical_cpus, hw.simd_isa
                );
                0
            }
            "smoke" => exec_simd_demo_probe(false),
            "ui_test" => exec_simd_demo_probe(true),
            "bench" => {
                let pool = ParallelPool::new(req_t);
                let (report, compact) = HfSimdDemoEngine::run_demo_benchmark(&pool, false);
                print!("{}", report);
                if compact.contains("march_zero=true") { 0 } else { 1 }
            }
            _ => exec_simd_demo_probe(false),
        };
        return ExitCode::from(code as u8);
    }

    if args.iter().any(|a| a == "--smoke") {
        return ExitCode::from(exec_simd_demo_probe(false) as u8);
    }
    if args.iter().any(|a| a == "--bench") {
        let pool = ParallelPool::new(req_t);
        let (report, compact) = HfSimdDemoEngine::run_demo_benchmark(&pool, false);
        print!("{}", report);
        return ExitCode::from(if compact.contains("march_zero=true") { 0 } else { 1 });
    }
    let bmp_opt = args.iter().enumerate().find_map(|(idx, a)| {
        if let Some(p) = a.strip_prefix("--render-bmp=") {
            Some(p.to_string())
        } else if a == "--render-bmp" {
            Some(
                args.get(idx + 1)
                    .cloned()
                    .unwrap_or_else(|| "hf_simd_demo.bmp".to_string()),
            )
        } else {
            None
        }
    });
    if let Some(out_path) = bmp_opt {
        let pool = ParallelPool::new(req_t);
        let mut eng = HfSimdDemoEngine::new(DEMO_W, DEMO_H, kind, overlay);
        eng.use_opt_genome = opt_genome;
        let (px, snap) = eng.render_frame(&pool, 0.04);
        if let Err(e) = write_bmp_rgba(&out_path, DEMO_W, DEMO_H, px, true) {
            eprintln!("render-bmp error: {}", e);
            return ExitCode::from(1);
        }
        println!(
            "RENDER_BMP_OK|{}|model={}|overlay={}|march={}|ms={:.2}|vis={:.2}|fov={:+.2}dB",
            out_path,
            snap.model_name,
            snap.overlay_name,
            snap.march_steps,
            snap.render_ms,
            snap.vision.overall_score,
            snap.vision.foveal_gain_db,
        );
        return ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    demo_win32::launch_viewport(kind, overlay, opt_genome, req_t);
    #[cfg(not(windows))]
    return ExitCode::from(exec_simd_demo_probe(false) as u8);
    ExitCode::SUCCESS
}
