//! Standalone zero-crate Win32 + OpenGL 3.3 Core + WinMM HDR16/PBR/Audio Studio
//! porting `examples/hyperfocal_head_teapot_studio.html` 1:1.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::cell::RefCell;
use std::env;
use std::process::ExitCode;
use std::time::Instant;

use stackc::compiler_facade::altbt_swar::morton23_tile_key;
use stackc::engine_facade::hyperfocal::{
    clamp_f64, compute_pou_error, hf_anim_focus_ease_f32, hf_asinh_fast_f32,
    hf_fullview_cascade_f32, hf_mat3_mul_vec, hf_rot3_from_euler, mix_f64, write_bmp_rgba,
};
use stackc::hf_voice_audio::synth_klatt_lf_wav;
use stackc::sae::{sc_sae_ai_cmd, sc_sae_env, sc_sae_profile};
use stackc_games::studio_gl::gl_studio;
use stackc_games::studio_meshes::{build_head_mesh, build_teapot_mesh};
use stackc_games::studio_renderer::{
    apply_slider, compute_camera_matrices, ray_hit_head, verify_poly_voice_tables, win_ffi,
    win_stop_audio, HudAction, HudOverlay, ModelKind, SoftwareRenderer, StudioState,
};
#[cfg(windows)]
use stackc::win_gdi_hud::blit_rgba_gdi;

// ===========================================================================
// 7. Re-Entrancy-Safe Win32 Event Queue, Loop & Shared Interaction Handler
// ===========================================================================

#[derive(Clone, Copy, Debug)]
enum UiEvent {
    Close,
    Destroy,
    Resize(usize, usize),
    CancelDrag,
    MouseMove(i32, i32),
    LButtonDown(i32, i32),
    LButtonUp(i32, i32),
    RButtonDown(i32, i32),
    RButtonUp(i32, i32),
    MouseWheel(i16),
    KeyDown(u8),
}

#[cfg(windows)]
thread_local! {
    static UI_EVENTS: RefCell<Vec<UiEvent>> = const { RefCell::new(Vec::new()) };
}

#[cfg(windows)]
#[inline]
fn push_studio_ui_event(ev: UiEvent) {
    UI_EVENTS.with(|q| {
        if let Ok(mut v) = q.try_borrow_mut() {
            v.push(ev);
        }
    });
}

#[cfg(windows)]
struct InteractionState {
    win_w: usize,
    win_h: usize,
    running: bool,
    destroyed: bool,
    lmb_down: bool,
    rmb_down: bool,
    captured: bool,
    rmb_moved: f64,
    down_x: i32,
    down_y: i32,
    drag_x: i32,
    drag_y: i32,
    active_slider: Option<usize>,
    last_mesh_rebuild: Instant,
    force_mesh_rebuild: bool,
}

#[cfg(windows)]
impl InteractionState {
    fn new(w: usize, h: usize) -> Self {
        Self {
            win_w: w,
            win_h: h,
            running: true,
            destroyed: false,
            lmb_down: false,
            rmb_down: false,
            captured: false,
            rmb_moved: 0.0,
            down_x: 0,
            down_y: 0,
            drag_x: 0,
            drag_y: 0,
            active_slider: None,
            last_mesh_rebuild: Instant::now(),
            force_mesh_rebuild: true,
        }
    }

    fn release_capture_if_held(&mut self) {
        if self.captured {
            self.captured = false;
            unsafe {
                win_ffi::ReleaseCapture();
            }
        }
    }

    fn take_capture(&mut self, hwnd: isize) {
        if !self.captured && hwnd != 0 {
            self.captured = true;
            unsafe {
                win_ffi::SetCapture(hwnd);
            }
        }
    }
}

#[cfg(windows)]
fn drain_and_handle_events(
    hwnd: isize,
    st: &mut StudioState,
    hud: &mut HudOverlay,
    inter: &mut InteractionState,
) -> usize {
    use win_ffi::*;
    let raw_events: Vec<UiEvent> = UI_EVENTS.with(|q| q.borrow_mut().drain(..).collect());
    let total_count = raw_events.len();
    if total_count == 0 {
        return 0;
    }

    // Coalesce back-to-back MouseMove events per tick to eliminate high-DPI queue lag.
    let mut events: Vec<UiEvent> = Vec::with_capacity(raw_events.len());
    for ev in raw_events {
        if matches!(ev, UiEvent::MouseMove(_, _))
            && matches!(events.last(), Some(UiEvent::MouseMove(_, _)))
        {
            if let Some(last) = events.last_mut() {
                *last = ev;
            }
        } else {
            events.push(ev);
        }
    }

    let wi = inter.win_w.max(1) as f64;
    let hi = inter.win_h.max(1) as f64;

    for ev in events {
        match ev {
            UiEvent::Close => {
                inter.running = false;
                inter.lmb_down = false;
                inter.rmb_down = false;
                inter.active_slider = None;
                inter.captured = false;
            }
            UiEvent::Destroy => {
                inter.running = false;
                inter.destroyed = true;
                inter.lmb_down = false;
                inter.rmb_down = false;
                inter.active_slider = None;
                inter.captured = false;
            }
            UiEvent::Resize(nw, nh) => {
                if nw >= 160 && nh >= 120 && (inter.win_w != nw || inter.win_h != nh) {
                    inter.win_w = nw;
                    inter.win_h = nh;
                    st.hud_dirty = true;
                }
            }
            UiEvent::CancelDrag => {
                let was_geom_slider = matches!(inter.active_slider, Some(0 | 1));
                inter.lmb_down = false;
                inter.rmb_down = false;
                inter.active_slider = None;
                inter.captured = false;
                if was_geom_slider {
                    inter.force_mesh_rebuild = true;
                }
            }
            UiEvent::MouseMove(lx, ly) => {
                st.mouse_x = clamp_f64(((lx as f64) / wi) * 2.0 - 1.0, -1.0, 1.0);
                st.mouse_y = clamp_f64(1.0 - ((ly as f64) / hi) * 2.0, -1.0, 1.0);
                if let Some(sl_idx) = inter.active_slider {
                    let sy = hud
                        .hits
                        .iter()
                        .find(|r| matches!(r.act, HudAction::Slider(idx) if idx == sl_idx))
                        .map_or(ly, |r| r.y + r.h / 2);
                    if let Some((HudAction::Slider(s_i), frac)) = hud.hit_test_studio_hud(lx, sy) {
                        apply_slider(st, s_i, frac);
                    }
                } else if inter.lmb_down {
                    let dx = (lx - inter.drag_x) as f64;
                    let dy = (ly - inter.drag_y) as f64;
                    st.target_yaw -= dx * 0.007;
                    st.target_pitch = clamp_f64(st.target_pitch + dy * 0.0055, -0.25, 1.05);
                    inter.drag_x = lx;
                    inter.drag_y = ly;
                } else if inter.rmb_down {
                    let d = (((lx - inter.down_x).pow(2) + (ly - inter.down_y).pow(2)) as f64).sqrt();
                    inter.rmb_moved = inter.rmb_moved.max(d);
                }
            }
            UiEvent::LButtonDown(lx, ly) => {
                inter.down_x = lx;
                inter.down_y = ly;
                inter.drag_x = lx;
                inter.drag_y = ly;
                if let Some((act, frac)) = hud.hit_test_studio_hud(lx, ly) {
                    match act {
                        HudAction::ModelHead => st.set_model(ModelKind::Head),
                        HudAction::ModelTeapot => st.set_model(ModelKind::Teapot),
                        HudAction::CycleSubdiv => {
                            st.subdiv = (st.subdiv + 1) % 3;
                            st.dirty_mesh = true;
                            st.hud_dirty = true;
                        }
                        HudAction::ToggleWire => {
                            st.wire = !st.wire;
                            st.hud_dirty = true;
                        }
                        HudAction::ToggleTurn => {
                            st.turn = !st.turn;
                            st.hud_dirty = true;
                        }
                        HudAction::ToggleHud => {
                            st.hidden_hud = !st.hidden_hud;
                            st.hud_dirty = true;
                        }
                        HudAction::Reset => st.reset(),
                        HudAction::ToggleAux => {
                            st.aux = !st.aux;
                            st.hud_dirty = true;
                        }
                        HudAction::Speak => st.speak(),
                        HudAction::Preset(i) => {
                            if st.model == ModelKind::Head {
                                st.head_mat = i;
                            } else {
                                st.pot_mat = i;
                            }
                            st.hud_dirty = true;
                        }
                        HudAction::Rig(i) => st.set_rig(i),
                        HudAction::Slider(i) => {
                            inter.active_slider = Some(i);
                            apply_slider(st, i, frac);
                            inter.take_capture(hwnd);
                        }
                    }
                } else {
                    inter.lmb_down = true;
                    inter.take_capture(hwnd);
                }
            }
            UiEvent::LButtonUp(_, _) => {
                let was_geom_slider = matches!(inter.active_slider, Some(0 | 1));
                inter.lmb_down = false;
                inter.active_slider = None;
                if was_geom_slider {
                    inter.force_mesh_rebuild = true;
                }
                inter.release_capture_if_held();
            }
            UiEvent::RButtonDown(lx, ly) => {
                inter.rmb_down = true;
                inter.rmb_moved = 0.0;
                inter.down_x = lx;
                inter.down_y = ly;
            }
            UiEvent::RButtonUp(lx, ly) => {
                if inter.rmb_down && st.model == ModelKind::Head {
                    let d = (((lx - inter.down_x).pow(2) + (ly - inter.down_y).pow(2)) as f64).sqrt();
                    if inter.rmb_moved.max(d) < 10.0 {
                        let (_, _, _, _, inv_vp, _) =
                            compute_camera_matrices(st, inter.win_w, inter.win_h);
                        let ndc_x = clamp_f64(((lx as f64) / wi) * 2.0 - 1.0, -1.0, 1.0) as f32;
                        let ndc_y = clamp_f64(1.0 - ((ly as f64) / hi) * 2.0, -1.0, 1.0) as f32;
                        if ray_hit_head(ndc_x, ndc_y, &inv_vp) {
                            st.speak();
                        }
                    }
                }
                inter.rmb_down = false;
            }
            UiEvent::MouseWheel(delta) => {
                let step = if delta > 0 { -0.32 } else { 0.32 };
                st.target_zoom = clamp_f64(st.target_zoom + step, 2.2, 11.5);
            }
            UiEvent::KeyDown(vk) => match vk {
                27 => {
                    inter.running = false;
                }
                b'1' => st.set_model(ModelKind::Head),
                b'2' => st.set_model(ModelKind::Teapot),
                b'S' => {
                    st.subdiv = (st.subdiv + 1) % 3;
                    st.dirty_mesh = true;
                    st.hud_dirty = true;
                }
                b'W' => {
                    st.wire = !st.wire;
                    st.hud_dirty = true;
                }
                b'G' => {
                    st.turn = !st.turn;
                    st.hud_dirty = true;
                }
                b'H' => {
                    st.hidden_hud = !st.hidden_hud;
                    st.hud_dirty = true;
                }
                b'R' => st.reset(),
                32 => {
                    if st.model == ModelKind::Head {
                        st.speak();
                    }
                }
                b'M' => {
                    if st.model == ModelKind::Head {
                        st.head_mat = (st.head_mat + 1) % 4;
                    } else {
                        st.pot_mat = (st.pot_mat + 1) % 4;
                    }
                    st.hud_dirty = true;
                }
                b'L' => {
                    let nxt = (st.rig + 1) % 4;
                    st.set_rig(nxt);
                }
                b'T' => {
                    st.aux = !st.aux;
                    st.hud_dirty = true;
                }
                b'E' => {
                    st.ecc = clamp_f64(st.ecc + 0.04, 0.0, 2.2);
                    st.dirty_mesh = true;
                    st.sync_metrics();
                }
                b'Q' => {
                    st.ecc = clamp_f64(st.ecc - 0.04, 0.0, 2.2);
                    st.dirty_mesh = true;
                    st.sync_metrics();
                }
                b'F' => {
                    st.focus = clamp_f64(st.focus + 0.04, 0.25, 3.0);
                    st.dirty_mesh = true;
                    st.sync_metrics();
                }
                b'V' => {
                    st.focus = clamp_f64(st.focus - 0.04, 0.25, 3.0);
                    st.dirty_mesh = true;
                    st.sync_metrics();
                }
                _ => {}
            },
        }
    }
    let _ = WM_MOUSEACTIVATE;
    total_count
}

#[cfg(windows)]
extern "system" fn studio_wnd_proc(hwnd: isize, msg: u32, wp: usize, lp: isize) -> isize {
    use win_ffi::*;
    let lx = (lp & 0xFFFF) as i16 as i32;
    let ly = ((lp >> 16) & 0xFFFF) as i16 as i32;

    match msg {
        WM_ERASEBKGND => 1,
        WM_CLOSE => {
            push_studio_ui_event(UiEvent::Close);
            unsafe { DestroyWindow(hwnd) };
            0
        }
        WM_DESTROY => {
            push_studio_ui_event(UiEvent::Destroy);
            unsafe { PostQuitMessage(0) };
            0
        }
        WM_SIZE => {
            push_studio_ui_event(UiEvent::Resize((lp & 0xFFFF) as usize, ((lp >> 16) & 0xFFFF) as usize));
            0
        }
        WM_KILLFOCUS => {
            push_studio_ui_event(UiEvent::CancelDrag);
            0
        }
        WM_CAPTURECHANGED => {
            if lp != hwnd {
                push_studio_ui_event(UiEvent::CancelDrag);
            }
            0
        }
        WM_MOUSEMOVE => {
            push_studio_ui_event(UiEvent::MouseMove(lx, ly));
            0
        }
        WM_LBUTTONDOWN => {
            push_studio_ui_event(UiEvent::LButtonDown(lx, ly));
            0
        }
        WM_LBUTTONUP => {
            push_studio_ui_event(UiEvent::LButtonUp(lx, ly));
            0
        }
        WM_RBUTTONDOWN => {
            push_studio_ui_event(UiEvent::RButtonDown(lx, ly));
            0
        }
        WM_RBUTTONUP => {
            push_studio_ui_event(UiEvent::RButtonUp(lx, ly));
            0
        }
        WM_MOUSEWHEEL => {
            push_studio_ui_event(UiEvent::MouseWheel(((wp >> 16) as u16) as i16));
            0
        }
        WM_KEYDOWN => {
            push_studio_ui_event(UiEvent::KeyDown((wp & 0xFF) as u8));
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
    }
}

#[cfg(windows)]
fn create_studio_window(w: usize, h: usize, hidden: bool) -> Result<(isize, isize), String> {
    use win_ffi::*;
    unsafe {
        let _ = SetProcessDPIAware();
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls_name = to_wide("HyperFocalStudioWin32");
        let wc = WndClassW {
            style: 0x0023, // CS_HREDRAW | CS_VREDRAW | CS_OWNDC
            lpfn_wnd_proc: studio_wnd_proc,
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
        let style = WS_OVERLAPPEDWINDOW | if hidden { 0 } else { WS_VISIBLE };
        let mut rect = Rect {
            left: 0,
            top: 0,
            right: w as i32,
            bottom: h as i32,
        };
        AdjustWindowRect(&mut rect, style, 0);
        let full_w = rect.right - rect.left;
        let full_h = rect.bottom - rect.top;
        let sw = GetSystemMetrics(0).max(full_w);
        let sh = GetSystemMetrics(1).max(full_h);
        let title_str = if sc_sae_env("SAE_SANDBOX_MODE") == "1" {
            "Hyper-Focal T-Spline Studio // Upper Body & Classic Teapot (OpenGL 3.3) [SAE OFFLINE]"
        } else {
            "Hyper-Focal T-Spline Studio // Upper Body & Classic Teapot (OpenGL 3.3)"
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
        ShowWindow(hwnd, if hidden { SW_HIDE } else { SW_SHOW });
        Ok((hwnd, hinst))
    }
}

// blit_rgba_gdi provided by stackc::win_gdi_hud

// ===========================================================================
// 8. CLI Modes, Smoke Test & Interactive Loop
// ===========================================================================

fn print_studio_usage() {
    println!("hyperfocal_head_teapot_studio.exe — Standalone Win32 + OpenGL 3.3 PBR & Klatt-LF Studio");
    println!("Usage:");
    println!("  hyperfocal_head_teapot_studio.exe [--model head|teapot] [--subdiv 0|1|2] [--software]");
    println!("  hyperfocal_head_teapot_studio.exe --smoke-test [--render-bmp <prefix>] [--software]");
    println!("  hyperfocal_head_teapot_studio.exe --ui-test [--software]");
    println!("  hyperfocal_head_teapot_studio.exe --render-bmp <prefix> [--subdiv 0|1|2] [--software]");
    println!("  hyperfocal_head_teapot_studio.exe --ai-cmd=<status|inspect|smoke|ui_test>  (or SAE_AI_CMD / SAE_PROFILE env)");
}

fn verify_geometry_and_audio() -> Result<(usize, i64, f64), String> {
    let mut b_counts = [0usize; 3];
    let mut t_counts = [0usize; 3];
    for lvl in 0..=2 {
        let mh = build_head_mesh(1.25, 1.55, lvl as i32);
        let mt = build_teapot_mesh(1.25, 1.55, lvl as i32);
        b_counts[lvl] = mh.tris;
        t_counts[lvl] = mt.tris;
    }
    if b_counts != [198_372, 256_756, 325_108] {
        return Err(format!("body_tris_mismatch:{:?}", b_counts));
    }
    if t_counts != [6_416, 25_664, 91_904] {
        return Err(format!("teapot_tris_mismatch:{:?}", t_counts));
    }
    let pou_err = compute_pou_error(1.25, 1.55);
    if pou_err >= 1e-12 {
        return Err(format!("pou_err_high:{:e}", pou_err));
    }
    let (_s, _nhf, poly_err) = verify_poly_voice_tables(1.25, 1.55);
    if poly_err != 0 {
        return Err(format!("poly_rt_err:{}", poly_err));
    }
    let (wav, env) = synth_klatt_lf_wav(1569, 2376, 1.25, 1.55, 0);
    if wav.len() <= 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" || env.is_empty() {
        return Err("klatt_wav_header_fail".into());
    }
    let max_env = env.iter().copied().fold(0.0_f32, f32::max);
    if max_env < 0.5 {
        return Err(format!("klatt_env_low:{}", max_env));
    }
    Ok((wav.len(), poly_err, pou_err))
}

#[cfg(windows)]
fn run_offscreen_render_pair(
    prefix: Option<&str>,
    subdiv: i32,
    force_sw: bool,
    cam_override: Option<[f64; 4]>,
) -> Result<&'static str, String> {
    let w = 1280usize;
    let h = 720usize;
    let (hwnd, hinst) = create_studio_window(w, h, true)?;
    let mut gl_opt = if force_sw {
        None
    } else {
        gl_studio::GlRenderer::new(hwnd, hinst).ok()
    };
    let renderer_name = if gl_opt.is_some() {
        "opengl33_hdr16"
    } else {
        "software_pbr_fallback"
    };

    let mut st = StudioState::new(ModelKind::Head, subdiv);
    st.renderer_label = if gl_opt.is_some() { "OpenGL 3.3 HDR16+PBR" } else { "CPU PBR Fallback" };
    let mut hud = HudOverlay::new();
    let mut sw = SoftwareRenderer::new();

    for (kind, suffix, top_down) in [
        (ModelKind::Head, "_head.bmp", false),
        (ModelKind::Teapot, "_teapot.bmp", false),
    ] {
        st.set_model(kind);
        if let (ModelKind::Head, Some([cy, cp, cz, cty])) = (kind, cam_override) {
            st.yaw = cy;
            st.pitch = cp;
            st.zoom = cz;
            st.cam_target_y = Some(cty);
            st.hidden_hud = true;
        } else {
            st.yaw = if kind == ModelKind::Head { 0.16 } else { 0.42 };
            st.pitch = if kind == ModelKind::Head { 0.08 } else { 0.22 };
            st.zoom = if kind == ModelKind::Head { 8.25 } else { 4.55 };
            st.cam_target_y = None;
            st.hidden_hud = false;
        }
        st.target_yaw = st.yaw;
        st.target_pitch = st.pitch;
        st.target_zoom = st.zoom;
        st.time = 1.25;
        st.speech.step(0.016, st.time);
        if let Some(ref mut gl) = gl_opt {
            gl.ensure_mesh(&mut st);
            hud.rebuild_studio_hud(&mut st, w, h);
            let px = gl.render(&mut st, &hud, w, h, true).ok_or("gl_readpixels_none")?;
            hud.uploaded_gen = hud.gen;
            if let Some(pref) = prefix {
                write_bmp_rgba(&format!("{}{}", pref, suffix), w, h, &px, top_down)
                    .map_err(|e| format!("write_bmp:{}", e))?;
            }
        } else {
            sw.ensure_mesh(&mut st);
            hud.rebuild_studio_hud(&mut st, w, h);
            let px = sw.render(&mut st, &hud, w, h);
            if let Some(pref) = prefix {
                write_bmp_rgba(&format!("{}{}", pref, suffix), w, h, px, true)
                    .map_err(|e| format!("write_bmp:{}", e))?;
            }
        }
    }

    drop(gl_opt);
    unsafe {
        win_ffi::DestroyWindow(hwnd);
    }
    Ok(renderer_name)
}

#[cfg(windows)]
fn step_studio_frame(
    hwnd: isize,
    st: &mut StudioState,
    hud: &mut HudOverlay,
    inter: &mut InteractionState,
    gl_opt: &mut Option<gl_studio::GlRenderer>,
    sw: &mut SoftwareRenderer,
    dt: f64,
    last_fps_hud: &mut f64,
    offscreen_only: bool,
) {
    st.poll_async_audio();
    st.time += dt;
    st.fps = mix_f64(st.fps, 1.0 / dt.max(0.004), 0.1);
    if (st.time - *last_fps_hud).abs() >= 0.5 {
        *last_fps_hud = st.time;
        st.hud_dirty = true;
    }
    if st.model == ModelKind::Head {
        let prev_speaking = st.speech.speaking;
        let prev_viseme = st.speech.viseme;
        st.speech.step(dt, st.time);
        if st.speech.speaking != prev_speaking || st.speech.viseme != prev_viseme {
            st.hud_dirty = true;
        }
    }
    if st.turn && !inter.lmb_down {
        let spd = if st.model == ModelKind::Head { 0.16 } else { 0.24 };
        st.target_yaw += dt * spd;
    }
    let raw_k = clamp_f64(dt * 7.0, 0.0, 1.0) as f32;
    let cam_k = hf_anim_focus_ease_f32(raw_k, 1.35, 1.0 / hf_asinh_fast_f32(1.35).max(1e-4)) as f64;
    let pose_m = hf_rot3_from_euler((st.mouse_smooth_x * 0.04) as f32, (st.mouse_smooth_y * 0.03) as f32, 0.0);
    let _pose_g = hf_mat3_mul_vec(&pose_m, [0.0, 0.0, 1.0]);
    st.yaw = mix_f64(st.yaw, st.target_yaw, cam_k);
    st.pitch = mix_f64(st.pitch, st.target_pitch, cam_k);
    st.zoom = mix_f64(st.zoom, st.target_zoom, cam_k);
    let m_k = hf_anim_focus_ease_f32(clamp_f64(dt * 8.0, 0.0, 1.0) as f32, 1.25, 1.0 / hf_asinh_fast_f32(1.25).max(1e-4)) as f64;
    st.mouse_smooth_x = mix_f64(st.mouse_smooth_x, st.mouse_x, m_k);
    st.mouse_smooth_y = mix_f64(st.mouse_smooth_y, st.mouse_y, m_k);

    let now = Instant::now();
    let allow_rebuild = if !st.dirty_mesh {
        false
    } else if inter.force_mesh_rebuild || !matches!(inter.active_slider, Some(0 | 1)) {
        true
    } else {
        now.duration_since(inter.last_mesh_rebuild).as_millis() >= 120
    };
    if allow_rebuild {
        inter.last_mesh_rebuild = now;
        inter.force_mesh_rebuild = false;
    }

    let cur_w = inter.win_w;
    let cur_h = inter.win_h;
    if let Some(ref mut gl) = gl_opt {
        gl.ensure_mesh_opts(st, allow_rebuild);
        hud.rebuild_studio_hud(st, cur_w, cur_h);
        let _ = gl.render_opts(st, hud, cur_w, cur_h, offscreen_only, allow_rebuild);
        hud.uploaded_gen = hud.gen;
    } else {
        sw.ensure_mesh_opts(st, allow_rebuild);
        hud.rebuild_studio_hud(st, cur_w, cur_h);
        let px = sw.render_opts(st, hud, cur_w, cur_h, allow_rebuild);
        if !offscreen_only {
            blit_rgba_gdi(hwnd, cur_w, cur_h, px);
        }
    }
}

#[cfg(windows)]
fn run_ui_click_test(force_sw: bool) -> Result<String, String> {
    use win_ffi::*;
    let t0 = Instant::now();
    let w = 1280usize;
    let h = 720usize;
    let (hwnd, hinst) = create_studio_window(w, h, true)?;
    let mut gl_opt = if force_sw {
        None
    } else {
        gl_studio::GlRenderer::new(hwnd, hinst).ok()
    };
    let mut st = StudioState::new(ModelKind::Head, 1);
    st.renderer_label = if gl_opt.is_some() {
        "OpenGL 3.3 HDR16+PBR"
    } else {
        "CPU PBR Fallback"
    };
    let mut hud = HudOverlay::new();
    let mut sw = SoftwareRenderer::new();
    let mut inter = InteractionState::new(w, h);
    let mut last_fps_hud = 0.0_f64;
    let mut frames = 0usize;
    let mut hud_rebuilds = 0u64;
    let mut events = 0usize;

    let lp_xy = |x: i32, y: i32| -> isize { ((x as u16) as isize) | (((y as u16) as isize) << 16) };
    let pump = |hwnd: isize,
                st: &mut StudioState,
                hud: &mut HudOverlay,
                inter: &mut InteractionState|
     -> usize {
        unsafe {
            let mut msg: Msg = std::mem::zeroed();
            while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    inter.running = false;
                    break;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        drain_and_handle_events(hwnd, st, hud, inter)
    };
    let mut advance = |inter: &mut InteractionState,
                       st: &mut StudioState,
                       hud: &mut HudOverlay,
                       gl_opt: &mut Option<gl_studio::GlRenderer>,
                       sw: &mut SoftwareRenderer,
                       dt: f64| {
        let prev_gen = hud.gen;
        step_studio_frame(hwnd, st, hud, inter, gl_opt, sw, dt, &mut last_fps_hud, true);
        if hud.gen != prev_gen {
            hud_rebuilds += 1;
        }
        frames += 1;
    };

    // Frame 0: populate HUD hit rectangles
    advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);
    if hud.hits.is_empty() {
        return Err("hud_hits_empty".into());
    }

    // 1. Re-entrant WM_MOUSEACTIVATE + LMB orbit drag (SetCapture + 20 moves + ReleaseCapture)
    unsafe { SendMessageW(hwnd, WM_MOUSEACTIVATE, 0, 0) };
    unsafe { SendMessageW(hwnd, WM_LBUTTONDOWN, 1, lp_xy(640, 360)) };
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    if !inter.lmb_down || !inter.captured {
        return Err("lmb_orbit_capture_not_set".into());
    }
    let yaw_before = st.target_yaw;
    for k in 1..=20 {
        unsafe { SendMessageW(hwnd, WM_MOUSEMOVE, 1, lp_xy(640 + k * 6, 360 + k * 2)) };
        events += pump(hwnd, &mut st, &mut hud, &mut inter);
        advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);
    }
    unsafe { SendMessageW(hwnd, WM_LBUTTONUP, 0, lp_xy(760, 400)) };
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    if inter.lmb_down || inter.captured {
        return Err("lmb_orbit_release_failed".into());
    }
    if (st.target_yaw - yaw_before).abs() < 0.1 {
        return Err("orbit_drag_did_not_move_yaw".into());
    }

    // 2. Click HUD buttons using exact hit rects
    let hit_center = |hud: &HudOverlay, check: fn(HudAction) -> bool| -> (i32, i32) {
        hud.hits
            .iter()
            .find(|r| check(r.act))
            .map(|r| (r.x + r.w / 2, r.y + r.h / 2))
            .unwrap_or((640, 360))
    };
    let (tx, ty) = hit_center(&hud, |a| matches!(a, HudAction::ModelTeapot));
    unsafe {
        SendMessageW(hwnd, WM_LBUTTONDOWN, 1, lp_xy(tx, ty));
        SendMessageW(hwnd, WM_LBUTTONUP, 0, lp_xy(tx, ty));
    }
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);
    if st.model != ModelKind::Teapot {
        return Err("click_teapot_failed".into());
    }

    let (sx, sy) = hit_center(&hud, |a| matches!(a, HudAction::CycleSubdiv));
    unsafe {
        SendMessageW(hwnd, WM_LBUTTONDOWN, 1, lp_xy(sx, sy));
        SendMessageW(hwnd, WM_LBUTTONUP, 0, lp_xy(sx, sy));
    }
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);
    if st.subdiv != 2 {
        return Err("click_subdiv_failed".into());
    }

    let (hx, hy) = hit_center(&hud, |a| matches!(a, HudAction::ModelHead));
    unsafe {
        SendMessageW(hwnd, WM_LBUTTONDOWN, 1, lp_xy(hx, hy));
        SendMessageW(hwnd, WM_LBUTTONUP, 0, lp_xy(hx, hy));
    }
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);
    if st.model != ModelKind::Head {
        return Err("click_head_failed".into());
    }

    // 3. Idle frames verify HUD does NOT spuriously rebuild every frame (at most 1 0.5s FPS tick)
    let idle_start_gen = hud.gen;
    for _ in 0..10 {
        advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);
    }
    if hud.gen > idle_start_gen + 1 {
        return Err(format!("spurious_idle_hud_rebuilds:{}->{}", idle_start_gen, hud.gen));
    }

    // 4. Slider drag (Ecc slider 0 + Az slider 2)
    let ecc_rect = hud
        .hits
        .iter()
        .find(|r| matches!(r.act, HudAction::Slider(0)))
        .ok_or("missing_ecc_slider")?;
    let (sl_x0, sl_y, sl_w) = (ecc_rect.x, ecc_rect.y + ecc_rect.h / 2, ecc_rect.w);
    unsafe { SendMessageW(hwnd, WM_LBUTTONDOWN, 1, lp_xy(sl_x0 + 10, sl_y)) };
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    for k in 1..=10 {
        unsafe { SendMessageW(hwnd, WM_MOUSEMOVE, 1, lp_xy(sl_x0 + (sl_w * k) / 10, sl_y)) };
        events += pump(hwnd, &mut st, &mut hud, &mut inter);
        advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);
    }
    unsafe { SendMessageW(hwnd, WM_LBUTTONUP, 0, lp_xy(sl_x0 + sl_w - 8, sl_y)) };
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);

    // 5. Async Speak button + RMB ray-pick click on head center
    let (spx, spy) = hit_center(&hud, |a| matches!(a, HudAction::Speak));
    unsafe {
        SendMessageW(hwnd, WM_LBUTTONDOWN, 1, lp_xy(spx, spy));
        SendMessageW(hwnd, WM_LBUTTONUP, 0, lp_xy(spx, spy));
    }
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    unsafe {
        SendMessageW(hwnd, WM_RBUTTONDOWN, 2, lp_xy(640, 340));
        SendMessageW(hwnd, WM_RBUTTONUP, 0, lp_xy(640, 340));
    }
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    std::thread::sleep(std::time::Duration::from_millis(80));
    advance(&mut inter, &mut st, &mut hud, &mut gl_opt, &mut sw, 0.016);

    // 6. Wheel, resize, capture lost, and WM_CLOSE
    unsafe {
        SendMessageW(hwnd, WM_MOUSEWHEEL, (120i16 as u16 as usize) << 16, 0);
        SendMessageW(hwnd, WM_SIZE, 0, lp_xy(1280, 720));
        SendMessageW(hwnd, WM_CAPTURECHANGED, 0, 0);
        SendMessageW(hwnd, WM_CLOSE, 0, 0);
    }
    events += pump(hwnd, &mut st, &mut hud, &mut inter);
    if inter.running {
        return Err("wm_close_did_not_stop".into());
    }

    win_stop_audio();
    drop(gl_opt);
    if !inter.destroyed {
        unsafe {
            DestroyWindow(hwnd);
        }
    }
    let elapsed_ms = t0.elapsed().as_millis();
    Ok(format!(
        "HYPERFOCAL_STUDIO_UI_TEST_OK|events={}|frames={}|hud_rebuilds={}|ms={}",
        events, frames, hud_rebuilds, elapsed_ms
    ))
}

#[cfg(windows)]
fn run_studio_interactive(model: ModelKind, subdiv: i32, force_sw: bool) -> Result<(), String> {
    use win_ffi::*;
    let w = 1280usize;
    let h = 720usize;
    let (hwnd, hinst) = create_studio_window(w, h, false)?;
    let mut gl_opt = if force_sw {
        None
    } else {
        gl_studio::GlRenderer::new(hwnd, hinst).ok()
    };

    let mut st = StudioState::new(model, subdiv);
    st.renderer_label = if gl_opt.is_some() {
        "OpenGL 3.3 HDR16+PBR"
    } else {
        "CPU PBR Fallback"
    };
    st.prewarm_default_voice();
    let mut hud = HudOverlay::new();
    let mut sw = SoftwareRenderer::new();
    let mut inter = InteractionState::new(w, h);

    let mut last_t = Instant::now();
    let mut msg: Msg = unsafe { std::mem::zeroed() };
    let mut last_fps_hud = 0.0_f64;

    loop {
        let frame_start = Instant::now();
        unsafe {
            while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    inter.running = false;
                    break;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        drain_and_handle_events(hwnd, &mut st, &mut hud, &mut inter);
        if !inter.running {
            break;
        }
        let now = Instant::now();
        let dt = clamp_f64((now - last_t).as_secs_f64(), 0.001, 0.05);
        last_t = now;

        step_studio_frame(
            hwnd,
            &mut st,
            &mut hud,
            &mut inter,
            &mut gl_opt,
            &mut sw,
            dt,
            &mut last_fps_hud,
            false,
        );

        if frame_start.elapsed() < std::time::Duration::from_millis(2) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    win_stop_audio();
    drop(gl_opt);
    if !inter.destroyed {
        unsafe {
            DestroyWindow(hwnd);
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_studio_usage();
        return ExitCode::SUCCESS;
    }

    let profile = sc_sae_profile();
    let ai_cmd = sc_sae_ai_cmd();
    let sandboxed = sc_sae_env("SAE_SANDBOX_MODE") == "1";

    let mut smoke = false;
    let mut ui_test = false;
    let mut force_sw = false;
    let mut model = ModelKind::Head;
    let mut subdiv = match profile.as_str() {
        "budget" => 0i32,
        "high" => 2i32,
        _ => 1i32,
    };
    let mut render_bmp: Option<String> = None;
    let mut cam_override: Option<[f64; 4]> = None;

    match ai_cmd.as_str() {
        "status" => {
            let (mw, fc, tier) = hf_fullview_cascade_f32(1.8, 0.05, 4800.0, 0.65, 1.35);
            let mkey = morton23_tile_key(12, 8, (tier + 1).max(0) as u8);
            println!(
                "{{\"app\":\"HyperFocalHeadTeapotStudio\",\"version\":\"1.0\",\"kind\":\"studio\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified_asinh\",\"hf_anim\":\"focus_ease_rot3_macro_marschner\",\"near_clip\":0.05,\"far_dist\":4800,\"fullview_macro_w\":{:.3},\"fullview_far_clarity\":{:.3},\"swar_morton23_key\":{},\"res\":\"1280x720\",\"models\":[\"head\",\"teapot\"],\"subdiv_levels\":3,\"renderer\":\"opengl33_hdr16+sw_pbr\",\"audio\":\"klatt_lf_winmm\",\"profile\":\"{}\",\"sandbox\":{},\"offline\":true,\"strict_files\":true}}",
                mw, fc, mkey, profile, sandboxed
            );
            return ExitCode::SUCCESS;
        }
        "inspect" => {
            println!(
                "{{\"app\":\"HyperFocalHeadTeapotStudio\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified_asinh\",\"hf_anim\":\"focus_ease_rot3_macro_marschner\",\"near_clip\":0.05,\"far_dist\":4800,\"models\":[\"head\",\"teapot\"],\"body_tris\":[198372,256756,325108],\"teapot_tris\":[6416,25664,91904],\"rigs\":[\"Rembrandt\",\"Golden Sun\",\"Gallery Soft\",\"Noir Chiaroscuro\"],\"head_presets\":[\"Warm Ivory\",\"Sunlit Olive\",\"Deep Umber\",\"Carrara Marble\"],\"teapot_presets\":[\"Royal Porcelain\",\"Hammered Copper\",\"Kyoto Celadon\",\"Cast-Iron Tetsubin\"],\"audio\":{{\"engine\":\"klatt_lf\",\"sample_rate\":22050,\"wav_bytes\":303452}},\"subdiv\":\"catmull_clark_hyperfocal_cc\",\"poly_numeral\":true,\"offline\":true,\"strict_files\":true}}"
            );
            return ExitCode::SUCCESS;
        }
        "smoke" => smoke = true,
        "ui_test" => ui_test = true,
        "" => {}
        other => {
            eprintln!("ERR:unknown_ai_cmd:{}", other);
            return ExitCode::from(1);
        }
    }

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--smoke-test" => smoke = true,
            "--ui-test" => ui_test = true,
            "--software" => force_sw = true,
            "--model" if i + 1 < args.len() => {
                i += 1;
                if args[i] == "teapot" {
                    model = ModelKind::Teapot;
                } else {
                    model = ModelKind::Head;
                }
            }
            "--subdiv" if i + 1 < args.len() => {
                i += 1;
                if let Ok(v) = args[i].parse::<i32>() {
                    subdiv = v.clamp(0, 2);
                }
            }
            "--render-bmp" if i + 1 < args.len() => {
                i += 1;
                if sandboxed && args[i].contains("..") {
                    eprintln!("ERR:sandbox_path_denied");
                    return ExitCode::from(1);
                }
                render_bmp = Some(args[i].clone());
            }
            "--cam" if i + 1 < args.len() => {
                i += 1;
                let parts: Vec<f64> = args[i]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<f64>().ok())
                    .collect();
                if parts.len() == 4 {
                    cam_override = Some([parts[0], parts[1], parts[2], parts[3]]);
                }
            }
            _ => {}
        }
        i += 1;
    }

    if smoke {
        let (wav_bytes, poly_err, pou_err) = match verify_geometry_and_audio() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("HYPERFOCAL_STUDIO_EXE_SMOKE_FAIL: {}", e);
                return ExitCode::from(1);
            }
        };
        #[cfg(windows)]
        let renderer = match run_offscreen_render_pair(render_bmp.as_deref(), subdiv, force_sw, cam_override) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("HYPERFOCAL_STUDIO_EXE_SMOKE_FAIL: render: {}", e);
                return ExitCode::from(1);
            }
        };
        #[cfg(not(windows))]
        let renderer = "headless";

        println!(
            "HYPERFOCAL_STUDIO_EXE_SMOKE_OK|renderer={}|body_tris=198372/256756/325108|teapot_tris=6416/25664/91904|pou_err={:.2e}|wav_bytes={}|poly_err={}",
            renderer, pou_err, wav_bytes, poly_err
        );
        return ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    {
        if ui_test {
            match run_ui_click_test(force_sw) {
                Ok(msg) => {
                    println!("{}", msg);
                    return ExitCode::SUCCESS;
                }
                Err(e) => {
                    eprintln!("HYPERFOCAL_STUDIO_UI_TEST_FAIL: {}", e);
                    return ExitCode::from(1);
                }
            }
        }
        if let Some(ref pref) = render_bmp {
            match run_offscreen_render_pair(Some(pref), subdiv, force_sw, cam_override) {
                Ok(r) => {
                    println!("HYPERFOCAL_STUDIO_BMP_OK|renderer={}|prefix={}", r, pref);
                    return ExitCode::SUCCESS;
                }
                Err(e) => {
                    eprintln!("Render error: {}", e);
                    return ExitCode::from(1);
                }
            }
        }
        if let Err(e) = run_studio_interactive(model, subdiv, force_sw) {
            eprintln!("Studio runtime error: {}", e);
            return ExitCode::from(1);
        }
        ExitCode::SUCCESS
    }
    #[cfg(not(windows))]
    {
        let _ = (model, subdiv, force_sw, render_bmp, ui_test);
        eprintln!("Native interactive Win32 GUI is only available on Windows.");
        ExitCode::from(1)
    }
}
