//! HyperDOS 4+ (`hyperdos4.exe`): Portable Modern-PC DOSBox-Class Workstation
//!
//! Runs authentic MS-DOS 4.10+ workflows from `8086` -> `Pentium III` with:
//! - Interactive GUI + prompt window + native host directory & `.zpt` file pickers
//! - HyperSAT automatic IRQ/DMA/UMB configuration (`628 KB` free conventional RAM)
//! - Multi-core 3dfx Voodoo2 Glide rasterizer + High-Res VESA VBE LFB + Hyper-Focal CRT
//! - Headless `--smoke`, `--cmd`, `--snapshot`, and `--3dfx-snapshot` verification flags.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc_dos::dos_beast_engine::{
    all_vpc_archetypes, audit_exodos_collection, find_beast_runtime, install_beast_engine_windows,
    stage_hyperdos_glsl_for_runtime,
};
use stackc_dos::dos_cfg::user_appdata_root;
use stackc_dos::dos_shell_gui::{
    hit_test_toolbar, map_client_to_canvas, HyperDosMachine, HyperViewMode, ACT_FULLSCREEN,
    ACT_MOUNT_DIR, ACT_MOUNT_ZPT, GUI_H, GUI_W,
};
use stackc::ecstatica_core::ParallelPool;
use stackc::hyperfocal::write_bmp_rgba;
use stackc::win_gdi_hud::compute_viewport_rect;

#[cfg(windows)]
mod win32_gui {
    use super::*;
    use std::cell::RefCell;
    use stackc::ide_win32::{
        to_wide, BeginPaint, CreateWindowExW, DefWindowProcW, DispatchMessageW, EndPaint,
        GetClientRect, GetMessageW, GetModuleHandleW, GetOpenFileNameW, InvalidateRect, KillTimer,
        LoadCursorW, PostQuitMessage, RegisterClassExW, SetTimer, ShowWindow, TranslateMessage,
        HWND, IDC_ARROW, LPARAM, LRESULT, MSG, OPENFILENAMEW, PAINTSTRUCT, POINT, RECT,
        WNDCLASSEXW, WPARAM,
    };
    use stackc::win_gdi_hud::blit_rgba_gdi_scaled;

    #[repr(C)]
    struct BrowseInfoW {
        hwnd_owner: HWND,
        pidl_root: *const std::ffi::c_void,
        psz_display_name: *mut u16,
        lpsz_title: *const u16,
        ul_flags: u32,
        lpfn: *const std::ffi::c_void,
        lparam: isize,
        i_image: i32,
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(lpbi: *mut BrowseInfoW) -> *mut std::ffi::c_void;
        fn SHGetPathFromIDListW(pidl: *const std::ffi::c_void, psz_path: *mut u16) -> i32;
    }
    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pv_reserved: *mut std::ffi::c_void, dw_co_init: u32) -> i32;
        fn CoUninitialize();
        fn CoTaskMemFree(pv: *mut std::ffi::c_void);
    }

    struct StaComGuard(bool);
    impl StaComGuard {
        fn init() -> Self {
            // COINIT_APARTMENTTHREADED = 0x2 (required by SHBrowseForFolderW BIF_NEWDIALOGSTYLE).
            let hr = unsafe { CoInitializeEx(std::ptr::null_mut(), 0x2) };
            Self(hr >= 0)
        }
    }
    impl Drop for StaComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }
    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmFlush() -> i32;
    }

    fn pick_folder_dialog(owner: HWND) -> Option<PathBuf> {
        let title = to_wide("Select DOS Game Directory to Link as Drive");
        let mut disp = vec![0u16; 260];
        let mut bi = BrowseInfoW {
            hwnd_owner: owner,
            pidl_root: std::ptr::null(),
            psz_display_name: disp.as_mut_ptr(),
            lpsz_title: title.as_ptr(),
            ul_flags: 0x0041,
            lpfn: std::ptr::null(),
            lparam: 0,
            i_image: 0,
        };
        // SAFETY: Valid HWND and initialized stack structs; PIDL freed via CoTaskMemFree when non-null.
        unsafe {
            let pidl = SHBrowseForFolderW(&mut bi);
            if pidl.is_null() {
                return None;
            }
            let mut path_buf = vec![0u16; 1024];
            let ok = SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr());
            CoTaskMemFree(pidl);
            if ok != 0 {
                let len = path_buf.iter().position(|&c| c == 0).unwrap_or(path_buf.len());
                return Some(PathBuf::from(String::from_utf16_lossy(&path_buf[..len])));
            }
            None
        }
    }

    fn pick_zpt_dialog(owner: HWND) -> Option<PathBuf> {
        let mut buf = vec![0u16; 1024];
        let filter: Vec<u16> = "ZPT Archives (*.zpt)\0*.zpt\0All Files (*.*)\0*.*\0\0"
            .encode_utf16()
            .collect();
        let title = to_wide("Mount .ZPT Retro DOS Collection");
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwndOwner: owner,
            hInstance: std::ptr::null_mut(),
            lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: std::ptr::null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(),
            nMaxFile: buf.len() as u32,
            lpstrFileTitle: std::ptr::null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: std::ptr::null(),
            lpstrTitle: title.as_ptr(),
            Flags: 0x0008_1000 | 0x0000_0008,
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: std::ptr::null(),
            lCustData: 0,
            lpfnHook: std::ptr::null(),
            lpTemplateName: std::ptr::null(),
            pvReserved: std::ptr::null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        // SAFETY: Valid OPENFILENAMEW struct with nul-terminated UTF-16 buffers.
        unsafe {
            if GetOpenFileNameW(&mut ofn) != 0 {
                let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
            } else {
                None
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct WINDOWPLACEMENT {
        length: u32,
        flags: u32,
        show_cmd: u32,
        pt_min_position: POINT,
        pt_max_position: POINT,
        rc_normal_position: RECT,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct MONITORINFO {
        cb_size: u32,
        rc_monitor: RECT,
        rc_work: RECT,
        dw_flags: u32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetWindowLongW(hwnd: HWND, n_index: i32) -> i32;
        fn SetWindowLongW(hwnd: HWND, n_index: i32, dw_new_long: i32) -> i32;
        fn GetWindowPlacement(hwnd: HWND, lpwndpl: *mut WINDOWPLACEMENT) -> i32;
        fn SetWindowPlacement(hwnd: HWND, lpwndpl: *const WINDOWPLACEMENT) -> i32;
        fn SetWindowPos(hwnd: HWND, h_after: HWND, x: i32, y: i32, cx: i32, cy: i32, u_flags: u32) -> i32;
        fn MonitorFromWindow(hwnd: HWND, dw_flags: u32) -> *mut std::ffi::c_void;
        fn GetMonitorInfoW(hmonitor: *mut std::ffi::c_void, lpmi: *mut MONITORINFO) -> i32;
        fn SetProcessDPIAware() -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleA(lp_module_name: *const u8) -> isize;
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const std::ffi::c_void;
        fn FreeConsole() -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn DragAcceptFiles(hwnd: HWND, f_accept: i32);
        fn DragQueryFileW(h_drop: *mut std::ffi::c_void, i_file: u32, lpsz_file: *mut u16, cch: u32) -> u32;
        fn DragFinish(h_drop: *mut std::ffi::c_void);
    }

    fn enable_high_dpi_awareness() {
        type SetDpiCtxFn = unsafe extern "system" fn(isize) -> i32;
        // SAFETY: Dynamically resolves SetProcessDpiAwarenessContext in already-linked user32.dll with safe fallback.
        unsafe {
            let u32_mod = GetModuleHandleA(b"user32.dll\0".as_ptr());
            if u32_mod != 0 {
                let p = GetProcAddress(u32_mod, b"SetProcessDpiAwarenessContext\0".as_ptr());
                if !p.is_null() {
                    // SAFETY: Verified non-null stdcall function pointer from user32.dll.
                    let func: SetDpiCtxFn = std::mem::transmute::<*const std::ffi::c_void, SetDpiCtxFn>(p);
                    if func(-4isize) != 0 {
                        return;
                    }
                }
            }
            let _ = SetProcessDPIAware();
        }
    }

    struct AppState {
        mach: HyperDosMachine,
        pool: ParallelPool,
        is_fullscreen: bool,
        saved_style: i32,
        saved_placement: WINDOWPLACEMENT,
        suppress_next_char: bool,
        fs_rgba: Vec<u8>,
        has_rendered_desktop: bool,
    }

    #[inline]
    fn is_fullscreen_graphics(st: &AppState) -> bool {
        st.is_fullscreen
            && st.mach.cfg.fullscreen_hide_chrome
            && matches!(
                st.mach.view,
                HyperViewMode::Graphics | HyperViewMode::VbeDemo | HyperViewMode::Glide3dfxDemo
            )
    }

    thread_local! {
        static APP: RefCell<Option<AppState>> = const { RefCell::new(None) };
    }

    const WM_DESTROY: u32 = 0x0002;
    const WM_PAINT: u32 = 0x000F;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_KEYUP: u32 = 0x0101;
    const WM_CHAR: u32 = 0x0102;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const WM_TIMER: u32 = 0x0113;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WM_DROPFILES: u32 = 0x0233;
    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_POPUP: u32 = 0x8000_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const GWL_STYLE: i32 = -16;
    const SW_SHOW: i32 = 5;
    const VK_RETURN: u32 = 0x0D;
    const VK_F11: u32 = 0x7A;

    fn set_window_fullscreen(hwnd: HWND, enable: bool) {
        let Some((saved_style, saved_placement)) = APP.with(|cell| {
            let Ok(mut b) = cell.try_borrow_mut() else { return None; };
            let st = b.as_mut()?;
            if enable == st.is_fullscreen {
                st.mach.fullscreen_active = enable;
                st.mach.pending_fullscreen_set = None;
                return None;
            }
            Some((st.saved_style, st.saved_placement))
        }) else {
            return;
        };
        // Drop RefMut before Win32 calls that synchronously re-enter wnd_proc.
        unsafe {
            if enable {
                let mut wp = WINDOWPLACEMENT {
                    length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
                    ..WINDOWPLACEMENT::default()
                };
                let got_wp = GetWindowPlacement(hwnd, &mut wp) != 0;
                let style = GetWindowLongW(hwnd, GWL_STYLE);
                let hmon = MonitorFromWindow(hwnd, 2); // MONITOR_DEFAULTTONEAREST
                let mut mi = MONITORINFO {
                    cb_size: std::mem::size_of::<MONITORINFO>() as u32,
                    ..MONITORINFO::default()
                };
                if !hmon.is_null() && GetMonitorInfoW(hmon, &mut mi) != 0 {
                    let borderless = (style & !(WS_OVERLAPPEDWINDOW as i32)) | (WS_POPUP as i32) | (WS_VISIBLE as i32);
                    SetWindowLongW(hwnd, GWL_STYLE, borderless);
                    SetWindowPos(
                        hwnd,
                        std::ptr::null_mut(),
                        mi.rc_monitor.left,
                        mi.rc_monitor.top,
                        mi.rc_monitor.right - mi.rc_monitor.left,
                        mi.rc_monitor.bottom - mi.rc_monitor.top,
                        0x0024 | 0x0200, // SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOOWNERZORDER
                    );
                    APP.with(|cell| {
                        if let Ok(mut b) = cell.try_borrow_mut() {
                            if let Some(st) = b.as_mut() {
                                if got_wp {
                                    st.saved_placement = wp;
                                }
                                st.saved_style = style;
                                st.is_fullscreen = true;
                                st.mach.fullscreen_active = true;
                                st.mach.pending_fullscreen_set = None;
                            }
                        }
                    });
                }
            } else {
                let restore_style = if saved_style != 0 {
                    saved_style
                } else {
                    (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as i32
                };
                SetWindowLongW(hwnd, GWL_STYLE, restore_style);
                if saved_placement.length != 0 {
                    SetWindowPlacement(hwnd, &saved_placement);
                }
                SetWindowPos(
                    hwnd,
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                    0x0027 | 0x0200, // SWP_NOMOVE|SWP_NOSIZE|SWP_NOZORDER|SWP_NOOWNERZORDER|SWP_FRAMECHANGED
                );
                APP.with(|cell| {
                    if let Ok(mut b) = cell.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.is_fullscreen = false;
                            st.mach.fullscreen_active = false;
                            st.mach.pending_fullscreen_set = None;
                        }
                    }
                });
            }
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_TIMER => {
                let mut exit_now = false;
                let mut req_fs: Option<bool> = None;
                APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        st.mach.poll_joypad_tick(&st.pool, 0.016);
                        req_fs = st.mach.pending_fullscreen_set.take();
                        if is_fullscreen_graphics(st) {
                            st.mach.time_s += 0.016;
                            match st.mach.view {
                                HyperViewMode::Glide3dfxDemo => {
                                    st.mach.vid.render_3dfx_voodoo_scene(
                                        &st.pool,
                                        st.mach.time_s,
                                        &st.mach.cfg,
                                        960,
                                        720,
                                    );
                                }
                                HyperViewMode::VbeDemo => {
                                    st.mach.vid.render_vbe_showcase(st.mach.time_s, 1024, 768);
                                }
                                _ => {}
                            }
                        } else {
                            let _ = st.mach.render_dos_desktop(&st.pool, 0.016);
                            st.has_rendered_desktop = true;
                        }
                        exit_now = st.mach.should_exit;
                    }
                });
                if let Some(fs) = req_fs {
                    set_window_fullscreen(hwnd, fs);
                }
                if exit_now {
                    PostQuitMessage(0);
                    return 0;
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_PAINT => {
                let mut ps = std::mem::zeroed::<PAINTSTRUCT>();
                let _hdc = BeginPaint(hwnd, &mut ps);
                let mut rect = RECT { left: 0, top: 0, right: GUI_W as i32, bottom: GUI_H as i32 };
                GetClientRect(hwnd, &mut rect);
                let win_w = (rect.right - rect.left).max(1) as usize;
                let win_h = (rect.bottom - rect.top).max(1) as usize;
                let mut need_dwm_flush = false;
                APP.with(|cell| {
                    if let Ok(mut b) = cell.try_borrow_mut() {
                        if let Some(ref mut st) = *b {
                            let scale = st.mach.cfg.fullscreen_scale.clone();
                            if is_fullscreen_graphics(st) {
                                let (fs_w, fs_h) = st.mach.vid.render_fullscreen_aspect_fit(
                                    win_w,
                                    win_h,
                                    &mut st.fs_rgba,
                                    &st.mach.cfg,
                                    &st.pool,
                                );
                                need_dwm_flush = st.mach.cfg.vsync;
                                blit_rgba_gdi_scaled(hwnd as isize, fs_w, fs_h, &st.fs_rgba, &scale);
                            } else {
                                let px = if st.has_rendered_desktop {
                                    st.mach.rgba.as_slice()
                                } else {
                                    st.has_rendered_desktop = true;
                                    st.mach.render_dos_desktop(&st.pool, 0.0)
                                };
                                blit_rgba_gdi_scaled(hwnd as isize, GUI_W, GUI_H, px, &scale);
                            }
                        }
                    }
                });
                EndPaint(hwnd, &ps);
                // Perform DwmFlush outside BeginPaint/EndPaint so the paint DC is never stalled.
                if need_dwm_flush {
                    let _ = DwmFlush();
                }
                0
            }
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                let vk = (wparam & 0xFFFF) as u32;
                let is_repeat = (lparam & (1 << 30)) != 0;
                let is_alt = (lparam & (1 << 29)) != 0;
                if (vk == VK_F11 && !is_repeat) || (msg == WM_SYSKEYDOWN && vk == VK_RETURN && is_alt && !is_repeat) {
                    let next = APP.with(|cell| {
                        cell.try_borrow_mut().ok().and_then(|mut b| {
                            let st = b.as_mut()?;
                            Some(!st.is_fullscreen)
                        })
                    });
                    if let Some(n) = next {
                        set_window_fullscreen(hwnd, n);
                    }
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                    return 0;
                }
                let mut exit_now = false;
                APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        if st.mach.on_key_event(vk, true, &st.pool) {
                            st.suppress_next_char = true;
                        }
                        exit_now = st.mach.should_exit;
                    }
                });
                if exit_now {
                    PostQuitMessage(0);
                    return 0;
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                if msg == WM_SYSKEYDOWN {
                    DefWindowProcW(hwnd, msg, wparam, lparam)
                } else {
                    0
                }
            }
            WM_KEYUP => {
                let vk = (wparam & 0xFFFF) as u32;
                APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        let _ = st.mach.on_key_event(vk, false, &st.pool);
                    }
                });
                0
            }
            WM_CHAR => {
                let mut suppressed = false;
                APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        if st.suppress_next_char {
                            st.suppress_next_char = false;
                            suppressed = true;
                        }
                    }
                });
                if suppressed {
                    return 0;
                }
                if let Some(ch) = char::from_u32((wparam & 0xFFFF) as u32) {
                    APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.mach.on_char(ch, &st.pool);
                            if st.mach.should_exit {
                                PostQuitMessage(0);
                            }
                        }
                    });
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wparam >> 16) as u16 as i16) as i32;
                APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        st.mach.on_wheel(delta);
                    }
                });
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_DROPFILES => {
                let hdrop = wparam as *mut std::ffi::c_void;
                let count = DragQueryFileW(hdrop, 0xFFFF_FFFF, std::ptr::null_mut(), 0);
                if count > 0 {
                    let mut buf = vec![0u16; 1024];
                    let len = DragQueryFileW(hdrop, 0, buf.as_mut_ptr(), buf.len() as u32) as usize;
                    if len > 0 {
                        let p = PathBuf::from(String::from_utf16_lossy(&buf[..len]));
                        APP.with(|cell| {
                            if let Some(ref mut st) = *cell.borrow_mut() {
                                let _ = st.mach.handle_dropped_path(&p, &st.pool);
                                if p.is_dir() {
                                    let drv = st.mach.vfs.cur_drive;
                                    st.mach.remember_mount_dir(drv, &p);
                                }
                            }
                        });
                    }
                }
                DragFinish(hdrop);
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_LBUTTONDOWN => {
                let cx = (lparam & 0xFFFF) as i16 as i32;
                let cy = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                let mut r = RECT::default();
                GetClientRect(hwnd, &mut r);
                let win_w = (r.right - r.left).max(1);
                let win_h = (r.bottom - r.top).max(1);
                let mut scale_mode = String::from("aspect");
                let mut skip_toolbar = false;
                APP.with(|cell| {
                    if let Some(ref st) = *cell.borrow() {
                        scale_mode = st.mach.cfg.fullscreen_scale.clone();
                        skip_toolbar = is_fullscreen_graphics(st);
                    }
                });
                let act = if skip_toolbar {
                    None
                } else {
                    hit_test_toolbar(cx, cy, win_w, win_h, &scale_mode)
                };
                if let Some(a) = act {
                    if a == ACT_MOUNT_DIR {
                        if let Some(dir) = pick_folder_dialog(hwnd) {
                            APP.with(|cell| {
                                if let Some(ref mut st) = *cell.borrow_mut() {
                                    let _ = st.mach.mount_host_directory(None, &dir);
                                    let drv = st.mach.vfs.cur_drive;
                                    st.mach.remember_mount_dir(drv, &dir);
                                }
                            });
                        }
                    } else if a == ACT_MOUNT_ZPT {
                        if let Some(zpt) = pick_zpt_dialog(hwnd) {
                            APP.with(|cell| {
                                if let Some(ref mut st) = *cell.borrow_mut() {
                                    let _ = st.mach.mount_zpt_file(None, &zpt);
                                }
                            });
                        }
                    } else if a == ACT_FULLSCREEN {
                        let next = APP.with(|cell| {
                            cell.try_borrow().ok().and_then(|b| b.as_ref().map(|st| !st.is_fullscreen))
                        });
                        if let Some(n) = next {
                            set_window_fullscreen(hwnd, n);
                        }
                    } else {
                        APP.with(|cell| {
                            if let Ok(mut b) = cell.try_borrow_mut() {
                                if let Some(ref mut st) = *b {
                                    st.mach.handle_toolbar_action(a, &st.pool);
                                    st.has_rendered_desktop = false;
                                }
                            }
                        });
                    }
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                } else if let Some((sx, sy)) = map_client_to_canvas(cx, cy, win_w, win_h, &scale_mode) {
                    let pending_fs = APP.with(|cell| {
                        cell.try_borrow_mut().ok().and_then(|mut b| {
                            let st = b.as_mut()?;
                            st.mach.on_canvas_click(sx, sy, &st.pool);
                            st.has_rendered_desktop = false;
                            st.mach.pending_fullscreen_set.take()
                        })
                    });
                    if let Some(fs) = pending_fs {
                        set_window_fullscreen(hwnd, fs);
                    }
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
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

    pub fn run_window(mut mach: HyperDosMachine, pool: ParallelPool, keep_console: bool) -> i32 {
        enable_high_dpi_awareness();
        let _com_guard = StaComGuard::init();
        if !keep_console {
            // SAFETY: Detaches auto-allocated console when running GUI directly from Start Menu/Desktop.
            unsafe { let _ = FreeConsole(); }
        }
        mach.cpu.interactive_mode = true;
        let start_fs = mach.cfg.fullscreen;
        APP.with(|c| {
            *c.borrow_mut() = Some(AppState {
                mach,
                pool,
                is_fullscreen: false,
                saved_style: (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as i32,
                saved_placement: WINDOWPLACEMENT::default(),
                suppress_next_char: false,
                fs_rgba: Vec::new(),
                has_rendered_desktop: false,
            });
        });
        let class_name = to_wide("HyperDos4MainWnd");
        let title = to_wide("HyperDOS 4.10+ Workstation (F11 Fullscreen | Live Joypad | 8086..Pentium III + 3dfx)");
        // SAFETY: Standard Win32 window class registration, creation, and message loop on main thread.
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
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
                lpszClassName: class_name.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                80,
                50,
                (GUI_W as i32) + 16,
                (GUI_H as i32) + 40,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            );
            if hwnd.is_null() {
                return 1;
            }
            ShowWindow(hwnd, SW_SHOW);
            DragAcceptFiles(hwnd, 1);
            if start_fs {
                set_window_fullscreen(hwnd, true);
            }
            SetTimer(hwnd, 1, 16, std::ptr::null());
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            APP.with(|c| *c.borrow_mut() = None);
            0
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut cfg_path: Option<PathBuf> = None;
    let mut mounts: Vec<(Option<char>, PathBuf)> = Vec::new();
    let mut zpts: Vec<(Option<char>, PathBuf)> = Vec::new();
    let mut cmds: Vec<String> = Vec::new();
    let mut launch_paths: Vec<PathBuf> = Vec::new();
    let mut smoke = false;
    let mut beast_setup = false;
    let mut stage_beast_crt = false;
    let mut vpc_list = false;
    let mut exodos_audit: Option<PathBuf> = None;
    let mut keep_console = false;
    let mut snap: Option<String> = None;
    let mut snap_3dfx: Option<String> = None;
    let mut snap_crt: Option<String> = None;
    let mut snap_fs: Option<(String, usize, usize)> = None;
    let mut force_fs: Option<bool> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--cfg" if i + 1 < args.len() => {
                i += 1;
                cfg_path = Some(PathBuf::from(&args[i]));
            }
            "--fullscreen" => force_fs = Some(true),
            "--windowed" => force_fs = Some(false),
            "--keep-console" => keep_console = true,
            "--mount" if i + 1 < args.len() => {
                i += 1;
                let v = &args[i];
                if let Some((d, p)) = v.split_once('=') {
                    let ch = d.trim().chars().next().map(|c| c.to_ascii_uppercase());
                    mounts.push((ch, PathBuf::from(p)));
                } else {
                    mounts.push((None, PathBuf::from(v)));
                }
            }
            "--zpt" if i + 1 < args.len() => {
                i += 1;
                let v = &args[i];
                if let Some((d, p)) = v.split_once('=') {
                    let ch = d.trim().chars().next().map(|c| c.to_ascii_uppercase());
                    zpts.push((ch, PathBuf::from(p)));
                } else {
                    zpts.push((None, PathBuf::from(v)));
                }
            }
            "--cmd" if i + 1 < args.len() => {
                i += 1;
                cmds.push(args[i].clone());
            }
            "--smoke" => smoke = true,
            "--beast-setup" => beast_setup = true,
            "--stage-beast-crt" => stage_beast_crt = true,
            "--vpc-list" => vpc_list = true,
            "--exodos-audit" if i + 1 < args.len() => {
                i += 1;
                exodos_audit = Some(PathBuf::from(&args[i]));
            }
            "--snapshot" if i + 1 < args.len() => {
                i += 1;
                snap = Some(args[i].clone());
            }
            "--3dfx-snapshot" if i + 1 < args.len() => {
                i += 1;
                snap_3dfx = Some(args[i].clone());
            }
            "--crt-snapshot" if i + 1 < args.len() => {
                i += 1;
                snap_crt = Some(args[i].clone());
            }
            "--fullscreen-snapshot" if i + 1 < args.len() => {
                i += 1;
                let path = args[i].clone();
                let w = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()).map(|v| { i += 1; v }).unwrap_or(1920);
                let h = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()).map(|v| { i += 1; v }).unwrap_or(1080);
                snap_fs = Some((path, w.clamp(320, 3840), h.clamp(200, 2160)));
            }
            other if !other.starts_with('-') => {
                launch_paths.push(PathBuf::from(other));
            }
            _ => {}
        }
        i += 1;
    }

    let pool = ParallelPool::new(None);
    let mut mach = HyperDosMachine::new(cfg_path);
    if let Some(fs) = force_fs {
        mach.cfg.fullscreen = fs;
        mach.fullscreen_active = fs;
    }
    for (d, p) in mounts {
        let _ = mach.mount_host_directory(d, &p);
    }
    for (d, p) in zpts {
        let _ = mach.mount_zpt_file(d, &p);
    }
    for p in launch_paths {
        let _ = mach.handle_dropped_path(&p, &pool);
    }
    for c in cmds {
        for seg in c.split(';') {
            let out = mach.exec_command(seg, Some(&pool));
            if !out.is_empty() {
                println!("{}", out);
            }
        }
    }

    if let Some(ref path) = snap {
        let px = mach.render_dos_desktop(&pool, 0.0);
        if let Err(e) = write_bmp_rgba(path, GUI_W, GUI_H, px, true) {
            eprintln!("snapshot error: {}", e);
            return ExitCode::from(1);
        }
        println!("HYPERDOS_SNAPSHOT|ok=true|path={}", path);
    }

    if let Some(ref path) = snap_3dfx {
        let out = mach.exec_command("3DFX", Some(&pool));
        println!("{}", out);
        let px = mach.render_dos_desktop(&pool, 0.12);
        if let Err(e) = write_bmp_rgba(path, GUI_W, GUI_H, px, true) {
            eprintln!("3dfx snapshot error: {}", e);
            return ExitCode::from(1);
        }
        println!("HYPERDOS_3DFX_SNAPSHOT|ok=true|path={}", path);
    }

    if let Some(ref path) = snap_crt {
        if matches!(mach.view, stackc_dos::dos_shell_gui::HyperViewMode::Prompt) {
            let _ = mach.exec_command("CRT DEMO mode13h", Some(&pool));
        }
        let px = mach.render_dos_desktop(&pool, 0.18);
        if let Err(e) = write_bmp_rgba(path, GUI_W, GUI_H, px, true) {
            eprintln!("crt snapshot error: {}", e);
            return ExitCode::from(1);
        }
        println!("HYPERDOS_CRT_SNAPSHOT|ok=true|path={}", path);
    }

    if let Some((ref path, mon_w, mon_h)) = snap_fs {
        if matches!(mach.view, HyperViewMode::Prompt) {
            let _ = mach.exec_command("3DFX", Some(&pool));
        }
        match mach.view {
            HyperViewMode::Glide3dfxDemo => {
                mach.vid.render_3dfx_voodoo_scene(&pool, 0.12, &mach.cfg, 960, 720);
            }
            HyperViewMode::VbeDemo => {
                mach.vid.render_vbe_showcase(0.12, 1024, 768);
            }
            _ => {}
        }
        let mut fs_rgba = Vec::new();
        let (fs_w, fs_h) = mach.vid.render_fullscreen_aspect_fit(mon_w, mon_h, &mut fs_rgba, &mach.cfg, &pool);
        let (vx, vy, vw, vh) = compute_viewport_rect(mon_w as i32, mon_h as i32, fs_w, fs_h, &mach.cfg.fullscreen_scale);
        let mut mon_frame = vec![0u8; mon_w * mon_h * 4];
        for p in mon_frame.chunks_exact_mut(4) {
            p[3] = 255;
        }
        let copy_w = (vw as usize).min(fs_w);
        let copy_h = (vh as usize).min(fs_h);
        let ox = vx.max(0) as usize;
        let oy = vy.max(0) as usize;
        for r in 0..copy_h {
            if oy + r < mon_h && ox + copy_w <= mon_w {
                let dst_off = ((oy + r) * mon_w + ox) * 4;
                let src_off = r * fs_w * 4;
                mon_frame[dst_off..dst_off + copy_w * 4].copy_from_slice(&fs_rgba[src_off..src_off + copy_w * 4]);
            }
        }
        if let Err(e) = write_bmp_rgba(path, mon_w, mon_h, &mon_frame, true) {
            eprintln!("fullscreen snapshot error: {}", e);
            return ExitCode::from(1);
        }
        println!(
            "HYPERDOS_FS_SNAPSHOT|ok=true|win={}x{}|viewport={}x{}|pos=({},{})|path={}",
            mon_w, mon_h, fs_w, fs_h, ox, oy, path
        );
    }

    if beast_setup {
        match install_beast_engine_windows() {
            Ok(p) => {
                println!("HYPERDOS_BEAST_SETUP|ok=true|path={}", p.display());
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("HYPERDOS_BEAST_SETUP|ok=false|err={}", e);
                return ExitCode::from(1);
            }
        }
    }

    if vpc_list {
        for (idx, a) in all_vpc_archetypes().iter().enumerate() {
            println!(
                "VPC|{}|{}|{}|{}|{}|midi={}|crt={}",
                idx + 1, a.id, a.era_years, a.machine, a.cputype, a.midi_device, a.crt_preset
            );
        }
        return ExitCode::SUCCESS;
    }

    if let Some(ref adir) = exodos_audit {
        println!("{}", audit_exodos_collection(adir, false));
        return ExitCode::SUCCESS;
    }

    if stage_beast_crt {
        if let Some(rt) = find_beast_runtime(&mach.cfg) {
            let sess = user_appdata_root().join("session");
            match stage_hyperdos_glsl_for_runtime(&rt, &sess, &mach.cfg, &mach.cfg.machine) {
                Ok(sh) => {
                    println!("HYPERDOS_STAGE_GLSL|ok=true|shader={}", sh.as_deref().unwrap_or("none"));
                }
                Err(e) => {
                    eprintln!("HYPERDOS_STAGE_GLSL|ok=false|err={}", e);
                    return ExitCode::from(1);
                }
            }
        } else {
            eprintln!("HYPERDOS_STAGE_GLSL|ok=false|err=no_beast_runtime");
            return ExitCode::from(1);
        }
    }

    if smoke || snap.is_some() || snap_3dfx.is_some() || snap_crt.is_some() || snap_fs.is_some() || stage_beast_crt {
        let r1 = mach.exec_command("VER", Some(&pool));
        let r2 = mach.exec_command("HELLO", Some(&pool));
        let brt = find_beast_runtime(&mach.cfg)
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "auto_on_demand".to_string());
        println!("HYPERDOS_SMOKE|ok=true|beast={}|ver={}|hello={}", brt, r1, r2);
        return ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    {
        let code = win32_gui::run_window(mach, pool, keep_console);
        return ExitCode::from(code as u8);
    }
    #[cfg(not(windows))]
    {
        ExitCode::SUCCESS
    }
}
