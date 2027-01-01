//! HyperDOS `.ZPT` Studio (`zpt_studio.exe`): Portable 64-bit Win32 GUI Archiver
//!
//! Graphical tool for packing retro DOS game folders into deduplicated, SHA-256 sealed
//! `.zpt` ("Zip-Poly-Trit") collections and inspecting, verifying, unpacking, or launching
//! existing `.zpt` archives in HyperDOS 4+.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use stackc_dos::dos_zpt_gui::{
    zpt_map_client_to_canvas, ZptHostAction, ZptStudioApp, ZptStudioTab, ZPT_GUI_H, ZPT_GUI_W,
};
use stackc::hyperfocal::write_bmp_rgba;

fn launch_sibling_hyperdos(zpt_path: &Path) -> Result<String, String> {
    let exe_candidate = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("hyperdos4.exe")))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("hyperdos4.exe"));
    let mut cmd = Command::new(&exe_candidate);
    if !zpt_path.as_os_str().is_empty() && zpt_path.exists() {
        cmd.arg("--zpt").arg(format!("D={}", zpt_path.display()));
    }
    cmd.spawn()
        .map(|_| format!("Launched {}!", exe_candidate.display()))
        .map_err(|e| format!("Failed to launch {}: {}", exe_candidate.display(), e))
}

#[cfg(windows)]
mod win32_zpt {
    use super::*;
    use std::cell::RefCell;
    use stackc::ide_win32::{
        to_wide, BeginPaint, CreateWindowExW, DefWindowProcW, DispatchMessageW, EndPaint,
        GetClientRect, GetMessageW, GetModuleHandleW, GetOpenFileNameW, GetSaveFileNameW,
        InvalidateRect, LoadCursorW, PostQuitMessage, RegisterClassExW, ShowWindow,
        TranslateMessage, HWND, IDC_ARROW, LPARAM, LRESULT, MSG, OPENFILENAMEW, PAINTSTRUCT, POINT,
        RECT, WNDCLASSEXW, WPARAM,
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

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(lpbi: *mut BrowseInfoW) -> *mut std::ffi::c_void;
        fn SHGetPathFromIDListW(pidl: *const std::ffi::c_void, psz_path: *mut u16) -> i32;
        fn DragAcceptFiles(hwnd: HWND, f_accept: i32);
        fn DragQueryFileW(h_drop: *mut std::ffi::c_void, i_file: u32, lpsz_file: *mut u16, cch: u32) -> u32;
        fn DragFinish(h_drop: *mut std::ffi::c_void);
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

    fn zpt_enable_dpi_awareness() {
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

    fn pick_zpt_folder(owner: HWND, caption: &str) -> Option<PathBuf> {
        let title = to_wide(caption);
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
        // SAFETY: Valid HWND and initialized stack BrowseInfoW; PIDL freed cleanly via CoTaskMemFree.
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

    fn pick_zpt_file(owner: HWND, save_mode: bool, caption: &str) -> Option<PathBuf> {
        let mut buf = vec![0u16; 1024];
        let filter: Vec<u16> = "ZPT Archives (*.zpt)\0*.zpt\0All Files (*.*)\0*.*\0\0"
            .encode_utf16()
            .collect();
        let def_ext = to_wide("zpt");
        let title = to_wide(caption);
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
            Flags: if save_mode { 0x0000_080A } else { 0x0008_1008 },
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: def_ext.as_ptr(),
            lCustData: 0,
            lpfnHook: std::ptr::null(),
            lpTemplateName: std::ptr::null(),
            pvReserved: std::ptr::null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        // SAFETY: Valid OPENFILENAMEW struct with nul-terminated UTF-16 buffers.
        unsafe {
            let ok = if save_mode { GetSaveFileNameW(&mut ofn) } else { GetOpenFileNameW(&mut ofn) };
            if ok != 0 {
                let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
            } else {
                None
            }
        }
    }

    struct ZptWinState {
        app: ZptStudioApp,
        is_fullscreen: bool,
        saved_style: i32,
        saved_placement: WINDOWPLACEMENT,
        suppress_next_char: bool,
    }

    thread_local! {
        static ZPT_WIN: RefCell<Option<ZptWinState>> = const { RefCell::new(None) };
    }

    const WM_DESTROY: u32 = 0x0002;
    const WM_PAINT: u32 = 0x000F;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_SYSKEYDOWN: u32 = 0x0104;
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

    fn toggle_zpt_fullscreen(hwnd: HWND, enable: bool) {
        let Some((cur_fs, saved_style, saved_placement)) = ZPT_WIN.with(|cell| {
            let Ok(mut b) = cell.try_borrow_mut() else { return None; };
            let st = b.as_mut()?;
            if enable == st.is_fullscreen {
                st.app.fullscreen_active = enable;
                return None;
            }
            Some((st.is_fullscreen, st.saved_style, st.saved_placement))
        }) else {
            return;
        };
        let _ = cur_fs;
        // Drop RefMut before Win32 calls that synchronously re-enter zpt_wnd_proc.
        unsafe {
            if enable {
                let mut wp = WINDOWPLACEMENT {
                    length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
                    ..WINDOWPLACEMENT::default()
                };
                let got_wp = GetWindowPlacement(hwnd, &mut wp) != 0;
                let style = GetWindowLongW(hwnd, GWL_STYLE);
                let hmon = MonitorFromWindow(hwnd, 2);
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
                        0x0224,
                    );
                    ZPT_WIN.with(|cell| {
                        if let Ok(mut b) = cell.try_borrow_mut() {
                            if let Some(st) = b.as_mut() {
                                if got_wp {
                                    st.saved_placement = wp;
                                }
                                st.saved_style = style;
                                st.is_fullscreen = true;
                                st.app.fullscreen_active = true;
                            }
                        }
                    });
                }
            } else {
                let restore = if saved_style != 0 { saved_style } else { (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as i32 };
                SetWindowLongW(hwnd, GWL_STYLE, restore);
                if saved_placement.length != 0 {
                    SetWindowPlacement(hwnd, &saved_placement);
                }
                SetWindowPos(hwnd, std::ptr::null_mut(), 0, 0, 0, 0, 0x0227);
                ZPT_WIN.with(|cell| {
                    if let Ok(mut b) = cell.try_borrow_mut() {
                        if let Some(st) = b.as_mut() {
                            st.is_fullscreen = false;
                            st.app.fullscreen_active = false;
                        }
                    }
                });
            }
        }
    }

    unsafe extern "system" fn zpt_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_PAINT => {
                let mut ps = std::mem::zeroed::<PAINTSTRUCT>();
                let _hdc = BeginPaint(hwnd, &mut ps);
                ZPT_WIN.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        let px = st.app.render_zpt_studio();
                        blit_rgba_gdi_scaled(hwnd as isize, ZPT_GUI_W, ZPT_GUI_H, px, "aspect");
                    }
                });
                EndPaint(hwnd, &ps);
                0
            }
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                let vk = (wparam & 0xFFFF) as u32;
                let is_repeat = (lparam & (1 << 30)) != 0;
                let is_alt = (lparam & (1 << 29)) != 0;
                if (vk == VK_F11 && !is_repeat) || (msg == WM_SYSKEYDOWN && vk == VK_RETURN && is_alt && !is_repeat) {
                    let next = ZPT_WIN.with(|cell| {
                        cell.try_borrow_mut().ok().and_then(|mut b| {
                            let st = b.as_mut()?;
                            Some(!st.is_fullscreen)
                        })
                    });
                    if let Some(n) = next {
                        toggle_zpt_fullscreen(hwnd, n);
                    }
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                    return 0;
                }
                if msg == WM_SYSKEYDOWN {
                    DefWindowProcW(hwnd, msg, wparam, lparam)
                } else {
                    0
                }
            }
            WM_CHAR => {
                let mut suppressed = false;
                ZPT_WIN.with(|cell| {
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
                    ZPT_WIN.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.app.zpt_char_input(ch);
                        }
                    });
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wparam >> 16) as u16 as i16) as i32;
                ZPT_WIN.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        st.app.zpt_scroll_wheel(delta);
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
                        ZPT_WIN.with(|cell| {
                            if let Some(ref mut st) = *cell.borrow_mut() {
                                st.app.zpt_handle_drop(&p);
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
                let mut host_act: Option<ZptHostAction> = None;
                if let Some((sx, sy)) = zpt_map_client_to_canvas(cx, cy, (r.right - r.left).max(1), (r.bottom - r.top).max(1), "aspect") {
                    ZPT_WIN.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            host_act = st.app.zpt_click_canvas(sx, sy);
                        }
                    });
                }
                if let Some(act) = host_act {
                    match act {
                        ZptHostAction::BrowseSrcDir => {
                            if let Some(dir) = pick_zpt_folder(hwnd, "Select DOS Game Folder to Pack into .ZPT") {
                                ZPT_WIN.with(|cell| {
                                    if let Some(ref mut st) = *cell.borrow_mut() {
                                        st.app.set_pack_source_dir(&dir);
                                    }
                                });
                            }
                        }
                        ZptHostAction::SaveOutZpt => {
                            if let Some(out) = pick_zpt_file(hwnd, true, "Save Packed .ZPT Collection As") {
                                ZPT_WIN.with(|cell| {
                                    if let Some(ref mut st) = *cell.borrow_mut() {
                                        st.app.out_zpt = out.display().to_string();
                                        st.app.status_line = format!("Output archive set: {}", out.display());
                                        st.app.status_is_err = false;
                                    }
                                });
                            }
                        }
                        ZptHostAction::OpenInZpt => {
                            if let Some(in_f) = pick_zpt_file(hwnd, false, "Open .ZPT Retro Archive") {
                                ZPT_WIN.with(|cell| {
                                    if let Some(ref mut st) = *cell.borrow_mut() {
                                        st.app.set_unpack_archive(&in_f);
                                    }
                                });
                            }
                        }
                        ZptHostAction::BrowseExtractDir => {
                            if let Some(dir) = pick_zpt_folder(hwnd, "Select Destination Folder to Unpack .ZPT Files") {
                                ZPT_WIN.with(|cell| {
                                    if let Some(ref mut st) = *cell.borrow_mut() {
                                        st.app.extract_dir = dir.display().to_string();
                                        st.app.status_line = format!("Extract folder set: {}", dir.display());
                                        st.app.status_is_err = false;
                                    }
                                });
                            }
                        }
                        ZptHostAction::LaunchHyperDos(zpt_p) => {
                            let res = launch_sibling_hyperdos(&zpt_p);
                            ZPT_WIN.with(|cell| {
                                if let Some(ref mut st) = *cell.borrow_mut() {
                                    match res {
                                        Ok(msg) => {
                                            st.app.status_line = msg;
                                            st.app.status_is_err = false;
                                        }
                                        Err(err) => {
                                            st.app.status_line = err;
                                            st.app.status_is_err = true;
                                        }
                                    }
                                }
                            });
                        }
                        ZptHostAction::ToggleFullscreen => {
                            let next = ZPT_WIN.with(|cell| {
                                cell.try_borrow().ok().and_then(|b| b.as_ref().map(|st| !st.is_fullscreen))
                            });
                            if let Some(n) = next {
                                toggle_zpt_fullscreen(hwnd, n);
                            }
                        }
                    }
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn run_zpt_window(app: ZptStudioApp, start_fs: bool, keep_console: bool) -> i32 {
        zpt_enable_dpi_awareness();
        let _com_guard = StaComGuard::init();
        if !keep_console {
            // SAFETY: Detaches auto-created console when launched interactively from Start Menu/Desktop.
            unsafe { let _ = FreeConsole(); }
        }
        ZPT_WIN.with(|c| {
            *c.borrow_mut() = Some(ZptWinState {
                app,
                is_fullscreen: false,
                saved_style: (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as i32,
                saved_placement: WINDOWPLACEMENT::default(),
                suppress_next_char: false,
            });
        });
        let class_name = to_wide("HyperDosZptStudioWnd");
        let title = to_wide("HyperDOS .ZPT Studio - Retro DOS Collection Packer & Unpacker");
        // SAFETY: Standard Win32 window registration, creation, and UI message loop on main thread.
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x0003,
                lpfnWndProc: zpt_wnd_proc,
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
                110,
                70,
                (ZPT_GUI_W as i32) + 16,
                (ZPT_GUI_H as i32) + 40,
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
                toggle_zpt_fullscreen(hwnd, true);
            }
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            ZPT_WIN.with(|c| *c.borrow_mut() = None);
            0
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut app = ZptStudioApp::new();
    let mut run_pack = false;
    let mut run_verify = false;
    let mut run_unpack = false;
    let mut smoke = false;
    let mut fullscreen = false;
    let mut keep_console = false;
    let mut snap: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--pack-src" if i + 1 < args.len() => {
                i += 1;
                app.set_pack_source_dir(Path::new(&args[i]));
            }
            "--pack-out" if i + 1 < args.len() => {
                i += 1;
                app.out_zpt = args[i].clone();
            }
            "--title" if i + 1 < args.len() => {
                i += 1;
                app.meta.title = args[i].clone();
            }
            "--open" if i + 1 < args.len() => {
                i += 1;
                app.set_unpack_archive(Path::new(&args[i]));
            }
            "--extract-to" if i + 1 < args.len() => {
                i += 1;
                app.extract_dir = args[i].clone();
            }
            "--tab" if i + 1 < args.len() => {
                i += 1;
                app.tab = if args[i].eq_ignore_ascii_case("unpack") {
                    ZptStudioTab::Unpack
                } else {
                    ZptStudioTab::Pack
                };
            }
            "--run-pack" => run_pack = true,
            "--run-verify" => run_verify = true,
            "--run-unpack" => run_unpack = true,
            "--smoke" => smoke = true,
            "--fullscreen" => fullscreen = true,
            "--keep-console" => keep_console = true,
            "--snapshot" if i + 1 < args.len() => {
                i += 1;
                snap = Some(args[i].clone());
            }
            other if !other.starts_with('-') => {
                app.zpt_handle_drop(Path::new(other));
            }
            _ => {}
        }
        i += 1;
    }

    if run_pack {
        if let Err(e) = app.zpt_run_pack() {
            eprintln!("ZPT_STUDIO_PACK_ERR|{}", e);
            return ExitCode::from(1);
        }
    }
    if run_verify {
        if let Err(e) = app.zpt_run_verify() {
            eprintln!("ZPT_STUDIO_VERIFY_ERR|{}", e);
            return ExitCode::from(1);
        }
    }
    if run_unpack {
        if let Err(e) = app.zpt_run_unpack() {
            eprintln!("ZPT_STUDIO_UNPACK_ERR|{}", e);
            return ExitCode::from(1);
        }
    }

    if let Some(ref bmp) = snap {
        let px = app.render_zpt_studio();
        if let Err(e) = write_bmp_rgba(bmp, ZPT_GUI_W, ZPT_GUI_H, px, true) {
            eprintln!("ZPT_STUDIO_SNAP_ERR|{}", e);
            return ExitCode::from(1);
        }
        println!("ZPT_STUDIO_SNAPSHOT|ok=true|path={}", bmp);
    }

    if smoke || snap.is_some() {
        let px = app.render_zpt_studio();
        println!(
            "ZPT_STUDIO_SMOKE|ok=true|bytes={}|tab={:?}|status={}",
            px.len(),
            app.tab,
            app.status_line
        );
        return ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    {
        let code = win32_zpt::run_zpt_window(app, fullscreen, keep_console);
        return ExitCode::from(code as u8);
    }
    #[cfg(not(windows))]
    {
        ExitCode::SUCCESS
    }
}
