//! Shared Native Win32 System Tray FFI, DIB-to-HICON Creation, and Tray State Helpers.
//! Pure Rust `std` + Win32 FFI (`user32`, `gdi32`, `shell32`, `kernel32`). Zero internal dependencies.

use std::fs;
use std::path::Path;

#[cfg(windows)]
#[allow(clashing_extern_declarations)]
pub mod ffi {
    use std::ffi::c_void;

    pub type HWND = *mut c_void;
    pub type HICON = *mut c_void;
    pub type HINSTANCE = *mut c_void;
    pub type HMENU = *mut c_void;
    pub type HBITMAP = *mut c_void;
    pub type HBRUSH = *mut c_void;
    pub type LRESULT = isize;
    pub type WPARAM = usize;
    pub type LPARAM = isize;

    pub const WM_CLOSE: u32 = 0x0010;
    pub const WM_DESTROY: u32 = 0x0002;
    pub const WM_COMMAND: u32 = 0x0111;
    pub const WM_TIMER: u32 = 0x0113;
    pub const WM_LBUTTONUP: u32 = 0x0202;
    pub const WM_LBUTTONDBLCLK: u32 = 0x0203;
    pub const WM_RBUTTONUP: u32 = 0x0205;
    pub const WM_APP: u32 = 0x8000;

    pub const NIM_ADD: u32 = 0x0000_0000;
    pub const NIM_MODIFY: u32 = 0x0000_0001;
    pub const NIM_DELETE: u32 = 0x0000_0002;
    pub const NIF_MESSAGE: u32 = 0x0000_0001;
    pub const NIF_ICON: u32 = 0x0000_0002;
    pub const NIF_TIP: u32 = 0x0000_0004;
    pub const NIF_INFO: u32 = 0x0000_0010;
    pub const NIIF_INFO: u32 = 0x0000_0001;

    pub const MF_STRING: u32 = 0x0000;
    pub const MF_SEPARATOR: u32 = 0x0800;
    pub const TPM_RIGHTBUTTON: u32 = 0x0002;
    pub const TPM_BOTTOMALIGN: u32 = 0x0020;
    pub const MB_OK: u32 = 0x0000;
    pub const MB_ICONINFORMATION: u32 = 0x0040;
    pub const SW_HIDE: i32 = 0;
    pub const SW_SHOWNORMAL: i32 = 1;
    pub const SW_RESTORE: i32 = 9;
    pub const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    pub const DIB_RGB_COLORS: u32 = 0;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Point {
        pub x: i32,
        pub y: i32,
    }

    #[repr(C)]
    pub struct Msg {
        pub hwnd: HWND,
        pub message: u32,
        pub w_param: WPARAM,
        pub l_param: LPARAM,
        pub time: u32,
        pub pt: Point,
        pub l_private: u32,
    }

    #[repr(C)]
    pub struct WndClassW {
        pub style: u32,
        pub lpfn_wnd_proc: Option<unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT>,
        pub cb_cls_extra: i32,
        pub cb_wnd_extra: i32,
        pub h_instance: HINSTANCE,
        pub h_icon: HICON,
        pub h_cursor: HICON,
        pub hbr_background: HBRUSH,
        pub lpsz_menu_name: *const u16,
        pub lpsz_class_name: *const u16,
    }

    #[repr(C)]
    pub struct NotifyIconDataW {
        pub cb_size: u32,
        pub hwnd: HWND,
        pub uid: u32,
        pub u_flags: u32,
        pub u_callback_message: u32,
        pub h_icon: HICON,
        pub sz_tip: [u16; 128],
        pub dw_state: u32,
        pub dw_state_mask: u32,
        pub sz_info: [u16; 256],
        pub u_timeout_or_version: u32,
        pub sz_info_title: [u16; 64],
        pub dw_info_flags: u32,
        pub guid_item: [u8; 16],
        pub h_balloon_icon: HICON,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct BitmapInfoHeader {
        pub bi_size: u32,
        pub bi_width: i32,
        pub bi_height: i32,
        pub bi_planes: u16,
        pub bi_bit_count: u16,
        pub bi_compression: u32,
        pub bi_size_image: u32,
        pub bi_x_pels_per_meter: i32,
        pub bi_y_pels_per_meter: i32,
        pub bi_clr_used: u32,
        pub bi_clr_important: u32,
    }

    #[repr(C)]
    pub struct IconInfo {
        pub f_icon: i32,
        pub x_hotspot: u32,
        pub y_hotspot: u32,
        pub hbm_mask: HBITMAP,
        pub hbm_color: HBITMAP,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetModuleHandleW(lpModuleName: *const u16) -> HINSTANCE;
    }

    #[link(name = "user32")]
    extern "system" {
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
            hWndParent: HWND,
            hMenu: HMENU,
            hInstance: HINSTANCE,
            lpParam: *mut c_void,
        ) -> HWND;
        pub fn DestroyWindow(hWnd: HWND) -> i32;
        pub fn PostMessageW(hWnd: HWND, msg: u32, wParam: WPARAM, lParam: LPARAM) -> i32;
        pub fn DefWindowProcW(hWnd: HWND, msg: u32, wParam: WPARAM, lParam: LPARAM) -> LRESULT;
        pub fn GetMessageW(lpMsg: *mut Msg, hWnd: HWND, wMsgFilterMin: u32, wMsgFilterMax: u32) -> i32;
        pub fn TranslateMessage(lpMsg: *const Msg) -> i32;
        pub fn DispatchMessageW(lpMsg: *const Msg) -> LRESULT;
        pub fn PostQuitMessage(nExitCode: i32);
        pub fn RegisterWindowMessageW(lpString: *const u16) -> u32;
        pub fn SetTimer(hWnd: HWND, nIDEvent: usize, uElapse: u32, lpTimerFunc: *const c_void) -> usize;
        pub fn KillTimer(hWnd: HWND, uIDEvent: usize) -> i32;
        pub fn CreatePopupMenu() -> HMENU;
        pub fn DestroyMenu(hMenu: HMENU) -> i32;
        pub fn AppendMenuW(hMenu: HMENU, uFlags: u32, uIDNewItem: usize, lpNewItem: *const u16) -> i32;
        pub fn TrackPopupMenuEx(
            hMenu: HMENU,
            fuFlags: u32,
            x: i32,
            y: i32,
            hwnd: HWND,
            lptpm: *const c_void,
        ) -> i32;
        pub fn GetCursorPos(lpPoint: *mut Point) -> i32;
        pub fn SetForegroundWindow(hWnd: HWND) -> i32;
        pub fn MessageBoxW(hWnd: HWND, lpText: *const u16, lpCaption: *const u16, uType: u32) -> i32;
        pub fn CreateIconIndirect(piconinfo: *const IconInfo) -> HICON;
        pub fn DestroyIcon(hIcon: HICON) -> i32;
        pub fn EnumWindows(
            lpEnumFunc: Option<unsafe extern "system" fn(HWND, LPARAM) -> i32>,
            lParam: LPARAM,
        ) -> i32;
        pub fn GetClassNameW(hWnd: HWND, lpClassName: *mut u16, nMaxCount: i32) -> i32;
        pub fn GetWindowTextW(hWnd: HWND, lpString: *mut u16, nMaxCount: i32) -> i32;
        pub fn IsWindowVisible(hWnd: HWND) -> i32;
        pub fn IsIconic(hWnd: HWND) -> i32;
        pub fn ShowWindow(hWnd: HWND, nCmdShow: i32) -> i32;
        pub fn FindWindowW(lpClassName: *const u16, lpWindowName: *const u16) -> HWND;
    }

    #[link(name = "gdi32")]
    extern "system" {
        pub fn CreateDIBSection(
            hdc: *mut c_void,
            pbmi: *const BitmapInfoHeader,
            usage: u32,
            ppvBits: *mut *mut c_void,
            hSection: *mut c_void,
            offset: u32,
        ) -> HBITMAP;
        pub fn CreateBitmap(
            nWidth: i32,
            nHeight: i32,
            nPlanes: u32,
            nBitCount: u32,
            lpBits: *const c_void,
        ) -> HBITMAP;
        pub fn DeleteObject(ho: *mut c_void) -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        pub fn Shell_NotifyIconW(dwMessage: u32, lpData: *const NotifyIconDataW) -> i32;
        pub fn ShellExecuteW(
            hwnd: HWND,
            lpOperation: *const u16,
            lpFile: *const u16,
            lpParameters: *const u16,
            lpDirectory: *const u16,
            nShowCmd: i32,
        ) -> HINSTANCE;
    }

    pub fn to_wide(s: &str) -> Vec<u16> {
        let mut w: Vec<u16> = s.encode_utf16().collect();
        w.push(0);
        w
    }

    pub fn create_hicon_from_rgba(rgba: &[u8; 32 * 32 * 4]) -> HICON {
        let bmi = BitmapInfoHeader {
            bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
            bi_width: 32,
            bi_height: -32, // top-down DIB
            bi_planes: 1,
            bi_bit_count: 32,
            bi_compression: 0,
            bi_size_image: 0,
            bi_x_pels_per_meter: 0,
            bi_y_pels_per_meter: 0,
            bi_clr_used: 0,
            bi_clr_important: 0,
        };
        let mut bits_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            let hbm_color = CreateDIBSection(
                std::ptr::null_mut(),
                &bmi,
                DIB_RGB_COLORS,
                &mut bits_ptr,
                std::ptr::null_mut(),
                0,
            );
            if hbm_color.is_null() || bits_ptr.is_null() {
                if !hbm_color.is_null() {
                    DeleteObject(hbm_color);
                }
                return std::ptr::null_mut();
            }
            // SAFETY: CreateDIBSection succeeded above, allocating a 32x32x4 BGRA pixel buffer at `bits_ptr`.
            let bgra_slice = std::slice::from_raw_parts_mut(bits_ptr as *mut u8, 32 * 32 * 4);
            for px in 0..(32 * 32) {
                let si = px * 4;
                bgra_slice[si] = rgba[si + 2];
                bgra_slice[si + 1] = rgba[si + 1];
                bgra_slice[si + 2] = rgba[si];
                bgra_slice[si + 3] = rgba[si + 3];
            }
            let mask_zeros = [0u8; 32 * 4];
            let hbm_mask = CreateBitmap(32, 32, 1, 1, mask_zeros.as_ptr() as *const c_void);
            if hbm_mask.is_null() {
                DeleteObject(hbm_color);
                return std::ptr::null_mut();
            }
            let info = IconInfo {
                f_icon: 1,
                x_hotspot: 0,
                y_hotspot: 0,
                hbm_mask,
                hbm_color,
            };
            let hicon = CreateIconIndirect(&info);
            DeleteObject(hbm_color);
            DeleteObject(hbm_mask);
            hicon
        }
    }
}

/// Verifies that a 32x32 RGBA icon buffer encodes to a valid `.ico` payload and (on Windows)
/// produces a valid `HICON` handle via `CreateIconIndirect`.
pub fn verify_tray_rgba_assets(rgba: &[u8; 32 * 32 * 4], ico: &[u8]) -> bool {
    if ico.len() < 4200 || &ico[0..6] != &[0, 0, 1, 0, 1, 0] {
        return false;
    }
    #[cfg(windows)]
    {
        let h = ffi::create_hicon_from_rgba(rgba);
        if h.is_null() {
            return false;
        }
        unsafe {
            ffi::DestroyIcon(h);
        }
    }
    #[cfg(not(windows))]
    let _ = rgba;
    true
}

/// Writes or clears a tray `.state` marker file in `install_dir`.
pub fn write_tray_state_file(
    install_dir: &Path,
    state_file_name: &str,
    payload: Option<&str>,
    err_tag: &str,
) {
    let _ = fs::create_dir_all(install_dir);
    let path = install_dir.join(state_file_name);
    if let Some(txt) = payload {
        if let Err(e) = fs::write(&path, txt) {
            eprintln!("{}:{}", err_tag, e);
        }
    } else {
        let _ = fs::remove_file(&path);
    }
}

/// Registers a hidden Win32 tray message-only window class and creates its window.
#[cfg(windows)]
pub unsafe fn create_tray_host_window(
    class_name: &str,
    window_title: &str,
    h_icon: ffi::HICON,
    wnd_proc: unsafe extern "system" fn(ffi::HWND, u32, ffi::WPARAM, ffi::LPARAM) -> ffi::LRESULT,
) -> ffi::HWND {
    let hinst = ffi::GetModuleHandleW(std::ptr::null());
    let cls_w = ffi::to_wide(class_name);
    let title_w = ffi::to_wide(window_title);
    let wc = ffi::WndClassW {
        style: 0,
        lpfn_wnd_proc: Some(wnd_proc),
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: hinst,
        h_icon,
        h_cursor: std::ptr::null_mut(),
        hbr_background: std::ptr::null_mut(),
        lpsz_menu_name: std::ptr::null(),
        lpsz_class_name: cls_w.as_ptr(),
    };
    let _ = ffi::RegisterClassW(&wc);
    ffi::CreateWindowExW(
        0,
        cls_w.as_ptr(),
        title_w.as_ptr(),
        ffi::WS_OVERLAPPEDWINDOW,
        0,
        0,
        0,
        0,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        hinst,
        std::ptr::null_mut(),
    )
}

/// Destroys all non-null Win32 HICON handles in `icons`.
#[cfg(windows)]
pub unsafe fn destroy_tray_icons(icons: &[ffi::HICON]) {
    for &ic in icons {
        if !ic.is_null() {
            let _ = ffi::DestroyIcon(ic);
        }
    }
}

/// Runs the standard Win32 message loop until `WM_QUIT`.
#[cfg(windows)]
pub unsafe fn run_tray_message_pump() {
    let mut msg: ffi::Msg = std::mem::zeroed();
    while ffi::GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
        let _ = ffi::TranslateMessage(&msg);
        let _ = ffi::DispatchMessageW(&msg);
    }
}

/// Runs the cross-platform Win32 standalone message loop, returning process exit code.
pub fn run_win32_message_loop() -> i32 {
    #[cfg(windows)]
    unsafe {
        run_tray_message_pump();
        0
    }
    #[cfg(not(windows))]
    1
}

/// Checks whether a tray is active based on daemon liveness and presence of `active_marker`
/// in `install_dir/state_file_name`.
pub fn is_tray_state_active(
    install_dir: &Path,
    state_file_name: &str,
    active_marker: &str,
    daemon_running: bool,
) -> bool {
    if !daemon_running {
        return false;
    }
    let path = install_dir.join(state_file_name);
    let Ok(txt) = fs::read_to_string(&path) else {
        return false;
    };
    txt.contains(active_marker)
}

/// Generates a 32x32 RGBA snazzy faceted obsidian squircle medallion with dual luminous
/// hyper-focal orbital rings, diamond core, specular glint, and bottom-right state pip.
/// Modes: 0=Active, 1=Idle, 2=Yield/Battery, 3=Paused, 4=Updating, 5=AC+Idle Turbo.
pub fn generate_snazzy_badge_rgba(mode_code: u8) -> [u8; 32 * 32 * 4] {
    let (core, rim, orb, pip) = match mode_code {
        0 => ([0.20_f32, 0.90, 1.00], [0.10_f32, 0.42, 0.98], [0.40_f32, 0.95, 1.00], [0.22_f32, 0.85, 1.00]),
        1 => ([0.22_f32, 0.95, 0.65], [0.04_f32, 0.58, 0.36], [0.45_f32, 1.00, 0.78], [0.20_f32, 0.92, 0.55]),
        2 => ([1.00_f32, 0.80, 0.20], [0.85_f32, 0.40, 0.05], [1.00_f32, 0.90, 0.45], [0.98_f32, 0.72, 0.14]),
        3 => ([0.62_f32, 0.69, 0.80], [0.28_f32, 0.34, 0.44], [0.72_f32, 0.78, 0.88], [0.58_f32, 0.64, 0.74]),
        4 => ([0.92_f32, 0.46, 1.00], [0.52_f32, 0.16, 0.92], [0.98_f32, 0.65, 1.00], [0.90_f32, 0.42, 1.00]),
        _ => ([0.28_f32, 0.96, 1.00], [0.56_f32, 0.30, 0.98], [1.00_f32, 0.86, 0.25], [0.98_f32, 0.84, 0.20]),
    };

    let mut out = [0u8; 32 * 32 * 4];
    let (c1, s1) = (0.848_f32, 0.530_f32); // +32 deg
    let (c2, s2) = (0.848_f32, -0.530_f32); // -32 deg

    for y in 0..32usize {
        for x in 0..32usize {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            let dx = (fx - 16.0) / 14.4;
            let dy = (fy - 16.0) / 14.4;
            let squircle = (dx.powi(4) + dy.powi(4)).powf(0.25);
            let idx = (y * 32 + x) * 4;

            let pip_d = ((fx - 25.0).powi(2) + (fy - 25.0).powi(2)).sqrt();
            if squircle > 1.05 && pip_d > 5.0 {
                continue;
            }

            let diag = ((dx + dy) * 0.5 + 0.5).clamp(0.0, 1.0);
            let mut r = 0.045 + 0.055 * (1.0 - diag) + rim[0] * 0.10 * diag;
            let mut g = 0.068 + 0.075 * (1.0 - diag) + rim[1] * 0.10 * diag;
            let mut b = 0.125 + 0.110 * (1.0 - diag) + rim[2] * 0.14 * diag;

            let bezel = (-(squircle - 0.91).abs() * 19.0).exp();
            r += (rim[0] * 0.65 + 0.22) * bezel;
            g += (rim[1] * 0.65 + 0.25) * bezel;
            b += (rim[2] * 0.75 + 0.30) * bezel;

            let rx1 = dx * c1 - dy * s1;
            let ry1 = dx * s1 + dy * c1;
            let ell1 = ((rx1 / 0.72).powi(2) + (ry1 / 0.30).powi(2)).sqrt();
            let ring1 = (-((ell1 - 1.0).abs() * 9.5)).exp() * 0.85;

            let rx2 = dx * c2 - dy * s2;
            let ry2 = dx * s2 + dy * c2;
            let ell2 = ((rx2 / 0.72).powi(2) + (ry2 / 0.30).powi(2)).sqrt();
            let ring2 = (-((ell2 - 1.0).abs() * 9.5)).exp() * 0.85;

            r += orb[0] * ring1 + core[0] * ring2 * 0.80;
            g += orb[1] * ring1 + core[1] * ring2 * 0.80;
            b += orb[2] * ring1 + core[2] * ring2 * 0.80;

            let manh = dx.abs() + dy.abs();
            if manh < 0.44 {
                let facet = (1.0 - manh / 0.44).powf(0.7);
                let top_hi = if dx < 0.0 && dy < 0.0 { 0.28 } else { 0.0 };
                r = r * (1.0 - facet) + (core[0] + top_hi) * facet;
                g = g * (1.0 - facet) + (core[1] + top_hi) * facet;
                b = b * (1.0 - facet) + (core[2] + top_hi) * facet;
            }
            let glow = (-(dx * dx + dy * dy) * 7.5).exp() * 0.38;
            let glint = (-(((dx + 0.32).powi(2) + (dy + 0.35).powi(2)) * 26.0)).exp() * 0.55;
            r += core[0] * glow + glint;
            g += core[1] * glow + glint;
            b += core[2] * glow + glint;

            let mut alpha = ((1.05 - squircle) * 16.0).clamp(0.0, 1.0);
            if pip_d <= 4.9 {
                let pa = ((4.9 - pip_d) * 1.8).clamp(0.0, 1.0);
                alpha = alpha.max(pa);
                if pip_d <= 3.1 {
                    let center_glint = ((3.1 - pip_d) * 0.14).clamp(0.0, 0.25);
                    r = pip[0] + center_glint;
                    g = pip[1] + center_glint;
                    b = pip[2] + center_glint;
                } else {
                    r = 0.04;
                    g = 0.06;
                    b = 0.11;
                }
            }

            out[idx] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[idx + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[idx + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[idx + 3] = (alpha * 255.0).round() as u8;
        }
    }
    out
}

/// Shared custom-painted canvas abstraction for SC Bot tabs.
pub trait ScBotCanvas {
    fn panel(&mut self, x: i32, y: i32, w: i32, h: i32, fill: [i32; 3], border: [i32; 3]);
    fn text(&mut self, s: &str, x: i32, y: i32, w: i32, h: i32, col: [i32; 3], align: i32, font_id: i32);
    fn btn(&mut self, x: i32, y: i32, w: i32, h: i32, lbl: &str, fill: [i32; 3], border: [i32; 3], act: i32);
    fn hit(&mut self, x: i32, y: i32, w: i32, h: i32, act: i32);
}

/// Interactive Win32 mouse scrollbar geometry & drag calculator shared across all dashboard views.
#[derive(Clone, Copy, Debug, Default)]
pub struct UiScrollbar {
    pub active: bool,
    pub track_x: i32,
    pub track_y: i32,
    pub track_w: i32,
    pub track_h: i32,
    pub thumb_y: i32,
    pub thumb_h: i32,
    pub max_scroll: usize,
    pub inverted: bool,
}

impl UiScrollbar {
    pub fn compute(
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        total: usize,
        visible: usize,
        cur_scroll: usize,
        inverted: bool,
    ) -> Self {
        if total <= visible || visible == 0 || w <= 0 || h <= 0 {
            return Self::default();
        }
        let max_scroll = total - visible;
        let scr = cur_scroll.min(max_scroll);
        let thumb_h = (((h as i64) * (visible as i64)) / (total as i64)).clamp(24, h as i64) as i32;
        let travel = (h - thumb_h).max(0);
        let frac = if inverted { max_scroll - scr } else { scr };
        let thumb_y = y + if travel > 0 {
            (((travel as i64) * (frac as i64)) / (max_scroll as i64)) as i32
        } else {
            0
        };
        Self {
            active: true,
            track_x: x,
            track_y: y,
            track_w: w,
            track_h: h,
            thumb_y,
            thumb_h,
            max_scroll,
            inverted,
        }
    }

    pub fn track_hit(&self, mx: i32, my: i32) -> bool {
        self.active
            && mx >= self.track_x - 3
            && mx < self.track_x + self.track_w + 3
            && my >= self.track_y
            && my < self.track_y + self.track_h
    }

    pub fn thumb_hit(&self, mx: i32, my: i32) -> bool {
        self.active
            && mx >= self.track_x - 3
            && mx < self.track_x + self.track_w + 3
            && my >= self.thumb_y
            && my < self.thumb_y + self.thumb_h
    }

    pub fn scroll_for_mouse_y(&self, my: i32, grab_offset_y: i32) -> usize {
        if !self.active || self.max_scroll == 0 {
            return 0;
        }
        let travel = (self.track_h - self.thumb_h).max(1);
        let top = (my - grab_offset_y).clamp(self.track_y, self.track_y + travel);
        let rel = (top - self.track_y) as usize;
        let t_u = travel as usize;
        let mapped = ((rel * self.max_scroll) + (t_u / 2)) / t_u;
        let clamped = mapped.min(self.max_scroll);
        if self.inverted {
            self.max_scroll.saturating_sub(clamped)
        } else {
            clamped
        }
    }

    pub fn paint_canvas(&self, canvas: &mut dyn ScBotCanvas, dragging: bool) {
        if !self.active {
            return;
        }
        canvas.panel(
            self.track_x,
            self.track_y,
            self.track_w,
            self.track_h,
            [18, 28, 46],
            [40, 58, 86],
        );
        let fill = if dragging {
            [125, 224, 255]
        } else {
            [56, 189, 248]
        };
        canvas.panel(
            self.track_x + 1,
            self.thumb_y,
            (self.track_w - 2).max(4),
            self.thumb_h,
            fill,
            fill,
        );
    }
}

pub fn format_idle_duration(secs: u64) -> String {
    if secs < 60 {
        format!("{}s", secs)
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

pub fn wrap_dashboard_doc(raw: &str, cols: usize) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let width = cols.max(36);
    let mut out = Vec::new();
    for line in raw.lines() {
        if line.chars().count() <= width {
            out.push(line.to_string());
            continue;
        }
        let chars: Vec<char> = line.chars().collect();
        let mut pos = 0usize;
        while pos < chars.len() {
            if chars.len() - pos <= width {
                out.push(chars[pos..].iter().collect());
                break;
            }
            let end = pos + width;
            let mut split_at = None;
            for k in (pos + 16..=end).rev() {
                if chars[k] == ' ' {
                    split_at = Some(k);
                    break;
                }
            }
            if let Some(sp) = split_at {
                out.push(chars[pos..sp].iter().collect());
                pos = sp + 1;
            } else {
                out.push(chars[pos..end].iter().collect());
                pos = end;
            }
        }
    }
    out.join("\n")
}

pub fn parse_kv_val<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{}=", key);
    for seg in line.split(['|', ' ']) {
        let t = seg.trim();
        if let Some(v) = t.strip_prefix(&prefix) {
            return Some(v);
        }
    }
    None
}

#[cfg(windows)]
#[allow(clashing_extern_declarations)]
// Win32 HWND is an opaque OS handle validated by user32.dll, not a dereferenced memory pointer.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn copy_text_to_clipboard(hwnd: ffi::HWND, s: &str) {
    use std::ffi::c_void;
    type HGLOBAL = *mut c_void;
    #[link(name = "user32")]
    extern "system" {
        fn OpenClipboard(hwnd: ffi::HWND) -> i32;
        fn EmptyClipboard() -> i32;
        fn SetClipboardData(fmt: u32, hm: HGLOBAL) -> HGLOBAL;
        fn CloseClipboard() -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalAlloc(flags: u32, bytes: usize) -> HGLOBAL;
        fn GlobalFree(hm: HGLOBAL) -> HGLOBAL;
        fn GlobalLock(hm: HGLOBAL) -> *mut c_void;
        fn GlobalUnlock(hm: HGLOBAL) -> i32;
    }
    unsafe {
        if OpenClipboard(hwnd) == 0 {
            return;
        }
        EmptyClipboard();
        let w = ffi::to_wide(s);
        let hm = GlobalAlloc(0x0002, w.len() * 2);
        if !hm.is_null() {
            let p = GlobalLock(hm) as *mut u16;
            if !p.is_null() {
                // SAFETY: p is non-null GlobalLock pointer of w.len()*2 bytes from GlobalAlloc.
                std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
                GlobalUnlock(hm);
                if SetClipboardData(13, hm).is_null() {
                    GlobalFree(hm);
                }
            } else {
                GlobalFree(hm);
            }
        }
        CloseClipboard();
    }
}

#[cfg(not(windows))]
pub fn copy_text_to_clipboard(_hwnd: usize, _s: &str) {}

pub fn poll_mpsc_slot<T>(rx_slot: &mut Option<std::sync::mpsc::Receiver<T>>) -> Option<T> {
    let res = rx_slot.as_ref()?.try_recv();
    match res {
        Ok(item) => {
            *rx_slot = None;
            Some(item)
        }
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            *rx_slot = None;
            None
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TrayState {
    Active = 0,
    Idle = 1,
    YieldedOrBattery = 2,
    Paused = 3,
    Updating = 4,
    TurboIdle = 5,
}

impl TrayState {
    pub fn label(self) -> &'static str {
        match self {
            TrayState::Active => "ACTIVE",
            TrayState::Idle => "IDLE",
            TrayState::YieldedOrBattery => "YIELD/BATT",
            TrayState::Paused => "PAUSED",
            TrayState::Updating => "UPDATING",
            TrayState::TurboIdle => "AC+IDLE TURBO",
        }
    }
}

/// Generates a 32x32 RGBA snazzy faceted obsidian squircle + dual orbital ring tray icon.
pub fn generate_orb_rgba(state: TrayState) -> [u8; 32 * 32 * 4] {
    generate_snazzy_badge_rgba(state as u8)
}

/// Encodes a 32x32 32bpp RGBA pixel buffer into a standard Windows `.ico` container.
pub fn encode_ico_32x32(rgba: &[u8; 32 * 32 * 4]) -> Vec<u8> {
    let pixel_bytes = 32usize * 32 * 4;
    let and_mask_bytes = 32usize * 4; // 32 rows * 4 bytes/row (DWORD-aligned)
    let dib_size = 40 + pixel_bytes + and_mask_bytes;
    let mut buf = Vec::with_capacity(22 + dib_size);

    // ICONDIR (6 bytes)
    buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
    buf.extend_from_slice(&1u16.to_le_bytes()); // type = ICO
    buf.extend_from_slice(&1u16.to_le_bytes()); // count = 1

    // ICONDIRENTRY (16 bytes)
    buf.push(32); // width
    buf.push(32); // height
    buf.push(0);  // color count
    buf.push(0);  // reserved
    buf.extend_from_slice(&1u16.to_le_bytes()); // planes
    buf.extend_from_slice(&32u16.to_le_bytes()); // bpp
    buf.extend_from_slice(&(dib_size as u32).to_le_bytes()); // bytes in res
    buf.extend_from_slice(&22u32.to_le_bytes()); // image offset

    // BITMAPINFOHEADER (40 bytes, height = 64 for XOR + AND masks)
    buf.extend_from_slice(&40u32.to_le_bytes());
    buf.extend_from_slice(&32i32.to_le_bytes());
    buf.extend_from_slice(&64i32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&32u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    buf.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());

    // Bottom-up BGRA pixels
    for y in (0..32usize).rev() {
        for x in 0..32usize {
            let si = (y * 32 + x) * 4;
            buf.push(rgba[si + 2]);
            buf.push(rgba[si + 1]);
            buf.push(rgba[si]);
            buf.push(rgba[si + 3]);
        }
    }
    // Zero AND mask (alpha channel controls transparency on XP+)
    buf.resize(buf.len() + and_mask_bytes, 0);
    buf
}

#[cfg(test)]
mod tests {
    use super::UiScrollbar;

    #[test]
    fn ui_scrollbar_top_down_and_inverted_drag_math() {
        let sb = UiScrollbar::compute(100, 50, 12, 200, 100, 20, 0, false);
        assert!(sb.active);
        assert_eq!(sb.max_scroll, 80);
        assert_eq!(sb.thumb_h, 40);
        assert_eq!(sb.thumb_y, 50);
        assert!(sb.thumb_hit(105, 60));
        assert!(sb.track_hit(105, 220));
        assert_eq!(sb.scroll_for_mouse_y(50, 0), 0);
        assert_eq!(sb.scroll_for_mouse_y(210, 0), 80);

        let chat_sb = UiScrollbar::compute(100, 50, 12, 200, 100, 20, 0, true);
        assert_eq!(chat_sb.thumb_y, 210); // scroll=0 from bottom anchors thumb at bottom
        assert_eq!(chat_sb.scroll_for_mouse_y(210, 0), 0);
        assert_eq!(chat_sb.scroll_for_mouse_y(50, 0), 80);
    }
}
