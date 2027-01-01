// --- Zero-Crate Win32 + OpenGL GLSL GPU-Boost Real-Time Game Runtime ---
// Dynamically embedded ONLY when a stackC program invokes `game_*` builtins.
// Links purely to native Windows system DLLs (kernel32, user32, gdi32, opengl32).

mod sc_game_ffi {
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};

    pub const WM_DESTROY: u32 = 0x0002;
    pub const WM_SIZE: u32 = 0x0005;
    pub const WM_CLOSE: u32 = 0x0010;
    pub const WM_QUIT: u32 = 0x0012;
    pub const WM_ERASEBKGND: u32 = 0x0014;
    pub const WM_KEYDOWN: u32 = 0x0100;
    pub const WM_CHAR: u32 = 0x0102;
    pub const WM_SYSKEYDOWN: u32 = 0x0104;
    pub const WM_MOUSEMOVE: u32 = 0x0200;
    pub const WM_LBUTTONDOWN: u32 = 0x0201;
    pub const WM_LBUTTONUP: u32 = 0x0202;
    pub const WM_RBUTTONDOWN: u32 = 0x0204;
    pub const WM_RBUTTONUP: u32 = 0x0205;
    pub const WM_MOUSEWHEEL: u32 = 0x020A;
    pub const WS_OVERLAPPEDWINDOW: u32 = 0x00CF0000;
    pub const WS_POPUP: u32 = 0x80000000;
    pub const WS_VISIBLE: u32 = 0x10000000;
    pub const GWL_STYLE: i32 = -16;
    pub const SWP_FRAMECHANGED: u32 = 0x0020;
    pub const SWP_SHOWWINDOW: u32 = 0x0040;
    pub const MONITOR_DEFAULTTONEAREST: u32 = 2;
    pub const VK_F11: i32 = 0x7A;
    pub const CS_OWNDC: u32 = 0x0020;
    pub const CS_HREDRAW: u32 = 0x0002;
    pub const CS_VREDRAW: u32 = 0x0001;
    pub const SW_SHOW: i32 = 5;
    pub const PM_REMOVE: u32 = 1;
    pub const PFD_DRAW_TO_WINDOW: u32 = 0x00000004;
    pub const PFD_SUPPORT_OPENGL: u32 = 0x00000020;
    pub const PFD_DOUBLEBUFFER: u32 = 0x00000001;
    pub const PFD_TYPE_RGBA: u8 = 0;
    pub const PFD_MAIN_PLANE: u8 = 0;
    pub const DIB_RGB_COLORS: u32 = 0;
    pub const SRCCOPY: u32 = 0x00CC0020;
    pub const SM_CXSCREEN: i32 = 0;
    pub const SM_CYSCREEN: i32 = 1;
    pub const ATTACH_PARENT_PROCESS: u32 = 0xFFFFFFFF;

    pub const GL_TEXTURE_2D: u32 = 0x0DE1;
    pub const GL_RGBA: u32 = 0x1908;
    pub const GL_UNSIGNED_BYTE: u32 = 0x1401;
    pub const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
    pub const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
    pub const GL_TEXTURE_WRAP_S: u32 = 0x2802;
    pub const GL_TEXTURE_WRAP_T: u32 = 0x2803;
    pub const GL_LINEAR: i32 = 0x2601;
    pub const GL_CLAMP_TO_EDGE: i32 = 0x812F;
    pub const GL_BLEND: u32 = 0x0BE2;
    pub const GL_SRC_ALPHA: u32 = 0x0302;
    pub const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
    pub const GL_QUADS: u32 = 0x0007;
    pub const GL_COLOR_BUFFER_BIT: u32 = 0x00004000;
    pub const GL_PROJECTION: u32 = 0x1701;
    pub const GL_MODELVIEW: u32 = 0x1700;
    pub const GL_FRAGMENT_SHADER: u32 = 0x8B30;
    pub const GL_VERTEX_SHADER: u32 = 0x8B31;
    pub const GL_COMPILE_STATUS: u32 = 0x8B81;
    pub const GL_LINK_STATUS: u32 = 0x8B82;

    #[repr(C)]
    pub struct WndClassW {
        pub style: u32,
        pub lpfn_wnd_proc: Option<unsafe extern "system" fn(isize, u32, usize, isize) -> isize>,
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
    pub struct Rect {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }

    #[repr(C)]
    pub struct MonitorInfo {
        pub cb_size: u32,
        pub rc_monitor: Rect,
        pub rc_work: Rect,
        pub dw_flags: u32,
    }

    #[repr(C)]
    pub struct Msg {
        pub hwnd: isize,
        pub message: u32,
        pub w_param: usize,
        pub l_param: isize,
        pub time: u32,
        pub pt_x: i32,
        pub pt_y: i32,
    }

    #[repr(C)]
    pub struct PixelFormatDescriptor {
        pub n_size: u16,
        pub n_version: u16,
        pub dw_flags: u32,
        pub i_pixel_type: u8,
        pub c_color_bits: u8,
        pub c_red_bits: u8,
        pub c_red_shift: u8,
        pub c_green_bits: u8,
        pub c_green_shift: u8,
        pub c_blue_bits: u8,
        pub c_blue_shift: u8,
        pub c_alpha_bits: u8,
        pub c_alpha_shift: u8,
        pub c_accum_bits: u8,
        pub c_accum_red_bits: u8,
        pub c_accum_green_bits: u8,
        pub c_accum_blue_bits: u8,
        pub c_accum_alpha_bits: u8,
        pub c_depth_bits: u8,
        pub c_stencil_bits: u8,
        pub c_aux_buffers: u8,
        pub i_layer_type: u8,
        pub b_reserved: u8,
        pub dw_layer_mask: u32,
        pub dw_visible_mask: u32,
        pub dw_damage_mask: u32,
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
        pub bi_x_pels_per_meter: i32,
        pub bi_y_pels_per_meter: i32,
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
        pub fn AttachConsole(dwProcessId: u32) -> i32;
        pub fn GetModuleHandleW(lpModuleName: *const u16) -> isize;
        pub fn LoadLibraryExA(lpLibFileName: *const u8, hFile: *mut c_void, dwFlags: u32) -> isize;
        pub fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
        pub fn GlobalAlloc(uFlags: u32, dwBytes: usize) -> isize;
        pub fn GlobalLock(hMem: isize) -> *mut c_void;
        pub fn GlobalUnlock(hMem: isize) -> i32;
        pub fn GlobalFree(hMem: isize) -> isize;
    }

    #[link(name = "user32")]
    extern "system" {
        pub fn DefWindowProcW(hwnd: isize, msg: u32, wp: usize, lp: isize) -> isize;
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
            hwndParent: isize,
            hMenu: isize,
            hInstance: isize,
            lpParam: *mut c_void,
        ) -> isize;
        pub fn DestroyWindow(hwnd: isize) -> i32;
        pub fn ShowWindow(hwnd: isize, nCmdShow: i32) -> i32;
        pub fn UpdateWindow(hwnd: isize) -> i32;
        pub fn IsWindow(hwnd: isize) -> i32;
        pub fn PeekMessageW(lpMsg: *mut Msg, hwnd: isize, min: u32, max: u32, remove: u32) -> i32;
        pub fn TranslateMessage(lpMsg: *const Msg) -> i32;
        pub fn DispatchMessageW(lpMsg: *const Msg) -> isize;
        pub fn PostQuitMessage(nExitCode: i32);
        pub fn GetDC(hwnd: isize) -> isize;
        pub fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
        pub fn GetClientRect(hwnd: isize, lpRect: *mut Rect) -> i32;
        pub fn GetAsyncKeyState(vKey: i32) -> i16;
        pub fn GetSystemMetrics(nIndex: i32) -> i32;
        pub fn AdjustWindowRect(lpRect: *mut Rect, dwStyle: u32, bMenu: i32) -> i32;
        pub fn GetWindowRect(hwnd: isize, lpRect: *mut Rect) -> i32;
        pub fn GetWindowLongW(hwnd: isize, nIndex: i32) -> i32;
        pub fn SetWindowLongW(hwnd: isize, nIndex: i32, dwNewLong: i32) -> i32;
        pub fn SetWindowPos(hwnd: isize, hWndInsertAfter: isize, x: i32, y: i32, cx: i32, cy: i32, uFlags: u32) -> i32;
        pub fn MonitorFromWindow(hwnd: isize, dwFlags: u32) -> isize;
        pub fn GetMonitorInfoW(hMonitor: isize, lpmi: *mut MonitorInfo) -> i32;
        pub fn SetProcessDPIAware() -> i32;
        pub fn GetForegroundWindow() -> isize;
        pub fn LoadCursorW(hInstance: isize, lpCursorName: isize) -> isize;
        pub fn SendMessageW(hwnd: isize, msg: u32, wp: usize, lp: isize) -> isize;
        pub fn CreateIconIndirect(piconinfo: *const GameIconInfo) -> isize;
        pub fn OpenClipboard(hWndNewOwner: isize) -> i32;
        pub fn EmptyClipboard() -> i32;
        pub fn GetClipboardData(uFormat: u32) -> isize;
        pub fn SetClipboardData(uFormat: u32, hMem: isize) -> isize;
        pub fn CloseClipboard() -> i32;
    }

    #[repr(C)]
    pub struct GameIconInfo {
        pub f_icon: i32,
        pub x_hotspot: u32,
        pub y_hotspot: u32,
        pub hbm_mask: isize,
        pub hbm_color: isize,
    }

    #[link(name = "gdi32")]
    extern "system" {
        pub fn ChoosePixelFormat(hdc: isize, ppfd: *const PixelFormatDescriptor) -> i32;
        pub fn SetPixelFormat(hdc: isize, format: i32, ppfd: *const PixelFormatDescriptor) -> i32;
        pub fn SwapBuffers(hdc: isize) -> i32;
        pub fn CreateBitmap(w: i32, h: i32, planes: u32, bpp: u32, bits: *const c_void) -> isize;
        pub fn DeleteObject(ho: isize) -> i32;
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

    #[link(name = "opengl32")]
    extern "system" {
        pub fn wglCreateContext(hdc: isize) -> isize;
        pub fn wglMakeCurrent(hdc: isize, hglrc: isize) -> i32;
        pub fn wglDeleteContext(hglrc: isize) -> i32;
        pub fn wglGetProcAddress(lpszProc: *const u8) -> *const c_void;
        pub fn glGetString(name: u32) -> *const u8;
        pub fn glViewport(x: i32, y: i32, width: i32, height: i32);
        pub fn glGenTextures(n: i32, textures: *mut u32);
        pub fn glDeleteTextures(n: i32, textures: *const u32);
        pub fn glBindTexture(target: u32, texture: u32);
        pub fn glTexParameteri(target: u32, pname: u32, param: i32);
        pub fn glTexImage2D(
            target: u32,
            level: i32,
            internalformat: i32,
            width: i32,
            height: i32,
            border: i32,
            format: u32,
            ty: u32,
            pixels: *const u8,
        );
        pub fn glTexSubImage2D(
            target: u32,
            level: i32,
            xoffset: i32,
            yoffset: i32,
            width: i32,
            height: i32,
            format: u32,
            ty: u32,
            pixels: *const u8,
        );
        pub fn glEnable(cap: u32);
        pub fn glDisable(cap: u32);
        pub fn glBlendFunc(sfactor: u32, dfactor: u32);
        pub fn glClearColor(r: f32, g: f32, b: f32, a: f32);
        pub fn glClear(mask: u32);
        pub fn glMatrixMode(mode: u32);
        pub fn glLoadIdentity();
        pub fn glBegin(mode: u32);
        pub fn glEnd();
        pub fn glTexCoord2f(s: f32, t: f32);
        pub fn glVertex2f(x: f32, y: f32);
        pub fn glColor4f(r: f32, g: f32, b: f32, a: f32);
    }

    #[link(name = "winmm")]
    extern "system" {
        pub fn PlaySoundW(psz_sound: *const u16, hmod: isize, fdw_sound: u32) -> i32;
        pub fn joyGetPosEx(uJoyID: u32, pji: *mut JoyInfoEx) -> u32;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct XInputGamepad {
        pub w_buttons: u16,
        pub b_left_trigger: u8,
        pub b_right_trigger: u8,
        pub s_thumb_lx: i16,
        pub s_thumb_ly: i16,
        pub s_thumb_rx: i16,
        pub s_thumb_ry: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct XInputState {
        pub dw_packet_number: u32,
        pub gamepad: XInputGamepad,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct JoyInfoEx {
        pub dw_size: u32,
        pub dw_flags: u32,
        pub dw_xpos: u32,
        pub dw_ypos: u32,
        pub dw_zpos: u32,
        pub dw_rpos: u32,
        pub dw_upos: u32,
        pub dw_vpos: u32,
        pub dw_buttons: u32,
        pub dw_button_number: u32,
        pub dw_pov: u32,
        pub dw_reserved1: u32,
        pub dw_reserved2: u32,
    }

    pub type FnXInputGetState = unsafe extern "system" fn(u32, *mut XInputState) -> u32;
    static XINPUT_GET_STATE: OnceLock<Option<FnXInputGetState>> = OnceLock::new();

    unsafe fn get_xinput_fn() -> Option<FnXInputGetState> {
        *XINPUT_GET_STATE.get_or_init(|| {
            for dll in [b"xinput1_4.dll\0".as_slice(), b"xinput9_1_0.dll\0".as_slice()] {
                let hmod = LoadLibraryExA(dll.as_ptr(), std::ptr::null_mut(), 0x0000_0800);
                if hmod != 0 {
                    let p = GetProcAddress(hmod, b"XInputGetState\0".as_ptr());
                    if !p.is_null() {
                        return Some(std::mem::transmute::<*const c_void, FnXInputGetState>(p));
                    }
                }
            }
            None
        })
    }

    fn joy_deadzone(v: f64, dz: f64) -> f64 {
        let av = v.abs();
        if av <= dz {
            0.0
        } else {
            (((av - dz) / (1.0 - dz)).clamp(0.0, 1.0)) * v.signum()
        }
    }

    pub fn poll_joy_raw(idx: i64) -> (bool, [f64; 6], i64) {
        if idx < 0 || idx > 3 {
            return (false, [0.0; 6], 0);
        }
        let uid = idx as u32;
        unsafe {
            if let Some(xfn) = get_xinput_fn() {
                let mut xs = XInputState::default();
                if xfn(uid, &mut xs) == 0 {
                    let gp = xs.gamepad;
                    let norm_i16 = |s: i16| -> f64 {
                        let f = if s < 0 { (s as f64) / 32768.0 } else { (s as f64) / 32767.0 };
                        joy_deadzone(f, 0.12)
                    };
                    let lx = norm_i16(gp.s_thumb_lx);
                    let ly = norm_i16(gp.s_thumb_ly);
                    let rx = norm_i16(gp.s_thumb_rx);
                    let ry = norm_i16(gp.s_thumb_ry);
                    let lt = joy_deadzone((gp.b_left_trigger as f64) / 255.0, 0.06).max(0.0);
                    let rt = joy_deadzone((gp.b_right_trigger as f64) / 255.0, 0.06).max(0.0);
                    let wb = gp.w_buttons;
                    let mut mask: i64 = 0;
                    if (wb & 0x1000) != 0 { mask |= 1 << 0; } // A
                    if (wb & 0x2000) != 0 { mask |= 1 << 1; } // B
                    if (wb & 0x4000) != 0 { mask |= 1 << 2; } // X
                    if (wb & 0x8000) != 0 { mask |= 1 << 3; } // Y
                    if (wb & 0x0100) != 0 { mask |= 1 << 4; } // LB
                    if (wb & 0x0200) != 0 { mask |= 1 << 5; } // RB
                    if (wb & 0x0020) != 0 { mask |= 1 << 6; } // Back
                    if (wb & 0x0010) != 0 { mask |= 1 << 7; } // Start
                    if (wb & 0x0001) != 0 { mask |= 1 << 8; } // Up
                    if (wb & 0x0002) != 0 { mask |= 1 << 9; } // Down
                    if (wb & 0x0004) != 0 { mask |= 1 << 10; } // Left
                    if (wb & 0x0008) != 0 { mask |= 1 << 11; } // Right
                    return (true, [lx, ly, rx, ry, lt, rt], mask);
                }
            }
            let mut ji = JoyInfoEx::default();
            ji.dw_size = std::mem::size_of::<JoyInfoEx>() as u32;
            ji.dw_flags = 0x000000FF;
            if joyGetPosEx(uid, &mut ji) == 0 {
                let norm_u = |v: u32| joy_deadzone(((v as f64) - 32767.5) / 32767.5, 0.12);
                let lx = norm_u(ji.dw_xpos);
                let ly = -norm_u(ji.dw_ypos);
                let rx = norm_u(ji.dw_upos);
                let ry = -norm_u(ji.dw_rpos);
                let z = ((ji.dw_zpos as f64) - 32767.5) / 32767.5;
                let lt = joy_deadzone((-z).max(0.0), 0.12);
                let rt = joy_deadzone(z.max(0.0), 0.12);
                let mut mask: i64 = (ji.dw_buttons & 0xFF) as i64;
                if ji.dw_pov <= 36000 {
                    let p = ji.dw_pov;
                    if p >= 31500 || p <= 4500 { mask |= 1 << 8; }
                    if p >= 4500 && p <= 13500 { mask |= 1 << 11; }
                    if p >= 13500 && p <= 22500 { mask |= 1 << 9; }
                    if p >= 22500 && p <= 31500 { mask |= 1 << 10; }
                }
                return (true, [lx, ly, rx, ry, lt, rt], mask);
            }
        }
        (false, [0.0; 6], 0)
    }

    pub type FnCreateShader = unsafe extern "system" fn(u32) -> u32;
    pub type FnShaderSource = unsafe extern "system" fn(u32, i32, *const *const u8, *const i32);
    pub type FnCompileShader = unsafe extern "system" fn(u32);
    pub type FnGetShaderiv = unsafe extern "system" fn(u32, u32, *mut i32);
    pub type FnDeleteShader = unsafe extern "system" fn(u32);
    pub type FnCreateProgram = unsafe extern "system" fn() -> u32;
    pub type FnAttachShader = unsafe extern "system" fn(u32, u32);
    pub type FnLinkProgram = unsafe extern "system" fn(u32);
    pub type FnGetProgramiv = unsafe extern "system" fn(u32, u32, *mut i32);
    pub type FnUseProgram = unsafe extern "system" fn(u32);
    pub type FnDeleteProgram = unsafe extern "system" fn(u32);
    pub type FnGetUniformLocation = unsafe extern "system" fn(u32, *const u8) -> i32;
    pub type FnUniform1f = unsafe extern "system" fn(i32, f32);
    pub type FnUniform2f = unsafe extern "system" fn(i32, f32, f32);
    pub type FnUniform1i = unsafe extern "system" fn(i32, i32);
    pub type FnSwapInterval = unsafe extern "system" fn(i32) -> i32;
    pub type FnDwmFlush = unsafe extern "system" fn() -> i32;

    static DWM_FLUSH: OnceLock<Option<FnDwmFlush>> = OnceLock::new();

    pub unsafe fn dwm_flush_once() {
        let f = DWM_FLUSH.get_or_init(|| {
            let hmod = LoadLibraryExA(b"dwmapi.dll\0".as_ptr(), std::ptr::null_mut(), 0x0000_0800);
            if hmod == 0 { return None; }
            let p = GetProcAddress(hmod, b"DwmFlush\0".as_ptr());
            if p.is_null() { None } else { Some(std::mem::transmute::<*const c_void, FnDwmFlush>(p)) }
        });
        if let Some(func) = f {
            let _ = func();
        }
    }

    pub struct GlFns {
        pub use_program: FnUseProgram,
        pub delete_program: FnDeleteProgram,
        pub get_uniform: FnGetUniformLocation,
        pub uniform1f: FnUniform1f,
        pub uniform2f: FnUniform2f,
        pub uniform1i: FnUniform1i,
        pub prog: u32,
        pub loc_tex: i32,
        pub loc_texel: i32,
        pub loc_bloom: i32,
        pub loc_shimmer: i32,
        pub loc_sun: i32,
        pub loc_time: i32,
        pub loc_out_size: i32,
    }

    #[derive(Clone, Copy)]
    pub struct HudRectCmd {
        pub x: i32,
        pub y: i32,
        pub w: i32,
        pub h: i32,
        pub r: u8,
        pub g: u8,
        pub b: u8,
        pub a: u8,
    }

    pub struct HudTextCmd {
        pub x: i32,
        pub y: i32,
        pub scale: i32,
        pub r: u8,
        pub g: u8,
        pub b: u8,
        pub text: String,
    }

    #[derive(Clone, Copy)]
    pub struct HudLineCmd {
        pub x0: i32,
        pub y0: i32,
        pub x1: i32,
        pub y1: i32,
        pub r: u8,
        pub g: u8,
        pub b: u8,
        pub a: u8,
    }

    #[derive(Clone, Copy)]
    pub struct HudCircleCmd {
        pub cx: i32,
        pub cy: i32,
        pub rad: i32,
        pub r: u8,
        pub g: u8,
        pub b: u8,
        pub a: u8,
    }

    pub struct GameWindow {
        pub hwnd: isize,
        pub hdc: isize,
        pub hglrc: isize,
        pub hidden: bool,
        pub alive: bool,
        pub client_w: i32,
        pub client_h: i32,
        pub fullscreen: bool,
        pub saved_rect: Rect,
        pub tex_world: u32,
        pub tex_w: usize,
        pub tex_h: usize,
        pub tex_hud: u32,
        pub hud_w: usize,
        pub hud_h: usize,
        pub hud_buf: Vec<u8>,
        pub hud_rects: Vec<HudRectCmd>,
        pub hud_lines: Vec<HudLineCmd>,
        pub hud_circles: Vec<HudCircleCmd>,
        pub hud_texts: Vec<HudTextCmd>,
        pub hud_dirty: bool,
        pub hud_uploaded: bool,
        pub fs_toggle_pending: bool,
        pub hud_stripes_prev: u64,
        pub hud_stripes_cur: u64,
        pub gdi_scratch: Vec<u8>,
        pub gl_fns: Option<GlFns>,
        pub gpu_label: String,
        pub t0: std::time::Instant,
        pub click_x: i32,
        pub click_y: i32,
        pub mouse_x: i32,
        pub mouse_y: i32,
        pub mouse_buttons: i32,
        pub wheel_delta: i32,
        pub typed_chars: String,
    }

    pub struct GlobalGameState {
        pub windows: Vec<Option<GameWindow>>,
        pub prev_keys: [bool; 256],
        pub edge_keys: [bool; 256],
        pub class_registered: bool,
    }

    pub static GAME_STATE: OnceLock<Mutex<GlobalGameState>> = OnceLock::new();

    pub fn state() -> &'static Mutex<GlobalGameState> {
        GAME_STATE.get_or_init(|| Mutex::new(GlobalGameState {
            windows: Vec::new(),
            prev_keys: [false; 256],
            edge_keys: [false; 256],
            class_registered: false,
        }))
    }

    pub fn to_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    pub unsafe extern "system" fn wnd_proc(hwnd: isize, msg: u32, wp: usize, lp: isize) -> isize {
        match msg {
            WM_CLOSE => {
                if let Ok(mut st) = state().try_lock() {
                    for w in st.windows.iter_mut().flatten() {
                        if w.hwnd == hwnd {
                            w.alive = false;
                        }
                    }
                }
                DestroyWindow(hwnd);
                0
            }
            WM_DESTROY => {
                if let Ok(mut st) = state().try_lock() {
                    for w in st.windows.iter_mut().flatten() {
                        if w.hwnd == hwnd {
                            w.alive = false;
                        }
                    }
                }
                PostQuitMessage(0);
                0
            }
            WM_SIZE => {
                let nw = (lp & 0xFFFF) as i16 as i32;
                let nh = ((lp >> 16) & 0xFFFF) as i16 as i32;
                if nw > 0 && nh > 0 {
                    if let Ok(mut st) = state().try_lock() {
                        for w in st.windows.iter_mut().flatten() {
                            if w.hwnd == hwnd {
                                w.client_w = nw;
                                w.client_h = nh;
                            }
                        }
                    }
                }
                DefWindowProcW(hwnd, msg, wp, lp)
            }
            WM_ERASEBKGND => 1,
            WM_MOUSEMOVE => {
                let mx = (lp & 0xFFFF) as i16 as i32;
                let my = ((lp >> 16) & 0xFFFF) as i16 as i32;
                if let Ok(mut st) = state().try_lock() {
                    for w in st.windows.iter_mut().flatten() {
                        if w.hwnd == hwnd {
                            let cw = w.client_w.max(1);
                            let ch = w.client_h.max(1);
                            w.mouse_x = (mx * w.hud_w as i32) / cw;
                            w.mouse_y = (my * w.hud_h as i32) / ch;
                        }
                    }
                }
                0
            }
            WM_LBUTTONDOWN => {
                let mx = (lp & 0xFFFF) as i16 as i32;
                let my = ((lp >> 16) & 0xFFFF) as i16 as i32;
                if let Ok(mut st) = state().try_lock() {
                    for w in st.windows.iter_mut().flatten() {
                        if w.hwnd == hwnd {
                            let cw = w.client_w.max(1);
                            let ch = w.client_h.max(1);
                            let hx = (mx * w.hud_w as i32) / cw;
                            let hy = (my * w.hud_h as i32) / ch;
                            w.click_x = hx;
                            w.click_y = hy;
                            w.mouse_x = hx;
                            w.mouse_y = hy;
                            w.mouse_buttons |= 1;
                        }
                    }
                }
                0
            }
            WM_LBUTTONUP => {
                let mx = (lp & 0xFFFF) as i16 as i32;
                let my = ((lp >> 16) & 0xFFFF) as i16 as i32;
                if let Ok(mut st) = state().try_lock() {
                    for w in st.windows.iter_mut().flatten() {
                        if w.hwnd == hwnd {
                            let cw = w.client_w.max(1);
                            let ch = w.client_h.max(1);
                            w.mouse_x = (mx * w.hud_w as i32) / cw;
                            w.mouse_y = (my * w.hud_h as i32) / ch;
                            w.mouse_buttons &= !1;
                        }
                    }
                }
                0
            }
            WM_RBUTTONDOWN => {
                if let Ok(mut st) = state().try_lock() {
                    for w in st.windows.iter_mut().flatten() {
                        if w.hwnd == hwnd { w.mouse_buttons |= 2; }
                    }
                }
                0
            }
            WM_RBUTTONUP => {
                if let Ok(mut st) = state().try_lock() {
                    for w in st.windows.iter_mut().flatten() {
                        if w.hwnd == hwnd { w.mouse_buttons &= !2; }
                    }
                }
                0
            }
            WM_MOUSEWHEEL => {
                let raw = ((wp >> 16) & 0xFFFF) as i16 as i32;
                let steps = if raw == 0 { 0 } else if raw.abs() < 120 { raw.signum() } else { raw / 120 };
                if let Ok(mut st) = state().try_lock() {
                    for w in st.windows.iter_mut().flatten() {
                        if w.hwnd == hwnd { w.wheel_delta += steps; }
                    }
                }
                0
            }
            WM_KEYDOWN => {
                if wp == (VK_F11 as usize) && (lp & (1 << 30)) == 0 {
                    if let Ok(mut st) = state().try_lock() {
                        st.edge_keys[VK_F11 as usize] = true;
                        for w in st.windows.iter_mut().flatten() {
                            if w.hwnd == hwnd { w.fs_toggle_pending = true; }
                        }
                    }
                    return 0;
                }
                DefWindowProcW(hwnd, msg, wp, lp)
            }
            WM_SYSKEYDOWN => {
                if wp == 0x0D && (lp & (1 << 30)) == 0 {
                    if let Ok(mut st) = state().try_lock() {
                        st.edge_keys[VK_F11 as usize] = true;
                        for w in st.windows.iter_mut().flatten() {
                            if w.hwnd == hwnd { w.fs_toggle_pending = true; }
                        }
                    }
                    return 0;
                }
                DefWindowProcW(hwnd, msg, wp, lp)
            }
            WM_CHAR => {
                let code = wp as u32;
                if (32..=126).contains(&code) || code == 8 || code == 13 {
                    if let Some(ch) = char::from_u32(code) {
                        if let Ok(mut st) = state().try_lock() {
                            for w in st.windows.iter_mut().flatten() {
                                if w.hwnd == hwnd && w.typed_chars.len() < 64 {
                                    w.typed_chars.push(ch);
                                }
                            }
                        }
                    }
                }
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    unsafe fn get_gl_proc(name: &[u8]) -> *const c_void {
        wglGetProcAddress(name.as_ptr())
    }

    pub unsafe fn init_gpu_shader() -> Option<GlFns> {
        let p_create_shader = get_gl_proc(b"glCreateShader\0");
        let p_shader_source = get_gl_proc(b"glShaderSource\0");
        let p_compile_shader = get_gl_proc(b"glCompileShader\0");
        let p_get_shaderiv = get_gl_proc(b"glGetShaderiv\0");
        let p_delete_shader = get_gl_proc(b"glDeleteShader\0");
        let p_create_prog = get_gl_proc(b"glCreateProgram\0");
        let p_attach_shader = get_gl_proc(b"glAttachShader\0");
        let p_link_prog = get_gl_proc(b"glLinkProgram\0");
        let p_get_progiv = get_gl_proc(b"glGetProgramiv\0");
        let p_use_prog = get_gl_proc(b"glUseProgram\0");
        let p_delete_prog = get_gl_proc(b"glDeleteProgram\0");
        let p_get_uniform = get_gl_proc(b"glGetUniformLocation\0");
        let p_u1f = get_gl_proc(b"glUniform1f\0");
        let p_u2f = get_gl_proc(b"glUniform2f\0");
        let p_u1i = get_gl_proc(b"glUniform1i\0");

        if p_create_shader.is_null()
            || p_shader_source.is_null()
            || p_compile_shader.is_null()
            || p_get_shaderiv.is_null()
            || p_create_prog.is_null()
            || p_attach_shader.is_null()
            || p_link_prog.is_null()
            || p_get_progiv.is_null()
            || p_use_prog.is_null()
            || p_get_uniform.is_null()
            || p_u1f.is_null()
            || p_u2f.is_null()
            || p_u1i.is_null()
        {
            return None;
        }

        let create_shader: FnCreateShader = std::mem::transmute(p_create_shader);
        let shader_source: FnShaderSource = std::mem::transmute(p_shader_source);
        let compile_shader: FnCompileShader = std::mem::transmute(p_compile_shader);
        let get_shaderiv: FnGetShaderiv = std::mem::transmute(p_get_shaderiv);
        let delete_shader: FnDeleteShader = std::mem::transmute(p_delete_shader);
        let create_program: FnCreateProgram = std::mem::transmute(p_create_prog);
        let attach_shader: FnAttachShader = std::mem::transmute(p_attach_shader);
        let link_program: FnLinkProgram = std::mem::transmute(p_link_prog);
        let get_programiv: FnGetProgramiv = std::mem::transmute(p_get_progiv);
        let use_program: FnUseProgram = std::mem::transmute(p_use_prog);
        let delete_program: FnDeleteProgram = std::mem::transmute(p_delete_prog);
        let get_uniform: FnGetUniformLocation = std::mem::transmute(p_get_uniform);
        let uniform1f: FnUniform1f = std::mem::transmute(p_u1f);
        let uniform2f: FnUniform2f = std::mem::transmute(p_u2f);
        let uniform1i: FnUniform1i = std::mem::transmute(p_u1i);

        let vs_src: &[u8] = b"#version 120\n\
            void main() {\n\
                gl_TexCoord[0] = gl_MultiTexCoord0;\n\
                gl_Position = gl_Vertex;\n\
            }\n\0";

        let fs_src: &[u8] = b"#version 120\n\
            uniform sampler2D u_tex;\n\
            uniform vec2 u_texel;\n\
            uniform float u_bloom;\n\
            uniform float u_shimmer;\n\
            uniform vec2 u_sun;\n\
            uniform float u_time;\n\
            uniform vec2 u_out_size;\n\
            float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }\n\
            vec3 denoiseEdge3x3(vec3 c, vec3 n, vec3 s, vec3 e, vec3 w, vec3 nw, vec3 ne, vec3 sw, vec3 se,\n\
                                out vec3 nmin, out vec3 nmax, out float edgeS, out float lminO, out float lmaxO, out vec2 edgeDir) {\n\
                nmin = min(min(min(c, n), min(s, e)), min(w, min(min(nw, ne), min(sw, se))));\n\
                nmax = max(max(max(c, n), max(s, e)), max(w, max(max(nw, ne), max(sw, se))));\n\
                float ln = luma(n); float ls = luma(s); float le = luma(e); float lw = luma(w); float lc = luma(c);\n\
                float lnw = luma(nw); float lne = luma(ne); float lsw = luma(sw); float lse = luma(se);\n\
                lmaxO = max(lc, max(max(ln, ls), max(le, lw)));\n\
                lminO = min(lc, min(min(ln, ls), min(le, lw)));\n\
                edgeS = max(max(abs(ln - ls), abs(le - lw)), max(abs(lnw - lse), abs(lne - lsw)));\n\
                edgeDir = vec2(-((lnw + 2.0 * ln + lne) - (lsw + 2.0 * ls + lse)),\n\
                               ((lnw + 2.0 * lw + lsw) - (lne + 2.0 * le + lse)));\n\
                float wt = 1.0;\n\
                vec3 acc = c;\n\
                float wn = exp(-dot(n - c, n - c) * 44.0) * 0.72;\n\
                float ws = exp(-dot(s - c, s - c) * 44.0) * 0.72;\n\
                float we = exp(-dot(e - c, e - c) * 44.0) * 0.72;\n\
                float ww = exp(-dot(w - c, w - c) * 44.0) * 0.72;\n\
                float wnw = exp(-dot(nw - c, nw - c) * 52.0) * 0.42;\n\
                float wne = exp(-dot(ne - c, ne - c) * 52.0) * 0.42;\n\
                float wsw = exp(-dot(sw - c, sw - c) * 52.0) * 0.42;\n\
                float wse = exp(-dot(se - c, se - c) * 52.0) * 0.42;\n\
                wt += wn + ws + we + ww + wnw + wne + wsw + wse;\n\
                acc += n * wn + s * ws + e * we + w * ww + nw * wnw + ne * wne + sw * wsw + se * wse;\n\
                return acc / wt;\n\
            }\n\
            vec3 fxaaDirCached(vec2 uv, vec3 dn, float lminO, float lmaxO, vec2 dir) {\n\
                float span = lmaxO - lminO;\n\
                if (span < 0.032) return dn;\n\
                vec2 uvMin = u_texel * 0.5;\n\
                vec2 uvMax = vec2(1.0) - uvMin;\n\
                float dirInv = 1.0 / (min(abs(dir.x), abs(dir.y)) + max(abs(dir.x), abs(dir.y)) * 0.22 + 1e-4);\n\
                vec2 dUv = clamp(dir * dirInv, vec2(-3.0), vec2(3.0)) * u_texel;\n\
                vec3 rgbA = 0.5 * (texture2D(u_tex, clamp(uv - dUv * 0.35, uvMin, uvMax)).rgb + texture2D(u_tex, clamp(uv + dUv * 0.35, uvMin, uvMax)).rgb);\n\
                vec3 rgbB = 0.5 * rgbA + 0.25 * (texture2D(u_tex, clamp(uv - dUv * 0.90, uvMin, uvMax)).rgb + texture2D(u_tex, clamp(uv + dUv * 0.90, uvMin, uvMax)).rgb);\n\
                float lb = luma(rgbB);\n\
                return (lb < lminO || lb > lmaxO) ? rgbA : mix(dn, rgbB, clamp(span * 2.1, 0.0, 0.88));\n\
            }\n\
            vec3 upscaleCatRomRcas(vec2 uv, vec3 aaCol, vec3 nbAvg, vec3 nmin, vec3 nmax, float lmin, float lmax, float edgeS) {\n\
                vec2 uvMin = u_texel * 0.5;\n\
                vec2 uvMax = vec2(1.0) - uvMin;\n\
                vec2 texPos = uv / u_texel;\n\
                vec2 centerPos = floor(texPos - 0.5) + 0.5;\n\
                vec2 f = texPos - centerPos;\n\
                vec2 f2 = f * f;\n\
                vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));\n\
                vec2 w1 = 1.0 + f2 * (-2.5 + 1.5 * f);\n\
                vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));\n\
                vec2 w3 = f2 * (-0.5 + 0.5 * f);\n\
                vec2 w12 = w1 + w2;\n\
                vec2 tc0 = (centerPos - 1.0) * u_texel;\n\
                vec2 tc3 = (centerPos + 2.0) * u_texel;\n\
                vec2 tc12 = (centerPos + w2 / max(w12, vec2(1e-4))) * u_texel;\n\
                vec3 sC = texture2D(u_tex, clamp(tc12, uvMin, uvMax)).rgb;\n\
                vec3 sL = texture2D(u_tex, clamp(vec2(tc0.x, tc12.y), uvMin, uvMax)).rgb;\n\
                vec3 sR = texture2D(u_tex, clamp(vec2(tc3.x, tc12.y), uvMin, uvMax)).rgb;\n\
                vec3 sT = texture2D(u_tex, clamp(vec2(tc12.x, tc0.y), uvMin, uvMax)).rgb;\n\
                vec3 sB = texture2D(u_tex, clamp(vec2(tc12.x, tc3.y), uvMin, uvMax)).rgb;\n\
                float cWeight = w12.x * w12.y;\n\
                float wL = w0.x * w12.y;\n\
                float wR = w3.x * w12.y;\n\
                float wT = w12.x * w0.y;\n\
                float wB = w12.x * w3.y;\n\
                float sumW = max(cWeight + wL + wR + wT + wB, 1e-4);\n\
                vec3 cr = (sC * cWeight + sL * wL + sR * wR + sT * wT + sB * wB) / sumW;\n\
                cr = clamp(cr, nmin, nmax);\n\
                vec3 rec = mix(cr, aaCol, clamp(edgeS * 2.4, 0.25, 0.88));\n\
                float amp = clamp(min(lmin, 1.0 - lmax) / max(lmax, 1e-4), 0.0, 1.0) * 0.42;\n\
                return clamp(rec + clamp(rec - nbAvg, vec3(-0.095), vec3(0.095)) * (0.34 + amp), 0.0, 1.0);\n\
            }\n\
            void main() {\n\
                vec2 uv = gl_TexCoord[0].xy;\n\
                vec2 uvMin = u_texel * 0.5;\n\
                vec2 uvMax = vec2(1.0) - uvMin;\n\
                vec2 center = vec2(0.5, 0.54);\n\
                vec2 toEdge = uv - center;\n\
                float radial = clamp(length(toEdge) * 1.35, 0.0, 1.0);\n\
                vec2 warpDir = normalize(toEdge + vec2(1e-4));\n\
                float shimmerBand = smoothstep(0.45, 0.72, uv.y) * (1.0 - smoothstep(0.88, 1.0, uv.y));\n\
                float heatOff = (u_shimmer > 0.02) ? sin(uv.y * 95.0 - u_time * 3.2) * (0.00028 * shimmerBand) : 0.0;\n\
                vec2 baseUv = clamp(uv + vec2(heatOff, 0.0) + warpDir * (u_shimmer * 0.0044 * radial * radial), uvMin, uvMax);\n\
                vec3 c = texture2D(u_tex, baseUv).rgb;\n\
                vec3 n = texture2D(u_tex, clamp(baseUv + vec2(0.0, -u_texel.y), uvMin, uvMax)).rgb;\n\
                vec3 s = texture2D(u_tex, clamp(baseUv + vec2(0.0, u_texel.y), uvMin, uvMax)).rgb;\n\
                vec3 e = texture2D(u_tex, clamp(baseUv + vec2(u_texel.x, 0.0), uvMin, uvMax)).rgb;\n\
                vec3 w = texture2D(u_tex, clamp(baseUv - vec2(u_texel.x, 0.0), uvMin, uvMax)).rgb;\n\
                vec3 nw = texture2D(u_tex, clamp(baseUv + vec2(-u_texel.x, -u_texel.y), uvMin, uvMax)).rgb;\n\
                vec3 ne = texture2D(u_tex, clamp(baseUv + vec2(u_texel.x, -u_texel.y), uvMin, uvMax)).rgb;\n\
                vec3 sw = texture2D(u_tex, clamp(baseUv + vec2(-u_texel.x, u_texel.y), uvMin, uvMax)).rgb;\n\
                vec3 se = texture2D(u_tex, clamp(baseUv + vec2(u_texel.x, u_texel.y), uvMin, uvMax)).rgb;\n\
                vec3 nmin; vec3 nmax; float edgeS; float lminO; float lmaxO; vec2 edgeDir;\n\
                vec3 dn = denoiseEdge3x3(c, n, s, e, w, nw, ne, sw, se, nmin, nmax, edgeS, lminO, lmaxO, edgeDir);\n\
                vec3 aa = fxaaDirCached(baseUv, dn, lminO, lmaxO, edgeDir);\n\
                float upScale = clamp((u_out_size.x * u_texel.x - 1.0) * 0.5, 0.0, 1.0);\n\
                vec3 base = (upScale > 0.05) ? upscaleCatRomRcas(baseUv, aa, 0.25 * (n + s + e + w), nmin, nmax, lminO, lmaxO, edgeS) : aa;\n\
                if (u_shimmer > 0.04) {\n\
                    float radSq = radial * radial;\n\
                    float mb = u_shimmer * 0.0064 * radSq;\n\
                    vec3 b1 = texture2D(u_tex, clamp(baseUv - warpDir * mb, uvMin, uvMax)).rgb;\n\
                    vec3 b2 = texture2D(u_tex, clamp(baseUv - warpDir * (mb * 2.0), uvMin, uvMax)).rgb;\n\
                    vec3 b3 = texture2D(u_tex, clamp(baseUv + warpDir * (mb * 0.55), uvMin, uvMax)).rgb;\n\
                    base = mix(base, (base + b1 + b2 + b3) * 0.25, clamp(radSq * 0.64, 0.0, 0.64));\n\
                    float chr = u_shimmer * 0.0022 * radSq;\n\
                    float rCh = texture2D(u_tex, clamp(baseUv + warpDir * chr, uvMin, uvMax)).r;\n\
                    float bCh = texture2D(u_tex, clamp(baseUv - warpDir * chr, uvMin, uvMax)).b;\n\
                    base = vec3(mix(base.r, rCh, 0.52), base.g, mix(base.b, bCh, 0.52));\n\
                }\n\
                float dither = (fract(sin(dot(uv, vec2(12.9898, 78.233)) + u_time * 0.01) * 43758.5453) - 0.5) / 255.0;\n\
                if (u_bloom < 0.0) {\n\
                    gl_FragColor = vec4(clamp(base + dither, 0.0, 1.0), 1.0);\n\
                    return;\n\
                }\n\
                vec3 col = base;\n\
                if (u_bloom > 0.01) {\n\
                    vec3 glow = vec3(0.0);\n\
                    float r1 = 2.0; float r2 = 5.5;\n\
                    for (int i = 0; i < 4; i++) {\n\
                        vec2 o1 = (i == 0) ? vec2(r1, 0.0) : ((i == 1) ? vec2(-r1, 0.0) : ((i == 2) ? vec2(0.0, r1) : vec2(0.0, -r1)));\n\
                        vec2 o2 = (i == 0) ? vec2(r2, r2) : ((i == 1) ? vec2(-r2, r2) : ((i == 2) ? vec2(r2, -r2) : vec2(-r2, -r2)));\n\
                        vec3 s1 = texture2D(u_tex, clamp(uv + o1 * u_texel, uvMin, uvMax)).rgb;\n\
                        vec3 s2 = texture2D(u_tex, clamp(uv + o2 * u_texel, uvMin, uvMax)).rgb;\n\
                        glow += s1 * (max(luma(s1) - 0.60, 0.0) * 0.20) + s2 * (max(luma(s2) - 0.52, 0.0) * 0.16);\n\
                    }\n\
                    col += glow * (0.28 + u_bloom * 0.72);\n\
                    if (u_sun.x > 0.01 || u_sun.y > 0.01) {\n\
                        vec2 rayVec = (u_sun - uv) * 0.052;\n\
                        vec2 rayUv = uv;\n\
                        vec3 rays = vec3(0.0);\n\
                        float decay = 1.0;\n\
                        for (int j = 0; j < 8; j++) {\n\
                            rayUv += rayVec;\n\
                            vec3 rs = texture2D(u_tex, clamp(rayUv, uvMin, uvMax)).rgb;\n\
                            rays += rs * (max(luma(rs) - 0.62, 0.0) * decay * 0.09);\n\
                            decay *= 0.86;\n\
                        }\n\
                        vec2 dsun = uv - u_sun; dsun.x *= 1.77778;\n\
                        float halo = exp(-length(dsun) * 4.0) * (0.18 + u_bloom * 0.30);\n\
                        vec3 sun_tint = texture2D(u_tex, clamp(u_sun, uvMin, uvMax)).rgb;\n\
                        col += rays * (0.42 + u_bloom * 0.45) + sun_tint * halo * 0.20;\n\
                    }\n\
                }\n\
                // EcstaticaHF v13.0 full hyper-focal highlight shoulder & micro-contrast before ACES\n\
                float lum = luma(col);\n\
                float hfShoulder = col.r + col.g + col.b;\n\
                col *= (1.0 + 0.055 * smoothstep(0.30, 0.88, lum)) / (1.0 + 0.018 * lum + 0.004 * hfShoulder);\n\
                col = (col * (2.51 * col + 0.032)) / (col * (2.40 * col + 0.57) + 0.10);\n\
                float vig = 1.0 - radial * radial * 0.08;\n\
                gl_FragColor = vec4(clamp(col * vig + dither, 0.0, 1.0), 1.0);\n\
            }\n\0";

        let vs = create_shader(GL_VERTEX_SHADER);
        let vs_ptr = vs_src.as_ptr();
        let vs_len = (vs_src.len() - 1) as i32;
        shader_source(vs, 1, &vs_ptr, &vs_len);
        compile_shader(vs);
        let mut ok_vs = 0i32;
        get_shaderiv(vs, GL_COMPILE_STATUS, &mut ok_vs);

        let fs = create_shader(GL_FRAGMENT_SHADER);
        let fs_ptr = fs_src.as_ptr();
        let fs_len = (fs_src.len() - 1) as i32;
        shader_source(fs, 1, &fs_ptr, &fs_len);
        compile_shader(fs);
        let mut ok_fs = 0i32;
        get_shaderiv(fs, GL_COMPILE_STATUS, &mut ok_fs);

        if ok_vs == 0 || ok_fs == 0 {
            if !p_delete_shader.is_null() {
                delete_shader(vs);
                delete_shader(fs);
            }
            return None;
        }

        let prog = create_program();
        attach_shader(prog, vs);
        attach_shader(prog, fs);
        link_program(prog);
        let mut ok_link = 0i32;
        get_programiv(prog, GL_LINK_STATUS, &mut ok_link);
        if !p_delete_shader.is_null() {
            delete_shader(vs);
            delete_shader(fs);
        }
        if ok_link == 0 {
            if !p_delete_prog.is_null() {
                delete_program(prog);
            }
            return None;
        }

        let p_swap = get_gl_proc(b"wglSwapIntervalEXT\0");
        if !p_swap.is_null() {
            let swap_fn: FnSwapInterval = std::mem::transmute(p_swap);
            swap_fn(1);
        }

        let loc_tex = get_uniform(prog, b"u_tex\0".as_ptr());
        let loc_texel = get_uniform(prog, b"u_texel\0".as_ptr());
        let loc_bloom = get_uniform(prog, b"u_bloom\0".as_ptr());
        let loc_shimmer = get_uniform(prog, b"u_shimmer\0".as_ptr());
        let loc_sun = get_uniform(prog, b"u_sun\0".as_ptr());
        let loc_time = get_uniform(prog, b"u_time\0".as_ptr());
        let loc_out_size = get_uniform(prog, b"u_out_size\0".as_ptr());

        Some(GlFns {
            use_program,
            delete_program,
            get_uniform,
            uniform1f,
            uniform2f,
            uniform1i,
            prog,
            loc_tex,
            loc_texel,
            loc_bloom,
            loc_shimmer,
            loc_sun,
            loc_time,
            loc_out_size,
        })
    }

    // Crisp 5x7 ASCII bitmap glyphs (packed 5 cols * 7 rows as 7 rows of 5-bit masks)
    #[inline(always)]
    fn glyph_row(ch: u8, row: usize) -> u8 {
        match ch {
            b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11][row],
            b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E][row],
            b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E][row],
            b'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C][row],
            b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F][row],
            b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10][row],
            b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F][row],
            b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11][row],
            b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E][row],
            b'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C][row],
            b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11][row],
            b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F][row],
            b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11][row],
            b'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11][row],
            b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E][row],
            b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10][row],
            b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D][row],
            b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11][row],
            b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E][row],
            b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04][row],
            b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E][row],
            b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04][row],
            b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11][row],
            b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11][row],
            b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04][row],
            b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F][row],
            b'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F][row],
            b'b' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E][row],
            b'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E][row],
            b'd' => [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F][row],
            b'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E][row],
            b'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08][row],
            b'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E][row],
            b'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11][row],
            b'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E][row],
            b'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C][row],
            b'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12][row],
            b'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E][row],
            b'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11][row],
            b'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11][row],
            b'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E][row],
            b'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10][row],
            b'q' => [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01][row],
            b'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10][row],
            b's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E][row],
            b't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06][row],
            b'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D][row],
            b'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04][row],
            b'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A][row],
            b'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11][row],
            b'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E][row],
            b'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F][row],
            b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E][row],
            b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E][row],
            b'2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F][row],
            b'3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E][row],
            b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02][row],
            b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E][row],
            b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E][row],
            b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08][row],
            b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E][row],
            b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C][row],
            b':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00][row],
            b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C][row],
            b',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08][row],
            b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00][row],
            b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00][row],
            b'/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10][row],
            b'|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04][row],
            b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E][row],
            b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E][row],
            b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02][row],
            b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08][row],
            b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03][row],
            b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04][row],
            b'>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10][row],
            b'<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02][row],
            b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00][row],
            b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F][row],
            b'*' => [0x00, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x00][row],
            b'^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00][row],
            b'?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04][row],
            b'@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E][row],
            b'#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00][row],
            b'$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04][row],
            b'&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D][row],
            b';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08][row],
            b'\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00][row],
            b'"' => [0x0A, 0x0A, 0x14, 0x00, 0x00, 0x00, 0x00][row],
            b'\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01][row],
            b'~' => [0x00, 0x00, 0x0D, 0x12, 0x00, 0x00, 0x00][row],
            b'{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02][row],
            b'}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08][row],
            b'`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00][row],
            _ => 0,
        }
    }

    #[inline(always)]
    fn blend_hud_px(buf: &mut [u8], hw: usize, hh: usize, px: i32, py: i32, r: u8, g: u8, b: u8, a: u8) {
        if px < 0 || py < 0 || px >= hw as i32 || py >= hh as i32 || a == 0 {
            return;
        }
        let idx = ((py as usize) * hw + (px as usize)) * 4;
        let aa = a as u32;
        if aa == 255 || buf[idx + 3] == 0 {
            buf[idx] = r;
            buf[idx + 1] = g;
            buf[idx + 2] = b;
            buf[idx + 3] = a;
        } else {
            let inv = 255 - aa;
            buf[idx] = ((r as u32 * aa + buf[idx] as u32 * inv) / 255) as u8;
            buf[idx + 1] = ((g as u32 * aa + buf[idx + 1] as u32 * inv) / 255) as u8;
            buf[idx + 2] = ((b as u32 * aa + buf[idx + 2] as u32 * inv) / 255) as u8;
            buf[idx + 3] = buf[idx + 3].max(a);
        }
    }

    #[inline(always)]
    fn mark_hud_stripes(mask: &mut u64, y0: i32, y1: i32, hh: i32) {
        if y1 <= 0 || y0 >= hh { return; }
        let s0 = (y0.max(0) as usize / 32).min(63);
        let s1 = ((y1 - 1).clamp(0, hh - 1) as usize / 32).min(63);
        for s in s0..=s1 { *mask |= 1u64 << s; }
    }

    pub fn rasterize_hud(w: &mut GameWindow) -> bool {
        if !w.hud_dirty { return false; }
        w.hud_dirty = false;
        w.hud_uploaded = false;
        let hw = w.hud_w as i32;
        let hh = w.hud_h as i32;
        let row_bytes = w.hud_w * 4;
        if w.hud_stripes_prev == 0 {
            w.hud_buf.fill(0);
        } else {
            for s in 0..64 {
                if (w.hud_stripes_prev & (1u64 << s)) != 0 {
                    let y0 = s * 32;
                    if y0 < w.hud_h {
                        let y1 = ((s + 1) * 32).min(w.hud_h);
                        w.hud_buf[y0 * row_bytes..y1 * row_bytes].fill(0);
                    }
                }
            }
        }
        let mut cur_mask: u64 = 0;
        for rc in &w.hud_rects {
            let x0 = rc.x.max(0);
            let y0 = rc.y.max(0);
            let x1 = (rc.x + rc.w).min(hw);
            let y1 = (rc.y + rc.h).min(hh);
            mark_hud_stripes(&mut cur_mask, y0, y1, hh);
            let a = rc.a as u32;
            let inv_a = 255u32.saturating_sub(a);
            for py in y0..y1 {
                let row_off = (py as usize) * w.hud_w;
                for px in x0..x1 {
                    let idx = (row_off + px as usize) * 4;
                    if a == 255 || w.hud_buf[idx + 3] == 0 {
                        w.hud_buf[idx] = rc.r;
                        w.hud_buf[idx + 1] = rc.g;
                        w.hud_buf[idx + 2] = rc.b;
                        w.hud_buf[idx + 3] = rc.a;
                    } else {
                        w.hud_buf[idx] = ((rc.r as u32 * a + w.hud_buf[idx] as u32 * inv_a) / 255) as u8;
                        w.hud_buf[idx + 1] = ((rc.g as u32 * a + w.hud_buf[idx + 1] as u32 * inv_a) / 255) as u8;
                        w.hud_buf[idx + 2] = ((rc.b as u32 * a + w.hud_buf[idx + 2] as u32 * inv_a) / 255) as u8;
                        w.hud_buf[idx + 3] = w.hud_buf[idx + 3].max(rc.a);
                    }
                }
            }
            if rc.a < 230 && rc.w >= 40 && rc.h >= 24 && x1 > x0 && y1 > y0 {
                let bx1 = x1 - 1;
                let by1 = y1 - 1;
                for px in x0..x1 {
                    let top_idx = (y0 as usize * w.hud_w + px as usize) * 4;
                    w.hud_buf[top_idx] = w.hud_buf[top_idx].saturating_add(75);
                    w.hud_buf[top_idx + 1] = w.hud_buf[top_idx + 1].saturating_add(85);
                    w.hud_buf[top_idx + 2] = w.hud_buf[top_idx + 2].saturating_add(95);
                    w.hud_buf[top_idx + 3] = w.hud_buf[top_idx + 3].max(210);
                    let bot_idx = (by1 as usize * w.hud_w + px as usize) * 4;
                    w.hud_buf[bot_idx] = w.hud_buf[bot_idx].saturating_add(35);
                    w.hud_buf[bot_idx + 1] = w.hud_buf[bot_idx + 1].saturating_add(45);
                    w.hud_buf[bot_idx + 2] = w.hud_buf[bot_idx + 2].saturating_add(60);
                }
                for py in y0..y1 {
                    let l_idx = (py as usize * w.hud_w + x0 as usize) * 4;
                    w.hud_buf[l_idx] = w.hud_buf[l_idx].saturating_add(65);
                    w.hud_buf[l_idx + 1] = w.hud_buf[l_idx + 1].saturating_add(75);
                    w.hud_buf[l_idx + 2] = w.hud_buf[l_idx + 2].saturating_add(85);
                    let r_idx = (py as usize * w.hud_w + bx1 as usize) * 4;
                    w.hud_buf[r_idx] = w.hud_buf[r_idx].saturating_add(35);
                    w.hud_buf[r_idx + 1] = w.hud_buf[r_idx + 1].saturating_add(45);
                    w.hud_buf[r_idx + 2] = w.hud_buf[r_idx + 2].saturating_add(60);
                }
            }
        }
        for lc in &w.hud_lines {
            mark_hud_stripes(&mut cur_mask, lc.y0.min(lc.y1), lc.y0.max(lc.y1) + 1, hh);
            let mut x = lc.x0;
            let mut y = lc.y0;
            let dx = (lc.x1 - lc.x0).abs();
            let sx = if lc.x0 < lc.x1 { 1 } else { -1 };
            let dy = -(lc.y1 - lc.y0).abs();
            let sy = if lc.y0 < lc.y1 { 1 } else { -1 };
            let mut err = dx + dy;
            let max_steps = dx - dy + 2;
            for _ in 0..max_steps {
                blend_hud_px(&mut w.hud_buf, w.hud_w, w.hud_h, x, y, lc.r, lc.g, lc.b, lc.a);
                if x == lc.x1 && y == lc.y1 { break; }
                let e2 = 2 * err;
                if e2 >= dy { err += dy; x += sx; }
                if e2 <= dx { err += dx; y += sy; }
            }
        }
        for cc in &w.hud_circles {
            let rad = cc.rad.clamp(0, 256);
            mark_hud_stripes(&mut cur_mask, cc.cy - rad, cc.cy + rad + 1, hh);
            let r2 = rad * rad;
            let y0 = (cc.cy - rad).max(0);
            let y1 = (cc.cy + rad + 1).min(hh);
            let x0 = (cc.cx - rad).max(0);
            let x1 = (cc.cx + rad + 1).min(hw);
            for py in y0..y1 {
                let dy = py - cc.cy;
                let dy2 = dy * dy;
                for px in x0..x1 {
                    let dx = px - cc.cx;
                    if dx * dx + dy2 <= r2 {
                        blend_hud_px(&mut w.hud_buf, w.hud_w, w.hud_h, px, py, cc.r, cc.g, cc.b, cc.a);
                    }
                }
            }
        }
        for tc in &w.hud_texts {
            let sc = tc.scale.max(1);
            mark_hud_stripes(&mut cur_mask, tc.y, tc.y + 7 * sc + 2, hh);
            let mut cx = tc.x;
            for b in tc.text.bytes() {
                if b >= 33 && b <= 126 {
                    for gr in 0..7 {
                        let mask = glyph_row(b, gr);
                        if mask == 0 { continue; }
                        for gc in 0..5 {
                            if (mask & (1 << (4 - gc))) != 0 {
                                for sy in 0..sc {
                                    let py = tc.y + (gr as i32) * sc + sy;
                                    if py >= 0 && py < hh {
                                        for sx in 0..sc {
                                            let px = cx + (gc as i32) * sc + sx;
                                            if px >= 0 && px < hw {
                                                if px + 1 < hw && py + 1 < hh {
                                                    let sh_i = (((py + 1) as usize) * w.hud_w + ((px + 1) as usize)) * 4;
                                                    w.hud_buf[sh_i] = 8;
                                                    w.hud_buf[sh_i + 1] = 12;
                                                    w.hud_buf[sh_i + 2] = 20;
                                                    w.hud_buf[sh_i + 3] = 200;
                                                }
                                                let idx = ((py as usize) * w.hud_w + (px as usize)) * 4;
                                                w.hud_buf[idx] = tc.r;
                                                w.hud_buf[idx + 1] = tc.g;
                                                w.hud_buf[idx + 2] = tc.b;
                                                w.hud_buf[idx + 3] = 255;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                cx += 6 * sc;
            }
        }
        w.hud_stripes_cur = w.hud_stripes_prev | cur_mask;
        w.hud_stripes_prev = cur_mask;
        true
    }
}

fn game_create(title: &str, w: i64, h: i64, hidden: bool) -> i64 {
    use sc_game_ffi::*;
    let cw = (w.max(320) as i32).min(1920);
    let ch = (h.max(200) as i32).min(1080);
    let hud_w = (cw as usize).clamp(640, 1920);
    let hud_h = (ch as usize).clamp(360, 1080);

    if hidden {
        unsafe { let _ = AttachConsole(ATTACH_PARENT_PROCESS); }
        let mut st = state().lock().unwrap();
        let id = st.windows.len() as i64;
        st.windows.push(Some(GameWindow {
            hwnd: 0,
            hdc: 0,
            hglrc: 0,
            hidden: true,
            alive: true,
            client_w: cw,
            client_h: ch,
            fullscreen: false,
            saved_rect: Rect { left: 0, top: 0, right: cw, bottom: ch },
            tex_world: 0,
            tex_w: 0,
            tex_h: 0,
            tex_hud: 0,
            hud_w,
            hud_h,
            hud_buf: vec![0u8; hud_w * hud_h * 4],
            hud_rects: Vec::with_capacity(64),
            hud_lines: Vec::with_capacity(64),
            hud_circles: Vec::with_capacity(32),
            hud_texts: Vec::with_capacity(64),
            hud_dirty: false,
            hud_uploaded: false,
            fs_toggle_pending: false,
            hud_stripes_prev: 0,
            hud_stripes_cur: 0,
            gdi_scratch: Vec::new(),
            gl_fns: None,
            gpu_label: "CPU Headless Smoke Mode".into(),
            t0: std::time::Instant::now(),
            click_x: -1,
            click_y: -1,
            mouse_x: -1,
            mouse_y: -1,
            mouse_buttons: 0,
            wheel_delta: 0,
            typed_chars: String::new(),
        }));
        return id;
    }

    unsafe {
        let _ = SetProcessDPIAware();
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls = to_wide("StackCHoverKartWnd");
        {
            let mut st = state().lock().unwrap();
            if !st.class_registered {
                let wc = WndClassW {
                    style: CS_OWNDC | CS_HREDRAW | CS_VREDRAW,
                    lpfn_wnd_proc: Some(wnd_proc),
                    cb_cls_extra: 0,
                    cb_wnd_extra: 0,
                    h_instance: hinst,
                    h_icon: 0,
                    h_cursor: LoadCursorW(0, 32512),
                    hbr_background: 0,
                    lpsz_menu_name: std::ptr::null(),
                    lpsz_class_name: cls.as_ptr(),
                };
                RegisterClassW(&wc);
                st.class_registered = true;
            }
        }

        let mut rc = Rect { left: 0, top: 0, right: cw.min(1032), bottom: ch.min(580) };
        AdjustWindowRect(&mut rc, WS_OVERLAPPEDWINDOW, 0);
        let win_w = rc.right - rc.left;
        let win_h = rc.bottom - rc.top;
        let sw = GetSystemMetrics(SM_CXSCREEN).max(win_w);
        let sh = GetSystemMetrics(SM_CYSCREEN).max(win_h);
        let wx = ((sw - win_w) / 2).max(0);
        let wy = ((sh - win_h) / 2).max(0);
        let want_fs = (cw >= 1920 && ch >= 1080) || std::env::var("SAE_FULLSCREEN").as_deref() == Ok("1");
        let (init_style, init_x, init_y, init_w, init_h, init_cw, init_ch) = if want_fs {
            (WS_POPUP | WS_VISIBLE, 0, 0, sw, sh, sw, sh)
        } else {
            let mut rc2 = Rect { left: 0, top: 0, right: cw, bottom: ch };
            AdjustWindowRect(&mut rc2, WS_OVERLAPPEDWINDOW, 0);
            let ww = rc2.right - rc2.left;
            let wh = rc2.bottom - rc2.top;
            (WS_OVERLAPPEDWINDOW | WS_VISIBLE, ((sw - ww) / 2).max(0), ((sh - wh) / 2).max(0), ww, wh, cw, ch)
        };

        let wtitle = to_wide(title);
        let hwnd = CreateWindowExW(
            0,
            cls.as_ptr(),
            wtitle.as_ptr(),
            init_style,
            init_x,
            init_y,
            init_w,
            init_h,
            0,
            0,
            hinst,
            std::ptr::null_mut(),
        );
        if hwnd == 0 {
            return -1;
        }
        if let Ok(icon_path) = std::env::var("SAE_ICON_BMP") {
            if let Ok(bytes) = std::fs::read(&icon_path) {
                if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
                    let off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
                    let iw = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs() as usize;
                    let ih_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
                    let ih = ih_raw.unsigned_abs() as usize;
                    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
                    if iw > 0 && ih > 0 && iw <= 256 && ih <= 256 && (bpp == 24 || bpp == 32) {
                        let ch = bpp / 8;
                        let row_bytes = (iw * ch + 3) & !3;
                        let mut bgra = vec![255u8; iw * ih * 4];
                        for ry in 0..ih {
                            let src_y = if ih_raw > 0 { ih - 1 - ry } else { ry };
                            let src_row = off + src_y * row_bytes;
                            if src_row + iw * ch > bytes.len() { break; }
                            for rx in 0..iw {
                                let s = src_row + rx * ch;
                                let d = (ry * iw + rx) * 4;
                                bgra[d] = bytes[s]; bgra[d + 1] = bytes[s + 1]; bgra[d + 2] = bytes[s + 2];
                                bgra[d + 3] = if ch == 4 { bytes[s + 3] } else { 255 };
                            }
                        }
                        let hc = CreateBitmap(iw as i32, ih as i32, 1, 32, bgra.as_ptr() as *const std::ffi::c_void);
                        let mask_bits = vec![0u8; (((iw + 15) / 16) * 2) * ih];
                        let hm = CreateBitmap(iw as i32, ih as i32, 1, 1, mask_bits.as_ptr() as *const std::ffi::c_void);
                        if hc != 0 && hm != 0 {
                            let ii = GameIconInfo { f_icon: 1, x_hotspot: 0, y_hotspot: 0, hbm_mask: hm, hbm_color: hc };
                            let hi = CreateIconIndirect(&ii);
                            if hi != 0 {
                                SendMessageW(hwnd, 0x0080, 0, hi);
                                SendMessageW(hwnd, 0x0080, 1, hi);
                            }
                        }
                        if hc != 0 { DeleteObject(hc); }
                        if hm != 0 { DeleteObject(hm); }
                    }
                }
            }
        }
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);

        let hdc = GetDC(hwnd);
        let pfd = PixelFormatDescriptor {
            n_size: std::mem::size_of::<PixelFormatDescriptor>() as u16,
            n_version: 1,
            dw_flags: PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
            i_pixel_type: PFD_TYPE_RGBA,
            c_color_bits: 32,
            c_red_bits: 0, c_red_shift: 0,
            c_green_bits: 0, c_green_shift: 0,
            c_blue_bits: 0, c_blue_shift: 0,
            c_alpha_bits: 8, c_alpha_shift: 0,
            c_accum_bits: 0, c_accum_red_bits: 0, c_accum_green_bits: 0, c_accum_blue_bits: 0, c_accum_alpha_bits: 0,
            c_depth_bits: 0, c_stencil_bits: 0, c_aux_buffers: 0,
            i_layer_type: PFD_MAIN_PLANE,
            b_reserved: 0, dw_layer_mask: 0, dw_visible_mask: 0, dw_damage_mask: 0,
        };
        let pf = ChoosePixelFormat(hdc, &pfd);
        let mut hglrc = 0isize;
        let mut tex_world = 0u32;
        let mut tex_hud = 0u32;
        let mut gl_fns = None;
        let mut gpu_label = "CPU/GDI Fallback".to_string();

        if pf != 0 && SetPixelFormat(hdc, pf, &pfd) != 0 {
            hglrc = wglCreateContext(hdc);
            if hglrc != 0 && wglMakeCurrent(hdc, hglrc) != 0 {
                // Guarantee zero-tear VSync regardless of fixed-function or shader path
                let p_swap = wglGetProcAddress(b"wglSwapIntervalEXT\0".as_ptr());
                if !p_swap.is_null() {
                    let swap_fn: FnSwapInterval = std::mem::transmute(p_swap);
                    let _ = swap_fn(1);
                }
                let rend_ptr = glGetString(0x1F01); // GL_RENDERER
                let rend = if !rend_ptr.is_null() {
                    std::ffi::CStr::from_ptr(rend_ptr as *const i8).to_string_lossy().into_owned()
                } else {
                    "OpenGL".into()
                };
                glGenTextures(1, &mut tex_world);
                glBindTexture(GL_TEXTURE_2D, tex_world);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

                glGenTextures(1, &mut tex_hud);
                glBindTexture(GL_TEXTURE_2D, tex_hud);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                let init_hud = vec![0u8; hud_w * hud_h * 4];
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA as i32, hud_w as i32, hud_h as i32, 0, GL_RGBA, GL_UNSIGNED_BYTE, init_hud.as_ptr());

                gl_fns = init_gpu_shader();
                if gl_fns.is_some() {
                    gpu_label = format!("GLSL Boost ({})", rend);
                } else {
                    gpu_label = format!("OpenGL Fixed ({})", rend);
                }
            }
        }

        let mut st = state().lock().unwrap();
        let id = st.windows.len() as i64;
        st.windows.push(Some(GameWindow {
            hwnd,
            hdc,
            hglrc,
            hidden: false,
            alive: true,
            client_w: init_cw,
            client_h: init_ch,
            fullscreen: want_fs,
            saved_rect: Rect { left: wx, top: wy, right: wx + win_w, bottom: wy + win_h },
            tex_world,
            tex_w: 0,
            tex_h: 0,
            tex_hud,
            hud_w,
            hud_h,
            hud_buf: vec![0u8; hud_w * hud_h * 4],
            hud_rects: Vec::with_capacity(64),
            hud_lines: Vec::with_capacity(64),
            hud_circles: Vec::with_capacity(32),
            hud_texts: Vec::with_capacity(64),
            hud_dirty: false,
            hud_uploaded: false,
            fs_toggle_pending: false,
            hud_stripes_prev: 0,
            hud_stripes_cur: 0,
            gdi_scratch: Vec::new(),
            gl_fns,
            gpu_label,
            t0: std::time::Instant::now(),
            click_x: -1,
            click_y: -1,
            mouse_x: -1,
            mouse_y: -1,
            mouse_buttons: 0,
            wheel_delta: 0,
            typed_chars: String::new(),
        }));
        id
    }
}

fn game_poll(win: i64) -> i64 {
    use sc_game_ffi::*;
    let (hwnd, hidden, alive_now) = {
        let mut st = state().lock().unwrap();
        let Some(Some(w)) = st.windows.get_mut(win as usize) else { return 0; };
        w.click_x = -1;
        w.click_y = -1;
        w.wheel_delta = 0;
        w.typed_chars.clear();
        (w.hwnd, w.hidden, w.alive)
    };
    if !alive_now {
        return 0;
    }
    if hidden {
        return 1;
    }
    let mut quit_seen = false;
    unsafe {
        let mut msg: Msg = std::mem::zeroed();
        while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
            if msg.message == WM_QUIT {
                quit_seen = true;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if IsWindow(hwnd) == 0 {
            quit_seen = true;
        }
        let focused = GetForegroundWindow() == hwnd;
        let toggle_args = {
            let mut st = state().lock().unwrap();
            let mut tog_fs = false;
            for vk in 1..255usize {
                let down = focused && (GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0;
                st.edge_keys[vk] = down && !st.prev_keys[vk];
                st.prev_keys[vk] = down;
                if vk == (VK_F11 as usize) && st.edge_keys[vk] {
                    tog_fs = true;
                }
            }
            if let Some(Some(ref mut w)) = st.windows.get_mut(win as usize) {
                if w.fs_toggle_pending {
                    tog_fs = true;
                    w.fs_toggle_pending = false;
                }
                if tog_fs && !w.hidden && w.hwnd != 0 {
                    Some((w.hwnd, w.fullscreen, w.saved_rect.left, w.saved_rect.top, w.saved_rect.right, w.saved_rect.bottom))
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some((w_hwnd, was_fs, s_l, s_t, s_r, s_b)) = toggle_args {
            let mut new_saved = Rect { left: s_l, top: s_t, right: s_r, bottom: s_b };
            let new_fs;
            if !was_fs {
                let _ = GetWindowRect(w_hwnd, &mut new_saved);
                let mut mx = 0i32;
                let mut my = 0i32;
                let mut mw = GetSystemMetrics(SM_CXSCREEN).max(640);
                let mut mh = GetSystemMetrics(SM_CYSCREEN).max(360);
                let hmon = MonitorFromWindow(w_hwnd, MONITOR_DEFAULTTONEAREST);
                if hmon != 0 {
                    let mut mi: MonitorInfo = std::mem::zeroed();
                    mi.cb_size = std::mem::size_of::<MonitorInfo>() as u32;
                    if GetMonitorInfoW(hmon, &mut mi) != 0 {
                        mx = mi.rc_monitor.left;
                        my = mi.rc_monitor.top;
                        mw = (mi.rc_monitor.right - mi.rc_monitor.left).max(640);
                        mh = (mi.rc_monitor.bottom - mi.rc_monitor.top).max(360);
                    }
                }
                SetWindowLongW(w_hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as i32);
                SetWindowPos(w_hwnd, 0, mx, my, mw, mh, SWP_FRAMECHANGED | SWP_SHOWWINDOW);
                new_fs = true;
            } else {
                SetWindowLongW(w_hwnd, GWL_STYLE, (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as i32);
                let rw = (s_r - s_l).max(640);
                let rh = (s_b - s_t).max(360);
                SetWindowPos(w_hwnd, 0, s_l, s_t, rw, rh, SWP_FRAMECHANGED | SWP_SHOWWINDOW);
                new_fs = false;
            }
            let mut cr = Rect { left: 0, top: 0, right: 0, bottom: 0 };
            let _ = GetClientRect(w_hwnd, &mut cr);
            let mut st = state().lock().unwrap();
            if let Some(Some(ref mut w)) = st.windows.get_mut(win as usize) {
                w.fullscreen = new_fs;
                w.saved_rect = new_saved;
                w.client_w = (cr.right - cr.left).max(1);
                w.client_h = (cr.bottom - cr.top).max(1);
            }
        }
        let mut st = state().lock().unwrap();
        if quit_seen {
            if let Some(Some(w)) = st.windows.get_mut(win as usize) {
                w.alive = false;
            }
            return 0;
        }
        st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| if w.alive { 1 } else { 0 }).unwrap_or(0)
    }
}

fn game_key_down(vk: i64) -> bool {
    let idx = vk as usize;
    if idx >= 256 { return false; }
    let has_focus = {
        let fg = unsafe { sc_game_ffi::GetForegroundWindow() };
        let st = sc_game_ffi::state().lock().unwrap();
        let any_vis = st.windows.iter().flatten().any(|w| !w.hidden && w.hwnd != 0);
        !any_vis || st.windows.iter().flatten().any(|w| !w.hidden && w.hwnd == fg)
    };
    if !has_focus { return false; }
    unsafe { (sc_game_ffi::GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0 }
}

fn game_key_pressed(vk: i64) -> bool {
    let idx = vk as usize;
    if idx >= 256 { return false; }
    let st = sc_game_ffi::state().lock().unwrap();
    st.edge_keys[idx]
}

fn game_mouse_click_x(win: i64) -> i64 {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.click_x as i64).unwrap_or(-1)
}

fn game_mouse_click_y(win: i64) -> i64 {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.click_y as i64).unwrap_or(-1)
}

fn game_mouse_x(win: i64) -> i64 {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.mouse_x as i64).unwrap_or(-1)
}

fn game_mouse_y(win: i64) -> i64 {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.mouse_y as i64).unwrap_or(-1)
}

fn game_mouse_buttons(win: i64) -> i64 {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.mouse_buttons as i64).unwrap_or(0)
}

fn game_mouse_wheel(win: i64) -> i64 {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.wheel_delta as i64).unwrap_or(0)
}

fn game_joy_connected(idx: i64) -> bool {
    sc_game_ffi::poll_joy_raw(idx).0
}

fn game_joy_axis(idx: i64, axis: i64) -> f64 {
    if axis < 0 || axis >= 6 {
        return 0.0;
    }
    let (conn, axes, _) = sc_game_ffi::poll_joy_raw(idx);
    if conn { axes[axis as usize] } else { 0.0 }
}

fn game_joy_buttons(idx: i64) -> i64 {
    sc_game_ffi::poll_joy_raw(idx).2
}

fn game_text_input(win: i64) -> String {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.typed_chars.clone()).unwrap_or_default()
}

fn game_win_width(win: i64) -> i64 {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.hud_w as i64).unwrap_or(0)
}

fn game_win_height(win: i64) -> i64 {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.hud_h as i64).unwrap_or(0)
}

fn game_clipboard_get() -> String {
    let (any_hidden, owner_hwnd) = {
        let st = sc_game_ffi::state().lock().unwrap();
        let hid = st.windows.iter().flatten().any(|w| w.hidden);
        let hwnd = st.windows.iter().flatten().find(|w| !w.hidden && w.hwnd != 0).map(|w| w.hwnd).unwrap_or(0);
        (hid, hwnd)
    };
    if any_hidden {
        return String::new();
    }
    unsafe {
        let mut opened = false;
        for _ in 0..8 {
            if sc_game_ffi::OpenClipboard(owner_hwnd) != 0 {
                opened = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if !opened {
            return String::new();
        }
        let mut out = String::new();
        let h = sc_game_ffi::GetClipboardData(13);
        if h != 0 {
            let p = sc_game_ffi::GlobalLock(h) as *const u16;
            if !p.is_null() {
                let mut units = Vec::new();
                let mut i = 0usize;
                while i < 65536 {
                    let u = *p.add(i);
                    if u == 0 { break; }
                    units.push(u);
                    i += 1;
                }
                out = String::from_utf16_lossy(&units);
                let _ = sc_game_ffi::GlobalUnlock(h);
            }
        }
        let _ = sc_game_ffi::CloseClipboard();
        out
    }
}

fn game_clipboard_set(s: &str) {
    let (any_hidden, owner_hwnd) = {
        let st = sc_game_ffi::state().lock().unwrap();
        let hid = st.windows.iter().flatten().any(|w| w.hidden);
        let hwnd = st.windows.iter().flatten().find(|w| !w.hidden && w.hwnd != 0).map(|w| w.hwnd).unwrap_or(0);
        (hid, hwnd)
    };
    if any_hidden {
        return;
    }
    let normalized = s.replace("\r\n", "\n").replace("\n", "\r\n");
    let wide = sc_game_ffi::to_wide(&normalized);
    unsafe {
        let mut opened = false;
        for _ in 0..8 {
            if sc_game_ffi::OpenClipboard(owner_hwnd) != 0 {
                opened = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if !opened {
            return;
        }
        let _ = sc_game_ffi::EmptyClipboard();
        let hm = sc_game_ffi::GlobalAlloc(0x0042, wide.len() * 2);
        if hm != 0 {
            let p = sc_game_ffi::GlobalLock(hm) as *mut u16;
            if !p.is_null() {
                std::ptr::copy_nonoverlapping(wide.as_ptr(), p, wide.len());
                let _ = sc_game_ffi::GlobalUnlock(hm);
                if sc_game_ffi::SetClipboardData(13, hm) == 0 {
                    let _ = sc_game_ffi::GlobalFree(hm);
                }
            } else {
                let _ = sc_game_ffi::GlobalFree(hm);
            }
        }
        let _ = sc_game_ffi::CloseClipboard();
    }
}

fn game_hud_begin(win: i64) {
    let mut st = sc_game_ffi::state().lock().unwrap();
    if let Some(Some(w)) = st.windows.get_mut(win as usize) {
        w.hud_rects.clear();
        w.hud_lines.clear();
        w.hud_circles.clear();
        w.hud_texts.clear();
        w.hud_dirty = true;
    }
}

fn game_hud_line(win: i64, x0: i64, y0: i64, x1: i64, y1: i64, r: i64, g: i64, b: i64, a: i64) {
    let mut st = sc_game_ffi::state().lock().unwrap();
    if let Some(Some(w)) = st.windows.get_mut(win as usize) {
        w.hud_lines.push(sc_game_ffi::HudLineCmd {
            x0: x0 as i32,
            y0: y0 as i32,
            x1: x1 as i32,
            y1: y1 as i32,
            r: r.clamp(0, 255) as u8,
            g: g.clamp(0, 255) as u8,
            b: b.clamp(0, 255) as u8,
            a: a.clamp(0, 255) as u8,
        });
        w.hud_dirty = true;
    }
}

fn game_hud_circle(win: i64, cx: i64, cy: i64, rad: i64, r: i64, g: i64, b: i64, a: i64) {
    let mut st = sc_game_ffi::state().lock().unwrap();
    if let Some(Some(w)) = st.windows.get_mut(win as usize) {
        w.hud_circles.push(sc_game_ffi::HudCircleCmd {
            cx: cx as i32,
            cy: cy as i32,
            rad: rad as i32,
            r: r.clamp(0, 255) as u8,
            g: g.clamp(0, 255) as u8,
            b: b.clamp(0, 255) as u8,
            a: a.clamp(0, 255) as u8,
        });
        w.hud_dirty = true;
    }
}

fn game_hud_rect(win: i64, x: i64, y: i64, rw: i64, rh: i64, r: i64, g: i64, b: i64, a: i64) {
    let mut st = sc_game_ffi::state().lock().unwrap();
    if let Some(Some(w)) = st.windows.get_mut(win as usize) {
        w.hud_rects.push(sc_game_ffi::HudRectCmd {
            x: x as i32,
            y: y as i32,
            w: rw as i32,
            h: rh as i32,
            r: r.clamp(0, 255) as u8,
            g: g.clamp(0, 255) as u8,
            b: b.clamp(0, 255) as u8,
            a: a.clamp(0, 255) as u8,
        });
        w.hud_dirty = true;
    }
}

fn game_hud_text(win: i64, text: &str, x: i64, y: i64, r: i64, g: i64, b: i64, scale: i64) {
    if text.is_empty() { return; }
    let mut st = sc_game_ffi::state().lock().unwrap();
    if let Some(Some(w)) = st.windows.get_mut(win as usize) {
        w.hud_texts.push(sc_game_ffi::HudTextCmd {
            x: x as i32,
            y: y as i32,
            scale: scale as i32,
            r: r.clamp(0, 255) as u8,
            g: g.clamp(0, 255) as u8,
            b: b.clamp(0, 255) as u8,
            text: text.to_string(),
        });
        w.hud_dirty = true;
    }
}

fn game_hud_end(_win: i64) {}

fn game_present(win: i64, fb: &ScImg, bloom: f64, shimmer: f64, sun_x: f64, sun_y: f64, gpu_boost: bool) -> i64 {
    use sc_game_ffi::*;
    let mut st = state().lock().unwrap();
    let Some(Some(w)) = st.windows.get_mut(win as usize) else { return 0; };
    rasterize_hud(w);
    if w.hidden || !w.alive {
        return 0;
    }

    let fw = fb.width;
    let fh = fb.height;
    let px = fb.buf();
    if fw == 0 || fh == 0 || px.len() < fw * fh * 4 {
        return 0;
    }

    unsafe {
        if w.hglrc != 0 && w.tex_world != 0 {
            wglMakeCurrent(w.hdc, w.hglrc);
            glViewport(0, 0, w.client_w.max(1), w.client_h.max(1));
            glMatrixMode(GL_PROJECTION);
            glLoadIdentity();
            glMatrixMode(GL_MODELVIEW);
            glLoadIdentity();

            glEnable(GL_TEXTURE_2D);
            glBindTexture(GL_TEXTURE_2D, w.tex_world);
            if w.tex_w != fw || w.tex_h != fh {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA as i32, fw as i32, fh as i32, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.as_ptr());
                w.tex_w = fw;
                w.tex_h = fh;
            } else {
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, fw as i32, fh as i32, GL_RGBA, GL_UNSIGNED_BYTE, px.as_ptr());
            }

            let mut used_shader = 0i64;
            if gpu_boost {
                if let Some(ref gf) = w.gl_fns {
                    (gf.use_program)(gf.prog);
                    (gf.uniform1i)(gf.loc_tex, 0);
                    (gf.uniform2f)(gf.loc_texel, 1.0 / (fw as f32), 1.0 / (fh as f32));
                    (gf.uniform1f)(gf.loc_bloom, bloom as f32);
                    (gf.uniform1f)(gf.loc_shimmer, shimmer as f32);
                    (gf.uniform2f)(gf.loc_sun, sun_x as f32, sun_y as f32);
                    if gf.loc_time >= 0 { (gf.uniform1f)(gf.loc_time, w.t0.elapsed().as_secs_f32()); }
                    if gf.loc_out_size >= 0 { (gf.uniform2f)(gf.loc_out_size, w.client_w.max(1) as f32, w.client_h.max(1) as f32); }
                    used_shader = 1;
                }
            }
            if used_shader == 0 {
                if let Some(ref gf) = w.gl_fns {
                    (gf.use_program)(0);
                }
            }

            glDisable(GL_BLEND);
            glColor4f(1.0, 1.0, 1.0, 1.0);
            glBegin(GL_QUADS);
            glTexCoord2f(0.0, 1.0); glVertex2f(-1.0, -1.0);
            glTexCoord2f(1.0, 1.0); glVertex2f(1.0, -1.0);
            glTexCoord2f(1.0, 0.0); glVertex2f(1.0, 1.0);
            glTexCoord2f(0.0, 0.0); glVertex2f(-1.0, 1.0);
            glEnd();

            if used_shader != 0 {
                if let Some(ref gf) = w.gl_fns {
                    (gf.use_program)(0);
                }
            }

            if w.tex_hud != 0 {
                glBindTexture(GL_TEXTURE_2D, w.tex_hud);
                if !w.hud_uploaded {
                    if w.hud_stripes_cur == 0 {
                        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w.hud_w as i32, w.hud_h as i32, GL_RGBA, GL_UNSIGNED_BYTE, w.hud_buf.as_ptr());
                    } else {
                        let row_bytes = w.hud_w * 4;
                        let max_s = (w.hud_h + 31) / 32;
                        let mut s = 0usize;
                        while s < max_s {
                            if (w.hud_stripes_cur & (1u64 << s)) == 0 { s += 1; continue; }
                            let s0 = s;
                            while s < max_s && (w.hud_stripes_cur & (1u64 << s)) != 0 { s += 1; }
                            let y0 = s0 * 32;
                            let y1 = (s * 32).min(w.hud_h);
                            if y1 > y0 {
                                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, y0 as i32, w.hud_w as i32, (y1 - y0) as i32, GL_RGBA, GL_UNSIGNED_BYTE, w.hud_buf[y0 * row_bytes..].as_ptr());
                            }
                        }
                    }
                    w.hud_uploaded = true;
                }
                glEnable(GL_BLEND);
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
                glColor4f(1.0, 1.0, 1.0, 1.0);
                glBegin(GL_QUADS);
                glTexCoord2f(0.0, 1.0); glVertex2f(-1.0, -1.0);
                glTexCoord2f(1.0, 1.0); glVertex2f(1.0, -1.0);
                glTexCoord2f(1.0, 0.0); glVertex2f(1.0, 1.0);
                glTexCoord2f(0.0, 0.0); glVertex2f(-1.0, 1.0);
                glEnd();
                glDisable(GL_BLEND);
            }

            SwapBuffers(w.hdc);
            return used_shader;
        }

        // GDI StretchDIBits fallback when OpenGL is unavailable (DWM-synced for zero tear + HUD blend)
        let need = fw * fh * 4;
        if w.gdi_scratch.len() != need {
            w.gdi_scratch.resize(need, 255);
        }
        for (dst, src) in w.gdi_scratch.chunks_exact_mut(4).zip(px[..need].chunks_exact(4)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = 255;
        }
        if w.hud_w > 0 && w.hud_h > 0 && w.hud_buf.len() >= w.hud_w * w.hud_h * 4 {
            for py in 0..fh {
                let hy = (py * w.hud_h) / fh;
                let hrow = hy * w.hud_w;
                let grow = py * fw;
                for px_i in 0..fw {
                    let hx = (px_i * w.hud_w) / fw;
                    let hi = (hrow + hx) * 4;
                    let ha = w.hud_buf[hi + 3] as u32;
                    if ha > 0 {
                        let gi = (grow + px_i) * 4;
                        if ha == 255 {
                            w.gdi_scratch[gi] = w.hud_buf[hi + 2];
                            w.gdi_scratch[gi + 1] = w.hud_buf[hi + 1];
                            w.gdi_scratch[gi + 2] = w.hud_buf[hi];
                        } else {
                            let inv = 255 - ha;
                            w.gdi_scratch[gi] = ((w.hud_buf[hi + 2] as u32 * ha + w.gdi_scratch[gi] as u32 * inv) / 255) as u8;
                            w.gdi_scratch[gi + 1] = ((w.hud_buf[hi + 1] as u32 * ha + w.gdi_scratch[gi + 1] as u32 * inv) / 255) as u8;
                            w.gdi_scratch[gi + 2] = ((w.hud_buf[hi] as u32 * ha + w.gdi_scratch[gi + 2] as u32 * inv) / 255) as u8;
                        }
                    }
                }
            }
        }
        dwm_flush_once();
        let bmi = BitmapInfo {
            bmi_header: BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: fw as i32,
                bi_height: -(fh as i32),
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: 0,
                bi_size_image: 0,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            },
            bmi_colors: [0],
        };
        StretchDIBits(
            w.hdc,
            0, 0, w.client_w.max(1), w.client_h.max(1),
            0, 0, fw as i32, fh as i32,
            w.gdi_scratch.as_ptr() as *const std::ffi::c_void,
            &bmi,
            DIB_RGB_COLORS,
            SRCCOPY,
        );
        0
    }
}

fn game_gpu_info(win: i64) -> String {
    let st = sc_game_ffi::state().lock().unwrap();
    st.windows.get(win as usize).and_then(|o| o.as_ref()).map(|w| w.gpu_label.clone()).unwrap_or_else(|| "None".into())
}

fn game_sleep_ms(ms: i64) {
    if ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(ms as u64));
    }
}

fn game_play_wav(path: &str, loop_flag: i64) -> i64 {
    let any_hidden = {
        let st = sc_game_ffi::state().lock().unwrap();
        st.windows.iter().flatten().any(|w| w.hidden)
    };
    if any_hidden {
        return 1;
    }
    if SC_SANDBOX_STRICT {
        match sc_sae_rt::validate_file(path) {
            Ok((mime, _, _)) if mime == "audio/wav" => {}
            _ => return 0,
        }
    }
    let wpath = sc_game_ffi::to_wide(path);
    let mut flags: u32 = 0x0002_0001 | 0x0000_0002; // SND_FILENAME | SND_ASYNC | SND_NODEFAULT
    if loop_flag != 0 {
        flags |= 0x0000_0008; // SND_LOOP
    }
    let ok = unsafe { sc_game_ffi::PlaySoundW(wpath.as_ptr(), 0, flags) };
    if ok != 0 { 1 } else { 0 }
}

static ACTIVE_GAME_WAV: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

#[allow(dead_code)]
fn game_play_wav_mem(wav: &[u8], loop_flag: i64) -> i64 {
    if wav.len() < 44 {
        return 0;
    }
    let any_hidden = {
        let st = sc_game_ffi::state().lock().unwrap();
        st.windows.iter().flatten().any(|w| w.hidden)
    };
    if any_hidden {
        return 1;
    }
    let mut flags: u32 = 0x0000_0004 | 0x0000_0001 | 0x0000_0002; // SND_MEMORY | SND_ASYNC | SND_NODEFAULT
    if loop_flag != 0 {
        flags |= 0x0000_0008; // SND_LOOP
    }
    let mut guard = ACTIVE_GAME_WAV.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { let _ = sc_game_ffi::PlaySoundW(std::ptr::null(), 0, 0); }
    guard.clear();
    guard.extend_from_slice(wav);
    let ok = unsafe { sc_game_ffi::PlaySoundW(guard.as_ptr() as *const u16, 0, flags) };
    if ok != 0 { 1 } else { 0 }
}

fn game_stop_audio() {
    let any_hidden = {
        let st = sc_game_ffi::state().lock().unwrap();
        st.windows.iter().flatten().any(|w| w.hidden)
    };
    if any_hidden {
        return;
    }
    let mut guard = ACTIVE_GAME_WAV.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { let _ = sc_game_ffi::PlaySoundW(std::ptr::null(), 0, 0); }
    guard.clear();
}

fn game_destroy(win: i64) {
    use sc_game_ffi::*;
    let mut st = state().lock().unwrap();
    if let Some(slot) = st.windows.get_mut(win as usize) {
        if let Some(w) = slot.take() {
            if !w.hidden {
                unsafe {
                    if w.hglrc != 0 {
                        if w.hdc != 0 {
                            wglMakeCurrent(w.hdc, w.hglrc);
                        }
                        if let Some(ref gf) = w.gl_fns {
                            (gf.delete_program)(gf.prog);
                        }
                        if w.tex_world != 0 { glDeleteTextures(1, &w.tex_world); }
                        if w.tex_hud != 0 { glDeleteTextures(1, &w.tex_hud); }
                        wglMakeCurrent(0, 0);
                        wglDeleteContext(w.hglrc);
                    }
                    if w.hwnd != 0 && w.hdc != 0 {
                        ReleaseDC(w.hwnd, w.hdc);
                    }
                    if w.hwnd != 0 && IsWindow(w.hwnd) != 0 {
                        DestroyWindow(w.hwnd);
                    }
                }
            }
        }
    }
}
