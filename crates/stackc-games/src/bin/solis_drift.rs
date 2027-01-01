//! Solis Drift — Calming Hover-Kart Game powered by Evolved Ecstatica Analytic Ellipsoids,
//! Hyper-Focal T-Spline Ribbons, Advanced Hyper-Focal Lighting, and Lock-Free Multi-Core Parallelism.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::env;
use std::ffi::c_void;
use std::process::ExitCode;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use stackc::ecstatica_engine::{
    CameraFrame, CpuEcstaticaRenderer, GpuPackedTextures, ParallelPool, RenderParams,
    TileGrid, FAR_VIEW_DIST, MAX_ELLIPSOIDS, SHADOW_GRID_N, TRACK_NODES,
};
use stackc::hyperfocal::{clamp_f64, write_bmp_rgba};
#[cfg(windows)]
use stackc::win_gdi_hud::blit_rgba_gdi;
use stackc::sae::{sc_sae_ai_cmd, sc_sae_env, sc_sae_profile};
use stackc_games::solis_hud::{HudAction, HudOverlay};
use stackc::solis_shaders::{
    BLUR_FS, BRIGHT_FS, COMP_FS, DOF_FS, ECSTATICA_FS, HUD_FS, HUD_VS, QUAD_VS,
};
use stackc::solis_world::{
    synth_ambient_pad_wav, synth_boost_whoosh_wav, synth_curb_scrape_wav, synth_harmony_chime_wav,
    synth_lap_fanfare_wav, GameState, InputState, CAMERA_MODE_NAMES, FOCAL_PRESETS, MOODS,
};

// ===========================================================================
// 1. Zero-Crate Win32 & WinMM FFI Bindings
// ===========================================================================

#[cfg(windows)]
mod win_ffi {
    use super::*;

    pub const WS_OVERLAPPEDWINDOW: u32 = 0x00CF0000;
    pub const WS_VISIBLE: u32 = 0x10000000;
    pub const WS_POPUP: u32 = 0x80000000;
    pub const SW_SHOW: i32 = 5;
    pub const SW_HIDE: i32 = 0;

    pub const WM_DESTROY: u32 = 0x0002;
    pub const WM_SIZE: u32 = 0x0005;
    pub const WM_KILLFOCUS: u32 = 0x0008;
    pub const WM_CLOSE: u32 = 0x0010;
    pub const WM_ERASEBKGND: u32 = 0x0014;
    pub const WM_QUIT: u32 = 0x0012;
    pub const WM_KEYDOWN: u32 = 0x0100;
    pub const WM_KEYUP: u32 = 0x0101;
    pub const WM_MOUSEMOVE: u32 = 0x0200;
    pub const WM_LBUTTONDOWN: u32 = 0x0201;
    pub const WM_LBUTTONUP: u32 = 0x0202;
    pub const WM_RBUTTONDOWN: u32 = 0x0204;
    pub const WM_MOUSEWHEEL: u32 = 0x020A;
    pub const WM_CAPTURECHANGED: u32 = 0x0215;

    pub const PM_REMOVE: u32 = 0x0001;
    pub const PFD_DRAW_TO_WINDOW: u32 = 0x00000004;
    pub const PFD_SUPPORT_OPENGL: u32 = 0x00000020;
    pub const PFD_DOUBLEBUFFER: u32 = 0x00000001;
    pub const PFD_TYPE_RGBA: u8 = 0;
    pub const PFD_MAIN_PLANE: i8 = 0;

    pub const DIB_RGB_COLORS: u32 = 0;
    pub const SRCCOPY: u32 = 0x00CC0020;
    pub const SND_ASYNC: u32 = 0x0001;
    pub const SND_NODEFAULT: u32 = 0x0002;
    pub const SND_MEMORY: u32 = 0x0004;
    pub const SND_LOOP: u32 = 0x0008;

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
        pub i_layer_type: i8,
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
        pub fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        pub fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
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
        pub fn SendMessageW(hwnd: isize, msg: u32, wParam: usize, lParam: isize) -> isize;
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

    #[link(name = "gdi32")]
    extern "system" {
        pub fn ChoosePixelFormat(hdc: isize, ppfd: *const PixelFormatDescriptor) -> i32;
        pub fn SetPixelFormat(hdc: isize, iPixelFormat: i32, ppfd: *const PixelFormatDescriptor) -> i32;
        pub fn SwapBuffers(hdc: isize) -> i32;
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
        pub fn wglDeleteContext(hglrc: isize) -> i32;
        pub fn wglMakeCurrent(hdc: isize, hglrc: isize) -> i32;
        pub fn wglGetProcAddress(lpszProc: *const u8) -> *const c_void;

        pub fn glClear(mask: u32);
        pub fn glViewport(x: i32, y: i32, w: i32, h: i32);
        pub fn glEnable(cap: u32);
        pub fn glDisable(cap: u32);
        pub fn glBlendFunc(sfactor: u32, dfactor: u32);
        pub fn glGenTextures(n: i32, textures: *mut u32);
        pub fn glDeleteTextures(n: i32, textures: *const u32);
        pub fn glBindTexture(target: u32, texture: u32);
        pub fn glTexImage2D(
            target: u32,
            level: i32,
            internalformat: i32,
            width: i32,
            height: i32,
            border: i32,
            format: u32,
            ty: u32,
            pixels: *const c_void,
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
            pixels: *const c_void,
        );
        pub fn glTexParameteri(target: u32, pname: u32, param: i32);
        pub fn glDrawArrays(mode: u32, first: i32, count: i32);
        pub fn glReadPixels(
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            format: u32,
            ty: u32,
            pixels: *mut c_void,
        );
        pub fn glPixelStorei(pname: u32, param: i32);
    }

    #[link(name = "winmm")]
    extern "system" {
        pub fn PlaySoundW(pszSound: *const u16, hmod: isize, fdwSound: u32) -> i32;
    }

    pub fn to_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }
}

#[cfg(windows)]
fn win_play_wav_loop(wav: &[u8]) {
    if wav.len() >= 44 {
        unsafe {
            let flags = win_ffi::SND_MEMORY | win_ffi::SND_ASYNC | win_ffi::SND_LOOP | win_ffi::SND_NODEFAULT;
            let _ = win_ffi::PlaySoundW(wav.as_ptr() as *const u16, 0, flags);
        }
    }
}

#[cfg(windows)]
fn win_play_wav_once(wav: &[u8]) {
    if wav.len() >= 44 {
        unsafe {
            let flags = win_ffi::SND_MEMORY | win_ffi::SND_ASYNC | win_ffi::SND_NODEFAULT;
            let _ = win_ffi::PlaySoundW(wav.as_ptr() as *const u16, 0, flags);
        }
    }
}

#[cfg(windows)]
fn win_stop_audio() {
    unsafe {
        let _ = win_ffi::PlaySoundW(std::ptr::null(), 0, 0);
    }
}

#[cfg(not(windows))]
fn win_play_wav_loop(_wav: &[u8]) {}
#[cfg(not(windows))]
fn win_play_wav_once(_wav: &[u8]) {}
#[cfg(not(windows))]
fn win_stop_audio() {}

// ===========================================================================
// 2. OpenGL 3.3 Core Analytic EcstaticaHF GPU Renderer
// ===========================================================================

#[cfg(windows)]
mod gl_solis {
    use super::*;
    use win_ffi::*;

    const GL_TEXTURE_2D: u32 = 0x0DE1;
    const GL_RGBA: u32 = 0x1908;
    const GL_RGBA8: i32 = 0x8058;
    const GL_RGBA16F: i32 = 0x881A;
    const GL_RGBA32F: i32 = 0x8814;
    const GL_HALF_FLOAT: u32 = 0x140B;
    const GL_UNSIGNED_BYTE: u32 = 0x1401;
    const GL_FLOAT: u32 = 0x1406;
    const GL_FRAMEBUFFER: u32 = 0x8D40;
    const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
    const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
    const GL_ARRAY_BUFFER: u32 = 0x8892;
    const GL_STATIC_DRAW: u32 = 0x88E4;
    const GL_VERTEX_SHADER: u32 = 0x8B31;
    const GL_FRAGMENT_SHADER: u32 = 0x8B30;
    const GL_COMPILE_STATUS: u32 = 0x8B81;
    const GL_LINK_STATUS: u32 = 0x8B82;
    const GL_ACTIVE_UNIFORMS: u32 = 0x8B86;
    const GL_TEXTURE0: u32 = 0x84C0;
    const GL_CLAMP_TO_EDGE: i32 = 0x812F;
    const GL_LINEAR: i32 = 0x2601;
    const GL_NEAREST: i32 = 0x2600;
    const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
    const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
    const GL_TEXTURE_WRAP_S: u32 = 0x2802;
    const GL_TEXTURE_WRAP_T: u32 = 0x2803;
    const GL_TRIANGLE_STRIP: u32 = 0x0005;
    const GL_DEPTH_TEST: u32 = 0x0B71;
    const GL_BLEND: u32 = 0x0BE2;
    const GL_SRC_ALPHA: u32 = 0x0302;
    const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
    const GL_UNPACK_ALIGNMENT: u32 = 0x0CF5;

    type FnCreateShader = extern "system" fn(u32) -> u32;
    type FnShaderSource = extern "system" fn(u32, i32, *const *const u8, *const i32);
    type FnCompileShader = extern "system" fn(u32);
    type FnGetShaderiv = extern "system" fn(u32, u32, *mut i32);
    type FnGetShaderInfoLog = extern "system" fn(u32, i32, *mut i32, *mut u8);
    type FnDeleteShader = extern "system" fn(u32);
    type FnCreateProgram = extern "system" fn() -> u32;
    type FnAttachShader = extern "system" fn(u32, u32);
    type FnLinkProgram = extern "system" fn(u32);
    type FnGetProgramiv = extern "system" fn(u32, u32, *mut i32);
    type FnGetProgramInfoLog = extern "system" fn(u32, i32, *mut i32, *mut u8);
    type FnUseProgram = extern "system" fn(u32);
    type FnDeleteProgram = extern "system" fn(u32);
    type FnGetActiveUniform = extern "system" fn(u32, u32, i32, *mut i32, *mut i32, *mut u32, *mut u8);
    type FnGetUniformLocation = extern "system" fn(u32, *const u8) -> i32;
    type FnUniform1i = extern "system" fn(i32, i32);
    type FnUniform1f = extern "system" fn(i32, f32);
    type FnUniform2i = extern "system" fn(i32, i32, i32);
    type FnUniform2f = extern "system" fn(i32, f32, f32);
    type FnUniform3fv = extern "system" fn(i32, i32, *const f32);
    type FnUniform4fv = extern "system" fn(i32, i32, *const f32);
    type FnGenIds = extern "system" fn(i32, *mut u32);
    type FnDeleteIds = extern "system" fn(i32, *const u32);
    type FnBindId = extern "system" fn(u32);
    type FnBindTargetId = extern "system" fn(u32, u32);
    type FnBufferData = extern "system" fn(u32, isize, *const c_void, u32);
    type FnEnableVertexAttribArray = extern "system" fn(u32);
    type FnVertexAttribPointer = extern "system" fn(u32, i32, u32, u8, i32, *const c_void);
    type FnFramebufferTex2D = extern "system" fn(u32, u32, u32, u32, i32);
    type FnCheckFbStatus = extern "system" fn(u32) -> u32;
    type FnActiveTexture = extern "system" fn(u32);
    type FnWglCreateContextAttribsARB = extern "system" fn(isize, isize, *const i32) -> isize;
    type FnWglSwapIntervalEXT = extern "system" fn(i32) -> i32;

    struct GlFns {
        create_shader: FnCreateShader,
        shader_source: FnShaderSource,
        compile_shader: FnCompileShader,
        get_shaderiv: FnGetShaderiv,
        get_shader_log: FnGetShaderInfoLog,
        delete_shader: FnDeleteShader,
        create_program: FnCreateProgram,
        attach_shader: FnAttachShader,
        link_program: FnLinkProgram,
        get_programiv: FnGetProgramiv,
        get_program_log: FnGetProgramInfoLog,
        use_program: FnUseProgram,
        delete_program: FnDeleteProgram,
        get_active_uniform: FnGetActiveUniform,
        get_uniform_location: FnGetUniformLocation,
        uniform1i: FnUniform1i,
        uniform1f: FnUniform1f,
        uniform2i: FnUniform2i,
        uniform2f: FnUniform2f,
        uniform3fv: FnUniform3fv,
        uniform4fv: FnUniform4fv,
        gen_vaos: FnGenIds,
        bind_vao: FnBindId,
        gen_buffers: FnGenIds,
        bind_buffer: FnBindTargetId,
        buffer_data: FnBufferData,
        enable_attrib: FnEnableVertexAttribArray,
        attrib_ptr: FnVertexAttribPointer,
        gen_fbos: FnGenIds,
        delete_fbos: FnDeleteIds,
        bind_fbo: FnBindTargetId,
        fbo_tex2d: FnFramebufferTex2D,
        check_fbo: FnCheckFbStatus,
        active_texture: FnActiveTexture,
    }

    macro_rules! load_fn {
        ($mod_h:expr, $ty:ty, $name:expr) => {{
            let p = stackc::hf_tspline_gpu::get_gl_proc_addr($mod_h, concat!($name, "\0").as_bytes())
                .ok_or_else(|| format!("missing_gl_proc:{}", $name))?;
            // SAFETY: `p` is non-null from `get_gl_proc_addr` and `$ty` matches the OpenGL ABI function pointer.
            std::mem::transmute::<*const c_void, $ty>(p)
        }};
    }

    impl GlFns {
        unsafe fn load() -> Result<Self, String> {
            let m = stackc::deep_hw::load_system_dll_a(b"opengl32.dll\0");
            if m == 0 {
                return Err("opengl32.dll load failed".to_string());
            }
            Ok(Self {
                create_shader: load_fn!(m, FnCreateShader, "glCreateShader"),
                shader_source: load_fn!(m, FnShaderSource, "glShaderSource"),
                compile_shader: load_fn!(m, FnCompileShader, "glCompileShader"),
                get_shaderiv: load_fn!(m, FnGetShaderiv, "glGetShaderiv"),
                get_shader_log: load_fn!(m, FnGetShaderInfoLog, "glGetShaderInfoLog"),
                delete_shader: load_fn!(m, FnDeleteShader, "glDeleteShader"),
                create_program: load_fn!(m, FnCreateProgram, "glCreateProgram"),
                attach_shader: load_fn!(m, FnAttachShader, "glAttachShader"),
                link_program: load_fn!(m, FnLinkProgram, "glLinkProgram"),
                get_programiv: load_fn!(m, FnGetProgramiv, "glGetProgramiv"),
                get_program_log: load_fn!(m, FnGetProgramInfoLog, "glGetProgramInfoLog"),
                use_program: load_fn!(m, FnUseProgram, "glUseProgram"),
                delete_program: load_fn!(m, FnDeleteProgram, "glDeleteProgram"),
                get_active_uniform: load_fn!(m, FnGetActiveUniform, "glGetActiveUniform"),
                get_uniform_location: load_fn!(m, FnGetUniformLocation, "glGetUniformLocation"),
                uniform1i: load_fn!(m, FnUniform1i, "glUniform1i"),
                uniform1f: load_fn!(m, FnUniform1f, "glUniform1f"),
                uniform2i: load_fn!(m, FnUniform2i, "glUniform2i"),
                uniform2f: load_fn!(m, FnUniform2f, "glUniform2f"),
                uniform3fv: load_fn!(m, FnUniform3fv, "glUniform3fv"),
                uniform4fv: load_fn!(m, FnUniform4fv, "glUniform4fv"),
                gen_vaos: load_fn!(m, FnGenIds, "glGenVertexArrays"),
                bind_vao: load_fn!(m, FnBindId, "glBindVertexArray"),
                gen_buffers: load_fn!(m, FnGenIds, "glGenBuffers"),
                bind_buffer: load_fn!(m, FnBindTargetId, "glBindBuffer"),
                buffer_data: load_fn!(m, FnBufferData, "glBufferData"),
                enable_attrib: load_fn!(m, FnEnableVertexAttribArray, "glEnableVertexAttribArray"),
                attrib_ptr: load_fn!(m, FnVertexAttribPointer, "glVertexAttribPointer"),
                gen_fbos: load_fn!(m, FnGenIds, "glGenFramebuffers"),
                delete_fbos: load_fn!(m, FnDeleteIds, "glDeleteFramebuffers"),
                bind_fbo: load_fn!(m, FnBindTargetId, "glBindFramebuffer"),
                fbo_tex2d: load_fn!(m, FnFramebufferTex2D, "glFramebufferTexture2D"),
                check_fbo: load_fn!(m, FnCheckFbStatus, "glCheckFramebufferStatus"),
                active_texture: load_fn!(m, FnActiveTexture, "glActiveTexture"),
            })
        }
    }

    struct Program {
        prog: u32,
        u: HashMap<String, i32>,
    }

    impl Program {
        fn loc(&self, name: &str) -> i32 {
            self.u.get(name).copied().unwrap_or(-1)
        }
    }

    struct Target {
        fbo: u32,
        tex: u32,
        w: usize,
        h: usize,
    }

    pub struct GlSolisRenderer {
        pub hwnd: isize,
        pub hdc: isize,
        pub hglrc: isize,
        gl: GlFns,
        use_fp16: bool,
        p_ecs: Program,
        p_dof: Program,
        p_bright: Program,
        p_blur: Program,
        p_comp: Program,
        p_hud: Program,
        quad_vao: u32,
        ellip_tex: u32,
        track_tex: u32,
        tile_hdr_tex: u32,
        tile_ellip_tex: u32,
        tile_track_tex: u32,
        shadow_tex: u32,
        tile_tex_w: usize,
        tile_tex_h: usize,
        hud_tex: u32,
        hud_tex_w: usize,
        hud_tex_h: usize,
        hdr: Option<Target>,
        dof: Option<Target>,
        b0: Option<Target>,
        b1: Option<Target>,
        read_fbo: Option<Target>,
        fbo_w: usize,
        fbo_h: usize,
        bw: usize,
        bh: usize,
    }

    unsafe fn make_data_tex(w: usize, h: usize) -> u32 {
        let mut tex = 0u32;
        glGenTextures(1, &mut tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w as i32, h as i32, 0, GL_RGBA, GL_FLOAT, std::ptr::null());
        tex
    }

    impl GlSolisRenderer {
        pub fn new(hwnd: isize, hinst: isize) -> Result<Self, String> {
            unsafe {
                let create_attribs = stackc::hf_tspline_gpu::query_wgl_create_context_attribs(
                    hinst as *mut c_void,
                    24,
                    8,
                );
                let hdc = GetDC(hwnd);
                if hdc == 0 {
                    return Err("GetDC_failed".into());
                }
                if let Err(e) = stackc::hf_tspline_gpu::setup_wgl_pixel_format(hdc, 24, 8) {
                    ReleaseDC(hwnd, hdc);
                    return Err(e);
                }
                let mut hglrc = 0isize;
                if let Some(f) = create_attribs {
                    const WGL_CONTEXT_MAJOR_VERSION_ARB: i32 = 0x2091;
                    const WGL_CONTEXT_MINOR_VERSION_ARB: i32 = 0x2092;
                    const WGL_CONTEXT_PROFILE_MASK_ARB: i32 = 0x9126;
                    const WGL_CONTEXT_CORE_PROFILE_BIT_ARB: i32 = 0x0001;
                    let attribs = [
                        WGL_CONTEXT_MAJOR_VERSION_ARB,
                        3,
                        WGL_CONTEXT_MINOR_VERSION_ARB,
                        3,
                        WGL_CONTEXT_PROFILE_MASK_ARB,
                        WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
                        0,
                    ];
                    hglrc = f(hdc, 0, attribs.as_ptr());
                }
                if hglrc == 0 {
                    hglrc = wglCreateContext(hdc);
                }
                if hglrc == 0 || wglMakeCurrent(hdc, hglrc) == 0 {
                    if hglrc != 0 {
                        wglDeleteContext(hglrc);
                    }
                    ReleaseDC(hwnd, hdc);
                    return Err("wglMakeCurrent_failed".into());
                }
                let p_swap = wglGetProcAddress(b"wglSwapIntervalEXT\0".as_ptr());
                let swap_addr = p_swap as usize;
                if swap_addr > 3 && swap_addr != usize::MAX {
                    // SAFETY: `p_swap` excludes WGL error sentinels (0..=3, -1) and matches `FnWglSwapIntervalEXT`.
                    let swap_ext: FnWglSwapIntervalEXT = std::mem::transmute(p_swap);
                    swap_ext(1);
                }

                let gl = match GlFns::load() {
                    Ok(g) => g,
                    Err(e) => {
                        wglMakeCurrent(0, 0);
                        wglDeleteContext(hglrc);
                        ReleaseDC(hwnd, hdc);
                        return Err(e);
                    }
                };

                let mut r = Self {
                    hwnd,
                    hdc,
                    hglrc,
                    gl,
                    use_fp16: true,
                    p_ecs: Program { prog: 0, u: HashMap::new() },
                    p_dof: Program { prog: 0, u: HashMap::new() },
                    p_bright: Program { prog: 0, u: HashMap::new() },
                    p_blur: Program { prog: 0, u: HashMap::new() },
                    p_comp: Program { prog: 0, u: HashMap::new() },
                    p_hud: Program { prog: 0, u: HashMap::new() },
                    quad_vao: 0,
                    ellip_tex: make_data_tex(8, MAX_ELLIPSOIDS),
                    track_tex: make_data_tex(TRACK_NODES, 3),
                    tile_hdr_tex: make_data_tex(4, 4),
                    tile_ellip_tex: make_data_tex(32, 4),
                    tile_track_tex: make_data_tex(16, 4),
                    shadow_tex: make_data_tex(SHADOW_GRID_N * 4, SHADOW_GRID_N),
                    tile_tex_w: 0,
                    tile_tex_h: 0,
                    hud_tex: 0,
                    hud_tex_w: 0,
                    hud_tex_h: 0,
                    hdr: None,
                    dof: None,
                    b0: None,
                    b1: None,
                    read_fbo: None,
                    fbo_w: 0,
                    fbo_h: 0,
                    bw: 64,
                    bh: 64,
                };
                glGenTextures(1, &mut r.hud_tex);
                r.p_ecs = r.link(QUAD_VS, ECSTATICA_FS)?;
                r.p_dof = r.link(QUAD_VS, DOF_FS)?;
                r.p_bright = r.link(QUAD_VS, BRIGHT_FS)?;
                r.p_blur = r.link(QUAD_VS, BLUR_FS)?;
                r.p_comp = r.link(QUAD_VS, COMP_FS)?;
                r.p_hud = r.link(HUD_VS, HUD_FS)?;
                r.quad_vao = r.build_quad();
                Ok(r)
            }
        }

        unsafe fn compile(&self, kind: u32, src: &str) -> Result<u32, String> {
            let s = (self.gl.create_shader)(kind);
            let mut bytes = src.as_bytes().to_vec();
            bytes.push(0);
            let ptr = bytes.as_ptr();
            let len = src.len() as i32;
            (self.gl.shader_source)(s, 1, &ptr, &len);
            (self.gl.compile_shader)(s);
            let mut ok = 0i32;
            (self.gl.get_shaderiv)(s, GL_COMPILE_STATUS, &mut ok);
            if ok == 0 {
                let mut buf = vec![0u8; 4096];
                let mut n = 0i32;
                (self.gl.get_shader_log)(s, buf.len() as i32, &mut n, buf.as_mut_ptr());
                (self.gl.delete_shader)(s);
                return Err(format!(
                    "shader_compile_err: {}",
                    String::from_utf8_lossy(&buf[..(n.max(0) as usize)])
                ));
            }
            Ok(s)
        }

        unsafe fn link(&self, vs: &str, fs: &str) -> Result<Program, String> {
            let v = self.compile(GL_VERTEX_SHADER, vs)?;
            let f = self.compile(GL_FRAGMENT_SHADER, fs)?;
            let p = (self.gl.create_program)();
            (self.gl.attach_shader)(p, v);
            (self.gl.attach_shader)(p, f);
            (self.gl.link_program)(p);
            (self.gl.delete_shader)(v);
            (self.gl.delete_shader)(f);
            let mut ok = 0i32;
            (self.gl.get_programiv)(p, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                let mut buf = vec![0u8; 2048];
                let mut n = 0i32;
                (self.gl.get_program_log)(p, buf.len() as i32, &mut n, buf.as_mut_ptr());
                (self.gl.delete_program)(p);
                return Err(format!(
                    "program_link_err: {}",
                    String::from_utf8_lossy(&buf[..(n.max(0) as usize)])
                ));
            }
            let mut nu = 0i32;
            (self.gl.get_programiv)(p, GL_ACTIVE_UNIFORMS, &mut nu);
            let mut u = HashMap::new();
            for i in 0..nu.max(0) as u32 {
                let mut name_buf = [0u8; 128];
                let mut nlen = 0i32;
                let mut size = 0i32;
                let mut uty = 0u32;
                (self.gl.get_active_uniform)(
                    p,
                    i,
                    128,
                    &mut nlen,
                    &mut size,
                    &mut uty,
                    name_buf.as_mut_ptr(),
                );
                if nlen > 0 {
                    name_buf[nlen as usize] = 0;
                    let loc = (self.gl.get_uniform_location)(p, name_buf.as_ptr());
                    let s = String::from_utf8_lossy(&name_buf[..nlen as usize]).into_owned();
                    u.insert(s.clone(), loc);
                    if let Some(base) = s.strip_suffix("[0]") {
                        u.insert(base.to_string(), loc);
                    }
                }
            }
            Ok(Program { prog: p, u })
        }

        unsafe fn build_quad(&self) -> u32 {
            let (mut vao, mut vb) = (0u32, 0u32);
            (self.gl.gen_vaos)(1, &mut vao);
            (self.gl.gen_buffers)(1, &mut vb);
            (self.gl.bind_vao)(vao);
            (self.gl.bind_buffer)(GL_ARRAY_BUFFER, vb);
            let verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
            (self.gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(&verts) as isize,
                verts.as_ptr() as *const c_void,
                GL_STATIC_DRAW,
            );
            (self.gl.enable_attrib)(0);
            (self.gl.attrib_ptr)(0, 2, GL_FLOAT, 0, 0, std::ptr::null());
            (self.gl.bind_vao)(0);
            vao
        }

        unsafe fn make_target(&mut self, w: usize, h: usize, fp16: bool) -> Target {
            let (mut fbo, mut tex) = (0u32, 0u32);
            (self.gl.gen_fbos)(1, &mut fbo);
            glGenTextures(1, &mut tex);
            let mut t = Target { fbo, tex, w: 0, h: 0 };
            self.size_target(&mut t, w, h, fp16);
            t
        }

        unsafe fn size_target(&mut self, t: &mut Target, w: usize, h: usize, fp16: bool) {
            (self.gl.bind_fbo)(GL_FRAMEBUFFER, t.fbo);
            glBindTexture(GL_TEXTURE_2D, t.tex);
            let ifmt = if fp16 && self.use_fp16 { GL_RGBA16F } else { GL_RGBA8 };
            let ty = if fp16 && self.use_fp16 { GL_HALF_FLOAT } else { GL_UNSIGNED_BYTE };
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                ifmt,
                w as i32,
                h as i32,
                0,
                GL_RGBA,
                ty,
                std::ptr::null(),
            );
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (self.gl.fbo_tex2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
            if fp16 && self.use_fp16 && (self.gl.check_fbo)(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
                self.use_fp16 = false;
                glTexImage2D(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA8,
                    w as i32,
                    h as i32,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    std::ptr::null(),
                );
            }
            (self.gl.bind_fbo)(GL_FRAMEBUFFER, 0);
            t.w = w;
            t.h = h;
        }

        unsafe fn ensure_fbos(&mut self, w: usize, h: usize) {
            if self.hdr.is_some() && self.fbo_w == w && self.fbo_h == h {
                return;
            }
            let bw = (w / 2).max(64);
            let bh = (h / 2).max(64);
            if self.hdr.is_none() {
                self.hdr = Some(self.make_target(w, h, true));
                self.dof = Some(self.make_target(w, h, true));
                self.b0 = Some(self.make_target(bw, bh, true));
                self.b1 = Some(self.make_target(bw, bh, true));
            } else {
                if let Some(mut hdr) = self.hdr.take() {
                    self.size_target(&mut hdr, w, h, true);
                    self.hdr = Some(hdr);
                }
                if let Some(mut dof) = self.dof.take() {
                    self.size_target(&mut dof, w, h, true);
                    self.dof = Some(dof);
                }
                if let Some(mut b0) = self.b0.take() {
                    self.size_target(&mut b0, bw, bh, true);
                    self.b0 = Some(b0);
                }
                if let Some(mut b1) = self.b1.take() {
                    self.size_target(&mut b1, bw, bh, true);
                    self.b1 = Some(b1);
                }
            }
            self.fbo_w = w;
            self.fbo_h = h;
            self.bw = bw;
            self.bh = bh;
        }

        unsafe fn upload_data(&mut self, pack: &GpuPackedTextures) {
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            glBindTexture(GL_TEXTURE_2D, self.ellip_tex);
            glTexSubImage2D(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                pack.ellip_w as i32,
                pack.ellip_h as i32,
                GL_RGBA,
                GL_FLOAT,
                pack.ellip_rgba32f.as_ptr() as *const c_void,
            );
            glBindTexture(GL_TEXTURE_2D, self.track_tex);
            glTexSubImage2D(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                pack.track_w as i32,
                pack.track_h as i32,
                GL_RGBA,
                GL_FLOAT,
                pack.track_rgba32f.as_ptr() as *const c_void,
            );
            glBindTexture(GL_TEXTURE_2D, self.shadow_tex);
            glTexSubImage2D(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                pack.shadow_w as i32,
                pack.shadow_h as i32,
                GL_RGBA,
                GL_FLOAT,
                pack.shadow_rgba32f.as_ptr() as *const c_void,
            );

            if self.tile_tex_w != pack.tile_w || self.tile_tex_h != pack.tile_h {
                self.tile_tex_w = pack.tile_w;
                self.tile_tex_h = pack.tile_h;
                glBindTexture(GL_TEXTURE_2D, self.tile_hdr_tex);
                glTexImage2D(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA32F,
                    pack.tile_w as i32,
                    pack.tile_h as i32,
                    0,
                    GL_RGBA,
                    GL_FLOAT,
                    pack.tile_hdr_rgba32f.as_ptr() as *const c_void,
                );
                glBindTexture(GL_TEXTURE_2D, self.tile_ellip_tex);
                glTexImage2D(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA32F,
                    pack.tile_ellip_w as i32,
                    pack.tile_h as i32,
                    0,
                    GL_RGBA,
                    GL_FLOAT,
                    pack.tile_ellip_rgba32f.as_ptr() as *const c_void,
                );
                glBindTexture(GL_TEXTURE_2D, self.tile_track_tex);
                glTexImage2D(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA32F,
                    pack.tile_track_w as i32,
                    pack.tile_h as i32,
                    0,
                    GL_RGBA,
                    GL_FLOAT,
                    pack.tile_track_rgba32f.as_ptr() as *const c_void,
                );
            } else {
                glBindTexture(GL_TEXTURE_2D, self.tile_hdr_tex);
                glTexSubImage2D(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    pack.tile_w as i32,
                    pack.tile_h as i32,
                    GL_RGBA,
                    GL_FLOAT,
                    pack.tile_hdr_rgba32f.as_ptr() as *const c_void,
                );
                glBindTexture(GL_TEXTURE_2D, self.tile_ellip_tex);
                glTexSubImage2D(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    pack.tile_ellip_w as i32,
                    pack.tile_h as i32,
                    GL_RGBA,
                    GL_FLOAT,
                    pack.tile_ellip_rgba32f.as_ptr() as *const c_void,
                );
                glBindTexture(GL_TEXTURE_2D, self.tile_track_tex);
                glTexSubImage2D(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    pack.tile_track_w as i32,
                    pack.tile_h as i32,
                    GL_RGBA,
                    GL_FLOAT,
                    pack.tile_track_rgba32f.as_ptr() as *const c_void,
                );
            }
        }

        pub fn render(
            &mut self,
            pool: &ParallelPool,
            game: &GameState,
            cam: &CameraFrame,
            grid: &mut TileGrid,
            pack: &mut GpuPackedTextures,
            rp: &RenderParams,
            hud: &HudOverlay,
            offscreen_target: bool,
        ) -> Option<Vec<u8>> {
            grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
            grid.bin_scene(pool, cam, &game.soa, &game.track, rp.sun_dir);
            pack.pack(&game.soa, &game.track.nodes, grid);

            let w = cam.w;
            let h = cam.h;
            unsafe {
                wglMakeCurrent(self.hdc, self.hglrc);
                self.ensure_fbos(w, h);
                self.upload_data(pack);

                glDisable(GL_DEPTH_TEST);
                glDisable(GL_BLEND);

                let (Some(hdr_t), Some(dof_t), Some(b0_t), Some(b1_t)) = (
                    self.hdr.as_ref(),
                    self.dof.as_ref(),
                    self.b0.as_ref(),
                    self.b1.as_ref(),
                ) else {
                    return None;
                };
                let hdr_fbo = hdr_t.fbo;
                let hdr_tex = hdr_t.tex;
                let dof_fbo = dof_t.fbo;
                let dof_tex = dof_t.tex;
                let b0_fbo = b0_t.fbo;
                let b0_tex = b0_t.tex;
                let b1_fbo = b1_t.fbo;
                let b1_tex = b1_t.tex;

                // Pass 1: Analytic EcstaticaHF Tile Ray-Tracing -> HDR16F + Signed CoC
                (self.gl.bind_fbo)(GL_FRAMEBUFFER, hdr_fbo);
                glViewport(0, 0, w as i32, h as i32);
                (self.gl.use_program)(self.p_ecs.prog);
                let pe = &self.p_ecs;
                (self.gl.uniform2f)(pe.loc("uRes"), w as f32, h as f32);
                (self.gl.uniform2i)(pe.loc("uTileDim"), grid.tiles_x as i32, grid.tiles_y as i32);
                (self.gl.uniform3fv)(pe.loc("uCamEye"), 1, cam.eye.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uCamFwd"), 1, cam.fwd.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uCamRight"), 1, cam.right.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uCamUp"), 1, cam.up.as_ptr());
                (self.gl.uniform1f)(pe.loc("uTanHalfFov"), cam.tan_half_fov);
                (self.gl.uniform1f)(pe.loc("uAspect"), cam.aspect);

                (self.gl.uniform1f)(pe.loc("uMoodId"), rp.mood_id as f32);
                (self.gl.uniform3fv)(pe.loc("uSunDir"), 1, rp.sun_dir.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uSunCol"), 1, rp.sun_col.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uSkyZenith"), 1, rp.sky_zenith.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uSkyHorizon"), 1, rp.sky_horizon.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uSunGlowCol"), 1, rp.sun_glow_col.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uFogCol"), 1, rp.fog_col.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uWaterShallow"), 1, rp.water_shallow.as_ptr());
                (self.gl.uniform3fv)(pe.loc("uWaterDeep"), 1, rp.water_deep.as_ptr());
                (self.gl.uniform1f)(pe.loc("uStarIntensity"), rp.star_intensity);
                (self.gl.uniform1f)(pe.loc("uFogDensity"), rp.fog_density);
                (self.gl.uniform1f)(pe.loc("uMistShafts"), rp.mist_shafts);
                (self.gl.uniform1f)(pe.loc("uEcc"), rp.ecc);
                (self.gl.uniform1f)(pe.loc("uFocus"), rp.focus);
                (self.gl.uniform1f)(pe.loc("uInvAsinhFocus"), rp.inv_asinh_focus);
                (self.gl.uniform1f)(pe.loc("uSminScale"), rp.smin_scale);
                (self.gl.uniform1f)(pe.loc("uFocalDist"), rp.focal_dist);
                (self.gl.uniform1f)(pe.loc("uApertureFstop"), rp.aperture_fstop);
                (self.gl.uniform1f)(pe.loc("uDofStrength"), rp.dof_strength);
                (self.gl.uniform1f)(pe.loc("uTime"), rp.time);
                (self.gl.uniform1f)(pe.loc("uTrackSKart"), rp.track_s_kart);
                (self.gl.uniform1f)(pe.loc("uHarmonyPulse"), rp.harmony_pulse);

                let lc = game.lanterns.len().min(8);
                let mut lpr = [[0.0_f32; 4]; 8];
                let mut lci = [[0.0_f32; 4]; 8];
                for i in 0..lc {
                    let l = &game.lanterns[i];
                    lpr[i] = [l.pos[0], l.pos[1], l.pos[2], l.radius];
                    lci[i] = [l.col[0], l.col[1], l.col[2], l.intensity];
                }
                (self.gl.uniform1i)(pe.loc("uLanternCount"), lc as i32);
                (self.gl.uniform4fv)(pe.loc("uLanternPosRad"), 8, lpr.as_ptr() as *const f32);
                (self.gl.uniform4fv)(pe.loc("uLanternColInt"), 8, lci.as_ptr() as *const f32);

                let pc = game.exhaust_plumes.len().min(12);
                let mut ppl = [[0.0_f32; 4]; 12];
                let mut pdr = [[0.0_f32; 4]; 12];
                let mut pci = [[0.0_f32; 4]; 12];
                let mut pom = [[0.0_f32; 4]; 12];
                for i in 0..pc {
                    let pl = &game.exhaust_plumes[i];
                    ppl[i] = [pl.origin[0], pl.origin[1], pl.origin[2], pl.length];
                    pdr[i] = [pl.dir[0], pl.dir[1], pl.dir[2], pl.radius];
                    pci[i] = [pl.core_col[0], pl.core_col[1], pl.core_col[2], pl.intensity];
                    pom[i] = [pl.outer_col[0], pl.outer_col[1], pl.outer_col[2], pl.mach];
                }
                (self.gl.uniform1i)(pe.loc("uPlumeCount"), pc as i32);
                (self.gl.uniform4fv)(pe.loc("uPlumePosLen"), 12, ppl.as_ptr() as *const f32);
                (self.gl.uniform4fv)(pe.loc("uPlumeDirRad"), 12, pdr.as_ptr() as *const f32);
                (self.gl.uniform4fv)(pe.loc("uPlumeColInt"), 12, pci.as_ptr() as *const f32);
                (self.gl.uniform4fv)(pe.loc("uPlumeOutMach"), 12, pom.as_ptr() as *const f32);

                let mc = game.vol_particulates.len().min(48);
                let mut mpr = [[0.0_f32; 4]; 48];
                let mut mca = [[0.0_f32; 4]; 48];
                for i in 0..mc {
                    let mt = &game.vol_particulates[i];
                    mpr[i] = [mt.pos[0], mt.pos[1], mt.pos[2], mt.radius];
                    mca[i] = [mt.col[0] * mt.temp, mt.col[1] * mt.temp, mt.col[2] * mt.temp, mt.alpha];
                }
                (self.gl.uniform1i)(pe.loc("uMoteCount"), mc as i32);
                (self.gl.uniform4fv)(pe.loc("uMotePosRad"), 48, mpr.as_ptr() as *const f32);
                (self.gl.uniform4fv)(pe.loc("uMoteColAlpha"), 48, mca.as_ptr() as *const f32);

                let texs = [
                    (0, self.ellip_tex, "uEllipTex"),
                    (1, self.track_tex, "uTrackTex"),
                    (2, self.tile_hdr_tex, "uTileHdrTex"),
                    (3, self.tile_ellip_tex, "uTileEllipTex"),
                    (4, self.tile_track_tex, "uTileTrackTex"),
                    (5, self.shadow_tex, "uShadowTex"),
                ];
                for &(unit, tid, uname) in &texs {
                    (self.gl.active_texture)(GL_TEXTURE0 + unit);
                    glBindTexture(GL_TEXTURE_2D, tid);
                    (self.gl.uniform1i)(pe.loc(uname), unit as i32);
                }

                (self.gl.bind_vao)(self.quad_vao);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                // Pass 2: Golden-Angle Hyper-Focal Bokeh DoF
                (self.gl.bind_fbo)(GL_FRAMEBUFFER, dof_fbo);
                (self.gl.use_program)(self.p_dof.prog);
                (self.gl.active_texture)(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, hdr_tex);
                (self.gl.uniform1i)(self.p_dof.loc("uHdrTex"), 0);
                (self.gl.uniform2f)(self.p_dof.loc("uTexel"), 1.0 / (w as f32), 1.0 / (h as f32));
                (self.gl.uniform1f)(self.p_dof.loc("uDofStrength"), rp.dof_strength);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                // Pass 3: Half-res Bloom extract + separable H/V Gaussian blur
                (self.gl.bind_fbo)(GL_FRAMEBUFFER, b0_fbo);
                glViewport(0, 0, self.bw as i32, self.bh as i32);
                (self.gl.use_program)(self.p_bright.prog);
                glBindTexture(GL_TEXTURE_2D, dof_tex);
                (self.gl.uniform1i)(self.p_bright.loc("uHdrTex"), 0);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                (self.gl.use_program)(self.p_blur.prog);
                (self.gl.bind_fbo)(GL_FRAMEBUFFER, b1_fbo);
                glBindTexture(GL_TEXTURE_2D, b0_tex);
                (self.gl.uniform1i)(self.p_blur.loc("uSrc"), 0);
                (self.gl.uniform2f)(self.p_blur.loc("uTexel"), 1.0 / (self.bw as f32), 0.0);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                (self.gl.bind_fbo)(GL_FRAMEBUFFER, b0_fbo);
                glBindTexture(GL_TEXTURE_2D, b1_tex);
                (self.gl.uniform2f)(self.p_blur.loc("uTexel"), 0.0, 1.0 / (self.bh as f32));
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                // Pass 4: Composite ACES + Vignette + HUD
                let final_fbo = if offscreen_target {
                    let need_new = self.read_fbo.as_ref().map_or(true, |rf| rf.w != w || rf.h != h);
                    if need_new {
                        if let Some(old) = self.read_fbo.take() {
                            (self.gl.delete_fbos)(1, &old.fbo);
                            glDeleteTextures(1, &old.tex);
                        }
                        let rf = self.make_target(w, h, false);
                        self.read_fbo = Some(rf);
                    }
                    self.read_fbo.as_ref().map(|rf| rf.fbo).unwrap_or(0)
                } else {
                    0
                };
                (self.gl.bind_fbo)(GL_FRAMEBUFFER, final_fbo);
                glViewport(0, 0, w as i32, h as i32);
                (self.gl.use_program)(self.p_comp.prog);
                (self.gl.active_texture)(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, dof_tex);
                (self.gl.uniform1i)(self.p_comp.loc("uHdrTex"), 0);
                (self.gl.active_texture)(GL_TEXTURE0 + 1);
                glBindTexture(GL_TEXTURE_2D, b0_tex);
                (self.gl.uniform1i)(self.p_comp.loc("uBloomTex"), 1);
                (self.gl.uniform1f)(self.p_comp.loc("uBloomStrength"), rp.bloom_strength);
                (self.gl.uniform1f)(self.p_comp.loc("uExposure"), rp.exposure);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                glEnable(GL_BLEND);
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
                (self.gl.active_texture)(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, self.hud_tex);
                if self.hud_tex_w != hud.w || self.hud_tex_h != hud.h {
                    glTexImage2D(
                        GL_TEXTURE_2D,
                        0,
                        GL_RGBA8,
                        hud.w as i32,
                        hud.h as i32,
                        0,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        hud.rgba.as_ptr() as *const c_void,
                    );
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                    self.hud_tex_w = hud.w;
                    self.hud_tex_h = hud.h;
                } else if hud.uploaded_gen != hud.gen {
                    glTexSubImage2D(
                        GL_TEXTURE_2D,
                        0,
                        0,
                        0,
                        hud.w as i32,
                        hud.h as i32,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        hud.rgba.as_ptr() as *const c_void,
                    );
                }
                (self.gl.use_program)(self.p_hud.prog);
                (self.gl.uniform1i)(self.p_hud.loc("uHudTex"), 0);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                glDisable(GL_BLEND);

                if offscreen_target {
                    let mut out = vec![0u8; w * h * 4];
                    glReadPixels(
                        0,
                        0,
                        w as i32,
                        h as i32,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        out.as_mut_ptr() as *mut c_void,
                    );
                    (self.gl.bind_fbo)(GL_FRAMEBUFFER, 0);
                    Some(out)
                } else {
                    SwapBuffers(self.hdc);
                    None
                }
            }
        }
    }

    impl Drop for GlSolisRenderer {
        fn drop(&mut self) {
            unsafe {
                wglMakeCurrent(0, 0);
                if self.hglrc != 0 {
                    wglDeleteContext(self.hglrc);
                }
                if self.hdc != 0 {
                    ReleaseDC(self.hwnd, self.hdc);
                }
            }
        }
    }
}

// ===========================================================================
// 3. Minimal Translucent Zen HUD Overlay (extracted to `crate::solis_hud`)
// ===========================================================================

// ===========================================================================
// 4. Lock-Free Win32 Event Queue (`WndProc` never acquires app locks)
// ===========================================================================

enum UiEvent {
    Close,
    Destroy,
    Resize(usize, usize),
    CancelDrag,
    MouseMove(i32, i32),
    LButtonDown(i32, i32),
    LButtonUp,
    RButtonDown,
    MouseWheel(i16),
    KeyDown(u8),
    KeyUp(u8),
}

thread_local! {
    static UI_EVENTS: RefCell<Vec<UiEvent>> = RefCell::new(Vec::with_capacity(64));
}

fn push_solis_ui_event(ev: UiEvent) {
    UI_EVENTS.with(|q| {
        let mut q = q.borrow_mut();
        if let UiEvent::MouseMove(x, y) = ev {
            if let Some(UiEvent::MouseMove(lx, ly)) = q.last_mut() {
                *lx = x;
                *ly = y;
                return;
            }
        }
        q.push(ev);
    });
}

struct InteractionState {
    running: bool,
    destroyed: bool,
    win_w: usize,
    win_h: usize,
    lmb_down: bool,
    captured: bool,
    drag_x: i32,
    drag_y: i32,
    keys: [bool; 256],
}

impl InteractionState {
    fn new(w: usize, h: usize) -> Self {
        Self {
            running: true,
            destroyed: false,
            win_w: w,
            win_h: h,
            lmb_down: false,
            captured: false,
            drag_x: 0,
            drag_y: 0,
            keys: [false; 256],
        }
    }

    fn current_input(&self) -> InputState {
        let up = self.keys[b'W' as usize] || self.keys[0x26];
        let dn = self.keys[b'S' as usize] || self.keys[0x28];
        let lf = self.keys[b'A' as usize] || self.keys[0x25];
        let rt = self.keys[b'D' as usize] || self.keys[0x27];
        InputState {
            throttle: if up { 1.0 } else { 0.0 },
            brake: if dn { 1.0 } else { 0.0 },
            steer: (if rt { 1.0 } else { 0.0 }) - (if lf { 1.0 } else { 0.0 }),
            boost: self.keys[0x20],
            drift: self.keys[0x10],
        }
    }
}

#[cfg(windows)]
extern "system" fn solis_wnd_proc(hwnd: isize, msg: u32, wp: usize, lp: isize) -> isize {
    use win_ffi::*;
    let lx = (lp & 0xFFFF) as i16 as i32;
    let ly = ((lp >> 16) & 0xFFFF) as i16 as i32;

    match msg {
        WM_ERASEBKGND => 1,
        WM_CLOSE => {
            push_solis_ui_event(UiEvent::Close);
            0
        }
        WM_DESTROY => {
            push_solis_ui_event(UiEvent::Destroy);
            unsafe { PostQuitMessage(0) };
            0
        }
        WM_SIZE => {
            push_solis_ui_event(UiEvent::Resize(
                (lp & 0xFFFF) as usize,
                ((lp >> 16) & 0xFFFF) as usize,
            ));
            0
        }
        WM_KILLFOCUS => {
            push_solis_ui_event(UiEvent::CancelDrag);
            0
        }
        WM_CAPTURECHANGED => {
            if lp != hwnd {
                push_solis_ui_event(UiEvent::CancelDrag);
            }
            0
        }
        WM_MOUSEMOVE => {
            push_solis_ui_event(UiEvent::MouseMove(lx, ly));
            0
        }
        WM_LBUTTONDOWN => {
            push_solis_ui_event(UiEvent::LButtonDown(lx, ly));
            0
        }
        WM_LBUTTONUP => {
            push_solis_ui_event(UiEvent::LButtonUp);
            0
        }
        WM_RBUTTONDOWN => {
            push_solis_ui_event(UiEvent::RButtonDown);
            0
        }
        WM_MOUSEWHEEL => {
            push_solis_ui_event(UiEvent::MouseWheel(((wp >> 16) as u16) as i16));
            0
        }
        WM_KEYDOWN => {
            push_solis_ui_event(UiEvent::KeyDown((wp & 0xFF) as u8));
            0
        }
        WM_KEYUP => {
            push_solis_ui_event(UiEvent::KeyUp((wp & 0xFF) as u8));
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
    }
}

#[cfg(windows)]
fn drain_ui_events(
    hwnd: isize,
    game: &mut GameState,
    hud: &HudOverlay,
    inter: &mut InteractionState,
    pad_wav: &[u8],
) -> usize {
    use win_ffi::*;
    let batch: Vec<UiEvent> = UI_EVENTS.with(|q| {
        let mut q = q.borrow_mut();
        std::mem::take(&mut *q)
    });
    let n = batch.len();
    for ev in batch {
        match ev {
            UiEvent::Close => inter.running = false,
            UiEvent::Destroy => {
                inter.destroyed = true;
                inter.lmb_down = false;
                inter.captured = false;
            }
            UiEvent::Resize(nw, nh) => {
                if nw >= 160 && nh >= 120 {
                    inter.win_w = nw;
                    inter.win_h = nh;
                    game.hud_dirty = true;
                }
            }
            UiEvent::CancelDrag => {
                inter.lmb_down = false;
                inter.captured = false;
                inter.keys = [false; 256];
            }
            UiEvent::MouseMove(lx, ly) => {
                if inter.lmb_down {
                    let dx = (lx - inter.drag_x) as f32;
                    let dy = (ly - inter.drag_y) as f32;
                    game.cam_orbit_yaw = (game.cam_orbit_yaw - dx * 0.0065).clamp(-1.8, 1.8);
                    game.cam_orbit_pitch = (game.cam_orbit_pitch + dy * 0.0045).clamp(-0.35, 0.75);
                    inter.drag_x = lx;
                    inter.drag_y = ly;
                }
            }
            UiEvent::LButtonDown(lx, ly) => {
                if let Some(act) = hud.hit_test(lx, ly) {
                    match act {
                        HudAction::NextMood => {
                            game.mood_idx = (game.mood_idx + 1) % MOODS.len();
                            game.hud_dirty = true;
                        }
                        HudAction::NextFocal => {
                            game.focal_idx = (game.focal_idx + 1) % FOCAL_PRESETS.len();
                            game.hud_dirty = true;
                        }
                        HudAction::NextCam => {
                            game.cam_mode = (game.cam_mode + 1) % CAMERA_MODE_NAMES.len();
                            game.hud_dirty = true;
                        }
                        HudAction::ToggleZen => {
                            game.zen_autopilot = !game.zen_autopilot;
                            game.hud_dirty = true;
                        }
                        HudAction::ToggleRenderer => {
                            game.use_cpu_renderer = !game.use_cpu_renderer;
                            game.hud_dirty = true;
                        }
                        HudAction::ToggleAudio => {
                            game.audio_muted = !game.audio_muted;
                            if game.audio_muted {
                                win_stop_audio();
                            } else {
                                win_play_wav_loop(pad_wav);
                            }
                            game.hud_dirty = true;
                        }
                        HudAction::ToggleHud => {
                            game.hud_visible = !game.hud_visible;
                            game.hud_dirty = true;
                        }
                    }
                } else {
                    inter.lmb_down = true;
                    inter.drag_x = lx;
                    inter.drag_y = ly;
                    if !inter.captured {
                        unsafe { SetCapture(hwnd) };
                        inter.captured = true;
                    }
                }
            }
            UiEvent::LButtonUp => {
                inter.lmb_down = false;
                if inter.captured {
                    unsafe { ReleaseCapture() };
                    inter.captured = false;
                }
            }
            UiEvent::RButtonDown => {
                game.trigger_celebration_firework();
            }
            UiEvent::MouseWheel(delta) => {
                let step = if delta > 0 { -1 } else { 1 };
                if step > 0 {
                    game.focal_idx = (game.focal_idx + 1) % FOCAL_PRESETS.len();
                } else {
                    game.focal_idx = (game.focal_idx + FOCAL_PRESETS.len() - 1) % FOCAL_PRESETS.len();
                }
                game.hud_dirty = true;
            }
            UiEvent::KeyDown(vk) => {
                let first_press = !inter.keys[vk as usize];
                inter.keys[vk as usize] = true;
                if first_press {
                    match vk {
                        27 => inter.running = false,
                        b'M' => {
                            game.mood_idx = (game.mood_idx + 1) % MOODS.len();
                            game.hud_dirty = true;
                        }
                        b'F' => {
                            game.focal_idx = (game.focal_idx + 1) % FOCAL_PRESETS.len();
                            game.hud_dirty = true;
                        }
                        b'C' => {
                            game.cam_mode = (game.cam_mode + 1) % CAMERA_MODE_NAMES.len();
                            game.cam_orbit_yaw = 0.0;
                            game.cam_orbit_pitch = 0.0;
                            game.hud_dirty = true;
                        }
                        b'Z' => {
                            game.zen_autopilot = !game.zen_autopilot;
                            game.hud_dirty = true;
                        }
                        b'R' => {
                            game.use_cpu_renderer = !game.use_cpu_renderer;
                            game.hud_dirty = true;
                        }
                        b'H' => {
                            game.hud_visible = !game.hud_visible;
                            game.hud_dirty = true;
                        }
                        b'V' => {
                            game.audio_muted = !game.audio_muted;
                            if game.audio_muted {
                                win_stop_audio();
                            } else {
                                win_play_wav_loop(pad_wav);
                            }
                            game.hud_dirty = true;
                        }
                        _ => {}
                    }
                }
            }
            UiEvent::KeyUp(vk) => {
                inter.keys[vk as usize] = false;
            }
        }
    }
    n
}

#[cfg(windows)]
fn create_game_window(w: usize, h: usize, hidden: bool) -> Result<(isize, isize), String> {
    use win_ffi::*;
    unsafe {
        let _ = SetProcessDPIAware();
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls_name = to_wide("SolisDriftEcstaticaWin32");
        let wc = WndClassW {
            style: 0x0023,
            lpfn_wnd_proc: solis_wnd_proc,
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
            "Solis Drift // Ecstatica-HF Hover-Kart Sanctuary [SAE OFFLINE]"
        } else {
            "Solis Drift // Ecstatica-HF Hover-Kart Sanctuary"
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
// 5. Benchmarks, Audits, Headless BMP Renderer & Main Loop
// ===========================================================================

fn run_parallel_benchmark(w: usize, h: usize) -> String {
    let hw = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 32);
    let mut thread_counts = vec![1usize];
    if hw >= 4 {
        thread_counts.push(4);
    }
    if hw != 1 && hw != 4 {
        thread_counts.push(hw);
    }

    let mut game = GameState::new(0, 0);
    game.step(0.016, InputState::default());
    let cam = game.camera_frame(w, h);
    let rp = game.render_params(&cam);

    let mut results = Vec::new();
    let mut t1_ms = 0.0_f32;
    let mut tn_ms = 0.0_f32;
    let mut max_t = 1usize;
    let mut cull_save = 0.0_f32;
    let mut avg_et = 0.0_f32;
    let mut empty_pct = 0.0_f32;
    let mut interp4_pct = 0.0_f32;
    let mut max_tile_ms = 0.0_f32;
    let mut px_sky = 0.0_f32;
    let mut px_wtr = 0.0_f32;
    let mut px_rd = 0.0_f32;
    let mut px_el = 0.0_f32;
    let mut swar_c = 0u32;
    let mut swar_i = 0u32;
    let mut qbits = 12u8;

    for &tc in &thread_counts {
        let pool = ParallelPool::new(Some(tc));
        let mut grid = TileGrid::new(w, h);
        grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
        let mut cpu = CpuEcstaticaRenderer::new(w, h);
        // Warmup 1 frame + measure 2 frames
        let _ = cpu.render_parallel_with_tsplines(&pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, None);
        let s0 = cpu.render_parallel_with_tsplines(&pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, None);
        let s1 = cpu.render_parallel_with_tsplines(&pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, None);
        cull_save = grid.stats.cull_save_pct;
        avg_et = grid.stats.avg_ellips_tile;
        swar_c = cpu.last_tspline_stats.swar_bt_culled;
        swar_i = cpu.last_tspline_stats.swar_bt_inside;
        qbits = cpu.last_tspline_stats.quant_bits;
        empty_pct = s1.empty_tile_pct;
        interp4_pct = s1.interp4x4_pct;
        max_tile_ms = s1.max_tile_ms;
        px_sky = s1.px_sky_pct;
        px_wtr = s1.px_water_pct;
        px_rd = s1.px_road_pct;
        px_el = s1.px_ellip_pct;
        let avg = 0.5 * (s0.total_ms + s1.total_ms);
        if tc == 1 {
            t1_ms = avg;
        }
        tn_ms = avg;
        max_t = tc;
        results.push(format!("{}T={:.1}ms(bin={:.1},shade={:.1},dof={:.1},post={:.1})", tc, avg, s1.bin_ms, s1.shade_ms, s1.dof_ms, s1.post_ms));
    }
    let speedup = if tn_ms > 1e-3 { t1_ms / tn_ms } else { 1.0 };
    format!(
        "SOLIS_DRIFT_BENCH_OK|hf_suite=v15|res={}x{}|far_dist={:.0}|tsplines={}|ellips=0|tris=0|march=0|swar_bt=[{},{}]|quant_b={}|ellipsoids={}|track_nodes={}|avg_ellip_tile={:.2}|cull_save={:.1}%|empty_tiles={:.1}%|interp4x4={:.1}%|max_tile={:.2}ms|px=[sky:{:.0}%,wtr:{:.0}%,rd:{:.0}%,el:{:.0}%]|{}|speedup_{}T={:.2}x",
        w, h, FAR_VIEW_DIST, game.tsplines.count, swar_c, swar_i, qbits, game.soa.count, TRACK_NODES, avg_et, cull_save, empty_pct, interp4_pct, max_tile_ms, px_sky, px_wtr, px_rd, px_el, results.join("|"), max_t, speedup
    )
}

#[cfg(windows)]
fn run_offscreen_render(
    prefix: &str,
    mood: usize,
    cam_mode: usize,
    force_sw: bool,
    no_hud: bool,
    threads: Option<usize>,
    w: usize,
    h: usize,
) -> Result<&'static str, String> {
    let pool = ParallelPool::new(threads);
    let mut game = GameState::new(mood, cam_mode);
    game.use_cpu_renderer = force_sw;
    game.hud_visible = !no_hud;
    game.step(0.016, InputState::default());
    let cam = game.camera_frame(w, h);
    let rp = game.render_params(&cam);
    let mut grid = TileGrid::new(w, h);
    let mut hud = HudOverlay::new();
    hud.rebuild(w, h, &game, pool.thread_count());

    if !force_sw {
        if let Ok((hwnd, hinst)) = create_game_window(w, h, true) {
            if let Ok(mut gl) = gl_solis::GlSolisRenderer::new(hwnd, hinst) {
                let mut pack = GpuPackedTextures::new();
                if let Some(rgba) = gl.render(&pool, &game, &cam, &mut grid, &mut pack, &rp, &hud, true) {
                    let path = format!("{}_{}.bmp", prefix, MOODS[mood % MOODS.len()].name.to_lowercase().replace(' ', "_"));
                    write_bmp_rgba(&path, w, h, &rgba, false).map_err(|e| format!("bmp_write: {}", e))?;
                    drop(gl);
                    unsafe { win_ffi::DestroyWindow(hwnd) };
                    return Ok("opengl33_ecstatica_hf");
                }
            }
            unsafe { win_ffi::DestroyWindow(hwnd) };
        }
    }

    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
    let _ = cpu.render_parallel_with_tsplines(&pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, Some(&hud.rgba));
    let path = format!("{}_{}_cpu.bmp", prefix, MOODS[mood % MOODS.len()].name.to_lowercase().replace(' ', "_"));
    write_bmp_rgba(&path, w, h, &cpu.rgba8, true).map_err(|e| format!("bmp_write: {}", e))?;
    Ok("cpu_parallel_tiled_ecstatica_hf")
}

#[cfg(windows)]
fn run_ui_test(force_sw: bool, threads: Option<usize>) -> Result<String, String> {
    use win_ffi::*;
    let w = 960usize;
    let h = 540usize;
    let t0 = Instant::now();
    let pool = ParallelPool::new(threads);
    let (hwnd, hinst) = create_game_window(w, h, true)?;
    let mut gl_opt = if force_sw { None } else { gl_solis::GlSolisRenderer::new(hwnd, hinst).ok() };
    let mut game = GameState::new(0, 0);
    game.use_cpu_renderer = gl_opt.is_none();
    let mut hud = HudOverlay::new();
    let mut grid = TileGrid::new(w, h);
    let mut pack = GpuPackedTextures::new();
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let mut inter = InteractionState::new(w, h);
    let pad_wav = synth_ambient_pad_wav();

    let pump = |hwnd: isize, g: &mut GameState, hd: &mut HudOverlay, it: &mut InteractionState| -> usize {
        unsafe {
            let mut msg: Msg = std::mem::zeroed();
            while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    it.running = false;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        drain_ui_events(hwnd, g, hd, it, &pad_wav)
    };

    let mut events = 0usize;
    let mut frames = 0usize;
    hud.rebuild(w, h, &game, pool.thread_count());

    let lp = |x: i32, y: i32| -> isize { ((y & 0xFFFF) << 16) as isize | (x & 0xFFFF) as isize };
    unsafe {
        SendMessageW(hwnd, WM_LBUTTONDOWN, 1, lp(420, 320));
        for i in 1..=6 {
            SendMessageW(hwnd, WM_MOUSEMOVE, 1, lp(420 + i * 14, 320 - i * 4));
        }
        SendMessageW(hwnd, WM_LBUTTONUP, 0, lp(504, 296));
        SendMessageW(hwnd, WM_KEYDOWN, b'M' as usize, 0);
        SendMessageW(hwnd, WM_KEYUP, b'M' as usize, 0);
        SendMessageW(hwnd, WM_KEYDOWN, b'F' as usize, 0);
        SendMessageW(hwnd, WM_KEYUP, b'F' as usize, 0);
        SendMessageW(hwnd, WM_KEYDOWN, b'C' as usize, 0);
        SendMessageW(hwnd, WM_KEYUP, b'C' as usize, 0);
    }

    for _ in 0..8 {
        events += pump(hwnd, &mut game, &mut hud, &mut inter);
        game.step(0.016, inter.current_input());
        if game.hud_dirty {
            hud.rebuild(inter.win_w, inter.win_h, &game, pool.thread_count());
            game.hud_dirty = false;
        }
        let cam = game.camera_frame(inter.win_w, inter.win_h);
        let rp = game.render_params(&cam);
        grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
        if let Some(ref mut gl) = gl_opt {
            if !game.use_cpu_renderer {
                let _ = gl.render(&pool, &game, &cam, &mut grid, &mut pack, &rp, &hud, true);
                hud.uploaded_gen = hud.gen;
            } else {
                let _ = cpu.render_parallel_with_tsplines(&pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, Some(&hud.rgba));
            }
        } else {
            let _ = cpu.render_parallel_with_tsplines(&pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, Some(&hud.rgba));
        }
        frames += 1;
    }

    unsafe { SendMessageW(hwnd, WM_CLOSE, 0, 0) };
    events += pump(hwnd, &mut game, &mut hud, &mut inter);
    if inter.running {
        return Err("wm_close_did_not_stop".into());
    }
    drop(gl_opt);
    if !inter.destroyed {
        unsafe { win_ffi::DestroyWindow(hwnd) };
    }
    Ok(format!(
        "SOLIS_DRIFT_UI_TEST_OK|events={}|frames={}|threads={}|ms={}",
        events,
        frames,
        pool.thread_count(),
        t0.elapsed().as_millis()
    ))
}

#[cfg(windows)]
fn run_solis_interactive(mood: usize, cam_mode: usize, force_sw: bool, threads: Option<usize>) -> Result<(), String> {
    use win_ffi::*;
    let w = 1280usize;
    let h = 720usize;
    let pool = ParallelPool::new(threads);
    let (hwnd, hinst) = create_game_window(w, h, false)?;
    let mut gl_opt = if force_sw { None } else { gl_solis::GlSolisRenderer::new(hwnd, hinst).ok() };
    let mut game = GameState::new(mood, cam_mode);
    game.use_cpu_renderer = gl_opt.is_none();

    // Background audio prewarming via mpsc so startup never stalls
    let (atx, arx): (
        Sender<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)>,
        Receiver<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)>,
    ) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = atx.send((
            synth_ambient_pad_wav(),
            synth_harmony_chime_wav(),
            synth_boost_whoosh_wav(),
            synth_lap_fanfare_wav(),
            synth_curb_scrape_wav(),
        ));
    });

    let mut pad_wav: Vec<u8> = Vec::new();
    let mut chime_wav: Vec<u8> = Vec::new();
    let mut boost_wav: Vec<u8> = Vec::new();
    let mut lap_wav: Vec<u8> = Vec::new();
    let mut curb_wav: Vec<u8> = Vec::new();
    let mut audio_started = false;
    let mut hud = HudOverlay::new();
    let mut grid = TileGrid::new(w, h);
    let mut pack = GpuPackedTextures::new();
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let mut inter = InteractionState::new(w, h);

    let mut last_t = Instant::now();
    let mut hud_timer = 0.0_f32;
    let mut msg: Msg = unsafe { std::mem::zeroed() };

    loop {
        if pad_wav.is_empty() {
            if let Ok((p, c, b, l, cr)) = arx.try_recv() {
                pad_wav = p;
                chime_wav = c;
                boost_wav = b;
                lap_wav = l;
                curb_wav = cr;
                if !game.audio_muted && !audio_started {
                    win_play_wav_loop(&pad_wav);
                    audio_started = true;
                }
            }
        }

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
        drain_ui_events(hwnd, &mut game, &hud, &mut inter, &pad_wav);
        if !inter.running {
            break;
        }

        let now = Instant::now();
        let dt = clamp_f64((now - last_t).as_secs_f64(), 0.001, 0.05) as f32;
        last_t = now;

        game.step(dt, inter.current_input());
        if !game.audio_muted {
            if game.just_finished_lap && !lap_wav.is_empty() {
                win_play_wav_once(&lap_wav);
            } else if game.just_hit_pad && !boost_wav.is_empty() {
                win_play_wav_once(&boost_wav);
            } else if game.just_passed_gate && !chime_wav.is_empty() {
                win_play_wav_once(&chime_wav);
            } else if (game.just_hit_curb || game.just_bumped_kart) && !curb_wav.is_empty() {
                win_play_wav_once(&curb_wav);
            }
        }

        let inst_fps = 1.0 / dt.max(0.001);
        game.fps = game.fps * 0.90 + inst_fps * 0.10;
        hud_timer += dt;
        if game.hud_dirty || hud_timer >= 0.12 || hud.w != inter.win_w || hud.h != inter.win_h {
            hud.rebuild(inter.win_w, inter.win_h, &game, pool.thread_count());
            game.hud_dirty = false;
            hud_timer = 0.0;
        }

        let cam = game.camera_frame(inter.win_w, inter.win_h);
        let rp = game.render_params(&cam);
        grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
        if !game.use_cpu_renderer {
            if let Some(ref mut gl) = gl_opt {
                gl.render(&pool, &game, &cam, &mut grid, &mut pack, &rp, &hud, false);
                hud.uploaded_gen = hud.gen;
                continue;
            }
        }
        let st = cpu.render_parallel_with_tsplines(
            &pool,
            &cam,
            &game.tsplines,
            &game.track,
            &mut grid,
            &rp,
            &game.lanterns,
            Some(&hud.rgba),
        );
        game.last_cpu_ms = st.total_ms;
        blit_rgba_gdi(hwnd, inter.win_w, inter.win_h, &cpu.rgba8);
    }

    win_stop_audio();
    drop(gl_opt);
    if !inter.destroyed {
        unsafe { DestroyWindow(hwnd) };
    }
    Ok(())
}

fn print_solis_usage() {
    println!("solis_drift.exe — Evolved Ecstatica-HF Calming Hover-Kart Game");
    println!("  --smoke-test          Verify geometry, track, audio, GPU/CPU render & exit");
    println!("  --ui-test             Run Win32 lock-free click/key stress test");
    println!("  --bench               Run 1T vs 4T vs max-T 1280x720 parallel benchmark");
    println!("  --render-bmp <prefix> Render BMP screenshot for inspection");
    println!("  --mood <0..3>         Lighting mood (0=Morning Mist..3=Moonlit Lagoon)");
    println!("  --cam-mode <0..3>     Camera mode (0=Chase..3=Photo Orbit)");
    println!("  --software            Use multi-core parallel CPU tiled renderer");
    println!("  --no-hud              Hide HUD overlay during offscreen BMP render");
    println!("  --threads <N>         Override worker thread count");
    println!("  --res <WxH>           Offscreen resolution (default 1280x720)");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_solis_usage();
        return ExitCode::SUCCESS;
    }

    let profile = sc_sae_profile();
    let ai_cmd = sc_sae_ai_cmd();
    let sandboxed = sc_sae_env("SAE_SANDBOX_MODE") == "1";

    let mut smoke = false;
    let mut ui_test = false;
    let mut bench = false;
    let mut force_sw = false;
    let mut no_hud = false;
    let mut mood = 0usize;
    let mut cam_mode = 0usize;
    let mut threads: Option<usize> = None;
    let mut render_bmp: Option<String> = None;
    let mut res_w = 1280usize;
    let mut res_h = 720usize;

    match ai_cmd.as_str() {
        "status" => {
            let hw = std::thread::available_parallelism().map_or(4, |n| n.get());
            println!(
                "{{\"app\":\"SolisDrift\",\"version\":\"12.0\",\"kind\":\"game\",\"engine\":\"ecstatica_hyperfocal\",\"hf_suite\":\"v15\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"hf_anim\":\"focus_ease_cantilever_ballistic_fireworks\",\"near_clip\":0.05,\"far_dist\":{:.0},\"fullview_ratio\":96000,\"swar_bt_cull\":true,\"res\":\"1280x720\",\"threads\":{},\"moods\":4,\"focal_presets\":3,\"companions\":3,\"rivals\":\"3x_6dof_ai\",\"slipstream_drafting\":true,\"road\":\"asphalt_viaduct_wet_sheen_guardrails_kerbs\",\"hair\":\"aniso_marschner_3strand_verlet_ponytail\",\"exhaust\":\"de_laval_blackbody_mach_diamonds_gimbal\",\"mountains\":\"dual_lut_512_alpine_3ring_cam_horizon\",\"sky\":\"physical_rayleigh_mie_3d_clouds\",\"hyperfocal_opt\":\"fast_asinh_view_lod_aerial_4x_tspline\",\"harmony_rings\":18,\"boost_pads\":8,\"physics\":\"6dof_4corner_aero_hf\",\"full_physics\":true,\"clip_guard\":true,\"renderer\":\"opengl33_ecstatica_hf+parallel_cpu_tile\",\"audio\":\"lydian_maj9_winmm\",\"profile\":\"{}\",\"sandbox\":{},\"offline\":true,\"strict_files\":true}}",
                FAR_VIEW_DIST, hw, profile, sandboxed
            );
            return ExitCode::SUCCESS;
        }
        "inspect" => {
            let g = GameState::new(0, 0);
            let hw = std::thread::available_parallelism().map_or(4, |n| n.get());
            println!(
                "{{\"app\":\"SolisDrift\",\"version\":\"12.0\",\"engine\":\"EcstaticaHF\",\"hf_suite\":\"v15\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"hf_anim\":\"focus_ease_cantilever_ballistic_fireworks\",\"near_clip\":0.05,\"far_dist\":{:.0},\"fullview_ratio\":96000,\"swar_bt_cull\":true,\"track_len\":{:.0},\"ellipsoids\":{},\"track_nodes\":{},\"rivals\":\"3x_6dof_ai\",\"companions\":3,\"slipstream_drafting\":true,\"road\":\"asphalt_viaduct_wet_sheen_guardrails_kerbs\",\"hair\":\"aniso_marschner_3strand_verlet_ponytail\",\"exhaust\":\"de_laval_blackbody_mach_diamonds_gimbal\",\"mountains\":\"dual_lut_512_alpine_3ring_cam_horizon\",\"hyperfocal_opt\":\"fast_asinh_view_lod_aerial_4x_tspline\",\"exhaust_plumes\":{},\"vol_particulates\":{},\"sky\":\"physical_rayleigh_mie_3d_clouds\",\"harmony_rings\":18,\"boost_pads\":8,\"race_pos\":{},\"physics\":\"6dof_4corner_aero_hf\",\"full_physics\":true,\"clip_guard\":true,\"particulate_field\":\"hf_tspline_controllers\",\"field_controllers\":{},\"particulate_motes\":{},\"hair_strands\":{},\"tile_size\":16,\"shadow_grid\":\"32x32\",\"hw_threads\":{},\"moods\":[\"Morning Mist\",\"Golden Sanctuary\",\"Sakura Twilight\",\"Moonlit Lagoon\"],\"focal_presets\":[\"Cinema f/2.0\",\"Hyper-Focal f/4.0\",\"Vista Deep f/8.0\"],\"lighting\":[\"kulla_conty_ggx\",\"dual_lobe_clearcoat\",\"marschner_hair_r_trt\",\"asinh_ibl\",\"wet_asphalt_sheen\",\"smin_hyperfocal_lod\",\"toksvig_aa\",\"saddle_fillet_ao\",\"rgb_sss\",\"soft_ellipsoid_shadow\",\"distant_archipelago_4800u\",\"aerial_perspective_hf\",\"horizon_refl_lut\",\"beer_lambert_caustics\",\"hyperfocal_bokeh_dof\",\"physical_rayleigh_mie_3d_clouds\",\"de_laval_blackbody_plumes\"],\"offline\":true,\"strict_files\":true}}",
                FAR_VIEW_DIST, g.track.total_len, g.soa.count, TRACK_NODES, g.exhaust_plumes.len(), g.vol_particulates.len(), g.race_pos, g.field_controllers.len(), g.wake_particles.count, g.hair_strands.n_strands, hw
            );
            return ExitCode::SUCCESS;
        }
        "smoke" => smoke = true,
        "ui_test" => ui_test = true,
        "bench" => bench = true,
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
            "--bench" => bench = true,
            "--software" => force_sw = true,
            "--no-hud" => no_hud = true,
            "--mood" if i + 1 < args.len() => {
                i += 1;
                mood = args[i].parse().unwrap_or(0);
            }
            "--cam-mode" if i + 1 < args.len() => {
                i += 1;
                cam_mode = args[i].parse().unwrap_or(0);
            }
            "--threads" if i + 1 < args.len() => {
                i += 1;
                if let Ok(t) = args[i].parse::<usize>() {
                    threads = Some(t.clamp(1, 32));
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
            "--res" if i + 1 < args.len() => {
                i += 1;
                if let Some((a, b)) = args[i].split_once('x') {
                    if let (Ok(ww), Ok(hh)) = (a.parse::<usize>(), b.parse::<usize>()) {
                        res_w = ww.clamp(320, 2560);
                        res_h = hh.clamp(240, 1440);
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    if bench {
        println!("{}", run_parallel_benchmark(res_w, res_h));
        return ExitCode::SUCCESS;
    }

    if smoke {
        let mut g = GameState::new(mood, cam_mode);
        g.step(0.016, InputState::default());
        let pad = synth_ambient_pad_wav();
        let chime = synth_harmony_chime_wav();
        let pool = ParallelPool::new(threads);
        let cam = g.camera_frame(640, 360);
        let rp = g.render_params(&cam);
        let mut grid = TileGrid::new(640, 360);
        grid.set_volumes(&g.exhaust_plumes, &g.vol_particulates);
        let mut cpu = CpuEcstaticaRenderer::new(640, 360);
        let st = cpu.render_parallel_with_tsplines(&pool, &cam, &g.tsplines, &g.track, &mut grid, &rp, &g.lanterns, None);
        if g.tsplines.count < 80 || pad.len() < 44 || chime.len() < 44 {
            eprintln!("SOLIS_DRIFT_SMOKE_FAIL");
            return ExitCode::from(1);
        }
        #[cfg(windows)]
        let gl_ok = if let Ok((hwnd, hinst)) = create_game_window(640, 360, true) {
            let ok = if let Ok(mut gl) = gl_solis::GlSolisRenderer::new(hwnd, hinst) {
                let mut pack = GpuPackedTextures::new();
                let hud = HudOverlay::new();
                gl.render(&pool, &g, &cam, &mut grid, &mut pack, &rp, &hud, true).is_some()
            } else {
                false
            };
            unsafe { win_ffi::DestroyWindow(hwnd) };
            ok
        } else {
            false
        };
        #[cfg(not(windows))]
        let gl_ok = false;

        let ts = &cpu.last_tspline_stats;
        println!(
            "SOLIS_DRIFT_SMOKE_OK|hf_suite=v15|tsplines={}|ellips=0|tris=0|march=0|swar_bt=[{},{}]|cascade=[{},{},{}]|quant_b={}|strands={}|ellipsoids={}|track_nodes={}|far_dist={:.0}|avg_ellip_tile={:.2}|cull_save={:.1}%|threads={}|cpu_640x360_ms={:.1}|gl33={}|pad_bytes={}|chime_bytes={}",
            g.tsplines.count,
            ts.swar_bt_culled,
            ts.swar_bt_inside,
            ts.cascade_near,
            ts.cascade_mid,
            ts.cascade_far,
            ts.quant_bits,
            g.hair_strands.n_strands,
            g.soa.count,
            TRACK_NODES,
            FAR_VIEW_DIST,
            grid.stats.avg_ellips_tile,
            grid.stats.cull_save_pct,
            pool.thread_count(),
            st.total_ms,
            gl_ok,
            pad.len(),
            chime.len()
        );
        return ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    {
        if ui_test {
            match run_ui_test(force_sw, threads) {
                Ok(s) => {
                    println!("{}", s);
                    return ExitCode::SUCCESS;
                }
                Err(e) => {
                    eprintln!("SOLIS_DRIFT_UI_TEST_FAIL: {}", e);
                    return ExitCode::from(1);
                }
            }
        }
        if let Some(ref pref) = render_bmp {
            match run_offscreen_render(pref, mood, cam_mode, force_sw, no_hud, threads, res_w, res_h) {
                Ok(r) => {
                    println!("SOLIS_DRIFT_BMP_OK|renderer={}|prefix={}", r, pref);
                    return ExitCode::SUCCESS;
                }
                Err(e) => {
                    eprintln!("Render error: {}", e);
                    return ExitCode::from(1);
                }
            }
        }
        if let Err(e) = run_solis_interactive(mood, cam_mode, force_sw, threads) {
            eprintln!("Solis Drift runtime error: {}", e);
            return ExitCode::from(1);
        }
        ExitCode::SUCCESS
    }
    #[cfg(not(windows))]
    {
        let _ = (force_sw, threads, render_bmp, ui_test, res_w, res_h);
        eprintln!("Native interactive Win32 GUI is only available on Windows.");
        ExitCode::from(1)
    }
}
