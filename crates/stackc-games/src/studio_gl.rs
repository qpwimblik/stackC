//! OpenGL 3.3 Core HDR16+MSAA renderer for Head & Teapot Studio.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::collections::HashMap;
use std::ffi::c_void;

use crate::studio_meshes::{build_head_mesh, build_teapot_mesh};
use crate::studio_renderer::{compute_camera_matrices, HudOverlay, ModelKind, StudioState, RIGS};
use crate::studio_shaders::{
    BACK_FS, BLUR_FS, BRIGHT_FS, COMP_FS, HUD_FS, HUD_VS, MODEL_FS, MODEL_VS, QUAD_VS, STEAM_FS,
    STEAM_VS,
};

// ===========================================================================
// 4. OpenGL 3.3 Core Dynamic API & Multi-Pass HDR16+Bloom+HUD Renderer
// ===========================================================================

#[cfg(windows)]
pub mod gl_studio {
    use super::*;
    use crate::studio_renderer::win_ffi::*;

    const GL_TEXTURE_2D: u32 = 0x0DE1;
    const GL_RGBA: u32 = 0x1908;
    const GL_RGBA8: i32 = 0x8058;
    const GL_RGBA16F: i32 = 0x881A;
    const GL_HALF_FLOAT: u32 = 0x140B;
    const GL_UNSIGNED_BYTE: u32 = 0x1401;
    const GL_FLOAT: u32 = 0x1406;
    const GL_UNSIGNED_INT: u32 = 0x1405;
    const GL_DEPTH_COMPONENT24: u32 = 0x81A6;
    const GL_DEPTH_COMPONENT16: u32 = 0x81A5;
    const GL_FRAMEBUFFER: u32 = 0x8D40;
    const GL_READ_FRAMEBUFFER: u32 = 0x8CA8;
    const GL_DRAW_FRAMEBUFFER: u32 = 0x8CA9;
    const GL_RENDERBUFFER: u32 = 0x8D41;
    const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
    const GL_DEPTH_ATTACHMENT: u32 = 0x8D00;
    const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
    const GL_ARRAY_BUFFER: u32 = 0x8892;
    const GL_ELEMENT_ARRAY_BUFFER: u32 = 0x8893;
    const GL_STATIC_DRAW: u32 = 0x88E4;
    const GL_VERTEX_SHADER: u32 = 0x8B31;
    const GL_FRAGMENT_SHADER: u32 = 0x8B30;
    const GL_COMPILE_STATUS: u32 = 0x8B81;
    const GL_LINK_STATUS: u32 = 0x8B82;
    const GL_ACTIVE_UNIFORMS: u32 = 0x8B86;
    const GL_TEXTURE0: u32 = 0x84C0;
    const GL_TEXTURE1: u32 = 0x84C1;
    const GL_CLAMP_TO_EDGE: i32 = 0x812F;
    const GL_LINEAR: i32 = 0x2601;
    const GL_NEAREST: u32 = 0x2600;
    const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
    const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
    const GL_TEXTURE_WRAP_S: u32 = 0x2802;
    const GL_TEXTURE_WRAP_T: u32 = 0x2803;
    const GL_TRIANGLES: u32 = 0x0004;
    const GL_TRIANGLE_STRIP: u32 = 0x0005;
    const GL_DEPTH_TEST: u32 = 0x0B71;
    const GL_CULL_FACE: u32 = 0x0B44;
    const GL_BLEND: u32 = 0x0BE2;
    const GL_LESS: u32 = 0x0201;
    const GL_ONE: u32 = 1;
    const GL_SRC_ALPHA: u32 = 0x0302;
    const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
    const GL_COLOR_BUFFER_BIT: u32 = 0x4000;
    const GL_DEPTH_BUFFER_BIT: u32 = 0x0100;
    const GL_RENDERER: u32 = 0x1F01;
    const GL_VENDOR: u32 = 0x1F00;
    const GL_MAX_SAMPLES: u32 = 0x8D57;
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
    type FnUniform2f = extern "system" fn(i32, f32, f32);
    type FnUniform3fv = extern "system" fn(i32, i32, *const f32);
    type FnUniform4fv = extern "system" fn(i32, i32, *const f32);
    type FnUniformMatrix4fv = extern "system" fn(i32, i32, u8, *const f32);
    type FnGenIds = extern "system" fn(i32, *mut u32);
    type FnDeleteIds = extern "system" fn(i32, *const u32);
    type FnBindId = extern "system" fn(u32);
    type FnBindTargetId = extern "system" fn(u32, u32);
    type FnBufferData = extern "system" fn(u32, isize, *const c_void, u32);
    type FnEnableVertexAttribArray = extern "system" fn(u32);
    type FnVertexAttribPointer = extern "system" fn(u32, i32, u32, u8, i32, *const c_void);
    type FnVertexAttribDivisor = extern "system" fn(u32, u32);
    type FnFramebufferTex2D = extern "system" fn(u32, u32, u32, u32, i32);
    type FnFramebufferRb = extern "system" fn(u32, u32, u32, u32);
    type FnCheckFbStatus = extern "system" fn(u32) -> u32;
    type FnRbStorage = extern "system" fn(u32, u32, i32, i32);
    type FnRbStorageMs = extern "system" fn(u32, i32, u32, i32, i32);
    type FnBlitFb = extern "system" fn(i32, i32, i32, i32, i32, i32, i32, i32, u32, u32);
    type FnActiveTexture = extern "system" fn(u32);
    type FnDrawArraysInstanced = extern "system" fn(u32, i32, i32, i32);
    type FnWglCreateContextAttribsARB = extern "system" fn(isize, isize, *const i32) -> isize;
    type FnWglSwapIntervalEXT = extern "system" fn(i32) -> i32;

    pub struct GlFns {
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
        uniform2f: FnUniform2f,
        uniform3fv: FnUniform3fv,
        uniform4fv: FnUniform4fv,
        uniform_matrix4fv: FnUniformMatrix4fv,
        gen_vaos: FnGenIds,
        delete_vaos: FnDeleteIds,
        bind_vao: FnBindId,
        gen_buffers: FnGenIds,
        delete_buffers: FnDeleteIds,
        bind_buffer: FnBindTargetId,
        buffer_data: FnBufferData,
        enable_attrib: FnEnableVertexAttribArray,
        attrib_ptr: FnVertexAttribPointer,
        attrib_divisor: FnVertexAttribDivisor,
        gen_fbos: FnGenIds,
        delete_fbos: FnDeleteIds,
        bind_fbo: FnBindTargetId,
        fbo_tex2d: FnFramebufferTex2D,
        fbo_rb: FnFramebufferRb,
        check_fbo: FnCheckFbStatus,
        gen_rbos: FnGenIds,
        delete_rbos: FnDeleteIds,
        bind_rbo: FnBindTargetId,
        rbo_storage: FnRbStorage,
        rbo_storage_ms: FnRbStorageMs,
        blit_fbo: FnBlitFb,
        active_texture: FnActiveTexture,
        draw_arrays_instanced: FnDrawArraysInstanced,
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
            static OPENGL32_MOD: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
            let m = *OPENGL32_MOD.get_or_init(|| {
                // SAFETY: Loads system OpenGL ICD loader once for the process lifetime.
                stackc::deep_hw::load_system_dll_a(b"opengl32.dll\0")
            });
            if m == 0 {
                return Err("opengl32_load_failed".into());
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
                uniform2f: load_fn!(m, FnUniform2f, "glUniform2f"),
                uniform3fv: load_fn!(m, FnUniform3fv, "glUniform3fv"),
                uniform4fv: load_fn!(m, FnUniform4fv, "glUniform4fv"),
                uniform_matrix4fv: load_fn!(m, FnUniformMatrix4fv, "glUniformMatrix4fv"),
                gen_vaos: load_fn!(m, FnGenIds, "glGenVertexArrays"),
                delete_vaos: load_fn!(m, FnDeleteIds, "glDeleteVertexArrays"),
                bind_vao: load_fn!(m, FnBindId, "glBindVertexArray"),
                gen_buffers: load_fn!(m, FnGenIds, "glGenBuffers"),
                delete_buffers: load_fn!(m, FnDeleteIds, "glDeleteBuffers"),
                bind_buffer: load_fn!(m, FnBindTargetId, "glBindBuffer"),
                buffer_data: load_fn!(m, FnBufferData, "glBufferData"),
                enable_attrib: load_fn!(m, FnEnableVertexAttribArray, "glEnableVertexAttribArray"),
                attrib_ptr: load_fn!(m, FnVertexAttribPointer, "glVertexAttribPointer"),
                attrib_divisor: load_fn!(m, FnVertexAttribDivisor, "glVertexAttribDivisor"),
                gen_fbos: load_fn!(m, FnGenIds, "glGenFramebuffers"),
                delete_fbos: load_fn!(m, FnDeleteIds, "glDeleteFramebuffers"),
                bind_fbo: load_fn!(m, FnBindTargetId, "glBindFramebuffer"),
                fbo_tex2d: load_fn!(m, FnFramebufferTex2D, "glFramebufferTexture2D"),
                fbo_rb: load_fn!(m, FnFramebufferRb, "glFramebufferRenderbuffer"),
                check_fbo: load_fn!(m, FnCheckFbStatus, "glCheckFramebufferStatus"),
                gen_rbos: load_fn!(m, FnGenIds, "glGenRenderbuffers"),
                delete_rbos: load_fn!(m, FnDeleteIds, "glDeleteRenderbuffers"),
                bind_rbo: load_fn!(m, FnBindTargetId, "glBindRenderbuffer"),
                rbo_storage: load_fn!(m, FnRbStorage, "glRenderbufferStorage"),
                rbo_storage_ms: load_fn!(m, FnRbStorageMs, "glRenderbufferStorageMultisample"),
                blit_fbo: load_fn!(m, FnBlitFb, "glBlitFramebuffer"),
                active_texture: load_fn!(m, FnActiveTexture, "glActiveTexture"),
                draw_arrays_instanced: load_fn!(m, FnDrawArraysInstanced, "glDrawArraysInstanced"),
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
        rb: u32,
        has_depth: bool,
        depth_fmt: u32,
        w: usize,
        h: usize,
    }

    struct MsaaTarget {
        fbo: u32,
        col_rb: u32,
        dep_rb: u32,
    }

    struct MeshGpu {
        key: (u8, i32, i32, i32),
        vao: u32,
        vbo: u32,
        ibo: u32,
        count: i32,
        tris: usize,
    }

    pub struct GlRenderer {
        pub hwnd: isize,
        pub hdc: isize,
        pub hglrc: isize,
        gl: GlFns,
        max_samples: i32,
        use_fp16: bool,
        p_model: Program,
        p_back: Program,
        p_steam: Program,
        p_bright: Program,
        p_blur: Program,
        p_comp: Program,
        p_hud: Program,
        quad_vao: u32,
        steam_vao: u32,
        steam_count: i32,
        hud_tex: u32,
        hud_tex_w: usize,
        hud_tex_h: usize,
        mesh_cache: Vec<MeshGpu>,
        hdr: Option<Target>,
        msaa: Option<MsaaTarget>,
        b0: Option<Target>,
        b1: Option<Target>,
        read_fbo: Option<Target>,
        fbo_w: usize,
        fbo_h: usize,
        bw: usize,
        bh: usize,
    }

    impl GlRenderer {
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
                        WGL_CONTEXT_MAJOR_VERSION_ARB, 3,
                        WGL_CONTEXT_MINOR_VERSION_ARB, 3,
                        WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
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

                let rend_ptr = glGetString(GL_RENDERER);
                let vend_ptr = glGetString(GL_VENDOR);
                let cstr = |p: *const u8| -> String {
                    if p.is_null() {
                        String::new()
                    } else {
                        let mut len = 0usize;
                        while *p.add(len) != 0 && len < 256 {
                            len += 1;
                        }
                        String::from_utf8_lossy(
                            // SAFETY: `p` is non-null from `glGetString` and `len` stops at NUL or 256.
                            std::slice::from_raw_parts(p, len),
                        )
                        .to_lowercase()
                    }
                };
                let gl_desc = format!("{} {}", cstr(rend_ptr), cstr(vend_ptr));
                let mut max_s = 0i32;
                glGetIntegerv(GL_MAX_SAMPLES, &mut max_s);
                let max_samples = if gl_desc.contains("swiftshader") || gl_desc.contains("llvmpipe") || gl_desc.contains("gdi generic") {
                    0
                } else {
                    max_s.clamp(0, 2)
                };

                let mut r = Self {
                    hwnd,
                    hdc,
                    hglrc,
                    gl,
                    max_samples,
                    use_fp16: true,
                    p_model: Program { prog: 0, u: HashMap::new() },
                    p_back: Program { prog: 0, u: HashMap::new() },
                    p_steam: Program { prog: 0, u: HashMap::new() },
                    p_bright: Program { prog: 0, u: HashMap::new() },
                    p_blur: Program { prog: 0, u: HashMap::new() },
                    p_comp: Program { prog: 0, u: HashMap::new() },
                    p_hud: Program { prog: 0, u: HashMap::new() },
                    quad_vao: 0,
                    steam_vao: 0,
                    steam_count: 64,
                    hud_tex: 0,
                    hud_tex_w: 0,
                    hud_tex_h: 0,
                    mesh_cache: Vec::with_capacity(4),
                    hdr: None,
                    msaa: None,
                    b0: None,
                    b1: None,
                    read_fbo: None,
                    fbo_w: 0,
                    fbo_h: 0,
                    bw: 64,
                    bh: 64,
                };

                r.p_model = r.link(MODEL_VS, MODEL_FS)?;
                r.p_back = r.link(QUAD_VS, BACK_FS)?;
                r.p_steam = r.link(STEAM_VS, STEAM_FS)?;
                r.p_bright = r.link(QUAD_VS, BRIGHT_FS)?;
                r.p_blur = r.link(QUAD_VS, BLUR_FS)?;
                r.p_comp = r.link(QUAD_VS, COMP_FS)?;
                r.p_hud = r.link(HUD_VS, HUD_FS)?;
                r.quad_vao = r.build_quad();
                r.steam_vao = r.build_steam(64);
                glGenTextures(1, &mut r.hud_tex);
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
                let mut buf = vec![0u8; 2048];
                let mut n = 0i32;
                (self.gl.get_shader_log)(s, buf.len() as i32, &mut n, buf.as_mut_ptr());
                (self.gl.delete_shader)(s);
                let msg = String::from_utf8_lossy(&buf[..(n.max(0) as usize)]).into_owned();
                return Err(format!("shader_compile_err: {}", msg));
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
                let msg = String::from_utf8_lossy(&buf[..(n.max(0) as usize)]).into_owned();
                return Err(format!("program_link_err: {}", msg));
            }
            let mut nu = 0i32;
            (self.gl.get_programiv)(p, GL_ACTIVE_UNIFORMS, &mut nu);
            let mut u = HashMap::new();
            for i in 0..nu.max(0) as u32 {
                let mut name_buf = [0u8; 128];
                let mut nlen = 0i32;
                let mut size = 0i32;
                let mut uty = 0u32;
                (self.gl.get_active_uniform)(p, i, 128, &mut nlen, &mut size, &mut uty, name_buf.as_mut_ptr());
                if nlen > 0 {
                    name_buf[nlen as usize] = 0;
                    let loc = (self.gl.get_uniform_location)(p, name_buf.as_ptr());
                    let s = String::from_utf8_lossy(&name_buf[..nlen as usize]).into_owned();
                    u.insert(s, loc);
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
            (self.gl.buffer_data)(GL_ARRAY_BUFFER, std::mem::size_of_val(&verts) as isize, verts.as_ptr() as *const c_void, GL_STATIC_DRAW);
            (self.gl.enable_attrib)(0);
            (self.gl.attrib_ptr)(0, 2, GL_FLOAT, 0, 0, std::ptr::null());
            (self.gl.bind_vao)(0);
            vao
        }

        unsafe fn build_steam(&self, n: usize) -> u32 {
            let (mut vao, mut b0, mut b1) = (0u32, 0u32, 0u32);
            (self.gl.gen_vaos)(1, &mut vao);
            (self.gl.gen_buffers)(1, &mut b0);
            (self.gl.gen_buffers)(1, &mut b1);
            (self.gl.bind_vao)(vao);
            (self.gl.bind_buffer)(GL_ARRAY_BUFFER, b0);
            let verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
            (self.gl.buffer_data)(GL_ARRAY_BUFFER, std::mem::size_of_val(&verts) as isize, verts.as_ptr() as *const c_void, GL_STATIC_DRAW);
            (self.gl.enable_attrib)(0);
            (self.gl.attrib_ptr)(0, 2, GL_FLOAT, 0, 0, std::ptr::null());

            let mut sd = vec![0.0_f32; n * 3];
            for i in 0..n {
                sd[i * 3] = ((i as f32) * 0.6180339) % 1.0;
                sd[i * 3 + 1] = ((i as f32) * 0.381966) % 1.0;
                sd[i * 3 + 2] = ((i as f32) * 0.7548) % 1.0;
            }
            (self.gl.bind_buffer)(GL_ARRAY_BUFFER, b1);
            (self.gl.buffer_data)(GL_ARRAY_BUFFER, (sd.len() * 4) as isize, sd.as_ptr() as *const c_void, GL_STATIC_DRAW);
            (self.gl.enable_attrib)(1);
            (self.gl.attrib_ptr)(1, 3, GL_FLOAT, 0, 0, std::ptr::null());
            (self.gl.attrib_divisor)(1, 1);
            (self.gl.bind_vao)(0);
            vao
        }

        pub fn ensure_mesh(&mut self, st: &mut StudioState) -> usize {
            self.ensure_mesh_opts(st, true)
        }

        pub fn ensure_mesh_opts(&mut self, st: &mut StudioState, allow_rebuild: bool) -> usize {
            let key = st.mesh_key();
            if let Some(last) = self.mesh_cache.last() {
                if last.key == key {
                    if st.tris != last.tris {
                        st.tris = last.tris;
                        st.hud_dirty = true;
                    }
                    st.dirty_mesh = false;
                    return self.mesh_cache.len() - 1;
                }
            }
            if let Some(pos) = self.mesh_cache.iter().position(|m| m.key == key) {
                let entry = self.mesh_cache.remove(pos);
                let tris = entry.tris;
                self.mesh_cache.push(entry);
                if st.tris != tris || st.dirty_mesh {
                    st.tris = tris;
                    st.hud_dirty = true;
                }
                st.dirty_mesh = false;
                return self.mesh_cache.len() - 1;
            }
            if !allow_rebuild && !self.mesh_cache.is_empty() {
                return self.mesh_cache.len() - 1;
            }
            let data = if st.model == ModelKind::Head {
                build_head_mesh(st.ecc, st.focus, st.subdiv)
            } else {
                build_teapot_mesh(st.ecc, st.focus, st.subdiv)
            };
            if self.mesh_cache.len() >= 8 {
                let old = self.mesh_cache.remove(0);
                (self.gl.delete_vaos)(1, &old.vao);
                (self.gl.delete_buffers)(1, &old.vbo);
                (self.gl.delete_buffers)(1, &old.ibo);
            }
            let (mut vao, mut vbo, mut ibo) = (0u32, 0u32, 0u32);
            (self.gl.gen_vaos)(1, &mut vao);
            (self.gl.gen_buffers)(1, &mut vbo);
            (self.gl.gen_buffers)(1, &mut ibo);
            (self.gl.bind_vao)(vao);
            (self.gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (self.gl.buffer_data)(GL_ARRAY_BUFFER, (data.verts.len() * 4) as isize, data.verts.as_ptr() as *const c_void, GL_STATIC_DRAW);
            let stride = 64i32;
            (self.gl.enable_attrib)(0);
            (self.gl.attrib_ptr)(0, 3, GL_FLOAT, 0, stride, std::ptr::null());
            (self.gl.enable_attrib)(1);
            (self.gl.attrib_ptr)(1, 3, GL_FLOAT, 0, stride, 12 as *const c_void);
            (self.gl.enable_attrib)(2);
            (self.gl.attrib_ptr)(2, 3, GL_FLOAT, 0, stride, 24 as *const c_void);
            (self.gl.enable_attrib)(3);
            (self.gl.attrib_ptr)(3, 2, GL_FLOAT, 0, stride, 36 as *const c_void);
            (self.gl.enable_attrib)(4);
            (self.gl.attrib_ptr)(4, 1, GL_FLOAT, 0, stride, 44 as *const c_void);
            (self.gl.enable_attrib)(5);
            (self.gl.attrib_ptr)(5, 4, GL_FLOAT, 0, stride, 48 as *const c_void);
            (self.gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ibo);
            (self.gl.buffer_data)(GL_ELEMENT_ARRAY_BUFFER, (data.idx.len() * 4) as isize, data.idx.as_ptr() as *const c_void, GL_STATIC_DRAW);
            (self.gl.bind_vao)(0);

            st.tris = data.tris;
            st.dirty_mesh = false;
            st.hud_dirty = true;
            self.mesh_cache.push(MeshGpu {
                key,
                vao,
                vbo,
                ibo,
                count: data.idx.len() as i32,
                tris: data.tris,
            });
            self.mesh_cache.len() - 1
        }

        unsafe fn make_target(&mut self, w: usize, h: usize, depth: bool, fp16: bool) -> Target {
            let (mut fbo, mut tex, mut rb) = (0u32, 0u32, 0u32);
            (self.gl.gen_fbos)(1, &mut fbo);
            glGenTextures(1, &mut tex);
            if depth {
                (self.gl.gen_rbos)(1, &mut rb);
            }
            let mut t = Target {
                fbo,
                tex,
                rb,
                has_depth: depth,
                depth_fmt: GL_DEPTH_COMPONENT24,
                w: 0,
                h: 0,
            };
            self.size_target(&mut t, w, h, fp16);
            t
        }

        unsafe fn size_target(&mut self, t: &mut Target, w: usize, h: usize, fp16: bool) {
            (self.gl.bind_fbo)(GL_FRAMEBUFFER, t.fbo);
            glBindTexture(GL_TEXTURE_2D, t.tex);
            let ifmt = if fp16 && self.use_fp16 { GL_RGBA16F } else { GL_RGBA8 };
            let ty = if fp16 && self.use_fp16 { GL_HALF_FLOAT } else { GL_UNSIGNED_BYTE };
            glTexImage2D(GL_TEXTURE_2D, 0, ifmt, w as i32, h as i32, 0, GL_RGBA, ty, std::ptr::null());
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (self.gl.fbo_tex2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
            if t.has_depth && t.rb != 0 {
                (self.gl.bind_rbo)(GL_RENDERBUFFER, t.rb);
                (self.gl.rbo_storage)(GL_RENDERBUFFER, t.depth_fmt, w as i32, h as i32);
                (self.gl.fbo_rb)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, t.rb);
                if (self.gl.check_fbo)(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
                    t.depth_fmt = GL_DEPTH_COMPONENT16;
                    (self.gl.rbo_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, w as i32, h as i32);
                }
            }
            if fp16 && self.use_fp16 && (self.gl.check_fbo)(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
                self.use_fp16 = false;
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w as i32, h as i32, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
            }
            (self.gl.bind_fbo)(GL_FRAMEBUFFER, 0);
            t.w = w;
            t.h = h;
        }

        unsafe fn make_msaa(&self, w: usize, h: usize) -> Option<MsaaTarget> {
            if self.max_samples < 2 {
                return None;
            }
            let (mut fbo, mut col_rb, mut dep_rb) = (0u32, 0u32, 0u32);
            (self.gl.gen_fbos)(1, &mut fbo);
            (self.gl.gen_rbos)(1, &mut col_rb);
            (self.gl.gen_rbos)(1, &mut dep_rb);
            let m = MsaaTarget { fbo, col_rb, dep_rb };
            if self.size_msaa(&m, w, h) {
                Some(m)
            } else {
                (self.gl.delete_fbos)(1, &fbo);
                (self.gl.delete_rbos)(1, &col_rb);
                (self.gl.delete_rbos)(1, &dep_rb);
                None
            }
        }

        unsafe fn size_msaa(&self, m: &MsaaTarget, w: usize, h: usize) -> bool {
            let ifmt = if self.use_fp16 { GL_RGBA16F as u32 } else { GL_RGBA8 as u32 };
            (self.gl.bind_fbo)(GL_FRAMEBUFFER, m.fbo);
            (self.gl.bind_rbo)(GL_RENDERBUFFER, m.col_rb);
            (self.gl.rbo_storage_ms)(GL_RENDERBUFFER, self.max_samples, ifmt, w as i32, h as i32);
            (self.gl.fbo_rb)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, m.col_rb);
            (self.gl.bind_rbo)(GL_RENDERBUFFER, m.dep_rb);
            (self.gl.rbo_storage_ms)(GL_RENDERBUFFER, self.max_samples, GL_DEPTH_COMPONENT24, w as i32, h as i32);
            (self.gl.fbo_rb)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, m.dep_rb);
            let ok = (self.gl.check_fbo)(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
            (self.gl.bind_fbo)(GL_FRAMEBUFFER, 0);
            ok
        }

        unsafe fn ensure_fbos(&mut self, w: usize, h: usize) {
            if self.hdr.is_some() && self.fbo_w == w && self.fbo_h == h {
                return;
            }
            (self.gl.bind_fbo)(GL_FRAMEBUFFER, 0);
            (self.gl.bind_fbo)(GL_READ_FRAMEBUFFER, 0);
            (self.gl.bind_fbo)(GL_DRAW_FRAMEBUFFER, 0);
            let bw = (w / 2).max(64);
            let bh = (h / 2).max(64);
            if self.hdr.is_none() {
                let hdr = self.make_target(w, h, false, true);
                let msaa = self.make_msaa(w, h);
                let b0 = self.make_target(bw, bh, false, true);
                let b1 = self.make_target(bw, bh, false, true);
                self.hdr = Some(hdr);
                self.msaa = msaa;
                self.b0 = Some(b0);
                self.b1 = Some(b1);
            } else {
                if let Some(m) = self.msaa.take() {
                    if self.size_msaa(&m, w, h) {
                        self.msaa = Some(m);
                    } else {
                        (self.gl.delete_fbos)(1, &m.fbo);
                        (self.gl.delete_rbos)(1, &m.col_rb);
                        (self.gl.delete_rbos)(1, &m.dep_rb);
                    }
                }
                let use_fp16 = self.use_fp16;
                if let Some(mut hdr) = self.hdr.take() {
                    if self.msaa.is_none() && !hdr.has_depth {
                        (self.gl.gen_rbos)(1, &mut hdr.rb);
                        hdr.has_depth = true;
                    }
                    self.size_target(&mut hdr, w, h, true);
                    self.hdr = Some(hdr);
                }
                if let Some(mut b0) = self.b0.take() {
                    self.size_target(&mut b0, bw, bh, true);
                    self.b0 = Some(b0);
                }
                if let Some(mut b1) = self.b1.take() {
                    self.size_target(&mut b1, bw, bh, true);
                    self.b1 = Some(b1);
                }
                let _ = use_fp16;
            }
            if self.msaa.is_none() {
                if let Some(mut hdr) = self.hdr.take() {
                    if !hdr.has_depth {
                        (self.gl.gen_rbos)(1, &mut hdr.rb);
                        hdr.has_depth = true;
                        self.size_target(&mut hdr, w, h, true);
                    }
                    self.hdr = Some(hdr);
                }
            }
            self.fbo_w = w;
            self.fbo_h = h;
            self.bw = bw;
            self.bh = bh;
        }

        pub fn render(&mut self, st: &mut StudioState, hud: &HudOverlay, w: usize, h: usize, offscreen_target: bool) -> Option<Vec<u8>> {
            self.render_opts(st, hud, w, h, offscreen_target, true)
        }

        pub fn render_opts(&mut self, st: &mut StudioState, hud: &HudOverlay, w: usize, h: usize, offscreen_target: bool, allow_rebuild: bool) -> Option<Vec<u8>> {
            unsafe {
                wglMakeCurrent(self.hdc, self.hglrc);
                let mesh_idx = self.ensure_mesh_opts(st, allow_rebuild);
                let mesh_vao = self.mesh_cache[mesh_idx].vao;
                let mesh_count = self.mesh_cache[mesh_idx].count;
                self.ensure_fbos(w, h);

                let (eye, right, look_up, vp, inv_vp, key_dir) = compute_camera_matrices(st, w, h);
                let rig = &RIGS[st.rig];

                let Some(hdr_base_fbo) = self.hdr.as_ref().map(|h| h.fbo) else {
                    return None;
                };
                let target_fbo = if let Some(ref m) = self.msaa {
                    m.fbo
                } else {
                    hdr_base_fbo
                };
                (self.gl.bind_fbo)(GL_FRAMEBUFFER, target_fbo);
                glViewport(0, 0, w as i32, h as i32);
                glDepthMask(1);
                glClearDepth(1.0);
                glDepthFunc(GL_LESS);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                glDisable(GL_DEPTH_TEST);
                glDisable(GL_BLEND);

                (self.gl.use_program)(self.p_back.prog);
                (self.gl.uniform_matrix4fv)(self.p_back.loc("uInvViewProj"), 1, 0, inv_vp.as_ptr());
                (self.gl.uniform3fv)(self.p_back.loc("uCamPos"), 1, eye.as_ptr());
                (self.gl.uniform3fv)(self.p_back.loc("uKeyDir"), 1, key_dir.as_ptr());
                (self.gl.uniform3fv)(self.p_back.loc("uKeyCol"), 1, rig.key_c.as_ptr());
                (self.gl.uniform1f)(self.p_back.loc("uAmb"), rig.amb);
                (self.gl.uniform1f)(
                    self.p_back.loc("uTableY"),
                    if st.model == ModelKind::Head { -4.04 } else { -1.6 },
                );
                (self.gl.bind_vao)(self.quad_vao);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                glEnable(GL_DEPTH_TEST);
                glDepthFunc(GL_LESS);
                glDepthMask(1);
                glDisable(GL_CULL_FACE);

                (self.gl.use_program)(self.p_model.prog);
                let pm = &self.p_model;
                (self.gl.uniform_matrix4fv)(pm.loc("uViewProj"), 1, 0, vp.as_ptr());
                (self.gl.uniform3fv)(pm.loc("uCamPos"), 1, eye.as_ptr());
                (self.gl.uniform3fv)(pm.loc("uKeyDir"), 1, key_dir.as_ptr());
                (self.gl.uniform3fv)(pm.loc("uKeyCol"), 1, rig.key_c.as_ptr());
                (self.gl.uniform3fv)(pm.loc("uFillCol"), 1, rig.fill_c.as_ptr());
                (self.gl.uniform3fv)(pm.loc("uRimCol"), 1, rig.rim_c.as_ptr());
                (self.gl.uniform1f)(pm.loc("uAmb"), rig.amb);
                (self.gl.uniform1f)(pm.loc("uTime"), st.time as f32);
                (self.gl.uniform1f)(pm.loc("uAux"), if st.aux { 1.0 } else { 0.0 });
                (self.gl.uniform2f)(pm.loc("uGaze"), st.mouse_smooth_x as f32, st.mouse_smooth_y as f32);
                (self.gl.uniform4fv)(pm.loc("uSpeech"), 1, st.speech.speech_uniform.as_ptr());
                (self.gl.uniform4fv)(pm.loc("uExpress"), 1, st.speech.express_uniform.as_ptr());
                (self.gl.uniform3fv)(pm.loc("uHeadPose"), 1, st.speech.head_pose_uniform.as_ptr());
                (self.gl.uniform4fv)(pm.loc("uLipAux"), 1, st.speech.lip_aux_uniform.as_ptr());
                (self.gl.uniform1f)(
                    pm.loc("uMatPreset"),
                    if st.model == ModelKind::Head { st.head_mat as f32 } else { st.pot_mat as f32 },
                );
                (self.gl.uniform1f)(pm.loc("uWire"), if st.wire { 1.0 } else { 0.0 });
                (self.gl.uniform1f)(pm.loc("uSubdiv"), st.subdiv as f32);
                (self.gl.uniform1f)(pm.loc("uFocus"), st.focus as f32);
                (self.gl.uniform1f)(pm.loc("uEcc"), st.ecc as f32);
                (self.gl.bind_vao)(mesh_vao);
                glDrawElements(GL_TRIANGLES, mesh_count, GL_UNSIGNED_INT, std::ptr::null());

                if st.model == ModelKind::Teapot && st.aux {
                    glDepthMask(0);
                    glEnable(GL_BLEND);
                    glBlendFunc(GL_ONE, GL_ONE);
                    (self.gl.use_program)(self.p_steam.prog);
                    (self.gl.uniform_matrix4fv)(self.p_steam.loc("uViewProj"), 1, 0, vp.as_ptr());
                    (self.gl.uniform3fv)(self.p_steam.loc("uCamRight"), 1, right.as_ptr());
                    (self.gl.uniform3fv)(self.p_steam.loc("uCamUp"), 1, look_up.as_ptr());
                    (self.gl.uniform1f)(self.p_steam.loc("uTime"), st.time as f32);
                    (self.gl.bind_vao)(self.steam_vao);
                    (self.gl.draw_arrays_instanced)(GL_TRIANGLE_STRIP, 0, 4, self.steam_count);
                    glDepthMask(1);
                    glDisable(GL_BLEND);
                }

                glDisable(GL_DEPTH_TEST);
                let (Some(hdr_tgt), Some(b0_tgt), Some(b1_tgt)) =
                    (self.hdr.as_ref(), self.b0.as_ref(), self.b1.as_ref())
                else {
                    return None;
                };
                let hdr_fbo = hdr_tgt.fbo;
                let hdr_tex = hdr_tgt.tex;
                let b0_fbo = b0_tgt.fbo;
                let b0_tex = b0_tgt.tex;
                let b1_fbo = b1_tgt.fbo;
                let b1_tex = b1_tgt.tex;

                if let Some(ref m) = self.msaa {
                    (self.gl.bind_fbo)(GL_READ_FRAMEBUFFER, m.fbo);
                    (self.gl.bind_fbo)(GL_DRAW_FRAMEBUFFER, hdr_fbo);
                    (self.gl.blit_fbo)(0, 0, w as i32, h as i32, 0, 0, w as i32, h as i32, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                    (self.gl.bind_fbo)(GL_READ_FRAMEBUFFER, 0);
                    (self.gl.bind_fbo)(GL_DRAW_FRAMEBUFFER, 0);
                }

                (self.gl.bind_vao)(self.quad_vao);
                (self.gl.bind_fbo)(GL_FRAMEBUFFER, b0_fbo);
                glViewport(0, 0, self.bw as i32, self.bh as i32);
                (self.gl.use_program)(self.p_bright.prog);
                (self.gl.active_texture)(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, hdr_tex);
                (self.gl.uniform1i)(self.p_bright.loc("uHdrTex"), 0);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                (self.gl.use_program)(self.p_blur.prog);
                for _ in 0..2 {
                    (self.gl.bind_fbo)(GL_FRAMEBUFFER, b1_fbo);
                    glBindTexture(GL_TEXTURE_2D, b0_tex);
                    (self.gl.uniform1i)(self.p_blur.loc("uSrc"), 0);
                    (self.gl.uniform2f)(self.p_blur.loc("uTexel"), 1.0 / (self.bw as f32), 0.0);
                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                    (self.gl.bind_fbo)(GL_FRAMEBUFFER, b0_fbo);
                    glBindTexture(GL_TEXTURE_2D, b1_tex);
                    (self.gl.uniform2f)(self.p_blur.loc("uTexel"), 0.0, 1.0 / (self.bh as f32));
                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                }

                let final_fbo = if offscreen_target {
                    let need_new = self.read_fbo.as_ref().map_or(true, |rf| rf.w != w || rf.h != h);
                    if need_new {
                        if let Some(old) = self.read_fbo.take() {
                            (self.gl.delete_fbos)(1, &old.fbo);
                            glDeleteTextures(1, &old.tex);
                            if old.rb != 0 {
                                (self.gl.delete_rbos)(1, &old.rb);
                            }
                        }
                        let rf = self.make_target(w, h, false, false);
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
                glBindTexture(GL_TEXTURE_2D, hdr_tex);
                (self.gl.uniform1i)(self.p_comp.loc("uHdrTex"), 0);
                (self.gl.active_texture)(GL_TEXTURE1);
                glBindTexture(GL_TEXTURE_2D, b0_tex);
                (self.gl.uniform1i)(self.p_comp.loc("uBloomTex"), 1);
                (self.gl.uniform2f)(self.p_comp.loc("uRes"), w as f32, h as f32);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                // Composite HUD RGBA overlay
                glEnable(GL_BLEND);
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
                (self.gl.active_texture)(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, self.hud_tex);
                glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
                if self.hud_tex_w != hud.w || self.hud_tex_h != hud.h {
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, hud.w as i32, hud.h as i32, 0, GL_RGBA, GL_UNSIGNED_BYTE, hud.rgba.as_ptr() as *const c_void);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                    self.hud_tex_w = hud.w;
                    self.hud_tex_h = hud.h;
                } else if hud.uploaded_gen != hud.gen {
                    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hud.w as i32, hud.h as i32, GL_RGBA, GL_UNSIGNED_BYTE, hud.rgba.as_ptr() as *const c_void);
                }
                (self.gl.use_program)(self.p_hud.prog);
                (self.gl.uniform1i)(self.p_hud.loc("uHudTex"), 0);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                glDisable(GL_BLEND);

                if offscreen_target {
                    let mut out = vec![0u8; w * h * 4];
                    glReadPixels(0, 0, w as i32, h as i32, GL_RGBA, GL_UNSIGNED_BYTE, out.as_mut_ptr() as *mut c_void);
                    (self.gl.bind_fbo)(GL_FRAMEBUFFER, 0);
                    Some(out)
                } else {
                    SwapBuffers(self.hdc);
                    None
                }
            }
        }
    }

    impl Drop for GlRenderer {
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

