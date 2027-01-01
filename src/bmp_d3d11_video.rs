//! Budget Media Player — Stages 1B, 2 & 3: Zero-CUDA Direct3D 11 + HLSL Shader Model 5.0
//! Video HyperTSR (5-tap Catmull-Rom + 4D Glome `S^3` Temporal + Clamped Micro-Clarity),
//! 1/8-Res Bidirectional Optical Flow (Any-Hz `t in [0,1]`, Curved 3-Frame, Static-HUD Lock),
//! Fused 4K HDR10 (`BT.2020 + ST.2084 PQ`, `R10G10B10A2_UNORM`) & Audio Spectrum Visualizer.
//!
//! Runs on ANY Windows 64-bit PC (Intel HD/UHD/Iris, AMD Vega/RDNA, NVIDIA, or WARP).
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `fan_out = 2`:
//! `crate::bmp_audio`, `crate::bmp_shaders`.

use std::time::Instant;

#[cfg(windows)]
pub(crate) use crate::bmp_shaders::{com_vfn, release_com};
use crate::bmp_audio::{AudioAirPreset, HiFi96kUpsampler};
use crate::bmp_shaders::{
    HLSL_PS_AUDIO_VIS, HLSL_PS_DOWNSAMPLE_LUMA, HLSL_PS_FLOW_INTERP, HLSL_PS_HYPERTSR_4K_HDR,
    HLSL_PS_NV12_TO_RGB, HLSL_PS_OPTICAL_FLOW, HLSL_PS_PRESENT, HLSL_VS_FULLSCREEN,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetQualityTier {
    Auto,
    Ultra4k,
    Balanced,
    Eco,
}

impl BudgetQualityTier {
    pub fn label(self) -> &'static str {
        match self {
            BudgetQualityTier::Auto => "Auto",
            BudgetQualityTier::Ultra4k => "Ultra4K",
            BudgetQualityTier::Balanced => "Balanced",
            BudgetQualityTier::Eco => "Eco",
        }
    }

    pub fn cycle(self) -> Self {
        match self {
            BudgetQualityTier::Auto => BudgetQualityTier::Ultra4k,
            BudgetQualityTier::Ultra4k => BudgetQualityTier::Balanced,
            BudgetQualityTier::Balanced => BudgetQualityTier::Eco,
            BudgetQualityTier::Eco => BudgetQualityTier::Auto,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BudgetVideoConfig {
    pub quality: BudgetQualityTier,
    pub hdr10_enabled: bool,
    pub hypertsr_enabled: bool,
    pub optical_flow_enabled: bool,
    pub hdr_peak_nits: f32,
    pub clarity_strength: f32,
}

impl Default for BudgetVideoConfig {
    fn default() -> Self {
        Self {
            quality: BudgetQualityTier::Auto,
            hdr10_enabled: true,
            hypertsr_enabled: true,
            optical_flow_enabled: true,
            hdr_peak_nits: 600.0,
            clarity_strength: 0.45,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BudgetGpuDisplayAudit {
    pub adapter_name: String,
    pub vendor_id: u32,
    pub dedicated_vram_mb: u64,
    pub shared_ram_mb: u64,
    pub is_integrated: bool,
    pub display_width: u32,
    pub display_height: u32,
    pub bits_per_color: u32,
    pub hdr10_active: bool,
    pub max_luminance_nits: f32,
    pub exact_hz: f64,
    pub frame_period_ms: f64,
    pub d3dcompiler_ok: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct BudgetBenchReport {
    pub audit: BudgetGpuDisplayAudit,
    pub shaders_compiled: usize,
    pub offscreen_w: u32,
    pub offscreen_h: u32,
    pub gpu_4k_frame_ms: f64,
    pub gpu_4k_fps: f64,
    pub audio_avx2_used: bool,
    pub audio_10ms_us: f64,
    pub audio_realtime_headroom_x: f64,
    pub audio_peak_dbfs: f32,
}

// ============================================================================
// Pure-Rust D3D11 + DXGI 1.6 + D3DCompile Implementation
// (HLSL SM5.0 sources live in leaf module `crate::bmp_shaders`)
// ============================================================================

#[cfg(windows)]
mod d3d11_win32 {
    use super::{
        BudgetGpuDisplayAudit, BudgetQualityTier, BudgetVideoConfig, HLSL_PS_AUDIO_VIS,
        HLSL_PS_DOWNSAMPLE_LUMA, HLSL_PS_FLOW_INTERP, HLSL_PS_HYPERTSR_4K_HDR,
        HLSL_PS_NV12_TO_RGB, HLSL_PS_OPTICAL_FLOW, HLSL_PS_PRESENT, HLSL_VS_FULLSCREEN,
    };
    use std::ffi::c_void;

    const IID_IDXGIDEVICE: [u8; 16] = [
        0xfa, 0x77, 0xec, 0x54, 0x77, 0x13, 0xe6, 0x44, 0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c,
    ];
    const IID_IDXGIFACTORY2: [u8; 16] = [
        0x1c, 0x3a, 0xc8, 0x50, 0x72, 0xe0, 0x48, 0x4c, 0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0,
    ];
    const IID_IDXGI_OUTPUT6: [u8; 16] = [
        0xe8, 0x46, 0x83, 0x06, 0xec, 0xaa, 0x84, 0x4b, 0xad, 0xd7, 0x13, 0x7f, 0x51, 0x3f, 0x77, 0xa1,
    ];
    const IID_IDXGI_SWAPCHAIN3: [u8; 16] = [
        0xdb, 0x9b, 0xd9, 0x94, 0xf8, 0xf1, 0xb0, 0x4a, 0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1,
    ];
    const IID_ID3D11_TEXTURE2D: [u8; 16] = [
        0xf2, 0xaa, 0x15, 0x6f, 0x08, 0xd2, 0x89, 0x4e, 0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c,
    ];

    const DXGI_FORMAT_R8_UNORM: u32 = 61;
    const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
    const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
    const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
    const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
    const DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020: u32 = 12;
    const DXGI_SWAP_EFFECT_DISCARD: u32 = 0;
    const DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL: u32 = 3;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
    const D3D11_USAGE_DEFAULT: u32 = 0;
    const D3D11_USAGE_DYNAMIC: u32 = 2;
    const D3D11_USAGE_STAGING: u32 = 3;
    const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
    const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
    const D3D11_BIND_CONSTANT_BUFFER: u32 = 0x4;
    const D3D11_CPU_ACCESS_WRITE: u32 = 0x10000;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
    const D3D11_MAP_READ: u32 = 1;
    const D3D11_MAP_WRITE_DISCARD: u32 = 4;
    const D3D11_SDK_VERSION: u32 = 7;
    const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
    const D3D_DRIVER_TYPE_WARP: u32 = 5;
    const D3D_FEATURE_LEVEL_11_1: u32 = 0xB100;
    const D3D_FEATURE_LEVEL_11_0: u32 = 0xB000;
    const D3D_FEATURE_LEVEL_10_1: u32 = 0xA100;
    const D3D_FEATURE_LEVEL_10_0: u32 = 0xA000;
    const D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
    const D3D11_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
    const D3D11_TEXTURE_ADDRESS_CLAMP: u32 = 3;
    const D3D11_COMPARISON_NEVER: u32 = 1;
    const D3D11_FILL_SOLID: u32 = 3;
    const D3D11_CULL_NONE: u32 = 1;

    #[repr(C)]
    struct D3d11RasterizerDesc {
        fill_mode: u32,
        cull_mode: u32,
        front_counter_clockwise: i32,
        depth_bias: i32,
        depth_bias_clamp: f32,
        slope_scaled_depth_bias: f32,
        depth_clip_enable: i32,
        scissor_enable: i32,
        multisample_enable: i32,
        antialiased_line_enable: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u8; 8],
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RectI32 {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiOutputDesc1 {
        device_name: [u16; 32],
        desktop_coords: RectI32,
        attached_to_desktop: i32,
        rotation: u32,
        monitor: *mut c_void,
        bits_per_color: u32,
        color_space: u32,
        red_primary: [f32; 2],
        green_primary: [f32; 2],
        blue_primary: [f32; 2],
        white_point: [f32; 2],
        min_luminance: f32,
        max_luminance: f32,
        max_full_frame_luminance: f32,
    }

    #[repr(C)]
    struct D3d11Tex2dDesc {
        width: u32,
        height: u32,
        mip_levels: u32,
        array_size: u32,
        format: u32,
        sample_count: u32,
        sample_quality: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
    }

    #[repr(C)]
    struct D3d11BufDesc {
        byte_width: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
        structure_byte_stride: u32,
    }

    #[repr(C)]
    struct D3d11SamplerDesc {
        filter: u32,
        address_u: u32,
        address_v: u32,
        address_w: u32,
        mip_lod_bias: f32,
        max_anisotropy: u32,
        comparison_func: u32,
        border_color: [f32; 4],
        min_lod: f32,
        max_lod: f32,
    }

    #[repr(C)]
    struct D3d11Viewport {
        top_left_x: f32,
        top_left_y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    }

    #[repr(C)]
    struct D3d11Mapped {
        p_data: *mut u8,
        row_pitch: u32,
        depth_pitch: u32,
    }

    #[repr(C)]
    struct DxgiSwapChainDesc1 {
        width: u32,
        height: u32,
        format: u32,
        stereo: i32,
        sample_count: u32,
        sample_quality: u32,
        buffer_usage: u32,
        buffer_count: u32,
        scaling: u32,
        swap_effect: u32,
        alpha_mode: u32,
        flags: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(name: *const u8, hfile: *mut c_void, flags: u32) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    #[link(name = "dxgi")]
    extern "system" {
        fn CreateDXGIFactory1(riid: *const [u8; 16], pp_factory: *mut *mut c_void) -> i32;
    }

    #[link(name = "d3d11")]
    extern "system" {
        fn D3D11CreateDevice(
            p_adapter: *mut c_void,
            driver_type: u32,
            software: *mut c_void,
            flags: u32,
            p_feature_levels: *const u32,
            feature_levels: u32,
            sdk_version: u32,
            pp_device: *mut *mut c_void,
            p_feature_level: *mut u32,
            pp_immediate_context: *mut *mut c_void,
        ) -> i32;
    }

    use crate::bmp_shaders::{com_vfn as vfn, release_com};

    fn utf16_arr_to_string(arr: &[u16]) -> String {
        let end = arr.iter().position(|&c| c == 0).unwrap_or(arr.len());
        String::from_utf16_lossy(&arr[..end])
    }

    type FnD3dCompile = unsafe extern "system" fn(
        *const u8,
        usize,
        *const u8,
        *const c_void,
        *const c_void,
        *const u8,
        *const u8,
        u32,
        u32,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;

    unsafe fn load_d3dcompile() -> Option<FnD3dCompile> {
        static FN: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let addr = (*FN.get_or_init(|| {
            for dll in [b"d3dcompiler_47.dll\0".as_slice(), b"d3dcompiler_43.dll\0".as_slice()] {
                let h = crate::deep_hw::load_system_dll_a(dll);
                if h != 0 {
                    let p = GetProcAddress(h, b"D3DCompile\0".as_ptr());
                    if !p.is_null() {
                        return Some(p as usize);
                    }
                }
            }
            for dll in [b"d3dcompiler_47.dll\0".as_ptr(), b"d3dcompiler_43.dll\0".as_ptr()] {
                let h = LoadLibraryExA(dll, std::ptr::null_mut(), 0x0000_0A00);
                if h != 0 {
                    let p = GetProcAddress(h, b"D3DCompile\0".as_ptr());
                    if !p.is_null() {
                        return Some(p as usize);
                    }
                }
            }
            None
        }))?;
        let p = addr as *const c_void;
        // SAFETY: `p` is cached non-null `D3DCompile` matching `FnD3dCompile`.
        Some(std::mem::transmute_copy(&p))
    }

    unsafe fn compile_hlsl(
        compile: FnD3dCompile,
        src: &str,
        entry: &[u8],
        target: &[u8],
    ) -> Result<Vec<u8>, String> {
        let mut blob: *mut c_void = std::ptr::null_mut();
        let mut errs: *mut c_void = std::ptr::null_mut();
        let hr = compile(
            src.as_ptr(),
            src.len(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            entry.as_ptr(),
            target.as_ptr(),
            1 << 15, // D3DCOMPILE_OPTIMIZATION_LEVEL3
            0,
            &mut blob,
            &mut errs,
        );
        if hr < 0 || blob.is_null() {
            let mut msg = format!("D3DCompile hr=0x{:08X}", hr as u32);
            if !errs.is_null() {
                type FnPtr = unsafe extern "system" fn(*mut c_void) -> *const u8;
                type FnSz = unsafe extern "system" fn(*mut c_void) -> usize;
                let fp: FnPtr = vfn(errs, 3);
                let fs: FnSz = vfn(errs, 4);
                let p = fp(errs);
                let sz = fs(errs);
                if !p.is_null() && sz > 0 {
                    // SAFETY: `ID3DBlob::GetBufferPointer`/`GetBufferSize` returned a valid non-null buffer of `sz` bytes.
                    let s = String::from_utf8_lossy(std::slice::from_raw_parts(p, sz));
                    msg.push_str(&format!(": {}", s.trim()));
                }
                release_com(errs);
            }
            return Err(msg);
        }
        if !errs.is_null() {
            release_com(errs);
        }
        type FnPtr = unsafe extern "system" fn(*mut c_void) -> *const u8;
        type FnSz = unsafe extern "system" fn(*mut c_void) -> usize;
        let fp: FnPtr = vfn(blob, 3);
        let fs: FnSz = vfn(blob, 4);
        // SAFETY: `blob` succeeded `D3DCompile`; `GetBufferPointer`/`GetBufferSize` remain valid until `release_com`.
        let bytes = std::slice::from_raw_parts(fp(blob), fs(blob)).to_vec();
        release_com(blob);
        Ok(bytes)
    }

    fn probe_dwm_hz() -> (f64, f64) {
        #[repr(C)]
        struct Rational {
            num: u32,
            den: u32,
        }
        #[repr(C, packed)]
        struct DwmTiming {
            cb_size: u32,
            rate_refresh: Rational,
            qpc_refresh_period: u64,
            rate_compose: Rational,
            rest: [u8; 264],
        }
        unsafe {
            static DWM_MOD: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
            let h = *DWM_MOD.get_or_init(|| crate::deep_hw::load_system_dll_a(b"dwmapi.dll\0"));
            if h == 0 {
                return (60.0, 16.667);
            }
            let p = GetProcAddress(h, b"DwmGetCompositionTimingInfo\0".as_ptr());
            if p.is_null() {
                return (60.0, 16.667);
            }
            type FnDwm = unsafe extern "system" fn(*mut c_void, *mut DwmTiming) -> i32;
            // SAFETY: `p` is non-null `DwmGetCompositionTimingInfo` from `dwmapi.dll` matching `FnDwm`.
            let f: FnDwm = std::mem::transmute_copy(&p);
            let mut info = DwmTiming {
                cb_size: 292,
                rate_refresh: Rational { num: 0, den: 0 },
                qpc_refresh_period: 0,
                rate_compose: Rational { num: 0, den: 0 },
                rest: [0u8; 264],
            };
            if f(std::ptr::null_mut(), &mut info) == 0 && info.rate_refresh.den > 0 {
                let hz = (info.rate_refresh.num as f64) / (info.rate_refresh.den as f64);
                if (20.0..=500.0).contains(&hz) {
                    return (hz, 1000.0 / hz);
                }
            }
            (60.0, 16.667)
        }
    }

    pub fn probe_gpu_and_display() -> BudgetGpuDisplayAudit {
        let (exact_hz, frame_period_ms) = probe_dwm_hz();
        let d3dcompiler_ok = unsafe { load_d3dcompile().is_some() };
        let mut audit = BudgetGpuDisplayAudit {
            exact_hz,
            frame_period_ms,
            d3dcompiler_ok,
            display_width: 1920,
            display_height: 1080,
            bits_per_color: 8,
            ..Default::default()
        };

        unsafe {
            let mut fac: *mut c_void = std::ptr::null_mut();
            if CreateDXGIFactory1(&IID_IDXGIFACTORY2, &mut fac) < 0 || fac.is_null() {
                audit.detail = "CreateDXGIFactory1 failed".to_string();
                return audit;
            }
            type FnEnumA = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type FnEnumO = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type FnDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
            type FnQi = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
            type FnOutDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiOutputDesc1) -> i32;

            let ea: FnEnumA = vfn(fac, 12);
            let mut got_primary = false;
            let mut got_output = false;
            for idx in 0..8u32 {
                let mut ad: *mut c_void = std::ptr::null_mut();
                if ea(fac, idx, &mut ad) != 0 || ad.is_null() {
                    break;
                }
                if !got_primary {
                    let gd: FnDesc1 = vfn(ad, 10);
                    let mut desc = std::mem::zeroed::<DxgiAdapterDesc1>();
                    if gd(ad, &mut desc) == 0 {
                        audit.adapter_name = utf16_arr_to_string(&desc.description);
                        audit.vendor_id = desc.vendor_id;
                        audit.dedicated_vram_mb = (desc.dedicated_video_memory as u64) / (1024 * 1024);
                        audit.shared_ram_mb = (desc.shared_system_memory as u64) / (1024 * 1024);
                        audit.is_integrated = audit.dedicated_vram_mb < 1024;
                        got_primary = true;
                    }
                }
                if !got_output {
                    let eo: FnEnumO = vfn(ad, 7);
                    let mut out: *mut c_void = std::ptr::null_mut();
                    if eo(ad, 0, &mut out) == 0 && !out.is_null() {
                        let qi: FnQi = vfn(out, 0);
                        let mut out6: *mut c_void = std::ptr::null_mut();
                        if qi(out, &IID_IDXGI_OUTPUT6, &mut out6) == 0 && !out6.is_null() {
                            let od: FnOutDesc1 = vfn(out6, 27);
                            let mut d1 = std::mem::zeroed::<DxgiOutputDesc1>();
                            if od(out6, &mut d1) == 0 {
                                audit.display_width = (d1.desktop_coords.right - d1.desktop_coords.left).max(1) as u32;
                                audit.display_height = (d1.desktop_coords.bottom - d1.desktop_coords.top).max(1) as u32;
                                audit.bits_per_color = d1.bits_per_color;
                                audit.hdr10_active = matches!(d1.color_space, 1 | 12 | 13 | 14 | 16);
                                audit.max_luminance_nits = d1.max_luminance;
                                got_output = true;
                            }
                            release_com(out6);
                        }
                        release_com(out);
                    }
                }
                release_com(ad);
                if got_primary && got_output {
                    break;
                }
            }
            release_com(fac);
        }
        audit.detail = format!(
            "{} ({} MiB VRAM) | {}x{} @ {:.2} Hz | HDR10={} ({} bpc, {:.0} nits) | SM5.0={}",
            audit.adapter_name,
            audit.dedicated_vram_mb,
            audit.display_width,
            audit.display_height,
            audit.exact_hz,
            audit.hdr10_active,
            audit.bits_per_color,
            audit.max_luminance_nits,
            audit.d3dcompiler_ok
        );
        audit
    }

    struct TexView {
        tex: *mut c_void,
        srv: *mut c_void,
        rtv: *mut c_void,
        w: u32,
        h: u32,
    }

    impl TexView {
        fn empty() -> Self {
            Self {
                tex: std::ptr::null_mut(),
                srv: std::ptr::null_mut(),
                rtv: std::ptr::null_mut(),
                w: 0,
                h: 0,
            }
        }
        unsafe fn release(&mut self) {
            release_com(self.rtv);
            release_com(self.srv);
            release_com(self.tex);
            *self = Self::empty();
        }
    }

    fn fit_aspect_viewport(src_w: u32, src_h: u32, out_w: u32, out_h: u32) -> (f32, f32, f32, f32) {
        let ow = out_w.max(1) as f32;
        let oh = out_h.max(1) as f32;
        if src_w == 0 || src_h == 0 {
            return (0.0, 0.0, ow, oh);
        }
        let sa = (src_w as f32) / (src_h as f32);
        let da = ow / oh;
        if (sa - da).abs() < 0.005 {
            (0.0, 0.0, ow, oh)
        } else if sa > da {
            let vh = (ow / sa).max(1.0);
            (0.0, (oh - vh) * 0.5, ow, vh)
        } else {
            let vw = (oh * sa).max(1.0);
            ((ow - vw) * 0.5, 0.0, vw, oh)
        }
    }

    pub struct NativeD3d11Renderer {
        dev: *mut c_void,
        ctx: *mut c_void,
        swapchain: *mut c_void,
        back_rtv: *mut c_void,
        swapchain_fmt: u32,
        swapchain_buffers: u32,
        sampler: *mut c_void,
        rs_nocull: *mut c_void,
        vs_fs: *mut c_void,
        ps_nv12: *mut c_void,
        ps_down: *mut c_void,
        ps_flow: *mut c_void,
        ps_interp: *mut c_void,
        ps_hypertsr: *mut c_void,
        ps_present: *mut c_void,
        ps_vis: *mut c_void,
        cb_down: *mut c_void,
        cb_flow: *mut c_void,
        cb_interp: *mut c_void,
        cb_hyper: *mut c_void,
        cb_present: *mut c_void,
        cb_vis: *mut c_void,
        tex_y: TexView,
        tex_uv: TexView,
        rgb_ring: [TexView; 3],
        luma_ring: [TexView; 3],
        flow_tex: TexView,
        interp_tex: TexView,
        hist_tex: [TexView; 2],
        offscreen_out: TexView,
        offscreen_fmt: u32,
        ring_idx: usize,
        hist_idx: usize,
        is_integrated_gpu: bool,
        pub src_w: u32,
        pub src_h: u32,
        pub out_w: u32,
        pub out_h: u32,
        pub hdr_swapchain_active: bool,
        pub frame_counter: u64,
        pub shaders_compiled: usize,
    }

    impl NativeD3d11Renderer {
        unsafe fn create_tex_view(
            dev: *mut c_void,
            w: u32,
            h: u32,
            fmt: u32,
            dynamic: bool,
            with_rtv: bool,
        ) -> Result<TexView, String> {
            let desc = D3d11Tex2dDesc {
                width: w.max(1),
                height: h.max(1),
                mip_levels: 1,
                array_size: 1,
                format: fmt,
                sample_count: 1,
                sample_quality: 0,
                usage: if dynamic { D3D11_USAGE_DYNAMIC } else { D3D11_USAGE_DEFAULT },
                bind_flags: D3D11_BIND_SHADER_RESOURCE | if with_rtv { D3D11_BIND_RENDER_TARGET } else { 0 },
                cpu_access_flags: if dynamic { D3D11_CPU_ACCESS_WRITE } else { 0 },
                misc_flags: 0,
            };
            type FnTex = unsafe extern "system" fn(*mut c_void, *const D3d11Tex2dDesc, *const c_void, *mut *mut c_void) -> i32;
            type FnSrv = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> i32;
            type FnRtv = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> i32;
            let ct: FnTex = vfn(dev, 5);
            let mut tex: *mut c_void = std::ptr::null_mut();
            let hr = ct(dev, &desc, std::ptr::null(), &mut tex);
            if hr < 0 || tex.is_null() {
                return Err(format!("CreateTexture2D({w}x{h}, fmt={fmt}) hr=0x{:08X}", hr as u32));
            }
            let cs: FnSrv = vfn(dev, 7);
            let mut srv: *mut c_void = std::ptr::null_mut();
            let hr_srv = cs(dev, tex, std::ptr::null(), &mut srv);
            if hr_srv < 0 || srv.is_null() {
                release_com(tex);
                return Err(format!("CreateShaderResourceView({w}x{h}, fmt={fmt}) hr=0x{:08X}", hr_srv as u32));
            }
            let mut rtv: *mut c_void = std::ptr::null_mut();
            if with_rtv {
                let cr: FnRtv = vfn(dev, 9);
                let hr_rtv = cr(dev, tex, std::ptr::null(), &mut rtv);
                if hr_rtv < 0 || rtv.is_null() {
                    release_com(srv);
                    release_com(tex);
                    return Err(format!("CreateRenderTargetView({w}x{h}, fmt={fmt}) hr=0x{:08X}", hr_rtv as u32));
                }
            }
            Ok(TexView { tex, srv, rtv, w, h })
        }

        unsafe fn create_cb(dev: *mut c_void, bytes: u32) -> Result<*mut c_void, String> {
            let desc = D3d11BufDesc {
                byte_width: (bytes + 15) & !15,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_CONSTANT_BUFFER,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            type FnBuf = unsafe extern "system" fn(*mut c_void, *const D3d11BufDesc, *const c_void, *mut *mut c_void) -> i32;
            let f: FnBuf = vfn(dev, 3);
            let mut b: *mut c_void = std::ptr::null_mut();
            let hr = f(dev, &desc, std::ptr::null(), &mut b);
            if hr < 0 || b.is_null() {
                Err(format!("CreateBuffer hr=0x{:08X}", hr as u32))
            } else {
                Ok(b)
            }
        }

        unsafe fn get_factory_from_device(dev: *mut c_void) -> *mut c_void {
            type FnQi = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
            type FnGetAd = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            type FnGetPar = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
            let qi: FnQi = vfn(dev, 0);
            let mut dxgi_dev: *mut c_void = std::ptr::null_mut();
            if qi(dev, &IID_IDXGIDEVICE, &mut dxgi_dev) == 0 && !dxgi_dev.is_null() {
                let get_ad: FnGetAd = vfn(dxgi_dev, 7);
                let mut adapter: *mut c_void = std::ptr::null_mut();
                if get_ad(dxgi_dev, &mut adapter) == 0 && !adapter.is_null() {
                    let get_par: FnGetPar = vfn(adapter, 6);
                    let mut fac: *mut c_void = std::ptr::null_mut();
                    let hr = get_par(adapter, &IID_IDXGIFACTORY2, &mut fac);
                    release_com(adapter);
                    release_com(dxgi_dev);
                    if hr == 0 && !fac.is_null() {
                        return fac;
                    }
                } else {
                    release_com(dxgi_dev);
                }
            }
            let mut fac: *mut c_void = std::ptr::null_mut();
            let _ = CreateDXGIFactory1(&IID_IDXGIFACTORY2, &mut fac);
            fac
        }

        pub fn new(hwnd: *mut c_void, out_w: u32, out_h: u32, want_hdr10: bool) -> Result<Self, String> {
            unsafe {
                let compile = load_d3dcompile().ok_or("d3dcompiler_47.dll / d3dcompiler_43.dll unavailable")?;
                let fls_11_1 = [
                    D3D_FEATURE_LEVEL_11_1,
                    D3D_FEATURE_LEVEL_11_0,
                    D3D_FEATURE_LEVEL_10_1,
                    D3D_FEATURE_LEVEL_10_0,
                ];
                let fls_11_0 = [
                    D3D_FEATURE_LEVEL_11_0,
                    D3D_FEATURE_LEVEL_10_1,
                    D3D_FEATURE_LEVEL_10_0,
                ];
                let mut dev: *mut c_void = std::ptr::null_mut();
                let mut ctx: *mut c_void = std::ptr::null_mut();
                let mut out_fl = 0u32;
                let mut hr = D3D11CreateDevice(
                    std::ptr::null_mut(),
                    D3D_DRIVER_TYPE_HARDWARE,
                    std::ptr::null_mut(),
                    0,
                    fls_11_1.as_ptr(),
                    fls_11_1.len() as u32,
                    D3D11_SDK_VERSION,
                    &mut dev,
                    &mut out_fl,
                    &mut ctx,
                );
                if hr < 0 || dev.is_null() {
                    hr = D3D11CreateDevice(
                        std::ptr::null_mut(),
                        D3D_DRIVER_TYPE_HARDWARE,
                        std::ptr::null_mut(),
                        0,
                        fls_11_0.as_ptr(),
                        fls_11_0.len() as u32,
                        D3D11_SDK_VERSION,
                        &mut dev,
                        &mut out_fl,
                        &mut ctx,
                    );
                }
                if hr < 0 || dev.is_null() {
                    hr = D3D11CreateDevice(
                        std::ptr::null_mut(),
                        D3D_DRIVER_TYPE_WARP,
                        std::ptr::null_mut(),
                        0,
                        fls_11_0.as_ptr(),
                        fls_11_0.len() as u32,
                        D3D11_SDK_VERSION,
                        &mut dev,
                        &mut out_fl,
                        &mut ctx,
                    );
                }
                if hr < 0 || dev.is_null() || ctx.is_null() {
                    return Err(format!("D3D11CreateDevice failed hr=0x{:08X}", hr as u32));
                }

                // Determine if adapter is integrated (< 1 GiB dedicated VRAM).
                let mut is_integrated_gpu = false;
                {
                    type FnQi = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
                    type FnGetAd = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
                    type FnDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
                    let qi: FnQi = vfn(dev, 0);
                    let mut dxgi_dev: *mut c_void = std::ptr::null_mut();
                    if qi(dev, &IID_IDXGIDEVICE, &mut dxgi_dev) == 0 && !dxgi_dev.is_null() {
                        let ga: FnGetAd = vfn(dxgi_dev, 7);
                        let mut ad: *mut c_void = std::ptr::null_mut();
                        if ga(dxgi_dev, &mut ad) == 0 && !ad.is_null() {
                            // IDXGIAdapter::GetDesc is vtable slot 8 (works on both IDXGIAdapter & IDXGIAdapter1).
                            let gd: FnDesc1 = vfn(ad, 8);
                            let mut desc = std::mem::zeroed::<DxgiAdapterDesc1>();
                            if gd(ad, &mut desc) == 0 {
                                is_integrated_gpu = (desc.dedicated_video_memory as u64) < (1024 * 1024 * 1024);
                            }
                            release_com(ad);
                        }
                        release_com(dxgi_dev);
                    }
                }

                // Compile all 8 shaders live (SM5.0 for FL11+, SM4.0 fallback for FL10.x).
                let (vs_tgt, ps_tgt): (&[u8], &[u8]) = if out_fl >= D3D_FEATURE_LEVEL_11_0 {
                    (b"vs_5_0\0", b"ps_5_0\0")
                } else {
                    (b"vs_4_0\0", b"ps_4_0\0")
                };
                let b_vs = compile_hlsl(compile, HLSL_VS_FULLSCREEN, b"main\0", vs_tgt)?;
                let b_nv = compile_hlsl(compile, HLSL_PS_NV12_TO_RGB, b"main\0", ps_tgt)?;
                let b_dn = compile_hlsl(compile, HLSL_PS_DOWNSAMPLE_LUMA, b"main\0", ps_tgt)?;
                let b_fl = compile_hlsl(compile, HLSL_PS_OPTICAL_FLOW, b"main\0", ps_tgt)?;
                let b_in = compile_hlsl(compile, HLSL_PS_FLOW_INTERP, b"main\0", ps_tgt)?;
                let b_ht = compile_hlsl(compile, HLSL_PS_HYPERTSR_4K_HDR, b"main\0", ps_tgt)?;
                let b_pr = compile_hlsl(compile, HLSL_PS_PRESENT, b"main\0", ps_tgt)?;
                let b_vi = compile_hlsl(compile, HLSL_PS_AUDIO_VIS, b"main\0", ps_tgt)?;

                type FnVs = unsafe extern "system" fn(*mut c_void, *const u8, usize, *mut c_void, *mut *mut c_void) -> i32;
                type FnPs = unsafe extern "system" fn(*mut c_void, *const u8, usize, *mut c_void, *mut *mut c_void) -> i32;
                let cvs: FnVs = vfn(dev, 12);
                let cps: FnPs = vfn(dev, 15);
                let create_ps = |label: &str, bytes: &[u8]| -> Result<*mut c_void, String> {
                    let mut p: *mut c_void = std::ptr::null_mut();
                    let shr = cps(dev, bytes.as_ptr(), bytes.len(), std::ptr::null_mut(), &mut p);
                    if shr < 0 || p.is_null() {
                        Err(format!("CreatePixelShader({label}) hr=0x{:08X}", shr as u32))
                    } else {
                        Ok(p)
                    }
                };
                let mut vs_fs: *mut c_void = std::ptr::null_mut();
                let vhr = cvs(dev, b_vs.as_ptr(), b_vs.len(), std::ptr::null_mut(), &mut vs_fs);
                if vhr < 0 || vs_fs.is_null() {
                    release_com(ctx);
                    release_com(dev);
                    return Err(format!("CreateVertexShader hr=0x{:08X}", vhr as u32));
                }
                let ps_nv12 = create_ps("nv12", &b_nv)?;
                let ps_down = create_ps("down", &b_dn)?;
                let ps_flow = create_ps("flow", &b_fl)?;
                let ps_interp = create_ps("interp", &b_in)?;
                let ps_hypertsr = create_ps("hypertsr", &b_ht)?;
                let ps_present = create_ps("present", &b_pr)?;
                let ps_vis = create_ps("vis", &b_vi)?;

                let samp_desc = D3d11SamplerDesc {
                    filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                    address_u: D3D11_TEXTURE_ADDRESS_CLAMP,
                    address_v: D3D11_TEXTURE_ADDRESS_CLAMP,
                    address_w: D3D11_TEXTURE_ADDRESS_CLAMP,
                    mip_lod_bias: 0.0,
                    max_anisotropy: 1,
                    comparison_func: D3D11_COMPARISON_NEVER,
                    border_color: [0.0; 4],
                    min_lod: 0.0,
                    max_lod: f32::MAX,
                };
                type FnSamp = unsafe extern "system" fn(*mut c_void, *const D3d11SamplerDesc, *mut *mut c_void) -> i32;
                let csamp: FnSamp = vfn(dev, 23);
                let mut sampler: *mut c_void = std::ptr::null_mut();
                let sm_hr = csamp(dev, &samp_desc, &mut sampler);
                if sm_hr < 0 || sampler.is_null() {
                    return Err(format!("CreateSamplerState hr=0x{:08X}", sm_hr as u32));
                }

                // Explicit no-cull rasterizer state so fullscreen triangles are never backface-culled.
                let rs_desc = D3d11RasterizerDesc {
                    fill_mode: D3D11_FILL_SOLID,
                    cull_mode: D3D11_CULL_NONE,
                    front_counter_clockwise: 0,
                    depth_bias: 0,
                    depth_bias_clamp: 0.0,
                    slope_scaled_depth_bias: 0.0,
                    depth_clip_enable: 1,
                    scissor_enable: 0,
                    multisample_enable: 0,
                    antialiased_line_enable: 0,
                };
                type FnRs = unsafe extern "system" fn(*mut c_void, *const D3d11RasterizerDesc, *mut *mut c_void) -> i32;
                let crs: FnRs = vfn(dev, 22);
                let mut rs_nocull: *mut c_void = std::ptr::null_mut();
                let rs_hr = crs(dev, &rs_desc, &mut rs_nocull);
                if rs_hr < 0 || rs_nocull.is_null() {
                    return Err(format!("CreateRasterizerState hr=0x{:08X}", rs_hr as u32));
                }

                let cb_down = Self::create_cb(dev, 16)?;
                let cb_flow = Self::create_cb(dev, 16)?;
                let cb_interp = Self::create_cb(dev, 16)?;
                let cb_hyper = Self::create_cb(dev, 48)?;
                let cb_present = Self::create_cb(dev, 16)?;
                let cb_vis = Self::create_cb(dev, 144)?;

                let mut swapchain: *mut c_void = std::ptr::null_mut();
                let mut back_rtv: *mut c_void = std::ptr::null_mut();
                let mut hdr_swapchain_active = false;
                let mut swapchain_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
                let mut swapchain_buffers = 2u32;
                let mut offscreen_out = TexView::empty();
                let mut offscreen_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;

                if !hwnd.is_null() {
                    let fac = Self::get_factory_from_device(dev);
                    if fac.is_null() {
                        return Err("Failed to acquire IDXGIFactory2 from D3D11 device".to_string());
                    }
                    type FnCsc = unsafe extern "system" fn(
                        *mut c_void,
                        *mut c_void,
                        *mut c_void,
                        *const DxgiSwapChainDesc1,
                        *const c_void,
                        *mut c_void,
                        *mut *mut c_void,
                    ) -> i32;
                    let csc: FnCsc = vfn(fac, 15);
                    let mut attempts: Vec<(u32, u32, u32, bool)> = Vec::with_capacity(4);
                    if want_hdr10 {
                        attempts.push((DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_SWAP_EFFECT_FLIP_DISCARD, 2, true));
                    }
                    attempts.push((DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SWAP_EFFECT_FLIP_DISCARD, 2, false));
                    attempts.push((DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL, 2, false));
                    attempts.push((DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SWAP_EFFECT_DISCARD, 1, false));

                    let mut last_hr = -1i32;
                    for (fmt, effect, bufs, try_hdr) in attempts {
                        let sc_desc = DxgiSwapChainDesc1 {
                            width: out_w.max(64),
                            height: out_h.max(64),
                            format: fmt,
                            stereo: 0,
                            sample_count: 1,
                            sample_quality: 0,
                            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                            buffer_count: bufs,
                            scaling: 0,
                            swap_effect: effect,
                            alpha_mode: 0,
                            flags: 0,
                        };
                        let mut sc1: *mut c_void = std::ptr::null_mut();
                        let rc = csc(fac, dev, hwnd, &sc_desc, std::ptr::null(), std::ptr::null_mut(), &mut sc1);
                        if rc == 0 && !sc1.is_null() {
                            if try_hdr {
                                type FnQi = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
                                let qi: FnQi = vfn(sc1, 0);
                                let mut sc3: *mut c_void = std::ptr::null_mut();
                                if qi(sc1, &IID_IDXGI_SWAPCHAIN3, &mut sc3) == 0 && !sc3.is_null() {
                                    type FnCs = unsafe extern "system" fn(*mut c_void, u32) -> i32;
                                    let set_cs: FnCs = vfn(sc3, 38);
                                    if set_cs(sc3, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) == 0 {
                                        hdr_swapchain_active = true;
                                    }
                                    release_com(sc3);
                                }
                            }
                            swapchain = sc1;
                            swapchain_fmt = fmt;
                            swapchain_buffers = bufs;
                            back_rtv = Self::make_backbuffer_rtv(dev, swapchain)?;
                            break;
                        }
                        last_hr = rc;
                    }
                    release_com(fac);
                    if swapchain.is_null() {
                        return Err(format!("CreateSwapChainForHwnd failed on all 4 tiers hr=0x{:08X}", last_hr as u32));
                    }
                } else {
                    offscreen_fmt = if want_hdr10 {
                        DXGI_FORMAT_R10G10B10A2_UNORM
                    } else {
                        DXGI_FORMAT_R8G8B8A8_UNORM
                    };
                    offscreen_out = Self::create_tex_view(dev, out_w.max(64), out_h.max(64), offscreen_fmt, false, true)?;
                    hdr_swapchain_active = want_hdr10;
                }

                let mut r = Self {
                    dev,
                    ctx,
                    swapchain,
                    back_rtv,
                    swapchain_fmt,
                    swapchain_buffers,
                    sampler,
                    rs_nocull,
                    vs_fs,
                    ps_nv12,
                    ps_down,
                    ps_flow,
                    ps_interp,
                    ps_hypertsr,
                    ps_present,
                    ps_vis,
                    cb_down,
                    cb_flow,
                    cb_interp,
                    cb_hyper,
                    cb_present,
                    cb_vis,
                    tex_y: TexView::empty(),
                    tex_uv: TexView::empty(),
                    rgb_ring: [TexView::empty(), TexView::empty(), TexView::empty()],
                    luma_ring: [TexView::empty(), TexView::empty(), TexView::empty()],
                    flow_tex: TexView::empty(),
                    interp_tex: TexView::empty(),
                    hist_tex: [TexView::empty(), TexView::empty()],
                    offscreen_out,
                    offscreen_fmt,
                    ring_idx: 0,
                    hist_idx: 0,
                    is_integrated_gpu,
                    src_w: 0,
                    src_h: 0,
                    out_w: out_w.max(64),
                    out_h: out_h.max(64),
                    hdr_swapchain_active,
                    frame_counter: 0,
                    shaders_compiled: 8,
                };
                r.ensure_history_buffers(out_w.max(64), out_h.max(64))?;
                Ok(r)
            }
        }

        unsafe fn make_backbuffer_rtv(dev: *mut c_void, sc: *mut c_void) -> Result<*mut c_void, String> {
            type FnGb = unsafe extern "system" fn(*mut c_void, u32, *const [u8; 16], *mut *mut c_void) -> i32;
            type FnRtv = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> i32;
            let gb: FnGb = vfn(sc, 9);
            let mut bb: *mut c_void = std::ptr::null_mut();
            let hr = gb(sc, 0, &IID_ID3D11_TEXTURE2D, &mut bb);
            if hr < 0 || bb.is_null() {
                return Err(format!("SwapChain GetBuffer hr=0x{:08X}", hr as u32));
            }
            let cr: FnRtv = vfn(dev, 9);
            let mut rtv: *mut c_void = std::ptr::null_mut();
            let hr2 = cr(dev, bb, std::ptr::null(), &mut rtv);
            release_com(bb);
            if hr2 < 0 || rtv.is_null() {
                return Err(format!("CreateRenderTargetView hr=0x{:08X}", hr2 as u32));
            }
            Ok(rtv)
        }

        unsafe fn ensure_source_buffers(&mut self, w: u32, h: u32) -> Result<(), String> {
            let sw = (w / 2).max(32) * 2;
            let sh = (h / 2).max(32) * 2;
            if self.src_w == sw && self.src_h == sh && !self.tex_y.tex.is_null() {
                return Ok(());
            }
            self.tex_y.release();
            self.tex_uv.release();
            for t in &mut self.rgb_ring {
                t.release();
            }
            for t in &mut self.luma_ring {
                t.release();
            }
            self.flow_tex.release();
            self.interp_tex.release();

            let fw = (sw / 8).max(16);
            let fh = (sh / 8).max(16);
            self.tex_y = Self::create_tex_view(self.dev, sw, sh, DXGI_FORMAT_R8_UNORM, true, false)?;
            self.tex_uv = Self::create_tex_view(self.dev, sw / 2, sh / 2, DXGI_FORMAT_R8G8_UNORM, true, false)?;
            for i in 0..3 {
                self.rgb_ring[i] = Self::create_tex_view(self.dev, sw, sh, DXGI_FORMAT_R8G8B8A8_UNORM, false, true)?;
                self.luma_ring[i] = Self::create_tex_view(self.dev, fw, fh, DXGI_FORMAT_R8_UNORM, false, true)?;
            }
            self.flow_tex = Self::create_tex_view(self.dev, fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT, false, true)?;
            self.interp_tex = Self::create_tex_view(self.dev, sw, sh, DXGI_FORMAT_R8G8B8A8_UNORM, false, true)?;
            self.src_w = sw;
            self.src_h = sh;
            self.frame_counter = 0;
            Ok(())
        }

        unsafe fn ensure_history_buffers(&mut self, w: u32, h: u32) -> Result<(), String> {
            let ow = w.max(64);
            let oh = h.max(64);
            if self.hist_tex[0].w == ow && self.hist_tex[0].h == oh && !self.hist_tex[0].tex.is_null() {
                return Ok(());
            }
            for t in &mut self.hist_tex {
                t.release();
            }
            // Keep temporal history in clean sRGB R8G8B8A8_UNORM (no PQ encoding inside feedback loop).
            let fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
            self.hist_tex[0] = Self::create_tex_view(self.dev, ow, oh, fmt, false, true)?;
            self.hist_tex[1] = Self::create_tex_view(self.dev, ow, oh, fmt, false, true)?;
            self.out_w = ow;
            self.out_h = oh;
            Ok(())
        }

        pub fn reset_temporal_state(&mut self) {
            self.frame_counter = 0;
        }

        unsafe fn set_viewport(&self, x: f32, y: f32, w: f32, h: f32) {
            type FnVp = unsafe extern "system" fn(*mut c_void, u32, *const D3d11Viewport);
            let vp: FnVp = vfn(self.ctx, 44);
            let v = D3d11Viewport {
                top_left_x: x,
                top_left_y: y,
                width: w.max(1.0),
                height: h.max(1.0),
                min_depth: 0.0,
                max_depth: 1.0,
            };
            vp(self.ctx, 1, &v);
        }

        unsafe fn clear_rtv(&self, rtv: *mut c_void, rgba: [f32; 4]) {
            type FnClr = unsafe extern "system" fn(*mut c_void, *mut c_void, *const [f32; 4]);
            let clr: FnClr = vfn(self.ctx, 50);
            clr(self.ctx, rtv, &rgba);
        }

        unsafe fn unbind_srvs(&self) {
            let nulls: [*mut c_void; 4] = [std::ptr::null_mut(); 4];
            type FnSrv = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
            let f: FnSrv = vfn(self.ctx, 8);
            f(self.ctx, 0, 4, nulls.as_ptr());
        }

        unsafe fn set_pass_common(&self, rtv: *mut c_void, w: u32, h: u32, ps: *mut c_void) {
            type FnOm = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void);
            type FnBlend = unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32, u32);
            type FnDs = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
            type FnRs = unsafe extern "system" fn(*mut c_void, *mut c_void);
            type FnVs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
            type FnPs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
            type FnIa = unsafe extern "system" fn(*mut c_void, *mut c_void);
            type FnTop = unsafe extern "system" fn(*mut c_void, u32);
            type FnSmp = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);

            let om: FnOm = vfn(self.ctx, 33);
            let blend: FnBlend = vfn(self.ctx, 35);
            let ds: FnDs = vfn(self.ctx, 36);
            let rs: FnRs = vfn(self.ctx, 43);
            let svs: FnVs = vfn(self.ctx, 11);
            let sps: FnPs = vfn(self.ctx, 9);
            let il: FnIa = vfn(self.ctx, 17);
            let top: FnTop = vfn(self.ctx, 24);
            let ssmp: FnSmp = vfn(self.ctx, 10);

            om(self.ctx, 1, &rtv, std::ptr::null_mut());
            blend(self.ctx, std::ptr::null_mut(), std::ptr::null(), 0xFFFF_FFFF);
            ds(self.ctx, std::ptr::null_mut(), 0);
            rs(self.ctx, self.rs_nocull);
            self.set_viewport(0.0, 0.0, w as f32, h as f32);
            il(self.ctx, std::ptr::null_mut());
            top(self.ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            svs(self.ctx, self.vs_fs, std::ptr::null(), 0);
            sps(self.ctx, ps, std::ptr::null(), 0);
            ssmp(self.ctx, 0, 1, &self.sampler);
        }

        unsafe fn update_cb<T>(&self, buf: *mut c_void, data: &T) {
            type FnUpd = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const c_void, u32, u32);
            let f: FnUpd = vfn(self.ctx, 48);
            f(self.ctx, buf, 0, std::ptr::null(), (data as *const T) as *const c_void, 0, 0);
        }

        unsafe fn draw_fs(&self) {
            type FnDraw = unsafe extern "system" fn(*mut c_void, u32, u32);
            let f: FnDraw = vfn(self.ctx, 13);
            f(self.ctx, 3, 0);
        }

        pub fn upload_nv12(&mut self, w: u32, h: u32, y: &[u8], uv: &[u8]) -> Result<(), String> {
            unsafe {
                self.ensure_source_buffers(w, h)?;
                type FnMap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3d11Mapped) -> i32;
                type FnUnmap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
                let map: FnMap = vfn(self.ctx, 14);
                let unmap: FnUnmap = vfn(self.ctx, 15);

                let sw = self.src_w as usize;
                let sh = self.src_h as usize;

                let mut mp = std::mem::zeroed::<D3d11Mapped>();
                if map(self.ctx, self.tex_y.tex, 0, D3D11_MAP_WRITE_DISCARD, 0, &mut mp) == 0 && !mp.p_data.is_null() {
                    let dst_pitch = mp.row_pitch as usize;
                    let cw = sw.min(dst_pitch);
                    for row in 0..sh {
                        let s0 = row * sw;
                        if s0 + cw <= y.len() {
                            // SAFETY: Mapped D3D11 Y plane row has `dst_pitch` bytes and `cw <= sw.min(dst_pitch)`.
                            std::ptr::copy_nonoverlapping(y.as_ptr().add(s0), mp.p_data.add(row * dst_pitch), cw);
                        }
                    }
                    unmap(self.ctx, self.tex_y.tex, 0);
                }
                if map(self.ctx, self.tex_uv.tex, 0, D3D11_MAP_WRITE_DISCARD, 0, &mut mp) == 0 && !mp.p_data.is_null() {
                    let dst_pitch = mp.row_pitch as usize;
                    let cw = sw.min(dst_pitch);
                    let uvh = sh / 2;
                    for row in 0..uvh {
                        let s0 = row * sw;
                        if s0 + cw <= uv.len() {
                            // SAFETY: Mapped D3D11 UV plane row has `dst_pitch` bytes and `cw <= sw.min(dst_pitch)`.
                            std::ptr::copy_nonoverlapping(uv.as_ptr().add(s0), mp.p_data.add(row * dst_pitch), cw);
                        }
                    }
                    unmap(self.ctx, self.tex_uv.tex, 0);
                }

                // Advance ring slot & run NV12->RGB + 1/8-res luma downsample.
                self.ring_idx = (self.ring_idx + 1) % 3;
                let cur = self.ring_idx;
                let p1 = (cur + 2) % 3;
                let p2 = (cur + 1) % 3;

                type FnSrv = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
                type FnCb = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
                let ssrv: FnSrv = vfn(self.ctx, 8);
                let scb: FnCb = vfn(self.ctx, 16);

                // Pass 1: NV12 -> RGB+Luma
                self.unbind_srvs();
                self.set_pass_common(self.rgb_ring[cur].rtv, self.src_w, self.src_h, self.ps_nv12);
                let srvs1 = [self.tex_y.srv, self.tex_uv.srv];
                ssrv(self.ctx, 0, 2, srvs1.as_ptr());
                self.draw_fs();

                // Pass 2: 1/8-res luma pyramid
                let fw = self.flow_tex.w;
                let fh = self.flow_tex.h;
                let dn_cb = [1.0f32 / (self.src_w as f32), 1.0f32 / (self.src_h as f32), 0.0, 0.0];
                self.unbind_srvs();
                self.update_cb(self.cb_down, &dn_cb);
                self.set_pass_common(self.luma_ring[cur].rtv, fw, fh, self.ps_down);
                ssrv(self.ctx, 0, 1, &self.rgb_ring[cur].srv);
                scb(self.ctx, 0, 1, &self.cb_down);
                self.draw_fs();

                // Pass 3: Optical flow at 1/8-res (once >= 2 frames uploaded).
                let radius = if self.is_integrated_gpu { 3.0f32 } else { 4.0f32 };
                let fl_cb = [1.0f32 / (fw as f32), 1.0f32 / (fh as f32), radius, 0.24f32 * 9.0];
                self.unbind_srvs();
                self.update_cb(self.cb_flow, &fl_cb);
                self.set_pass_common(self.flow_tex.rtv, fw, fh, self.ps_flow);
                let srvs3 = [self.luma_ring[p2].srv, self.luma_ring[p1].srv, self.luma_ring[cur].srv];
                ssrv(self.ctx, 0, 3, srvs3.as_ptr());
                scb(self.ctx, 0, 1, &self.cb_flow);
                self.draw_fs();

                self.frame_counter += 1;
                Ok(())
            }
        }

        pub fn render_video(&mut self, t_frac: f32, cfg: &BudgetVideoConfig) -> Result<(), String> {
            if self.src_w == 0 || self.src_h == 0 {
                return Ok(());
            }
            unsafe {
                let cur = self.ring_idx;
                let p1 = (cur + 2) % 3;
                let p2 = (cur + 1) % 3;
                let h_prev = self.hist_idx;
                let h_cur = 1 - self.hist_idx;

                type FnSrv = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
                type FnCb = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
                let ssrv: FnSrv = vfn(self.ctx, 8);
                let scb: FnCb = vfn(self.ctx, 16);

                let (allow_flow, clarity_scale) = match cfg.quality {
                    BudgetQualityTier::Ultra4k => (true, 1.0f32),
                    BudgetQualityTier::Auto => (true, 1.0f32),
                    BudgetQualityTier::Balanced => (true, 0.85f32),
                    BudgetQualityTier::Eco => (false, 0.65f32),
                };

                // Pass 4: Flow-Before-4K synthesis at continuous `t_frac` for ANY screen Hz.
                let flow_on = cfg.optical_flow_enabled && allow_flow && self.frame_counter >= 3;
                let safe_t = if self.frame_counter < 2 { 1.0f32 } else { t_frac.clamp(0.0, 1.0) };
                let in_cb = [safe_t, if flow_on { 1.0f32 } else { 0.0f32 }, 0.0, 0.0];
                self.unbind_srvs();
                self.update_cb(self.cb_interp, &in_cb);
                self.set_pass_common(self.interp_tex.rtv, self.src_w, self.src_h, self.ps_flow_interp_handle());
                let srvs4 = [self.rgb_ring[p2].srv, self.rgb_ring[p1].srv, self.rgb_ring[cur].srv, self.flow_tex.srv];
                ssrv(self.ctx, 0, 4, srvs4.as_ptr());
                scb(self.ctx, 0, 1, &self.cb_interp);
                self.draw_fs();

                // Pass 5: HyperTSR 4K clean sRGB into temporal history buffer (no PQ feedback!).
                let use_hdr = cfg.hdr10_enabled && self.hdr_swapchain_active;
                let hyp_cb: [f32; 12] = [
                    1.0 / (self.src_w as f32),
                    1.0 / (self.src_h as f32),
                    1.0 / (self.out_w as f32),
                    1.0 / (self.out_h as f32),
                    if cfg.hypertsr_enabled { 1.0 } else { 0.0 },
                    0.0,
                    cfg.hdr_peak_nits.clamp(250.0, 4000.0),
                    (cfg.clarity_strength * clarity_scale).clamp(0.0, 1.2),
                    (self.frame_counter % 1024) as f32,
                    if self.frame_counter <= 2 { 1.0 } else { 0.0 },
                    0.0,
                    0.0,
                ];
                self.unbind_srvs();
                self.update_cb(self.cb_hyper, &hyp_cb);
                self.set_pass_common(self.hist_tex[h_cur].rtv, self.out_w, self.out_h, self.ps_hypertsr);
                let srvs5 = [self.interp_tex.srv, self.hist_tex[h_prev].srv, self.flow_tex.srv];
                ssrv(self.ctx, 0, 3, srvs5.as_ptr());
                scb(self.ctx, 0, 1, &self.cb_hyper);
                self.draw_fs();

                // Pass 6: Present to swapchain backbuffer (or offscreen texture) with aspect-preserving
                // letterbox/pillarbox viewport and single-pass optional SDR->HDR10 BT.2020 PQ conversion.
                let target_rtv = if !self.back_rtv.is_null() {
                    self.back_rtv
                } else {
                    self.offscreen_out.rtv
                };
                if !target_rtv.is_null() {
                    let pr_cb: [f32; 4] = [
                        if use_hdr { 1.0 } else { 0.0 },
                        cfg.hdr_peak_nits.clamp(250.0, 4000.0),
                        (self.frame_counter % 1024) as f32,
                        0.0,
                    ];
                    let (vx, vy, vw, vh) = fit_aspect_viewport(self.src_w, self.src_h, self.out_w, self.out_h);
                    self.unbind_srvs();
                    self.clear_rtv(target_rtv, [0.0, 0.0, 0.0, 1.0]);
                    self.update_cb(self.cb_present, &pr_cb);
                    self.set_pass_common(target_rtv, self.out_w, self.out_h, self.ps_present);
                    self.set_viewport(vx, vy, vw, vh);
                    ssrv(self.ctx, 0, 1, &self.hist_tex[h_cur].srv);
                    scb(self.ctx, 0, 1, &self.cb_present);
                    self.draw_fs();
                }
                self.unbind_srvs();
                self.hist_idx = h_cur;
                Ok(())
            }
        }

        fn ps_flow_interp_handle(&self) -> *mut c_void {
            self.ps_interp
        }

        pub fn render_audio_vis(&mut self, bands: &[f32; 32], progress: f32, time_s: f32) {
            unsafe {
                let target_rtv = if !self.back_rtv.is_null() {
                    self.back_rtv
                } else {
                    self.offscreen_out.rtv
                };
                if target_rtv.is_null() {
                    return;
                }
                let mut cb = [0.0f32; 36];
                cb[..32].copy_from_slice(bands);
                cb[32] = progress.clamp(0.0, 1.0);
                cb[33] = time_s;
                cb[34] = if self.hdr_swapchain_active { 1.0 } else { 0.0 };
                type FnCb = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
                let scb: FnCb = vfn(self.ctx, 16);
                self.unbind_srvs();
                self.update_cb(self.cb_vis, &cb);
                self.set_pass_common(target_rtv, self.out_w, self.out_h, self.ps_vis);
                scb(self.ctx, 0, 1, &self.cb_vis);
                self.draw_fs();
            }
        }

        pub fn present(&self, sync_interval: u32) {
            if !self.swapchain.is_null() {
                unsafe {
                    type FnPres = unsafe extern "system" fn(*mut c_void, u32, u32) -> i32;
                    let f: FnPres = vfn(self.swapchain, 8);
                    let _ = f(self.swapchain, sync_interval, 0);
                }
            }
        }

        pub fn flush(&self) {
            unsafe {
                type FnFl = unsafe extern "system" fn(*mut c_void);
                let f: FnFl = vfn(self.ctx, 111);
                f(self.ctx);
            }
        }

        /// Issues a `D3D11_QUERY_EVENT` GPU fence and waits (up to 2 s) for true GPU completion.
        pub fn wait_gpu_idle(&self) -> bool {
            #[repr(C)]
            struct D3d11QueryDesc {
                query: u32,
                misc_flags: u32,
            }
            const D3D11_QUERY_EVENT: u32 = 0;

            unsafe {
                type FnCreateQuery =
                    unsafe extern "system" fn(*mut c_void, *const D3d11QueryDesc, *mut *mut c_void) -> i32;
                type FnEnd = unsafe extern "system" fn(*mut c_void, *mut c_void);
                type FnGetData =
                    unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u32, u32) -> i32;

                let desc = D3d11QueryDesc {
                    query: D3D11_QUERY_EVENT,
                    misc_flags: 0,
                };
                let mut query: *mut c_void = std::ptr::null_mut();
                let create_q: FnCreateQuery = vfn(self.dev, 24);
                if create_q(self.dev, &desc, &mut query) != 0 || query.is_null() {
                    self.flush();
                    return false;
                }
                let end_q: FnEnd = vfn(self.ctx, 28);
                let get_data: FnGetData = vfn(self.ctx, 29);
                end_q(self.ctx, query);
                self.flush();

                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
                let mut done_flag: i32 = 0;
                let mut completed = false;
                while std::time::Instant::now() < deadline {
                    let hr = get_data(
                        self.ctx,
                        query,
                        (&mut done_flag as *mut i32) as *mut c_void,
                        std::mem::size_of::<i32>() as u32,
                        0,
                    );
                    if hr == 0 && done_flag != 0 {
                        completed = true;
                        break;
                    }
                    if hr != 0 && hr != 1 {
                        break;
                    }
                    std::thread::yield_now();
                }
                release_com(query);
                completed
            }
        }

        pub fn readback_offscreen_rgba(&self) -> Result<(u32, u32, Vec<u8>), String> {
            if self.offscreen_out.tex.is_null() {
                return Err("Offscreen target not initialized".to_string());
            }
            unsafe {
                let w = self.out_w.max(1);
                let h = self.out_h.max(1);
                let desc = D3d11Tex2dDesc {
                    width: w,
                    height: h,
                    mip_levels: 1,
                    array_size: 1,
                    format: self.offscreen_fmt,
                    sample_count: 1,
                    sample_quality: 0,
                    usage: D3D11_USAGE_STAGING,
                    bind_flags: 0,
                    cpu_access_flags: D3D11_CPU_ACCESS_READ,
                    misc_flags: 0,
                };
                type FnTex = unsafe extern "system" fn(*mut c_void, *const D3d11Tex2dDesc, *const c_void, *mut *mut c_void) -> i32;
                type FnCopy = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
                type FnMap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3d11Mapped) -> i32;
                type FnUnmap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
                let ct: FnTex = vfn(self.dev, 5);
                let mut staging: *mut c_void = std::ptr::null_mut();
                let hr = ct(self.dev, &desc, std::ptr::null(), &mut staging);
                if hr < 0 || staging.is_null() {
                    return Err(format!("CreateTexture2D(staging) hr=0x{:08X}", hr as u32));
                }
                let copy: FnCopy = vfn(self.ctx, 47);
                copy(self.ctx, staging, self.offscreen_out.tex);
                let _ = self.wait_gpu_idle();

                let map: FnMap = vfn(self.ctx, 14);
                let unmap: FnUnmap = vfn(self.ctx, 15);
                let mut mp = std::mem::zeroed::<D3d11Mapped>();
                let mhr = map(self.ctx, staging, 0, D3D11_MAP_READ, 0, &mut mp);
                if mhr < 0 || mp.p_data.is_null() {
                    release_com(staging);
                    return Err(format!("Map(staging) hr=0x{:08X}", mhr as u32));
                }
                let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
                let pitch = mp.row_pitch as usize;
                let is_10bit = self.offscreen_fmt == DXGI_FORMAT_R10G10B10A2_UNORM;
                for row in 0..(h as usize) {
                    // SAFETY: `Map` succeeded with non-null `p_data` and valid `row_pitch` for `h` rows.
                    let src_row = std::slice::from_raw_parts(mp.p_data.add(row * pitch), (w as usize) * 4);
                    let dst_row = &mut out[row * (w as usize) * 4..(row + 1) * (w as usize) * 4];
                    if is_10bit {
                        for x in 0..(w as usize) {
                            let v = u32::from_le_bytes([
                                src_row[x * 4],
                                src_row[x * 4 + 1],
                                src_row[x * 4 + 2],
                                src_row[x * 4 + 3],
                            ]);
                            dst_row[x * 4] = ((v & 0x3FF) >> 2) as u8;
                            dst_row[x * 4 + 1] = (((v >> 10) & 0x3FF) >> 2) as u8;
                            dst_row[x * 4 + 2] = (((v >> 20) & 0x3FF) >> 2) as u8;
                            dst_row[x * 4 + 3] = 255;
                        }
                    } else {
                        dst_row.copy_from_slice(src_row);
                    }
                }
                unmap(self.ctx, staging, 0);
                release_com(staging);
                Ok((w, h, out))
            }
        }

        pub fn resize(&mut self, w: u32, h: u32) -> Result<(), String> {
            let nw = w.max(64);
            let nh = h.max(64);
            if self.swapchain.is_null() || (nw == self.out_w && nh == self.out_h) {
                return Ok(());
            }
            unsafe {
                self.unbind_srvs();
                type FnOm = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void);
                let om: FnOm = vfn(self.ctx, 33);
                om(self.ctx, 0, std::ptr::null(), std::ptr::null_mut());
                release_com(self.back_rtv);
                self.back_rtv = std::ptr::null_mut();

                type FnRz = unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> i32;
                let rz: FnRz = vfn(self.swapchain, 13);
                let hr = rz(self.swapchain, self.swapchain_buffers, nw, nh, self.swapchain_fmt, 0);
                if hr < 0 {
                    return Err(format!("ResizeBuffers hr=0x{:08X}", hr as u32));
                }
                self.back_rtv = Self::make_backbuffer_rtv(self.dev, self.swapchain)?;
                self.ensure_history_buffers(nw, nh)?;
                Ok(())
            }
        }
    }

    impl Drop for NativeD3d11Renderer {
        fn drop(&mut self) {
            unsafe {
                self.tex_y.release();
                self.tex_uv.release();
                for t in &mut self.rgb_ring {
                    t.release();
                }
                for t in &mut self.luma_ring {
                    t.release();
                }
                self.flow_tex.release();
                self.interp_tex.release();
                for t in &mut self.hist_tex {
                    t.release();
                }
                self.offscreen_out.release();
                release_com(self.cb_vis);
                release_com(self.cb_present);
                release_com(self.cb_hyper);
                release_com(self.cb_interp);
                release_com(self.cb_flow);
                release_com(self.cb_down);
                release_com(self.rs_nocull);
                release_com(self.sampler);
                release_com(self.ps_vis);
                release_com(self.ps_present);
                release_com(self.ps_hypertsr);
                release_com(self.ps_interp);
                release_com(self.ps_flow);
                release_com(self.ps_down);
                release_com(self.ps_nv12);
                release_com(self.vs_fs);
                release_com(self.back_rtv);
                release_com(self.swapchain);
                release_com(self.ctx);
                release_com(self.dev);
            }
        }
    }
}

pub fn probe_display_and_gpu() -> BudgetGpuDisplayAudit {
    #[cfg(windows)]
    {
        d3d11_win32::probe_gpu_and_display()
    }
    #[cfg(not(windows))]
    {
        BudgetGpuDisplayAudit::default()
    }
}

pub struct D3d11BudgetRenderer {
    #[cfg(windows)]
    inner: d3d11_win32::NativeD3d11Renderer,
}

impl D3d11BudgetRenderer {
    pub fn new(hwnd: *mut std::ffi::c_void, out_w: u32, out_h: u32, want_hdr10: bool) -> Result<Self, String> {
        #[cfg(windows)]
        {
            Ok(Self {
                inner: d3d11_win32::NativeD3d11Renderer::new(hwnd, out_w, out_h, want_hdr10)?,
            })
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, out_w, out_h, want_hdr10);
            Err("D3D11 requires Windows".to_string())
        }
    }

    pub fn hdr_swapchain_active(&self) -> bool {
        #[cfg(windows)]
        {
            self.inner.hdr_swapchain_active
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    pub fn shaders_compiled(&self) -> usize {
        #[cfg(windows)]
        {
            self.inner.shaders_compiled
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    pub fn upload_nv12(&mut self, w: u32, h: u32, y: &[u8], uv: &[u8]) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.inner.upload_nv12(w, h, y, uv)
        }
        #[cfg(not(windows))]
        {
            let _ = (w, h, y, uv);
            Ok(())
        }
    }

    pub fn render_video(&mut self, t_frac: f32, cfg: &BudgetVideoConfig) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.inner.render_video(t_frac, cfg)
        }
        #[cfg(not(windows))]
        {
            let _ = (t_frac, cfg);
            Ok(())
        }
    }

    pub fn render_audio_vis(&mut self, bands: &[f32; 32], progress: f32, time_s: f32) {
        #[cfg(windows)]
        self.inner.render_audio_vis(bands, progress, time_s);
        #[cfg(not(windows))]
        let _ = (bands, progress, time_s);
    }

    pub fn present(&self, sync_interval: u32) {
        #[cfg(windows)]
        self.inner.present(sync_interval);
        #[cfg(not(windows))]
        let _ = sync_interval;
    }

    pub fn flush(&self) {
        #[cfg(windows)]
        self.inner.flush();
    }

    pub fn wait_gpu_idle(&self) -> bool {
        #[cfg(windows)]
        {
            self.inner.wait_gpu_idle()
        }
        #[cfg(not(windows))]
        {
            true
        }
    }

    pub fn reset_temporal_state(&mut self) {
        #[cfg(windows)]
        self.inner.reset_temporal_state();
    }

    pub fn readback_offscreen_rgba(&self) -> Result<(u32, u32, Vec<u8>), String> {
        #[cfg(windows)]
        {
            self.inner.readback_offscreen_rgba()
        }
        #[cfg(not(windows))]
        {
            Err("D3D11 requires Windows".to_string())
        }
    }

    pub fn resize(&mut self, w: u32, h: u32) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.inner.resize(w, h)
        }
        #[cfg(not(windows))]
        {
            let _ = (w, h);
            Ok(())
        }
    }
}

/// Runs a real end-to-end headless 1080p -> 4K (`3840x2160`) HDR10 HyperTSR + Optical Flow
/// + `96 kHz / 24-bit` AVX2 audio benchmark on the live GPU/CPU.
pub fn run_budget_player_benchmark() -> Result<BudgetBenchReport, String> {
    let audit = probe_display_and_gpu();
    let ow = 3840u32;
    let oh = 2160u32;
    let mut r = D3d11BudgetRenderer::new(std::ptr::null_mut(), ow, oh, true)?;

    // Upload 3 synthetic 1080p NV12 frames to populate the 3-frame optical flow ring.
    let sw = 1920u32;
    let sh = 1080u32;
    let y_buf = vec![110u8; (sw * sh) as usize];
    let uv_buf = vec![128u8; (sw * (sh / 2)) as usize];
    let cfg = BudgetVideoConfig::default();
    for _ in 0..3 {
        r.upload_nv12(sw, sh, &y_buf, &uv_buf)?;
    }
    // Warm up 1 frame and synchronize GPU fence before timing.
    r.render_video(0.5, &cfg)?;
    let _ = r.wait_gpu_idle();

    let iters = 12u32;
    let t0 = Instant::now();
    for k in 0..iters {
        let t_frac = ((k % 4) as f32) * 0.25 + 0.125;
        r.render_video(t_frac, &cfg)?;
    }
    let _ = r.wait_gpu_idle();
    let gpu_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
    let gpu_fps = if gpu_ms > 0.001 { 1000.0 / gpu_ms } else { 0.0 };

    // Benchmark 96 kHz / 24-bit audio upsampler (10 ms stereo block @ 48 kHz -> 96 kHz).
    let mut up = HiFi96kUpsampler::new(48_000, AudioAirPreset::NaturalAir);
    let l: Vec<f32> = (0..480)
        .map(|i| 0.72 * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let r_ch = l.clone();
    let a_iters = 200u32;
    let ta = Instant::now();
    let mut last_peak = -144.0f32;
    let mut avx2 = false;
    for _ in 0..a_iters {
        let blk = up.process_stereo(&l, &r_ch);
        last_peak = blk.peak_dbfs;
        avx2 = blk.avx2_used;
    }
    let audio_10ms_us = (ta.elapsed().as_secs_f64() * 1_000_000.0) / (a_iters as f64);
    let headroom = 10_000.0 / audio_10ms_us.max(1.0);

    Ok(BudgetBenchReport {
        audit,
        shaders_compiled: r.shaders_compiled(),
        offscreen_w: ow,
        offscreen_h: oh,
        gpu_4k_frame_ms: gpu_ms,
        gpu_4k_fps: gpu_fps,
        audio_avx2_used: avx2,
        audio_10ms_us,
        audio_realtime_headroom_x: headroom,
        audio_peak_dbfs: last_peak,
    })
}

/// Renders a real NV12 video frame offscreen through the full D3D11 pipeline and reads back pixels
/// to prove end-to-end visual output `(mean_luma, min_luma, max_luma)`.
pub fn verify_video_render_nv12(w: u32, h: u32, y: &[u8], uv: &[u8]) -> Result<(f32, u8, u8), String> {
    let mut r = D3d11BudgetRenderer::new(std::ptr::null_mut(), 640, 360, false)?;
    let cfg = BudgetVideoConfig {
        hdr10_enabled: false,
        ..BudgetVideoConfig::default()
    };
    r.upload_nv12(w, h, y, uv)?;
    r.render_video(1.0, &cfg)?;
    let (_ow, _oh, rgba) = r.readback_offscreen_rgba()?;
    let mut sum = 0.0f64;
    let mut mn = 255u8;
    let mut mx = 0u8;
    let px_cnt = (rgba.len() / 4).max(1);
    for px in rgba.chunks_exact(4) {
        let l = (0.2126 * (px[0] as f32) + 0.7152 * (px[1] as f32) + 0.0722 * (px[2] as f32))
            .clamp(0.0, 255.0) as u8;
        sum += l as f64;
        if l < mn {
            mn = l;
        }
        if l > mx {
            mx = l;
        }
    }
    Ok(((sum / (px_cnt as f64)) as f32, mn, mx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_display_probe_and_live_hlsl_4k_bench_pass() {
        let rep = run_budget_player_benchmark().expect("live D3D11 4K HyperTSR+flow bench");
        assert_eq!(rep.shaders_compiled, 8);
        assert!(rep.gpu_4k_fps > 0.0);
        assert!(rep.audio_realtime_headroom_x > 2.0);
        assert!(rep.audio_peak_dbfs <= -0.45);
    }

    #[test]
    fn live_d3d11_video_and_vis_render_nonblack_pixels() {
        let sw = 320u32;
        let sh = 180u32;
        let y_buf = vec![200u8; (sw * sh) as usize];
        let mut uv_buf = vec![0u8; (sw * (sh / 2)) as usize];
        for p in uv_buf.chunks_exact_mut(2) {
            p[0] = 90;  // U -> warm red-orange bias
            p[1] = 210; // V
        }
        // 1) SDR video pipeline readback
        let mut r_sdr = D3d11BudgetRenderer::new(std::ptr::null_mut(), 320, 180, false).expect("sdr init");
        let cfg_sdr = BudgetVideoConfig {
            hdr10_enabled: false,
            ..BudgetVideoConfig::default()
        };
        for _ in 0..3 {
            r_sdr.upload_nv12(sw, sh, &y_buf, &uv_buf).expect("upload sdr");
        }
        r_sdr.render_video(0.5, &cfg_sdr).expect("render sdr");
        let (_, _, rgba_sdr) = r_sdr.readback_offscreen_rgba().expect("readback sdr");
        let mut sum_l = 0.0f64;
        let mut max_l = 0u8;
        let mut sum_r = 0.0f64;
        let mut sum_b = 0.0f64;
        for px in rgba_sdr.chunks_exact(4) {
            sum_r += px[0] as f64;
            sum_b += px[2] as f64;
            let l = (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) as u8;
            sum_l += l as f64;
            max_l = max_l.max(l);
        }
        let n = (rgba_sdr.len() / 4) as f64;
        let mean_l = sum_l / n;
        assert!(mean_l > 80.0, "SDR render too dark: mean_luma={mean_l}");
        assert!(max_l > 150, "SDR render max_luma={max_l}");
        assert!(sum_r > sum_b, "expected warm red bias (R={sum_r} > B={sum_b})");

        // 2) HDR10 video pipeline readback (must not double-PQ or render black)
        let mut r_hdr = D3d11BudgetRenderer::new(std::ptr::null_mut(), 320, 180, true).expect("hdr init");
        let cfg_hdr = BudgetVideoConfig {
            hdr10_enabled: true,
            ..BudgetVideoConfig::default()
        };
        for _ in 0..3 {
            r_hdr.upload_nv12(sw, sh, &y_buf, &uv_buf).expect("upload hdr");
        }
        r_hdr.render_video(0.5, &cfg_hdr).expect("render hdr");
        let (_, _, rgba_hdr) = r_hdr.readback_offscreen_rgba().expect("readback hdr");
        let max_hdr = rgba_hdr.chunks_exact(4).map(|p| p[0].max(p[1]).max(p[2])).max().unwrap_or(0);
        assert!(max_hdr > 80, "HDR10 render too dark: max={max_hdr}");

        // 3) Audio spectrum visualizer readback
        let bands = [0.75f32; 32];
        r_sdr.render_audio_vis(&bands, 0.5, 1.0);
        let (_, _, rgba_vis) = r_sdr.readback_offscreen_rgba().expect("readback vis");
        let max_vis = rgba_vis.chunks_exact(4).map(|p| p[0].max(p[1]).max(p[2])).max().unwrap_or(0);
        assert!(max_vis > 120, "Audio vis render too dark: max={max_vis}");
    }
}
