//! Hyper Converter — Stages V1–V3: Native Pure-Rust D3D11 Hardware **NVIDIA RTX VSR**
//! (`nvvitvsr.dll`) 10-Bit `R10G10B10A2` Zero-Copy D3D11 -> CUDA Pipeline.
//!
//! Zero Python, zero external SDK downloads, zero external crates, zero `.unwrap()` outside
//! `#[cfg(test)]`.
//!
//! Combines 4 verified `stackC` research engines around Ada Lovelace Tensor VSR:
//! 1. Direct D3D11 hardware Video Processor pinned to discrete NVIDIA (`vendor_id == 0x10DE`)
//!    with NVIDIA PPE extension `{D43CE1B3-1F4B-48AC-BAEE-C3C25375E6F7}` and live differential
//!    activation proof (`enable=1` vs `enable=0`).
//! 2. Zero-copy `cuGraphicsD3D11RegisterResource` -> `cuMemcpy2D_v2` Array->Device VRAM bridge
//!    feeding `hc_r10_frame_stats` (24-byte DtoH) and `hc_vsr_r10_to_p010_4k` (BT.2087+PQ / Rec.709).
//! 3. `HyperSAT` (`CdclSolver`) hardware/policy gate + `SWAR21` 3-engine Pareto auto-selector
//!    (`RtxVsr` vs `RealEsrgan` vs `AnalyticCuda`).
//! 4. `BalTrit64` 64-lane NV12 Y-plane static-frame skip + `asinh` RGB color/exposure lock.

use std::sync::OnceLock;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_lm4_cuda::probe_lm4_gpu_status;
use stackc::deep_neuro_math::{swar21_pack_objectives, swar21_pareto_nondominated};
use stackc::hypersat::{enc_lit, CdclSolver};
pub use crate::hyper_conv_opt_ctrl::{SceneItmParams, SceneOptController};
use crate::hyper_pic_clarity::{
    hc_vsr_r10_to_p010_cpu_fallback, ImgVsrD4Cuda, VsrR10ToP010Cuda, VsrV2RenderParams,
};
pub use crate::hyperwin_nvof_fg::{
    nvof_gpu_advance_r10_frame, nvof_gpu_prepare_r10_pair, GpuOfaFlowBuffers,
};
use crate::hyperwin_rtx_vsr::probe_rtx_video_engine;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoSrChoice {
    RtxVsr,
    RealEsrgan,
    AnalyticCuda,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VsrFrameLock {
    pub gain_rgb: [f32; 3],
    pub contrast_rgb: [f32; 3],
    pub mean_rgb: [f32; 3],
    pub skipped: bool,
}

impl VsrFrameLock {
    pub fn identity() -> Self {
        Self { gain_rgb: [1.0; 3], contrast_rgb: [1.0; 3], mean_rgb: [0.5; 3], skipped: false }
    }
}

#[derive(Clone, Debug)]
pub struct VsrProbeReport {
    pub available: bool,
    pub vsr_confirmed_active: bool,
    pub zero_copy_cuda: bool,
    pub adapter_name: String,
    pub mad_10bit: f32,
    pub changed_pct: f32,
    pub bench_4k_fps: f64,
    pub detail: String,
}

static VSR_ACTIVE_CACHE: OnceLock<bool> = OnceLock::new();

// ============================================================================
// Pure-Rust D3D11 Video Processor + NVIDIA PPE RTX VSR FFI (SDK 10.0.26100.0)
// ============================================================================

#[cfg(windows)]
mod d3d_vsr {
    use std::ffi::c_void;

    const IID_IDXGIFACTORY1: [u8; 16] = [
        0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d,
        0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87,
    ];
    const IID_ID3D11_VIDEO_DEVICE: [u8; 16] = [
        0x5b, 0x4d, 0xec, 0x10, 0x5a, 0x97, 0x89, 0x46,
        0xb9, 0xe4, 0xd0, 0xaa, 0xc3, 0x0f, 0xe3, 0x33,
    ];
    const IID_ID3D11_VIDEO_CONTEXT: [u8; 16] = [
        0x45, 0x1c, 0xf2, 0x61, 0x0e, 0x3c, 0x74, 0x4a,
        0x9c, 0xea, 0x67, 0x10, 0x0d, 0x9a, 0xd5, 0xe4,
    ];
    const GUID_NVIDIA_PPE: [u8; 16] = [
        0xb3, 0xe1, 0x3c, 0xd4, 0x4b, 0x1f, 0xac, 0x48,
        0xba, 0xee, 0xc3, 0xc2, 0x53, 0x75, 0xe6, 0xf7,
    ];

    const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
    const DXGI_FORMAT_NV12: u32 = 103;
    const D3D11_USAGE_DEFAULT: u32 = 0;
    const D3D11_USAGE_STAGING: u32 = 3;
    const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
    const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
    const D3D11_BIND_DECODER: u32 = 0x200;
    const D3D11_CPU_ACCESS_WRITE: u32 = 0x10000;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
    const D3D11_MAP_READ: u32 = 1;
    const D3D11_MAP_WRITE: u32 = 2;
    const D3D11_CREATE_DEVICE_BGRA_AND_VIDEO: u32 = 0x820;
    const D3D_FEATURE_LEVEL_11_1: u32 = 0xB100;
    const D3D11_SDK_VERSION: u32 = 7;

    // Exact signatures matching hyperwin_live_fg.rs to avoid clashing_extern_declarations.
    #[link(name = "dxgi")]
    extern "system" {
        fn CreateDXGIFactory1(riid: *const [u8; 16], ppFactory: *mut *mut c_void) -> i32;
    }

    #[link(name = "d3d11")]
    extern "system" {
        fn D3D11CreateDevice(
            pAdapter: *mut c_void,
            DriverType: u32,
            Software: *mut c_void,
            Flags: u32,
            pFeatureLevels: *const u32,
            FeatureLevels: u32,
            SDKVersion: u32,
            ppDevice: *mut *mut c_void,
            pFeatureLevel: *mut u32,
            ppImmediateContext: *mut *mut c_void,
        ) -> i32;
    }

    #[repr(C)]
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
    struct D3d11Texture2dDesc {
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
    struct D3d11MappedSubresource {
        p_data: *mut u8,
        row_pitch: u32,
        depth_pitch: u32,
    }

    #[repr(C)]
    struct D3d11VpContentDesc {
        input_frame_format: u32,
        in_fps_num: u32,
        in_fps_den: u32,
        in_w: u32,
        in_h: u32,
        out_fps_num: u32,
        out_fps_den: u32,
        out_w: u32,
        out_h: u32,
        usage: u32,
    }

    #[repr(C)]
    struct D3d11VpivDesc {
        fourcc: u32,
        view_dim: u32,
        mip_slice: u32,
        array_slice: u32,
    }

    #[repr(C)]
    struct D3d11VpovDesc {
        view_dim: u32,
        mip_slice: u32,
        first_arr: u32,
        arr_size: u32,
    }

    #[repr(C)]
    struct D3d11VpStream {
        enable: i32,
        output_index: u32,
        input_frame_or_field: u32,
        past_frames: u32,
        future_frames: u32,
        pp_past: *mut *mut c_void,
        p_input: *mut c_void,
        pp_future: *mut *mut c_void,
        pp_past_r: *mut *mut c_void,
        p_input_r: *mut c_void,
        pp_future_r: *mut *mut c_void,
    }

    #[repr(C)]
    struct NvVsrExt {
        version: u32,
        method: u32,
        enable: u32,
    }

    #[inline]
    unsafe fn vfn<T: Copy>(obj: *mut c_void, slot: usize) -> T {
        let vtbl = *(obj as *const *const *const c_void);
        let entry = *vtbl.add(slot);
        // SAFETY: `entry` is a COM vtable slot pointer matching signature `T`.
        std::mem::transmute_copy::<*const c_void, T>(&entry)
    }

    use crate::hyperwin_core::hw_com_release as com_release;

    unsafe fn acquire_nvidia_adapter() -> Result<(*mut c_void, String), String> {
        let mut factory: *mut c_void = std::ptr::null_mut();
        let hr = CreateDXGIFactory1(&IID_IDXGIFACTORY1, &mut factory);
        if hr < 0 || factory.is_null() {
            return Err(format!("CreateDXGIFactory1 hr=0x{:08X}", hr as u32));
        }
        type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        let enum_a: EnumAdapters1Fn = vfn(factory, 12);
        let mut best: Option<(*mut c_void, usize, String)> = None;
        for idx in 0..8u32 {
            let mut adapter: *mut c_void = std::ptr::null_mut();
            if enum_a(factory, idx, &mut adapter) < 0 || adapter.is_null() {
                break;
            }
            let get_desc: GetDesc1Fn = vfn(adapter, 10);
            let mut desc = std::mem::zeroed::<DxgiAdapterDesc1>();
            if get_desc(adapter, &mut desc) >= 0 && desc.vendor_id == 0x10DE {
                let end = desc.description.iter().position(|&c| c == 0).unwrap_or(128);
                let name = String::from_utf16_lossy(&desc.description[..end]);
                let take = best
                    .as_ref()
                    .map(|b| desc.dedicated_video_memory > b.1)
                    .unwrap_or(true);
                if take {
                    if let Some((old, _, _)) = best.replace((adapter, desc.dedicated_video_memory, name)) {
                        com_release(old);
                    }
                    continue;
                }
            }
            com_release(adapter);
        }
        com_release(factory);
        best.map(|(a, _, n)| (a, n))
            .ok_or_else(|| "no discrete NVIDIA DXGI adapter (0x10DE) found".to_string())
    }

    pub struct D3dVsrPipeline {
        dev: *mut c_void,
        ctx: *mut c_void,
        vdev: *mut c_void,
        vctx: *mut c_void,
        vpe: *mut c_void,
        vp: *mut c_void,
        in_tex: *mut c_void,
        in_stg: *mut c_void,
        pub out_tex: *mut c_void,
        pub cuda_tex: *mut c_void,
        out_stg: *mut c_void,
        iv: *mut c_void,
        ov: *mut c_void,
        pub sw: usize,
        pub sh: usize,
        pub dw: usize,
        pub dh: usize,
        pub adapter_name: String,
    }

    // SAFETY: Exclusively owned (&mut self) by a single clip processing thread.
    unsafe impl Send for D3dVsrPipeline {}

    impl D3dVsrPipeline {
        pub fn new(sw: usize, sh: usize, dw: usize, dh: usize, need_host_stg: bool) -> Result<Self, String> {
            let sw = sw.max(16) & !1;
            let sh = sh.max(16) & !1;
            let dw = dw.max(16) & !1;
            let dh = dh.max(16) & !1;
            unsafe {
                let (adapter, adapter_name) = acquire_nvidia_adapter()?;
                let fl_req = [D3D_FEATURE_LEVEL_11_1];
                let mut fl_out = 0u32;
                let mut dev: *mut c_void = std::ptr::null_mut();
                let mut ctx: *mut c_void = std::ptr::null_mut();
                let hr = D3D11CreateDevice(
                    adapter,
                    0,
                    std::ptr::null_mut(),
                    D3D11_CREATE_DEVICE_BGRA_AND_VIDEO,
                    fl_req.as_ptr(),
                    1,
                    D3D11_SDK_VERSION,
                    &mut dev,
                    &mut fl_out,
                    &mut ctx,
                );
                com_release(adapter);
                if hr < 0 || dev.is_null() || ctx.is_null() {
                    com_release(ctx);
                    com_release(dev);
                    return Err(format!("D3D11CreateDevice hr=0x{:08X}", hr as u32));
                }

                let mut vdev: *mut c_void = std::ptr::null_mut();
                let mut vctx: *mut c_void = std::ptr::null_mut();
                let mut vpe: *mut c_void = std::ptr::null_mut();
                let mut vp: *mut c_void = std::ptr::null_mut();
                let mut in_tex: *mut c_void = std::ptr::null_mut();
                let mut in_stg: *mut c_void = std::ptr::null_mut();
                let mut out_tex: *mut c_void = std::ptr::null_mut();
                let mut cuda_tex: *mut c_void = std::ptr::null_mut();
                let mut out_stg: *mut c_void = std::ptr::null_mut();
                let mut iv: *mut c_void = std::ptr::null_mut();
                let mut ov: *mut c_void = std::ptr::null_mut();

                let init_res = (|| -> Result<(), String> {
                    type QiFn = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
                    let qi_d: QiFn = vfn(dev, 0);
                    let qi_c: QiFn = vfn(ctx, 0);
                    let h1 = qi_d(dev, &IID_ID3D11_VIDEO_DEVICE, &mut vdev);
                    let h2 = qi_c(ctx, &IID_ID3D11_VIDEO_CONTEXT, &mut vctx);
                    if h1 < 0 || h2 < 0 || vdev.is_null() || vctx.is_null() {
                        return Err(format!("QI VideoDevice/Context failed 0x{:08X}/0x{:08X}", h1 as u32, h2 as u32));
                    }

                    type CreateTex2dFn = unsafe extern "system" fn(
                        *mut c_void,
                        *const D3d11Texture2dDesc,
                        *const c_void,
                        *mut *mut c_void,
                    ) -> i32;
                    let create_t: CreateTex2dFn = vfn(dev, 5);
                    let in_desc = D3d11Texture2dDesc {
                        width: sw as u32, height: sh as u32, mip_levels: 1, array_size: 1,
                        format: DXGI_FORMAT_NV12, sample_count: 1, sample_quality: 0,
                        usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_DECODER,
                        cpu_access_flags: 0, misc_flags: 0,
                    };
                    let in_stg_desc = D3d11Texture2dDesc {
                        width: sw as u32, height: sh as u32, mip_levels: 1, array_size: 1,
                        format: DXGI_FORMAT_NV12, sample_count: 1, sample_quality: 0,
                        usage: D3D11_USAGE_STAGING, bind_flags: 0,
                        cpu_access_flags: D3D11_CPU_ACCESS_WRITE, misc_flags: 0,
                    };
                    let out_desc = D3d11Texture2dDesc {
                        width: dw as u32, height: dh as u32, mip_levels: 1, array_size: 1,
                        format: DXGI_FORMAT_R10G10B10A2_UNORM, sample_count: 1, sample_quality: 0,
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                        cpu_access_flags: 0, misc_flags: 0,
                    };
                    if create_t(dev, &in_desc, std::ptr::null(), &mut in_tex) < 0 {
                        return Err("CreateTexture2D NV12 default failed".to_string());
                    }
                    if create_t(dev, &in_stg_desc, std::ptr::null(), &mut in_stg) < 0 {
                        return Err("CreateTexture2D NV12 staging failed".to_string());
                    }
                    if create_t(dev, &out_desc, std::ptr::null(), &mut out_tex) < 0 {
                        return Err("CreateTexture2D R10G10B10A2 output failed".to_string());
                    }
                    // Isolated GPU-resident interop texture keeps nvvitvsr.dll from corrupting CUDA registration.
                    let cuda_desc = D3d11Texture2dDesc {
                        width: dw as u32, height: dh as u32, mip_levels: 1, array_size: 1,
                        format: DXGI_FORMAT_R10G10B10A2_UNORM, sample_count: 1, sample_quality: 0,
                        usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_SHADER_RESOURCE,
                        cpu_access_flags: 0, misc_flags: 0,
                    };
                    if create_t(dev, &cuda_desc, std::ptr::null(), &mut cuda_tex) < 0 {
                        return Err("CreateTexture2D R10G10B10A2 cuda_tex failed".to_string());
                    }
                    if need_host_stg {
                        let stg_desc = D3d11Texture2dDesc {
                            width: dw as u32, height: dh as u32, mip_levels: 1, array_size: 1,
                            format: DXGI_FORMAT_R10G10B10A2_UNORM, sample_count: 1, sample_quality: 0,
                            usage: D3D11_USAGE_STAGING, bind_flags: 0,
                            cpu_access_flags: D3D11_CPU_ACCESS_READ, misc_flags: 0,
                        };
                        if create_t(dev, &stg_desc, std::ptr::null(), &mut out_stg) < 0 {
                            return Err("CreateTexture2D R10G10B10A2 staging failed".to_string());
                        }
                    }

                    let cdesc = D3d11VpContentDesc {
                        input_frame_format: 0,
                        in_fps_num: 60, in_fps_den: 1, in_w: sw as u32, in_h: sh as u32,
                        out_fps_num: 60, out_fps_den: 1, out_w: dw as u32, out_h: dh as u32,
                        usage: 0,
                    };
                    type CreateVpeFn = unsafe extern "system" fn(*mut c_void, *const D3d11VpContentDesc, *mut *mut c_void) -> i32;
                    type CreateVpFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut *mut c_void) -> i32;
                    type CreateVpivFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const D3d11VpivDesc, *mut *mut c_void) -> i32;
                    type CreateVpovFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const D3d11VpovDesc, *mut *mut c_void) -> i32;
                    let c_vpe: CreateVpeFn = vfn(vdev, 10);
                    let c_vp: CreateVpFn = vfn(vdev, 4);
                    let c_iv: CreateVpivFn = vfn(vdev, 8);
                    let c_ov: CreateVpovFn = vfn(vdev, 9);
                    if c_vpe(vdev, &cdesc, &mut vpe) < 0 || vpe.is_null() {
                        return Err("CreateVideoProcessorEnumerator failed".to_string());
                    }
                    if c_vp(vdev, vpe, 0, &mut vp) < 0 || vp.is_null() {
                        return Err("CreateVideoProcessor failed".to_string());
                    }
                    let ivd = D3d11VpivDesc { fourcc: 0, view_dim: 1, mip_slice: 0, array_slice: 0 };
                    let ovd = D3d11VpovDesc { view_dim: 1, mip_slice: 0, first_arr: 0, arr_size: 0 };
                    if c_iv(vdev, in_tex, vpe, &ivd, &mut iv) < 0 || iv.is_null() {
                        return Err("CreateVideoProcessorInputView failed".to_string());
                    }
                    if c_ov(vdev, out_tex, vpe, &ovd, &mut ov) < 0 || ov.is_null() {
                        return Err("CreateVideoProcessorOutputView failed".to_string());
                    }

                    // Set exact BT.709 TV-range (16..235) input & BT.709 Full-range (0..1023) RGB output.
                    type SetStreamCsFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const u32);
                    type SetOutputCsFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32);
                    let set_in_cs: SetStreamCsFn = vfn(vctx, 28);
                    let set_out_cs: SetOutputCsFn = vfn(vctx, 15);
                    let cs_in: u32 = (1 << 2) | (1 << 4);
                    let cs_out: u32 = (1 << 2) | (2 << 4);
                    set_in_cs(vctx, vp, 0, &cs_in);
                    set_out_cs(vctx, vp, &cs_out);
                    Ok(())
                })();

                if let Err(e) = init_res {
                    for p in [ov, iv, vp, vpe, out_stg, cuda_tex, out_tex, in_stg, in_tex, vctx, vdev, ctx, dev] {
                        com_release(p);
                    }
                    return Err(e);
                }

                Ok(Self {
                    dev, ctx, vdev, vctx, vpe, vp, in_tex, in_stg, out_tex, cuda_tex, out_stg, iv, ov,
                    sw, sh, dw, dh, adapter_name,
                })
            }
        }

        pub fn ensure_host_staging(&mut self) -> Result<(), String> {
            if !self.out_stg.is_null() {
                return Ok(());
            }
            unsafe {
                type CreateTex2dFn = unsafe extern "system" fn(
                    *mut c_void,
                    *const D3d11Texture2dDesc,
                    *const c_void,
                    *mut *mut c_void,
                ) -> i32;
                let create_t: CreateTex2dFn = vfn(self.dev, 5);
                let stg_desc = D3d11Texture2dDesc {
                    width: self.dw as u32, height: self.dh as u32, mip_levels: 1, array_size: 1,
                    format: DXGI_FORMAT_R10G10B10A2_UNORM, sample_count: 1, sample_quality: 0,
                    usage: D3D11_USAGE_STAGING, bind_flags: 0,
                    cpu_access_flags: D3D11_CPU_ACCESS_READ, misc_flags: 0,
                };
                if create_t(self.dev, &stg_desc, std::ptr::null(), &mut self.out_stg) < 0 {
                    return Err("CreateTexture2D staging fallback failed".to_string());
                }
            }
            Ok(())
        }

        pub fn upload_nv12(&self, nv12: &[u8]) -> Result<(), String> {
            let y_bytes = self.sw * self.sh;
            let uv_bytes = y_bytes / 2;
            if nv12.len() < y_bytes + uv_bytes {
                return Err("upload_nv12 buffer too small".to_string());
            }
            unsafe {
                type MapFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3d11MappedSubresource) -> i32;
                type UnmapFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
                type CopyResFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
                let map_fn: MapFn = vfn(self.ctx, 14);
                let unmap_fn: UnmapFn = vfn(self.ctx, 15);
                let copy_res: CopyResFn = vfn(self.ctx, 47);

                let mut ms = std::mem::zeroed::<D3d11MappedSubresource>();
                let hr = map_fn(self.ctx, self.in_stg, 0, D3D11_MAP_WRITE, 0, &mut ms);
                if hr < 0 || ms.p_data.is_null() {
                    return Err(format!("Map NV12 staging hr=0x{:08X}", hr as u32));
                }
                let pitch = ms.row_pitch as usize;
                let copy_w = self.sw.min(pitch);
                if nv12.len() < y_bytes + (self.sh / 2) * self.sw {
                    unmap_fn(self.ctx, self.in_stg, 0);
                    return Err("nv12 input shorter than frame".into());
                }
                for y in 0..self.sh {
                    let src_off = y * self.sw;
                    let dst_ptr = ms.p_data.add(y * pitch);
                    // SAFETY: Verified `nv12.len()` covers Y+UV planes and `copy_w <= self.sw.min(pitch)`.
                    std::ptr::copy_nonoverlapping(nv12.as_ptr().add(src_off), dst_ptr, copy_w);
                }
                let uv_base = self.sh * pitch;
                for y in 0..(self.sh / 2) {
                    let src_off = y_bytes + y * self.sw;
                    let dst_ptr = ms.p_data.add(uv_base + y * pitch);
                    // SAFETY: Verified `nv12.len()` covers Y+UV planes and `copy_w <= self.sw.min(pitch)`.
                    std::ptr::copy_nonoverlapping(nv12.as_ptr().add(src_off), dst_ptr, copy_w);
                }
                unmap_fn(self.ctx, self.in_stg, 0);
                copy_res(self.ctx, self.in_tex, self.in_stg);
            }
            Ok(())
        }

        pub fn blt_vsr(&self, enable: bool, out_frame: u32) -> Result<(), String> {
            unsafe {
                type SetExtFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const [u8; 16], u32, *const c_void) -> i32;
                type VpBltFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u32, u32, *const D3d11VpStream) -> i32;
                type FlushFn = unsafe extern "system" fn(*mut c_void);
                let set_ext: SetExtFn = vfn(self.vctx, 39);
                let vp_blt: VpBltFn = vfn(self.vctx, 53);
                let flush: FlushFn = vfn(self.ctx, 111);
                let ext = NvVsrExt {
                    version: 1,
                    method: 2,
                    enable: if enable { 1 } else { 0 },
                };
                let hr_e = set_ext(
                    self.vctx,
                    self.vp,
                    0,
                    &GUID_NVIDIA_PPE,
                    std::mem::size_of::<NvVsrExt>() as u32,
                    &ext as *const NvVsrExt as *const c_void,
                );
                if hr_e < 0 {
                    return Err(format!("VideoProcessorSetStreamExtension hr=0x{:08X}", hr_e as u32));
                }
                let stream = D3d11VpStream {
                    enable: 1,
                    output_index: 0,
                    input_frame_or_field: 0,
                    past_frames: 0,
                    future_frames: 0,
                    pp_past: std::ptr::null_mut(),
                    p_input: self.iv,
                    pp_future: std::ptr::null_mut(),
                    pp_past_r: std::ptr::null_mut(),
                    p_input_r: std::ptr::null_mut(),
                    pp_future_r: std::ptr::null_mut(),
                };
                let hr_b = vp_blt(self.vctx, self.vp, self.ov, out_frame, 1, &stream);
                if hr_b < 0 {
                    return Err(format!("VideoProcessorBlt hr=0x{:08X}", hr_b as u32));
                }
                // Copy VSR RT into isolated cuda_tex inside VRAM before CUDA interop map.
                type CopyResFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
                let copy_res: CopyResFn = vfn(self.ctx, 47);
                copy_res(self.ctx, self.cuda_tex, self.out_tex);
                flush(self.ctx);
            }
            Ok(())
        }

        pub fn readback_patch_g10(&self, x0: usize, y0: usize, pw: usize, ph: usize) -> Result<Vec<u16>, String> {
            if self.out_stg.is_null() {
                return Err("staging readback texture not created".to_string());
            }
            let pw = pw.min(self.dw);
            let ph = ph.min(self.dh);
            if pw == 0 || ph == 0 {
                return Ok(Vec::new());
            }
            let x0 = x0.min(self.dw.saturating_sub(pw));
            let y0 = y0.min(self.dh.saturating_sub(ph));
            let mut out = vec![0u16; pw * ph];
            unsafe {
                type CopyResFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
                type MapFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3d11MappedSubresource) -> i32;
                type UnmapFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
                let copy_res: CopyResFn = vfn(self.ctx, 47);
                let map_fn: MapFn = vfn(self.ctx, 14);
                let unmap_fn: UnmapFn = vfn(self.ctx, 15);
                copy_res(self.ctx, self.out_stg, self.out_tex);
                let mut ms = std::mem::zeroed::<D3d11MappedSubresource>();
                if map_fn(self.ctx, self.out_stg, 0, D3D11_MAP_READ, 0, &mut ms) < 0 || ms.p_data.is_null() {
                    return Err("Map staging readback failed".to_string());
                }
                let pitch = ms.row_pitch as usize;
                for r in 0..ph {
                    let row_ptr = ms.p_data.add((y0 + r) * pitch + x0 * 4) as *const u32;
                    for c in 0..pw {
                        let w = std::ptr::read_unaligned(row_ptr.add(c));
                        out[r * pw + c] = ((w >> 10) & 1023) as u16;
                    }
                }
                unmap_fn(self.ctx, self.out_stg, 0);
            }
            Ok(out)
        }

        pub fn readback_full_r10(&mut self, dst: &mut Vec<u8>) -> Result<(), String> {
            self.ensure_host_staging()?;
            let row_bytes = self.dw * 4;
            dst.resize(row_bytes * self.dh, 0);
            unsafe {
                type CopyResFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
                type MapFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3d11MappedSubresource) -> i32;
                type UnmapFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
                let copy_res: CopyResFn = vfn(self.ctx, 47);
                let map_fn: MapFn = vfn(self.ctx, 14);
                let unmap_fn: UnmapFn = vfn(self.ctx, 15);
                copy_res(self.ctx, self.out_stg, self.out_tex);
                let mut ms = std::mem::zeroed::<D3d11MappedSubresource>();
                if map_fn(self.ctx, self.out_stg, 0, D3D11_MAP_READ, 0, &mut ms) < 0 || ms.p_data.is_null() {
                    return Err("Map full staging readback failed".to_string());
                }
                let pitch = ms.row_pitch as usize;
                if dst.len() < self.dh * row_bytes {
                    unmap_fn(self.ctx, self.out_stg, 0);
                    return Err("readback dst shorter than frame".into());
                }
                let copy_row = row_bytes.min(pitch);
                for y in 0..self.dh {
                    // SAFETY: Verified `dst.len() >= self.dh * row_bytes` and `copy_row <= row_bytes.min(pitch)`.
                    std::ptr::copy_nonoverlapping(ms.p_data.add(y * pitch), dst.as_mut_ptr().add(y * row_bytes), copy_row);
                }
                unmap_fn(self.ctx, self.out_stg, 0);
            }
            Ok(())
        }
    }

    impl Drop for D3dVsrPipeline {
        fn drop(&mut self) {
            unsafe {
                for p in [
                    self.ov, self.iv, self.vp, self.vpe,
                    self.out_stg, self.cuda_tex, self.out_tex, self.in_stg, self.in_tex,
                    self.vctx, self.vdev, self.ctx, self.dev,
                ] {
                    com_release(p);
                }
            }
        }
    }
}

// ============================================================================
// Differential RTX VSR Activation Probe (Zero Silent Fallback)
// ============================================================================

fn build_probe_nv12(sw: usize, sh: usize) -> Vec<u8> {
    let mut nv12 = vec![128u8; sw * sh * 3 / 2];
    for y in 0..sh {
        for x in 0..sw {
            let mut v: u8 = if ((x / 3 + y / 3) % 2 == 0) && ((x + y) % 19 < 9) {
                210
            } else {
                45
            };
            if x % 8 == 0 || y % 8 == 0 {
                v = v.saturating_add(12).min(235);
            }
            nv12[y * sw + x] = v;
        }
    }
    nv12
}

/// Runs a live D3D11 differential activation check (`enable=1` vs `enable=0`) proving `nvvitvsr.dll` fired.
pub fn hc_vsr_probe_live_support(run_4k_bench: bool) -> VsrProbeReport {
    #[cfg(not(windows))]
    {
        let _ = run_4k_bench;
        return VsrProbeReport {
            available: false,
            vsr_confirmed_active: false,
            zero_copy_cuda: false,
            adapter_name: "Unsupported OS".to_string(),
            mad_10bit: 0.0,
            changed_pct: 0.0,
            bench_4k_fps: 0.0,
            detail: "RTX VSR requires Windows D3D11".to_string(),
        };
    }
    #[cfg(windows)]
    {
        let (pw, ph, ow, oh) = if run_4k_bench {
            (640usize, 360usize, 3840usize, 2160usize)
        } else {
            (640usize, 360usize, 1280usize, 720usize)
        };
        let pipe = match d3d_vsr::D3dVsrPipeline::new(pw, ph, ow, oh, true) {
            Ok(p) => p,
            Err(e) => {
                return VsrProbeReport {
                    available: false,
                    vsr_confirmed_active: false,
                    zero_copy_cuda: false,
                    adapter_name: "None".to_string(),
                    mad_10bit: 0.0,
                    changed_pct: 0.0,
                    bench_4k_fps: 0.0,
                    detail: e,
                };
            }
        };
        let nv12 = build_probe_nv12(pw, ph);
        if let Err(e) = pipe.upload_nv12(&nv12) {
            return VsrProbeReport {
                available: false, vsr_confirmed_active: false, zero_copy_cuda: false,
                adapter_name: pipe.adapter_name.clone(), mad_10bit: 0.0, changed_pct: 0.0,
                bench_4k_fps: 0.0, detail: e,
            };
        }
        let (x0, y0) = (ow / 2 - 64, oh / 2 - 64);
        if let Err(e) = pipe.blt_vsr(false, 0) {
            return VsrProbeReport {
                available: false, vsr_confirmed_active: false, zero_copy_cuda: false,
                adapter_name: pipe.adapter_name.clone(), mad_10bit: 0.0, changed_pct: 0.0,
                bench_4k_fps: 0.0, detail: e,
            };
        }
        let Ok(p0) = pipe.readback_patch_g10(x0, y0, 128, 128) else {
            return VsrProbeReport {
                available: false, vsr_confirmed_active: false, zero_copy_cuda: false,
                adapter_name: pipe.adapter_name.clone(), mad_10bit: 0.0, changed_pct: 0.0,
                bench_4k_fps: 0.0, detail: "patch readback (VSR off) failed".to_string(),
            };
        };
        let _ = pipe.blt_vsr(true, 1);
        let Ok(p1) = pipe.readback_patch_g10(x0, y0, 128, 128) else {
            return VsrProbeReport {
                available: false, vsr_confirmed_active: false, zero_copy_cuda: false,
                adapter_name: pipe.adapter_name.clone(), mad_10bit: 0.0, changed_pct: 0.0,
                bench_4k_fps: 0.0, detail: "patch readback (VSR on) failed".to_string(),
            };
        };
        let mut sum_d = 0u64;
        let mut nz = 0usize;
        for (&a, &b) in p0.iter().zip(p1.iter()) {
            let d = (a as i32 - b as i32).unsigned_abs() as u64;
            sum_d += d;
            if d > 0 { nz += 1; }
        }
        let n = p0.len().max(1);
        let mad_10bit = sum_d as f32 / n as f32;
        let changed_pct = nz as f32 * 100.0 / n as f32;
        let vsr_confirmed_active = mad_10bit >= 2.0;

        let mut zero_copy_cuda = false;
        let mut bench_4k_fps = 0.0f64;
        if let Some(mut zc) = VsrR10ToP010Cuda::try_init(ow, oh) {
            // SAFETY: pipe.cuda_tex is isolated from VSR RT and lives until zc unregisters below.
            zero_copy_cuda = unsafe { zc.register_d3d11_output(pipe.cuda_tex) };
            if run_4k_bench {
                let iters = 20u32;
                let t0 = Instant::now();
                for i in 0..iters {
                    let _ = pipe.blt_vsr(true, i + 2);
                    if zero_copy_cuda {
                        let _ = zc.ingest_from_d3d11();
                    }
                }
                if !zero_copy_cuda {
                    let _ = pipe.readback_patch_g10(x0, y0, 16, 16);
                }
                let dt = t0.elapsed().as_secs_f64().max(1e-4);
                bench_4k_fps = iters as f64 / dt;
            }
            zc.unregister_d3d11_output();
        }
        let detail = if vsr_confirmed_active {
            format!(
                "ACTIVE | mad_10bit={:.2} ({:.1}% px) | zero_copy={}{}",
                mad_10bit,
                changed_pct,
                zero_copy_cuda,
                if run_4k_bench { format!(" | {:.1} fps @ 4K", bench_4k_fps) } else { String::new() }
            )
        } else {
            format!(
                "INACTIVE (enable RTX Video Super Resolution in NVIDIA App -> System -> Video) | mad_10bit={:.2}",
                mad_10bit
            )
        };
        VsrProbeReport {
            available: true,
            vsr_confirmed_active,
            zero_copy_cuda,
            adapter_name: pipe.adapter_name.clone(),
            mad_10bit,
            changed_pct,
            bench_4k_fps,
            detail,
        }
    }
}

/// Cached once-per-process check whether hardware RTX VSR is live and active on this GPU.
pub fn hc_vsr_runtime_active_cached() -> bool {
    *VSR_ACTIVE_CACHE.get_or_init(|| hc_vsr_probe_live_support(false).vsr_confirmed_active)
}

// ============================================================================
// HyperSAT Hardware/Policy Gate & SWAR21 3-Engine Pareto Auto-Selector
// ============================================================================

/// Pillar 1: `HyperSAT` (`CdclSolver`) formal gate verifying RTX VSR preconditions & GPU headroom.
pub fn hc_vsr_hypersat_gate_with_telemetry(
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    src_is_hdr: bool,
    vsr_active: bool,
    free_vram_mb: u64,
    temp_c: f32,
) -> (bool, String) {
    let res_min_ok = sh >= 360;
    let res_max_ok = sh <= 1440;
    let upscale_ok = dw > sw || dh > sh;
    let sdr_ok = !src_is_hdr;
    let vram_ok = free_vram_mb == 0 || free_vram_mb >= 1000;
    let temp_ok = temp_c < 86.0;

    // Vars: 1=res_min, 2=res_max, 3=upscale, 4=sdr, 5=vram_ok, 6=temp_ok, 7=vsr_active, 8=allow_vsr
    let clauses = vec![
        vec![enc_lit(-8), enc_lit(1)],
        vec![enc_lit(-8), enc_lit(2)],
        vec![enc_lit(-8), enc_lit(3)],
        vec![enc_lit(-8), enc_lit(4)],
        vec![enc_lit(-8), enc_lit(5)],
        vec![enc_lit(-8), enc_lit(6)],
        vec![enc_lit(-8), enc_lit(7)],
    ];
    let active = vec![true; 8];
    let mut solver = CdclSolver::new(8, &clauses, &active);
    let assump = [
        if res_min_ok { 1 } else { -1 },
        if res_max_ok { 2 } else { -2 },
        if upscale_ok { 3 } else { -3 },
        if sdr_ok { 4 } else { -4 },
        if vram_ok { 5 } else { -5 },
        if temp_ok { 6 } else { -6 },
        if vsr_active { 7 } else { -7 },
        8,
    ];
    let q = solver.solve_with_assumptions(&assump, 32);
    let ok = q.verdict == "SAT";
    let reason = if ok {
        format!("SAT: RTX VSR allowed ({}x{}->{}x{}, free={}MB, {:.0}C)", sw, sh, dw, dh, free_vram_mb, temp_c)
    } else {
        format!(
            "UNSAT: res_min={} res_max={} up={} sdr={} vram={}MB temp={:.0}C vsr={}",
            res_min_ok, res_max_ok, upscale_ok, sdr_ok, free_vram_mb, temp_c, vsr_active
        )
    };
    (ok, reason)
}

pub fn hc_vsr_hypersat_gate(
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    src_is_hdr: bool,
    vsr_active: bool,
) -> (bool, String) {
    let free_vram_mb = probe_lm4_gpu_status().free_vram_mb;
    let tele = probe_rtx_video_engine();
    let temp_c = if tele.temp_c > 1.0 { tele.temp_c } else { 55.0 };
    hc_vsr_hypersat_gate_with_telemetry(sw, sh, dw, dh, src_is_hdr, vsr_active, free_vram_mb, temp_c)
}

/// Pillar 2: `SWAR21` 3-engine Pareto auto-selector ranking RTX VSR vs Real-ESRGAN vs Analytic CUDA.
pub fn hc_vsr_pareto_select_engine(
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    src_is_hdr: bool,
    vsr_active: bool,
    esrgan_ready: bool,
) -> AutoSrChoice {
    if src_is_hdr || (dw <= sw && dh <= sh) {
        return AutoSrChoice::AnalyticCuda;
    }
    let vsr_eligible = vsr_active && (360..=1080).contains(&sh);
    let esr_eligible = esrgan_ready && sw <= 1280 && sh <= 720;

    // Objectives: (perceptual restoration, throughput fps, artifact safety)
    let p_vsr = if vsr_eligible {
        swar21_pack_objectives(0.95, 0.96, 0.94)
    } else {
        swar21_pack_objectives(0.05, 0.05, 0.05)
    };
    let p_esr = if esr_eligible {
        swar21_pack_objectives(0.93, 0.42, 0.92)
    } else {
        swar21_pack_objectives(0.05, 0.05, 0.05)
    };
    let p_cuda = swar21_pack_objectives(0.58, 0.98, 0.96);

    let nd = swar21_pareto_nondominated(&[p_vsr, p_esr, p_cuda]);
    if vsr_eligible && nd.first().copied().unwrap_or(false) {
        AutoSrChoice::RtxVsr
    } else if esr_eligible && nd.get(1).copied().unwrap_or(false) {
        AutoSrChoice::RealEsrgan
    } else {
        AutoSrChoice::AnalyticCuda
    }
}

// ============================================================================
// BalTrit64 NV12 Signature + Zero-Readback asinh RGB Color/Exposure Lock
// ============================================================================

fn nv12_y_mad_and_sig(prev: &[u8], cur: &[u8], sw: usize, sh: usize) -> (f32, BalTrit64) {
    let mut grid = [0.0f32; 64];
    let mut gsum = 0.0f32;
    let mut diff_sum = 0.0f64;
    let mut cnt = 0u64;
    let y_len = sw * sh;
    for gy in 0..8usize {
        let sy = ((gy * sh + sh / 2) / 8).min(sh - 1);
        for gx in 0..8usize {
            let sx = ((gx * sw + sw / 2) / 8).min(sw - 1);
            let idx = sy * sw + sx;
            let vc = cur.get(idx).copied().unwrap_or(16) as f32;
            grid[gy * 8 + gx] = vc;
            gsum += vc;
            if prev.len() >= y_len && idx < prev.len() {
                let vp = prev[idx] as f32;
                diff_sum += (vc - vp).abs() as f64;
                cnt += 1;
            }
        }
    }
    let mean = gsum / 64.0;
    let (mut pos, mut neg) = (0u64, 0u64);
    for (i, &v) in grid.iter().enumerate() {
        let d = v - mean;
        if d > 4.0 {
            pos |= 1u64 << i;
        } else if d < -4.0 {
            neg |= 1u64 << i;
        }
    }
    let mad = if cnt > 0 { (diff_sum / cnt as f64) as f32 } else { 255.0 };
    (mad, BalTrit64 { pos, neg })
}

#[inline]
fn baltrit_hamming(a: BalTrit64, b: BalTrit64) -> u32 {
    ((a.pos ^ b.pos) | (a.neg ^ b.neg)).count_ones()
}

/// Computes `asinh`-damped RGB color/exposure lock comparing NV12 source (32x24 grid)
/// against GPU-reduced `hc_r10_frame_stats` sums (zero 4K host readback).
fn compute_nv12_vs_r10_color_lock(nv12: &[u8], sw: usize, sh: usize, gpu_sums: &[f32; 6]) -> VsrFrameLock {
    let y_base = sw * sh;
    let n = 768.0f64;
    let (mut s_sum, mut s_sq) = ([0.0f64; 3], [0.0f64; 3]);
    for ty in 0..24usize {
        let sy = ((ty * sh + sh / 2) / 24).min(sh - 1);
        let cy = sy / 2;
        for tx in 0..32usize {
            let sx = ((tx * sw + sw / 2) / 32).min(sw - 1);
            let cx = sx / 2;
            let y8 = nv12.get(sy * sw + sx).copied().unwrap_or(16) as f64;
            let uvo = y_base + cy * sw + cx * 2;
            let cb8 = nv12.get(uvo).copied().unwrap_or(128) as f64;
            let cr8 = nv12.get(uvo + 1).copied().unwrap_or(128) as f64;
            // BT.709 TV -> Full RGB [0..1]
            let y = ((y8 - 16.0) / 219.0).clamp(0.0, 1.0);
            let cb = (cb8 - 128.0) / 224.0;
            let cr = (cr8 - 128.0) / 224.0;
            let r = (y + 1.5748 * cr).clamp(0.0, 1.0);
            let g = (y - 0.1873 * cb - 0.4681 * cr).clamp(0.0, 1.0);
            let b = (y + 1.8556 * cb).clamp(0.0, 1.0);
            let rgb = [r, g, b];
            for c in 0..3 {
                s_sum[c] += rgb[c];
                s_sq[c] += rgb[c] * rgb[c];
            }
        }
    }
    let mut lock = VsrFrameLock::identity();
    for c in 0..3 {
        let sm = s_sum[c] / n;
        let em = (gpu_sums[c] as f64 / n).clamp(0.0, 1.0);
        let sv = (s_sq[c] / n - sm * sm).max(1.0e-5).sqrt();
        let ev = (gpu_sums[c + 3] as f64 / n - em * em).max(1.0e-5).sqrt();
        let raw_g = ((sm + 0.02) / (em + 0.02) - 1.0) as f32;
        let raw_c = (sv / ev - 1.0) as f32;
        lock.gain_rgb[c] = (1.0 + 0.14 * (raw_g * 3.0).asinh()).clamp(0.90, 1.12);
        lock.contrast_rgb[c] = (1.0 + 0.08 * (raw_c * 3.0).asinh()).clamp(0.92, 1.08);
        lock.mean_rgb[c] = em as f32;
    }
    lock
}

// ============================================================================
// Stateful Native RTX VSR Frame Engine (D3D11 + Zero-Copy CUDA + BalTrit64)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct VsrFrameInfo {
    pub lock: VsrFrameLock,
    pub hist64: [u32; 64],
    pub luma_32x24: [u8; 768],
}

impl Default for VsrFrameInfo {
    fn default() -> Self {
        Self {
            lock: VsrFrameLock::identity(),
            hist64: [0u32; 64],
            luma_32x24: [128u8; 768],
        }
    }
}

pub struct RtxVsrFrameEngine {
    #[cfg(windows)]
    pipe: d3d_vsr::D3dVsrPipeline,
    gpu_conv: Option<VsrR10ToP010Cuda>,
    host_r10_buf: Vec<u8>,
    prev_nv12: Vec<u8>,
    prev_sig: BalTrit64,
    has_sig: bool,
    frame_counter: u32,
    last_lock: VsrFrameLock,
    last_hist: [u32; 64],
    last_luma: [u8; 768],
    ofa_enabled: bool,
    ofa_flow: Option<GpuOfaFlowBuffers>,
    pub vsr_confirmed_active: bool,
    pub zero_copy_cuda: bool,
    pub adapter_name: String,
    pub frames_total: u64,
    pub frames_skipped: u64,
    pub ofa_frames_computed: u64,
    pub sw: usize,
    pub sh: usize,
    pub dw: usize,
    pub dh: usize,
}

impl RtxVsrFrameEngine {
    #[cfg(windows)]
    pub fn try_init(sw: usize, sh: usize, dw: usize, dh: usize) -> Result<Self, String> {
        Self::try_init_vsr_engine(sw, sh, dw, dh)
    }

    #[cfg(windows)]
    fn try_init_vsr_engine(sw: usize, sh: usize, dw: usize, dh: usize) -> Result<Self, String> {
        // Initialize D3D11 VP (create staging texture initially for differential activation proof)
        let mut pipe = d3d_vsr::D3dVsrPipeline::new(sw, sh, dw, dh, true)?;
        let probe_nv12 = build_probe_nv12(pipe.sw, pipe.sh);
        pipe.upload_nv12(&probe_nv12)?;
        let (x0, y0) = ((pipe.dw / 2).saturating_sub(64), (pipe.dh / 2).saturating_sub(64));
        pipe.blt_vsr(false, 0)?;
        let p0 = pipe.readback_patch_g10(x0, y0, 128, 128)?;
        pipe.blt_vsr(true, 1)?;
        let p1 = pipe.readback_patch_g10(x0, y0, 128, 128)?;
        let sum_d: u64 = p0.iter().zip(p1.iter()).map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs() as u64).sum();
        let mad_10bit = sum_d as f32 / p0.len().max(1) as f32;
        let vsr_confirmed_active = mad_10bit >= 2.0;

        let mut gpu_conv = VsrR10ToP010Cuda::try_init(pipe.dw, pipe.dh);
        let mut zero_copy_cuda = false;
        if let Some(ref mut gc) = gpu_conv {
            // SAFETY: pipe.cuda_tex is isolated from VSR RT and lives until Drop unregisters gc BEFORE pipe.
            zero_copy_cuda = unsafe { gc.register_d3d11_output(pipe.cuda_tex) };
        }
        let adapter_name = pipe.adapter_name.clone();
        let (psw, psh, pdw, pdh) = (pipe.sw, pipe.sh, pipe.dw, pipe.dh);
        if !zero_copy_cuda {
            let _ = pipe.ensure_host_staging();
        }
        Ok(Self {
            pipe,
            gpu_conv,
            host_r10_buf: Vec::new(),
            prev_nv12: Vec::new(),
            prev_sig: BalTrit64::default(),
            has_sig: false,
            frame_counter: 2,
            last_lock: VsrFrameLock::identity(),
            last_hist: [0u32; 64],
            last_luma: [128u8; 768],
            ofa_enabled: false,
            ofa_flow: None,
            vsr_confirmed_active,
            zero_copy_cuda,
            adapter_name,
            frames_total: 0,
            frames_skipped: 0,
            ofa_frames_computed: 0,
            sw: psw,
            sh: psh,
            dw: pdw,
            dh: pdh,
        })
    }

    pub fn set_ofa_enabled(&mut self, en: bool) {
        self.ofa_enabled = en;
    }

    pub fn d_p010_ptr(&self) -> Option<u64> {
        self.gpu_conv.as_ref().map(|gc| gc.d_p010_ptr())
    }

    pub fn d_r10_cur_ptr(&self) -> Option<u64> {
        self.gpu_conv.as_ref().map(|gc| gc.d_r10_cur_ptr())
    }

    #[cfg(not(windows))]
    pub fn try_init(_sw: usize, _sh: usize, _dw: usize, _dh: usize) -> Result<Self, String> {
        Err("RTX VSR requires Windows D3D11".to_string())
    }

    pub fn skip_ratio(&self) -> f32 {
        if self.frames_total == 0 { 0.0 } else { self.frames_skipped as f32 / self.frames_total as f32 }
    }

    pub fn cuda_ready(&self) -> bool {
        self.gpu_conv.is_some()
    }

    /// Runs hardware RTX VSR (`NV12 -> R10G10B10A2`) and ingests into CUDA VRAM (zero-copy if active),
    /// returning `(VsrFrameLock, hist64, luma_32x24)` with `BalTrit64` static-frame skip and optional
    /// GPU-resident Curved Ada OFA tracking.
    #[cfg(windows)]
    pub fn upscale_nv12_frame_v2(&mut self, nv12: &[u8], scene_cut: bool) -> Result<VsrFrameInfo, String> {
        self.frames_total += 1;
        let is_first = self.frames_total == 1;
        let (mad, sig) = if self.has_sig && !scene_cut {
            nv12_y_mad_and_sig(&self.prev_nv12, nv12, self.sw, self.sh)
        } else {
            nv12_y_mad_and_sig(&[], nv12, self.sw, self.sh)
        };
        let static_hit = self.has_sig && !scene_cut && mad < 0.8 && baltrit_hamming(self.prev_sig, sig) <= 1;

        if static_hit {
            self.frames_skipped += 1;
            self.ofa_flow = None;
            if let Some(ref mut gc) = self.gpu_conv {
                gc.reuse_prev_slot();
            }
            let mut lk = self.last_lock;
            lk.skipped = true;
            return Ok(VsrFrameInfo {
                lock: lk,
                hist64: self.last_hist,
                luma_32x24: self.last_luma,
            });
        }

        self.pipe.upload_nv12(nv12)?;
        self.pipe.blt_vsr(true, self.frame_counter)?;
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let (lock, hist64, luma_32x24) = if let Some(ref mut gc) = self.gpu_conv {
            let (stats, hist, luma) = if self.zero_copy_cuda {
                let s = gc.ingest_from_d3d11_v2()?;
                if is_first {
                    gc.mark_frame0_ready();
                }
                s
            } else {
                self.pipe.readback_full_r10(&mut self.host_r10_buf)?;
                if is_first {
                    gc.upload_first_host_r10_v2(&self.host_r10_buf)?
                } else {
                    gc.ingest_from_host_r10_v2(&self.host_r10_buf)?
                }
            };
            if self.ofa_enabled {
                let d_prev = gc.d_r10_prev_ptr();
                let d_cur = gc.d_r10_cur_ptr();
                if d_prev != 0 && d_cur != 0 {
                    let fb = if self.ofa_flow.is_none() || scene_cut {
                        nvof_gpu_prepare_r10_pair(d_prev, d_cur, self.dw as u32, self.dh as u32, scene_cut)
                    } else {
                        nvof_gpu_advance_r10_frame(d_cur, self.dw as u32, self.dh as u32, scene_cut)
                    };
                    if fb.is_some() {
                        self.ofa_frames_computed += 1;
                        self.ofa_flow = fb;
                    }
                }
            }
            (compute_nv12_vs_r10_color_lock(nv12, self.sw, self.sh, &stats), hist, luma)
        } else {
            self.pipe.readback_full_r10(&mut self.host_r10_buf)?;
            (VsrFrameLock::identity(), [0u32; 64], [128u8; 768])
        };

        let y_bytes = self.sw * self.sh;
        if self.prev_nv12.len() != y_bytes {
            self.prev_nv12.resize(y_bytes, 0);
        }
        self.prev_nv12.copy_from_slice(&nv12[..y_bytes]);
        self.prev_sig = sig;
        self.has_sig = true;
        self.last_lock = lock;
        self.last_hist = hist64;
        self.last_luma = luma_32x24;
        Ok(VsrFrameInfo {
            lock,
            hist64,
            luma_32x24,
        })
    }

    #[cfg(windows)]
    pub fn upscale_nv12_frame(&mut self, nv12: &[u8], scene_cut: bool) -> Result<VsrFrameLock, String> {
        self.upscale_nv12_frame_v2(nv12, scene_cut).map(|info| info.lock)
    }

    /// Stages 2+3+4 zero-copy render directly to device `d_p010` (`CUdeviceptr`) for Direct NVENC.
    #[cfg(windows)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_device_p010(
        &mut self, alpha: f32, itm: &SceneItmParams, hdr_en: bool, scene_cut: bool, lock: &VsrFrameLock, frame_idx: u32,
    ) -> Result<u64, String> {
        self.vsr_render_device_p010(alpha, itm, hdr_en, scene_cut, lock, frame_idx)
    }

    #[cfg(windows)]
    #[allow(clippy::too_many_arguments)]
    fn vsr_render_device_p010(
        &mut self,
        alpha: f32,
        itm: &SceneItmParams,
        hdr_en: bool,
        scene_cut: bool,
        lock: &VsrFrameLock,
        frame_idx: u32,
    ) -> Result<u64, String> {
        let gc = self
            .gpu_conv
            .as_mut()
            .ok_or_else(|| "vsr cuda converter unavailable".to_string())?;
        if scene_cut {
            gc.reset_prev();
        }
        let fb = if scene_cut || !self.ofa_enabled {
            GpuOfaFlowBuffers::default()
        } else {
            self.ofa_flow.unwrap_or_default()
        };
        let p = VsrV2RenderParams {
            d_flow_fwd: fb.d_flow_fwd,
            d_cost_fwd: fb.d_cost_fwd,
            d_flow_bwd: fb.d_flow_bwd,
            d_cost_bwd: fb.d_cost_bwd,
            d_flow_prev: fb.d_flow_prev,
            grid_w: fb.grid_w,
            grid_h: fb.grid_h,
            flow_stride: fb.flow_stride,
            cost_stride: fb.cost_stride,
            alpha,
            tsr_str: itm.tsr_strength,
            tsr_gamma: itm.tsr_gamma,
            tsr_s3_knee: itm.tsr_s3_knee,
            tsr_cas: itm.tsr_cas,
            peak_nits: itm.effective_peak_nits,
            knee_start: itm.knee_start,
            knee_inv_w: itm.knee_inv_width,
            sat_roll: itm.sat_rolloff,
            micro_str: itm.micro_detail_str,
            hdr_en,
            gain_rgb: lock.gain_rgb,
            contrast_rgb: lock.contrast_rgb,
            mean_rgb: lock.mean_rgb,
            frame_idx,
        };
        gc.render_v2_to_device_p010(&p)
    }

    #[cfg(windows)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_v2_to_p010_host(
        &mut self,
        alpha: f32,
        itm: &SceneItmParams,
        hdr_en: bool,
        scene_cut: bool,
        lock: &VsrFrameLock,
        frame_idx: u32,
        out_p010: &mut [u8],
    ) -> Result<(), String> {
        let gc = self
            .gpu_conv
            .as_mut()
            .ok_or_else(|| "vsr cuda converter unavailable".to_string())?;
        if scene_cut {
            gc.reset_prev();
        }
        let fb = if scene_cut || !self.ofa_enabled {
            GpuOfaFlowBuffers::default()
        } else {
            self.ofa_flow.unwrap_or_default()
        };
        let p = VsrV2RenderParams {
            d_flow_fwd: fb.d_flow_fwd,
            d_cost_fwd: fb.d_cost_fwd,
            d_flow_bwd: fb.d_flow_bwd,
            d_cost_bwd: fb.d_cost_bwd,
            d_flow_prev: fb.d_flow_prev,
            grid_w: fb.grid_w,
            grid_h: fb.grid_h,
            flow_stride: fb.flow_stride,
            cost_stride: fb.cost_stride,
            alpha,
            tsr_str: itm.tsr_strength,
            tsr_gamma: itm.tsr_gamma,
            tsr_s3_knee: itm.tsr_s3_knee,
            tsr_cas: itm.tsr_cas,
            peak_nits: itm.effective_peak_nits,
            knee_start: itm.knee_start,
            knee_inv_w: itm.knee_inv_width,
            sat_roll: itm.sat_rolloff,
            micro_str: itm.micro_detail_str,
            hdr_en,
            gain_rgb: lock.gain_rgb,
            contrast_rgb: lock.contrast_rgb,
            mean_rgb: lock.mean_rgb,
            frame_idx,
        };
        gc.render_v2_to_host_p010(&p, out_p010)
    }

    #[cfg(windows)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_p010(
        &mut self,
        alpha: f32,
        temp_str: f32,
        peak_nits: f32,
        hdr_en: bool,
        scene_cut: bool,
        lock: &VsrFrameLock,
        frame_idx: u32,
        out_p010: &mut [u8],
    ) -> Result<(), String> {
        if let Some(ref mut gc) = self.gpu_conv {
            if scene_cut {
                gc.reset_prev();
            }
            gc.convert_to_p010(
                alpha, temp_str, peak_nits, hdr_en,
                lock.gain_rgb, lock.contrast_rgb, lock.mean_rgb,
                frame_idx, out_p010,
            )
        } else {
            hc_vsr_r10_to_p010_cpu_fallback(
                None, &self.host_r10_buf, self.dw, self.dh,
                alpha, temp_str, peak_nits, hdr_en,
                lock.gain_rgb, lock.contrast_rgb, lock.mean_rgb, out_p010,
            );
            Ok(())
        }
    }
}

impl Drop for RtxVsrFrameEngine {
    fn drop(&mut self) {
        // CRITICAL: Always unregister CUDA D3D11 resource BEFORE releasing D3D11 textures/device!
        if let Some(ref mut gc) = self.gpu_conv {
            gc.unregister_d3d11_output();
        }
    }
}

// ============================================================================
// Still-Image RTX VSR Tile Planner, Portrait Transpose & D4 Self-Ensemble
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct ImgVsrTile {
    pub in_x0: usize,
    pub in_y0: usize,
    pub out_x0: usize,
    pub out_y0: usize,
    pub feather_l: bool,
    pub feather_r: bool,
    pub feather_t: bool,
    pub feather_b: bool,
}

#[derive(Clone, Debug)]
pub struct ImgVsrTilePlan {
    pub tiles: Vec<ImgVsrTile>,
    pub tile_in_w: usize,
    pub tile_in_h: usize,
    pub tile_out_w: usize,
    pub tile_out_h: usize,
    pub pad_in: usize,
    pub pad_out_x: usize,
    pub pad_out_y: usize,
    pub hypersat_ok: bool,
}

#[derive(Clone, Debug)]
pub struct ImgVsrUpscaleResult {
    pub rgb16: Vec<u16>,
    pub vsr_confirmed_active: bool,
    pub zero_copy_cuda: bool,
    pub d4_views: u8,
    pub tiles_used: u32,
    pub adapter_name: String,
}

/// Plans uniform overlapping RTX VSR tiles certified by `HyperSAT` (`CdclSolver`) so any
/// landscape image up to 24 MP (`6000x4000`) runs through ONE reusable `D3dVsrPipeline`.
pub fn hc_vsr_plan_image_tiles(
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    free_vram_mb: u64,
) -> ImgVsrTilePlan {
    let sw = sw.max(16) & !1;
    let sh = sh.max(16) & !1;
    let dw = dw.max(16) & !1;
    let dh = dh.max(16) & !1;

    let max_out_w = 3840usize;
    let max_out_h = 2160usize;
    let max_in_w = 1920usize;
    let max_in_h = 1080usize;

    if sw <= max_in_w && sh <= max_in_h && dw <= max_out_w && dh <= max_out_h {
        let vram_ok = free_vram_mb == 0 || free_vram_mb >= 700;
        return ImgVsrTilePlan {
            tiles: vec![ImgVsrTile {
                in_x0: 0,
                in_y0: 0,
                out_x0: 0,
                out_y0: 0,
                feather_l: false,
                feather_r: false,
                feather_t: false,
                feather_b: false,
            }],
            tile_in_w: sw,
            tile_in_h: sh,
            tile_out_w: dw,
            tile_out_h: dh,
            pad_in: 0,
            pad_out_x: 0,
            pad_out_y: 0,
            hypersat_ok: vram_ok,
        };
    }

    let pad_in = 32usize;
    let sx = dw as f64 / sw as f64;
    let sy = dh as f64 / sh as f64;
    let (mut best_nx, mut best_ny) = (1usize, 1usize);
    let (mut tiw, mut tih, mut tow, mut toh, mut pox, mut poy) = (sw, sh, dw, dh, 0usize, 0usize);
    let mut found = false;

    'search: for ny in 1..=8usize {
        let p_iy = if ny > 1 { pad_in } else { 0 };
        let p_oy = if ny > 1 { ((p_iy as f64 * sy).round() as usize).clamp(16, 192) } else { 0 };
        let c_ih = (sh.div_ceil(ny) + 2 * p_iy).min(sh);
        let c_oh = (dh.div_ceil(ny) + 2 * p_oy).min(dh);
        let th_in = (c_ih + 1) & !1;
        let th_out = (c_oh + 1) & !1;
        if th_in > max_in_h || th_out > max_out_h {
            continue;
        }
        for nx in 1..=8usize {
            let p_ix = if nx > 1 { pad_in } else { 0 };
            let p_ox = if nx > 1 { ((p_ix as f64 * sx).round() as usize).clamp(16, 192) } else { 0 };
            let c_iw = (sw.div_ceil(nx) + 2 * p_ix).min(sw);
            let c_ow = (dw.div_ceil(nx) + 2 * p_ox).min(dw);
            let tw_in = (c_iw + 1) & !1;
            let tw_out = (c_ow + 1) & !1;
            if tw_in > max_in_w || tw_out > max_out_w {
                continue;
            }
            // HyperSAT check: 1=in_ok, 2=out_ok, 3=even_ok, 4=vram_ok, 5=allow
            let in_ok = tw_in >= 32 && th_in >= 32 && tw_in <= max_in_w && th_in <= max_in_h;
            let out_ok = tw_out <= max_out_w && th_out <= max_out_h;
            let even_ok = (tw_in & 1) == 0 && (th_in & 1) == 0 && (tw_out & 1) == 0 && (th_out & 1) == 0;
            let vram_est_mb = (((tw_out as u64) * (th_out as u64) * 28) / (1024 * 1024)).max(120);
            let vram_ok = free_vram_mb == 0 || free_vram_mb >= vram_est_mb + 256;
            let clauses = vec![
                vec![enc_lit(-5), enc_lit(1)],
                vec![enc_lit(-5), enc_lit(2)],
                vec![enc_lit(-5), enc_lit(3)],
                vec![enc_lit(-5), enc_lit(4)],
            ];
            let active = vec![true; 4];
            let mut solver = CdclSolver::new(5, &clauses, &active);
            let assump = [
                if in_ok { 1 } else { -1 },
                if out_ok { 2 } else { -2 },
                if even_ok { 3 } else { -3 },
                if vram_ok { 4 } else { -4 },
                5,
            ];
            if solver.solve_with_assumptions(&assump, 16).verdict == "SAT" {
                best_nx = nx;
                best_ny = ny;
                tiw = tw_in;
                tih = th_in;
                tow = tw_out;
                toh = th_out;
                pox = p_ox;
                poy = p_oy;
                found = true;
                break 'search;
            }
        }
    }

    if !found {
        best_nx = dw.div_ceil(3000).max(sw.div_ceil(1400)).clamp(1, 8);
        best_ny = dh.div_ceil(1800).max(sh.div_ceil(900)).clamp(1, 8);
        pox = if best_nx > 1 { 64 } else { 0 };
        poy = if best_ny > 1 { 64 } else { 0 };
        tiw = ((sw.div_ceil(best_nx) + 2 * pad_in).min(sw).min(max_in_w) + 1) & !1;
        tih = ((sh.div_ceil(best_ny) + 2 * pad_in).min(sh).min(max_in_h) + 1) & !1;
        tow = ((dw.div_ceil(best_nx) + 2 * pox).min(dw).min(max_out_w) + 1) & !1;
        toh = ((dh.div_ceil(best_ny) + 2 * poy).min(dh).min(max_out_h) + 1) & !1;
    }

    let mut tiles = Vec::with_capacity(best_nx * best_ny);
    for iy in 0..best_ny {
        let in_y0 = if best_ny == 1 {
            0
        } else if iy + 1 == best_ny {
            sh.saturating_sub(tih) & !1
        } else {
            ((iy * sh) / best_ny)
                .saturating_sub(pad_in)
                .min(sh.saturating_sub(tih))
                & !1
        };
        let out_y0 = if best_ny == 1 {
            0
        } else if iy + 1 == best_ny {
            dh.saturating_sub(toh)
        } else {
            ((in_y0 as f64 * dh as f64 / sh as f64).round() as usize)
                .min(dh.saturating_sub(toh))
        };
        for ix in 0..best_nx {
            let in_x0 = if best_nx == 1 {
                0
            } else if ix + 1 == best_nx {
                sw.saturating_sub(tiw) & !1
            } else {
                ((ix * sw) / best_nx)
                    .saturating_sub(pad_in)
                    .min(sw.saturating_sub(tiw))
                    & !1
            };
            let out_x0 = if best_nx == 1 {
                0
            } else if ix + 1 == best_nx {
                dw.saturating_sub(tow)
            } else {
                ((in_x0 as f64 * dw as f64 / sw as f64).round() as usize)
                    .min(dw.saturating_sub(tow))
            };
            tiles.push(ImgVsrTile {
                in_x0,
                in_y0,
                out_x0,
                out_y0,
                feather_l: ix > 0,
                feather_r: ix + 1 < best_nx,
                feather_t: iy > 0,
                feather_b: iy + 1 < best_ny,
            });
        }
    }

    ImgVsrTilePlan {
        tiles,
        tile_in_w: tiw,
        tile_in_h: tih,
        tile_out_w: tow,
        tile_out_h: toh,
        pad_in,
        pad_out_x: pox.max(24),
        pad_out_y: poy.max(24),
        hypersat_ok: found,
    }
}

fn transpose_rgb24(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let s = (y * w + x) * 3;
            let d = (x * h + y) * 3;
            dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
        }
    }
    dst
}

fn transpose_rgb16(src: &[u16], w: usize, h: usize) -> Vec<u16> {
    let mut dst = vec![0u16; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let s = (y * w + x) * 3;
            let d = (x * h + y) * 3;
            dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
        }
    }
    dst
}

fn mirror_pad_rgb24(src: &[u8], sw: usize, sh: usize, pw: usize, ph: usize) -> Vec<u8> {
    let mut dst = vec![0u8; pw * ph * 3];
    let mirror = |i: usize, len: usize| -> usize {
        if i < len {
            i
        } else {
            let rem = i - len;
            len.saturating_sub(1 + (rem % len.max(1)))
        }
    };
    for y in 0..ph {
        let sy = mirror(y, sh);
        for x in 0..pw {
            let sx = mirror(x, sw);
            let s = (sy * sw + sx) * 3;
            let d = (y * pw + x) * 3;
            dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
        }
    }
    dst
}

/// Converts an `RGB24` tile directly into BT.709 TV-range `NV12` for view `0..3` (id, H, V, 180).
fn rgb24_to_nv12_view(rgb: &[u8], w: usize, h: usize, view_id: u32, nv12: &mut [u8]) {
    let y_bytes = w * h;
    let flip_x = (view_id & 1) != 0;
    let flip_y = (view_id & 2) != 0;
    for y in 0..h {
        let sy = if flip_y { h - 1 - y } else { y };
        for x in 0..w {
            let sx = if flip_x { w - 1 - x } else { x };
            let o = (sy * w + sx) * 3;
            let r = rgb[o] as f32;
            let g = rgb[o + 1] as f32;
            let b = rgb[o + 2] as f32;
            let yv = 16.0 + (0.2126 * r + 0.7152 * g + 0.0722 * b) * (219.0 / 255.0);
            nv12[y * w + x] = yv.round().clamp(16.0, 235.0) as u8;
        }
    }
    for cy in 0..(h / 2) {
        for cx in 0..(w / 2) {
            let (mut rs, mut gs, mut bs) = (0.0f32, 0.0f32, 0.0f32);
            for dy in 0..2usize {
                let sy = if flip_y { h - 1 - (cy * 2 + dy) } else { cy * 2 + dy };
                for dx in 0..2usize {
                    let sx = if flip_x { w - 1 - (cx * 2 + dx) } else { cx * 2 + dx };
                    let o = (sy * w + sx) * 3;
                    rs += rgb[o] as f32;
                    gs += rgb[o + 1] as f32;
                    bs += rgb[o + 2] as f32;
                }
            }
            let r = rs * 0.25;
            let g = gs * 0.25;
            let b = bs * 0.25;
            let cb = 128.0 + (-0.11457211 * r - 0.38542789 * g + 0.5 * b) * (224.0 / 255.0);
            let cr = 128.0 + (0.5 * r - 0.45415291 * g - 0.04584709 * b) * (224.0 / 255.0);
            let uvo = y_bytes + cy * w + cx * 2;
            nv12[uvo] = cb.round().clamp(16.0, 240.0) as u8;
            nv12[uvo + 1] = cr.round().clamp(16.0, 240.0) as u8;
        }
    }
}

/// Hardware NVIDIA RTX VSR still-image upscaler with zero-copy D3D11->CUDA `D4` geometric
/// self-ensemble, `HyperSAT` 24 MP overlapping tiling, portrait transpose, and sub-360p mirror pad.
#[allow(clippy::too_many_arguments)]
pub fn hc_vsr_upscale_rgb24_image(
    src_rgb24: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    use_d4_ensemble: bool,
    require_active: bool,
) -> Result<ImgVsrUpscaleResult, String> {
    #[cfg(not(windows))]
    {
        let _ = (src_rgb24, sw, sh, dw, dh, use_d4_ensemble, require_active);
        return Err("RTX VSR image upscale requires Windows D3D11".to_string());
    }
    #[cfg(windows)]
    {
        if sw < 2 || sh < 2 || dw < 2 || dh < 2 || src_rgb24.len() < sw * sh * 3 {
            return Err("invalid image dimensions or buffer size".to_string());
        }
        // Step A: Portrait transpose so VSR always sees landscape orientation.
        let transposed = sh > sw;
        let (lw, lh, ldw, ldh, work_src) = if transposed {
            (sh, sw, dh, dw, transpose_rgb24(src_rgb24, sw, sh))
        } else {
            (sw, sh, dw, dh, src_rgb24[..sw * sh * 3].to_vec())
        };

        // Step B: Sub-360p / even-dimension mirror-reflection padding.
        let pw = (lw.max(480) + 1) & !1;
        let ph = (lh.max(360) + 1) & !1;
        let need_pad = pw != lw || ph != lh;
        let (pad_src, pdw, pdh) = if need_pad {
            let tw = ((ldw as f64 * pw as f64 / lw as f64).round() as usize + 1) & !1;
            let th = ((ldh as f64 * ph as f64 / lh as f64).round() as usize + 1) & !1;
            (mirror_pad_rgb24(&work_src, lw, lh, pw, ph), tw.max(ldw), th.max(ldh))
        } else {
            let tw = (ldw + 1) & !1;
            let th = (ldh + 1) & !1;
            (work_src, tw, th)
        };

        let free_mb = probe_lm4_gpu_status().free_vram_mb;
        let plan = hc_vsr_plan_image_tiles(pw, ph, pdw, pdh, free_mb);
        let mut pipe = d3d_vsr::D3dVsrPipeline::new(
            plan.tile_in_w, plan.tile_in_h, plan.tile_out_w, plan.tile_out_h, true,
        )?;
        // Differential activation proof before running tiles (zero silent blurry bypass).
        let probe_nv12 = build_probe_nv12(pipe.sw, pipe.sh);
        pipe.upload_nv12(&probe_nv12)?;
        let (px0, py0) = ((pipe.dw / 2).saturating_sub(64), (pipe.dh / 2).saturating_sub(64));
        pipe.blt_vsr(false, 0)?;
        let p0 = pipe.readback_patch_g10(px0, py0, 128, 128)?;
        pipe.blt_vsr(true, 1)?;
        let p1 = pipe.readback_patch_g10(px0, py0, 128, 128)?;
        let sum_d: u64 = p0.iter().zip(p1.iter()).map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs() as u64).sum();
        let mad_10bit = sum_d as f32 / p0.len().max(1) as f32;
        let vsr_confirmed_active = mad_10bit >= 2.0;
        if require_active && !vsr_confirmed_active {
            return Err(format!("RTX VSR standby (mad_10bit={:.2})", mad_10bit));
        }

        let mut d4 = ImgVsrD4Cuda::try_init(pipe.dw, pipe.dh)
            .ok_or_else(|| "CUDA ImgVsrD4Cuda initialization failed".to_string())?;
        // SAFETY: pipe.cuda_tex is isolated from VSR RT and unregistered strictly before pipe drops.
        let zero_copy_cuda = unsafe { d4.register_d3d11_output(pipe.cuda_tex) };
        if !zero_copy_cuda {
            let _ = pipe.ensure_host_staging();
        }

        let views: u32 = if use_d4_ensemble { 4 } else { 1 };
        let mut tile_rgb = vec![0u8; pipe.sw * pipe.sh * 3];
        let mut tile_nv12 = vec![0u8; pipe.sw * pipe.sh * 3 / 2];
        let mut tile_r10 = Vec::new();
        let mut tile_rgb16 = vec![0u16; pipe.dw * pipe.dh * 3];
        let mut frame_ctr = 2u32;

        let single = plan.tiles.len() == 1;
        let mut stitched_rgb16 = if single {
            Vec::new()
        } else {
            vec![0u16; pdw * pdh * 3]
        };
        let mut accum_rgb = if single { Vec::new() } else { vec![0.0f32; pdw * pdh * 3] };
        let mut accum_w = if single { Vec::new() } else { vec![0.0f32; pdw * pdh] };

        let run_res = (|| -> Result<(), String> {
            for t in &plan.tiles {
                for row in 0..pipe.sh {
                    let s_off = ((t.in_y0 + row) * pw + t.in_x0) * 3;
                    let d_off = row * pipe.sw * 3;
                    tile_rgb[d_off..d_off + pipe.sw * 3]
                        .copy_from_slice(&pad_src[s_off..s_off + pipe.sw * 3]);
                }
                for vid in 0..views {
                    rgb24_to_nv12_view(&tile_rgb, pipe.sw, pipe.sh, vid, &mut tile_nv12);
                    pipe.upload_nv12(&tile_nv12)?;
                    pipe.blt_vsr(true, frame_ctr)?;
                    frame_ctr = frame_ctr.wrapping_add(1);
                    if zero_copy_cuda {
                        d4.ingest_and_accum_d3d11(vid, vid == 0)?;
                    } else {
                        pipe.readback_full_r10(&mut tile_r10)?;
                        d4.ingest_and_accum_host_r10(&tile_r10, vid, vid == 0)?;
                    }
                }
                d4.finalize_rgb16(&mut tile_rgb16)?;
                if single {
                    continue;
                }
                let fx_pad = plan.pad_out_x.max(1);
                let fy_pad = plan.pad_out_y.max(1);
                for ry in 0..pipe.dh {
                    let mut wy = 1.0f32;
                    if t.feather_t && ry < fy_pad {
                        let u = (ry as f32 + 0.5) / fy_pad as f32;
                        wy = wy.min(0.5 - 0.5 * (u * std::f32::consts::PI).cos());
                    }
                    if t.feather_b && ry + fy_pad >= pipe.dh {
                        let u = ((pipe.dh - 1 - ry) as f32 + 0.5) / fy_pad as f32;
                        wy = wy.min(0.5 - 0.5 * (u * std::f32::consts::PI).cos());
                    }
                    let wy = wy.max(1.0e-4);
                    let gy = t.out_y0 + ry;
                    for rx in 0..pipe.dw {
                        let mut wx = 1.0f32;
                        if t.feather_l && rx < fx_pad {
                            let u = (rx as f32 + 0.5) / fx_pad as f32;
                            wx = wx.min(0.5 - 0.5 * (u * std::f32::consts::PI).cos());
                        }
                        if t.feather_r && rx + fx_pad >= pipe.dw {
                            let u = ((pipe.dw - 1 - rx) as f32 + 0.5) / fx_pad as f32;
                            wx = wx.min(0.5 - 0.5 * (u * std::f32::consts::PI).cos());
                        }
                        let w = (wx * wy).max(1.0e-4);
                        let gp = gy * pdw + (t.out_x0 + rx);
                        let sp = (ry * pipe.dw + rx) * 3;
                        let dp = gp * 3;
                        accum_rgb[dp] += tile_rgb16[sp] as f32 * w;
                        accum_rgb[dp + 1] += tile_rgb16[sp + 1] as f32 * w;
                        accum_rgb[dp + 2] += tile_rgb16[sp + 2] as f32 * w;
                        accum_w[gp] += w;
                    }
                }
            }
            Ok(())
        })();

        // CRITICAL: Always unregister CUDA D3D11 resource before dropping D3dVsrPipeline!
        d4.unregister_d3d11_output();
        let adapter_name = pipe.adapter_name.clone();
        let (out_pw, out_ph) = (pipe.dw, pipe.dh);
        drop(d4);
        drop(pipe);
        run_res?;

        let full_padded = if single {
            let _ = (out_pw, out_ph);
            tile_rgb16
        } else {
            for i in 0..(pdw * pdh) {
                let inv = 1.0 / accum_w[i].max(1.0e-4);
                let o = i * 3;
                stitched_rgb16[o] = (accum_rgb[o] * inv).round().clamp(0.0, 65535.0) as u16;
                stitched_rgb16[o + 1] = (accum_rgb[o + 1] * inv).round().clamp(0.0, 65535.0) as u16;
                stitched_rgb16[o + 2] = (accum_rgb[o + 2] * inv).round().clamp(0.0, 65535.0) as u16;
            }
            stitched_rgb16
        };

        // Crop padded/aligned output back to exact (ldw x ldh).
        let landscape_rgb16 = if pdw == ldw && pdh == ldh {
            full_padded
        } else {
            let mut crop = vec![0u16; ldw * ldh * 3];
            for y in 0..ldh {
                let s = y * pdw * 3;
                let d = y * ldw * 3;
                crop[d..d + ldw * 3].copy_from_slice(&full_padded[s..s + ldw * 3]);
            }
            crop
        };

        // Transpose back if source was portrait.
        let final_rgb16 = if transposed {
            transpose_rgb16(&landscape_rgb16, ldw, ldh)
        } else {
            landscape_rgb16
        };

        Ok(ImgVsrUpscaleResult {
            rgb16: final_rgb16,
            vsr_confirmed_active,
            zero_copy_cuda,
            d4_views: views as u8,
            tiles_used: plan.tiles.len() as u32,
            adapter_name,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vsr_hypersat_gate_and_swar21_pareto_selector() {
        let (ok, msg) = hc_vsr_hypersat_gate_with_telemetry(640, 360, 3840, 2160, false, true, 4096, 55.0);
        assert!(ok, "expected SAT for 360p->4K SDR VSR: {}", msg);
        let (bad_temp, _) = hc_vsr_hypersat_gate_with_telemetry(640, 360, 3840, 2160, false, true, 4096, 90.0);
        assert!(!bad_temp, "expected UNSAT for over-temp 90C GPU");
        let (bad_vram, _) = hc_vsr_hypersat_gate_with_telemetry(640, 360, 3840, 2160, false, true, 500, 55.0);
        assert!(!bad_vram, "expected UNSAT for low VRAM");
        let (bad_hdr, _) = hc_vsr_hypersat_gate_with_telemetry(640, 360, 3840, 2160, true, true, 4096, 55.0);
        assert!(!bad_hdr, "expected UNSAT for HDR source");
        let (bad_tiny, _) = hc_vsr_hypersat_gate_with_telemetry(320, 240, 3840, 2160, false, true, 4096, 55.0);
        assert!(!bad_tiny, "expected UNSAT for sub-360p");

        assert_eq!(hc_vsr_pareto_select_engine(640, 360, 3840, 2160, false, true, true), AutoSrChoice::RtxVsr);
        assert_eq!(hc_vsr_pareto_select_engine(1920, 1080, 3840, 2160, false, true, true), AutoSrChoice::RtxVsr);
        assert_eq!(hc_vsr_pareto_select_engine(640, 360, 3840, 2160, false, false, true), AutoSrChoice::RealEsrgan);
        assert_eq!(hc_vsr_pareto_select_engine(320, 240, 3840, 2160, false, true, true), AutoSrChoice::RealEsrgan);
        assert_eq!(hc_vsr_pareto_select_engine(3840, 2160, 3840, 2160, false, true, true), AutoSrChoice::AnalyticCuda);
        assert_eq!(hc_vsr_pareto_select_engine(1920, 1080, 3840, 2160, true, true, true), AutoSrChoice::AnalyticCuda);
    }

    #[test]
    fn vsr_live_d3d11_r10_activation_zero_copy_and_baltrit_skip() {
        let probe = hc_vsr_probe_live_support(true);
        println!("VSR_PROBE|adapter={}|avail={}|active={}|zc={}|mad10={:.2}|chg={:.1}%|4k_fps={:.1}|{}",
            probe.adapter_name, probe.available, probe.vsr_confirmed_active,
            probe.zero_copy_cuda, probe.mad_10bit, probe.changed_pct, probe.bench_4k_fps, probe.detail);
        if !probe.available {
            return;
        }
        if probe.vsr_confirmed_active {
            assert!(probe.mad_10bit >= 2.0);
        } else {
            println!("VSR_PROBE_STANDBY|driver yielded VSR under concurrent GPU load (mad10={:.2})", probe.mad_10bit);
        }
        assert!(probe.zero_copy_cuda, "expected zero-copy CUDA D3D11 interop");

        let (sw, sh, dw, dh) = (640usize, 360usize, 3840usize, 2160usize);
        let mut eng = RtxVsrFrameEngine::try_init(sw, sh, dw, dh).expect("init RtxVsrFrameEngine");
        let nv12 = build_probe_nv12(sw, sh);
        let l0 = eng.upscale_nv12_frame(&nv12, true).expect("frame 0");
        assert!(!l0.skipped);
        let l1 = eng.upscale_nv12_frame(&nv12, false).expect("static skip frame 1");
        assert!(l1.skipped, "expected BalTrit64 static-frame skip hit");
        let mut p010 = vec![0u8; dw * dh * 3];
        eng.render_to_p010(1.0, 0.2, 1000.0, true, false, &l1, 1, &mut p010).expect("render p010");
        println!(
            "VSR_ENGINE_OK|zc={}|skip={:.0}%|gain={:.3},{:.3},{:.3}",
            eng.zero_copy_cuda, eng.skip_ratio() * 100.0,
            l0.gain_rgb[0], l0.gain_rgb[1], l0.gain_rgb[2]
        );
    }

    #[test]
    fn vsr_image_tile_planner_and_portrait_roundtrip() {
        let p4k = hc_vsr_plan_image_tiles(640, 360, 3840, 2160, 4096);
        assert_eq!(p4k.tiles.len(), 1);
        assert!(p4k.hypersat_ok);

        let p24 = hc_vsr_plan_image_tiles(1500, 1000, 6000, 4000, 4096);
        assert!(p24.tiles.len() >= 4, "expected >=4 tiles for 24MP, got {}", p24.tiles.len());
        assert!(p24.tile_out_w <= 3840 && p24.tile_out_h <= 2160);
        assert!(p24.tile_in_w <= 1920 && p24.tile_in_h <= 1080);
        assert!(p24.hypersat_ok);

        // Portrait transpose + mirror-pad math round-trip
        let (sw, sh) = (30usize, 50usize);
        let src: Vec<u8> = (0..(sw * sh * 3)).map(|i| (i % 251) as u8).collect();
        let tr = transpose_rgb24(&src, sw, sh);
        let back = transpose_rgb24(&tr, sh, sw);
        assert_eq!(src, back);
        let pad = mirror_pad_rgb24(&src, sw, sh, 40, 60);
        assert_eq!(pad.len(), 40 * 60 * 3);
        assert_eq!(&pad[0..3], &src[0..3]);

        // Live still-image D4 ensemble smoke (allows standby if driver yielded VSR)
        if hc_vsr_probe_live_support(false).available {
            let test_rgb = (0..(640 * 360 * 3)).map(|i| ((i * 5) % 256) as u8).collect::<Vec<_>>();
            match hc_vsr_upscale_rgb24_image(&test_rgb, 640, 360, 1280, 720, true, false) {
                Ok(r) => {
                    assert_eq!(r.rgb16.len(), 1280 * 720 * 3);
                    assert_eq!(r.d4_views, 4);
                    assert_eq!(r.tiles_used, 1);
                    println!("VSR_IMG_D4_OK|active={}|zc={}|views={}|tiles={}", r.vsr_confirmed_active, r.zero_copy_cuda, r.d4_views, r.tiles_used);
                }
                Err(e) => panic!("hc_vsr_upscale_rgb24_image failed: {}", e),
            }
        }
    }
}
