//! ArkBoost v2.12.1 — Cross-Vendor SM5.0 Bidirectional Sub-Pixel Optical Flow + `S^3` ZCBF Verifier,
//! Multi-GPU Dual-Adapter Pre-Flight Bench, Certified E-Graph HLSL Verification,
//! Reversible PSO/Shader Cache Repair & 1-Click ARK DevKit / UE 5.5 Mod Plugin Exporter.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, zero DLL injection.
//! `fan_out = 6`: `crate::ark_boost_core`, `crate::ark_boost_data`,
//! `crate::ark_boost_phys`, `crate::deep_entropy_stream`, `crate::hyper_unreal_path`, `crate::ue5_boost_stoch`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::ark_boost_core::{
    classify_ark_roofline, is_virtual_display_adapter, resolve_ark_saved_dir,
    run_d3d11_gpu_microbench, save_ark_roofline_cache, ArkHostAudit, ARK_BOOST_VERSION,
};
use crate::ark_boost_data::HYPER_ARK_DATA_PZR1_H;
pub use crate::ark_boost_data::{
    backup_ark_saves_pzr1, export_ark_sys_hygiene_script, export_ark_wof_compression_script,
    restore_ark_saves_pzr1, run_ark_data_preflight, scan_ark_storage_entropy,
    ArkDataPreflightReport, ArkSaveBackupReport, ArkStorageEntropyReport,
};
#[cfg(windows)]
use crate::ark_boost_phys::{com_vfn, release_com, verify_ark_xpbd_sm5_on_device};
use crate::ark_boost_phys::{
    verify_morton23_broadphase_recall, verify_pga3d_motor_chain, HYPER_ARK_FOLIAGE_CLIPMAP_CS_USF,
    HYPER_ARK_MORTON23_BROADPHASE_H, HYPER_ARK_PGA3D_MOTOR_H, HYPER_ARK_SWE_FLUID_CS_USF,
    HYPER_ARK_XPBD_COLOR_CS_USF, HYPER_ARK_XPBD_PHYSICS_H,
};
pub use crate::ark_boost_phys::{
    run_ark_physics_preflight, ArkPhysicsPreflightReport, ArkXpbdVerify,
};
use crate::hyper_unreal_path::{
    verify_hyperpath_egraph_kernels, HYPER_UNREAL_OPTIFLOW_PYRAMID_USF, HYPER_UNREAL_PATH_USH,
    HYPER_UNREAL_TSR6_USF, HYPER_UNREAL_VIEW_EXT_CPP, HYPER_UNREAL_VIEW_EXT_H,
};

#[derive(Clone, Debug, Default)]
pub struct ArkOptiFlowVerify {
    pub adapter_index: u32,
    pub adapter_name: String,
    pub ok: bool,
    pub hud_lock_ok: bool,
    pub motion_ok: bool,
    pub elapsed_ms: f64,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct ArkPreflightReport {
    pub adapters_tested: usize,
    pub optiflow_verify: ArkOptiFlowVerify,
    pub nvof_dll_present: bool,
    pub dual_gpu_ready: bool,
    pub summary: String,
}

/// Cross-vendor SM5.0 HLSL: Bidirectional Sub-Pixel Optical Flow warp + forward/backward
/// occlusion consistency + 4D `S^3` stereographic color lift + ZCBF barrier + exact static-HUD lock.
pub const HLSL_CS_ARK_OPTIFLOW_S3_ZCBF: &str = r#"
RWStructuredBuffer<float4> gCurr : register(u0);
RWStructuredBuffer<float4> gPrev : register(u1);
RWStructuredBuffer<float4> gOut  : register(u2);
cbuffer ArkOfParams : register(b0) { uint gW; uint gH; float gAlpha; float gGamma; };
float ArkLuma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float4 ArkLiftS3(float3 c) { float s = dot(c, c); float inv = rcp(s + 1.0); return float4(2.0 * c * inv, (s - 1.0) * inv); }
float3 ArkSamplePrev(int x, int y) {
    int sx = clamp(x, 0, (int)gW - 1);
    int sy = clamp(y, 0, (int)gH - 1);
    return max(gPrev[(uint)sy * gW + (uint)sx].rgb, 0.0);
}
float3 ArkSampleCurr(int x, int y) {
    int sx = clamp(x, 0, (int)gW - 1);
    int sy = clamp(y, 0, (int)gH - 1);
    return max(gCurr[(uint)sy * gW + (uint)sx].rgb, 0.0);
}
float3 ArkSampleBilinearPrev(float fx, float fy) {
    float cx = clamp(fx, 0.0, (float)gW - 1.0);
    float cy = clamp(fy, 0.0, (float)gH - 1.0);
    int x0 = (int)floor(cx);
    int y0 = (int)floor(cy);
    float tx = cx - (float)x0;
    float ty = cy - (float)y0;
    float3 c00 = ArkSamplePrev(x0, y0);
    float3 c10 = ArkSamplePrev(x0 + 1, y0);
    float3 c01 = ArkSamplePrev(x0, y0 + 1);
    float3 c11 = ArkSamplePrev(x0 + 1, y0 + 1);
    return lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty);
}
groupshared float gsPrevLuma[10][10];
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    // Cooperatively cache 10x10 gPrev luma halo BEFORE any early return
    uint tid = gtid.y * 8u + gtid.x;
    int2 tileBase = int2(gid.xy * 8u) - int2(1, 1);
    for (uint k = tid; k < 100u; k += 64u) {
        uint ly = k / 10u;
        uint lx = k - ly * 10u;
        gsPrevLuma[ly][lx] = ArkLuma(ArkSamplePrev(tileBase.x + (int)lx, tileBase.y + (int)ly));
    }
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= gW || dtid.y >= gH) return;
    uint idx = dtid.y * gW + dtid.x;
    float3 c = max(gCurr[idx].rgb, 0.0);
    float3 p = max(gPrev[idx].rgb, 0.0);
    float3 absd = abs(c - p);
    // Exact static-HUD lock: zero ghosting on hotbar, compass & dino text
    if (absd.r + absd.g + absd.b < 0.002) {
        gOut[idx] = float4(c, 1.0);
        return;
    }
    float cLuma = ArkLuma(c);
    // Forward 2D 9-tap search from groupshared 10x10 luma halo (dx, dy in {-1, 0, 1})
    float bestErr = 1e9;
    int2 bestFwd = int2(0, 0);
    [unroll] for (int dy = -1; dy <= 1; ++dy) {
        [unroll] for (int dx = -1; dx <= 1; ++dx) {
            float err = abs(cLuma - gsPrevLuma[(int)gtid.y + 1 + dy][(int)gtid.x + 1 + dx]);
            if (err < bestErr) { bestErr = err; bestFwd = int2(dx, dy); }
        }
    }
    int mx = (int)dtid.x + bestFwd.x;
    int my = (int)dtid.y + bestFwd.y;
    // Parabolic sub-pixel refinement clamped to [-0.5, 0.5]
    float eL = abs(cLuma - ArkLuma(ArkSamplePrev(mx - 1, my)));
    float eR = abs(cLuma - ArkLuma(ArkSamplePrev(mx + 1, my)));
    float eU = abs(cLuma - ArkLuma(ArkSamplePrev(mx, my - 1)));
    float eD = abs(cLuma - ArkLuma(ArkSamplePrev(mx, my + 1)));
    float denX = eL - 2.0 * bestErr + eR;
    float denY = eU - 2.0 * bestErr + eD;
    float subX = (denX > 1e-4) ? clamp(0.5 * (eL - eR) / denX, -0.5, 0.5) : 0.0;
    float subY = (denY > 1e-4) ? clamp(0.5 * (eU - eD) / denY, -0.5, 0.5) : 0.0;
    float3 pWarp = ArkSampleBilinearPrev((float)dtid.x + (float)bestFwd.x + subX, (float)dtid.y + (float)bestFwd.y + subY);
    // Backward consistency search from warped prev sample back into current frame
    float pLuma = ArkLuma(ArkSamplePrev(mx, my));
    float bestBwdErr = 1e9;
    int2 bestBwd = int2(0, 0);
    [unroll] for (int by = -1; by <= 1; ++by) {
        [unroll] for (int bx = -1; bx <= 1; ++bx) {
            float errB = abs(pLuma - ArkLuma(ArkSampleCurr(mx + bx, my + by)));
            if (errB < bestBwdErr) { bestBwdErr = errB; bestBwd = int2(bx, by); }
        }
    }
    float2 fb = float2(bestFwd + bestBwd);
    float occConf = rcp(1.0 + dot(fb, fb));
    float sim = dot(ArkLiftS3(c), ArkLiftS3(pWarp));
    float yDiff = cLuma - ArkLuma(pWarp);
    float zcbf = rcp(1.0 + gGamma * yDiff * yDiff);
    float simGate = lerp(0.35, 1.0, smoothstep(0.76, 0.94, sim));
    float w = clamp(gAlpha * zcbf * occConf * simGate, 0.0, 1.0);
    float3 outRgb = max(lerp(c, pWarp, w), 0.0);
    gOut[idx] = float4(outRgb, 1.0);
}
"#;

#[cfg(windows)]
mod win_opt {
    use super::{com_vfn, release_com, ArkOptiFlowVerify, HLSL_CS_ARK_OPTIFLOW_S3_ZCBF};
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::OnceLock;
    use std::time::Instant;

    const IID_IDXGIFACTORY1: [u8; 16] = [
        0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d, 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87,
    ];

    #[repr(C)]
    struct BufDesc { byte_width: u32, usage: u32, bind_flags: u32, cpu_access_flags: u32, misc_flags: u32, stride: u32 }
    #[repr(C)]
    struct SubresData { p_sys_mem: *const c_void, sys_mem_pitch: u32, sys_mem_slice_pitch: u32 }
    #[repr(C)]
    struct MappedSubres { p_data: *mut c_void, row_pitch: u32, depth_pitch: u32 }
    #[repr(C)]
    struct UavDesc { format: u32, view_dimension: u32, first_element: u32, num_elements: u32, flags: u32 }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct OfParams { w: u32, h: u32, alpha: f32, gamma: f32 }

    type FnCreateFactory = crate::ark_boost_core::FnCreateDxgiFactory1;
    type FnCreateDevice = crate::ark_boost_core::FnD3d11CreateDevice;
    type FnD3DCompile = crate::ark_boost_core::FnD3dCompile;

    fn load_dx_syms() -> Option<(FnCreateFactory, FnCreateDevice, FnD3DCompile)> {
        crate::ark_boost_core::load_dx_syms()
    }

    pub fn load_dx_syms_pub() -> Option<(FnCreateFactory, FnCreateDevice, FnD3DCompile)> {
        load_dx_syms()
    }

    pub fn verify_optiflow_sm5_on_device(
        dev: *mut c_void,
        ctx: *mut c_void,
        adapter_idx: u32,
        adapter_name: &str,
    ) -> ArkOptiFlowVerify {
        let t0 = Instant::now();
        let Some((_, _, compile)) = load_dx_syms() else {
            return ArkOptiFlowVerify {
                adapter_index: adapter_idx,
                adapter_name: adapter_name.to_string(),
                note: "d3dcompiler unavailable".to_string(),
                ..ArkOptiFlowVerify::default()
            };
        };
        // SAFETY: borrows caller-owned dev/ctx; creates & releases only its own compute resources.
        unsafe {
            type BlobPtr = unsafe extern "system" fn(*mut c_void) -> *const c_void;
            type BlobSz = unsafe extern "system" fn(*mut c_void) -> usize;
            type CrCs = unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> i32;
            type CrBuf = unsafe extern "system" fn(*mut c_void, *const BufDesc, *const SubresData, *mut *mut c_void) -> i32;
            type CrUav = unsafe extern "system" fn(*mut c_void, *mut c_void, *const UavDesc, *mut *mut c_void) -> i32;
            type SetCb = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
            type SetUav = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32);
            type SetCs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
            type Dispatch = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
            type CopyRes = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
            type MapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut MappedSubres) -> i32;
            type UnmapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);

            static OPTIFLOW_DXBC: OnceLock<Option<Vec<u8>>> = OnceLock::new();
            let cached_dxbc = OPTIFLOW_DXBC.get_or_init(|| {
                let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
                let hr_c = compile(
                    HLSL_CS_ARK_OPTIFLOW_S3_ZCBF.as_ptr(),
                    HLSL_CS_ARK_OPTIFLOW_S3_ZCBF.len(),
                    c"ark_optiflow_s3.hlsl".as_ptr().cast(),
                    null(),
                    null_mut(),
                    c"main".as_ptr().cast(),
                    c"cs_5_0".as_ptr().cast(),
                    1 << 15,
                    0,
                    &mut blob,
                    &mut err,
                );
                release_com(err);
                if hr_c < 0 || blob.is_null() {
                    release_com(blob);
                    return None;
                }
                let ptr = (com_vfn::<BlobPtr>(blob, 3))(blob) as *const u8;
                let sz = (com_vfn::<BlobSz>(blob, 4))(blob);
                let out = if !ptr.is_null() && sz > 0 {
                    Some(std::slice::from_raw_parts(ptr, sz).to_vec())
                } else {
                    None
                };
                release_com(blob);
                out
            });
            let Some(dxbc) = cached_dxbc.as_deref() else {
                return ArkOptiFlowVerify {
                    adapter_index: adapter_idx,
                    adapter_name: adapter_name.to_string(),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    note: "SM5.0 Optical Flow shader compile failed".to_string(),
                    ..ArkOptiFlowVerify::default()
                };
            };

            let mut cs: *mut c_void = null_mut();
            let _ = (com_vfn::<CrCs>(dev, 18))(
                dev,
                dxbc.as_ptr().cast(),
                dxbc.len(),
                null_mut(),
                &mut cs,
            );

            const W: usize = 64;
            const H: usize = 64;
            const N: usize = W * H;
            // Top-left: 2D diagonal moving gradient; top-right: sharp disocclusion step; bottom: exact static HUD
            let mut curr = vec![[0.60f32, 0.48, 0.35, 1.0]; N];
            let mut prev = vec![[0.35f32, 0.30, 0.25, 1.0]; N];
            for y in 0..32 {
                for x in 0..32 {
                    let g = ((x + y) % 8) as f32 * 0.015;
                    curr[y * W + x] = [0.60 + g, 0.48 + g * 0.5, 0.35, 1.0];
                    let px = x.saturating_sub(1);
                    let py = y.saturating_sub(1);
                    let pg = ((px + py) % 8) as f32 * 0.015;
                    prev[y * W + x] = [0.35 + pg, 0.30 + pg * 0.5, 0.25, 1.0];
                }
                for x in 32..W {
                    curr[y * W + x] = [0.95, 0.12, 0.10, 1.0];
                    prev[y * W + x] = [0.08, 0.10, 0.82, 1.0];
                }
            }
            for y in 32..H {
                for x in 0..W {
                    curr[y * W + x] = [0.90, 0.85, 0.20, 1.0];
                    prev[y * W + x] = [0.90, 0.85, 0.20, 1.0];
                }
            }
            let params = OfParams { w: W as u32, h: H as u32, alpha: 0.5, gamma: 2.5 };
            let bd_u = BufDesc { byte_width: (N * 16) as u32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
            let bd_st = BufDesc { byte_width: (N * 16) as u32, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
            let bd_cb = BufDesc { byte_width: 16, usage: 0, bind_flags: 0x04, cpu_access_flags: 0, misc_flags: 0, stride: 0 };
            let ud = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: N as u32, flags: 0 };
            let sd_c = SubresData { p_sys_mem: curr.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let sd_p = SubresData { p_sys_mem: prev.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let sd_cb = SubresData { p_sys_mem: (&params as *const OfParams).cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };

            let (mut b_c, mut b_p, mut b_o, mut b_st, mut b_cb) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
            let (mut u_c, mut u_p, mut u_o) = (null_mut(), null_mut(), null_mut());
            let ok_r = !cs.is_null()
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_u, &sd_c, &mut b_c) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_u, &sd_p, &mut b_p) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_u, null(), &mut b_o) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_st, null(), &mut b_st) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_cb, &sd_cb, &mut b_cb) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_c, &ud, &mut u_c) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_p, &ud, &mut u_p) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_o, &ud, &mut u_o) >= 0;

            let mut motion_ok = false;
            let mut hud_lock_ok = false;
            let mut sample_m = [0.0f32; 4];
            let mut gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ok_r {
                let tg0 = Instant::now();
                let uavs = [u_c, u_p, u_o];
                let cnts = [0u32; 3];
                (com_vfn::<SetCs>(ctx, 69))(ctx, cs, null(), 0);
                (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, &b_cb);
                (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, uavs.as_ptr(), cnts.as_ptr());
                (com_vfn::<Dispatch>(ctx, 41))(ctx, 8, 8, 1);
                (com_vfn::<CopyRes>(ctx, 47))(ctx, b_st, b_o);
                let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                if (com_vfn::<MapRes>(ctx, 14))(ctx, b_st, 0, 1, 0, &mut m) >= 0 {
                    if !m.p_data.is_null() {
                        let px = std::slice::from_raw_parts(m.p_data as *const [f32; 4], N);
                        sample_m = px[8 * W + 16];
                        let sample_occ = px[8 * W + 48];
                        let sample_hud = px[48 * W + 16];
                        let occ_ok = sample_occ[0].is_finite()
                            && sample_occ[1].is_finite()
                            && sample_occ[2].is_finite()
                            && sample_occ[0] >= 0.70
                            && sample_occ[0] <= 0.96;
                        motion_ok = sample_m[0].is_finite()
                            && sample_m[1].is_finite()
                            && sample_m[2].is_finite()
                            && sample_m[0] > 0.35
                            && sample_m[0] < 0.72
                            && occ_ok;
                        hud_lock_ok = (sample_hud[0] - 0.90).abs() < 1e-4
                            && (sample_hud[1] - 0.85).abs() < 1e-4
                            && (sample_hud[2] - 0.20).abs() < 1e-4;
                    }
                    (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
                }
                gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0;
            }
            // Unbind UAV, constant buffer, and compute shader slots before returning borrowed device/context.
            let null_uavs: [*mut c_void; 3] = [null_mut(), null_mut(), null_mut()];
            let zero_cnts = [0u32; 3];
            let null_cb: [*mut c_void; 1] = [null_mut()];
            (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, null_uavs.as_ptr(), zero_cnts.as_ptr());
            (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, null_cb.as_ptr());
            (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
            release_com(u_o);
            release_com(u_p);
            release_com(u_c);
            release_com(b_cb);
            release_com(b_st);
            release_com(b_o);
            release_com(b_p);
            release_com(b_c);
            release_com(cs);
            let ok = motion_ok && hud_lock_ok;
            ArkOptiFlowVerify {
                adapter_index: adapter_idx,
                adapter_name: adapter_name.to_string(),
                ok,
                hud_lock_ok,
                motion_ok,
                elapsed_ms: gpu_ms,
                note: if ok {
                    format!(
                        "SM5.0 BiDir SubPx+S3+ZCBF OK (motion_r={:.3}, hud_lock=exact)",
                        sample_m[0]
                    )
                } else {
                    format!("SM5.0 check failed (motion_ok={motion_ok}, hud_lock_ok={hud_lock_ok})")
                },
            }
        }
    }

    pub fn verify_optiflow_and_xpbd_shared(
        adapter_idx: u32,
        adapter_name: &str,
        run_xpbd: bool,
    ) -> (ArkOptiFlowVerify, Option<super::ArkXpbdVerify>, Option<super::ArkLumenDenoiserVerify>) {
        let Some((create_fac, create_dev, _)) = load_dx_syms() else {
            return (
                ArkOptiFlowVerify {
                    adapter_index: adapter_idx,
                    adapter_name: adapter_name.to_string(),
                    note: "d3d11/dxgi/d3dcompiler unavailable".to_string(),
                    ..ArkOptiFlowVerify::default()
                },
                None,
                None,
            );
        };
        // SAFETY: opens ONE shared D3D11 device/context for OptiFlow + XPBD + LumenCS and releases once.
        unsafe {
            let mut fac: *mut c_void = null_mut();
            let mut ad: *mut c_void = null_mut();
            type EnumAd = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0
                || fac.is_null()
                || (com_vfn::<EnumAd>(fac, 12))(fac, adapter_idx, &mut ad) < 0
                || ad.is_null()
            {
                release_com(ad);
                release_com(fac);
                return (
                    ArkOptiFlowVerify {
                        adapter_index: adapter_idx,
                        adapter_name: adapter_name.to_string(),
                        note: format!("DXGI adapter {adapter_idx} open failed"),
                        ..ArkOptiFlowVerify::default()
                    },
                    None,
                    None,
                );
            }
            let fls: [u32; 2] = [0xB100, 0xB000];
            let (mut dev, mut ctx, mut fl) = (null_mut(), null_mut(), 0u32);
            let hr_d = create_dev(ad, 0, 0, 0, fls.as_ptr(), 2, 7, &mut dev, &mut fl, &mut ctx);
            release_com(ad);
            release_com(fac);
            if hr_d < 0 || dev.is_null() || ctx.is_null() {
                release_com(ctx);
                release_com(dev);
                return (
                    ArkOptiFlowVerify {
                        adapter_index: adapter_idx,
                        adapter_name: adapter_name.to_string(),
                        note: format!("D3D11CreateDevice failed (hr=0x{hr_d:08X})"),
                        ..ArkOptiFlowVerify::default()
                    },
                    None,
                    None,
                );
            }
            let of_v = verify_optiflow_sm5_on_device(dev, ctx, adapter_idx, adapter_name);
            let (xp_v, lum_v) = if run_xpbd {
                (
                    Some(super::verify_ark_xpbd_sm5_on_device(dev, ctx, adapter_idx, adapter_name)),
                    Some(super::verify_lumen_denoiser_sm5_on_device(dev, ctx)),
                )
            } else {
                (None, None)
            };
            release_com(ctx);
            release_com(dev);
            (of_v, xp_v, lum_v)
        }
    }

    pub fn verify_optiflow_sm5(adapter_idx: u32, adapter_name: &str) -> ArkOptiFlowVerify {
        verify_optiflow_and_xpbd_shared(adapter_idx, adapter_name, false).0
    }
}

#[cfg(not(windows))]
mod win_opt {
    use super::ArkOptiFlowVerify;
    pub fn verify_optiflow_sm5(adapter_idx: u32, adapter_name: &str) -> ArkOptiFlowVerify {
        ArkOptiFlowVerify {
            adapter_index: adapter_idx,
            adapter_name: adapter_name.to_string(),
            note: "D3D11 SM5.0 verification is Windows-only".to_string(),
            ..ArkOptiFlowVerify::default()
        }
    }
    pub fn verify_optiflow_and_xpbd_shared(
        adapter_idx: u32,
        adapter_name: &str,
        _run_xpbd: bool,
    ) -> (ArkOptiFlowVerify, Option<super::ArkXpbdVerify>, Option<super::ArkLumenDenoiserVerify>) {
        (verify_optiflow_sm5(adapter_idx, adapter_name), None, None)
    }
}

pub fn verify_ark_optiflow_sm5_d3d11(adapter_idx: u32, adapter_name: &str) -> ArkOptiFlowVerify {
    win_opt::verify_optiflow_sm5(adapter_idx, adapter_name)
}

#[derive(Clone, Debug, Default)]
pub struct ArkCombinedPreflightReport {
    pub all_ok: bool,
    pub elapsed_ms: f64,
    pub summary: String,
}

/// Runs Optical Flow + Graph-Colored XPBD on **ONE shared `ID3D11Device`**, plus Morton-23,
/// PGA3D, BC7, PZR1, PTZ-LZ2, entropy gate, and SHA-256 verification.
pub fn run_ark_preflight_all(audit: &ArkHostAudit) -> ArkCombinedPreflightReport {
    let t0 = std::time::Instant::now();
    let (mut idx, mut name) = if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
        (si, sn.as_str())
    } else {
        (audit.selected_gpu_idx, audit.gpu_name.as_str())
    };
    let (mut of_v, mut xp_opt, mut lum_opt) = win_opt::verify_optiflow_and_xpbd_shared(idx, name, true);
    let mut fallback_note = String::new();
    let sec_xp_ok = xp_opt.as_ref().map(|x| x.ok).unwrap_or(!cfg!(windows));
    let sec_lum_ok = lum_opt.as_ref().map(|l| l.ok).unwrap_or(!cfg!(windows));
    if cfg!(windows) && (!of_v.ok || !sec_xp_ok || !sec_lum_ok) && idx != audit.selected_gpu_idx {
        fallback_note = format!(
            "Fallback : secondary GPU[{idx}] ({name}) failed -> retried primary GPU[{}] ({})\n",
            audit.selected_gpu_idx, audit.gpu_name
        );
        idx = audit.selected_gpu_idx;
        name = audit.gpu_name.as_str();
        let retried = win_opt::verify_optiflow_and_xpbd_shared(idx, name, true);
        of_v = retried.0;
        xp_opt = retried.1;
        lum_opt = retried.2;
    }
    let xp_ok = xp_opt.as_ref().map(|x| x.ok).unwrap_or(!cfg!(windows));
    let lum_ok = lum_opt.as_ref().map(|l| l.ok).unwrap_or(!cfg!(windows));
    let (wave_ok, wave_count, _) = crate::ue5_boost_stoch::plan_ue5_preflight_waves(&[
        "morton23", "pga3d", "egraph", "data", "stoch_xpbd_lhs",
    ]);
    let ((contacts, recall_exact, morton_ms), (study_err, norm_err), eg, data, stoch) =
        if wave_ok && wave_count == 1 {
            std::thread::scope(|sc| {
                let hm = sc.spawn(verify_morton23_broadphase_recall);
                let hp = sc.spawn(verify_pga3d_motor_chain);
                let he = sc.spawn(verify_hyperpath_egraph_cached);
                let hd = sc.spawn(|| run_ark_data_preflight(audit));
                let hs = sc.spawn(|| {
                    let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_all_lhs");
                    crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st)
                });
                (
                    hm.join().unwrap_or_else(|_| verify_morton23_broadphase_recall()),
                    hp.join().unwrap_or_else(|_| verify_pga3d_motor_chain()),
                    he.join().unwrap_or_else(|_| verify_hyperpath_egraph_cached()),
                    hd.join().unwrap_or_else(|_| run_ark_data_preflight(audit)),
                    hs.join().unwrap_or_else(|_| {
                        let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_all_lhs_fb");
                        crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st)
                    }),
                )
            })
        } else {
            let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_all_lhs");
            (
                verify_morton23_broadphase_recall(),
                verify_pga3d_motor_chain(),
                verify_hyperpath_egraph_cached(),
                run_ark_data_preflight(audit),
                crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st),
            )
        };
    let pga_ok = study_err < 1e-5 && norm_err < 1e-5;
    let eg_ok = eg.kernels_certified == eg.kernels_checked;
    let of_ok = if cfg!(windows) { of_v.ok } else { true };
    let all_ok = of_ok && xp_ok && lum_ok && recall_exact && pga_ok && eg_ok && data.all_ok && stoch.ok;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Shared-Device Pre-Flight All ===");
    if !fallback_note.is_empty() {
        s.push_str(&fallback_note);
    }
    let _ = writeln!(s, "Adapter[{}] {} (1 shared ID3D11Device)", idx, name);
    let _ = writeln!(s, "OptiFlow : ok={} | 2D hud_lock={} | {:.1} ms", of_v.ok, of_v.hud_lock_ok, of_v.elapsed_ms);
    if let Some(xv) = &xp_opt {
        let _ = writeln!(
            s,
            "XPBD     : ok={} | colors={} | max_diff={:.2e} | zcbf_bounded={} | gpu={:.2} ms",
            xv.ok, xv.color_batches, xv.max_abs_diff, xv.zcbf_bounded, xv.gpu_ms
        );
    }
    if let Some(lv) = &lum_opt {
        let _ = writeln!(
            s,
            "LumenCS  : ok={} | energy_bounded={} | zcbf_disoccl={} | gpu={:.2} ms",
            lv.ok, lv.energy_bounded, lv.zcbf_disoccl_ok, lv.gpu_ms
        );
    }
    let _ = writeln!(
        s,
        "EGraph   : kernels={}/{} | certified={eg_ok} | avg_saved={:.1}%",
        eg.kernels_certified, eg.kernels_checked, eg.avg_saved_pct
    );
    let _ = writeln!(s, "Morton23 : contacts={contacts} | recall_exact={recall_exact} | {morton_ms:.2} ms");
    let _ = writeln!(s, "PGA3D    : study_err={study_err:.2e} | norm_err={norm_err:.2e} | ok={pga_ok}");
    let _ = writeln!(
        s,
        "StochXPBD: ok={} | lhs_cases={} | res={:.4}->{:.4} | zcbf_bounded={} | wave_parallel={}",
        stoch.ok, stoch.lhs_cases, stoch.residual_before, stoch.residual_after_stoch,
        stoch.zcbf_all_bounded, wave_ok && wave_count == 1
    );
    let _ = writeln!(
        s,
        "Data/IO  : BC7={:.2}x (ok={}) | PZR1={:.2}x (ok={}) | PTZ-LZ2={:.2}x (ok={}) | SHA256={}",
        data.bc7_ratio, data.bc7_exact, data.pzr1_ratio, data.pzr1_exact,
        data.lz2_ratio, data.lz2_exact, data.sha256_ok
    );
    let _ = writeln!(s, "PREFLIGHT_ALL|all_ok={all_ok}|elapsed_ms={elapsed_ms:.1}");
    ArkCombinedPreflightReport { all_ok, elapsed_ms, summary: s }
}

/// Benchmarks EVERY DXGI adapter, updates `v=2` Roofline cache, and verifies live SM5.0
/// Optical Flow + `S^3` ZCBF on the preferred offload adapter (secondary iGPU if present).
fn verify_hyperpath_egraph_cached() -> &'static crate::hyper_unreal_path::HyperPathEgraphReport {
    static EG: std::sync::OnceLock<crate::hyper_unreal_path::HyperPathEgraphReport> = std::sync::OnceLock::new();
    EG.get_or_init(verify_hyperpath_egraph_kernels)
}

pub fn run_ark_multigpu_preflight(audit: &ArkHostAudit) -> ArkPreflightReport {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Multi-GPU & Optical Flow Pre-Flight ===");
    let mut adapters_tested = 0usize;
    for g in &audit.all_gpus {
        if is_virtual_display_adapter(&g.name, g.vendor_id, 0) {
            continue;
        }
        let br = run_d3d11_gpu_microbench(g.index);
        if br.ok {
            let _ = save_ark_roofline_cache(&br.adapter_name, br.sustained_tflops, br.sustained_bw_gbs);
            let cls = classify_ark_roofline(br.sustained_tflops, br.sustained_bw_gbs);
            let _ = writeln!(
                s,
                "GPU[{}] {} : {:.2} TF | {:.1} GB/s | {} ({:.0} ms)",
                g.index, br.adapter_name, br.sustained_tflops, br.sustained_bw_gbs, cls.label(), br.elapsed_ms
            );
        } else {
            let _ = writeln!(s, "GPU[{}] {} : bench skipped ({})", g.index, g.name, br.note);
        }
        adapters_tested += 1;
    }

    let (of_idx, of_name) = if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
        (si, sn.as_str())
    } else {
        (audit.selected_gpu_idx, audit.gpu_name.as_str())
    };
    let mut of_ver = verify_ark_optiflow_sm5_d3d11(of_idx, of_name);
    let dual_ready = audit.secondary_gpu_idx.is_some() && of_ver.ok;
    if cfg!(windows) && !of_ver.ok && of_idx != audit.selected_gpu_idx {
        let _ = writeln!(
            s,
            "Fallback : secondary GPU[{of_idx}] unavailable -> retried primary GPU[{}]",
            audit.selected_gpu_idx
        );
        of_ver = verify_ark_optiflow_sm5_d3d11(audit.selected_gpu_idx, &audit.gpu_name);
    }
    let _ = writeln!(
        s,
        "OptiFlow[{}] {} : ok={} | hud_lock={} | motion={} | {:.1} ms | {}",
        of_ver.adapter_index, of_ver.adapter_name, of_ver.ok, of_ver.hud_lock_ok,
        of_ver.motion_ok, of_ver.elapsed_ms, of_ver.note
    );
    let _ = writeln!(
        s,
        "Dual-GPU Offload Ready : {} | NVIDIA OFA Silicon (nvofapi64.dll) : {}",
        dual_ready, audit.nvof_silicon_available
    );
    ArkPreflightReport {
        adapters_tested,
        optiflow_verify: of_ver,
        nvof_dll_present: audit.nvof_silicon_available,
        dual_gpu_ready: dual_ready,
        summary: s,
    }
}

/// Scans (dry-run default) or reversibly archives `.upipelinecache` / `.ushaderprecache` files.
pub fn repair_ark_shader_cache(
    audit: &ArkHostAudit,
    apply: bool,
    is_running: bool,
) -> Result<String, String> {
    if apply && is_running {
        return Err("ArkAscended.exe is running — close the game before repairing shader caches.".into());
    }
    let Some(saved) = resolve_ark_saved_dir(&audit.config_dir, audit.game_root.as_deref()) else {
        return Ok("ARK_CACHE_REPAIR|files=0|applied=false|note=saved_dir_missing".to_string());
    };
    if let Ok(meta) = fs::symlink_metadata(&saved) {
        if meta.file_type().is_symlink() {
            return Err("Refusing to traverse symlinked Saved directory.".into());
        }
    }
    let mut found: Vec<(PathBuf, u64, bool)> = Vec::new();
    let mut saved_cache_files = 0usize;
    if let Ok(rd) = fs::read_dir(&saved) {
        for ent in rd.flatten() {
            if let Ok(ft) = ent.file_type() {
                if ft.is_symlink() || !ft.is_file() {
                    continue;
                }
                let p = ent.path();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                if ext == "upipelinecache" || ext == "ushaderprecache" {
                    let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    found.push((p, sz, false));
                }
            }
        }
    }
    let cache_dir = saved.join("Cache");
    let mut truncated = false;
    if let Ok(meta) = fs::symlink_metadata(&cache_dir) {
        if !meta.file_type().is_symlink() && meta.is_dir() {
            let mut stack: Vec<(PathBuf, usize)> = vec![(cache_dir.clone(), 0)];
            let mut seen_idx = 0usize;
            while let Some((cur_dir, depth)) = stack.pop() {
                if depth > 6 {
                    continue;
                }
                let Ok(rd) = fs::read_dir(&cur_dir) else { continue };
                for ent in rd.flatten() {
                    if seen_idx >= 4096 {
                        truncated = true;
                        stack.clear();
                        break;
                    }
                    let Ok(ft) = ent.file_type() else { continue };
                    if ft.is_symlink() {
                        continue;
                    }
                    let p = ent.path();
                    if ft.is_dir() {
                        stack.push((p, depth + 1));
                    } else if ft.is_file() {
                        seen_idx += 1;
                        let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                        found.push((p, sz, true));
                        saved_cache_files += 1;
                    }
                }
            }
        }
    }
    let total_mb: f64 = if found.is_empty() {
        0.0
    } else {
        found.iter().map(|(_, sz, _)| *sz as f64 / (1024.0 * 1024.0)).sum()
    };
    if !apply || found.is_empty() {
        return Ok(format!(
            "ARK_CACHE_REPAIR|dry_run={}|files={}|saved_cache_files={saved_cache_files}|total_mb={total_mb:.2}{}",
            !apply,
            found.len(),
            if truncated { "|truncated=true" } else { "" }
        ));
    }
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let pid = std::process::id();
    let mut bak_dir = PathBuf::new();
    let mut created = false;
    for suffix in 0u32..100 {
        let cand = if suffix == 0 {
            saved.join(format!("ArkBoost_CacheBackup_{ts}_{pid}"))
        } else {
            saved.join(format!("ArkBoost_CacheBackup_{ts}_{pid}_{suffix}"))
        };
        match fs::create_dir(&cand) {
            Ok(()) => {
                bak_dir = cand;
                created = true;
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("mkdir {}: {e}", cand.display())),
        }
    }
    if !created {
        return Err("could not allocate unique cache backup directory".to_string());
    }
    let sc_bak = bak_dir.join("SavedCache");
    let need_sc_bak = found.iter().any(|(_, _, in_sc)| *in_sc);
    if need_sc_bak && !sc_bak.is_dir() {
        if let Err(e) = fs::create_dir(&sc_bak) {
            let _ = fs::remove_dir(&bak_dir);
            return Err(format!("mkdir {}: {e}", sc_bak.display()));
        }
    }
    let mut moved_pairs: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(found.len());
    for (p, _, in_saved_cache) in found {
        let dst = if in_saved_cache {
            let rel = p.strip_prefix(&cache_dir).ok();
            let target = match rel {
                Some(r) => sc_bak.join(r),
                None => match p.file_name() {
                    Some(n) => sc_bak.join(n),
                    None => continue,
                },
            };
            if let Some(par) = target.parent() {
                if !par.is_dir() {
                    if let Err(e) = fs::create_dir_all(par) {
                        let mut rolled_back = 0usize;
                        for (orig, moved_dst) in moved_pairs.iter().rev() {
                            if fs::rename(moved_dst, orig).is_ok() {
                                rolled_back += 1;
                            }
                        }
                        if rolled_back == moved_pairs.len() {
                            let _ = fs::remove_dir(&sc_bak);
                            let _ = fs::remove_dir(&bak_dir);
                        }
                        return Err(format!(
                            "mkdir {}: {e} (rolled_back={rolled_back}/{}, backup={})",
                            par.display(),
                            moved_pairs.len(),
                            bak_dir.display()
                        ));
                    }
                }
            }
            target
        } else if let Some(name) = p.file_name() {
            bak_dir.join(name)
        } else {
            continue;
        };
        {
            if let Err(e) = fs::rename(&p, &dst) {
                let mut rolled_back = 0usize;
                for (orig, moved_dst) in moved_pairs.iter().rev() {
                    if fs::rename(moved_dst, orig).is_ok() {
                        rolled_back += 1;
                    }
                }
                let all_rb = rolled_back == moved_pairs.len();
                if all_rb {
                    let _ = fs::remove_dir(&sc_bak);
                    let _ = fs::remove_dir(&bak_dir);
                }
                return Err(format!(
                    "move {}: {e} (rolled_back={rolled_back}/{}, backup={})",
                    p.display(),
                    moved_pairs.len(),
                    bak_dir.display()
                ));
            }
            moved_pairs.push((p, dst));
        }
    }
    Ok(format!(
        "ARK_CACHE_REPAIR|dry_run=false|moved={}|saved_cache_files={saved_cache_files}|total_mb={total_mb:.2}|backup={}{}",
        moved_pairs.len(),
        bak_dir.display(),
        if truncated { "|truncated=true" } else { "" }
    ))
}

#[derive(Clone, Debug, Default)]
pub struct ArkLumenDenoiserVerify {
    pub ok: bool,
    pub energy_bounded: bool,
    pub zcbf_disoccl_ok: bool,
    pub gpu_ms: f64,
    pub note: String,
}

#[cfg(windows)]
const HLSL_CS_ARK_LUMEN_DENOISER_VERIFY: &str = r#"
struct LumenIn {
    float4 cur_hist_ao_alb; // x=cur, y=hist, z=ao, w=albedo
    float4 nrm_prevdot;     // x=dot(N,prevN), y=depthRel, z=folMask, w=tempW
};
RWStructuredBuffer<LumenIn> InData : register(u0);
RWStructuredBuffer<float4> OutData : register(u1);

[numthreads(16, 1, 1)]
void LumenVerifyCS(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    if (i >= 16) return;
    LumenIn v = InData[i];
    float cur = max(v.cur_hist_ao_alb.x, 0.0);
    float hist = max(v.cur_hist_ao_alb.y, 0.0);
    float ao = saturate(v.cur_hist_ao_alb.z);
    float alb = clamp(v.cur_hist_ao_alb.w, 0.0, 0.85);
    float cosAng = v.nrm_prevdot.x;
    float depRel = v.nrm_prevdot.y;
    float folMask = saturate(v.nrm_prevdot.z);
    float wMax = saturate(v.nrm_prevdot.w);

    // S^3 ZCBF normal-divergence disocclusion barrier + variance clamp
    float nrmGate = smoothstep(0.85, 0.93, cosAng);
    float depGate = saturate(1.0 - depRel * 10.0);
    float w = wMax * nrmGate * depGate;
    float hClamped = clamp(hist, cur * 0.5, cur * 2.0 + 0.05);
    float tOut = lerp(cur, hClamped, w);
    float effAo = lerp(ao, lerp(1.0, ao, 0.55), folMask);
    float multiBounce = effAo / max(1.0 - alb * (1.0 - effAo), 0.15);
    OutData[i] = float4(max(tOut * multiBounce, 0.0), effAo, w, multiBounce);
}
"#;

#[cfg(windows)]
fn verify_lumen_denoiser_sm5_on_device(
    dev: *mut std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
) -> ArkLumenDenoiserVerify {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::OnceLock;
    use std::time::Instant;
    let Some((_, _, compile)) = win_opt::load_dx_syms_pub() else {
        return ArkLumenDenoiserVerify {
            note: "d3dcompiler unavailable".to_string(),
            ..ArkLumenDenoiserVerify::default()
        };
    };
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LumenIn {
        cur_hist_ao_alb: [f32; 4],
        nrm_prevdot: [f32; 4],
    }
    #[repr(C)]
    struct BufDesc {
        byte_width: u32, usage: u32, bind_flags: u32, cpu_access_flags: u32, misc_flags: u32, stride: u32,
    }
    #[repr(C)]
    struct SubresData { p_sys_mem: *const c_void, sys_mem_pitch: u32, sys_mem_slice_pitch: u32 }
    #[repr(C)]
    struct UavDesc { format: u32, view_dimension: u32, first_element: u32, num_elements: u32, flags: u32 }
    #[repr(C)]
    struct MappedSubres { p_data: *mut c_void, row_pitch: u32, depth_pitch: u32 }

    // SAFETY: borrows caller-owned dev/ctx; creates, dispatches, reads back, unbinds & releases all COM objects.
    unsafe {
        type BlobPtr = unsafe extern "system" fn(*mut c_void) -> *const c_void;
        type BlobSz = unsafe extern "system" fn(*mut c_void) -> usize;
        type CrCs = unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> i32;
        type CrBuf = unsafe extern "system" fn(*mut c_void, *const BufDesc, *const SubresData, *mut *mut c_void) -> i32;
        type CrUav = unsafe extern "system" fn(*mut c_void, *mut c_void, *const UavDesc, *mut *mut c_void) -> i32;
        type SetUav = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32);
        type SetCs = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
        type Dispatch = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
        type CopyRes = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
        type MapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut MappedSubres) -> i32;
        type UnmapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);

        static LUMEN_DXBC: OnceLock<Option<Vec<u8>>> = OnceLock::new();
        let cached_dxbc = LUMEN_DXBC.get_or_init(|| {
            let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
            let hr_c = compile(
                HLSL_CS_ARK_LUMEN_DENOISER_VERIFY.as_ptr(),
                HLSL_CS_ARK_LUMEN_DENOISER_VERIFY.len(),
                c"ark_lumen_verify.hlsl".as_ptr().cast(),
                null(),
                null_mut(),
                c"LumenVerifyCS".as_ptr().cast(),
                c"cs_5_0".as_ptr().cast(),
                1 << 15,
                0,
                &mut blob,
                &mut err,
            );
            release_com(err);
            if hr_c < 0 || blob.is_null() {
                release_com(blob);
                return None;
            }
            let ptr = (com_vfn::<BlobPtr>(blob, 3))(blob) as *const u8;
            let sz = (com_vfn::<BlobSz>(blob, 4))(blob);
            let out = if !ptr.is_null() && sz > 0 {
                Some(std::slice::from_raw_parts(ptr, sz).to_vec())
            } else {
                None
            };
            release_com(blob);
            out
        });
        let Some(dxbc) = cached_dxbc.as_deref() else {
            return ArkLumenDenoiserVerify {
                gpu_ms: 0.0,
                note: "SM5.0 Lumen denoiser shader compile failed".to_string(),
                ..ArkLumenDenoiserVerify::default()
            };
        };

        let mut cs: *mut c_void = null_mut();
        let _ = (com_vfn::<CrCs>(dev, 18))(
            dev,
            dxbc.as_ptr().cast(),
            dxbc.len(),
            null_mut(),
            &mut cs,
        );

        let mut input = [LumenIn {
            cur_hist_ao_alb: [0.50, 0.70, 0.80, 0.60],
            nrm_prevdot: [1.0, 0.0, 0.0, 0.85],
        }; 16];
        for item in &mut input[8..16] {
            *item = LumenIn {
                cur_hist_ao_alb: [0.20, 2.50, 1.00, 0.50],
                nrm_prevdot: [0.0, 0.0, 0.0, 0.85],
            };
        }
        let bd_in = BufDesc { byte_width: 16 * 32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 32 };
        let bd_out = BufDesc { byte_width: 16 * 16, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
        let bd_st = BufDesc { byte_width: 16 * 16, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
        let ud = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 16, flags: 0 };
        let sd_in = SubresData { p_sys_mem: input.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };

        let (mut b_in, mut b_out, mut b_st) = (null_mut(), null_mut(), null_mut());
        let (mut u_in, mut u_out) = (null_mut(), null_mut());
        let ok_r = !cs.is_null()
            && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_in, &sd_in, &mut b_in) >= 0
            && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_out, null(), &mut b_out) >= 0
            && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_st, null(), &mut b_st) >= 0
            && (com_vfn::<CrUav>(dev, 8))(dev, b_in, &ud, &mut u_in) >= 0
            && (com_vfn::<CrUav>(dev, 8))(dev, b_out, &ud, &mut u_out) >= 0;

        let mut energy_bounded = false;
        let mut zcbf_disoccl_ok = false;
        let mut gpu_ms = 0.0f64;
        if ok_r {
            let tg0 = Instant::now();
            let uavs = [u_in, u_out];
            let cnts = [0u32; 2];
            (com_vfn::<SetCs>(ctx, 69))(ctx, cs, null(), 0);
            (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, uavs.as_ptr(), cnts.as_ptr());
            (com_vfn::<Dispatch>(ctx, 41))(ctx, 1, 1, 1);
            (com_vfn::<CopyRes>(ctx, 47))(ctx, b_st, b_out);
            let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
            if (com_vfn::<MapRes>(ctx, 14))(ctx, b_st, 0, 1, 0, &mut m) >= 0 {
                gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0;
                if !m.p_data.is_null() {
                    let res = std::slice::from_raw_parts(m.p_data as *const [f32; 4], 16);
                    let cont_ok = res[..8].iter().all(|v| v[0].is_finite() && v[0] > 0.45 && v[0] < 1.20 && v[2].is_finite() && v[2] > 0.50);
                    let disc_ok = res[8..].iter().all(|v| v[0].is_finite() && (v[0] - 0.20).abs() < 0.05 && v[2].abs() < 1e-4);
                    energy_bounded = cont_ok;
                    zcbf_disoccl_ok = disc_ok;
                }
                (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
            }
        }
        let null_uavs: [*mut c_void; 2] = [null_mut(), null_mut()];
        let zero_cnts = [0u32; 2];
        (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, null_uavs.as_ptr(), zero_cnts.as_ptr());
        (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
        release_com(u_out);
        release_com(u_in);
        release_com(b_st);
        release_com(b_out);
        release_com(b_in);
        release_com(cs);
        ArkLumenDenoiserVerify {
            ok: energy_bounded && zcbf_disoccl_ok,
            energy_bounded,
            zcbf_disoccl_ok,
            gpu_ms,
            note: if energy_bounded && zcbf_disoccl_ok {
                "SM5.0 HyperLumen 2.1 ZCBF disocclusion + multi-bounce verified".to_string()
            } else {
                format!(
                    "SM5.0 HyperLumen 2.1 verify FAILED (energy_bounded={energy_bounded}, zcbf_disoccl_ok={zcbf_disoccl_ok})"
                )
            },
        }
    }
}

/// Pure SM6 HLSL: `HyperLumen 2.1` Zonal-Harmonic + Bent-Normal + `S^3` ZCBF Temporal Denoiser CS.
pub const HYPER_LUMEN_ZONAL_DENOISER_USF: &str = r#"// ArkHyperPathMod v2.12.1 — HyperLumen 2.1 Zonal-Harmonic + S^3 ZCBF Temporal Denoiser (SM6)
// Combines bent-normal multi-bounce cavity boosting, 3x3 moment variance clamping,
// S^3 normal-divergence disocclusion barrier, and Hu4dZonalBounceProbe directional reuse.
#include "/Engine/Public/Platform.ush"
#include "/Plugin/ArkHyperPathMod/Private/HyperUnrealPath.ush"

#ifdef HU_UE_SHADER_PARAMS
    uint2 ViewSize;
    float TemporalWeightMax;
    float NormalBarrierCos;
    float MaxMultibounceAlbedo;
    float VarianceGamma;
    float FoliageAoStrength;
    float Pad0;
    Texture2D<float4> InIrradiance;
    Texture2D<float4> InHistory;
    Texture2D<float4> InNormalAo;         // xyz = current world normal, w = scalar AO
    Texture2D<float4> InPrevNormalDepth;  // xyz = previous world normal, w = linear view-space prev depth
    Texture2D<float4> InBentNormalAlbedo; // rgb = albedo, a = foliage mask [0..1]
    Texture2D<float2> InMotionPx;         // pixel motion vector (cur -> prev)
    Texture2D<float> InDepth;             // linear view-space depth (convert UE 5.5 Reverse-Z DeviceZ first)
    RWTexture2D<float4> OutDenoised;
#else
cbuffer HyperLumenDenoiserParams : register(b0) {
    uint2 ViewSize;
    float TemporalWeightMax;
    float NormalBarrierCos;
    float MaxMultibounceAlbedo;
    float VarianceGamma;
    float FoliageAoStrength;
    float Pad0;
};

Texture2D<float4> InIrradiance : register(t0);
Texture2D<float4> InHistory : register(t1);
Texture2D<float4> InNormalAo : register(t2);      // xyz = current world normal, w = scalar AO
Texture2D<float4> InPrevNormalDepth : register(t3); // xyz = previous world normal, w = linear view-space prev depth
Texture2D<float4> InBentNormalAlbedo : register(t4); // rgb = albedo, a = foliage mask [0..1]
Texture2D<float2> InMotionPx : register(t5);      // pixel motion vector (cur -> prev)
Texture2D<float> InDepth : register(t6);          // linear view-space depth (convert UE 5.5 Reverse-Z DeviceZ first)

RWTexture2D<float4> OutDenoised : register(u0);
#endif

float3 SafeNorm3(float3 v) {
    float len2 = dot(v, v);
    return (len2 > 1e-8) ? (v * rsqrt(len2)) : float3(0.0, 0.0, 1.0);
}

groupshared float3 gsIrr[10][10];
groupshared float3 gsNrm[10][10];

[numthreads(8, 8, 1)]
void HyperLumenZonalDenoiserCS(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    int2 maxCoord = max(int2(ViewSize) - int2(1, 1), int2(0, 0));
    int2 tileBase = int2(gid.xy * 8u) - int2(1, 1);
    uint tid = gtid.y * 8u + gtid.x;
    for (uint k = tid; k < 100u; k += 64u) {
        uint ly = k / 10u;
        uint lx = k - ly * 10u;
        int2 qp = clamp(tileBase + int2((int)lx, (int)ly), int2(0, 0), maxCoord);
        gsIrr[ly][lx] = max(InIrradiance.Load(int3(qp, 0)).rgb, 0.0);
        gsNrm[ly][lx] = SafeNorm3(InNormalAo.Load(int3(qp, 0)).xyz);
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= ViewSize.x || dtid.y >= ViewSize.y) {
        return;
    }

    int2 p = int2(dtid.xy);
    int2 lp = int2(gtid.xy) + int2(1, 1);

    float4 curNrmAo = InNormalAo.Load(int3(p, 0));
    float3 N = gsNrm[lp.y][lp.x];
    float4 albFol = InBentNormalAlbedo.Load(int3(p, 0));
    float3 albedo = clamp(albFol.rgb, 0.0, MaxMultibounceAlbedo);
    float folMask = saturate(albFol.a);

    // 3x3 neighborhood moments + Hu4dZonalBounceProbe from groupshared tile (zero redundant global loads)
    float3 m1 = float3(0.0, 0.0, 0.0);
    float3 m2 = float3(0.0, 0.0, 0.0);
    Hu4dZonalBounceProbe probe;
    probe.L0 = float3(0.0, 0.0, 0.0);
    probe.Up = float3(0.0, 0.0, 0.0);
    probe.Dn = float3(0.0, 0.0, 0.0);
    probe.GlomeDir = float3(0.0, 0.0, 0.0);
    probe.GlomeW = 0.0;

    float nwSum = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float3 c = gsIrr[lp.y + dy][lp.x + dx];
            float3 nq = gsNrm[lp.y + dy][lp.x + dx];
            float nw = pow(saturate(dot(N, nq)), 4.0);
            m1 += c * nw;
            m2 += (c * c) * nw;
            nwSum += nw;
            probe = HuInject4dZonalBounce(probe, nq, c, nw);
        }
    }

    float invN = rcp(max(nwSum, 1e-4));
    float3 mu = m1 * invN;
    float3 sigma = sqrt(max(m2 * invN - mu * mu, 0.0));
    float3 cMin = max(mu - VarianceGamma * sigma, 0.0);
    float3 cMax = mu + VarianceGamma * sigma;

    // Pre-compute bent-normal multi-bounce AO so history & current live in the same space (breaks AO^t -> 0)
    float rawAo = saturate(curNrmAo.w);
    float effAo = lerp(rawAo, lerp(1.0, rawAo, saturate(FoliageAoStrength)), folMask);
    float3 multiBounce = effAo / max(1.0 - albedo * (1.0 - effAo), 0.15);

    float3 curRad = gsIrr[lp.y][lp.x];
    float3 zonalRad = HuEval4dZonalBounce(probe, N);
    float3 blendedCur = lerp(curRad, zonalRad, 0.25) * multiBounce;
    float3 cMinAo = cMin * multiBounce;
    float3 cMaxAo = cMax * multiBounce;

    // 2x2 geometry-weighted bilinear motion-reprojected history + S^3 ZCBF normal-divergence barrier
    float2 mv = InMotionPx.Load(int3(p, 0));
    float2 prevF = float2(p) + mv;
    int2 prevBase = int2(floor(prevF));
    float2 fFrac = prevF - float2(prevBase);
    float3 hist = blendedCur;
    float histWeight = 0.0;
    if (prevF.x >= -0.5 && prevF.y >= -0.5 && prevF.x <= (float)maxCoord.x + 0.5 && prevF.y <= (float)maxCoord.y + 0.5) {
        float curDepth = InDepth.Load(int3(p, 0));
        float3 hAcc = float3(0.0, 0.0, 0.0);
        float wSum = 0.0;
        [unroll]
        for (int ty = 0; ty <= 1; ++ty) {
            float wy = (ty == 0) ? (1.0 - fFrac.y) : fFrac.y;
            [unroll]
            for (int tx = 0; tx <= 1; ++tx) {
                float wx = (tx == 0) ? (1.0 - fFrac.x) : fFrac.x;
                int2 qp = clamp(prevBase + int2(tx, ty), int2(0, 0), maxCoord);
                float4 prevND = InPrevNormalDepth.Load(int3(qp, 0));
                float3 prevN = SafeNorm3(prevND.xyz);
                float cosAng = dot(N, prevN);
                float depthRel = abs(curDepth - prevND.w) / max(curDepth, 1e-4);
                // Smooth ZCBF barrier collapses history on torch/flyer/cave disocclusions
                float nrmGate = smoothstep(NormalBarrierCos, min(NormalBarrierCos + 0.08, 0.999), cosAng);
                float depGate = saturate(1.0 - depthRel * 10.0);
                float gGate = nrmGate * depGate;
                float wt = (wx * wy) * gGate;
                hAcc += max(InHistory.Load(int3(qp, 0)).rgb, 0.0) * wt;
                wSum += wt;
            }
        }
        if (wSum > 1e-4) {
            hist = clamp(hAcc / wSum, cMinAo, cMaxAo);
            histWeight = TemporalWeightMax * saturate(wSum);
        }
    }

    float3 finalIrr = max(lerp(blendedCur, hist, histWeight), 0.0);

    OutDenoised[p] = float4(finalIrr, effAo);
}
"#;

/// Exports a zero-dependency UE 5.5 / ARK DevKit `HyperPath` plugin (`ArkHyperPathMod/`).
/// Intended strictly for single-player / private modded servers — zero BattlEye risk.
pub fn export_ark_devkit_hyperpath_plugin(out_dir: &Path) -> Result<(PathBuf, usize), String> {
    if let Ok(m) = fs::symlink_metadata(out_dir) {
        if m.file_type().is_symlink() {
            return Err(format!("refusing to export into symlinked directory: {}", out_dir.display()));
        }
    }
    let mod_root = out_dir.join("ArkHyperPathMod");
    if let Ok(m) = fs::symlink_metadata(&mod_root) {
        if m.file_type().is_symlink() {
            return Err(format!("refusing to export into symlinked plugin root: {}", mod_root.display()));
        }
    }
    let shaders_priv = mod_root.join("Shaders").join("Private");
    let src_pub = mod_root.join("Source").join("ArkHyperPathMod").join("Public");
    let src_priv = mod_root.join("Source").join("ArkHyperPathMod").join("Private");
    for d in [&shaders_priv, &src_pub, &src_priv] {
        fs::create_dir_all(d).map_err(|e| format!("mkdir {}: {e}", d.display()))?;
    }

    let uplugin = format!(
        r#"{{
  "FileVersion": 3,
  "Version": 6,
  "VersionName": "{ARK_BOOST_VERSION}",
  "FriendlyName": "ArkHyperPathMod",
  "Description": "Zero-dependency HyperPath (HyperLumen 2.1 + HyperOptiFlow 2.0 + HyperTSR 6.0) + HyperPhysics (Graph-Colored XPBD, PGA3D Motors, Morton-23 + BalTrit64) + HyperData (BC7/BC6H de-interleaver, entropy gate & Zen DDC) plugin for ARK: Survival Ascended DevKit (UE 5.5). Single-player & unofficial modded servers only.",
  "Category": "Rendering",
  "CreatedBy": "stackC / ArkBoost Project",
  "EnabledByDefault": true,
  "CanContainContent": false,
  "Modules": [
    {{
      "Name": "ArkHyperPathMod",
      "Type": "Runtime",
      "LoadingPhase": "PostConfigInit"
    }}
  ]
}}
"#
    );
    let pyr_usf = HYPER_UNREAL_OPTIFLOW_PYRAMID_USF
        .replace("/Plugin/HyperUnrealBoost/", "/Plugin/ArkHyperPathMod/")
        .replace("HyperUnrealBoost", "ArkHyperPathMod");
    let tsr6_usf = HYPER_UNREAL_TSR6_USF
        .replace("/Plugin/HyperUnrealBoost/", "/Plugin/ArkHyperPathMod/")
        .replace("HyperUnrealBoost", "ArkHyperPathMod");
    let view_ext_h = HYPER_UNREAL_VIEW_EXT_H
        .replace("HYPERUNREALBOOST_API", "ARKHYPERPATHMOD_API")
        .replace("HyperUnrealBoost", "ArkHyperPathMod");
    let view_ext_cpp = HYPER_UNREAL_VIEW_EXT_CPP
        .replace("/Plugin/HyperUnrealBoost/", "/Plugin/ArkHyperPathMod/")
        .replace("HyperUnrealBoost", "ArkHyperPathMod");
    let build_cs = r#"// ArkHyperPathMod — UE 5.5 / ARK DevKit ModuleRules
using System.IO;
using UnrealBuildTool;

public class ArkHyperPathMod : ModuleRules
{
    public ArkHyperPathMod(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        PrivateIncludePaths.Add(Path.Combine(GetModuleDirectory("Renderer"), "Private"));

        PublicDependencyModuleNames.AddRange(new string[]
        {
            "Core",
            "CoreUObject",
            "Engine",
            "RenderCore",
            "Renderer",
            "RHI",
            "Projects",
            "Chaos",
            "ChaosCore",
            "PhysicsCore",
            "ClothingSystemRuntimeCommon"
        });
    }
}
"#;
    let module_cpp = r#"// ArkHyperPathMod — Module Entry & Virtual Shader Directory Registration
#include "CoreMinimal.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "ShaderCore.h"

class FArkHyperPathModModule : public IModuleInterface
{
public:
    virtual void StartupModule() override
    {
        if (const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("ArkHyperPathMod")))
        {
            const FString ShaderDir = FPaths::Combine(Plugin->GetBaseDir(), TEXT("Shaders"));
            AddShaderSourceDirectoryMapping(TEXT("/Plugin/ArkHyperPathMod"), ShaderDir);
        }
    }

    virtual void ShutdownModule() override {}
};

IMPLEMENT_MODULE(FArkHyperPathModModule, ArkHyperPathMod)
"#;

    let eg = verify_hyperpath_egraph_cached();
    let readme = format!(
        "ArkHyperPathMod v{ARK_BOOST_VERSION} — ARK DevKit / UE 5.5 HyperPath + HyperPhysics + HyperData Plugin\r\n\
         ======================================================================================\r\n\
         STRICTLY for Single-Player / Unofficial ARK DevKit modding.\r\n\
         Do NOT copy into retail BattlEye-protected Official multiplayer installs.\r\n\r\n\
         Certified E-Graph HLSL Kernel Verification: {}/{} passed (avg FMA/cost savings {:.1}%)\r\n\r\n\
         Contents (17 files):\r\n\
           - ArkHyperPathMod.uplugin\r\n\
           - Shaders/Private/HyperUnrealPath.ush            (Analytic quadrics, Kulla-Conty, Glome GI, EWA + W1.58A8 SR)\r\n\
           - Shaders/Private/HyperUnrealOptiFlowPyramid.usf (3-level pyramidal + disentangled reflection flow CS)\r\n\
           - Shaders/Private/HyperUnrealTSR6.usf            (Demodulated HyperTSR 6.0 + 1-step IBP resolve CS)\r\n\
           - Shaders/Private/HyperLumenZonalDenoiser.usf    (HyperLumen 2.1 zonal + bent-normal + ZCBF denoiser CS)\r\n\
           - Shaders/Private/HyperXpbdColorCS.usf           (Cross-vendor SM5.0+ 4-pass XPBD + lambda + ZCBF CS)\r\n\
           - Shaders/Private/HyperSweFluidCS.usf            (Player-centered 2D SWE wave + wake heightfield CS)\r\n\
           - Shaders/Private/HyperFoliageClipmapCS.usf      (Curl-wind + dino-capsule foliage bend RG16F clipmap CS)\r\n\
           - Source/ArkHyperPathMod/ArkHyperPathMod.Build.cs\r\n\
           - Source/ArkHyperPathMod/Private/ArkHyperPathModModule.cpp\r\n\
           - Source/ArkHyperPathMod/Public/HyperUnrealViewExtension.h\r\n\
           - Source/ArkHyperPathMod/Private/HyperUnrealViewExtension.cpp\r\n\
           - Source/ArkHyperPathMod/Public/HyperXpbdPhysics.h\r\n\
           - Source/ArkHyperPathMod/Public/HyperPga3DMotor.h\r\n\
           - Source/ArkHyperPathMod/Public/HyperMorton23Broadphase.h\r\n\
           - Source/ArkHyperPathMod/Public/HyperDataPzr1.h  (BC7/BC6H de-interleaver, entropy gate & Zen DDC)\r\n\
           - README_DEVKIT_MOD.txt\r\n",
        eg.kernels_certified, eg.kernels_checked, eg.avg_saved_pct
    );

    let egraph_helpers = format!(
        "// E-Graph Certified ALU Helpers ({}/{} kernels, avg_saved={:.1}%)\r\n\
         #define ARK_EGRAPH_CERTIFIED 1\r\n\
         float ArkEgraphFmaBlend(float a, float b, float c) {{ return mad(a, b, c); }}\r\n\
         float ArkEgraphFactorLuma(float a, float b, float c) {{ return (a + b) * c; }}\r\n\
         float ArkEgraphZcbfSq(float x) {{ return x * x; }}\r\n",
        eg.kernels_certified, eg.kernels_checked, eg.avg_saved_pct
    );
    // Inject helpers ahead of shader entry points (immediately after #include lines).
    let pyr_usf = pyr_usf.replace(
        "#include \"/Plugin/ArkHyperPathMod/Private/HyperUnrealPath.ush\"",
        &format!("{egraph_helpers}#include \"/Plugin/ArkHyperPathMod/Private/HyperUnrealPath.ush\""),
    );
    let tsr6_usf = tsr6_usf.replace(
        "#include \"/Plugin/ArkHyperPathMod/Private/HyperUnrealPath.ush\"",
        &format!("{egraph_helpers}#include \"/Plugin/ArkHyperPathMod/Private/HyperUnrealPath.ush\""),
    );
    let lumen_usf = format!(
        "#define HU_UE_SHADER_PARAMS 1\r\n{}",
        HYPER_LUMEN_ZONAL_DENOISER_USF
            .replace(
                "float3 SafeNorm3(float3 v) {",
                &format!("{egraph_helpers}float3 SafeNorm3(float3 v) {{"),
            )
            .replace(
                "float3 cMin = max(mu - VarianceGamma * sigma, 0.0);",
                "float3 cMin = max(float3(ArkEgraphFmaBlend(-VarianceGamma, sigma.x, mu.x), ArkEgraphFmaBlend(-VarianceGamma, sigma.y, mu.y), ArkEgraphFmaBlend(-VarianceGamma, sigma.z, mu.z)), 0.0);",
            )
            .replace(
                "float3 cMax = mu + VarianceGamma * sigma;",
                "float3 cMax = float3(ArkEgraphFmaBlend(VarianceGamma, sigma.x, mu.x), ArkEgraphFmaBlend(VarianceGamma, sigma.y, mu.y), ArkEgraphFmaBlend(VarianceGamma, sigma.z, mu.z));",
            )
            .replace(
                "float depGate = saturate(1.0 - depthRel * 10.0);",
                "float depGate = saturate(ArkEgraphFmaBlend(-10.0, depthRel, 1.0));",
            )
    );

    let mut stbn_stream = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_stbn_export");
    let stbn_inc = crate::ue5_boost_stoch::generate_stbn_hlsl_include(&mut stbn_stream);
    let body_ush = HYPER_UNREAL_PATH_USH.replacen("#pragma once", "", 1);
    let hyper_path_ush = format!("#pragma once\r\n{stbn_inc}{body_ush}");

    let files: &[(PathBuf, &str)] = &[
        (mod_root.join("ArkHyperPathMod.uplugin"), uplugin.as_str()),
        (shaders_priv.join("HyperUnrealPath.ush"), hyper_path_ush.as_str()),
        (shaders_priv.join("HyperUnrealOptiFlowPyramid.usf"), pyr_usf.as_str()),
        (shaders_priv.join("HyperUnrealTSR6.usf"), tsr6_usf.as_str()),
        (shaders_priv.join("HyperLumenZonalDenoiser.usf"), lumen_usf.as_str()),
        (shaders_priv.join("HyperXpbdColorCS.usf"), HYPER_ARK_XPBD_COLOR_CS_USF),
        (shaders_priv.join("HyperSweFluidCS.usf"), HYPER_ARK_SWE_FLUID_CS_USF),
        (shaders_priv.join("HyperFoliageClipmapCS.usf"), HYPER_ARK_FOLIAGE_CLIPMAP_CS_USF),
        (mod_root.join("Source").join("ArkHyperPathMod").join("ArkHyperPathMod.Build.cs"), build_cs),
        (src_priv.join("ArkHyperPathModModule.cpp"), module_cpp),
        (src_pub.join("HyperUnrealViewExtension.h"), view_ext_h.as_str()),
        (src_priv.join("HyperUnrealViewExtension.cpp"), view_ext_cpp.as_str()),
        (src_pub.join("HyperXpbdPhysics.h"), HYPER_ARK_XPBD_PHYSICS_H),
        (src_pub.join("HyperPga3DMotor.h"), HYPER_ARK_PGA3D_MOTOR_H),
        (src_pub.join("HyperMorton23Broadphase.h"), HYPER_ARK_MORTON23_BROADPHASE_H),
        (src_pub.join("HyperDataPzr1.h"), HYPER_ARK_DATA_PZR1_H),
        (mod_root.join("README_DEVKIT_MOD.txt"), readme.as_str()),
    ];
    for (p, content) in files {
        fs::write(p, content).map_err(|e| format!("write {}: {e}", p.display()))?;
    }
    Ok((mod_root, files.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ark_boost_core::probe_ark_host;

    #[test]
    fn sm5_optiflow_s3_zcbf_verifies_on_host_gpu() {
        let a = probe_ark_host();
        let v = verify_ark_optiflow_sm5_d3d11(a.selected_gpu_idx, &a.gpu_name);
        if cfg!(windows) {
            assert!(v.ok, "SM5.0 Optical Flow failed: {:?}", v);
            assert!(v.hud_lock_ok);
            assert!(v.motion_ok);
        }
    }

    #[test]
    fn repair_ark_shader_cache_dry_run_and_reversible_move() {
        let dir = std::env::temp_dir().join(format!("ark_cache_rep_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let saved = dir.join("Saved");
        let cfg = saved.join("Config").join("Windows");
        fs::create_dir_all(&cfg).expect("mkdir");
        fs::create_dir_all(saved.join("Cache")).expect("mkdir cache");
        fs::write(saved.join("ArkAscended.upipelinecache"), vec![1u8; 4096]).expect("pso");
        fs::write(saved.join("Cache").join("stale.bin"), vec![2u8; 4096]).expect("stale");
        let a = ArkHostAudit { config_dir: cfg, ..ArkHostAudit::default() };
        let dry = repair_ark_shader_cache(&a, false, false).expect("dry");
        assert!(dry.contains("dry_run=true") && dry.contains("files=2") && dry.contains("saved_cache_files=1"));
        assert!(saved.join("ArkAscended.upipelinecache").is_file());
        assert!(saved.join("Cache").join("stale.bin").is_file());
        let blocked = repair_ark_shader_cache(&a, true, true);
        assert!(blocked.is_err());
        let real = repair_ark_shader_cache(&a, true, false).expect("apply");
        assert!(real.contains("moved=2") && real.contains("saved_cache_files=1"));
        assert!(!saved.join("ArkAscended.upipelinecache").is_file());
        assert!(!saved.join("Cache").join("stale.bin").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn combined_shared_device_preflight_all_passes() {
        let a = probe_ark_host();
        let rep = run_ark_preflight_all(&a);
        assert!(rep.all_ok, "preflight-all failed:\n{}", rep.summary);
        assert!(rep.summary.contains("PREFLIGHT_ALL|all_ok=true"));
        assert!(rep.summary.contains("EGraph   : kernels=4/4 | certified=true"));
        #[cfg(windows)]
        assert!(rep.summary.contains("LumenCS") && rep.summary.contains("zcbf_disoccl=true"));
    }

    #[test]
    fn export_ark_devkit_hyperpath_plugin_writes_all_15_compile_ready_files() {
        let dir = std::env::temp_dir().join(format!("ark_devkit_exp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let (root, count) = export_ark_devkit_hyperpath_plugin(&dir).expect("export");
        assert_eq!(count, 17);
        assert!(root.join("ArkHyperPathMod.uplugin").is_file());
        assert!(root.join("Shaders/Private/HyperUnrealPath.ush").is_file());
        let pyr_p = root.join("Shaders/Private/HyperUnrealOptiFlowPyramid.usf");
        let tsr_p = root.join("Shaders/Private/HyperUnrealTSR6.usf");
        let lum_p = root.join("Shaders/Private/HyperLumenZonalDenoiser.usf");
        for usf_p in [&pyr_p, &tsr_p, &lum_p] {
            let utxt = fs::read_to_string(usf_p).expect("read usf");
            assert!(utxt.contains("ArkEgraphFmaBlend"), "missing ArkEgraphFmaBlend in {}", usf_p.display());
            assert!(utxt.contains("E-Graph Certified"), "missing E-Graph Certified in {}", usf_p.display());
        }
        assert!(pyr_p.is_file());
        assert!(tsr_p.is_file());
        assert!(lum_p.is_file());
        let lum_txt = fs::read_to_string(&lum_p).expect("read lumen denoiser");
        assert!(lum_txt.contains("HyperLumenZonalDenoiserCS") && lum_txt.contains("HuInject4dZonalBounce"));
        assert!(root.join("Shaders/Private/HyperXpbdColorCS.usf").is_file());
        assert!(root.join("Source/ArkHyperPathMod/ArkHyperPathMod.Build.cs").is_file());
        let mod_p = root.join("Source/ArkHyperPathMod/Private/ArkHyperPathModModule.cpp");
        assert!(mod_p.is_file());
        let ve_h_p = root.join("Source/ArkHyperPathMod/Public/HyperUnrealViewExtension.h");
        let ve_c_p = root.join("Source/ArkHyperPathMod/Private/HyperUnrealViewExtension.cpp");
        assert!(ve_h_p.is_file());
        assert!(ve_c_p.is_file());
        assert!(root.join("Source/ArkHyperPathMod/Public/HyperXpbdPhysics.h").is_file());
        assert!(root.join("Source/ArkHyperPathMod/Public/HyperPga3DMotor.h").is_file());
        assert!(root.join("Source/ArkHyperPathMod/Public/HyperMorton23Broadphase.h").is_file());
        assert!(root.join("Source/ArkHyperPathMod/Public/HyperDataPzr1.h").is_file());
        assert!(root.join("README_DEVKIT_MOD.txt").is_file());

        for p in [&pyr_p, &tsr_p, &ve_h_p, &ve_c_p] {
            let txt = fs::read_to_string(p).expect("read exported file");
            assert!(!txt.contains("HyperUnrealBoost"), "remnant in {}", p.display());
            assert!(!txt.contains("HYPERUNREALBOOST_API"), "API remnant in {}", p.display());
        }
        let ve_h = fs::read_to_string(&ve_h_p).expect("read ve_h");
        assert!(ve_h.contains("#include \"HyperUnrealViewExtension.generated.h\""));
        assert!(ve_h.contains("ARKHYPERPATHMOD_API"));
        let ve_c = fs::read_to_string(&ve_c_p).expect("read ve_c");
        assert!(ve_c.contains("#include \"HyperUnrealViewExtension.h\""));
        assert!(ve_c.contains("/Plugin/ArkHyperPathMod/Private/HyperUnrealOptiFlowPyramid.usf"));
        assert!(ve_c.contains("/Plugin/ArkHyperPathMod/Private/HyperUnrealTSR6.usf"));
        let mod_cpp = fs::read_to_string(&mod_p).expect("read mod_cpp");
        assert!(mod_cpp.contains("AddShaderSourceDirectoryMapping(TEXT(\"/Plugin/ArkHyperPathMod\")"));
        let _ = fs::remove_dir_all(&dir);
    }
}
