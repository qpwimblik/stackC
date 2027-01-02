//! WukongBoost v3.5.0 — Unified D3D11 Roofline Wrapper (Sustained Thermal Throttle), 15-Signal
//! Doctor, Guarded Reversible PSO Cache Repair, Profile Diff (3D Pareto HV), Shared-Device SM5.0
//! OptiFlow + `S^3` ZCBF (NaN-Free) + HyperLumen 2.1 + Physics + E-Graph Preflight, Multi-GPU Matrix,
//! Isolated App-Only NVIDIA NVAPI DRS, and Opt-In UE 5.0/5.1 `WukongHyperPathMod` DevKit Exporter.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`,
//! `OnceLock`-cached System32 DLL handles + `// SAFETY:` invariants.
//! `fan_out = 6`: `crate::deep_entropy_stream`, `crate::hyper_unreal_path`,
//! `crate::ue5_boost_stoch`, `crate::wukong_boost_core`, `crate::wukong_boost_ini`, `crate::wukong_boost_phys`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::hyper_unreal_path::{
    verify_hyperpath_egraph_kernels, HYPER_UNREAL_OPTIFLOW_PYRAMID_USF, HYPER_UNREAL_PATH_USH,
    HYPER_UNREAL_TSR6_USF, HYPER_UNREAL_VIEW_EXT_CPP, HYPER_UNREAL_VIEW_EXT_H,
};
pub use crate::wukong_boost_core::{
    read_defender_exclusions_status, save_wb_roofline_cache, save_wb_roofline_cache_with_throttle,
};
use crate::wukong_boost_core::{
    classify_wb_roofline, is_virtual_display_adapter, run_d3d11_gpu_microbench, WbRooflineClass,
    WukongBoostPlan, WukongHostAudit, WUKONG_BOOST_VERSION,
};
pub use crate::wukong_boost_ini::{
    apply_wukong_boost_to_dir, audit_wukong_boost_drift, classify_wb_cvar_mutability,
    format_wukong_live_console_presets, guard_wukong_boost_config, preview_wukong_ini_diff,
    restore_wukong_configs, WbCvarMut,
};
pub use crate::wukong_boost_phys::{
    run_wukong_physics_preflight, verify_wb_baltrit_sleep_and_tube_contact,
    verify_wb_cuda_xpbd_probe, verify_wb_morton23_broadphase_recall,
    verify_wb_pga3d_gyro_and_sclerp, verify_wb_pga3d_motor_chain,
    verify_wb_plucker_parry_and_simd8, verify_wb_sparse_multigrid_and_fiber,
    verify_wb_swept_ccd_and_clock, WbPhysicsPreflightReport,
};
use crate::wukong_boost_phys::{
    HYPER_WUKONG_BALTRIT_SLEEP_H, HYPER_WUKONG_FOLIAGE_CLIPMAP_CS_USF,
    HYPER_WUKONG_HAIR_GROOM_CS_USF, HYPER_WUKONG_MORTON23_BROADPHASE_H,
    HYPER_WUKONG_PGA3D_MOTOR_H, HYPER_WUKONG_PLUCKER_PARRY_H, HYPER_WUKONG_SNOW_DEFORM_CS_USF,
    HYPER_WUKONG_SPARSE_SMOKE_CS_USF, HYPER_WUKONG_SWEPT_CCD_H, HYPER_WUKONG_SWE_FLUID_CS_USF,
    HYPER_WUKONG_XPBD_COLOR_CS_USF, HYPER_WUKONG_XPBD_PHYSICS_H,
};

#[derive(Clone, Debug, Default)]
pub struct WbRooflineBench {
    pub adapter_index: u32,
    pub adapter_name: String,
    pub tflops_median: f32,
    pub bw_gbs_median: f32,
    pub throttle_ratio: Option<f32>,
    pub roofline_class: WbRooflineClass,
    pub elapsed_ms: f64,
    pub ok: bool,
    pub cache_path: String,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct WbLumenDenoiserVerify {
    pub ok: bool,
    pub energy_bounded: bool,
    pub zcbf_disoccl_ok: bool,
    pub gpu_ms: f64,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct WbCombinedPreflightReport {
    pub optiflow: WbLiveClarityVerify,
    pub lumen: WbLumenDenoiserVerify,
    pub physics: WbPhysicsPreflightReport,
    pub egraph_checked: usize,
    pub egraph_certified: usize,
    pub egraph_saved_pct: f32,
    pub egraph_ok: bool,
    pub used_secondary_ok: bool,
    pub all_ok: bool,
    pub summary: String,
}

#[derive(Clone, Debug, Default)]
pub struct WbMultigpuPreflightReport {
    pub adapters_tested: usize,
    pub dual_gpu_ready: bool,
    pub nvof_dll_present: bool,
    pub all_ok: bool,
    pub summary: String,
}

pub const HLSL_CS_WB_LUMEN_DENOISER_VERIFY: &str = r#"
struct LumenIn { float4 cur_hist_ao_alb; float4 nrm_prevdot; };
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
    float nrmGate = smoothstep(0.85, 0.93, v.nrm_prevdot.x);
    float depGate = saturate(1.0 - v.nrm_prevdot.y * 10.0);
    float w = saturate(v.nrm_prevdot.w) * nrmGate * depGate;
    float hClamped = clamp(hist, cur * 0.5, cur * 2.0 + 0.05);
    float tOut = lerp(cur, hClamped, w);
    float effAo = lerp(ao, lerp(1.0, ao, 0.55), saturate(v.nrm_prevdot.z));
    float multiBounce = effAo / max(1.0 - alb * (1.0 - effAo), 0.15);
    OutData[i] = float4(max(tOut * multiBounce, 0.0), effAo, w, multiBounce);
}
"#;

pub const HYPER_WUKONG_LUMEN_ZONAL_DENOISER_USF: &str = r#"// WukongHyperPathMod v3.6.0 — HyperLumen 2.1 Zonal-Harmonic + S^3 ZCBF Temporal Denoiser (UE 5.0/5.1)
#include "/Engine/Public/Platform.ush"
#include "/Plugin/WukongHyperPathMod/Private/HyperUnrealPath.ush"

Texture2D<float4> gLumenCurr;     // rgb=curr irradiance, a=ao
Texture2D<float4> gLumenHist;     // rgb=prev irradiance, a=hist_weight
Texture2D<float4> gLumenAlbedo;   // rgb=albedo, a=disocclusion
RWTexture2D<float4> gLumenOut;
int2 gDims;
float gMaxHistWeight;
float gGamma;

[numthreads(8, 8, 1)]
void HyperWukongLumenZonalDenoiseCS(uint3 DTid : SV_DispatchThreadID) {
    if ((int)DTid.x >= gDims.x || (int)DTid.y >= gDims.y) return;
    int2 p = int2(DTid.xy);
    int2 lim = max(gDims - int2(1, 1), int2(0, 0));
    float4 curData = gLumenCurr.Load(int3(p, 0));
    float3 cur = clamp(curData.rgb, 0.0, 65504.0);
    float ao = saturate(curData.a);
    float3 nbMin = cur;
    float3 nbMax = cur;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float3 s = clamp(gLumenCurr.Load(int3(clamp(p + int2(dx, dy), int2(0, 0), lim), 0)).rgb, 0.0, 65504.0);
            nbMin = min(nbMin, s);
            nbMax = max(nbMax, s);
        }
    }
    float3 hist = clamp(gLumenHist.Load(int3(p, 0)).rgb, nbMin, nbMax);
    float4 albDis = gLumenAlbedo.Load(int3(p, 0));
    float3 alb = saturate(albDis.rgb);
    float disocc = saturate(albDis.a);
    float sim = dot(HuPathLiftS3(cur), HuPathLiftS3(hist));
    float zcbf = rcp(1.0 + max(gGamma, 0.0) * (1.0 - saturate(sim)));
    float w = clamp(gMaxHistWeight * (1.0 - disocc) * zcbf, 0.0, 0.92);
    float3 merged = lerp(cur, hist, w);
    float effAo = lerp(ao, lerp(1.0, ao, 0.55), disocc);
    float3 multiBounce = effAo / max(float3(1.0, 1.0, 1.0) - alb * (1.0 - effAo), float3(0.15, 0.15, 0.15));
    gLumenOut[p] = float4(max(merged * multiBounce, 0.0), effAo);
}
"#;

pub const HYPER_WUKONG_DATA_PZR1_H: &str = r#"// WukongHyperPathMod v3.1.0 — BC7/BC6H Plane De-Interleaver & 3-Probe Entropy Gate (UE 5.0/5.1)
#pragma once
#include "CoreMinimal.h"
FORCEINLINE float WbShannonEntropy(const uint8* Data, int32 Len) {
    if (!Data || Len <= 0) return 0.0f;
    uint32 Hist[256] = {0};
    for (int32 i = 0; i < Len; ++i) { Hist[Data[i]]++; }
    float H = 0.0f; const float Inv = 1.0f / float(Len);
    for (int32 b = 0; b < 256; ++b) { if (Hist[b]) { const float P = float(Hist[b]) * Inv; H -= P * FMath::Log2(P); } }
    return H;
}
"#;

#[derive(Clone, Debug, Default)]
pub struct WbLiveClarityVerify {
    pub executed: bool,
    pub skipped_low_tflop: bool,
    pub compile_ms: f64,
    pub ok: bool,
    pub note: String,
}

/// Cross-vendor SM5.0 HLSL: unit 4D `S^3` stereographic color lift + SFB-J ZCBF barrier +
/// linear-light micro-clarity + static-HUD lock (zero DLL injection).
pub const HLSL_CS_WB_S3_CLARITY: &str = r#"
RWStructuredBuffer<float4> gCurr : register(u0);
RWStructuredBuffer<float4> gPrev : register(u1);
RWStructuredBuffer<float4> gOut  : register(u2);
cbuffer Params : register(b0) { uint gW; uint gH; float gClarity; float gGamma; };
float WbLuma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float4 WbLiftS3(float3 c) { float3 cc = clamp(c, 0.0, 65504.0); float s = dot(cc, cc); float inv = rcp(s + 1.0); return float4(2.0 * cc * inv, (s - 1.0) * inv); }
groupshared float3 gsTile[10][10];
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    if (gW == 0u || gH == 0u) return;
    int2 base = int2(gid.xy) * 8 - 1;
    for (uint i = gidx; i < 100u; i += 64u) {
        uint ly = i / 10u;
        uint lx = i - ly * 10u;
        int2 sp = clamp(base + int2(lx, ly), int2(0, 0), int2((int)gW - 1, (int)gH - 1));
        gsTile[ly][lx] = clamp(gCurr[(uint)sp.y * gW + (uint)sp.x].rgb, 0.0, 65504.0);
    }
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= gW || dtid.y >= gH) return;
    uint idx = dtid.y * gW + dtid.x;
    uint tx = gtid.x + 1u;
    uint ty = gtid.y + 1u;
    float3 c = gsTile[ty][tx];
    float3 p = clamp(gPrev[idx].rgb, 0.0, 65504.0);
    float3 diff = abs(c - p);
    if (diff.r + diff.g + diff.b < 0.002) { gOut[idx] = float4(c, 1.0); return; }
    float3 nL = gsTile[ty][tx - 1u];
    float3 nR = gsTile[ty][tx + 1u];
    float3 nU = gsTile[ty - 1u][tx];
    float3 nD = gsTile[ty + 1u][tx];
    float3 avg = 0.25 * (nL + nR + nU + nD);
    float3 min4 = min(min(min(nL, nR), min(nU, nD)), c);
    float3 max4 = max(max(max(nL, nR), max(nU, nD)), c);
    float sim = dot(WbLiftS3(c), WbLiftS3(p));
    float yC = clamp(WbLuma(c), 1e-4, 65504.0);
    float yP = clamp(WbLuma(p), 1e-4, 65504.0);
    float span = max(WbLuma(max4) - WbLuma(min4), 0.02);
    float dY = (yC - yP) / span;
    float zcbf = rcp(1.0 + gGamma * dY * dY);
    float tGate = lerp(0.18, 0.82, smoothstep(0.80, 0.95, sim));
    float3 merged = lerp(c, p, tGate * zcbf);
    float yM = clamp(WbLuma(merged), 1e-4, 1e6);
    float yA = clamp(WbLuma(avg), 1e-4, 1e6);
    float yOut = sqrt(max(yM * yM + (yM * yM - yA * yA) * gClarity, 0.0));
    gOut[idx] = float4(clamp(merged * clamp(yOut / yM, 0.72, 1.38), min4, max4), 1.0);
}
"#;

pub fn wb_median3(a: f32, b: f32, c: f32) -> f32 {
    let mut v = [a, b, c];
    v.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    v[1]
}

#[cfg(windows)]
mod win_opt {
    use super::{
        WbLiveClarityVerify, WbLumenDenoiserVerify, WbRooflineBench,
        HLSL_CS_WB_LUMEN_DENOISER_VERIFY, HLSL_CS_WB_S3_CLARITY,
    };
    use crate::wukong_boost_core::{
        classify_wb_roofline, run_d3d11_gpu_microbench, save_wb_roofline_cache, GpuVendor,
        WukongBoostPlan, WukongHostAudit,
    };
    use crate::wukong_boost_phys::{com_vfn, release_com};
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
    struct S3Params { w: u32, h: u32, clarity: f32, gamma: f32 }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    pub(super) fn load_sys32_strict(dll: &std::ffi::CStr) -> isize {
        crate::wukong_boost_core::load_system_dll_a(dll.to_bytes_with_nul())
    }

    fn load_dx_syms() -> Option<(
        crate::wukong_boost_core::FnCreateDxgiFactory1,
        crate::wukong_boost_core::FnD3d11CreateDevice,
        crate::wukong_boost_core::FnD3dCompile,
    )> {
        crate::wukong_boost_core::load_dx_syms()
    }

    pub fn run_d3d11_roofline_bench(adapter_idx: u32) -> WbRooflineBench {
        let r = run_d3d11_gpu_microbench(adapter_idx);
        let cls = classify_wb_roofline(r.sustained_tflops, r.sustained_bw_gbs);
        let cache_path = if r.ok {
            save_wb_roofline_cache(&r.adapter_name, r.sustained_tflops, r.sustained_bw_gbs)
                .map(|p| p.display().to_string()).unwrap_or_default()
        } else { String::new() };
        WbRooflineBench {
            adapter_index: r.adapter_index, adapter_name: r.adapter_name,
            tflops_median: r.sustained_tflops, bw_gbs_median: r.sustained_bw_gbs,
            throttle_ratio: None,
            roofline_class: cls, elapsed_ms: r.elapsed_ms, ok: r.ok, cache_path, note: r.note,
        }
    }

    pub fn run_d3d11_roofline_sustained(adapter_idx: u32) -> WbRooflineBench {
        let cold = run_d3d11_gpu_microbench(adapter_idx);
        let warm = run_d3d11_gpu_microbench(adapter_idx);
        let best = if warm.ok { &warm } else { &cold };
        let throttle = if cold.ok && warm.ok && cold.sustained_tflops > 0.1 {
            Some((warm.sustained_tflops / cold.sustained_tflops).clamp(0.25, 1.15))
        } else {
            None
        };
        let cls = classify_wb_roofline(best.sustained_tflops, best.sustained_bw_gbs);
        let cache_path = if best.ok {
            crate::wukong_boost_core::save_wb_roofline_cache_with_throttle(
                &best.adapter_name, best.sustained_tflops, best.sustained_bw_gbs, throttle,
            ).map(|p| p.display().to_string()).unwrap_or_default()
        } else { String::new() };
        WbRooflineBench {
            adapter_index: best.adapter_index, adapter_name: best.adapter_name.clone(),
            tflops_median: best.sustained_tflops, bw_gbs_median: best.sustained_bw_gbs,
            throttle_ratio: throttle, roofline_class: cls,
            elapsed_ms: cold.elapsed_ms + warm.elapsed_ms, ok: best.ok, cache_path,
            note: format!("Sustained cold+warm ({})", best.note),
        }
    }

    /// Shared-device SM5.0 `S^3` ZCBF clarity dispatch with `OnceLock` DXBC bytecode cache.
    unsafe fn verify_wb_s3_clarity_on_device(
        dev: *mut c_void,
        ctx: *mut c_void,
        adapter_name: &str,
        plan: &WukongBoostPlan,
    ) -> WbLiveClarityVerify {
        if plan.zero_gpu_companion {
            return WbLiveClarityVerify {
                executed: false, skipped_low_tflop: true, compile_ms: 0.0, ok: true,
                note: "0.0 ms GPU-free mode on Tier 0/1 (100% GPU reserved for Wukong)".to_string(),
            };
        }
        let t0 = Instant::now();
        let Some((_, _, compile)) = load_dx_syms() else {
            return WbLiveClarityVerify { ok: false, note: "d3dcompiler unavailable".to_string(), ..Default::default() };
        };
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

        static S3_DXBC: OnceLock<Option<Vec<u8>>> = OnceLock::new();
        let cached = S3_DXBC.get_or_init(|| {
            let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
            let hr_c = compile(
                HLSL_CS_WB_S3_CLARITY.as_ptr(), HLSL_CS_WB_S3_CLARITY.len(),
                c"wb_s3.hlsl".as_ptr().cast(), null(), null_mut(),
                c"main".as_ptr().cast(), c"cs_5_0".as_ptr().cast(), 1 << 15, 0, &mut blob, &mut err,
            );
            release_com(err);
            if hr_c < 0 || blob.is_null() { release_com(blob); return None; }
            let ptr = (com_vfn::<BlobPtr>(blob, 3))(blob) as *const u8;
            let sz = (com_vfn::<BlobSz>(blob, 4))(blob);
            let out = if !ptr.is_null() && sz > 0 { Some(std::slice::from_raw_parts(ptr, sz).to_vec()) } else { None };
            release_com(blob);
            out
        });
        let Some(dxbc) = cached.as_deref() else {
            return WbLiveClarityVerify { ok: false, compile_ms: t0.elapsed().as_secs_f64() * 1000.0, note: "SM5.0 compile failed".to_string(), ..Default::default() };
        };
        let mut cs: *mut c_void = null_mut();
        let _ = (com_vfn::<CrCs>(dev, 18))(dev, dxbc.as_ptr().cast(), dxbc.len(), null_mut(), &mut cs);

        const N: usize = 64 * 64;
        let curr: Vec<[f32; 4]> = (0..N)
            .map(|i| { let x = i % 64; let y = i / 64; if (x + y) % 2 == 0 { [0.5, 0.4, 0.3, 1.0] } else { [0.35, 0.28, 0.22, 1.0] } })
            .collect();
        let prev = vec![[0.4f32, 0.35, 0.28, 1.0]; N];
        let params = S3Params { w: 64, h: 64, clarity: 0.25, gamma: 2.5 };
        let bd_u = BufDesc { byte_width: (N * 16) as u32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
        let bd_st = BufDesc { byte_width: (N * 16) as u32, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
        let bd_cb = BufDesc { byte_width: 16, usage: 0, bind_flags: 0x04, cpu_access_flags: 0, misc_flags: 0, stride: 0 };
        let ud = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: N as u32, flags: 0 };
        let sd_c = SubresData { p_sys_mem: curr.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
        let sd_p = SubresData { p_sys_mem: prev.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
        let sd_cb = SubresData { p_sys_mem: (&params as *const S3Params).cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };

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

        let (mut exec_ok, mut sample) = (false, [0.0f32; 4]);
        if ok_r {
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
                    sample = px[0];
                    let odd = px[1];
                    let mid = px[N / 2];
                    let all_finite = px.iter().all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite());
                    let ok_px = |v: [f32; 4]| v[0] > 0.0 && v[1] > 0.0 && v[2] > 0.0 && (v[0] - 0.5).abs() > 1e-4;
                    let odd_ok = odd[0] > 0.35 + 1e-4 && odd[0] < 0.40 - 1e-4;
                    exec_ok = all_finite && ok_px(sample) && ok_px(mid) && odd_ok;
                }
                (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
            }
        }
        let null_uavs: [*mut c_void; 3] = [null_mut(); 3];
        let zero_cnts = [0u32; 3];
        let null_cb: [*mut c_void; 1] = [null_mut()];
        (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, null_uavs.as_ptr(), zero_cnts.as_ptr());
        (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, null_cb.as_ptr());
        (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
        release_com(u_o); release_com(u_p); release_com(u_c);
        release_com(b_cb); release_com(b_st); release_com(b_o); release_com(b_p); release_com(b_c);
        release_com(cs);
        WbLiveClarityVerify {
            executed: exec_ok, skipped_low_tflop: false, compile_ms: t0.elapsed().as_secs_f64() * 1000.0, ok: exec_ok,
            note: if exec_ok {
                format!("GPU SM5.0 S^3 ZCBF dispatched & verified on {adapter_name} (rgb={:.3},{:.3},{:.3})", sample[0], sample[1], sample[2])
            } else { "SM5.0 GPU dispatch/readback failed".to_string() },
        }
    }

    /// Shared-device SM5.0 HyperLumen 2.1 ZCBF disocclusion + multi-bounce cavity verification.
    unsafe fn verify_wb_lumen_denoiser_sm5_on_device(dev: *mut c_void, ctx: *mut c_void) -> WbLumenDenoiserVerify {
        let Some((_, _, compile)) = load_dx_syms() else {
            return WbLumenDenoiserVerify { note: "d3dcompiler unavailable".to_string(), ..Default::default() };
        };
        #[repr(C)] #[derive(Clone, Copy)]
        struct LumenIn { cur_hist_ao_alb: [f32; 4], nrm_prevdot: [f32; 4] }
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
        let cached = LUMEN_DXBC.get_or_init(|| {
            let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
            let hr_c = compile(
                HLSL_CS_WB_LUMEN_DENOISER_VERIFY.as_ptr(), HLSL_CS_WB_LUMEN_DENOISER_VERIFY.len(),
                c"wb_lumen_verify.hlsl".as_ptr().cast(), null(), null_mut(),
                c"LumenVerifyCS".as_ptr().cast(), c"cs_5_0".as_ptr().cast(), 1 << 15, 0, &mut blob, &mut err,
            );
            release_com(err);
            if hr_c < 0 || blob.is_null() { release_com(blob); return None; }
            let ptr = (com_vfn::<BlobPtr>(blob, 3))(blob) as *const u8;
            let sz = (com_vfn::<BlobSz>(blob, 4))(blob);
            let out = if !ptr.is_null() && sz > 0 { Some(std::slice::from_raw_parts(ptr, sz).to_vec()) } else { None };
            release_com(blob);
            out
        });
        let Some(dxbc) = cached.as_deref() else {
            return WbLumenDenoiserVerify { note: "SM5.0 HyperLumen compile failed".to_string(), ..Default::default() };
        };
        let mut cs: *mut c_void = null_mut();
        let _ = (com_vfn::<CrCs>(dev, 18))(dev, dxbc.as_ptr().cast(), dxbc.len(), null_mut(), &mut cs);
        let mut input = [LumenIn { cur_hist_ao_alb: [0.50, 0.70, 0.80, 0.60], nrm_prevdot: [1.0, 0.0, 0.0, 0.85] }; 16];
        for item in &mut input[8..16] {
            *item = LumenIn { cur_hist_ao_alb: [0.20, 2.50, 1.00, 0.50], nrm_prevdot: [0.0, 0.0, 0.0, 0.85] };
        }
        let bd_in = BufDesc { byte_width: 16 * 32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 32 };
        let bd_out = BufDesc { byte_width: 16 * 16, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
        let bd_st = BufDesc { byte_width: 16 * 16, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
        let ud = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 16, flags: 0 };
        let sd_in = SubresData { p_sys_mem: input.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
        let (mut b_in, mut b_out, mut b_st, mut u_in, mut u_out) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
        let ok_r = !cs.is_null()
            && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_in, &sd_in, &mut b_in) >= 0
            && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_out, null(), &mut b_out) >= 0
            && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_st, null(), &mut b_st) >= 0
            && (com_vfn::<CrUav>(dev, 8))(dev, b_in, &ud, &mut u_in) >= 0
            && (com_vfn::<CrUav>(dev, 8))(dev, b_out, &ud, &mut u_out) >= 0;
        let (mut energy_bounded, mut zcbf_disoccl_ok, mut gpu_ms) = (false, false, 0.0f64);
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
                if !m.p_data.is_null() {
                    gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0;
                    let res = std::slice::from_raw_parts(m.p_data as *const [f32; 4], 16);
                    energy_bounded = res[..8].iter().all(|v| v[0].is_finite() && v[0] > 0.45 && v[0] < 1.20 && v[2] > 0.50);
                    zcbf_disoccl_ok = res[8..].iter().all(|v| v[0].is_finite() && (v[0] - 0.20).abs() < 0.05 && v[2].abs() < 1e-4);
                }
                (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
            }
        }
        let null_uavs: [*mut c_void; 2] = [null_mut(); 2];
        let zero_cnts = [0u32; 2];
        (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, null_uavs.as_ptr(), zero_cnts.as_ptr());
        (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
        release_com(u_out); release_com(u_in); release_com(b_st); release_com(b_out); release_com(b_in); release_com(cs);
        WbLumenDenoiserVerify {
            ok: energy_bounded && zcbf_disoccl_ok, energy_bounded, zcbf_disoccl_ok, gpu_ms,
            note: if energy_bounded && zcbf_disoccl_ok {
                "SM5.0 HyperLumen 2.1 ZCBF disocclusion + multi-bounce verified".to_string()
            } else {
                format!("SM5.0 HyperLumen FAILED (energy={energy_bounded}, disoccl={zcbf_disoccl_ok})")
            },
        }
    }

    /// End-to-end GPU SM5.0 `S^3` ZCBF clarity dispatch + staging readback check (0.0 ms on Tier 0/1).
    pub fn verify_wb_s3_clarity_d3d11(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> WbLiveClarityVerify {
        if plan.zero_gpu_companion {
            return WbLiveClarityVerify {
                executed: false, skipped_low_tflop: true, compile_ms: 0.0, ok: true,
                note: "0.0 ms GPU-free mode on Tier 0/1 (100% GPU reserved for Wukong)".to_string(),
            };
        }
        let Some((create_fac, create_dev, _)) = load_dx_syms() else {
            return WbLiveClarityVerify { ok: false, note: "d3d11/dxgi/d3dcompiler unavailable".to_string(), ..Default::default() };
        };
        unsafe {
            let (mut fac, mut ad) = (null_mut(), null_mut());
            type EnumAd = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null()
                || (com_vfn::<EnumAd>(fac, 12))(fac, audit.selected_gpu_idx, &mut ad) < 0 || ad.is_null()
            {
                release_com(ad); release_com(fac);
                return WbLiveClarityVerify { ok: false, note: "DXGI adapter open failed".to_string(), ..Default::default() };
            }
            let fls: [u32; 2] = [0xB100, 0xB000];
            let (mut dev, mut ctx, mut fl) = (null_mut(), null_mut(), 0u32);
            let hr_d = create_dev(ad, 0, 0, 0, fls.as_ptr(), 2, 7, &mut dev, &mut fl, &mut ctx);
            release_com(ad); release_com(fac);
            if hr_d < 0 || dev.is_null() || ctx.is_null() {
                release_com(dev); release_com(ctx);
                return WbLiveClarityVerify { ok: false, note: "D3D11CreateDevice failed".to_string(), ..Default::default() };
            }
            let r = verify_wb_s3_clarity_on_device(dev, ctx, &audit.gpu_name, plan);
            release_com(ctx); release_com(dev);
            r
        }
    }

    /// Runs OptiFlow + HyperLumen 2.1 + XPBD on **one shared D3D11 device** (zero duplicate device create!).
    pub fn run_combined_preflight(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> super::WbCombinedPreflightReport {
        use std::fmt::Write as _;
        let Some((create_fac, create_dev, _)) = load_dx_syms() else {
            let phys = super::run_wukong_physics_preflight(audit);
            let eg = super::verify_hyperpath_egraph_kernels();
            let egraph_ok = eg.kernels_checked > 0 && eg.kernels_certified == eg.kernels_checked;
            return super::WbCombinedPreflightReport {
                optiflow: WbLiveClarityVerify { ok: false, note: "d3d11 unavailable".to_string(), ..Default::default() },
                lumen: WbLumenDenoiserVerify { ok: false, note: "d3d11 unavailable".to_string(), ..Default::default() },
                egraph_checked: eg.kernels_checked, egraph_certified: eg.kernels_certified,
                egraph_saved_pct: eg.avg_saved_pct, egraph_ok,
                all_ok: false, used_secondary_ok: false, summary: phys.summary.clone(), physics: phys,
            };
        };
        let run_on_adapter = |idx: u32, name: &str| unsafe {
            let (mut fac, mut ad) = (null_mut(), null_mut());
            type EnumAd = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null()
                || (com_vfn::<EnumAd>(fac, 12))(fac, idx, &mut ad) < 0 || ad.is_null()
            {
                release_com(ad); release_com(fac);
                (
                    WbLiveClarityVerify { ok: false, note: "DXGI open failed".into(), ..Default::default() },
                    WbLumenDenoiserVerify { ok: false, note: "DXGI open failed".into(), ..Default::default() },
                    crate::wukong_boost_phys::WbPhysicsGpuSuite {
                        xpbd: crate::wukong_boost_phys::WbXpbdVerify { adapter_index: idx, adapter_name: name.to_string(), note: "DXGI open failed".into(), ..Default::default() },
                        swe: crate::wukong_boost_phys::WbSweFluidVerify { note: "DXGI open failed".into(), ..Default::default() },
                        snow_foliage: crate::wukong_boost_phys::WbSnowFoliageVerify { note: "DXGI open failed".into(), ..Default::default() },
                    },
                )
            } else {
                let fls: [u32; 2] = [0xB100, 0xB000];
                let (mut dev, mut ctx, mut fl) = (null_mut(), null_mut(), 0u32);
                let hr_d = create_dev(ad, 0, 0, 0, fls.as_ptr(), 2, 7, &mut dev, &mut fl, &mut ctx);
                release_com(ad); release_com(fac);
                if hr_d < 0 || dev.is_null() || ctx.is_null() {
                    release_com(dev); release_com(ctx);
                    (
                        WbLiveClarityVerify { ok: false, note: "D3D11CreateDevice failed".into(), ..Default::default() },
                        WbLumenDenoiserVerify { ok: false, note: "D3D11CreateDevice failed".into(), ..Default::default() },
                        crate::wukong_boost_phys::WbPhysicsGpuSuite {
                            xpbd: crate::wukong_boost_phys::WbXpbdVerify { adapter_index: idx, adapter_name: name.to_string(), note: "D3D11CreateDevice failed".into(), ..Default::default() },
                            swe: crate::wukong_boost_phys::WbSweFluidVerify { note: "D3D11CreateDevice failed".into(), ..Default::default() },
                            snow_foliage: crate::wukong_boost_phys::WbSnowFoliageVerify { note: "D3D11CreateDevice failed".into(), ..Default::default() },
                        },
                    )
                } else {
                    let of = verify_wb_s3_clarity_on_device(dev, ctx, name, plan);
                    let lm = verify_wb_lumen_denoiser_sm5_on_device(dev, ctx);
                    let ps = crate::wukong_boost_phys::verify_wb_physics_gpu_suite_on_device(dev, ctx, idx, name);
                    release_com(ctx); release_com(dev);
                    (of, lm, ps)
                }
            }
        };
        let tried_secondary = audit.secondary_gpu_idx.is_some() && audit.secondary_gpu_name.is_some();
        let (idx, name) = if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
            (si, sn.as_str())
        } else {
            (audit.selected_gpu_idx, audit.gpu_name.as_str())
        };
        let (mut optiflow, mut lumen, mut suite) = run_on_adapter(idx, name);
        let mut used_secondary_ok = tried_secondary && optiflow.ok && lumen.ok && suite.xpbd.ok && suite.swe.ok && suite.snow_foliage.ok;
        if tried_secondary && !used_secondary_ok && idx != audit.selected_gpu_idx {
            let (of2, lm2, ps2) = run_on_adapter(audit.selected_gpu_idx, &audit.gpu_name);
            optiflow = of2; lumen = lm2; suite = ps2;
            used_secondary_ok = false;
        }
        let xpbd = suite.xpbd;
        let swe = suite.swe;
        let snow = suite.snow_foliage;
        let (wave_ok, wave_count, _) = crate::ue5_boost_stoch::plan_ue5_preflight_waves(&[
            "morton23", "swept_ccd", "pga3d", "gyro", "multigrid", "sleep_tube", "plucker_simd8", "egraph", "stoch_xpbd_lhs",
        ]);
        let (
            (morton_contacts, morton_recall_exact, morton_ms),
            (ccd_hit_ok, ccd_t, clock_ok, clock_drift_ms),
            (pga_study_err, pga_norm_err),
            (gyro_se, gyro_ne, pga_gyro_energy_ok, pga_sclerp_ok),
            (multigrid_ok, multigrid_div_before, multigrid_div_after, narrow_air_skip_pct, fiber_aniso_max),
            (sleep_tube_ok, xpbd_sleep_pct, tube_contact_dist),
            (plucker_simd_ok, plucker_parry_dist, simd8_max_err),
            eg,
            stoch,
        ) = if wave_ok && wave_count == 1 {
            std::thread::scope(|sc| {
                let hm = sc.spawn(super::verify_wb_morton23_broadphase_recall);
                let hc = sc.spawn(super::verify_wb_swept_ccd_and_clock);
                let hp = sc.spawn(super::verify_wb_pga3d_motor_chain);
                let hg = sc.spawn(super::verify_wb_pga3d_gyro_and_sclerp);
                let hmg = sc.spawn(super::verify_wb_sparse_multigrid_and_fiber);
                let hsl = sc.spawn(super::verify_wb_baltrit_sleep_and_tube_contact);
                let hpl = sc.spawn(super::verify_wb_plucker_parry_and_simd8);
                let heg = sc.spawn(super::verify_hyperpath_egraph_kernels);
                let hst = sc.spawn(|| {
                    let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_comb_lhs");
                    crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st)
                });
                (
                    hm.join().unwrap_or_else(|_| super::verify_wb_morton23_broadphase_recall()),
                    hc.join().unwrap_or_else(|_| super::verify_wb_swept_ccd_and_clock()),
                    hp.join().unwrap_or_else(|_| super::verify_wb_pga3d_motor_chain()),
                    hg.join().unwrap_or_else(|_| super::verify_wb_pga3d_gyro_and_sclerp()),
                    hmg.join().unwrap_or_else(|_| super::verify_wb_sparse_multigrid_and_fiber()),
                    hsl.join().unwrap_or_else(|_| super::verify_wb_baltrit_sleep_and_tube_contact()),
                    hpl.join().unwrap_or_else(|_| super::verify_wb_plucker_parry_and_simd8()),
                    heg.join().unwrap_or_else(|_| super::verify_hyperpath_egraph_kernels()),
                    hst.join().unwrap_or_else(|_| {
                        let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_comb_lhs_fb");
                        crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st)
                    }),
                )
            })
        } else {
            let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_comb_lhs");
            (
                super::verify_wb_morton23_broadphase_recall(),
                super::verify_wb_swept_ccd_and_clock(),
                super::verify_wb_pga3d_motor_chain(),
                super::verify_wb_pga3d_gyro_and_sclerp(),
                super::verify_wb_sparse_multigrid_and_fiber(),
                super::verify_wb_baltrit_sleep_and_tube_contact(),
                super::verify_wb_plucker_parry_and_simd8(),
                super::verify_hyperpath_egraph_kernels(),
                crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st),
            )
        };
        let is_nvidia = audit.gpu_vendor == GpuVendor::Nvidia
            || audit.all_gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia);
        let (cuda_probed, cuda_ok, cuda_substep_ms, cuda_bp_recall_pct, cuda_sparse_fluid_ms) = super::verify_wb_cuda_xpbd_probe(is_nvidia);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let avx2_fma = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let avx2_fma = false;
        let egraph_ok = eg.kernels_checked > 0 && eg.kernels_certified == eg.kernels_checked;
        let phys_ok = xpbd.ok && swe.ok && snow.ok && morton_recall_exact && ccd_hit_ok && clock_ok
            && pga_study_err < 1e-5 && pga_norm_err < 1e-5 && gyro_se < 1e-5 && gyro_ne < 1e-5
            && pga_gyro_energy_ok && pga_sclerp_ok
            && multigrid_ok && sleep_tube_ok && plucker_simd_ok && stoch.ok;
        let all_ok = optiflow.ok && lumen.ok && phys_ok && egraph_ok;
        let mut s = String::new();
        let _ = writeln!(s, "=== WukongBoost v{} — Shared-Device OptiFlow + HyperLumen + Physics + E-Graph Pre-Flight ===", crate::wukong_boost_core::WUKONG_BOOST_VERSION);
        let _ = writeln!(s, "S^3 OptiFlow  : ok={} | skipped_low_tf={} | {:.2} ms | {}", optiflow.ok, optiflow.skipped_low_tflop, optiflow.compile_ms, optiflow.note);
        let _ = writeln!(s, "HyperLumen2.1 : ok={} | energy={} | disoccl={} | {:.2} ms | {}", lumen.ok, lumen.energy_bounded, lumen.zcbf_disoccl_ok, lumen.gpu_ms, lumen.note);
        let _ = writeln!(s, "XPBD[{}] {} : ok={} | max_diff={:.2e} | zcbf_bounded={} | {}", xpbd.adapter_index, xpbd.adapter_name, xpbd.ok, xpbd.max_abs_diff, xpbd.zcbf_bounded, xpbd.note);
        let _ = writeln!(s, "SWE Fluid     : ok={} | max_h={:.3} | spread={:.4} | {:.2} ms | {}", swe.ok, swe.max_height, swe.spread_delta, swe.gpu_ms, swe.note);
        let _ = writeln!(s, "Snow/Foliage  : ok={} | max_bend={:.3} | imprint={:.3} | {:.2} ms | {}", snow.ok, snow.max_bend, snow.max_imprint, snow.gpu_ms, snow.note);
        let _ = writeln!(s, "Morton-23     : contacts={morton_contacts} | recall_exact={morton_recall_exact} | {morton_ms:.2} ms");
        let _ = writeln!(s, "CCD/240HzClk  : ccd_ok={ccd_hit_ok} (t={ccd_t:.3}) | clock_ok={clock_ok} (drift={clock_drift_ms:.2}ms)");
        let _ = writeln!(s, "PGA3D/Gyro    : study_err={pga_study_err:.2e} | norm_err={pga_norm_err:.2e} | gyro_ok={pga_gyro_energy_ok} | sclerp_ok={pga_sclerp_ok}");
        let _ = writeln!(s, "Multigrid/Fib : ok={multigrid_ok} | div={multigrid_div_before:.3}->{multigrid_div_after:.3} | air_skip={narrow_air_skip_pct:.1}% | aniso={fiber_aniso_max:.1}x");
        let _ = writeln!(s, "Sleep/Tube    : ok={sleep_tube_ok} | sleep={xpbd_sleep_pct:.1}% | tube_dist={tube_contact_dist:.3}");
        let _ = writeln!(s, "Plucker/SIMD8 : ok={plucker_simd_ok} | parry_dist={plucker_parry_dist:.3} | simd_err={simd8_max_err:.2e}");
        let _ = writeln!(
            s,
            "StochXPBD/LHS : ok={} | lhs_cases={} | res={:.4}->{:.4} | zcbf_bounded={} | wave_parallel={}",
            stoch.ok, stoch.lhs_cases, stoch.residual_before, stoch.residual_after_stoch,
            stoch.zcbf_all_bounded, wave_ok && wave_count == 1
        );
        let _ = writeln!(s, "E-Graph Kernels: ok={egraph_ok} | certified={}/{} | avg_alu_saved={:.1}%", eg.kernels_certified, eg.kernels_checked, eg.avg_saved_pct);
        let _ = writeln!(s, "CUDA Probe    : probed={cuda_probed} | ok={cuda_ok} | substep={cuda_substep_ms:.3}ms | bp_recall={cuda_bp_recall_pct:.1}% | sparse_fluid={cuda_sparse_fluid_ms:.3}ms | avx2_fma={avx2_fma} | all_ok={all_ok}");
        let physics = super::WbPhysicsPreflightReport {
            xpbd_verify: xpbd, swe_verify: swe, snow_verify: snow,
            morton_contacts, morton_recall_exact, morton_ms,
            ccd_hit_ok, ccd_t, clock_ok, clock_drift_ms,
            pga_study_err, pga_norm_err, pga_gyro_energy_ok, pga_sclerp_ok,
            multigrid_ok, multigrid_div_before, multigrid_div_after, narrow_air_skip_pct, fiber_aniso_max,
            sleep_tube_ok, xpbd_sleep_pct, tube_contact_dist,
            plucker_simd_ok, plucker_parry_dist, simd8_max_err,
            cuda_probed, cuda_ok, cuda_substep_ms, cuda_bp_recall_pct, cuda_sparse_fluid_ms,
            avx2_fma, all_ok: phys_ok, summary: s.clone(),
        };
        super::WbCombinedPreflightReport {
            optiflow, lumen, physics,
            egraph_checked: eg.kernels_checked, egraph_certified: eg.kernels_certified,
            egraph_saved_pct: eg.avg_saved_pct, egraph_ok, used_secondary_ok, all_ok, summary: s,
        }
    }

    /// Isolated per-app NVIDIA DRS tuning (`b1-win64-shipping.exe` only — NEVER Base profile).
    pub fn apply_wb_nvapi_drs_isolated(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
        if audit.gpu_vendor != GpuVendor::Nvidia { return "NV_DRS_SKIPPED|non_nvidia_gpu".to_string(); }
        static NVMOD: OnceLock<isize> = OnceLock::new();
        static NV_INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        static NV_INIT_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let h = *NVMOD.get_or_init(|| load_sys32_strict(c"nvapi64.dll"));
        if h == 0 { return "NV_DRS_SKIPPED|nvapi64_missing".to_string(); }
        unsafe {
            let qi_ptr = GetProcAddress(h, c"nvapi_QueryInterface".as_ptr().cast());
            if qi_ptr.is_null() { return "NV_DRS_SKIPPED|qi_missing".to_string(); }
            // SAFETY: `qi_ptr` is verified non-null `nvapi_QueryInterface` from `nvapi64.dll`.
            let qi: unsafe extern "system" fn(u32) -> *const c_void = std::mem::transmute_copy(&qi_ptr);
            let (p_init, p_cs, p_ds, p_ld, p_sv, p_fp, p_fa, p_ss) = (
                qi(0x0150_E828), qi(0x0694_D52E), qi(0xDAD9_CFF8), qi(0x375D_BD6B),
                qi(0xFCBC_7E14), qi(0x7E4A_9A0B), qi(0xEEE5_66B2), qi(0x577D_D202),
            );
            if p_init.is_null() || p_cs.is_null() || p_ds.is_null() || p_ld.is_null() || p_sv.is_null() || p_fp.is_null() || p_fa.is_null() || p_ss.is_null() {
                return "NV_DRS_SKIPPED|symbols_missing".to_string();
            }
            // SAFETY: All 8 NVAPI function pointers were verified non-null via `nvapi_QueryInterface`.
            let f_init: unsafe extern "system" fn() -> i32 = std::mem::transmute_copy(&p_init);
            let f_cs: unsafe extern "system" fn(*mut *mut c_void) -> i32 = std::mem::transmute_copy(&p_cs);
            let f_ds: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute_copy(&p_ds);
            let f_ld: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute_copy(&p_ld);
            let f_sv: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute_copy(&p_sv);
            // SAFETY: `p_fp` was verified non-null via `nvapi_QueryInterface`.
            let f_fp: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32 = std::mem::transmute_copy(&p_fp);
            // SAFETY: `p_fa` was verified non-null via `nvapi_QueryInterface`.
            let f_fa: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void, *mut NvDrsApplication) -> i32 = std::mem::transmute_copy(&p_fa);
            // SAFETY: `p_ss` was verified non-null via `nvapi_QueryInterface`.
            let f_ss: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut NvDrsSetting) -> i32 = std::mem::transmute_copy(&p_ss);

            #[repr(C)]
            struct NvDrsApplication {
                version: u32, is_predefined: u32, app_name: [u16; 2048], friendly_name: [u16; 2048], launcher: [u16; 2048],
                file_in_folder: [u16; 2048], flags: u32, command_line: [u16; 2048],
            }
            #[repr(C)]
            struct NvDrsSetting {
                version: u32, name: [u16; 2048], setting_id: u32, setting_type: u32,
                location: u32, is_cur_predef: u32, is_predef_valid: u32,
                predef_raw: [u8; 4100], cur_raw: [u8; 4100],
            }
            let mk = |id: u32, val: u32| -> Box<NvDrsSetting> {
                let mut s = Box::new(NvDrsSetting {
                    version: (std::mem::size_of::<NvDrsSetting>() as u32) | (1u32 << 16),
                    name: [0u16; 2048], setting_id: id, setting_type: 0, location: 0,
                    is_cur_predef: 0, is_predef_valid: 0, predef_raw: [0u8; 4100], cur_raw: [0u8; 4100],
                });
                s.cur_raw[0..4].copy_from_slice(&val.to_le_bytes());
                s
            };
            let to_w2048 = |s: &str| -> Vec<u16> {
                let mut b = vec![0u16; 2048];
                for (i, u) in s.encode_utf16().take(2047).enumerate() { b[i] = u; }
                b
            };

            if !NV_INIT_OK.load(std::sync::atomic::Ordering::Acquire) {
                let _ig = NV_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                if !NV_INIT_OK.load(std::sync::atomic::Ordering::Acquire) {
                    if f_init() != 0 { return "NV_DRS_ERR|init_failed".to_string(); }
                    NV_INIT_OK.store(true, std::sync::atomic::Ordering::Release);
                }
            }
            let mut sess: *mut c_void = null_mut();
            if f_cs(&mut sess) != 0 || sess.is_null() { return "NV_DRS_ERR|session_failed".to_string(); }
            let msg = if f_ld(sess) == 0 {
                let mut prof: *mut c_void = null_mut();
                let mut matched = String::new();
                for cand in ["Black Myth: Wukong", "Black Myth Wukong"] {
                    let pn = to_w2048(cand);
                    if f_fp(sess, pn.as_ptr(), &mut prof) == 0 && !prof.is_null() { matched = cand.to_string(); break; }
                }
                if prof.is_null() {
                    let mut app_cands: Vec<String> = Vec::new();
                    if let Some(exe) = &audit.game_exe {
                        app_cands.push(crate::wukong_boost_hw::wb_normalize_win32_path(exe));
                    }
                    app_cands.push("b1-win64-shipping.exe".to_string());
                    app_cands.push("b1.exe".to_string());
                    for cand in app_cands {
                        let exe_w = to_w2048(&cand);
                        let mut app = Box::new(NvDrsApplication {
                            version: (std::mem::size_of::<NvDrsApplication>() as u32) | (4u32 << 16),
                            is_predefined: 0, app_name: [0u16; 2048], friendly_name: [0u16; 2048], launcher: [0u16; 2048],
                            file_in_folder: [0u16; 2048], flags: 0, command_line: [0u16; 2048],
                        });
                        if f_fa(sess, exe_w.as_ptr(), &mut prof, app.as_mut()) == 0 && !prof.is_null() {
                            matched = cand;
                            break;
                        }
                    }
                }
                if !prof.is_null() {
                    let mut pairs: Vec<(u32, u32)> = vec![
                        (0x0019_BB68u32, 0u32), // Neg LOD Bias = Allow (preserves TSR mip sharpness)
                        (0x10D2_BB16u32, 1u32), // Aniso Selector = User
                        (0x101E_61A9u32, plan.max_anisotropy),
                    ];
                    let pm_val = if audit.sys_env.on_battery { 0u32 } else { 1u32 }; // Adaptive on battery, Max Perf on AC
                    pairs.push((0x1057_EB71u32, pm_val));
                    pairs.push((0x007B_A09Eu32, if plan.use_reflex { 0u32 } else { 1u32 })); // App-controlled when Reflex on, On (1) if off
                    pairs.push((0x0019_8FFFu32, 1u32)); // PS_SHADERDISKCACHE = 1 (On)
                    let total = pairs.len();
                    let mut ok_n = 0u32;
                    let mut first_err: Option<(u32, i32)> = None;
                    for (sid, val) in pairs {
                        let mut st = mk(sid, val);
                        let rc = f_ss(sess, prof, st.as_mut());
                        if rc == 0 {
                            ok_n += 1;
                        } else if first_err.is_none() {
                            first_err = Some((sid, rc));
                        }
                    }
                    // Best-effort Shader Disk Cache Size = 16 GB (16384 MB) via NVAPI DRS PS_SHADERDISKCACHE_MAX_SIZE_ID (0x00AC8497).
                    let mut csz_st = mk(0x00AC_8497u32, 16_384u32);
                    let cache_sz_tag = if f_ss(sess, prof, csz_st.as_mut()) == 0 {
                        "16GB"
                    } else {
                        "global"
                    };
                    if ok_n == 0 {
                        let err_s = first_err.map(|(s, r)| format!("|err=0x{s:08X}:{r}")).unwrap_or_default();
                        format!("NV_DRS_ERR|profile={matched}|applied=0/{total}|saved=false|cache_sz={cache_sz_tag}{err_s}")
                    } else {
                        let sv = f_sv(sess);
                        if sv != 0 {
                            format!("NV_DRS_ERR|profile={matched}|applied={ok_n}/{total}|saved=false|rc={sv}|cache_sz={cache_sz_tag}")
                        } else if (ok_n as usize) < total {
                            let err_s = first_err.map(|(s, r)| format!("|err=0x{s:08X}:{r}")).unwrap_or_default();
                            format!("NV_DRS_PARTIAL|profile={matched}|applied={ok_n}/{total}|saved=true|rc=0|cache_sz={cache_sz_tag}{err_s}")
                        } else {
                            format!("NV_DRS_OK|profile={matched}|applied={ok_n}/{total}|saved=true|rc=0|cache_sz={cache_sz_tag}")
                        }
                    }
                } else { "NV_DRS_SKIPPED|wukong_profile_not_found".to_string() }
            } else { "NV_DRS_ERR|load_failed".to_string() };
            let _ = f_ds(sess);
            msg
        }
    }
}

pub fn run_d3d11_roofline_bench(adapter_idx: u32) -> WbRooflineBench {
    #[cfg(windows)] { win_opt::run_d3d11_roofline_bench(adapter_idx) }
    #[cfg(not(windows))] { WbRooflineBench { adapter_index: adapter_idx, ok: false, note: "Windows only".to_string(), ..Default::default() } }
}

pub fn run_d3d11_roofline_sustained(adapter_idx: u32) -> WbRooflineBench {
    #[cfg(windows)] { win_opt::run_d3d11_roofline_sustained(adapter_idx) }
    #[cfg(not(windows))] { WbRooflineBench { adapter_index: adapter_idx, ok: false, note: "Windows only".to_string(), ..Default::default() } }
}

pub fn run_wukong_combined_preflight(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> WbCombinedPreflightReport {
    #[cfg(windows)] { win_opt::run_combined_preflight(audit, plan) }
    #[cfg(not(windows))] {
        let physics = run_wukong_physics_preflight(audit);
        let eg = verify_hyperpath_egraph_kernels();
        let egraph_ok = eg.kernels_checked > 0 && eg.kernels_certified == eg.kernels_checked;
        let _ = plan;
        let mut summary = physics.summary.clone();
        let _ = writeln!(summary, "E-Graph Kernels: ok={egraph_ok} | certified={}/{} | avg_alu_saved={:.1}%", eg.kernels_certified, eg.kernels_checked, eg.avg_saved_pct);
        WbCombinedPreflightReport {
            egraph_checked: eg.kernels_checked, egraph_certified: eg.kernels_certified,
            egraph_saved_pct: eg.avg_saved_pct, egraph_ok,
            all_ok: physics.all_ok && egraph_ok, summary, physics, ..Default::default()
        }
    }
}

pub fn verify_wb_s3_clarity_d3d11(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> WbLiveClarityVerify {
    #[cfg(windows)] { win_opt::verify_wb_s3_clarity_d3d11(audit, plan) }
    #[cfg(not(windows))] { let _ = (audit, plan); WbLiveClarityVerify { ok: false, note: "Windows only".to_string(), ..Default::default() } }
}

pub fn apply_wb_nvapi_drs_isolated(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
    #[cfg(windows)] { win_opt::apply_wb_nvapi_drs_isolated(audit, plan) }
    #[cfg(not(windows))] { let _ = (audit, plan); "NV_DRS_SKIPPED|non_windows".to_string() }
}

fn wb_path_covered_by_entry(target_norm: &str, entry: &str) -> bool {
    let t = entry.trim();
    let t = t.strip_prefix(r"\\?\").unwrap_or(t);
    let ex = t.replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
    !ex.is_empty() && target_norm.strip_prefix(&ex).is_some_and(|r| r.is_empty() || r.starts_with('\\'))
}

fn wb_norm_path(p: &Path) -> String {
    let s = p.to_string_lossy();
    let t = s.trim();
    let t = t.strip_prefix(r"\\?\").unwrap_or(t);
    t.replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase()
}

pub fn run_wukong_doctor(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
    let drift = audit_wukong_boost_drift(&audit.config_dir, plan);
    let def_status = match read_defender_exclusions_status() {
        Err(5) => "INFO (Win11 ACL; run elevated or export defender-script to verify)",
        Err(_) => "INFO (registry unavailable; optional defender-script)",
        Ok(entries) => {
            let root_ok = audit.game_root.as_ref()
                .map(|g| { let t = wb_norm_path(g); !t.is_empty() && entries.iter().any(|e| wb_path_covered_by_entry(&t, e)) })
                .unwrap_or(false);
            let proc_ok = entries.iter().any(|e| e.contains("b1-win64-shipping"));
            if root_ok || proc_ok { "OK" } else { "INFO (optional defender-script)" }
        }
    };
    let pso_mb = audit.config_dir.parent().and_then(|p| p.parent())
        .and_then(|s| fs::read_dir(s).ok())
        .map(|rd| rd.flatten().filter(|e| {
            e.file_type().is_ok_and(|t| !t.is_symlink() && t.is_file())
                && {
                    let ext = e.path().extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
                    ext == "upipelinecache" || ext == "ushaderprecache"
                }
        }).take(4096).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum::<u64>() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let eg = wb_cached_egraph_check();
    let therm_note = if plan.thermal_throttle_applied { format!(", Thermal={:.2}x", plan.thermal_scale) } else { String::new() };
    let mut s = String::new();
    let _ = writeln!(s, "WukongBoost v{WUKONG_BOOST_VERSION} — 15-Signal System Doctor");
    let _ = writeln!(s, "  [1] Roofline Cache:  {} ({:.1} TFLOPs, {:.0} GB/s, {}{therm_note})", if audit.measured_tflops.is_some() { "OK" } else { "MISSING (run roofline)" }, plan.est_tflops, plan.measured_bw_gbs, plan.roofline_class.label());
    let _ = writeln!(s, "  [2] Live VRAM:       {} (Budget={} MB, Used={} MB)", if audit.live_vram_budget_mb > 0 { "OK" } else { "UNAVAILABLE" }, audit.live_vram_budget_mb, audit.live_vram_usage_mb);
    let _ = writeln!(s, "  [3] Intel Arc ReBAR: {}", if audit.rebar_warning { "WARN (enable ReBAR in BIOS)" } else { "OK" });
    let _ = writeln!(s, "  [4] dGPU Optimus:    {}", if audit.high_perf_gpu_pref_set { "OK (High-Perf pinned)" } else { "INFO (run gpu-pref --set on laptops)" });
    let _ = writeln!(s, "  [5] Pagefile:        {} (RAM={} MB, Pagefile={} MB)", if audit.pagefile_risk { "WARN (low pagefile)" } else { "OK" }, audit.ram_mb, audit.sys_env.pagefile_mb);
    let gm_str = match audit.sys_env.game_mode_enabled { Some(true) => "ON", Some(false) => "OFF", None => "Default (Win10/11 ON)" };
    let hags_str = match audit.sys_env.hags_enabled { Some(true) => "ON", Some(false) => "OFF", None => "Default" };
    let _ = writeln!(s, "  [6] GameMode / HAGS: GameMode={gm_str} | HAGS={hags_str}");
    let _ = writeln!(s, "  [7] Defender Excl.:  {def_status}");
    let _ = writeln!(s, "  [8] Config Drift:    {}", if drift.drifted { format!("WARN ({})", drift.reasons.join(", ")) } else { "OK".to_string() });
    let _ = writeln!(s, "  [9] UE5.0 Safety:    {}", if drift.reasons.iter().any(|r| r.starts_with("forbidden_key:")) { "WARN (forbidden key found)" } else { "OK (0 crash keys)" });
    let _ = writeln!(s, " [10] PSO Cache Size:  {:.1} MB {}", pso_mb, if pso_mb > 4096.0 { "(WARN: bloated, consider repair-cache)" } else { "(OK)" });
    let _ = writeln!(s, " [11] Storage/Load:    {} QD={} ({:.1} GB free, seq={}, rnd={}, UTOC={}@{}KB)", audit.storage_kind.label(), audit.storage_qd.max(1), audit.storage_free_gb, audit.measured_disk_mb_s.map(|v| format!("{v:.0}MB/s")).unwrap_or_else(|| "none".into()), audit.measured_disk_rand_mb_s.map(|v| format!("{v:.0}MB/s")).unwrap_or_else(|| "none".into()), audit.utoc_meta.utoc_count, audit.utoc_meta.block_kb.max(64));
    let _ = writeln!(s, " [12] b1.log Health:   {}", if audit.log_diag.gpu_hang_detected { "WARN (GPU hang detected -> self-healed)" } else if audit.log_diag.vram_oom_detected { "WARN (VRAM OOM detected -> tightened)" } else if audit.log_diag.log_found { "OK" } else { "INFO (no log yet)" });
    let mut vrr_mpo_note = String::new();
    if audit.display_hz >= 100.0 && audit.session_calib.as_ref().is_some_and(|c| c.p01_low_fps > 1.0 && c.p01_low_fps < 48.0) {
        vrr_mpo_note.push_str(" | WARN: LFC_FLICKER(1%L<48Hz on >=100Hz)");
    }
    if audit.all_displays.len() >= 2 {
        let mut min_hz = f64::MAX;
        let mut max_hz = 0.0f64;
        for d in &audit.all_displays {
            if d.exact_hz > 1.0 {
                min_hz = min_hz.min(d.exact_hz);
                max_hz = max_hz.max(d.exact_hz);
            }
        }
        if max_hz - min_hz >= 15.0 {
            let _ = write!(vrr_mpo_note, " | INFO: MixedHzMPO({min_hz:.0}/{max_hz:.0}Hz)");
        }
    }
    let _ = writeln!(s, " [13] Flip/VRR/VRS2:   DXFlip/VRR={} | VRS2={} | FG={} | SecondaryGPU={}{vrr_mpo_note}", audit.dx_flip_vrr_pref_set, audit.vrs_tier2_safe, plan.frame_gen.label(), audit.secondary_gpu_name.as_deref().unwrap_or("none"));
    let _ = writeln!(s, " [14] Physics/Saves:   {} Async={} FG-Harmonic={}Hz ({}x{:.4}s) Cloth={}x{} Clusters={} HairSim={}x{} Workers={} | {}", plan.physics_tier.label(), plan.chaos_async_physics, plan.phys_harmonic_hz, plan.phys_substeps, plan.phys_max_substep_dt, plan.chaos_cloth_substeps, plan.chaos_cloth_iters, plan.chaos_max_active_clusters, plan.hair_sim_substeps, plan.hair_sim_iters, plan.chaos_worker_threads, plan.phys_offload_backend);
    let _ = writeln!(s, " [15] E-Graph/Pareto:  {}/{} certified (avg_alu_saved={:.1}%) | Thermal={:.2}x | Front={} | DynRes={}", eg.kernels_certified, eg.kernels_checked, eg.avg_saved_pct, plan.thermal_scale, plan.pareto_frontier_size, if plan.dynamic_res_enabled { "ON" } else { "OFF" });
    s
}

/// Benchmarks every non-virtual DXGI adapter and runs shared-device preflight on the offload GPU.
pub fn run_wukong_multigpu_preflight(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> WbMultigpuPreflightReport {
    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — Multi-GPU Roofline & Preflight Matrix ===");
    let mut adapters_tested = 0usize;
    for g in &audit.all_gpus {
        if is_virtual_display_adapter(&g.name, g.vendor_id, 0) { continue; }
        let br = run_d3d11_gpu_microbench(g.index);
        if br.ok {
            let _ = save_wb_roofline_cache(&br.adapter_name, br.sustained_tflops, br.sustained_bw_gbs);
            let cls = classify_wb_roofline(br.sustained_tflops, br.sustained_bw_gbs);
            let _ = writeln!(s, "  GPU[{}] {} : {:.2} TF | {:.1} GB/s | {} ({:.0} ms)", g.index, br.adapter_name, br.sustained_tflops, br.sustained_bw_gbs, cls.label(), br.elapsed_ms);
            adapters_tested += 1;
        } else {
            let _ = writeln!(s, "  GPU[{}] {} : bench skipped ({})", g.index, g.name, br.note);
        }
    }
    let comb = run_wukong_combined_preflight(audit, plan);
    s.push_str(&comb.summary);
    let dual_gpu_ready = adapters_tested >= 2 && comb.used_secondary_ok && comb.all_ok;
    let _ = writeln!(s, "  Dual-GPU Offload Ready: {dual_gpu_ready} | NVOF DLL: {}", audit.nvof_dll_present);
    WbMultigpuPreflightReport { adapters_tested, dual_gpu_ready, nvof_dll_present: audit.nvof_dll_present, all_ok: comb.all_ok, summary: s }
}

/// Exports opt-in single-player UE 5.0/5.1 `WukongHyperPathMod/` shader & physics devkit.
pub fn export_wukong_devkit_hyperpath_plugin(out_dir: &Path) -> Result<(PathBuf, usize), String> {
    if let Ok(m) = fs::symlink_metadata(out_dir) {
        if m.file_type().is_symlink() {
            return Err(format!("refusing to export into symlinked directory: {}", out_dir.display()));
        }
    }
    let mod_root = out_dir.join("WukongHyperPathMod");
    if let Ok(m) = fs::symlink_metadata(&mod_root) {
        if m.file_type().is_symlink() {
            return Err(format!("refusing to export into symlinked plugin root: {}", mod_root.display()));
        }
    }
    let shaders_root = mod_root.join("Shaders");
    let shaders_priv = shaders_root.join("Private");
    let src_root = mod_root.join("Source");
    let src_mod = src_root.join("WukongHyperPathMod");
    let src_pub = src_mod.join("Public");
    let src_priv = src_mod.join("Private");
    for d in [&shaders_root, &shaders_priv, &src_root, &src_mod, &src_pub, &src_priv] {
        if let Ok(m) = fs::symlink_metadata(d) {
            if m.file_type().is_symlink() {
                return Err(format!("refusing to export through symlinked directory: {}", d.display()));
            }
        }
    }
    for d in [&shaders_priv, &src_pub, &src_priv] {
        fs::create_dir_all(d).map_err(|e| format!("mkdir {}: {e}", d.display()))?;
    }
    let uplugin = format!(
        r#"{{
  "FileVersion": 3,
  "Version": 3,
  "VersionName": "{WUKONG_BOOST_VERSION}",
  "FriendlyName": "WukongHyperPathMod",
  "Description": "Zero-dependency HyperPath (HyperLumen 2.1 + HyperOptiFlow 2.0 + HyperTSR 6.0) + HyperPhysics (Graph-Colored XPBD, PGA3D Motors, Morton-23) + HyperData (BC7/Entropy) plugin for Black Myth: Wukong (UE 5.0/5.1 single-player).",
  "Category": "Rendering",
  "CreatedBy": "stackC / WukongBoost Project",
  "EnabledByDefault": true,
  "CanContainContent": false,
  "Modules": [{{ "Name": "WukongHyperPathMod", "Type": "Runtime", "LoadingPhase": "PostConfigInit" }}]
}}
"#
    );
    let eg = wb_cached_egraph_check();
    let readme = format!(
        "WukongHyperPathMod v{WUKONG_BOOST_VERSION} — UE 5.0/5.1 Single-Player HyperPath + HyperPhysics + HyperData Kit\r\n\
         Certified E-Graph HLSL Kernel Verification: {}/{} passed (avg cost savings {:.1}%)\r\n\
         All files are opt-in source exports — zero DLL injection, zero retail install modification.\r\n",
        eg.kernels_certified, eg.kernels_checked, eg.avg_saved_pct
    );
    let build_cs = "using System.IO;\nusing UnrealBuildTool;\npublic class WukongHyperPathMod : ModuleRules {\n  public WukongHyperPathMod(ReadOnlyTargetRules Target) : base(Target) {\n    PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;\n    PublicDependencyModuleNames.AddRange(new string[] { \"Core\", \"CoreUObject\", \"Engine\", \"RenderCore\", \"Renderer\", \"RHI\", \"Projects\", \"Chaos\", \"PhysicsCore\" });\n    string RendererDir = GetModuleDirectory(\"Renderer\");\n    string RPriv = Path.Combine(RendererDir, \"Private\");\n    if (Directory.Exists(RPriv)) { PrivateIncludePaths.Add(RPriv); }\n    string RInt = Path.Combine(RendererDir, \"Internal\");\n    if (Directory.Exists(RInt)) { PrivateIncludePaths.Add(RInt); }\n  }\n}\n";
    let module_cpp = "#include \"CoreMinimal.h\"\n#include \"Interfaces/IPluginManager.h\"\n#include \"Misc/Paths.h\"\n#include \"Modules/ModuleManager.h\"\n#include \"ShaderCore.h\"\nclass FWukongHyperPathModModule : public IModuleInterface {\npublic:\n  void StartupModule() override { if (auto P = IPluginManager::Get().FindPlugin(TEXT(\"WukongHyperPathMod\"))) AddShaderSourceDirectoryMapping(TEXT(\"/Plugin/WukongHyperPathMod\"), FPaths::Combine(P->GetBaseDir(), TEXT(\"Shaders\"))); }\n  void ShutdownModule() override {}\n};\nIMPLEMENT_MODULE(FWukongHyperPathModModule, WukongHyperPathMod)\n";
    let eg_helpers = format!(
        "// E-Graph Certified ALU Helpers ({}/{} kernels, avg_saved={:.1}%)\r\n\
         #define WB_EGRAPH_CERTIFIED 1\r\n\
         float WbFastRcp(float x) {{ return rcp(max(abs(x), 1e-6)) * (x < 0.0 ? -1.0 : 1.0); }}\r\n\
         float WbFastRsqrt(float x) {{ return rsqrt(max(x, 1e-6)); }}\r\n\
         float WbFastSaturateFma(float a, float b, float c) {{ return saturate(mad(a, b, c)); }}\r\n",
        eg.kernels_certified, eg.kernels_checked, eg.avg_saved_pct
    );
    let mut stbn_stream = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_stbn_export");
    let stbn_inc = crate::ue5_boost_stoch::generate_stbn_hlsl_include(&mut stbn_stream);
    let files: Vec<(PathBuf, String)> = vec![
        (mod_root.join("WukongHyperPathMod.uplugin"), uplugin),
        (mod_root.join("README.txt"), readme),
        (src_pub.parent().unwrap_or(&mod_root).join("WukongHyperPathMod.Build.cs"), build_cs.to_string()),
        (src_priv.join("WukongHyperPathModModule.cpp"), module_cpp.to_string()),
        (shaders_priv.join("HyperUnrealPath.ush"), format!("{stbn_inc}{eg_helpers}{HYPER_UNREAL_PATH_USH}")),
        (shaders_priv.join("HyperUnrealOptiFlowPyramid.usf"), HYPER_UNREAL_OPTIFLOW_PYRAMID_USF.replace("/Plugin/HyperUnrealBoost/", "/Plugin/WukongHyperPathMod/")),
        (shaders_priv.join("HyperUnrealTSR6.usf"), HYPER_UNREAL_TSR6_USF.replace("/Plugin/HyperUnrealBoost/", "/Plugin/WukongHyperPathMod/")),
        (shaders_priv.join("HyperWukongLumenZonalDenoiser.usf"), HYPER_WUKONG_LUMEN_ZONAL_DENOISER_USF.to_string()),
        (shaders_priv.join("HyperWukongXpbdColorCS.usf"), HYPER_WUKONG_XPBD_COLOR_CS_USF.to_string()),
        (shaders_priv.join("HyperWukongSweFluidCS.usf"), HYPER_WUKONG_SWE_FLUID_CS_USF.to_string()),
        (shaders_priv.join("HyperWukongSnowDeformCS.usf"), HYPER_WUKONG_SNOW_DEFORM_CS_USF.to_string()),
        (shaders_priv.join("HyperWukongFoliageClipmapCS.usf"), HYPER_WUKONG_FOLIAGE_CLIPMAP_CS_USF.to_string()),
        (shaders_priv.join("HyperWukongSparseSmokeCS.usf"), HYPER_WUKONG_SPARSE_SMOKE_CS_USF.to_string()),
        (shaders_priv.join("HyperWukongHairGroomCS.usf"), HYPER_WUKONG_HAIR_GROOM_CS_USF.to_string()),
        (src_pub.join("HyperWukongXpbdPhysics.h"), HYPER_WUKONG_XPBD_PHYSICS_H.to_string()),
        (src_pub.join("HyperWukongPga3dMotor.h"), HYPER_WUKONG_PGA3D_MOTOR_H.to_string()),
        (src_pub.join("HyperWukongMorton23Broadphase.h"), HYPER_WUKONG_MORTON23_BROADPHASE_H.to_string()),
        (src_pub.join("HyperWukongSweptCcd.h"), HYPER_WUKONG_SWEPT_CCD_H.to_string()),
        (src_pub.join("HyperWukongPluckerParry.h"), HYPER_WUKONG_PLUCKER_PARRY_H.to_string()),
        (src_pub.join("HyperWukongBalTritSleep.h"), HYPER_WUKONG_BALTRIT_SLEEP_H.to_string()),
        (src_pub.join("HyperWukongDataPzr1.h"), HYPER_WUKONG_DATA_PZR1_H.to_string()),
        (src_pub.join("HyperWukongViewExtension.h"), HYPER_UNREAL_VIEW_EXT_H.replace("HYPERUNREALBOOST_API", "WUKONGHYPERPATHMOD_API").replace("HyperUnrealBoost", "WukongHyperPathMod").replace("HyperUnrealViewExtension", "HyperWukongViewExtension")),
        (src_priv.join("HyperWukongViewExtension.cpp"), HYPER_UNREAL_VIEW_EXT_CPP.replace("/Plugin/HyperUnrealBoost/", "/Plugin/WukongHyperPathMod/").replace("HyperUnrealBoost", "WukongHyperPathMod").replace("HyperUnrealViewExtension", "HyperWukongViewExtension")),
    ];
    let mut written = 0usize;
    for (p, body) in &files {
        if let Ok(m) = fs::symlink_metadata(p) {
            if m.file_type().is_symlink() {
                return Err(format!("refusing to overwrite symlinked file: {}", p.display()));
            }
        }
        fs::write(p, body).map_err(|e| format!("write {}: {e}", p.display()))?;
        written += 1;
    }
    Ok((mod_root, written))
}

pub fn format_wukong_profile_diff(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "WukongBoost v{WUKONG_BOOST_VERSION} — Stock vs Boosted Profile Diff ({})", audit.gpu_name);
    let _ = writeln!(s, "  Parameter               | Stock Wukong          | WukongBoost v{WUKONG_BOOST_VERSION}");
    let _ = writeln!(s, "  ------------------------+-----------------------+-------------------------");
    let _ = writeln!(s, "  AA / Upscaler           | AA Low (shimmer)      | AA@0 -> {} ({}%)", plan.upscaler.label(), plan.scale_pct);
    let _ = writeln!(s, "  TSR History             | FP16 unbudgeted       | {}% ({})", plan.tsr_history_pct, if plan.tsr_r11g11b10 { "R11G11B10 -50% BW" } else { "FP16 OLED HDR" });
    let _ = writeln!(s, "  Lumen Probe / Budget    | Stock (heavy)         | DS={} / Budget={}", plan.lumen_probe_ds, plan.lumen_trace_budget);
    let _ = writeln!(s, "  Lumen Surface Atlas     | 4096                  | {}", plan.lumen_atlas_px);
    let _ = writeln!(s, "  VSM Physical Pages      | 4096                  | {}", plan.vsm_physical_pages);
    let _ = writeln!(s, "  Hair Visibility MSAA    | 4 spp                 | {} spp (Sky={})", plan.hair_msaa_spp, plan.hair_sky_samples);
    let _ = writeln!(s, "  Volumetric Fog Grid     | 8px / Z=128           | {}px / Z={}", plan.fog_grid_px, plan.fog_grid_z);
    let _ = writeln!(s, "  Full RT / Frame Gen     | Manual                | {} / {}", plan.full_rt_level.label(), plan.frame_gen.label());
    let _ = writeln!(s, "  Chaos Physics           | Untuned               | {} {}Hz ({}x{:.4}s)", plan.physics_tier.label(), plan.phys_harmonic_hz, plan.phys_substeps, plan.phys_max_substep_dt);
    let _ = writeln!(s, "  IO Dispatcher           | Default               | Buf={}MB/{}KB Cache={}MB Dec={}", plan.io_disp_buffer_mb, plan.io_disp_buffer_kb, plan.io_disp_cache_mb, plan.io_disp_decomp_workers);
    let _ = writeln!(s, "  VRS Tier 2 / HDR10      | Off / Manual          | {} / {}", if plan.vrs_contrast_adaptive { "ON (HW-Gated)" } else { "OFF" }, if plan.hdr10_mode { "ON" } else { "OFF" });
    let _ = writeln!(s, "  3D Pareto Hypervolume   | {:.3}                 | {:.3} (+{:.1}%, front={})", plan.hv_stock, plan.hv_boost, plan.hv_gain_pct, plan.pareto_frontier_size);
    let _ = writeln!(s, "  Thermal Sustained       | Unmeasured            | {:.2}x (applied={})", plan.thermal_scale, plan.thermal_throttle_applied);
    let _ = writeln!(s, "  Nanite VSM LOD Lock     | Invalidate=1 (thrash) | Invalidate=0 (cache-locked)");
    let _ = writeln!(s, "  Volumetric Clouds       | Full raymarch         | EmptySkip=1 ({}..{}, RT={})", plan.cloud_sample_min, plan.cloud_view_max_samples, plan.cloud_rt_mode);
    let _ = writeln!(s, "  Roofline Bottleneck     | Uncalibrated          | {} ({:.0} GB/s)", plan.roofline_class.label(), plan.measured_bw_gbs);
    s
}

/// Guarded PSO cache repair — refuses destructive moves while `b1-Win64-Shipping.exe` is active.
pub fn repair_wukong_shader_cache_guarded(audit: &WukongHostAudit, apply: bool, game_running: bool) -> Result<String, String> {
    if apply && game_running {
        return Err("Refusing PSO cache repair while b1-Win64-Shipping.exe is running — close game first".to_string());
    }
    repair_wukong_shader_cache_inner(audit, apply)
}

/// Scans (dry-run default) or reversibly moves `.upipelinecache` / `.ushaderprecache` files (capped at 4096).
pub fn repair_wukong_shader_cache(audit: &WukongHostAudit, apply: bool) -> Result<String, String> {
    repair_wukong_shader_cache_inner(audit, apply)
}

fn wb_cached_egraph_check() -> crate::hyper_unreal_path::HyperPathEgraphReport {
    static EG: std::sync::OnceLock<crate::hyper_unreal_path::HyperPathEgraphReport> = std::sync::OnceLock::new();
    EG.get_or_init(verify_hyperpath_egraph_kernels).clone()
}

fn repair_wukong_shader_cache_inner(audit: &WukongHostAudit, apply: bool) -> Result<String, String> {
    let Some(saved) = audit.config_dir.parent().and_then(|p| p.parent()) else {
        return Ok("CACHE_REPAIR|files=0|applied=false|note=saved_dir_missing".to_string());
    };
    if let Ok(m) = fs::symlink_metadata(saved) {
        if m.file_type().is_symlink() {
            return Err(format!("refusing PSO cache repair on symlinked directory: {}", saved.display()));
        }
    }
    let mut found: Vec<(PathBuf, u64)> = Vec::new();
    let mut truncated = false;
    if let Ok(rd) = fs::read_dir(saved) {
        for ent in rd.flatten() {
            if let Ok(ft) = ent.file_type() {
                if ft.is_symlink() || !ft.is_file() { continue; }
                let p = ent.path();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                if ext == "upipelinecache" || ext == "ushaderprecache" {
                    if found.len() >= 4096 { truncated = true; break; }
                    let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    found.push((p, sz));
                }
            }
        }
    }
    let total_mb: f64 = found.iter().map(|(_, sz)| *sz as f64 / (1024.0 * 1024.0)).sum();
    if !apply || found.is_empty() {
        return Ok(format!("CACHE_REPAIR|dry_run={}|files={}|truncated={truncated}|total_mb={total_mb:.2}", !apply, found.len()));
    }
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let pid = std::process::id();
    let mut bak_dir = saved.join(format!("WukongBoost_CacheBackup_{ts}_{pid}"));
    let mut suffix = 0u32;
    loop {
        match fs::create_dir(&bak_dir) {
            Ok(()) => break,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && suffix < 100 => {
                suffix += 1;
                bak_dir = saved.join(format!("WukongBoost_CacheBackup_{ts}_{pid}_{suffix}"));
            }
            Err(e) => return Err(format!("mkdir {}: {e}", bak_dir.display())),
        }
    }
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(found.len());
    for (p, _) in found {
        if let Some(name) = p.file_name() {
            let dst = bak_dir.join(name);
            let mut last_err = None;
            for &delay_ms in &[0u64, 25, 50, 100, 200] {
                if delay_ms > 0 { std::thread::sleep(std::time::Duration::from_millis(delay_ms)); }
                match fs::rename(&p, &dst) {
                    Ok(()) => { last_err = None; break; }
                    Err(e) => { last_err = Some(e); }
                }
            }
            if let Some(e) = last_err {
                for (orig, backed) in moved.into_iter().rev() { let _ = fs::rename(backed, orig); }
                let _ = fs::remove_dir(&bak_dir);
                return Err(format!("move {}: {e}", p.display()));
            }
            moved.push((p, dst));
        }
    }
    Ok(format!("CACHE_REPAIR|dry_run=false|moved={}|truncated={truncated}|total_mb={total_mb:.2}|backup={}", moved.len(), bak_dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wukong_boost_core::{solve_wukong_boost_plan_for, GpuVendor, WukongBoostMode, WukongUpscaler};

    #[test]
    fn median3_and_roofline_cache_and_diff_work() {
        assert!((wb_median3(9.0, 2.0, 6.0) - 6.0).abs() < 1e-4);
        let a = WukongHostAudit { gpu_name: "Test GPU".to_string(), gpu_vendor: GpuVendor::Nvidia, vram_mb: 6144, ram_mb: 16384, display_w: 1920, display_h: 1080, display_hz: 60.0, ..Default::default() };
        let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        let diff = format_wukong_profile_diff(&a, &p);
        assert!(diff.contains("3D Pareto Hypervolume") && diff.contains("R11G11B10"));
    }

    #[test]
    fn repair_shader_cache_dry_run_and_reversible_move() {
        let dir = std::env::temp_dir().join(format!("wb_cache_rep_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let saved = dir.join("Saved");
        let cfg = saved.join("Config").join("Windows");
        fs::create_dir_all(&cfg).expect("mkdir");
        fs::write(saved.join("b1.upipelinecache"), vec![1u8; 4096]).expect("pso");
        let a = WukongHostAudit { config_dir: cfg, ..Default::default() };
        let dry = repair_wukong_shader_cache(&a, false).expect("dry");
        assert!(dry.contains("dry_run=true") && dry.contains("files=1"));
        assert!(saved.join("b1.upipelinecache").is_file());
        let real = repair_wukong_shader_cache(&a, true).expect("apply");
        assert!(real.contains("moved=1"));
        assert!(!saved.join("b1.upipelinecache").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn doctor_reports_all_10_signals() {
        let dir = std::env::temp_dir().join(format!("wb_doc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let a = WukongHostAudit { config_dir: dir.clone(), ram_mb: 16384, display_w: 1920, display_h: 1080, display_hz: 60.0, ..Default::default() };
        let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        let d = run_wukong_doctor(&a, &p);
        assert!(d.contains("[1]") && d.contains("[10]") && d.contains("[14]"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v300_combined_preflight_passes() {
        let a = crate::wukong_boost_core::probe_wukong_host();
        let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        let pre = run_wukong_combined_preflight(&a, &p);
        if cfg!(windows) {
            assert!(pre.all_ok, "preflight failed:\n{}", pre.summary);
            assert!(pre.lumen.ok && pre.lumen.energy_bounded && pre.lumen.zcbf_disoccl_ok);
        }
    }

    #[test]
    fn v310_cache_repair_guard_and_devkit_export() {
        let a = WukongHostAudit::default();
        assert!(repair_wukong_shader_cache_guarded(&a, true, true).is_err());
        let dir = std::env::temp_dir().join(format!("wb_devkit_v330_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let (root, cnt) = export_wukong_devkit_hyperpath_plugin(&dir).expect("export");
        assert_eq!(cnt, 23);
        assert!(root.join("WukongHyperPathMod.uplugin").is_file());
        assert!(root.join("Shaders").join("Private").join("HyperWukongLumenZonalDenoiser.usf").is_file());
        assert!(root.join("Shaders").join("Private").join("HyperWukongSweFluidCS.usf").is_file());
        assert!(root.join("Shaders").join("Private").join("HyperWukongSnowDeformCS.usf").is_file());
        assert!(root.join("Shaders").join("Private").join("HyperWukongFoliageClipmapCS.usf").is_file());
        assert!(root.join("Shaders").join("Private").join("HyperWukongSparseSmokeCS.usf").is_file());
        assert!(root.join("Shaders").join("Private").join("HyperWukongHairGroomCS.usf").is_file());
        assert!(root.join("Source").join("WukongHyperPathMod").join("Public").join("HyperWukongXpbdPhysics.h").is_file());
        assert!(root.join("Source").join("WukongHyperPathMod").join("Public").join("HyperWukongSweptCcd.h").is_file());
        assert!(root.join("Source").join("WukongHyperPathMod").join("Public").join("HyperWukongPluckerParry.h").is_file());
        assert!(root.join("Source").join("WukongHyperPathMod").join("Public").join("HyperWukongBalTritSleep.h").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v340_egraph_preflight_and_15_signal_doctor() {
        let dir = std::env::temp_dir().join(format!("wb_doc_v340_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let a = WukongHostAudit { config_dir: dir.clone(), ram_mb: 16384, display_w: 1920, display_h: 1080, display_hz: 60.0, throttle_ratio: Some(0.80), ..Default::default() };
        let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        let d = run_wukong_doctor(&a, &p);
        assert!(d.contains("15-Signal System Doctor") && d.contains("[15] E-Graph/Pareto:") && d.contains("Thermal=0.80x"));
        let diff = format_wukong_profile_diff(&a, &p);
        assert!(diff.contains("Thermal Sustained") && diff.contains("Nanite VSM LOD Lock") && diff.contains("Volumetric Clouds"));
        let pre = run_wukong_combined_preflight(&a, &p);
        assert!(pre.egraph_ok && pre.egraph_checked > 0 && pre.egraph_certified == pre.egraph_checked);
        assert!(pre.summary.contains("E-Graph Kernels: ok=true"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wukong_doctor_lfc_mpo_and_cross_pollinated_cvars() {
        use crate::wukong_boost_core::{
            solve_wukong_boost_plan_opts, WbChapterScene, WbSessionCalib, WbSolveOpts,
        };
        use crate::wukong_boost_hw::WbDisplayOutputInfo;
        let dir = std::env::temp_dir().join(format!("wb_lfc_mpo_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let a = WukongHostAudit {
            config_dir: dir.clone(),
            ram_mb: 16384,
            display_w: 1920,
            display_h: 1080,
            display_hz: 120.0,
            hdr10_active: true,
            all_displays: vec![
                WbDisplayOutputInfo { index: 0, width: 1920, height: 1080, exact_hz: 120.0, ..Default::default() },
                WbDisplayOutputInfo { index: 1, width: 1920, height: 1080, exact_hz: 60.0, ..Default::default() },
            ],
            session_calib: Some(WbSessionCalib {
                avg_fps: 60.0,
                p01_low_fps: 38.0,
                ..Default::default()
            }),
            ..Default::default()
        };
        let p = solve_wukong_boost_plan_opts(
            &a,
            &WbSolveOpts {
                chapter: WbChapterScene::Ch4WebbedHollow,
                tsr_turbo: true,
                ..Default::default()
            },
        );
        let d = run_wukong_doctor(&a, &p);
        assert!(d.contains("15-Signal System Doctor"));
        assert!(d.contains("[13] Flip/VRR/VRS2:"));
        assert!(d.contains("LFC_FLICKER"), "doctor missing LFC_FLICKER: {d}");
        assert!(d.contains("MixedHzMPO(60/120Hz)"), "doctor missing MixedHzMPO: {d}");
        assert!(p.tonemap_sharpen <= 0.25 && p.tonemap_sharpen > 0.0, "sharpen={}", p.tonemap_sharpen);
        assert!((p.tsr_flicker_max_luma - 2.5).abs() < 0.01);

        let eng = crate::wukong_boost_ini::patch_wukong_engine_ini("", &p);
        for req in [
            "r.RHICmdUseParallelAlgorithms=1",
            "r.RHICmdBufferWriteLocks=1",
            "r.Streaming.UseBackgroundThreadPool=1",
            "r.ShaderPipelineCache.BatchSize=50",
            "r.Streaming.NumStaticComponentsProcessedPerFrame=",
            "r.SkyAtmosphere.TransmittanceLUT.UseSmallFormat=",
            "r.Lumen.ScreenProbeGather.MaxRoughnessToEvaluateRoughSpecular=",
            "r.TranslucencyLightingVolumeDim=",
        ] {
            assert!(eng.contains(req), "missing Wukong CVar {req}");
        }
        assert!(!eng.contains("r.Lumen.ScreenProbeGather.ScreenTraces.HZBTraversal.FullResDepth="));
        assert!(!eng.contains("r.TSR.ShadingRejection.Flickering.MaxLuminance="));
        let scl = crate::wukong_boost_ini::build_wb_all_tier_scalability_ini(&p);
        assert!(scl.contains(&format!("r.TranslucencyLightingVolumeDim={}", p.translucency_vol_dim)));
        assert!(!scl.contains("r.TSR.ShadingRejection.Flickering.MaxLuminance="));

        let p_sw = crate::wukong_boost_core::solve_wukong_boost_plan_opts(
            &a,
            &WbSolveOpts {
                rt_mode: crate::wukong_boost_core::WbRtMode::SoftwarePt,
                ..Default::default()
            },
        );
        assert!(p_sw.lumen_radiosity_update >= 16, "rad_upd={}", p_sw.lumen_radiosity_update);
        assert!(p_sw.lumen_card_capture_factor >= 32.0, "cap_fac={}", p_sw.lumen_card_capture_factor);
        assert!(p_sw.lumen_card_texel_density >= 60.0, "tex_dens={}", p_sw.lumen_card_texel_density);
        let _ = fs::remove_dir_all(&dir);
    }
}
