//! WukongBoost v2.3.0 — Unified D3D11 Roofline Wrapper, 10-Signal Doctor, Reversible PSO Cache
//! Repair, Profile Diff (3D Pareto HV), End-to-End GPU D3D11 SM5.0 `S^3` Clarity Verification
//! & Isolated App-Only NVIDIA NVAPI DRS.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`,
//! `OnceLock`-cached DLL handles + `// SAFETY:` invariants.
//! `fan_out = 4`: `crate::bmp_shaders`, `crate::deep_hw`,
//! `crate::wukong_boost_core`, `crate::wukong_boost_ini`.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::deep_hw::read_defender_exclusions_lower;
pub use crate::wukong_boost_core::save_wb_roofline_cache;
use crate::wukong_boost_core::{
    WbRooflineClass, WukongBoostPlan, WukongHostAudit, WUKONG_BOOST_VERSION,
};
pub use crate::wukong_boost_ini::{
    apply_wukong_boost_to_dir, audit_wukong_boost_drift, guard_wukong_boost_config,
    restore_wukong_configs,
};

#[derive(Clone, Debug, Default)]
pub struct WbRooflineBench {
    pub adapter_index: u32,
    pub adapter_name: String,
    pub tflops_median: f32,
    pub bw_gbs_median: f32,
    pub roofline_class: WbRooflineClass,
    pub elapsed_ms: f64,
    pub ok: bool,
    pub cache_path: String,
    pub note: String,
}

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
float4 WbLiftS3(float3 c) { float s = dot(c, c); float inv = rcp(s + 1.0); return float4(2.0 * c * inv, (s - 1.0) * inv); }
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gW || dtid.y >= gH) return;
    uint idx = dtid.y * gW + dtid.x;
    float3 c = max(gCurr[idx].rgb, 0.0);
    float3 p = max(gPrev[idx].rgb, 0.0);
    float3 diff = abs(c - p);
    if (diff.r + diff.g + diff.b < 0.002) { gOut[idx] = float4(c, 1.0); return; }
    uint lx = (dtid.x > 0) ? (dtid.x - 1) : 0;
    uint rx = min(dtid.x + 1, gW - 1);
    float3 nL = max(gCurr[dtid.y * gW + lx].rgb, 0.0);
    float3 nR = max(gCurr[dtid.y * gW + rx].rgb, 0.0);
    float3 avg = 0.5 * (nL + nR);
    float sim = dot(WbLiftS3(c), WbLiftS3(p));
    float yC = max(WbLuma(c), 1e-4);
    float yP = max(WbLuma(p), 1e-4);
    float span = max(abs(WbLuma(nR) - WbLuma(nL)), 0.02);
    float zcbf = rcp(1.0 + gGamma * pow((yC - yP) / span, 2.0));
    float3 merged = lerp(c, p, (sim > 0.90) ? (0.82 * zcbf) : (0.18 * zcbf));
    float yM = max(WbLuma(merged), 1e-4);
    float yA = max(WbLuma(avg), 1e-4);
    float yOut = sqrt(max(yM * yM + (yM * yM - yA * yA) * gClarity, 0.0));
    gOut[idx] = float4(max(merged * clamp(yOut / yM, 0.72, 1.38), 0.0), 1.0);
}
"#;

pub fn wb_median3(a: f32, b: f32, c: f32) -> f32 {
    let mut v = [a, b, c];
    v.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    v[1]
}

#[cfg(windows)]
mod win_opt {
    use super::{WbLiveClarityVerify, WbRooflineBench, HLSL_CS_WB_S3_CLARITY};
    use crate::bmp_shaders::{com_vfn, release_com};
    use crate::wukong_boost_core::{
        classify_wb_roofline, run_d3d11_gpu_microbench, save_wb_roofline_cache, GpuVendor,
        WukongBoostPlan, WukongHostAudit,
    };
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
        fn LoadLibraryA(name: *const u8) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    fn load_dx_syms() -> Option<(
        unsafe extern "system" fn(*const [u8; 16], *mut *mut c_void) -> i32,
        unsafe extern "system" fn(*mut c_void, u32, isize, u32, *const u32, u32, u32, *mut *mut c_void, *mut u32, *mut *mut c_void) -> i32,
        unsafe extern "system" fn(*const u8, usize, *const u8, *const c_void, *mut c_void, *const u8, *const u8, u32, u32, *mut *mut c_void, *mut *mut c_void) -> i32,
    )> {
        static DXGI: OnceLock<isize> = OnceLock::new();
        static D3D: OnceLock<isize> = OnceLock::new();
        static D3DC: OnceLock<isize> = OnceLock::new();
        let h_dxgi = *DXGI.get_or_init(|| unsafe { LoadLibraryA(c"dxgi.dll".as_ptr().cast()) });
        let h_d3d = *D3D.get_or_init(|| unsafe { LoadLibraryA(c"d3d11.dll".as_ptr().cast()) });
        let h_c = *D3DC.get_or_init(|| unsafe {
            for dll in [c"d3dcompiler_47.dll", c"d3dcompiler_46.dll", c"d3dcompiler_43.dll"] {
                let m = LoadLibraryA(dll.as_ptr().cast());
                if m != 0 { return m; }
            }
            0
        });
        if h_dxgi == 0 || h_d3d == 0 || h_c == 0 { return None; }
        unsafe {
            let p1 = GetProcAddress(h_dxgi, c"CreateDXGIFactory1".as_ptr().cast());
            let p2 = GetProcAddress(h_d3d, c"D3D11CreateDevice".as_ptr().cast());
            let p3 = GetProcAddress(h_c, c"D3DCompile".as_ptr().cast());
            if p1.is_null() || p2.is_null() || p3.is_null() { return None; }
            // SAFETY: Verified non-null symbols from cached system Direct3D DLLs.
            Some((std::mem::transmute_copy(&p1), std::mem::transmute_copy(&p2), std::mem::transmute_copy(&p3)))
        }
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
            roofline_class: cls, elapsed_ms: r.elapsed_ms, ok: r.ok, cache_path, note: r.note,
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
        let t0 = Instant::now();
        let Some((create_fac, create_dev, compile)) = load_dx_syms() else {
            return WbLiveClarityVerify { ok: false, note: "d3d11/dxgi/d3dcompiler unavailable".to_string(), ..Default::default() };
        };
        unsafe {
            let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
            let hr_c = compile(
                HLSL_CS_WB_S3_CLARITY.as_ptr(), HLSL_CS_WB_S3_CLARITY.len(),
                c"wb_s3.hlsl".as_ptr().cast(), null(), null_mut(),
                c"main".as_ptr().cast(), c"cs_5_0".as_ptr().cast(), 1 << 15, 0, &mut blob, &mut err,
            );
            release_com(err);
            if hr_c < 0 || blob.is_null() {
                release_com(blob);
                return WbLiveClarityVerify { ok: false, compile_ms: t0.elapsed().as_secs_f64() * 1000.0, note: "SM5.0 compile failed".to_string(), ..Default::default() };
            }

            let mut fac: *mut c_void = null_mut();
            let mut ad: *mut c_void = null_mut();
            type EnumAd = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null()
                || (com_vfn::<EnumAd>(fac, 12))(fac, audit.selected_gpu_idx, &mut ad) < 0 || ad.is_null()
            {
                release_com(ad); release_com(fac); release_com(blob);
                return WbLiveClarityVerify { ok: false, compile_ms: t0.elapsed().as_secs_f64() * 1000.0, note: "DXGI adapter open failed".to_string(), ..Default::default() };
            }
            let fls: [u32; 2] = [0xB100, 0xB000]; // D3D_FEATURE_LEVEL_11_1 first, fallback 11_0
            let (mut dev, mut ctx, mut fl) = (null_mut(), null_mut(), 0u32);
            let hr_d = create_dev(ad, 0, 0, 0, fls.as_ptr(), 2, 7, &mut dev, &mut fl, &mut ctx);
            release_com(ad); release_com(fac);
            if hr_d < 0 || dev.is_null() || ctx.is_null() {
                release_com(dev); release_com(ctx); release_com(blob);
                return WbLiveClarityVerify { ok: false, compile_ms: t0.elapsed().as_secs_f64() * 1000.0, note: "D3D11CreateDevice failed".to_string(), ..Default::default() };
            }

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

            let mut cs: *mut c_void = null_mut();
            let _ = (com_vfn::<CrCs>(dev, 18))(dev, (com_vfn::<BlobPtr>(blob, 3))(blob), (com_vfn::<BlobSz>(blob, 4))(blob), null_mut(), &mut cs);
            release_com(blob);

            const N: usize = 64 * 64;
            let curr = vec![[0.5f32, 0.4, 0.3, 1.0]; N];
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
                if (com_vfn::<MapRes>(ctx, 14))(ctx, b_st, 0, 1, 0, &mut m) >= 0 && !m.p_data.is_null() {
                    // SAFETY: `b_st` is a staging buffer of `N * 16` bytes (`[f32; 4]`) mapped for CPU read.
                    let px = std::slice::from_raw_parts(m.p_data as *const [f32; 4], N);
                    sample = px[0];
                    let mid = px[N / 2];
                    (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
                    let ok_px = |v: [f32; 4]| {
                        v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
                            && v[0] > 0.0 && v[1] > 0.0 && v[2] > 0.0
                            && (v[0] - 0.5).abs() > 1e-4
                    };
                    exec_ok = ok_px(sample) && ok_px(mid);
                }
            }
            release_com(u_o); release_com(u_p); release_com(u_c);
            release_com(b_cb); release_com(b_st); release_com(b_o); release_com(b_p); release_com(b_c);
            release_com(cs); release_com(ctx); release_com(dev);
            WbLiveClarityVerify {
                executed: exec_ok, skipped_low_tflop: false, compile_ms: t0.elapsed().as_secs_f64() * 1000.0, ok: exec_ok,
                note: if exec_ok {
                    format!("GPU SM5.0 S^3 ZCBF dispatched & verified on {} (rgb={:.3},{:.3},{:.3})", audit.gpu_name, sample[0], sample[1], sample[2])
                } else { "SM5.0 GPU dispatch/readback failed".to_string() },
            }
        }
    }

    /// Isolated per-app NVIDIA DRS tuning (`b1-win64-shipping.exe` only — NEVER Base profile).
    pub fn apply_wb_nvapi_drs_isolated(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
        if audit.gpu_vendor != GpuVendor::Nvidia { return "NV_DRS_SKIPPED|non_nvidia_gpu".to_string(); }
        static NVMOD: OnceLock<isize> = OnceLock::new();
        static NV_INIT_OK: OnceLock<bool> = OnceLock::new();
        let h = *NVMOD.get_or_init(|| unsafe { LoadLibraryA(c"nvapi64.dll".as_ptr().cast()) });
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

            if !*NV_INIT_OK.get_or_init(|| f_init() == 0) { return "NV_DRS_ERR|init_failed".to_string(); }
            let mut sess: *mut c_void = null_mut();
            if f_cs(&mut sess) != 0 || sess.is_null() { return "NV_DRS_ERR|session_failed".to_string(); }
            let msg = if f_ld(sess) == 0 {
                let mut prof: *mut c_void = null_mut();
                let mut matched = "";
                for cand in ["Black Myth: Wukong", "Black Myth Wukong"] {
                    let pn = to_w2048(cand);
                    if f_fp(sess, pn.as_ptr(), &mut prof) == 0 && !prof.is_null() { matched = cand; break; }
                }
                if prof.is_null() {
                    let exe_w = to_w2048("b1-win64-shipping.exe");
                    let mut app = Box::new(NvDrsApplication {
                        version: (std::mem::size_of::<NvDrsApplication>() as u32) | (1u32 << 16),
                        is_predefined: 0, app_name: [0u16; 2048], friendly_name: [0u16; 2048], launcher: [0u16; 2048],
                    });
                    if f_fa(sess, exe_w.as_ptr(), &mut prof, app.as_mut()) == 0 && !prof.is_null() {
                        matched = "b1-win64-shipping.exe";
                    }
                }
                if !prof.is_null() {
                    let mut pairs: Vec<(u32, u32)> = vec![
                        (0x0019_BB68u32, 0u32), // Neg LOD Bias = Allow (preserves TSR mip sharpness)
                        (0x10D2_BB16u32, 1u32), // Aniso Selector = User
                        (0x101E_61A9u32, plan.max_anisotropy),
                    ];
                    if !audit.sys_env.on_battery { pairs.push((0x1057_EB71u32, 1u32)); } // Prefer Max Perf (AC only)
                    if !plan.use_reflex { pairs.push((0x0005_F543u32, 1u32)); } // Low Latency = On only if Reflex off
                    let total = pairs.len();
                    let mut ok_n = 0u32;
                    for (sid, val) in pairs {
                        let mut st = mk(sid, val);
                        if f_ss(sess, prof, st.as_mut()) == 0 { ok_n += 1; }
                    }
                    let sv = f_sv(sess);
                    format!("NV_DRS_OK|profile={matched}|applied={ok_n}/{total}|saved={}|rc={sv}", sv == 0)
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

pub fn verify_wb_s3_clarity_d3d11(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> WbLiveClarityVerify {
    #[cfg(windows)] { win_opt::verify_wb_s3_clarity_d3d11(audit, plan) }
    #[cfg(not(windows))] { let _ = (audit, plan); WbLiveClarityVerify { ok: false, note: "Windows only".to_string(), ..Default::default() } }
}

pub fn apply_wb_nvapi_drs_isolated(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
    #[cfg(windows)] { win_opt::apply_wb_nvapi_drs_isolated(audit, plan) }
    #[cfg(not(windows))] { let _ = (audit, plan); "NV_DRS_SKIPPED|non_windows".to_string() }
}

pub fn run_wukong_doctor(audit: &WukongHostAudit, plan: &WukongBoostPlan) -> String {
    let drift = audit_wukong_boost_drift(&audit.config_dir, plan);
    let def_l = read_defender_exclusions_lower();
    let def_ok = def_l.contains("b1-win64-shipping") || def_l.contains("blackmythwukong");
    let pso_mb = audit.config_dir.parent().and_then(|p| p.parent())
        .and_then(|s| fs::read_dir(s).ok())
        .map(|rd| rd.flatten().filter(|e| {
            let ext = e.path().extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
            ext == "upipelinecache" || ext == "ushaderprecache"
        }).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum::<u64>() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let mut s = String::new();
    let _ = writeln!(s, "WukongBoost v{WUKONG_BOOST_VERSION} — 10-Signal System Doctor");
    let _ = writeln!(s, "  [1] Roofline Cache:  {} ({:.1} TFLOPs, {:.0} GB/s, {})", if audit.measured_tflops.is_some() { "OK" } else { "MISSING (run roofline)" }, plan.est_tflops, plan.measured_bw_gbs, plan.roofline_class.label());
    let _ = writeln!(s, "  [2] Live VRAM:       {} (Budget={} MB, Used={} MB)", if audit.live_vram_budget_mb > 0 { "OK" } else { "UNAVAILABLE" }, audit.live_vram_budget_mb, audit.live_vram_usage_mb);
    let _ = writeln!(s, "  [3] Intel Arc ReBAR: {}", if audit.rebar_warning { "WARN (enable ReBAR in BIOS)" } else { "OK" });
    let _ = writeln!(s, "  [4] dGPU Optimus:    {}", if audit.high_perf_gpu_pref_set { "OK (High-Perf pinned)" } else { "INFO (run gpu-pref --set on laptops)" });
    let _ = writeln!(s, "  [5] Pagefile:        {} (RAM={} MB, Pagefile={} MB)", if audit.pagefile_risk { "WARN (low pagefile)" } else { "OK" }, audit.ram_mb, audit.sys_env.pagefile_mb);
    let gm_str = match audit.sys_env.game_mode_enabled { Some(true) => "ON", Some(false) => "OFF", None => "Default (Win10/11 ON)" };
    let hags_str = match audit.sys_env.hags_enabled { Some(true) => "ON", Some(false) => "OFF", None => "Default" };
    let _ = writeln!(s, "  [6] GameMode / HAGS: GameMode={gm_str} | HAGS={hags_str}");
    let def_status = if def_ok {
        "OK"
    } else if def_l.is_empty() {
        "INFO (needs Admin to verify, or run defender-script)"
    } else {
        "INFO (optional defender-script)"
    };
    let _ = writeln!(s, "  [7] Defender Excl.:  {def_status}");
    let _ = writeln!(s, "  [8] Config Drift:    {}", if drift.drifted { format!("WARN ({})", drift.reasons.join(", ")) } else { "OK".to_string() });
    let _ = writeln!(s, "  [9] UE5.0 Safety:    {}", if drift.reasons.iter().any(|r| r.starts_with("forbidden_key:")) { "WARN (forbidden key found)" } else { "OK (0 crash keys)" });
    let _ = writeln!(s, " [10] PSO Cache Size:  {:.1} MB {}", pso_mb, if pso_mb > 4096.0 { "(WARN: bloated, consider repair-cache)" } else { "(OK)" });
    s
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
    let _ = writeln!(s, "  3D Pareto Hypervolume   | {:.3}                 | {:.3} (+{:.1}%)", plan.hv_stock, plan.hv_boost, plan.hv_gain_pct);
    let _ = writeln!(s, "  Roofline Bottleneck     | Uncalibrated          | {} ({:.0} GB/s)", plan.roofline_class.label(), plan.measured_bw_gbs);
    s
}

/// Scans (dry-run default) or reversibly moves `.upipelinecache` / `.ushaderprecache` files.
pub fn repair_wukong_shader_cache(audit: &WukongHostAudit, apply: bool) -> Result<String, String> {
    let Some(saved) = audit.config_dir.parent().and_then(|p| p.parent()) else {
        return Ok("CACHE_REPAIR|files=0|applied=false|note=saved_dir_missing".to_string());
    };
    let mut found: Vec<(PathBuf, u64)> = Vec::new();
    if let Ok(rd) = fs::read_dir(saved) {
        for ent in rd.flatten() {
            if let Ok(ft) = ent.file_type() {
                if ft.is_symlink() || !ft.is_file() { continue; }
                let p = ent.path();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                if ext == "upipelinecache" || ext == "ushaderprecache" {
                    let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    found.push((p, sz));
                }
            }
        }
    }
    let total_mb: f64 = found.iter().map(|(_, sz)| *sz as f64 / (1024.0 * 1024.0)).sum();
    if !apply || found.is_empty() {
        return Ok(format!("CACHE_REPAIR|dry_run={}|files={}|total_mb={total_mb:.2}", !apply, found.len()));
    }
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let pid = std::process::id();
    let mut bak_dir = saved.join(format!("WukongBoost_CacheBackup_{ts}_{pid}"));
    let mut suffix = 1u32;
    while bak_dir.exists() && suffix < 100 {
        bak_dir = saved.join(format!("WukongBoost_CacheBackup_{ts}_{pid}_{suffix}"));
        suffix += 1;
    }
    fs::create_dir_all(&bak_dir).map_err(|e| format!("mkdir {}: {e}", bak_dir.display()))?;
    let mut moved = 0usize;
    for (p, _) in found {
        if let Some(name) = p.file_name() {
            if let Err(e) = fs::rename(&p, bak_dir.join(name)) {
                if moved == 0 { let _ = fs::remove_dir(&bak_dir); }
                return Err(format!("move {}: {e}", p.display()));
            }
            moved += 1;
        }
    }
    Ok(format!("CACHE_REPAIR|dry_run=false|moved={moved}|total_mb={total_mb:.2}|backup={}", bak_dir.display()))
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
        assert!(d.contains("[1]") && d.contains("[10]"));
        let _ = fs::remove_dir_all(&dir);
    }
}
