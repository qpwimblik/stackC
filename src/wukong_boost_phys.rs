//! WukongBoost v3.3.0 — Cross-Vendor 64-Bit Physics Suite (Cape/Fur Cloth, Fluids, Snow, CCD, Motors, Multigrid, Sleep, Plucker):
//! 1. Live D3D11 SM5.0 Graph-Colored Conflict-Free XPBD + ZCBF Barrier Verifier
//!    (3-iteration persistent `gLambda` CPU+GPU parity, `LOAD_LIBRARY_SEARCH_SYSTEM32`)
//! 2. Live D3D11 SM5.0 Shallow-Water Equation (SWE) Wake & Ripple Verifier (32x32 ping-pong)
//! 3. Live D3D11 SM5.0 Combined Snow/Sand Depression + Curl-Wind Foliage + Shockwave Verifier
//! 4. `O(N)` Morton-23 Spatial-Hash Broadphase Exact Recall Verifier
//! 5. Analytical `HfTSplineSoA` Swept-CCD (`SweptTube`) & 240 Hz Decoupled Clock Verifier
//! 6. `PGA3D` (`Cl+(3,0,1)`) Catto 3x3 Implicit Gyro Stability & `ScLERP` Midpoint Verifier
//! 7. Sparse 4x4x4 Morton-23 `HfBrickField` Multigrid + `BalTrit64` Air-Skip + 35x Fur/Hair Fiber
//! 8. `XpbdWorld` `BalTrit64` 3-State Island Sleeping + Analytic `SweptTube` Contact
//! 9. Zero-Trig `PluckerLine3D` Staff Parry/Clash + 8-Wide AVX2+FMA Motor/Quadric Parity
//! 10. Optional Non-Fatal Persistent CUDA Graph XPBD + Broadphase + Sparse Fluid Probe (NVIDIA only)
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, zero DLL injection.
//! `fan_out = 6`: `crate::deep_entropy_stream`, `crate::hf_pga3d`, `crate::hf_physics_nextgen`,
//! `crate::hf_physics_xpbd`, `crate::ue5_boost_stoch`, `crate::wukong_boost_core`.

use std::fmt::Write as _;
use std::time::Instant;

use crate::hf_pga3d::{PgaMotor3D, PluckerLine3D, ProjQuadric3D};
use crate::hf_physics_nextgen::{
    color_xpbd_constraints, morton23_broadphase_contacts, swept_ccd_vs_tsplines,
    ColoredXpbdBatches, FieldController, FieldControllerKind, FixedStepPhysicsClock,
    HfParticulateField, HfTSplineSoA, NarrowBandBrickPool, PersistentXpbdCudaPipeline,
    TSplinePatchKind, HF_FIBER_ANISO_LUT,
};
use crate::hf_physics_xpbd::{HfBrickField, XpbdWorld};
#[cfg(windows)]
pub(crate) use crate::wukong_boost_core::{com_vfn, release_com};
use crate::wukong_boost_core::{GpuVendor, WukongHostAudit, WUKONG_BOOST_VERSION};

#[derive(Clone, Debug, Default)]
pub struct WbXpbdVerify {
    pub adapter_index: u32,
    pub adapter_name: String,
    pub ok: bool,
    pub vertices: usize,
    pub constraints: usize,
    pub color_batches: usize,
    pub spillover: usize,
    pub max_abs_diff: f32,
    pub zcbf_bounded: bool,
    pub cpu_ms: f64,
    pub gpu_ms: f64,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct WbSweFluidVerify {
    pub ok: bool,
    pub all_finite: bool,
    pub max_height: f32,
    pub spread_delta: f32,
    pub gpu_ms: f64,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct WbSnowFoliageVerify {
    pub ok: bool,
    pub all_finite: bool,
    pub max_bend: f32,
    pub max_imprint: f32,
    pub gpu_ms: f64,
    pub note: String,
}

#[cfg(windows)]
pub(crate) struct WbPhysicsGpuSuite {
    pub xpbd: WbXpbdVerify,
    pub swe: WbSweFluidVerify,
    pub snow_foliage: WbSnowFoliageVerify,
}

#[derive(Clone, Debug, Default)]
pub struct WbPhysicsPreflightReport {
    pub xpbd_verify: WbXpbdVerify,
    pub swe_verify: WbSweFluidVerify,
    pub snow_verify: WbSnowFoliageVerify,
    pub morton_contacts: usize,
    pub morton_recall_exact: bool,
    pub morton_ms: f64,
    pub ccd_hit_ok: bool,
    pub ccd_t: f32,
    pub clock_ok: bool,
    pub clock_drift_ms: f64,
    pub pga_study_err: f32,
    pub pga_norm_err: f32,
    pub pga_gyro_energy_ok: bool,
    pub pga_sclerp_ok: bool,
    pub multigrid_ok: bool,
    pub multigrid_div_before: f32,
    pub multigrid_div_after: f32,
    pub narrow_air_skip_pct: f32,
    pub fiber_aniso_max: f32,
    pub sleep_tube_ok: bool,
    pub xpbd_sleep_pct: f32,
    pub tube_contact_dist: f32,
    pub plucker_simd_ok: bool,
    pub plucker_parry_dist: f32,
    pub simd8_max_err: f32,
    pub cuda_probed: bool,
    pub cuda_ok: bool,
    pub cuda_substep_ms: f32,
    pub cuda_bp_recall_pct: f32,
    pub cuda_sparse_fluid_ms: f32,
    pub avx2_fma: bool,
    pub all_ok: bool,
    pub summary: String,
}

/// Cross-vendor SM5.0 HLSL: 32x32 Shallow-Water Equation (SWE) wake & ripple ping-pong solver.
pub const HLSL_CS_WB_SWE_FLUID_SM5: &str = r#"
RWStructuredBuffer<float4> gPrev : register(u0); // (height, vx, vy, foam)
RWStructuredBuffer<float4> gOut  : register(u1);
cbuffer SweParams : register(b0) {
    uint gW;
    uint gH;
    float gDt;
    float gCellSize;
};
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gW || dtid.y >= gH) return;
    int x = (int)dtid.x;
    int y = (int)dtid.y;
    int mx = (int)gW - 1;
    int my = (int)gH - 1;
    uint idx = dtid.y * gW + dtid.x;
    float4 C = gPrev[idx];
    float4 L = gPrev[(uint)y * gW + (uint)clamp(x - 1, 0, mx)];
    float4 R = gPrev[(uint)y * gW + (uint)clamp(x + 1, 0, mx)];
    float4 D = gPrev[(uint)clamp(y - 1, 0, my) * gW + (uint)x];
    float4 U = gPrev[(uint)clamp(y + 1, 0, my) * gW + (uint)x];
    float4 Base = lerp(C, 0.25 * (L + R + D + U), 0.15);
    float cs = max(gCellSize, 0.05);
    float inv2Dx = 0.5 / cs;
    float dhDx = (R.x - L.x) * inv2Dx;
    float dhDy = (U.x - D.x) * inv2Dx;
    float divV = ((R.y - L.y) + (U.z - D.z)) * inv2Dx;
    float keep = exp(-0.55 * gDt);
    float2 v = (Base.yz - 9.81 * float2(dhDx, dhDy) * gDt) * keep;
    float vMax = 0.45 * cs / max(gDt, 1e-4);
    float vLen = length(v);
    if (vLen > vMax) v *= (vMax / vLen);
    float h = (Base.x - divV * gDt * max(1.0 + Base.x, 0.25)) * keep;
    float foam = saturate(Base.w * exp(-1.5 * gDt) + max(0.0, -divV) * gDt * 0.65);
    gOut[idx] = float4(clamp(h, -0.8, 0.8), v.x, v.y, foam);
}
"#;

/// Cross-vendor SM5.0 HLSL: Combined Snow/Sand Depression + Curl-Wind Foliage + Staff Shockwave CS.
pub const HLSL_CS_WB_SNOW_FOLIAGE_SM5: &str = r#"
RWStructuredBuffer<float4> gPrev : register(u0); // (bend_x, bend_y, snow_imprint, shockwave)
RWStructuredBuffer<float4> gOut  : register(u1);
cbuffer SnowFolParams : register(b0) {
    uint gW;
    uint gH;
    float gDt;
    float gTime;
};
float2 WbCurlWind(float2 wp, float t) {
    float a = sin(wp.x * 0.17 + t * 1.1) * cos(wp.y * 0.13 - t * 0.8);
    float dx = 0.17 * cos(wp.x * 0.17 + t * 1.1) * cos(wp.y * 0.13 - t * 0.8);
    float dy = -0.13 * sin(wp.x * 0.17 + t * 1.1) * sin(wp.y * 0.13 - t * 0.8);
    return float2(dy, -dx) * (0.65 * (0.8 + 0.2 * a));
}
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gW || dtid.y >= gH) return;
    uint idx = dtid.y * gW + dtid.x;
    float4 prev = gPrev[idx];
    float2 localXY = (float2(dtid.xy) - float2(gW, gH) * 0.5) * 0.25;
    float recover = exp(-4.0 * gDt);
    float2 bend = lerp(WbCurlWind(localXY, gTime), prev.xy, recover);
    float snowImp = prev.z * exp(-0.08 * gDt);
    float shock = prev.w * exp(-3.0 * gDt);
    float2 capCenter = float2(0.0, 0.0);
    float capRadius = 1.10;
    float2 delta = localXY - capCenter;
    float dist = length(delta);
    if (dist < capRadius) {
        float w = 1.0 - dist / capRadius;
        float2 dir = (dist > 1e-4) ? (delta / dist) : float2(1.0, 0.0);
        bend += dir * (w * 0.85);
        snowImp = max(snowImp, w * 0.72);
        shock = max(shock, w * 0.55);
    }
    float bLen = length(bend);
    if (bLen > 1.0) bend /= bLen;
    gOut[idx] = float4(bend, clamp(snowImp, 0.0, 1.0), clamp(shock, 0.0, 1.0));
}
"#;

/// Cross-vendor SM5.0 HLSL: Conflict-Free Graph-Colored XPBD cape/cloth solver with persistent
/// Lagrange multiplier `gLambda` and monotonic full-delta ZCBF barrier scaling.
pub const HLSL_CS_WB_XPBD_COLOR_SM5: &str = r#"
struct XpbdEdge {
    uint i;
    uint j;
    float rest;
    float comp;
};
RWStructuredBuffer<float4> gPosW    : register(u0);
RWStructuredBuffer<XpbdEdge> gEdges : register(u1);
RWStructuredBuffer<float> gLambda   : register(u2);
cbuffer XpbdParams : register(b0) {
    uint gEdgeOff;
    uint gEdgeCount;
    float gInvH2;
    float gZcbfGamma;
};
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gEdgeCount) return;
    uint ei = gEdgeOff + dtid.x;
    XpbdEdge e = gEdges[ei];
    float4 pi = gPosW[e.i];
    float4 pj = gPosW[e.j];
    float wsum = pi.w + pj.w;
    if (wsum <= 0.0) return;
    float3 d = pj.xyz - pi.xyz;
    float len = max(length(d), 1e-6);
    float corr = clamp(len - e.rest, -1e6, 1e6);
    float alpha = max(e.comp, 0.0) * gInvH2;
    float lam = gLambda[ei];
    float dLamRaw = -(corr + alpha * lam) / (wsum + alpha);
    float dLam = (gZcbfGamma > 0.0) ? (dLamRaw * rcp(1.0 + gZcbfGamma * corr * corr)) : dLamRaw;
    gLambda[ei] = lam + dLam;
    float scale = dLam / len;
    pi.xyz -= d * (pi.w * scale);
    pj.xyz += d * (pj.w * scale);
    gPosW[e.i] = pi;
    gPosW[e.j] = pj;
}
"#;

fn build_cape_fixture() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, ColoredXpbdBatches) {
    const N: usize = 24;
    let count = N * N;
    let mut px = Vec::with_capacity(count);
    let mut py = Vec::with_capacity(count);
    let mut pz = Vec::with_capacity(count);
    let mut w = Vec::with_capacity(count);
    for r in 0..N {
        for c in 0..N {
            let stretch = if r == 0 { 1.0 } else { 1.0 + 0.08 * (r as f32 / N as f32) };
            px.push(c as f32 * 0.10);
            py.push(-(r as f32) * 0.10 * stretch);
            pz.push(((r * 7 + c * 13) % 5) as f32 * 0.015);
            w.push(if r == 0 { 0.0 } else { 1.0 });
        }
    }
    let mut raw: Vec<(usize, usize, f32, f32)> = Vec::new();
    for r in 0..N {
        for c in 0..N {
            let id = r * N + c;
            if c + 1 < N { raw.push((id, id + 1, 0.10, 0.002)); }
            if r + 1 < N { raw.push((id, id + N, 0.10, 0.002)); }
        }
    }
    let colored = color_xpbd_constraints(count, &raw);
    (px, py, pz, w, colored)
}

#[cfg(windows)]
mod win_wb_phys {
    use super::{
        build_cape_fixture, com_vfn, release_com, WbPhysicsGpuSuite, WbSnowFoliageVerify,
        WbSweFluidVerify, WbXpbdVerify, HLSL_CS_WB_SNOW_FOLIAGE_SM5, HLSL_CS_WB_SWE_FLUID_SM5,
        HLSL_CS_WB_XPBD_COLOR_SM5,
    };
    use crate::hf_physics_nextgen::XpbdEdgeGpu;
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
    struct XpbdParams { edge_off: u32, edge_count: u32, inv_h2: f32, zcbf_gamma: f32 }

    fn load_dx_syms() -> Option<(
        crate::wukong_boost_core::FnCreateDxgiFactory1,
        crate::wukong_boost_core::FnD3d11CreateDevice,
        crate::wukong_boost_core::FnD3dCompile,
    )> {
        crate::wukong_boost_core::load_dx_syms()
    }

    pub fn verify_xpbd_sm5_on_device(dev: *mut c_void, ctx: *mut c_void, adapter_idx: u32, adapter_name: &str) -> WbXpbdVerify {
        let (px0, py0, pz0, w0, colored) = build_cape_fixture();
        let n_verts = px0.len();
        let n_batches = colored.batches.len();
        let spillover = colored.spillover.len();
        let total_constraints: usize = colored.batches.iter().map(|b| b.len()).sum::<usize>() + spillover;
        const VERIFY_ITERS: usize = 3;
        let inv_h2: f32 = 120.0 * 120.0;

        let mut flat_edges: Vec<XpbdEdgeGpu> = Vec::with_capacity(total_constraints);
        let mut slices: Vec<(u32, u32)> = Vec::with_capacity(n_batches + spillover);
        for b in &colored.batches {
            if !b.is_empty() {
                let off = flat_edges.len() as u32;
                flat_edges.extend_from_slice(b);
                slices.push((off, b.len() as u32));
            }
        }
        for e in &colored.spillover {
            let off = flat_edges.len() as u32;
            flat_edges.push(*e);
            slices.push((off, 1));
        }

        let mut cpu_px = px0.clone();
        let mut cpu_py = py0.clone();
        let mut cpu_pz = pz0.clone();
        let mut cpu_lam = vec![0.0f32; flat_edges.len()];
        let tc0 = Instant::now();
        for _ in 0..VERIFY_ITERS {
            for &(off, cnt) in &slices {
                for k in 0..cnt {
                    let ei = (off + k) as usize;
                    let e = flat_edges[ei];
                    let (i, j) = (e.i as usize, e.j as usize);
                    let (w1, w2) = (w0[i], w0[j]);
                    let wsum = w1 + w2;
                    if wsum <= 0.0 { continue; }
                    let dx = cpu_px[j] - cpu_px[i];
                    let dy = cpu_py[j] - cpu_py[i];
                    let dz = cpu_pz[j] - cpu_pz[i];
                    let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                    let corr = len - e.rest;
                    let alpha = e.compliance.max(0.0) * inv_h2;
                    let lam = cpu_lam[ei];
                    let d_lam = -(corr + alpha * lam) / (wsum + alpha);
                    cpu_lam[ei] = lam + d_lam;
                    let scale = d_lam / len;
                    cpu_px[i] -= dx * (w1 * scale); cpu_py[i] -= dy * (w1 * scale); cpu_pz[i] -= dz * (w1 * scale);
                    cpu_px[j] += dx * (w2 * scale); cpu_py[j] += dy * (w2 * scale); cpu_pz[j] += dz * (w2 * scale);
                }
            }
        }
        let cpu_ms = tc0.elapsed().as_secs_f64() * 1000.0;

        let Some((_, _, compile)) = load_dx_syms() else {
            return WbXpbdVerify {
                adapter_index: adapter_idx, adapter_name: adapter_name.to_string(),
                vertices: n_verts, constraints: total_constraints, color_batches: n_batches,
                spillover, cpu_ms, note: "d3dcompiler unavailable".to_string(), ..Default::default()
            };
        };

        let pos_w_init: Vec<[f32; 4]> = (0..n_verts).map(|i| [px0[i], py0[i], pz0[i], w0[i]]).collect();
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
            type UpdateSubres = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const c_void, u32, u32);
            type MapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut MappedSubres) -> i32;
            type UnmapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);

            static XPBD_DXBC: OnceLock<Option<Vec<u8>>> = OnceLock::new();
            let cached_dxbc = XPBD_DXBC.get_or_init(|| {
                let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
                let hr_c = compile(
                    HLSL_CS_WB_XPBD_COLOR_SM5.as_ptr(), HLSL_CS_WB_XPBD_COLOR_SM5.len(),
                    c"wb_xpbd_color_sm5.hlsl".as_ptr().cast(), null(), null_mut(),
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
            let Some(dxbc) = cached_dxbc.as_deref() else {
                return WbXpbdVerify {
                    adapter_index: adapter_idx, adapter_name: adapter_name.to_string(),
                    vertices: n_verts, constraints: total_constraints, color_batches: n_batches,
                    spillover, cpu_ms, note: "SM5.0 XPBD compile failed".to_string(), ..Default::default()
                };
            };

            let mut cs: *mut c_void = null_mut();
            let _ = (com_vfn::<CrCs>(dev, 18))(dev, dxbc.as_ptr().cast(), dxbc.len(), null_mut(), &mut cs);
            let bd_pos = BufDesc { byte_width: (n_verts * 16) as u32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
            let bd_edges = BufDesc { byte_width: (flat_edges.len().max(1) * 16) as u32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
            let bd_lam = BufDesc { byte_width: (flat_edges.len().max(1) * 4) as u32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 4 };
            let bd_st = BufDesc { byte_width: (n_verts * 16) as u32, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
            let bd_cb = BufDesc { byte_width: 16, usage: 0, bind_flags: 0x04, cpu_access_flags: 0, misc_flags: 0, stride: 0 };
            let ud_pos = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: n_verts as u32, flags: 0 };
            let ud_e = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: flat_edges.len().max(1) as u32, flags: 0 };
            let lam_init = vec![0.0f32; flat_edges.len().max(1)];
            let sd_pos = SubresData { p_sys_mem: pos_w_init.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let sd_edges = SubresData { p_sys_mem: flat_edges.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let sd_lam = SubresData { p_sys_mem: lam_init.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };

            let (mut b_pos, mut b_edges, mut b_lam, mut b_st, mut b_cb) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
            let (mut u_pos, mut u_edges, mut u_lam) = (null_mut(), null_mut(), null_mut());
            let ok_res = !cs.is_null()
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_pos, &sd_pos, &mut b_pos) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_edges, &sd_edges, &mut b_edges) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_lam, &sd_lam, &mut b_lam) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_st, null(), &mut b_st) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_cb, null(), &mut b_cb) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_pos, &ud_pos, &mut u_pos) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_edges, &ud_e, &mut u_edges) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_lam, &ud_e, &mut u_lam) >= 0;

            let mut max_abs_diff = f32::INFINITY;
            let mut gpu_ms = 0.0f64;
            let mut all_finite = false;
            if ok_res {
                let uavs = [u_pos, u_edges, u_lam];
                let cnts = [0u32; 3];
                (com_vfn::<SetCs>(ctx, 69))(ctx, cs, null(), 0);
                (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, uavs.as_ptr(), cnts.as_ptr());
                (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, &b_cb);
                let tg0 = Instant::now();
                for _ in 0..VERIFY_ITERS {
                    for &(off, cnt) in &slices {
                        let params = XpbdParams { edge_off: off, edge_count: cnt, inv_h2, zcbf_gamma: 0.0 };
                        (com_vfn::<UpdateSubres>(ctx, 48))(ctx, b_cb, 0, null(), (&params as *const XpbdParams).cast(), 0, 0);
                        (com_vfn::<Dispatch>(ctx, 41))(ctx, cnt.div_ceil(64).max(1), 1, 1);
                    }
                }
                (com_vfn::<CopyRes>(ctx, 47))(ctx, b_st, b_pos);
                let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                if (com_vfn::<MapRes>(ctx, 14))(ctx, b_st, 0, 1, 0, &mut m) >= 0 {
                    if !m.p_data.is_null() {
                        gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0;
                        let out = std::slice::from_raw_parts(m.p_data as *const [f32; 4], n_verts);
                        max_abs_diff = 0.0;
                        all_finite = true;
                        for i in 0..n_verts {
                            if !out[i][0].is_finite() || !out[i][1].is_finite() || !out[i][2].is_finite() {
                                all_finite = false; break;
                            }
                            max_abs_diff = max_abs_diff
                                .max((out[i][0] - cpu_px[i]).abs())
                                .max((out[i][1] - cpu_py[i]).abs())
                                .max((out[i][2] - cpu_pz[i]).abs());
                        }
                    }
                    (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
                }
            }

            let mut zcbf_bounded = false;
            if ok_res && all_finite {
                let ep: [[f32; 4]; 2] = [[0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 1.0]];
                let ee: [XpbdEdgeGpu; 1] = [XpbdEdgeGpu { i: 0, j: 1, rest: 0.10, compliance: 0.0 }];
                let el: [f32; 1] = [0.0];
                let bd_ep = BufDesc { byte_width: 32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
                let bd_ee = BufDesc { byte_width: 16, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
                let bd_el = BufDesc { byte_width: 4, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 4 };
                let bd_es = BufDesc { byte_width: 32, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
                let ud_ep = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 2, flags: 0 };
                let ud_ee = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 1, flags: 0 };
                let (mut b_ep, mut b_ee, mut b_el, mut b_es) = (null_mut(), null_mut(), null_mut(), null_mut());
                let (mut u_ep, mut u_ee, mut u_el) = (null_mut(), null_mut(), null_mut());
                let sd_ep = SubresData { p_sys_mem: ep.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
                let sd_ee = SubresData { p_sys_mem: ee.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
                let sd_el = SubresData { p_sys_mem: el.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
                if (com_vfn::<CrBuf>(dev, 3))(dev, &bd_ep, &sd_ep, &mut b_ep) >= 0
                    && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_ee, &sd_ee, &mut b_ee) >= 0
                    && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_el, &sd_el, &mut b_el) >= 0
                    && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_es, null(), &mut b_es) >= 0
                    && (com_vfn::<CrUav>(dev, 8))(dev, b_ep, &ud_ep, &mut u_ep) >= 0
                    && (com_vfn::<CrUav>(dev, 8))(dev, b_ee, &ud_ee, &mut u_ee) >= 0
                    && (com_vfn::<CrUav>(dev, 8))(dev, b_el, &ud_ee, &mut u_el) >= 0
                {
                    let params_z = XpbdParams { edge_off: 0, edge_count: 1, inv_h2, zcbf_gamma: 0.25 };
                    let uavs = [u_ep, u_ee, u_el];
                    let cnts = [0u32; 3];
                    (com_vfn::<UpdateSubres>(ctx, 48))(ctx, b_cb, 0, null(), (&params_z as *const XpbdParams).cast(), 0, 0);
                    (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, uavs.as_ptr(), cnts.as_ptr());
                    (com_vfn::<Dispatch>(ctx, 41))(ctx, 1, 1, 1);
                    (com_vfn::<CopyRes>(ctx, 47))(ctx, b_es, b_ep);
                    let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                    if (com_vfn::<MapRes>(ctx, 14))(ctx, b_es, 0, 1, 0, &mut m) >= 0 {
                        if !m.p_data.is_null() {
                            let out = std::slice::from_raw_parts(m.p_data as *const [f32; 4], 2);
                            let disp = (5.0 - out[1][0]).abs();
                            zcbf_bounded = out[1][0].is_finite() && disp > 0.05 && disp < 1.50;
                        }
                        (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_es, 0);
                    }
                }
                let null_uavs: [*mut c_void; 3] = [null_mut(); 3];
                let zero_cnts = [0u32; 3];
                (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, null_uavs.as_ptr(), zero_cnts.as_ptr());
                release_com(u_el); release_com(u_ee); release_com(u_ep);
                release_com(b_es); release_com(b_el); release_com(b_ee); release_com(b_ep);
            }

            let null_uavs: [*mut c_void; 3] = [null_mut(); 3];
            let zero_cnts = [0u32; 3];
            let null_cb: [*mut c_void; 1] = [null_mut()];
            (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, null_uavs.as_ptr(), zero_cnts.as_ptr());
            (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, null_cb.as_ptr());
            (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
            release_com(b_cb); release_com(u_lam); release_com(u_edges); release_com(u_pos);
            release_com(b_st); release_com(b_lam); release_com(b_edges); release_com(b_pos);
            release_com(cs);

            let ok = ok_res && all_finite && max_abs_diff < 1e-4 && zcbf_bounded;
            WbXpbdVerify {
                adapter_index: adapter_idx, adapter_name: adapter_name.to_string(), ok,
                vertices: n_verts, constraints: total_constraints, color_batches: n_batches,
                spillover, max_abs_diff, zcbf_bounded, cpu_ms, gpu_ms,
                note: if ok {
                    format!("SM5.0 Graph-Colored XPBD PASS ({VERIFY_ITERS}x iters, {n_batches} colors, max_diff={max_abs_diff:.2e}, zcbf_bounded=true)")
                } else {
                    format!("SM5.0 XPBD failed (finite={all_finite}, max_diff={max_abs_diff:.2e}, zcbf={zcbf_bounded})")
                },
            }
        }
    }

    pub fn verify_wb_swe_fluid_sm5_on_device(dev: *mut c_void, ctx: *mut c_void) -> WbSweFluidVerify {
        let Some((_, _, compile)) = load_dx_syms() else {
            return WbSweFluidVerify { note: "d3dcompiler unavailable".to_string(), ..Default::default() };
        };
        #[repr(C)] #[derive(Clone, Copy)]
        struct SweParams { w: u32, h: u32, dt: f32, cell_size: f32 }
        const W: usize = 32;
        const H: usize = 32;
        const N: usize = W * H;
        let mut init = vec![[0.0f32; 4]; N];
        init[16 * W + 16] = [0.60, 0.0, 0.0, 0.25];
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

            static SWE_DXBC: OnceLock<Option<Vec<u8>>> = OnceLock::new();
            let cached = SWE_DXBC.get_or_init(|| {
                let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
                let hr_c = compile(
                    HLSL_CS_WB_SWE_FLUID_SM5.as_ptr(), HLSL_CS_WB_SWE_FLUID_SM5.len(),
                    c"wb_swe_fluid_sm5.hlsl".as_ptr().cast(), null(), null_mut(),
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
                return WbSweFluidVerify { note: "SM5.0 SWE compile failed".to_string(), ..Default::default() };
            };
            let mut cs: *mut c_void = null_mut();
            let _ = (com_vfn::<CrCs>(dev, 18))(dev, dxbc.as_ptr().cast(), dxbc.len(), null_mut(), &mut cs);
            let params = SweParams { w: W as u32, h: H as u32, dt: 0.016, cell_size: 0.25 };
            let bd = BufDesc { byte_width: (N * 16) as u32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
            let bd_st = BufDesc { byte_width: (N * 16) as u32, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
            let bd_cb = BufDesc { byte_width: 16, usage: 0, bind_flags: 0x04, cpu_access_flags: 0, misc_flags: 0, stride: 0 };
            let ud = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: N as u32, flags: 0 };
            let sd_a = SubresData { p_sys_mem: init.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let sd_cb = SubresData { p_sys_mem: (&params as *const SweParams).cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let (mut b_a, mut b_b, mut b_st, mut b_cb) = (null_mut(), null_mut(), null_mut(), null_mut());
            let (mut u_a, mut u_b) = (null_mut(), null_mut());
            let ok_r = !cs.is_null()
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd, &sd_a, &mut b_a) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd, null(), &mut b_b) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_st, null(), &mut b_st) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_cb, &sd_cb, &mut b_cb) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_a, &ud, &mut u_a) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_b, &ud, &mut u_b) >= 0;
            let (mut all_finite, mut max_height, mut spread_delta, mut gpu_ms) = (false, 0.0f32, 0.0f32, 0.0f64);
            if ok_r {
                let cnts = [0u32; 2];
                let tg0 = Instant::now();
                (com_vfn::<SetCs>(ctx, 69))(ctx, cs, null(), 0);
                (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, &b_cb);
                for step in 0..4usize {
                    let uavs = if step % 2 == 0 { [u_a, u_b] } else { [u_b, u_a] };
                    (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, uavs.as_ptr(), cnts.as_ptr());
                    (com_vfn::<Dispatch>(ctx, 41))(ctx, (W as u32).div_ceil(8), (H as u32).div_ceil(8), 1);
                }
                (com_vfn::<CopyRes>(ctx, 47))(ctx, b_st, b_a); // step 3 writes b_a
                let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                if (com_vfn::<MapRes>(ctx, 14))(ctx, b_st, 0, 1, 0, &mut m) >= 0 {
                    if !m.p_data.is_null() {
                        gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0;
                        let out = std::slice::from_raw_parts(m.p_data as *const [f32; 4], N);
                        all_finite = true;
                        for (i, px) in out.iter().enumerate() {
                            if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() || !px[3].is_finite() {
                                all_finite = false; break;
                            }
                            max_height = max_height.max(px[0].abs());
                            let x = i % W; let y = i / W;
                            if (x != 16 || y != 16) && (x as isize - 16).abs() <= 4 && (y as isize - 16).abs() <= 4 {
                                spread_delta = spread_delta.max(px[0].abs());
                            }
                        }
                    }
                    (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
                }
            }
            let null_uavs: [*mut c_void; 2] = [null_mut(); 2];
            let zero_cnts = [0u32; 2];
            let null_cb: [*mut c_void; 1] = [null_mut()];
            (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, null_uavs.as_ptr(), zero_cnts.as_ptr());
            (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, null_cb.as_ptr());
            (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
            release_com(u_b); release_com(u_a); release_com(b_cb); release_com(b_st); release_com(b_b); release_com(b_a); release_com(cs);
            let ok = ok_r && all_finite && max_height > 0.01 && max_height < 0.85 && spread_delta > 1e-4;
            WbSweFluidVerify {
                ok, all_finite, max_height, spread_delta, gpu_ms,
                note: if ok {
                    format!("SM5.0 SWE 32x32 4-step PASS (max_h={max_height:.3}, spread={spread_delta:.4})")
                } else {
                    format!("SM5.0 SWE failed (finite={all_finite}, max_h={max_height:.3}, spread={spread_delta:.4})")
                },
            }
        }
    }

    pub fn verify_wb_snow_foliage_sm5_on_device(dev: *mut c_void, ctx: *mut c_void) -> WbSnowFoliageVerify {
        let Some((_, _, compile)) = load_dx_syms() else {
            return WbSnowFoliageVerify { note: "d3dcompiler unavailable".to_string(), ..Default::default() };
        };
        #[repr(C)] #[derive(Clone, Copy)]
        struct SnowFolParams { w: u32, h: u32, dt: f32, time: f32 }
        const W: usize = 32;
        const H: usize = 32;
        const N: usize = W * H;
        let init = vec![[0.0f32; 4]; N];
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
            type UpdateSubres = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const c_void, u32, u32);
            type MapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut MappedSubres) -> i32;
            type UnmapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);

            static SNOW_DXBC: OnceLock<Option<Vec<u8>>> = OnceLock::new();
            let cached = SNOW_DXBC.get_or_init(|| {
                let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
                let hr_c = compile(
                    HLSL_CS_WB_SNOW_FOLIAGE_SM5.as_ptr(), HLSL_CS_WB_SNOW_FOLIAGE_SM5.len(),
                    c"wb_snow_fol_sm5.hlsl".as_ptr().cast(), null(), null_mut(),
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
                return WbSnowFoliageVerify { note: "SM5.0 Snow/Foliage compile failed".to_string(), ..Default::default() };
            };
            let mut cs: *mut c_void = null_mut();
            let _ = (com_vfn::<CrCs>(dev, 18))(dev, dxbc.as_ptr().cast(), dxbc.len(), null_mut(), &mut cs);
            let bd = BufDesc { byte_width: (N * 16) as u32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
            let bd_st = BufDesc { byte_width: (N * 16) as u32, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
            let bd_cb = BufDesc { byte_width: 16, usage: 0, bind_flags: 0x04, cpu_access_flags: 0, misc_flags: 0, stride: 0 };
            let ud = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: N as u32, flags: 0 };
            let sd_a = SubresData { p_sys_mem: init.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let (mut b_a, mut b_b, mut b_st, mut b_cb) = (null_mut(), null_mut(), null_mut(), null_mut());
            let (mut u_a, mut u_b) = (null_mut(), null_mut());
            let ok_r = !cs.is_null()
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd, &sd_a, &mut b_a) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd, null(), &mut b_b) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_st, null(), &mut b_st) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_cb, null(), &mut b_cb) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_a, &ud, &mut u_a) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_b, &ud, &mut u_b) >= 0;
            let (mut all_finite, mut max_bend, mut max_imprint, mut gpu_ms) = (false, 0.0f32, 0.0f32, 0.0f64);
            if ok_r {
                let cnts = [0u32; 2];
                let tg0 = Instant::now();
                (com_vfn::<SetCs>(ctx, 69))(ctx, cs, null(), 0);
                (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, &b_cb);
                for step in 0..4usize {
                    let params = SnowFolParams { w: W as u32, h: H as u32, dt: 0.016, time: step as f32 * 0.016 };
                    (com_vfn::<UpdateSubres>(ctx, 48))(ctx, b_cb, 0, null(), (&params as *const SnowFolParams).cast(), 0, 0);
                    let uavs = if step % 2 == 0 { [u_a, u_b] } else { [u_b, u_a] };
                    (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, uavs.as_ptr(), cnts.as_ptr());
                    (com_vfn::<Dispatch>(ctx, 41))(ctx, (W as u32).div_ceil(8), (H as u32).div_ceil(8), 1);
                }
                (com_vfn::<CopyRes>(ctx, 47))(ctx, b_st, b_a);
                let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                if (com_vfn::<MapRes>(ctx, 14))(ctx, b_st, 0, 1, 0, &mut m) >= 0 {
                    if !m.p_data.is_null() {
                        gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0;
                        let out = std::slice::from_raw_parts(m.p_data as *const [f32; 4], N);
                        all_finite = true;
                        for px in out {
                            if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() || !px[3].is_finite() {
                                all_finite = false; break;
                            }
                            let bmag = (px[0] * px[0] + px[1] * px[1]).sqrt();
                            max_bend = max_bend.max(bmag);
                            max_imprint = max_imprint.max(px[2].max(px[3]));
                        }
                    }
                    (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
                }
            }
            let null_uavs: [*mut c_void; 2] = [null_mut(); 2];
            let zero_cnts = [0u32; 2];
            let null_cb: [*mut c_void; 1] = [null_mut()];
            (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, null_uavs.as_ptr(), zero_cnts.as_ptr());
            (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, null_cb.as_ptr());
            (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
            release_com(u_b); release_com(u_a); release_com(b_cb); release_com(b_st); release_com(b_b); release_com(b_a); release_com(cs);
            let ok = ok_r && all_finite && max_bend <= 1.01 && max_imprint > 0.05;
            WbSnowFoliageVerify {
                ok, all_finite, max_bend, max_imprint, gpu_ms,
                note: if ok {
                    format!("SM5.0 Snow/Foliage 32x32 PASS (max_bend={max_bend:.3}, imprint={max_imprint:.3})")
                } else {
                    format!("SM5.0 Snow/Foliage failed (finite={all_finite}, max_bend={max_bend:.3}, imprint={max_imprint:.3})")
                },
            }
        }
    }

    pub fn verify_suite_on_device(dev: *mut c_void, ctx: *mut c_void, adapter_idx: u32, adapter_name: &str) -> WbPhysicsGpuSuite {
        let xpbd = verify_xpbd_sm5_on_device(dev, ctx, adapter_idx, adapter_name);
        let swe = verify_wb_swe_fluid_sm5_on_device(dev, ctx);
        let snow_foliage = verify_wb_snow_foliage_sm5_on_device(dev, ctx);
        WbPhysicsGpuSuite { xpbd, swe, snow_foliage }
    }

    pub fn verify_suite_sm5(adapter_idx: u32, adapter_name: &str) -> WbPhysicsGpuSuite {
        let Some((create_fac, create_dev, _)) = load_dx_syms() else {
            let note = "d3d11/dxgi/d3dcompiler unavailable".to_string();
            return WbPhysicsGpuSuite {
                xpbd: WbXpbdVerify { adapter_index: adapter_idx, adapter_name: adapter_name.to_string(), note: note.clone(), ..Default::default() },
                swe: WbSweFluidVerify { note: note.clone(), ..Default::default() },
                snow_foliage: WbSnowFoliageVerify { note, ..Default::default() },
            };
        };
        unsafe {
            let (mut fac, mut ad) = (null_mut(), null_mut());
            type EnumAd = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            if create_fac(&IID_IDXGIFACTORY1, &mut fac) < 0 || fac.is_null()
                || (com_vfn::<EnumAd>(fac, 12))(fac, adapter_idx, &mut ad) < 0 || ad.is_null()
            {
                release_com(ad); release_com(fac);
                let note = format!("DXGI adapter {adapter_idx} open failed");
                return WbPhysicsGpuSuite {
                    xpbd: WbXpbdVerify { adapter_index: adapter_idx, adapter_name: adapter_name.to_string(), note: note.clone(), ..Default::default() },
                    swe: WbSweFluidVerify { note: note.clone(), ..Default::default() },
                    snow_foliage: WbSnowFoliageVerify { note, ..Default::default() },
                };
            }
            let fls: [u32; 2] = [0xB100, 0xB000];
            let (mut dev, mut ctx, mut fl) = (null_mut(), null_mut(), 0u32);
            let hr_d = create_dev(ad, 0, 0, 0, fls.as_ptr(), 2, 7, &mut dev, &mut fl, &mut ctx);
            release_com(ad); release_com(fac);
            if hr_d < 0 || dev.is_null() || ctx.is_null() {
                release_com(dev); release_com(ctx);
                let note = format!("D3D11CreateDevice failed (hr=0x{hr_d:08X})");
                return WbPhysicsGpuSuite {
                    xpbd: WbXpbdVerify { adapter_index: adapter_idx, adapter_name: adapter_name.to_string(), note: note.clone(), ..Default::default() },
                    swe: WbSweFluidVerify { note: note.clone(), ..Default::default() },
                    snow_foliage: WbSnowFoliageVerify { note, ..Default::default() },
                };
            }
            let res = verify_suite_on_device(dev, ctx, adapter_idx, adapter_name);
            release_com(ctx); release_com(dev);
            res
        }
    }

    pub fn verify_xpbd_sm5(adapter_idx: u32, adapter_name: &str) -> WbXpbdVerify {
        verify_suite_sm5(adapter_idx, adapter_name).xpbd
    }
}

#[cfg(not(windows))]
mod win_wb_phys {
    use super::WbXpbdVerify;
    pub fn verify_xpbd_sm5(adapter_idx: u32, adapter_name: &str) -> WbXpbdVerify {
        WbXpbdVerify { adapter_index: adapter_idx, adapter_name: adapter_name.to_string(), note: "Windows only".to_string(), ..Default::default() }
    }
}

pub fn verify_wb_xpbd_sm5_d3d11(adapter_idx: u32, adapter_name: &str) -> WbXpbdVerify {
    win_wb_phys::verify_xpbd_sm5(adapter_idx, adapter_name)
}

#[cfg(windows)]
pub(crate) fn verify_wb_physics_gpu_suite_on_device(
    dev: *mut std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    adapter_idx: u32,
    adapter_name: &str,
) -> WbPhysicsGpuSuite {
    win_wb_phys::verify_suite_on_device(dev, ctx, adapter_idx, adapter_name)
}

pub fn verify_wb_morton23_broadphase_recall() -> (usize, bool, f64) {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f = || -> f32 {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        ((seed & 0xFFFF) as f32) / 65_535.0
    };
    const N: usize = 512;
    let pos: Vec<[f32; 3]> = (0..N).map(|_| [next_f() * 12.0 - 6.0, next_f() * 6.0, next_f() * 12.0 - 6.0]).collect();
    let rad: Vec<f32> = (0..N).map(|_| 0.25 + next_f() * 0.20).collect();
    let t0 = Instant::now();
    let contacts = morton23_broadphase_contacts(&pos, &rad, 1.0);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    const SUB: usize = 128;
    let sub_contacts = morton23_broadphase_contacts(&pos[..SUB], &rad[..SUB], 1.0);
    let mut brute = Vec::new();
    for i in 0..SUB {
        for j in (i + 1)..SUB {
            let dx = pos[j][0] - pos[i][0]; let dy = pos[j][1] - pos[i][1]; let dz = pos[j][2] - pos[i][2];
            let r = rad[i] + rad[j];
            if dx * dx + dy * dy + dz * dz <= r * r { brute.push((i, j)); }
        }
    }
    (contacts.len(), sub_contacts == brute, ms)
}

pub fn verify_wb_pga3d_motor_chain() -> (f32, f32) {
    let mut acc = PgaMotor3D::identity();
    for k in 0..100u32 {
        let a = k as f32 * 0.13;
        let step = PgaMotor3D::from_axis_angle_trans([a.sin() + 0.2, 1.0, a.cos() - 0.1], 0.07, [0.05 * a.cos(), 0.02, -0.04 * a.sin()]);
        acc = acc.compose(&step).normalize_motor();
    }
    let m = acc.m;
    let study_err = (m[0] * m[7] + m[1] * m[4] + m[2] * m[5] + m[3] * m[6]).abs();
    let norm_err = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3] - 1.0).abs();
    (study_err, norm_err)
}

/// Verifies analytical `HfTSplineSoA` `SweptTube` CCD (Ruyi Jingu Bang staff swing) and
/// 240 Hz decoupled accumulator clock drift over 600 jittered 60-144 Hz frames.
pub fn verify_wb_swept_ccd_and_clock() -> (bool, f32, bool, f64) {
    let mut soa = HfTSplineSoA::with_capacity(2);
    let _ = soa.push(Default::default());
    let is_tube = soa.count > 0 && matches!(soa.kind[0], TSplinePatchKind::SweptTube);
    let hit = swept_ccd_vs_tsplines([-2.0, 0.5, 0.0], [2.0, 0.5, 0.0], 0.05, &soa);
    let miss = swept_ccd_vs_tsplines([-2.0, 3.0, 0.0], [2.0, 3.0, 0.0], 0.05, &soa);
    let (ccd_hit_ok, ccd_t) = match hit {
        Some((t, _, _)) => (is_tube && miss.is_none() && t > 0.0 && t < 1.0, t),
        None => (false, -1.0),
    };
    let mut clk = FixedStepPhysicsClock::new(240.0);
    let mut total_steps = 0usize;
    let mut total_dt = 0.0f64;
    let mut seed: u64 = 0x517C_C1B7_2722_0A95;
    for _ in 0..600 {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        let hz = 60.0 + ((seed & 0xFFFF) as f32 / 65_535.0) * 84.0;
        let dt = 1.0 / hz;
        total_dt += dt as f64;
        let (steps, alpha) = clk.step_clock_240hz(dt);
        total_steps += steps;
        if !(0.0..=1.0).contains(&alpha) {
            return (ccd_hit_ok, ccd_t, false, 999.0);
        }
    }
    let sim_t = total_steps as f64 * (clk.fixed_dt as f64);
    let drift_ms = (total_dt - sim_t).abs() * 1000.0;
    let clock_ok = drift_ms < 4.5 && total_steps > 0;
    (ccd_hit_ok, ccd_t, clock_ok, drift_ms)
}

/// Verifies Catto 3x3 implicit Euler gyroscopic stability (200 steps, inertia `[1, 4, 12]`)
/// and exact `SE(3)` `ScLERP(0.5)` midpoint interpolation.
pub fn verify_wb_pga3d_gyro_and_sclerp() -> (f32, f32, bool, bool) {
    let inertia = [1.0f32, 4.0, 12.0];
    let mut motor = PgaMotor3D::identity();
    let mut omega = [0.25f32, 6.0, 0.35];
    let energy = |w: [f32; 3]| -> f32 {
        0.5 * (inertia[0] * w[0] * w[0] + inertia[1] * w[1] * w[1] + inertia[2] * w[2] * w[2])
    };
    let e_start = energy(omega);
    for _ in 0..200 {
        motor.step_rigid_body_gyro([0.0, 0.0, 0.0], &mut omega, inertia, 1.0 / 240.0);
    }
    let e_end = energy(omega);
    let m = motor.m;
    let study_err = (m[0] * m[7] + m[1] * m[4] + m[2] * m[5] + m[3] * m[6]).abs();
    let norm_err = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3] - 1.0).abs();
    let gyro_energy_ok = e_end.is_finite() && e_end > 0.0 && e_end <= e_start * 1.02 && study_err < 1e-5 && norm_err < 1e-5;

    let a = PgaMotor3D::identity();
    let b = PgaMotor3D::from_axis_angle_trans([0.0, 1.0, 0.0], 0.8, [2.0, 0.0, 0.0]);
    let mid = a.sclerp(&b, 0.5);
    let mt = mid.translation();
    let mm = mid.m;
    let mid_norm = (mm[0] * mm[0] + mm[1] * mm[1] + mm[2] * mm[2] + mm[3] * mm[3] - 1.0).abs();
    let sclerp_ok = mid_norm < 1e-5 && mt[0].is_finite() && (mt[0] - 1.0).abs() < 0.25 && mt[1].abs() < 1e-3;
    (study_err, norm_err, gyro_energy_ok, sclerp_ok)
}

/// Verifies 4x4x4 Morton-23 sparse `HfBrickField` Red-Black Multigrid pressure projection,
/// `NarrowBandBrickPool` empty-air skipping, `FurGroom`/`CurlTurbulence` controllers, and 35x fiber LUT.
pub fn verify_wb_sparse_multigrid_and_fiber() -> (bool, f32, f32, f32, f32) {
    let mut mg_field = HfParticulateField::new([0.0, 1.0, 0.0], [8.0, 4.0, 8.0], 16, 12, 16, 1.22, 1.55);
    let ctrls = [
        FieldController { pos: [0.0, 1.0, 0.0], dir: [0.0, 1.0, 0.0], radius: 2.0, strength: 5.5, kind: FieldControllerKind::Vortex, ..Default::default() },
        FieldController { pos: [1.5, 1.0, -0.5], dir: [0.0, 1.0, 0.0], radius: 1.8, strength: 3.5, kind: FieldControllerKind::CurlTurbulence, ..Default::default() },
        FieldController { pos: [-1.5, 1.2, 0.5], dir: [0.0, -1.0, 0.2], radius: 1.4, strength: 2.5, kind: FieldControllerKind::FurGroom, ..Default::default() },
    ];
    let _ = mg_field.update_from_controllers(&ctrls, 0.5, 2, 0.14);
    let mut bricks = HfBrickField::from_field(&mg_field);
    let probe = [1.25_f32, 1.4, -0.85];
    let (va, ra) = mg_field.sample_velocity_fast(probe);
    let (vb, rb) = bricks.sample_vel_rho_avx2(probe);
    let parity_err = (va[0] - vb[0]).abs().max((va[1] - vb[1]).abs()).max((va[2] - vb[2]).abs()).max((ra - rb).abs());
    let (div_before, div_after, _) = bricks.project_divergence_multigrid(4);

    // Sparse narrow-band domain matching a real combat arena (empty air outside local vortex/fur plumes)
    let mut sparse_field = HfParticulateField::new([0.0, 1.0, 0.0], [18.0, 9.0, 18.0], 32, 24, 32, 1.22, 1.55);
    let s_ctrls = [FieldController { pos: [0.0, 1.0, 0.0], dir: [0.0, 1.0, 0.0], radius: 2.0, strength: 6.0, kind: FieldControllerKind::Vortex, ..Default::default() }];
    let _ = sparse_field.update_from_controllers(&s_ctrls, 0.5, 2, 0.14);
    let pool = NarrowBandBrickPool::from_field_cutoff(&sparse_field, 0.25);

    let fiber_max = HF_FIBER_ANISO_LUT.first().map(|p| p.aniso).unwrap_or(0.0);
    let ok = div_before.is_finite()
        && div_after.is_finite()
        && div_after <= div_before + 1e-4
        && pool.air_skip_pct > 50.0
        && fiber_max >= 35.0
        && parity_err < 1e-4;
    (ok, div_before, div_after, pool.air_skip_pct, fiber_max)
}

/// Verifies `XpbdWorld` 3-state `BalTrit64` island sleeping (settled debris sleeps while free-fall never freezes)
/// and analytical `SweptTube` staff contact resolution without penetration.
pub fn verify_wb_baltrit_sleep_and_tube_contact() -> (bool, f32, f32) {
    let mut ts = HfTSplineSoA::with_capacity(2);
    let _ = ts.push(Default::default());
    if ts.count > 0 {
        ts.kind[0] = TSplinePatchKind::SweptTube;
        ts.cp0[0] = [-1.0, 0.5, 0.0];
        ts.cp1[0] = [-0.3, 0.5, 0.0];
        ts.cp2[0] = [0.3, 0.5, 0.0];
        ts.cp3[0] = [1.0, 0.5, 0.0];
        ts.radii[0] = [0.30; 4];
        ts.bound_c[0] = [0.0, 0.5, 0.0];
        ts.bound_r[0] = 1.35;
    }
    let mut tube_w = XpbdWorld::new();
    let pid = tube_w.add_particle([0.0, 0.65, 0.0], 1.0, 0.10);
    tube_w.step_with_tsplines(0.016, 4, [0.0, -9.8, 0.0], -5.0, &ts);
    let tube_dist = ((tube_w.pos[pid][1] - 0.5).powi(2) + tube_w.pos[pid][2].powi(2)).sqrt();

    let empty = HfTSplineSoA::with_capacity(0);
    let mut ff = XpbdWorld::new();
    let fid = ff.add_particle([0.0, 10.0, 0.0], 1.0, 0.10);
    ff.step_with_tsplines(0.016, 8, [0.0, -9.8, 0.0], 0.0, &empty);
    let ff_ok = ff.pos[fid][1] < 9.999 && ff.asleep_count == 0;

    // 32 settled temple-debris bodies on floor enter BalTrit64 sleep (-1) cleanly after 0.50s
    let mut debris = XpbdWorld::new();
    for i in 0..32usize {
        debris.add_particle([(i % 8) as f32 * 0.4, 0.05, (i / 8) as f32 * 0.4], 1.0, 0.05);
    }
    for _ in 0..45 {
        debris.step_with_tsplines(0.016, 2, [0.0, -9.8, 0.0], 0.0, &empty);
    }
    let sleep_pct = (debris.asleep_count as f32) * 100.0 / (debris.pos.len().max(1) as f32);
    let ok = tube_dist >= 0.399 && ff_ok && debris.asleep_count > 0 && sleep_pct > 0.0;
    (ok, sleep_pct, tube_dist)
}

/// Verifies zero-trig `PluckerLine3D` skew-line weapon clash/parry separation and 8-wide AVX2+FMA
/// `PgaMotor3D::transform_points_8x_soa` + `ProjQuadric3D::intersect_rays_8x` parity vs scalar.
pub fn verify_wb_plucker_parry_and_simd8() -> (bool, f32, f32) {
    let staff_a = PluckerLine3D::from_ray([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let staff_b = PluckerLine3D::from_ray([0.0, 1.5, 0.0], [0.0, 0.0, 1.0]);
    let parry_dist = staff_a.signed_distance_line(&staff_b).abs();
    let parry_ok = (parry_dist - 1.5).abs() < 1e-5;

    let m = PgaMotor3D::from_axis_angle_trans([0.3, 1.0, -0.2], 0.72, [1.2, -0.4, 2.5]);
    let px = [0.0f32, 1.0, -1.0, 0.5, 2.0, -0.7, 0.3, 1.4];
    let py = [0.2f32, -0.5, 0.8, 1.5, -1.2, 0.4, 2.1, -0.3];
    let pz = [1.0f32, 0.0, -0.6, 0.9, 0.2, 1.7, -1.1, 0.6];
    let (ox, oy, oz) = m.transform_points_8x_soa(&px, &py, &pz);
    let mut max_err = 0.0f32;
    for i in 0..8 {
        let s = m.transform_point([px[i], py[i], pz[i]]);
        max_err = max_err.max((ox[i] - s[0]).abs()).max((oy[i] - s[1]).abs()).max((oz[i] - s[2]).abs());
    }

    let q = ProjQuadric3D::from_sphere([0.0, 0.0, 2.0], 0.5);
    let rdx = [0.0f32, 0.05, -0.05, 0.1, -0.1, 0.0, 0.02, -0.02];
    let rdy = [0.0f32, 0.0, 0.05, -0.05, 0.0, 0.08, -0.03, 0.04];
    let rdz = [1.0f32; 8];
    let ts = q.intersect_rays_8x([0.0, 0.0, 0.0], &rdx, &rdy, &rdz, 0.01, 100.0);
    let mut q_ok = (ts[0] - 1.5).abs() < 1e-4;
    for i in 0..8 {
        let sc = q.intersect_ray_scalar([0.0, 0.0, 0.0], [rdx[i], rdy[i], rdz[i]], 0.01, 100.0).map(|h| h.0).unwrap_or(f32::INFINITY);
        if sc.is_finite() && ts[i].is_finite() {
            max_err = max_err.max((ts[i] - sc).abs());
        } else if sc.is_finite() != ts[i].is_finite() {
            q_ok = false;
        }
    }
    let ok = parry_ok && q_ok && max_err < 1e-4;
    (ok, parry_dist, max_err)
}

/// Optional non-fatal NVIDIA persistent CUDA Graph XPBD + broadphase + sparse fluid probe.
/// Returns `(probed, ok, substep_ms, gpu_bp_recall_pct, gpu_sparse_fluid_ms)`.
pub fn verify_wb_cuda_xpbd_probe(is_nvidia: bool) -> (bool, bool, f32, f32, f32) {
    if !is_nvidia {
        return (false, false, 0.0, 0.0, 0.0);
    }
    let (mut px, mut py, mut pz, inv_m, colored) = build_cape_fixture();
    let inv_h2 = 240.0_f32 * 240.0;
    let Some(pipe) = PersistentXpbdCudaPipeline::try_init(px.len(), &colored, inv_h2) else {
        return (false, false, 0.0, 0.0, 0.0);
    };
    if !pipe.graph_used {
        return (true, false, 0.0, 0.0, 0.0);
    }
    if pipe.bench_solve_only(&mut px, &mut py, &mut pz, &inv_m).is_err() {
        return (true, false, 0.0, 0.0, 0.0);
    }
    if px.iter().chain(py.iter()).chain(pz.iter()).any(|v| !v.is_finite()) {
        return (true, false, 0.0, 0.0, 0.0);
    }
    let substep_ms = match pipe.bench_substeps_ms(8) {
        Ok(ms) if ms.is_finite() && ms > 0.0 => ms,
        _ => return (true, false, 0.0, 0.0, 0.0),
    };
    let pts: Vec<[f32; 3]> = (0..64).map(|i| [((i % 8) as f32) * 0.25, ((i / 8) as f32) * 0.25, 0.0]).collect();
    let rads = vec![0.18_f32; 64];
    let cpu_c = morton23_broadphase_contacts(&pts, &rads, 0.45);
    let (bp_ok, bp_recall) = match pipe.run_gpu_broadphase(&pts, &rads) {
        Ok((gp, _)) => {
            if cpu_c.is_empty() { (true, 100.0) }
            else {
                let hit = cpu_c.iter().filter(|c| gp.binary_search(c).is_ok()).count();
                let pct = (hit as f32) * 100.0 / (cpu_c.len() as f32);
                (pct >= 99.9, pct)
            }
        }
        Err(_) => (false, 0.0),
    };
    let mut field = HfParticulateField::new([0.0, 1.0, 0.0], [8.0, 4.0, 8.0], 16, 12, 16, 1.22, 1.55);
    let ctrls = [FieldController { radius: 2.0, ..Default::default() }];
    let _ = field.update_from_controllers(&ctrls, 0.5, 2, 0.14);
    let pool = NarrowBandBrickPool::from_field_cutoff(&field, 0.25);
    let (sf_ok, sf_ms) = match pipe.run_gpu_sparse_fluid(&pool, 0.985) {
        Ok(ms) if ms.is_finite() && ms >= 0.0 => (true, ms),
        _ => (false, 0.0),
    };
    let ok = substep_ms > 0.0 && substep_ms.is_finite() && bp_ok && sf_ok;
    (true, ok, substep_ms, bp_recall, sf_ms)
}

pub fn run_wukong_physics_preflight(audit: &WukongHostAudit) -> WbPhysicsPreflightReport {
    let (idx, name) = if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
        (si, sn.as_str())
    } else {
        (audit.selected_gpu_idx, audit.gpu_name.as_str())
    };
    let (mut xpbd, mut swe, mut snow) = {
        #[cfg(windows)]
        {
            let suite = win_wb_phys::verify_suite_sm5(idx, name);
            (suite.xpbd, suite.swe, suite.snow_foliage)
        }
        #[cfg(not(windows))]
        {
            (
                verify_wb_xpbd_sm5_d3d11(idx, name),
                WbSweFluidVerify { note: "Windows only".into(), ..Default::default() },
                WbSnowFoliageVerify { note: "Windows only".into(), ..Default::default() },
            )
        }
    };
    let mut fallback = String::new();
    #[cfg(windows)]
    if (!xpbd.ok || !swe.ok || !snow.ok) && idx != audit.selected_gpu_idx {
        fallback = format!("  (secondary GPU[{idx}] unavailable -> retried primary GPU[{}])\n", audit.selected_gpu_idx);
        let suite = win_wb_phys::verify_suite_sm5(audit.selected_gpu_idx, &audit.gpu_name);
        xpbd = suite.xpbd; swe = suite.swe; snow = suite.snow_foliage;
    }
    let (wave_ok, wave_count, _) = crate::ue5_boost_stoch::plan_ue5_preflight_waves(&[
        "morton23", "swept_ccd", "pga3d", "gyro", "multigrid", "sleep_tube", "plucker_simd8", "stoch_xpbd_lhs",
    ]);
    let (
        (morton_contacts, morton_recall_exact, morton_ms),
        (ccd_hit_ok, ccd_t, clock_ok, clock_drift_ms),
        (pga_study_err, pga_norm_err),
        (gyro_se, gyro_ne, pga_gyro_energy_ok, pga_sclerp_ok),
        (multigrid_ok, multigrid_div_before, multigrid_div_after, narrow_air_skip_pct, fiber_aniso_max),
        (sleep_tube_ok, xpbd_sleep_pct, tube_contact_dist),
        (plucker_simd_ok, plucker_parry_dist, simd8_max_err),
        stoch,
    ) = if wave_ok && wave_count == 1 {
        std::thread::scope(|sc| {
            let h_m = sc.spawn(verify_wb_morton23_broadphase_recall);
            let h_c = sc.spawn(verify_wb_swept_ccd_and_clock);
            let h_p = sc.spawn(verify_wb_pga3d_motor_chain);
            let h_g = sc.spawn(verify_wb_pga3d_gyro_and_sclerp);
            let h_mg = sc.spawn(verify_wb_sparse_multigrid_and_fiber);
            let h_sl = sc.spawn(verify_wb_baltrit_sleep_and_tube_contact);
            let h_pl = sc.spawn(verify_wb_plucker_parry_and_simd8);
            let h_st = sc.spawn(|| {
                let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_phys_lhs");
                crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st)
            });
            (
                h_m.join().unwrap_or_else(|_| verify_wb_morton23_broadphase_recall()),
                h_c.join().unwrap_or_else(|_| verify_wb_swept_ccd_and_clock()),
                h_p.join().unwrap_or_else(|_| verify_wb_pga3d_motor_chain()),
                h_g.join().unwrap_or_else(|_| verify_wb_pga3d_gyro_and_sclerp()),
                h_mg.join().unwrap_or_else(|_| verify_wb_sparse_multigrid_and_fiber()),
                h_sl.join().unwrap_or_else(|_| verify_wb_baltrit_sleep_and_tube_contact()),
                h_pl.join().unwrap_or_else(|_| verify_wb_plucker_parry_and_simd8()),
                h_st.join().unwrap_or_else(|_| {
                    let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_phys_lhs_fb");
                    crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st)
                }),
            )
        })
    } else {
        let mut st = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_phys_lhs");
        (
            verify_wb_morton23_broadphase_recall(),
            verify_wb_swept_ccd_and_clock(),
            verify_wb_pga3d_motor_chain(),
            verify_wb_pga3d_gyro_and_sclerp(),
            verify_wb_sparse_multigrid_and_fiber(),
            verify_wb_baltrit_sleep_and_tube_contact(),
            verify_wb_plucker_parry_and_simd8(),
            crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut st),
        )
    };
    let is_nvidia = audit.gpu_vendor == GpuVendor::Nvidia
        || audit.all_gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia);
    let (cuda_probed, cuda_ok, cuda_substep_ms, cuda_bp_recall_pct, cuda_sparse_fluid_ms) = verify_wb_cuda_xpbd_probe(is_nvidia);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let avx2_fma = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let avx2_fma = false;
    let pga_ok = pga_study_err < 1e-5 && pga_norm_err < 1e-5 && gyro_se < 1e-5 && gyro_ne < 1e-5 && pga_gyro_energy_ok && pga_sclerp_ok;
    let gpu_ok = if cfg!(windows) { xpbd.ok && swe.ok && snow.ok } else { true };
    let all_ok = gpu_ok && morton_recall_exact && ccd_hit_ok && clock_ok && pga_ok && multigrid_ok && sleep_tube_ok && plucker_simd_ok && stoch.ok;

    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — Cross-Vendor 64-Bit Physics Pre-Flight ===");
    if !fallback.is_empty() { s.push_str(&fallback); }
    let _ = writeln!(
        s,
        "XPBD[{}] {} : ok={} | verts={} edges={} colors={} spillover={} | max_diff={:.2e} | zcbf_bounded={} | cpu={:.2}ms gpu={:.2}ms",
        xpbd.adapter_index, xpbd.adapter_name, xpbd.ok, xpbd.vertices, xpbd.constraints,
        xpbd.color_batches, xpbd.spillover, xpbd.max_abs_diff, xpbd.zcbf_bounded, xpbd.cpu_ms, xpbd.gpu_ms
    );
    let _ = writeln!(s, "  -> {}", xpbd.note);
    let _ = writeln!(s, "SWE Fluid 32x32      : ok={} | max_h={:.3} | spread={:.4} | {:.2} ms | {}", swe.ok, swe.max_height, swe.spread_delta, swe.gpu_ms, swe.note);
    let _ = writeln!(s, "Snow/Foliage 32x32   : ok={} | max_bend={:.3} | imprint={:.3} | {:.2} ms | {}", snow.ok, snow.max_bend, snow.max_imprint, snow.gpu_ms, snow.note);
    let _ = writeln!(s, "Morton-23 Broadphase : contacts={morton_contacts} (512 bodies) | recall_exact={morton_recall_exact} | {morton_ms:.2} ms");
    let _ = writeln!(s, "Swept-CCD & 240HzClk : ccd_hit_ok={ccd_hit_ok} (t={ccd_t:.3}) | clock_ok={clock_ok} (drift={clock_drift_ms:.2}ms)");
    let _ = writeln!(s, "PGA3D Motor/Gyro     : study_err={pga_study_err:.2e} | norm_err={pga_norm_err:.2e} | gyro_ok={pga_gyro_energy_ok} | sclerp_ok={pga_sclerp_ok}");
    let _ = writeln!(s, "Sparse Multigrid     : ok={multigrid_ok} | div={multigrid_div_before:.3}->{multigrid_div_after:.3} | air_skip={narrow_air_skip_pct:.1}% | fiber_aniso={fiber_aniso_max:.1}x");
    let _ = writeln!(s, "BalTrit Sleep/Tube   : ok={sleep_tube_ok} | sleep={xpbd_sleep_pct:.1}% | tube_dist={tube_contact_dist:.3}");
    let _ = writeln!(s, "Plucker Parry/SIMD8  : ok={plucker_simd_ok} | parry_dist={plucker_parry_dist:.3} | simd_err={simd8_max_err:.2e}");
    let _ = writeln!(
        s,
        "StochXPBD/LHS        : ok={} | lhs_cases={} | res={:.4}->{:.4} | zcbf_bounded={} | wave_parallel={} | {:.2} ms",
        stoch.ok, stoch.lhs_cases, stoch.residual_before, stoch.residual_after_stoch,
        stoch.zcbf_all_bounded, wave_ok && wave_count == 1, stoch.elapsed_ms
    );
    let _ = writeln!(s, "CUDA XPBD Probe      : probed={cuda_probed} | ok={cuda_ok} | substep={cuda_substep_ms:.3}ms | bp_recall={cuda_bp_recall_pct:.1}% | sparse_fluid={cuda_sparse_fluid_ms:.3}ms (non-fatal)");
    let _ = writeln!(s, "CPU SIMD             : avx2_fma={avx2_fma} | all_ok={all_ok}");
    WbPhysicsPreflightReport {
        xpbd_verify: xpbd, swe_verify: swe, snow_verify: snow,
        morton_contacts, morton_recall_exact, morton_ms,
        ccd_hit_ok, ccd_t, clock_ok, clock_drift_ms,
        pga_study_err, pga_norm_err, pga_gyro_energy_ok, pga_sclerp_ok,
        multigrid_ok, multigrid_div_before, multigrid_div_after, narrow_air_skip_pct, fiber_aniso_max,
        sleep_tube_ok, xpbd_sleep_pct, tube_contact_dist,
        plucker_simd_ok, plucker_parry_dist, simd8_max_err,
        cuda_probed, cuda_ok, cuda_substep_ms, cuda_bp_recall_pct, cuda_sparse_fluid_ms,
        avx2_fma, all_ok, summary: s,
    }
}

/// UE 5.0/5.1 HyperPhysics mod-kit header: Graph-Colored SoA XPBD + ZCBF Energy Barrier (Cape/Fur/Destructibles).
pub const HYPER_WUKONG_XPBD_PHYSICS_H: &str = r#"// WukongHyperPathMod v3.1.0 — Graph-Colored Conflict-Free SoA XPBD + ZCBF Energy Barrier (UE 5.0/5.1)
#pragma once
#include "CoreMinimal.h"

struct FWbXpbdEdge { uint32 I; uint32 J; float RestLen; float Compliance; };

FORCEINLINE uint32 HyperXpbdPermutedColorIdx(uint32 Step, uint32 BatchIdx, uint32 NumBatches, uint32 LhlSeed)
{
    if (NumBatches <= 1u) return 0u;
    const uint32 H = (Step * 0x9E3779B9u) ^ LhlSeed;
    const uint32 Idx = ((Step & 1u) != 0u) ? (NumBatches - 1u - BatchIdx) : BatchIdx;
    return (Idx + (H % NumBatches)) % NumBatches;
}

FORCEINLINE void WbXpbdProjectEdge(
    TArrayView<FVector3f> Pos, TArrayView<const float> InvMass,
    const FWbXpbdEdge& E, float& Lambda, float InvH2, float ZcbfMaxDelta)
{
    const float W1 = InvMass[E.I];
    const float W2 = InvMass[E.J];
    const float WSum = W1 + W2;
    if (WSum <= 0.0f) return;
    const FVector3f D = Pos[E.J] - Pos[E.I];
    const float Len = FMath::Max(D.Size(), 1e-6f);
    const float Corr = Len - E.RestLen;
    const float Alpha = FMath::Max(E.Compliance, 0.0f) * InvH2;
    float DLam = -(Corr + Alpha * Lambda) / (WSum + Alpha);
    if (ZcbfMaxDelta > 0.0f)
    {
        const float RawMag = FMath::Abs(DLam);
        if (RawMag > ZcbfMaxDelta) { DLam *= (ZcbfMaxDelta / RawMag); }
    }
    Lambda += DLam;
    const FVector3f Step = D * (DLam / Len);
    Pos[E.I] -= Step * W1;
    Pos[E.J] += Step * W2;
}
"#;

/// UE 5.0/5.1 HyperPhysics mod-kit header: 32-byte aligned PGA3D (`Cl+(3,0,1)`) bone/staff motor.
pub const HYPER_WUKONG_PGA3D_MOTOR_H: &str = r#"// WukongHyperPathMod v3.1.0 — 32-Byte Aligned PGA3D (Cl+(3,0,1)) Bone/Staff Motor (UE 5.0/5.1)
#pragma once
#include "CoreMinimal.h"

struct alignas(32) FWbPga3dMotor
{
    float S, E23, E31, E12;     // Rotor part (unit quaternion)
    float E01, E02, E03, E0123; // Dual/translation part (Study: S*E0123+E23*E01+E31*E02+E12*E03 == 0)

    FORCEINLINE void Normalize()
    {
        const float Norm = FMath::Sqrt(S*S + E23*E23 + E31*E31 + E12*E12);
        const float Inv = (Norm > 1e-8f) ? (1.0f / Norm) : 1.0f;
        S *= Inv; E23 *= Inv; E31 *= Inv; E12 *= Inv;
        E01 *= Inv; E02 *= Inv; E03 *= Inv; E0123 *= Inv;
        const float Study = S*E0123 + E23*E01 + E31*E02 + E12*E03;
        E0123 -= Study * S; E01 -= Study * E23; E02 -= Study * E31; E03 -= Study * E12;
    }
};
"#;

/// UE 5.0/5.1 HyperPhysics mod-kit header: O(N) Morton-23 Spatial-Hash Broadphase + BalTrit64 Sleeping.
pub const HYPER_WUKONG_MORTON23_BROADPHASE_H: &str = r#"// WukongHyperPathMod v3.1.0 — O(N) Morton-23 Broadphase + BalTrit64 Island Sleeping (UE 5.0/5.1)
#pragma once
#include "CoreMinimal.h"

FORCEINLINE uint32 WbExpandBits10(uint32 V)
{
    V = (V | (V << 16)) & 0x030000FFu;
    V = (V | (V <<  8)) & 0x0300F00Fu;
    V = (V | (V <<  4)) & 0x030C30C3u;
    V = (V | (V <<  2)) & 0x09249249u;
    return V;
}

FORCEINLINE uint32 WbMorton23(uint32 X, uint32 Y, uint32 Z)
{
    return (WbExpandBits10(X & 0x7Fu) << 2)
         | (WbExpandBits10(Y & 0xFFu) << 1)
         |  WbExpandBits10(Z & 0xFFu);
}
"#;

/// UE 5.0/5.1 RDG Compute Shader: Full 5-Pass Conflict-Free Graph-Colored XPBD + Floor/Capsule + ZCBF CS.
pub const HYPER_WUKONG_XPBD_COLOR_CS_USF: &str = r#"// WukongHyperPathMod v3.2.0 — Cross-Vendor UE 5.0/5.1 RDG 5-Pass Graph-Colored XPBD + ZCBF CS
#include "/Engine/Public/Platform.ush"

struct FXpbdEdge { uint I; uint J; float Rest; float Comp; };

RWStructuredBuffer<float4> gPosW;
RWStructuredBuffer<float4> gPrevPos;
RWStructuredBuffer<float4> gVel;
StructuredBuffer<FXpbdEdge> gEdges;
RWStructuredBuffer<float> gLambda;
uint gVertCount;
uint gTotalEdges;
uint gEdgeOff;
uint gEdgeCount;
float gDt;
float gInvH2;
float gZcbfGamma;
float gDampRate;
float gFloorZ;
float gFriction;
float3 gGravity;
float3 gCapA;
float3 gCapB;
float gCapRadius;

[numthreads(64, 1, 1)]
void ResetLambdaCS(uint3 DTid : SV_DispatchThreadID) {
    uint Id = DTid.x;
    if (Id >= gTotalEdges) return;
    gLambda[Id] = 0.0;
}

[numthreads(64, 1, 1)]
void PredictCS(uint3 DTid : SV_DispatchThreadID) {
    uint Id = DTid.x;
    if (Id >= gVertCount) return;
    float4 P = gPosW[Id];
    gPrevPos[Id] = P;
    if (P.w <= 0.0) return;
    float3 V = gVel[Id].xyz + gGravity * gDt;
    P.xyz += V * gDt;
    gVel[Id] = float4(V, 0.0);
    gPosW[Id] = P;
}

[numthreads(64, 1, 1)]
void MainCS(uint3 DTid : SV_DispatchThreadID) {
    if (DTid.x >= gEdgeCount) return;
    uint EI = gEdgeOff + DTid.x;
    if (EI >= gTotalEdges) return;
    FXpbdEdge E = gEdges[EI];
    if (E.I >= gVertCount || E.J >= gVertCount || E.I == E.J) return;
    float4 Pi = gPosW[E.I];
    float4 Pj = gPosW[E.J];
    float WSum = Pi.w + Pj.w;
    if (WSum <= 0.0) return;
    float3 D = Pj.xyz - Pi.xyz;
    float Len = max(length(D), 1e-6);
    float Corr = clamp(Len - E.Rest, -1e6, 1e6);
    float Alpha = max(E.Comp, 0.0) * gInvH2;
    float Lam = gLambda[EI];
    float DLamRaw = -(Corr + Alpha * Lam) / (WSum + Alpha);
    float DLam = (gZcbfGamma > 0.0) ? (DLamRaw * rcp(1.0 + gZcbfGamma * Corr * Corr)) : DLamRaw;
    gLambda[EI] = Lam + DLam;
    float Scale = DLam / Len;
    Pi.xyz -= D * (Pi.w * Scale);
    Pj.xyz += D * (Pj.w * Scale);
    gPosW[E.I] = Pi;
    gPosW[E.J] = Pj;
}

[numthreads(64, 1, 1)]
void FloorCapsuleCollideCS(uint3 DTid : SV_DispatchThreadID) {
    uint Id = DTid.x;
    if (Id >= gVertCount) return;
    float4 P = gPosW[Id];
    if (P.w <= 0.0) return;
    if (P.z < gFloorZ) {
        float Pen = gFloorZ - P.z;
        P.z = gFloorZ;
        float2 DtXY = P.xy - gPrevPos[Id].xy;
        float TLen = length(DtXY);
        if (TLen > 1e-6) { P.xy -= (DtXY / TLen) * min(TLen, Pen * gFriction); }
    }
    if (gCapRadius > 0.0) {
        float3 BA = gCapB - gCapA;
        float T = saturate(dot(P.xyz - gCapA, BA) / max(dot(BA, BA), 1e-6));
        float3 C = gCapA + BA * T;
        float3 D = P.xyz - C;
        float Dist = length(D);
        if (Dist < gCapRadius) {
            float3 N = (Dist > 1e-5) ? (D / Dist) : float3(0.0, 0.0, 1.0);
            P.xyz = C + N * gCapRadius;
        }
    }
    gPosW[Id] = P;
}

[numthreads(64, 1, 1)]
void VelUpdateCS(uint3 DTid : SV_DispatchThreadID) {
    uint Id = DTid.x;
    if (Id >= gVertCount || gDt <= 1e-7) return;
    float4 P = gPosW[Id];
    if (P.w <= 0.0) { gVel[Id] = float4(0.0, 0.0, 0.0, 0.0); return; }
    float Keep = exp(-max(gDampRate, 0.0) * gDt);
    gVel[Id] = float4((P.xyz - gPrevPos[Id].xyz) * (rcp(gDt) * Keep), 0.0);
}
"#;

/// UE 5.0/5.1 RDG Compute Shader: Shallow-Water Equation (SWE) Wake & Ripple CS.
pub const HYPER_WUKONG_SWE_FLUID_CS_USF: &str = r#"// WukongHyperPathMod v3.2.0 — Player-Centered 2D Shallow-Water Equation (SWE) Wake & Ripple CS
#include "/Engine/Public/Platform.ush"
Texture2D<float4> gSwePrev;     // (height, vel_x, vel_y, foam)
RWTexture2D<float4> gSweOut;
int2 gGridSize;
int2 gShiftCells;
float gDt;
float gCellSize;
float gGravity;
float gDamping;

[numthreads(8, 8, 1)]
void MainCS(uint3 DTid : SV_DispatchThreadID) {
    int2 P = int2(DTid.xy);
    if (gGridSize.x <= 0 || gGridSize.y <= 0 || P.x >= gGridSize.x || P.y >= gGridSize.y) return;
    int2 MaxC = gGridSize - int2(1, 1);
    int2 RawSp = P + gShiftCells;
    if (any(RawSp < int2(0, 0)) || any(RawSp > MaxC)) { gSweOut[P] = float4(0.0, 0.0, 0.0, 0.0); return; }
    float4 C = gSwePrev.Load(int3(RawSp, 0));
    float4 L = gSwePrev.Load(int3(clamp(RawSp + int2(-1, 0), int2(0, 0), MaxC), 0));
    float4 R = gSwePrev.Load(int3(clamp(RawSp + int2( 1, 0), int2(0, 0), MaxC), 0));
    float4 D = gSwePrev.Load(int3(clamp(RawSp + int2( 0,-1), int2(0, 0), MaxC), 0));
    float4 U = gSwePrev.Load(int3(clamp(RawSp + int2( 0, 1), int2(0, 0), MaxC), 0));
    float4 Base = lerp(C, 0.25 * (L + R + D + U), 0.15);
    float Cs = max(gCellSize, 0.05);
    float Inv2Dx = 0.5 / Cs;
    float2 GradH = float2(R.x - L.x, U.x - D.x) * Inv2Dx;
    float DivV = ((R.y - L.y) + (U.z - D.z)) * Inv2Dx;
    float Keep = exp(-max(gDamping, 0.0) * gDt);
    float2 V = (Base.yz - gGravity * GradH * gDt) * Keep;
    float VMax = 0.45 * Cs / max(gDt, 1e-4);
    float VL = length(V);
    if (VL > VMax) V *= (VMax / VL);
    float H = (Base.x - DivV * gDt * max(1.0 + Base.x, 0.25)) * Keep;
    float Foam = saturate(Base.w * exp(-1.5 * gDt) + max(0.0, -DivV) * gDt * 0.65);
    gSweOut[P] = float4(clamp(H, -0.8, 0.8), V.x, V.y, Foam);
}
"#;

/// UE 5.0/5.1 RDG Compute Shader: Chapter 2/3 Persistent Snow & Sand Depression Clipmap CS.
pub const HYPER_WUKONG_SNOW_DEFORM_CS_USF: &str = r#"// WukongHyperPathMod v3.2.0 — Chapter 2/3 Persistent Snow & Sand Depression Clipmap CS
#include "/Engine/Public/Platform.ush"
Texture2D<float2> gSnowPrev; // (imprint_depth, rim_pileup)
RWTexture2D<float2> gSnowOut;
StructuredBuffer<float4> gFeetCapsules; // (local_x, local_y, radius, weight)
uint gCapsuleCount;
int2 gGridSize;
int2 gShiftCells;
float gCellSize;
float gDt;

[numthreads(8, 8, 1)]
void MainCS(uint3 DTid : SV_DispatchThreadID) {
    int2 P = int2(DTid.xy);
    if (gGridSize.x <= 0 || gGridSize.y <= 0 || P.x >= gGridSize.x || P.y >= gGridSize.y) return;
    int2 Sp = P + gShiftCells;
    float2 S = (Sp.x >= 0 && Sp.y >= 0 && Sp.x < gGridSize.x && Sp.y < gGridSize.y)
        ? gSnowPrev.Load(int3(Sp, 0)) : float2(0.0, 0.0);
    S *= exp(-0.04 * gDt);
    float2 LocalXY = (float2(P) - float2(gGridSize) * 0.5) * gCellSize;
    uint N = min(gCapsuleCount, 128u);
    for (uint i = 0; i < N; ++i) {
        float4 C = gFeetCapsules[i];
        float Dist = length(LocalXY - C.xy);
        if (Dist < C.z * 1.35 && C.z > 1e-4) {
            float T = Dist / C.z;
            if (T < 1.0) S.x = max(S.x, (1.0 - T * T) * C.w);
            else S.y = max(S.y, (1.0 - (T - 1.0) / 0.35) * C.w * 0.4);
        }
    }
    gSnowOut[P] = clamp(S, 0.0, 1.0);
}
"#;

/// UE 5.0/5.1 RDG Compute Shader: Divergence-Free Curl Wind + Staff Shockwave Foliage Clipmap CS.
pub const HYPER_WUKONG_FOLIAGE_CLIPMAP_CS_USF: &str = r#"// WukongHyperPathMod v3.2.0 — Curl Wind + Staff Shockwave Foliage Bend RG16F Clipmap CS
#include "/Engine/Public/Platform.ush"
Texture2D<float2> gBendPrev;
RWTexture2D<float2> gBendOut;
StructuredBuffer<float4> gImpulseCapsules; // (local_x, local_y, radius, weight)
uint gCapsuleCount;
int2 gGridSize;
int2 gShiftCells;
float2 gOriginWorldXY;
float gCellSize;
float gDt;
float gTime;
float gWindStrength;

float2 WbCurlWind(float2 Wp, float T) {
    float A = sin(Wp.x * 0.17 + T * 1.1) * cos(Wp.y * 0.13 - T * 0.8);
    float Dx = 0.17 * cos(Wp.x * 0.17 + T * 1.1) * cos(Wp.y * 0.13 - T * 0.8);
    float Dy = -0.13 * sin(Wp.x * 0.17 + T * 1.1) * sin(Wp.y * 0.13 - T * 0.8);
    return float2(Dy, -Dx) * (gWindStrength * (0.8 + 0.2 * A));
}

[numthreads(8, 8, 1)]
void MainCS(uint3 DTid : SV_DispatchThreadID) {
    int2 P = int2(DTid.xy);
    if (gGridSize.x <= 0 || gGridSize.y <= 0 || P.x >= gGridSize.x || P.y >= gGridSize.y) return;
    int2 Sp = P + gShiftCells;
    float2 Bend = (Sp.x >= 0 && Sp.y >= 0 && Sp.x < gGridSize.x && Sp.y < gGridSize.y)
        ? gBendPrev.Load(int3(Sp, 0)) : float2(0.0, 0.0);
    float2 LocalXY = (float2(P) - float2(gGridSize) * 0.5) * gCellSize;
    Bend = lerp(WbCurlWind(gOriginWorldXY + LocalXY, gTime), Bend, exp(-4.0 * gDt));
    uint N = min(gCapsuleCount, 256u);
    for (uint i = 0; i < N; ++i) {
        float4 Cap = gImpulseCapsules[i];
        float2 Delta = LocalXY - Cap.xy;
        float Dist = length(Delta);
        if (Dist < Cap.z && Cap.z > 1e-4) {
            float2 Dir = (Dist > 1e-4) ? (Delta / Dist) : float2(1.0, 0.0);
            Bend += Dir * ((1.0 - Dist / Cap.z) * Cap.w);
        }
    }
    float Mag = length(Bend);
    if (Mag > 1.0) Bend /= Mag;
    gBendOut[P] = Bend;
}
"#;

/// UE 5.0/5.1 HyperPhysics mod-kit header: Analytical Swept-Capsule / Staff CCD + 240 Hz Fixed Clock.
pub const HYPER_WUKONG_SWEPT_CCD_H: &str = r#"// WukongHyperPathMod v3.2.0 — Analytical Swept-Tube CCD + 240 Hz Decoupled Fixed Clock (UE 5.0/5.1)
#pragma once
#include "CoreMinimal.h"

struct FWbFixedStepClock {
    double FixedDt = 1.0 / 240.0;
    double Accum = 0.0;

    FORCEINLINE int32 Tick(double FrameDt, float& OutAlpha) {
        Accum = FMath::Min(Accum + FMath::Clamp(FrameDt, 0.0, 0.10), FixedDt * 16.0);
        int32 Steps = 0;
        while (Accum >= FixedDt) { Accum -= FixedDt; ++Steps; }
        OutAlpha = (float)FMath::Clamp(Accum / FixedDt, 0.0, 1.0);
        return Steps;
    }
};

FORCEINLINE bool WbSweptSphereHit(
    const FVector3f& P0, const FVector3f& P1, float R0,
    const FVector3f& C, float RC, float& OutT)
{
    const FVector3f Seg = P1 - P0;
    const float Len = Seg.Size();
    if (Len <= 1e-6f) return false;
    const FVector3f Dir = Seg / Len;
    const FVector3f OC = P0 - C;
    const float Rad = R0 + RC;
    const float B = FVector3f::DotProduct(OC, Dir);
    const float Disc = B * B - (FVector3f::DotProduct(OC, OC) - Rad * Rad);
    if (Disc < 0.0f) return false;
    const float Sq = FMath::Sqrt(Disc);
    const float TNear = -B - Sq;
    const float TFar = -B + Sq;
    if (TFar < 0.0f || TNear > Len) return false;
    OutT = FMath::Max(TNear, 0.0f) / Len;
    return true;
}
"#;

/// UE 5.0/5.1 RDG Compute Shader: 4x4x4 Morton-23 Sparse BalTrit64 3D Smoke/Blizzard/Fire Solver.
pub const HYPER_WUKONG_SPARSE_SMOKE_CS_USF: &str = r#"// WukongHyperPathMod v3.3.0 — 4x4x4 Morton-23 Sparse BalTrit64 3D Vorticity-Confined Smoke/Fire CS
#include "/Engine/Public/Platform.ush"
struct FBrickMask { uint2 PosMask; uint2 NegMask; }; // 64-voxel 3-state BalTrit64 (+1 active, 0 halo, -1 air skip)
StructuredBuffer<FBrickMask> gBrickMasks;
RWStructuredBuffer<float4> gBrickVelRho; // 64 cells/brick AoSoA (vx, vy, vz, density)
RWStructuredBuffer<float> gBrickPhi;
uint gActiveBrickCount;
float gDt;
float gVortEps;
float gDamping;

[numthreads(64, 1, 1)]
void MainCS(uint3 Gid : SV_GroupID, uint3 Gtid : SV_GroupThreadID) {
    uint B = Gid.x;
    if (B >= gActiveBrickCount) return;
    uint Cid = Gtid.x;
    uint Word = Cid >> 5;
    uint Bit = 1u << (Cid & 31u);
    uint NegW = (Word == 0u) ? gBrickMasks[B].NegMask.x : gBrickMasks[B].NegMask.y;
    if ((NegW & Bit) != 0u) return; // -1 empty air cell: zero work
    uint Idx = (B << 6) | Cid;
    float4 VR = gBrickVelRho[Idx];
    float Keep = exp(-max(gDamping, 0.0) * gDt);
    float3 V = VR.xyz * Keep;
    V.z += max(VR.w, 0.0) * 0.85 * gDt; // thermal buoyancy along UE5 Z-up axis
    gBrickVelRho[Idx] = float4(V, VR.w * Keep);
}
"#;

/// UE 5.0/5.1 RDG Compute Shader: GPU XPBD Guide-Hair/Fur Strand Solver with FurGroom/StrandCurl + ZCBF.
pub const HYPER_WUKONG_HAIR_GROOM_CS_USF: &str = r#"// WukongHyperPathMod v3.3.0 — GPU XPBD Guide-Hair/Fur Strand Solver (FurGroom/StrandCurl + ZCBF)
#include "/Engine/Public/Platform.ush"
RWStructuredBuffer<float4> gNodes;     // xyz=pos, w=inv_mass
RWStructuredBuffer<float4> gGroomDir;  // xyz=rest groom dir, w=seg_len
uint gStrandCount;
uint gNodesPerStrand;
float gDt;
float gCurlStrength;
float gZcbfMax;

[numthreads(64, 1, 1)]
void MainCS(uint3 DTid : SV_DispatchThreadID) {
    uint S = DTid.x;
    if (S >= gStrandCount || gNodesPerStrand < 2u) return;
    uint Base = S * gNodesPerStrand;
    for (uint i = 1u; i < gNodesPerStrand; ++i) {
        float4 P0 = gNodes[Base + i - 1u];
        float4 P1 = gNodes[Base + i];
        float4 GD = gGroomDir[Base + i];
        if (P1.w <= 0.0) continue;
        float gdLen = length(GD.xyz);
        float3 gdDir = (gdLen > 1e-5) ? (GD.xyz / gdLen) : float3(0.0, 0.0, -1.0);
        float3 Target = P0.xyz + gdDir * GD.w;
        float3 Corr = (Target - P1.xyz) * saturate(gCurlStrength * gDt * 8.0);
        float Len = length(Corr);
        if (gZcbfMax > 0.0 && Len > gZcbfMax) { Corr *= (gZcbfMax / Len); }
        P1.xyz += Corr;
        float3 D = P1.xyz - P0.xyz;
        float DL = max(length(D), 1e-6);
        P1.xyz = P0.xyz + D * (GD.w / DL);
        gNodes[Base + i] = P1;
    }
}
"#;

/// UE 5.0/5.1 HyperPhysics mod-kit header: Zero-Trig PluckerLine3D Parry + ProjQuadric3D Hitbox + SIMD8 Motor.
pub const HYPER_WUKONG_PLUCKER_PARRY_H: &str = r#"// WukongHyperPathMod v3.3.0 — Zero-Trig PluckerLine3D Parry + ProjQuadric3D Hitbox + SIMD8 Motor (UE 5.0/5.1)
#pragma once
#include "CoreMinimal.h"

struct FWbPluckerLine {
    FVector3f D;
    FVector3f M;
    FORCEINLINE static FWbPluckerLine FromRay(const FVector3f& O, const FVector3f& Dir) {
        const FVector3f U = Dir.GetSafeNormal();
        return { U, FVector3f::CrossProduct(O, U) };
    }
    FORCEINLINE float SkewDistance(const FWbPluckerLine& Other) const {
        const FVector3f C = FVector3f::CrossProduct(D, Other.D);
        const float CL = C.Size();
        if (CL <= 1e-6f) {
            const float Sgn = (FVector3f::DotProduct(D, Other.D) >= 0.0f) ? 1.0f : -1.0f;
            return (Other.M * Sgn - M).Size() / FMath::Max(D.Size(), 1e-6f);
        }
        return (FVector3f::DotProduct(D, Other.M) + FVector3f::DotProduct(Other.D, M)) / CL;
    }
};
"#;

/// UE 5.0/5.1 HyperPhysics mod-kit header: 64-Body 3-State BalTrit64 Island Sleeping + Halo Wake.
pub const HYPER_WUKONG_BALTRIT_SLEEP_H: &str = r#"// WukongHyperPathMod v3.3.0 — 64-Body 3-State BalTrit64 Island Sleeping + Halo Wake (UE 5.0/5.1)
#pragma once
#include "CoreMinimal.h"

struct FWbBalTrit64Sleep {
    uint64 Pos = ~0ull; // +1 = Active moving body
    uint64 Neg = 0ull;  // -1 = Asleep (0 = Halo waking/settling)

    FORCEINLINE bool IsAsleep(uint32 Id) const { return (Neg & (1ull << (Id & 63u))) != 0ull; }
    FORCEINLINE void Wake(uint32 Id) { const uint64 B = 1ull << (Id & 63u); Pos |= B; Neg &= ~B; }
    FORCEINLINE void MarkSettling(uint32 Id) { const uint64 B = 1ull << (Id & 63u); Pos &= ~B; Neg &= ~B; }
    FORCEINLINE void Sleep(uint32 Id) { const uint64 B = 1ull << (Id & 63u); Pos &= ~B; Neg |= B; }
};
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wukong_boost_core::probe_wukong_host;

    #[test]
    fn wb_sm5_xpbd_matches_cpu_ref_3iters_and_zcbf_bounds() {
        let a = probe_wukong_host();
        let v = verify_wb_xpbd_sm5_d3d11(a.selected_gpu_idx, &a.gpu_name);
        if cfg!(windows) {
            assert!(v.ok, "SM5.0 XPBD failed: {:?}", v);
            assert!(v.max_abs_diff < 1e-4, "max_abs_diff={}", v.max_abs_diff);
            assert!(v.zcbf_bounded);
        }
    }

    #[test]
    fn wb_morton23_and_pga3d_verify_exact() {
        let (contacts, recall_exact, _) = verify_wb_morton23_broadphase_recall();
        assert!(recall_exact && contacts > 0);
        let (se, ne) = verify_wb_pga3d_motor_chain();
        assert!(se < 1e-5 && ne < 1e-5);
    }

    #[test]
    fn v320_swept_ccd_clock_gyro_sclerp_and_full_gpu_suite() {
        let (ccd_ok, ccd_t, clk_ok, drift_ms) = verify_wb_swept_ccd_and_clock();
        assert!(ccd_ok && ccd_t > 0.0 && ccd_t < 1.0, "ccd_ok={ccd_ok} t={ccd_t}");
        assert!(clk_ok && drift_ms < 4.5, "clk_ok={clk_ok} drift_ms={drift_ms}");
        let (gse, gne, gyro_ok, sclerp_ok) = verify_wb_pga3d_gyro_and_sclerp();
        assert!(gyro_ok && sclerp_ok && gse < 1e-5 && gne < 1e-5, "gyro={gyro_ok} sclerp={sclerp_ok} se={gse} ne={gne}");
        if cfg!(windows) {
            let a = probe_wukong_host();
            let rep = run_wukong_physics_preflight(&a);
            assert!(rep.xpbd_verify.ok, "XPBD failed: {}", rep.xpbd_verify.note);
            assert!(rep.swe_verify.ok, "SWE failed: {}", rep.swe_verify.note);
            assert!(rep.snow_verify.ok, "Snow/Foliage failed: {}", rep.snow_verify.note);
            assert!(rep.all_ok, "preflight failed:\n{}", rep.summary);
        }
        assert!(HYPER_WUKONG_XPBD_COLOR_CS_USF.contains("ResetLambdaCS") && HYPER_WUKONG_XPBD_COLOR_CS_USF.contains("FloorCapsuleCollideCS") && HYPER_WUKONG_XPBD_COLOR_CS_USF.contains("VelUpdateCS"));
    }

    #[test]
    fn v330_multigrid_baltrit_sleep_plucker_simd8_and_devkit_consts() {
        let (mg_ok, db, da, skip, aniso) = verify_wb_sparse_multigrid_and_fiber();
        assert!(mg_ok && da <= db + 1e-4 && skip > 50.0 && aniso >= 35.0, "mg_ok={mg_ok} {db}->{da} skip={skip} aniso={aniso}");
        let (st_ok, sleep_pct, t_dist) = verify_wb_baltrit_sleep_and_tube_contact();
        assert!(st_ok && sleep_pct > 0.0 && t_dist >= 0.399, "st_ok={st_ok} sleep={sleep_pct} dist={t_dist}");
        let (ps_ok, pd, serr) = verify_wb_plucker_parry_and_simd8();
        assert!(ps_ok && (pd - 1.5).abs() < 1e-5 && serr < 1e-4, "ps_ok={ps_ok} pd={pd} serr={serr}");
        assert!(HYPER_WUKONG_SPARSE_SMOKE_CS_USF.contains("gBrickMasks"));
        assert!(HYPER_WUKONG_HAIR_GROOM_CS_USF.contains("gGroomDir"));
        assert!(HYPER_WUKONG_PLUCKER_PARRY_H.contains("SkewDistance"));
        assert!(HYPER_WUKONG_BALTRIT_SLEEP_H.contains("FWbBalTrit64Sleep"));
    }
}
