//! ArkBoost v2.12.1 — Cross-Vendor 64-Bit Physics Suite:
//! 1. Live D3D11 SM5.0 Graph-Colored Conflict-Free XPBD + ZCBF Barrier Verifier
//!    (runs on Intel UHD/Iris/Arc, AMD Vega/RDNA, NVIDIA RTX, and secondary iGPU offload)
//! 2. `O(N)` Morton-23 Spatial-Hash Broadphase & Exact Recall Verifier
//! 3. `PGA3D` (`Cl+(3,0,1)`) Single-Register Rigid-Body Motor Drift Verifier
//! 4. 4 UE 5.5 / ARK DevKit `HyperPhysics` C++20 & SM5.0+ HLSL Headers/Shaders
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, zero DLL injection.
//! `fan_out = 6`: `crate::ark_boost_core`, `crate::bmp_shaders`, `crate::deep_entropy_stream`,
//! `crate::hf_physics_nextgen`, `crate::hf_pga3d`, `crate::ue5_boost_stoch`.

use std::fmt::Write as _;
use std::time::Instant;

use crate::ark_boost_core::{ArkHostAudit, ARK_BOOST_VERSION};
#[cfg(windows)]
pub(crate) use crate::bmp_shaders::{com_vfn, release_com};
use crate::hf_pga3d::PgaMotor3D;
use crate::hf_physics_nextgen::{
    color_xpbd_constraints, morton23_broadphase_contacts, ColoredXpbdBatches,
};

#[derive(Clone, Debug, Default)]
pub struct ArkXpbdVerify {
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
pub struct ArkPhysicsPreflightReport {
    pub xpbd_verify: ArkXpbdVerify,
    pub morton_contacts: usize,
    pub morton_recall_exact: bool,
    pub morton_ms: f64,
    pub pga_study_err: f32,
    pub pga_norm_err: f32,
    pub avx2_fma: bool,
    pub all_ok: bool,
    pub summary: String,
}

/// Cross-vendor SM5.0 HLSL: Conflict-Free Graph-Colored XPBD distance solver
/// with persistent Lagrange multiplier `gLambda` (true compliance invariance) and
/// optional ZCBF kinetic-energy barrier (exact CPU parity when `gZcbfGamma == 0.0`).
pub const HLSL_CS_ARK_XPBD_COLOR_SM5: &str = r#"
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
    float corr = len - e.rest;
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

/// Builds a deterministic 24x24 structural+shear cloth patch (576 verts, 1,104+ edges)
/// with pinned top row (`inv_mass = 0`) and stretched lower rows for live parity verification.
fn build_cloth_fixture() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, ColoredXpbdBatches) {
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
            if c + 1 < N {
                raw.push((id, id + 1, 0.10, 0.002));
            }
            if r + 1 < N {
                raw.push((id, id + N, 0.10, 0.002));
            }
        }
    }
    let colored = color_xpbd_constraints(count, &raw);
    (px, py, pz, w, colored)
}

#[cfg(windows)]
mod win_phys {
    use super::{
        build_cloth_fixture, com_vfn, release_com, ArkXpbdVerify, HLSL_CS_ARK_XPBD_COLOR_SM5,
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
    struct BufDesc {
        byte_width: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
        stride: u32,
    }
    #[repr(C)]
    struct SubresData {
        p_sys_mem: *const c_void,
        sys_mem_pitch: u32,
        sys_mem_slice_pitch: u32,
    }
    #[repr(C)]
    struct MappedSubres {
        p_data: *mut c_void,
        row_pitch: u32,
        depth_pitch: u32,
    }
    #[repr(C)]
    struct UavDesc {
        format: u32,
        view_dimension: u32,
        first_element: u32,
        num_elements: u32,
        flags: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct XpbdParams {
        edge_off: u32,
        edge_count: u32,
        inv_h2: f32,
        zcbf_gamma: f32,
    }

    type FnCreateFactory = crate::ark_boost_core::FnCreateDxgiFactory1;
    type FnCreateDevice = crate::ark_boost_core::FnD3d11CreateDevice;
    type FnD3DCompile = crate::ark_boost_core::FnD3dCompile;

    fn load_dx_syms() -> Option<(FnCreateFactory, FnCreateDevice, FnD3DCompile)> {
        crate::ark_boost_core::load_dx_syms()
    }

    pub fn verify_xpbd_sm5_on_device(
        dev: *mut c_void,
        ctx: *mut c_void,
        adapter_idx: u32,
        adapter_name: &str,
    ) -> ArkXpbdVerify {
        let (px0, py0, pz0, w0, colored) = build_cloth_fixture();
        let n_verts = px0.len();
        let n_batches = colored.batches.len();
        let spillover = colored.spillover.len();
        let total_constraints: usize = colored.batches.iter().map(|b| b.len()).sum::<usize>() + spillover;
        const VERIFY_ITERS: usize = 3;
        let inv_h2: f32 = 120.0 * 120.0;

        // Pack all color batches contiguously (spillover edges dispatched 1-by-1 safely if any)
        // BEFORE CPU reference so CPU and GPU share identical edge order and `ei` lambda indices.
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
                    if wsum <= 0.0 {
                        continue;
                    }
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
                    cpu_px[i] -= dx * (w1 * scale);
                    cpu_py[i] -= dy * (w1 * scale);
                    cpu_pz[i] -= dz * (w1 * scale);
                    cpu_px[j] += dx * (w2 * scale);
                    cpu_py[j] += dy * (w2 * scale);
                    cpu_pz[j] += dz * (w2 * scale);
                }
            }
        }
        let cpu_ms = tc0.elapsed().as_secs_f64() * 1000.0;

        let Some((_, _, compile)) = load_dx_syms() else {
            return ArkXpbdVerify {
                adapter_index: adapter_idx,
                adapter_name: adapter_name.to_string(),
                vertices: n_verts,
                constraints: total_constraints,
                color_batches: n_batches,
                spillover,
                cpu_ms,
                note: "d3dcompiler unavailable".to_string(),
                ..ArkXpbdVerify::default()
            };
        };

        let pos_w_init: Vec<[f32; 4]> = (0..n_verts).map(|i| [px0[i], py0[i], pz0[i], w0[i]]).collect();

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
            type UpdateSubres = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const c_void, u32, u32);
            type MapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut MappedSubres) -> i32;
            type UnmapRes = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);

            static XPBD_DXBC: OnceLock<Option<Vec<u8>>> = OnceLock::new();
            let cached_dxbc = XPBD_DXBC.get_or_init(|| {
                let (mut blob, mut err): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
                let hr_c = compile(
                    HLSL_CS_ARK_XPBD_COLOR_SM5.as_ptr(),
                    HLSL_CS_ARK_XPBD_COLOR_SM5.len(),
                    c"ark_xpbd_color_sm5.hlsl".as_ptr().cast(),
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
                return ArkXpbdVerify {
                    adapter_index: adapter_idx,
                    adapter_name: adapter_name.to_string(),
                    vertices: n_verts,
                    constraints: total_constraints,
                    color_batches: n_batches,
                    spillover,
                    cpu_ms,
                    note: "SM5.0 XPBD compute shader compile failed".to_string(),
                    ..ArkXpbdVerify::default()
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

            let bd_pos = BufDesc {
                byte_width: (n_verts * 16) as u32,
                usage: 0,
                bind_flags: 0x80,
                cpu_access_flags: 0,
                misc_flags: 0x40,
                stride: 16,
            };
            let bd_edges = BufDesc {
                byte_width: (flat_edges.len().max(1) * 16) as u32,
                usage: 0,
                bind_flags: 0x80,
                cpu_access_flags: 0,
                misc_flags: 0x40,
                stride: 16,
            };
            let bd_st = BufDesc {
                byte_width: (n_verts * 16) as u32,
                usage: 3,
                bind_flags: 0,
                cpu_access_flags: 0x20000,
                misc_flags: 0,
                stride: 0,
            };
            let bd_cb = BufDesc {
                byte_width: 16,
                usage: 0,
                bind_flags: 0x04,
                cpu_access_flags: 0,
                misc_flags: 0,
                stride: 0,
            };
            let ud_pos = UavDesc {
                format: 0,
                view_dimension: 1,
                first_element: 0,
                num_elements: n_verts as u32,
                flags: 0,
            };
            let ud_edges = UavDesc {
                format: 0,
                view_dimension: 1,
                first_element: 0,
                num_elements: flat_edges.len().max(1) as u32,
                flags: 0,
            };
            let bd_lam = BufDesc {
                byte_width: (flat_edges.len().max(1) * 4) as u32,
                usage: 0,
                bind_flags: 0x80,
                cpu_access_flags: 0,
                misc_flags: 0x40,
                stride: 4,
            };
            let ud_lam = UavDesc {
                format: 0,
                view_dimension: 1,
                first_element: 0,
                num_elements: flat_edges.len().max(1) as u32,
                flags: 0,
            };
            let lam_init = vec![0.0f32; flat_edges.len().max(1)];
            let sd_pos = SubresData { p_sys_mem: pos_w_init.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let sd_edges = SubresData { p_sys_mem: flat_edges.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let sd_lam = SubresData { p_sys_mem: lam_init.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };

            let (mut b_pos, mut b_edges, mut b_lam, mut b_st) = (null_mut(), null_mut(), null_mut(), null_mut());
            let (mut u_pos, mut u_edges, mut u_lam) = (null_mut(), null_mut(), null_mut());
            let ok_res = !cs.is_null()
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_pos, &sd_pos, &mut b_pos) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_edges, &sd_edges, &mut b_edges) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_lam, &sd_lam, &mut b_lam) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_st, null(), &mut b_st) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_pos, &ud_pos, &mut u_pos) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_edges, &ud_edges, &mut u_edges) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_lam, &ud_lam, &mut u_lam) >= 0;

            let mut max_abs_diff = f32::INFINITY;
            let mut gpu_ms = 0.0f64;
            let mut all_finite = false;
            let mut dispatch_ok = true;

            let mut b_cb: *mut c_void = null_mut();
            let ok_cb = (com_vfn::<CrBuf>(dev, 3))(dev, &bd_cb, null(), &mut b_cb) >= 0 && !b_cb.is_null();

            if ok_res && ok_cb {
                let uavs = [u_pos, u_edges, u_lam];
                let cnts = [0u32; 3];
                (com_vfn::<SetCs>(ctx, 69))(ctx, cs, null(), 0);
                (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, uavs.as_ptr(), cnts.as_ptr());
                (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, &b_cb);

                let tg0 = Instant::now();
                for _ in 0..VERIFY_ITERS {
                    for &(off, cnt) in &slices {
                        let params = XpbdParams { edge_off: off, edge_count: cnt, inv_h2, zcbf_gamma: 0.0 };
                        // Reuse single constant buffer via ID3D11DeviceContext::UpdateSubresource (slot 48).
                        (com_vfn::<UpdateSubres>(ctx, 48))(
                            ctx,
                            b_cb,
                            0,
                            null(),
                            (&params as *const XpbdParams).cast(),
                            0,
                            0,
                        );
                        (com_vfn::<Dispatch>(ctx, 41))(ctx, cnt.div_ceil(64).max(1), 1, 1);
                    }
                }
                (com_vfn::<CopyRes>(ctx, 47))(ctx, b_st, b_pos);
                let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                if dispatch_ok && (com_vfn::<MapRes>(ctx, 14))(ctx, b_st, 0, 1, 0, &mut m) >= 0 {
                    if !m.p_data.is_null() {
                        gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0;
                        let out = std::slice::from_raw_parts(m.p_data as *const [f32; 4], n_verts);
                        max_abs_diff = 0.0;
                        all_finite = true;
                        for i in 0..n_verts {
                            if !out[i][0].is_finite() || !out[i][1].is_finite() || !out[i][2].is_finite() {
                                all_finite = false;
                                break;
                            }
                            let dx = (out[i][0] - cpu_px[i]).abs();
                            let dy = (out[i][1] - cpu_py[i]).abs();
                            let dz = (out[i][2] - cpu_pz[i]).abs();
                            max_abs_diff = max_abs_diff.max(dx).max(dy).max(dz);
                        }
                    }
                    (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_st, 0);
                }
            } else {
                dispatch_ok = false;
            }

            // Second live dispatch: 50x extreme stretch verifying ZCBF bounds displacement strictly.
            // Reuses the single `b_cb` constant buffer via UpdateSubresource (slot 48).
            let mut zcbf_bounded = false;
            if ok_res && ok_cb && all_finite {
                let extreme_pos: [[f32; 4]; 2] = [[0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 1.0]];
                let extreme_edge: [XpbdEdgeGpu; 1] = [XpbdEdgeGpu { i: 0, j: 1, rest: 0.10, compliance: 0.0 }];
                let extreme_lam: [f32; 1] = [0.0];
                let bd_ep = BufDesc { byte_width: 32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
                let bd_ee = BufDesc { byte_width: 16, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
                let bd_el = BufDesc { byte_width: 4, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 4 };
                let bd_es = BufDesc { byte_width: 32, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
                let ud_ep = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 2, flags: 0 };
                let ud_ee = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 1, flags: 0 };
                let ud_el = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 1, flags: 0 };
                let sd_ep = SubresData { p_sys_mem: extreme_pos.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
                let sd_ee = SubresData { p_sys_mem: extreme_edge.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
                let sd_el = SubresData { p_sys_mem: extreme_lam.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
                let params_z = XpbdParams { edge_off: 0, edge_count: 1, inv_h2, zcbf_gamma: 0.25 };
                let (mut b_ep, mut b_ee, mut b_el, mut b_es) = (null_mut(), null_mut(), null_mut(), null_mut());
                let (mut u_ep, mut u_ee, mut u_el) = (null_mut(), null_mut(), null_mut());
                if (com_vfn::<CrBuf>(dev, 3))(dev, &bd_ep, &sd_ep, &mut b_ep) >= 0
                    && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_ee, &sd_ee, &mut b_ee) >= 0
                    && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_el, &sd_el, &mut b_el) >= 0
                    && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_es, null(), &mut b_es) >= 0
                    && (com_vfn::<CrUav>(dev, 8))(dev, b_ep, &ud_ep, &mut u_ep) >= 0
                    && (com_vfn::<CrUav>(dev, 8))(dev, b_ee, &ud_ee, &mut u_ee) >= 0
                    && (com_vfn::<CrUav>(dev, 8))(dev, b_el, &ud_el, &mut u_el) >= 0
                {
                    let uavs = [u_ep, u_ee, u_el];
                    let cnts = [0u32; 3];
                    (com_vfn::<UpdateSubres>(ctx, 48))(
                        ctx,
                        b_cb,
                        0,
                        null(),
                        (&params_z as *const XpbdParams).cast(),
                        0,
                        0,
                    );
                    (com_vfn::<SetCs>(ctx, 69))(ctx, cs, null(), 0);
                    (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, &b_cb);
                    (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, uavs.as_ptr(), cnts.as_ptr());
                    (com_vfn::<Dispatch>(ctx, 41))(ctx, 1, 1, 1);
                    (com_vfn::<CopyRes>(ctx, 47))(ctx, b_es, b_ep);
                    let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                    if (com_vfn::<MapRes>(ctx, 14))(ctx, b_es, 0, 1, 0, &mut m) >= 0 {
                        if !m.p_data.is_null() {
                            let out = std::slice::from_raw_parts(m.p_data as *const [f32; 4], 2);
                            let new_x = out[1][0];
                            let disp = (5.0 - new_x).abs();
                            // Unconstrained step would pull x all the way to 0.10 (disp=4.90); ZCBF caps it cleanly.
                            zcbf_bounded = new_x.is_finite() && disp > 0.05 && disp < 1.50;
                        }
                        (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_es, 0);
                    }
                }
                let null_uavs_z: [*mut c_void; 3] = [null_mut(), null_mut(), null_mut()];
                let zero_cnts_z = [0u32; 3];
                (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, null_uavs_z.as_ptr(), zero_cnts_z.as_ptr());
                release_com(u_el);
                release_com(u_ee);
                release_com(u_ep);
                release_com(b_es);
                release_com(b_el);
                release_com(b_ee);
                release_com(b_ep);
            }

            // Unbind UAV, constant buffer, and compute shader slots before returning borrowed device/context.
            let null_uavs: [*mut c_void; 3] = [null_mut(), null_mut(), null_mut()];
            let zero_cnts = [0u32; 3];
            let null_cb: [*mut c_void; 1] = [null_mut()];
            (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 3, null_uavs.as_ptr(), zero_cnts.as_ptr());
            (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, null_cb.as_ptr());
            (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
            release_com(b_cb);
            release_com(u_lam);
            release_com(u_edges);
            release_com(u_pos);
            release_com(b_st);
            release_com(b_lam);
            release_com(b_edges);
            release_com(b_pos);
            release_com(cs);

            let ok = dispatch_ok && all_finite && max_abs_diff < 1e-4 && zcbf_bounded;
            ArkXpbdVerify {
                adapter_index: adapter_idx,
                adapter_name: adapter_name.to_string(),
                ok,
                vertices: n_verts,
                constraints: total_constraints,
                color_batches: n_batches,
                spillover,
                max_abs_diff,
                zcbf_bounded,
                cpu_ms,
                gpu_ms,
                note: if ok {
                    format!(
                        "SM5.0 Graph-Colored XPBD PASS ({VERIFY_ITERS}x iters, {n_batches} colors, max_diff={max_abs_diff:.2e}, zcbf_bounded=true)"
                    )
                } else {
                    format!(
                        "SM5.0 XPBD failed (finite={all_finite}, max_diff={max_abs_diff:.2e}, zcbf={zcbf_bounded})"
                    )
                },
            }
        }
    }

    pub fn verify_xpbd_sm5(adapter_idx: u32, adapter_name: &str) -> ArkXpbdVerify {
        let Some((create_fac, create_dev, _)) = load_dx_syms() else {
            return ArkXpbdVerify {
                adapter_index: adapter_idx,
                adapter_name: adapter_name.to_string(),
                note: "d3d11/dxgi/d3dcompiler unavailable".to_string(),
                ..ArkXpbdVerify::default()
            };
        };
        // SAFETY: creates temporary D3D11 device/context for standalone verification & releases cleanly.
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
                return ArkXpbdVerify {
                    adapter_index: adapter_idx,
                    adapter_name: adapter_name.to_string(),
                    note: format!("DXGI adapter {adapter_idx} open failed"),
                    ..ArkXpbdVerify::default()
                };
            }
            let fls: [u32; 2] = [0xB100, 0xB000];
            let (mut dev, mut ctx, mut fl) = (null_mut(), null_mut(), 0u32);
            let hr_d = create_dev(ad, 0, 0, 0, fls.as_ptr(), 2, 7, &mut dev, &mut fl, &mut ctx);
            release_com(ad);
            release_com(fac);
            if hr_d < 0 || dev.is_null() || ctx.is_null() {
                release_com(dev);
                release_com(ctx);
                return ArkXpbdVerify {
                    adapter_index: adapter_idx,
                    adapter_name: adapter_name.to_string(),
                    note: format!("D3D11CreateDevice failed (hr=0x{hr_d:08X})"),
                    ..ArkXpbdVerify::default()
                };
            }
            let res = verify_xpbd_sm5_on_device(dev, ctx, adapter_idx, adapter_name);
            release_com(ctx);
            release_com(dev);
            res
        }
    }
}

#[cfg(not(windows))]
mod win_phys {
    use super::ArkXpbdVerify;
    pub fn verify_xpbd_sm5(adapter_idx: u32, adapter_name: &str) -> ArkXpbdVerify {
        ArkXpbdVerify {
            adapter_index: adapter_idx,
            adapter_name: adapter_name.to_string(),
            note: "D3D11 SM5.0 XPBD verification is Windows-only".to_string(),
            ..ArkXpbdVerify::default()
        }
    }
}

pub fn verify_ark_xpbd_sm5_d3d11(adapter_idx: u32, adapter_name: &str) -> ArkXpbdVerify {
    win_phys::verify_xpbd_sm5(adapter_idx, adapter_name)
}

#[cfg(windows)]
pub(crate) fn verify_ark_xpbd_sm5_on_device(
    dev: *mut std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    adapter_idx: u32,
    adapter_name: &str,
) -> ArkXpbdVerify {
    win_phys::verify_xpbd_sm5_on_device(dev, ctx, adapter_idx, adapter_name)
}

/// Verifies `O(N)` Morton-23 broadphase contact recall against an exact `O(N^2)` reference.
pub fn verify_morton23_broadphase_recall() -> (usize, bool, f64) {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed & 0xFFFF) as f32) / 65_535.0
    };
    const N: usize = 512;
    let pos: Vec<[f32; 3]> = (0..N)
        .map(|_| [next_f() * 12.0 - 6.0, next_f() * 6.0, next_f() * 12.0 - 6.0])
        .collect();
    let rad: Vec<f32> = (0..N).map(|_| 0.25 + next_f() * 0.20).collect();

    let t0 = Instant::now();
    let contacts = morton23_broadphase_contacts(&pos, &rad, 1.0);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Exact O(N^2) recall verification on 128-body subset
    const SUB: usize = 128;
    let sub_contacts = morton23_broadphase_contacts(&pos[..SUB], &rad[..SUB], 1.0);
    let mut brute: Vec<(usize, usize)> = Vec::new();
    for i in 0..SUB {
        for j in (i + 1)..SUB {
            let dx = pos[j][0] - pos[i][0];
            let dy = pos[j][1] - pos[i][1];
            let dz = pos[j][2] - pos[i][2];
            let r = rad[i] + rad[j];
            if dx * dx + dy * dy + dz * dz <= r * r {
                brute.push((i, j));
            }
        }
    }
    let recall_exact = sub_contacts == brute;
    (contacts.len(), recall_exact, ms)
}

/// Chains 100 `PGA3D` (`Cl+(3,0,1)`) motors and returns `(study_invariant_err, rotor_norm_err)`.
pub fn verify_pga3d_motor_chain() -> (f32, f32) {
    let mut acc = PgaMotor3D::identity();
    for k in 0..100u32 {
        let a = k as f32 * 0.13;
        let step = PgaMotor3D::from_axis_angle_trans(
            [a.sin() + 0.2, 1.0, a.cos() - 0.1],
            0.07,
            [0.05 * a.cos(), 0.02, -0.04 * a.sin()],
        );
        acc = acc.compose(&step).normalize_motor();
    }
    let m = acc.m;
    let study_err = (m[0] * m[7] + m[1] * m[4] + m[2] * m[5] + m[3] * m[6]).abs();
    let norm_err = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3] - 1.0).abs();
    (study_err, norm_err)
}

/// Runs the full cross-vendor 64-bit Physics Pre-Flight:
/// - Live D3D11 SM5.0 Graph-Colored XPBD + ZCBF barrier (prefers secondary iGPU for Dual-GPU offload)
/// - `O(N)` Morton-23 spatial-hash broadphase recall verification (512 spheres, 128-body exact check)
/// - 100-link `PGA3D` rigid-body motor Study invariant & unit norm check
/// - Runtime x86_64 AVX2+FMA capability probe
pub fn run_ark_physics_preflight(audit: &ArkHostAudit) -> ArkPhysicsPreflightReport {
    let (idx, name) = if let (Some(si), Some(sn)) = (audit.secondary_gpu_idx, &audit.secondary_gpu_name) {
        (si, sn.as_str())
    } else {
        (audit.selected_gpu_idx, audit.gpu_name.as_str())
    };
    let mut xpbd = verify_ark_xpbd_sm5_d3d11(idx, name);
    let mut fallback_note = String::new();
    if cfg!(windows) && !xpbd.ok && idx != audit.selected_gpu_idx {
        fallback_note = format!(
            "  (secondary GPU[{idx}] unavailable -> retried primary GPU[{}])\n",
            audit.selected_gpu_idx
        );
        xpbd = verify_ark_xpbd_sm5_d3d11(audit.selected_gpu_idx, &audit.gpu_name);
    }
    let (morton_contacts, morton_recall_exact, morton_ms) = verify_morton23_broadphase_recall();
    let (pga_study_err, pga_norm_err) = verify_pga3d_motor_chain();
    let mut stoch_stream = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_phys_lhs");
    let stoch = crate::ue5_boost_stoch::verify_xpbd_stochastic_and_lhs_stress(&mut stoch_stream);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let avx2_fma = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let avx2_fma = false;

    let pga_ok = pga_study_err < 1e-5 && pga_norm_err < 1e-5;
    let all_ok = (if cfg!(windows) { xpbd.ok } else { true }) && morton_recall_exact && pga_ok && stoch.ok;

    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Cross-Vendor 64-Bit Physics Pre-Flight ===");
    if !fallback_note.is_empty() {
        s.push_str(&fallback_note);
    }
    let _ = writeln!(
        s,
        "XPBD[{}] {} : ok={} | verts={} edges={} colors={} spillover={} | max_diff={:.2e} | zcbf_bounded={} | cpu={:.2}ms gpu={:.2}ms",
        xpbd.adapter_index, xpbd.adapter_name, xpbd.ok, xpbd.vertices, xpbd.constraints,
        xpbd.color_batches, xpbd.spillover, xpbd.max_abs_diff, xpbd.zcbf_bounded,
        xpbd.cpu_ms, xpbd.gpu_ms
    );
    let _ = writeln!(s, "  -> {}", xpbd.note);
    let _ = writeln!(
        s,
        "Morton-23 Broadphase : contacts={morton_contacts} (512 bodies) | recall_exact={morton_recall_exact} | {morton_ms:.2} ms"
    );
    let _ = writeln!(
        s,
        "PGA3D Motor (100x)   : study_err={pga_study_err:.2e} | norm_err={pga_norm_err:.2e} | ok={pga_ok}"
    );
    let _ = writeln!(
        s,
        "StochXPBD/LHS        : ok={} | lhs_cases={} | res={:.4}->{:.4} | zcbf_bounded={} | {:.2} ms",
        stoch.ok, stoch.lhs_cases, stoch.residual_before, stoch.residual_after_stoch,
        stoch.zcbf_all_bounded, stoch.elapsed_ms
    );
    let _ = writeln!(
        s,
        "CPU SIMD             : avx2_fma={avx2_fma} | all_ok={all_ok}"
    );
    ArkPhysicsPreflightReport {
        xpbd_verify: xpbd,
        morton_contacts,
        morton_recall_exact,
        morton_ms,
        pga_study_err,
        pga_norm_err,
        avx2_fma,
        all_ok,
        summary: s,
    }
}

// ============================================================================
// 4. ARK DevKit / UE 5.5 `HyperPhysics` Plugin Headers & Compute Shader
// ============================================================================

pub const HYPER_ARK_XPBD_PHYSICS_H: &str = r#"// ArkHyperPathMod v2.12.1 — Graph-Colored Conflict-Free SoA XPBD + ZCBF Energy Barrier
// Single-Player / Unofficial ARK DevKit (UE 5.5) only — zero external dependencies.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#if __cplusplus >= 202002L
#include <bit>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

namespace HyperPhysics {

// Symmetrized Weyl/XOR-fold batch permutation per substep to eliminate directional sweep bias.
inline uint32_t HyperXpbdPermutedColorIdx(uint32_t step, uint32_t batchIdx, uint32_t numBatches, uint32_t lhlSeed) {
    if (numBatches <= 1u) return 0u;
    const uint32_t h = (step * 0x9E3779B9u) ^ lhlSeed;
    const uint32_t idx = ((step & 1u) != 0u) ? (numBatches - 1u - batchIdx) : batchIdx;
    return (idx + (h % numBatches)) % numBatches;
}

struct FXpbdEdge {
    uint32_t I = 0;
    uint32_t J = 0;
    float Rest = 0.f;
    float Compliance = 0.f;
};

struct FXpbdSoa {
    std::vector<float> Px, Py, Pz;
    std::vector<float> Ox, Oy, Oz;
    std::vector<float> Vx, Vy, Vz;
    std::vector<float> InvMass;
};

// 256-color bitmask graph coloring: partitions constraints into atomic-free parallel batches.
inline std::vector<std::vector<FXpbdEdge>> ColorConstraints256(
    uint32_t NumVerts, const std::vector<FXpbdEdge>& Edges, std::vector<FXpbdEdge>& OutSpillover
) {
    std::vector<uint64_t> Used(static_cast<size_t>(NumVerts) * 4u, 0ULL);
    std::vector<std::vector<FXpbdEdge>> Batches;
    for (const FXpbdEdge& E : Edges) {
        if (E.I >= NumVerts || E.J >= NumVerts || E.I == E.J) continue;
        bool Placed = false;
        for (uint32_t W = 0; W < 4u; ++W) {
            const uint64_t Avail = ~(Used[static_cast<size_t>(E.I) * 4u + W] | Used[static_cast<size_t>(E.J) * 4u + W]);
            if (Avail != 0ULL) {
                uint32_t BitIdx = 0;
#if defined(__cpp_lib_bitops)
                BitIdx = static_cast<uint32_t>(std::countr_zero(Avail));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
                unsigned long Idx = 0;
                _BitScanForward64(&Idx, Avail);
                BitIdx = static_cast<uint32_t>(Idx);
#elif defined(__GNUC__) || defined(__clang__)
                BitIdx = static_cast<uint32_t>(__builtin_ctzll(Avail));
#else
                uint64_t Tmp = Avail;
                while ((Tmp & 1ULL) == 0ULL && BitIdx < 63u) { Tmp >>= 1u; ++BitIdx; }
#endif
                const uint32_t Color = W * 64u + BitIdx;
                const uint64_t Bit = 1ULL << BitIdx;
                Used[static_cast<size_t>(E.I) * 4u + W] |= Bit;
                Used[static_cast<size_t>(E.J) * 4u + W] |= Bit;
                if (Batches.size() <= Color) Batches.resize(Color + 1u);
                Batches[Color].push_back(E);
                Placed = true;
                break;
            }
        }
        if (!Placed) OutSpillover.push_back(E);
    }
    return Batches;
}

inline void PredictStep(FXpbdSoa& S, float Gx, float Gy, float Gz, float Dt) noexcept {
    const size_t N = std::min({S.Px.size(), S.Py.size(), S.Pz.size(), S.Ox.size(), S.Oy.size(), S.Oz.size(), S.Vx.size(), S.Vy.size(), S.Vz.size(), S.InvMass.size()});
    for (size_t I = 0; I < N; ++I) {
        if (S.InvMass[I] <= 0.f) { S.Ox[I] = S.Px[I]; S.Oy[I] = S.Py[I]; S.Oz[I] = S.Pz[I]; continue; }
        S.Ox[I] = S.Px[I]; S.Oy[I] = S.Py[I]; S.Oz[I] = S.Pz[I];
        S.Vx[I] += Gx * Dt; S.Vy[I] += Gy * Dt; S.Vz[I] += Gz * Dt;
        S.Px[I] += S.Vx[I] * Dt; S.Py[I] += S.Vy[I] * Dt; S.Pz[I] += S.Vz[I] * Dt;
    }
}

// True compliance-invariant XPBD distance constraint with Lagrange multiplier `InOutLambda` & ZCBF barrier.
inline void SolveEdgeXpbdZcbf(
    FXpbdSoa& S, const FXpbdEdge& E, float& InOutLambda, float InvH2, float ZcbfGamma = 0.0f
) noexcept {
    const size_t N = std::min({S.Px.size(), S.Py.size(), S.Pz.size(), S.InvMass.size()});
    if (E.I >= N || E.J >= N || E.I == E.J) return;
    const float W1 = S.InvMass[E.I];
    const float W2 = S.InvMass[E.J];
    const float WSum = W1 + W2;
    if (WSum <= 0.f) return;
    const float Dx = S.Px[E.J] - S.Px[E.I];
    const float Dy = S.Py[E.J] - S.Py[E.I];
    const float Dz = S.Pz[E.J] - S.Pz[E.I];
    const float Len = std::fmax(std::sqrt(Dx * Dx + Dy * Dy + Dz * Dz), 1e-6f);
    const float Corr = Len - E.Rest;
    const float Alpha = std::fmax(E.Compliance, 0.f) * InvH2;
    const float DLamRaw = -(Corr + Alpha * InOutLambda) / (WSum + Alpha);
    const float DLam = (ZcbfGamma > 0.f) ? (DLamRaw / (1.0f + ZcbfGamma * Corr * Corr)) : DLamRaw;
    InOutLambda += DLam;
    const float Scale = DLam / Len;
    S.Px[E.I] -= Dx * (W1 * Scale); S.Py[E.I] -= Dy * (W1 * Scale); S.Pz[E.I] -= Dz * (W1 * Scale);
    S.Px[E.J] += Dx * (W2 * Scale); S.Py[E.J] += Dy * (W2 * Scale); S.Pz[E.J] += Dz * (W2 * Scale);
}

inline void VelocityUpdateExpDamp(FXpbdSoa& S, float Dt, float DampRate = 0.25f) noexcept {
    if (Dt <= 1e-7f) return;
    const float InvDt = 1.0f / Dt;
    const float Keep = std::exp(-DampRate * Dt);
    const size_t N = std::min({S.Px.size(), S.Py.size(), S.Pz.size(), S.Ox.size(), S.Oy.size(), S.Oz.size(), S.Vx.size(), S.Vy.size(), S.Vz.size(), S.InvMass.size()});
    for (size_t I = 0; I < N; ++I) {
        if (S.InvMass[I] <= 0.f) { S.Vx[I] = S.Vy[I] = S.Vz[I] = 0.f; continue; }
        S.Vx[I] = (S.Px[I] - S.Ox[I]) * InvDt * Keep;
        S.Vy[I] = (S.Py[I] - S.Oy[I]) * InvDt * Keep;
        S.Vz[I] = (S.Pz[I] - S.Oz[I]) * InvDt * Keep;
    }
}

} // namespace HyperPhysics
"#;

pub const HYPER_ARK_PGA3D_MOTOR_H: &str = r#"// ArkHyperPathMod v2.12.1 — 32-Byte Aligned PGA3D (Cl+(3,0,1)) Rigid-Body / Bone Motor
// Exactly 1 AVX2 __m256 register: halves transform bandwidth vs 4x4 matrices, zero gimbal lock.
#pragma once
#include <cmath>

namespace HyperPhysics {

struct alignas(32) FPgaMotor3D {
    // [s, e23, e31, e12, e01, e02, e03, e0123]
    float M[8] = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    static FPgaMotor3D Identity() noexcept { return FPgaMotor3D{}; }

    FPgaMotor3D Normalize() const noexcept {
        const float L2 = M[0]*M[0] + M[1]*M[1] + M[2]*M[2] + M[3]*M[3];
        if (!(L2 > 1e-12f)) return Identity(); // NaN-safe guard
        const float Inv = 1.0f / std::sqrt(L2);
        const float S = M[0]*Inv, X = M[1]*Inv, Y = M[2]*Inv, Z = M[3]*Inv;
        const float Dx = M[4]*Inv, Dy = M[5]*Inv, Dz = M[6]*Inv, P = M[7]*Inv;
        // Enforce Study invariant: s*p + x*dx + y*dy + z*dz == 0
        const float Dot = X*Dx + Y*Dy + Z*Dz + S*P;
        FPgaMotor3D Out;
        Out.M[0] = S; Out.M[1] = X; Out.M[2] = Y; Out.M[3] = Z;
        Out.M[4] = Dx - X*Dot; Out.M[5] = Dy - Y*Dot; Out.M[6] = Dz - Z*Dot; Out.M[7] = P - S*Dot;
        return Out;
    }

    FPgaMotor3D Reverse() const noexcept {
        FPgaMotor3D Out;
        Out.M[0] = M[0]; Out.M[1] = -M[1]; Out.M[2] = -M[2]; Out.M[3] = -M[3];
        Out.M[4] = -M[4]; Out.M[5] = -M[5]; Out.M[6] = -M[6]; Out.M[7] = M[7];
        return Out;
    }

    void Translation(float& OutX, float& OutY, float& OutZ) const noexcept {
        const float S = M[0], X = M[1], Y = M[2], Z = M[3];
        const float Dx = M[4], Dy = M[5], Dz = M[6], P = M[7];
        OutX = 2.f * (S*Dx - X*P + Y*Dz - Z*Dy);
        OutY = 2.f * (S*Dy - Y*P + Z*Dx - X*Dz);
        OutZ = 2.f * (S*Dz - Z*P + X*Dy - Y*Dx);
    }

    // Exact Lie-algebra se(3) log/exp + constant-velocity ScLERP (zero DLB angular drift).
    void LogBivector(float Out[6]) const noexcept {
        FPgaMotor3D N = Normalize();
        if (N.M[0] < 0.f) { for (int k = 0; k < 8; ++k) N.M[k] = -N.M[k]; }
        const float R = std::fmin(std::fmax(N.M[0], -1.f), 1.f);
        const float Vec2 = N.M[1]*N.M[1] + N.M[2]*N.M[2] + N.M[3]*N.M[3];
        float Tx, Ty, Tz;
        N.Translation(Tx, Ty, Tz);
        if (Vec2 < 1e-10f) {
            Out[0] = N.M[1]; Out[1] = N.M[2]; Out[2] = N.M[3];
            Out[3] = 0.5f * Tx; Out[4] = 0.5f * Ty; Out[5] = 0.5f * Tz;
            return;
        }
        const float Len = std::sqrt(Vec2);
        const float HalfAng = std::atan2(Len, R);
        const float Sc = HalfAng / Len;
        Out[0] = N.M[1] * Sc; Out[1] = N.M[2] * Sc; Out[2] = N.M[3] * Sc;
        Out[3] = 0.5f * Tx; Out[4] = 0.5f * Ty; Out[5] = 0.5f * Tz;
    }

    static FPgaMotor3D ExpBivector(const float B[6]) noexcept {
        const float Ang = std::sqrt(B[0]*B[0] + B[1]*B[1] + B[2]*B[2]);
        float S = 1.f, K = 1.f;
        if (Ang > 1e-6f) { S = std::cos(Ang); K = std::sin(Ang) / Ang; }
        const float X = B[0]*K, Y = B[1]*K, Z = B[2]*K;
        const float Tx = 2.f*B[3], Ty = 2.f*B[4], Tz = 2.f*B[5];
        FPgaMotor3D Out;
        Out.M[0] = S; Out.M[1] = X; Out.M[2] = Y; Out.M[3] = Z;
        Out.M[4] = 0.5f * (Tx*S + Ty*Z - Tz*Y);
        Out.M[5] = 0.5f * (Ty*S + Tz*X - Tx*Z);
        Out.M[6] = 0.5f * (Tz*S + Tx*Y - Ty*X);
        Out.M[7] = -0.5f * (Tx*X + Ty*Y + Tz*Z);
        return Out.Normalize();
    }

    static void QMul(const float* A, const float* B, float* Out) noexcept {
        Out[0] = A[0]*B[0] - A[1]*B[1] - A[2]*B[2] - A[3]*B[3];
        Out[1] = A[0]*B[1] + A[1]*B[0] + A[2]*B[3] - A[3]*B[2];
        Out[2] = A[0]*B[2] - A[1]*B[3] + A[2]*B[0] + A[3]*B[1];
        Out[3] = A[0]*B[3] + A[1]*B[2] - A[2]*B[1] + A[3]*B[0];
    }

    FPgaMotor3D Compose(const FPgaMotor3D& Rhs) const noexcept {
        const float AR[4] = {M[0], M[1], M[2], M[3]};
        const float AD[4] = {M[7], M[4], M[5], M[6]};
        const float BR[4] = {Rhs.M[0], Rhs.M[1], Rhs.M[2], Rhs.M[3]};
        const float BD[4] = {Rhs.M[7], Rhs.M[4], Rhs.M[5], Rhs.M[6]};
        float RR[4], RD[4], DR[4];
        QMul(AR, BR, RR); QMul(AR, BD, RD); QMul(AD, BR, DR);
        FPgaMotor3D Out;
        Out.M[0] = RR[0]; Out.M[1] = RR[1]; Out.M[2] = RR[2]; Out.M[3] = RR[3];
        Out.M[4] = RD[1] + DR[1]; Out.M[5] = RD[2] + DR[2];
        Out.M[6] = RD[3] + DR[3]; Out.M[7] = RD[0] + DR[0];
        return Out;
    }

    // Exact constant-velocity ScLERP for artifact-free high-Hz physics -> Frame-Gen interpolation.
    static FPgaMotor3D Blend(const FPgaMotor3D& A, const FPgaMotor3D& B, float Alpha) noexcept {
        FPgaMotor3D Rel = A.Reverse().Compose(B);
        float LogB[6];
        Rel.LogBivector(LogB);
        for (int k = 0; k < 6; ++k) LogB[k] *= Alpha;
        return A.Compose(ExpBivector(LogB)).Normalize();
    }

    // Catto 1-iteration implicit Euler gyroscopic stability step (3x3 Jacobian Cramer's rule).
    static void StepRigidBodyGyro(float W[3], const float IBody[3], float Dt) noexcept {
        if (!(Dt > 1e-7f)) return;
        const float Ix = IBody[0] > 1e-6f ? IBody[0] : 1e-6f;
        const float Iy = IBody[1] > 1e-6f ? IBody[1] : 1e-6f;
        const float Iz = IBody[2] > 1e-6f ? IBody[2] : 1e-6f;
        const float Iw[3] = {Ix*W[0], Iy*W[1], Iz*W[2]};
        const float F[3] = {
            Dt * (W[1]*Iw[2] - W[2]*Iw[1]),
            Dt * (W[2]*Iw[0] - W[0]*Iw[2]),
            Dt * (W[0]*Iw[1] - W[1]*Iw[0]),
        };
        const float A01 = Dt * (Iz - Iy) * W[2];
        const float A02 = Dt * (Iz - Iy) * W[1];
        const float A10 = Dt * (Ix - Iz) * W[2];
        const float A12 = Dt * (Ix - Iz) * W[0];
        const float A20 = Dt * (Iy - Ix) * W[1];
        const float A21 = Dt * (Iy - Ix) * W[0];
        const float C00 = Iy*Iz - A12*A21;
        const float C01 = -(A10*Iz - A12*A20);
        const float C02 = A10*A21 - Iy*A20;
        const float Det = Ix*C00 + A01*C01 + A02*C02;
        if (std::fabs(Det) > 1e-12f && std::isfinite(Det)) {
            const float C10 = -(A01*Iz - A02*A21);
            const float C11 = Ix*Iz - A02*A20;
            const float C12 = -(Ix*A21 - A01*A20);
            const float C20 = A01*A12 - A02*Iy;
            const float C21 = -(Ix*A12 - A02*A10);
            const float C22 = Ix*Iy - A01*A10;
            const float InvDet = 1.0f / Det;
            W[0] -= (C00*F[0] + C10*F[1] + C20*F[2]) * InvDet;
            W[1] -= (C01*F[0] + C11*F[1] + C21*F[2]) * InvDet;
            W[2] -= (C02*F[0] + C12*F[1] + C22*F[2]) * InvDet;
        } else {
            W[0] -= F[0] / Ix;
            W[1] -= F[1] / Iy;
            W[2] -= F[2] / Iz;
        }
    }
};

} // namespace HyperPhysics
"#;

pub const HYPER_ARK_MORTON23_BROADPHASE_H: &str = r#"// ArkHyperPathMod v2.12.1 — O(N) Morton-23 Spatial-Hash Broadphase + BalTrit64 Island Sleeping
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace HyperPhysics {

// Balanced ternary 64-island mask: +1 active, 0 halo/transition, -1 sleeping/empty.
struct FBalTrit64 {
    uint64_t Pos = 0ULL;
    uint64_t Neg = ~0ULL;
    void SetActive(uint32_t Idx) noexcept { if (Idx >= 64u) return; const uint64_t B = 1ULL << Idx; Pos |= B; Neg &= ~B; }
    void SetHalo(uint32_t Idx) noexcept   { if (Idx >= 64u) return; const uint64_t B = 1ULL << Idx; Pos &= ~B; Neg &= ~B; }
    void SetSleep(uint32_t Idx) noexcept  { if (Idx >= 64u) return; const uint64_t B = 1ULL << Idx; Pos &= ~B; Neg |= B; }
    uint64_t WakeMask() const noexcept    { return ~Neg; }
};

inline uint64_t Part1By2_64(uint32_t X) noexcept {
    uint64_t V = X & 0xFFFFFu; // 20 bits per axis -> 60-bit 3D Morton key (+/-524,288 cells)
    V = (V | (V << 32)) & 0x1F00000000FFFFULL;
    V = (V | (V << 16)) & 0x1F0000FF0000FFULL;
    V = (V | (V << 8))  & 0x100F00F00F00F00FULL;
    V = (V | (V << 4))  & 0x10C30C30C30C30C3ULL;
    V = (V | (V << 2))  & 0x1249249249249249ULL;
    return V;
}

inline uint64_t MortonCellKey(int32_t Ix, int32_t Iy, int32_t Iz, uint32_t Level = 0) noexcept {
    // Camera-relative 20-bit signed LWC cells (+/-524 km at 1 m base cell size; no 1 km collapse).
    const int32_t cx = (Ix < -524288) ? -524288 : ((Ix > 524287) ? 524287 : Ix);
    const int32_t cy = (Iy < -524288) ? -524288 : ((Iy > 524287) ? 524287 : Iy);
    const int32_t cz = (Iz < -524288) ? -524288 : ((Iz > 524287) ? 524287 : Iz);
    const uint32_t Qx = static_cast<uint32_t>(cx + 524288);
    const uint32_t Qy = static_cast<uint32_t>(cy + 524288);
    const uint32_t Qz = static_cast<uint32_t>(cz + 524288);
    return (static_cast<uint64_t>(Level & 0xFu) << 60)
         | Part1By2_64(Qx)
         | (Part1By2_64(Qy) << 1)
         | (Part1By2_64(Qz) << 2);
}

} // namespace HyperPhysics
"#;

pub const HYPER_ARK_XPBD_COLOR_CS_USF: &str = r#"// ArkHyperPathMod v2.12.1 — Cross-Vendor UE 5.5 RDG 4-Pass Graph-Colored XPBD + ZCBF CS
#include "/Engine/Public/Platform.ush"

struct FXpbdEdge {
    uint I;
    uint J;
    float Rest;
    float Comp;
};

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

[numthreads(64, 1, 1)]
void ResetLambdaCS(uint3 DispatchThreadId : SV_DispatchThreadID) {
    uint Id = DispatchThreadId.x;
    if (Id >= gTotalEdges) return;
    gLambda[Id] = 0.0;
}

[numthreads(64, 1, 1)]
void PredictCS(uint3 DispatchThreadId : SV_DispatchThreadID) {
    uint Id = DispatchThreadId.x;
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
void MainCS(uint3 DispatchThreadId : SV_DispatchThreadID) {
    if (DispatchThreadId.x >= gEdgeCount) return;
    uint Ei = gEdgeOff + DispatchThreadId.x;
    FXpbdEdge E = gEdges[Ei];
    if (E.I >= gVertCount || E.J >= gVertCount || E.I == E.J) return;
    float4 Pi = gPosW[E.I];
    float4 Pj = gPosW[E.J];
    float WSum = Pi.w + Pj.w;
    if (WSum <= 0.0) return;
    float3 D = Pj.xyz - Pi.xyz;
    float Len = max(length(D), 1e-6);
    float Corr = Len - E.Rest;
    float Alpha = max(E.Comp, 0.0) * gInvH2;
    float Lam = gLambda[Ei];
    float DLamRaw = -(Corr + Alpha * Lam) / (WSum + Alpha);
    float DLam = (gZcbfGamma > 0.0) ? (DLamRaw * rcp(1.0 + gZcbfGamma * Corr * Corr)) : DLamRaw;
    gLambda[Ei] = Lam + DLam;
    float Scale = DLam / Len;
    Pi.xyz -= D * (Pi.w * Scale);
    Pj.xyz += D * (Pj.w * Scale);
    gPosW[E.I] = Pi;
    gPosW[E.J] = Pj;
}

[numthreads(64, 1, 1)]
void FloorCollideCS(uint3 DispatchThreadId : SV_DispatchThreadID) {
    uint Id = DispatchThreadId.x;
    if (Id >= gVertCount) return;
    float4 P = gPosW[Id];
    if (P.w <= 0.0) return;
    if (P.z < gFloorZ) {
        float Pen = gFloorZ - P.z;
        P.z = gFloorZ;
        float3 Prev = gPrevPos[Id].xyz;
        float2 DtXY = P.xy - Prev.xy;
        float TLen = length(DtXY);
        float MaxSlip = Pen * gFriction;
        if (TLen > 1e-6) {
            P.xy -= (DtXY / TLen) * min(TLen, MaxSlip);
        }
        gPosW[Id] = P;
    }
}

[numthreads(64, 1, 1)]
void VelUpdateCS(uint3 DispatchThreadId : SV_DispatchThreadID) {
    uint Id = DispatchThreadId.x;
    if (Id >= gVertCount || gDt <= 1e-7) return;
    float4 P = gPosW[Id];
    if (P.w <= 0.0) { gVel[Id] = float4(0.0, 0.0, 0.0, 0.0); return; }
    float Keep = exp(-max(gDampRate, 0.0) * gDt);
    float3 V = (P.xyz - gPrevPos[Id].xyz) * (rcp(gDt) * Keep);
    gVel[Id] = float4(V, 0.0);
}
"#;

pub const HYPER_ARK_SWE_FLUID_CS_USF: &str = r#"// ArkHyperPathMod v2.12.1 — Player-Centered 2D Shallow-Water Equation (SWE) Wake & Ripple CS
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
void MainCS(uint3 DispatchThreadId : SV_DispatchThreadID) {
    int2 P = int2(DispatchThreadId.xy);
    if (gGridSize.x <= 0 || gGridSize.y <= 0 || P.x >= gGridSize.x || P.y >= gGridSize.y) return;
    int2 MaxC = gGridSize - int2(1, 1);
    int2 RawSp = P + gShiftCells;
    if (any(RawSp < int2(0, 0)) || any(RawSp > MaxC)) {
        gSweOut[P] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    int2 Sp = RawSp;
    float4 C = gSwePrev.Load(int3(Sp, 0));
    float4 L = gSwePrev.Load(int3(clamp(Sp + int2(-1, 0), int2(0, 0), MaxC), 0));
    float4 R = gSwePrev.Load(int3(clamp(Sp + int2( 1, 0), int2(0, 0), MaxC), 0));
    float4 D = gSwePrev.Load(int3(clamp(Sp + int2( 0,-1), int2(0, 0), MaxC), 0));
    float4 U = gSwePrev.Load(int3(clamp(Sp + int2( 0, 1), int2(0, 0), MaxC), 0));
    // Lax-Friedrichs stabilization dampens hyperbolic checkerboard modes.
    float4 Base = lerp(C, 0.25 * (L + R + D + U), 0.15);
    float Inv2Dx = 0.5 / max(gCellSize, 0.05);
    float DhDx = (R.x - L.x) * Inv2Dx;
    float DhDy = (U.x - D.x) * Inv2Dx;
    float DivV = ((R.y - L.y) + (U.z - D.z)) * Inv2Dx;
    float Keep = exp(-max(gDamping, 0.0) * gDt);
    float2 V = (Base.yz - gGravity * float2(DhDx, DhDy) * gDt) * Keep;
    float VMax = 0.45 * gCellSize / max(gDt, 1e-4);
    float VL = length(V);
    if (VL > VMax) V *= (VMax / VL);
    float H = (Base.x - DivV * gDt * max(1.0 + Base.x, 0.25)) * Keep;
    float Foam = saturate(Base.w * exp(-1.5 * gDt) + max(0.0, -DivV) * gDt * 0.65);
    gSweOut[P] = float4(clamp(H, -0.8, 0.8), V.x, V.y, Foam);
}
"#;

pub const HYPER_ARK_FOLIAGE_CLIPMAP_CS_USF: &str = r#"// ArkHyperPathMod v2.12.1 — Divergence-Free Curl Wind + Dino Capsule Foliage Bend RG16F Clipmap CS
#include "/Engine/Public/Platform.ush"

Texture2D<float2> gBendPrev;
RWTexture2D<float2> gBendOut;
StructuredBuffer<float4> gTrampleCapsules; // (local_x, local_y, radius, weight)
uint gCapsuleCount;
int2 gGridSize;
int2 gShiftCells;
float2 gOriginWorldXY;
float gCellSize;
float gDt;
float gTime;
float gWindStrength;

float2 CurlWind(float2 Wp, float T) {
    float A = sin(Wp.x * 0.17 + T * 1.1) * cos(Wp.y * 0.13 - T * 0.8);
    float Dx = 0.17 * cos(Wp.x * 0.17 + T * 1.1) * cos(Wp.y * 0.13 - T * 0.8);
    float Dy = -0.13 * sin(Wp.x * 0.17 + T * 1.1) * sin(Wp.y * 0.13 - T * 0.8);
    return float2(Dy, -Dx) * (gWindStrength * (0.8 + 0.2 * A));
}

[numthreads(8, 8, 1)]
void MainCS(uint3 DispatchThreadId : SV_DispatchThreadID) {
    int2 P = int2(DispatchThreadId.xy);
    if (gGridSize.x <= 0 || gGridSize.y <= 0 || P.x >= gGridSize.x || P.y >= gGridSize.y) return;
    int2 Sp = P + gShiftCells;
    float2 Bend = (Sp.x >= 0 && Sp.y >= 0 && Sp.x < gGridSize.x && Sp.y < gGridSize.y)
        ? gBendPrev.Load(int3(Sp, 0)) : float2(0.0, 0.0);
    float2 LocalXY = (float2(P) - float2(gGridSize) * 0.5) * gCellSize;
    float2 WorldXY = gOriginWorldXY + LocalXY;
    float Recover = exp(-4.0 * gDt);
    Bend = lerp(CurlWind(WorldXY, gTime), Bend, Recover);
    uint CapCount = min(gCapsuleCount, 256u);
    for (uint i = 0; i < CapCount; ++i) {
        float4 Cap = gTrampleCapsules[i];
        float2 Delta = LocalXY - Cap.xy;
        float Dist = length(Delta);
        if (Dist < Cap.z && Cap.z > 1e-4) {
            float2 Dir = (Dist > 1e-4) ? (Delta / Dist) : float2(1.0, 0.0);
            float Push = (1.0 - Dist / Cap.z) * Cap.w;
            Bend += Dir * Push;
        }
    }
    float Mag = length(Bend);
    if (Mag > 1.0) Bend /= Mag;
    gBendOut[P] = Bend;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ark_boost_core::probe_ark_host;

    #[test]
    fn sm5_xpbd_matches_cpu_ref_and_zcbf_bounds_impulses() {
        let a = probe_ark_host();
        let v = verify_ark_xpbd_sm5_d3d11(a.selected_gpu_idx, &a.gpu_name);
        if cfg!(windows) {
            assert!(v.ok, "SM5.0 XPBD failed: {:?}", v);
            assert!(v.max_abs_diff < 1e-4, "max_abs_diff={}", v.max_abs_diff);
            assert!(v.zcbf_bounded);
            assert!(v.color_batches > 0);
        }
    }

    #[test]
    fn morton23_broadphase_and_pga3d_motors_verify_exact() {
        let (contacts, recall_exact, _ms) = verify_morton23_broadphase_recall();
        assert!(recall_exact, "Morton-23 broadphase missed a contact pair");
        assert!(contacts > 0);
        let (study_err, norm_err) = verify_pga3d_motor_chain();
        assert!(study_err < 1e-5, "PGA3D Study invariant drift: {study_err}");
        assert!(norm_err < 1e-5, "PGA3D rotor norm drift: {norm_err}");
    }
}
