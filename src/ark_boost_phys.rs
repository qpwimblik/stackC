//! ArkBoost v2.8.2 — Cross-Vendor 64-Bit Physics Suite:
//! 1. Live D3D11 SM5.0 Graph-Colored Conflict-Free XPBD + ZCBF Barrier Verifier
//!    (runs on Intel UHD/Iris/Arc, AMD Vega/RDNA, NVIDIA RTX, and secondary iGPU offload)
//! 2. `O(N)` Morton-23 Spatial-Hash Broadphase & Exact Recall Verifier
//! 3. `PGA3D` (`Cl+(3,0,1)`) Single-Register Rigid-Body Motor Drift Verifier
//! 4. 4 UE 5.5 / ARK DevKit `HyperPhysics` C++20 & SM5.0+ HLSL Headers/Shaders
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, zero DLL injection.
//! `fan_out = 4`: `crate::ark_boost_core`, `crate::bmp_shaders`,
//! `crate::hf_physics_nextgen`, `crate::hf_pga3d`.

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
/// with optional ZCBF kinetic-energy barrier (exact CPU parity when `gZcbfGamma == 0.0`).
pub const HLSL_CS_ARK_XPBD_COLOR_SM5: &str = r#"
struct XpbdEdge {
    uint i;
    uint j;
    float rest;
    float comp;
};
RWStructuredBuffer<float4> gPosW    : register(u0);
RWStructuredBuffer<XpbdEdge> gEdges : register(u1);
cbuffer XpbdParams : register(b0) {
    uint gEdgeOff;
    uint gEdgeCount;
    float gInvH2;
    float gZcbfGamma;
};
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gEdgeCount) return;
    XpbdEdge e = gEdges[gEdgeOff + dtid.x];
    float4 pi = gPosW[e.i];
    float4 pj = gPosW[e.j];
    float wsum = pi.w + pj.w;
    if (wsum <= 0.0) return;
    float3 d = pj.xyz - pi.xyz;
    float len = max(length(d), 1e-6);
    float corr = len - e.rest;
    float zcbf = (gZcbfGamma > 0.0) ? rcp(1.0 + gZcbfGamma * corr * corr) : 1.0;
    float scale = -(corr * zcbf) / (len * (wsum + e.comp * gInvH2));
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
    use crate::hf_physics_nextgen::{solve_colored_xpbd_cpu_ref, XpbdEdgeGpu};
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

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> isize;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    type FnCreateFactory = unsafe extern "system" fn(*const [u8; 16], *mut *mut c_void) -> i32;
    type FnCreateDevice = unsafe extern "system" fn(
        *mut c_void,
        i32,
        isize,
        u32,
        *const u32,
        u32,
        u32,
        *mut *mut c_void,
        *mut u32,
        *mut *mut c_void,
    ) -> i32;
    type FnD3DCompile = unsafe extern "system" fn(
        *const u8,
        usize,
        *const i8,
        *const c_void,
        *mut c_void,
        *const i8,
        *const i8,
        u32,
        u32,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;

    fn load_dx_syms() -> Option<(FnCreateFactory, FnCreateDevice, FnD3DCompile)> {
        static DXGI: OnceLock<isize> = OnceLock::new();
        static D3D: OnceLock<isize> = OnceLock::new();
        static D3DC: OnceLock<isize> = OnceLock::new();
        // SAFETY: cached process-lifetime system DLL handles.
        let h_dxgi = *DXGI.get_or_init(|| unsafe { LoadLibraryA(c"dxgi.dll".as_ptr().cast()) });
        let h_d3d = *D3D.get_or_init(|| unsafe { LoadLibraryA(c"d3d11.dll".as_ptr().cast()) });
        let h_c = *D3DC.get_or_init(|| unsafe {
            for dll in [c"d3dcompiler_47.dll", c"d3dcompiler_46.dll", c"d3dcompiler_43.dll"] {
                let m = LoadLibraryA(dll.as_ptr().cast());
                if m != 0 {
                    return m;
                }
            }
            0
        });
        if h_dxgi == 0 || h_d3d == 0 || h_c == 0 {
            return None;
        }
        // SAFETY: verified non-null exports from cached Direct3D system DLLs.
        unsafe {
            let p1 = GetProcAddress(h_dxgi, c"CreateDXGIFactory1".as_ptr().cast());
            let p2 = GetProcAddress(h_d3d, c"D3D11CreateDevice".as_ptr().cast());
            let p3 = GetProcAddress(h_c, c"D3DCompile".as_ptr().cast());
            if p1.is_null() || p2.is_null() || p3.is_null() {
                return None;
            }
            Some((
                std::mem::transmute_copy(&p1),
                std::mem::transmute_copy(&p2),
                std::mem::transmute_copy(&p3),
            ))
        }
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
        let inv_h2: f32 = 120.0 * 120.0;

        let mut cpu_px = px0.clone();
        let mut cpu_py = py0.clone();
        let mut cpu_pz = pz0.clone();
        let tc0 = Instant::now();
        solve_colored_xpbd_cpu_ref(&mut cpu_px, &mut cpu_py, &mut cpu_pz, &w0, &colored, inv_h2);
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

        // Pack all color batches contiguously (spillover edges dispatched 1-by-1 safely if any).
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
            let sd_pos = SubresData { p_sys_mem: pos_w_init.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
            let sd_edges = SubresData { p_sys_mem: flat_edges.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };

            let (mut b_pos, mut b_edges, mut b_st) = (null_mut(), null_mut(), null_mut());
            let (mut u_pos, mut u_edges) = (null_mut(), null_mut());
            let ok_res = !cs.is_null()
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_pos, &sd_pos, &mut b_pos) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_edges, &sd_edges, &mut b_edges) >= 0
                && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_st, null(), &mut b_st) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_pos, &ud_pos, &mut u_pos) >= 0
                && (com_vfn::<CrUav>(dev, 8))(dev, b_edges, &ud_edges, &mut u_edges) >= 0;

            let mut max_abs_diff = f32::INFINITY;
            let mut gpu_ms = 0.0f64;
            let mut all_finite = false;
            let mut dispatch_ok = true;

            let mut b_cb: *mut c_void = null_mut();
            let ok_cb = (com_vfn::<CrBuf>(dev, 3))(dev, &bd_cb, null(), &mut b_cb) >= 0 && !b_cb.is_null();

            if ok_res && ok_cb {
                let uavs = [u_pos, u_edges];
                let cnts = [0u32; 2];
                (com_vfn::<SetCs>(ctx, 69))(ctx, cs, null(), 0);
                (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, uavs.as_ptr(), cnts.as_ptr());
                (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, &b_cb);

                let tg0 = Instant::now();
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
                (com_vfn::<CopyRes>(ctx, 47))(ctx, b_st, b_pos);
                let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                if dispatch_ok && (com_vfn::<MapRes>(ctx, 14))(ctx, b_st, 0, 1, 0, &mut m) >= 0 && !m.p_data.is_null() {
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
                let bd_ep = BufDesc { byte_width: 32, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
                let bd_ee = BufDesc { byte_width: 16, usage: 0, bind_flags: 0x80, cpu_access_flags: 0, misc_flags: 0x40, stride: 16 };
                let bd_es = BufDesc { byte_width: 32, usage: 3, bind_flags: 0, cpu_access_flags: 0x20000, misc_flags: 0, stride: 0 };
                let ud_ep = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 2, flags: 0 };
                let ud_ee = UavDesc { format: 0, view_dimension: 1, first_element: 0, num_elements: 1, flags: 0 };
                let sd_ep = SubresData { p_sys_mem: extreme_pos.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
                let sd_ee = SubresData { p_sys_mem: extreme_edge.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 };
                let params_z = XpbdParams { edge_off: 0, edge_count: 1, inv_h2, zcbf_gamma: 0.25 };
                let (mut b_ep, mut b_ee, mut b_es) = (null_mut(), null_mut(), null_mut());
                let (mut u_ep, mut u_ee) = (null_mut(), null_mut());
                if (com_vfn::<CrBuf>(dev, 3))(dev, &bd_ep, &sd_ep, &mut b_ep) >= 0
                    && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_ee, &sd_ee, &mut b_ee) >= 0
                    && (com_vfn::<CrBuf>(dev, 3))(dev, &bd_es, null(), &mut b_es) >= 0
                    && (com_vfn::<CrUav>(dev, 8))(dev, b_ep, &ud_ep, &mut u_ep) >= 0
                    && (com_vfn::<CrUav>(dev, 8))(dev, b_ee, &ud_ee, &mut u_ee) >= 0
                {
                    let uavs = [u_ep, u_ee];
                    let cnts = [0u32; 2];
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
                    (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, uavs.as_ptr(), cnts.as_ptr());
                    (com_vfn::<Dispatch>(ctx, 41))(ctx, 1, 1, 1);
                    (com_vfn::<CopyRes>(ctx, 47))(ctx, b_es, b_ep);
                    let mut m = MappedSubres { p_data: null_mut(), row_pitch: 0, depth_pitch: 0 };
                    if (com_vfn::<MapRes>(ctx, 14))(ctx, b_es, 0, 1, 0, &mut m) >= 0 && !m.p_data.is_null() {
                        let out = std::slice::from_raw_parts(m.p_data as *const [f32; 4], 2);
                        let new_x = out[1][0];
                        let disp = (5.0 - new_x).abs();
                        (com_vfn::<UnmapRes>(ctx, 15))(ctx, b_es, 0);
                        // Unconstrained step would pull x all the way to 0.10 (disp=4.90); ZCBF caps it cleanly.
                        zcbf_bounded = new_x.is_finite() && disp > 0.05 && disp < 1.50;
                    }
                }
                release_com(u_ee);
                release_com(u_ep);
                release_com(b_es);
                release_com(b_ee);
                release_com(b_ep);
            }

            // Unbind UAV, constant buffer, and compute shader slots before returning borrowed device/context.
            let null_uavs: [*mut c_void; 2] = [null_mut(), null_mut()];
            let zero_cnts = [0u32; 2];
            let null_cb: [*mut c_void; 1] = [null_mut()];
            (com_vfn::<SetUav>(ctx, 68))(ctx, 0, 2, null_uavs.as_ptr(), zero_cnts.as_ptr());
            (com_vfn::<SetCb>(ctx, 71))(ctx, 0, 1, null_cb.as_ptr());
            (com_vfn::<SetCs>(ctx, 69))(ctx, null_mut(), null(), 0);
            release_com(b_cb);
            release_com(u_edges);
            release_com(u_pos);
            release_com(b_st);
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
                        "SM5.0 Graph-Colored XPBD PASS ({n_batches} colors, max_diff={max_abs_diff:.2e}, zcbf_bounded=true)"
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
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let avx2_fma = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let avx2_fma = false;

    let pga_ok = pga_study_err < 1e-5 && pga_norm_err < 1e-5;
    let all_ok = (if cfg!(windows) { xpbd.ok } else { true }) && morton_recall_exact && pga_ok;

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

pub const HYPER_ARK_XPBD_PHYSICS_H: &str = r#"// ArkHyperPathMod v2.8.2 — Graph-Colored Conflict-Free SoA XPBD + ZCBF Energy Barrier
// Single-Player / Unofficial ARK DevKit (UE 5.5) only — zero external dependencies.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace HyperPhysics {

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

// 64-color bitmask graph coloring: partitions constraints into atomic-free parallel batches.
inline std::vector<std::vector<FXpbdEdge>> ColorConstraints64(
    uint32_t NumVerts, const std::vector<FXpbdEdge>& Edges, std::vector<FXpbdEdge>& OutSpillover
) {
    std::vector<uint64_t> Used(NumVerts, 0ULL);
    std::vector<std::vector<FXpbdEdge>> Batches;
    for (const FXpbdEdge& E : Edges) {
        if (E.I >= NumVerts || E.J >= NumVerts || E.I == E.J) continue;
        const uint64_t Avail = ~(Used[E.I] | Used[E.J]);
        if (Avail != 0ULL) {
            uint32_t Color = 0;
#if defined(_MSC_VER)
            unsigned long Idx = 0;
            _BitScanForward64(&Idx, Avail);
            Color = static_cast<uint32_t>(Idx);
#else
            Color = static_cast<uint32_t>(__builtin_ctzll(Avail));
#endif
            const uint64_t Bit = 1ULL << Color;
            Used[E.I] |= Bit;
            Used[E.J] |= Bit;
            if (Batches.size() <= Color) Batches.resize(Color + 1);
            Batches[Color].push_back(E);
        } else {
            OutSpillover.push_back(E);
        }
    }
    return Batches;
}

// Distance constraint with smooth Zeroing Control Barrier Function (prevents ragdoll explosions).
inline void SolveEdgeZcbf(FXpbdSoa& S, const FXpbdEdge& E, float InvH2, float ZcbfGamma = 0.0f) noexcept {
    const float W1 = S.InvMass[E.I];
    const float W2 = S.InvMass[E.J];
    const float WSum = W1 + W2;
    if (WSum <= 0.f) return;
    const float Dx = S.Px[E.J] - S.Px[E.I];
    const float Dy = S.Py[E.J] - S.Py[E.I];
    const float Dz = S.Pz[E.J] - S.Pz[E.I];
    const float Len = std::fmax(std::sqrt(Dx * Dx + Dy * Dy + Dz * Dz), 1e-6f);
    const float Corr = Len - E.Rest;
    const float Zcbf = (ZcbfGamma > 0.f) ? (1.0f / (1.0f + ZcbfGamma * Corr * Corr)) : 1.0f;
    const float Scale = -(Corr * Zcbf) / (Len * (WSum + E.Compliance * InvH2));
    S.Px[E.I] -= Dx * (W1 * Scale); S.Py[E.I] -= Dy * (W1 * Scale); S.Pz[E.I] -= Dz * (W1 * Scale);
    S.Px[E.J] += Dx * (W2 * Scale); S.Py[E.J] += Dy * (W2 * Scale); S.Pz[E.J] += Dz * (W2 * Scale);
}

} // namespace HyperPhysics
"#;

pub const HYPER_ARK_PGA3D_MOTOR_H: &str = r#"// ArkHyperPathMod v2.8.2 — 32-Byte Aligned PGA3D (Cl+(3,0,1)) Rigid-Body / Bone Motor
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
        if (L2 <= 1e-12f) return Identity();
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

    // Decoupled linear screw blend for smooth high-Hz physics -> Frame-Gen interpolation.
    static FPgaMotor3D Blend(const FPgaMotor3D& A, const FPgaMotor3D& B, float Alpha) noexcept {
        const float Dot = A.M[0]*B.M[0] + A.M[1]*B.M[1] + A.M[2]*B.M[2] + A.M[3]*B.M[3];
        const float Sign = (Dot < 0.f) ? -1.f : 1.f;
        FPgaMotor3D Out;
        for (int k = 0; k < 8; ++k) {
            Out.M[k] = A.M[k] * (1.f - Alpha) + (B.M[k] * Sign) * Alpha;
        }
        return Out.Normalize();
    }
};

} // namespace HyperPhysics
"#;

pub const HYPER_ARK_MORTON23_BROADPHASE_H: &str = r#"// ArkHyperPathMod v2.8.2 — O(N) Morton-23 Spatial-Hash Broadphase + BalTrit64 Island Sleeping
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace HyperPhysics {

// Balanced ternary 64-island mask: +1 active, 0 halo/transition, -1 sleeping/empty.
struct FBalTrit64 {
    uint64_t Pos = 0ULL;
    uint64_t Neg = ~0ULL;
    void SetActive(uint32_t Idx) noexcept { const uint64_t B = 1ULL << (Idx & 63u); Pos |= B; Neg &= ~B; }
    void SetHalo(uint32_t Idx) noexcept   { const uint64_t B = 1ULL << (Idx & 63u); Pos &= ~B; Neg &= ~B; }
    void SetSleep(uint32_t Idx) noexcept  { const uint64_t B = 1ULL << (Idx & 63u); Pos &= ~B; Neg |= B; }
    uint64_t WakeMask() const noexcept    { return ~Neg; }
};

inline uint64_t Part1By1(uint32_t X) noexcept {
    uint64_t V = X & 0x3FFu;
    V = (V | (V << 16)) & 0x0000FFFF0000FFFFULL;
    V = (V | (V << 8))  & 0x00FF00FF00FF00FFULL;
    V = (V | (V << 4))  & 0x0F0F0F0F0F0F0F0FULL;
    V = (V | (V << 2))  & 0x3333333333333333ULL;
    V = (V | (V << 1))  & 0x5555555555555555ULL;
    return V;
}

inline uint64_t MortonCellKey(int32_t Ix, int32_t Iy, int32_t Iz) noexcept {
    const uint32_t Qx = static_cast<uint32_t>(Ix + 1024);
    const uint32_t Qy = static_cast<uint32_t>(Iy + 1024);
    const uint32_t Qz = static_cast<uint32_t>(Iz + 1024);
    return (static_cast<uint64_t>(Qz & 0xFFFFu) << 44)
         | (Part1By1(Qx) | (Part1By1(Qy) << 1) | ((Qz % 3u) << 20));
}

} // namespace HyperPhysics
"#;

pub const HYPER_ARK_XPBD_COLOR_CS_USF: &str = r#"// ArkHyperPathMod v2.8.2 — Cross-Vendor UE 5.5 RDG / SM5.0+ Graph-Colored XPBD + ZCBF CS
#include "/Engine/Public/Platform.ush"

struct FXpbdEdge {
    uint I;
    uint J;
    float Rest;
    float Comp;
};

RWStructuredBuffer<float4> gPosW;
RWStructuredBuffer<FXpbdEdge> gEdges;
uint gEdgeOff;
uint gEdgeCount;
float gInvH2;
float gZcbfGamma;

[numthreads(64, 1, 1)]
void MainCS(uint3 DispatchThreadId : SV_DispatchThreadID) {
    if (DispatchThreadId.x >= gEdgeCount) return;
    FXpbdEdge E = gEdges[gEdgeOff + DispatchThreadId.x];
    float4 Pi = gPosW[E.I];
    float4 Pj = gPosW[E.J];
    float WSum = Pi.w + Pj.w;
    if (WSum <= 0.0) return;
    float3 D = Pj.xyz - Pi.xyz;
    float Len = max(length(D), 1e-6);
    float Corr = Len - E.Rest;
    float Zcbf = (gZcbfGamma > 0.0) ? rcp(1.0 + gZcbfGamma * Corr * Corr) : 1.0;
    float Scale = -(Corr * Zcbf) / (Len * (WSum + E.Comp * gInvH2));
    Pi.xyz -= D * (Pi.w * Scale);
    Pj.xyz += D * (Pj.w * Scale);
    gPosW[E.I] = Pi;
    gPosW[E.J] = Pj;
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
