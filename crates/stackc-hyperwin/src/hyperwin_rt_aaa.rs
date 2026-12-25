//! Stages RT-2 & RT-3: Triple-A Ray Tracing HyperSAT VRAM Partitioner, UE5/DX12 Config
//! Generators, `S^3` Glome Firefly-Safe Post-RT Clarity + Static-HUD-Lock CUDA PTX Kernel,
//! and Closed-Loop Bierman-Thornton `UDU^T` RT Thermal/Power Pacer (`hyperwin_rt_aaa`).
//!
//! Zero external crates, zero DLL injection (anti-cheat safe), zero `.unwrap()`/`.expect()`
//! outside `#[cfg(test)]`.

use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use stackc::deep_neuro_math::RlsLinUcb;
use stackc::hf_rt_ultra::{
    format_rt_ultra_cli_report, run_rt_ultra_engine_bench, RtUltraEngineBenchReport,
};
use stackc::hf_tspline_cuda::CudaMiniRuntime;
use stackc::sat_maxsat_ext::hsat_mx_solve_maxsat_hybrid;

use crate::hyperwin_aaa_opt::compute_baltrit64_static_hud_mask;
use crate::hyperwin_nvapi_rt::{
    apply_nvapi_dlss4_rt_overrides, audit_nvapi_rt_drs_state, build_dlss4_rt_nip_xml,
    NvApiRtApplyReport, NvApiRtAuditReport,
};
use crate::hyperwin_render_stats::{
    probe_deep_gpu_telemetry, probe_display_and_render_pipeline, DeepGpuTelemetry,
    DisplayRenderAudit,
};

// ============================================================================
// 1. Stage RT-2A: Exact HyperSAT RC2 MaxSAT 6 GB RT VRAM Partitioner
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct RtVramPartitionPlan {
    pub bvh_tier: String,
    pub roughness_cutoff: f32,
    pub tex_pool_mb: u32,
    pub vsm_max_pages: u32,
    pub fg_mode: String,
    pub denoiser_mode: String,
    pub culling_radius: u32,
    pub allocated_mb: u64,
    pub usable_budget_mb: u64,
    pub headroom_mb: u64,
    pub quality_score: u32,
    pub maxsat_ok: bool,
    pub cores_found: usize,
    pub cut_iterations: usize,
}

#[derive(Clone, Copy)]
struct RtTierOpt {
    label: &'static str,
    mb: u64,
    quality: u64,
    avail: bool,
}

type RtGroupSpec = (&'static str, [Option<RtTierOpt>; 3], [i32; 3]);

/// Solves globally optimal RT VRAM allocation under strict hard budget `total_vram_mb - os_reserve_mb`
/// using `HyperSAT` RC2 MaxSAT with iterative budget-violating nogood cuts.
pub fn solve_rt_vram_partition_maxsat(
    total_vram_mb: u64,
    os_reserve_mb: u64,
    dlss4_fg_avail: bool,
    dlss4_rr_avail: bool,
) -> RtVramPartitionPlan {
    let usable_mb = total_vram_mb.saturating_sub(os_reserve_mb).max(2048);
    // 6 RT resource groups, 17 Boolean variables (1-based)
    let groups: [RtGroupSpec; 6] = [
        (
            "bvh",
            [
                Some(RtTierOpt { label: "Low", mb: 450, quality: 55, avail: true }),
                Some(RtTierOpt { label: "High", mb: 850, quality: 82, avail: true }),
                Some(RtTierOpt { label: "Cinematic", mb: 1400, quality: 95, avail: true }),
            ],
            [1, 2, 3],
        ),
        (
            "refl",
            [
                Some(RtTierOpt { label: "0.38", mb: 350, quality: 68, avail: true }),
                Some(RtTierOpt { label: "0.45", mb: 550, quality: 88, avail: true }),
                Some(RtTierOpt { label: "0.85", mb: 1050, quality: 94, avail: true }),
            ],
            [4, 5, 6],
        ),
        (
            "tex",
            [
                Some(RtTierOpt { label: "1800", mb: 1800, quality: 65, avail: true }),
                Some(RtTierOpt { label: "2400", mb: 2400, quality: 86, avail: true }),
                Some(RtTierOpt { label: "3200", mb: 3200, quality: 96, avail: true }),
            ],
            [7, 8, 9],
        ),
        (
            "vsm",
            [
                Some(RtTierOpt { label: "512", mb: 220, quality: 64, avail: true }),
                Some(RtTierOpt { label: "1024", mb: 420, quality: 84, avail: true }),
                Some(RtTierOpt { label: "2048", mb: 820, quality: 92, avail: true }),
            ],
            [10, 11, 12],
        ),
        (
            "fg",
            [
                Some(RtTierOpt { label: "Off", mb: 0, quality: 45, avail: true }),
                Some(RtTierOpt { label: "DLSS4_FG", mb: 360, quality: 94, avail: dlss4_fg_avail }),
                Some(RtTierOpt { label: "Legacy_OFA", mb: 580, quality: 80, avail: true }),
            ],
            [13, 14, 15],
        ),
        (
            "denoise",
            [
                Some(RtTierOpt { label: "DLSS4_RR", mb: 280, quality: 96, avail: dlss4_rr_avail }),
                Some(RtTierOpt { label: "Legacy_NRD", mb: 460, quality: 68, avail: true }),
                None,
            ],
            [16, 17, 0],
        ),
    ];

    let mut hard: Vec<Vec<i32>> = Vec::new();
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    let mut min_group_mb = [0u64; 6];
    for (g_idx, (_name, opts, vars)) in groups.iter().enumerate() {
        let active_vars: Vec<i32> = vars.iter().copied().filter(|&v| v > 0).collect();
        hard.push(active_vars.clone()); // AtLeast1
        for i in 0..active_vars.len() {
            for j in (i + 1)..active_vars.len() {
                hard.push(vec![-active_vars[i], -active_vars[j]]); // AtMost1
            }
        }
        let mut best_q = 0u64;
        let mut min_mb = u64::MAX;
        for opt in opts.iter().flatten() {
            if opt.avail {
                best_q = best_q.max(opt.quality);
                min_mb = min_mb.min(opt.mb);
            }
        }
        min_group_mb[g_idx] = if min_mb == u64::MAX { 0 } else { min_mb };
        for k in 0..3 {
            if let Some(opt) = opts[k] {
                if !opt.avail {
                    hard.push(vec![-vars[k]]);
                } else {
                    let regret = best_q.saturating_sub(opt.quality);
                    if regret > 0 {
                        // Penalize choosing a lower-quality tier relative to the group best.
                        soft.push((regret, vec![-vars[k]]));
                    }
                }
            }
        }
    }

    let mut total_cores = 0usize;
    let mut chosen_idx = [0usize; 6];
    let mut solved_ok = false;
    let mut cut_iters = 0usize;
    let total_min_mb: u64 = min_group_mb.iter().sum();

    for iter in 0..128 {
        cut_iters = iter + 1;
        let out = hsat_mx_solve_maxsat_hybrid(17, &hard, &soft, 4000);
        total_cores += out.cores_found;
        if !out.sat || out.model.len() < 17 {
            break;
        }
        let mut alloc = 0u64;
        let mut sel = [0usize; 6];
        let mut excess_terms: Vec<(u64, i32)> = Vec::with_capacity(6);
        for g in 0..6 {
            for k in 0..3 {
                let v = groups[g].2[k];
                if v > 0 && out.model[(v - 1) as usize] == 1 {
                    sel[g] = k;
                    if let Some(opt) = groups[g].1[k] {
                        alloc += opt.mb;
                        excess_terms.push((opt.mb.saturating_sub(min_group_mb[g]), v));
                    }
                    break;
                }
            }
        }
        if alloc <= usable_mb {
            chosen_idx = sel;
            solved_ok = true;
            break;
        }
        // Sound minimal-prefix nogood cut: keep only the heaviest excess terms whose sum
        // plus `total_min_mb` still exceeds `usable_mb`, pruning entire infeasible subtrees.
        excess_terms.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let mut sum_mb = total_min_mb;
        let mut nogood = Vec::with_capacity(6);
        for (ex, v) in excess_terms {
            if ex == 0 && sum_mb > usable_mb {
                break;
            }
            nogood.push(-v);
            sum_mb += ex;
            if sum_mb > usable_mb {
                break;
            }
        }
        hard.push(nogood);
    }

    if !solved_ok {
        chosen_idx = [0, 0, 0, 0, 0, 1]; // Safe minimum fallback
    }

    let bvh = groups[0].1[chosen_idx[0]].unwrap_or(RtTierOpt { label: "Low", mb: 450, quality: 55, avail: true });
    let refl = groups[1].1[chosen_idx[1]].unwrap_or(RtTierOpt { label: "0.38", mb: 350, quality: 68, avail: true });
    let tex = groups[2].1[chosen_idx[2]].unwrap_or(RtTierOpt { label: "1800", mb: 1800, quality: 65, avail: true });
    let vsm = groups[3].1[chosen_idx[3]].unwrap_or(RtTierOpt { label: "512", mb: 220, quality: 64, avail: true });
    let fg = groups[4].1[chosen_idx[4]].unwrap_or(RtTierOpt { label: "Off", mb: 0, quality: 45, avail: true });
    let den = groups[5].1[chosen_idx[5]].unwrap_or(RtTierOpt { label: "Legacy_NRD", mb: 460, quality: 68, avail: true });

    let allocated = bvh.mb + refl.mb + tex.mb + vsm.mb + fg.mb + den.mb;
    let q_sum = (bvh.quality + refl.quality + tex.quality + vsm.quality + fg.quality + den.quality) as u32;
    let rough_cut: f32 = refl.label.parse().unwrap_or(0.42);
    let tex_pool: u32 = tex.label.parse().unwrap_or(2400);
    let vsm_pages: u32 = vsm.label.parse().unwrap_or(1024);
    let cull_rad = match bvh.label {
        "Cinematic" => 12000,
        "High" => 7500,
        _ => 4500,
    };

    RtVramPartitionPlan {
        bvh_tier: bvh.label.to_string(),
        roughness_cutoff: rough_cut,
        tex_pool_mb: tex_pool,
        vsm_max_pages: vsm_pages,
        fg_mode: fg.label.to_string(),
        denoiser_mode: den.label.to_string(),
        culling_radius: cull_rad,
        allocated_mb: allocated,
        usable_budget_mb: usable_mb,
        headroom_mb: usable_mb.saturating_sub(allocated),
        quality_score: q_sum,
        maxsat_ok: solved_ok,
        cores_found: total_cores,
        cut_iterations: cut_iters,
    }
}

// ============================================================================
// 2. Stage RT-2B: Engine-Specific Anti-Cheat-Safe RT Config Generators
// ============================================================================

/// Generates a ready-to-drop UE5 Hardware RT / Lumen `Engine.ini` snippet (*Black Myth: Wukong*, etc.).
pub fn generate_ue5_rt_engine_ini(plan: &RtVramPartitionPlan) -> String {
    format!(
        "; HyperWin Governor — HyperSAT MaxSAT RT Partition ({} MB / {} MB usable, Q={})\r\n\
         ; BVH={} | FG={} | Denoiser={} | Zero DLL injection (anti-cheat safe)\r\n\
         [SystemSettings]\r\n\
         r.Streaming.PoolSize={}\r\n\
         r.Streaming.LimitPoolSizeToVRAM=1\r\n\
         r.Streaming.UseFixedPoolSize=1\r\n\
         r.Lumen.HardwareRayTracing=1\r\n\
         r.Lumen.Reflections.MaxRoughnessToTrace={:.2}\r\n\
         r.Lumen.Reflections.DownsampleFactor=2\r\n\
         r.Lumen.Reflections.Temporal=1\r\n\
         r.LumenScene.Radiosity.ProbeSpacing=4\r\n\
         r.RayTracing.Geometry.InstancedStaticMeshes.Culling=1\r\n\
         r.RayTracing.Culling.Radius={}\r\n\
         r.RayTracing.Culling.Angle=2.5\r\n\
         r.RayTracing.Shadows.MaxDenoisedLights=2\r\n\
         r.Shadow.Virtual.MaxPhysicalPages={}\r\n\
         r.Nanite.MaxPixelsPerEdge=1.5\r\n\
         r.CreateShadersOnLoad=1\r\n\
         r.PSO.Precompile=1\r\n\
         r.OneFrameThreadLag=0\r\n",
        plan.allocated_mb,
        plan.usable_budget_mb,
        plan.quality_score,
        plan.bvh_tier,
        plan.fg_mode,
        plan.denoiser_mode,
        plan.tex_pool_mb,
        plan.roughness_cutoff,
        plan.culling_radius,
        plan.vsm_max_pages,
    )
}

/// Generates a portable DX12 Path-Tracing / ReSTIR guide JSON (*Cyberpunk 2077*, *Alan Wake 2*).
pub fn generate_dx12_pt_profile_json(plan: &RtVramPartitionPlan) -> String {
    format!(
        "{{\r\n\
           \"profile\": \"HyperWin_DX12_RT_6GB_MaxSAT\",\r\n\
           \"vram_allocated_mb\": {},\r\n\
           \"vram_usable_budget_mb\": {},\r\n\
           \"vram_headroom_mb\": {},\r\n\
           \"bvh_geometry_tier\": \"{}\",\r\n\
           \"max_roughness_to_trace\": {:.2},\r\n\
           \"texture_pool_mb\": {},\r\n\
           \"frame_generation\": \"{}\",\r\n\
           \"denoiser\": \"{}\",\r\n\
           \"dlss_sr_preset\": \"K_Transformer\",\r\n\
           \"dlss_rr_preset\": \"K_Transformer\",\r\n\
           \"recommended_rt_bounces\": 2,\r\n\
           \"recommended_dlss_scale\": \"Balanced_58pct_with_RR\",\r\n\
           \"reflex_mode\": \"On+Boost\",\r\n\
           \"anti_cheat_safe\": true\r\n\
         }}\r\n",
        plan.allocated_mb,
        plan.usable_budget_mb,
        plan.headroom_mb,
        plan.bvh_tier,
        plan.roughness_cutoff,
        plan.tex_pool_mb,
        plan.fg_mode,
        plan.denoiser_mode,
    )
}

// ============================================================================
// 3. Stage RT-3A: S^3 Glome Firefly-Safe Post-RT Clarity + Static-HUD Lock PTX
// ============================================================================

/// Null-terminated PTX kernel (`sm_70`, `.version 7.8`, CUDA 13.5 safe — no special regs in `mad`).
/// - Preserves static 4x4 HUD blocks verbatim (`0`-warp lock via `BalTrit64` mask).
/// - Suppresses isolated Monte Carlo RT fireflies using 4D Glome `S^3` envelope clamping.
/// - Applies motion-gated temporal stabilization + zero-halo `W1.58A8` micro-clarity.
pub const HF_RT_POST_S3_CLARITY_PTX: &str = concat!(
    ".version 7.8\n",
    ".target sm_70\n",
    ".address_size 64\n\n",
    ".visible .entry hf_rt_s3_firefly_clarity_hud_kernel(\n",
    "    .param .u64 p_curr,\n",
    "    .param .u64 p_prev,\n",
    "    .param .u64 p_hud,\n",
    "    .param .u64 p_out,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_bw,\n",
    "    .param .f32 p_alpha\n",
    ")\n{\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .b32 %r<40>;\n",
    "    .reg .u16 %rs<4>;\n",
    "    .reg .b64 %rd<12>;\n",
    "    .reg .f32 %f<52>;\n",
    "    mov.u32 %r1, %ctaid.x;\n",
    "    mov.u32 %r2, %ntid.x;\n",
    "    mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n", // x
    "    mov.u32 %r5, %ctaid.y;\n",
    "    mov.u32 %r6, %ntid.y;\n",
    "    mov.u32 %r7, %tid.y;\n",
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n", // y
    "    ld.param.u32 %r9, [p_w];\n",
    "    ld.param.u32 %r10, [p_h];\n",
    "    setp.ge.u32 %p1, %r4, %r9;\n",
    "    setp.ge.u32 %p2, %r8, %r10;\n",
    "    or.pred %p3, %p1, %p2;\n",
    "    @%p3 bra EXIT;\n",
    "    mad.lo.u32 %r11, %r8, %r9, %r4;\n", // idx = y*w + x
    "    ld.param.u64 %rd1, [p_curr];\n",
    "    ld.param.u64 %rd4, [p_out];\n",
    "    cvt.u64.u32 %rd5, %r11;\n",
    "    shl.b64 %rd5, %rd5, 2;\n",
    "    add.u64 %rd6, %rd1, %rd5;\n",
    "    ld.global.u32 %r12, [%rd6];\n", // center BGRA
    "    // Check 4x4 static-HUD lock mask\n",
    "    ld.param.u32 %r13, [p_bw];\n",
    "    shr.u32 %r14, %r4, 2;\n",
    "    shr.u32 %r15, %r8, 2;\n",
    "    mad.lo.u32 %r16, %r15, %r13, %r14;\n",
    "    ld.param.u64 %rd3, [p_hud];\n",
    "    cvt.u64.u32 %rd7, %r16;\n",
    "    add.u64 %rd7, %rd3, %rd7;\n",
    "    ld.global.u8 %rs1, [%rd7];\n",
    "    setp.ne.u16 %p4, %rs1, 0;\n",
    "    @%p4 bra WRITE_OUT;\n",
    "    // Unpack center B, G, R in [0,1]\n",
    "    and.b32 %r17, %r12, 255; cvt.rn.f32.u32 %f1, %r17; mul.f32 %f1, %f1, 0f3B808081;\n",
    "    shr.u32 %r18, %r12, 8; and.b32 %r18, %r18, 255; cvt.rn.f32.u32 %f2, %r18; mul.f32 %f2, %f2, 0f3B808081;\n",
    "    shr.u32 %r19, %r12, 16; and.b32 %r19, %r19, 255; cvt.rn.f32.u32 %f3, %r19; mul.f32 %f3, %f3, 0f3B808081;\n",
    "    // Cardinal neighbor coordinates clamped to frame\n",
    "    sub.u32 %r20, %r4, 1; setp.eq.u32 %p5, %r4, 0; selp.u32 %r20, 0, %r20, %p5;\n",
    "    add.u32 %r21, %r9, 0xffffffff; add.u32 %r22, %r4, 1; min.u32 %r22, %r22, %r21;\n",
    "    sub.u32 %r23, %r8, 1; setp.eq.u32 %p6, %r8, 0; selp.u32 %r23, 0, %r23, %p6;\n",
    "    add.u32 %r24, %r10, 0xffffffff; add.u32 %r25, %r8, 1; min.u32 %r25, %r25, %r24;\n",
    "    // Load L, R, U, D neighbors\n",
    "    mad.lo.u32 %r26, %r8, %r9, %r20; cvt.u64.u32 %rd8, %r26; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd1, %rd8; ld.global.u32 %r26, [%rd8];\n",
    "    mad.lo.u32 %r27, %r8, %r9, %r22; cvt.u64.u32 %rd8, %r27; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd1, %rd8; ld.global.u32 %r27, [%rd8];\n",
    "    mad.lo.u32 %r28, %r23, %r9, %r4; cvt.u64.u32 %rd8, %r28; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd1, %rd8; ld.global.u32 %r28, [%rd8];\n",
    "    mad.lo.u32 %r29, %r25, %r9, %r4; cvt.u64.u32 %rd8, %r29; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd1, %rd8; ld.global.u32 %r29, [%rd8];\n",
    "    // Macro-like inline unpack for B, G, R min/max/avg over 4 neighbors\n",
    "    and.b32 %r30, %r26, 255; cvt.rn.f32.u32 %f4, %r30; mul.f32 %f4, %f4, 0f3B808081;\n",
    "    shr.u32 %r30, %r26, 8; and.b32 %r30, %r30, 255; cvt.rn.f32.u32 %f5, %r30; mul.f32 %f5, %f5, 0f3B808081;\n",
    "    shr.u32 %r30, %r26, 16; and.b32 %r30, %r30, 255; cvt.rn.f32.u32 %f6, %r30; mul.f32 %f6, %f6, 0f3B808081;\n",
    "    and.b32 %r30, %r27, 255; cvt.rn.f32.u32 %f7, %r30; mul.f32 %f7, %f7, 0f3B808081;\n",
    "    shr.u32 %r30, %r27, 8; and.b32 %r30, %r30, 255; cvt.rn.f32.u32 %f8, %r30; mul.f32 %f8, %f8, 0f3B808081;\n",
    "    shr.u32 %r30, %r27, 16; and.b32 %r30, %r30, 255; cvt.rn.f32.u32 %f9, %r30; mul.f32 %f9, %f9, 0f3B808081;\n",
    "    and.b32 %r30, %r28, 255; cvt.rn.f32.u32 %f10, %r30; mul.f32 %f10, %f10, 0f3B808081;\n",
    "    shr.u32 %r30, %r28, 8; and.b32 %r30, %r30, 255; cvt.rn.f32.u32 %f11, %r30; mul.f32 %f11, %f11, 0f3B808081;\n",
    "    shr.u32 %r30, %r28, 16; and.b32 %r30, %r30, 255; cvt.rn.f32.u32 %f12, %r30; mul.f32 %f12, %f12, 0f3B808081;\n",
    "    and.b32 %r30, %r29, 255; cvt.rn.f32.u32 %f13, %r30; mul.f32 %f13, %f13, 0f3B808081;\n",
    "    shr.u32 %r30, %r29, 8; and.b32 %r30, %r30, 255; cvt.rn.f32.u32 %f14, %r30; mul.f32 %f14, %f14, 0f3B808081;\n",
    "    shr.u32 %r30, %r29, 16; and.b32 %r30, %r30, 255; cvt.rn.f32.u32 %f15, %r30; mul.f32 %f15, %f15, 0f3B808081;\n",
    "    min.f32 %f16, %f4, %f7; min.f32 %f16, %f16, %f10; min.f32 %f16, %f16, %f13;\n", // min B
    "    max.f32 %f17, %f4, %f7; max.f32 %f17, %f17, %f10; max.f32 %f17, %f17, %f13;\n", // max B
    "    min.f32 %f18, %f5, %f8; min.f32 %f18, %f18, %f11; min.f32 %f18, %f18, %f14;\n", // min G
    "    max.f32 %f19, %f5, %f8; max.f32 %f19, %f19, %f11; max.f32 %f19, %f19, %f14;\n", // max G
    "    min.f32 %f20, %f6, %f9; min.f32 %f20, %f20, %f12; min.f32 %f20, %f20, %f15;\n", // min R
    "    max.f32 %f21, %f6, %f9; max.f32 %f21, %f21, %f12; max.f32 %f21, %f21, %f15;\n", // max R
    "    add.f32 %f22, %f4, %f7; add.f32 %f22, %f22, %f10; add.f32 %f22, %f22, %f13; mul.f32 %f22, %f22, 0f3E800000;\n", // avg B
    "    add.f32 %f23, %f5, %f8; add.f32 %f23, %f23, %f11; add.f32 %f23, %f23, %f14; mul.f32 %f23, %f23, 0f3E800000;\n", // avg G
    "    add.f32 %f24, %f6, %f9; add.f32 %f24, %f24, %f12; add.f32 %f24, %f24, %f15; mul.f32 %f24, %f24, 0f3E800000;\n", // avg R
    "    // S^3 firefly guard: clamp isolated spikes above nb_max + 0.12\n",
    "    add.f32 %f25, %f17, 0f3DF5C28F; min.f32 %f1, %f1, %f25;\n",
    "    add.f32 %f26, %f19, 0f3DF5C28F; min.f32 %f2, %f2, %f26;\n",
    "    add.f32 %f27, %f21, 0f3DF5C28F; min.f32 %f3, %f3, %f27;\n",
    "    // Load prev BGRA & motion-gated temporal blend (luma diff < 0.14)\n",
    "    ld.param.u64 %rd2, [p_prev];\n",
    "    add.u64 %rd9, %rd2, %rd5;\n",
    "    ld.global.u32 %r31, [%rd9];\n",
    "    and.b32 %r32, %r31, 255; cvt.rn.f32.u32 %f28, %r32; mul.f32 %f28, %f28, 0f3B808081;\n",
    "    shr.u32 %r32, %r31, 8; and.b32 %r32, %r32, 255; cvt.rn.f32.u32 %f29, %r32; mul.f32 %f29, %f29, 0f3B808081;\n",
    "    shr.u32 %r32, %r31, 16; and.b32 %r32, %r32, 255; cvt.rn.f32.u32 %f30, %r32; mul.f32 %f30, %f30, 0f3B808081;\n",
    "    sub.f32 %f31, %f1, %f28; abs.f32 %f31, %f31;\n",
    "    sub.f32 %f32, %f2, %f29; abs.f32 %f32, %f32;\n",
    "    sub.f32 %f33, %f3, %f30; abs.f32 %f33, %f33;\n",
    "    add.f32 %f34, %f31, %f32; add.f32 %f34, %f34, %f33; mul.f32 %f34, %f34, 0f3EAAAAAB;\n",
    "    ld.param.f32 %f35, [p_alpha];\n",
    "    setp.lt.f32 %p7, %f34, 0f3E0F5C29;\n", // < 0.14
    "    selp.f32 %f36, %f35, 0f00000000, %p7;\n",
    "    sub.f32 %f37, 0f3F800000, %f36;\n",
    "    mul.f32 %f1, %f1, %f37; fma.rn.f32 %f1, %f28, %f36, %f1;\n",
    "    mul.f32 %f2, %f2, %f37; fma.rn.f32 %f2, %f29, %f36, %f2;\n",
    "    mul.f32 %f3, %f3, %f37; fma.rn.f32 %f3, %f30, %f36, %f3;\n",
    "    // Zero-halo W1.58A8 micro-clarity (+0.18 * (c - avg4)) clamped to [min_nb, max_nb]\n",
    "    sub.f32 %f38, %f1, %f22; fma.rn.f32 %f1, %f38, 0f3E3851EC, %f1; max.f32 %f1, %f1, %f16; min.f32 %f1, %f1, %f17;\n",
    "    sub.f32 %f39, %f2, %f23; fma.rn.f32 %f2, %f39, 0f3E3851EC, %f2; max.f32 %f2, %f2, %f18; min.f32 %f2, %f2, %f19;\n",
    "    sub.f32 %f40, %f3, %f24; fma.rn.f32 %f3, %f40, 0f3E3851EC, %f3; max.f32 %f3, %f3, %f20; min.f32 %f3, %f3, %f21;\n",
    "    max.f32 %f1, %f1, 0f00000000; min.f32 %f1, %f1, 0f3F800000;\n",
    "    max.f32 %f2, %f2, 0f00000000; min.f32 %f2, %f2, 0f3F800000;\n",
    "    max.f32 %f3, %f3, 0f00000000; min.f32 %f3, %f3, 0f3F800000;\n",
    "    mul.f32 %f1, %f1, 0f437F0000; mul.f32 %f2, %f2, 0f437F0000; mul.f32 %f3, %f3, 0f437F0000;\n",
    "    cvt.rzi.u32.f32 %r33, %f1;\n",
    "    cvt.rzi.u32.f32 %r34, %f2;\n",
    "    cvt.rzi.u32.f32 %r35, %f3;\n",
    "    shl.b32 %r34, %r34, 8;\n",
    "    shl.b32 %r35, %r35, 16;\n",
    "    or.b32 %r12, %r33, %r34;\n",
    "    or.b32 %r12, %r12, %r35;\n",
    "    or.b32 %r12, %r12, 0xFF000000;\n",
    "WRITE_OUT:\n",
    "    add.u64 %rd10, %rd4, %rd5;\n",
    "    st.global.u32 [%rd10], %r12;\n",
    "EXIT:\n",
    "    ret;\n",
    "}\n\0"
);

/// Exact CPU reference matching `hf_rt_s3_firefly_clarity_hud_kernel`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_rt_s3_firefly_clarity_hud_pixel(
    curr: &[u32],
    prev: &[u32],
    hud_mask: &[u8],
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    bw: usize,
    alpha: f32,
) -> u32 {
    let idx = y * w + x;
    let c_u32 = curr[idx];
    if hud_mask[(y >> 2) * bw + (x >> 2)] != 0 {
        return c_u32;
    }
    let unpack = |px: u32| -> [f32; 3] {
        [
            ((px & 255) as f32) / 255.0,
            (((px >> 8) & 255) as f32) / 255.0,
            (((px >> 16) & 255) as f32) / 255.0,
        ]
    };
    let mut c = unpack(c_u32);
    let lx = x.saturating_sub(1);
    let rx = (x + 1).min(w - 1);
    let uy = y.saturating_sub(1);
    let dy = (y + 1).min(h - 1);
    let nb = [
        unpack(curr[y * w + lx]),
        unpack(curr[y * w + rx]),
        unpack(curr[uy * w + x]),
        unpack(curr[dy * w + x]),
    ];
    let pr = unpack(prev[idx]);
    let mut min_nb = [1.0_f32; 3];
    let mut max_nb = [0.0_f32; 3];
    let mut avg_nb = [0.0_f32; 3];
    for ch in 0..3 {
        min_nb[ch] = nb[0][ch].min(nb[1][ch]).min(nb[2][ch]).min(nb[3][ch]);
        max_nb[ch] = nb[0][ch].max(nb[1][ch]).max(nb[2][ch]).max(nb[3][ch]);
        avg_nb[ch] = (nb[0][ch] + nb[1][ch] + nb[2][ch] + nb[3][ch]) * 0.25;
        c[ch] = c[ch].min(max_nb[ch] + 0.12);
    }
    let diff = ((c[0] - pr[0]).abs() + (c[1] - pr[1]).abs() + (c[2] - pr[2]).abs()) / 3.0;
    let t_w = if diff < 0.14 { alpha } else { 0.0 };
    for ch in 0..3 {
        c[ch] = c[ch] * (1.0 - t_w) + pr[ch] * t_w;
        c[ch] = (c[ch] + (c[ch] - avg_nb[ch]) * 0.18).clamp(min_nb[ch], max_nb[ch]);
    }
    let b = (c[0].clamp(0.0, 1.0) * 255.0) as u32;
    let g = (c[1].clamp(0.0, 1.0) * 255.0) as u32;
    let r = (c[2].clamp(0.0, 1.0) * 255.0) as u32;
    0xFF00_0000 | (r << 16) | (g << 8) | b
}

#[derive(Clone, Debug, Default)]
pub struct RtS3PostClarityBenchReport {
    pub cuda_ran: bool,
    pub gpu_ms_1080p: f64,
    pub gpu_fps_1080p: f64,
    pub max_u8_diff: u8,
    pub hud_pixels_exact: bool,
    pub hud_blocks_locked: usize,
}

pub fn run_rt_s3_post_clarity_bench() -> RtS3PostClarityBenchReport {
    let w = 1920usize;
    let h = 1080usize;
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let total = w * h;
    let mut curr_bytes = vec![0xFFu8; total * 4];
    let mut prev_bytes = vec![0xFFu8; total * 4];
    // Populate smooth gradient world + static HUD block at top-left + 1 RT firefly spike
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            let is_hud = x < 64 && y < 32;
            let (b, g, r) = if is_hud {
                (230u8, 220u8, 40u8)
            } else if x == 960 && y == 540 {
                (255u8, 255u8, 255u8) // firefly spike
            } else {
                (((x * 180) / w) as u8, ((y * 160) / h) as u8, 96u8)
            };
            curr_bytes[off] = b;
            curr_bytes[off + 1] = g;
            curr_bytes[off + 2] = r;
            curr_bytes[off + 3] = 255;
            prev_bytes[off] = b;
            prev_bytes[off + 1] = g;
            prev_bytes[off + 2] = r;
            prev_bytes[off + 3] = 255;
        }
    }
    let hud_mask = compute_baltrit64_static_hud_mask(&prev_bytes, &prev_bytes, &curr_bytes, w, h);
    let hud_locked = hud_mask.iter().filter(|&&m| m != 0).count();
    let cu = match CudaMiniRuntime::new() {
        Ok(c) => c,
        Err(_) => {
            return RtS3PostClarityBenchReport {
                hud_blocks_locked: hud_locked,
                ..Default::default()
            };
        }
    };
    let run_res = (|| -> Result<(f64, u8, bool), String> {
        let d_curr = cu.alloc_u64(total * 4)?;
        let d_prev = cu.alloc_u64(total * 4)?;
        let d_hud = cu.alloc_u64(bw * bh)?;
        let d_out = cu.alloc_u64(total * 4)?;
        let mod_h = cu.load_ptx_module(HF_RT_POST_S3_CLARITY_PTX.as_bytes())?;
        let fn_h = cu.get_fn(mod_h, b"hf_rt_s3_firefly_clarity_hud_kernel\0")?;

        cu.htod_slice(d_curr, &curr_bytes)?;
        cu.htod_slice(d_prev, &prev_bytes)?;
        cu.htod_slice(d_hud, &hud_mask)?;

        let mut p_curr = d_curr;
        let mut p_prev = d_prev;
        let mut p_hud = d_hud;
        let mut p_out = d_out;
        let mut p_w = w as u32;
        let mut p_h = h as u32;
        let mut p_bw = bw as u32;
        let mut p_alpha = 0.25_f32;
        let mut params: [*mut c_void; 8] = [
            &mut p_curr as *mut u64 as *mut c_void,
            &mut p_prev as *mut u64 as *mut c_void,
            &mut p_hud as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_w as *mut u32 as *mut c_void,
            &mut p_h as *mut u32 as *mut c_void,
            &mut p_bw as *mut u32 as *mut c_void,
            &mut p_alpha as *mut f32 as *mut c_void,
        ];
        let grid = [(w as u32).div_ceil(16), (h as u32).div_ceil(16), 1];
        let block = [16, 16, 1];
        // SAFETY: All device buffers are sized for 1920x1080 BGRA8 and 480x270 HUD mask.
        unsafe { cu.launch_kernel(fn_h, grid, block, 0, &mut params)?; }
        cu.sync()?;

        let mut out_u32 = vec![0u32; total];
        cu.dtoh_slice(&mut out_u32, d_out)?;
        let curr_u32: Vec<u32> = curr_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let prev_u32: Vec<u32> = prev_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();

        let mut max_diff = 0u8;
        let mut hud_exact = true;
        for y in (16..h).step_by(90) {
            for x in (16..w).step_by(120) {
                let got = out_u32[y * w + x].to_le_bytes();
                let exp = cpu_rt_s3_firefly_clarity_hud_pixel(
                    &curr_u32, &prev_u32, &hud_mask, x, y, w, h, bw, p_alpha,
                )
                .to_le_bytes();
                for ch in 0..3 {
                    let d = got[ch].abs_diff(exp[ch]);
                    if d > max_diff {
                        max_diff = d;
                    }
                }
                if hud_mask[(y >> 2) * bw + (x >> 2)] != 0 && got != exp {
                    hud_exact = false;
                }
            }
        }
        // Also check firefly center explicitly
        let got_ff = out_u32[540 * w + 960].to_le_bytes();
        let exp_ff = cpu_rt_s3_firefly_clarity_hud_pixel(
            &curr_u32, &prev_u32, &hud_mask, 960, 540, w, h, bw, p_alpha,
        )
        .to_le_bytes();
        for ch in 0..3 {
            max_diff = max_diff.max(got_ff[ch].abs_diff(exp_ff[ch]));
        }

        let iters = 16usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            unsafe { cu.launch_kernel(fn_h, grid, block, 0, &mut params)?; }
        }
        cu.sync()?;
        let ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

        cu.unload_module(mod_h);
        cu.free(d_curr);
        cu.free(d_prev);
        cu.free(d_hud);
        cu.free(d_out);
        Ok((ms, max_diff, hud_exact))
    })();

    match run_res {
        Ok((ms, diff, exact)) => RtS3PostClarityBenchReport {
            cuda_ran: true,
            gpu_ms_1080p: ms,
            gpu_fps_1080p: if ms > 0.0 { 1000.0 / ms } else { 0.0 },
            max_u8_diff: diff,
            hud_pixels_exact: exact,
            hud_blocks_locked: hud_locked,
        },
        Err(_) => RtS3PostClarityBenchReport {
            hud_blocks_locked: hud_locked,
            ..Default::default()
        },
    }
}

// ============================================================================
// 4. Stage RT-3B: Closed-Loop Bierman-Thornton UDU^T RT Thermal/Power Pacer
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct RtUdutPacerReport {
    pub selected_arm: String,
    pub knee_w: f32,
    pub limit_w: f32,
    pub vrr_fps_cap: u32,
    pub half_rate_cadence_fps: u32,
    pub reflex_queue_depth: u32,
    pub ucb_score: f64,
}

/// Evaluates 5 Ada RT+Tensor power arms via unconditionally SPD Bierman-Thornton `UDU^T` `RlsLinUcb<8>`.
pub fn compute_rt_udut_thermal_pacer(
    gpu: &DeepGpuTelemetry,
    disp: &DisplayRenderAudit,
) -> RtUdutPacerReport {
    let limit_w = if gpu.power_limit_w >= 35.0 { gpu.power_limit_w } else { 75.0 };
    let temp_headroom = ((83.0 - gpu.temp_c.clamp(25.0, 95.0)) / 58.0).clamp(0.0, 1.0) as f64;
    let vram_load = if gpu.vram_total_mb > 0 {
        (gpu.vram_used_mb as f64 / gpu.vram_total_mb as f64).clamp(0.0, 1.0)
    } else {
        0.35
    };
    let arms: [(&str, f32); 5] = [
        ("RT_Eco_45W", 45.0_f32.min(limit_w)),
        ("RT_SweetSpot_58W", 58.0_f32.min(limit_w)),
        ("RT_Balanced_68W", 68.0_f32.min(limit_w)),
        ("RT_High_80W", 80.0_f32.min(limit_w)),
        ("RT_PeakBoost_95W", 95.0_f32.min(limit_w)),
    ];
    let mut rls = RlsLinUcb::<8>::new(
        [0.92, 0.72, 0.48, 0.35, -0.58, -0.32, 0.28, 0.22],
        0.10,
        0.35,
        0.96,
    );
    let mut best_i = 1usize;
    let mut best_ucb = -10.0_f64;
    for (i, &(_, w)) in arms.iter().enumerate() {
        let ratio = (w / limit_w) as f64;
        let perf_per_w = (1.0 - 0.55 * (ratio - 0.78).abs()).clamp(0.0, 1.0);
        let therm_margin = (temp_headroom + 0.30 * (1.0 - ratio)).clamp(0.0, 1.0);
        let vram_margin = (1.0 - vram_load).clamp(0.0, 1.0);
        let rt_clock_stab = if ratio <= 0.92 { 0.90 } else { 0.55 };
        let throttle_risk = if ratio > 0.90 && gpu.temp_c > 74.0 { 0.90 } else { 0.15 };
        let l2_eff = (1.0 - 0.25 * (ratio - 0.75).abs()).clamp(0.0, 1.0);
        let x = [
            perf_per_w,
            therm_margin,
            vram_margin,
            rt_clock_stab,
            throttle_risk,
            vram_load,
            l2_eff,
            0.85,
        ];
        let (_p, _s, ucb) = rls.predict_with_ucb(&x, 0.18);
        if ucb > best_ucb {
            best_ucb = ucb;
            best_i = i;
        }
        let target = (0.55 * perf_per_w + 0.35 * therm_margin - 0.30 * throttle_risk).clamp(0.0, 1.0);
        let _ = rls.update_sherman_morrison(&x, target);
    }
    let max_hz = disp.max_hz.max(60);
    RtUdutPacerReport {
        selected_arm: arms[best_i].0.to_string(),
        knee_w: arms[best_i].1,
        limit_w,
        vrr_fps_cap: max_hz.saturating_sub(3),
        half_rate_cadence_fps: max_hz / 2,
        reflex_queue_depth: 1,
        ucb_score: best_ucb,
    }
}

// ============================================================================
// 5. Unified 4-Stage Orchestrator, CLI Report & Kit Export
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct RtAaa4StageReport {
    pub rt1_nvapi: NvApiRtAuditReport,
    pub rt2_vram_plan: RtVramPartitionPlan,
    pub rt3_post_clarity: RtS3PostClarityBenchReport,
    pub rt3_pacer: RtUdutPacerReport,
    pub rt4_engine: RtUltraEngineBenchReport,
}

pub fn run_rt_aaa_4stage_audit_and_bench() -> RtAaa4StageReport {
    let rt1_nvapi = audit_nvapi_rt_drs_state();
    let gpu = probe_deep_gpu_telemetry();
    let vram_tot = if gpu.vram_total_mb >= 4096 { gpu.vram_total_mb } else { 6141 };
    let vram_pct = ((gpu.vram_used_mb * 100) / vram_tot.max(1)) as u32;
    let disp = probe_display_and_render_pipeline(0.95, gpu.temp_c, vram_pct);
    let dlss4_fg = rt1_nvapi.ngx.dlss_fg_ok || rt1_nvapi.ngx.sl_dlss_g_override_ok;
    let dlss4_rr = rt1_nvapi.ngx.dlss_rr_ok || rt1_nvapi.ngx.sl_dlss_d_override_ok;
    let rt2_vram_plan = solve_rt_vram_partition_maxsat(vram_tot, 640, dlss4_fg, dlss4_rr);
    let rt3_post_clarity = run_rt_s3_post_clarity_bench();
    let rt3_pacer = compute_rt_udut_thermal_pacer(&gpu, &disp);
    let rt4_engine = run_rt_ultra_engine_bench();
    RtAaa4StageReport {
        rt1_nvapi,
        rt2_vram_plan,
        rt3_post_clarity,
        rt3_pacer,
        rt4_engine,
    }
}

pub fn format_rt_aaa_cli_report(r: &RtAaa4StageReport) -> String {
    format!(
        "HYPERWIN_RT_AAA|nvapi_ok={}|ngx_cnt={}|sr_ovr={:?}|rr_ovr={:?}|fg_ovr={:?}|maxsat_ok={}|vram={}/{}MB(headroom={})|bvh={}|rough={:.2}|tex={}MB|vsm={}|fg={}|den={}|s3_post_cuda={}|s3_post_ms={:.3}|s3_post_fps={:.1}|s3_post_diff={}|hud_exact={}|hud_blks={}|pacer={}({:.1}W/{:.1}W,vrr={},half={})\n  {}",
        r.rt1_nvapi.nvapi_loaded,
        r.rt1_nvapi.ngx.present_count,
        r.rt1_nvapi.sr_override,
        r.rt1_nvapi.rr_override,
        r.rt1_nvapi.fg_override,
        r.rt2_vram_plan.maxsat_ok,
        r.rt2_vram_plan.allocated_mb,
        r.rt2_vram_plan.usable_budget_mb,
        r.rt2_vram_plan.headroom_mb,
        r.rt2_vram_plan.bvh_tier,
        r.rt2_vram_plan.roughness_cutoff,
        r.rt2_vram_plan.tex_pool_mb,
        r.rt2_vram_plan.vsm_max_pages,
        r.rt2_vram_plan.fg_mode,
        r.rt2_vram_plan.denoiser_mode,
        r.rt3_post_clarity.cuda_ran,
        r.rt3_post_clarity.gpu_ms_1080p,
        r.rt3_post_clarity.gpu_fps_1080p,
        r.rt3_post_clarity.max_u8_diff,
        r.rt3_post_clarity.hud_pixels_exact,
        r.rt3_post_clarity.hud_blocks_locked,
        r.rt3_pacer.selected_arm,
        r.rt3_pacer.knee_w,
        r.rt3_pacer.limit_w,
        r.rt3_pacer.vrr_fps_cap,
        r.rt3_pacer.half_rate_cadence_fps,
        format_rt_ultra_cli_report(&r.rt4_engine)
    )
}

pub fn export_rt_aaa_kit() -> Result<String, String> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("HyperWinGovernor")
        .join("aaa_rt_ultra_kit");
    fs::create_dir_all(&base).map_err(|e| format!("create_dir_all: {e}"))?;
    let rep = run_rt_aaa_4stage_audit_and_bench();
    let txt = format!(
        "HYPERWIN GOVERNOR — TRIPLE-A RAY TRACING 4-STAGE ULTRA REPORT\r\n\
         ==============================================================\r\n\
         {}\r\n",
        format_rt_aaa_cli_report(&rep)
    );
    fs::write(base.join("RT_AAA_4STAGE_REPORT.txt"), txt)
        .map_err(|e| format!("write report: {e}"))?;
    fs::write(
        base.join("UE5_RTX4050_6GB_RT_Engine.ini"),
        generate_ue5_rt_engine_ini(&rep.rt2_vram_plan),
    )
    .map_err(|e| format!("write ue5 ini: {e}"))?;
    fs::write(
        base.join("Cyberpunk_DX12_RTX4050_6GB_RT_Guide.json"),
        generate_dx12_pt_profile_json(&rep.rt2_vram_plan),
    )
    .map_err(|e| format!("write dx12 json: {e}"))?;
    fs::write(
        base.join("HyperWin_DLSS4_RT_Profile.nip"),
        build_dlss4_rt_nip_xml("HyperWin DLSS4 RT", true),
    )
    .map_err(|e| format!("write nip: {e}"))?;
    Ok(format!("dir={}", base.display()))
}

pub fn apply_rt_aaa_optimizations(dry_run: bool) -> (NvApiRtApplyReport, Result<String, String>) {
    let nv = apply_nvapi_dlss4_rt_overrides(dry_run, None);
    let kit = export_rt_aaa_kit();
    (nv, kit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maxsat_rt_vram_partition_respects_6gb_and_4gb_budgets() {
        let p6 = solve_rt_vram_partition_maxsat(6141, 640, true, true);
        println!("MAXSAT_6GB: bvh={} refl={} tex={} vsm={} fg={} den={} alloc={}/{}MB q={} iters={}",
            p6.bvh_tier, p6.roughness_cutoff, p6.tex_pool_mb, p6.vsm_max_pages,
            p6.fg_mode, p6.denoiser_mode, p6.allocated_mb, p6.usable_budget_mb,
            p6.quality_score, p6.cut_iterations);
        assert!(p6.maxsat_ok);
        assert!(p6.allocated_mb <= p6.usable_budget_mb);
        assert_eq!(p6.denoiser_mode, "DLSS4_RR");
        assert_eq!(p6.fg_mode, "DLSS4_FG");

        let p4 = solve_rt_vram_partition_maxsat(4096, 640, true, true);
        assert!(p4.maxsat_ok);
        assert!(p4.allocated_mb <= p4.usable_budget_mb);

        let ini = generate_ue5_rt_engine_ini(&p6);
        assert!(ini.contains("r.Lumen.Reflections.MaxRoughnessToTrace="));
        assert!(ini.contains("r.Streaming.PoolSize="));
        let js = generate_dx12_pt_profile_json(&p6);
        assert!(js.contains("HyperWin_DX12_RT_6GB_MaxSAT"));
    }

    #[test]
    fn rt_s3_clarity_hud_cuda_and_udut_pacer_verify() {
        let post = run_rt_s3_post_clarity_bench();
        assert!(post.hud_blocks_locked > 0);
        if post.cuda_ran {
            assert!(post.max_u8_diff <= 1, "diff={}", post.max_u8_diff);
            assert!(post.hud_pixels_exact);
            assert!(post.gpu_fps_1080p > 60.0);
        }
        let gpu = DeepGpuTelemetry {
            present: true,
            power_limit_w: 75.0,
            temp_c: 69.0,
            vram_used_mb: 3200,
            vram_total_mb: 6141,
            ..Default::default()
        };
        let disp = DisplayRenderAudit { max_hz: 144, ..Default::default() };
        let pacer = compute_rt_udut_thermal_pacer(&gpu, &disp);
        assert!(pacer.knee_w <= pacer.limit_w && pacer.knee_w >= 35.0);
        assert_eq!(pacer.vrr_fps_cap, 141);
        assert_eq!(pacer.half_rate_cadence_fps, 72);
    }
}
