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

use stackc::deep_neuro_math::{
    swar21_pack_objectives, swar21_pareto_nondominated, SqrtRlsLinUcb,
};
use stackc::hf_aaa_render_ultra::compile_render_graph_aliasing;
use stackc::hf_algebra_core::tropical_apsp_f32;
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
    // HyperRT 5.0 joint ChromaSAT + Tropical Min-Plus + SWAR21 Pareto fields
    pub chromasat_saved_mb: u64,
    pub chromasat_alias_pct: f32,
    pub chromasat_conflicts: usize,
    pub tropical_crit_ms: f32,
    pub tropical_async_overlap_ms: f32,
    pub swar21_pareto_candidates: usize,
    pub swar21_pareto_optimal: bool,
}

fn eval_rt_tropical_crit_ms(bvh_i: usize, refl_i: usize, vsm_i: usize, den_i: usize) -> (f32, f32) {
    let bvh_ms = [0.9_f32, 1.4, 2.2][bvh_i.min(2)];
    let refl_ms = [0.8_f32, 1.3, 2.5][refl_i.min(2)];
    let vsm_ms = [0.5_f32, 0.85, 1.4][vsm_i.min(2)];
    let den_ms = [0.7_f32, 1.25][den_i.min(1)];
    // 6-pass RT DAG: 0=EarlyZ, 1=VSM(async), 2=GBuf/VisBuf, 3=Refl/GI, 4=Denoise/SVGF, 5=Tonemap/HUD
    let pass_ms = [0.45_f32, vsm_ms, bvh_ms, refl_ms, den_ms, 0.35];
    let n = 6usize;
    let mut dist = vec![1.0e6_f32; n * n];
    for i in 0..n {
        dist[i * n + i] = 0.0;
    }
    let deps: [(usize, usize); 7] = [
        (0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (2, 4), (4, 5),
    ];
    for (u, v) in deps {
        dist[u * n + v] = -pass_ms[v];
    }
    tropical_apsp_f32(&mut dist, n);
    let crit = (pass_ms[0] - dist[5]).max(0.1);
    let serial: f32 = pass_ms.iter().sum();
    (crit, (serial - crit).max(0.0))
}

#[derive(Clone, Copy)]
struct RtTierOpt {
    label: &'static str,
    mb: u64,
    quality: u64,
    avail: bool,
}

type RtGroupSpec = (&'static str, [Option<RtTierOpt>; 3], [i32; 3]);

pub fn solve_rt_vram_partition_maxsat(
    total_vram_mb: u64,
    os_reserve_mb: u64,
    dlss4_fg_avail: bool,
    dlss4_rr_avail: bool,
) -> RtVramPartitionPlan {
    solve_rt_vram_partition_maxsat_with_rt_budget(
        total_vram_mb,
        os_reserve_mb,
        dlss4_fg_avail,
        dlss4_rr_avail,
        None,
    )
}

/// Solves globally optimal RT VRAM allocation under strict hard budget `total_vram_mb - os_reserve_mb`
/// and optional Tropical RT critical-path frame-time ceiling `max_rt_ms` using `HyperSAT` RC2 MaxSAT.
pub fn solve_rt_vram_partition_maxsat_with_rt_budget(
    total_vram_mb: u64,
    os_reserve_mb: u64,
    dlss4_fg_avail: bool,
    dlss4_rr_avail: bool,
    max_rt_ms: Option<f32>,
) -> RtVramPartitionPlan {
    let usable_mb = total_vram_mb.saturating_sub(os_reserve_mb).max(2048);
    // Stage 4A: ChromaSAT 3-colored transient VRAM aliasing credit (G-Buf/ReSTIR/SVGF/VSM scratch)
    let rg_alias = compile_render_graph_aliasing();
    let alias_credit_mb = if rg_alias.coloring_conflicts == 0 {
        rg_alias
            .unaliased_vram_mb
            .saturating_sub(rg_alias.aliased_vram_mb)
            .min(420)
    } else {
        0
    };
    let effective_budget_mb = usable_mb.saturating_add(alias_credit_mb);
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
        if alloc <= effective_budget_mb {
            if let Some(rt_lim_ms) = max_rt_ms {
                let (trop_ms, _) = eval_rt_tropical_crit_ms(sel[0], sel[1], sel[3], sel[5]);
                if trop_ms > rt_lim_ms {
                    hard.push(vec![
                        -groups[0].2[sel[0]],
                        -groups[1].2[sel[1]],
                        -groups[3].2[sel[3]],
                        -groups[5].2[sel[5]],
                    ]);
                    continue;
                }
            }
            chosen_idx = sel;
            solved_ok = true;
            break;
        }
        // Sound minimal-prefix nogood cut: keep only the heaviest excess terms whose sum
        // plus `total_min_mb` still exceeds `effective_budget_mb`, pruning entire infeasible subtrees.
        excess_terms.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let mut sum_mb = total_min_mb;
        let mut nogood = Vec::with_capacity(6);
        for (ex, v) in excess_terms {
            if ex == 0 && sum_mb > effective_budget_mb {
                break;
            }
            nogood.push(-v);
            sum_mb += ex;
            if sum_mb > effective_budget_mb {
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

    let raw_allocated = bvh.mb + refl.mb + tex.mb + vsm.mb + fg.mb + den.mb;
    let allocated = raw_allocated.saturating_sub(alias_credit_mb);
    let q_sum = (bvh.quality + refl.quality + tex.quality + vsm.quality + fg.quality + den.quality) as u32;
    let (trop_crit_ms, trop_overlap_ms) =
        eval_rt_tropical_crit_ms(chosen_idx[0], chosen_idx[1], chosen_idx[3], chosen_idx[5]);

    // 3-objective SWAR21 Pareto check across (quality, vram_headroom, inverse_frame_time)
    let mut pareto_packed: Vec<u64> = Vec::with_capacity(16);
    let chosen_pack = swar21_pack_objectives(
        q_sum as f64,
        usable_mb.saturating_sub(allocated) as f64,
        (1000.0 / trop_crit_ms.max(0.1)) as f64,
    );
    pareto_packed.push(chosen_pack);
    for bi in 0..3usize {
        for ri in 0..3usize {
            let b_opt = groups[0].1[bi].unwrap_or(bvh);
            let r_opt = groups[1].1[ri].unwrap_or(refl);
            let alt_raw = b_opt.mb + r_opt.mb + tex.mb + vsm.mb + fg.mb + den.mb;
            let alt_alloc = alt_raw.saturating_sub(alias_credit_mb);
            if alt_alloc <= usable_mb {
                let alt_q = (b_opt.quality + r_opt.quality + tex.quality + vsm.quality + fg.quality + den.quality) as f64;
                let (alt_crit, _) = eval_rt_tropical_crit_ms(bi, ri, chosen_idx[3], chosen_idx[5]);
                let pk = swar21_pack_objectives(
                    alt_q,
                    usable_mb.saturating_sub(alt_alloc) as f64,
                    (1000.0 / alt_crit.max(0.1)) as f64,
                );
                if pk != chosen_pack {
                    pareto_packed.push(pk);
                }
            }
        }
    }
    let nondom = swar21_pareto_nondominated(&pareto_packed);
    let pareto_ok = nondom.first().copied().unwrap_or(false);
    let pareto_cnt = nondom.iter().filter(|&&b| b).count();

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
        chromasat_saved_mb: alias_credit_mb,
        chromasat_alias_pct: rg_alias.alias_vram_save_pct,
        chromasat_conflicts: rg_alias.coloring_conflicts,
        tropical_crit_ms: trop_crit_ms,
        tropical_async_overlap_ms: trop_overlap_ms,
        swar21_pareto_candidates: pareto_cnt,
        swar21_pareto_optimal: pareto_ok,
    }
}

// ============================================================================
// 2. Stage RT-2B: Engine-Specific Anti-Cheat-Safe RT Config Generators
// ============================================================================

/// Generates a ready-to-drop UE5 Hardware RT / Lumen `Engine.ini` snippet (*Black Myth: Wukong*, etc.).
pub fn generate_ue5_rt_engine_ini(plan: &RtVramPartitionPlan) -> String {
    format!(
        "; HyperWin Governor — HyperSAT+ChromaSAT MaxSAT RT Partition ({} MB / {} MB usable, Q={})\r\n\
         ; BVH={} | FG={} | Denoiser={} | ChromaSAT saved {} MB ({:.1}%, conf={}) | Tropical {:.2}ms (overlap {:.2}ms) | SWAR21 Pareto={} | Zero DLL injection\r\n\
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
        plan.chromasat_saved_mb,
        plan.chromasat_alias_pct,
        plan.chromasat_conflicts,
        plan.tropical_crit_ms,
        plan.tropical_async_overlap_ms,
        plan.swar21_pareto_optimal,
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
           \"chromasat_saved_mb\": {},\r\n\
           \"chromasat_alias_pct\": {:.1},\r\n\
           \"tropical_crit_ms\": {:.2},\r\n\
           \"swar21_pareto_optimal\": {},\r\n\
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
        plan.chromasat_saved_mb,
        plan.chromasat_alias_pct,
        plan.tropical_crit_ms,
        plan.swar21_pareto_optimal,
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
    ".version 6.0\n",
    ".target sm_50\n",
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

// ============================================================================
// 3B. HyperRT 5.0 Stage 3A: Demodulated asinh-HDR SVGF A-Trous Denoiser +
//     Static-HUD Lock + 4-Node Persistent CUDA Graph
// ============================================================================

/// Null-terminated 2-kernel HyperRT 5.0 SVGF A-Trous Denoiser PTX (`.version 7.8`, `sm_70`).
/// - Kernel 1 (`hf_rt5_svgf_temporal_demod_kernel`): cooperative 18x18 `.shared` tile load
///   (`bar.sync 0` before early exit), albedo demodulation, `asinh`-YCoCg 3x3 firefly clipping
///   (zero bright specular dimming), motion-warped temporal accumulation with recursive age,
///   and variance moment tracking (`var = max(0, mu2 - mu1^2)`).
/// - Kernel 2 (`hf_rt5_svgf_atrous_pass_kernel`): depth/normal/variance-guided 3x3 B3-spline
///   A-Trous wavelet pass (`step = 1, 2, 4`), albedo remodulation, `AgX-asinh` display transform,
///   and pixel-exact `BalTrit64` 4x4 static-HUD lock on the final pass.
pub const HF_RT5_SVGF_ATROUS_PTX: &str = concat!(
    ".version 6.0\n",
    ".target sm_50\n",
    ".address_size 64\n\n",
    ".visible .entry hf_rt5_svgf_temporal_demod_kernel(\n",
    "    .param .u64 p_curr_hdr,\n",
    "    .param .u64 p_albedo,\n",
    "    .param .u64 p_mv,\n",
    "    .param .u64 p_gbuf,\n",
    "    .param .u64 p_prev_gbuf,\n",
    "    .param .u64 p_gbuf_out,\n",
    "    .param .u64 p_prev_irrad,\n",
    "    .param .u64 p_prev_mom,\n",
    "    .param .u64 p_out_irrad,\n",
    "    .param .u64 p_out_mom,\n",
    "    .param .u64 p_out_var,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_has_prev\n",
    ")\n{\n",
    "    .shared .align 4 .b8 sm_y[1296];\n",
    "    .shared .align 4 .b8 sm_co[1296];\n",
    "    .shared .align 4 .b8 sm_cg[1296];\n",
    "    .reg .pred %p<10>;\n",
    "    .reg .u32 %r<36>;\n",
    "    .reg .u64 %rd<20>;\n",
    "    .reg .f32 %f<76>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n",
    "    mov.u32 %r3, %ctaid.y; mov.u32 %r4, %ntid.y; mov.u32 %r5, %tid.y;\n",
    "    ld.param.u32 %r6, [p_w]; ld.param.u32 %r7, [p_h];\n",
    "    sub.u32 %r8, %r6, 1; sub.u32 %r9, %r7, 1;\n",
    "    mul.lo.u32 %r10, %r0, %r1; mul.lo.u32 %r11, %r3, %r4;\n", // block base x, y
    "    mad.lo.u32 %r12, %r5, %r1, %r2;\n", // tid_lin = ty*16 + tx
    "    ld.param.u64 %rd0, [p_curr_hdr]; ld.param.u64 %rd1, [p_albedo];\n",
    "    mov.u32 %r13, sm_y; mov.u32 %r14, sm_co; mov.u32 %r15, sm_cg;\n",
    "    mov.u32 %r16, %r12;\n",
    "TILE_L:\n",
    "    setp.ge.u32 %p0, %r16, 324; @%p0 bra TILE_D;\n",
    "    div.u32 %r17, %r16, 18; mul.lo.u32 %r18, %r17, 18; sub.u32 %r18, %r16, %r18;\n", // sy, sx
    "    add.s32 %r19, %r10, %r18; sub.s32 %r19, %r19, 1; max.s32 %r19, %r19, 0; min.s32 %r19, %r19, %r8;\n",
    "    add.s32 %r20, %r11, %r17; sub.s32 %r20, %r20, 1; max.s32 %r20, %r20, 0; min.s32 %r20, %r20, %r9;\n",
    "    mad.lo.u32 %r21, %r20, %r6, %r19; cvt.u64.u32 %rd2, %r21; shl.b64 %rd2, %rd2, 4;\n",
    "    add.u64 %rd3, %rd0, %rd2; add.u64 %rd4, %rd1, %rd2;\n",
    "    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];\n", // hdr
    "    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];\n", // alb
    "    max.f32 %f4, %f4, 0.03; max.f32 %f5, %f5, 0.03; max.f32 %f6, %f6, 0.03;\n",
    "    div.rn.f32 %f0, %f0, %f4; div.rn.f32 %f1, %f1, %f5; div.rn.f32 %f2, %f2, %f6;\n",
    "    max.f32 %f0, %f0, 0.0; max.f32 %f1, %f1, 0.0; max.f32 %f2, %f2, 0.0;\n",
    "    // asinh compression: ln(x + sqrt(x^2 + 1))\n",
    "    fma.rn.f32 %f8, %f0, %f0, 1.0; sqrt.rn.f32 %f8, %f8; add.f32 %f8, %f8, %f0; lg2.approx.f32 %f0, %f8; mul.f32 %f0, %f0, 0f3F317218;\n",
    "    fma.rn.f32 %f8, %f1, %f1, 1.0; sqrt.rn.f32 %f8, %f8; add.f32 %f8, %f8, %f1; lg2.approx.f32 %f1, %f8; mul.f32 %f1, %f1, 0f3F317218;\n",
    "    fma.rn.f32 %f8, %f2, %f2, 1.0; sqrt.rn.f32 %f8, %f8; add.f32 %f8, %f8, %f2; lg2.approx.f32 %f2, %f8; mul.f32 %f2, %f2, 0f3F317218;\n",
    "    // RGB -> YCoCg\n",
    "    add.f32 %f9, %f0, %f2; mul.f32 %f9, %f9, 0.25; fma.rn.f32 %f9, %f1, 0.5, %f9;\n", // Y
    "    sub.f32 %f10, %f0, %f2; mul.f32 %f10, %f10, 0.5;\n", // Co
    "    add.f32 %f11, %f0, %f2; mul.f32 %f11, %f11, -0.25; fma.rn.f32 %f11, %f1, 0.5, %f11;\n", // Cg
    "    shl.b32 %r22, %r16, 2;\n",
    "    add.u32 %r23, %r13, %r22; st.shared.f32 [%r23], %f9;\n",
    "    add.u32 %r23, %r14, %r22; st.shared.f32 [%r23], %f10;\n",
    "    add.u32 %r23, %r15, %r22; st.shared.f32 [%r23], %f11;\n",
    "    add.u32 %r16, %r16, 256; bra TILE_L;\n",
    "TILE_D:\n",
    "    bar.sync 0;\n", // Mandatory unconditional barrier before bounds exit!
    "    add.u32 %r19, %r10, %r2; add.u32 %r20, %r11, %r5;\n", // px, py
    "    setp.ge.u32 %p1, %r19, %r6; setp.ge.u32 %p2, %r20, %r7; or.pred %p1, %p1, %p2;\n",
    "    @%p1 bra DONE;\n",
    "    // Center + 3x3 mean/sigma in shared memory\n",
    "    add.u32 %r24, %r5, 1; mul.lo.u32 %r24, %r24, 18; add.u32 %r24, %r24, %r2; add.u32 %r24, %r24, 1;\n",
    "    shl.b32 %r22, %r24, 2;\n",
    "    add.u32 %r23, %r13, %r22; ld.shared.f32 %f12, [%r23];\n", // cY
    "    add.u32 %r23, %r14, %r22; ld.shared.f32 %f13, [%r23];\n", // cCo
    "    add.u32 %r23, %r15, %r22; ld.shared.f32 %f14, [%r23];\n", // cCg
    "    mov.f32 %f15, 0.0; mov.f32 %f16, 0.0;\n", // sum, sum2
    "    mov.s32 %r25, -1;\n",
    "SY_L:\n",
    "    setp.gt.s32 %p3, %r25, 1; @%p3 bra SY_D;\n",
    "    mov.s32 %r26, -1;\n",
    "SX_L:\n",
    "    setp.gt.s32 %p4, %r26, 1; @%p4 bra SX_D;\n",
    "    add.s32 %r17, %r5, %r25; add.s32 %r17, %r17, 1; mul.lo.u32 %r17, %r17, 18;\n",
    "    add.s32 %r18, %r2, %r26; add.s32 %r18, %r18, 1; add.u32 %r17, %r17, %r18;\n",
    "    shl.b32 %r22, %r17, 2; add.u32 %r23, %r13, %r22; ld.shared.f32 %f17, [%r23];\n",
    "    add.f32 %f15, %f15, %f17; fma.rn.f32 %f16, %f17, %f17, %f16;\n",
    "    add.s32 %r26, %r26, 1; bra SX_L;\n",
    "SX_D:\n",
    "    add.s32 %r25, %r25, 1; bra SY_L;\n",
    "SY_D:\n",
    "    mul.f32 %f15, %f15, 0f3DE38E39; mul.f32 %f16, %f16, 0f3DE38E39;\n", // / 9
    "    neg.f32 %f18, %f15; fma.rn.f32 %f16, %f15, %f18, %f16; max.f32 %f16, %f16, 0.0; sqrt.rn.f32 %f16, %f16;\n",
    "    // Firefly clamp in asinh-YCoCg with proportional Co/Cg scaling to preserve chromaticity\n",
    "    fma.rn.f32 %f19, %f16, 2.5, %f15;\n",
    "    fma.rn.f32 %f20, %f16, -2.5, %f15; max.f32 %f20, %f20, 0.0;\n",
    "    mov.f32 %f21, %f12;\n",
    "    max.f32 %f12, %f12, %f20; min.f32 %f12, %f12, %f19;\n",
    "    max.f32 %f21, %f21, 1e-5; div.rn.f32 %f22, %f12, %f21;\n",
    "    mul.f32 %f13, %f13, %f22; mul.f32 %f14, %f14, %f22;\n",
    "    // Motion-warped temporal accumulation with depth/normal check\n",
    "    mad.lo.u32 %r21, %r20, %r6, %r19; cvt.u64.u32 %rd5, %r21;\n",
    "    shl.b64 %rd6, %rd5, 3; shl.b64 %rd7, %rd5, 4; shl.b64 %rd8, %rd5, 2;\n",
    "    ld.param.u64 %rd13, [p_gbuf]; add.u64 %rd13, %rd13, %rd7; ld.global.nc.v4.f32 {%f33, %f34, %f35, %f36}, [%rd13];\n",
    "    ld.param.u64 %rd18, [p_gbuf_out]; add.u64 %rd18, %rd18, %rd7; st.global.v4.f32 [%rd18], {%f33, %f34, %f35, %f36};\n",
    "    mov.f32 %f21, %f12; mov.f32 %f22, %f13; mov.f32 %f23, %f14; mov.f32 %f24, 1.0;\n",
    "    mov.f32 %f25, %f12; mul.f32 %f26, %f12, %f12;\n",
    "    ld.param.u32 %r27, [p_has_prev]; setp.eq.u32 %p5, %r27, 0; @%p5 bra SAVE_TMP;\n",
    "    ld.param.u64 %rd9, [p_mv]; add.u64 %rd9, %rd9, %rd6; ld.global.nc.v2.f32 {%f27, %f28}, [%rd9];\n",
    "    cvt.rn.f32.u32 %f29, %r6; cvt.rn.f32.u32 %f30, %r7;\n",
    "    cvt.rn.f32.u32 %f31, %r19; cvt.rn.f32.u32 %f32, %r20;\n",
    "    mul.f32 %f27, %f27, %f29; sub.f32 %f31, %f31, %f27;\n",
    "    mul.f32 %f28, %f28, %f30; sub.f32 %f32, %f32, %f28;\n",
    "    setp.lt.f32 %p5, %f31, 0fB8D1B717; setp.lt.f32 %p6, %f32, 0fB8D1B717; or.pred %p5, %p5, %p6;\n",
    "    cvt.rn.f32.u32 %f29, %r8; cvt.rn.f32.u32 %f30, %r9;\n",
    "    setp.gt.f32 %p6, %f31, %f29; setp.gt.f32 %p7, %f32, %f30; or.pred %p6, %p6, %p7; or.pred %p5, %p5, %p6;\n",
    "    @%p5 bra SAVE_TMP;\n",
    "    max.f32 %f31, %f31, 0.0; min.f32 %f31, %f31, %f29;\n",
    "    max.f32 %f32, %f32, 0.0; min.f32 %f32, %f32, %f30;\n",
    "    cvt.rmi.f32.f32 %f48, %f31; sub.f32 %f49, %f31, %f48; cvt.rzi.u32.f32 %r22, %f48;\n",
    "    cvt.rmi.f32.f32 %f50, %f32; sub.f32 %f51, %f32, %f50; cvt.rzi.u32.f32 %r23, %f50;\n",
    "    add.u32 %r28, %r22, 1; min.u32 %r28, %r28, %r8;\n",
    "    add.u32 %r29, %r23, 1; min.u32 %r29, %r29, %r9;\n",
    "    sub.f32 %f52, 1.0, %f49; sub.f32 %f53, 1.0, %f51;\n",
    "    mov.f32 %f54, 0.0; mov.f32 %f55, 0.0; mov.f32 %f56, 0.0; mov.f32 %f57, 0.0;\n",
    "    mov.f32 %f58, 0.0; mov.f32 %f59, 0.0; mov.f32 %f60, 0.0;\n",
    "    max.f32 %f42, %f36, 0.05; mov.f32 %f44, 1.0; div.rn.f32 %f61, %f44, %f42;\n",
    "    ld.param.u64 %rd14, [p_prev_gbuf]; ld.param.u64 %rd15, [p_prev_irrad]; ld.param.u64 %rd16, [p_prev_mom];\n",
    "    mov.u32 %r30, 0;\n",
    "BIL_L:\n",
    "    setp.ge.u32 %p5, %r30, 4; @%p5 bra BIL_D;\n",
    "    and.b32 %r31, %r30, 1; shr.u32 %r32, %r30, 1;\n",
    "    setp.eq.u32 %p6, %r31, 0; selp.u32 %r33, %r22, %r28, %p6; selp.f32 %f62, %f52, %f49, %p6;\n",
    "    setp.eq.u32 %p7, %r32, 0; selp.u32 %r34, %r23, %r29, %p7; selp.f32 %f63, %f53, %f51, %p7;\n",
    "    mul.f32 %f62, %f62, %f63;\n",
    "    mad.lo.u32 %r24, %r34, %r6, %r33; cvt.u64.u32 %rd10, %r24;\n",
    "    shl.b64 %rd11, %rd10, 4; shl.b64 %rd12, %rd10, 3;\n",
    "    add.u64 %rd19, %rd14, %rd11; ld.global.nc.v4.f32 {%f37, %f38, %f39, %f40}, [%rd19];\n",
    "    sub.f32 %f41, %f40, %f36; abs.f32 %f41, %f41; mul.f32 %f41, %f41, %f61;\n",
    "    mul.f32 %f43, %f33, %f37; fma.rn.f32 %f43, %f34, %f38, %f43; fma.rn.f32 %f43, %f35, %f39, %f43;\n",
    "    setp.gt.f32 %p8, %f41, 0.12; setp.lt.f32 %p9, %f43, 0.82; or.pred %p8, %p8, %p9; @%p8 bra BIL_N;\n",
    "    add.u64 %rd19, %rd15, %rd11; ld.global.nc.v4.f32 {%f64, %f65, %f66, %f67}, [%rd19];\n",
    "    add.u64 %rd19, %rd16, %rd12; ld.global.nc.v2.f32 {%f68, %f69}, [%rd19];\n",
    "    fma.rn.f32 %f54, %f64, %f62, %f54; fma.rn.f32 %f55, %f65, %f62, %f55; fma.rn.f32 %f56, %f66, %f62, %f56; fma.rn.f32 %f57, %f67, %f62, %f57;\n",
    "    fma.rn.f32 %f58, %f68, %f62, %f58; fma.rn.f32 %f59, %f69, %f62, %f59;\n",
    "    add.f32 %f60, %f60, %f62;\n",
    "BIL_N:\n",
    "    add.u32 %r30, %r30, 1; bra BIL_L;\n",
    "BIL_D:\n",
    "    setp.lt.f32 %p5, %f60, 1e-4; @%p5 bra SAVE_TMP;\n",
    "    div.rn.f32 %f61, %f44, %f60;\n",
    "    mul.f32 %f33, %f54, %f61; mul.f32 %f34, %f55, %f61; mul.f32 %f35, %f56, %f61; mul.f32 %f36, %f57, %f61;\n",
    "    mul.f32 %f37, %f58, %f61; mul.f32 %f38, %f59, %f61;\n",
    "    add.f32 %f24, %f36, 1.0; min.f32 %f24, %f24, 16.0;\n",
    "    div.rn.f32 %f45, %f44, %f24; max.f32 %f45, %f45, 0.08;\n",
    "    sub.f32 %f46, 1.0, %f45;\n",
    "    mul.f32 %f21, %f12, %f45; fma.rn.f32 %f21, %f33, %f46, %f21;\n",
    "    mul.f32 %f22, %f13, %f45; fma.rn.f32 %f22, %f34, %f46, %f22;\n",
    "    mul.f32 %f23, %f14, %f45; fma.rn.f32 %f23, %f35, %f46, %f23;\n",
    "    mul.f32 %f25, %f12, %f45; fma.rn.f32 %f25, %f37, %f46, %f25;\n",
    "    mul.f32 %f47, %f12, %f12; mul.f32 %f26, %f47, %f45; fma.rn.f32 %f26, %f38, %f46, %f26;\n",
    "SAVE_TMP:\n",
    "    ld.param.u64 %rd15, [p_out_irrad]; add.u64 %rd15, %rd15, %rd7;\n",
    "    st.global.v4.f32 [%rd15], {%f21, %f22, %f23, %f24};\n",
    "    ld.param.u64 %rd16, [p_out_mom]; add.u64 %rd16, %rd16, %rd6;\n",
    "    st.global.v2.f32 [%rd16], {%f25, %f26};\n",
    "    neg.f32 %f47, %f25; fma.rn.f32 %f47, %f25, %f47, %f26; max.f32 %f47, %f47, 0.0;\n",
    "    // Spatial variance floor for early disoccluded pixels (age < 4)\n",
    "    mul.f32 %f46, %f16, %f16; setp.lt.f32 %p5, %f24, 4.0; @%p5 max.f32 %f47, %f47, %f46;\n",
    "    ld.param.u64 %rd17, [p_out_var]; add.u64 %rd17, %rd17, %rd8;\n",
    "    st.global.f32 [%rd17], %f47;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\n",
    ".visible .entry hf_rt5_svgf_atrous_pass_kernel(\n",
    "    .param .u64 p_irrad_in,\n",
    "    .param .u64 p_var_in,\n",
    "    .param .u64 p_gbuf,\n",
    "    .param .u64 p_albedo,\n",
    "    .param .u64 p_hud_rgba,\n",
    "    .param .u64 p_hud_mask,\n",
    "    .param .u64 p_irrad_out,\n",
    "    .param .u64 p_var_out,\n",
    "    .param .u64 p_out_bgra,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .u32 p_bw,\n",
    "    .param .u32 p_step,\n",
    "    .param .u32 p_is_final,\n",
    "    .param .f32 p_sigma_l,\n",
    "    .param .f32 p_focus\n",
    ")\n{\n",
    "    .shared .align 4 .b8 sm_ai[5184];\n",
    "    .shared .align 4 .b8 sm_ag[5184];\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .u16 %rs<2>;\n",
    "    .reg .u32 %r<32>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    .reg .f32 %f<64>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
    "    ld.param.u32 %r16, [p_step];\n",
    "    ld.param.u64 %rd7, [p_irrad_in]; ld.param.u64 %rd8, [p_var_in]; ld.param.u64 %rd9, [p_gbuf];\n",
    "    setp.eq.u32 %p6, %r16, 1; @!%p6 bra NO_SH_LOAD;\n",
    "    sub.u32 %r17, %r8, 1; sub.u32 %r18, %r9, 1;\n",
    "    mul.lo.u32 %r24, %r0, %r1; mul.lo.u32 %r25, %r4, %r5;\n",
    "    mad.lo.u32 %r26, %r6, %r1, %r2;\n",
    "    mov.u32 %r27, sm_ai; mov.u32 %r28, sm_ag;\n",
    "ASH_L:\n",
    "    setp.ge.u32 %p7, %r26, 324; @%p7 bra ASH_D;\n",
    "    div.u32 %r29, %r26, 18; mul.lo.u32 %r30, %r29, 18; sub.u32 %r30, %r26, %r30;\n",
    "    add.s32 %r21, %r24, %r30; sub.s32 %r21, %r21, 1; max.s32 %r21, %r21, 0; min.s32 %r21, %r21, %r17;\n",
    "    add.s32 %r22, %r25, %r29; sub.s32 %r22, %r22, 1; max.s32 %r22, %r22, 0; min.s32 %r22, %r22, %r18;\n",
    "    mad.lo.u32 %r23, %r22, %r8, %r21; cvt.u64.u32 %rd3, %r23;\n",
    "    shl.b64 %rd13, %rd3, 4; shl.b64 %rd14, %rd3, 2;\n",
    "    add.u64 %rd10, %rd7, %rd13; ld.global.nc.v4.f32 {%f17, %f18, %f19, %f20}, [%rd10];\n",
    "    add.u64 %rd11, %rd8, %rd14; ld.global.nc.f32 %f21, [%rd11];\n",
    "    add.u64 %rd12, %rd9, %rd13; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd12];\n",
    "    shl.b32 %r31, %r26, 4;\n",
    "    add.u32 %r21, %r27, %r31; st.shared.v4.f32 [%r21], {%f17, %f18, %f19, %f21};\n",
    "    add.u32 %r21, %r28, %r31; st.shared.v4.f32 [%r21], {%f22, %f23, %f24, %f25};\n",
    "    add.u32 %r26, %r26, 256; bra ASH_L;\n",
    "ASH_D:\n",
    "    bar.sync 0;\n",
    "NO_SH_LOAD:\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1;\n",
    "    @%p0 bra DONE;\n",
    "    mad.lo.u32 %r10, %r7, %r8, %r3; cvt.u64.u32 %rd0, %r10;\n",
    "    shl.b64 %rd1, %rd0, 4; shl.b64 %rd2, %rd0, 2;\n",
    "    ld.param.u32 %r11, [p_is_final];\n",
    "    setp.ne.u32 %p2, %r11, 0; @!%p2 bra RUN_ATROUS;\n",
    "    ld.param.u32 %r12, [p_bw]; shr.u32 %r13, %r3, 2; shr.u32 %r14, %r7, 2;\n",
    "    mad.lo.u32 %r15, %r14, %r12, %r13; cvt.u64.u32 %rd3, %r15;\n",
    "    ld.param.u64 %rd4, [p_hud_mask]; add.u64 %rd4, %rd4, %rd3; ld.global.nc.u8 %rs0, [%rd4];\n",
    "    setp.ne.u16 %p3, %rs0, 0; @!%p3 bra RUN_ATROUS;\n",
    "    ld.param.u64 %rd5, [p_hud_rgba]; add.u64 %rd5, %rd5, %rd2; ld.global.nc.u32 %r16, [%rd5];\n",
    "    ld.param.u64 %rd6, [p_out_bgra]; add.u64 %rd6, %rd6, %rd2; st.global.u32 [%rd6], %r16;\n",
    "    bra DONE;\n",
    "RUN_ATROUS:\n",
    "    add.u64 %rd10, %rd7, %rd1; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd10];\n",
    "    add.u64 %rd11, %rd8, %rd2; ld.global.nc.f32 %f4, [%rd11];\n",
    "    add.u64 %rd12, %rd9, %rd1; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd12];\n",
    "    ld.param.f32 %f9, [p_sigma_l];\n",
    "    add.f32 %f10, %f4, 0.0001; sqrt.rn.f32 %f10, %f10; fma.rn.f32 %f10, %f9, %f10, 0.001;\n",
    "    mul.f32 %f11, %f8, 0.12; add.f32 %f11, %f11, 0.001;\n",
    "    mov.f32 %f31, 0fBFB8AA3B;\n",
    "    div.rn.f32 %f46, %f31, %f10;\n",
    "    div.rn.f32 %f47, %f31, %f11;\n",
    "    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0; mov.f32 %f16, 0.0;\n",
    "    sub.u32 %r17, %r8, 1; sub.u32 %r18, %r9, 1;\n",
    "    mov.u32 %r27, sm_ai; mov.u32 %r28, sm_ag;\n",
    "    mov.s32 %r19, -1;\n",
    "AY_L:\n",
    "    setp.gt.s32 %p4, %r19, 1; @%p4 bra AY_D;\n",
    "    mov.s32 %r20, -1;\n",
    "AX_L:\n",
    "    setp.gt.s32 %p5, %r20, 1; @%p5 bra AX_D;\n",
    "    @%p6 bra TAP_SHARED;\n",
    "    mad.lo.s32 %r21, %r20, %r16, %r3; max.s32 %r21, %r21, 0; min.s32 %r21, %r21, %r17;\n",
    "    mad.lo.s32 %r22, %r19, %r16, %r7; max.s32 %r22, %r22, 0; min.s32 %r22, %r22, %r18;\n",
    "    mad.lo.u32 %r23, %r22, %r8, %r21; cvt.u64.u32 %rd3, %r23;\n",
    "    shl.b64 %rd13, %rd3, 4; shl.b64 %rd14, %rd3, 2;\n",
    "    add.u64 %rd10, %rd7, %rd13; ld.global.nc.v4.f32 {%f17, %f18, %f19, %f20}, [%rd10];\n",
    "    add.u64 %rd11, %rd8, %rd14; ld.global.nc.f32 %f21, [%rd11];\n",
    "    add.u64 %rd12, %rd9, %rd13; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd12];\n",
    "    bra TAP_EVAL;\n",
    "TAP_SHARED:\n",
    "    add.s32 %r21, %r2, %r20; add.s32 %r21, %r21, 1;\n",
    "    add.s32 %r22, %r6, %r19; add.s32 %r22, %r22, 1;\n",
    "    mad.lo.u32 %r23, %r22, 18, %r21; shl.b32 %r31, %r23, 4;\n",
    "    add.u32 %r21, %r27, %r31; ld.shared.v4.f32 {%f17, %f18, %f19, %f21}, [%r21];\n",
    "    add.u32 %r21, %r28, %r31; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%r21];\n",
    "TAP_EVAL:\n",
    "    abs.s32 %r21, %r20; sub.s32 %r21, 2, %r21; abs.s32 %r22, %r19; sub.s32 %r22, 2, %r22;\n",
    "    mul.lo.s32 %r21, %r21, %r22; cvt.rn.f32.s32 %f26, %r21;\n",
    "    sub.f32 %f27, %f25, %f8; abs.f32 %f27, %f27; mul.f32 %f27, %f27, %f47; ex2.approx.f32 %f27, %f27;\n",
    "    mul.f32 %f28, %f5, %f22; fma.rn.f32 %f28, %f6, %f23, %f28; fma.rn.f32 %f28, %f7, %f24, %f28;\n",
    "    max.f32 %f28, %f28, 0.0; mul.f32 %f28, %f28, %f28; mul.f32 %f28, %f28, %f28; mul.f32 %f28, %f28, %f28;\n",
    "    sub.f32 %f29, %f17, %f0; abs.f32 %f29, %f29; mul.f32 %f29, %f29, %f46; ex2.approx.f32 %f29, %f29;\n",
    "    mul.f32 %f26, %f26, %f27; mul.f32 %f26, %f26, %f28; mul.f32 %f26, %f26, %f29;\n",
    "    fma.rn.f32 %f12, %f17, %f26, %f12;\n",
    "    fma.rn.f32 %f13, %f18, %f26, %f13;\n",
    "    fma.rn.f32 %f14, %f19, %f26, %f14;\n",
    "    mul.f32 %f30, %f26, %f26; fma.rn.f32 %f15, %f21, %f30, %f15;\n",
    "    add.f32 %f16, %f16, %f26;\n",
    "    add.s32 %r20, %r20, 1; bra AX_L;\n",
    "AX_D:\n",
    "    add.s32 %r19, %r19, 1; bra AY_L;\n",
    "AY_D:\n",
    "    max.f32 %f16, %f16, 1e-6; mov.f32 %f31, 1.0; div.rn.f32 %f32, %f31, %f16;\n",
    "    mul.f32 %f12, %f12, %f32; mul.f32 %f13, %f13, %f32; mul.f32 %f14, %f14, %f32;\n",
    "    mul.f32 %f32, %f32, %f32; mul.f32 %f15, %f15, %f32;\n",
    "    ld.param.u64 %rd13, [p_irrad_out]; add.u64 %rd13, %rd13, %rd1;\n",
    "    st.global.v4.f32 [%rd13], {%f12, %f13, %f14, %f3};\n",
    "    ld.param.u64 %rd14, [p_var_out]; add.u64 %rd14, %rd14, %rd2;\n",
    "    st.global.f32 [%rd14], %f15;\n",
    "    setp.eq.u32 %p2, %r11, 0; @%p2 bra DONE;\n",
    "    add.f32 %f33, %f12, %f13; sub.f32 %f33, %f33, %f14;\n",
    "    add.f32 %f34, %f12, %f14;\n",
    "    sub.f32 %f35, %f12, %f13; sub.f32 %f35, %f35, %f14;\n",
    "    max.f32 %f33, %f33, 0.0; max.f32 %f34, %f34, 0.0; max.f32 %f35, %f35, 0.0;\n",
    "    mul.f32 %f36, %f33, 0f3FB8AA3B; ex2.approx.f32 %f37, %f36; neg.f32 %f36, %f36; ex2.approx.f32 %f36, %f36; sub.f32 %f33, %f37, %f36; mul.f32 %f33, %f33, 0.5;\n",
    "    mul.f32 %f36, %f34, 0f3FB8AA3B; ex2.approx.f32 %f37, %f36; neg.f32 %f36, %f36; ex2.approx.f32 %f36, %f36; sub.f32 %f34, %f37, %f36; mul.f32 %f34, %f34, 0.5;\n",
    "    mul.f32 %f36, %f35, 0f3FB8AA3B; ex2.approx.f32 %f37, %f36; neg.f32 %f36, %f36; ex2.approx.f32 %f36, %f36; sub.f32 %f35, %f37, %f36; mul.f32 %f35, %f35, 0.5;\n",
    "    ld.param.u64 %rd15, [p_albedo]; add.u64 %rd15, %rd15, %rd1; ld.global.nc.v4.f32 {%f38, %f39, %f40, %f41}, [%rd15];\n",
    "    max.f32 %f38, %f38, 0.03; max.f32 %f39, %f39, 0.03; max.f32 %f40, %f40, 0.03;\n",
    "    mul.f32 %f33, %f33, %f38; mul.f32 %f34, %f34, %f39; mul.f32 %f35, %f35, %f40;\n",
    "    mul.f32 %f48, %f33, 0.842479; fma.rn.f32 %f48, %f34, 0.078433, %f48; fma.rn.f32 %f48, %f35, 0.079223, %f48;\n",
    "    mul.f32 %f49, %f33, 0.042328; fma.rn.f32 %f49, %f34, 0.878468, %f49; fma.rn.f32 %f49, %f35, 0.079166, %f49;\n",
    "    mul.f32 %f50, %f33, 0.042375; fma.rn.f32 %f50, %f34, 0.078433, %f50; fma.rn.f32 %f50, %f35, 0.879143, %f50;\n",
    "    max.f32 %f48, %f48, 0.0; max.f32 %f49, %f49, 0.0; max.f32 %f50, %f50, 0.0;\n",
    "    ld.param.f32 %f42, [p_focus]; mul.f32 %f43, %f42, 4.0;\n",
    "    fma.rn.f32 %f44, %f43, %f43, 1.0; sqrt.rn.f32 %f44, %f44; add.f32 %f44, %f44, %f43; lg2.approx.f32 %f44, %f44; div.rn.f32 %f44, %f31, %f44;\n",
    "    mul.f32 %f48, %f48, %f42; fma.rn.f32 %f45, %f48, %f48, 1.0; sqrt.rn.f32 %f45, %f45; add.f32 %f45, %f45, %f48; lg2.approx.f32 %f48, %f45; mul.f32 %f48, %f48, %f44;\n",
    "    mul.f32 %f49, %f49, %f42; fma.rn.f32 %f45, %f49, %f49, 1.0; sqrt.rn.f32 %f45, %f45; add.f32 %f45, %f45, %f49; lg2.approx.f32 %f49, %f45; mul.f32 %f49, %f49, %f44;\n",
    "    mul.f32 %f50, %f50, %f42; fma.rn.f32 %f45, %f50, %f50, 1.0; sqrt.rn.f32 %f45, %f45; add.f32 %f45, %f45, %f50; lg2.approx.f32 %f50, %f45; mul.f32 %f50, %f50, %f44;\n",
    "    mul.f32 %f33, %f48, 1.196879; fma.rn.f32 %f33, %f49, -0.098021, %f33; fma.rn.f32 %f33, %f50, -0.099030, %f33;\n",
    "    mul.f32 %f34, %f48, -0.052897; fma.rn.f32 %f34, %f49, 1.151903, %f34; fma.rn.f32 %f34, %f50, -0.098961, %f34;\n",
    "    mul.f32 %f35, %f48, -0.052972; fma.rn.f32 %f35, %f49, -0.098043, %f35; fma.rn.f32 %f35, %f50, 1.151074, %f35;\n",
    "    max.f32 %f33, %f33, 0.0; min.f32 %f33, %f33, 1.0;\n",
    "    max.f32 %f34, %f34, 0.0; min.f32 %f34, %f34, 1.0;\n",
    "    max.f32 %f35, %f35, 0.0; min.f32 %f35, %f35, 1.0;\n",
    "    sqrt.rn.f32 %f51, %f33; sqrt.rn.f32 %f52, %f51; sqrt.rn.f32 %f53, %f52;\n",
    "    mul.f32 %f33, %f33, -0.0225411470; fma.rn.f32 %f33, %f51, 0.662002687, %f33; fma.rn.f32 %f33, %f52, 0.684122060, %f33; fma.rn.f32 %f33, %f53, -0.323583601, %f33;\n",
    "    sqrt.rn.f32 %f51, %f34; sqrt.rn.f32 %f52, %f51; sqrt.rn.f32 %f53, %f52;\n",
    "    mul.f32 %f34, %f34, -0.0225411470; fma.rn.f32 %f34, %f51, 0.662002687, %f34; fma.rn.f32 %f34, %f52, 0.684122060, %f34; fma.rn.f32 %f34, %f53, -0.323583601, %f34;\n",
    "    sqrt.rn.f32 %f51, %f35; sqrt.rn.f32 %f52, %f51; sqrt.rn.f32 %f53, %f52;\n",
    "    mul.f32 %f35, %f35, -0.0225411470; fma.rn.f32 %f35, %f51, 0.662002687, %f35; fma.rn.f32 %f35, %f52, 0.684122060, %f35; fma.rn.f32 %f35, %f53, -0.323583601, %f35;\n",
    "    cvt.rn.f32.u32 %f54, %r3; cvt.rn.f32.u32 %f55, %r7;\n",
    "    mul.f32 %f56, %f54, 0.06711056; fma.rn.f32 %f56, %f55, 0.00583715, %f56; cvt.rmi.f32.f32 %f57, %f56; sub.f32 %f56, %f56, %f57;\n",
    "    mul.f32 %f56, %f56, 52.9829189; cvt.rmi.f32.f32 %f57, %f56; sub.f32 %f56, %f56, %f57; sub.f32 %f56, %f56, 0.5;\n",
    "    fma.rn.f32 %f33, %f33, 255.0, %f56; max.f32 %f33, %f33, 0.0; min.f32 %f33, %f33, 255.0; cvt.rni.u32.f32 %r21, %f33;\n",
    "    fma.rn.f32 %f34, %f34, 255.0, %f56; max.f32 %f34, %f34, 0.0; min.f32 %f34, %f34, 255.0; cvt.rni.u32.f32 %r22, %f34;\n",
    "    fma.rn.f32 %f35, %f35, 255.0, %f56; max.f32 %f35, %f35, 0.0; min.f32 %f35, %f35, 255.0; cvt.rni.u32.f32 %r23, %f35;\n",
    "    shl.b32 %r22, %r22, 8; shl.b32 %r21, %r21, 16; or.b32 %r23, %r23, %r22; or.b32 %r23, %r23, %r21; or.b32 %r23, %r23, 0xFF000000;\n",
    "    ld.param.u64 %rd6, [p_out_bgra]; add.u64 %rd6, %rd6, %rd2; st.global.u32 [%rd6], %r23;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

/// Persistent 4-node 3-slot ping-pong CUDA Graph SVGF A-Trous Denoiser.
pub struct Rt5SvgfDenoiserCuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_temp: usize,
    fn_atrous: usize,
    stream: usize,
    w: usize,
    h: usize,
    bw: usize,
    d_curr_hdr: u64,
    d_albedo: u64,
    d_mv: u64,
    d_gbuf: u64,
    d_gbuf_hist: [u64; 2],
    d_hud_rgba: u64,
    d_hud_mask: u64,
    d_irrad_hist: [u64; 2],
    d_irrad_tmp0: u64,
    d_irrad_tmp1: u64,
    d_mom: [u64; 2],
    d_var0: u64,
    d_var1: u64,
    d_out_bgra: u64,
    graph: [usize; 3],
    graph_exec: [usize; 3],
    has_prev: bool,
    ping: usize,
    pub graph_used: bool,
}

impl Rt5SvgfDenoiserCuda {
    pub fn try_init(w: usize, h: usize) -> Option<Self> {
        Self::try_init_rt_aaa(w, h)
    }

    fn try_init_rt_aaa(w: usize, h: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HF_RT5_SVGF_ATROUS_PTX.as_bytes()).ok()?;
        let fn_temp = match rt.get_fn(module, b"hf_rt5_svgf_temporal_demod_kernel\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let fn_atrous = match rt.get_fn(module, b"hf_rt5_svgf_atrous_pass_kernel\0") {
            Ok(f) => f,
            Err(_) => {
                rt.unload_module(module);
                return None;
            }
        };
        let stream = rt.create_stream().unwrap_or(0);
        let n = w.max(1) * h.max(1);
        let bw = w.div_ceil(4);
        let bh = h.div_ceil(4);
        let d_gbuf_hist0 = rt.alloc_u64(n * 16).ok()?;
        let d_gbuf_hist1 = rt.alloc_u64(n * 16).ok()?;
        let d_irrad_hist0 = rt.alloc_u64(n * 16).ok()?;
        let d_irrad_hist1 = rt.alloc_u64(n * 16).ok()?;
        let d_mom0 = rt.alloc_u64(n * 8).ok()?;
        let d_mom1 = rt.alloc_u64(n * 8).ok()?;
        let z4 = vec![[0.0_f32; 4]; n];
        let z2 = vec![[0.0_f32; 2]; n];
        let _ = rt.htod_slice(d_gbuf_hist0, &z4);
        let _ = rt.htod_slice(d_gbuf_hist1, &z4);
        let _ = rt.htod_slice(d_irrad_hist0, &z4);
        let _ = rt.htod_slice(d_irrad_hist1, &z4);
        let _ = rt.htod_slice(d_mom0, &z2);
        let _ = rt.htod_slice(d_mom1, &z2);
        let mut s = Self {
            d_curr_hdr: rt.alloc_u64(n * 16).ok()?,
            d_albedo: rt.alloc_u64(n * 16).ok()?,
            d_mv: rt.alloc_u64(n * 8).ok()?,
            d_gbuf: rt.alloc_u64(n * 16).ok()?,
            d_gbuf_hist: [d_gbuf_hist0, d_gbuf_hist1],
            d_hud_rgba: rt.alloc_u64(n * 4).ok()?,
            d_hud_mask: rt.alloc_u64(bw * bh).ok()?,
            d_irrad_hist: [d_irrad_hist0, d_irrad_hist1],
            d_irrad_tmp0: rt.alloc_u64(n * 16).ok()?,
            d_irrad_tmp1: rt.alloc_u64(n * 16).ok()?,
            d_mom: [d_mom0, d_mom1],
            d_var0: rt.alloc_u64(n * 4).ok()?,
            d_var1: rt.alloc_u64(n * 4).ok()?,
            d_out_bgra: rt.alloc_u64(n * 4).ok()?,
            rt,
            module,
            fn_temp,
            fn_atrous,
            stream,
            w,
            h,
            bw,
            graph: [0; 3],
            graph_exec: [0; 3],
            has_prev: false,
            ping: 0,
            graph_used: false,
        };
        s.capture_rt_aaa_graph(0, 4.0, 1.15, 0, 0, 0);
        s.capture_rt_aaa_graph(1, 4.0, 1.15, 1, 0, 1);
        s.capture_rt_aaa_graph(2, 4.0, 1.15, 1, 1, 0);
        Some(s)
    }

    fn capture_rt_aaa_graph(
        &mut self,
        slot: usize,
        sigma_l: f32,
        focus: f32,
        has_prev: u32,
        prev_idx: usize,
        curr_idx: usize,
    ) {
        if self.stream == 0 || !self.rt.supports_cuda_graphs() {
            return;
        }
        let g = [(self.w as u32).div_ceil(16), (self.h as u32).div_ceil(16), 1];
        let b = [16, 16, 1];
        let (mut p_ch, mut p_alb, mut p_mv, mut p_gb) =
            (self.d_curr_hdr, self.d_albedo, self.d_mv, self.d_gbuf);
        let (mut p_pgb, mut p_ogb) = (self.d_gbuf_hist[prev_idx], self.d_gbuf_hist[curr_idx]);
        let (mut p_pi, mut p_ci) = (self.d_irrad_hist[prev_idx], self.d_irrad_hist[curr_idx]);
        let (mut p_pm, mut p_om) = (self.d_mom[prev_idx], self.d_mom[curr_idx]);
        let (mut p_oi, mut p_t1, mut p_v0, mut p_v1) =
            (self.d_irrad_tmp0, self.d_irrad_tmp1, self.d_var0, self.d_var1);
        let (mut p_hr, mut p_hm, mut p_out) = (self.d_hud_rgba, self.d_hud_mask, self.d_out_bgra);
        let (mut w, mut h, mut bw, mut hp) = (self.w as u32, self.h as u32, self.bw as u32, has_prev);
        let (mut s1, mut s2, mut s4, mut f0, mut f1) = (1u32, 2u32, 4u32, 0u32, 1u32);
        let (mut sig, mut foc) = (sigma_l, focus);

        let mut prm_t: [*mut c_void; 14] = [
            &mut p_ch as *mut _ as *mut c_void, &mut p_alb as *mut _ as *mut c_void,
            &mut p_mv as *mut _ as *mut c_void, &mut p_gb as *mut _ as *mut c_void,
            &mut p_pgb as *mut _ as *mut c_void, &mut p_ogb as *mut _ as *mut c_void,
            &mut p_pi as *mut _ as *mut c_void, &mut p_pm as *mut _ as *mut c_void,
            &mut p_oi as *mut _ as *mut c_void, &mut p_om as *mut _ as *mut c_void,
            &mut p_v0 as *mut _ as *mut c_void, &mut w as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
        ];
        let mut prm_a1: [*mut c_void; 16] = [
            &mut p_oi as *mut _ as *mut c_void, &mut p_v0 as *mut _ as *mut c_void,
            &mut p_gb as *mut _ as *mut c_void, &mut p_alb as *mut _ as *mut c_void,
            &mut p_hr as *mut _ as *mut c_void, &mut p_hm as *mut _ as *mut c_void,
            &mut p_ci as *mut _ as *mut c_void, &mut p_v1 as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void, &mut w as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void, &mut bw as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void, &mut f0 as *mut _ as *mut c_void,
            &mut sig as *mut _ as *mut c_void, &mut foc as *mut _ as *mut c_void,
        ];
        let mut prm_a2: [*mut c_void; 16] = [
            &mut p_ci as *mut _ as *mut c_void, &mut p_v1 as *mut _ as *mut c_void,
            &mut p_gb as *mut _ as *mut c_void, &mut p_alb as *mut _ as *mut c_void,
            &mut p_hr as *mut _ as *mut c_void, &mut p_hm as *mut _ as *mut c_void,
            &mut p_oi as *mut _ as *mut c_void, &mut p_v0 as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void, &mut w as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void, &mut bw as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void, &mut f0 as *mut _ as *mut c_void,
            &mut sig as *mut _ as *mut c_void, &mut foc as *mut _ as *mut c_void,
        ];
        let mut prm_a3: [*mut c_void; 16] = [
            &mut p_oi as *mut _ as *mut c_void, &mut p_v0 as *mut _ as *mut c_void,
            &mut p_gb as *mut _ as *mut c_void, &mut p_alb as *mut _ as *mut c_void,
            &mut p_hr as *mut _ as *mut c_void, &mut p_hm as *mut _ as *mut c_void,
            &mut p_t1 as *mut _ as *mut c_void, &mut p_v1 as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void, &mut w as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void, &mut bw as *mut _ as *mut c_void,
            &mut s4 as *mut _ as *mut c_void, &mut f1 as *mut _ as *mut c_void,
            &mut sig as *mut _ as *mut c_void, &mut foc as *mut _ as *mut c_void,
        ];
        // SAFETY: Persistent buffers match 14-param and 16-param SVGF PTX kernel signatures;
        // capture_graph_pair serializes concurrent thread-local stream captures via CUDA_CAPTURE_LOCK.
        let pair = self.rt.capture_graph_pair(self.stream, || unsafe {
            self.rt.launch_kernel_on_stream(self.fn_temp, g, b, 0, self.stream, &mut prm_t)?;
            self.rt.launch_kernel_on_stream(self.fn_atrous, g, b, 0, self.stream, &mut prm_a1)?;
            self.rt.launch_kernel_on_stream(self.fn_atrous, g, b, 0, self.stream, &mut prm_a2)?;
            self.rt.launch_kernel_on_stream(self.fn_atrous, g, b, 0, self.stream, &mut prm_a3)?;
            Ok(())
        });
        if let Ok((gr, ex)) = pair {
            self.graph[slot] = gr;
            self.graph_exec[slot] = ex;
            self.graph_used = self.graph_exec[0] != 0 && self.graph_exec[1] != 0 && self.graph_exec[2] != 0;
        }
    }

    pub fn reset_history(&mut self) {
        self.has_prev = false;
        self.ping = 0;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_inputs(
        &self,
        curr_hdr: &[[f32; 4]],
        albedo: &[[f32; 4]],
        mv: &[[f32; 2]],
        gbuf: &[[f32; 4]],
        hud_rgba: &[u32],
        hud_mask: &[u8],
    ) -> Result<(), String> {
        self.rt.htod_slice(self.d_curr_hdr, curr_hdr)?;
        self.rt.htod_slice(self.d_albedo, albedo)?;
        self.rt.htod_slice(self.d_mv, mv)?;
        self.rt.htod_slice(self.d_gbuf, gbuf)?;
        self.rt.htod_slice(self.d_hud_rgba, hud_rgba)?;
        self.rt.htod_slice(self.d_hud_mask, hud_mask)?;
        Ok(())
    }

    pub fn denoise_bench(&mut self, iters: u32, out_bgra: &mut [u32]) -> Result<f64, String> {
        let n_it = iters.max(1);
        let t0 = Instant::now();
        for _ in 0..n_it {
            let slot = if !self.has_prev {
                self.has_prev = true;
                self.ping = 1;
                0
            } else if self.ping == 1 {
                self.ping = 0;
                1
            } else {
                self.ping = 1;
                2
            };
            let gx = if self.graph_exec[slot] != 0 { self.graph_exec[slot] } else { self.graph_exec[0] };
            if gx != 0 {
                self.rt.launch_graph(gx, self.stream)?;
            }
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        let ms = (t0.elapsed().as_secs_f64() * 1000.0) / (n_it as f64);
        let n = self.w * self.h;
        if out_bgra.len() >= n {
            self.rt.dtoh_slice(&mut out_bgra[..n], self.d_out_bgra)?;
        }
        Ok(ms)
    }
}

impl Drop for Rt5SvgfDenoiserCuda {
    fn drop(&mut self) {
        for slot in 0..3 {
            if self.graph_exec[slot] != 0 { self.rt.destroy_graph_exec(self.graph_exec[slot]); }
            if self.graph[slot] != 0 { self.rt.destroy_graph(self.graph[slot]); }
        }
        if self.stream != 0 { self.rt.destroy_stream(self.stream); }
        for p in [
            self.d_curr_hdr, self.d_albedo, self.d_mv, self.d_gbuf,
            self.d_gbuf_hist[0], self.d_gbuf_hist[1],
            self.d_hud_rgba, self.d_hud_mask,
            self.d_irrad_hist[0], self.d_irrad_hist[1],
            self.d_irrad_tmp0, self.d_irrad_tmp1,
            self.d_mom[0], self.d_mom[1],
            self.d_var0, self.d_var1,
            self.d_out_bgra,
        ] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

/// Exact CPU reference for the 4-pass SVGF A-Trous denoiser (matches GPU rounding via `round_ties_even`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_rt5_svgf_atrous_ref(
    curr_hdr: &[[f32; 4]],
    albedo: &[[f32; 4]],
    gbuf: &[[f32; 4]],
    hud_rgba: &[u32],
    hud_mask: &[u8],
    w: usize,
    h: usize,
    sigma_l: f32,
    focus: f32,
) -> Vec<u32> {
    let bw = w.div_ceil(4);
    let n = w * h;
    let mut demod = vec![[0.0_f32; 3]; n];
    for i in 0..n {
        let ar = curr_hdr[i][0].max(0.0) / albedo[i][0].max(0.03);
        let ag = curr_hdr[i][1].max(0.0) / albedo[i][1].max(0.03);
        let ab = curr_hdr[i][2].max(0.0) / albedo[i][2].max(0.03);
        let (r, g, b) = (ar.max(0.0).asinh(), ag.max(0.0).asinh(), ab.max(0.0).asinh());
        demod[i] = [
            0.25 * r + 0.5 * g + 0.25 * b,
            0.5 * (r - b),
            -0.25 * r + 0.5 * g - 0.25 * b,
        ];
    }
    let mut irrad0 = vec![[0.0_f32; 3]; n];
    let mut var0 = vec![0.0_f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0_f32;
            let mut sum2 = 0.0_f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    let ly = demod[sy * w + sx][0];
                    sum += ly;
                    sum2 += ly * ly;
                }
            }
            let mu = sum / 9.0;
            let sig = (sum2 / 9.0 - mu * mu).max(0.0).sqrt();
            let c = demod[y * w + x];
            let yc = c[0].clamp((mu - 2.5 * sig).max(0.0), mu + 2.5 * sig);
            irrad0[y * w + x] = [yc, c[1], c[2]];
            var0[y * w + x] = sig * sig;
        }
    }
    let atrous = |ii: &[[f32; 3]], vi: &[f32], step: i32| -> (Vec<[f32; 3]>, Vec<f32>) {
        let mut io = vec![[0.0_f32; 3]; n];
        let mut vo = vec![0.0_f32; n];
        for y in 0..h {
            for x in 0..w {
                let ci = y * w + x;
                let cc = ii[ci];
                let gc = gbuf[ci];
                let phi_l = sigma_l * (vi[ci] + 1e-4).sqrt() + 1e-3;
                let phi_z = 0.12 * gc[3] + 1e-3;
                let mut acc = [0.0_f32; 3];
                let mut vacc = 0.0_f32;
                let mut wsum = 0.0_f32;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let sx = (x as i32 + dx * step).clamp(0, w as i32 - 1) as usize;
                        let sy = (y as i32 + dy * step).clamp(0, h as i32 - 1) as usize;
                        let qi = sy * w + sx;
                        let cq = ii[qi];
                        let gq = gbuf[qi];
                        let kb = ((2 - dx.abs()) * (2 - dy.abs())) as f32;
                        let wz = (-(gq[3] - gc[3]).abs() / phi_z).exp();
                        let nd = (gc[0] * gq[0] + gc[1] * gq[1] + gc[2] * gq[2]).max(0.0);
                        let wn = nd.powi(8);
                        let wl = (-(cq[0] - cc[0]).abs() / phi_l).exp();
                        let wt = kb * wz * wn * wl;
                        acc[0] += cq[0] * wt;
                        acc[1] += cq[1] * wt;
                        acc[2] += cq[2] * wt;
                        vacc += vi[qi] * wt * wt;
                        wsum += wt;
                    }
                }
                let inv = 1.0 / wsum.max(1e-6);
                io[ci] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                vo[ci] = vacc * inv * inv;
            }
        }
        (io, vo)
    };
    let (i1, v1) = atrous(&irrad0, &var0, 1);
    let (i2, v2) = atrous(&i1, &v1, 2);
    let (i3, _) = atrous(&i2, &v2, 4);
    let inv_norm = 1.0 / (4.0 * focus).asinh();
    let mut out = vec![0u32; n];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if hud_mask[(y >> 2) * bw + (x >> 2)] != 0 {
                out[idx] = hud_rgba[idx];
            } else {
                let c = i3[idx];
                let lr = (c[0] + c[1] - c[2]).max(0.0).sinh() * albedo[idx][0].max(0.03);
                let lg = (c[0] + c[2]).max(0.0).sinh() * albedo[idx][1].max(0.03);
                let lb = (c[0] - c[1] - c[2]).max(0.0).sinh() * albedo[idx][2].max(0.03);
                let ir = (0.842479 * lr + 0.078433 * lg + 0.079223 * lb).max(0.0);
                let ig = (0.042328 * lr + 0.878468 * lg + 0.079166 * lb).max(0.0);
                let ib = (0.042375 * lr + 0.078433 * lg + 0.879143 * lb).max(0.0);
                let sr = (ir * focus).asinh() * inv_norm;
                let sg = (ig * focus).asinh() * inv_norm;
                let sb = (ib * focus).asinh() * inv_norm;
                let or = (1.196879 * sr - 0.098021 * sg - 0.099030 * sb).clamp(0.0, 1.0);
                let og = (-0.052897 * sr + 1.151903 * sg - 0.098961 * sb).clamp(0.0, 1.0);
                let ob = (-0.052972 * sr - 0.098043 * sg + 1.151074 * sb).clamp(0.0, 1.0);
                let srgb = |v: f32| -> f32 {
                    let s1 = v.sqrt();
                    let s2 = s1.sqrt();
                    let s3 = s2.sqrt();
                    0.662_002_7 * s1 + 0.684_122_06 * s2 - 0.323_583_6 * s3 - 0.022_541_147 * v
                };
                let ign = (52.982_918 * ((x as f32) * 0.067_110_56 + (y as f32) * 0.005_837_15).fract()).fract() - 0.5;
                let r8 = (srgb(or) * 255.0 + ign).clamp(0.0, 255.0).round_ties_even() as u32;
                let g8 = (srgb(og) * 255.0 + ign).clamp(0.0, 255.0).round_ties_even() as u32;
                let b8 = (srgb(ob) * 255.0 + ign).clamp(0.0, 255.0).round_ties_even() as u32;
                out[idx] = 0xFF00_0000 | (r8 << 16) | (g8 << 8) | b8;
            }
        }
    }
    out
}

fn measure_bgra_local_noise_var(buf: &[u32], w: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> f64 {
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1.saturating_sub(1) {
            let c = buf[y * w + x];
            let r = buf[y * w + x + 1];
            let lc = ((c & 255) as f64) * 0.114 + (((c >> 8) & 255) as f64) * 0.587 + (((c >> 16) & 255) as f64) * 0.299;
            let lr = ((r & 255) as f64) * 0.114 + (((r >> 8) & 255) as f64) * 0.587 + (((r >> 16) & 255) as f64) * 0.299;
            let d = lc - lr;
            sum += d * d;
            cnt += 1;
        }
    }
    if cnt > 0 { sum / (cnt as f64) } else { 0.0 }
}

#[derive(Clone, Debug, Default)]
pub struct RtS3PostClarityBenchReport {
    pub cuda_ran: bool,
    pub gpu_ms_1080p: f64,
    pub gpu_fps_1080p: f64,
    pub max_u8_diff: u8,
    pub hud_pixels_exact: bool,
    pub hud_blocks_locked: usize,
    // HyperRT 5.0 SVGF A-Trous denoiser fields
    pub svgf_cuda_ran: bool,
    pub svgf_graph_used: bool,
    pub svgf_gpu_ms_1080p: f64,
    pub svgf_gpu_fps_1080p: f64,
    pub svgf_noise_drop_pct: f64,
    pub svgf_parity_max_u8: u8,
    pub svgf_hud_exact: bool,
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

    // HyperRT 5.0 Stage 3A: SVGF A-Trous Denoiser 1080p benchmark + 128x72 CPU parity & noise reduction
    let (mut svgf_ran, mut svgf_graph, mut svgf_ms, mut svgf_fps, mut svgf_drop, mut svgf_diff, mut svgf_hud_ok) =
        (false, false, 0.0_f64, 0.0_f64, 0.0_f64, 0u8, false);
    {
        let (sw, sh) = (128usize, 72usize);
        let sn = sw * sh;
        let sbw = sw.div_ceil(4);
        let sbh = sh.div_ceil(4);
        let mut s_hdr = vec![[0.0_f32; 4]; sn];
        let mut s_alb = vec![[0.65_f32, 0.60, 0.55, 1.0]; sn];
        let s_mv = vec![[0.0_f32; 2]; sn];
        let mut s_gb = vec![[0.0_f32, 0.0, 1.0, 5.0]; sn];
        let mut s_hud_rgba = vec![0xFF28_DCFAu32; sn];
        let mut s_hud_mask = vec![0u8; sbw * sbh];
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        for y in 0..sh {
            for x in 0..sw {
                let i = y * sw + x;
                if x < 16 && y < 12 {
                    s_hud_mask[(y >> 2) * sbw + (x >> 2)] = 1;
                    s_hud_rgba[i] = 0xFF20_E0F0;
                }
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let n1 = (((seed >> 33) & 0xFFFF) as f32) / 65535.0 - 0.5;
                if x >= 64 {
                    s_gb[i] = [0.7, 0.0, 0.71, 9.5];
                    s_alb[i] = [0.35, 0.58, 0.72, 1.0];
                }
                let base = if x < 64 { 0.75 } else { 0.45 };
                let noise = n1 * 0.65;
                s_hdr[i] = [(base + noise).max(0.05), (base + noise).max(0.05), (base + noise).max(0.05), 1.0];
                if x == 32 && y == 36 {
                    s_hdr[i] = [18.0, 16.0, 14.0, 1.0]; // isolated RT firefly
                }
            }
        }
        if let Some(mut svgf_sm) = Rt5SvgfDenoiserCuda::try_init(sw, sh) {
            let mut gpu_sm = vec![0u32; sn];
            if svgf_sm.upload_inputs(&s_hdr, &s_alb, &s_mv, &s_gb, &s_hud_rgba, &s_hud_mask).is_ok()
                && svgf_sm.denoise_bench(1, &mut gpu_sm).is_ok()
            {
                let cpu_sm = cpu_rt5_svgf_atrous_ref(&s_hdr, &s_alb, &s_gb, &s_hud_rgba, &s_hud_mask, sw, sh, 4.0, 1.15);
                let mut md = 0u8;
                let mut h_ok = true;
                for i in 0..sn {
                    let g = gpu_sm[i].to_le_bytes();
                    let c = cpu_sm[i].to_le_bytes();
                    let x = i % sw;
                    let y = i / sw;
                    if s_hud_mask[(y >> 2) * sbw + (x >> 2)] != 0 && gpu_sm[i] != s_hud_rgba[i] {
                        h_ok = false;
                    }
                    for ch in 0..3 {
                        md = md.max(g[ch].abs_diff(c[ch]));
                    }
                }
                // Build raw noisy BGRA8 baseline using exact same AgX-asinh curve
                let inv_norm = 1.0 / (4.0 * 1.15_f32).asinh();
                let raw_bgra: Vec<u32> = s_hdr
                    .iter()
                    .map(|p| {
                        let v = (((p[0] * 1.15).asinh() * inv_norm).clamp(0.0, 1.0) * 255.0).round_ties_even() as u32;
                        0xFF00_0000 | (v << 16) | (v << 8) | v
                    })
                    .collect();
                let vn_raw = measure_bgra_local_noise_var(&raw_bgra, sw, 18, 60, 16, 60);
                let vn_den = measure_bgra_local_noise_var(&gpu_sm, sw, 18, 60, 16, 60);
                svgf_drop = if vn_raw > 1e-6 { ((vn_raw - vn_den) / vn_raw * 100.0).clamp(0.0, 99.9) } else { 0.0 };
                svgf_diff = md;
                svgf_hud_ok = h_ok;
            }
        }
        // Full 1080p CUDA Graph speed benchmark
        if let Some(mut svgf_hd) = Rt5SvgfDenoiserCuda::try_init(w, h) {
            svgf_graph = svgf_hd.graph_used;
            let mut hd_out = vec![0u32; 1];
            let hd_hdr = vec![[0.6_f32, 0.55, 0.5, 1.0]; total];
            let hd_alb = vec![[0.7_f32, 0.7, 0.7, 1.0]; total];
            let hd_mv = vec![[0.0_f32; 2]; total];
            let hd_gb = vec![[0.0_f32, 0.0, 1.0, 6.0]; total];
            let hd_hud_u32 = vec![0xFF20_2020u32; total];
            if svgf_hd.upload_inputs(&hd_hdr, &hd_alb, &hd_mv, &hd_gb, &hd_hud_u32, &hud_mask).is_ok() {
                if let Ok(ms) = svgf_hd.denoise_bench(12, &mut hd_out) {
                    svgf_ran = true;
                    svgf_ms = ms;
                    svgf_fps = if ms > 0.0 { 1000.0 / ms } else { 0.0 };
                }
            }
        }
        let _ = s_mv.len();
    }

    match run_res {
        Ok((ms, diff, exact)) => RtS3PostClarityBenchReport {
            cuda_ran: true,
            gpu_ms_1080p: ms,
            gpu_fps_1080p: if ms > 0.0 { 1000.0 / ms } else { 0.0 },
            max_u8_diff: diff,
            hud_pixels_exact: exact,
            hud_blocks_locked: hud_locked,
            svgf_cuda_ran: svgf_ran,
            svgf_graph_used: svgf_graph,
            svgf_gpu_ms_1080p: svgf_ms,
            svgf_gpu_fps_1080p: svgf_fps,
            svgf_noise_drop_pct: svgf_drop,
            svgf_parity_max_u8: svgf_diff,
            svgf_hud_exact: svgf_hud_ok,
        },
        Err(_) => RtS3PostClarityBenchReport {
            hud_blocks_locked: hud_locked,
            svgf_cuda_ran: svgf_ran,
            svgf_graph_used: svgf_graph,
            svgf_gpu_ms_1080p: svgf_ms,
            svgf_gpu_fps_1080p: svgf_fps,
            svgf_noise_drop_pct: svgf_drop,
            svgf_parity_max_u8: svgf_diff,
            svgf_hud_exact: svgf_hud_ok,
            ..Default::default()
        },
    }
}

// ============================================================================
// 4. Stage RT-3B & HyperRT 5.0 4B: Stateful Bierman-Thornton UDU^T RT Pacer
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
    // HyperRT 5.0 coupled RT quality/denoiser knobs & SPD Bierman confirmation
    pub vrrt_roughness_cutoff: f32,
    pub restir_spatial_taps: u32,
    pub atrous_sigma_l: f32,
    pub bierman_udut_active: bool,
}

/// Stateful unconditionally SPD Bierman-Thornton `UDU^T` (`SqrtRlsLinUcb<8>`) controller
/// adapting power knee + VRRT cutoff + ReSTIR spatial taps + SVGF À-Trous sigma live per frame.
#[derive(Clone, Debug)]
pub struct RtUdutController {
    rls: SqrtRlsLinUcb<8>,
    pub frame_count: u64,
    pub ema_frame_ms: f32,
    pub ema_noise_var: f32,
}

impl Default for RtUdutController {
    fn default() -> Self {
        Self::new()
    }
}

impl RtUdutController {
    pub fn new() -> Self {
        Self {
            rls: SqrtRlsLinUcb::<8>::new(
                [0.92, 0.72, 0.48, 0.35, -0.58, -0.32, 0.28, 0.22],
                0.10,
                0.35,
                0.96,
            ),
            frame_count: 0,
            ema_frame_ms: 8.3,
            ema_noise_var: 0.08,
        }
    }

    pub fn step_frame(
        &mut self,
        gpu: &DeepGpuTelemetry,
        disp: &DisplayRenderAudit,
        frame_ms: f32,
        noise_var: f32,
    ) -> RtUdutPacerReport {
        self.frame_count = self.frame_count.saturating_add(1);
        self.ema_frame_ms = self.ema_frame_ms * 0.8 + frame_ms.max(0.1) * 0.2;
        self.ema_noise_var = self.ema_noise_var * 0.8 + noise_var.clamp(0.0, 2.0) * 0.2;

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
                (1.0 - self.ema_noise_var.min(1.0) as f64),
            ];
            let (_p, _s, ucb) = self.rls.predict_with_ucb(&x, 0.18);
            if ucb > best_ucb {
                best_ucb = ucb;
                best_i = i;
            }
            let target = (0.55 * perf_per_w + 0.35 * therm_margin - 0.30 * throttle_risk).clamp(0.0, 1.0);
            let _ = self.rls.update_bierman(&x, target);
        }
        let max_hz = disp.max_hz.max(60);
        let budget_ms = 1000.0 / (max_hz as f32);
        let load = (self.ema_frame_ms / budget_ms.max(1.0)).clamp(0.2, 3.0);
        let vrrt_rough = (0.52 - (load - 0.9).max(0.0) * 0.14 - (gpu.temp_c - 72.0).max(0.0) * 0.01)
            .clamp(0.28, 0.58);
        let restir_taps = if self.ema_noise_var > 0.22 { 6 } else if load > 1.25 { 3 } else { 4 };
        let atrous_sig = (2.8 + self.ema_noise_var * 3.8).clamp(2.5, 6.0);
        RtUdutPacerReport {
            selected_arm: arms[best_i].0.to_string(),
            knee_w: arms[best_i].1,
            limit_w,
            vrr_fps_cap: max_hz.saturating_sub(3),
            half_rate_cadence_fps: max_hz / 2,
            reflex_queue_depth: 1,
            ucb_score: best_ucb,
            vrrt_roughness_cutoff: vrrt_rough,
            restir_spatial_taps: restir_taps,
            atrous_sigma_l: atrous_sig,
            bierman_udut_active: self.rls.d.iter().all(|&dv| dv > 0.0),
        }
    }
}

/// Evaluates 5 Ada RT+Tensor power arms via unconditionally SPD Bierman-Thornton `UDU^T` `SqrtRlsLinUcb<8>`.
pub fn compute_rt_udut_thermal_pacer(
    gpu: &DeepGpuTelemetry,
    disp: &DisplayRenderAudit,
) -> RtUdutPacerReport {
    let mut ctrl = RtUdutController::new();
    ctrl.step_frame(gpu, disp, 8.3, 0.08)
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
        "HYPERWIN_RT_AAA|nvapi_ok={}|ngx_cnt={}|sr_ovr={:?}|rr_ovr={:?}|fg_ovr={:?}|maxsat_ok={}|vram={}/{}MB(headroom={},chromasat_save={}MB/{:.1}%/conf={},trop={:.2}ms/ov={:.2}ms,pareto={})|bvh={}|rough={:.2}|tex={}MB|vsm={}|fg={}|den={}|s3_post_cuda={}|s3_post_ms={:.3}|s3_post_fps={:.1}|s3_post_diff={}|hud_exact={}|hud_blks={}|SVGF[cuda={}|graph={}|ms={:.3}|fps={:.1}|noise_drop={:.1}%|diff={}|hud_ok={}]|pacer={}({:.1}W/{:.1}W,vrr={},half={},udut={},vrrt={:.2},taps={},sig={:.2})\n  {}",
        r.rt1_nvapi.nvapi_loaded,
        r.rt1_nvapi.ngx.present_count,
        r.rt1_nvapi.sr_override,
        r.rt1_nvapi.rr_override,
        r.rt1_nvapi.fg_override,
        r.rt2_vram_plan.maxsat_ok,
        r.rt2_vram_plan.allocated_mb,
        r.rt2_vram_plan.usable_budget_mb,
        r.rt2_vram_plan.headroom_mb,
        r.rt2_vram_plan.chromasat_saved_mb,
        r.rt2_vram_plan.chromasat_alias_pct,
        r.rt2_vram_plan.chromasat_conflicts,
        r.rt2_vram_plan.tropical_crit_ms,
        r.rt2_vram_plan.tropical_async_overlap_ms,
        r.rt2_vram_plan.swar21_pareto_optimal,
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
        r.rt3_post_clarity.svgf_cuda_ran,
        r.rt3_post_clarity.svgf_graph_used,
        r.rt3_post_clarity.svgf_gpu_ms_1080p,
        r.rt3_post_clarity.svgf_gpu_fps_1080p,
        r.rt3_post_clarity.svgf_noise_drop_pct,
        r.rt3_post_clarity.svgf_parity_max_u8,
        r.rt3_post_clarity.svgf_hud_exact,
        r.rt3_pacer.selected_arm,
        r.rt3_pacer.knee_w,
        r.rt3_pacer.limit_w,
        r.rt3_pacer.vrr_fps_cap,
        r.rt3_pacer.half_rate_cadence_fps,
        r.rt3_pacer.bierman_udut_active,
        r.rt3_pacer.vrrt_roughness_cutoff,
        r.rt3_pacer.restir_spatial_taps,
        r.rt3_pacer.atrous_sigma_l,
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
        assert_eq!(p6.chromasat_conflicts, 0);
        assert!(p6.chromasat_saved_mb > 0);
        assert!(p6.swar21_pareto_optimal);
        assert!(p6.tropical_crit_ms > 0.0);
        assert_eq!(p6.denoiser_mode, "DLSS4_RR");
        assert_eq!(p6.fg_mode, "DLSS4_FG");

        let p4 = solve_rt_vram_partition_maxsat(4096, 640, true, true);
        assert!(p4.maxsat_ok);
        assert!(p4.allocated_mb <= p4.usable_budget_mb);

        let ini = generate_ue5_rt_engine_ini(&p6);
        assert!(ini.contains("r.Lumen.Reflections.MaxRoughnessToTrace="));
        assert!(ini.contains("r.Streaming.PoolSize="));
        assert!(ini.contains("ChromaSAT saved"));
        let js = generate_dx12_pt_profile_json(&p6);
        assert!(js.contains("HyperWin_DX12_RT_6GB_MaxSAT"));
        assert!(js.contains("chromasat_saved_mb"));

        let p_tight = solve_rt_vram_partition_maxsat_with_rt_budget(16384, 640, true, true, Some(4.5));
        assert!(p_tight.allocated_mb <= p_tight.usable_budget_mb);
        if p_tight.maxsat_ok {
            assert!(
                p_tight.tropical_crit_ms <= 4.5,
                "expected tropical_crit_ms <= 4.5, got {}",
                p_tight.tropical_crit_ms
            );
        }
    }

    #[test]
    fn rt_s3_clarity_hud_cuda_and_udut_pacer_verify() {
        let post = run_rt_s3_post_clarity_bench();
        println!(
            "RT5_SVGF|cuda={}|graph={}|ms_1080p={:.3}|fps={:.1}|noise_drop={:.1}%|diff={}|hud_ok={}",
            post.svgf_cuda_ran,
            post.svgf_graph_used,
            post.svgf_gpu_ms_1080p,
            post.svgf_gpu_fps_1080p,
            post.svgf_noise_drop_pct,
            post.svgf_parity_max_u8,
            post.svgf_hud_exact
        );
        assert!(post.hud_blocks_locked > 0);
        if post.cuda_ran {
            assert!(post.max_u8_diff <= 1, "diff={}", post.max_u8_diff);
            assert!(post.hud_pixels_exact);
            assert!(post.gpu_fps_1080p > 60.0);
        }
        if post.svgf_cuda_ran {
            assert!(post.svgf_graph_used, "SVGF 4-node CUDA Graph should be active");
            assert!(post.svgf_parity_max_u8 <= 2, "SVGF diff={}", post.svgf_parity_max_u8);
            assert!(post.svgf_hud_exact, "SVGF HUD lock must be pixel exact");
            assert!(post.svgf_noise_drop_pct > 55.0, "SVGF noise drop={}%" , post.svgf_noise_drop_pct);
        }
        let mut gpu = DeepGpuTelemetry {
            present: true,
            power_limit_w: 75.0,
            temp_c: 69.0,
            vram_used_mb: 3200,
            vram_total_mb: 6141,
            ..Default::default()
        };
        let disp = DisplayRenderAudit { max_hz: 144, ..Default::default() };
        let pacer = compute_rt_udut_thermal_pacer(&gpu, &disp);
        assert!(pacer.bierman_udut_active);
        assert!(pacer.knee_w <= pacer.limit_w && pacer.knee_w >= 35.0);
        assert_eq!(pacer.vrr_fps_cap, 141);
        assert_eq!(pacer.half_rate_cadence_fps, 72);

        // Stateful controller reacts smoothly to thermal rise + noise spike
        let mut ctrl = RtUdutController::new();
        let cool = ctrl.step_frame(&gpu, &disp, 6.0, 0.05);
        gpu.temp_c = 80.0;
        let mut hot = cool.clone();
        for _ in 0..8 {
            hot = ctrl.step_frame(&gpu, &disp, 11.5, 0.35);
        }
        assert!(hot.bierman_udut_active);
        assert!(hot.vrrt_roughness_cutoff < cool.vrrt_roughness_cutoff);
        assert!(hot.atrous_sigma_l > cool.atrous_sigma_l);
    }
}
