//! Unified 5-Tier Adaptive AI Router & Fingerprint Cache for `sc_top_runs` + `deep_calc`.
//!
//! Acyclic DAG leaf module (`fan_out = 3`: `deep_alpha_evolve_tools`, `deep_hw`, `deep_io`;
//! zero external crates, zero unchecked unwrap calls, zero cycles):
//! - Tier 0 (`CacheHit`): Workspace-fingerprint-keyed ring cache (`DEEP_CALC_AI_CACHE.txt`, <= 4 KB).
//! - Tier 1 (`NeuralLocal`): Zero-cost deterministic + neural-guided `sc_top_runs` planner/fallback.
//! - Tier 2 (`RwkvFast`): `rwkv7:3b` linear-RNN fast pass for classification, telemetry distillation, and hints.
//! - Tier 3 (`CoopRwkvQwen3`): Co-resident `rwkv7:3b -> qwen2.5-coder:3b` pipeline for interactive & batch ops.
//! - Tier 4 (`CoopRwkvQwen7`): Idle/AC heavy `rwkv7:3b -> qwen2.5-coder:7b` synthesis when RAM >= 4.8 GB.

use std::path::Path;
use std::time::Instant;

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use crate::deep_alpha_evolve_tools::{
    effort_label_to_float, extract_tagged_batch_ops, is_inkling_model_name, is_rwkv_model_name,
    parse_json_ops_and_rationale, probe_desktop_ai, query_desktop_ai_opt,
    query_desktop_ai_structured, query_rwkv_assist_brief_hw, run_sc_top_runs_batch,
    sanitize_sc_batch_ops, unload_ollama_model, DesktopAiStatus, ScBatchExecResult,
    SC_PLAN_JSON_SCHEMA,
};
pub use crate::deep_inkling_cpu_opt;
use crate::deep_lm_fleet_opt::{
    drain_inkling_wave_b, enqueue_inkling_wave_task, lookup_verified_rlvr_ops,
    record_rlvr_trajectory, should_run_inkling_wave_b,
};
use crate::deep_rwkv7_cuda_graph::{
    has_registered_rwkv7_native_hook, release_registered_rwkv7_gpu_slab,
    try_invoke_registered_rwkv7_native,
};
use stackc::deep_hw::{probe_hardware, HardwareProfile};
use stackc::deep_io::{
    compute_workspace_fingerprint, now_secs, read_text_lossy, sanitize_field, write_atomic_str,
};
pub use stackc::deep_neuro_math::{
    global_opt_propose_track_candidates, global_opt_record_track_outcome, hf_glome_geodesic_sim,
    hf_glome_s3_lift_4x, hf_smooth_route_score, should_escalate_to_llm, Poly4SnakePriorTable,
};
pub use crate::deep_rag::{
    format_neural_notes_block, format_rag_context_block, map_focus_to_rag_domain,
    pack_context_for_inkling_baltrit64, record_neural_note,
};

pub const AI_CACHE_FILE: &str = "DEEP_CALC_AI_CACHE.txt";
pub const AI_CACHE_MAX_BYTES: usize = 4096;
const AI_CACHE_MAX_ENTRIES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiRouteTier {
    CacheHit,
    NeuralLocal,
    RwkvFast,
    CoopRwkvQwen3,
    CoopRwkvQwen7,
    CoopGpuCuda3,
    CoopGpuCuda7,
    CoopInklingLooped,
    RwkvSoloCoder,
}

impl AiRouteTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CacheHit => "CACHE_HIT",
            Self::NeuralLocal => "NEURAL_LOCAL",
            Self::RwkvFast => "RWKV_FAST",
            Self::CoopRwkvQwen3 => "COOP_RWKV_QWEN3",
            Self::CoopRwkvQwen7 => "COOP_RWKV_QWEN7",
            Self::CoopGpuCuda3 => "COOP_GPU_CUDA_3B",
            Self::CoopGpuCuda7 => "COOP_GPU_CUDA_7B",
            Self::CoopInklingLooped => "COOP_INKLING_LOOPED",
            Self::RwkvSoloCoder => "RWKV_SOLO_CODER",
        }
    }
}

#[derive(Clone, Debug)]
pub struct AiRouteDecision {
    pub tier: AiRouteTier,
    pub tier_label: String,
    pub primary_model: String,
    pub assist_model: Option<String>,
    pub num_threads: usize,
    pub num_gpu: i32,
    pub num_batch: usize,
    pub num_ctx: usize,
    pub gpu_offload: bool,
    pub gpu_summary: String,
    pub keep_alive_assist: String,
    pub keep_alive_primary: String,
    pub ram_avail_mb: u64,
    pub vram_free_mb: u64,
    pub co_resident_3b: bool,
    pub on_ac_power: bool,
    pub loop_depth: u8,
    pub reasoning_effort: String,
    pub intuition_domain: String,
    pub intuition_score: f32,
    pub reason: String,
}

/// Computes Inkling-style looped-layer depth (`1..=3`) and controllable reasoning effort
/// (`minimal`, `low`, `medium`, `high`) from task priority, complexity tier, AC power, and thermals.
pub fn compute_reasoning_effort(
    priority: u8,
    complexity_tier: i8,
    interactive: bool,
    on_ac: bool,
    hot: bool,
) -> (u8, &'static str) {
    if hot || !on_ac || complexity_tier < 0 {
        (1, "minimal")
    } else if priority >= 9 || complexity_tier > 0 {
        (3, "high")
    } else if interactive {
        (2, "low")
    } else {
        (2, "medium")
    }
}

#[derive(Clone, Debug)]
pub struct CodeIntuitionSignal {
    pub domain: &'static str,
    pub confidence: f32,
    pub complexity_tier: i8,
    pub recommended_op: &'static str,
    pub trit_sig: BalTrit64,
}

#[derive(Clone, Debug, Default)]
pub struct AiCacheEntry {
    pub ws_fp: String,
    pub kind: String,
    pub hash: String,
    pub ts: u64,
    pub tier: String,
    pub payload: String,
    pub trit_sig: BalTrit64,
}

#[derive(Clone, Debug, Default)]
pub struct AiCacheState {
    pub hits: usize,
    pub misses: usize,
    pub rwkv_calls: usize,
    pub qwen3_calls: usize,
    pub qwen7_calls: usize,
    pub valid_ops: usize,
    pub rejected_ops: usize,
    pub avg_rwkv_ms: f64,
    pub avg_qwen_ms: f64,
    pub entries: Vec<AiCacheEntry>,
}

#[derive(Clone, Debug)]
pub struct AiBatchPlanResult {
    pub goal: String,
    pub tier_label: String,
    pub cached: bool,
    pub ops: Vec<String>,
    pub rejected_ops: Vec<String>,
    pub rwkv_brief: String,
    pub rationale: String,
    pub rwkv_ms: f64,
    pub qwen_ms: f64,
    pub num_threads: usize,
}

#[derive(Clone, Debug)]
pub struct AiWorkflowRunResult {
    pub plan: AiBatchPlanResult,
    pub batch_res: ScBatchExecResult,
    pub diagnosis: String,
    pub total_ms: f64,
}

#[derive(Clone, Debug)]
pub struct AiAskResult {
    pub question: String,
    pub tier_label: String,
    pub cached: bool,
    pub rwkv_brief: String,
    pub answer: String,
    pub rwkv_ms: f64,
    pub qwen_ms: f64,
}

/// Classifies `text` against `stackC` codebase prototypes using `BalTrit64` POPCNT cosine
/// and estimates complexity (`-1`=routine/fast, `0`=standard, `+1`=deep synthesis/kernel design).
pub fn code_intuition_classify(text: &str) -> CodeIntuitionSignal {
    const PROTOTYPES: [(&str, &str, &str); 10] = [
        (
            "engine",
            "Y:ecstatica(models_profile)",
            "ecstatica render tspline hf_tspline_simd4 ecstatica_tspline_pass cull_tspline_bounds_4wide shader ray sdf tile tail latency fps",
        ),
        (
            "hyperfocal",
            "Y:hftspline(dyn)",
            "hyperfocal glome hf_4d_glome_lift_f32 conic optics curvature foveal manifold multifocal lorentz poincare bridge",
        ),
        (
            "particulate",
            "Y:hfpart(oracle)",
            "particulate hfpart hair fur strand fluid curl divergence velocity field hfdyn vortex",
        ),
        (
            "solver",
            "Z:preset=rand150",
            "solver sat hypersat cdcl lbd vsids color3 chromatix poly4 snake altbt swar baltrit64 unsat",
        ),
        (
            "compiler",
            "Q:all",
            "compiler optimizer verifier vm codegen wgsl parser lowering ast regalloc stackc bytecode",
        ),
        (
            "arch",
            "U:arch(scan)",
            "architecture monolith loc fan_out cycle coupling deduplication helper module refactor facade audit",
        ),
        (
            "bug_hunt",
            "U:deep(bug_hunt)",
            "bug unwrap expect panic safety race leak overflow bound check clippy warning error crash",
        ),
        (
            "sae",
            "A:audit(all)",
            "sae sai bundle manifest sha256 digest sync_audit lib updater compress delta patch",
        ),
        (
            "alpha_evolve",
            "U:evolve(status)",
            "alphaevolve evolve qwen rwkv rwkv7 lm4 coworker harness sota research pipe prune chore",
        ),
        (
            "hf_vision",
            "Y:hfvision(audit)",
            "vision foveal retinotopic asinh ssim seam glome s3 dual pole saliency visual oracle hfvision snake token",
        ),
    ];

    let sig = baltrit64_text_signature(text);
    let low = text.to_ascii_lowercase();
    let mut best_dom = "alpha_evolve";
    let mut best_op = "U:arch(status)";
    let mut best_score = 0.0_f32;
    if sig.active_count() > 0 {
        for &(dom, op, proto) in &PROTOTYPES {
            let psig = baltrit64_text_signature(proto);
            let mut score = sig.cosine_f32(psig);
            if low.contains(dom) {
                score += 0.22;
            }
            if score > best_score {
                best_score = score;
                best_dom = dom;
                best_op = op;
            }
        }
    }

    let deep_hits = [
        "optimize", "optimise", "architect", "kernel", "avx2", "simd", "synthesize",
        "refactor", "consolidat", "proof", "design", "pipeline", "hybrid", "benchmark",
    ]
    .iter()
    .filter(|k| low.contains(**k))
    .count();
    let routine_hits = ["status", "check", "list", "show", "hello", "summary", "hi"]
        .iter()
        .filter(|k| low.contains(**k))
        .count();

    let complexity_tier = if deep_hits >= 2 || text.len() > 260 {
        1
    } else if routine_hits > 0 && deep_hits == 0 && text.len() < 120 {
        -1
    } else {
        0
    };

    CodeIntuitionSignal {
        domain: best_dom,
        confidence: best_score.clamp(0.0, 1.0),
        complexity_tier,
        recommended_op: best_op,
        trit_sig: sig,
    }
}

/// Estimates `(weights_mb, kv_per_2k_mb, total_layers)` for local Inkling 2 Mini / Qwen / RWKV models.
pub fn estimate_model_vram_mb(model: &str) -> (u64, u64, u32) {
    let low = model.to_ascii_lowercase();
    if is_inkling_model_name(&low) {
        // Inkling 2 Mini: 24 physical layers looped 3x; calibrated to Unsloth GGUF quant sizes.
        if low.contains("iq1") || low.contains("1bit") || low.contains("-cpu") {
            (7400, 72, 24)
        } else if low.contains("iq2") || low.contains("q2") || low.contains("2bit") || low.contains("1.65") {
            (8500, 80, 24)
        } else if low.contains("iq3") || low.contains("q3") {
            (13800, 280, 24)
        } else if low.contains("iq4") || low.contains("q4") {
            (17800, 384, 24)
        } else {
            (19800, 448, 24)
        }
    } else if low.contains("14b") {
        (8900, 480, 48)
    } else if low.contains("7b") || low.contains("8b") {
        (4650, 320, 28)
    } else if is_rwkv_model_name(&low) {
        // Linear-RNN constant state needs minimal KV/state buffer in VRAM.
        if low.contains("bt2r") || low.contains("bt7m") {
            (1670, 32, 32)
        } else {
            (1950, 96, 32)
        }
    } else if low.contains("1.5b") || low.contains("1b") {
        (1150, 140, 28)
    } else {
        (2050, 220, 36)
    }
}

fn resident_vram_for_model(ai: &DesktopAiStatus, model: &str) -> u64 {
    let target = model.trim();
    if target.is_empty() {
        return 0;
    }
    ai.loaded_vram_models
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(target) || n.starts_with(target))
        .map(|(_, mb)| *mb)
        .unwrap_or(0)
}

/// Computes exact `(num_gpu, num_batch, num_ctx, keep_alive, fits_full_gpu)` for `model`
/// given live NVIDIA free VRAM, resident `/api/ps` VRAM, 16 GB system RAM headroom, and GPU thermals.
pub fn compute_ollama_vram_ram_budget(
    model: &str,
    hw: &HardwareProfile,
    resident_vram_mb: u64,
    interactive: bool,
) -> (i32, usize, usize, String, bool) {
    let (weights_mb, kv_mb, total_layers) = estimate_model_vram_mb(model);
    let rwkv = is_rwkv_model_name(model);
    let is_heavy = weights_mb >= 4000;
    let hot = hw.gpu.nvidia_temp_c >= 86;
    let raw_free = if hw.gpu.nvidia_vram_free_mb > 0 {
        hw.gpu.nvidia_vram_free_mb
    } else if hw.gpu.nvidia_vram_total_mb > 0 {
        hw.gpu.nvidia_vram_total_mb.saturating_sub(420)
    } else {
        0
    };
    let usable_vram = raw_free.saturating_add(resident_vram_mb).saturating_sub(360);

    if hw.gpu.cuda_ready && usable_vram >= weights_mb + kv_mb {
        let batch = if hot {
            256
        } else if is_heavy && !hw.on_ac_power {
            256
        } else {
            512
        };
        let ctx = if rwkv {
            8192
        } else if interactive {
            2048
        } else {
            2048
        };
        let ka = if hot {
            "1m"
        } else if is_heavy {
            "30s"
        } else if rwkv {
            "10m"
        } else {
            "3m"
        };
        return (99, batch, ctx, ka.to_string(), true);
    }

    if hw.gpu.cuda_ready && usable_vram >= 1400 {
        let vram_for_weights = usable_vram.saturating_sub(kv_mb + 120);
        let max_gpu_layers = (vram_for_weights.saturating_mul(total_layers as u64) / weights_mb.max(1))
            .clamp(4, total_layers as u64);
        let spilled_mb = weights_mb.saturating_mul(total_layers as u64 - max_gpu_layers)
            / (total_layers as u64).max(1);
        let ram_budget_ok = hw.ram_avail_mb >= spilled_mb.saturating_add(1400);
        let (layers, batch, ctx) = if ram_budget_ok {
            (max_gpu_layers as i32, 256, 1536)
        } else {
            // Keep max GPU layers offloaded when system RAM is tight; tighten batch/ctx instead.
            (max_gpu_layers as i32, 128, 1024)
        };
        let ka = if is_heavy || hot { "45s" } else { "90s" };
        return (layers, batch, ctx, ka.to_string(), false);
    }

    let ctx = if rwkv { 8192 } else if interactive { 2048 } else { 1536 };
    let ka = if is_heavy { "30s" } else if rwkv { "10m" } else { "90s" };
    (0, 128, ctx, ka.to_string(), false)
}

/// Builds an `RwkvFast` route decision using live hardware VRAM/RAM budgets.
fn build_rwkv_fast_route(
    rwkv: &str,
    assist_self: bool,
    hw: &HardwareProfile,
    cuda_active: bool,
    reclaimable: u64,
    interactive: bool,
    num_threads: usize,
    raw_free_vram: u64,
    gpu_summary: &str,
    loop_depth: u8,
    reasoning_effort: &str,
    reason: String,
) -> AiRouteDecision {
    let (ngpu, nbatch, nctx, ka, full_gpu) = if cuda_active {
        compute_ollama_vram_ram_budget(rwkv, hw, reclaimable, interactive)
    } else {
        (0, 128, 8192, "90s".to_string(), false)
    };
    AiRouteDecision {
        tier: AiRouteTier::RwkvFast,
        tier_label: AiRouteTier::RwkvFast.as_str().to_string(),
        primary_model: rwkv.to_string(),
        assist_model: if assist_self { Some(rwkv.to_string()) } else { None },
        num_threads,
        num_gpu: ngpu,
        num_batch: nbatch,
        num_ctx: nctx,
        gpu_offload: cuda_active && ngpu > 0,
        gpu_summary: gpu_summary.to_string(),
        keep_alive_assist: if assist_self { ka.clone() } else { "0".to_string() },
        keep_alive_primary: ka,
        ram_avail_mb: hw.ram_avail_mb,
        vram_free_mb: raw_free_vram,
        co_resident_3b: cuda_active && full_gpu,
        on_ac_power: hw.on_ac_power,
        loop_depth,
        reasoning_effort: reasoning_effort.to_string(),
        intuition_domain: "alpha_evolve".to_string(),
        intuition_score: 0.0,
        reason,
    }
}

/// Attempts hybrid RTX 4050 + MoE mmap placement for Inkling 2 Mini while guarding 16 GB RAM.
fn try_select_inkling_route(
    ai: &DesktopAiStatus,
    hw: &HardwareProfile,
    cuda_active: bool,
    interactive: bool,
    num_threads: usize,
    p_cap: usize,
    raw_free_vram: u64,
    gpu_summary: &str,
    loop_depth: u8,
    reasoning_effort: &str,
    reclaim_all: u64,
    res_ink: u64,
) -> Option<AiRouteDecision> {
    let ink = ai.inkling_model.as_ref()?;
    let prefer_cpu_model = ink.to_ascii_lowercase().contains("-cpu");
    let (weights_mb, _kv_mb, total_layers) = estimate_model_vram_mb(ink);
    let (ngpu, nbatch, nctx, ka_p, full_gpu) = if cuda_active && !prefer_cpu_model {
        compute_ollama_vram_ram_budget(ink, hw, reclaim_all, interactive)
    } else {
        let cb = deep_inkling_cpu_opt::plan_inkling_cpu_budget(hw, interactive, reasoning_effort);
        (0, cb.num_batch, cb.num_ctx, cb.keep_alive, false)
    };
    let cpu_bud = deep_inkling_cpu_opt::plan_inkling_cpu_budget(hw, interactive, reasoning_effort);
    let spilled_mb = if full_gpu {
        0
    } else {
        weights_mb.saturating_mul((total_layers as u64).saturating_sub(ngpu.max(0) as u64))
            / (total_layers as u64).max(1)
    };
    let moe_ram_need = (spilled_mb * 75) / 100 + 900;
    let ram_floor = if weights_mb <= 7600 { 3200 } else { 3600 };
    let fits_hybrid = !prefer_cpu_model
        && (full_gpu
            || (cuda_active && ngpu >= 4 && hw.ram_avail_mb >= moe_ram_need.max(ram_floor)));
    let cpu_only = prefer_cpu_model || ((!cuda_active || ngpu == 0) && weights_mb <= 8500);
    if !fits_hybrid && !(cpu_only && cpu_bud.fits) {
        return None;
    }
    let eff_ngpu = if cpu_only { 0 } else { ngpu };
    let eff_threads = if full_gpu { num_threads } else if cpu_only { cpu_bud.num_threads } else { p_cap.min(4) };
    let eff_batch = if cpu_only { cpu_bud.num_batch } else { nbatch };
    let eff_ctx = if cpu_only { cpu_bud.num_ctx } else { nctx };
    let eff_ka_p = if cpu_only { cpu_bud.keep_alive } else { ka_p };
    let eff_ka_a = if cpu_only { "10m".to_string() } else { "0".to_string() };
    Some(AiRouteDecision {
        tier: AiRouteTier::CoopInklingLooped,
        tier_label: AiRouteTier::CoopInklingLooped.as_str().to_string(),
        primary_model: ink.clone(),
        assist_model: if res_ink > 0 { None } else { ai.rwkv_model.clone() },
        num_threads: eff_threads,
        num_gpu: eff_ngpu,
        num_batch: eff_batch,
        num_ctx: eff_ctx,
        gpu_offload: !cpu_only && cuda_active && eff_ngpu > 0,
        gpu_summary: gpu_summary.to_string(),
        keep_alive_assist: eff_ka_a,
        keep_alive_primary: eff_ka_p,
        ram_avail_mb: hw.ram_avail_mb,
        vram_free_mb: raw_free_vram,
        co_resident_3b: cpu_only,
        on_ac_power: hw.on_ac_power,
        loop_depth,
        reasoning_effort: reasoning_effort.to_string(),
        intuition_domain: "alpha_evolve".to_string(),
        intuition_score: 0.0,
        reason: if full_gpu {
            "inkling2_mini_full_vram_looped_moe".to_string()
        } else if cpu_only {
            cpu_bud.reason
        } else {
            format!("inkling2_mini_hybrid_moe_layers_{}_spill_{}mb", ngpu, spilled_mb)
        },
    })
}

/// Legacy CUDA/CPU Qwen fallback path preserved for systems where Qwen models are installed.
fn select_legacy_cuda_or_cpu_route(
    ai: &DesktopAiStatus,
    hw: &HardwareProfile,
    cuda_active: bool,
    priority: u8,
    interactive: bool,
    num_threads: usize,
    p_cap: usize,
    raw_free_vram: u64,
    gpu_summary: &str,
    loop_depth: u8,
    reasoning_effort: &str,
    res_rwkv: u64,
    res_q3: u64,
    res_q7: u64,
) -> AiRouteDecision {
    if cuda_active {
        let co_resident_3b = (raw_free_vram + res_rwkv + res_q3 + res_q7) >= 4200 && hw.gpu.nvidia_temp_c < 86;
        let eff_free_for_7b = raw_free_vram + res_rwkv + res_q3 + res_q7;
        if priority >= 9 && !interactive && hw.on_ac_power && eff_free_for_7b >= 2400 {
            let reclaim_7b = res_q7.saturating_add(res_rwkv).saturating_add(res_q3);
            let (ngpu, nbatch, nctx, ka_p, full_gpu) = compute_ollama_vram_ram_budget(
                &ai.heavy_model,
                hw,
                reclaim_7b,
                false,
            );
            if full_gpu || hw.ram_avail_mb >= 3600 {
                let eff_threads = if full_gpu { num_threads } else { p_cap.min(4) };
                return AiRouteDecision {
                    tier: AiRouteTier::CoopGpuCuda7,
                    tier_label: AiRouteTier::CoopGpuCuda7.as_str().to_string(),
                    primary_model: ai.heavy_model.clone(),
                    assist_model: ai.rwkv_model.clone(),
                    num_threads: eff_threads,
                    num_gpu: ngpu,
                    num_batch: nbatch,
                    num_ctx: nctx,
                    gpu_offload: true,
                    gpu_summary: gpu_summary.to_string(),
                    keep_alive_assist: "0".to_string(),
                    keep_alive_primary: ka_p,
                    ram_avail_mb: hw.ram_avail_mb,
                    vram_free_mb: raw_free_vram,
                    co_resident_3b: false,
                    on_ac_power: hw.on_ac_power,
                    loop_depth,
                    reasoning_effort: reasoning_effort.to_string(),
                    intuition_domain: "alpha_evolve".to_string(),
                    intuition_score: 0.0,
                    reason: if full_gpu {
                        "rtx_cuda_vram_6gb_heavy_7b_offload".to_string()
                    } else {
                        format!(
                            "rtx_cuda_hybrid_7b_layers_{}_free_{}mb",
                            ngpu, raw_free_vram
                        )
                    },
                };
            }
        }
        let reclaim_3b = res_q3.saturating_add(res_q7);
        let (ngpu, nbatch, nctx, ka_p, _) =
            compute_ollama_vram_ram_budget(&ai.fast_model, hw, reclaim_3b, interactive);
        let downshifted_7b = priority >= 9 && !interactive && hw.on_ac_power;
        return AiRouteDecision {
            tier: AiRouteTier::CoopGpuCuda3,
            tier_label: AiRouteTier::CoopGpuCuda3.as_str().to_string(),
            primary_model: ai.fast_model.clone(),
            assist_model: ai.rwkv_model.clone(),
            num_threads,
            num_gpu: ngpu,
            num_batch: nbatch,
            num_ctx: nctx,
            gpu_offload: ngpu > 0,
            gpu_summary: gpu_summary.to_string(),
            keep_alive_assist: if co_resident_3b {
                "3m".to_string()
            } else {
                "30s".to_string()
            },
            keep_alive_primary: ka_p,
            ram_avail_mb: hw.ram_avail_mb,
            vram_free_mb: raw_free_vram,
            co_resident_3b,
            on_ac_power: hw.on_ac_power,
            loop_depth,
            reasoning_effort: reasoning_effort.to_string(),
            intuition_domain: "alpha_evolve".to_string(),
            intuition_score: 0.0,
            reason: if downshifted_7b {
                format!(
                    "rtx_cuda_3b_guard(vram_free={}mb,ram={}mb)",
                    raw_free_vram, hw.ram_avail_mb
                )
            } else if co_resident_3b {
                "rtx_cuda_coresident_3b_vram".to_string()
            } else {
                "rtx_cuda_3b_tight_vram".to_string()
            },
        };
    }

    if priority >= 9 && !interactive && hw.on_ac_power && hw.ram_avail_mb >= 4800 {
        return AiRouteDecision {
            tier: AiRouteTier::CoopRwkvQwen7,
            tier_label: AiRouteTier::CoopRwkvQwen7.as_str().to_string(),
            primary_model: ai.heavy_model.clone(),
            assist_model: ai.rwkv_model.clone(),
            num_threads,
            num_gpu: 0,
            num_batch: 128,
            num_ctx: 1536,
            gpu_offload: false,
            gpu_summary: gpu_summary.to_string(),
            keep_alive_assist: "0".to_string(),
            keep_alive_primary: "90s".to_string(),
            ram_avail_mb: hw.ram_avail_mb,
            vram_free_mb: raw_free_vram,
            co_resident_3b: false,
            on_ac_power: hw.on_ac_power,
            loop_depth,
            reasoning_effort: reasoning_effort.to_string(),
            intuition_domain: "alpha_evolve".to_string(),
            intuition_score: 0.0,
            reason: "high_prio_idle_ac_ram_ok_for_7b".to_string(),
        };
    }

    let reason = if priority >= 9 && !interactive && hw.ram_avail_mb < 4800 {
        format!("coresident_3b_guard(avail_mb={}<4800)", hw.ram_avail_mb)
    } else if interactive {
        "interactive_low_latency_pcore_coresident".to_string()
    } else {
        "balanced_pcore_coresident_coop".to_string()
    };

    AiRouteDecision {
        tier: AiRouteTier::CoopRwkvQwen3,
        tier_label: AiRouteTier::CoopRwkvQwen3.as_str().to_string(),
        primary_model: ai.fast_model.clone(),
        assist_model: ai.rwkv_model.clone(),
        num_threads,
        num_gpu: 0,
        num_batch: 128,
        num_ctx: 2048,
        gpu_offload: false,
        gpu_summary: gpu_summary.to_string(),
        keep_alive_assist: "3m".to_string(),
        keep_alive_primary: "3m".to_string(),
        ram_avail_mb: hw.ram_avail_mb,
        vram_free_mb: raw_free_vram,
        co_resident_3b: false,
        on_ac_power: hw.on_ac_power,
        loop_depth,
        reasoning_effort: reasoning_effort.to_string(),
        intuition_domain: "alpha_evolve".to_string(),
        intuition_score: 0.0,
        reason,
    }
}

/// Pure hardware- and workload-aware adaptive GPU/CUDA + VRAM + RAM + P-core AI router decision.
pub fn select_ai_route_from_hw(
    ai: &DesktopAiStatus,
    hw: &HardwareProfile,
    task_kind: &str,
    priority: u8,
    interactive: bool,
) -> AiRouteDecision {
    let cuda_active = hw.gpu.cuda_ready && hw.gpu.nvidia_vram_total_mb >= 5500;
    let p_cap = hw.p_core_threads.max(4).min(8);
    let raw_free_vram = if hw.gpu.nvidia_vram_free_mb > 0 {
        hw.gpu.nvidia_vram_free_mb
    } else if hw.gpu.nvidia_vram_total_mb > 0 {
        hw.gpu.nvidia_vram_total_mb.saturating_sub(420)
    } else {
        0
    };
    let num_threads = if cuda_active {
        4
    } else if interactive || hw.cpu_busy_pct > 40.0 {
        4
    } else if hw.on_ac_power {
        p_cap
    } else {
        hw.p_core_threads.clamp(2, 4)
    };
    let gpu_summary = if hw.gpu.nvidia_detected {
        format!(
            "{}({},{:.1}GB)",
            hw.gpu.nvidia_name,
            hw.gpu.nvidia_state,
            (hw.gpu.nvidia_vram_total_mb as f64) / 1024.0
        )
    } else if !hw.gpu.igpu_name.is_empty() {
        format!("{}(iGPU)", hw.gpu.igpu_name)
    } else {
        "cpu_only".to_string()
    };

    let (loop_depth, effort_s) =
        compute_reasoning_effort(priority, 0, interactive, hw.on_ac_power, hw.gpu.nvidia_temp_c >= 86);
    let reasoning_effort = effort_s.to_string();

    let low_ram_oom_guard = !cuda_active && hw.ram_avail_mb < 2200;
    if !ai.reachable || hw.paused_low_battery || low_ram_oom_guard {
        return AiRouteDecision {
            tier: AiRouteTier::NeuralLocal,
            tier_label: AiRouteTier::NeuralLocal.as_str().to_string(),
            primary_model: "NEURAL_LOCAL".to_string(),
            assist_model: None,
            num_threads,
            num_gpu: 0,
            num_batch: 128,
            num_ctx: 1024,
            gpu_offload: false,
            gpu_summary,
            keep_alive_assist: "0".to_string(),
            keep_alive_primary: "0".to_string(),
            ram_avail_mb: hw.ram_avail_mb,
            vram_free_mb: raw_free_vram,
            co_resident_3b: false,
            on_ac_power: hw.on_ac_power,
            loop_depth: 1,
            reasoning_effort: "minimal".to_string(),
            intuition_domain: "alpha_evolve".to_string(),
            intuition_score: 0.0,
            reason: if !ai.reachable {
                "ollama_offline".to_string()
            } else if hw.paused_low_battery {
                "low_battery_paused".to_string()
            } else {
                format!("ram_oom_guard(avail_mb={}<2200)", hw.ram_avail_mb)
            },
        };
    }

    let res_rwkv = ai
        .rwkv_model
        .as_deref()
        .map(|m| resident_vram_for_model(ai, m))
        .unwrap_or(0);
    let res_q3 = resident_vram_for_model(ai, &ai.fast_model);
    let res_q7 = resident_vram_for_model(ai, &ai.heavy_model);
    let res_ink = ai
        .inkling_model
        .as_deref()
        .map(|m| resident_vram_for_model(ai, m))
        .unwrap_or(0);

    let kind_l = task_kind.to_ascii_lowercase();
    if matches!(kind_l.as_str(), "classify" | "distill" | "gate" | "brief") {
        if let Some(ref rwkv) = ai.rwkv_model {
            let reason = if cuda_active {
                "cuda_fast_linear_rnn".to_string()
            } else {
                "fast_linear_rnn_gate_or_distill".to_string()
            };
            return build_rwkv_fast_route(
                rwkv,
                true,
                hw,
                cuda_active,
                res_rwkv.saturating_add(res_q7),
                interactive,
                num_threads,
                raw_free_vram,
                &gpu_summary,
                1,
                "minimal",
                reason,
            );
        }
    }

    if (priority >= 7 || (ai.rwkv_model.is_none() && is_inkling_model_name(&ai.fast_model)))
        && hw.on_ac_power
        && !hw.paused_low_battery
    {
        let reclaim_all = res_ink.saturating_add(res_rwkv).saturating_add(res_q3).saturating_add(res_q7);
        if let Some(dec) = try_select_inkling_route(
            ai,
            hw,
            cuda_active,
            interactive,
            num_threads,
            p_cap,
            raw_free_vram,
            &gpu_summary,
            loop_depth,
            &reasoning_effort,
            reclaim_all,
            res_ink,
        ) {
            return dec;
        }
    }

    if is_rwkv_model_name(&ai.fast_model)
        && (is_inkling_model_name(&ai.heavy_model) || is_rwkv_model_name(&ai.heavy_model))
    {
        if let Some(ref rwkv) = ai.rwkv_model {
            return build_rwkv_fast_route(
                rwkv,
                false,
                hw,
                cuda_active,
                res_rwkv.saturating_add(res_ink),
                interactive,
                num_threads,
                raw_free_vram,
                &gpu_summary,
                loop_depth,
                &reasoning_effort,
                "qwen_free_rwkv3b_fallback".to_string(),
            );
        }
    }

    select_legacy_cuda_or_cpu_route(
        ai,
        hw,
        cuda_active,
        priority,
        interactive,
        num_threads,
        p_cap,
        raw_free_vram,
        &gpu_summary,
        loop_depth,
        &reasoning_effort,
        res_rwkv,
        res_q3,
        res_q7,
    )
}

/// Probes current CPU/RAM/AC/NVIDIA state and selects the optimal AI tier.
pub fn select_ai_route(
    ai: &DesktopAiStatus,
    task_kind: &str,
    priority: u8,
    interactive: bool,
) -> AiRouteDecision {
    let hw = probe_hardware(75, 45);
    select_ai_route_from_hw(ai, &hw, task_kind, priority, interactive)
}

/// Reads `(solo_mode, ready_to_delete_inkling)` from the blind takeover readiness ledger.
pub fn read_takeover_solo_flag(ws: &Path) -> (bool, bool) {
    let p = ws.join("target").join("deep_lm_vault").join("inkling_takeover_readiness.txt");
    let Some(txt) = read_text_lossy(&p) else { return (false, false); };
    let mut solo = false;
    let mut ready = false;
    for line in txt.lines() {
        if let Some(rest) = line.trim().strip_prefix("DCITR1|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    if k == "solo_mode" { solo = v == "true" || v == "1"; }
                    if k == "ready" { ready = v == "true" || v == "1"; }
                }
            }
        }
    }
    (solo, ready)
}

/// Workspace-aware router honoring Shadow Solo Dry-Run mode (RWKV-7 + LM4 without loading Inkling).
pub fn select_ai_route_for_workspace(
    ws: &Path,
    ai: &DesktopAiStatus,
    hw: &HardwareProfile,
    task_kind: &str,
    priority: u8,
    interactive: bool,
) -> AiRouteDecision {
    let (solo, ready) = read_takeover_solo_flag(ws);
    if (solo || (ready && ai.inkling_model.is_none()))
        && (ai.rwkv_model.is_some() || has_registered_rwkv7_native_hook())
    {
        let rwkv_lbl = ai.rwkv_model.as_deref().unwrap_or("rwkv7:3b-bt6");
        let mut dec = build_rwkv_fast_route(
            rwkv_lbl,
            false,
            hw,
            hw.gpu.cuda_ready,
            0,
            interactive,
            hw.p_core_threads.max(2),
            hw.gpu.nvidia_vram_free_mb,
            &hw.gpu.nvidia_name,
            1,
            "solo_coder",
            if solo { "shadow_solo_mode_rwkv_lm4".into() } else { "takeover_ready_rwkv_solo".into() },
        );
        dec.tier = AiRouteTier::RwkvSoloCoder;
        dec.tier_label = AiRouteTier::RwkvSoloCoder.as_str().to_string();
        return dec;
    }
    select_ai_route_from_hw(ai, hw, task_kind, priority, interactive)
}

fn apply_baltrit64_inkling_tuning(
    dec: &mut AiRouteDecision,
    intui: &CodeIntuitionSignal,
    res_ink_mb: u64,
) {
    if dec.tier != AiRouteTier::CoopInklingLooped {
        return;
    }
    if res_ink_mb == 0 {
        dec.num_ctx = match intui.complexity_tier {
            t if t < 0 => dec.num_ctx.min(1024),
            0 => dec.num_ctx.min(1536),
            _ => dec.num_ctx,
        };
    }
    match intui.complexity_tier {
        t if t < 0 => {
            dec.loop_depth = 1;
            dec.reasoning_effort = "low".to_string();
        }
        0 => {
            dec.loop_depth = dec.loop_depth.clamp(1, 2);
            if dec.reasoning_effort == "high" {
                dec.reasoning_effort = "medium".to_string();
            }
        }
        _ => {
            if dec.on_ac_power {
                dec.loop_depth = 3;
                dec.reasoning_effort = "high".to_string();
            }
        }
    }
}

/// Hardware-injected `BalTrit64` codebase-intuition-guided route selector (supports unit testing
/// cold vs warm Inkling 2 Mini KV budgets without probing host peripherals).
pub fn select_ai_route_for_text_from_hw(
    ai: &DesktopAiStatus,
    hw: &HardwareProfile,
    task_kind: &str,
    text: &str,
    base_priority: u8,
    interactive: bool,
) -> AiRouteDecision {
    let intui = code_intuition_classify(text);
    let eff_kind = if intui.complexity_tier < 0 && interactive && ai.rwkv_model.is_some() {
        "brief"
    } else {
        task_kind
    };
    let eff_prio = match intui.complexity_tier {
        1 => base_priority.saturating_add(1).min(10),
        -1 if ai.rwkv_model.is_some() || base_priority < 7 => base_priority.min(6),
        _ => base_priority,
    };
    let mut dec = select_ai_route_from_hw(ai, hw, eff_kind, eff_prio, interactive);
    let (depth, effort) =
        compute_reasoning_effort(eff_prio, intui.complexity_tier, interactive, dec.on_ac_power, false);
    dec.loop_depth = depth;
    dec.reasoning_effort = effort.to_string();
    dec.intuition_domain = intui.domain.to_string();
    dec.intuition_score = intui.confidence;
    let res_ink = resident_vram_for_model(ai, &dec.primary_model);
    apply_baltrit64_inkling_tuning(&mut dec, &intui, res_ink);
    dec
}

/// `BalTrit64` codebase-intuition-guided route selector: promotes deep technical prompts
/// (`complexity_tier == +1`), tunes cold Inkling 2 Mini KV budgets, or routes lightweight prompts to RWKV-3B.
pub fn select_ai_route_for_text(
    ai: &DesktopAiStatus,
    task_kind: &str,
    text: &str,
    base_priority: u8,
    interactive: bool,
) -> AiRouteDecision {
    let hw = probe_hardware(75, 45);
    select_ai_route_for_text_from_hw(ai, &hw, task_kind, text, base_priority, interactive)
}

/// Selects optimal interactive chat parameters (`num_gpu`, `num_batch`, `num_ctx`, `keep_alive`)
/// for the dedicated Inkling 2 Mini or RWKV-3B chat tabs.
pub fn select_model_chat_route(
    ai: &DesktopAiStatus,
    is_rwkv: bool,
    focus_text: &str,
) -> AiRouteDecision {
    let (kind, prio) = if is_rwkv { ("brief", 7u8) } else { ("plan", 8u8) };
    let mut dec = select_ai_route_for_text(ai, kind, focus_text, prio, true);
    if is_rwkv {
        if let Some(ref rwkv_m) = ai.rwkv_model {
            dec.primary_model = rwkv_m.clone();
        } else {
            dec.primary_model = ai.fast_model.clone();
        }
        dec.assist_model = None;
        dec.keep_alive_primary = "2m".to_string();
    } else if dec.tier == AiRouteTier::CoopInklingLooped {
        dec.assist_model = None;
        dec.keep_alive_primary = "2m".to_string();
    } else if let Some(ref rwkv_m) = ai.rwkv_model {
        dec.primary_model = rwkv_m.clone();
        dec.assist_model = None;
    } else {
        dec.primary_model = ai.heavy_model.clone();
    }
    dec
}

/// Stage 1+2+5 dual-compute route running CPU-only `inkling-2-mini-cpu` (`num_gpu = 0`, P-cores
/// `0x55`, `0 MB` VRAM) simultaneously alongside RTX 4050 GPU RWKV-7 + `4x256M` LM4.
pub fn select_inkling_cpu_coexec_route(
    ai: &DesktopAiStatus,
    hw: &HardwareProfile,
    focus_text: &str,
    interactive: bool,
) -> Option<AiRouteDecision> {
    if !ai.reachable || ai.inkling_model.is_none() {
        return None;
    }
    let intui = code_intuition_classify(focus_text);
    let (depth, effort) =
        compute_reasoning_effort(8, intui.complexity_tier, interactive, hw.on_ac_power, false);
    let bud = deep_inkling_cpu_opt::plan_inkling_cpu_budget(hw, interactive, effort);
    if !bud.fits {
        return None;
    }
    let fallback = ai.inkling_model.as_deref().unwrap_or("inkling-2-mini:iq1");
    let primary = deep_inkling_cpu_opt::prefer_inkling_cpu_model_name(&ai.installed_models, fallback);
    Some(AiRouteDecision {
        tier: AiRouteTier::CoopInklingLooped,
        tier_label: AiRouteTier::CoopInklingLooped.as_str().to_string(),
        primary_model: primary,
        assist_model: ai.rwkv_model.clone(),
        num_threads: bud.num_threads,
        num_gpu: 0,
        num_batch: bud.num_batch,
        num_ctx: bud.num_ctx,
        gpu_offload: false,
        gpu_summary: "cpu_pcore4_0x55+gpu_rwkv_preserved".to_string(),
        keep_alive_assist: "10m".to_string(),
        keep_alive_primary: bud.keep_alive,
        ram_avail_mb: hw.ram_avail_mb,
        vram_free_mb: hw.gpu.nvidia_vram_free_mb,
        co_resident_3b: true,
        on_ac_power: hw.on_ac_power,
        loop_depth: depth,
        reasoning_effort: effort.to_string(),
        intuition_domain: intui.domain.to_string(),
        intuition_score: intui.confidence,
        reason: bud.reason,
    })
}

/// Explicitly evicts any blocking model from RTX 4050 VRAM (`keep_alive: 0`) before dispatching
/// `route` so 3B (`qwen2.5-coder:3b` + `rwkv7:3b`) never spills to CPU when 7B sits idle in VRAM.
pub fn prepare_vram_for_route(ai: &DesktopAiStatus, route: &AiRouteDecision) {
    if !route.gpu_offload || route.num_gpu <= 0 {
        return;
    }
    // Keep resident BT7M0003 CUDA graph alive when routing RwkvFast natively; evict before Ollama GPU models.
    if !(route.tier == AiRouteTier::RwkvFast && has_registered_rwkv7_native_hook()) {
        let _ = release_registered_rwkv7_gpu_slab();
    }
    match route.tier {
        AiRouteTier::CoopGpuCuda3 | AiRouteTier::RwkvFast => {
            for (name, mb) in &ai.loaded_vram_models {
                if *mb >= 3200 && !name.eq_ignore_ascii_case(&route.primary_model) {
                    let _ = unload_ollama_model(name);
                }
            }
        }
        AiRouteTier::CoopGpuCuda7 | AiRouteTier::CoopInklingLooped => {
            let assist_name = route.assist_model.as_deref().unwrap_or("");
            for (name, mb) in &ai.loaded_vram_models {
                if *mb > 0
                    && !name.eq_ignore_ascii_case(&route.primary_model)
                    && (assist_name.is_empty() || !name.eq_ignore_ascii_case(assist_name))
                {
                    let _ = unload_ollama_model(name);
                }
            }
        }
        _ => {}
    }
}

fn fnv1a_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{:016x}", h)
}

fn encode_cache_payload(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '|' => out.push_str("\\p"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            c => out.push(c),
        }
    }
    out.chars().take(220).collect()
}

fn decode_cache_payload(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('p') => out.push('|'),
                Some('n') => out.push('\n'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn load_ai_cache(ws: &Path) -> AiCacheState {
    let mut st = AiCacheState::default();
    let Some(raw) = read_text_lossy(&ws.join(AI_CACHE_FILE)) else {
        return st;
    };
    for line in raw.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("AICACHE1|") {
            for tok in rest.split('|') {
                if let Some((k, v)) = tok.split_once('=') {
                    match k {
                        "hits" => st.hits = v.parse().unwrap_or(0),
                        "misses" => st.misses = v.parse().unwrap_or(0),
                        "rwkv_n" => st.rwkv_calls = v.parse().unwrap_or(0),
                        "q3_n" => st.qwen3_calls = v.parse().unwrap_or(0),
                        "q7_n" => st.qwen7_calls = v.parse().unwrap_or(0),
                        "v_ops" => st.valid_ops = v.parse().unwrap_or(0),
                        "r_ops" => st.rejected_ops = v.parse().unwrap_or(0),
                        "rwkv_ms" => st.avg_rwkv_ms = v.parse().unwrap_or(0.0),
                        "q_ms" => st.avg_qwen_ms = v.parse().unwrap_or(0.0),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("ENTRY|") {
            let mut e = AiCacheEntry::default();
            let mut tp = 0u64;
            let mut tn = 0u64;
            for tok in rest.split('|') {
                if let Some((k, v)) = tok.split_once('=') {
                    match k {
                        "ws_fp" => e.ws_fp = v.to_string(),
                        "kind" => e.kind = v.to_string(),
                        "hash" => e.hash = v.to_string(),
                        "ts" => e.ts = v.parse().unwrap_or(0),
                        "tier" => e.tier = v.to_string(),
                        "payload" => e.payload = decode_cache_payload(v),
                        "tp" => tp = u64::from_str_radix(v, 16).unwrap_or(0),
                        "tn" => tn = u64::from_str_radix(v, 16).unwrap_or(0),
                        _ => {}
                    }
                }
            }
            e.trit_sig = BalTrit64::new(tp, tn);
            if !e.hash.is_empty() && !e.payload.is_empty() {
                st.entries.push(e);
            }
        }
    }
    st
}

fn render_ai_cache(st: &AiCacheState) -> String {
    let mut lines = Vec::with_capacity(st.entries.len() + 2);
    lines.push(format!(
        "AICACHE1|hits={}|misses={}|rwkv_n={}|q3_n={}|q7_n={}|v_ops={}|r_ops={}|rwkv_ms={:.1}|q_ms={:.1}",
        st.hits,
        st.misses,
        st.rwkv_calls,
        st.qwen3_calls,
        st.qwen7_calls,
        st.valid_ops,
        st.rejected_ops,
        st.avg_rwkv_ms,
        st.avg_qwen_ms
    ));
    for e in &st.entries {
        if e.trit_sig == BalTrit64::ZERO {
            lines.push(format!(
                "ENTRY|ws_fp={}|kind={}|hash={}|ts={}|tier={}|payload={}",
                sanitize_field(&e.ws_fp),
                sanitize_field(&e.kind),
                sanitize_field(&e.hash),
                e.ts,
                sanitize_field(&e.tier),
                encode_cache_payload(&e.payload)
            ));
        } else {
            lines.push(format!(
                "ENTRY|ws_fp={}|kind={}|hash={}|ts={}|tier={}|payload={}|tp={:016x}|tn={:016x}",
                sanitize_field(&e.ws_fp),
                sanitize_field(&e.kind),
                sanitize_field(&e.hash),
                e.ts,
                sanitize_field(&e.tier),
                encode_cache_payload(&e.payload),
                e.trit_sig.pos,
                e.trit_sig.neg
            ));
        }
    }
    lines.join("\n") + "\n"
}

pub fn save_ai_cache(ws: &Path, st: &mut AiCacheState) -> Result<(), String> {
    if st.entries.len() > AI_CACHE_MAX_ENTRIES {
        let drop_n = st.entries.len() - AI_CACHE_MAX_ENTRIES;
        st.entries.drain(0..drop_n);
    }
    let mut text = render_ai_cache(st);
    while !st.entries.is_empty() && text.len() > AI_CACHE_MAX_BYTES {
        st.entries.remove(0);
        text = render_ai_cache(st);
    }
    write_atomic_str(&ws.join(AI_CACHE_FILE), &text)
}

fn cache_lookup(
    st: &AiCacheState,
    ws_fp: &str,
    kind: &str,
    key_hash: &str,
    query_sig: BalTrit64,
) -> Option<String> {
    if let Some(exact) = st
        .entries
        .iter()
        .rev()
        .find(|e| e.ws_fp == ws_fp && e.kind == kind && e.hash == key_hash)
    {
        return Some(exact.payload.clone());
    }
    if query_sig.active_count() < 14 {
        return None;
    }
    let q_act = (query_sig.active_count() as f32) / 64.0;
    let q_bal = ((query_sig.pos.count_ones() as i32 - query_sig.neg.count_ones() as i32) as f32) / 64.0;
    let mut best_score = 0.86_f32;
    let mut best_payload: Option<&str> = None;
    for e in st.entries.iter().rev() {
        if e.ws_fp == ws_fp && e.kind == kind && e.trit_sig.active_count() >= 14 {
            let cos = query_sig.cosine_f32(e.trit_sig);
            let conf = (query_sig.sign_conflict_mask(e.trit_sig).count_ones() as f32) / 64.0;
            let e_act = (e.trit_sig.active_count() as f32) / 64.0;
            let e_bal = ((e.trit_sig.pos.count_ones() as i32 - e.trit_sig.neg.count_ones() as i32) as f32) / 64.0;
            let qs = hf_glome_s3_lift_4x(
                &[
                    [q_act, q_bal, 1.0 - conf],
                    [e_act, e_bal, 1.0 - conf],
                    [0.0; 3],
                    [0.0; 3],
                ],
                0.90,
            );
            let g_sim = hf_glome_geodesic_sim(qs[0], qs[1]);
            let blended = 0.75 * cos + 0.25 * g_sim;
            if (conf == 0.0 || cos >= 0.90) && blended >= best_score {
                best_score = blended;
                best_payload = Some(e.payload.as_str());
            }
        }
    }
    best_payload.map(str::to_string)
}

/// Computes `C^2` Hyper-Focal smooth-min route confidence `(score, should_escalate_to_llm)`
/// blending hardware VRAM/RAM headroom, L1 `Poly4` Snake regime prior, and LinUCB uncertainty `sigma`.
pub fn compute_conformal_route_confidence(
    hw: &HardwareProfile,
    intui: &CodeIntuitionSignal,
    sigma: f64,
) -> (f32, bool) {
    let vram_norm = if hw.gpu.nvidia_vram_total_mb > 0 {
        (hw.gpu.nvidia_vram_free_mb as f32) / (hw.gpu.nvidia_vram_total_mb as f32)
    } else {
        0.55
    };
    let ram_norm = ((hw.ram_avail_mb as f32) / 6144.0).clamp(0.0, 1.0);
    let prior_tbl = Poly4SnakePriorTable::default();
    let sub_band = intui.complexity_tier.clamp(-1, 1).rem_euclid(4) as usize;
    let prior = prior_tbl.get_smoothed(sub_band, ((ram_norm * 3.0).round() as usize).min(3), ((vram_norm * 3.0).round() as usize).min(3), 1);
    let q_blend = (0.70 * (intui.confidence as f32).clamp(0.1, 1.0) + 0.30 * prior).clamp(0.0, 1.0);
    let score = hf_smooth_route_score(q_blend, vram_norm, ram_norm, 1.25);
    let escalate = should_escalate_to_llm(sigma, score as f64, 0.28);
    (score, escalate)
}

fn cache_upsert(
    st: &mut AiCacheState,
    ws_fp: &str,
    kind: &str,
    key_hash: &str,
    tier: &str,
    payload: &str,
    trit_sig: BalTrit64,
) {
    st.entries
        .retain(|e| !(e.kind == kind && e.hash == key_hash));
    st.entries.push(AiCacheEntry {
        ws_fp: ws_fp.to_string(),
        kind: kind.to_string(),
        hash: key_hash.to_string(),
        ts: now_secs(),
        tier: tier.to_string(),
        payload: payload.to_string(),
        trit_sig,
    });
}

fn update_ema(cur: &mut f64, sample_ms: f64) {
    if sample_ms > 0.0 {
        *cur = if *cur <= 0.0 {
            sample_ms
        } else {
            *cur * 0.7 + sample_ms * 0.3
        };
    }
}

fn apply_router_batch_telemetry(
    st: &mut AiCacheState,
    tier: AiRouteTier,
    rwkv_ms: f64,
    qwen_ms: f64,
    valid_ops: usize,
    rejected_ops: usize,
) {
    if rwkv_ms > 0.0 {
        st.rwkv_calls += 1;
        update_ema(&mut st.avg_rwkv_ms, rwkv_ms);
    }
    match tier {
        AiRouteTier::CoopRwkvQwen7 | AiRouteTier::CoopGpuCuda7 | AiRouteTier::CoopInklingLooped => {
            if qwen_ms > 0.0 {
                st.qwen7_calls += 1;
                update_ema(&mut st.avg_qwen_ms, qwen_ms);
            }
        }
        AiRouteTier::CoopRwkvQwen3 | AiRouteTier::CoopGpuCuda3 | AiRouteTier::RwkvFast => {
            if qwen_ms > 0.0 {
                st.qwen3_calls += 1;
                update_ema(&mut st.avg_qwen_ms, qwen_ms);
            }
        }
        _ => {}
    }
    st.valid_ops += valid_ops;
    st.rejected_ops += rejected_ops;
}

/// Records cooperative router/evolve execution statistics into the bounded cache header.
pub fn record_router_batch_telemetry(
    ws: &Path,
    tier: AiRouteTier,
    rwkv_ms: f64,
    qwen_ms: f64,
    valid_ops: usize,
    rejected_ops: usize,
) {
    let mut st = load_ai_cache(ws);
    apply_router_batch_telemetry(&mut st, tier, rwkv_ms, qwen_ms, valid_ops, rejected_ops);
    let _ = save_ai_cache(ws, &mut st);
}

fn first_matching_line(ws: &Path, rel: &str, prefix: &str, max_len: usize) -> String {
    read_text_lossy(&ws.join(rel))
        .and_then(|t| {
            t.lines()
                .map(str::trim)
                .find(|l| l.starts_with(prefix))
                .map(|l| l.chars().take(max_len).collect())
        })
        .unwrap_or_default()
}

/// Builds a compact (`<= 720` chars) `BalTrit64`-ranked multi-subsystem telemetry snapshot
/// directly from `DEEP_CALC_*` workspace artifacts for lean KV-cache Qwen & RWKV grounding.
pub fn build_deep_calc_ai_context(ws: &Path, focus_hint: &str) -> String {
    build_deep_calc_ai_context_with_hw(ws, focus_hint, None)
}

fn build_deep_calc_ai_context_with_hw(
    ws: &Path,
    focus_hint: &str,
    hw_opt: Option<&HardwareProfile>,
) -> String {
    let focus_low = focus_hint.to_ascii_lowercase();
    let focus_sig = baltrit64_text_signature(&focus_low);
    let intui = code_intuition_classify(&focus_low);
    let candidates: [(&str, &str, &str, usize); 7] = [
        ("hyperfocal", "DEEP_CALC_HF_CONIC_RESEARCH.txt", "HFCR1|", 130),
        ("arch", "DEEP_CALC_ARCH_UPGRADES.txt", "DCAU1|", 120),
        ("bug_hunt", "DEEP_CALC_BUG_FIXES.txt", "DCBF1|", 100),
        ("alpha_evolve", "DEEP_CALC_BRAINS_REPORT.txt", "DIR|", 110),
        ("alpha_evolve", "DEEP_CALC_COWORKERS32_REPORT.txt", "DCCW1|", 110),
        ("engine", "DEEP_CALC_KB.txt", "ENGINE|", 110),
        ("solver", "DEEP_CALC_KB.txt", "SOLVER|", 110),
    ];
    let mut ranked: Vec<(f32, String)> = Vec::new();
    for &(dom, file, prefix, max_len) in &candidates {
        let mut line = first_matching_line(ws, file, prefix, max_len);
        if !line.is_empty() {
            if file == "DEEP_CALC_BRAINS_REPORT.txt" {
                line = format!("Brain:{}", line);
            }
            let lsig = baltrit64_text_signature(&line);
            let mut score = if focus_sig.active_count() > 0 && lsig.active_count() > 0 {
                focus_sig.cosine_f32(lsig)
            } else {
                0.0
            };
            if dom == intui.domain {
                score += 0.35;
            }
            ranked.push((score, line));
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut parts: Vec<String> = Vec::new();
    if focus_low.contains("gpu")
        || focus_low.contains("vram")
        || focus_low.contains("ram")
        || focus_low.contains("ollama")
        || focus_low.contains("qwen")
        || focus_low.contains("rwkv")
        || focus_low.contains("route")
    {
        let hw_owned;
        let hw = if let Some(h) = hw_opt {
            h
        } else {
            hw_owned = probe_hardware(75, 45);
            &hw_owned
        };
        parts.push(format!(
            "HW: gpu={} free_vram={}MB/{}MB temp={}C ram={}MB/{}MB",
            hw.gpu.nvidia_name,
            hw.gpu.nvidia_vram_free_mb,
            hw.gpu.nvidia_vram_total_mb,
            hw.gpu.nvidia_temp_c,
            hw.ram_avail_mb,
            hw.ram_total_mb
        ));
    }
    for (_, l) in ranked.into_iter().take(5) {
        parts.push(l);
    }
    if parts.is_empty() {
        parts.push(format!("focus={}|dom={}", focus_hint, intui.domain));
    }
    if !cfg!(test) && focus_hint.trim().len() >= 3 {
        let notes_ctx = format_neural_notes_block(ws, focus_hint, None, 2, 240, false);
        if !notes_ctx.is_empty() {
            parts.push(format!("Notes:\n{}", notes_ctx));
        }
        let rag_ctx = format_rag_context_block(
            ws,
            focus_hint,
            map_focus_to_rag_domain(focus_hint),
            2,
            130,
            290,
        );
        if !rag_ctx.is_empty() {
            parts.push(format!("VaultRAG:\n{}", rag_ctx));
        }
        let snips = crate::deep_net::unified_search_public_knowledge("ai_router", focus_hint, 2);
        if !snips.is_empty() {
            let titles: Vec<String> = snips.into_iter().map(|s| s.title).collect();
            parts.push(format!("Web: {}", titles.join("; ")));
        } else if let Some(cached_brief) = crate::deep_net::read_work_stream_web_brief(ws, focus_hint) {
            parts.push(format!("Web: {}", cached_brief));
        }
    }
    parts.join("\n").chars().take(1080).collect()
}

/// Deterministic keyword-to-`sc_top_runs` fallback planner (always valid, zero hallucinations).
pub fn fallback_ops_for_goal(goal: &str) -> Vec<String> {
    let g = goal.to_ascii_lowercase();
    let mut ops = Vec::new();
    if g.contains("conic") || g.contains("hyperfocal") || g.contains("tspline") || g.contains("spline") {
        ops.push("Y:hftspline(dyn)".to_string());
        ops.push("Y:ecstatica(audit)".to_string());
    }
    if g.contains("ecstatica") || g.contains("render") || g.contains("light") || g.contains("pbr") {
        ops.push("Y:ecstatica(models_profile)".to_string());
        ops.push("Y:light_opt(rough=0.28,curv=0.45,g=0.72,e=1.24,f=1.55)".to_string());
    }
    if g.contains("particulate") || g.contains("fluid") || g.contains("fiber") || g.contains("dyn") {
        ops.push("Y:hfpart(oracle)".to_string());
        ops.push("Y:hfdyn(oracle)".to_string());
    }
    if g.contains("arch") || g.contains("monolith") || g.contains("dup") || g.contains("refactor") {
        ops.push("U:arch(monoliths,top=4)".to_string());
        ops.push("U:arch(dups,top=4)".to_string());
    }
    if g.contains("sae") || g.contains("sai") || g.contains("bundle") {
        ops.push("A:audit(all)".to_string());
    }
    if g.contains("solver") || g.contains("sat") || g.contains("color") || g.contains("graph") {
        ops.push("Z:preset=rand150".to_string());
        ops.push("U:scan(fast)".to_string());
    }
    if ops.is_empty() {
        ops.push("Y:ecstatica(audit)".to_string());
        ops.push("U:arch(status)".to_string());
        ops.push("U:plan(budget=4,focus=all,mode=fast)".to_string());
    }
    let (safe, _) = sanitize_sc_batch_ops(&ops, 4);
    safe
}

/// Static immutable instruction prefix placed first in LLM prompts for KV-cache prefix reuse.
const STATIC_SC_PLAN_PREFIX: &str = "\
Pick 2 to 4 concrete ops ONLY from this list (no angle brackets or pipes):\n\
- Y:ecstatica(audit)\n\
- Y:ecstatica(models_profile)\n\
- Y:hftspline(dyn)\n\
- Y:hfpart(oracle)\n\
- Y:hfdyn(oracle)\n\
- Y:hfsubdiv(oracle)\n\
- Y:light_opt(rough=0.28,curv=0.45,g=0.72,e=1.24,f=1.55)\n\
- U:arch(monoliths,top=4)\n\
- U:arch(dups,top=4)\n\
- U:scan(fast)\n\
- U:sweep(tile)\n\
- A:audit(all)\n\
- Z:preset=rand150\n\
Return strict JSON matching {\"ops\":[...],\"rationale\":\"...\"} (or SC_BATCH / RATIONALE lines).";

fn infer_rlvr_domain_id(goal_low: &str) -> usize {
    if goal_low.contains("lm4") || goal_low.contains("rag") || goal_low.contains("corpus") {
        1
    } else if goal_low.contains("sat") || goal_low.contains("solver") || goal_low.contains("graph") {
        2
    } else if goal_low.contains("ecstatica") || goal_low.contains("dos") {
        3
    } else if goal_low.contains("tspline") || goal_low.contains("hyperfocal") || goal_low.contains("subdiv") {
        4
    } else {
        0
    }
}

/// Plans an allowlisted `sc_top_runs` batch for `goal` using the 5-tier + Tier-0.5 RLVR router.
pub fn plan_sc_top_runs_batch(ws: &Path, goal: &str) -> AiBatchPlanResult {
    plan_sc_top_runs_batch_mode(ws, goal, true)
}

/// Mode-aware batch planner: interactive runs execute immediately; background runs queue Inkling into Wave B.
pub fn plan_sc_top_runs_batch_mode(ws: &Path, goal: &str, interactive: bool) -> AiBatchPlanResult {
    let clean_goal = goal.trim();
    let eff_goal = if clean_goal.is_empty() {
        "audit ecstatica hyperfocal tspline and architecture"
    } else {
        clean_goal
    };
    let ws_fp = compute_workspace_fingerprint(ws);
    let goal_low = eff_goal.to_ascii_lowercase();
    let key_hash = fnv1a_hex(&goal_low);
    let goal_sig = baltrit64_text_signature(&goal_low);
    let mut cache = load_ai_cache(ws);

    if let Some(cached_payload) = cache_lookup(&cache, &ws_fp, "plan", &key_hash, goal_sig) {
        cache.hits += 1;
        let _ = save_ai_cache(ws, &mut cache);
        let raw_ops: Vec<String> = cached_payload
            .split(";;")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let (safe, rej) = sanitize_sc_batch_ops(&raw_ops, 4);
        let ops = if safe.is_empty() {
            fallback_ops_for_goal(eff_goal)
        } else {
            safe
        };
        return AiBatchPlanResult {
            goal: eff_goal.to_string(),
            tier_label: AiRouteTier::CacheHit.as_str().to_string(),
            cached: true,
            ops,
            rejected_ops: rej,
            rwkv_brief: "Tier-0 workspace fingerprint cache hit".to_string(),
            rationale: "Reused verified plan for unchanged workspace state".to_string(),
            rwkv_ms: 0.0,
            qwen_ms: 0.0,
            num_threads: 0,
        };
    }

    if let Some((rlvr_ops, reward)) = lookup_verified_rlvr_ops(ws, eff_goal, goal_sig) {
        let (safe, rej) = sanitize_sc_batch_ops(&rlvr_ops, 4);
        if !safe.is_empty() {
            return AiBatchPlanResult {
                goal: eff_goal.to_string(),
                tier_label: "rlvr_verified".to_string(),
                cached: true,
                ops: safe,
                rejected_ops: rej,
                rwkv_brief: format!("Tier-0.5 RLVR verified trajectory (reward={:.2})", reward),
                rationale: "Reused verified positive RLVR op batch".to_string(),
                rwkv_ms: 0.0,
                qwen_ms: 0.0,
                num_threads: 0,
            };
        }
    }

    cache.misses += 1;

    let ai = probe_desktop_ai();
    let hw = probe_hardware(75, 45);
    let route = select_ai_route_for_text_from_hw(&ai, &hw, "plan", eff_goal, 8, interactive);
    prepare_vram_for_route(&ai, &route);
    let ctx = build_deep_calc_ai_context_with_hw(ws, eff_goal, Some(&hw));

    let mut rwkv_brief = String::new();
    let mut rwkv_ms = 0.0_f64;
    if let Some(ref rwkv_name) = route.assist_model {
        let heavy_follow = matches!(
            route.tier,
            AiRouteTier::CoopRwkvQwen7 | AiRouteTier::CoopGpuCuda7 | AiRouteTier::CoopInklingLooped
        );
        let raw_ctx = format!("Goal: {}\n{}", eff_goal, ctx);
        if let Ok((b, ms)) = query_rwkv_assist_brief_hw(
            &ai,
            "sc_top_runs batch goal distiller",
            &raw_ctx,
            80,
            30,
            heavy_follow,
            route.num_threads,
            route.num_gpu,
            route.num_batch,
            route.num_ctx.min(8192),
        ) {
            rwkv_brief = b;
            rwkv_ms = ms;
        }
        if heavy_follow && resident_vram_for_model(&ai, rwkv_name) > 0 {
            let _ = unload_ollama_model(rwkv_name);
        }
    }

    let mut qwen_ms = 0.0_f64;
    let mut ops = Vec::new();
    let mut rejected_ops = Vec::new();
    let mut rationale = "Deterministic domain op selection".to_string();

    if !matches!(route.tier, AiRouteTier::NeuralLocal | AiRouteTier::RwkvFast) {
        // Verify-first RWKV-7 speculative gate: skip waking Inkling when RWKV brief already
        // yields >= 2 verified ops with 0 rejections on non-interactive runs.
        if route.tier == AiRouteTier::CoopInklingLooped && !interactive && !rwkv_brief.is_empty() {
            let hint_ops = extract_tagged_batch_ops(&rwkv_brief, "SC_HINT");
            let (safe_hint, rej_hint) = sanitize_sc_batch_ops(&hint_ops, 4);
            if safe_hint.len() >= 2 && rej_hint.is_empty() {
                let payload = safe_hint.join(";; ");
                cache_upsert(&mut cache, &ws_fp, "plan", &key_hash, "rwkv_spec_accept", &payload, goal_sig);
                apply_router_batch_telemetry(&mut cache, route.tier, rwkv_ms, 0.0, safe_hint.len(), 0);
                let _ = save_ai_cache(ws, &mut cache);
                return AiBatchPlanResult {
                    goal: eff_goal.to_string(),
                    tier_label: "rwkv_spec_accept".to_string(),
                    cached: false,
                    ops: safe_hint,
                    rejected_ops: Vec::new(),
                    rwkv_brief,
                    rationale: "Accepted verified RWKV-7 speculative draft without waking Inkling".to_string(),
                    rwkv_ms,
                    qwen_ms: 0.0,
                    num_threads: route.num_threads,
                };
            }
        }
        let header = if route.tier == AiRouteTier::CoopInklingLooped {
            let raw_ink = if rwkv_brief.is_empty() {
                format!("Goal: {}\n{}", eff_goal, ctx)
            } else {
                format!("Goal: {}\nRWKV-3B Brief: {}\n{}", eff_goal, rwkv_brief, ctx)
            };
            pack_context_for_inkling_baltrit64(&eff_goal, &raw_ink, 1320).0
        } else {
            format!(
                "Goal: {}\n{}\n{}",
                eff_goal,
                if rwkv_brief.is_empty() {
                    String::new()
                } else {
                    format!("RWKV-3B Brief:\n{}", rwkv_brief)
                },
                ctx
            )
        };
        // Static allowlist & schema prefix sits FIRST so llama.cpp reuses the KV cache across calls.
        let q_prompt = format!("{}\n\n{}", STATIC_SC_PLAN_PREFIX, header);
        let eff_effort = effort_label_to_float(&route.reasoning_effort);
        if route.tier == AiRouteTier::CoopInklingLooped
            && !should_run_inkling_wave_b(ws, interactive, 8)
        {
            let q_len = enqueue_inkling_wave_task(ws, "plan", eff_goal, &q_prompt, 7);
            rationale = format!("Wave-A fast resolve; queued heavy task in Wave-B (len={})", q_len);
        } else {
            if route.tier == AiRouteTier::CoopInklingLooped && !interactive {
                let _ = drain_inkling_wave_b(
                    ws,
                    &ai,
                    route.num_threads,
                    route.num_gpu,
                    route.num_batch,
                    route.num_ctx,
                    2,
                );
            }
            let t_q = Instant::now();
            let primary_timeout = if route.tier == AiRouteTier::CoopInklingLooped { 90 } else { 40 };
            if let Ok(resp) = query_desktop_ai_structured(
                &route.primary_model,
                &q_prompt,
                140,
                primary_timeout,
                &route.keep_alive_primary,
                route.num_threads,
                route.num_gpu,
                route.num_batch,
                route.num_ctx,
                eff_effort,
                Some(SC_PLAN_JSON_SCHEMA),
            ) {
                qwen_ms = t_q.elapsed().as_secs_f64() * 1000.0;
                let (raw, json_rat) = parse_json_ops_and_rationale(&resp);
                let (safe, rej) = sanitize_sc_batch_ops(&raw, 4);
                ops = safe;
                rejected_ops = rej;
                if let Some(r) = json_rat {
                    let clean_r = sanitize_field(&r);
                    if !clean_r.is_empty() {
                        rationale = clean_r.chars().take(160).collect();
                    }
                } else {
                    for l in resp.lines() {
                        if let Some(r) = l.trim().strip_prefix("RATIONALE:") {
                            let clean_r = sanitize_field(r.trim());
                            if !clean_r.is_empty() {
                                rationale = clean_r.chars().take(160).collect();
                            }
                        }
                    }
                }
            }
        }
    }

    if ops.is_empty() {
        let hint_ops = extract_tagged_batch_ops(&rwkv_brief, "SC_HINT");
        let (safe_hint, mut rej_hint) = sanitize_sc_batch_ops(&hint_ops, 3);
        rejected_ops.append(&mut rej_hint);
        ops = if safe_hint.is_empty() {
            fallback_ops_for_goal(eff_goal)
        } else {
            safe_hint
        };
    }

    let payload = ops.join(";; ");
    cache_upsert(&mut cache, &ws_fp, "plan", &key_hash, &route.tier_label, &payload, goal_sig);
    apply_router_batch_telemetry(&mut cache, route.tier, rwkv_ms, qwen_ms, ops.len(), rejected_ops.len());
    let _ = save_ai_cache(ws, &mut cache);

    AiBatchPlanResult {
        goal: eff_goal.to_string(),
        tier_label: route.tier_label,
        cached: false,
        ops,
        rejected_ops,
        rwkv_brief,
        rationale,
        rwkv_ms,
        qwen_ms,
        num_threads: route.num_threads,
    }
}

/// Closed-loop AI workflow: plans `sc_top_runs` batch -> runs `--prune` batch -> diagnoses results.
pub fn run_sc_top_runs_ai_workflow(ws: &Path, goal: &str) -> AiWorkflowRunResult {
    let t0 = Instant::now();
    let plan = plan_sc_top_runs_batch(ws, goal);
    let batch_res = run_sc_top_runs_batch(ws, &plan.ops, true, 15_000);
    let domain_id = infer_rlvr_domain_id(&plan.goal.to_ascii_lowercase());
    let reward_delta = if batch_res.executed && batch_res.err_count == 0 && batch_res.kept_ops > 0 {
        1.0_f32
    } else if batch_res.err_count > 0 {
        -0.5_f32
    } else {
        0.1_f32
    };
    let target_class = if reward_delta > 0.5 { 1 } else { 0 };
    record_rlvr_trajectory(
        ws,
        &plan.goal,
        domain_id,
        target_class,
        &plan.ops,
        &plan.rejected_ops,
        reward_delta,
    );

    let diagnosis = if !batch_res.executed {
        format!("Execution skipped ({})", batch_res.compact_summary)
    } else if batch_res.err_count == 0 && batch_res.kept_ops > 0 {
        format!(
            "Clean execution ({}): {}",
            batch_res.compact_summary,
            batch_res.lines.first().map(String::as_str).unwrap_or("OK")
        )
    } else {
        let ai = probe_desktop_ai();
        let route = select_ai_route(&ai, "classify", 7, true);
        prepare_vram_for_route(&ai, &route);
        let preview = batch_res.lines.join("\n");
        if ai.reachable {
            let prompt = format!(
                "Goal: {}\nBatch Summary: {}\nOutput:\n{}\nSummarize the diagnostic finding in <= 2 concise sentences:",
                plan.goal,
                batch_res.compact_summary,
                preview.chars().take(900).collect::<String>()
            );
            let native = if route.tier == AiRouteTier::RwkvFast {
                try_invoke_registered_rwkv7_native(&prompt, 96, route.num_ctx)
            } else {
                None
            };
            native
                .or_else(|| {
                    query_desktop_ai_opt(
                        &route.primary_model,
                        &prompt,
                        96,
                        25,
                        &route.keep_alive_primary,
                        false,
                        route.num_threads,
                        route.num_gpu,
                        route.num_batch,
                        route.num_ctx,
                    )
                    .ok()
                })
                .unwrap_or_else(|| format!("Probe completed ({})", batch_res.compact_summary))
        } else {
            format!("Offline probe completed ({})", batch_res.compact_summary)
        }
    };

    AiWorkflowRunResult {
        plan,
        batch_res,
        diagnosis: sanitize_field(&diagnosis).chars().take(260).collect(),
        total_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Answers a stackC engineering/architecture question grounded in live workspace state
/// via Tier-0 cache -> RWKV-3B context distillation -> Qwen synthesis.
pub fn ask_sc_top_runs_ai(ws: &Path, question: &str) -> AiAskResult {
    let q = if question.trim().is_empty() {
        "Summarize top optimization priority for ecstatica and stackC architecture."
    } else {
        question.trim()
    };
    let ws_fp = compute_workspace_fingerprint(ws);
    let q_low = q.to_ascii_lowercase();
    let key_hash = fnv1a_hex(&q_low);
    let q_sig = baltrit64_text_signature(&q_low);
    let mut cache = load_ai_cache(ws);

    if let Some(ans) = cache_lookup(&cache, &ws_fp, "ask", &key_hash, q_sig) {
        cache.hits += 1;
        let _ = save_ai_cache(ws, &mut cache);
        return AiAskResult {
            question: q.to_string(),
            tier_label: AiRouteTier::CacheHit.as_str().to_string(),
            cached: true,
            rwkv_brief: "Tier-0 cache hit".to_string(),
            answer: ans,
            rwkv_ms: 0.0,
            qwen_ms: 0.0,
        };
    }

    cache.misses += 1;
    let ai = probe_desktop_ai();
    let hw = probe_hardware(75, 45);
    let route = select_ai_route_for_text_from_hw(&ai, &hw, "ask", q, 8, true);
    prepare_vram_for_route(&ai, &route);
    let ctx = build_deep_calc_ai_context_with_hw(ws, q, Some(&hw));

    let mut rwkv_brief = String::new();
    let mut rwkv_ms = 0.0_f64;
    if route.assist_model.is_some() {
        let heavy_follow = matches!(
            route.tier,
            AiRouteTier::CoopRwkvQwen7 | AiRouteTier::CoopGpuCuda7 | AiRouteTier::CoopInklingLooped
        );
        let raw_ctx = format!("Question: {}\n{}", q, ctx);
        if let Ok((b, ms)) = query_rwkv_assist_brief_hw(
            &ai,
            "stackC technical Q&A distiller",
            &raw_ctx,
            80,
            30,
            heavy_follow,
            route.num_threads,
            route.num_gpu,
            route.num_batch,
            route.num_ctx.min(8192),
        ) {
            rwkv_brief = b;
            rwkv_ms = ms;
        }
    }

    let mut qwen_ms = 0.0_f64;
    let answer = if !matches!(route.tier, AiRouteTier::NeuralLocal | AiRouteTier::RwkvFast) {
        let prompt = if route.tier == AiRouteTier::CoopInklingLooped {
            let raw_ink = if rwkv_brief.is_empty() {
                format!("Question: {}\n{}", q, ctx)
            } else {
                format!("Question: {}\nRWKV-3B Brief: {}\n{}", q, rwkv_brief, ctx)
            };
            let (u_ctx, _, _) = pack_context_for_inkling_baltrit64(q, &raw_ink, 1320);
            format!(
                "Answer concisely in <= 3 sentences using ONLY the stackC telemetry below.\n{}",
                u_ctx
            )
        } else {
            format!(
                "Answer concisely in <= 3 sentences using ONLY the stackC telemetry below.\n\
                 Question: {}\n{}\nTelemetry:\n{}",
                q,
                if rwkv_brief.is_empty() {
                    String::new()
                } else {
                    format!("RWKV-3B Brief:\n{}\n", rwkv_brief)
                },
                ctx
            )
        };
        let t_q = Instant::now();
        let primary_timeout = if route.tier == AiRouteTier::CoopInklingLooped { 90 } else { 35 };
        let eff_effort = effort_label_to_float(&route.reasoning_effort);
        match query_desktop_ai_structured(
            &route.primary_model,
            &prompt,
            140,
            primary_timeout,
            &route.keep_alive_primary,
            route.num_threads,
            route.num_gpu,
            route.num_batch,
            route.num_ctx,
            eff_effort,
            None,
        ) {
            Ok(resp) => {
                qwen_ms = t_q.elapsed().as_secs_f64() * 1000.0;
                resp
            }
            Err(_) if !rwkv_brief.is_empty() => rwkv_brief.clone(),
            Err(_) => format!("Offline telemetry summary: {}", ctx.replace('\n', " | ")),
        }
    } else if !rwkv_brief.is_empty() {
        rwkv_brief.clone()
    } else {
        format!("Offline telemetry summary: {}", ctx.replace('\n', " | "))
    };

    let eff_tier_lbl = if qwen_ms > 0.0 {
        route.tier_label.clone()
    } else if !rwkv_brief.is_empty() {
        AiRouteTier::RwkvFast.as_str().to_string()
    } else {
        AiRouteTier::NeuralLocal.as_str().to_string()
    };
    let clean_ans = sanitize_field(&answer);
    cache_upsert(&mut cache, &ws_fp, "ask", &key_hash, &eff_tier_lbl, &clean_ans, q_sig);
    apply_router_batch_telemetry(&mut cache, route.tier, rwkv_ms, qwen_ms, 0, 0);
    let _ = save_ai_cache(ws, &mut cache);

    AiAskResult {
        question: q.to_string(),
        tier_label: eff_tier_lbl,
        cached: false,
        rwkv_brief,
        answer: clean_ans,
        rwkv_ms,
        qwen_ms,
    }
}

/// Formats compact live status of the 5-tier AI router & bounded fingerprint cache.
pub fn format_ai_router_status(ws: &Path, ai: &DesktopAiStatus) -> String {
    let route = select_ai_route(ai, "evolve", 9, false);
    let c = load_ai_cache(ws);
    let tot_ops = c.valid_ops + c.rejected_ops;
    let valid_pct = if tot_ops > 0 {
        (c.valid_ops as f64) * 100.0 / (tot_ops as f64)
    } else {
        100.0
    };
    format!(
        "tier={}|threads={}|ram_mb={}|gpu={}|vram_free_mb={}|num_gpu={}|num_ctx={}|co3b={}|ka={}|hits={}/{}|entries={}|rwkv_n={}|q3_n={}|q7_n={}|valid_ops={:.0}%|avg_rwkv_ms={:.0}|avg_qwen_ms={:.0}",
        route.tier_label,
        route.num_threads,
        route.ram_avail_mb,
        route.gpu_summary,
        route.vram_free_mb,
        route.num_gpu,
        route.num_ctx,
        route.co_resident_3b,
        route.keep_alive_primary,
        c.hits,
        c.hits + c.misses,
        c.entries.len(),
        c.rwkv_calls,
        c.qwen3_calls,
        c.qwen7_calls,
        valid_pct,
        c.avg_rwkv_ms,
        c.avg_qwen_ms
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::deep_hw::GpuHardwareInfo;
    use std::fs;

    fn mock_ai(reachable: bool) -> DesktopAiStatus {
        DesktopAiStatus {
            reachable,
            endpoint: "127.0.0.1:11434".to_string(),
            provider: "ollama_local".to_string(),
            fast_model: "qwen2.5-coder:3b".to_string(),
            heavy_model: "qwen2.5-coder:7b".to_string(),
            rwkv_model: Some("rwkv7:3b".to_string()),
            inkling_model: None,
            coop_active: reachable,
            installed_models: vec!["rwkv7:3b".to_string(), "qwen2.5-coder:3b".to_string()],
            loaded_vram_models: Vec::new(),
            detail: "mock".to_string(),
        }
    }

    fn mock_hw(on_ac: bool, ram_avail_mb: u64) -> HardwareProfile {
        HardwareProfile {
            logical_cpus: 12,
            cpu_brand: "12th Gen Intel(R) Core(TM) i5-12450H".to_string(),
            physical_cores: 8,
            p_core_threads: 8,
            e_core_threads: 4,
            p_core_mask: 0x0FF,
            simd_isa: "avx2+fma+bmi2+f16c".to_string(),
            gpu: GpuHardwareInfo {
                nvidia_detected: true,
                cuda_ready: false,
                nvidia_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
                nvidia_driver: "32.0.16.2140".to_string(),
                nvidia_sm: "unknown".to_string(),
                nvidia_sm_count: 0,
                nvidia_vram_total_mb: 6141,
                nvidia_vram_free_mb: 0,
                nvidia_temp_c: 0,
                nvidia_util_pct: 0,
                nvidia_state: "SLEEPING_OR_DISABLED".to_string(),
                igpu_name: "Intel(R) UHD Graphics".to_string(),
                vulkan_present: true,
            },
            on_ac_power: on_ac,
            battery_pct: 100,
            cpu_busy_pct: 12.0,
            user_idle_secs: 200,
            ac_idle_boost: on_ac,
            ram_used_pct: 55,
            ram_avail_mb,
            ram_total_mb: 16384,
            target_threads: 8,
            duty_cycle_pct: 70,
            priority_class: 0,
            paused_low_battery: false,
        }
    }

    #[test]
    fn route_selection_respects_ram_guard_interactive_cuda_and_offline() {
        let ai_on = mock_ai(true);
        let r7 = select_ai_route_from_hw(&ai_on, &mock_hw(true, 6200), "evolve", 10, false);
        assert_eq!(r7.tier, AiRouteTier::CoopRwkvQwen7);
        assert_eq!(r7.keep_alive_assist, "0");
        assert_eq!(r7.num_gpu, 0);

        let low_ram = select_ai_route_from_hw(&ai_on, &mock_hw(true, 3900), "evolve", 10, false);
        assert_eq!(low_ram.tier, AiRouteTier::CoopRwkvQwen3);

        let oom_ram = select_ai_route_from_hw(&ai_on, &mock_hw(true, 1800), "evolve", 10, false);
        assert_eq!(oom_ram.tier, AiRouteTier::NeuralLocal);

        let inter = select_ai_route_from_hw(&ai_on, &mock_hw(true, 6200), "plan", 10, true);
        assert_eq!(inter.tier, AiRouteTier::CoopRwkvQwen3);
        assert_eq!(inter.num_threads, 4);

        let mut hw_cuda = mock_hw(true, 6200);
        hw_cuda.gpu.cuda_ready = true;
        hw_cuda.gpu.nvidia_state = "CUDA_ACTIVE".to_string();
        let rc7 = select_ai_route_from_hw(&ai_on, &hw_cuda, "evolve", 10, false);
        assert_eq!(rc7.tier, AiRouteTier::CoopGpuCuda7);
        assert_eq!(rc7.num_gpu, 99);
        assert_eq!(rc7.num_batch, 512);
        assert_eq!(rc7.keep_alive_assist, "0");

        let rc3 = select_ai_route_from_hw(&ai_on, &hw_cuda, "plan", 8, true);
        assert_eq!(rc3.tier, AiRouteTier::CoopGpuCuda3);
        assert_eq!(rc3.num_gpu, 99);
        assert_eq!(rc3.keep_alive_assist, "3m");
        assert!(rc3.co_resident_3b);

        let fast = select_ai_route_from_hw(&ai_on, &mock_hw(true, 6200), "classify", 8, true);
        assert_eq!(fast.tier, AiRouteTier::RwkvFast);

        let off = select_ai_route_from_hw(&mock_ai(false), &mock_hw(true, 6200), "evolve", 10, false);
        assert_eq!(off.tier, AiRouteTier::NeuralLocal);
    }

    #[test]
    fn rtx4050_vram_layer_budget_handles_coresidency_hybrid_offload_and_thermals() {
        let mut ai = mock_ai(true);
        ai.loaded_vram_models = vec![
            ("rwkv7:3b".to_string(), 2048),
            ("qwen2.5-coder:3b".to_string(), 2150),
        ];
        let mut hw = mock_hw(true, 6433);
        hw.gpu.cuda_ready = true;
        hw.gpu.nvidia_state = "CUDA_ACTIVE".to_string();
        hw.gpu.nvidia_vram_total_mb = 6140;
        // Simulate 1450 MB free when both 3B models are already resident in VRAM (5775 free - ~4325 used)
        hw.gpu.nvidia_vram_free_mb = 1450;

        // 3B Qwen reuses its own 2150 MB slot -> fits full GPU and stays co-resident with RWKV!
        let r3 = select_ai_route_from_hw(&ai, &hw, "plan", 8, true);
        assert_eq!(r3.tier, AiRouteTier::CoopGpuCuda3);
        assert_eq!(r3.num_gpu, 99);
        assert!(r3.co_resident_3b);

        // 7B evicts BOTH 3B models (2048 + 2150 + 1450 free = 5648 MB) -> fits full GPU (num_gpu = 99)!
        let r7_reclaim = select_ai_route_from_hw(&ai, &hw, "evolve", 10, false);
        assert_eq!(r7_reclaim.tier, AiRouteTier::CoopGpuCuda7);
        assert_eq!(r7_reclaim.num_gpu, 99);
        assert_eq!(r7_reclaim.keep_alive_assist, "0");

        // When external app holds ~2.2 GB VRAM (only RWKV 2048 resident + 1450 free = 3498 MB) -> hybrid split!
        ai.loaded_vram_models = vec![("rwkv7:3b".to_string(), 2048)];
        let r7_hyb = select_ai_route_from_hw(&ai, &hw, "evolve", 10, false);
        assert_eq!(r7_hyb.tier, AiRouteTier::CoopGpuCuda7);
        assert!(r7_hyb.num_gpu >= 4 && r7_hyb.num_gpu < 99);
        assert_eq!(r7_hyb.keep_alive_assist, "0");

        // Tight VRAM (< 2400 even after RWKV eviction) downshifts 7B safely to 3B
        hw.gpu.nvidia_vram_free_mb = 250;
        let r7_down = select_ai_route_from_hw(&ai, &hw, "evolve", 10, false);
        assert_eq!(r7_down.tier, AiRouteTier::CoopGpuCuda3);

        // Thermal throttling halves batch and keeps co_resident_3b disabled when >= 86C
        hw.gpu.nvidia_vram_free_mb = 5775;
        hw.gpu.nvidia_temp_c = 88;
        let r_hot = select_ai_route_from_hw(&mock_ai(true), &hw, "plan", 8, true);
        assert_eq!(r_hot.num_batch, 256);
        assert!(!r_hot.co_resident_3b);

        // Blocking 7B in VRAM (leaving 1299 MB free) must still route 3B on GPU via eviction, not CPU!
        let mut ai_7b_loaded = mock_ai(true);
        ai_7b_loaded.loaded_vram_models = vec![("qwen2.5-coder:7b".to_string(), 4370)];
        let mut hw_blocked = mock_hw(true, 5500);
        hw_blocked.gpu.cuda_ready = true;
        hw_blocked.gpu.nvidia_state = "CUDA_ACTIVE".to_string();
        hw_blocked.gpu.nvidia_vram_total_mb = 6140;
        hw_blocked.gpu.nvidia_vram_free_mb = 1299;
        let r3_evict = select_ai_route_from_hw(&ai_7b_loaded, &hw_blocked, "ask", 8, true);
        assert_eq!(r3_evict.tier, AiRouteTier::CoopGpuCuda3);
        assert_eq!(r3_evict.num_gpu, 99);
        assert!(r3_evict.co_resident_3b);
    }

    #[test]
    fn inkling_2_mini_router_handles_low_bit_hybrid_and_16gb_ram_oom_fallback() {
        let mut hw = mock_hw(true, 4800);
        hw.gpu.cuda_ready = true;
        hw.gpu.nvidia_state = "CUDA_ACTIVE".to_string();
        hw.gpu.nvidia_vram_total_mb = 6140;
        hw.gpu.nvidia_vram_free_mb = 5200;

        // Low-bit 8.5 GB UD-IQ2_XXS Inkling 2 Mini fits via hybrid RTX 4050 + 16 GB RAM safely
        let mut ai_iq2 = mock_ai(true);
        ai_iq2.inkling_model = Some("inkling-2-mini:iq2".to_string());
        let r_iq2 = select_ai_route_from_hw(&ai_iq2, &hw, "evolve", 9, false);
        assert_eq!(r_iq2.tier, AiRouteTier::CoopInklingLooped);
        assert_eq!(r_iq2.primary_model, "inkling-2-mini:iq2");
        assert!(r_iq2.num_gpu >= 12);
        assert_eq!(r_iq2.loop_depth, 3);
        assert_eq!(r_iq2.reasoning_effort, "high");

        // Larger 13.8 GB Q3 and 19.8 GB latest Inkling on a 16 GB laptop must NOT OOM -> fall back to Qwen
        let mut ai_q3 = mock_ai(true);
        ai_q3.inkling_model = Some("inkling-2-mini:q3".to_string());
        let r_q3 = select_ai_route_from_hw(&ai_q3, &hw, "evolve", 9, false);
        assert_ne!(r_q3.tier, AiRouteTier::CoopInklingLooped);

        let mut ai_full = mock_ai(true);
        ai_full.inkling_model = Some("inkling-2-mini:latest".to_string());
        let r_fallback = select_ai_route_from_hw(&ai_full, &hw, "evolve", 9, false);
        assert_ne!(r_fallback.tier, AiRouteTier::CoopInklingLooped);
    }

    #[test]
    fn baltrit64_code_intuition_classifies_domains_and_complexity() {
        let eng = code_intuition_classify(
            "optimize ecstatica_tspline_pass hf_tspline_simd4 cull_tspline_bounds_4wide shader tile tail",
        );
        assert_eq!(eng.domain, "engine");
        assert_eq!(eng.recommended_op, "Y:ecstatica(models_profile)");
        assert_eq!(eng.complexity_tier, 1);

        let sat = code_intuition_classify("benchmark hypersat cdcl vsids lbd poly4 altbt swar");
        assert_eq!(sat.domain, "solver");
        assert_eq!(sat.recommended_op, "Z:preset=rand150");

        let status = code_intuition_classify("check status hello");
        assert_eq!(status.complexity_tier, -1);
    }

    #[test]
    fn cache_roundtrip_invalidates_on_fp_change_and_enforces_4kb_limit() {
        let dir = std::env::temp_dir().join(format!("stackc_ai_cache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);

        let mut st = AiCacheState::default();
        for i in 0..28 {
            let long_pay = format!("Y:ecstatica(audit);; U:arch(status) #{}", "x".repeat(170));
            cache_upsert(
                &mut st,
                "fp1",
                "plan",
                &format!("k{:02}", i),
                "COOP",
                &long_pay,
                BalTrit64::ZERO,
            );
        }
        assert!(save_ai_cache(&dir, &mut st).is_ok());
        let raw_bytes = fs::read(dir.join(AI_CACHE_FILE)).unwrap_or_default();
        assert!(raw_bytes.len() <= AI_CACHE_MAX_BYTES);

        let loaded = load_ai_cache(&dir);
        assert!(cache_lookup(&loaded, "fp1", "plan", "k27", BalTrit64::ZERO).is_some());
        assert!(cache_lookup(&loaded, "fp2_changed", "plan", "k27", BalTrit64::ZERO).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn baltrit64_semantic_cache_hits_reordered_goal() {
        let dir = std::env::temp_dir().join(format!("stackc_ai_semcache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);

        let g1 = "audit ecstatica hyperfocal tspline architecture optimization";
        let g2_reordered = "hyperfocal tspline ecstatica architecture audit optimization";
        let g3_unrelated = "chocolate banana cake recipe oven temperature";
        let mut st = AiCacheState::default();
        cache_upsert(
            &mut st,
            "fp_sem",
            "plan",
            &fnv1a_hex(g1),
            "COOP",
            "Y:ecstatica(audit);; Y:hftspline(dyn)",
            baltrit64_text_signature(g1),
        );
        assert!(save_ai_cache(&dir, &mut st).is_ok());
        let loaded = load_ai_cache(&dir);

        let hit = cache_lookup(
            &loaded,
            "fp_sem",
            "plan",
            &fnv1a_hex(g2_reordered),
            baltrit64_text_signature(g2_reordered),
        );
        assert_eq!(hit.as_deref(), Some("Y:ecstatica(audit);; Y:hftspline(dyn)"));
        assert!(cache_lookup(
            &loaded,
            "fp_other",
            "plan",
            &fnv1a_hex(g2_reordered),
            baltrit64_text_signature(g2_reordered),
        )
        .is_none());
        assert!(cache_lookup(
            &loaded,
            "fp_sem",
            "plan",
            &fnv1a_hex(g3_unrelated),
            baltrit64_text_signature(g3_unrelated),
        )
        .is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fallback_ops_always_pass_sc_batch_sanitizer() {
        for goal in [
            "optimize ecstatica conic culling",
            "audit hyperfocal tspline dynamics and architecture",
            "particulate fluid curl divergence",
            "sae dedup and sat solver",
        ] {
            let ops = fallback_ops_for_goal(goal);
            assert!(!ops.is_empty());
            let (allowed, rejected) = sanitize_sc_batch_ops(&ops, 8);
            assert_eq!(allowed.len(), ops.len());
            assert!(rejected.is_empty());
        }
    }

    #[test]
    fn qwen_free_inkling_and_rwkv_fleet_routes_and_avoids_warm_thrash() {
        let mut hw = mock_hw(true, 4800);
        hw.gpu.cuda_ready = true;
        hw.gpu.nvidia_state = "CUDA_ACTIVE".to_string();
        hw.gpu.nvidia_vram_total_mb = 6140;
        hw.gpu.nvidia_vram_free_mb = 5200;

        let mut ai_cold = DesktopAiStatus {
            reachable: true,
            endpoint: "127.0.0.1:11434".to_string(),
            provider: "ollama_local".to_string(),
            fast_model: "rwkv7:3b".to_string(),
            heavy_model: "inkling-2-mini:iq2".to_string(),
            rwkv_model: Some("rwkv7:3b".to_string()),
            inkling_model: Some("inkling-2-mini:iq2".to_string()),
            coop_active: true,
            installed_models: vec!["rwkv7:3b".to_string(), "inkling-2-mini:iq2".to_string()],
            loaded_vram_models: Vec::new(),
            detail: "mock".to_string(),
        };

        let r_plan = select_ai_route_from_hw(&ai_cold, &hw, "plan", 7, false);
        assert_eq!(r_plan.tier, AiRouteTier::CoopInklingLooped);
        assert_eq!(r_plan.primary_model, "inkling-2-mini:iq2");
        assert_eq!(r_plan.assist_model.as_deref(), Some("rwkv7:3b"));

        // Warm Inkling in VRAM must skip RWKV assist so 8.5 GB weights never get evicted/reloaded
        ai_cold.loaded_vram_models = vec![("inkling-2-mini:iq2".to_string(), 4200)];
        let r_warm = select_ai_route_from_hw(&ai_cold, &hw, "evolve", 9, false);
        assert_eq!(r_warm.tier, AiRouteTier::CoopInklingLooped);
        assert!(r_warm.assist_model.is_none());

        // On tight RAM or battery, Qwen-free fleet falls back cleanly to RWKV-3B (never Qwen)
        let r_bat = select_ai_route_from_hw(&ai_cold, &mock_hw(false, 4800), "evolve", 9, false);
        assert_eq!(r_bat.tier, AiRouteTier::RwkvFast);
        assert_eq!(r_bat.primary_model, "rwkv7:3b");

        let r_tight = select_ai_route_from_hw(&ai_cold, &mock_hw(true, 3000), "evolve", 9, false);
        assert_eq!(r_tight.tier, AiRouteTier::RwkvFast);
        assert_eq!(r_tight.primary_model, "rwkv7:3b");
    }

    #[test]
    fn baltrit64_inkling_adaptive_ctx_and_effort_scales_with_complexity() {
        let mut hw = mock_hw(true, 6200);
        hw.gpu.cuda_ready = true;
        hw.gpu.nvidia_state = "CUDA_ACTIVE".to_string();
        hw.gpu.nvidia_vram_total_mb = 6140;
        hw.gpu.nvidia_vram_free_mb = 5200;

        let mut ai = mock_ai(true);
        ai.rwkv_model = None;
        ai.fast_model = "inkling-2-mini:iq2".to_string();
        ai.heavy_model = "inkling-2-mini:iq2".to_string();
        ai.inkling_model = Some("inkling-2-mini:iq2".to_string());
        ai.installed_models = vec!["inkling-2-mini:iq2".to_string()];

        // Cold Inkling: routine status check drops KV budget to <= 1024 and loop_depth to 1
        let r_simple = select_ai_route_for_text_from_hw(&ai, &hw, "evolve", "check status", 8, false);
        assert_eq!(r_simple.tier, AiRouteTier::CoopInklingLooped);
        assert!(r_simple.num_ctx <= 1024, "num_ctx={}", r_simple.num_ctx);
        assert_eq!(r_simple.loop_depth, 1);
        assert_eq!(r_simple.reasoning_effort, "low");

        // Cold Inkling: deep SIMD / kernel optimization preserves full num_ctx and loop_depth=3
        let r_deep = select_ai_route_for_text_from_hw(
            &ai,
            &hw,
            "evolve",
            "optimize avx2 simd kernel architecture benchmark pipeline for ecstatica",
            8,
            false,
        );
        assert_eq!(r_deep.tier, AiRouteTier::CoopInklingLooped);
        assert!(r_deep.num_ctx >= 1536, "num_ctx={}", r_deep.num_ctx);
        assert_eq!(r_deep.loop_depth, 3);
        assert_eq!(r_deep.reasoning_effort, "high");

        // Warm Inkling resident in VRAM: keep num_ctx steady so Ollama never reallocates KV cache
        ai.loaded_vram_models = vec![("inkling-2-mini:iq2".to_string(), 4200)];
        let r_warm_base = select_ai_route_from_hw(&ai, &hw, "evolve", 8, false);
        let r_warm_simple = select_ai_route_for_text_from_hw(&ai, &hw, "evolve", "check status", 8, false);
        assert_eq!(r_warm_simple.tier, AiRouteTier::CoopInklingLooped);
        assert_eq!(r_warm_simple.num_ctx, r_warm_base.num_ctx);
    }

    #[test]
    fn conformal_glome_route_confidence_and_escalation() {
        let mut hw = mock_hw(true, 5600);
        hw.gpu.nvidia_vram_total_mb = 6140;
        hw.gpu.nvidia_vram_free_mb = 5200;
        let intui = code_intuition_classify("optimize avx2 simd kernel architecture benchmark");
        let (sc_hi, esc_lo) = compute_conformal_route_confidence(&hw, &intui, 0.05);
        hw.gpu.nvidia_vram_free_mb = 400;
        let (sc_lo, esc_hi) = compute_conformal_route_confidence(&hw, &intui, 0.42);
        assert!(sc_hi > sc_lo, "sc_hi={} sc_lo={}", sc_hi, sc_lo);
        assert!(!esc_lo && esc_hi);
    }

    #[test]
    fn rwkv_uncapped_ctx_and_static_kv_prefix_order_hold() {
        let mut ai = mock_ai(true);
        ai.rwkv_model = Some("rwkv7:3b".to_string());
        let mut hw = mock_hw(true, 6200);
        hw.gpu.cuda_ready = true;
        hw.gpu.nvidia_state = "CUDA_ACTIVE".to_string();
        hw.gpu.nvidia_vram_free_mb = 5200;
        let r = select_ai_route_from_hw(&ai, &hw, "classify", 7, false);
        assert_eq!(r.tier, AiRouteTier::RwkvFast);
        assert_eq!(r.num_ctx, 8192);
        assert_eq!(r.keep_alive_primary, "10m");
        assert!(STATIC_SC_PLAN_PREFIX.starts_with("Pick 2 to 4 concrete ops ONLY"));
    }

    #[test]
    fn inkling_cpu_model_routes_cpu_only_coexec_at_7400mb() {
        assert_eq!(estimate_model_vram_mb("inkling-2-mini-cpu:latest"), (7400, 72, 24));
        let mut hw = mock_hw(true, 5800);
        hw.gpu.cuda_ready = true;
        hw.gpu.nvidia_state = "CUDA_ACTIVE".to_string();
        hw.gpu.nvidia_vram_total_mb = 6141;
        hw.gpu.nvidia_vram_free_mb = 3896;

        let mut ai = mock_ai(true);
        ai.rwkv_model = Some("rwkv7:3b-bt6".to_string());
        ai.fast_model = "rwkv7:3b-bt6".to_string();
        ai.heavy_model = "inkling-2-mini-cpu:latest".to_string();
        ai.inkling_model = Some("inkling-2-mini-cpu:latest".to_string());
        ai.installed_models = vec!["inkling-2-mini-cpu:latest".to_string()];

        let r = select_ai_route_from_hw(&ai, &hw, "evolve", 9, false);
        assert_eq!(r.tier, AiRouteTier::CoopInklingLooped);
        assert_eq!(r.primary_model, "inkling-2-mini-cpu:latest");
        assert_eq!(r.num_gpu, 0);
        assert!(!r.gpu_offload);
        assert_eq!(r.num_threads, 4);
        assert!(r.co_resident_3b);
    }
}
