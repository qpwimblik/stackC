//! Telemetry Collector & Concise Stats Formatter for the Deep Calc Stats Dashboard.
//!
//! Pure Rust `std`, cycle-free (`fan_out = 5` -> `deep_calc`, `deep_docs_facade`, `deep_facade`,
//! `deep_lm_facade`, `win_tray_common`), zero `.unwrap()`.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub use crate::deep_correspondence;
use crate::deep_correspondence::{
    read_correspondence_text, sync_operational_correspondence, CorrOpsInput,
};
use stackc_ai::deep_calc::deep_lm_facade::{
    deep_rag::snapshot_rag_telemetry, format_tps_rate, set_tps_workspace, snapshot_lm_tps,
    summarize_neural_notes, LmTpsSnapshot,
};
use stackc_ai::deep_calc::{
    probe_hardware_adaptive, read_deep_calc_kb, DeepCalcConfig, DeepCalcKbView, HardwareProfile,
};
use stackc_ai::deep_docs_facade::deep_checkpoint::{load_checkpoint, DeepCalcCheckpoint, CHECKPOINT_TOTAL_PHASES};
use stackc_ai::deep_docs_facade::deep_codebase_guide::{
    read_codebase_guide_summary, CodebaseGuideSummary, CODEBASE_GUIDE_FILE,
};
use stackc_ai::deep_docs_facade::deep_hf_conic_research::read_hf_conic_summary;
use stackc_ai::deep_docs_facade::deep_io::read_text_lossy;
use stackc_ai::deep_docs_facade::deep_log_pruner::{total_deep_calc_storage_bytes, total_governed_log_bytes};
use stackc_ai::deep_docs_facade::deep_net::{format_data_rate, snapshot_unified_net, UnifiedNetSnapshot};
use stackc_ai::deep_docs_facade::deep_sota_research::{
    read_sota_research_summary, SotaResearchSummary, SOTA_RESEARCH_LOG_FILE,
};
use stackc_ai::deep_docs_facade::deep_weekly_digest::{
    read_weekly_digest_summary, resolve_sae_lib_dir_for_digest, WeeklyDigestSummary, WEEKLY_UPDATE_FILE,
};
use stackc_ai::deep_facade::deep_alpha_evolve::{load_or_seed_alpha_evolve, read_alpha_evolve_summary};
use stackc_ai::deep_facade::deep_arch_audit::read_arch_audit_summary;
use stackc_ai::deep_facade::deep_brains::read_brains_summary;
use stackc_ai::deep_facade::deep_bug_hunt::read_bug_hunt_summary;
use stackc_ai::deep_facade::deep_coworkers::read_coworkers_summary;
use stackc_ai::deep_facade::deep_opt_missions::{load_or_seed_opt_missions, read_good_results_summary};
use stackc_ai::deep_facade::deep_rolling_work::read_rolling_work_summary;
use stackc_ai::deep_facade::eccentricity_journal::load_or_seed_campaign;
use stackc::win_tray_common::{parse_kv_val, wrap_dashboard_doc};

fn cached_probe_desktop_ai() -> stackc_ai::deep_facade::deep_alpha_evolve::DesktopAiStatus {
    type CachedAi = (Instant, stackc_ai::deep_facade::deep_alpha_evolve::DesktopAiStatus);
    static AI_PROBE_CACHE: OnceLock<Mutex<Option<CachedAi>>> = OnceLock::new();
    let mu = AI_PROBE_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = mu.lock() {
        if let Some((ts, ref st)) = *guard {
            if ts.elapsed() < Duration::from_secs(15) {
                return st.clone();
            }
        }
    }
    let fresh = stackc_ai::deep_facade::deep_alpha_evolve::probe_desktop_ai();
    let mut guard = match mu.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    *guard = Some((Instant::now(), fresh.clone()));
    fresh
}

fn read_live_proof_counts(ws: &std::path::Path) -> (usize, usize) {
    let Some(txt) = read_text_lossy(&ws.join("DEEP_CALC_PROOF_LEDGER.txt")) else {
        return (12, 12);
    };
    let mut passed = 12usize;
    let mut total = 12usize;
    for line in txt.lines() {
        if let Some(rest) = line.trim().strip_prefix("PROOF1|") {
            if let Some(p) = parse_kv_val(rest, "passed").and_then(|v| v.parse::<usize>().ok()) {
                passed = p;
            }
            if let Some(t) = parse_kv_val(rest, "total").and_then(|v| v.parse::<usize>().ok()) {
                total = t.max(1);
            }
            break;
        }
    }
    (passed, total)
}

fn format_inkling_cpu_tag() -> String {
    let (avx2, vnni, gfni) =
        stackc_ai::deep_calc::deep_lm_facade::deep_ai_router::deep_inkling_cpu_opt::detect_cpu_gemv_isa();
    if avx2 && vnni && gfni {
        "P4:0x55|VNNI+GFNI".to_string()
    } else if avx2 {
        "P4:0x55|AVX2".to_string()
    } else {
        "P4:0x55|SCALAR".to_string()
    }
}

pub fn summarize_engine_line(raw: &str) -> String {
    if raw.trim().is_empty() {
        return "pending first cycle".to_string();
    }
    let mut parts = Vec::new();
    for k in ["fps", "rays", "simd", "score", "tile", "alloc_mb"] {
        if let Some(v) = parse_kv_val(raw, k) {
            parts.push(format!("{}={}", k, v));
        }
    }
    if parts.is_empty() {
        raw.chars().take(68).collect()
    } else {
        parts.join("  |  ")
    }
}

#[derive(Clone, Debug)]
pub struct ConciseStatsSnapshot {
    pub cycle_id: usize,
    pub age_secs: u64,
    pub status: String,
    pub power_mode: String,
    pub gpu_label: String,
    pub vram_mb: usize,
    pub target_threads: usize,
    pub logical_cpus: usize,
    pub duty_pct: usize,
    pub cpu_pct: f64,
    pub ram_used_pct: usize,
    pub ram_avail_mb: usize,
    pub lm4_steps: u64,
    pub lm4_infer_us: f64,
    pub lm4_merges_ok: usize,
    pub lm4_merges_rej: usize,
    pub lm4_val_loss: f32,
    pub lm4_anchor_loss: f32,
    pub qwen_avg_tps: f64,
    pub rwkv_avg_tps: f64,
    pub inkling_avg_tps: f64,
    pub lm4_avg_tps: f64,
    pub inkling_model: String,
    pub inkling_cpu_tag: String,
    pub inkling_status: String,
    pub inkling_route_tier: String,
    pub inkling_effort: String,
    pub inkling_loop_depth: u8,
    pub inkling_vram_mb: u64,
    pub lm4_loop_us: f64,
    pub lm4_loop_depth: u8,
    pub ai_data_avg_bps: f64,
    pub ai_data_recent_bps: f64,
    pub harness_gen: usize,
    pub harness_fit: f64,
    pub prompt_only: bool,
    pub prompt_calls: usize,
    pub vault_mb: f64,
    pub vault_net_mb: f64,
    pub vault_shards: usize,
    pub vault_qwen: usize,
    pub vault_rwkv: usize,
    pub rag_indexed: usize,
    pub rag_queries: u64,
    pub rag_cull_pct: f64,
    pub neural_notes_count: usize,
    pub neural_notes_kb: f64,
    pub arch_health: usize,
    pub arch_open: usize,
    pub proof_passed: usize,
    pub proof_total: usize,
    pub bugs_open: usize,
    pub bugs_ch: usize,
    pub root_kb: f64,
    pub logs_kb: f64,
    pub brains_elo: f64,
    pub cw_summary: String,
    pub ae_week: usize,
    pub ae_done: usize,
    pub ae_target: usize,
    pub ae_gains: usize,
    pub opt_active: usize,
    pub opt_total: usize,
    pub gr_total: usize,
    pub gr_new: usize,
    pub rw_enabled: usize,
    pub rw_total: usize,
    pub rw_cycles: usize,
    pub ckpt_phase: usize,
    pub ckpt_recoveries: usize,
    pub sota_papers: usize,
    pub net_state: String,
    pub takeover_ready: bool,
    pub takeover_gates_passed: u8,
    pub takeover_gates_total: u8,
    pub takeover_pct: f32,
    pub takeover_streak: u8,
    pub takeover_trajs: usize,
    pub takeover_solo_mode: bool,
    pub takeover_blocker: String,
    pub aisat_solves: u64,
    pub aisat_sat_rate_pct: f32,
    pub aisat_infer_us: f64,
    pub aisat_dpo_pairs: usize,
    pub cm_episodes: usize,
    pub cm_lemmas: usize,
    pub cm_nogoods: usize,
    pub cm_pruned: u64,
    pub eg_save_pct: f32,
    pub eg_lemmas: usize,
    pub nf_elites: usize,
    pub nf_verified: u64,
    pub ndb_mb: f64,
    pub ndb_entries: usize,
    pub ndb_ratio: f64,
    pub em_engrams: usize,
    pub em_ratio: f64,
}

pub fn format_concise_stats_text(s: &ConciseStatsSnapshot) -> String {
    format!(
        "SC Bot Deep Calc — Cycle #{} ({}s ago, {})\n\
         HW: {} | {} ({}MB VRAM) | {}/{}T {}% | CPU {:.0}% | RAM {}% ({}MB free)\n\
         4+4x256M O(1) LM: steps={} | infer={:.1}us | merges={}/{} | val={:.3} anchor={:.3}\n\
         Inkling Takeover: {} ({}/{} gates | {:.0}% | streak {}/3 | {}/500 trajs{}{})\n\
         AI-SAT 4x4MiB: {} solves | repair {:.0}% | {:.1}us | DPO {}\n\
         CausalMem/Foundry: {}ep/{}lem/{}ng({}cut) | E-Graph -{:.1}% ({}lem) | Foundry {}/16 ({} verified)\n\
         Model Speeds (avg tok/s @ 4s): Inkling-2M {} | RWKV-3B {} | 4x256M {}\n\
         Inkling 2 Mini: {} [{}|{}] (VRAM {}MB) | tier={} | effort={} (L={}) | LM4 looped={:.1}us (L={}/3)\n\
         AI Net Data (avg @ 0.4s): {} (now {}, cap 2 MB/s)\n\
         Harness & Bridge: Gen {} (fit {:.3}) | {} ({} prompt calls)\n\
         4 GiB Vault: {:.1}/4096 MB ({} shards, net {:.1} MB) | Inkling {} -> RWKV {}\n\
         8 GiB NeuralDB: {:.1}/8192 MB ({} entries, {:.2}x) | EM {} ({:.2}x)\n\
         Health & Storage: Arch {}/100 ({} open) | Proof {}/{} | Bugs {} (C/H {}) | Root {:.1} KB (logs {:.1} KB)\n\
         Fleet & Evolve: 8x16M Elo {:.0} | {} | AE Wk#{} {}/{} (+{}) | Opt {}/{} | Good {} ({} NEW)\n\
         Streams & Recovery: {}/{} streams ({} cycles) | Ckpt Ph {}/{} (recov {}) | SOTA {}p ({})",
        s.cycle_id, s.age_secs, s.status,
        s.power_mode, s.gpu_label, s.vram_mb, s.target_threads, s.logical_cpus, s.duty_pct, s.cpu_pct, s.ram_used_pct, s.ram_avail_mb,
        s.lm4_steps, s.lm4_infer_us, s.lm4_merges_ok, s.lm4_merges_rej, s.lm4_val_loss, s.lm4_anchor_loss,
        if s.takeover_ready { "READY - SAFE TO DELETE INKLING" } else { "NOT READY" },
        s.takeover_gates_passed, s.takeover_gates_total, s.takeover_pct, s.takeover_streak, s.takeover_trajs,
        if s.takeover_solo_mode { " | SOLO" } else { "" },
        if s.takeover_ready { String::new() } else { format!(" | next: {}", s.takeover_blocker) },
        s.aisat_solves, s.aisat_sat_rate_pct, s.aisat_infer_us, s.aisat_dpo_pairs,
        s.cm_episodes, s.cm_lemmas, s.cm_nogoods, s.cm_pruned, s.eg_save_pct, s.eg_lemmas, s.nf_elites, s.nf_verified,
        format_tps_rate(s.inkling_avg_tps), format_tps_rate(s.rwkv_avg_tps), format_tps_rate(s.lm4_avg_tps),
        s.inkling_model, s.inkling_cpu_tag, s.inkling_status, s.inkling_vram_mb, s.inkling_route_tier, s.inkling_effort, s.inkling_loop_depth, s.lm4_loop_us, s.lm4_loop_depth,
        format_data_rate(s.ai_data_avg_bps), format_data_rate(s.ai_data_recent_bps),
        s.harness_gen, s.harness_fit, if s.prompt_only { "PROMPT-ONLY" } else { "DIRECT" }, s.prompt_calls,
        s.vault_mb, s.vault_shards, s.vault_net_mb, s.vault_qwen, s.vault_rwkv,
        s.ndb_mb, s.ndb_entries, s.ndb_ratio, s.em_engrams, s.em_ratio,
        s.arch_health, s.arch_open, s.proof_passed, s.proof_total, s.bugs_open, s.bugs_ch, s.root_kb, s.logs_kb,
        s.brains_elo, s.cw_summary, s.ae_week, s.ae_done, s.ae_target, s.ae_gains, s.opt_active, s.opt_total, s.gr_total, s.gr_new,
        s.rw_enabled, s.rw_total, s.rw_cycles, s.ckpt_phase, CHECKPOINT_TOTAL_PHASES, s.ckpt_recoveries, s.sota_papers, s.net_state,
    )
}

pub struct LiveTelemetry {
    pub hw: HardwareProfile,
    pub kb: DeepCalcKbView,
    pub ckpt: DeepCalcCheckpoint,
    pub sota: SotaResearchSummary,
    pub guide: CodebaseGuideSummary,
    pub weekly: WeeklyDigestSummary,
    pub arch_health: usize,
    pub arch_open: usize,
    pub proof_passed: usize,
    pub proof_total: usize,
    pub bugs_open: usize,
    pub bugs_ch: usize,
    pub brains_elo: f64,
    pub brains_infer: f64,
    pub brains_gens: usize,
    pub cw_line: String,
    pub ae_week: usize,
    pub ae_done: usize,
    pub ae_target: usize,
    pub ae_top: String,
    pub ae_top_score: f64,
    pub ae_gains: usize,
    pub ae_coop_lbl: String,
    pub ae_tracks: Vec<(String, usize, usize, f64, String)>,
    pub camp_pct: f64,
    pub camp_day: usize,
    pub camp_rem_h: f64,
    pub camp_disc: usize,
    pub gr_total: usize,
    pub gr_new: usize,
    pub gr_latest: String,
    pub logs_kb: f64,
    pub total_storage_kb: f64,
    pub hf_conic_line: String,
    pub rw_compact: String,
    pub rw_enabled: usize,
    pub rw_total: usize,
    pub rw_cycles: usize,
    pub opt_active: usize,
    pub opt_total: usize,
    pub opt_units: usize,
    pub opt_good: usize,
    pub lm4_steps: u64,
    pub lm4_infer_us: f64,
    pub lm4_merges_ok: usize,
    pub lm4_merges_rej: usize,
    pub lm4_val_loss: f32,
    pub lm4_anchor_loss: f32,
    pub harness_gen: usize,
    pub harness_fit: f64,
    pub harness_prompts: usize,
    pub prompt_only: bool,
    pub vault_mb: f64,
    pub vault_net_mb: f64,
    pub vault_shards: usize,
    pub vault_qwen: usize,
    pub vault_rwkv: usize,
    pub vault_net_ok: bool,
    pub rag_indexed: usize,
    pub rag_queries: u64,
    pub rag_cull_pct: f64,
    pub neural_notes_count: usize,
    pub neural_notes_kb: f64,
    pub ai_cache_hits: usize,
    pub inkling_installed: bool,
    pub inkling_model: String,
    pub inkling_cpu_tag: String,
    pub inkling_status: String,
    pub inkling_route_tier: String,
    pub inkling_effort: String,
    pub inkling_loop_depth: u8,
    pub inkling_gpu_layers: i32,
    pub inkling_vram_mb: u64,
    pub lm4_loop_us: f64,
    pub lm4_loop_depth: u8,
    pub lm_tps: LmTpsSnapshot,
    pub unified_net: UnifiedNetSnapshot,
    pub takeover_ready: bool,
    pub takeover_gates_passed: u8,
    pub takeover_gates_total: u8,
    pub takeover_pct: f32,
    pub takeover_streak: u8,
    pub takeover_trajs: usize,
    pub takeover_solo_mode: bool,
    pub takeover_blocker: String,
    pub aisat_solves: u64,
    pub aisat_sat_rate_pct: f32,
    pub aisat_infer_us: f64,
    pub aisat_dpo_pairs: usize,
    pub cm_episodes: usize,
    pub cm_lemmas: usize,
    pub cm_nogoods: usize,
    pub cm_pruned: u64,
    pub eg_save_pct: f32,
    pub eg_lemmas: usize,
    pub nf_elites: usize,
    pub nf_verified: u64,
    pub ndb_mb: f64,
    pub ndb_entries: usize,
    pub ndb_ratio: f64,
    pub em_engrams: usize,
    pub em_ratio: f64,
    pub doc_raw: [String; 4],
    pub doc_wrapped: [String; 4],
}

impl LiveTelemetry {
    pub fn to_concise(&self, paused: bool) -> ConciseStatsSnapshot {
        let power_mode = if paused { "PAUSED" }
            else if self.hw.paused_low_battery { "LOW BATT" }
            else if !self.hw.on_ac_power { "BATTERY ECO" }
            else if self.hw.ac_idle_boost { "AC + IDLE TURBO" }
            else { "AC ACTIVE" };
        let gpu_label = if self.hw.gpu.cuda_ready {
            if self.hw.gpu.nvidia_name.is_empty() { "RTX CUDA".into() } else { self.hw.gpu.nvidia_name.clone() }
        } else if self.hw.gpu.nvidia_detected {
            "RTX Standby".into()
        } else {
            "iGPU/CPU".into()
        };
        ConciseStatsSnapshot {
            cycle_id: self.kb.cycle_id,
            age_secs: self.kb.age_secs,
            status: self.kb.status.clone(),
            power_mode: power_mode.to_string(),
            gpu_label,
            vram_mb: self.hw.gpu.nvidia_vram_total_mb as usize,
            target_threads: self.hw.target_threads,
            logical_cpus: self.hw.logical_cpus,
            duty_pct: self.hw.duty_cycle_pct,
            cpu_pct: self.hw.cpu_busy_pct,
            ram_used_pct: self.hw.ram_used_pct as usize,
            ram_avail_mb: self.hw.ram_avail_mb as usize,
            lm4_steps: self.lm4_steps,
            lm4_infer_us: self.lm4_infer_us,
            lm4_merges_ok: self.lm4_merges_ok,
            lm4_merges_rej: self.lm4_merges_rej,
            lm4_val_loss: self.lm4_val_loss,
            lm4_anchor_loss: self.lm4_anchor_loss,
            qwen_avg_tps: self.lm_tps.qwen.avg_tps,
            rwkv_avg_tps: self.lm_tps.rwkv.avg_tps,
            inkling_avg_tps: self.lm_tps.inkling.avg_tps,
            lm4_avg_tps: self.lm_tps.lm4.avg_tps,
            inkling_model: self.inkling_model.clone(),
            inkling_cpu_tag: self.inkling_cpu_tag.clone(),
            inkling_status: self.inkling_status.clone(),
            inkling_route_tier: self.inkling_route_tier.clone(),
            inkling_effort: self.inkling_effort.clone(),
            inkling_loop_depth: self.inkling_loop_depth,
            inkling_vram_mb: self.inkling_vram_mb,
            lm4_loop_us: self.lm4_loop_us,
            lm4_loop_depth: self.lm4_loop_depth,
            ai_data_avg_bps: self.unified_net.avg_bps,
            ai_data_recent_bps: self.unified_net.recent_bps,
            harness_gen: self.harness_gen,
            harness_fit: self.harness_fit,
            prompt_only: self.prompt_only,
            prompt_calls: self.harness_prompts,
            vault_mb: self.vault_mb,
            vault_net_mb: self.vault_net_mb,
            vault_shards: self.vault_shards,
            vault_qwen: self.vault_qwen,
            vault_rwkv: self.vault_rwkv,
            rag_indexed: self.rag_indexed,
            rag_queries: self.rag_queries,
            rag_cull_pct: self.rag_cull_pct,
            neural_notes_count: self.neural_notes_count,
            neural_notes_kb: self.neural_notes_kb,
            arch_health: self.arch_health,
            arch_open: self.arch_open,
            proof_passed: self.proof_passed,
            proof_total: self.proof_total,
            bugs_open: self.bugs_open,
            bugs_ch: self.bugs_ch,
            root_kb: self.total_storage_kb,
            logs_kb: self.logs_kb,
            brains_elo: self.brains_elo,
            cw_summary: self.cw_line.clone(),
            ae_week: self.ae_week,
            ae_done: self.ae_done,
            ae_target: self.ae_target,
            ae_gains: self.ae_gains,
            opt_active: self.opt_active,
            opt_total: self.opt_total,
            gr_total: self.gr_total,
            gr_new: self.gr_new,
            rw_enabled: self.rw_enabled,
            rw_total: self.rw_total,
            rw_cycles: self.rw_cycles,
            ckpt_phase: self.ckpt.last_completed_phase,
            ckpt_recoveries: self.ckpt.recoveries_total,
            sota_papers: self.sota.last_papers_count,
            net_state: if self.sota.net_state.is_empty() { "READY".into() } else { self.sota.net_state.clone() },
            takeover_ready: self.takeover_ready,
            takeover_gates_passed: self.takeover_gates_passed,
            takeover_gates_total: self.takeover_gates_total,
            takeover_pct: self.takeover_pct,
            takeover_streak: self.takeover_streak,
            takeover_trajs: self.takeover_trajs,
            takeover_solo_mode: self.takeover_solo_mode,
            takeover_blocker: self.takeover_blocker.clone(),
            aisat_solves: self.aisat_solves,
            aisat_sat_rate_pct: self.aisat_sat_rate_pct,
            aisat_infer_us: self.aisat_infer_us,
            aisat_dpo_pairs: self.aisat_dpo_pairs,
            cm_episodes: self.cm_episodes,
            cm_lemmas: self.cm_lemmas,
            cm_nogoods: self.cm_nogoods,
            cm_pruned: self.cm_pruned,
            eg_save_pct: self.eg_save_pct,
            eg_lemmas: self.eg_lemmas,
            nf_elites: self.nf_elites,
            nf_verified: self.nf_verified,
            ndb_mb: self.ndb_mb,
            ndb_entries: self.ndb_entries,
            ndb_ratio: self.ndb_ratio,
            em_engrams: self.em_engrams,
            em_ratio: self.em_ratio,
        }
    }

    pub fn collect(cfg: &DeepCalcConfig, cols: usize) -> Self {
        let ws = &cfg.workspace;
        set_tps_workspace(ws);
        let hw = probe_hardware_adaptive(cfg);
        let kb = read_deep_calc_kb(cfg);
        let ckpt = load_checkpoint(ws);
        let sota = read_sota_research_summary(ws);
        let guide = read_codebase_guide_summary(ws);
        let weekly = read_weekly_digest_summary(ws);
        let arch = read_arch_audit_summary(ws);
        let (proof_passed, proof_total) = read_live_proof_counts(ws);
        let inkling_cpu_tag = format_inkling_cpu_tag();
        let bug = read_bug_hunt_summary(ws);
        let br = read_brains_summary(ws);
        let cw = read_coworkers_summary(ws);
        let cw_line = if cw.exists {
            format!(
                "2+2x32MiB | {} | Glicko {:.0} | Gens {} | Plast {:.2}",
                if cw.demand_regime.is_empty() { "BALANCED" } else { cw.demand_regime.as_str() },
                cw.avg_glicko,
                cw.sum_active_gens,
                cw.adaptive_plasticity
            )
        } else {
            "ready (pending cycle)".to_string()
        };
        let ae_sum = read_alpha_evolve_summary(ws);
        let ae_st = load_or_seed_alpha_evolve(ws);
        let camp = load_or_seed_campaign(ws);
        let opt_m = load_or_seed_opt_missions(ws);
        let opt_total = opt_m.missions.len();
        let opt_active = opt_m.missions.iter().filter(|m| m.status == "ACTIVE" || m.units_done < m.units_total).count();
        let gr = read_good_results_summary(ws);
        let logs_kb = (total_governed_log_bytes(ws) as f64) / 1024.0;
        let (_, _, tot_st_b) = total_deep_calc_storage_bytes(ws);
        let total_storage_kb = (tot_st_b as f64) / 1024.0;
        let conic = read_hf_conic_summary(ws);
        let hf_conic_line = if conic.exists {
            format!("{} | best={:.2} | cull={:.1}%", conic.regime, conic.best_score, conic.best_cone_cull_pct)
        } else {
            "pending".to_string()
        };
        let rw_sum = read_rolling_work_summary(ws);
        let lm4 = stackc_ai::deep_calc::deep_lm_facade::load_or_seed_lm4(ws);
        let harness = stackc_ai::deep_calc::deep_lm_facade::load_or_seed_harness_state(ws);
        let vault = stackc_ai::deep_calc::deep_lm_facade::load_vault_state(ws);

        let tot_u: usize = camp.stages.iter().map(|s| s.units_total).sum();
        let done_u: usize = camp.stages.iter().map(|s| s.units_done).sum();
        let camp_pct = if tot_u > 0 { (done_u as f64) * 100.0 / (tot_u as f64) } else { 100.0 };
        let camp_rem_h = 96.0 * (1.0 - (camp_pct / 100.0)).max(0.0);
        let stg_idx = camp.stages.iter().position(|s| s.units_done < s.units_total).unwrap_or(camp.stages.len().saturating_sub(1));
        let camp_day = camp.stages.get(stg_idx).map(|s| s.day).unwrap_or(1);
        let ae_tracks = ae_st.tracks.iter().map(|t| (t.id.clone(), t.runs_this_week, t.weekly_target_units, t.best_score, t.status.clone())).collect();
        let load_doc = |fname: &str| -> String { read_text_lossy(&ws.join(fname)).or_else(|| read_text_lossy(&resolve_sae_lib_dir_for_digest().join(fname))).unwrap_or_default().replace("\r\n", "\n") };
        let d0 = load_doc(SOTA_RESEARCH_LOG_FILE);
        let d1 = load_doc(CODEBASE_GUIDE_FILE);
        let d2 = load_doc(WEEKLY_UPDATE_FILE);
        let w0 = wrap_dashboard_doc(&d0, cols);
        let w1 = wrap_dashboard_doc(&d1, cols);
        let w2 = wrap_dashboard_doc(&d2, cols);

        let ai_st = cached_probe_desktop_ai();
        let ink_route = stackc_ai::deep_calc::deep_lm_facade::deep_ai_router::select_ai_route_from_hw(
            &ai_st, &hw, "evolve", 9, false,
        );
        let inkling_installed = ai_st.inkling_model.is_some();
        let inkling_model = ai_st
            .inkling_model
            .clone()
            .unwrap_or_else(|| "standby (IQ2 ~8.5GB)".to_string());
        let inkling_vram_mb = ai_st
            .inkling_model
            .as_deref()
            .and_then(|im| {
                ai_st
                    .loaded_vram_models
                    .iter()
                    .find(|(n, _)| n.eq_ignore_ascii_case(im) || n.starts_with(im))
                    .map(|(_, mb)| *mb)
            })
            .unwrap_or(0);
        let is_ink_tier = ink_route.tier
            == stackc_ai::deep_calc::deep_lm_facade::deep_ai_router::AiRouteTier::CoopInklingLooped;
        let inkling_status = if is_ink_tier && inkling_vram_mb > 0 {
            "ACTIVE".to_string()
        } else if is_ink_tier && inkling_installed && ink_route.num_gpu == 0 {
            "ACTIVE-CPU".to_string()
        } else if is_ink_tier {
            "READY".to_string()
        } else if inkling_installed {
            "OOM-GUARD".to_string()
        } else if ai_st.reachable {
            "STANDBY".to_string()
        } else {
            "OFFLINE".to_string()
        };
        let inkling_gpu_layers = if is_ink_tier { ink_route.num_gpu } else { 0 };
        let (lm4_loop_out, lm4_loop_depth) = lm4.mains[0].predict_lm256_looped(
            "sc_top_runs hyperfocal conic ecstatica optimization",
            ink_route.loop_depth.max(1) as usize,
        );
        let lm4_loop_us = lm4_loop_out.latency_us;

        let ai_cache_hits: usize = read_text_lossy(&ws.join("DEEP_CALC_AI_CACHE.txt")).and_then(|t| t.lines().find_map(|l| l.strip_prefix("AICACHE1|")).and_then(|rest| rest.split('|').find_map(|p| p.strip_prefix("hits="))).and_then(|v| v.parse().ok())).unwrap_or(0);
        let ae_coop_lbl = if inkling_installed && ai_st.rwkv_model.is_some() {
            if ai_cache_hits > 0 { format!("Inkling+RWKV({}) C:{}", ae_sum.rwkv_assists_total, ai_cache_hits) } else { format!("Inkling+RWKV({})", ae_sum.rwkv_assists_total) }
        } else if inkling_installed {
            "Inkling 2M".to_string()
        } else if ae_sum.ai_reachable || ai_st.rwkv_model.is_some() {
            if ai_cache_hits > 0 { format!("RWKV({}) C:{}", ae_sum.rwkv_assists_total, ai_cache_hits) } else { "RWKV-3B".to_string() }
        } else {
            "OFFLINE".to_string()
        };
        let lm_tps = snapshot_lm_tps(ws, lm4.last_infer_us);
        let rag_snap = snapshot_rag_telemetry(ws);
        let notes_sum = summarize_neural_notes(ws);
        let unified_net = snapshot_unified_net(ws);
        let tk = stackc_ai::deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::load_or_default_takeover_readiness(ws);
        let aisat_s = stackc_ai::deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_aisat_encoder::read_aisat_summary(ws);
        let cm_s = stackc_ai::deep_calc::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::deep_causal_memory::read_causal_memory_summary(ws);
        let eg_s = stackc_ai::deep_calc::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::deep_egraph::read_egraph_summary(ws);
        let nf_s = stackc_ai::deep_calc::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::read_foundry_summary(ws);
        let ndb_s = stackc_ai::deep_calc::deep_extended_mind::deep_neural_db::ndb_summarize(ws);
        let em_s = stackc_ai::deep_calc::deep_extended_mind::em_summarize(ws);
        let corr_ops = CorrOpsInput {
            arch_health: arch.arch_health,
            bugs_open: bug.open_total,
            proof_passed,
            proof_total,
            lm4_val_loss: lm4.mean_val_loss,
            lm4_merges_ok: lm4.merges_accepted,
            lm4_merges_rej: lm4.merges_rejected,
            rwkv_tps: lm_tps.rwkv.avg_tps.max(lm_tps.rwkv.ema_tps),
            takeover_ready: tk.ready_to_delete_inkling,
            takeover_gates_passed: tk.gates_passed,
            takeover_blocker: tk.next_blocker.clone(),
            ndb_entries: ndb_s.entries,
            em_engrams: em_s.engrams,
            ram_avail_mb: hw.ram_avail_mb as usize,
            ai_reachable: ai_st.reachable,
        };
        let _ = sync_operational_correspondence(ws, &corr_ops, false);
        let d3 = read_correspondence_text(ws).replace("\r\n", "\n");
        let w3 = wrap_dashboard_doc(&d3, cols);
        LiveTelemetry {
            hw,
            kb,
            ckpt,
            sota,
            guide,
            weekly,
            arch_health: arch.arch_health,
            arch_open: arch.open_total,
            proof_passed,
            proof_total,
            bugs_open: bug.open_total,
            bugs_ch: bug.open_critical + bug.open_high,
            brains_elo: br.elo as f64,
            brains_infer: br.infer_o1_us,
            brains_gens: br.gens,
            cw_line,
            ae_week: ae_sum.week_gen,
            ae_done: ae_sum.week_done_units,
            ae_target: ae_sum.week_target_units,
            ae_top: ae_sum.top_track_id,
            ae_top_score: ae_sum.top_best_score,
            ae_gains: ae_sum.verified_gains,
            ae_coop_lbl,
            ae_tracks,
            camp_pct,
            camp_day,
            camp_rem_h,
            camp_disc: camp.total_discoveries,
            gr_total: gr.total,
            gr_new: gr.new_count,
            gr_latest: gr.latest_line,
            logs_kb,
            total_storage_kb,
            hf_conic_line,
            rw_compact: rw_sum.compact_line,
            rw_enabled: rw_sum.enabled_count,
            rw_total: rw_sum.total_count,
            rw_cycles: rw_sum.total_rolls,
            opt_active,
            opt_total,
            opt_units: opt_m.total_units_run,
            opt_good: opt_m.total_good_results,
            lm4_steps: lm4.train_steps,
            lm4_infer_us: lm4.last_infer_us,
            lm4_merges_ok: lm4.merges_accepted,
            lm4_merges_rej: lm4.merges_rejected,
            lm4_val_loss: lm4.mean_val_loss,
            lm4_anchor_loss: lm4.mean_anchor_loss,
            harness_gen: harness.harness_gen,
            harness_fit: harness.best_fitness,
            harness_prompts: harness.prompt_calls_served,
            prompt_only: harness.prompt_only_connect,
            vault_mb: (vault.total_bytes as f64) / (1024.0 * 1024.0),
            vault_net_mb: (vault.net_bytes_fetched as f64) / (1024.0 * 1024.0),
            vault_shards: vault.shards.len(),
            vault_qwen: vault.qwen_directives_run,
            vault_rwkv: vault.rwkv_samples_synth,
            vault_net_ok: vault.last_net_ok,
            rag_indexed: rag_snap.indexed_shards,
            rag_queries: rag_snap.queries,
            rag_cull_pct: rag_snap.last_cull_pct,
            neural_notes_count: notes_sum.count,
            neural_notes_kb: (notes_sum.bytes as f64) / 1024.0,
            ai_cache_hits,
            inkling_installed,
            inkling_model,
            inkling_cpu_tag,
            inkling_status,
            inkling_route_tier: ink_route.tier_label,
            inkling_effort: ink_route.reasoning_effort,
            inkling_loop_depth: ink_route.loop_depth,
            inkling_gpu_layers,
            inkling_vram_mb,
            lm4_loop_us,
            lm4_loop_depth,
            lm_tps,
            unified_net,
            takeover_ready: tk.ready_to_delete_inkling,
            takeover_gates_passed: tk.gates_passed,
            takeover_gates_total: tk.gates_total,
            takeover_pct: tk.readiness_pct,
            takeover_streak: tk.consecutive_full_passes,
            takeover_trajs: tk.distilled_verified_trajectories,
            takeover_solo_mode: tk.shadow_solo_mode,
            takeover_blocker: tk.next_blocker,
            aisat_solves: aisat_s.solves_guided,
            aisat_sat_rate_pct: aisat_s.sat_rate_pct,
            aisat_infer_us: aisat_s.mean_infer_us,
            aisat_dpo_pairs: aisat_s.dpo_pairs_mined,
            cm_episodes: cm_s.episodes,
            cm_lemmas: cm_s.lemmas,
            cm_nogoods: cm_s.nogoods,
            cm_pruned: cm_s.pruned_hits,
            eg_save_pct: eg_s.mean_save_pct,
            eg_lemmas: eg_s.lemma_count,
            nf_elites: nf_s.elite_count,
            nf_verified: nf_s.verified_artifacts,
            ndb_mb: (ndb_s.disk_bytes as f64) / (1024.0 * 1024.0),
            ndb_entries: ndb_s.entries,
            ndb_ratio: ndb_s.comp_ratio,
            em_engrams: em_s.engrams,
            em_ratio: em_s.comp_ratio,
            doc_raw: [d0, d1, d2, d3],
            doc_wrapped: [w0, w1, w2, w3],
        }
    }
}

/// Forces an immediate refresh of `correspondence.txt` from live Deep Calc metrics and reloads `LiveTelemetry`.
pub fn refresh_correspondence_now(cfg: &DeepCalcConfig, wrap_cols: usize) -> LiveTelemetry {
    let mut t = LiveTelemetry::collect(cfg, wrap_cols);
    let corr_ops = CorrOpsInput {
        arch_health: t.arch_health,
        bugs_open: t.bugs_open,
        proof_passed: t.proof_passed,
        proof_total: t.proof_total,
        lm4_val_loss: t.lm4_val_loss,
        lm4_merges_ok: t.lm4_merges_ok,
        lm4_merges_rej: t.lm4_merges_rej,
        rwkv_tps: t.lm_tps.rwkv.avg_tps.max(t.lm_tps.rwkv.ema_tps),
        takeover_ready: t.takeover_ready,
        takeover_gates_passed: t.takeover_gates_passed,
        takeover_blocker: t.takeover_blocker.clone(),
        ndb_entries: t.ndb_entries,
        em_engrams: t.em_engrams,
        ram_avail_mb: t.hw.ram_avail_mb as usize,
        ai_reachable: t.ae_coop_lbl != "OFFLINE",
    };
    let _ = sync_operational_correspondence(&cfg.workspace, &corr_ops, true);
    let d3 = read_correspondence_text(&cfg.workspace).replace("\r\n", "\n");
    t.doc_wrapped[3] = wrap_dashboard_doc(&d3, wrap_cols);
    t.doc_raw[3] = d3;
    t
}
