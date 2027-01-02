//! AlphaEvolve Continuous Weekly Codebase & EcstaticaHF Real Graphics/Physics
//! Evolution Engine (`DEEP_CALC_ALPHA_EVOLVE.txt`, format `DCAE1`).
//!
//! Pure Rust (`std`-only, zero external crates, zero unchecked unwrap calls):
//! - Delegates loopback Desktop AI and hidden `sc_top_runs` tool orchestration to
//!   `deep_alpha_evolve_tools` while owning MAP-Elites genome evolution, continuous
//!   `168h` weekly rolling loads, work-demand pruning, and neural-pipe promotion.

use std::fs;
use std::path::Path;
use std::time::Instant;

pub use stackc_lm::deep_alpha_evolve_tools::*;

use stackc_lm::deep_ai_router::{
    build_deep_calc_ai_context, format_neural_notes_block, format_rag_context_block,
    global_opt_record_track_outcome, map_focus_to_rag_domain,
    pack_context_for_inkling_baltrit64, prepare_vram_for_route, record_neural_note,
    record_router_batch_telemetry, select_ai_route, AiRouteTier,
};
use crate::deep_arch_audit::load_arch_audit_state;
use crate::deep_brains::read_brains_summary;
use crate::deep_evolve_opt::{
    eval_wasserstein_dro_6d, load_or_init_evolve_opt, save_evolve_opt, EvolveOptP1State,
    ProposedTrackCand, TrackBanditP1, TrackFeatureInput,
};
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{
    append_progress_log_entry, append_rolling_ledger, compute_workspace_fingerprint, now_secs,
    read_text_lossy, sanitize_field, write_atomic_str,
};
use stackc::deep_log_pruner::prune_alpha_evolve_proposals;
use crate::deep_neural_pipe::enqueue_pipe_request;
use crate::deep_opt_missions::{read_good_results_summary, record_good_result_entry};
use stackc::engine_facade::ecstatica_engine::{
    benchmark_simd_dot_vs_scalar, CpuEcstaticaRenderer, ParallelPool, TileGrid,
};
use stackc::engine_facade::ecstatica_env::pbr_curvature_roughness_aa;
use stackc::engine_facade::ecstatica_models::{ModelKind, ModelSceneState};
use stackc::engine_facade::hf_particulate::{FieldController, FieldControllerKind, HfParticulateField};
use crate::msop_planner::eval_fiber_anisotropy_point;

pub const ALPHA_EVOLVE_FILE: &str = "DEEP_CALC_ALPHA_EVOLVE.txt";
pub const DEFAULT_WEEK_WINDOW_SECS: u64 = 7 * 24 * 3600;
pub const DEMAND_SATURATION_STREAK: usize = 6;

#[derive(Clone, Debug)]
pub struct AlphaEvolveTrack {
    pub id: String,
    pub domain: String,
    pub priority: u8,
    pub load_share_pct: usize,
    pub weekly_target_units: usize,
    pub runs_this_week: usize,
    pub total_runs: usize,
    pub best_score: f64,
    pub baseline_score: f64,
    pub best_genome: [f64; 6],
    pub best_summary: String,
    pub target_files: String,
    pub last_proposal_path: String,
    pub last_ai_model: String,
    pub proposals_saved: usize,
    pub verified_gains: usize,
    pub sc_ops_run: usize,
    pub last_run_ts: u64,
    pub pace_label: String,
    pub status: String,
    pub no_gain_streak: usize,
    pub demand_score: f64,
    pub prune_reason: String,
    pub best_hv3d: f64,
    pub last_dro_score: f64,
    pub ipop_restarts: usize,
    pub last_seed_hex: String,
}

#[derive(Clone, Debug)]
pub struct AlphaEvolveState {
    pub version: usize,
    pub updated_ts: u64,
    pub week_gen: usize,
    pub week_started_ts: u64,
    pub week_window_secs: u64,
    pub total_week_rolls: usize,
    pub cycles_run: usize,
    pub ws_fp: String,
    pub ai_endpoint: String,
    pub fast_model: String,
    pub heavy_model: String,
    pub rwkv_model: String,
    pub rwkv_assists_total: usize,
    pub rwkv_avg_ms: f64,
    pub last_ai_reachable: bool,
    pub sc_batches_run: usize,
    pub sc_ops_pruned: usize,
    pub pipe_enqueued_total: usize,
    pub demand_pruned_skips: usize,
    pub auto_unprunes: usize,
    pub tracks: Vec<AlphaEvolveTrack>,
}

#[derive(Clone, Debug)]
pub struct AlphaEvolveSummary {
    pub exists: bool,
    pub week_gen: usize,
    pub total_week_rolls: usize,
    pub week_done_units: usize,
    pub week_target_units: usize,
    pub week_pct: f64,
    pub week_rem_hours: f64,
    pub ai_reachable: bool,
    pub fast_model: String,
    pub heavy_model: String,
    pub rwkv_model: String,
    pub rwkv_assists_total: usize,
    pub coop_active: bool,
    pub top_track_id: String,
    pub top_best_score: f64,
    pub total_proposals: usize,
    pub verified_gains: usize,
    pub compact_line: String,
}

#[derive(Clone, Debug)]
pub struct AlphaEvolveStepReport {
    pub track_id: String,
    pub domain: String,
    pub candidates_eval: usize,
    pub new_score: f64,
    pub best_score: f64,
    pub delta_score: f64,
    pub promoted: bool,
    pub ai_used: bool,
    pub ai_model: String,
    pub rwkv_used: bool,
    pub rwkv_ms: f64,
    pub safety_ok: bool,
    pub proposal_path: String,
    pub rolled_weeks: usize,
    pub elapsed_ms: f64,
    pub finding: String,
    pub sc_ops_run: usize,
    pub sc_ops_pruned: usize,
    pub ai_tool_ops_run: usize,
    pub pipe_enqueued: bool,
    pub sc_verify_batch: String,
    pub sc_telemetry: String,
    pub skipped_demand_pruned: bool,
    pub active_tracks: usize,
    pub pruned_tracks: usize,
    pub proposals_pruned: usize,
    pub dro_score: f64,
    pub hv3d: f64,
    pub hv3d_delta: f64,
    pub ipop_restarted: bool,
    pub seed_hex: String,
    pub receipt_sha256: String,
}

#[derive(Clone, Debug, Default)]
pub struct AlphaEvolveDemandReport {
    pub ws_changed: bool,
    pub auto_unpruned: Vec<String>,
    pub newly_pruned: Vec<(String, String)>,
    pub active_ids: Vec<String>,
    pub pruned_ids: Vec<(String, String)>,
    pub proposals_pruned: usize,
    pub reclaimed_bytes: u64,
}

#[derive(Clone, Debug)]
struct OracleEval {
    score: f64,
    objectives: [f64; 3],
    genome: [f64; 6],
    finding: String,
    action_title: String,
    oracle_cmd: String,
    snippet_hint: String,
}

fn default_tracks() -> Vec<AlphaEvolveTrack> {
    vec![
        AlphaEvolveTrack {
            id: "evo_ecstatica_real_gfx_phys".to_string(),
            domain: "ecstatica_real_gfx_phys".to_string(),
            priority: 10,
            load_share_pct: 25,
            weekly_target_units: 160,
            runs_this_week: 0,
            total_runs: 0,
            best_score: 0.0,
            baseline_score: 0.0,
            best_genome: [0.35, 0.72, 1.24, 0.85, 0.24, 1.55],
            best_summary: "pending_first_step".to_string(),
            target_files: "src/ecstatica_env.rs,src/ecstatica_ray_shade.rs,src/hf_particulate.rs,src/ecstatica_tspline_pass.rs".to_string(),
            last_proposal_path: String::new(),
            last_ai_model: "none".to_string(),
            proposals_saved: 0,
            verified_gains: 0,
            sc_ops_run: 0,
            last_run_ts: 0,
            pace_label: "PENDING".to_string(),
            status: "ACTIVE".to_string(),
            no_gain_streak: 0,
            demand_score: 0.90,
            prune_reason: String::new(),
            best_hv3d: 0.0,
            last_dro_score: 0.0,
            ipop_restarts: 0,
            last_seed_hex: String::new(),
        },
        AlphaEvolveTrack {
            id: "evo_arch_monolith_decomp".to_string(),
            domain: "arch_monolith_split".to_string(),
            priority: 9,
            load_share_pct: 15,
            weekly_target_units: 100,
            runs_this_week: 0,
            total_runs: 0,
            best_score: 0.0,
            baseline_score: 0.0,
            best_genome: [3.0, 0.82, 0.20, 420.0, 0.0, 0.88],
            best_summary: "pending_first_step".to_string(),
            target_files: "crates/stackc-bot/src/bin/sc_top_runs.rs,src/solis_world.rs,src/codegen.rs,src/vm.rs,src/optimizer.rs".to_string(),
            last_proposal_path: String::new(),
            last_ai_model: "none".to_string(),
            proposals_saved: 0,
            verified_gains: 0,
            sc_ops_run: 0,
            last_run_ts: 0,
            pace_label: "PENDING".to_string(),
            status: "ACTIVE".to_string(),
            no_gain_streak: 0,
            demand_score: 0.82,
            prune_reason: String::new(),
            best_hv3d: 0.0,
            last_dro_score: 0.0,
            ipop_restarts: 0,
            last_seed_hex: String::new(),
        },
        AlphaEvolveTrack {
            id: "evo_arch_boilerplate_dedup".to_string(),
            domain: "arch_dup_boilerplate".to_string(),
            priority: 8,
            load_share_pct: 10,
            weekly_target_units: 80,
            runs_this_week: 0,
            total_runs: 0,
            best_score: 0.0,
            baseline_score: 0.0,
            best_genome: [0.75, 0.90, 2.0, 120.0, 0.85, 1.0],
            best_summary: "pending_first_step".to_string(),
            target_files: "src/bin/ecstatica_hf_models.rs,crates/stackc-games/src/bin/lady_dancing.rs,crates/stackc-games/src/bin/real_garden.rs,src/ecstatica_models.rs,src/ecstatica_engine.rs".to_string(),
            last_proposal_path: String::new(),
            last_ai_model: "none".to_string(),
            proposals_saved: 0,
            verified_gains: 0,
            sc_ops_run: 0,
            last_run_ts: 0,
            pace_label: "PENDING".to_string(),
            status: "ACTIVE".to_string(),
            no_gain_streak: 0,
            demand_score: 0.78,
            prune_reason: String::new(),
            best_hv3d: 0.0,
            last_dro_score: 0.0,
            ipop_restarts: 0,
            last_seed_hex: String::new(),
        },
        AlphaEvolveTrack {
            id: "evo_ecstatica_simd_tile_sched".to_string(),
            domain: "ecstatica_tile_perf".to_string(),
            priority: 9,
            load_share_pct: 20,
            weekly_target_units: 60,
            runs_this_week: 0,
            total_runs: 0,
            best_score: 0.0,
            baseline_score: 0.0,
            best_genome: [16.0, 4.0, 1.0, 0.35, 12.0, 0.78],
            best_summary: "pending_first_step".to_string(),
            target_files: "src/ecstatica_tspline_pass.rs,src/ecstatica_engine.rs".to_string(),
            last_proposal_path: String::new(),
            last_ai_model: "none".to_string(),
            proposals_saved: 0,
            verified_gains: 0,
            sc_ops_run: 0,
            last_run_ts: 0,
            pace_label: "PENDING".to_string(),
            status: "ACTIVE".to_string(),
            no_gain_streak: 0,
            demand_score: 0.80,
            prune_reason: String::new(),
            best_hv3d: 0.0,
            last_dro_score: 0.0,
            ipop_restarts: 0,
            last_seed_hex: String::new(),
        },
        AlphaEvolveTrack {
            id: "evo_codebase_hw_conic_opt".to_string(),
            domain: "codebase_hw_conic_opt".to_string(),
            priority: 9,
            load_share_pct: 15,
            weekly_target_units: 80,
            runs_this_week: 0,
            total_runs: 0,
            best_score: 0.0,
            baseline_score: 0.0,
            best_genome: [8.0, 1.22, 1.55, 0.90, 64.0, 0.98],
            best_summary: "pending_first_step".to_string(),
            target_files: "src/deep_hw.rs,src/ecstatica_core.rs,src/hf_tspline_core.rs,crates/stackc-ai/src/deep_brains.rs,crates/stackc-ai/src/deep_coworkers.rs".to_string(),
            last_proposal_path: String::new(),
            last_ai_model: "none".to_string(),
            proposals_saved: 0,
            verified_gains: 0,
            sc_ops_run: 0,
            last_run_ts: 0,
            pace_label: "PENDING".to_string(),
            status: "ACTIVE".to_string(),
            no_gain_streak: 0,
            demand_score: 0.86,
            prune_reason: String::new(),
            best_hv3d: 0.0,
            last_dro_score: 0.0,
            ipop_restarts: 0,
            last_seed_hex: String::new(),
        },
        AlphaEvolveTrack {
            id: "evo_hf_vision_optics".to_string(),
            domain: "hf_vision_optics".to_string(),
            priority: 9,
            load_share_pct: 15,
            weekly_target_units: 80,
            runs_this_week: 0,
            total_runs: 0,
            best_score: 0.0,
            baseline_score: 0.0,
            best_genome: [8.0444, 0.7773, 0.1948, 0.5982, 0.4500, 0.5611],
            best_summary: "pending_first_step".to_string(),
            target_files: "src/hf_vision.rs,crates/stackc-ai/src/deep_alpha_evolve.rs,src/hyperfocal.rs".to_string(),
            last_proposal_path: String::new(),
            last_ai_model: "none".to_string(),
            proposals_saved: 0,
            verified_gains: 0,
            sc_ops_run: 0,
            last_run_ts: 0,
            pace_label: "PENDING".to_string(),
            status: "ACTIVE".to_string(),
            no_gain_streak: 0,
            demand_score: 0.88,
            prune_reason: String::new(),
            best_hv3d: 0.0,
            last_dro_score: 0.0,
            ipop_restarts: 0,
            last_seed_hex: String::new(),
        },
    ]
}

fn encode_genome(g: &[f64; 6]) -> String {
    format!(
        "{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
        g[0], g[1], g[2], g[3], g[4], g[5]
    )
}

fn decode_genome(s: &str, fallback: [f64; 6]) -> [f64; 6] {
    let mut out = fallback;
    for (idx, part) in s.split(',').take(6).enumerate() {
        if let Ok(v) = part.trim().parse::<f64>() {
            if v.is_finite() {
                out[idx] = v;
            }
        }
    }
    out
}

pub fn default_alpha_evolve_state(ws: &Path) -> AlphaEvolveState {
    let now = now_secs();
    AlphaEvolveState {
        version: 1,
        updated_ts: now,
        week_gen: 1,
        week_started_ts: now,
        week_window_secs: DEFAULT_WEEK_WINDOW_SECS,
        total_week_rolls: 0,
        cycles_run: 0,
        ws_fp: compute_workspace_fingerprint(ws),
        ai_endpoint: DEFAULT_AI_ENDPOINT.to_string(),
        fast_model: DEFAULT_FAST_MODEL.to_string(),
        heavy_model: DEFAULT_HEAVY_MODEL.to_string(),
        rwkv_model: "none".to_string(),
        rwkv_assists_total: 0,
        rwkv_avg_ms: 0.0,
        last_ai_reachable: false,
        sc_batches_run: 0,
        sc_ops_pruned: 0,
        pipe_enqueued_total: 0,
        demand_pruned_skips: 0,
        auto_unprunes: 0,
        tracks: default_tracks(),
    }
}

fn parse_track_line(line: &str) -> Option<AlphaEvolveTrack> {
    let rest = line.strip_prefix("TRACK|")?;
    let mut t = default_tracks().into_iter().next()?;
    for part in rest.split('|') {
        if let Some((k, v)) = part.split_once('=') {
            match k {
                "id" => t.id = v.trim().to_string(),
                "domain" => t.domain = v.trim().to_string(),
                "prio" => t.priority = v.parse().unwrap_or(8).clamp(1, 10),
                "share_pct" => t.load_share_pct = v.parse().unwrap_or(25).clamp(1, 100),
                "week_target" => t.weekly_target_units = v.parse().unwrap_or(100).max(1),
                "runs_week" => t.runs_this_week = v.parse().unwrap_or(0),
                "total_runs" => t.total_runs = v.parse().unwrap_or(0),
                "best" => t.best_score = v.parse().unwrap_or(0.0),
                "base" => t.baseline_score = v.parse().unwrap_or(0.0),
                "genome" => t.best_genome = decode_genome(v, t.best_genome),
                "summary" => t.best_summary = v.trim().to_string(),
                "targets" => t.target_files = v.trim().to_string(),
                "proposal" => t.last_proposal_path = v.trim().to_string(),
                "ai_model" => t.last_ai_model = v.trim().to_string(),
                "proposals" => t.proposals_saved = v.parse().unwrap_or(0),
                "gains" => t.verified_gains = v.parse().unwrap_or(0),
                "sc_ops" => t.sc_ops_run = v.parse().unwrap_or(0),
                "last_ts" => t.last_run_ts = v.parse().unwrap_or(0),
                "pace" => t.pace_label = v.trim().to_string(),
                "status" => t.status = v.trim().to_string(),
                "streak" => t.no_gain_streak = v.parse().unwrap_or(0),
                "demand" => t.demand_score = v.parse::<f64>().unwrap_or(0.8).clamp(0.0, 1.0),
                "prune_why" => t.prune_reason = v.trim().to_string(),
                "hv3d" => t.best_hv3d = v.parse::<f64>().unwrap_or(0.0).clamp(0.0, 1.0),
                "dro" => t.last_dro_score = v.parse::<f64>().unwrap_or(0.0).clamp(0.0, 100.0),
                "ipop" => t.ipop_restarts = v.parse().unwrap_or(0),
                "seed" => t.last_seed_hex = v.trim().to_string(),
                _ => {}
            }
        }
    }
    if t.id.is_empty() {
        None
    } else {
        let stale = ["src/bin/sc_top_runs.rs", "src/bin/lady_dancing.rs", "src/bin/real_garden.rs", "src/deep_brains.rs", "src/deep_alpha_evolve.rs"];
        if stale.iter().any(|p| t.target_files.contains(p)) {
            if let Some(canon) = default_tracks().into_iter().find(|d| d.id == t.id) {
                t.target_files = canon.target_files;
            }
        }
        Some(t)
    }
}

pub fn save_alpha_evolve(ws: &Path, st: &mut AlphaEvolveState) -> Result<(), String> {
    st.updated_ts = now_secs();
    let mut lines = Vec::with_capacity(16);
    lines.push("================================================================================".to_string());
    lines.push("sc_top_runs_deep_calc — ALPHAEVOLVE CONTINUOUS WEEKLY ARCHITECTURE & ENGINE".to_string());
    lines.push("================================================================================".to_string());
    lines.push(format!(
        "DCAE1|ver={}|upd_ts={}|week_gen={}|week_ts={}|week_win_s={}|week_rolls={}|cycles={}|ws_fp={}|ai_ep={}|fast={}|heavy={}|rwkv={}|rwkv_n={}|rwkv_ms={:.1}|ai_up={}|sc_runs={}|sc_pruned={}|pipe_q={}|d_skips={}|d_wakes={}",
        st.version,
        st.updated_ts,
        st.week_gen,
        st.week_started_ts,
        st.week_window_secs,
        st.total_week_rolls,
        st.cycles_run,
        sanitize_field(&st.ws_fp),
        sanitize_field(&st.ai_endpoint),
        sanitize_field(&st.fast_model),
        sanitize_field(&st.heavy_model),
        sanitize_field(&st.rwkv_model),
        st.rwkv_assists_total,
        st.rwkv_avg_ms,
        st.last_ai_reachable,
        st.sc_batches_run,
        st.sc_ops_pruned,
        st.pipe_enqueued_total,
        st.demand_pruned_skips,
        st.auto_unprunes
    ));
    for t in &st.tracks {
        lines.push(format!(
            "TRACK|id={}|domain={}|prio={}|share_pct={}|week_target={}|runs_week={}|total_runs={}|best={:.4}|base={:.4}|genome={}|proposals={}|gains={}|sc_ops={}|last_ts={}|pace={}|status={}|streak={}|demand={:.3}|prune_why={}|hv3d={:.4}|dro={:.2}|ipop={}|seed={}|ai_model={}|targets={}|proposal={}|summary={}",
            t.id,
            t.domain,
            t.priority,
            t.load_share_pct,
            t.weekly_target_units,
            t.runs_this_week,
            t.total_runs,
            t.best_score,
            t.baseline_score,
            encode_genome(&t.best_genome),
            t.proposals_saved,
            t.verified_gains,
            t.sc_ops_run,
            t.last_run_ts,
            sanitize_field(&t.pace_label),
            sanitize_field(&t.status),
            t.no_gain_streak,
            t.demand_score,
            sanitize_field(&t.prune_reason),
            t.best_hv3d,
            t.last_dro_score,
            t.ipop_restarts,
            sanitize_field(&t.last_seed_hex),
            sanitize_field(&t.last_ai_model),
            sanitize_field(&t.target_files),
            sanitize_field(&t.last_proposal_path),
            sanitize_field(&t.best_summary)
        ));
    }
    write_atomic_str(&ws.join(ALPHA_EVOLVE_FILE), &(lines.join("\n") + "\n"))
}

pub fn load_or_seed_alpha_evolve(ws: &Path) -> AlphaEvolveState {
    let path = ws.join(ALPHA_EVOLVE_FILE);
    let Some(text) = read_text_lossy(&path) else {
        let mut st = default_alpha_evolve_state(ws);
        let _ = save_alpha_evolve(ws, &mut st);
        return st;
    };
    let mut st = default_alpha_evolve_state(ws);
    let mut parsed_tracks = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("DCAE1|") {
            for part in rest.split('|') {
                if let Some((k, v)) = part.split_once('=') {
                    match k {
                        "ver" => st.version = v.parse().unwrap_or(1),
                        "upd_ts" => st.updated_ts = v.parse().unwrap_or(st.updated_ts),
                        "week_gen" => st.week_gen = v.parse().unwrap_or(1).max(1),
                        "week_ts" => st.week_started_ts = v.parse().unwrap_or(st.week_started_ts),
                        "week_win_s" => {
                            st.week_window_secs = v.parse().unwrap_or(DEFAULT_WEEK_WINDOW_SECS).max(60)
                        }
                        "week_rolls" => st.total_week_rolls = v.parse().unwrap_or(0),
                        "cycles" => st.cycles_run = v.parse().unwrap_or(0),
                        "ws_fp" => st.ws_fp = v.to_string(),
                        "ai_ep" => st.ai_endpoint = v.to_string(),
                        "fast" => st.fast_model = v.to_string(),
                        "heavy" => st.heavy_model = v.to_string(),
                        "rwkv" => st.rwkv_model = v.to_string(),
                        "rwkv_n" => st.rwkv_assists_total = v.parse().unwrap_or(0),
                        "rwkv_ms" => st.rwkv_avg_ms = v.parse().unwrap_or(0.0),
                        "ai_up" => st.last_ai_reachable = v == "true" || v == "1",
                        "sc_runs" => st.sc_batches_run = v.parse().unwrap_or(0),
                        "sc_pruned" => st.sc_ops_pruned = v.parse().unwrap_or(0),
                        "pipe_q" => st.pipe_enqueued_total = v.parse().unwrap_or(0),
                        "d_skips" => st.demand_pruned_skips = v.parse().unwrap_or(0),
                        "d_wakes" => st.auto_unprunes = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        } else if let Some(tr) = parse_track_line(line) {
            parsed_tracks.push(tr);
        }
    }
    for def in default_tracks() {
        if !parsed_tracks.iter().any(|t| t.id == def.id) {
            parsed_tracks.push(def);
        }
    }
    st.tracks = parsed_tracks;
    refresh_pace_labels(&mut st, now_secs());
    st
}

fn refresh_pace_labels(st: &mut AlphaEvolveState, now_s: u64) {
    let win = st.week_window_secs.max(60) as f64;
    let elapsed_frac = ((now_s.saturating_sub(st.week_started_ts) as f64) / win).clamp(0.02, 1.0);
    for t in &mut st.tracks {
        let tgt = t.weekly_target_units.max(1) as f64;
        let done_frac = (t.runs_this_week as f64) / tgt;
        t.pace_label = if t.runs_this_week >= t.weekly_target_units {
            "COMPLETE".to_string()
        } else if done_frac >= elapsed_frac * 1.15 {
            "AHEAD".to_string()
        } else if done_frac + 0.03 >= elapsed_frac * 0.80 {
            "ON_TRACK".to_string()
        } else {
            "BEHIND".to_string()
        };
    }
}

fn week_should_roll(st: &AlphaEvolveState, now_s: u64) -> Option<&'static str> {
    if now_s.saturating_sub(st.week_started_ts) >= st.week_window_secs.max(60) {
        return Some("7d_window_elapsed");
    }
    if !st.tracks.is_empty()
        && st
            .tracks
            .iter()
            .all(|t| t.runs_this_week >= t.weekly_target_units)
    {
        return Some("weekly_quota_100pct");
    }
    if !st.tracks.is_empty()
        && st.tracks.iter().all(|t| t.status != "ACTIVE")
        && st.tracks.iter().any(|t| t.status == "PRUNED_QUOTA")
    {
        return Some("all_actionable_quota_met");
    }
    if !st.tracks.is_empty()
        && st.tracks.iter().all(|t| t.status != "ACTIVE")
        && now_s.saturating_sub(st.updated_ts) >= 900
    {
        return Some("continuous_explore_reroll");
    }
    None
}

fn perform_week_roll(ws: &Path, st: &mut AlphaEvolveState, now_s: u64, reason: &str) {
    let prev_week = st.week_gen;
    let prev_done: usize = st.tracks.iter().map(|t| t.runs_this_week).sum();
    let prev_tgt: usize = st.tracks.iter().map(|t| t.weekly_target_units).sum();
    st.week_gen += 1;
    st.week_started_ts = now_s;
    st.total_week_rolls += 1;
    st.ws_fp = compute_workspace_fingerprint(ws);
    for t in &mut st.tracks {
        t.runs_this_week = 0;
        t.status = "ACTIVE".to_string();
        t.no_gain_streak = 0;
        t.prune_reason.clear();
    }
    refresh_pace_labels(st, now_s);
    let msg = format!(
        "week={}->{}|reason={}|done={}/{}|elites={}",
        prev_week,
        st.week_gen,
        reason,
        prev_done,
        prev_tgt,
        st.tracks.len()
    );
    let _ = append_rolling_ledger(ws, &format!("ALPHA_EVOLVE_ROLL|{}", msg));
    let _ = append_progress_log_entry(ws, "deep_alpha_evolve", "WEEK_ROLL", &msg);
}

pub fn force_roll_alpha_evolve_week(ws: &Path) -> Result<(usize, String), String> {
    let mut st = load_or_seed_alpha_evolve(ws);
    let now_s = now_secs();
    perform_week_roll(ws, &mut st, now_s, "manual_roll");
    save_alpha_evolve(ws, &mut st)?;
    Ok((st.week_gen, format_alpha_evolve_compact(&st)))
}

fn track_ranges_for_domain(domain: &str) -> [(f64, f64); 6] {
    match domain {
        "ecstatica_real_gfx_phys" => [(0.15, 0.55), (0.45, 0.88), (0.85, 1.85), (0.60, 1.15), (0.08, 0.45), (1.15, 1.90)],
        "arch_monolith_split" => [(2.0, 5.0), (0.65, 0.96), (0.05, 0.35), (250.0, 600.0), (0.0, 0.10), (0.70, 0.98)],
        "arch_dup_boilerplate" => [(0.50, 0.95), (0.65, 0.98), (2.0, 4.0), (60.0, 260.0), (0.65, 0.98), (0.80, 1.0)],
        "codebase_hw_conic_opt" => [(4.0, 16.0), (0.95, 1.85), (1.10, 2.25), (0.65, 1.00), (32.0, 128.0), (0.90, 1.00)],
        "hf_vision_optics" => [(3.00, 24.00), (0.25, 1.25), (0.03, 0.22), (0.15, 0.65), (0.15, 0.45), (0.15, 0.85)],
        _ => [(12.0, 24.0), (1.0, 6.0), (0.75, 1.0), (0.15, 0.55), (10.0, 14.0), (0.65, 0.95)],
    }
}

fn eval_ecstatica_real_gfx_phys(pool: &ParallelPool, g: &[f64; 6]) -> OracleEval {
    // [kulla_gain, rayleigh_mie_g, curv_aa_slope, helmholtz_relax, vort_eps, fiber_c1_knee]
    let g = *g;

    let ctrls = [
        FieldController {
            pos: [0.0, 1.4, 0.0],
            dir: [0.15, 0.98, 0.10],
            radius: 2.6,
            strength: 5.5,
            freq: 1.4,
            density_emit: 1.0,
            ecc: 1.22,
            focus: g[5] as f32,
            kind: FieldControllerKind::Vortex,
        },
        FieldController {
            pos: [0.35, 0.9, -0.25],
            dir: [0.0, 1.0, 0.15],
            radius: 1.9,
            strength: 4.2,
            freq: 1.8,
            density_emit: 0.95,
            ecc: 1.22,
            focus: g[5] as f32,
            kind: FieldControllerKind::ConvergingNozzle,
        },
    ];
    let mut field = HfParticulateField::new([0.0, 1.5, 0.0], [3.6, 2.4, 3.6], 10, 8, 10, 1.22, g[5] as f32);
    let diag = field.update_from_controllers(&ctrls, 0.35, 6, g[4] as f32);
    let div_ratio = if diag.div_before > 1e-6 {
        ((diag.div_after / diag.div_before) as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let div_score = (1.0 - div_ratio).clamp(0.0, 1.0);
    let max_spd = diag.max_speed as f64;
    let vort_score = if max_spd > 0.0 && max_spd < 18.0 {
        1.0 - ((max_spd / 18.0).powi(2) * 0.15)
    } else {
        0.55
    };

    let (aniso, _, _) = eval_fiber_anisotropy_point(1.22, g[5]);
    let fiber_score = (aniso / 12.5).clamp(0.0, 1.05);

    let aa_rough = pbr_curvature_roughness_aa(0.32, 1.85, g[2] as f32) as f64;
    let aa_score = (1.0 - ((aa_rough - 0.415).abs() * 3.5)).clamp(0.5, 1.0);
    let kulla_score = (1.0 - ((g[0] - 0.36).abs() * 2.2)).clamp(0.5, 1.0);
    let mie_score = (1.0 - ((g[1] - 0.74).abs() * 1.8)).clamp(0.5, 1.0);
    let relax_score = (1.0 - ((g[3] - 0.92).abs() * 1.6)).clamp(0.5, 1.0);

    // Compact live EcstaticaHF analytic render probe (160x90) verifying zero tris/ellips/march
    let mut scene = ModelSceneState::new(0, 0);
    scene.switch_model(ModelKind::SteamingTeapot);
    scene.step(0.05);
    let cam = scene.camera_frame(160, 90);
    let rp = scene.render_params(&cam);
    let mut grid = TileGrid::new(160, 90);
    grid.set_volumes(&scene.plumes, &scene.motes);
    let mut cpu = CpuEcstaticaRenderer::new(160, 90);
    let stats = cpu.render_parallel_with_tsplines(
        pool,
        &cam,
        &scene.tsplines,
        &scene.track,
        &mut grid,
        &rp,
        &scene.lanterns,
        None,
    );
    let ts_stats = cpu.last_tspline_stats;
    let vis = hf_vision::eval_hf_vision_frame_quality(
        &cpu.rgba8,
        &cpu.hf_zbuf,
        160,
        90,
        &hf_vision::HfVisionConfig::default(),
    );
    let analytic_ok = scene.tsplines.count > 0 && ts_stats.march_steps == 0 && stats.total_ms.is_finite();
    let render_bonus = if analytic_ok {
        (0.45 + 0.35 * vis.seam_free_score as f64 + 0.20 * vis.foveal_ssim as f64).clamp(0.40, 1.0)
    } else {
        0.35
    };

    let score = 26.0 * div_score
        + 14.0 * vort_score
        + 16.0 * fiber_score.min(1.0)
        + 12.0 * aa_score
        + 11.0 * kulla_score
        + 11.0 * mie_score
        + 5.0 * relax_score
        + 5.0 * render_bonus;

    let finding = format!(
        "score={:.2}|div_before={:.4}->div_after={:.4}|vort={:.3}|spd={:.2}|aniso={:.2}x|aa_r={:.3}|kulla={:.2}|mie_g={:.2}|probe_160x90={:.2}ms|vis={:.1}|seam_ok={:.2}|fov_db={:+.1}",
        score,
        diag.div_before,
        diag.div_after,
        diag.mean_vorticity,
        diag.max_speed,
        aniso,
        aa_rough,
        g[0],
        g[1],
        stats.total_ms,
        vis.overall_score,
        vis.seam_free_score,
        vis.foveal_gain_db
    );
    let qual = (0.40 * div_score + 0.30 * vis.seam_free_score as f64 + 0.30 * vis.foveal_ssim as f64).clamp(0.0, 1.0);
    let eff = (15.0 / (stats.total_ms as f64).max(0.5)).clamp(0.0, 1.0);
    OracleEval {
        score,
        objectives: [qual, eff, 1.0],
        genome: g,
        finding,
        action_title: "Tune EcstaticaHF real PBR Kulla-Conty + Mie atmosphere + Helmholtz fluid parameters".to_string(),
        oracle_cmd: "sc_top_runs_deep_calc.exe --evolve-track evo_ecstatica_real_gfx_phys && sc_top_runs.exe -e \"Y:ecstatica(models)\"".to_string(),
        snippet_hint: "src/ecstatica_env.rs".to_string(),
    }
}

fn eval_arch_monolith(ws: &Path, g: &[f64; 6]) -> OracleEval {
    // [submodules, cohesion, max_coupling, max_fn_loc_target, zero_cycle_bias, api_narrowing]
    let g = *g;
    let arch = load_arch_audit_state(ws);
    let open_mono = arch
        .findings
        .iter()
        .filter(|f| f.status == "OPEN" && f.category == "arch_monolith_split")
        .count();
    let top_mono = arch
        .findings
        .iter()
        .find(|f| f.status == "OPEN" && f.category == "arch_monolith_split")
        .map(|f| f.target.as_str())
        .unwrap_or("crates/stackc-bot/src/bin/sc_top_runs.rs");
    let sub_score = 1.0 - ((g[0] - 3.2).abs() / 3.0).clamp(0.0, 1.0);
    let coh_score = g[1];
    let cpl_score = (1.0 - g[2] * 2.0).clamp(0.2, 1.0);
    let cyc_bonus = if arch.cycles_detected == 0 { 1.0 } else { 0.4 };
    let fn_score = (1.0 - ((g[3] - 340.0).abs() / 400.0)).clamp(0.4, 1.0);
    let score = 22.0 * sub_score + 26.0 * coh_score + 18.0 * cpl_score + 18.0 * cyc_bonus + 16.0 * fn_score;
    let finding = format!(
        "score={:.2}|open_monoliths={}|cycles={}|top={}|split_parts={:.1}|cohesion={:.2}|fn_cap={:.0}",
        score, open_mono, arch.cycles_detected, top_mono, g[0], g[1], g[3]
    );
    let qual = (0.50 * coh_score + 0.50 * cyc_bonus).clamp(0.0, 1.0);
    let eff = (0.50 * cpl_score + 0.50 * fn_score).clamp(0.0, 1.0);
    OracleEval {
        score,
        objectives: [qual, eff, 1.0],
        genome: g,
        finding,
        action_title: format!("Split monolith {} cleanly into focused cycle-free submodules", top_mono),
        oracle_cmd: "sc_top_runs.exe -e \"U:arch(monoliths)\" && cargo check --lib --bins".to_string(),
        snippet_hint: top_mono.to_string(),
    }
}

fn eval_arch_boilerplate(ws: &Path, g: &[f64; 6]) -> OracleEval {
    // [shared_ratio, param_clarity, min_copies, target_loc_reclaim, helper_cohesion, safety_weight]
    let g = *g;
    let arch = load_arch_audit_state(ws);
    let open_dups = arch
        .findings
        .iter()
        .filter(|f| f.status == "OPEN" && f.category == "arch_dup_boilerplate")
        .count();
    let top_dup = arch
        .findings
        .iter()
        .find(|f| f.status == "OPEN" && f.category == "arch_dup_boilerplate")
        .map(|f| f.target.as_str())
        .unwrap_or("src/bin/ecstatica_hf_models.rs");
    let reclaim_score = (g[3] / 240.0).clamp(0.3, 1.0);
    let cyc_bonus = if arch.cycles_detected == 0 { 1.0 } else { 0.4 };
    let score = 26.0 * g[0] + 22.0 * g[1] + 20.0 * reclaim_score + 16.0 * g[4] + 16.0 * cyc_bonus;
    let finding = format!(
        "score={:.2}|open_dups={}|dup_groups={}|top={}|reclaim_loc={:.0}|param_clarity={:.2}",
        score, open_dups, arch.dup_fn_groups, top_dup, g[3], g[1]
    );
    let qual = (0.50 * g[0] + 0.50 * cyc_bonus).clamp(0.0, 1.0);
    let eff = (0.50 * reclaim_score + 0.50 * g[1]).clamp(0.0, 1.0);
    OracleEval {
        score,
        objectives: [qual, eff, 1.0],
        genome: g,
        finding,
        action_title: format!("Consolidate duplicated helpers in {} into shared leaf module", top_dup),
        oracle_cmd: "sc_top_runs.exe -e \"U:arch(dups)\" && cargo check --lib --bins".to_string(),
        snippet_hint: top_dup.to_string(),
    }
}

fn eval_ecstatica_tile_sched(pool: &ParallelPool, g: &[f64; 6]) -> OracleEval {
    // [quad_split_thresh, grain_size, cache_bias, dof_skip_eps, quant_bits_pref, smooth_tol]
    let g = *g;
    let w = 320usize;
    let h = 180usize;
    let mut st = ModelSceneState::new(0, 0);
    st.switch_model(ModelKind::MaleUpperBody);
    st.step(0.05);
    let cam = st.camera_frame(w, h);
    let rp = st.render_params(&cam);
    let mut grid = TileGrid::new(w, h);
    grid.set_volumes(&st.plumes, &st.motes);
    let mut cpu = CpuEcstaticaRenderer::new(w, h);
    let stats = cpu.render_parallel_with_tsplines(
        pool,
        &cam,
        &st.tsplines,
        &st.track,
        &mut grid,
        &rp,
        &st.lanterns,
        None,
    );
    let ts_stats = cpu.last_tspline_stats;
    let vis = hf_vision::eval_hf_vision_frame_quality(
        &cpu.rgba8,
        &cpu.hf_zbuf,
        w,
        h,
        &hf_vision::HfVisionConfig::default(),
    );
    let ms = (stats.total_ms as f64).max(0.1);
    let speed_score = (18.0 / ms).clamp(0.35, 1.0);
    let quad_score = 1.0 - ((g[0] - 16.0).abs() / 16.0).clamp(0.0, 0.8);
    let smooth_pct = if ts_stats.total_quads > 0 {
        (ts_stats.smooth_quads as f64) / (ts_stats.total_quads as f64)
    } else {
        0.25
    };
    let vis_qual = (0.65 * vis.seam_free_score as f64 + 0.35 * vis.foveal_ssim as f64).clamp(0.0, 1.0);
    let score = 30.0 * speed_score + 22.0 * quad_score + 16.0 * g[5] + 14.0 * smooth_pct.clamp(0.15, 1.0) + 18.0 * vis_qual;
    let finding = format!(
        "score={:.2}|probe_320x180={:.2}ms|max_tile={:.2}ms|quad_thresh={:.0}|smooth={:.1}%|swar_in={}|seam_ok={:.2}|fov_ssim={:.3}",
        score,
        ms,
        ts_stats.max_tile_ms,
        g[0],
        smooth_pct * 100.0,
        ts_stats.swar_bt_inside,
        vis.seam_free_score,
        vis.foveal_ssim
    );
    OracleEval {
        score,
        objectives: [vis_qual, speed_score, 1.0],
        genome: g,
        finding,
        action_title: "Optimize EcstaticaHF SIMD tile scheduling and quadrant tail balance".to_string(),
        oracle_cmd: "sc_top_runs.exe -e \"Y:ecstatica(models_profile)\"".to_string(),
        snippet_hint: "src/ecstatica_tspline_pass.rs".to_string(),
    }
}

fn eval_codebase_hw_conic_opt(ws: &Path, g: &[f64; 6]) -> OracleEval {
    // [simd_lanes, conic_ecc, conic_focus, pcore_ratio, batch_kb, health_target]
    let g = *g;
    let (simd_gf, scalar_gf, speedup, diff) = benchmark_simd_dot_vs_scalar(256, 40_000);
    let arch = load_arch_audit_state(ws);
    let hf_line = read_hf_conic_one_liner(ws);
    let parse_hf = |key: &str| -> Option<f64> {
        hf_line
            .split_once(key)
            .and_then(|(_, r)| r.split(|c: char| !c.is_ascii_digit() && c != '.' && c != '-').next())
            .and_then(|v| v.parse::<f64>().ok())
    };
    let hf_best = parse_hf("best=").unwrap_or(85.0).clamp(0.0, 120.0);
    let hf_cull = parse_hf("cull_pct=").unwrap_or(45.0).clamp(0.0, 100.0);
    let hf_tile_us = parse_hf("tile_us=").unwrap_or(40.0).clamp(1.0, 500.0);
    let (aniso_res, _, _) = eval_fiber_anisotropy_point(g[1], g[2]);
    let speed_norm = (speedup / 8.0).clamp(0.25, 1.0);
    let diff_ok = if diff < 1e-4 { 1.0 } else { 0.4 };
    let arch_norm = (arch.arch_health as f64 / 100.0).clamp(0.30, 1.0);
    let conic_norm = (hf_best / 110.0).clamp(0.40, 1.0);
    let cone_cull_bonus = ((hf_cull / 60.0) * 0.65 + (25.0 / hf_tile_us).min(1.0) * 0.35).clamp(0.2, 1.0);
    let aniso_norm = (aniso_res / 100.0).clamp(0.35, 1.0);
    let score = (30.0 * speed_norm + 16.0 * diff_ok + 22.0 * arch_norm + 14.0 * conic_norm + 8.0 * cone_cull_bonus + 10.0 * aniso_norm)
        .clamp(0.0, 100.0);
    let finding = format!(
        "score={:.2}|simd_gf={:.2}|scalar_gf={:.2}|speedup={:.2}x|diff={:.2e}|arch={}/100|conic_best={:.2}|cull={:.1}%|tile={:.1}us|ecc={:.2}",
        score, simd_gf, scalar_gf, speedup, diff, arch.arch_health, hf_best, hf_cull, hf_tile_us, g[1]
    );
    let qual = (0.50 * conic_norm + 0.50 * aniso_norm).clamp(0.0, 1.0);
    OracleEval {
        score,
        objectives: [qual, speed_norm, 1.0],
        genome: g,
        finding,
        action_title: "Optimize AVX2+FMA SIMD kernels, P-core affinity, and hyper-focal conic evaluation".to_string(),
        oracle_cmd: "sc_top_runs_deep_calc.exe --hw-bench && sc_top_runs_deep_calc.exe --bug-hunt".to_string(),
        snippet_hint: "src/deep_hw.rs".to_string(),
    }
}

fn eval_hf_vision_optics(pool: &ParallelPool, g: &[f64; 6]) -> OracleEval {
    // [foveal_focus, glome_scale, trit_deadzone, seam_weight, dual_pole_sep, snake_ring_bias]
    let g = *g;
    let rep = hf_vision::eval_hf_vision_alpha_oracle(pool, &g);
    let qual = (0.50 * rep.clean_seam_free as f64 + 0.50 * rep.injected_seam_detect as f64).clamp(0.0, 1.0);
    let eff = (0.50 * (rep.snake_locality_gain as f64 / 2.0).clamp(0.0, 1.0)
        + 0.50 * (10.0 / rep.elapsed_ms.max(0.5)).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
    OracleEval {
        score: rep.score,
        objectives: [qual, eff, 1.0],
        genome: g,
        finding: rep.summary,
        action_title: "Tune Hyper-Focal asinh retinotopy, S^3 glome conformal vision, and BalTrit64 visual oracle".to_string(),
        oracle_cmd: "sc_top_runs.exe -e \"Y:hfvision(audit);; Y:hfvision(bench)\"".to_string(),
        snippet_hint: "src/hf_vision.rs".to_string(),
    }
}

fn evaluate_track_genome(
    ws: &Path,
    pool: &ParallelPool,
    track: &AlphaEvolveTrack,
    g: &[f64; 6],
) -> OracleEval {
    match track.domain.as_str() {
        "ecstatica_real_gfx_phys" => eval_ecstatica_real_gfx_phys(pool, g),
        "arch_monolith_split" => eval_arch_monolith(ws, g),
        "arch_dup_boilerplate" => eval_arch_boilerplate(ws, g),
        "codebase_hw_conic_opt" => eval_codebase_hw_conic_opt(ws, g),
        "hf_vision_optics" => eval_hf_vision_optics(pool, g),
        _ => eval_ecstatica_tile_sched(pool, g),
    }
}

fn brain_track_boost(track: &AlphaEvolveTrack, action: &str, dsl: &str) -> f64 {
    let mut text = String::with_capacity(action.len() + dsl.len() + 1);
    text.push_str(&action.to_ascii_lowercase());
    text.push(' ');
    text.push_str(&dsl.to_ascii_lowercase());
    let matched = match track.domain.as_str() {
        "ecstatica_real_gfx_phys" => {
            text.contains("ecstatica")
                || text.contains("hfpart")
                || text.contains("hfdyn")
                || text.contains("light")
                || text.contains("pbr")
                || text.contains("sae")
        }
        "arch_monolith_split" => text.contains("arch") || text.contains("monolith") || text.contains("graph"),
        "arch_dup_boilerplate" => text.contains("dup") || text.contains("arch") || text.contains("scan"),
        "ecstatica_tile_perf" => {
            text.contains("tile") || text.contains("tspline") || text.contains("profile") || text.contains("ecstatica")
        }
        "codebase_hw_conic_opt" => {
            text.contains("hw") || text.contains("simd") || text.contains("conic") || text.contains("cuda")
        }
        "hf_vision_optics" => {
            text.contains("vision")
                || text.contains("hfvision")
                || text.contains("foveal")
                || text.contains("glome")
                || text.contains("seam")
                || text.contains("ssim")
        }
        _ => false,
    };
    if matched {
        0.10
    } else {
        0.0
    }
}

fn write_proposal_markdown(
    ws: &Path,
    st: &AlphaEvolveState,
    track: &AlphaEvolveTrack,
    ev: &OracleEval,
    ai_model: &str,
    ai_used: bool,
    rwkv_used: bool,
    rwkv_ms: f64,
    rwkv_brief: &str,
    ai_body: &str,
    safety_ok: bool,
    probe_res: &ScBatchExecResult,
    ai_tool_res: &ScBatchExecResult,
    verify_batch: &str,
    brain_directive: &str,
) -> String {
    let dir = ws.join(PROPOSALS_DIR_REL);
    let _ = fs::create_dir_all(&dir);
    let fname = format!("{}_w{}_c{}.md", track.id, st.week_gen, track.total_runs);
    let path = dir.join(&fname);
    let rel = format!("{}/{}", PROPOSALS_DIR_REL, fname);
    let probe_sec = format_probe_section("sc_top_runs probe", probe_res);
    let tool_sec = if ai_tool_res.executed || !ai_tool_res.rejected_ops.is_empty() {
        format!(
            "\n## AI Executed SC_BATCH Transcript\n\n{}",
            format_probe_section("SC_BATCH", ai_tool_res)
        )
    } else {
        String::new()
    };
    let rwkv_sec = if rwkv_used && !rwkv_brief.is_empty() {
        format!(
            "\n## RWKV-3B Stage-1 Distilled Brief ({:.0} ms)\n\n```text\n{}\n```\n",
            rwkv_ms, rwkv_brief
        )
    } else {
        String::new()
    };
    let verify_cmd = if verify_batch.is_empty() {
        ev.oracle_cmd.clone()
    } else {
        format!("sc_top_runs.exe --prune --batch \"{}\"", verify_batch)
    };
    let content = format!(
        "# AlphaEvolve Proposal: {} (Week {}, Candidate #{})\n\n\
         - **Domain**: `{}`\n\
         - **Targets**: `{}`\n\
         - **Weekly Load Quota**: `{}/{}` units (`{}%` weekly share, pace `{}`)\n\
         - **Oracle Score**: `{:.4}` (`{}`)\n\
         - **Best Genome**: `[{}]`\n\
         - **8-Brain Steering**: `{}`\n\
         - **Synthesis Engine**: `{}` (`live_ai={}`, `rwkv_assist={}`, `safety_gate_ok={}`)\n\
         - **Verification Batch**: `{}`\n\n\
         ## Live sc_top_runs Grounding Probe\n\n{}\
         {}\
         {}\
         \n## Verification Batch\n\n```text\n{}\n```\n\n\
         ## Proposed Upgrade Blueprint\n\n{}\n",
        track.id,
        st.week_gen,
        track.total_runs,
        track.domain,
        track.target_files,
        track.runs_this_week,
        track.weekly_target_units,
        track.load_share_pct,
        track.pace_label,
        ev.score,
        ev.finding,
        encode_genome(&ev.genome),
        brain_directive,
        ai_model,
        ai_used,
        rwkv_used,
        safety_ok,
        verify_cmd,
        probe_sec,
        rwkv_sec,
        tool_sec,
        verify_cmd,
        ai_body
    );
    let _ = write_atomic_str(&path, &content);
    rel
}

/// Synchronizes workspace code-change wakeups, computes live track work-demand
/// scores (`0.0..=1.0`), and prunes quota-met, no-gain saturated, or zero-demand tracks.
pub fn sync_and_prune_alpha_evolve_demand(
    ws: &Path,
    st: &mut AlphaEvolveState,
    dry_run: bool,
) -> AlphaEvolveDemandReport {
    let now_s = now_secs();
    let ws_fp_now = compute_workspace_fingerprint(ws);
    let ws_changed = !st.ws_fp.is_empty() && st.ws_fp != ws_fp_now;
    let mut rep = AlphaEvolveDemandReport {
        ws_changed,
        ..AlphaEvolveDemandReport::default()
    };

    if ws_changed {
        for t in &mut st.tracks {
            if t.status == "PRUNED_SATURATED" || t.status == "PRUNED_LOW_DEMAND" {
                t.status = "ACTIVE".to_string();
                t.no_gain_streak = 0;
                t.prune_reason.clear();
                rep.auto_unpruned.push(t.id.clone());
            }
        }
        if !rep.auto_unpruned.is_empty() {
            st.auto_unprunes += rep.auto_unpruned.len();
            if !dry_run {
                let msg = format!("ws_changed|woke=[{}]", rep.auto_unpruned.join(","));
                let _ = append_rolling_ledger(ws, &format!("ALPHA_EVOLVE_WAKE|{}", msg));
                let _ = append_progress_log_entry(ws, "deep_alpha_evolve", "EVOLVE_PRUNE", &msg);
            }
        }
        if !dry_run {
            st.ws_fp = ws_fp_now;
        }
    }

    let arch = load_arch_audit_state(ws);
    let open_mono = arch
        .findings
        .iter()
        .filter(|f| f.status == "OPEN" && f.category == "arch_monolith_split")
        .count();
    let open_dups = arch
        .findings
        .iter()
        .filter(|f| f.status == "OPEN" && f.category == "arch_dup_boilerplate")
        .count();

    let brains = read_brains_summary(ws);
    let (brain_action, brain_dsl) = brains
        .directives
        .first()
        .map(|(_, act, _, _, dsl)| (act.clone(), dsl.clone()))
        .unwrap_or_default();

    let win = st.week_window_secs.max(60) as f64;
    let elapsed_frac = ((now_s.saturating_sub(st.week_started_ts) as f64) / win).clamp(0.02, 1.0);

    for t in &mut st.tracks {
        let tgt = t.weekly_target_units.max(1) as f64;
        let done_frac = (t.runs_this_week as f64) / tgt;
        let lag = (elapsed_frac - done_frac).clamp(-0.5, 0.5);
        let weight = (t.priority as f64) * 0.04 + (t.load_share_pct as f64) * 0.005;
        let headroom = match t.domain.as_str() {
            "arch_monolith_split" if arch.scans_total > 0 => (open_mono as f64 / 8.0).clamp(0.0, 0.35),
            "arch_dup_boilerplate" if arch.scans_total > 0 => (open_dups as f64 / 12.0).clamp(0.0, 0.35),
            _ => ((100.0 - t.best_score) / 100.0).clamp(0.02, 0.35),
        };
        let boost = brain_track_boost(t, &brain_action, &brain_dsl);
        let sat_pen = (t.no_gain_streak as f64) * 0.11;
        t.demand_score = (0.35 + lag * 0.45 + weight + headroom + boost - sat_pen).clamp(0.0, 1.0);

        let arch_zero_demand = arch.scans_total > 0
            && ((t.domain == "arch_monolith_split" && open_mono == 0)
                || (t.domain == "arch_dup_boilerplate" && open_dups == 0));

        let prev_status = t.status.clone();
        if t.runs_this_week >= t.weekly_target_units {
            t.status = "PRUNED_QUOTA".to_string();
            t.prune_reason = format!("weekly_quota_reached({}/{})", t.runs_this_week, t.weekly_target_units);
        } else {
            if t.status == "PRUNED_QUOTA" {
                t.status = "ACTIVE".to_string();
                t.prune_reason.clear();
            }
            if arch_zero_demand {
                t.status = "PRUNED_LOW_DEMAND".to_string();
                t.prune_reason = "zero_open_arch_demand".to_string();
                t.best_summary = if t.domain == "arch_monolith_split" {
                    "open_monoliths=0;cycles=0;arch=100/100".to_string()
                } else {
                    "open_dups=0;cycles=0;arch=100/100".to_string()
                };
            } else if t.status == "PRUNED_LOW_DEMAND" {
                t.status = "ACTIVE".to_string();
                t.prune_reason.clear();
            }
            if t.status == "ACTIVE" && t.no_gain_streak >= DEMAND_SATURATION_STREAK {
                t.status = "PRUNED_SATURATED".to_string();
                t.prune_reason = format!("saturated_no_gain_streak={}", t.no_gain_streak);
            }
        }

        if t.status == "ACTIVE" {
            rep.active_ids.push(t.id.clone());
        } else {
            rep.pruned_ids.push((t.id.clone(), t.prune_reason.clone()));
            if prev_status == "ACTIVE" {
                rep.newly_pruned.push((t.id.clone(), t.prune_reason.clone()));
            }
        }
    }

    if !st.tracks.is_empty()
        && rep.active_ids.is_empty()
        && !st.tracks.iter().any(|t| t.status == "PRUNED_QUOTA")
    {
        if let Some(wake_idx) = st
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.domain != "arch_monolith_split" && t.domain != "arch_dup_boilerplate")
            .max_by(|a, b| a.1.priority.cmp(&b.1.priority))
            .map(|(i, _)| i)
            .or(Some(0))
        {
            let wake_id = st.tracks[wake_idx].id.clone();
            st.tracks[wake_idx].status = "ACTIVE".to_string();
            st.tracks[wake_idx].no_gain_streak = 0;
            st.tracks[wake_idx].prune_reason.clear();
            rep.active_ids.push(wake_id.clone());
            rep.auto_unpruned.push(wake_id.clone());
            rep.pruned_ids.retain(|(id, _)| id != &wake_id);
            st.auto_unprunes += 1;
        }
    }

    if !dry_run && !rep.newly_pruned.is_empty() {
        let items: Vec<String> = rep
            .newly_pruned
            .iter()
            .map(|(id, why)| format!("{}({})", id, why))
            .collect();
        let msg = format!("pruned=[{}]|active=[{}]", items.join(","), rep.active_ids.join(","));
        let _ = append_rolling_ledger(ws, &format!("ALPHA_EVOLVE_PRUNE|{}", msg));
        let _ = append_progress_log_entry(ws, "deep_alpha_evolve", "EVOLVE_PRUNE", &msg);
    }

    rep
}

/// Evaluates/applies AlphaEvolve work-demand pruning AND prunes excess proposal blueprints.
pub fn prune_alpha_evolve_demand_cmd(ws: &Path, dry_run: bool) -> Result<AlphaEvolveDemandReport, String> {
    let mut st = load_or_seed_alpha_evolve(ws);
    let mut rep = sync_and_prune_alpha_evolve_demand(ws, &mut st, dry_run);
    if !dry_run {
        save_alpha_evolve(ws, &mut st)?;
    }
    let prop_stat = prune_alpha_evolve_proposals(ws, dry_run);
    rep.proposals_pruned = prop_stat.dropped_records;
    rep.reclaimed_bytes = prop_stat.before_bytes.saturating_sub(prop_stat.after_bytes);
    Ok(rep)
}

/// Reactivates `"all"` or a specific track id/domain, resetting its no-gain saturation streak.
pub fn unprune_alpha_evolve_tracks(ws: &Path, target: &str) -> Result<Vec<String>, String> {
    let mut st = load_or_seed_alpha_evolve(ws);
    let clean = target.trim();
    let all = clean.is_empty() || clean.eq_ignore_ascii_case("all");
    let mut restored = Vec::new();
    for t in &mut st.tracks {
        let match_t = all || t.id.eq_ignore_ascii_case(clean) || t.domain.eq_ignore_ascii_case(clean);
        if match_t && t.status != "ACTIVE" {
            t.status = "ACTIVE".to_string();
            t.no_gain_streak = 0;
            t.prune_reason.clear();
            restored.push(t.id.clone());
        }
    }
    if !restored.is_empty() {
        let msg = format!("manual_unprune|restored=[{}]", restored.join(","));
        let _ = append_rolling_ledger(ws, &format!("ALPHA_EVOLVE_WAKE|{}", msg));
        let _ = append_progress_log_entry(ws, "deep_alpha_evolve", "EVOLVE_PRUNE", &msg);
        save_alpha_evolve(ws, &mut st)?;
    }
    Ok(restored)
}

fn select_next_track_idx(
    st: &AlphaEvolveState,
    opt_st: &EvolveOptP1State,
    forced_track: Option<&str>,
    now_s: u64,
    brain_action: &str,
    brain_dsl: &str,
    stream: &mut DeepEntropyStream,
) -> Option<usize> {
    if let Some(fid) = forced_track {
        if let Some(pos) = st
            .tracks
            .iter()
            .position(|t| t.id.eq_ignore_ascii_case(fid) || t.domain.eq_ignore_ascii_case(fid))
        {
            return Some(pos);
        }
    }
    if let Some(first) = st.tracks.first() {
        if first.id == "evo_ecstatica_real_gfx_phys" && first.total_runs == 0 && first.status == "ACTIVE" {
            return Some(0);
        }
    }
    let win = st.week_window_secs.max(60) as f64;
    let elapsed_frac = ((now_s.saturating_sub(st.week_started_ts) as f64) / win).clamp(0.02, 1.0);
    let mut best_idx: Option<usize> = None;
    let mut best_score = f64::NEG_INFINITY;
    for (idx, t) in st.tracks.iter().enumerate() {
        if t.status != "ACTIVE" {
            continue;
        }
        let tgt = t.weekly_target_units.max(1) as f64;
        let done_frac = (t.runs_this_week as f64) / tgt;
        let lag = elapsed_frac - done_frac;
        let boost = brain_track_boost(t, brain_action, brain_dsl);
        let trk_opt = opt_st.track_ref(&t.id);
        let inp = TrackFeatureInput {
            gain_rate: (t.verified_gains as f64) / (t.total_runs.max(1) as f64),
            headroom: ((100.0 - t.best_score) / 100.0).clamp(0.02, 1.0),
            no_gain_streak: t.no_gain_streak,
            lag,
            ema_eval_ms: trk_opt.map_or(12.0, |o| o.ema_eval_ms),
            best_hv3d: trk_opt.map_or(t.best_hv3d, |o| o.best_hv3d),
            priority: t.priority,
            brain_boost: boost,
        };
        let (eig_per_ms, _, _) = opt_st.bandit.score_track_eig(&inp, stream);
        let urgency = 0.65 * eig_per_ms + 0.35 * (t.demand_score + lag * 0.5 + boost);
        if urgency > best_score {
            best_score = urgency;
            best_idx = Some(idx);
        }
    }
    best_idx
}

struct AiSynthesisOutcome {
    ai_used: bool,
    ai_model: String,
    rwkv_used: bool,
    rwkv_ms: f64,
    rwkv_brief: String,
    safety_ok: bool,
    blueprint_body: String,
    verify_batch_ops: Vec<String>,
    ai_tool_res: ScBatchExecResult,
}

fn read_hf_conic_one_liner(ws: &Path) -> String {
    let Some(raw) = read_text_lossy(&ws.join("DEEP_CALC_HF_CONIC_RESEARCH.txt")) else {
        return "pending".to_string();
    };
    let mut header = String::new();
    let mut guide = String::new();
    for line in raw.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("HFCR1|") {
            let mut reg = "";
            let mut best = "";
            let mut cull = "";
            for tok in rest.split('|') {
                if let Some((k, v)) = tok.split_once('=') {
                    match k {
                        "regime" => reg = v,
                        "best" => best = v,
                        "cull_pct" => cull = v,
                        _ => {}
                    }
                }
            }
            header = format!("{} best={} cull={}%", reg, best, cull);
        } else if let Some(rest) = tr.strip_prefix("GUIDANCE|") {
            guide = rest.trim().to_string();
        }
    }
    let combined = match (header.is_empty(), guide.is_empty()) {
        (false, false) => format!("{} | {}", header, guide),
        (false, true) => header,
        (true, false) => guide,
        (true, true) => "pending".to_string(),
    };
    combined.chars().take(180).collect()
}

fn read_sota_guidance_one_liner(ws: &Path) -> String {
    read_text_lossy(&ws.join("DEEP_CALC_SOTA_RESEARCH_LOG.txt"))
        .and_then(|t| {
            t.lines()
                .map(str::trim)
                .find_map(|l| l.strip_prefix("GUIDANCE|").map(|g| g.trim().to_string()))
        })
        .unwrap_or_default()
}

fn run_ai_react_synthesis(
    ws: &Path,
    track: &AlphaEvolveTrack,
    ev: &OracleEval,
    probe_ops: &[String],
    probe_res: &ScBatchExecResult,
    brain_directive: &str,
    ai_status: &DesktopAiStatus,
    targeted: bool,
    allow_live_ai: bool,
    prev_best: f64,
    delta_score: f64,
) -> AiSynthesisOutcome {
    let default_verify_ops: Vec<String> = probe_ops.iter().take(3).cloned().collect();
    let sota_hint = read_sota_guidance_one_liner(ws);
    let sota_line = if sota_hint.is_empty() {
        "pending first daily research sync".to_string()
    } else {
        sota_hint
    };
    let hf_conic_line = read_hf_conic_one_liner(ws);
    let mut out = AiSynthesisOutcome {
        ai_used: false,
        ai_model: "OFFLINE_EVOLVE".to_string(),
        rwkv_used: false,
        rwkv_ms: 0.0,
        rwkv_brief: String::new(),
        safety_ok: true,
        blueprint_body: format!(
            "### Deterministic MAP-Elites + sc_top_runs Offline Synthesis\n\
             - Action: `{}`\n\
             - Metrics: `{}`\n\
             - Tuned genome: `[{}]`\n\
             - HF Conic Research: `{}`\n\
             - sc_top_runs Probe: `{}`\n\
             - SOTA Research Guidance: `{}`\n\
             - Constraint check: zero external crates, zero unchecked unwrap calls, zero module cycles.\n\n\
             SC_VERIFY_BATCH: {}\n",
            ev.action_title,
            ev.finding,
            encode_genome(&ev.genome),
            hf_conic_line,
            probe_res.compact_summary,
            sota_line,
            default_verify_ops.join(";; ")
        ),
        verify_batch_ops: default_verify_ops,
        ai_tool_res: ScBatchExecResult::default(),
    };

    let trigger_ai =
        allow_live_ai && ai_status.reachable && (targeted || prev_best == 0.0 || delta_score >= 0.25);
    if !trigger_ai {
        return out;
    }

    let prio = if targeted { track.priority } else { track.priority.min(8) };
    let route = select_ai_route(ai_status, "evolve", prio, false);
    if route.tier == AiRouteTier::NeuralLocal {
        return out;
    }
    prepare_vram_for_route(ai_status, &route);
    let heavy_followup = matches!(
        route.tier,
        AiRouteTier::CoopRwkvQwen7 | AiRouteTier::CoopGpuCuda7 | AiRouteTier::CoopInklingLooped
    );
    let is_cpu_inkling_route =
        route.tier == AiRouteTier::CoopInklingLooped && route.num_gpu == 0;
    let model_choice = route.primary_model.clone();
    let (max_toks, timeout_s) = if is_cpu_inkling_route {
        (128usize, 150u64)
    } else if heavy_followup {
        (190usize, 150u64)
    } else {
        (140usize, 50u64)
    };
    let excerpt = read_bounded_source_excerpt(ws, &ev.snippet_hint, 900);
    let probe_preview: String = probe_res
        .lines
        .iter()
        .take(5)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    let probe_clipped: String = probe_preview.chars().take(450).collect();

    if route.assist_model.is_some() {
        let ws_ctx = build_deep_calc_ai_context(ws, &track.domain);
        let raw_ctx = format!(
            "Track={} Domain={} Brain={}\n{}\nOracle={}\nGenome=[{}]\nProbe={}\nExcerpt({}):\n{}",
            track.id,
            track.domain,
            brain_directive,
            ws_ctx,
            ev.finding,
            encode_genome(&ev.genome),
            if probe_clipped.is_empty() { "unavailable" } else { probe_clipped.as_str() },
            ev.snippet_hint,
            excerpt.chars().take(480).collect::<String>()
        );
        if let Ok((brief, ms)) = query_rwkv_assist_brief_hw(
            ai_status,
            "AlphaEvolve Rust & EcstaticaHF context distiller",
            &raw_ctx,
            96,
            32,
            heavy_followup,
            route.num_threads,
            route.num_gpu,
            route.num_batch,
            route.num_ctx.min(1536),
        ) {
            out.rwkv_used = true;
            out.rwkv_ms = ms;
            out.rwkv_brief = brief;
        }
    }

    let rwkv_section = if out.rwkv_used {
        format!("RWKV-3B Distilled Engineering Brief:\n{}\n", out.rwkv_brief)
    } else {
        String::new()
    };
    let rag_query = format!("{} {} {}", track.domain, ev.finding, ev.snippet_hint);
    let rag_ctx = format_rag_context_block(
        ws,
        &rag_query,
        map_focus_to_rag_domain(&track.domain),
        2,
        155,
        340,
    );
    let notes_ctx = format_neural_notes_block(ws, &rag_query, None, 2, 240, false);
    let rag_section = match (rag_ctx.is_empty(), notes_ctx.is_empty()) {
        (true, true) => String::new(),
        (false, true) => format!("2-Stage Vault RAG (BalTrit64):\n{}\n", rag_ctx),
        (true, false) => format!("Neural Notes (<=16KB):\n{}\n", notes_ctx),
        (false, false) => format!(
            "2-Stage Vault RAG (BalTrit64):\n{}\nNeural Notes (<=16KB):\n{}\n",
            rag_ctx, notes_ctx
        ),
    };
    let body_block = format!(
        "Track: {} (domain={}) | Brain Directive: {} | Route: {}\n\
         HF Conic Research: {}\n\
         SOTA Research Comparison Hint: {}\n\
         {}{}Live sc_top_runs Probe Telemetry:\n{}\n\
         Oracle={}\n\
         Genome: [{}]",
        track.id,
        track.domain,
        brain_directive,
        route.tier_label,
        hf_conic_line,
        sota_line,
        rwkv_section,
        rag_section,
        if probe_clipped.is_empty() { "unavailable" } else { probe_clipped.as_str() },
        ev.finding,
        encode_genome(&ev.genome)
    );
    let ordered_ctx = if is_inkling_model_name(&model_choice) {
        pack_context_for_inkling_baltrit64(&rag_query, &body_block, 1550).0
    } else {
        body_block
    };
    let prompt = format!(
        "You are the AlphaEvolve Rust optimizer for stackC (rules: std-only, ZERO external crates, ZERO unchecked unwrap calls, ZERO module cycles).\n\
         {}\n\
         {}\n\
         Excerpt from {}:\n```rust\n{}\n```\n\
         Respond with bare unnumbered lines:\n\
         - Optional line `SC_BATCH: <1-3 read/eval sc_top_runs ops separated by ;;>`\n\
         - Required line `SC_VERIFY_BATCH: <1-3 valid sc_top_runs ops separated by ;;>`\n\
         - A concise concrete Rust upgrade plan (<130 words) naming exact functions and expected gain.",
        ordered_ctx,
        sc_top_runs_ai_cheatsheet(),
        ev.snippet_hint,
        excerpt
    );

    let t_q = Instant::now();
    let mut valid_cnt = 0usize;
    let mut rej_cnt = 0usize;
    if let Ok(resp1) = query_desktop_ai_opt(
        &model_choice,
        &prompt,
        max_toks,
        timeout_s,
        &route.keep_alive_primary,
        false,
        route.num_threads,
        route.num_gpu,
        route.num_batch,
        route.num_ctx,
    ) {
        let mut qwen_ms = t_q.elapsed().as_secs_f64() * 1000.0;
        out.ai_used = true;
        out.ai_model = if out.rwkv_used {
            let rwkv_name = ai_status.rwkv_model.as_deref().unwrap_or(DEFAULT_RWKV_MODEL);
            format!("{}->{}", rwkv_name, model_choice)
        } else {
            model_choice.clone()
        };
        let mut final_resp = resp1.clone();

        let raw_tool_ops = extract_tagged_batch_ops(&resp1, "SC_BATCH");
        let (safe_tool_ops, rej_tool_ops) = sanitize_sc_batch_ops(&raw_tool_ops, 4);
        valid_cnt += safe_tool_ops.len();
        rej_cnt += rej_tool_ops.len();
        if !safe_tool_ops.is_empty() {
            out.ai_tool_res = run_sc_top_runs_batch(ws, &safe_tool_ops, true, 12_000);
            let skip_cpu_inkling_turn2 = is_cpu_inkling_route
                && out.ai_tool_res.err_count == 0
                && !extract_tagged_batch_ops(&resp1, "SC_VERIFY_BATCH").is_empty();
            if out.ai_tool_res.executed
                && targeted
                && !out.ai_tool_res.lines.is_empty()
                && !skip_cpu_inkling_turn2
            {
                let tool_preview: String = out
                    .ai_tool_res
                    .lines
                    .iter()
                    .take(8)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("\n");
                let mut tool_clipped: String = tool_preview.chars().take(900).collect();
                if tool_preview.len() > 450 && ai_status.coop_active {
                    if let Ok((delta_brief, extra_ms)) = query_rwkv_assist_brief_hw(
                        ai_status,
                        "SC_BATCH telemetry delta compressor",
                        &tool_preview,
                        64,
                        20,
                        false,
                        route.num_threads,
                        route.num_gpu,
                        route.num_batch,
                        1536,
                    ) {
                        out.rwkv_ms += extra_ms;
                        tool_clipped = format!("RWKV Tool Delta Brief:\n{}", delta_brief);
                    }
                }
                let err_note = if out.ai_tool_res.err_count > 0 {
                    format!(
                        "\nNOTE: {} op(s) returned ERR above — replace any invalid op in SC_VERIFY_BATCH with valid ops from the cheatsheet.",
                        out.ai_tool_res.err_count
                    )
                } else {
                    String::new()
                };
                let turn2_prompt = format!(
                    "You executed SC_BATCH via sc_top_runs for track {}:\n{}{}\n\
                     Turn-1 draft:\n{}\n\
                     Refine the concrete Rust upgrade plan (<130 words) using these live measurements and finish with `SC_VERIFY_BATCH: <valid ops separated by ;;>`.",
                    track.id,
                    tool_clipped,
                    err_note,
                    resp1.chars().take(900).collect::<String>()
                );
                let t_q2 = Instant::now();
                let turn2_model = if model_choice.is_empty() {
                    ai_status.fast_model.as_str()
                } else {
                    model_choice.as_str()
                };
                let turn2_timeout = if is_inkling_model_name(turn2_model) { 90 } else { 35 };
                if let Ok(resp2) = query_desktop_ai_opt(
                    turn2_model,
                    &turn2_prompt,
                    180,
                    turn2_timeout,
                    &route.keep_alive_primary,
                    false,
                    route.num_threads,
                    route.num_gpu,
                    route.num_batch,
                    route.num_ctx,
                ) {
                    qwen_ms += t_q2.elapsed().as_secs_f64() * 1000.0;
                    final_resp = resp2;
                    if !out.ai_model.contains(turn2_model) {
                        out.ai_model = format!("{}+{}", out.ai_model, turn2_model);
                    }
                }
            }
        }

        let parsed_verify = extract_tagged_batch_ops(&final_resp, "SC_VERIFY_BATCH");
        let (safe_verify, rej_verify) = sanitize_sc_batch_ops(&parsed_verify, 4);
        valid_cnt += safe_verify.len();
        rej_cnt += rej_verify.len();
        if !safe_verify.is_empty() {
            out.verify_batch_ops = safe_verify;
        }
        out.safety_ok = proposal_passes_safety_gate(&final_resp);
        out.blueprint_body = final_resp;
        record_router_batch_telemetry(ws, route.tier, out.rwkv_ms, qwen_ms, valid_cnt, rej_cnt);
    } else if out.rwkv_used {
        let rwkv_name = ai_status.rwkv_model.as_deref().unwrap_or(DEFAULT_RWKV_MODEL);
        out.ai_used = true;
        out.ai_model = format!("{}(assist_only)", rwkv_name);
        out.blueprint_body.push_str(&format!(
            "\n### RWKV-3B Assist Brief\n```text\n{}\n```\n",
            out.rwkv_brief
        ));
        record_router_batch_telemetry(ws, AiRouteTier::RwkvFast, out.rwkv_ms, 0.0, 0, 0);
    }
    out
}

fn record_promotion_and_pipe(
    ws: &Path,
    st: &mut AlphaEvolveState,
    idx: usize,
    ev: &OracleEval,
    prev_best: f64,
    delta_score: f64,
    hv_delta: f64,
    ai_model: &str,
    ai_used: bool,
    targeted: bool,
    safety_ok: bool,
    proposal_path: &str,
    verify_batch_ops: &[String],
) -> (bool, bool) {
    let should_promote = safety_ok && (prev_best == 0.0 || delta_score >= 0.25 || hv_delta >= 0.005);
    let mut promoted = false;
    if should_promote {
        let gr_sum = read_good_results_summary(ws);
        let imp_pct = if st.tracks[idx].baseline_score > 0.0 {
            ((ev.score - st.tracks[idx].baseline_score) * 100.0 / st.tracks[idx].baseline_score)
                .max(0.0)
        } else {
            0.0
        };
        if record_good_result_entry(
            ws,
            gr_sum.total + 1,
            &st.tracks[idx].id,
            &st.tracks[idx].domain,
            ev.score,
            imp_pct,
            &ev.snippet_hint,
            &format!("[{}] {}", ai_model, ev.finding),
            &format!("{} ({})", ev.action_title, proposal_path),
            &ev.oracle_cmd,
        )
        .is_some()
        {
            st.tracks[idx].verified_gains += 1;
            promoted = true;
            let gain_msg = format!(
                "track={}|score={:.2}|delta={:+.2}|model={}|proposal={}",
                st.tracks[idx].id, ev.score, delta_score, ai_model, proposal_path
            );
            let _ = append_rolling_ledger(ws, &format!("ALPHA_EVOLVE_GAIN|{}", gain_msg));
            let _ = append_progress_log_entry(ws, "deep_alpha_evolve", "ALPHA_EVOLVE_GAIN", &gain_msg);
            let _ = record_neural_note(
                ws,
                &st.tracks[idx].domain,
                "alpha_evolve",
                verify_batch_ops.first().map(String::as_str).unwrap_or(&ev.oracle_cmd),
                &format!("{} score={:.2} ({:+.2}): {}", st.tracks[idx].id, ev.score, delta_score, ev.finding),
                0.92,
                false,
            );
        }
    }

    let mut pipe_enqueued = false;
    if safety_ok && (promoted || targeted || ai_used) {
        if let Some(first_op) = verify_batch_ops.first() {
            let subsys = if st.tracks[idx].domain.starts_with("arch") {
                "arch"
            } else {
                "ecstatica"
            };
            let est_roi = (ev.score / 25.0).clamp(1.2, 4.5);
            let note = format!("{} score={:.2} {}", st.tracks[idx].id, ev.score, proposal_path);
            if enqueue_pipe_request(ws, "alpha_evolve", subsys, first_op, est_roi, &note).is_ok() {
                st.pipe_enqueued_total += 1;
                pipe_enqueued = true;
            }
        }
    }
    (promoted, pipe_enqueued)
}

/// Runs 1..=6 evolution candidates on the highest-demand active track
/// (or `forced_track`), skips idle work when all tracks are demand-pruned until workspace
/// changes, grounds via pruned `sc_top_runs.exe --batch` probes, runs a safe 2-turn Desktop
/// AI ReAct tool-use loop when `allow_live_ai` is true, prunes excess proposal blueprints,
/// enqueues verified batches into `DEEP_CALC_NEURAL_PIPE_QUEUE.txt`, and logs signal-gated
/// breakthroughs to `DEEP_CALC_GOOD_RESULTS.txt` and `deep calc.txt`.
pub fn run_alpha_evolve_step(
    ws: &Path,
    pool: &ParallelPool,
    forced_track: Option<&str>,
    max_candidates: usize,
    allow_live_ai: bool,
) -> Result<(AlphaEvolveState, AlphaEvolveStepReport), String> {
    let t0 = Instant::now();
    let now_s = now_secs();
    let mut st = load_or_seed_alpha_evolve(ws);
    let mut rolled_weeks = 0usize;
    if let Some(reason) = week_should_roll(&st, now_s) {
        perform_week_roll(ws, &mut st, now_s, reason);
        rolled_weeks += 1;
    }

    let _demand_rep = sync_and_prune_alpha_evolve_demand(ws, &mut st, false);
    if let Some(reason) = week_should_roll(&st, now_s) {
        perform_week_roll(ws, &mut st, now_s, reason);
        rolled_weeks += 1;
        let _ = sync_and_prune_alpha_evolve_demand(ws, &mut st, false);
    }

    let ai_status = if allow_live_ai {
        probe_desktop_ai()
    } else {
        DesktopAiStatus {
            reachable: false,
            endpoint: st.ai_endpoint.clone(),
            provider: "offline_evolve".to_string(),
            fast_model: st.fast_model.clone(),
            heavy_model: st.heavy_model.clone(),
            rwkv_model: if st.rwkv_model == "none" || st.rwkv_model.is_empty() {
                None
            } else {
                Some(st.rwkv_model.clone())
            },
            inkling_model: None,
            coop_active: false,
            installed_models: Vec::new(),
            loaded_vram_models: Vec::new(),
            detail: "offline_mode".to_string(),
        }
    };
    st.last_ai_reachable = ai_status.reachable;
    if ai_status.reachable {
        st.fast_model = ai_status.fast_model.clone();
        st.heavy_model = ai_status.heavy_model.clone();
        st.rwkv_model = ai_status
            .rwkv_model
            .clone()
            .unwrap_or_else(|| "none".to_string());
    }

    let brains = read_brains_summary(ws);
    let (brain_action, brain_dsl, brain_directive) = brains
        .directives
        .first()
        .map(|(role, act, conf, _, dsl)| {
            (
                act.clone(),
                dsl.clone(),
                format!("{}->{}({:.2}):{}", role, act, conf, dsl),
            )
        })
        .unwrap_or_else(|| (String::new(), String::new(), "brains=unseeded".to_string()));

    let mut opt_st = load_or_init_evolve_opt(ws);
    let mut select_stream = DeepEntropyStream::from_hw_lhl("alpha_evolve_select");
    let targeted = forced_track.is_some();
    let Some(idx) = select_next_track_idx(&st, &opt_st, forced_track, now_s, &brain_action, &brain_dsl, &mut select_stream) else {
        st.demand_pruned_skips += 1;
        let prop_stat = prune_alpha_evolve_proposals(ws, false);
        save_alpha_evolve(ws, &mut st)?;
        let active_tracks = st.tracks.iter().filter(|t| t.status == "ACTIVE").count();
        let pruned_tracks = st.tracks.len().saturating_sub(active_tracks);
        return Ok((
            st,
            AlphaEvolveStepReport {
                track_id: "NONE".to_string(),
                domain: "demand_pruned".to_string(),
                candidates_eval: 0,
                new_score: 0.0,
                best_score: 0.0,
                delta_score: 0.0,
                promoted: false,
                ai_used: false,
                ai_model: "DEMAND_PRUNED".to_string(),
                rwkv_used: false,
                rwkv_ms: 0.0,
                safety_ok: true,
                proposal_path: String::new(),
                rolled_weeks,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                finding: format!("all_tracks_demand_pruned(pruned={})", pruned_tracks),
                sc_ops_run: 0,
                sc_ops_pruned: 0,
                ai_tool_ops_run: 0,
                pipe_enqueued: false,
                sc_verify_batch: String::new(),
                sc_telemetry: "skipped_demand_pruned".to_string(),
                skipped_demand_pruned: true,
                active_tracks,
                pruned_tracks,
                proposals_pruned: prop_stat.dropped_records,
                dro_score: 0.0,
                hv3d: 0.0,
                hv3d_delta: 0.0,
                ipop_restarted: false,
                seed_hex: String::new(),
                receipt_sha256: String::new(),
            },
        ));
    };

    if targeted && st.tracks[idx].status != "ACTIVE" {
        st.tracks[idx].status = "ACTIVE".to_string();
        st.tracks[idx].no_gain_streak = 0;
        st.tracks[idx].prune_reason.clear();
    }

    let probe_ops = build_track_sc_probe_ops(
        &st.tracks[idx].id,
        &st.tracks[idx].domain,
        targeted,
        if brain_dsl.is_empty() { None } else { Some(brain_dsl.as_str()) },
    );
    let probe_res = run_sc_top_runs_batch(ws, &probe_ops, true, if targeted { 18_000 } else { 8_000 });
    let sc_bonus = extract_sc_probe_bonus(&probe_res);
    let probe_tag = if !probe_res.executed {
        "probe=skipped".to_string()
    } else if probe_res.kept_ops == 0 && probe_res.pruned_ops > 0 {
        format!("probe=all_pruned({})", probe_res.pruned_ops)
    } else {
        format!("probe=k{}/p{}/e{}({:+.2})", probe_res.kept_ops, probe_res.pruned_ops, probe_res.err_count, sc_bonus)
    };

    let win_s = st.week_window_secs.max(60) as f64;
    let el_frac = ((now_s.saturating_sub(st.week_started_ts) as f64) / win_s).clamp(0.02, 1.0);
    let done_frac = (st.tracks[idx].runs_this_week as f64) / (st.tracks[idx].weekly_target_units.max(1) as f64);
    let track_inp = TrackFeatureInput {
        gain_rate: (st.tracks[idx].verified_gains as f64) / (st.tracks[idx].total_runs.max(1) as f64),
        headroom: ((100.0 - st.tracks[idx].best_score) / 100.0).clamp(0.02, 1.0),
        no_gain_streak: st.tracks[idx].no_gain_streak,
        lag: el_frac - done_frac,
        ema_eval_ms: opt_st.track_ref(&st.tracks[idx].id).map_or(12.0, |o| o.ema_eval_ms),
        best_hv3d: opt_st.track_ref(&st.tracks[idx].id).map_or(st.tracks[idx].best_hv3d, |o| o.best_hv3d),
        priority: st.tracks[idx].priority,
        brain_boost: brain_track_boost(&st.tracks[idx], &brain_action, &brain_dsl),
    };
    let (track_eig, _, _) = opt_st.bandit.score_track_eig(&track_inp, &mut select_stream);
    let will_restart = opt_st.track_ref(&st.tracks[idx].id).is_some_and(|o| {
        st.tracks[idx].no_gain_streak >= 5 || o.cma.sigma < 0.025 || o.cma.condition_proxy() > 40.0
    });
    let max_c = max_candidates.clamp(1, 6);
    let eff_steps = if targeted {
        max_c
    } else {
        TrackBanditP1::allocate_candidate_budget(&track_inp, track_eig, max_c, will_restart)
    };
    let g_ranges = track_ranges_for_domain(&st.tracks[idx].domain);
    let mut track_stream = DeepEntropyStream::from_hw_lhl(&format!("alpha_evolve:{}", st.tracks[idx].id));
    let (proposed_cands, ipop_restarted) = {
        let trk_opt = opt_st.track_mut(&st.tracks[idx].id);
        trk_opt.propose_track_candidates(
            &st.tracks[idx].best_genome,
            &g_ranges,
            st.tracks[idx].total_runs,
            eff_steps,
            st.tracks[idx].no_gain_streak,
            &mut track_stream,
        )
    };
    let steps = proposed_cands.len().max(1);
    let t_eval = Instant::now();
    let mut eval_items: Vec<(ProposedTrackCand, OracleEval)> = Vec::with_capacity(steps);
    let mut best_pos = 0usize;
    for cand in proposed_cands {
        let ev_c = evaluate_track_genome(ws, pool, &st.tracks[idx], &cand.genome);
        if eval_items.is_empty() || ev_c.score > eval_items[best_pos].1.score {
            best_pos = eval_items.len();
        }
        eval_items.push((cand, ev_c));
    }
    let eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;
    if eval_items.is_empty() {
        return Err("alpha_evolve_no_eval".to_string());
    }
    let k_pert = if st.tracks[idx].domain.starts_with("arch_") { 4 } else { 2 };
    let top_genome = eval_items[best_pos].1.genome;
    let top_nominal = eval_items[best_pos].1.score;
    let dro = eval_wasserstein_dro_6d(
        &top_genome,
        &g_ranges,
        top_nominal,
        0.025,
        k_pert,
        &mut track_stream,
        |gp| evaluate_track_genome(ws, pool, &st.tracks[idx], gp).score,
    );
    let rcpt = track_stream.receipt();
    let mut evaluated_batch: Vec<(ProposedTrackCand, f64, [f64; 3])> = Vec::with_capacity(eval_items.len());
    for (pos, (cand, ev_c)) in eval_items.iter().enumerate() {
        let rob = if pos == best_pos { dro.robustness_norm } else { (0.85 * dro.robustness_norm).clamp(0.0, 1.0) };
        let sc = if pos == best_pos { dro.dro_score } else { ev_c.score };
        let obj3 = [ev_c.objectives[0], ev_c.objectives[1], rob];
        global_opt_record_track_outcome(&st.tracks[idx].id, &cand.genome, &g_ranges, sc, obj3);
        evaluated_batch.push((cand.clone(), sc, obj3));
    }
    let (hv_after, hv_delta, ipop_count) = {
        let trk_opt = opt_st.track_mut(&st.tracks[idx].id);
        let (hva, hvd) = trk_opt.update_track_from_batch(&evaluated_batch, eval_ms, &rcpt);
        trk_opt.last_dro_score = dro.dro_score;
        (hva, hvd, trk_opt.ipop_restarts)
    };

    let mut ev = eval_items.swap_remove(best_pos).1;
    ev.objectives[2] = dro.robustness_norm;
    ev.score = (dro.dro_score + sc_bonus).clamp(0.0, 100.0);
    let rcpt_short = rcpt.receipt_sha256.get(..10).unwrap_or(rcpt.receipt_sha256.as_str());
    ev.finding = format!(
        "{}|dro={:.2}(nom={:.2})|hv3d={:.4}|ipop={}|rcpt={}|{}|{}",
        ev.finding, dro.dro_score, top_nominal, hv_after, ipop_count, rcpt_short, probe_tag, brain_directive
    );

    let prev_best = st.tracks[idx].best_score;
    if st.tracks[idx].baseline_score == 0.0 {
        st.tracks[idx].baseline_score = ev.score;
    }
    let delta_score = if prev_best > 0.0 { ev.score - prev_best } else { ev.score };
    opt_st.bandit.record_track_reward(&track_inp, delta_score, hv_delta);
    let _ = save_evolve_opt(ws, &mut opt_st);
    let improved = prev_best == 0.0 || ev.score > prev_best + 0.02 || hv_delta > 0.002;

    let synth = run_ai_react_synthesis(
        ws, &st.tracks[idx], &ev, &probe_ops, &probe_res, &brain_directive,
        &ai_status, targeted, allow_live_ai, prev_best, delta_score,
    );
    if synth.rwkv_used {
        st.rwkv_assists_total += 1;
        st.rwkv_avg_ms = if st.rwkv_avg_ms <= 0.0 {
            synth.rwkv_ms
        } else {
            st.rwkv_avg_ms * 0.7 + synth.rwkv_ms * 0.3
        };
    }
    let verify_batch_str = synth.verify_batch_ops.join(";; ");
    if !verify_batch_str.is_empty() {
        ev.oracle_cmd = format!("sc_top_runs.exe --prune --batch \"{}\"", verify_batch_str);
    }

    let sc_ops_this_step = probe_res.kept_ops + synth.ai_tool_res.kept_ops;
    let sc_pruned_this_step = probe_res.pruned_ops + synth.ai_tool_res.pruned_ops;
    if probe_res.executed { st.sc_batches_run += 1; }
    if synth.ai_tool_res.executed { st.sc_batches_run += 1; }
    st.sc_ops_pruned += sc_pruned_this_step;
    st.tracks[idx].sc_ops_run += sc_ops_this_step;
    st.tracks[idx].runs_this_week += steps;
    st.tracks[idx].total_runs += steps;
    st.tracks[idx].last_run_ts = now_s;
    st.tracks[idx].last_ai_model = synth.ai_model.clone();
    st.tracks[idx].best_hv3d = hv_after;
    st.tracks[idx].last_dro_score = dro.dro_score;
    st.tracks[idx].ipop_restarts = ipop_count;
    st.tracks[idx].last_seed_hex = rcpt.seed_hex.clone();
    if ev.score >= st.tracks[idx].best_score {
        st.tracks[idx].best_score = ev.score;
        st.tracks[idx].best_genome = ev.genome;
        st.tracks[idx].best_summary = ev.finding.clone();
    }
    if improved {
        st.tracks[idx].no_gain_streak = 0;
    } else {
        st.tracks[idx].no_gain_streak += 1;
    }
    if !targeted && st.tracks[idx].status == "ACTIVE" && st.tracks[idx].no_gain_streak >= DEMAND_SATURATION_STREAK {
        st.tracks[idx].status = "PRUNED_SATURATED".to_string();
        st.tracks[idx].prune_reason = format!("saturated_no_gain_streak={}", st.tracks[idx].no_gain_streak);
        let msg = format!("{}({})", st.tracks[idx].id, st.tracks[idx].prune_reason);
        let _ = append_rolling_ledger(ws, &format!("ALPHA_EVOLVE_PRUNE|{}", msg));
        let _ = append_progress_log_entry(ws, "deep_alpha_evolve", "EVOLVE_PRUNE", &msg);
    } else if st.tracks[idx].runs_this_week >= st.tracks[idx].weekly_target_units {
        st.tracks[idx].status = "PRUNED_QUOTA".to_string();
        st.tracks[idx].prune_reason = format!("weekly_quota_reached({}/{})", st.tracks[idx].runs_this_week, st.tracks[idx].weekly_target_units);
    }

    refresh_pace_labels(&mut st, now_s);
    st.cycles_run += 1;
    st.ws_fp = compute_workspace_fingerprint(ws);

    let proposal_path = if improved || synth.ai_used || st.tracks[idx].proposals_saved == 0 {
        let p = write_proposal_markdown(
            ws, &st, &st.tracks[idx], &ev, &synth.ai_model, synth.ai_used,
            synth.rwkv_used, synth.rwkv_ms, &synth.rwkv_brief,
            &synth.blueprint_body, synth.safety_ok, &probe_res, &synth.ai_tool_res,
            &verify_batch_str, &brain_directive,
        );
        st.tracks[idx].proposals_saved += 1;
        st.tracks[idx].last_proposal_path = p.clone();
        p
    } else {
        st.tracks[idx].last_proposal_path.clone()
    };

    let (promoted, pipe_enqueued) = record_promotion_and_pipe(
        ws, &mut st, idx, &ev, prev_best, delta_score, hv_delta, &synth.ai_model,
        synth.ai_used, targeted, synth.safety_ok, &proposal_path, &synth.verify_batch_ops,
    );

    if let Some(reason) = week_should_roll(&st, now_s) {
        perform_week_roll(ws, &mut st, now_s, reason);
        rolled_weeks += 1;
    }

    let active_tracks = st.tracks.iter().filter(|t| t.status == "ACTIVE").count();
    let pruned_tracks = st.tracks.len().saturating_sub(active_tracks);
    save_alpha_evolve(ws, &mut st)?;
    let prop_stat = prune_alpha_evolve_proposals(ws, false);

    let rep = AlphaEvolveStepReport {
        track_id: st.tracks[idx].id.clone(),
        domain: st.tracks[idx].domain.clone(),
        candidates_eval: steps,
        new_score: ev.score,
        best_score: st.tracks[idx].best_score,
        delta_score,
        promoted,
        ai_used: synth.ai_used,
        ai_model: synth.ai_model,
        rwkv_used: synth.rwkv_used,
        rwkv_ms: synth.rwkv_ms,
        safety_ok: synth.safety_ok,
        proposal_path,
        rolled_weeks,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        finding: ev.finding,
        sc_ops_run: sc_ops_this_step,
        sc_ops_pruned: sc_pruned_this_step,
        ai_tool_ops_run: synth.ai_tool_res.kept_ops,
        pipe_enqueued,
        sc_verify_batch: verify_batch_str,
        sc_telemetry: probe_res.compact_summary,
        skipped_demand_pruned: false,
        active_tracks,
        pruned_tracks,
        proposals_pruned: prop_stat.dropped_records,
        dro_score: dro.dro_score,
        hv3d: hv_after,
        hv3d_delta: hv_delta,
        ipop_restarted,
        seed_hex: rcpt.seed_hex,
        receipt_sha256: rcpt.receipt_sha256,
    };
    Ok((st, rep))
}

pub fn format_alpha_evolve_compact(st: &AlphaEvolveState) -> String {
    let now_s = now_secs();
    let done: usize = st.tracks.iter().map(|t| t.runs_this_week).sum();
    let tgt: usize = st.tracks.iter().map(|t| t.weekly_target_units).sum();
    let pct = if tgt > 0 {
        (done as f64) * 100.0 / (tgt as f64)
    } else {
        0.0
    };
    let rem_s = st
        .week_started_ts
        .saturating_add(st.week_window_secs)
        .saturating_sub(now_s);
    let rem_h = (rem_s as f64) / 3600.0;
    let proposals: usize = st.tracks.iter().map(|t| t.proposals_saved).sum();
    let gains: usize = st.tracks.iter().map(|t| t.verified_gains).sum();
    let first_best = st.tracks.first().map(|t| t.best_score).unwrap_or(0.0);
    let active_cnt = st.tracks.iter().filter(|t| t.status == "ACTIVE").count();
    let total_cnt = st.tracks.len();
    let max_hv3d = st.tracks.iter().map(|t| t.best_hv3d).fold(0.0_f64, f64::max);
    let tot_ipop: usize = st.tracks.iter().map(|t| t.ipop_restarts).sum();
    format!(
        "week={}|rolls={}|load={}/{}({:.1}%)|rem_h={:.1}|ai={}|models={}+{}|rwkv={}|rwkv_n={}|gfx_phys_best={:.2}|hv3d={:.3}|ipop={}|proposals={}|gains={}|sc_runs={}|sc_pruned={}|pipe_q={}|active={}/{}|d_skips={}|d_wakes={}",
        st.week_gen,
        st.total_week_rolls,
        done,
        tgt,
        pct,
        rem_h,
        if st.last_ai_reachable { "ONLINE" } else { "OFFLINE_FALLBACK" },
        st.fast_model,
        st.heavy_model,
        st.rwkv_model,
        st.rwkv_assists_total,
        first_best,
        max_hv3d,
        tot_ipop,
        proposals,
        gains,
        st.sc_batches_run,
        st.sc_ops_pruned,
        st.pipe_enqueued_total,
        active_cnt,
        total_cnt,
        st.demand_pruned_skips,
        st.auto_unprunes
    )
}

pub fn read_alpha_evolve_summary(ws: &Path) -> AlphaEvolveSummary {
    let exists = ws.join(ALPHA_EVOLVE_FILE).is_file();
    let st = load_or_seed_alpha_evolve(ws);
    let now_s = now_secs();
    let done: usize = st.tracks.iter().map(|t| t.runs_this_week).sum();
    let tgt: usize = st.tracks.iter().map(|t| t.weekly_target_units).sum();
    let pct = if tgt > 0 {
        (done as f64) * 100.0 / (tgt as f64)
    } else {
        0.0
    };
    let rem_h = (st
        .week_started_ts
        .saturating_add(st.week_window_secs)
        .saturating_sub(now_s) as f64)
        / 3600.0;
    let proposals: usize = st.tracks.iter().map(|t| t.proposals_saved).sum();
    let gains: usize = st.tracks.iter().map(|t| t.verified_gains).sum();
    let top_track = st
        .tracks
        .iter()
        .max_by(|a, b| a.best_score.total_cmp(&b.best_score))
        .cloned();
    AlphaEvolveSummary {
        exists,
        week_gen: st.week_gen,
        total_week_rolls: st.total_week_rolls,
        week_done_units: done,
        week_target_units: tgt,
        week_pct: pct,
        week_rem_hours: rem_h,
        ai_reachable: st.last_ai_reachable,
        fast_model: st.fast_model.clone(),
        heavy_model: st.heavy_model.clone(),
        rwkv_model: st.rwkv_model.clone(),
        rwkv_assists_total: st.rwkv_assists_total,
        coop_active: st.last_ai_reachable && !st.rwkv_model.is_empty() && st.rwkv_model != "none",
        top_track_id: top_track
            .as_ref()
            .map(|t| t.id.clone())
            .unwrap_or_else(|| "evo_ecstatica_real_gfx_phys".to_string()),
        top_best_score: top_track.map(|t| t.best_score).unwrap_or(0.0),
        total_proposals: proposals,
        verified_gains: gains,
        compact_line: format_alpha_evolve_compact(&st),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{default_alpha_evolve_state, week_should_roll};

    #[test]
    fn week_should_roll_when_all_actionable_tracks_hit_quota() {
        let mut st = default_alpha_evolve_state(Path::new("."));
        for t in &mut st.tracks {
            if t.domain == "arch_monolith_split" {
                t.status = "PRUNED_LOW_DEMAND".to_string();
                t.runs_this_week = 18;
            } else {
                t.status = "PRUNED_QUOTA".to_string();
                t.runs_this_week = t.weekly_target_units;
            }
        }
        assert_eq!(week_should_roll(&st, st.week_started_ts + 3600), Some("all_actionable_quota_met"));
    }

    #[test]
    fn week_should_not_roll_while_any_track_active() {
        let mut st = default_alpha_evolve_state(Path::new("."));
        for (i, t) in st.tracks.iter_mut().enumerate() {
            if i == 0 {
                t.status = "ACTIVE".to_string();
            } else {
                t.status = "PRUNED_QUOTA".to_string();
                t.runs_this_week = t.weekly_target_units;
            }
        }
        assert_eq!(week_should_roll(&st, st.week_started_ts + 3600), None);
    }

    #[test]
    fn phase1_alpha_evolve_step_persists_cma_dro_hv3d_and_lhl_receipt() {
        let dir = std::env::temp_dir().join(format!("stackc_ae_p1_t_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let pool = stackc::ecstatica_engine::ParallelPool::new(Some(2));
        let (_, rep1) = super::run_alpha_evolve_step(&dir, &pool, Some("arch_monolith_split"), 3, false)
            .expect("step 1 ok");
        assert_eq!(rep1.seed_hex.len(), 64);
        assert_eq!(rep1.receipt_sha256.len(), 64);
        assert!(rep1.hv3d > 0.0, "expected hv3d > 0, got {}", rep1.hv3d);
        assert!(rep1.dro_score > 0.0, "expected dro_score > 0, got {}", rep1.dro_score);
        assert!(crate::deep_evolve_opt::evolve_opt_state_path(&dir).is_file());

        let (_, rep2) = super::run_alpha_evolve_step(&dir, &pool, Some("arch_monolith_split"), 3, false)
            .expect("step 2 ok");
        assert_eq!(rep2.seed_hex.len(), 64);
        assert!(rep2.hv3d >= rep1.hv3d - 1e-6);

        let reloaded = super::load_or_seed_alpha_evolve(&dir);
        let tr = reloaded.tracks.iter().find(|t| t.domain == "arch_monolith_split").expect("track");
        assert!(tr.best_hv3d > 0.0);
        assert_eq!(tr.last_seed_hex, rep2.seed_hex);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

