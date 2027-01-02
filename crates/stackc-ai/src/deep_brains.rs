//! 8-Brain AlphaZero Co-Evolution System ("HF-AlphaNet-16M") for `sc_top_runs_deep_calc`
//! and `sc_top_runs`.
//!
//! Architecture aligned with stackC philosophy (pure `std`, zero crates, conformal glome geometry,
//! `BalTrit64` 64-way balanced ternary consensus, copy-on-write 16.00 MiB product-key memory banks):
//! - 4 Working Brains (16.00 MiB bank each = 64.00 MiB):
//!   0. `brain_eccentricity`  — Creativity, motif fusion & philosophy alignment
//!   1. `brain_optimization`  — Multi-week optimization missions, presets & pipeline ROI
//!   2. `brain_bug_hunter`    — Codebase bug discovery, severity triage & fix orchestration
//!   3. `brain_coordinator`   — Cooperative meta-strategy & AlphaZero PUCT synthesis
//! - 4 Forever-Convergent Shadow Brains (16.00 MiB bank each = 64.00 MiB):
//!   Continuously learn in parallel (`ParallelPool` batch forward/backward at transformer speed)
//!   from both live Work telemetry and AlphaZero PUCT counterfactual Play, adapt plasticity when
//!   workspace demands shift, and monotonically Polyak-distill beneficial gains into the Working
//!   Brains only when passing an offline held-out AlphaZero Arena validation gate.
//! - Inference complexity: strictly $O(1)$ per forward pass regardless of full 16 MiB bank occupancy
//!   (4 heads x top-2 product-key slot selection = 8 active 256-D slots -> 64-D SwiGLU trunk ->
//!    16-D Policy + Scalar Value + 16-D Cooperative Message + `BalTrit64` ternary packet).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc_lm::deep_aisat_encoder::aisat_workspace_packet;
use stackc::deep_io::{
    append_progress_log_entry, compute_workspace_fingerprint, now_secs, push_quantized_f32_i8,
    read_f32_slice_compat, read_quantized_f32_i8, sanitize_slash as sanitize_line, splitmix64,
    write_atomic_bytes,
};
use crate::deep_arch_audit::read_arch_audit_summary;
use crate::deep_brains_opt::{
    compute_pfsp_brain_budgets, possm_fuse_coordinator_state, possm_steer_specialist_states,
    run_spsa_rademacher_escape, run_stochastic_puct_16,
};
use crate::deep_bug_hunt::read_bug_hunt_summary;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc_lm::deep_neural_core::{
    baltrit64_sam_lite_step, format_trit64_hex, fuse_cross_tier_consensus, hf_glome_lift,
    hf_route_2d_page_local, hf_sha256_seed64, put_f32, put_f64, put_str, put_u32, put_u64,
    rank_slots_by_fisher, read_compressed_bin_durable, rwkv7_baltrit_state_step,
    screen_merge_candidates_w158, slerp_4d_glome_slice, ties_distill_slice,
    update_glicko_uncapped, write_compressed_bin_durable, ClosedLoopFeedback, NeuralBinCursor,
    TernaryTrunkShadow, MERGE_GRID_SPECS,
};
use crate::deep_opt_missions::{load_or_seed_opt_missions, read_good_results_summary};
use crate::eccentricity_journal::{load_or_seed_campaign, read_journal_summary};
use stackc::ecstatica_engine::{simd_axpy_f32, simd_dot_f32, simd_lerp_inplace_f32, ParallelPool, SendSlicePtr};

pub const BRAINS_BIN_FILE: &str = "DEEP_CALC_BRAINS.bin";
pub const BRAINS_REPORT_FILE: &str = "DEEP_CALC_BRAINS_REPORT.txt";

pub const BRAIN_STATE_DIM: usize = 64;
pub const BRAIN_ACTIONS: usize = 16;
pub const BRAIN_MSG_DIM: usize = 16;
pub const BRAIN_TRUNK_DIM: usize = 64;
pub const BRAIN_HEADS: usize = 4;
pub const BRAIN_SLOTS_PER_HEAD: usize = 4096;
pub const BRAIN_SLOT_DIM: usize = 256;
pub const BRAIN_SLOTS_PER_PAGE: usize = 256;
pub const BRAIN_PAGES_PER_HEAD: usize = BRAIN_SLOTS_PER_HEAD / BRAIN_SLOTS_PER_PAGE; // 16
pub const BRAIN_TOTAL_PAGES: usize = BRAIN_HEADS * BRAIN_PAGES_PER_HEAD; // 64
pub const BRAIN_PAGE_FLOATS: usize = BRAIN_SLOTS_PER_PAGE * BRAIN_SLOT_DIM; // 65,536
pub const BRAIN_BANK_PARAMS: usize = BRAIN_HEADS * BRAIN_SLOTS_PER_HEAD * BRAIN_SLOT_DIM; // 4,194,304
pub const BRAIN_BANK_BYTES: usize = BRAIN_BANK_PARAMS * std::mem::size_of::<f32>(); // 16,777,216 (16.00 MiB)
pub const MAX_PERSISTED_SLOTS_PER_BRAIN: usize = 256;

const BRAINS_MAGIC: &[u8; 8] = b"DCBR1\0\0\0";
const BRAINS_FORMAT_VER: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum BrainRole {
    Eccentricity = 0,
    Optimization = 1,
    BugHunter = 2,
    Coordinator = 3,
}

impl BrainRole {
    pub const ALL: [BrainRole; 4] = [
        BrainRole::Eccentricity,
        BrainRole::Optimization,
        BrainRole::BugHunter,
        BrainRole::Coordinator,
    ];

    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx % 4]
    }

    pub fn working_name(self) -> &'static str {
        match self {
            BrainRole::Eccentricity => "brain_eccentricity",
            BrainRole::Optimization => "brain_optimization",
            BrainRole::BugHunter => "brain_bug_hunter",
            BrainRole::Coordinator => "brain_coordinator",
        }
    }

    pub fn convergent_name(self) -> &'static str {
        match self {
            BrainRole::Eccentricity => "conv_eccentricity",
            BrainRole::Optimization => "conv_optimization",
            BrainRole::BugHunter => "conv_bug_hunter",
            BrainRole::Coordinator => "conv_coordinator",
        }
    }

    pub fn domain_label(self) -> &'static str {
        match self {
            BrainRole::Eccentricity => "eccentricity_creativity",
            BrainRole::Optimization => "optimization_missions",
            BrainRole::BugHunter => "bug_hunting_fixes",
            BrainRole::Coordinator => "cooperative_strategy",
        }
    }

    pub fn action_label(self, action_idx: usize) -> &'static str {
        let a = action_idx % BRAIN_ACTIONS;
        match self {
            BrainRole::Eccentricity => ECCENTRICITY_ACTIONS[a],
            BrainRole::Optimization => OPTIMIZATION_ACTIONS[a],
            BrainRole::BugHunter => BUG_HUNT_ACTIONS[a],
            BrainRole::Coordinator => COORDINATOR_ACTIONS[a],
        }
    }

    pub fn action_dsl(self, action_idx: usize) -> &'static str {
        let a = action_idx % BRAIN_ACTIONS;
        match self {
            BrainRole::Eccentricity => ECCENTRICITY_DSL[a],
            BrainRole::Optimization => OPTIMIZATION_DSL[a],
            BrainRole::BugHunter => BUG_HUNT_DSL[a],
            BrainRole::Coordinator => COORDINATOR_DSL[a],
        }
    }
}

const ECCENTRICITY_ACTIONS: [&str; 16] = [
    "fuse_conic_glome_motif", "explore_tension_frontier", "checkpoint_creativity_journal", "elevate_fiber_lineiness",
    "bridge_swar_polynum_archetype", "synthesize_tspline_drapery", "advance_creative_stage", "balance_domain_diversity",
    "audit_philosophy_alignment", "prune_saturated_motif", "cross_pollinate_klatt_hf", "discover_edge_eccentricity",
    "compress_monolith_cohesion", "evolve_hyperfocal_canon", "play_counterfactual_motif", "emit_creative_synthesis",
];
const ECCENTRICITY_DSL: [&str; 16] = [
    "U:eccentricity(top=8);; U:campaign(step=2)", "U:campaign(step=2);; U:journal(snap)", "U:journal(snap)", "Y:hfpart(fiber);; U:sweep(fiber)",
    "Y:poly4_opt;; U:eccentricity(top=5)", "Y:ecstatica(models_profile);; U:eccentricity(top=5)", "U:campaign(step=3)", "U:eccentricity(top=10)",
    "U:campaign(status);; U:eccentricity(top=5)", "U:deep(neural_prune)", "Y:hfpart(all);; U:campaign(step=1)", "U:eccentricity(top=8)",
    "Y:html_audit(all);; U:campaign(step=1)", "U:sweep(hyperfocal);; U:campaign(step=1)", "U:deep(brains_train)", "U:journal(snap);; U:campaign(step=2)",
];
const OPTIMIZATION_ACTIONS: [&str; 16] = [
    "accelerate_tile_amdahl", "tune_sae_rans_delta", "optimize_fiber_anisotropy", "refine_hyperfocal_quant_lut",
    "inline_compiler_hotspots", "bench_poly_swar_packing", "profile_solver_latency", "trim_html_monolith",
    "promote_neural_pipe_top", "harvest_good_results", "prune_stagnant_missions", "dedup_sae_aliases",
    "advance_opt_missions_burst", "recalibrate_msop_health", "play_throughput_scenario", "verify_models_profile_budget",
];
const OPTIMIZATION_DSL: [&str; 16] = [
    "Y:ecstatica(models_profile);; Y:ecstatica(profile)", "U:sweep(sae);; A:audit(all)", "U:sweep(fiber);; Y:hfpart(fiber)", "U:sweep(hyperfocal)",
    "O:all", "Y:poly4_opt;; Y:altbt_opt", "C3:satbench", "Y:html_audit(all);; U:arch(scan)",
    "U:deep(pipe_promote,2)", "U:results(harvest)", "U:results(prune)", "A:audit(all)",
    "U:results(step=4)", "U:scan(fast);; U:plan(all)", "U:deep(brains_train)", "Y:ecstatica(models_profile)",
];
const BUG_HUNT_ACTIONS: [&str; 16] = [
    "full_codebase_bug_sweep", "triage_nan_partial_cmp", "harden_mutex_poison_unwraps", "verify_sc_compiler_contracts",
    "audit_gpu_shader_parity", "check_4d_glome_s3_norm", "validate_sae_sha256_bundles", "audit_html_offline_syntax",
    "check_unsafe_ffi_invariants", "guard_inv_trig_domains", "verify_persistence_results", "promote_top_bug_fix_task",
    "reconcile_fixed_regressions", "stress_render_edge_frames", "play_fault_injection_probe", "audit_compiler_ir_folds",
];
const BUG_HUNT_DSL: [&str; 16] = [
    "U:deep(bug_hunt)", "U:deep(bugs,12)", "U:deep(bugs,8)", "V:examples/01_hello_world.sc",
    "Y:ecstatica(models_profile);; U:deep(bugs)", "U:sweep(hyperfocal);; U:deep(bugs)", "A:audit(all)", "Y:html_audit(all)",
    "U:deep(bugs,15)", "U:sweep(hyperfocal)", "U:deep(bugs)", "U:deep(pipe_promote,2)",
    "U:deep(bug_hunt)", "Y:ecstatica(profile)", "U:deep(brains_train)", "O:all",
];
const COORDINATOR_ACTIONS: [&str; 16] = [
    "synergy_bug_then_opt_burst", "synergy_creativity_and_opt", "focus_critical_bug_clearance", "focus_opt_mission_breakthrough",
    "focus_eccentricity_evolution", "run_msop_rebalance", "trigger_neural_pipe_promote", "harvest_and_checkpoint",
    "co_evolve_arena_distill", "shift_to_low_latency_mode", "shift_to_deep_exploration", "verify_end_to_end_invariants",
    "unprune_on_code_evolution", "compress_and_dedup_assets", "play_multiagent_selfplay", "emit_executive_plan",
];
const COORDINATOR_DSL: [&str; 16] = [
    "U:deep(bugs);; U:results(step=2)", "U:campaign(step=2);; U:results(step=2)", "U:deep(bug_hunt);; U:deep(pipe_promote,2)", "U:results(step=4);; U:results(harvest)",
    "U:eccentricity(top=8);; U:campaign(step=2)", "U:scan(fast);; U:arch(scan);; U:plan(all)", "U:deep(pipe_promote,2)", "U:results(harvest);; U:deep(log)",
    "U:deep(brains_train)", "Y:ecstatica(models_profile);; U:sweep(hyperfocal)", "U:campaign(step=2);; U:eccentricity(top=10)", "U:deep(bugs);; A:audit(all)",
    "U:deep(pipe_promote,2)", "A:audit(all);; Y:html_audit(all)", "U:deep(brains_train);; U:deep(brains)", "U:deep(status);; U:deep(bugs)",
];

#[inline(always)]
fn hash_signed_f32(seed: u64, key: u64, scale: f32) -> f32 {
    let h = splitmix64(seed ^ key.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let u = ((h >> 40) as f32) * (1.0 / 16_777_216.0); // [0, 1)
    (u * 2.0 - 1.0) * scale
}

/// Deterministic hyperfocal basis for any `(head, slot, d)` inside the 16.00 MiB bank.
/// Used identically both before and after page allocation so `materialize_full_16mb()` is
/// bit-exact and preserves $O(1)$ inference outputs cleanly.
#[inline(always)]
fn brain_basis_slot_elem(seed: u64, head: usize, slot: usize, d: usize) -> f32 {
    let tag = ((head as u64) << 44) | ((slot as u64) << 16) | (d as u64);
    let h = splitmix64(seed ^ tag.wrapping_mul(0x9E37_79B1_85EB_CA87));
    let signed = (((h >> 41) as i32) - 4_194_304) as f32 * (1.0 / 4_194_304.0);
    // Low-magnitude orthogonal basis weighted slightly toward slot parity for smooth selectivity
    signed * 0.14
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    simd_dot_f32(a, b)
}

#[derive(Clone, Debug)]
pub struct BrainOutput {
    pub pi: [f32; BRAIN_ACTIONS],
    pub value: f32,
    pub msg: [f32; BRAIN_MSG_DIM],
    pub trit_msg: BalTrit64,
    pub top_action: usize,
    pub top_prob: f32,
    pub active_slots: [u16; 8],
    pub loops_used: u8,
}

#[derive(Clone, Debug)]
pub struct TrainSample {
    pub state: [f32; BRAIN_STATE_DIM],
    pub target_pi: [f32; BRAIN_ACTIONS],
    pub target_v: f32,
    pub target_msg: [f32; BRAIN_MSG_DIM],
    pub reward: f32,
    pub is_play: bool,
}

#[derive(Clone, Debug)]
pub struct TrainBatchMetrics {
    pub loss_before: f32,
    pub loss_after: f32,
    pub samples_per_sec: f64,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
pub struct PuctResult {
    pub pi: [f32; BRAIN_ACTIONS],
    pub best_action: usize,
    pub root_value: f32,
    pub q_values: [f32; BRAIN_ACTIONS],
    pub sims: usize,
}

#[derive(Clone, Debug)]
pub struct ArenaOutcome {
    pub role: BrainRole,
    pub loss_working: f32,
    pub loss_convergent: f32,
    pub win_rate: f32,
    pub utility_delta: f32,
    pub beneficial: bool,
    pub games: usize,
}

#[derive(Clone)]
pub struct Brain16M {
    pub role: BrainRole,
    pub is_convergent: bool,
    pub seed: u64,
    pub router_u: [[f32; BRAIN_STATE_DIM]; BRAIN_HEADS],
    pub router_v: [[f32; BRAIN_STATE_DIM]; BRAIN_HEADS],
    pages: Vec<Option<Box<[f32]>>>,
    pub modified_slots: HashSet<u32>,
    pub slot_fisher: HashMap<u32, f32>,
    pub w_gate: Vec<f32>, // BRAIN_TRUNK_DIM * BRAIN_SLOT_DIM = 16,384
    pub w_val: Vec<f32>,  // BRAIN_TRUNK_DIM * BRAIN_SLOT_DIM = 16,384
    pub b_trunk: [f32; BRAIN_TRUNK_DIM],
    pub w_pi: Vec<f32>, // BRAIN_ACTIONS * BRAIN_TRUNK_DIM = 1,024
    pub b_pi: [f32; BRAIN_ACTIONS],
    pub w_v: [f32; BRAIN_TRUNK_DIM],
    pub b_v: f32,
    pub w_msg: Vec<f32>, // BRAIN_MSG_DIM * BRAIN_TRUNK_DIM = 1,024
    anchor_w_gate: Vec<f32>,
    anchor_w_val: Vec<f32>,
    anchor_w_pi: Vec<f32>,
    anchor_w_v: [f32; BRAIN_TRUNK_DIM],
    pub rec_state: [f32; BRAIN_STATE_DIM],
    pub train_steps: u64,
    pub steps_since_shift: u64,
    pub plasticity: f32,
    pub last_loss: f32,
    pub elo: f32,
    pub glicko_rd: f32,
    pub evolution_gen: usize,
    pub arena_wins: u64,
    pub arena_games: u64,
    pub last_win_rate: f32,
}

#[derive(Clone, Debug)]
struct ForwardCache {
    slots: [(usize, usize, f32); 8], // (head, slot, weight)
    e: [f32; BRAIN_SLOT_DIM],
    pre_gate: [f32; BRAIN_TRUNK_DIM],
    gate_sig: [f32; BRAIN_TRUNK_DIM],
    val_lin: [f32; BRAIN_TRUNK_DIM],
    h: [f32; BRAIN_TRUNK_DIM],
    pi: [f32; BRAIN_ACTIONS],
    value: f32,
    msg: [f32; BRAIN_MSG_DIM],
}

#[derive(Clone)]
struct GradAccum {
    d_ru: [[f32; BRAIN_STATE_DIM]; BRAIN_HEADS],
    d_rv: [[f32; BRAIN_STATE_DIM]; BRAIN_HEADS],
    d_w_pi: Vec<f32>,
    d_b_pi: [f32; BRAIN_ACTIONS],
    d_w_v: [f32; BRAIN_TRUNK_DIM],
    d_b_v: f32,
    d_w_msg: Vec<f32>,
    d_w_gate: Vec<f32>,
    d_w_val: Vec<f32>,
    d_b_trunk: [f32; BRAIN_TRUNK_DIM],
    slot_grads: HashMap<u32, Vec<f32>>,
    loss_sum: f64,
    count: usize,
}

impl GradAccum {
    fn new() -> Self {
        Self {
            d_ru: [[0.0; BRAIN_STATE_DIM]; BRAIN_HEADS],
            d_rv: [[0.0; BRAIN_STATE_DIM]; BRAIN_HEADS],
            d_w_pi: vec![0.0; BRAIN_ACTIONS * BRAIN_TRUNK_DIM],
            d_b_pi: [0.0; BRAIN_ACTIONS],
            d_w_v: [0.0; BRAIN_TRUNK_DIM],
            d_b_v: 0.0,
            d_w_msg: vec![0.0; BRAIN_MSG_DIM * BRAIN_TRUNK_DIM],
            d_w_gate: vec![0.0; BRAIN_TRUNK_DIM * BRAIN_SLOT_DIM],
            d_w_val: vec![0.0; BRAIN_TRUNK_DIM * BRAIN_SLOT_DIM],
            d_b_trunk: [0.0; BRAIN_TRUNK_DIM],
            slot_grads: HashMap::new(),
            loss_sum: 0.0,
            count: 0,
        }
    }
}

impl Brain16M {
    pub fn new(role: BrainRole, is_convergent: bool) -> Self {
        let base_seed = 0x517C_C1B7_2722_0A95_u64
            ^ ((role as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ if is_convergent { 0xA5A5_5A5A_F0F0_0F0F } else { 0 };

        let mut router_u = [[0.0_f32; BRAIN_STATE_DIM]; BRAIN_HEADS];
        let mut router_v = [[0.0_f32; BRAIN_STATE_DIM]; BRAIN_HEADS];
        for h in 0..BRAIN_HEADS {
            for j in 0..BRAIN_STATE_DIM {
                let ku = ((h as u64) << 12) | (j as u64);
                let kv = ((h as u64) << 12) | 0x400 | (j as u64);
                router_u[h][j] = hash_signed_f32(base_seed, ku, 0.22);
                router_v[h][j] = hash_signed_f32(base_seed, kv, 0.22);
            }
        }

        let trunk_weights = BRAIN_TRUNK_DIM * BRAIN_SLOT_DIM;
        let mut w_gate = Vec::with_capacity(trunk_weights);
        let mut w_val = Vec::with_capacity(trunk_weights);
        for i in 0..trunk_weights {
            w_gate.push(hash_signed_f32(base_seed ^ 0x101, i as u64, 0.09));
            w_val.push(hash_signed_f32(base_seed ^ 0x202, i as u64, 0.09));
        }
        let b_trunk = [0.0_f32; BRAIN_TRUNK_DIM];

        let pi_weights = BRAIN_ACTIONS * BRAIN_TRUNK_DIM;
        let mut w_pi = Vec::with_capacity(pi_weights);
        for i in 0..pi_weights {
            w_pi.push(hash_signed_f32(base_seed ^ 0x303, i as u64, 0.14));
        }
        let b_pi = [0.0_f32; BRAIN_ACTIONS];

        let mut w_v = [0.0_f32; BRAIN_TRUNK_DIM];
        for i in 0..BRAIN_TRUNK_DIM {
            w_v[i] = hash_signed_f32(base_seed ^ 0x404, i as u64, 0.12);
        }

        let msg_weights = BRAIN_MSG_DIM * BRAIN_TRUNK_DIM;
        let mut w_msg = Vec::with_capacity(msg_weights);
        for i in 0..msg_weights {
            w_msg.push(hash_signed_f32(base_seed ^ 0x505, i as u64, 0.14));
        }

        let anchor_w_gate = w_gate.clone();
        let anchor_w_val = w_val.clone();
        let anchor_w_pi = w_pi.clone();
        let anchor_w_v = w_v;

        Self {
            role,
            is_convergent,
            seed: base_seed,
            router_u,
            router_v,
            pages: vec![None; BRAIN_TOTAL_PAGES],
            modified_slots: HashSet::new(),
            slot_fisher: HashMap::new(),
            w_gate,
            w_val,
            b_trunk,
            w_pi,
            b_pi,
            w_v,
            b_v: 0.0,
            w_msg,
            anchor_w_gate,
            anchor_w_val,
            anchor_w_pi,
            anchor_w_v,
            rec_state: [0.0_f32; BRAIN_STATE_DIM],
            train_steps: 0,
            steps_since_shift: 0,
            plasticity: if is_convergent { 1.15 } else { 1.0 },
            last_loss: 2.77,
            elo: 1500.0,
            glicko_rd: if is_convergent { 210.0 } else { 190.0 },
            evolution_gen: 0,
            arena_wins: 0,
            arena_games: 0,
            last_win_rate: 0.5,
        }
    }

    pub fn bank_bytes(&self) -> usize {
        BRAIN_BANK_BYTES
    }

    pub fn dense_bytes(&self) -> usize {
        (self.w_gate.len()
            + self.w_val.len()
            + self.b_trunk.len()
            + self.w_pi.len()
            + self.b_pi.len()
            + self.w_v.len()
            + 1
            + self.w_msg.len()
            + BRAIN_HEADS * BRAIN_STATE_DIM * 2)
            * std::mem::size_of::<f32>()
    }

    pub fn addressable_bytes(&self) -> usize {
        BRAIN_BANK_BYTES + self.dense_bytes()
    }

    pub fn materialized_bytes(&self) -> usize {
        self.pages
            .iter()
            .filter_map(|p| p.as_ref().map(|b| b.len() * std::mem::size_of::<f32>()))
            .sum()
    }

    fn ensure_page_mut(&mut self, head: usize, slot: usize) -> &mut [f32] {
        let local_page = slot / BRAIN_SLOTS_PER_PAGE;
        let page_idx = head * BRAIN_PAGES_PER_HEAD + local_page;
        let seed = self.seed;
        self.pages[page_idx].get_or_insert_with(|| {
            let mut buf = vec![0.0_f32; BRAIN_PAGE_FLOATS];
            let slot_base = local_page * BRAIN_SLOTS_PER_PAGE;
            for ls in 0..BRAIN_SLOTS_PER_PAGE {
                let s = slot_base + ls;
                let off = ls * BRAIN_SLOT_DIM;
                for d in 0..BRAIN_SLOT_DIM {
                    buf[off + d] = brain_basis_slot_elem(seed, head, s, d);
                }
            }
            buf.into_boxed_slice()
        })
    }

    /// Materializes all 64 pages (16.00 MiB bank = 4,194,304 `f32`s) in RAM using the exact
    /// deterministic basis for untouched slots while preserving all trained slots.
    pub fn materialize_full_16mb(&mut self) {
        for head in 0..BRAIN_HEADS {
            for local_page in 0..BRAIN_PAGES_PER_HEAD {
                let _ = self.ensure_page_mut(head, local_page * BRAIN_SLOTS_PER_PAGE);
            }
        }
    }

    #[inline]
    fn read_slot_into(&self, head: usize, slot: usize, dst: &mut [f32; BRAIN_SLOT_DIM], w: f32) {
        let local_page = slot / BRAIN_SLOTS_PER_PAGE;
        let page_idx = head * BRAIN_PAGES_PER_HEAD + local_page;
        if let Some(ref page) = self.pages[page_idx] {
            let off = (slot % BRAIN_SLOTS_PER_PAGE) * BRAIN_SLOT_DIM;
            simd_axpy_f32(dst, &page[off..off + BRAIN_SLOT_DIM], w);
        } else {
            let mut tmp = [0.0_f32; BRAIN_SLOT_DIM];
            for d in 0..BRAIN_SLOT_DIM {
                tmp[d] = brain_basis_slot_elem(self.seed, head, slot, d);
            }
            simd_axpy_f32(dst, &tmp, w);
        }
    }

    #[inline]
    fn read_slot_slice(&self, head: usize, slot: usize, out: &mut [f32; BRAIN_SLOT_DIM]) {
        let local_page = slot / BRAIN_SLOTS_PER_PAGE;
        let page_idx = head * BRAIN_PAGES_PER_HEAD + local_page;
        if let Some(ref page) = self.pages[page_idx] {
            let off = (slot % BRAIN_SLOTS_PER_PAGE) * BRAIN_SLOT_DIM;
            out.copy_from_slice(&page[off..off + BRAIN_SLOT_DIM]);
        } else {
            for d in 0..BRAIN_SLOT_DIM {
                out[d] = brain_basis_slot_elem(self.seed, head, slot, d);
            }
        }
    }

    #[inline]
    fn route_head(&self, head: usize, state: &[f32; BRAIN_STATE_DIM]) -> ((usize, f32), (usize, f32)) {
        let du = dot_f32(&self.router_u[head], state);
        let dv = dot_f32(&self.router_v[head], state);
        hf_route_2d_page_local(du, dv, 1.35, false)
    }

    fn forward_cached(&self, state: &[f32; BRAIN_STATE_DIM]) -> ForwardCache {
        let mut slots = [(0usize, 0usize, 0.0_f32); 8];
        let mut e = [0.0_f32; BRAIN_SLOT_DIM];
        let head_scale = 0.25_f32;

        for head in 0..BRAIN_HEADS {
            let ((s0, w0), (s1, w1)) = self.route_head(head, state);
            let sw0 = w0 * head_scale;
            let sw1 = w1 * head_scale;
            slots[head * 2] = (head, s0, sw0);
            slots[head * 2 + 1] = (head, s1, sw1);
            self.read_slot_into(head, s0, &mut e, sw0);
            self.read_slot_into(head, s1, &mut e, sw1);
        }

        let mut pre_gate = [0.0_f32; BRAIN_TRUNK_DIM];
        let mut gate_sig = [0.0_f32; BRAIN_TRUNK_DIM];
        let mut val_lin = [0.0_f32; BRAIN_TRUNK_DIM];
        let mut h = [0.0_f32; BRAIN_TRUNK_DIM];
        for i in 0..BRAIN_TRUNK_DIM {
            let off = i * BRAIN_SLOT_DIM;
            let pg = (dot_f32(&self.w_gate[off..off + BRAIN_SLOT_DIM], &e) + self.b_trunk[i])
                .clamp(-12.0, 12.0);
            let vl = dot_f32(&self.w_val[off..off + BRAIN_SLOT_DIM], &e);
            let sig = 1.0 / (1.0 + (-pg).exp());
            let g_act = pg * sig;
            pre_gate[i] = pg;
            gate_sig[i] = sig;
            val_lin[i] = vl;
            h[i] = g_act * vl;
        }

        let mut logits = [0.0_f32; BRAIN_ACTIONS];
        let mut max_l = f32::NEG_INFINITY;
        for a in 0..BRAIN_ACTIONS {
            let off = a * BRAIN_TRUNK_DIM;
            let l = dot_f32(&self.w_pi[off..off + BRAIN_TRUNK_DIM], &h) + self.b_pi[a];
            let lc = if l.is_finite() { l } else { 0.0 };
            logits[a] = lc;
            if lc > max_l {
                max_l = lc;
            }
        }
        let mut pi = [0.0_f32; BRAIN_ACTIONS];
        let mut sum_exp = 0.0_f32;
        for a in 0..BRAIN_ACTIONS {
            let ex = (logits[a] - max_l).clamp(-20.0, 0.0).exp();
            pi[a] = ex;
            sum_exp += ex;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-9);
        for p in &mut pi {
            *p *= inv_sum;
        }

        let v_raw = dot_f32(&self.w_v, &h) + self.b_v;
        let value = if v_raw.is_finite() {
            v_raw.tanh()
        } else {
            0.0
        };

        let mut msg = [0.0_f32; BRAIN_MSG_DIM];
        for m in 0..BRAIN_MSG_DIM {
            let off = m * BRAIN_TRUNK_DIM;
            let r = dot_f32(&self.w_msg[off..off + BRAIN_TRUNK_DIM], &h);
            msg[m] = if r.is_finite() { r.tanh() } else { 0.0 };
        }

        ForwardCache {
            slots,
            e,
            pre_gate,
            gate_sig,
            val_lin,
            h,
            pi,
            value,
            msg,
        }
    }

    fn readouts_from_trunk(&self, h: &[f32; BRAIN_TRUNK_DIM]) -> ([f32; BRAIN_ACTIONS], f32, [f32; BRAIN_MSG_DIM]) {
        let mut logits = [0.0_f32; BRAIN_ACTIONS];
        let mut max_l = f32::NEG_INFINITY;
        for a in 0..BRAIN_ACTIONS {
            let off = a * BRAIN_TRUNK_DIM;
            let l = dot_f32(&self.w_pi[off..off + BRAIN_TRUNK_DIM], h) + self.b_pi[a];
            let lc = if l.is_finite() { l } else { 0.0 };
            logits[a] = lc;
            if lc > max_l {
                max_l = lc;
            }
        }
        let mut pi = [0.0_f32; BRAIN_ACTIONS];
        let mut sum_exp = 0.0_f32;
        for a in 0..BRAIN_ACTIONS {
            let ex = (logits[a] - max_l).clamp(-20.0, 0.0).exp();
            pi[a] = ex;
            sum_exp += ex;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-9);
        for p in &mut pi {
            *p *= inv_sum;
        }
        let v_raw = dot_f32(&self.w_v, h) + self.b_v;
        let value = if v_raw.is_finite() { v_raw.tanh() } else { 0.0 };
        let mut msg = [0.0_f32; BRAIN_MSG_DIM];
        for m in 0..BRAIN_MSG_DIM {
            let off = m * BRAIN_TRUNK_DIM;
            let r = dot_f32(&self.w_msg[off..off + BRAIN_TRUNK_DIM], h);
            msg[m] = if r.is_finite() { r.tanh() } else { 0.0 };
        }
        (pi, value, msg)
    }

    fn pack_brain_output(
        c: &ForwardCache,
        pi: [f32; BRAIN_ACTIONS],
        value: f32,
        msg: [f32; BRAIN_MSG_DIM],
        loops_used: u8,
    ) -> BrainOutput {
        let mut top_action = 0usize;
        let mut top_prob = pi[0];
        for (a, &p) in pi.iter().enumerate().skip(1) {
            if p > top_prob {
                top_prob = p;
                top_action = a;
            }
        }
        let mut active_slots = [0u16; 8];
        for (i, &(_, slot, _)) in c.slots.iter().enumerate() {
            active_slots[i] = slot as u16;
        }
        let mut pos_bits = 0u64;
        let mut neg_bits = 0u64;
        for (m, &val) in msg.iter().enumerate() {
            if val > 0.15 {
                pos_bits |= 1u64 << m;
            } else if val < -0.15 {
                neg_bits |= 1u64 << m;
            }
        }
        for (a, &prob) in pi.iter().enumerate() {
            if prob > 0.095 {
                pos_bits |= 1u64 << (16 + a);
            } else if prob < 0.030 {
                neg_bits |= 1u64 << (16 + a);
            }
        }
        for (k, &hv) in c.h.iter().take(32).enumerate() {
            if hv > 0.15 {
                pos_bits |= 1u64 << (32 + k);
            } else if hv < -0.15 {
                neg_bits |= 1u64 << (32 + k);
            }
        }
        BrainOutput {
            pi,
            value,
            msg,
            trit_msg: BalTrit64::new(pos_bits, neg_bits),
            top_action,
            top_prob,
            active_slots,
            loops_used,
        }
    }

    /// Strictly $O(1)$ constant-time inference over the 16.00 MiB bank.
    pub fn infer_o1(&self, state: &[f32; BRAIN_STATE_DIM]) -> BrainOutput {
        let c = self.forward_cached(state);
        Self::pack_brain_output(&c, c.pi, c.value, c.msg, 1)
    }

    /// Adaptive looped inference (`1..=3` loops) with `BalTrit64` early exit + RWKV-7 recurrent blend.
    pub fn infer_looped_o1(&self, state: &[f32; BRAIN_STATE_DIM], max_loops: usize) -> BrainOutput {
        let mut c = self.forward_cached(state);
        let loops = max_loops.clamp(1, 3);
        if loops <= 1 {
            return Self::pack_brain_output(&c, c.pi, c.value, c.msg, 1);
        }
        let mut h_rec = self.rec_state;
        rwkv7_baltrit_state_step(&mut h_rec, state, 0.30);
        let mut cur_state = *state;
        let mut loops_done = 1u8;
        for _ in 1..loops {
            let prev_sig = BalTrit64::from_f32_deadzone(&c.h, 0.08);
            for j in 0..BRAIN_STATE_DIM {
                let fb = c.h[j] * 0.25 + h_rec[j] * 0.20;
                cur_state[j] = (0.78 * cur_state[j] + 0.22 * fb).clamp(-1.0, 1.0);
            }
            let c_next = self.forward_cached(&cur_state);
            for j in 0..BRAIN_TRUNK_DIM {
                c.h[j] = (0.68 * c.h[j] + 0.32 * c_next.h[j]).clamp(-6.0, 6.0);
            }
            rwkv7_baltrit_state_step(&mut h_rec, &c.h, 0.20);
            loops_done += 1;
            let new_sig = BalTrit64::from_f32_deadzone(&c.h, 0.08);
            let flips = ((prev_sig.pos ^ new_sig.pos) | (prev_sig.neg ^ new_sig.neg)).count_ones();
            if prev_sig.sign_conflict_mask(new_sig) == 0 && flips <= 4 {
                break;
            }
        }
        let (pi, value, msg) = self.readouts_from_trunk(&c.h);
        Self::pack_brain_output(&c, pi, value, msg, loops_done)
    }

    pub fn build_ternary_trunk_shadow(&self) -> TernaryTrunkShadow {
        TernaryTrunkShadow::from_swiglu(&self.w_gate, &self.w_val, BRAIN_TRUNK_DIM, BRAIN_SLOT_DIM)
    }

    fn compute_loss_for_sample(cache: &ForwardCache, sample: &TrainSample) -> f32 {
        let mut ce = 0.0_f32;
        for a in 0..BRAIN_ACTIONS {
            let t = sample.target_pi[a];
            if t > 0.0 {
                ce -= t * cache.pi[a].max(1e-6).ln();
            }
        }
        let dv = cache.value - sample.target_v;
        let v_mse = 0.5 * dv * dv;
        let mut msg_mse = 0.0_f32;
        for m in 0..BRAIN_MSG_DIM {
            let dm = cache.msg[m] - sample.target_msg[m];
            msg_mse += dm * dm;
        }
        msg_mse *= 0.25 / (BRAIN_MSG_DIM as f32);
        ce + v_mse + msg_mse
    }

    pub fn eval_loss(&self, samples: &[TrainSample]) -> f32 {
        if samples.is_empty() {
            return self.last_loss;
        }
        let mut sum = 0.0_f64;
        for s in samples {
            let c = self.forward_cached(&s.state);
            sum += Self::compute_loss_for_sample(&c, s) as f64;
        }
        (sum / (samples.len() as f64)) as f32
    }

    /// Transformer-speed parallel batch training across `ParallelPool`.
    pub fn train_batch_parallel(
        &mut self,
        samples: &[TrainSample],
        pool: &ParallelPool,
        lr_base: f32,
        elastic_lambda: f32,
    ) -> TrainBatchMetrics {
        let t0 = Instant::now();
        if samples.is_empty() {
            return TrainBatchMetrics {
                loss_before: self.last_loss,
                loss_after: self.last_loss,
                samples_per_sec: 0.0,
                elapsed_ms: 0.0,
            };
        }

        let n = samples.len();
        let n_chunks = pool.thread_count().max(1).min(n);
        let chunk_sz = (n + n_chunks - 1) / n_chunks;
        let mut chunk_accums: Vec<GradAccum> = (0..n_chunks).map(|_| GradAccum::new()).collect();
        let ptr = SendSlicePtr::new(&mut chunk_accums);
        let brain_ref: &Brain16M = self;

        pool.par_for(n_chunks, 1, |cs, ce| {
            for ci in cs..ce {
                let start = ci * chunk_sz;
                let end = (start + chunk_sz).min(n);
                if start >= end {
                    continue;
                }
                // SAFETY: Each chunk index `ci` in `0..n_chunks` maps uniquely to a disjoint slot in `chunk_accums`.
                let acc = unsafe { ptr.get_mut(ci) };
                for s in &samples[start..end] {
                    let c = brain_ref.forward_cached(&s.state);
                    let loss = Self::compute_loss_for_sample(&c, s);
                    acc.loss_sum += loss as f64;
                    acc.count += 1;

                    let mut dh = [0.0_f32; BRAIN_TRUNK_DIM];

                    // Policy head gradient
                    for a in 0..BRAIN_ACTIONS {
                        let d_logit = c.pi[a] - s.target_pi[a];
                        acc.d_b_pi[a] += d_logit;
                        let off = a * BRAIN_TRUNK_DIM;
                        simd_axpy_f32(&mut acc.d_w_pi[off..off + BRAIN_TRUNK_DIM], &c.h, d_logit);
                        simd_axpy_f32(&mut dh, &brain_ref.w_pi[off..off + BRAIN_TRUNK_DIM], d_logit);
                    }

                    // Value head gradient
                    let d_v = (c.value - s.target_v) * (1.0 - c.value * c.value);
                    acc.d_b_v += d_v;
                    simd_axpy_f32(&mut acc.d_w_v, &c.h, d_v);
                    simd_axpy_f32(&mut dh, &brain_ref.w_v, d_v);

                    // Cooperative message head gradient
                    let msg_scale = 0.5 / (BRAIN_MSG_DIM as f32);
                    for m in 0..BRAIN_MSG_DIM {
                        let dm = msg_scale * (c.msg[m] - s.target_msg[m]) * (1.0 - c.msg[m] * c.msg[m]);
                        let off = m * BRAIN_TRUNK_DIM;
                        simd_axpy_f32(&mut acc.d_w_msg[off..off + BRAIN_TRUNK_DIM], &c.h, dm);
                        simd_axpy_f32(&mut dh, &brain_ref.w_msg[off..off + BRAIN_TRUNK_DIM], dm);
                    }

                    // SwiGLU trunk + active expert slots gradient
                    let mut de = [0.0_f32; BRAIN_SLOT_DIM];
                    for i in 0..BRAIN_TRUNK_DIM {
                        let sig = c.gate_sig[i];
                        let pg = c.pre_gate[i];
                        let g_act = pg * sig;
                        let d_gate_act = dh[i] * c.val_lin[i];
                        let d_pg = d_gate_act * (sig + g_act * (1.0 - sig));
                        let d_vl = dh[i] * g_act;
                        acc.d_b_trunk[i] += d_pg;

                        let off = i * BRAIN_SLOT_DIM;
                        simd_axpy_f32(&mut acc.d_w_gate[off..off + BRAIN_SLOT_DIM], &c.e, d_pg);
                        simd_axpy_f32(&mut acc.d_w_val[off..off + BRAIN_SLOT_DIM], &c.e, d_vl);
                        simd_axpy_f32(&mut de, &brain_ref.w_gate[off..off + BRAIN_SLOT_DIM], d_pg);
                        simd_axpy_f32(&mut de, &brain_ref.w_val[off..off + BRAIN_SLOT_DIM], d_vl);
                    }

                    let mut slot_a = [0.0_f32; BRAIN_SLOT_DIM];
                    let mut slot_b = [0.0_f32; BRAIN_SLOT_DIM];
                    for head in 0..BRAIN_HEADS {
                        let (h0, s0, w0) = c.slots[head * 2];
                        let (h1, s1, w1) = c.slots[head * 2 + 1];
                        brain_ref.read_slot_slice(h0, s0, &mut slot_a);
                        brain_ref.read_slot_slice(h1, s1, &mut slot_b);
                        let diff = (dot_f32(&de, &slot_a) - dot_f32(&de, &slot_b)) * (w0 * w1) * 16.0;
                        let du = diff.clamp(-0.9, 0.9);
                        simd_axpy_f32(&mut acc.d_ru[head], &s.state, du);
                        simd_axpy_f32(&mut acc.d_rv[head], &s.state, -du * 0.5);
                    }
                    for &(head, slot, w) in &c.slots {
                        let key = ((head as u32) << 12) | (slot as u32);
                        let entry = acc
                            .slot_grads
                            .entry(key)
                            .or_insert_with(|| vec![0.0_f32; BRAIN_SLOT_DIM]);
                        simd_axpy_f32(entry, &de, w);
                    }
                }
            }
        });

        let mut total_count = 0usize;
        let mut total_loss = 0.0_f64;
        for ch in &chunk_accums {
            total_count += ch.count;
            total_loss += ch.loss_sum;
        }
        let loss_before = if total_count > 0 {
            (total_loss / (total_count as f64)) as f32
        } else {
            self.last_loss
        };
        self.brain_apply_accum_grads(&chunk_accums, total_count, lr_base, elastic_lambda);

        let loss_after = self.eval_loss(samples);
        self.last_loss = loss_after;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let samples_per_sec = if elapsed_ms > 0.0 {
            (n as f64) * 1000.0 / elapsed_ms
        } else {
            n as f64 * 1000.0
        };

        TrainBatchMetrics {
            loss_before,
            loss_after,
            samples_per_sec,
            elapsed_ms,
        }
    }

    fn brain_apply_accum_grads(
        &mut self,
        chunk_accums: &[GradAccum],
        total_count: usize,
        lr_base: f32,
        elastic_lambda: f32,
    ) {
        let inv_n = 1.0 / (total_count.max(1) as f32);
        let decay = (1.0 + 0.002 * (self.steps_since_shift as f32)).sqrt();
        let lr = (lr_base * self.plasticity / decay).clamp(0.002, 0.18);
        let lr_slots = (lr * 2.4).clamp(0.004, 0.35);

        let mut g_pi = vec![0.0_f32; self.w_pi.len()];
        let mut g_b_pi = [0.0_f32; BRAIN_ACTIONS];
        let mut g_v = [0.0_f32; BRAIN_TRUNK_DIM];
        let mut g_b_trunk = [0.0_f32; BRAIN_TRUNK_DIM];
        let mut g_bv = 0.0_f32;
        let mut g_msg = vec![0.0_f32; self.w_msg.len()];
        let mut g_gate = vec![0.0_f32; self.w_gate.len()];
        let mut g_val = vec![0.0_f32; self.w_val.len()];
        let mut g_ru = [[0.0_f32; BRAIN_STATE_DIM]; BRAIN_HEADS];
        let mut g_rv = [[0.0_f32; BRAIN_STATE_DIM]; BRAIN_HEADS];
        let mut slot_totals: BTreeMap<u32, Vec<f32>> = BTreeMap::new();

        for ch in chunk_accums {
            simd_axpy_f32(&mut g_pi, &ch.d_w_pi, inv_n);
            simd_axpy_f32(&mut g_b_pi, &ch.d_b_pi, inv_n);
            simd_axpy_f32(&mut g_v, &ch.d_w_v, inv_n);
            simd_axpy_f32(&mut g_b_trunk, &ch.d_b_trunk, inv_n);
            g_bv += ch.d_b_v * inv_n;
            simd_axpy_f32(&mut g_msg, &ch.d_w_msg, inv_n);
            simd_axpy_f32(&mut g_gate, &ch.d_w_gate, inv_n);
            simd_axpy_f32(&mut g_val, &ch.d_w_val, inv_n);
            for h in 0..BRAIN_HEADS {
                simd_axpy_f32(&mut g_ru[h], &ch.d_ru[h], inv_n);
                simd_axpy_f32(&mut g_rv[h], &ch.d_rv[h], inv_n);
            }
            for (k, gvec) in &ch.slot_grads {
                let dst = slot_totals
                    .entry(*k)
                    .or_insert_with(|| vec![0.0_f32; BRAIN_SLOT_DIM]);
                simd_axpy_f32(dst, gvec, inv_n);
            }
        }

        baltrit64_sam_lite_step(&mut self.w_pi, &g_pi, Some(&self.anchor_w_pi), lr, elastic_lambda, 4.0);
        baltrit64_sam_lite_step(&mut self.b_pi, &g_b_pi, None, lr, 0.0, 4.0);
        baltrit64_sam_lite_step(&mut self.w_v, &g_v, Some(&self.anchor_w_v), lr, elastic_lambda, 4.0);
        baltrit64_sam_lite_step(&mut self.b_trunk, &g_b_trunk, None, lr, 0.0, 4.0);
        self.b_v = (self.b_v - lr * g_bv.clamp(-1.5, 1.5)).clamp(-3.0, 3.0);
        baltrit64_sam_lite_step(&mut self.w_msg, &g_msg, None, lr, 0.0, 4.0);
        baltrit64_sam_lite_step(&mut self.w_gate, &g_gate, Some(&self.anchor_w_gate), lr, elastic_lambda, 4.0);
        baltrit64_sam_lite_step(&mut self.w_val, &g_val, Some(&self.anchor_w_val), lr, elastic_lambda, 4.0);
        for h in 0..BRAIN_HEADS {
            baltrit64_sam_lite_step(&mut self.router_u[h], &g_ru[h], None, lr * 0.75, 0.001, 1.8);
            baltrit64_sam_lite_step(&mut self.router_v[h], &g_rv[h], None, lr * 0.75, 0.001, 1.8);
        }
        for (key, gvec) in slot_totals {
            let head = ((key >> 12) & 0xF) as usize;
            let slot = (key & 0xFFF) as usize;
            self.modified_slots.insert(key);
            let grad_sq = simd_dot_f32(&gvec, &gvec);
            let prev_f = self.slot_fisher.get(&key).copied().unwrap_or(0.05);
            self.slot_fisher.insert(key, (prev_f * 0.96 + grad_sq).clamp(1e-5, 1e4));
            let page = self.ensure_page_mut(head, slot);
            let off = (slot % BRAIN_SLOTS_PER_PAGE) * BRAIN_SLOT_DIM;
            baltrit64_sam_lite_step(&mut page[off..off + BRAIN_SLOT_DIM], &gvec, None, lr_slots, 0.0, 2.5);
        }
        simd_lerp_inplace_f32(&mut self.anchor_w_pi, &self.w_pi, 0.005);
        simd_lerp_inplace_f32(&mut self.anchor_w_v, &self.w_v, 0.005);
        simd_lerp_inplace_f32(&mut self.anchor_w_gate, &self.w_gate, 0.005);
        simd_lerp_inplace_f32(&mut self.anchor_w_val, &self.w_val, 0.005);

        self.train_steps += 1;
        self.steps_since_shift += 1;
        if self.is_convergent {
            self.plasticity = (self.plasticity * 0.985 + 0.015 * 1.0).clamp(0.75, 2.2);
        }
    }

    pub fn notify_demand_shift(&mut self) {
        self.steps_since_shift = 0;
        self.plasticity = (self.plasticity * 1.45).clamp(1.10, 2.20);
    }

    fn apply_merge_candidate(
        &self,
        teacher: &Brain16M,
        ranked_keys: &[u32],
        top_k: usize,
        tau: f32,
        conic_w: f32,
        use_slerp: bool,
    ) -> Brain16M {
        let mut cand = self.clone();
        let t = tau.clamp(0.05, 0.90);
        let omt = 1.0 - t;
        for h in 0..BRAIN_HEADS {
            ties_distill_slice(&mut cand.router_u[h], &teacher.router_u[h], t, 1.8);
            ties_distill_slice(&mut cand.router_v[h], &teacher.router_v[h], t, 1.8);
        }
        if use_slerp {
            slerp_4d_glome_slice(&mut cand.w_gate, &teacher.w_gate, t, conic_w, 4.0);
            slerp_4d_glome_slice(&mut cand.w_val, &teacher.w_val, t, conic_w, 4.0);
            slerp_4d_glome_slice(&mut cand.w_pi, &teacher.w_pi, t, conic_w, 4.0);
            slerp_4d_glome_slice(&mut cand.w_msg, &teacher.w_msg, t, conic_w, 4.0);
        } else {
            ties_distill_slice(&mut cand.w_gate, &teacher.w_gate, t, 4.0);
            ties_distill_slice(&mut cand.w_val, &teacher.w_val, t, 4.0);
            ties_distill_slice(&mut cand.w_pi, &teacher.w_pi, t, 4.0);
            ties_distill_slice(&mut cand.w_msg, &teacher.w_msg, t, 4.0);
        }
        ties_distill_slice(&mut cand.b_trunk, &teacher.b_trunk, t, 4.0);
        ties_distill_slice(&mut cand.w_v, &teacher.w_v, t, 4.0);
        cand.b_v = omt * cand.b_v + t * teacher.b_v;
        ties_distill_slice(&mut cand.b_pi, &teacher.b_pi, t, 4.0);

        let mut teacher_slot = [0.0_f32; BRAIN_SLOT_DIM];
        let keep = top_k.min(ranked_keys.len());
        for &key in &ranked_keys[..keep] {
            let head = ((key >> 12) & 0xF) as usize;
            let slot = (key & 0xFFF) as usize;
            teacher.read_slot_slice(head, slot, &mut teacher_slot);
            cand.modified_slots.insert(key);
            let tf = teacher.slot_fisher.get(&key).copied().unwrap_or(0.25);
            let cf = cand.slot_fisher.get(&key).copied().unwrap_or(0.05);
            cand.slot_fisher.insert(key, (omt * cf + t * tf).max(1e-5));
            let page = cand.ensure_page_mut(head, slot);
            let off = (slot % BRAIN_SLOTS_PER_PAGE) * BRAIN_SLOT_DIM;
            let dst = &mut page[off..off + BRAIN_SLOT_DIM];
            if use_slerp {
                slerp_4d_glome_slice(dst, &teacher_slot, t, conic_w, 2.5);
            } else {
                ties_distill_slice(dst, &teacher_slot, t, 2.5);
            }
        }
        cand
    }

    /// Beneficial `BalTrit64` TIES distillation from a convergent teacher brain into a working brain.
    pub fn distill_from(&mut self, teacher: &Brain16M, tau: f32) {
        let ranked = rank_slots_by_fisher(
            &teacher.modified_slots,
            &teacher.slot_fisher,
            teacher.modified_slots.len(),
        );
        let mut next = self.apply_merge_candidate(teacher, &ranked, ranked.len(), tau, 1.0, false);
        next.evolution_gen = self.evolution_gen + 1;
        next.last_loss = teacher.last_loss;
        next.elo = self.elo;
        next.glicko_rd = self.glicko_rd;
        *self = next;
    }

    /// Verified Fisher-ranked TIES + 4D Glome $S^3$ SLERP merge grid with W1.58A8 screening & anchor gate.
    pub fn distill_verified_grid(
        &mut self,
        teacher: &Brain16M,
        eval_samples: &[TrainSample],
        anchor_samples: &[TrainSample],
    ) -> (bool, f32, bool) {
        let val_before = self.eval_loss(eval_samples);
        let anc_before = self.eval_loss(anchor_samples);
        let ranked = rank_slots_by_fisher(
            &teacher.modified_slots,
            &teacher.slot_fisher,
            teacher.modified_slots.len().max(1),
        );
        let mut candidates = Vec::with_capacity(MERGE_GRID_SPECS.len());
        for &spec in &MERGE_GRID_SPECS {
            let top_k = (((ranked.len() as f32) * spec.fisher_frac).ceil() as usize).clamp(0, ranked.len());
            let cand = self.apply_merge_candidate(
                teacher,
                &ranked,
                top_k,
                spec.tau,
                spec.conic_w,
                spec.use_slerp,
            );
            candidates.push((spec, cand));
        }
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        if let Some(s) = eval_samples.first() {
            let probe = self.forward_cached(&s.state);
            let trunks: Vec<(&[f32], &[f32])> = candidates
                .iter()
                .map(|(_, c)| (c.w_gate.as_slice(), c.w_val.as_slice()))
                .collect();
            let (screened, _) = screen_merge_candidates_w158(&trunks, &probe.e, &probe.h, &self.b_trunk);
            if screened.len() == candidates.len() {
                order = screened;
            }
        }
        let mut best: Option<(usize, f32, bool, f32, f32)> = None;
        for idx in order.into_iter().take(4) {
            let (spec, ref cand) = candidates[idx];
            let v_after = cand.eval_loss(eval_samples);
            let a_after = cand.eval_loss(anchor_samples);
            if v_after < val_before - 0.0005 && a_after <= anc_before * 1.02 + 0.01 {
                let score = v_after + 0.5 * a_after;
                let replace = match best {
                    None => true,
                    Some((_, _, _, best_sc, _)) => score < best_sc,
                };
                if replace {
                    best = Some((idx, spec.tau, spec.use_slerp, score, v_after));
                }
            }
        }
        if let Some((best_idx, tau, used_slerp, _, best_v_after)) = best {
            let (_, mut win) = candidates.swap_remove(best_idx);
            win.evolution_gen = self.evolution_gen + 1;
            win.last_loss = best_v_after;
            *self = win;
            return (true, tau, used_slerp);
        }
        (false, 0.0, false)
    }
}

/// Lightweight deterministic Work+Play state transition step grounded in `hf_4d_glome_lift_f32`.
fn simulate_action_transition(
    state: &[f32; BRAIN_STATE_DIM],
    role: BrainRole,
    action: usize,
) -> ([f32; BRAIN_STATE_DIM], f32) {
    let mut next = *state;
    let a = action % BRAIN_ACTIONS;
    let glome = hf_glome_lift(
        [
            state[a % BRAIN_STATE_DIM],
            state[(a + 13) % BRAIN_STATE_DIM],
            ((a as f32) - 7.5) * 0.12,
        ],
        [state[0], state[1], state[2]],
        1.15 + 0.1 * ((role as usize) as f32),
    );
    for k in 0..4 {
        let idx = (a * 3 + k * 7) % BRAIN_STATE_DIM;
        next[idx] = (next[idx] * 0.72 + glome[k] * 0.35).tanh();
    }

    // Domain reward estimate from current workspace state signals:
    // slots 0..16 encode health/perf/bugs/creativity demand
    let bug_urgency = state[8].max(0.0);
    let opt_headroom = state[4].max(0.0);
    let ecc_deficit = state[12].max(0.0);
    let r = match role {
        BrainRole::BugHunter => {
            if a == 0 || a == 1 || a == 11 {
                0.35 + 0.55 * bug_urgency
            } else if a == 4 || a == 5 || a == 8 {
                0.25 + 0.35 * bug_urgency
            } else {
                0.10 + 0.15 * glome[0].abs()
            }
        }
        BrainRole::Optimization => {
            if a == 0 || a == 8 || a == 12 {
                0.32 + 0.50 * opt_headroom
            } else if a == 2 || a == 3 || a == 9 {
                0.22 + 0.35 * opt_headroom
            } else {
                0.10 + 0.15 * glome[1].abs()
            }
        }
        BrainRole::Eccentricity => {
            if a == 0 || a == 1 || a == 6 || a == 15 {
                0.30 + 0.52 * ecc_deficit
            } else {
                0.12 + 0.18 * glome[2].abs()
            }
        }
        BrainRole::Coordinator => {
            if bug_urgency > 0.35 && (a == 0 || a == 2) {
                0.50 + 0.40 * bug_urgency
            } else if opt_headroom > 0.35 && (a == 3 || a == 6 || a == 8) {
                0.45 + 0.35 * opt_headroom
            } else {
                0.20 + 0.25 * (ecc_deficit + glome[3].abs()).min(1.0)
            }
        }
    };
    (next, r.clamp(-1.0, 1.0))
}

/// AlphaZero stochastic PUCT search over the 16 action branches using LHL Dirichlet root noise,
/// uncached jittered rollouts, Welford uncertainty bonus, and policy-sampled 2-ply lookahead.
pub fn run_puct_search(
    brain: &Brain16M,
    root_state: &[f32; BRAIN_STATE_DIM],
    sims: usize,
    c_puct: f32,
    explore_seed: u64,
) -> PuctResult {
    let root_out = brain.infer_o1(root_state);
    let (mut stream, dir_alpha, dir_eps) = if explore_seed != 0 {
        let mut seed_b = [0u8; 32];
        for (i, chunk) in seed_b.chunks_exact_mut(8).enumerate() {
            chunk.copy_from_slice(
                &splitmix64(explore_seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))).to_le_bytes(),
            );
        }
        (DeepEntropyStream::from_seed_bytes(seed_b, "brains_puct", false), 0.35, 0.25_f32)
    } else {
        (DeepEntropyStream::from_hw_lhl("brains_puct_live"), 0.30, 0.22_f32)
    };
    let out = run_stochastic_puct_16(
        root_state,
        &root_out.pi,
        root_out.value,
        sims,
        c_puct,
        dir_alpha,
        dir_eps,
        &mut stream,
        |s| {
            let co = brain.infer_o1(s);
            (co.pi, co.value, co.top_action)
        },
        |s, a| simulate_action_transition(s, brain.role, a),
    );
    PuctResult {
        pi: out.pi,
        best_action: out.best_action,
        root_value: out.root_value,
        q_values: out.q_values,
        sims: out.sims,
    }
}

#[derive(Clone, Debug)]
pub struct WorkspaceBrainSignals {
    pub ws_fp: String,
    pub msop_health: f32,
    pub engine_models_ms: f32,
    pub opt_pct: f32,
    pub active_missions: usize,
    pub bug_open_total: usize,
    pub bug_crit_high: usize,
    pub bug_fixed: usize,
    pub campaign_pct: f32,
    pub mean_ecc: f32,
    pub phil_align: f32,
    pub good_new: usize,
    pub base_state: [f32; BRAIN_STATE_DIM],
}

impl Default for WorkspaceBrainSignals {
    fn default() -> Self {
        Self {
            ws_fp: String::new(),
            msop_health: 0.0,
            engine_models_ms: 0.0,
            opt_pct: 0.0,
            active_missions: 0,
            bug_open_total: 0,
            bug_crit_high: 0,
            bug_fixed: 0,
            campaign_pct: 0.0,
            mean_ecc: 0.0,
            phil_align: 0.0,
            good_new: 0,
            base_state: [0.0_f32; BRAIN_STATE_DIM],
        }
    }
}

pub fn encode_workspace_state(workspace: &Path) -> WorkspaceBrainSignals {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let mut sig = WorkspaceBrainSignals {
        ws_fp: ws_fp.clone(),
        ..WorkspaceBrainSignals::default()
    };

    if let Ok(kb_txt) = fs::read_to_string(workspace.join("DEEP_CALC_KB.txt")) {
        for line in kb_txt.lines() {
            if let Some(rest) = line.strip_prefix("MSOP|") {
                for p in rest.split('|') {
                    if let Some(v) = p.strip_prefix("overall_health=") {
                        sig.msop_health = v.trim().parse().unwrap_or(90.0);
                    }
                }
            } else if let Some(rest) = line.strip_prefix("ENGINE|") {
                for p in rest.split('|') {
                    if let Some(v) = p.strip_prefix("models_avg=") {
                        sig.engine_models_ms = v.trim_end_matches("ms").parse().unwrap_or(25.0);
                    }
                }
            }
        }
    }

    let opt = load_or_seed_opt_missions(workspace);
    let tot_u: usize = opt.missions.iter().map(|m| m.units_total).sum();
    let done_u: usize = opt.missions.iter().map(|m| m.units_done).sum();
    sig.opt_pct = if tot_u > 0 {
        (done_u as f32) / (tot_u as f32)
    } else {
        0.0
    };
    sig.active_missions = opt
        .missions
        .iter()
        .filter(|m| m.status != "PRUNED" && m.status != "DONE")
        .count();

    let bh = read_bug_hunt_summary(workspace);
    sig.bug_open_total = bh.open_total;
    sig.bug_crit_high = bh.open_critical + bh.open_high;
    sig.bug_fixed = bh.fixed_total;

    let camp = load_or_seed_campaign(workspace);
    let ct: usize = camp.stages.iter().map(|s| s.units_total).sum();
    let cd: usize = camp.stages.iter().map(|s| s.units_done).sum();
    sig.campaign_pct = if ct > 0 { (cd as f32) / (ct as f32) } else { 0.0 };

    let jrn = read_journal_summary(workspace);
    sig.mean_ecc = jrn.last_mean_ecc as f32;
    sig.phil_align = jrn.last_phil_align as f32;
    sig.good_new = read_good_results_summary(workspace).new_count;
    let arch = read_arch_audit_summary(workspace);

    // Pack normalized 64-D domain vector enriched with 4D glome conformal embedding
    let mut s = [0.0_f32; BRAIN_STATE_DIM];
    s[0] = (sig.msop_health / 100.0).clamp(0.0, 1.0);
    s[1] = (1.0 - sig.msop_health / 100.0).clamp(0.0, 1.0);
    s[2] = (sig.engine_models_ms / 100.0).clamp(0.0, 1.0);
    s[3] = sig.opt_pct.clamp(0.0, 1.0);
    s[4] = (1.0 - s[0]).max((sig.engine_models_ms / 150.0).min(1.0)); // opt headroom
    s[5] = ((sig.active_missions as f32) / 9.0).clamp(0.0, 1.0);
    s[6] = ((sig.good_new as f32) / 10.0).clamp(0.0, 1.0);
    s[7] = if arch.exists {
        ((100usize.saturating_sub(arch.arch_health) as f32) / 60.0).clamp(0.0, 1.0)
    } else {
        ((opt.total_good_results as f32) / 100.0).clamp(0.0, 1.0)
    };
    s[8] = if sig.bug_crit_high > 0 {
        (0.6 + 0.08 * (sig.bug_crit_high as f32)).min(1.0)
    } else if sig.bug_open_total > 0 {
        (0.2 + 0.008 * (sig.bug_open_total as f32)).min(0.6)
    } else {
        0.0
    };
    s[9] = ((sig.bug_fixed as f32) / 50.0).clamp(0.0, 1.0);
    s[10] = ((bh.scans_total as f32) / 20.0).clamp(0.0, 1.0);
    s[11] = (bh.open_medium as f32 / 50.0).clamp(0.0, 1.0);
    s[12] = (1.0 - (sig.mean_ecc / 60.0)).clamp(0.1, 1.0); // creativity urgency
    s[13] = (sig.phil_align / 100.0).clamp(0.0, 1.0);
    s[14] = sig.campaign_pct.clamp(0.0, 1.0);
    s[15] = ((camp.total_discoveries as f32) / 100.0).clamp(0.0, 1.0);

    let g0 = hf_glome_lift([s[4], s[8], s[12]], [0.5, 0.5, 0.5], 1.25);
    let g1 = hf_glome_lift([s[0], s[3], s[13]], [0.5, 0.5, 0.5], 1.45);
    let sat_pkt = aisat_workspace_packet(workspace);
    let sat_h = sat_pkt.sat_health_score;
    let fb = ClosedLoopFeedback::load(workspace);
    if fb.kb_present {
        s[15] = (s[15] * 0.85 + sat_h * 0.15).clamp(0.0, 1.0);
        s[2] = (fb.models_avg_ms / 100.0).clamp(0.0, 1.0);
        s[4] = s[4].max((fb.models_avg_ms / 150.0).min(1.0));
    }
    let fp_seed = hf_sha256_seed64(&ws_fp);
    for i in 16..BRAIN_STATE_DIM {
        let base_g = if i < 32 { g0[i % 4] } else { g1[i % 4] };
        let h_jitter = hash_signed_f32(fp_seed, i as u64, 0.25);
        let ctx_t = fb.context_trit64.get(i) as f32;
        let peer_t = fb.peer_cw_trit64.get(i) as f32;
        s[i] = if i >= 32 {
            (0.65 * base_g + 0.15 * h_jitter + 0.12 * ctx_t + 0.08 * peer_t).tanh()
        } else {
            (0.75 * base_g + 0.25 * h_jitter).tanh()
        };
    }
    sig.base_state = s;
    sig
}

fn oracle_best_action(role: BrainRole, sig: &WorkspaceBrainSignals, st: &[f32; BRAIN_STATE_DIM]) -> usize {
    match role {
        BrainRole::Eccentricity => {
            if st[12] > 0.55 {
                0 // fuse_conic_glome_motif
            } else if sig.phil_align < 90.0 {
                8 // audit_philosophy_alignment
            } else if st[14] < 0.5 {
                6 // advance_creative_stage
            } else {
                1 // explore_tension_frontier
            }
        }
        BrainRole::Optimization => {
            if sig.engine_models_ms > 20.0 || st[2] > 0.25 {
                0 // accelerate_tile_amdahl
            } else if sig.good_new >= 3 {
                9 // harvest_good_results
            } else if sig.msop_health < 96.0 {
                13 // recalibrate_msop_health
            } else {
                12 // advance_opt_missions_burst
            }
        }
        BrainRole::BugHunter => {
            if sig.bug_crit_high > 0 {
                11 // promote_top_bug_fix_task
            } else if sig.bug_open_total > 0 {
                8 // check_unsafe_ffi_invariants / triage
            } else {
                0 // full_codebase_bug_sweep
            }
        }
        BrainRole::Coordinator => {
            if sig.bug_crit_high > 0 {
                2 // focus_critical_bug_clearance
            } else if sig.bug_open_total > 0 {
                0 // synergy_bug_then_opt_burst
            } else if sig.engine_models_ms > 20.0 {
                9 // shift_to_low_latency_mode
            } else if sig.msop_health < 96.0 {
                5 // run_msop_rebalance
            } else if sig.good_new >= 2 {
                7 // harvest_and_checkpoint
            } else {
                1 // synergy_creativity_and_opt
            }
        }
    }
}

fn build_work_and_play_batch(
    role: BrainRole,
    sig: &WorkspaceBrainSignals,
    teacher_brain: &Brain16M,
    cycle_seed: u64,
    work_cnt: usize,
    play_cnt: usize,
    emp_bias: f32,
) -> Vec<TrainSample> {
    let mut batch = Vec::with_capacity(work_cnt + play_cnt);

    // 1. Work samples grounded in live workspace state & verified heuristics
    for wi in 0..work_cnt {
        let mut s = sig.base_state;
        for d in 0..BRAIN_STATE_DIM {
            s[d] = (s[d] + hash_signed_f32(cycle_seed ^ 0x1111, ((wi * 64) + d) as u64, 0.08)).clamp(-1.0, 1.0);
        }
        let best_a = oracle_best_action(role, sig, &s);
        let mut pi = [0.01_f32 / ((BRAIN_ACTIONS - 1) as f32); BRAIN_ACTIONS];
        pi[best_a] = 0.85;
        pi[(best_a + 1) % BRAIN_ACTIONS] += 0.14;
        let target_v = (0.35
            + 0.35 * (sig.msop_health / 100.0)
            + 0.20 * ((sig.bug_fixed as f32) / ((sig.bug_fixed + sig.bug_open_total + 1) as f32))
            - 0.25 * (sig.bug_crit_high as f32).min(1.0)
            + 0.22 * emp_bias)
        .clamp(-0.95, 0.95);
        let mut target_msg = [0.0_f32; BRAIN_MSG_DIM];
        target_msg[best_a % BRAIN_MSG_DIM] = 0.85;
        target_msg[(best_a + 4) % BRAIN_MSG_DIM] = target_v;
        batch.push(TrainSample {
            state: s,
            target_pi: pi,
            target_v,
            target_msg,
            reward: target_v,
            is_play: false,
        });
    }

    // 2. Play samples: AlphaZero PUCT counterfactual evolving demand scenarios
    for pi_idx in 0..play_cnt {
        let mut s = sig.base_state;
        let scenario = pi_idx % 5;
        match scenario {
            0 => s[8] = 0.95, // simulated critical bug surge
            1 => {
                s[2] = 0.90;
                s[4] = 0.90;
            } // simulated latency regression
            2 => s[12] = 0.92, // simulated creative stagnation
            3 => s[1] = 0.85,  // simulated MSOP health dip
            _ => {
                s[6] = 0.85;
                s[9] = 0.75;
            } // simulated high breakthrough & fix cadence
        }
        let play_seed = splitmix64(cycle_seed ^ ((pi_idx as u64) + 1) ^ ((role as u64) << 8));
        for d in 16..BRAIN_STATE_DIM {
            s[d] = (0.65 * s[d] + hash_signed_f32(play_seed, d as u64, 0.35)).tanh();
        }
        let puct = run_puct_search(teacher_brain, &s, 12, 1.4, play_seed);
        let heuristic_a = oracle_best_action(role, sig, &s);
        let mut target_pi = puct.pi;
        target_pi[heuristic_a] = (0.75 * target_pi[heuristic_a] + 0.25).min(1.0);
        let norm: f32 = target_pi.iter().sum::<f32>().max(1e-6);
        for p in &mut target_pi {
            *p /= norm;
        }
        let target_v = (0.65 * puct.root_value + 0.35 * (if scenario == 4 { 0.8 } else { 0.35 })).clamp(-0.95, 0.95);
        let mut target_msg = [0.0_f32; BRAIN_MSG_DIM];
        target_msg[puct.best_action % BRAIN_MSG_DIM] = 0.75;
        target_msg[15] = target_v;
        batch.push(TrainSample {
            state: s,
            target_pi,
            target_v,
            target_msg,
            reward: target_v,
            is_play: true,
        });
    }

    batch
}

pub fn evaluate_arena_pair(
    working: &Brain16M,
    convergent: &Brain16M,
    eval_samples: &[TrainSample],
) -> ArenaOutcome {
    let loss_working = working.eval_loss(eval_samples);
    let loss_convergent = convergent.eval_loss(eval_samples);

    let mut wins = 0usize;
    let mut u_work = 0.0_f64;
    let mut u_conv = 0.0_f64;
    let n = eval_samples.len().max(1);

    for s in eval_samples {
        let ow = working.infer_o1(&s.state);
        let oc = convergent.infer_o1(&s.state);
        // Utility = expected alignment with target distribution + value calibration
        let uw = s.target_pi[ow.top_action] - 0.25 * (ow.value - s.target_v).abs();
        let uc = s.target_pi[oc.top_action] - 0.25 * (oc.value - s.target_v).abs();
        u_work += uw as f64;
        u_conv += uc as f64;
        if uc > uw + 1e-4 {
            wins += 1;
        } else if (uc - uw).abs() <= 1e-4 {
            // Tie-break on sample cross-entropy/MSE
            let lw = -ow.pi[ow.top_action].max(1e-6).ln() * (1.0 - s.target_pi[ow.top_action])
                + 0.5 * (ow.value - s.target_v).powi(2);
            let lc = -oc.pi[oc.top_action].max(1e-6).ln() * (1.0 - s.target_pi[oc.top_action])
                + 0.5 * (oc.value - s.target_v).powi(2);
            if lc < lw {
                wins += 1;
            }
        }
    }

    let win_rate = (wins as f32) / (n as f32);
    let utility_delta = ((u_conv - u_work) / (n as f64)) as f32;
    let beneficial = (win_rate >= 0.56 && loss_convergent <= loss_working * 1.005)
        || (loss_convergent < loss_working * 0.992 && utility_delta >= -0.005);

    ArenaOutcome {
        role: working.role,
        loss_working,
        loss_convergent,
        win_rate,
        utility_delta,
        beneficial,
        games: eval_samples.len(),
    }
}

#[derive(Clone, Debug)]
pub struct BrainDirective {
    pub role: BrainRole,
    pub action_idx: usize,
    pub action_name: String,
    pub confidence: f32,
    pub expected_value: f32,
    pub rationale: String,
    pub recommended_dsl: String,
}

pub struct BrainSystemState {
    pub working: [Brain16M; 4],
    pub convergent: [Brain16M; 4],
    pub ws_fp: String,
    pub cycles_total: u64,
    pub work_samples_total: u64,
    pub play_samples_total: u64,
    pub evolutions_total: u64,
    pub last_infer_us: f64,
    pub last_train_sps: f64,
    pub consensus_trit: BalTrit64,
    pub directives: Vec<BrainDirective>,
    pub updated_ts: u64,
}

impl BrainSystemState {
    pub fn new(ws_fp: String) -> Self {
        let working = [
            Brain16M::new(BrainRole::Eccentricity, false),
            Brain16M::new(BrainRole::Optimization, false),
            Brain16M::new(BrainRole::BugHunter, false),
            Brain16M::new(BrainRole::Coordinator, false),
        ];
        let convergent = [
            Brain16M::new(BrainRole::Eccentricity, true),
            Brain16M::new(BrainRole::Optimization, true),
            Brain16M::new(BrainRole::BugHunter, true),
            Brain16M::new(BrainRole::Coordinator, true),
        ];
        let directives = BrainRole::ALL
            .iter()
            .map(|r| BrainDirective {
                role: *r,
                action_idx: 0,
                action_name: r.action_label(0).to_string(),
                confidence: 0.25,
                expected_value: 0.0,
                rationale: "initialized".to_string(),
                recommended_dsl: r.action_dsl(0).to_string(),
            })
            .collect();
        Self {
            working,
            convergent,
            ws_fp,
            cycles_total: 0,
            work_samples_total: 0,
            play_samples_total: 0,
            evolutions_total: 0,
            last_infer_us: 0.0,
            last_train_sps: 0.0,
            consensus_trit: BalTrit64::ZERO,
            directives,
            updated_ts: now_secs(),
        }
    }

    pub fn total_addressable_mb(&self) -> f64 {
        let tot: usize = self
            .working
            .iter()
            .chain(self.convergent.iter())
            .map(|b| b.addressable_bytes())
            .sum();
        (tot as f64) / (1024.0 * 1024.0)
    }

    pub fn avg_working_elo(&self) -> f32 {
        self.working.iter().map(|b| b.elo).sum::<f32>() / 4.0
    }

    pub fn sum_working_gens(&self) -> usize {
        self.working.iter().map(|b| b.evolution_gen).sum()
    }
}

fn run_cooperative_inference_with_possm(
    working: &[Brain16M; 4],
    base_state: &[f32; BRAIN_STATE_DIM],
) -> (
    Vec<BrainOutput>,
    Vec<PuctResult>,
    BalTrit64,
    f64,
    stackc_lm::deep_sfb_jspace::PossmConsensusResult,
) {
    let t0 = Instant::now();
    let steered = possm_steer_specialist_states(base_state);
    let o0 = working[0].infer_o1(&steered[0]);
    let o1 = working[1].infer_o1(&steered[1]);
    let o2 = working[2].infer_o1(&steered[2]);

    let consensus = BalTrit64::majority3(o0.trit_msg, o1.trit_msg, o2.trit_msg);
    let conflict_bits = (o0.trit_msg.sign_conflict_mask(o1.trit_msg)
        | o1.trit_msg.sign_conflict_mask(o2.trit_msg)
        | o0.trit_msg.sign_conflict_mask(o2.trit_msg))
    .count_ones();
    let (coord_state, possm) = possm_fuse_coordinator_state(
        base_state,
        &[o0.msg, o1.msg, o2.msg],
        &[o0.pi, o1.pi, o2.pi],
        &[working[0].elo, working[1].elo, working[2].elo],
        consensus,
    );
    let o3 = if conflict_bits >= 8 {
        working[3].infer_looped_o1(&coord_state, 3)
    } else {
        working[3].infer_o1(&coord_state)
    };
    let infer_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

    let spec_sims = if conflict_bits >= 8 { 24 } else { 16 };
    let coord_sims = if conflict_bits >= 8 { 28 } else { 20 };
    let p0 = run_puct_search(&working[0], &steered[0], spec_sims, 1.35, 0);
    let p1 = run_puct_search(&working[1], &steered[1], spec_sims, 1.35, 0);
    let p2 = run_puct_search(&working[2], &steered[2], spec_sims, 1.35, 0);
    let p3 = run_puct_search(&working[3], &coord_state, coord_sims, 1.40, 0);

    (vec![o0, o1, o2, o3], vec![p0, p1, p2, p3], consensus, infer_us, possm)
}

/// Runs $O(1)$ cooperative 4-brain inference + stochastic AlphaZero PUCT search across the
/// 4 Working Brains with `POSSM` prime-orthogonal specialist steering & resonance fusion.
pub fn run_cooperative_inference(
    working: &[Brain16M; 4],
    base_state: &[f32; BRAIN_STATE_DIM],
) -> (Vec<BrainOutput>, Vec<PuctResult>, BalTrit64, f64) {
    let (outs, pucts, consensus, infer_us, _possm) =
        run_cooperative_inference_with_possm(working, base_state);
    (outs, pucts, consensus, infer_us)
}

fn serialize_brain(buf: &mut Vec<u8>, b: &Brain16M) {
    put_u32(buf, b.role as u32);
    put_u32(buf, if b.is_convergent { 1 } else { 0 });
    put_u64(buf, b.seed);
    put_u64(buf, b.train_steps);
    put_u64(buf, b.steps_since_shift);
    put_f32(buf, b.plasticity);
    put_f32(buf, b.last_loss);
    put_f32(buf, b.elo);
    put_u32(buf, b.evolution_gen as u32);
    put_u64(buf, b.arena_wins);
    put_u64(buf, b.arena_games);
    put_f32(buf, b.last_win_rate);
    put_f32(buf, b.glicko_rd);

    for h in 0..BRAIN_HEADS {
        push_quantized_f32_i8(buf, &b.router_u[h]);
        push_quantized_f32_i8(buf, &b.router_v[h]);
    }
    push_quantized_f32_i8(buf, &b.w_gate);
    push_quantized_f32_i8(buf, &b.w_val);
    push_quantized_f32_i8(buf, &b.b_trunk);
    push_quantized_f32_i8(buf, &b.w_pi);
    push_quantized_f32_i8(buf, &b.b_pi);
    push_quantized_f32_i8(buf, &b.w_v);
    put_f32(buf, b.b_v);
    push_quantized_f32_i8(buf, &b.w_msg);
    push_quantized_f32_i8(buf, &b.anchor_w_gate);
    push_quantized_f32_i8(buf, &b.anchor_w_val);
    push_quantized_f32_i8(buf, &b.anchor_w_pi);
    push_quantized_f32_i8(buf, &b.anchor_w_v);
    push_quantized_f32_i8(buf, &b.rec_state);

    let keys = rank_slots_by_fisher(&b.modified_slots, &b.slot_fisher, MAX_PERSISTED_SLOTS_PER_BRAIN);
    put_u32(buf, keys.len() as u32);
    let mut tmp = [0.0_f32; BRAIN_SLOT_DIM];
    for key in keys {
        put_u32(buf, key);
        put_f32(buf, b.slot_fisher.get(&key).copied().unwrap_or(0.25));
        let head = ((key >> 12) & 0xF) as usize;
        let slot = (key & 0xFFF) as usize;
        b.read_slot_slice(head, slot, &mut tmp);
        push_quantized_f32_i8(buf, &tmp);
    }
}

fn deserialize_brain(r: &mut NeuralBinCursor<'_>, ver: u32) -> Option<Brain16M> {
    let role = BrainRole::from_index(r.read_u32()? as usize);
    let is_convergent = r.read_u32()? != 0;
    let mut b = Brain16M::new(role, is_convergent);
    b.seed = r.read_u64()?;
    b.train_steps = r.read_u64()?;
    b.steps_since_shift = r.read_u64()?;
    b.plasticity = r.read_f32()?;
    b.last_loss = r.read_f32()?;
    b.elo = r.read_f32()?;
    b.evolution_gen = r.read_u32()? as usize;
    b.arena_wins = r.read_u64()?;
    b.arena_games = r.read_u64()?;
    b.last_win_rate = r.read_f32()?;
    b.glicko_rd = if ver >= 4 {
        r.read_f32()?
    } else if b.elo >= 2799.0 {
        85.0
    } else {
        180.0
    };

    let q_trunk = ver >= 3;
    for h in 0..BRAIN_HEADS {
        if !read_f32_slice_compat(r.data, &mut r.pos, &mut b.router_u[h], q_trunk)
            || !read_f32_slice_compat(r.data, &mut r.pos, &mut b.router_v[h], q_trunk)
        {
            return None;
        }
    }
    if !read_f32_slice_compat(r.data, &mut r.pos, &mut b.w_gate, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut b.w_val, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut b.b_trunk, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut b.w_pi, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut b.b_pi, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut b.w_v, q_trunk)
    {
        return None;
    }
    b.b_v = r.read_f32()?;
    if !read_f32_slice_compat(r.data, &mut r.pos, &mut b.w_msg, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut b.anchor_w_gate, q_trunk)
    {
        return None;
    }
    if ver >= 4 {
        if !read_f32_slice_compat(r.data, &mut r.pos, &mut b.anchor_w_val, true) {
            return None;
        }
    } else {
        b.anchor_w_val.copy_from_slice(&b.w_val);
    }
    if !read_f32_slice_compat(r.data, &mut r.pos, &mut b.anchor_w_pi, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut b.anchor_w_v, q_trunk)
    {
        return None;
    }
    if ver >= 4 {
        if !read_f32_slice_compat(r.data, &mut r.pos, &mut b.rec_state, true) {
            return None;
        }
    }

    let n_slots = (r.read_u32()? as usize).min(MAX_PERSISTED_SLOTS_PER_BRAIN * 2);
    for _ in 0..n_slots {
        let key = r.read_u32()?;
        let fisher_val = if ver >= 4 { r.read_f32()? } else { 0.25 };
        let head = ((key >> 12) & 0xF) as usize;
        let slot = (key & 0xFFF) as usize;
        let mut vals = [0.0_f32; BRAIN_SLOT_DIM];
        if ver >= 2 {
            if !read_quantized_f32_i8(r.data, &mut r.pos, &mut vals) {
                return None;
            }
        } else {
            for v in &mut vals {
                *v = r.read_f32()?;
            }
        }
        if head < BRAIN_HEADS && slot < BRAIN_SLOTS_PER_HEAD {
            b.modified_slots.insert(key);
            b.slot_fisher.insert(key, fisher_val);
            let page = b.ensure_page_mut(head, slot);
            let off = (slot % BRAIN_SLOTS_PER_PAGE) * BRAIN_SLOT_DIM;
            page[off..off + BRAIN_SLOT_DIM].copy_from_slice(&vals);
        }
    }
    Some(b)
}

pub fn save_brain_system(workspace: &Path, st: &BrainSystemState) -> Result<(), String> {
    let mut buf = Vec::with_capacity(512 * 1024);
    buf.extend_from_slice(BRAINS_MAGIC);
    put_u32(&mut buf, BRAINS_FORMAT_VER);
    put_u64(&mut buf, st.cycles_total);
    put_u64(&mut buf, st.work_samples_total);
    put_u64(&mut buf, st.play_samples_total);
    put_u64(&mut buf, st.evolutions_total);
    put_f64(&mut buf, st.last_infer_us);
    put_f64(&mut buf, st.last_train_sps);
    put_u64(&mut buf, st.consensus_trit.pos);
    put_u64(&mut buf, st.consensus_trit.neg);
    put_u64(&mut buf, st.updated_ts);
    put_str(&mut buf, &st.ws_fp);

    for b in &st.working {
        serialize_brain(&mut buf, b);
    }
    for b in &st.convergent {
        serialize_brain(&mut buf, b);
    }
    write_compressed_bin_durable(&workspace.join(BRAINS_BIN_FILE), &buf)
}

pub fn load_or_init_brain_system(workspace: &Path) -> BrainSystemState {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let path = workspace.join(BRAINS_BIN_FILE);
    if let Ok((bytes, _used_bak)) = read_compressed_bin_durable(&path, BRAINS_MAGIC, 16 * 1024 * 1024) {
        if bytes.len() > 64 && &bytes[..8] == BRAINS_MAGIC {
    let mut r = NeuralBinCursor::new(&bytes[8..]);
    let ver = r.read_u32().unwrap_or(0);
    if ver != 1 && ver != 2 && ver != 3 && ver != BRAINS_FORMAT_VER {
        return BrainSystemState::new(ws_fp);
    }
    let (Some(cycles_total), Some(work_samples_total), Some(play_samples_total), Some(evolutions_total)) =
        (r.read_u64(), r.read_u64(), r.read_u64(), r.read_u64()) else { return BrainSystemState::new(ws_fp); };
    let (Some(last_infer_us), Some(last_train_sps), Some(c_pos), Some(c_neg), Some(updated_ts), Some(saved_fp)) =
        (r.read_f64(), r.read_f64(), r.read_u64(), r.read_u64(), r.read_u64(), r.read_str()) else { return BrainSystemState::new(ws_fp); };
    let (Some(w0), Some(w1), Some(w2), Some(w3)) =
        (deserialize_brain(&mut r, ver), deserialize_brain(&mut r, ver), deserialize_brain(&mut r, ver), deserialize_brain(&mut r, ver))
        else { return BrainSystemState::new(ws_fp); };
    let (Some(c0), Some(c1), Some(c2), Some(c3)) =
        (deserialize_brain(&mut r, ver), deserialize_brain(&mut r, ver), deserialize_brain(&mut r, ver), deserialize_brain(&mut r, ver))
        else { return BrainSystemState::new(ws_fp); };
    let directives = BrainRole::ALL.iter().map(|role| BrainDirective {
        role: *role, action_idx: 0, action_name: role.action_label(0).to_string(),
        confidence: 0.25, expected_value: 0.0, rationale: "loaded".to_string(),
        recommended_dsl: role.action_dsl(0).to_string(),
    }).collect();
    return BrainSystemState {
        working: [w0, w1, w2, w3], convergent: [c0, c1, c2, c3], ws_fp: saved_fp,
        cycles_total, work_samples_total, play_samples_total, evolutions_total,
        last_infer_us, last_train_sps, consensus_trit: BalTrit64::new(c_pos, c_neg),
        directives, updated_ts,
    };
        }
    }
    BrainSystemState::new(ws_fp)
}

#[derive(Clone, Debug)]
pub struct BrainsCycleReport {
    pub cycles_total: u64,
    pub total_bank_mb: f64,
    pub infer_o1_us: f64,
    pub train_samples_per_sec: f64,
    pub work_samples_added: usize,
    pub play_samples_added: usize,
    pub evolved_roles: Vec<BrainRole>,
    pub evolutions_total: u64,
    pub avg_working_elo: f32,
    pub avg_convergent_loss: f32,
    pub sum_working_gens: usize,
    pub demand_shifted: bool,
    pub arena_outcomes: Vec<ArenaOutcome>,
    pub directives: Vec<BrainDirective>,
    pub possm_coherence: f32,
    pub possm_crosstalk: f32,
    pub spsa_escapes: usize,
    pub seed_hex: String,
    pub receipt_sha256: String,
}

pub fn format_brains_compact(rep: &BrainsCycleReport) -> String {
    let evolved_names: Vec<&str> = rep.evolved_roles.iter().map(|r| r.working_name()).collect();
    let now_s = if evolved_names.is_empty() { "none".to_string() } else { evolved_names.join(",") };
    let s_pref = rep.seed_hex.get(..10).unwrap_or(rep.seed_hex.as_str());
    format!(
        "brains=8x16.0MiB({:.1}MiB)|cycles={}|infer_o1={:.1}us|train={:.0}sps|work_play={}+{}|evolved={}|gens={}|elo={:.1}|conv_loss={:.3}|possm={:.2}|spsa={}|seed={}|now=[{}]",
        rep.total_bank_mb, rep.cycles_total, rep.infer_o1_us, rep.train_samples_per_sec,
        rep.work_samples_added, rep.play_samples_added, rep.evolutions_total,
        rep.sum_working_gens, rep.avg_working_elo, rep.avg_convergent_loss,
        rep.possm_coherence, rep.spsa_escapes, s_pref, now_s
    )
}

fn write_brains_report(workspace: &Path, st: &BrainSystemState, rep: &BrainsCycleReport) -> Result<(), String> {
    let mut lines = Vec::new();
    lines.push("# sc_top_runs_deep_calc 8-Brain AlphaZero Co-Evolution Report".to_string());
    lines.push(format!("DCBR1|{}|trit64={}", format_brains_compact(rep), format_trit64_hex(st.consensus_trit)));
    for i in 0..4 {
        let (w, c) = (&st.working[i], &st.convergent[i]);
        lines.push(format!(
            "BRAIN|role={}|work={}|gen={}|elo={:.1}|w_loss={:.4}|conv={}|steps={}|plast={:.2}|c_loss={:.4}|win_rate={:.2}|wins={}/{}|slots={}",
            w.role.domain_label(), w.role.working_name(), w.evolution_gen, w.elo, w.last_loss,
            c.role.convergent_name(), c.train_steps, c.plasticity, c.last_loss,
            w.last_win_rate, w.arena_wins, w.arena_games, w.modified_slots.len()
        ));
    }
    for d in &st.directives {
        lines.push(format!(
            "DIR|role={}|action={}|conf={:.3}|val={:.3}|dsl={}|rationale={}",
            d.role.working_name(), d.action_name, d.confidence, d.expected_value,
            sanitize_line(&d.recommended_dsl), sanitize_line(&d.rationale)
        ));
    }
    write_atomic_bytes(&workspace.join(BRAINS_REPORT_FILE), (lines.join("\n") + "\n").as_bytes())
}

#[derive(Clone, Debug, Default)]
pub struct BrainsSummary {
    pub exists: bool,
    pub compact_line: String,
    pub cycles: u64,
    pub infer_o1_us: f64,
    pub train_sps: f64,
    pub gens: usize,
    pub elo: f32,
    pub conv_loss: f32,
    pub directives: Vec<(String, String, f32, f32, String)>, // (role, action, conf, val, dsl)
    pub brain_lines: Vec<String>,
}

pub fn read_brains_summary(workspace: &Path) -> BrainsSummary {
    let Ok(txt) = fs::read_to_string(workspace.join(BRAINS_REPORT_FILE)) else {
        return BrainsSummary::default();
    };
    let mut out = BrainsSummary {
        exists: true,
        ..BrainsSummary::default()
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("DCBR1|") {
            out.compact_line = rest.to_string();
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "cycles" => out.cycles = v.parse().unwrap_or(0),
                        "infer_o1" => out.infer_o1_us = v.trim_end_matches("us").parse().unwrap_or(0.0),
                        "train" => out.train_sps = v.trim_end_matches("sps").parse().unwrap_or(0.0),
                        "gens" => out.gens = v.parse().unwrap_or(0),
                        "elo" => out.elo = v.parse().unwrap_or(1500.0),
                        "conv_loss" => out.conv_loss = v.parse().unwrap_or(0.0),
                        _ => {}
                    }
                }
            }
        } else if line.starts_with("BRAIN|") {
            out.brain_lines.push(line.to_string());
        } else if let Some(rest) = line.strip_prefix("DIR|") {
            let mut role = "";
            let mut action = "";
            let mut conf = 0.0_f32;
            let mut val = 0.0_f32;
            let mut dsl = "";
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "role" => role = v,
                        "action" => action = v,
                        "conf" => conf = v.parse().unwrap_or(0.0),
                        "val" => val = v.parse().unwrap_or(0.0),
                        "dsl" => dsl = v,
                        _ => {}
                    }
                }
            }
            if !role.is_empty() {
                out.directives.push((
                    role.to_string(),
                    action.to_string(),
                    conf,
                    val,
                    dsl.to_string(),
                ));
            }
        }
    }
    out
}

/// Runs one full co-evolution cycle:
/// 1. Encodes live workspace Work telemetry (`msop`, `opt_missions`, `bug_hunt`, `eccentricity`).
/// 2. Detects evolving workspace demands and boosts Convergent Brain plasticity on change.
/// 3. Runs $O(1)$ cooperative inference + AlphaZero PUCT across the 4 Working Brains.
/// 4. Generates parallel Work + Play mini-batches and trains all 4 Convergent Shadow Brains.
/// 5. Gates evolution through an offline AlphaZero Arena so Working Brains only absorb verified gains.
pub fn run_brains_cycle(
    workspace: &Path,
    pool: &ParallelPool,
    cycle_id: usize,
) -> Result<BrainsCycleReport, String> {
    let mut st = load_or_init_brain_system(workspace);
    let sig = encode_workspace_state(workspace);
    let demand_shifted = !st.ws_fp.is_empty() && st.ws_fp != sig.ws_fp;
    if demand_shifted {
        for cb in &mut st.convergent {
            cb.notify_demand_shift();
        }
    }
    st.ws_fp = sig.ws_fp.clone();

    let (outs, pucts, consensus, infer_us, possm) =
        run_cooperative_inference_with_possm(&st.working, &sig.base_state);

    let mut cycle_stream = DeepEntropyStream::from_hw_lhl("brains_cycle");
    let pfsp_metrics: [(f32, f32, f32, f32); 4] = std::array::from_fn(|i| {
        (
            st.working[i].elo,
            st.working[i].glicko_rd,
            st.working[i].last_win_rate,
            st.working[i].last_loss,
        )
    });
    let budgets = compute_pfsp_brain_budgets(&pfsp_metrics);
    let seed = cycle_stream.next_u64() ^ ((cycle_id as u64) + 17);

    let fb = ClosedLoopFeedback::load(workspace);
    let mut total_sps = 0.0_f64;
    let mut work_added = 0usize;
    let mut play_added = 0usize;
    let mut spsa_escapes = 0usize;
    let mut evolved_roles = Vec::new();
    let mut arena_outcomes = Vec::with_capacity(4);

    for (i, &role) in BrainRole::ALL.iter().enumerate() {
        let role_sub = match role {
            BrainRole::Eccentricity => "eccentricity",
            BrainRole::Optimization => "engine",
            BrainRole::BugHunter => "bug_hunt",
            BrainRole::Coordinator => "msop",
        };
        let possm_credit_bias = (possm.agent_credits.get(i).copied().unwrap_or(0.5) - 0.4) * 0.15;
        let emp_bias = fb.reward_bias_for(role_sub) + possm_credit_bias;
        let w_cnt = budgets[i].work_samples;
        let p_cnt = budgets[i].play_samples;
        let train_batch = build_work_and_play_batch(role, &sig, &st.convergent[i], seed ^ ((i as u64) << 16), w_cnt, p_cnt, emp_bias);
        let eval_batch = build_work_and_play_batch(role, &sig, &st.working[i], seed ^ 0xCAFE_BABE ^ ((i as u64) << 16), 8, 8, emp_bias);
        let anchor_batch = build_work_and_play_batch(role, &sig, &st.working[i], 0xA1C0_4001 ^ ((i as u64) << 16), 8, 0, 0.0);
        work_added += w_cnt;
        play_added += p_cnt;

        let m = st.convergent[i].train_batch_parallel(&train_batch, pool, budgets[i].train_lr, 0.0025);
        total_sps += m.samples_per_sec;

        if budgets[i].run_spsa_escape {
            let cached_h: Vec<[f32; BRAIN_TRUNK_DIM]> = eval_batch
                .iter()
                .map(|s| st.convergent[i].forward_cached(&s.state).h)
                .collect();
            let spsa_out = run_spsa_rademacher_escape(
                &mut st.convergent[i].w_pi,
                &mut st.convergent[i].b_pi,
                &mut st.convergent[i].w_v,
                0.015,
                0.025,
                &mut cycle_stream,
                |wpi, bpi, wv| {
                    let mut loss_sum = 0.0_f64;
                    for (h, s) in cached_h.iter().zip(eval_batch.iter()) {
                        let mut logits = [0.0_f32; BRAIN_ACTIONS];
                        let mut max_l = f32::NEG_INFINITY;
                        for a in 0..BRAIN_ACTIONS {
                            let l = simd_dot_f32(&wpi[a * BRAIN_TRUNK_DIM..(a + 1) * BRAIN_TRUNK_DIM], h) + bpi[a];
                            logits[a] = l;
                            if l > max_l { max_l = l; }
                        }
                        let mut esum = 0.0_f32;
                        let mut exps = [0.0_f32; BRAIN_ACTIONS];
                        for a in 0..BRAIN_ACTIONS {
                            let e = (logits[a] - max_l).clamp(-20.0, 20.0).exp();
                            exps[a] = e;
                            esum += e;
                        }
                        let inv = 1.0 / esum.max(1e-8);
                        let mut ce = 0.0_f32;
                        for a in 0..BRAIN_ACTIONS {
                            if s.target_pi[a] > 1e-6 {
                                ce -= s.target_pi[a] * (exps[a] * inv).max(1e-6).ln();
                            }
                        }
                        let val = simd_dot_f32(wv, h).tanh();
                        loss_sum += (ce + 0.5 * (val - s.target_v).powi(2)) as f64;
                    }
                    (loss_sum / (cached_h.len().max(1) as f64)) as f32
                },
            );
            if spsa_out.accepted {
                spsa_escapes += 1;
            }
        }

        let arena = evaluate_arena_pair(&st.working[i], &st.convergent[i], &eval_batch);
        st.working[i].arena_games += arena.games as u64;
        st.working[i].last_win_rate = arena.win_rate;
        st.working[i].last_loss = arena.loss_working;
        let (grid_ok, _tau, _used_slerp) =
            st.working[i].distill_verified_grid(&st.convergent[i], &eval_batch, &anchor_batch);
        if arena.beneficial || grid_ok {
            st.working[i].arena_wins += 1;
            if !grid_ok {
                st.working[i].distill_from(&st.convergent[i], 0.25);
            }
            let drift_f = if demand_shifted { 0.4 } else { 0.0 };
            let mut c_elo = st.convergent[i].elo;
            let mut c_rd = st.convergent[i].glicko_rd;
            let mut w_elo = st.working[i].elo;
            let mut w_rd = st.working[i].glicko_rd;
            update_glicko_uncapped(&mut c_elo, &mut c_rd, w_elo, w_rd, arena.win_rate, drift_f);
            let bench_opp = (budgets[i].opp_bench_elo + 250.0 * drift_f).clamp(1500.0, 2900.0);
            update_glicko_uncapped(&mut w_elo, &mut w_rd, bench_opp, 90.0, arena.win_rate.clamp(0.45, 0.92), drift_f);
            st.convergent[i].elo = c_elo;
            st.convergent[i].glicko_rd = c_rd;
            st.working[i].elo = w_elo;
            st.working[i].glicko_rd = w_rd;
            st.evolutions_total += 1;
            evolved_roles.push(role);
        } else {
            st.working[i].glicko_rd = (st.working[i].glicko_rd * 1.03 + 1.5).min(350.0);
            st.convergent[i].plasticity = (st.convergent[i].plasticity + 0.04).min(1.8);
        }
        rwkv7_baltrit_state_step(&mut st.working[i].rec_state, &sig.base_state, 0.25);
        arena_outcomes.push(arena);
    }
    let cycle_rcpt = cycle_stream.receipt();

    let (cross_consensus, _cross_conflict) =
        fuse_cross_tier_consensus(consensus, fb.peer_cw_trit64, fb.context_trit64);

    // Recompute working directives after any beneficial evolution
    let mut directives = Vec::with_capacity(4);
    for (i, &role) in BrainRole::ALL.iter().enumerate() {
        let best_a = pucts[i].best_action;
        let conf = pucts[i].pi[best_a].max(outs[i].top_prob);
        let rationale = format!(
            "puct_v={:.2}|work_elo={:.0}|gen={}|health={:.0}|bugs={}({}CH)",
            pucts[i].root_value,
            st.working[i].elo,
            st.working[i].evolution_gen,
            sig.msop_health,
            sig.bug_open_total,
            sig.bug_crit_high
        );
        directives.push(BrainDirective {
            role,
            action_idx: best_a,
            action_name: role.action_label(best_a).to_string(),
            confidence: conf,
            expected_value: pucts[i].root_value,
            rationale,
            recommended_dsl: role.action_dsl(best_a).to_string(),
        });
    }

    st.cycles_total += 1;
    st.work_samples_total += work_added as u64;
    st.play_samples_total += play_added as u64;
    st.last_infer_us = infer_us;
    st.last_train_sps = total_sps / 4.0;
    st.consensus_trit = cross_consensus;
    st.directives = directives.clone();
    st.updated_ts = now_secs();

    save_brain_system(workspace, &st)?;

    let avg_convergent_loss = st.convergent.iter().map(|b| b.last_loss).sum::<f32>() / 4.0;
    let rep = BrainsCycleReport {
        cycles_total: st.cycles_total,
        total_bank_mb: st.total_addressable_mb(),
        infer_o1_us: infer_us,
        train_samples_per_sec: st.last_train_sps,
        work_samples_added: work_added,
        play_samples_added: play_added,
        evolved_roles: evolved_roles.clone(),
        evolutions_total: st.evolutions_total,
        avg_working_elo: st.avg_working_elo(),
        avg_convergent_loss,
        sum_working_gens: st.sum_working_gens(),
        demand_shifted,
        arena_outcomes,
        directives,
        possm_coherence: possm.resonance_coherence,
        possm_crosstalk: possm.max_crosstalk,
        spsa_escapes,
        seed_hex: cycle_rcpt.seed_hex,
        receipt_sha256: cycle_rcpt.receipt_sha256,
    };
    write_brains_report(workspace, &st, &rep)?;

    if !evolved_roles.is_empty()
        && (rep.demand_shifted || rep.sum_working_gens <= 4 || rep.sum_working_gens % 16 == 0)
    {
        let names: Vec<&str> = evolved_roles.iter().map(|r| r.working_name()).collect();
        let note = format!(
            "evolved=[{}]|gens={}|elo={:.1}|infer={:.1}us|train={:.0}sps",
            names.join(","),
            rep.sum_working_gens,
            rep.avg_working_elo,
            rep.infer_o1_us,
            rep.train_samples_per_sec
        );
        let _ = append_progress_log_entry(workspace, "sc_top_runs_deep_calc", "BRAIN_EVOLVE", &note);
    }

    Ok(rep)
}

#[derive(Clone, Debug)]
pub struct BrainsBenchReport {
    pub bank_bytes_per_brain: usize,
    pub total_8brain_mb: f64,
    pub materialized_bytes: usize,
    pub sparse_infer_us: f64,
    pub full16mb_infer_us: f64,
    pub parity_max_diff: f32,
    pub train_samples: usize,
    pub train_samples_per_sec: f64,
    pub loss_before: f32,
    pub loss_after: f32,
    pub w158_tl3_bytes: usize,
    pub w158_parity_exact: bool,
    pub gpu_active: bool,
}

/// Benchmarks full 16.00 MiB allocation, bit-exact $O(1)$ inference invariance before vs after
/// full page materialization, and parallel Work+Play transformer-speed batch training.
pub fn benchmark_o1_and_16mb_brains(pool: &ParallelPool) -> BrainsBenchReport {
    let mut brain = Brain16M::new(BrainRole::Coordinator, true);
    let mut state = [0.0_f32; BRAIN_STATE_DIM];
    for (i, x) in state.iter_mut().enumerate() {
        *x = (((i as f32) * 0.37).sin() * 0.85).clamp(-1.0, 1.0);
    }

    let out_sparse = brain.infer_o1(&state);
    let t0 = Instant::now();
    let mut acc = 0.0_f32;
    for k in 0..1000usize {
        state[0] = ((k as f32) * 0.013).sin();
        acc += brain.infer_o1(&state).value;
    }
    let sparse_infer_us = (t0.elapsed().as_secs_f64() * 1_000_000.0) / 1000.0;
    let _ = acc;

    state[0] = 0.0;
    brain.materialize_full_16mb();
    let mat_bytes = brain.materialized_bytes();
    let out_full = brain.infer_o1(&state);
    let mut parity_max_diff = (out_sparse.value - out_full.value).abs();
    for a in 0..BRAIN_ACTIONS {
        parity_max_diff = parity_max_diff.max((out_sparse.pi[a] - out_full.pi[a]).abs());
    }

    let t1 = Instant::now();
    let mut acc2 = 0.0_f32;
    for k in 0..1000usize {
        state[0] = ((k as f32) * 0.013).sin();
        acc2 += brain.infer_o1(&state).value;
    }
    let full16mb_infer_us = (t1.elapsed().as_secs_f64() * 1_000_000.0) / 1000.0;
    let _ = acc2;

    let mut samples = Vec::with_capacity(128);
    for idx in 0..128usize {
        let mut ts = [0.0_f32; BRAIN_STATE_DIM];
        for (d, x) in ts.iter_mut().enumerate() {
            *x = hash_signed_f32(0xBEEF, ((idx * 64) + d) as u64, 0.9);
        }
        let target_a = idx % BRAIN_ACTIONS;
        let mut target_pi = [0.005_f32; BRAIN_ACTIONS];
        target_pi[target_a] = 0.925;
        let mut target_msg = [0.0_f32; BRAIN_MSG_DIM];
        target_msg[target_a] = 0.8;
        samples.push(TrainSample {
            state: ts,
            target_pi,
            target_v: 0.65,
            target_msg,
            reward: 0.65,
            is_play: idx % 2 == 1,
        });
    }
    let tm = brain.train_batch_parallel(&samples, pool, 0.06, 0.002);
    let shadow = brain.build_ternary_trunk_shadow();
    let probe_e: [f32; BRAIN_SLOT_DIM] = std::array::from_fn(|i| ((i as f32) * 0.11).sin());
    let (w158_parity_exact, gpu_active) = shadow.verify_w158_exact_parity(&probe_e);

    BrainsBenchReport {
        bank_bytes_per_brain: brain.bank_bytes(),
        total_8brain_mb: (brain.addressable_bytes() * 8) as f64 / (1024.0 * 1024.0),
        materialized_bytes: mat_bytes,
        sparse_infer_us,
        full16mb_infer_us,
        parity_max_diff,
        train_samples: samples.len(),
        train_samples_per_sec: tm.samples_per_sec,
        loss_before: tm.loss_before,
        loss_after: tm.loss_after,
        w158_tl3_bytes: shadow.tl3.bytes(),
        w158_parity_exact,
        gpu_active,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        benchmark_o1_and_16mb_brains, load_or_init_brain_system, save_brain_system, Brain16M,
        BrainRole, BrainSystemState, TrainSample, BRAIN_ACTIONS, BRAIN_HEADS, BRAIN_MSG_DIM,
        BRAIN_SLOTS_PER_PAGE, BRAIN_STATE_DIM,
    };
    use stackc::altbt_swar::part1by1_64;
    use stackc::ecstatica_engine::ParallelPool;

    #[test]
    fn brain_hf_morton_routing_is_page_local_and_simd_parity_exact() {
        for gx in 0..16u64 {
            for gy in 0..16u64 {
                let slot = (part1by1_64(gx) | (part1by1_64(gy) << 1)) as usize;
                assert_eq!(slot / BRAIN_SLOTS_PER_PAGE, 0);
            }
        }
        let pool = ParallelPool::new(Some(2));
        let rep = benchmark_o1_and_16mb_brains(&pool);
        assert!(rep.parity_max_diff < 1e-6, "parity_max_diff={}", rep.parity_max_diff);
        assert!(rep.loss_before.is_finite() && rep.loss_after.is_finite());
        assert!(rep.w158_parity_exact, "W1.58A8 parity failed");
        assert!(rep.w158_tl3_bytes > 0);
    }

    #[test]
    fn brain_router_updates_looped_early_exit_and_v4_bak_roundtrip() {
        let pool = ParallelPool::new(Some(2));
        let mut b = Brain16M::new(BrainRole::Coordinator, true);
        let ru_before = b.router_u;
        let mut samples = Vec::new();
        for k in 0..24usize {
            let mut s = [0.0_f32; BRAIN_STATE_DIM];
            s[k % BRAIN_STATE_DIM] = 0.75;
            s[(k * 7 + 3) % BRAIN_STATE_DIM] = -0.55;
            let mut pi = [0.005_f32; BRAIN_ACTIONS];
            pi[k % 4] = 0.925;
            samples.push(TrainSample {
                state: s,
                target_pi: pi,
                target_v: 0.6,
                target_msg: [0.2; BRAIN_MSG_DIM],
                reward: 0.6,
                is_play: false,
            });
        }
        b.train_batch_parallel(&samples, &pool, 0.08, 0.002);
        let mut ru_diff = 0.0_f32;
        for h in 0..BRAIN_HEADS {
            for d in 0..BRAIN_STATE_DIM {
                ru_diff += (b.router_u[h][d] - ru_before[h][d]).abs();
            }
        }
        assert!(ru_diff > 1e-5, "expected router_u gradient updates, got diff={}", ru_diff);

        let looped = b.infer_looped_o1(&samples[0].state, 3);
        assert!((1..=3).contains(&looped.loops_used));

        let raw_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = if raw_root.join("games").is_dir() {
            raw_root
        } else {
            raw_root.parent().and_then(|p| p.parent()).map(|p| p.to_path_buf()).unwrap_or(raw_root)
        };
        let ws = root.join(format!("target/brain_v4_bak_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).expect("mkdir");
        let mut st = BrainSystemState::new("fp1".to_string());
        st.working[0].elo = 2955.5;
        st.working[0].modified_slots.insert((3u32 << 12) | 77);
        st.working[0].slot_fisher.insert((3u32 << 12) | 77, 88.0);
        save_brain_system(&ws, &st).expect("save v4");
        // Corrupt primary, verify .bak recovery restores head-3 slot & uncapped elo
        std::fs::write(ws.join("DEEP_CALC_BRAINS.bin"), b"corrupted").expect("corrupt primary");
        let rec = load_or_init_brain_system(&ws);
        assert!(rec.working[0].elo > 2900.0);
        assert!(rec.working[0].modified_slots.contains(&((3u32 << 12) | 77)));
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn phase2_brains_cycle_uses_possm_dirichlet_pfsp_and_spsa_without_collapse() {
        let dir = std::env::temp_dir().join(format!("stackc_brains_p2_t_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mut st = BrainSystemState::new("fp_p2".to_string());
        st.working[0].elo = 2364.0;
        st.working[0].last_win_rate = 0.50;
        st.working[0].last_loss = 0.55;
        st.working[1].elo = 2150.0;
        st.working[1].last_win_rate = 0.38;
        st.working[2].elo = 1831.0;
        st.working[2].last_win_rate = 0.12;
        st.working[2].last_loss = 1.35;
        st.working[3].elo = 1833.0;
        st.working[3].last_win_rate = 0.12;
        st.working[3].last_loss = 1.38;
        save_brain_system(&dir, &st).expect("save collapsed seed");

        let pool = ParallelPool::new(Some(2));
        let rep = super::run_brains_cycle(&dir, &pool, 1).expect("cycle ok");
        assert_eq!(rep.seed_hex.len(), 64);
        assert_eq!(rep.receipt_sha256.len(), 64);
        assert!(rep.possm_crosstalk < 1e-3, "possm_crosstalk={}", rep.possm_crosstalk);
        assert!(rep.work_samples_added > 96, "expected PFSP boost > 96, got {}", rep.work_samples_added);
        let reloaded = load_or_init_brain_system(&dir);
        assert_eq!(reloaded.cycles_total, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
