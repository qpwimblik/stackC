//! HF-CoWorker32: 2 Active 32-Bit-ish Neural Co-Workers + 2 Adaptive Back-End Trainers.
//!
//! Informed by the Hyper-Focal Conformal Geometry & Constant-Time Neural Optimization study:
//! - 32-bit-ish packed architecture: `32.00 MiB` (`8 heads x 4096 slots x 256 f32`) CoW bank per
//!   co-worker (`128.00 MiB` across 2 active + 2 back-end workers) + `Trit16U32` (`u32` packed
//!   16-trit balanced ternary consensus packets).
//! - Multi-manifold hyper-focal lifting: `hf_4d_glome_lift_f32` (`R^3 -> S^3`) combined with an
//!   8-D Poincare/Lorentz conformal bridge (`kappa = -1.0`) over shifting workspace demands.
//! - Continuous demand-shift adaptation: back-end workers measure EMA L1/Linf demand drift across
//!   bugs, arch dedup, SAE dedup, SIMD engine tail, solvers, creativity, SC Bot chat signals, and
//!   SOTA gaps, dynamically boosting plasticity & Polyak rate, and distilling into active
//!   co-workers only when passing held-out Arena gates with uncapped Glicko-2 skill tracking.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc_lm::deep_aisat_encoder::{aisat_check_arch_refactor_sat, aisat_workspace_packet};
use crate::deep_alpha_evolve::read_alpha_evolve_summary;
use crate::deep_arch_audit::read_arch_audit_summary;
use crate::deep_bug_hunt::read_bug_hunt_summary;
use stackc::deep_io::{
    append_progress_log_entry, compute_workspace_fingerprint, now_secs, push_quantized_f32_i8,
    read_f32_slice_compat, read_quantized_f32_i8, read_text_lossy, sanitize_slash,
    write_atomic_str,
};
use stackc_lm::deep_neural_core::{
    baltrit64_sam_lite_step, format_trit64_hex, fuse_cross_tier_consensus, hf_glome_lift,
    hf_route_2d_page_local, hf_sha256_seed64, put_f32, put_u32, put_u64, rank_slots_by_fisher,
    read_compressed_bin_durable, rwkv7_baltrit_state_step, screen_merge_candidates_w158,
    slerp_4d_glome_slice, ties_distill_slice, update_glicko_uncapped, write_compressed_bin_durable,
    ClosedLoopFeedback, NeuralBinCursor, TernaryTrunkShadow, MERGE_GRID_SPECS,
};
use stackc::deep_entropy_stream::DeepEntropyStream;
use crate::deep_neural_pipe::enqueue_pipe_request;
use crate::deep_work_stoch::{
    cw_mix_dirichlet_priors, cw_possm_orthogonalize_pair, cw_rademacher_spsa_escape,
};
use stackc::ecstatica_engine::{simd_axpy_f32, simd_dot_f32, ParallelPool, SendSlicePtr};

pub const COWORKERS_BIN_FILE: &str = "DEEP_CALC_COWORKERS32.bin";
pub const COWORKERS_REPORT_FILE: &str = "DEEP_CALC_COWORKERS32_REPORT.txt";

pub const CW_STATE_DIM: usize = 64;
pub const CW_TRUNK_DIM: usize = 64;
pub const CW_ACTIONS: usize = 16;
pub const CW_MSG_DIM: usize = 16;
pub const CW_HEADS: usize = 8;
pub const CW_SLOTS_PER_HEAD: usize = 4096;
pub const CW_SLOT_DIM: usize = 256;
pub const CW_SLOTS_PER_PAGE: usize = 256;
pub const CW_PAGES_PER_HEAD: usize = CW_SLOTS_PER_HEAD / CW_SLOTS_PER_PAGE; // 16
pub const CW_TOTAL_PAGES: usize = CW_HEADS * CW_PAGES_PER_HEAD; // 128
pub const CW_PAGE_FLOATS: usize = CW_SLOTS_PER_PAGE * CW_SLOT_DIM; // 65,536
pub const CW_BANK_PARAMS: usize = CW_HEADS * CW_SLOTS_PER_HEAD * CW_SLOT_DIM; // 8,388,608
pub const CW_BANK_BYTES: usize = CW_BANK_PARAMS * std::mem::size_of::<f32>(); // 33,554,432 (32.00 MiB)
pub const MAX_PERSISTED_SLOTS_PER_CW: usize = 256;

const CW_MAGIC: &[u8; 8] = b"DCCW32\0\0";
const CW_FORMAT_VER: u32 = 4;

/// 32-bit packed 16-trit balanced ternary packet (`bits 0..15` = +1, `bits 16..31` = -1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trit16U32(pub u32);

impl Trit16U32 {
    pub fn from_pos_neg(pos: u16, neg: u16) -> Self {
        let p = pos & !neg;
        let n = neg & !pos;
        Self((p as u32) | ((n as u32) << 16))
    }

    pub fn from_f32_slice(vals: &[f32; CW_MSG_DIM], thresh: f32) -> Self {
        let mut pos = 0u16;
        let mut neg = 0u16;
        for (i, &v) in vals.iter().enumerate() {
            if v > thresh {
                pos |= 1u16 << i;
            } else if v < -thresh {
                neg |= 1u16 << i;
            }
        }
        Self::from_pos_neg(pos, neg)
    }

    #[inline]
    pub fn pos_mask(self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }

    #[inline]
    pub fn neg_mask(self) -> u16 {
        ((self.0 >> 16) & 0xFFFF) as u16
    }

    #[inline]
    pub fn get(self, idx: usize) -> i8 {
        if idx >= 16 {
            return 0;
        }
        let m = 1u16 << idx;
        if (self.pos_mask() & m) != 0 {
            1
        } else if (self.neg_mask() & m) != 0 {
            -1
        } else {
            0
        }
    }

    /// Cooperative consensus between the 2 active co-workers: keeps agreed polarity or solo assertion.
    pub fn consensus(a: Self, b: Self) -> Self {
        let pos_either = (a.pos_mask() & !b.neg_mask()) | (b.pos_mask() & !a.neg_mask());
        let neg_either = (a.neg_mask() & !b.pos_mask()) | (b.neg_mask() & !a.pos_mask());
        Self::from_pos_neg(pos_either, neg_either)
    }

    pub fn complement_mask(a: Self, b: Self) -> u16 {
        (a.pos_mask() & b.neg_mask()) | (a.neg_mask() & b.pos_mask())
    }

    pub fn active_count(self) -> u32 {
        (self.pos_mask() | self.neg_mask()).count_ones()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum CoWorkerRole {
    ArchitectSolver = 0,
    HyperFocalEngine = 1,
}

impl CoWorkerRole {
    pub const ALL: [CoWorkerRole; 2] = [
        CoWorkerRole::ArchitectSolver,
        CoWorkerRole::HyperFocalEngine,
    ];

    pub fn role_by_id(idx: usize) -> Self {
        if idx % 2 == 0 {
            CoWorkerRole::ArchitectSolver
        } else {
            CoWorkerRole::HyperFocalEngine
        }
    }

    pub fn active_name(self) -> &'static str {
        match self {
            CoWorkerRole::ArchitectSolver => "coworker_architect_32",
            CoWorkerRole::HyperFocalEngine => "coworker_hyperfocal_32",
        }
    }

    pub fn backend_name(self) -> &'static str {
        match self {
            CoWorkerRole::ArchitectSolver => "backend_architect_32",
            CoWorkerRole::HyperFocalEngine => "backend_hyperfocal_32",
        }
    }

    pub fn cw_domain_label(self) -> &'static str {
        match self {
            CoWorkerRole::ArchitectSolver => "architecture_bugs_sae_solvers",
            CoWorkerRole::HyperFocalEngine => "hyperfocal_simd_evolve_pipeline",
        }
    }

    pub fn cw_action_label(self, a: usize) -> &'static str {
        let i = a % CW_ACTIONS;
        match self {
            CoWorkerRole::ArchitectSolver => ARCH_SOLVER_ACTIONS[i],
            CoWorkerRole::HyperFocalEngine => HYPERFOCAL_ENGINE_ACTIONS[i],
        }
    }

    pub fn cw_action_dsl(self, a: usize) -> &'static str {
        let i = a % CW_ACTIONS;
        match self {
            CoWorkerRole::ArchitectSolver => ARCH_SOLVER_DSL[i],
            CoWorkerRole::HyperFocalEngine => HYPERFOCAL_ENGINE_DSL[i],
        }
    }

    pub fn action_sub(self, a: usize) -> &'static str {
        let i = a % CW_ACTIONS;
        match self {
            CoWorkerRole::ArchitectSolver => ARCH_SOLVER_SUB[i],
            CoWorkerRole::HyperFocalEngine => HYPERFOCAL_ENGINE_SUB[i],
        }
    }
}

const ARCH_SOLVER_ACTIONS: [&str; 16] = [
    "scan_arch_coupling",
    "dedup_boilerplate_cluster",
    "hunt_bugs_critical_pass",
    "audit_sae_dedup_aliases",
    "verify_compiler_44of44",
    "bench_hypersat_omega",
    "bench_chromatix_1000v",
    "audit_poly4_snake_locality",
    "check_altbt_swar_identities",
    "prune_saturated_quests",
    "promote_neural_pipe_admit",
    "verify_html_13of13",
    "enforce_zero_monolith_guard",
    "enforce_zero_cycle_guard",
    "triage_chat_work_signals",
    "checkpoint_arch_snapshot",
];

const ARCH_SOLVER_DSL: [&str; 16] = [
    "U:arch(scan)",
    "U:arch(dups)",
    "U:deep(bug_hunt)",
    "A:audit(all)",
    "Q:all;; O:all",
    "Z:preset=rand150",
    "C3:bench",
    "Y:poly4_opt",
    "Y:altbt_opt",
    "U:deep(neural_prune)",
    "U:deep(pipe_promote,3)",
    "Y:html_audit(all)",
    "U:arch(monoliths)",
    "U:arch(scan);; Q:all",
    "U:deep(pipe_next,4)",
    "U:scan(fast)",
];

const ARCH_SOLVER_SUB: [&str; 16] = [
    "arch", "arch", "bug_hunt", "sae", "compiler", "solver", "solver", "solver",
    "solver", "msop", "msop", "html", "arch", "arch", "msop", "msop",
];

const HYPERFOCAL_ENGINE_ACTIONS: [&str; 16] = [
    "bridge_dim8_lorentz_eval",
    "sweep_hyperfocal_foveal_gain",
    "sweep_fiber_aniso_pareto",
    "profile_ecstatica_simd_tiles",
    "audit_particulate_hfpart",
    "probe_multifocal_glome_s3",
    "benchmark_p_hyperfocal_cache",
    "step_alpha_evolve_demand",
    "advance_creative_campaign",
    "fuse_sota_guidance_delta",
    "verify_hfjoin_seam_g1",
    "verify_hfsubdiv_pou",
    "optimize_tile_tail_amdahl",
    "balance_work_play_manifold",
    "snapshot_creativity_journal",
    "dispatch_top_pipe_batch",
];

const HYPERFOCAL_ENGINE_DSL: [&str; 16] = [
    "Y:bridge(dim=8,e=1.45,f=1.0)",
    "U:sweep(hyperfocal)",
    "U:sweep(fiber)",
    "Y:ecstatica(profile)",
    "Y:hfpart(all)",
    "Y:multifocal",
    "P:hyperfocal",
    "U:evolve(status)",
    "U:campaign(step=2)",
    "U:evolve(proposals)",
    "Y:hfjoin(all)",
    "Y:hfsubdiv(all)",
    "Y:ecstatica(audit);; U:sweep(tile)",
    "U:deep(coworkers_bench)",
    "U:journal(snap)",
    "U:deep(pipe_next,4)",
];

const HYPERFOCAL_ENGINE_SUB: [&str; 16] = [
    "hyperfocal", "hyperfocal", "particulate", "engine", "particulate", "hyperfocal",
    "hyperfocal", "alpha_evolve", "eccentricity", "alpha_evolve", "engine", "engine",
    "engine", "coworkers", "eccentricity", "msop",
];

pub fn evolution_stage_label(gen: u64, glicko: f32) -> &'static str {
    if gen >= 500 || glicko >= 2600.0 {
        "ASCENDANT"
    } else if gen >= 120 || glicko >= 2050.0 {
        "SPECIALIST_PLUS"
    } else if gen >= 24 || glicko >= 1700.0 {
        "ADAPTED"
    } else if gen >= 4 || glicko >= 1535.0 {
        "EVOLVING"
    } else {
        "EMERGING"
    }
}

/// 8-D Poincare Ball & Lorentz Hyperboloid (`kappa = -1.0`) demand bridge, matching PDF Sec 2.2.
pub fn hf_lorentz_bridge_8d_f32(v: &[f32; 8], focus: f32) -> ([f32; 8], f32, f32) {
    let foc = focus.abs().max(0.25);
    let r2: f32 = v.iter().map(|&x| x * x).sum();
    let r_euclid = r2.sqrt();
    if r_euclid < 1e-6 {
        return ([0.0; 8], 1.0, 1.0);
    }
    let r_hyp = (r_euclid / foc).asinh();
    let r_ball = (0.5 * r_hyp).tanh().clamp(0.0, 0.96);
    let scale = r_ball / r_euclid;
    let mut ball = [0.0_f32; 8];
    let mut b2 = 0.0_f32;
    for i in 0..8 {
        ball[i] = v[i] * scale;
        b2 += ball[i] * ball[i];
    }
    let denom = (1.0 - b2).max(1e-4);
    let y0 = ((1.0 + b2) / denom).max(1.0);
    let norm_y = (y0 * y0 - 1.0).max(0.0).sqrt();
    let cap_gain = (y0 + norm_y).powf(1.25).clamp(1.0, 32.0);
    (ball, y0, cap_gain)
}

#[derive(Clone, Debug)]
pub struct CoWorker32 {
    pub role: CoWorkerRole,
    pub is_backend: bool,
    pub seed: u64,
    pub evolution_gen: u64,
    pub train_steps: u64,
    pub last_loss: f32,
    pub plasticity: f32,
    pub glicko_rating: f32,
    pub glicko_rd: f32,
    pub arena_wins: u64,
    pub arena_games: u64,
    pub router_u: [[f32; CW_STATE_DIM]; CW_HEADS],
    pub router_v: [[f32; CW_STATE_DIM]; CW_HEADS],
    pub w_gate: Vec<f32>,
    pub w_val: Vec<f32>,
    pub b_trunk: [f32; CW_TRUNK_DIM],
    pub w_pi: Vec<f32>,
    pub b_pi: [f32; CW_ACTIONS],
    pub w_v: [f32; CW_TRUNK_DIM],
    pub b_v: f32,
    pub w_msg: Vec<f32>,
    pub anchor_w_gate: Vec<f32>,
    pub anchor_w_val: Vec<f32>,
    pub anchor_w_pi: Vec<f32>,
    pub anchor_w_v: [f32; CW_TRUNK_DIM],
    pub rec_state: [f32; CW_STATE_DIM],
    pub pages: Vec<Option<Vec<f32>>>,
    pub modified_slots: HashSet<u32>,
    pub slot_fisher: HashMap<u32, f32>,
}

#[derive(Clone, Debug)]
pub struct CoWorkerOutput {
    pub pi: [f32; CW_ACTIONS],
    pub value: f32,
    pub msg: [f32; CW_MSG_DIM],
    pub trit_msg: Trit16U32,
    pub trit64_msg: BalTrit64,
    pub top_action: usize,
    pub top_prob: f32,
    pub active_slots: [u16; 16],
    pub loops_used: u8,
}

#[derive(Clone, Debug)]
struct ForwardCache32 {
    slots: [(usize, usize, f32); 16],
    e: [f32; CW_SLOT_DIM],
    pre_gate: [f32; CW_TRUNK_DIM],
    gate_sig: [f32; CW_TRUNK_DIM],
    val_lin: [f32; CW_TRUNK_DIM],
    h: [f32; CW_TRUNK_DIM],
    pi: [f32; CW_ACTIONS],
    value: f32,
    msg: [f32; CW_MSG_DIM],
}

#[derive(Clone, Debug)]
pub struct TrainSample32 {
    pub state: [f32; CW_STATE_DIM],
    pub target_pi: [f32; CW_ACTIONS],
    pub target_v: f32,
    pub target_msg: [f32; CW_MSG_DIM],
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub struct DemandProfile {
    pub current: [f32; 8],
    pub drift: f32,
    pub adaptive_plasticity: f32,
    pub dominant_regime: String,
    pub lorentz_y0: f32,
    pub lorentz_cap_gain: f32,
    pub ws_fp: String,
    pub base_state: [f32; CW_STATE_DIM],
}

#[derive(Clone, Debug)]
pub struct CoWorkerDirective {
    pub role: CoWorkerRole,
    pub action_idx: usize,
    pub action_name: String,
    pub confidence: f32,
    pub expected_value: f32,
    pub recommended_dsl: String,
    pub subsystem: String,
    pub stage_label: String,
}

#[derive(Clone, Debug)]
pub struct CoWorkerRoleReport {
    pub role: CoWorkerRole,
    pub active_gen: u64,
    pub active_rating: f32,
    pub active_rd: f32,
    pub active_stage: String,
    pub active_loss: f32,
    pub backend_steps: u64,
    pub backend_loss: f32,
    pub backend_plasticity: f32,
    pub arena_win_rate: f32,
    pub distilled: bool,
    pub polyak_tau: f32,
    pub modified_slots: usize,
}

#[derive(Clone, Debug)]
pub struct CoWorkerCycleReport {
    pub cycle_id: u64,
    pub cycles_total: u64,
    pub demand_regime: String,
    pub demand_drift: f32,
    pub adaptive_plasticity: f32,
    pub lorentz_y0: f32,
    pub lorentz_cap_gain: f32,
    pub avg_glicko: f32,
    pub sum_active_gens: u64,
    pub evolved_roles: Vec<CoWorkerRole>,
    pub role_reports: Vec<CoWorkerRoleReport>,
    pub directives: Vec<CoWorkerDirective>,
    pub consensus_trit: Trit16U32,
    pub consensus_trit64: BalTrit64,
    pub infer_o1_us: f64,
    pub train_samples_per_sec: f64,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct CoWorkerSummary {
    pub exists: bool,
    pub cycles_total: u64,
    pub sum_active_gens: u64,
    pub avg_glicko: f32,
    pub demand_regime: String,
    pub demand_drift: f32,
    pub adaptive_plasticity: f32,
    pub infer_o1_us: f64,
    pub train_sps: f64,
    pub consensus_trit_hex: String,
    pub compact_line: String,
    pub directives: Vec<(String, String, f32, f32, String, f32, String)>,
}

#[derive(Clone, Debug)]
pub struct CoWorkerBenchReport {
    pub bank_bytes_per_worker: usize,
    pub total_4worker_mb: f64,
    pub materialized_bytes: usize,
    pub sparse_infer_us: f64,
    pub full32mb_infer_us: f64,
    pub parity_max_diff: f32,
    pub train_samples_per_sec: f64,
    pub loss_before: f32,
    pub loss_after: f32,
    pub baseline_plasticity: f32,
    pub shifted_plasticity: f32,
    pub shift_plasticity_ratio: f32,
    pub lorentz_cap_gain_8d: f32,
    pub w158_tl3_bytes: usize,
    pub w158_parity_exact: bool,
    pub gpu_active: bool,
}

#[inline]
fn cw_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn hash_f32(seed: u64, idx: u64, scale: f32) -> f32 {
    let u = ((cw_splitmix64(seed ^ idx.wrapping_mul(0xD6E8_FEB8_6659_FD93)) >> 11) as f64)
        / ((1u64 << 53) as f64);
    ((u as f32) * 2.0 - 1.0) * scale
}

#[inline]
fn cw_basis_slot_elem(seed: u64, head: usize, slot: usize, d: usize) -> f32 {
    let key = ((head as u64) << 24) ^ ((slot as u64) << 10) ^ (d as u64);
    hash_f32(seed ^ 0x51A7_C032_0000_0001, key, 0.22)
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    simd_dot_f32(a, b)
}

struct GradAccum32 {
    d_w_gate: Vec<f32>,
    d_w_val: Vec<f32>,
    d_b_trunk: [f32; CW_TRUNK_DIM],
    d_w_pi: Vec<f32>,
    d_b_pi: [f32; CW_ACTIONS],
    d_w_v: [f32; CW_TRUNK_DIM],
    d_b_v: f32,
    d_w_msg: Vec<f32>,
    d_ru: [[f32; CW_STATE_DIM]; CW_HEADS],
    d_rv: [[f32; CW_STATE_DIM]; CW_HEADS],
    slot_grads: BTreeMap<u32, [f32; CW_SLOT_DIM]>,
    loss_sum: f64,
    weight_sum: f64,
    count: usize,
}

impl GradAccum32 {
    fn create_zeroed() -> Self {
        Self {
            d_w_gate: vec![0.0; CW_TRUNK_DIM * CW_SLOT_DIM],
            d_w_val: vec![0.0; CW_TRUNK_DIM * CW_SLOT_DIM],
            d_b_trunk: [0.0; CW_TRUNK_DIM],
            d_w_pi: vec![0.0; CW_ACTIONS * CW_TRUNK_DIM],
            d_b_pi: [0.0; CW_ACTIONS],
            d_w_v: [0.0; CW_TRUNK_DIM],
            d_b_v: 0.0,
            d_w_msg: vec![0.0; CW_MSG_DIM * CW_TRUNK_DIM],
            d_ru: [[0.0; CW_STATE_DIM]; CW_HEADS],
            d_rv: [[0.0; CW_STATE_DIM]; CW_HEADS],
            slot_grads: BTreeMap::new(),
            loss_sum: 0.0,
            weight_sum: 0.0,
            count: 0,
        }
    }
}

impl CoWorker32 {
    pub fn init_seeded(role: CoWorkerRole, is_backend: bool, seed_salt: u64) -> Self {
        let base_seed = 0x32C0_7F00_0000_0001u64
            ^ ((role as u64) << 16)
            ^ ((is_backend as u64) << 8)
            ^ seed_salt;
        let mut router_u = [[0.0_f32; CW_STATE_DIM]; CW_HEADS];
        let mut router_v = [[0.0_f32; CW_STATE_DIM]; CW_HEADS];
        for h in 0..CW_HEADS {
            for j in 0..CW_STATE_DIM {
                let idx = ((h as u64) << 8) + (j as u64);
                router_u[h][j] = hash_f32(base_seed ^ 0x1111, idx, 0.28);
                router_v[h][j] = hash_f32(base_seed ^ 0x2222, idx, 0.28);
            }
        }
        let w_gate: Vec<f32> = (0..(CW_TRUNK_DIM * CW_SLOT_DIM))
            .map(|i| hash_f32(base_seed ^ 0x3333, i as u64, 0.85))
            .collect();
        let w_val: Vec<f32> = (0..(CW_TRUNK_DIM * CW_SLOT_DIM))
            .map(|i| hash_f32(base_seed ^ 0x4444, i as u64, 0.85))
            .collect();
        let w_pi: Vec<f32> = (0..(CW_ACTIONS * CW_TRUNK_DIM))
            .map(|i| hash_f32(base_seed ^ 0x5555, i as u64, 0.24))
            .collect();
        let mut w_v = [0.0_f32; CW_TRUNK_DIM];
        for (i, x) in w_v.iter_mut().enumerate() {
            *x = hash_f32(base_seed ^ 0x6666, i as u64, 0.24);
        }
        let w_msg: Vec<f32> = (0..(CW_MSG_DIM * CW_TRUNK_DIM))
            .map(|i| hash_f32(base_seed ^ 0x7777, i as u64, 0.24))
            .collect();

        let anchor_w_gate = w_gate.clone();
        let anchor_w_val = w_val.clone();
        let anchor_w_pi = w_pi.clone();
        let anchor_w_v = w_v;

        Self {
            role,
            is_backend,
            seed: base_seed,
            evolution_gen: 0,
            train_steps: 0,
            last_loss: 2.8,
            plasticity: 1.0,
            glicko_rating: 1500.0,
            glicko_rd: if is_backend { 210.0 } else { 190.0 },
            arena_wins: 0,
            arena_games: 0,
            router_u,
            router_v,
            w_gate,
            w_val,
            b_trunk: [0.0; CW_TRUNK_DIM],
            w_pi,
            b_pi: [0.0; CW_ACTIONS],
            w_v,
            b_v: 0.0,
            w_msg,
            anchor_w_gate,
            anchor_w_val,
            anchor_w_pi,
            anchor_w_v,
            rec_state: [0.0; CW_STATE_DIM],
            pages: vec![None; CW_TOTAL_PAGES],
            modified_slots: HashSet::new(),
            slot_fisher: HashMap::new(),
        }
    }

    fn cw_ensure_page(&mut self, head: usize, slot: usize) -> &mut Vec<f32> {
        let local_page = slot / CW_SLOTS_PER_PAGE;
        let page_idx = head * CW_PAGES_PER_HEAD + local_page;
        if self.pages[page_idx].is_none() {
            let mut page = vec![0.0_f32; CW_PAGE_FLOATS];
            let base_slot = local_page * CW_SLOTS_PER_PAGE;
            for ls in 0..CW_SLOTS_PER_PAGE {
                let s = base_slot + ls;
                let off = ls * CW_SLOT_DIM;
                for d in 0..CW_SLOT_DIM {
                    page[off + d] = cw_basis_slot_elem(self.seed, head, s, d);
                }
            }
            self.pages[page_idx] = Some(page);
        }
        self.pages[page_idx].get_or_insert_with(|| vec![0.0; CW_PAGE_FLOATS])
    }

    #[inline]
    fn cw_read_slot_into(&self, head: usize, slot: usize, dst: &mut [f32; CW_SLOT_DIM], w: f32) {
        let page_idx = head * CW_PAGES_PER_HEAD + (slot / CW_SLOTS_PER_PAGE);
        if let Some(ref page) = self.pages[page_idx] {
            let off = (slot % CW_SLOTS_PER_PAGE) * CW_SLOT_DIM;
            let src = &page[off..off + CW_SLOT_DIM];
            simd_axpy_f32(dst, src, w);
        } else {
            for d in 0..CW_SLOT_DIM {
                dst[d] += w * cw_basis_slot_elem(self.seed, head, slot, d);
            }
        }
    }

    #[inline]
    fn cw_read_slot_slice(&self, head: usize, slot: usize, out: &mut [f32; CW_SLOT_DIM]) {
        let page_idx = head * CW_PAGES_PER_HEAD + (slot / CW_SLOTS_PER_PAGE);
        if let Some(ref page) = self.pages[page_idx] {
            let off = (slot % CW_SLOTS_PER_PAGE) * CW_SLOT_DIM;
            out.copy_from_slice(&page[off..off + CW_SLOT_DIM]);
        } else {
            for d in 0..CW_SLOT_DIM {
                out[d] = cw_basis_slot_elem(self.seed, head, slot, d);
            }
        }
    }

    pub fn materialize_full_bank(&mut self) {
        for h in 0..CW_HEADS {
            for p in 0..CW_PAGES_PER_HEAD {
                let _ = self.cw_ensure_page(h, p * CW_SLOTS_PER_PAGE);
            }
        }
    }

    pub fn allocated_bank_bytes(&self) -> usize {
        self.pages
            .iter()
            .filter_map(|p| p.as_ref().map(|v| v.len() * std::mem::size_of::<f32>()))
            .sum()
    }

    #[inline]
    fn cw_route_head(&self, head: usize, state: &[f32; CW_STATE_DIM]) -> ((usize, f32), (usize, f32)) {
        let du = dot_slice(&self.router_u[head], state);
        let dv = dot_slice(&self.router_v[head], state);
        hf_route_2d_page_local(du, dv, 1.35, true)
    }

    fn cw_forward_pass(&self, state: &[f32; CW_STATE_DIM]) -> ForwardCache32 {
        let mut slots = [(0usize, 0usize, 0.0_f32); 16];
        let mut e = [0.0_f32; CW_SLOT_DIM];
        let head_scale = 1.0 / (CW_HEADS as f32);

        for head in 0..CW_HEADS {
            let ((s0, w0), (s1, w1)) = self.cw_route_head(head, state);
            let sw0 = w0 * head_scale;
            let sw1 = w1 * head_scale;
            slots[head * 2] = (head, s0, sw0);
            slots[head * 2 + 1] = (head, s1, sw1);
            self.cw_read_slot_into(head, s0, &mut e, sw0);
            self.cw_read_slot_into(head, s1, &mut e, sw1);
        }

        let mut pre_gate = [0.0_f32; CW_TRUNK_DIM];
        let mut gate_sig = [0.0_f32; CW_TRUNK_DIM];
        let mut val_lin = [0.0_f32; CW_TRUNK_DIM];
        let mut h = [0.0_f32; CW_TRUNK_DIM];
        for i in 0..CW_TRUNK_DIM {
            let off = i * CW_SLOT_DIM;
            let pg = (dot_slice(&self.w_gate[off..off + CW_SLOT_DIM], &e) + self.b_trunk[i])
                .clamp(-12.0, 12.0);
            let vl = dot_slice(&self.w_val[off..off + CW_SLOT_DIM], &e);
            let sig = 1.0 / (1.0 + (-pg).exp());
            pre_gate[i] = pg;
            gate_sig[i] = sig;
            val_lin[i] = vl;
            h[i] = (pg * sig) * vl;
        }

        let mut logits = [0.0_f32; CW_ACTIONS];
        let mut max_l = f32::NEG_INFINITY;
        for a in 0..CW_ACTIONS {
            let off = a * CW_TRUNK_DIM;
            let l = dot_slice(&self.w_pi[off..off + CW_TRUNK_DIM], &h) + self.b_pi[a];
            let lc = if l.is_finite() { l } else { 0.0 };
            logits[a] = lc;
            if lc > max_l {
                max_l = lc;
            }
        }
        let mut pi = [0.0_f32; CW_ACTIONS];
        let mut sum_exp = 0.0_f32;
        for a in 0..CW_ACTIONS {
            let ex = (logits[a] - max_l).clamp(-20.0, 0.0).exp();
            pi[a] = ex;
            sum_exp += ex;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-9);
        for p in &mut pi {
            *p *= inv_sum;
        }

        let v_raw = dot_slice(&self.w_v, &h) + self.b_v;
        let value = if v_raw.is_finite() { v_raw.tanh() } else { 0.0 };
        let mut msg = [0.0_f32; CW_MSG_DIM];
        for m in 0..CW_MSG_DIM {
            let off = m * CW_TRUNK_DIM;
            let r = dot_slice(&self.w_msg[off..off + CW_TRUNK_DIM], &h);
            msg[m] = if r.is_finite() { r.tanh() } else { 0.0 };
        }

        ForwardCache32 {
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

    fn cw_readouts_from_trunk(&self, h: &[f32; CW_TRUNK_DIM]) -> ([f32; CW_ACTIONS], f32, [f32; CW_MSG_DIM]) {
        let mut logits = [0.0_f32; CW_ACTIONS];
        let mut max_l = f32::NEG_INFINITY;
        for a in 0..CW_ACTIONS {
            let off = a * CW_TRUNK_DIM;
            let l = dot_slice(&self.w_pi[off..off + CW_TRUNK_DIM], h) + self.b_pi[a];
            let lc = if l.is_finite() { l } else { 0.0 };
            logits[a] = lc;
            if lc > max_l {
                max_l = lc;
            }
        }
        let mut pi = [0.0_f32; CW_ACTIONS];
        let mut sum_exp = 0.0_f32;
        for a in 0..CW_ACTIONS {
            let ex = (logits[a] - max_l).clamp(-20.0, 0.0).exp();
            pi[a] = ex;
            sum_exp += ex;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-9);
        for p in &mut pi {
            *p *= inv_sum;
        }
        let v_raw = dot_slice(&self.w_v, h) + self.b_v;
        let value = if v_raw.is_finite() { v_raw.tanh() } else { 0.0 };
        let mut msg = [0.0_f32; CW_MSG_DIM];
        for m in 0..CW_MSG_DIM {
            let off = m * CW_TRUNK_DIM;
            let r = dot_slice(&self.w_msg[off..off + CW_TRUNK_DIM], h);
            msg[m] = if r.is_finite() { r.tanh() } else { 0.0 };
        }
        (pi, value, msg)
    }

    fn cw_pack_output(
        c: &ForwardCache32,
        state: &[f32; CW_STATE_DIM],
        pi: [f32; CW_ACTIONS],
        value: f32,
        msg: [f32; CW_MSG_DIM],
        loops_used: u8,
    ) -> CoWorkerOutput {
        let mut top_action = 0usize;
        let mut top_prob = pi[0];
        for (a, &p) in pi.iter().enumerate().skip(1) {
            if p > top_prob {
                top_prob = p;
                top_action = a;
            }
        }
        let mut active_slots = [0u16; 16];
        for (i, &(_, s, _)) in c.slots.iter().enumerate() {
            active_slots[i] = s as u16;
        }
        let trit_msg = Trit16U32::from_f32_slice(&msg, 0.04);
        let mut pos64 = trit_msg.pos_mask() as u64;
        let mut neg64 = trit_msg.neg_mask() as u64;
        for (a, &prob) in pi.iter().enumerate() {
            if prob > 0.095 {
                pos64 |= 1u64 << (16 + a);
            } else if prob < 0.030 {
                neg64 |= 1u64 << (16 + a);
            }
        }
        for (k, &sv) in state.iter().take(16).enumerate() {
            if sv > 0.48 {
                pos64 |= 1u64 << (32 + k);
            } else if sv < 0.15 {
                neg64 |= 1u64 << (32 + k);
            }
        }
        for (k, &hv) in c.h.iter().take(16).enumerate() {
            if hv > 0.15 {
                pos64 |= 1u64 << (48 + k);
            } else if hv < -0.15 {
                neg64 |= 1u64 << (48 + k);
            }
        }
        CoWorkerOutput {
            pi,
            value,
            msg,
            trit_msg,
            trit64_msg: BalTrit64::new(pos64, neg64),
            top_action,
            top_prob,
            active_slots,
            loops_used,
        }
    }

    pub fn cw_infer_o1(&self, state: &[f32; CW_STATE_DIM]) -> CoWorkerOutput {
        let c = self.cw_forward_pass(state);
        Self::cw_pack_output(&c, state, c.pi, c.value, c.msg, 1)
    }

    pub fn cw_infer_looped_o1(&self, state: &[f32; CW_STATE_DIM], max_loops: usize) -> CoWorkerOutput {
        let mut c = self.cw_forward_pass(state);
        let loops = max_loops.clamp(1, 3);
        if loops <= 1 {
            return Self::cw_pack_output(&c, state, c.pi, c.value, c.msg, 1);
        }
        let mut h_rec = self.rec_state;
        rwkv7_baltrit_state_step(&mut h_rec, state, 0.30);
        let mut cur_state = *state;
        let mut loops_done = 1u8;
        for _ in 1..loops {
            let prev_sig = BalTrit64::from_f32_deadzone(&c.h, 0.08);
            for j in 0..CW_STATE_DIM {
                let fb = c.h[j] * 0.25 + h_rec[j] * 0.20;
                cur_state[j] = (0.78 * cur_state[j] + 0.22 * fb).clamp(-1.0, 1.0);
            }
            let c_next = self.cw_forward_pass(&cur_state);
            for j in 0..CW_TRUNK_DIM {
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
        let (pi, value, msg) = self.cw_readouts_from_trunk(&c.h);
        Self::cw_pack_output(&c, state, pi, value, msg, loops_done)
    }

    pub fn build_ternary_trunk_shadow(&self) -> TernaryTrunkShadow {
        TernaryTrunkShadow::from_swiglu(&self.w_gate, &self.w_val, CW_TRUNK_DIM, CW_SLOT_DIM)
    }

    fn compute_sample_loss(c: &ForwardCache32, s: &TrainSample32) -> f32 {
        let mut ce = 0.0_f32;
        for a in 0..CW_ACTIONS {
            ce -= s.target_pi[a] * c.pi[a].max(1e-6).ln();
        }
        let dv = c.value - s.target_v;
        let mut dm = 0.0_f32;
        for m in 0..CW_MSG_DIM {
            let d = c.msg[m] - s.target_msg[m];
            dm += d * d;
        }
        (ce + 0.5 * dv * dv + (0.25 / (CW_MSG_DIM as f32)) * dm) * s.weight
    }

    pub fn cw_eval_loss(&self, samples: &[TrainSample32]) -> f32 {
        if samples.is_empty() {
            return self.last_loss;
        }
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for s in samples {
            let c = self.cw_forward_pass(&s.state);
            num += Self::compute_sample_loss(&c, s) as f64;
            den += s.weight.max(0.05) as f64;
        }
        (num / den.max(1e-6)) as f32
    }

    fn accum_sample(cw: &CoWorker32, s: &TrainSample32, acc: &mut GradAccum32) {
        let c = cw.cw_forward_pass(&s.state);
        let w_s = s.weight.clamp(0.1, 4.0);
        acc.loss_sum += Self::compute_sample_loss(&c, s) as f64;
        acc.weight_sum += w_s as f64;
        acc.count += 1;

        let mut dh = [0.0_f32; CW_TRUNK_DIM];
        for a in 0..CW_ACTIONS {
            let d_logit = (c.pi[a] - s.target_pi[a]) * w_s;
            acc.d_b_pi[a] += d_logit;
            let off = a * CW_TRUNK_DIM;
            simd_axpy_f32(&mut acc.d_w_pi[off..off + CW_TRUNK_DIM], &c.h, d_logit);
            simd_axpy_f32(&mut dh, &cw.w_pi[off..off + CW_TRUNK_DIM], d_logit);
        }
        let d_v = (c.value - s.target_v) * (1.0 - c.value * c.value) * w_s;
        acc.d_b_v += d_v;
        simd_axpy_f32(&mut acc.d_w_v, &c.h, d_v);
        simd_axpy_f32(&mut dh, &cw.w_v, d_v);

        let msg_scale = (1.8 / (CW_MSG_DIM as f32)) * w_s;
        for m in 0..CW_MSG_DIM {
            let dm = msg_scale * (c.msg[m] - s.target_msg[m]) * (1.0 - c.msg[m] * c.msg[m]);
            let off = m * CW_TRUNK_DIM;
            simd_axpy_f32(&mut acc.d_w_msg[off..off + CW_TRUNK_DIM], &c.h, dm);
            simd_axpy_f32(&mut dh, &cw.w_msg[off..off + CW_TRUNK_DIM], dm);
        }

        let mut de = [0.0_f32; CW_SLOT_DIM];
        for i in 0..CW_TRUNK_DIM {
            let sig = c.gate_sig[i];
            let pg = c.pre_gate[i];
            let g_act = pg * sig;
            let d_pg = dh[i] * c.val_lin[i] * (sig + g_act * (1.0 - sig));
            let d_vl = dh[i] * g_act;
            acc.d_b_trunk[i] += d_pg;
            let off = i * CW_SLOT_DIM;
            simd_axpy_f32(&mut acc.d_w_gate[off..off + CW_SLOT_DIM], &c.e, d_pg);
            simd_axpy_f32(&mut acc.d_w_val[off..off + CW_SLOT_DIM], &c.e, d_vl);
            simd_axpy_f32(&mut de, &cw.w_gate[off..off + CW_SLOT_DIM], d_pg);
            simd_axpy_f32(&mut de, &cw.w_val[off..off + CW_SLOT_DIM], d_vl);
        }

        for &(head, slot, w) in &c.slots {
            let key = ((head as u32) << 12) | (slot as u32);
            let entry = acc.slot_grads.entry(key).or_insert([0.0; CW_SLOT_DIM]);
            simd_axpy_f32(entry, &de, w);
        }
        let mut slot_a = [0.0_f32; CW_SLOT_DIM];
        let mut slot_b = [0.0_f32; CW_SLOT_DIM];
        for head in 0..CW_HEADS {
            let (h0, s0, w0) = c.slots[head * 2];
            let (h1, s1, w1) = c.slots[head * 2 + 1];
            cw.cw_read_slot_slice(h0, s0, &mut slot_a);
            cw.cw_read_slot_slice(h1, s1, &mut slot_b);
            let diff = (dot_slice(&de, &slot_a) - dot_slice(&de, &slot_b)) * (w0 * w1) * 4.0;
            let du = diff.clamp(-0.6, 0.6);
            simd_axpy_f32(&mut acc.d_ru[head], &s.state, du);
            simd_axpy_f32(&mut acc.d_rv[head], &s.state, -du * 0.5);
        }
    }

    pub fn cw_train_parallel(
        &mut self,
        samples: &[TrainSample32],
        pool: &ParallelPool,
        lr_base: f32,
        elastic_lambda: f32,
    ) -> (f32, f32, f64) {
        let t0 = Instant::now();
        if samples.is_empty() {
            return (self.last_loss, self.last_loss, 0.0);
        }
        let n = samples.len();
        let n_chunks = pool.thread_count().max(1).min(n);
        let chunk_sz = (n + n_chunks - 1) / n_chunks;
        let mut accums: Vec<GradAccum32> = (0..n_chunks).map(|_| GradAccum32::create_zeroed()).collect();
        let ptr = SendSlicePtr::new(&mut accums);
        let cw_ref: &CoWorker32 = self;

        pool.par_for(n_chunks, 1, |cs, ce| {
            for ci in cs..ce {
                let start = ci * chunk_sz;
                let end = (start + chunk_sz).min(n);
                if start >= end {
                    continue;
                }
                let acc = unsafe { ptr.get_mut(ci) };
                for s in &samples[start..end] {
                    Self::accum_sample(cw_ref, s, acc);
                }
            }
        });

        let mut loss_total = 0.0_f64;
        let mut w_total = 0.0_f64;
        for a in &accums {
            loss_total += a.loss_sum;
            w_total += a.weight_sum;
        }
        let loss_before = (loss_total / w_total.max(1e-6)) as f32;
        let eff_lr = (lr_base * self.plasticity) / (n as f32);
        self.cw_apply_accum_grads(&accums, eff_lr, elastic_lambda);
        self.train_steps += 1;
        let loss_after = self.cw_eval_loss(samples);
        self.last_loss = loss_after;
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        (loss_before, loss_after, (n as f64) / secs)
    }

    fn cw_apply_accum_grads(&mut self, accums: &[GradAccum32], eff_lr: f32, elastic_lambda: f32) {
        let mut g_gate = vec![0.0_f32; self.w_gate.len()];
        let mut g_val = vec![0.0_f32; self.w_val.len()];
        let mut g_b_trunk = [0.0_f32; CW_TRUNK_DIM];
        let mut g_v = [0.0_f32; CW_TRUNK_DIM];
        let mut g_bv = 0.0_f32;
        let mut g_pi = vec![0.0_f32; self.w_pi.len()];
        let mut g_b_pi = [0.0_f32; CW_ACTIONS];
        let mut g_msg = vec![0.0_f32; self.w_msg.len()];
        let mut g_ru = [[0.0_f32; CW_STATE_DIM]; CW_HEADS];
        let mut g_rv = [[0.0_f32; CW_STATE_DIM]; CW_HEADS];
        let mut slot_merged: BTreeMap<u32, [f32; CW_SLOT_DIM]> = BTreeMap::new();

        for a in accums {
            simd_axpy_f32(&mut g_gate, &a.d_w_gate, 1.0);
            simd_axpy_f32(&mut g_val, &a.d_w_val, 1.0);
            simd_axpy_f32(&mut g_b_trunk, &a.d_b_trunk, 1.0);
            simd_axpy_f32(&mut g_v, &a.d_w_v, 1.0);
            g_bv += a.d_b_v;
            simd_axpy_f32(&mut g_pi, &a.d_w_pi, 1.0);
            simd_axpy_f32(&mut g_b_pi, &a.d_b_pi, 1.0);
            simd_axpy_f32(&mut g_msg, &a.d_w_msg, 1.0);
            for h in 0..CW_HEADS {
                simd_axpy_f32(&mut g_ru[h], &a.d_ru[h], 1.0);
                simd_axpy_f32(&mut g_rv[h], &a.d_rv[h], 1.0);
            }
            for (&key, grad) in &a.slot_grads {
                let entry = slot_merged.entry(key).or_insert([0.0; CW_SLOT_DIM]);
                simd_axpy_f32(entry, grad, 1.0);
            }
        }

        baltrit64_sam_lite_step(&mut self.w_gate, &g_gate, Some(&self.anchor_w_gate), eff_lr, elastic_lambda, 2.5);
        baltrit64_sam_lite_step(&mut self.w_val, &g_val, Some(&self.anchor_w_val), eff_lr, elastic_lambda, 2.5);
        baltrit64_sam_lite_step(&mut self.b_trunk, &g_b_trunk, None, eff_lr, 0.0, 2.0);
        baltrit64_sam_lite_step(&mut self.w_v, &g_v, Some(&self.anchor_w_v), eff_lr, elastic_lambda, 2.5);
        self.b_v = (self.b_v - eff_lr * g_bv).clamp(-2.0, 2.0);
        baltrit64_sam_lite_step(&mut self.w_pi, &g_pi, Some(&self.anchor_w_pi), eff_lr, elastic_lambda, 2.5);
        baltrit64_sam_lite_step(&mut self.b_pi, &g_b_pi, None, eff_lr, 0.0, 2.0);
        baltrit64_sam_lite_step(&mut self.w_msg, &g_msg, None, eff_lr, 0.0, 2.5);
        for h in 0..CW_HEADS {
            baltrit64_sam_lite_step(&mut self.router_u[h], &g_ru[h], None, eff_lr * 0.65, 0.001, 1.8);
            baltrit64_sam_lite_step(&mut self.router_v[h], &g_rv[h], None, eff_lr * 0.65, 0.001, 1.8);
        }

        let slot_lr = eff_lr * 1.65;
        for (key, grad) in slot_merged {
            let head = ((key >> 12) & 0xF) as usize;
            let slot = (key & 0xFFF) as usize;
            self.modified_slots.insert(key);
            let grad_sq = simd_dot_f32(&grad, &grad);
            let prev_f = self.slot_fisher.get(&key).copied().unwrap_or(0.05);
            self.slot_fisher.insert(key, (prev_f * 0.96 + grad_sq).clamp(1e-5, 1e4));
            let page = self.cw_ensure_page(head, slot);
            let off = (slot % CW_SLOTS_PER_PAGE) * CW_SLOT_DIM;
            let dst = &mut page[off..off + CW_SLOT_DIM];
            baltrit64_sam_lite_step(dst, &grad, None, slot_lr, 0.0, 2.5);
        }

        for i in 0..self.w_gate.len() {
            self.anchor_w_gate[i] = 0.995 * self.anchor_w_gate[i] + 0.005 * self.w_gate[i];
            self.anchor_w_val[i] = 0.995 * self.anchor_w_val[i] + 0.005 * self.w_val[i];
        }
        for i in 0..self.w_pi.len() {
            self.anchor_w_pi[i] = 0.995 * self.anchor_w_pi[i] + 0.005 * self.w_pi[i];
        }
        for i in 0..CW_TRUNK_DIM {
            self.anchor_w_v[i] = 0.995 * self.anchor_w_v[i] + 0.005 * self.w_v[i];
        }
    }

    fn apply_cw_merge_candidate(
        &self,
        teacher: &CoWorker32,
        ranked_keys: &[u32],
        top_k: usize,
        tau: f32,
        conic_w: f32,
        use_slerp: bool,
    ) -> CoWorker32 {
        let mut cand = self.clone();
        let t = tau.clamp(0.05, 0.90);
        let omt = 1.0 - t;
        for h in 0..CW_HEADS {
            ties_distill_slice(&mut cand.router_u[h], &teacher.router_u[h], t, 1.8);
            ties_distill_slice(&mut cand.router_v[h], &teacher.router_v[h], t, 1.8);
        }
        if use_slerp {
            slerp_4d_glome_slice(&mut cand.w_gate, &teacher.w_gate, t, conic_w, 2.5);
            slerp_4d_glome_slice(&mut cand.w_val, &teacher.w_val, t, conic_w, 2.5);
            slerp_4d_glome_slice(&mut cand.w_pi, &teacher.w_pi, t, conic_w, 2.5);
            slerp_4d_glome_slice(&mut cand.w_msg, &teacher.w_msg, t, conic_w, 2.5);
        } else {
            ties_distill_slice(&mut cand.w_gate, &teacher.w_gate, t, 2.5);
            ties_distill_slice(&mut cand.w_val, &teacher.w_val, t, 2.5);
            ties_distill_slice(&mut cand.w_pi, &teacher.w_pi, t, 2.5);
            ties_distill_slice(&mut cand.w_msg, &teacher.w_msg, t, 2.5);
        }
        ties_distill_slice(&mut cand.b_trunk, &teacher.b_trunk, t, 2.0);
        ties_distill_slice(&mut cand.w_v, &teacher.w_v, t, 2.5);
        cand.b_v = omt * cand.b_v + t * teacher.b_v;
        ties_distill_slice(&mut cand.b_pi, &teacher.b_pi, t, 2.0);

        let mut teacher_slot = [0.0_f32; CW_SLOT_DIM];
        let keep = top_k.min(ranked_keys.len());
        for &key in &ranked_keys[..keep] {
            let head = ((key >> 12) & 0xF) as usize;
            let slot = (key & 0xFFF) as usize;
            teacher.cw_read_slot_slice(head, slot, &mut teacher_slot);
            cand.modified_slots.insert(key);
            let tf = teacher.slot_fisher.get(&key).copied().unwrap_or(0.25);
            let cf = cand.slot_fisher.get(&key).copied().unwrap_or(0.05);
            cand.slot_fisher.insert(key, (omt * cf + t * tf).max(1e-5));
            let page = cand.cw_ensure_page(head, slot);
            let off = (slot % CW_SLOTS_PER_PAGE) * CW_SLOT_DIM;
            let dst = &mut page[off..off + CW_SLOT_DIM];
            if use_slerp {
                slerp_4d_glome_slice(dst, &teacher_slot, t, conic_w, 2.5);
            } else {
                ties_distill_slice(dst, &teacher_slot, t, 2.5);
            }
        }
        cand
    }

    /// Monotonic `BalTrit64` TIES distillation from evolved back-end trainer into active co-worker.
    pub fn distill_from_backend(&mut self, teacher: &CoWorker32, tau: f32) {
        let ranked = rank_slots_by_fisher(
            &teacher.modified_slots,
            &teacher.slot_fisher,
            teacher.modified_slots.len(),
        );
        let mut next = self.apply_cw_merge_candidate(teacher, &ranked, ranked.len(), tau, 1.0, false);
        next.evolution_gen = self.evolution_gen + 1;
        next.last_loss = teacher.last_loss;
        next.plasticity = teacher.plasticity;
        *self = next;
    }

    /// Verified Fisher-ranked TIES + 4D Glome $S^3$ SLERP merge grid with W1.58A8 screening & anchor gate.
    pub fn distill_verified_grid_cw(
        &mut self,
        teacher: &CoWorker32,
        eval_samples: &[TrainSample32],
        anchor_samples: &[TrainSample32],
    ) -> (bool, f32, bool) {
        let val_before = self.cw_eval_loss(eval_samples);
        let anc_before = self.cw_eval_loss(anchor_samples);
        let ranked = rank_slots_by_fisher(
            &teacher.modified_slots,
            &teacher.slot_fisher,
            teacher.modified_slots.len().max(1),
        );
        let mut candidates = Vec::with_capacity(MERGE_GRID_SPECS.len());
        for &spec in &MERGE_GRID_SPECS {
            let top_k = (((ranked.len() as f32) * spec.fisher_frac).ceil() as usize).clamp(0, ranked.len());
            let cand = self.apply_cw_merge_candidate(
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
            let probe = self.cw_forward_pass(&s.state);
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
            let v_after = cand.cw_eval_loss(eval_samples);
            let a_after = cand.cw_eval_loss(anchor_samples);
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
            win.plasticity = teacher.plasticity;
            *self = win;
            return (true, tau, used_slerp);
        }
        (false, 0.0, false)
    }
}

fn count_file_lines_matching(ws: &Path, fname: &str, needle: &str) -> usize {
    read_text_lossy(&ws.join(fname))
        .map(|s| s.lines().filter(|l| l.contains(needle)).count())
        .unwrap_or(0)
}

fn build_demand_profile(ws: &Path, prev_ema: &[f32; 8]) -> (DemandProfile, ClosedLoopFeedback) {
    let arch = read_arch_audit_summary(ws);
    let bug = read_bug_hunt_summary(ws);
    let ae = read_alpha_evolve_summary(ws);
    let fb = ClosedLoopFeedback::load(ws);
    let models_ms = fb.models_avg_ms;
    let chat_sig_cnt = count_file_lines_matching(ws, "DEEP_CALC_BOT_WORK_SIGNALS.txt", "sub=");
    let sota_runs = read_text_lossy(&ws.join("DEEP_CALC_SOTA_RESEARCH_LOG.txt"))
        .map(|t| t.lines().filter(|l| l.starts_with("=== DAILY SOTA")).count())
        .unwrap_or(0);
    let sae_dups = fb.sae_dup_grp;

    let bug_d = if bug.open_critical + bug.open_high > 0 {
        (0.65 + 0.1 * ((bug.open_critical + bug.open_high) as f32)).min(1.0)
    } else if bug.open_total > 0 {
        (0.25 + 0.02 * (bug.open_total as f32)).min(0.6)
    } else {
        0.10
    };
    let arch_d = (((100usize.saturating_sub(arch.arch_health)) as f32) / 50.0).clamp(0.12, 1.0);
    let sae_d = (sae_dups / 5.0).clamp(0.05, 1.0);
    let eng_d = (models_ms / 45.0).clamp(0.15, 1.0);
    let sol_d = fb.solver_pressure.clamp(0.10, 1.0);
    let cre_d = (1.0 - (ae.verified_gains as f32 / 90.0)).clamp(0.20, 0.90);
    let chat_d = ((chat_sig_cnt as f32) / 6.0).clamp(0.05, 1.0);
    let sota_d = if sota_runs > 0 {
        (0.35 + 0.25 * (1.0 - fb.hf_conic_cull)).clamp(0.25, 0.85)
    } else {
        0.72
    };

    let mut current = [bug_d, arch_d, sae_d, eng_d, sol_d, cre_d, chat_d, sota_d];
    let sat_pkt = aisat_workspace_packet(ws);
    let arch_chk = aisat_check_arch_refactor_sat(1800, 220, 8, 0, 0);
    let sat_boost = if arch_chk.sat { 0.0 } else { 0.25 };
    current[4] = (current[4] * 0.82 + (1.0 - sat_pkt.sat_health_score) * 0.18 + sat_boost).clamp(0.0, 1.0);
    let mut sum_abs = 0.0_f32;
    let mut max_abs = 0.0_f32;
    for i in 0..8 {
        let d = (current[i] - prev_ema[i]).abs();
        sum_abs += d;
        if d > max_abs {
            max_abs = d;
        }
    }
    let drift = (sum_abs / 8.0 + 0.65 * max_abs).clamp(0.0, 2.0);
    let adaptive_plasticity = (1.0 + 3.2 * drift).clamp(1.0, 3.5);

    let names = [
        "BUG_SURGE",
        "ARCH_DEDUP",
        "SAE_DEDUP",
        "ENGINE_SIMD",
        "SOLVER_PERF",
        "CREATIVE_HF",
        "CHAT_DIRECTED",
        "SOTA_FRONTIER",
    ];
    let mut best_i = 0usize;
    for i in 1..8 {
        if current[i] > current[best_i] {
            best_i = i;
        }
    }
    let dominant_regime = if current[best_i] < 0.38 {
        "BALANCED".to_string()
    } else {
        names[best_i].to_string()
    };

    let (ball8, lorentz_y0, lorentz_cap_gain) = hf_lorentz_bridge_8d_f32(&current, 1.25);
    let g0 = hf_glome_lift([current[0], current[1], current[2]], [0.5, 0.5, 0.5], 1.25);
    let g1 = hf_glome_lift([current[3], current[5], current[6]], [0.5, 0.5, 0.5], 1.45);
    let ws_fp = compute_workspace_fingerprint(ws);
    let fp_seed = hf_sha256_seed64(&ws_fp);

    let mut s = [0.0_f32; CW_STATE_DIM];
    s[..8].copy_from_slice(&current);
    s[8..16].copy_from_slice(&ball8);
    for i in 16..CW_STATE_DIM {
        let g = if i < 40 { g0[i % 4] } else { g1[i % 4] };
        let j = hash_f32(fp_seed ^ 0x9932, i as u64, 0.20);
        let ctx_t = fb.context_trit64.get(i) as f32;
        let peer_t = fb.peer_brains_trit64.get(i) as f32;
        s[i] = if i >= 32 {
            (0.64 * g + 0.14 * j + 0.12 * ctx_t + 0.10 * peer_t + 0.06 * drift).tanh()
        } else {
            (0.78 * g + 0.22 * j + 0.08 * drift).tanh()
        };
    }

    (
        DemandProfile {
            current,
            drift,
            adaptive_plasticity,
            dominant_regime,
            lorentz_y0,
            lorentz_cap_gain,
            ws_fp,
            base_state: s,
        },
        fb,
    )
}

fn oracle_action_for_demand(role: CoWorkerRole, d: &[f32; 8]) -> usize {
    match role {
        CoWorkerRole::ArchitectSolver => {
            if d[0] > 0.50 {
                2 // hunt_bugs_critical_pass
            } else if d[2] >= d[1] && d[2] > 0.45 {
                3 // audit_sae_dedup_aliases
            } else if d[1] >= 0.35 {
                1 // dedup_boilerplate_cluster
            } else if d[6] > 0.35 {
                14 // triage_chat_work_signals
            } else if d[4] > 0.30 {
                5 // bench_hypersat_omega
            } else {
                0 // scan_arch_coupling
            }
        }
        CoWorkerRole::HyperFocalEngine => {
            if d[3] > 0.55 {
                3 // profile_ecstatica_simd_tiles
            } else if d[7] > 0.55 {
                9 // fuse_sota_guidance_delta
            } else if d[5] > 0.50 {
                1 // sweep_hyperfocal_foveal_gain
            } else if d[6] > 0.40 {
                15 // dispatch_top_pipe_batch
            } else {
                0 // bridge_dim8_lorentz_eval
            }
        }
    }
}

fn simulate_coworker_transition(
    state: &[f32; CW_STATE_DIM],
    role: CoWorkerRole,
    action: usize,
    demand: &[f32; 8],
) -> ([f32; CW_STATE_DIM], f32) {
    let mut next = *state;
    let a = action % CW_ACTIONS;
    let glome = hf_glome_lift(
        [
            state[a % CW_STATE_DIM],
            state[(a + 11) % CW_STATE_DIM],
            ((a as f32) - 7.5) * 0.11,
        ],
        [demand[0], demand[1], demand[3]],
        1.20 + 0.15 * ((role as usize) as f32),
    );
    for k in 0..4 {
        let idx = 16 + ((a * 5 + k * 9) % (CW_STATE_DIM - 16));
        next[idx] = (0.70 * next[idx] + 0.35 * glome[k]).tanh();
    }
    let oracle_a = oracle_action_for_demand(role, demand);
    let r = if a == oracle_a {
        0.72 + 0.22 * glome[3].abs()
    } else if (a % 4) == (oracle_a % 4) {
        0.38 + 0.18 * glome[0].abs()
    } else {
        0.08 + 0.15 * glome[1].abs()
    };
    (next, r.clamp(-1.0, 1.0))
}

fn build_demand_samples(
    role: CoWorkerRole,
    prof: &DemandProfile,
    count: usize,
    seed: u64,
    emp_bias: f32,
) -> Vec<TrainSample32> {
    let mut samples = Vec::with_capacity(count);
    for i in 0..count {
        let mut st = prof.base_state;
        let mut d_pert = prof.current;
        for k in 0..8 {
            let delta = hash_f32(seed ^ 0xA100, (i * 8 + k) as u64, 0.16);
            d_pert[k] = (d_pert[k] + delta).clamp(0.05, 1.0);
            st[k] = d_pert[k];
        }
        let (ball8, _, _) = hf_lorentz_bridge_8d_f32(&d_pert, 1.25);
        st[8..16].copy_from_slice(&ball8);
        for j in 16..CW_STATE_DIM {
            st[j] = (st[j] + hash_f32(seed ^ 0xB200, (i * 64 + j) as u64, 0.14)).tanh();
        }
        let best_a = oracle_action_for_demand(role, &d_pert);
        let (_, r_raw) = simulate_coworker_transition(&st, role, best_a, &d_pert);
        let r_val = (r_raw + 0.20 * emp_bias).clamp(-0.95, 0.95);
        let mut target_pi = [0.02_f32 / ((CW_ACTIONS - 1) as f32); CW_ACTIONS];
        target_pi[best_a] = 0.98;
        let mut target_msg = [0.0_f32; CW_MSG_DIM];
        for m in 0..CW_MSG_DIM {
            target_msg[m] = if m < 8 {
                (d_pert[m] * 2.0 - 1.0).clamp(-0.95, 0.95)
            } else {
                ball8[m - 8].clamp(-0.95, 0.95)
            };
        }
        let w = 1.0 + 0.8 * prof.drift;
        samples.push(TrainSample32 {
            state: st,
            target_pi,
            target_v: r_val,
            target_msg,
            weight: w,
        });
    }
    samples
}

fn evaluate_coworker_arena(
    active: &CoWorker32,
    backend: &CoWorker32,
    eval_samples: &[TrainSample32],
) -> (f32, f32, f32, bool) {
    let lw = active.cw_eval_loss(eval_samples);
    let lc = backend.cw_eval_loss(eval_samples);
    let mut wins = 0usize;
    let n = eval_samples.len().max(1);
    let mut u_w = 0.0_f64;
    let mut u_c = 0.0_f64;
    for s in eval_samples {
        let ow = active.cw_infer_o1(&s.state);
        let oc = backend.cw_infer_o1(&s.state);
        let uw = s.target_pi[ow.top_action] - 0.25 * (ow.value - s.target_v).abs();
        let uc = s.target_pi[oc.top_action] - 0.25 * (oc.value - s.target_v).abs();
        u_w += uw as f64;
        u_c += uc as f64;
        if uc > uw + 1e-4 || ((uc - uw).abs() <= 1e-4 && lc < lw) {
            wins += 1;
        }
    }
    let win_rate = (wins as f32) / (n as f32);
    let du = ((u_c - u_w) / (n as f64)) as f32;
    let beneficial = (win_rate >= 0.54 && lc <= lw * 1.01) || (lc < lw * 0.992 && du >= -0.005);
    (lw, lc, win_rate, beneficial)
}

fn run_puct_lookahead_lhl(
    cw: &CoWorker32,
    root: &[f32; CW_STATE_DIM],
    demand: &[f32; 8],
    sims: usize,
    stream: &mut DeepEntropyStream,
) -> (usize, f32, f32) {
    let out = cw.cw_infer_o1(root);
    let priors = cw_mix_dirichlet_priors(&out.pi, 0.20, stream);
    let mut n_vis = [0u32; CW_ACTIONS];
    let mut w_sum = [0.0_f32; CW_ACTIONS];
    let mut q_vals = [0.0_f32; CW_ACTIONS];
    let mut leaf_v = [0.0_f32; CW_ACTIONS];
    let mut leaf_done = [false; CW_ACTIONS];
    let total_sims = sims.max(4);
    for sim_i in 0..total_sims {
        let sq = ((sim_i + 1) as f32).sqrt();
        let mut best_a = 0usize;
        let mut best_ucb = f32::NEG_INFINITY;
        for a in 0..CW_ACTIONS {
            let ucb = q_vals[a] + 1.35 * priors[a] * sq / (1.0 + (n_vis[a] as f32));
            if ucb > best_ucb {
                best_ucb = ucb;
                best_a = a;
            }
        }
        let v = if leaf_done[best_a] {
            leaf_v[best_a]
        } else {
            let (ns, r) = simulate_coworker_transition(root, cw.role, best_a, demand);
            let lo = cw.cw_infer_o1(&ns);
            let mut est = (0.62 * r + 0.38 * lo.value).clamp(-1.0, 1.0);
            if total_sims >= 20 {
                let (ns2, r2) = simulate_coworker_transition(&ns, cw.role, lo.top_action, demand);
                let lo2 = cw.cw_infer_o1(&ns2);
                let est2 = (0.42 * r + 0.30 * r2 + 0.28 * lo2.value).clamp(-1.0, 1.0);
                est = 0.65 * est + 0.35 * est2;
            }
            leaf_v[best_a] = est;
            leaf_done[best_a] = true;
            est
        };
        n_vis[best_a] += 1;
        w_sum[best_a] += v;
        q_vals[best_a] = w_sum[best_a] / (n_vis[best_a] as f32);
    }
    let mut best_a = 0usize;
    let mut max_n = 0u32;
    for a in 0..CW_ACTIONS {
        if n_vis[a] > max_n || (n_vis[a] == max_n && q_vals[a] > q_vals[best_a]) {
            max_n = n_vis[a];
            best_a = a;
        }
    }
    let conf = (n_vis[best_a] as f32) / (total_sims as f32);
    (best_a, conf.clamp(0.0, 1.0), q_vals[best_a])
}

#[allow(dead_code)]
fn run_puct_lookahead(
    cw: &CoWorker32,
    root: &[f32; CW_STATE_DIM],
    demand: &[f32; 8],
    sims: usize,
) -> (usize, f32, f32) {
    let out = cw.cw_infer_o1(root);
    let priors = out.pi;
    let mut n_vis = [0u32; CW_ACTIONS];
    let mut w_sum = [0.0_f32; CW_ACTIONS];
    let mut q_vals = [0.0_f32; CW_ACTIONS];
    let mut leaf_v = [0.0_f32; CW_ACTIONS];
    let mut leaf_done = [false; CW_ACTIONS];
    let total_sims = sims.max(4);
    for sim_i in 0..total_sims {
        let sq = ((sim_i + 1) as f32).sqrt();
        let mut best_a = 0usize;
        let mut best_ucb = f32::NEG_INFINITY;
        for a in 0..CW_ACTIONS {
            let ucb = q_vals[a] + 1.35 * priors[a] * sq / (1.0 + (n_vis[a] as f32));
            if ucb > best_ucb {
                best_ucb = ucb;
                best_a = a;
            }
        }
        let v = if leaf_done[best_a] {
            leaf_v[best_a]
        } else {
            let (ns, r) = simulate_coworker_transition(root, cw.role, best_a, demand);
            let lo = cw.cw_infer_o1(&ns);
            let mut est = (0.62 * r + 0.38 * lo.value).clamp(-1.0, 1.0);
            if total_sims >= 20 {
                let (ns2, r2) = simulate_coworker_transition(&ns, cw.role, lo.top_action, demand);
                let lo2 = cw.cw_infer_o1(&ns2);
                let est2 = (0.42 * r + 0.30 * r2 + 0.28 * lo2.value).clamp(-1.0, 1.0);
                est = 0.65 * est + 0.35 * est2;
            }
            leaf_v[best_a] = est;
            leaf_done[best_a] = true;
            est
        };
        n_vis[best_a] += 1;
        w_sum[best_a] += v;
        q_vals[best_a] = w_sum[best_a] / (n_vis[best_a] as f32);
    }
    let mut best_a = 0usize;
    let mut max_n = 0u32;
    for a in 0..CW_ACTIONS {
        if n_vis[a] > max_n || (n_vis[a] == max_n && q_vals[a] > q_vals[best_a]) {
            max_n = n_vis[a];
            best_a = a;
        }
    }
    let conf = (n_vis[best_a] as f32) / (total_sims as f32);
    (best_a, conf.clamp(0.0, 1.0), q_vals[best_a])
}

#[derive(Clone)]
struct CoWorkerStore {
    cycles_total: u64,
    ema_demand: [f32; 8],
    active: Vec<CoWorker32>,
    backend: Vec<CoWorker32>,
}

impl CoWorkerStore {
    fn create_fresh() -> Self {
        let active = CoWorkerRole::ALL
            .iter()
            .map(|&r| CoWorker32::init_seeded(r, false, 1))
            .collect();
        let backend = CoWorkerRole::ALL
            .iter()
            .map(|&r| CoWorker32::init_seeded(r, true, 1))
            .collect();
        Self {
            cycles_total: 0,
            ema_demand: [0.25; 8],
            active,
            backend,
        }
    }
}

fn serialize_coworker(cw: &CoWorker32, out: &mut Vec<u8>) {
    put_u64(out, cw.seed);
    put_u64(out, cw.evolution_gen);
    put_u64(out, cw.train_steps);
    put_f32(out, cw.last_loss);
    put_f32(out, cw.plasticity);
    put_f32(out, cw.glicko_rating);
    put_f32(out, cw.glicko_rd);
    put_u64(out, cw.arena_wins);
    put_u64(out, cw.arena_games);
    for h in 0..CW_HEADS {
        push_quantized_f32_i8(out, &cw.router_u[h]);
        push_quantized_f32_i8(out, &cw.router_v[h]);
    }
    push_quantized_f32_i8(out, &cw.w_gate);
    push_quantized_f32_i8(out, &cw.w_val);
    push_quantized_f32_i8(out, &cw.b_trunk);
    push_quantized_f32_i8(out, &cw.w_pi);
    push_quantized_f32_i8(out, &cw.b_pi);
    push_quantized_f32_i8(out, &cw.w_v);
    put_f32(out, cw.b_v);
    push_quantized_f32_i8(out, &cw.w_msg);
    push_quantized_f32_i8(out, &cw.anchor_w_gate);
    push_quantized_f32_i8(out, &cw.anchor_w_val);
    push_quantized_f32_i8(out, &cw.anchor_w_pi);
    push_quantized_f32_i8(out, &cw.anchor_w_v);
    push_quantized_f32_i8(out, &cw.rec_state);

    let keys = rank_slots_by_fisher(&cw.modified_slots, &cw.slot_fisher, MAX_PERSISTED_SLOTS_PER_CW);
    put_u32(out, keys.len() as u32);
    let mut slot_buf = [0.0_f32; CW_SLOT_DIM];
    for k in keys {
        let head = ((k >> 12) & 0xF) as usize;
        let slot = (k & 0xFFF) as usize;
        put_u32(out, k);
        put_f32(out, cw.slot_fisher.get(&k).copied().unwrap_or(0.25));
        cw.cw_read_slot_slice(head, slot, &mut slot_buf);
        push_quantized_f32_i8(out, &slot_buf);
    }
}

fn deserialize_coworker(role: CoWorkerRole, is_backend: bool, r: &mut NeuralBinCursor<'_>, ver: u32) -> Option<CoWorker32> {
    let mut cw = CoWorker32::init_seeded(role, is_backend, 1);
    cw.seed = r.read_u64()?;
    cw.evolution_gen = r.read_u64()?;
    cw.train_steps = r.read_u64()?;
    cw.last_loss = r.read_f32()?;
    cw.plasticity = r.read_f32()?;
    cw.glicko_rating = r.read_f32()?;
    cw.glicko_rd = r.read_f32()?;
    cw.arena_wins = r.read_u64()?;
    cw.arena_games = r.read_u64()?;
    let q_trunk = ver >= 3;
    if q_trunk {
        for h in 0..CW_HEADS {
            if !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.router_u[h], true)
                || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.router_v[h], true)
            {
                return None;
            }
        }
    } else {
        for h in 0..CW_HEADS {
            for j in 0..CW_STATE_DIM {
                cw.router_u[h][j] = r.read_f32()?;
                cw.router_v[h][j] = r.read_f32()?;
            }
        }
    }
    if !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.w_gate, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.w_val, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.b_trunk, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.w_pi, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.b_pi, q_trunk)
        || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.w_v, q_trunk)
    {
        return None;
    }
    cw.b_v = r.read_f32()?;
    if !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.w_msg, q_trunk) {
        return None;
    }
    if ver >= 4 {
        if !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.anchor_w_gate, true)
            || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.anchor_w_val, true)
            || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.anchor_w_pi, true)
            || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.anchor_w_v, true)
            || !read_f32_slice_compat(r.data, &mut r.pos, &mut cw.rec_state, true)
        {
            return None;
        }
    } else {
        cw.anchor_w_gate.copy_from_slice(&cw.w_gate);
        cw.anchor_w_val.copy_from_slice(&cw.w_val);
        cw.anchor_w_pi.copy_from_slice(&cw.w_pi);
        cw.anchor_w_v = cw.w_v;
    }
    let n_slots = r.read_u32()? as usize;
    for _ in 0..n_slots.min(MAX_PERSISTED_SLOTS_PER_CW * 2) {
        let key = r.read_u32()?;
        let fisher_val = if ver >= 4 { r.read_f32()? } else { 0.25 };
        let head = ((key >> 12) & 0xF) as usize;
        let slot = (key & 0xFFF) as usize;
        let mut vals = [0.0_f32; CW_SLOT_DIM];
        if ver >= 2 {
            if !read_quantized_f32_i8(r.data, &mut r.pos, &mut vals) {
                return None;
            }
        } else {
            for v in &mut vals {
                *v = r.read_f32()?;
            }
        }
        if head < CW_HEADS && slot < CW_SLOTS_PER_HEAD {
            cw.modified_slots.insert(key);
            cw.slot_fisher.insert(key, fisher_val);
            let page = cw.cw_ensure_page(head, slot);
            let p_off = (slot % CW_SLOTS_PER_PAGE) * CW_SLOT_DIM;
            page[p_off..p_off + CW_SLOT_DIM].copy_from_slice(&vals);
        }
    }
    Some(cw)
}

fn slice_rms(v: &[f32]) -> f32 {
    let sq: f32 = v.iter().map(|&x| x * x).sum();
    (sq / (v.len().max(1) as f32)).sqrt()
}

fn load_store(ws: &Path) -> CoWorkerStore {
    let path = ws.join(COWORKERS_BIN_FILE);
    let Ok((raw, _used_bak)) = read_compressed_bin_durable(&path, CW_MAGIC, 16 * 1024 * 1024) else {
        return CoWorkerStore::create_fresh();
    };
    if raw.len() < 16 || &raw[..8] != CW_MAGIC {
        return CoWorkerStore::create_fresh();
    }
    let mut r = NeuralBinCursor::new(&raw[8..]);
    let ver = match r.read_u32() {
        Some(v) if v == 1 || v == 2 || v == 3 || v == CW_FORMAT_VER => v,
        _ => return CoWorkerStore::create_fresh(),
    };
    let Some(cycles_total) = r.read_u64() else {
        return CoWorkerStore::create_fresh();
    };
    let mut ema_demand = [0.25_f32; 8];
    for x in &mut ema_demand {
        let Some(v) = r.read_f32() else {
            return CoWorkerStore::create_fresh();
        };
        *x = v;
    }
    let mut active = Vec::with_capacity(2);
    let mut backend = Vec::with_capacity(2);
    for &role in &CoWorkerRole::ALL {
        let (Some(mut a), Some(mut b)) = (
            deserialize_coworker(role, false, &mut r, ver),
            deserialize_coworker(role, true, &mut r, ver),
        ) else {
            return CoWorkerStore::create_fresh();
        };
        for cw in [&mut a, &mut b] {
            if cw.glicko_rating > 4500.0 {
                cw.glicko_rating = 2400.0 + (cw.evolution_gen as f32).ln_1p() * 48.0;
                cw.glicko_rd = if cw.is_backend { 95.0 } else { 85.0 };
            }
            if slice_rms(&cw.w_gate) < 0.05 || slice_rms(&cw.w_val) < 0.05 {
                for (i, w) in cw.w_gate.iter_mut().enumerate() {
                    *w = hash_f32(cw.seed ^ 0x3333, i as u64, 0.85);
                }
                for (i, w) in cw.w_val.iter_mut().enumerate() {
                    *w = hash_f32(cw.seed ^ 0x4444, i as u64, 0.85);
                }
            }
            if slice_rms(&cw.w_pi) < 0.02 {
                for (i, w) in cw.w_pi.iter_mut().enumerate() {
                    *w = hash_f32(cw.seed ^ 0x5555, i as u64, 0.24);
                }
            }
            if slice_rms(&cw.w_v) < 0.02 {
                for (i, w) in cw.w_v.iter_mut().enumerate() {
                    *w = hash_f32(cw.seed ^ 0x6666, i as u64, 0.24);
                }
            }
            if slice_rms(&cw.w_msg) < 0.05 {
                for (i, w) in cw.w_msg.iter_mut().enumerate() {
                    *w = hash_f32(cw.seed ^ 0x7777, i as u64, 0.24);
                }
            }
        }
        active.push(a);
        backend.push(b);
    }
    CoWorkerStore {
        cycles_total,
        ema_demand,
        active,
        backend,
    }
}

fn save_store(ws: &Path, st: &CoWorkerStore) -> Result<(), String> {
    let mut buf = Vec::with_capacity(262_144);
    buf.extend_from_slice(CW_MAGIC);
    put_u32(&mut buf, CW_FORMAT_VER);
    put_u64(&mut buf, st.cycles_total);
    for &x in &st.ema_demand {
        put_f32(&mut buf, x);
    }
    for i in 0..2 {
        serialize_coworker(&st.active[i], &mut buf);
        serialize_coworker(&st.backend[i], &mut buf);
    }
    write_compressed_bin_durable(&ws.join(COWORKERS_BIN_FILE), &buf)
}

pub fn format_coworkers_compact(rep: &CoWorkerCycleReport) -> String {
    format!(
        "cw=2+2x32MiB(128.0MiB)|cycles={}|regime={}|drift={:.3}|plast={:.2}|glicko={:.1}|gens={}|infer_o1={:.1}us|train={:.0}sps|trit=0x{:08x}|evolved={}",
        rep.cycles_total,
        rep.demand_regime,
        rep.demand_drift,
        rep.adaptive_plasticity,
        rep.avg_glicko,
        rep.sum_active_gens,
        rep.infer_o1_us,
        rep.train_samples_per_sec,
        rep.consensus_trit.0,
        rep.evolved_roles.len()
    )
}

fn write_coworkers_report(ws: &Path, rep: &CoWorkerCycleReport) -> Result<(), String> {
    let mut lines = Vec::new();
    lines.push("# sc_top_runs_deep_calc 32-Bit-ish Hyper-Focal Neural Co-Workers Report".to_string());
    lines.push(format!(
        "DCCW1|{}|trit64={}",
        format_coworkers_compact(rep),
        format_trit64_hex(rep.consensus_trit64)
    ));
    lines.push(format!(
        "DEMAND|regime={}|drift={:.3}|plasticity={:.2}|lorentz8d_y0={:.4}|cap_gain={:.4}x",
        rep.demand_regime,
        rep.demand_drift,
        rep.adaptive_plasticity,
        rep.lorentz_y0,
        rep.lorentz_cap_gain
    ));
    for rr in &rep.role_reports {
        lines.push(format!(
            "PAIR|role={}|active={}|gen={}|stage={}|glicko={:.1}|rd={:.1}|w_loss={:.4}|backend={}|steps={}|b_loss={:.4}|plast={:.2}|win={:.2}|distilled={}|tau={:.2}|slots={}",
            rr.role.cw_domain_label(),
            rr.role.active_name(),
            rr.active_gen,
            rr.active_stage,
            rr.active_rating,
            rr.active_rd,
            rr.active_loss,
            rr.role.backend_name(),
            rr.backend_steps,
            rr.backend_loss,
            rr.backend_plasticity,
            rr.arena_win_rate,
            rr.distilled,
            rr.polyak_tau,
            rr.modified_slots
        ));
    }
    for d in &rep.directives {
        lines.push(format!(
            "DIR|role={}|stage={}|action={}|conf={:.3}|val={:.3}|sub={}|dsl={}",
            d.role.active_name(),
            d.stage_label,
            d.action_name,
            d.confidence,
            d.expected_value,
            d.subsystem,
            sanitize_slash(&d.recommended_dsl)
        ));
    }
    write_atomic_str(&ws.join(COWORKERS_REPORT_FILE), &(lines.join("\n") + "\n"))
}

pub fn read_coworkers_summary(ws: &Path) -> CoWorkerSummary {
    let Ok(txt) = fs::read_to_string(ws.join(COWORKERS_REPORT_FILE)) else {
        return CoWorkerSummary::default();
    };
    let mut sum = CoWorkerSummary {
        exists: true,
        ..CoWorkerSummary::default()
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("DCCW1|") {
            sum.compact_line = rest.to_string();
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "cycles" => sum.cycles_total = v.parse().unwrap_or(0),
                        "regime" => sum.demand_regime = v.to_string(),
                        "drift" => sum.demand_drift = v.parse().unwrap_or(0.0),
                        "plast" => sum.adaptive_plasticity = v.parse().unwrap_or(1.0),
                        "glicko" => sum.avg_glicko = v.parse().unwrap_or(1500.0),
                        "gens" => sum.sum_active_gens = v.parse().unwrap_or(0),
                        "infer_o1" => sum.infer_o1_us = v.trim_end_matches("us").parse().unwrap_or(0.0),
                        "train" => sum.train_sps = v.trim_end_matches("sps").parse().unwrap_or(0.0),
                        "trit" => sum.consensus_trit_hex = v.to_string(),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("DIR|") {
            let mut role = String::new();
            let mut action = String::new();
            let mut conf = 0.0_f32;
            let mut val = 0.0_f32;
            let mut dsl = String::new();
            let mut stage = String::new();
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "role" => role = v.to_string(),
                        "stage" => stage = v.to_string(),
                        "action" => action = v.to_string(),
                        "conf" => conf = v.parse().unwrap_or(0.0),
                        "val" => val = v.parse().unwrap_or(0.0),
                        "dsl" => dsl = v.to_string(),
                        _ => {}
                    }
                }
            }
            sum.directives.push((role, action, conf, val, dsl, sum.avg_glicko, stage));
        }
    }
    sum
}

pub fn run_coworkers_cycle(
    ws: &Path,
    pool: &ParallelPool,
    cycle_id: u64,
) -> Result<CoWorkerCycleReport, String> {
    let t0 = Instant::now();
    let mut store = load_store(ws);
    let mut cw_stream = DeepEntropyStream::from_hw_lhl("coworkers_32b");
    let (prof, fb) = build_demand_profile(ws, &store.ema_demand);
    store.cycles_total += 1;

    let mut role_reports = Vec::with_capacity(2);
    let mut evolved_roles = Vec::new();
    let mut train_sps_sum = 0.0_f64;

    for idx in 0..2 {
        let role = CoWorkerRole::role_by_id(idx);
        let seed_turn = now_secs() ^ (store.cycles_total << 8) ^ (idx as u64);
        let role_sub = match role {
            CoWorkerRole::ArchitectSolver => "arch",
            CoWorkerRole::HyperFocalEngine => "engine",
        };
        let emp_bias = fb.reward_bias_for(role_sub);
        let train_samples = build_demand_samples(role, &prof, 96, seed_turn, emp_bias);
        let eval_samples = build_demand_samples(role, &prof, 32, seed_turn ^ 0x55AA, emp_bias);
        let anchor_samples = build_demand_samples(role, &prof, 16, 0xC032_A1C0 ^ (idx as u64), 0.0);

        store.backend[idx].plasticity = prof.adaptive_plasticity;
        let lr = (0.042 * (1.0 + 0.65 * prof.drift)).clamp(0.035, 0.14);
        let (_, b_loss, sps) = store.backend[idx].cw_train_parallel(&train_samples, pool, lr, 0.002);
        train_sps_sum += sps * 0.5;

        let (w_loss, eval_b_loss, win_rate, beneficial) =
            evaluate_coworker_arena(&store.active[idx], &store.backend[idx], &eval_samples);
        store.backend[idx].arena_games += eval_samples.len() as u64;
        if beneficial {
            store.backend[idx].arena_wins += 1;
        }

        let polyak_tau = (0.18 + 0.16 * prof.drift).clamp(0.18, 0.48);
        let mut active_cand = store.active[idx].clone();
        let (grid_ok, grid_tau, _) =
            active_cand.distill_verified_grid_cw(&store.backend[idx], &eval_samples, &anchor_samples);
        let eff_tau = if grid_ok { grid_tau } else { polyak_tau };
        let distilled = if beneficial || grid_ok {
            if !grid_ok {
                active_cand.distill_from_backend(&store.backend[idx], polyak_tau);
            }
            let a_rd = active_cand.glicko_rd;
            let a_rt = active_cand.glicko_rating;
            let mut b_rt = store.backend[idx].glicko_rating;
            let mut b_rd = store.backend[idx].glicko_rd;
            update_glicko_uncapped(&mut b_rt, &mut b_rd, a_rt, a_rd, win_rate, prof.drift);
            let mut new_a_rt = a_rt;
            let mut new_a_rd = a_rd;
            let bench_opp = (1500.0 + 950.0 * (1.0 - eval_b_loss.min(2.0) * 0.5) + 250.0 * prof.drift).clamp(1500.0, 2900.0);
            update_glicko_uncapped(&mut new_a_rt, &mut new_a_rd, bench_opp, 90.0, win_rate.clamp(0.45, 0.92), prof.drift);
            active_cand.glicko_rating = new_a_rt;
            active_cand.glicko_rd = new_a_rd;
            store.active[idx] = active_cand;
            store.backend[idx].glicko_rating = b_rt;
            store.backend[idx].glicko_rd = b_rd;
            evolved_roles.push(role);
            true
        } else {
            if store.backend[idx].arena_games >= 32 {
                cw_rademacher_spsa_escape(&mut cw_stream, &mut store.backend[idx].rec_state, 0.03);
            }
            false
        };
        rwkv7_baltrit_state_step(&mut store.active[idx].rec_state, &prof.base_state, 0.25);

        let gen = store.active[idx].evolution_gen;
        let glicko = store.active[idx].glicko_rating;
        role_reports.push(CoWorkerRoleReport {
            role,
            active_gen: gen,
            active_rating: glicko,
            active_rd: store.active[idx].glicko_rd,
            active_stage: evolution_stage_label(gen, glicko).to_string(),
            active_loss: if distilled { eval_b_loss } else { w_loss },
            backend_steps: store.backend[idx].train_steps,
            backend_loss: b_loss,
            backend_plasticity: store.backend[idx].plasticity,
            arena_win_rate: win_rate,
            distilled,
            polyak_tau: if distilled { eff_tau } else { 0.0 },
            modified_slots: store.active[idx].modified_slots.len(),
        });
    }

    // Bidirectional 64-trit active handshake + cross-tier consensus + adaptive looped/PUCT lookahead
    let t_inf0 = Instant::now();
    let o0_init = store.active[0].cw_infer_o1(&prof.base_state);
    let o1_init = store.active[1].cw_infer_o1(&prof.base_state);
    let local_pair = BalTrit64::majority3(o0_init.trit64_msg, o1_init.trit64_msg, fb.context_trit64);
    let (consensus_trit64, conflict_bits) =
        fuse_cross_tier_consensus(local_pair, fb.peer_brains_trit64, fb.context_trit64);
    let consensus_trit = Trit16U32::from_pos_neg(
        (consensus_trit64.pos & 0xFFFF) as u16,
        (consensus_trit64.neg & 0xFFFF) as u16,
    );
    let mut coop_state0 = prof.base_state;
    let mut coop_state1 = prof.base_state;
    for i in 0..CW_MSG_DIM {
        let c_msg = consensus_trit64.get(i) as f32;
        let c_pol = consensus_trit64.get(16 + i) as f32;
        coop_state0[32 + i] = (0.70 * prof.base_state[32 + i] + 0.30 * c_pol).clamp(-1.0, 1.0);
        coop_state0[48 + i] = (0.72 * prof.base_state[48 + i] + 0.28 * o1_init.msg[i]).clamp(-1.0, 1.0);
        coop_state1[32 + i] = (0.70 * prof.base_state[32 + i] + 0.30 * c_pol).clamp(-1.0, 1.0);
        coop_state1[48 + i] = (0.62 * prof.base_state[48 + i] + 0.24 * c_msg + 0.14 * o0_init.msg[i]).clamp(-1.0, 1.0);
    }
    let _ = cw_possm_orthogonalize_pair(&mut coop_state0, &mut coop_state1, conflict_bits);
    let loop_depth = if conflict_bits >= 8 || prof.drift > 0.25 { 3 } else { 1 };
    let _o0_ref = store.active[0].cw_infer_looped_o1(&coop_state0, loop_depth);
    let _o1_ref = store.active[1].cw_infer_looped_o1(&coop_state1, loop_depth);
    let puct_sims = if conflict_bits >= 8 { 24 } else { 12 };
    let (a0, c0, v0) = run_puct_lookahead_lhl(&store.active[0], &coop_state0, &prof.current, puct_sims, &mut cw_stream);
    let (a1, c1, v1) = run_puct_lookahead_lhl(&store.active[1], &coop_state1, &prof.current, puct_sims, &mut cw_stream);
    let infer_o1_us = t_inf0.elapsed().as_secs_f64() * 1_000_000.0;

    let directives = vec![
        CoWorkerDirective {
            role: CoWorkerRole::ArchitectSolver,
            action_idx: a0,
            action_name: CoWorkerRole::ArchitectSolver.cw_action_label(a0).to_string(),
            confidence: c0,
            expected_value: v0,
            recommended_dsl: CoWorkerRole::ArchitectSolver.cw_action_dsl(a0).to_string(),
            subsystem: CoWorkerRole::ArchitectSolver.action_sub(a0).to_string(),
            stage_label: evolution_stage_label(
                store.active[0].evolution_gen,
                store.active[0].glicko_rating,
            )
            .to_string(),
        },
        CoWorkerDirective {
            role: CoWorkerRole::HyperFocalEngine,
            action_idx: a1,
            action_name: CoWorkerRole::HyperFocalEngine.cw_action_label(a1).to_string(),
            confidence: c1,
            expected_value: v1,
            recommended_dsl: CoWorkerRole::HyperFocalEngine.cw_action_dsl(a1).to_string(),
            subsystem: CoWorkerRole::HyperFocalEngine.action_sub(a1).to_string(),
            stage_label: evolution_stage_label(
                store.active[1].evolution_gen,
                store.active[1].glicko_rating,
            )
            .to_string(),
        },
    ];

    let alpha_ema = (0.25 + 0.20 * prof.drift).clamp(0.25, 0.55);
    for i in 0..8 {
        store.ema_demand[i] = (1.0 - alpha_ema) * store.ema_demand[i] + alpha_ema * prof.current[i];
    }
    save_store(ws, &store)?;

    let sum_active_gens = store.active.iter().map(|c| c.evolution_gen).sum();
    let avg_glicko = store.active.iter().map(|c| c.glicko_rating).sum::<f32>() * 0.5;
    let rep = CoWorkerCycleReport {
        cycle_id,
        cycles_total: store.cycles_total,
        demand_regime: prof.dominant_regime,
        demand_drift: prof.drift,
        adaptive_plasticity: prof.adaptive_plasticity,
        lorentz_y0: prof.lorentz_y0,
        lorentz_cap_gain: prof.lorentz_cap_gain,
        avg_glicko,
        sum_active_gens,
        evolved_roles,
        role_reports,
        directives,
        consensus_trit,
        consensus_trit64,
        infer_o1_us,
        train_samples_per_sec: train_sps_sum,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };

    write_coworkers_report(ws, &rep)?;
    if let Some(top) = rep.directives.iter().max_by(|a, b| {
        a.confidence
            .partial_cmp(&b.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    }) {
        if top.confidence >= 0.50 {
            let note = format!(
                "{}|regime={}|glicko={:.0}|{}({})",
                top.role.active_name(),
                rep.demand_regime,
                rep.avg_glicko,
                top.action_name,
                top.stage_label
            );
            let _ = enqueue_pipe_request(ws, "coworker_32b", &top.subsystem, &top.recommended_dsl, 2.35, &note);
        }
    }
    if !rep.evolved_roles.is_empty() {
        let _ = append_progress_log_entry(ws, "coworker_32b", "CW32_EVOLVED", &format_coworkers_compact(&rep));
    }
    Ok(rep)
}

pub fn benchmark_coworkers_32bit(pool: &ParallelPool) -> CoWorkerBenchReport {
    let mut cw = CoWorker32::init_seeded(CoWorkerRole::HyperFocalEngine, true, 77);
    let mut probe = [0.0_f32; CW_STATE_DIM];
    let calm_d = [0.22_f32; 8];
    let (_, lorentz_y0_calm, cap_gain_8d) = hf_lorentz_bridge_8d_f32(&calm_d, 1.25);
    let _ = lorentz_y0_calm;
    probe[..8].copy_from_slice(&calm_d);
    let g = hf_glome_lift([0.22, 0.22, 0.22], [0.5, 0.5, 0.5], 1.25);
    for i in 16..CW_STATE_DIM {
        probe[i] = g[i % 4];
    }

    let t_sp0 = Instant::now();
    let out_sparse = cw.cw_infer_o1(&probe);
    let sparse_infer_us = t_sp0.elapsed().as_secs_f64() * 1_000_000.0;

    cw.materialize_full_bank();
    let mat_bytes = cw.allocated_bank_bytes();
    let t_full0 = Instant::now();
    let out_full = cw.cw_infer_o1(&probe);
    let full32mb_infer_us = t_full0.elapsed().as_secs_f64() * 1_000_000.0;

    let mut parity_max_diff = (out_sparse.value - out_full.value).abs();
    for a in 0..CW_ACTIONS {
        parity_max_diff = parity_max_diff.max((out_sparse.pi[a] - out_full.pi[a]).abs());
    }

    let prof_calm = DemandProfile {
        current: calm_d,
        drift: 0.02,
        adaptive_plasticity: (1.0 + 3.2 * 0.02_f32).clamp(1.0, 3.5),
        dominant_regime: "BALANCED".into(),
        lorentz_y0: 1.05,
        lorentz_cap_gain: cap_gain_8d,
        ws_fp: "bench".into(),
        base_state: probe,
    };
    let shifted_d = [0.92, 0.88, 0.15, 0.94, 0.35, 0.80, 0.70, 0.72];
    let mut sum_abs = 0.0_f32;
    let mut max_abs = 0.0_f32;
    for i in 0..8 {
        let diff = (shifted_d[i] - calm_d[i]).abs();
        sum_abs += diff;
        max_abs = max_abs.max(diff);
    }
    let shift_drift = sum_abs / 8.0 + 0.65 * max_abs;
    let shifted_plasticity = (1.0 + 3.2 * shift_drift).clamp(1.0, 3.5);
    let samples = build_demand_samples(CoWorkerRole::HyperFocalEngine, &prof_calm, 96, 991, 0.0);
    let (loss_before, loss_after, train_samples_per_sec) =
        cw.cw_train_parallel(&samples, pool, 0.06, 0.002);
    let shadow = cw.build_ternary_trunk_shadow();
    let probe_e: [f32; CW_SLOT_DIM] = std::array::from_fn(|i| ((i as f32) * 0.09).cos());
    let (w158_parity_exact, gpu_active) = shadow.verify_w158_exact_parity(&probe_e);

    CoWorkerBenchReport {
        bank_bytes_per_worker: CW_BANK_BYTES,
        total_4worker_mb: ((CW_BANK_BYTES * 4) as f64) / (1024.0 * 1024.0),
        materialized_bytes: mat_bytes,
        sparse_infer_us,
        full32mb_infer_us,
        parity_max_diff,
        train_samples_per_sec,
        loss_before,
        loss_after,
        baseline_plasticity: prof_calm.adaptive_plasticity,
        shifted_plasticity,
        shift_plasticity_ratio: shifted_plasticity / prof_calm.adaptive_plasticity.max(1e-6),
        lorentz_cap_gain_8d: cap_gain_8d,
        w158_tl3_bytes: shadow.tl3.bytes(),
        w158_parity_exact,
        gpu_active,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        benchmark_coworkers_32bit, load_store, save_store, CoWorker32, CoWorkerRole,
        CoWorkerStore, CW_SLOT_DIM, CW_STATE_DIM,
    };
    use stackc_lm::deep_neural_core::ties_distill_slice;
    use stackc::ecstatica_engine::ParallelPool;

    #[test]
    fn baltrit64_ties_distillation_damps_conflicting_lanes_only() {
        let mut dst = [0.40_f32; CW_SLOT_DIM];
        let mut teacher = [0.60_f32; CW_SLOT_DIM];
        // Lanes 0..16 flip opposite polarity (-0.80), while 16..64 reinforce +0.60
        for i in 0..16 {
            teacher[i] = -0.80;
        }
        ties_distill_slice(&mut dst, &teacher, 0.40, 2.5);
        // Conflicting lane moved only 0.25*0.40 = 0.10 toward -0.80 -> 0.28 (stays positive!)
        assert!(dst[0] > 0.20, "conflict lane should remain protected: {}", dst[0]);
        // Aligned lanes boosted toward 0.60 cleanly
        assert!(dst[20] > 0.47, "aligned lane should advance cleanly: {}", dst[20]);
    }

    #[test]
    fn coworkers_bench_poly4_w158_and_v4_head7_fisher_roundtrip() {
        let pool = ParallelPool::new(Some(2));
        let rep = benchmark_coworkers_32bit(&pool);
        assert!(rep.parity_max_diff < 1e-6, "parity={}", rep.parity_max_diff);
        assert!(rep.loss_after < rep.loss_before, "{:?}", rep);
        assert!(rep.w158_parity_exact, "W1.58A8 parity failed");
        assert!(rep.w158_tl3_bytes > 0);

        let cw = CoWorker32::init_seeded(CoWorkerRole::ArchitectSolver, false, 9);
        let probe = [0.25_f32; CW_STATE_DIM];
        let looped = cw.cw_infer_looped_o1(&probe, 3);
        assert!((1..=3).contains(&looped.loops_used));

        let raw_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = if raw_root.join("games").is_dir() {
            raw_root
        } else {
            raw_root.parent().and_then(|p| p.parent()).map(|p| p.to_path_buf()).unwrap_or(raw_root)
        };
        let ws = root.join(format!("target/cw_v4_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).expect("mkdir");
        let mut store = CoWorkerStore::create_fresh();
        for s in 0..270u32 {
            store.active[0].modified_slots.insert(s);
            store.active[0].slot_fisher.insert(s, 0.01 * (s as f32));
        }
        let head7_key = (7u32 << 12) | 99;
        store.active[0].modified_slots.insert(head7_key);
        store.active[0].slot_fisher.insert(head7_key, 77.0);
        save_store(&ws, &store).expect("save v4");
        let loaded = load_store(&ws);
        assert!(loaded.active[0].modified_slots.contains(&head7_key));
        let _ = std::fs::remove_dir_all(&ws);
    }
}
