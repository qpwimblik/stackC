//! Phase 1 Stochastic Evolution & Adaptive Compute Optimizer for Deep Calc.
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Unifies four previously unwired codebase engines behind one durable state file
//! (`target/deep_lm_vault/checkpoints/evolve_opt_p1.state`, format `DCEO1|`):
//! - LHL-seeded replayable ChaCha20 streaming (`stackc::deep_entropy_stream::DeepEntropyStream`)
//! - Persistent `O(D^2)` IPOP-CMA-ES with mirrored sampling & `exact_hypervolume_3d` ranking
//! - Two-Stage Wasserstein-DRO antithetic perturbation scoring (rejects brittle spikes)
//! - Unconditionally SPD `SqrtRlsLinUcb<8>` EIG/ms compute-budget bandit + 5x5 Beta-Thompson harness

use std::path::{Path, PathBuf};

use stackc::deep_entropy_stream::{DeepEntropyStream, EntropyReceipt};
use stackc::deep_io::{now_secs, read_text_with_backup, write_durable_with_backup};
use stackc::deep_neuro_math::{
    global_opt_propose_track_candidates, hf_conformal_warp_feat, swar21_pack_objectives,
    swar21_pareto_nondominated, SqrtRlsLinUcb,
};
use stackc::hf_linalg_ext::{exact_hypervolume_3d, CmaEsOptimizer};

pub const HARNESS_BOUNDS: [(f64, f64); 6] = [
    (0.15, 0.85),
    (0.20, 0.95),
    (0.40, 1.00),
    (0.30, 0.95),
    (0.50, 1.00),
    (0.40, 0.95),
];

const MAX_PARETO_PTS: usize = 16;
const HARNESS_GRID: usize = 5;

#[inline]
pub fn norm_6d(g: &[f64; 6], ranges: &[(f64, f64); 6]) -> [f64; 6] {
    let mut u = [0.0_f64; 6];
    for i in 0..6 {
        let lo = ranges[i].0.min(ranges[i].1);
        let hi = ranges[i].0.max(ranges[i].1);
        let half = 0.5 * (hi - lo);
        u[i] = if half > 1e-12 && g[i].is_finite() {
            ((g[i] - lo) / half - 1.0).clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    u
}

#[inline]
pub fn denorm_6d(u: &[f64; 6], ranges: &[(f64, f64); 6]) -> [f64; 6] {
    let mut g = [0.0_f64; 6];
    for i in 0..6 {
        let lo = ranges[i].0.min(ranges[i].1);
        let hi = ranges[i].0.max(ranges[i].1);
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        let ui = if u[i].is_finite() { u[i].clamp(-1.0, 1.0) } else { 0.0 };
        g[i] = (mid + ui * half).clamp(lo, hi);
    }
    g
}

fn vec_to_arr6(v: &[f64]) -> [f64; 6] {
    let mut out = [0.0_f64; 6];
    for (slot, &val) in out.iter_mut().zip(v.iter()) {
        if val.is_finite() {
            *slot = val;
        }
    }
    out
}

fn prune_pareto_3d(pts: &mut Vec<[f64; 3]>) {
    pts.retain(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
    for p in pts.iter_mut() {
        p[0] = p[0].clamp(0.0, 1.0);
        p[1] = p[1].clamp(0.0, 1.0);
        p[2] = p[2].clamp(0.0, 1.0);
    }
    let mut dedup: Vec<[f64; 3]> = Vec::with_capacity(pts.len());
    for &cand in pts.iter() {
        let near = dedup.iter().any(|p| {
            (p[0] - cand[0]).abs() < 1e-4
                && (p[1] - cand[1]).abs() < 1e-4
                && (p[2] - cand[2]).abs() < 1e-4
        });
        if !near {
            dedup.push(cand);
        }
    }
    let packed: Vec<u64> = dedup
        .iter()
        .map(|p| swar21_pack_objectives(p[0], p[1], p[2]))
        .collect();
    let keep = swar21_pareto_nondominated(&packed);
    let mut front: Vec<[f64; 3]> = dedup
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| if keep[i] { Some(p) } else { None })
        .collect();
    front.sort_by(|a, b| (b[0] + b[1] + b[2]).total_cmp(&(a[0] + a[1] + a[2])));
    front.truncate(MAX_PARETO_PTS);
    *pts = front;
}

fn marginal_hv3d(front: &[[f64; 3]], base_hv: f64, cand: [f64; 3]) -> f64 {
    let mut tmp = Vec::with_capacity(front.len() + 1);
    tmp.extend_from_slice(front);
    tmp.push([
        cand[0].clamp(0.0, 1.0),
        cand[1].clamp(0.0, 1.0),
        cand[2].clamp(0.0, 1.0),
    ]);
    let hv = exact_hypervolume_3d(&tmp, [0.0, 0.0, 0.0]);
    (hv - base_hv).max(0.0)
}

// ============================================================================
// Two-Stage Wasserstein-DRO Antithetic Perturbation Scoring
// ============================================================================

#[derive(Clone, Debug)]
pub struct WassersteinDroEval {
    pub nominal_score: f64,
    pub min_pert_score: f64,
    pub cvar_score: f64,
    pub lip_sensitivity: f64,
    pub dro_score: f64,
    pub robustness_norm: f64,
    pub pert_count: usize,
}

/// Evaluates `k_pert` antithetic unit-sphere perturbations inside a Wasserstein ball of radius
/// `eps_w` (in normalized `[-1, 1]^6` space) around `genome`, returning a CVaR + Lipschitz-penalized
/// DRO score so brittle micro-benchmark spikes are rejected in favor of robust optima.
pub fn eval_wasserstein_dro_6d<F: FnMut(&[f64; 6]) -> f64>(
    genome: &[f64; 6],
    ranges: &[(f64, f64); 6],
    nominal_score: f64,
    eps_w: f64,
    k_pert: usize,
    stream: &mut DeepEntropyStream,
    mut eval_score: F,
) -> WassersteinDroEval {
    let nom = if nominal_score.is_finite() { nominal_score } else { 0.0 };
    let k = k_pert.min(8);
    let eps = eps_w.clamp(1e-4, 0.25);
    let u0 = norm_6d(genome, ranges);
    let mut scores = Vec::with_capacity(k + 1);
    scores.push(nom);

    let mut done = 0usize;
    let mut min_pert = nom;
    let mut has_pert = false;
    while done < k {
        let dir = stream.next_unit_sphere_6d();
        let rad = eps * (0.55 + 0.45 * stream.next_f64_unit());
        let pair_n = if done + 2 <= k { 2 } else { 1 };
        for sign_idx in 0..pair_n {
            let sgn = if sign_idx == 0 { 1.0 } else { -1.0 };
            let mut up = u0;
            for d in 0..6 {
                up[d] = (up[d] + sgn * rad * dir[d]).clamp(-1.0, 1.0);
            }
            let gp = denorm_6d(&up, ranges);
            let sc = eval_score(&gp);
            if sc.is_finite() {
                scores.push(sc);
                if !has_pert || sc < min_pert {
                    min_pert = sc;
                    has_pert = true;
                }
            }
            done += 1;
        }
    }

    scores.sort_by(|a, b| a.total_cmp(b));
    let tail_n = scores.len().div_ceil(2);
    let cvar_score = scores.iter().take(tail_n).sum::<f64>() / (tail_n.max(1) as f64);
    let lip_drop = (nom - min_pert).max(0.0);
    let lip_sensitivity = lip_drop / eps;
    let lip_pen = (lip_drop * 0.25).min(12.0);
    let dro_score = (0.55 * nom + 0.45 * cvar_score - lip_pen).clamp(0.0, 100.0);
    let robustness_norm = (1.0 - lip_drop / 15.0).clamp(0.0, 1.0);

    WassersteinDroEval {
        nominal_score: nom,
        min_pert_score: min_pert,
        cvar_score,
        lip_sensitivity,
        dro_score,
        robustness_norm,
        pert_count: scores.len().saturating_sub(1),
    }
}

// ============================================================================
// Per-Track Persistent IPOP-CMA-ES + 3D Hypervolume Archive
// ============================================================================

#[derive(Clone, Debug)]
pub struct ProposedTrackCand {
    pub genome: [f64; 6],
    pub norm_u: [f64; 6],
    pub z: [f64; 6],
    pub origin: &'static str,
}

#[derive(Clone, Debug)]
pub struct TrackOptP1 {
    pub track_id: String,
    pub cma: CmaEsOptimizer,
    pub ipop_restarts: usize,
    pub ipop_pop_mult: usize,
    pub pareto_pts: Vec<[f64; 3]>,
    pub best_hv3d: f64,
    pub ema_eval_ms: f64,
    pub ema_gain_rate: f64,
    pub last_dro_score: f64,
    pub last_seed_hex: String,
    pub last_receipt_sha256: String,
    pub steps_recorded: usize,
}

impl TrackOptP1 {
    pub fn new(track_id: &str) -> Self {
        Self {
            track_id: track_id.to_string(),
            cma: CmaEsOptimizer::new(vec![0.0; 6], 0.35, 0xD1E5_CA1C_0001),
            ipop_restarts: 0,
            ipop_pop_mult: 1,
            pareto_pts: Vec::new(),
            best_hv3d: 0.0,
            ema_eval_ms: 12.0,
            ema_gain_rate: 0.20,
            last_dro_score: 0.0,
            last_seed_hex: String::new(),
            last_receipt_sha256: String::new(),
            steps_recorded: 0,
        }
    }

    /// Proposes `count` 6D candidates from persistent IPOP-CMA-ES (mirrored LHL sampling)
    /// plus 1 CMA-refined surrogate candidate when `count >= 2`. Returns `(candidates, restarted)`.
    pub fn propose_track_candidates(
        &mut self,
        seed_genome: &[f64; 6],
        ranges: &[(f64, f64); 6],
        step_idx: usize,
        count: usize,
        no_gain_streak: usize,
        stream: &mut DeepEntropyStream,
    ) -> (Vec<ProposedTrackCand>, bool) {
        let want = count.clamp(1, 6);
        let seed_u = norm_6d(seed_genome, ranges);
        if self.steps_recorded == 0 {
            self.cma.mean = seed_u.to_vec();
        }

        let mut restarted = false;
        if no_gain_streak >= 5 || self.cma.sigma < 0.025 || self.cma.condition_proxy() > 40.0 {
            let cur_u = vec_to_arr6(&self.cma.mean);
            let mut u_new = [0.0_f64; 6];
            for i in 0..6 {
                u_new[i] = (-0.45 * cur_u[i] + stream.next_range_f64(-0.55, 0.55)).clamp(-0.85, 0.85);
            }
            self.cma.restart_ipop(u_new.to_vec(), 0.42);
            self.ipop_restarts = self.ipop_restarts.saturating_add(1);
            self.ipop_pop_mult = (self.ipop_pop_mult % 3) + 1;
            restarted = true;
        }

        let reserve_surrogate = usize::from(want >= 2);
        let cma_n = want.saturating_sub(reserve_surrogate).max(1);
        let pop = self.cma.sample_population_stream(cma_n, true, stream);
        let mut out = Vec::with_capacity(want);
        for (u_vec, z_vec) in pop {
            let mut norm_u = vec_to_arr6(&u_vec);
            for v in &mut norm_u {
                *v = v.clamp(-1.0, 1.0);
            }
            let z = vec_to_arr6(&z_vec);
            out.push(ProposedTrackCand {
                genome: denorm_6d(&norm_u, ranges),
                norm_u,
                z,
                origin: if restarted { "ipop_cma_lhl" } else { "cma_lhl" },
            });
        }

        if reserve_surrogate == 1 {
            let surr_list = global_opt_propose_track_candidates(
                &self.track_id,
                seed_genome,
                ranges,
                &[],
                step_idx,
                32,
                2,
            );
            if let Some(sg) = surr_list.get(1).or_else(|| surr_list.first()) {
                let norm_u = norm_6d(sg, ranges);
                let inv_sig = 1.0 / self.cma.sigma.max(1e-4);
                let mut z = [0.0_f64; 6];
                for i in 0..6 {
                    let m = self.cma.mean.get(i).copied().unwrap_or(0.0);
                    z[i] = ((norm_u[i] - m) * inv_sig).clamp(-3.0, 3.0);
                }
                out.push(ProposedTrackCand {
                    genome: denorm_6d(&norm_u, ranges),
                    norm_u,
                    z,
                    origin: "surrogate_cma",
                });
            }
        }
        (out, restarted)
    }

    /// Updates CMA-ES using marginal 3D hypervolume + scalar score ranking, updates the SWAR21
    /// non-dominated Pareto front, and returns `(hv_after, hv_delta)`.
    pub fn update_track_from_batch(
        &mut self,
        evaluated: &[(ProposedTrackCand, f64, [f64; 3])],
        eval_ms: f64,
        rcpt: &EntropyReceipt,
    ) -> (f64, f64) {
        if evaluated.is_empty() {
            return (self.best_hv3d, 0.0);
        }
        let hv_before = self.best_hv3d;
        let base_hv = exact_hypervolume_3d(&self.pareto_pts, [0.0, 0.0, 0.0]);
        let mut ranked_idx: Vec<(usize, f64)> = evaluated
            .iter()
            .enumerate()
            .map(|(i, (_, sc, obj3))| {
                let mhv = marginal_hv3d(&self.pareto_pts, base_hv, *obj3);
                (i, sc + 12.0 * mhv)
            })
            .collect();
        ranked_idx.sort_by(|a, b| b.1.total_cmp(&a.1));

        let ranked_cma: Vec<(Vec<f64>, Vec<f64>)> = ranked_idx
            .iter()
            .map(|&(i, _)| (evaluated[i].0.norm_u.to_vec(), evaluated[i].0.z.to_vec()))
            .collect();
        self.cma.update(&ranked_cma);

        for (_, _, obj3) in evaluated {
            self.pareto_pts.push(*obj3);
        }
        prune_pareto_3d(&mut self.pareto_pts);
        let hv_after = exact_hypervolume_3d(&self.pareto_pts, [0.0, 0.0, 0.0]);
        let hv_delta = (hv_after - hv_before).max(0.0);
        self.best_hv3d = self.best_hv3d.max(hv_after);

        let ms = eval_ms.max(0.2);
        self.ema_eval_ms = if self.steps_recorded == 0 {
            ms
        } else {
            self.ema_eval_ms * 0.80 + ms * 0.20
        };
        let gain_hit = if hv_delta > 1e-4 { 1.0 } else { 0.0 };
        self.ema_gain_rate = self.ema_gain_rate * 0.90 + gain_hit * 0.10;
        self.steps_recorded = self.steps_recorded.saturating_add(1);
        self.last_seed_hex = rcpt.seed_hex.clone();
        self.last_receipt_sha256 = rcpt.receipt_sha256.clone();
        (hv_after, hv_delta)
    }
}

// ============================================================================
// SqrtRlsLinUcb<8> Contextual Compute-Budget Bandit (EIG / ms)
// ============================================================================

#[derive(Clone, Debug)]
pub struct TrackFeatureInput {
    pub gain_rate: f64,
    pub headroom: f64,
    pub no_gain_streak: usize,
    pub lag: f64,
    pub ema_eval_ms: f64,
    pub best_hv3d: f64,
    pub priority: u8,
    pub brain_boost: f64,
}

pub fn build_track_features(inp: &TrackFeatureInput) -> [f64; 8] {
    [
        hf_conformal_warp_feat(inp.gain_rate.clamp(0.0, 1.0), 0.12, 2.2),
        hf_conformal_warp_feat(inp.headroom.clamp(0.0, 1.0), 0.25, 1.5),
        -hf_conformal_warp_feat((inp.no_gain_streak as f64) / 8.0, 0.25, 1.8),
        hf_conformal_warp_feat(inp.lag.clamp(-1.0, 1.0), 0.0, 1.6),
        -hf_conformal_warp_feat(inp.ema_eval_ms.max(0.2).ln(), 2.8, 0.8),
        hf_conformal_warp_feat(inp.best_hv3d.clamp(0.0, 1.0), 0.35, 1.4),
        hf_conformal_warp_feat((inp.priority as f64) / 10.0, 0.75, 1.5),
        hf_conformal_warp_feat(inp.brain_boost.clamp(0.0, 0.5), 0.05, 2.0),
    ]
}

#[derive(Clone, Debug)]
pub struct TrackBanditP1 {
    pub rls: SqrtRlsLinUcb<8>,
}

impl Default for TrackBanditP1 {
    fn default() -> Self {
        Self::new()
    }
}

impl TrackBanditP1 {
    pub fn new() -> Self {
        Self {
            rls: SqrtRlsLinUcb::new(
                [0.30, 0.25, 0.25, 0.15, 0.12, 0.20, 0.10, 0.10],
                0.0,
                0.60,
                0.96,
            ),
        }
    }

    /// Returns `(eig_per_ms, mu, sigma)` combining SPD `SqrtRlsLinUcb` with LHL Thompson jitter.
    pub fn score_track_eig(
        &self,
        inp: &TrackFeatureInput,
        stream: &mut DeepEntropyStream,
    ) -> (f64, f64, f64) {
        let x = build_track_features(inp);
        let (mu, sigma, ucb) = self.rls.predict_with_ucb(&x, 0.65);
        let thompson = 0.06 * sigma * stream.next_normal_f64();
        let cost = 1.0 + 0.15 * (inp.ema_eval_ms.max(0.5) / 40.0).ln_1p();
        let eig_per_ms = (ucb + thompson) / cost.max(0.5);
        (eig_per_ms, mu, sigma)
    }

    /// Allocates evaluation candidates per step: cools saturated tracks down to 1 cheap probe,
    /// while giving fresh IPOP restarts and high-EIG tracks the full batch budget.
    pub fn allocate_candidate_budget(
        inp: &TrackFeatureInput,
        eig_per_ms: f64,
        max_candidates: usize,
        restarted: bool,
    ) -> usize {
        let cap = max_candidates.clamp(1, 6);
        if cap <= 1 {
            return 1;
        }
        if restarted {
            return cap.max(2);
        }
        if inp.no_gain_streak >= 3 && inp.gain_rate < 0.01 && eig_per_ms < 0.50 {
            return 1;
        }
        let scaled = (2.0 + (eig_per_ms.clamp(0.0, 1.2) / 1.2) * ((cap.saturating_sub(2)) as f64))
            .round() as usize;
        scaled.clamp(2, cap)
    }

    pub fn record_track_reward(
        &mut self,
        inp: &TrackFeatureInput,
        delta_score: f64,
        hv3d_delta: f64,
    ) {
        let x = build_track_features(inp);
        let reward = ((delta_score.max(0.0) / 1.5) + (hv3d_delta.max(0.0) * 10.0)).clamp(0.02, 1.0);
        self.rls.update_bierman(&x, reward);
    }
}

// ============================================================================
// Secondary Harness Persistent IPOP-CMA-ES + 5x5 Beta-Thompson Sampling
// ============================================================================

#[derive(Clone, Debug)]
pub struct HarnessOptFeedback {
    pub promoted: bool,
    pub hv3d: f64,
    pub hv3d_delta: f64,
    pub dro_robustness: f64,
    pub bin_posterior_mean: f64,
}

#[derive(Clone, Debug)]
pub struct HarnessOptP1 {
    pub cma: CmaEsOptimizer,
    pub thompson_alpha: [[f64; HARNESS_GRID]; HARNESS_GRID],
    pub thompson_beta: [[f64; HARNESS_GRID]; HARNESS_GRID],
    pub pareto_pts: Vec<[f64; 3]>,
    pub best_hv3d: f64,
    pub best_fitness: f64,
    pub ema_fitness: f64,
    pub ema_accept_rate: f64,
    pub no_promo_streak: usize,
    pub ipop_restarts: usize,
    pub last_seed_hex: String,
    pub last_receipt_sha256: String,
    pub steps_recorded: usize,
}

impl Default for HarnessOptP1 {
    fn default() -> Self {
        Self::new()
    }
}

impl HarnessOptP1 {
    pub fn new() -> Self {
        Self {
            cma: CmaEsOptimizer::new(vec![0.0; 6], 0.32, 0x4A11_EA55_0001),
            thompson_alpha: [[1.5; HARNESS_GRID]; HARNESS_GRID],
            thompson_beta: [[1.5; HARNESS_GRID]; HARNESS_GRID],
            pareto_pts: Vec::new(),
            best_hv3d: 0.0,
            best_fitness: 0.0,
            ema_fitness: 0.0,
            ema_accept_rate: 0.5,
            no_promo_streak: 0,
            ipop_restarts: 0,
            last_seed_hex: String::new(),
            last_receipt_sha256: String::new(),
            steps_recorded: 0,
        }
    }

    /// Proposes a harness 6-gene candidate using persistent IPOP-CMA-ES steered by exact
    /// 5x5 Beta-Thompson sampling over `(merge_alpha_bias, merge_sparsity_frac)`.
    pub fn propose_harness_genome(
        &mut self,
        current_best: &[f64; 6],
        stream: &mut DeepEntropyStream,
    ) -> (ProposedTrackCand, (usize, usize), bool) {
        if self.steps_recorded == 0 {
            self.cma.mean = norm_6d(current_best, &HARNESS_BOUNDS).to_vec();
        }
        let mut restarted = false;
        if self.no_promo_streak >= 8 || self.cma.sigma < 0.025 || self.cma.condition_proxy() > 40.0
        {
            let mut u_new = [0.0_f64; 6];
            for slot in &mut u_new {
                *slot = stream.next_range_f64(-0.65, 0.65);
            }
            self.cma.restart_ipop(u_new.to_vec(), 0.40);
            self.ipop_restarts = self.ipop_restarts.saturating_add(1);
            self.no_promo_streak = 0;
            restarted = true;
        }

        let pop = self.cma.sample_population_stream(2, true, stream);
        let pick_idx = stream.next_usize(pop.len());
        let (u_vec, z_vec) = pop
            .into_iter()
            .nth(pick_idx)
            .unwrap_or_else(|| (self.cma.mean.clone(), vec![0.0; 6]));
        let mut norm_u = vec_to_arr6(&u_vec);
        for v in &mut norm_u {
            *v = v.clamp(-1.0, 1.0);
        }
        let mut genome = denorm_6d(&norm_u, &HARNESS_BOUNDS);

        // Exact Beta-Thompson sampling across the 5x5 (alpha, sparsity) grid
        let mut best_bin = (2usize, 2usize);
        let mut best_draw = f64::NEG_INFINITY;
        for bi in 0..HARNESS_GRID {
            for bj in 0..HARNESS_GRID {
                let draw = stream.next_beta_f64(
                    self.thompson_alpha[bi][bj],
                    self.thompson_beta[bi][bj],
                );
                if draw > best_draw {
                    best_draw = draw;
                    best_bin = (bi, bj);
                }
            }
        }

        let (lo0, hi0) = HARNESS_BOUNDS[0];
        let (lo1, hi1) = HARNESS_BOUNDS[1];
        let t_alpha = lo0 + ((best_bin.0 as f64 + 0.5) / (HARNESS_GRID as f64)) * (hi0 - lo0);
        let t_sparsity = lo1 + ((best_bin.1 as f64 + 0.5) / (HARNESS_GRID as f64)) * (hi1 - lo1);
        genome[0] = (0.65 * genome[0] + 0.35 * t_alpha).clamp(lo0, hi0);
        genome[1] = (0.65 * genome[1] + 0.35 * t_sparsity).clamp(lo1, hi1);
        let blended_u = norm_6d(&genome, &HARNESS_BOUNDS);
        let cand = ProposedTrackCand {
            genome,
            norm_u: blended_u,
            z: vec_to_arr6(&z_vec),
            origin: if restarted {
                "harness_ipop_thompson"
            } else {
                "harness_cma_thompson"
            },
        };
        (cand, best_bin, restarted)
    }

    fn bin_mean(&self, bi: usize, bj: usize) -> f64 {
        let a = self.thompson_alpha[bi][bj].max(1e-3);
        let b = self.thompson_beta[bi][bj].max(1e-3);
        a / (a + b)
    }

    /// Updates Beta-Thompson posteriors, neighborhood DRO robustness, 3D hypervolume archive,
    /// CMA-ES distribution, and consecutive `no_promo_streak`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_harness_outcome(
        &mut self,
        cand: &ProposedTrackCand,
        bin: (usize, usize),
        acc_n: usize,
        rej_n: usize,
        raw_fitness: f64,
        obj3: [f64; 3],
        rcpt: &EntropyReceipt,
    ) -> HarnessOptFeedback {
        // Gentle non-stationary decay so shifted merge regimes re-adapt
        for bi in 0..HARNESS_GRID {
            for bj in 0..HARNESS_GRID {
                self.thompson_alpha[bi][bj] = (self.thompson_alpha[bi][bj] * 0.985).max(1.0);
                self.thompson_beta[bi][bj] = (self.thompson_beta[bi][bj] * 0.985).max(1.0);
            }
        }
        let bi = bin.0.min(HARNESS_GRID - 1);
        let bj = bin.1.min(HARNESS_GRID - 1);
        self.thompson_alpha[bi][bj] += acc_n as f64;
        self.thompson_beta[bi][bj] += rej_n as f64;

        let b_mean = self.bin_mean(bi, bj);
        let mut max_drop = 0.0_f64;
        for (di, dj) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let ni = bi as isize + di;
            let nj = bj as isize + dj;
            if ni >= 0 && ni < HARNESS_GRID as isize && nj >= 0 && nj < HARNESS_GRID as isize {
                let nm = self.bin_mean(ni as usize, nj as usize);
                max_drop = max_drop.max(b_mean - nm);
            }
        }
        let dro_robustness = (1.0 - max_drop).clamp(0.0, 1.0);
        let obj3_robust = [
            obj3[0].clamp(0.0, 1.0),
            obj3[1].clamp(0.0, 1.0),
            (0.65 * obj3[2].clamp(0.0, 1.0) + 0.35 * dro_robustness).clamp(0.0, 1.0),
        ];

        let tot = (acc_n + rej_n).max(1) as f64;
        let step_acc = (acc_n as f64) / tot;
        if self.steps_recorded == 0 {
            self.ema_accept_rate = step_acc;
            self.ema_fitness = raw_fitness;
        } else {
            self.ema_accept_rate = self.ema_accept_rate * 0.85 + step_acc * 0.15;
            self.ema_fitness = self.ema_fitness * 0.85 + raw_fitness * 0.15;
        }

        let hv_before = self.best_hv3d;
        self.pareto_pts.push(obj3_robust);
        prune_pareto_3d(&mut self.pareto_pts);
        let hv_after = exact_hypervolume_3d(&self.pareto_pts, [0.0, 0.0, 0.0]);
        let hv_delta = (hv_after - hv_before).max(0.0);
        self.best_hv3d = self.best_hv3d.max(hv_after);

        let promoted = self.steps_recorded == 0
            || (raw_fitness >= self.ema_fitness * 0.995 && raw_fitness >= self.best_fitness - 0.15)
            || hv_delta > 0.002;

        if promoted {
            self.cma
                .update(&[(cand.norm_u.to_vec(), cand.z.to_vec())]);
            self.best_fitness = self.best_fitness.max(raw_fitness);
            self.no_promo_streak = 0;
        } else {
            // Keep elite mean, apply gentle step-size damping
            let mean_copy = self.cma.mean.clone();
            self.cma.update(&[(mean_copy, vec![0.0; 6])]);
            self.no_promo_streak = self.no_promo_streak.saturating_add(1);
        }

        self.steps_recorded = self.steps_recorded.saturating_add(1);
        self.last_seed_hex = rcpt.seed_hex.clone();
        self.last_receipt_sha256 = rcpt.receipt_sha256.clone();

        HarnessOptFeedback {
            promoted,
            hv3d: hv_after,
            hv3d_delta: hv_delta,
            dro_robustness,
            bin_posterior_mean: b_mean,
        }
    }
}

// ============================================================================
// Unified Persistent State Container & Durable Serialization (`DCEO1|`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct EvolveOptP1State {
    pub version: usize,
    pub updated_ts: u64,
    pub bandit: TrackBanditP1,
    pub tracks: Vec<TrackOptP1>,
    pub harness: HarnessOptP1,
}

impl Default for EvolveOptP1State {
    fn default() -> Self {
        Self {
            version: 1,
            updated_ts: now_secs(),
            bandit: TrackBanditP1::new(),
            tracks: Vec::new(),
            harness: HarnessOptP1::new(),
        }
    }
}

impl EvolveOptP1State {
    pub fn track_mut(&mut self, track_id: &str) -> &mut TrackOptP1 {
        if let Some(pos) = self.tracks.iter().position(|t| t.track_id == track_id) {
            return &mut self.tracks[pos];
        }
        self.tracks.push(TrackOptP1::new(track_id));
        let last = self.tracks.len().saturating_sub(1);
        &mut self.tracks[last]
    }

    pub fn track_ref(&self, track_id: &str) -> Option<&TrackOptP1> {
        self.tracks.iter().find(|t| t.track_id == track_id)
    }
}

pub fn evolve_opt_state_path(ws: &Path) -> PathBuf {
    ws.join("target")
        .join("deep_lm_vault")
        .join("checkpoints")
        .join("evolve_opt_p1.state")
}

fn fmt_f64_slice(vals: &[f64]) -> String {
    vals.iter()
        .map(|v| format!("{:.5}", if v.is_finite() { *v } else { 0.0 }))
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_f64_vec(s: &str) -> Vec<f64> {
    if s.trim().is_empty() {
        return Vec::new();
    }
    s.split(',')
        .filter_map(|p| p.trim().parse::<f64>().ok().filter(|v| v.is_finite()))
        .collect()
}

fn fmt_pareto(pts: &[[f64; 3]]) -> String {
    pts.iter()
        .map(|p| format!("{:.4}:{:.4}:{:.4}", p[0], p[1], p[2]))
        .collect::<Vec<_>>()
        .join(";")
}

fn parse_pareto(s: &str) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    if s.trim().is_empty() {
        return out;
    }
    for tok in s.split(';').take(MAX_PARETO_PTS) {
        let mut it = tok.split(':');
        let (Some(a), Some(b), Some(c)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        if let (Ok(x), Ok(y), Ok(z)) = (a.parse::<f64>(), b.parse::<f64>(), c.parse::<f64>()) {
            if x.is_finite() && y.is_finite() && z.is_finite() {
                out.push([x.clamp(0.0, 1.0), y.clamp(0.0, 1.0), z.clamp(0.0, 1.0)]);
            }
        }
    }
    out
}

fn fmt_cma(cma: &CmaEsOptimizer) -> String {
    format!(
        "sig={:.6}|mean={}|ps={}|pc={}|chol={}",
        cma.sigma,
        fmt_f64_slice(&cma.mean),
        fmt_f64_slice(&cma.p_sigma),
        fmt_f64_slice(&cma.p_c),
        fmt_f64_slice(&cma.chol_a),
    )
}

fn apply_cma_kv(cma: &mut CmaEsOptimizer, k: &str, v: &str) {
    match k {
        "sig" => {
            if let Ok(s) = v.parse::<f64>() {
                if s.is_finite() {
                    cma.sigma = s.clamp(1e-6, 10.0);
                }
            }
        }
        "mean" => {
            let vals = parse_f64_vec(v);
            if vals.len() == cma.dim {
                cma.mean = vals;
            }
        }
        "ps" => {
            let vals = parse_f64_vec(v);
            if vals.len() == cma.dim {
                cma.p_sigma = vals;
            }
        }
        "pc" => {
            let vals = parse_f64_vec(v);
            if vals.len() == cma.dim {
                cma.p_c = vals;
            }
        }
        "chol" => {
            let vals = parse_f64_vec(v);
            if vals.len() == cma.dim * cma.dim {
                cma.chol_a = vals;
            }
        }
        _ => {}
    }
}

pub fn save_evolve_opt(ws: &Path, st: &mut EvolveOptP1State) -> Result<(), String> {
    st.updated_ts = now_secs();
    let mut out = String::with_capacity(4096);
    out.push_str(&format!("DCEO1|ver={}|upd_ts={}\n", st.version, st.updated_ts));

    let u_flat: Vec<f64> = st.bandit.rls.u.iter().flat_map(|r| r.iter().copied()).collect();
    out.push_str(&format!(
        "BANDIT|w={}|b={:.6}|d={}|u={}|lam={:.6}|upd={}\n",
        fmt_f64_slice(&st.bandit.rls.weights),
        st.bandit.rls.bias,
        fmt_f64_slice(&st.bandit.rls.d),
        fmt_f64_slice(&u_flat),
        st.bandit.rls.lambda,
        st.bandit.rls.updates,
    ));

    for t in &st.tracks {
        out.push_str(&format!(
            "TRK|id={}|restarts={}|pmul={}|hv={:.6}|ems={:.4}|gr={:.5}|dro={:.4}|steps={}|seed={}|rcpt={}|par={}|{}\n",
            t.track_id,
            t.ipop_restarts,
            t.ipop_pop_mult,
            t.best_hv3d,
            t.ema_eval_ms,
            t.ema_gain_rate,
            t.last_dro_score,
            t.steps_recorded,
            t.last_seed_hex,
            t.last_receipt_sha256,
            fmt_pareto(&t.pareto_pts),
            fmt_cma(&t.cma),
        ));
    }

    let ta: Vec<f64> = st.harness.thompson_alpha.iter().flat_map(|r| r.iter().copied()).collect();
    let tb: Vec<f64> = st.harness.thompson_beta.iter().flat_map(|r| r.iter().copied()).collect();
    out.push_str(&format!(
        "HARN|hv={:.6}|bfit={:.5}|efit={:.5}|eacc={:.5}|streak={}|restarts={}|steps={}|seed={}|rcpt={}|ta={}|tb={}|par={}|{}\n",
        st.harness.best_hv3d,
        st.harness.best_fitness,
        st.harness.ema_fitness,
        st.harness.ema_accept_rate,
        st.harness.no_promo_streak,
        st.harness.ipop_restarts,
        st.harness.steps_recorded,
        st.harness.last_seed_hex,
        st.harness.last_receipt_sha256,
        fmt_f64_slice(&ta),
        fmt_f64_slice(&tb),
        fmt_pareto(&st.harness.pareto_pts),
        fmt_cma(&st.harness.cma),
    ));

    write_durable_with_backup(&evolve_opt_state_path(ws), out.as_bytes())
}

pub fn load_or_init_evolve_opt(ws: &Path) -> EvolveOptP1State {
    let mut st = EvolveOptP1State::default();
    let Some((txt, _used_bak)) = read_text_with_backup(&evolve_opt_state_path(ws), "DCEO1|") else {
        return st;
    };
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("DCEO1|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "ver" => st.version = v.parse().unwrap_or(1),
                        "upd_ts" => st.updated_ts = v.parse().unwrap_or(st.updated_ts),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("BANDIT|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "w" => {
                            let vals = parse_f64_vec(v);
                            if vals.len() == 8 {
                                st.bandit.rls.weights.copy_from_slice(&vals);
                            }
                        }
                        "b" => {
                            if let Ok(b) = v.parse::<f64>() {
                                if b.is_finite() { st.bandit.rls.bias = b; }
                            }
                        }
                        "d" => {
                            let vals = parse_f64_vec(v);
                            if vals.len() == 8 && vals.iter().all(|&x| x > 0.0) {
                                st.bandit.rls.d.copy_from_slice(&vals);
                            }
                        }
                        "u" => {
                            let vals = parse_f64_vec(v);
                            if vals.len() == 64 {
                                for r in 0..8 {
                                    st.bandit.rls.u[r].copy_from_slice(&vals[r * 8..(r + 1) * 8]);
                                }
                            }
                        }
                        "lam" => {
                            if let Ok(l) = v.parse::<f64>() {
                                if l.is_finite() { st.bandit.rls.lambda = l.clamp(0.85, 0.9999); }
                            }
                        }
                        "upd" => st.bandit.rls.updates = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("TRK|") {
            let mut t = TrackOptP1::new("");
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "id" => t.track_id = v.trim().to_string(),
                        "restarts" => t.ipop_restarts = v.parse().unwrap_or(0),
                        "pmul" => t.ipop_pop_mult = v.parse().unwrap_or(1).max(1),
                        "hv" => t.best_hv3d = v.parse().unwrap_or(0.0),
                        "ems" => t.ema_eval_ms = v.parse().unwrap_or(12.0),
                        "gr" => t.ema_gain_rate = v.parse().unwrap_or(0.20),
                        "dro" => t.last_dro_score = v.parse().unwrap_or(0.0),
                        "steps" => t.steps_recorded = v.parse().unwrap_or(0),
                        "seed" => t.last_seed_hex = v.trim().to_string(),
                        "rcpt" => t.last_receipt_sha256 = v.trim().to_string(),
                        "par" => t.pareto_pts = parse_pareto(v),
                        _ => apply_cma_kv(&mut t.cma, k, v),
                    }
                }
            }
            if !t.track_id.is_empty() {
                st.tracks.push(t);
            }
        } else if let Some(rest) = tr.strip_prefix("HARN|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "hv" => st.harness.best_hv3d = v.parse().unwrap_or(0.0),
                        "bfit" => st.harness.best_fitness = v.parse().unwrap_or(0.0),
                        "efit" => st.harness.ema_fitness = v.parse().unwrap_or(0.0),
                        "eacc" => st.harness.ema_accept_rate = v.parse().unwrap_or(0.5),
                        "streak" => st.harness.no_promo_streak = v.parse().unwrap_or(0),
                        "restarts" => st.harness.ipop_restarts = v.parse().unwrap_or(0),
                        "steps" => st.harness.steps_recorded = v.parse().unwrap_or(0),
                        "seed" => st.harness.last_seed_hex = v.trim().to_string(),
                        "rcpt" => st.harness.last_receipt_sha256 = v.trim().to_string(),
                        "ta" => {
                            let vals = parse_f64_vec(v);
                            if vals.len() == HARNESS_GRID * HARNESS_GRID {
                                for r in 0..HARNESS_GRID {
                                    for c in 0..HARNESS_GRID {
                                        st.harness.thompson_alpha[r][c] = vals[r * HARNESS_GRID + c].max(1.0);
                                    }
                                }
                            }
                        }
                        "tb" => {
                            let vals = parse_f64_vec(v);
                            if vals.len() == HARNESS_GRID * HARNESS_GRID {
                                for r in 0..HARNESS_GRID {
                                    for c in 0..HARNESS_GRID {
                                        st.harness.thompson_beta[r][c] = vals[r * HARNESS_GRID + c].max(1.0);
                                    }
                                }
                            }
                        }
                        "par" => st.harness.pareto_pts = parse_pareto(v),
                        _ => apply_cma_kv(&mut st.harness.cma, k, v),
                    }
                }
            }
        }
    }
    st
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn wasserstein_dro_prefers_robust_plateau_over_brittle_spike() {
        let ranges = [(0.0, 1.0); 6];
        let mut s = DeepEntropyStream::from_seed_bytes([0x11u8; 32], "dro_test", false);
        let spike_g = [0.5; 6];
        let plateau_g = [0.2; 6];

        let spike_eval = |g: &[f64; 6]| -> f64 {
            let d = (g[0] - 0.5).abs() + (g[1] - 0.5).abs();
            if d < 0.005 { 92.0 } else { 52.0 }
        };
        let plateau_eval = |_g: &[f64; 6]| -> f64 { 88.0 };

        let dro_spike = eval_wasserstein_dro_6d(&spike_g, &ranges, 92.0, 0.03, 6, &mut s, spike_eval);
        let dro_plateau = eval_wasserstein_dro_6d(&plateau_g, &ranges, 88.0, 0.03, 6, &mut s, plateau_eval);

        assert!(
            dro_plateau.dro_score > dro_spike.dro_score,
            "expected robust plateau ({:.2}) > brittle spike ({:.2})",
            dro_plateau.dro_score,
            dro_spike.dro_score
        );
        assert!(dro_plateau.robustness_norm > 0.99);
        assert!(dro_spike.robustness_norm < 0.10);
    }

    #[test]
    fn track_ipop_cma_es_and_hv3d_escapes_stagnation_and_grows_hypervolume() {
        let ranges = [(0.0, 10.0); 6];
        let mut trk = TrackOptP1::new("evo_test_track");
        let mut stream = DeepEntropyStream::from_seed_bytes([0x22u8; 32], "trk_test", false);
        let seed = [5.0; 6];

        let (cands1, r1) = trk.propose_track_candidates(&seed, &ranges, 0, 4, 0, &mut stream);
        assert!(!r1);
        assert_eq!(cands1.len(), 4);
        let rcpt = stream.receipt();
        let batch1: Vec<(ProposedTrackCand, f64, [f64; 3])> = cands1
            .into_iter()
            .enumerate()
            .map(|(i, c)| (c, 70.0 + i as f64, [0.5 + 0.1 * i as f64, 0.4, 0.6]))
            .collect();
        let (hv1, dhv1) = trk.update_track_from_batch(&batch1, 4.5, &rcpt);
        assert!(hv1 > 0.0 && dhv1 > 0.0);

        // Stagnation >= 5 must trigger IPOP restart
        let (cands2, r2) = trk.propose_track_candidates(&seed, &ranges, 4, 4, 6, &mut stream);
        assert!(r2);
        assert_eq!(trk.ipop_restarts, 1);
        assert_eq!(cands2.len(), 4);
        let batch2: Vec<(ProposedTrackCand, f64, [f64; 3])> = cands2
            .into_iter()
            .map(|c| (c, 82.0, [0.9, 0.85, 0.9]))
            .collect();
        let (hv2, dhv2) = trk.update_track_from_batch(&batch2, 5.0, &stream.receipt());
        assert!(hv2 > hv1 && dhv2 > 0.0);
    }

    #[test]
    fn sqrt_rls_eig_bandit_shifts_budget_away_from_saturated_track_and_stays_spd() {
        let mut bandit = TrackBanditP1::new();
        let mut s = DeepEntropyStream::from_seed_bytes([0x33u8; 32], "bandit_test", false);
        let sat = TrackFeatureInput {
            gain_rate: 0.0005,
            headroom: 0.05,
            no_gain_streak: 6,
            lag: -0.2,
            ema_eval_ms: 80.0,
            best_hv3d: 0.2,
            priority: 6,
            brain_boost: 0.0,
        };
        let hot = TrackFeatureInput {
            gain_rate: 0.45,
            headroom: 0.65,
            no_gain_streak: 0,
            lag: 0.3,
            ema_eval_ms: 5.0,
            best_hv3d: 0.5,
            priority: 9,
            brain_boost: 0.1,
        };
        for _ in 0..12 {
            bandit.record_track_reward(&sat, 0.0, 0.0);
            bandit.record_track_reward(&hot, 1.2, 0.05);
        }
        let (eig_sat, _, _) = bandit.score_track_eig(&sat, &mut s);
        let (eig_hot, _, _) = bandit.score_track_eig(&hot, &mut s);
        assert!(eig_hot > eig_sat, "expected hot ({eig_hot}) > sat ({eig_sat})");
        assert_eq!(
            TrackBanditP1::allocate_candidate_budget(&sat, eig_sat, 4, false),
            1,
            "expected cooldown to 1 probe for saturated track (eig_sat={eig_sat:.4})"
        );
        assert!(
            TrackBanditP1::allocate_candidate_budget(&hot, eig_hot, 4, false) >= 3,
            "expected >=3 probes for hot track (eig_hot={eig_hot:.4})"
        );
        assert!(bandit.rls.d.iter().all(|&d| d.is_finite() && d > 0.0));
    }

    #[test]
    fn harness_beta_thompson_steers_into_high_acceptance_merge_region() {
        let mut h = HarnessOptP1::new();
        let mut s = DeepEntropyStream::from_seed_bytes([0x44u8; 32], "harn_test", false);
        let rcpt = s.receipt();
        // Strongly reward bin (0, 4) (low alpha, high sparsity) and penalize all others
        for bi in 0..HARNESS_GRID {
            for bj in 0..HARNESS_GRID {
                let dummy = ProposedTrackCand {
                    genome: [0.42, 0.55, 0.72, 0.65, 0.85, 0.70],
                    norm_u: [0.0; 6],
                    z: [0.0; 6],
                    origin: "test",
                };
                if (bi, bj) == (0, 4) {
                    h.record_harness_outcome(&dummy, (bi, bj), 20, 1, 75.0, [0.8, 0.95, 0.9], &rcpt);
                } else {
                    h.record_harness_outcome(&dummy, (bi, bj), 1, 12, 45.0, [0.4, 0.08, 0.5], &rcpt);
                }
            }
        }
        let mut hits = 0usize;
        for _ in 0..20 {
            let (_, bin, _) = h.propose_harness_genome(&[0.42, 0.55, 0.72, 0.65, 0.85, 0.70], &mut s);
            if bin == (0, 4) {
                hits += 1;
            }
        }
        assert!(hits >= 15, "expected Thompson sampling to focus on (0,4), got {hits}/20");
    }

    #[test]
    fn evolve_opt_p1_durable_persistence_round_trip() {
        let dir = std::env::temp_dir().join(format!("stackc_dceo1_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = EvolveOptP1State::default();
        let mut s = DeepEntropyStream::from_seed_bytes([0x55u8; 32], "persist_test", false);
        let trk = st.track_mut("evo_arch_monolith_decomp");
        let (cands, _) = trk.propose_track_candidates(&[3.0, 0.8, 0.2, 400.0, 0.02, 0.85], &[(2.0, 5.0), (0.65, 0.96), (0.05, 0.35), (250.0, 600.0), (0.0, 0.10), (0.70, 0.98)], 0, 2, 0, &mut s);
        let rcpt = s.receipt();
        let batch: Vec<_> = cands.into_iter().map(|c| (c, 81.0, [0.7, 0.8, 0.9])).collect();
        let (hv, _) = trk.update_track_from_batch(&batch, 3.2, &rcpt);
        st.bandit.record_track_reward(&TrackFeatureInput {
            gain_rate: 0.2, headroom: 0.4, no_gain_streak: 0, lag: 0.1,
            ema_eval_ms: 3.2, best_hv3d: hv, priority: 9, brain_boost: 0.1,
        }, 1.0, hv);

        save_evolve_opt(&dir, &mut st).expect("save ok");
        let loaded = load_or_init_evolve_opt(&dir);
        assert_eq!(loaded.tracks.len(), 1);
        assert_eq!(loaded.bandit.rls.updates, 1);
        let lt = loaded.track_ref("evo_arch_monolith_decomp").expect("track present");
        assert!((lt.best_hv3d - hv).abs() < 1e-4);
        assert_eq!(lt.last_seed_hex, rcpt.seed_hex);
        let _ = fs::remove_dir_all(&dir);
    }
}
