//! Phase 2 Brain Anti-Collapse Engine: LHL Dirichlet Stochastic PUCT,
//! `POSSM` Prime-Orthogonal Steering & Resonance Consensus, PFSP Anti-Collapse Budgeting,
//! and Rademacher SPSA Flat-Basin Escape.
//!
//! Strictly acyclic leaf module (`deep_brains -> deep_brains_opt`, NEVER reverse!).
//! Zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.

use stackc::altbt_swar::BalTrit64;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc_lm::deep_sfb_jspace::{
    sfb_possm_orthogonal_steers, sfb_possm_resonance_fuse, PossmConsensusResult, SFB_FIBER_DIM,
};

pub const OPT_STATE_DIM: usize = 64;
pub const OPT_ACTIONS: usize = 16;
pub const OPT_MSG_DIM: usize = 16;

/// Draws a 16-action Dirichlet(`alpha`) simplex sample using LHL-seeded Gamma variates.
pub fn sample_dirichlet_16(alpha: f64, stream: &mut DeepEntropyStream) -> [f32; OPT_ACTIONS] {
    let a = if alpha.is_finite() { alpha.clamp(0.05, 5.0) } else { 0.35 };
    let mut raw = [0.0_f64; OPT_ACTIONS];
    let mut sum = 0.0_f64;
    for slot in &mut raw {
        let g = stream.next_gamma_f64(a);
        *slot = g;
        sum += g;
    }
    if sum <= 1e-18 || !sum.is_finite() {
        return [1.0_f32 / (OPT_ACTIONS as f32); OPT_ACTIONS];
    }
    let inv = 1.0 / sum;
    let mut out = [0.0_f32; OPT_ACTIONS];
    for (slot, &g) in out.iter_mut().zip(raw.iter()) {
        *slot = (g * inv) as f32;
    }
    out
}

#[derive(Clone, Debug)]
pub struct StochasticPuctOut {
    pub pi: [f32; OPT_ACTIONS],
    pub best_action: usize,
    pub root_value: f32,
    pub q_values: [f32; OPT_ACTIONS],
    pub sims: usize,
}

/// Stochastic AlphaZero PUCT over 16 branches with true Dirichlet root noise,
/// uncached jittered leaf rollouts, Welford Q-variance uncertainty bonus, and policy-sampled 2-ply lookahead.
#[allow(clippy::too_many_arguments)]
pub fn run_stochastic_puct_16<FInfer, FStep>(
    root_state: &[f32; OPT_STATE_DIM],
    root_pi: &[f32; OPT_ACTIONS],
    root_value: f32,
    sims: usize,
    c_puct: f32,
    dir_alpha: f64,
    dir_eps: f32,
    stream: &mut DeepEntropyStream,
    mut infer_fn: FInfer,
    mut step_fn: FStep,
) -> StochasticPuctOut
where
    FInfer: FnMut(&[f32; OPT_STATE_DIM]) -> ([f32; OPT_ACTIONS], f32, usize),
    FStep: FnMut(&[f32; OPT_STATE_DIM], usize) -> ([f32; OPT_STATE_DIM], f32),
{
    let eps = dir_eps.clamp(0.0, 0.50);
    let mut priors = *root_pi;
    if eps > 1e-4 {
        let dir = sample_dirichlet_16(dir_alpha, stream);
        let mut p_sum = 0.0_f32;
        for (p, &d) in priors.iter_mut().zip(dir.iter()) {
            *p = (1.0 - eps) * (*p) + eps * d;
            p_sum += *p;
        }
        let inv = 1.0 / p_sum.max(1e-6);
        for p in &mut priors {
            *p *= inv;
        }
    }

    let mut n_vis = [0u32; OPT_ACTIONS];
    let mut q_vals = [0.0_f32; OPT_ACTIONS];
    let mut m2 = [0.0_f32; OPT_ACTIONS];
    let total_sims = sims.max(4);

    for sim_i in 0..total_sims {
        let sqrt_tot = ((sim_i + 1) as f32).sqrt();
        let mut best_a = 0usize;
        let mut best_ucb = f32::NEG_INFINITY;
        for a in 0..OPT_ACTIONS {
            let n = n_vis[a] as f32;
            let std_err = if n_vis[a] >= 2 {
                (m2[a] / (n - 1.0)).max(0.0).sqrt() / n.sqrt()
            } else {
                0.0
            };
            let ucb = q_vals[a] + 0.10 * std_err + c_puct * priors[a] * sqrt_tot / (1.0 + n);
            if ucb > best_ucb {
                best_ucb = ucb;
                best_a = a;
            }
        }

        // Uncached stochastic rollout: small latent-state perturbation prevents premature lock-in
        let mut s_jit = *root_state;
        for v in s_jit.iter_mut().skip(16) {
            *v = (*v + (stream.next_normal_f64() as f32) * 0.035).clamp(-1.0, 1.0);
        }
        let (next_s, imm_r) = step_fn(&s_jit, best_a);
        let (child_pi, child_v, _child_top) = infer_fn(&next_s);
        let mut val = (0.45 * imm_r + 0.55 * child_v).clamp(-1.0, 1.0);

        if total_sims >= 12 {
            let u_pick = stream.next_f64_unit() as f32;
            let mut cdf = 0.0_f32;
            let mut a2 = 0usize;
            for (idx, &p) in child_pi.iter().enumerate() {
                cdf += p.max(0.0);
                if cdf >= u_pick {
                    a2 = idx;
                    break;
                }
            }
            let (next_s2, imm_r2) = step_fn(&next_s, a2);
            let (_, gchild_v, _) = infer_fn(&next_s2);
            let v2 = (0.40 * imm_r + 0.30 * imm_r2 + 0.30 * gchild_v).clamp(-1.0, 1.0);
            val = 0.65 * val + 0.35 * v2;
        }

        n_vis[best_a] += 1;
        let nf = n_vis[best_a] as f32;
        let delta = val - q_vals[best_a];
        q_vals[best_a] += delta / nf;
        let delta2 = val - q_vals[best_a];
        m2[best_a] += delta * delta2;
    }

    let mut pi = [0.0_f32; OPT_ACTIONS];
    let mut best_action = 0usize;
    let mut best_vis = 0u32;
    let inv_tot = 1.0 / (total_sims as f32);
    for a in 0..OPT_ACTIONS {
        pi[a] = (n_vis[a] as f32) * inv_tot;
        if n_vis[a] > best_vis || (n_vis[a] == best_vis && q_vals[a] > q_vals[best_action]) {
            best_vis = n_vis[a];
            best_action = a;
        }
    }

    StochasticPuctOut {
        pi,
        best_action,
        root_value: (0.40 * root_value + 0.60 * q_vals[best_action]).clamp(-1.0, 1.0),
        q_values: q_vals,
        sims: total_sims,
    }
}

/// Applies prime-harmonic `POSSM` orthogonal steering to the 3 specialist brain states so they
/// explore distinct orthogonal subspaces while keeping core telemetry dims `0..16` intact.
pub fn possm_steer_specialist_states(
    base_state: &[f32; OPT_STATE_DIM],
) -> [[f32; OPT_STATE_DIM]; 3] {
    let steers = sfb_possm_orthogonal_steers(base_state, 3);
    let mut out = [*base_state; 3];
    for (k, st) in out.iter_mut().enumerate() {
        let sk = steers.get(k).copied().unwrap_or(*base_state);
        for d in 0..16 {
            st[d] = (0.90 * base_state[d] + 0.10 * sk[d]).clamp(-1.0, 1.0);
        }
        for d in 16..OPT_STATE_DIM {
            st[d] = (0.72 * base_state[d] + 0.28 * sk[d]).clamp(-1.0, 1.0);
        }
    }
    out
}

/// Multiplexes the 3 specialist brains onto prime-harmonic `POSSM` carriers with anti-collapse
/// inverse-dominance Elo weights, fusing resonant consensus into the coordinator input state.
pub fn possm_fuse_coordinator_state(
    base_state: &[f32; OPT_STATE_DIM],
    spec_msgs: &[[f32; OPT_MSG_DIM]; 3],
    spec_pis: &[[f32; OPT_ACTIONS]; 3],
    spec_elos: &[f32; 3],
    consensus_trit: BalTrit64,
) -> ([f32; OPT_STATE_DIM], PossmConsensusResult) {
    let mut fibers = [[0.0_f32; SFB_FIBER_DIM]; 3];
    for k in 0..3 {
        fibers[k][..16].copy_from_slice(&spec_msgs[k]);
        fibers[k][16..32].copy_from_slice(&spec_pis[k]);
        for d in 0..16 {
            fibers[k][32 + d] = (base_state[32 + d] * (0.5 + 0.5 * spec_msgs[k][d].abs())).clamp(-1.0, 1.0);
            fibers[k][48 + d] = (base_state[48 + d] * (0.5 + spec_pis[k][d])).clamp(-1.0, 1.0);
        }
    }
    let mean_elo = (spec_elos[0] + spec_elos[1] + spec_elos[2]) / 3.0;
    let weights = [
        (1.0 + ((mean_elo - spec_elos[0]) / 600.0).clamp(-0.20, 0.35)).clamp(0.75, 1.35),
        (1.0 + ((mean_elo - spec_elos[1]) / 600.0).clamp(-0.20, 0.35)).clamp(0.75, 1.35),
        (1.0 + ((mean_elo - spec_elos[2]) / 600.0).clamp(-0.20, 0.35)).clamp(0.75, 1.35),
    ];
    let possm = sfb_possm_resonance_fuse(&fibers, &weights, 0.15);

    let mut coord = *base_state;
    for i in 0..OPT_MSG_DIM {
        coord[16 + i] = (0.48 * spec_msgs[0][i]
            + 0.34 * possm.fused[i]
            + 0.18 * (consensus_trit.get(16 + i) as f32))
            .clamp(-1.0, 1.0);
        coord[32 + i] = (0.48 * spec_msgs[1][i]
            + 0.34 * possm.fused[16 + i]
            + 0.18 * (consensus_trit.get(32 + i) as f32))
            .clamp(-1.0, 1.0);
        coord[48 + i] = (0.48 * spec_msgs[2][i]
            + 0.34 * possm.fused[32 + i]
            + 0.18 * (consensus_trit.get(48 + i) as f32))
            .clamp(-1.0, 1.0);
    }
    (coord, possm)
}

#[derive(Clone, Debug)]
pub struct BrainPfspBudget {
    pub work_samples: usize,
    pub play_samples: usize,
    pub dirichlet_alpha: f64,
    pub dirichlet_eps: f32,
    pub train_lr: f32,
    pub run_spsa_escape: bool,
    pub priority_boost: f32,
    pub opp_bench_elo: f32,
}

/// Prioritized Fictitious Self-Play (PFSP) anti-collapse budgeter.
/// Input tuples are `(elo, glicko_rd, last_win_rate, last_loss)` for each of the 4 brains.
pub fn compute_pfsp_brain_budgets(metrics: &[(f32, f32, f32, f32); 4]) -> [BrainPfspBudget; 4] {
    let max_elo = metrics.iter().map(|m| m.0).fold(1500.0_f32, f32::max);
    let mut out = Vec::with_capacity(4);
    for &(elo, rd, win_rate, loss) in metrics {
        let elo_deficit = ((max_elo - elo) / 600.0).clamp(0.0, 1.0);
        let rd_factor = ((rd - 100.0) / 180.0).clamp(0.0, 1.0);
        let win_deficit = (0.50 - win_rate).max(0.0) * 2.0;
        let boost = (0.45 * elo_deficit + 0.35 * win_deficit + 0.20 * rd_factor).clamp(0.0, 1.0);

        let work_samples = (24.0 + boost * 9.0).round() as usize;
        let play_samples = (16.0 + boost * 15.0).round() as usize;
        let dirichlet_alpha = 0.30 + (boost as f64) * 0.30;
        let dirichlet_eps = 0.22 + boost * 0.16;
        let train_lr = 0.045 + boost * 0.027;
        let run_spsa_escape = win_rate < 0.35 || loss > 1.05 || elo_deficit > 0.35;
        let opp_bench_elo = (1500.0 + 950.0 * (1.0 - loss.min(2.0) * 0.5) - elo_deficit * 120.0)
            .clamp(1500.0, 2900.0);

        out.push(BrainPfspBudget {
            work_samples: work_samples.clamp(24, 33),
            play_samples: play_samples.clamp(16, 31),
            dirichlet_alpha,
            dirichlet_eps,
            train_lr,
            run_spsa_escape,
            priority_boost: boost,
            opp_bench_elo,
        });
    }
    [
        out[0].clone(),
        out[1].clone(),
        out[2].clone(),
        out[3].clone(),
    ]
}

#[derive(Clone, Debug, Default)]
pub struct SpsaEscapeOutcome {
    pub attempted: bool,
    pub accepted: bool,
    pub loss_before: f32,
    pub loss_after: f32,
    pub delta_loss: f32,
}

/// 2-evaluation Rademacher SPSA perturbation step on a brain's policy/value readout head.
/// Commits strictly monotonically (`loss_new < loss_before - 1e-5`) to escape flat plateaus safely.
#[allow(clippy::too_many_arguments)]
pub fn run_spsa_rademacher_escape<FEval>(
    w_pi: &mut [f32],
    b_pi: &mut [f32; OPT_ACTIONS],
    w_v: &mut [f32; OPT_STATE_DIM],
    c_pert: f32,
    step_a: f32,
    stream: &mut DeepEntropyStream,
    mut eval_loss_fn: FEval,
) -> SpsaEscapeOutcome
where
    FEval: FnMut(&[f32], &[f32; OPT_ACTIONS], &[f32; OPT_STATE_DIM]) -> f32,
{
    let c = c_pert.clamp(1e-4, 0.25);
    let a = step_a.clamp(1e-4, 0.25);
    let loss_before = eval_loss_fn(w_pi, b_pi, w_v);
    if !loss_before.is_finite() {
        return SpsaEscapeOutcome::default();
    }

    let d_wpi: Vec<f32> = (0..w_pi.len()).map(|_| stream.next_rademacher_f64() as f32).collect();
    let d_bpi: [f32; OPT_ACTIONS] = std::array::from_fn(|_| stream.next_rademacher_f64() as f32);
    let d_wv: [f32; OPT_STATE_DIM] = std::array::from_fn(|_| stream.next_rademacher_f64() as f32);

    let mut wpi_p = vec![0.0_f32; w_pi.len()];
    let mut wpi_m = vec![0.0_f32; w_pi.len()];
    for i in 0..w_pi.len() {
        wpi_p[i] = (w_pi[i] + c * d_wpi[i]).clamp(-4.0, 4.0);
        wpi_m[i] = (w_pi[i] - c * d_wpi[i]).clamp(-4.0, 4.0);
    }
    let mut bpi_p = [0.0_f32; OPT_ACTIONS];
    let mut bpi_m = [0.0_f32; OPT_ACTIONS];
    for i in 0..OPT_ACTIONS {
        bpi_p[i] = (b_pi[i] + c * d_bpi[i]).clamp(-4.0, 4.0);
        bpi_m[i] = (b_pi[i] - c * d_bpi[i]).clamp(-4.0, 4.0);
    }
    let mut wv_p = [0.0_f32; OPT_STATE_DIM];
    let mut wv_m = [0.0_f32; OPT_STATE_DIM];
    for i in 0..OPT_STATE_DIM {
        wv_p[i] = (w_v[i] + c * d_wv[i]).clamp(-4.0, 4.0);
        wv_m[i] = (w_v[i] - c * d_wv[i]).clamp(-4.0, 4.0);
    }

    let lp = eval_loss_fn(&wpi_p, &bpi_p, &wv_p);
    let lm = eval_loss_fn(&wpi_m, &bpi_m, &wv_m);
    if !lp.is_finite() || !lm.is_finite() {
        return SpsaEscapeOutcome {
            attempted: true,
            accepted: false,
            loss_before,
            loss_after: loss_before,
            delta_loss: 0.0,
        };
    }

    let ghat = ((lp - lm) / (2.0 * c)).clamp(-10.0, 10.0);
    let mut wpi_n = vec![0.0_f32; w_pi.len()];
    for i in 0..w_pi.len() {
        wpi_n[i] = (w_pi[i] - a * ghat * d_wpi[i]).clamp(-4.0, 4.0);
    }
    let mut bpi_n = [0.0_f32; OPT_ACTIONS];
    for i in 0..OPT_ACTIONS {
        bpi_n[i] = (b_pi[i] - a * ghat * d_bpi[i]).clamp(-4.0, 4.0);
    }
    let mut wv_n = [0.0_f32; OPT_STATE_DIM];
    for i in 0..OPT_STATE_DIM {
        wv_n[i] = (w_v[i] - a * ghat * d_wv[i]).clamp(-4.0, 4.0);
    }

    let loss_new = eval_loss_fn(&wpi_n, &bpi_n, &wv_n);
    if loss_new.is_finite() && loss_new < loss_before - 1e-5 {
        w_pi.copy_from_slice(&wpi_n);
        b_pi.copy_from_slice(&bpi_n);
        w_v.copy_from_slice(&wv_n);
        SpsaEscapeOutcome {
            attempted: true,
            accepted: true,
            loss_before,
            loss_after: loss_new,
            delta_loss: loss_before - loss_new,
        }
    } else {
        SpsaEscapeOutcome {
            attempted: true,
            accepted: false,
            loss_before,
            loss_after: loss_before,
            delta_loss: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirichlet_16_simplex_and_alpha_concentration_accurate() {
        let mut s = DeepEntropyStream::from_seed_bytes([0x19u8; 32], "dir_test", false);
        let mut sparse_max_sum = 0.0_f64;
        let mut dense_max_sum = 0.0_f64;
        for _ in 0..200 {
            let d_sp = sample_dirichlet_16(0.15, &mut s);
            let sum_sp: f32 = d_sp.iter().sum();
            assert!((sum_sp - 1.0).abs() < 1e-4);
            assert!(d_sp.iter().all(|&p| p >= 0.0));
            sparse_max_sum += d_sp.iter().copied().fold(0.0_f32, f32::max) as f64;

            let d_dn = sample_dirichlet_16(2.5, &mut s);
            let sum_dn: f32 = d_dn.iter().sum();
            assert!((sum_dn - 1.0).abs() < 1e-4);
            dense_max_sum += d_dn.iter().copied().fold(0.0_f32, f32::max) as f64;
        }
        assert!(sparse_max_sum > dense_max_sum * 1.4, "sparse={sparse_max_sum} dense={dense_max_sum}");
    }

    #[test]
    fn possm_specialist_steers_orthogonal_and_resonance_fuse_low_crosstalk() {
        let base: [f32; OPT_STATE_DIM] = std::array::from_fn(|i| ((i as f32) * 0.13).sin() * 0.6);
        let steered = possm_steer_specialist_states(&base);
        // Core telemetry dims stay close to base; latent dims diverge orthogonally
        let core_diff: f32 = (0..16).map(|i| (steered[0][i] - base[i]).abs()).sum();
        let lat_diff: f32 = (16..OPT_STATE_DIM).map(|i| (steered[0][i] - steered[1][i]).abs()).sum();
        assert!(core_diff < lat_diff, "core_diff={core_diff} lat_diff={lat_diff}");

        let msgs = [[0.4; 16], [0.2; 16], [-0.1; 16]];
        let pis = [[1.0 / 16.0; 16]; 3];
        let elos = [2364.0, 2000.0, 1831.0];
        let (coord, possm) = possm_fuse_coordinator_state(&base, &msgs, &pis, &elos, BalTrit64::ZERO);
        assert!(possm.max_crosstalk < 1e-3, "max_crosstalk={}", possm.max_crosstalk);
        assert!(coord.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
    }

    #[test]
    fn pfsp_budget_boosts_collapsed_brain_over_dominant_leader() {
        let metrics = [
            (2364.0, 90.0, 0.50, 0.55),  // dominant leader
            (2150.0, 120.0, 0.38, 0.85), // mid
            (1831.0, 220.0, 0.12, 1.35), // collapsed
            (1833.0, 210.0, 0.12, 1.41), // collapsed
        ];
        let b = compute_pfsp_brain_budgets(&metrics);
        assert!(b[2].work_samples > b[0].work_samples);
        assert!(b[2].play_samples > b[0].play_samples);
        assert!(b[2].train_lr > b[0].train_lr);
        assert!(b[2].run_spsa_escape && b[3].run_spsa_escape);
        assert!(!b[0].run_spsa_escape);
    }

    #[test]
    fn spsa_rademacher_escape_monotonically_reduces_flat_basin_loss() {
        let mut s = DeepEntropyStream::from_seed_bytes([0x66u8; 32], "spsa_test", false);
        let mut w_pi = vec![0.8_f32; 32];
        let mut b_pi = [-0.5_f32; OPT_ACTIONS];
        let mut w_v = [0.6_f32; OPT_STATE_DIM];

        let mut accepted = 0usize;
        let eval_fn = |wp: &[f32], bp: &[f32; OPT_ACTIONS], wv: &[f32; OPT_STATE_DIM]| -> f32 {
            wp.iter().map(|v| v * v).sum::<f32>()
                + bp.iter().map(|v| v * v).sum::<f32>()
                + wv.iter().map(|v| v * v).sum::<f32>()
        };
        let l0 = eval_fn(&w_pi, &b_pi, &w_v);
        for _ in 0..40 {
            let out = run_spsa_rademacher_escape(&mut w_pi, &mut b_pi, &mut w_v, 0.02, 0.008, &mut s, eval_fn);
            assert!(out.loss_after <= out.loss_before + 1e-6);
            if out.accepted {
                accepted += 1;
            }
        }
        let l1 = eval_fn(&w_pi, &b_pi, &w_v);
        assert!(accepted >= 5 && l1 < l0, "accepted={accepted} l0={l0} l1={l1}");
    }

    #[test]
    fn stochastic_puct_refines_leaf_estimates_with_dirichlet_noise() {
        let mut s1 = DeepEntropyStream::from_seed_bytes([0xA1u8; 32], "puct_a", false);
        let mut s2 = DeepEntropyStream::from_seed_bytes([0xB2u8; 32], "puct_b", false);
        let root = [0.2_f32; OPT_STATE_DIM];
        let mut pi0 = [0.55 / 15.0; OPT_ACTIONS];
        pi0[3] = 0.45;
        let infer = |st: &[f32; OPT_STATE_DIM]| -> ([f32; OPT_ACTIONS], f32, usize) {
            let mut p = [0.02_f32; OPT_ACTIONS];
            p[3] = 0.70;
            let v = (st[0] + st[20] * 0.25).clamp(-1.0, 1.0);
            (p, v, 3)
        };
        let step = |st: &[f32; OPT_STATE_DIM], a: usize| -> ([f32; OPT_STATE_DIM], f32) {
            let mut n = *st;
            n[0] = if a == 3 { 0.8 } else { 0.1 };
            (n, if a == 3 { 0.7 } else { 0.1 })
        };
        let r1 = run_stochastic_puct_16(&root, &pi0, 0.2, 48, 1.35, 0.35, 0.25, &mut s1, infer, step);
        let r2 = run_stochastic_puct_16(&root, &pi0, 0.2, 48, 1.35, 0.35, 0.25, &mut s2, infer, step);
        assert!((r1.pi.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((r2.pi.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert_eq!(r1.best_action, 3);
        assert!(r1.q_values[3] > r1.q_values[0]);
    }
}
