//! Phase 6B Stochastic Parity Leaf for Co-Workers, Neural Pipe, Core Sweeps & Missions.
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Acyclic leaf inside `stackc-ai` (`fan_out = 0` inside `stackc-ai`; depends only on root `stackc`
//! and `stackc_lm::deep_sfb_jspace`).
//!
//! Provides:
//! - Co-Worker anti-collapse (Dirichlet root priors, POSSM orthogonal pair steering, Rademacher SPSA escape).
//! - Neural Pipe unconditionally SPD `SqrtRlsLinUcb<8>` update + bounded Thompson score & adaptive thresholds.
//! - Stratified 2D Latin-Hypercube sampling (`sample_lhs_2d`), Anytime `HoeffdingRace`, and
//!   durable `MissionBanditState` (`DCMB6|`) with 80% Beta-Thompson yield/ms + 20% round-robin floor.

use std::path::{Path, PathBuf};

use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{now_secs, read_text_with_backup, sanitize_field, write_durable_with_backup};
use stackc::deep_neuro_math::SqrtRlsLinUcb;
use stackc_lm::deep_sfb_jspace::sfb_possm_orthogonal_steers;

pub const MISSION_BANDIT_REL: &str = "target/deep_lm_vault/checkpoints/mission_bandit_p6.state";

// ============================================================================
// Co-Worker Anti-Collapse (Phase 2 Parity)
// ============================================================================

/// Samples a 16-action symmetric Dirichlet(`alpha`) vector using Gamma draws.
pub fn cw_sample_dirichlet_16(stream: &mut DeepEntropyStream, alpha: f32) -> [f32; 16] {
    let a = if alpha.is_finite() {
        (alpha as f64).clamp(0.05, 50.0)
    } else {
        0.35
    };
    let mut out = [0.0_f32; 16];
    let mut sum = 0.0_f64;
    for slot in &mut out {
        let g = stream.next_gamma_f64(a);
        *slot = g as f32;
        sum += g;
    }
    if sum <= 1e-12 || !sum.is_finite() {
        return [1.0 / 16.0; 16];
    }
    let inv = (1.0 / sum) as f32;
    for slot in &mut out {
        *slot *= inv;
    }
    out
}

/// Mixes `base` 16-action priors with `eps` weight of Dirichlet(0.35) exploration noise.
pub fn cw_mix_dirichlet_priors(
    base: &[f32; 16],
    eps: f32,
    stream: &mut DeepEntropyStream,
) -> [f32; 16] {
    let e = eps.clamp(0.0, 0.5);
    let noise = cw_sample_dirichlet_16(stream, 0.35);
    let mut out = [0.0_f32; 16];
    let mut sum = 0.0_f32;
    for i in 0..16 {
        let b = if base[i].is_finite() { base[i].max(0.0) } else { 0.0 };
        let v = (1.0 - e) * b + e * noise[i];
        out[i] = v;
        sum += v;
    }
    if sum <= 1e-8 || !sum.is_finite() {
        return [1.0 / 16.0; 16];
    }
    let inv = 1.0 / sum;
    for slot in &mut out {
        *slot *= inv;
    }
    out
}

/// Orthogonalizes a co-worker pair's 64-D cooperative states via `POSSM` when cosine > 0.82
/// or `conflict_bits < 4`, returning the pre-steer cosine similarity.
pub fn cw_possm_orthogonalize_pair(
    s0: &mut [f32; 64],
    s1: &mut [f32; 64],
    conflict_bits: u32,
) -> f32 {
    let mut dot = 0.0_f32;
    let mut n0 = 0.0_f32;
    let mut n1 = 0.0_f32;
    for i in 0..64 {
        dot += s0[i] * s1[i];
        n0 += s0[i] * s0[i];
        n1 += s1[i] * s1[i];
    }
    let denom = (n0 * n1).sqrt();
    let cos = if denom > 1e-8 { dot / denom } else { 0.0 };
    if cos > 0.82 || conflict_bits < 4 {
        let steers = sfb_possm_orthogonal_steers(s0, 2);
        if steers.len() >= 2 {
            for i in 0..64 {
                s0[i] = (0.86 * s0[i] + 0.14 * steers[0][i]).clamp(-1.0, 1.0);
                s1[i] = (0.86 * s1[i] + 0.14 * steers[1][i]).clamp(-1.0, 1.0);
            }
        }
    }
    cos
}

/// Applies a zero-mean Rademacher `±delta` SPSA perturbation to escape flat plateaus.
pub fn cw_rademacher_spsa_escape(
    stream: &mut DeepEntropyStream,
    vec: &mut [f32],
    delta: f32,
) {
    let d = if delta.is_finite() {
        delta.clamp(1e-4, 0.25)
    } else {
        0.02
    };
    for v in vec.iter_mut() {
        let r = stream.next_rademacher_f64() as f32;
        *v = (*v + r * d).clamp(-1.0, 1.0);
    }
}

// ============================================================================
// Neural Pipe SPD Sqrt-RLS Bandit & Bounded Thompson Admission
// ============================================================================

/// Performs an unconditionally SPD Bierman `UDU^T` `SqrtRlsLinUcb<8>` update in place.
#[allow(clippy::too_many_arguments)]
pub fn pipe_sqrt_rls_update(
    weights: &mut [f64; 8],
    bias: &mut f64,
    feat: &[f64; 8],
    target: f64,
    init_diag: f64,
    lambda: f64,
    bias_min: f64,
    bias_max: f64,
) -> (f64, f64) {
    let mut rls = SqrtRlsLinUcb::<8>::new(*weights, *bias, init_diag, lambda);
    let (p_before, p_after) = rls.update_bierman(feat, target);
    *weights = rls.weights;
    *bias = rls.bias.clamp(bias_min, bias_max);
    (p_before, p_after)
}

/// Computes `(p_mean, p_thompson)` with a bounded `±0.025` exploration nudge from `SqrtRlsLinUcb<8>`.
pub fn pipe_thompson_calibrated_score(
    weights: &[f64; 8],
    bias: f64,
    init_diag: f64,
    feat: &[f64; 8],
    stream: &mut DeepEntropyStream,
) -> (f64, f64) {
    let rls = SqrtRlsLinUcb::<8>::new(*weights, bias, init_diag, 0.97);
    let (p_mean, sigma, _) = rls.predict_with_ucb(feat, 0.0);
    let z = stream.next_normal_f64().clamp(-2.0, 2.0);
    let nudge = (0.08 * sigma * z).clamp(-0.025, 0.025);
    (p_mean, (p_mean + nudge).clamp(0.0, 1.0))
}

/// Beta-Thompson adaptive admission threshold calibration keeping queue health balanced.
pub fn pipe_adaptive_thresholds(
    base_admit: f64,
    base_defer: f64,
    admit_rate: f64,
    queue_len: usize,
    stream: &mut DeepEntropyStream,
) -> (f64, f64) {
    if queue_len < 6 {
        return (base_admit, base_defer);
    }
    let eff_rate = admit_rate.clamp(0.0, 1.0);
    let n = queue_len as f64;
    let alpha = (eff_rate * n + 1.0).max(1.0);
    let beta = ((1.0 - eff_rate) * n + 1.0).max(1.0);
    let sample = stream.next_beta_f64(alpha, beta);
    // Target healthy admit band ~[0.18, 0.45]; nudge admit threshold within ±0.04.
    let shift = ((sample - 0.30) * 0.12).clamp(-0.04, 0.04);
    let admit = (base_admit + shift).clamp(0.45, 0.85);
    let defer = base_defer.min(admit - 0.12).clamp(0.20, admit - 0.12);
    (admit, defer)
}

// ============================================================================
// Stratified 2D Latin-Hypercube Sampling & Anytime Hoeffding / SPRT Racing
// ============================================================================

/// Generates `k` stratified 2D Latin-Hypercube samples inside `[x_lo, x_hi] × [y_lo, y_hi]`.
pub fn sample_lhs_2d(
    k: usize,
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    stream: &mut DeepEntropyStream,
) -> Vec<(f64, f64)> {
    if k == 0 {
        return Vec::new();
    }
    let x0 = x_lo.min(x_hi);
    let x1 = x_lo.max(x_hi);
    let y0 = y_lo.min(y_hi);
    let y1 = y_lo.max(y_hi);
    let dx = (x1 - x0) / (k as f64);
    let dy = (y1 - y0) / (k as f64);

    let mut perm_y: Vec<usize> = (0..k).collect();
    for i in (1..k).rev() {
        let j = stream.next_usize(i + 1);
        perm_y.swap(i, j);
    }

    let mut out = Vec::with_capacity(k);
    for (i, &py) in perm_y.iter().enumerate() {
        let ux = stream.next_f64_unit();
        let uy = stream.next_f64_unit();
        let x = x0 + ((i as f64) + ux) * dx;
        let y = y0 + ((py as f64) + uy) * dy;
        out.push((x, y));
    }
    out
}

/// Early-stopping verdict for an Anytime Hoeffding race.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SprtVerdict {
    Continue,
    RejectEarly,
    AcceptEarly,
}

/// Anytime Hoeffding confidence-bound racer for early-stopping dominated candidates.
#[derive(Clone, Debug)]
pub struct HoeffdingRace {
    n: usize,
    sum: f64,
    sum_sq: f64,
    baseline: f64,
    span: f64,
    delta: f64,
}

impl HoeffdingRace {
    pub fn new(baseline: f64, span: f64, delta: f64) -> Self {
        Self {
            n: 0,
            sum: 0.0,
            sum_sq: 0.0,
            baseline,
            span: span.abs().max(1e-6),
            delta: delta.clamp(1e-6, 0.25),
        }
    }

    pub fn observe(&mut self, val: f64) -> SprtVerdict {
        let v = if val.is_finite() { val } else { 0.0 };
        self.n = self.n.saturating_add(1);
        self.sum += v;
        self.sum_sq += v * v;
        if self.n < 8 {
            return SprtVerdict::Continue;
        }
        let nf = self.n as f64;
        let mean = self.sum / nf;
        let rad = self.span * ((2.0 / self.delta).ln() / (2.0 * nf)).sqrt();
        if mean + rad < self.baseline {
            SprtVerdict::RejectEarly
        } else if mean - rad > self.baseline * 1.02 {
            SprtVerdict::AcceptEarly
        } else {
            SprtVerdict::Continue
        }
    }

    pub fn count(&self) -> usize {
        self.n
    }

    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / (self.n as f64)
        }
    }
}

// ============================================================================
// Durable Mission Thompson Bandit (80% Yield/ms Thompson + 20% RR Floor)
// ============================================================================

#[derive(Clone, Debug)]
pub struct MissionBanditArm {
    pub id: String,
    pub alpha: f64,
    pub beta: f64,
    pub avg_ms: f64,
    pub pulls: u64,
}

#[derive(Clone, Debug, Default)]
pub struct MissionBanditState {
    pub arms: Vec<MissionBanditArm>,
    pub updated_ts: u64,
}

pub fn mission_bandit_path(ws: &Path) -> PathBuf {
    ws.join(MISSION_BANDIT_REL)
}

impl MissionBanditState {
    pub fn load_or_default(ws: &Path) -> Self {
        let path = mission_bandit_path(ws);
        let Some((txt, _)) = read_text_with_backup(&path, "DCMB6|") else {
            return Self::default();
        };
        Self::parse(&txt)
    }

    pub fn save(&mut self, ws: &Path) -> Result<(), String> {
        self.updated_ts = now_secs();
        let path = mission_bandit_path(ws);
        let body = self.serialize();
        write_durable_with_backup(&path, body.as_bytes())
    }

    pub fn serialize(&self) -> String {
        let mut lines = Vec::with_capacity(self.arms.len() + 1);
        lines.push(format!("DCMB6|ts={}|arms={}", self.updated_ts, self.arms.len()));
        for a in &self.arms {
            lines.push(format!(
                "ARM|id={}|a={:.4}|b={:.4}|ms={:.3}|pulls={}",
                sanitize_field(&a.id),
                a.alpha.clamp(0.5, 500.0),
                a.beta.clamp(0.5, 500.0),
                a.avg_ms.clamp(0.1, 60_000.0),
                a.pulls
            ));
        }
        lines.join("\n") + "\n"
    }

    pub fn parse(txt: &str) -> Self {
        let mut st = Self::default();
        for line in txt.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("DCMB6|") {
                for kv in rest.split('|') {
                    if let Some(("ts", v)) = kv.split_once('=') {
                        st.updated_ts = v.parse().unwrap_or(0);
                    }
                }
            } else if let Some(rest) = t.strip_prefix("ARM|") {
                let mut arm = MissionBanditArm {
                    id: String::new(),
                    alpha: 1.0,
                    beta: 1.0,
                    avg_ms: 10.0,
                    pulls: 0,
                };
                for kv in rest.split('|') {
                    if let Some((k, v)) = kv.split_once('=') {
                        match k {
                            "id" => arm.id = v.to_string(),
                            "a" => arm.alpha = v.parse::<f64>().unwrap_or(1.0).clamp(0.5, 500.0),
                            "b" => arm.beta = v.parse::<f64>().unwrap_or(1.0).clamp(0.5, 500.0),
                            "ms" => arm.avg_ms = v.parse::<f64>().unwrap_or(10.0).clamp(0.1, 60_000.0),
                            "pulls" => arm.pulls = v.parse().unwrap_or(0),
                            _ => {}
                        }
                    }
                }
                if !arm.id.is_empty() {
                    st.arms.push(arm);
                }
            }
        }
        st
    }

    pub fn record_outcome(&mut self, id: &str, yielded_good: bool, elapsed_ms: f64) {
        let ms = if elapsed_ms.is_finite() {
            elapsed_ms.clamp(0.1, 60_000.0)
        } else {
            10.0
        };
        if let Some(arm) = self.arms.iter_mut().find(|a| a.id == id) {
            // Mild exponential decay so bandit adapts to non-stationary mission yields.
            arm.alpha = (arm.alpha * 0.98).max(0.5);
            arm.beta = (arm.beta * 0.98).max(0.5);
            if yielded_good {
                arm.alpha = (arm.alpha + 1.0).min(500.0);
            } else {
                arm.beta = (arm.beta + 1.0).min(500.0);
            }
            arm.avg_ms = 0.80 * arm.avg_ms + 0.20 * ms;
            arm.pulls = arm.pulls.saturating_add(1);
        } else {
            self.arms.push(MissionBanditArm {
                id: id.to_string(),
                alpha: if yielded_good { 2.0 } else { 1.0 },
                beta: if yielded_good { 1.0 } else { 2.0 },
                avg_ms: ms,
                pulls: 1,
            });
        }
    }

    /// Selects an eligible mission index using 80% Beta-Thompson yield/sqrt(ms)
    /// and a 20% guaranteed round-robin floor (every 5th step) so no mission starves.
    pub fn select_mission_thompson(
        &self,
        eligible: &[(usize, &str)],
        rr_fallback_idx: usize,
        step_num: usize,
        stream: &mut DeepEntropyStream,
    ) -> usize {
        if eligible.is_empty() {
            return rr_fallback_idx;
        }
        if step_num.is_multiple_of(5) || eligible.len() == 1 {
            return eligible
                .iter()
                .find(|(i, _)| *i == rr_fallback_idx)
                .map(|(i, _)| *i)
                .unwrap_or(eligible[0].0);
        }
        let mut best_idx = eligible[0].0;
        let mut best_score = f64::NEG_INFINITY;
        for &(idx, id) in eligible {
            let (alpha, beta, avg_ms) = match self.arms.iter().find(|a| a.id == id) {
                Some(a) => (a.alpha, a.beta, a.avg_ms),
                None => (1.5, 1.0, 10.0), // mild optimistic prior for unseen missions
            };
            let theta = stream.next_beta_f64(alpha, beta);
            let score = theta / avg_ms.max(1.0).sqrt();
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        best_idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirichlet_possm_and_spsa_work_correctly() {
        let mut stream = DeepEntropyStream::from_seed_bytes([0x21; 32], "cw_stoch_t", false);
        let d = cw_sample_dirichlet_16(&mut stream, 0.35);
        let sum: f32 = d.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        assert!(d.iter().all(|&v| v >= 0.0));

        let mixed = cw_mix_dirichlet_priors(&[1.0 / 16.0; 16], 0.25, &mut stream);
        let msum: f32 = mixed.iter().sum();
        assert!((msum - 1.0).abs() < 1e-4);

        let mut s0 = [0.5_f32; 64];
        let mut s1 = [0.5_f32; 64];
        let pre_cos = cw_possm_orthogonalize_pair(&mut s0, &mut s1, 0);
        assert!(pre_cos > 0.99);
        let dot: f32 = s0.iter().zip(&s1).map(|(a, b)| a * b).sum();
        let n0 = s0.iter().map(|a| a * a).sum::<f32>().sqrt();
        let n1 = s1.iter().map(|a| a * a).sum::<f32>().sqrt();
        let post_cos = dot / (n0 * n1).max(1e-6);
        assert!(post_cos < pre_cos, "expected POSSM to reduce cosine: {} vs {}", post_cos, pre_cos);

        let mut v = [0.0_f32; 16];
        cw_rademacher_spsa_escape(&mut stream, &mut v, 0.03);
        assert!(v.iter().all(|x| (x.abs() - 0.03).abs() < 1e-5));
    }

    #[test]
    fn sqrt_rls_and_adaptive_thresholds_converge() {
        let mut w = [0.2_f64; 8];
        let mut b = -1.0_f64;
        let f = [1.0, 0.5, 0.8, 0.6, 0.4, 0.9, 0.7, 0.3];
        let mut p_first = 0.0;
        let mut p_last = 0.0;
        for step in 0..10 {
            let (pb, pa) = pipe_sqrt_rls_update(&mut w, &mut b, &f, 1.0, 0.25, 0.97, -6.0, 6.0);
            if step == 0 {
                p_first = pb;
            }
            p_last = pa;
        }
        assert!(p_last > p_first);

        let mut stream = DeepEntropyStream::from_seed_bytes([0x33; 32], "pipe_t", false);
        let (pm, pt) = pipe_thompson_calibrated_score(&w, b, 0.15, &f, &mut stream);
        assert!((pt - pm).abs() <= 0.0251);
        let (adm, def) = pipe_adaptive_thresholds(0.62, 0.42, 0.10, 24, &mut stream);
        assert!((0.58..=0.66).contains(&adm));
        assert!(def <= adm - 0.12);
    }

    #[test]
    fn lhs_covers_all_strata_and_hoeffding_stops_early() {
        let mut stream = DeepEntropyStream::from_seed_bytes([0x55; 32], "lhs_t", false);
        let k = 16usize;
        let pts = sample_lhs_2d(k, 0.0, 16.0, 10.0, 26.0, &mut stream);
        assert_eq!(pts.len(), k);
        let mut xs = vec![false; k];
        let mut ys = vec![false; k];
        for (x, y) in pts {
            xs[(x.floor() as usize).min(k - 1)] = true;
            ys[((y - 10.0).floor() as usize).min(k - 1)] = true;
        }
        assert!(xs.into_iter().all(|b| b));
        assert!(ys.into_iter().all(|b| b));

        let mut lose_race = HoeffdingRace::new(1.0, 1.0, 0.05);
        let mut got_reject = false;
        for _ in 0..80 {
            if lose_race.observe(0.1) == SprtVerdict::RejectEarly {
                got_reject = true;
                break;
            }
        }
        assert!(got_reject && lose_race.count() < 80);

        let mut win_race = HoeffdingRace::new(0.5, 1.0, 0.05);
        let mut got_accept = false;
        for _ in 0..80 {
            if win_race.observe(1.4) == SprtVerdict::AcceptEarly {
                got_accept = true;
                break;
            }
        }
        assert!(got_accept && win_race.count() < 80);
    }

    #[test]
    fn mission_bandit_prefers_winner_with_rr_floor_and_roundtrips() {
        let mut st = MissionBanditState::default();
        for _ in 0..25 {
            st.record_outcome("winner", true, 5.0);
            st.record_outcome("loser", false, 20.0);
        }
        let mut stream = DeepEntropyStream::from_seed_bytes([0x66; 32], "mb_t", false);
        let elig = [(0usize, "winner"), (1usize, "loser")];
        let mut win_picks = 0usize;
        for step in 1..=20 {
            let pick = st.select_mission_thompson(&elig, 1, step, &mut stream);
            if step % 5 == 0 {
                assert_eq!(pick, 1, "RR floor must pick fallback index on step {}", step);
            } else if pick == 0 {
                win_picks += 1;
            }
        }
        assert!(win_picks >= 14, "expected winner >=14/16, got {}", win_picks);

        let raw = st.serialize();
        let parsed = MissionBanditState::parse(&raw);
        assert_eq!(parsed.arms.len(), 2);
        assert_eq!(parsed.arms[0].id, "winner");
    }
}
