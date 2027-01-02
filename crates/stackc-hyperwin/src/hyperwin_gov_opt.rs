//! HyperWin Governor Phase 1 Leaf: Persistent SPD `SqrtRlsLinUcb<8>` + Thompson Exploration,
//! Dirty-Policy Diff Cache, Rademacher JL + CUSUM Slow-Leak Watchdog, 32-Particle Thermal Filter,
//! Contextual MPV Tier Bandit, and `ChromaSAT` Parallel Boot Wave Planner.
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Acyclic leaf inside `stackc-hyperwin` (`fan_out = 0` inside `stackc-hyperwin`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use stackc::altbt_swar::BalTrit64;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{now_secs, read_text_with_backup, write_durable_with_backup};
use stackc::deep_neuro_math::{verify_and_schedule_batch, SqrtRlsLinUcb, SymbolicBatchOp};
use stackc_lm::deep_mem_lsh::{init_rademacher_jl_matrix, CountMinSketch4x256};

// ============================================================================
// 1. Persistent SPD SqrtRlsLinUcb<8> Store & Bounded Thompson Exploration
// ============================================================================

/// Returns durable persistence path for a named HyperWin Governor SPD bandit state.
pub fn gov_bandit_path(name: &str) -> PathBuf {
    let base = std::env::var("LOCALAPPDATA")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("HyperWinGovernor")
        .join(format!("gov_bandit_{}.state", name))
}

fn serialize_sqrt_rls(rls: &SqrtRlsLinUcb<8>) -> String {
    let w: Vec<String> = rls.weights.iter().map(|v| format!("{:.6}", v)).collect();
    let d: Vec<String> = rls.d.iter().map(|v| format!("{:.6}", v)).collect();
    let mut u_vals = Vec::with_capacity(28);
    for (r, row) in rls.u.iter().enumerate() {
        for &val in row.iter().skip(r + 1) {
            u_vals.push(format!("{:.6}", val));
        }
    }
    format!(
        "HWGB1|ts={}|b={:.6}|lam={:.6}|upd={}|w={}|d={}|u={}\n",
        now_secs(),
        rls.bias,
        rls.lambda,
        rls.updates,
        w.join(","),
        d.join(","),
        u_vals.join(",")
    )
}

fn parse_sqrt_rls(
    raw: &str,
    default_w: [f64; 8],
    default_b: f64,
    init_diag: f64,
    lambda: f64,
) -> SqrtRlsLinUcb<8> {
    let mut rls = SqrtRlsLinUcb::<8>::new(default_w, default_b, init_diag, lambda);
    let Some(rest) = raw.lines().next().and_then(|l| l.trim().strip_prefix("HWGB1|")) else {
        return rls;
    };
    for kv in rest.split('|') {
        let Some((k, v)) = kv.split_once('=') else { continue };
        match k {
            "b" => {
                if let Ok(b) = v.parse::<f64>() {
                    if b.is_finite() {
                        rls.bias = b.clamp(-6.0, 6.0);
                    }
                }
            }
            "lam" => {
                if let Ok(l) = v.parse::<f64>() {
                    if l.is_finite() {
                        rls.lambda = l.clamp(0.85, 0.9999);
                    }
                }
            }
            "upd" => {
                if let Ok(u) = v.parse::<usize>() {
                    rls.updates = u;
                }
            }
            "w" => {
                for (slot, tok) in rls.weights.iter_mut().zip(v.split(',')) {
                    if let Ok(wv) = tok.parse::<f64>() {
                        if wv.is_finite() {
                            *slot = wv.clamp(-8.0, 8.0);
                        }
                    }
                }
            }
            "d" => {
                for (slot, tok) in rls.d.iter_mut().zip(v.split(',')) {
                    if let Ok(dv) = tok.parse::<f64>() {
                        if dv.is_finite() {
                            *slot = dv.clamp(1e-4, 10.0);
                        }
                    }
                }
            }
            "u" => {
                let mut it = v.split(',');
                for (r, row) in rls.u.iter_mut().enumerate() {
                    row[r] = 1.0;
                    for cell in row.iter_mut().skip(r + 1) {
                        if let Some(tok) = it.next() {
                            if let Ok(uv) = tok.parse::<f64>() {
                                if uv.is_finite() {
                                    *cell = uv.clamp(-8.0, 8.0);
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    rls
}

/// Loads a durable SPD `SqrtRlsLinUcb<8>` from disk or initializes a fresh one.
pub fn load_or_init_gov_rls(
    name: &str,
    default_w: [f64; 8],
    default_b: f64,
    init_diag: f64,
    lambda: f64,
) -> SqrtRlsLinUcb<8> {
    let path = gov_bandit_path(name);
    match read_text_with_backup(&path, "HWGB1|") {
        Some((txt, _)) => parse_sqrt_rls(&txt, default_w, default_b, init_diag, lambda),
        None => SqrtRlsLinUcb::<8>::new(default_w, default_b, init_diag, lambda),
    }
}

/// Persists an SPD `SqrtRlsLinUcb<8>` atomically with a `.bak` sibling.
pub fn save_gov_rls(name: &str, rls: &SqrtRlsLinUcb<8>) -> Result<(), String> {
    let path = gov_bandit_path(name);
    let body = serialize_sqrt_rls(rls);
    write_durable_with_backup(&path, body.as_bytes())
}

/// Computes `(prob, ucb, thompson_sample)` using bounded LHL Gaussian exploration.
pub fn gov_thompson_score(
    rls: &SqrtRlsLinUcb<8>,
    feat: &[f64; 8],
    alpha: f64,
    stream: &mut DeepEntropyStream,
) -> (f64, f64, f64) {
    let (prob, sigma, ucb) = rls.predict_with_ucb(feat, alpha);
    let z = stream.next_normal_f64().clamp(-2.0, 2.0);
    let ts = (prob + 0.25 * alpha.max(0.0) * sigma.max(0.0) * z).clamp(0.0, 1.0);
    (prob, ucb, ts)
}

static WATT_PACER_STATE: OnceLock<Mutex<(SqrtRlsLinUcb<8>, u64)>> = OnceLock::new();

/// Evaluates eligible (Pareto-optimal) GPU watt-knee arms with a persistent SPD `SqrtRlsLinUcb<8>`
/// + LHL Thompson sampling, updating the selected arm with `update_bierman` and persisting every 8 steps.
pub fn persistent_watt_pacer_step(
    arm_feats: &[[f64; 8]; 4],
    arm_targets: &[f64; 4],
    eligible: &[bool; 4],
    stream: &mut DeepEntropyStream,
) -> (usize, bool) {
    let mu = WATT_PACER_STATE.get_or_init(|| {
        let rls = load_or_init_gov_rls(
            "watt_pacer",
            [0.85, 0.70, 0.45, -0.55, 0.30, 0.25, -0.20, 0.15],
            0.15,
            0.40,
            0.96,
        );
        Mutex::new((rls, 0u64))
    });
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    let (ref mut rls, ref mut steps) = *g;
    let any_elig = eligible.iter().any(|&b| b);
    let mut best_idx = eligible.iter().position(|&b| b).unwrap_or(1);
    let mut best_score = f64::NEG_INFINITY;
    for (idx, feat) in arm_feats.iter().enumerate() {
        if any_elig && !eligible[idx] {
            continue;
        }
        let (_prob, ucb, ts) = gov_thompson_score(rls, feat, 0.20, stream);
        let blended = 0.70 * ucb + 0.30 * ts;
        if blended > best_score {
            best_score = blended;
            best_idx = idx;
        }
    }
    let _ = rls.update_bierman(&arm_feats[best_idx], arm_targets[best_idx].clamp(0.0, 1.0));
    *steps = steps.saturating_add(1);
    if steps.is_multiple_of(8) {
        let _ = save_gov_rls("watt_pacer", rls);
    }
    let diag_ok = rls.d.iter().all(|&v| v > 0.0 && v.is_finite());
    (best_idx, diag_ok)
}

// ============================================================================
// 2. Win32 Dirty-Policy Diff Cache (Cuts ~90% Redundant Syscalls)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppliedPolicyKey {
    pub mask: usize,
    pub eco: bool,
    pub priority: u32,
    pub mem_prio: u32,
}

#[derive(Clone, Debug, Default)]
pub struct ProcessPolicyDiffCache {
    applied_map: HashMap<u32, AppliedPolicyKey>,
    skipped: u64,
    reverified: u64,
    applied: u64,
}

impl ProcessPolicyDiffCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if `pid`'s policy is unseen or changed, or on an 8% LHL audit sample.
    pub fn should_apply(
        &mut self,
        pid: u32,
        key: AppliedPolicyKey,
        stream: &mut DeepEntropyStream,
    ) -> bool {
        match self.applied_map.get(&pid) {
            Some(&prev) if prev == key => {
                if stream.next_f64_unit() < 0.08 {
                    self.reverified = self.reverified.saturating_add(1);
                    true
                } else {
                    self.skipped = self.skipped.saturating_add(1);
                    false
                }
            }
            _ => true,
        }
    }

    pub fn record_applied(&mut self, pid: u32, key: AppliedPolicyKey) {
        self.applied_map.insert(pid, key);
        self.applied = self.applied.saturating_add(1);
    }

    pub fn prune_dead(&mut self, live_pids: &[u32]) {
        if self.applied_map.len() > 256 {
            self.applied_map.retain(|pid, _| live_pids.contains(pid));
        }
    }

    pub fn clear(&mut self) {
        self.applied_map.clear();
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (self.applied, self.skipped, self.reverified)
    }
}

// ============================================================================
// 3. Rademacher JL Telemetry Sketch + Page-Hinkley CUSUM Slow-Leak Watchdog
// ============================================================================

#[derive(Clone, Debug)]
pub struct JlCusumDriftEngine {
    proj64x16: Vec<f32>,
    cusum_map: HashMap<u32, (String, f64, f64, u32)>,
    growth_cms: CountMinSketch4x256,
}

impl Default for JlCusumDriftEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl JlCusumDriftEngine {
    pub fn new() -> Self {
        Self {
            proj64x16: init_rademacher_jl_matrix(64, 16, 1.0, "hw_drift_jl_v1"),
            cusum_map: HashMap::new(),
            growth_cms: CountMinSketch4x256::new(),
        }
    }

    /// Projects a 16-D system telemetry vector into a `BalTrit64` signature via Rademacher JL.
    pub fn project_telemetry_baltrit64(&self, feat16: &[f32; 16]) -> BalTrit64 {
        let mut out = [0.0_f32; 64];
        for (r, slot) in out.iter_mut().enumerate() {
            let base = r * 16;
            let mut acc = 0.0_f32;
            for (c, &fv) in feat16.iter().enumerate() {
                if fv.is_finite() {
                    acc += self.proj64x16[base + c] * fv;
                }
            }
            *slot = acc;
        }
        BalTrit64::from_f32_deadzone(&out, 0.12)
    }

    /// Tracks gradual monotonic RSS growth per PID using Page-Hinkley CUSUM + Count-Min Sketch.
    pub fn observe_rss_cusum(
        &mut self,
        pid: u32,
        name: &str,
        ram_mb: u64,
    ) -> Option<(String, u64, f64)> {
        let mb = ram_mb as f64;
        let ent = self
            .cusum_map
            .entry(pid)
            .or_insert_with(|| (name.to_string(), mb, 0.0, 0));
        ent.3 = ent.3.saturating_add(1);
        let delta = mb - ent.1 - 1.5;
        if delta > 0.0 {
            self.growth_cms.increment(pid as u64);
        }
        ent.2 = (ent.2 + delta).max(0.0);
        // Slow-moving baseline EMA lets sustained +2..5 MB/tick drift accumulate in CUSUM.
        ent.1 = 0.88 * ent.1 + 0.12 * mb;
        if ent.3 >= 5 && ent.2 >= 24.0 {
            Some((ent.0.clone(), ram_mb, ent.2))
        } else {
            None
        }
    }

    pub fn prune_pids(&mut self, live_pids: &[u32]) {
        if self.cusum_map.len() > 256 {
            self.cusum_map.retain(|pid, _| live_pids.contains(pid));
        }
    }
}

// ============================================================================
// 4. 32-Particle Bootstrap Thermal & VRAM Predictor
// ============================================================================

const PF_COUNT: usize = 32;

#[derive(Clone, Debug)]
pub struct ThermalParticleFilter {
    particles: [(f32, f32, f32); PF_COUNT], // (temp_c, slope_10s, vram_pct)
    weights: [f32; PF_COUNT],
    initialized: bool,
}

impl Default for ThermalParticleFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThermalParticleFilter {
    pub fn new() -> Self {
        Self {
            particles: [(45.0, 0.0, 20.0); PF_COUNT],
            weights: [1.0 / (PF_COUNT as f32); PF_COUNT],
            initialized: false,
        }
    }

    /// Updates the 32-particle thermal filter and returns `(est_temp_c, est_slope_10s, proj_15s_temp)`.
    pub fn update(
        &mut self,
        dt_secs: f32,
        obs_temp_c: f32,
        obs_vram_pct: f32,
        stream: &mut DeepEntropyStream,
    ) -> (f32, f32, f32) {
        if obs_temp_c <= 0.0 || !obs_temp_c.is_finite() {
            return (0.0, 0.0, 0.0);
        }
        let dt = dt_secs.clamp(0.25, 30.0);
        if !self.initialized {
            for p in &mut self.particles {
                let tn = (stream.next_normal_f64() as f32) * 0.8;
                let sn = (stream.next_normal_f64() as f32) * 0.4;
                *p = (obs_temp_c + tn, sn, obs_vram_pct);
            }
            self.weights = [1.0 / (PF_COUNT as f32); PF_COUNT];
            self.initialized = true;
            return (obs_temp_c, 0.0, obs_temp_c);
        }

        let mut w_sum = 0.0_f32;
        for (p, w) in self.particles.iter_mut().zip(self.weights.iter_mut()) {
            let t_noise = (stream.next_normal_f64() as f32) * 0.85;
            let s_noise = (stream.next_normal_f64() as f32) * 1.80;
            let v_noise = (stream.next_normal_f64() as f32) * 1.20;
            p.1 = (p.1 + s_noise).clamp(-10.0, 16.0);
            p.0 = (p.0 + p.1 * (dt / 10.0) + t_noise).clamp(20.0, 105.0);
            p.2 = (p.2 + v_noise).clamp(0.0, 100.0);

            let err_t = obs_temp_c - p.0;
            let err_v = obs_vram_pct - p.2;
            let ll = (-0.30 * err_t * err_t - 0.01 * err_v * err_v).clamp(-30.0, 0.0).exp();
            *w = (*w * ll).max(1e-9);
            w_sum += *w;
        }
        let inv_w = 1.0 / w_sum.max(1e-12);
        let mut ess_inv = 0.0_f32;
        for w in &mut self.weights {
            *w *= inv_w;
            ess_inv += *w * *w;
        }
        let ess = if ess_inv > 1e-12 { 1.0 / ess_inv } else { 0.0 };
        if ess < 16.0 {
            let step = 1.0 / (PF_COUNT as f32);
            let u0 = (stream.next_f64_unit() as f32) * step;
            let mut cdf = self.weights[0];
            let mut j = 0usize;
            let old = self.particles;
            for (i, slot) in self.particles.iter_mut().enumerate() {
                let u = u0 + (i as f32) * step;
                while u > cdf && j + 1 < PF_COUNT {
                    j += 1;
                    cdf += self.weights[j];
                }
                *slot = old[j];
            }
            self.weights = [step; PF_COUNT];
        }

        let mut est_t = 0.0_f32;
        let mut est_s = 0.0_f32;
        for (p, &w) in self.particles.iter().zip(self.weights.iter()) {
            est_t += p.0 * w;
            est_s += p.1 * w;
        }
        (est_t, est_s, (est_t + est_s * 1.5).clamp(20.0, 110.0))
    }
}

// ============================================================================
// 5. Contextual Thompson Tier Bandit (LiveMpvTierGovernor)
// ============================================================================

#[derive(Clone, Debug)]
pub struct MpvTierBandit {
    rls: SqrtRlsLinUcb<8>,
}

impl Default for MpvTierBandit {
    fn default() -> Self {
        Self::new()
    }
}

impl MpvTierBandit {
    pub fn new() -> Self {
        Self {
            rls: SqrtRlsLinUcb::<8>::new([0.75, 0.55, -0.45, -0.60, 0.30, 0.25, 0.15, 0.10], 0.10, 0.30, 0.96),
        }
    }

    pub fn evaluate_and_update(
        &mut self,
        feat: &[f64; 8],
        reward: f64,
        stream: &mut DeepEntropyStream,
    ) -> f32 {
        let (_p, _ucb, ts) = gov_thompson_score(&self.rls, feat, 0.20, stream);
        let _ = self.rls.update_bierman(feat, reward.clamp(0.0, 1.0));
        ts as f32
    }
}

// ============================================================================
// 6. ChromaSAT Parallel Boot Wave Planner
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct BootAuditWavePlan {
    pub color_verified: bool,
    pub wave_count: usize,
    pub elapsed_us: f64,
}

/// Verifies that `n_suites` disjoint read-only boot suites can safely execute in parallel waves.
pub fn plan_boot_audit_waves(n_suites: usize) -> BootAuditWavePlan {
    let n = n_suites.clamp(1, 16);
    let ops: Vec<SymbolicBatchOp> = (0..n)
        .map(|i| SymbolicBatchOp {
            op: format!("boot_suite_{}", i),
            est_vram_mb: 64,
            resource_mask: 1u32 << i,
            mutating: false,
            priority: 8.0,
        })
        .collect();
    let rep = verify_and_schedule_batch(&ops, 4096, &[]);
    BootAuditWavePlan {
        color_verified: rep.color_verified,
        wave_count: rep.wave_count,
        elapsed_us: rep.elapsed_us,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqrt_rls_serialize_parse_roundtrip() {
        let mut rls = SqrtRlsLinUcb::<8>::new([0.3; 8], -0.2, 0.4, 0.95);
        let _ = rls.update_bierman(&[1.0, 0.2, -0.3, 0.4, 0.5, 0.1, 0.8, 0.0], 0.9);
        let raw = serialize_sqrt_rls(&rls);
        let parsed = parse_sqrt_rls(&raw, [0.0; 8], 0.0, 0.5, 0.97);
        assert_eq!(parsed.updates, rls.updates);
        assert!((parsed.bias - rls.bias).abs() < 1e-4);
        assert!((parsed.weights[0] - rls.weights[0]).abs() < 1e-4);
        assert!(parsed.d.iter().all(|&v| v > 0.0));
    }

    #[test]
    fn policy_diff_cache_skips_unchanged_and_reapplies_on_delta() {
        let mut cache = ProcessPolicyDiffCache::new();
        let mut stream = DeepEntropyStream::from_seed_bytes([0x19; 32], "pdiff_t", false);
        let k1 = AppliedPolicyKey { mask: 0x0FF, eco: false, priority: 0x20, mem_prio: 5 };
        let k2 = AppliedPolicyKey { mask: 0xF00, eco: true, priority: 0x4000, mem_prio: 2 };
        assert!(cache.should_apply(101, k1, &mut stream));
        cache.record_applied(101, k1);
        let mut applies = 0usize;
        for _ in 0..200 {
            if cache.should_apply(101, k1, &mut stream) {
                applies += 1;
            }
        }
        assert!(applies < 40, "expected >80% skip rate, got {} applies / 200", applies);
        assert!(cache.should_apply(101, k2, &mut stream));
    }

    #[test]
    fn jl_cusum_detects_slow_rss_leak() {
        let mut eng = JlCusumDriftEngine::new();
        let sig = eng.project_telemetry_baltrit64(&[0.5; 16]);
        assert!(sig.active_count() > 0);
        let mut detected = false;
        for tick in 0..15u64 {
            if eng.observe_rss_cusum(42, "leaky.exe", 200 + tick * 4).is_some() {
                detected = true;
                break;
            }
        }
        assert!(detected, "CUSUM must detect sustained +4 MB/tick slow leak");
    }

    #[test]
    fn thermal_particle_filter_tracks_rising_ramp() {
        let mut pf = ThermalParticleFilter::new();
        let mut stream = DeepEntropyStream::from_seed_bytes([0x28; 32], "tpf_t", false);
        let mut last = (0.0, 0.0, 0.0);
        for i in 0..10 {
            last = pf.update(2.0, 50.0 + (i as f32) * 2.0, 45.0, &mut stream);
        }
        assert!(last.0 > 62.0 && last.0 < 72.0, "est_temp={:.2}", last.0);
        assert!(last.1 > 0.0, "expected positive slope on rising ramp, got {:.2}", last.1);
        assert!(last.2 > last.0);
    }

    #[test]
    fn chromasat_boot_wave_plan_authorizes_parallel() {
        let plan = plan_boot_audit_waves(8);
        assert!(plan.color_verified);
        assert_eq!(plan.wave_count, 1);
    }
}
