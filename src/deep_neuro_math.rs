//! Computational-Math Accelerator & Neuro-Symbolic Verification Core for Fast Decision Logic.
//!
//! Bridges `stackC`'s existing pure-Rust math engines into the sub-millisecond decision stack:
//! - Pillar A: Bit-parallel `W1.58A8` `BalTrit64Matrix` nonlinear decision head (`TernaryDecisionHead`),
//!   branchless 3-objective `SWAR21` Pareto culling, and `BalTrit64` semantic deduplication
//! - Pillar B: Bijective `asinh` conformal feature conditioning, 4-wide AVX2 4D Glome `S^3` manifold
//!   geodesics, `C^2` Hyper-Focal `smin` route blending, and confocal dual-pole exploit/explore geometry
//! - Pillar C: `HyperSAT` CDCL feasibility gate + minimal UNSAT-core repair + `ChromaSAT` (`color3`)
//!   verified conflict-free parallel wave scheduler (`verify_and_schedule_batch`)
//! - Pillar D: Second-order $O(D^2)$ Sherman-Morrison RLS online learner + calibrated LinUCB escalation
//! - Pillar E: Guan reflected alternating-radix Gray stepping + `Poly4` Snake L1 regime prior table
//! - Pillar F: End-to-end sub-millisecond closed-loop benchmark (`benchmark_neuro_decision_math`)

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub use crate::altbt_swar::{baltrit64_text_signature, BalTrit64};
use crate::altbt_swar::{
    baltrit64_gemv_w158a8_rows, gray_enc, ActBitPlanes64, BalTrit64Matrix,
};
use crate::color3::{solve_3color_edges, verify_coloring_edges_poly4_swar};
use crate::hf_tspline_core::hf_4d_glome_lift_4x_f32;
use crate::hyperfocal::{hf_asinh_fast_f32, hf_z_smin_blend_f32, pn_enc, pn_hyp_fwd_confocal};
use crate::hypersat::{enc_lit, solve_clauses, CdclSolver};
use crate::poly_swar::poly4_snake_enc;

/// Parses `key=a/b` metrics dynamically (e.g. `sae=25/25`, `rans=25/25`) and returns `true`
/// iff `b > 0 && a == b`. Eliminates hardcoded count drift across SAE expansions.
#[inline]
pub fn fraction_kv_all_clean(rest: &str, key: &str) -> bool {
    let Some(pos) = rest.find(key) else {
        return false;
    };
    let val = rest[pos + key.len()..]
        .split(['|', ';', ' ', '\t', '\r', '\n'])
        .next()
        .unwrap_or("");
    let Some((a_str, b_str)) = val.split_once('/') else {
        return false;
    };
    let a = a_str.trim().parse::<usize>().unwrap_or(0);
    let b = b_str.trim().parse::<usize>().unwrap_or(0);
    b > 0 && a == b
}

// ===========================================================================
// Pillar A: W1.58A8 Ternary Decision Head, SWAR21 Pareto Culling & Dedup
// ===========================================================================

/// Compact 2-layer `W1.58A8` (`16 x 64 -> 1`) ternary MLP residual head evaluated via
/// `BalTrit64Matrix` bit-plane `POPCNT`. Captures nonlinear pairwise feature interactions
/// at sub-microsecond latency.
#[derive(Clone, Debug)]
pub struct TernaryDecisionHead {
    pub hidden: BalTrit64Matrix,
    pub readout: BalTrit64,
    pub residual_scale: f64,
}

impl TernaryDecisionHead {
    /// Deterministic interaction-aware `16 x 64 -> 1` ternary initialization.
    pub fn new_default() -> Self {
        let mut trits = [0i8; 16 * 64];
        for r in 0..16usize {
            let i0 = r % 8;
            let i1 = (r * 3 + 1) % 8;
            for c in 0..64usize {
                let b_a = (c % 8) == i0;
                let b_b = (c / 8) == i1;
                let t = if b_a && b_b {
                    if r & 1 == 0 { 1 } else { -1 }
                } else if c % 8 == i0 && ((r + c) % 5 == 0) {
                    1
                } else if c / 8 == i1 && ((r + c) % 7 == 0) {
                    -1
                } else {
                    0
                };
                trits[r * 64 + c] = t;
            }
        }
        let mut out_trits = [0i8; 16];
        for (i, slot) in out_trits.iter_mut().enumerate() {
            *slot = if i % 3 == 0 { 1 } else if i % 3 == 1 { -1 } else { 1 };
        }
        Self {
            hidden: BalTrit64Matrix::from_trits_i8(16, 64, &trits),
            readout: BalTrit64::from_signs_i8(&out_trits),
            residual_scale: 0.35,
        }
    }

    fn encode_x64(x8: &[f64; 8]) -> [i8; 64] {
        let mut act = [0i8; 64];
        for i in 0..8usize {
            let xi = x8[i].clamp(-1.0, 1.0);
            for j in 0..8usize {
                let prod = if i == j {
                    xi
                } else {
                    xi * x8[j].clamp(-1.0, 1.0)
                };
                act[i * 8 + j] = (prod * 64.0).round().clamp(-127.0, 127.0) as i8;
            }
        }
        act
    }

    /// Evaluates the bounded nonlinear residual correction in `[-0.35, 0.35]`.
    pub fn eval_residual(&self, x8: &[f64; 8]) -> f64 {
        let act_i8 = Self::encode_x64(x8);
        let planes = ActBitPlanes64::from_i8(&act_i8);
        let mut hidden_raw = [0i32; 16];
        baltrit64_gemv_w158a8_rows(&self.hidden, 0, 16, &planes, &mut hidden_raw);
        let mut pos_h = 0u64;
        let mut neg_h = 0u64;
        for (r, &v) in hidden_raw.iter().enumerate() {
            if v > 48 {
                pos_h |= 1u64 << r;
            } else if v < -48 {
                neg_h |= 1u64 << r;
            }
        }
        let h_trit = BalTrit64::new(pos_h, neg_h);
        let score_i = h_trit.dot_i32(self.readout) as f64;
        let norm = (score_i / 8.0).clamp(-1.0, 1.0);
        norm * self.residual_scale
    }

    /// Updates active hidden/readout trits online from signed feedback error `err = target - pred`.
    pub fn update_from_outcome(&mut self, x8: &[f64; 8], err: f64) {
        if err.abs() < 0.04 {
            return;
        }
        let act_i8 = Self::encode_x64(x8);
        let planes = ActBitPlanes64::from_i8(&act_i8);
        let mut hidden_raw = [0i32; 16];
        baltrit64_gemv_w158a8_rows(&self.hidden, 0, 16, &planes, &mut hidden_raw);
        let desired_sign = err >= 0.0;
        let mut best_r = 0usize;
        let mut best_mag = -1i32;
        for (r, &v) in hidden_raw.iter().enumerate() {
            let m = v.abs();
            if m > best_mag {
                best_mag = m;
                best_r = r;
            }
        }
        let bit = 1u64 << best_r;
        let h_pos = hidden_raw[best_r] >= 0;
        let target_pos = desired_sign == h_pos;
        if target_pos {
            self.readout.pos |= bit;
            self.readout.neg &= !bit;
        } else {
            self.readout.neg |= bit;
            self.readout.pos &= !bit;
        }
    }
}

/// Packs 3 normalized objectives `[a, b, c] in [0, 1]^3` into 21-bit lanes `[0..21), [21..42), [42..63)`
/// (20 value bits + 1 zero guard bit per lane for borrow-free SWAR dominance checks).
#[inline]
pub fn swar21_pack_objectives(a: f64, b: f64, c: f64) -> u64 {
    const MAX_20: f64 = 1_048_575.0;
    let qa = (a.clamp(0.0, 1.0) * MAX_20).round() as u64;
    let qb = (b.clamp(0.0, 1.0) * MAX_20).round() as u64;
    let qc = (c.clamp(0.0, 1.0) * MAX_20).round() as u64;
    qa | (qb << 21) | (qc << 42)
}

/// Branchless 3-objective Pareto dominance in 64-bit SWAR arithmetic: returns `true` iff
/// `cand >= other` on all 3 lanes and strictly `>` on at least 1 lane.
#[inline]
pub fn swar21_dominates(cand: u64, other: u64) -> bool {
    const GUARD: u64 = (1u64 << 20) | (1u64 << 41) | (1u64 << 62);
    let ge_all = ((cand | GUARD).wrapping_sub(other & !GUARD) & GUARD) == GUARD;
    ge_all && cand != other
}

/// Computes non-dominated Pareto front flags across packed 3-objective `SWAR21` vectors.
pub fn swar21_pareto_nondominated(packed: &[u64]) -> Vec<bool> {
    let n = packed.len();
    let mut keep = vec![true; n];
    for i in 0..n {
        if !keep[i] {
            continue;
        }
        for j in 0..n {
            if i != j && keep[j] && swar21_dominates(packed[j], packed[i]) {
                keep[i] = false;
                break;
            }
        }
    }
    keep
}

/// Checks semantic similarity against prior `BalTrit64` signatures with zero sign conflict.
#[inline]
pub fn semantic_baltrit_duplicate(
    cand_sig: BalTrit64,
    seen: &[BalTrit64],
    cos_thresh: f32,
) -> Option<f32> {
    if cand_sig.active_count() < 14 {
        return None;
    }
    let mut best = 0.0_f32;
    for &prev in seen {
        if prev.active_count() >= 14 && cand_sig.sign_conflict_mask(prev).count_ones() <= 2 {
            let cos = cand_sig.cosine_f32(prev);
            if cos >= cos_thresh && cos > best {
                best = cos;
            }
        }
    }
    if best > 0.0 { Some(best) } else { None }
}

// ===========================================================================
// Pillar B: Hyper-Focal Conformal Geometry, S^3 Geodesics & Smooth-Min
// ===========================================================================

/// Bijective `asinh` conformal feature conditioner normalizing unbounded telemetry into `[-1, 1]`.
#[inline]
pub fn hf_conformal_warp_feat(x: f64, center: f64, focus: f32) -> f64 {
    let k = focus.abs().max(0.25);
    let denom = hf_asinh_fast_f32(k).max(1e-5);
    (hf_asinh_fast_f32(((x - center) as f32) * k) / denom).clamp(-1.0, 1.0) as f64
}

/// Lifts four 3D decision states into unit `S^3` Glome points via AVX2 4-wide conformal lift.
#[inline]
pub fn hf_glome_s3_lift_4x(pts: &[[f32; 3]; 4], focus: f32) -> [[f32; 4]; 4] {
    hf_4d_glome_lift_4x_f32(pts, [0.0, 0.0, 0.0], focus.abs().max(0.25))
}

/// Scale-free spherical geodesic similarity in `[0, 1]` on `S^3`.
#[inline]
pub fn hf_glome_geodesic_sim(a: [f32; 4], b: [f32; 4]) -> f32 {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let theta = dot.clamp(-1.0, 1.0).acos();
    (1.0 - theta * (1.0 / std::f32::consts::PI)).clamp(0.0, 1.0)
}

/// `C^2` Hyper-Focal smooth-min route score preventing hard threshold flapping at boundaries.
#[inline]
pub fn hf_smooth_route_score(
    quality: f32,
    vram_headroom: f32,
    latency_slack: f32,
    focus: f32,
) -> f32 {
    let f = focus.abs().max(0.35);
    let (m1, _) = hf_z_smin_blend_f32(quality.clamp(0.0, 1.0), vram_headroom.clamp(0.0, 1.0), 0.14, 1.25, f);
    let (m2, _) = hf_z_smin_blend_f32(m1, latency_slack.clamp(0.0, 1.0), 0.14, 1.25, f);
    m2.clamp(0.0, 1.0)
}

/// Confocal elliptic-hyperbolic projection pairing exploit utility with exploration uncertainty.
#[inline]
pub fn hf_confocal_exploit_explore(exploit: f64, explore: f64, ecc: f64) -> (f64, f64) {
    let a = (exploit.clamp(0.0, 1.0) * 15.0).round() as i64 + 1;
    let b = (explore.clamp(0.0, 1.0) * 15.0).round() as i64 + 1;
    let shell = a.max(b) + 3;
    let n = pn_enc(shell, a, b);
    pn_hyp_fwd_confocal(shell, n, ecc.clamp(0.2, 2.5), 0.5)
}

// ===========================================================================
// Pillar C: HyperSAT Verification, UNSAT-Core Repair & ChromaSAT Wave Schedule
// ===========================================================================

#[derive(Clone, Debug)]
pub struct SymbolicBatchOp {
    pub op: String,
    pub est_vram_mb: u32,
    pub resource_mask: u32,
    pub mutating: bool,
    pub priority: f64,
}

#[derive(Clone, Debug)]
pub struct SymbolicScheduleReport {
    pub sat_initial: bool,
    pub sat_final: bool,
    pub kept_indices: Vec<usize>,
    pub dropped_indices: Vec<usize>,
    pub unsat_core_mask: BalTrit64,
    pub waves: Vec<Vec<usize>>,
    pub wave_count: usize,
    pub color_verified: bool,
    pub elapsed_us: f64,
}

/// Classifies a `sc_top_runs` DSL op into resource bits (`0`: KB, `1`: GPU/AI, `2`: SAE,
/// `3`: arch/bug, `4`: engine/vision) and conservative VRAM estimate.
pub fn infer_symbolic_op_profile(op: &str, mutating: bool, priority: f64) -> SymbolicBatchOp {
    let low = op.trim().to_ascii_lowercase();
    let mut rmask = 0u32;
    let mut vram = 0u32;
    if low.contains("deep(") || low.contains("plan") || low.contains("scan") || low.contains("results") {
        rmask |= 1 << 0;
    }
    if low.contains("evolve") || low.contains("lm4") || low.contains("brains") || low.contains("coworker") {
        rmask |= (1 << 0) | (1 << 1);
        vram = if low.contains("bench") { 640 } else { 2200 };
    }
    if low.starts_with("a:") || low.contains("sae") {
        rmask |= 1 << 2;
    }
    if low.contains("arch") || low.contains("bug") {
        rmask |= 1 << 3;
    }
    if low.contains("ecstatica") || low.contains("hfvision") || low.contains("hfpart") {
        rmask |= 1 << 4;
        vram = vram.max(128);
    }
    if rmask == 0 {
        rmask = 1 << 0;
    }
    SymbolicBatchOp {
        op: op.trim().to_string(),
        est_vram_mb: vram,
        resource_mask: rmask,
        mutating,
        priority,
    }
}

fn build_selection_cdcl(
    ops: &[SymbolicBatchOp],
    vram_budget_mb: u32,
    hard_exclusivity_pairs: &[(usize, usize)],
) -> CdclSolver {
    let n = ops.len();
    let mut clauses: Vec<Vec<u32>> = Vec::with_capacity(n + hard_exclusivity_pairs.len());
    for (i, op) in ops.iter().enumerate() {
        if op.est_vram_mb > vram_budget_mb {
            clauses.push(vec![enc_lit(-((i + 1) as i32))]);
        }
    }
    for &(a, b) in hard_exclusivity_pairs {
        if a < n && b < n && a != b {
            clauses.push(vec![enc_lit(-((a + 1) as i32)), enc_lit(-((b + 1) as i32))]);
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if ops[i].est_vram_mb.saturating_add(ops[j].est_vram_mb) > vram_budget_mb
                && ops[i].est_vram_mb > 0
                && ops[j].est_vram_mb > 0
            {
                clauses.push(vec![enc_lit(-((i + 1) as i32)), enc_lit(-((j + 1) as i32))]);
            }
        }
    }
    let active_all = vec![true; n];
    CdclSolver::new(n, &clauses, &active_all)
}

fn solve_active_assumptions(solver: &mut CdclSolver, active: &[bool]) -> (bool, Vec<usize>) {
    let assumps: Vec<i32> = active
        .iter()
        .enumerate()
        .filter_map(|(i, &on)| if on { Some((i + 1) as i32) } else { None })
        .collect();
    if assumps.is_empty() {
        return (true, Vec::new());
    }
    let out = solver.solve_with_assumptions(&assumps, 512);
    let sat = out.verdict == "SAT";
    let core_idx: Vec<usize> = out
        .unsat_core
        .iter()
        .filter_map(|&l| {
            let v = l.unsigned_abs() as usize;
            if v > 0 && v <= active.len() { Some(v - 1) } else { None }
        })
        .collect();
    (sat, core_idx)
}

fn greedy_schedule_waves(k: usize, edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut colors = vec![usize::MAX; k];
    for u in 0..k {
        let mut used = [false; 64];
        for &(a, b) in edges {
            let nb = if a == u { Some(b) } else if b == u { Some(a) } else { None };
            if let Some(v) = nb {
                if colors[v] < 64 {
                    used[colors[v]] = true;
                }
            }
        }
        let mut c = 0usize;
        while c < 63 && used[c] {
            c += 1;
        }
        colors[u] = c;
    }
    let max_c = colors.iter().copied().max().unwrap_or(0);
    let mut waves = vec![Vec::new(); max_c + 1];
    for (u, &c) in colors.iter().enumerate() {
        waves[c].push(u);
    }
    waves
}

/// Runs `HyperSAT` CDCL feasibility + minimal UNSAT-core repair + `color3` parallel wave scheduling.
pub fn verify_and_schedule_batch(
    ops: &[SymbolicBatchOp],
    vram_budget_mb: u32,
    hard_exclusivity_pairs: &[(usize, usize)],
) -> SymbolicScheduleReport {
    let t0 = Instant::now();
    let n = ops.len();
    let mut active = vec![true; n];
    let mut solver = build_selection_cdcl(ops, vram_budget_mb, hard_exclusivity_pairs);
    let (sat_initial, mut core) = solve_active_assumptions(&mut solver, &active);
    let mut sat_final = sat_initial;
    let mut dropped = Vec::new();

    if !sat_initial && n > 0 {
        while !sat_final {
            let mut cands: Vec<usize> = core
                .iter()
                .copied()
                .filter(|&i| active[i])
                .collect();
            if cands.is_empty() {
                cands = (0..n).filter(|&i| active[i]).collect();
            }
            if cands.is_empty() {
                break;
            }
            cands.sort_by(|&a, &b| {
                let a_bad = if ops[a].est_vram_mb > vram_budget_mb { 0u8 } else { 1u8 };
                let b_bad = if ops[b].est_vram_mb > vram_budget_mb { 0u8 } else { 1u8 };
                a_bad
                    .cmp(&b_bad)
                    .then_with(|| ops[a].priority.total_cmp(&ops[b].priority))
                    .then_with(|| a.cmp(&b))
            });
            let drop_idx = cands[0];
            active[drop_idx] = false;
            dropped.push(drop_idx);
            let (ok_now, next_core) = solve_active_assumptions(&mut solver, &active);
            sat_final = ok_now;
            core = next_core;
        }
        if sat_final && dropped.len() > 1 {
            // Restore highest-priority dropped ops that remain SAT with the same persistent CdclSolver.
            let mut truly_dropped = Vec::with_capacity(dropped.len());
            for &idx in dropped.iter().rev() {
                active[idx] = true;
                if !solve_active_assumptions(&mut solver, &active).0 {
                    active[idx] = false;
                    truly_dropped.push(idx);
                }
            }
            truly_dropped.reverse();
            dropped = truly_dropped;
        }
    }

    let kept_indices: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
    let mut pos_mask = 0u64;
    let mut neg_mask = 0u64;
    for &i in &kept_indices {
        if i < 64 {
            pos_mask |= 1u64 << i;
        }
    }
    for &i in &dropped {
        if i < 64 {
            neg_mask |= 1u64 << i;
        }
    }
    let unsat_core_mask = BalTrit64::new(pos_mask, neg_mask);

    let k = kept_indices.len();
    let mut edges = Vec::new();
    for a in 0..k {
        for b in (a + 1)..k {
            let oa = &ops[kept_indices[a]];
            let ob = &ops[kept_indices[b]];
            let res_conflict = (oa.mutating || ob.mutating) && ((oa.resource_mask & ob.resource_mask) != 0);
            let vram_conflict = oa.est_vram_mb.saturating_add(ob.est_vram_mb) > vram_budget_mb;
            if res_conflict || vram_conflict {
                edges.push((a, b));
            }
        }
    }

    let mut waves_local = Vec::new();
    let mut color_verified = true;
    if k > 0 {
        let c3 = solve_3color_edges(k, &edges);
        if c3.ok && c3.colors.len() == k {
            let (_, conf, inv) = verify_coloring_edges_poly4_swar(k, &edges, &c3.colors);
            if conf == 0 && inv == 0 {
                let max_c = c3.colors.iter().copied().max().unwrap_or(0) as usize;
                waves_local = vec![Vec::new(); max_c + 1];
                for (u, &col) in c3.colors.iter().enumerate() {
                    waves_local[col as usize].push(u);
                }
            } else {
                color_verified = false;
            }
        } else {
            waves_local = greedy_schedule_waves(k, &edges);
        }
    }
    waves_local.retain(|w| !w.is_empty());
    let waves: Vec<Vec<usize>> = waves_local
        .into_iter()
        .map(|w| w.into_iter().map(|loc| kept_indices[loc]).collect())
        .collect();
    let wave_count = waves.len();

    SymbolicScheduleReport {
        sat_initial,
        sat_final,
        kept_indices,
        dropped_indices: dropped,
        unsat_core_mask,
        waves,
        wave_count,
        color_verified,
        elapsed_us: t0.elapsed().as_secs_f64() * 1_000_000.0,
    }
}

// ===========================================================================
// Pillar D: Sherman-Morrison RLS & Calibrated LinUCB Escalation
// ===========================================================================

#[inline]
fn udut_predict<const D: usize>(
    weights: &[f64; D],
    bias: f64,
    u: &[[f64; D]; D],
    d: &[f64; D],
    x: &[f64; D],
    alpha: f64,
) -> (f64, f64, f64) {
    let mut z = bias;
    let mut var = 0.0_f64;
    for (j, &xj) in x.iter().enumerate() {
        z += weights[j] * xj;
        let mut fj = xj;
        for (i, &xi) in x.iter().enumerate().take(j) {
            fj += u[i][j] * xi;
        }
        var += d[j] * fj * fj;
    }
    let prob = 1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp());
    let sigma = var.max(0.0).sqrt();
    let ucb = (prob + alpha.max(0.0) * sigma).clamp(0.0, 1.0);
    (prob, sigma, ucb)
}

/// Exact `O(D^2)` Bierman-Thornton `UDU^T` scalar measurement update returning `(kalman_k, alpha)`.
/// Guarantees `d[j] > 0` identically (unconditionally SPD).
#[inline]
fn udut_kalman_gain<const D: usize>(
    u: &mut [[f64; D]; D],
    d: &mut [f64; D],
    lambda: f64,
    x: &[f64; D],
) -> ([f64; D], f64) {
    let inv_lam = 1.0 / lambda;
    for dj in d.iter_mut() {
        *dj = (*dj * inv_lam).clamp(1e-8, 1e3);
    }
    let mut f = [0.0_f64; D];
    let mut g = [0.0_f64; D];
    for (j, &xj) in x.iter().enumerate() {
        let mut fj = xj;
        for (i, &xi) in x.iter().enumerate().take(j) {
            fj += u[i][j] * xi;
        }
        f[j] = fj;
        g[j] = d[j] * fj;
    }
    let mut alpha = 1.0 + g[0] * f[0];
    let mut k = [0.0_f64; D];
    d[0] = (d[0] / alpha).clamp(1e-8, 1e3);
    k[0] = g[0];
    for j in 1..D {
        let beta = alpha;
        alpha += g[j] * f[j];
        let lam_j = -f[j] / beta;
        d[j] = (d[j] * beta / alpha).clamp(1e-8, 1e3);
        let gj = g[j];
        for (i, ki) in k.iter_mut().enumerate().take(j) {
            let old_u = u[i][j];
            u[i][j] = old_u + *ki * lam_j;
            *ki += gj * old_u;
        }
        k[j] = gj;
    }
    (k, alpha)
}

/// Exact `O(D^2)` Recursive Least Squares backed by unconditionally SPD Bierman-Thornton
/// `UDU^T` factorization (`P = U * diag(D) * U^T`) with closed-form epistemic uncertainty
/// $\sigma(x) = \sqrt{(U^\top x)^\top D (U^\top x)}$ for LinUCB escalation.
#[derive(Clone, Debug)]
pub struct RlsLinUcb<const D: usize> {
    pub weights: [f64; D],
    pub bias: f64,
    pub u: [[f64; D]; D],
    pub d: [f64; D],
    pub lambda: f64,
    pub updates: usize,
}

impl<const D: usize> RlsLinUcb<D> {
    pub fn new(weights: [f64; D], bias: f64, init_diag: f64, lambda: f64) -> Self {
        let diag = init_diag.clamp(1e-3, 10.0);
        let mut u = [[0.0_f64; D]; D];
        for (i, row) in u.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Self {
            weights,
            bias,
            u,
            d: [diag; D],
            lambda: lambda.clamp(0.85, 0.999),
            updates: 0,
        }
    }

    /// Returns `(prob, sigma, ucb_score)` for feature vector `x`.
    pub fn predict_with_ucb(&self, x: &[f64; D], alpha: f64) -> (f64, f64, f64) {
        udut_predict(&self.weights, self.bias, &self.u, &self.d, x, alpha)
    }

    /// Applies one second-order Bierman-Thornton `UDU^T` update and returns `(p_before, p_after)`.
    pub fn update_sherman_morrison(&mut self, x: &[f64; D], target: f64) -> (f64, f64) {
        let (p_before, _, _) = self.predict_with_ucb(x, 0.0);
        let err = target.clamp(0.0, 1.0) - p_before;
        let (k, alpha) = udut_kalman_gain(&mut self.u, &mut self.d, self.lambda, x);
        let inv_a = 1.0 / alpha.max(1e-12);
        for (w, &ki) in self.weights.iter_mut().zip(k.iter()) {
            *w = (*w + (ki * inv_a) * err).clamp(-4.0, 4.0);
        }
        // `1 / alpha` is algebraically identical to `lambda / (lambda + x^T P x)`.
        let k_bias = inv_a.clamp(0.05, 0.95) * 0.35;
        self.bias = (self.bias + k_bias * err).clamp(-5.0, 5.0);
        self.updates = self.updates.saturating_add(1);
        let (p_after, _, _) = self.predict_with_ucb(x, 0.0);
        (p_before, p_after)
    }
}

/// Calibrated LinUCB gate deciding when local $O(1)$ confidence is too uncertain and should escalate.
#[inline]
pub fn should_escalate_to_llm(sigma: f64, prob: f64, sigma_thresh: f64) -> bool {
    let st = sigma_thresh.max(1e-4);
    sigma >= st || ((prob - 0.5).abs() < 0.12 && sigma >= st * 0.5)
}

// ===========================================================================
// Pillar E: Guan Gray Stepping & Poly4 Snake L1 Regime Prior Table
// ===========================================================================

/// Extracts balanced-ternary exploration step `{-1, 0, +1}` for `dim_idx` (`0..6`)
/// from `altbt_swar::gray_enc(2, ...)` so consecutive steps mutate strictly 1 coordinate.
#[inline]
pub fn guan_gray_trit_step(step: usize, dim_idx: usize) -> i8 {
    let g = gray_enc(2, (step % 216) as i64) as u64;
    let d = dim_idx % 6;
    let mut rem = g;
    for pos in 0..=d {
        if (pos & 1) == 0 {
            let digit = (rem & 1) as u8;
            rem >>= 1;
            if pos == d {
                return if digit == 0 { -1 } else { 1 };
            }
        } else {
            let q = rem / 3;
            let digit = (rem - q * 3) as u8;
            rem = q;
            if pos == d {
                return (digit as i8) - 1;
            }
        }
    }
    0
}

/// 256-entry L1-resident lookup table indexed by fused order-4 `Poly4` Snake bijection.
#[derive(Clone, Debug)]
pub struct Poly4SnakePriorTable {
    pub slots: [f32; 256],
}

impl Default for Poly4SnakePriorTable {
    fn default() -> Self {
        Self { slots: [0.5_f32; 256] }
    }
}

impl Poly4SnakePriorTable {
    #[inline]
    pub fn slot_index(sub_id: usize, health_band: usize, gpu_band: usize, drift_band: usize) -> usize {
        let hi = poly4_snake_enc((sub_id & 3) as u8, (health_band & 3) as u8) as usize;
        let lo = poly4_snake_enc((gpu_band & 3) as u8, (drift_band & 3) as u8) as usize;
        (hi << 4) | lo
    }

    #[inline]
    pub fn get_smoothed(&self, sub_id: usize, health_band: usize, gpu_band: usize, drift_band: usize) -> f32 {
        let idx = Self::slot_index(sub_id, health_band, gpu_band, drift_band);
        let c = self.slots[idx];
        let prev = self.slots[idx.saturating_sub(1)];
        let next = self.slots[(idx + 1).min(255)];
        (0.60 * c + 0.20 * prev + 0.20 * next).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn record_prior_ema(
        &mut self,
        sub_id: usize,
        health_band: usize,
        gpu_band: usize,
        drift_band: usize,
        target: f32,
        alpha: f32,
    ) {
        let idx = Self::slot_index(sub_id, health_band, gpu_band, drift_band);
        let a = alpha.clamp(0.01, 0.90);
        self.slots[idx] = (self.slots[idx] * (1.0 - a) + target.clamp(0.0, 1.0) * a).clamp(0.0, 1.0);
    }
}

// ===========================================================================
// Pillar F: Unified Sub-Millisecond Benchmark (`benchmark_neuro_decision_math`)
// ===========================================================================

#[derive(Clone, Debug)]
pub struct NeuroDecisionBenchReport {
    pub encode_us: f64,
    pub rls_ucb_us: f64,
    pub ternary_mlp_us: f64,
    pub swar21_pareto_us: f64,
    pub sat_color_us: f64,
    pub total_us: f64,
    pub all_ok: bool,
    pub summary: String,
}

/// Benchmarks all 7 computational-math pillars (including Pillar G global-optimum engines)
/// in an end-to-end closed-loop decision pass.
pub fn benchmark_neuro_decision_math() -> NeuroDecisionBenchReport {
    let t_total = Instant::now();

    let t0 = Instant::now();
    let x8 = [
        hf_conformal_warp_feat(3.6, 1.5, 2.0),
        0.72,
        0.84,
        0.55,
        0.91,
        0.65,
        0.38,
        0.88,
    ];
    let pts = [
        [x8[0] as f32, x8[1] as f32, x8[2] as f32],
        [0.45, 0.80, 0.70],
        [-0.30, 0.25, 0.60],
        [0.10, 0.50, 0.90],
    ];
    let qs = hf_glome_s3_lift_4x(&pts, 0.85);
    let g_sim = hf_glome_geodesic_sim(qs[0], qs[1]);
    let norm2 = qs[0][0] * qs[0][0] + qs[0][1] * qs[0][1] + qs[0][2] * qs[0][2] + qs[0][3] * qs[0][3];
    let smooth_sc = hf_smooth_route_score(0.86, 0.78, 0.90, 1.25);
    let (cx, cy) = hf_confocal_exploit_explore(0.82, 0.35, 1.25);
    let encode_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

    let t1 = Instant::now();
    let mut rls = RlsLinUcb::new([0.6, 0.4, 0.7, 0.5, 0.3, 0.5, 0.4, 0.3], -1.8, 0.45, 0.97);
    let (p0, sigma0, _) = rls.predict_with_ucb(&x8, 0.35);
    let (pb, pa) = rls.update_sherman_morrison(&x8, 1.0);
    let (_, sigma1, _) = rls.predict_with_ucb(&x8, 0.35);
    let rls_ucb_us = t1.elapsed().as_secs_f64() * 1_000_000.0;

    let t2 = Instant::now();
    let mut head = TernaryDecisionHead::new_default();
    let res0 = head.eval_residual(&x8);
    head.update_from_outcome(&x8, 1.0 - p0);
    let mut prior = Poly4SnakePriorTable::default();
    prior.record_prior_ema(1, 3, 3, 1, pa as f32, 0.35);
    let _gstep = guan_gray_trit_step(7, 2);
    let ternary_mlp_us = t2.elapsed().as_secs_f64() * 1_000_000.0;

    let t3 = Instant::now();
    let packed = [
        swar21_pack_objectives(0.92, 0.88, 0.90),
        swar21_pack_objectives(0.60, 0.55, 0.50),
        swar21_pack_objectives(0.45, 0.95, 0.85),
        swar21_pack_objectives(0.30, 0.40, 0.25),
    ];
    let pareto = swar21_pareto_nondominated(&packed);
    let pareto_kept = pareto.iter().filter(|&&b| b).count();
    let swar21_pareto_us = t3.elapsed().as_secs_f64() * 1_000_000.0;

    let t4 = Instant::now();
    let ops = vec![
        infer_symbolic_op_profile("U:scan(fast)", false, 2.5),
        infer_symbolic_op_profile("U:evolve(step=1)", true, 3.8),
        infer_symbolic_op_profile("U:deep(brains_train)", true, 3.1),
        infer_symbolic_op_profile("A:audit(all)", false, 2.2),
    ];
    let sched = verify_and_schedule_batch(&ops, 3600, &[(1, 2)]);
    let sat_color_us = t4.elapsed().as_secs_f64() * 1_000_000.0;

    let t5 = Instant::now();
    let b_ranges = [(0.0, 1.0), (0.0, 1.0), (0.5, 0.5), (0.5, 0.5), (0.5, 0.5), (0.5, 0.5)];
    let mut arch = MultiBasinParetoArchive::new(6);
    let ba = [0.25, 0.72, 0.5, 0.5, 0.5, 0.5];
    let bb = [0.78, 0.30, 0.5, 0.5, 0.5, 0.5];
    arch.insert(ba, 72.0, [0.85, 0.55, 0.65], &b_ranges);
    arch.insert(bb, 71.0, [0.60, 0.92, 0.75], &b_ranges);
    let crossed = s3_geodesic_crossover_6d(&ba, &bb, &b_ranges, 0.5, 3);
    let ps = surrogate_prescreen_candidates_6d(&arch, &rls, &head, &crossed, &b_ranges, &[], 48, 3, 5);
    let bnb = certified_conic_branch_and_bound(&b_ranges, 2.2, 64, 0.015, |p| {
        let d_glob = (p[0] - 0.78).hypot(p[1] - 0.74);
        let d_loc = (p[0] - 0.22).hypot(p[1] - 0.26);
        let glob = 1.0 - 0.85 * d_glob;
        let loc = 0.76 - 0.70 * d_loc;
        glob.max(loc).clamp(0.0, 1.0)
    });
    let gopt_us = t5.elapsed().as_secs_f64() * 1_000_000.0;
    let arch_hv = arch.hypervolume();
    let bnb_ok = !ps.selected.is_empty() && bnb.best_score >= 0.96 && bnb.boxes_pruned > 0 && arch_hv > 0.0;

    let total_us = t_total.elapsed().as_secs_f64() * 1_000_000.0;
    let all_ok = (norm2 - 1.0).abs() < 1e-4
        && cx.is_finite()
        && cy.is_finite()
        && pa > pb
        && sigma1 < sigma0
        && res0.abs() <= 0.3501
        && g_sim > 0.4
        && smooth_sc > 0.5
        && pareto_kept == 2
        && !sched.sat_initial
        && sched.sat_final
        && sched.color_verified
        && sched.wave_count >= 1
        && bnb_ok;

    let summary = format!(
        "all_ok={}|total_us={:.2}|encode_us={:.2}|rls_us={:.2}|tmlp_us={:.2}|swar21_us={:.2}|sat_color_us={:.2}|rls={:.4}->{:.4}|sigma={:.4}->{:.4}|pareto={}/{}|waves={}|sat={}->{}|gopt_us={:.2}|bnb_prune={:.1}%|bnb_gap={:.4}|hv={:.4}",
        all_ok,
        total_us,
        encode_us,
        rls_ucb_us,
        ternary_mlp_us,
        swar21_pareto_us,
        sat_color_us,
        pb,
        pa,
        sigma0,
        sigma1,
        pareto_kept,
        packed.len(),
        sched.wave_count,
        sched.sat_initial,
        sched.sat_final,
        gopt_us,
        bnb.prune_pct,
        bnb.certified_gap,
        arch_hv
    );

    NeuroDecisionBenchReport {
        encode_us,
        rls_ucb_us,
        ternary_mlp_us,
        swar21_pareto_us,
        sat_color_us,
        total_us,
        all_ok,
        summary,
    }
}

// ===========================================================================
// Pillar G: Global-Optimum Search (Multi-Basin Pareto, S^3 Geodesic, Pre-Screen & Conic BnB)
// ===========================================================================

#[inline]
fn normalize_genes_6d(g: &[f64; 6], ranges: &[(f64, f64); 6]) -> [f64; 6] {
    let mut u = [0.0_f64; 6];
    for i in 0..6usize {
        let half = 0.5 * (ranges[i].1 - ranges[i].0);
        u[i] = if half > 1e-12 {
            ((g[i] - ranges[i].0) / half - 1.0).clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    u
}

#[inline]
fn denormalize_genes_6d(u: &[f64; 6], ranges: &[(f64, f64); 6]) -> [f64; 6] {
    let mut g = [0.0_f64; 6];
    for i in 0..6usize {
        let mid = 0.5 * (ranges[i].0 + ranges[i].1);
        let half = 0.5 * (ranges[i].1 - ranges[i].0);
        g[i] = (mid + u[i].clamp(-1.0, 1.0) * half).clamp(ranges[i].0, ranges[i].1);
    }
    g
}

/// Encodes a 6D parameter vector (linear + pairwise interactions + conformal features) into `BalTrit64`.
pub fn genome_to_baltrit64(g: &[f64; 6], ranges: &[(f64, f64); 6]) -> BalTrit64 {
    let u = normalize_genes_6d(g, ranges);
    let mut feat = [0.0_f32; 64];
    let mut k = 0usize;
    for &ui in &u {
        feat[k] = ui as f32;
        k += 1;
        feat[k] = hf_conformal_warp_feat(ui, 0.0, 1.6) as f32;
        k += 1;
        feat[k] = (ui * ui - 0.35) as f32;
        k += 1;
    }
    for i in 0..6usize {
        for j in (i + 1)..6usize {
            if k < 64 {
                feat[k] = (u[i] * u[j]) as f32;
                k += 1;
            }
            if k < 64 {
                feat[k] = ((u[i] - u[j]) * 0.7) as f32;
                k += 1;
            }
        }
    }
    while k < 64 {
        let i = k % 6;
        feat[k] = ((u[i] * 2.1 + u[(i + 2) % 6] * 1.3).sin()) as f32;
        k += 1;
    }
    BalTrit64::from_f32_deadzone(&feat, 0.12)
}

/// Maps a 6D genome into bounded 8D conformal features for `RlsLinUcb<8>` & `TernaryDecisionHead`.
pub fn genome_to_feat8(g: &[f64; 6], ranges: &[(f64, f64); 6]) -> [f64; 8] {
    let u = normalize_genes_6d(g, ranges);
    let mut x = [0.0_f64; 8];
    let mut sum_sq = 0.0_f64;
    for i in 0..6usize {
        x[i] = hf_conformal_warp_feat(u[i], 0.0, 1.4);
        sum_sq += u[i] * u[i];
    }
    let mut cross_sum = 0.0_f64;
    for i in 0..6usize {
        for j in (i + 1)..6usize {
            cross_sum += u[i] * u[j];
        }
    }
    x[6] = (cross_sum / 15.0).clamp(-1.0, 1.0);
    x[7] = ((sum_sq / 6.0).sqrt() * 2.0 - 1.0).clamp(-1.0, 1.0);
    x
}

#[derive(Clone, Debug)]
pub struct ParetoBasinEntry {
    pub genome: [f64; 6],
    pub score: f64,
    pub objectives: [f64; 3],
    pub swar_key: u64,
    pub trit_sig: BalTrit64,
}

/// Multi-basin archive keeping all `SWAR21` non-dominated stepping stones plus diverse elites.
#[derive(Clone, Debug)]
pub struct MultiBasinParetoArchive {
    pub entries: Vec<ParetoBasinEntry>,
    pub max_entries: usize,
}

impl MultiBasinParetoArchive {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries: max_entries.clamp(2, 12),
        }
    }

    pub fn insert(
        &mut self,
        genome: [f64; 6],
        score: f64,
        objectives: [f64; 3],
        ranges: &[(f64, f64); 6],
    ) -> bool {
        if !score.is_finite() {
            return false;
        }
        let swar_key = swar21_pack_objectives(objectives[0], objectives[1], objectives[2]);
        let trit_sig = genome_to_baltrit64(&genome, ranges);
        for existing in &mut self.entries {
            let near_sig = trit_sig.active_count() >= 10
                && existing.trit_sig.active_count() >= 10
                && trit_sig.cosine_f32(existing.trit_sig) >= 0.96
                && trit_sig.sign_conflict_mask(existing.trit_sig).count_ones() <= 1;
            let same_pt = existing
                .genome
                .iter()
                .zip(genome.iter())
                .zip(ranges.iter())
                .all(|((&ea, &ga), &(lo, hi))| (ea - ga).abs() <= (hi - lo).abs().max(1e-9) * 0.015);
            if near_sig || same_pt {
                if score > existing.score {
                    *existing = ParetoBasinEntry {
                        genome,
                        score,
                        objectives,
                        swar_key,
                        trit_sig,
                    };
                    return true;
                }
                return false;
            }
        }
        self.entries.push(ParetoBasinEntry {
            genome,
            score,
            objectives,
            swar_key,
            trit_sig,
        });
        let keys: Vec<u64> = self.entries.iter().map(|e| e.swar_key).collect();
        let nd_flags = swar21_pareto_nondominated(&keys);
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by(|&ia, &ib| {
            nd_flags[ib]
                .cmp(&nd_flags[ia])
                .then_with(|| self.entries[ib].score.total_cmp(&self.entries[ia].score))
        });
        order.truncate(self.max_entries);
        let mut next = Vec::with_capacity(order.len());
        for idx in order {
            next.push(self.entries[idx].clone());
        }
        next.sort_by(|a, b| b.score.total_cmp(&a.score));
        self.entries = next;
        true
    }

    /// Exact 3D dominated hypervolume of this multi-basin Pareto archive relative to `[0, 0, 0]`.
    pub fn hypervolume(&self) -> f64 {
        let pts: Vec<[f64; 3]> = self.entries.iter().map(|e| e.objectives).collect();
        crate::hf_linalg_ext::exact_hypervolume_3d(&pts, [0.0, 0.0, 0.0])
    }
}

/// Refines a 6D parameter vector using `O(D^2)` Cholesky CMA-ES (`crate::hf_linalg_ext`).
pub fn cma_es_refine_6d<F: Fn(&[f64; 6]) -> f64>(
    init: [f64; 6],
    ranges: &[(f64, f64); 6],
    gens: usize,
    lambda: usize,
    seed: u64,
    eval_maximize: F,
) -> ([f64; 6], f64) {
    let mut opt = crate::hf_linalg_ext::CmaEsOptimizer::new(normalize_genes_6d(&init, ranges).to_vec(), 0.35, seed);
    let mut best_g = init;
    let mut best_sc = eval_maximize(&init);
    for _ in 0..gens.max(1) {
        let pop = opt.sample_population(lambda.max(6));
        let mut scored: Vec<(f64, Vec<f64>, Vec<f64>)> = pop.into_iter().map(|(u, z)| {
            let mut u6 = [0.0_f64; 6];
            for i in 0..6 { u6[i] = u[i].clamp(-1.0, 1.0); }
            let g = denormalize_genes_6d(&u6, ranges);
            let sc = eval_maximize(&g);
            if sc > best_sc { best_sc = sc; best_g = g; }
            (sc, u6.to_vec(), z)
        }).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let ranked: Vec<(Vec<f64>, Vec<f64>)> = scored.into_iter().map(|(_, u, z)| (u, z)).collect();
        opt.update(&ranked);
    }
    (best_g, best_sc)
}

/// Unconditionally SPD Bierman-Thornton Square-Root `UDU^T` Recursive Least Squares (`P = U * diag(D) * U^T`).
/// Same `O(D^2)` complexity as Sherman-Morrison with zero covariance blowup or loss of positive-definiteness.
#[derive(Clone, Debug)]
pub struct SqrtRlsLinUcb<const D: usize> {
    pub weights: [f64; D],
    pub bias: f64,
    pub u: [[f64; D]; D], // unit upper triangular
    pub d: [f64; D],      // strictly positive diagonal
    pub lambda: f64,
    pub updates: usize,
}

impl<const D: usize> SqrtRlsLinUcb<D> {
    pub fn new(weights: [f64; D], bias: f64, init_diag: f64, lambda: f64) -> Self {
        let diag = init_diag.clamp(1e-3, 10.0);
        let mut u = [[0.0_f64; D]; D];
        for (i, row) in u.iter_mut().enumerate() { row[i] = 1.0; }
        Self { weights, bias, u, d: [diag; D], lambda: lambda.clamp(0.85, 0.9999), updates: 0 }
    }

    /// Computes `(prob, sigma, ucb_score)` where `var = (U^T x)^T D (U^T x) >= 0` identically.
    pub fn predict_with_ucb(&self, x: &[f64; D], alpha: f64) -> (f64, f64, f64) {
        udut_predict(&self.weights, self.bias, &self.u, &self.d, x, alpha)
    }

    /// Exact `O(D^2)` Bierman scalar measurement update with forgetting factor `lambda`.
    /// Mathematically guarantees `d[j] > 0` forever (strictly SPD).
    pub fn update_bierman(&mut self, x: &[f64; D], target: f64) -> (f64, f64) {
        let (p_before, _, _) = self.predict_with_ucb(x, 0.0);
        let err = target.clamp(0.0, 1.0) - p_before;
        let (k, alpha) = udut_kalman_gain(&mut self.u, &mut self.d, self.lambda, x);
        let inv_a = 1.0 / alpha.max(1e-12);
        for (w, &ki) in self.weights.iter_mut().zip(k.iter()) {
            *w = (*w + (ki * inv_a) * err).clamp(-8.0, 8.0);
        }
        self.bias = (self.bias + 0.08 * err).clamp(-6.0, 6.0);
        self.updates = self.updates.saturating_add(1);
        let (p_after, _, _) = self.predict_with_ucb(x, 0.0);
        (p_before, p_after)
    }
}

fn slerp_s3(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).clamp(-1.0, 1.0);
    let tc = t.clamp(0.0, 1.0);
    let mut out = if dot > 0.9992 {
        [
            a[0] + (b[0] - a[0]) * tc,
            a[1] + (b[1] - a[1]) * tc,
            a[2] + (b[2] - a[2]) * tc,
            a[3] + (b[3] - a[3]) * tc,
        ]
    } else if dot < -0.999 {
        // Near-antipodal basins route cleanly through the conformal origin [0, 0, 0, 1].
        let origin = [0.0_f32, 0.0, 0.0, 1.0];
        if tc <= 0.5 {
            return slerp_s3(a, origin, tc * 2.0);
        } else {
            return slerp_s3(origin, b, (tc - 0.5) * 2.0);
        }
    } else {
        let theta = dot.clamp(-0.999999, 0.999999).acos();
        let sin_t = theta.sin().max(1e-5);
        let wa = ((1.0 - tc) * theta).sin() / sin_t;
        let wb = (tc * theta).sin() / sin_t;
        [
            wa * a[0] + wb * b[0],
            wa * a[1] + wb * b[1],
            wa * a[2] + wb * b[2],
            wa * a[3] + wb * b[3],
        ]
    };
    let norm = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3])
        .sqrt()
        .max(1e-6);
    for v in &mut out {
        *v /= norm;
    }
    out
}

/// Bridges two 6D attractor basins along a 4D Glome `S^3` geodesic (`hf_glome_s3_lift_4x`) while
/// concentrating Guan Gray exploration along `BalTrit64::sign_conflict_mask` coordinates.
pub fn s3_geodesic_crossover_6d(
    a: &[f64; 6],
    b: &[f64; 6],
    ranges: &[(f64, f64); 6],
    t: f64,
    step_idx: usize,
) -> [f64; 6] {
    const FOCUS: f32 = 1.25;
    let ua = normalize_genes_6d(a, ranges);
    let ub = normalize_genes_6d(b, ranges);
    let pts = [
        [ua[0] as f32, ua[1] as f32, ua[2] as f32],
        [ub[0] as f32, ub[1] as f32, ub[2] as f32],
        [ua[3] as f32, ua[4] as f32, ua[5] as f32],
        [ub[3] as f32, ub[4] as f32, ub[5] as f32],
    ];
    let qs = hf_glome_s3_lift_4x(&pts, FOCUS);
    let tc = t.clamp(0.15, 0.85) as f32;
    let m0 = slerp_s3(qs[0], qs[1], tc);
    let m1 = slerp_s3(qs[2], qs[3], tc);
    let inv0 = (FOCUS as f64) / ((1.0 + m0[3]) as f64).max(0.08);
    let inv1 = (FOCUS as f64) / ((1.0 + m1[3]) as f64).max(0.08);
    let mut u_out = [
        (m0[0] as f64) * inv0,
        (m0[1] as f64) * inv0,
        (m0[2] as f64) * inv0,
        (m1[0] as f64) * inv1,
        (m1[1] as f64) * inv1,
        (m1[2] as f64) * inv1,
    ];
    let sig_a = genome_to_baltrit64(a, ranges);
    let sig_b = genome_to_baltrit64(b, ranges);
    let conflict = sig_a.sign_conflict_mask(sig_b);
    for (d, val) in u_out.iter_mut().enumerate() {
        let g_step = guan_gray_trit_step(step_idx + d, d) as f64;
        let jitter = if (conflict & (0b111u64 << (3 * d))) != 0 {
            0.14 * g_step
        } else {
            0.02 * g_step
        };
        *val = (*val + jitter).clamp(-1.0, 1.0);
    }
    denormalize_genes_6d(&u_out, ranges)
}

/// Checks genome finiteness, bounds, and CNF coupling constraints via `HyperSAT::solve_clauses`.
pub fn check_genome_sat_feasible(
    g: &[f64; 6],
    ranges: &[(f64, f64); 6],
    hard_couplings: &[(usize, usize, bool)],
) -> bool {
    for i in 0..6usize {
        let (lo, hi) = ranges[i];
        if !g[i].is_finite() || g[i] < lo - 1e-6 || g[i] > hi + 1e-6 {
            return false;
        }
    }
    if hard_couplings.is_empty() {
        return true;
    }
    let u = normalize_genes_6d(g, ranges);
    let mut clauses: Vec<Vec<i32>> = Vec::with_capacity(6 + hard_couplings.len());
    for (i, &ui) in u.iter().enumerate() {
        let var = (i + 1) as i32;
        clauses.push(vec![if ui > 0.55 { var } else { -var }]);
    }
    for &(a, b, forbid_both_high) in hard_couplings {
        if a < 6 && b < 6 && a != b {
            let va = (a + 1) as i32;
            let vb = (b + 1) as i32;
            if forbid_both_high {
                clauses.push(vec![-va, -vb]);
            } else {
                clauses.push(vec![va, vb]);
            }
        }
    }
    let out = solve_clauses(6, &clauses, "cdcl", false, 512);
    out.verdict == "SAT" && out.ok
}

#[derive(Clone, Debug)]
pub struct SurrogatePreScreenResult {
    pub selected: Vec<[f64; 6]>,
    pub total_proposed: usize,
    pub sat_pruned: usize,
    pub pareto_kept: usize,
    pub elapsed_us: f64,
}

/// Generates `pool_size` structured candidates (Guan Gray + confocal + `S^3` crossover), prunes
/// `HyperSAT`-infeasible points, ranks by `RlsLinUcb` + `TernaryDecisionHead` + `SWAR21` Pareto,
/// and returns `top_k` candidates in microseconds before spending millisecond real oracle calls.
#[allow(clippy::too_many_arguments)]
pub fn surrogate_prescreen_candidates_6d(
    archive: &MultiBasinParetoArchive,
    rls: &RlsLinUcb<8>,
    head: &TernaryDecisionHead,
    seed: &[f64; 6],
    ranges: &[(f64, f64); 6],
    hard_couplings: &[(usize, usize, bool)],
    pool_size: usize,
    top_k: usize,
    step_idx: usize,
) -> SurrogatePreScreenResult {
    let t0 = Instant::now();
    let n_pool = pool_size.clamp(8, 96);
    let mut pool: Vec<[f64; 6]> = Vec::with_capacity(n_pool);
    let mut arch_s3: Vec<[f32; 4]> = Vec::with_capacity(archive.entries.len());
    for entry in &archive.entries {
        let ue = normalize_genes_6d(&entry.genome, ranges);
        let q = hf_glome_s3_lift_4x(
            &[
                [ue[0] as f32, ue[1] as f32, ue[2] as f32],
                [ue[3] as f32, ue[4] as f32, ue[5] as f32],
                [0.0; 3],
                [0.0; 3],
            ],
            0.85,
        );
        arch_s3.push(q[0]);
    }

    for k in 0..n_pool {
        let base = if !archive.entries.is_empty() && k % 3 == 1 {
            &archive.entries[k % archive.entries.len()].genome
        } else {
            seed
        };
        let cand = if archive.entries.len() >= 2 && k % 4 == 2 {
            let ia = k % archive.entries.len();
            let ib = (ia + 1 + (k / archive.entries.len())) % archive.entries.len();
            let t_cross = 0.28 + 0.44 * (((k as f64) * 0.381_966).fract());
            s3_geodesic_crossover_6d(
                &archive.entries[ia].genome,
                &archive.entries[ib].genome,
                ranges,
                t_cross,
                step_idx + k,
            )
        } else {
            let mut u = normalize_genes_6d(base, ranges);
            let dim = (step_idx + k) % 6;
            let gs = guan_gray_trit_step(step_idx + k, dim) as f64;
            let (cx, cy) = hf_confocal_exploit_explore(
                ((k % 9) as f64) / 8.0,
                (((step_idx + k) % 7) as f64) / 6.0,
                1.35,
            );
            let scale = (0.34 / (1.0 + 0.04 * (k as f64))).clamp(0.06, 0.34);
            u[dim] = (u[dim] + gs * scale).clamp(-1.0, 1.0);
            let d2 = (dim + 2) % 6;
            let d3 = (dim + 4) % 6;
            u[d2] = (u[d2] + (cx.tanh()) * scale * 0.65).clamp(-1.0, 1.0);
            u[d3] = (u[d3] + (cy.tanh()) * scale * 0.65).clamp(-1.0, 1.0);
            denormalize_genes_6d(&u, ranges)
        };
        pool.push(cand);
    }

    struct ScoredCand {
        cand: [f64; 6],
        swar_key: u64,
        rank_score: f64,
    }

    let mut sat_pruned = 0usize;
    let mut feasible: Vec<ScoredCand> = Vec::with_capacity(pool.len());
    for cand in pool {
        if !check_genome_sat_feasible(&cand, ranges, hard_couplings) {
            sat_pruned += 1;
            continue;
        }
        let feat8 = genome_to_feat8(&cand, ranges);
        let (_mu, sigma, ucb) = rls.predict_with_ucb(&feat8, 0.55);
        let res = head.eval_residual(&feat8);
        let uc = normalize_genes_6d(&cand, ranges);
        let cq = hf_glome_s3_lift_4x(
            &[
                [uc[0] as f32, uc[1] as f32, uc[2] as f32],
                [0.0; 3],
                [0.0; 3],
                [0.0; 3],
            ],
            0.85,
        )[0];
        let div = if arch_s3.is_empty() {
            1.0
        } else {
            arch_s3
                .iter()
                .map(|&aq| (1.0 - hf_glome_geodesic_sim(cq, aq) as f64).clamp(0.0, 1.0))
                .fold(1.0_f64, f64::min)
        };
        let pred = (ucb + res).clamp(0.0, 1.0);
        let uncert = (sigma / 2.0).clamp(0.0, 1.0);
        let swar_key = swar21_pack_objectives(pred, uncert, div);
        feasible.push(ScoredCand {
            cand,
            swar_key,
            rank_score: pred + 0.15 * div,
        });
    }

    let keys: Vec<u64> = feasible.iter().map(|f| f.swar_key).collect();
    let nd = swar21_pareto_nondominated(&keys);
    let pareto_kept = nd.iter().filter(|&&b| b).count();
    let mut order: Vec<usize> = (0..feasible.len()).collect();
    order.sort_by(|&ia, &ib| {
        nd[ib]
            .cmp(&nd[ia])
            .then_with(|| feasible[ib].rank_score.total_cmp(&feasible[ia].rank_score))
    });

    let want = top_k.max(1);
    let mut selected: Vec<[f64; 6]> = Vec::with_capacity(want);
    for idx in order {
        let cand = feasible[idx].cand;
        let dup = selected.iter().any(|prev| {
            prev.iter()
                .zip(cand.iter())
                .zip(ranges.iter())
                .all(|((&p, &c), &(lo, hi))| (p - c).abs() <= (hi - lo).abs().max(1e-9) * 0.02)
        });
        if !dup {
            selected.push(cand);
            if selected.len() >= want {
                break;
            }
        }
    }
    if selected.is_empty() {
        selected.push(denormalize_genes_6d(&normalize_genes_6d(seed, ranges), ranges));
    }

    SurrogatePreScreenResult {
        selected,
        total_proposed: n_pool,
        sat_pruned,
        pareto_kept,
        elapsed_us: t0.elapsed().as_secs_f64() * 1_000_000.0,
    }
}

struct TrackGlobalOptState {
    archive: MultiBasinParetoArchive,
    rls: RlsLinUcb<8>,
    head: TernaryDecisionHead,
    best_seen: f64,
}

impl TrackGlobalOptState {
    fn new() -> Self {
        Self {
            archive: MultiBasinParetoArchive::new(6),
            rls: RlsLinUcb::new([0.15; 8], -0.25, 0.55, 0.96),
            head: TernaryDecisionHead::new_default(),
            best_seen: 0.0,
        }
    }
}

static GLOBAL_OPT_TRACKS: OnceLock<Mutex<HashMap<String, TrackGlobalOptState>>> = OnceLock::new();

fn global_opt_store() -> &'static Mutex<HashMap<String, TrackGlobalOptState>> {
    GLOBAL_OPT_TRACKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Proposes top `top_k` candidates for `track_id` from a microsecond multi-basin `S^3` +
/// `HyperSAT` + `RlsLinUcb` + `SWAR21` Pareto pre-screen over `pool_size` structured trials.
pub fn global_opt_propose_track_candidates(
    track_id: &str,
    seed: &[f64; 6],
    ranges: &[(f64, f64); 6],
    hard_couplings: &[(usize, usize, bool)],
    step_idx: usize,
    pool_size: usize,
    top_k: usize,
) -> Vec<[f64; 6]> {
    let Ok(mut map) = global_opt_store().lock() else {
        return vec![*seed];
    };
    if !map.contains_key(track_id) && map.len() >= 32 {
        if let Some(evict) = map.keys().next().cloned() {
            map.remove(&evict);
        }
    }
    let st = map
        .entry(track_id.to_string())
        .or_insert_with(TrackGlobalOptState::new);
    let mut selected = surrogate_prescreen_candidates_6d(
        &st.archive,
        &st.rls,
        &st.head,
        seed,
        ranges,
        hard_couplings,
        pool_size,
        top_k,
        step_idx,
    )
    .selected;
    if st.archive.entries.len() >= 3 && top_k >= 2 {
        let (elite, _) = cma_es_refine_6d(
            st.archive.entries[0].genome,
            ranges,
            2,
            8,
            (step_idx as u64).wrapping_add(1),
            |cand| {
                let f = genome_to_feat8(cand, ranges);
                let (_, _, ucb) = st.rls.predict_with_ucb(&f, 0.45);
                ucb + st.head.eval_residual(&f)
            },
        );
        if check_genome_sat_feasible(&elite, ranges, hard_couplings) {
            if selected.len() >= top_k {
                if let Some(last) = selected.last_mut() {
                    *last = elite;
                }
            } else {
                selected.push(elite);
            }
        }
    }
    selected
}

/// Records verified oracle feedback for `track_id` into `MultiBasinParetoArchive`, `RlsLinUcb`,
/// and `TernaryDecisionHead` so subsequent proposals focus around winning/conflicting basins.
pub fn global_opt_record_track_outcome(
    track_id: &str,
    genome: &[f64; 6],
    ranges: &[(f64, f64); 6],
    score: f64,
    objectives: [f64; 3],
) {
    if !score.is_finite() {
        return;
    }
    let Ok(mut map) = global_opt_store().lock() else {
        return;
    };
    if !map.contains_key(track_id) && map.len() >= 32 {
        if let Some(evict) = map.keys().next().cloned() {
            map.remove(&evict);
        }
    }
    let st = map
        .entry(track_id.to_string())
        .or_insert_with(TrackGlobalOptState::new);
    let score_norm = if st.best_seen > 1.0 {
        (score / (st.best_seen.max(100.0))).clamp(0.0, 1.0)
    } else {
        (score / 100.0).clamp(0.0, 1.0)
    };
    st.best_seen = st.best_seen.max(score);
    st.archive.insert(*genome, score, objectives, ranges);
    let feat8 = genome_to_feat8(genome, ranges);
    let (p_before, _) = st.rls.update_sherman_morrison(&feat8, score_norm);
    st.head.update_from_outcome(&feat8, score_norm - p_before);
}

#[derive(Clone, Debug)]
pub struct ConicBoxBound {
    pub lo: [f64; 6],
    pub hi: [f64; 6],
    pub center_score: f64,
    pub upper_bound: f64,
    pub depth: u8,
}

#[derive(Clone, Debug)]
pub struct ConicBnBReport {
    pub best_point: [f64; 6],
    pub best_score: f64,
    pub certified_gap: f64,
    pub boxes_evaluated: usize,
    pub boxes_pruned: usize,
    pub prune_pct: f64,
    pub elapsed_us: f64,
}

/// Certified Lipschitz Conic Branch-and-Bound solver over 6D boxes: prunes any sub-box whose
/// `center_score + L * normalized_radius <= best_score + tol`, returning the certified global gap.
pub fn certified_conic_branch_and_bound<F>(
    ranges: &[(f64, f64); 6],
    lipschitz_l: f64,
    max_evals: usize,
    tol: f64,
    mut eval_fn: F,
) -> ConicBnBReport
where
    F: FnMut(&[f64; 6]) -> f64,
{
    let t0 = Instant::now();
    let lip = lipschitz_l.max(1e-6);
    let eps = tol.max(0.0);
    let limit = max_evals.clamp(3, 512);
    let mut lo0 = [0.0_f64; 6];
    let mut hi0 = [0.0_f64; 6];
    let mut spans = [0.0_f64; 6];
    for i in 0..6usize {
        lo0[i] = ranges[i].0.min(ranges[i].1);
        hi0[i] = ranges[i].0.max(ranges[i].1);
        spans[i] = hi0[i] - lo0[i];
    }

    let make_box = |lo: [f64; 6], hi: [f64; 6], depth: u8, ef: &mut F| -> ([f64; 6], ConicBoxBound) {
        let mut mid = [0.0_f64; 6];
        let mut r2 = 0.0_f64;
        for i in 0..6usize {
            mid[i] = 0.5 * (lo[i] + hi[i]);
            if spans[i] > 1e-12 {
                let d_norm = (hi[i] - lo[i]) / spans[i];
                r2 += d_norm * d_norm;
            }
        }
        let radius = 0.5 * r2.sqrt();
        let sc = ef(&mid);
        let score = if sc.is_finite() { sc } else { f64::NEG_INFINITY };
        let b = ConicBoxBound {
            lo,
            hi,
            center_score: score,
            upper_bound: score + lip * radius,
            depth,
        };
        (mid, b)
    };

    let (mut best_point, root) = make_box(lo0, hi0, 0, &mut eval_fn);
    let mut best_score = root.center_score;
    let mut frontier = vec![root];
    let mut boxes_evaluated = 1usize;
    let mut boxes_pruned = 0usize;

    while !frontier.is_empty() && boxes_evaluated + 1 < limit {
        let mut best_i = 0usize;
        for i in 1..frontier.len() {
            if frontier[i].upper_bound > frontier[best_i].upper_bound {
                best_i = i;
            }
        }
        let cur = frontier.swap_remove(best_i);
        if cur.upper_bound <= best_score + eps {
            boxes_pruned += 1;
            continue;
        }
        let mut split_dim = None;
        let mut max_w = 0.0_f64;
        for (i, &sp) in spans.iter().enumerate() {
            if sp > 1e-12 {
                let w = (cur.hi[i] - cur.lo[i]) / sp;
                if w > max_w {
                    max_w = w;
                    split_dim = Some(i);
                }
            }
        }
        let Some(sd) = split_dim else {
            break;
        };
        if max_w < 1e-6 || cur.depth >= 20 {
            continue;
        }
        let cut = 0.5 * (cur.lo[sd] + cur.hi[sd]);
        let mut left_hi = cur.hi;
        left_hi[sd] = cut;
        let mut right_lo = cur.lo;
        right_lo[sd] = cut;

        for (clo, chi) in [(cur.lo, left_hi), (right_lo, cur.hi)] {
            let (pt, b) = make_box(clo, chi, cur.depth + 1, &mut eval_fn);
            boxes_evaluated += 1;
            if b.center_score > best_score {
                best_score = b.center_score;
                best_point = pt;
            }
            if b.upper_bound > best_score + eps {
                frontier.push(b);
            } else {
                boxes_pruned += 1;
            }
        }
        frontier.retain(|b| {
            if b.upper_bound <= best_score + eps {
                boxes_pruned += 1;
                false
            } else {
                true
            }
        });
    }

    let max_ub = frontier
        .iter()
        .map(|b| b.upper_bound)
        .fold(best_score, f64::max);
    let certified_gap = (max_ub - best_score).max(0.0);
    let total_seen = boxes_evaluated + boxes_pruned;
    let prune_pct = if total_seen > 0 {
        (boxes_pruned as f64) * 100.0 / (total_seen as f64)
    } else {
        0.0
    };
    ConicBnBReport {
        best_point,
        best_score,
        certified_gap,
        boxes_evaluated,
        boxes_pruned,
        prune_pct,
        elapsed_us: t0.elapsed().as_secs_f64() * 1_000_000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::altbt_swar::baltrit64_text_signature;

    #[test]
    fn test_ternary_decision_head_and_swar21_pareto_dominance() {
        let mut head = TernaryDecisionHead::new_default();
        let x = [0.85, 0.75, 0.65, 0.55, 0.90, 0.40, 0.30, 0.70];
        let r0 = head.eval_residual(&x);
        assert!(r0.abs() <= 0.3501);
        head.update_from_outcome(&x, 0.45);
        let r1 = head.eval_residual(&x);
        assert!(r1.abs() <= 0.3501);

        let objs = [
            swar21_pack_objectives(0.90, 0.85, 0.80),
            swar21_pack_objectives(0.50, 0.50, 0.50),
            swar21_pack_objectives(0.40, 0.95, 0.90),
            swar21_pack_objectives(0.35, 0.45, 0.40),
        ];
        assert!(swar21_dominates(objs[0], objs[1]));
        assert!(!swar21_dominates(objs[0], objs[2]));
        let front = swar21_pareto_nondominated(&objs);
        assert_eq!(front, vec![true, false, true, false]);

        let s1 = baltrit64_text_signature("audit ecstatica hyperfocal tspline architecture optimization");
        let s2 = baltrit64_text_signature("hyperfocal tspline ecstatica architecture audit optimization");
        let s3 = baltrit64_text_signature("chocolate banana cake recipe oven temperature");
        assert!(semantic_baltrit_duplicate(s2, &[s1], 0.86).is_some());
        assert!(semantic_baltrit_duplicate(s3, &[s1], 0.86).is_none());
    }

    #[test]
    fn test_hf_conformal_glome_s3_and_smooth_route_score() {
        let w_lo = hf_conformal_warp_feat(0.0, 0.0, 1.5);
        let w_hi = hf_conformal_warp_feat(12.0, 0.0, 1.5);
        assert!(w_lo.abs() < 1e-5);
        assert!(w_hi > 0.9 && w_hi <= 1.0);

        let qs = hf_glome_s3_lift_4x(
            &[
                [0.4, 0.7, 0.8],
                [0.42, 0.68, 0.79],
                [-0.8, -0.7, -0.6],
                [0.0, 0.0, 0.0],
            ],
            0.85,
        );
        for q in qs {
            let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            assert!((n2 - 1.0).abs() < 1e-4);
        }
        assert!(hf_glome_geodesic_sim(qs[0], qs[1]) > hf_glome_geodesic_sim(qs[0], qs[2]));

        let good = hf_smooth_route_score(0.90, 0.85, 0.88, 1.25);
        let mid = hf_smooth_route_score(0.90, 0.45, 0.88, 1.25);
        let low = hf_smooth_route_score(0.90, 0.05, 0.88, 1.25);
        assert!(good > mid && mid > low);
        let (cx, cy) = hf_confocal_exploit_explore(0.75, 0.30, 1.25);
        assert!(cx.is_finite() && cy.is_finite());
    }

    #[test]
    fn test_hypersat_unsat_core_repair_and_color3_wave_schedule() {
        let ops = vec![
            infer_symbolic_op_profile("U:scan(fast)", false, 2.5),
            infer_symbolic_op_profile("U:evolve(step=1)", true, 4.1),
            infer_symbolic_op_profile("U:deep(brains_train)", true, 2.9),
            infer_symbolic_op_profile("A:audit(all)", false, 2.1),
        ];
        // Combined VRAM > 3600 AND explicit exclusivity conflict drops lowest-priority conflicting op (`2`).
        let rep = verify_and_schedule_batch(&ops, 3600, &[(1, 2)]);
        assert!(!rep.sat_initial);
        assert!(rep.sat_final);
        assert_eq!(rep.dropped_indices, vec![2]);
        assert_eq!(rep.unsat_core_mask.neg, 1u64 << 2);
        assert!(rep.color_verified);
        assert!(rep.wave_count >= 1);
    }

    #[test]
    fn test_rls_linucb_sherman_morrison_fast_convergence_and_uncertainty() {
        let mut rls = RlsLinUcb::new([0.0; 8], -0.5, 0.8, 0.96);
        let x = [0.9, 0.8, 0.7, 0.5, 0.6, 0.4, 0.2, 0.8];
        let (p0, s0, u0) = rls.predict_with_ucb(&x, 0.4);
        assert!(u0 >= p0);
        for _ in 0..4 {
            rls.update_sherman_morrison(&x, 1.0);
        }
        let (p1, s1, _) = rls.predict_with_ucb(&x, 0.4);
        assert!(p1 > p0 + 0.15, "p0={} p1={}", p0, p1);
        assert!(s1 < s0, "expected sigma drop: {} -> {}", s0, s1);
        assert!(should_escalate_to_llm(0.45, 0.55, 0.30));
        assert!(!should_escalate_to_llm(0.05, 0.92, 0.30));
    }

    #[test]
    fn test_guan_gray_trit_step_single_trit_and_poly4_prior_table() {
        for s in 0..215usize {
            let mut changed = 0usize;
            for d in 0..6usize {
                let a = guan_gray_trit_step(s, d);
                let b = guan_gray_trit_step(s + 1, d);
                assert!((-1..=1).contains(&a) && (-1..=1).contains(&b));
                if a != b {
                    changed += 1;
                }
            }
            assert_eq!(changed, 1, "expected strictly 1 coordinate change from step {} to {}", s, s + 1);
        }
        let mut tbl = Poly4SnakePriorTable::default();
        tbl.record_prior_ema(2, 3, 2, 1, 0.90, 0.50);
        let v = tbl.get_smoothed(2, 3, 2, 1);
        assert!(v > 0.50 && v < 0.80);
    }

    #[test]
    fn test_benchmark_neuro_decision_math_end_to_end_sub_ms() {
        let rep = benchmark_neuro_decision_math();
        assert!(rep.all_ok, "bench failed: {}", rep.summary);
        assert!(rep.total_us < 10_000.0, "unexpectedly slow: {}", rep.summary);
    }

    #[test]
    fn test_s3_geodesic_crossover_and_pareto_basin_archive() {
        let ranges = [
            (0.0, 10.0),
            (0.0, 10.0),
            (0.0, 10.0),
            (0.0, 10.0),
            (0.0, 10.0),
            (0.0, 10.0),
        ];
        let a = [1.5, 8.5, 2.0, 8.0, 1.0, 9.0];
        let b = [8.5, 1.5, 8.0, 2.0, 9.0, 1.0];
        let c = s3_geodesic_crossover_6d(&a, &b, &ranges, 0.5, 4);
        for (i, &val) in c.iter().enumerate() {
            assert!(val >= ranges[i].0 && val <= ranges[i].1, "oob gene {}", i);
        }
        // Consensus-style opposite basins bridge near the middle instead of cloning either parent
        let diff_a: f64 = c.iter().zip(a.iter()).map(|(x, y)| (x - y).abs()).sum();
        let diff_b: f64 = c.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff_a > 5.0 && diff_b > 5.0, "expected interior S^3 bridge, got {:?}", c);

        let mut arch = MultiBasinParetoArchive::new(4);
        assert!(arch.insert(a, 75.0, [0.95, 0.30, 0.40], &ranges));
        assert!(arch.insert(b, 74.0, [0.30, 0.95, 0.40], &ranges));
        // Dominated point in another region may still enter or lose to Pareto pair
        assert!(arch.insert([5.0, 5.0, 5.0, 5.0, 5.0, 5.0], 70.0, [0.70, 0.70, 0.92], &ranges));
        assert_eq!(arch.entries.len(), 3);
    }

    #[test]
    fn test_surrogate_prescreen_filters_unsat_and_ranks_ucb_pareto() {
        let ranges = [
            (0.0, 1.0),
            (0.0, 1.0),
            (0.0, 1.0),
            (0.0, 1.0),
            (0.0, 1.0),
            (0.0, 1.0),
        ];
        let mut arch = MultiBasinParetoArchive::new(4);
        arch.insert([0.90, 0.15, 0.50, 0.50, 0.50, 0.50], 80.0, [0.90, 0.40, 0.80], &ranges);
        arch.insert([0.15, 0.90, 0.50, 0.50, 0.50, 0.50], 79.0, [0.40, 0.90, 0.80], &ranges);

        let high_high = [0.95, 0.95, 0.5, 0.5, 0.5, 0.5];
        let high_low = [0.95, 0.20, 0.5, 0.5, 0.5, 0.5];
        assert!(!check_genome_sat_feasible(&high_high, &ranges, &[(0, 1, true)]));
        assert!(check_genome_sat_feasible(&high_low, &ranges, &[(0, 1, true)]));

        let mut rls = RlsLinUcb::new([0.3; 8], -0.2, 0.5, 0.96);
        let head = TernaryDecisionHead::new_default();
        let f_hi = genome_to_feat8(&[0.85, 0.15, 0.5, 0.5, 0.5, 0.5], &ranges);
        rls.update_sherman_morrison(&f_hi, 0.95);

        let res = surrogate_prescreen_candidates_6d(
            &arch,
            &rls,
            &head,
            &[0.5; 6],
            &ranges,
            &[(0, 1, true)],
            36,
            4,
            7,
        );
        assert_eq!(res.total_proposed, 36);
        assert!(!res.selected.is_empty());
        assert!(res.selected.len() <= 4);
        for c in &res.selected {
            assert!(check_genome_sat_feasible(c, &ranges, &[(0, 1, true)]));
        }
    }

    #[test]
    fn test_certified_conic_bnb_finds_global_optimum_on_deceptive_multimodal_landscape() {
        let ranges = [
            (0.0, 1.0),
            (0.0, 1.0),
            (0.5, 0.5),
            (0.5, 0.5),
            (0.5, 0.5),
            (0.5, 0.5),
        ];
        // Broad local trap at (0.20, 0.20, peak=0.78), narrow true global peak at (0.82, 0.77, peak=1.00)
        let rep = certified_conic_branch_and_bound(&ranges, 2.4, 96, 0.015, |p| {
            let d_global = (p[0] - 0.82).hypot(p[1] - 0.77);
            let d_local = (p[0] - 0.20).hypot(p[1] - 0.20);
            let g_peak = 1.00 - 1.15 * d_global;
            let l_peak = 0.78 - 0.50 * d_local;
            g_peak.max(l_peak).clamp(0.0, 1.0)
        });
        assert!(rep.best_score >= 0.96, "missed global peak: best={:.4}", rep.best_score);
        assert!(rep.boxes_pruned > 0, "expected certified branch-and-bound pruning");
        assert!((rep.best_point[0] - 0.82).abs() < 0.06 && (rep.best_point[1] - 0.77).abs() < 0.06);
    }

    #[test]
    fn m4_sqrt_rls_stays_spd_hypervolume_and_cma_es_6d() {
        let mut srls = SqrtRlsLinUcb::new([0.0; 8], -0.5, 0.8, 0.96);
        let x = [0.9, 0.8, 0.7, 0.5, 0.6, 0.4, 0.2, 0.8];
        let (p0, s0, _) = srls.predict_with_ucb(&x, 0.4);
        for _ in 0..4 {
            srls.update_bierman(&x, 1.0);
        }
        let (p1, s1, _) = srls.predict_with_ucb(&x, 0.4);
        assert!(p1 > p0 + 0.15, "p0={} p1={}", p0, p1);
        assert!(s1 < s0, "sigma {} -> {}", s0, s1);
        // 2,000 adversarial collinear updates must keep every diagonal strictly positive & finite
        for i in 0..2000usize {
            let t = if (i & 1) == 0 { 1.0 } else { 0.0 };
            srls.update_bierman(&x, t);
        }
        for &dj in &srls.d {
            assert!(dj.is_finite() && dj > 0.0, "SPD violated: d={}", dj);
        }

        let ranges = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.5, 0.5), (0.5, 0.5), (0.5, 0.5)];
        let mut arch = MultiBasinParetoArchive::new(4);
        arch.insert([0.2, 0.8, 0.5, 0.5, 0.5, 0.5], 70.0, [0.9, 0.5, 0.7], &ranges);
        arch.insert([0.8, 0.2, 0.5, 0.5, 0.5, 0.5], 71.0, [0.5, 0.9, 0.6], &ranges);
        assert!(arch.hypervolume() > 0.4);

        let (_best_g, best_sc) = cma_es_refine_6d([0.1, 0.1, 0.9, 0.5, 0.5, 0.5], &ranges, 15, 10, 19, |g| {
            -((g[0] - 0.6).powi(2) + (g[1] - 0.4).powi(2) + (g[2] - 0.5).powi(2))
        });
        assert!(best_sc > -0.05, "cma_es_refine_6d best_sc={}", best_sc);
    }
}
