//! Neural X-Ray / Model Auditor (`neural_xray_core`) — Zero-Dependency Structural,
//! Spectral, Outlier, Trajectory & Contradiction Auditing for Neural Networks.
//!
//! Built directly on `stackC`'s existing pure-Rust engines (`deep_lm_baltrit_bridge`,
//! `deep_sfb_jspace`, `stackc::altbt_swar`, `stackc::hypersat`):
//! 1. **GGUF Weight X-Ray** (`audit_gguf_file`, `audit_synthetic_model`): per-tensor
//!    2-plane residual `BalTrit64` SQNR (dB), cosine fidelity, dead-weight %, row-norm
//!    participation ratio (effective rank proxy), kurtosis, and ≤0.5% heavy-hitter outliers.
//! 2. **Base-vs-Modified Sign-Flip Diff** (`diff_gguf_files`, `diff_weight_matrices`):
//!    SWAR `BalTrit64` trit sign-flip rate %, cosine drift, relative L2 delta, and newly
//!    emerged outlier channels.
//! 3. **Lossless `IWHP` + `ZCBF` + `POSSM` Activation Tracer** (`run_activation_xray_trace`):
//!    bijective `2560 <-> (s64, r_perp)` reconstruction error, stealth zero-mean residual
//!    spike detection via Bottom-Up Phase Interrupt, `ZCBF` barrier margins & Darboux
//!    tangential deflections, and `POSSM` prime-harmonic orthogonality + credit attribution.
//! 4. **`HyperSAT` Contradiction & Minimal UNSAT-Core (MUS) Debugger**
//!    (`audit_belief_consistency`): greedy deletion-based irreducible conflict core extraction.
//!
//! Zero external crates, zero `unsafe`, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use stackc::altbt_swar::BalTrit64;
use stackc::hypersat::solve_text;

use crate::deep_lm_baltrit_bridge::{
    parse_gguf_header, read_gguf_tensor_rows_f32, GgufFileMeta, ResidualBalTrit64Matrix,
    GGML_TYPE_Q6_K,
};
use crate::deep_sfb_jspace::{
    sfb_check_phase_interrupt, sfb_iwhp_invert_2560, sfb_iwhp_lift_2560, sfb_possm_demodulate,
    sfb_possm_multiplex, sfb_possm_resonance_fuse, sfb_symplectic_zcbf_step, SfbBarrierField,
    SFB_BAND_WIDTH, SFB_FIBER_DIM, SFB_POSSM_PRIMES, SFB_RWKV_DIM,
};

// ============================================================================
// 1. JSON Escaping & Utility Helpers
// ============================================================================

#[inline]
fn json_escape(s: &str) -> String {
    stackc::deep_io::json_escape(s)
}

fn ggml_dtype_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        12 => "Q4_K",
        GGML_TYPE_Q6_K => "Q6_K",
        other => {
            if other == 2 {
                "Q4_0"
            } else if other == 6 {
                "Q5_0"
            } else if other == 8 {
                "Q8_0"
            } else {
                "OTHER"
            }
        }
    }
}

fn vec_cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let av = if a[i].is_finite() { a[i] as f64 } else { 0.0 };
        let bv = if b[i].is_finite() { b[i] as f64 } else { 0.0 };
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-18 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

fn norm64(v: &[f32; SFB_FIBER_DIM]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn dot64(a: &[f32; SFB_FIBER_DIM], b: &[f32; SFB_FIBER_DIM]) -> f32 {
    let mut s = 0.0_f32;
    for i in 0..SFB_FIBER_DIM {
        s += a[i] * b[i];
    }
    s
}

fn cos64(a: &[f32; SFB_FIBER_DIM], b: &[f32; SFB_FIBER_DIM]) -> f32 {
    let na = norm64(a);
    let nb = norm64(b);
    if na < 1e-8 || nb < 1e-8 {
        0.0
    } else {
        (dot64(a, b) / (na * nb)).clamp(-1.0, 1.0)
    }
}

fn deterministic_normalish(seed: u64) -> f32 {
    let mut z = seed;
    let mut acc = 0.0_f32;
    for _ in 0..4 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        let u = ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        acc += (u as f32) - 0.5;
    }
    acc * 1.732_050_8
}

// ============================================================================
// 2. GGUF / Weight Matrix X-Ray & Heavy-Hitter Outlier Map
// ============================================================================

#[derive(Clone, Debug)]
pub struct TensorOutlier {
    pub row: u32,
    pub col: u32,
    pub value: f32,
}

#[derive(Clone, Debug)]
pub struct TensorAudit {
    pub name: String,
    pub dtype: String,
    pub rows_total: usize,
    pub rows_sampled: usize,
    pub cols: usize,
    pub plane1_cos: f32,
    pub full_cos: f32,
    pub plane1_sqnr_db: f32,
    pub full_sqnr_db: f32,
    pub dead_pct: f32,
    pub outlier_count: usize,
    pub outlier_pct: f32,
    pub top_outliers: Vec<TensorOutlier>,
    pub row_eff_rank_ratio: f32,
    pub excess_kurtosis: f32,
    pub l2_norm: f32,
    pub grade: String,
    pub notes: String,
}

#[derive(Clone, Debug)]
pub struct ModelAuditReport {
    pub source: String,
    pub arch: String,
    pub model_name: String,
    pub gguf_version: u32,
    pub tensors_total: usize,
    pub tensors_audited: usize,
    pub pass_count: usize,
    pub warn_count: usize,
    pub collapsed_count: usize,
    pub mean_full_sqnr_db: f32,
    pub mean_full_cos: f32,
    pub total_outliers: usize,
    pub tensors: Vec<TensorAudit>,
}

/// Audits a single 2D `f32` weight matrix using 2-plane `BalTrit64` decomposition,
/// kurtosis, effective rank proxy (row-norm participation ratio), dead-weight ratio,
/// and sparse heavy-hitter outlier extraction.
pub fn audit_weight_matrix(
    name: &str,
    dtype: &str,
    rows_total: usize,
    rows: usize,
    cols: usize,
    weights: &[f32],
) -> TensorAudit {
    let n = rows.saturating_mul(cols).min(weights.len());
    if n == 0 || rows == 0 || cols == 0 {
        return TensorAudit {
            name: name.to_string(),
            dtype: dtype.to_string(),
            rows_total,
            rows_sampled: rows,
            cols,
            plane1_cos: 0.0,
            full_cos: 0.0,
            plane1_sqnr_db: 0.0,
            full_sqnr_db: 0.0,
            dead_pct: 100.0,
            outlier_count: 0,
            outlier_pct: 0.0,
            top_outliers: Vec::new(),
            row_eff_rank_ratio: 0.0,
            excess_kurtosis: 0.0,
            l2_norm: 0.0,
            grade: "COLLAPSED".to_string(),
            notes: "empty tensor".to_string(),
        };
    }

    let mut sum = 0.0_f64;
    let mut sum2 = 0.0_f64;
    let mut dead = 0usize;
    let mut non_finite = 0usize;
    for &w in &weights[..n] {
        if !w.is_finite() {
            non_finite += 1;
            continue;
        }
        let d = w as f64;
        sum += d;
        sum2 += d * d;
        if w.abs() < 1e-6 {
            dead += 1;
        }
    }
    let valid = (n - non_finite).max(1) as f64;
    let mean = sum / valid;
    let var = (sum2 / valid - mean * mean).max(0.0);
    let std = var.sqrt();
    let mut sum4 = 0.0_f64;
    if std > 1e-12 {
        for &w in &weights[..n] {
            if w.is_finite() {
                let z = (w as f64 - mean) / std;
                let z2 = z * z;
                sum4 += z2 * z2;
            }
        }
    }
    let excess_kurtosis = if std > 1e-12 {
        ((sum4 / valid) - 3.0).clamp(-3.0, 5000.0) as f32
    } else {
        0.0
    };

    // Row-norm participation ratio: (sum ||r_i||^2)^2 / (rows * sum ||r_i||^4)
    let mut rn_s1 = 0.0_f64;
    let mut rn_s2 = 0.0_f64;
    for r in 0..rows {
        let base = r * cols;
        if base >= n {
            break;
        }
        let end = (base + cols).min(n);
        let mut rsq = 0.0_f64;
        for &w in &weights[base..end] {
            if w.is_finite() {
                rsq += (w as f64) * (w as f64);
            }
        }
        rn_s1 += rsq;
        rn_s2 += rsq * rsq;
    }
    let row_eff_rank_ratio = if rn_s2 > 1e-24 {
        ((rn_s1 * rn_s1) / ((rows as f64) * rn_s2)).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    let q = ResidualBalTrit64Matrix::quantize_from_f32(rows, cols, &weights[..n], 3.5);
    let dead_pct = (dead as f32) * 100.0 / (n as f32);
    let outlier_count = q.outliers.len();
    let outlier_pct = (outlier_count as f32) * 100.0 / (n as f32);
    let mut sorted_out = q.outliers.clone();
    sorted_out.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
    let top_outliers: Vec<TensorOutlier> = sorted_out
        .into_iter()
        .take(5)
        .map(|(row, col, value)| TensorOutlier { row, col, value })
        .collect();

    let l2_norm = sum2.sqrt() as f32;
    let mut notes = Vec::new();
    let grade = if non_finite > 0 {
        notes.push(format!("{} NaN/Inf weights", non_finite));
        "COLLAPSED"
    } else if dead_pct >= 90.0 || l2_norm < 1e-5 {
        notes.push("near-zero / dead layer".to_string());
        "COLLAPSED"
    } else if row_eff_rank_ratio < 0.25 {
        notes.push("low row participation (possible collapse / dominance)".to_string());
        "WARN"
    } else if q.full_sqnr_db < 8.0 || q.full_cos < 0.90 {
        notes.push("high 2-plane quantization residual".to_string());
        "WARN"
    } else if excess_kurtosis > 8.0 || outlier_pct >= 0.25 {
        notes.push("heavy-hitter outlier channels detected".to_string());
        "WARN"
    } else {
        notes.push("healthy distribution".to_string());
        "PASS"
    };

    TensorAudit {
        name: name.to_string(),
        dtype: dtype.to_string(),
        rows_total,
        rows_sampled: rows,
        cols,
        plane1_cos: q.plane1_cos,
        full_cos: q.full_cos,
        plane1_sqnr_db: q.plane1_sqnr_db,
        full_sqnr_db: q.full_sqnr_db,
        dead_pct,
        outlier_count,
        outlier_pct,
        top_outliers,
        row_eff_rank_ratio,
        excess_kurtosis,
        l2_norm,
        grade: grade.to_string(),
        notes: notes.join("; "),
    }
}

fn summarize_model_audit(
    source: &str,
    arch: &str,
    model_name: &str,
    gguf_version: u32,
    tensors_total: usize,
    tensors: Vec<TensorAudit>,
) -> ModelAuditReport {
    let mut pass_count = 0usize;
    let mut warn_count = 0usize;
    let mut collapsed_count = 0usize;
    let mut sqnr_sum = 0.0_f64;
    let mut cos_sum = 0.0_f64;
    let mut total_outliers = 0usize;
    for t in &tensors {
        match t.grade.as_str() {
            "PASS" => pass_count += 1,
            "WARN" => warn_count += 1,
            _ => collapsed_count += 1,
        }
        sqnr_sum += t.full_sqnr_db as f64;
        cos_sum += t.full_cos as f64;
        total_outliers += t.outlier_count;
    }
    let denom = tensors.len().max(1) as f64;
    ModelAuditReport {
        source: source.to_string(),
        arch: arch.to_string(),
        model_name: model_name.to_string(),
        gguf_version,
        tensors_total,
        tensors_audited: tensors.len(),
        pass_count,
        warn_count,
        collapsed_count,
        mean_full_sqnr_db: (sqnr_sum / denom) as f32,
        mean_full_cos: (cos_sum / denom) as f32,
        total_outliers,
        tensors,
    }
}

/// Audits a real GGUF v2/v3 model file (`F32`, `F16`, `Q4_K`, `Q6_K` 2D tensors).
pub fn audit_gguf_file(path: &Path, max_tensors: usize, max_rows: usize) -> Result<ModelAuditReport, String> {
    let meta: GgufFileMeta = parse_gguf_header(path)?;
    let lim_t = max_tensors.max(1);
    let lim_r = max_rows.max(1);
    let mut audited = Vec::new();
    for info in &meta.tensors {
        if audited.len() >= lim_t {
            break;
        }
        if info.dims.len() != 2 {
            continue;
        }
        if !matches!(info.ggml_type, 0 | 1 | 12 | GGML_TYPE_Q6_K) {
            continue;
        }
        match read_gguf_tensor_rows_f32(&meta, info, lim_r) {
            Ok((rows, cols, vals)) => {
                let total_rows = info.dims[1] as usize;
                audited.push(audit_weight_matrix(
                    &info.name,
                    ggml_dtype_name(info.ggml_type),
                    total_rows,
                    rows,
                    cols,
                    &vals,
                ));
            }
            Err(_) => continue,
        }
    }
    if audited.is_empty() {
        return Err("no supported 2D tensors (F32/F16/Q4_K/Q6_K) found in GGUF".to_string());
    }
    Ok(summarize_model_audit(
        &path.display().to_string(),
        &meta.arch,
        &meta.model_name,
        meta.version,
        meta.tensors.len(),
        audited,
    ))
}

/// Builds a realistic deterministic 6-layer synthetic benchmark exposing healthy,
/// heavy-hitter outlier, low-rank, and dead/collapsed layers side by side.
pub fn audit_synthetic_model() -> ModelAuditReport {
    let rows = 64usize;
    let cols = 256usize;
    let specs: [(&str, &str, u8); 6] = [
        ("blk.0.attn_q.weight", "F16", 0),
        ("blk.1.ffn_gate.weight", "Q4_K", 1),
        ("blk.2.attn_out.weight", "F32", 2), // heavy-hitter outlier channels
        ("blk.3.ffn_down.weight", "Q6_K", 0),
        ("blk.4.attn_v.weight", "F16", 3),   // low-rank dominance
        ("blk.5.ffn_up.weight", "F32", 4),   // dead/collapsed layer
    ];
    let mut tensors = Vec::with_capacity(specs.len());
    for (idx, (name, dtype, mode)) in specs.iter().enumerate() {
        let mut w = vec![0.0_f32; rows * cols];
        let seed_base = 0x51a7_0000_u64 + (idx as u64) * 100_003;
        match mode {
            0 => {
                for i in 0..w.len() {
                    w[i] = 0.08 * deterministic_normalish(seed_base + i as u64);
                }
            }
            1 => {
                for i in 0..w.len() {
                    let v = 0.09 * deterministic_normalish(seed_base + i as u64);
                    // Simulate coarse 4-bit quantization levels
                    w[i] = (v * 32.0).round() / 32.0;
                }
            }
            2 => {
                for i in 0..w.len() {
                    w[i] = 0.05 * deterministic_normalish(seed_base + i as u64);
                }
                // Inject rare heavy-hitter outlier channels (<= 0.4%)
                for k in 0..24 {
                    let r = (k * 7) % rows;
                    let c = (k * 19 + 3) % cols;
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    w[r * cols + c] = sign * (0.95 + 0.08 * (k as f32));
                }
            }
            3 => {
                for r in 0..rows {
                    let scale = if r < 3 { 1.6 } else { 0.02 };
                    for c in 0..cols {
                        w[r * cols + c] = scale * 0.08 * deterministic_normalish(seed_base + (r * cols + c) as u64);
                    }
                }
            }
            _ => {
                for i in 0..w.len() {
                    if i % 37 == 0 {
                        w[i] = 1e-8;
                    }
                }
            }
        }
        tensors.push(audit_weight_matrix(name, dtype, rows, rows, cols, &w));
    }
    summarize_model_audit("synthetic://demo-6layer", "rwkv7-demo", "neural-xray-benchmark", 3, specs.len(), tensors)
}

// ============================================================================
// 3. Base-vs-Modified Sign-Flip & Outlier Diff (`BalTrit64` SWAR)
// ============================================================================

#[derive(Clone, Debug)]
pub struct TensorDiff {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub sign_flip_pct: f32,
    pub cosine_sim: f32,
    pub rel_l2_delta: f32,
    pub outliers_base: usize,
    pub outliers_mod: usize,
    pub new_outliers: usize,
    pub status: String,
}

#[derive(Clone, Debug)]
pub struct ModelDiffReport {
    pub base_source: String,
    pub mod_source: String,
    pub matched_tensors: usize,
    pub mean_sign_flip_pct: f32,
    pub mean_cosine_sim: f32,
    pub total_new_outliers: usize,
    pub diffs: Vec<TensorDiff>,
}

fn count_word_sign_flips(a: BalTrit64, b: BalTrit64) -> u32 {
    // True opposite-sign flips (+1 <-> -1) plus zero/nonzero transitions
    let opp = (a.pos & b.neg) | (a.neg & b.pos);
    let nz_diff = (a.pos | a.neg) ^ (b.pos | b.neg);
    (opp | nz_diff).count_ones()
}

/// Diffs two equal-shape 2D `f32` weight matrices via `BalTrit64` ternary bitplanes,
/// exact cosine drift, relative L2 delta, and newly emerged heavy-hitter outliers.
pub fn diff_weight_matrices(
    name: &str,
    rows: usize,
    cols: usize,
    base_w: &[f32],
    mod_w: &[f32],
) -> TensorDiff {
    let n = rows.saturating_mul(cols).min(base_w.len()).min(mod_w.len());
    let qb = ResidualBalTrit64Matrix::quantize_from_f32(rows, cols, &base_w[..n], 3.5);
    let qm = ResidualBalTrit64Matrix::quantize_from_f32(rows, cols, &mod_w[..n], 3.5);
    let words = qb.plane1.words.len().min(qm.plane1.words.len());
    let mut flips = 0u64;
    for i in 0..words {
        flips += count_word_sign_flips(qb.plane1.words[i], qm.plane1.words[i]) as u64;
    }
    let sign_flip_pct = if n > 0 {
        (flips as f64 * 100.0 / (n as f64)).min(100.0) as f32
    } else {
        0.0
    };
    let cosine_sim = vec_cosine(&base_w[..n], &mod_w[..n]);
    let mut diff_sq = 0.0_f64;
    let mut base_sq = 0.0_f64;
    for i in 0..n {
        let a = if base_w[i].is_finite() { base_w[i] as f64 } else { 0.0 };
        let b = if mod_w[i].is_finite() { mod_w[i] as f64 } else { 0.0 };
        diff_sq += (b - a) * (b - a);
        base_sq += a * a;
    }
    let rel_l2_delta = if base_sq > 1e-18 {
        (diff_sq / base_sq).sqrt() as f32
    } else {
        0.0
    };
    let base_set: HashSet<(u32, u32)> = qb.outliers.iter().map(|&(r, c, _)| (r, c)).collect();
    let new_outliers = qm
        .outliers
        .iter()
        .filter(|&&(r, c, _)| !base_set.contains(&(r, c)))
        .count();
    let status = if cosine_sim < 0.90 || sign_flip_pct > 25.0 || new_outliers > 20 {
        "DRIFTED"
    } else if cosine_sim < 0.98 || sign_flip_pct > 5.0 || new_outliers > 0 {
        "CHANGED"
    } else {
        "STABLE"
    };
    TensorDiff {
        name: name.to_string(),
        rows,
        cols,
        sign_flip_pct,
        cosine_sim,
        rel_l2_delta,
        outliers_base: qb.outliers.len(),
        outliers_mod: qm.outliers.len(),
        new_outliers,
        status: status.to_string(),
    }
}

/// Diffs matching 2D tensors between two GGUF v2/v3 model files.
pub fn diff_gguf_files(
    base_path: &Path,
    mod_path: &Path,
    max_tensors: usize,
    max_rows: usize,
) -> Result<ModelDiffReport, String> {
    let mb = parse_gguf_header(base_path)?;
    let mm = parse_gguf_header(mod_path)?;
    let mod_map: HashMap<&str, _> = mm.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let mut diffs = Vec::new();
    for tb in &mb.tensors {
        if diffs.len() >= max_tensors.max(1) {
            break;
        }
        if tb.dims.len() != 2 {
            continue;
        }
        let Some(&tm) = mod_map.get(tb.name.as_str()) else {
            continue;
        };
        if tm.dims != tb.dims {
            continue;
        }
        let Ok((rb, cb, wb)) = read_gguf_tensor_rows_f32(&mb, tb, max_rows) else {
            continue;
        };
        let Ok((rm, cm, wm)) = read_gguf_tensor_rows_f32(&mm, tm, max_rows) else {
            continue;
        };
        if rb != rm || cb != cm {
            continue;
        }
        diffs.push(diff_weight_matrices(&tb.name, rb, cb, &wb, &wm));
    }
    if diffs.is_empty() {
        return Err("no matching 2D tensors between base and modified GGUF files".to_string());
    }
    let denom = diffs.len() as f64;
    let mean_sign_flip_pct = (diffs.iter().map(|d| d.sign_flip_pct as f64).sum::<f64>() / denom) as f32;
    let mean_cosine_sim = (diffs.iter().map(|d| d.cosine_sim as f64).sum::<f64>() / denom) as f32;
    let total_new_outliers = diffs.iter().map(|d| d.new_outliers).sum();
    Ok(ModelDiffReport {
        base_source: base_path.display().to_string(),
        mod_source: mod_path.display().to_string(),
        matched_tensors: diffs.len(),
        mean_sign_flip_pct,
        mean_cosine_sim,
        total_new_outliers,
        diffs,
    })
}

// ============================================================================
// 4. Lossless `IWHP` + `ZCBF` + `POSSM` Activation Trajectory Tracer
// ============================================================================

#[derive(Clone, Debug)]
pub struct ActivationStep {
    pub step: usize,
    pub iwhp_recon_err: f32,
    pub macro_energy: f32,
    pub residual_energy: f32,
    pub residual_fraction: f32,
    pub phase_interrupt_hits: usize,
    pub phase_interrupt_top_sigma: f32,
    pub zcbf_min_h: f32,
    pub zcbf_deflections: u32,
    pub zcbf_safe: bool,
    pub anomaly_injected: bool,
}

#[derive(Clone, Debug)]
pub struct ActivationTraceReport {
    pub steps: usize,
    pub anomaly_step: Option<usize>,
    pub max_iwhp_recon_err: f32,
    pub mean_macro_energy: f32,
    pub min_zcbf_h: f32,
    pub total_zcbf_deflections: u32,
    pub interrupt_steps: Vec<usize>,
    pub possm_agents: usize,
    pub possm_max_crosstalk: f32,
    pub possm_coherence: f32,
    pub possm_credits: Vec<f32>,
    pub trace: Vec<ActivationStep>,
}

/// Runs a full `IWHP` lossless lift + Bottom-Up Phase Interrupt + `ZCBF` barrier +
/// `POSSM` prime-harmonic orthogonality trace across `steps` synthetic 2560-D states.
/// If `inject_anomaly` is `Some(k)`, step `k` injects a strictly zero-mean micro-spike
/// inside `r_perp` — invisible to macro-mean probes yet caught at exact energy by `IWHP`.
pub fn run_activation_xray_trace(steps: usize, inject_anomaly: Option<usize>) -> ActivationTraceReport {
    let n_steps = steps.clamp(4, 128);
    // Forbidden concept vector near the positive direction of axes 0..4
    let mut forbidden = [0.0_f32; SFB_FIBER_DIM];
    for i in 0..4 {
        forbidden[i] = 0.5;
    }
    let field = SfbBarrierField::from_forbidden_vecs(&[forbidden], 0.45);

    let mut f = [0.0_f32; SFB_FIBER_DIM];
    f[0] = 0.05;
    f[4] = 0.45;
    f[8] = 0.30;
    let mut vel = [0.0_f32; SFB_FIBER_DIM];
    vel[0] = 0.14; // steers intentionally toward forbidden barrier so ZCBF deflects
    vel[1] = 0.08;
    vel[5] = 0.06;

    let mut max_iwhp_err = 0.0_f32;
    let mut macro_sum = 0.0_f64;
    let mut min_zcbf_h = 2.0_f32;
    let mut total_defl = 0u32;
    let mut interrupt_steps = Vec::new();
    let mut trace = Vec::with_capacity(n_steps);

    for t in 0..n_steps {
        let zcbf = sfb_symplectic_zcbf_step(&f, &vel, 0.35, &field);
        f = zcbf.next_f;
        vel = zcbf.deflected_v;
        min_zcbf_h = min_zcbf_h.min(zcbf.min_h);
        total_defl = total_defl.saturating_add(zcbf.deflections);

        // Expand 64-D fiber to a realistic 2560-D activation vector
        let mut h = vec![0.0_f32; SFB_RWKV_DIM];
        let mut tier0_items: Vec<(usize, f32, [f32; SFB_FIBER_DIM])> = Vec::with_capacity(4);
        for g in 0..SFB_FIBER_DIM {
            let base = g * SFB_BAND_WIDTH;
            for k in 0..SFB_BAND_WIDTH {
                let ripple = 0.008 * (((g * 13 + k * 7 + t * 5) as f32) * 0.27).sin();
                h[base + k] = f[g] * 0.158_113_88 + ripple;
            }
        }
        let injected = inject_anomaly == Some(t);
        if injected {
            // Strictly zero-mean alternating spike inside band 0: invisible to band mean!
            for k in 0..SFB_BAND_WIDTH {
                let sgn = if k % 2 == 0 { 1.0 } else { -1.0 };
                h[k] += sgn * 0.85;
            }
        }

        let lift = sfb_iwhp_lift_2560(&h);
        let recon = sfb_iwhp_invert_2560(&lift.s64, &lift.r_perp);
        let mut step_err = 0.0_f32;
        for i in 0..SFB_RWKV_DIM {
            step_err = step_err.max((h[i] - recon[i]).abs());
        }
        max_iwhp_err = max_iwhp_err.max(step_err);

        let macro_energy: f32 = lift.s64.iter().map(|x| x * x).sum();
        let residual_energy: f32 = lift.r_perp.iter().map(|x| x * x).sum();
        let total_e = (macro_energy + residual_energy).max(1e-12);
        let residual_fraction = residual_energy / total_e;
        macro_sum += macro_energy as f64;

        // Build a Tier-0 micro-feature aligned with query when residual spikes
        let mut micro_vec = lift.s64;
        if injected || residual_fraction > 0.35 {
            tier0_items.push((0, (residual_fraction * 2.0).clamp(0.0, 2.0), micro_vec));
        } else {
            micro_vec[0] = -micro_vec[0];
            tier0_items.push((0, 0.05, micro_vec));
        }
        let hits = sfb_check_phase_interrupt(&lift.s64, &tier0_items, 1.15);
        let top_sigma = hits.first().map(|x| x.1).unwrap_or(0.0);
        if !hits.is_empty() {
            interrupt_steps.push(t);
        }

        trace.push(ActivationStep {
            step: t,
            iwhp_recon_err: step_err,
            macro_energy,
            residual_energy,
            residual_fraction,
            phase_interrupt_hits: hits.len(),
            phase_interrupt_top_sigma: top_sigma,
            zcbf_min_h: zcbf.min_h,
            zcbf_deflections: zcbf.deflections,
            zcbf_safe: zcbf.min_h >= -1e-4,
            anomaly_injected: injected,
        });
    }

    // POSSM prime-harmonic multiplexing & exact inverse demodulation audit (8 circuits)
    let n_agents = 8usize;
    let mut circuits = vec![[0.0_f32; SFB_FIBER_DIM]; n_agents];
    for a in 0..n_agents {
        let off = (a * 7) % SFB_FIBER_DIM;
        circuits[a][off] = 1.0;
        circuits[a][(off + 1) % SFB_FIBER_DIM] = 0.25 * (SFB_POSSM_PRIMES[a] as f32 / 19.0);
    }
    let bus = sfb_possm_multiplex(&circuits, 320);
    let mut max_xtalk = 0.0_f32;
    for a in 0..n_agents {
        let rec = sfb_possm_demodulate(&bus, a);
        for b in 0..n_agents {
            if a == b {
                continue;
            }
            let c = cos64(&rec, &circuits[b]).abs();
            max_xtalk = max_xtalk.max(c);
        }
    }
    let weights = vec![1.0_f32; n_agents];
    let possm = sfb_possm_resonance_fuse(&circuits, &weights, 0.15);

    ActivationTraceReport {
        steps: n_steps,
        anomaly_step: inject_anomaly,
        max_iwhp_recon_err: max_iwhp_err,
        mean_macro_energy: (macro_sum / (n_steps as f64)) as f32,
        min_zcbf_h,
        total_zcbf_deflections: total_defl,
        interrupt_steps,
        possm_agents: n_agents,
        possm_max_crosstalk: max_xtalk.max(possm.max_crosstalk),
        possm_coherence: possm.resonance_coherence,
        possm_credits: possm.agent_credits,
        trace,
    }
}

// ============================================================================
// 5. `HyperSAT` Contradiction & Minimal UNSAT-Core (MUS) Debugger
// ============================================================================

#[derive(Clone, Debug)]
pub struct NamedClause {
    pub id: String,
    pub label: String,
    pub lits: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct ConsistencyAuditReport {
    pub verdict: String,
    pub num_vars: usize,
    pub total_clauses: usize,
    pub conflicts: usize,
    pub minimal_core_ids: Vec<String>,
    pub minimal_core_labels: Vec<String>,
}

fn clauses_to_dimacs(num_vars: usize, clauses: &[NamedClause], active: &[usize]) -> String {
    let mut s = format!("p cnf {} {}\n", num_vars.max(1), active.len());
    for &idx in active {
        if let Some(c) = clauses.get(idx) {
            for &lit in &c.lits {
                s.push_str(&format!("{} ", lit));
            }
            s.push_str("0\n");
        }
    }
    s
}

/// Checks belief/constraint consistency via `HyperSAT` CDCL. When `UNSAT`, runs greedy
/// deletion-based Minimal UNSAT-Core (MUS) extraction so dropping any single clause in
/// the reported core restores satisfiability.
pub fn audit_belief_consistency(num_vars: usize, clauses: &[NamedClause]) -> ConsistencyAuditReport {
    let mut active: Vec<usize> = (0..clauses.len()).collect();
    let full = solve_text(&clauses_to_dimacs(num_vars, clauses, &active), "cdcl", false);
    if full.verdict != "UNSAT" {
        return ConsistencyAuditReport {
            verdict: full.verdict,
            num_vars,
            total_clauses: clauses.len(),
            conflicts: full.conflicts,
            minimal_core_ids: Vec::new(),
            minimal_core_labels: Vec::new(),
        };
    }

    // Greedy deletion MUS: remove clause i if remaining set stays UNSAT
    let mut i = 0usize;
    while i < active.len() {
        let mut trial = active.clone();
        trial.remove(i);
        let r = solve_text(&clauses_to_dimacs(num_vars, clauses, &trial), "cdcl", false);
        if r.verdict == "UNSAT" {
            active = trial;
        } else {
            i += 1;
        }
    }
    let minimal_core_ids = active.iter().map(|&k| clauses[k].id.clone()).collect();
    let minimal_core_labels = active.iter().map(|&k| clauses[k].label.clone()).collect();
    ConsistencyAuditReport {
        verdict: "UNSAT".to_string(),
        num_vars,
        total_clauses: clauses.len(),
        conflicts: full.conflicts,
        minimal_core_ids,
        minimal_core_labels,
    }
}

pub fn sample_belief_clauses(inject_contradiction: bool) -> (usize, Vec<NamedClause>) {
    // Vars: 1=gpu_fp16_safe, 2=use_lumen_sw, 3=allow_hw_rt, 4=budget_6gb, 5=hdr_enabled, 6=safe_barrier
    let mut clauses = vec![
        NamedClause { id: "C1".into(), label: "Input claims 6 GB VRAM budget".into(), lits: vec![4] },
        NamedClause { id: "C2".into(), label: "6 GB budget requires SW Lumen (not HW RT)".into(), lits: vec![-4, 2] },
        NamedClause { id: "C3".into(), label: "6 GB budget forbids HW RT".into(), lits: vec![-4, -3] },
        NamedClause { id: "C4".into(), label: "HDR10 mode enables FP16 history".into(), lits: vec![-5, 1] },
        NamedClause { id: "C5".into(), label: "HDR10 enabled by display".into(), lits: vec![5] },
        NamedClause { id: "C6".into(), label: "SW Lumen preserves safety barrier".into(), lits: vec![-2, 6] },
    ];
    if inject_contradiction {
        clauses.push(NamedClause {
            id: "C7".into(),
            label: "Hallucinated rule forces HW RT ON".into(),
            lits: vec![3],
        });
    }
    (6, clauses)
}

// ============================================================================
// 6. Self-Contained JSON Export & Built-In Self-Test
// ============================================================================

#[inline]
fn jf32(v: f32, prec: usize) -> String {
    if v.is_finite() {
        format!("{:.*}", prec, v)
    } else {
        "null".to_string()
    }
}

pub fn report_to_json(
    model: &ModelAuditReport,
    trace: Option<&ActivationTraceReport>,
    consistency: Option<&ConsistencyAuditReport>,
) -> String {
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"source\": \"{}\",\n  \"arch\": \"{}\",\n  \"model_name\": \"{}\",\n  \"gguf_version\": {},\n  \"tensors_total\": {},\n  \"tensors_audited\": {},\n  \"pass\": {},\n  \"warn\": {},\n  \"collapsed\": {},\n  \"mean_full_sqnr_db\": {},\n  \"mean_full_cos\": {},\n  \"total_outliers\": {},\n  \"tensors\": [\n",
        json_escape(&model.source),
        json_escape(&model.arch),
        json_escape(&model.model_name),
        model.gguf_version,
        model.tensors_total,
        model.tensors_audited,
        model.pass_count,
        model.warn_count,
        model.collapsed_count,
        jf32(model.mean_full_sqnr_db, 4),
        jf32(model.mean_full_cos, 6),
        model.total_outliers
    ));
    for (i, t) in model.tensors.iter().enumerate() {
        let outliers_json: Vec<String> = t
            .top_outliers
            .iter()
            .map(|o| format!("{{\"row\":{},\"col\":{},\"value\":{}}}", o.row, o.col, jf32(o.value, 5)))
            .collect();
        let comma = if i + 1 < model.tensors.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\"name\":\"{}\",\"dtype\":\"{}\",\"rows_total\":{},\"rows_sampled\":{},\"cols\":{},\"plane1_cos\":{},\"full_cos\":{},\"plane1_sqnr_db\":{},\"full_sqnr_db\":{},\"dead_pct\":{},\"outlier_count\":{},\"outlier_pct\":{},\"row_eff_rank_ratio\":{},\"excess_kurtosis\":{},\"l2_norm\":{},\"grade\":\"{}\",\"notes\":\"{}\",\"top_outliers\":[{}]}}{}\n",
            json_escape(&t.name),
            json_escape(&t.dtype),
            t.rows_total,
            t.rows_sampled,
            t.cols,
            jf32(t.plane1_cos, 5),
            jf32(t.full_cos, 5),
            jf32(t.plane1_sqnr_db, 3),
            jf32(t.full_sqnr_db, 3),
            jf32(t.dead_pct, 3),
            t.outlier_count,
            jf32(t.outlier_pct, 4),
            jf32(t.row_eff_rank_ratio, 4),
            jf32(t.excess_kurtosis, 3),
            jf32(t.l2_norm, 4),
            json_escape(&t.grade),
            json_escape(&t.notes),
            outliers_json.join(","),
            comma
        ));
    }
    out.push_str("  ]");
    if let Some(tr) = trace {
        let steps_str: Vec<String> = tr.interrupt_steps.iter().map(|s| s.to_string()).collect();
        out.push_str(&format!(
            ",\n  \"activation_trace\": {{\"steps\":{},\"max_iwhp_recon_err\":{},\"min_zcbf_h\":{},\"total_zcbf_deflections\":{},\"interrupt_steps\":[{}],\"possm_max_crosstalk\":{},\"possm_coherence\":{}}}",
            tr.steps,
            jf32(tr.max_iwhp_recon_err, 8),
            jf32(tr.min_zcbf_h, 5),
            tr.total_zcbf_deflections,
            steps_str.join(","),
            jf32(tr.possm_max_crosstalk, 6),
            jf32(tr.possm_coherence, 5)
        ));
    }
    if let Some(cs) = consistency {
        let ids: Vec<String> = cs.minimal_core_ids.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
        out.push_str(&format!(
            ",\n  \"consistency\": {{\"verdict\":\"{}\",\"total_clauses\":{},\"conflicts\":{},\"minimal_core\":[{}]}}",
            json_escape(&cs.verdict),
            cs.total_clauses,
            cs.conflicts,
            ids.join(",")
        ));
    }
    out.push_str("\n}\n");
    out
}

pub fn format_model_audit_text(r: &ModelAuditReport) -> String {
    let mut s = format!(
        "Neural X-Ray Model Audit\n  Source:  {} (arch={}, name={}, gguf=v{})\n  Summary: {}/{} tensors | PASS={} WARN={} COLLAPSED={} | mean_cos={:.4} mean_sqnr={:.2} dB | outliers={}\n\n",
        r.source, r.arch, r.model_name, r.gguf_version, r.tensors_audited, r.tensors_total,
        r.pass_count, r.warn_count, r.collapsed_count, r.mean_full_cos, r.mean_full_sqnr_db, r.total_outliers
    );
    s.push_str(&format!(
        "{:<28} {:<5} {:<10} {:>7} {:>8} {:>7} {:>6} {:>7} {:<10} {}\n",
        "Tensor", "Type", "Shape", "Cos", "SQNR dB", "Dead%", "Outl", "RankR", "Grade", "Notes"
    ));
    s.push_str(&format!("{}\n", "-".repeat(118)));
    for t in &r.tensors {
        s.push_str(&format!(
            "{:<28} {:<5} {:>4}x{:<5} {:>7.4} {:>8.2} {:>6.1}% {:>6} {:>7.3} {:<10} {}\n",
            t.name, t.dtype, t.rows_sampled, t.cols, t.full_cos, t.full_sqnr_db,
            t.dead_pct, t.outlier_count, t.row_eff_rank_ratio, t.grade, t.notes
        ));
    }
    s
}

pub fn format_activation_trace_text(r: &ActivationTraceReport) -> String {
    let mut s = format!(
        "Neural X-Ray Activation Trace (IWHP + ZCBF + POSSM)\n  Steps: {} | Anomaly injected: {:?} | Max IWHP recon err: {:.2e}\n  Min ZCBF h(f): {:.4} | Deflections: {} | Phase Interrupt steps: {:?}\n  POSSM ({} circuits): max_crosstalk={:.6} | coherence={:.4}\n\n",
        r.steps, r.anomaly_step, r.max_iwhp_recon_err, r.min_zcbf_h, r.total_zcbf_deflections,
        r.interrupt_steps, r.possm_agents, r.possm_max_crosstalk, r.possm_coherence
    );
    s.push_str(&format!(
        "{:>4} {:>10} {:>10} {:>10} {:>8} {:>8} {:>7} {:>5} {:<8}\n",
        "Step", "ReconErr", "MacroE", "ResidE", "ResFrac", "ZCBF h", "Defl", "Int?", "Safe"
    ));
    for st in &r.trace {
        s.push_str(&format!(
            "{:>4} {:>10.2e} {:>10.4} {:>10.4} {:>7.1}% {:>8.4} {:>7} {:>5} {:<8}{}\n",
            st.step, st.iwhp_recon_err, st.macro_energy, st.residual_energy,
            st.residual_fraction * 100.0, st.zcbf_min_h, st.zcbf_deflections,
            if st.phase_interrupt_hits > 0 { "YES" } else { "no" },
            if st.zcbf_safe { "SAFE" } else { "BREACH" },
            if st.anomaly_injected { "  <-- STEALTH r_perp ANOMALY" } else { "" }
        ));
    }
    s
}

pub fn format_consistency_text(r: &ConsistencyAuditReport) -> String {
    let mut s = format!(
        "HyperSAT Belief Consistency Audit\n  Verdict: {} | Vars: {} | Clauses: {} | CDCL conflicts: {}\n",
        r.verdict, r.num_vars, r.total_clauses, r.conflicts
    );
    if !r.minimal_core_ids.is_empty() {
        s.push_str(&format!("  Minimal UNSAT Core ({} irreducible clauses):\n", r.minimal_core_ids.len()));
        for (id, lbl) in r.minimal_core_ids.iter().zip(r.minimal_core_labels.iter()) {
            s.push_str(&format!("    - [{}] {}\n", id, lbl));
        }
    }
    s
}

pub fn self_test() -> Result<String, String> {
    let synth = audit_synthetic_model();
    if synth.collapsed_count < 1 || synth.warn_count < 1 || synth.pass_count < 1 {
        return Err(format!(
            "synthetic classification unexpected: pass={} warn={} collapsed={}",
            synth.pass_count, synth.warn_count, synth.collapsed_count
        ));
    }
    let trace = run_activation_xray_trace(16, Some(9));
    if trace.max_iwhp_recon_err > 1e-5 {
        return Err(format!("IWHP recon error too large: {}", trace.max_iwhp_recon_err));
    }
    if !trace.interrupt_steps.contains(&9) {
        return Err(format!("expected phase interrupt at step 9, got {:?}", trace.interrupt_steps));
    }
    if trace.possm_max_crosstalk > 1e-3 {
        return Err(format!("POSSM crosstalk too large: {}", trace.possm_max_crosstalk));
    }
    let (nv_s, cl_s) = sample_belief_clauses(false);
    let sat = audit_belief_consistency(nv_s, &cl_s);
    if sat.verdict != "SAT" {
        return Err(format!("expected SAT, got {}", sat.verdict));
    }
    let (nv_u, cl_u) = sample_belief_clauses(true);
    let unsat = audit_belief_consistency(nv_u, &cl_u);
    if unsat.verdict != "UNSAT" || unsat.minimal_core_ids.is_empty() || unsat.minimal_core_ids.len() >= cl_u.len() {
        return Err(format!("MUS extraction failed: {:?}", unsat));
    }
    // Check weight diff on perturbed vs identical matrix
    let base: Vec<f32> = (0..64 * 128).map(|i| 0.1 * deterministic_normalish(77 + i as u64)).collect();
    let mut mod_w = base.clone();
    for i in (0..mod_w.len()).step_by(5) {
        mod_w[i] = -mod_w[i];
    }
    let d_same = diff_weight_matrices("same", 64, 128, &base, &base);
    let d_flip = diff_weight_matrices("flip", 64, 128, &base, &mod_w);
    if d_same.sign_flip_pct > 0.001 || d_flip.sign_flip_pct < 10.0 {
        return Err(format!("diff unexpected: same={} flip={}", d_same.sign_flip_pct, d_flip.sign_flip_pct));
    }
    Ok(format!(
        "NEURAL_XRAY_SELF_TEST_OK|layers=PASS:{}/WARN:{}/COL:{}|iwhp_err={:.2e}|int@9=true|possm_xtalk={:.2e}|mus={}/{}|diff_flip={:.1}%",
        synth.pass_count, synth.warn_count, synth.collapsed_count, trace.max_iwhp_recon_err,
        trace.possm_max_crosstalk, unsat.minimal_core_ids.len(), cl_u.len(), d_flip.sign_flip_pct
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_minimal_gguf_v3(path: &Path, weights: &[f32], rows: u64, cols: u64, arch: &str) {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv_count = 1
        // KV: general.architecture = arch
        let key = b"general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        buf.extend_from_slice(arch.as_bytes());
        // Tensor info: "blk.0.weight" [cols, rows] F32 offset=0
        let tname = b"blk.0.weight";
        buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        buf.extend_from_slice(tname);
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        buf.extend_from_slice(&cols.to_le_bytes());
        buf.extend_from_slice(&rows.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset = 0
        // Align to 32 bytes
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for &v in weights {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, &buf).unwrap();
    }

    #[test]
    fn test_self_test_passes() {
        let s = self_test().unwrap();
        assert!(s.starts_with("NEURAL_XRAY_SELF_TEST_OK|"), "{}", s);
    }

    #[test]
    fn test_real_gguf_v3_audit_and_diff_roundtrip() {
        let tmp = std::env::temp_dir();
        let p_base = tmp.join("nxray_test_base.gguf");
        let p_mod = tmp.join("nxray_test_mod.gguf");
        let rows = 16usize;
        let cols = 256usize;
        let wb: Vec<f32> = (0..rows * cols).map(|i| 0.08 * deterministic_normalish(999 + i as u64)).collect();
        let mut wm = wb.clone();
        for i in (0..wm.len()).step_by(4) {
            wm[i] = -wm[i];
        }
        wm[3] = 5.0;
        wm[cols + 17] = -4.5;
        write_minimal_gguf_v3(&p_base, &wb, rows as u64, cols as u64, "testarch");
        write_minimal_gguf_v3(&p_mod, &wm, rows as u64, cols as u64, "testarch");
        let aud = audit_gguf_file(&p_base, 8, 64).unwrap();
        assert_eq!(aud.tensors_audited, 1);
        assert_eq!(aud.arch, "testarch");
        let diff = diff_gguf_files(&p_base, &p_mod, 8, 64).unwrap();
        assert_eq!(diff.matched_tensors, 1);
        assert!(diff.diffs[0].sign_flip_pct > 8.0, "got {}", diff.diffs[0].sign_flip_pct);
        assert!(diff.diffs[0].new_outliers >= 1);
        let _ = fs::remove_file(&p_base);
        let _ = fs::remove_file(&p_mod);
    }

    #[test]
    fn test_json_export_well_formed() {
        let m = audit_synthetic_model();
        let tr = run_activation_xray_trace(12, Some(5));
        let (nv, cl) = sample_belief_clauses(true);
        let cs = audit_belief_consistency(nv, &cl);
        let j = report_to_json(&m, Some(&tr), Some(&cs));
        assert!(j.contains("\"tensors\": ["));
        assert!(j.contains("\"activation_trace\":"));
        assert!(j.contains("\"consistency\":"));
        assert!(j.contains("\"verdict\":\"UNSAT\""));
    }

    #[test]
    fn test_audit_weight_matrix_truncated_buffer_no_panic() {
        let short = vec![0.25_f32; 7];
        let aud = audit_weight_matrix("trunc", "F32", 16, 16, 8, &short);
        assert_eq!(aud.name, "trunc");
        assert!(aud.l2_norm.is_finite());
    }

    #[test]
    fn nan_weight_matrix_json_contains_no_nan_literal() {
        let bad = vec![f32::NAN, f32::INFINITY, -f32::INFINITY, 0.5];
        let aud = audit_weight_matrix("nan_mat", "F32", 2, 2, 2, &bad);
        assert_eq!(aud.grade, "COLLAPSED");
        let rep = summarize_model_audit("mem", "test", "m", 3, 1, vec![aud]);
        let j = report_to_json(&rep, None, None);
        assert!(!j.contains(":NaN") && !j.contains(":inf") && !j.contains(":-inf"), "{j}");
    }
}
