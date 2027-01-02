//! Phase 2 LM4 Merge Gate: Neural X-Ray Auditor + Symplectic ZCBF Safety Barrier +
//! LHL-Sketched Randomized SVD Subspace Projection.
//!
//! Strictly acyclic leaf module (`deep_lm4_256m -> deep_lm4_merge_opt`, NEVER reverse!).
//! Operates strictly on primitive `[f32; 64]` / `[[f32; 64]; 16]` slices (matching
//! `SFB_FIBER_DIM == 64`). Zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{now_secs, read_text_with_backup, write_durable_with_backup};
use stackc::hf_linalg_ext::randomized_svd_f64_stream;

use crate::deep_sfb_jspace::{sfb_symplectic_zcbf_step, SfbBarrierField, SFB_FIBER_DIM};
use crate::neural_xray_core::{audit_weight_matrix, diff_weight_matrices};

pub const LM4_RO_ROWS: usize = 16;
pub const LM4_RO_COLS: usize = 64;
const MAX_ROLE_BARRIERS: usize = 8;
const MAX_ROLE_BASIS: usize = 12;
const ZCBF_COS_LIMIT: f32 = 0.72;

#[derive(Clone, Debug)]
pub struct Lm4XrayVerdict {
    pub safe: bool,
    pub eff_rank_ratio: f32,
    pub dead_pct: f32,
    pub excess_kurtosis: f32,
    pub cosine_sim: f32,
    pub sign_flip_pct: f32,
    pub new_outliers: usize,
    pub grade: String,
    pub reason: String,
}

fn flatten_ro(ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS]) -> ([f32; LM4_RO_ROWS * LM4_RO_COLS], bool) {
    let mut flat = [0.0_f32; LM4_RO_ROWS * LM4_RO_COLS];
    let mut all_finite = true;
    for (r, row) in ro.iter().enumerate() {
        let base = r * LM4_RO_COLS;
        for (c, &w) in row.iter().enumerate() {
            if !w.is_finite() {
                all_finite = false;
            }
            flat[base + c] = w;
        }
    }
    (flat, all_finite)
}

/// Runs `neural_xray_core` weight-matrix audit and ternary sign-flip diff on a candidate LM4 readout.
/// Rejects non-finite values, rank collapse, dead-weight explosions, outlier spikes, and severe drift.
pub fn xray_audit_lm4_candidate(
    main_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    cand_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
) -> Lm4XrayVerdict {
    let (main_flat, _) = flatten_ro(main_ro);
    let (cand_flat, all_finite) = flatten_ro(cand_ro);
    if !all_finite {
        return Lm4XrayVerdict {
            safe: false,
            eff_rank_ratio: 0.0,
            dead_pct: 100.0,
            excess_kurtosis: 0.0,
            cosine_sim: 0.0,
            sign_flip_pct: 100.0,
            new_outliers: LM4_RO_ROWS * LM4_RO_COLS,
            grade: "COLLAPSED".to_string(),
            reason: "non_finite_weight".to_string(),
        };
    }

    let audit = audit_weight_matrix("lm4_readout", "f32", LM4_RO_ROWS, LM4_RO_ROWS, LM4_RO_COLS, &cand_flat);
    let diff = diff_weight_matrices("lm4_readout", LM4_RO_ROWS, LM4_RO_COLS, &main_flat, &cand_flat);

    let mut reasons = Vec::new();
    if audit.grade == "COLLAPSED" {
        reasons.push("grade_collapsed");
    }
    if audit.dead_pct > 75.0 {
        reasons.push("dead_pct_gt_75");
    }
    if audit.row_eff_rank_ratio < 0.18 {
        reasons.push("rank_collapse");
    }
    if audit.excess_kurtosis > 100.0 {
        reasons.push("kurtosis_spike");
    }
    if diff.cosine_sim < 0.55 && diff.new_outliers > 12 {
        reasons.push("outlier_drift");
    }
    if diff.sign_flip_pct > 45.0 {
        reasons.push("sign_flip_storm");
    }
    let safe = reasons.is_empty();
    let reason = if safe {
        "ok".to_string()
    } else {
        reasons.join(",")
    };
    Lm4XrayVerdict {
        safe,
        eff_rank_ratio: audit.row_eff_rank_ratio,
        dead_pct: audit.dead_pct,
        excess_kurtosis: audit.excess_kurtosis,
        cosine_sim: diff.cosine_sim,
        sign_flip_pct: diff.sign_flip_pct,
        new_outliers: diff.new_outliers,
        grade: audit.grade,
        reason,
    }
}

fn mean_unit_delta_64(
    main_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    other_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
) -> Option<[f32; SFB_FIBER_DIM]> {
    let mut acc = [0.0_f64; SFB_FIBER_DIM];
    for c in 0..LM4_RO_ROWS {
        for j in 0..SFB_FIBER_DIM {
            let d = (other_ro[c][j] - main_ro[c][j]) as f64;
            if d.is_finite() {
                acc[j] += d;
            }
        }
    }
    let sq: f64 = acc.iter().map(|v| v * v).sum();
    if sq < 1e-14 || !sq.is_finite() {
        return None;
    }
    let inv = 1.0 / sq.sqrt();
    let mut out = [0.0_f32; SFB_FIBER_DIM];
    for (slot, &v) in out.iter_mut().zip(acc.iter()) {
        *slot = (v * inv) as f32;
    }
    Some(out)
}

#[derive(Clone, Debug, Default)]
pub struct RoleMergeHistory {
    pub rejected_barriers: Vec<[f32; SFB_FIBER_DIM]>,
    pub accepted_basis: Vec<[f64; SFB_FIBER_DIM]>,
    pub accepted_subspace_hits: usize,
    pub xray_blocks: usize,
    pub zcbf_deflections_total: u64,
    pub last_seed_hex: String,
}

#[derive(Clone, Debug)]
pub struct Lm4MergeOptP2State {
    pub version: usize,
    pub updated_ts: u64,
    pub roles: [RoleMergeHistory; 4],
}

impl Default for Lm4MergeOptP2State {
    fn default() -> Self {
        Self {
            version: 1,
            updated_ts: now_secs(),
            roles: [
                RoleMergeHistory::default(),
                RoleMergeHistory::default(),
                RoleMergeHistory::default(),
                RoleMergeHistory::default(),
            ],
        }
    }
}

pub fn lm4_merge_opt_state_path(ws: &Path) -> PathBuf {
    ws.join("target")
        .join("deep_lm_vault")
        .join("checkpoints")
        .join("lm4_merge_opt_p2.state")
}

fn cache_slot() -> &'static Mutex<Lm4MergeOptP2State> {
    static STORE: OnceLock<Mutex<Lm4MergeOptP2State>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(Lm4MergeOptP2State::default()))
}

fn fmt_vec64_f32(v: &[f32; SFB_FIBER_DIM]) -> String {
    v.iter()
        .map(|x| format!("{:.4}", if x.is_finite() { *x } else { 0.0 }))
        .collect::<Vec<_>>()
        .join(",")
}

fn fmt_vec64_f64(v: &[f64; SFB_FIBER_DIM]) -> String {
    v.iter()
        .map(|x| format!("{:.4}", if x.is_finite() { *x } else { 0.0 }))
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_vec64_f32(s: &str) -> Option<[f32; SFB_FIBER_DIM]> {
    let mut out = [0.0_f32; SFB_FIBER_DIM];
    let mut count = 0usize;
    for tok in s.split(',') {
        if count >= SFB_FIBER_DIM {
            break;
        }
        let v = tok.trim().parse::<f32>().ok()?;
        if !v.is_finite() {
            return None;
        }
        out[count] = v;
        count += 1;
    }
    if count == SFB_FIBER_DIM { Some(out) } else { None }
}

fn parse_vec64_f64(s: &str) -> Option<[f64; SFB_FIBER_DIM]> {
    let mut out = [0.0_f64; SFB_FIBER_DIM];
    let mut count = 0usize;
    for tok in s.split(',') {
        if count >= SFB_FIBER_DIM {
            break;
        }
        let v = tok.trim().parse::<f64>().ok()?;
        if !v.is_finite() {
            return None;
        }
        out[count] = v;
        count += 1;
    }
    if count == SFB_FIBER_DIM { Some(out) } else { None }
}

pub fn serialize_lm4_merge_opt(st: &Lm4MergeOptP2State) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str(&format!("DCLM4P2|ver={}|upd_ts={}\n", st.version, st.updated_ts));
    for (r_idx, rh) in st.roles.iter().enumerate() {
        out.push_str(&format!(
            "ROLE|idx={}|sub_hits={}|xray_blk={}|zcbf_def={}|seed={}\n",
            r_idx, rh.accepted_subspace_hits, rh.xray_blocks, rh.zcbf_deflections_total, rh.last_seed_hex,
        ));
        for b in &rh.rejected_barriers {
            out.push_str(&format!("BAR|idx={}|v={}\n", r_idx, fmt_vec64_f32(b)));
        }
        for v in &rh.accepted_basis {
            out.push_str(&format!("BAS|idx={}|v={}\n", r_idx, fmt_vec64_f64(v)));
        }
    }
    out
}

pub fn parse_lm4_merge_opt(txt: &str) -> Lm4MergeOptP2State {
    let mut st = Lm4MergeOptP2State::default();
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("DCLM4P2|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "ver" => st.version = v.parse().unwrap_or(1),
                        "upd_ts" => st.updated_ts = v.parse().unwrap_or(st.updated_ts),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("ROLE|") {
            let mut idx = 4usize;
            let mut rh = RoleMergeHistory::default();
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "idx" => idx = v.parse().unwrap_or(4),
                        "sub_hits" => rh.accepted_subspace_hits = v.parse().unwrap_or(0),
                        "xray_blk" => rh.xray_blocks = v.parse().unwrap_or(0),
                        "zcbf_def" => rh.zcbf_deflections_total = v.parse().unwrap_or(0),
                        "seed" => rh.last_seed_hex = v.trim().to_string(),
                        _ => {}
                    }
                }
            }
            if idx < 4 {
                st.roles[idx] = rh;
            }
        } else if let Some(rest) = tr.strip_prefix("BAR|") {
            let mut idx = 4usize;
            let mut vec_opt = None;
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "idx" => idx = v.parse().unwrap_or(4),
                        "v" => vec_opt = parse_vec64_f32(v),
                        _ => {}
                    }
                }
            }
            if idx < 4 && st.roles[idx].rejected_barriers.len() < MAX_ROLE_BARRIERS {
                if let Some(v) = vec_opt {
                    st.roles[idx].rejected_barriers.push(v);
                }
            }
        } else if let Some(rest) = tr.strip_prefix("BAS|") {
            let mut idx = 4usize;
            let mut vec_opt = None;
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "idx" => idx = v.parse().unwrap_or(4),
                        "v" => vec_opt = parse_vec64_f64(v),
                        _ => {}
                    }
                }
            }
            if idx < 4 && st.roles[idx].accepted_basis.len() < MAX_ROLE_BASIS {
                if let Some(v) = vec_opt {
                    st.roles[idx].accepted_basis.push(v);
                }
            }
        }
    }
    st
}

pub fn load_lm4_merge_opt_into_cache(ws: &Path) {
    let loaded = read_text_with_backup(&lm4_merge_opt_state_path(ws), "DCLM4P2|")
        .map(|(txt, _)| parse_lm4_merge_opt(&txt))
        .unwrap_or_default();
    if let Ok(mut g) = cache_slot().lock() {
        *g = loaded;
    }
}

pub fn save_lm4_merge_opt_from_cache(ws: &Path) -> Result<(), String> {
    let payload = if let Ok(mut g) = cache_slot().lock() {
        g.updated_ts = now_secs();
        serialize_lm4_merge_opt(&g)
    } else {
        return Err("lm4_merge_opt_lock_poisoned".to_string());
    };
    write_durable_with_backup(&lm4_merge_opt_state_path(ws), payload.as_bytes())
}

pub fn get_role_barriers_and_basis(role_idx: usize) -> (Vec<[f32; SFB_FIBER_DIM]>, Vec<[f64; SFB_FIBER_DIM]>) {
    let r = role_idx % 4;
    if let Ok(g) = cache_slot().lock() {
        (g.roles[r].rejected_barriers.clone(), g.roles[r].accepted_basis.clone())
    } else {
        (Vec::new(), Vec::new())
    }
}

pub fn record_role_merge_accepted(
    role_idx: usize,
    main_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    new_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    seed_hex: &str,
    zcbf_deflections: u32,
    via_subspace: bool,
) {
    let r = role_idx % 4;
    let Some(dir) = mean_unit_delta_64(main_ro, new_ro) else {
        return;
    };
    let mut dir64 = [0.0_f64; SFB_FIBER_DIM];
    for (slot, &v) in dir64.iter_mut().zip(dir.iter()) {
        *slot = v as f64;
    }
    if let Ok(mut g) = cache_slot().lock() {
        let rh = &mut g.roles[r];
        if rh.accepted_basis.len() >= MAX_ROLE_BASIS {
            rh.accepted_basis.remove(0);
        }
        rh.accepted_basis.push(dir64);
        rh.zcbf_deflections_total = rh.zcbf_deflections_total.saturating_add(zcbf_deflections as u64);
        if via_subspace {
            rh.accepted_subspace_hits = rh.accepted_subspace_hits.saturating_add(1);
        }
        if !seed_hex.is_empty() {
            rh.last_seed_hex = seed_hex.to_string();
        }
    }
}

pub fn record_role_merge_rejected(
    role_idx: usize,
    main_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    train_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    seed_hex: &str,
    xray_blocked: bool,
) {
    let r = role_idx % 4;
    let dir_opt = mean_unit_delta_64(main_ro, train_ro);
    if let Ok(mut g) = cache_slot().lock() {
        let rh = &mut g.roles[r];
        if let Some(dir) = dir_opt {
            if rh.rejected_barriers.len() >= MAX_ROLE_BARRIERS {
                rh.rejected_barriers.remove(0);
            }
            rh.rejected_barriers.push(dir);
        }
        if xray_blocked {
            rh.xray_blocks = rh.xray_blocks.saturating_add(1);
        }
        if !seed_hex.is_empty() {
            rh.last_seed_hex = seed_hex.to_string();
        }
    }
}

/// Projects a `16 x 64` readout delta onto its top-`rank` denoised singular subspace via
/// LHL-sketched `randomized_svd_f64_stream`, optionally blending 30% onto the historical
/// accepted-merge subspace when at least 3 accepted basis vectors have accumulated.
pub fn rsvd_subspace_project_readout_delta(
    main_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    train_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    rank: usize,
    accepted_basis: &[[f64; SFB_FIBER_DIM]],
    stream: &mut DeepEntropyStream,
) -> [[f32; LM4_RO_COLS]; LM4_RO_ROWS] {
    let mut delta = [0.0_f64; LM4_RO_ROWS * LM4_RO_COLS];
    for c in 0..LM4_RO_ROWS {
        for j in 0..LM4_RO_COLS {
            let d = (train_ro[c][j] - main_ro[c][j]) as f64;
            delta[c * LM4_RO_COLS + j] = if d.is_finite() { d } else { 0.0 };
        }
    }

    let r_use = rank.clamp(1, 8);
    let (u, s, vt) = randomized_svd_f64_stream(&delta, LM4_RO_ROWS, LM4_RO_COLS, r_use, 4, 1, stream);
    let r_actual = s.len();
    let mut recon = [0.0_f64; LM4_RO_ROWS * LM4_RO_COLS];
    for c in 0..LM4_RO_ROWS {
        for j in 0..LM4_RO_COLS {
            let mut acc = 0.0_f64;
            for k in 0..r_actual {
                acc += u[c * r_actual + k] * s[k] * vt[k * LM4_RO_COLS + j];
            }
            recon[c * LM4_RO_COLS + j] = acc;
        }
    }

    if accepted_basis.len() >= 3 {
        let m_bas = accepted_basis.len().min(MAX_ROLE_BASIS);
        let mut b_mat = Vec::with_capacity(m_bas * LM4_RO_COLS);
        for row in accepted_basis.iter().take(m_bas) {
            b_mat.extend_from_slice(row);
        }
        let b_rank = 4usize.min(m_bas);
        let (_ub, sb, vbt) =
            randomized_svd_f64_stream(&b_mat, m_bas, LM4_RO_COLS, b_rank, 2, 1, stream);
        let bk = sb.len();
        if bk > 0 {
            for c in 0..LM4_RO_ROWS {
                let row_off = c * LM4_RO_COLS;
                let mut proj = [0.0_f64; LM4_RO_COLS];
                for p in 0..bk {
                    let vp = &vbt[p * LM4_RO_COLS..(p + 1) * LM4_RO_COLS];
                    let mut dot = 0.0_f64;
                    for j in 0..LM4_RO_COLS {
                        dot += recon[row_off + j] * vp[j];
                    }
                    for j in 0..LM4_RO_COLS {
                        proj[j] += dot * vp[j];
                    }
                }
                for j in 0..LM4_RO_COLS {
                    recon[row_off + j] = 0.70 * recon[row_off + j] + 0.30 * proj[j];
                }
            }
        }
    }

    let mut out = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
    for (c, row) in out.iter_mut().enumerate() {
        let off = c * LM4_RO_COLS;
        for (j, slot) in row.iter_mut().enumerate() {
            let v = recon[off + j] as f32;
            *slot = if v.is_finite() { v } else { 0.0 };
        }
    }
    out
}

/// Applies symplectic ZCBF safety projection across all 16 readout rows and `rec_state`,
/// deflecting updates away from previously rejected barrier directions along safe tangents.
pub fn zcbf_project_readout_and_rec(
    main_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    delta_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    main_rec: &[f32; LM4_RO_COLS],
    train_rec: &[f32; LM4_RO_COLS],
    alpha: f32,
    barriers: &[[f32; SFB_FIBER_DIM]],
) -> ([[f32; LM4_RO_COLS]; LM4_RO_ROWS], [f32; LM4_RO_COLS], u32) {
    let field = SfbBarrierField::from_forbidden_vecs(barriers, ZCBF_COS_LIMIT);
    let mut next_ro = *main_ro;
    let mut total_def = 0u32;
    for c in 0..LM4_RO_ROWS {
        let step = sfb_symplectic_zcbf_step(&main_ro[c], &delta_ro[c], alpha, &field);
        total_def = total_def.saturating_add(step.deflections);
        for (slot, &val) in next_ro[c].iter_mut().zip(step.next_f.iter()) {
            *slot = val.clamp(-6.0, 6.0);
        }
    }
    let mut delta_rec = [0.0_f32; LM4_RO_COLS];
    for ((slot, &tr), &mn) in delta_rec.iter_mut().zip(train_rec.iter()).zip(main_rec.iter()) {
        *slot = tr - mn;
    }
    let rec_step = sfb_symplectic_zcbf_step(main_rec, &delta_rec, alpha * 0.5, &field);
    total_def = total_def.saturating_add(rec_step.deflections);
    let mut next_rec = [0.0_f32; LM4_RO_COLS];
    for (slot, &val) in next_rec.iter_mut().zip(rec_step.next_f.iter()) {
        *slot = val.clamp(-4.0, 4.0);
    }
    (next_ro, next_rec, total_def)
}

/// Replaces blind deterministic Gray-code basin hops with ZCBF-deflected LHL Rademacher jumps.
pub fn lm4_zcbf_basin_hop_readout(
    role_idx: usize,
    main_ro: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    train_ro: &mut [[f32; LM4_RO_COLS]; LM4_RO_ROWS],
    scale: f32,
    stream: &mut DeepEntropyStream,
) -> u32 {
    let (barriers, _) = get_role_barriers_and_basis(role_idx);
    let field = SfbBarrierField::from_forbidden_vecs(&barriers, ZCBF_COS_LIMIT);
    let s = scale.clamp(1e-4, 0.08);
    let mut total_def = 0u32;
    for (c, tr_row) in train_ro.iter_mut().enumerate() {
        let mut pert = [0.0_f32; LM4_RO_COLS];
        for p in &mut pert {
            *p = (stream.next_rademacher_f64() as f32) * s;
        }
        let step = sfb_symplectic_zcbf_step(&main_ro[c], &pert, 1.0, &field);
        total_def = total_def.saturating_add(step.deflections);
        for (slot, &val) in tr_row.iter_mut().zip(step.next_f.iter()) {
            *slot = (0.50 * (*slot) + 0.50 * val).clamp(-6.0, 6.0);
        }
    }
    total_def
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn xray_catches_collapsed_and_exploding_readout_and_passes_healthy() {
        let mut healthy_main = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
        let mut healthy_cand = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
        for r in 0..LM4_RO_ROWS {
            for c in 0..LM4_RO_COLS {
                let v = (((r * 13 + c * 7) as f32) * 0.29).sin() * 0.08;
                healthy_main[r][c] = v;
                healthy_cand[r][c] = v + (((r + c * 3) as f32) * 0.17).cos() * 0.008;
            }
        }
        let ok = xray_audit_lm4_candidate(&healthy_main, &healthy_cand);
        assert!(ok.safe, "expected healthy candidate safe, got {:?}", ok);

        let mut nan_cand = healthy_cand;
        nan_cand[3][5] = f32::NAN;
        assert!(!xray_audit_lm4_candidate(&healthy_main, &nan_cand).safe);

        let collapsed_cand = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
        let v_col = xray_audit_lm4_candidate(&healthy_main, &collapsed_cand);
        assert!(!v_col.safe, "expected collapsed candidate rejected: {:?}", v_col);
    }

    #[test]
    fn zcbf_deflects_unsafe_rejected_direction_and_preserves_safe_tangent() {
        let mut base = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
        let mut unsafe_delta = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
        let mut barrier = [0.0_f32; LM4_RO_COLS];
        barrier[0] = 1.0;
        for r in 0..LM4_RO_ROWS {
            base[r][0] = 0.70;
            base[r][1] = 0.70;
            unsafe_delta[r][0] = 0.90; // pushes straight into forbidden barrier[0]
            unsafe_delta[r][2] = 0.25;
        }
        let (next_ro, _next_rec, defs) = zcbf_project_readout_and_rec(
            &base,
            &unsafe_delta,
            &base[0],
            &base[0],
            0.35,
            &[barrier],
        );
        assert!(defs > 0, "expected ZCBF barrier deflections");
        for row in &next_ro {
            let n = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            let cos = row[0] / n.max(1e-6);
            assert!(cos <= ZCBF_COS_LIMIT + 1e-3, "barrier violated: cos={cos}");
        }
    }

    #[test]
    fn rsvd_subspace_denoise_preserves_signal_and_strips_high_freq_noise() {
        let mut s = DeepEntropyStream::from_seed_bytes([0x88u8; 32], "rsvd_denoise", false);
        let main_ro = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
        let mut clean = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
        let mut noisy = [[0.0_f32; LM4_RO_COLS]; LM4_RO_ROWS];
        for r in 0..LM4_RO_ROWS {
            for c in 0..LM4_RO_COLS {
                let sig = ((r as f32) * 0.25).sin() * ((c as f32) * 0.19).cos() * 0.5;
                clean[r][c] = sig;
                noisy[r][c] = sig + (s.next_normal_f64() as f32) * 0.08;
            }
        }
        let denoised = rsvd_subspace_project_readout_delta(&main_ro, &noisy, 2, &[], &mut s);
        let mse = |a: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS], b: &[[f32; LM4_RO_COLS]; LM4_RO_ROWS]| -> f32 {
            let mut sum = 0.0_f32;
            for r in 0..LM4_RO_ROWS {
                for c in 0..LM4_RO_COLS {
                    let d = a[r][c] - b[r][c];
                    sum += d * d;
                }
            }
            sum / ((LM4_RO_ROWS * LM4_RO_COLS) as f32)
        };
        assert!(
            mse(&denoised, &clean) < mse(&noisy, &clean) * 0.5,
            "expected rSVD denoised MSE ({}) < half noisy MSE ({})",
            mse(&denoised, &clean),
            mse(&noisy, &clean)
        );
    }

    #[test]
    fn lm4_merge_opt_p2_durable_persistence_round_trip() {
        let dir = std::env::temp_dir().join(format!("stackc_lm4p2_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = Lm4MergeOptP2State::default();
        st.roles[1].accepted_subspace_hits = 7;
        st.roles[1].xray_blocks = 2;
        st.roles[1].zcbf_deflections_total = 19;
        st.roles[1].last_seed_hex = "a".repeat(64);
        let mut bv = [0.0_f32; SFB_FIBER_DIM];
        bv[0] = 1.0;
        st.roles[1].rejected_barriers.push(bv);
        let mut bas = [0.0_f64; SFB_FIBER_DIM];
        bas[1] = 1.0;
        st.roles[1].accepted_basis.push(bas);

        let txt = serialize_lm4_merge_opt(&st);
        write_durable_with_backup(&lm4_merge_opt_state_path(&dir), txt.as_bytes()).expect("save");
        let parsed = parse_lm4_merge_opt(
            &read_text_with_backup(&lm4_merge_opt_state_path(&dir), "DCLM4P2|")
                .expect("read")
                .0,
        );
        assert_eq!(parsed.roles[1].accepted_subspace_hits, 7);
        assert_eq!(parsed.roles[1].xray_blocks, 2);
        assert_eq!(parsed.roles[1].zcbf_deflections_total, 19);
        assert_eq!(parsed.roles[1].rejected_barriers.len(), 1);
        assert_eq!(parsed.roles[1].accepted_basis.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
