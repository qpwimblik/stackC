//! Phase 3 Closed-Loop Architectural Self-Healing Gate:
//! `neural_xray_core` HyperSAT MUS Consistency Auditor, `SWAR21` + `SqrtRlsLinUcb<8>` Pareto
//! Debt Ranker, and Transactional Apply-with-Auto-Rollback Refactor Patch Sandbox.
//!
//! Strictly acyclic leaf module (`deep_arch_audit -> deep_arch_heal`, NEVER reverse!).
//! Zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{now_secs, sanitize_field, write_atomic_str};
use stackc::deep_neuro_math::{
    hf_conformal_warp_feat, swar21_pack_objectives, swar21_pareto_nondominated, SqrtRlsLinUcb,
};
use stackc_lm::deep_aisat_encoder::aisat_check_arch_refactor_sat;
use stackc_lm::neural_xray_core::{audit_belief_consistency, NamedClause};

pub const ARCH_HEAL_LEDGER_REL: &str = "target/deep_lm_vault/checkpoints/arch_heal_ledger.txt";
pub const ARCH_SANDBOX_REL: &str = "target/deep_lm_vault/patch_sandbox";

#[derive(Clone, Debug)]
pub struct ArchConsistencyVerdict {
    pub consistent: bool,
    pub mus_clauses: Vec<String>,
    pub total_clauses: usize,
    pub summary: String,
}

/// Encodes architectural health invariants into 6 boolean variables and extracts the minimal
/// unsatisfiable subset (MUS) via `neural_xray_core::audit_belief_consistency`.
pub fn audit_arch_invariants_mus(
    arch_health: usize,
    cycles: usize,
    open_p0: usize,
    monoliths: usize,
    dup_groups: usize,
    high_hubs: usize,
) -> ArchConsistencyVerdict {
    let clauses = vec![
        // Policy clauses: healthy architecture requires zero cycles, zero P0s, and bounded debt
        NamedClause { id: "P1".into(), label: "policy_zero_cycles".into(), lits: vec![-6, 1] },
        NamedClause { id: "P2".into(), label: "policy_zero_p0".into(), lits: vec![-6, 2] },
        NamedClause { id: "P3".into(), label: "policy_bounded_monoliths".into(), lits: vec![-6, 3] },
        NamedClause { id: "P4".into(), label: "policy_bounded_dups".into(), lits: vec![-6, 4] },
        NamedClause { id: "P5".into(), label: "policy_bounded_hubs".into(), lits: vec![-6, 5] },
        // Observed workspace facts
        NamedClause {
            id: "O1".into(),
            label: format!("obs_cycles={cycles}"),
            lits: vec![if cycles == 0 { 1 } else { -1 }],
        },
        NamedClause {
            id: "O2".into(),
            label: format!("obs_open_p0={open_p0}"),
            lits: vec![if open_p0 == 0 { 2 } else { -2 }],
        },
        NamedClause {
            id: "O3".into(),
            label: format!("obs_monoliths={monoliths}"),
            lits: vec![if monoliths <= 4 { 3 } else { -3 }],
        },
        NamedClause {
            id: "O4".into(),
            label: format!("obs_dups={dup_groups}"),
            lits: vec![if dup_groups <= 20 { 4 } else { -4 }],
        },
        NamedClause {
            id: "O5".into(),
            label: format!("obs_hubs={high_hubs}"),
            lits: vec![if high_hubs <= 4 { 5 } else { -5 }],
        },
        // Target policy claim: assert healthy architecture (var 6 = true)
        NamedClause {
            id: "C1".into(),
            label: format!("claim_healthy_arch={arch_health}"),
            lits: vec![6],
        },
    ];
    let rep = audit_belief_consistency(6, &clauses);
    let consistent = rep.verdict != "UNSAT";
    let mus_clauses = rep.minimal_core_labels;
    let summary = if consistent {
        format!("CONSISTENT|clauses={}|health={}", rep.total_clauses, arch_health)
    } else {
        format!(
            "CONFLICT|mus=[{}]|health={}",
            mus_clauses.join(","),
            arch_health
        )
    };
    ArchConsistencyVerdict {
        consistent,
        mus_clauses,
        total_clauses: rep.total_clauses,
        summary,
    }
}

#[derive(Clone, Debug)]
pub struct ArchDebtItem {
    pub id: String,
    pub priority_rank: u8, // 0=P0, 1=P1, 2=P2
    pub impact_roi: f64,
    pub category_weight: f64,
    pub seen_count: usize,
    pub target: String,
}

#[derive(Clone, Debug)]
pub struct RankedArchDebt {
    pub id: String,
    pub target: String,
    pub pareto_nd: bool,
    pub ucb_score: f64,
    pub impact_roi: f64,
}

/// Ranks architectural debt via `SWAR21` 3-objective Pareto dominance + `SqrtRlsLinUcb<8>` with
/// LHL Thompson tie-breaking (non-dominated items strictly precede dominated ones).
pub fn rank_arch_debt_pareto(
    items: &[ArchDebtItem],
    stream: &mut DeepEntropyStream,
) -> Vec<RankedArchDebt> {
    if items.is_empty() {
        return Vec::new();
    }
    let packed: Vec<u64> = items
        .iter()
        .map(|it| {
            let roi_n = (it.impact_roi / 5.0).clamp(0.0, 1.0);
            let urg_n = match it.priority_rank {
                0 => 1.0,
                1 => 0.72,
                _ => 0.42,
            };
            let stab_n = (1.0 / (1.0 + 0.15 * (it.seen_count as f64))).clamp(0.1, 1.0);
            swar21_pack_objectives(roi_n, urg_n, stab_n)
        })
        .collect();
    let nd = swar21_pareto_nondominated(&packed);
    let rls = SqrtRlsLinUcb::new([0.45, 0.35, 0.25, 0.18, 0.12, 0.10, 0.08, 0.08], 0.0, 0.45, 0.96);

    let mut ranked: Vec<RankedArchDebt> = items
        .iter()
        .enumerate()
        .map(|(i, it)| {
            let roi_n = (it.impact_roi / 5.0).clamp(0.0, 1.0);
            let urg_n = match it.priority_rank {
                0 => 1.0,
                1 => 0.72,
                _ => 0.42,
            };
            let x = [
                hf_conformal_warp_feat(roi_n, 0.5, 1.6),
                hf_conformal_warp_feat(urg_n, 0.5, 1.6),
                hf_conformal_warp_feat(it.category_weight.clamp(0.0, 1.0), 0.5, 1.5),
                hf_conformal_warp_feat((it.seen_count as f64).ln_1p(), 1.5, 0.8),
                if nd[i] { 0.8 } else { -0.2 },
                0.0,
                0.0,
                0.0,
            ];
            let (_mu, sigma, ucb) = rls.predict_with_ucb(&x, 0.35);
            let jitter = 0.05 * sigma * stream.next_normal_f64();
            RankedArchDebt {
                id: it.id.clone(),
                target: it.target.clone(),
                pareto_nd: nd[i],
                ucb_score: ucb + jitter,
                impact_roi: it.impact_roi,
            }
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.pareto_nd
            .cmp(&a.pareto_nd)
            .then_with(|| b.ucb_score.total_cmp(&a.ucb_score))
            .then_with(|| b.impact_roi.total_cmp(&a.impact_roi))
    });
    ranked
}

#[derive(Clone, Debug)]
pub struct StagedFilePatch {
    pub rel_path: String,
    pub original_snippet: String,
    pub replacement_snippet: String,
    pub rationale: String,
}

#[derive(Clone, Debug)]
pub struct PatchGateVerdict {
    pub passed: bool,
    pub syntax_ok: bool,
    pub safety_ok: bool,
    pub sat_ok: bool,
    pub cargo_ok: bool,
    pub applied: bool,
    pub rolled_back: bool,
    pub seed_hex: String,
    pub receipt_sha256: String,
    pub diagnostic: String,
}

fn is_safe_rel_path(rel: &str) -> bool {
    if rel.trim().is_empty() || rel.contains("..") || rel.starts_with('/') || rel.starts_with('\\') {
        return false;
    }
    !Path::new(rel).is_absolute()
}

fn replacement_introduces_unsafe_pattern(snippet: &str) -> Option<&'static str> {
    for line in snippet.lines() {
        let code = line.split("//").next().unwrap_or("");
        if code.contains(".unwrap(") {
            return Some("forbidden_unwrap");
        }
        if code.contains(".expect(") {
            return Some("forbidden_expect");
        }
        if code.contains("unsafe {") {
            return Some("forbidden_unsafe_block");
        }
        if code.contains("todo!(") {
            return Some("forbidden_todo_macro");
        }
        if code.contains("unimplemented!(") {
            return Some("forbidden_unimplemented_macro");
        }
    }
    None
}

fn brace_balance_delta(text: &str) -> i32 {
    let mut bal = 0i32;
    for b in text.bytes() {
        if b == b'{' {
            bal += 1;
        } else if b == b'}' {
            bal -= 1;
        }
    }
    bal
}

fn append_arch_heal_ledger(ws: &Path, line: &str) {
    let p: PathBuf = ws.join(ARCH_HEAL_LEDGER_REL);
    if let Some(parent) = p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut existing = fs::read_to_string(&p).unwrap_or_default();
    existing.push_str(line);
    existing.push('\n');
    let _ = write_atomic_str(&p, &existing);
}

/// Verifies a staged refactor patch through Safety, Syntax/Brace, AI-SAT, and optional
/// transactional apply-with-auto-rollback command verification.
pub fn verify_staged_refactor_patch(
    ws: &Path,
    patch: &StagedFilePatch,
    apply_to_workspace: bool,
    verify_cmd: Option<(&str, &[&str])>,
) -> PatchGateVerdict {
    let stream = DeepEntropyStream::from_hw_lhl("arch_heal_gate");
    let rcpt = stream.receipt();
    let fail = |syntax_ok: bool, safety_ok: bool, sat_ok: bool, cargo_ok: bool, rolled_back: bool, msg: String| {
        PatchGateVerdict {
            passed: false,
            syntax_ok,
            safety_ok,
            sat_ok,
            cargo_ok,
            applied: false,
            rolled_back,
            seed_hex: rcpt.seed_hex.clone(),
            receipt_sha256: rcpt.receipt_sha256.clone(),
            diagnostic: msg,
        }
    };

    if !is_safe_rel_path(&patch.rel_path) || patch.original_snippet.is_empty() {
        return fail(false, false, false, false, false, "invalid_path_or_empty_snippet".into());
    }
    if let Some(why) = replacement_introduces_unsafe_pattern(&patch.replacement_snippet) {
        return fail(true, false, false, false, false, why.into());
    }

    let abs_path = ws.join(&patch.rel_path);
    let Ok(orig_text) = fs::read_to_string(&abs_path) else {
        return fail(false, true, false, false, false, "target_file_unreadable".into());
    };
    let match_count = orig_text.matches(&patch.original_snippet).count();
    if match_count != 1 {
        return fail(
            false,
            true,
            false,
            false,
            false,
            format!("expected_unique_match_got_{match_count}"),
        );
    }

    let patched_text = orig_text.replacen(&patch.original_snippet, &patch.replacement_snippet, 1);
    let old_bal = brace_balance_delta(&orig_text);
    let new_bal = brace_balance_delta(&patched_text);
    if old_bal != new_bal {
        return fail(
            false,
            true,
            false,
            false,
            false,
            format!("brace_balance_mismatch_{old_bal}_vs_{new_bal}"),
        );
    }

    let old_loc = orig_text.lines().count();
    let new_loc = patched_text.lines().count();
    let sat_chk = aisat_check_arch_refactor_sat(new_loc, 240, 8, 0, 0);
    let sat_ok = sat_chk.sat || new_loc <= old_loc;
    if !sat_ok {
        return fail(true, true, false, false, false, format!("aisat_reject:{}", sat_chk.repair_hint));
    }

    let mut applied = false;
    let mut rolled_back = false;
    let cargo_ok;
    if apply_to_workspace {
        if let Err(e) = write_atomic_str(&abs_path, &patched_text) {
            return fail(true, true, true, false, false, format!("apply_write_err:{e}"));
        }
        let (cmd, args): (&str, &[&str]) = verify_cmd.unwrap_or(("cargo", &["check", "--lib"]));
        let ok = Command::new(cmd)
            .args(args)
            .current_dir(ws)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        cargo_ok = ok;
        if ok {
            applied = true;
        } else {
            let _ = write_atomic_str(&abs_path, &orig_text);
            rolled_back = true;
        }
    } else {
        let sandbox_dir = ws.join(ARCH_SANDBOX_REL);
        let _ = fs::create_dir_all(&sandbox_dir);
        let flat_name = patch.rel_path.replace(['/', '\\'], "_");
        if let Err(e) = write_atomic_str(&sandbox_dir.join(flat_name), &patched_text) {
            return fail(true, true, true, false, false, format!("sandbox_write_err:{e}"));
        }
        cargo_ok = match verify_cmd {
            Some((cmd, args)) => Command::new(cmd)
                .args(args)
                .current_dir(ws)
                .status()
                .map(|s| s.success())
                .unwrap_or(false),
            None => true,
        };
    }

    let passed = cargo_ok && !rolled_back;
    let (_, seal_hex) = rcpt.seal_certificate(&format!("patch:{}", patch.rel_path));
    let ledger_line = format!(
        "DCAHL1|ts={}|file={}|passed={}|applied={}|rolled_back={}|loc={}->{}|seal={}|why={}",
        now_secs(),
        sanitize_field(&patch.rel_path),
        passed,
        applied,
        rolled_back,
        old_loc,
        new_loc,
        seal_hex.get(..12).unwrap_or(seal_hex.as_str()),
        sanitize_field(&patch.rationale),
    );
    append_arch_heal_ledger(ws, &ledger_line);

    PatchGateVerdict {
        passed,
        syntax_ok: true,
        safety_ok: true,
        sat_ok: true,
        cargo_ok,
        applied,
        rolled_back,
        seed_hex: rcpt.seed_hex,
        receipt_sha256: rcpt.receipt_sha256,
        diagnostic: if passed {
            "gate_ok".into()
        } else if rolled_back {
            "verify_cmd_failed_rolled_back".into()
        } else {
            "verify_cmd_failed".into()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_invariants_mus_detects_exact_conflicts_and_passes_clean() {
        let clean = audit_arch_invariants_mus(95, 0, 0, 2, 5, 1);
        assert!(clean.consistent, "expected clean consistent: {:?}", clean);

        let broken = audit_arch_invariants_mus(20, 1, 2, 8, 42, 6);
        assert!(!broken.consistent, "expected conflict MUS");
        assert!(!broken.mus_clauses.is_empty());
    }

    #[test]
    fn arch_debt_pareto_bandit_ranks_nondominated_high_roi_first() {
        let mut s = DeepEntropyStream::from_seed_bytes([0x99u8; 32], "debt_rank", false);
        let items = vec![
            ArchDebtItem { id: "low".into(), priority_rank: 2, impact_roi: 1.0, category_weight: 0.2, seen_count: 10, target: "a.rs".into() },
            ArchDebtItem { id: "top".into(), priority_rank: 0, impact_roi: 4.9, category_weight: 1.0, seen_count: 1, target: "b.rs".into() },
            ArchDebtItem { id: "mid".into(), priority_rank: 1, impact_roi: 3.0, category_weight: 0.6, seen_count: 3, target: "c.rs".into() },
        ];
        let ranked = rank_arch_debt_pareto(&items, &mut s);
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].id, "top");
        assert!(ranked[0].pareto_nd);
    }

    #[test]
    fn staged_patch_gate_rejects_unwrap_and_rolls_back_failed_verify_cmd() {
        let dir = std::env::temp_dir().join(format!("stackc_aheal_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let target = dir.join("sample.rs");
        let original = "pub fn safe_add(a: i64, b: i64) -> i64 { a + b }\n";
        fs::write(&target, original).expect("write");

        // (a) Must reject introducing .unwrap()
        let bad_patch = StagedFilePatch {
            rel_path: "sample.rs".into(),
            original_snippet: "a + b".into(),
            replacement_snippet: "Some(a + b).unwrap()".into(),
            rationale: "bad unwrap".into(),
        };
        let v_bad = verify_staged_refactor_patch(&dir, &bad_patch, false, None);
        assert!(!v_bad.passed && !v_bad.safety_ok);

        // (b) Dry-run safe staged patch must pass without modifying live file
        let good_patch = StagedFilePatch {
            rel_path: "sample.rs".into(),
            original_snippet: "a + b".into(),
            replacement_snippet: "a.saturating_add(b)".into(),
            rationale: "overflow safe".into(),
        };
        let v_dry = verify_staged_refactor_patch(&dir, &good_patch, false, None);
        assert!(v_dry.passed && !v_dry.applied && !v_dry.rolled_back);
        assert_eq!(fs::read_to_string(&target).expect("read"), original);

        // (c) Transactional apply with failing verify_cmd must roll back byte-for-byte
        #[cfg(windows)]
        let fail_cmd: (&str, &[&str]) = ("cmd", &["/C", "exit", "1"]);
        #[cfg(not(windows))]
        let fail_cmd: (&str, &[&str]) = ("sh", &["-c", "exit 1"]);
        let v_rb = verify_staged_refactor_patch(&dir, &good_patch, true, Some(fail_cmd));
        assert!(!v_rb.passed && !v_rb.applied && v_rb.rolled_back);
        assert_eq!(fs::read_to_string(&target).expect("read"), original);
        assert!(dir.join(ARCH_HEAL_LEDGER_REL).is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}
