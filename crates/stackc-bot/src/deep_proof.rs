//! Unified 12-Gate Self-Proofing & Verification Certificate Engine for `sc_top_runs_deep_calc`.
//!
//! Runs deterministic hardware, PE/SHA-256 parity, checkpoint durability, Win32 UI asset,
//! DAG architecture, zero-bug, LM4 checkpoint, corpus balance, learning handbook parity,
//! unified `<= 2 MB/s` net budget, neural pipe liveness, SAE/SAI integrity, and SIMD/conic
//! math gates, then commits an atomic `.tmp` + `.bak` signed certificate in
//! `DEEP_CALC_PROOF_LEDGER.txt` (and mirrors to `sae_lib`).
//!
//! Acyclic (`fan_out = 7`), pure Rust `std`, zero `.unwrap()` in production code.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use stackc_ai::deep_calc::{
    benchmark_simd_dot_vs_scalar, check_update, resolve_installed_daemon_exe, DeepCalcConfig,
};
use crate::deep_calc_stats_ui::verify_stats_ui_assets;
use crate::deep_calc_tray::verify_tray_assets;
use stackc_ai::deep_docs_facade::{
    deep_checkpoint::{load_checkpoint, verify_checkpoint_roundtrip_assets},
    deep_io::{
        compute_workspace_fingerprint, now_secs, read_text_lossy, read_text_with_backup,
        resolve_sae_lib_dir_for_digest, sanitize_field, write_durable_with_backup,
    },
    deep_net::{snapshot_unified_net, UNIFIED_NET_MAX_BYTES_PER_SEC},
};
use stackc_ai::deep_facade::{
    deep_arch_audit::{load_arch_audit_state, run_codebase_arch_audit},
    deep_bug_hunt::load_bug_hunt_state,
    deep_neural_pipe::load_or_init_neural_pipe,
};
use stackc_lm::deep_lm_curriculum::LEARNING_MATERIALS_FILE;
use stackc::sae;

pub const PROOF_LEDGER_FILE: &str = "DEEP_CALC_PROOF_LEDGER.txt";
const PROOF_MAGIC: &str = "PROOF1|";

#[derive(Clone, Debug)]
pub struct DeepCalcProofGate {
    pub id: &'static str,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Debug)]
pub struct DeepCalcProofReport {
    pub ts: u64,
    pub ws_fp: String,
    pub passed: usize,
    pub total: usize,
    pub score_pct: f64,
    pub cert_sha16: String,
    pub gates: Vec<DeepCalcProofGate>,
    pub ledger_path: String,
    pub sae_lib_path: String,
}

fn has_valid_pe_header(path: &Path) -> bool {
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    bytes.len() >= 4096 && bytes.starts_with(b"MZ")
}

fn parse_kb_line<'a>(kb_txt: &'a str, prefix: &str) -> Option<&'a str> {
    kb_txt.lines().find_map(|l| l.trim().strip_prefix(prefix))
}

fn parse_fraction_kv(line: &str, key: &str) -> Option<(usize, usize)> {
    let pos = line.find(key)?;
    let tok = line[pos + key.len()..]
        .split(['|', ';', ' ', '\t', '\r', '\n'])
        .next()
        .unwrap_or("");
    let (a, b) = tok.split_once('/')?;
    let num = a.trim().parse::<usize>().ok()?;
    let den = b.trim().parse::<usize>().ok()?;
    Some((num, den))
}

fn parse_f64_kv(line: &str, key: &str) -> Option<f64> {
    for part in line.split(['|', ';', ' ', '\t', '\r', '\n']) {
        if let Some(v) = part.strip_prefix(key) {
            let trimmed = v.trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E');
            if let Ok(parsed) = trimmed.parse::<f64>() {
                return Some(parsed);
            }
        }
    }
    None
}

fn count_ext_files(dir: &Path, ext: &str) -> usize {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.filter_map(Result::ok)
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case(ext))
                .unwrap_or(false)
        })
        .count()
}

fn collect_ext_stems(dir: &Path, ext: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let dir_tag = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let Ok(rd) = fs::read_dir(dir) else {
        return out;
    };
    for e in rd.flatten() {
        let p = e.path();
        let ext_ok = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case(ext))
            .unwrap_or(false);
        if ext_ok {
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                out.insert(format!("{}/{}", dir_tag, stem.to_ascii_lowercase()));
            }
        }
    }
    out
}

/// Computes the deterministic 16-hex SHA-256 fingerprint for a certificate gate sequence.
pub fn compute_proof_cert_sha16(ws_fp: &str, passed: usize, total: usize, gates: &[DeepCalcProofGate]) -> String {
    let mut material = format!("PROOF_CERT|ws={}|passed={}/{}", ws_fp, passed, total);
    for g in gates {
        material.push_str(&format!("\n{}|{}|{}", g.id, g.passed, g.detail));
    }
    sae::sc_sha256_str(&material).chars().take(16).collect()
}

fn write_proof_ledger_durable(
    workspace: &Path,
    rep: &DeepCalcProofReport,
) -> Result<(String, String), String> {
    let mut lines = Vec::with_capacity(rep.gates.len() + 2);
    lines.push(format!(
        "PROOF1|passed={}|total={}|score={:.1}|cert={}|ts={}|ws_fp={}",
        rep.passed,
        rep.total,
        rep.score_pct,
        rep.cert_sha16,
        rep.ts,
        sanitize_field(&rep.ws_fp)
    ));
    for g in &rep.gates {
        lines.push(format!(
            "GATE|id={}|pass={}|detail={}",
            g.id,
            g.passed,
            sanitize_field(&g.detail)
        ));
    }
    let payload = lines.join("\n") + "\n";
    let ws_path = workspace.join(PROOF_LEDGER_FILE);
    write_durable_with_backup(&ws_path, payload.as_bytes())?;

    let mut lib_out = String::new();
    let is_real_ws = workspace.join("Cargo.toml").is_file() && workspace.join("src").join("lib.rs").is_file();
    if is_real_ws {
        let dir = resolve_sae_lib_dir_for_digest();
        if dir.is_dir() {
            let dest = dir.join(PROOF_LEDGER_FILE);
            if write_durable_with_backup(&dest, payload.as_bytes()).is_ok() {
                lib_out = dest.to_string_lossy().into_owned();
            }
        }
    }
    Ok((ws_path.to_string_lossy().into_owned(), lib_out))
}

/// Runs all 12 self-proofing verification gates across `sc_top_runs_deep_calc` and signs `DEEP_CALC_PROOF_LEDGER.txt`.
pub fn run_deep_calc_proof(cfg: &DeepCalcConfig, cur_exe: &Path) -> DeepCalcProofReport {
    let ws = &cfg.workspace;
    let ts = now_secs();
    let ws_fp = compute_workspace_fingerprint(ws);
    let kb_txt = read_text_lossy(&ws.join("DEEP_CALC_KB.txt")).unwrap_or_default();
    let mut gates = Vec::with_capacity(12);

    // Gate 1: Binary PE & SHA-256 parity with installed daemon
    let target_exe = resolve_installed_daemon_exe(cfg, cur_exe);
    let upd_valid_pe = has_valid_pe_header(&cfg.update_source);
    let runs_valid_pe = has_valid_pe_header(&cfg.sc_top_runs_bin);
    let upd = check_update(&target_exe, &cfg.update_source);
    let g1_pass = upd_valid_pe && runs_valid_pe && upd.reason == "up_to_date";
    gates.push(DeepCalcProofGate {
        id: "binary_pe_sha256_parity",
        passed: g1_pass,
        detail: format!(
            "upd_pe={},runs_pe={},reason={},target={}",
            upd_valid_pe,
            runs_valid_pe,
            upd.reason,
            target_exe.display()
        ),
    });

    // Gate 2: Phase checkpoint atomic + .bak roundtrip durability
    let ckpt = load_checkpoint(ws);
    let g2_pass = verify_checkpoint_roundtrip_assets(&ckpt);
    gates.push(DeepCalcProofGate {
        id: "checkpoint_durability",
        passed: g2_pass,
        detail: format!("cycle={},phase={},recov={}", ckpt.cycle_id, ckpt.last_completed_phase, ckpt.recoveries_total),
    });

    // Gate 3: Native tray, dashboard & dual-chat UI assets
    let tray_ok = verify_tray_assets();
    let stats_ok = verify_stats_ui_assets();
    gates.push(DeepCalcProofGate {
        id: "ui_tray_chat_assets",
        passed: tray_ok && stats_ok,
        detail: format!("tray_ok={},stats_ui_ok={}", tray_ok, stats_ok),
    });

    // Gate 4: Architecture DAG health == 100, 0 open, 0 cycles, 0 monoliths, 0 dups
    let mut arch_st = load_arch_audit_state(ws);
    if arch_st.scans_total == 0 {
        if let Ok((fresh, _, _)) = run_codebase_arch_audit(ws, false) {
            arch_st = fresh;
        }
    }
    let arch_open = arch_st.open_p0 + arch_st.open_p1 + arch_st.open_p2;
    let g4_pass = arch_st.scans_total > 0
        && arch_st.arch_health == 100
        && arch_open == 0
        && arch_st.cycles_detected == 0
        && arch_st.monolith_files == 0
        && arch_st.dup_fn_groups == 0;
    gates.push(DeepCalcProofGate {
        id: "arch_dag_health",
        passed: g4_pass,
        detail: format!(
            "health={}/100,open={},monoliths={},dups={},cycles={}",
            arch_st.arch_health, arch_open, arch_st.monolith_files, arch_st.dup_fn_groups, arch_st.cycles_detected
        ),
    });

    // Gate 5: Zero open static bug-hunt findings
    let bug_st = load_bug_hunt_state(ws);
    let bug_open = bug_st.open_critical + bug_st.open_high + bug_st.open_medium + bug_st.open_low;
    let g5_pass = bug_st.scans_total > 0 && bug_open == 0 && bug_st.open_critical == 0 && bug_st.open_high == 0;
    gates.push(DeepCalcProofGate {
        id: "bug_hunt_zero_open",
        passed: g5_pass,
        detail: format!(
            "open={},C={},H={},scans={}",
            bug_open, bug_st.open_critical, bug_st.open_high, bug_st.scans_total
        ),
    });

    // Gate 6: LM4 4+4 x 256 MiB O(1) inference & FNV-64 checkpoint finite state
    let (lm_outs, lm_st) = stackc_ai::deep_calc::deep_lm_facade::infer_all_4_mains_o1(ws, "deep_calc proof");
    let g6_pass = lm_st.mean_val_loss.is_finite()
        && lm_st.mean_anchor_loss.is_finite()
        && lm_st.train_steps > 0
        && lm_outs.iter().all(|o| o.confidence.is_finite());
    gates.push(DeepCalcProofGate {
        id: "lm4_checkpoint_fnv64",
        passed: g6_pass,
        detail: format!(
            "steps={},val={:.4},anc={:.4},recov={}",
            lm_st.train_steps, lm_st.mean_val_loss, lm_st.mean_anchor_loss, lm_st.power_recoveries
        ),
    });

    // Gate 7: Corpus vault capacity, 4-domain anchor coverage & domain balance
    let vault = stackc_ai::deep_calc::deep_lm_facade::load_vault_state(ws);
    let mut dom_totals: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dom_anchors: BTreeMap<&str, usize> = BTreeMap::new();
    for d in ["qwen_reason", "rwkv_reason", "sc_mgmt", "harness_evo"] {
        dom_totals.insert(d, 0);
        dom_anchors.insert(d, 0);
    }
    for sh in &vault.shards {
        if let Some(c) = dom_totals.get_mut(sh.domain.as_str()) {
            *c += 1;
        }
        if sh.anchor {
            if let Some(a) = dom_anchors.get_mut(sh.domain.as_str()) {
                *a += 1;
            }
        }
    }
    let total_shards = vault.shards.len();
    let max_dom = dom_totals.values().copied().max().unwrap_or(0);
    let max_share = if total_shards > 0 {
        (max_dom as f64) / (total_shards as f64)
    } else {
        1.0
    };
    let trit_covered = vault.shards.iter().filter(|s| s.trit_sig.active_count() > 0).count();
    let trit_ok = total_shards == 0 || trit_covered * 100 >= total_shards * 98;
    let rag_hits = stackc_ai::deep_calc::deep_lm_facade::retrieve_vault_rag_baltrit64(
        ws,
        "hyperfocal conic ecstatica tspline baltrit64",
        None,
        2,
    );
    let rag_uniq = rag_hits.len() < 2 || rag_hits[0].sha16 != rag_hits[1].sha16;
    let rag_ok = !rag_hits.is_empty() && rag_uniq;
    let notes_sum = stackc_ai::deep_calc::deep_lm_facade::summarize_neural_notes(ws);
    let notes_hits = stackc_ai::deep_calc::deep_lm_facade::retrieve_neural_notes(
        ws,
        "hyperfocal conic ecstatica",
        None,
        1,
    );
    let notes_ok = notes_sum.bytes <= stackc_ai::deep_calc::deep_lm_facade::MAX_NEURAL_NOTES_BYTES
        && (notes_sum.count == 0
            || (notes_sum.trit_covered == notes_sum.count && !notes_hits.is_empty()));
    let all_anc_ok = dom_anchors.values().all(|&a| a >= 5);
    let g7_pass = vault.total_bytes <= stackc_ai::deep_calc::deep_lm_facade::LM_VAULT_MAX_BYTES
        && all_anc_ok
        && max_share <= 0.60
        && total_shards >= 20
        && trit_ok
        && rag_ok
        && notes_ok;
    gates.push(DeepCalcProofGate {
        id: "vault_balance_simhash",
        passed: g7_pass,
        detail: format!(
            "shards={},bytes={},max_share={:.1}%,anc_min={},trit={}/{},rag_ok={},notes={}({:.1}KB)",
            total_shards,
            vault.total_bytes,
            max_share * 100.0,
            dom_anchors.values().copied().min().unwrap_or(0),
            trit_covered,
            total_shards,
            rag_ok,
            notes_sum.count,
            (notes_sum.bytes as f64) / 1024.0
        ),
    });

    // Gate 8: Curated learning materials handbook + sae_lib mirror SHA-256 parity
    let ws_hb = ws.join(LEARNING_MATERIALS_FILE);
    let ws_hb_len = fs::metadata(&ws_hb).map(|m| m.len()).unwrap_or(0);
    let ws_hb_sha = sae::sc_sha256_file(&ws_hb.to_string_lossy());
    let lib_dir = resolve_sae_lib_dir_for_digest();
    let lib_hb = lib_dir.join(LEARNING_MATERIALS_FILE);
    let mirror_ok = if lib_hb.is_file() {
        sae::sc_sha256_file(&lib_hb.to_string_lossy()) == ws_hb_sha
    } else {
        true
    };
    let g8_pass = ws_hb_len >= 2048 && !ws_hb_sha.is_empty() && mirror_ok;
    gates.push(DeepCalcProofGate {
        id: "learning_handbook_parity",
        passed: g8_pass,
        detail: format!("bytes={},mirror_ok={}", ws_hb_len, mirror_ok),
    });

    // Gate 9: Unified internet cap <= 2 MB/s (16 Mbit/s)
    let net_snap = snapshot_unified_net(ws);
    let g9_pass = net_snap.cap_bps <= UNIFIED_NET_MAX_BYTES_PER_SEC
        && net_snap.avg_bps <= (net_snap.cap_bps as f64);
    gates.push(DeepCalcProofGate {
        id: "unified_net_budget",
        passed: g9_pass,
        detail: format!(
            "enabled={},cap_bps={},avg_bps={:.1},ok_req={}/{}",
            net_snap.enabled, net_snap.cap_bps, net_snap.avg_bps, net_snap.ok_requests, net_snap.total_requests
        ),
    });

    // Gate 10: Neural pipe liveness & zero resolved zombie arch/bug tasks
    let pipe_st = load_or_init_neural_pipe(ws);
    let open_arch_ids: HashSet<String> = arch_st
        .findings
        .iter()
        .filter(|f| f.status == "OPEN")
        .map(|f| f.id.clone())
        .collect();
    let open_bug_ids: HashSet<String> = bug_st
        .findings
        .iter()
        .filter(|f| f.status == "OPEN")
        .map(|f| f.id.clone())
        .collect();
    let stale_arch = pipe_st
        .tasks
        .iter()
        .filter(|t| t.source == "arch_audit" && !open_arch_ids.contains(&t.id))
        .count();
    let stale_bug = pipe_st
        .tasks
        .iter()
        .filter(|t| t.source == "bug_hunt" && !open_bug_ids.contains(&t.id))
        .count();
    let g10_pass = stale_arch == 0 && stale_bug == 0 && (pipe_st.admitted_total > 0 || pipe_st.tasks.is_empty());
    gates.push(DeepCalcProofGate {
        id: "neural_pipe_liveness",
        passed: g10_pass,
        detail: format!(
            "tasks={},admit={},stale_arch={},stale_bug={},bias={:.2}",
            pipe_st.tasks.len(), pipe_st.admitted_total, stale_arch, stale_bug, pipe_st.bias
        ),
    });

    // Gate 11: SAE / SAI archive parity & 0 duplicate groups
    let ex_dir = ws.join("examples");
    let games_dir = ws.join("games");
    let sae_cnt = count_ext_files(&ex_dir, "sae") + count_ext_files(&games_dir, "sae");
    let sai_cnt = count_ext_files(&ex_dir, "sai") + count_ext_files(&games_dir, "sai");
    let mut sae_stems = collect_ext_stems(&ex_dir, "sae");
    sae_stems.extend(collect_ext_stems(&games_dir, "sae"));
    let mut sai_stems = collect_ext_stems(&ex_dir, "sai");
    sai_stems.extend(collect_ext_stems(&games_dir, "sai"));
    let paired = sae_stems.intersection(&sai_stems).count();
    let sae_kb = parse_kb_line(&kb_txt, "SAE|").unwrap_or("");
    let kb_sae = parse_fraction_kv(sae_kb, "sae=");
    let kb_sai = parse_fraction_kv(sae_kb, "sai=");
    let kb_rans = parse_fraction_kv(sae_kb, "rans=");
    let kb_avg_ratio = parse_f64_kv(sae_kb, "avg_ratio=").unwrap_or(0.0);
    let dup_grp = parse_f64_kv(sae_kb, "dup_grp=").unwrap_or(1.0);
    let g11_pass = sae_cnt >= 1
        && sae_cnt == sai_cnt
        && paired == sae_cnt
        && kb_sae == Some((sae_cnt, sae_cnt))
        && kb_sai == Some((sai_cnt, sai_cnt))
        && kb_rans == Some((sae_cnt, sae_cnt))
        && kb_avg_ratio >= 1.75
        && dup_grp == 0.0;
    gates.push(DeepCalcProofGate {
        id: "sae_library_integrity",
        passed: g11_pass,
        detail: format!(
            "disk={}/{},paired={}/{},kb_sae={:?},avg_ratio={:.2},rans={:?},dup_grp={:.0}",
            sae_cnt, sai_cnt, paired, sae_cnt, kb_sae, kb_avg_ratio, kb_rans, dup_grp
        ),
    });

    // Gate 12: SIMD AVX2 parity & Conic + Solver accuracy
    let (_, _, _, simd_diff) = benchmark_simd_dot_vs_scalar(256, 200);
    let solver_ok = parse_kb_line(&kb_txt, "SOLVER|")
        .map(|l| l.contains("ok=true"))
        .unwrap_or(false);
    let conic_err = parse_kb_line(&kb_txt, "HF_CONIC|")
        .and_then(|l| parse_f64_kv(l, "err="))
        .unwrap_or(1.0);
    let m14_ok = stackc::math_m14_facade::verify_m14_math_stack();
    let g12_pass = simd_diff <= 1e-5 && solver_ok && conic_err <= 1e-4 && m14_ok;
    gates.push(DeepCalcProofGate {
        id: "simd_and_conic_math",
        passed: g12_pass,
        detail: format!("simd_diff={:.2e},solver_ok={},conic_err={:.5},m14_ok={}", simd_diff, solver_ok, conic_err, m14_ok),
    });

    let passed = gates.iter().filter(|g| g.passed).count();
    let total = gates.len();
    let score_pct = if total > 0 {
        (passed as f64) * 100.0 / (total as f64)
    } else {
        0.0
    };
    let cert_sha16 = compute_proof_cert_sha16(&ws_fp, passed, total, &gates);

    let mut rep = DeepCalcProofReport {
        ts,
        ws_fp,
        passed,
        total,
        score_pct,
        cert_sha16,
        gates,
        ledger_path: ws.join(PROOF_LEDGER_FILE).to_string_lossy().into_owned(),
        sae_lib_path: String::new(),
    };
    if let Ok((wp, lp)) = write_proof_ledger_durable(ws, &rep) {
        rep.ledger_path = wp;
        rep.sae_lib_path = lp;
    }
    rep
}

/// Loads the latest persisted proof header from `DEEP_CALC_PROOF_LEDGER.txt` (with `.bak` fallback).
pub fn read_proof_ledger_summary(workspace: &Path) -> Option<(usize, usize, String, bool)> {
    let p = workspace.join(PROOF_LEDGER_FILE);
    let (txt, used_bak) = read_text_with_backup(&p, PROOF_MAGIC)?;
    let hdr = txt.lines().find_map(|l| l.trim().strip_prefix(PROOF_MAGIC))?;
    let mut passed = 0usize;
    let mut total = 0usize;
    let mut cert = String::new();
    for kv in hdr.split('|') {
        if let Some((k, v)) = kv.split_once('=') {
            match k {
                "passed" => passed = v.parse().unwrap_or(0),
                "total" => total = v.parse().unwrap_or(0),
                "cert" => cert = v.to_string(),
                _ => {}
            }
        }
    }
    if total == 0 {
        None
    } else {
        Some((passed, total, cert, used_bak))
    }
}

pub fn format_proof_compact(rep: &DeepCalcProofReport) -> String {
    format!(
        "passed={}/{}|score={:.1}%|cert={}|ts={}",
        rep.passed, rep.total, rep.score_pct, rep.cert_sha16, rep.ts
    )
}

pub fn check_valid_pe_file(path: &Path) -> bool {
    has_valid_pe_header(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proof_certificate_is_deterministic_and_sensitive_to_gate_state() {
        let g1 = vec![
            DeepCalcProofGate {
                id: "g_a",
                passed: true,
                detail: "ok".into(),
            },
            DeepCalcProofGate {
                id: "g_b",
                passed: true,
                detail: "ok".into(),
            },
        ];
        let c1 = compute_proof_cert_sha16("fp1", 2, 2, &g1);
        let c2 = compute_proof_cert_sha16("fp1", 2, 2, &g1);
        assert_eq!(c1.len(), 16);
        assert_eq!(c1, c2);

        let mut g2 = g1.clone();
        g2[1].passed = false;
        let c3 = compute_proof_cert_sha16("fp1", 1, 2, &g2);
        assert_ne!(c1, c3);
    }

    #[test]
    fn proof_ledger_writes_and_parses_cleanly() {
        let dir = std::env::temp_dir().join(format!("stackc_proof_ledger_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        let gates = vec![DeepCalcProofGate {
            id: "simd_and_conic_math",
            passed: true,
            detail: "simd_diff=0.00e0".into(),
        }];
        let rep = DeepCalcProofReport {
            ts: 123456,
            ws_fp: "ws_test".into(),
            passed: 1,
            total: 1,
            score_pct: 100.0,
            cert_sha16: compute_proof_cert_sha16("ws_test", 1, 1, &gates),
            gates,
            ledger_path: String::new(),
            sae_lib_path: String::new(),
        };
        assert!(write_proof_ledger_durable(&dir, &rep).is_ok());
        // Corrupt primary to verify .bak fallback path works when an earlier backup exists
        assert!(write_proof_ledger_durable(&dir, &rep).is_ok());
        fs::write(dir.join(PROOF_LEDGER_FILE), b"CORRUPT").unwrap();
        let parsed = read_proof_ledger_summary(&dir).expect("ledger recovers from .bak");
        assert_eq!(parsed.0, 1);
        assert_eq!(parsed.1, 1);
        assert_eq!(parsed.2, rep.cert_sha16);
        assert!(parsed.3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn check_update_rejects_corrupt_pe_header() {
        let dir = std::env::temp_dir().join(format!("stackc_proof_pe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        let cur = dir.join("cur.exe");
        let src = dir.join("bad_src.exe");
        let mut pe_bytes = vec![0u8; 4096];
        pe_bytes[0] = b'M';
        pe_bytes[1] = b'Z';
        fs::write(&cur, &pe_bytes).unwrap();
        fs::write(&src, vec![0x7f; 4096]).unwrap();
        assert!(check_valid_pe_file(&cur));
        assert!(!check_valid_pe_file(&src));
        let chk = check_update(&cur, &src);
        assert!(!chk.source_valid_pe);
        assert_eq!(chk.reason, "invalid_pe_header");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sae_stability_floor_threshold_check() {
        let healthy = "SAE|sae=25/25|sai=25/25|avg_ratio=1.86|rans=25/25|dup_grp=0";
        assert_eq!(parse_fraction_kv(healthy, "rans="), Some((25, 25)));
        assert!(parse_f64_kv(healthy, "avg_ratio=").unwrap_or(0.0) >= 1.75);

        let regressed = "SAE|sae=25/25|sai=25/25|avg_ratio=1.60|rans=24/25|dup_grp=0";
        assert!(parse_f64_kv(regressed, "avg_ratio=").unwrap_or(0.0) < 1.75);
        assert_ne!(parse_fraction_kv(regressed, "rans="), Some((25, 25)));
    }
}
