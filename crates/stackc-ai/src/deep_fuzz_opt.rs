//! Phase 3 LHL Differential Fuzzing & Soundness Verification Engine.
//!
//! Strictly acyclic leaf module (`deep_bug_hunt -> deep_fuzz_opt -> deep_foundry_opt`,
//! NEVER imports `deep_bug_hunt`). Zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.

use std::time::Instant;

use stackc::compiler_facade::optimizer::optimize_program;
use stackc::compiler_facade::parser::parse_source;
use stackc::compiler_facade::verifier::verify_program;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::hypersat::verify_clauses_model;
use stackc::math_m14_facade::deep_egraph::{
    eg_parse_expr, eg_verify_equiv, egraph_saturate_and_extract, EgCostModel,
};
use stackc::math_m14_facade::deep_egraph_opt::eg_verify_certified;
use stackc::sat_portfolio::hsat_pf_solve_portfolio_lhl;
use stackc::vm::run_program;

use crate::deep_foundry_opt::synthesize_lhl_egraph_expr;

#[derive(Clone, Debug)]
pub struct FuzzDiscrepancy {
    pub oracle: &'static str,
    pub case_idx: usize,
    pub seed_hex: String,
    pub symptom: String,
    pub snippet: String,
}

#[derive(Clone, Debug, Default)]
pub struct FuzzSuiteReport {
    pub vm_opt_cases: usize,
    pub egraph_cases: usize,
    pub sat_cases: usize,
    pub discrepancies: Vec<FuzzDiscrepancy>,
    pub seed_hex: String,
    pub receipt_sha256: String,
    pub elapsed_ms: f64,
}

fn gen_stackc_int_program(stream: &mut DeepEntropyStream) -> String {
    const OPS: [&str; 3] = ["+", "-", "*"];
    let a = (stream.next_usize(65) as i64) - 32;
    let b = (stream.next_usize(65) as i64) - 32;
    let c = (stream.next_usize(33) as i64) - 16;
    let op1 = OPS[stream.next_usize(OPS.len())];
    let op2 = OPS[stream.next_usize(OPS.len())];
    let variant = stream.next_usize(4);
    let expr = match variant {
        0 => format!("(i_a {op1} i_b) {op2} (i_c + 0)"),
        1 => format!("(i_a * 1) {op1} (i_b * 8)"),
        2 => format!("(i_a {op1} i_b) + (i_c - i_c)"),
        _ => format!("(i_a * 2) {op1} (i_b {op2} i_c)"),
    };
    let branch = if (stream.next_u64() & 1) == 0 {
        "if (i_a > i_b) { i_r = i_r + 1; }"
    } else {
        "if (i_b >= i_c) { i_r = i_r - 3; }"
    };
    format!(
        "@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void {{\n  i_a = {a};\n  i_b = {b};\n  i_c = {c};\n  i_r = {expr};\n  {branch}\n  print(i_r);\n  clear i_a i_b i_c i_r;\n}}"
    )
}

/// Differentially fuzzes `parse -> verify -> run_program` against
/// `parse -> optimize_program -> verify -> run_program` on LHL-generated programs.
pub fn fuzz_stackc_opt_vm_differential(
    n_progs: usize,
    stream: &mut DeepEntropyStream,
) -> (usize, Vec<FuzzDiscrepancy>) {
    let seed_hex = stream.receipt().seed_hex;
    let mut ran = 0usize;
    let mut bugs = Vec::new();
    for idx in 0..n_progs {
        let src = gen_stackc_int_program(stream);
        let Ok(prog) = parse_source(&src) else {
            continue;
        };
        let rep_raw = verify_program(&prog, None);
        if !rep_raw.ok {
            continue;
        }
        let (opt_prog, _) = optimize_program(&prog);
        let rep_opt = verify_program(&opt_prog, None);
        if !rep_opt.ok {
            bugs.push(FuzzDiscrepancy {
                oracle: "stackc_opt_verify",
                case_idx: idx,
                seed_hex: seed_hex.clone(),
                symptom: format!("optimized program failed verify: {:?}", rep_opt.diagnostics),
                snippet: src.replace('\n', " "),
            });
            continue;
        }
        let r_raw = run_program(&prog, &rep_raw);
        let r_opt = run_program(&opt_prog, &rep_opt);
        ran += 1;
        if r_raw.ok != r_opt.ok || r_raw.stdout != r_opt.stdout {
            bugs.push(FuzzDiscrepancy {
                oracle: "stackc_opt_vm_diff",
                case_idx: idx,
                seed_hex: seed_hex.clone(),
                symptom: format!(
                    "raw=(ok={},out={:?}) vs opt=(ok={},out={:?})",
                    r_raw.ok, r_raw.stdout, r_opt.ok, r_opt.stdout
                ),
                snippet: src.replace('\n', " "),
            });
        }
    }
    (ran, bugs)
}

/// Differentially checks `egraph_saturate_and_extract` equivalence against `eg_verify_certified`.
pub fn fuzz_egraph_rewrite_differential(
    n_exprs: usize,
    stream: &mut DeepEntropyStream,
) -> (usize, Vec<FuzzDiscrepancy>) {
    let seed_hex = stream.receipt().seed_hex;
    let mut ran = 0usize;
    let mut bugs = Vec::new();
    for idx in 0..n_exprs {
        let (expr, _, _) = synthesize_lhl_egraph_expr(idx % 4, stream);
        let Ok(er) = egraph_saturate_and_extract(&expr, EgCostModel::Latency, 6) else {
            continue;
        };
        let (Ok(orig), Ok(opt)) = (eg_parse_expr(&er.orig_expr), eg_parse_expr(&er.opt_expr)) else {
            continue;
        };
        ran += 1;
        let eq_basic = eg_verify_equiv(&orig, &opt);
        let (cert_tag, cert_ok) = eg_verify_certified(&orig, &opt);
        if er.verified_equiv && (!eq_basic || !cert_ok) {
            bugs.push(FuzzDiscrepancy {
                oracle: "egraph_cert_diff",
                case_idx: idx,
                seed_hex: seed_hex.clone(),
                symptom: format!(
                    "verified_equiv=true but basic={} cert_ok={} ({}) for {} => {}",
                    eq_basic, cert_ok, cert_tag, er.orig_expr, er.opt_expr
                ),
                snippet: expr,
            });
        }
    }
    (ran, bugs)
}

/// Differentially fuzzes `hsat_pf_solve_portfolio_lhl` on planted-SAT 3-CNF + conflict UNSAT.
pub fn fuzz_sat_portfolio_differential(
    n_sat: usize,
    stream: &mut DeepEntropyStream,
) -> (usize, Vec<FuzzDiscrepancy>) {
    let seed_hex = stream.receipt().seed_hex;
    let mut ran = 0usize;
    let mut bugs = Vec::new();
    for idx in 0..n_sat {
        let n_vars = 12 + stream.next_usize(9); // 12..=20
        let assign: Vec<bool> = (0..n_vars).map(|_| (stream.next_u64() & 1) == 1).collect();
        let n_clauses = 36 + stream.next_usize(25);
        let mut clauses = Vec::with_capacity(n_clauses);
        for _ in 0..n_clauses {
            let mut cl = Vec::with_capacity(3);
            let mut sat_lit = false;
            for k in 0..3 {
                let v = stream.next_usize(n_vars);
                let mut pos = (stream.next_u64() & 1) == 1;
                if k == 2 && !sat_lit {
                    pos = assign[v];
                }
                if pos == assign[v] {
                    sat_lit = true;
                }
                let lit = (v as i32) + 1;
                cl.push(if pos { lit } else { -lit });
            }
            clauses.push(cl);
        }
        let res = hsat_pf_solve_portfolio_lhl(n_vars, &clauses, true, 4096, false, stream);
        ran += 1;
        let verified = if res.outcome.verdict == "SAT" {
            verify_clauses_model(&clauses, &res.outcome.model)
        } else {
            0
        };
        if res.outcome.verdict != "SAT" || verified != clauses.len() {
            bugs.push(FuzzDiscrepancy {
                oracle: "sat_portfolio_planted",
                case_idx: idx,
                seed_hex: seed_hex.clone(),
                symptom: format!(
                    "expected SAT({}/{}) got {}({}/{}) worker={}",
                    clauses.len(), clauses.len(), res.outcome.verdict, verified, clauses.len(), res.winner_worker
                ),
                snippet: format!("vars={} clauses={}", n_vars, clauses.len()),
            });
        }
    }

    // Guaranteed-UNSAT 3-variable full 8-clause conflict instance
    let mut unsat_cl = Vec::with_capacity(8);
    for mask in 0..8u8 {
        let l1 = if (mask & 1) != 0 { 1 } else { -1 };
        let l2 = if (mask & 2) != 0 { 2 } else { -2 };
        let l3 = if (mask & 4) != 0 { 3 } else { -3 };
        unsat_cl.push(vec![l1, l2, l3]);
    }
    let u_res = hsat_pf_solve_portfolio_lhl(3, &unsat_cl, true, 2048, false, stream);
    ran += 1;
    if u_res.outcome.verdict != "UNSAT" {
        bugs.push(FuzzDiscrepancy {
            oracle: "sat_portfolio_unsat",
            case_idx: n_sat,
            seed_hex,
            symptom: format!("expected UNSAT on 3-var conflict, got {}", u_res.outcome.verdict),
            snippet: "full_3var_8clause_unsat".into(),
        });
    }
    (ran, bugs)
}

/// Runs the full LHL-seeded differential fuzz suite using a caller-supplied stream (replayable).
pub fn run_lhl_differential_fuzz_suite_with_stream(
    n_progs: usize,
    n_exprs: usize,
    n_sat: usize,
    stream: &mut DeepEntropyStream,
) -> FuzzSuiteReport {
    let t0 = Instant::now();
    let (vm_opt_cases, mut bugs) = fuzz_stackc_opt_vm_differential(n_progs, stream);
    let (egraph_cases, eg_bugs) = fuzz_egraph_rewrite_differential(n_exprs, stream);
    let (sat_cases, sat_bugs) = fuzz_sat_portfolio_differential(n_sat, stream);
    bugs.extend(eg_bugs);
    bugs.extend(sat_bugs);
    let rcpt = stream.receipt();
    FuzzSuiteReport {
        vm_opt_cases,
        egraph_cases,
        sat_cases,
        discrepancies: bugs,
        seed_hex: rcpt.seed_hex,
        receipt_sha256: rcpt.receipt_sha256,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Runs the differential fuzz suite seeded with fresh hardware LHL entropy.
pub fn run_lhl_differential_fuzz_suite(
    n_progs: usize,
    n_exprs: usize,
    n_sat: usize,
) -> FuzzSuiteReport {
    let mut stream = DeepEntropyStream::from_hw_lhl("deep_bug_hunt_fuzz");
    run_lhl_differential_fuzz_suite_with_stream(n_progs, n_exprs, n_sat, &mut stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lhl_diff_fuzz_vm_optimizer_egraph_sat_zero_discrepancies() {
        let mut s = DeepEntropyStream::from_seed_bytes([0x5Fu8; 32], "fuzz_unit_test", false);
        let rep = run_lhl_differential_fuzz_suite_with_stream(12, 12, 6, &mut s);
        assert_eq!(rep.vm_opt_cases, 12);
        assert_eq!(rep.egraph_cases, 12);
        assert_eq!(rep.sat_cases, 7);
        assert!(rep.discrepancies.is_empty(), "bugs={:?}", rep.discrepancies);
        assert_eq!(rep.seed_hex.len(), 64);
    }

    #[test]
    fn lhl_diff_fuzz_deterministic_replay_matches_exact_cases() {
        let mut s1 = DeepEntropyStream::from_hw_lhl("fuzz_replay");
        let r1 = run_lhl_differential_fuzz_suite_with_stream(6, 6, 3, &mut s1);
        let mut s2 = DeepEntropyStream::from_seed_hex(&r1.seed_hex, "fuzz_replay")
            .expect("valid seed hex");
        let r2 = run_lhl_differential_fuzz_suite_with_stream(6, 6, 3, &mut s2);
        assert_eq!(r1.vm_opt_cases, r2.vm_opt_cases);
        assert_eq!(r1.egraph_cases, r2.egraph_cases);
        assert_eq!(r1.sat_cases, r2.sat_cases);
        assert_eq!(r1.receipt_sha256, r2.receipt_sha256);
    }
}
