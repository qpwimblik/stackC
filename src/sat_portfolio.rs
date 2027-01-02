//! Multi-Core Diversified Clause-Sharing SAT Portfolio (`std::thread::scope`).
//!
//! Runs up to 4 heterogeneous workers in parallel (Focused VSIDS CDCL, Stable VMTF CDCL,
//! Bit-Sliced `ProbSat256` / CUDA 1,024-walker phase feeder, and Opposite-Polarity Lookahead CDCL)
//! sharing unit & low-LBD glue clauses (`len <= 4, LBD <= 3`). Zero external crates; zero `.unwrap()`
//! outside `#[cfg(test)]`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::hypersat::{
    enc_lit, generate_preset, parse_formula, preprocess_d2c, reconstruct_model,
    solve_clauses_with_priors, solve_text, verify_clauses_model, verify_drat_rup, CdclSolver,
    SatOutcome, SatSolverPriors,
};
use crate::sat_bitparallel::{hsat_bp_cuda_solve_cached, hsat_bp_probsat256_solve};
use crate::sat_maxsat_ext;

#[derive(Clone, Debug)]
pub struct PortfolioOutcome {
    pub outcome: SatOutcome,
    pub winner_worker: String,
    pub workers_used: usize,
    pub shared_clauses: usize,
    pub used_cuda_sls: bool,
}

fn hsat_pf_pick_lookahead_var(n_vars: usize, clauses: &[Vec<u32>], active_var: &[bool]) -> Option<usize> {
    let mut score = vec![0u32; n_vars];
    for cl in clauses {
        let w = match cl.len() {
            2 => 6u32,
            3 => 2u32,
            _ => 1u32,
        };
        for &l in cl {
            let v = (l >> 1) as usize;
            if v < n_vars && active_var[v] {
                score[v] = score[v].saturating_add(w);
            }
        }
    }
    let mut best_v = None;
    let mut best_s = 0u32;
    for (v, &s) in score.iter().enumerate() {
        if active_var[v] && s > best_s {
            best_s = s;
            best_v = Some(v);
        }
    }
    best_v
}

type PortfolioWin = (String, String, Option<Vec<i8>>, usize, usize, usize, bool);

struct PortfolioShared {
    done: AtomicBool,
    used_cuda_flag: AtomicBool,
    shared_glue: Mutex<Vec<Vec<i32>>>,
    shared_phase: Mutex<Option<Vec<i8>>>,
    shared_count: Mutex<usize>,
    winner: Mutex<Option<PortfolioWin>>,
}

impl PortfolioShared {
    fn new() -> Self {
        Self {
            done: AtomicBool::new(false),
            used_cuda_flag: AtomicBool::new(false),
            shared_glue: Mutex::new(Vec::with_capacity(512)),
            shared_phase: Mutex::new(None),
            shared_count: Mutex::new(0),
            winner: Mutex::new(None),
        }
    }

    fn try_win(&self, win: PortfolioWin) {
        if !self.done.swap(true, Ordering::AcqRel) {
            if let Ok(mut w) = self.winner.lock() {
                *w = Some(win);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn hsat_pf_run_cdcl_worker(
    name: &'static str,
    stable: bool,
    invert_phase: bool,
    force_lit: Option<i32>,
    n_vars: usize,
    pre_clauses: &[Vec<u32>],
    pre_active: &[bool],
    pre_xor: &[crate::hypersat::XorRow],
    max_conflicts: usize,
    priors: Option<&SatSolverPriors>,
    shared: &PortfolioShared,
) {
    let mut solver = CdclSolver::new(n_vars, pre_clauses, pre_active);
    if !pre_xor.is_empty() {
        solver.set_xor_rows(pre_xor.to_vec());
    }
    let mut p = priors.cloned().unwrap_or_default();
    p.prefer_stable = Some(stable);
    if invert_phase {
        p.target_phase = (0..n_vars).map(|v| if (v & 1) == 0 { 0 } else { 1 }).collect();
        p.restart_scale = 1.45;
    }
    solver.apply_ai_priors(&p);
    if let Some(fl) = force_lit {
        let v = (fl.unsigned_abs() as usize).saturating_sub(1);
        if v < n_vars {
            let mut tp = vec![-1i8; n_vars];
            tp[v] = if fl > 0 { 1 } else { 0 };
            solver.re_apply_mid_search_priors(&SatSolverPriors {
                target_phase: tp,
                act_boost: vec![1.0; n_vars.min(v + 1)],
                prefer_stable: Some(stable),
                restart_scale: 1.2,
            });
        }
    }
    if solver.unsat {
        shared.try_win((name.into(), "UNSAT".into(), None, solver.conflicts, solver.propagations, 0, false));
        return;
    }
    let mut seen_glue = 0usize;
    let mut rounds = 0usize;
    while !shared.done.load(Ordering::Acquire) {
        rounds += 1;
        let st = solver.step_conflicts(128, max_conflicts);
        if st == "SAT" {
            shared.try_win((name.into(), "SAT".into(), Some(solver.val.clone()), solver.conflicts, solver.propagations, 0, false));
            return;
        }
        if st == "UNSAT" {
            shared.try_win((name.into(), "UNSAT".into(), None, solver.conflicts, solver.propagations, 0, false));
            return;
        }
        if st == "UNKNOWN" {
            return;
        }
        let exported = solver.export_glue_clauses(4, 16);
        if let Ok(mut sg) = shared.shared_glue.lock() {
            for cl in exported {
                if sg.len() < 512 && !sg.contains(&cl) {
                    sg.push(cl);
                    if let Ok(mut sc) = shared.shared_count.lock() { *sc += 1; }
                }
            }
            if seen_glue < sg.len() && (rounds & 1) == 0 {
                let next_seen = sg.len().min(seen_glue + 16);
                let to_imp: Vec<Vec<i32>> = sg[seen_glue..next_seen].to_vec();
                seen_glue = next_seen;
                drop(sg);
                for cl in to_imp {
                    if !solver.add_runtime_clause(&cl) {
                        shared.try_win((name.into(), "UNSAT".into(), None, solver.conflicts, solver.propagations, 0, false));
                        return;
                    }
                }
            }
        }
        if (rounds & 1) == 1 {
            if let Ok(sp) = shared.shared_phase.lock() {
                if let Some(ref bp) = *sp {
                    solver.re_apply_mid_search_priors(&SatSolverPriors {
                        target_phase: bp.clone(),
                        act_boost: Vec::new(),
                        prefer_stable: None,
                        restart_scale: 0.0,
                    });
                }
            }
        }
    }
}

fn hsat_pf_run_sls_worker(
    n_vars: usize,
    sls_ref: &[Vec<i32>],
    init_ph: Option<&[i8]>,
    use_cuda_sls: bool,
    shared: &PortfolioShared,
) {
    let mut total_flips = 0usize;
    let mut used_cuda = false;
    let mut warm_priors: Option<SatSolverPriors> = None;
    if shared.done.load(Ordering::Acquire) {
        return;
    }
    if use_cuda_sls && n_vars <= 2048 && sls_ref.len() <= 16000 {
        if let Some(go) = hsat_bp_cuda_solve_cached(n_vars, sls_ref, 48, 2026) {
            total_flips += go.flips_total;
            used_cuda = go.used_cuda;
            if used_cuda {
                shared.used_cuda_flag.store(true, Ordering::Release);
            }
            if let Some(m) = go.sat_model {
                shared.try_win(("cuda_sls_1024".into(), "SAT".into(), Some(m), 0, 0, total_flips, used_cuda));
                return;
            }
            warm_priors = Some(SatSolverPriors {
                target_phase: go.best_phase.clone(),
                ..Default::default()
            });
            if let Ok(mut sp) = shared.shared_phase.lock() {
                *sp = Some(go.best_phase);
            }
        }
    }
    let mut cur_priors = warm_priors.or_else(|| {
        init_ph.map(|ph| SatSolverPriors {
            target_phase: ph.to_vec(),
            ..Default::default()
        })
    });
    for _chunk in 0..8usize {
        if shared.done.load(Ordering::Acquire) {
            return;
        }
        let ps_out = solve_clauses_with_priors(
            n_vars,
            sls_ref,
            "probsat",
            false,
            65_000,
            cur_priors.as_ref(),
        );
        total_flips += ps_out.flips;
        if ps_out.verdict == "SAT" && ps_out.ok {
            let wname = if shared.used_cuda_flag.load(Ordering::Acquire) {
                "cuda_probsat"
            } else {
                "probsat_inc"
            };
            shared.try_win((wname.into(), "SAT".into(), Some(ps_out.model), 0, 0, total_flips, used_cuda));
            return;
        }
        if !ps_out.model.is_empty() {
            cur_priors = Some(SatSolverPriors {
                target_phase: ps_out.model,
                ..Default::default()
            });
        }
    }
    for r in 0..4u64 {
        if shared.done.load(Ordering::Acquire) {
            return;
        }
        let bp = hsat_bp_probsat256_solve(n_vars, sls_ref, 128, 91 + r * 37, init_ph);
        total_flips += bp.flips_total;
        if let Some(m) = bp.sat_model {
            shared.try_win(("probsat256_avx2".into(), "SAT".into(), Some(m), 0, 0, total_flips, used_cuda));
            return;
        }
        if let Ok(mut sp) = shared.shared_phase.lock() {
            *sp = Some(bp.best_phase);
        }
    }
}

/// Runs a multi-core clause-sharing portfolio across Focused CDCL, Stable VMTF CDCL,
/// Bit-Sliced `ProbSat256` (+ optional RTX 4050 CUDA 1024-walker boost), and Lookahead CDCL.
pub fn hsat_pf_solve_portfolio(
    n_vars: usize,
    clauses: &[Vec<i32>],
    preproc: bool,
    max_conflicts: usize,
    priors: Option<&SatSolverPriors>,
    use_cuda_sls: bool,
) -> PortfolioOutcome {
    let t0 = Instant::now();
    let n_cl = clauses.len();
    if n_cl == 0 {
        return PortfolioOutcome {
            outcome: SatOutcome {
                ok: true,
                verdict: "SAT".into(),
                num_vars: n_vars,
                num_clauses: 0,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: 0,
                sccs_merged: 0,
                bve_eliminated: 0,
                conflicts: 0,
                propagations: 0,
                flips: 0,
                verified: 0,
                mem_bytes: n_vars,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: vec![0i8; n_vars],
            },
            winner_worker: "trivial".into(),
            workers_used: 1,
            shared_clauses: 0,
            used_cuda_sls: false,
        };
    }

    if n_cl >= 32 && crate::sat_maxsat_ext::hsat_mx_try_php_cardinality_unsat(n_vars, clauses) {
        return PortfolioOutcome {
            outcome: SatOutcome {
                ok: false,
                verdict: "UNSAT".into(),
                num_vars: n_vars,
                num_clauses: n_cl,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: 0,
                sccs_merged: 0,
                bve_eliminated: 0,
                conflicts: 0,
                propagations: 0,
                flips: 0,
                verified: 0,
                mem_bytes: n_vars,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: Vec::new(),
            },
            winner_worker: "php_cardinality".into(),
            workers_used: 1,
            shared_clauses: 0,
            used_cuda_sls: false,
        };
    }

    let pre = preprocess_d2c(n_vars, clauses, preproc);
    if pre.unsat_early {
        return PortfolioOutcome {
            outcome: SatOutcome {
                ok: false,
                verdict: "UNSAT".into(),
                num_vars: n_vars,
                num_clauses: n_cl,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: pre.peeled,
                sccs_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                conflicts: 0,
                propagations: 0,
                flips: 0,
                verified: 0,
                mem_bytes: n_vars * 12,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: Vec::new(),
            },
            winner_worker: "preproc_xor_d2c".into(),
            workers_used: 1,
            shared_clauses: 0,
            used_cuda_sls: false,
        };
    }
    if pre.clauses.is_empty() {
        let model = reconstruct_model(n_vars, &pre.assign, &pre.active_var, None, &pre.undo_stack);
        let verified = verify_clauses_model(clauses, &model);
        return PortfolioOutcome {
            outcome: SatOutcome {
                ok: verified == n_cl,
                verdict: "SAT".into(),
                num_vars: n_vars,
                num_clauses: n_cl,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: pre.peeled,
                sccs_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                conflicts: 0,
                propagations: 0,
                flips: 0,
                verified,
                mem_bytes: n_vars * 12,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model,
            },
            winner_worker: "preproc_xor_d2c".into(),
            workers_used: 1,
            shared_clauses: 0,
            used_cuda_sls: false,
        };
    }

    let sls_raw: Vec<Vec<i32>> = pre
        .clauses
        .iter()
        .map(|c| {
            c.iter()
                .map(|&l| {
                    let v = ((l >> 1) + 1) as i32;
                    if (l & 1) != 0 { -v } else { v }
                })
                .collect()
        })
        .collect();

    let shared = PortfolioShared::new();
    let (clauses_ref, active_ref, xor_ref, sls_ref, shared_ref) =
        (&pre.clauses, &pre.active_var, &pre.xor_rows, &sls_raw, &shared);
    let la_var = hsat_pf_pick_lookahead_var(n_vars, clauses_ref, active_ref);
    let workers_used = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 4))
        .unwrap_or(4);
    let init_ph = priors.and_then(|p| if p.target_phase.is_empty() { None } else { Some(p.target_phase.as_slice()) });

    std::thread::scope(|s| {
        s.spawn(move || {
            hsat_pf_run_cdcl_worker("cdcl_focused", false, false, None, n_vars, clauses_ref, active_ref, xor_ref, max_conflicts, priors, shared_ref);
        });
        s.spawn(move || {
            hsat_pf_run_cdcl_worker("cdcl_stable_vmtf", true, true, None, n_vars, clauses_ref, active_ref, xor_ref, max_conflicts, priors, shared_ref);
        });
        if workers_used >= 3 {
            s.spawn(move || hsat_pf_run_sls_worker(n_vars, sls_ref, init_ph, use_cuda_sls, shared_ref));
        }
        if workers_used >= 4 {
            let fl = la_var.map(|v| (v + 1) as i32);
            s.spawn(move || {
                hsat_pf_run_cdcl_worker("cdcl_lookahead", false, false, fl, n_vars, clauses_ref, active_ref, xor_ref, max_conflicts, priors, shared_ref);
            });
        }
    });

    let shared_clauses = shared.shared_count.lock().map(|c| *c).unwrap_or(0);
    let win = shared.winner.lock().ok().and_then(|g| g.clone()).unwrap_or_else(|| {
        ("portfolio_unknown".into(), "UNKNOWN".into(), None, 0, 0, 0, false)
    });
    let (winner_worker, verdict, sub_model, conflicts, propagations, flips, used_cuda_win) = win;
    let used_cuda_sls = shared.used_cuda_flag.load(Ordering::Acquire) || used_cuda_win;
    let (ok, verified, model) = if verdict == "SAT" {
        let m = reconstruct_model(n_vars, &pre.assign, &pre.active_var, sub_model.as_deref(), &pre.undo_stack);
        let ver = verify_clauses_model(clauses, &m);
        (ver == n_cl, ver, m)
    } else {
        (false, 0, Vec::new())
    };
    PortfolioOutcome {
        outcome: SatOutcome {
            ok,
            verdict,
            num_vars: n_vars,
            num_clauses: n_cl,
            reduced_vars: pre.reduced_vars,
            reduced_clauses: pre.reduced_clauses,
            peeled: pre.peeled,
            sccs_merged: pre.sccs_merged,
            bve_eliminated: pre.bve_eliminated,
            conflicts,
            propagations,
            flips,
            verified,
            mem_bytes: pre.reduced_clauses * 28,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            model,
        },
        winner_worker,
        workers_used,
        shared_clauses,
        used_cuda_sls,
    }
}

/// Multi-core SAT portfolio seeded with LHL-randomized variable phase hints and VSIDS activity
/// perturbations from `DeepEntropyStream` to break heavy-tailed CDCL stalls while preserving
/// exact SAT/UNSAT soundness.
pub fn hsat_pf_solve_portfolio_lhl(
    n_vars: usize,
    clauses: &[Vec<i32>],
    preproc: bool,
    max_conflicts: usize,
    use_cuda_sls: bool,
    stream: &mut crate::deep_entropy_stream::DeepEntropyStream,
) -> PortfolioOutcome {
    let target_phase: Vec<i8> = (0..n_vars)
        .map(|_| if (stream.next_u64() & 1) == 0 { 0i8 } else { 1i8 })
        .collect();
    let act_boost: Vec<f64> = (0..n_vars)
        .map(|_| 0.15 + 1.10 * stream.next_f64_unit())
        .collect();
    let priors = SatSolverPriors {
        target_phase,
        act_boost,
        ..Default::default()
    };
    hsat_pf_solve_portfolio(n_vars, clauses, preproc, max_conflicts, Some(&priors), use_cuda_sls)
}

/// Runs the Stage 1–4 `C3:satbench_pro` verification & benchmark suite cleanly outside `sc_runs_solvers`.
pub fn hsat_pf_satbench_pro_report() -> String {
    let mut items = Vec::new();
    for name in ["rand1500", "rand2000"] {
        let spec = format!("preset={}", name);
        let cnf = parse_formula(&generate_preset(name));
        let hs = solve_text(&spec, "auto", true);
        let pf = hsat_pf_solve_portfolio(cnf.num_vars, &cnf.clauses, true, 50_000, None, true);
        items.push(format!(
            "{}:{}[hs={:.2}ms|pf={:.2}ms|w={}|cuda={}|sh={}|ok={}]",
            name,
            pf.outcome.verdict,
            hs.elapsed_ms,
            pf.outcome.elapsed_ms,
            pf.winner_worker,
            pf.used_cuda_sls,
            pf.shared_clauses,
            pf.outcome.ok
        ));
    }
    for name in ["xor512_crypto", "xor256_unsat", "tseitin_grid"] {
        let r = solve_text(&format!("preset={}", name), "auto", true);
        items.push(format!("{}:{}[{:.3}ms|ok={}]", name, r.verdict, r.elapsed_ms, r.ok));
    }
    let php10 = parse_formula(&generate_preset("php10"));
    let (p10, syms) = sat_maxsat_ext::hsat_mx_solve_with_symbreak(php10.num_vars, &php10.clauses, 50_000);
    items.push(format!("php10:{}[{:.3}ms|sym={}|cf={}]", p10.verdict, p10.elapsed_ms, syms, p10.conflicts));
    let e_nodes = [
        vec![
            sat_maxsat_ext::EGraphNodeSpec { cost: 9, children: vec![] },
            sat_maxsat_ext::EGraphNodeSpec { cost: 2, children: vec![1, 1] },
        ],
        vec![sat_maxsat_ext::EGraphNodeSpec { cost: 3, children: vec![] }],
    ];
    let eg = sat_maxsat_ext::hsat_mx_extract_egraph_optimal(0, &e_nodes);
    items.push(format!(
        "maxsat_egraph:{}",
        eg.map(|(c, _)| format!("cost={}", c)).unwrap_or_else(|| "NONE".into())
    ));
    let php6 = parse_formula(&generate_preset("php6"));
    let php_enc: Vec<Vec<u32>> = php6
        .clauses
        .iter()
        .map(|cl| cl.iter().map(|&l| enc_lit(l)).collect())
        .collect();
    let mut ps = CdclSolver::new(php6.num_vars, &php_enc, &vec![true; php6.num_vars]);
    ps.enable_drat_logging(true);
    let _ = ps.step_conflicts(100_000, 100_000);
    let ok_drat = verify_drat_rup(&php6.clauses, &ps.take_drat_steps());
    items.push(format!("drat_verify:php6={}", ok_drat));
    items.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypersat::{generate_preset, parse_formula};

    #[test]
    fn hsat_pf_portfolio_matches_exact_verdicts() {
        for (preset, exp) in [
            ("rand150", "SAT"),
            ("xor120", "SAT"),
            ("php6", "UNSAT"),
            ("xor256_unsat", "UNSAT"),
        ] {
            let cnf = parse_formula(&generate_preset(preset));
            let res = hsat_pf_solve_portfolio(cnf.num_vars, &cnf.clauses, true, 50_000, None, false);
            assert_eq!(res.outcome.verdict, exp, "preset={}", preset);
            if exp == "SAT" {
                assert!(res.outcome.ok && res.outcome.verified == cnf.clauses.len());
            }
        }
    }

    #[test]
    fn sat_portfolio_lhl_diversification_exact_on_sat_and_unsat() {
        let mut s = crate::deep_entropy_stream::DeepEntropyStream::from_seed_bytes(
            [0x4Cu8; 32],
            "sat_lhl_test",
            false,
        );
        let sat_cnf = parse_formula(&generate_preset("rand150"));
        let r_sat = hsat_pf_solve_portfolio_lhl(
            sat_cnf.num_vars,
            &sat_cnf.clauses,
            true,
            50_000,
            false,
            &mut s,
        );
        assert_eq!(r_sat.outcome.verdict, "SAT");
        assert!(r_sat.outcome.ok);
        assert_eq!(
            verify_clauses_model(&sat_cnf.clauses, &r_sat.outcome.model),
            sat_cnf.clauses.len()
        );

        let unsat_cnf = parse_formula(&generate_preset("php6"));
        let r_unsat = hsat_pf_solve_portfolio_lhl(
            unsat_cnf.num_vars,
            &unsat_cnf.clauses,
            true,
            50_000,
            false,
            &mut s,
        );
        assert_eq!(r_unsat.outcome.verdict, "UNSAT");
    }
}
