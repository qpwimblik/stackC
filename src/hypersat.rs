//! Native HyperSAT-OMEGA 3-SAT & D2C-1 Graph Solver Integration for stackC.

pub use crate::sae::hypersat_rt::*;

/// Builds a canonical DIMACS CNF string from `num_vars` and space-separated clause bodies.
pub fn build_dimacs_cnf(num_vars: usize, clauses: &[&str]) -> String {
    let mut out = String::with_capacity(32 + clauses.len() * 16);
    out.push_str("p cnf ");
    out.push_str(&num_vars.to_string());
    out.push(' ');
    out.push_str(&clauses.len().to_string());
    out.push('\n');
    for cl in clauses {
        out.push_str(cl.trim());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cdcl_lbd_vsids_sat_and_unsat_exact() {
        for preset in ["rand150", "xor120", "sym"] {
            let spec = format!("preset={}", preset);
            for strat in ["auto", "cdcl"] {
                let res = solve_text(&spec, strat, true);
                assert_eq!(res.verdict, "SAT", "preset={} strat={}", preset, strat);
                assert!(res.ok, "unverified SAT on {} ({})", preset, strat);
                assert_eq!(res.verified, res.num_clauses);
            }
        }
        let php = solve_text("preset=php6", "cdcl", true);
        assert_eq!(php.verdict, "UNSAT");
        assert!(php.conflicts > 0, "expected CDCL conflicts on php6");

        let k4 = solve_text("preset=k4_unsat", "auto", true);
        assert_eq!(k4.verdict, "UNSAT");
    }

    #[test]
    fn test_cdcl_unit_chain_and_unsat_core() {
        let sat_cnf = "p cnf 4 4\n1 0\n-1 2 0\n-2 3 0\n-3 4 0\n";
        let sat_res = solve_text(sat_cnf, "cdcl", false);
        assert_eq!(sat_res.verdict, "SAT");
        assert!(sat_res.ok);
        assert_eq!(sat_res.verified, 4);

        let unsat_cnf = "p cnf 3 5\n1 2 0\n1 -2 0\n-1 3 0\n-1 -3 0\n2 3 0\n";
        let unsat_res = solve_text(unsat_cnf, "cdcl", false);
        assert_eq!(unsat_res.verdict, "UNSAT");
        assert!(!unsat_res.ok);
    }

    #[test]
    fn test_cdcl_binary_minimize_and_blocking_restart_soundness() {
        for preset in ["php6", "php7"] {
            let res = solve_text(&format!("preset={}", preset), "cdcl", true);
            assert_eq!(res.verdict, "UNSAT", "preset={}", preset);
            assert!(res.conflicts > 0, "expected CDCL conflicts on {}", preset);
        }
        for preset in ["rand150", "xor120"] {
            let res = solve_text(&format!("preset={}", preset), "cdcl", true);
            assert_eq!(res.verdict, "SAT", "preset={}", preset);
            assert!(res.ok, "expected verified SAT on {}", preset);
            assert_eq!(res.verified, res.num_clauses);
        }
        // Binary-subsumable 5-variable SAT formula exercising binary resolution minimization
        let bin_sat = "p cnf 5 7\n1 2 0\n-1 3 0\n-2 4 0\n-3 -4 5 0\n1 5 0\n2 -5 0\n-1 -2 5 0\n";
        let r = solve_text(bin_sat, "cdcl", false);
        assert_eq!(r.verdict, "SAT");
        assert!(r.ok && r.verified == 7);
    }

    #[test]
    fn test_cdcl_binary_first_bcp_and_presets_soundness() {
        for preset in ["rand150", "xor120", "sym"] {
            let spec = format!("preset={}", preset);
            for strat in ["auto", "cdcl"] {
                let res = solve_text(&spec, strat, true);
                assert_eq!(res.verdict, "SAT", "preset={} strat={}", preset, strat);
                assert!(res.ok, "unverified SAT on {} ({})", preset, strat);
                assert_eq!(res.verified, res.num_clauses);
            }
        }
        for preset in ["php6", "php7", "k4_unsat"] {
            let spec = format!("preset={}", preset);
            for strat in ["auto", "cdcl"] {
                let res = solve_text(&spec, strat, true);
                assert_eq!(res.verdict, "UNSAT", "preset={} strat={}", preset, strat);
            }
        }
        let prob = solve_text("preset=rand150", "probsat", true);
        assert_eq!(prob.verdict, "SAT");
        assert!(prob.ok);
        assert_eq!(prob.verified, prob.num_clauses);
    }

    #[test]
    fn test_ai_priors_warm_start_preserves_exact_sat_and_unsat() {
        for preset in ["rand150", "xor120", "sym"] {
            let spec = format!("preset={}", preset);
            let p_ones = SatSolverPriors {
                target_phase: vec![1i8; 256],
                act_boost: vec![0.75; 256],
                ..Default::default()
            };
            let p_zeros = SatSolverPriors {
                target_phase: vec![0i8; 256],
                act_boost: vec![1.25; 256],
                ..Default::default()
            };
            for (tag, pr) in [("ones", &p_ones), ("zeros", &p_zeros)] {
                for strat in ["auto", "cdcl"] {
                    let res = solve_text_with_priors(&spec, strat, true, Some(pr));
                    assert_eq!(res.verdict, "SAT", "{} {} {}", preset, tag, strat);
                    assert!(res.ok && res.verified == res.num_clauses);
                }
            }
        }
        let inv = SatSolverPriors {
            target_phase: vec![1i8; 128],
            act_boost: vec![0.5; 128],
            ..Default::default()
        };
        for preset in ["php6", "k4_unsat"] {
            let res = solve_text_with_priors(&format!("preset={}", preset), "cdcl", true, Some(&inv));
            assert_eq!(res.verdict, "UNSAT", "preset={}", preset);
        }
    }

    #[test]
    fn test_stage1_xor_gauss_assumptions_runtime_clause_and_drat() {
        // Hard XOR presets verified exact via GF(2) Gauss-Jordan elimination
        let x512 = solve_text("preset=xor512_crypto", "auto", true);
        assert_eq!(x512.verdict, "SAT");
        assert!(x512.ok && x512.verified == x512.num_clauses, "xor512={:?}", x512);

        let x256u = solve_text("preset=xor256_unsat", "auto", true);
        assert_eq!(x256u.verdict, "UNSAT", "xor256_unsat={:?}", x256u);

        let tseit = solve_text("preset=tseitin_grid", "auto", true);
        assert_eq!(tseit.verdict, "UNSAT", "tseitin_grid={:?}", tseit);

        // Incremental assumptions + UNSAT core + runtime clause injection
        let base_cnf = parse_formula("p cnf 4 4\n-1 2 0\n-2 3 0\n-3 4 0\n-1 -4 0\n");
        let base_enc: Vec<Vec<u32>> = base_cnf
            .clauses
            .iter()
            .map(|cl| cl.iter().map(|&l| enc_lit(l)).collect())
            .collect();
        let active_all = vec![true; base_cnf.num_vars];
        let mut solver = CdclSolver::new(base_cnf.num_vars, &base_enc, &active_all);
        let ok_a = solver.solve_with_assumptions(&[-1], 2048);
        assert_eq!(ok_a.verdict, "SAT");
        let bad_a = solver.solve_with_assumptions(&[1], 2048);
        assert_eq!(bad_a.verdict, "UNSAT");
        assert!(bad_a.unsat_core.contains(&1), "core={:?}", bad_a.unsat_core);
        assert!(solver.add_runtime_clause(&[-1]));

        // DRAT/RUP proof verification on php6
        let php6 = parse_formula(&generate_preset("php6"));
        let php_enc: Vec<Vec<u32>> = php6
            .clauses
            .iter()
            .map(|cl| cl.iter().map(|&l| enc_lit(l)).collect())
            .collect();
        let php_act = vec![true; php6.num_vars];
        let mut ps = CdclSolver::new(php6.num_vars, &php_enc, &php_act);
        ps.enable_drat_logging(true);
        let pr = ps.step_conflicts(100_000, 100_000);
        assert_eq!(pr, "UNSAT");
        let steps = ps.take_drat_steps();
        assert!(!steps.is_empty(), "expected non-empty DRAT trace on php6");
        assert!(verify_drat_rup(&php6.clauses, &steps), "DRAT/RUP check failed on php6");
    }

    #[test]
    fn test_xor_parity_3var_sat_and_add_runtime_clause_invalidates_sat() {
        // a ^ b ^ c = 1 encoded as 4 3-clauses (forbids even parity: 000, 011, 101, 110)
        let xor_cnf = "p cnf 3 4\n1 2 3 0\n1 -2 -3 0\n-1 2 -3 0\n-1 -2 3 0\n";
        let res = solve_text(xor_cnf, "cdcl", true);
        assert_eq!(res.verdict, "SAT", "expected SAT on a^b^c=1, got {:?}", res);
        assert!(res.ok && res.verified == 4);

        // add_runtime_clause must invalidate cached self.sat flag
        let base = parse_formula("p cnf 1 1\n1 0\n");
        let enc: Vec<Vec<u32>> = base.clauses.iter().map(|cl| cl.iter().map(|&l| enc_lit(l)).collect()).collect();
        let mut solver = CdclSolver::new(1, &enc, &[true]);
        assert_eq!(solver.step_conflicts(100, 100), "SAT");
        assert!(!solver.add_runtime_clause(&[-1]), "conflicting unit clause should make solver UNSAT");
        assert!(!solver.sat, "add_runtime_clause must clear cached sat flag");
    }
}
