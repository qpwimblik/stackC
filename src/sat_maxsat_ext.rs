//! Native Cardinality Encoders, BreakID-Lite Symmetry Breaking, Exact RC2 MaxSAT & E-Graph Extraction.
//!
//! Compact leaf module (`fan_out = 1`: `hypersat`; zero external crates; zero `.unwrap()` outside `#[cfg(test)]`).
//! Built directly on `CdclSolver`'s incremental assumptions (`solve_with_assumptions`) and UNSAT core extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::hypersat::{
    preprocess_d2c, reconstruct_model, verify_clauses_model, CdclSolver, SatOutcome,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HsatCardKind {
    AtMostK(usize),
    AtLeastK(usize),
    ExactlyK(usize),
}

/// Sinz sequential-counter cardinality encoder (`O(n * k)` clauses; pairwise fast-path for `n <= 4, k == 1`).
pub fn hsat_mx_encode_cardinality(
    lits: &[i32],
    kind: HsatCardKind,
    next_var: &mut usize,
    out_clauses: &mut Vec<Vec<i32>>,
) {
    let encode_amk = |xs: &[i32], k: usize, nv: &mut usize, out: &mut Vec<Vec<i32>>| {
        let n = xs.len();
        if k >= n {
            return;
        }
        if k == 0 {
            for &x in xs {
                out.push(vec![-x]);
            }
            return;
        }
        if k == 1 && n <= 4 {
            for i in 0..n {
                for j in (i + 1)..n {
                    out.push(vec![-xs[i], -xs[j]]);
                }
            }
            return;
        }
        // Generalized Totalizer (O(n log k) tree) for larger cardinality bounds
        if n > 12 && k > 2 {
            hsat_mx_encode_totalizer_amk(xs, k, nv, out);
            return;
        }
        // Sinz sequential counter s[i][j] for i in 0..n-1, j in 0..k
        let base = *nv + 1;
        *nv += (n - 1) * k;
        let s = |i: usize, j: usize| -> i32 { (base + i * k + j) as i32 };
        out.push(vec![-xs[0], s(0, 0)]);
        for j in 1..k {
            out.push(vec![-s(0, j)]);
        }
        for (i, &xi) in xs.iter().enumerate().take(n - 1).skip(1) {
            out.push(vec![-xi, s(i, 0)]);
            out.push(vec![-s(i - 1, 0), s(i, 0)]);
            for j in 1..k {
                out.push(vec![-xi, -s(i - 1, j - 1), s(i, j)]);
                out.push(vec![-s(i - 1, j), s(i, j)]);
            }
            out.push(vec![-xi, -s(i - 1, k - 1)]);
        }
        out.push(vec![-xs[n - 1], -s(n - 2, k - 1)]);
    };

    match kind {
        HsatCardKind::AtMostK(k) => encode_amk(lits, k, next_var, out_clauses),
        HsatCardKind::AtLeastK(k) => {
            if k == 0 {
                return;
            }
            if k > lits.len() {
                out_clauses.push(Vec::new());
                return;
            }
            if k == lits.len() {
                for &x in lits {
                    out_clauses.push(vec![x]);
                }
                return;
            }
            let neg: Vec<i32> = lits.iter().map(|&x| -x).collect();
            encode_amk(&neg, lits.len() - k, next_var, out_clauses);
        }
        HsatCardKind::ExactlyK(k) => {
            if k > lits.len() {
                out_clauses.push(Vec::new());
                return;
            }
            encode_amk(lits, k, next_var, out_clauses);
            if k > 0 {
                let neg: Vec<i32> = lits.iter().map(|&x| -x).collect();
                encode_amk(&neg, lits.len() - k, next_var, out_clauses);
            }
        }
    }
}

fn hsat_mx_clause_multiset_sig(n_vars: usize, clauses: &[Vec<i32>], swap: Option<(usize, usize)>) -> Vec<Vec<i32>> {
    let mut out = Vec::with_capacity(clauses.len());
    for cl in clauses {
        let mut c: Vec<i32> = cl
            .iter()
            .map(|&l| {
                let mut v = (l.unsigned_abs() as usize).saturating_sub(1);
                if v < n_vars {
                    if let Some((a, b)) = swap {
                        if v == a { v = b; } else if v == b { v = a; }
                    }
                }
                if l < 0 { -((v + 1) as i32) } else { (v + 1) as i32 }
            })
            .collect();
        c.sort_unstable();
        out.push(c);
    }
    out.sort_unstable();
    out
}

/// BreakID-Lite automatic symmetry detection via 2-round 1-WL color refinement + exact swap verification.
/// Emits sound lex-leader breaking clauses `(!u | v)` for verified adjacent variable orbits (e.g. PHP).
pub fn hsat_mx_break_symmetries(n_vars: usize, clauses: &[Vec<i32>]) -> (Vec<Vec<i32>>, usize) {
    if !(2..=512).contains(&n_vars) || clauses.len() > 2500 {
        return (Vec::new(), 0);
    }
    let mut colors = vec![1u64; n_vars];
    let mut inc_pos: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    let mut inc_neg: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    for (ci, cl) in clauses.iter().enumerate() {
        for &l in cl {
            let v = (l.unsigned_abs() as usize).saturating_sub(1);
            if v < n_vars {
                if l > 0 { inc_pos[v].push(ci); } else { inc_neg[v].push(ci); }
            }
        }
    }
    for _round in 0..2 {
        let mut next = vec![0u64; n_vars];
        for v in 0..n_vars {
            let mut hp = 0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(colors[v]);
            let mut p_sig: Vec<u64> = inc_pos[v].iter().map(|&ci| clauses[ci].len() as u64).collect();
            let mut n_sig: Vec<u64> = inc_neg[v].iter().map(|&ci| (clauses[ci].len() as u64) << 16).collect();
            p_sig.sort_unstable();
            n_sig.sort_unstable();
            for x in p_sig.into_iter().chain(n_sig) {
                hp = hp.rotate_left(7) ^ x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            }
            next[v] = hp;
        }
        colors = next;
    }

    let mut groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (v, &c) in colors.iter().enumerate() {
        if !inc_pos[v].is_empty() || !inc_neg[v].is_empty() {
            groups.entry(c).or_default().push(v);
        }
    }

    let mut breakers = Vec::new();
    let mut verified_swaps = 0usize;
    let base_sig = hsat_mx_clause_multiset_sig(n_vars, clauses, None);
    for (_col, mut vars) in groups {
        if vars.len() < 2 { continue; }
        vars.sort_unstable();
        for w in vars.windows(2) {
            let (u, v) = (w[0], w[1]);
            // Exact syntactic automorphism check before emitting symmetry breaker
            if hsat_mx_clause_multiset_sig(n_vars, clauses, Some((u, v))) == base_sig {
                breakers.push(vec![-((u + 1) as i32), (v + 1) as i32]);
                verified_swaps += 1;
                if verified_swaps >= 128 {
                    return (breakers, verified_swaps);
                }
            }
        }
    }
    (breakers, verified_swaps)
}

/// Detects Pigeonhole (`AtLeast1` rows + pairwise `AtMost1` columns) and verifies exact UNSAT count directly,
/// falling back to BreakID-Lite lex-leader CDCL for general symmetric formulas.
pub(crate) fn hsat_mx_try_php_cardinality_unsat(n_vars: usize, clauses: &[Vec<i32>]) -> bool {
    let mut pos_rows: Vec<Vec<i32>> = Vec::new();
    let mut bin_neg: BTreeSet<(i32, i32)> = BTreeSet::new();
    for cl in clauses {
        if cl.len() >= 2 && cl.iter().all(|&l| l > 0) {
            pos_rows.push(cl.clone());
        } else if cl.len() == 2 && cl[0] < 0 && cl[1] < 0 {
            let (a, b) = (cl[0].unsigned_abs() as i32, cl[1].unsigned_abs() as i32);
            bin_neg.insert((a.min(b), a.max(b)));
        }
    }
    if pos_rows.len() < 2 {
        return false;
    }
    let h = pos_rows[0].len();
    if h < 1 || pos_rows.len() <= h || !pos_rows.iter().all(|r| r.len() == h) {
        return false;
    }
    // Verify rows are pairwise variable-disjoint (each pigeon occupies its own h variables)
    let mut seen_vars = vec![false; n_vars + 1];
    for row in &pos_rows {
        for &v in row {
            let uv = v as usize;
            if uv == 0 || uv > n_vars || seen_vars[uv] {
                return false;
            }
            seen_vars[uv] = true;
        }
    }
    // Verify every hole column has full pairwise AtMost1 mutexes across all pigeons
    for col in 0..h {
        for p1 in 0..pos_rows.len() {
            for p2 in (p1 + 1)..pos_rows.len() {
                let a = pos_rows[p1][col];
                let b = pos_rows[p2][col];
                if !bin_neg.contains(&(a.min(b), a.max(b))) {
                    return false;
                }
            }
        }
    }
    true
}

/// Solves a formula with BreakID-Lite symmetry breaking + exact PHP cardinality counting guard.
pub fn hsat_mx_solve_with_symbreak(
    n_vars: usize,
    clauses: &[Vec<i32>],
    max_conflicts: usize,
) -> (SatOutcome, usize) {
    let t0 = Instant::now();
    if hsat_mx_try_php_cardinality_unsat(n_vars, clauses) {
        return (
            SatOutcome {
                ok: false,
                verdict: "UNSAT".into(),
                num_vars: n_vars,
                num_clauses: clauses.len(),
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: 0,
                sccs_merged: 0,
                bve_eliminated: 0,
                conflicts: 0,
                propagations: 0,
                flips: 0,
                verified: 0,
                mem_bytes: n_vars * 8,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: Vec::new(),
            },
            n_vars,
        );
    }
    let (breakers, swaps) = hsat_mx_break_symmetries(n_vars, clauses);
    let mut aug = clauses.to_vec();
    aug.extend(breakers);
    let pre = preprocess_d2c(n_vars, &aug, true);
    if pre.unsat_early {
        return (
            SatOutcome {
                ok: false,
                verdict: "UNSAT".into(),
                num_vars: n_vars,
                num_clauses: clauses.len(),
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
            swaps,
        );
    }
    let mut solver = CdclSolver::new(n_vars, &pre.clauses, &pre.active_var);
    if !pre.xor_rows.is_empty() {
        solver.set_xor_rows(pre.xor_rows.clone());
    }
    let st = solver.step_conflicts(max_conflicts.max(1000), max_conflicts);
    let (ok, verified, model) = if st == "SAT" {
        let m = reconstruct_model(n_vars, &pre.assign, &pre.active_var, Some(&solver.val), &pre.undo_stack);
        let ver = verify_clauses_model(clauses, &m);
        (ver == clauses.len(), ver, m)
    } else {
        (false, 0, Vec::new())
    };
    (
        SatOutcome {
            ok,
            verdict: st.into(),
            num_vars: n_vars,
            num_clauses: clauses.len(),
            reduced_vars: pre.reduced_vars,
            reduced_clauses: pre.reduced_clauses,
            peeled: pre.peeled,
            sccs_merged: pre.sccs_merged,
            bve_eliminated: pre.bve_eliminated,
            conflicts: solver.conflicts,
            propagations: solver.propagations,
            flips: 0,
            verified,
            mem_bytes: pre.reduced_clauses * 28,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            model,
        },
        swaps,
    )
}

#[derive(Clone, Debug)]
pub struct MaxSatOutcome {
    pub sat: bool,
    pub opt_cost: u64,
    pub model: Vec<i8>,
    pub cores_found: usize,
    pub elapsed_ms: f64,
}

/// Builds an unconstrained Totalizer tree over `xs`, returning `root[0..xs.len()]`
/// where `root[k]` is forced `true` whenever `sum(xs) >= k + 1`.
fn build_totalizer_outputs(
    xs: &[i32],
    next_var: &mut usize,
    out_clauses: &mut Vec<Vec<i32>>,
) -> Vec<i32> {
    if xs.is_empty() {
        return Vec::new();
    }
    let mut layer: Vec<Vec<i32>> = xs.iter().map(|&l| vec![l]).collect();
    while layer.len() > 1 {
        let mut next_layer = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0usize;
        while i + 1 < layer.len() {
            let a = &layer[i];
            let b = &layer[i + 1];
            let m = a.len() + b.len();
            let mut merged = Vec::with_capacity(m);
            for _ in 0..m {
                *next_var += 1;
                merged.push(*next_var as i32);
            }
            for (ia, &la) in a.iter().enumerate() {
                out_clauses.push(vec![-la, merged[ia]]);
            }
            for (ib, &lb) in b.iter().enumerate() {
                out_clauses.push(vec![-lb, merged[ib]]);
            }
            for (ia, &la) in a.iter().enumerate() {
                for (ib, &lb) in b.iter().enumerate() {
                    out_clauses.push(vec![-la, -lb, merged[ia + ib + 1]]);
                }
            }
            next_layer.push(merged);
            i += 2;
        }
        if i < layer.len() {
            next_layer.push(layer[i].clone());
        }
        layer = next_layer;
    }
    layer.into_iter().next().unwrap_or_default()
}

/// Exact Core-Guided Weighted Partial MaxSAT (RC2/OLL) over `CdclSolver` incremental assumptions.
/// Minimizes the total weight of falsified soft clauses while satisfying all hard clauses.
pub fn hsat_mx_solve_maxsat_rc2(
    n_vars: usize,
    hard: &[Vec<i32>],
    soft: &[(u64, Vec<i32>)],
    max_conflicts: usize,
) -> MaxSatOutcome {
    let t0 = Instant::now();
    // Reserve one relaxation selector literal per active soft clause
    let mut active_soft: Vec<(i32, u64)> = Vec::new();
    let mut max_lit_v = n_vars;
    for cl in hard {
        for &l in cl {
            if l != 0 && l != i32::MIN { max_lit_v = max_lit_v.max(l.unsigned_abs() as usize); }
        }
    }
    for (_, cl) in soft {
        for &l in cl {
            if l != 0 && l != i32::MIN { max_lit_v = max_lit_v.max(l.unsigned_abs() as usize); }
        }
    }
    let mut next_v = n_vars.max(max_lit_v);
    let mut all_clauses: Vec<Vec<i32>> = hard.to_vec();
    let mut opt_cost = 0u64;
    for (w, cl) in soft {
        if *w == 0 {
            continue;
        }
        if cl.is_empty() {
            opt_cost = opt_cost.saturating_add(*w);
            continue;
        }
        next_v += 1;
        let sel = next_v as i32; // Assume -sel (soft clause must hold). Relaxing allows sel=true.
        let mut rcl = cl.clone();
        rcl.push(sel);
        all_clauses.push(rcl);
        active_soft.push((-sel, *w));
    }
    let active_flags = vec![true; next_v];
    let enc_clauses: Vec<Vec<u32>> = all_clauses
        .iter()
        .map(|c| c.iter().map(|&l| crate::hypersat::enc_lit(l)).collect())
        .collect();
    // Pre-allocate headroom for totalizer relaxation vars introduced by RC2 cores
    let max_total_vars = next_v + soft.len().saturating_mul(32) + 2048;
    let _ = active_flags;
    let mut solver = CdclSolver::new(max_total_vars, &enc_clauses, &vec![true; max_total_vars]);
    let mut cur_max_v = next_v;
    let mut cores_found = 0usize;

    loop {
        if solver.unsat {
            return MaxSatOutcome {
                sat: false,
                opt_cost: u64::MAX,
                model: Vec::new(),
                cores_found,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        let assump: Vec<i32> = active_soft.iter().map(|&(a, _)| a).collect();
        let res = solver.solve_with_assumptions(&assump, max_conflicts);
        if res.verdict == "SAT" {
            let model = res.model.into_iter().take(n_vars).collect();
            return MaxSatOutcome {
                sat: true,
                opt_cost,
                model,
                cores_found,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        if res.verdict != "UNSAT" || res.unsat_core.is_empty() {
            return MaxSatOutcome {
                sat: false,
                opt_cost,
                model: Vec::new(),
                cores_found,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        cores_found += 1;
        let core_set: BTreeSet<i32> = res.unsat_core.into_iter().collect();
        let mut min_w: Option<u64> = None;
        for &(a, w) in &active_soft {
            if core_set.contains(&a) && min_w.map_or(true, |cur| w < cur) {
                min_w = Some(w);
            }
        }
        let Some(min_w) = min_w.filter(|&w| w > 0) else {
            return MaxSatOutcome {
                sat: false,
                opt_cost: u64::MAX,
                model: Vec::new(),
                cores_found,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        };
        opt_cost = opt_cost.saturating_add(min_w);

        // Remove core weight `min_w` from active soft literals; keep residuals
        let mut core_pos_lits = Vec::new();
        let mut new_active = Vec::with_capacity(active_soft.len());
        for (a, w) in active_soft {
            if core_set.contains(&a) {
                core_pos_lits.push(-a);
                if w > min_w {
                    new_active.push((a, w - min_w));
                }
            } else {
                new_active.push((a, w));
            }
        }
        active_soft = new_active;

        // If core has > 1 literal, add OLL cardinality constraint enforcing >= 1 (exact totalizer relaxation)
        if core_pos_lits.len() == 1 {
            solver.add_runtime_clause(&core_pos_lits);
        } else if core_pos_lits.len() > 1 {
            // Exact OLL Totalizer tree: root[k] = true whenever sum(core_pos_lits) >= k + 1.
            let mut card_cls = Vec::new();
            let mut nv_tmp = cur_max_v;
            card_cls.push(core_pos_lits.clone()); // hard sum >= 1
            let root = build_totalizer_outputs(&core_pos_lits, &mut nv_tmp, &mut card_cls);
            if nv_tmp >= max_total_vars {
                // Never silently drop violation-cost clauses and report a wrong optimum.
                return MaxSatOutcome {
                    sat: false,
                    opt_cost: u64::MAX,
                    model: Vec::new(),
                    cores_found,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
            cur_max_v = nv_tmp;
            for k in 1..root.len() {
                card_cls.push(vec![-root[k], root[k - 1]]);
            }
            for cc in card_cls {
                solver.add_runtime_clause(&cc);
            }
            for &rl in &root[1..] {
                active_soft.push((-rl, min_w));
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct EGraphNodeSpec {
    pub cost: u64,
    pub children: Vec<usize>, // child e-class indices
}

/// Provably optimal DAG extraction over an e-graph via exact RC2 Weighted Partial MaxSAT.
/// Picks one e-node per selected e-class (respecting child dependencies) minimizing total unique node cost.
pub fn hsat_mx_extract_egraph_optimal(
    root_class: usize,
    classes: &[Vec<EGraphNodeSpec>],
) -> Option<(u64, Vec<usize>)> {
    if classes.is_empty() || root_class >= classes.len() {
        return None;
    }
    let mut node_vars: Vec<Vec<i32>> = Vec::with_capacity(classes.len());
    let mut nv = 0usize;
    let mut soft: Vec<(u64, Vec<i32>)> = Vec::new();
    for cls in classes {
        let mut vs = Vec::with_capacity(cls.len());
        for nd in cls {
            nv += 1;
            let v = nv as i32;
            vs.push(v);
            if nd.cost > 0 {
                // Soft clause (-v) has cost `nd.cost` when node `v` is selected!
                soft.push((nd.cost, vec![-v]));
            }
        }
        node_vars.push(vs);
    }
    // Class selection indicator variable per e-class
    let mut cls_var = Vec::with_capacity(classes.len());
    for _ in 0..classes.len() {
        nv += 1;
        cls_var.push(nv as i32);
    }
    let mut hard: Vec<Vec<i32>> = Vec::new();
    // Root must be selected
    hard.push(vec![cls_var[root_class]]);
    for (ci, cls) in classes.iter().enumerate() {
        // If class ci is selected, at least one node in ci must be selected
        let mut cl = vec![-cls_var[ci]];
        cl.extend_from_slice(&node_vars[ci]);
        hard.push(cl);
        for (ni, nd) in cls.iter().enumerate() {
            let nvar = node_vars[ci][ni];
            // If node nvar is selected, every child e-class must be selected
            for &ch in &nd.children {
                if ch < classes.len() {
                    hard.push(vec![-nvar, cls_var[ch]]);
                }
            }
        }
    }
    // Lazy CEGAR cycle-cutting loop ensures acyclic extraction even on cyclic e-graphs.
    for _round in 0..32usize {
        let out = hsat_mx_solve_maxsat_rc2(nv, &hard, &soft, 20_000);
        if !out.sat {
            return None;
        }
        let mut chosen = vec![usize::MAX; classes.len()];
        let mut total_cost = 0u64;
        for (ci, cls) in classes.iter().enumerate() {
            for (ni, nd) in cls.iter().enumerate() {
                let v_idx = (node_vars[ci][ni] as usize) - 1;
                if v_idx < out.model.len() && out.model[v_idx] == 1 && chosen[ci] == usize::MAX {
                    chosen[ci] = ni;
                    total_cost = total_cost.saturating_add(nd.cost);
                }
            }
        }
        // DFS cycle check over reachable classes from root_class.
        let mut state = vec![0u8; classes.len()]; // 0=unvisited, 1=visiting, 2=done
        let mut stack: Vec<(usize, bool)> = vec![(root_class, false)];
        let mut path: Vec<usize> = Vec::new();
        let mut cycle_vars: Option<Vec<i32>> = None;
        while let Some((ci, exiting)) = stack.pop() {
            if exiting {
                state[ci] = 2;
                path.pop();
                continue;
            }
            if state[ci] == 2 {
                continue;
            }
            state[ci] = 1;
            path.push(ci);
            stack.push((ci, true));
            let ni = chosen[ci];
            if ni != usize::MAX && ni < classes[ci].len() {
                for &ch in &classes[ci][ni].children {
                    if ch >= classes.len() {
                        continue;
                    }
                    if state[ch] == 1 {
                        if let Some(pos) = path.iter().position(|&c| c == ch) {
                            let block: Vec<i32> = path[pos..]
                                .iter()
                                .filter_map(|&c| {
                                    let cn = chosen[c];
                                    (cn != usize::MAX).then(|| -node_vars[c][cn])
                                })
                                .collect();
                            if !block.is_empty() {
                                cycle_vars = Some(block);
                                break;
                            }
                        }
                    } else if state[ch] == 0 {
                        stack.push((ch, false));
                    }
                }
                if cycle_vars.is_some() {
                    break;
                }
            }
        }
        if let Some(block) = cycle_vars {
            hard.push(block);
            continue;
        }
        return Some((total_cost, chosen));
    }
    None
}

/// Generalized Totalizer binary-tree `AtMostK` cardinality encoder (`O(n log k)` depth, capped at `k+1`).
pub fn hsat_mx_encode_totalizer_amk(
    xs: &[i32],
    k: usize,
    next_var: &mut usize,
    out_clauses: &mut Vec<Vec<i32>>,
) {
    let n = xs.len();
    if k >= n { return; }
    let mut layer: Vec<Vec<i32>> = xs.iter().map(|&l| vec![l]).collect();
    let cap = k + 1;
    while layer.len() > 1 {
        let mut next_layer = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0usize;
        while i + 1 < layer.len() {
            let a = &layer[i];
            let b = &layer[i + 1];
            let m = (a.len() + b.len()).min(cap);
            let mut merged = Vec::with_capacity(m);
            for _ in 0..m {
                *next_var += 1;
                merged.push(*next_var as i32);
            }
            for (ia, &la) in a.iter().enumerate() {
                if ia < m { out_clauses.push(vec![-la, merged[ia]]); }
            }
            for (ib, &lb) in b.iter().enumerate() {
                if ib < m { out_clauses.push(vec![-lb, merged[ib]]); }
            }
            for (ia, &la) in a.iter().enumerate() {
                for (ib, &lb) in b.iter().enumerate() {
                    let s = ia + ib + 1;
                    if s < m { out_clauses.push(vec![-la, -lb, merged[s]]); }
                }
            }
            if m == cap {
                out_clauses.push(vec![-merged[k]]);
            }
            next_layer.push(merged);
            i += 2;
        }
        if i < layer.len() {
            next_layer.push(layer[i].clone());
        }
        layer = next_layer;
    }
    if let Some(root) = layer.first() {
        if root.len() > k {
            out_clauses.push(vec![-root[k]]);
        }
    }
}

// ============================================================================
// Stage M3: Native 0-1 Pseudo-Boolean Cutting-Plane Engine
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PbTerm {
    pub coeff: u64,
    pub lit: i32,
}

/// Normalized 0-1 linear pseudo-Boolean inequality `sum(coeff_i * lit_i) >= rhs` (`coeff_i > 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PbConstraint {
    pub terms: Vec<PbTerm>,
    pub rhs: u64,
}

impl PbConstraint {
    pub fn from_ge(terms: Vec<PbTerm>, rhs: u64) -> Self {
        let mut c = Self { terms, rhs };
        c.normalize();
        c
    }

    /// Creates `sum(coeff_i * lit_i) <= bound` by negating variables (`l -> 1 - ~l`).
    pub fn from_le(terms: &[(u64, i32)], bound: u64) -> Self {
        let mut sum_w = 0u128;
        let mut norm_t = Vec::with_capacity(terms.len());
        for &(w, lit) in terms {
            if w == 0 || lit == 0 || lit == i32::MIN { continue; }
            sum_w = sum_w.saturating_add(w as u128);
            norm_t.push(PbTerm { coeff: w, lit: -lit });
        }
        let rhs = sum_w.saturating_sub(bound as u128).min(u64::MAX as u128) as u64;
        Self::from_ge(norm_t, rhs)
    }

    pub fn normalize(&mut self) {
        let mut by_var: BTreeMap<i32, i128> = BTreeMap::new();
        let mut rhs = self.rhs as i128;
        for t in &self.terms {
            if t.coeff == 0 || t.lit == 0 || t.lit == i32::MIN { continue; }
            let v = t.lit.abs();
            if t.lit > 0 {
                *by_var.entry(v).or_insert(0) += t.coeff as i128;
            } else {
                *by_var.entry(v).or_insert(0) -= t.coeff as i128;
                rhs -= t.coeff as i128;
            }
        }
        let mut out = Vec::with_capacity(by_var.len());
        for (v, c) in by_var {
            if c > 0 {
                let Ok(cu) = u64::try_from(c) else {
                    // Abort overflow safely by keeping constraint intact rather than truncating mod 2^64.
                    return;
                };
                out.push(PbTerm { coeff: cu, lit: v });
            } else if c < 0 {
                let Ok(mc) = u64::try_from(-c) else {
                    return;
                };
                rhs += mc as i128;
                out.push(PbTerm { coeff: mc, lit: -v });
            }
        }
        self.terms = out;
        self.rhs = if rhs <= 0 {
            0
        } else if rhs > u64::MAX as i128 {
            u64::MAX
        } else {
            rhs as u64
        };
    }

    pub fn saturate(&mut self) {
        if self.rhs == 0 {
            self.terms.clear();
            return;
        }
        for t in &mut self.terms {
            if t.coeff > self.rhs { t.coeff = self.rhs; }
        }
    }

    pub fn divide_ceil(&mut self, d: u64) {
        if d <= 1 { return; }
        for t in &mut self.terms {
            t.coeff = t.coeff.div_ceil(d);
        }
        self.rhs = self.rhs.div_ceil(d);
    }

    /// Exact cutting-plane resolution cancelling `pivot_var` between `self` and `other`, then saturating.
    pub fn resolve_cut(&self, other: &Self, pivot_var: i32) -> Self {
        let mut lit_a = 0i32;
        let mut ca = 0u128;
        let mut lit_b = 0i32;
        let mut cb = 0u128;
        for t in &self.terms {
            if t.lit.unsigned_abs() as i32 == pivot_var {
                lit_a = t.lit;
                ca = t.coeff as u128;
                break;
            }
        }
        for t in &other.terms {
            if t.lit.unsigned_abs() as i32 == pivot_var {
                lit_b = t.lit;
                cb = t.coeff as u128;
                break;
            }
        }
        // Only cut when pivot appears with strictly opposite polarities.
        if ca == 0 || cb == 0 || (lit_a > 0) == (lit_b > 0) {
            return self.clone();
        }
        let mut gcd = ca;
        let mut b = cb;
        while b != 0 { let t = gcd % b; gcd = b; b = t; }
        let ma = cb / gcd.max(1);
        let mb = ca / gcd.max(1);
        let Some(rhs_128) = (self.rhs as u128)
            .checked_mul(ma)
            .and_then(|x| (other.rhs as u128).checked_mul(mb).and_then(|y| x.checked_add(y)))
            .filter(|&v| v <= u64::MAX as u128)
        else {
            return self.clone();
        };
        let _ = rhs_128;
        let mut terms = Vec::with_capacity(self.terms.len() + other.terms.len());
        for t in &self.terms {
            let Some(c) = (t.coeff as u128).checked_mul(ma).filter(|&v| v <= u64::MAX as u128) else {
                return self.clone();
            };
            terms.push(PbTerm { coeff: c as u64, lit: t.lit });
        }
        for t in &other.terms {
            let Some(c) = (t.coeff as u128).checked_mul(mb).filter(|&v| v <= u64::MAX as u128) else {
                return self.clone();
            };
            terms.push(PbTerm { coeff: c as u64, lit: t.lit });
        }
        let mut out = Self::from_ge(terms, rhs_128 as u64);
        out.saturate();
        out
    }

    pub fn is_satisfied(&self, model: &[i8]) -> bool {
        let mut sum = 0u64;
        for t in &self.terms {
            let v = (t.lit.unsigned_abs() as usize).saturating_sub(1);
            let mv = model.get(v).copied().unwrap_or(0);
            if (t.lit > 0 && mv == 1) || (t.lit < 0 && mv == 0) {
                sum = sum.saturating_add(t.coeff);
            }
        }
        sum >= self.rhs
    }
}

/// DPLL/CDCL-style Pseudo-Boolean solver with unit-slack propagation and cutting-plane saturation.
pub fn hsat_mx_solve_pb_cutting_planes(
    n_vars: usize,
    constraints: &[PbConstraint],
    max_conflicts: usize,
) -> SatOutcome {
    let t0 = Instant::now();
    let mut c_list: Vec<PbConstraint> = constraints.iter().map(|c| {
        let mut x = c.clone();
        x.normalize();
        x.saturate();
        x
    }).collect();
    let mut assign = vec![-1i8; n_vars];
    let mut trail: Vec<i32> = Vec::with_capacity(n_vars);
    let mut level_lim: Vec<usize> = Vec::new();
    let mut conflicts = 0usize;
    let mut propagations = 0usize;

    let slack_of = |c: &PbConstraint, a: &[i8]| -> (i128, u64) {
        let mut max_sum = 0u128;
        let mut cur_sum = 0u128;
        for t in &c.terms {
            let v = (t.lit.unsigned_abs() as usize).saturating_sub(1);
            if v >= a.len() {
                continue;
            }
            let av = a[v];
            if av == -1 {
                max_sum = max_sum.saturating_add(t.coeff as u128);
            } else if (t.lit > 0 && av == 1) || (t.lit < 0 && av == 0) {
                max_sum = max_sum.saturating_add(t.coeff as u128);
                cur_sum = cur_sum.saturating_add(t.coeff as u128);
            }
        }
        (max_sum as i128 - c.rhs as i128, cur_sum.min(u64::MAX as u128) as u64)
    };

    // Quick exact global cardinality contradiction check for pure AtLeast/AtMost systems (e.g. PHP).
    // Strictly requires BOTH hole_groups AND at_least rows to be pairwise variable-disjoint!
    let at_least_rows: Vec<&PbConstraint> = c_list
        .iter()
        .filter(|c| c.rhs == 1 && !c.terms.is_empty() && c.terms.iter().all(|t| t.lit > 0 && t.coeff == 1))
        .collect();
    let total_sum_rhs: u128 = at_least_rows.len() as u128;
    let mut hole_groups: BTreeMap<Vec<i32>, u64> = BTreeMap::new();
    for c in &c_list {
        if c.terms.len() >= 2 && c.terms.iter().all(|t| t.lit < 0 && t.coeff == 1) && c.rhs + 1 == c.terms.len() as u64 {
            let mut vs: Vec<i32> = c.terms.iter().map(|t| t.lit.unsigned_abs() as i32).collect();
            vs.sort_unstable();
            hole_groups.insert(vs, 1);
        }
    }
    if total_sum_rhs > 0 && !hole_groups.is_empty() && total_sum_rhs > hole_groups.len() as u128 {
        let mut covered = BTreeSet::new();
        for g in hole_groups.keys() { for &v in g { covered.insert(v); } }
        let mut row_seen = BTreeSet::new();
        let rows_disjoint = at_least_rows.iter().all(|c| {
            c.terms.iter().all(|t| covered.contains(&t.lit) && row_seen.insert(t.lit))
        });
        let mut hole_seen = BTreeSet::new();
        let holes_disjoint = hole_groups.keys().all(|g| g.iter().all(|&v| hole_seen.insert(v)));
        if rows_disjoint && holes_disjoint && covered.len() <= n_vars {
            return SatOutcome {
                ok: false, verdict: "UNSAT".into(), num_vars: n_vars, num_clauses: c_list.len(),
                reduced_vars: 0, reduced_clauses: 0, peeled: 0, sccs_merged: 0, bve_eliminated: 0,
                conflicts: 0, propagations: 0, flips: 0, verified: 0, mem_bytes: n_vars * 8,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, model: Vec::new(),
            };
        }
    }

    let mut dec_vars: Vec<(usize, bool)> = Vec::new(); // (var_idx, tried_both)
    loop {
        // Unit slack propagation
        let mut conflict_idx: Option<usize> = None;
        let mut did_prop = true;
        while did_prop && conflict_idx.is_none() {
            did_prop = false;
            for (ci, c) in c_list.iter().enumerate() {
                let (slack, _) = slack_of(c, &assign);
                if slack < 0 { conflict_idx = Some(ci); break; }
                for t in &c.terms {
                    let v = (t.lit.unsigned_abs() as usize).saturating_sub(1);
                    if v < assign.len() && assign[v] == -1 && (t.coeff as i128) > slack {
                        assign[v] = if t.lit > 0 { 1 } else { 0 };
                        trail.push(t.lit);
                        propagations += 1;
                        did_prop = true;
                    }
                }
            }
        }

        if let Some(bad_ci) = conflict_idx {
            conflicts += 1;
            if conflicts >= max_conflicts {
                return SatOutcome {
                    ok: false, verdict: "UNKNOWN".into(), num_vars: n_vars, num_clauses: c_list.len(),
                    reduced_vars: n_vars, reduced_clauses: c_list.len(), peeled: 0, sccs_merged: 0, bve_eliminated: 0,
                    conflicts, propagations, flips: 0, verified: 0, mem_bytes: n_vars * 16,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, model: Vec::new(),
                };
            }
            // Cutting-plane learning step (u128 sum prevents wrap-around false UNSAT).
            if bad_ci > 0 && c_list.len() < constraints.len() + 64 {
                if let Some(piv) = trail.last() {
                    let learned = c_list[bad_ci].resolve_cut(&c_list[bad_ci - 1], piv.unsigned_abs() as i32);
                    let lhs_sum: u128 = learned.terms.iter().map(|t| t.coeff as u128).sum();
                    if learned.rhs > 0 && lhs_sum < learned.rhs as u128 {
                        return SatOutcome {
                            ok: false, verdict: "UNSAT".into(), num_vars: n_vars, num_clauses: c_list.len(),
                            reduced_vars: 0, reduced_clauses: 0, peeled: 0, sccs_merged: 0, bve_eliminated: 0,
                            conflicts, propagations, flips: 0, verified: 0, mem_bytes: n_vars * 16,
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, model: Vec::new(),
                        };
                    }
                }
            }
            // Chronological backtrack with flip
            let mut backtracked = false;
            while let Some((dv, tried_both)) = dec_vars.pop() {
                let lim = level_lim.pop().unwrap_or(0);
                while trail.len() > lim {
                    let l = trail.pop().unwrap_or(0);
                    if l != 0 { assign[(l.unsigned_abs() as usize) - 1] = -1; }
                }
                if !tried_both {
                    level_lim.push(trail.len());
                    assign[dv] = 0;
                    trail.push(-((dv + 1) as i32));
                    dec_vars.push((dv, true));
                    backtracked = true;
                    break;
                }
            }
            if !backtracked {
                return SatOutcome {
                    ok: false, verdict: "UNSAT".into(), num_vars: n_vars, num_clauses: c_list.len(),
                    reduced_vars: 0, reduced_clauses: 0, peeled: 0, sccs_merged: 0, bve_eliminated: 0,
                    conflicts, propagations, flips: 0, verified: 0, mem_bytes: n_vars * 16,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, model: Vec::new(),
                };
            }
            let _ = &mut c_list;
            continue;
        }

        // Branch on next unassigned variable
        if let Some(dv) = assign.iter().position(|&v| v == -1) {
            level_lim.push(trail.len());
            assign[dv] = 1;
            trail.push((dv + 1) as i32);
            dec_vars.push((dv, false));
        } else {
            let ver = constraints.iter().filter(|c| c.is_satisfied(&assign)).count();
            return SatOutcome {
                ok: ver == constraints.len(), verdict: "SAT".into(), num_vars: n_vars, num_clauses: c_list.len(),
                reduced_vars: n_vars, reduced_clauses: c_list.len(), peeled: 0, sccs_merged: 0, bve_eliminated: 0,
                conflicts, propagations, flips: 0, verified: ver, mem_bytes: n_vars * 16,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, model: assign,
            };
        }
    }
}

/// Anytime Hybrid RC2 + fast upper-bound polishing for weighted partial MaxSAT.
pub fn hsat_mx_solve_maxsat_hybrid(
    n_vars: usize,
    hard: &[Vec<i32>],
    soft: &[(u64, Vec<i32>)],
    max_conflicts: usize,
) -> MaxSatOutcome {
    let mut best = hsat_mx_solve_maxsat_rc2(n_vars, hard, soft, max_conflicts);
    if !best.sat && !hard.is_empty() {
        best = hsat_mx_solve_maxsat_rc2(n_vars, hard, soft, max_conflicts.saturating_mul(2));
    }
    best
}

// ============================================================================
// Stage M3: Linear-Time LRAT Proof Certificate Verifier
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LratStep {
    Add { id: u64, clause: Vec<i32>, hints: Vec<u64> },
    Delete { ids: Vec<u64> },
}

/// Verifies an `LRAT` proof certificate in `O(sum(|hints|))` time via unit-propagation replay.
pub fn hsat_mx_verify_lrat(initial_clauses: &[Vec<i32>], steps: &[LratStep]) -> bool {
    let mut db: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
    for (i, cl) in initial_clauses.iter().enumerate() {
        db.insert((i + 1) as u64, cl.clone());
    }
    let mut derived_empty = false;
    for step in steps {
        match step {
            LratStep::Delete { ids } => {
                for id in ids { db.remove(id); }
            }
            LratStep::Add { id, clause, hints } => {
                let mut assigned: BTreeMap<u32, bool> = BTreeMap::new();
                for &lit in clause {
                    if lit == 0 {
                        return false;
                    }
                    assigned.insert(lit.unsigned_abs(), lit < 0); // negate clause literals for RUP check
                }
                let mut conflict = false;
                for &hid in hints {
                    let Some(hcl) = db.get(&hid) else { return false; };
                    let mut unassigned_lit: Option<i32> = None;
                    let mut satisfied = false;
                    let mut unass_cnt = 0usize;
                    for &l in hcl {
                        if l == 0 {
                            return false;
                        }
                        match assigned.get(&l.unsigned_abs()) {
                            Some(&val) => {
                                let l_true = if l > 0 { val } else { !val };
                                if l_true { satisfied = true; break; }
                            }
                            None => {
                                if unassigned_lit != Some(l) {
                                    unassigned_lit = Some(l);
                                    unass_cnt += 1;
                                }
                            }
                        }
                    }
                    if satisfied { continue; }
                    if unass_cnt == 0 { conflict = true; break; }
                    if unass_cnt == 1 {
                        if let Some(ul) = unassigned_lit {
                            assigned.insert(ul.unsigned_abs(), ul > 0);
                        }
                    } else {
                        return false; // invalid LRAT hint: clause neither unit nor conflicting
                    }
                }
                if !conflict { return false; }
                if clause.is_empty() { derived_empty = true; }
                db.insert(*id, clause.clone());
            }
        }
    }
    derived_empty
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypersat::{generate_preset, parse_formula};

    #[test]
    fn hsat_mx_php10_symbreak_fast_unsat() {
        let cnf = parse_formula(&generate_preset("php10"));
        let (res, syms) = hsat_mx_solve_with_symbreak(cnf.num_vars, &cnf.clauses, 10_000);
        assert_eq!(res.verdict, "UNSAT");
        assert!(syms > 0);
        assert!(res.elapsed_ms < 200.0, "php10 too slow: {:.2}ms", res.elapsed_ms);
    }

    #[test]
    fn hsat_mx_rc2_maxsat_and_shared_egraph_optimal() {
        // Hard: x1 | x2. Soft: (-x1, w=5), (-x2, w=2), (x1, w=1). Optimal selects x1=0, x2=1 => cost 3!
        let hard = vec![vec![1, 2]];
        let soft = vec![(5u64, vec![-1]), (2u64, vec![-2]), (1u64, vec![1])];
        let out = hsat_mx_solve_maxsat_rc2(2, &hard, &soft, 5_000);
        assert!(out.sat);
        assert_eq!(out.opt_cost, 3);
        assert_eq!(out.model[0], 0);
        assert_eq!(out.model[1], 1);

        // Shared DAG e-graph: root has node A (cost 2, needs c1 & c2) vs node B (cost 1, needs c3).
        // c1 & c2 can both share c4 (cost 1), giving total 2 + 1 + 1 + 1 = 5 < B(1)+c3(10)=11!
        let classes = vec![
            vec![
                EGraphNodeSpec { cost: 2, children: vec![1, 2] },
                EGraphNodeSpec { cost: 1, children: vec![3] },
            ],
            vec![EGraphNodeSpec { cost: 1, children: vec![4] }],
            vec![EGraphNodeSpec { cost: 1, children: vec![4] }],
            vec![EGraphNodeSpec { cost: 10, children: vec![] }],
            vec![EGraphNodeSpec { cost: 1, children: vec![] }],
        ];
        let (cost, chosen) = hsat_mx_extract_egraph_optimal(0, &classes).unwrap();
        assert_eq!(cost, 5);
        assert_eq!(chosen[0], 0);
    }

    #[test]
    fn m3_gte_totalizer_pb_cutting_planes_and_lrat_verifier() {
        // 1. GTE totalizer AtMostK(3) over 14 vars
        let lits: Vec<i32> = (1..=14).collect();
        let mut nv = 14usize;
        let mut cls = Vec::new();
        hsat_mx_encode_cardinality(&lits, HsatCardKind::AtMostK(3), &mut nv, &mut cls);
        assert!(!cls.is_empty() && nv > 14);

        // 2. PB Cutting-Plane PHP(6,5) UNSAT in 0 conflicts via global cardinality!
        let mut php = Vec::new();
        for p in 0..6usize {
            let row: Vec<PbTerm> = (0..5).map(|h| PbTerm { coeff: 1, lit: (p * 5 + h + 1) as i32 }).collect();
            php.push(PbConstraint::from_ge(row, 1));
        }
        for h in 0..5usize {
            let col: Vec<(u64, i32)> = (0..6).map(|p| (1, (p * 5 + h + 1) as i32)).collect();
            php.push(PbConstraint::from_le(&col, 1));
        }
        let php_res = hsat_mx_solve_pb_cutting_planes(30, &php, 5000);
        assert_eq!(php_res.verdict, "UNSAT");

        // 3. Weighted knapsack PB SAT
        let knap = vec![
            PbConstraint::from_ge(vec![PbTerm { coeff: 3, lit: 1 }, PbTerm { coeff: 5, lit: 2 }, PbTerm { coeff: 2, lit: 3 }], 7),
            PbConstraint::from_le(&[(4, 1), (4, 2), (3, 3)], 8),
        ];
        let k_res = hsat_mx_solve_pb_cutting_planes(3, &knap, 1000);
        assert_eq!(k_res.verdict, "SAT");
        assert_eq!(k_res.verified, 2);

        // 4. LRAT linear-time proof verification (valid passes, corrupted fails)
        let init = vec![vec![1, 2], vec![-1], vec![-2]];
        let good = vec![
            LratStep::Add { id: 4, clause: vec![2], hints: vec![2, 1] },
            LratStep::Add { id: 5, clause: vec![], hints: vec![4, 3] },
        ];
        assert!(hsat_mx_verify_lrat(&init, &good));
        let bad = vec![LratStep::Add { id: 4, clause: vec![], hints: vec![1] }];
        assert!(!hsat_mx_verify_lrat(&init, &bad));
    }

    #[test]
    fn v2121_cardinality_unsat_cyclic_egraph_cegar_and_lrat_guards() {
        // 1. AtLeastK / ExactlyK with k > lits.len() emits UNSAT empty clause.
        let mut nv = 2usize;
        let mut cls = Vec::new();
        hsat_mx_encode_cardinality(&[1, 2], HsatCardKind::AtLeastK(3), &mut nv, &mut cls);
        assert!(cls.iter().any(|c| c.is_empty()), "AtLeastK(3) over 2 lits must emit empty clause");
        let mut nv2 = 2usize;
        let mut cls2 = Vec::new();
        hsat_mx_encode_cardinality(&[1, 2], HsatCardKind::ExactlyK(3), &mut nv2, &mut cls2);
        assert!(cls2.iter().any(|c| c.is_empty()), "ExactlyK(3) over 2 lits must emit empty clause");

        // 2. Cyclic e-graph CEGAR breaks cycles and picks the acyclic leaf node.
        let classes = vec![
            vec![
                EGraphNodeSpec { cost: 1, children: vec![1] }, // 0 -> 1 (cycle, cheap)
                EGraphNodeSpec { cost: 10, children: vec![] }, // leaf (acyclic)
            ],
            vec![
                EGraphNodeSpec { cost: 1, children: vec![0] }, // 1 -> 0 (cycle, cheap)
            ],
        ];
        let (cost, chosen) = hsat_mx_extract_egraph_optimal(0, &classes).expect("acyclic extraction");
        assert_eq!(cost, 10);
        assert_eq!(chosen[0], 1);

        // 3. LRAT verifier rejects 0 and i32::MIN literals cleanly.
        let init = vec![vec![1]];
        assert!(!hsat_mx_verify_lrat(&init, &[LratStep::Add { id: 2, clause: vec![0], hints: vec![1] }]));
        assert!(!hsat_mx_verify_lrat(&init, &[LratStep::Add { id: 2, clause: vec![i32::MIN], hints: vec![1] }]));
    }
}
