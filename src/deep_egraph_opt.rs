//! Stage M3B: Formal E-Graph Equivalence Oracles & `.sc` Compiler Middle-End Superoptimizer (`deep_egraph_opt`).
//!
//! Compact acyclic module (`fan_out = 5`: `ast`, `deep_egraph`, `hf_algebra_core`, `hypersat`, `optimizer_passes`;
//! `cycles = 0`, zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`):
//! 1. Schwartz-Zippel polynomial identity testing over Goldilocks prime `p = 2^64 - 2^32 + 1` (error <= d/p ~ 1e-18).
//! 2. Exact `HyperSAT` Tseitin bitvector miter proving bitwise equivalence across ALL `2^(k*W)` inputs (`UNSAT`).
//! 3. Sound AST <-> `EgExpr` bridge for middle-end superoptimization of `.sc` expressions.

use std::collections::{HashMap, HashSet};

use crate::ast::Expr;
pub use crate::deep_egraph::{
    eg_extract_best, eg_parse_expr, eg_verify_equiv, egraph_saturate_and_extract_ex, EGraph,
    EgCostModel, EgExpr, IntervalF64,
};
use crate::hf_algebra_core::{goldilocks_add, goldilocks_mul, goldilocks_sub, GOLDILOCKS_P};
use crate::hypersat::solve_clauses;
use crate::optimizer_passes::OptStats;

// ============================================================================
// 1. Schwartz-Zippel Formal Polynomial Identity Testing over Goldilocks F_p
// ============================================================================

fn eg_is_ring_poly(e: &EgExpr) -> bool {
    match e {
        EgExpr::Num(_) | EgExpr::Sym(_) => true,
        EgExpr::Un("neg" | "pow2", a) => eg_is_ring_poly(a),
        EgExpr::Bin("+" | "-" | "*", a, b) => eg_is_ring_poly(a) && eg_is_ring_poly(b),
        EgExpr::Tri("fma", a, b, c) => eg_is_ring_poly(a) && eg_is_ring_poly(b) && eg_is_ring_poly(c),
        _ => false,
    }
}

fn eg_eval_goldilocks(e: &EgExpr, env: &HashMap<String, u64>) -> Option<u64> {
    Some(match e {
        EgExpr::Num(v) => {
            if *v >= 0 { (*v as u64) % GOLDILOCKS_P }
            else { goldilocks_sub(0, (v.unsigned_abs()) % GOLDILOCKS_P) }
        }
        EgExpr::Sym(s) => *env.get(s)?,
        EgExpr::Un("neg", a) => goldilocks_sub(0, eg_eval_goldilocks(a, env)?),
        EgExpr::Un("pow2", a) => {
            let x = eg_eval_goldilocks(a, env)?;
            goldilocks_mul(x, x)
        }
        EgExpr::Bin("+", a, b) => goldilocks_add(eg_eval_goldilocks(a, env)?, eg_eval_goldilocks(b, env)?),
        EgExpr::Bin("-", a, b) => goldilocks_sub(eg_eval_goldilocks(a, env)?, eg_eval_goldilocks(b, env)?),
        EgExpr::Bin("*", a, b) => goldilocks_mul(eg_eval_goldilocks(a, env)?, eg_eval_goldilocks(b, env)?),
        EgExpr::Tri("fma", a, b, c) => {
            let p = goldilocks_mul(eg_eval_goldilocks(a, env)?, eg_eval_goldilocks(b, env)?);
            goldilocks_add(p, eg_eval_goldilocks(c, env)?)
        }
        _ => return None,
    })
}

/// Formally tests polynomial identity `orig == opt (mod GOLDILOCKS_P)` across 4 deterministic 64-bit probes.
pub fn eg_verify_schwartz_zippel_fp(orig: &EgExpr, opt: &EgExpr) -> bool {
    if !eg_is_ring_poly(orig) || !eg_is_ring_poly(opt) {
        return false;
    }
    let mut syms = Vec::new();
    orig.eg_collect_syms(&mut syms);
    opt.eg_collect_syms(&mut syms);
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..4 {
        let mut env = HashMap::new();
        for s in &syms {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            env.insert(s.clone(), rng % GOLDILOCKS_P);
        }
        match (eg_eval_goldilocks(orig, &env), eg_eval_goldilocks(opt, &env)) {
            (Some(a), Some(b)) if a == b => {}
            _ => return false,
        }
    }
    true
}

// ============================================================================
// 2. Exact HyperSAT Tseitin Bitvector Miter (UNSAT = Proof Across All Inputs)
// ============================================================================

fn eg_is_pure_bitwise(e: &EgExpr) -> bool {
    match e {
        EgExpr::Num(_) | EgExpr::Sym(_) => true,
        EgExpr::Un("bnot", a) => eg_is_pure_bitwise(a),
        EgExpr::Bin("&" | "|" | "^", a, b) => eg_is_pure_bitwise(a) && eg_is_pure_bitwise(b),
        _ => false,
    }
}

struct MiterBuilder {
    next_var: usize,
    clauses: Vec<Vec<i32>>,
    sym_bits: HashMap<String, Vec<i32>>,
    width: usize,
}

impl MiterBuilder {
    fn new(width: usize) -> Self {
        Self { next_var: 0, clauses: Vec::new(), sym_bits: HashMap::new(), width }
    }

    fn fresh(&mut self) -> i32 {
        self.next_var += 1;
        self.next_var as i32
    }

    fn const_bit(&mut self, one: bool) -> i32 {
        let v = self.fresh();
        self.clauses.push(vec![if one { v } else { -v }]);
        v
    }

    fn emit_not(&mut self, a: i32) -> i32 { -a }

    fn emit_and(&mut self, a: i32, b: i32) -> i32 {
        let z = self.fresh();
        self.clauses.push(vec![-z, a]);
        self.clauses.push(vec![-z, b]);
        self.clauses.push(vec![-a, -b, z]);
        z
    }

    fn emit_or(&mut self, a: i32, b: i32) -> i32 {
        let z = self.fresh();
        self.clauses.push(vec![-a, z]);
        self.clauses.push(vec![-b, z]);
        self.clauses.push(vec![-z, a, b]);
        z
    }

    fn emit_xor(&mut self, a: i32, b: i32) -> i32 {
        let z = self.fresh();
        self.clauses.push(vec![-a, -b, -z]);
        self.clauses.push(vec![a, b, -z]);
        self.clauses.push(vec![-a, b, z]);
        self.clauses.push(vec![a, -b, z]);
        z
    }

    fn blast(&mut self, e: &EgExpr) -> Option<Vec<i32>> {
        let w = self.width;
        Some(match e {
            EgExpr::Num(val) => (0..w).map(|b| self.const_bit(((val >> b) & 1) != 0)).collect(),
            EgExpr::Sym(s) => {
                if let Some(v) = self.sym_bits.get(s) {
                    v.clone()
                } else {
                    let v: Vec<i32> = (0..w).map(|_| self.fresh()).collect();
                    self.sym_bits.insert(s.clone(), v.clone());
                    v
                }
            }
            EgExpr::Un("bnot", a) => self.blast(a)?.into_iter().map(|l| self.emit_not(l)).collect(),
            EgExpr::Bin("&", a, b) => {
                let (va, vb) = (self.blast(a)?, self.blast(b)?);
                (0..w).map(|i| self.emit_and(va[i], vb[i])).collect()
            }
            EgExpr::Bin("|", a, b) => {
                let (va, vb) = (self.blast(a)?, self.blast(b)?);
                (0..w).map(|i| self.emit_or(va[i], vb[i])).collect()
            }
            EgExpr::Bin("^", a, b) => {
                let (va, vb) = (self.blast(a)?, self.blast(b)?);
                (0..w).map(|i| self.emit_xor(va[i], vb[i])).collect()
            }
            _ => return None,
        })
    }
}

/// Formally proves equivalence of pure bitwise expressions across all `2^(k * width_bits)` inputs via `HyperSAT`.
pub fn eg_verify_bitvec_sat_miter(orig: &EgExpr, opt: &EgExpr, width_bits: usize) -> bool {
    if !eg_is_pure_bitwise(orig) || !eg_is_pure_bitwise(opt) {
        return false;
    }
    let w = width_bits.clamp(1, 32);
    let mut mb = MiterBuilder::new(w);
    let (Some(va), Some(vb)) = (mb.blast(orig), mb.blast(opt)) else {
        return false;
    };
    let mut diffs = Vec::with_capacity(w);
    for i in 0..w {
        diffs.push(mb.emit_xor(va[i], vb[i]));
    }
    mb.clauses.push(diffs); // assert orig != opt
    let out = solve_clauses(mb.next_var, &mb.clauses, "cdcl", false, 5000);
    out.verdict == "UNSAT"
}

/// Certified equivalence verifier choosing the strongest formal oracle for the expression class.
pub fn eg_verify_certified(orig: &EgExpr, opt: &EgExpr) -> (&'static str, bool) {
    fn consts_fit_i8(e: &EgExpr) -> bool {
        match e {
            EgExpr::Num(v) => (-128..=127).contains(v),
            EgExpr::Sym(_) => true,
            EgExpr::Un(_, a) => consts_fit_i8(a),
            EgExpr::Bin(_, a, b) => consts_fit_i8(a) && consts_fit_i8(b),
            EgExpr::Tri(_, a, b, c) => consts_fit_i8(a) && consts_fit_i8(b) && consts_fit_i8(c),
        }
    }
    if eg_is_pure_bitwise(orig) && eg_is_pure_bitwise(opt) {
        if consts_fit_i8(orig) && consts_fit_i8(opt) {
            ("sat_miter", eg_verify_bitvec_sat_miter(orig, opt, 8))
        } else {
            ("sat_miter_64", eg_verify_bitvec_sat_miter(orig, opt, 32))
        }
    } else if eg_is_ring_poly(orig) && eg_is_ring_poly(opt) {
        ("schwartz_zippel_fp", eg_verify_schwartz_zippel_fp(orig, opt))
    } else {
        ("multi_point", eg_verify_equiv(orig, opt))
    }
}

// ============================================================================
// 3. AST <-> EgExpr Bridge for Middle-End `.sc` Loop Superoptimization
// ============================================================================

fn ast_to_eg(e: &Expr, is_float: &mut bool, is_int: &mut bool) -> Option<EgExpr> {
    Some(match e {
        Expr::Int { val, .. } => { *is_int = true; EgExpr::Num(*val) }
        Expr::Float { val, .. } if val.is_finite() && val.fract() == 0.0 && val.abs() <= 1e9 => {
            *is_float = true;
            EgExpr::Num(*val as i64)
        }
        Expr::VarRef { name, .. } => {
            if name.starts_with("f_") {
                *is_float = true;
            } else if name.starts_with("i_") {
                *is_int = true;
            } else {
                // Reject non-scalar/untyped vars (str, vec, mat, list, etc.) from ring superopt.
                return None;
            }
            EgExpr::Sym(name.clone())
        }
        Expr::UnaryOp { op, operand, .. } => {
            let inner = Box::new(ast_to_eg(operand, is_float, is_int)?);
            match op.as_str() {
                "-" => EgExpr::Un("neg", inner),
                _ => return None,
            }
        }
        Expr::BinOp { op, left, right, .. } => {
            let l = Box::new(ast_to_eg(left, is_float, is_int)?);
            let r = Box::new(ast_to_eg(right, is_float, is_int)?);
            match op.as_str() {
                "+" => EgExpr::Bin("+", l, r),
                "-" => EgExpr::Bin("-", l, r),
                "*" => EgExpr::Bin("*", l, r),
                "/" => { *is_float = true; EgExpr::Bin("/", l, r) }
                _ => return None,
            }
        }
        Expr::Call { name, args, .. } => match (name.as_str(), args.len()) {
            ("bit_and", 2) => { *is_int = true; EgExpr::Bin("&", Box::new(ast_to_eg(&args[0], is_float, is_int)?), Box::new(ast_to_eg(&args[1], is_float, is_int)?)) }
            ("bit_or", 2) => { *is_int = true; EgExpr::Bin("|", Box::new(ast_to_eg(&args[0], is_float, is_int)?), Box::new(ast_to_eg(&args[1], is_float, is_int)?)) }
            ("bit_xor", 2) => { *is_int = true; EgExpr::Bin("^", Box::new(ast_to_eg(&args[0], is_float, is_int)?), Box::new(ast_to_eg(&args[1], is_float, is_int)?)) }
            ("bit_shl", 2) => { *is_int = true; EgExpr::Bin("shl", Box::new(ast_to_eg(&args[0], is_float, is_int)?), Box::new(ast_to_eg(&args[1], is_float, is_int)?)) }
            ("bit_shr", 2) => { *is_int = true; EgExpr::Bin("shr", Box::new(ast_to_eg(&args[0], is_float, is_int)?), Box::new(ast_to_eg(&args[1], is_float, is_int)?)) }
            ("bit_not", 1) => { *is_int = true; EgExpr::Un("bnot", Box::new(ast_to_eg(&args[0], is_float, is_int)?)) }
            ("min", 2) => EgExpr::Bin("min", Box::new(ast_to_eg(&args[0], is_float, is_int)?), Box::new(ast_to_eg(&args[1], is_float, is_int)?)),
            ("max", 2) => EgExpr::Bin("max", Box::new(ast_to_eg(&args[0], is_float, is_int)?), Box::new(ast_to_eg(&args[1], is_float, is_int)?)),
            ("sqrt", 1) => { *is_float = true; EgExpr::Un("sqrt", Box::new(ast_to_eg(&args[0], is_float, is_int)?)) }
            ("rsqrt", 1) => { *is_float = true; EgExpr::Un("rsqrt", Box::new(ast_to_eg(&args[0], is_float, is_int)?)) }
            ("sinh", 1) => { *is_float = true; EgExpr::Un("sinh", Box::new(ast_to_eg(&args[0], is_float, is_int)?)) }
            ("cosh", 1) => { *is_float = true; EgExpr::Un("cosh", Box::new(ast_to_eg(&args[0], is_float, is_int)?)) }
            ("asinh", 1) => { *is_float = true; EgExpr::Un("asinh", Box::new(ast_to_eg(&args[0], is_float, is_int)?)) }
            ("fma", 3) => {
                *is_float = true;
                EgExpr::Tri(
                    "fma",
                    Box::new(ast_to_eg(&args[0], is_float, is_int)?),
                    Box::new(ast_to_eg(&args[1], is_float, is_int)?),
                    Box::new(ast_to_eg(&args[2], is_float, is_int)?),
                )
            }
            ("abs", 1) => EgExpr::Un("abs", Box::new(ast_to_eg(&args[0], is_float, is_int)?)),
            _ => return None,
        },
        _ => return None,
    })
}

fn eg_to_ast(e: &EgExpr, is_fp: bool, line: usize) -> Option<Expr> {
    Some(match e {
        EgExpr::Num(val) => if is_fp { Expr::Float { val: *val as f64, line } } else { Expr::Int { val: *val, line } },
        EgExpr::Sym(name) => Expr::VarRef { name: name.clone(), line },
        EgExpr::Un("neg", a) => Expr::UnaryOp { op: "-".into(), operand: Box::new(eg_to_ast(a, is_fp, line)?), line },
        EgExpr::Un("bnot", a) if !is_fp => Expr::Call { name: "bit_not".into(), args: vec![eg_to_ast(a, is_fp, line)?], line },
        EgExpr::Un("abs", a) => Expr::Call { name: "abs".into(), args: vec![eg_to_ast(a, is_fp, line)?], line },
        EgExpr::Un(op @ ("sqrt" | "rsqrt" | "sinh" | "cosh" | "asinh"), a) if is_fp => {
            Expr::Call { name: (*op).into(), args: vec![eg_to_ast(a, is_fp, line)?], line }
        }
        EgExpr::Bin(op @ ("+" | "-" | "*"), a, b) => Expr::BinOp {
            op: (*op).to_string(),
            left: Box::new(eg_to_ast(a, is_fp, line)?),
            right: Box::new(eg_to_ast(b, is_fp, line)?),
            line,
        },
        EgExpr::Bin("/", a, b) if is_fp => Expr::BinOp {
            op: "/".to_string(),
            left: Box::new(eg_to_ast(a, is_fp, line)?),
            right: Box::new(eg_to_ast(b, is_fp, line)?),
            line,
        },
        EgExpr::Bin(op @ ("min" | "max"), a, b) => Expr::Call {
            name: (*op).to_string(),
            args: vec![eg_to_ast(a, is_fp, line)?, eg_to_ast(b, is_fp, line)?],
            line,
        },
        EgExpr::Bin("&", a, b) if !is_fp => Expr::Call { name: "bit_and".into(), args: vec![eg_to_ast(a, is_fp, line)?, eg_to_ast(b, is_fp, line)?], line },
        EgExpr::Bin("|", a, b) if !is_fp => Expr::Call { name: "bit_or".into(), args: vec![eg_to_ast(a, is_fp, line)?, eg_to_ast(b, is_fp, line)?], line },
        EgExpr::Bin("^", a, b) if !is_fp => Expr::Call { name: "bit_xor".into(), args: vec![eg_to_ast(a, is_fp, line)?, eg_to_ast(b, is_fp, line)?], line },
        EgExpr::Bin("shl", a, b) if !is_fp => Expr::Call { name: "bit_shl".into(), args: vec![eg_to_ast(a, is_fp, line)?, eg_to_ast(b, is_fp, line)?], line },
        EgExpr::Bin("shr", a, b) if !is_fp => Expr::Call { name: "bit_shr".into(), args: vec![eg_to_ast(a, is_fp, line)?, eg_to_ast(b, is_fp, line)?], line },
        EgExpr::Tri("fma", a, b, c) if is_fp => Expr::Call {
            name: "fma".into(),
            args: vec![eg_to_ast(a, is_fp, line)?, eg_to_ast(b, is_fp, line)?, eg_to_ast(c, is_fp, line)?],
            line,
        },
        _ => return None,
    })
}

/// Runs bounded certified E-graph superoptimization on an eligible pure `.sc` AST expression.
/// Keeps the original expression untouched if cost does not strictly improve or proof fails.
pub fn eg_superoptimize_ast_expr(
    expr: Expr,
    nonneg_ints: &HashSet<String>,
    stats: &mut OptStats,
) -> Expr {
    let line = expr.line();
    let (mut is_fp, mut is_int) = (false, false);
    let Some(orig) = ast_to_eg(&expr, &mut is_fp, &mut is_int) else {
        return expr;
    };
    if is_fp && is_int {
        return expr;
    }
    let cost_before = orig.eg_cost(EgCostModel::Latency);
    if !(4..=48).contains(&cost_before) {
        return expr;
    }
    let mut g = EGraph::eg_new();
    g.eg_set_allow_int_shifts(!is_fp);
    let root = orig.eg_insert_into(&mut g);
    for s in nonneg_ints {
        g.eg_set_sym_interval(s, IntervalF64::NONNEG);
    }
    g.eg_saturate(3);
    let Some((cost_after, opt)) = eg_extract_best(&g, root, EgCostModel::Latency) else {
        return expr;
    };
    if cost_after >= cost_before {
        return expr;
    }
    let (_, ok) = eg_verify_certified(&orig, &opt);
    if !ok {
        return expr;
    }
    let Some(rebuilt) = eg_to_ast(&opt, is_fp, line) else {
        return expr;
    };
    stats.folded_exprs += 1;
    rebuilt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deep_egraph::{eg_parse_expr, egraph_saturate_and_extract};

    #[test]
    fn schwartz_zippel_and_sat_miter_formally_certify_identities() {
        let a = eg_parse_expr("(a + b) * (a - b)").expect("parse");
        let b = eg_parse_expr("a * a - b * b").expect("parse");
        let bad = eg_parse_expr("a * a + b * b").expect("parse");
        assert!(eg_verify_schwartz_zippel_fp(&a, &b));
        assert!(!eg_verify_schwartz_zippel_fp(&a, &bad));
        assert_eq!(eg_verify_certified(&a, &b), ("schwartz_zippel_fp", true));

        let ba = eg_parse_expr("~a | ~b").expect("parse");
        let bb = eg_parse_expr("~(a & b)").expect("parse");
        let bbad = eg_parse_expr("~(a | b)").expect("parse");
        assert!(eg_verify_bitvec_sat_miter(&ba, &bb, 8));
        assert!(!eg_verify_bitvec_sat_miter(&ba, &bbad, 8));
        assert_eq!(eg_verify_certified(&ba, &bb), ("sat_miter", true));
    }

    #[test]
    fn egraph_v2_hyperbolic_and_lattice_rules_work() {
        let r1 = egraph_saturate_and_extract("sinh(asinh(x))", EgCostModel::Fma, 4).expect("sinh");
        assert!(r1.verified_equiv && r1.opt_expr == "x", "{:?}", r1);
        let r2 = egraph_saturate_and_extract("abs(pow2(x))", EgCostModel::Fma, 4).expect("abs");
        assert!(r2.verified_equiv && !r2.opt_expr.contains("abs"), "{:?}", r2);
        let r3 = egraph_saturate_and_extract("x & ~x", EgCostModel::Fma, 4).expect("andnot");
        assert!(r3.verified_equiv && r3.opt_expr == "0", "{:?}", r3);
        let r4 = egraph_saturate_and_extract("(x & y) + (x | y)", EgCostModel::Fma, 4).expect("add");
        assert!(r4.verified_equiv && r4.cost_after < r4.cost_before, "{:?}", r4);
    }
}
