//! Loop & Straight-Line Middle-End Optimizer Leaf Module (`fan_out = 2`, zero `.unwrap()`):
//! 1. LICM (Loop-Invariant Code Motion) for pure invariant assignments in `For` loops.
//! 2. Straight-line CSE (Common Subexpression Elimination) for repeated pure compound expressions.
//! 3. Value-range strength reduction (`var % 2^k -> bit_and`, `var / 2^k -> bit_shr`, `x / C -> x * inv_C`).
//! 4. Small fixed-trip loop unrolling (`1 <= end - start <= 8`, simple straight-line body).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::optimizer_passes::OptStats;

fn is_pure_math_fn(name: &str) -> bool {
    matches!(
        name,
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2"
            | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh"
            | "sqrt" | "rsqrt" | "abs" | "floor" | "ceil" | "fract" | "sign"
            | "exp" | "log" | "pow" | "min" | "max" | "clamp" | "mix" | "fma" | "select"
            | "bit_and" | "bit_or" | "bit_xor" | "bit_not" | "bit_shl" | "bit_shr"
            | "int" | "float"
    )
}

pub(crate) fn is_pure_expr(e: &Expr) -> bool {
    match e {
        Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::VarRef { .. } => true,
        Expr::Str { .. } => false,
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            is_pure_expr(operand)
        }
        Expr::BinOp { left, right, .. } => is_pure_expr(left) && is_pure_expr(right),
        Expr::Call { name, args, .. } => is_pure_math_fn(name) && args.iter().all(is_pure_expr),
        _ => false,
    }
}

fn expr_nodes(e: &Expr) -> usize {
    match e {
        Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::Str { .. } | Expr::VarRef { .. } => 1,
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            1 + expr_nodes(operand)
        }
        Expr::BinOp { left, right, .. } => 1 + expr_nodes(left) + expr_nodes(right),
        Expr::Call { args, .. } => 1 + args.iter().map(expr_nodes).sum::<usize>(),
        _ => 1,
    }
}

fn collect_reads_expr(e: &Expr, out: &mut HashSet<String>) {
    match e {
        Expr::VarRef { name, .. } => { out.insert(name.clone()); }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            collect_reads_expr(operand, out);
        }
        Expr::BinOp { left, right, .. } => {
            collect_reads_expr(left, out);
            collect_reads_expr(right, out);
        }
        Expr::Call { args, .. } | Expr::ListLit { elements: args, .. } | Expr::VecLit { elements: args, .. } => {
            for a in args { collect_reads_expr(a, out); }
        }
        Expr::Index { target, index, index2, .. } => {
            collect_reads_expr(target, out);
            collect_reads_expr(index, out);
            if let Some(i2) = index2 { collect_reads_expr(i2, out); }
        }
        Expr::Slice { target, start, end, .. } => {
            collect_reads_expr(target, out);
            collect_reads_expr(start, out);
            collect_reads_expr(end, out);
        }
        Expr::MethodCall { target, args, .. } => {
            out.insert(target.clone());
            for a in args { collect_reads_expr(a, out); }
        }
        _ => {}
    }
}

fn collect_writes_stmts(stmts: &[Stmt], out: &mut HashSet<String>, counts: &mut HashMap<String, usize>) {
    for st in stmts {
        match st {
            Stmt::VarAssign { name, .. } => {
                out.insert(name.clone());
                *counts.entry(name.clone()).or_insert(0) += 1;
            }
            Stmt::IndexAssign { target, .. } => {
                out.insert(target.clone());
                *counts.entry(target.clone()).or_insert(0) += 1;
            }
            Stmt::If { then_body, else_body, .. } => {
                collect_writes_stmts(then_body, out, counts);
                collect_writes_stmts(else_body, out, counts);
            }
            Stmt::Switch { cases, default_body, .. } => {
                for c in cases { collect_writes_stmts(&c.body, out, counts); }
                collect_writes_stmts(default_body, out, counts);
            }
            Stmt::For { var, body, .. } => {
                out.insert(var.clone());
                *counts.entry(var.clone()).or_insert(0) += 1;
                collect_writes_stmts(body, out, counts);
            }
            Stmt::While { body, .. } | Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => {
                collect_writes_stmts(body, out, counts);
            }
            Stmt::Clear { targets, .. } => {
                for t in targets {
                    match t {
                        ClearTarget::Var { name, .. } => { out.insert(name.clone()); }
                        ClearTarget::ListSlice { name, .. } | ClearTarget::ListMethod { name, .. } => {
                            out.insert(name.clone());
                        }
                        _ => {}
                    }
                }
            }
            Stmt::ParBlock { tasks, .. } => {
                for t in tasks {
                    for a in &t.args {
                        if matches!(a.mode.as_str(), "out" | "inout" | "reduce") {
                            if let Expr::VarRef { name, .. } = &a.expr {
                                out.insert(name.clone());
                            }
                        }
                    }
                }
            }
            Stmt::ExprStmt { expr: Expr::MethodCall { target, method, .. }, .. }
                if matches!(method.as_str(), "push" | "pop" | "clear" | "set" | "extend") =>
            {
                out.insert(target.clone());
            }
            Stmt::ExprStmt { expr: Expr::Call { args, .. }, .. } => {
                for a in args {
                    if let Expr::VarRef { name, .. } = a {
                        out.insert(name.clone());
                        *counts.entry(name.clone()).or_insert(0) += 1;
                    }
                }
            }
            Stmt::Spawn { call, .. } => {
                for a in &call.args {
                    if matches!(a.mode.as_str(), "out" | "inout" | "reduce") {
                        if let Expr::VarRef { name, .. } = &a.expr {
                            out.insert(name.clone());
                            *counts.entry(name.clone()).or_insert(0) += 1;
                        }
                    }
                }
            }
            Stmt::Dispatch { args, .. } => {
                for a in args {
                    if matches!(a.mode.as_str(), "out" | "inout" | "reduce") {
                        if let Expr::VarRef { name, .. } = &a.expr {
                            out.insert(name.clone());
                            *counts.entry(name.clone()).or_insert(0) += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_all_reads_stmts(stmts: &[Stmt], out: &mut HashSet<String>) {
    for st in stmts {
        match st {
            Stmt::VarAssign { value, .. } => collect_reads_expr(value, out),
            Stmt::IndexAssign { index, index2, value, .. } => {
                collect_reads_expr(index, out);
                if let Some(i2) = index2 { collect_reads_expr(i2, out); }
                collect_reads_expr(value, out);
            }
            Stmt::Return { value: Some(v), .. } | Stmt::Yield { value: v, .. } | Stmt::ExprStmt { expr: v, .. } => {
                collect_reads_expr(v, out);
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                collect_reads_expr(cond, out);
                collect_all_reads_stmts(then_body, out);
                collect_all_reads_stmts(else_body, out);
            }
            Stmt::For { start, end, step, body, .. } => {
                collect_reads_expr(start, out);
                collect_reads_expr(end, out);
                if let Some(s) = step { collect_reads_expr(s, out); }
                collect_all_reads_stmts(body, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_reads_expr(cond, out);
                collect_all_reads_stmts(body, out);
            }
            Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => {
                collect_all_reads_stmts(body, out);
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                collect_reads_expr(expr, out);
                for c in cases { collect_all_reads_stmts(&c.body, out); }
                collect_all_reads_stmts(default_body, out);
            }
            _ => {}
        }
    }
}

fn expr_key(e: &Expr) -> Option<String> {
    match e {
        Expr::Int { val, .. } => Some(format!("I({})", val)),
        Expr::Float { val, .. } if val.is_finite() => Some(format!("F({:x})", val.to_bits())),
        Expr::Bool { val, .. } => Some(format!("B({})", val)),
        Expr::VarRef { name, .. } => Some(format!("V({})", name)),
        Expr::UnaryOp { op, operand, .. } => Some(format!("U({},{})", op, expr_key(operand)?)),
        Expr::BinOp { op, left, right, .. } => Some(format!("O({},{},{})", op, expr_key(left)?, expr_key(right)?)),
        Expr::Call { name, args, .. } if is_pure_math_fn(name) => {
            let mut s = format!("C({}", name);
            for a in args {
                s.push(',');
                s.push_str(&expr_key(a)?);
            }
            s.push(')');
            Some(s)
        }
        _ => None,
    }
}

fn collect_cse_candidates(e: &Expr, counts: &mut HashMap<String, (usize, Expr)>) {
    if is_pure_expr(e) && expr_nodes(e) >= 3 && matches!(e, Expr::BinOp { .. } | Expr::Call { .. }) {
        if let Some(k) = expr_key(e) {
            let ent = counts.entry(k).or_insert_with(|| (0, e.clone()));
            ent.0 += 1;
        }
    }
    match e {
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } => collect_cse_candidates(operand, counts),
        Expr::BinOp { op, left, right, .. } => {
            collect_cse_candidates(left, counts);
            if !matches!(op.as_str(), "&&" | "||") {
                collect_cse_candidates(right, counts);
            }
        }
        Expr::Call { args, .. } => {
            for a in args { collect_cse_candidates(a, counts); }
        }
        _ => {}
    }
}

fn replace_expr_key(e: Expr, target_key: &str, tmp_name: &str, hits: &mut usize) -> Expr {
    if is_pure_expr(&e) && expr_key(&e).as_deref() == Some(target_key) {
        *hits += 1;
        let ln = match &e {
            Expr::BinOp { line, .. } | Expr::Call { line, .. } => *line,
            _ => 0,
        };
        return Expr::VarRef { name: tmp_name.to_string(), line: ln };
    }
    match e {
        Expr::UnaryOp { op, operand, line } => Expr::UnaryOp {
            op,
            operand: Box::new(replace_expr_key(*operand, target_key, tmp_name, hits)),
            line,
        },
        Expr::BinOp { op, left, right, line } => Expr::BinOp {
            op,
            left: Box::new(replace_expr_key(*left, target_key, tmp_name, hits)),
            right: Box::new(replace_expr_key(*right, target_key, tmp_name, hits)),
            line,
        },
        Expr::Call { name, args, line } => Expr::Call {
            name,
            args: args.into_iter().map(|a| replace_expr_key(a, target_key, tmp_name, hits)).collect(),
            line,
        },
        other => other,
    }
}

fn infer_var_prefix(e: &Expr) -> &'static str {
    match e {
        Expr::Int { .. } => "i",
        Expr::Float { .. } => "f",
        Expr::Bool { .. } => "b",
        Expr::Call { name, .. }
            if matches!(
                name.as_str(),
                "int" | "bit_and" | "bit_or" | "bit_xor" | "bit_not" | "bit_shl" | "bit_shr"
            ) =>
        {
            "i"
        }
        Expr::Call { name, args, .. }
            if matches!(
                name.as_str(),
                "float"
                    | "sqrt"
                    | "rsqrt"
                    | "sin"
                    | "cos"
                    | "tan"
                    | "asin"
                    | "acos"
                    | "atan"
                    | "atan2"
                    | "sinh"
                    | "cosh"
                    | "tanh"
                    | "asinh"
                    | "exp"
                    | "ln"
                    | "log2"
                    | "pow"
                    | "floor"
                    | "ceil"
                    | "round"
                    | "fma"
            ) =>
        {
            if let Some(a0) = args.first() {
                let ap = infer_var_prefix(a0);
                if matches!(ap, "v" | "w" | "p") {
                    ap
                } else {
                    "f"
                }
            } else {
                "f"
            }
        }
        Expr::BinOp { left, right, op, .. } => {
            if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||") {
                "b"
            } else {
                let lp = infer_var_prefix(left);
                let rp = infer_var_prefix(right);
                if lp == "i" && rp == "i" && op != "/" {
                    "i"
                } else if (lp == "f" || lp == "i") && (rp == "f" || rp == "i") {
                    "f"
                } else {
                    ""
                }
            }
        }
        Expr::UnaryOp { op, operand, .. } => {
            if op == "!" {
                "b"
            } else {
                let p = infer_var_prefix(operand);
                if matches!(p, "i" | "f") { p } else { "" }
            }
        }
        Expr::VarRef { name, .. } if name.starts_with("i_") => "i",
        Expr::VarRef { name, .. } if name.starts_with("f_") => "f",
        Expr::VarRef { name, .. } if name.starts_with("b_") => "b",
        _ => "",
    }
}

fn apply_cse_in_var_assign(stmts: Vec<Stmt>, stats: &mut OptStats, cse_seq: &mut usize) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for st in stmts {
        if let Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line } = st {
            let mut counts = HashMap::new();
            collect_cse_candidates(&value, &mut counts);
            let mut cur_val = value;
            let mut best: Option<(usize, String, Expr)> = None;
            for (k, (cnt, ex)) in counts {
                if cnt >= 2 && matches!(infer_var_prefix(&ex), "f" | "i") {
                    let score = cnt * expr_nodes(&ex);
                    if best.as_ref().map_or(true, |(bs, _, _)| score > *bs) {
                        best = Some((score, k, ex));
                    }
                }
            }
            if let Some((_, k, ex)) = best {
                *cse_seq += 1;
                let pfx = infer_var_prefix(&ex);
                let tmp = format!("{}_cse_{}", pfx, *cse_seq);
                let mut hits = 0usize;
                let rewritten = replace_expr_key(cur_val.clone(), &k, &tmp, &mut hits);
                if hits >= 2 {
                    out.push(Stmt::VarAssign {
                        name: tmp,
                        value: ex,
                        op: "=".into(),
                        capacity: None,
                        cap2: None,
                        in_cache: false,
                        in_shared: false,
                        stack_name: None,
                        is_let: false,
                        explicit_type: Some(if pfx == "i" { "i64".into() } else { "f64".into() }),
                        line,
                    });
                    cur_val = rewritten;
                    stats.folded_exprs += hits - 1;
                }
            }
            out.push(Stmt::VarAssign { name, value: cur_val, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line });
        } else {
            out.push(st);
        }
    }
    out
}

fn strength_reduce_expr(e: Expr, nonneg_ints: &HashSet<String>, stats: &mut OptStats) -> Expr {
    match e {
        Expr::UnaryOp { op, operand, line } => Expr::UnaryOp {
            op,
            operand: Box::new(strength_reduce_expr(*operand, nonneg_ints, stats)),
            line,
        },
        Expr::BinOp { op, left, right, line } => {
            let l = strength_reduce_expr(*left, nonneg_ints, stats);
            let r = strength_reduce_expr(*right, nonneg_ints, stats);
            if let (Expr::VarRef { ref name, .. }, Expr::Int { val: d, .. }) = (&l, &r) {
                if nonneg_ints.contains(name) && *d > 1 && (*d as u64).is_power_of_two() && *d <= (1i64 << 30) {
                    if op == "%" {
                        stats.strength_reduced += 1;
                        return Expr::Call {
                            name: "bit_and".into(),
                            args: vec![l, Expr::Int { val: d - 1, line }],
                            line,
                        };
                    }
                }
            }
            // Exact normal power-of-two float divisors only (prevents IEEE-754 rounding drift e.g. / 3.0, / 49.0).
            if op == "/" {
                if let Expr::Float { val: c, .. } = &r {
                    if c.is_normal()
                        && (c.to_bits() & ((1u64 << 52) - 1)) == 0
                        && c.abs() != 1.0
                        && !matches!(l, Expr::Float { .. } | Expr::Int { .. })
                    {
                        let inv = 1.0_f64 / *c;
                        if inv.is_normal() {
                            stats.strength_reduced += 1;
                            return Expr::BinOp {
                                op: "*".into(),
                                left: Box::new(l),
                                right: Box::new(Expr::Float { val: inv, line }),
                                line,
                            };
                        }
                    }
                }
            }
            Expr::BinOp { op, left: Box::new(l), right: Box::new(r), line }
        }
        Expr::Call { name, args, line } => Expr::Call {
            name,
            args: args.into_iter().map(|a| strength_reduce_expr(a, nonneg_ints, stats)).collect(),
            line,
        },
        other => other,
    }
}

fn subst_int_in_expr(e: &Expr, var: &str, val: i64) -> Expr {
    match e {
        Expr::VarRef { name, line } if name == var => Expr::Int { val, line: *line },
        Expr::UnaryOp { op, operand, line } => Expr::UnaryOp {
            op: op.clone(),
            operand: Box::new(subst_int_in_expr(operand, var, val)),
            line: *line,
        },
        Expr::BinOp { op, left, right, line } => Expr::BinOp {
            op: op.clone(),
            left: Box::new(subst_int_in_expr(left, var, val)),
            right: Box::new(subst_int_in_expr(right, var, val)),
            line: *line,
        },
        Expr::Call { name, args, line } => Expr::Call {
            name: name.clone(),
            args: args.iter().map(|a| subst_int_in_expr(a, var, val)).collect(),
            line: *line,
        },
        Expr::Index { target, index, index2, line } => Expr::Index {
            target: Box::new(subst_int_in_expr(target, var, val)),
            index: Box::new(subst_int_in_expr(index, var, val)),
            index2: index2.as_ref().map(|i2| Box::new(subst_int_in_expr(i2, var, val))),
            line: *line,
        },
        Expr::Slice { target, start, end, line } => Expr::Slice {
            target: Box::new(subst_int_in_expr(target, var, val)),
            start: Box::new(subst_int_in_expr(start, var, val)),
            end: Box::new(subst_int_in_expr(end, var, val)),
            line: *line,
        },
        Expr::VecLit { elements, line } => Expr::VecLit {
            elements: elements.iter().map(|a| subst_int_in_expr(a, var, val)).collect(),
            line: *line,
        },
        Expr::ListLit { elements, line } => Expr::ListLit {
            elements: elements.iter().map(|a| subst_int_in_expr(a, var, val)).collect(),
            line: *line,
        },
        Expr::MatLit { rows, cols, fill, line } => Expr::MatLit {
            rows: Box::new(subst_int_in_expr(rows, var, val)),
            cols: Box::new(subst_int_in_expr(cols, var, val)),
            fill: fill.as_ref().map(|f| Box::new(subst_int_in_expr(f, var, val))),
            line: *line,
        },
        Expr::Pipe { target, line } => Expr::Pipe {
            target: Box::new(subst_int_in_expr(target, var, val)),
            line: *line,
        },
        Expr::MethodCall { target, method, args, line } => Expr::MethodCall {
            target: target.clone(),
            method: method.clone(),
            args: args.iter().map(|a| subst_int_in_expr(a, var, val)).collect(),
            line: *line,
        },
        Expr::FieldAccess { target, field, line } => Expr::FieldAccess {
            target: Box::new(subst_int_in_expr(target, var, val)),
            field: field.clone(),
            line: *line,
        },
        other => other.clone(),
    }
}

fn expr_has_region_ref(e: &Expr) -> bool {
    match e {
        Expr::RegionExpr { .. } => true,
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            expr_has_region_ref(operand)
        }
        Expr::BinOp { left, right, .. } => expr_has_region_ref(left) || expr_has_region_ref(right),
        Expr::Call { args, .. } | Expr::MethodCall { args, .. } | Expr::VecLit { elements: args, .. } | Expr::ListLit { elements: args, .. } => {
            args.iter().any(expr_has_region_ref)
        }
        Expr::Index { target, index, index2, .. } => {
            expr_has_region_ref(target) || expr_has_region_ref(index) || index2.as_ref().is_some_and(|x| expr_has_region_ref(x))
        }
        Expr::Slice { target, start, end, .. } => expr_has_region_ref(target) || expr_has_region_ref(start) || expr_has_region_ref(end),
        Expr::MatLit { rows, cols, fill, .. } => {
            expr_has_region_ref(rows) || expr_has_region_ref(cols) || fill.as_ref().is_some_and(|x| expr_has_region_ref(x))
        }
        _ => false,
    }
}

fn can_unroll_simple_body(body: &[Stmt], loop_var: &str) -> bool {
    if body.is_empty() || body.len() > 4 {
        return false;
    }
    body.iter().all(|st| match st {
        Stmt::VarAssign { name, value, capacity, cap2, in_cache, in_shared, stack_name, .. } => {
            name != loop_var
                && !expr_has_region_ref(value)
                && capacity.is_none()
                && cap2.is_none()
                && !*in_cache
                && !*in_shared
                && stack_name.is_none()
        }
        Stmt::IndexAssign { target, index, index2, value, .. } => {
            target != loop_var
                && !expr_has_region_ref(index)
                && !index2.as_ref().is_some_and(|x| expr_has_region_ref(x))
                && !expr_has_region_ref(value)
        }
        _ => false,
    })
}

fn unroll_body_iter(body: &[Stmt], loop_var: &str, k: i64) -> Vec<Stmt> {
    body.iter()
        .map(|st| match st {
            Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line } => {
                Stmt::VarAssign {
                    name: name.clone(),
                    value: subst_int_in_expr(value, loop_var, k),
                    op: op.clone(),
                    capacity: capacity.clone(),
                    cap2: cap2.clone(),
                    in_cache: *in_cache,
                    in_shared: *in_shared,
                    stack_name: stack_name.clone(),
                    is_let: *is_let,
                    explicit_type: explicit_type.clone(),
                    line: *line,
                }
            }
            Stmt::IndexAssign { target, index, index2, value, op, line } => Stmt::IndexAssign {
                target: target.clone(),
                index: subst_int_in_expr(index, loop_var, k),
                index2: index2.as_ref().map(|i2| subst_int_in_expr(i2, loop_var, k)),
                value: subst_int_in_expr(value, loop_var, k),
                op: op.clone(),
                line: *line,
            },
            other => other.clone(),
        })
        .collect()
}

fn opt_block_loop_cse(
    stmts: Vec<Stmt>,
    nonneg_ints: &HashSet<String>,
    stats: &mut OptStats,
    cse_seq: &mut usize,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for st in stmts {
        match st {
            Stmt::For { var, start, end, step, body, line } => {
                let start = strength_reduce_expr(start, nonneg_ints, stats);
                let end = strength_reduce_expr(end, nonneg_ints, stats);
                let step = step.map(|s| strength_reduce_expr(s, nonneg_ints, stats));

                let mut inner_nn = nonneg_ints.clone();
                let step_is_pos = step.as_ref().map_or(true, |s| matches!(s, Expr::Int { val, .. } if *val >= 1));
                let mut writes = HashSet::new();
                let mut write_counts = HashMap::new();
                collect_writes_stmts(&body, &mut writes, &mut write_counts);
                let var_mutated = writes.contains(&var);
                if matches!(start, Expr::Int { val, .. } if val >= 0) && step_is_pos && !var_mutated {
                    inner_nn.insert(var.clone());
                } else {
                    inner_nn.remove(&var);
                }

                // Recurse first so inner loops unroll & reduce before LICM inspects outer body.
                let mut body = opt_block_loop_cse(body, &inner_nn, stats, cse_seq);

                // Small constant-trip loop unroll (1 <= trip <= 8, step == 1)
                if let (Expr::Int { val: s_v, .. }, Expr::Int { val: e_v, .. }) = (&start, &end) {
                    let step_is_one = step.as_ref().map_or(true, |s| matches!(s, Expr::Int { val: 1, .. }));
                    let trip = e_v.saturating_sub(*s_v);
                    if step_is_one && (1..=8).contains(&trip) && can_unroll_simple_body(&body, &var) {
                        for k in *s_v..*e_v {
                            out.extend(unroll_body_iter(&body, &var, k));
                        }
                        stats.strength_reduced += 1;
                        continue;
                    }
                }

                // LICM: hoist pure loop-invariant VarAssign statements before the loop,
                // keeping hoisted bindings in scope for codegen_rust by wrapping both inside
                // `if start < end { ...; for ... }` when trip count isn't statically positive.
                let mut hoisted: Vec<Stmt> = Vec::new();
                let mut kept: Vec<Stmt> = Vec::with_capacity(body.len());
                if step_is_pos && is_pure_expr(&start) && is_pure_expr(&end) {
                    writes.clear();
                    write_counts.clear();
                    collect_writes_stmts(&body, &mut writes, &mut write_counts);
                    writes.insert(var.clone());
                    let mut seen_control_or_effect = false;
                    let mut reads_before = HashSet::new();
                    for s in body.drain(..) {
                        if !seen_control_or_effect {
                            if let Stmt::VarAssign { ref name, ref value, ref op, ref capacity, ref cap2, in_cache, in_shared, ref stack_name, .. } = s {
                                if op == "="
                                    && capacity.is_none()
                                    && cap2.is_none()
                                    && !in_cache
                                    && !in_shared
                                    && stack_name.is_none()
                                    && write_counts.get(name).copied().unwrap_or(0) == 1
                                    && is_pure_expr(value)
                                    && !reads_before.contains(name)
                                {
                                    let mut rhs_reads = HashSet::new();
                                    collect_reads_expr(value, &mut rhs_reads);
                                    if rhs_reads.iter().all(|r| !writes.contains(r)) {
                                        writes.remove(name);
                                        hoisted.push(s);
                                        stats.strength_reduced += 1;
                                        continue;
                                    }
                                }
                                if !is_pure_expr(value) {
                                    seen_control_or_effect = true;
                                }
                            } else {
                                seen_control_or_effect = true;
                            }
                        }
                        collect_all_reads_stmts(std::slice::from_ref(&s), &mut reads_before);
                        kept.push(s);
                    }
                } else {
                    kept = body;
                }
                let for_stmt = Stmt::For { var, start: start.clone(), end: end.clone(), step, body: kept, line };
                if !hoisted.is_empty() {
                    let can_skip_guard = matches!((&start, &end), (Expr::Int { val: a, .. }, Expr::Int { val: b, .. }) if a < b);
                    if can_skip_guard {
                        out.extend(hoisted);
                        out.push(for_stmt);
                    } else {
                        hoisted.push(for_stmt);
                        out.push(Stmt::If {
                            cond: Expr::BinOp {
                                op: "<".into(),
                                left: Box::new(start),
                                right: Box::new(end),
                                line,
                            },
                            then_body: hoisted,
                            else_body: Vec::new(),
                            line,
                        });
                    }
                } else {
                    out.push(for_stmt);
                }
            }
            Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line } => {
                let value = strength_reduce_expr(value, nonneg_ints, stats);
                let value = if op == "=" && is_pure_expr(&value) && expr_nodes(&value) >= 4 && expr_nodes(&value) <= 24 {
                    crate::deep_egraph_opt::eg_superoptimize_ast_expr(value, nonneg_ints, stats)
                } else {
                    value
                };
                out.push(Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line });
            }
            Stmt::IndexAssign { target, index, index2, value, op, line } => {
                out.push(Stmt::IndexAssign {
                    target,
                    index: strength_reduce_expr(index, nonneg_ints, stats),
                    index2: index2.map(|i2| strength_reduce_expr(i2, nonneg_ints, stats)),
                    value: strength_reduce_expr(value, nonneg_ints, stats),
                    op,
                    line,
                });
            }
            Stmt::If { cond, then_body, else_body, line } => {
                out.push(Stmt::If {
                    cond: strength_reduce_expr(cond, nonneg_ints, stats),
                    then_body: opt_block_loop_cse(then_body, nonneg_ints, stats, cse_seq),
                    else_body: opt_block_loop_cse(else_body, nonneg_ints, stats, cse_seq),
                    line,
                });
            }
            Stmt::While { cond, bound, body, line } => {
                out.push(Stmt::While {
                    cond: strength_reduce_expr(cond, nonneg_ints, stats),
                    bound,
                    body: opt_block_loop_cse(body, &HashSet::new(), stats, cse_seq),
                    line,
                });
            }
            Stmt::Region { body, cache_budget, stack_name, wipe, target_var, is_let, line } => {
                out.push(Stmt::Region {
                    body: opt_block_loop_cse(body, nonneg_ints, stats, cse_seq),
                    cache_budget,
                    stack_name,
                    wipe,
                    target_var,
                    is_let,
                    line,
                });
            }
            Stmt::Return { value, line } => {
                out.push(Stmt::Return {
                    value: value.map(|v| strength_reduce_expr(v, nonneg_ints, stats)),
                    line,
                });
            }
            other => out.push(other),
        }
    }
    apply_cse_in_var_assign(out, stats, cse_seq)
}

pub fn run_loop_and_cse_passes(program: &mut Program, stats: &mut OptStats) {
    let mut cse_seq = 0usize;
    let empty_nn = HashSet::new();
    for f in &mut program.functions {
        f.body = opt_block_loop_cse(std::mem::take(&mut f.body), &empty_nn, stats, &mut cse_seq);
    }
    program.top_stmts = opt_block_loop_cse(std::mem::take(&mut program.top_stmts), &empty_nn, stats, &mut cse_seq);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_source;

    #[test]
    fn licm_cse_range_bitmask_and_unroll_preserve_exact_result() {
        let src = r#"@mem(8KB);
@cache(1KB);
@call(1KB);
fn k(in i_n: i64, in f_b: f64) -> f64 {
  f_acc = 0.0;
  f_seed = f_b * 0.25 + 1.0;
  for i_i in 0..i_n {
    f_inv = sin(f_seed) + cos(f_seed);
    i_m = i_i % 16;
    f_t = (f_b + 1.5) * (f_b + 1.5) + (f_b + 1.5) * 0.5;
    f_s = 0.0;
    for i_j in 0..4 {
      f_s = f_s + float(i_j) * 0.25;
    }
    f_acc = f_acc + f_inv * 0.01 + float(i_m) * 0.1 + f_t * 0.01 + f_s;
  }
  return f_acc;
}
fn main() -> void {
  print(k(100, 2.0));
}
"#;
        let prog = parse_source(src).expect("parse");
        let rep0 = crate::verifier::verify_program(&prog, None);
        assert!(rep0.ok, "{:?}", rep0.diagnostics);
        let vm0 = crate::vm::run_program(&prog, &rep0);
        assert!(vm0.ok);

        let mut opt = prog.clone();
        let mut st = OptStats::default();
        run_loop_and_cse_passes(&mut opt, &mut st);
        assert!(st.strength_reduced >= 3, "expected LICM+unroll+bitmask, got {:?}", st);
        assert!(st.folded_exprs >= 1, "expected CSE fold, got {:?}", st);

        let rep1 = crate::verifier::verify_program(&opt, None);
        assert!(rep1.ok, "{:?}", rep1.diagnostics);
        let vm1 = crate::vm::run_program(&opt, &rep1);
        assert!(vm1.ok);
        let v0: f64 = vm0.stdout.trim().parse().expect("f0");
        let v1: f64 = vm1.stdout.trim().parse().expect("f1");
        assert!((v0 - v1).abs() < 1e-9, "mismatch v0={v0} v1={v1}");
    }

    #[test]
    fn non_power_of_two_float_div_is_not_strength_reduced() {
        let src = r#"
@mem(4KB);
@cache(1KB);
@call(1KB);
fn f(f_x: f64) -> f64 {
  return f_x / 49.0;
}
fn main() -> void {
  print(f(49.0));
}
"#;
        let mut prog = parse_source(src).expect("parse");
        let mut st = OptStats::default();
        run_loop_and_cse_passes(&mut prog, &mut st);
        assert_eq!(st.strength_reduced, 0, "x / 49.0 must not be strength-reduced: {:?}", st);
        let rep = crate::verifier::verify_program(&prog, None);
        assert!(rep.ok);
        let vm = crate::vm::run_program(&prog, &rep);
        assert!(vm.ok && vm.stdout.trim() == "1.0", "vm={:?}", vm);
    }
}
