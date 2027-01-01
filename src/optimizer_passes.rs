//! Compile-Time Optimizer Secondary Passes (DSE, Switch Promotion, Inlining, ConstProp, SAT Pruning).

use std::collections::{HashMap, HashSet};

use crate::ast::*;

#[derive(Clone, Debug, Default)]
pub struct OptStats {
    pub folded_exprs: usize,
    pub fma_fused: usize,
    pub strength_reduced: usize,
    pub dce_stmts: usize,
    pub dse_eliminated: usize,
    pub pruned_fns: usize,
    pub inlined_calls: usize,
    pub tco_fns: usize,
    pub switches_optimized: usize,
    pub sat_pruned: usize,
}


#[inline(never)]
pub(crate) fn dse_pass_stmts(root: &mut Vec<Stmt>, stats: &mut OptStats) {
    let mut stack = vec![root];
    while let Some(block) = stack.pop() {
        if block.len() >= 2 {
            let taken = std::mem::take(block);
            *block = eliminate_straightline_dead_stores(taken, stats);
        }
        for st in block.iter_mut() {
            match st {
                Stmt::If { then_body, else_body, .. } => {
                    stack.push(then_body);
                    stack.push(else_body);
                }
                Stmt::Switch { cases, default_body, .. } => {
                    for c in cases { stack.push(&mut c.body); }
                    stack.push(default_body);
                }
                Stmt::For { body, .. }
                | Stmt::While { body, .. }
                | Stmt::Region { body, .. }
                | Stmt::ParOver { body, .. } => {
                    stack.push(body);
                }
                _ => {}
            }
        }
    }
}

fn is_pure_builtin_fn(name: &str) -> bool {
    matches!(
        name,
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2"
        | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh"
        | "sqrt" | "rsqrt" | "abs" | "floor" | "ceil" | "fract" | "sign" | "saturate"
        | "exp" | "log" | "pow" | "modf" | "min" | "max" | "clamp" | "mix" | "fma" | "select"
        | "dot" | "cross" | "length" | "distance" | "normalize" | "reflect"
        | "vec2" | "vec3" | "vec4" | "rgba" | "int" | "float"
        | "bit_and" | "bit_or" | "bit_xor" | "bit_not" | "bit_shl" | "bit_shr"
        | "bit_rol" | "bit_ror" | "bit_rev" | "bit_bswap" | "bit_popcnt" | "bit_clz" | "bit_ctz"
        | "bit_gray_enc" | "bit_gray_dec" | "bit_zigzag_enc" | "bit_zigzag_dec"
        | "bit_morton2_enc" | "bit_morton2_dec_x" | "bit_morton2_dec_y"
        | "bit_morton3_enc" | "bit_morton3_dec"
        | "swar_pack4" | "swar_add4" | "swar_sub4" | "swar_avg4" | "swar_shl4" | "swar_shr4" | "swar_rgba_lerp"
    )
}

#[inline(never)]
fn expr_is_pure_no_calls(e: &Expr) -> bool {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::Str { .. } | Expr::VarRef { .. } => {}
            Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
                stack.push(operand);
            }
            Expr::BinOp { left, right, .. } => {
                stack.push(left);
                stack.push(right);
            }
            Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
                for el in elements { stack.push(el); }
            }
            Expr::Index { target, index, index2, .. } => {
                stack.push(target);
                stack.push(index);
                if let Some(x) = index2 { stack.push(x); }
            }
            Expr::Slice { target, start, end, .. } => {
                stack.push(target);
                stack.push(start);
                stack.push(end);
            }
            Expr::Call { name, args, .. } if is_pure_builtin_fn(name) => {
                for a in args { stack.push(a); }
            }
            _ => return false,
        }
    }
    true
}

fn expr_reads_var(e: &Expr, target: &str) -> bool {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::VarRef { name, .. } => if name == target { return true; },
            Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
                stack.push(operand);
            }
            Expr::BinOp { left, right, .. } => {
                stack.push(left);
                stack.push(right);
            }
            Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
                for x in elements { stack.push(x); }
            }
            Expr::MatLit { rows, cols, fill, .. } => {
                stack.push(rows);
                stack.push(cols);
                if let Some(f) = fill { stack.push(f); }
            }
            Expr::Index { target: tg, index, index2, .. } => {
                stack.push(tg);
                stack.push(index);
                if let Some(x) = index2 { stack.push(x); }
            }
            Expr::Slice { target: tg, start, end, .. } => {
                stack.push(tg);
                stack.push(start);
                stack.push(end);
            }
            Expr::Call { args, .. } => {
                for a in args { stack.push(a); }
            }
            Expr::MethodCall { target: tg, args, .. } => {
                if tg == target { return true; }
                for a in args { stack.push(a); }
            }
            Expr::RegionExpr { .. } => return true,
            _ => {}
        }
    }
    false
}

fn stmt_touches_var(s: &Stmt, target: &str) -> bool {
    let mut stack = vec![s];
    while let Some(cur) = stack.pop() {
        match cur {
            Stmt::VarAssign { name, value, .. } => {
                if name == target || expr_reads_var(value, target) { return true; }
            }
            Stmt::IndexAssign { target: tg, index, index2, value, .. } => {
                if tg == target
                    || expr_reads_var(index, target)
                    || index2.as_ref().map_or(false, |x| expr_reads_var(x, target))
                    || expr_reads_var(value, target)
                {
                    return true;
                }
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                if expr_reads_var(cond, target) { return true; }
                for x in then_body { stack.push(x); }
                for x in else_body { stack.push(x); }
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                if expr_reads_var(expr, target) { return true; }
                for c in cases { for x in &c.body { stack.push(x); } }
                for x in default_body { stack.push(x); }
            }
            Stmt::For { var, start, end, step, body, .. } => {
                if var == target
                    || expr_reads_var(start, target)
                    || expr_reads_var(end, target)
                    || step.as_ref().map_or(false, |x| expr_reads_var(x, target))
                {
                    return true;
                }
                for x in body { stack.push(x); }
            }
            Stmt::While { cond, body, .. } => {
                if expr_reads_var(cond, target) { return true; }
                for x in body { stack.push(x); }
            }
            Stmt::ExprStmt { expr, .. } | Stmt::Yield { value: expr, .. } => {
                if expr_reads_var(expr, target) { return true; }
            }
            _ => return true,
        }
    }
    false
}

fn stmt_has_exit(s: &Stmt) -> bool {
    let mut stack = vec![s];
    while let Some(cur) = stack.pop() {
        match cur {
            Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. } => return true,
            Stmt::If { then_body, else_body, .. } => {
                for x in then_body { stack.push(x); }
                for x in else_body { stack.push(x); }
            }
            Stmt::Switch { cases, default_body, .. } => {
                for c in cases { for x in &c.body { stack.push(x); } }
                for x in default_body { stack.push(x); }
            }
            _ => {}
        }
    }
    false
}

#[inline(never)]
fn eliminate_straightline_dead_stores(stmts: Vec<Stmt>, stats: &mut OptStats) -> Vec<Stmt> {
    let n = stmts.len();
    let mut keep = vec![true; n];
    for i in 0..n {
        let Stmt::VarAssign {
            ref name,
            ref value,
            ref op,
            capacity: None,
            cap2: None,
            in_cache: false,
            in_shared: false,
            stack_name: None,
            explicit_type: None,
            ..
        } = stmts[i] else {
            continue;
        };
        if op != "=" || !expr_is_pure_no_calls(value) {
            continue;
        }
        for j in (i + 1)..n {
            match &stmts[j] {
                Stmt::VarAssign {
                    name: nm2,
                    value: v2,
                    op: op2,
                    capacity: None,
                    cap2: None,
                    in_cache: false,
                    in_shared: false,
                    stack_name: None,
                    ..
                } => {
                    if nm2 == name {
                        if op2 == "=" && !expr_reads_var(v2, name) {
                            keep[i] = false;
                            stats.dse_eliminated += 1;
                            stats.dce_stmts += 1;
                        }
                        break;
                    }
                    if expr_reads_var(v2, name) {
                        break;
                    }
                }
                Stmt::ExprStmt { expr, .. } if expr_is_pure_no_calls(expr) && !expr_reads_var(expr, name) => {}
                Stmt::If { .. } | Stmt::For { .. } | Stmt::While { .. } | Stmt::Switch { .. }
                    if !stmt_touches_var(&stmts[j], name) && !stmt_has_exit(&stmts[j]) => {}
                _ => break,
            }
        }
    }
    stmts.into_iter().zip(keep).filter_map(|(s, k)| if k { Some(s) } else { None }).collect()
}

fn collect_eq_var_ints<'a>(
    cond: &'a Expr,
    expected_var: &mut Option<&'a str>,
    out: &mut Vec<(i64, Option<i64>)>,
) -> bool {
    match cond {
        Expr::BinOp { op, left, right, .. } if op == "||" => {
            collect_eq_var_ints(left, expected_var, out) && collect_eq_var_ints(right, expected_var, out)
        }
        Expr::BinOp { op, left, right, .. } if op == "==" => {
            let pair = match (left.as_ref(), right.as_ref()) {
                (Expr::VarRef { name, .. }, Expr::Int { val, .. }) => Some((name.as_str(), *val)),
                (Expr::Int { val, .. }, Expr::VarRef { name, .. }) => Some((name.as_str(), *val)),
                _ => None,
            };
            if let Some((vn, iv)) = pair {
                if expected_var.map_or(true, |ev| ev == vn) {
                    *expected_var = Some(vn);
                    out.push((iv, None));
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

fn match_eq_var_ints(cond: &Expr) -> Option<(&str, Vec<(i64, Option<i64>)>)> {
    let mut expected_var = None;
    let mut raw = Vec::new();
    if !collect_eq_var_ints(cond, &mut expected_var, &mut raw) || raw.is_empty() {
        return None;
    }
    let var = expected_var?;
    let mut seen = HashSet::new();
    let mut dedup = Vec::with_capacity(raw.len());
    for (iv, hi) in raw {
        if seen.insert(iv) {
            dedup.push((iv, hi));
        }
    }
    Some((var, dedup))
}

pub(crate) fn try_promote_if_chain_to_switch(
    cond: &Expr,
    then_body: &[Stmt],
    else_body: &[Stmt],
    line: usize,
) -> Option<Stmt> {
    let (scrut_name, first_pats) = match_eq_var_ints(cond)?;
    let mut seen_vals: HashSet<i64> = HashSet::new();
    for &(v, _) in &first_pats {
        seen_vals.insert(v);
    }
    let mut cases = vec![SwitchCase {
        patterns: first_pats,
        body: then_body.to_vec(),
        line,
    }];
    let mut cur_else = else_body;
    let mut default_body = Vec::new();
    while !cur_else.is_empty() {
        if cur_else.len() == 1 {
            if let Stmt::If { cond: c2, then_body: tb2, else_body: eb2, line: l2 } = &cur_else[0] {
                if let Some((vn, pats)) = match_eq_var_ints(c2) {
                    if vn == scrut_name {
                        if pats.iter().any(|&(iv, _)| !seen_vals.insert(iv)) {
                            return None;
                        }
                        cases.push(SwitchCase {
                            patterns: pats,
                            body: tb2.clone(),
                            line: *l2,
                        });
                        cur_else = eb2;
                        continue;
                    }
                }
                return None;
            } else if let Stmt::Switch { expr: Expr::VarRef { name: vn, .. }, mode, cases: csub, default_body: dsub, .. } = &cur_else[0] {
                if vn == scrut_name && mode == "val" {
                    for cs in csub {
                        for &(lo, hi) in &cs.patterns {
                            if hi.is_some() || !seen_vals.insert(lo) {
                                return None;
                            }
                        }
                    }
                    cases.extend(csub.clone());
                    default_body = dsub.clone();
                    break;
                }
                return None;
            }
        }
        default_body = cur_else.to_vec();
        break;
    }
    if cases.len() < 3 {
        return None;
    }
    Some(Stmt::Switch {
        expr: Expr::VarRef { name: scrut_name.to_string(), line },
        mode: "val".into(),
        width: None,
        cases,
        default_body,
        line,
    })
}

#[derive(Clone)]
pub(crate) struct InlineLeaf {
    pub(crate) params: Vec<String>,
    pub(crate) ret_expr: Expr,
}

pub(crate) fn expr_contains_call_to_self(fname: &str, e: &Expr) -> bool {
    match e {
        Expr::Call { name, args, .. } => name == fname || args.iter().any(|a| expr_contains_call_to_self(fname, a)),
        Expr::BinOp { left, right, .. } => expr_contains_call_to_self(fname, left) || expr_contains_call_to_self(fname, right),
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            expr_contains_call_to_self(fname, operand)
        }
        Expr::VecLit { elements, .. } | Expr::ListLit { elements, .. } | Expr::MethodCall { args: elements, .. } => {
            elements.iter().any(|a| expr_contains_call_to_self(fname, a))
        }
        Expr::Index { target, index, index2, .. } => {
            expr_contains_call_to_self(fname, target)
                || expr_contains_call_to_self(fname, index)
                || index2.as_ref().map(|x| expr_contains_call_to_self(fname, x)).unwrap_or(false)
        }
        _ => false,
    }
}

pub(crate) fn expr_uses_call_ctx(e: &Expr) -> bool {
    match e {
        Expr::Call { name, args, .. } => {
            matches!(
                name.as_str(),
                "call_depth" | "call_ctx" | "call_set_stride" | "call_set_mode"
                | "call_shl" | "call_shr" | "call_ror" | "call_mask"
                | "call_slice" | "call_pack_frame" | "call_bit_hash" | "call_switch_key"
            ) || args.iter().any(expr_uses_call_ctx)
        }
        Expr::BinOp { left, right, .. } => expr_uses_call_ctx(left) || expr_uses_call_ctx(right),
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            expr_uses_call_ctx(operand)
        }
        Expr::VecLit { elements, .. } | Expr::ListLit { elements, .. } => elements.iter().any(expr_uses_call_ctx),
        Expr::Index { target, index, index2, .. } => {
            expr_uses_call_ctx(target) || expr_uses_call_ctx(index) || index2.as_ref().map(|x| expr_uses_call_ctx(x)).unwrap_or(false)
        }
        Expr::MethodCall { args, .. } => args.iter().any(expr_uses_call_ctx),
        _ => false,
    }
}

pub(crate) fn expr_node_count(e: &Expr) -> usize {
    match e {
        Expr::BinOp { left, right, .. } => 1 + expr_node_count(left) + expr_node_count(right),
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            1 + expr_node_count(operand)
        }
        Expr::Call { args, .. } | Expr::VecLit { elements: args, .. } | Expr::ListLit { elements: args, .. } => {
            1 + args.iter().map(expr_node_count).sum::<usize>()
        }
        _ => 1,
    }
}

fn count_var_uses(e: &Expr, target: &str) -> usize {
    match e {
        Expr::VarRef { name, .. } => if name == target { 1 } else { 0 },
        Expr::BinOp { left, right, .. } => count_var_uses(left, target) + count_var_uses(right, target),
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            count_var_uses(operand, target)
        }
        Expr::Call { args, .. } | Expr::VecLit { elements: args, .. } | Expr::ListLit { elements: args, .. } | Expr::MethodCall { args, .. } => {
            args.iter().map(|a| count_var_uses(a, target)).sum()
        }
        Expr::Index { target: t, index, index2, .. } => {
            count_var_uses(t, target) + count_var_uses(index, target) + index2.as_ref().map(|x| count_var_uses(x, target)).unwrap_or(0)
        }
        _ => 0,
    }
}

pub(crate) fn subst_expr_params(e: Expr, map: &HashMap<String, Expr>) -> Expr {
    match e {
        Expr::VarRef { name, line } => {
            if let Some(rep) = map.get(&name) {
                rep.clone()
            } else {
                Expr::VarRef { name, line }
            }
        }
        Expr::BinOp { op, left, right, line } => Expr::BinOp {
            op,
            left: Box::new(subst_expr_params(*left, map)),
            right: Box::new(subst_expr_params(*right, map)),
            line,
        },
        Expr::UnaryOp { op, operand, line } => Expr::UnaryOp {
            op,
            operand: Box::new(subst_expr_params(*operand, map)),
            line,
        },
        Expr::Pipe { target, line } => Expr::Pipe {
            target: Box::new(subst_expr_params(*target, map)),
            line,
        },
        Expr::VecLit { elements, line } => Expr::VecLit {
            elements: elements.into_iter().map(|el| subst_expr_params(el, map)).collect(),
            line,
        },
        Expr::ListLit { elements, line } => Expr::ListLit {
            elements: elements.into_iter().map(|el| subst_expr_params(el, map)).collect(),
            line,
        },
        Expr::FieldAccess { target, field, line } => Expr::FieldAccess {
            target: Box::new(subst_expr_params(*target, map)),
            field,
            line,
        },
        Expr::Index { target, index, index2, line } => Expr::Index {
            target: Box::new(subst_expr_params(*target, map)),
            index: Box::new(subst_expr_params(*index, map)),
            index2: index2.map(|i| Box::new(subst_expr_params(*i, map))),
            line,
        },
        Expr::Call { name, args, line } => Expr::Call {
            name,
            args: args.into_iter().map(|a| subst_expr_params(a, map)).collect(),
            line,
        },
        Expr::MethodCall { target, method, args, line } => Expr::MethodCall {
            target,
            method,
            args: args.into_iter().map(|a| subst_expr_params(a, map)).collect(),
            line,
        },
        other => other,
    }
}

fn is_cheap_inline_arg(e: &Expr) -> bool {
    match e {
        Expr::VarRef { .. } | Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } => true,
        Expr::UnaryOp { operand, .. } => is_cheap_inline_arg(operand),
        Expr::FieldAccess { target, .. } => is_cheap_inline_arg(target),
        _ => false,
    }
}

fn inline_in_expr(e: Expr, leaves: &HashMap<String, InlineLeaf>, stats: &mut OptStats, depth: usize) -> Expr {
    if depth > 4 {
        return e;
    }
    match e {
        Expr::Call { name, args, line } => {
            let new_args: Vec<Expr> = args.into_iter().map(|a| inline_in_expr(a, leaves, stats, depth)).collect();
            if let Some(leaf) = leaves.get(&name) {
                if leaf.params.len() == new_args.len() {
                    let safe = leaf.params.iter().zip(new_args.iter()).all(|(pn, arg)| {
                        is_cheap_inline_arg(arg) || count_var_uses(&leaf.ret_expr, pn) <= 1
                    });
                    if safe {
                        let mut map = HashMap::new();
                        for (pn, arg) in leaf.params.iter().zip(new_args.into_iter()) {
                            map.insert(pn.clone(), arg);
                        }
                        stats.inlined_calls += 1;
                        return inline_in_expr(subst_expr_params(leaf.ret_expr.clone(), &map), leaves, stats, depth + 1);
                    }
                }
            }
            Expr::Call { name, args: new_args, line }
        }
        Expr::BinOp { op, left, right, line } => Expr::BinOp {
            op,
            left: Box::new(inline_in_expr(*left, leaves, stats, depth)),
            right: Box::new(inline_in_expr(*right, leaves, stats, depth)),
            line,
        },
        Expr::UnaryOp { op, operand, line } => Expr::UnaryOp {
            op,
            operand: Box::new(inline_in_expr(*operand, leaves, stats, depth)),
            line,
        },
        Expr::VecLit { elements, line } => Expr::VecLit {
            elements: elements.into_iter().map(|a| inline_in_expr(a, leaves, stats, depth)).collect(),
            line,
        },
        Expr::ListLit { elements, line } => Expr::ListLit {
            elements: elements.into_iter().map(|a| inline_in_expr(a, leaves, stats, depth)).collect(),
            line,
        },
        Expr::Pipe { target, line } => Expr::Pipe {
            target: Box::new(inline_in_expr(*target, leaves, stats, depth)),
            line,
        },
        Expr::MethodCall { target, method, args, line } => Expr::MethodCall {
            target,
            method,
            args: args.into_iter().map(|a| inline_in_expr(a, leaves, stats, depth)).collect(),
            line,
        },
        Expr::FieldAccess { target, field, line } => Expr::FieldAccess {
            target: Box::new(inline_in_expr(*target, leaves, stats, depth)),
            field,
            line,
        },
        Expr::Index { target, index, index2, line } => Expr::Index {
            target: Box::new(inline_in_expr(*target, leaves, stats, depth)),
            index: Box::new(inline_in_expr(*index, leaves, stats, depth)),
            index2: index2.map(|i| Box::new(inline_in_expr(*i, leaves, stats, depth))),
            line,
        },
        other => other,
    }
}

pub(crate) fn inline_in_stmts(stmts: Vec<Stmt>, leaves: &HashMap<String, InlineLeaf>, stats: &mut OptStats) -> Vec<Stmt> {
    stmts
        .into_iter()
        .map(|s| match s {
            Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line } => {
                Stmt::VarAssign { name, value: inline_in_expr(value, leaves, stats, 0), op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line }
            }
            Stmt::IndexAssign { target, index, index2, value, op, line } => Stmt::IndexAssign {
                target,
                index: inline_in_expr(index, leaves, stats, 0),
                index2: index2.map(|i| inline_in_expr(i, leaves, stats, 0)),
                value: inline_in_expr(value, leaves, stats, 0),
                op,
                line,
            },
            Stmt::If { cond, then_body, else_body, line } => {
                let mut arms = vec![(
                    inline_in_expr(cond, leaves, stats, 0),
                    inline_in_stmts(then_body, leaves, stats),
                    line,
                )];
                let mut cur_else = else_body;
                while cur_else.len() == 1 && matches!(cur_else[0], Stmt::If { .. }) {
                    if let Some(Stmt::If { cond: c2, then_body: tb2, else_body: eb2, line: l2 }) = cur_else.pop() {
                        arms.push((
                            inline_in_expr(c2, leaves, stats, 0),
                            inline_in_stmts(tb2, leaves, stats),
                            l2,
                        ));
                        cur_else = eb2;
                    }
                }
                let acc_else = inline_in_stmts(cur_else, leaves, stats);
                if let Some((c, tb, l)) = arms.pop() {
                    let mut rebuilt_if = Stmt::If { cond: c, then_body: tb, else_body: acc_else, line: l };
                    while let Some((c2, tb2, l2)) = arms.pop() {
                        rebuilt_if = Stmt::If { cond: c2, then_body: tb2, else_body: vec![rebuilt_if], line: l2 };
                    }
                    rebuilt_if
                } else {
                    Stmt::If { cond: Expr::Bool { val: false, line }, then_body: Vec::new(), else_body: acc_else, line }
                }
            }
            Stmt::Switch { expr, mode, width, cases, default_body, line } => Stmt::Switch {
                expr: inline_in_expr(expr, leaves, stats, 0),
                mode,
                width,
                cases: cases.into_iter().map(|c| SwitchCase {
                    patterns: c.patterns,
                    body: inline_in_stmts(c.body, leaves, stats),
                    line: c.line,
                }).collect(),
                default_body: inline_in_stmts(default_body, leaves, stats),
                line,
            },
            Stmt::For { var, start, end, step, body, line } => Stmt::For {
                var,
                start: inline_in_expr(start, leaves, stats, 0),
                end: inline_in_expr(end, leaves, stats, 0),
                step: step.map(|st| inline_in_expr(st, leaves, stats, 0)),
                body: inline_in_stmts(body, leaves, stats),
                line,
            },
            Stmt::While { cond, bound, body, line } => Stmt::While {
                cond: inline_in_expr(cond, leaves, stats, 0),
                bound,
                body: inline_in_stmts(body, leaves, stats),
                line,
            },
            Stmt::Region { body, cache_budget, stack_name, wipe, target_var, is_let, line } => Stmt::Region {
                body: inline_in_stmts(body, leaves, stats),
                cache_budget,
                stack_name,
                wipe,
                target_var,
                is_let,
                line,
            },
            Stmt::Return { value, line } => Stmt::Return {
                value: value.map(|v| inline_in_expr(v, leaves, stats, 0)),
                line,
            },
            Stmt::ExprStmt { expr, line } => Stmt::ExprStmt {
                expr: inline_in_expr(expr, leaves, stats, 0),
                line,
            },
            other => other,
        })
        .collect()
}

#[inline(never)]
pub(crate) fn expr_is_branchless_safe(e: &Expr) -> bool {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::VarRef { .. } => {}
            Expr::UnaryOp { operand, .. } | Expr::FieldAccess { target: operand, .. } => stack.push(operand),
            Expr::VecLit { elements, .. } => {
                for el in elements { stack.push(el); }
            }
            Expr::BinOp { op, left, right, .. } => {
                if matches!(op.as_str(), "/" | "%") { return false; }
                stack.push(left);
                stack.push(right);
            }
            Expr::Call { name, args, .. } if is_pure_builtin_fn(name) => {
                for a in args { stack.push(a); }
            }
            _ => return false,
        }
    }
    true
}

#[inline(never)]
fn subst_const_expr(
    e: &mut Expr,
    env: &mut HashMap<String, Expr>,
    fn_param_modes: &HashMap<String, Vec<bool>>,
    stats: &mut OptStats,
    dirty_vars: &mut Vec<String>,
) -> bool {
    match e {
        Expr::VarRef { name, line } => {
            if let Some(cval) = env.get(name) {
                let mut rep = cval.clone();
                match &mut rep {
                    Expr::Int { line: l, .. } | Expr::Float { line: l, .. } | Expr::Bool { line: l, .. } => {
                        *l = *line;
                    }
                    _ => {}
                }
                *e = rep;
                stats.folded_exprs += 1;
                return true;
            }
            false
        }
        Expr::BinOp { left, right, .. } => {
            let c1 = subst_const_expr(left, env, fn_param_modes, stats, dirty_vars);
            let c2 = subst_const_expr(right, env, fn_param_modes, stats, dirty_vars);
            c1 || c2
        }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            subst_const_expr(operand, env, fn_param_modes, stats, dirty_vars)
        }
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
            let mut ch = false;
            for el in elements {
                ch |= subst_const_expr(el, env, fn_param_modes, stats, dirty_vars);
            }
            ch
        }
        Expr::MatLit { rows, cols, fill, .. } => {
            let mut ch = subst_const_expr(rows, env, fn_param_modes, stats, dirty_vars);
            ch |= subst_const_expr(cols, env, fn_param_modes, stats, dirty_vars);
            if let Some(f) = fill {
                ch |= subst_const_expr(f, env, fn_param_modes, stats, dirty_vars);
            }
            ch
        }
        Expr::Index { target, index, index2, .. } => {
            let mut ch = subst_const_expr(target, env, fn_param_modes, stats, dirty_vars);
            ch |= subst_const_expr(index, env, fn_param_modes, stats, dirty_vars);
            if let Some(i2) = index2 {
                ch |= subst_const_expr(i2, env, fn_param_modes, stats, dirty_vars);
            }
            ch
        }
        Expr::Slice { target, start, end, .. } => {
            let mut ch = subst_const_expr(target, env, fn_param_modes, stats, dirty_vars);
            ch |= subst_const_expr(start, env, fn_param_modes, stats, dirty_vars);
            ch |= subst_const_expr(end, env, fn_param_modes, stats, dirty_vars);
            ch
        }
        Expr::Call { name, args, .. } => {
            let mut ch = false;
            if is_pure_builtin_fn(name) {
                for a in args {
                    ch |= subst_const_expr(a, env, fn_param_modes, stats, dirty_vars);
                }
            } else if let Some(modes) = fn_param_modes.get(name.as_str()) {
                for (i, a) in args.iter_mut().enumerate() {
                    if modes.get(i).copied().unwrap_or(false) {
                        ch |= subst_const_expr(a, env, fn_param_modes, stats, dirty_vars);
                    } else if let Expr::VarRef { name: vn, .. } = a {
                        env.remove(vn.as_str());
                        dirty_vars.push(vn.clone());
                    } else {
                        ch |= subst_const_expr(a, env, fn_param_modes, stats, dirty_vars);
                    }
                }
            } else {
                for a in args {
                    if let Expr::VarRef { name: vn, .. } = a {
                        env.remove(vn.as_str());
                        dirty_vars.push(vn.clone());
                    } else {
                        ch |= subst_const_expr(a, env, fn_param_modes, stats, dirty_vars);
                    }
                }
            }
            ch
        }
        Expr::MethodCall { target, args, .. } => {
            let mut ch = false;
            for a in args {
                if let Expr::VarRef { name: vn, .. } = a {
                    env.remove(vn.as_str());
                    dirty_vars.push(vn.clone());
                } else {
                    ch |= subst_const_expr(a, env, fn_param_modes, stats, dirty_vars);
                }
            }
            env.remove(target.as_str());
            dirty_vars.push(target.clone());
            ch
        }
        _ => false,
    }
}

#[inline(never)]
pub(crate) fn const_copy_prop_stmts(
    root: &mut Vec<Stmt>,
    fn_param_modes: &HashMap<String, Vec<bool>>,
    stats: &mut OptStats,
) -> bool {
    let mut changed = false;
    let mut work: Vec<&mut Vec<Stmt>> = vec![root];
    let mut dirty = Vec::new();
    while let Some(block) = work.pop() {
        let mut env: HashMap<String, Expr> = HashMap::new();
        for st in block.iter_mut() {
            dirty.clear();
            match st {
                Stmt::VarAssign {
                    name,
                    value,
                    op,
                    capacity,
                    cap2,
                    in_cache,
                    in_shared,
                    stack_name,
                    explicit_type,
                    ..
                } => {
                    changed |= subst_const_expr(value, &mut env, fn_param_modes, stats, &mut dirty);
                    for dv in &dirty { env.remove(dv); }
                    if op == "="
                        && capacity.is_none()
                        && cap2.is_none()
                        && !*in_cache
                        && !*in_shared
                        && stack_name.is_none()
                        && explicit_type.is_none()
                        && matches!(value, Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. })
                    {
                        env.insert(name.clone(), value.clone());
                    } else {
                        env.remove(name.as_str());
                    }
                }
                Stmt::IndexAssign { target, index, index2, value, .. } => {
                    changed |= subst_const_expr(index, &mut env, fn_param_modes, stats, &mut dirty);
                    if let Some(i2) = index2 {
                        changed |= subst_const_expr(i2, &mut env, fn_param_modes, stats, &mut dirty);
                    }
                    changed |= subst_const_expr(value, &mut env, fn_param_modes, stats, &mut dirty);
                    for dv in &dirty { env.remove(dv); }
                    env.remove(target.as_str());
                }
                Stmt::Clear { targets, .. } => {
                    for t in targets {
                        match t {
                            ClearTarget::Var { name, .. } => { env.remove(name.as_str()); }
                            ClearTarget::ListSlice { name, start, end, .. } => {
                                changed |= subst_const_expr(start, &mut env, fn_param_modes, stats, &mut dirty);
                                changed |= subst_const_expr(end, &mut env, fn_param_modes, stats, &mut dirty);
                                env.remove(name.as_str());
                            }
                            ClearTarget::ListMethod { name, arg, .. } => {
                                changed |= subst_const_expr(arg, &mut env, fn_param_modes, stats, &mut dirty);
                                env.remove(name.as_str());
                            }
                            _ => {}
                        }
                    }
                    for dv in &dirty { env.remove(dv); }
                }
                Stmt::Return { value, .. } => {
                    if let Some(v) = value {
                        changed |= subst_const_expr(v, &mut env, fn_param_modes, stats, &mut dirty);
                    }
                    env.clear();
                }
                Stmt::Yield { value, .. } | Stmt::ExprStmt { expr: value, .. } => {
                    changed |= subst_const_expr(value, &mut env, fn_param_modes, stats, &mut dirty);
                    for dv in &dirty { env.remove(dv); }
                }
                Stmt::If { cond, then_body, else_body, .. } => {
                    changed |= subst_const_expr(cond, &mut env, fn_param_modes, stats, &mut dirty);
                    env.clear();
                    work.push(then_body);
                    work.push(else_body);
                }
                Stmt::Switch { expr, cases, default_body, .. } => {
                    changed |= subst_const_expr(expr, &mut env, fn_param_modes, stats, &mut dirty);
                    env.clear();
                    for c in cases { work.push(&mut c.body); }
                    work.push(default_body);
                }
                Stmt::For { start, end, step, body, .. } => {
                    changed |= subst_const_expr(start, &mut env, fn_param_modes, stats, &mut dirty);
                    changed |= subst_const_expr(end, &mut env, fn_param_modes, stats, &mut dirty);
                    if let Some(s) = step {
                        changed |= subst_const_expr(s, &mut env, fn_param_modes, stats, &mut dirty);
                    }
                    env.clear();
                    work.push(body);
                }
                Stmt::While { body, .. } => {
                    env.clear();
                    work.push(body);
                }
                Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => {
                    env.clear();
                    work.push(body);
                }
                _ => env.clear(),
            }
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// HyperSAT Boolean Path-Guard Pruning for Contradictory Nested Branches
// ---------------------------------------------------------------------------

fn expr_canon_key(e: &Expr) -> String {
    match e {
        Expr::Int { val, .. } => format!("i({})", val),
        Expr::Float { val, .. } => format!("f({:x})", val.to_bits()),
        Expr::Bool { val, .. } => format!("b({})", val),
        Expr::Str { val, .. } => format!("s({:?})", val),
        Expr::VarRef { name, .. } => format!("v({})", name),
        Expr::UnaryOp { op, operand, .. } => format!("u({},{})", op, expr_canon_key(operand)),
        Expr::BinOp { op, left, right, .. } => format!("o({},{},{})", op, expr_canon_key(left), expr_canon_key(right)),
        Expr::Index { target, index, index2, .. } => format!(
            "idx({},{},{})",
            expr_canon_key(target),
            expr_canon_key(index),
            index2.as_ref().map(|x| expr_canon_key(x)).unwrap_or_default()
        ),
        Expr::FieldAccess { target, field, .. } => format!("fa({},{})", expr_canon_key(target), field),
        other => format!("raw({:?})", other),
    }
}

fn is_proven_int_var(name: &str) -> bool {
    name.starts_with("i_") || name.starts_with("u_")
}

fn expr_atom_key(e: &Expr) -> Option<(String, bool, Option<String>)> {
    match e {
        Expr::VarRef { name, .. } => Some((format!("v:{}", name), false, Some(name.clone()))),
        Expr::UnaryOp { op, operand, .. } if op == "!" => {
            let (k, pol, dep) = expr_atom_key(operand)?;
            Some((k, !pol, dep))
        }
        Expr::BinOp { op, left, right, .. } if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") => {
            let mut vars = HashSet::new();
            collect_vars_in_expr_opt(left, &mut vars);
            collect_vars_in_expr_opt(right, &mut vars);
            if vars.len() != 1 || expr_has_call_opt(e) {
                return None;
            }
            let dep = vars.into_iter().next()?;
            let is_int = is_proven_int_var(&dep);
            let (norm_op, neg) = if is_int {
                match op.as_str() {
                    "!=" => ("==", true),
                    ">=" => ("<", true),
                    ">" => ("<=", true),
                    _ => (op.as_str(), false),
                }
            } else {
                // Float comparisons are NOT negatable under NaN.
                (op.as_str(), false)
            };
            let key = format!("cmp:{}:{}:({})", norm_op, expr_canon_key(left), expr_canon_key(right));
            Some((key, neg, Some(dep)))
        }
        _ => None,
    }
}

fn expr_has_call_opt(e: &Expr) -> bool {
    match e {
        Expr::Call { .. } | Expr::MethodCall { .. } | Expr::RegionExpr { .. } => true,
        Expr::BinOp { left, right, .. } => expr_has_call_opt(left) || expr_has_call_opt(right),
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            expr_has_call_opt(operand)
        }
        Expr::Index { target, index, index2, .. } => {
            expr_has_call_opt(target)
                || expr_has_call_opt(index)
                || index2.as_ref().is_some_and(|i2| expr_has_call_opt(i2))
        }
        Expr::Slice { target, start, end, .. } => {
            expr_has_call_opt(target) || expr_has_call_opt(start) || expr_has_call_opt(end)
        }
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
            elements.iter().any(expr_has_call_opt)
        }
        Expr::MatLit { rows, cols, fill, .. } => {
            expr_has_call_opt(rows)
                || expr_has_call_opt(cols)
                || fill.as_ref().is_some_and(|f| expr_has_call_opt(f))
        }
        _ => false,
    }
}

fn cond_touches_tracked(e: &Expr, tracked: &HashMap<i32, HashSet<String>>) -> bool {
    let any_has = |n: &str| tracked.values().any(|s| s.contains(n));
    match e {
        Expr::VarRef { name, .. } => any_has(name),
        Expr::BinOp { op, left, right, .. } => {
            matches!(op.as_str(), "&&" | "||")
                || cond_touches_tracked(left, tracked)
                || cond_touches_tracked(right, tracked)
        }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            cond_touches_tracked(operand, tracked)
        }
        Expr::MethodCall { target, args, .. } => {
            any_has(target) || args.iter().any(|a| cond_touches_tracked(a, tracked))
        }
        Expr::Index { target, index, index2, .. } => {
            cond_touches_tracked(target, tracked)
                || cond_touches_tracked(index, tracked)
                || index2.as_ref().is_some_and(|i2| cond_touches_tracked(i2, tracked))
        }
        _ => false,
    }
}

fn collect_vars_in_expr_opt(e: &Expr, out: &mut HashSet<String>) {
    match e {
        Expr::VarRef { name, .. } => { out.insert(name.clone()); }
        Expr::BinOp { left, right, .. } => {
            collect_vars_in_expr_opt(left, out);
            collect_vars_in_expr_opt(right, out);
        }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            collect_vars_in_expr_opt(operand, out);
        }
        Expr::Index { target, index, index2, .. } => {
            collect_vars_in_expr_opt(target, out);
            collect_vars_in_expr_opt(index, out);
            if let Some(i2) = index2 { collect_vars_in_expr_opt(i2, out); }
        }
        Expr::Slice { target, start, end, .. } => {
            collect_vars_in_expr_opt(target, out);
            collect_vars_in_expr_opt(start, out);
            collect_vars_in_expr_opt(end, out);
        }
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
            for el in elements { collect_vars_in_expr_opt(el, out); }
        }
        Expr::MatLit { rows, cols, fill, .. } => {
            collect_vars_in_expr_opt(rows, out);
            collect_vars_in_expr_opt(cols, out);
            if let Some(f) = fill { collect_vars_in_expr_opt(f, out); }
        }
        _ => {}
    }
}

fn encode_cond_cnf(
    e: &Expr,
    pol: bool,
    atom_ids: &mut HashMap<String, i32>,
    atom_deps: &mut HashMap<i32, HashSet<String>>,
    clauses: &mut Vec<Vec<i32>>,
) -> Option<i32> {
    if let Some((key, base_neg, dep)) = expr_atom_key(e) {
        if let Some(&existing) = atom_ids.get(&key) {
            return Some(if pol ^ base_neg { existing } else { -existing });
        }
        let next_id = (atom_ids.len() + 1) as i32;
        if next_id > 48 {
            return None;
        }
        atom_ids.insert(key, next_id);
        if let Some(d) = dep {
            atom_deps.entry(next_id).or_default().insert(d);
        }
        return Some(if pol ^ base_neg { next_id } else { -next_id });
    }
    if let Expr::BinOp { op, left, right, .. } = e {
        if op == "&&" {
            let l = encode_cond_cnf(left, true, atom_ids, atom_deps, clauses)?;
            let r = encode_cond_cnf(right, true, atom_ids, atom_deps, clauses)?;
            let key = format!("__and_{}_{}", l, r);
            if let Some(&existing) = atom_ids.get(&key) {
                return Some(if pol { existing } else { -existing });
            }
            let out = (atom_ids.len() + 1) as i32;
            if out > 48 { return None; }
            atom_ids.insert(key, out);
            let mut deps = atom_deps.get(&l.abs()).cloned().unwrap_or_default();
            if let Some(rd) = atom_deps.get(&r.abs()) {
                deps.extend(rd.iter().cloned());
            }
            atom_deps.insert(out, deps);
            clauses.push(vec![-out, l]);
            clauses.push(vec![-out, r]);
            clauses.push(vec![out, -l, -r]);
            return Some(if pol { out } else { -out });
        }
        if op == "||" {
            let l = encode_cond_cnf(left, true, atom_ids, atom_deps, clauses)?;
            let r = encode_cond_cnf(right, true, atom_ids, atom_deps, clauses)?;
            let key = format!("__or_{}_{}", l, r);
            if let Some(&existing) = atom_ids.get(&key) {
                return Some(if pol { existing } else { -existing });
            }
            let out = (atom_ids.len() + 1) as i32;
            if out > 48 { return None; }
            atom_ids.insert(key, out);
            let mut deps = atom_deps.get(&l.abs()).cloned().unwrap_or_default();
            if let Some(rd) = atom_deps.get(&r.abs()) {
                deps.extend(rd.iter().cloned());
            }
            atom_deps.insert(out, deps);
            clauses.push(vec![-out, l, r]);
            clauses.push(vec![out, -l]);
            clauses.push(vec![out, -r]);
            return Some(if pol { out } else { -out });
        }
    }
    None
}

#[inline(never)]
fn parse_int_bound_cond(e: &Expr) -> Option<(&str, &str, i64)> {
    let Expr::BinOp { op, left, right, .. } = e else {
        return None;
    };
    match (left.as_ref(), right.as_ref()) {
        (Expr::VarRef { name, .. }, Expr::Int { val, .. })
            if matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=") =>
        {
            Some((name.as_str(), op.as_str(), *val))
        }
        (Expr::Int { val, .. }, Expr::VarRef { name, .. }) => {
            let flipped = match op.as_str() {
                "<" => ">",
                "<=" => ">=",
                ">" => "<",
                ">=" => "<=",
                "==" => "==",
                "!=" => "!=",
                _ => return None,
            };
            Some((name.as_str(), flipped, *val))
        }
        _ => None,
    }
}

#[inline(never)]
fn narrow_int_bounds(
    bounds: &HashMap<String, (i64, i64)>,
    cond: &Expr,
    pol: bool,
) -> Option<(String, (i64, i64), bool)> {
    let (var, op, c) = parse_int_bound_cond(cond)?;
    if !is_proven_int_var(var) {
        return None;
    }
    let eff = if pol {
        op
    } else {
        match op {
            "<" => ">=",
            "<=" => ">",
            ">" => "<=",
            ">=" => "<",
            "==" => "!=",
            "!=" => "==",
            _ => return None,
        }
    };
    let (mut lo, mut hi) = bounds.get(var).copied().unwrap_or((i64::MIN, i64::MAX));
    match eff {
        "<" => {
            let bound = c.checked_sub(1)?;
            hi = hi.min(bound);
        }
        "<=" => hi = hi.min(c),
        ">" => {
            let bound = c.checked_add(1)?;
            lo = lo.max(bound);
        }
        ">=" => lo = lo.max(c),
        "==" => {
            lo = lo.max(c);
            hi = hi.min(c);
        }
        "!=" => {
            if lo == hi && lo == c {
                return Some((var.to_string(), (c, c), false));
            }
            if lo == c {
                lo = c.checked_add(1)?;
            }
            if hi == c {
                hi = c.checked_sub(1)?;
            }
        }
        _ => return None,
    }
    Some((var.to_string(), (lo, hi), lo <= hi))
}

#[inline(never)]
fn parse_float_bound_cond(e: &Expr) -> Option<(&str, &str, f64)> {
    let Expr::BinOp { op, left, right, .. } = e else {
        return None;
    };
    match (left.as_ref(), right.as_ref()) {
        (Expr::VarRef { name, .. }, Expr::Float { val, .. })
            if val.is_finite() && matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=") =>
        {
            Some((name.as_str(), op.as_str(), *val))
        }
        (Expr::Float { val, .. }, Expr::VarRef { name, .. }) if val.is_finite() => {
            let flipped = match op.as_str() {
                "<" => ">",
                "<=" => ">=",
                ">" => "<",
                ">=" => "<=",
                "==" => "==",
                "!=" => "!=",
                _ => return None,
            };
            Some((name.as_str(), flipped, *val))
        }
        _ => None,
    }
}

#[inline(never)]
fn narrow_float_bounds(
    bounds: &HashMap<String, (f64, bool, f64, bool)>,
    cond: &Expr,
    pol: bool,
) -> Option<(String, (f64, bool, f64, bool), bool)> {
    let (var, op, c) = parse_float_bound_cond(cond)?;
    let eff = if pol {
        op
    } else {
        // Do not negate IEEE-754 float inequalities (NaN makes !(x < c) != (x >= c)).
        match op {
            "==" => "!=",
            "!=" => "==",
            _ => return None,
        }
    };
    let (mut lo, mut lo_inc, mut hi, mut hi_inc) = bounds
        .get(var)
        .copied()
        .unwrap_or((f64::NEG_INFINITY, true, f64::INFINITY, true));
    match eff {
        "<" => {
            if c < hi || (c == hi && hi_inc) {
                hi = c;
                hi_inc = false;
            }
        }
        "<=" => {
            if c < hi {
                hi = c;
                hi_inc = true;
            }
        }
        ">" => {
            if c > lo || (c == lo && lo_inc) {
                lo = c;
                lo_inc = false;
            }
        }
        ">=" => {
            if c > lo {
                lo = c;
                lo_inc = true;
            }
        }
        "==" => {
            if c > lo {
                lo = c;
                lo_inc = true;
            }
            if c < hi {
                hi = c;
                hi_inc = true;
            }
        }
        "!=" => {
            if lo == hi && lo == c && lo_inc && hi_inc {
                return Some((var.to_string(), (c, false, c, false), false));
            }
        }
        _ => return None,
    }
    let ok = lo < hi || (lo == hi && lo_inc && hi_inc);
    Some((var.to_string(), (lo, lo_inc, hi, hi_inc), ok))
}

#[inline(never)]
fn sat_check_branch_reachability(
    ac: &Expr,
    has_more_else: bool,
    path_clauses: &[Vec<i32>],
    var_bounds: &HashMap<String, (i64, i64)>,
    fbounds: &HashMap<String, (f64, bool, f64, bool)>,
    atom_ids: &mut HashMap<String, i32>,
    atom_deps: &mut HashMap<i32, HashSet<String>>,
) -> (bool, bool) {
    let mut then_reachable = true;
    let mut else_reachable = has_more_else;
    if let Some((_, _, ok_t)) = narrow_int_bounds(var_bounds, ac, true) {
        if !ok_t {
            then_reachable = false;
        }
    }
    if then_reachable {
        if let Some((_, _, ok_tf)) = narrow_float_bounds(fbounds, ac, true) {
            if !ok_tf {
                then_reachable = false;
            }
        }
    }
    if else_reachable {
        if let Some((_, _, ok_e)) = narrow_int_bounds(var_bounds, ac, false) {
            if !ok_e {
                else_reachable = false;
            }
        }
        if else_reachable {
            if let Some((_, _, ok_ef)) = narrow_float_bounds(fbounds, ac, false) {
                if !ok_ef {
                    else_reachable = false;
                }
            }
        }
    }
    if then_reachable && !path_clauses.is_empty() && !expr_has_call_opt(ac) && cond_touches_tracked(ac, atom_deps) {
        let mut c_probe = path_clauses.to_vec();
        let pre_ids = atom_ids.clone();
        let pre_deps = atom_deps.clone();
        if let Some(lit) = encode_cond_cnf(ac, true, atom_ids, atom_deps, &mut c_probe) {
            let nv = atom_ids.len();
            let enc: Vec<Vec<u32>> = c_probe
                .iter()
                .map(|cl| cl.iter().map(|&l| crate::hypersat::enc_lit(l)).collect())
                .collect();
            let act = vec![true; nv];
            let mut solver = crate::hypersat::CdclSolver::new(nv, &enc, &act);
            if solver.unsat {
                then_reachable = false;
                else_reachable = false;
            } else {
                if solver.solve_with_assumptions(&[lit], 256).verdict == "UNSAT" {
                    then_reachable = false;
                }
                if then_reachable && else_reachable
                    && solver.solve_with_assumptions(&[-lit], 256).verdict == "UNSAT"
                {
                    else_reachable = false;
                }
            }
        }
        *atom_ids = pre_ids;
        *atom_deps = pre_deps;
    }
    (then_reachable, else_reachable)
}

pub(crate) fn sat_prune_block(
    stmts: Vec<Stmt>,
    path_clauses: &mut Vec<Vec<i32>>,
    var_bounds: &mut HashMap<String, (i64, i64)>,
    fbounds: &mut HashMap<String, (f64, bool, f64, bool)>,
    atom_ids: &mut HashMap<String, i32>,
    atom_deps: &mut HashMap<i32, HashSet<String>>,
    stats: &mut OptStats,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for st in stmts {
        match st {
            Stmt::If { cond, then_body, else_body, line } => {
                // Flatten `else if` chains iteratively to avoid O(N) stack frames in debug builds.
                let mut arms = vec![(cond, then_body, line)];
                let mut tail_else = else_body;
                while tail_else.len() == 1 && matches!(tail_else[0], Stmt::If { .. }) {
                    if let Some(Stmt::If { cond: c2, then_body: tb2, else_body: eb2, line: l2 }) = tail_else.pop() {
                        arms.push((c2, tb2, l2));
                        tail_else = eb2;
                    }
                }
                let chain_saved_len = path_clauses.len();
                let chain_saved_bounds = var_bounds.clone();
                let chain_saved_fbounds = fbounds.clone();
                let arms_len = arms.len();
                let mut kept_arms: Vec<(Expr, Vec<Stmt>, usize)> = Vec::new();
                let mut final_else = Vec::new();
                let mut else_pruned_early = false;

                for (arm_i, (ac, atb, al)) in arms.into_iter().enumerate() {
                    let has_more_else = (arm_i + 1 < arms_len) || !tail_else.is_empty();
                    let (then_reachable, else_reachable) =
                        sat_check_branch_reachability(&ac, has_more_else, path_clauses, var_bounds, fbounds, atom_ids, atom_deps);

                    if !then_reachable {
                        stats.sat_pruned += 1;
                        stats.dce_stmts += 1;
                        if has_more_else {
                            if let Some((v, iv, true)) = narrow_int_bounds(var_bounds, &ac, false) {
                                var_bounds.insert(v, iv);
                            }
                            if let Some((v, fv, true)) = narrow_float_bounds(fbounds, &ac, false) {
                                fbounds.insert(v, fv);
                            }
                        }
                        continue;
                    }

                    let saved_t = path_clauses.len();
                    let saved_b_then = var_bounds.clone();
                    let saved_fb_then = fbounds.clone();
                    if let Some((v, iv, true)) = narrow_int_bounds(var_bounds, &ac, true) {
                        var_bounds.insert(v, iv);
                    }
                    if let Some((v, fv, true)) = narrow_float_bounds(fbounds, &ac, true) {
                        fbounds.insert(v, fv);
                    }
                    if let Some(lit) = encode_cond_cnf(&ac, true, atom_ids, atom_deps, path_clauses) {
                        path_clauses.push(vec![lit]);
                    }
                    let next_then = sat_prune_block(atb, path_clauses, var_bounds, fbounds, atom_ids, atom_deps, stats);
                    *var_bounds = saved_b_then;
                    *fbounds = saved_fb_then;
                    path_clauses.truncate(saved_t);

                    if !else_reachable {
                        if has_more_else {
                            stats.sat_pruned += 1;
                            stats.dce_stmts += 1;
                        }
                        kept_arms.push((ac, next_then, al));
                        else_pruned_early = true;
                        break;
                    }

                    if has_more_else {
                        if let Some((v, iv, true)) = narrow_int_bounds(var_bounds, &ac, false) {
                            var_bounds.insert(v, iv);
                        }
                        if let Some((v, fv, true)) = narrow_float_bounds(fbounds, &ac, false) {
                            fbounds.insert(v, fv);
                        }
                        if let Some(lit) = encode_cond_cnf(&ac, false, atom_ids, atom_deps, path_clauses) {
                            path_clauses.push(vec![lit]);
                        }
                    }
                    kept_arms.push((ac, next_then, al));
                }

                if !else_pruned_early && !tail_else.is_empty() {
                    final_else = sat_prune_block(tail_else, path_clauses, var_bounds, fbounds, atom_ids, atom_deps, stats);
                }
                *var_bounds = chain_saved_bounds;
                *fbounds = chain_saved_fbounds;
                path_clauses.truncate(chain_saved_len);

                if kept_arms.is_empty() {
                    if !final_else.is_empty() && (!path_clauses.is_empty() || !var_bounds.is_empty() || !fbounds.is_empty()) {
                        let mut mutated = HashSet::new();
                        collect_assigned_vars_in_stmts(&final_else, &mut mutated);
                        if !mutated.is_empty() {
                            for mv in &mutated {
                                var_bounds.remove(mv);
                                fbounds.remove(mv);
                            }
                            path_clauses.retain(|cl| {
                                cl.iter().all(|l| {
                                    atom_deps.get(&l.abs()).map(|ds| ds.is_disjoint(&mutated)).unwrap_or(false)
                                })
                            });
                        }
                    }
                    out.extend(final_else);
                } else if let Some((c, tb, ln)) = kept_arms.pop() {
                    let mut rebuilt = Stmt::If { cond: c, then_body: tb, else_body: final_else, line: ln };
                    while let Some((c2, tb2, ln2)) = kept_arms.pop() {
                        rebuilt = Stmt::If { cond: c2, then_body: tb2, else_body: vec![rebuilt], line: ln2 };
                    }
                    if !path_clauses.is_empty() || !var_bounds.is_empty() || !fbounds.is_empty() {
                        let mut mutated = HashSet::new();
                        collect_assigned_vars_in_stmts(std::slice::from_ref(&rebuilt), &mut mutated);
                        if !mutated.is_empty() {
                            for mv in &mutated {
                                var_bounds.remove(mv);
                                fbounds.remove(mv);
                            }
                            path_clauses.retain(|cl| {
                                cl.iter().all(|l| {
                                    atom_deps.get(&l.abs()).map(|ds| ds.is_disjoint(&mutated)).unwrap_or(false)
                                })
                            });
                        }
                    }
                    out.push(rebuilt);
                }
            }
            Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line } => {
                var_bounds.remove(&name);
                fbounds.remove(&name);
                if op == "=" {
                    match value {
                        Expr::Int { val, .. } => {
                            var_bounds.insert(name.clone(), (val, val));
                        }
                        Expr::Float { val, .. } if val.is_finite() => {
                            fbounds.insert(name.clone(), (val, true, val, true));
                        }
                        _ => {}
                    }
                }
                if !path_clauses.is_empty() {
                    path_clauses.retain(|cl| {
                        cl.iter().all(|l| atom_deps.get(&l.abs()).map(|ds| !ds.contains(&name)).unwrap_or(false))
                    });
                }
                out.push(Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line });
            }
            Stmt::For { var, start, end, step, body, line } => {
                path_clauses.clear();
                var_bounds.clear();
                fbounds.clear();
                out.push(Stmt::For { var, start, end, step, body, line });
            }
            Stmt::While { cond, bound, body, line } => {
                path_clauses.clear();
                var_bounds.clear();
                fbounds.clear();
                out.push(Stmt::While { cond, bound, body, line });
            }
            other => {
                if !path_clauses.is_empty() || !var_bounds.is_empty() || !fbounds.is_empty() {
                    let mut muts = HashSet::new();
                    collect_assigned_vars_in_stmts(std::slice::from_ref(&other), &mut muts);
                    if !muts.is_empty() {
                        for mv in &muts {
                            var_bounds.remove(mv);
                            fbounds.remove(mv);
                        }
                        path_clauses.retain(|cl| {
                            cl.iter().all(|l| {
                                atom_deps.get(&l.abs()).map(|ds| ds.is_disjoint(&muts)).unwrap_or(false)
                            })
                        });
                    }
                }
                out.push(other);
            }
        }
    }
    out
}

fn collect_assigned_vars_in_stmts(stmts: &[Stmt], out: &mut HashSet<String>) {
    let mut work: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = work.pop() {
        for st in slice {
            match st {
                Stmt::VarAssign { name, .. } => { out.insert(name.clone()); }
                Stmt::IndexAssign { target, .. } => { out.insert(target.clone()); }
                Stmt::If { then_body, else_body, .. } => {
                    work.push(else_body);
                    work.push(then_body);
                }
                Stmt::For { var, body, .. } => {
                    out.insert(var.clone());
                    work.push(body);
                }
                Stmt::While { body, .. } | Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => {
                    work.push(body);
                }
                Stmt::Switch { cases, default_body, .. } => {
                    work.push(default_body);
                    for cs in cases { work.push(&cs.body); }
                }
                Stmt::Clear { targets, .. } => {
                    for t in targets {
                        match t {
                            ClearTarget::Var { name, .. }
                            | ClearTarget::ListSlice { name, .. }
                            | ClearTarget::ListMethod { name, .. } => { out.insert(name.clone()); }
                            _ => {}
                        }
                    }
                }
                Stmt::ParBlock { tasks, .. } => {
                    for t in tasks {
                        for a in &t.args {
                            if let Expr::VarRef { name, .. } = &a.expr { out.insert(name.clone()); }
                        }
                    }
                }
                Stmt::Spawn { call, .. } => {
                    for a in &call.args {
                        if let Expr::VarRef { name, .. } = &a.expr { out.insert(name.clone()); }
                    }
                }
                Stmt::ExprStmt { expr: Expr::Call { args, .. }, .. } => {
                    for a in args {
                        if let Expr::VarRef { name, .. } = a { out.insert(name.clone()); }
                    }
                }
                Stmt::ExprStmt { expr: Expr::MethodCall { target, args, .. }, .. } => {
                    out.insert(target.clone());
                    for a in args {
                        if let Expr::VarRef { name, .. } = a { out.insert(name.clone()); }
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tseitin_polarity_complete_incremental_sat_prunes_dead_branches() {
        let a = Expr::VarRef { name: "a".into(), line: 1 };
        let b = Expr::VarRef { name: "b".into(), line: 1 };
        let cond_and = Expr::BinOp {
            op: "&&".into(),
            left: Box::new(a.clone()),
            right: Box::new(b.clone()),
            line: 1,
        };
        let cond_or = Expr::BinOp {
            op: "||".into(),
            left: Box::new(a),
            right: Box::new(b),
            line: 1,
        };
        let mut ids = HashMap::new();
        let mut deps = HashMap::new();
        let mut cls = Vec::new();
        let lit_a = encode_cond_cnf(&Expr::VarRef { name: "a".into(), line: 1 }, true, &mut ids, &mut deps, &mut cls)
            .expect("a");
        cls.push(vec![-lit_a]); // path guard: !a
        let (t1, e1) = sat_check_branch_reachability(&cond_and, true, &cls, &HashMap::new(), &HashMap::new(), &mut ids, &mut deps);
        assert!(!t1 && e1, "expected a&&b dead under !a, got ({},{})", t1, e1);

        let lit_b = encode_cond_cnf(&Expr::VarRef { name: "b".into(), line: 1 }, true, &mut ids, &mut deps, &mut cls)
            .expect("b");
        cls.push(vec![-lit_b]); // path guard: !a && !b
        let (t2, e2) = sat_check_branch_reachability(&cond_or, true, &cls, &HashMap::new(), &HashMap::new(), &mut ids, &mut deps);
        assert!(!t2 && e2, "expected a||b dead under !a&&!b, got ({},{})", t2, e2);
    }

    #[test]
    fn tseitin_atom_deps_and_float_narrow_bounds_regressions() {
        let a = Expr::VarRef { name: "a".into(), line: 1 };
        let b = Expr::VarRef { name: "b".into(), line: 1 };
        let cond_and = Expr::BinOp {
            op: "&&".into(),
            left: Box::new(a),
            right: Box::new(b),
            line: 1,
        };
        let mut ids = HashMap::new();
        let mut deps = HashMap::new();
        let mut cls = Vec::new();
        let out_lit = encode_cond_cnf(&cond_and, true, &mut ids, &mut deps, &mut cls).expect("and");
        let out_deps = deps.get(&out_lit.abs()).expect("tseitin deps");
        assert!(out_deps.contains("a") && out_deps.contains("b"), "deps={:?}", out_deps);

        let f_gt = Expr::BinOp {
            op: ">".into(),
            left: Box::new(Expr::VarRef { name: "f_x".into(), line: 1 }),
            right: Box::new(Expr::Int { val: 5, line: 1 }),
            line: 1,
        };
        assert!(narrow_int_bounds(&HashMap::new(), &f_gt, true).is_none(), "float var must not narrow int bounds");
    }
}

