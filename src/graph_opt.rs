//! D2C-1 Graph Analysis & Optimization Assessment for stackC Programs.
//! Models each function's Live-Variable Interference Graph and the Program Call Graph
//! using Defective (d0, d1) 2-Coloring with Single-Color Unit Deduction.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::*;
use crate::sae::graph_d2c_rt::{from_adj_edges, solve_graph, GraphEvalResult};

#[derive(Clone, Debug)]
pub struct FnGraphMetrics {
    pub name: String,
    pub var_nodes: usize,
    pub interf_edges: usize,
    pub max_deg: usize,
    pub d2c_11_ok: bool,
    pub d2c_10_ok: bool,
    pub bipartite_00: bool,
    pub mono_pairs: usize,
    pub deductions: usize,
    pub waves: usize,
    pub quotient_nodes: usize,
}

#[derive(Clone, Debug)]
pub struct ProgramGraphReport {
    pub funcs: usize,
    pub call_nodes: usize,
    pub call_edges: usize,
    pub call_d2c_11_ok: bool,
    pub call_mono_edges: usize,
    pub call_waves: usize,
    pub call_deductions: usize,
    pub d2c_11_ok_funcs: usize,
    pub d2c_10_ok_funcs: usize,
    pub bipartite_00_funcs: usize,
    pub total_var_nodes: usize,
    pub total_interf_edges: usize,
    pub total_mono_pairs: usize,
    pub total_deductions: usize,
    pub max_interf_deg: usize,
    pub bank_eff: f64,
    pub hotspot_fn: String,
    pub hotspot_vars: usize,
    pub hotspot_edges: usize,
    pub fn_metrics: Vec<FnGraphMetrics>,
}

pub(crate) trait CallSet {
    fn insert_call(&mut self, name: String);
}

impl CallSet for BTreeSet<String> {
    #[inline]
    fn insert_call(&mut self, name: String) {
        self.insert(name);
    }
}

impl CallSet for HashSet<String> {
    #[inline]
    fn insert_call(&mut self, name: String) {
        self.insert(name);
    }
}

pub(crate) fn collect_calls_in_expr<S: CallSet>(e: &Expr, out: &mut S) {
    match e {
        Expr::Call { name, args, .. } => {
            out.insert_call(name.clone());
            for a in args { collect_calls_in_expr(a, out); }
        }
        Expr::BinOp { left, right, .. } => {
            collect_calls_in_expr(left, out);
            collect_calls_in_expr(right, out);
        }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            collect_calls_in_expr(operand, out);
        }
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
            for el in elements { collect_calls_in_expr(el, out); }
        }
        Expr::MatLit { rows, cols, fill, .. } => {
            collect_calls_in_expr(rows, out);
            collect_calls_in_expr(cols, out);
            if let Some(f) = fill { collect_calls_in_expr(f, out); }
        }
        Expr::Index { target, index, index2, .. } => {
            collect_calls_in_expr(target, out);
            collect_calls_in_expr(index, out);
            if let Some(i2) = index2 { collect_calls_in_expr(i2, out); }
        }
        Expr::Slice { target, start, end, .. } => {
            collect_calls_in_expr(target, out);
            collect_calls_in_expr(start, out);
            collect_calls_in_expr(end, out);
        }
        Expr::MethodCall { args, .. } => {
            for a in args { collect_calls_in_expr(a, out); }
        }
        Expr::RegionExpr { body, .. } => collect_calls_in_stmts(body, out),
        _ => {}
    }
}

pub(crate) fn collect_calls_in_stmts<S: CallSet>(stmts: &[Stmt], out: &mut S) {
    for st in stmts {
        match st {
            Stmt::VarAssign { value, .. } => collect_calls_in_expr(value, out),
            Stmt::IndexAssign { index, index2, value, .. } => {
                collect_calls_in_expr(index, out);
                if let Some(i2) = index2 { collect_calls_in_expr(i2, out); }
                collect_calls_in_expr(value, out);
            }
            Stmt::Clear { targets, .. } => {
                for t in targets {
                    match t {
                        ClearTarget::ListSlice { start, end, .. } => {
                            collect_calls_in_expr(start, out);
                            collect_calls_in_expr(end, out);
                        }
                        ClearTarget::ListMethod { arg, .. } => collect_calls_in_expr(arg, out),
                        _ => {}
                    }
                }
            }
            Stmt::Cache { target, dst, .. } => {
                collect_calls_in_expr(target, out);
                if let Some(d) = dst { collect_calls_in_expr(d, out); }
            }
            Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => collect_calls_in_stmts(body, out),
            Stmt::ParBlock { tasks, .. } => {
                for t in tasks {
                    out.insert_call(t.callee.clone());
                    for a in &t.args { collect_calls_in_expr(&a.expr, out); }
                }
            }
            Stmt::Spawn { call, .. } => {
                out.insert_call(call.callee.clone());
                for a in &call.args { collect_calls_in_expr(&a.expr, out); }
            }
            Stmt::Dispatch { kernel, width, height, args, .. } => {
                out.insert_call(kernel.clone());
                collect_calls_in_expr(width, out);
                collect_calls_in_expr(height, out);
                for a in args { collect_calls_in_expr(&a.expr, out); }
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                collect_calls_in_expr(cond, out);
                collect_calls_in_stmts(then_body, out);
                let mut cur_else = else_body;
                while cur_else.len() == 1 {
                    if let Stmt::If { cond: c2, then_body: tb2, else_body: eb2, .. } = &cur_else[0] {
                        collect_calls_in_expr(c2, out);
                        collect_calls_in_stmts(tb2, out);
                        cur_else = eb2;
                        continue;
                    }
                    break;
                }
                collect_calls_in_stmts(cur_else, out);
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                collect_calls_in_expr(expr, out);
                for cs in cases { collect_calls_in_stmts(&cs.body, out); }
                collect_calls_in_stmts(default_body, out);
            }
            Stmt::For { start, end, step, body, .. } => {
                collect_calls_in_expr(start, out);
                collect_calls_in_expr(end, out);
                if let Some(s) = step { collect_calls_in_expr(s, out); }
                collect_calls_in_stmts(body, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_calls_in_expr(cond, out);
                collect_calls_in_stmts(body, out);
            }
            Stmt::Return { value, .. } => if let Some(v) = value { collect_calls_in_expr(v, out); },
            Stmt::Yield { value, .. } | Stmt::ExprStmt { expr: value, .. } => collect_calls_in_expr(value, out),
            _ => {}
        }
    }
}

fn touch_var_str(spans: &mut HashMap<String, (usize, usize)>, name: &str, lo: usize, hi: usize) {
    if let Some(s) = spans.get_mut(name) {
        if lo < s.0 { s.0 = lo; }
        if hi > s.1 { s.1 = hi; }
    } else {
        spans.insert(name.to_string(), (lo, hi));
    }
}

fn touch_expr_vars(e: &Expr, pos: usize, spans: &mut HashMap<String, (usize, usize)>) {
    match e {
        Expr::VarRef { name, .. } => touch_var_str(spans, name, pos, pos),
        Expr::BinOp { left, right, .. } => {
            touch_expr_vars(left, pos, spans);
            touch_expr_vars(right, pos, spans);
        }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            touch_expr_vars(operand, pos, spans);
        }
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
            for el in elements { touch_expr_vars(el, pos, spans); }
        }
        Expr::MatLit { rows, cols, fill, .. } => {
            touch_expr_vars(rows, pos, spans);
            touch_expr_vars(cols, pos, spans);
            if let Some(f) = fill { touch_expr_vars(f, pos, spans); }
        }
        Expr::Index { target, index, index2, .. } => {
            touch_expr_vars(target, pos, spans);
            touch_expr_vars(index, pos, spans);
            if let Some(i2) = index2 { touch_expr_vars(i2, pos, spans); }
        }
        Expr::Slice { target, start, end, .. } => {
            touch_expr_vars(target, pos, spans);
            touch_expr_vars(start, pos, spans);
            touch_expr_vars(end, pos, spans);
        }
        Expr::Call { args, .. } => {
            for a in args { touch_expr_vars(a, pos, spans); }
        }
        Expr::MethodCall { target, args, .. } => {
            touch_var_str(spans, target, pos, pos);
            for a in args { touch_expr_vars(a, pos, spans); }
        }
        Expr::RegionExpr { body, .. } => {
            let mut p = pos;
            record_stmt_spans(body, &mut p, spans);
        }
        _ => {}
    }
}

fn record_stmt_spans(stmts: &[Stmt], pos: &mut usize, spans: &mut HashMap<String, (usize, usize)>) {
    for st in stmts {
        let p = *pos;
        *pos += 1;
        match st {
            Stmt::VarAssign { name, value, .. } => {
                touch_expr_vars(value, p, spans);
                touch_var_str(spans, name, p, p);
            }
            Stmt::IndexAssign { target, index, index2, value, .. } => {
                touch_var_str(spans, target, p, p);
                touch_expr_vars(index, p, spans);
                if let Some(i2) = index2 { touch_expr_vars(i2, p, spans); }
                touch_expr_vars(value, p, spans);
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                touch_expr_vars(cond, p, spans);
                record_stmt_spans(then_body, pos, spans);
                let mut cur_else = else_body;
                while cur_else.len() == 1 {
                    if let Stmt::If { cond: c2, then_body: tb2, else_body: eb2, .. } = &cur_else[0] {
                        let p2 = *pos;
                        *pos += 1;
                        touch_expr_vars(c2, p2, spans);
                        record_stmt_spans(tb2, pos, spans);
                        cur_else = eb2;
                        continue;
                    }
                    break;
                }
                record_stmt_spans(cur_else, pos, spans);
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                touch_expr_vars(expr, p, spans);
                for cs in cases { record_stmt_spans(&cs.body, pos, spans); }
                record_stmt_spans(default_body, pos, spans);
            }
            Stmt::For { var, start, end, step, body, .. } => {
                touch_expr_vars(start, p, spans);
                touch_expr_vars(end, p, spans);
                if let Some(s) = step { touch_expr_vars(s, p, spans); }
                let loop_start = p;
                let mut inner_spans = HashMap::new();
                touch_var_str(&mut inner_spans, var, loop_start, loop_start);
                record_stmt_spans(body, pos, &mut inner_spans);
                let loop_end = (*pos).saturating_sub(1).max(loop_start);
                for (vn, (s0, s1)) in inner_spans {
                    let lo = s0.min(loop_start);
                    let hi = if spans.contains_key(&vn) { loop_end } else { s1 };
                    touch_var_str(spans, &vn, lo, hi);
                }
            }
            Stmt::While { cond, body, .. } => {
                let loop_start = p;
                let mut inner_spans = HashMap::new();
                touch_expr_vars(cond, loop_start, &mut inner_spans);
                record_stmt_spans(body, pos, &mut inner_spans);
                let loop_end = (*pos).saturating_sub(1).max(loop_start);
                for (vn, (s0, s1)) in inner_spans {
                    let lo = s0.min(loop_start);
                    let hi = if spans.contains_key(&vn) { loop_end } else { s1 };
                    touch_var_str(spans, &vn, lo, hi);
                }
            }
            Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => record_stmt_spans(body, pos, spans),
            Stmt::ParBlock { tasks, .. } => {
                for t in tasks {
                    for a in &t.args { touch_expr_vars(&a.expr, p, spans); }
                }
            }
            Stmt::Spawn { call, .. } => {
                for a in &call.args { touch_expr_vars(&a.expr, p, spans); }
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    touch_expr_vars(v, p, spans);
                }
            }
            Stmt::Yield { value, .. } | Stmt::ExprStmt { expr: value, .. } => {
                touch_expr_vars(value, p, spans);
            }
            _ => {}
        }
    }
}

fn build_fn_interference_edges(f: &FnDecl) -> (usize, Vec<(usize, usize)>, usize) {
    let mut spans: HashMap<String, (usize, usize)> = HashMap::new();
    for pm in &f.params {
        touch_var_str(&mut spans, &pm.name, 0, 0);
    }
    let mut pos = 1usize;
    record_stmt_spans(&f.body, &mut pos, &mut spans);

    // Sweep-line by interval start a0: cuts O(n^2) to O(n log n + E)
    let mut vars: Vec<(String, usize, usize)> = spans.into_iter().map(|(k, (a, b))| (k, a, b)).collect();
    vars.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)).then_with(|| a.0.cmp(&b.0)));
    let n = vars.len();
    let mut edges = Vec::new();
    for i in 0..n {
        let a1 = vars[i].2;
        for j in (i + 1)..n {
            if vars[j].1 >= a1 {
                break;
            }
            edges.push((i, j));
        }
    }

    // Exact interval-graph clique number omega(G) in O(n log n)
    let mut max_clique = if n > 0 { 1 } else { 0 };
    if !edges.is_empty() {
        // Code: 0 = end (-1), 1 = point check, 2 = start (+1) at each integer coordinate
        let mut events: Vec<(usize, u8)> = Vec::with_capacity(n * 2);
        for &(_, a0, a1) in &vars {
            if a0 < a1 {
                events.push((a0, 2));
                events.push((a1, 0));
            } else {
                events.push((a0, 1));
            }
        }
        events.sort_unstable();
        let mut cur = 0i32;
        for (_, kind) in events {
            match kind {
                0 => cur -= 1,
                1 => max_clique = max_clique.max((cur + 1) as usize),
                _ => {
                    cur += 1;
                    max_clique = max_clique.max(cur as usize);
                }
            }
        }
    }

    (n, edges, max_clique)
}

fn solve_fn_interference(f: &FnDecl) -> FnGraphMetrics {
    let (n, edges, max_clique) = build_fn_interference_edges(f);
    let mut g = from_adj_edges(n, &edges, 1, 1, &[], &[]);
    let r11: GraphEvalResult = solve_graph(&g);

    // Interval graphs are chordal/perfect: (0,0) bipartite iff omega(G) <= 2.
    let bipartite_00 = max_clique <= 2;
    let d2c_10_ok = if max_clique <= 2 {
        true
    } else if max_clique >= 4 || !r11.ok {
        false
    } else {
        g.d1 = 0;
        g.cap1.fill(0);
        crate::sae::graph_d2c_rt::solve_graph_ok_only(&g)
    };

    FnGraphMetrics {
        name: f.name.clone(),
        var_nodes: n,
        interf_edges: edges.len(),
        max_deg: r11.max_deg,
        d2c_11_ok: r11.ok,
        d2c_10_ok,
        bipartite_00,
        mono_pairs: r11.mono_edges,
        deductions: r11.deductions,
        waves: r11.waves.len(),
        quotient_nodes: r11.quotient_nodes,
    }
}

pub fn analyze_program_graphs(program: &Program) -> ProgramGraphReport {
    let mut fn_idx = HashMap::new();
    for (idx, f) in program.functions.iter().enumerate() {
        fn_idx.insert(f.name.clone(), idx);
    }
    let mut call_edges = Vec::new();
    for (u, f) in program.functions.iter().enumerate() {
        let mut callees = BTreeSet::new();
        collect_calls_in_stmts(&f.body, &mut callees);
        for c in callees {
            if let Some(&v) = fn_idx.get(&c) {
                if u != v { call_edges.push((u, v)); }
            }
        }
    }
    let cg = from_adj_edges(program.functions.len(), &call_edges, 1, 1, &[], &[]);
    let cres = solve_graph(&cg);

    let mut fn_metrics = Vec::with_capacity(program.functions.len());
    let mut d2c_11_ok_funcs = 0usize;
    let mut d2c_10_ok_funcs = 0usize;
    let mut bipartite_00_funcs = 0usize;
    let mut total_var_nodes = 0usize;
    let mut total_interf_edges = 0usize;
    let mut total_mono_pairs = 0usize;
    let mut total_deductions = 0usize;
    let mut max_interf_deg = 0usize;
    let mut hotspot_fn = "none".to_string();
    let mut hotspot_vars = 0usize;
    let mut hotspot_edges = 0usize;

    for f in &program.functions {
        let m = solve_fn_interference(f);
        if m.d2c_11_ok { d2c_11_ok_funcs += 1; }
        if m.d2c_10_ok { d2c_10_ok_funcs += 1; }
        if m.bipartite_00 { bipartite_00_funcs += 1; }
        total_var_nodes += m.var_nodes;
        total_interf_edges += m.interf_edges;
        total_mono_pairs += m.mono_pairs;
        total_deductions += m.deductions;
        max_interf_deg = max_interf_deg.max(m.max_deg);
        if (m.interf_edges, m.var_nodes) > (hotspot_edges, hotspot_vars) {
            hotspot_fn = m.name.clone();
            hotspot_vars = m.var_nodes;
            hotspot_edges = m.interf_edges;
        }
        fn_metrics.push(m);
    }

    let funcs = fn_metrics.len();
    let bank_eff = if funcs == 0 {
        1.0
    } else {
        d2c_11_ok_funcs as f64 / funcs as f64
    };

    ProgramGraphReport {
        funcs,
        call_nodes: cres.n,
        call_edges: cres.m,
        call_d2c_11_ok: cres.ok,
        call_mono_edges: cres.mono_edges,
        call_waves: cres.waves.len(),
        call_deductions: cres.deductions,
        d2c_11_ok_funcs,
        d2c_10_ok_funcs,
        bipartite_00_funcs,
        total_var_nodes,
        total_interf_edges,
        total_mono_pairs,
        total_deductions,
        max_interf_deg,
        bank_eff,
        hotspot_fn,
        hotspot_vars,
        hotspot_edges,
        fn_metrics,
    }
}

#[derive(Clone, Debug)]
pub struct HyperbolicProgramReport {
    pub funcs: usize,
    pub call_edges: usize,
    pub focal_hub: String,
    pub max_hyp_r: f64,
    pub mean_hyp_edge: f64,
    pub euclid_crowd_gain: f64,
    pub jump_before: usize,
    pub jump_after: usize,
    pub icache_gain_pct: f64,
    pub ordered_indices: Vec<usize>,
}

fn collect_call_counts_in_expr(e: &Expr, out: &mut HashMap<String, usize>) {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Call { name, args, .. } => {
                *out.entry(name.clone()).or_insert(0) += 1;
                for a in args { stack.push(a); }
            }
            Expr::BinOp { left, right, .. } => {
                stack.push(left);
                stack.push(right);
            }
            Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
                stack.push(operand);
            }
            Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
                for el in elements { stack.push(el); }
            }
            Expr::MatLit { rows, cols, fill, .. } => {
                stack.push(rows);
                stack.push(cols);
                if let Some(f) = fill { stack.push(f); }
            }
            Expr::Index { target, index, index2, .. } => {
                stack.push(target);
                stack.push(index);
                if let Some(i2) = index2 { stack.push(i2); }
            }
            Expr::Slice { target, start, end, .. } => {
                stack.push(target);
                stack.push(start);
                stack.push(end);
            }
            Expr::MethodCall { args, .. } => {
                for a in args { stack.push(a); }
            }
            Expr::RegionExpr { body, .. } => collect_call_counts_in_stmts(body, out),
            _ => {}
        }
    }
}

fn collect_call_counts_in_stmts(stmts: &[Stmt], out: &mut HashMap<String, usize>) {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(block) = stack.pop() {
        for st in block {
            match st {
                Stmt::VarAssign { value, .. } | Stmt::Yield { value, .. } | Stmt::ExprStmt { expr: value, .. } => {
                    collect_call_counts_in_expr(value, out);
                }
                Stmt::Return { value: Some(v), .. } => collect_call_counts_in_expr(v, out),
                Stmt::IndexAssign { index, index2, value, .. } => {
                    collect_call_counts_in_expr(index, out);
                    if let Some(i2) = index2 { collect_call_counts_in_expr(i2, out); }
                    collect_call_counts_in_expr(value, out);
                }
                Stmt::Clear { targets, .. } => {
                    for t in targets {
                        match t {
                            ClearTarget::ListSlice { start, end, .. } => {
                                collect_call_counts_in_expr(start, out);
                                collect_call_counts_in_expr(end, out);
                            }
                            ClearTarget::ListMethod { arg, .. } => collect_call_counts_in_expr(arg, out),
                            _ => {}
                        }
                    }
                }
                Stmt::Cache { target, dst, .. } => {
                    collect_call_counts_in_expr(target, out);
                    if let Some(d) = dst { collect_call_counts_in_expr(d, out); }
                }
                Stmt::If { cond, then_body, else_body, .. } => {
                    collect_call_counts_in_expr(cond, out);
                    stack.push(then_body);
                    stack.push(else_body);
                }
                Stmt::Switch { expr, cases, default_body, .. } => {
                    collect_call_counts_in_expr(expr, out);
                    for cs in cases { stack.push(&cs.body); }
                    stack.push(default_body);
                }
                Stmt::For { start, end, step, body, .. } => {
                    collect_call_counts_in_expr(start, out);
                    collect_call_counts_in_expr(end, out);
                    if let Some(s) = step { collect_call_counts_in_expr(s, out); }
                    stack.push(body);
                }
                Stmt::While { cond, body, .. } => {
                    collect_call_counts_in_expr(cond, out);
                    stack.push(body);
                }
                Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => stack.push(body),
                Stmt::ParBlock { tasks, .. } => {
                    for t in tasks {
                        *out.entry(t.callee.clone()).or_insert(0) += 1;
                        for a in &t.args { collect_call_counts_in_expr(&a.expr, out); }
                    }
                }
                Stmt::Spawn { call, .. } => {
                    *out.entry(call.callee.clone()).or_insert(0) += 1;
                    for a in &call.args { collect_call_counts_in_expr(&a.expr, out); }
                }
                Stmt::Dispatch { kernel, width, height, args, .. } => {
                    *out.entry(kernel.clone()).or_insert(0) += 1;
                    collect_call_counts_in_expr(width, out);
                    collect_call_counts_in_expr(height, out);
                    for a in args { collect_call_counts_in_expr(&a.expr, out); }
                }
                _ => {}
            }
        }
    }
}

fn build_call_adjacency_weighted(
    program: &Program,
) -> (Vec<Vec<usize>>, Vec<(usize, usize)>, HashMap<(usize, usize), usize>, usize) {
    let n = program.functions.len();
    let mut fn_idx = HashMap::new();
    for (idx, f) in program.functions.iter().enumerate() {
        fn_idx.insert(f.name.clone(), idx);
    }
    let mut dir_adj = vec![Vec::new(); n];
    let mut undir_edges = Vec::new();
    let mut seen_undir = BTreeSet::new();
    let mut edge_weights: HashMap<(usize, usize), usize> = HashMap::new();
    for (u, f) in program.functions.iter().enumerate() {
        let mut counts = HashMap::new();
        collect_call_counts_in_stmts(&f.body, &mut counts);
        let mut sorted_callees: Vec<(String, usize)> = counts.into_iter().collect();
        sorted_callees.sort_by(|a, b| a.0.cmp(&b.0));
        for (c, w) in sorted_callees {
            if let Some(&v) = fn_idx.get(&c) {
                if u != v {
                    dir_adj[u].push(v);
                    let key = if u < v { (u, v) } else { (v, u) };
                    if seen_undir.insert(key) {
                        undir_edges.push(key);
                    }
                    *edge_weights.entry(key).or_insert(0) += w.max(1);
                }
            }
        }
    }
    let main_idx = fn_idx.get("main").copied().unwrap_or(0);
    (dir_adj, undir_edges, edge_weights, main_idx)
}

fn total_edge_jump(ord: &[usize], undir_edges: &[(usize, usize)], pos_buf: &mut [usize]) -> usize {
    for (p, &orig) in ord.iter().enumerate() {
        pos_buf[orig] = p;
    }
    let mut total = 0usize;
    for &(u, v) in undir_edges {
        total += pos_buf[u].abs_diff(pos_buf[v]);
    }
    total
}

pub fn analyze_program_hyperbolic_focal(program: &Program) -> HyperbolicProgramReport {
    let n = program.functions.len();
    if n == 0 {
        return HyperbolicProgramReport {
            funcs: 0,
            call_edges: 0,
            focal_hub: "none".into(),
            max_hyp_r: 0.0,
            mean_hyp_edge: 0.0,
            euclid_crowd_gain: 1.0,
            jump_before: 0,
            jump_after: 0,
            icache_gain_pct: 0.0,
            ordered_indices: Vec::new(),
        };
    }
    let (dir_adj, undir_edges, edge_weights, main_idx) = build_call_adjacency_weighted(program);
    let mut undir_adj = vec![Vec::new(); n];
    for &(u, v) in &undir_edges {
        undir_adj[u].push(v);
        undir_adj[v].push(u);
    }

    let mut bfs_depth = vec![usize::MAX; n];
    let mut q = std::collections::VecDeque::new();
    bfs_depth[main_idx] = 0;
    q.push_back(main_idx);
    while let Some(u) = q.pop_front() {
        let d_next = bfs_depth[u] + 1;
        for &v in &dir_adj[u] {
            if bfs_depth[v] == usize::MAX {
                bfs_depth[v] = d_next;
                q.push_back(v);
            }
        }
    }

    let max_bfs = bfs_depth.iter().copied().filter(|&d| d != usize::MAX).max().unwrap_or(0).max(1);
    let mut centrality = vec![0.0f64; n];
    let mut hub_idx = main_idx;
    let mut hub_score = -1.0f64;
    for i in 0..n {
        let d_norm = if bfs_depth[i] == usize::MAX {
            1.15
        } else {
            (bfs_depth[i] as f64) / (max_bfs as f64)
        };
        let deg_bonus = (undir_adj[i].len() as f64).ln_1p() * 0.45;
        let main_bonus = if i == main_idx { 0.35 } else { 0.0 };
        centrality[i] = deg_bonus + main_bonus + (1.2 - d_norm).max(0.0);
        if (undir_adj[i].len() as f64 + main_bonus * 0.2) > hub_score {
            hub_score = undir_adj[i].len() as f64 + main_bonus * 0.2;
            hub_idx = i;
        }
    }

    let max_c = centrality.iter().copied().fold(0.0f64, f64::max).max(1e-6);
    let mut hyp_r = vec![0.0f64; n];
    // 4D Minkowski Hyperboloid L^{3,1} (H^3 subset R^{3,1}) via Fibonacci-Hopf spherical packing
    let mut lorentz_pts: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(n);
    let nf = n.max(1) as f64;
    for i in 0..n {
        let norm_c = centrality[i] / max_c;
        let r = if i == hub_idx {
            0.05
        } else {
            0.25 + 2.55 * (1.0 - norm_c)
        };
        hyp_r[i] = r;
        let phi = (i as f64) * 2.399963229728653; // golden-angle azimuth on S^2
        let cos_t = 1.0 - 2.0 * (((i as f64) + 0.5) / nf);
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let br = (r * 0.5).tanh();
        let bx = br * sin_t * phi.cos();
        let by = br * sin_t * phi.sin();
        let bz = br * cos_t;
        let w2 = (bx * bx + by * by + bz * bz).min(0.999999999);
        let den = (1.0 - w2).max(1e-12);
        lorentz_pts.push(((1.0 + w2) / den, 2.0 * bx / den, 2.0 * by / den, 2.0 * bz / den));
    }

    let max_hyp_r = hyp_r.iter().copied().fold(0.0f64, f64::max);
    let euclid_crowd_gain = if max_hyp_r > 1e-6 {
        let s = max_hyp_r.sinh();
        (s * s) / (max_hyp_r * max_hyp_r)
    } else {
        1.0
    };

    let mut sum_edge = 0.0f64;
    let mut jump_before = 0usize;
    for &(u, v) in &undir_edges {
        jump_before += u.abs_diff(v);
        let (t0, x0, y0, z0) = lorentz_pts[u];
        let (t1, x1, y1, z1) = lorentz_pts[v];
        let mink = (t0 * t1 - x0 * x1 - y0 * y1 - z0 * z1).max(1.0);
        sum_edge += mink.acosh();
    }
    let mean_hyp_edge = if undir_edges.is_empty() { 0.0 } else { sum_edge / (undir_edges.len() as f64) };

    // Initial hyperbolic-focal DFS order prioritized by (hub_idx, main_idx, hyp_r)
    let mut ordered_indices = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    let mut stack = Vec::new();
    let mut nbrs: Vec<usize> = Vec::with_capacity(16);
    let mut seed_order: Vec<usize> = (0..n).collect();
    seed_order.sort_by(|&a, &b| {
        (a != hub_idx, a != main_idx)
            .cmp(&(b != hub_idx, b != main_idx))
            .then_with(|| hyp_r[a].partial_cmp(&hyp_r[b]).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.cmp(&b))
    });
    for start in seed_order {
        if visited[start] { continue; }
        stack.push(start);
        while let Some(u) = stack.pop() {
            if visited[u] { continue; }
            visited[u] = true;
            ordered_indices.push(u);
            nbrs.clear();
            nbrs.extend_from_slice(&dir_adj[u]);
            nbrs.sort_by(|&a, &b| {
                let ka = if u < a { (u, a) } else { (a, u) };
                let kb = if u < b { (u, b) } else { (b, u) };
                let wa = edge_weights.get(&ka).copied().unwrap_or(1);
                let wb = edge_weights.get(&kb).copied().unwrap_or(1);
                wa.cmp(&wb)
                    .then_with(|| hyp_r[b].partial_cmp(&hyp_r[a]).unwrap_or(std::cmp::Ordering::Equal))
                    .then(b.cmp(&a))
            });
            for &v in &nbrs {
                if !visited[v] {
                    stack.push(v);
                }
            }
        }
    }

    let mut pos_in_ord = vec![0usize; n];
    let mut best_jump = total_edge_jump(&ordered_indices, &undir_edges, &mut pos_in_ord);

    // Focal-weighted Linear Arrangement Refinement (barycenter + greedy sifting around neighbor median)
    if n > 2 && !undir_edges.is_empty() {
        let mut undir_wadj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for &(u, v) in &undir_edges {
            let key = if u < v { (u, v) } else { (v, u) };
            let raw_w = edge_weights.get(&key).copied().unwrap_or(1) as f64;
            undir_wadj[u].push((v, raw_w / (1.0 + 0.15 * hyp_r[v])));
            undir_wadj[v].push((u, raw_w / (1.0 + 0.15 * hyp_r[u])));
        }

        let mut sift_nodes: Vec<usize> = (0..n).collect();
        sift_nodes.sort_by(|&a, &b| {
            hyp_r[b]
                .partial_cmp(&hyp_r[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(undir_adj[a].len().cmp(&undir_adj[b].len()))
                .then(a.cmp(&b))
        });

        let mut cand_pos_seen = vec![0usize; n];
        let mut mark_id = 0usize;
        let mut bary_scored: Vec<(f64, usize)> = Vec::with_capacity(n);
        let mut nb_pos: Vec<usize> = Vec::with_capacity(n);
        let mut cands: Vec<usize> = Vec::with_capacity(64);
        let mut base_ord: Vec<usize> = Vec::with_capacity(n);
        let mut diff = vec![0i64; n + 1];
        let mut split_delta = vec![0usize; n];

        for _pass in 0..6 {
            let mut improved = false;

            // (a) Hyperbolic-weighted barycenter reorder pass (zero HashMap lookups in hot loop)
            for (p, &orig) in ordered_indices.iter().enumerate() {
                pos_in_ord[orig] = p;
            }
            bary_scored.clear();
            for u in 0..n {
                if undir_wadj[u].is_empty() {
                    bary_scored.push((pos_in_ord[u] as f64, u));
                } else {
                    let mut sum_wp = 0.0f64;
                    let mut sum_w = 0.0f64;
                    for &(v, w) in &undir_wadj[u] {
                        sum_wp += w * (pos_in_ord[v] as f64);
                        sum_w += w;
                    }
                    bary_scored.push((sum_wp / sum_w.max(1e-9), u));
                }
            }
            bary_scored.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            });
            let bary_ord: Vec<usize> = bary_scored.iter().map(|&(_, u)| u).collect();
            let bary_jump = total_edge_jump(&bary_ord, &undir_edges, &mut pos_in_ord);
            if bary_jump < best_jump {
                ordered_indices = bary_ord;
                best_jump = bary_jump;
                improved = true;
            }

            // (b) Exact O(E + |C|*deg(u)) incremental single-node sifting around neighbor median
            for &u in &sift_nodes {
                if undir_adj[u].is_empty() { continue; }
                for (p, &orig) in ordered_indices.iter().enumerate() {
                    pos_in_ord[orig] = p;
                }
                let cur_p = pos_in_ord[u];
                nb_pos.clear();
                nb_pos.extend(undir_adj[u].iter().map(|&v| pos_in_ord[v]));
                nb_pos.sort_unstable();
                let med = nb_pos[nb_pos.len() / 2];

                mark_id += 1;
                cands.clear();
                let mut add_cand = |cp: usize| {
                    let c = cp.min(n - 1);
                    if cand_pos_seen[c] != mark_id {
                        cand_pos_seen[c] = mark_id;
                        cands.push(c);
                    }
                };
                if n <= 48 {
                    for p in 0..n { add_cand(p); }
                } else {
                    for &np in &nb_pos {
                        let adj_p = if np > cur_p { np - 1 } else { np };
                        add_cand(adj_p);
                        if adj_p + 1 < n { add_cand(adj_p + 1); }
                        if adj_p > 0 { add_cand(adj_p - 1); }
                    }
                    let lo = med.saturating_sub(12);
                    let hi = (med + 12).min(n - 1);
                    for p in lo..=hi { add_cand(p); }
                }

                base_ord.clear();
                base_ord.extend_from_slice(&ordered_indices);
                base_ord.remove(cur_p);
                for (p, &orig) in base_ord.iter().enumerate() {
                    pos_in_ord[orig] = p;
                }
                let base_len = base_ord.len();
                diff[..=n].fill(0);
                let mut base_jump_no_u = 0usize;
                for &(x, y) in &undir_edges {
                    if x == u || y == u { continue; }
                    let px = pos_in_ord[x];
                    let py = pos_in_ord[y];
                    let (lo, hi) = if px < py { (px, py) } else { (py, px) };
                    base_jump_no_u += hi - lo;
                    diff[lo + 1] += 1;
                    diff[hi + 1] -= 1;
                }
                let mut acc = 0i64;
                for p in 0..=base_len {
                    acc += diff[p];
                    split_delta[p] = acc as usize;
                }

                let mut best_target = cur_p;
                let mut best_u_jump = best_jump;
                for &tp in &cands {
                    let insert_p = tp.min(base_len);
                    if insert_p == cur_p { continue; }
                    let mut u_dist = 0usize;
                    for &v in &undir_adj[u] {
                        let pv = pos_in_ord[v];
                        u_dist += if pv >= insert_p { pv + 1 - insert_p } else { insert_p - pv };
                    }
                    let cand_jump = base_jump_no_u + split_delta[insert_p] + u_dist;
                    if cand_jump < best_u_jump {
                        best_u_jump = cand_jump;
                        best_target = insert_p;
                    }
                }

                if best_u_jump < best_jump {
                    base_ord.insert(best_target, u);
                    ordered_indices.clear();
                    ordered_indices.extend_from_slice(&base_ord);
                    best_jump = best_u_jump;
                    improved = true;
                }
            }

            if !improved {
                break;
            }
        }

        // (c) Deterministic windowed 2-opt pairwise swap refinement (radius 8)
        for _swap_pass in 0..3 {
            let mut swapped = false;
            for (p, &orig) in ordered_indices.iter().enumerate() {
                pos_in_ord[orig] = p;
            }
            for i in 0..n.saturating_sub(1) {
                let lim = (i + 8).min(n - 1);
                for j in (i + 1)..=lim {
                    let u = ordered_indices[i];
                    let v = ordered_indices[j];
                    let mut before_uv = 0isize;
                    let mut after_uv = 0isize;
                    for &nb in &undir_adj[u] {
                        let pn = if nb == v { i } else { pos_in_ord[nb] };
                        before_uv += pos_in_ord[nb].abs_diff(i) as isize;
                        after_uv += pn.abs_diff(j) as isize;
                    }
                    for &nb in &undir_adj[v] {
                        let pn = if nb == u { j } else { pos_in_ord[nb] };
                        before_uv += pos_in_ord[nb].abs_diff(j) as isize;
                        after_uv += pn.abs_diff(i) as isize;
                    }
                    if after_uv < before_uv {
                        ordered_indices.swap(i, j);
                        pos_in_ord[u] = j;
                        pos_in_ord[v] = i;
                        best_jump = (best_jump as isize - (before_uv - after_uv)) as usize;
                        swapped = true;
                    }
                }
            }
            if !swapped {
                break;
            }
        }
    }

    if best_jump >= jump_before {
        ordered_indices = (0..n).collect();
        best_jump = jump_before;
    }

    let jump_after = best_jump;
    let icache_gain_pct = if jump_before == 0 {
        0.0
    } else {
        100.0 * (jump_before as f64 - jump_after as f64) / (jump_before as f64)
    };

    HyperbolicProgramReport {
        funcs: n,
        call_edges: undir_edges.len(),
        focal_hub: program.functions[hub_idx].name.clone(),
        max_hyp_r,
        mean_hyp_edge,
        euclid_crowd_gain,
        jump_before,
        jump_after,
        icache_gain_pct,
        ordered_indices,
    }
}

pub fn hyperbolic_focal_fn_order(program: &Program) -> Vec<usize> {
    analyze_program_hyperbolic_focal(program).ordered_indices
}

#[derive(Clone, Debug)]
pub struct SatColorReport {
    pub funcs: usize,
    pub max_k_chromatic: usize,
    pub sat_solved_funcs: usize,
    pub color3_ok_funcs: usize,
    pub nonplanar_funcs: usize,
    pub total_edges: usize,
}

fn is_bipartite_edges(n: usize, edges: &[(usize, usize)]) -> bool {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        if u < n && v < n && u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    let mut col = vec![-1i8; n];
    let mut q = Vec::new();
    for s in 0..n {
        if col[s] != -1 || adj[s].is_empty() { continue; }
        col[s] = 0;
        q.clear();
        q.push(s);
        let mut head = 0usize;
        while head < q.len() {
            let u = q[head];
            head += 1;
            let nc = col[u] ^ 1;
            for &v in &adj[u] {
                if col[v] == -1 {
                    col[v] = nc;
                    q.push(v);
                } else if col[v] == col[u] {
                    return false;
                }
            }
        }
    }
    true
}

pub fn sat_analyze_program_coloring(program: &Program) -> SatColorReport {
    let mut max_k = 1usize;
    let mut solved_fns = 0usize;
    let mut color3_ok_funcs = 0usize;
    let mut nonplanar_funcs = 0usize;
    let mut total_edges = 0usize;
    for f in &program.functions {
        let (n, edges, max_clique) = build_fn_interference_edges(f);
        total_edges += edges.len();
        if n <= 1 || edges.is_empty() {
            continue;
        }
        if max_clique <= 2 && is_bipartite_edges(n, &edges) {
            max_k = max_k.max(2);
            solved_fns += 1;
            continue;
        }
        if max_clique == 3 {
            let c3 = crate::color3::solve_3color_edges(n, &edges);
            if c3.nonplanar {
                nonplanar_funcs += 1;
            }
            if c3.ok && c3.verdict == "COLORABLE" {
                max_k = max_k.max(3);
                solved_fns += 1;
                color3_ok_funcs += 1;
                continue;
            }
        }
        let found_k = if max_clique >= 4 {
            solved_fns += 1;
            max_clique
        } else {
            let mut fk = 6usize;
            for k in 4..=6 {
                if crate::hypersat::sat_k_color_graph(n, &edges, k).is_some() {
                    fk = k;
                    solved_fns += 1;
                    break;
                }
            }
            fk
        };
        if found_k > max_k {
            max_k = found_k;
        }
    }
    SatColorReport {
        funcs: program.functions.len(),
        max_k_chromatic: max_k,
        sat_solved_funcs: solved_fns,
        color3_ok_funcs,
        nonplanar_funcs,
        total_edges,
    }
}
