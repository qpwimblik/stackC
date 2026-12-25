//! Pass 1: Selective include loader and @components function pruner.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::parser::parse_library_or_unit_source;

pub fn merge_programs(units: Vec<(String, Program)>) -> Result<Program, String> {
    let mut merged = Program::default();
    let mut seen_stacks: HashMap<String, usize> = HashMap::new();
    let mut seen_incs: HashSet<(String, String)> = HashSet::new();
    let mut seen_fns: HashSet<String> = HashSet::new();

    for (fname, unit) in units {
        merged.source_files.push(fname.clone());
        if unit.mem_set {
            merged.mem_cap = if merged.mem_set { merged.mem_cap.max(unit.mem_cap) } else { unit.mem_cap };
            merged.mem_set = true;
        }
        if unit.cache_set {
            merged.cache_cap = if merged.cache_set { merged.cache_cap.max(unit.cache_cap) } else { unit.cache_cap };
            merged.cache_set = true;
        }
        if unit.call_set {
            merged.call_cap = if merged.call_set { merged.call_cap.max(unit.call_cap) } else { unit.call_cap };
            merged.call_set = true;
            if unit.call_cfg.mode != "compact" {
                merged.call_cfg.mode = unit.call_cfg.mode.clone();
            }
            merged.call_cfg.stride = merged.call_cfg.stride.max(unit.call_cfg.stride);
            merged.call_cfg.inline_max = merged.call_cfg.inline_max.max(unit.call_cfg.inline_max);
            merged.call_cfg.tail_opt |= unit.call_cfg.tail_opt;
            merged.call_cfg.bit_pack |= unit.call_cfg.bit_pack;
        }
        if unit.app_meta.is_set && !merged.app_meta.is_set {
            merged.app_meta = unit.app_meta;
        }
        if unit.sandbox.is_set {
            merged.sandbox.is_set = true;
            merged.sandbox.offline |= unit.sandbox.offline;
            merged.sandbox.strict_files |= unit.sandbox.strict_files;
            merged.sandbox.max_file_mb = merged.sandbox.max_file_mb.min(unit.sandbox.max_file_mb);
        }
        for st in unit.stacks {
            if let Some(&idx) = seen_stacks.get(&st.name) {
                merged.stacks[idx].mem_bytes = merged.stacks[idx].mem_bytes.max(st.mem_bytes);
                merged.stacks[idx].cache_bytes = match (merged.stacks[idx].cache_bytes, st.cache_bytes) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                if st.gc_mode == "reflect" || (st.gc_mode == "auto" && merged.stacks[idx].gc_mode == "off") {
                    merged.stacks[idx].gc_mode = st.gc_mode;
                }
                merged.stacks[idx].bit_pack |= st.bit_pack;
            } else {
                seen_stacks.insert(st.name.clone(), merged.stacks.len());
                merged.stacks.push(st);
            }
        }
        for inc in unit.includes {
            if seen_incs.insert((inc.path.clone(), inc.alias.clone())) {
                merged.includes.push(inc);
            }
        }
        merged.manifests.extend(unit.manifests);
        for f in unit.functions {
            if !seen_fns.insert(f.name.clone()) {
                return Err(format!("Duplicate function '{}' across translation units (in '{}')", f.name, fname));
            }
            merged.functions.push(f);
        }
        merged.top_stmts.extend(unit.top_stmts);
    }

    Ok(merged)
}

#[derive(Debug, Clone)]
pub struct LoadedModule {
    pub alias: String,
    pub path: String,
    pub resolved_path: PathBuf,
    pub library: LibraryModule,
    pub all_components: Vec<String>,
    pub picked: Vec<String>,
    pub dropped: Vec<String>,
    pub transitive_helpers: Vec<String>,
    pub pruned: Vec<String>,
    pub manifest_placement: String,
    pub icache_total_b: usize,
    pub icache_loaded_b: usize,
    pub icache_saved_b: usize,
    pub call_saved_b: usize,
    pub signatures: HashMap<String, String>,
}

#[derive(Debug, Clone, Default)]
pub struct ComponentResolution {
    pub modules: HashMap<String, LoadedModule>,
    pub module_order: Vec<String>,
    pub resolved_fns: HashMap<String, FnDecl>,
    pub total_icache_b: usize,
    pub saved_icache_b: usize,
    pub saved_call_b: usize,
    pub pruned_fns: usize,
    pub loaded_fns: usize,
}

fn count_stmts(stmts: &[Stmt]) -> usize {
    let mut c = 0usize;
    for s in stmts {
        c += 1;
        match s {
            Stmt::Region { body, .. }
            | Stmt::For { body, .. }
            | Stmt::While { body, .. }
            | Stmt::ParOver { body, .. } => c += count_stmts(body),
            Stmt::If {
                then_body,
                else_body,
                ..
            } => c += count_stmts(then_body) + count_stmts(else_body),
            Stmt::Switch {
                cases,
                default_body,
                ..
            } => {
                for cs in cases {
                    c += count_stmts(&cs.body);
                }
                c += count_stmts(default_body);
            }
            _ => {}
        }
    }
    c
}

fn estimate_fn_icache(fn_decl: &FnDecl) -> usize {
    128 + 32 * count_stmts(&fn_decl.body) + 16 * fn_decl.params.len()
}

fn estimate_fn_call_cost(fn_decl: &FnDecl) -> usize {
    if let Some(ref b) = fn_decl.budget {
        if let Some(c) = b.call_bytes {
            return c;
        }
    }
    48 + 8 * fn_decl.params.len()
}

fn format_sig(fn_decl: &FnDecl) -> String {
    let params: Vec<String> = fn_decl
        .params
        .iter()
        .map(|p| {
            let m = if p.mode != "val" {
                format!("{} ", p.mode)
            } else {
                String::new()
            };
            let cap = p.capacity.map(|c| format!("[{}]", c)).unwrap_or_default();
            format!("{}{}{}", m, p.name, cap)
        })
        .collect();
    let mut b_parts = Vec::new();
    if let Some(ref b) = fn_decl.budget {
        if let Some(m) = b.mem_bytes {
            b_parts.push(format!("mem:{}B", m));
        }
        if let Some(c) = b.cache_bytes {
            b_parts.push(format!("cache:{}B", c));
        }
        if let Some(ca) = b.call_bytes {
            b_parts.push(format!("call:{}B", ca));
        }
    }
    let b_str = if b_parts.is_empty() {
        String::new()
    } else {
        format!(" [{}]", b_parts.join(","))
    };
    format!("{}({}) -> {}{}", fn_decl.name, params.join(", "), fn_decl.return_type, b_str)
}

fn collect_internal_calls(stmts: &[Stmt]) -> HashSet<String> {
    let mut calls = HashSet::new();

    fn walk_expr(e: &Expr, calls: &mut HashSet<String>) {
        match e {
            Expr::Call { name, args, .. } => {
                calls.insert(name.clone());
                for a in args {
                    walk_expr(a, calls);
                }
            }
            Expr::BinOp { left, right, .. } => {
                walk_expr(left, calls);
                walk_expr(right, calls);
            }
            Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } => {
                walk_expr(operand, calls);
            }
            Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
                for x in elements {
                    walk_expr(x, calls);
                }
            }
            Expr::MatLit { rows, cols, fill, .. } => {
                walk_expr(rows, calls);
                walk_expr(cols, calls);
                if let Some(f) = fill {
                    walk_expr(f, calls);
                }
            }
            Expr::Index { target, index, index2, .. } => {
                walk_expr(target, calls);
                walk_expr(index, calls);
                if let Some(i2) = index2 {
                    walk_expr(i2, calls);
                }
            }
            Expr::Slice { target, start, end, .. } => {
                walk_expr(target, calls);
                walk_expr(start, calls);
                walk_expr(end, calls);
            }
            Expr::MethodCall { args, .. } => {
                for a in args {
                    walk_expr(a, calls);
                }
            }
            Expr::FieldAccess { target, .. } => walk_expr(target, calls),
            Expr::RegionExpr { body, .. } => walk_stmts(body, calls),
            _ => {}
        }
    }

    fn walk_stmts(sl: &[Stmt], calls: &mut HashSet<String>) {
        for s in sl {
            match s {
                Stmt::VarAssign { value, .. } => walk_expr(value, calls),
                Stmt::IndexAssign { index, index2, value, .. } => {
                    walk_expr(index, calls);
                    if let Some(i2) = index2 {
                        walk_expr(i2, calls);
                    }
                    walk_expr(value, calls);
                }
                Stmt::ExprStmt { expr, .. } => walk_expr(expr, calls),
                Stmt::Return { value: Some(v), .. } | Stmt::Yield { value: v, .. } => walk_expr(v, calls),
                Stmt::If { cond, then_body, else_body, .. } => {
                    walk_expr(cond, calls);
                    walk_stmts(then_body, calls);
                    walk_stmts(else_body, calls);
                }
                Stmt::Switch { expr, cases, default_body, .. } => {
                    walk_expr(expr, calls);
                    for cs in cases {
                        walk_stmts(&cs.body, calls);
                    }
                    walk_stmts(default_body, calls);
                }
                Stmt::For { start, end, step, body, .. } => {
                    walk_expr(start, calls);
                    walk_expr(end, calls);
                    if let Some(st) = step {
                        walk_expr(st, calls);
                    }
                    walk_stmts(body, calls);
                }
                Stmt::While { cond, body, .. } => {
                    walk_expr(cond, calls);
                    walk_stmts(body, calls);
                }
                Stmt::Region { body, .. } => walk_stmts(body, calls),
                Stmt::Dispatch { width, height, args, .. } => {
                    walk_expr(width, calls);
                    walk_expr(height, calls);
                    for a in args {
                        walk_expr(&a.expr, calls);
                    }
                }
                _ => {}
            }
        }
    }

    walk_stmts(stmts, &mut calls);
    calls
}

fn collect_module_calls(stmts: &[Stmt], aliases: &HashSet<String>) -> Vec<(String, String, usize)> {
    let mut found = Vec::new();

    fn walk_expr(e: &Expr, aliases: &HashSet<String>, found: &mut Vec<(String, String, usize)>) {
        match e {
            Expr::MethodCall { target, method, args, line } => {
                if aliases.contains(target) {
                    found.push((target.clone(), method.clone(), *line));
                }
                for a in args {
                    walk_expr(a, aliases, found);
                }
            }
            Expr::FieldAccess { target, .. } => walk_expr(target, aliases, found),
            Expr::Call { args, .. } => {
                for a in args {
                    walk_expr(a, aliases, found);
                }
            }
            Expr::BinOp { left, right, .. } => {
                walk_expr(left, aliases, found);
                walk_expr(right, aliases, found);
            }
            Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } => {
                walk_expr(operand, aliases, found);
            }
            Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
                for x in elements {
                    walk_expr(x, aliases, found);
                }
            }
            Expr::MatLit { rows, cols, fill, .. } => {
                walk_expr(rows, aliases, found);
                walk_expr(cols, aliases, found);
                if let Some(f) = fill {
                    walk_expr(f, aliases, found);
                }
            }
            Expr::Index { target, index, index2, .. } => {
                walk_expr(target, aliases, found);
                walk_expr(index, aliases, found);
                if let Some(i2) = index2 {
                    walk_expr(i2, aliases, found);
                }
            }
            Expr::Slice { target, start, end, .. } => {
                walk_expr(target, aliases, found);
                walk_expr(start, aliases, found);
                walk_expr(end, aliases, found);
            }
            Expr::RegionExpr { body, .. } => walk_stmts(body, aliases, found),
            _ => {}
        }
    }

    fn walk_stmts(sl: &[Stmt], aliases: &HashSet<String>, found: &mut Vec<(String, String, usize)>) {
        for s in sl {
            match s {
                Stmt::VarAssign { value, .. } => walk_expr(value, aliases, found),
                Stmt::IndexAssign { index, index2, value, .. } => {
                    walk_expr(index, aliases, found);
                    if let Some(i2) = index2 {
                        walk_expr(i2, aliases, found);
                    }
                    walk_expr(value, aliases, found);
                }
                Stmt::Cache { target, dst, .. } => {
                    walk_expr(target, aliases, found);
                    if let Some(d) = dst {
                        walk_expr(d, aliases, found);
                    }
                }
                Stmt::ExprStmt { expr, .. } => walk_expr(expr, aliases, found),
                Stmt::Return { value: Some(v), .. } | Stmt::Yield { value: v, .. } => walk_expr(v, aliases, found),
                Stmt::If { cond, then_body, else_body, .. } => {
                    walk_expr(cond, aliases, found);
                    walk_stmts(then_body, aliases, found);
                    walk_stmts(else_body, aliases, found);
                }
                Stmt::Switch { expr, cases, default_body, .. } => {
                    walk_expr(expr, aliases, found);
                    for cs in cases {
                        walk_stmts(&cs.body, aliases, found);
                    }
                    walk_stmts(default_body, aliases, found);
                }
                Stmt::For { start, end, step, body, .. } => {
                    walk_expr(start, aliases, found);
                    walk_expr(end, aliases, found);
                    if let Some(st) = step {
                        walk_expr(st, aliases, found);
                    }
                    walk_stmts(body, aliases, found);
                }
                Stmt::While { cond, body, .. } => {
                    walk_expr(cond, aliases, found);
                    walk_stmts(body, aliases, found);
                }
                Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => walk_stmts(body, aliases, found),
                Stmt::ParBlock { tasks, .. } => {
                    for t in tasks {
                        for a in &t.args {
                            walk_expr(&a.expr, aliases, found);
                        }
                    }
                }
                Stmt::Spawn { call, .. } => {
                    for a in &call.args {
                        walk_expr(&a.expr, aliases, found);
                    }
                }
                Stmt::Dispatch { width, height, args, .. } => {
                    walk_expr(width, aliases, found);
                    walk_expr(height, aliases, found);
                    for a in args {
                        walk_expr(&a.expr, aliases, found);
                    }
                }
                _ => {}
            }
        }
    }

    walk_stmts(stmts, aliases, &mut found);
    found
}

fn resolve_lib_path(inc_path: &str, source_dir: Option<&Path>) -> Option<PathBuf> {
    let has_ext = inc_path.ends_with(".sclib") || inc_path.ends_with(".rc") || inc_path.ends_with(".sc");
    let rel_candidates: Vec<String> = if has_ext {
        vec![inc_path.to_string()]
    } else {
        vec![
            format!("{}.sclib", inc_path),
            format!("{}.rc", inc_path),
            format!("{}.sc", inc_path),
        ]
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    for rel_with_ext in &rel_candidates {
        let sub = rel_with_ext.strip_prefix("std/").unwrap_or(rel_with_ext);
        if let Some(dir) = source_dir {
            candidates.push(dir.join(rel_with_ext));
            candidates.push(dir.join(inc_path));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("stdlib").join(sub));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                candidates.push(exe_dir.join("stdlib").join(sub));
                if let Some(p1) = exe_dir.parent() {
                    candidates.push(p1.join("stdlib").join(sub));
                    if let Some(p2) = p1.parent() {
                        candidates.push(p2.join("stdlib").join(sub));
                    }
                }
            }
        }
        candidates.push(PathBuf::from("stdlib").join(sub));
        candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib").join(sub));
    }

    for c in candidates {
        if c.exists() && c.is_file() {
            return fs::canonicalize(&c).ok().or(Some(c));
        }
    }
    None
}

pub fn resolve_components(
    program: &Program,
    source_dir: Option<&Path>,
    diagnostics: &mut Vec<Diagnostic>,
) -> ComponentResolution {
    let mut res = ComponentResolution::default();
    let mut rules_by_alias: HashMap<String, (ComponentRule, String)> = HashMap::new();

    for manifest in &program.manifests {
        for rule in &manifest.rules {
            if rules_by_alias.contains_key(&rule.alias) {
                diagnostics.push(Diagnostic {
                    lvl: "err".into(),
                    code: "E_COMP_DUP_MANIFEST".into(),
                    ln: rule.line,
                    sym: rule.alias.clone(),
                    msg: format!("Duplicate @components manifest rule for module alias '{}'", rule.alias),
                    need: None,
                    cap: None,
                    fix: Some(format!("merge_into_single_@components:{}", rule.alias)),
                });
            } else {
                rules_by_alias.insert(rule.alias.clone(), (rule.clone(), manifest.placement.clone()));
            }
        }
    }

    for inc in &program.includes {
        let Some(lib_path) = resolve_lib_path(&inc.path, source_dir) else {
            diagnostics.push(Diagnostic {
                lvl: "err".into(),
                code: "E_INCLUDE_NOT_FOUND".into(),
                ln: inc.line,
                sym: inc.path.clone(),
                msg: format!("Included library '{}' could not be found", inc.path),
                need: None,
                cap: None,
                fix: Some(format!("check_path:{}", inc.path)),
            });
            continue;
        };

        let text = match fs::read_to_string(&lib_path) {
            Ok(t) => t,
            Err(e) => {
                diagnostics.push(Diagnostic {
                    lvl: "err".into(),
                    code: "E_INCLUDE_READ".into(),
                    ln: inc.line,
                    sym: inc.path.clone(),
                    msg: format!("Failed to read '{}': {}", lib_path.display(), e),
                    need: None,
                    cap: None,
                    fix: None,
                });
                continue;
            }
        };

        let lib = match parse_library_or_unit_source(&text, &inc.alias) {
            Ok(l) => l,
            Err(e) => {
                diagnostics.push(Diagnostic {
                    lvl: "err".into(),
                    code: "E_SYNTAX".into(),
                    ln: e.line,
                    sym: inc.path.clone(),
                    msg: e.message,
                    need: None,
                    cap: None,
                    fix: None,
                });
                continue;
            }
        };

        let all_comps = lib.component_order.clone();
        let mut mod_info = LoadedModule {
            alias: inc.alias.clone(),
            path: inc.path.clone(),
            resolved_path: lib_path,
            library: lib.clone(),
            all_components: all_comps.clone(),
            picked: Vec::new(),
            dropped: Vec::new(),
            transitive_helpers: Vec::new(),
            pruned: Vec::new(),
            manifest_placement: "none".into(),
            icache_total_b: 0,
            icache_loaded_b: 0,
            icache_saved_b: 0,
            call_saved_b: 0,
            signatures: HashMap::new(),
        };

        for cname in &all_comps {
            if let Some(fn_list) = lib.components.get(cname) {
                for f in fn_list {
                    mod_info.icache_total_b += estimate_fn_icache(f);
                    mod_info.signatures.insert(cname.clone(), format_sig(f));
                }
            }
        }
        for priv_fn in lib.private_fns.values() {
            mod_info.icache_total_b += estimate_fn_icache(priv_fn);
        }

        if let Some((rule, placement)) = rules_by_alias.get(&inc.alias) {
            mod_info.manifest_placement = placement.clone();
            mod_info.dropped = rule.drops.clone();
            for p_name in &rule.picks {
                if !lib.components.contains_key(p_name) {
                    diagnostics.push(Diagnostic {
                        lvl: "err".into(),
                        code: "E_COMP_MISSING".into(),
                        ln: rule.line,
                        sym: format!("{}.{}", inc.alias, p_name),
                        msg: format!("Component '{}' not exported by '{}'", p_name, inc.path),
                        need: None,
                        cap: None,
                        fix: Some(format!("available:[{}]", all_comps.join(","))),
                    });
                } else if rule.drops.contains(p_name) {
                    diagnostics.push(Diagnostic {
                        lvl: "err".into(),
                        code: "E_COMP_CONFLICT".into(),
                        ln: rule.line,
                        sym: format!("{}.{}", inc.alias, p_name),
                        msg: format!("Component '{}' appears in both +[...] and -[...] lists", p_name),
                        need: None,
                        cap: None,
                        fix: Some(format!("remove_from_drop:{}", p_name)),
                    });
                } else if !mod_info.picked.contains(p_name) {
                    mod_info.picked.push(p_name.clone());
                }
            }
            for cname in &all_comps {
                if !mod_info.picked.contains(cname) {
                    mod_info.pruned.push(cname.clone());
                }
            }
        } else {
            mod_info.picked = all_comps.clone();
        }

        let mut active_fns: HashMap<String, FnDecl> = HashMap::new();
        let mut queue: VecDeque<FnDecl> = VecDeque::new();
        for cname in &mod_info.picked {
            if let Some(fn_list) = lib.components.get(cname) {
                for f in fn_list {
                    active_fns.insert(f.name.clone(), f.clone());
                    queue.push_back(f.clone());
                }
            }
        }

        while let Some(cur_fn) = queue.pop_front() {
            for callee_name in collect_internal_calls(&cur_fn.body) {
                if let Some(priv_fn) = lib.private_fns.get(&callee_name) {
                    if !active_fns.contains_key(&callee_name) {
                        active_fns.insert(callee_name.clone(), priv_fn.clone());
                        mod_info.transitive_helpers.push(callee_name);
                        queue.push_back(priv_fn.clone());
                    }
                } else if let Some(dep_list) = lib.components.get(&callee_name) {
                    if !active_fns.contains_key(&callee_name) {
                        if mod_info.dropped.contains(&callee_name) {
                            diagnostics.push(Diagnostic {
                                lvl: "err".into(),
                                code: "E_COMP_CONFLICT".into(),
                                ln: cur_fn.line,
                                sym: format!("{}.{}", inc.alias, callee_name),
                                msg: format!(
                                    "Picked component '{}' depends on banned component '{}'",
                                    cur_fn.name, callee_name
                                ),
                                need: None,
                                cap: None,
                                fix: Some(format!("move_to_pick:+[{}]", callee_name)),
                            });
                        } else {
                            for df in dep_list {
                                active_fns.insert(df.name.clone(), df.clone());
                                mod_info.transitive_helpers.push(callee_name.clone());
                                queue.push_back(df.clone());
                            }
                        }
                    }
                }
            }
        }

        for (fn_name, f) in &active_fns {
            res.resolved_fns.insert(format!("{}.{}", inc.alias, fn_name), f.clone());
            mod_info.icache_loaded_b += estimate_fn_icache(f);
            res.loaded_fns += 1;
        }

        let mut pruned_call_b = 0usize;
        let mut pruned_fn_count = 0usize;
        for cname in &mod_info.pruned {
            if let Some(fn_list) = lib.components.get(cname) {
                for f in fn_list {
                    pruned_call_b += estimate_fn_call_cost(f);
                    pruned_fn_count += 1;
                }
            }
        }
        for (pname, priv_fn) in &lib.private_fns {
            if !active_fns.contains_key(pname) {
                pruned_call_b += estimate_fn_call_cost(priv_fn);
                pruned_fn_count += 1;
            }
        }

        mod_info.icache_saved_b = mod_info.icache_total_b.saturating_sub(mod_info.icache_loaded_b);
        mod_info.call_saved_b = pruned_call_b;

        res.total_icache_b += mod_info.icache_loaded_b;
        res.saved_icache_b += mod_info.icache_saved_b;
        res.saved_call_b += mod_info.call_saved_b;
        res.pruned_fns += pruned_fn_count;
        res.module_order.push(inc.alias.clone());
        res.modules.insert(inc.alias.clone(), mod_info);
    }

    let aliases: HashSet<String> = res.modules.keys().cloned().collect();
    let mut all_user_stmts = program.top_stmts.clone();
    for f in &program.functions {
        all_user_stmts.extend(f.body.clone());
    }

    for (alias, method, ln) in collect_module_calls(&all_user_stmts, &aliases) {
        if let Some(mod_info) = res.modules.get(&alias) {
            if mod_info.dropped.contains(&method) {
                diagnostics.push(Diagnostic {
                    lvl: "err".into(),
                    code: "E_COMP_BANNED".into(),
                    ln,
                    sym: format!("{}.{}", alias, method),
                    msg: format!("Called banned component '{}.{}' listed in -[...] drop list", alias, method),
                    need: None,
                    cap: None,
                    fix: Some(format!("pick_component:+[{}]", method)),
                });
            } else if !res.resolved_fns.contains_key(&format!("{}.{}", alias, method)) {
                if mod_info.library.components.contains_key(&method) {
                    diagnostics.push(Diagnostic {
                        lvl: "err".into(),
                        code: "E_COMP_UNPICKED".into(),
                        ln,
                        sym: format!("{}.{}", alias, method),
                        msg: format!("Component '{}.{}' is not picked in @components", alias, method),
                        need: None,
                        cap: None,
                        fix: Some(format!("add_to_@components:{}:+[{}]", alias, method)),
                    });
                } else {
                    diagnostics.push(Diagnostic {
                        lvl: "err".into(),
                        code: "E_UNKNOWN_FN".into(),
                        ln,
                        sym: format!("{}.{}", alias, method),
                        msg: format!("Module '{}' has no exported component '{}'", alias, method),
                        need: None,
                        cap: None,
                        fix: Some(format!("available:[{}]", mod_info.all_components.join(","))),
                    });
                }
            }
        }
    }

    res
}
