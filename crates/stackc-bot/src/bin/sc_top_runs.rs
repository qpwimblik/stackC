//! sc_top_runs.exe - Ultra-Compact Multi-Run Batch Engine for Low-Token AI Development.
//! Executes multiple micro-operations in one deterministic offline batch.

#[cfg(windows)]
#[no_mangle]
pub static NvOptimusEnablement: u32 = 1;

#[cfg(windows)]
#[no_mangle]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use stackc::compiler_facade::ast;
use stackc::compiler_facade::components::merge_programs;
use stackc::compiler_facade::graph_opt::analyze_program_hyperbolic_focal;
use stackc::compiler_facade::optimizer::optimize_program;
use stackc::compiler_facade::parser::{parse_library_or_unit_source, parse_source};
use stackc::compiler_facade::verifier::verify_program_with_sae;
use stackc_ai::deep_calc;
use stackc_ai::deep_facade::deep_neural_pipe;
use stackc_bot::sc_runs_curved::{
    audit_camera_control, audit_curved_graphics, audit_curved_tune, audit_lighting_hyperfocal,
    audit_or_eval_glome, audit_or_eval_hftspline, escape_inline, eval_hyperfocal_3d4d_study,
    shared_pool,
};
use stackc_bot::sc_runs_hf_audits::{
    audit_curved_visual, eval_hf_mesh_join_rs, eval_or_audit_hfdyn, eval_or_audit_hfpart,
    eval_or_audit_hfsubdiv, eval_or_audit_hfvision, inspect_bmp_visual, inspect_rgba_visual_score,
};
use stackc_bot::sc_runs_solvers::{
    audit_opt, audit_program_compression, audit_program_sat, audit_sae_dir, audit_sae_exec,
    audit_sae_inspect, audit_token_density, audit_quality, deep_batch_pruner, dispatch_msop_u,
    ensure_sc_cache, eval_color3_op, eval_or_audit_altbt_opt, eval_or_audit_poly4_opt,
    format_opt_from_cache, format_quality_from_cache, lookup_stdlib_recipes, msop_planner,
    run_program, sae, sc_ecstatica_audit, scaffold_template, DiagFormat,
};
use stackc_bot::sc_runs_voice_audio::{
    audit_codebase_sync, audit_head_anim, audit_html_port, audit_or_eval_multifocal,
    audit_poly_voice,
};

fn print_sc_top_runs_usage() {
    println!("sc_top_runs.exe — Low-Token Multi-Run AI Assistant Tool for stackC");
    println!("Usage:");
    println!("  sc_top_runs.exe --batch \"<op1>; <op2>; ...\"");
    println!("  sc_top_runs.exe --file <batch.txt>");
    println!("  sc_top_runs.exe --stdin");
    println!("  sc_top_runs.exe --smoke-test");
    println!("Opcodes (separate with ';;' or newlines; ';' allowed for non-code ops):");
    println!("  E:<expr>    Evaluate math / SDF / frame budget expression (persistent vars)");
    println!("  T:<preset>  Return target tuning tuple (580p | 1080p_fs | 600p | 720p | hd_game | fhd_game | sci_60fps | sci_interactive | app_hd | app_pro | eco)");
    println!("  H:<text>    Fast 64-bit FNV fingerprint + length");
    println!("  V:<sc_code> Parse, SAE-verify, optimize snippet -> compact telemetry");
    println!("  R:<sc_code> Verify, optimize, run snippet in VM -> stdout + ret + ms");
    println!("  M:<path>    Emit compact symbol/fn signatures for .sc/.sclib (or dir)");
    println!("  L:<domain>  Lookup compact stdlib recipes (all | sdf | lighting | physics | science | appkit | ...)");
    println!("  X:<file.sc> Audit token density, inlining headroom & stdlib replacement hints");
    println!("  B:<file.sc> Audit .sc file for 600p/720p + @sandbox + @gpu readiness");
    println!("  C:<file.sc> Audit @call stack mode, leaves, switches, inlines, TCO & pack");
    println!("  C3:<spec>   Chromatix-OMEGA 3-color & ChromaSAT-OMEGA 3-SAT-via-3-Color (preset=...|bench|sat(...)|satbench|file(p.sc)|<edges>)");
    println!("  Q:<target>  Whole-stack quality & bug audit (all | games | examples | selfhost | <file.sc>)");
    println!("  O:<target>  Whole-codebase optimization audit (all | games | examples | selfhost | <file.sc>)");
    println!("  W:<expr>    Bitwise workbench (morton2/3, pdep/pext, popcnt, swar4, hex)");
    println!("  N:<spec>    Poly-numeral workbench (tri|sq|poly|cheb|hex|dia|tet|pyr|cube|poly4|snake4|split4|enc|dec|tune)");
    println!("  D:<spec>    Dynaveo multi-list binary-conditional parallel graph (par|seq|sweep|bits|use|L0[..])");
    println!("  G:<spec>    D2C-1 defective 2-coloring & single-color deduction graph workbench (preset|solve|assess|waves|coarsen|file(p.sc))");
    println!("  Z:<spec>    HyperSAT-OMEGA 3-SAT & Z:color3(...) solver (preset=...|color3(...)|solve(...)|cnf(file.cnf)|file(p.sc))");
    println!("  Y:<spec>    Hyperbolic-Euclidean focal, camera-control physics, S^3 glome, HF T-spline, multi-mesh join (hfjoin), fragment/sheet/wave dynamics (hfdyn), mesh subdivision (hfsubdiv), particulate fields & fluid accel (hfpart), hyper-focal vision (hfvision), EcstaticaHF (ecstatica[audit|bench|profile|deep]), altbt_opt, poly4_opt, multifocal, html_audit(all|games|examples|file.html) & curved graphics (...)");
    println!("  K:<cmd>     Small Neural Notes & determinism (add|learn|score|list|save|load|reset)");
    println!("  P:<spec>    Fractal, hyper-focal, DWS & novelty compression (grid|sdf|swar|fractal|hyperfocal|adaptive|schemes|proc|bench|dws|novelty|file(p.sc))");
    println!("  S:<kind>    Emit compact blueprint (game580p|hd_game|pbr_phys3d|sci_sim|sci_window|hyp_focal|hyp_poly|hftspline|hfjoin|hfdyn|hfsubdiv|fractal_compress|data_app|practical_app|game600p|bitgame600p|polyworld|dynaveo|graph_opt|math_demo|scibit_demo|cad_app|audio_app|sae_app)");
    println!("  A:<spec>    Standalone .sae/.sai audit & sandboxed runner (inspect(f)|exec(f.sae[,cmd])|audit(games|examples|all|dir))");
    println!("  U:<spec>    Multi-subsystem optimization planner (scan(fast|full)|plan(budget=N,focus=all|sub,mode=fast|full)|graph(impact=sub1,sub2)|sweep(fiber|hyperfocal|tile|sae)|hw(status|audit|bench)|ai(status|route[,g]|plan[,g]|run[,g]|ask[,q])|evolve(status|run|track=<id>|roll|ai|tools|proposals|probe=<id>|demand|prune|unprune)|deep(...)|eccentricity(top=N)|journal(...)|campaign(...)|results(...)|snap(...)|diff(...))");
    println!("  --prune     Use sc_top_runs_deep_calc to assess batch & drop unuseful/saturated search ops");
    println!("  --notes <f> Auto-load/save neural notes .txt around batch execution");
}

fn split_batch_ops(src: &str) -> Vec<String> {
    sae::sc_dynaveo_split(src)
}

fn eval_verify_or_run(code: &str, do_run: bool, idx: usize) -> String {
    let wrapped = if code.contains("fn ") {
        code.to_string()
    } else {
        format!("@mem(256KB); @cache(4KB); @call(4KB); fn main() -> i64 {{ {} }}", code)
    };
    let prog = match parse_source(&wrapped) {
        Ok(p) => p,
        Err(e) => return format!("{}|ERR|E_SYNTAX@L{}:{}|{}", idx, e.line, e.col, escape_inline(&e.message)),
    };
    let force_sae = wrapped.contains("@sandbox") || wrapped.contains("@app");
    let mut rep = verify_program_with_sae(&prog, None, force_sae);
    if !rep.ok {
        let d = rep
            .diagnostics
            .first()
            .map(|d| format!("{}@L{}:{}", d.code, d.ln, escape_inline(&d.msg)))
            .unwrap_or_else(|| "verify_failed".into());
        return format!("{}|ERR|{}", idx, d);
    }
    let (opt_prog, opt_stats) = optimize_program(&prog);
    rep.apply_opt_stats(&opt_stats);
    if !do_run {
        return format!(
            "{}|V|OK|mem={}/{}|cache={}/{}|locks={}|warp={:.2}|opt={}+{}+{}",
            idx,
            rep.mem_peak,
            rep.mem_cap,
            rep.cache_peak,
            rep.cache_cap,
            rep.locks,
            rep.warp_eff,
            rep.opt_folded,
            rep.opt_fma_fused,
            rep.opt_strength_red
        );
    }
    let res = run_program(&opt_prog, &rep);
    if !res.ok {
        return format!("{}|R|ERR|{}", idx, escape_inline(&res.error.unwrap_or_default()));
    }
    format!(
        "{}|R|OK|out={}|ret={}|ms={:.3}",
        idx,
        escape_inline(res.stdout.trim()),
        res.return_value,
        res.elapsed_ms
    )
}

fn map_symbols(path_str: &str, idx: usize) -> String {
    let p = Path::new(path_str);
    if p.is_dir() {
        let mut names = Vec::new();
        if let Ok(rd) = fs::read_dir(p) {
            for ent in rd.flatten() {
                let ep = ent.path();
                if let Some(ext) = ep.extension().and_then(|e| e.to_str()) {
                    if matches!(ext, "sc" | "sclib" | "rc") {
                        if let Some(nm) = ep.file_name().and_then(|n| n.to_str()) {
                            names.push(nm.to_string());
                        }
                    }
                }
            }
        }
        names.sort();
        return format!("{}|M|dir={}|files={}", idx, path_str, names.join(","));
    }
    let Ok(src) = fs::read_to_string(p) else {
        return format!("{}|M|ERR|cannot_read:{}", idx, path_str);
    };
    if p.extension().and_then(|e| e.to_str()) == Some("sclib") {
        let mod_fb = p.file_stem().and_then(|s| s.to_str()).unwrap_or("lib");
        let Ok(lib) = parse_library_or_unit_source(&src, mod_fb) else {
            return format!("{}|M|ERR|parse_failed:{}", idx, path_str);
        };
        let mut comps = Vec::new();
        for cname in &lib.component_order {
            if let Some(list) = lib.components.get(cname) {
                if let Some(f) = list.first() {
                    let ps: Vec<String> = f.params.iter().map(|pm| format!("{}:{}", pm.name, pm.type_name.as_deref().unwrap_or("auto"))).collect();
                    comps.push(format!("{}({})->{}", f.name, ps.join(","), f.return_type));
                }
            }
        }
        let preview: Vec<String> = comps.into_iter().take(16).collect();
        return format!(
            "{}|M|{}|mod={}|components=[{}]",
            idx,
            p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
            lib.module_name,
            preview.join(";")
        );
    }
    let Ok(prog) = parse_source(&src) else {
        return format!("{}|M|ERR|parse_failed:{}", idx, path_str);
    };
    let mut fns = Vec::new();
    let mut gpus = Vec::new();
    for f in &prog.functions {
        let ps: Vec<String> = f.params.iter().map(|pm| format!("{}:{}", pm.name, pm.type_name.as_deref().unwrap_or("auto"))).collect();
        let sig = format!("{}({})->{}", f.name, ps.join(","), f.return_type);
        if f.gpu_workgroup.is_some() {
            gpus.push(sig);
        } else {
            fns.push(sig);
        }
    }
    let f_preview: Vec<String> = fns.into_iter().take(16).collect();
    format!(
        "{}|M|{}|mem={}|fns=[{}]|gpu=[{}]",
        idx,
        p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
        prog.mem_cap,
        f_preview.join(";"),
        gpus.join(";")
    )
}

fn audit_budget(path_str: &str, idx: usize) -> String {
    let p = Path::new(path_str);
    let Ok(src) = fs::read_to_string(p) else {
        return format!("{}|B|ERR|cannot_read:{}", idx, path_str);
    };
    let Ok(prog) = parse_source(&src) else {
        return format!("{}|B|ERR|parse_failed:{}", idx, path_str);
    };
    let merged = match merge_programs(vec![(path_str.to_string(), prog)]) {
        Ok(m) => m,
        Err(e) => return format!("{}|B|ERR|{}", idx, escape_inline(&e)),
    };
    let force_sae = merged.sandbox.offline || merged.sandbox.strict_files;
    let mut rep = verify_program_with_sae(&merged, p.parent(), force_sae);
    let (_, stats) = optimize_program(&merged);
    rep.apply_opt_stats(&stats);
    let status = if rep.ok { "OK" } else { "WARN" };
    format!(
        "{}|B|{}|file={}|mem={}/{}|cache={}/{}|call={}/{}|saved_call={}|switches={}|locks={}|warp={:.2}|gpu={}|sae={}|diags={}",
        idx,
        status,
        p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
        rep.mem_peak,
        rep.mem_cap,
        rep.cache_peak,
        rep.cache_cap,
        rep.call_peak,
        rep.call_cap,
        rep.saved_call_b,
        rep.opt_switches,
        rep.locks,
        rep.warp_eff,
        rep.gpu_kernels,
        merged.sandbox.offline,
        rep.diagnostics.len()
    )
}

fn expr_has_call(e: &ast::Expr) -> bool {
    use ast::Expr;
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Call { .. } => return true,
            Expr::BinOp { left, right, .. } => {
                stack.push(left);
                stack.push(right);
            }
            Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
                stack.push(operand);
            }
            Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } | Expr::MethodCall { args: elements, .. } => {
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
                if let Some(x) = index2 { stack.push(x); }
            }
            Expr::Slice { target, start, end, .. } => {
                stack.push(target);
                stack.push(start);
                stack.push(end);
            }
            Expr::RegionExpr { body, .. } => {
                let (_, _, c) = count_switches_and_ifchains(body);
                if c > 0 { return true; }
            }
            _ => {}
        }
    }
    false
}

fn count_switches_and_ifchains(stmts: &[ast::Stmt]) -> (usize, usize, usize) {
    use ast::Stmt;
    let (mut sw, mut ic, mut calls) = (0usize, 0usize, 0usize);
    for st in stmts {
        match st {
            Stmt::Switch { cases, default_body, .. } => {
                sw += 1;
                for c in cases {
                    let (a, b, d) = count_switches_and_ifchains(&c.body);
                    sw += a; ic += b; calls += d;
                }
                let (a, b, d) = count_switches_and_ifchains(default_body);
                sw += a; ic += b; calls += d;
            }
            Stmt::If { then_body, else_body, .. } => {
                let mut chain = 1usize;
                let mut cur = else_body.as_slice();
                while cur.len() == 1 {
                    if let Stmt::If { else_body: nxt, .. } = &cur[0] {
                        chain += 1;
                        cur = nxt.as_slice();
                    } else { break; }
                }
                if chain >= 3 { ic += 1; }
                let (a, b, d) = count_switches_and_ifchains(then_body);
                sw += a; ic += b; calls += d;
                let (a2, b2, d2) = count_switches_and_ifchains(else_body);
                sw += a2; ic += b2; calls += d2;
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } | Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => {
                let (a, b, d) = count_switches_and_ifchains(body);
                sw += a; ic += b; calls += d;
            }
            Stmt::ExprStmt { expr, .. } | Stmt::VarAssign { value: expr, .. } => {
                if expr_has_call(expr) { calls += 1; }
            }
            Stmt::Return { value: Some(expr), .. } => {
                if expr_has_call(expr) { calls += 1; }
            }
            _ => {}
        }
    }
    (sw, ic, calls)
}

fn analyze_call_and_stack(path_str: &str, idx: usize) -> String {
    let p = Path::new(path_str);
    let Ok(src) = fs::read_to_string(p) else {
        return format!("{}|C|ERR|cannot_read:{}", idx, path_str);
    };
    let Ok(prog) = parse_source(&src) else {
        return format!("{}|C|ERR|parse_failed:{}", idx, path_str);
    };
    let merged = match merge_programs(vec![(path_str.to_string(), prog)]) {
        Ok(m) => m,
        Err(e) => return format!("{}|C|ERR|{}", idx, escape_inline(&e)),
    };
    let force_sae = merged.sandbox.offline || merged.sandbox.strict_files;
    let mut rep = verify_program_with_sae(&merged, p.parent(), force_sae);
    let (opt, stats) = optimize_program(&merged);
    rep.apply_opt_stats(&stats);
    let (mut sw_cnt, mut if_chains, mut leaves) = (0usize, 0usize, 0usize);
    for f in &opt.functions {
        let (sw, ic, uc) = count_switches_and_ifchains(&f.body);
        sw_cnt += sw;
        if_chains += ic;
        if uc == 0 && f.name != "main" { leaves += 1; }
    }
    let status = if rep.ok { "OK" } else { "WARN" };
    format!(
        "{}|C|{}|file={}|mode={}|stride={}|call={}/{}|saved_call={}|var_pack={}|inlined={}|tco={}|switches={}|leaves={}|if_chains={}",
        idx,
        status,
        p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
        rep.call_mode,
        merged.call_cfg.stride,
        rep.call_peak,
        rep.call_cap,
        rep.saved_call_b,
        rep.var_stack_saved_b,
        rep.opt_inlined,
        rep.opt_tco,
        sw_cnt,
        leaves,
        if_chains
    )
}

fn audit_program_graph(path_str: &str, idx: usize) -> String {
    let p = Path::new(path_str);
    let Ok(src) = fs::read_to_string(p) else {
        return format!("{}|G|ERR|cannot_read:{}", idx, path_str);
    };
    let Ok(prog) = parse_source(&src) else {
        return format!("{}|G|ERR|parse_failed:{}", idx, path_str);
    };
    let merged = match merge_programs(vec![(path_str.to_string(), prog)]) {
        Ok(m) => m,
        Err(e) => return format!("{}|G|ERR|{}", idx, escape_inline(&e)),
    };
    let force_sae = merged.sandbox.offline || merged.sandbox.strict_files;
    let mut rep = verify_program_with_sae(&merged, p.parent(), force_sae);
    let (opt, stats) = optimize_program(&merged);
    rep.apply_opt_stats(&stats);
    let gr = stackc::graph_opt::analyze_program_graphs(&opt);
    format!(
        "{}|G|OK|file={}|funcs={}|call_e={}|call_waves={}|d2c11={}/{}|d2c10={}/{}|bip00={}/{}|vars={}|interf={}|mono={}|ded={}|max_deg={}|bank_eff={:.2}|dse={}|fold={}|fma={}|hotspot={}:{}v/{}e",
        idx,
        p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
        gr.funcs,
        gr.call_edges,
        gr.call_waves,
        gr.d2c_11_ok_funcs,
        gr.funcs,
        gr.d2c_10_ok_funcs,
        gr.funcs,
        gr.bipartite_00_funcs,
        gr.funcs,
        gr.total_var_nodes,
        gr.total_interf_edges,
        gr.total_mono_pairs,
        gr.total_deductions,
        gr.max_interf_deg,
        gr.bank_eff,
        stats.dse_eliminated,
        stats.folded_exprs,
        stats.fma_fused,
        gr.hotspot_fn,
        gr.hotspot_vars,
        gr.hotspot_edges
    )
}

fn audit_program_hyperbolic(path_str: &str, idx: usize) -> String {
    let p = Path::new(path_str);
    let Ok(src) = fs::read_to_string(p) else {
        return format!("{}|Y|ERR|cannot_read:{}", idx, path_str);
    };
    let Ok(prog) = parse_source(&src) else {
        return format!("{}|Y|ERR|parse_failed:{}", idx, path_str);
    };
    let merged = match merge_programs(vec![(path_str.to_string(), prog)]) {
        Ok(m) => m,
        Err(e) => return format!("{}|Y|ERR|{}", idx, escape_inline(&e)),
    };
    let (opt, _stats) = optimize_program(&merged);
    let hr = analyze_program_hyperbolic_focal(&opt);
    format!(
        "{}|Y|OK|file={}|funcs={}|call_e={}|focal_hub={}|max_r={:.2}|mean_hyp_e={:.2}|crowd_gain={:.2}|jump={}->{}|icache_gain={:.1}%",
        idx,
        p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
        hr.funcs,
        hr.call_edges,
        hr.focal_hub,
        hr.max_hyp_r,
        hr.mean_hyp_edge,
        hr.euclid_crowd_gain,
        hr.jump_before,
        hr.jump_after,
        hr.icache_gain_pct
    )
}


fn resolve_dynaveo_prev<'a>(spec: &str, dv_hist: &'a [String]) -> &'a str {
    if spec.contains("in(@prev)") {
        return dv_hist.last().map(|s| s.as_str()).unwrap_or("");
    }
    if let Some(pos) = spec.find("in(@") {
        let rest = &spec[pos + 4..];
        if let Some(end) = rest.find(')') {
            if let Ok(k) = rest[..end].trim().parse::<usize>() {
                return dv_hist.get(k).map(|s| s.as_str()).unwrap_or("");
            }
        }
    }
    if spec.contains("use(") && !spec.contains("in(") {
        return dv_hist.last().map(|s| s.as_str()).unwrap_or("");
    }
    ""
}

fn dispatch_batch_op(
    idx: usize,
    op: &str,
    dv_hist: &mut Vec<String>,
    sc_cache: &mut Option<(Vec<msop_planner::ScFileMetrics>, usize)>,
    out_lines: &mut Vec<String>,
    has_err: &mut bool,
) {
        if let Some(code) = op.strip_prefix("V:") {
            let line = eval_verify_or_run(code.trim(), false, idx);
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(code) = op.strip_prefix("R:") {
            let line = eval_verify_or_run(code.trim(), true, idx);
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(p) = op.strip_prefix("M:") {
            let line = map_symbols(p.trim(), idx);
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(d) = op.strip_prefix("L:") {
            let line = lookup_stdlib_recipes(d.trim(), idx);
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(p) = op.strip_prefix("X:") {
            let line = audit_token_density(p.trim(), idx);
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(p) = op.strip_prefix("B:") {
            let line = audit_budget(p.trim(), idx);
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(spec) = op.strip_prefix("C3:") {
            let line = eval_color3_op(spec, idx);
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(p) = op.strip_prefix("C:") {
            let line = analyze_call_and_stack(p.trim(), idx);
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(q) = op.strip_prefix("Q:") {
            let qt = q.trim();
            let line = if qt == "all" {
                let (entries, neg) = ensure_sc_cache(sc_cache);
                format_quality_from_cache(entries, *neg, idx)
            } else {
                audit_quality(qt, idx)
            };
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(o) = op.strip_prefix("O:") {
            let ot = o.trim();
            let line = if ot == "all" {
                let (entries, _) = ensure_sc_cache(sc_cache);
                format_opt_from_cache(entries, idx)
            } else {
                audit_opt(ot, idx)
            };
            if line.contains("|ERR|") { *has_err = true; }
            out_lines.push(line);
        } else if let Some(spec) = op.strip_prefix("D:") {
            let sp = spec.trim();
            let prev = resolve_dynaveo_prev(sp, dv_hist);
            let pkt = sae::sc_dynaveo(sp, prev);
            if pkt.contains("{err=") { *has_err = true; }
            dv_hist.push(pkt.clone());
            out_lines.push(format!("{}|D|{}", idx, pkt));
        } else if let Some(spec) = op.strip_prefix("G:") {
            let sp = spec.trim();
            if sp.starts_with("file(") && sp.ends_with(')') {
                let fpath = sp[5..sp.len() - 1].trim().trim_matches('"');
                let line = audit_program_graph(fpath, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("assess(") || sp.starts_with("waves(") || sp.starts_with("coarsen(") {
                let pkt = sae::sc_graph_assess(sp);
                if pkt.contains("err=") { *has_err = true; }
                out_lines.push(format!("{}|G|{}", idx, pkt));
            } else {
                let pkt = sae::sc_graph_solve(sp);
                if pkt.contains("err=") { *has_err = true; }
                out_lines.push(format!("{}|G|{}", idx, pkt));
            }
        } else if let Some(spec) = op.strip_prefix("Z:") {
            let sp = spec.trim();
            if sp.starts_with("file(") && sp.ends_with(')') {
                let fpath = sp[5..sp.len() - 1].trim().trim_matches('"');
                let line = audit_program_sat(fpath, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("color3(") && sp.ends_with(')') {
                let inner = sp[7..sp.len() - 1].trim();
                let pkt = sae::sc_sat_via_color3(inner);
                if pkt.contains("err=") { *has_err = true; }
                out_lines.push(format!("{}|Z|{}", idx, pkt));
            } else if sp.starts_with("portfolio(") && sp.ends_with(')') {
                let inner = sp[10..sp.len() - 1].trim().trim_matches('"');
                let src_cnf = if std::path::Path::new(inner).is_file() {
                    fs::read_to_string(inner).unwrap_or_default()
                } else {
                    inner.to_string()
                };
                let (mut nv, mut cl) = (0usize, Vec::<Vec<i32>>::new());
                for ln in src_cnf.lines() {
                    let t = ln.trim();
                    if t.is_empty() || t.starts_with('c') { continue; }
                    if let Some(rest) = t.strip_prefix("p cnf ") {
                        if let Some(n_str) = rest.split_whitespace().next() { nv = n_str.parse().unwrap_or(0); }
                        continue;
                    }
                    let mut c = Vec::new();
                    for tok in t.split_whitespace() {
                        if let Ok(lit) = tok.parse::<i32>() {
                            if lit == 0 { break; }
                            nv = nv.max(lit.unsigned_abs() as usize);
                            c.push(lit);
                        }
                    }
                    if !c.is_empty() { cl.push(c); }
                }
                if nv == 0 || cl.is_empty() {
                    *has_err = true;
                    out_lines.push(format!("{}|Z|ERR|bad_portfolio_cnf", idx));
                } else {
                    let po = stackc::sat_portfolio::hsat_pf_solve_portfolio(nv, &cl, true, 50_000, None, false);
                    out_lines.push(format!(
                        "{}|Z|PORTFOLIO|verdict={}|winner={}|workers={}|shared={}|conflicts={}|ms={:.2}",
                        idx, po.outcome.verdict, po.winner_worker, po.workers_used, po.shared_clauses, po.outcome.conflicts, po.outcome.elapsed_ms
                    ));
                }
            } else if sp.starts_with("cnf(") && sp.ends_with(')') {
                let fpath = sp[4..sp.len() - 1].trim().trim_matches('"');
                match fs::read_to_string(fpath) {
                    Ok(cnf_txt) => {
                        let pkt = sae::sc_sat_solve(&cnf_txt);
                        out_lines.push(format!("{}|Z|{}", idx, pkt));
                    }
                    Err(_) => {
                        *has_err = true;
                        out_lines.push(format!("{}|Z|ERR|cannot_read:{}", idx, fpath));
                    }
                }
            } else {
                let pkt = sae::sc_sat_solve(sp);
                if pkt.contains("err=") { *has_err = true; }
                out_lines.push(format!("{}|Z|{}", idx, pkt));
            }
        } else if let Some(spec) = op.strip_prefix("Y:") {
            let sp = spec.trim();
            if sp.eq_ignore_ascii_case("wukong_boost") {
                out_lines.push(format!("{}|Y|{}", idx, stackc::wukong_boost_core::self_test_wukong_boost()));
            } else if sp.eq_ignore_ascii_case("ark_boost") {
                match stackc::ark_boost_runtime::run_ark_self_test() {
                    Ok(s) => out_lines.push(format!("{}|Y|{}", idx, s)),
                    Err(e) => { *has_err = true; out_lines.push(format!("{}|Y|ERR|{}", idx, e)); }
                }
            } else if sp.eq_ignore_ascii_case("ptz_rans") {
                let pool = stackc::ecstatica_core::ParallelPool::new(Some(2));
                let sample: Vec<u8> = (0..4096u32).map(|i| ((i * 31) ^ (i >> 3)) as u8).collect();
                let enc = stackc::ptz_parallel_rans::encode_parallel_rans_32way(&sample, &pool);
                let dec = stackc::ptz_parallel_rans::decode_parallel_rans_32way(&enc, &pool);
                let ok = dec.as_ref().map(|d| d == &sample).unwrap_or(false);
                if !ok { *has_err = true; }
                out_lines.push(format!("{}|Y|PTZ_RANS|ok={}|raw={}|enc={}", idx, ok, sample.len(), enc.len()));
            } else if sp.eq_ignore_ascii_case("hf_algebra") {
                let d0 = vec![1u8, 2, 3, 4];
                let d1 = vec![5u8, 6, 7, 8];
                let p = stackc::hf_algebra_core::rs_encode_parity_shards(&[&d0, &d1], 1);
                let mut shards = vec![Some(d0.clone()), Some(d1.clone()), None];
                let ok = p.len() == 1 && stackc::hf_algebra_core::rs_recover_shards(&mut shards, 2).is_ok() && shards[2].as_ref() == Some(&p[0]);
                if !ok { *has_err = true; }
                out_lines.push(format!("{}|Y|HF_ALGEBRA|rs_parity_recover_ok={}", idx, ok));
            } else if sp.starts_with("file(") && sp.ends_with(')') {
                let fpath = sp[5..sp.len() - 1].trim().trim_matches('"');
                let line = audit_program_hyperbolic(fpath, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("curved(") && sp.ends_with(')') {
                let inner = sp[7..sp.len() - 1].trim();
                let line = audit_curved_graphics(inner, "curved", idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("tear(") && sp.ends_with(')') {
                let inner = sp[5..sp.len() - 1].trim();
                let line = audit_curved_graphics(inner, "tear", idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("clip(") && sp.ends_with(')') {
                let inner = sp[5..sp.len() - 1].trim();
                let line = audit_curved_graphics(inner, "clip", idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("tune(") && sp.ends_with(')') {
                let inner = sp[5..sp.len() - 1].trim();
                let line = audit_curved_tune(inner, "tune", idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("bounds(") && sp.ends_with(')') {
                let inner = sp[7..sp.len() - 1].trim();
                let line = audit_curved_tune(inner, "bounds", idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("perf(") && sp.ends_with(')') {
                let inner = sp[5..sp.len() - 1].trim();
                let line = audit_curved_tune(inner, "perf", idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("visual(") && sp.ends_with(')') {
                let inner = sp[7..sp.len() - 1].trim();
                let line = audit_curved_visual(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "hf_study" {
                out_lines.push(eval_hyperfocal_3d4d_study("", idx));
            } else if sp.starts_with("hf_study(") && sp.ends_with(')') {
                let inner = sp[9..sp.len() - 1].trim();
                out_lines.push(eval_hyperfocal_3d4d_study(inner, idx));
            } else if sp.starts_with("light_opt(") && sp.ends_with(')') {
                let inner = sp[10..sp.len() - 1].trim();
                let line = audit_lighting_hyperfocal(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("glome(") && sp.ends_with(')') {
                let inner = sp[6..sp.len() - 1].trim();
                let line = audit_or_eval_glome(inner, idx);
                if line.contains("|ERR|") || line.contains("|WARN|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("hftspline(") && sp.ends_with(')') {
                let inner = sp[10..sp.len() - 1].trim();
                let line = audit_or_eval_hftspline(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "hfjoin" || (sp.starts_with("hfjoin(") && sp.ends_with(')')) {
                let inner = if sp == "hfjoin" { "" } else { sp[7..sp.len() - 1].trim() };
                let line = eval_hf_mesh_join_rs(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "hfdyn" || (sp.starts_with("hfdyn(") && sp.ends_with(')')) {
                let inner = if sp == "hfdyn" { "" } else { sp[6..sp.len() - 1].trim() };
                let line = eval_or_audit_hfdyn(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "hfsubdiv" || (sp.starts_with("hfsubdiv(") && sp.ends_with(')')) {
                let inner = if sp == "hfsubdiv" { "" } else { sp[9..sp.len() - 1].trim() };
                let line = eval_or_audit_hfsubdiv(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "hfpart" || (sp.starts_with("hfpart(") && sp.ends_with(')')) {
                let inner = if sp == "hfpart" { "" } else { sp[7..sp.len() - 1].trim() };
                let line = eval_or_audit_hfpart(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "hfvision" || (sp.starts_with("hfvision(") && sp.ends_with(')')) {
                let inner = if sp == "hfvision" { "" } else { sp[9..sp.len() - 1].trim() };
                let line = eval_or_audit_hfvision(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "ecstatica" || (sp.starts_with("ecstatica(") && sp.ends_with(')')) {
                let inner = if sp == "ecstatica" { "" } else { sp[10..sp.len() - 1].trim() };
                let line = sc_ecstatica_audit::eval_or_audit_ecstatica(inner, idx, shared_pool(), inspect_rgba_visual_score, inspect_bmp_visual);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "altbt_opt" || (sp.starts_with("altbt_opt(") && sp.ends_with(')')) {
                let inner = if sp == "altbt_opt" { "" } else { sp[10..sp.len() - 1].trim() };
                let line = eval_or_audit_altbt_opt(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "poly4_opt" || (sp.starts_with("poly4_opt(") && sp.ends_with(')')) {
                let inner = if sp == "poly4_opt" { "" } else { sp[10..sp.len() - 1].trim() };
                let line = eval_or_audit_poly4_opt(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("sync_audit(") && sp.ends_with(')') {
                let inner = sp[11..sp.len() - 1].trim();
                let line = audit_codebase_sync(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("multifocal(") && sp.ends_with(')') {
                let inner = sp[11..sp.len() - 1].trim();
                let line = audit_or_eval_multifocal(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("html_audit(") && sp.ends_with(')') {
                let inner = sp[11..sp.len() - 1].trim();
                let line = audit_html_port(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "poly_voice" || (sp.starts_with("poly_voice(") && sp.ends_with(')')) {
                let inner = if sp == "poly_voice" { "" } else { sp[11..sp.len() - 1].trim() };
                let line = audit_poly_voice(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "head_anim" || (sp.starts_with("head_anim(") && sp.ends_with(')')) {
                let inner = if sp == "head_anim" { "" } else { sp[10..sp.len() - 1].trim() };
                let line = audit_head_anim(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if (sp.starts_with("camctrl(") || sp.starts_with("align(")) && sp.ends_with(')') {
                let inner = if sp.starts_with("camctrl(") { sp[8..sp.len() - 1].trim() } else { sp[6..sp.len() - 1].trim() };
                let line = audit_camera_control(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp == "conic_opt" || (sp.starts_with("conic_opt(") && sp.ends_with(')')) {
                let inner = if sp == "conic_opt" { "all" } else { sp[10..sp.len() - 1].trim() };
                let cfg = deep_calc::load_config(None);
                let rep = deep_calc::run_conic_opt_benchmark(&cfg.workspace, inner);
                if rep.contains("|ERR|") { *has_err = true; }
                out_lines.push(format!("{}|Y|{}", idx, rep));
            } else {
                let pkt = sae::sc_hyp_eval(sp);
                if pkt.contains("{err=") || pkt.contains("; err=") || !pkt.contains("ok=true") { *has_err = true; }
                out_lines.push(format!("{}|Y|{}", idx, pkt));
            }
        } else if let Some(cmd) = op.strip_prefix("K:") {
            let kres = sae::sc_neural_note(cmd.trim());
            if kres.starts_with("err|") { *has_err = true; }
            out_lines.push(format!("{}|K|{}", idx, kres));
        } else if let Some(k) = op.strip_prefix("S:") {
            out_lines.push(scaffold_template(k.trim(), idx));
        } else if let Some(spec) = op.strip_prefix("P:") {
            let sp = spec.trim();
            if sp.starts_with("file(") && sp.ends_with(')') {
                let inner = sp[5..sp.len() - 1].trim();
                let line = audit_program_compression(inner, idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else {
                let single = sae::sc_top_batch(op);
                let mapped = if let Some(rest) = single.splitn(2, '|').nth(1) {
                    format!("{}|{}", idx, rest)
                } else {
                    format!("{}|ok|{}", idx, single)
                };
                if mapped.contains("|err|") { *has_err = true; }
                out_lines.push(mapped);
            }
        } else if let Some(spec) = op.strip_prefix("A:") {
            let sp = spec.trim();
            if sp.starts_with("inspect(") && sp.ends_with(')') {
                let line = audit_sae_inspect(sp[8..sp.len() - 1].trim(), idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("exec(") && sp.ends_with(')') {
                let line = audit_sae_exec(sp[5..sp.len() - 1].trim(), idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else if sp.starts_with("audit(") && sp.ends_with(')') {
                let line = audit_sae_dir(sp[6..sp.len() - 1].trim(), idx);
                if line.contains("|ERR|") { *has_err = true; }
                out_lines.push(line);
            } else {
                let single = sae::sc_top_batch(op);
                let mapped = if let Some(rest) = single.splitn(2, '|').nth(1) {
                    format!("{}|{}", idx, rest)
                } else {
                    format!("{}|ok|{}", idx, single)
                };
                if mapped.contains("|err|") || mapped.contains("|ERR|") { *has_err = true; }
                out_lines.push(mapped);
            }
        } else if let Some(spec) = op.strip_prefix("U:") {
            let (err, line) = dispatch_msop_u(spec, sc_cache, idx);
            if err { *has_err = true; }
            out_lines.push(line);
        } else {
            // Forward E:, T:, H:, W:, N:, P: through runtime sc_top_batch while keeping index alignment
            let single = sae::sc_top_batch(op);
            let mapped = if let Some(rest) = single.splitn(2, '|').nth(1) {
                format!("{}|{}", idx, rest)
            } else {
                format!("{}|ok|{}", idx, single)
            };
            if mapped.contains("|err|") { *has_err = true; }
            out_lines.push(mapped);
        }
}

fn run_batch(dsl: &str, notes_file: Option<&str>, prune_mode: bool) -> i32 {
    if let Some(nf) = notes_file {
        if Path::new(nf).exists() {
            let _ = sae::sc_neural_note(&format!("load {}", nf));
        }
    } else if Path::new("DYNAVEN_NEURAL_NOTES.txt").is_file()
        && !dsl.contains("K:reset")
        && !dsl.contains("K:load")
    {
        let _ = sae::sc_neural_note("load DYNAVEN_NEURAL_NOTES.txt");
    }
    let raw_ops = split_batch_ops(dsl);
    if raw_ops.is_empty() {
        println!("0|ERR|empty_batch");
        return 1;
    }
    let ws = deep_calc::resolve_default_workspace();
    let _fg_guard = deep_calc::ScTopRunsActiveGuard::acquire(&ws);
    let mut dv_hist: Vec<String> = Vec::new();
    let mut sc_cache: Option<(Vec<msop_planner::ScFileMetrics>, usize)> = None;
    let mut out_lines = Vec::new();
    let mut has_err = false;
    let mut recorded_outcomes: Vec<(String, String)> = Vec::new();

    let mut prune_summary: Option<String> = None;
    let ops = if prune_mode {
        let assess = deep_batch_pruner::assess_and_prune_ops(&ws, &raw_ops);
        let removed_desc: Vec<String> = assess
            .pruned_ops
            .iter()
            .map(|(op, why)| format!("{}({})", op, why))
            .collect();
        prune_summary = Some(format!(
            "orig={}|kept={}|pruned={}|removed=[{}]",
            assess.original_count,
            assess.kept_ops.len(),
            assess.pruned_ops.len(),
            removed_desc.join(",")
        ));
        out_lines.push(format!(
            "0|U|DEEP_PRUNE|kb_cycle={}|kb_fresh={}|orig={}|kept={}|pruned={}|removed=[{}]",
            assess.kb_cycle,
            assess.kb_fresh,
            assess.original_count,
            assess.kept_ops.len(),
            assess.pruned_ops.len(),
            removed_desc.join(", ")
        ));
        if assess.kept_ops.is_empty() {
            out_lines.push("0|U|DEEP_PRUNE|ALL_COVERED|no_unuseful_work_run".to_string());
        }
        assess.kept_ops
    } else {
        raw_ops.clone()
    };

    for (idx, op) in ops.iter().enumerate() {
        dispatch_batch_op(idx, op, &mut dv_hist, &mut sc_cache, &mut out_lines, &mut has_err);
        if prune_mode {
            if let Some(last_line) = out_lines.last() {
                recorded_outcomes.push((op.clone(), last_line.clone()));
            }
        }
    }
    if prune_mode && !recorded_outcomes.is_empty() {
        let _ = deep_batch_pruner::record_batch_op_outcomes(&ws, &recorded_outcomes);
    }
    if ws.join("Cargo.toml").is_file() {
        let _ = deep_neural_pipe::observe_batch_requests(&ws, &raw_ops);
        if std::env::var_os("STACKC_ALPHA_EVOLVE_SUBPROC").is_none() {
            let skip_lease = raw_ops.iter().any(|op| {
                let c = op.trim().to_ascii_lowercase();
                c.starts_with("u:work(done")
                    || c.starts_with("u:brew(start")
                    || c.starts_with("u:brew(resume")
                    || c.starts_with("u:brew(status")
                    || c.starts_with("u:work(status")
            });
            if !skip_lease {
                let _ = deep_calc::deep_lm_facade::touch_work_lease(
                    &ws,
                    deep_calc::deep_lm_facade::DEFAULT_INTERACTIVE_LEASE_SECS,
                    false,
                );
            }
        }
    }

    let should_auto_log = ws.join("Cargo.toml").is_file()
        && !raw_ops.iter().all(|op| deep_batch_pruner::is_deep_log_only_op(op))
        && (prune_mode || raw_ops.iter().any(|op| deep_batch_pruner::is_deep_calc_related_op(op)));
    if should_auto_log {
        let ev = if prune_mode { "BATCH_PRUNE" } else { "DEEP_SYNC" };
        let joined_ops = raw_ops.join("; ");
        let ops_clip = if joined_ops.chars().count() > 150 {
            let prefix: String = joined_ops.chars().take(147).collect();
            format!("{}...", prefix)
        } else {
            joined_ops
        };
        let p_part = prune_summary.unwrap_or_else(|| format!("ops_count={}", raw_ops.len()));
        let r_part = deep_calc::format_rolling_status(&ws);
        let detail = format!(
            "status={}|{}|ops=[{}]|{}",
            if has_err { "ERR" } else { "OK" },
            p_part,
            ops_clip,
            r_part
        );
        let _ = deep_batch_pruner::append_progress_log_entry(&ws, "sc_top_runs", ev, &detail);
    }

    if let Some(nf) = notes_file {
        let _ = sae::sc_neural_note(&format!("save {}", nf));
    }

    for l in &out_lines {
        println!("{}", l);
    }
    if has_err { 1 } else { 0 }
}

fn run_smoke_test() -> ExitCode {
    let sample = "T:580p;; E:fps_ms(480,270,120);; W:morton2(12,7);; P:grid(256,256,16);; S:game580p";
    let ops = split_batch_ops(sample);
    if ops.len() != 5 {
        eprintln!("SC TOP RUNS SMOKE FAIL: op split={}", ops.len());
        return ExitCode::from(1);
    }
    let s580 = scaffold_template("game580p", 0);
    if !s580.contains("std/lighting") || !s580.contains("std/physics") {
        eprintln!("SC TOP RUNS SMOKE FAIL: scaffold game580p got {}", s580);
        return ExitCode::from(1);
    }
    if Path::new("stdlib/physics.sclib").exists() {
        let lp = lookup_stdlib_recipes("physics", 0);
        if !lp.contains("push_circle_2d") {
            eprintln!("SC TOP RUNS SMOKE FAIL: L:physics got {}", lp);
            return ExitCode::from(1);
        }
    }
    let r_line = eval_verify_or_run("@mem(256KB);@cache(4KB);@call(4KB);fn main()->i64{print(2+3*4);return 7;}", true, 3);
    if !r_line.contains("|R|OK|out=14|ret=7|") {
        eprintln!("SC TOP RUNS SMOKE FAIL: vm run got {}", r_line);
        return ExitCode::from(1);
    }
    let e_res = sae::sc_top_batch("E:x=10; E:x*3+5; T:600p; W:(0xF0 & 0x3C) << 2; P:sdf(64,64); N:sq(1..10); N:tune(4,64); A:bt(0..7); A:tb(0..7); A:bbt(0..9); A:btb(0..10); A:swar(17,29); A:btb64(37); K:reset; K:add pow2_bonus 0.45 0.9,0.8,0.6,1.0 pow2; D:par bits=10 L0[0: a=18, emit(best_s=a, junk=999, score=nscore(0.9,0.8,0.6,1.0)) -> cjump(1, stop); 1: emit(routed=1) -> stop] L1[0: a=3, emit(best_s=a, score=0.35) -> goto(0, 1)]; D:in(@prev) use(s=best_s) L0[0: outv=s*2, emit(outv=outv, score=1.0)]");
    if !e_res.contains("1|ok|35")
        || !e_res.contains("|N|sq|biject=OK|1:(1,1);2:(1,3)")
        || !e_res.contains("|N|tune|a_max=4|b_max=64|s_opt=18|")
        || !e_res.contains("|A|bt|biject=OK|0:0;1:1;2:10;3:11;4:20;5:21;6:100;7:101")
        || !e_res.contains("|A|tb|biject=OK|0:0;1:1;2:2;3:10;4:11;5:12;6:100;7:101")
        || !e_res.contains("|A|bbt|biject=OK|0:;1:1;2:2;3:11;4:12;5:21;6:22;7:31;8:32;9:111")
        || !e_res.contains("|A|btb|biject=OK|0:;1:1;2:2;3:3;4:11;5:12;6:13;7:21;8:22;9:23;10:111")
        || !e_res.contains("|A|swar|a=17|b=29|")
        || !e_res.contains("|A|btb64|leaves=37|")
        || !e_res.contains("|D|DV1{")
        || !e_res.contains("outv=36")
        || !e_res.contains("ignored=")
    {
        eprintln!("SC TOP RUNS SMOKE FAIL: eval batch got {}", e_res);
        return ExitCode::from(1);
    }
    let _ = sae::sc_neural_note("reset");
    let gk4 = sae::sc_graph_solve("preset=k4");
    let gk4b = sae::sc_graph_solve("preset=k4_bridge");
    let gk5 = sae::sc_graph_solve("preset=k5");
    if sae::sc_graph_get(&gk4, "ok") != "true"
        || sae::sc_graph_get(&gk4, "bipartite_ok") != "true"
        || sae::sc_graph_get(&gk4, "wave_conflicts") != "0"
        || sae::sc_graph_get(&gk4b, "ok") != "true"
        || sae::sc_graph_get(&gk4b, "deductions") == "0"
        || sae::sc_graph_get(&gk5, "ok") != "false"
        || sae::sc_graph_get(&gk5, "conflict_core") != "k5_pigeonhole"
    {
        eprintln!("SC TOP RUNS SMOKE FAIL: graph D2C-1 check failed: {} / {} / {}", gk4, gk4b, gk5);
        return ExitCode::from(1);
    }
    let t_hd = sae::sc_top_batch("T:hd_game; T:app_pro; T:hyp_focal");
    if !t_hd.contains("640x360_denoise_fxaa_catrom") || !t_hd.contains("sqlite=and_or_like_agg") || !t_hd.contains("poincare_lorentz_confocal") {
        eprintln!("SC TOP RUNS SMOKE FAIL: T:hd_game/app_pro/hyp_focal got {}", t_hd);
        return ExitCode::from(1);
    }
    let y_con = sae::sc_hyp_eval("conic(1.0,1.0,0.0)");
    let y_br = sae::sc_hyp_eval("bridge(4,-1.0,1.0,1.2,-0.6,0.4,0.8)");
    let y_mob = sae::sc_hyp_eval("mobius(0.5,0.3,0.1,-0.2,0.4)");
    let y_conf = sae::sc_hyp_eval("confocal(1.0,1.5,0.8)");
    let y_poly = sae::sc_hyp_eval("poly(6,17,1.4,1.0)");
    let y_pt = sae::sc_hyp_eval("poly_tune(4,64,1.5,1.0)");
    let y_cm = sae::sc_hyp_eval("cammath(60,60,1,0)");
    if sae::sc_hyp_get(&y_con, "regime") != "parabolic_transition"
        || sae::sc_hyp_get(&y_br, "ok") != "true"
        || sae::sc_hyp_get(&y_mob, "ok") != "true"
        || sae::sc_hyp_get(&y_conf, "ok") != "true"
        || sae::sc_hyp_get(&y_poly, "roundtrip_ok") != "true"
        || sae::sc_hyp_get(&y_poly, "n_inv") != "17"
        || sae::sc_hyp_get(&y_pt, "biject") != "OK"
        || sae::sc_hyp_get(&y_cm, "steer_dot") != "1.000"
        || sae::sc_hyp_get(&y_cm, "nose_dot") != "1.000"
    {
        eprintln!("SC TOP RUNS SMOKE FAIL: Y: hyp_focal failed: {} / {} / {} / {} / {} / {} / {}", y_con, y_br, y_mob, y_conf, y_poly, y_pt, y_cm);
        return ExitCode::from(1);
    }
    let y_gl = audit_or_eval_glome("e=1.35,a=0.7,b=0.4,r=1.0", 0);
    let y_hf = eval_hyperfocal_3d4d_study("r=2.5,e=1.45", 0);
    let y_hft = audit_or_eval_hftspline("e=1.35,f=1.45,tj=0.5,u=0.35", 0);
    let y_hfj = eval_hf_mesh_join_rs("mode=all,e=1.35,f=1.45,tj=0.50,flare=0.65,fillet=0.28,r_host=0.85,r_child=0.24,angle=45,rings=24", 0);
    let y_hfd = eval_or_audit_hfdyn("e=1.35,f=1.45,dt=0.008,stiff=18.0,bend=3.5,damp=0.985,k=6.0,disp=0.08,za=1.0,zb=1.6,sep=0.25,res=24", 0);
    let y_hfs = eval_or_audit_hfsubdiv("e=1.25,f=1.55,levels=2,val=5,crease=0.35", 0);
    let y_hfv = eval_or_audit_hfvision("audit", 0);
    let y_lo = audit_lighting_hyperfocal("rough=0.35,curv=1.8,focus=1.45,seam=0.5,ecc=1.35", 0);
    let y_mf = audit_or_eval_multifocal("e1=0.65,e2=1.00,e3=1.65,k=-0.85,f=1.35", 0);
    if !y_gl.contains("|Y|GLOME|OK|") || !y_hf.contains("|Y|HF_STUDY|OK|") || !y_hft.contains("|Y|HFTSPLINE|OK|") || !y_hfj.contains("|Y|HFJOIN|OK|") || !y_hfd.contains("|Y|HFDYN|OK|") || !y_hfs.contains("|Y|HFSUBDIV|OK|") || !y_hfv.contains("|Y|HFVISION|OK|") || !y_lo.contains("|Y|LIGHT_OPT|OK|") || !y_mf.contains("|Y|MULTIFOCAL|OK|") {
        eprintln!("SC TOP RUNS SMOKE FAIL: Y:glome/hf_study/hftspline/hfjoin/hfdyn/hfsubdiv/light_opt/multifocal got {} | {} | {} | {} | {} | {} | {} | {}", y_gl, y_hf, y_hft, y_hfj, y_hfd, y_hfs, y_lo, y_mf);
        return ExitCode::from(1);
    }
    if Path::new("games/zen_hoverkart.sc").exists() {
        let cur_line = audit_curved_graphics("games/zen_hoverkart.sc", "curved", 0);
        if !cur_line.contains("|Y|CURVED|OK|") || !cur_line.contains("tear_issues=0|clip_issues=0") {
            eprintln!("SC TOP RUNS SMOKE FAIL: Y:curved(zen_hoverkart) got {}", cur_line);
            return ExitCode::from(1);
        }
    }
    if Path::new("games/clover_glen.sc").exists() {
        let tune_line = audit_curved_tune("games/clover_glen.sc", "tune", 0);
        let bounds_line = audit_curved_tune("games/clover_glen.sc", "bounds", 0);
        let perf_line = audit_curved_tune("games/clover_glen.sc", "perf", 0);
        if !tune_line.contains("|Y|TUNE|OK|") || !bounds_line.contains("|Y|BOUNDS|OK|") || !perf_line.contains("|Y|PERF|OK|") {
            eprintln!("SC TOP RUNS SMOKE FAIL: Y:tune/bounds/perf(clover_glen) got {} | {} | {}", tune_line, bounds_line, perf_line);
            return ExitCode::from(1);
        }
    }
    if Path::new("games/clover_glen_meadow.bmp").exists() {
        let vis_line = audit_curved_visual("games/clover_glen_meadow.bmp", 0);
        if !vis_line.contains("|Y|VISUAL|OK|") {
            eprintln!("SC TOP RUNS SMOKE FAIL: Y:visual(clover_glen_meadow) got {}", vis_line);
            return ExitCode::from(1);
        }
    }
    let s_sci = scaffold_template("sci_window", 0);
    let s_app = scaffold_template("practical_app", 0);
    let s_hyp = scaffold_template("hyp_focal", 0);
    let s_fc = scaffold_template("fractal_compress", 0);
    if !s_sci.contains("rk4_pendulum_step") || !s_app.contains("db_query") || !s_hyp.contains("std/hyperbolic") || !s_fc.contains("std/fractal") {
        eprintln!("SC TOP RUNS SMOKE FAIL: S:sci_window/practical_app/hyp_focal/fractal_compress");
        return ExitCode::from(1);
    }
    let p_ext = sae::sc_top_batch("P:fractal(64,64,8,3); P:hyperfocal(640,360,1.45,1.0); P:adaptive(game,256); P:schemes(sci_wave); P:proc(terrain,512,512,6); P:bench; P:dws(256,8,4); P:novelty(64,6,3)");
    if !p_ext.contains("|P|fractal|OK|")
        || !p_ext.contains("|P|hyperfocal|OK|")
        || !p_ext.contains("|P|adaptive|OK|")
        || !p_ext.contains("|P|schemes|OK|")
        || !p_ext.contains("lossless_ok=true")
        || !p_ext.contains("|P|proc|OK|")
        || !p_ext.contains("|P|bench|OK|")
        || !p_ext.contains("|P|dws|OK|")
        || !p_ext.contains("|P|novelty|OK|")
    {
        eprintln!("SC TOP RUNS SMOKE FAIL: P: fractal/hyperfocal/adaptive/schemes/proc/bench got {}", p_ext);
        return ExitCode::from(1);
    }
    let db_p = format!("target/sc_top_runs_sql_{}.sqlite", std::process::id());
    let _ = fs::remove_file(&db_p);
    let _ = sae::sc_sql_exec(&db_p, "CREATE TABLE items (id INTEGER, tag TEXT, amt INTEGER)");
    let _ = sae::sc_sql_exec(&db_p, "INSERT INTO items (id, tag, amt) VALUES (1, 'alpha_core', 10)");
    let _ = sae::sc_sql_exec(&db_p, "INSERT INTO items (id, tag, amt) VALUES (2, 'beta_ui', 25)");
    let _ = sae::sc_sql_exec(&db_p, "INSERT INTO items (id, tag, amt) VALUES (3, 'alpha_hd', 40)");
    let q_like = sae::sc_sql_query(&db_p, "SELECT id, tag FROM items WHERE tag LIKE 'alpha%' AND amt > 15 OR id = 2 ORDER BY id DESC");
    let q_agg = sae::sc_sql_query(&db_p, "SELECT COUNT(*), SUM(amt) FROM items WHERE tag LIKE '%alpha%'");
    let _ = fs::remove_file(&db_p);
    if !q_like.contains("\"id\":\"3\"") || !q_like.contains("\"id\":\"2\"") || q_like.contains("\"id\":\"1\"")
        || !q_agg.contains("\"COUNT(*)\":\"2\"") || !q_agg.contains("\"SUM(amt)\":\"50\"")
    {
        eprintln!("SC TOP RUNS SMOKE FAIL: sqlite WHERE/agg failed: {} | {}", q_like, q_agg);
        return ExitCode::from(1);
    }
    if Path::new("examples/21_hyperbolic_focal_lab.sc").exists() {
        let o_line = audit_opt("examples/21_hyperbolic_focal_lab.sc", 0);
        if !o_line.contains("|O|OK|") {
            eprintln!("SC TOP RUNS SMOKE FAIL: O:21_hyperbolic_focal_lab got {}", o_line);
            return ExitCode::from(1);
        }
    }
    let hs150 = sae::sc_sat_solve("preset=rand150");
    let hs_php = sae::sc_sat_solve("preset=php6");
    let hs_k4 = sae::sc_sat_solve("preset=k4_unsat");
    if sae::sc_sat_get(&hs150, "verdict") != "SAT"
        || sae::sc_sat_get(&hs150, "verified") != "639"
        || sae::sc_sat_get(&hs_php, "verdict") != "UNSAT"
        || sae::sc_sat_get(&hs_k4, "verdict") != "UNSAT"
    {
        eprintln!("SC TOP RUNS SMOKE FAIL: Z:hypersat failed: {} | {} | {}", hs150, hs_php, hs_k4);
        return ExitCode::from(1);
    }
    let s_sat = scaffold_template("sat_app", 0);
    if !s_sat.contains("std/sat") || !s_sat.contains("sat_solve") {
        eprintln!("SC TOP RUNS SMOKE FAIL: S:sat_app");
        return ExitCode::from(1);
    }
    let c3_pet = sae::sc_color3_solve("preset=petersen");
    let c3_k5 = sae::sc_color3_solve("preset=k5");
    let c3_m4 = sae::sc_color3_solve("preset=mycielski4");
    let c3_200 = sae::sc_color3_solve("preset=nonplanar_200");
    if sae::sc_color3_get(&c3_pet, "verdict") != "COLORABLE"
        || sae::sc_color3_get(&c3_pet, "nonplanar") != "true"
        || sae::sc_color3_get(&c3_k5, "verdict") != "UNSAT"
        || sae::sc_color3_get(&c3_m4, "verdict") != "UNSAT"
        || sae::sc_color3_get(&c3_200, "verdict") != "COLORABLE"
        || sae::sc_color3_get(&c3_200, "verified") != sae::sc_color3_get(&c3_200, "m")
    {
        eprintln!("SC TOP RUNS SMOKE FAIL: C3:color3 failed: {} | {} | {} | {}", c3_pet, c3_k5, c3_m4, c3_200);
        return ExitCode::from(1);
    }
    let s_c3 = scaffold_template("color3_app", 0);
    if !s_c3.contains("std/color3") || !s_c3.contains("color3_preset") {
        eprintln!("SC TOP RUNS SMOKE FAIL: S:color3_app");
        return ExitCode::from(1);
    }
    let cs150 = sae::sc_sat_via_color3("preset=rand150");
    let cs_xor = sae::sc_sat_via_color3("preset=xor120");
    let cs_php = sae::sc_sat_via_color3("preset=php6");
    if sae::sc_color3_get(&cs150, "verdict") != "SAT"
        || sae::sc_color3_get(&cs150, "verified_clauses") != "639"
        || sae::sc_color3_get(&cs150, "verified_edges") != sae::sc_color3_get(&cs150, "graph_m")
        || sae::sc_color3_get(&cs_xor, "verdict") != "SAT"
        || sae::sc_color3_get(&cs_xor, "verified_edges") != sae::sc_color3_get(&cs_xor, "graph_m")
        || sae::sc_color3_get(&cs_php, "verdict") != "UNSAT"
    {
        eprintln!("SC TOP RUNS SMOKE FAIL: C3:sat failed: {} | {} | {}", cs150, cs_xor, cs_php);
        return ExitCode::from(1);
    }
    if Path::new("games/tracer_2035.html").exists() {
        let h_chk = audit_html_port("games/tracer_2035.html", 0);
        if !h_chk.contains("score=100|") || !h_chk.contains("|notes=clean") {
            eprintln!("SC TOP RUNS SMOKE FAIL: Y:html_audit: {}", h_chk);
            return ExitCode::from(1);
        }
        let h_all = audit_html_port("all", 0);
        if !h_all.contains("|Y|HTML_AUDIT|SUMMARY|scope=all|") {
            eprintln!("SC TOP RUNS SMOKE FAIL: Y:html_audit(all): {}", h_all);
            return ExitCode::from(1);
        }
    }
    let mut u_cache: Option<(Vec<msop_planner::ScFileMetrics>, usize)> = None;
    let (e_scan, u_scan) = dispatch_msop_u("scan(fast)", &mut u_cache, 0);
    let (e_graph, u_graph) = dispatch_msop_u("graph(impact=ecstatica_engine,sae_runtime)", &mut u_cache, 1);
    let (e_plan, u_plan) = dispatch_msop_u("plan(budget=5,mode=fast)", &mut u_cache, 2);
    let (e_sw_f, u_sw_f) = dispatch_msop_u("sweep(fiber)", &mut u_cache, 3);
    let (e_sw_s, u_sw_s) = dispatch_msop_u("sweep(sae)", &mut u_cache, 4);
    let snap_tmp = format!("target/msop_smoke_{}.txt", std::process::id());
    let (e_snap, u_snap) = dispatch_msop_u(&format!("snap(save={},mode=fast)", snap_tmp), &mut u_cache, 5);
    let (e_diff, u_diff) = dispatch_msop_u(&format!("diff(base={},mode=fast)", snap_tmp), &mut u_cache, 6);
    let _ = fs::remove_file(&snap_tmp);
    let (e_deep, u_deep) = dispatch_msop_u("deep(status)", &mut u_cache, 7);
    let (e_ecc, u_ecc) = dispatch_msop_u("eccentricity(top=3)", &mut u_cache, 8);
    let (e_jrn, u_jrn) = dispatch_msop_u("journal(status)", &mut u_cache, 9);
    let (e_camp, u_camp) = dispatch_msop_u("campaign(status)", &mut u_cache, 10);
    let (e_res, u_res) = dispatch_msop_u("results(status)", &mut u_cache, 11);
    let (e_lm4s, u_lm4s) = dispatch_msop_u("lm4(status)", &mut u_cache, 12);
    let (e_lm4b, u_lm4b) = dispatch_msop_u("lm4(bench)", &mut u_cache, 13);
    let (e_wb, u_wb) = dispatch_msop_u("brew(status)", &mut u_cache, 14);
    if e_scan || e_graph || e_plan || e_sw_f || e_sw_s || e_snap || e_diff || e_deep || e_ecc || e_jrn || e_camp || e_res || e_lm4s || e_lm4b || e_wb
        || !u_scan.contains("|U|SCAN|mode=fast|")
        || !u_scan.contains("|U|SUB|engine|")
        || !u_graph.contains("|U|GRAPH|seeds=[ecstatica_engine,sae_runtime]|")
        || !u_plan.contains("|U|PLAN|focus=all|")
        || !u_sw_f.contains("|U|MSOP|SWEEP|fiber|")
        || !u_sw_s.contains("|U|MSOP|SWEEP|sae|")
        || !u_snap.contains("|U|SNAP|OK|")
        || !u_diff.contains("|U|MSOP|DIFF|verdict=")
        || !u_deep.contains("|U|DEEP|OK|")
        || !u_ecc.contains("|U|ECC|OK|")
        || !u_jrn.contains("|U|JOURNAL|OK|")
        || !u_camp.contains("|U|CAMPAIGN|OK|")
        || !u_res.contains("|U|RESULTS|OK|")
        || !u_lm4s.contains("|U|LM4|OK|")
        || !u_lm4b.contains("|U|LM4_BENCH|OK|")
        || !u_wb.contains("|U|WORK_BREW|OK|")
    {
        eprintln!(
            "SC TOP RUNS SMOKE FAIL: U: checks failed: {} / {} / {} / {} / {} / {} / {} / {} / {} / {} / {} / {} / {} / {} / {}",
            u_scan, u_graph, u_plan, u_sw_f, u_sw_s, u_snap, u_diff, u_deep, u_ecc, u_jrn, u_camp, u_res, u_lm4s, u_lm4b, u_wb
        );
        return ExitCode::from(1);
    }
    let _ = PathBuf::from(".");
    let _ = DiagFormat::Line;
    println!("SC TOP RUNS SMOKE TEST OK");
    ExitCode::SUCCESS
}

fn paren_balance(s: &str) -> i32 {
    s.bytes().fold(0i32, |b, ch| match ch {
        b'(' => b + 1,
        b')' => b - 1,
        _ => b,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Ok(cwd) = env::current_dir() {
        stackc_lm::deep_rwkv7_bt2r_runner::ensure_rwkv7_native_hook_registered(&cwd);
    }
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_sc_top_runs_usage();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--smoke-test") {
        return run_smoke_test();
    }
    let mut batch_src = String::new();
    let mut notes_file: Option<String> = None;
    let mut prune_mode = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prune" | "--deep-assess" => prune_mode = true,
            "-q" | "--quiet" => {}
            "--notes" if i + 1 < args.len() => {
                i += 1;
                notes_file = Some(args[i].clone());
            }
            "-e" | "--eval" | "--batch" if i + 1 < args.len() => {
                i += 1;
                batch_src = args[i].clone();
                while paren_balance(&batch_src) > 0 && i + 1 < args.len() {
                    i += 1;
                    batch_src.push(' ');
                    batch_src.push_str(&args[i]);
                }
            }
            "--file" if i + 1 < args.len() => {
                i += 1;
                match fs::read_to_string(&args[i]) {
                    Ok(s) => batch_src = s,
                    Err(e) => {
                        eprintln!("ERR: cannot read {}: {}", args[i], e);
                        return ExitCode::from(1);
                    }
                }
            }
            "--stdin" => {
                let mut buf = String::new();
                if io::stdin().read_to_string(&mut buf).is_ok() {
                    batch_src = buf;
                }
            }
            other if !other.starts_with('-') && batch_src.is_empty() => {
                batch_src = other.to_string();
                while paren_balance(&batch_src) > 0 && i + 1 < args.len() {
                    i += 1;
                    batch_src.push(' ');
                    batch_src.push_str(&args[i]);
                }
            }
            _ => {}
        }
        i += 1;
    }
    if batch_src.is_empty() {
        print_sc_top_runs_usage();
        return ExitCode::from(1);
    }
    let rc = run_batch(&batch_src, notes_file.as_deref(), prune_mode);
    if rc == 0 { ExitCode::SUCCESS } else { ExitCode::from(rc as u8) }
}
