//! Passes 5 & 6: SC-IR, C11, and Componentized Library code generation (Rust & WGSL backends live in `codegen_rust` and `codegen_wgsl`).

use std::collections::HashSet;

use crate::ast::*;
use crate::telemetry::CompileReport;
use crate::tokens::{default_type_size, infer_preset_type};

// ---------------------------------------------------------------------------
// 1. Cache-Pipe SSA Intermediate Representation (SC-IR v1.0)
// ---------------------------------------------------------------------------

pub fn emit_sc_ir(program: &Program, report: &CompileReport) -> String {
    let mut lines = vec![
        "; stackC Cache-Pipe IR (SC-IR v1.0)".to_string(),
        format!(
            "; @mem={}B @cache={}B @call={}B stacks={}",
            program.mem_cap, program.cache_cap, program.call_cap, program.stacks.len()
        ),
        format!(
            "; verified_peaks: mem={}B cache={}B call={}B locks={} gpu_kernels={} simd_ops={} fma_ops={} warp_eff={:.2}",
            report.mem_peak, report.cache_peak, report.call_peak, report.locks,
            report.gpu_kernels, report.simd_ops, report.fma_ops, report.warp_eff
        ),
        String::new(),
    ];
    for sd in &program.stacks {
        lines.push(format!("; @stack {} mem={}B cache={:?}B gc={}", sd.name, sd.mem_bytes, sd.cache_bytes, sd.gc_mode));
    }
    if let Some(ref res) = report.component_resolution {
        for alias in &res.module_order {
            if let Some(m) = res.modules.get(alias) {
                lines.push(format!(
                    "; @components {} ({}): picked={:?} pruned={:?} saved_icache={}B",
                    alias, m.manifest_placement, m.picked, m.pruned, m.icache_saved_b
                ));
            }
        }
        lines.push(String::new());
    }

    let mut reg_counter = 0usize;
    let mut next_reg = || -> String {
        reg_counter += 1;
        format!("%r{}", reg_counter)
    };

    fn lower_expr(e: &Expr, indent: &str, lines: &mut Vec<String>, next_reg: &mut dyn FnMut() -> String) -> String {
        match e {
            Expr::Int { val, .. } => val.to_string(),
            Expr::Float { val, .. } => format!("{:?}", val),
            Expr::Bool { val, .. } => val.to_string(),
            Expr::Str { val, .. } => format!("{:?}", val),
            Expr::VarRef { name, .. } => format!("%{}", name),
            Expr::Pipe { target, .. } => {
                let src = lower_expr(target, indent, lines, next_reg);
                let r = next_reg();
                lines.push(format!("{}{} = PIPE_STREAM {}  ; direct @cache -> ALU pipe", indent, r, src));
                r
            }
            Expr::BinOp { op, left, right, .. } => {
                let lr = lower_expr(left, indent, lines, next_reg);
                let rr = lower_expr(right, indent, lines, next_reg);
                let r = next_reg();
                lines.push(format!("{}{} = ALU_OP '{}' {}, {}", indent, r, op, lr, rr));
                r
            }
            Expr::UnaryOp { op, operand, .. } => {
                let xr = lower_expr(operand, indent, lines, next_reg);
                let r = next_reg();
                lines.push(format!("{}{} = UNARY '{}' {}", indent, r, op, xr));
                r
            }
            Expr::ListLit { elements, .. } => {
                let elems: Vec<String> = elements.iter().map(|x| lower_expr(x, indent, lines, next_reg)).collect();
                let r = next_reg();
                lines.push(format!("{}{} = STACK_LIST_INIT [{}]", indent, r, elems.join(", ")));
                r
            }
            Expr::VecLit { elements, .. } => {
                let elems: Vec<String> = elements.iter().map(|x| lower_expr(x, indent, lines, next_reg)).collect();
                let r = next_reg();
                lines.push(format!("{}{} = SIMD_VEC4_PACK ({})", indent, r, elems.join(", ")));
                r
            }
            Expr::MatLit { rows, cols, .. } => {
                let rr = lower_expr(rows, indent, lines, next_reg);
                let cr = lower_expr(cols, indent, lines, next_reg);
                let r = next_reg();
                lines.push(format!("{}{} = STACK_MAT_INIT ({}, {})", indent, r, rr, cr));
                r
            }
            Expr::Index { target, index, .. } => {
                let tr = lower_expr(target, indent, lines, next_reg);
                let ir = lower_expr(index, indent, lines, next_reg);
                let r = next_reg();
                lines.push(format!("{}{} = LOAD_IDX {}[{}]", indent, r, tr, ir));
                r
            }
            Expr::Slice { target, start, end, .. } => {
                let tr = lower_expr(target, indent, lines, next_reg);
                let sr = lower_expr(start, indent, lines, next_reg);
                let er = lower_expr(end, indent, lines, next_reg);
                let r = next_reg();
                lines.push(format!("{}{} = SLICE_VIEW {}[{}..{}]", indent, r, tr, sr, er));
                r
            }
            Expr::Call { name, args, .. } => {
                let args_s: Vec<String> = args.iter().map(|a| lower_expr(a, indent, lines, next_reg)).collect();
                let r = next_reg();
                lines.push(format!("{}{} = CALL_STACK_PUSH @{}({})", indent, r, name, args_s.join(", ")));
                r
            }
            Expr::MethodCall { target, method, args, .. } => {
                let args_s: Vec<String> = args.iter().map(|a| lower_expr(a, indent, lines, next_reg)).collect();
                let r = next_reg();
                lines.push(format!("{}{} = CALL_METHOD {}.{}({})", indent, r, target, method, args_s.join(", ")));
                r
            }
            Expr::FieldAccess { target, field, .. } => {
                let tr = lower_expr(target, indent, lines, next_reg);
                let r = next_reg();
                lines.push(format!("{}{} = FIELD_SWIZZLE {}.{}", indent, r, tr, field));
                r
            }
            Expr::RegionExpr { body, cache_budget, wipe, .. } => {
                let cb = cache_budget.map(|b| format!("{}B", b)).unwrap_or_else(|| "inherit".into());
                lines.push(format!("{}REGION_ENTER @cache={} wipe={}", indent, cb, wipe));
                let sub_ind = format!("{}  ", indent);
                for st in body {
                    lower_stmt(st, &sub_ind, lines, next_reg);
                }
                lines.push(format!("{}REGION_WIPE_EXIT  ; SP <- SP0", indent));
                "%region_yield".into()
            }
        }
    }

    fn lower_stmt(st: &Stmt, indent: &str, lines: &mut Vec<String>, next_reg: &mut dyn FnMut() -> String) {
        match st {
            Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, explicit_type, .. } => {
                let ptype = explicit_type
                    .as_deref()
                    .or_else(|| infer_preset_type(name))
                    .unwrap_or("f64");
                let sz = default_type_size(ptype, *capacity, *cap2);
                let vr = lower_expr(value, indent, lines, next_reg);
                let tier = if *in_shared { "@shared" } else if *in_cache { "@cache" } else { "@mem" };
                lines.push(format!("{}MEM_ALLOC %{} : {} ({}B) -> {}", indent, name, ptype, sz, tier));
                lines.push(format!("{}STORE %{} {} {}", indent, name, op, vr));
            }
            Stmt::IndexAssign { target, index, value, op, .. } => {
                let ir = lower_expr(index, indent, lines, next_reg);
                let vr = lower_expr(value, indent, lines, next_reg);
                lines.push(format!("{}STORE_IDX %{}[{}] {} {}", indent, target, ir, op, vr));
            }
            Stmt::Clear { targets, .. } => {
                for t in targets {
                    match t {
                        ClearTarget::Var { name, .. } => lines.push(format!("{}CLEAR_RECLAIM %{}", indent, name)),
                        ClearTarget::Wildcard { pattern, .. } => lines.push(format!("{}CLEAR_WILDCARD '{}'", indent, pattern)),
                        ClearTarget::Range { prefix, start, end, .. } => {
                            lines.push(format!("{}CLEAR_RANGE '{}[{}..{}]'", indent, prefix, start, end));
                        }
                        ClearTarget::ListSlice { name, start, end, .. } => {
                            let s = lower_expr(start, indent, lines, next_reg);
                            let e = lower_expr(end, indent, lines, next_reg);
                            lines.push(format!("{}CLEAR_LIST_COMPACT %{}[{}..{}]", indent, name, s, e));
                        }
                        ClearTarget::ListMethod { name, method, arg, .. } => {
                            let a = lower_expr(arg, indent, lines, next_reg);
                            lines.push(format!("{}CLEAR_LIST_{} %{}({})", indent, method.to_ascii_uppercase(), name, a));
                        }
                        ClearTarget::Stack { name, .. } => {
                            lines.push(format!("{}CLEAR_STACK @{}", indent, name));
                        }
                    }
                }
            }
            Stmt::Cache { op, target, slot, .. } => {
                let op_name = match op.as_str() {
                    "pin" => "CACHE_PIN",
                    "prefetch" => "CACHE_PREFETCH",
                    "flush" => "CACHE_FLUSH",
                    _ => "CACHE_EVICT",
                };
                let tr = lower_expr(target, indent, lines, next_reg);
                lines.push(format!("{}{} {} slot={:?}", indent, op_name, tr, slot));
            }
            Stmt::Region { body, cache_budget, wipe, .. } => {
                let cb = cache_budget.map(|b| format!("{}B", b)).unwrap_or_else(|| "inherit".into());
                lines.push(format!("{}REGION_ENTER @cache={} wipe={}", indent, cb, wipe));
                let sub_ind = format!("{}  ", indent);
                for sub in body {
                    lower_stmt(sub, &sub_ind, lines, next_reg);
                }
                lines.push(format!("{}REGION_WIPE_EXIT  ; SP <- SP0", indent));
            }
            Stmt::ParBlock { tasks, .. } => {
                lines.push(format!("{}PAR_BARRIER_BEGIN  ; lock_free=true locks=0", indent));
                for (idx, task) in tasks.iter().enumerate() {
                    let args_s: Vec<String> = task
                        .args
                        .iter()
                        .map(|a| format!("{} {}", a.mode, lower_expr(&a.expr, indent, lines, next_reg)))
                        .collect();
                    lines.push(format!("{}  PAR_SPAWN_LOCKFREE lane={} @{}({})", indent, idx, task.callee, args_s.join(", ")));
                }
                lines.push(format!("{}PAR_JOIN_REDUCE_ALL", indent));
            }
            Stmt::ParOver { source, chunk_size, slice_var, body, .. } => {
                let cs = lower_expr(chunk_size, indent, lines, next_reg);
                lines.push(format!("{}PAR_OVER_CHUNK %{} chunk={} as %{}", indent, source, cs, slice_var));
                let sub_ind = format!("{}  ", indent);
                for sub in body {
                    lower_stmt(sub, &sub_ind, lines, next_reg);
                }
                lines.push(format!("{}PAR_OVER_END", indent));
            }
            Stmt::Spawn { handle_var, call, .. } => {
                let args_s: Vec<String> = call
                    .args
                    .iter()
                    .map(|a| format!("{} {}", a.mode, lower_expr(&a.expr, indent, lines, next_reg)))
                    .collect();
                lines.push(format!("{}%{} = SPAWN_LOCKFREE @{}({})", indent, handle_var, call.callee, args_s.join(", ")));
            }
            Stmt::Join { handles, .. } => {
                let hs: Vec<String> = handles.iter().map(|h| format!("%{}", h)).collect();
                lines.push(format!("{}JOIN_HANDLES {}", indent, hs.join(", ")));
            }
            Stmt::Dispatch { kernel, width, height, args, .. } => {
                let wr = lower_expr(width, indent, lines, next_reg);
                let hr = lower_expr(height, indent, lines, next_reg);
                let args_s: Vec<String> = args
                    .iter()
                    .map(|a| format!("{} {}", a.mode, lower_expr(&a.expr, indent, lines, next_reg)))
                    .collect();
                lines.push(format!(
                    "{}GPU_DISPATCH @{} grid=({}, {}) args=({})",
                    indent, kernel, wr, hr, args_s.join(", ")
                ));
            }
            Stmt::For { var, start, end, body, .. } => {
                let sr = lower_expr(start, indent, lines, next_reg);
                let er = lower_expr(end, indent, lines, next_reg);
                lines.push(format!("{}FOR %{} in {}..{}", indent, var, sr, er));
                let sub_ind = format!("{}  ", indent);
                for sub in body {
                    lower_stmt(sub, &sub_ind, lines, next_reg);
                }
                lines.push(format!("{}END_FOR", indent));
            }
            Stmt::While { bound, body, .. } => {
                lines.push(format!("{}WHILE @bound({:?})", indent, bound));
                let sub_ind = format!("{}  ", indent);
                for sub in body {
                    lower_stmt(sub, &sub_ind, lines, next_reg);
                }
                lines.push(format!("{}END_WHILE", indent));
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                let cr = lower_expr(cond, indent, lines, next_reg);
                lines.push(format!("{}IF {}", indent, cr));
                let sub_ind = format!("{}  ", indent);
                for sub in then_body {
                    lower_stmt(sub, &sub_ind, lines, next_reg);
                }
                if !else_body.is_empty() {
                    lines.push(format!("{}ELSE", indent));
                    for sub in else_body {
                        lower_stmt(sub, &sub_ind, lines, next_reg);
                    }
                }
                lines.push(format!("{}END_IF", indent));
            }
            Stmt::Switch { expr, mode, width, cases, default_body, .. } => {
                let sr = lower_expr(expr, indent, lines, next_reg);
                lines.push(format!("{}SWITCH @{}({:?}) {}", indent, mode, width, sr));
                let sub_ind = format!("{}  ", indent);
                for cs in cases {
                    let ps: Vec<String> = cs.patterns.iter().map(|&(a, b)| match b {
                        Some(h) => format!("{}..{}", a, h),
                        None => a.to_string(),
                    }).collect();
                    lines.push(format!("{}CASE {}", indent, ps.join(",")));
                    for sub in &cs.body {
                        lower_stmt(sub, &sub_ind, lines, next_reg);
                    }
                }
                if !default_body.is_empty() {
                    lines.push(format!("{}DEFAULT", indent));
                    for sub in default_body {
                        lower_stmt(sub, &sub_ind, lines, next_reg);
                    }
                }
                lines.push(format!("{}END_SWITCH", indent));
            }
            Stmt::Return { value, .. } => {
                let val = value
                    .as_ref()
                    .map(|v| lower_expr(v, indent, lines, next_reg))
                    .unwrap_or_else(|| "void".into());
                lines.push(format!("{}CALL_STACK_POP_RET {}", indent, val));
            }
            Stmt::Yield { value, .. } => {
                let v = lower_expr(value, indent, lines, next_reg);
                lines.push(format!("{}REGION_YIELD {}", indent, v));
            }
            Stmt::Break { .. } => lines.push(format!("{}BR_BREAK", indent)),
            Stmt::Continue { .. } => lines.push(format!("{}BR_CONTINUE", indent)),
            Stmt::ExprStmt { expr, .. } => {
                lower_expr(expr, indent, lines, next_reg);
            }
        }
    }

    for f in &program.functions {
        let kind = if f.is_functio { "functio" } else { "fn" };
        let mut attrs = Vec::new();
        if let Some((wx, wy)) = f.gpu_workgroup {
            attrs.push(format!("@gpu({}, {})", wx, wy));
        }
        if let Some(sb) = f.shared_budget {
            attrs.push(format!("@shared({}B)", sb));
        }
        if let Some(ref th) = f.target_hint {
            attrs.push(format!("@target({})", th));
        }
        if !attrs.is_empty() {
            lines.push(format!("; {}", attrs.join(" ")));
        }
        let params: Vec<String> = f.params.iter().map(|p| format!("{} %{}", p.mode, p.name)).collect();
        lines.push(format!("define {} @{}({}) -> {} {{", kind, f.name, params.join(", "), f.return_type));
        for st in &f.body {
            lower_stmt(st, "  ", &mut lines, &mut next_reg);
        }
        lines.push("}".into());
        lines.push(String::new());
    }

    if !program.top_stmts.is_empty() {
        lines.push("define fn @__entry__() -> void {".into());
        for st in &program.top_stmts {
            lower_stmt(st, "  ", &mut lines, &mut next_reg);
        }
        lines.push("}".into());
    }

    lines.join("\n")
}

// ---------------------------------------------------------------------------
// 2. Zero-Heap C11 Native Emitter
// ---------------------------------------------------------------------------

pub fn emit_c11(program: &Program, _report: &CompileReport) -> String {
    fn c_type(ptype: &str) -> &'static str {
        match ptype {
            "i64" => "int64_t",
            "u64" => "uint64_t",
            "f64" => "double",
            "bool" => "bool",
            "str" => "const char*",
            "vec2" => "sc_vec2_t",
            "vec3" => "sc_vec3_t",
            "vec4" | "quat" | "rgba" => "sc_vec4_t",
            "list" => "sc_list_t",
            "mat" => "sc_mat_t",
            "img" => "sc_img_t",
            "void" => "void",
            _ => "double",
        }
    }

    let mut out = vec![
        "/* Generated by stackC Compiler (stackc.exe v1.0) -> C11 Native Target */".to_string(),
        "#include <stdint.h>".into(),
        "#include <stdbool.h>".into(),
        "#include <stdio.h>".into(),
        "#include <string.h>".into(),
        "#include <stdalign.h>".into(),
        "#include <math.h>".into(),
        String::new(),
        format!("#define SC_MEM_CAP_BYTES   {}", program.mem_cap),
        format!("#define SC_CACHE_CAP_BYTES {}", program.cache_cap),
        format!("#define SC_CALL_CAP_BYTES  {}", program.call_cap),
        format!("#define SC_CALL_STRIDE     {}", program.call_cfg.stride),
        format!("#define SC_CALL_MODE       {:?}", program.call_cfg.mode),
        String::new(),
        "/* Unified @mem Stack + 64B-Aligned Lower @cache Window */".into(),
        "_Alignas(64) static uint8_t g_sc_mem_stack[SC_MEM_CAP_BYTES];".into(),
        "_Alignas(64) static uint8_t g_sc_cache_window[SC_CACHE_CAP_BYTES];".into(),
        "static size_t g_sc_mem_sp = 0;".into(),
        "static size_t g_sc_cache_sp = 0;".into(),
        String::new(),
        "typedef struct { _Alignas(16) double v[2]; } sc_vec2_t;".into(),
        "typedef struct { double v[3]; } sc_vec3_t;".into(),
        "typedef struct { _Alignas(32) double v[4]; } sc_vec4_t;".into(),
        "typedef struct { double* restrict data; size_t len; size_t cap; } sc_list_t;".into(),
        "typedef struct { double* data; size_t rows; size_t cols; } sc_mat_t;".into(),
        "typedef struct { uint8_t* data; size_t width; size_t height; } sc_img_t;".into(),
        String::new(),
        "static inline void sc_list_clear_slice(sc_list_t* l, size_t a, size_t b) {".into(),
        "  if (b > l->len) b = l->len;".into(),
        "  if (a < b) { memmove(&l->data[a], &l->data[b], (l->len - b) * sizeof(double)); l->len -= (b - a); }".into(),
        "}".into(),
        "static inline void sc_list_clear_tail(sc_list_t* l, size_t k) {".into(),
        "  l->len = (k >= l->len) ? 0 : (l->len - k);".into(),
        "}".into(),
        "static inline int64_t sc_poly_num(int64_t s, int64_t k) { int64_t d = (s < 3 ? 3 : s) - 2; return k <= 0 ? 0 : (k * (d * k - (d - 2))) / 2; }".into(),
        "static inline uint64_t sc_isqrt_u64(uint64_t n) { if (n < 2) return n; uint64_t x = n, y = (x + 1) >> 1; while (y < x) { x = y; y = (x + n / x) >> 1; } return x; }".into(),
        "static inline int64_t sc_poly_shell(int64_t s, int64_t n) { if (n <= 1) return 1; int64_t d = (s < 3 ? 3 : s) - 2; uint64_t r = sc_isqrt_u64((uint64_t)(8 * d * (n - 1) + (d - 2) * (d - 2))); return ((int64_t)r + d - 2) / (2 * d) + 1; }".into(),
        "static inline int64_t sc_poly_enc(int64_t s, int64_t a, int64_t b) { int64_t d = (s < 3 ? 3 : s) - 2; a = a < 1 ? 1 : a; b = b < 1 ? 1 : b; int64_t k = a + (b + d - 2) / d; return sc_poly_num(s, k) + 1 - b; }".into(),
        "static inline int64_t sc_poly_dec_a(int64_t s, int64_t n) { n = n < 1 ? 1 : n; int64_t d = (s < 3 ? 3 : s) - 2; int64_t k = sc_poly_shell(s, n); return (n - sc_poly_num(s, k - 1) - 1) / d + 1; }".into(),
        "static inline int64_t sc_poly_dec_b(int64_t s, int64_t n) { n = n < 1 ? 1 : n; int64_t k = sc_poly_shell(s, n); return sc_poly_num(s, k) + 1 - n; }".into(),
        "static inline int64_t sc_poly_tri_enc(int64_t a, int64_t b) { return sc_poly_enc(3, a, b); }".into(),
        "static inline int64_t sc_poly_tri_dec_a(int64_t n) { return sc_poly_dec_a(3, n); }".into(),
        "static inline int64_t sc_poly_tri_dec_b(int64_t n) { return sc_poly_dec_b(3, n); }".into(),
        "static inline int64_t sc_poly_sq_enc(int64_t a, int64_t b) { return sc_poly_enc(4, a, b); }".into(),
        "static inline int64_t sc_poly_sq_dec_a(int64_t n) { return sc_poly_dec_a(4, n); }".into(),
        "static inline int64_t sc_poly_sq_dec_b(int64_t n) { return sc_poly_dec_b(4, n); }".into(),
        "static inline int64_t sc_poly_cheb_enc(int64_t a, int64_t b) { a = a < 1 ? 1 : a; b = b < 1 ? 1 : b; int64_t k = a > b ? a : b; return a < k ? (k - 1) * (k - 1) + a : k * k + 1 - b; }".into(),
        "static inline double sc_poly_proc_f01(int64_t s, int64_t a, int64_t b) { int64_t za = ((a << 1) ^ (a >> 63)) + 1, zb = ((b << 1) ^ (b >> 63)) + 1; uint64_t z = (uint64_t)sc_poly_enc(s, za, zb) * 0x9E3779B97F4A7C15ULL; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= z >> 31; return (double)(z >> 11) * (1.0 / 9007199254740992.0); }".into(),
        String::new(),
    ];

    fn c_expr(e: &Expr) -> String {
        match e {
            Expr::Int { val, .. } => val.to_string(),
            Expr::Float { val, .. } => format!("{:?}", val),
            Expr::Bool { val, .. } => if *val { "true" } else { "false" }.into(),
            Expr::Str { val, .. } => format!("{:?}", val),
            Expr::VarRef { name, .. } => name.clone(),
            Expr::Pipe { target, .. } => format!("/* @pipe */ ({})", c_expr(target)),
            Expr::BinOp { op, left, right, .. } => format!("({} {} {})", c_expr(left), op, c_expr(right)),
            Expr::UnaryOp { op, operand, .. } => format!("({}{})", op, c_expr(operand)),
            Expr::Index { target, index, .. } => format!("{}.data[{}]", c_expr(target), c_expr(index)),
            Expr::VecLit { elements, .. } => {
                let els: Vec<String> = elements.iter().take(4).map(c_expr).collect();
                format!("(sc_vec4_t){{{{{}}}}}", els.join(", "))
            }
            Expr::Call { name, args, .. } => {
                let args_s: Vec<String> = args.iter().map(c_expr).collect();
                match (name.as_str(), args_s.len()) {
                    ("float", 1) => format!("((double)({}))", args_s[0]),
                    ("int", 1) => format!("((int64_t)({}))", args_s[0]),
                    ("abs", 1) => format!("fabs((double)({}))", args_s[0]),
                    ("min", 2) => format!("fmin((double)({}), (double)({}))", args_s[0], args_s[1]),
                    ("max", 2) => format!("fmax((double)({}), (double)({}))", args_s[0], args_s[1]),
                    ("rsqrt", 1) => format!("(1.0 / sqrt((double)({})))", args_s[0]),
                    ("clamp", 3) => format!("fmin(fmax((double)({}), (double)({})), (double)({}))", args_s[0], args_s[1], args_s[2]),
                    ("select", 3) => format!("(({}) ? ({}) : ({}))", args_s[0], args_s[1], args_s[2]),
                    ("fma", 3) => format!("fma((double)({}), (double)({}), (double)({}))", args_s[0], args_s[1], args_s[2]),
                    ("bit_and", 2) => format!("(((int64_t)({})) & ((int64_t)({})))", args_s[0], args_s[1]),
                    ("bit_or", 2) => format!("(((int64_t)({})) | ((int64_t)({})))", args_s[0], args_s[1]),
                    ("bit_xor", 2) => format!("(((int64_t)({})) ^ ((int64_t)({})))", args_s[0], args_s[1]),
                    ("bit_shl", 2) => format!("(((int64_t)({})) << (((int64_t)({})) & 63))", args_s[0], args_s[1]),
                    ("bit_shr", 2) => format!("(((int64_t)({})) >> (((int64_t)({})) & 63))", args_s[0], args_s[1]),
                    _ if name.starts_with("poly_") => format!("sc_{}({})", name, args_s.join(", ")),
                    _ => format!("{}({})", name, args_s.join(", ")),
                }
            }
            Expr::MethodCall { target, method, args, .. } => {
                if method == "len" {
                    format!("{}.len", target)
                } else {
                    let args_s: Vec<String> = args.iter().map(c_expr).collect();
                    format!("{}_{}({})", target, method, args_s.join(", "))
                }
            }
            Expr::FieldAccess { target, field, .. } => {
                let idx = match field.as_str() {
                    "x" | "r" => Some(0),
                    "y" | "g" => Some(1),
                    "z" | "b" => Some(2),
                    "w" | "a" => Some(3),
                    _ => None,
                };
                if let Some(i) = idx {
                    format!("{}.v[{}]", c_expr(target), i)
                } else {
                    format!("{}.{}", c_expr(target), field)
                }
            }
            _ => "0".into(),
        }
    }

    fn push_c_case_label(out: &mut Vec<String>, indent: &str, v: i64) {
    use std::fmt::Write;
    let mut s = String::with_capacity(indent.len() + 18);
    s.push_str(indent);
    s.push_str("  case ");
    let _ = write!(s, "{}:", v);
    out.push(s);
}

fn c_stmt(st: &Stmt, declared: &mut HashSet<String>, indent: &str, out: &mut Vec<String>) {
        match st {
            Stmt::VarAssign { name, value, op, capacity, explicit_type, .. } => {
                if !declared.contains(name) {
                    declared.insert(name.clone());
                    let ptype = explicit_type.as_deref().or_else(|| infer_preset_type(name)).unwrap_or("f64");
                    let ct = c_type(ptype);
                    if ptype == "list" {
                        let cap = capacity.unwrap_or(64);
                        out.push(format!("{}double _buf_{}[{}];", indent, name, cap));
                        out.push(format!("{}sc_list_t {} = {{ _buf_{}, 0, {} }};", indent, name, name, cap));
                        if let Expr::ListLit { elements, .. } = value {
                            for (idx, el) in elements.iter().enumerate() {
                                out.push(format!("{}{}.data[{}] = {};", indent, name, idx, c_expr(el)));
                            }
                            out.push(format!("{}{}.len = {};", indent, name, elements.len()));
                        }
                    } else {
                        out.push(format!("{}{} {} = {};", indent, ct, name, c_expr(value)));
                    }
                } else {
                    out.push(format!("{}{} {} {};", indent, name, op, c_expr(value)));
                }
            }
            Stmt::IndexAssign { target, index, value, op, .. } => {
                out.push(format!("{}{}.data[{}] {} {};", indent, target, c_expr(index), op, c_expr(value)));
            }
            Stmt::Clear { targets, .. } => {
                for t in targets {
                    match t {
                        ClearTarget::ListSlice { name, start, end, .. } => {
                            out.push(format!("{}sc_list_clear_slice(&{}, {}, {});", indent, name, c_expr(start), c_expr(end)));
                        }
                        ClearTarget::ListMethod { name, method, arg, .. } if method == "tail" => {
                            out.push(format!("{}sc_list_clear_tail(&{}, {});", indent, name, c_expr(arg)));
                        }
                        _ => out.push(format!("{}/* clear reclaimed on @mem/@cache */", indent)),
                    }
                }
            }
            Stmt::Cache { op, target, .. } => {
                out.push(format!("{}/* @{} {} */", indent, op, c_expr(target)));
            }
            Stmt::Region { body, wipe, target_var, .. } => {
                out.push(format!("{}{{ /* region SP0 save/restore */", indent));
                out.push(format!("{}  size_t _sp0_mem = g_sc_mem_sp, _sp0_cache = g_sc_cache_sp;", indent));
                let mut local_decl = declared.clone();
                let sub_ind = format!("{}  ", indent);
                for sub in body {
                    if let Stmt::Yield { .. } = sub {
                        if let Some(ref tv) = target_var {
                            out.push(format!("{}  /* yield -> {} */", indent, tv));
                        }
                    } else {
                        c_stmt(sub, &mut local_decl, &sub_ind, out);
                    }
                }
                if *wipe {
                    out.push(format!("{}  memset(&g_sc_mem_stack[_sp0_mem], 0, (g_sc_mem_sp > _sp0_mem ? g_sc_mem_sp - _sp0_mem : 0));", indent));
                }
                out.push(format!("{}  g_sc_mem_sp = _sp0_mem; g_sc_cache_sp = _sp0_cache;", indent));
                out.push(format!("{}}}", indent));
            }
            Stmt::ParBlock { tasks, .. } => {
                out.push(format!("{}/* Lock-free Disjoint Access Graph verified (0 mutexes) */", indent));
                out.push(format!("{}#pragma omp parallel sections", indent));
                out.push(format!("{}{{", indent));
                for task in tasks {
                    let args_s: Vec<String> = task.args.iter().map(|a| c_expr(&a.expr)).collect();
                    out.push(format!("{}  #pragma omp section", indent));
                    out.push(format!("{}  {}({});", indent, task.callee, args_s.join(", ")));
                }
                out.push(format!("{}}}", indent));
            }
            Stmt::Dispatch { kernel, width, height, args, .. } => {
                let args_s: Vec<String> = args.iter().map(|a| c_expr(&a.expr)).collect();
                let comma = if args_s.is_empty() { "" } else { ", " };
                out.push(format!("{}/* GPU/SIMD 2D kernel dispatch: {}({} x {}) */", indent, kernel, c_expr(width), c_expr(height)));
                out.push(format!("{}#pragma omp parallel for collapse(2)", indent));
                out.push(format!("{}for (int64_t _gy = 0; _gy < {}; ++_gy) {{", indent, c_expr(height)));
                out.push(format!("{}  for (int64_t _gx = 0; _gx < {}; ++_gx) {{", indent, c_expr(width)));
                out.push(format!("{}    {}(_gx, _gy{}{});", indent, kernel, comma, args_s.join(", ")));
                out.push(format!("{}  }}", indent));
                out.push(format!("{}}}", indent));
            }
            Stmt::For { var, start, end, step, body, .. } => {
                let st = step.as_ref().map(c_expr).unwrap_or_else(|| "1".into());
                out.push(format!("{}for (int64_t {} = {}, _e = {}, _s = {}; (_s > 0 && {} < _e) || (_s < 0 && {} > _e); {} += _s) {{", indent, var, c_expr(start), c_expr(end), st, var, var, var));
                let mut local_decl = declared.clone();
                local_decl.insert(var.clone());
                let sub_ind = format!("{}  ", indent);
                for sub in body {
                    c_stmt(sub, &mut local_decl, &sub_ind, out);
                }
                out.push(format!("{}}}", indent));
            }
            Stmt::While { cond, bound, body, .. } => {
                out.push(format!("{}for (int64_t _wb = 0; _wb < {} && ({}); ++_wb) {{", indent, bound.unwrap_or(1024), c_expr(cond)));
                let mut local_decl = declared.clone();
                let sub_ind = format!("{}  ", indent);
                for sub in body {
                    c_stmt(sub, &mut local_decl, &sub_ind, out);
                }
                out.push(format!("{}}}", indent));
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                out.push(format!("{}if ({}) {{", indent, c_expr(cond)));
                let sub_ind = format!("{}  ", indent);
                let mut d1 = declared.clone();
                for sub in then_body {
                    c_stmt(sub, &mut d1, &sub_ind, out);
                }
                if !else_body.is_empty() {
                    out.push(format!("{}}} else {{", indent));
                    let mut d2 = declared.clone();
                    for sub in else_body {
                        c_stmt(sub, &mut d2, &sub_ind, out);
                    }
                }
                out.push(format!("{}}}", indent));
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                out.push(format!("{}switch ((int64_t)({})) {{", indent, c_expr(expr)));
                let sub_ind = format!("{}    ", indent);
                for cs in cases {
                    for &(lo, hi) in &cs.patterns {
                        if let Some(h) = hi {
                            for v in lo..=h.min(lo + 64) {
                                push_c_case_label(out, indent, v);
                            }
                        } else {
                            push_c_case_label(out, indent, lo);
                        }
                    }
                    out.push(format!("{}  {{", indent));
                    let mut dc = declared.clone();
                    for sub in &cs.body {
                        c_stmt(sub, &mut dc, &sub_ind, out);
                    }
                    out.push(format!("{}    break;", indent));
                    out.push(format!("{}  }}", indent));
                }
                if !default_body.is_empty() {
                    out.push(format!("{}  default: {{", indent));
                    let mut dd = declared.clone();
                    for sub in default_body {
                        c_stmt(sub, &mut dd, &sub_ind, out);
                    }
                    out.push(format!("{}    break;", indent));
                    out.push(format!("{}  }}", indent));
                }
                out.push(format!("{}}}", indent));
            }
            Stmt::Break { .. } => {
                out.push(format!("{}break;", indent));
            }
            Stmt::Continue { .. } => {
                out.push(format!("{}continue;", indent));
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    out.push(format!("{}return {};", indent, c_expr(v)));
                } else {
                    out.push(format!("{}return;", indent));
                }
            }
            Stmt::ExprStmt { expr, .. } => {
                out.push(format!("{}{};", indent, c_expr(expr)));
            }
            other => {
                out.push(format!("{}/* unsupported C11 stmt: {:?} */", indent, std::mem::discriminant(other)));
            }
        }
    }

    for f in &program.functions {
        let rt = c_type(&f.return_type);
        let params_s: Vec<String> = f
            .params
            .iter()
            .map(|p| {
                let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
                let ptr = if matches!(p.mode.as_str(), "out" | "inout" | "reduce") { "*" } else { "" };
                format!("{} {}{}", c_type(pt), ptr, p.name)
            })
            .collect();
        let p_str = if params_s.is_empty() { "void".into() } else { params_s.join(", ") };
        out.push(format!("{} {}({}) {{", rt, f.name, p_str));
        let mut decl: HashSet<String> = f.params.iter().map(|p| p.name.clone()).collect();
        for st in &f.body {
            c_stmt(st, &mut decl, "  ", &mut out);
        }
        out.push("}".into());
        out.push(String::new());
    }

    if !program.top_stmts.is_empty() && !program.functions.iter().any(|f| f.name == "main") {
        out.push("int main(void) {".into());
        let mut decl = HashSet::new();
        for st in &program.top_stmts {
            c_stmt(st, &mut decl, "  ", &mut out);
        }
        out.push("  return 0;".into());
        out.push("}".into());
    }

    out.join("\n")
}


pub use crate::codegen_rust::{emit_rust, emit_rust_with_options};
pub use crate::codegen_wgsl::emit_wgsl;

// ---------------------------------------------------------------------------
// 5. Componentized Functional-Range Library Emitter (`stackc build-lib`)
// ---------------------------------------------------------------------------

pub fn emit_sclib(program: &Program, report: &CompileReport, module_name: &str) -> String {
    fn ser_expr(e: &Expr) -> String {
        match e {
            Expr::Int { val, .. } => val.to_string(),
            Expr::Float { val, .. } => {
                let s = format!("{:?}", val);
                if s.contains('.') || s.contains('e') { s } else { format!("{}.0", s) }
            }
            Expr::Bool { val, .. } => val.to_string(),
            Expr::Str { val, .. } => format!("{:?}", val),
            Expr::VarRef { name, .. } => name.clone(),
            Expr::Pipe { target, .. } => format!("pipe({})", ser_expr(target)),
            Expr::UnaryOp { op, operand, .. } => format!("({}{})", op, ser_expr(operand)),
            Expr::BinOp { op, left, right, .. } => format!("({} {} {})", ser_expr(left), op, ser_expr(right)),
            Expr::ListLit { elements, .. } => {
                let els: Vec<String> = elements.iter().map(ser_expr).collect();
                format!("[{}]", els.join(", "))
            }
            Expr::VecLit { elements, .. } => {
                let els: Vec<String> = elements.iter().map(ser_expr).collect();
                format!("vec({})", els.join(", "))
            }
            Expr::MatLit { rows, cols, fill, .. } => match fill {
                Some(f) => format!("mat({}, {}, {})", ser_expr(rows), ser_expr(cols), ser_expr(f)),
                None => format!("mat({}, {})", ser_expr(rows), ser_expr(cols)),
            },
            Expr::Index { target, index, index2, .. } => match index2 {
                Some(i2) => format!("{}[{}, {}]", ser_expr(target), ser_expr(index), ser_expr(i2)),
                None => format!("{}[{}]", ser_expr(target), ser_expr(index)),
            },
            Expr::Slice { target, start, end, .. } => format!("{}[{}..{}]", ser_expr(target), ser_expr(start), ser_expr(end)),
            Expr::Call { name, args, .. } => {
                let a: Vec<String> = args.iter().map(ser_expr).collect();
                format!("{}({})", name, a.join(", "))
            }
            Expr::MethodCall { target, method, args, .. } => {
                let a: Vec<String> = args.iter().map(ser_expr).collect();
                format!("{}.{}({})", target, method, a.join(", "))
            }
            Expr::FieldAccess { target, field, .. } => format!("{}.{}", ser_expr(target), field),
            Expr::RegionExpr { body, cache_budget, wipe, .. } => {
                let mut hdr = "region".to_string();
                if let Some(cb) = cache_budget { hdr.push_str(&format!(" @cache({}B)", cb)); }
                if *wipe { hdr.push_str(" @wipe"); }
                let mut lines = vec![format!("{} {{", hdr)];
                for s in body { lines.push(ser_stmt(s, "  ")); }
                lines.push("}".into());
                lines.join("\n")
            }
        }
    }

    fn ser_stmt(st: &Stmt, ind: &str) -> String {
        match st {
            Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, .. } => {
                let mut s = ind.to_string();
                if *is_let { s.push_str("let "); }
                s.push_str(name);
                if let Some(c1) = capacity {
                    if let Some(c2) = cap2 { s.push_str(&format!("[{}, {}]", c1, c2)); }
                    else { s.push_str(&format!("[{}]", c1)); }
                }
                if let Some(et) = explicit_type { s.push_str(&format!(": {}", et)); }
                if *in_cache { s.push_str(" @cache"); }
                if *in_shared { s.push_str(" @shared"); }
                if let Some(sn) = stack_name { s.push_str(&format!(" @stack({})", sn)); }
                s.push_str(&format!(" {} {};", op, ser_expr(value)));
                s
            }
            Stmt::IndexAssign { target, index, index2, value, op, .. } => match index2 {
                Some(i2) => format!("{}{}[{}, {}] {} {};", ind, target, ser_expr(index), ser_expr(i2), op, ser_expr(value)),
                None => format!("{}{}[{}] {} {};", ind, target, ser_expr(index), op, ser_expr(value)),
            },
            Stmt::Clear { targets, .. } => {
                let ts: Vec<String> = targets.iter().map(|t| match t {
                    ClearTarget::Var { name, .. } => name.clone(),
                    ClearTarget::Wildcard { pattern, .. } => pattern.clone(),
                    ClearTarget::Range { prefix, start, end, .. } => format!("{}[{}..{}]", prefix, start, end),
                    ClearTarget::ListSlice { name, start, end, .. } => format!("{}[{}..{}]", name, ser_expr(start), ser_expr(end)),
                    ClearTarget::ListMethod { name, method, arg, .. } => format!("{}.{}({})", name, method, ser_expr(arg)),
                    ClearTarget::Stack { name, .. } => format!("@stack({})", name),
                }).collect();
                format!("{}clear {};", ind, ts.join(", "))
            }
            Stmt::Cache { op, target, slot, dst, .. } => match op.as_str() {
                "pin" | "prefetch" => match slot {
                    Some(sl) => format!("{}{} {} -> @cache[{}];", ind, op, ser_expr(target), sl),
                    None => format!("{}{} {} -> @cache;", ind, op, ser_expr(target)),
                },
                "flush" => match dst {
                    Some(d) => format!("{}flush {} -> {};", ind, ser_expr(target), ser_expr(d)),
                    None => format!("{}flush {};", ind, ser_expr(target)),
                },
                _ => format!("{}evict {};", ind, ser_expr(target)),
            },
            Stmt::Region { body, cache_budget, stack_name, wipe, target_var, is_let, .. } => {
                let mut hdr = ind.to_string();
                if let Some(tv) = target_var {
                    if *is_let { hdr.push_str("let "); }
                    hdr.push_str(&format!("{} = ", tv));
                }
                hdr.push_str("region");
                if let Some(cb) = cache_budget { hdr.push_str(&format!(" @cache({}B)", cb)); }
                if let Some(sn) = stack_name { hdr.push_str(&format!(" @stack({})", sn)); }
                if *wipe { hdr.push_str(" @wipe"); }
                hdr.push_str(" {\n");
                for s in body { hdr.push_str(&ser_stmt(s, &format!("{}  ", ind))); hdr.push('\n'); }
                hdr.push_str(&format!("{}}}", ind));
                if target_var.is_some() { hdr.push(';'); }
                hdr
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                let mut out = format!("{}if {} {{\n", ind, ser_expr(cond));
                for s in then_body { out.push_str(&ser_stmt(s, &format!("{}  ", ind))); out.push('\n'); }
                if !else_body.is_empty() {
                    out.push_str(&format!("{}}} else {{\n", ind));
                    for s in else_body { out.push_str(&ser_stmt(s, &format!("{}  ", ind))); out.push('\n'); }
                }
                out.push_str(&format!("{}}}", ind));
                out
            }
            Stmt::Switch { expr, mode, width, cases, default_body, .. } => {
                let mtag = match mode.as_str() {
                    "call" => format!("@call({}) ", width.unwrap_or(4)),
                    "bit" => "@bit ".to_string(),
                    _ => String::new(),
                };
                let mut out = format!("{}switch {}{} {{\n", ind, mtag, ser_expr(expr));
                let arm_ind = format!("{}  ", ind);
                let body_ind = format!("{}    ", ind);
                for cs in cases {
                    let pats: Vec<String> = cs.patterns.iter().map(|&(a, b)| match b {
                        Some(h) => format!("{}..{}", a, h),
                        None => a.to_string(),
                    }).collect();
                    out.push_str(&format!("{}case {} => {{\n", arm_ind, pats.join(", ")));
                    for s in &cs.body { out.push_str(&ser_stmt(s, &body_ind)); out.push('\n'); }
                    out.push_str(&format!("{}}}\n", arm_ind));
                }
                if !default_body.is_empty() {
                    out.push_str(&format!("{}default => {{\n", arm_ind));
                    for s in default_body { out.push_str(&ser_stmt(s, &body_ind)); out.push('\n'); }
                    out.push_str(&format!("{}}}\n", arm_ind));
                }
                out.push_str(&format!("{}}}", ind));
                out
            }
            Stmt::For { var, start, end, step, body, .. } => {
                let stp = step.as_ref().map(|e| format!(" step {}", ser_expr(e))).unwrap_or_default();
                let mut out = format!("{}for {} in {}..{}{} {{\n", ind, var, ser_expr(start), ser_expr(end), stp);
                for s in body { out.push_str(&ser_stmt(s, &format!("{}  ", ind))); out.push('\n'); }
                out.push_str(&format!("{}}}", ind));
                out
            }
            Stmt::While { cond, bound, body, .. } => {
                let bd = bound.map(|b| format!("@bound({}) ", b)).unwrap_or_default();
                let mut out = format!("{}while {}{} {{\n", ind, bd, ser_expr(cond));
                for s in body { out.push_str(&ser_stmt(s, &format!("{}  ", ind))); out.push('\n'); }
                out.push_str(&format!("{}}}", ind));
                out
            }
            Stmt::Return { value: Some(v), .. } => format!("{}return {};", ind, ser_expr(v)),
            Stmt::Return { value: None, .. } => format!("{}return;", ind),
            Stmt::Yield { value, .. } => format!("{}yield {};", ind, ser_expr(value)),
            Stmt::Break { .. } => format!("{}break;", ind),
            Stmt::Continue { .. } => format!("{}continue;", ind),
            Stmt::ExprStmt { expr, .. } => format!("{}{};", ind, ser_expr(expr)),
            Stmt::ParBlock { tasks, .. } => {
                let mut out = format!("{}par {{\n", ind);
                for t in tasks {
                    let a: Vec<String> = t.args.iter().map(|x| {
                        let m = if x.mode == "reduce" {
                            format!("reduce({}) ", x.reduce_op.as_deref().unwrap_or("+"))
                        } else if x.mode != "val" {
                            format!("{} ", x.mode)
                        } else { String::new() };
                        format!("{}{}", m, ser_expr(&x.expr))
                    }).collect();
                    out.push_str(&format!("{}  {}({});\n", ind, t.callee, a.join(", ")));
                }
                out.push_str(&format!("{}}}", ind));
                out
            }
            Stmt::Dispatch { kernel, width, height, args, .. } => {
                let a: Vec<String> = args.iter().map(|x| {
                    let m = if x.mode != "val" { format!("{} ", x.mode) } else { String::new() };
                    format!(", {}{}", m, ser_expr(&x.expr))
                }).collect();
                format!("{}dispatch({}, {}, {}{});", ind, kernel, ser_expr(width), ser_expr(height), a.join(""))
            }
            _ => format!("{}// stmt", ind),
        }
    }

    let mut out = vec![
        format!("module \"{}\";", module_name),
        format!("// stackC Functional-Range Library (files={}, opt_folded={}, opt_fma={}, locks=0)",
            report.files, report.opt_folded, report.opt_fma_fused),
        String::new(),
    ];

    for f in &program.functions {
        if f.name == "main" {
            continue;
        }
        let kw = if f.is_functio { "functio" } else { "fn" };
        let params: Vec<String> = f.params.iter().map(|p| {
            let m = if p.mode == "reduce" {
                format!("reduce({}) ", p.reduce_op.as_deref().unwrap_or("+"))
            } else if p.mode != "val" {
                format!("{} ", p.mode)
            } else {
                String::new()
            };
            format!("{}{}", m, p.name)
        }).collect();
        out.push(format!("export component {} {{", f.name));
        if let Some(ref b) = f.budget {
            let mut bp = Vec::new();
            if let Some(m) = b.mem_bytes { bp.push(format!("mem: {}B", m)); }
            if let Some(c) = b.cache_bytes { bp.push(format!("cache: {}B", c)); }
            if let Some(ca) = b.call_bytes { bp.push(format!("call: {}B", ca)); }
            if !bp.is_empty() { out.push(format!("  @budget({})", bp.join(", "))); }
        }
        if let Some(md) = f.max_depth { out.push(format!("  @max_depth({})", md)); }
        if let Some((wx, wy)) = f.gpu_workgroup { out.push(format!("  @gpu({}, {})", wx, wy)); }
        out.push(format!("  {} {}({}) -> {} {{", kw, f.name, params.join(", "), f.return_type));
        for st in &f.body {
            out.push(ser_stmt(st, "    "));
        }
        out.push("  }".into());
        out.push("}".into());
        out.push(String::new());
    }

    out.join("\n")
}
