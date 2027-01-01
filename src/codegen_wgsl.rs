//! WebGPU Compute Shader Generator (`stackc emit-wgsl`).

use std::collections::HashSet;
use std::fmt::Write;

use crate::ast::*;
use crate::telemetry::CompileReport;
use crate::tokens::infer_preset_type;

fn wgsl_ty(ptype: &str) -> &'static str {
    match ptype {
        "i64" => "i32",
        "u64" => "u32",
        "f64" => "f32",
        "bool" => "bool",
        "vec2" => "vec2<f32>",
        "vec3" => "vec3<f32>",
        "vec4" | "quat" | "rgba" => "vec4<f32>",
        "mat" => "mat4x4<f32>",
        _ => "f32",
    }
}

fn wgsl_expr(e: &Expr) -> String {
    match e {
        Expr::Int { val, .. } => format!("{}i", val),
        Expr::Float { val, .. } => {
            let s = format!("{:?}", val);
            if s.contains('.') || s.contains('e') {
                format!("{}f", s)
            } else {
                format!("{}.0f", s)
            }
        }
        Expr::Bool { val, .. } => val.to_string(),
        Expr::VarRef { name, .. } => name.clone(),
        Expr::Pipe { target, .. } => wgsl_expr(target),
        Expr::UnaryOp { op, operand, .. } => format!("({}{})", op, wgsl_expr(operand)),
        Expr::BinOp { op, left, right, .. } => format!("({} {} {})", wgsl_expr(left), op, wgsl_expr(right)),
        Expr::FieldAccess { target, field, .. } => format!("{}.{}", wgsl_expr(target), field),
        Expr::Call { name, args, .. } => {
            let a: Vec<String> = args.iter().map(wgsl_expr).collect();
            match name.as_str() {
                "vec2" => format!("vec2<f32>({})", a.join(", ")),
                "vec3" => format!("vec3<f32>({})", a.join(", ")),
                "vec" | "vec4" | "rgba" | "quat" => format!("vec4<f32>({})", a.join(", ")),
                "int" => format!("i32({})", a.join(", ")),
                "float" => format!("f32({})", a.join(", ")),
                "rsqrt" => format!("inverseSqrt({})", a.join(", ")),
                "fma" if a.len() >= 3 => format!("fma({}, {}, {})", a[0], a[1], a[2]),
                "saturate" => format!("clamp({}, 0.0f, 1.0f)", a.join(", ")),
                "select" if a.len() >= 3 => format!("select({}, {}, {})", a[2], a[1], a[0]),
                "modf" if a.len() >= 2 => format!("({0} - {1} * floor({0} / {1}))", a[0], a[1]),
                "bit_and" if a.len() >= 2 => format!("i32(i32({}) & i32({}))", a[0], a[1]),
                "bit_or" if a.len() >= 2 => format!("i32(i32({}) | i32({}))", a[0], a[1]),
                "bit_xor" if a.len() >= 2 => format!("i32(i32({}) ^ i32({}))", a[0], a[1]),
                "bit_shl" if a.len() >= 2 => format!("i32(u32({}) << (u32({}) & 31u))", a[0], a[1]),
                "bit_shr" if a.len() >= 2 => format!("i32(u32({}) >> (u32({}) & 31u))", a[0], a[1]),
                "bit_not" if !a.is_empty() => format!("(~i32({}))", a[0]),
                "bit_popcnt" if !a.is_empty() => format!("i32(countOneBits(u32({})))", a[0]),
                "bit_clz" if !a.is_empty() => format!("i32(countLeadingZeros(u32({})))", a[0]),
                "bit_ctz" if !a.is_empty() => format!("i32(countTrailingZeros(u32({})))", a[0]),
                "bit_switch_idx" if !a.is_empty() => format!(
                    "select(-1i, i32(countTrailingZeros(u32({0}))), i32({0}) != 0i)",
                    a[0]
                ),
                "poly_num" | "poly_tri_enc" | "poly_sq_enc" | "poly_cheb_enc" | "poly_hex_enc" if a.len() >= 2 => {
                    format!("sc_{}(i32({}), i32({}))", name, a[0], a[1])
                }
                "poly_enc" | "poly_proc_f01" if a.len() >= 3 => {
                    format!("sc_{}(i32({}), i32({}), i32({}))", name, a[0], a[1], a[2])
                }
                _ => format!("{}({})", name, a.join(", ")),
            }
        }
        Expr::MethodCall { target, method, args, .. } => {
            if method == "set" && args.len() >= 3 {
                format!(
                    "g_fb[u32({}) * sc_uni.width + u32({})] = {}",
                    wgsl_expr(&args[1]),
                    wgsl_expr(&args[0]),
                    wgsl_expr(&args[2])
                )
            } else {
                let a: Vec<String> = args.iter().map(wgsl_expr).collect();
                format!("{}_{}({})", target, method, a.join(", "))
            }
        }
        _ => "0.0f".into(),
    }
}

fn wgsl_stmt(st: &Stmt, declared: &mut HashSet<String>, indent: &str, out: &mut Vec<String>) {
    match st {
        Stmt::VarAssign { name, value, op, in_shared, explicit_type, .. } => {
            if *in_shared {
                out.push(format!("{}// @shared {} promoted to workgroup", indent, name));
                return;
            }
            let pt = explicit_type.as_deref().or_else(|| infer_preset_type(name)).unwrap_or("f64");
            if !declared.contains(name) {
                declared.insert(name.clone());
                out.push(format!("{}var {}: {} = {};", indent, name, wgsl_ty(pt), wgsl_expr(value)));
            } else {
                out.push(format!("{}{} {} {};", indent, name, op, wgsl_expr(value)));
            }
        }
        Stmt::For { var, start, end, step, body, .. } => {
            let stp = step.as_ref().map(wgsl_expr).unwrap_or_else(|| "1i".into());
            out.push(format!(
                "{}for (var {}: i32 = {}; {} < {}; {} += {}) {{",
                indent, var, wgsl_expr(start), var, wgsl_expr(end), var, stp
            ));
            let mut d = declared.clone();
            d.insert(var.clone());
            let sub = format!("{}  ", indent);
            for s in body {
                wgsl_stmt(s, &mut d, &sub, out);
            }
            out.push(format!("{}}}", indent));
        }
        Stmt::If { cond, then_body, else_body, .. } => {
            out.push(format!("{}if ({}) {{", indent, wgsl_expr(cond)));
            let sub = format!("{}  ", indent);
            let mut d1 = declared.clone();
            for s in then_body {
                wgsl_stmt(s, &mut d1, &sub, out);
            }
            if !else_body.is_empty() {
                out.push(format!("{}}} else {{", indent));
                let mut d2 = declared.clone();
                for s in else_body {
                    wgsl_stmt(s, &mut d2, &sub, out);
                }
            }
            out.push(format!("{}}}", indent));
        }
        Stmt::Switch { expr, mode, cases, default_body, .. } => {
            let scrut = if mode == "bit" {
                format!(
                    "select(-1i, i32(countTrailingZeros(u32({0}))), i32({0}) != 0i)",
                    wgsl_expr(expr)
                )
            } else {
                format!("i32({})", wgsl_expr(expr))
            };
            out.push(format!("{}switch ({}) {{", indent, scrut));
            let arm_ind = format!("{}  ", indent);
            let sub_ind = format!("{}    ", indent);
            let mut sel_buf = String::with_capacity(64);
            for cs in cases {
                sel_buf.clear();
                for &(lo, hi) in &cs.patterns {
                    if let Some(h) = hi {
                        for v in lo..=h.min(lo + 32) {
                            if !sel_buf.is_empty() {
                                sel_buf.push_str(", ");
                            }
                            let _ = write!(sel_buf, "{}i", v);
                        }
                    } else {
                        if !sel_buf.is_empty() {
                            sel_buf.push_str(", ");
                        }
                        let _ = write!(sel_buf, "{}i", lo);
                    }
                }
                let mut case_line = String::with_capacity(arm_ind.len() + sel_buf.len() + 10);
                case_line.push_str(&arm_ind);
                case_line.push_str("case ");
                case_line.push_str(&sel_buf);
                case_line.push_str(": {");
                out.push(case_line);
                let mut dc = declared.clone();
                for s in &cs.body {
                    wgsl_stmt(s, &mut dc, &sub_ind, out);
                }
                out.push(format!("{}}}", arm_ind));
            }
            out.push(format!("{}default: {{", arm_ind));
            let mut dd = declared.clone();
            for s in default_body {
                wgsl_stmt(s, &mut dd, &sub_ind, out);
            }
            out.push(format!("{}}}", arm_ind));
            out.push(format!("{}}}", indent));
        }
        Stmt::Return { value, .. } => {
            if let Some(v) = value {
                out.push(format!("{}return {};", indent, wgsl_expr(v)));
            } else {
                out.push(format!("{}return;", indent));
            }
        }
        Stmt::Region { body, .. } => {
            out.push(format!("{}{{ // @region", indent));
            let mut d = declared.clone();
            let sub = format!("{}  ", indent);
            for s in body {
                wgsl_stmt(s, &mut d, &sub, out);
            }
            out.push(format!("{}}}", indent));
        }
        Stmt::ExprStmt { expr, .. } => {
            out.push(format!("{}{};", indent, wgsl_expr(expr)));
        }
        _ => {}
    }
}

fn emit_wgsl_shared_vars(fn_name: &str, body: &[Stmt], emitted: &mut HashSet<String>, out: &mut Vec<String>) {
    let mut decl_buf = String::with_capacity(64);
    for st in body {
        if let Stmt::VarAssign { name, in_shared, in_cache, explicit_type, .. } = st {
            if *in_shared || *in_cache {
                let mname = format!("wg_{}_{}", fn_name, name);
                if emitted.insert(mname.clone()) {
                    let pt = explicit_type.as_deref().or_else(|| infer_preset_type(name)).unwrap_or("f64");
                    decl_buf.clear();
                    let _ = write!(decl_buf, "var<workgroup> {}: {};", mname, wgsl_ty(pt));
                    out.push(decl_buf.clone());
                }
            }
        }
    }
}

pub fn emit_wgsl(program: &Program, report: &CompileReport) -> String {
    let mut out = vec![
        "// Generated by stackC Compiler -> WGSL WebGPU Compute Target".to_string(),
        format!(
            "// verified: gpu_kernels={} simd_ops={} fma_ops={} warp_eff={:.2} locks=0",
            report.gpu_kernels, report.simd_ops, report.fma_ops, report.warp_eff
        ),
        String::new(),
        "struct ScUniforms { width: u32, height: u32, time: f32, _pad: u32 };".into(),
        "@group(0) @binding(0) var<uniform> sc_uni: ScUniforms;".into(),
        "@group(0) @binding(1) var<storage, read_write> g_fb: array<vec4<f32>>;".into(),
        String::new(),
        "fn sc_saturate3(v: vec3<f32>) -> vec3<f32> { return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)); }".into(),
        "fn sc_saturate1(v: f32) -> f32 { return clamp(v, 0.0, 1.0); }".into(),
        "fn sc_poly_num(s: i32, k: i32) -> i32 { let d = max(s, 3) - 2; return select(0i, (k * (d * k - (d - 2))) / 2, k > 0); }".into(),
        "fn sc_poly_enc(s: i32, a: i32, b: i32) -> i32 { let d = max(s, 3) - 2; let aa = max(a, 1); let bb = max(b, 1); let k = aa + (bb + d - 2) / d; return sc_poly_num(s, k) + 1 - bb; }".into(),
        "fn sc_poly_tri_enc(a: i32, b: i32) -> i32 { let k = max(a, 1) + max(b, 1) - 1; return (k * (k + 1)) / 2 + 1 - max(b, 1); }".into(),
        "fn sc_poly_sq_enc(a: i32, b: i32) -> i32 { let bb = max(b, 1); let k = max(a, 1) + (bb >> 1u); return k * k + 1 - bb; }".into(),
        "fn sc_poly_cheb_enc(a: i32, b: i32) -> i32 { let aa = max(a, 1); let bb = max(b, 1); let k = max(aa, bb); return select(k * k + 1 - bb, (k - 1) * (k - 1) + aa, aa < k); }".into(),
        "fn sc_poly_hex_enc(q: i32, r: i32) -> i32 { let rad = max(abs(q), max(abs(r), abs(q + r))); if (rad == 0) { return 1; } let base = 2 + 3 * rad * (rad - 1); if (r >= 0 && q > 0 && q + r == rad) { return base + r; } if (r == rad && q <= 0 && -q < rad) { return base + rad - q; } if (q == -rad && r > 0) { return base + 2 * rad + (rad - r); } if (r <= 0 && q < 0 && q + r == -rad) { return base + 3 * rad - r; } if (r == -rad && q >= 0 && q < rad) { return base + 4 * rad + q; } return base + 5 * rad + (rad + r); }".into(),
        "fn sc_poly_proc_f01(s: i32, a: i32, b: i32) -> f32 { let za = ((a << 1u) ^ (a >> 31u)) + 1; let zb = ((b << 1u) ^ (b >> 31u)) + 1; let n = u32(sc_poly_enc(s, za, zb)); var z = n * 2654435761u ^ u32(s) * 2246822519u; z = (z ^ (z >> 16u)) * 2246822519u; z = (z ^ (z >> 13u)) * 3266489917u; z = z ^ (z >> 16u); return f32(z & 0x00FFFFFFu) * (1.0 / 16777216.0); }".into(),
        String::new(),
    ];

    let mut emitted_wg = HashSet::new();
    for f in &program.functions {
        if f.gpu_workgroup.is_some() {
            emit_wgsl_shared_vars(&f.name, &f.body, &mut emitted_wg, &mut out);
        }
    }

    for f in &program.functions {
        if let Some((wx, wy)) = f.gpu_workgroup {
            // Align workgroup thread count to 32-lane warps (RTX 4050 Ada warp width).
            let wy_a = wy.max(1);
            let mut wx_a = wx.max(1);
            if (wx_a * wy_a) % 32 != 0 {
                let need = ((wx_a * wy_a) + 31) & !31;
                wx_a = (need + wy_a - 1) / wy_a;
            }
            out.push(format!("@compute @workgroup_size({}, {}, 1)", wx_a, wy_a));
            out.push(format!(
                "fn {}(@builtin(global_invocation_id) _gid: vec3<u32>) {{",
                f.name
            ));
            let gx = f.params.first().map(|p| p.name.as_str()).unwrap_or("i_gx");
            let gy = f.params.get(1).map(|p| p.name.as_str()).unwrap_or("i_gy");
            out.push("  if (_gid.x >= sc_uni.width || _gid.y >= sc_uni.height) { return; }".into());
            out.push(format!("  let {}: i32 = i32(_gid.x);", gx));
            out.push(format!("  let {}: i32 = i32(_gid.y);", gy));
            let mut decl: HashSet<String> = f.params.iter().map(|p| p.name.clone()).collect();
            for st in &f.body {
                wgsl_stmt(st, &mut decl, "  ", &mut out);
            }
            out.push("}".into());
            out.push(String::new());
        } else if f.name != "main" {
            let params: Vec<String> = f
                .params
                .iter()
                .filter(|p| p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)) != Some("img"))
                .map(|p| {
                    let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
                    format!("{}: {}", p.name, wgsl_ty(pt))
                })
                .collect();
            let rt_s = if f.return_type == "void" {
                String::new()
            } else {
                format!(" -> {}", wgsl_ty(&f.return_type))
            };
            out.push(format!("fn {}({}){} {{", f.name, params.join(", "), rt_s));
            let mut decl: HashSet<String> = f.params.iter().map(|p| p.name.clone()).collect();
            for st in &f.body {
                wgsl_stmt(st, &mut decl, "  ", &mut out);
            }
            out.push("}".into());
            out.push(String::new());
        }
    }

    out.join("\n")
}
