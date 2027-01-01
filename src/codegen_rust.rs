//! Standalone Native Rust Code Generator (`stackc build` -> `.exe`).

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use crate::ast::*;
use crate::codegen_rust_calls::{emit_builtin_call_expr, RsExprEmitter};
use crate::telemetry::CompileReport;
use crate::tokens::{default_type_size, infer_preset_type};

pub fn emit_rust(program: &Program, report: &CompileReport) -> String {
    emit_rust_with_options(program, report, false)
}

fn push_gc_drop_stmt(
    out: &mut Vec<String>,
    indent: &str,
    vname: &str,
    sname: &str,
    pt: &str,
    sz: usize,
) {
    let mut s = String::with_capacity(indent.len() + vname.len() + sname.len() + 40);
    s.push_str(indent);
    if pt == "list" {
        let _ = write!(s, "sc_list_gc_drop(&mut {}, {:?}, {});", vname, sname, sz);
    } else {
        let _ = write!(s, "sc_reflect_reclaim({:?}, {});", sname, sz);
    }
    out.push(s);
}

fn scan_expr_reflect(e: &Expr, reflect: &mut bool) {
    match e {
        Expr::Call { name, args, .. } => {
            if name.starts_with("reflect_") { *reflect = true; }
            for a in args { scan_expr_reflect(a, reflect); }
        }
        Expr::BinOp { left, right, .. } => {
            scan_expr_reflect(left, reflect);
            scan_expr_reflect(right, reflect);
        }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            scan_expr_reflect(operand, reflect);
        }
        Expr::MethodCall { args, .. } | Expr::ListLit { elements: args, .. } | Expr::VecLit { elements: args, .. } => {
            for a in args { scan_expr_reflect(a, reflect); }
        }
        Expr::RegionExpr { body, .. } => scan_stmts_reflect(body, reflect),
        _ => {}
    }
}

fn scan_stmts_reflect(stmts: &[Stmt], reflect: &mut bool) {
    for st in stmts {
        match st {
            Stmt::VarAssign { value, .. } | Stmt::IndexAssign { value, .. } => scan_expr_reflect(value, reflect),
            Stmt::If { cond, then_body, else_body, .. } => {
                scan_expr_reflect(cond, reflect);
                scan_stmts_reflect(then_body, reflect);
                scan_stmts_reflect(else_body, reflect);
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                scan_expr_reflect(expr, reflect);
                for cs in cases { scan_stmts_reflect(&cs.body, reflect); }
                scan_stmts_reflect(default_body, reflect);
            }
            Stmt::For { start, end, step, body, .. } => {
                scan_expr_reflect(start, reflect);
                scan_expr_reflect(end, reflect);
                if let Some(s) = step { scan_expr_reflect(s, reflect); }
                scan_stmts_reflect(body, reflect);
            }
            Stmt::While { cond, body, .. } => {
                scan_expr_reflect(cond, reflect);
                scan_stmts_reflect(body, reflect);
            }
            Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => scan_stmts_reflect(body, reflect),
            Stmt::ExprStmt { expr, .. } | Stmt::Yield { value: expr, .. } => scan_expr_reflect(expr, reflect),
            Stmt::Return { value: Some(expr), .. } => scan_expr_reflect(expr, reflect),
            _ => {}
        }
    }
}

fn stmt_mutates_var(stmts: &[Stmt], var: &str) -> bool {
    stmts.iter().any(|st| match st {
        Stmt::VarAssign { name, .. } => name == var,
        Stmt::If { then_body, else_body, .. } => stmt_mutates_var(then_body, var) || stmt_mutates_var(else_body, var),
        Stmt::Switch { cases, default_body, .. } => {
            cases.iter().any(|c| stmt_mutates_var(&c.body, var)) || stmt_mutates_var(default_body, var)
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } | Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => {
            stmt_mutates_var(body, var)
        }
        Stmt::Clear { .. } | Stmt::ParBlock { .. } | Stmt::Spawn { .. } => true,
        _ => false,
    })
}

fn call_uses_sae(name: &str) -> bool {
    name.starts_with("sc_sae_")
        || name.starts_with("sc_sql_")
        || name.starts_with("sc_sha256_")
        || name.starts_with("sc_graph_")
        || name.starts_with("sc_hyp_")
        || name.starts_with("sc_top_")
        || name.starts_with("sc_dynaveo")
        || name.starts_with("sae_")
        || name.starts_with("sai_")
        || name.starts_with("sql_")
        || name.starts_with("sha256_")
        || matches!(
            name,
            "sc_compress_lz"
                | "sc_decompress_lz"
                | "compress_lz"
                | "decompress_lz"
                | "sc_neural_note"
                | "neural_note"
                | "read_file"
                | "write_file"
                | "file_exists"
                | "remove_file"
                | "list_dir"
        )
}

fn scan_expr_runtime_usage(e: &Expr, win32: &mut bool, game: &mut bool, sat: &mut bool, color3: &mut bool, sae: &mut bool) {
    match e {
        Expr::Call { name, args, .. } => {
            if name.starts_with("win_") { *win32 = true; }
            if name.starts_with("game_") { *game = true; }
            if call_uses_sae(name) { *sae = true; }
            if matches!(name.as_str(), "sc_sat_solve" | "sc_sat_solve_opt" | "sc_sat_verify" | "sc_sat_get") {
                *sat = true;
                *color3 = true;
            }
            if matches!(name.as_str(), "sc_color3_solve" | "sc_color3_solve_opt" | "sc_color3_verify" | "sc_color3_get" | "sc_sat_via_color3" | "sc_sat_via_color3_get") {
                *color3 = true;
                *sat = true;
            }
            for a in args { scan_expr_runtime_usage(a, win32, game, sat, color3, sae); }
        }
        Expr::BinOp { left, right, .. } => {
            scan_expr_runtime_usage(left, win32, game, sat, color3, sae);
            scan_expr_runtime_usage(right, win32, game, sat, color3, sae);
        }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            scan_expr_runtime_usage(operand, win32, game, sat, color3, sae);
        }
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
            for el in elements { scan_expr_runtime_usage(el, win32, game, sat, color3, sae); }
        }
        Expr::MatLit { rows, cols, fill, .. } => {
            scan_expr_runtime_usage(rows, win32, game, sat, color3, sae);
            scan_expr_runtime_usage(cols, win32, game, sat, color3, sae);
            if let Some(f) = fill { scan_expr_runtime_usage(f, win32, game, sat, color3, sae); }
        }
        Expr::Index { target, index, index2, .. } => {
            scan_expr_runtime_usage(target, win32, game, sat, color3, sae);
            scan_expr_runtime_usage(index, win32, game, sat, color3, sae);
            if let Some(i2) = index2 { scan_expr_runtime_usage(i2, win32, game, sat, color3, sae); }
        }
        Expr::Slice { target, start, end, .. } => {
            scan_expr_runtime_usage(target, win32, game, sat, color3, sae);
            scan_expr_runtime_usage(start, win32, game, sat, color3, sae);
            scan_expr_runtime_usage(end, win32, game, sat, color3, sae);
        }
        Expr::MethodCall { method, args, .. } => {
            if method == "save_bmp" { *sae = true; }
            for a in args { scan_expr_runtime_usage(a, win32, game, sat, color3, sae); }
        }
        Expr::RegionExpr { body, .. } => scan_stmts_runtime_usage(body, win32, game, sat, color3, sae),
        _ => {}
    }
}

fn scan_stmts_runtime_usage(stmts: &[Stmt], win32: &mut bool, game: &mut bool, sat: &mut bool, color3: &mut bool, sae: &mut bool) {
    for st in stmts {
        match st {
            Stmt::VarAssign { value, .. } => scan_expr_runtime_usage(value, win32, game, sat, color3, sae),
            Stmt::IndexAssign { index, index2, value, .. } => {
                scan_expr_runtime_usage(index, win32, game, sat, color3, sae);
                if let Some(i2) = index2 { scan_expr_runtime_usage(i2, win32, game, sat, color3, sae); }
                scan_expr_runtime_usage(value, win32, game, sat, color3, sae);
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                scan_expr_runtime_usage(cond, win32, game, sat, color3, sae);
                scan_stmts_runtime_usage(then_body, win32, game, sat, color3, sae);
                scan_stmts_runtime_usage(else_body, win32, game, sat, color3, sae);
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                scan_expr_runtime_usage(expr, win32, game, sat, color3, sae);
                for cs in cases { scan_stmts_runtime_usage(&cs.body, win32, game, sat, color3, sae); }
                scan_stmts_runtime_usage(default_body, win32, game, sat, color3, sae);
            }
            Stmt::For { start, end, step, body, .. } => {
                scan_expr_runtime_usage(start, win32, game, sat, color3, sae);
                scan_expr_runtime_usage(end, win32, game, sat, color3, sae);
                if let Some(s) = step { scan_expr_runtime_usage(s, win32, game, sat, color3, sae); }
                scan_stmts_runtime_usage(body, win32, game, sat, color3, sae);
            }
            Stmt::While { cond, body, .. } => {
                scan_expr_runtime_usage(cond, win32, game, sat, color3, sae);
                scan_stmts_runtime_usage(body, win32, game, sat, color3, sae);
            }
            Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => scan_stmts_runtime_usage(body, win32, game, sat, color3, sae),
            Stmt::ParBlock { tasks, .. } => {
                for t in tasks {
                    if t.callee.starts_with("win_") { *win32 = true; }
                    if t.callee.starts_with("game_") { *game = true; }
                    if call_uses_sae(&t.callee) { *sae = true; }
                    if matches!(t.callee.as_str(), "sc_sat_solve" | "sc_sat_solve_opt" | "sc_sat_verify" | "sc_sat_get") { *sat = true; *color3 = true; }
                    if matches!(t.callee.as_str(), "sc_color3_solve" | "sc_color3_solve_opt" | "sc_color3_verify" | "sc_color3_get" | "sc_sat_via_color3" | "sc_sat_via_color3_get") { *color3 = true; *sat = true; }
                    for a in &t.args { scan_expr_runtime_usage(&a.expr, win32, game, sat, color3, sae); }
                }
            }
            Stmt::Dispatch { width, height, args, .. } => {
                scan_expr_runtime_usage(width, win32, game, sat, color3, sae);
                scan_expr_runtime_usage(height, win32, game, sat, color3, sae);
                for a in args { scan_expr_runtime_usage(&a.expr, win32, game, sat, color3, sae); }
            }
            Stmt::Spawn { call, .. } => {
                if call.callee.starts_with("win_") { *win32 = true; }
                if call.callee.starts_with("game_") { *game = true; }
                if call_uses_sae(&call.callee) { *sae = true; }
                if matches!(call.callee.as_str(), "sc_sat_solve" | "sc_sat_solve_opt" | "sc_sat_verify" | "sc_sat_get") { *sat = true; *color3 = true; }
                if matches!(call.callee.as_str(), "sc_color3_solve" | "sc_color3_solve_opt" | "sc_color3_verify" | "sc_color3_get" | "sc_sat_via_color3" | "sc_sat_via_color3_get") { *color3 = true; *sat = true; }
                for a in &call.args { scan_expr_runtime_usage(&a.expr, win32, game, sat, color3, sae); }
            }
            Stmt::Return { value: Some(v), .. } | Stmt::ExprStmt { expr: v, .. } | Stmt::Yield { value: v, .. } => {
                scan_expr_runtime_usage(v, win32, game, sat, color3, sae);
            }
            Stmt::Cache { target, dst, .. } => {
                scan_expr_runtime_usage(target, win32, game, sat, color3, sae);
                if let Some(d) = dst { scan_expr_runtime_usage(d, win32, game, sat, color3, sae); }
            }
            _ => {}
        }
    }
}

fn rs_ty(ptype: &str) -> &'static str {
    match ptype {
        "i64" | "u64" => "i64",
        "f64" => "f64",
        "bool" => "bool",
        "str" => "String",
        "list" => "ScList",
        "vec2" => "ScVec2",
        "vec3" => "ScVec3",
        "vec4" | "quat" | "rgba" => "ScVec4",
        "mat" => "ScMat",
        "img" => "ScImg",
        "void" => "()",
        _ => "f64",
    }
}

fn rs_param_ty(p: &IOParam) -> String {
    let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
    let base = rs_ty(pt);
    match p.mode.as_str() {
        "out" | "inout" | "reduce" => format!("&mut {}", base),
        "in" if matches!(pt, "list" | "mat" | "str" | "img") => format!("&{}", base),
        _ => base.to_string(),
    }
}

struct RsGenCtx {
    var_types: HashMap<String, String>,
    mut_scalar_params: HashSet<String>,
    mut_ref_params: HashSet<String>,
    in_ref_params: HashSet<String>,
    fn_map: HashMap<String, FnDecl>,
    lib_fns: HashMap<String, FnDecl>,
    var_stacks: HashMap<String, String>,
    var_sizes: HashMap<String, usize>,
    gc_stacks: HashSet<String>,
    all_stacks: HashSet<String>,
    active_stack: Option<String>,
    uses_reflect: bool,
    reg_id: usize,
    loop_id: usize,
    mod_alias: Option<String>,
}

impl RsExprEmitter for RsGenCtx {
    fn expr_type_of(&self, e: &Expr) -> String {
        self.expr_type(e)
    }

    fn emit_expr_str(&mut self, e: &Expr, indent: &str, out: &mut Vec<String>) -> String {
        self.emit_expr(e, indent, out)
    }

    fn var_size_of(&self, var_name: &str) -> Option<usize> {
        self.var_sizes.get(var_name).copied()
    }

    fn var_stack_of(&self, var_name: &str) -> Option<&str> {
        self.var_stacks.get(var_name).map(|s| s.as_str())
    }

    fn emit_var_ref_borrow(&mut self, e: &Expr, indent: &str, out: &mut Vec<String>) -> String {
        match e {
            Expr::VarRef { name: vn, .. } => {
                if self.in_ref_params.contains(vn) {
                    vn.clone()
                } else if self.mut_ref_params.contains(vn) {
                    format!("(&*{})", vn)
                } else {
                    format!("&{}", vn)
                }
            }
            _ => format!("&{}", self.emit_expr(e, indent, out)),
        }
    }
}

impl RsGenCtx {
    fn expr_type(&self, e: &Expr) -> String {
        match e {
            Expr::Int { .. } => "i64".into(),
            Expr::Float { .. } => "f64".into(),
            Expr::Bool { .. } => "bool".into(),
            Expr::Str { .. } => "str".into(),
            Expr::ListLit { .. } | Expr::Slice { .. } => "list".into(),
            Expr::VecLit { elements, .. } => match elements.len() {
                2 => "vec2".into(),
                3 => "vec3".into(),
                _ => "vec4".into(),
            },
            Expr::MatLit { .. } => "mat".into(),
            Expr::VarRef { name, .. } => self
                .var_types
                .get(name)
                .cloned()
                .or_else(|| infer_preset_type(name).map(|s| s.to_string()))
                .unwrap_or_else(|| "f64".into()),
            Expr::Pipe { target, .. } => self.expr_type(target),
            Expr::UnaryOp { operand, .. } => self.expr_type(operand),
            Expr::BinOp { op, left, right, .. } => {
                if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||") {
                    "bool".into()
                } else {
                    let lt = self.expr_type(left);
                    let rt = self.expr_type(right);
                    for vt in ["vec4", "quat", "rgba", "vec3", "vec2"] {
                        if lt == vt || rt == vt {
                            return vt.into();
                        }
                    }
                    if lt == "f64" || rt == "f64" || op == "/" {
                        "f64".into()
                    } else {
                        lt
                    }
                }
            }
            Expr::Index { .. } => "f64".into(),
            Expr::Call { name, args, .. } => self.infer_rs_call_expr_type(name, args),
            Expr::MethodCall { target, method, .. } => {
                let key = format!("{}.{}", target, method);
                if let Some(lf) = self.lib_fns.get(&key) {
                    return lf.return_type.clone();
                }
                if matches!(method.as_str(), "len" | "cap" | "rows" | "cols" | "width" | "height" | "save_bmp" | "save_ppm") {
                    "i64".into()
                } else if method == "get" {
                    "rgba".into()
                } else {
                    "f64".into()
                }
            }
            Expr::FieldAccess { field, .. } => match field.as_str() {
                "xy" | "xz" | "yz" | "yx" | "zy" | "zx" | "xx" | "yy" | "zz" | "rg" | "rb" | "gb" => "vec2".into(),
                "xyz" | "xzy" | "yxz" | "zyx" | "rgb" | "bgr" => "vec3".into(),
                "xyzw" | "rgba" | "bgra" => "vec4".into(),
                "width" | "height" | "rows" | "cols" => "i64".into(),
                _ => "f64".into(),
            },
            Expr::RegionExpr { .. } => "f64".into(),
        }
    }

    fn infer_rs_call_expr_type(&self, name: &str, args: &[Expr]) -> String {
        match name {
            "vec2" | "oct_encode" => "vec2".into(),
            "vec3" | "cross" | "reflect" | "refract" | "quat_rotate" | "unpack_q10" | "oct_decode" => "vec3".into(),
            "vec" | "vec4" | "mat4_mul_vec" => "vec4".into(),
            "rgba" => "rgba".into(),
            "quat" | "quat_axis_angle" | "quat_mul" | "quat_slerp" => "quat".into(),
            "img" => "img".into(),
            "mat" | "mat4_identity" | "mat4_mul" | "mat4_perspective" | "mat4_lookat"
            | "mat4_rotate_x" | "mat4_rotate_y" | "mat4_translate" | "mat4_scale" => "mat".into(),
            "len" | "int" | "args_len" | "pid" | "exit_code" | "write_file"
            | "remove_file" | "exec_cmd" | "str_len" | "str_byte" | "str_find"
            | "str_to_int" | "str_split_count" | "win_create" | "win_poll_event"
            | "win_ev_x" | "win_ev_y" | "win_width" | "win_height"
            | "win_first_vis_line" | "win_combo_get_ex" | "win_combo_get_fmt"
            | "win_draw_bmp" | "game_create" | "game_poll" | "game_present"
            | "bit_and" | "bit_or" | "bit_xor" | "bit_shl" | "bit_shr"
            | "bit_not" | "bit_popcnt" | "bit_clz" | "bit_ctz"
            | "bit_rol" | "bit_ror" | "bit_rev" | "bit_bswap"
            | "bit_pdep" | "bit_pext" | "bit_blend"
            | "bit_field_get" | "bit_field_set"
            | "bit_gray_enc" | "bit_gray_dec" | "bit_zigzag_enc" | "bit_zigzag_dec"
            | "bit_morton2_enc" | "bit_morton2_dec_x" | "bit_morton2_dec_y"
            | "bit_morton3_enc" | "bit_morton3_dec"
            | "swar_pack4" | "swar_unpack4" | "swar_add4" | "swar_sub4"
            | "swar_avg4" | "swar_shl4" | "swar_shr4" | "swar_rgba_lerp"
            | "bit_pack_sdf64"
            | "call_depth" | "call_ctx" | "call_set_stride" | "call_set_mode"
            | "call_shl" | "call_shr" | "call_ror" | "call_mask"
            | "call_slice" | "call_pack_frame" | "call_bit_hash"
            | "call_switch_key" | "bit_switch_idx"
            | "poly_num" | "poly_shell" | "poly_enc" | "poly_dec_a" | "poly_dec_b"
            | "poly_tri_enc" | "poly_tri_dec_a" | "poly_tri_dec_b"
            | "poly_sq_enc" | "poly_sq_dec_a" | "poly_sq_dec_b"
            | "poly_cheb_enc" | "poly_cheb_dec_a" | "poly_cheb_dec_b"
            | "poly_hex_enc" | "poly_hex_dec_q" | "poly_hex_dec_r"
            | "poly_dia_enc" | "poly_dia_dec_x" | "poly_dia_dec_y"
            | "poly_tet_enc" | "poly_tet_dec" | "poly_pyr_enc" | "poly_pyr_dec"
            | "poly_cube_enc" | "poly_cube_dec" | "poly_call_enc"
            | "poly4_cheb_enc16" | "poly4_cheb_dec16"
            | "poly4_snake_enc16" | "poly4_snake_dec16"
            | "poly4_split_a16" | "poly4_split_b16" | "poly4_fuse16"
            | "poly4_conflict_mask16"
            | "poly2_cheb_enc32" | "poly2_cheb_dec32"
            | "poly8_snake_enc8" | "poly8_snake_dec8"
            | "altbt_radix" | "altbt_len" | "altbt_digit" | "altbt_pack" | "altbt_unpack"
            | "altbt_swar_add" | "altbt_swar_sub" | "altbt_swar_xor"
            | "altbt_swar_rot_trit" | "altbt_swar_flip_bit" | "altbt_swar_swap"
            | "altbt_swar_bits_pext" | "altbt_swar_trits_eq"
            | "altbt_bij_child" | "altbt_bij_parent" | "altbt_bij_dual_step"
            | "altbt_btb64_subtree" | "altbt_btb64_propagate" | "altbt_call_step"
            | "altbt_swar_gt_mask" | "altbt_swar_min" | "altbt_swar_max"
            | "altbt_swar_gray_enc" | "altbt_swar_gray_dec"
            | "altbt_gray_enc" | "altbt_gray_dec"
            | "altbt_morton23_enc" | "altbt_morton23_dec" | "altbt_bij_depth"
            | "altbt_bal32_pack" | "altbt_bal32_not" | "altbt_bal32_and" | "altbt_bal32_or"
            | "altbt_bal32_mul" | "altbt_bal32_dot" | "altbt_bal32_add_sum" | "altbt_bal32_add_carry"
            | "pack_q16" | "pack_q10"
            | "sizeof" | "reflect_stack_live" | "reflect_stack_reclaimed"
            | "reflect_stack_cap" | "reflect_gc_sweep" | "reflect_fields_count"
            | "sae_safe_write_text" | "sae_sdat_write" | "sql_exec" | "sae_pack"
            | "sae_pack_bundle" | "sae_uninstall_pkg" | "game_play_wav"
            | "sae_extract_icon" | "sae_exec_sandboxed" | "win_set_icon_bmp"
            | "sae_zip_pack" | "sae_pack_sai" | "sc_sat_verify" | "game_mouse_click_x" | "game_mouse_click_y"
            | "game_joy_buttons" => "i64".into(),
            "float" | "dot" | "length" | "distance" | "clock_ms" | "asin" | "acos"
            | "atan2" | "step" | "smoothstep" | "str_to_float"
            | "unpack_q16_x" | "unpack_q16_y" | "hash1" | "noise2" | "noise3"
            | "fbm2" | "fbm3" | "list_sum" | "list_dot" | "reflect_gc_efficiency"
            | "bit_bayer4" | "bit_hash_f01" | "poly_proc_f01" | "game_joy_axis" => "f64".into(),
            "file_exists" | "str_starts_with" | "str_ends_with" | "str_contains"
            | "game_key_down" | "game_key_pressed" | "game_joy_connected"
            | "sae_verify" | "sae_verify_sai" => "bool".into(),
            "str" | "arg_at" | "read_file" | "list_dir" | "path_dir" | "path_name"
            | "exe_dir" | "temp_dir" | "exec_capture" | "str_slice" | "str_replace"
            | "str_trim" | "str_from_byte" | "str_split_at" | "str_escape_json"
            | "str_quote" | "win_get_editor" | "win_open_dlg" | "win_save_dlg"
            | "game_gpu_info" | "game_clipboard_get"
            | "typeof" | "stack_of" | "reflect_stack_info" | "reflect_fn_sig"
            | "sha256_str" | "sha256_file" | "compress_lz" | "decompress_lz"
            | "sae_file_validate" | "sae_file_info" | "sae_safe_read_text" | "sae_sdat_read"
            | "sae_svg_check" | "sql_query" | "sae_inspect" | "sae_exec_capture_sandboxed"
            | "sae_media_list" | "sae_lib_dir" | "sae_install_pkg" | "sae_lib_scan"
            | "sae_json_validate" | "sae_json_get" | "sae_zip_list" | "sae_zip_read"
            | "sae_inspect_sai" | "sae_install_sai" | "sae_base_exs_dir" | "sae_install_runner_system"
            | "sc_top_eval" | "sc_top_batch"
            | "sc_dynaveo" | "sc_dynaveo_get" | "sc_neural_note"
            | "sc_graph_solve" | "sc_graph_assess" | "sc_graph_get"
            | "sc_sat_solve" | "sc_sat_solve_opt" | "sc_sat_get"
            | "sc_color3_solve" | "sc_color3_solve_opt" | "sc_color3_get"
            | "sc_sat_via_color3" | "sc_sat_via_color3_get"
            | "altbt_str"
            | "sae_env" | "sae_profile" | "sae_ai_cmd" | "win_open_sae_dlg" => "str".into(),
            "win_set_editor" | "win_set_output" | "win_set_codegen" | "win_set_title"
            | "win_set_tab" | "win_layout" | "win_combo_add_ex" | "win_combo_sel_ex"
            | "win_begin_paint" | "win_end_paint" | "win_invalidate" | "win_fill_rect"
            | "win_draw_text" | "win_hl_begin" | "win_hl_span" | "win_hl_end"
            | "win_copy_clip" | "win_destroy" | "win_set_canvas_mode" | "win_attach_console"
            | "game_hud_begin" | "game_hud_rect" | "game_hud_text" | "game_hud_end"
            | "game_sleep_ms" | "game_destroy" | "game_stop_audio" | "game_clipboard_set" => "void".into(),
            "abs" | "min" | "max" | "floor" | "ceil" | "fract" | "sign" | "sqrt"
            | "rsqrt" | "saturate" | "sin" | "cos" | "tan" | "exp" | "log" | "pow"
            | "modf" | "fma" | "clamp" | "mix" | "normalize" => {
                args.first().map(|a| self.expr_type(a)).unwrap_or_else(|| "f64".into())
            }
            "select" => {
                let t1 = args.get(1).map(|a| self.expr_type(a)).unwrap_or_else(|| "f64".into());
                let t2 = args.get(2).map(|a| self.expr_type(a)).unwrap_or_else(|| t1.clone());
                if t1 == t2 { t1 } else if (t1 == "i64" && t2 == "f64") || (t1 == "f64" && t2 == "i64") { "f64".into() } else { t1 }
            }
            _ => self.fn_map.get(name).map(|f| f.return_type.clone()).unwrap_or_else(|| "f64".into()),
        }
    }

    fn emit_user_or_lib_call_args(
        &mut self,
        params: &[IOParam],
        args: &[Expr],
        indent: &str,
        out: &mut Vec<String>,
    ) -> Vec<String> {
        let mut a_strs = Vec::with_capacity(args.len());
        for (idx, a) in args.iter().enumerate() {
            if let Some(p) = params.get(idx) {
                let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
                if matches!(p.mode.as_str(), "out" | "inout" | "reduce") {
                    let s = match a {
                        Expr::VarRef { name: vn, .. } => {
                            if self.mut_scalar_params.contains(vn) || self.mut_ref_params.contains(vn) {
                                format!("&mut *{}", vn)
                            } else {
                                format!("&mut {}", vn)
                            }
                        }
                        _ => format!("&mut {}", self.emit_expr(a, indent, out)),
                    };
                    a_strs.push(s);
                    continue;
                } else if p.mode == "in" && matches!(pt, "list" | "mat" | "str" | "img") {
                    a_strs.push(self.emit_var_ref_borrow(a, indent, out));
                    continue;
                }
            }
            a_strs.push(self.emit_expr(a, indent, out));
        }
        a_strs
    }

    fn emit_field_access(&mut self, target: &Expr, field: &str, indent: &str, out: &mut Vec<String>) -> String {
        let ts = self.emit_expr(target, indent, out);
        match field {
            "x" | "r" => format!("{}.0[0]", ts),
            "y" | "g" => format!("{}.0[1]", ts),
            "z" | "b" => format!("{}.0[2]", ts),
            "w" | "a" => format!("{}.0[3]", ts),
            "xy" | "rg" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[0], __sw.0[1]) }}", ts),
            "xz" | "rb" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[0], __sw.0[2]) }}", ts),
            "yz" | "gb" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[1], __sw.0[2]) }}", ts),
            "yx" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[1], __sw.0[0]) }}", ts),
            "zy" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[2], __sw.0[1]) }}", ts),
            "zx" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[2], __sw.0[0]) }}", ts),
            "xx" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[0], __sw.0[0]) }}", ts),
            "yy" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[1], __sw.0[1]) }}", ts),
            "zz" => format!("{{ let __sw = {}; ScVec2::new(__sw.0[2], __sw.0[2]) }}", ts),
            "xyz" | "rgb" => format!("{{ let __sw = {}; ScVec3::new(__sw.0[0], __sw.0[1], __sw.0[2]) }}", ts),
            "xzy" => format!("{{ let __sw = {}; ScVec3::new(__sw.0[0], __sw.0[2], __sw.0[1]) }}", ts),
            "yxz" => format!("{{ let __sw = {}; ScVec3::new(__sw.0[1], __sw.0[0], __sw.0[2]) }}", ts),
            "zyx" | "bgr" => format!("{{ let __sw = {}; ScVec3::new(__sw.0[2], __sw.0[1], __sw.0[0]) }}", ts),
            "xyzw" | "rgba" => ts,
            "bgra" => format!("{{ let __sw = {}; ScVec4::new(__sw.0[2], __sw.0[1], __sw.0[0], __sw.0[3]) }}", ts),
            "width" => format!("{}.width()", ts),
            "height" => format!("{}.height()", ts),
            "rows" => format!("{}.rows()", ts),
            "cols" => format!("{}.cols()", ts),
            _ => format!("{}.{}", ts, field),
        }
    }

    fn emit_expr(&mut self, e: &Expr, indent: &str, out: &mut Vec<String>) -> String {
        match e {
            Expr::Int { val, .. } => format!("{}_i64", val),
            Expr::Float { val, .. } => {
                if val.is_nan() {
                    "f64::NAN".to_string()
                } else if *val == f64::INFINITY {
                    "f64::INFINITY".to_string()
                } else if *val == f64::NEG_INFINITY {
                    "f64::NEG_INFINITY".to_string()
                } else {
                    let s = format!("{:?}", val);
                    if s.contains('.') || s.contains('e') { s } else { format!("{}.0", s) }
                }
            }
            Expr::Bool { val, .. } => val.to_string(),
            Expr::Str { val, .. } => format!("{:?}.to_string()", val),
            Expr::VarRef { name, .. } => {
                if self.mut_scalar_params.contains(name) {
                    format!("(*{})", name)
                } else if self.var_types.get(name).map(|s| s.as_str()) == Some("str") {
                    format!("{}.clone()", name)
                } else {
                    name.clone()
                }
            }
            Expr::Pipe { target, .. } => self.emit_expr(target, indent, out),
            Expr::UnaryOp { op, operand, .. } => format!("({}{})", op, self.emit_expr(operand, indent, out)),
            Expr::BinOp { op, left, right, .. } => {
                let lt = self.expr_type(left);
                let rt = self.expr_type(right);
                let ls = self.emit_expr(left, indent, out);
                let rs = self.emit_expr(right, indent, out);
                if op == "+" && (lt == "str" || rt == "str") {
                    return format!("format!(\"{{}}{{}}\", {}, {})", ls, rs);
                }
                if matches!(op.as_str(), "==" | "!=") && lt == "str" && rt == "str" {
                    return format!("((&({})).as_str() {} (&({})).as_str())", ls, op, rs);
                }
                if op == "/" {
                    let ls_f = if lt == "i64" { format!("({} as f64)", ls) } else { ls };
                    let rs_f = if rt == "i64" { format!("({} as f64)", rs) } else { rs };
                    return format!("({} / {})", ls_f, rs_f);
                }
                if matches!(op.as_str(), "+" | "-" | "*" | "%" | "==" | "!=" | "<" | "<=" | ">" | ">=") && lt != rt {
                    let ls_f = if lt == "i64" { format!("({} as f64)", ls) } else { ls };
                    let rs_f = if rt == "i64" { format!("({} as f64)", rs) } else { rs };
                    return format!("({} {} {})", ls_f, op, rs_f);
                }
                format!("({} {} {})", ls, op, rs)
            }
            Expr::ListLit { elements, .. } => {
                let els: Vec<String> = elements
                    .iter()
                    .map(|x| {
                        let t = self.expr_type(x);
                        let s = self.emit_expr(x, indent, out);
                        if t == "i64" { format!("({} as f64)", s) } else { s }
                    })
                    .collect();
                format!("ScList::new(64, vec![{}])", els.join(", "))
            }
            Expr::VecLit { elements, .. } => {
                let mut els: Vec<String> = elements
                    .iter()
                    .take(4)
                    .map(|x| {
                        let t = self.expr_type(x);
                        let s = self.emit_expr(x, indent, out);
                        if t == "i64" { format!("({} as f64)", s) } else { s }
                    })
                    .collect();
                match elements.len() {
                    2 => format!("ScVec2::new({}, {})", els[0], els[1]),
                    3 => format!("ScVec3::new({}, {}, {})", els[0], els[1], els[2]),
                    _ => {
                        while els.len() < 4 { els.push("0.0".into()); }
                        format!("ScVec4::new({}, {}, {}, {})", els[0], els[1], els[2], els[3])
                    }
                }
            }
            Expr::MatLit { rows, cols, fill, .. } => {
                let r = self.emit_expr(rows, indent, out);
                let c = self.emit_expr(cols, indent, out);
                let f = fill.as_ref().map(|x| self.emit_expr(x, indent, out)).unwrap_or_else(|| "0.0".into());
                format!("ScMat::new(({}) as usize, ({}) as usize, ({}) as f64)", r, c, f)
            }
            Expr::Index { target, index, index2, .. } => {
                let tt = self.expr_type(target);
                let ts = self.emit_expr(target, indent, out);
                let is = self.emit_expr(index, indent, out);
                if matches!(tt.as_str(), "vec2" | "vec3" | "vec4" | "quat" | "rgba") {
                    format!("{}.0[(({}) as isize).max(0) as usize]", ts, is)
                } else if tt == "mat" {
                    let i2 = index2.as_ref().map(|x| self.emit_expr(x, indent, out)).unwrap_or_else(|| "0".into());
                    format!("{}.data[(({}) as isize).max(0) as usize * {}.cols + (({}) as isize).max(0) as usize]", ts, is, ts, i2)
                } else {
                    format!("{}.data[(({}) as isize).max(0) as usize]", ts, is)
                }
            }
            Expr::Slice { target, start, end, .. } => {
                let ts = self.emit_expr(target, indent, out);
                let ss = self.emit_expr(start, indent, out);
                let es = self.emit_expr(end, indent, out);
                format!(
                    "{{ let _sl_v = &{ts}; let _sl_n = _sl_v.data.len(); let _sl_s = ((({ss}) as isize).max(0) as usize).min(_sl_n); let _sl_e = ((({es}) as isize).max(0) as usize).clamp(_sl_s, _sl_n); ScList::new(64, _sl_v.data[_sl_s.._sl_e].to_vec()) }}"
                )
            }
            Expr::Call { name, args, .. } => {
                if let Some(s) = emit_builtin_call_expr(self, name, args, indent, out) {
                    return s;
                }
                let params = self
                    .fn_map
                    .get(name)
                    .or_else(|| self.mod_alias.as_ref().and_then(|al| self.lib_fns.get(&format!("{}.{}", al, name))))
                    .map(|f| f.params.clone())
                    .unwrap_or_default();
                let a_strs = self.emit_user_or_lib_call_args(&params, args, indent, out);
                format!("{}({})", name, a_strs.join(", "))
            }
            Expr::MethodCall { target, method, args, .. } => {
                let key = format!("{}.{}", target, method);
                if let Some(lf) = self.lib_fns.get(&key).cloned() {
                    let a_strs = self.emit_user_or_lib_call_args(&lf.params, args, indent, out);
                    return format!("lib_{}::{}({})", target, method, a_strs.join(", "));
                }
                let mut a_strs = Vec::new();
                for (idx, a) in args.iter().enumerate() {
                    let t = self.expr_type(a);
                    let s = self.emit_expr(a, indent, out);
                    if method == "push" && t == "i64" {
                        a_strs.push(format!("({} as f64)", s));
                    } else if method == "extend" || method == "save_bmp" || method == "save_ppm" {
                        a_strs.push(format!("&{}", s));
                    } else if (method == "set" || method == "get") && idx < 2 && t != "i64" {
                        a_strs.push(format!("({} as i64)", s));
                    } else {
                        a_strs.push(s);
                    }
                }
                format!("{}.{}({})", target, method, a_strs.join(", "))
            }
            Expr::FieldAccess { target, field, .. } => self.emit_field_access(target, field, indent, out),
            Expr::RegionExpr { body, .. } => {
                self.reg_id += 1;
                let lbl = format!("'reg_{}", self.reg_id);
                out.push(format!("{}let __reg_val = {}: {{", indent, lbl));
                let sub_ind = format!("{}  ", indent);
                let mut saved = self.var_types.clone();
                let mut yielded = false;
                for st in body {
                    if let Stmt::Yield { value, .. } = st {
                        let vs = self.emit_expr(value, &sub_ind, out);
                        out.push(format!("{}break {} {};", sub_ind, lbl, vs));
                        yielded = true;
                    } else {
                        self.emit_stmt(st, &sub_ind, out, Some(&lbl));
                    }
                }
                self.var_types = std::mem::take(&mut saved);
                if !yielded {
                    out.push(format!("{}break {} 0.0;", sub_ind, lbl));
                }
                out.push(format!("{}}};", indent));
                "__reg_val".into()
            }
        }
    }

    fn emit_clear_stack(&mut self, name: &str, indent: &str, out: &mut Vec<String>) {
        let mut buf = String::with_capacity(indent.len() + name.len() + 48);
        let _ = write!(buf, "{}// clear @stack({}) (O(1) stack reset)", indent, name);
        out.push(buf);
        for (vn, sn) in &self.var_stacks {
            if sn == name && self.var_types.get(vn).map(|t| t.as_str()) == Some("list") {
                let mut line = String::with_capacity(indent.len() + vn.len() + 10);
                let _ = write!(line, "{}{}.clear();", indent, vn);
                out.push(line);
            }
        }
        if self.uses_reflect && self.all_stacks.contains(name) {
            let mut line = String::with_capacity(indent.len() + name.len() + 36);
            let _ = write!(line, "{}let _ = sc_reflect_clear_stack({:?});", indent, name);
            out.push(line);
        }
    }

    fn emit_par_block(&mut self, tasks: &[ParTaskCall], indent: &str, out: &mut Vec<String>) {
        let mut sbuf = String::with_capacity(128);
        let _ = write!(sbuf, "{}std::thread::scope(|__s| {{", indent);
        out.push(sbuf);
        let mut handles: Vec<(String, Vec<(String, String, &'static str)>)> = Vec::with_capacity(tasks.len());
        let mut prep_lines: Vec<String> = Vec::with_capacity(8);
        let mut call_args: Vec<String> = Vec::with_capacity(8);
        let mut ret_exprs: Vec<String> = Vec::with_capacity(4);
        let mut pat: Vec<String> = Vec::with_capacity(4);
        let mut tmp = String::with_capacity(32);

        for (idx, task) in tasks.iter().enumerate() {
            let callee = self.fn_map.get(&task.callee).cloned();
            prep_lines.clear();
            call_args.clear();
            ret_exprs.clear();
            let mut out_assigns: Vec<(String, String, &'static str)> = Vec::with_capacity(4);

            for (a_idx, arg) in task.args.iter().enumerate() {
                let param_opt = callee.as_ref().and_then(|c| c.params.get(a_idx));
                let mode = param_opt.map(|p| p.mode.as_str()).unwrap_or(&arg.mode);
                let pt = param_opt
                    .and_then(|p| p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)))
                    .unwrap_or("f64");
                let arg_s = self.emit_expr(&arg.expr, indent, out);
                tmp.clear();
                match mode {
                    "out" | "inout" => {
                        let _ = write!(tmp, "__out_{}_{}", idx, a_idx);
                        let mut pl = String::with_capacity(64);
                        if mode == "out" && pt == "list" {
                            let _ = write!(pl, "let mut {} = ScList::new({}.cap, Vec::new());", tmp, arg_s);
                        } else {
                            let _ = write!(pl, "let mut {} = {}.clone();", tmp, arg_s);
                        }
                        prep_lines.push(pl);
                        let mut ca = String::with_capacity(tmp.len() + 5);
                        let _ = write!(ca, "&mut {}", tmp);
                        call_args.push(ca);
                        ret_exprs.push(tmp.clone());
                        out_assigns.push((arg_s, tmp.clone(), "assign"));
                    }
                    "reduce" => {
                        let op = param_opt.and_then(|p| p.reduce_op.as_deref()).or(arg.reduce_op.as_deref()).unwrap_or("+");
                        let _ = write!(tmp, "__red_{}_{}", idx, a_idx);
                        let init = match op {
                            "*" => "1.0",
                            "min" => "f64::INFINITY",
                            "max" => "f64::NEG_INFINITY",
                            _ => "0.0",
                        };
                        let mut pl = String::with_capacity(48);
                        let _ = write!(pl, "let mut {} = {};", tmp, init);
                        prep_lines.push(pl);
                        let mut ca = String::with_capacity(tmp.len() + 5);
                        let _ = write!(ca, "&mut {}", tmp);
                        call_args.push(ca);
                        ret_exprs.push(tmp.clone());
                        let tag = match op {
                            "*" => "reduce:*",
                            "min" => "reduce:min",
                            "max" => "reduce:max",
                            _ => "reduce:+",
                        };
                        out_assigns.push((arg_s, tmp.clone(), tag));
                    }
                    "in" if matches!(pt, "list" | "mat" | "str" | "img") => {
                        let _ = write!(tmp, "__in_{}_{}", idx, a_idx);
                        let mut pl = String::with_capacity(48);
                        let _ = write!(pl, "let {} = {}.clone();", tmp, arg_s);
                        prep_lines.push(pl);
                        let mut ca = String::with_capacity(tmp.len() + 1);
                        let _ = write!(ca, "&{}", tmp);
                        call_args.push(ca);
                    }
                    _ => {
                        let _ = write!(tmp, "__val_{}_{}", idx, a_idx);
                        let mut pl = String::with_capacity(48);
                        let _ = write!(pl, "let {} = {};", tmp, arg_s);
                        prep_lines.push(pl);
                        call_args.push(tmp.clone());
                    }
                }
            }

            let mut hname = String::with_capacity(16);
            let _ = write!(hname, "__h_{}", idx);
            for pl in &prep_lines {
                let mut ln = String::with_capacity(indent.len() + pl.len() + 2);
                let _ = write!(ln, "{}  {}", indent, pl);
                out.push(ln);
            }
            let mut sp = String::with_capacity(128);
            let _ = write!(sp, "{}  let {} = __s.spawn(move || {{ {}({}); ({}) }});", indent, hname, task.callee, call_args.join(", "), ret_exprs.join(", "));
            out.push(sp);
            handles.push((hname, out_assigns));
        }

        for (hname, assigns) in handles {
            if assigns.is_empty() {
                let mut ln = String::with_capacity(indent.len() + hname.len() + 32);
                let _ = write!(ln, "{}  let _ = {}.join().unwrap();", indent, hname);
                out.push(ln);
            } else {
                pat.clear();
                for (_, t, _) in &assigns {
                    let mut p = String::with_capacity(t.len() + 4);
                    let _ = write!(p, "__r_{}", t);
                    pat.push(p);
                }
                let mut jln = String::with_capacity(128);
                let _ = write!(jln, "{}  let ({}) = {}.join().unwrap();", indent, pat.join(", "), hname);
                out.push(jln);
                for (dst, t, kind) in assigns {
                    let mut aln = String::with_capacity(indent.len() + dst.len() + t.len() + 16);
                    if kind == "assign" {
                        let _ = write!(aln, "{}  {} = __r_{};", indent, dst, t);
                    } else if kind == "reduce:+" {
                        let _ = write!(aln, "{}  {} += __r_{};", indent, dst, t);
                    } else if kind == "reduce:*" {
                        let _ = write!(aln, "{}  {} *= __r_{};", indent, dst, t);
                    } else if kind == "reduce:min" {
                        let _ = write!(aln, "{}  {} = ({}).min(__r_{});", indent, dst, dst, t);
                    } else if kind == "reduce:max" {
                        let _ = write!(aln, "{}  {} = ({}).max(__r_{});", indent, dst, dst, t);
                    }
                    if !aln.is_empty() {
                        out.push(aln);
                    }
                }
            }
        }
        let mut end_b = String::with_capacity(indent.len() + 4);
        let _ = write!(end_b, "{}}});", indent);
        out.push(end_b);
    }

    fn emit_block(&mut self, stmts: &[Stmt], indent: &str, out: &mut Vec<String>, reg_lbl: Option<&str>) {
        let gc_plan = crate::verifier::compute_gc_last_use(stmts, &self.gc_stacks, self.active_stack.as_deref());
        for (idx, st) in stmts.iter().enumerate() {
            self.emit_stmt(st, indent, out, reg_lbl);
            if let Some(drops) = gc_plan.get(&idx) {
                for (vname, sname) in drops {
                    let sz = self.var_sizes.get(vname).copied().unwrap_or(8);
                    let pt = self.var_types.get(vname).map(|s| s.as_str()).unwrap_or("f64");
                    push_gc_drop_stmt(out, indent, vname, sname, pt, sz);
                }
            }
        }
    }

    fn emit_var_assign_stmt(
        &mut self,
        name: &str,
        value: &Expr,
        op: &str,
        capacity: Option<usize>,
        cap2: Option<usize>,
        stack_name: Option<&String>,
        explicit_type: Option<&String>,
        indent: &str,
        out: &mut Vec<String>,
    ) {
        let eff_stack = stack_name.cloned().or_else(|| self.active_stack.clone());
        if let Some(ref sn) = eff_stack {
            self.var_stacks.insert(name.to_string(), sn.clone());
        }
        if !self.var_types.contains_key(name) {
            let ptype = explicit_type.map(|s| s.as_str()).or_else(|| infer_preset_type(name)).unwrap_or("f64").to_string();
            self.var_types.insert(name.to_string(), ptype.clone());
            let mut sz_cap = capacity;
            let mut sz_c2 = cap2;
            if ptype == "list" && sz_cap.is_none() {
                if let Expr::ListLit { elements, .. } = value {
                    sz_cap = Some(elements.len().max(64));
                } else {
                    sz_cap = Some(64);
                }
            } else if ptype == "img" && (sz_cap.is_none() || sz_c2.is_none()) {
                if let Expr::Call { name: cn, args, .. } = value {
                    if cn == "img" && args.len() >= 2 {
                        if let (Expr::Int { val: w, .. }, Expr::Int { val: h, .. }) = (&args[0], &args[1]) {
                            sz_cap = Some((*w).max(1) as usize);
                            sz_c2 = Some((*h).max(1) as usize);
                        }
                    }
                }
            }
            let vbytes = default_type_size(&ptype, sz_cap, sz_c2);
            self.var_sizes.insert(name.to_string(), vbytes);
            if let Expr::ListLit { elements, .. } = value {
                let els: Vec<String> = elements
                    .iter()
                    .map(|x| {
                        let t = self.expr_type(x);
                        let s = self.emit_expr(x, indent, out);
                        if t == "i64" { format!("({} as f64)", s) } else { s }
                    })
                    .collect();
                let cap = capacity.unwrap_or(64);
                out.push(format!("{}let mut {} = ScList::new({}, vec![{}]);", indent, name, cap, els.join(", ")));
            } else {
                let vt = self.expr_type(value);
                let mut vs = self.emit_expr(value, indent, out);
                if ptype == "f64" && vt == "i64" {
                    vs = format!("({} as f64)", vs);
                } else if ptype == "i64" && vt == "f64" {
                    vs = format!("({} as i64)", vs);
                }
                out.push(format!("{}let mut {} = {};", indent, name, vs));
            }
            if self.uses_reflect {
                if let Some(ref sn) = eff_stack {
                    if self.all_stacks.contains(sn) {
                        out.push(format!("{}sc_reflect_alloc({:?}, {});", indent, sn, vbytes));
                    }
                }
            }
        } else {
            let vt = self.expr_type(value);
            let ptype = self.var_types.get(name).cloned().unwrap_or_else(|| "f64".into());
            let mut vs = self.emit_expr(value, indent, out);
            if ptype == "f64" && vt == "i64" {
                vs = format!("({} as f64)", vs);
            } else if ptype == "i64" && vt == "f64" {
                vs = format!("({} as i64)", vs);
            }
            let lhs = if self.mut_scalar_params.contains(name) || self.mut_ref_params.contains(name) {
                format!("*{}", name)
            } else {
                name.to_string()
            };
            if ptype == "str" && op == "+=" {
                out.push(format!("{}{{ let __sadd = format!(\"{{}}\", {}); {}.push_str(&__sadd); }}", indent, vs, name));
            } else {
                out.push(format!("{}{} {} {};", indent, lhs, op, vs));
            }
        }
    }

    fn emit_dispatch_stmt(
        &mut self,
        kernel: &str,
        width: &Expr,
        height: &Expr,
        args: &[ParCallArg],
        indent: &str,
        out: &mut Vec<String>,
    ) {
        let ws = self.emit_expr(width, indent, out);
        let hs = self.emit_expr(height, indent, out);
        out.push(format!("{}let __disp_w = ({}) as usize;", indent, ws));
        out.push(format!("{}let __disp_h = ({}) as usize;", indent, hs));
        let callee = self.fn_map.get(kernel).cloned();
        let mut img_var: Option<String> = None;
        let mut call_args = vec!["__gx as i64".to_string(), "__gy as i64".to_string()];
        for (idx, a) in args.iter().enumerate() {
            let param_opt = callee.as_ref().and_then(|f| f.params.get(idx + 2));
            let pt = param_opt.and_then(|p| p.type_name.as_deref().or_else(|| infer_preset_type(&p.name))).unwrap_or("f64");
            let mode = param_opt.map(|p| p.mode.as_str()).unwrap_or(a.mode.as_str());
            if pt == "img" && matches!(mode, "out" | "inout") && img_var.is_none() {
                let es = self.emit_expr(&a.expr, indent, out);
                img_var = Some(es);
                call_args.push("&mut *__band".into());
            } else if matches!(pt, "list" | "mat" | "str" | "img") {
                let cname = format!("__d_arg_{}", idx);
                let ref_expr = match &a.expr {
                    Expr::VarRef { name: vn, .. } => {
                        if self.in_ref_params.contains(vn) {
                            vn.clone()
                        } else if self.mut_ref_params.contains(vn) {
                            format!("&*{}", vn)
                        } else {
                            format!("&{}", vn)
                        }
                    }
                    _ => {
                        let es = self.emit_expr(&a.expr, indent, out);
                        let own = format!("__d_own_{}", idx);
                        out.push(format!("{}let {} = {};", indent, own, es));
                        format!("&{}", own)
                    }
                };
                out.push(format!("{}let {} = {};", indent, cname, ref_expr));
                call_args.push(cname);
            } else {
                let es = self.emit_expr(&a.expr, indent, out);
                let cname = format!("__d_arg_{}", idx);
                out.push(format!("{}let {} = {};", indent, cname, es));
                call_args.push(cname);
            }
        }
        if let Some(iv) = img_var {
            out.push(format!("{}sc_dispatch_img(&mut {}, __disp_w, __disp_h, |__y0, __y1, __band| {{", indent, iv));
            out.push(format!("{}  for __gy in __y0..__y1 {{", indent));
            out.push(format!("{}    for __gx in 0..__disp_w {{", indent));
            out.push(format!("{}      {}({});", indent, kernel, call_args.join(", ")));
            out.push(format!("{}    }}", indent));
            out.push(format!("{}  }}", indent));
            out.push(format!("{}}});", indent));
        } else {
            let workers = "std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 24).min(__disp_h.max(1))";
            out.push(format!("{}let __workers = {};", indent, workers));
            out.push(format!("{}let __rows_per_band = (__disp_h + __workers - 1) / __workers;", indent));
            out.push(format!("{}std::thread::scope(|__s| {{", indent));
            out.push(format!("{}  for __tid in 0..__workers {{", indent));
            out.push(format!("{}    let __y0 = __tid * __rows_per_band;", indent));
            out.push(format!("{}    let __y1 = ((__tid + 1) * __rows_per_band).min(__disp_h);", indent));
            out.push(format!("{}    if __y0 >= __y1 {{ continue; }}", indent));
            out.push(format!("{}    __s.spawn(move || {{", indent));
            out.push(format!("{}      for __gy in __y0..__y1 {{", indent));
            out.push(format!("{}        for __gx in 0..__disp_w {{", indent));
            out.push(format!("{}          {}({});", indent, kernel, call_args.join(", ")));
            out.push(format!("{}        }}", indent));
            out.push(format!("{}      }}", indent));
            out.push(format!("{}    }});", indent));
            out.push(format!("{}  }}", indent));
            out.push(format!("{}}});", indent));
        }
    }

    fn emit_stmt(&mut self, st: &Stmt, indent: &str, out: &mut Vec<String>, reg_lbl: Option<&str>) {
        match st {
            Stmt::VarAssign { name, value, op, capacity, cap2, stack_name, explicit_type, .. } => {
                self.emit_var_assign_stmt(name, value, op, *capacity, *cap2, stack_name.as_ref(), explicit_type.as_ref(), indent, out);
            }
            Stmt::IndexAssign { target, index, index2, value, op, .. } => {
                let tt = self.var_types.get(target).cloned().unwrap_or_else(|| "list".into());
                let is = self.emit_expr(index, indent, out);
                let vt = self.expr_type(value);
                let mut vs = self.emit_expr(value, indent, out);
                if vt == "i64" { vs = format!("({} as f64)", vs); }
                if matches!(tt.as_str(), "vec2" | "vec3" | "vec4" | "quat" | "rgba") {
                    out.push(format!("{}{}.0[(({}) as i64).max(0) as usize] {} {};", indent, target, is, op, vs));
                } else if tt == "mat" {
                    let i2 = index2.as_ref().map(|x| self.emit_expr(x, indent, out)).unwrap_or_else(|| "0".into());
                    out.push(format!("{}{}.data[(({}) as i64).max(0) as usize * {}.cols + (({}) as i64).max(0) as usize] {} {};", indent, target, is, target, i2, op, vs));
                } else {
                    out.push(format!("{}{}.data[(({}) as i64).max(0) as usize] {} {};", indent, target, is, op, vs));
                }
            }
            Stmt::Clear { targets, .. } => {
                for t in targets {
                    match t {
                        ClearTarget::ListSlice { name, start, end, .. } => {
                            let s = self.emit_expr(start, indent, out);
                            let e = self.emit_expr(end, indent, out);
                            out.push(format!("{}{}.clear_slice(({}) as usize, ({}) as usize);", indent, name, s, e));
                        }
                        ClearTarget::ListMethod { name, method, arg, .. } => {
                            let a = self.emit_expr(arg, indent, out);
                            out.push(format!("{}{}.clear_{}(({}) as usize);", indent, name, method, a));
                        }
                        ClearTarget::Var { name, .. } => out.push(format!("{}// clear {} (stack reclaimed)", indent, name)),
                        ClearTarget::Wildcard { pattern, .. } => out.push(format!("{}// clear wildcard {}", indent, pattern)),
                        ClearTarget::Range { prefix, start, end, .. } => out.push(format!("{}// clear range {}[{}..{}]", indent, prefix, start, end)),
                        ClearTarget::Stack { name, .. } => self.emit_clear_stack(name, indent, out),
                    }
                }
            }
            Stmt::Cache { op, target, .. } => {
                out.push(format!("{}// @cache {} {:?}", indent, op, match target { Expr::VarRef { name, .. } => name.as_str(), _ => "slice" }));
            }
            Stmt::Region { body, stack_name, target_var, .. } => {
                self.reg_id += 1;
                let lbl = format!("'reg_{}", self.reg_id);
                if let Some(ref tv) = target_var {
                    let pt = infer_preset_type(tv).unwrap_or("f64").to_string();
                    let is_new = !self.var_types.contains_key(tv);
                    self.var_types.insert(tv.clone(), pt);
                    if is_new { out.push(format!("{}let mut {} = {}: {{", indent, tv, lbl)); }
                    else { out.push(format!("{}{} = {}: {{", indent, tv, lbl)); }
                } else {
                    out.push(format!("{}{}: {{", indent, lbl));
                }
                let sub_ind = format!("{}  ", indent);
                let mut saved = self.var_types.clone();
                let saved_active = self.active_stack.clone();
                if let Some(sn) = stack_name { self.active_stack = Some(sn.clone()); }
                self.emit_block(body, &sub_ind, out, Some(&lbl));
                self.active_stack = saved_active;
                self.var_types = std::mem::take(&mut saved);
                out.push(format!("{}}};", indent));
            }
            Stmt::Yield { value, .. } => {
                let vs = self.emit_expr(value, indent, out);
                if let Some(lbl) = reg_lbl { out.push(format!("{}break {} {};", indent, lbl, vs)); }
            }
            Stmt::ParBlock { tasks, .. } => self.emit_par_block(tasks, indent, out),
            Stmt::Spawn { handle_var, call, .. } => {
                let callee = self.fn_map.get(&call.callee).cloned();
                let mut call_args = Vec::new();
                for (a_idx, arg) in call.args.iter().enumerate() {
                    let param_opt = callee.as_ref().and_then(|c| c.params.get(a_idx));
                    let mode = param_opt.map(|p| p.mode.as_str()).unwrap_or(&arg.mode);
                    let pt = param_opt.and_then(|p| p.type_name.as_deref().or_else(|| infer_preset_type(&p.name))).unwrap_or("f64");
                    let arg_s = self.emit_expr(&arg.expr, indent, out);
                    if matches!(mode, "out" | "inout" | "reduce") { call_args.push(format!("&mut {}", arg_s)); }
                    else if mode == "in" && matches!(pt, "list" | "mat" | "str" | "img") { call_args.push(format!("&{}", arg_s)); }
                    else { call_args.push(arg_s); }
                }
                out.push(format!("{}// spawn {} (lock-free verified)", indent, handle_var));
                out.push(format!("{}let {} = 1_usize; {}({});", indent, handle_var, call.callee, call_args.join(", ")));
            }
            Stmt::Join { handles, .. } => out.push(format!("{}// join {:?}", indent, handles)),
            Stmt::For { var, start, end, step, body, .. } => {
                let ss = self.emit_expr(start, indent, out);
                let es = self.emit_expr(end, indent, out);
                self.loop_id += 1;
                let lid = self.loop_id;
                let had = self.var_types.contains_key(var);
                self.var_types.insert(var.clone(), "i64".into());
                let const_step = match step {
                    None => Some(1i64),
                    Some(Expr::Int { val, .. }) if *val >= 1 => Some(*val),
                    _ => None,
                };
                let sub_ind = format!("{}  ", indent);
                let saved_vars = self.var_types.clone();
                if let Some(k) = const_step.filter(|_| !stmt_mutates_var(body, var)) {
                    if k == 1 {
                        out.push(format!("{}for {} in ({} as i64)..({} as i64) {{", indent, var, ss, es));
                    } else {
                        out.push(format!("{}for {} in (({} as i64)..({} as i64)).step_by({}_usize) {{", indent, var, ss, es, k));
                    }
                    self.emit_block(body, &sub_ind, out, reg_lbl);
                    self.var_types = saved_vars;
                    out.push(format!("{}}}", indent));
                } else {
                    let st = step.as_ref().map(|x| self.emit_expr(x, indent, out)).unwrap_or_else(|| "1_i64".into());
                    out.push(format!("{}let mut {} = {} as i64;", indent, var, ss));
                    out.push(format!("{}let __end_{} = {} as i64;", indent, lid, es));
                    out.push(format!("{}let __step_{} = {} as i64;", indent, lid, st));
                    out.push(format!("{}let mut __first_{} = true;", indent, lid));
                    out.push(format!("{}loop {{", indent));
                    out.push(format!("{}if __first_{} {{ __first_{} = false; }} else {{ match {}.checked_add(__step_{}) {{ Some(__nx) => {} = __nx, None => break }} }}", sub_ind, lid, lid, var, lid, var));
                    out.push(format!("{}if !((__step_{} > 0 && {} < __end_{}) || (__step_{} < 0 && {} > __end_{})) {{ break; }}", sub_ind, lid, var, lid, lid, var, lid));
                    self.emit_block(body, &sub_ind, out, reg_lbl);
                    self.var_types = saved_vars;
                    out.push(format!("{}}}", indent));
                }
                if !had { self.var_types.remove(var); }
            }
            Stmt::While { cond, bound, body, .. } => {
                self.loop_id += 1;
                let lid = self.loop_id;
                let cs = self.emit_expr(cond, indent, out);
                out.push(format!("{}let mut __wb_{} = 0usize;", indent, lid));
                out.push(format!("{}while __wb_{} < {} && ({}) {{", indent, lid, bound.unwrap_or(10000), cs));
                let sub_ind = format!("{}  ", indent);
                out.push(format!("{}__wb_{} += 1;", sub_ind, lid));
                let saved_vars = self.var_types.clone();
                self.emit_block(body, &sub_ind, out, reg_lbl);
                self.var_types = saved_vars;
                out.push(format!("{}}}", indent));
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                let cs = self.emit_expr(cond, indent, out);
                out.push(format!("{}if {} {{", indent, cs));
                let sub_ind = format!("{}  ", indent);
                let saved_vars = self.var_types.clone();
                self.emit_block(then_body, &sub_ind, out, reg_lbl);
                self.var_types = saved_vars.clone();
                if !else_body.is_empty() {
                    out.push(format!("{}}} else {{", indent));
                    self.emit_block(else_body, &sub_ind, out, reg_lbl);
                    self.var_types = saved_vars;
                }
                out.push(format!("{}}}", indent));
            }
            Stmt::Switch { expr, mode, width, cases, default_body, .. } => {
                let es = self.emit_expr(expr, indent, out);
                let scrut = match mode.as_str() {
                    "call" => format!("sc_call_switch_key(({}) as i64, {}_i64)", es, width.unwrap_or(4)),
                    "bit" => format!("sc_bit_switch_idx(({}) as i64)", es),
                    _ => format!("({}) as i64", es),
                };
                out.push(format!("{}match {} {{", indent, scrut));
                let arm_ind = format!("{}  ", indent);
                let body_ind = format!("{}    ", indent);
                let saved_vars = self.var_types.clone();
                for cs in cases {
                    let pats: Vec<String> = cs.patterns.iter().map(|&(a, b)| match b { Some(h) => format!("{}..={}", a, h), None => a.to_string() }).collect();
                    out.push(format!("{}{} => {{", arm_ind, pats.join(" | ")));
                    self.var_types = saved_vars.clone();
                    self.emit_block(&cs.body, &body_ind, out, reg_lbl);
                    out.push(format!("{}}}", arm_ind));
                }
                if default_body.is_empty() {
                    out.push(format!("{}_ => {{}}", arm_ind));
                } else {
                    out.push(format!("{}_ => {{", arm_ind));
                    self.var_types = saved_vars.clone();
                    self.emit_block(default_body, &body_ind, out, reg_lbl);
                    out.push(format!("{}}}", arm_ind));
                }
                self.var_types = saved_vars;
                out.push(format!("{}}}", indent));
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    let vs = self.emit_expr(v, indent, out);
                    out.push(format!("{}return {};", indent, vs));
                } else {
                    out.push(format!("{}return;", indent));
                }
            }
            Stmt::Break { .. } => out.push(format!("{}break;", indent)),
            Stmt::Continue { .. } => out.push(format!("{}continue;", indent)),
            Stmt::ExprStmt { expr, .. } => {
                let es = self.emit_expr(expr, indent, out);
                out.push(format!("{}{};", indent, es));
            }
            Stmt::ParOver { source, chunk_size, slice_var, out_var, body, .. } => {
                let cs = self.emit_expr(chunk_size, indent, out);
                out.push(format!("{indent}{{ let _po_cs = (({cs}) as isize).max(1) as usize;"));
                out.push(format!("{indent}  for _po_c in {source}.data.chunks(_po_cs) {{"));
                out.push(format!("{indent}    let mut {slice_var} = ScList::new(_po_c.len().max(1), _po_c.to_vec());"));
                let body_ind = format!("{indent}    ");
                let saved_vars = self.var_types.clone();
                self.var_types.insert(slice_var.clone(), "list".to_string());
                self.emit_block(body, &body_ind, out, reg_lbl);
                self.var_types = saved_vars;
                if let Some(ov) = out_var {
                    out.push(format!("{indent}    {ov}.data.extend_from_slice(&{slice_var}.data);"));
                }
                out.push(format!("{indent}  }}"));
                out.push(format!("{indent}}}"));
            }
            Stmt::Dispatch { kernel, width, height, args, .. } => {
                self.emit_dispatch_stmt(kernel, width, height, args, indent, out);
            }
        }
    }
}

fn expr_calls_name(e: &Expr, target: &str) -> bool {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Call { name, args, .. } => {
                if name == target { return true; }
                for a in args { stack.push(a); }
            }
            Expr::BinOp { left, right, .. } => { stack.push(left); stack.push(right); }
            Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => stack.push(operand),
            Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } | Expr::MethodCall { args: elements, .. } => {
                for el in elements { stack.push(el); }
            }
            Expr::MatLit { rows, cols, fill, .. } => {
                stack.push(rows); stack.push(cols);
                if let Some(f) = fill { stack.push(f); }
            }
            Expr::Index { target: t, index, index2, .. } => {
                stack.push(t); stack.push(index);
                if let Some(x) = index2 { stack.push(x); }
            }
            Expr::Slice { target: t, start, end, .. } => { stack.push(t); stack.push(start); stack.push(end); }
            Expr::RegionExpr { body, .. } => if stmts_call_name(body, target) { return true; },
            _ => {}
        }
    }
    false
}

fn stmts_call_name(stmts: &[Stmt], target: &str) -> bool {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(blk) = stack.pop() {
        for st in blk {
            match st {
                Stmt::VarAssign { value, .. } | Stmt::Yield { value, .. } | Stmt::ExprStmt { expr: value, .. } => {
                    if expr_calls_name(value, target) { return true; }
                }
                Stmt::Return { value: Some(v), .. } => if expr_calls_name(v, target) { return true; },
                Stmt::IndexAssign { index, index2, value, .. } => {
                    if expr_calls_name(index, target) || index2.as_ref().map_or(false, |x| expr_calls_name(x, target)) || expr_calls_name(value, target) { return true; }
                }
                Stmt::Clear { targets, .. } => {
                    for t in targets {
                        match t {
                            ClearTarget::ListSlice { start, end, .. } => if expr_calls_name(start, target) || expr_calls_name(end, target) { return true; },
                            ClearTarget::ListMethod { arg, .. } => if expr_calls_name(arg, target) { return true; },
                            _ => {}
                        }
                    }
                }
                Stmt::Cache { target: tg, dst, .. } => if expr_calls_name(tg, target) || dst.as_ref().map_or(false, |x| expr_calls_name(x, target)) { return true; },
                Stmt::If { cond, then_body, else_body, .. } => {
                    if expr_calls_name(cond, target) { return true; }
                    stack.push(then_body); stack.push(else_body);
                }
                Stmt::Switch { expr, cases, default_body, .. } => {
                    if expr_calls_name(expr, target) { return true; }
                    for c in cases { stack.push(&c.body); }
                    stack.push(default_body);
                }
                Stmt::For { start, end, step, body, .. } => {
                    if expr_calls_name(start, target) || expr_calls_name(end, target) || step.as_ref().map_or(false, |x| expr_calls_name(x, target)) { return true; }
                    stack.push(body);
                }
                Stmt::While { cond, body, .. } => { if expr_calls_name(cond, target) { return true; } stack.push(body); }
                Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => stack.push(body),
                Stmt::ParBlock { tasks, .. } => if tasks.iter().any(|t| t.callee == target || t.args.iter().any(|a| expr_calls_name(&a.expr, target))) { return true; },
                Stmt::Spawn { call, .. } => if call.callee == target || call.args.iter().any(|a| expr_calls_name(&a.expr, target)) { return true; },
                Stmt::Dispatch { kernel, width, height, args, .. } => {
                    if kernel == target || expr_calls_name(width, target) || expr_calls_name(height, target) || args.iter().any(|a| expr_calls_name(&a.expr, target)) { return true; }
                }
                _ => {}
            }
        }
    }
    false
}

fn expr_needs_call_guard(e: &Expr) -> bool {
    match e {
        Expr::Call { name, args, .. } => {
            matches!(
                name.as_str(),
                "call_depth" | "call_ctx" | "call_set_stride" | "call_set_mode"
                | "call_shl" | "call_shr" | "call_ror" | "call_mask"
                | "call_slice" | "call_pack_frame" | "call_bit_hash" | "call_switch_key"
                | "poly_call_enc" | "altbt_call_step"
            ) || args.iter().any(expr_needs_call_guard)
        }
        Expr::BinOp { left, right, .. } => expr_needs_call_guard(left) || expr_needs_call_guard(right),
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => expr_needs_call_guard(operand),
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } | Expr::MethodCall { args: elements, .. } => elements.iter().any(expr_needs_call_guard),
        Expr::Index { target, index, index2, .. } => expr_needs_call_guard(target) || expr_needs_call_guard(index) || index2.as_ref().map(|x| expr_needs_call_guard(x)).unwrap_or(false),
        _ => false,
    }
}

fn walk_expr_c(e: &Expr, dc: &mut HashSet<String>) {
    match e {
        Expr::Call { name, args, .. } => {
            dc.insert(name.clone());
            for a in args { walk_expr_c(a, dc); }
        }
        Expr::BinOp { left, right, .. } => { walk_expr_c(left, dc); walk_expr_c(right, dc); }
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => walk_expr_c(operand, dc),
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } | Expr::MethodCall { args: elements, .. } => {
            for a in elements { walk_expr_c(a, dc); }
        }
        Expr::Index { target, index, index2, .. } => {
            walk_expr_c(target, dc); walk_expr_c(index, dc);
            if let Some(x) = index2 { walk_expr_c(x, dc); }
        }
        _ => {}
    }
}

fn stmts_need_call_guard(stmts: &[Stmt], direct_callees: &mut HashSet<String>) -> bool {
    let mut hit = false;
    for s in stmts {
        match s {
            Stmt::VarAssign { value, .. } | Stmt::ExprStmt { expr: value, .. } | Stmt::Yield { value, .. } => {
                walk_expr_c(value, direct_callees);
                hit |= expr_needs_call_guard(value);
            }
            Stmt::IndexAssign { index, index2, value, .. } => {
                walk_expr_c(index, direct_callees);
                if let Some(x) = index2 { walk_expr_c(x, direct_callees); }
                walk_expr_c(value, direct_callees);
                hit |= expr_needs_call_guard(index) || expr_needs_call_guard(value);
            }
            Stmt::Return { value: Some(v), .. } => {
                walk_expr_c(v, direct_callees);
                hit |= expr_needs_call_guard(v);
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                walk_expr_c(cond, direct_callees);
                hit |= expr_needs_call_guard(cond)
                    || stmts_need_call_guard(then_body, direct_callees)
                    || stmts_need_call_guard(else_body, direct_callees);
            }
            Stmt::Switch { expr, mode, cases, default_body, .. } => {
                walk_expr_c(expr, direct_callees);
                if mode == "call" { hit = true; }
                hit |= expr_needs_call_guard(expr);
                for cs in cases { hit |= stmts_need_call_guard(&cs.body, direct_callees); }
                hit |= stmts_need_call_guard(default_body, direct_callees);
            }
            Stmt::For { start, end, step, body, .. } => {
                walk_expr_c(start, direct_callees); walk_expr_c(end, direct_callees);
                if let Some(st) = step { walk_expr_c(st, direct_callees); }
                hit |= stmts_need_call_guard(body, direct_callees);
            }
            Stmt::While { cond, body, .. } => {
                walk_expr_c(cond, direct_callees);
                hit |= expr_needs_call_guard(cond) || stmts_need_call_guard(body, direct_callees);
            }
            Stmt::Region { body, .. } | Stmt::ParOver { body, .. } => {
                hit |= stmts_need_call_guard(body, direct_callees);
            }
            _ => {}
        }
    }
    hit
}

fn init_param_sets(
    params: &[IOParam],
) -> (HashMap<String, String>, HashSet<String>, HashSet<String>, HashSet<String>) {
    let mut vt = HashMap::new();
    let mut msp = HashSet::new();
    let mut mrp = HashSet::new();
    let mut irp = HashSet::new();
    for p in params {
        let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
        vt.insert(p.name.clone(), pt.to_owned());
        if matches!(p.mode.as_str(), "out" | "inout" | "reduce") {
            if matches!(pt, "list" | "mat" | "str" | "img") {
                mrp.insert(p.name.clone());
            } else {
                msp.insert(p.name.clone());
            }
        } else if p.mode == "in" && matches!(pt, "list" | "mat" | "str" | "img") {
            irp.insert(p.name.clone());
        }
    }
    (vt, msp, mrp, irp)
}

fn emit_lib_modules(
    report: &CompileReport,
    fn_map: &HashMap<String, FnDecl>,
    lib_fns: &HashMap<String, FnDecl>,
    gc_stacks: &HashSet<String>,
    all_stacks: &HashSet<String>,
    out: &mut Vec<String>,
) {
    if let Some(ref res) = report.component_resolution {
        for alias in &res.module_order {
            if res.modules.contains_key(alias) {
                let mut alias_prefix = String::with_capacity(alias.len() + 1);
                alias_prefix.push_str(alias);
                alias_prefix.push('.');
                out.push(format!("mod lib_{} {{", alias));
                out.push("  use super::*;".into());
                let mut emitted: HashSet<&str> = HashSet::new();
                let mut sig_buf = String::with_capacity(160);
                for (full, lf) in &res.resolved_fns {
                    if let Some(fname) = full.strip_prefix(alias_prefix.as_str()) {
                        if emitted.insert(fname) {
                            let vis = if lf.is_exported { "pub " } else { "" };
                            let rt = rs_ty(&lf.return_type);
                            let is_lib_rec = stmts_call_name(&lf.body, &lf.name);
                            if lf.body.len() <= 20 && !is_lib_rec && lf.max_depth.is_none() {
                                out.push("  #[inline(always)]".into());
                            }
                            sig_buf.clear();
                            let _ = write!(sig_buf, "  {}fn {}(", vis, lf.name);
                            for (pi, p) in lf.params.iter().enumerate() {
                                if pi > 0 { sig_buf.push_str(", "); }
                                let _ = write!(sig_buf, "mut {}: {}", p.name, rs_param_ty(p));
                            }
                            let _ = write!(sig_buf, ") -> {} {{", rt);
                            out.push(sig_buf.clone());
                            let (vt, msp, mrp, irp) = init_param_sets(&lf.params);
                            let mut ctx = RsGenCtx {
                                var_types: vt,
                                mut_scalar_params: msp,
                                mut_ref_params: mrp,
                                in_ref_params: irp,
                                fn_map: fn_map.clone(),
                                lib_fns: lib_fns.clone(),
                                var_stacks: HashMap::new(),
                                var_sizes: HashMap::new(),
                                gc_stacks: gc_stacks.clone(),
                                all_stacks: all_stacks.clone(),
                                active_stack: None,
                                uses_reflect: true,
                                reg_id: 0,
                                loop_id: 0,
                                mod_alias: Some(alias.clone()),
                            };
                            ctx.emit_block(&lf.body, "    ", out, None);
                            out.push("  }".into());
                        }
                    }
                }
                out.push("}".into());
                out.push(String::new());
            }
        }
    }
}

fn collect_call_ctx_fns(program: &Program, report: &CompileReport) -> HashSet<String> {
    let mut call_ctx_fns: HashSet<String> = HashSet::new();
    let mut callers_rev: HashMap<String, Vec<String>> = HashMap::new();
    for f in &program.functions {
        let mut dc = HashSet::new();
        if stmts_need_call_guard(&f.body, &mut dc) {
            call_ctx_fns.insert(f.name.clone());
        }
        for c in dc {
            callers_rev.entry(c).or_default().push(f.name.clone());
        }
    }
    if let Some(ref res) = report.component_resolution {
        for (full, lf) in &res.resolved_fns {
            let mut dc = HashSet::new();
            if stmts_need_call_guard(&lf.body, &mut dc) {
                call_ctx_fns.insert(full.clone());
                call_ctx_fns.insert(lf.name.clone());
            }
            for c in dc {
                callers_rev.entry(c).or_default().push(full.clone());
            }
        }
    }
    let mut q_cg: Vec<String> = call_ctx_fns.iter().cloned().collect();
    while let Some(cur) = q_cg.pop() {
        if let Some(parents) = callers_rev.get(&cur) {
            for p_fn in parents {
                if p_fn != "main" && call_ctx_fns.insert(p_fn.clone()) {
                    q_cg.push(p_fn.clone());
                }
            }
        }
    }
    call_ctx_fns
}

pub fn emit_rust_with_options(program: &Program, report: &CompileReport, force_sandbox: bool) -> String {
    let mut uses_win32 = false;
    let mut uses_game = false;
    let mut uses_sat = false;
    let mut uses_color3 = false;
    let mut uses_sae = false;
    let mut uses_reflect = program.stacks.iter().any(|s| s.gc_mode != "off");
    for f in &program.functions {
        scan_stmts_runtime_usage(&f.body, &mut uses_win32, &mut uses_game, &mut uses_sat, &mut uses_color3, &mut uses_sae);
        scan_stmts_reflect(&f.body, &mut uses_reflect);
    }
    scan_stmts_runtime_usage(&program.top_stmts, &mut uses_win32, &mut uses_game, &mut uses_sat, &mut uses_color3, &mut uses_sae);
    scan_stmts_reflect(&program.top_stmts, &mut uses_reflect);
    if let Some(ref res) = report.component_resolution {
        for lf in res.resolved_fns.values() {
            scan_stmts_runtime_usage(&lf.body, &mut uses_win32, &mut uses_game, &mut uses_sat, &mut uses_color3, &mut uses_sae);
            scan_stmts_reflect(&lf.body, &mut uses_reflect);
        }
    }
    let strict_sandbox = program.sandbox.offline || program.sandbox.strict_files || force_sandbox;
    if strict_sandbox || uses_game {
        uses_sae = true;
    }
    let mut out = Vec::new();
    out.push("// Generated by stackC Compiler (stackc.exe v4.0) -> Native Rust Executable".into());
    if uses_win32 || uses_game {
        out.push("#![windows_subsystem = \"windows\"]".into());
    }
    out.push("#![allow(unused_variables, unused_mut, unused_assignments, dead_code, unused_parens, non_snake_case, unused_labels)]".into());
    out.push("use std::fmt;".into());
    out.push("use std::fs::File;".into());
    out.push("use std::io::Write;".into());
    out.push("use std::ops::{Add, Sub, Mul, Div, Neg};".into());
    out.push(String::new());
    out.push(format!("const SC_MEM_CAP: usize = {};", program.mem_cap));
    out.push(format!("const SC_CACHE_CAP: usize = {};", program.cache_cap));
    out.push(format!("const SC_CALL_CAP: usize = {};", program.call_cap));
    out.push(format!("const SC_CALL_STRIDE: i64 = {};", program.call_cfg.stride));
    out.push(format!("const SC_CALL_MODE: &str = {:?};", program.call_cfg.mode));
    out.push(format!("const SC_SANDBOX_STRICT: bool = {};", strict_sandbox));
    out.push(String::new());
    out.push(include_str!("../selfhost/core_runtime.rs").into());
    if uses_sae {
        out.push(include_str!("../selfhost/sae_runtime.rs").into());
    } else {
        out.push("mod sc_sae_rt { #[inline(always)] pub fn check_path_safe(_p: &str) -> Result<(), &'static str> { Ok(()) } #[inline(always)] pub fn extract_ext_lower(_p: &str) -> String { String::new() } #[inline(always)] pub fn is_allowed_ext(_e: &str) -> bool { true } } #[inline(always)] fn sc_sae_safe_read_text(_p: &str) -> String { String::new() } #[inline(always)] fn sc_sae_safe_write_text(_p: &str, _c: &str) -> i64 { 0 }".into());
    }
    if uses_sat || uses_color3 {
        out.push(include_str!("../selfhost/hypersat_runtime.rs").into());
        out.push(include_str!("../selfhost/color3_runtime.rs").into());
    }
    if uses_win32 { out.push(include_str!("../selfhost/win32_runtime.rs").into()); }
    if uses_game { out.push(include_str!("../selfhost/game_runtime.rs").into()); }

    let mut fn_map = HashMap::new();
    for f in &program.functions { fn_map.insert(f.name.clone(), f.clone()); }
    let lib_fns = report.component_resolution.as_ref().map(|r| r.resolved_fns.clone()).unwrap_or_default();
    let all_stacks: HashSet<String> = program.stacks.iter().map(|s| s.name.clone()).collect();
    let gc_stacks: HashSet<String> = program.stacks.iter().filter(|s| s.gc_mode != "off").map(|s| s.name.clone()).collect();

    emit_lib_modules(report, &fn_map, &lib_fns, &gc_stacks, &all_stacks, &mut out);
    let call_ctx_fns = collect_call_ctx_fns(program, report);

    let has_user_main = program.functions.iter().any(|f| f.name == "main");
    let fn_order = crate::graph_opt::hyperbolic_focal_fn_order(program);
    for fn_i in fn_order {
        let f = &program.functions[fn_i];
        let rust_name = if f.name == "main" { "sc_main" } else { &f.name };
        let params: Vec<String> = f.params.iter().map(|p| format!("mut {}: {}", p.name, rs_param_ty(p))).collect();
        let rt = rs_ty(&f.return_type);
        let is_self_rec = stmts_call_name(&f.body, &f.name);
        if f.name != "main" && !is_self_rec && f.max_depth.is_none() {
            if f.body.len() <= 6 || f.gpu_workgroup.is_some() { out.push("#[inline(always)]".into()); }
            else if f.body.len() <= 20 { out.push("#[inline]".into()); }
        } else if f.name != "main" && f.gpu_workgroup.is_some() {
            out.push("#[inline(always)]".into());
        }
        out.push(format!("fn {}({}) -> {} {{", rust_name, params.join(", "), rt));
        if f.name != "main" && call_ctx_fns.contains(&f.name) {
            let mut h: u32 = 2166136261;
            for b in f.name.as_bytes() { h = (h ^ (*b as u32)).wrapping_mul(16777619); }
            out.push(format!("  let _sc_cg = ScCallGuard::enter({}_u32);", h));
        }
        let (vt, msp, mrp, irp) = init_param_sets(&f.params);
        let mut ctx = RsGenCtx {
            var_types: vt, mut_scalar_params: msp, mut_ref_params: mrp, in_ref_params: irp,
            fn_map: fn_map.clone(), lib_fns: lib_fns.clone(),
            var_stacks: HashMap::new(), var_sizes: HashMap::new(),
            gc_stacks: gc_stacks.clone(), all_stacks: all_stacks.clone(),
            active_stack: None, uses_reflect, reg_id: 0, loop_id: 0, mod_alias: None,
        };
        ctx.emit_block(&f.body, "  ", &mut out, None);
        out.push("}".into());
        out.push(String::new());
    }

    out.push("fn main() {".into());
    if program.call_cfg.stride != 4 { out.push(format!("  let _ = sc_call_set_stride({}_i64);", program.call_cfg.stride)); }
    let cm_num: i64 = match program.call_cfg.mode.as_str() { "standard" => 0, "bitframe" => 2, "proc" => 3, _ => 1 };
    if cm_num != 0 { out.push(format!("  let _ = sc_call_set_mode({}_i64);", cm_num)); }
    if uses_reflect {
        for sd in &program.stacks {
            let gcm: u8 = match sd.gc_mode.as_str() { "reflect" => 2, "auto" => 1, _ => 0 };
            out.push(format!("  sc_reflect_init_stack({:?}, {}_i64, {}_u8);", sd.name, sd.mem_bytes, gcm));
        }
        for f in &program.functions {
            let ps: Vec<String> = f.params.iter().map(|p| {
                let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
                format!("{} {}: {}", p.mode, p.name, pt)
            }).collect();
            let sig = format!("fn {}({}) -> {}", f.name, ps.join(", "), f.return_type);
            out.push(format!("  sc_reflect_init_fn({:?}, {:?});", f.name, sig));
        }
    }
    let mut ctx = RsGenCtx {
        var_types: HashMap::new(), mut_scalar_params: HashSet::new(),
        mut_ref_params: HashSet::new(), in_ref_params: HashSet::new(),
        fn_map, lib_fns, var_stacks: HashMap::new(), var_sizes: HashMap::new(),
        gc_stacks, all_stacks, active_stack: None, uses_reflect, reg_id: 0, loop_id: 0, mod_alias: None,
    };
    ctx.emit_block(&program.top_stmts, "  ", &mut out, None);
    let main_returns_int = program.functions.iter().find(|f| f.name == "main").map(|f| f.return_type != "void").unwrap_or(false);
    if has_user_main {
        if main_returns_int {
            out.push("  let __rc = sc_main() as i32;".into());
            out.push("  let _ = std::io::Write::flush(&mut std::io::stdout());".into());
            out.push("  std::process::exit(__rc);".into());
        } else {
            out.push("  let _ = sc_main();".into());
        }
    }
    out.push("}".into());
    out.join("\n")
}
