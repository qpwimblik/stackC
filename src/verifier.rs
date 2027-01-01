//! Passes 2, 3, and 4: Preset typing, static @mem/@cache/@call watermark proof, region escape, and lock-free parallel DAG verification.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::ast::*;
use crate::components::{resolve_components, ComponentResolution};
use crate::telemetry::{CompileReport, Diagnostic, ParGraphInfo};
use crate::verifier_sim::{FrameSimulator, VerifierHost};
pub use crate::verifier_sim::glob_match;

fn is_builtin_fn(name: &str) -> bool {
    is_builtin_fn_core(name) || is_builtin_fn_ext(name)
}

fn is_builtin_fn_core(name: &str) -> bool {
    matches!(
        name,
        "print"
            | "len"
            | "vec"
            | "vec2"
            | "vec3"
            | "vec4"
            | "quat"
            | "quat_axis_angle"
            | "quat_mul"
            | "quat_rotate"
            | "quat_slerp"
            | "rgba"
            | "img"
            | "mat"
            | "mat4_identity"
            | "mat4_mul"
            | "mat4_mul_vec"
            | "mat4_perspective"
            | "mat4_lookat"
            | "mat4_rotate_x"
            | "mat4_rotate_y"
            | "mat4_translate"
            | "mat4_scale"
            | "min"
            | "max"
            | "abs"
            | "int"
            | "float"
            | "str"
            | "clock_ms"
            | "fma"
            | "select"
            | "clamp"
            | "saturate"
            | "mix"
            | "step"
            | "smoothstep"
            | "fract"
            | "floor"
            | "ceil"
            | "sign"
            | "sqrt"
            | "rsqrt"
            | "sin"
            | "cos"
            | "tan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "asin"
            | "acos"
            | "atan2"
            | "asinh"
            | "acosh"
            | "atanh"
            | "exp"
            | "log"
            | "pow"
            | "modf"
            | "dot"
            | "cross"
            | "length"
            | "normalize"
            | "reflect"
            | "refract"
            | "distance"
            | "args_len"
            | "arg_at"
            | "pid"
            | "exit_code"
            | "read_file"
            | "write_file"
            | "file_exists"
            | "remove_file"
            | "list_dir"
            | "path_dir"
            | "path_name"
            | "exe_dir"
            | "temp_dir"
            | "exec_cmd"
            | "exec_capture"
            | "str_len"
            | "str_byte"
            | "str_slice"
            | "str_find"
            | "str_starts_with"
            | "str_ends_with"
            | "str_contains"
            | "str_replace"
            | "str_trim"
            | "str_from_byte"
            | "str_to_int"
            | "str_to_float"
            | "str_split_count"
            | "str_split_at"
            | "str_escape_json"
            | "str_quote"
            | "win_create"
            | "win_poll_event"
            | "win_ev_x"
            | "win_ev_y"
            | "win_width"
            | "win_height"
            | "win_first_vis_line"
            | "win_get_editor"
            | "win_set_editor"
            | "win_set_output"
            | "win_set_codegen"
            | "win_set_title"
            | "win_set_tab"
            | "win_layout"
            | "win_combo_add_ex"
            | "win_combo_sel_ex"
            | "win_combo_get_ex"
            | "win_combo_get_fmt"
            | "win_begin_paint"
            | "win_end_paint"
            | "win_invalidate"
            | "win_fill_rect"
            | "win_draw_text"
            | "win_draw_bmp"
            | "win_hl_begin"
            | "win_hl_span"
            | "win_hl_end"
            | "win_copy_clip"
            | "win_open_dlg"
            | "win_save_dlg"
            | "win_destroy"
            | "game_create"
            | "game_poll"
            | "game_key_down"
            | "game_key_pressed"
            | "game_mouse_click_x"
            | "game_mouse_click_y"
            | "game_mouse_x"
            | "game_mouse_y"
            | "game_mouse_buttons"
            | "game_mouse_wheel"
            | "game_joy_connected"
            | "game_joy_axis"
            | "game_joy_buttons"
            | "game_text_input"
            | "game_win_width"
            | "game_win_height"
            | "game_clipboard_get"
            | "game_clipboard_set"
            | "game_present"
            | "game_hud_begin"
            | "game_hud_rect"
            | "game_hud_line"
            | "game_hud_circle"
            | "game_hud_text"
            | "game_hud_end"
            | "game_gpu_info"
            | "game_sleep_ms"
            | "game_destroy"
            | "game_play_wav"
            | "game_stop_audio"
            | "bit_and"
            | "bit_or"
            | "bit_xor"
            | "bit_shl"
            | "bit_shr"
            | "bit_not"
            | "bit_popcnt"
            | "bit_clz"
            | "bit_ctz"
            | "bit_rol"
            | "bit_ror"
            | "bit_rev"
            | "bit_bswap"
            | "bit_pdep"
            | "bit_pext"
            | "bit_blend"
            | "bit_field_get"
            | "bit_field_set"
            | "bit_gray_enc"
            | "bit_gray_dec"
            | "bit_zigzag_enc"
            | "bit_zigzag_dec"
            | "bit_morton2_enc"
            | "bit_morton2_dec_x"
            | "bit_morton2_dec_y"
            | "bit_morton3_enc"
            | "bit_morton3_dec"
            | "swar_pack4"
            | "swar_unpack4"
            | "swar_add4"
            | "swar_sub4"
            | "swar_avg4"
            | "swar_shl4"
            | "swar_shr4"
            | "swar_rgba_lerp"
            | "bit_bayer4"
            | "bit_hash_f01"
            | "bit_pack_sdf64"
            | "bit_unpack_sdf_pos"
    )
}

fn is_builtin_fn_ext(name: &str) -> bool {
    matches!(
        name,
        "call_depth"
            | "call_ctx"
            | "call_set_stride"
            | "call_set_mode"
            | "call_shl"
            | "call_shr"
            | "call_ror"
            | "call_mask"
            | "call_slice"
            | "call_pack_frame"
            | "call_bit_hash"
            | "call_switch_key"
            | "bit_switch_idx"
            | "poly_num"
            | "poly_shell"
            | "poly_enc"
            | "poly_dec_a"
            | "poly_dec_b"
            | "poly_tri_enc"
            | "poly_tri_dec_a"
            | "poly_tri_dec_b"
            | "poly_sq_enc"
            | "poly_sq_dec_a"
            | "poly_sq_dec_b"
            | "poly_cheb_enc"
            | "poly_cheb_dec_a"
            | "poly_cheb_dec_b"
            | "poly_hex_enc"
            | "poly_hex_dec_q"
            | "poly_hex_dec_r"
            | "poly_dia_enc"
            | "poly_dia_dec_x"
            | "poly_dia_dec_y"
            | "poly_tet_enc"
            | "poly_tet_dec"
            | "poly_pyr_enc"
            | "poly_pyr_dec"
            | "poly_cube_enc"
            | "poly_cube_dec"
            | "poly_proc_f01"
            | "poly_call_enc"
            | "poly4_cheb_enc16"
            | "poly4_cheb_dec16"
            | "poly4_snake_enc16"
            | "poly4_snake_dec16"
            | "poly4_split_a16"
            | "poly4_split_b16"
            | "poly4_fuse16"
            | "poly4_conflict_mask16"
            | "poly2_cheb_enc32"
            | "poly2_cheb_dec32"
            | "poly8_snake_enc8"
            | "poly8_snake_dec8"
            | "altbt_radix"
            | "altbt_len"
            | "altbt_str"
            | "altbt_digit"
            | "altbt_pack"
            | "altbt_unpack"
            | "altbt_swar_add"
            | "altbt_swar_sub"
            | "altbt_swar_xor"
            | "altbt_swar_rot_trit"
            | "altbt_swar_flip_bit"
            | "altbt_swar_swap"
            | "altbt_swar_bits_pext"
            | "altbt_swar_trits_eq"
            | "altbt_bij_child"
            | "altbt_bij_parent"
            | "altbt_bij_dual_step"
            | "altbt_btb64_subtree"
            | "altbt_btb64_propagate"
            | "altbt_call_step"
            | "altbt_swar_gt_mask"
            | "altbt_swar_min"
            | "altbt_swar_max"
            | "altbt_swar_gray_enc"
            | "altbt_swar_gray_dec"
            | "altbt_gray_enc"
            | "altbt_gray_dec"
            | "altbt_morton23_enc"
            | "altbt_morton23_dec"
            | "altbt_bij_depth"
            | "altbt_bal32_pack"
            | "altbt_bal32_not"
            | "altbt_bal32_and"
            | "altbt_bal32_or"
            | "altbt_bal32_mul"
            | "altbt_bal32_dot"
            | "altbt_bal32_add_sum"
            | "altbt_bal32_add_carry"
            | "pack_q16"
            | "unpack_q16_x"
            | "unpack_q16_y"
            | "pack_q10"
            | "unpack_q10"
            | "oct_encode"
            | "oct_decode"
            | "hash1"
            | "noise2"
            | "noise3"
            | "fbm2"
            | "fbm3"
            | "list_sum"
            | "list_dot"
            | "typeof"
            | "sizeof"
            | "stack_of"
            | "reflect_stack_info"
            | "reflect_stack_live"
            | "reflect_stack_reclaimed"
            | "reflect_stack_cap"
            | "reflect_gc_sweep"
            | "reflect_gc_efficiency"
            | "reflect_fn_sig"
            | "reflect_fields_count"
            | "sha256_str"
            | "sha256_file"
            | "compress_lz"
            | "decompress_lz"
            | "sae_file_validate"
            | "sae_file_info"
            | "sae_safe_read_text"
            | "sae_safe_write_text"
            | "sae_sdat_write"
            | "sae_sdat_read"
            | "sae_svg_check"
            | "sql_exec"
            | "sql_query"
            | "sae_pack"
            | "sae_inspect"
            | "sae_verify"
            | "sae_extract_icon"
            | "sae_exec_sandboxed"
            | "sae_exec_capture_sandboxed"
            | "sae_env"
            | "sae_profile"
            | "sae_ai_cmd"
            | "sae_pack_bundle"
            | "sae_media_list"
            | "sae_lib_dir"
            | "sae_install_pkg"
            | "sae_uninstall_pkg"
            | "sae_lib_scan"
            | "sae_json_validate"
            | "sae_json_get"
            | "sae_zip_list"
            | "sae_zip_read"
            | "sae_zip_pack"
            | "sae_pack_sai"
            | "sae_verify_sai"
            | "sae_inspect_sai"
            | "sae_install_sai"
            | "sae_base_exs_dir"
            | "sae_install_runner_system"
            | "sc_top_eval"
            | "sc_top_batch"
            | "sc_dynaveo"
            | "sc_dynaveo_get"
            | "sc_graph_solve"
            | "sc_graph_assess"
            | "sc_graph_get"
            | "sc_sat_solve"
            | "sc_sat_solve_opt"
            | "sc_sat_verify"
            | "sc_sat_get"
            | "sc_color3_solve"
            | "sc_color3_solve_opt"
            | "sc_color3_verify"
            | "sc_color3_get"
            | "sc_sat_via_color3"
            | "sc_sat_via_color3_get"
            | "sc_hyp_eval"
            | "sc_hyp_get"
            | "sc_neural_note"
            | "win_set_canvas_mode"
            | "win_set_icon_bmp"
            | "win_attach_console"
            | "win_open_sae_dlg"
    )
}

fn collect_expr_vars_gc(e: &Expr, out: &mut HashSet<String>) {
    match e {
        Expr::VarRef { name, .. } => {
            out.insert(name.clone());
        }
        Expr::Pipe { target, .. } => collect_expr_vars_gc(target, out),
        Expr::UnaryOp { operand, .. } => collect_expr_vars_gc(operand, out),
        Expr::BinOp { left, right, .. } => {
            collect_expr_vars_gc(left, out);
            collect_expr_vars_gc(right, out);
        }
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => {
            for el in elements {
                collect_expr_vars_gc(el, out);
            }
        }
        Expr::MatLit { rows, cols, fill, .. } => {
            collect_expr_vars_gc(rows, out);
            collect_expr_vars_gc(cols, out);
            if let Some(f) = fill {
                collect_expr_vars_gc(f, out);
            }
        }
        Expr::Index { target, index, index2, .. } => {
            collect_expr_vars_gc(target, out);
            collect_expr_vars_gc(index, out);
            if let Some(i2) = index2 {
                collect_expr_vars_gc(i2, out);
            }
        }
        Expr::Slice { target, start, end, .. } => {
            collect_expr_vars_gc(target, out);
            collect_expr_vars_gc(start, out);
            collect_expr_vars_gc(end, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_expr_vars_gc(a, out);
            }
        }
        Expr::MethodCall { target, args, .. } => {
            out.insert(target.clone());
            for a in args {
                collect_expr_vars_gc(a, out);
            }
        }
        Expr::FieldAccess { target, .. } => collect_expr_vars_gc(target, out),
        Expr::RegionExpr { body, .. } => {
            for s in body {
                collect_stmt_vars_gc(s, out);
            }
        }
        _ => {}
    }
}

fn collect_stmt_vars_gc(st: &Stmt, out: &mut HashSet<String>) {
    match st {
        Stmt::VarAssign { name, value, op, .. } => {
            if op != "=" {
                out.insert(name.clone());
            }
            collect_expr_vars_gc(value, out);
        }
        Stmt::IndexAssign { target, index, index2, value, .. } => {
            out.insert(target.clone());
            collect_expr_vars_gc(index, out);
            if let Some(i2) = index2 {
                collect_expr_vars_gc(i2, out);
            }
            collect_expr_vars_gc(value, out);
        }
        Stmt::Clear { targets, .. } => {
            for t in targets {
                match t {
                    ClearTarget::Var { name, .. } => { out.insert(name.clone()); }
                    ClearTarget::ListSlice { name, start, end, .. } => {
                        out.insert(name.clone());
                        collect_expr_vars_gc(start, out);
                        collect_expr_vars_gc(end, out);
                    }
                    ClearTarget::ListMethod { name, arg, .. } => {
                        out.insert(name.clone());
                        collect_expr_vars_gc(arg, out);
                    }
                    _ => {}
                }
            }
        }
        Stmt::Cache { target, dst, .. } => {
            collect_expr_vars_gc(target, out);
            if let Some(d) = dst {
                collect_expr_vars_gc(d, out);
            }
        }
        Stmt::Region { body, .. } => {
            for s in body {
                collect_stmt_vars_gc(s, out);
            }
        }
        Stmt::If { cond, then_body, else_body, .. } => {
            collect_expr_vars_gc(cond, out);
            for s in then_body { collect_stmt_vars_gc(s, out); }
            for s in else_body { collect_stmt_vars_gc(s, out); }
        }
        Stmt::Switch { expr, cases, default_body, .. } => {
            collect_expr_vars_gc(expr, out);
            for cs in cases {
                for s in &cs.body { collect_stmt_vars_gc(s, out); }
            }
            for s in default_body { collect_stmt_vars_gc(s, out); }
        }
        Stmt::For { var, start, end, step, body, .. } => {
            out.insert(var.clone());
            collect_expr_vars_gc(start, out);
            collect_expr_vars_gc(end, out);
            if let Some(sp) = step { collect_expr_vars_gc(sp, out); }
            for s in body { collect_stmt_vars_gc(s, out); }
        }
        Stmt::While { cond, body, .. } => {
            collect_expr_vars_gc(cond, out);
            for s in body { collect_stmt_vars_gc(s, out); }
        }
        Stmt::Return { value: Some(v), .. } | Stmt::Yield { value: v, .. } => collect_expr_vars_gc(v, out),
        Stmt::ExprStmt { expr, .. } => collect_expr_vars_gc(expr, out),
        Stmt::ParBlock { tasks, .. } => {
            for t in tasks {
                for a in &t.args { collect_expr_vars_gc(&a.expr, out); }
            }
        }
        Stmt::Spawn { call, .. } => {
            for a in &call.args { collect_expr_vars_gc(&a.expr, out); }
        }
        Stmt::Dispatch { width, height, args, .. } => {
            collect_expr_vars_gc(width, out);
            collect_expr_vars_gc(height, out);
            for a in args { collect_expr_vars_gc(&a.expr, out); }
        }
        Stmt::Join { handles, .. } => {
            for h in handles { out.insert(h.clone()); }
        }
        _ => {}
    }
}

pub fn compute_gc_last_use(
    body: &[Stmt],
    gc_stacks: &HashSet<String>,
    active_stack: Option<&str>,
) -> HashMap<usize, Vec<(String, String)>> {
    let mut plan: HashMap<usize, Vec<(String, String)>> = HashMap::new();
    if gc_stacks.is_empty() || body.is_empty() {
        return plan;
    }
    let mut decls: Vec<(usize, String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (idx, st) in body.iter().enumerate() {
        if let Stmt::VarAssign { name, stack_name, .. } = st {
            if seen.insert(name.clone()) {
                let eff = stack_name.as_deref().or(active_stack);
                if let Some(sn) = eff {
                    if gc_stacks.contains(sn) {
                        decls.push((idx, name.clone(), sn.to_string()));
                    }
                }
            }
        }
    }
    if decls.is_empty() {
        return plan;
    }
    let stmt_uses: Vec<HashSet<String>> = body
        .iter()
        .map(|s| {
            let mut set = HashSet::new();
            collect_stmt_vars_gc(s, &mut set);
            set
        })
        .collect();
    let mut returned_vars = HashSet::new();
    for s in body {
        match s {
            Stmt::Return { value: Some(v), .. } | Stmt::Yield { value: v, .. } => collect_expr_vars_gc(v, &mut returned_vars),
            Stmt::Spawn { call, .. } => {
                for a in &call.args { collect_expr_vars_gc(&a.expr, &mut returned_vars); }
            }
            _ => {}
        }
    }
    for (decl_idx, vname, sname) in decls {
        if returned_vars.contains(&vname) {
            continue;
        }
        let mut last_idx = decl_idx;
        for (j, used) in stmt_uses.iter().enumerate().skip(decl_idx + 1) {
            if used.contains(&vname) {
                last_idx = j;
            }
        }
        if matches!(body[last_idx], Stmt::Return { .. } | Stmt::Yield { .. } | Stmt::Break { .. } | Stmt::Continue { .. }) {
            continue;
        }
        if let Stmt::Clear { targets, .. } = &body[last_idx] {
            let manual = targets.iter().any(|t| match t {
                ClearTarget::Var { name, .. } => name == &vname,
                ClearTarget::Stack { name, .. } => name == &sname,
                _ => false,
            });
            if manual {
                continue;
            }
        }
        plan.entry(last_idx).or_default().push((vname, sname));
    }
    plan
}

#[derive(Debug, Clone)]
struct FnAnalysis {
    #[allow(dead_code)]
    name: String,
    frame_mem_peak: usize,
    frame_cache_peak: usize,
    frame_call_bytes: usize,
    #[allow(dead_code)]
    is_leaf: bool,
    is_tail_rec: bool,
    callees: Vec<String>,
}

fn stmt_ends_with_tail_call(fn_name: &str, s: &Stmt) -> bool {
    match s {
        Stmt::Return { value: Some(Expr::Call { name, .. }), .. } => name == fn_name,
        Stmt::If { then_body, else_body, .. } => {
            then_body.last().map(|st| stmt_ends_with_tail_call(fn_name, st)).unwrap_or(false)
                && (else_body.is_empty()
                    || else_body.last().map(|st| stmt_ends_with_tail_call(fn_name, st)).unwrap_or(false))
        }
        Stmt::Switch { cases, default_body, .. } => {
            cases.iter().any(|c| c.body.last().map(|st| stmt_ends_with_tail_call(fn_name, st)).unwrap_or(false))
                || default_body.last().map(|st| stmt_ends_with_tail_call(fn_name, st)).unwrap_or(false)
        }
        _ => false,
    }
}

fn stmts_call_non_tail_self(fn_name: &str, body: &[Stmt], is_tail_pos: bool) -> bool {
    let last_idx = body.len().saturating_sub(1);
    for (idx, st) in body.iter().enumerate() {
        let at_tail = is_tail_pos && idx == last_idx;
        match st {
            Stmt::Return { value: Some(Expr::Call { name, args, .. }), .. } => {
                for a in args {
                    if expr_contains_call_to(a, fn_name) { return true; }
                }
                if name == fn_name && !at_tail { return true; }
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                if expr_contains_call_to(cond, fn_name)
                    || stmts_call_non_tail_self(fn_name, then_body, at_tail)
                    || stmts_call_non_tail_self(fn_name, else_body, at_tail)
                {
                    return true;
                }
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                if expr_contains_call_to(expr, fn_name)
                    || cases.iter().any(|c| stmts_call_non_tail_self(fn_name, &c.body, at_tail))
                    || stmts_call_non_tail_self(fn_name, default_body, at_tail)
                {
                    return true;
                }
            }
            Stmt::VarAssign { value, .. }
            | Stmt::IndexAssign { value, .. }
            | Stmt::ExprStmt { expr: value, .. }
            | Stmt::Yield { value, .. } => {
                if expr_contains_call_to(value, fn_name) { return true; }
            }
            Stmt::For { start, end, step, body: b, .. } => {
                if expr_contains_call_to(start, fn_name)
                    || expr_contains_call_to(end, fn_name)
                    || step.as_ref().map(|e| expr_contains_call_to(e, fn_name)).unwrap_or(false)
                    || stmts_call_non_tail_self(fn_name, b, false)
                {
                    return true;
                }
            }
            Stmt::While { cond, body: b, .. } => {
                if expr_contains_call_to(cond, fn_name) || stmts_call_non_tail_self(fn_name, b, false) {
                    return true;
                }
            }
            Stmt::Region { body: b, .. } | Stmt::ParOver { body: b, .. } => {
                if stmts_call_non_tail_self(fn_name, b, false) { return true; }
            }
            _ => {}
        }
    }
    false
}

fn expr_contains_call_to(e: &Expr, target: &str) -> bool {
    match e {
        Expr::Call { name, args, .. } => {
            name == target || args.iter().any(|a| expr_contains_call_to(a, target))
        }
        Expr::BinOp { left, right, .. } => expr_contains_call_to(left, target) || expr_contains_call_to(right, target),
        Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } | Expr::FieldAccess { target: operand, .. } => {
            expr_contains_call_to(operand, target)
        }
        Expr::ListLit { elements, .. } | Expr::VecLit { elements, .. } => elements.iter().any(|a| expr_contains_call_to(a, target)),
        Expr::Index { target: t, index, index2, .. } => {
            expr_contains_call_to(t, target) || expr_contains_call_to(index, target) || index2.as_ref().map(|x| expr_contains_call_to(x, target)).unwrap_or(false)
        }
        Expr::MethodCall { args, .. } => args.iter().any(|a| expr_contains_call_to(a, target)),
        _ => false,
    }
}

struct Verifier<'a> {
    program: &'a Program,
    diagnostics: Vec<Diagnostic>,
    comp_res: ComponentResolution,
    user_fns: HashMap<String, FnDecl>,
    all_fns: HashMap<String, FnDecl>,
    fn_analyses: HashMap<String, FnAnalysis>,
    declared_stacks: HashMap<String, (usize, Option<usize>)>,
    stack_gc_modes: HashMap<String, String>,
    bit_pack_stacks: HashSet<String>,
    call_opt_saved_b: usize,
    var_stack_saved_b: usize,
    opt_tco: usize,
    gc_stacks: HashSet<String>,
    gc_auto_reclaims: usize,
    gc_saved_bytes: usize,
    stack_order: Vec<String>,
    stack_peaks: HashMap<String, (usize, usize)>,
    par_lanes: usize,
    par_graphs: Vec<ParGraphInfo>,
    pipe_hits: usize,
    pipe_misses: usize,
    gpu_kernels: usize,
    simd_ops: usize,
    fma_ops: usize,
    warp_divergences: usize,
    force_sae: bool,
}

impl<'a> Verifier<'a> {
    fn new(program: &'a Program, source_dir: Option<&Path>, force_sae: bool) -> Self {
        let mut diagnostics = Vec::new();
        let comp_res = resolve_components(program, source_dir, &mut diagnostics);
        let mut user_fns = HashMap::new();
        let mut all_fns = HashMap::new();
        for f in &program.functions {
            user_fns.insert(f.name.clone(), f.clone());
            all_fns.insert(f.name.clone(), f.clone());
        }
        for (full, lf) in &comp_res.resolved_fns {
            all_fns.insert(full.clone(), lf.clone());
        }
        let mut declared_stacks = HashMap::new();
        let mut stack_gc_modes = HashMap::new();
        let mut gc_stacks = HashSet::new();
        let mut bit_pack_stacks = HashSet::new();
        let mut stack_order = Vec::new();
        let mut stack_peaks = HashMap::new();
        for sd in &program.stacks {
            if !declared_stacks.contains_key(&sd.name) {
                stack_order.push(sd.name.clone());
            }
            declared_stacks.insert(sd.name.clone(), (sd.mem_bytes, sd.cache_bytes));
            stack_gc_modes.insert(sd.name.clone(), sd.gc_mode.clone());
            if sd.gc_mode != "off" {
                gc_stacks.insert(sd.name.clone());
            }
            if sd.bit_pack {
                bit_pack_stacks.insert(sd.name.clone());
            }
            stack_peaks.insert(sd.name.clone(), (0, 0));
        }
        Self {
            program,
            diagnostics,
            comp_res,
            user_fns,
            all_fns,
            fn_analyses: HashMap::new(),
            declared_stacks,
            stack_gc_modes,
            bit_pack_stacks,
            call_opt_saved_b: 0,
            var_stack_saved_b: 0,
            opt_tco: 0,
            gc_stacks,
            gc_auto_reclaims: 0,
            gc_saved_bytes: 0,
            stack_order,
            stack_peaks,
            par_lanes: 0,
            par_graphs: Vec::new(),
            pipe_hits: 0,
            pipe_misses: 0,
            gpu_kernels: 0,
            simd_ops: 0,
            fma_ops: 0,
            warp_divergences: 0,
            force_sae,
        }
    }

    fn err(
        &mut self,
        code: &str,
        ln: usize,
        sym: &str,
        msg: String,
        need: Option<usize>,
        cap: Option<usize>,
        fix: Option<String>,
    ) {
        self.diagnostics.push(Diagnostic {
            lvl: "err".into(),
            code: code.into(),
            ln,
            sym: sym.into(),
            msg,
            need,
            cap,
            fix,
        });
    }

    fn warn(&mut self, code: &str, ln: usize, sym: &str, msg: String, fix: Option<String>) {
        self.diagnostics.push(Diagnostic {
            lvl: "warn".into(),
            code: code.into(),
            ln,
            sym: sym.into(),
            msg,
            need: None,
            cap: None,
            fix,
        });
    }

    fn run(mut self) -> CompileReport {
        let mut top_sim = FrameSimulator::new(None, "__top__".into());
        top_sim.configure_bit_pack(self.program.call_cfg.bit_pack, &self.bit_pack_stacks);
        if !self.program.top_stmts.is_empty() {
            top_sim.sim_block(&self.program.top_stmts, &mut self, compute_gc_last_use);
            let tmps: Vec<(String, usize)> = top_sim
                .vars
                .values()
                .filter(|v| v.is_tmp && v.region_depth == 0 && !v.stack_name.as_deref().map(|s| self.gc_stacks.contains(s)).unwrap_or(false))
                .map(|v| (v.name.clone(), v.line))
                .collect();
            for (name, ln) in tmps {
                self.warn(
                    "W_TMP_OUTSIDE_REGION",
                    ln,
                    &name,
                    format!("Scratch variable '{}' created outside region{{}} and not cleared", name),
                    Some(format!("wrap_in_region_or_clear:{}", name)),
                );
            }
            self.var_stack_saved_b += top_sim.var_stack_saved_b;
            self.fn_analyses.insert(
                "__top__".into(),
                FnAnalysis {
                    name: "__top__".into(),
                    frame_mem_peak: top_sim.peak_mem,
                    frame_cache_peak: top_sim.peak_cache,
                    frame_call_bytes: 32,
                    is_leaf: top_sim.callees.is_empty(),
                    is_tail_rec: false,
                    callees: top_sim.callees.clone(),
                },
            );
            for (sname, (pm, pc)) in &top_sim.peak_stack_usage {
                let entry = self.stack_peaks.entry(sname.clone()).or_insert((0, 0));
                entry.0 = entry.0.max(*pm);
                entry.1 = entry.1.max(*pc);
            }
        }

        let mut best_mem_slots = top_sim.peak_mem_slots.clone();
        let mut best_cache_slots = top_sim.peak_cache_slots.clone();

        let fn_entries: Vec<(String, FnDecl)> =
            self.all_fns.iter().map(|(k, v)| (k.clone(), v.clone())).collect();

        for (fname, f) in &fn_entries {
            if f.gpu_workgroup.is_some() {
                self.gpu_kernels += 1;
            }
            let mut sim = FrameSimulator::new(Some(f), fname.clone());
            sim.configure_bit_pack(self.program.call_cfg.bit_pack, &self.bit_pack_stacks);
            sim.sim_block(&f.body, &mut self, compute_gc_last_use);
            self.var_stack_saved_b += sim.var_stack_saved_b;
            if sim.peak_shared > sim.shared_cap {
                self.err(
                    "E_SHARED_OVF",
                    f.line,
                    fname,
                    format!("Function '{}' @shared peak {}B exceeds @shared budget {}B", fname, sim.peak_shared, sim.shared_cap),
                    Some(sim.peak_shared),
                    Some(sim.shared_cap),
                    Some(format!("reduce_shared_or_increase_@shared:{}B", sim.peak_shared)),
                );
            }

            let tmps: Vec<(String, usize)> = sim
                .vars
                .values()
                .filter(|v| v.is_tmp && v.region_depth == 0 && !v.is_param && !v.stack_name.as_deref().map(|s| self.gc_stacks.contains(s)).unwrap_or(false))
                .map(|v| (v.name.clone(), v.line))
                .collect();
            for (name, ln) in tmps {
                self.warn(
                    "W_TMP_OUTSIDE_REGION",
                    ln,
                    &name,
                    format!("Scratch variable '{}' created outside region{{}} and not cleared", name),
                    Some(format!("wrap_in_region_or_clear:{}", name)),
                );
            }

            let unjoined: Vec<String> = sim.active_spawns.keys().cloned().collect();
            for h in unjoined {
                self.err(
                    "E_UNJOINED_THREAD",
                    f.line,
                    &h,
                    format!("Spawned thread handle '{}' was never joined before function exit", h),
                    None,
                    None,
                    Some(format!("add join {};", h)),
                );
            }

            let std_call_bytes = 32 + 16 * f.params.len() + 8 * sim.vars.len().min(16);
            let is_leaf = sim.callees.is_empty();
            let has_self_call = sim.callees.iter().any(|c| c == fname);
            let is_tail_rec = has_self_call
                && f.body.iter().any(|st| stmt_ends_with_tail_call(fname, st))
                && !stmts_call_non_tail_self(fname, &f.body, true);
            let call_bytes = if is_leaf && self.program.call_cfg.mode != "standard" {
                let opt_b = 16usize.min(std_call_bytes);
                self.call_opt_saved_b += std_call_bytes.saturating_sub(opt_b);
                opt_b
            } else {
                std_call_bytes
            };
            self.fn_analyses.insert(
                fname.clone(),
                FnAnalysis {
                    name: fname.clone(),
                    frame_mem_peak: sim.peak_mem,
                    frame_cache_peak: sim.peak_cache,
                    frame_call_bytes: call_bytes,
                    is_leaf,
                    is_tail_rec,
                    callees: sim.callees.clone(),
                },
            );

            if let Some(ref b) = f.budget {
                if let Some(mb) = b.mem_bytes {
                    if sim.peak_mem > mb {
                        self.err(
                            "E_MEM_OVF",
                            f.line,
                            fname,
                            format!("Function '{}' @mem peak {}B exceeds @budget {}B", fname, sim.peak_mem, mb),
                            Some(sim.peak_mem),
                            Some(mb),
                            Some(format!("clear_or_region_save:{}B", sim.peak_mem - mb)),
                        );
                    }
                }
                if let Some(cb) = b.cache_bytes {
                    if sim.peak_cache > cb {
                        self.err(
                            "E_CACHE_OVF",
                            f.line,
                            fname,
                            format!("Function '{}' @cache peak {}B exceeds @budget {}B", fname, sim.peak_cache, cb),
                            Some(sim.peak_cache),
                            Some(cb),
                            Some(format!("tile_or_evict:{}B", sim.peak_cache - cb)),
                        );
                    }
                }
            }

            if sim.peak_mem_slots.len() > best_mem_slots.len() {
                best_mem_slots = sim.peak_mem_slots;
            }
            if sim.peak_cache_slots.len() > best_cache_slots.len() {
                best_cache_slots = sim.peak_cache_slots;
            }
            for (sname, (pm, pc)) in &sim.peak_stack_usage {
                let entry = self.stack_peaks.entry(sname.clone()).or_insert((0, 0));
                entry.0 = entry.0.max(*pm);
                entry.1 = entry.1.max(*pc);
            }
        }

        let (peak_mem, peak_cache, peak_call) = self.solve_call_graph_peaks();

        let mut stack_telemetry = Vec::new();
        for sname in &self.stack_order {
            if let Some(&(m_cap, c_cap_opt)) = self.declared_stacks.get(sname) {
                let (m_peak, c_peak) = self.stack_peaks.get(sname).copied().unwrap_or((0, 0));
                if m_peak > m_cap {
                    self.diagnostics.push(Diagnostic {
                        lvl: "err".into(),
                        code: "E_STACK_OVF".into(),
                        ln: 1,
                        sym: format!("@stack({})", sname),
                        msg: format!("Named stack '{}' peak {}B exceeds capacity {}B", sname, m_peak, m_cap),
                        need: Some(m_peak),
                        cap: Some(m_cap),
                        fix: Some(format!("increase_@stack_{}_or_clear:{}B", sname, m_peak)),
                    });
                }
                if let Some(c_cap) = c_cap_opt {
                    if c_peak > c_cap {
                        self.diagnostics.push(Diagnostic {
                            lvl: "err".into(),
                            code: "E_STACK_CACHE_OVF".into(),
                            ln: 1,
                            sym: format!("@stack({})", sname),
                            msg: format!("Named stack '{}' cache peak {}B exceeds cache {}B", sname, c_peak, c_cap),
                            need: Some(c_peak),
                            cap: Some(c_cap),
                            fix: Some(format!("increase_stack_cache_{}:{}B", sname, c_peak)),
                        });
                    }
                }
                stack_telemetry.push((sname.clone(), m_peak, m_cap, c_peak, c_cap_opt.unwrap_or(self.program.cache_cap)));
            }
        }

        if peak_mem > self.program.mem_cap {
            self.err(
                "E_MEM_OVF",
                1,
                "@mem",
                format!("Program peak @mem {}B exceeds configured @mem({}B)", peak_mem, self.program.mem_cap),
                Some(peak_mem),
                Some(self.program.mem_cap),
                Some(format!("increase_@mem_or_clear_region:{}B", peak_mem)),
            );
        }
        if peak_cache > self.program.cache_cap {
            self.err(
                "E_CACHE_OVF",
                1,
                "@cache",
                format!("Program peak @cache {}B exceeds configured @cache({}B)", peak_cache, self.program.cache_cap),
                Some(peak_cache),
                Some(self.program.cache_cap),
                Some(format!("tile_or_evict:{}B", peak_cache - self.program.cache_cap)),
            );
        }
        if peak_call > self.program.call_cap {
            self.err(
                "E_CALL_OVF",
                1,
                "@call",
                format!("Program peak @call {}B exceeds configured @call({}B)", peak_call, self.program.call_cap),
                Some(peak_call),
                Some(self.program.call_cap),
                Some(format!("prune_@components_or_increase_@call:{}B", peak_call)),
            );
        }

        let total_pipe = self.pipe_hits + self.pipe_misses;
        let pipe_util = if total_pipe > 0 {
            self.pipe_hits as f64 / total_pipe as f64
        } else {
            1.0
        };

        let bottleneck = if self.diagnostics.iter().any(|d| d.code == "E_CACHE_OVF")
            || peak_cache > (self.program.cache_cap * 9) / 10
        {
            "cache_pressure"
        } else if self.diagnostics.iter().any(|d| d.code == "E_MEM_OVF") {
            "mem_pressure"
        } else if self.diagnostics.iter().any(|d| d.code == "E_CALL_OVF") {
            "call_depth"
        } else if self.pipe_misses > 0 {
            "unpinned_pipe"
        } else {
            "none"
        };

        let warp_eff = if self.gpu_kernels > 0 {
            (1.0 - (self.warp_divergences as f64) * 0.15).max(0.25)
        } else {
            1.0
        };

        let ok = !self.diagnostics.iter().any(|d| d.lvl == "err");
        CompileReport {
            ok,
            diagnostics: self.diagnostics,
            mem_peak: peak_mem,
            mem_cap: self.program.mem_cap,
            cache_peak: peak_cache,
            cache_cap: self.program.cache_cap,
            call_peak: peak_call,
            call_cap: self.program.call_cap,
            icache_b: self.comp_res.total_icache_b,
            saved_icache_b: self.comp_res.saved_icache_b,
            saved_call_b: self.comp_res.saved_call_b + self.call_opt_saved_b,
            pruned_fns: self.comp_res.pruned_fns,
            loaded_fns: self.comp_res.loaded_fns,
            par_lanes: self.par_lanes,
            locks: 0,
            pipe_util,
            gpu_kernels: self.gpu_kernels,
            simd_ops: self.simd_ops,
            fma_ops: self.fma_ops,
            warp_eff,
            opt_folded: 0,
            opt_fma_fused: 0,
            opt_strength_red: 0,
            opt_dce_stmts: 0,
            bottleneck: bottleneck.into(),
            component_resolution: Some(self.comp_res),
            par_graphs: self.par_graphs,
            mem_slots: best_mem_slots,
            cache_slots: best_cache_slots,
            stacks: stack_telemetry,
            files: self.program.source_files.len().max(1),
            gc_stacks: self.gc_stacks.len(),
            gc_auto_reclaims: self.gc_auto_reclaims,
            gc_saved_bytes: self.gc_saved_bytes,
            stack_gc_modes: self.stack_gc_modes,
            call_mode: self.program.call_cfg.mode.clone(),
            var_stack_saved_b: self.var_stack_saved_b,
            opt_inlined: 0,
            opt_tco: self.opt_tco,
            opt_switches: 0,
        }
    }

    fn solve_call_graph_peaks(&mut self) -> (usize, usize, usize) {
        let mut reported_cycles: HashSet<String> = HashSet::new();
        let mut memo: HashMap<String, (usize, usize, usize)> = HashMap::new();
        let tail_opt = self.program.call_cfg.tail_opt;
        let mut tco_cnt = 0usize;
        let mut tco_saved = 0usize;

        fn dfs(
            fname: &str,
            stack: &mut Vec<String>,
            all_fns: &HashMap<String, FnDecl>,
            fn_analyses: &HashMap<String, FnAnalysis>,
            reported_cycles: &mut HashSet<String>,
            memo: &mut HashMap<String, (usize, usize, usize)>,
            errs: &mut Vec<Diagnostic>,
            tail_opt: bool,
            tco_cnt: &mut usize,
            tco_saved: &mut usize,
        ) -> (usize, usize, usize) {
            if let Some(&cached) = memo.get(fname) {
                return cached;
            }
            let Some(fa) = fn_analyses.get(fname).cloned() else {
                return (0, 0, 0);
            };
            if stack.iter().any(|s| s == fname) {
                let fn_obj = all_fns.get(fname);
                if let Some(f) = fn_obj {
                    if let Some(k) = f.max_depth {
                        if tail_opt && fa.is_tail_rec {
                            *tco_cnt += 1;
                            *tco_saved += fa.frame_call_bytes.saturating_mul(k.saturating_sub(1));
                            return (fa.frame_mem_peak, fa.frame_cache_peak, fa.frame_call_bytes);
                        }
                        return (
                            fa.frame_mem_peak.saturating_mul(k),
                            fa.frame_cache_peak,
                            fa.frame_call_bytes.saturating_mul(k),
                        );
                    }
                }
                if !reported_cycles.contains(fname) {
                    reported_cycles.insert(fname.to_string());
                    errs.push(Diagnostic {
                        lvl: "err".into(),
                        code: "E_UNBOUNDED_RECURSION".into(),
                        ln: fn_obj.map(|f| f.line).unwrap_or(1),
                        sym: fname.to_string(),
                        msg: format!("Recursive call cycle on '{}' lacks @max_depth(K) bound", fname),
                        need: None,
                        cap: None,
                        fix: Some("add @max_depth(K) above fn".into()),
                    });
                }
                return (fa.frame_mem_peak, fa.frame_cache_peak, fa.frame_call_bytes);
            }

            stack.push(fname.to_string());
            let (mut cm_max, mut cc_max, mut ccall_max) = (0usize, 0usize, 0usize);
            for callee in &fa.callees {
                let (cm, cc, ccall) = dfs(callee, stack, all_fns, fn_analyses, reported_cycles, memo, errs, tail_opt, tco_cnt, tco_saved);
                cm_max = cm_max.max(cm);
                cc_max = cc_max.max(cc);
                ccall_max = ccall_max.max(ccall);
            }
            stack.pop();

            let fn_obj = all_fns.get(fname);
            let res = if let Some(f) = fn_obj {
                if let (Some(k), true) = (f.max_depth, fa.callees.iter().any(|c| c == fname)) {
                    if tail_opt && fa.is_tail_rec {
                        (
                            fa.frame_mem_peak.saturating_add(cm_max),
                            fa.frame_cache_peak.saturating_add(cc_max),
                            fa.frame_call_bytes.saturating_add(ccall_max),
                        )
                    } else {
                        (
                            fa.frame_mem_peak.saturating_mul(k).saturating_add(cm_max),
                            fa.frame_cache_peak.saturating_add(cc_max),
                            fa.frame_call_bytes.saturating_mul(k).saturating_add(ccall_max),
                        )
                    }
                } else {
                    (
                        fa.frame_mem_peak.saturating_add(cm_max),
                        fa.frame_cache_peak.saturating_add(cc_max),
                        fa.frame_call_bytes.saturating_add(ccall_max),
                    )
                }
            } else {
                (
                    fa.frame_mem_peak.saturating_add(cm_max),
                    fa.frame_cache_peak.saturating_add(cc_max),
                    fa.frame_call_bytes.saturating_add(ccall_max),
                )
            };

            if let Some(f) = fn_obj {
                if let Some(ref b) = f.budget {
                    if let Some(call_cap) = b.call_bytes {
                        if res.2 > call_cap {
                            errs.push(Diagnostic {
                                lvl: "err".into(),
                                code: "E_CALL_OVF".into(),
                                ln: f.line,
                                sym: fname.to_string(),
                                msg: format!("Function '{}' @call peak {}B exceeds @budget {}B", fname, res.2, call_cap),
                                need: Some(res.2),
                                cap: Some(call_cap),
                                fix: Some(format!("reduce_call_depth_or_increase_call:{}B", res.2)),
                            });
                        }
                    }
                }
            }

            memo.insert(fname.to_string(), res);
            res
        }

        let mut roots = Vec::new();
        if self.fn_analyses.contains_key("__top__") {
            roots.push("__top__".to_string());
        }
        if self.fn_analyses.contains_key("main") {
            roots.push("main".to_string());
        }
        if roots.is_empty() {
            roots = self.fn_analyses.keys().cloned().collect();
        }

        let mut extra_errs = Vec::new();
        let (mut pm, mut pc, mut pcall) = (0usize, 0usize, 0usize);
        for r in &roots {
            let mut st = Vec::new();
            let (rm, rc, rcall) = dfs(
                r,
                &mut st,
                &self.all_fns,
                &self.fn_analyses,
                &mut reported_cycles,
                &mut memo,
                &mut extra_errs,
                tail_opt,
                &mut tco_cnt,
                &mut tco_saved,
            );
            pm = pm.max(rm);
            pc = pc.max(rc);
            pcall = pcall.max(rcall);
        }
        self.call_opt_saved_b += tco_saved;
        self.opt_tco = tco_cnt;
        self.diagnostics.extend(extra_errs);
        (pm, pc, pcall)
    }
}

impl<'a> VerifierHost for Verifier<'a> {
    fn err(&mut self, code: &str, ln: usize, sym: &str, msg: String, need: Option<usize>, cap: Option<usize>, fix: Option<String>) {
        Verifier::err(self, code, ln, sym, msg, need, cap, fix);
    }
    fn warn(&mut self, code: &str, ln: usize, sym: &str, msg: String, fix: Option<String>) {
        Verifier::warn(self, code, ln, sym, msg, fix);
    }
    fn is_offline_sandbox(&self) -> bool { self.program.sandbox.offline || self.force_sae }
    fn is_builtin(&self, name: &str) -> bool { is_builtin_fn(name) }
    fn has_declared_stack(&self, name: &str) -> bool { self.declared_stacks.contains_key(name) }
    fn resolve_fn_sig(&self, fn_name_ctx: &str, callee: &str) -> Option<(String, String)> {
        if let Some(f) = self.all_fns.get(callee) {
            return Some((callee.to_string(), f.return_type.clone()));
        }
        if let Some((mod_alias, _)) = fn_name_ctx.split_once('.') {
            let cand = format!("{}.{}", mod_alias, callee);
            if let Some(f) = self.all_fns.get(&cand) {
                return Some((cand, f.return_type.clone()));
            }
        }
        None
    }
    fn get_user_fn(&self, name: &str) -> Option<FnDecl> { self.user_fns.get(name).cloned() }
    fn has_comp_module(&self, name: &str) -> bool { self.comp_res.modules.contains_key(name) }
    fn get_comp_resolved_fn_ret(&self, full: &str) -> Option<String> {
        self.comp_res.resolved_fns.get(full).map(|f| f.return_type.clone())
    }
    fn gc_stacks(&self) -> &HashSet<String> { &self.gc_stacks }
    fn inc_pipe_hit(&mut self) { self.pipe_hits += 1; }
    fn inc_pipe_miss(&mut self) { self.pipe_misses += 1; }
    fn inc_simd_op(&mut self) { self.simd_ops += 1; }
    fn inc_fma_op(&mut self) { self.fma_ops += 1; }
    fn inc_warp_divergence(&mut self) { self.warp_divergences += 1; }
    fn add_par_lanes(&mut self, lanes: usize) { self.par_lanes += lanes; }
    fn push_par_graph(&mut self, info: ParGraphInfo) { self.par_graphs.push(info); }
    fn add_gc_reclaim(&mut self, freed: usize) { self.gc_auto_reclaims += 1; self.gc_saved_bytes += freed; }
}

pub fn verify_program_with_sae(program: &Program, source_dir: Option<&Path>, force_sae: bool) -> CompileReport {
    Verifier::new(program, source_dir, force_sae).run()
}

pub fn verify_program(program: &Program, source_dir: Option<&Path>) -> CompileReport {
    verify_program_with_sae(program, source_dir, false)
}
