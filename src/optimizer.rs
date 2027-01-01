//! Pass 4.5: Compile-Time Optimizer (Constant Folding, Strength Reduction, FMA Fusion & DCE).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::deep_egraph_opt::{eg_parse_expr, eg_verify_certified, egraph_saturate_and_extract_ex, EgCostModel, EgExpr};
use crate::graph_opt::collect_calls_in_stmts;
use crate::tokens::infer_preset_type;

use crate::optimizer_passes::{
    const_copy_prop_stmts, dse_pass_stmts, expr_contains_call_to_self, expr_is_branchless_safe,
    expr_node_count, expr_uses_call_ctx, inline_in_stmts, sat_prune_block, subst_expr_params,
    try_promote_if_chain_to_switch, InlineLeaf,
};
pub use crate::optimizer_passes::OptStats;

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumKind {
    I64,
    F64,
    Vec2,
    Vec3,
    Vec4,
    Bool,
    Other,
}

fn infer_kind(e: &Expr, fn_ret: &HashMap<String, String>) -> NumKind {
    match e {
        Expr::Int { .. } => NumKind::I64,
        Expr::Float { .. } => NumKind::F64,
        Expr::Bool { .. } => NumKind::Bool,
        Expr::Str { .. } | Expr::ListLit { .. } | Expr::MatLit { .. } | Expr::Slice { .. } => NumKind::Other,
        Expr::VarRef { name, .. } => match infer_preset_type(name) {
            Some("i64" | "u64") => NumKind::I64,
            Some("f64") => NumKind::F64,
            Some("vec2") => NumKind::Vec2,
            Some("vec3") => NumKind::Vec3,
            Some("vec4" | "quat" | "rgba") => NumKind::Vec4,
            Some("bool") => NumKind::Bool,
            _ => NumKind::Other,
        },
        Expr::VecLit { elements, .. } => match elements.len() {
            2 => NumKind::Vec2,
            3 => NumKind::Vec3,
            _ => NumKind::Vec4,
        },
        Expr::Pipe { target, .. } => infer_kind(target, fn_ret),
        Expr::UnaryOp { op, operand, .. } => {
            if op == "!" { NumKind::Bool } else { infer_kind(operand, fn_ret) }
        }
        Expr::Index { target, .. } => {
            match infer_kind(target, fn_ret) {
                NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4 => NumKind::F64,
                _ => {
                    if let Expr::VarRef { name, .. } = target.as_ref() {
                        if matches!(infer_preset_type(name), Some("list" | "mat")) {
                            return NumKind::F64;
                        }
                    }
                    NumKind::Other
                }
            }
        }
        Expr::FieldAccess { field, .. } => match field.as_str() {
            "xy" => NumKind::Vec2,
            "xyz" | "rgb" => NumKind::Vec3,
            "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a" => NumKind::F64,
            "width" | "height" | "rows" | "cols" => NumKind::I64,
            _ => NumKind::Other,
        },
        Expr::BinOp { op, left, right, .. } => {
            if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||") {
                return NumKind::Bool;
            }
            let l = infer_kind(left, fn_ret);
            let r = infer_kind(right, fn_ret);
            if l == NumKind::Other || r == NumKind::Other {
                return NumKind::Other;
            }
            if l == r {
                return if op == "/" && l == NumKind::I64 { NumKind::F64 } else { l };
            }
            for v in [NumKind::Vec4, NumKind::Vec3, NumKind::Vec2] {
                if l == v && matches!(r, NumKind::F64 | NumKind::I64) { return v; }
                if r == v && matches!(l, NumKind::F64 | NumKind::I64) { return v; }
            }
            if matches!((l, r), (NumKind::F64, NumKind::I64) | (NumKind::I64, NumKind::F64)) || op == "/" {
                NumKind::F64
            } else {
                NumKind::Other
            }
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "vec2" | "oct_encode" => NumKind::Vec2,
            "vec3" | "cross" | "reflect" | "refract" | "quat_rotate" | "unpack_q10" | "oct_decode" | "bit_unpack_sdf_pos" => NumKind::Vec3,
            "vec" | "vec4" | "rgba" | "quat" | "quat_axis_angle" | "quat_mul" | "quat_slerp" | "mat4_mul_vec" => NumKind::Vec4,
            "int" | "len" | "args_len" | "pid" | "str_len" | "str_byte" | "str_find" | "str_to_int" | "str_split_count" | "write_file" | "remove_file" | "exec_cmd"
            | "game_create" | "game_poll" | "game_present" | "game_mouse_click_x" | "game_mouse_click_y"
            | "game_mouse_x" | "game_mouse_y" | "game_mouse_buttons" | "game_mouse_wheel" | "game_joy_buttons" | "game_win_width" | "game_win_height"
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
            | "pack_q16" | "pack_q10" | "sc_sat_verify" | "sc_color3_verify" => NumKind::I64,
            "file_exists" | "str_starts_with" | "str_ends_with" | "str_contains" | "game_key_down" | "game_key_pressed" | "game_joy_connected" => NumKind::Bool,
            "dot" | "length" | "distance" | "step" | "smoothstep" | "asin" | "acos" | "atan2" | "float" | "clock_ms" | "str_to_float" | "unpack_q16_x" | "unpack_q16_y" | "hash1" | "noise2" | "noise3" | "fbm2" | "fbm3" | "list_sum" | "list_dot" | "bit_bayer4" | "bit_hash_f01" | "poly_proc_f01" | "game_joy_axis" => NumKind::F64,
            "abs" | "min" | "max" | "floor" | "ceil" | "fract" | "sign" | "sqrt" | "rsqrt"
            | "saturate" | "sin" | "cos" | "tan" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" | "exp" | "log" | "pow" | "modf"
            | "fma" | "clamp" | "mix" | "normalize" => args.first().map(|a| infer_kind(a, fn_ret)).unwrap_or(NumKind::F64),
            "select" => args.get(1).map(|a| infer_kind(a, fn_ret)).unwrap_or(NumKind::F64),
            _ => match fn_ret.get(name).map(|s| s.as_str()) {
                Some("i64" | "u64") => NumKind::I64,
                Some("f64") => NumKind::F64,
                Some("vec2") => NumKind::Vec2,
                Some("vec3") => NumKind::Vec3,
                Some("vec4" | "quat" | "rgba") => NumKind::Vec4,
                Some("bool") => NumKind::Bool,
                _ => NumKind::Other,
            },
        },
        Expr::MethodCall { target, method, .. } => {
            if matches!(method.as_str(), "len" | "cap" | "rows" | "cols" | "width" | "height" | "save_bmp" | "save_ppm") {
                NumKind::I64
            } else if method == "get" {
                NumKind::Vec4
            } else {
                let _ = target;
                NumKind::Other
            }
        }
        Expr::RegionExpr { .. } => NumKind::Other,
    }
}

#[inline(never)]
fn opt_binop_i64_fold(op: &str, l: &Expr, r: &Expr, line: usize, stats: &mut OptStats) -> Option<Expr> {
    if op == "-" {
        if let (Expr::VarRef { name: ln, .. }, Expr::VarRef { name: rn, .. }) = (l, r) {
            if ln == rn {
                stats.folded_exprs += 1;
                return Some(Expr::Int { val: 0, line });
            }
        }
    }
    if op == "+" && matches!(r, Expr::Int { val: 0, .. }) {
        stats.folded_exprs += 1;
        return Some(l.clone());
    }
    if op == "+" && matches!(l, Expr::Int { val: 0, .. }) {
        stats.folded_exprs += 1;
        return Some(r.clone());
    }
    if op == "-" && matches!(r, Expr::Int { val: 0, .. }) {
        stats.folded_exprs += 1;
        return Some(l.clone());
    }
    if op == "*" && matches!(r, Expr::Int { val: 0, .. }) && matches!(l, Expr::VarRef { .. } | Expr::Int { .. }) {
        stats.folded_exprs += 1;
        return Some(Expr::Int { val: 0, line });
    }
    if op == "*" && matches!(l, Expr::Int { val: 0, .. }) && matches!(r, Expr::VarRef { .. } | Expr::Int { .. }) {
        stats.folded_exprs += 1;
        return Some(Expr::Int { val: 0, line });
    }
    None
}

#[inline(never)]
fn opt_call_identities(name: &str, opt_args: &[Expr], fn_ret: &HashMap<String, String>, line: usize, stats: &mut OptStats) -> Option<Expr> {
    if name == "mix" && opt_args.len() == 3 {
        if let Expr::Float { val, .. } = opt_args[2] {
            if val == 0.0 {
                stats.folded_exprs += 1;
                return Some(opt_args[0].clone());
            }
            if (val - 1.0).abs() < 1e-12 {
                stats.folded_exprs += 1;
                return Some(opt_args[1].clone());
            }
        }
        if let (Expr::VarRef { name: a, .. }, Expr::VarRef { name: b, .. }) = (&opt_args[0], &opt_args[1]) {
            if a == b && matches!(opt_args[2], Expr::VarRef { .. } | Expr::Float { .. } | Expr::Int { .. }) {
                stats.folded_exprs += 1;
                return Some(opt_args[0].clone());
            }
        }
    }
    if name == "select" && opt_args.len() == 3 {
        if let Expr::Bool { val, .. } = opt_args[0] {
            stats.folded_exprs += 1;
            return Some(if val { opt_args[1].clone() } else { opt_args[2].clone() });
        }
        if let (Expr::VarRef { name: a, .. }, Expr::VarRef { name: b, .. }) = (&opt_args[1], &opt_args[2]) {
            if a == b && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. }) {
                stats.folded_exprs += 1;
                return Some(opt_args[1].clone());
            }
        }
    }
    if name == "fma" && opt_args.len() == 3 {
        let is_zero = |x: &Expr| matches!(x, Expr::Int { val: 0, .. }) || matches!(x, Expr::Float { val, .. } if *val == 0.0);
        let is_one = |x: &Expr| matches!(x, Expr::Int { val: 1, .. }) || matches!(x, Expr::Float { val, .. } if *val == 1.0);
        let ka = infer_kind(&opt_args[0], fn_ret);
        let kb = infer_kind(&opt_args[1], fn_ret);
        let kc = infer_kind(&opt_args[2], fn_ret);
        if ka == NumKind::F64 && kb == NumKind::F64 && kc == NumKind::F64 {
            if is_zero(&opt_args[0]) || is_zero(&opt_args[1]) {
                stats.folded_exprs += 1;
                return Some(opt_args[2].clone());
            }
            if is_zero(&opt_args[2]) {
                stats.folded_exprs += 1;
                return Some(Expr::BinOp {
                    op: "*".into(),
                    left: Box::new(opt_args[0].clone()),
                    right: Box::new(opt_args[1].clone()),
                    line,
                });
            }
            if is_one(&opt_args[1]) {
                stats.strength_reduced += 1;
                return Some(Expr::BinOp {
                    op: "+".into(),
                    left: Box::new(opt_args[0].clone()),
                    right: Box::new(opt_args[2].clone()),
                    line,
                });
            }
            if is_one(&opt_args[0]) {
                stats.strength_reduced += 1;
                return Some(Expr::BinOp {
                    op: "+".into(),
                    left: Box::new(opt_args[1].clone()),
                    right: Box::new(opt_args[2].clone()),
                    line,
                });
            }
        }
    }
    if matches!(name, "bit_shl" | "bit_shr" | "bit_rol" | "bit_ror") && opt_args.len() == 2 {
        if matches!(opt_args[1], Expr::Int { val: 0, .. }) {
            stats.strength_reduced += 1;
            return Some(opt_args[0].clone());
        }
    }
    if matches!(name, "bit_and" | "bit_or") && opt_args.len() == 2 {
        if let (Expr::VarRef { name: a, .. }, Expr::VarRef { name: b, .. }) = (&opt_args[0], &opt_args[1]) {
            if a == b {
                stats.folded_exprs += 1;
                return Some(opt_args[0].clone());
            }
        }
    }
    if name == "bit_xor" && opt_args.len() == 2 {
        if let (Expr::VarRef { name: a, .. }, Expr::VarRef { name: b, .. }) = (&opt_args[0], &opt_args[1]) {
            if a == b {
                stats.folded_exprs += 1;
                return Some(Expr::Int { val: 0, line });
            }
        }
    }
    if matches!(name, "min" | "max") && opt_args.len() == 2 {
        if let (Expr::VarRef { name: a, .. }, Expr::VarRef { name: b, .. }) = (&opt_args[0], &opt_args[1]) {
            if a == b {
                stats.folded_exprs += 1;
                return Some(opt_args[0].clone());
            }
        }
    }
    if name == "clamp" && opt_args.len() == 3 {
        if let (
            Expr::Call { name: inner_n, args: inner_a, .. },
            Expr::Float { val: lo, .. },
            Expr::Float { val: hi, .. },
        ) = (&opt_args[0], &opt_args[1], &opt_args[2])
        {
            if inner_n == "clamp" && inner_a.len() == 3 {
                if let (Expr::Float { val: ilo, .. }, Expr::Float { val: ihi, .. }) = (&inner_a[1], &inner_a[2]) {
                    if (lo - ilo).abs() < 1e-12 && (hi - ihi).abs() < 1e-12 {
                        stats.folded_exprs += 1;
                        return Some(opt_args[0].clone());
                    }
                }
            }
        }
        if let (Expr::Float { val: lo, .. }, Expr::Float { val: hi, .. }) = (&opt_args[1], &opt_args[2]) {
            if lo.is_finite()
                && (lo - hi).abs() < 1e-12
                && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. } | Expr::Int { .. })
            {
                stats.folded_exprs += 1;
                return Some(Expr::Float { val: *lo, line });
            }
        }
    }
    if name == "abs" && opt_args.len() == 1 {
        if let Expr::UnaryOp { op, operand, .. } = &opt_args[0] {
            if op == "-" {
                stats.folded_exprs += 1;
                return Some(Expr::Call {
                    name: "abs".into(),
                    args: vec![*operand.clone()],
                    line,
                });
            }
        }
    }
    if matches!(name, "abs" | "saturate" | "normalize") && opt_args.len() == 1 {
        if let Expr::Call { name: inner_n, args: inner_a, .. } = &opt_args[0] {
            if inner_n == name && inner_a.len() == 1 {
                stats.folded_exprs += 1;
                return Some(opt_args[0].clone());
            }
        }
    }
    if name == "pow" && opt_args.len() == 2 {
        let exp_f = match &opt_args[1] {
            Expr::Float { val, .. } => Some(*val),
            Expr::Int { val, .. } => Some(*val as f64),
            _ => None,
        };
        if let Some(ev) = exp_f {
            let arg0_is_f64 = infer_kind(&opt_args[0], fn_ret) == NumKind::F64;
            if arg0_is_f64 && (ev - 2.0).abs() < 1e-12 && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. }) {
                stats.strength_reduced += 1;
                return Some(Expr::BinOp {
                    op: "*".into(),
                    left: Box::new(opt_args[0].clone()),
                    right: Box::new(opt_args[0].clone()),
                    line,
                });
            }
            if (ev - 0.5).abs() < 1e-12 {
                stats.strength_reduced += 1;
                return Some(Expr::Call { name: "sqrt".into(), args: vec![opt_args[0].clone()], line });
            }
            if (ev + 0.5).abs() < 1e-12 {
                stats.strength_reduced += 1;
                return Some(Expr::Call { name: "rsqrt".into(), args: vec![opt_args[0].clone()], line });
            }
            if arg0_is_f64 && (ev - 1.0).abs() < 1e-12 {
                stats.folded_exprs += 1;
                return Some(opt_args[0].clone());
            }
            if ev == 0.0 && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. } | Expr::Int { .. }) {
                stats.folded_exprs += 1;
                return Some(Expr::Float { val: 1.0, line });
            }
        }
    }
    if name == "asinh" && opt_args.len() == 1 && matches!(opt_args[0], Expr::Float { val, .. } if val == 0.0) {
        stats.folded_exprs += 1;
        return Some(Expr::Float { val: 0.0, line });
    }
    if name == "exp" && opt_args.len() == 1 && matches!(opt_args[0], Expr::Float { val, .. } if val == 0.0) {
        stats.folded_exprs += 1;
        return Some(Expr::Float { val: 1.0, line });
    }
    if name == "log" && opt_args.len() == 1 && matches!(opt_args[0], Expr::Float { val, .. } if (val - 1.0).abs() < 1e-12) {
        stats.folded_exprs += 1;
        return Some(Expr::Float { val: 0.0, line });
    }
    None
}

#[inline(never)]
fn opt_trig_pythag_fold(l: &Expr, r: &Expr, line: usize, stats: &mut OptStats) -> Option<Expr> {
    fn trig_sq_var<'a>(e: &'a Expr, want: &str) -> Option<&'a str> {
        if let Expr::BinOp { op: mop, left: a, right: b, .. } = e {
            if mop == "*" {
                if let (
                    Expr::Call { name: n1, args: a1, .. },
                    Expr::Call { name: n2, args: a2, .. },
                ) = (a.as_ref(), b.as_ref())
                {
                    if n1 == want && n2 == want && a1.len() == 1 && a2.len() == 1 {
                        if let (Expr::VarRef { name: v1, .. }, Expr::VarRef { name: v2, .. }) = (&a1[0], &a2[0]) {
                            if v1 == v2 && infer_preset_type(v1) == Some("f64") {
                                return Some(v1.as_str());
                            }
                        }
                    }
                }
            }
        }
        None
    }
    if let (Some(vc), Some(vs)) = (
        trig_sq_var(l, "cos").or_else(|| trig_sq_var(r, "cos")),
        trig_sq_var(l, "sin").or_else(|| trig_sq_var(r, "sin")),
    ) {
        if vc == vs {
            stats.folded_exprs += 1;
            return Some(Expr::Float { val: 1.0, line });
        }
    }
    None
}

#[inline(never)]
fn opt_pow_strength_reduce(opt_args: &[Expr], fn_ret: &HashMap<String, String>, line: usize, stats: &mut OptStats) -> Option<Expr> {
    if opt_args.len() != 2 {
        return None;
    }
    if let Expr::Float { val: exp_v, .. } = opt_args[1] {
        let simple_f64 = matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. } | Expr::Int { .. } | Expr::FieldAccess { .. })
            && infer_kind(&opt_args[0], fn_ret) == NumKind::F64;
        if (exp_v - 2.0).abs() < 1e-12 && simple_f64 {
            stats.strength_reduced += 1;
            return Some(Expr::BinOp {
                op: "*".into(),
                left: Box::new(opt_args[0].clone()),
                right: Box::new(opt_args[0].clone()),
                line,
            });
        }
        if (exp_v - 3.0).abs() < 1e-12
            && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. })
            && infer_kind(&opt_args[0], fn_ret) == NumKind::F64
        {
            stats.strength_reduced += 1;
            let sq = Expr::BinOp {
                op: "*".into(),
                left: Box::new(opt_args[0].clone()),
                right: Box::new(opt_args[0].clone()),
                line,
            };
            return Some(Expr::BinOp {
                op: "*".into(),
                left: Box::new(sq),
                right: Box::new(opt_args[0].clone()),
                line,
            });
        }
        if (exp_v - 4.0).abs() < 1e-12
            && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. })
            && infer_kind(&opt_args[0], fn_ret) == NumKind::F64
        {
            stats.strength_reduced += 1;
            let sq = Expr::BinOp {
                op: "*".into(),
                left: Box::new(opt_args[0].clone()),
                right: Box::new(opt_args[0].clone()),
                line,
            };
            return Some(Expr::BinOp {
                op: "*".into(),
                left: Box::new(sq.clone()),
                right: Box::new(sq),
                line,
            });
        }
        if (exp_v - 5.0).abs() < 1e-12
            && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. })
            && infer_kind(&opt_args[0], fn_ret) == NumKind::F64
        {
            stats.strength_reduced += 1;
            let sq = Expr::BinOp {
                op: "*".into(),
                left: Box::new(opt_args[0].clone()),
                right: Box::new(opt_args[0].clone()),
                line,
            };
            let q4 = Expr::BinOp {
                op: "*".into(),
                left: Box::new(sq.clone()),
                right: Box::new(sq),
                line,
            };
            return Some(Expr::BinOp {
                op: "*".into(),
                left: Box::new(q4),
                right: Box::new(opt_args[0].clone()),
                line,
            });
        }
        if (exp_v - 1.5).abs() < 1e-12
            && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. } | Expr::FieldAccess { .. })
            && infer_kind(&opt_args[0], fn_ret) == NumKind::F64
        {
            stats.strength_reduced += 1;
            return Some(Expr::BinOp {
                op: "*".into(),
                left: Box::new(opt_args[0].clone()),
                right: Box::new(Expr::Call {
                    name: "sqrt".into(),
                    args: vec![opt_args[0].clone()],
                    line,
                }),
                line,
            });
        }
        if (exp_v - 2.5).abs() < 1e-12
            && matches!(opt_args[0], Expr::VarRef { .. } | Expr::Float { .. })
            && infer_kind(&opt_args[0], fn_ret) == NumKind::F64
        {
            stats.strength_reduced += 1;
            let sq = Expr::BinOp {
                op: "*".into(),
                left: Box::new(opt_args[0].clone()),
                right: Box::new(opt_args[0].clone()),
                line,
            };
            return Some(Expr::BinOp {
                op: "*".into(),
                left: Box::new(sq),
                right: Box::new(Expr::Call {
                    name: "sqrt".into(),
                    args: vec![opt_args[0].clone()],
                    line,
                }),
                line,
            });
        }
        if (exp_v + 1.0).abs() < 1e-12 && infer_kind(&opt_args[0], fn_ret) == NumKind::F64 {
            stats.strength_reduced += 1;
            return Some(Expr::BinOp {
                op: "/".into(),
                left: Box::new(Expr::Float { val: 1.0, line }),
                right: Box::new(opt_args[0].clone()),
                line,
            });
        }
        if (exp_v - 0.5).abs() < 1e-12 {
            stats.strength_reduced += 1;
            return Some(Expr::Call {
                name: "sqrt".into(),
                args: vec![opt_args[0].clone()],
                line,
            });
        }
        if (exp_v + 0.5).abs() < 1e-12 {
            stats.strength_reduced += 1;
            return Some(Expr::Call {
                name: "rsqrt".into(),
                args: vec![opt_args[0].clone()],
                line,
            });
        }
        if (exp_v - 1.0).abs() < 1e-12 {
            stats.strength_reduced += 1;
            return Some(opt_args[0].clone());
        }
        if exp_v == 0.0 && infer_kind(&opt_args[0], fn_ret) == NumKind::F64 {
            stats.strength_reduced += 1;
            return Some(Expr::Float { val: 1.0, line });
        }
    }
    None
}

#[inline(never)]
fn opt_std_math_fold(name: &str, opt_args: &[Expr], line: usize, stats: &mut OptStats) -> Option<Expr> {
    if opt_args.len() == 1 {
        if let Expr::Float { val, .. } = opt_args[0] {
            let out = match name {
                "sin" => Some(val.sin()),
                "cos" => Some(val.cos()),
                "tan" => Some(val.tan()),
                "exp" => Some(val.exp()),
                "exp2" => Some(val.exp2()),
                "ln" | "log" if val > 0.0 => Some(val.ln()),
                "log2" if val > 0.0 => Some(val.log2()),
                "sqrt" if val >= 0.0 => Some(val.sqrt()),
                "asin" if (-1.0..=1.0).contains(&val) => Some(val.asin()),
                "acos" if (-1.0..=1.0).contains(&val) => Some(val.acos()),
                "atan" => Some(val.atan()),
                "abs" => Some(val.abs()),
                "floor" => Some(val.floor()),
                "ceil" => Some(val.ceil()),
                "fract" => Some(val - val.floor()),
                "saturate" => Some(val.clamp(0.0, 1.0)),
                _ => None,
            };
            if let Some(v) = out {
                if v.is_finite() {
                    stats.folded_exprs += 1;
                    return Some(Expr::Float { val: v, line });
                }
            }
        }
        if name == "float" {
            match &opt_args[0] {
                Expr::Int { val, .. } => {
                    stats.folded_exprs += 1;
                    return Some(Expr::Float { val: *val as f64, line });
                }
                Expr::Float { val, .. } => {
                    stats.folded_exprs += 1;
                    return Some(Expr::Float { val: *val, line });
                }
                _ => {}
            }
        } else if name == "int" {
            match &opt_args[0] {
                Expr::Float { val, .. } if val.is_finite() => {
                    stats.folded_exprs += 1;
                    return Some(Expr::Int { val: *val as i64, line });
                }
                Expr::Int { val, .. } => {
                    stats.folded_exprs += 1;
                    return Some(Expr::Int { val: *val, line });
                }
                _ => {}
            }
        }
    } else if opt_args.len() == 2 {
        if let (Expr::Float { val: a, .. }, Expr::Float { val: b, .. }) = (&opt_args[0], &opt_args[1]) {
            let out = match name {
                "min" => Some(a.min(*b)),
                "max" => Some(a.max(*b)),
                "atan2" if *a != 0.0 || *b != 0.0 => Some(a.atan2(*b)),
                "pow" if *a >= 0.0 && (*a > 0.0 || *b > 0.0) => Some(a.powf(*b)),
                _ => None,
            };
            if let Some(v) = out {
                if v.is_finite() {
                    stats.folded_exprs += 1;
                    return Some(Expr::Float { val: v, line });
                }
            }
        }
    } else if name == "clamp" && opt_args.len() == 3 {
        if let (Expr::Float { val: x, .. }, Expr::Float { val: lo, .. }, Expr::Float { val: hi, .. }) =
            (&opt_args[0], &opt_args[1], &opt_args[2])
        {
            if lo <= hi && x.is_finite() && lo.is_finite() && hi.is_finite() {
                stats.folded_exprs += 1;
                return Some(Expr::Float { val: x.clamp(*lo, *hi), line });
            }
        }
    } else if matches!(name, "mix" | "fma") && opt_args.len() == 3 {
        if let (Expr::Float { val: a, .. }, Expr::Float { val: b, .. }, Expr::Float { val: c, .. }) =
            (&opt_args[0], &opt_args[1], &opt_args[2])
        {
            if a.is_finite() && b.is_finite() && c.is_finite() {
                let v = if name == "fma" { a.mul_add(*b, *c) } else { a + (b - a) * c };
                if v.is_finite() {
                    stats.folded_exprs += 1;
                    return Some(Expr::Float { val: v, line });
                }
            }
        }
    }
    None
}

#[inline(never)]
fn opt_hyp_call_fold(name: &str, opt_args: &[Expr], line: usize, stats: &mut OptStats) -> Option<Expr> {
    if opt_args.len() != 1 || !matches!(name, "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh") {
        return None;
    }
    if let Expr::Float { val, .. } = opt_args[0] {
        let out = match name {
            "sinh" => val.sinh(),
            "cosh" => val.cosh(),
            "tanh" => val.tanh(),
            "asinh" => val.asinh(),
            "acosh" => val.max(1.0).acosh(),
            "atanh" => val.clamp(-0.999999999999, 0.999999999999).atanh(),
            _ => unreachable!(),
        };
        if out.is_finite() {
            stats.folded_exprs += 1;
            return Some(Expr::Float { val: out, line });
        }
    }
    if let Expr::Call { name: inner_n, args: inner_a, .. } = &opt_args[0] {
        if inner_a.len() == 1 {
            if matches!(
                (name, inner_n.as_str()),
                ("sinh", "asinh") | ("tanh", "atanh")
            ) {
                stats.folded_exprs += 1;
                return Some(inner_a[0].clone());
            }
            if name == "cosh" && inner_n == "asinh" {
                let x = inner_a[0].clone();
                stats.folded_exprs += 1;
                return Some(Expr::Call {
                    name: "sqrt".into(),
                    args: vec![Expr::Call {
                        name: "fma".into(),
                        args: vec![x.clone(), x, Expr::Float { val: 1.0, line }],
                        line,
                    }],
                    line,
                });
            }
        }
    }
    if let Expr::UnaryOp { op, operand, .. } = &opt_args[0] {
        if op == "-" {
            if name == "cosh" {
                stats.folded_exprs += 1;
                return Some(Expr::Call {
                    name: "cosh".into(),
                    args: vec![*operand.clone()],
                    line,
                });
            }
            if matches!(name, "sinh" | "tanh" | "asinh" | "atanh") {
                stats.folded_exprs += 1;
                return Some(Expr::UnaryOp {
                    op: "-".into(),
                    operand: Box::new(Expr::Call {
                        name: name.into(),
                        args: vec![*operand.clone()],
                        line,
                    }),
                    line,
                });
            }
        }
    }
    None
}

#[inline(never)]
fn opt_hyp_invariant_sub(l: &Expr, r: &Expr, line: usize, stats: &mut OptStats) -> Option<Expr> {
    fn sq_call_var<'a>(e: &'a Expr, fname: &str) -> Option<&'a str> {
        if let Expr::BinOp { op, left, right, .. } = e {
            if op == "*" {
                if let (Expr::Call { name: ln, args: la, .. }, Expr::Call { name: rn, args: ra, .. }) = (left.as_ref(), right.as_ref()) {
                    if ln == fname && rn == fname && la.len() == 1 && ra.len() == 1 {
                        if let (Expr::VarRef { name: v1, .. }, Expr::VarRef { name: v2, .. }) = (&la[0], &ra[0]) {
                            if v1 == v2 {
                                return Some(v1.as_str());
                            }
                        }
                    }
                }
            }
        }
        None
    }
    if let (Some(v_c), Some(v_s)) = (sq_call_var(l, "cosh"), sq_call_var(r, "sinh")) {
        if v_c == v_s {
            stats.folded_exprs += 1;
            return Some(Expr::Float { val: 1.0, line });
        }
    }
    None
}

#[inline(never)]
fn opt_fma_sub_fold(l: &Expr, r: &Expr, rk: NumKind, fn_ret: &HashMap<String, String>, line: usize, stats: &mut OptStats) -> Option<Expr> {
    if let Expr::BinOp { op: mop, left: ma, right: mb, .. } = l {
        if mop == "*" {
            let ka = infer_kind(ma, fn_ret);
            let kb = infer_kind(mb, fn_ret);
            if ka == kb && ka == rk && matches!(ka, NumKind::F64 | NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4) {
                let neg_r = match r {
                    Expr::Float { val, .. } => Expr::Float { val: -val, line },
                    _ => Expr::UnaryOp { op: "-".into(), operand: Box::new(r.clone()), line },
                };
                stats.fma_fused += 1;
                return Some(Expr::Call {
                    name: "fma".into(),
                    args: vec![*ma.clone(), *mb.clone(), neg_r],
                    line,
                });
            }
        }
    }
    None
}

#[inline(never)]
fn opt_binop_const_fold(op: &str, l: &Expr, r: &Expr, line: usize, stats: &mut OptStats) -> Option<Expr> {
    if let (Expr::Int { val: a, .. }, Expr::Int { val: b, .. }) = (l, r) {
        let folded = match op {
            "+" => Some(Expr::Int { val: a.wrapping_add(*b), line }),
            "-" => Some(Expr::Int { val: a.wrapping_sub(*b), line }),
            "*" => Some(Expr::Int { val: a.wrapping_mul(*b), line }),
            "/" if *b != 0 => Some(Expr::Float { val: (*a as f64) / (*b as f64), line }),
            "%" if *b != 0 => Some(Expr::Int { val: if *a == i64::MIN && *b == -1 { 0 } else { a % b }, line }),
            "==" => Some(Expr::Bool { val: a == b, line }),
            "!=" => Some(Expr::Bool { val: a != b, line }),
            "<" => Some(Expr::Bool { val: a < b, line }),
            "<=" => Some(Expr::Bool { val: a <= b, line }),
            ">" => Some(Expr::Bool { val: a > b, line }),
            ">=" => Some(Expr::Bool { val: a >= b, line }),
            _ => None,
        };
        if let Some(ex) = folded {
            stats.folded_exprs += 1;
            return Some(ex);
        }
    }
    let as_num = |x: &Expr| -> Option<(f64, bool)> {
        match x {
            Expr::Float { val, .. } => Some((*val, true)),
            Expr::Int { val, .. } => Some((*val as f64, false)),
            _ => None,
        }
    };
    if let (Some((a, af)), Some((b, bf))) = (as_num(l), as_num(r)) {
        if af || bf {
            let folded = match op {
                "+" => Some(Expr::Float { val: a + b, line }),
                "-" => Some(Expr::Float { val: a - b, line }),
                "*" => Some(Expr::Float { val: a * b, line }),
                "/" if b != 0.0 => Some(Expr::Float { val: a / b, line }),
                "%" if b != 0.0 => Some(Expr::Float { val: a % b, line }),
                "==" => Some(Expr::Bool { val: a == b, line }),
                "!=" => Some(Expr::Bool { val: a != b, line }),
                "<" => Some(Expr::Bool { val: a < b, line }),
                "<=" => Some(Expr::Bool { val: a <= b, line }),
                ">" => Some(Expr::Bool { val: a > b, line }),
                ">=" => Some(Expr::Bool { val: a >= b, line }),
                _ => None,
            };
            if let Some(ex) = folded {
                stats.folded_exprs += 1;
                return Some(ex);
            }
        }
    }
    if let (Expr::Bool { val: a, .. }, Expr::Bool { val: b, .. }) = (l, r) {
        match op {
            "&&" => { stats.folded_exprs += 1; return Some(Expr::Bool { val: *a && *b, line }); }
            "||" => { stats.folded_exprs += 1; return Some(Expr::Bool { val: *a || *b, line }); }
            "==" => { stats.folded_exprs += 1; return Some(Expr::Bool { val: a == b, line }); }
            "!=" => { stats.folded_exprs += 1; return Some(Expr::Bool { val: a != b, line }); }
            _ => {}
        }
    }
    None
}

#[inline(never)]
fn opt_fma_add_fold(
    l: &Expr,
    r: &Expr,
    lk: NumKind,
    rk: NumKind,
    fn_ret: &HashMap<String, String>,
    line: usize,
    stats: &mut OptStats,
) -> Option<Expr> {
    let mk_splat = |k: NumKind, scalar: Expr, ln: usize| -> Expr {
        match k {
            NumKind::Vec2 => Expr::Call { name: "vec2".into(), args: vec![scalar], line: ln },
            NumKind::Vec3 => Expr::Call { name: "vec3".into(), args: vec![scalar], line: ln },
            NumKind::Vec4 => Expr::Call { name: "vec4".into(), args: vec![scalar], line: ln },
            _ => scalar,
        }
    };
    if let Expr::BinOp { op: mop, left: ma, right: mb, .. } = l {
        if mop == "*" {
            let ka = infer_kind(ma, fn_ret);
            let kb = infer_kind(mb, fn_ret);
            if ka == kb && ka == rk && matches!(ka, NumKind::F64 | NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4) {
                stats.fma_fused += 1;
                return Some(Expr::Call {
                    name: "fma".into(),
                    args: vec![*ma.clone(), *mb.clone(), r.clone()],
                    line,
                });
            }
            if matches!(rk, NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4) && ka == rk && kb == NumKind::F64 {
                stats.fma_fused += 1;
                return Some(Expr::Call {
                    name: "fma".into(),
                    args: vec![*ma.clone(), mk_splat(rk, *mb.clone(), line), r.clone()],
                    line,
                });
            }
            if matches!(rk, NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4) && kb == rk && ka == NumKind::F64 {
                stats.fma_fused += 1;
                return Some(Expr::Call {
                    name: "fma".into(),
                    args: vec![mk_splat(rk, *ma.clone(), line), *mb.clone(), r.clone()],
                    line,
                });
            }
        }
    }
    if let Expr::BinOp { op: mop, left: ma, right: mb, .. } = r {
        if mop == "*" {
            let ka = infer_kind(ma, fn_ret);
            let kb = infer_kind(mb, fn_ret);
            if ka == kb && ka == lk && matches!(ka, NumKind::F64 | NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4) {
                stats.fma_fused += 1;
                return Some(Expr::Call {
                    name: "fma".into(),
                    args: vec![*ma.clone(), *mb.clone(), l.clone()],
                    line,
                });
            }
            if matches!(lk, NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4) && ka == lk && kb == NumKind::F64 {
                stats.fma_fused += 1;
                return Some(Expr::Call {
                    name: "fma".into(),
                    args: vec![*ma.clone(), mk_splat(lk, *mb.clone(), line), l.clone()],
                    line,
                });
            }
            if matches!(lk, NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4) && kb == lk && ka == NumKind::F64 {
                stats.fma_fused += 1;
                return Some(Expr::Call {
                    name: "fma".into(),
                    args: vec![mk_splat(lk, *ma.clone(), line), *mb.clone(), l.clone()],
                    line,
                });
            }
        }
    }
    None
}

#[inline(never)]
fn opt_int_call_fold(name: &str, opt_args: &[Expr], line: usize, stats: &mut OptStats) -> Option<Expr> {
    if !opt_args.iter().all(|a| matches!(a, Expr::Int { .. })) {
        return None;
    }
    let ints: Vec<i64> = opt_args
        .iter()
        .filter_map(|a| if let Expr::Int { val, .. } = a { Some(*val) } else { None })
        .collect();
    let folded = match (name, ints.as_slice()) {
        ("bit_not", &[a]) => Some(!a),
        ("bit_popcnt", &[a]) => Some((a as u64).count_ones() as i64),
        ("bit_clz", &[a]) => Some((a as u64).leading_zeros() as i64),
        ("bit_ctz", &[a]) => Some((a as u64).trailing_zeros() as i64),
        ("bit_rol", &[a, n]) => Some((a as u64).rotate_left((n & 63) as u32) as i64),
        ("bit_ror", &[a, n]) => Some((a as u64).rotate_right((n & 63) as u32) as i64),
        ("bit_gray_enc", &[a]) => Some(((a as u64) ^ ((a as u64) >> 1)) as i64),
        ("bit_zigzag_enc", &[a]) => Some((a << 1) ^ (a >> 63)),
        ("bit_and", &[a, b]) => Some(a & b),
        ("bit_or", &[a, b]) => Some(a | b),
        ("bit_xor", &[a, b]) => Some(a ^ b),
        ("bit_shl", &[a, s]) => Some(a.wrapping_shl((s & 63) as u32)),
        ("bit_shr", &[a, s]) => Some(a.wrapping_shr((s & 63) as u32)),
        ("swar_pack4", &[a, b, c, d]) => Some(
            (((a as u64) & 0xFFFF)
                | (((b as u64) & 0xFFFF) << 16)
                | (((c as u64) & 0xFFFF) << 32)
                | (((d as u64) & 0xFFFF) << 48)) as i64,
        ),
        ("poly_num", &[s, k]) => {
            let d = (s.max(3) - 2) as i128;
            let kk = k as i128;
            Some(if kk <= 0 { 0 } else { (kk * (d * kk - (d - 2)) / 2) as i64 })
        }
        ("poly_tri_enc", &[a, b]) => {
            let (aa, bb) = (a.max(1) as i128, b.max(1) as i128);
            let k = aa + bb - 1;
            Some((k * (k + 1) / 2 + 1 - bb) as i64)
        }
        ("poly_sq_enc", &[a, b]) => {
            let (aa, bb) = (a.max(1) as i128, b.max(1) as i128);
            let k = aa + (bb >> 1);
            Some((k * k + 1 - bb) as i64)
        }
        ("poly_cheb_enc", &[a, b]) => {
            let (aa, bb) = (a.max(1) as i128, b.max(1) as i128);
            let k = aa.max(bb);
            Some(if aa < k { ((k - 1) * (k - 1) + aa) as i64 } else { (k * k + 1 - bb) as i64 })
        }
        ("poly_enc", &[s, a, b]) => {
            let d = (s.max(3) - 2) as i128;
            let (aa, bb) = (a.max(1) as i128, b.max(1) as i128);
            let k = aa + (bb + d - 2) / d;
            Some((k * (d * k - (d - 2)) / 2 + 1 - bb) as i64)
        }
        ("poly_shell" | "poly_dec_a" | "poly_dec_b" | "poly_tri_dec_a" | "poly_tri_dec_b" | "poly_sq_dec_a" | "poly_sq_dec_b" | "poly_cheb_dec_a" | "poly_cheb_dec_b", _) => {
            fn isqrt_u(n: u128) -> u128 {
                if n < 2 { return n; }
                let sh = ((128 - n.leading_zeros() + 1) / 2).min(63);
                let mut x = if sh == 63 { 1u128 << 64 } else { 1u128 << sh };
                loop { let nx = (x + n / x) >> 1; if nx >= x { return x; } x = nx; }
            }
            let pnum = |s: i64, k: i128| -> i128 {
                if k <= 0 { 0 } else { let d = (s.max(3) - 2) as i128; k * (d * k - (d - 2)) / 2 }
            };
            let pshell = |s: i64, n: i64| -> i128 {
                if n <= 1 { return 1; }
                let d = (s.max(3) - 2) as i128;
                let disc = 8 * d * (n as i128 - 1) + (d - 2) * (d - 2);
                let r = isqrt_u(disc.max(0) as u128) as i128;
                (r + d - 2) / (2 * d) + 1
            };
            match (name, ints.as_slice()) {
                ("poly_shell", &[s, n]) => Some(pshell(s, n) as i64),
                ("poly_dec_a", &[s, n]) => {
                    let d = (s.max(3) - 2) as i128;
                    let k = pshell(s, n);
                    Some(((n.max(1) as i128 - pnum(s, k - 1) - 1) / d + 1) as i64)
                }
                ("poly_dec_b", &[s, n]) => {
                    let k = pshell(s, n);
                    Some((pnum(s, k) + 1 - n.max(1) as i128) as i64)
                }
                ("poly_tri_dec_a", &[n]) => {
                    let k = pshell(3, n);
                    Some((n.max(1) as i128 - (k - 1) * k / 2) as i64)
                }
                ("poly_tri_dec_b", &[n]) => {
                    let k = pshell(3, n);
                    Some((k * (k + 1) / 2 + 1 - n.max(1) as i128) as i64)
                }
                ("poly_sq_dec_a", &[n]) => {
                    let k = pshell(4, n);
                    Some(((n.max(1) as i128 - (k - 1) * (k - 1) + 1) >> 1) as i64)
                }
                ("poly_sq_dec_b", &[n]) => {
                    let k = pshell(4, n);
                    Some((k * k + 1 - n.max(1) as i128) as i64)
                }
                ("poly_cheb_dec_a", &[n]) => {
                    let nn = n.max(1) as i128;
                    let k = (isqrt_u((nn - 1) as u128) as i128) + 1;
                    let r = nn - (k - 1) * (k - 1);
                    Some((if r <= k { r } else { k }) as i64)
                }
                ("poly_cheb_dec_b", &[n]) => {
                    let nn = n.max(1) as i128;
                    let k = (isqrt_u((nn - 1) as u128) as i128) + 1;
                    let r = nn - (k - 1) * (k - 1);
                    Some((if r <= k { k } else { 2 * k - r }) as i64)
                }
                _ => None,
            }
        }
        _ => None,
    };
    if let Some(v) = folded {
        stats.folded_exprs += 1;
        return Some(Expr::Int { val: v, line });
    }
    None
}

fn opt_eg_from_ast(e: &Expr, depth: usize, allow_float_calls: bool) -> Option<String> {
    if depth > 6 {
        return None;
    }
    match e {
        Expr::Int { val, .. } => {
            if *val >= 0 { Some(val.to_string()) } else { Some(format!("(0 - {})", val.wrapping_neg())) }
        }
        Expr::VarRef { name, .. } => {
            if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                Some(name.clone())
            } else {
                None
            }
        }
        Expr::UnaryOp { op, operand, .. } if op == "-" => {
            let inner = opt_eg_from_ast(operand, depth + 1, allow_float_calls)?;
            Some(format!("(-{})", inner))
        }
        Expr::BinOp { op, left, right, .. } if matches!(op.as_str(), "+" | "-" | "*" | "/") => {
            let l = opt_eg_from_ast(left, depth + 1, allow_float_calls)?;
            let r = opt_eg_from_ast(right, depth + 1, allow_float_calls)?;
            Some(format!("({} {} {})", l, op, r))
        }
        Expr::Call { name, args, .. } if allow_float_calls && args.len() == 1 && matches!(name.as_str(), "sqrt" | "asinh") => {
            let a = opt_eg_from_ast(&args[0], depth + 1, allow_float_calls)?;
            Some(format!("{}({})", name, a))
        }
        _ => None,
    }
}

fn opt_eg_to_ast(eg: &EgExpr, line: usize, is_float: bool) -> Option<Expr> {
    match eg {
        EgExpr::Num(v) => Some(if is_float {
            Expr::Float { val: *v as f64, line }
        } else {
            Expr::Int { val: *v, line }
        }),
        EgExpr::Sym(s) => Some(Expr::VarRef { name: s.clone(), line }),
        EgExpr::Un("neg", a) => Some(Expr::UnaryOp {
            op: "-".into(),
            operand: Box::new(opt_eg_to_ast(a, line, is_float)?),
            line,
        }),
        EgExpr::Un(op @ ("sqrt" | "rsqrt" | "asinh"), a) if is_float => Some(Expr::Call {
            name: (*op).into(),
            args: vec![opt_eg_to_ast(a, line, is_float)?],
            line,
        }),
        EgExpr::Bin(op @ ("+" | "-" | "*" | "/"), a, b) => Some(Expr::BinOp {
            op: (*op).into(),
            left: Box::new(opt_eg_to_ast(a, line, is_float)?),
            right: Box::new(opt_eg_to_ast(b, line, is_float)?),
            line,
        }),
        EgExpr::Tri("fma", a, b, c) if is_float => Some(Expr::Call {
            name: "fma".into(),
            args: vec![
                opt_eg_to_ast(a, line, is_float)?,
                opt_eg_to_ast(b, line, is_float)?,
                opt_eg_to_ast(c, line, is_float)?,
            ],
            line,
        }),
        _ => None,
    }
}

fn opt_eg_has_fma(e: &Expr) -> bool {
    match e {
        Expr::Call { name, args, .. } => name == "fma" || args.iter().any(opt_eg_has_fma),
        Expr::BinOp { left, right, .. } => opt_eg_has_fma(left) || opt_eg_has_fma(right),
        Expr::UnaryOp { operand, .. } => opt_eg_has_fma(operand),
        _ => false,
    }
}

fn opt_expr_egraph_pass(expr: &Expr, kind: NumKind, line: usize, stats: &mut OptStats) -> Option<Expr> {
    let nodes = expr_node_count(expr);
    if !(5..=18).contains(&nodes) {
        return None;
    }
    let has_div = {
        fn hd(e: &Expr) -> bool {
            match e {
                Expr::BinOp { op, left, right, .. } => op == "/" || hd(left) || hd(right),
                Expr::UnaryOp { operand, .. } | Expr::Pipe { target: operand, .. } => hd(operand),
                Expr::Call { args, .. } => args.iter().any(hd),
                _ => false,
            }
        }
        hd(expr)
    };
    let is_float = kind == NumKind::F64 || has_div;
    let s = opt_eg_from_ast(expr, 0, is_float)?;
    let rep = egraph_saturate_and_extract_ex(&s, EgCostModel::Latency, 4, !is_float).ok()?;
    if !rep.verified_equiv || rep.cost_after >= rep.cost_before {
        return None;
    }
    let orig_eg = eg_parse_expr(&s).ok()?;
    let parsed = eg_parse_expr(&rep.opt_expr).ok()?;
    if !eg_verify_certified(&orig_eg, &parsed).1 {
        return None;
    }
    let opt_ast = opt_eg_to_ast(&parsed, line, is_float)?;
    if expr_node_count(&opt_ast) <= nodes {
        stats.folded_exprs += 1;
        if opt_eg_has_fma(&opt_ast) && !opt_eg_has_fma(expr) {
            stats.fma_fused += 1;
        }
        return Some(opt_ast);
    }
    None
}

fn opt_expr(expr: Expr, fn_ret: &HashMap<String, String>, stats: &mut OptStats) -> Expr {
    match expr {
        Expr::UnaryOp { op, operand, line } => {
            let sub = opt_expr(*operand, fn_ret, stats);
            match (op.as_str(), &sub) {
                ("-", Expr::Int { val, .. }) => {
                    if let Some(nv) = val.checked_neg() {
                        stats.folded_exprs += 1;
                        Expr::Int { val: nv, line }
                    } else {
                        Expr::UnaryOp { op, operand: Box::new(sub), line }
                    }
                }
                ("-", Expr::Float { val, .. }) => {
                    stats.folded_exprs += 1;
                    Expr::Float { val: -val, line }
                }
                ("!", Expr::Bool { val, .. }) => {
                    stats.folded_exprs += 1;
                    Expr::Bool { val: !val, line }
                }
                ("-", Expr::UnaryOp { op: inner_op, operand: inner, .. }) if inner_op == "-" => {
                    stats.folded_exprs += 1;
                    *inner.clone()
                }
                ("!", Expr::UnaryOp { op: inner_op, operand: inner, .. }) if inner_op == "!" => {
                    stats.folded_exprs += 1;
                    *inner.clone()
                }
                _ => Expr::UnaryOp { op, operand: Box::new(sub), line },
            }
        }
        Expr::BinOp { op, left, right, line } => {
            let l = opt_expr(*left, fn_ret, stats);
            let r = opt_expr(*right, fn_ret, stats);

            if let Some(ex) = opt_binop_const_fold(&op, &l, &r, line, stats) {
                return ex;
            }

            // Algebraic identities on numeric types
            let lk = infer_kind(&l, fn_ret);
            let rk = infer_kind(&r, fn_ret);
            let is_numeric_lr = matches!(lk, NumKind::I64 | NumKind::F64 | NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4)
                && matches!(rk, NumKind::I64 | NumKind::F64 | NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4);
            if is_numeric_lr {
                let is_zero = |x: &Expr| matches!(x, Expr::Int { val: 0, .. }) || matches!(x, Expr::Float { val, .. } if *val == 0.0);
                let is_one = |x: &Expr| matches!(x, Expr::Int { val: 1, .. }) || matches!(x, Expr::Float { val, .. } if *val == 1.0);
                if lk == NumKind::I64 && rk == NumKind::I64 {
                    if let Some(ex) = opt_binop_i64_fold(&op, &l, &r, line, stats) {
                        return ex;
                    }
                }
                if op == "+" && is_zero(&r) && lk != NumKind::I64 {
                    stats.folded_exprs += 1;
                    return l;
                }
                if op == "+" && is_zero(&l) && rk != NumKind::I64 {
                    stats.folded_exprs += 1;
                    return r;
                }
                if op == "-" && is_zero(&r) && lk != NumKind::I64 {
                    stats.folded_exprs += 1;
                    return l;
                }
                if op == "*" && is_one(&r) && matches!(r, Expr::Float { .. }) && lk == NumKind::F64 {
                    stats.folded_exprs += 1;
                    return l;
                }
                if op == "*" && is_one(&l) && matches!(l, Expr::Float { .. }) && rk == NumKind::F64 {
                    stats.folded_exprs += 1;
                    return r;
                }
                if op == "/" && is_one(&r) && lk != NumKind::I64 {
                    stats.folded_exprs += 1;
                    return l;
                }
                if op == "*" && is_zero(&r) && lk == NumKind::F64 && matches!(l, Expr::VarRef { .. } | Expr::Float { .. } | Expr::Int { .. }) {
                    stats.folded_exprs += 1;
                    return Expr::Float { val: 0.0, line };
                }
                if op == "*" && is_zero(&l) && rk == NumKind::F64 && matches!(r, Expr::VarRef { .. } | Expr::Float { .. } | Expr::Int { .. }) {
                    stats.folded_exprs += 1;
                    return Expr::Float { val: 0.0, line };
                }

                // Strength reduction: 1.0 / sqrt(y) -> rsqrt(y) and x / sqrt(y) -> x * rsqrt(y)
                if op == "/" {
                    if let Expr::Call { name: cname, args: cargs, .. } = &r {
                        if cname == "sqrt" && cargs.len() == 1 {
                            if is_one(&l) {
                                stats.strength_reduced += 1;
                                return Expr::Call {
                                    name: "rsqrt".into(),
                                    args: cargs.clone(),
                                    line,
                                };
                            } else if matches!(lk, NumKind::F64 | NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4) {
                                stats.strength_reduced += 1;
                                return Expr::BinOp {
                                    op: "*".into(),
                                    left: Box::new(l),
                                    right: Box::new(Expr::Call {
                                        name: "rsqrt".into(),
                                        args: cargs.clone(),
                                        line,
                                    }),
                                    line,
                                };
                            }
                        }
                    }
                }

                // Strength reduction: exact power-of-2 float/vec division -> multiply reciprocal (zero ULP drift)
                if op == "/" {
                    if let Expr::Float { val: d, .. } = r {
                        if d.is_normal() && (d.to_bits() & ((1u64 << 52) - 1)) == 0 && d.abs() != 1.0 && (1.0 / d).is_normal() {
                            stats.strength_reduced += 1;
                            return Expr::BinOp {
                                op: "*".into(),
                                left: Box::new(l),
                                right: Box::new(Expr::Float { val: 1.0 / d, line }),
                                line,
                            };
                        }
                    }
                }

                // Unit-circle / SO(4) Pythagorean invariant: cos(x)*cos(x) + sin(x)*sin(x) -> 1.0
                if op == "+" {
                    if let Some(ex) = opt_trig_pythag_fold(&l, &r, line, stats) {
                        return ex;
                    }
                }

                // Hardware FMA fusion: (a * b) + c or c + (a * b) -> fma(a, b, c) for F64, Vec2/3/4, and vec * scalar
                if op == "+" {
                    if let Some(ex) = opt_fma_add_fold(&l, &r, lk, rk, fn_ret, line, stats) {
                        return ex;
                    }
                }
                if op == "-" {
                    if lk == NumKind::F64 && rk == NumKind::F64 {
                        if let (Expr::VarRef { name: ln, .. }, Expr::VarRef { name: rn, .. }) = (&l, &r) {
                            if ln == rn {
                                stats.folded_exprs += 1;
                                return Expr::Float { val: 0.0, line };
                            }
                        }
                    }
                    if let Some(ex) = opt_hyp_invariant_sub(&l, &r, line, stats) {
                        return ex;
                    }
                    if let Some(ex) = opt_fma_sub_fold(&l, &r, rk, fn_ret, line, stats) {
                        return ex;
                    }
                }
            }

            let fallback = Expr::BinOp { op, left: Box::new(l), right: Box::new(r), line };
            if matches!(lk, NumKind::I64 | NumKind::F64) && lk == rk {
                if let Some(opt_eg) = opt_expr_egraph_pass(&fallback, lk, line, stats) {
                    return opt_eg;
                }
            }
            fallback
        }
        Expr::Pipe { target, line } => Expr::Pipe { target: Box::new(opt_expr(*target, fn_ret, stats)), line },
        Expr::ListLit { elements, line } => Expr::ListLit {
            elements: elements.into_iter().map(|e| opt_expr(e, fn_ret, stats)).collect(),
            line,
        },
        Expr::VecLit { elements, line } => Expr::VecLit {
            elements: elements.into_iter().map(|e| opt_expr(e, fn_ret, stats)).collect(),
            line,
        },
        Expr::MatLit { rows, cols, fill, line } => Expr::MatLit {
            rows: Box::new(opt_expr(*rows, fn_ret, stats)),
            cols: Box::new(opt_expr(*cols, fn_ret, stats)),
            fill: fill.map(|f| Box::new(opt_expr(*f, fn_ret, stats))),
            line,
        },
        Expr::Index { target, index, index2, line } => Expr::Index {
            target: Box::new(opt_expr(*target, fn_ret, stats)),
            index: Box::new(opt_expr(*index, fn_ret, stats)),
            index2: index2.map(|i| Box::new(opt_expr(*i, fn_ret, stats))),
            line,
        },
        Expr::Slice { target, start, end, line } => Expr::Slice {
            target: Box::new(opt_expr(*target, fn_ret, stats)),
            start: Box::new(opt_expr(*start, fn_ret, stats)),
            end: Box::new(opt_expr(*end, fn_ret, stats)),
            line,
        },
        Expr::Call { name, args, line } => {
            let opt_args: Vec<Expr> = args.into_iter().map(|a| opt_expr(a, fn_ret, stats)).collect();
            if name == "pow" {
                if let Some(ex) = opt_pow_strength_reduce(&opt_args, fn_ret, line, stats) {
                    return ex;
                }
            }
            if let Some(ex) = opt_hyp_call_fold(&name, &opt_args, line, stats) {
                return ex;
            }
            if let Some(ex) = opt_std_math_fold(&name, &opt_args, line, stats) {
                return ex;
            }
            if let Some(ex) = opt_call_identities(&name, &opt_args, fn_ret, line, stats) {
                return ex;
            }
            if let Some(ex) = opt_int_call_fold(&name, &opt_args, line, stats) {
                return ex;
            }
            Expr::Call {
                name,
                args: opt_args,
                line,
            }
        }
        Expr::MethodCall { target, method, args, line } => Expr::MethodCall {
            target,
            method,
            args: args.into_iter().map(|a| opt_expr(a, fn_ret, stats)).collect(),
            line,
        },
        Expr::FieldAccess { target, field, line } => Expr::FieldAccess {
            target: Box::new(opt_expr(*target, fn_ret, stats)),
            field,
            line,
        },
        Expr::RegionExpr { body, cache_budget, wipe, line } => Expr::RegionExpr {
            body: opt_block(body, fn_ret, stats),
            cache_budget,
            wipe,
            line,
        },
        other => other,
    }
}

fn opt_par_args(args: Vec<ParCallArg>, fn_ret: &HashMap<String, String>, stats: &mut OptStats) -> Vec<ParCallArg> {
    args.into_iter()
        .map(|mut a| {
            a.expr = opt_expr(a.expr, fn_ret, stats);
            a
        })
        .collect()
}

fn opt_block(stmts: Vec<Stmt>, fn_ret: &HashMap<String, String>, stats: &mut OptStats) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    let total = stmts.len();
    for (idx, st) in stmts.into_iter().enumerate() {
        let mut terminated = false;
        let transformed = match st {
            Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, is_let, explicit_type, line } => {
                Stmt::VarAssign {
                    name,
                    value: opt_expr(value, fn_ret, stats),
                    op,
                    capacity,
                    cap2,
                    in_cache,
                    in_shared,
                    stack_name,
                    is_let,
                    explicit_type,
                    line,
                }
            }
            Stmt::IndexAssign { target, index, index2, value, op, line } => Stmt::IndexAssign {
                target,
                index: opt_expr(index, fn_ret, stats),
                index2: index2.map(|i| opt_expr(i, fn_ret, stats)),
                value: opt_expr(value, fn_ret, stats),
                op,
                line,
            },
            Stmt::Clear { targets, line } => {
                let ts = targets
                    .into_iter()
                    .map(|t| match t {
                        ClearTarget::ListSlice { name, start, end, line } => ClearTarget::ListSlice {
                            name,
                            start: opt_expr(start, fn_ret, stats),
                            end: opt_expr(end, fn_ret, stats),
                            line,
                        },
                        ClearTarget::ListMethod { name, method, arg, line } => ClearTarget::ListMethod {
                            name,
                            method,
                            arg: opt_expr(arg, fn_ret, stats),
                            line,
                        },
                        other => other,
                    })
                    .collect();
                Stmt::Clear { targets: ts, line }
            }
            Stmt::Cache { op, target, slot, dst, line } => Stmt::Cache {
                op,
                target: opt_expr(target, fn_ret, stats),
                slot,
                dst: dst.map(|d| opt_expr(d, fn_ret, stats)),
                line,
            },
            Stmt::Region { body, cache_budget, stack_name, wipe, target_var, is_let, line } => Stmt::Region {
                body: opt_block(body, fn_ret, stats),
                cache_budget,
                stack_name,
                wipe,
                target_var,
                is_let,
                line,
            },
            Stmt::ParBlock { tasks, line } => Stmt::ParBlock {
                tasks: tasks
                    .into_iter()
                    .map(|mut t| {
                        t.args = opt_par_args(t.args, fn_ret, stats);
                        t
                    })
                    .collect(),
                line,
            },
            Stmt::ParOver { source, chunk_size, slice_var, out_var, body, line } => Stmt::ParOver {
                source,
                chunk_size: opt_expr(chunk_size, fn_ret, stats),
                slice_var,
                out_var,
                body: opt_block(body, fn_ret, stats),
                line,
            },
            Stmt::Spawn { handle_var, mut call, line } => {
                call.args = opt_par_args(call.args, fn_ret, stats);
                Stmt::Spawn { handle_var, call, line }
            }
            Stmt::Dispatch { kernel, width, height, args, line } => Stmt::Dispatch {
                kernel,
                width: opt_expr(width, fn_ret, stats),
                height: opt_expr(height, fn_ret, stats),
                args: opt_par_args(args, fn_ret, stats),
                line,
            },
            Stmt::If { cond, then_body, else_body, line } => {
                let mut arms = vec![(cond, then_body, line)];
                let mut cur_else = else_body;
                while cur_else.len() == 1 && matches!(cur_else[0], Stmt::If { .. }) {
                    if let Some(Stmt::If { cond: c2, then_body: tb2, else_body: eb2, line: l2 }) = cur_else.pop() {
                        arms.push((c2, tb2, l2));
                        cur_else = eb2;
                    }
                }
                let mut kept_arms: Vec<(Expr, Vec<Stmt>, usize)> = Vec::new();
                let mut folded_tail: Option<Vec<Stmt>> = None;
                let mut arms_iter = arms.into_iter();
                while let Some((ac, atb, al)) = arms_iter.next() {
                    let oc = opt_expr(ac, fn_ret, stats);
                    if let Expr::Bool { val, .. } = oc {
                        stats.folded_exprs += 1;
                        if val {
                            let rem_arms = arms_iter.count();
                            let dead_else_len = if rem_arms > 0 { 1 } else { cur_else.len() };
                            stats.dce_stmts += dead_else_len;
                            folded_tail = Some(opt_block(atb, fn_ret, stats));
                            cur_else.clear();
                            break;
                        } else {
                            stats.dce_stmts += atb.len();
                            continue;
                        }
                    }
                    kept_arms.push((oc, opt_block(atb, fn_ret, stats), al));
                }
                let acc_else = match folded_tail {
                    Some(t) => t,
                    None => opt_block(cur_else, fn_ret, stats),
                };
                if kept_arms.is_empty() {
                    let mut hit_term = false;
                    for sub in acc_else {
                        if matches!(sub, Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. }) {
                            hit_term = true;
                        }
                        out.push(sub);
                        if hit_term { break; }
                    }
                    if hit_term {
                        stats.dce_stmts += total.saturating_sub(idx + 1);
                        break;
                    }
                    continue;
                }
                if let Some((oc, opt_then, al)) = kept_arms.pop() {
                    let mut node = if let Some(sw) = try_promote_if_chain_to_switch(&oc, &opt_then, &acc_else, al) {
                        stats.switches_optimized += 1;
                        sw
                    } else {
                        Stmt::If {
                            cond: oc,
                            then_body: opt_then,
                            else_body: acc_else,
                            line: al,
                        }
                    };
                    while let Some((oc2, opt_then2, al2)) = kept_arms.pop() {
                        let eb = vec![node];
                        node = if let Some(sw) = try_promote_if_chain_to_switch(&oc2, &opt_then2, &eb, al2) {
                            stats.switches_optimized += 1;
                            sw
                        } else {
                            Stmt::If {
                                cond: oc2,
                                then_body: opt_then2,
                                else_body: eb,
                                line: al2,
                            }
                        };
                    }
                    node
                } else {
                    Stmt::If {
                        cond: Expr::Bool { val: false, line },
                        then_body: Vec::new(),
                        else_body: acc_else,
                        line,
                    }
                }
            }
            Stmt::Switch { expr, mode, width, cases, default_body, line } => {
                let oe = opt_expr(expr, fn_ret, stats);
                let mut ocases = Vec::with_capacity(cases.len());
                for cs in cases {
                    ocases.push(SwitchCase {
                        patterns: cs.patterns,
                        body: opt_block(cs.body, fn_ret, stats),
                        line: cs.line,
                    });
                }
                let odef = opt_block(default_body, fn_ret, stats);
                if mode == "val" {
                    if let Expr::Int { val, .. } = oe {
                        let matched = ocases.iter().find(|cs| {
                            cs.patterns.iter().any(|&(lo, hi)| match hi {
                                Some(h) => val >= lo && val <= h,
                                None => val == lo,
                            })
                        });
                        let chosen = matched.map(|c| c.body.clone()).unwrap_or(odef);
                        stats.switches_optimized += 1;
                        stats.folded_exprs += 1;
                        let mut hit_term = false;
                        for sub in chosen {
                            if matches!(sub, Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. }) {
                                hit_term = true;
                            }
                            out.push(sub);
                            if hit_term { break; }
                        }
                        if hit_term {
                            stats.dce_stmts += total.saturating_sub(idx + 1);
                            break;
                        }
                        continue;
                    }
                }
                Stmt::Switch {
                    expr: oe,
                    mode,
                    width,
                    cases: ocases,
                    default_body: odef,
                    line,
                }
            }
            Stmt::For { var, start, end, step, body, line } => {
                let os = opt_expr(start, fn_ret, stats);
                let oe = opt_expr(end, fn_ret, stats);
                let ost = step.map(|s| opt_expr(s, fn_ret, stats));
                if let (Expr::Int { val: a, .. }, Expr::Int { val: b, .. }) = (&os, &oe) {
                    let pos_step = ost.as_ref().map_or(true, |st| matches!(st, Expr::Int { val: sv, .. } if *sv > 0));
                    if pos_step && a >= b {
                        stats.dce_stmts += 1 + body.len();
                        continue;
                    }
                }
                Stmt::For {
                    var,
                    start: os,
                    end: oe,
                    step: ost,
                    body: opt_block(body, fn_ret, stats),
                    line,
                }
            }
            Stmt::While { cond, bound, body, line } => {
                let oc = opt_expr(cond, fn_ret, stats);
                if matches!(oc, Expr::Bool { val: false, .. }) {
                    stats.dce_stmts += 1 + body.len();
                    continue;
                }
                Stmt::While {
                    cond: oc,
                    bound,
                    body: opt_block(body, fn_ret, stats),
                    line,
                }
            }
            Stmt::Return { value, line } => {
                terminated = true;
                Stmt::Return { value: value.map(|v| opt_expr(v, fn_ret, stats)), line }
            }
            Stmt::Yield { value, line } => Stmt::Yield { value: opt_expr(value, fn_ret, stats), line },
            Stmt::Break { line } => {
                terminated = true;
                Stmt::Break { line }
            }
            Stmt::Continue { line } => {
                terminated = true;
                Stmt::Continue { line }
            }
            Stmt::ExprStmt { expr, line } => Stmt::ExprStmt { expr: opt_expr(expr, fn_ret, stats), line },
            other => other,
        };
        out.push(transformed);
        if terminated {
            stats.dce_stmts += total.saturating_sub(idx + 1);
            break;
        }
    }
    out
}

pub fn optimize_program(program: &Program) -> (Program, OptStats) {
    let mut stats = OptStats::default();
    let mut p = program.clone();
    let fn_ret_pre: HashMap<String, String> = p
        .functions
        .iter()
        .map(|f| (f.name.clone(), f.return_type.clone()))
        .collect();
    if p.call_cfg.inline_max > 0 && p.call_cfg.mode != "standard" {
        let mut leaves = HashMap::new();
        for f in &p.functions {
            if f.name == "main" || f.gpu_workgroup.is_some() || f.body.is_empty() || f.body.len() > 11 || f.max_depth.is_some() {
                continue;
            }
            if !f.params.iter().all(|pm| {
                matches!(pm.mode.as_str(), "in" | "val")
                    && matches!(
                        pm.type_name.as_deref().or_else(|| infer_preset_type(&pm.name)).unwrap_or("f64"),
                        "i64" | "u64" | "f64" | "bool" | "vec2" | "vec3" | "vec4" | "quat" | "rgba"
                    )
            }) {
                continue;
            }
            let param_names: HashSet<&str> = f.params.iter().map(|pm| pm.name.as_str()).collect();
            let mut inserted = false;
            if let Some(Stmt::Return { value: Some(ref re), .. }) = f.body.last() {
                let mut local_env: HashMap<String, Expr> = HashMap::new();
                let mut ok_fold = true;
                for st in &f.body[..f.body.len() - 1] {
                    if let Stmt::VarAssign { name, value, op, capacity, cap2, in_cache, in_shared, stack_name, .. } = st {
                        if op == "=" && capacity.is_none() && cap2.is_none() && !*in_cache && !*in_shared && stack_name.is_none() && !param_names.contains(name.as_str()) {
                            let sub_val = subst_expr_params(value.clone(), &local_env);
                            let pure_ok = crate::optimizer_loop_opt::is_pure_expr(&sub_val);
                            if pure_ok && !expr_contains_call_to_self(&f.name, &sub_val) && !expr_uses_call_ctx(&sub_val) && expr_node_count(&sub_val) <= 40 {
                                local_env.insert(name.clone(), sub_val);
                                continue;
                            }
                        }
                    }
                    ok_fold = false;
                    break;
                }
                if ok_fold {
                    let folded_ret = subst_expr_params(re.clone(), &local_env);
                    if !expr_contains_call_to_self(&f.name, &folded_ret)
                        && !expr_uses_call_ctx(&folded_ret)
                        && expr_node_count(&folded_ret) <= 96
                    {
                        leaves.insert(
                            f.name.clone(),
                            InlineLeaf {
                                params: f.params.iter().map(|pm| pm.name.clone()).collect(),
                                ret_expr: folded_ret,
                            },
                        );
                        inserted = true;
                    }
                }
            }
            // Branchless conditional leaf normalization: [If cond { Return a }, Return b] or If/Else Return -> select(cond, a, b)
            if !inserted
                && matches!(
                    f.return_type.as_str(),
                    "i64" | "u64" | "f64" | "bool" | "vec2" | "vec3" | "vec4" | "quat" | "rgba"
                )
            {
                let pair = match f.body.as_slice() {
                    [Stmt::If { cond, then_body, else_body, line }, Stmt::Return { value: Some(b), .. }]
                        if else_body.is_empty() && then_body.len() == 1 =>
                    {
                        if let Stmt::Return { value: Some(a), .. } = &then_body[0] {
                            Some((cond, a, b, *line))
                        } else {
                            None
                        }
                    }
                    [Stmt::If { cond, then_body, else_body, line }]
                        if then_body.len() == 1 && else_body.len() == 1 =>
                    {
                        if let (
                            Stmt::Return { value: Some(a), .. },
                            Stmt::Return { value: Some(b), .. },
                        ) = (&then_body[0], &else_body[0])
                        {
                            Some((cond, a, b, *line))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((cond, a, b, ln)) = pair {
                    let ka = infer_kind(a, &fn_ret_pre);
                    let kb = infer_kind(b, &fn_ret_pre);
                    if ka == kb
                        && matches!(ka, NumKind::I64 | NumKind::F64 | NumKind::Bool | NumKind::Vec2 | NumKind::Vec3 | NumKind::Vec4)
                        && expr_is_branchless_safe(cond)
                        && expr_is_branchless_safe(a)
                        && expr_is_branchless_safe(b)
                        && expr_node_count(cond) <= 16
                        && expr_node_count(a) <= 16
                        && expr_node_count(b) <= 16
                    {
                        leaves.insert(
                            f.name.clone(),
                            InlineLeaf {
                                params: f.params.iter().map(|pm| pm.name.clone()).collect(),
                                ret_expr: Expr::Call {
                                    name: "select".into(),
                                    args: vec![cond.clone(), a.clone(), b.clone()],
                                    line: ln,
                                },
                            },
                        );
                    }
                }
            }
        }
        if !leaves.is_empty() {
            for f in &mut p.functions {
                f.body = inline_in_stmts(std::mem::take(&mut f.body), &leaves, &mut stats);
            }
            p.top_stmts = inline_in_stmts(std::mem::take(&mut p.top_stmts), &leaves, &mut stats);
        }
    }
    let mut fn_ret: HashMap<String, String> = HashMap::with_capacity(p.functions.len());
    for f in &p.functions {
        fn_ret.insert(f.name.clone(), f.return_type.clone());
    }
    let mut fn_param_modes: HashMap<String, Vec<bool>> = HashMap::with_capacity(p.functions.len());
    for f in &p.functions {
        fn_param_modes.insert(
            f.name.clone(),
            f.params.iter().map(|pm| matches!(pm.mode.as_str(), "in" | "val")).collect(),
        );
    }

    let mut pcls = Vec::new();
    let mut pbounds = HashMap::new();
    let mut pfbounds = HashMap::new();
    let mut pids = HashMap::new();
    let mut pdeps: HashMap<i32, HashSet<String>> = HashMap::new();
    for f in &mut p.functions {
        f.body = opt_block(std::mem::take(&mut f.body), &fn_ret, &mut stats);
        if const_copy_prop_stmts(&mut f.body, &fn_param_modes, &mut stats) {
            f.body = opt_block(std::mem::take(&mut f.body), &fn_ret, &mut stats);
        }
        pcls.clear();
        pbounds.clear();
        pfbounds.clear();
        pids.clear();
        pdeps.clear();
        f.body = sat_prune_block(std::mem::take(&mut f.body), &mut pcls, &mut pbounds, &mut pfbounds, &mut pids, &mut pdeps, &mut stats);
        dse_pass_stmts(&mut f.body, &mut stats);
    }
    p.top_stmts = opt_block(std::mem::take(&mut p.top_stmts), &fn_ret, &mut stats);
    if const_copy_prop_stmts(&mut p.top_stmts, &fn_param_modes, &mut stats) {
        p.top_stmts = opt_block(std::mem::take(&mut p.top_stmts), &fn_ret, &mut stats);
    }
    pcls.clear();
    pbounds.clear();
    pfbounds.clear();
    pids.clear();
    pdeps.clear();
    p.top_stmts = sat_prune_block(std::mem::take(&mut p.top_stmts), &mut pcls, &mut pbounds, &mut pfbounds, &mut pids, &mut pdeps, &mut stats);
    dse_pass_stmts(&mut p.top_stmts, &mut stats);

    // Dead user-function elimination when main or top-level statements exist (O(F) index lookup)
    let has_entry = p.functions.iter().any(|f| f.name == "main") || !p.top_stmts.is_empty();
    if has_entry && !p.functions.is_empty() {
        let mut fn_index: HashMap<String, usize> = HashMap::with_capacity(p.functions.len());
        for (i, f) in p.functions.iter().enumerate() {
            fn_index.insert(f.name.clone(), i);
        }
        let mut reachable = HashSet::with_capacity(p.functions.len());
        let mut queue = Vec::with_capacity(p.functions.len());
        if fn_index.contains_key("main") {
            reachable.insert("main".to_string());
            queue.push("main".to_string());
        }
        let mut calls = HashSet::new();
        collect_calls_in_stmts(&p.top_stmts, &mut calls);
        for tc in calls.drain() {
            if reachable.insert(tc.clone()) {
                queue.push(tc);
            }
        }
        while let Some(cur) = queue.pop() {
            if let Some(&idx) = fn_index.get(&cur) {
                collect_calls_in_stmts(&p.functions[idx].body, &mut calls);
                for c in calls.drain() {
                    if reachable.insert(c.clone()) {
                        queue.push(c);
                    }
                }
            }
        }
        let before = p.functions.len();
        p.functions.retain(|f| reachable.contains(&f.name));
        stats.pruned_fns = before.saturating_sub(p.functions.len());
    }

    let pre_loop_changes = stats.folded_exprs + stats.strength_reduced;
    crate::optimizer_loop_opt::run_loop_and_cse_passes(&mut p, &mut stats);
    if stats.folded_exprs + stats.strength_reduced > pre_loop_changes {
        for f in &mut p.functions {
            f.body = opt_block(std::mem::take(&mut f.body), &fn_ret, &mut stats);
            if const_copy_prop_stmts(&mut f.body, &fn_param_modes, &mut stats) {
                f.body = opt_block(std::mem::take(&mut f.body), &fn_ret, &mut stats);
            }
            dse_pass_stmts(&mut f.body, &mut stats);
        }
        p.top_stmts = opt_block(std::mem::take(&mut p.top_stmts), &fn_ret, &mut stats);
        if const_copy_prop_stmts(&mut p.top_stmts, &fn_param_modes, &mut stats) {
            p.top_stmts = opt_block(std::mem::take(&mut p.top_stmts), &fn_ret, &mut stats);
        }
        dse_pass_stmts(&mut p.top_stmts, &mut stats);
        crate::optimizer_loop_opt::run_loop_and_cse_passes(&mut p, &mut stats);
    }

    (p, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_source;

    #[test]
    fn pow_strength_reduction_folds_to_mul_sqrt_rsqrt() {
        let fn_ret = HashMap::new();
        let mut st = OptStats::default();
        let x = Expr::VarRef { name: "f_x".into(), line: 1 };
        let sq = opt_call_identities("pow", &[x.clone(), Expr::Float { val: 2.0, line: 1 }], &fn_ret, 1, &mut st);
        assert!(matches!(sq, Some(Expr::BinOp { ref op, .. }) if op == "*"));
        let ix = Expr::VarRef { name: "i_x".into(), line: 1 };
        let sq_i = opt_call_identities("pow", &[ix, Expr::Float { val: 2.0, line: 1 }], &fn_ret, 1, &mut st);
        assert!(sq_i.is_none(), "pow(i_x, 2.0) must not fold i64 into integer multiply");
        let sr = opt_call_identities("pow", &[x.clone(), Expr::Float { val: 0.5, line: 1 }], &fn_ret, 1, &mut st);
        assert!(matches!(sr, Some(Expr::Call { ref name, .. }) if name == "sqrt"));
        let rsr = opt_call_identities("pow", &[x, Expr::Float { val: -0.5, line: 1 }], &fn_ret, 1, &mut st);
        assert!(matches!(rsr, Some(Expr::Call { ref name, .. }) if name == "rsqrt"));
        assert_eq!(st.strength_reduced, 3);
    }

    #[test]
    fn egraph_pass_factors_common_factor_and_preserves_vm_result() {
        let src = "@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void {\n  i_x = 7;\n  i_a = 3;\n  i_b = 5;\n  i_r = (i_x * i_a) + (i_x * i_b);\n  print(i_r);\n  clear i_x i_a i_b i_r;\n}";
        let prog = parse_source(src).expect("parse");
        let (opt_p, st) = optimize_program(&prog);
        assert!(st.folded_exprs >= 1, "expected egraph factor fold, stats={:?}", st);
        let report = crate::verifier::verify_program(&opt_p, None);
        assert!(report.ok, "verify={:?}", report.diagnostics);
        let res = crate::vm::run_program(&opt_p, &report);
        assert!(res.ok && res.stdout.trim().contains("56"), "out={:?}", res.stdout);
    }

    #[test]
    fn unrolled_inner_loop_folds_to_constant_and_hoists_out_of_outer_loop() {
        let src = r#"@mem(8KB);
@cache(1KB);
@call(1KB);
fn k(in i_n: i64) -> f64 {
  f_acc = 0.0;
  for i_i in 0..i_n {
    f_s = 0.0;
    for i_j in 0..4 {
      f_s = f_s + float(i_j) * 0.25;
    }
    f_acc = f_acc + f_s;
  }
  return f_acc;
}
fn main() -> void {
  print(k(100));
}
"#;
        let prog = parse_source(src).expect("parse");
        let (opt_p, _st) = optimize_program(&prog);
        let rep = crate::verifier::verify_program(&opt_p, None);
        assert!(rep.ok, "verify={:?}", rep.diagnostics);
        let res = crate::vm::run_program(&opt_p, &rep);
        assert!(res.ok);
        let val: f64 = res.stdout.trim().parse().expect("float stdout");
        assert!((val - 150.0).abs() < 1e-9, "got {val}");
        let kfn = opt_p.functions.iter().find(|f| f.name == "k").expect("k");
        let has_nested_for = kfn.body.iter().any(|s| matches!(s, Stmt::For { body, .. } if body.iter().any(|b| matches!(b, Stmt::For { .. }))));
        assert!(!has_nested_for, "inner 0..4 loop should be unrolled and eliminated");
        let rs = crate::codegen::emit_rust(&opt_p, &rep);
        assert!(rs.len() < 200_000, "sae_runtime should be elided on pure compute, len={}", rs.len());
    }

    #[test]
    fn float_equality_const_fold_is_exact_ieee() {
        let src = r#"@mem(4KB);
@cache(1KB);
@call(1KB);
fn main() -> void {
  b_eq = 0.0000000000001 == 0.0;
  b_ne = 0.0000000000001 != 0.0;
  print(b_eq);
  print(b_ne);
}
"#;
        let prog = parse_source(src).expect("parse");
        let (opt_p, _st) = optimize_program(&prog);
        let rep = crate::verifier::verify_program(&opt_p, None);
        assert!(rep.ok, "verify={:?}", rep.diagnostics);
        let res = crate::vm::run_program(&opt_p, &rep);
        assert!(res.ok, "err={:?}", res.error);
        let lines: Vec<&str> = res.stdout.lines().map(str::trim).collect();
        assert_eq!(lines, vec!["false", "true"]);
    }

    #[test]
    fn pass2_optimizer_preserves_div_precision_and_float_promotion() {
        let src = r#"@mem(4KB);
@cache(1KB);
@call(1KB);
fn k(in i_x: i64, in f_y: f64) -> f64 {
  f_a = i_x / 2;
  f_b = i_x * 1.0;
  f_c = f_y / 3.0;
  return f_a + f_b + f_c;
}
fn main() -> void {
  print(k(3, 9.0));
}
"#;
        let prog = parse_source(src).expect("parse");
        let (opt_p, _st) = optimize_program(&prog);
        let rep = crate::verifier::verify_program(&opt_p, None);
        assert!(rep.ok, "verify={:?}", rep.diagnostics);
        let res = crate::vm::run_program(&opt_p, &rep);
        assert!(res.ok, "err={:?}", res.error);
        let val: f64 = res.stdout.trim().parse().expect("float stdout");
        assert!((val - 7.5).abs() < 1e-12, "got {val}, expected 7.5");

        // Verify directly on the const-fold helper that x / 3.0 is NOT rewritten to x * (1.0 / 3.0)
        // and that integer * 1.0 is NOT stripped of its float promotion.
        let mut st = OptStats::default();
        let x = Expr::VarRef { name: "f_y".into(), line: 1 };
        let folded_div3 = opt_binop_const_fold("/", &x, &Expr::Float { val: 3.0, line: 1 }, 1, &mut st);
        assert!(
            folded_div3.is_none(),
            "expected non-pow2 / 3.0 preserved (None), got {folded_div3:?}"
        );
        let ix = Expr::VarRef { name: "i_x".into(), line: 1 };
        let folded_mul1 = opt_binop_const_fold("*", &ix, &Expr::Float { val: 1.0, line: 1 }, 1, &mut st);
        assert!(
            folded_mul1.is_none(),
            "expected int * 1.0 float promotion preserved (None), got {folded_mul1:?}"
        );
    }
}
