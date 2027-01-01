//! Native Rust Codegen Call Dispatch Helpers (`codegen_rust_calls`).
//!
//! Pure leaf formatting helpers for stackC builtin calls, separated from `codegen_rust`
//! to keep file/function sizes compact with zero module cycles.

use crate::ast::Expr;
use crate::tokens::default_type_size;

pub trait RsExprEmitter {
    fn expr_type_of(&self, e: &Expr) -> String;
    fn emit_expr_str(&mut self, e: &Expr, indent: &str, out: &mut Vec<String>) -> String;
    fn var_size_of(&self, var_name: &str) -> Option<usize>;
    fn var_stack_of(&self, var_name: &str) -> Option<&str>;
    fn emit_var_ref_borrow(&mut self, e: &Expr, indent: &str, out: &mut Vec<String>) -> String;
}

fn as_f<H: RsExprEmitter>(host: &mut H, e_arg: &Expr, indent: &str, out: &mut Vec<String>) -> String {
    let t = host.expr_type_of(e_arg);
    let s = host.emit_expr_str(e_arg, indent, out);
    if t == "i64" {
        format!("({} as f64)", s)
    } else {
        s
    }
}

fn emit_bit_poly_call<H: RsExprEmitter>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    indent: &str,
    out: &mut Vec<String>,
) -> Option<String> {
    match name {
        "bit_and" | "bit_or" | "bit_xor" | "bit_shl" | "bit_shr" if args.len() >= 2 => Some(format!(
            "sc_{}(({}) as i64, ({}) as i64)",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "call_depth" | "call_ctx" => Some(format!("sc_{}()", name)),
        "call_set_stride" | "call_set_mode" | "call_mask" | "call_bit_hash"
        | "bit_not" | "bit_popcnt" | "bit_clz" | "bit_ctz"
        | "bit_rev" | "bit_bswap" | "bit_gray_enc" | "bit_gray_dec"
        | "bit_zigzag_enc" | "bit_zigzag_dec"
        | "bit_morton2_dec_x" | "bit_morton2_dec_y" | "bit_switch_idx"
        | "poly_tri_dec_a" | "poly_tri_dec_b"
        | "poly_sq_dec_a" | "poly_sq_dec_b"
        | "poly_cheb_dec_a" | "poly_cheb_dec_b"
        | "poly_hex_dec_q" | "poly_hex_dec_r"
        | "poly_dia_dec_x" | "poly_dia_dec_y"
        | "poly4_cheb_enc16" | "poly4_cheb_dec16"
        | "poly4_snake_enc16" | "poly4_snake_dec16"
        | "poly4_split_a16" | "poly4_split_b16"
        | "poly4_conflict_mask16"
        | "poly2_cheb_enc32" | "poly2_cheb_dec32"
        | "poly8_snake_enc8" | "poly8_snake_dec8"
        | "altbt_swar_flip_bit" | "altbt_btb64_subtree" | "altbt_btb64_propagate"
        | "altbt_swar_gray_enc" | "altbt_swar_gray_dec" | "altbt_bal32_not" if !args.is_empty() => {
            Some(format!("sc_{}(({}) as i64)", name, host.emit_expr_str(&args[0], indent, out)))
        }
        "call_shl" | "call_shr" | "call_ror" | "call_slice" | "call_switch_key"
        | "bit_rol" | "bit_ror" | "bit_pdep" | "bit_pext"
        | "bit_morton2_enc" | "bit_morton3_dec"
        | "swar_unpack4" | "swar_add4" | "swar_sub4" | "swar_avg4"
        | "swar_shl4" | "swar_shr4"
        | "poly_num" | "poly_shell" | "poly_dec_a" | "poly_dec_b"
        | "poly_tri_enc" | "poly_sq_enc" | "poly_cheb_enc"
        | "poly_hex_enc" | "poly_dia_enc"
        | "poly_tet_dec" | "poly_pyr_dec" | "poly_cube_dec" | "poly_call_enc"
        | "poly4_fuse16"
        | "altbt_radix" | "altbt_len" | "altbt_str" | "altbt_pack" | "altbt_unpack"
        | "altbt_swar_add" | "altbt_swar_sub" | "altbt_swar_xor"
        | "altbt_swar_rot_trit" | "altbt_swar_swap"
        | "altbt_swar_bits_pext" | "altbt_swar_trits_eq"
        | "altbt_bij_parent" | "altbt_bij_dual_step" | "altbt_call_step"
        | "altbt_swar_gt_mask" | "altbt_swar_min" | "altbt_swar_max"
        | "altbt_gray_enc" | "altbt_gray_dec"
        | "altbt_morton23_dec" | "altbt_bij_depth"
        | "altbt_bal32_pack" | "altbt_bal32_and" | "altbt_bal32_or"
        | "altbt_bal32_mul" | "altbt_bal32_dot" | "altbt_bal32_add_sum" | "altbt_bal32_add_carry" if args.len() >= 2 => {
            Some(format!(
                "sc_{}(({}) as i64, ({}) as i64)",
                name,
                host.emit_expr_str(&args[0], indent, out),
                host.emit_expr_str(&args[1], indent, out)
            ))
        }
        "call_pack_frame" | "bit_blend" | "bit_field_get"
        | "bit_morton3_enc" | "swar_rgba_lerp"
        | "poly_enc" | "poly_tet_enc" | "poly_pyr_enc" | "poly_cube_enc"
        | "poly_proc_f01"
        | "altbt_digit" | "altbt_bij_child" | "altbt_morton23_enc" if args.len() >= 3 => {
            Some(format!(
                "sc_{}(({}) as i64, ({}) as i64, ({}) as i64)",
                name,
                host.emit_expr_str(&args[0], indent, out),
                host.emit_expr_str(&args[1], indent, out),
                host.emit_expr_str(&args[2], indent, out)
            ))
        }
        "bit_field_set" | "swar_pack4" if args.len() >= 4 => Some(format!(
            "sc_{}(({}) as i64, ({}) as i64, ({}) as i64, ({}) as i64)",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out),
            host.emit_expr_str(&args[3], indent, out)
        )),
        "bit_bayer4" if args.len() >= 2 => Some(format!(
            "sc_bit_bayer4(({}) as i64, ({}) as i64)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "bit_hash_f01" if args.len() >= 3 => Some(format!(
            "sc_bit_hash_f01(({}) as i64, ({}) as i64, ({}) as i64)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out)
        )),
        "bit_pack_sdf64" if args.len() >= 5 => Some(format!(
            "sc_bit_pack_sdf64(({}) as i64, ({}) as i64, {}, {}, {})",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out),
            as_f(host, &args[3], indent, out),
            as_f(host, &args[4], indent, out)
        )),
        "bit_unpack_sdf_pos" if args.len() >= 3 => Some(format!(
            "sc_bit_unpack_sdf_pos(({}) as i64, {}, {})",
            host.emit_expr_str(&args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        _ => None,
    }
}

fn emit_math_vec_call<H: RsExprEmitter>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    indent: &str,
    out: &mut Vec<String>,
) -> Option<String> {
    match name {
        "print" => {
            let fmt_parts = vec!["{}"; args.len()].join(" ");
            let a_s: Vec<String> = args.iter().map(|a| host.emit_expr_str(a, indent, out)).collect();
            Some(if a_s.is_empty() {
                "println!()".into()
            } else {
                format!("println!(\"{}\", {})", fmt_parts, a_s.join(", "))
            })
        }
        "len" if !args.is_empty() => Some(format!("{}.len()", host.emit_expr_str(&args[0], indent, out))),
        "int" if !args.is_empty() => Some(format!("({} as i64)", host.emit_expr_str(&args[0], indent, out))),
        "float" if !args.is_empty() => Some(as_f(host, &args[0], indent, out)),
        "str" if !args.is_empty() => Some(format!("format!(\"{{}}\", {})", host.emit_expr_str(&args[0], indent, out))),
        "clock_ms" => Some("sc_clock_ms()".into()),
        "vec2" if !args.is_empty() => {
            let x = as_f(host, &args[0], indent, out);
            Some(if args.len() >= 2 {
                format!("ScVec2::new({}, {})", x, as_f(host, &args[1], indent, out))
            } else {
                format!("ScVec2::splat({})", x)
            })
        }
        "vec3" if !args.is_empty() => {
            if args.len() == 2 && host.expr_type_of(&args[0]) == "vec2" {
                let p = host.emit_expr_str(&args[0], indent, out);
                let z = as_f(host, &args[1], indent, out);
                return Some(format!("{{ let __p = {}; ScVec3::new(__p.0[0], __p.0[1], {}) }}", p, z));
            }
            let x = as_f(host, &args[0], indent, out);
            Some(if args.len() >= 3 {
                format!("ScVec3::new({}, {}, {})", x, as_f(host, &args[1], indent, out), as_f(host, &args[2], indent, out))
            } else {
                format!("ScVec3::splat({})", x)
            })
        }
        "vec" | "vec4" | "quat" if !args.is_empty() => {
            if args.len() == 2 && host.expr_type_of(&args[0]) == "vec3" {
                let w = host.emit_expr_str(&args[0], indent, out);
                let a = as_f(host, &args[1], indent, out);
                return Some(format!("{{ let __w = {}; ScVec4::new(__w.0[0], __w.0[1], __w.0[2], {}) }}", w, a));
            }
            if args.len() >= 4 {
                return Some(format!(
                    "ScVec4::new({}, {}, {}, {})",
                    as_f(host, &args[0], indent, out),
                    as_f(host, &args[1], indent, out),
                    as_f(host, &args[2], indent, out),
                    as_f(host, &args[3], indent, out)
                ));
            }
            let x = as_f(host, &args[0], indent, out);
            Some(format!("ScVec4::splat({})", x))
        }
        "rgba" if args.len() >= 3 => {
            let a = if args.len() >= 4 { as_f(host, &args[3], indent, out) } else { "1.0".into() };
            Some(format!(
                "ScVec4::new({}, {}, {}, {})",
                as_f(host, &args[0], indent, out),
                as_f(host, &args[1], indent, out),
                as_f(host, &args[2], indent, out),
                a
            ))
        }
        "img" if args.len() >= 2 => Some(format!(
            "ScImg::new(({}) as usize, ({}) as usize)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "pack_q16" if args.len() >= 4 => Some(format!(
            "sc_pack_q16({}, {}, {}, {})",
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out),
            as_f(host, &args[3], indent, out)
        )),
        "unpack_q16_x" | "unpack_q16_y" if args.len() >= 3 => Some(format!(
            "sc_{}(({}) as i64, {}, {})",
            name,
            host.emit_expr_str(&args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        "pack_q10" if args.len() >= 3 => Some(format!(
            "sc_pack_q10({}, {}, {})",
            host.emit_expr_str(&args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        "unpack_q10" if args.len() >= 3 => Some(format!(
            "sc_unpack_q10(({}) as i64, {}, {})",
            host.emit_expr_str(&args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        "oct_encode" | "oct_decode" if !args.is_empty() => {
            Some(format!("sc_{}({})", name, host.emit_expr_str(&args[0], indent, out)))
        }
        "hash1" if !args.is_empty() => Some(format!("sc_hash1({})", as_f(host, &args[0], indent, out))),
        "noise2" | "noise3" if !args.is_empty() => {
            Some(format!("sc_{}({})", name, host.emit_expr_str(&args[0], indent, out)))
        }
        "fbm2" | "fbm3" if args.len() >= 2 => Some(format!(
            "sc_{}({}, ({}) as i64)",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "list_sum" if !args.is_empty() => Some(format!("sc_list_sum({})", host.emit_var_ref_borrow(&args[0], indent, out))),
        "list_dot" if args.len() >= 2 => {
            let sa = host.emit_var_ref_borrow(&args[0], indent, out);
            let sb = host.emit_var_ref_borrow(&args[1], indent, out);
            Some(format!("sc_list_dot({}, {})", sa, sb))
        }
        "typeof" if !args.is_empty() => Some(format!("{:?}.to_string()", host.expr_type_of(&args[0]))),
        "sizeof" if !args.is_empty() => {
            if let Expr::VarRef { name: vn, .. } = &args[0] {
                if let Some(sz) = host.var_size_of(vn) {
                    return Some(format!("{}_i64", sz));
                }
            }
            let t = host.expr_type_of(&args[0]);
            Some(format!("{}_i64", default_type_size(&t, None, None)))
        }
        "stack_of" if !args.is_empty() => {
            let sn = if let Expr::VarRef { name: vn, .. } = &args[0] {
                host.var_stack_of(vn).unwrap_or("@mem")
            } else {
                "@mem"
            };
            Some(format!("{:?}.to_string()", sn))
        }
        "reflect_stack_info" | "reflect_stack_live" | "reflect_stack_reclaimed"
        | "reflect_stack_cap" | "reflect_gc_sweep" | "reflect_gc_efficiency"
        | "reflect_fn_sig" if !args.is_empty() => {
            Some(format!("sc_{}(&({}))", name, host.emit_expr_str(&args[0], indent, out)))
        }
        "reflect_fields_count" => Some("sc_reflect_fields_count()".into()),
        "abs" | "floor" | "ceil" | "fract" | "sign" | "sqrt" | "rsqrt" | "saturate"
        | "sin" | "cos" | "tan" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh"
        | "atanh" | "exp" | "log" | "normalize" if !args.is_empty() => {
            let m = if name == "normalize" { "norm" } else { name };
            Some(format!("({}).sc_{}()", as_f(host, &args[0], indent, out), m))
        }
        "asin" | "acos" if !args.is_empty() => {
            Some(format!("({}).clamp(-1.0, 1.0).{}()", as_f(host, &args[0], indent, out), name))
        }
        "atan2" if args.len() >= 2 => Some(format!(
            "({}).atan2({})",
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out)
        )),
        "min" | "max" | "pow" | "modf" if args.len() >= 2 => {
            let t1 = host.expr_type_of(&args[1]);
            let a0 = as_f(host, &args[0], indent, out);
            let a1 = as_f(host, &args[1], indent, out);
            Some(if t1 == "f64" || t1 == "i64" {
                let t0 = host.expr_type_of(&args[0]);
                if t0 == "f64" || t0 == "i64" {
                    format!("({}).sc_{}({})", a0, name, a1)
                } else {
                    format!("({}).sc_{}_s({})", a0, name, a1)
                }
            } else {
                format!("({}).sc_{}({})", a0, name, a1)
            })
        }
        "fma" if args.len() >= 3 => Some(format!(
            "({}).sc_fma({}, {})",
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        "clamp" if args.len() >= 3 => {
            let a = as_f(host, &args[0], indent, out);
            let lo = as_f(host, &args[1], indent, out);
            let hi = as_f(host, &args[2], indent, out);
            let t1 = host.expr_type_of(&args[1]);
            Some(if t1 == "f64" || t1 == "i64" {
                format!("({}).sc_clamp_s({}, {})", a, lo, hi)
            } else {
                format!("({}).sc_clamp_v({}, {})", a, lo, hi)
            })
        }
        "mix" if args.len() >= 3 => {
            let a = as_f(host, &args[0], indent, out);
            let b = as_f(host, &args[1], indent, out);
            let t = as_f(host, &args[2], indent, out);
            let tt = host.expr_type_of(&args[2]);
            Some(if tt == "f64" || tt == "i64" {
                format!("({}).sc_mix_s({}, {})", a, b, t)
            } else {
                format!("({}).sc_mix_v({}, {})", a, b, t)
            })
        }
        "step" if args.len() >= 2 => Some(format!(
            "sc_step({}, {})",
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out)
        )),
        "smoothstep" if args.len() >= 3 => Some(format!(
            "sc_smoothstep({}, {}, {})",
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        "select" if args.len() >= 3 => {
            let c = host.emit_expr_str(&args[0], indent, out);
            let t1 = host.expr_type_of(&args[1]);
            let t2 = host.expr_type_of(&args[2]);
            let mut a = host.emit_expr_str(&args[1], indent, out);
            let mut b = host.emit_expr_str(&args[2], indent, out);
            if t1 == "i64" && t2 == "f64" {
                a = format!("({} as f64)", a);
            } else if t2 == "i64" && t1 == "f64" {
                b = format!("({} as f64)", b);
            }
            Some(format!("(if ({}) {{ {} }} else {{ {} }})", c, a, b))
        }
        "dot" if args.len() >= 2 => Some(format!(
            "({}).sc_dot({})",
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out)
        )),
        "length" if !args.is_empty() => Some(format!("({}).sc_len()", as_f(host, &args[0], indent, out))),
        "distance" if args.len() >= 2 => Some(format!(
            "({}).sc_dist({})",
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out)
        )),
        "cross" | "reflect" if args.len() >= 2 => Some(format!(
            "sc_{}({}, {})",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "refract" if args.len() >= 3 => Some(format!(
            "sc_refract({}, {}, {})",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        "quat_axis_angle" if args.len() >= 2 => Some(format!(
            "sc_quat_axis_angle({}, {})",
            host.emit_expr_str(&args[0], indent, out),
            as_f(host, &args[1], indent, out)
        )),
        "quat_mul" | "quat_rotate" if args.len() >= 2 => Some(format!(
            "sc_{}({}, {})",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "quat_slerp" if args.len() >= 3 => Some(format!(
            "sc_quat_slerp({}, {}, {})",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        "mat4_identity" => Some("sc_mat4_identity()".into()),
        "mat4_mul" if args.len() >= 2 => Some(format!(
            "sc_mat4_mul(&{}, &{})",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "mat4_mul_vec" if args.len() >= 2 => Some(format!(
            "sc_mat4_mul_vec(&{}, {})",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "mat4_perspective" if args.len() >= 4 => Some(format!(
            "sc_mat4_perspective({}, {}, {}, {})",
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out),
            as_f(host, &args[3], indent, out)
        )),
        "mat4_lookat" if args.len() >= 3 => Some(format!(
            "sc_mat4_lookat({}, {}, {})",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out)
        )),
        "mat4_rotate_x" | "mat4_rotate_y" if !args.is_empty() => {
            Some(format!("sc_{}({})", name, as_f(host, &args[0], indent, out)))
        }
        "mat4_translate" | "mat4_scale" if args.len() >= 3 => Some(format!(
            "sc_{}({}, {}, {})",
            name,
            as_f(host, &args[0], indent, out),
            as_f(host, &args[1], indent, out),
            as_f(host, &args[2], indent, out)
        )),
        _ => None,
    }
}

fn emit_sys_win_game_call<H: RsExprEmitter>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    indent: &str,
    out: &mut Vec<String>,
) -> Option<String> {
    match name {
        "sha256_str" | "sha256_file" | "compress_lz" | "decompress_lz"
        | "sae_file_validate" | "sae_file_info" | "sae_safe_read_text"
        | "sae_safe_write_text" | "sae_sdat_write" | "sae_sdat_read"
        | "sae_svg_check" | "sql_exec" | "sql_query" | "sae_pack"
        | "sae_inspect" | "sae_verify" | "sae_extract_icon" | "sae_pack_bundle"
        | "sae_media_list" | "sae_lib_dir" | "sae_install_pkg" | "sae_uninstall_pkg"
        | "sae_lib_scan" | "sae_json_validate" | "sae_json_get" | "sae_zip_list"
        | "sae_zip_read" | "sae_zip_pack" | "sae_pack_sai" | "sae_verify_sai"
        | "sae_inspect_sai" | "sae_install_sai" | "sae_base_exs_dir"
        | "sae_install_runner_system" | "sae_exec_sandboxed"
        | "sae_exec_capture_sandboxed" | "sae_env" | "sae_profile" | "sae_ai_cmd" => {
            let mut call_args = Vec::with_capacity(args.len());
            for a in args {
                let at = host.expr_type_of(a);
                let es = host.emit_expr_str(a, indent, out);
                if at == "str" {
                    call_args.push(format!("(&({})).as_str()", es));
                } else {
                    call_args.push(format!("({}) as i64", es));
                }
            }
            Some(format!("sc_{}({})", name, call_args.join(", ")))
        }
        "sc_top_eval" | "sc_top_batch" | "sc_neural_note"
        | "sc_graph_solve" | "sc_graph_assess" | "sc_sat_solve"
        | "sc_color3_solve" | "sc_sat_via_color3" | "sc_hyp_eval" if !args.is_empty() => {
            let es = host.emit_expr_str(&args[0], indent, out);
            Some(format!("{}(&({}).as_str())", name, es))
        }
        "sc_dynaveo" | "sc_dynaveo_get" | "sc_graph_get" | "sc_sat_solve_opt"
        | "sc_sat_verify" | "sc_sat_get" | "sc_color3_solve_opt" | "sc_color3_verify"
        | "sc_color3_get" | "sc_sat_via_color3_get" | "sc_hyp_get" if args.len() >= 2 => {
            let a0 = host.emit_expr_str(&args[0], indent, out);
            let a1 = host.emit_expr_str(&args[1], indent, out);
            Some(format!("{}(&({}).as_str(), &({}).as_str())", name, a0, a1))
        }
        "win_attach_console" => Some("win_attach_console()".into()),
        "win_set_canvas_mode" if !args.is_empty() => {
            Some(format!("win_set_canvas_mode(({}) as i64)", host.emit_expr_str(&args[0], indent, out)))
        }
        "win_open_sae_dlg" | "win_set_icon_bmp" if args.len() >= 2 => Some(format!(
            "{}(({}) as i64, (&({})).as_str())",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "args_len" | "pid" | "exe_dir" | "temp_dir" => Some(format!("sc_{}()", name)),
        "arg_at" | "exit_code" | "str_from_byte" if !args.is_empty() => {
            Some(format!("sc_{}(({}) as i64)", name, host.emit_expr_str(&args[0], indent, out)))
        }
        "win_poll_event" | "win_ev_x" | "win_ev_y"
        | "win_width" | "win_height" | "win_first_vis_line" | "win_get_editor"
        | "win_combo_get_ex" | "win_combo_get_fmt" | "win_begin_paint" | "win_end_paint"
        | "win_invalidate" | "win_hl_begin" | "win_hl_end" | "win_save_dlg" | "win_destroy" if !args.is_empty() => {
            Some(format!("{}(({}) as i64)", name, host.emit_expr_str(&args[0], indent, out)))
        }
        "read_file" | "file_exists" | "remove_file" | "list_dir" | "path_dir" | "path_name"
        | "str_len" | "str_trim" | "str_to_int" | "str_to_float" | "str_escape_json" | "str_quote" if !args.is_empty() => {
            Some(format!("sc_{}((&({})).as_str())", name, host.emit_expr_str(&args[0], indent, out)))
        }
        "write_file" | "exec_cmd" | "exec_capture" | "str_starts_with" | "str_ends_with"
        | "str_contains" | "str_split_count" if args.len() >= 2 => Some(format!(
            "sc_{}((&({})).as_str(), (&({})).as_str())",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "str_byte" if args.len() >= 2 => Some(format!(
            "sc_str_byte((&({})).as_str(), ({}) as i64)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "str_slice" if args.len() >= 3 => Some(format!(
            "sc_str_slice((&({})).as_str(), ({}) as i64, ({}) as i64)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out)
        )),
        "str_find" if args.len() >= 3 => Some(format!(
            "sc_str_find((&({})).as_str(), (&({})).as_str(), ({}) as i64)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out)
        )),
        "str_replace" if args.len() >= 3 => Some(format!(
            "sc_str_replace((&({})).as_str(), (&({})).as_str(), (&({})).as_str())",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out)
        )),
        "str_split_at" if args.len() >= 3 => Some(format!(
            "sc_str_split_at((&({})).as_str(), (&({})).as_str(), ({}) as i64)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out)
        )),
        "win_create" | "game_create" if args.len() >= 4 => Some(format!(
            "{}((&({})).as_str(), ({}) as i64, ({}) as i64, {})",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out),
            host.emit_expr_str(&args[3], indent, out)
        )),
        "win_set_editor" | "win_set_output" | "win_set_codegen" | "win_set_title"
        | "win_combo_add_ex" | "win_copy_clip" | "win_open_dlg" if args.len() >= 2 => Some(format!(
            "{}(({}) as i64, (&({})).as_str())",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "win_set_tab" | "win_combo_sel_ex" | "game_joy_axis" if args.len() >= 2 => Some(format!(
            "{}(({}) as i64, ({}) as i64)",
            name,
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "win_layout" if args.len() >= 4 => Some(format!(
            "win_layout(({}) as i64, ({}) as i64, ({}) as i64, ({}) as i64)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out),
            host.emit_expr_str(&args[2], indent, out),
            host.emit_expr_str(&args[3], indent, out)
        )),
        "win_fill_rect" if args.len() >= 11 => {
            let s: Vec<String> = args.iter().take(11).map(|a| format!("({}) as i64", host.emit_expr_str(a, indent, out))).collect();
            Some(format!("win_fill_rect({})", s.join(", ")))
        }
        "win_draw_text" if args.len() >= 11 => {
            let id = host.emit_expr_str(&args[0], indent, out);
            let txt = host.emit_expr_str(&args[1], indent, out);
            let rest: Vec<String> = args[2..11].iter().map(|a| format!("({}) as i64", host.emit_expr_str(a, indent, out))).collect();
            Some(format!("win_draw_text(({}) as i64, (&({})).as_str(), {})", id, txt, rest.join(", ")))
        }
        "win_draw_bmp" if args.len() >= 6 => {
            let id = host.emit_expr_str(&args[0], indent, out);
            let path = host.emit_expr_str(&args[1], indent, out);
            let rest: Vec<String> = args[2..6].iter().map(|a| format!("({}) as i64", host.emit_expr_str(a, indent, out))).collect();
            Some(format!("win_draw_bmp(({}) as i64, (&({})).as_str(), {})", id, path, rest.join(", ")))
        }
        "win_hl_span" if args.len() >= 7 => {
            let mut s: Vec<String> = args[0..6].iter().map(|a| format!("({}) as i64", host.emit_expr_str(a, indent, out))).collect();
            s.push(host.emit_expr_str(&args[6], indent, out));
            Some(format!("win_hl_span({})", s.join(", ")))
        }
        "game_poll" | "game_key_down" | "game_key_pressed"
        | "game_mouse_click_x" | "game_mouse_click_y"
        | "game_mouse_x" | "game_mouse_y"
        | "game_mouse_buttons" | "game_mouse_wheel"
        | "game_joy_connected" | "game_joy_buttons"
        | "game_text_input" | "game_win_width" | "game_win_height"
        | "game_hud_begin" | "game_hud_end" | "game_gpu_info"
        | "game_sleep_ms" | "game_destroy" if !args.is_empty() => {
            Some(format!("{}(({}) as i64)", name, host.emit_expr_str(&args[0], indent, out)))
        }
        "game_clipboard_get" => Some("game_clipboard_get()".into()),
        "game_clipboard_set" if !args.is_empty() => {
            Some(format!("game_clipboard_set((&({})).as_str())", host.emit_expr_str(&args[0], indent, out)))
        }
        "game_stop_audio" => Some("game_stop_audio()".into()),
        "game_play_wav" if args.len() >= 2 => Some(format!(
            "game_play_wav((&({})).as_str(), ({}) as i64)",
            host.emit_expr_str(&args[0], indent, out),
            host.emit_expr_str(&args[1], indent, out)
        )),
        "game_hud_rect" if args.len() >= 9 => {
            let s: Vec<String> = args.iter().take(9).map(|a| format!("({}) as i64", host.emit_expr_str(a, indent, out))).collect();
            Some(format!("game_hud_rect({})", s.join(", ")))
        }
        "game_hud_line" if args.len() >= 9 => {
            let s: Vec<String> = args.iter().take(9).map(|a| format!("({}) as i64", host.emit_expr_str(a, indent, out))).collect();
            Some(format!("game_hud_line({})", s.join(", ")))
        }
        "game_hud_circle" if args.len() >= 8 => {
            let s: Vec<String> = args.iter().take(8).map(|a| format!("({}) as i64", host.emit_expr_str(a, indent, out))).collect();
            Some(format!("game_hud_circle({})", s.join(", ")))
        }
        "game_hud_text" if args.len() >= 8 => {
            let id = host.emit_expr_str(&args[0], indent, out);
            let txt = host.emit_expr_str(&args[1], indent, out);
            let rest: Vec<String> = args[2..8].iter().map(|a| format!("({}) as i64", host.emit_expr_str(a, indent, out))).collect();
            Some(format!("game_hud_text(({}) as i64, (&({})).as_str(), {})", id, txt, rest.join(", ")))
        }
        "game_present" if args.len() >= 7 => {
            let win_e = host.emit_expr_str(&args[0], indent, out);
            let fb_ref = host.emit_var_ref_borrow(&args[1], indent, out);
            let bloom_e = as_f(host, &args[2], indent, out);
            let shim_e = as_f(host, &args[3], indent, out);
            let sx_e = as_f(host, &args[4], indent, out);
            let sy_e = as_f(host, &args[5], indent, out);
            let boost_e = host.emit_expr_str(&args[6], indent, out);
            Some(format!(
                "game_present(({}) as i64, {}, {}, {}, {}, {}, {})",
                win_e, fb_ref, bloom_e, shim_e, sx_e, sy_e, boost_e
            ))
        }
        _ => None,
    }
}

pub fn emit_builtin_call_expr<H: RsExprEmitter>(
    host: &mut H,
    name: &str,
    args: &[Expr],
    indent: &str,
    out: &mut Vec<String>,
) -> Option<String> {
    emit_bit_poly_call(host, name, args, indent, out)
        .or_else(|| emit_math_vec_call(host, name, args, indent, out))
        .or_else(|| emit_sys_win_game_call(host, name, args, indent, out))
}
