//! Frame Memory/Cache Simulator & Static Safety Checker for stackC Verifier.
//!
//! Separated from `verifier` via `VerifierHost` (`cycles = 0`, `fan_out = 3`).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::telemetry::{CacheSlotInfo, DagEdge, MemSlotInfo, ParGraphInfo};
use crate::tokens::{align_up, default_type_size, infer_preset_type, is_tmp_var};

pub(crate) trait VerifierHost {
    #[allow(clippy::too_many_arguments)]
    fn err(
        &mut self,
        code: &str,
        ln: usize,
        sym: &str,
        msg: String,
        need: Option<usize>,
        cap: Option<usize>,
        fix: Option<String>,
    );
    fn warn(&mut self, code: &str, ln: usize, sym: &str, msg: String, fix: Option<String>);
    fn is_offline_sandbox(&self) -> bool;
    fn is_builtin(&self, name: &str) -> bool;
    fn has_declared_stack(&self, name: &str) -> bool;
    fn resolve_fn_sig(&self, fn_name_ctx: &str, callee: &str) -> Option<(String, String)>;
    fn get_user_fn(&self, name: &str) -> Option<FnDecl>;
    fn has_comp_module(&self, name: &str) -> bool;
    fn get_comp_resolved_fn_ret(&self, full: &str) -> Option<String>;
    fn gc_stacks(&self) -> &HashSet<String>;
    fn inc_pipe_hit(&mut self);
    fn inc_pipe_miss(&mut self);
    fn inc_simd_op(&mut self);
    fn inc_fma_op(&mut self);
    fn inc_warp_divergence(&mut self);
    fn add_par_lanes(&mut self, lanes: usize);
    fn push_par_graph(&mut self, info: ParGraphInfo);
    fn add_gc_reclaim(&mut self, freed: usize);
}

pub(crate) fn is_list_method(m: &str) -> bool {
    matches!(m, "push" | "pop" | "extend" | "len" | "cap" | "clear")
}

pub(crate) fn is_mat_method(m: &str) -> bool {
    matches!(m, "rows" | "cols" | "len")
}

pub(crate) fn is_img_method(m: &str) -> bool {
    matches!(m, "width" | "height" | "set" | "get" | "clear_img" | "save_bmp" | "save_ppm")
}

pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[derive(Debug, Clone)]
pub(crate) struct VarSlot {
    pub(crate) name: String,
    pub(crate) ptype: String,
    pub(crate) mem_bytes: usize,
    pub(crate) cache_bytes: usize,
    pub(crate) in_cache: bool,
    pub(crate) cache_slot: Option<usize>,
    pub(crate) capacity: Option<usize>,
    #[allow(dead_code)]
    pub(crate) cap2: Option<usize>,
    pub(crate) region_depth: usize,
    pub(crate) stack_name: Option<String>,
    pub(crate) is_tmp: bool,
    pub(crate) is_param: bool,
    pub(crate) moved: bool,
    pub(crate) line: usize,
}

pub(crate) struct FrameSimulator {
    pub(crate) fn_name: String,
    pub(crate) is_gpu_fn: bool,
    pub(crate) live_shared: usize,
    pub(crate) peak_shared: usize,
    pub(crate) shared_cap: usize,
    pub(crate) vars: HashMap<String, VarSlot>,
    pub(crate) var_order: Vec<String>,
    pub(crate) live_mem: usize,
    pub(crate) peak_mem: usize,
    pub(crate) live_cache: usize,
    pub(crate) peak_cache: usize,
    pub(crate) region_depth: usize,
    pub(crate) callees: Vec<String>,
    pub(crate) active_spawns: HashMap<String, ParTaskCall>,
    pub(crate) next_cache_slot: usize,
    pub(crate) peak_mem_slots: Vec<MemSlotInfo>,
    pub(crate) peak_cache_slots: Vec<CacheSlotInfo>,
    pub(crate) active_stack: Option<String>,
    pub(crate) cur_stack_usage: HashMap<String, (usize, usize)>,
    pub(crate) peak_stack_usage: HashMap<String, (usize, usize)>,
    pub(crate) global_bit_pack: bool,
    pub(crate) bit_pack_stacks: HashSet<String>,
    pub(crate) var_stack_saved_b: usize,
}

fn infer_builtin_call_ret_type(name: &str, arg_types: &[String]) -> String {
    match name {
        "vec" | "vec4" | "mat4_mul_vec" => "vec4".into(),
        "vec2" | "oct_encode" => "vec2".into(),
        "vec3" | "cross" | "unpack_q10" | "oct_decode" | "bit_unpack_sdf_pos" => "vec3".into(),
        "quat" | "quat_axis_angle" | "quat_mul" | "quat_slerp" => "quat".into(),
        "rgba" => "rgba".into(),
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
        | "sae_zip_pack" | "sae_pack_sai" | "sc_sat_verify" | "sc_color3_verify"
        | "game_mouse_click_x" | "game_mouse_click_y"
        | "game_mouse_x" | "game_mouse_y"
        | "game_mouse_buttons" | "game_mouse_wheel"
        | "game_joy_buttons"
        | "game_win_width" | "game_win_height" => "i64".into(),
        "bit_bayer4" | "bit_hash_f01" | "poly_proc_f01" | "game_joy_axis" => "f64".into(),
        "str" | "arg_at" | "read_file" | "list_dir" | "path_dir" | "path_name"
        | "exe_dir" | "temp_dir" | "exec_capture" | "str_slice" | "str_replace"
        | "str_trim" | "str_from_byte" | "str_split_at" | "str_escape_json"
        | "str_quote" | "win_get_editor" | "win_open_dlg" | "win_save_dlg"
        | "game_gpu_info" | "game_clipboard_get" | "game_text_input"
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
        | "sc_hyp_eval" | "sc_hyp_get"
        | "altbt_str"
        | "sae_env" | "sae_profile" | "sae_ai_cmd" | "win_open_sae_dlg" => "str".into(),
        "file_exists" | "str_starts_with" | "str_ends_with" | "str_contains"
        | "game_key_down" | "game_key_pressed" | "game_joy_connected" | "sae_verify" | "sae_verify_sai" => "bool".into(),
        "win_set_editor" | "win_set_output" | "win_set_codegen" | "win_set_title"
        | "win_set_tab" | "win_layout" | "win_combo_add_ex" | "win_combo_sel_ex"
        | "win_begin_paint" | "win_end_paint" | "win_invalidate" | "win_fill_rect"
        | "win_draw_text" | "win_hl_begin" | "win_hl_span" | "win_hl_end"
        | "win_copy_clip" | "win_destroy" | "win_set_canvas_mode" | "win_attach_console"
        | "game_hud_begin" | "game_hud_rect" | "game_hud_line" | "game_hud_circle" | "game_hud_text" | "game_hud_end"
        | "game_sleep_ms" | "game_destroy" | "game_stop_audio" | "game_clipboard_set" => "void".into(),
        "normalize" | "reflect" | "refract" | "mix" | "clamp" | "saturate" | "fma"
        | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" => {
            let candidate = arg_types.first().map(|s| s.as_str()).unwrap_or("f64");
            if matches!(candidate, "vec2" | "vec3" | "vec4" | "quat" | "rgba") {
                candidate.to_string()
            } else if name == "refract" {
                "vec3".into()
            } else {
                "f64".into()
            }
        }
        "select" => {
            let c1 = arg_types.get(1).map(|s| s.as_str()).unwrap_or("f64");
            let c2 = arg_types.get(2).map(|s| s.as_str()).unwrap_or(c1);
            if c1 == c2 || matches!(c1, "vec2" | "vec3" | "vec4" | "quat" | "rgba") {
                c1.to_string()
            } else {
                "f64".into()
            }
        }
        "quat_rotate" => "vec3".into(),
        _ => "f64".into(),
    }
}

impl FrameSimulator {
    pub(crate) fn configure_bit_pack(&mut self, global: bool, stacks: &HashSet<String>) {
        self.global_bit_pack = global;
        self.bit_pack_stacks = stacks.clone();
    }

    pub(crate) fn new(fn_decl: Option<&FnDecl>, fn_name: String) -> Self {
        let is_gpu_fn = fn_decl.and_then(|f| f.gpu_workgroup).is_some();
        let shared_cap = fn_decl.and_then(|f| f.shared_budget).unwrap_or(48 * 1024);
        let mut sim = Self {
            fn_name,
            is_gpu_fn,
            live_shared: 0,
            peak_shared: 0,
            shared_cap,
            vars: HashMap::new(),
            var_order: Vec::new(),
            live_mem: 0,
            peak_mem: 0,
            live_cache: 0,
            peak_cache: 0,
            region_depth: 0,
            callees: Vec::new(),
            active_spawns: HashMap::new(),
            next_cache_slot: 0,
            peak_mem_slots: Vec::new(),
            peak_cache_slots: Vec::new(),
            active_stack: None,
            cur_stack_usage: HashMap::new(),
            peak_stack_usage: HashMap::new(),
            global_bit_pack: false,
            bit_pack_stacks: HashSet::new(),
            var_stack_saved_b: 0,
        };

        if let Some(f) = fn_decl {
            for p in &f.params {
                let ptype = p
                    .type_name
                    .as_deref()
                    .or_else(|| infer_preset_type(&p.name))
                    .unwrap_or("f64")
                    .to_string();
                let cap = p.capacity.or(match ptype.as_str() {
                    "list" => Some(64),
                    "mat" => Some(8),
                    "img" => Some(64),
                    _ => None,
                });
                let cap2 = p.cap2.or(match ptype.as_str() {
                    "mat" => Some(8),
                    "img" => Some(64),
                    _ => None,
                });
                let mb = if p.mode == "val" { default_type_size(&ptype, cap, cap2) } else { 8 };
                sim.var_order.push(p.name.clone());
                sim.vars.insert(
                    p.name.clone(),
                    VarSlot {
                        name: p.name.clone(),
                        ptype,
                        mem_bytes: mb,
                        cache_bytes: 0,
                        in_cache: false,
                        cache_slot: None,
                        capacity: cap,
                        cap2,
                        region_depth: 0,
                        stack_name: None,
                        is_tmp: is_tmp_var(&p.name),
                        is_param: true,
                        moved: false,
                        line: p.line,
                    },
                );
                sim.live_mem += mb;
            }
            sim.update_peaks();
        }
        sim
    }

    fn update_peaks(&mut self) {
        if self.live_mem > self.peak_mem || self.peak_mem_slots.is_empty() {
            self.peak_mem = self.live_mem.max(self.peak_mem);
            self.peak_mem_slots.clear();
            self.peak_mem_slots.reserve(self.var_order.len());
            for k in &self.var_order {
                if let Some(s) = self.vars.get(k) {
                    self.peak_mem_slots.push(MemSlotInfo {
                        name: s.name.clone(),
                        ptype: s.ptype.clone(),
                        bytes: s.mem_bytes,
                        in_cache: s.in_cache,
                        region: s.region_depth,
                    });
                }
            }
        }
        if self.live_cache > self.peak_cache || self.peak_cache_slots.is_empty() {
            self.peak_cache = self.live_cache.max(self.peak_cache);
            self.peak_cache_slots.clear();
            for k in &self.var_order {
                if let Some(s) = self.vars.get(k) {
                    if s.in_cache && s.cache_bytes > 0 {
                        self.peak_cache_slots.push(CacheSlotInfo {
                            name: s.name.clone(),
                            ptype: s.ptype.clone(),
                            bytes: s.cache_bytes,
                            slot: s.cache_slot,
                        });
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_var(
        &mut self,
        name: &str,
        ptype: &str,
        cap: Option<usize>,
        cap2: Option<usize>,
        in_cache: bool,
        stack_name: Option<String>,
        line: usize,
    ) {
        let std_mb = default_type_size(ptype, cap, cap2);
        let use_bp = self.global_bit_pack
            || stack_name.as_deref().map(|s| self.bit_pack_stacks.contains(s)).unwrap_or(false);
        let mb = if use_bp && ptype == "bool" {
            self.var_stack_saved_b += std_mb.saturating_sub(1);
            1
        } else {
            std_mb
        };
        let cb = if in_cache { align_up(mb, 64) } else { 0 };
        let slot_num = if in_cache {
            let s = self.next_cache_slot;
            self.next_cache_slot += 1;
            Some(s)
        } else {
            None
        };
        if !self.vars.contains_key(name) {
            self.var_order.push(name.to_string());
        }
        self.vars.insert(
            name.to_string(),
            VarSlot {
                name: name.to_string(),
                ptype: ptype.to_string(),
                mem_bytes: mb,
                cache_bytes: cb,
                in_cache,
                cache_slot: slot_num,
                capacity: cap,
                cap2,
                region_depth: self.region_depth,
                stack_name: stack_name.clone(),
                is_tmp: is_tmp_var(name),
                is_param: false,
                moved: false,
                line,
            },
        );
        if let Some(sn) = stack_name {
            let cur = self.cur_stack_usage.entry(sn.clone()).or_insert((0, 0));
            cur.0 += mb;
            cur.1 += cb;
            let pk = self.peak_stack_usage.entry(sn).or_insert((0, 0));
            pk.0 = pk.0.max(cur.0);
            pk.1 = pk.1.max(cur.1);
        } else {
            self.live_mem += mb;
            self.live_cache += cb;
        }
        self.update_peaks();
    }

    fn free_var(&mut self, name: &str) {
        if let Some(vs) = self.vars.remove(name) {
            self.var_order.retain(|x| x != name);
            if let Some(ref sn) = vs.stack_name {
                if let Some(cur) = self.cur_stack_usage.get_mut(sn) {
                    cur.0 = cur.0.saturating_sub(vs.mem_bytes);
                    cur.1 = cur.1.saturating_sub(vs.cache_bytes);
                }
            } else {
                self.live_mem = self.live_mem.saturating_sub(vs.mem_bytes);
                self.live_cache = self.live_cache.saturating_sub(vs.cache_bytes);
            }
        }
    }

    fn root_var_name(expr: &Expr) -> Option<&str> {
        match expr {
            Expr::VarRef { name, .. } => Some(name.as_str()),
            Expr::Index { target, .. } | Expr::Slice { target, .. } => Self::root_var_name(target),
            _ => None,
        }
    }

    fn pin_target<H: VerifierHost>(&mut self, target: &Expr, slot: Option<usize>, line: usize, v: &mut H) {
        let Some(root) = Self::root_var_name(target).map(|s| s.to_string()) else {
            return;
        };
        if !self.vars.contains_key(&root) {
            v.err("E_UNDEF_VAR", line, &root, format!("Undefined variable '{}' in pin/prefetch", root), None, None, None);
            return;
        }
        let need_pin = self.vars.get(&root).map(|vs| !vs.in_cache).unwrap_or(false);
        if need_pin {
            let mem_bytes = self.vars[&root].mem_bytes;
            let mut cb = align_up(mem_bytes, 64);
            if let Expr::Slice { start, end, .. } = target {
                if let (Expr::Int { val: s, .. }, Expr::Int { val: e, .. }) = (start.as_ref(), end.as_ref()) {
                    let span = (*e - *s).max(1) as usize;
                    cb = align_up(span * 8, 64);
                }
            }
            let assigned_slot = slot.unwrap_or_else(|| {
                let s = self.next_cache_slot;
                self.next_cache_slot += 1;
                s
            });
            let stack_opt = if let Some(vs) = self.vars.get_mut(&root) {
                vs.in_cache = true;
                vs.cache_bytes = cb;
                vs.cache_slot = Some(assigned_slot);
                vs.stack_name.clone()
            } else {
                None
            };
            if let Some(sn) = stack_opt {
                let cur = self.cur_stack_usage.entry(sn.clone()).or_insert((0, 0));
                cur.1 += cb;
                let pk = self.peak_stack_usage.entry(sn).or_insert((0, 0));
                pk.1 = pk.1.max(cur.1);
            } else {
                self.live_cache += cb;
            }
            self.update_peaks();
        }
    }

    fn evict_target<H: VerifierHost>(&mut self, target: &Expr, line: usize, v: &mut H) {
        let Some(root) = Self::root_var_name(target).map(|s| s.to_string()) else {
            return;
        };
        let Some(vs) = self.vars.get_mut(&root) else {
            v.err("E_UNDEF_VAR", line, &root, format!("Undefined variable '{}' in evict", root), None, None, None);
            return;
        };
        if vs.in_cache {
            self.live_cache = self.live_cache.saturating_sub(vs.cache_bytes);
            vs.in_cache = false;
            vs.cache_bytes = 0;
            vs.cache_slot = None;
        }
    }

    fn infer_sim_call_expr_type<H: VerifierHost>(&mut self, name: &str, args: &[Expr], line: usize, v: &mut H) -> String {
        let mut arg_types = Vec::with_capacity(args.len());
        for a in args {
            arg_types.push(self.infer_expr_type(a, v));
        }
        if v.is_offline_sandbox() {
            if matches!(name, "exec_cmd" | "exec_capture" | "sae_exec_sandboxed" | "sae_exec_capture_sandboxed") {
                v.err(
                    "E_SANDBOX_EXEC",
                    line,
                    name,
                    format!("External process call '{}' is forbidden in @sandbox(offline) / .sae mode", name),
                    None,
                    None,
                    Some("remove_process_escape_in_offline_app".into()),
                );
            } else if name.starts_with("net_")
                || name.starts_with("http_")
                || name.starts_with("tcp_")
                || name.starts_with("udp_")
                || name.starts_with("socket_")
                || name.starts_with("dns_")
                || name.starts_with("ws_")
                || matches!(name, "fetch" | "curl")
            {
                v.err(
                    "E_SANDBOX_NET",
                    line,
                    name,
                    format!("Network call '{}' is forbidden in @sandbox(offline) / .sae mode", name),
                    None,
                    None,
                    Some("use_offline_local_assets".into()),
                );
            }
        }
        if v.is_builtin(name) {
            if name == "fma" {
                v.inc_fma_op();
            } else if matches!(
                name,
                "vec" | "vec2" | "vec3" | "vec4" | "quat" | "rgba" | "dot" | "cross" | "normalize"
                | "reflect" | "refract" | "mat4_mul_vec" | "quat_rotate" | "pack_q16" | "pack_q10"
                | "oct_encode" | "oct_decode" | "noise2" | "noise3" | "fbm2" | "fbm3"
                | "list_sum" | "list_dot"
            ) {
                v.inc_simd_op();
            }
            return infer_builtin_call_ret_type(name, &arg_types);
        }
        if let Some((k, rt)) = v.resolve_fn_sig(&self.fn_name, name) {
            self.callees.push(k);
            rt
        } else {
            v.err("E_UNKNOWN_FN", line, name, format!("Call to undefined function '{}'", name), None, None, None);
            "f64".into()
        }
    }

    fn infer_method_call_type<H: VerifierHost>(&mut self, target: &str, method: &str, args: &[Expr], line: usize, v: &mut H) -> String {
        for a in args {
            self.infer_expr_type(a, v);
        }
        if v.has_comp_module(target) {
            let full = format!("{}.{}", target, method);
            if let Some(rt) = v.get_comp_resolved_fn_ret(&full) {
                self.callees.push(full);
                return rt;
            }
            return "f64".into();
        }
        match self.vars.get(target).map(|vs| vs.ptype.clone()) {
            None => {
                v.err("E_UNDEF_VAR", line, target, format!("Undefined variable '{}'", target), None, None, None);
                "f64".into()
            }
            Some(ptype) if ptype == "list" => {
                if !is_list_method(method) {
                    v.err("E_UNKNOWN_METHOD", line, method, format!("Unknown list method '.{}'", method), None, None, None);
                }
                if matches!(method, "len" | "cap") { "i64".into() }
                else if method == "pop" { "f64".into() }
                else { "void".into() }
            }
            Some(ptype) if ptype == "mat" => {
                if !is_mat_method(method) {
                    v.err("E_UNKNOWN_METHOD", line, method, format!("Unknown mat method '.{}'", method), None, None, None);
                }
                "i64".into()
            }
            Some(ptype) if ptype == "img" => {
                if !is_img_method(method) {
                    v.err("E_UNKNOWN_METHOD", line, method, format!("Unknown img method '.{}'", method), None, None, None);
                }
                if matches!(method, "width" | "height") { "i64".into() }
                else if method == "get" { "rgba".into() }
                else { "void".into() }
            }
            _ => "f64".into(),
        }
    }

    fn infer_expr_type<H: VerifierHost>(&mut self, expr: &Expr, v: &mut H) -> String {
        match expr {
            Expr::Int { .. } => "i64".into(),
            Expr::Float { .. } => "f64".into(),
            Expr::Bool { .. } => "bool".into(),
            Expr::Str { val, line } => {
                if v.is_offline_sandbox() {
                    let low = val.to_ascii_lowercase();
                    if low.contains("http://") || low.contains("https://") || low.contains("ftp://")
                        || low.contains("ws://") || low.contains("wss://") || low.contains("file://")
                        || val.starts_with("\\\\")
                    {
                        v.err(
                            "E_SANDBOX_NET",
                            *line,
                            "str_literal",
                            "Network/UNC URI literal forbidden under @sandbox(offline) / .sae mode".into(),
                            None,
                            None,
                            Some("remove_network_url_use_local_asset".into()),
                        );
                    }
                }
                "str".into()
            }
            Expr::VarRef { name, line } => match self.vars.get(name) {
                None => {
                    v.err("E_UNDEF_VAR", *line, name, format!("Use of undefined variable '{}'", name), None, None, None);
                    "f64".into()
                }
                Some(vs) => {
                    if vs.moved {
                        v.err(
                            "E_USE_AFTER_MOVE",
                            *line,
                            name,
                            format!("Variable '{}' was moved to a parallel functio and cannot be used", name),
                            None,
                            None,
                            Some(format!("use_in_or_clone:{}", name)),
                        );
                    }
                    vs.ptype.clone()
                }
            },
            Expr::ListLit { elements, .. } => {
                for el in elements { self.infer_expr_type(el, v); }
                "list".into()
            }
            Expr::VecLit { elements, .. } => {
                for el in elements { self.infer_expr_type(el, v); }
                "vec4".into()
            }
            Expr::MatLit { rows, cols, fill, .. } => {
                self.infer_expr_type(rows, v);
                self.infer_expr_type(cols, v);
                if let Some(f) = fill { self.infer_expr_type(f, v); }
                "mat".into()
            }
            Expr::Pipe { target, line } => {
                if let Some(root) = Self::root_var_name(target).map(|s| s.to_string()) {
                    if let Some(vs) = self.vars.get(&root) {
                        if vs.in_cache {
                            v.inc_pipe_hit();
                        } else {
                            v.inc_pipe_miss();
                            v.warn(
                                "W_PIPE_MISS",
                                *line,
                                &root,
                                format!("pipe({}) reads unpinned @mem variable; pin into @cache for zero-stall streaming", root),
                                Some(format!("pin {} -> @cache;", root)),
                            );
                        }
                    }
                }
                self.infer_expr_type(target, v)
            }
            Expr::Index { target, index, index2, line } => {
                let _ = self.infer_expr_type(target, v);
                self.infer_expr_type(index, v);
                if let Some(i2) = index2 { self.infer_expr_type(i2, v); }
                if let Expr::VarRef { name, .. } = target.as_ref() {
                    if let Some(vs) = self.vars.get(name) {
                        if let (Some(cap), Expr::Int { val, .. }) = (vs.capacity, index.as_ref()) {
                            if *val < 0 || (*val as usize) >= cap {
                                v.err(
                                    "E_IDX_OOB",
                                    *line,
                                    name,
                                    format!("Constant index {} out of bounds for capacity {}", val, cap),
                                    Some((*val).max(0) as usize),
                                    Some(cap),
                                    Some(format!("clamp_index:0..{}", cap.saturating_sub(1))),
                                );
                            }
                        }
                    }
                }
                "f64".into()
            }
            Expr::Slice { target, start, end, .. } => {
                self.infer_expr_type(target, v);
                self.infer_expr_type(start, v);
                self.infer_expr_type(end, v);
                "list".into()
            }
            Expr::UnaryOp { operand, .. } => self.infer_expr_type(operand, v),
            Expr::BinOp { op, left, right, .. } => {
                let lt = self.infer_expr_type(left, v);
                let rt = self.infer_expr_type(right, v);
                if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||") {
                    "bool".into()
                } else if matches!(lt.as_str(), "vec2" | "vec3" | "vec4" | "quat" | "rgba") {
                    v.inc_simd_op();
                    lt
                } else if matches!(rt.as_str(), "vec2" | "vec3" | "vec4" | "quat" | "rgba") {
                    v.inc_simd_op();
                    rt
                } else if lt == "str" || rt == "str" {
                    "str".into()
                } else if lt == "f64" || rt == "f64" || op == "/" {
                    "f64".into()
                } else {
                    lt
                }
            }
            Expr::Call { name, args, line } => self.infer_sim_call_expr_type(name, args, *line, v),
            Expr::MethodCall { target, method, args, line } => self.infer_method_call_type(target, method, args, *line, v),
            Expr::FieldAccess { target, field, .. } => {
                let _ = self.infer_expr_type(target, v);
                match field.as_str() {
                    "xy" | "xz" | "yz" | "yx" | "zy" | "zx" | "xx" | "yy" | "zz" | "rg" | "rb" | "gb" => "vec2".into(),
                    "xyz" | "xzy" | "yxz" | "zyx" | "rgb" | "bgr" => "vec3".into(),
                    "xyzw" | "rgba" | "bgra" => "vec4".into(),
                    _ => "f64".into(),
                }
            }
            Expr::RegionExpr { body, cache_budget, line, .. } => self.sim_region(body, *cache_budget, None, *line, v, compute_gc_empty),
        }
    }

    fn infer_expr_type_with_gc<H: VerifierHost>(&mut self, expr: &Expr, v: &mut H, gc_fn: fn(&[Stmt], &HashSet<String>, Option<&str>) -> HashMap<usize, Vec<(String, String)>>) -> String {
        if let Expr::RegionExpr { body, cache_budget, line, .. } = expr {
            self.sim_region(body, *cache_budget, None, *line, v, gc_fn)
        } else {
            self.infer_expr_type(expr, v)
        }
    }

    fn sim_region<H: VerifierHost>(
        &mut self,
        body: &[Stmt],
        cache_budget: Option<usize>,
        stack_name: Option<String>,
        line: usize,
        v: &mut H,
        gc_fn: fn(&[Stmt], &HashSet<String>, Option<&str>) -> HashMap<usize, Vec<(String, String)>>,
    ) -> String {
        let saved_mem = self.live_mem;
        let saved_cache = self.live_cache;
        let saved_names: HashSet<String> = self.vars.keys().cloned().collect();
        let prev_stack = self.active_stack.clone();
        if let Some(ref sn) = stack_name {
            if !v.has_declared_stack(sn) {
                v.err(
                    "E_UNKNOWN_STACK",
                    line,
                    sn,
                    format!("Unknown stack '{}' in region @stack({})", sn, sn),
                    None,
                    None,
                    Some(format!("declare_@stack:{}(1MB)", sn)),
                );
            }
            self.active_stack = Some(sn.clone());
        }
        let mut region_peak_cache = 0usize;
        self.region_depth += 1;
        let mut yield_type = "void".to_string();
        let mut yield_escape_var: Option<String> = None;

        for st in body {
            if let Stmt::Yield { value, .. } = st {
                yield_type = self.infer_expr_type(value, v);
                if let Expr::VarRef { name, .. } = value {
                    if !saved_names.contains(name) {
                        if let Some(vs) = self.vars.get(name) {
                            if matches!(vs.ptype.as_str(), "list" | "mat") {
                                yield_escape_var = Some(name.clone());
                            }
                        }
                    }
                } else if let Expr::Slice { target, .. } = value {
                    if let Expr::VarRef { name, .. } = target.as_ref() {
                        if !saved_names.contains(name) {
                            yield_escape_var = Some(name.clone());
                        }
                    }
                }
            } else {
                self.sim_stmt_with_gc(st, v, gc_fn);
            }
            let local_cache = self.live_cache.saturating_sub(saved_cache);
            if local_cache > region_peak_cache {
                region_peak_cache = local_cache;
            }
        }

        if let Some(cb) = cache_budget {
            if region_peak_cache > cb {
                v.err(
                    "E_CACHE_OVF",
                    line,
                    "region@cache",
                    format!("Region @cache usage {}B exceeds region budget {}B", region_peak_cache, cb),
                    Some(region_peak_cache),
                    Some(cb),
                    Some(format!("increase_region_cache_or_tile:{}B", region_peak_cache)),
                );
            }
        }
        if let Some(esc) = yield_escape_var {
            v.err(
                "E_REGION_ESCAPE",
                line,
                &esc,
                format!("Cannot yield region-local buffer '{}' outside region scope", esc),
                None,
                None,
                Some("yield_scalar_or_write_to_outer_out_param".into()),
            );
        }
        let to_remove: Vec<String> = self.vars.keys().filter(|k| !saved_names.contains(*k)).cloned().collect();
        for k in to_remove { self.free_var(&k); }
        self.live_mem = saved_mem;
        self.live_cache = saved_cache;
        self.active_stack = prev_stack;
        self.region_depth -= 1;
        yield_type
    }

    pub(crate) fn sim_block<H: VerifierHost>(&mut self, stmts: &[Stmt], v: &mut H, gc_fn: fn(&[Stmt], &HashSet<String>, Option<&str>) -> HashMap<usize, Vec<(String, String)>>) {
        let gc_plan = gc_fn(stmts, v.gc_stacks(), self.active_stack.as_deref());
        for (idx, st) in stmts.iter().enumerate() {
            self.sim_stmt_with_gc(st, v, gc_fn);
            if let Some(drops) = gc_plan.get(&idx) {
                for (var_name, _stk) in drops {
                    if let Some(slot) = self.vars.get(var_name) {
                        if !slot.is_param {
                            let freed = slot.mem_bytes;
                            self.free_var(var_name);
                            v.add_gc_reclaim(freed);
                        }
                    }
                }
            }
        }
    }

    fn sim_var_assign_stmt<H: VerifierHost>(
        &mut self,
        name: &str,
        value: &Expr,
        capacity: Option<usize>,
        cap2: Option<usize>,
        in_cache: bool,
        in_shared: bool,
        stack_name: Option<&String>,
        explicit_type: Option<&String>,
        line: usize,
        v: &mut H,
        gc_fn: fn(&[Stmt], &HashSet<String>, Option<&str>) -> HashMap<usize, Vec<(String, String)>>,
    ) {
        let vtype = self.infer_expr_type_with_gc(value, v, gc_fn);
        if !self.vars.contains_key(name) {
            let ptype = match explicit_type.map(|s| s.as_str()).or_else(|| infer_preset_type(name)) {
                Some(t) => t.to_string(),
                None => {
                    v.err(
                        "E_BAD_PREFIX",
                        line,
                        name,
                        format!("Variable '{}' must use a preset label prefix (i_, u_, f_, b_, s_, l_, p_, w_, v_, q_, c_, m_, g_)", name),
                        None,
                        None,
                        Some(format!("rename_with_prefix:{}", name)),
                    );
                    if vtype != "void" { vtype } else { "f64".into() }
                }
            };
            let mut cap = capacity;
            let mut c2 = cap2;
            if ptype == "list" && cap.is_none() {
                let lit_len = if let Expr::ListLit { elements, .. } = value { elements.len() } else { 0 };
                cap = Some(lit_len.max(64));
            } else if ptype == "mat" {
                if let Expr::MatLit { rows, cols, .. } = value {
                    if let (Expr::Int { val: r, .. }, Expr::Int { val: c, .. }) = (rows.as_ref(), cols.as_ref()) {
                        if cap.is_none() { cap = Some((*r).max(1) as usize); }
                        if c2.is_none() { c2 = Some((*c).max(1) as usize); }
                    }
                }
                if cap.is_none() { cap = Some(8); }
                if c2.is_none() { c2 = Some(8); }
            } else if ptype == "img" {
                if let Expr::Call { name: cname, args, .. } = value {
                    if cname == "img" && args.len() >= 2 {
                        if let (Expr::Int { val: w, .. }, Expr::Int { val: h, .. }) = (&args[0], &args[1]) {
                            if cap.is_none() { cap = Some((*w).max(1) as usize); }
                            if c2.is_none() { c2 = Some((*h).max(1) as usize); }
                        }
                    }
                }
                if cap.is_none() { cap = Some(64); }
                if c2.is_none() { c2 = Some(64); }
            }
            if in_shared {
                let sb = align_up(default_type_size(&ptype, cap, c2), 16);
                self.live_shared += sb;
                self.peak_shared = self.peak_shared.max(self.live_shared);
            }
            let effective_stack = stack_name.cloned().or_else(|| self.active_stack.clone());
            if let Some(ref sn) = effective_stack {
                if !v.has_declared_stack(sn) {
                    v.err(
                        "E_UNKNOWN_STACK",
                        line,
                        sn,
                        format!("Variable '{}' targets undeclared stack '{}'", name, sn),
                        None,
                        None,
                        Some(format!("declare_@stack:{}(1MB)", sn)),
                    );
                }
            }
            self.alloc_var(name, &ptype, cap, c2, in_cache, effective_stack, line);
        } else {
            if let Some(vs) = self.vars.get_mut(name) {
                if vs.moved { vs.moved = false; }
            }
            let already_cached = self.vars.get(name).map(|x| x.in_cache).unwrap_or(false);
            if in_cache && !already_cached {
                self.pin_target(&Expr::VarRef { name: name.to_string(), line }, None, line, v);
            }
        }
    }

    fn sim_clear_stmt<H: VerifierHost>(&mut self, targets: &[ClearTarget], v: &mut H) {
        for tgt in targets {
            match tgt {
                ClearTarget::Var { name, .. } => self.free_var(name),
                ClearTarget::Wildcard { pattern, .. } => {
                    let to_free: Vec<String> = self.vars.iter().filter(|(k, slot)| !slot.is_param && glob_match(pattern, k)).map(|(k, _)| k.clone()).collect();
                    for k in to_free { self.free_var(&k); }
                }
                ClearTarget::Range { prefix, start, end, .. } => {
                    for idx in *start..=*end {
                        let cand = format!("{}{}", prefix, idx);
                        if self.vars.get(&cand).map(|s| !s.is_param).unwrap_or(false) {
                            self.free_var(&cand);
                        }
                    }
                }
                ClearTarget::ListSlice { name, start, end, line } => {
                    match self.vars.get(name) {
                        None => v.err("E_UNDEF_VAR", *line, name, format!("Undefined list '{}' in clear", name), None, None, None),
                        Some(vs) if vs.ptype != "list" => v.err("E_TYPE_MISMATCH", *line, name, format!("Slice clear requires a list (l_*), got {}", vs.ptype), None, None, None),
                        _ => {}
                    }
                    self.infer_expr_type(start, v);
                    self.infer_expr_type(end, v);
                }
                ClearTarget::ListMethod { name, arg, line, .. } => {
                    match self.vars.get(name) {
                        None => v.err("E_UNDEF_VAR", *line, name, format!("Undefined list '{}' in clear", name), None, None, None),
                        Some(vs) if vs.ptype != "list" => v.err("E_TYPE_MISMATCH", *line, name, format!("Method clear requires a list (l_*), got {}", vs.ptype), None, None, None),
                        _ => {}
                    }
                    self.infer_expr_type(arg, v);
                }
                ClearTarget::Stack { name, line } => {
                    if !v.has_declared_stack(name) {
                        v.err("E_UNKNOWN_STACK", *line, name, format!("Undefined stack '{}' in clear @stack({})", name, name), None, None, Some(format!("declare_@stack:{}(1MB)", name)));
                    } else {
                        let to_free: Vec<String> = self.vars.iter().filter(|(_, slot)| !slot.is_param && slot.stack_name.as_deref() == Some(name.as_str())).map(|(k, _)| k.clone()).collect();
                        for k in to_free { self.free_var(&k); }
                    }
                }
            }
        }
    }

    fn sim_stmt_with_gc<H: VerifierHost>(&mut self, st: &Stmt, v: &mut H, gc_fn: fn(&[Stmt], &HashSet<String>, Option<&str>) -> HashMap<usize, Vec<(String, String)>>) {
        match st {
            Stmt::VarAssign { name, value, capacity, cap2, in_cache, in_shared, stack_name, explicit_type, line, .. } => {
                self.sim_var_assign_stmt(name, value, *capacity, *cap2, *in_cache, *in_shared, stack_name.as_ref(), explicit_type.as_ref(), *line, v, gc_fn);
            }
            Stmt::IndexAssign { target, index, index2, value, line, .. } => {
                if let Some(vs) = self.vars.get(target) {
                    if let (Some(cap), Expr::Int { val, .. }) = (vs.capacity, index) {
                        if *val < 0 || (*val as usize) >= cap {
                            v.err("E_IDX_OOB", *line, target, format!("Index {} out of bounds for '{}' capacity {}", val, target, cap), Some((*val).max(0) as usize), Some(cap), Some(format!("increase_cap_or_clamp:{}", val + 1)));
                        }
                    }
                } else {
                    v.err("E_UNDEF_VAR", *line, target, format!("Undefined variable '{}'", target), None, None, None);
                }
                self.infer_expr_type(index, v);
                if let Some(i2) = index2 { self.infer_expr_type(i2, v); }
                self.infer_expr_type(value, v);
            }
            Stmt::Clear { targets, .. } => self.sim_clear_stmt(targets, v),
            Stmt::Cache { op, target, slot, dst, line } => match op.as_str() {
                "pin" | "prefetch" => self.pin_target(target, *slot, *line, v),
                "evict" => self.evict_target(target, *line, v),
                "flush" => {
                    self.infer_expr_type(target, v);
                    if let Some(d) = dst { self.infer_expr_type(d, v); }
                }
                _ => {}
            },
            Stmt::Region { body, cache_budget, stack_name, target_var, line, .. } => {
                let ytype = self.sim_region(body, *cache_budget, stack_name.clone(), *line, v, gc_fn);
                if let Some(tv) = target_var {
                    if !self.vars.contains_key(tv) {
                        let ptype = infer_preset_type(tv).unwrap_or(&ytype).to_string();
                        let eff_s = stack_name.clone().or_else(|| self.active_stack.clone());
                        self.alloc_var(tv, &ptype, None, None, false, eff_s, *line);
                    }
                }
            }
            Stmt::If { cond, then_body, else_body, line } => {
                self.infer_expr_type(cond, v);
                if self.is_gpu_fn && then_body.len() == 1 && else_body.len() == 1 && matches!(then_body[0], Stmt::VarAssign { .. }) && matches!(else_body[0], Stmt::VarAssign { .. }) {
                    v.inc_warp_divergence();
                    v.warn("W_WARP_DIVERGE", *line, &self.fn_name, "Branching assignment inside @gpu kernel causes SIMT warp divergence".into(), Some("use_branchless_select(cond,true_val,false_val)".into()));
                }
                let (snap_mem, snap_cache, snap_vars, snap_order) = (self.live_mem, self.live_cache, self.vars.clone(), self.var_order.clone());
                self.sim_block(then_body, v, gc_fn);
                let (then_mem, then_cache, then_vars, then_order) = (self.live_mem, self.live_cache, self.vars.clone(), self.var_order.clone());
                self.live_mem = snap_mem;
                self.live_cache = snap_cache;
                self.vars = snap_vars;
                self.var_order = snap_order;
                if !else_body.is_empty() { self.sim_block(else_body, v, gc_fn); }
                if self.live_mem < then_mem {
                    self.live_mem = then_mem;
                    self.vars = then_vars;
                    self.var_order = then_order;
                }
                if self.live_cache < then_cache { self.live_cache = then_cache; }
                self.update_peaks();
            }
            Stmt::Switch { expr, cases, default_body, .. } => {
                self.infer_expr_type(expr, v);
                let (snap_mem, snap_cache, snap_vars, snap_order) = (self.live_mem, self.live_cache, self.vars.clone(), self.var_order.clone());
                let (mut best_mem, mut best_cache, mut best_vars, mut best_order) = (snap_mem, snap_cache, snap_vars.clone(), snap_order.clone());
                for cs in cases {
                    self.live_mem = snap_mem;
                    self.live_cache = snap_cache;
                    self.vars = snap_vars.clone();
                    self.var_order = snap_order.clone();
                    self.sim_block(&cs.body, v, gc_fn);
                    if self.live_mem > best_mem {
                        best_mem = self.live_mem;
                        best_vars = self.vars.clone();
                        best_order = self.var_order.clone();
                    }
                    if self.live_cache > best_cache { best_cache = self.live_cache; }
                }
                if !default_body.is_empty() {
                    self.live_mem = snap_mem;
                    self.live_cache = snap_cache;
                    self.vars = snap_vars;
                    self.var_order = snap_order;
                    self.sim_block(default_body, v, gc_fn);
                    if self.live_mem > best_mem {
                        best_mem = self.live_mem;
                        best_vars = self.vars.clone();
                        best_order = self.var_order.clone();
                    }
                    if self.live_cache > best_cache { best_cache = self.live_cache; }
                }
                self.live_mem = best_mem;
                self.live_cache = best_cache;
                self.vars = best_vars;
                self.var_order = best_order;
                self.update_peaks();
            }
            Stmt::For { var, start, end, step, body, line } => {
                self.infer_expr_type(start, v);
                self.infer_expr_type(end, v);
                if let Some(st) = step { self.infer_expr_type(st, v); }
                let had_var = self.vars.contains_key(var);
                if !had_var {
                    let pt = infer_preset_type(var).unwrap_or("i64");
                    self.alloc_var(var, pt, None, None, false, None, *line);
                }
                self.sim_block(body, v, gc_fn);
                if !had_var { self.free_var(var); }
            }
            Stmt::While { cond, bound, body, line } => {
                if bound.is_none() {
                    v.err("E_UNBOUNDED_WHILE", *line, "while", "while loop must declare @bound(MAX_ITERS) for compile-time verification".into(), None, None, Some("add @bound(N) after while".into()));
                }
                self.infer_expr_type(cond, v);
                self.sim_block(body, v, gc_fn);
            }
            Stmt::ParBlock { tasks, line } => self.verify_par_group(tasks, "par", *line, v),
            Stmt::Spawn { handle_var, call, line } => {
                if v.get_user_fn(&call.callee).is_none() {
                    v.err("E_UNKNOWN_FN", *line, &call.callee, format!("Unknown functio '{}' in spawn", call.callee), None, None, None);
                } else {
                    self.callees.push(call.callee.clone());
                }
                self.active_spawns.insert(handle_var.clone(), call.clone());
                self.alloc_var(handle_var, "thread", None, None, false, None, *line);
            }
            Stmt::Join { handles, line } => {
                let mut tasks = Vec::new();
                for h in handles {
                    match self.active_spawns.remove(h) {
                        None => v.err("E_INVALID_JOIN", *line, h, format!("Unknown or already joined thread handle '{}'", h), None, None, None),
                        Some(call) => tasks.push(call),
                    }
                    self.free_var(h);
                }
                if !tasks.is_empty() { self.verify_par_group(&tasks, "spawn_join", *line, v); }
            }
            Stmt::Dispatch { kernel, width, height, args, line } => self.sim_dispatch_stmt(kernel, width, height, args, *line, v),
            Stmt::ParOver { source, chunk_size, slice_var, out_var, body, line } => {
                if !self.vars.contains_key(source) {
                    v.err("E_UNDEF_VAR", *line, source, format!("Undefined source list '{}' in par over", source), None, None, None);
                }
                self.infer_expr_type(chunk_size, v);
                let pt = infer_preset_type(slice_var).unwrap_or("list");
                self.alloc_var(slice_var, pt, Some(64), None, false, None, *line);
                self.sim_block(body, v, gc_fn);
                self.free_var(slice_var);
                v.add_par_lanes(4);
                let mut edges = vec![DagEdge { lane: "all".into(), mode: "in_chunk".into(), sym: source.clone() }];
                if let Some(ov) = out_var {
                    edges.push(DagEdge { lane: "all".into(), mode: "out_disjoint".into(), sym: ov.clone() });
                }
                v.push_par_graph(ParGraphInfo { line: *line, kind: "par_over".into(), lanes: 4, locks: 0, race_free: true, edges });
            }
            Stmt::Return { value: Some(val), .. } | Stmt::Yield { value: val, .. } => { self.infer_expr_type(val, v); }
            Stmt::ExprStmt { expr, .. } => { self.infer_expr_type(expr, v); }
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }

    fn sim_dispatch_stmt<H: VerifierHost>(&mut self, kernel: &str, width: &Expr, height: &Expr, args: &[ParCallArg], line: usize, v: &mut H) {
        self.infer_expr_type(width, v);
        self.infer_expr_type(height, v);
        let Some(callee) = v.get_user_fn(kernel) else {
            v.err("E_UNKNOWN_FN", line, kernel, format!("Unknown GPU/parallel kernel '{}'", kernel), None, None, None);
            return;
        };
        self.callees.push(kernel.to_string());
        if callee.params.len() != 2 + args.len() {
            v.err("E_ARITY_MISMATCH", line, kernel, format!("Kernel '{}' expects (i_gx, i_gy + {} args), got {}", kernel, callee.params.len().saturating_sub(2), args.len()), None, None, None);
        }
        let mut edges = Vec::new();
        for (arg, param) in args.iter().zip(callee.params.iter().skip(2)) {
            if arg.mode != param.mode && !(arg.mode == "val" && param.mode == "val") {
                v.err("E_IO_MODE_MISMATCH", arg.line, &param.name, format!("Expected '{}' contract for kernel parameter '{}', got '{}'", param.mode, param.name, arg.mode), None, None, Some(format!("use_{}_mode", param.mode)));
            }
            self.infer_expr_type(&arg.expr, v);
            if let Some(sym) = Self::sym_key(&arg.expr) {
                edges.push(DagEdge { lane: kernel.to_string(), mode: param.mode.clone(), sym });
            }
        }
        let lanes = match (width, height) {
            (Expr::Int { val: w, .. }, Expr::Int { val: h, .. }) => ((*w).max(1) as usize).saturating_mul((*h).max(1) as usize),
            _ => 64,
        };
        v.add_par_lanes(lanes.min(1024));
        v.push_par_graph(ParGraphInfo { line, kind: "gpu_dispatch".into(), lanes, locks: 0, race_free: true, edges });
    }

    fn verify_par_group<H: VerifierHost>(&mut self, tasks: &[ParTaskCall], kind: &str, line: usize, v: &mut H) {
        let mut readers: HashMap<String, Vec<usize>> = HashMap::new();
        let mut writers: HashMap<String, Vec<(usize, String)>> = HashMap::new();
        let mut reducers: HashMap<String, (String, Vec<usize>)> = HashMap::new();
        let mut edges = Vec::new();
        let mut race_free = true;

        for (lane_idx, task) in tasks.iter().enumerate() {
            let Some(callee) = v.get_user_fn(&task.callee) else {
                v.err("E_UNKNOWN_FN", task.line, &task.callee, format!("Unknown parallel functio '{}'", task.callee), None, None, None);
                continue;
            };
            if !callee.is_functio {
                v.warn("W_NOT_FUNCTIO", task.line, &task.callee, format!("Parallel task '{}' should be declared with 'functio' for explicit I/O contract checking", task.callee), Some(format!("declare_functio:{}", task.callee)));
            }
            self.callees.push(task.callee.clone());
            if task.args.len() != callee.params.len() {
                v.err("E_ARITY_MISMATCH", task.line, &task.callee, format!("'{}' expects {} args, got {}", task.callee, callee.params.len(), task.args.len()), None, None, None);
                continue;
            }
            for (arg, param) in task.args.iter().zip(callee.params.iter()) {
                if arg.mode != param.mode && !(arg.mode == "val" && param.mode == "val") {
                    v.err("E_IO_MODE_MISMATCH", arg.line, &param.name, format!("Expected '{}' contract for parameter '{}', got '{}'", param.mode, param.name, arg.mode), None, None, Some(format!("use_{}_mode", param.mode)));
                }
                self.infer_expr_type(&arg.expr, v);
                let Some(sym) = Self::sym_key(&arg.expr) else { continue; };
                edges.push(DagEdge { lane: format!("{}#{}", task.callee, lane_idx), mode: param.mode.clone(), sym: sym.clone() });
                match param.mode.as_str() {
                    "in" | "val" => readers.entry(sym).or_default().push(lane_idx),
                    "out" | "inout" => writers.entry(sym).or_default().push((lane_idx, param.mode.clone())),
                    "move" => {
                        writers.entry(sym).or_default().push((lane_idx, "move".into()));
                        if let Some(root) = Self::root_var_name(&arg.expr).map(|s| s.to_string()) {
                            if let Some(vs) = self.vars.get_mut(&root) { vs.moved = true; }
                        }
                    }
                    "reduce" => {
                        let op = arg.reduce_op.as_deref().or(param.reduce_op.as_deref()).unwrap_or("+").to_string();
                        if let (Some(p_op), Some(a_op)) = (&param.reduce_op, &arg.reduce_op) {
                            if p_op != a_op {
                                v.err("E_REDUCE_OP_MISMATCH", arg.line, &sym, format!("reduce({}) does not match signature reduce({})", a_op, p_op), None, None, None);
                            }
                        }
                        if let Some((existing_op, lanes)) = reducers.get_mut(&sym) {
                            if existing_op != &op {
                                v.err("E_REDUCE_OP_MISMATCH", arg.line, &sym, format!("Conflicting reduce operators on '{}': '{}' vs '{}'", sym, existing_op, op), None, None, None);
                            } else {
                                lanes.push(lane_idx);
                            }
                        } else {
                            reducers.insert(sym, (op, vec![lane_idx]));
                        }
                    }
                    _ => {}
                }
            }
        }

        fn parse_slice_key(k: &str) -> Option<(&str, i64, i64)> {
            let idx = k.find('[')?;
            let base = &k[..idx];
            let rest = k.get(idx + 1..k.len().checked_sub(1)?)?;
            if let Some((lo_s, hi_s)) = rest.split_once("..") {
                Some((base, lo_s.parse().ok()?, hi_s.parse().ok()?))
            } else {
                let i: i64 = rest.parse().ok()?;
                Some((base, i, i.saturating_add(1)))
            }
        }
        fn keys_conflict(a: &str, b: &str) -> bool {
            if a == b { return true; }
            match (parse_slice_key(a), parse_slice_key(b)) {
                (Some((ba, la, ha)), Some((bb, lb, hb))) if ba == bb => la.max(lb) < ha.min(hb),
                (Some((ba, _, _)), None) if ba == b => true,
                (None, Some((bb, _, _))) if bb == a => true,
                _ => false,
            }
        }

        let writer_items: Vec<(String, Vec<(usize, String)>)> = writers.iter().map(|(k, val)| (k.clone(), val.clone())).collect();
        for (i, (sym, w_list)) in writer_items.iter().enumerate() {
            let distinct_lanes: HashSet<usize> = w_list.iter().map(|(l, _)| *l).collect();
            if w_list.len() > 1 || distinct_lanes.len() > 1 {
                race_free = false;
                v.err("E_RACE_CONFLICT", line, sym, format!("Parallel write-write race on '{}' across multiple functio lanes", sym), None, None, Some(format!("disjoint_out_vars_or_reduce(+):{}", sym)));
            }
            for (sym2, _) in writer_items.iter().skip(i + 1) {
                if keys_conflict(sym, sym2) {
                    race_free = false;
                    v.err("E_RACE_CONFLICT", line, sym, format!("Overlapping parallel write slices '{}' and '{}'", sym, sym2), None, None, Some(format!("make_slices_disjoint:{}", sym)));
                }
            }
            for (r_sym, r_lanes) in &readers {
                if keys_conflict(sym, r_sym) && r_lanes.iter().any(|rl| !distinct_lanes.contains(rl)) {
                    race_free = false;
                    v.err("E_RACE_CONFLICT", line, sym, format!("Parallel read-write race on '{}' between in and out/inout lanes", sym), None, None, Some(format!("use_separate_out_buffer:{}", sym)));
                }
            }
        }
        for sym in reducers.keys() {
            if writers.contains_key(sym) || readers.contains_key(sym) {
                race_free = false;
                v.err("E_RACE_CONFLICT", line, sym, format!("Cannot mix reduce(...) and direct read/write on '{}' in same par block", sym), None, None, Some(format!("use_reduce_only:{}", sym)));
            }
        }
        let lanes = tasks.len();
        v.add_par_lanes(lanes);
        v.push_par_graph(ParGraphInfo { line, kind: kind.into(), lanes, locks: 0, race_free, edges });
    }

    fn sym_key(expr: &Expr) -> Option<String> {
        match expr {
            Expr::VarRef { name, .. } => Some(name.clone()),
            Expr::Index { target, index, .. } => {
                if let Expr::VarRef { name, .. } = target.as_ref() {
                    if let Expr::Int { val, .. } = index.as_ref() {
                        return Some(format!("{}[{}]", name, val));
                    }
                    return Some(name.clone());
                }
                None
            }
            Expr::Slice { target, start, end, .. } => {
                if let Expr::VarRef { name, .. } = target.as_ref() {
                    if let (Expr::Int { val: s, .. }, Expr::Int { val: e, .. }) = (start.as_ref(), end.as_ref()) {
                        return Some(format!("{}[{}..{}]", name, s, e));
                    }
                    return Some(name.clone());
                }
                None
            }
            _ => None,
        }
    }
}

fn compute_gc_empty(_: &[Stmt], _: &HashSet<String>, _: Option<&str>) -> HashMap<usize, Vec<(String, String)>> {
    HashMap::new()
}
