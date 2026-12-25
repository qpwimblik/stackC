// stackc_self.sc — Self-Hosted Optimizing stackC Compiler Written in Pure stackC
// Dual-Stack Architecture: @mem (Unified Data + SoA Arenas) + @cache (Hot Tables) + @call (Depth-Bounded Frames)
@mem(32MB);
@cache(64KB);
@call(256KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

// ============================================================================
// SECTION 1: String Pool, File Locator & Character / Type Helpers
// ============================================================================

fn c_max(in i_a, in i_b) -> i64 {
  if i_a > i_b { return i_a; }
  return i_b;
}

fn c_min(in i_a, in i_b) -> i64 {
  if i_a < i_b { return i_a; }
  return i_b;
}

fn is_space(in i_ch) -> bool {
  return i_ch == 32 || i_ch == 9 || i_ch == 10 || i_ch == 13;
}

fn is_alpha(in i_ch) -> bool {
  return (i_ch >= 65 && i_ch <= 90) || (i_ch >= 97 && i_ch <= 122) || i_ch == 95;
}

fn is_digit(in i_ch) -> bool {
  return i_ch >= 48 && i_ch <= 57;
}

fn is_hex(in i_ch) -> bool {
  return is_digit(in i_ch) || (i_ch >= 65 && i_ch <= 70) || (i_ch >= 97 && i_ch <= 102);
}

fn is_alnum(in i_ch) -> bool {
  return is_alpha(in i_ch) || is_digit(in i_ch);
}

fn find_repo_file(in s_rel, in s_src_path) -> str {
  s_cand = s_rel;
  if file_exists(s_cand) { return s_cand; }
  s_sdir = path_dir(s_src_path);
  if str_len(s_sdir) > 0 {
    s_cand = s_sdir + "/" + s_rel;
    if file_exists(s_cand) { return s_cand; }
    s_cand = s_sdir + "/../" + s_rel;
    if file_exists(s_cand) { return s_cand; }
    s_cand = s_sdir + "/../../" + s_rel;
    if file_exists(s_cand) { return s_cand; }
  }
  s_edir = exe_dir();
  if str_len(s_edir) > 0 {
    s_cand = s_edir + "/" + s_rel;
    if file_exists(s_cand) { return s_cand; }
    s_cand = s_edir + "/../" + s_rel;
    if file_exists(s_cand) { return s_cand; }
    s_cand = s_edir + "/../../" + s_rel;
    if file_exists(s_cand) { return s_cand; }
    s_cand = s_edir + "/../../../" + s_rel;
    if file_exists(s_cand) { return s_cand; }
  }
  return s_rel;
}

fn preset_type(in s_name) -> str {
  if str_starts_with(s_name, "i_") { return "i64"; }
  if str_starts_with(s_name, "u_") { return "u64"; }
  if str_starts_with(s_name, "f_") { return "f64"; }
  if str_starts_with(s_name, "b_") { return "bool"; }
  if str_starts_with(s_name, "s_") { return "str"; }
  if str_starts_with(s_name, "l_") { return "list"; }
  if str_starts_with(s_name, "p_") { return "vec2"; }
  if str_starts_with(s_name, "w_") { return "vec3"; }
  if str_starts_with(s_name, "v_") { return "vec4"; }
  if str_starts_with(s_name, "q_") { return "quat"; }
  if str_starts_with(s_name, "c_") { return "rgba"; }
  if str_starts_with(s_name, "m_") { return "mat"; }
  if str_starts_with(s_name, "g_") { return "img"; }
  return "";
}

fn is_scratch_name(in s_name) -> bool {
  return str_contains(s_name, "_tmp");
}

fn type_size_bytes(in s_pt, in i_cap1, in i_cap2) -> i64 {
  i_c = 0; i_r = 0; i_w = 0; i_h = 0;
  if s_pt == "i64" || s_pt == "u64" || s_pt == "f64" || s_pt == "bool" { return 8; }
  if s_pt == "vec2" { return 16; }
  if s_pt == "vec3" || s_pt == "vec4" || s_pt == "quat" || s_pt == "rgba" { return 32; }
  if s_pt == "str" {
    i_c = 64;
    if i_cap1 > 0 { i_c = i_cap1; }
    return int((16 + i_c + 7) / 8) * 8;
  }
  if s_pt == "list" {
    i_c = 64;
    if i_cap1 > 0 { i_c = i_cap1; }
    return 16 + i_c * 8;
  }
  if s_pt == "mat" {
    i_r = 8;
    i_c = 8;
    if i_cap1 > 0 { i_r = i_cap1; }
    if i_cap2 > 0 { i_c = i_cap2; }
    return 16 + i_r * i_c * 8;
  }
  if s_pt == "img" {
    i_w = 64;
    i_h = 64;
    if i_cap1 > 0 { i_w = i_cap1; }
    if i_cap2 > 0 { i_h = i_cap2; }
    return 16 + i_w * i_h * 4;
  }
  return 8;
}

fn parse_size_lit(in s_sz) -> i64 {
  if str_ends_with(s_sz, "GiB") {
    return str_to_int(str_slice(s_sz, 0, str_len(s_sz) - 3)) * 1073741824;
  }
  if str_ends_with(s_sz, "MiB") {
    return str_to_int(str_slice(s_sz, 0, str_len(s_sz) - 3)) * 1048576;
  }
  if str_ends_with(s_sz, "KiB") {
    return str_to_int(str_slice(s_sz, 0, str_len(s_sz) - 3)) * 1024;
  }
  if str_ends_with(s_sz, "GB") {
    return str_to_int(str_slice(s_sz, 0, str_len(s_sz) - 2)) * 1073741824;
  }
  if str_ends_with(s_sz, "MB") {
    return str_to_int(str_slice(s_sz, 0, str_len(s_sz) - 2)) * 1048576;
  }
  if str_ends_with(s_sz, "KB") {
    return str_to_int(str_slice(s_sz, 0, str_len(s_sz) - 2)) * 1024;
  }
  if str_ends_with(s_sz, "B") {
    return str_to_int(str_slice(s_sz, 0, str_len(s_sz) - 1));
  }
  return str_to_int(s_sz);
}

fn is_keyword_str(in s_w) -> bool {
  s_kws = "|fn|functio|include|module|if|else|switch|case|default|for|in|step|while|return|clear|pin|prefetch|pipe|flush|evict|unpin|region|yield|par|over|chunk|spawn|join|dispatch|out|inout|move|reduce|export|component|as|let|break|continue|true|false|i64|u64|f64|bool|str|list|vec2|vec3|vec4|quat|rgba|img|mat|void|";
  return str_contains(s_kws, "|" + s_w + "|");
}

fn is_type_kw(in s_w) -> bool {
  s_tys = "|i64|u64|f64|bool|str|list|vec2|vec3|vec4|quat|rgba|img|mat|void|";
  return str_contains(s_tys, "|" + s_w + "|");
}

fn is_builtin_name(in s_w) -> bool {
  s_b = "|print|len|vec|vec2|vec3|vec4|quat|quat_axis_angle|quat_mul|quat_rotate|quat_slerp|rgba|img|mat|mat4_identity|mat4_mul|mat4_mul_vec|mat4_perspective|mat4_lookat|mat4_rotate_x|mat4_rotate_y|mat4_translate|mat4_scale|min|max|abs|int|float|str|clock_ms|fma|select|clamp|saturate|mix|step|smoothstep|fract|floor|ceil|sign|sqrt|rsqrt|sin|cos|tan|asin|acos|atan2|exp|log|pow|modf|dot|cross|length|normalize|reflect|refract|distance|bit_and|bit_or|bit_xor|bit_shl|bit_shr|bit_not|bit_popcnt|bit_clz|bit_ctz|bit_rol|bit_ror|bit_rev|bit_bswap|bit_pdep|bit_pext|bit_blend|bit_field_get|bit_field_set|bit_gray_enc|bit_gray_dec|bit_zigzag_enc|bit_zigzag_dec|bit_morton2_enc|bit_morton2_dec_x|bit_morton2_dec_y|bit_morton3_enc|bit_morton3_dec|swar_pack4|swar_unpack4|swar_add4|swar_sub4|swar_avg4|swar_shl4|swar_shr4|swar_rgba_lerp|bit_bayer4|bit_hash_f01|bit_pack_sdf64|bit_unpack_sdf_pos|call_depth|call_ctx|call_set_stride|call_set_mode|call_shl|call_shr|call_ror|call_mask|call_slice|call_pack_frame|call_bit_hash|call_switch_key|bit_switch_idx|poly_num|poly_shell|poly_enc|poly_dec_a|poly_dec_b|poly_tri_enc|poly_tri_dec_a|poly_tri_dec_b|poly_sq_enc|poly_sq_dec_a|poly_sq_dec_b|poly_cheb_enc|poly_cheb_dec_a|poly_cheb_dec_b|poly_hex_enc|poly_hex_dec_q|poly_hex_dec_r|poly_dia_enc|poly_dia_dec_x|poly_dia_dec_y|poly_tet_enc|poly_tet_dec|poly_pyr_enc|poly_pyr_dec|poly_cube_enc|poly_cube_dec|poly_proc_f01|poly_call_enc|altbt_radix|altbt_len|altbt_str|altbt_digit|altbt_pack|altbt_unpack|altbt_swar_add|altbt_swar_sub|altbt_swar_xor|altbt_swar_rot_trit|altbt_swar_flip_bit|altbt_swar_swap|altbt_swar_bits_pext|altbt_swar_trits_eq|altbt_bij_child|altbt_bij_parent|altbt_bij_dual_step|altbt_btb64_subtree|altbt_btb64_propagate|altbt_call_step|pack_q16|unpack_q16_x|unpack_q16_y|pack_q10|unpack_q10|oct_encode|oct_decode|hash1|noise2|noise3|fbm2|fbm3|list_sum|list_dot|typeof|sizeof|stack_of|reflect_stack_info|reflect_stack_live|reflect_stack_reclaimed|reflect_stack_cap|reflect_gc_sweep|reflect_gc_efficiency|reflect_fn_sig|reflect_fields_count|args_len|arg_at|pid|exit_code|read_file|write_file|file_exists|remove_file|list_dir|path_dir|path_name|exe_dir|temp_dir|exec_cmd|exec_capture|str_len|str_byte|str_slice|str_find|str_starts_with|str_ends_with|str_contains|str_replace|str_trim|str_from_byte|str_to_int|str_to_float|str_split_count|str_split_at|str_escape_json|str_quote|win_create|win_poll_event|win_ev_x|win_ev_y|win_width|win_height|win_first_vis_line|win_get_editor|win_set_editor|win_set_output|win_set_codegen|win_set_title|win_set_tab|win_layout|win_combo_add_ex|win_combo_sel_ex|win_combo_get_ex|win_combo_get_fmt|win_begin_paint|win_end_paint|win_invalidate|win_fill_rect|win_draw_text|win_draw_bmp|win_hl_begin|win_hl_span|win_hl_end|win_copy_clip|win_open_dlg|win_save_dlg|win_destroy|win_set_canvas_mode|win_set_icon_bmp|win_attach_console|win_open_sae_dlg|game_create|game_poll|game_key_down|game_key_pressed|game_present|game_hud_begin|game_hud_rect|game_hud_text|game_hud_end|game_gpu_info|game_sleep_ms|game_destroy|game_play_wav|game_stop_audio|sha256_str|sha256_file|compress_lz|decompress_lz|sae_file_validate|sae_file_info|sae_safe_read_text|sae_safe_write_text|sae_sdat_write|sae_sdat_read|sae_svg_check|sql_exec|sql_query|sae_pack|sae_pack_bundle|sae_inspect|sae_verify|sae_extract_icon|sae_exec_sandboxed|sae_exec_capture_sandboxed|sae_media_list|sae_lib_dir|sae_install_pkg|sae_uninstall_pkg|sae_lib_scan|sae_json_validate|sae_json_get|sae_zip_list|sae_zip_read|sae_zip_pack|sae_pack_sai|sae_verify_sai|sae_inspect_sai|sae_install_sai|sae_base_exs_dir|sae_install_runner_system|sc_top_eval|sc_top_batch|sc_dynaveo|sc_dynaveo_get|sc_neural_note|sae_env|sae_profile|sae_ai_cmd|";
  return str_contains(s_b, "|" + s_w + "|");
}

// ============================================================================
// SECTION 2: Pass 1 SoA Lexer (l_tk stride = 5: [kind, off, len, line, col])
// Kinds: 0=EOF, 1=INT, 2=FLT, 3=STR, 4=IDENT, 5=KW, 6=DIR(@x), 7=SIZE, 8=OP/PUNCT
// ============================================================================

fn tk_push(inout l_tk, in i_k, in i_o, in i_l, in i_ln, in i_col) -> void {
  l_tk.push(i_k);
  l_tk.push(i_o);
  l_tk.push(i_l);
  l_tk.push(i_ln);
  l_tk.push(i_col);
}

fn tk_k(in l_tk, in i_idx) -> i64 { return int(l_tk[i_idx * 5]); }
fn tk_o(in l_tk, in i_idx) -> i64 { return int(l_tk[i_idx * 5 + 1]); }
fn tk_l(in l_tk, in i_idx) -> i64 { return int(l_tk[i_idx * 5 + 2]); }
fn tk_ln(in l_tk, in i_idx) -> i64 { return int(l_tk[i_idx * 5 + 3]); }
fn tk_col(in l_tk, in i_idx) -> i64 { return int(l_tk[i_idx * 5 + 4]); }

fn tk_str(in s_src, in l_tk, in i_idx) -> str {
  i_o = int(l_tk[i_idx * 5 + 1]);
  i_l = int(l_tk[i_idx * 5 + 2]);
  return str_slice(s_src, i_o, i_o + i_l);
}

fn unescape_tok_str(in s_raw) -> str {
  s_out = "";
  i_n = str_len(s_raw);
  i_i = 0;
  i_b = 0;
  i_nb = 0;
  while @bound(2000000) (i_i < i_n) {
    i_b = str_byte(s_raw, i_i);
    if i_b == 92 && i_i + 1 < i_n {
      i_nb = str_byte(s_raw, i_i + 1);
      if i_nb == 110 { s_out += str_from_byte(10); }
      else if i_nb == 114 { s_out += str_from_byte(13); }
      else if i_nb == 116 { s_out += str_from_byte(9); }
      else if i_nb == 34 { s_out += str_from_byte(34); }
      else if i_nb == 92 { s_out += str_from_byte(92); }
      else { s_out += str_from_byte(i_nb); }
      i_i += 2;
    } else {
      s_out += str_from_byte(i_b);
      i_i += 1;
    }
  }
  return s_out;
}

fn lex_source_soa(in s_src, inout l_tk) -> str {
  i_n = str_len(s_src);
  i_i = 0;
  i_ln = 1;
  i_col = 1;
  i_b = 0;
  i_b2 = 0;
  i_start = 0;
  i_scol = 0;
  b_flt = false;
  s_w = "";
  s_suf = "";

  while @bound(2000000) (i_i < i_n) {
    i_b = str_byte(s_src, i_i);
    if i_b == 10 {
      i_i += 1;
      i_ln += 1;
      i_col = 1;
    } else if is_space(i_b) {
      i_i += 1;
      i_col += 1;
    } else if i_b == 47 && i_i + 1 < i_n && str_byte(s_src, i_i + 1) == 47 {
      while @bound(2000000) (i_i < i_n && str_byte(s_src, i_i) != 10) {
        i_i += 1;
      }
    } else if i_b == 47 && i_i + 1 < i_n && str_byte(s_src, i_i + 1) == 42 {
      i_i += 2;
      i_col += 2;
      while @bound(2000000) (i_i + 1 < i_n && !(str_byte(s_src, i_i) == 42 && str_byte(s_src, i_i + 1) == 47)) {
        if str_byte(s_src, i_i) == 10 { i_ln += 1; i_col = 1; } else { i_col += 1; }
        i_i += 1;
      }
      if i_i + 1 < i_n { i_i += 2; i_col += 2; }
    } else if i_b == 34 {
      i_scol = i_col;
      i_i += 1;
      i_col += 1;
      i_start = i_i;
      while @bound(2000000) (i_i < i_n && str_byte(s_src, i_i) != 34) {
        if str_byte(s_src, i_i) == 92 && i_i + 1 < i_n {
          i_i += 2;
          i_col += 2;
        } else {
          if str_byte(s_src, i_i) == 10 { i_ln += 1; i_col = 1; } else { i_col += 1; }
          i_i += 1;
        }
      }
      if i_i >= i_n {
        return "Unterminated string literal at line " + str(i_ln);
      }
      tk_push(inout l_tk, 3, i_start, i_i - i_start, i_ln, i_scol);
      i_i += 1;
      i_col += 1;
    } else if i_b == 64 {
      i_start = i_i;
      i_scol = i_col;
      i_i += 1;
      i_col += 1;
      while @bound(2000000) (i_i < i_n && is_alnum(str_byte(s_src, i_i))) {
        i_i += 1;
        i_col += 1;
      }
      tk_push(inout l_tk, 6, i_start, i_i - i_start, i_ln, i_scol);
    } else if is_digit(i_b) {
      i_start = i_i;
      i_scol = i_col;
      b_flt = false;
      if i_b == 48 && i_i + 1 < i_n && (str_byte(s_src, i_i + 1) == 120 || str_byte(s_src, i_i + 1) == 88) {
        i_i += 2;
        i_col += 2;
        while @bound(2000000) (i_i < i_n && (is_hex(str_byte(s_src, i_i)) || str_byte(s_src, i_i) == 95)) {
          i_i += 1;
          i_col += 1;
        }
        tk_push(inout l_tk, 1, i_start, i_i - i_start, i_ln, i_scol);
      } else {
        while @bound(2000000) (i_i < i_n && (is_digit(str_byte(s_src, i_i)) || str_byte(s_src, i_i) == 95)) {
          i_i += 1;
          i_col += 1;
        }
        if i_i + 1 < i_n && str_byte(s_src, i_i) == 46 && is_digit(str_byte(s_src, i_i + 1)) {
          b_flt = true;
          i_i += 1;
          i_col += 1;
          while @bound(2000000) (i_i < i_n && is_digit(str_byte(s_src, i_i))) {
            i_i += 1;
            i_col += 1;
          }
        }
        if i_i < i_n && (str_byte(s_src, i_i) == 101 || str_byte(s_src, i_i) == 69) {
          i_b2 = i_i + 1;
          if i_b2 < i_n && (str_byte(s_src, i_b2) == 43 || str_byte(s_src, i_b2) == 45) { i_b2 += 1; }
          if i_b2 < i_n && is_digit(str_byte(s_src, i_b2)) {
            b_flt = true;
            while @bound(64) (i_b2 < i_n && is_digit(str_byte(s_src, i_b2))) { i_b2 += 1; }
            i_col += i_b2 - i_i;
            i_i = i_b2;
          }
        }
        if !b_flt && i_i < i_n && is_alpha(str_byte(s_src, i_i)) {
          i_b2 = i_i;
          while @bound(2000000) (i_b2 < i_n && is_alpha(str_byte(s_src, i_b2))) { i_b2 += 1; }
          s_suf = str_slice(s_src, i_i, i_b2);
          if s_suf == "B" || s_suf == "KB" || s_suf == "MB" || s_suf == "GB" || s_suf == "KiB" || s_suf == "MiB" || s_suf == "GiB" {
            i_col += i_b2 - i_i;
            i_i = i_b2;
            tk_push(inout l_tk, 7, i_start, i_i - i_start, i_ln, i_scol);
          } else {
            tk_push(inout l_tk, 1, i_start, i_i - i_start, i_ln, i_scol);
          }
        } else {
          if b_flt {
            tk_push(inout l_tk, 2, i_start, i_i - i_start, i_ln, i_scol);
          } else {
            tk_push(inout l_tk, 1, i_start, i_i - i_start, i_ln, i_scol);
          }
        }
      }
    } else if is_alpha(i_b) {
      i_start = i_i;
      i_scol = i_col;
      while @bound(2000000) (i_i < i_n && is_alnum(str_byte(s_src, i_i))) {
        i_i += 1;
        i_col += 1;
      }
      s_w = str_slice(s_src, i_start, i_i);
      if is_keyword_str(s_w) {
        tk_push(inout l_tk, 5, i_start, i_i - i_start, i_ln, i_scol);
      } else {
        tk_push(inout l_tk, 4, i_start, i_i - i_start, i_ln, i_scol);
      }
    } else {
      i_start = i_i;
      i_scol = i_col;
      if i_i + 1 < i_n {
        s_w = str_slice(s_src, i_i, i_i + 2);
        if s_w == "->" || s_w == "=>" || s_w == "|>" || s_w == ".." || s_w == "==" || s_w == "!=" || s_w == "<=" || s_w == ">=" || s_w == "&&" || s_w == "||" || s_w == "+=" || s_w == "-=" || s_w == "*=" || s_w == "/=" || s_w == "%=" {
          tk_push(inout l_tk, 8, i_start, 2, i_ln, i_scol);
          i_i += 2;
          i_col += 2;
        } else {
          tk_push(inout l_tk, 8, i_start, 1, i_ln, i_scol);
          i_i += 1;
          i_col += 1;
        }
      } else {
        tk_push(inout l_tk, 8, i_start, 1, i_ln, i_scol);
        i_i += 1;
        i_col += 1;
      }
    }
  }
  tk_push(inout l_tk, 0, i_n, 0, i_ln, i_col);
  return "";
}

// ============================================================================
// SECTION 3: Arena Pool Helpers & Recursive-Descent Parser
// ============================================================================

fn pool_intern(inout s_pool, in s_txt, inout l_sp) -> i64 {
  i_off = str_len(s_pool);
  s_pool += s_txt;
  l_sp[28] = i_off;
  l_sp[29] = str_len(s_txt);
  return i_off;
}

fn p_str(in s_pool, in i_o, in i_l) -> str {
  if i_l <= 0 { return ""; }
  return str_slice(s_pool, i_o, i_o + i_l);
}

fn cur_k(in l_tk, in l_sp) -> i64 {
  i_p = int(l_sp[0]);
  if i_p * 5 >= l_tk.len() { return 0; }
  return int(l_tk[i_p * 5]);
}

fn cur_s(in s_src, in l_tk, in l_sp) -> str {
  i_p = int(l_sp[0]);
  if i_p * 5 >= l_tk.len() { return ""; }
  i_o = int(l_tk[i_p * 5 + 1]);
  i_l = int(l_tk[i_p * 5 + 2]);
  return str_slice(s_src, i_o, i_o + i_l);
}

fn cur_ln(in l_tk, in l_sp) -> i64 {
  i_p = int(l_sp[0]);
  if i_p * 5 >= l_tk.len() { return 1; }
  return int(l_tk[i_p * 5 + 3]);
}

fn peek_s(in s_src, in l_tk, in l_sp, in i_off) -> str {
  i_p = int(l_sp[0]) + i_off;
  if i_p * 5 >= l_tk.len() { return ""; }
  i_o = int(l_tk[i_p * 5 + 1]);
  i_l = int(l_tk[i_p * 5 + 2]);
  return str_slice(s_src, i_o, i_o + i_l);
}

fn adv(in l_tk, inout l_sp) -> void {
  i_p = int(l_sp[0]);
  if (i_p + 1) * 5 < l_tk.len() {
    l_sp[0] = i_p + 1;
  }
}

fn match_s(in s_src, in l_tk, inout l_sp, in s_want) -> bool {
  if cur_k(in l_tk, in l_sp) != 3 && cur_s(in s_src, in l_tk, in l_sp) == s_want {
    adv(in l_tk, inout l_sp);
    return true;
  }
  return false;
}

fn ty_to_code(in s_t) -> i64 {
  if s_t == "void" { return 0; }
  if s_t == "i64" { return 1; }
  if s_t == "u64" { return 2; }
  if s_t == "f64" { return 3; }
  if s_t == "bool" { return 4; }
  if s_t == "str" { return 5; }
  if s_t == "list" { return 6; }
  if s_t == "vec2" { return 7; }
  if s_t == "vec3" { return 8; }
  if s_t == "vec4" { return 9; }
  if s_t == "quat" { return 10; }
  if s_t == "rgba" { return 11; }
  if s_t == "mat" { return 12; }
  if s_t == "img" { return 13; }
  return 3;
}

fn code_to_ty(in i_c) -> str {
  if i_c == 0 { return "void"; }
  if i_c == 1 { return "i64"; }
  if i_c == 2 { return "u64"; }
  if i_c == 3 { return "f64"; }
  if i_c == 4 { return "bool"; }
  if i_c == 5 { return "str"; }
  if i_c == 6 { return "list"; }
  if i_c == 7 { return "vec2"; }
  if i_c == 8 { return "vec3"; }
  if i_c == 9 { return "vec4"; }
  if i_c == 10 { return "quat"; }
  if i_c == 11 { return "rgba"; }
  if i_c == 12 { return "mat"; }
  if i_c == 13 { return "img"; }
  return "f64";
}

fn op_to_code(in s_op) -> i64 {
  if s_op == "=" { return 0; }
  if s_op == "+=" { return 1; }
  if s_op == "-=" { return 2; }
  if s_op == "*=" { return 3; }
  if s_op == "/=" { return 4; }
  if s_op == "%=" { return 5; }
  return 0;
}

fn code_to_assign_op(in i_op) -> str {
  if i_op == 0 { return "="; }
  if i_op == 1 { return "+="; }
  if i_op == 2 { return "-="; }
  if i_op == 3 { return "*="; }
  if i_op == 4 { return "/="; }
  if i_op == 5 { return "%="; }
  return "=";
}

fn add_diag(
  inout l_diag, inout s_pool, inout l_sp,
  in i_lvl, in s_code, in i_ln, in s_sym, in s_msg, in s_fix, in i_need, in i_cap
) -> void {
  if i_lvl == 0 { l_sp[4] = int(l_sp[4]) + 1; } else { l_sp[5] = int(l_sp[5]) + 1; }
  i_co = str_len(s_pool); s_pool += s_code; i_cl = str_len(s_code);
  i_so = str_len(s_pool); s_pool += s_sym;  i_sl = str_len(s_sym);
  i_mo = str_len(s_pool); s_pool += s_msg;  i_ml = str_len(s_msg);
  i_fo = str_len(s_pool); s_pool += s_fix;  i_fl = str_len(s_fix);
  l_diag.push(i_lvl);
  l_diag.push(i_co); l_diag.push(i_cl);
  l_diag.push(i_ln);
  l_diag.push(i_so); l_diag.push(i_sl);
  l_diag.push(i_mo); l_diag.push(i_ml);
  l_diag.push(i_fo); l_diag.push(i_fl);
  l_diag.push(i_need); l_diag.push(i_cap);
}

fn new_expr(inout l_ex, in i_k, in i_a, in i_b, in i_c, in i_o, in i_l, in f_v, in i_ty, in i_ln) -> i64 {
  i_id = int(l_ex.len() / 9);
  l_ex.push(i_k); l_ex.push(i_a); l_ex.push(i_b); l_ex.push(i_c);
  l_ex.push(i_o); l_ex.push(i_l); l_ex.push(f_v); l_ex.push(i_ty); l_ex.push(i_ln);
  return i_id;
}

fn new_stmt(inout l_st, in i_k, in i_a, in i_b, in i_c, in i_d, in i_e, in i_f, in i_o, in i_l, in i_ln) -> i64 {
  i_id = int(l_st.len() / 12);
  l_st.push(i_k); l_st.push(i_a); l_st.push(i_b); l_st.push(i_c);
  l_st.push(i_d); l_st.push(i_e); l_st.push(i_f); l_st.push(i_o);
  l_st.push(i_l); l_st.push(i_ln); l_st.push(0); l_st.push(0);
  return i_id;
}

fn expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, in s_want) -> bool {
  s_got = "";
  if cur_s(in s_src, in l_tk, in l_sp) == s_want {
    adv(in l_tk, inout l_sp);
    return true;
  }
  if int(l_sp[26]) == 0 {
    i_ln = cur_ln(in l_tk, in l_sp);
    s_got = cur_s(in s_src, in l_tk, in l_sp);
    l_sp[26] = i_ln;
    add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_SYNTAX", i_ln, s_got, "Expected '" + s_want + "' got '" + s_got + "'", "fix_syntax", -1, -1);
  }
  return false;
}

fn parse_hex_int(in s_h) -> i64 {
  i_n = str_len(s_h);
  i_acc = 0;
  i_i = 2;
  i_b = 0;
  i_d = 0;
  while @bound(64) (i_i < i_n) {
    i_b = str_byte(s_h, i_i);
    if i_b != 95 {
      i_d = 0;
      if i_b >= 48 && i_b <= 57 { i_d = i_b - 48; }
      else if i_b >= 65 && i_b <= 70 { i_d = 10 + i_b - 65; }
      else if i_b >= 97 && i_b <= 102 { i_d = 10 + i_b - 97; }
      i_acc = i_acc * 16 + i_d;
    }
    i_i += 1;
  }
  return i_acc;
}

@max_depth(64)
fn parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  return parse_ternary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
}

@max_depth(64)
fn parse_ternary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_cond = parse_pipe_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  i_ln = 0; i_th = 0; i_el = 0; i_as = 0; i_oo = 0;
  if cur_k(in l_tk, in l_sp) == 8 && cur_s(in s_src, in l_tk, in l_sp) == "?" {
    i_ln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    i_th = parse_ternary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
    i_el = parse_ternary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_as = l_aux.len();
    l_aux.push(i_cond);
    l_aux.push(i_th);
    l_aux.push(i_el);
    i_oo = str_len(s_pool); s_pool += "select";
    return new_expr(inout l_ex, 14, i_as, 3, 0, i_oo, 6, 0.0, 0, i_ln);
  }
  return i_cond;
}

@max_depth(64)
fn parse_pipe_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_lhs = parse_or_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  i_ln = 0; i_fo = 0; i_fl = 0; i_mo = 0; i_ml = 0; i_ms_id = 0; i_as = 0; i_ac = 0; i_k = 0;
  s_fn = ""; s_m = "";
  l_pargs[64] = [];
  while @bound(64) (cur_k(in l_tk, in l_sp) == 8 && cur_s(in s_src, in l_tk, in l_sp) == "|>") {
    i_ln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    s_fn = cur_s(in s_src, in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    l_pargs.clear();
    l_pargs.push(i_lhs);
    if match_s(in s_src, in l_tk, inout l_sp, ".") {
      s_m = cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      if match_s(in s_src, in l_tk, inout l_sp, "(") {
        parse_arglist_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_pargs);
      }
      i_fo = str_len(s_pool); s_pool += s_fn; i_fl = str_len(s_fn);
      i_mo = str_len(s_pool); s_pool += s_m; i_ml = str_len(s_m);
      i_ms_id = l_aux.len();
      l_aux.push(i_mo); l_aux.push(i_ml);
      i_as = l_aux.len();
      i_ac = l_pargs.len();
      for i_k in 0..i_ac { l_aux.push(l_pargs[i_k]); }
      i_lhs = new_expr(inout l_ex, 15, i_as, i_ac, i_ms_id, i_fo, i_fl, 0.0, 0, i_ln);
    } else {
      if match_s(in s_src, in l_tk, inout l_sp, "(") {
        parse_arglist_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_pargs);
      }
      i_fo = str_len(s_pool); s_pool += s_fn; i_fl = str_len(s_fn);
      i_as = l_aux.len();
      i_ac = l_pargs.len();
      for i_k in 0..i_ac { l_aux.push(l_pargs[i_k]); }
      i_lhs = new_expr(inout l_ex, 14, i_as, i_ac, 0, i_fo, i_fl, 0.0, 0, i_ln);
    }
  }
  return i_lhs;
}

@max_depth(64)
fn parse_or_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_lhs = parse_and_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  s_op = "";
  i_ln = 0;
  i_rhs = 0;
  i_oo = 0;
  i_ol = 0;
  while @bound(256) (cur_k(in l_tk, in l_sp) == 8 && cur_s(in s_src, in l_tk, in l_sp) == "||") {
    s_op = cur_s(in s_src, in l_tk, in l_sp);
    i_ln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    i_rhs = parse_and_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_oo = str_len(s_pool); s_pool += s_op; i_ol = str_len(s_op);
    i_lhs = new_expr(inout l_ex, 6, i_lhs, i_rhs, 0, i_oo, i_ol, 0.0, 4, i_ln);
  }
  return i_lhs;
}

@max_depth(64)
fn parse_and_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_lhs = parse_eq_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  s_op = "";
  i_ln = 0;
  i_rhs = 0;
  i_oo = 0;
  i_ol = 0;
  while @bound(256) (cur_k(in l_tk, in l_sp) == 8 && cur_s(in s_src, in l_tk, in l_sp) == "&&") {
    s_op = cur_s(in s_src, in l_tk, in l_sp);
    i_ln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    i_rhs = parse_eq_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_oo = str_len(s_pool); s_pool += s_op; i_ol = str_len(s_op);
    i_lhs = new_expr(inout l_ex, 6, i_lhs, i_rhs, 0, i_oo, i_ol, 0.0, 4, i_ln);
  }
  return i_lhs;
}

@max_depth(64)
fn parse_eq_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_lhs = parse_cmp_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  s_op = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = 0;
  i_rhs = 0;
  i_oo = 0;
  i_ol = 0;
  while @bound(256) (cur_k(in l_tk, in l_sp) == 8 && (s_op == "==" || s_op == "!=")) {
    i_ln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    i_rhs = parse_cmp_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_oo = str_len(s_pool); s_pool += s_op; i_ol = str_len(s_op);
    i_lhs = new_expr(inout l_ex, 6, i_lhs, i_rhs, 0, i_oo, i_ol, 0.0, 4, i_ln);
    s_op = cur_s(in s_src, in l_tk, in l_sp);
  }
  return i_lhs;
}

@max_depth(64)
fn parse_cmp_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_lhs = parse_add_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  s_op = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = 0;
  i_rhs = 0;
  i_oo = 0;
  i_ol = 0;
  while @bound(256) (cur_k(in l_tk, in l_sp) == 8 && (s_op == "<" || s_op == "<=" || s_op == ">" || s_op == ">=")) {
    i_ln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    i_rhs = parse_add_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_oo = str_len(s_pool); s_pool += s_op; i_ol = str_len(s_op);
    i_lhs = new_expr(inout l_ex, 6, i_lhs, i_rhs, 0, i_oo, i_ol, 0.0, 4, i_ln);
    s_op = cur_s(in s_src, in l_tk, in l_sp);
  }
  return i_lhs;
}

@max_depth(64)
fn parse_add_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_lhs = parse_mul_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  s_op = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = 0;
  i_rhs = 0;
  i_oo = 0;
  i_ol = 0;
  while @bound(256) (cur_k(in l_tk, in l_sp) == 8 && (s_op == "+" || s_op == "-")) {
    i_ln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    i_rhs = parse_mul_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_oo = str_len(s_pool); s_pool += s_op; i_ol = str_len(s_op);
    i_lhs = new_expr(inout l_ex, 6, i_lhs, i_rhs, 0, i_oo, i_ol, 0.0, 0, i_ln);
    s_op = cur_s(in s_src, in l_tk, in l_sp);
  }
  return i_lhs;
}

@max_depth(64)
fn parse_mul_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_lhs = parse_unary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  s_op = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = 0;
  i_rhs = 0;
  i_oo = 0;
  i_ol = 0;
  while @bound(256) (cur_k(in l_tk, in l_sp) == 8 && (s_op == "*" || s_op == "/" || s_op == "%")) {
    i_ln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    i_rhs = parse_unary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_oo = str_len(s_pool); s_pool += s_op; i_ol = str_len(s_op);
    i_lhs = new_expr(inout l_ex, 6, i_lhs, i_rhs, 0, i_oo, i_ol, 0.0, 0, i_ln);
    s_op = cur_s(in s_src, in l_tk, in l_sp);
  }
  return i_lhs;
}

@max_depth(64)
fn parse_unary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  s_op = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = cur_ln(in l_tk, in l_sp);
  i_oo = 0;
  i_op = 0;
  if cur_k(in l_tk, in l_sp) == 8 && (s_op == "-" || s_op == "!") {
    adv(in l_tk, inout l_sp);
    i_op = parse_unary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_oo = str_len(s_pool); s_pool += s_op;
    return new_expr(inout l_ex, 7, i_op, 0, 0, i_oo, 1, 0.0, 0, i_ln);
  }
  return parse_postfix_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
}

@max_depth(64)
fn parse_arglist_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_tmp_ids) -> void {
  s_cur = "";
  i_e = 0;
  while @bound(256) (cur_k(in l_tk, in l_sp) != 0 && !(cur_k(in l_tk, in l_sp) == 8 && cur_s(in s_src, in l_tk, in l_sp) == ")")) {
    s_cur = cur_s(in s_src, in l_tk, in l_sp);
    if cur_k(in l_tk, in l_sp) == 5 && (s_cur == "in" || s_cur == "out" || s_cur == "inout" || s_cur == "move") {
      adv(in l_tk, inout l_sp);
    }
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    l_tmp_ids.push(i_e);
    if !match_s(in s_src, in l_tk, inout l_sp, ",") {
      break;
    }
  }
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
}

@max_depth(64)
fn parse_postfix_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_node = parse_primary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  s_c = "";
  s_m = "";
  i_ln = 0;
  i_e1 = 0;
  i_e2 = 0;
  i_to = 0;
  i_tl = 0;
  i_mo = 0;
  i_ml = 0;
  i_ms_id = 0;
  i_as = 0;
  i_ac = 0;
  i_k = 0;
  l_args[64] = [];

  while @bound(64) (true) {
    s_c = cur_s(in s_src, in l_tk, in l_sp);
    if cur_k(in l_tk, in l_sp) == 8 && s_c == "." {
      adv(in l_tk, inout l_sp);
      s_m = cur_s(in s_src, in l_tk, in l_sp);
      i_ln = cur_ln(in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      if match_s(in s_src, in l_tk, inout l_sp, "(") {
        l_args.clear();
        parse_arglist_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_args);
        i_to = int(l_ex[i_node * 9 + 4]);
        i_tl = int(l_ex[i_node * 9 + 5]);
        i_mo = str_len(s_pool); s_pool += s_m; i_ml = str_len(s_m);
        i_ms_id = l_aux.len();
        l_aux.push(i_mo);
        l_aux.push(i_ml);
        i_as = l_aux.len();
        i_ac = l_args.len();
        for i_k in 0..i_ac { l_aux.push(l_args[i_k]); }
        i_node = new_expr(inout l_ex, 15, i_as, i_ac, i_ms_id, i_to, i_tl, 0.0, 0, i_ln);
      } else {
        i_mo = str_len(s_pool); s_pool += s_m; i_ml = str_len(s_m);
        i_node = new_expr(inout l_ex, 16, i_node, 0, 0, i_mo, i_ml, 0.0, 0, i_ln);
      }
    } else if cur_k(in l_tk, in l_sp) == 8 && s_c == "[" {
      adv(in l_tk, inout l_sp);
      i_e1 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
      if match_s(in s_src, in l_tk, inout l_sp, "..") {
        i_e2 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
        i_ln = cur_ln(in l_tk, in l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
        i_node = new_expr(inout l_ex, 13, i_node, i_e1, i_e2, 0, 0, 0.0, 6, i_ln);
      } else if match_s(in s_src, in l_tk, inout l_sp, ",") {
        i_e2 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
        i_ln = cur_ln(in l_tk, in l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
        i_node = new_expr(inout l_ex, 12, i_node, i_e1, i_e2, 0, 0, 0.0, 3, i_ln);
      } else {
        i_ln = cur_ln(in l_tk, in l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
        i_node = new_expr(inout l_ex, 12, i_node, i_e1, -1, 0, 0, 0.0, 3, i_ln);
      }
    } else {
      break;
    }
  }
  return i_node;
}

@max_depth(64)
fn parse_primary_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  i_k = cur_k(in l_tk, in l_sp);
  s_t = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = cur_ln(in l_tk, in l_sp);
  i_o = 0;
  i_l = 0;
  i_e = 0;
  i_e2 = 0;
  i_e3 = -1;
  i_as = 0;
  i_ac = 0;
  i_m = 0;
  f_v = 0.0;
  s_u = "";
  l_items[64] = [];

  if i_k == 1 {
    adv(in l_tk, inout l_sp);
    if str_starts_with(s_t, "0x") || str_starts_with(s_t, "0X") {
      f_v = float(parse_hex_int(in s_t));
    } else {
      f_v = float(str_to_int(str_replace(s_t, "_", "")));
    }
    return new_expr(inout l_ex, 1, 0, 0, 0, 0, 0, f_v, 1, i_ln);
  }
  if i_k == 2 {
    adv(in l_tk, inout l_sp);
    return new_expr(inout l_ex, 2, 0, 0, 0, 0, 0, str_to_float(s_t), 3, i_ln);
  }
  if i_k == 3 {
    adv(in l_tk, inout l_sp);
    s_u = unescape_tok_str(in s_t);
    i_o = str_len(s_pool); s_pool += s_u; i_l = str_len(s_u);
    return new_expr(inout l_ex, 4, 0, 0, 0, i_o, i_l, 0.0, 5, i_ln);
  }
  if i_k != 3 && (s_t == "true" || s_t == "false") {
    adv(in l_tk, inout l_sp);
    f_v = 0.0;
    if s_t == "true" { f_v = 1.0; }
    return new_expr(inout l_ex, 3, 0, 0, 0, 0, 0, f_v, 4, i_ln);
  }
  if i_k != 3 && (s_t == "@pipe" || s_t == "pipe") {
    adv(in l_tk, inout l_sp);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    return new_expr(inout l_ex, 8, i_e, 0, 0, 0, 0, 0.0, 0, i_ln);
  }
  if i_k != 3 && s_t == "region" {
    i_rs = parse_region_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, in "", in false);
    return new_expr(inout l_ex, 17, int(l_st[i_rs * 12 + 1]), int(l_st[i_rs * 12 + 2]), int(l_st[i_rs * 12 + 3]), 0, 0, float(int(l_st[i_rs * 12 + 4])), 0, i_ln);
  }
  if i_k == 8 && s_t == "[" {
    adv(in l_tk, inout l_sp);
    l_items.clear();
    while @bound(256) (cur_k(in l_tk, in l_sp) != 0 && !(cur_k(in l_tk, in l_sp) == 8 && cur_s(in s_src, in l_tk, in l_sp) == "]")) {
      l_items.push(parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool));
      if !match_s(in s_src, in l_tk, inout l_sp, ",") { break; }
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
    i_as = l_aux.len();
    i_ac = l_items.len();
    for i_m in 0..i_ac { l_aux.push(l_items[i_m]); }
    return new_expr(inout l_ex, 9, i_as, i_ac, 0, 0, 0, 0.0, 6, i_ln);
  }
  if i_k == 8 && s_t == "(" {
    adv(in l_tk, inout l_sp);
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    return i_e;
  }
  if i_k != 3 && s_t == "mat" && peek_s(in s_src, in l_tk, in l_sp, 1) == "(" {
    adv(in l_tk, inout l_sp);
    adv(in l_tk, inout l_sp);
    l_items.clear();
    parse_arglist_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_items);
    i_e = 0; i_e2 = 0; i_e3 = -1;
    if l_items.len() >= 1 { i_e = int(l_items[0]); }
    if l_items.len() >= 2 { i_e2 = int(l_items[1]); }
    if l_items.len() >= 3 { i_e3 = int(l_items[2]); }
    return new_expr(inout l_ex, 11, i_e, i_e2, i_e3, 0, 0, 0.0, 12, i_ln);
  }
  if i_k != 3 && s_t == "vec" && peek_s(in s_src, in l_tk, in l_sp, 1) == "(" {
    adv(in l_tk, inout l_sp);
    adv(in l_tk, inout l_sp);
    l_items.clear();
    parse_arglist_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_items);
    i_as = l_aux.len();
    i_ac = l_items.len();
    for i_m in 0..i_ac { l_aux.push(l_items[i_m]); }
    return new_expr(inout l_ex, 10, i_as, i_ac, 0, 0, 0, 0.0, 9, i_ln);
  }
  if (i_k == 4 || ((s_t == "vec2" || s_t == "vec3" || s_t == "vec4" || s_t == "quat" || s_t == "rgba" || s_t == "img" || s_t == "step" || s_t == "str") && peek_s(in s_src, in l_tk, in l_sp, 1) == "(")) {
    adv(in l_tk, inout l_sp);
    i_o = str_len(s_pool); s_pool += s_t; i_l = str_len(s_t);
    if match_s(in s_src, in l_tk, inout l_sp, "(") {
      if str_starts_with(s_t, "win_") { l_sp[27] = 1; }
      if str_starts_with(s_t, "game_") { l_sp[33] = 1; }
      l_items.clear();
      parse_arglist_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_items);
      i_as = l_aux.len();
      i_ac = l_items.len();
      for i_m in 0..i_ac { l_aux.push(l_items[i_m]); }
      return new_expr(inout l_ex, 14, i_as, i_ac, 0, i_o, i_l, 0.0, 0, i_ln);
    }
    return new_expr(inout l_ex, 5, 0, 0, 0, i_o, i_l, 0.0, 0, i_ln);
  }
  if int(l_sp[26]) == 0 {
    l_sp[26] = i_ln;
    add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_SYNTAX", i_ln, s_t, "Unexpected token '" + s_t + "' in expression", "fix_syntax_at_line", -1, -1);
  }
  adv(in l_tk, inout l_sp);
  return new_expr(inout l_ex, 1, 0, 0, 0, 0, 0, 0.0, 1, i_ln);
}

fn mode_to_code(in s_m) -> i64 {
  if s_m == "in" { return 0; }
  if s_m == "out" { return 1; }
  if s_m == "inout" { return 2; }
  if s_m == "move" { return 3; }
  if s_m == "reduce" { return 4; }
  return 0;
}

fn code_to_mode(in i_m) -> str {
  if i_m == 0 { return "in"; }
  if i_m == 1 { return "out"; }
  if i_m == 2 { return "inout"; }
  if i_m == 3 { return "move"; }
  if i_m == 4 { return "reduce"; }
  return "in";
}

fn pack_stack_tag(in s_stk, inout s_pool) -> i64 {
  if str_len(s_stk) == 0 { return 0; }
  i_o = str_len(s_pool);
  s_pool += s_stk;
  return (i_o + 1) * 1000 + str_len(s_stk);
}

@max_depth(64)
fn parse_stmt_multi(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_out_ids) -> void {
  i_off = 0;
  b_let = false;
  if cur_s(in s_src, in l_tk, in l_sp) == "let" {
    b_let = true;
    i_off = 1;
  }
  i_ln = cur_ln(in l_tk, in l_sp);
  i_k = 0;
  i_flags = 0;
  i_op = 0;
  i_o = 0;
  i_l = 0;
  i_eid = 0;
  i_sid = 0;
  i_stag = 0;
  b_valid = false;
  s_nx = "";
  s_stk = "";
  l_names[32] = [];
  l_vals[32] = [];
  if peek_s(in s_src, in l_tk, in l_sp, i_off + 1) == "," {
    i_k = i_off + 1;
    b_valid = true;
    while @bound(32) (peek_s(in s_src, in l_tk, in l_sp, i_k) == ",") {
      i_k += 2;
    }
    s_nx = peek_s(in s_src, in l_tk, in l_sp, i_k);
    if b_valid && (s_nx == "=" || s_nx == "+=" || s_nx == "-=" || s_nx == "*=" || s_nx == "/=" || s_nx == "%=" || s_nx == "@cache" || s_nx == "@shared" || s_nx == "@stack") {
      if b_let { adv(in l_tk, inout l_sp); i_flags = 4; }
      l_names.push(str_len(s_pool)); l_names.push(str_len(cur_s(in s_src, in l_tk, in l_sp)));
      s_pool += cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      while @bound(32) (match_s(in s_src, in l_tk, inout l_sp, ",")) {
        l_names.push(str_len(s_pool)); l_names.push(str_len(cur_s(in s_src, in l_tk, in l_sp)));
        s_pool += cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
      }
      while @bound(8) (cur_k(in l_tk, in l_sp) == 6) {
        s_nx = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        if s_nx == "@cache" { i_flags = i_flags + 1; }
        else if s_nx == "@shared" { i_flags = i_flags + 2; }
        else if s_nx == "@stack" {
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
          s_stk = cur_s(in s_src, in l_tk, in l_sp);
          adv(in l_tk, inout l_sp);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
        }
      }
      i_stag = pack_stack_tag(in s_stk, inout s_pool);
      i_op = op_to_code(in cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      l_vals.push(parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool));
      while @bound(32) (match_s(in s_src, in l_tk, inout l_sp, ",")) {
        l_vals.push(parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool));
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
      for i_k in 0..(l_names.len() / 2) {
        i_o = int(l_names[i_k * 2]);
        i_l = int(l_names[i_k * 2 + 1]);
        if l_vals.len() == 1 { i_eid = int(l_vals[0]); } else if i_k < l_vals.len() { i_eid = int(l_vals[i_k]); } else { i_eid = int(l_vals[0]); }
        i_sid = new_stmt(inout l_st, 1, i_op, i_eid, -1, -1, i_flags, 0, i_o, i_l, i_ln);
        l_st[i_sid * 12 + 10] = i_stag;
        l_out_ids.push(i_sid);
      }
      return;
    }
  }
  i_sid = parse_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  if i_sid >= 0 { l_out_ids.push(i_sid); }
}

@max_depth(64)
fn parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_res_rng) -> void {
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "{");
  l_stmts[512] = [];
  i_k = 0;
  while @bound(2048) (cur_s(in s_src, in l_tk, in l_sp) != "}" && cur_k(in l_tk, in l_sp) != 0) {
    parse_stmt_multi(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_stmts);
    if int(l_sp[26]) > 0 { break; }
  }
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "}");
  i_as = l_aux.len();
  i_ac = l_stmts.len();
  for i_k in 0..i_ac { l_aux.push(l_stmts[i_k]); }
  l_res_rng.clear();
  l_res_rng.push(i_as);
  l_res_rng.push(i_ac);
}

@max_depth(64)
fn parse_region_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, in s_target, in b_is_let) -> i64 {
  i_ln = cur_ln(in l_tk, in l_sp);
  adv(in l_tk, inout l_sp);
  i_cb = -1;
  i_wipe = 1;
  i_sid = 0;
  s_d = "";
  s_stk = "";
  while @bound(16) (cur_k(in l_tk, in l_sp) == 6) {
    s_d = cur_s(in s_src, in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    if s_d == "@cache" {
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      i_cb = parse_size_lit(in cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    } else if s_d == "@stack" {
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      s_stk = cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    } else if s_d == "@wipe" {
      i_wipe = 1;
    }
  }
  l_rng[4] = [];
  parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng);
  i_to = str_len(s_pool); s_pool += s_target; i_tl = str_len(s_target);
  i_sid = new_stmt(inout l_st, 5, int(l_rng[0]), int(l_rng[1]), i_cb, i_wipe, 0, 0, i_to, i_tl, i_ln);
  l_st[i_sid * 12 + 10] = pack_stack_tag(in s_stk, inout s_pool);
  return i_sid;
}

fn parse_par_call_one(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  if cur_s(in s_src, in l_tk, in l_sp) == "functio" {
    adv(in l_tk, inout l_sp);
  }
  s_callee = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = cur_ln(in l_tk, in l_sp);
  adv(in l_tk, inout l_sp);
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
  l_ta[64] = [];
  s_m = "";
  i_mc = 0;
  i_rop = 0;
  s_rop = "";
  i_ex = 0;
  while @bound(64) (cur_s(in s_src, in l_tk, in l_sp) != ")" && cur_k(in l_tk, in l_sp) != 0) {
    s_m = cur_s(in s_src, in l_tk, in l_sp);
    i_mc = 0;
    i_rop = 0;
    if s_m == "in" || s_m == "out" || s_m == "inout" || s_m == "move" || s_m == "reduce" {
      i_mc = mode_to_code(in s_m);
      adv(in l_tk, inout l_sp);
      if s_m == "reduce" && match_s(in s_src, in l_tk, inout l_sp, "(") {
        s_rop = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        if s_rop == "*" { i_rop = 1; }
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      }
    }
    i_ex = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    l_ta.push(i_mc);
    l_ta.push(i_ex);
    l_ta.push(i_rop);
    if !match_s(in s_src, in l_tk, inout l_sp, ",") { break; }
  }
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
  i_co = str_len(s_pool); s_pool += s_callee; i_cl = str_len(s_callee);
  i_as = l_aux.len();
  i_ac = l_ta.len() / 3;
  l_aux.push(i_co);
  l_aux.push(i_cl);
  l_aux.push(i_ac);
  l_aux.push(i_ln);
  i_k = 0;
  for i_k in 0..l_ta.len() { l_aux.push(l_ta[i_k]); }
  return i_as;
}

@max_depth(64)
fn parse_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool) -> i64 {
  s_t = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = cur_ln(in l_tk, in l_sp);
  i_e = 0;
  i_e2 = -1;
  i_e3 = 0;
  i_s = 0;
  i_k = 0;
  i_cap1 = -1;
  i_cap2 = -1;
  i_flags = 0;
  i_ex_ty = 0;
  i_op = 0;
  i_bnd = 10000;
  i_o = 0;
  i_l = 0;
  b_let = false;
  s_name = "";
  s_op = "";
  s_nx = "";
  s_m = "";
  l_rng1[4] = [];
  l_rng2[4] = [];
  l_items[128] = [];

  if match_s(in s_src, in l_tk, inout l_sp, ";") { return -1; }

  if s_t == "return" {
    adv(in l_tk, inout l_sp);
    if cur_s(in s_src, in l_tk, in l_sp) != ";" {
      i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    } else {
      i_e = -1;
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    return new_stmt(inout l_st, 13, i_e, 0, 0, 0, 0, 0, 0, 0, i_ln);
  }
  if s_t == "yield" {
    adv(in l_tk, inout l_sp);
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    return new_stmt(inout l_st, 14, i_e, 0, 0, 0, 0, 0, 0, 0, i_ln);
  }
  if s_t == "break" {
    adv(in l_tk, inout l_sp);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    return new_stmt(inout l_st, 15, 0, 0, 0, 0, 0, 0, 0, 0, i_ln);
  }
  if s_t == "continue" {
    adv(in l_tk, inout l_sp);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    return new_stmt(inout l_st, 16, 0, 0, 0, 0, 0, 0, 0, 0, i_ln);
  }
  if s_t == "if" {
    adv(in l_tk, inout l_sp);
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng1);
    l_rng2.clear(); l_rng2.push(0); l_rng2.push(0);
    if match_s(in s_src, in l_tk, inout l_sp, "else") {
      if cur_s(in s_src, in l_tk, in l_sp) == "if" {
        i_s = parse_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
        l_rng2.clear();
        l_rng2.push(l_aux.len());
        l_rng2.push(1);
        l_aux.push(i_s);
      } else {
        parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng2);
      }
    }
    return new_stmt(inout l_st, 10, i_e, int(l_rng1[0]), int(l_rng1[1]), int(l_rng2[0]), int(l_rng2[1]), 0, 0, 0, i_ln);
  }
  if s_t == "switch" {
    adv(in l_tk, inout l_sp);
    i_k = 0;
    i_cap1 = 4;
    if cur_s(in s_src, in l_tk, in l_sp) == "@call" {
      adv(in l_tk, inout l_sp);
      i_k = 1;
      l_sp[58] = 1;
      if match_s(in s_src, in l_tk, inout l_sp, "(") {
        i_cap1 = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
        if i_cap1 < 1 { i_cap1 = 1; } else if i_cap1 > 63 { i_cap1 = 63; }
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      }
    } else if cur_s(in s_src, in l_tk, in l_sp) == "@bit" {
      adv(in l_tk, inout l_sp);
      i_k = 2;
      if match_s(in s_src, in l_tk, inout l_sp, "(") {
        i_cap1 = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      }
    }
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "{");
    l_items.clear();
    i_e2 = 0; i_e3 = 0;
    while @bound(256) (cur_s(in s_src, in l_tk, in l_sp) != "}" && cur_k(in l_tk, in l_sp) != 0) {
      s_nx = cur_s(in s_src, in l_tk, in l_sp);
      if s_nx == "case" {
        adv(in l_tk, inout l_sp);
        l_rng1.clear();
        b_let = true;
        while @bound(32) (b_let) {
          i_op = 1;
          if match_s(in s_src, in l_tk, inout l_sp, "-") { i_op = -1; }
          s_m = cur_s(in s_src, in l_tk, in l_sp);
          if str_starts_with(s_m, "0x") || str_starts_with(s_m, "0X") { i_o = parse_hex_int(in s_m) * i_op; }
          else { i_o = str_to_int(s_m) * i_op; }
          adv(in l_tk, inout l_sp);
          i_l = 0; i_flags = 0;
          if match_s(in s_src, in l_tk, inout l_sp, "..") {
            i_flags = 1;
            i_op = 1;
            if match_s(in s_src, in l_tk, inout l_sp, "-") { i_op = -1; }
            s_m = cur_s(in s_src, in l_tk, in l_sp);
            if str_starts_with(s_m, "0x") || str_starts_with(s_m, "0X") { i_l = parse_hex_int(in s_m) * i_op; }
            else { i_l = str_to_int(s_m) * i_op; }
            adv(in l_tk, inout l_sp);
          }
          l_rng1.push(i_o); l_rng1.push(i_l); l_rng1.push(i_flags);
          b_let = match_s(in s_src, in l_tk, inout l_sp, ",");
        }
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "=>");
        i_o = l_aux.len();
        for i_ex_ty in 0..l_rng1.len() { l_aux.push(l_rng1[i_ex_ty]); }
        i_cap2 = int(l_rng1.len() / 3);
        if cur_s(in s_src, in l_tk, in l_sp) == "{" {
          parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng2);
          match_s(in s_src, in l_tk, inout l_sp, ";");
        } else {
          i_s = parse_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
          l_rng2.clear(); l_rng2.push(l_aux.len()); l_rng2.push(1);
          l_aux.push(i_s);
          match_s(in s_src, in l_tk, inout l_sp, ";");
        }
        l_items.push(i_o); l_items.push(i_cap2); l_items.push(int(l_rng2[0])); l_items.push(int(l_rng2[1]));
      } else if s_nx == "default" {
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "=>");
        if cur_s(in s_src, in l_tk, in l_sp) == "{" {
          parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng2);
          match_s(in s_src, in l_tk, inout l_sp, ";");
        } else {
          i_s = parse_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
          l_rng2.clear(); l_rng2.push(l_aux.len()); l_rng2.push(1);
          l_aux.push(i_s);
          match_s(in s_src, in l_tk, inout l_sp, ";");
        }
        i_e2 = int(l_rng2[0]); i_e3 = int(l_rng2[1]);
      } else {
        adv(in l_tk, inout l_sp);
      }
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "}");
    match_s(in s_src, in l_tk, inout l_sp, ";");
    i_o = l_aux.len();
    for i_ex_ty in 0..l_items.len() { l_aux.push(l_items[i_ex_ty]); }
    return new_stmt(inout l_st, 20, i_e, i_k, i_cap1, i_o, i_e2, i_e3, int(l_items.len() / 4), 0, i_ln);
  }
  if s_t == "for" {
    adv(in l_tk, inout l_sp);
    s_name = cur_s(in s_src, in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "in");
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "..");
    i_e2 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_e3 = -1;
    if match_s(in s_src, in l_tk, inout l_sp, "step") {
      i_e3 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    }
    parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng1);
    i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
    return new_stmt(inout l_st, 11, i_e, i_e2, i_e3, int(l_rng1[0]), int(l_rng1[1]), 0, i_cap1, i_cap2, i_ln);
  }
  if s_t == "while" {
    adv(in l_tk, inout l_sp);
    i_bnd = 10000;
    if cur_s(in s_src, in l_tk, in l_sp) == "@bound" {
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      i_bnd = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    }
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng1);
    return new_stmt(inout l_st, 12, i_e, i_bnd, int(l_rng1[0]), int(l_rng1[1]), 0, 0, 0, 0, i_ln);
  }
  if s_t == "region" {
    return parse_region_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, in "", in false);
  }
  if s_t == "clear" {
    adv(in l_tk, inout l_sp);
    l_items.clear();
    while @bound(128) (cur_s(in s_src, in l_tk, in l_sp) != ";" && cur_k(in l_tk, in l_sp) != 0) {
      if match_s(in s_src, in l_tk, inout l_sp, ",") { }
      else if cur_s(in s_src, in l_tk, in l_sp) == "@stack" {
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
        s_name = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
        i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
        l_items.push(8); l_items.push(i_cap1); l_items.push(i_cap2); l_items.push(0); l_items.push(0);
      } else if cur_s(in s_src, in l_tk, in l_sp) == "*" {
        adv(in l_tk, inout l_sp);
        s_name = "*" + cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        if cur_s(in s_src, in l_tk, in l_sp) == "*" { adv(in l_tk, inout l_sp); s_name += "*"; }
        i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
        l_items.push(2); l_items.push(i_cap1); l_items.push(i_cap2); l_items.push(0); l_items.push(0);
      } else {
        s_name = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        if cur_s(in s_src, in l_tk, in l_sp) == "*" {
          adv(in l_tk, inout l_sp);
          s_name += "*";
          i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
          l_items.push(2); l_items.push(i_cap1); l_items.push(i_cap2); l_items.push(0); l_items.push(0);
        } else if match_s(in s_src, in l_tk, inout l_sp, "[") {
          i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "..");
          i_e2 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
          i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
          if int(l_ex[i_e * 9]) == 1 && int(l_ex[i_e2 * 9]) == 1 && (str_starts_with(s_name, "i_") || str_starts_with(s_name, "f_") || str_starts_with(s_name, "u_") || str_starts_with(s_name, "v_") || str_starts_with(s_name, "w_") || str_starts_with(s_name, "p_")) {
            // Scalar numbered range i_buf[1..3] (kind 3) vs list slice l_x[0..2] (kind 4)
            l_items.push(3); l_items.push(i_cap1); l_items.push(i_cap2); l_items.push(i_e); l_items.push(i_e2);
          } else {
            l_items.push(4); l_items.push(i_cap1); l_items.push(i_cap2); l_items.push(i_e); l_items.push(i_e2);
          }
        } else if match_s(in s_src, in l_tk, inout l_sp, ".") {
          s_m = cur_s(in s_src, in l_tk, in l_sp);
          adv(in l_tk, inout l_sp);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
          i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
          i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
          i_op = 5;
          if s_m == "tail" { i_op = 5; } else if s_m == "head" { i_op = 6; } else { i_op = 7; }
          l_items.push(i_op); l_items.push(i_cap1); l_items.push(i_cap2); l_items.push(i_e); l_items.push(0);
        } else {
          i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
          l_items.push(1); l_items.push(i_cap1); l_items.push(i_cap2); l_items.push(0); l_items.push(0);
        }
      }
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    i_e = l_aux.len();
    i_e2 = int(l_items.len() / 5);
    for i_k in 0..l_items.len() { l_aux.push(l_items[i_k]); }
    return new_stmt(inout l_st, 3, i_e, i_e2, 0, 0, 0, 0, 0, 0, i_ln);
  }
  if s_t == "pin" || s_t == "prefetch" || s_t == "flush" || s_t == "evict" || s_t == "unpin" {
    adv(in l_tk, inout l_sp);
    i_op = 0;
    if s_t == "prefetch" { i_op = 1; } else if s_t == "flush" { i_op = 2; } else if s_t == "evict" || s_t == "unpin" { i_op = 3; }
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    i_e2 = -1;
    if match_s(in s_src, in l_tk, inout l_sp, "->") {
      if cur_s(in s_src, in l_tk, in l_sp) == "@cache" { adv(in l_tk, inout l_sp); }
      if match_s(in s_src, in l_tk, inout l_sp, "[") {
        i_e2 = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
      }
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    return new_stmt(inout l_st, 4, i_op, i_e, i_e2, 0, 0, 0, 0, 0, i_ln);
  }
  if s_t == "par" {
    adv(in l_tk, inout l_sp);
    if match_s(in s_src, in l_tk, inout l_sp, "over") {
      s_name = cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "chunk");
      i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "as");
      s_nx = cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      s_m = "";
      if match_s(in s_src, in l_tk, inout l_sp, "->") {
        if cur_s(in s_src, in l_tk, in l_sp) == "out" { adv(in l_tk, inout l_sp); }
        s_m = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
      }
      parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng1);
      i_cap1 = str_len(s_pool); s_pool += s_nx; i_cap2 = str_len(s_nx);
      i_op = str_len(s_pool); s_pool += s_m;
      return new_stmt(inout l_st, 18, str_len(s_pool), 0, i_e, int(l_rng1[0]), int(l_rng1[1]), i_op, i_cap1, i_cap2, i_ln);
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "{");
    l_items.clear();
    while @bound(64) (cur_s(in s_src, in l_tk, in l_sp) != "}" && cur_k(in l_tk, in l_sp) != 0) {
      i_s = parse_par_call_one(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
      l_items.push(i_s);
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "}");
    i_e = l_aux.len();
    i_e2 = l_items.len();
    for i_k in 0..i_e2 { l_aux.push(l_items[i_k]); }
    return new_stmt(inout l_st, 6, i_e, i_e2, 0, 0, 0, 0, 0, 0, i_ln);
  }
  if s_t == "join" {
    adv(in l_tk, inout l_sp);
    l_items.clear();
    while @bound(64) (cur_s(in s_src, in l_tk, in l_sp) != ";" && cur_k(in l_tk, in l_sp) != 0) {
      s_name = cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
      l_items.push(i_cap1); l_items.push(i_cap2);
      if !match_s(in s_src, in l_tk, inout l_sp, ",") { break; }
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    i_e = l_aux.len();
    for i_k in 0..l_items.len() { l_aux.push(l_items[i_k]); }
    return new_stmt(inout l_st, 8, i_e, int(l_items.len() / 2), 0, 0, 0, 0, 0, 0, i_ln);
  }
  if s_t == "dispatch" && peek_s(in s_src, in l_tk, in l_sp, 1) == "(" {
    adv(in l_tk, inout l_sp);
    adv(in l_tk, inout l_sp);
    s_name = cur_s(in s_src, in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ",");
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ",");
    i_e2 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    l_items.clear();
    while @bound(64) (match_s(in s_src, in l_tk, inout l_sp, ",")) {
      s_m = cur_s(in s_src, in l_tk, in l_sp);
      i_op = 0;
      if s_m == "in" || s_m == "out" || s_m == "inout" || s_m == "move" {
        i_op = mode_to_code(in s_m);
        adv(in l_tk, inout l_sp);
      }
      i_e3 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
      l_items.push(i_op);
      l_items.push(i_e3);
    }
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
    i_s = l_aux.len();
    for i_k in 0..l_items.len() { l_aux.push(l_items[i_k]); }
    return new_stmt(inout l_st, 9, i_e, i_e2, i_s, int(l_items.len() / 2), 0, 0, i_cap1, i_cap2, i_ln);
  }

  // Variable declaration / assignment / index assignment / expression statement
  b_let = match_s(in s_src, in l_tk, inout l_sp, "let");
  if b_let || (cur_k(in l_tk, in l_sp) == 4 && (peek_s(in s_src, in l_tk, in l_sp, 1) == "=" || peek_s(in s_src, in l_tk, in l_sp, 1) == "+=" || peek_s(in s_src, in l_tk, in l_sp, 1) == "-=" || peek_s(in s_src, in l_tk, in l_sp, 1) == "*=" || peek_s(in s_src, in l_tk, in l_sp, 1) == "/=" || peek_s(in s_src, in l_tk, in l_sp, 1) == "%=" || peek_s(in s_src, in l_tk, in l_sp, 1) == "[" || peek_s(in s_src, in l_tk, in l_sp, 1) == ":" || peek_s(in s_src, in l_tk, in l_sp, 1) == "@cache" || peek_s(in s_src, in l_tk, in l_sp, 1) == "@shared" || peek_s(in s_src, in l_tk, in l_sp, 1) == "@stack")) {
    s_name = cur_s(in s_src, in l_tk, in l_sp);
    s_nx = peek_s(in s_src, in l_tk, in l_sp, 1);
    if !b_let && s_nx == "[" {
      // Check if index assignment vs bounded var declaration ([N] @cache/@shared/@stack/=)
      i_op = 1;
      i_k = 0;
      i_s = 1;
      while @bound(128) (i_s > 0 && int(l_sp[0]) + i_op < l_tk.len() / 5) {
        s_m = peek_s(in s_src, in l_tk, in l_sp, i_op);
        if s_m == "[" { i_k += 1; } else if s_m == "]" { i_k -= 1; if i_k == 0 { i_s = 0; } }
        i_op += 1;
      }
      s_m = peek_s(in s_src, in l_tk, in l_sp, i_op);
      s_op = peek_s(in s_src, in l_tk, in l_sp, i_op + 1);
      if s_m != "@cache" && s_m != "@shared" && s_m != "@stack" && !(s_m == "=" && (s_op == "[" || s_op == "mat")) {
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "[");
        i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
        i_e2 = -1;
        if match_s(in s_src, in l_tk, inout l_sp, ",") {
          i_e2 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
        }
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
        s_op = cur_s(in s_src, in l_tk, in l_sp); adv(in l_tk, inout l_sp);
        i_e3 = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
        i_cap1 = str_len(s_pool); s_pool += s_name; i_cap2 = str_len(s_name);
        return new_stmt(inout l_st, 2, op_to_code(in s_op), i_e, i_e2, i_e3, 0, 0, i_cap1, i_cap2, i_ln);
      }
    }

    // Variable declaration or assignment
    adv(in l_tk, inout l_sp);
    i_cap1 = -1; i_cap2 = -1; i_flags = 0; i_ex_ty = 0;
    s_stk = "";
    if b_let { i_flags = 4; }
    if match_s(in s_src, in l_tk, inout l_sp, ":") {
      i_ex_ty = ty_to_code(in cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
    }
    if match_s(in s_src, in l_tk, inout l_sp, "[") {
      i_cap1 = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      if match_s(in s_src, in l_tk, inout l_sp, ",") {
        i_cap2 = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
        adv(in l_tk, inout l_sp);
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
    }
    while @bound(8) (cur_k(in l_tk, in l_sp) == 6) {
      s_m = cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      if s_m == "@cache" { i_flags = i_flags + 1; }
      else if s_m == "@shared" { i_flags = i_flags + 2; }
      else if s_m == "@stack" {
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
        s_stk = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      }
    }
    s_op = cur_s(in s_src, in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    if cur_k(in l_tk, in l_sp) != 3 && cur_s(in s_src, in l_tk, in l_sp) == "spawn" {
      adv(in l_tk, inout l_sp);
      i_e = parse_par_call_one(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
      i_o = str_len(s_pool); s_pool += s_name; i_l = str_len(s_name);
      return new_stmt(inout l_st, 7, i_e, 0, 0, 0, 0, 0, i_o, i_l, i_ln);
    }
    if cur_k(in l_tk, in l_sp) != 3 && cur_s(in s_src, in l_tk, in l_sp) == "region" {
      i_s = parse_region_stmt_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, in s_name, in b_let);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
      return i_s;
    }
    i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    i_o = str_len(s_pool); s_pool += s_name; i_l = str_len(s_name);
    i_s = new_stmt(inout l_st, 1, op_to_code(in s_op), i_e, i_cap1, i_cap2, i_flags, i_ex_ty, i_o, i_l, i_ln);
    l_st[i_s * 12 + 10] = pack_stack_tag(in s_stk, inout s_pool);
    return i_s;
  }

  i_e = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
  return new_stmt(inout l_st, 17, i_e, 0, 0, 0, 0, 0, 0, 0, i_ln);
}

// ============================================================================
// SECTION 3c: Top-Level Program, Attributes, Functions & .sclib Loader
// ============================================================================

fn add_fn_rec(
  inout l_fn, inout s_pool, in s_name, in i_ret, in i_is_functio,
  in s_mod, in i_ps, in i_pc, in i_bs, in i_bc,
  in i_wx, in i_wy, in i_sh, in i_bm, in i_bc_bud, in i_bcall,
  in i_md, in i_ln, in i_exp, in s_comp
) -> i64 {
  i_id = int(l_fn.len() / 22);
  i_no = str_len(s_pool); s_pool += s_name; i_nl = str_len(s_name);
  i_mo = str_len(s_pool); s_pool += s_mod;  i_ml = str_len(s_mod);
  i_co = str_len(s_pool); s_pool += s_comp; i_cl = str_len(s_comp);
  l_fn.push(i_no); l_fn.push(i_nl);       // 0,1: name
  l_fn.push(i_ret);                       // 2: ret type
  l_fn.push(i_is_functio);                // 3
  l_fn.push(i_mo); l_fn.push(i_ml);       // 4,5: module alias
  l_fn.push(i_ps); l_fn.push(i_pc);       // 6,7: params
  l_fn.push(i_bs); l_fn.push(i_bc);       // 8,9: body
  l_fn.push(i_wx); l_fn.push(i_wy);       // 10,11: gpu workgroup
  l_fn.push(i_sh);                        // 12: shared budget
  l_fn.push(i_bm); l_fn.push(i_bc_bud); l_fn.push(i_bcall); // 13,14,15: budgets
  l_fn.push(i_md);                        // 16: max_depth
  l_fn.push(i_ln);                        // 17: line
  l_fn.push(i_exp);                       // 18: exported
  l_fn.push(1);                           // 19: live (1=active, 0=pruned)
  l_fn.push(i_co); l_fn.push(i_cl);       // 20,21: component name
  return i_id;
}

fn parse_attrs_into(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, inout l_at) -> void {
  // l_at: [wx, wy, sh, bm, bc, bcall, md]
  l_at.clear();
  l_at.push(-1); l_at.push(-1); l_at.push(-1);
  l_at.push(-1); l_at.push(-1); l_at.push(-1);
  l_at.push(-1);
  s_d = "";
  s_k = "";
  s_v = "";
  while @bound(32) (cur_k(in l_tk, in l_sp) == 6) {
    s_d = cur_s(in s_src, in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    if s_d == "@budget" {
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      while @bound(16) (cur_s(in s_src, in l_tk, in l_sp) != ")" && cur_k(in l_tk, in l_sp) != 0) {
        s_k = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
        s_v = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        if s_k == "mem" { l_at[3] = parse_size_lit(in s_v); }
        else if s_k == "cache" { l_at[4] = parse_size_lit(in s_v); }
        else if s_k == "call" { l_at[5] = parse_size_lit(in s_v); }
        if !match_s(in s_src, in l_tk, inout l_sp, ",") { break; }
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    } else if s_d == "@max_depth" {
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      l_at[6] = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    } else if s_d == "@gpu" {
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      l_at[0] = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ",");
      l_at[1] = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    } else if s_d == "@shared" {
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      l_at[2] = parse_size_lit(in cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    } else if s_d == "@target" {
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      while @bound(32) (cur_s(in s_src, in l_tk, in l_sp) != ")" && cur_k(in l_tk, in l_sp) != 0) {
        adv(in l_tk, inout l_sp);
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
    }
  }
}

fn parse_fn_into(
  in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag,
  inout s_pool, inout l_fn, in l_at, in s_mod, in i_exp, in s_comp
) -> i64 {
  s_kw = cur_s(in s_src, in l_tk, in l_sp);
  i_ln = cur_ln(in l_tk, in l_sp);
  i_is_f = 0;
  if s_kw == "functio" { i_is_f = 1; }
  adv(in l_tk, inout l_sp);
  s_name = cur_s(in s_src, in l_tk, in l_sp);
  adv(in l_tk, inout l_sp);
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");

  l_pars[128] = [];
  s_m = "";
  s_pname = "";
  s_pt = "";
  i_mc = 0;
  i_rop = 0;
  i_pty = 3;
  i_no = 0;
  i_nl = 0;
  i_c1 = -1;
  i_c2 = -1;
  i_pln = 0;
  while @bound(64) (cur_s(in s_src, in l_tk, in l_sp) != ")" && cur_k(in l_tk, in l_sp) != 0) {
    s_m = cur_s(in s_src, in l_tk, in l_sp);
    i_mc = 0;
    i_rop = 0;
    if s_m == "in" || s_m == "out" || s_m == "inout" || s_m == "move" || s_m == "reduce" {
      i_mc = mode_to_code(in s_m);
      adv(in l_tk, inout l_sp);
      if s_m == "reduce" && match_s(in s_src, in l_tk, inout l_sp, "(") {
        if cur_s(in s_src, in l_tk, in l_sp) == "*" { i_rop = 1; }
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      }
    }
    s_pname = cur_s(in s_src, in l_tk, in l_sp);
    i_pln = cur_ln(in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    i_pty = -1;
    if match_s(in s_src, in l_tk, inout l_sp, ":") {
      i_pty = ty_to_code(in cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
    } else {
      s_pt = preset_type(in s_pname);
      if str_len(s_pt) > 0 { i_pty = ty_to_code(in s_pt); }
      else {
        add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_BAD_PREFIX", i_pln, s_pname, "Parameter '" + s_pname + "' must use a preset prefix", "rename_param", -1, -1);
        i_pty = 3;
      }
    }
    i_c1 = -1; i_c2 = -1;
    if match_s(in s_src, in l_tk, inout l_sp, "[") {
      i_c1 = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      if match_s(in s_src, in l_tk, inout l_sp, ",") {
        i_c2 = str_to_int(cur_s(in s_src, in l_tk, in l_sp));
        adv(in l_tk, inout l_sp);
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
    }
    i_no = str_len(s_pool); s_pool += s_pname; i_nl = str_len(s_pname);
    l_pars.push(i_mc); l_pars.push(i_no); l_pars.push(i_nl); l_pars.push(i_pty); l_pars.push(i_c1); l_pars.push(i_c2); l_pars.push(i_rop);
    if !match_s(in s_src, in l_tk, inout l_sp, ",") { break; }
  }
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");

  i_ret = 0;
  if match_s(in s_src, in l_tk, inout l_sp, "->") {
    i_ret = ty_to_code(in cur_s(in s_src, in l_tk, in l_sp));
    adv(in l_tk, inout l_sp);
  }
  i_ps = l_aux.len();
  i_pc = int(l_pars.len() / 7);
  i_k = 0;
  for i_k in 0..l_pars.len() { l_aux.push(l_pars[i_k]); }

  l_rng[4] = [];
  i_arrow_ex = 0; i_arrow_st = 0;
  if match_s(in s_src, in l_tk, inout l_sp, "=>") {
    i_arrow_ex = parse_expr_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ";");
    if i_ret == 0 {
      i_arrow_st = new_stmt(inout l_st, 17, i_arrow_ex, 0, 0, 0, 0, 0, 0, 0, i_ln);
    } else {
      i_arrow_st = new_stmt(inout l_st, 13, i_arrow_ex, 0, 0, 0, 0, 0, 0, 0, i_ln);
    }
    l_rng.push(l_aux.len());
    l_rng.push(1);
    l_aux.push(i_arrow_st);
  } else {
    parse_block_rec(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_rng);
  }
  if str_len(s_mod) == 0 && s_name == "main" {
    if i_ret == 0 { l_sp[6] = 1; } else { l_sp[6] = 2; }
  }
  if int(l_at[0]) > 0 { l_sp[8] = int(l_sp[8]) + 1; }
  return add_fn_rec(inout l_fn, inout s_pool, in s_name, i_ret, i_is_f, in s_mod, i_ps, i_pc, int(l_rng[0]), int(l_rng[1]), int(l_at[0]), int(l_at[1]), int(l_at[2]), int(l_at[3]), int(l_at[4]), int(l_at[5]), int(l_at[6]), i_ln, i_exp, in s_comp);
}

fn load_sclib_into(
  in s_alias, in s_inc_path, in s_main_path,
  inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn
) -> void {
  s_rel = s_inc_path;
  if str_starts_with(s_rel, "std/") {
    s_rel = "stdlib/" + str_slice(s_rel, 4, str_len(s_rel));
  }
  s_fpath = "";
  if str_ends_with(s_rel, ".sclib") || str_ends_with(s_rel, ".rc") || str_ends_with(s_rel, ".sc") {
    s_fpath = find_repo_file(in s_rel, in s_main_path);
  } else {
    s_fpath = find_repo_file(in s_rel + ".sclib", in s_main_path);
    if !file_exists(s_fpath) { s_fpath = find_repo_file(in s_rel + ".rc", in s_main_path); }
    if !file_exists(s_fpath) { s_fpath = find_repo_file(in s_rel + ".sc", in s_main_path); }
  }
  s_lsrc = read_file(s_fpath);
  if str_len(s_lsrc) == 0 {
    add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_INCLUDE", 1, s_inc_path, "Missing library file", "", -1, -1);
    return;
  }
  // Lex library into local l_ltk and local l_lsp state
  l_ltk[32768] = [];
  l_lsp[64] = [];
  i_k = 0;
  for i_k in 0..64 { l_lsp.push(0); }
  lex_source_soa(in s_lsrc, inout l_ltk);
  l_lat[16] = [];
  s_cur = "";
  s_cname = "";
  b_exp = false;
  i_fid = 0;
  while @bound(4096) (cur_k(in l_ltk, in l_lsp) != 0) {
    s_cur = cur_s(in s_lsrc, in l_ltk, in l_lsp);
    if s_cur == "module" {
      while @bound(64) (cur_s(in s_lsrc, in l_ltk, in l_lsp) != ";" && cur_k(in l_ltk, in l_lsp) != 0) { adv(in l_ltk, inout l_lsp); }
      match_s(in s_lsrc, in l_ltk, inout l_lsp, ";");
    } else if s_cur == "@mem" || s_cur == "@cache" || s_cur == "@call" || s_cur == "@stack" || s_cur == "include" {
      while @bound(64) (cur_s(in s_lsrc, in l_ltk, in l_lsp) != ";" && cur_k(in l_ltk, in l_lsp) != 0) { adv(in l_ltk, inout l_lsp); }
      match_s(in s_lsrc, in l_ltk, inout l_lsp, ";");
    } else if s_cur == "export" {
      b_exp = match_s(in s_lsrc, in l_ltk, inout l_lsp, "export");
      if cur_s(in s_lsrc, in l_ltk, in l_lsp) == "component" {
        adv(in l_ltk, inout l_lsp);
        s_cname = cur_s(in s_lsrc, in l_ltk, in l_lsp);
        adv(in l_ltk, inout l_lsp);
        expect_tok(in s_lsrc, in l_ltk, inout l_lsp, inout l_diag, inout s_pool, "{");
        while @bound(64) (cur_s(in s_lsrc, in l_ltk, in l_lsp) != "}" && cur_k(in l_ltk, in l_lsp) != 0) {
          parse_attrs_into(in s_lsrc, in l_ltk, inout l_lsp, inout l_diag, inout s_pool, inout l_lat);
          if cur_s(in s_lsrc, in l_ltk, in l_lsp) == "fn" || cur_s(in s_lsrc, in l_ltk, in l_lsp) == "functio" {
            parse_fn_into(in s_lsrc, in l_ltk, inout l_lsp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, in l_lat, in s_alias, 1, in s_cname);
          } else {
            adv(in l_ltk, inout l_lsp);
          }
        }
        expect_tok(in s_lsrc, in l_ltk, inout l_lsp, inout l_diag, inout s_pool, "}");
      } else {
        parse_attrs_into(in s_lsrc, in l_ltk, inout l_lsp, inout l_diag, inout s_pool, inout l_lat);
        if cur_s(in s_lsrc, in l_ltk, in l_lsp) == "fn" || cur_s(in s_lsrc, in l_ltk, in l_lsp) == "functio" {
          s_cname = peek_s(in s_lsrc, in l_ltk, in l_lsp, 1);
          parse_fn_into(in s_lsrc, in l_ltk, inout l_lsp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, in l_lat, in s_alias, 1, in s_cname);
        } else {
          adv(in l_ltk, inout l_lsp);
        }
      }
    } else if s_cur == "component" {
      adv(in l_ltk, inout l_lsp);
      s_cname = cur_s(in s_lsrc, in l_ltk, in l_lsp);
      adv(in l_ltk, inout l_lsp);
      expect_tok(in s_lsrc, in l_ltk, inout l_lsp, inout l_diag, inout s_pool, "{");
      while @bound(64) (cur_s(in s_lsrc, in l_ltk, in l_lsp) != "}" && cur_k(in l_ltk, in l_lsp) != 0) {
        parse_attrs_into(in s_lsrc, in l_ltk, inout l_lsp, inout l_diag, inout s_pool, inout l_lat);
        if cur_s(in s_lsrc, in l_ltk, in l_lsp) == "fn" || cur_s(in s_lsrc, in l_ltk, in l_lsp) == "functio" {
          parse_fn_into(in s_lsrc, in l_ltk, inout l_lsp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, in l_lat, in s_alias, 0, in s_cname);
        } else {
          adv(in l_ltk, inout l_lsp);
        }
      }
      expect_tok(in s_lsrc, in l_ltk, inout l_lsp, inout l_diag, inout s_pool, "}");
    } else {
      parse_attrs_into(in s_lsrc, in l_ltk, inout l_lsp, inout l_diag, inout s_pool, inout l_lat);
      if cur_s(in s_lsrc, in l_ltk, in l_lsp) == "fn" || cur_s(in s_lsrc, in l_ltk, in l_lsp) == "functio" {
        s_cname = peek_s(in s_lsrc, in l_ltk, in l_lsp, 1);
        i_fid = parse_fn_into(in s_lsrc, in l_ltk, inout l_lsp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, in l_lat, in s_alias, 1, in s_cname);
      } else {
        adv(in l_ltk, inout l_lsp);
      }
    }
  }
}

fn parse_components_into(
  in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, inout l_cmp, in b_is_top
) -> void {
  i_ln = cur_ln(in l_tk, in l_sp);
  adv(in l_tk, inout l_sp);
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "{");
  s_al = "";
  s_op = "";
  s_cn = "";
  i_ao = 0; i_al = 0; i_co = 0; i_cl = 0; i_pk = 1;
  i_place = 0;
  if b_is_top { i_place = 1; }
  while @bound(128) (cur_s(in s_src, in l_tk, in l_sp) != "}" && cur_k(in l_tk, in l_sp) != 0) {
    s_al = cur_s(in s_src, in l_tk, in l_sp);
    adv(in l_tk, inout l_sp);
    expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
    i_ao = str_len(s_pool); s_pool += s_al; i_al = str_len(s_al);
    while @bound(64) (cur_s(in s_src, in l_tk, in l_sp) != ";" && cur_s(in s_src, in l_tk, in l_sp) != "}" && cur_k(in l_tk, in l_sp) != 0) {
      s_op = cur_s(in s_src, in l_tk, in l_sp);
      if s_op == "+" || s_op == "-" {
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "[");
        i_pk = 1;
        if s_op == "-" { i_pk = 0; }
        while @bound(128) (cur_s(in s_src, in l_tk, in l_sp) != "]" && cur_k(in l_tk, in l_sp) != 0) {
          s_cn = cur_s(in s_src, in l_tk, in l_sp);
          adv(in l_tk, inout l_sp);
          i_co = str_len(s_pool); s_pool += s_cn; i_cl = str_len(s_cn);
          l_cmp.push(i_ao); l_cmp.push(i_al); l_cmp.push(i_pk);
          l_cmp.push(i_co); l_cmp.push(i_cl); l_cmp.push(i_place); l_cmp.push(i_ln);
          if !match_s(in s_src, in l_tk, inout l_sp, ",") { break; }
        }
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "]");
      } else {
        adv(in l_tk, inout l_sp);
      }
      if !match_s(in s_src, in l_tk, inout l_sp, ",") {
        if cur_s(in s_src, in l_tk, in l_sp) == ";" { break; }
      }
    }
    match_s(in s_src, in l_tk, inout l_sp, ";");
  }
  expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "}");
}

fn parse_program_top(
  in s_src, in s_src_path, in l_tk, inout l_sp, inout l_ex, inout l_st,
  inout l_aux, inout l_diag, inout s_pool, inout l_fn, inout l_inc, inout l_cmp, inout l_top
) -> void {
  l_at[16] = [];
  s_t = "";
  s_p = "";
  s_al = "";
  i_ln = 0;
  i_po = 0; i_pl = 0; i_ao = 0; i_al = 0;
  i_id = 0;
  i_sz_v = 0; i_sc_v = -1; i_gc_v = 0;
  s_sn = ""; s_opt = ""; s_val = "";
  while @bound(4096) (cur_k(in l_tk, in l_sp) != 0 && int(l_sp[26]) == 0) {
    s_t = cur_s(in s_src, in l_tk, in l_sp);
    i_ln = cur_ln(in l_tk, in l_sp);
    if s_t == "@mem" {
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      i_sz_v = parse_size_lit(in cur_s(in s_src, in l_tk, in l_sp));
      if i_sz_v > int(l_sp[1]) { l_sp[1] = i_sz_v; }
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      match_s(in s_src, in l_tk, inout l_sp, ";");
    } else if s_t == "@cache" {
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      i_sz_v = parse_size_lit(in cur_s(in s_src, in l_tk, in l_sp));
      if i_sz_v > int(l_sp[2]) { l_sp[2] = i_sz_v; }
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      match_s(in s_src, in l_tk, inout l_sp, ";");
    } else if s_t == "@call" {
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      i_sz_v = parse_size_lit(in cur_s(in s_src, in l_tk, in l_sp));
      if i_sz_v > int(l_sp[3]) { l_sp[3] = i_sz_v; }
      adv(in l_tk, inout l_sp);
      while @bound(8) (match_s(in s_src, in l_tk, inout l_sp, ",")) {
        s_opt = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
        s_val = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        if s_opt == "mode" {
          if s_val == "standard" { l_sp[53] = 0; }
          else if s_val == "compact" { l_sp[53] = 1; }
          else if s_val == "bitframe" { l_sp[53] = 2; l_sp[56] = 1; }
          else if s_val == "proc" { l_sp[53] = 3; l_sp[56] = 1; }
        } else if s_opt == "stride" {
          i_sc_v = str_to_int(s_val);
          if i_sc_v < 1 { i_sc_v = 1; } else if i_sc_v > 16 { i_sc_v = 16; }
          l_sp[54] = i_sc_v;
        } else if s_opt == "inline" {
          if s_val == "off" || s_val == "false" || s_val == "0" { l_sp[55] = 0; }
          else if s_val == "auto" || s_val == "true" || s_val == "on" { l_sp[55] = 4; }
          else { l_sp[55] = str_to_int(s_val); }
        } else if s_opt == "tail" {
          if s_val == "auto" || s_val == "true" || s_val == "on" || s_val == "1" { l_sp[56] = 1; }
          else { l_sp[56] = 0; }
        } else if s_opt == "pack" {
          if s_val == "bit" || s_val == "true" || s_val == "on" || s_val == "1" { l_sp[57] = 1; }
          else { l_sp[57] = 0; }
        }
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      match_s(in s_src, in l_tk, inout l_sp, ";");
    } else if s_t == "@stack" {
      adv(in l_tk, inout l_sp);
      s_sn = cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      i_sz_v = parse_size_lit(in cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      i_sc_v = -1;
      i_gc_v = 0;
      while @bound(8) (match_s(in s_src, in l_tk, inout l_sp, ",")) {
        s_opt = cur_s(in s_src, in l_tk, in l_sp);
        if s_opt == "cache" {
          adv(in l_tk, inout l_sp);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
          i_sc_v = parse_size_lit(in cur_s(in s_src, in l_tk, in l_sp));
          adv(in l_tk, inout l_sp);
        } else if s_opt == "gc" {
          adv(in l_tk, inout l_sp);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
          s_val = cur_s(in s_src, in l_tk, in l_sp);
          adv(in l_tk, inout l_sp);
          if s_val == "reflect" { i_gc_v = 2; }
          else if s_val == "auto" || s_val == "true" || s_val == "on" { if i_gc_v < 1 { i_gc_v = 1; } }
          else if s_val == "off" || s_val == "false" { i_gc_v = 0; }
        } else if s_opt == "reflect" {
          adv(in l_tk, inout l_sp);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
          s_val = cur_s(in s_src, in l_tk, in l_sp);
          adv(in l_tk, inout l_sp);
          if s_val == "true" || s_val == "on" || s_val == "auto" { i_gc_v = 2; }
        } else if s_opt == "pack" {
          adv(in l_tk, inout l_sp);
          expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
          s_val = cur_s(in s_src, in l_tk, in l_sp);
          adv(in l_tk, inout l_sp);
        } else {
          i_sc_v = parse_size_lit(in s_opt);
          adv(in l_tk, inout l_sp);
        }
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      match_s(in s_src, in l_tk, inout l_sp, ";");
      i_ao = str_len(s_pool); s_pool += s_sn; i_al = str_len(s_sn);
      i_id = new_stmt(inout l_st, 19, i_sz_v, i_sc_v, i_gc_v, 0, 0, 0, i_ao, i_al, i_ln);
      l_top.push(i_id);
    } else if s_t == "@app" {
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      while @bound(16) (cur_s(in s_src, in l_tk, in l_sp) != ")" && cur_k(in l_tk, in l_sp) != 0) {
        s_opt = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ":");
        s_val = unescape_tok_str(in cur_s(in s_src, in l_tk, in l_sp));
        adv(in l_tk, inout l_sp);
        i_ao = str_len(s_pool); s_pool += s_val; i_al = str_len(s_val);
        if s_opt == "name" { l_sp[42] = i_ao; l_sp[43] = i_al; }
        else if s_opt == "version" { l_sp[44] = i_ao; l_sp[45] = i_al; }
        else if s_opt == "kind" { l_sp[46] = i_ao; l_sp[47] = i_al; }
        else if s_opt == "icon" { l_sp[48] = i_ao; l_sp[49] = i_al; }
        else if s_opt == "ai_actions" || s_opt == "ai" { l_sp[50] = i_ao; l_sp[51] = i_al; }
        if !match_s(in s_src, in l_tk, inout l_sp, ",") { break; }
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      match_s(in s_src, in l_tk, inout l_sp, ";");
    } else if s_t == "@sandbox" {
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "(");
      while @bound(16) (cur_s(in s_src, in l_tk, in l_sp) != ")" && cur_k(in l_tk, in l_sp) != 0) {
        s_opt = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        if match_s(in s_src, in l_tk, inout l_sp, ":") {
          s_val = cur_s(in s_src, in l_tk, in l_sp);
          adv(in l_tk, inout l_sp);
          if s_opt == "offline" && (s_val == "true" || s_val == "on" || s_val == "1") { l_sp[40] = 1; }
          else if (s_opt == "strict_files" || s_opt == "strict") && (s_val == "true" || s_val == "on" || s_val == "1") { l_sp[41] = 1; }
        } else {
          if s_opt == "offline" { l_sp[40] = 1; }
          else if s_opt == "strict_files" || s_opt == "strict" { l_sp[41] = 1; }
        }
        if !match_s(in s_src, in l_tk, inout l_sp, ",") { break; }
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, ")");
      match_s(in s_src, in l_tk, inout l_sp, ";");
    } else if s_t == "@components" {
      parse_components_into(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, inout l_cmp, in l_fn.len() == 0);
    } else if s_t == "include" {
      adv(in l_tk, inout l_sp);
      s_p = unescape_tok_str(in cur_s(in s_src, in l_tk, in l_sp));
      adv(in l_tk, inout l_sp);
      s_al = s_p;
      if match_s(in s_src, in l_tk, inout l_sp, "as") {
        s_al = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
      }
      match_s(in s_src, in l_tk, inout l_sp, ";");
      i_po = str_len(s_pool); s_pool += s_p; i_pl = str_len(s_p);
      i_ao = str_len(s_pool); s_pool += s_al; i_al = str_len(s_al);
      l_inc.push(i_ao); l_inc.push(i_al); l_inc.push(i_po); l_inc.push(i_pl); l_inc.push(i_ln);
      load_sclib_into(in s_al, in s_p, in s_src_path, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn);
    } else if s_t == "module" {
      adv(in l_tk, inout l_sp);
      if cur_k(in l_tk, in l_sp) != 0 { adv(in l_tk, inout l_sp); }
      match_s(in s_src, in l_tk, inout l_sp, ";");
    } else if s_t == "export" {
      adv(in l_tk, inout l_sp);
      if cur_s(in s_src, in l_tk, in l_sp) == "component" {
        adv(in l_tk, inout l_sp);
        s_sn = cur_s(in s_src, in l_tk, in l_sp);
        adv(in l_tk, inout l_sp);
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "{");
        while @bound(256) (cur_s(in s_src, in l_tk, in l_sp) != "}" && cur_k(in l_tk, in l_sp) != 0) {
          parse_attrs_into(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, inout l_at);
          if cur_s(in s_src, in l_tk, in l_sp) == "fn" || cur_s(in s_src, in l_tk, in l_sp) == "functio" {
            parse_fn_into(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, in l_at, in "", 1, in s_sn);
          } else {
            adv(in l_tk, inout l_sp);
          }
        }
        expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "}");
      } else {
        parse_attrs_into(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, inout l_at);
        if cur_s(in s_src, in l_tk, in l_sp) == "fn" || cur_s(in s_src, in l_tk, in l_sp) == "functio" {
          parse_fn_into(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, in l_at, in "", 1, in "");
        } else {
          parse_stmt_multi(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_top);
        }
      }
    } else if s_t == "component" {
      adv(in l_tk, inout l_sp);
      s_sn = cur_s(in s_src, in l_tk, in l_sp);
      adv(in l_tk, inout l_sp);
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "{");
      while @bound(256) (cur_s(in s_src, in l_tk, in l_sp) != "}" && cur_k(in l_tk, in l_sp) != 0) {
        parse_attrs_into(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, inout l_at);
        if cur_s(in s_src, in l_tk, in l_sp) == "fn" || cur_s(in s_src, in l_tk, in l_sp) == "functio" {
          parse_fn_into(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, in l_at, in "", 0, in s_sn);
        } else {
          adv(in l_tk, inout l_sp);
        }
      }
      expect_tok(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, "}");
    } else if cur_k(in l_tk, in l_sp) == 6 || s_t == "fn" || s_t == "functio" {
      parse_attrs_into(in s_src, in l_tk, inout l_sp, inout l_diag, inout s_pool, inout l_at);
      if cur_s(in s_src, in l_tk, in l_sp) == "fn" || cur_s(in s_src, in l_tk, in l_sp) == "functio" {
        parse_fn_into(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, in l_at, in "", 1, in "");
      } else {
        parse_stmt_multi(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_top);
      }
    } else {
      parse_stmt_multi(in s_src, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_top);
    }
  }
}

// ============================================================================
// SECTION 4: Static Dual-Stack, @components, region, par, @gpu Verifier
// ============================================================================

fn glob_match_s(in s_pat, in s_txt) -> bool {
  if s_pat == s_txt { return true; }
  if str_starts_with(s_pat, "*") && str_ends_with(s_pat, "*") {
    s_mid = str_slice(s_pat, 1, str_len(s_pat) - 1);
    return str_contains(s_txt, s_mid);
  }
  if str_ends_with(s_pat, "*") {
    return str_starts_with(s_txt, str_slice(s_pat, 0, str_len(s_pat) - 1));
  }
  if str_starts_with(s_pat, "*") {
    return str_ends_with(s_txt, str_slice(s_pat, 1, str_len(s_pat)));
  }
  return false;
}

@max_depth(64)
fn scan_expr_self(
  in i_eid, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp,
  inout l_diag, inout s_pool, inout l_env, in i_reg_start, in i_gpu_flag, in i_fn_mod_o, in i_fn_mod_l, inout s_mod_refs
) -> i64 {
  if i_eid < 0 { return 0; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_ec = int(l_ex[i_b + 3]);
  i_eo = int(l_ex[i_b + 4]);
  i_el = int(l_ex[i_b + 5]);
  i_ln = int(l_ex[i_b + 8]);
  i_ty = int(l_ex[i_b + 7]);
  i_m = 0; i_arg = 0; i_at = 0; i_t2 = 0; i_in_cache = 0;
  s_nm = ""; s_fnm = ""; s_fld = ""; s_sym = "";
  b_found = false; b_banned = false; b_picked = false; b_has_pick = false;
  i_ci = 0; i_cc = l_cmp.len() / 7;

  if i_k == 4 {
    if int(l_sp[40]) == 1 || int(l_sp[52]) == 1 {
      s_nm = p_str(in s_pool, i_eo, i_el);
      if str_contains(s_nm, "http://") || str_contains(s_nm, "https://") || str_contains(s_nm, "HTTP://") || str_contains(s_nm, "HTTPS://") || str_contains(s_nm, "ftp://") || str_contains(s_nm, "ws://") || str_contains(s_nm, "wss://") || str_contains(s_nm, "file://") || str_starts_with(s_nm, "\\\\") {
        add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_SANDBOX_NET", i_ln, "str_literal", "Network/UNC URI literal forbidden under @sandbox(offline) / .sae mode", "remove_network_url_use_local_asset", -1, -1);
      }
    }
    return i_ty;
  }

  if i_k == 5 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    // Track stack/variable lookup
    i_m = 0;
    while @bound(2048) (i_m < l_env.len() / 6) {
      if int(l_env[i_m * 6 + 5]) == 1 && p_str(in s_pool, int(l_env[i_m * 6]), int(l_env[i_m * 6 + 1])) == s_nm {
        i_ty = int(l_env[i_m * 6 + 2]);
        b_found = true;
        break;
      }
      i_m += 1;
    }
    if !b_found {
      s_sym = preset_type(in s_nm);
      if str_len(s_sym) > 0 { i_ty = ty_to_code(in s_sym); }
    }
    l_ex[i_b + 7] = i_ty;
    return i_ty;
  }
  if i_k == 6 {
    i_at = scan_expr_self(i_ea, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    i_t2 = scan_expr_self(i_eb, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    s_nm = p_str(in s_pool, i_eo, i_el);
    if s_nm == "==" || s_nm == "!=" || s_nm == "<" || s_nm == "<=" || s_nm == ">" || s_nm == ">=" || s_nm == "&&" || s_nm == "||" {
      i_ty = 4;
    } else if i_at >= 7 && i_at <= 11 {
      l_sp[9] = int(l_sp[9]) + 1;
      i_ty = i_at;
    } else if i_t2 >= 7 && i_t2 <= 11 {
      l_sp[9] = int(l_sp[9]) + 1;
      i_ty = i_t2;
    } else if i_at == 5 || i_t2 == 5 {
      i_ty = 5;
    } else if i_at == 3 || i_t2 == 3 || s_nm == "/" {
      i_ty = 3;
    } else {
      i_ty = i_at;
    }
    l_ex[i_b + 7] = i_ty;
    return i_ty;
  }
  if i_k == 7 {
    i_ty = scan_expr_self(i_ea, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    if p_str(in s_pool, i_eo, i_el) == "!" { i_ty = 4; }
    l_ex[i_b + 7] = i_ty;
    return i_ty;
  }
  if i_k == 8 {
    i_ty = scan_expr_self(i_ea, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    l_sp[24] = int(l_sp[24]) + 1;
    l_ex[i_b + 7] = i_ty;
    return i_ty;
  }
  if i_k == 9 || i_k == 10 {
    for i_m in 0..i_eb {
      scan_expr_self(int(l_aux[i_ea + i_m]), inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    }
    if i_k == 10 {
      l_sp[9] = int(l_sp[9]) + 1;
      if i_eb == 2 { i_ty = 7; } else if i_eb == 3 { i_ty = 8; } else { i_ty = 9; }
      l_ex[i_b + 7] = i_ty;
    }
    return i_ty;
  }
  if i_k == 11 || i_k == 12 || i_k == 13 {
    scan_expr_self(i_ea, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    scan_expr_self(i_eb, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    if i_ec >= 0 { scan_expr_self(i_ec, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs); }
    return i_ty;
  }
  if i_k == 14 {
    s_fnm = p_str(in s_pool, i_eo, i_el);
    i_at = 3;
    for i_m in 0..i_eb {
      i_arg = scan_expr_self(int(l_aux[i_ea + i_m]), inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
      if i_m == 0 { i_at = i_arg; }
      if s_fnm == "select" && i_m == 1 { i_at = i_arg; }
    }
    if s_fnm == "fma" { l_sp[10] = int(l_sp[10]) + 1; }
    if s_fnm == "vec2" || s_fnm == "vec3" || s_fnm == "vec" || s_fnm == "vec4" || s_fnm == "quat" || s_fnm == "rgba" || s_fnm == "dot" || s_fnm == "cross" || s_fnm == "normalize" || s_fnm == "reflect" || s_fnm == "refract" || s_fnm == "mat4_mul_vec" || s_fnm == "quat_rotate" || s_fnm == "pack_q16" || s_fnm == "pack_q10" || s_fnm == "oct_encode" || s_fnm == "oct_decode" || s_fnm == "noise2" || s_fnm == "noise3" || s_fnm == "fbm2" || s_fnm == "fbm3" || s_fnm == "list_sum" || s_fnm == "list_dot" {
      l_sp[9] = int(l_sp[9]) + 1;
    }
    if int(l_sp[40]) == 1 || int(l_sp[52]) == 1 {
      if s_fnm == "exec_cmd" || s_fnm == "exec_capture" || s_fnm == "sae_exec_sandboxed" || s_fnm == "sae_exec_capture_sandboxed" {
        add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_SANDBOX_EXEC", i_ln, s_fnm, "External process call forbidden in @sandbox(offline) / .sae mode", "remove_process_escape_in_offline_app", -1, -1);
      } else if str_starts_with(s_fnm, "net_") || str_starts_with(s_fnm, "http_") || str_starts_with(s_fnm, "tcp_") || str_starts_with(s_fnm, "udp_") || str_starts_with(s_fnm, "socket_") || str_starts_with(s_fnm, "dns_") || str_starts_with(s_fnm, "ws_") || s_fnm == "fetch" || s_fnm == "curl" {
        add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_SANDBOX_NET", i_ln, s_fnm, "Network call forbidden in @sandbox(offline) / .sae mode", "use_offline_local_assets", -1, -1);
      }
    }
    if is_builtin_name(in s_fnm) {
      if str_starts_with(s_fnm, "win_") { l_sp[27] = 1; }
      if str_starts_with(s_fnm, "game_") { l_sp[33] = 1; }
      if str_starts_with(s_fnm, "call_") || s_fnm == "poly_call_enc" || s_fnm == "altbt_call_step" { l_sp[58] = 1; }
      if s_fnm == "vec2" || s_fnm == "oct_encode" { i_ty = 7; }
      else if s_fnm == "vec3" || s_fnm == "cross" || s_fnm == "reflect" || s_fnm == "refract" || s_fnm == "quat_rotate" || s_fnm == "unpack_q10" || s_fnm == "oct_decode" || s_fnm == "bit_unpack_sdf_pos" { i_ty = 8; }
      else if s_fnm == "vec" || s_fnm == "vec4" || s_fnm == "mat4_mul_vec" { i_ty = 9; }
      else if s_fnm == "rgba" { i_ty = 11; }
      else if s_fnm == "quat" || s_fnm == "quat_axis_angle" || s_fnm == "quat_mul" || s_fnm == "quat_slerp" { i_ty = 10; }
      else if s_fnm == "img" { i_ty = 13; }
      else if str_starts_with(s_fnm, "mat4_") || s_fnm == "mat" { i_ty = 12; }
      else if s_fnm == "altbt_str" { i_ty = 5; }
      else if str_starts_with(s_fnm, "altbt_") { i_ty = 1; }
      else if s_fnm == "len" || s_fnm == "int" || s_fnm == "sizeof" || s_fnm == "reflect_stack_live" || s_fnm == "reflect_stack_reclaimed" || s_fnm == "reflect_stack_cap" || s_fnm == "reflect_gc_sweep" || s_fnm == "reflect_fields_count" || s_fnm == "args_len" || s_fnm == "pid" || s_fnm == "exit_code" || s_fnm == "write_file" || s_fnm == "remove_file" || s_fnm == "exec_cmd" || s_fnm == "str_len" || s_fnm == "str_byte" || s_fnm == "str_find" || s_fnm == "str_to_int" || s_fnm == "str_split_count" || s_fnm == "win_create" || s_fnm == "win_poll_event" || s_fnm == "win_ev_x" || s_fnm == "win_ev_y" || s_fnm == "win_width" || s_fnm == "win_height" || s_fnm == "win_first_vis_line" || s_fnm == "win_combo_get_ex" || s_fnm == "win_combo_get_fmt" || s_fnm == "win_draw_bmp" || s_fnm == "win_set_icon_bmp" || s_fnm == "game_create" || s_fnm == "game_poll" || s_fnm == "game_present" || s_fnm == "bit_and" || s_fnm == "bit_or" || s_fnm == "bit_xor" || s_fnm == "bit_shl" || s_fnm == "bit_shr" || s_fnm == "bit_not" || s_fnm == "bit_popcnt" || s_fnm == "bit_clz" || s_fnm == "bit_ctz" || s_fnm == "bit_rol" || s_fnm == "bit_ror" || s_fnm == "bit_rev" || s_fnm == "bit_bswap" || s_fnm == "bit_pdep" || s_fnm == "bit_pext" || s_fnm == "bit_blend" || s_fnm == "bit_field_get" || s_fnm == "bit_field_set" || s_fnm == "bit_gray_enc" || s_fnm == "bit_gray_dec" || s_fnm == "bit_zigzag_enc" || s_fnm == "bit_zigzag_dec" || s_fnm == "bit_morton2_enc" || s_fnm == "bit_morton2_dec_x" || s_fnm == "bit_morton2_dec_y" || s_fnm == "bit_morton3_enc" || s_fnm == "bit_morton3_dec" || s_fnm == "swar_pack4" || s_fnm == "swar_unpack4" || s_fnm == "swar_add4" || s_fnm == "swar_sub4" || s_fnm == "swar_avg4" || s_fnm == "swar_shl4" || s_fnm == "swar_shr4" || s_fnm == "swar_rgba_lerp" || s_fnm == "bit_pack_sdf64" || s_fnm == "call_depth" || s_fnm == "call_ctx" || s_fnm == "call_set_stride" || s_fnm == "call_set_mode" || s_fnm == "call_shl" || s_fnm == "call_shr" || s_fnm == "call_ror" || s_fnm == "call_mask" || s_fnm == "call_slice" || s_fnm == "call_pack_frame" || s_fnm == "call_bit_hash" || s_fnm == "call_switch_key" || s_fnm == "bit_switch_idx" || s_fnm == "poly_num" || s_fnm == "poly_shell" || s_fnm == "poly_enc" || s_fnm == "poly_dec_a" || s_fnm == "poly_dec_b" || s_fnm == "poly_tri_enc" || s_fnm == "poly_tri_dec_a" || s_fnm == "poly_tri_dec_b" || s_fnm == "poly_sq_enc" || s_fnm == "poly_sq_dec_a" || s_fnm == "poly_sq_dec_b" || s_fnm == "poly_cheb_enc" || s_fnm == "poly_cheb_dec_a" || s_fnm == "poly_cheb_dec_b" || s_fnm == "poly_hex_enc" || s_fnm == "poly_hex_dec_q" || s_fnm == "poly_hex_dec_r" || s_fnm == "poly_dia_enc" || s_fnm == "poly_dia_dec_x" || s_fnm == "poly_dia_dec_y" || s_fnm == "poly_tet_enc" || s_fnm == "poly_tet_dec" || s_fnm == "poly_pyr_enc" || s_fnm == "poly_pyr_dec" || s_fnm == "poly_cube_enc" || s_fnm == "poly_cube_dec" || s_fnm == "poly_call_enc" || s_fnm == "pack_q16" || s_fnm == "pack_q10" || s_fnm == "sae_safe_write_text" || s_fnm == "sae_sdat_write" || s_fnm == "sql_exec" || s_fnm == "sae_pack" || s_fnm == "sae_pack_bundle" || s_fnm == "sae_uninstall_pkg" || s_fnm == "game_play_wav" || s_fnm == "sae_extract_icon" || s_fnm == "sae_exec_sandboxed" || s_fnm == "sae_zip_pack" || s_fnm == "sae_pack_sai" { i_ty = 1; }
      else if s_fnm == "file_exists" || s_fnm == "str_starts_with" || s_fnm == "str_ends_with" || s_fnm == "str_contains" || s_fnm == "game_key_down" || s_fnm == "game_key_pressed" || s_fnm == "sae_verify" || s_fnm == "sae_verify_sai" { i_ty = 4; }
      else if s_fnm == "str" || s_fnm == "typeof" || s_fnm == "stack_of" || s_fnm == "reflect_stack_info" || s_fnm == "reflect_fn_sig" || s_fnm == "arg_at" || s_fnm == "read_file" || s_fnm == "list_dir" || s_fnm == "path_dir" || s_fnm == "path_name" || s_fnm == "exe_dir" || s_fnm == "temp_dir" || s_fnm == "exec_capture" || s_fnm == "str_slice" || s_fnm == "str_replace" || s_fnm == "str_trim" || s_fnm == "str_from_byte" || s_fnm == "str_split_at" || s_fnm == "str_escape_json" || s_fnm == "str_quote" || s_fnm == "win_get_editor" || s_fnm == "win_open_dlg" || s_fnm == "win_save_dlg" || s_fnm == "win_open_sae_dlg" || s_fnm == "game_gpu_info" || s_fnm == "sha256_str" || s_fnm == "sha256_file" || s_fnm == "compress_lz" || s_fnm == "decompress_lz" || s_fnm == "sae_file_validate" || s_fnm == "sae_file_info" || s_fnm == "sae_safe_read_text" || s_fnm == "sae_sdat_read" || s_fnm == "sae_svg_check" || s_fnm == "sql_query" || s_fnm == "sae_inspect" || s_fnm == "sae_exec_capture_sandboxed" || s_fnm == "sae_media_list" || s_fnm == "sae_lib_dir" || s_fnm == "sae_install_pkg" || s_fnm == "sae_lib_scan" || s_fnm == "sae_json_validate" || s_fnm == "sae_json_get" || s_fnm == "sae_zip_list" || s_fnm == "sae_zip_read" || s_fnm == "sae_inspect_sai" || s_fnm == "sae_install_sai" || s_fnm == "sae_base_exs_dir" || s_fnm == "sae_install_runner_system" || s_fnm == "sc_top_eval" || s_fnm == "sc_top_batch" || s_fnm == "sc_dynaveo" || s_fnm == "sc_dynaveo_get" || s_fnm == "sc_neural_note" || s_fnm == "sae_env" || s_fnm == "sae_profile" || s_fnm == "sae_ai_cmd" { i_ty = 5; }
      else if s_fnm == "fma" || s_fnm == "clamp" || s_fnm == "mix" || s_fnm == "normalize" || s_fnm == "select" || s_fnm == "saturate" || s_fnm == "abs" || s_fnm == "min" || s_fnm == "max" || s_fnm == "floor" || s_fnm == "fract" || s_fnm == "pow" { i_ty = i_at; }
      else { i_ty = 3; }
    } else {
      i_m = 0;
      while @bound(512) (i_m < l_fn.len() / 22) {
        if p_str(in s_pool, int(l_fn[i_m * 22]), int(l_fn[i_m * 22 + 1])) == s_fnm && ((i_fn_mod_l == 0 && int(l_fn[i_m * 22 + 5]) == 0) || (int(l_fn[i_m * 22 + 5]) == i_fn_mod_l && p_str(in s_pool, int(l_fn[i_m * 22 + 4]), int(l_fn[i_m * 22 + 5])) == p_str(in s_pool, i_fn_mod_o, i_fn_mod_l))) {
          i_ty = int(l_fn[i_m * 22 + 2]);
          break;
        }
        i_m += 1;
      }
    }
    l_ex[i_b + 7] = i_ty;
    return i_ty;
  }
  if i_k == 15 {
    for i_m in 0..i_eb {
      scan_expr_self(int(l_aux[i_ea + i_m]), inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    }
    s_nm = p_str(in s_pool, i_eo, i_el);
    s_fld = p_str(in s_pool, int(l_aux[i_ec]), int(l_aux[i_ec + 1]));
    // Check @components picked/banned if target is an included module alias
    b_has_pick = false; b_picked = false; b_banned = false;
    for i_ci in 0..i_cc {
      if p_str(in s_pool, int(l_cmp[i_ci * 7]), int(l_cmp[i_ci * 7 + 1])) == s_nm {
        if int(l_cmp[i_ci * 7 + 2]) == 1 {
          b_has_pick = true;
          if p_str(in s_pool, int(l_cmp[i_ci * 7 + 3]), int(l_cmp[i_ci * 7 + 4])) == s_fld { b_picked = true; }
        } else {
          if p_str(in s_pool, int(l_cmp[i_ci * 7 + 3]), int(l_cmp[i_ci * 7 + 4])) == s_fld { b_banned = true; }
        }
      }
    }
    if b_banned {
      add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_COMP_BANNED", i_ln, s_nm + "." + s_fld, "Component '" + s_fld + "' is explicitly banned in @components", "pick:+" + s_fld, -1, -1);
    } else if b_has_pick && !b_picked {
      add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_COMP_UNPICKED", i_ln, s_nm + "." + s_fld, "Component '" + s_fld + "' was not included in +[...] manifest", "pick:+" + s_fld, -1, -1);
    }
    // Find library fn return type and record active mod ref
    i_m = 0;
    while @bound(512) (i_m < l_fn.len() / 22) {
      if int(l_fn[i_m * 22 + 5]) > 0 && p_str(in s_pool, int(l_fn[i_m * 22 + 4]), int(l_fn[i_m * 22 + 5])) == s_nm && p_str(in s_pool, int(l_fn[i_m * 22]), int(l_fn[i_m * 22 + 1])) == s_fld {
        s_mod_refs += "|" + s_nm + "." + s_fld + "|";
        i_ty = int(l_fn[i_m * 22 + 2]);
        l_ex[i_b + 7] = i_ty;
        return i_ty;
      }
      i_m += 1;
    }
    if s_fld == "len" || s_fld == "cap" || s_fld == "rows" || s_fld == "cols" || s_fld == "width" || s_fld == "height" || s_fld == "save_bmp" || s_fld == "save_ppm" { i_ty = 1; }
    else if s_fld == "get" { i_ty = 11; }
    else if s_fld == "pop" { i_ty = 3; }
    else { i_ty = 0; }
    l_ex[i_b + 7] = i_ty;
    return i_ty;
  }
  if i_k == 16 {
    scan_expr_self(i_ea, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    s_fld = p_str(in s_pool, i_eo, i_el);
    if s_fld == "xy" || s_fld == "xz" || s_fld == "yz" || s_fld == "yx" || s_fld == "zy" || s_fld == "zx" || s_fld == "xx" || s_fld == "yy" || s_fld == "zz" || s_fld == "rg" || s_fld == "rb" || s_fld == "gb" { i_ty = 7; }
    else if s_fld == "xyz" || s_fld == "xzy" || s_fld == "yxz" || s_fld == "zyx" || s_fld == "rgb" || s_fld == "bgr" { i_ty = 8; }
    else if s_fld == "xyzw" || s_fld == "rgba" || s_fld == "bgra" { i_ty = 9; }
    else if s_fld == "width" || s_fld == "height" || s_fld == "rows" || s_fld == "cols" { i_ty = 1; }
    else { i_ty = 3; }
    l_ex[i_b + 7] = i_ty;
    return i_ty;
  }
  if i_k == 17 {
    i_at = int(l_env.len() / 6);
    for i_m in 0..i_eb {
      i_arg = int(l_aux[i_ea + i_m]);
      scan_stmt_self(i_arg, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_at, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    }
    i_m = i_at;
    while @bound(2048) (i_m < int(l_env.len() / 6)) {
      l_env[i_m * 6 + 5] = 0;
      i_m += 1;
    }
    return 3;
  }
  return i_ty;
}

fn env_mem_sum(in l_env) -> i64 {
  i_sum = 0;
  i_k = 0;
  for i_k in 0..(l_env.len() / 6) {
    if int(l_env[i_k * 6 + 5]) == 1 {
      i_sum += int(l_env[i_k * 6 + 3]);
    }
  }
  return i_sum;
}

fn env_cache_sum(in l_env) -> i64 {
  i_sum = 0;
  i_k = 0;
  for i_k in 0..(l_env.len() / 6) {
    if int(l_env[i_k * 6 + 5]) == 1 && int(l_env[i_k * 6 + 4]) > 0 {
      i_sum += int(l_env[i_k * 6 + 3]);
    }
  }
  return i_sum;
}

fn env_stack_mem_sum(in l_env, in i_stk_idx) -> i64 {
  i_sum = 0;
  i_k = 0;
  for i_k in 0..(l_env.len() / 6) {
    if int(l_env[i_k * 6 + 5]) == i_stk_idx + 2 {
      i_sum += int(l_env[i_k * 6 + 3]);
    }
  }
  return i_sum;
}

fn env_stack_cache_sum(in l_env, in i_stk_idx) -> i64 {
  i_sum = 0;
  i_k = 0;
  for i_k in 0..(l_env.len() / 6) {
    if int(l_env[i_k * 6 + 5]) == i_stk_idx + 2 && int(l_env[i_k * 6 + 4]) > 0 {
      i_sum += int(l_env[i_k * 6 + 3]);
    }
  }
  return i_sum;
}

fn find_stack_idx(in l_sp, in s_pool, in s_nm) -> i64 {
  i_sc = int(l_sp[35]);
  i_i = 0;
  for i_i in 0..i_sc {
    if p_str(in s_pool, int(l_sp[64 + i_i * 8]), int(l_sp[64 + i_i * 8 + 1])) == s_nm {
      return i_i;
    }
  }
  return -1;
}

@max_depth(64)
fn expr_uses_var_self(in i_eid, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) -> bool {
  if i_eid < 0 { return false; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_ec = int(l_ex[i_b + 3]);
  i_m = 0;
  if i_k == 5 {
    return p_str(in s_pool, int(l_ex[i_b + 4]), int(l_ex[i_b + 5])) == s_nm;
  }
  if i_k == 6 {
    return expr_uses_var_self(i_ea, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) || expr_uses_var_self(i_eb, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
  }
  if i_k == 7 || i_k == 8 || i_k == 16 {
    return expr_uses_var_self(i_ea, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
  }
  if i_k == 9 || i_k == 10 || i_k == 14 {
    for i_m in 0..i_eb {
      if expr_uses_var_self(int(l_aux[i_ea + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 15 {
    if p_str(in s_pool, int(l_ex[i_b + 4]), int(l_ex[i_b + 5])) == s_nm { return true; }
    for i_m in 0..i_eb {
      if expr_uses_var_self(int(l_aux[i_ea + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 11 || i_k == 12 || i_k == 13 {
    if expr_uses_var_self(i_ea, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    if expr_uses_var_self(i_eb, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    if i_ec >= 0 && expr_uses_var_self(i_ec, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    return false;
  }
  if i_k == 17 {
    for i_m in 0..i_eb {
      if stmt_uses_var_self(int(l_aux[i_ea + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  return false;
}

@max_depth(64)
fn stmt_uses_var_self(in i_sid, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) -> bool {
  if i_sid < 0 { return false; }
  i_b = i_sid * 12;
  i_k = int(l_st[i_b]);
  i_a = int(l_st[i_b + 1]);
  i_c = int(l_st[i_b + 2]);
  i_d = int(l_st[i_b + 3]);
  i_e = int(l_st[i_b + 4]);
  i_f = int(l_st[i_b + 5]);
  i_m = 0; i_n = 0; i_cap = 0; i_ae = 0;
  if i_k == 1 {
    if p_str(in s_pool, int(l_st[i_b + 7]), int(l_st[i_b + 8])) == s_nm { return true; }
    return expr_uses_var_self(i_c, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
  }
  if i_k == 2 {
    if p_str(in s_pool, int(l_st[i_b + 7]), int(l_st[i_b + 8])) == s_nm { return true; }
    if expr_uses_var_self(i_c, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    if i_d >= 0 && expr_uses_var_self(i_d, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    return expr_uses_var_self(i_e, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
  }
  if i_k == 3 {
    for i_m in 0..i_c {
      i_n = i_a + i_m * 5;
      i_cap = int(l_aux[i_n]);
      if i_cap != 8 && p_str(in s_pool, int(l_aux[i_n + 1]), int(l_aux[i_n + 2])) == s_nm { return true; }
      if i_cap == 4 {
        if expr_uses_var_self(int(l_aux[i_n + 3]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
        if expr_uses_var_self(int(l_aux[i_n + 4]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
      } else if i_cap == 5 || i_cap == 6 || i_cap == 7 {
        if expr_uses_var_self(int(l_aux[i_n + 3]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
      }
    }
    return false;
  }
  if i_k == 4 { return expr_uses_var_self(i_c, in s_nm, in l_ex, in l_st, in l_aux, in s_pool); }
  if i_k == 5 {
    for i_m in 0..i_c {
      if stmt_uses_var_self(int(l_aux[i_a + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 6 {
    for i_m in 0..i_c {
      i_ae = int(l_aux[i_a + i_m]);
      i_cap = int(l_aux[i_ae + 2]);
      for i_n in 0..i_cap {
        if expr_uses_var_self(int(l_aux[i_ae + 4 + i_n * 3 + 1]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
      }
    }
    return false;
  }
  if i_k == 7 {
    i_cap = int(l_aux[i_a + 2]);
    for i_m in 0..i_cap {
      if expr_uses_var_self(int(l_aux[i_a + 4 + i_m * 3 + 1]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 9 {
    if expr_uses_var_self(i_a, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    if expr_uses_var_self(i_c, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    for i_m in 0..i_e {
      if expr_uses_var_self(int(l_aux[i_d + i_m * 2 + 1]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 10 {
    if expr_uses_var_self(i_a, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    for i_m in 0..i_d {
      if stmt_uses_var_self(int(l_aux[i_c + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    for i_m in 0..i_f {
      if stmt_uses_var_self(int(l_aux[i_e + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 20 {
    if expr_uses_var_self(i_a, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    i_n = int(l_st[i_b + 7]);
    for i_m in 0..i_n {
      i_ae = i_e + i_m * 4;
      for i_cap in 0..int(l_aux[i_ae + 3]) {
        if stmt_uses_var_self(int(l_aux[int(l_aux[i_ae + 2]) + i_cap]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
      }
    }
    for i_m in 0..int(l_st[i_b + 6]) {
      if stmt_uses_var_self(int(l_aux[i_f + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 11 {
    if expr_uses_var_self(i_a, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    if expr_uses_var_self(i_c, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    if i_d >= 0 && expr_uses_var_self(i_d, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    for i_m in 0..i_f {
      if stmt_uses_var_self(int(l_aux[i_e + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 12 {
    if expr_uses_var_self(i_a, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    for i_m in 0..i_e {
      if stmt_uses_var_self(int(l_aux[i_d + i_m]), in s_nm, in l_ex, in l_st, in l_aux, in s_pool) { return true; }
    }
    return false;
  }
  if i_k == 13 || i_k == 14 || i_k == 17 {
    return expr_uses_var_self(i_a, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
  }
  return false;
}

fn aux_var_last_use(in i_base, in i_cnt, in i_decl_idx, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) -> i64 {
  i_last = i_decl_idx;
  i_j = 0; i_sid = 0; i_lk = 0;
  for i_j in i_decl_idx..i_cnt {
    i_sid = int(l_aux[i_base + i_j]);
    if stmt_uses_var_self(i_sid, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) {
      i_last = i_j;
    }
  }
  i_lk = int(l_st[int(l_aux[i_base + i_last]) * 12]);
  if i_lk == 13 || i_lk == 14 { return -1; }
  return i_last;
}

fn top_var_last_use(in l_top, in i_decl_idx, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) -> i64 {
  i_last = i_decl_idx;
  i_j = 0; i_sid = 0; i_lk = 0;
  for i_j in i_decl_idx..l_top.len() {
    i_sid = int(l_top[i_j]);
    if stmt_uses_var_self(i_sid, in s_nm, in l_ex, in l_st, in l_aux, in s_pool) {
      i_last = i_j;
    }
  }
  i_lk = int(l_st[int(l_top[i_last]) * 12]);
  if i_lk == 13 || i_lk == 14 { return -1; }
  return i_last;
}

@max_depth(64)
fn scan_block_aux(
  in i_base, in i_cnt, in i_check_yield,
  inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp,
  inout l_diag, inout s_pool, inout l_env, in i_reg_start, in i_gpu_flag, in i_fn_mod_o, in i_fn_mod_l, inout s_mod_refs
) -> void {
  i_i = 0; i_sid = 0; i_env_before = 0; i_slot = 0; i_stidx = -1; i_lu = -1;
  i_ty = 0; i_cap1 = 0; i_m = 0; i_rcnt = 0; i_rsz = 0; i_rslot = 0; i_rstidx = -1;
  i_ln = 0;
  s_nm = ""; s_vr = ""; s_recl = "|"; s_r = "";
  for i_i in 0..i_cnt {
    i_sid = int(l_aux[i_base + i_i]);
    if i_check_yield == 1 && int(l_st[i_sid * 12]) == 14 {
      i_ty = int(l_st[i_sid * 12 + 1]);
      i_ln = int(l_st[i_sid * 12 + 9]);
      scan_expr_self(i_ty, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
      if int(l_ex[i_ty * 9]) == 5 {
        s_vr = p_str(in s_pool, int(l_ex[i_ty * 9 + 4]), int(l_ex[i_ty * 9 + 5]));
        for i_cap1 in i_reg_start..(l_env.len() / 6) {
          if int(l_env[i_cap1 * 6 + 5]) >= 1 && p_str(in s_pool, int(l_env[i_cap1 * 6]), int(l_env[i_cap1 * 6 + 1])) == s_vr {
            if int(l_env[i_cap1 * 6 + 2]) == 6 || int(l_env[i_cap1 * 6 + 2]) == 12 {
              add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_REGION_ESCAPE", i_ln, s_vr, "Cannot yield region-local buffer outside region", "yield_scalar_or_write_outer_out", -1, -1);
            }
          }
        }
      }
    } else {
      i_env_before = int(l_env.len() / 6);
      scan_stmt_self(i_sid, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
      if int(l_st[i_sid * 12]) == 1 && int(l_env.len() / 6) > i_env_before {
        i_slot = int(l_env.len() / 6) - 1;
        i_stidx = int(l_env[i_slot * 6 + 5]) - 2;
        if i_stidx >= 0 && int(l_sp[64 + i_stidx * 8 + 6]) > 0 {
          s_nm = p_str(in s_pool, int(l_env[i_slot * 6]), int(l_env[i_slot * 6 + 1]));
          i_lu = aux_var_last_use(i_base, i_cnt, i_i, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
          if i_lu >= i_i {
            s_recl += str(i_lu) + ":" + str(i_slot) + ":" + str(i_stidx) + ":" + str(int(l_env[i_slot * 6 + 3])) + "|";
          }
        }
      }
    }
    i_rcnt = str_split_count(s_recl, "|");
    for i_m in 0..i_rcnt {
      s_r = str_split_at(s_recl, "|", i_m);
      if str_len(s_r) > 0 && str_split_at(s_r, ":", 0) == str(i_i) {
        i_rslot = str_to_int(str_split_at(s_r, ":", 1));
        i_rstidx = str_to_int(str_split_at(s_r, ":", 2));
        i_rsz = str_to_int(str_split_at(s_r, ":", 3));
        if int(l_env[i_rslot * 6 + 5]) >= 2 {
          l_env[i_rslot * 6 + 5] = 0;
          l_sp[38] = int(l_sp[38]) + 1;
          l_sp[39] = int(l_sp[39]) + i_rsz;
          l_sp[64 + i_rstidx * 8 + 7] = int(l_sp[64 + i_rstidx * 8 + 7]) + i_rsz;
        }
      }
    }
  }
}

fn scan_block_top(
  in l_top,
  inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp,
  inout l_diag, inout s_pool, inout l_env, in i_reg_start, in i_gpu_flag, in i_fn_mod_o, in i_fn_mod_l, inout s_mod_refs
) -> void {
  i_i = 0; i_sid = 0; i_env_before = 0; i_slot = 0; i_stidx = -1; i_lu = -1;
  i_m = 0; i_rcnt = 0; i_rsz = 0; i_rslot = 0; i_rstidx = -1;
  s_nm = ""; s_recl = "|"; s_r = "";
  for i_i in 0..l_top.len() {
    i_sid = int(l_top[i_i]);
    i_env_before = int(l_env.len() / 6);
    scan_stmt_self(i_sid, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    if int(l_st[i_sid * 12]) == 1 && int(l_env.len() / 6) > i_env_before {
      i_slot = int(l_env.len() / 6) - 1;
      i_stidx = int(l_env[i_slot * 6 + 5]) - 2;
      if i_stidx >= 0 && int(l_sp[64 + i_stidx * 8 + 6]) > 0 {
        s_nm = p_str(in s_pool, int(l_env[i_slot * 6]), int(l_env[i_slot * 6 + 1]));
        i_lu = top_var_last_use(in l_top, i_i, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
        if i_lu >= i_i {
          s_recl += str(i_lu) + ":" + str(i_slot) + ":" + str(i_stidx) + ":" + str(int(l_env[i_slot * 6 + 3])) + "|";
        }
      }
    }
    i_rcnt = str_split_count(s_recl, "|");
    for i_m in 0..i_rcnt {
      s_r = str_split_at(s_recl, "|", i_m);
      if str_len(s_r) > 0 && str_split_at(s_r, ":", 0) == str(i_i) {
        i_rslot = str_to_int(str_split_at(s_r, ":", 1));
        i_rstidx = str_to_int(str_split_at(s_r, ":", 2));
        i_rsz = str_to_int(str_split_at(s_r, ":", 3));
        if int(l_env[i_rslot * 6 + 5]) >= 2 {
          l_env[i_rslot * 6 + 5] = 0;
          l_sp[38] = int(l_sp[38]) + 1;
          l_sp[39] = int(l_sp[39]) + i_rsz;
          l_sp[64 + i_rstidx * 8 + 7] = int(l_sp[64 + i_rstidx * 8 + 7]) + i_rsz;
        }
      }
    }
  }
}

@max_depth(64)
fn scan_stmt_self(
  in i_sid, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp,
  inout l_diag, inout s_pool, inout l_env, in i_reg_start, in i_gpu_flag, in i_fn_mod_o, in i_fn_mod_l, inout s_mod_refs
) -> void {
  if i_sid < 0 { return; }
  i_b = i_sid * 12;
  i_k = int(l_st[i_b]);
  i_a = int(l_st[i_b + 1]);
  i_c = int(l_st[i_b + 2]);
  i_d = int(l_st[i_b + 3]);
  i_e = int(l_st[i_b + 4]);
  i_f = int(l_st[i_b + 5]);
  i_g = int(l_st[i_b + 6]);
  i_so = int(l_st[i_b + 7]);
  i_sl = int(l_st[i_b + 8]);
  i_ln = int(l_st[i_b + 9]);

  i_m = 0; i_n = 0; i_sz = 0; i_ty = 0; i_cap1 = 0; i_cap2 = 0; i_stag = 0; i_stidx = -1; i_prev_stk = 0;
  b_found = false; b_in_cache = false;
  s_nm = ""; s_pt = ""; s_pat = ""; s_vr = ""; s_stk = "";
  s_writes = "|"; s_reds = "|";

  if i_k == 19 { return; }
  if i_k == 1 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    i_ty = scan_expr_self(i_c, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    for i_m in 0..(l_env.len() / 6) {
      if int(l_env[i_m * 6 + 5]) >= 1 && p_str(in s_pool, int(l_env[i_m * 6]), int(l_env[i_m * 6 + 1])) == s_nm {
        b_found = true;
      }
    }
    if !b_found {
      if i_g > 0 { s_pt = code_to_ty(i_g); } else { s_pt = preset_type(in s_nm); }
      if str_len(s_pt) == 0 {
        add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_BAD_PREFIX", i_ln, s_nm, "Variable '" + s_nm + "' must use a preset prefix", "rename_with_prefix:" + s_nm, -1, -1);
        s_pt = "f64";
      }
      i_cap1 = i_d; i_cap2 = i_e;
      if s_pt == "mat" && int(l_ex[i_c * 9]) == 11 {
        i_m = int(l_ex[i_c * 9 + 1]); i_n = int(l_ex[i_c * 9 + 2]);
        if int(l_ex[i_m * 9]) == 1 && i_cap1 < 0 { i_cap1 = int(l_ex[i_m * 9 + 6]); }
        if int(l_ex[i_n * 9]) == 1 && i_cap2 < 0 { i_cap2 = int(l_ex[i_n * 9 + 6]); }
      } else if s_pt == "img" && int(l_ex[i_c * 9]) == 14 {
        if p_str(in s_pool, int(l_ex[i_c * 9 + 4]), int(l_ex[i_c * 9 + 5])) == "img" && int(l_ex[i_c * 9 + 2]) >= 2 {
          i_m = int(l_aux[int(l_ex[i_c * 9 + 1])]);
          i_n = int(l_aux[int(l_ex[i_c * 9 + 1]) + 1]);
          if int(l_ex[i_m * 9]) == 1 && i_cap1 < 0 { i_cap1 = int(l_ex[i_m * 9 + 6]); }
          if int(l_ex[i_n * 9]) == 1 && i_cap2 < 0 { i_cap2 = int(l_ex[i_n * 9 + 6]); }
        }
      }
      i_sz = type_size_bytes(in s_pt, i_cap1, i_cap2);
      b_in_cache = (i_f == 1 || i_f == 5);
      i_m = 0; if b_in_cache { i_m = 1; }
      i_stag = int(l_st[i_b + 10]);
      i_stidx = -1;
      if i_stag > 0 {
        s_stk = p_str(in s_pool, int(i_stag / 1000) - 1, i_stag % 1000);
        i_stidx = find_stack_idx(in l_sp, in s_pool, in s_stk);
        if i_stidx < 0 {
          add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_UNKNOWN_STACK", i_ln, s_stk, "Undeclared stack '" + s_stk + "'", "declare_@stack:" + s_stk, -1, -1);
        }
      } else if int(l_sp[36]) > 0 {
        i_stidx = int(l_sp[36]) - 1;
      }
      if i_stidx >= 0 {
        l_env.push(i_so); l_env.push(i_sl); l_env.push(ty_to_code(in s_pt));
        l_env.push(i_sz); l_env.push(i_m); l_env.push(i_stidx + 2);
        i_m = env_stack_mem_sum(in l_env, i_stidx);
        if i_m > int(l_sp[64 + i_stidx * 8 + 4]) { l_sp[64 + i_stidx * 8 + 4] = i_m; }
        i_n = env_stack_cache_sum(in l_env, i_stidx);
        if i_n > int(l_sp[64 + i_stidx * 8 + 5]) { l_sp[64 + i_stidx * 8 + 5] = i_n; }
      } else {
        l_env.push(i_so); l_env.push(i_sl); l_env.push(ty_to_code(in s_pt));
        l_env.push(i_sz); l_env.push(i_m); l_env.push(1);
        i_m = env_mem_sum(in l_env);
        if i_m > int(l_sp[21]) { l_sp[21] = i_m; }
        i_n = env_cache_sum(in l_env);
        if i_n > int(l_sp[22]) { l_sp[22] = i_n; }
        if i_m > int(l_sp[1]) {
          i_cap1 = int(l_sp[1]);
          add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_MEM_OVF", i_ln, s_nm, "@mem stack overflow", "clear_or_increase_mem", i_m, i_cap1);
        }
        if i_n > int(l_sp[2]) {
          i_cap1 = int(l_sp[2]);
          add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_CACHE_OVF", i_ln, s_nm, "@cache window overflow", "evict_or_increase_cache", i_n, i_cap1);
        }
      }
      if (i_f % 4) >= 2 {
        // @shared allocation
        l_sp[30] = int(l_sp[30]) + i_sz;
      }
    }
    return;
  }
  if i_k == 2 {
    scan_expr_self(i_c, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    if i_d >= 0 { scan_expr_self(i_d, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs); }
    scan_expr_self(i_e, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    return;
  }
  if i_k == 3 {
    for i_m in 0..i_c {
      i_n = i_a + i_m * 5;
      i_ty = int(l_aux[i_n]);
      s_pat = p_str(in s_pool, int(l_aux[i_n + 1]), int(l_aux[i_n + 2]));
      if i_ty == 1 {
        for i_sz in 0..(l_env.len() / 6) {
          if int(l_env[i_sz * 6 + 5]) >= 1 && p_str(in s_pool, int(l_env[i_sz * 6]), int(l_env[i_sz * 6 + 1])) == s_pat {
            l_env[i_sz * 6 + 5] = 0;
          }
        }
      } else if i_ty == 2 {
        for i_sz in 0..(l_env.len() / 6) {
          if int(l_env[i_sz * 6 + 5]) >= 1 && glob_match_s(in s_pat, in p_str(in s_pool, int(l_env[i_sz * 6]), int(l_env[i_sz * 6 + 1]))) {
            l_env[i_sz * 6 + 5] = 0;
          }
        }
      } else if i_ty == 8 {
        i_stidx = find_stack_idx(in l_sp, in s_pool, in s_pat);
        if i_stidx < 0 {
          add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_UNKNOWN_STACK", i_ln, s_pat, "Undeclared stack '" + s_pat + "'", "declare_@stack:" + s_pat, -1, -1);
        } else {
          for i_sz in 0..(l_env.len() / 6) {
            if int(l_env[i_sz * 6 + 5]) == i_stidx + 2 {
              l_env[i_sz * 6 + 5] = 0;
            }
          }
        }
      }
    }
    return;
  }
  if i_k == 5 {
    // Region block + E_REGION_ESCAPE check on yield + optional @stack scope
    s_nm = p_str(in s_pool, i_so, i_sl);
    i_prev_stk = int(l_sp[36]);
    i_stag = int(l_st[i_b + 10]);
    if i_stag > 0 {
      s_stk = p_str(in s_pool, int(i_stag / 1000) - 1, i_stag % 1000);
      i_stidx = find_stack_idx(in l_sp, in s_pool, in s_stk);
      if i_stidx < 0 {
        add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_UNKNOWN_STACK", i_ln, s_stk, "Undeclared stack '" + s_stk + "'", "declare_@stack:" + s_stk, -1, -1);
      } else {
        l_sp[36] = i_stidx + 1;
      }
    }
    i_n = int(l_env.len() / 6);
    scan_block_aux(i_a, i_c, 1, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_n, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    for i_m in i_n..(l_env.len() / 6) {
      l_env[i_m * 6 + 5] = 0;
    }
    l_sp[36] = i_prev_stk;
    if str_len(s_nm) > 0 {
      s_pt = preset_type(in s_nm);
      if str_len(s_pt) == 0 { s_pt = "f64"; }
      i_sz = type_size_bytes(in s_pt, -1, -1);
      l_env.push(i_so); l_env.push(i_sl); l_env.push(ty_to_code(in s_pt)); l_env.push(i_sz); l_env.push(0); l_env.push(1);
    }
    return;
  }
  if i_k == 6 {
    // Disjoint Access Graph check across par { ... } lanes (0-lock proof)
    l_sp[7] = int(l_sp[7]) + i_c;
    for i_m in 0..i_c {
      i_n = int(l_aux[i_a + i_m]);
      i_cap1 = int(l_aux[i_n + 2]);
      for i_cap2 in 0..i_cap1 {
        i_ty = int(l_aux[i_n + 4 + i_cap2 * 3]);
        i_sz = int(l_aux[i_n + 4 + i_cap2 * 3 + 1]);
        scan_expr_self(i_sz, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
        if int(l_ex[i_sz * 9]) == 5 {
          s_vr = p_str(in s_pool, int(l_ex[i_sz * 9 + 4]), int(l_ex[i_sz * 9 + 5]));
          if i_ty == 1 || i_ty == 2 {
            if str_contains(s_writes, "|" + s_vr + "|") {
              add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_RACE_CONFLICT", i_ln, s_vr, "Parallel write-write race on '" + s_vr + "' across functio lanes", "disjoint_out_vars_or_reduce:" + s_vr, -1, -1);
            }
            s_writes += s_vr + "|";
          } else if i_ty == 4 {
            s_reds += s_vr + "|";
          }
        }
      }
    }
    return;
  }
  if i_k == 7 {
    l_sp[7] = int(l_sp[7]) + 1;
    return;
  }
  if i_k == 9 {
    // GPU dispatch
    scan_expr_self(i_a, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    scan_expr_self(i_c, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    for i_m in 0..i_e {
      scan_expr_self(int(l_aux[i_d + i_m * 2 + 1]), inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    }
    l_sp[7] = int(l_sp[7]) + 64;
    return;
  }
  if i_k == 10 {
    scan_expr_self(i_a, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    if i_gpu_flag == 1 && i_d == 1 && i_f == 1 {
      i_m = int(l_aux[i_c]); i_n = int(l_aux[i_e]);
      if int(l_st[i_m * 12]) == 1 && int(l_st[i_n * 12]) == 1 {
        l_sp[11] = int(l_sp[11]) + 1;
        add_diag(inout l_diag, inout s_pool, inout l_sp, 1, "W_WARP_DIVERGE", i_ln, "if", "Branching assignment inside @gpu kernel causes warp divergence", "use_branchless_select", -1, -1);
      }
    }
    scan_block_aux(i_c, i_d, 0, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    scan_block_aux(i_e, i_f, 0, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    return;
  }
  if i_k == 20 {
    scan_expr_self(i_a, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    if i_c == 1 { l_sp[58] = 1; }
    i_n = i_so;
    for i_m in 0..i_n {
      i_p = i_e + i_m * 4;
      scan_block_aux(int(l_aux[i_p + 2]), int(l_aux[i_p + 3]), 0, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    }
    if int(l_st[i_b + 6]) > 0 {
      scan_block_aux(i_f, int(l_st[i_b + 6]), 0, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    }
    return;
  }
  if i_k == 11 {
    scan_expr_self(i_a, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    scan_expr_self(i_c, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    l_env.push(i_so); l_env.push(i_sl); l_env.push(1); l_env.push(8); l_env.push(0); l_env.push(1);
    scan_block_aux(i_e, i_f, 0, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    return;
  }
  if i_k == 12 {
    scan_expr_self(i_a, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    scan_block_aux(i_d, i_e, 0, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    return;
  }
  if i_k == 13 || i_k == 14 || i_k == 17 {
    if i_a >= 0 {
      scan_expr_self(i_a, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    }
    return;
  }
  if i_k == 4 {
    scan_expr_self(i_c, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, i_reg_start, i_gpu_flag, i_fn_mod_o, i_fn_mod_l, inout s_mod_refs);
    return;
  }
}

fn verify_all_self(
  inout l_sp, inout l_ex, in l_st, in l_aux, inout l_fn, in l_cmp, in l_top,
  inout l_diag, inout s_pool
) -> void {
  l_env[2048] = [];
  s_mod_refs = "|";
  i_fi = 0; i_fc = int(l_fn.len() / 22);
  i_si = 0; i_sc = 0; i_bs = 0; i_ps = 0; i_pc = 0; i_pi = 0; i_gpu = 0; i_sb = 0;
  i_pr = 0; i_sz = 0; i_ty = 0;
  s_c = ""; s_m = "";
  b_pick = false; b_has_pick = false; b_ban = false;
  i_ci = 0; i_cc = int(l_cmp.len() / 7);
  i_call_cost = 64;

  // Register @stack declarations from l_top (stmt kind 19) into l_sp[64..256]
  l_sp[35] = 0;
  l_sp[36] = 0;
  i_tid = 0; i_stkb = 0; i_stk_idx = -1;
  for i_si in 0..l_top.len() {
    i_tid = int(l_top[i_si]);
    i_stkb = i_tid * 12;
    if int(l_st[i_stkb]) == 19 {
      s_c = p_str(in s_pool, int(l_st[i_stkb + 7]), int(l_st[i_stkb + 8]));
      i_stk_idx = find_stack_idx(in l_sp, in s_pool, in s_c);
      if i_stk_idx < 0 && int(l_sp[35]) < 30 {
        i_stk_idx = int(l_sp[35]);
        l_sp[35] = i_stk_idx + 1;
        l_sp[64 + i_stk_idx * 8] = int(l_st[i_stkb + 7]);
        l_sp[64 + i_stk_idx * 8 + 1] = int(l_st[i_stkb + 8]);
        l_sp[64 + i_stk_idx * 8 + 2] = int(l_st[i_stkb + 1]);
        l_sp[64 + i_stk_idx * 8 + 3] = int(l_st[i_stkb + 2]);
        l_sp[64 + i_stk_idx * 8 + 4] = 0;
        l_sp[64 + i_stk_idx * 8 + 5] = 0;
        l_sp[64 + i_stk_idx * 8 + 6] = int(l_st[i_stkb + 3]);
        l_sp[64 + i_stk_idx * 8 + 7] = 0;
      } else if i_stk_idx >= 0 {
        if int(l_st[i_stkb + 1]) > int(l_sp[64 + i_stk_idx * 8 + 2]) { l_sp[64 + i_stk_idx * 8 + 2] = int(l_st[i_stkb + 1]); }
        if int(l_st[i_stkb + 2]) > int(l_sp[64 + i_stk_idx * 8 + 3]) { l_sp[64 + i_stk_idx * 8 + 3] = int(l_st[i_stkb + 2]); }
        if int(l_st[i_stkb + 3]) > int(l_sp[64 + i_stk_idx * 8 + 6]) { l_sp[64 + i_stk_idx * 8 + 6] = int(l_st[i_stkb + 3]); }
      }
    }
  }
  l_sp[37] = 0;
  l_sp[38] = 0;
  l_sp[39] = 0;
  for i_si in 0..int(l_sp[35]) {
    if int(l_sp[64 + i_si * 8 + 6]) > 0 { l_sp[37] = int(l_sp[37]) + 1; }
  }

  // Scan top statements
  scan_block_top(in l_top, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, 0, 0, 0, 0, inout s_mod_refs);
  // Scan user functions & check @shared + @gpu + @budget
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 5]) == 0 {
      l_env.clear();
      l_sp[30] = 0;
      i_ps = int(l_fn[i_fi * 22 + 6]);
      i_pc = int(l_fn[i_fi * 22 + 7]);
      i_call_cost = 64;
      for i_pi in 0..i_pc {
        i_ty = int(l_aux[i_ps + i_pi * 7 + 3]);
        i_sz = type_size_bytes(in code_to_ty(i_ty), int(l_aux[i_ps + i_pi * 7 + 4]), int(l_aux[i_ps + i_pi * 7 + 5]));
        l_env.push(l_aux[i_ps + i_pi * 7 + 1]); l_env.push(l_aux[i_ps + i_pi * 7 + 2]);
        l_env.push(i_ty); l_env.push(i_sz); l_env.push(0); l_env.push(1);
        i_call_cost += 16;
      }
      i_gpu = 0;
      if int(l_fn[i_fi * 22 + 10]) > 0 { i_gpu = 1; }
      i_bs = int(l_fn[i_fi * 22 + 8]);
      i_sc = int(l_fn[i_fi * 22 + 9]);
      scan_block_aux(i_bs, i_sc, 0, inout l_sp, inout l_ex, in l_st, in l_aux, in l_fn, in l_cmp, inout l_diag, inout s_pool, inout l_env, 0, i_gpu, 0, 0, inout s_mod_refs);
      if i_call_cost > int(l_sp[23]) { l_sp[23] = i_call_cost; }
      i_sb = int(l_fn[i_fi * 22 + 12]);
      if i_sb >= 0 && int(l_sp[30]) > i_sb {
        s_c = p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1]));
        i_sz = int(l_sp[30]);
        add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_SHARED_OVF", int(l_fn[i_fi * 22 + 17]), s_c, "@shared workgroup overflow", "increase_shared_budget", i_sz, i_sb);
      }
    }
  }
  // Resolve library component picking & pruning
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 5]) > 0 {
      s_m = p_str(in s_pool, int(l_fn[i_fi * 22 + 4]), int(l_fn[i_fi * 22 + 5]));
      s_c = p_str(in s_pool, int(l_fn[i_fi * 22 + 20]), int(l_fn[i_fi * 22 + 21]));
      b_has_pick = false; b_pick = false; b_ban = false;
      for i_ci in 0..i_cc {
        if p_str(in s_pool, int(l_cmp[i_ci * 7]), int(l_cmp[i_ci * 7 + 1])) == s_m {
          if int(l_cmp[i_ci * 7 + 2]) == 1 {
            b_has_pick = true;
            if p_str(in s_pool, int(l_cmp[i_ci * 7 + 3]), int(l_cmp[i_ci * 7 + 4])) == s_c { b_pick = true; }
          } else {
            if p_str(in s_pool, int(l_cmp[i_ci * 7 + 3]), int(l_cmp[i_ci * 7 + 4])) == s_c { b_ban = true; }
          }
        }
      }
      b_found = false;
      if b_ban { b_found = false; }
      else if b_has_pick { b_found = b_pick; }
      else if int(l_fn[i_fi * 22 + 18]) == 1 { b_found = true; }
      else if str_contains(s_mod_refs, "|" + s_m + "." + p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1])) + "|") { b_found = true; }
      if b_found {
        l_fn[i_fi * 22 + 19] = 1;
        l_sp[17] = int(l_sp[17]) + 1;
        l_sp[18] = int(l_sp[18]) + 64 + int(l_fn[i_fi * 22 + 9]) * 16;
      } else {
        l_fn[i_fi * 22 + 19] = 0;
        i_pr += 1;
        l_sp[19] = int(l_sp[19]) + 64 + int(l_fn[i_fi * 22 + 9]) * 16;
        l_sp[20] = int(l_sp[20]) + 64;
      }
    } else {
      l_sp[17] = int(l_sp[17]) + 1;
      l_sp[18] = int(l_sp[18]) + 64 + int(l_fn[i_fi * 22 + 9]) * 16;
    }
  }
  l_sp[16] = i_pr;
  // Verify named @stack peak bounds (E_STACK_OVF / E_STACK_CACHE_OVF)
  for i_si in 0..int(l_sp[35]) {
    s_c = p_str(in s_pool, int(l_sp[64 + i_si * 8]), int(l_sp[64 + i_si * 8 + 1]));
    i_sb = int(l_sp[64 + i_si * 8 + 2]);
    i_sz = int(l_sp[64 + i_si * 8 + 4]);
    if i_sb > 0 && i_sz > i_sb {
      add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_STACK_OVF", 1, "@stack(" + s_c + ")", "Named stack '" + s_c + "' overflow", "increase_@stack_" + s_c, i_sz, i_sb);
    }
    i_sc = int(l_sp[64 + i_si * 8 + 3]);
    i_ty = int(l_sp[64 + i_si * 8 + 5]);
    if i_sc >= 0 && i_ty > i_sc {
      add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_STACK_CACHE_OVF", 1, "@stack(" + s_c + ")", "Named stack '" + s_c + "' cache overflow", "increase_stack_cache_" + s_c, i_ty, i_sc);
    }
  }
}

// ============================================================================
// SECTION 5: Pass 4.5 Optimizer (Constant Folding, Strength Red, FMA, DCE)
// ============================================================================

@max_depth(64)
fn opt_expr_self(in i_eid, inout l_sp, inout l_ex, inout l_aux, inout s_pool) -> i64 {
  if i_eid < 0 { return -1; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_ec = int(l_ex[i_b + 3]);
  i_eo = int(l_ex[i_b + 4]);
  i_el = int(l_ex[i_b + 5]);
  i_ln = int(l_ex[i_b + 8]);
  i_k1 = 0; i_k2 = 0; i_m = 0; i_t1 = 0; i_t2 = 0;
  f_a = 0.0; f_b = 0.0; f_r = 0.0;
  b_fold = false; b_is_b = false; b_bv = false;
  s_op = "";

  if i_k == 7 {
    i_ea = opt_expr_self(i_ea, inout l_sp, inout l_ex, inout l_aux, inout s_pool);
    l_ex[i_b + 1] = i_ea;
    s_op = p_str(in s_pool, i_eo, i_el);
    i_k1 = int(l_ex[i_ea * 9]);
    if s_op == "-" && (i_k1 == 1 || i_k1 == 2) {
      l_ex[i_b] = i_k1;
      l_ex[i_b + 6] = -l_ex[i_ea * 9 + 6];
      l_ex[i_b + 7] = int(l_ex[i_ea * 9 + 7]);
      l_sp[12] = int(l_sp[12]) + 1;
      return i_eid;
    }
    if s_op == "!" && i_k1 == 3 {
      l_ex[i_b] = 3;
      if l_ex[i_ea * 9 + 6] == 0.0 { l_ex[i_b + 6] = 1.0; } else { l_ex[i_b + 6] = 0.0; }
      l_ex[i_b + 7] = 4;
      l_sp[12] = int(l_sp[12]) + 1;
      return i_eid;
    }
    if s_op == "-" && i_k1 == 7 && p_str(in s_pool, int(l_ex[i_ea * 9 + 4]), int(l_ex[i_ea * 9 + 5])) == "-" {
      l_sp[12] = int(l_sp[12]) + 1;
      return int(l_ex[i_ea * 9 + 1]);
    }
    return i_eid;
  }
  if i_k == 6 {
    i_ea = opt_expr_self(i_ea, inout l_sp, inout l_ex, inout l_aux, inout s_pool);
    i_eb = opt_expr_self(i_eb, inout l_sp, inout l_ex, inout l_aux, inout s_pool);
    l_ex[i_b + 1] = i_ea;
    l_ex[i_b + 2] = i_eb;
    s_op = p_str(in s_pool, i_eo, i_el);
    i_k1 = int(l_ex[i_ea * 9]);
    i_k2 = int(l_ex[i_eb * 9]);

    // Constant Folding (INT / FLT)
    if (i_k1 == 1 || i_k1 == 2) && (i_k2 == 1 || i_k2 == 2) {
      f_a = l_ex[i_ea * 9 + 6];
      f_b = l_ex[i_eb * 9 + 6];
      b_fold = true;
      if s_op == "+" { f_r = f_a + f_b; }
      else if s_op == "-" { f_r = f_a - f_b; }
      else if s_op == "*" { f_r = f_a * f_b; }
      else if s_op == "/" && f_b != 0.0 { f_r = f_a / f_b; }
      else if s_op == "==" { b_is_b = true; b_bv = abs(f_a - f_b) < 1e-12; }
      else if s_op == "!=" { b_is_b = true; b_bv = abs(f_a - f_b) >= 1e-12; }
      else if s_op == "<"  { b_is_b = true; b_bv = f_a < f_b; }
      else if s_op == "<=" { b_is_b = true; b_bv = f_a <= f_b; }
      else if s_op == ">"  { b_is_b = true; b_bv = f_a > f_b; }
      else if s_op == ">=" { b_is_b = true; b_bv = f_a >= f_b; }
      else { b_fold = false; }

      if b_fold {
        l_sp[12] = int(l_sp[12]) + 1;
        if b_is_b {
          l_ex[i_b] = 3; l_ex[i_b + 7] = 4;
          if b_bv { l_ex[i_b + 6] = 1.0; } else { l_ex[i_b + 6] = 0.0; }
        } else if i_k1 == 1 && i_k2 == 1 && s_op != "/" {
          l_ex[i_b] = 1; l_ex[i_b + 7] = 1; l_ex[i_b + 6] = f_r;
        } else {
          l_ex[i_b] = 2; l_ex[i_b + 7] = 3; l_ex[i_b + 6] = f_r;
        }
        return i_eid;
      }
    }

    // Algebraic identities on float/vec
    i_t1 = int(l_ex[i_ea * 9 + 7]);
    i_t2 = int(l_ex[i_eb * 9 + 7]);
    if s_op == "+" && (i_k2 == 1 || i_k2 == 2) && l_ex[i_eb * 9 + 6] == 0.0 && i_t1 != 1 && i_t1 != 2 && (i_t1 == 3 || i_t1 == 7 || i_t1 == 8 || i_t1 == 9) {
      l_sp[12] = int(l_sp[12]) + 1;
      return i_ea;
    }
    if s_op == "+" && (i_k1 == 1 || i_k1 == 2) && l_ex[i_ea * 9 + 6] == 0.0 && i_t2 != 1 && i_t2 != 2 && (i_t2 == 3 || i_t2 == 7 || i_t2 == 8 || i_t2 == 9) {
      l_sp[12] = int(l_sp[12]) + 1;
      return i_eb;
    }
    if s_op == "-" && (i_k2 == 1 || i_k2 == 2) && l_ex[i_eb * 9 + 6] == 0.0 && i_t1 != 1 && i_t1 != 2 && (i_t1 == 3 || i_t1 == 7 || i_t1 == 8 || i_t1 == 9) {
      l_sp[12] = int(l_sp[12]) + 1;
      return i_ea;
    }
    if s_op == "*" && (i_k2 == 1 || i_k2 == 2) && l_ex[i_eb * 9 + 6] == 1.0 && (i_k2 == 2 || (i_t1 != 3 && i_t1 != 1 && i_t1 != 2)) && (i_t1 == 3 || i_t1 == 7 || i_t1 == 8 || i_t1 == 9) {
      l_sp[12] = int(l_sp[12]) + 1;
      return i_ea;
    }
    if s_op == "*" && (i_k1 == 1 || i_k1 == 2) && l_ex[i_ea * 9 + 6] == 1.0 && (i_k1 == 2 || (i_t2 != 3 && i_t2 != 1 && i_t2 != 2)) && (i_t2 == 3 || i_t2 == 7 || i_t2 == 8 || i_t2 == 9) {
      l_sp[12] = int(l_sp[12]) + 1;
      return i_eb;
    }
    if s_op == "/" && (i_k2 == 1 || i_k2 == 2) && l_ex[i_eb * 9 + 6] == 1.0 && i_t1 != 1 && i_t1 != 2 && (i_t1 == 3 || i_t1 == 7 || i_t1 == 8 || i_t1 == 9) {
      l_sp[12] = int(l_sp[12]) + 1;
      return i_ea;
    }
    if s_op == "*" && (i_k2 == 1 || i_k2 == 2) && l_ex[i_eb * 9 + 6] == 0.0 && i_t1 == 3 && (i_k1 == 1 || i_k1 == 2 || i_k1 == 5) {
      l_sp[12] = int(l_sp[12]) + 1;
      l_ex[i_b] = 2; l_ex[i_b + 7] = 3; l_ex[i_b + 6] = 0.0;
      return i_eid;
    }
    if s_op == "*" && (i_k1 == 1 || i_k1 == 2) && l_ex[i_ea * 9 + 6] == 0.0 && i_t2 == 3 && (i_k2 == 1 || i_k2 == 2 || i_k2 == 5) {
      l_sp[12] = int(l_sp[12]) + 1;
      l_ex[i_b] = 2; l_ex[i_b + 7] = 3; l_ex[i_b + 6] = 0.0;
      return i_eid;
    }

    // Strength reduction: 1.0 / sqrt(x) -> rsqrt(x) and arbitrary constant float div -> multiply reciprocal
    if s_op == "/" && (i_k1 == 1 || i_k1 == 2) && abs(l_ex[i_ea * 9 + 6] - 1.0) < 1e-12 && i_k2 == 14 && p_str(in s_pool, int(l_ex[i_eb * 9 + 4]), int(l_ex[i_eb * 9 + 5])) == "sqrt" && int(l_ex[i_eb * 9 + 2]) == 1 {
      l_sp[14] = int(l_sp[14]) + 1;
      l_ex[i_b] = 14;
      l_ex[i_b + 1] = int(l_ex[i_eb * 9 + 1]);
      l_ex[i_b + 2] = 1;
      l_ex[i_b + 4] = str_len(s_pool); s_pool += "rsqrt"; l_ex[i_b + 5] = 5;
      l_ex[i_b + 7] = int(l_ex[i_eb * 9 + 7]);
      return i_eid;
    }
    if s_op == "/" && i_k2 == 2 && int(l_ex[i_ea * 9 + 7]) != 5 {
      f_b = l_ex[i_eb * 9 + 6];
      if abs(f_b) > 1e-12 && abs(f_b - 1.0) > 1e-12 && abs(f_b + 1.0) > 1e-12 {
        f_r = 1.0 / f_b;
        l_sp[14] = int(l_sp[14]) + 1;
        l_ex[i_b + 4] = str_len(s_pool); s_pool += "*"; l_ex[i_b + 5] = 1;
        l_ex[i_eb * 9 + 6] = f_r;
        return i_eid;
      }
    }

    // Hardware FMA Fusion: (a * b) + c or c + (a * b) -> fma(a, b, c) when f64 or matching vec
    if s_op == "+" {
      if i_k1 == 6 && p_str(in s_pool, int(l_ex[i_ea * 9 + 4]), int(l_ex[i_ea * 9 + 5])) == "*" {
        i_m = int(l_ex[i_eb * 9 + 7]);
        i_k = int(l_ex[i_ea * 9 + 1]);
        i_k2 = int(l_ex[i_ea * 9 + 2]);
        if int(l_ex[i_k * 9 + 7]) == i_m && int(l_ex[i_k2 * 9 + 7]) == i_m && (i_m == 3 || i_m == 7 || i_m == 8 || i_m == 9) {
          l_sp[13] = int(l_sp[13]) + 1;
          l_sp[10] = int(l_sp[10]) + 1;
          i_k = l_aux.len();
          l_aux.push(int(l_ex[i_ea * 9 + 1]));
          l_aux.push(int(l_ex[i_ea * 9 + 2]));
          l_aux.push(i_eb);
          l_ex[i_b] = 14;
          l_ex[i_b + 1] = i_k;
          l_ex[i_b + 2] = 3;
          l_ex[i_b + 4] = str_len(s_pool); s_pool += "fma"; l_ex[i_b + 5] = 3;
          l_ex[i_b + 7] = i_m;
          return i_eid;
        }
      }
      if i_k2 == 6 && p_str(in s_pool, int(l_ex[i_eb * 9 + 4]), int(l_ex[i_eb * 9 + 5])) == "*" {
        i_m = int(l_ex[i_ea * 9 + 7]);
        i_k = int(l_ex[i_eb * 9 + 1]);
        i_k1 = int(l_ex[i_eb * 9 + 2]);
        if int(l_ex[i_k * 9 + 7]) == i_m && int(l_ex[i_k1 * 9 + 7]) == i_m && (i_m == 3 || i_m == 7 || i_m == 8 || i_m == 9) {
          l_sp[13] = int(l_sp[13]) + 1;
          l_sp[10] = int(l_sp[10]) + 1;
          i_k2 = l_aux.len();
          l_aux.push(i_k);
          l_aux.push(i_k1);
          l_aux.push(i_ea);
          l_ex[i_b] = 14;
          l_ex[i_b + 1] = i_k2;
          l_ex[i_b + 2] = 3;
          l_ex[i_b + 4] = str_len(s_pool); s_pool += "fma"; l_ex[i_b + 5] = 3;
          l_ex[i_b + 7] = i_m;
          return i_eid;
        }
      }
    }
    return i_eid;
  }
  if i_k == 8 || i_k == 16 {
    l_ex[i_b + 1] = opt_expr_self(i_ea, inout l_sp, inout l_ex, inout l_aux, inout s_pool);
    return i_eid;
  }
  if i_k == 9 || i_k == 10 || i_k == 14 || i_k == 15 {
    for i_m in 0..i_eb {
      l_aux[i_ea + i_m] = opt_expr_self(int(l_aux[i_ea + i_m]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
    }
    if i_k == 14 {
      s_op = p_str(in s_pool, i_eo, i_el);
      if s_op == "pow" && i_eb == 2 {
        i_k1 = int(l_aux[i_ea]);
        i_k2 = int(l_aux[i_ea + 1]);
        if int(l_ex[i_k2 * 9]) == 2 {
          f_b = l_ex[i_k2 * 9 + 6];
          if abs(f_b - 2.0) < 1e-12 && (int(l_ex[i_k1 * 9]) == 1 || int(l_ex[i_k1 * 9]) == 2 || int(l_ex[i_k1 * 9]) == 5) {
            l_sp[14] = int(l_sp[14]) + 1;
            l_ex[i_b] = 6; l_ex[i_b + 1] = i_k1; l_ex[i_b + 2] = i_k1;
            l_ex[i_b + 4] = str_len(s_pool); s_pool += "*"; l_ex[i_b + 5] = 1;
            l_ex[i_b + 7] = int(l_ex[i_k1 * 9 + 7]);
            return i_eid;
          }
          if abs(f_b - 0.5) < 1e-12 {
            l_sp[14] = int(l_sp[14]) + 1;
            l_ex[i_b + 2] = 1;
            l_ex[i_b + 4] = str_len(s_pool); s_pool += "sqrt"; l_ex[i_b + 5] = 4;
            return i_eid;
          }
          if abs(f_b - 1.0) < 1e-12 {
            l_sp[12] = int(l_sp[12]) + 1;
            return i_k1;
          }
        }
      }
      if s_op == "select" && i_eb == 3 {
        i_k1 = int(l_aux[i_ea]);
        if int(l_ex[i_k1 * 9]) == 3 {
          l_sp[12] = int(l_sp[12]) + 1;
          if l_ex[i_k1 * 9 + 6] != 0.0 { return int(l_aux[i_ea + 1]); }
          return int(l_aux[i_ea + 2]);
        }
      }
    }
    return i_eid;
  }
  if i_k == 11 || i_k == 12 || i_k == 13 {
    l_ex[i_b + 1] = opt_expr_self(i_ea, inout l_sp, inout l_ex, inout l_aux, inout s_pool);
    l_ex[i_b + 2] = opt_expr_self(i_eb, inout l_sp, inout l_ex, inout l_aux, inout s_pool);
    if i_ec >= 0 { l_ex[i_b + 3] = opt_expr_self(i_ec, inout l_sp, inout l_ex, inout l_aux, inout s_pool); }
    return i_eid;
  }
  return i_eid;
}

@max_depth(64)
fn opt_block_self(in i_as, in i_cnt, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool) -> void {
  i_m = 0;
  i_sid = 0;
  b_dead = false;
  i_sk = 0;
  i_b = 0;
  i_cond = 0;
  for i_m in 0..i_cnt {
    i_sid = int(l_aux[i_as + i_m]);
    i_b = i_sid * 12;
    if b_dead {
      l_st[i_b + 11] = 1;
      l_sp[15] = int(l_sp[15]) + 1;
    } else {
      i_sk = int(l_st[i_b]);
      if i_sk == 1 {
        l_st[i_b + 2] = opt_expr_self(int(l_st[i_b + 2]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
      } else if i_sk == 2 {
        l_st[i_b + 2] = opt_expr_self(int(l_st[i_b + 2]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
        if int(l_st[i_b + 3]) >= 0 { l_st[i_b + 3] = opt_expr_self(int(l_st[i_b + 3]), inout l_sp, inout l_ex, inout l_aux, inout s_pool); }
        l_st[i_b + 4] = opt_expr_self(int(l_st[i_b + 4]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
      } else if i_sk == 5 {
        opt_block_self(int(l_st[i_b + 1]), int(l_st[i_b + 2]), inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool);
      } else if i_sk == 10 {
        i_cond = opt_expr_self(int(l_st[i_b + 1]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
        l_st[i_b + 1] = i_cond;
        opt_block_self(int(l_st[i_b + 2]), int(l_st[i_b + 3]), inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool);
        opt_block_self(int(l_st[i_b + 4]), int(l_st[i_b + 5]), inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool);
      } else if i_sk == 20 {
        l_st[i_b + 1] = opt_expr_self(int(l_st[i_b + 1]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
        i_cond = 0;
        for i_cond in 0..int(l_st[i_b + 7]) {
          opt_block_self(int(l_aux[int(l_st[i_b + 4]) + i_cond * 4 + 2]), int(l_aux[int(l_st[i_b + 4]) + i_cond * 4 + 3]), inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool);
        }
        if int(l_st[i_b + 6]) > 0 {
          opt_block_self(int(l_st[i_b + 5]), int(l_st[i_b + 6]), inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool);
        }
      } else if i_sk == 11 {
        l_st[i_b + 1] = opt_expr_self(int(l_st[i_b + 1]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
        l_st[i_b + 2] = opt_expr_self(int(l_st[i_b + 2]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
        opt_block_self(int(l_st[i_b + 4]), int(l_st[i_b + 5]), inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool);
      } else if i_sk == 12 {
        l_st[i_b + 1] = opt_expr_self(int(l_st[i_b + 1]), inout l_sp, inout l_ex, inout l_aux, inout s_pool);
        opt_block_self(int(l_st[i_b + 3]), int(l_st[i_b + 4]), inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool);
      } else if i_sk == 13 || i_sk == 14 || i_sk == 17 {
        if int(l_st[i_b + 1]) >= 0 { l_st[i_b + 1] = opt_expr_self(int(l_st[i_b + 1]), inout l_sp, inout l_ex, inout l_aux, inout s_pool); }
        if i_sk == 13 { b_dead = true; }
      } else if i_sk == 15 || i_sk == 16 {
        b_dead = true;
      }
    }
  }
}

fn optimize_all_self(inout l_sp, inout l_ex, inout l_st, inout l_aux, in l_fn, inout s_pool) -> void {
  i_fi = 0;
  for i_fi in 0..(l_fn.len() / 22) {
    if int(l_fn[i_fi * 22 + 19]) == 1 {
      opt_block_self(int(l_fn[i_fi * 22 + 8]), int(l_fn[i_fi * 22 + 9]), inout l_sp, inout l_ex, inout l_st, inout l_aux, inout s_pool);
    }
  }
}

// ============================================================================
// SECTION 6: Multi-Target Codegen (SC-IR, C11, WGSL, Standalone Optimized Rust)
// ============================================================================

@max_depth(64)
fn rs_expr_ty(in i_eid, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx) -> str {
  if i_eid < 0 { return "f64"; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_eo = int(l_ex[i_b + 4]);
  i_el = int(l_ex[i_b + 5]);
  i_p = 0; i_e = 0; i_m = 0;
  s_nm = ""; s_key = ""; s_lt = ""; s_rt = ""; s_op = "";

  if i_k == 1 { return "i64"; }
  if i_k == 2 { return "f64"; }
  if i_k == 3 { return "bool"; }
  if i_k == 4 { return "str"; }
  if i_k == 9 || i_k == 13 { return "list"; }
  if i_k == 10 {
    if i_eb == 2 { return "vec2"; }
    if i_eb == 3 { return "vec3"; }
    return "vec4";
  }
  if i_k == 11 { return "mat"; }
  if i_k == 5 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    s_key = "|" + s_nm + ":";
    i_p = str_find(s_vars, s_key, 0);
    if i_p >= 0 {
      i_p += str_len(s_key);
      i_e = str_find(s_vars, "|", i_p);
      if i_e > i_p { return str_slice(s_vars, i_p, i_e); }
    }
    s_lt = preset_type(in s_nm);
    if str_len(s_lt) > 0 { return s_lt; }
    return "f64";
  }
  if i_k == 8 || i_k == 7 {
    if i_k == 7 && p_str(in s_pool, i_eo, i_el) == "!" { return "bool"; }
    return rs_expr_ty(i_ea, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
  }
  if i_k == 6 {
    s_op = p_str(in s_pool, i_eo, i_el);
    if s_op == "==" || s_op == "!=" || s_op == "<" || s_op == "<=" || s_op == ">" || s_op == ">=" || s_op == "&&" || s_op == "||" {
      return "bool";
    }
    s_lt = rs_expr_ty(i_ea, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
    s_rt = rs_expr_ty(i_eb, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
    if s_lt == "str" || s_rt == "str" { return "str"; }
    if s_lt == "vec4" || s_rt == "vec4" { return "vec4"; }
    if s_lt == "quat" || s_rt == "quat" { return "quat"; }
    if s_lt == "rgba" || s_rt == "rgba" { return "rgba"; }
    if s_lt == "vec3" || s_rt == "vec3" { return "vec3"; }
    if s_lt == "vec2" || s_rt == "vec2" { return "vec2"; }
    if s_lt == "f64" || s_rt == "f64" || s_op == "/" { return "f64"; }
    return s_lt;
  }
  if i_k == 12 { return "f64"; }
  if i_k == 14 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    if s_nm == "vec2" || s_nm == "oct_encode" { return "vec2"; }
    if s_nm == "vec3" || s_nm == "cross" || s_nm == "reflect" || s_nm == "refract" || s_nm == "quat_rotate" || s_nm == "unpack_q10" || s_nm == "oct_decode" || s_nm == "bit_unpack_sdf_pos" { return "vec3"; }
    if s_nm == "vec" || s_nm == "vec4" || s_nm == "mat4_mul_vec" { return "vec4"; }
    if s_nm == "rgba" { return "rgba"; }
    if s_nm == "quat" || s_nm == "quat_axis_angle" || s_nm == "quat_mul" || s_nm == "quat_slerp" { return "quat"; }
    if s_nm == "img" { return "img"; }
    if str_starts_with(s_nm, "mat4_") || s_nm == "mat" { return "mat"; }
    if s_nm == "altbt_str" { return "str"; }
    if str_starts_with(s_nm, "altbt_") { return "i64"; }
    if s_nm == "len" || s_nm == "int" || s_nm == "sizeof" || s_nm == "reflect_stack_live" || s_nm == "reflect_stack_reclaimed" || s_nm == "reflect_stack_cap" || s_nm == "reflect_gc_sweep" || s_nm == "reflect_fields_count" || s_nm == "args_len" || s_nm == "pid" || s_nm == "exit_code" || s_nm == "write_file" || s_nm == "remove_file" || s_nm == "exec_cmd" || s_nm == "str_len" || s_nm == "str_byte" || s_nm == "str_find" || s_nm == "str_to_int" || s_nm == "str_split_count" || s_nm == "win_create" || s_nm == "win_poll_event" || s_nm == "win_ev_x" || s_nm == "win_ev_y" || s_nm == "win_width" || s_nm == "win_height" || s_nm == "win_first_vis_line" || s_nm == "win_combo_get_ex" || s_nm == "win_combo_get_fmt" || s_nm == "win_draw_bmp" || s_nm == "win_set_icon_bmp" || s_nm == "game_create" || s_nm == "game_poll" || s_nm == "game_present" || s_nm == "bit_and" || s_nm == "bit_or" || s_nm == "bit_xor" || s_nm == "bit_shl" || s_nm == "bit_shr" || s_nm == "bit_not" || s_nm == "bit_popcnt" || s_nm == "bit_clz" || s_nm == "bit_ctz" || s_nm == "bit_rol" || s_nm == "bit_ror" || s_nm == "bit_rev" || s_nm == "bit_bswap" || s_nm == "bit_pdep" || s_nm == "bit_pext" || s_nm == "bit_blend" || s_nm == "bit_field_get" || s_nm == "bit_field_set" || s_nm == "bit_gray_enc" || s_nm == "bit_gray_dec" || s_nm == "bit_zigzag_enc" || s_nm == "bit_zigzag_dec" || s_nm == "bit_morton2_enc" || s_nm == "bit_morton2_dec_x" || s_nm == "bit_morton2_dec_y" || s_nm == "bit_morton3_enc" || s_nm == "bit_morton3_dec" || s_nm == "swar_pack4" || s_nm == "swar_unpack4" || s_nm == "swar_add4" || s_nm == "swar_sub4" || s_nm == "swar_avg4" || s_nm == "swar_shl4" || s_nm == "swar_shr4" || s_nm == "swar_rgba_lerp" || s_nm == "bit_pack_sdf64" || s_nm == "call_depth" || s_nm == "call_ctx" || s_nm == "call_set_stride" || s_nm == "call_set_mode" || s_nm == "call_shl" || s_nm == "call_shr" || s_nm == "call_ror" || s_nm == "call_mask" || s_nm == "call_slice" || s_nm == "call_pack_frame" || s_nm == "call_bit_hash" || s_nm == "call_switch_key" || s_nm == "bit_switch_idx" || s_nm == "poly_num" || s_nm == "poly_shell" || s_nm == "poly_enc" || s_nm == "poly_dec_a" || s_nm == "poly_dec_b" || s_nm == "poly_tri_enc" || s_nm == "poly_tri_dec_a" || s_nm == "poly_tri_dec_b" || s_nm == "poly_sq_enc" || s_nm == "poly_sq_dec_a" || s_nm == "poly_sq_dec_b" || s_nm == "poly_cheb_enc" || s_nm == "poly_cheb_dec_a" || s_nm == "poly_cheb_dec_b" || s_nm == "poly_hex_enc" || s_nm == "poly_hex_dec_q" || s_nm == "poly_hex_dec_r" || s_nm == "poly_dia_enc" || s_nm == "poly_dia_dec_x" || s_nm == "poly_dia_dec_y" || s_nm == "poly_tet_enc" || s_nm == "poly_tet_dec" || s_nm == "poly_pyr_enc" || s_nm == "poly_pyr_dec" || s_nm == "poly_cube_enc" || s_nm == "poly_cube_dec" || s_nm == "poly_call_enc" || s_nm == "pack_q16" || s_nm == "pack_q10" || s_nm == "sae_safe_write_text" || s_nm == "sae_sdat_write" || s_nm == "sql_exec" || s_nm == "sae_pack" || s_nm == "sae_pack_bundle" || s_nm == "sae_uninstall_pkg" || s_nm == "game_play_wav" || s_nm == "sae_extract_icon" || s_nm == "sae_exec_sandboxed" || s_nm == "sae_zip_pack" || s_nm == "sae_pack_sai" { return "i64"; }
    if s_nm == "file_exists" || s_nm == "str_starts_with" || s_nm == "str_ends_with" || s_nm == "str_contains" || s_nm == "game_key_down" || s_nm == "game_key_pressed" || s_nm == "sae_verify" || s_nm == "sae_verify_sai" { return "bool"; }
    if s_nm == "str" || s_nm == "typeof" || s_nm == "stack_of" || s_nm == "reflect_stack_info" || s_nm == "reflect_fn_sig" || s_nm == "arg_at" || s_nm == "read_file" || s_nm == "list_dir" || s_nm == "path_dir" || s_nm == "path_name" || s_nm == "exe_dir" || s_nm == "temp_dir" || s_nm == "exec_capture" || s_nm == "str_slice" || s_nm == "str_replace" || s_nm == "str_trim" || s_nm == "str_from_byte" || s_nm == "str_split_at" || s_nm == "str_escape_json" || s_nm == "str_quote" || s_nm == "win_get_editor" || s_nm == "win_open_dlg" || s_nm == "win_save_dlg" || s_nm == "win_open_sae_dlg" || s_nm == "game_gpu_info" || s_nm == "sha256_str" || s_nm == "sha256_file" || s_nm == "compress_lz" || s_nm == "decompress_lz" || s_nm == "sae_file_validate" || s_nm == "sae_file_info" || s_nm == "sae_safe_read_text" || s_nm == "sae_sdat_read" || s_nm == "sae_svg_check" || s_nm == "sql_query" || s_nm == "sae_inspect" || s_nm == "sae_exec_capture_sandboxed" || s_nm == "sae_media_list" || s_nm == "sae_lib_dir" || s_nm == "sae_install_pkg" || s_nm == "sae_lib_scan" || s_nm == "sae_json_validate" || s_nm == "sae_json_get" || s_nm == "sae_zip_list" || s_nm == "sae_zip_read" || s_nm == "sae_inspect_sai" || s_nm == "sae_install_sai" || s_nm == "sae_base_exs_dir" || s_nm == "sae_install_runner_system" || s_nm == "sc_top_eval" || s_nm == "sc_top_batch" || s_nm == "sc_dynaveo" || s_nm == "sc_dynaveo_get" || s_nm == "sc_neural_note" || s_nm == "sae_env" || s_nm == "sae_profile" || s_nm == "sae_ai_cmd" { return "str"; }
    if s_nm == "float" || s_nm == "reflect_gc_efficiency" || s_nm == "dot" || s_nm == "length" || s_nm == "distance" || s_nm == "clock_ms" || s_nm == "asin" || s_nm == "acos" || s_nm == "atan2" || s_nm == "step" || s_nm == "smoothstep" || s_nm == "str_to_float" || s_nm == "unpack_q16_x" || s_nm == "unpack_q16_y" || s_nm == "hash1" || s_nm == "noise2" || s_nm == "noise3" || s_nm == "fbm2" || s_nm == "fbm3" || s_nm == "list_sum" || s_nm == "list_dot" || s_nm == "bit_bayer4" || s_nm == "bit_hash_f01" || s_nm == "poly_proc_f01" { return "f64"; }
    if s_nm == "abs" || s_nm == "min" || s_nm == "max" || s_nm == "floor" || s_nm == "ceil" || s_nm == "fract" || s_nm == "sign" || s_nm == "sqrt" || s_nm == "rsqrt" || s_nm == "saturate" || s_nm == "sin" || s_nm == "cos" || s_nm == "tan" || s_nm == "exp" || s_nm == "log" || s_nm == "pow" || s_nm == "modf" || s_nm == "fma" || s_nm == "clamp" || s_nm == "mix" || s_nm == "normalize" {
      if i_eb > 0 { return rs_expr_ty(int(l_aux[i_ea]), in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx); }
      return "f64";
    }
    if s_nm == "select" && i_eb >= 2 {
      s_lt = rs_expr_ty(int(l_aux[i_ea + 1]), in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
      if i_eb >= 3 {
        s_rt = rs_expr_ty(int(l_aux[i_ea + 2]), in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
        if (s_lt == "i64" && s_rt == "f64") || (s_lt == "f64" && s_rt == "i64") { return "f64"; }
      }
      return s_lt;
    }
    for i_m in 0..(l_fn.len() / 22) {
      if p_str(in s_pool, int(l_fn[i_m * 22]), int(l_fn[i_m * 22 + 1])) == s_nm && ((str_len(s_mod_ctx) == 0 && int(l_fn[i_m * 22 + 5]) == 0) || (int(l_fn[i_m * 22 + 5]) > 0 && p_str(in s_pool, int(l_fn[i_m * 22 + 4]), int(l_fn[i_m * 22 + 5])) == s_mod_ctx)) {
        return code_to_ty(int(l_fn[i_m * 22 + 2]));
      }
    }
    return "f64";
  }
  if i_k == 15 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    s_key = p_str(in s_pool, int(l_aux[int(l_ex[i_b + 3])]), int(l_aux[int(l_ex[i_b + 3]) + 1]));
    for i_m in 0..(l_fn.len() / 22) {
      if int(l_fn[i_m * 22 + 5]) > 0 && p_str(in s_pool, int(l_fn[i_m * 22 + 4]), int(l_fn[i_m * 22 + 5])) == s_nm && p_str(in s_pool, int(l_fn[i_m * 22]), int(l_fn[i_m * 22 + 1])) == s_key {
        return code_to_ty(int(l_fn[i_m * 22 + 2]));
      }
    }
    if s_key == "len" || s_key == "cap" || s_key == "rows" || s_key == "cols" || s_key == "width" || s_key == "height" || s_key == "save_bmp" || s_key == "save_ppm" { return "i64"; }
    if s_key == "get" { return "rgba"; }
    return "f64";
  }
  if i_k == 16 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    if s_nm == "xy" || s_nm == "xz" || s_nm == "yz" || s_nm == "yx" || s_nm == "zy" || s_nm == "zx" || s_nm == "xx" || s_nm == "yy" || s_nm == "zz" || s_nm == "rg" || s_nm == "rb" || s_nm == "gb" { return "vec2"; }
    if s_nm == "xyz" || s_nm == "xzy" || s_nm == "yxz" || s_nm == "zyx" || s_nm == "rgb" || s_nm == "bgr" { return "vec3"; }
    if s_nm == "xyzw" || s_nm == "rgba" || s_nm == "bgra" { return "vec4"; }
    if s_nm == "width" || s_nm == "height" || s_nm == "rows" || s_nm == "cols" { return "i64"; }
    return "f64";
  }
  return "f64";
}

fn rs_ty_name(in s_pt) -> str {
  if s_pt == "i64" || s_pt == "u64" { return "i64"; }
  if s_pt == "f64" { return "f64"; }
  if s_pt == "bool" { return "bool"; }
  if s_pt == "str" { return "String"; }
  if s_pt == "list" { return "ScList"; }
  if s_pt == "vec2" { return "ScVec2"; }
  if s_pt == "vec3" { return "ScVec3"; }
  if s_pt == "vec4" || s_pt == "quat" || s_pt == "rgba" { return "ScVec4"; }
  if s_pt == "mat" { return "ScMat"; }
  if s_pt == "img" { return "ScImg"; }
  if s_pt == "void" { return "()"; }
  return "f64";
}

fn format_float_lit(in f_v) -> str {
  s_r = str(f_v);
  if str_contains(s_r, ".") || str_contains(s_r, "e") || str_contains(s_r, "E") { return s_r; }
  return s_r + ".0";
}

fn vars_ty_get(in s_vars, in s_nm) -> str {
  s_key = "|" + s_nm + ":";
  i_p = str_find(s_vars, s_key, 0);
  if i_p < 0 { return ""; }
  i_p += str_len(s_key);
  i_e = str_find(s_vars, "|", i_p);
  if i_e > i_p { return str_slice(s_vars, i_p, i_e); }
  return "";
}

fn vars_meta_get(in s_vars, in s_nm, in i_field) -> str {
  s_key = "|@S:" + s_nm + "=";
  i_p = str_find(s_vars, s_key, 0);
  if i_p < 0 { return ""; }
  i_p += str_len(s_key);
  i_e = str_find(s_vars, "|", i_p);
  if i_e <= i_p { return ""; }
  return str_split_at(str_slice(s_vars, i_p, i_e), ":", i_field);
}

@max_depth(64)
fn emit_rs_expr(
  in i_eid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool,
  inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp
) -> str {
  if i_eid < 0 { return "0_i64"; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_ec = int(l_ex[i_b + 3]);
  i_eo = int(l_ex[i_b + 4]);
  i_el = int(l_ex[i_b + 5]);
  f_v = l_ex[i_b + 6];

  s_nm = ""; s_op = ""; s_ls = ""; s_rs = ""; s_lt = ""; s_rt = "";
  s_res = ""; s_scratch = ""; s_lbl = ""; s_saved = ""; s_lhs = "";
  i_m = 0; i_ae = 0; i_fi = 0; i_ps = 0; i_pc = 0; i_pm = 0; i_pt = 0;
  b_handled = false;

  if i_k == 1 { return str(int(f_v)) + "_i64"; }
  if i_k == 2 { return format_float_lit(f_v); }
  if i_k == 3 {
    if f_v != 0.0 { return "true"; }
    return "false";
  }
  if i_k == 4 { return str_quote(p_str(in s_pool, i_eo, i_el)) + ".to_string()"; }
  if i_k == 5 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    if str_contains(s_mut_sc, "|" + s_nm + "|") { return "(*" + s_nm + ")"; }
    if rs_expr_ty(i_eid, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx) == "str" {
      return s_nm + ".clone()";
    }
    return s_nm;
  }
  if i_k == 8 {
    return emit_rs_expr(i_ea, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
  }
  if i_k == 7 {
    return "(" + p_str(in s_pool, i_eo, i_el) + emit_rs_expr(i_ea, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
  }
  if i_k == 6 {
    s_op = p_str(in s_pool, i_eo, i_el);
    s_lt = rs_expr_ty(i_ea, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
    s_rt = rs_expr_ty(i_eb, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
    s_ls = emit_rs_expr(i_ea, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_rs = emit_rs_expr(i_eb, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    if s_op == "+" && (s_lt == "str" || s_rt == "str") {
      return "format!(\"{}{}\", " + s_ls + ", " + s_rs + ")";
    }
    if (s_op == "==" || s_op == "!=") && s_lt == "str" && s_rt == "str" {
      return "((&(" + s_ls + ")).as_str() " + s_op + " (&(" + s_rs + ")).as_str())";
    }
    if s_op == "/" {
      if s_lt == "i64" { s_ls = "(" + s_ls + " as f64)"; }
      if s_rt == "i64" { s_rs = "(" + s_rs + " as f64)"; }
      return "(" + s_ls + " / " + s_rs + ")";
    }
    if (s_op == "+" || s_op == "-" || s_op == "*" || s_op == "%" || s_op == "==" || s_op == "!=" || s_op == "<" || s_op == "<=" || s_op == ">" || s_op == ">=") && s_lt != s_rt {
      if s_lt == "i64" { s_ls = "(" + s_ls + " as f64)"; }
      if s_rt == "i64" { s_rs = "(" + s_rs + " as f64)"; }
      return "(" + s_ls + " " + s_op + " " + s_rs + ")";
    }
    return "(" + s_ls + " " + s_op + " " + s_rs + ")";
  }
  if i_k == 9 {
    s_res = "";
    for i_m in 0..i_eb {
      if i_m > 0 { s_res += ", "; }
      i_ae = int(l_aux[i_ea + i_m]);
      s_scratch = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      if rs_expr_ty(i_ae, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx) == "i64" { s_scratch = "(" + s_scratch + " as f64)"; }
      s_res += s_scratch;
    }
    return "ScList::new(64, vec![" + s_res + "])";
  }
  if i_k == 10 {
    s_res = "";
    for i_m in 0..c_min(i_eb, 4) {
      if i_m > 0 { s_res += ", "; }
      i_ae = int(l_aux[i_ea + i_m]);
      s_scratch = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      if rs_expr_ty(i_ae, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx) == "i64" { s_scratch = "(" + s_scratch + " as f64)"; }
      s_res += s_scratch;
    }
    if i_eb == 2 { return "ScVec2::new(" + s_res + ")"; }
    if i_eb == 3 { return "ScVec3::new(" + s_res + ")"; }
    for i_m in i_eb..4 {
      if i_m > 0 { s_res += ", "; }
      s_res += "0.0";
    }
    return "ScVec4::new(" + s_res + ")";
  }
  if i_k == 11 {
    s_ls = emit_rs_expr(i_ea, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_rs = emit_rs_expr(i_eb, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_scratch = "0.0";
    if i_ec >= 0 { s_scratch = emit_rs_expr(i_ec, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }
    return "ScMat::new((" + s_ls + ") as usize, (" + s_rs + ") as usize, (" + s_scratch + ") as f64)";
  }
  if i_k == 12 {
    s_lt = rs_expr_ty(i_ea, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
    s_ls = emit_rs_expr(i_ea, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_rs = emit_rs_expr(i_eb, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    if s_lt == "vec2" || s_lt == "vec3" || s_lt == "vec4" || s_lt == "quat" || s_lt == "rgba" {
      return s_ls + ".0[(" + s_rs + ") as usize]";
    }
    if s_lt == "mat" {
      s_scratch = "0";
      if i_ec >= 0 { s_scratch = emit_rs_expr(i_ec, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }
      return s_ls + ".data[(" + s_rs + ") as usize * " + s_ls + ".cols + (" + s_scratch + ") as usize]";
    }
    return s_ls + ".data[(" + s_rs + ") as usize]";
  }
  if i_k == 13 {
    s_ls = emit_rs_expr(i_ea, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_rs = emit_rs_expr(i_eb, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_scratch = emit_rs_expr(i_ec, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    return "ScList::new(64, " + s_ls + ".data[(" + s_rs + ") as usize..(" + s_scratch + ") as usize].to_vec())";
  }
  if i_k == 16 {
    s_ls = emit_rs_expr(i_ea, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_nm = p_str(in s_pool, i_eo, i_el);
    if s_nm == "x" || s_nm == "r" { return s_ls + ".0[0]"; }
    if s_nm == "y" || s_nm == "g" { return s_ls + ".0[1]"; }
    if s_nm == "z" || s_nm == "b" { return s_ls + ".0[2]"; }
    if s_nm == "w" || s_nm == "a" { return s_ls + ".0[3]"; }
    if s_nm == "xy" || s_nm == "rg" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[0], __sw.0[1]) }"; }
    if s_nm == "xz" || s_nm == "rb" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[0], __sw.0[2]) }"; }
    if s_nm == "yz" || s_nm == "gb" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[1], __sw.0[2]) }"; }
    if s_nm == "yx" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[1], __sw.0[0]) }"; }
    if s_nm == "zy" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[2], __sw.0[1]) }"; }
    if s_nm == "zx" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[2], __sw.0[0]) }"; }
    if s_nm == "xx" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[0], __sw.0[0]) }"; }
    if s_nm == "yy" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[1], __sw.0[1]) }"; }
    if s_nm == "zz" { return "{ let __sw = " + s_ls + "; ScVec2::new(__sw.0[2], __sw.0[2]) }"; }
    if s_nm == "xyz" || s_nm == "rgb" { return "{ let __sw = " + s_ls + "; ScVec3::new(__sw.0[0], __sw.0[1], __sw.0[2]) }"; }
    if s_nm == "xzy" { return "{ let __sw = " + s_ls + "; ScVec3::new(__sw.0[0], __sw.0[2], __sw.0[1]) }"; }
    if s_nm == "yxz" { return "{ let __sw = " + s_ls + "; ScVec3::new(__sw.0[1], __sw.0[0], __sw.0[2]) }"; }
    if s_nm == "zyx" || s_nm == "bgr" { return "{ let __sw = " + s_ls + "; ScVec3::new(__sw.0[2], __sw.0[1], __sw.0[0]) }"; }
    if s_nm == "xyzw" || s_nm == "rgba" { return s_ls; }
    if s_nm == "bgra" { return "{ let __sw = " + s_ls + "; ScVec4::new(__sw.0[2], __sw.0[1], __sw.0[0], __sw.0[3]) }"; }
    if s_nm == "width" || s_nm == "height" || s_nm == "rows" || s_nm == "cols" { return s_ls + "." + s_nm + "()"; }
    return s_ls + "." + s_nm;
  }
  if i_k == 17 {
    i_m = int(l_sp[31]) + 1;
    l_sp[31] = i_m;
    s_lbl = "'reg_" + str(i_m);
    s_out += s_ind + "let __reg_val = " + s_lbl + ": {\n";
    s_saved = s_vars;
    b_handled = false;
    for i_fi in 0..i_eb {
      i_ae = int(l_aux[i_ea + i_fi]);
      if int(l_st[i_ae * 12]) == 14 {
        s_scratch = emit_rs_expr(int(l_st[i_ae * 12 + 1]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        s_out += s_ind + "  break " + s_lbl + " " + s_scratch + ";\n";
        b_handled = true;
      } else {
        emit_rs_stmt(i_ae, in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_lbl, inout l_sp);
      }
    }
    s_vars = s_saved;
    if !b_handled { s_out += s_ind + "  break " + s_lbl + " 0.0;\n"; }
    s_out += s_ind + "};\n";
    return "__reg_val";
  }
  if i_k == 15 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    s_op = p_str(in s_pool, int(l_aux[i_ec]), int(l_aux[i_ec + 1]));
    // Check library method call target.method
    i_fi = 0;
    while @bound(512) (i_fi < l_fn.len() / 22) {
      if int(l_fn[i_fi * 22 + 5]) > 0 && p_str(in s_pool, int(l_fn[i_fi * 22 + 4]), int(l_fn[i_fi * 22 + 5])) == s_nm && p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1])) == s_op {
        i_ps = int(l_fn[i_fi * 22 + 6]); i_pc = int(l_fn[i_fi * 22 + 7]);
        s_res = "";
        for i_m in 0..i_eb {
          if i_m > 0 { s_res += ", "; }
          i_ae = int(l_aux[i_ea + i_m]);
          s_scratch = "";
          if i_m < i_pc {
            i_pm = int(l_aux[i_ps + i_m * 7]);
            i_pt = int(l_aux[i_ps + i_m * 7 + 3]);
            if (i_pm == 1 || i_pm == 2 || i_pm == 4) && int(l_ex[i_ae * 9]) == 5 {
              s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
              if str_contains(s_mut_sc, "|" + s_lhs + "|") || str_contains(s_mut_sc, "|R:" + s_lhs + "|") { s_scratch = "&mut *" + s_lhs; }
              else { s_scratch = "&mut " + s_lhs; }
            } else if i_pm == 1 || i_pm == 2 || i_pm == 4 {
              s_scratch = "&mut " + emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
            } else if i_pm == 0 && (i_pt == 5 || i_pt == 6 || i_pt == 12 || i_pt == 13) && int(l_ex[i_ae * 9]) == 5 {
              s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
              if str_contains(s_mut_sc, "|I:" + s_lhs + "|") { s_scratch = s_lhs; }
              else if str_contains(s_mut_sc, "|R:" + s_lhs + "|") { s_scratch = "(&*" + s_lhs + ")"; }
              else { s_scratch = "&" + s_lhs; }
            } else if i_pm == 0 && (i_pt == 5 || i_pt == 6 || i_pt == 12 || i_pt == 13) {
              s_scratch = "&" + emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
            } else {
              s_scratch = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
            }
          } else {
            s_scratch = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
          }
          s_res += s_scratch;
        }
        return "lib_" + s_nm + "::" + s_op + "(" + s_res + ")";
      }
      i_fi += 1;
    }
    s_res = "";
    for i_m in 0..i_eb {
      if i_m > 0 { s_res += ", "; }
      i_ae = int(l_aux[i_ea + i_m]);
      s_lt = rs_expr_ty(i_ae, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
      s_scratch = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      if s_op == "push" && s_lt == "i64" { s_scratch = "(" + s_scratch + " as f64)"; }
      else if s_op == "extend" || s_op == "save_bmp" || s_op == "save_ppm" { s_scratch = "&" + s_scratch; }
      else if (s_op == "set" || s_op == "get") && i_m < 2 && s_lt != "i64" { s_scratch = "(" + s_scratch + " as i64)"; }
      s_res += s_scratch;
    }
    return s_nm + "." + s_op + "(" + s_res + ")";
  }
  if i_k == 14 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    if s_nm == "print" {
      if i_eb == 0 { return "println!()"; }
      s_op = ""; s_res = "";
      for i_m in 0..i_eb {
        if i_m > 0 { s_op += " "; s_res += ", "; }
        s_op += "{}";
        s_res += emit_rs_expr(int(l_aux[i_ea + i_m]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      }
      return "println!(\"" + s_op + "\", " + s_res + ")";
    }
    if s_nm == "len" && i_eb >= 1 { return emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ".len()"; }
    if s_nm == "int" && i_eb >= 1 { return "(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + " as i64)"; }
    if s_nm == "float" && i_eb >= 1 { return "(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + " as f64)"; }
    if s_nm == "str" && i_eb >= 1 { return "format!(\"{}\", " + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")"; }
    if s_nm == "clock_ms" { return "sc_clock_ms()"; }
    if s_nm == "args_len" || s_nm == "pid" || s_nm == "exe_dir" || s_nm == "temp_dir" || s_nm == "sae_profile" || s_nm == "sae_ai_cmd" || s_nm == "sae_lib_dir" { return "sc_" + s_nm + "()"; }
    if s_nm == "game_stop_audio" { return "game_stop_audio()"; }
    if s_nm == "game_play_wav" && i_eb >= 2 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return "game_play_wav((&(" + s_ls + ")).as_str(), (" + s_rs + ") as i64)";
    }
    if (s_nm == "sha256_str" || s_nm == "sha256_file" || s_nm == "compress_lz" || s_nm == "decompress_lz" || s_nm == "sae_file_validate" || s_nm == "sae_file_info" || s_nm == "sae_safe_read_text" || s_nm == "sae_sdat_read" || s_nm == "sae_svg_check" || s_nm == "sae_inspect" || s_nm == "sae_verify" || s_nm == "sae_env" || s_nm == "sae_media_list" || s_nm == "sae_lib_scan" || s_nm == "sae_json_validate" || s_nm == "sae_zip_list" || s_nm == "sae_verify_sai" || s_nm == "sae_inspect_sai" || s_nm == "sae_base_exs_dir") && i_eb >= 1 {
      return "sc_" + s_nm + "((&(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str())";
    }
    if (s_nm == "sc_top_eval" || s_nm == "sc_top_batch" || s_nm == "sc_neural_note") && i_eb >= 1 {
      return s_nm + "((&(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str())";
    }
    if (s_nm == "sc_dynaveo" || s_nm == "sc_dynaveo_get") && i_eb >= 2 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return s_nm + "((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str())";
    }
    if (s_nm == "sae_safe_write_text" || s_nm == "sql_exec" || s_nm == "sql_query" || s_nm == "sae_extract_icon" || s_nm == "sae_install_pkg" || s_nm == "sae_uninstall_pkg" || s_nm == "sae_json_get" || s_nm == "sae_zip_read" || s_nm == "sae_zip_pack" || s_nm == "sae_install_sai") && i_eb >= 2 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return "sc_" + s_nm + "((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str())";
    }
    if s_nm == "sae_install_runner_system" && i_eb >= 4 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_scratch = emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_res = emit_rs_expr(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return "sc_sae_install_runner_system((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str(), (" + s_scratch + ") as i64, (" + s_res + ") as i64)";
    }
    if s_nm == "sae_pack_bundle" && i_eb >= 5 {
      s_res = "";
      for i_m in 0..5 {
        if i_m > 0 { s_res += ", "; }
        s_res += "(&(" + emit_rs_expr(int(l_aux[i_ea + i_m]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str()";
      }
      return "sc_sae_pack_bundle(" + s_res + ")";
    }
    if (s_nm == "sae_sdat_write" || s_nm == "sae_pack_sai") && i_eb >= 3 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_scratch = emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return "sc_" + s_nm + "((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str(), (&(" + s_scratch + ")).as_str())";
    }
    if (s_nm == "sae_pack" || s_nm == "sae_exec_sandboxed" || s_nm == "sae_exec_capture_sandboxed") && i_eb >= 4 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_scratch = emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_res = emit_rs_expr(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return "sc_" + s_nm + "((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str(), (&(" + s_scratch + ")).as_str(), (&(" + s_res + ")).as_str())";
    }
    if (s_nm == "arg_at" || s_nm == "exit_code" || s_nm == "str_from_byte") && i_eb >= 1 {
      return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
    }
    if (s_nm == "read_file" || s_nm == "file_exists" || s_nm == "remove_file" || s_nm == "list_dir" || s_nm == "path_dir" || s_nm == "path_name" || s_nm == "str_len" || s_nm == "str_trim" || s_nm == "str_to_int" || s_nm == "str_to_float" || s_nm == "str_escape_json" || s_nm == "str_quote") && i_eb >= 1 {
      return "sc_" + s_nm + "((&(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str())";
    }
    if (s_nm == "write_file" || s_nm == "exec_cmd" || s_nm == "exec_capture" || s_nm == "str_starts_with" || s_nm == "str_ends_with" || s_nm == "str_contains" || s_nm == "str_split_count") && i_eb >= 2 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return "sc_" + s_nm + "((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str())";
    }
    if s_nm == "str_byte" && i_eb >= 2 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return "sc_str_byte((&(" + s_ls + ")).as_str(), (" + s_rs + ") as i64)";
    }
    if (s_nm == "str_slice" || s_nm == "str_split_at") && i_eb >= 3 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_scratch = emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      if s_nm == "str_slice" { return "sc_str_slice((&(" + s_ls + ")).as_str(), (" + s_rs + ") as i64, (" + s_scratch + ") as i64)"; }
      return "sc_str_split_at((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str(), (" + s_scratch + ") as i64)";
    }
    if (s_nm == "str_find" || s_nm == "str_replace") && i_eb >= 3 {
      s_ls = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_rs = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_scratch = emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      if s_nm == "str_find" { return "sc_str_find((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str(), (" + s_scratch + ") as i64)"; }
      return "sc_str_replace((&(" + s_ls + ")).as_str(), (&(" + s_rs + ")).as_str(), (&(" + s_scratch + ")).as_str())";
    }
    if str_starts_with(s_nm, "win_") {
      if s_nm == "win_attach_console" { return "win_attach_console()"; }
      if s_nm == "win_set_canvas_mode" && i_eb >= 1 {
        return "win_set_canvas_mode((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
      }
      if s_nm == "win_create" && i_eb >= 4 {
        return "win_create((&(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str(), (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, " + emit_rs_expr(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
      }
      if (s_nm == "win_set_editor" || s_nm == "win_set_output" || s_nm == "win_set_codegen" || s_nm == "win_set_title" || s_nm == "win_combo_add_ex" || s_nm == "win_copy_clip" || s_nm == "win_open_dlg" || s_nm == "win_open_sae_dlg" || s_nm == "win_set_icon_bmp") && i_eb >= 2 {
        return s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (&(" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str())";
      }
      if s_nm == "win_draw_text" && i_eb >= 11 {
        s_res = "(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (&(" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str()";
        for i_m in 2..11 {
          s_res += ", (" + emit_rs_expr(int(l_aux[i_ea + i_m]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64";
        }
        return "win_draw_text(" + s_res + ")";
      }
      if s_nm == "win_draw_bmp" && i_eb >= 6 {
        s_res = "(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (&(" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str()";
        for i_m in 2..6 {
          s_res += ", (" + emit_rs_expr(int(l_aux[i_ea + i_m]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64";
        }
        return "win_draw_bmp(" + s_res + ")";
      }
      if s_nm == "win_hl_span" && i_eb >= 7 {
        s_res = "";
        for i_m in 0..6 {
          if i_m > 0 { s_res += ", "; }
          s_res += "(" + emit_rs_expr(int(l_aux[i_ea + i_m]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64";
        }
        s_res += ", " + emit_rs_expr(int(l_aux[i_ea + 6]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        return "win_hl_span(" + s_res + ")";
      }
      s_res = "";
      for i_m in 0..i_eb {
        if i_m > 0 { s_res += ", "; }
        s_res += "(" + emit_rs_expr(int(l_aux[i_ea + i_m]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64";
      }
      return s_nm + "(" + s_res + ")";
    }
    if str_starts_with(s_nm, "game_") {
      if s_nm == "game_create" && i_eb >= 4 {
        return "game_create((&(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str(), (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, " + emit_rs_expr(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
      }
      if s_nm == "game_hud_text" && i_eb >= 8 {
        s_res = "(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (&(" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")).as_str()";
        for i_m in 2..8 {
          s_res += ", (" + emit_rs_expr(int(l_aux[i_ea + i_m]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64";
        }
        return "game_hud_text(" + s_res + ")";
      }
      if s_nm == "game_present" && i_eb >= 7 {
        s_lhs = "";
        i_ae = int(l_aux[i_ea + 1]);
        if int(l_ex[i_ae * 9]) == 5 {
          s_scratch = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
          if str_contains(s_mut_sc, "|I:" + s_scratch + "|") { s_lhs = s_scratch; }
          else if str_contains(s_mut_sc, "|R:" + s_scratch + "|") { s_lhs = "(&*" + s_scratch + ")"; }
          else { s_lhs = "&" + s_scratch; }
        } else {
          s_lhs = "&" + emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        }
        return "game_present((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, " + s_lhs + ", " + emit_rs_as_f64(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 4]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 5]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_expr(int(l_aux[i_ea + 6]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
      }
      s_res = "";
      for i_m in 0..i_eb {
        if i_m > 0 { s_res += ", "; }
        s_res += "(" + emit_rs_expr(int(l_aux[i_ea + i_m]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64";
      }
      return s_nm + "(" + s_res + ")";
    }

    // Compression, Bitwise, Noise & SIMD List Builtins
    if (s_nm == "bit_and" || s_nm == "bit_or" || s_nm == "bit_xor" || s_nm == "bit_shl" || s_nm == "bit_shr") && i_eb >= 2 {
      return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
    }
    if s_nm == "call_depth" || s_nm == "call_ctx" {
      return "sc_" + s_nm + "()";
    }
    if str_starts_with(s_nm, "altbt_") {
      if s_nm == "altbt_digit" || s_nm == "altbt_bij_child" {
        if i_eb >= 3 { return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)"; }
      } else if s_nm == "altbt_swar_flip_bit" || s_nm == "altbt_btb64_subtree" || s_nm == "altbt_btb64_propagate" {
        if i_eb >= 1 { return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)"; }
      } else if i_eb >= 2 {
        return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
      }
    }
    if (s_nm == "call_set_stride" || s_nm == "call_set_mode" || s_nm == "call_mask" || s_nm == "call_bit_hash" || s_nm == "bit_not" || s_nm == "bit_popcnt" || s_nm == "bit_clz" || s_nm == "bit_ctz" || s_nm == "bit_rev" || s_nm == "bit_bswap" || s_nm == "bit_gray_enc" || s_nm == "bit_gray_dec" || s_nm == "bit_zigzag_enc" || s_nm == "bit_zigzag_dec" || s_nm == "bit_morton2_dec_x" || s_nm == "bit_morton2_dec_y" || s_nm == "bit_switch_idx" || s_nm == "poly_tri_dec_a" || s_nm == "poly_tri_dec_b" || s_nm == "poly_sq_dec_a" || s_nm == "poly_sq_dec_b" || s_nm == "poly_cheb_dec_a" || s_nm == "poly_cheb_dec_b" || s_nm == "poly_hex_dec_q" || s_nm == "poly_hex_dec_r" || s_nm == "poly_dia_dec_x" || s_nm == "poly_dia_dec_y") && i_eb >= 1 {
      return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
    }
    if (s_nm == "call_shl" || s_nm == "call_shr" || s_nm == "call_ror" || s_nm == "call_slice" || s_nm == "call_switch_key" || s_nm == "bit_rol" || s_nm == "bit_ror" || s_nm == "bit_pdep" || s_nm == "bit_pext" || s_nm == "bit_morton2_enc" || s_nm == "bit_morton3_dec" || s_nm == "swar_unpack4" || s_nm == "swar_add4" || s_nm == "swar_sub4" || s_nm == "swar_avg4" || s_nm == "swar_shl4" || s_nm == "swar_shr4" || s_nm == "bit_bayer4" || s_nm == "poly_num" || s_nm == "poly_shell" || s_nm == "poly_dec_a" || s_nm == "poly_dec_b" || s_nm == "poly_tri_enc" || s_nm == "poly_sq_enc" || s_nm == "poly_cheb_enc" || s_nm == "poly_hex_enc" || s_nm == "poly_dia_enc" || s_nm == "poly_tet_dec" || s_nm == "poly_pyr_dec" || s_nm == "poly_cube_dec" || s_nm == "poly_call_enc") && i_eb >= 2 {
      return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
    }
    if (s_nm == "call_pack_frame" || s_nm == "bit_blend" || s_nm == "bit_field_get" || s_nm == "bit_morton3_enc" || s_nm == "swar_rgba_lerp" || s_nm == "bit_hash_f01" || s_nm == "poly_enc" || s_nm == "poly_tet_enc" || s_nm == "poly_pyr_enc" || s_nm == "poly_cube_enc" || s_nm == "poly_proc_f01") && i_eb >= 3 {
      return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
    }
    if (s_nm == "bit_field_set" || s_nm == "swar_pack4") && i_eb >= 4 {
      return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
    }
    if s_nm == "bit_pack_sdf64" && i_eb >= 5 {
      return "sc_bit_pack_sdf64((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, " + emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 4]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
    }
    if s_nm == "bit_unpack_sdf_pos" && i_eb >= 3 {
      return "sc_bit_unpack_sdf_pos((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, " + emit_rs_as_f64(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
    }
    if s_nm == "pack_q16" && i_eb >= 4 {
      return "sc_pack_q16(" + emit_rs_as_f64(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
    }
    if (s_nm == "unpack_q16_x" || s_nm == "unpack_q16_y" || s_nm == "unpack_q10") && i_eb >= 3 {
      return "sc_" + s_nm + "((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64, " + emit_rs_as_f64(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
    }
    if s_nm == "pack_q10" && i_eb >= 3 {
      return "sc_pack_q10(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", " + emit_rs_as_f64(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
    }
    if (s_nm == "oct_encode" || s_nm == "oct_decode" || s_nm == "noise2" || s_nm == "noise3") && i_eb >= 1 {
      return "sc_" + s_nm + "(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
    }
    if s_nm == "hash1" && i_eb >= 1 {
      return "sc_hash1(" + emit_rs_as_f64(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ")";
    }
    if (s_nm == "fbm2" || s_nm == "fbm3") && i_eb >= 2 {
      return "sc_" + s_nm + "(" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ", (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as i64)";
    }
    if s_nm == "list_sum" && i_eb >= 1 {
      i_ae = int(l_aux[i_ea]);
      if int(l_ex[i_ae * 9]) == 5 {
        s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
        if str_contains(s_mut_sc, "|I:" + s_lhs + "|") { s_scratch = s_lhs; }
        else if str_contains(s_mut_sc, "|R:" + s_lhs + "|") { s_scratch = "(&*" + s_lhs + ")"; }
        else { s_scratch = "&" + s_lhs; }
      } else { s_scratch = "&" + emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }
      return "sc_list_sum(" + s_scratch + ")";
    }
    if s_nm == "list_dot" && i_eb >= 2 {
      i_ae = int(l_aux[i_ea]);
      if int(l_ex[i_ae * 9]) == 5 {
        s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
        if str_contains(s_mut_sc, "|I:" + s_lhs + "|") { s_ls = s_lhs; }
        else if str_contains(s_mut_sc, "|R:" + s_lhs + "|") { s_ls = "(&*" + s_lhs + ")"; }
        else { s_ls = "&" + s_lhs; }
      } else { s_ls = "&" + emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }
      i_ae = int(l_aux[i_ea + 1]);
      if int(l_ex[i_ae * 9]) == 5 {
        s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
        if str_contains(s_mut_sc, "|I:" + s_lhs + "|") { s_rs = s_lhs; }
        else if str_contains(s_mut_sc, "|R:" + s_lhs + "|") { s_rs = "(&*" + s_lhs + ")"; }
        else { s_rs = "&" + s_lhs; }
      } else { s_rs = "&" + emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }
      return "sc_list_dot(" + s_ls + ", " + s_rs + ")";
    }

    // Dynamic Reflection & Auto-GC Builtins
    if s_nm == "typeof" && i_eb >= 1 {
      s_lt = rs_expr_ty(int(l_aux[i_ea]), in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
      return "String::from(" + str_quote(s_lt) + ")";
    }
    if s_nm == "sizeof" && i_eb >= 1 {
      i_ae = int(l_aux[i_ea]);
      if int(l_ex[i_ae * 9]) == 5 {
        s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
        s_scratch = vars_meta_get(in s_vars, in s_lhs, 1);
        if str_len(s_scratch) > 0 { return s_scratch + "_i64"; }
      }
      s_lt = rs_expr_ty(i_ae, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
      return str(type_size_bytes(in s_lt, -1, -1)) + "_i64";
    }
    if s_nm == "stack_of" && i_eb >= 1 {
      i_ae = int(l_aux[i_ea]);
      s_lhs = "default";
      if int(l_ex[i_ae * 9]) == 5 {
        s_scratch = vars_meta_get(in s_vars, in p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5])), 0);
        if str_len(s_scratch) > 0 { s_lhs = s_scratch; }
      }
      return "String::from(" + str_quote(s_lhs) + ")";
    }
    if s_nm == "reflect_fields_count" {
      if i_eb >= 1 {
        s_lt = rs_expr_ty(int(l_aux[i_ea]), in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
        if s_lt == "vec2" { return "2_i64"; }
        if s_lt == "vec3" { return "3_i64"; }
        if s_lt == "vec4" || s_lt == "quat" || s_lt == "rgba" { return "4_i64"; }
      }
      return "sc_reflect_fields_count()";
    }
    if (s_nm == "reflect_stack_info" || s_nm == "reflect_stack_live" || s_nm == "reflect_stack_reclaimed" || s_nm == "reflect_stack_cap" || s_nm == "reflect_gc_sweep" || s_nm == "reflect_gc_efficiency" || s_nm == "reflect_fn_sig") && i_eb >= 1 {
      s_scratch = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      return "sc_" + s_nm + "(&(" + s_scratch + "))";
    }

    // Graphics & Math Builtins
    if s_nm == "vec2" || s_nm == "vec3" || s_nm == "vec" || s_nm == "vec4" || s_nm == "quat" || s_nm == "rgba" || s_nm == "img" || s_nm == "select" || s_nm == "fma" || s_nm == "clamp" || s_nm == "mix" || s_nm == "step" || s_nm == "smoothstep" || s_nm == "dot" || s_nm == "length" || s_nm == "distance" || s_nm == "cross" || s_nm == "reflect" || s_nm == "refract" || s_nm == "normalize" || s_nm == "abs" || s_nm == "floor" || s_nm == "ceil" || s_nm == "fract" || s_nm == "sign" || s_nm == "sqrt" || s_nm == "rsqrt" || s_nm == "saturate" || s_nm == "sin" || s_nm == "cos" || s_nm == "tan" || s_nm == "asin" || s_nm == "acos" || s_nm == "atan2" || s_nm == "exp" || s_nm == "log" || s_nm == "min" || s_nm == "max" || s_nm == "pow" || s_nm == "modf" || str_starts_with(s_nm, "quat_") || str_starts_with(s_nm, "mat4_") {
      return emit_rs_math_call(in s_nm, i_ea, i_eb, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    }

    // User / library fn call
    i_fi = 0;
    i_ps = -1; i_pc = 0;
    while @bound(512) (i_fi < l_fn.len() / 22) {
      if p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1])) == s_nm && ((str_len(s_mod_ctx) == 0 && int(l_fn[i_fi * 22 + 5]) == 0) || (int(l_fn[i_fi * 22 + 5]) > 0 && p_str(in s_pool, int(l_fn[i_fi * 22 + 4]), int(l_fn[i_fi * 22 + 5])) == s_mod_ctx)) {
        i_ps = int(l_fn[i_fi * 22 + 6]); i_pc = int(l_fn[i_fi * 22 + 7]);
        break;
      }
      i_fi += 1;
    }
    s_res = "";
    for i_m in 0..i_eb {
      if i_m > 0 { s_res += ", "; }
      i_ae = int(l_aux[i_ea + i_m]);
      s_scratch = "";
      if i_ps >= 0 && i_m < i_pc {
        i_pm = int(l_aux[i_ps + i_m * 7]);
        i_pt = int(l_aux[i_ps + i_m * 7 + 3]);
        if (i_pm == 1 || i_pm == 2 || i_pm == 4) && int(l_ex[i_ae * 9]) == 5 {
          s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
          if str_contains(s_mut_sc, "|" + s_lhs + "|") || str_contains(s_mut_sc, "|R:" + s_lhs + "|") { s_scratch = "&mut *" + s_lhs; }
          else { s_scratch = "&mut " + s_lhs; }
        } else if i_pm == 1 || i_pm == 2 || i_pm == 4 {
          s_scratch = "&mut " + emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        } else if i_pm == 0 && (i_pt == 5 || i_pt == 6 || i_pt == 12 || i_pt == 13) && int(l_ex[i_ae * 9]) == 5 {
          s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
          if str_contains(s_mut_sc, "|I:" + s_lhs + "|") { s_scratch = s_lhs; }
          else if str_contains(s_mut_sc, "|R:" + s_lhs + "|") { s_scratch = "(&*" + s_lhs + ")"; }
          else { s_scratch = "&" + s_lhs; }
        } else if i_pm == 0 && (i_pt == 5 || i_pt == 6 || i_pt == 12 || i_pt == 13) {
          s_scratch = "&" + emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        } else {
          s_scratch = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        }
      } else {
        s_scratch = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      }
      s_res += s_scratch;
    }
    return s_nm + "(" + s_res + ")";
  }
  return "0_i64";
}

@max_depth(64)
fn emit_rs_as_f64(
  in i_eid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool,
  inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp
) -> str {
  s_t = rs_expr_ty(i_eid, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
  s_e = emit_rs_expr(i_eid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
  if s_t == "i64" { return "(" + s_e + " as f64)"; }
  return s_e;
}

@max_depth(64)
fn emit_rs_math_call(
  in s_nm, in i_ea, in i_eb, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool,
  inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp
) -> str {
  s_0 = ""; s_1 = ""; s_2 = ""; s_3 = ""; s_t0 = ""; s_t1 = ""; s_t2 = ""; s_m = "";
  if i_eb >= 1 { s_0 = emit_rs_as_f64(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); s_t0 = rs_expr_ty(int(l_aux[i_ea]), in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx); }
  if i_eb >= 2 { s_1 = emit_rs_as_f64(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); s_t1 = rs_expr_ty(int(l_aux[i_ea + 1]), in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx); }
  if i_eb >= 3 { s_2 = emit_rs_as_f64(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); s_t2 = rs_expr_ty(int(l_aux[i_ea + 2]), in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx); }
  if i_eb >= 4 { s_3 = emit_rs_as_f64(int(l_aux[i_ea + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }

  if s_nm == "vec2" { if i_eb >= 2 { return "ScVec2::new(" + s_0 + ", " + s_1 + ")"; } return "ScVec2::splat(" + s_0 + ")"; }
  if s_nm == "vec3" {
    if i_eb == 2 && s_t0 == "vec2" { return "{ let __p = " + s_0 + "; ScVec3::new(__p.0[0], __p.0[1], " + s_1 + ") }"; }
    if i_eb >= 3 { return "ScVec3::new(" + s_0 + ", " + s_1 + ", " + s_2 + ")"; }
    return "ScVec3::splat(" + s_0 + ")";
  }
  if s_nm == "vec" || s_nm == "vec4" || s_nm == "quat" {
    if i_eb == 2 && s_t0 == "vec3" { return "{ let __w = " + s_0 + "; ScVec4::new(__w.0[0], __w.0[1], __w.0[2], " + s_1 + ") }"; }
    if i_eb >= 4 { return "ScVec4::new(" + s_0 + ", " + s_1 + ", " + s_2 + ", " + s_3 + ")"; }
    return "ScVec4::splat(" + s_0 + ")";
  }
  if s_nm == "rgba" { if i_eb >= 4 { return "ScVec4::new(" + s_0 + ", " + s_1 + ", " + s_2 + ", " + s_3 + ")"; } return "ScVec4::new(" + s_0 + ", " + s_1 + ", " + s_2 + ", 1.0)"; }
  if s_nm == "img" {
    return "ScImg::new((" + emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as usize, (" + emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp) + ") as usize)";
  }
  if s_nm == "select" {
    s_0 = emit_rs_expr(int(l_aux[i_ea]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_1 = emit_rs_expr(int(l_aux[i_ea + 1]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_2 = emit_rs_expr(int(l_aux[i_ea + 2]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    if s_t1 == "i64" && s_t2 == "f64" { s_1 = "(" + s_1 + " as f64)"; }
    else if s_t2 == "i64" && s_t1 == "f64" { s_2 = "(" + s_2 + " as f64)"; }
    return "sc_select(" + s_0 + ", " + s_1 + ", " + s_2 + ")";
  }
  if s_nm == "abs" || s_nm == "floor" || s_nm == "ceil" || s_nm == "fract" || s_nm == "sign" || s_nm == "sqrt" || s_nm == "rsqrt" || s_nm == "saturate" || s_nm == "sin" || s_nm == "cos" || s_nm == "tan" || s_nm == "exp" || s_nm == "log" || s_nm == "normalize" {
    s_m = s_nm;
    if s_nm == "normalize" { s_m = "norm"; }
    return "(" + s_0 + ").sc_" + s_m + "()";
  }
  if s_nm == "asin" || s_nm == "acos" { return "(" + s_0 + ").clamp(-1.0, 1.0)." + s_nm + "()"; }
  if s_nm == "atan2" { return "(" + s_0 + ").atan2(" + s_1 + ")"; }
  if s_nm == "min" || s_nm == "max" || s_nm == "pow" || s_nm == "modf" {
    if (s_t1 == "f64" || s_t1 == "i64") && !(s_t0 == "f64" || s_t0 == "i64") { return "(" + s_0 + ").sc_" + s_nm + "_s(" + s_1 + ")"; }
    return "(" + s_0 + ").sc_" + s_nm + "(" + s_1 + ")";
  }
  if s_nm == "fma" { return "(" + s_0 + ").sc_fma(" + s_1 + ", " + s_2 + ")"; }
  if s_nm == "clamp" {
    if s_t1 == "f64" || s_t1 == "i64" { return "(" + s_0 + ").sc_clamp_s(" + s_1 + ", " + s_2 + ")"; }
    return "(" + s_0 + ").sc_clamp_v(" + s_1 + ", " + s_2 + ")";
  }
  if s_nm == "mix" {
    if s_t2 == "f64" || s_t2 == "i64" { return "(" + s_0 + ").sc_mix_s(" + s_1 + ", " + s_2 + ")"; }
    return "(" + s_0 + ").sc_mix_v(" + s_1 + ", " + s_2 + ")";
  }
  if s_nm == "step" { return "sc_step(" + s_0 + ", " + s_1 + ")"; }
  if s_nm == "smoothstep" { return "sc_smoothstep(" + s_0 + ", " + s_1 + ", " + s_2 + ")"; }
  if s_nm == "dot" { return "(" + s_0 + ").sc_dot(" + s_1 + ")"; }
  if s_nm == "length" { return "(" + s_0 + ").sc_len()"; }
  if s_nm == "distance" { return "(" + s_0 + ").sc_dist(" + s_1 + ")"; }
  if s_nm == "cross" { return "sc_cross(" + s_0 + ", " + s_1 + ")"; }
  if s_nm == "reflect" { return "sc_reflect(" + s_0 + ", " + s_1 + ")"; }
  if s_nm == "refract" { return "sc_refract(" + s_0 + ", " + s_1 + ", " + s_2 + ")"; }
  if s_nm == "quat_axis_angle" { return "sc_quat_axis_angle(" + s_0 + ", " + s_1 + ")"; }
  if s_nm == "quat_mul" { return "sc_quat_mul(" + s_0 + ", " + s_1 + ")"; }
  if s_nm == "quat_rotate" { return "sc_quat_rotate(" + s_0 + ", " + s_1 + ")"; }
  if s_nm == "quat_slerp" { return "sc_quat_slerp(" + s_0 + ", " + s_1 + ", " + s_2 + ")"; }
  if s_nm == "mat4_identity" { return "sc_mat4_identity()"; }
  if s_nm == "mat4_mul" { return "sc_mat4_mul(&" + s_0 + ", &" + s_1 + ")"; }
  if s_nm == "mat4_mul_vec" { return "sc_mat4_mul_vec(&" + s_0 + ", " + s_1 + ")"; }
  if s_nm == "mat4_perspective" { return "sc_mat4_perspective(" + s_0 + ", " + s_1 + ", " + s_2 + ", " + s_3 + ")"; }
  if s_nm == "mat4_lookat" { return "sc_mat4_lookat(" + s_0 + ", " + s_1 + ", " + s_2 + ")"; }
  if s_nm == "mat4_rotate_x" { return "sc_mat4_rotate_x(" + s_0 + ")"; }
  if s_nm == "mat4_rotate_y" { return "sc_mat4_rotate_y(" + s_0 + ")"; }
  if s_nm == "mat4_translate" { return "sc_mat4_translate(" + s_0 + ", " + s_1 + ", " + s_2 + ")"; }
  if s_nm == "mat4_scale" { return "sc_mat4_scale(" + s_0 + ", " + s_1 + ", " + s_2 + ")"; }
  return "0.0";
}

@max_depth(64)
fn emit_rs_stmt(
  in i_sid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool,
  inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp
) -> void {
  if i_sid < 0 { return; }
  i_b = i_sid * 12;
  if int(l_st[i_b + 11]) == 1 { return; }
  i_k = int(l_st[i_b]);
  i_a = int(l_st[i_b + 1]);
  i_c = int(l_st[i_b + 2]);
  i_d = int(l_st[i_b + 3]);
  i_e = int(l_st[i_b + 4]);
  i_f = int(l_st[i_b + 5]);
  i_g = int(l_st[i_b + 6]);
  i_so = int(l_st[i_b + 7]);
  i_sl = int(l_st[i_b + 8]);

  s_nm = ""; s_pt = ""; s_vt = ""; s_vs = ""; s_op = ""; s_is = ""; s_i2 = ""; s_lhs = "";
  s_lbl = ""; s_saved = ""; s_ws = ""; s_hs = ""; s_iv = ""; s_cargs = ""; s_cn = ""; s_scratch = ""; s_stk = "";
  i_m = 0; i_cap = 0; i_ae = 0; i_fi = 0; i_n = 0; i_aid = 0;
  i_cap1 = 0; i_cap2 = 0; i_sz = 0; i_stag = 0; i_stidx = -1; i_prev_stk = 0;
  b_new = false;

  if i_k == 19 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_out += s_ind + "// @stack " + s_nm + "(" + str(i_a) + "B)\n";
    return;
  }
  if i_k == 1 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_op = code_to_assign_op(i_a);
    b_new = !str_contains(s_vars, "|" + s_nm + ":");
    if b_new {
      if i_g > 0 { s_pt = code_to_ty(i_g); }
      else { s_pt = preset_type(in s_nm); }
      if str_len(s_pt) == 0 { s_pt = "f64"; }
      i_cap1 = i_d; i_cap2 = i_e;
      if s_pt == "mat" && int(l_ex[i_c * 9]) == 11 {
        i_m = int(l_ex[i_c * 9 + 1]); i_n = int(l_ex[i_c * 9 + 2]);
        if int(l_ex[i_m * 9]) == 1 && i_cap1 < 0 { i_cap1 = int(l_ex[i_m * 9 + 6]); }
        if int(l_ex[i_n * 9]) == 1 && i_cap2 < 0 { i_cap2 = int(l_ex[i_n * 9 + 6]); }
      } else if s_pt == "img" && int(l_ex[i_c * 9]) == 14 {
        if p_str(in s_pool, int(l_ex[i_c * 9 + 4]), int(l_ex[i_c * 9 + 5])) == "img" && int(l_ex[i_c * 9 + 2]) >= 2 {
          i_m = int(l_aux[int(l_ex[i_c * 9 + 1])]);
          i_n = int(l_aux[int(l_ex[i_c * 9 + 1]) + 1]);
          if int(l_ex[i_m * 9]) == 1 && i_cap1 < 0 { i_cap1 = int(l_ex[i_m * 9 + 6]); }
          if int(l_ex[i_n * 9]) == 1 && i_cap2 < 0 { i_cap2 = int(l_ex[i_n * 9 + 6]); }
        }
      }
      i_sz = type_size_bytes(in s_pt, i_cap1, i_cap2);
      i_stag = int(l_st[i_b + 10]);
      s_stk = "default";
      if i_stag > 0 {
        s_stk = p_str(in s_pool, int(i_stag / 1000) - 1, i_stag % 1000);
      } else if int(l_sp[36]) > 0 {
        i_stidx = int(l_sp[36]) - 1;
        s_stk = p_str(in s_pool, int(l_sp[64 + i_stidx * 8]), int(l_sp[64 + i_stidx * 8 + 1]));
      }
      s_vars += s_nm + ":" + s_pt + "|@S:" + s_nm + "=" + s_stk + ":" + str(i_sz) + "|";
      if int(l_ex[i_c * 9]) == 9 {
        s_vs = "";
        i_n = int(l_ex[i_c * 9 + 2]);
        i_aid = int(l_ex[i_c * 9 + 1]);
        for i_m in 0..i_n {
          if i_m > 0 { s_vs += ", "; }
          i_ae = int(l_aux[i_aid + i_m]);
          s_is = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
          if rs_expr_ty(i_ae, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx) == "i64" { s_is = "(" + s_is + " as f64)"; }
          s_vs += s_is;
        }
        i_cap = 64; if i_d > 0 { i_cap = i_d; }
        s_out += s_ind + "let mut " + s_nm + " = ScList::new(" + str(i_cap) + ", vec![" + s_vs + "]);\n";
      } else {
        s_vt = rs_expr_ty(i_c, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
        s_vs = emit_rs_expr(i_c, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        if s_pt == "f64" && s_vt == "i64" { s_vs = "(" + s_vs + " as f64)"; }
        else if s_pt == "i64" && s_vt == "f64" { s_vs = "(" + s_vs + " as i64)"; }
        s_out += s_ind + "let mut " + s_nm + " = " + s_vs + ";\n";
      }
      if s_stk != "default" && find_stack_idx(in l_sp, in s_pool, in s_stk) >= 0 {
        s_out += s_ind + "sc_reflect_alloc(" + str_quote(s_stk) + ", " + str(i_sz) + ");\n";
      }
    } else {
      s_pt = vars_ty_get(in s_vars, in s_nm);
      if str_len(s_pt) == 0 { s_pt = preset_type(in s_nm); }
      if str_len(s_pt) == 0 { s_pt = "f64"; }
      s_vt = rs_expr_ty(i_c, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
      s_vs = emit_rs_expr(i_c, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      if s_pt == "f64" && s_vt == "i64" { s_vs = "(" + s_vs + " as f64)"; }
      if str_contains(s_mut_sc, "|" + s_nm + "|") || str_contains(s_mut_sc, "|R:" + s_nm + "|") { s_lhs = "*" + s_nm; } else { s_lhs = s_nm; }
      if s_pt == "str" && s_op == "+=" {
        s_out += s_ind + "{ let __sadd = format!(\"{}\", " + s_vs + "); " + s_nm + ".push_str(&__sadd); }\n";
      } else {
        s_out += s_ind + s_lhs + " " + s_op + " " + s_vs + ";\n";
      }
    }
    return;
  }
  if i_k == 2 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_pt = preset_type(in s_nm);
    s_op = code_to_assign_op(i_a);
    s_is = emit_rs_expr(i_c, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_vt = rs_expr_ty(i_e, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
    s_vs = emit_rs_expr(i_e, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    if s_vt == "i64" { s_vs = "(" + s_vs + " as f64)"; }
    if s_pt == "vec4" || s_pt == "vec2" || s_pt == "vec3" {
      s_out += s_ind + s_nm + ".0[(" + s_is + ") as usize] " + s_op + " " + s_vs + ";\n";
    } else if s_pt == "mat" {
      s_i2 = "0";
      if i_d >= 0 { s_i2 = emit_rs_expr(i_d, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }
      s_out += s_ind + s_nm + ".data[(" + s_is + ") as usize * " + s_nm + ".cols + (" + s_i2 + ") as usize] " + s_op + " " + s_vs + ";\n";
    } else {
      s_out += s_ind + s_nm + ".data[(" + s_is + ") as usize] " + s_op + " " + s_vs + ";\n";
    }
    return;
  }
  if i_k == 3 {
    for i_m in 0..i_c {
      i_n = i_a + i_m * 5;
      i_cap = int(l_aux[i_n]);
      s_nm = p_str(in s_pool, int(l_aux[i_n + 1]), int(l_aux[i_n + 2]));
      if i_cap == 4 {
        s_is = emit_rs_expr(int(l_aux[i_n + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        s_i2 = emit_rs_expr(int(l_aux[i_n + 4]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        s_out += s_ind + s_nm + ".clear_slice((" + s_is + ") as usize, (" + s_i2 + ") as usize);\n";
      } else if i_cap == 5 || i_cap == 6 || i_cap == 7 {
        s_op = "tail"; if i_cap == 6 { s_op = "head"; } else if i_cap == 7 { s_op = "keep"; }
        s_is = emit_rs_expr(int(l_aux[i_n + 3]), in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        s_out += s_ind + s_nm + ".clear_" + s_op + "((" + s_is + ") as usize);\n";
      } else if i_cap == 8 {
        s_out += s_ind + "// clear @stack(" + s_nm + ")\n";
        s_out += s_ind + "let _ = sc_reflect_clear_stack(" + str_quote(s_nm) + ");\n";
      } else {
        s_out += s_ind + "// clear " + s_nm + "\n";
      }
    }
    return;
  }
  if i_k == 4 {
    s_out += s_ind + "// @cache op\n";
    return;
  }
  if i_k == 5 {
    i_m = int(l_sp[31]) + 1; l_sp[31] = i_m;
    s_lbl = "'reg_" + str(i_m);
    s_nm = p_str(in s_pool, i_so, i_sl);
    i_prev_stk = int(l_sp[36]);
    i_stag = int(l_st[i_b + 10]);
    if i_stag > 0 {
      s_stk = p_str(in s_pool, int(i_stag / 1000) - 1, i_stag % 1000);
      i_stidx = find_stack_idx(in l_sp, in s_pool, in s_stk);
      if i_stidx >= 0 { l_sp[36] = i_stidx + 1; }
    }
    if str_len(s_nm) > 0 {
      b_new = !str_contains(s_vars, "|" + s_nm + ":");
      s_pt = preset_type(in s_nm); if str_len(s_pt) == 0 { s_pt = "f64"; }
      s_vars += s_nm + ":" + s_pt + "|";
      if b_new { s_out += s_ind + "let mut " + s_nm + " = " + s_lbl + ": {\n"; }
      else { s_out += s_ind + s_nm + " = " + s_lbl + ": {\n"; }
    } else {
      s_out += s_ind + s_lbl + ": {\n";
    }
    s_saved = s_vars;
    emit_rs_block_aux(i_a, i_c, in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_lbl, inout l_sp);
    s_vars = s_saved;
    l_sp[36] = i_prev_stk;
    s_out += s_ind + "};\n";
    return;
  }
  if i_k == 6 {
    // Parallel lock-free par { ... } via std::thread::scope
    s_out += s_ind + "std::thread::scope(|__s| {\n";
    s_lhs = "";
    for i_m in 0..i_c {
      i_ae = int(l_aux[i_a + i_m]);
      s_op = p_str(in s_pool, int(l_aux[i_ae]), int(l_aux[i_ae + 1]));
      i_cap = int(l_aux[i_ae + 2]);
      // Prepare inputs, mut outputs, and thread-local reduce accumulators
      s_cargs = "";
      s_cn = "";
      s_saved = "";
      for i_n in 0..i_cap {
        if i_n > 0 { s_cargs += ", "; }
        i_fi = int(l_aux[i_ae + 4 + i_n * 3]);
        i_aid = int(l_aux[i_ae + 4 + i_n * 3 + 1]);
        s_vs = emit_rs_expr(i_aid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        s_vt = rs_expr_ty(i_aid, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
        if i_fi == 1 || i_fi == 2 {
          s_scratch = "__out_" + str(i_m) + "_" + str(i_n);
          if i_fi == 1 && s_vt == "list" { s_out += s_ind + "  let mut " + s_scratch + " = ScList::new(" + s_vs + ".cap, Vec::new());\n"; }
          else { s_out += s_ind + "  let mut " + s_scratch + " = " + s_vs + ".clone();\n"; }
          s_cargs += "&mut " + s_scratch;
          if str_len(s_cn) > 0 { s_cn += ", "; }
          s_cn += s_scratch;
          s_saved += "A:" + s_vs + ":" + s_scratch + "|";
        } else if i_fi == 4 {
          s_scratch = "__red_" + str(i_m) + "_" + str(i_n);
          if int(l_aux[i_ae + 4 + i_n * 3 + 2]) == 1 { s_out += s_ind + "  let mut " + s_scratch + " = 1.0;\n"; }
          else { s_out += s_ind + "  let mut " + s_scratch + " = 0.0;\n"; }
          s_cargs += "&mut " + s_scratch;
          if str_len(s_cn) > 0 { s_cn += ", "; }
          s_cn += s_scratch;
          if int(l_aux[i_ae + 4 + i_n * 3 + 2]) == 1 { s_saved += "M:" + s_vs + ":" + s_scratch + "|"; }
          else { s_saved += "P:" + s_vs + ":" + s_scratch + "|"; }
        } else if i_fi == 0 && (s_vt == "list" || s_vt == "mat" || s_vt == "str" || s_vt == "img") {
          s_scratch = "__in_" + str(i_m) + "_" + str(i_n);
          s_out += s_ind + "  let " + s_scratch + " = " + s_vs + ".clone();\n";
          s_cargs += "&" + s_scratch;
        } else {
          s_scratch = "__val_" + str(i_m) + "_" + str(i_n);
          s_out += s_ind + "  let " + s_scratch + " = " + s_vs + ";\n";
          s_cargs += s_scratch;
        }
      }
      s_out += s_ind + "  let __h_" + str(i_m) + " = __s.spawn(move || { " + s_op + "(" + s_cargs + "); (" + s_cn + ") });\n";
      s_lhs += str(i_m) + ";" + s_saved + "\n";
    }
    // Emit joins and writebacks in deterministic order
    for i_m in 0..i_c {
      s_saved = str_split_at(s_lhs, "\n", i_m);
      i_n = str_find(s_saved, ";", 0);
      s_cn = str_slice(s_saved, i_n + 1, str_len(s_saved));
      i_cap = str_split_count(s_cn, "|");
      s_scratch = "";
      s_ws = "";
      for i_fi in 0..i_cap {
        s_hs = str_split_at(s_cn, "|", i_fi);
        if str_len(s_hs) > 0 {
          if str_len(s_scratch) > 0 { s_scratch += ", "; }
          s_scratch += "__r_" + str_split_at(s_hs, ":", 2);
        }
      }
      if str_len(s_scratch) > 0 {
        s_out += s_ind + "  let (" + s_scratch + ") = __h_" + str(i_m) + ".join().unwrap();\n";
        for i_fi in 0..i_cap {
          s_hs = str_split_at(s_cn, "|", i_fi);
          if str_len(s_hs) > 0 {
            s_op = str_split_at(s_hs, ":", 0);
            s_vs = str_split_at(s_hs, ":", 1);
            s_vt = "__r_" + str_split_at(s_hs, ":", 2);
            if s_op == "A" { s_out += s_ind + "  " + s_vs + " = " + s_vt + ";\n"; }
            else if s_op == "M" { s_out += s_ind + "  " + s_vs + " *= " + s_vt + ";\n"; }
            else { s_out += s_ind + "  " + s_vs + " += " + s_vt + ";\n"; }
          }
        }
      } else {
        s_out += s_ind + "  let _ = __h_" + str(i_m) + ".join().unwrap();\n";
      }
    }
    s_out += s_ind + "});\n";
    return;
  }
  if i_k == 7 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_op = p_str(in s_pool, int(l_aux[i_a]), int(l_aux[i_a + 1]));
    i_cap = int(l_aux[i_a + 2]);
    s_cargs = "";
    for i_m in 0..i_cap {
      if i_m > 0 { s_cargs += ", "; }
      i_fi = int(l_aux[i_a + 4 + i_m * 3]);
      i_aid = int(l_aux[i_a + 4 + i_m * 3 + 1]);
      s_vs = "";
      if int(l_ex[i_aid * 9]) == 5 { s_vs = p_str(in s_pool, int(l_ex[i_aid * 9 + 4]), int(l_ex[i_aid * 9 + 5])); }
      else { s_vs = emit_rs_expr(i_aid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }
      s_vt = rs_expr_ty(i_aid, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
      if i_fi == 1 || i_fi == 2 || i_fi == 4 { s_cargs += "&mut " + s_vs; }
      else if i_fi == 0 && (s_vt == "list" || s_vt == "mat" || s_vt == "str") { s_cargs += "&" + s_vs; }
      else { s_cargs += s_vs; }
    }
    s_out += s_ind + "let " + s_nm + " = 1_usize; " + s_op + "(" + s_cargs + ");\n";
    return;
  }
  if i_k == 8 {
    s_out += s_ind + "// join\n";
    return;
  }
  if i_k == 9 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_ws = emit_rs_expr(i_a, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_hs = emit_rs_expr(i_c, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_out += s_ind + "let __disp_w = (" + s_ws + ") as usize;\n";
    s_out += s_ind + "let __disp_h = (" + s_hs + ") as usize;\n";
    s_cargs = "__gx as i64, __gy as i64";
    s_iv = "";
    for i_m in 0..i_e {
      i_fi = int(l_aux[i_d + i_m * 2]);
      i_ae = int(l_aux[i_d + i_m * 2 + 1]);
      s_vt = rs_expr_ty(i_ae, in l_ex, in l_aux, in l_fn, in s_pool, in s_vars, in s_mod_ctx);
      if s_vt == "img" && (i_fi == 1 || i_fi == 2) && str_len(s_iv) == 0 {
        if int(l_ex[i_ae * 9]) == 5 { s_iv = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5])); }
        s_cargs += ", &mut *__band";
      } else if s_vt == "list" || s_vt == "mat" || s_vt == "str" || s_vt == "img" {
        s_cn = "__d_arg_" + str(i_m);
        if int(l_ex[i_ae * 9]) == 5 {
          s_lhs = p_str(in s_pool, int(l_ex[i_ae * 9 + 4]), int(l_ex[i_ae * 9 + 5]));
          if str_contains(s_mut_sc, "|I:" + s_lhs + "|") { s_out += s_ind + "let " + s_cn + " = " + s_lhs + ";\n"; }
          else if str_contains(s_mut_sc, "|R:" + s_lhs + "|") { s_out += s_ind + "let " + s_cn + " = &*" + s_lhs + ";\n"; }
          else { s_out += s_ind + "let " + s_cn + " = &" + s_lhs + ";\n"; }
        } else {
          s_vs = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
          s_scratch = "__d_own_" + str(i_m);
          s_out += s_ind + "let " + s_scratch + " = " + s_vs + ";\n";
          s_out += s_ind + "let " + s_cn + " = &" + s_scratch + ";\n";
        }
        s_cargs += ", " + s_cn;
      } else {
        s_vs = emit_rs_expr(i_ae, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
        s_cn = "__d_arg_" + str(i_m);
        s_out += s_ind + "let " + s_cn + " = " + s_vs + ";\n";
        s_cargs += ", " + s_cn;
      }
    }
    if str_len(s_iv) > 0 {
      s_out += s_ind + "sc_dispatch_img(&mut " + s_iv + ", __disp_w, __disp_h, |__y0, __y1, __band| {\n";
      s_out += s_ind + "  for __gy in __y0..__y1 {\n";
      s_out += s_ind + "    for __gx in 0..__disp_w {\n";
      s_out += s_ind + "      " + s_nm + "(" + s_cargs + ");\n";
      s_out += s_ind + "    }\n";
      s_out += s_ind + "  }\n";
      s_out += s_ind + "});\n";
    } else {
      s_out += s_ind + "let __workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8).min(__disp_h.max(1));\n";
      s_out += s_ind + "let __rows_per_band = (__disp_h + __workers - 1) / __workers;\n";
      s_out += s_ind + "std::thread::scope(|__s| {\n";
      s_out += s_ind + "  for __tid in 0..__workers {\n";
      s_out += s_ind + "    let __y0 = __tid * __rows_per_band;\n";
      s_out += s_ind + "    let __y1 = ((__tid + 1) * __rows_per_band).min(__disp_h);\n";
      s_out += s_ind + "    if __y0 >= __y1 { continue; }\n";
      s_out += s_ind + "    __s.spawn(move || {\n";
      s_out += s_ind + "      for __gy in __y0..__y1 {\n";
      s_out += s_ind + "        for __gx in 0..__disp_w {\n";
      s_out += s_ind + "          " + s_nm + "(" + s_cargs + ");\n";
      s_out += s_ind + "        }\n";
      s_out += s_ind + "      }\n";
      s_out += s_ind + "    });\n";
      s_out += s_ind + "  }\n";
      s_out += s_ind + "});\n";
    }
    return;
  }
  if i_k == 10 {
    s_vs = emit_rs_expr(i_a, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_out += s_ind + "if " + s_vs + " {\n";
    emit_rs_block_aux(i_c, i_d, in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp);
    if i_f > 0 {
      s_out += s_ind + "} else {\n";
      emit_rs_block_aux(i_e, i_f, in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp);
    }
    s_out += s_ind + "}\n";
    return;
  }
  if i_k == 20 {
    s_vs = emit_rs_expr(i_a, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    if i_c == 1 { s_lhs = "sc_call_switch_key((" + s_vs + ") as i64, " + str(i_d) + "_i64)"; }
    else if i_c == 2 { s_lhs = "sc_bit_switch_idx((" + s_vs + ") as i64)"; }
    else { s_lhs = "(" + s_vs + ") as i64"; }
    s_out += s_ind + "match " + s_lhs + " {\n";
    for i_m in 0..i_so {
      i_ae = i_e + i_m * 4;
      i_fi = int(l_aux[i_ae]);
      i_cap1 = int(l_aux[i_ae + 1]);
      s_scratch = "";
      for i_n in 0..i_cap1 {
        if i_n > 0 { s_scratch += " | "; }
        i_cap2 = int(l_aux[i_fi + i_n * 3]);
        i_sz = int(l_aux[i_fi + i_n * 3 + 1]);
        i_stag = int(l_aux[i_fi + i_n * 3 + 2]);
        if i_stag == 1 { s_scratch += str(i_cap2) + "..=" + str(i_sz); }
        else { s_scratch += str(i_cap2); }
      }
      s_out += s_ind + "  " + s_scratch + " => {\n";
      emit_rs_block_aux(int(l_aux[i_ae + 2]), int(l_aux[i_ae + 3]), in s_ind + "    ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp);
      s_out += s_ind + "  }\n";
    }
    if i_g > 0 {
      s_out += s_ind + "  _ => {\n";
      emit_rs_block_aux(i_f, i_g, in s_ind + "    ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp);
      s_out += s_ind + "  }\n";
    } else {
      s_out += s_ind + "  _ => {}\n";
    }
    s_out += s_ind + "}\n";
    return;
  }
  if i_k == 11 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_is = emit_rs_expr(i_a, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_i2 = emit_rs_expr(i_c, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_scratch = "1_i64";
    if i_d >= 0 { s_scratch = emit_rs_expr(i_d, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp); }
    i_m = int(l_sp[32]) + 1; l_sp[32] = i_m;
    s_saved = s_vars;
    if !str_contains(s_vars, "|" + s_nm + ":") { s_vars += s_nm + ":i64|"; }
    s_out += s_ind + "let mut " + s_nm + " = " + s_is + " as i64;\n";
    s_out += s_ind + "let __end_" + str(i_m) + " = " + s_i2 + " as i64;\n";
    s_out += s_ind + "let __step_" + str(i_m) + " = " + s_scratch + " as i64;\n";
    s_out += s_ind + "while " + s_nm + " < __end_" + str(i_m) + " {\n";
    emit_rs_block_aux(i_e, i_f, in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp);
    s_out += s_ind + "  " + s_nm + " += __step_" + str(i_m) + ";\n";
    s_out += s_ind + "}\n";
    s_vars = s_saved;
    return;
  }
  if i_k == 12 {
    i_m = int(l_sp[32]) + 1; l_sp[32] = i_m;
    s_vs = emit_rs_expr(i_a, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_out += s_ind + "let mut __wb_" + str(i_m) + " = 0usize;\n";
    s_out += s_ind + "while __wb_" + str(i_m) + " < " + str(i_c) + " && (" + s_vs + ") {\n";
    s_out += s_ind + "  __wb_" + str(i_m) + " += 1;\n";
    emit_rs_block_aux(i_d, i_e, in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp);
    s_out += s_ind + "}\n";
    return;
  }
  if i_k == 13 {
    if i_a >= 0 {
      s_vs = emit_rs_expr(i_a, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
      s_out += s_ind + "return " + s_vs + ";\n";
    } else {
      s_out += s_ind + "return;\n";
    }
    return;
  }
  if i_k == 14 {
    s_vs = emit_rs_expr(i_a, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    if str_len(s_reg_lbl) > 0 { s_out += s_ind + "break " + s_reg_lbl + " " + s_vs + ";\n"; }
    return;
  }
  if i_k == 15 { s_out += s_ind + "break;\n"; return; }
  if i_k == 16 { s_out += s_ind + "continue;\n"; return; }
  if i_k == 17 {
    s_vs = emit_rs_expr(i_a, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, inout l_sp);
    s_out += s_ind + s_vs + ";\n";
    return;
  }
}

@max_depth(64)
fn emit_rs_block_aux(
  in i_base, in i_cnt, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool,
  inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp
) -> void {
  i_i = 0; i_sid = 0; i_stidx = -1; i_lu = -1; i_m = 0; i_rcnt = 0;
  s_prev = ""; s_nm = ""; s_stk = ""; s_sz = ""; s_vty = ""; s_recl = "|";
  s_r = ""; s_rnm = ""; s_rstk = ""; s_rsz = ""; s_rty = "";
  for i_i in 0..i_cnt {
    i_sid = int(l_aux[i_base + i_i]);
    s_prev = s_vars;
    emit_rs_stmt(i_sid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp);
    if int(l_st[i_sid * 12]) == 1 {
      s_nm = p_str(in s_pool, int(l_st[i_sid * 12 + 7]), int(l_st[i_sid * 12 + 8]));
      if !str_contains(s_prev, "|" + s_nm + ":") && str_contains(s_vars, "|@S:" + s_nm + "=") {
        s_stk = vars_meta_get(in s_vars, in s_nm, 0);
        s_sz = vars_meta_get(in s_vars, in s_nm, 1);
        s_vty = vars_ty_get(in s_vars, in s_nm);
        i_stidx = find_stack_idx(in l_sp, in s_pool, in s_stk);
        if i_stidx >= 0 && int(l_sp[64 + i_stidx * 8 + 6]) > 0 {
          i_lu = aux_var_last_use(i_base, i_cnt, i_i, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
          if i_lu >= i_i {
            s_recl += str(i_lu) + ":" + s_nm + ":" + s_stk + ":" + s_sz + ":" + s_vty + "|";
          }
        }
      }
    }
    i_rcnt = str_split_count(s_recl, "|");
    for i_m in 0..i_rcnt {
      s_r = str_split_at(s_recl, "|", i_m);
      if str_len(s_r) > 0 && str_split_at(s_r, ":", 0) == str(i_i) {
        s_rnm = str_split_at(s_r, ":", 1);
        s_rstk = str_split_at(s_r, ":", 2);
        s_rsz = str_split_at(s_r, ":", 3);
        s_rty = str_split_at(s_r, ":", 4);
        if s_rty == "list" {
          s_out += s_ind + "sc_list_gc_drop(&mut " + s_rnm + ", " + str_quote(s_rstk) + ", " + s_rsz + ");\n";
        } else {
          s_out += s_ind + "sc_reflect_reclaim(" + str_quote(s_rstk) + ", " + s_rsz + ");\n";
        }
      }
    }
  }
}

fn emit_rs_block_top(
  in l_top, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool,
  inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp
) -> void {
  i_i = 0; i_sid = 0; i_stidx = -1; i_lu = -1; i_m = 0; i_rcnt = 0;
  s_prev = ""; s_nm = ""; s_stk = ""; s_sz = ""; s_vty = ""; s_recl = "|";
  s_r = ""; s_rnm = ""; s_rstk = ""; s_rsz = ""; s_rty = "";
  for i_i in 0..l_top.len() {
    i_sid = int(l_top[i_i]);
    s_prev = s_vars;
    emit_rs_stmt(i_sid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod_ctx, in s_reg_lbl, inout l_sp);
    if int(l_st[i_sid * 12]) == 1 {
      s_nm = p_str(in s_pool, int(l_st[i_sid * 12 + 7]), int(l_st[i_sid * 12 + 8]));
      if !str_contains(s_prev, "|" + s_nm + ":") && str_contains(s_vars, "|@S:" + s_nm + "=") {
        s_stk = vars_meta_get(in s_vars, in s_nm, 0);
        s_sz = vars_meta_get(in s_vars, in s_nm, 1);
        s_vty = vars_ty_get(in s_vars, in s_nm);
        i_stidx = find_stack_idx(in l_sp, in s_pool, in s_stk);
        if i_stidx >= 0 && int(l_sp[64 + i_stidx * 8 + 6]) > 0 {
          i_lu = top_var_last_use(in l_top, i_i, in s_nm, in l_ex, in l_st, in l_aux, in s_pool);
          if i_lu >= i_i {
            s_recl += str(i_lu) + ":" + s_nm + ":" + s_stk + ":" + s_sz + ":" + s_vty + "|";
          }
        }
      }
    }
    i_rcnt = str_split_count(s_recl, "|");
    for i_m in 0..i_rcnt {
      s_r = str_split_at(s_recl, "|", i_m);
      if str_len(s_r) > 0 && str_split_at(s_r, ":", 0) == str(i_i) {
        s_rnm = str_split_at(s_r, ":", 1);
        s_rstk = str_split_at(s_r, ":", 2);
        s_rsz = str_split_at(s_r, ":", 3);
        s_rty = str_split_at(s_r, ":", 4);
        if s_rty == "list" {
          s_out += s_ind + "sc_list_gc_drop(&mut " + s_rnm + ", " + str_quote(s_rstk) + ", " + s_rsz + ");\n";
        } else {
          s_out += s_ind + "sc_reflect_reclaim(" + str_quote(s_rstk) + ", " + s_rsz + ");\n";
        }
      }
    }
  }
}

fn emit_rs_self(
  in s_src_path, inout l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool
) -> str {
  s_out = "// Generated by stackC Self-Hosted Optimizing Compiler -> Native Rust\n";
  if int(l_sp[27]) == 1 || int(l_sp[33]) == 1 { s_out += "#![windows_subsystem = \"windows\"]\n"; }
  s_out += "#![allow(unused_variables, unused_mut, dead_code, unused_parens, non_snake_case, unused_labels)]\n";
  s_out += "use std::fmt;\nuse std::fs::File;\nuse std::io::Write;\nuse std::ops::{Add, Sub, Mul, Div, Neg};\n\n";
  s_out += "const SC_MEM_CAP: usize = " + str(int(l_sp[1])) + ";\n";
  s_out += "const SC_CACHE_CAP: usize = " + str(int(l_sp[2])) + ";\n";
  s_out += "const SC_CALL_CAP: usize = " + str(int(l_sp[3])) + ";\n";
  if int(l_sp[40]) == 1 || int(l_sp[41]) == 1 || int(l_sp[52]) == 1 {
    s_out += "const SC_SANDBOX_STRICT: bool = true;\n\n";
  } else {
    s_out += "const SC_SANDBOX_STRICT: bool = false;\n\n";
  }

  s_core = read_file(find_repo_file(in "selfhost/core_runtime.rs", in s_src_path));
  s_out += s_core + "\n";
  s_out += read_file(find_repo_file(in "selfhost/sae_runtime.rs", in s_src_path)) + "\n";
  if int(l_sp[27]) == 1 {
    s_w32 = read_file(find_repo_file(in "selfhost/win32_runtime.rs", in s_src_path));
    s_out += s_w32 + "\n";
  }
  if int(l_sp[33]) == 1 {
    s_out += read_file(find_repo_file(in "selfhost/game_runtime.rs", in s_src_path)) + "\n";
  }

  l_sp[31] = 0; l_sp[32] = 0;
  i_fc = l_fn.len() / 22;
  i_fi = 0; i_fj = 0; i_ps = 0; i_pc = 0; i_pi = 0; i_bs = 0; i_sc = 0;
  i_pm = 0; i_pt = 0;
  s_mod = ""; s_seen = "|"; s_fnm = ""; s_rname = ""; s_pars = ""; s_pt = ""; s_pnm = ""; s_base = "";
  s_vars = ""; s_mut_sc = ""; s_vis = ""; s_vis2 = "";

  // Emit picked library modules in deterministic order
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 5]) > 0 && int(l_fn[i_fi * 22 + 19]) == 1 {
      s_mod = p_str(in s_pool, int(l_fn[i_fi * 22 + 4]), int(l_fn[i_fi * 22 + 5]));
      if !str_contains(s_seen, "|" + s_mod + "|") {
        s_seen += s_mod + "|";
        s_out += "mod lib_" + s_mod + " {\n  use super::*;\n";
        for i_fj in 0..i_fc {
          if int(l_fn[i_fj * 22 + 5]) > 0 && int(l_fn[i_fj * 22 + 19]) == 1 && p_str(in s_pool, int(l_fn[i_fj * 22 + 4]), int(l_fn[i_fj * 22 + 5])) == s_mod {
            s_fnm = p_str(in s_pool, int(l_fn[i_fj * 22]), int(l_fn[i_fj * 22 + 1]));
            s_vis = ""; if int(l_fn[i_fj * 22 + 18]) == 1 { s_vis = "pub "; }
            i_ps = int(l_fn[i_fj * 22 + 6]); i_pc = int(l_fn[i_fj * 22 + 7]);
            s_pars = ""; s_vars = "|"; s_mut_sc = "|";
            for i_pi in 0..i_pc {
              if i_pi > 0 { s_pars += ", "; }
              i_pm = int(l_aux[i_ps + i_pi * 7]);
              s_pnm = p_str(in s_pool, int(l_aux[i_ps + i_pi * 7 + 1]), int(l_aux[i_ps + i_pi * 7 + 2]));
              i_pt = int(l_aux[i_ps + i_pi * 7 + 3]);
              s_pt = code_to_ty(i_pt);
              s_base = rs_ty_name(in s_pt);
              if i_pm == 1 || i_pm == 2 || i_pm == 4 {
                s_pars += "mut " + s_pnm + ": &mut " + s_base;
                if s_pt == "list" || s_pt == "mat" || s_pt == "str" || s_pt == "img" { s_mut_sc += "R:" + s_pnm + "|"; }
                else { s_mut_sc += s_pnm + "|"; }
              } else if i_pm == 0 && (s_pt == "list" || s_pt == "mat" || s_pt == "str" || s_pt == "img") {
                s_pars += "mut " + s_pnm + ": &" + s_base;
                s_mut_sc += "I:" + s_pnm + "|";
              } else {
                s_pars += "mut " + s_pnm + ": " + s_base;
              }
              s_vars += s_pnm + ":" + s_pt + "|";
            }
            i_bs = int(l_fn[i_fj * 22 + 8]); i_sc = int(l_fn[i_fj * 22 + 9]);
            if i_sc <= 20 && int(l_fn[i_fj * 22 + 16]) < 0 {
              s_out += "  #[inline(always)]\n";
            }
            s_out += "  " + s_vis + "fn " + s_fnm + "(" + s_pars + ") -> " + rs_ty_name(in code_to_ty(int(l_fn[i_fj * 22 + 2]))) + " {\n";
            emit_rs_block_aux(i_bs, i_sc, in "    ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in s_mod, in "", inout l_sp);
            s_out += "  }\n";
          }
        }
        s_out += "}\n\n";
      }
    }
  }

  // Emit user functions
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 5]) == 0 {
      s_fnm = p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1]));
      s_rname = s_fnm;
      if s_fnm == "main" { s_rname = "sc_main"; }
      i_ps = int(l_fn[i_fi * 22 + 6]); i_pc = int(l_fn[i_fi * 22 + 7]);
      i_bs = int(l_fn[i_fi * 22 + 8]); i_sc = int(l_fn[i_fi * 22 + 9]);
      s_pars = ""; s_vars = "|"; s_mut_sc = "|";
      for i_pi in 0..i_pc {
        if i_pi > 0 { s_pars += ", "; }
        i_pm = int(l_aux[i_ps + i_pi * 7]);
        s_pnm = p_str(in s_pool, int(l_aux[i_ps + i_pi * 7 + 1]), int(l_aux[i_ps + i_pi * 7 + 2]));
        i_pt = int(l_aux[i_ps + i_pi * 7 + 3]);
        s_pt = code_to_ty(i_pt);
        s_base = rs_ty_name(in s_pt);
        if i_pm == 1 || i_pm == 2 || i_pm == 4 {
          s_pars += "mut " + s_pnm + ": &mut " + s_base;
          if s_pt == "list" || s_pt == "mat" || s_pt == "str" || s_pt == "img" { s_mut_sc += "R:" + s_pnm + "|"; }
          else { s_mut_sc += s_pnm + "|"; }
        } else if i_pm == 0 && (s_pt == "list" || s_pt == "mat" || s_pt == "str" || s_pt == "img") {
          s_pars += "mut " + s_pnm + ": &" + s_base;
          s_mut_sc += "I:" + s_pnm + "|";
        } else {
          s_pars += "mut " + s_pnm + ": " + s_base;
        }
        s_vars += s_pnm + ":" + s_pt + "|";
      }
      if s_fnm != "main" && ((i_sc <= 20 && int(l_fn[i_fi * 22 + 16]) < 0) || int(l_fn[i_fi * 22 + 10]) > 0) {
        s_out += "#[inline(always)]\n";
      }
      s_out += "fn " + s_rname + "(" + s_pars + ") -> " + rs_ty_name(in code_to_ty(int(l_fn[i_fi * 22 + 2]))) + " {\n";
      if s_fnm != "main" && int(l_sp[58]) == 1 {
        s_out += "  let _sc_cg = ScCallGuard::enter(" + str(i_fi + 1) + "_u32);\n";
      }
      emit_rs_block_aux(i_bs, i_sc, in "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in s_mut_sc, in "", in "", inout l_sp);
      s_out += "}\n\n";
    }
  }

  s_out += "fn main() {\n";
  if int(l_sp[54]) > 0 && int(l_sp[54]) != 4 {
    s_out += "  let _ = sc_call_set_stride(" + str(int(l_sp[54])) + "_i64);\n";
  }
  if int(l_sp[53]) > 0 {
    s_out += "  let _ = sc_call_set_mode(" + str(int(l_sp[53])) + "_i64);\n";
  }
  for i_fi in 0..int(l_sp[35]) {
    s_fnm = p_str(in s_pool, int(l_sp[64 + i_fi * 8]), int(l_sp[64 + i_fi * 8 + 1]));
    s_out += "  sc_reflect_init_stack(" + str_quote(s_fnm) + ", " + str(int(l_sp[64 + i_fi * 8 + 2])) + ", " + str(int(l_sp[64 + i_fi * 8 + 6])) + ");\n";
  }
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 5]) == 0 || int(l_fn[i_fi * 22 + 19]) == 1 {
      s_fnm = p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1]));
      if int(l_fn[i_fi * 22 + 5]) > 0 {
        s_fnm = p_str(in s_pool, int(l_fn[i_fi * 22 + 4]), int(l_fn[i_fi * 22 + 5])) + "." + s_fnm;
      }
      i_ps = int(l_fn[i_fi * 22 + 6]); i_pc = int(l_fn[i_fi * 22 + 7]);
      s_pars = "";
      for i_pi in 0..i_pc {
        if i_pi > 0 { s_pars += ", "; }
        i_pm = int(l_aux[i_ps + i_pi * 7]);
        s_pnm = p_str(in s_pool, int(l_aux[i_ps + i_pi * 7 + 1]), int(l_aux[i_ps + i_pi * 7 + 2]));
        s_pt = code_to_ty(int(l_aux[i_ps + i_pi * 7 + 3]));
        if i_pm != 0 { s_pars += code_to_mode(i_pm) + " "; }
        s_pars += s_pnm + ": " + s_pt;
      }
      s_rname = "fn " + s_fnm + "(" + s_pars + ") -> " + code_to_ty(int(l_fn[i_fi * 22 + 2]));
      s_out += "  sc_reflect_init_fn(" + str_quote(s_fnm) + ", " + str_quote(s_rname) + ");\n";
    }
  }
  s_vars = "|";
  emit_rs_block_top(in l_top, in "  ", inout s_out, in l_ex, in l_st, in l_aux, in l_fn, in s_pool, inout s_vars, in "|", in "", in "", inout l_sp);
  if int(l_sp[6]) == 1 { s_out += "  let _ = sc_main();\n"; }
  else if int(l_sp[6]) == 2 {
    s_out += "  let __rc = sc_main() as i32;\n  let _ = std::io::Write::flush(&mut std::io::stdout());\n  std::process::exit(__rc);\n";
  }
  s_out += "}\n";
  return s_out;
}


// ============================================================================
// SECTION 6b: SC-IR, C11, and WGSL WebGPU Compute Code Generators
// ============================================================================

@max_depth(64)
fn ir_fmt_expr(in i_eid, in l_ex, in l_aux, in s_pool) -> str {
  if i_eid < 0 { return "0"; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_eo = int(l_ex[i_b + 4]);
  i_el = int(l_ex[i_b + 5]);
  f_v = l_ex[i_b + 6];
  s_r = "";
  i_m = 0;
  if i_k == 1 { return str(int(f_v)); }
  if i_k == 2 { return format_float_lit(f_v); }
  if i_k == 3 { if f_v != 0.0 { return "true"; } return "false"; }
  if i_k == 4 { return str_quote(p_str(in s_pool, i_eo, i_el)); }
  if i_k == 5 { return p_str(in s_pool, i_eo, i_el); }
  if i_k == 6 {
    return "(" + ir_fmt_expr(i_ea, in l_ex, in l_aux, in s_pool) + " " + p_str(in s_pool, i_eo, i_el) + " " + ir_fmt_expr(i_eb, in l_ex, in l_aux, in s_pool) + ")";
  }
  if i_k == 7 { return p_str(in s_pool, i_eo, i_el) + ir_fmt_expr(i_ea, in l_ex, in l_aux, in s_pool); }
  if i_k == 8 { return "PIPE_STREAM(" + ir_fmt_expr(i_ea, in l_ex, in l_aux, in s_pool) + ")"; }
  if i_k == 14 {
    s_r = p_str(in s_pool, i_eo, i_el) + "(";
    for i_m in 0..i_eb {
      if i_m > 0 { s_r += ", "; }
      s_r += ir_fmt_expr(int(l_aux[i_ea + i_m]), in l_ex, in l_aux, in s_pool);
    }
    return s_r + ")";
  }
  if i_k == 15 {
    return p_str(in s_pool, i_eo, i_el) + "." + p_str(in s_pool, int(l_aux[int(l_ex[i_b + 3])]), int(l_aux[int(l_ex[i_b + 3]) + 1])) + "(...)";
  }
  if i_k == 16 { return ir_fmt_expr(i_ea, in l_ex, in l_aux, in s_pool) + "." + p_str(in s_pool, i_eo, i_el); }
  if i_k == 12 { return ir_fmt_expr(i_ea, in l_ex, in l_aux, in s_pool) + "[" + ir_fmt_expr(i_eb, in l_ex, in l_aux, in s_pool) + "]"; }
  return "<expr>";
}

@max_depth(64)
fn ir_emit_stmt(in i_sid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in s_pool) -> void {
  if i_sid < 0 { return; }
  i_b = i_sid * 12;
  if int(l_st[i_b + 11]) == 1 { return; }
  i_k = int(l_st[i_b]);
  i_a = int(l_st[i_b + 1]);
  i_c = int(l_st[i_b + 2]);
  i_d = int(l_st[i_b + 3]);
  i_e = int(l_st[i_b + 4]);
  i_f = int(l_st[i_b + 5]);
  i_so = int(l_st[i_b + 7]);
  i_sl = int(l_st[i_b + 8]);
  i_m = 0; i_ae = 0;
  s_nm = p_str(in s_pool, i_so, i_sl);
  if i_k == 19 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_out += s_ind + "// @stack " + s_nm + "(" + str(i_a) + "B)\n";
    return;
  }
  if i_k == 1 {
    if (i_f % 2) == 1 {
      s_out += s_ind + "CACHE_PIN   " + s_nm + " = " + ir_fmt_expr(i_c, in l_ex, in l_aux, in s_pool) + "\n";
    } else {
      s_out += s_ind + "STACK_STORE " + s_nm + " " + code_to_assign_op(i_a) + " " + ir_fmt_expr(i_c, in l_ex, in l_aux, in s_pool) + "\n";
    }
  } else if i_k == 3 {
    s_out += s_ind + "CLEAR_SLOTS count=" + str(i_c) + "\n";
  } else if i_k == 4 {
    s_out += s_ind + "CACHE_OP    " + ir_fmt_expr(i_c, in l_ex, in l_aux, in s_pool) + "\n";
  } else if i_k == 5 {
    s_out += s_ind + "REGION_ENTER " + s_nm + "\n";
    for i_m in 0..i_c { ir_emit_stmt(int(l_aux[i_a + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool); }
    s_out += s_ind + "REGION_EXIT  " + s_nm + "\n";
  } else if i_k == 6 {
    s_out += s_ind + "PAR_SPAWN_LOCKFREE lanes=" + str(i_c) + "\n";
    for i_m in 0..i_c {
      i_ae = int(l_aux[i_a + i_m]);
      s_out += s_ind + "  LANE[" + str(i_m) + "] CALL " + p_str(in s_pool, int(l_aux[i_ae]), int(l_aux[i_ae + 1])) + "\n";
    }
    s_out += s_ind + "PAR_JOIN_BARRIER\n";
  } else if i_k == 9 {
    s_out += s_ind + "GPU_DISPATCH " + s_nm + " grid=(" + ir_fmt_expr(i_a, in l_ex, in l_aux, in s_pool) + ", " + ir_fmt_expr(i_c, in l_ex, in l_aux, in s_pool) + ")\n";
  } else if i_k == 10 {
    s_out += s_ind + "BR_IF " + ir_fmt_expr(i_a, in l_ex, in l_aux, in s_pool) + "\n";
    for i_m in 0..i_d { ir_emit_stmt(int(l_aux[i_c + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool); }
    if i_f > 0 {
      s_out += s_ind + "ELSE\n";
      for i_m in 0..i_f { ir_emit_stmt(int(l_aux[i_e + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool); }
    }
  } else if i_k == 20 {
    s_out += s_ind + "SWITCH " + ir_fmt_expr(i_a, in l_ex, in l_aux, in s_pool) + "\n";
    for i_m in 0..int(l_st[i_sid * 12 + 7]) {
      for i_n in 0..int(l_aux[i_e + i_m * 4 + 3]) {
        ir_emit_stmt(int(l_aux[int(l_aux[i_e + i_m * 4 + 2]) + i_n]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
      }
    }
    for i_m in 0..int(l_st[i_sid * 12 + 6]) { ir_emit_stmt(int(l_aux[i_f + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool); }
  } else if i_k == 11 {
    s_out += s_ind + "FOR " + s_nm + " in " + ir_fmt_expr(i_a, in l_ex, in l_aux, in s_pool) + ".." + ir_fmt_expr(i_c, in l_ex, in l_aux, in s_pool) + "\n";
    for i_m in 0..i_f { ir_emit_stmt(int(l_aux[i_e + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool); }
  } else if i_k == 12 {
    s_out += s_ind + "WHILE bound=" + str(i_c) + " " + ir_fmt_expr(i_a, in l_ex, in l_aux, in s_pool) + "\n";
    for i_m in 0..i_e { ir_emit_stmt(int(l_aux[i_d + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool); }
  } else if i_k == 13 {
    s_out += s_ind + "RET " + ir_fmt_expr(i_a, in l_ex, in l_aux, in s_pool) + "\n";
  } else if i_k == 14 {
    s_out += s_ind + "YIELD " + ir_fmt_expr(i_a, in l_ex, in l_aux, in s_pool) + "\n";
  } else if i_k == 17 {
    s_out += s_ind + "EVAL " + ir_fmt_expr(i_a, in l_ex, in l_aux, in s_pool) + "\n";
  }
}

fn emit_ir_self(in l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool) -> str {
  s_out = "; stackC Dual-Stack Intermediate Representation (SC-IR, self-hosted)\n";
  s_out += "; @mem=" + str(int(l_sp[1])) + "B @cache=" + str(int(l_sp[2])) + "B @call=" + str(int(l_sp[3])) + "B\n";
  s_out += "; opt_folded=" + str(int(l_sp[12])) + " opt_fma=" + str(int(l_sp[13])) + " opt_strength=" + str(int(l_sp[14])) + " opt_dce=" + str(int(l_sp[15])) + "\n";
  s_out += "; gpu_kernels=" + str(int(l_sp[8])) + " simd_ops=" + str(int(l_sp[9])) + " fma_ops=" + str(int(l_sp[10])) + " pruned_fns=" + str(int(l_sp[16])) + "\n\n";
  i_fi = 0; i_si = 0; i_fc = l_fn.len() / 22;
  i_bs = 0; i_sc = 0;
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 19]) == 1 {
      s_out += "FN ";
      if int(l_fn[i_fi * 22 + 5]) > 0 { s_out += p_str(in s_pool, int(l_fn[i_fi * 22 + 4]), int(l_fn[i_fi * 22 + 5])) + "."; }
      s_out += p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1])) + " -> " + code_to_ty(int(l_fn[i_fi * 22 + 2])) + "\n";
      i_bs = int(l_fn[i_fi * 22 + 8]); i_sc = int(l_fn[i_fi * 22 + 9]);
      for i_si in 0..i_sc {
        ir_emit_stmt(int(l_aux[i_bs + i_si]), in "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
      }
      s_out += "END_FN\n\n";
    }
  }
  if l_top.len() > 0 {
    s_out += "FN __top_main -> void\n";
    for i_si in 0..l_top.len() {
      ir_emit_stmt(int(l_top[i_si]), in "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
    }
    s_out += "END_FN\n";
  }
  return s_out;
}

@max_depth(64)
fn c11_expr(in i_eid, in l_ex, in l_aux, in s_pool) -> str {
  if i_eid < 0 { return "0"; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_eo = int(l_ex[i_b + 4]);
  i_el = int(l_ex[i_b + 5]);
  f_v = l_ex[i_b + 6];
  s_r = ""; i_m = 0;
  if i_k == 1 { return str(int(f_v)) + "LL"; }
  if i_k == 2 { return format_float_lit(f_v); }
  if i_k == 3 { if f_v != 0.0 { return "true"; } return "false"; }
  if i_k == 4 { return str_quote(p_str(in s_pool, i_eo, i_el)); }
  if i_k == 5 { return p_str(in s_pool, i_eo, i_el); }
  if i_k == 6 { return "(" + c11_expr(i_ea, in l_ex, in l_aux, in s_pool) + " " + p_str(in s_pool, i_eo, i_el) + " " + c11_expr(i_eb, in l_ex, in l_aux, in s_pool) + ")"; }
  if i_k == 7 { return "(" + p_str(in s_pool, i_eo, i_el) + c11_expr(i_ea, in l_ex, in l_aux, in s_pool) + ")"; }
  if i_k == 8 { return c11_expr(i_ea, in l_ex, in l_aux, in s_pool); }
  if i_k == 14 {
    s_r = p_str(in s_pool, i_eo, i_el) + "(";
    for i_m in 0..i_eb {
      if i_m > 0 { s_r += ", "; }
      s_r += c11_expr(int(l_aux[i_ea + i_m]), in l_ex, in l_aux, in s_pool);
    }
    return s_r + ")";
  }
  if i_k == 16 { return c11_expr(i_ea, in l_ex, in l_aux, in s_pool) + "." + p_str(in s_pool, i_eo, i_el); }
  return "0";
}

fn c11_ty(in s_pt) -> str {
  if s_pt == "i64" { return "int64_t"; }
  if s_pt == "u64" { return "uint64_t"; }
  if s_pt == "f64" { return "double"; }
  if s_pt == "bool" { return "bool"; }
  if s_pt == "str" { return "const char*"; }
  if s_pt == "void" { return "void"; }
  return "double";
}

@max_depth(64)
fn c11_stmt(in i_sid, in s_ind, inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool) -> void {
  if i_sid < 0 { return; }
  i_b = i_sid * 12;
  if int(l_st[i_b + 11]) == 1 { return; }
  i_k = int(l_st[i_b]);
  i_a = int(l_st[i_b + 1]);
  i_c = int(l_st[i_b + 2]);
  i_d = int(l_st[i_b + 3]);
  i_e = int(l_st[i_b + 4]);
  i_f = int(l_st[i_b + 5]);
  i_g = int(l_st[i_b + 6]);
  i_so = int(l_st[i_b + 7]);
  i_sl = int(l_st[i_b + 8]);
  s_nm = p_str(in s_pool, i_so, i_sl);
  s_pt = "";
  i_m = 0;
  if i_k == 19 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_out += s_ind + "// @stack " + s_nm + "(" + str(i_a) + "B)\n";
    return;
  }
  if i_k == 1 {
    if !str_contains(s_decl, "|" + s_nm + "|") {
      s_decl += s_nm + "|";
      s_pt = code_to_ty(i_g);
      if i_g == 0 { s_pt = preset_type(in s_nm); }
      s_out += s_ind + c11_ty(in s_pt) + " " + s_nm + " = " + c11_expr(i_c, in l_ex, in l_aux, in s_pool) + ";\n";
    } else {
      s_out += s_ind + s_nm + " " + code_to_assign_op(i_a) + " " + c11_expr(i_c, in l_ex, in l_aux, in s_pool) + ";\n";
    }
  } else if i_k == 5 {
    s_out += s_ind + "{ /* region " + s_nm + " (auto-reclaimed on exit) */\n";
    for i_m in 0..i_c { c11_stmt(int(l_aux[i_a + i_m]), in s_ind + "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
    s_out += s_ind + "}\n";
  } else if i_k == 10 {
    s_out += s_ind + "if (" + c11_expr(i_a, in l_ex, in l_aux, in s_pool) + ") {\n";
    for i_m in 0..i_d { c11_stmt(int(l_aux[i_c + i_m]), in s_ind + "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
    if i_f > 0 {
      s_out += s_ind + "} else {\n";
      for i_m in 0..i_f { c11_stmt(int(l_aux[i_e + i_m]), in s_ind + "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
    }
    s_out += s_ind + "}\n";
  } else if i_k == 20 {
    s_out += s_ind + "switch ((int64_t)(" + c11_expr(i_a, in l_ex, in l_aux, in s_pool) + ")) {\n";
    for i_m in 0..int(l_st[i_sid * 12 + 7]) {
      i_ae = i_e + i_m * 4;
      s_out += s_ind + "  case " + str(int(l_aux[int(l_aux[i_ae])])) + ": {\n";
      for i_n in 0..int(l_aux[i_ae + 3]) {
        c11_stmt(int(l_aux[int(l_aux[i_ae + 2]) + i_n]), in s_ind + "    ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool);
      }
      s_out += s_ind + "    break;\n  }\n";
    }
    if int(l_st[i_sid * 12 + 6]) > 0 {
      s_out += s_ind + "  default: {\n";
      for i_m in 0..int(l_st[i_sid * 12 + 6]) { c11_stmt(int(l_aux[i_f + i_m]), in s_ind + "    ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
      s_out += s_ind + "    break;\n  }\n";
    }
    s_out += s_ind + "}\n";
  } else if i_k == 11 {
    s_out += s_ind + "for (int64_t " + s_nm + " = " + c11_expr(i_a, in l_ex, in l_aux, in s_pool) + "; " + s_nm + " < " + c11_expr(i_c, in l_ex, in l_aux, in s_pool) + "; " + s_nm + "++) {\n";
    for i_m in 0..i_f { c11_stmt(int(l_aux[i_e + i_m]), in s_ind + "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
    s_out += s_ind + "}\n";
  } else if i_k == 13 {
    if i_a >= 0 { s_out += s_ind + "return " + c11_expr(i_a, in l_ex, in l_aux, in s_pool) + ";\n"; }
    else { s_out += s_ind + "return;\n"; }
  } else if i_k == 17 {
    s_out += s_ind + c11_expr(i_a, in l_ex, in l_aux, in s_pool) + ";\n";
  }
}

fn emit_c_self(in l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool) -> str {
  s_out = "/* Generated by stackC Self-Hosted Compiler -> Zero-Heap C11 Target */\n";
  s_out += "#include <stdint.h>\n#include <stdbool.h>\n#include <stdio.h>\n#include <math.h>\n\n";
  s_out += "static uint8_t g_sc_mem_stack[" + str(int(l_sp[1])) + "];\n";
  s_out += "static uint8_t g_sc_cache_window[" + str(int(l_sp[2])) + "];\n\n";
  i_fi = 0; i_pi = 0; i_si = 0; i_fc = l_fn.len() / 22;
  i_ps = 0; i_pc = 0; i_bs = 0; i_sc = 0;
  s_fnm = ""; s_pars = ""; s_decl = "|"; s_pnm = ""; s_pt = "";
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 5]) == 0 && int(l_fn[i_fi * 22 + 19]) == 1 {
      s_fnm = p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1]));
      i_ps = int(l_fn[i_fi * 22 + 6]); i_pc = int(l_fn[i_fi * 22 + 7]);
      i_bs = int(l_fn[i_fi * 22 + 8]); i_sc = int(l_fn[i_fi * 22 + 9]);
      s_pars = ""; s_decl = "|";
      for i_pi in 0..i_pc {
        if i_pi > 0 { s_pars += ", "; }
        s_pnm = p_str(in s_pool, int(l_aux[i_ps + i_pi * 7 + 1]), int(l_aux[i_ps + i_pi * 7 + 2]));
        s_pt = code_to_ty(int(l_aux[i_ps + i_pi * 7 + 3]));
        s_pars += c11_ty(in s_pt) + " " + s_pnm;
        s_decl += s_pnm + "|";
      }
      if str_len(s_pars) == 0 { s_pars = "void"; }
      s_out += c11_ty(in code_to_ty(int(l_fn[i_fi * 22 + 2]))) + " " + s_fnm + "(" + s_pars + ") {\n";
      for i_si in 0..i_sc {
        c11_stmt(int(l_aux[i_bs + i_si]), in "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool);
      }
      s_out += "}\n\n";
    }
  }
  return s_out;
}

fn wgsl_ty_name(in s_pt) -> str {
  if s_pt == "i64" { return "i32"; }
  if s_pt == "u64" { return "u32"; }
  if s_pt == "f64" { return "f32"; }
  if s_pt == "bool" { return "bool"; }
  if s_pt == "vec2" { return "vec2<f32>"; }
  if s_pt == "vec3" { return "vec3<f32>"; }
  if s_pt == "vec4" || s_pt == "quat" || s_pt == "rgba" { return "vec4<f32>"; }
  if s_pt == "mat" { return "mat4x4<f32>"; }
  return "f32";
}

@max_depth(64)
fn wgsl_expr(in i_eid, in l_ex, in l_aux, in s_pool) -> str {
  if i_eid < 0 { return "0.0f"; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_eo = int(l_ex[i_b + 4]);
  i_el = int(l_ex[i_b + 5]);
  f_v = l_ex[i_b + 6];
  s_nm = ""; s_a0 = ""; s_args = ""; i_m = 0;
  if i_k == 1 { return str(int(f_v)) + "i"; }
  if i_k == 2 { return format_float_lit(f_v) + "f"; }
  if i_k == 3 { if f_v != 0.0 { return "true"; } return "false"; }
  if i_k == 5 { return p_str(in s_pool, i_eo, i_el); }
  if i_k == 8 { return wgsl_expr(i_ea, in l_ex, in l_aux, in s_pool); }
  if i_k == 7 { return "(" + p_str(in s_pool, i_eo, i_el) + wgsl_expr(i_ea, in l_ex, in l_aux, in s_pool) + ")"; }
  if i_k == 6 {
    return "(" + wgsl_expr(i_ea, in l_ex, in l_aux, in s_pool) + " " + p_str(in s_pool, i_eo, i_el) + " " + wgsl_expr(i_eb, in l_ex, in l_aux, in s_pool) + ")";
  }
  if i_k == 16 { return wgsl_expr(i_ea, in l_ex, in l_aux, in s_pool) + "." + p_str(in s_pool, i_eo, i_el); }
  if i_k == 14 {
    s_nm = p_str(in s_pool, i_eo, i_el);
    for i_m in 0..i_eb {
      if i_m > 0 { s_args += ", "; }
      s_a0 = wgsl_expr(int(l_aux[i_ea + i_m]), in l_ex, in l_aux, in s_pool);
      s_args += s_a0;
    }
    if s_nm == "vec2" { return "vec2<f32>(" + s_args + ")"; }
    if s_nm == "vec3" { return "vec3<f32>(" + s_args + ")"; }
    if s_nm == "vec" || s_nm == "vec4" || s_nm == "rgba" || s_nm == "quat" { return "vec4<f32>(" + s_args + ")"; }
    if s_nm == "int" { return "i32(" + s_args + ")"; }
    if s_nm == "float" { return "f32(" + s_args + ")"; }
    if s_nm == "rsqrt" { return "inverseSqrt(" + s_args + ")"; }
    if s_nm == "saturate" { return "clamp(" + s_args + ", 0.0f, 1.0f)"; }
    if s_nm == "select" && i_eb >= 3 {
      return "select(" + wgsl_expr(int(l_aux[i_ea + 2]), in l_ex, in l_aux, in s_pool) + ", " + wgsl_expr(int(l_aux[i_ea + 1]), in l_ex, in l_aux, in s_pool) + ", " + wgsl_expr(int(l_aux[i_ea]), in l_ex, in l_aux, in s_pool) + ")";
    }
    return s_nm + "(" + s_args + ")";
  }
  if i_k == 15 {
    s_nm = p_str(in s_pool, int(l_aux[int(l_ex[i_b + 3])]), int(l_aux[int(l_ex[i_b + 3]) + 1]));
    if s_nm == "set" && i_eb >= 3 {
      return "g_fb[u32(" + wgsl_expr(int(l_aux[i_ea + 1]), in l_ex, in l_aux, in s_pool) + ") * sc_uni.width + u32(" + wgsl_expr(int(l_aux[i_ea]), in l_ex, in l_aux, in s_pool) + ")] = " + wgsl_expr(int(l_aux[i_ea + 2]), in l_ex, in l_aux, in s_pool);
    }
    for i_m in 0..i_eb {
      if i_m > 0 { s_args += ", "; }
      s_args += wgsl_expr(int(l_aux[i_ea + i_m]), in l_ex, in l_aux, in s_pool);
    }
    return p_str(in s_pool, i_eo, i_el) + "_" + s_nm + "(" + s_args + ")";
  }
  return "0.0f";
}

@max_depth(64)
fn wgsl_stmt(in i_sid, in s_ind, inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool) -> void {
  if i_sid < 0 { return; }
  i_b = i_sid * 12;
  if int(l_st[i_b + 11]) == 1 { return; }
  i_k = int(l_st[i_b]);
  i_a = int(l_st[i_b + 1]);
  i_c = int(l_st[i_b + 2]);
  i_d = int(l_st[i_b + 3]);
  i_e = int(l_st[i_b + 4]);
  i_f = int(l_st[i_b + 5]);
  i_g = int(l_st[i_b + 6]);
  i_so = int(l_st[i_b + 7]);
  i_sl = int(l_st[i_b + 8]);
  s_nm = p_str(in s_pool, i_so, i_sl);
  s_pt = ""; i_m = 0;
  if i_k == 19 {
    s_nm = p_str(in s_pool, i_so, i_sl);
    s_out += s_ind + "// @stack " + s_nm + "(" + str(i_a) + "B)\n";
    return;
  }
  if i_k == 1 {
    if (i_f % 4) >= 2 {
      s_out += s_ind + "// @shared " + s_nm + " promoted to workgroup\n";
      return;
    }
    if !str_contains(s_decl, "|" + s_nm + "|") {
      s_decl += s_nm + "|";
      s_pt = code_to_ty(i_g);
      if i_g == 0 { s_pt = preset_type(in s_nm); }
      s_out += s_ind + "var " + s_nm + ": " + wgsl_ty_name(in s_pt) + " = " + wgsl_expr(i_c, in l_ex, in l_aux, in s_pool) + ";\n";
    } else {
      s_out += s_ind + s_nm + " " + code_to_assign_op(i_a) + " " + wgsl_expr(i_c, in l_ex, in l_aux, in s_pool) + ";\n";
    }
  } else if i_k == 11 {
    s_out += s_ind + "for (var " + s_nm + ": i32 = " + wgsl_expr(i_a, in l_ex, in l_aux, in s_pool) + "; " + s_nm + " < " + wgsl_expr(i_c, in l_ex, in l_aux, in s_pool) + "; " + s_nm + "++) {\n";
    for i_m in 0..i_f { wgsl_stmt(int(l_aux[i_e + i_m]), in s_ind + "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
    s_out += s_ind + "}\n";
  } else if i_k == 10 {
    s_out += s_ind + "if (" + wgsl_expr(i_a, in l_ex, in l_aux, in s_pool) + ") {\n";
    for i_m in 0..i_d { wgsl_stmt(int(l_aux[i_c + i_m]), in s_ind + "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
    if i_f > 0 {
      s_out += s_ind + "} else {\n";
      for i_m in 0..i_f { wgsl_stmt(int(l_aux[i_e + i_m]), in s_ind + "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
    }
    s_out += s_ind + "}\n";
  } else if i_k == 20 {
    s_out += s_ind + "switch (i32(" + wgsl_expr(i_a, in l_ex, in l_aux, in s_pool) + ")) {\n";
    for i_m in 0..int(l_st[i_sid * 12 + 7]) {
      i_ae = i_e + i_m * 4;
      s_out += s_ind + "  case " + str(int(l_aux[int(l_aux[i_ae])])) + "i: {\n";
      for i_n in 0..int(l_aux[i_ae + 3]) {
        wgsl_stmt(int(l_aux[int(l_aux[i_ae + 2]) + i_n]), in s_ind + "    ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool);
      }
      s_out += s_ind + "  }\n";
    }
    s_out += s_ind + "  default: {\n";
    for i_m in 0..int(l_st[i_sid * 12 + 6]) { wgsl_stmt(int(l_aux[i_f + i_m]), in s_ind + "    ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
    s_out += s_ind + "  }\n" + s_ind + "}\n";
  } else if i_k == 13 {
    if i_a >= 0 { s_out += s_ind + "return " + wgsl_expr(i_a, in l_ex, in l_aux, in s_pool) + ";\n"; }
    else { s_out += s_ind + "return;\n"; }
  } else if i_k == 17 {
    s_out += s_ind + wgsl_expr(i_a, in l_ex, in l_aux, in s_pool) + ";\n";
  }
}

fn emit_wgsl_self(in l_sp, in l_ex, in l_st, in l_aux, in l_fn, in s_pool) -> str {
  s_out = "// Generated by stackC Self-Hosted Compiler -> WGSL WebGPU Compute Target\n";
  s_out += "// verified: gpu_kernels=" + str(int(l_sp[8])) + " simd_ops=" + str(int(l_sp[9])) + " fma_ops=" + str(int(l_sp[10])) + " locks=0\n\n";
  s_out += "struct ScUniforms { width: u32, height: u32, time: f32, _pad: u32 };\n";
  s_out += "@group(0) @binding(0) var<uniform> sc_uni: ScUniforms;\n";
  s_out += "@group(0) @binding(1) var<storage, read_write> g_fb: array<vec4<f32>>;\n\n";
  i_fi = 0; i_si = 0; i_fc = l_fn.len() / 22;
  i_wx = 0; i_wy = 0; i_bs = 0; i_sc = 0;
  s_fnm = ""; s_decl = "|";
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 5]) == 0 && int(l_fn[i_fi * 22 + 19]) == 1 {
      s_fnm = p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1]));
      i_wx = int(l_fn[i_fi * 22 + 10]); i_wy = int(l_fn[i_fi * 22 + 11]);
      i_bs = int(l_fn[i_fi * 22 + 8]); i_sc = int(l_fn[i_fi * 22 + 9]);
      if i_wx > 0 {
        s_out += "var<workgroup> wg_" + s_fnm + ": array<vec4<f32>, 64>;\n";
        s_out += "@compute @workgroup_size(" + str(i_wx) + ", " + str(i_wy) + ", 1)\n";
        s_out += "fn " + s_fnm + "(@builtin(global_invocation_id) gid: vec3<u32>) {\n";
        s_out += "  var i_gx: i32 = i32(gid.x);\n  var i_gy: i32 = i32(gid.y);\n";
        s_out += "  var i_w: i32 = i32(sc_uni.width);\n  var i_h: i32 = i32(sc_uni.height);\n";
        s_decl = "|i_gx|i_gy|i_w|i_h|";
        for i_si in 0..i_sc { wgsl_stmt(int(l_aux[i_bs + i_si]), in "  ", inout s_out, inout s_decl, in l_ex, in l_st, in l_aux, in s_pool); }
        s_out += "}\n\n";
      }
    }
  }
  return s_out;
}

@max_depth(64)
fn emit_sclib_expr(in i_eid, in l_ex, in l_st, in l_aux, in s_pool) -> str {
  if i_eid < 0 { return "0"; }
  i_b = i_eid * 9;
  i_k = int(l_ex[i_b]);
  i_ea = int(l_ex[i_b + 1]);
  i_eb = int(l_ex[i_b + 2]);
  i_ec = int(l_ex[i_b + 3]);
  i_eo = int(l_ex[i_b + 4]);
  i_el = int(l_ex[i_b + 5]);
  f_v = l_ex[i_b + 6];
  s_r = ""; s_hdr = "";
  i_m = 0; i_mo = 0; i_ml = 0;
  if i_k == 1 { return str(int(f_v)); }
  if i_k == 2 { return format_float_lit(f_v); }
  if i_k == 3 { if f_v != 0.0 { return "true"; } return "false"; }
  if i_k == 4 { return str_quote(p_str(in s_pool, i_eo, i_el)); }
  if i_k == 5 { return p_str(in s_pool, i_eo, i_el); }
  if i_k == 6 {
    return "(" + emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + " " + p_str(in s_pool, i_eo, i_el) + " " + emit_sclib_expr(i_eb, in l_ex, in l_st, in l_aux, in s_pool) + ")";
  }
  if i_k == 7 {
    return "(" + p_str(in s_pool, i_eo, i_el) + emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + ")";
  }
  if i_k == 8 { return "pipe(" + emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + ")"; }
  if i_k == 9 {
    s_r = "[";
    for i_m in 0..i_eb {
      if i_m > 0 { s_r += ", "; }
      s_r += emit_sclib_expr(int(l_aux[i_ea + i_m]), in l_ex, in l_st, in l_aux, in s_pool);
    }
    return s_r + "]";
  }
  if i_k == 10 {
    s_r = "vec(";
    for i_m in 0..i_eb {
      if i_m > 0 { s_r += ", "; }
      s_r += emit_sclib_expr(int(l_aux[i_ea + i_m]), in l_ex, in l_st, in l_aux, in s_pool);
    }
    return s_r + ")";
  }
  if i_k == 11 {
    if i_ec >= 0 {
      return "mat(" + emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + ", " + emit_sclib_expr(i_eb, in l_ex, in l_st, in l_aux, in s_pool) + ", " + emit_sclib_expr(i_ec, in l_ex, in l_st, in l_aux, in s_pool) + ")";
    }
    return "mat(" + emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + ", " + emit_sclib_expr(i_eb, in l_ex, in l_st, in l_aux, in s_pool) + ")";
  }
  if i_k == 12 {
    if i_ec >= 0 {
      return emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + "[" + emit_sclib_expr(i_eb, in l_ex, in l_st, in l_aux, in s_pool) + ", " + emit_sclib_expr(i_ec, in l_ex, in l_st, in l_aux, in s_pool) + "]";
    }
    return emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + "[" + emit_sclib_expr(i_eb, in l_ex, in l_st, in l_aux, in s_pool) + "]";
  }
  if i_k == 13 {
    return emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + "[" + emit_sclib_expr(i_eb, in l_ex, in l_st, in l_aux, in s_pool) + ".." + emit_sclib_expr(i_ec, in l_ex, in l_st, in l_aux, in s_pool) + "]";
  }
  if i_k == 14 {
    s_r = p_str(in s_pool, i_eo, i_el) + "(";
    for i_m in 0..i_eb {
      if i_m > 0 { s_r += ", "; }
      s_r += emit_sclib_expr(int(l_aux[i_ea + i_m]), in l_ex, in l_st, in l_aux, in s_pool);
    }
    return s_r + ")";
  }
  if i_k == 15 {
    i_mo = int(l_aux[i_ec]);
    i_ml = int(l_aux[i_ec + 1]);
    s_r = p_str(in s_pool, i_eo, i_el) + "." + p_str(in s_pool, i_mo, i_ml) + "(";
    for i_m in 0..i_eb {
      if i_m > 0 { s_r += ", "; }
      s_r += emit_sclib_expr(int(l_aux[i_ea + i_m]), in l_ex, in l_st, in l_aux, in s_pool);
    }
    return s_r + ")";
  }
  if i_k == 16 { return emit_sclib_expr(i_ea, in l_ex, in l_st, in l_aux, in s_pool) + "." + p_str(in s_pool, i_eo, i_el); }
  if i_k == 17 {
    s_hdr = "region";
    if i_ec >= 0 { s_hdr += " @cache(" + str(i_ec) + "B)"; }
    if i_eo == 1 { s_hdr += " @wipe"; }
    s_r = s_hdr + " {\n";
    for i_m in 0..i_eb {
      emit_sclib_stmt(int(l_aux[i_ea + i_m]), in "  ", inout s_r, in l_ex, in l_st, in l_aux, in s_pool);
    }
    return s_r + "}";
  }
  return "0";
}

@max_depth(64)
fn emit_sclib_stmt(in i_sid, in s_ind, inout s_out, in l_ex, in l_st, in l_aux, in s_pool) -> void {
  if i_sid < 0 { return; }
  i_b = i_sid * 12;
  if int(l_st[i_b + 11]) == 1 { return; }
  i_k = int(l_st[i_b]);
  i_a = int(l_st[i_b + 1]);
  i_c = int(l_st[i_b + 2]);
  i_d = int(l_st[i_b + 3]);
  i_e = int(l_st[i_b + 4]);
  i_f = int(l_st[i_b + 5]);
  i_g = int(l_st[i_b + 6]);
  i_so = int(l_st[i_b + 7]);
  i_sl = int(l_st[i_b + 8]);
  i_tag = int(l_st[i_b + 10]);
  s_nm = p_str(in s_pool, i_so, i_sl);
  s_r = ""; s_sn = ""; s_op = "";
  i_m = 0; i_n = 0; i_cap = 0; i_ae = 0; i_aid = 0; i_fi = 0; i_to = 0; i_tl = 0;
  if i_k == 19 { return; }
  if i_k == 1 {
    s_r = s_ind;
    if int(i_f / 4) % 2 == 1 { s_r += "let "; }
    s_r += s_nm;
    if i_d > 0 {
      if i_e > 0 { s_r += "[" + str(i_d) + ", " + str(i_e) + "]"; }
      else { s_r += "[" + str(i_d) + "]"; }
    }
    if i_g > 0 { s_r += ": " + code_to_ty(i_g); }
    if (i_f % 2) == 1 { s_r += " @cache"; }
    if (int(i_f / 2) % 2) == 1 { s_r += " @shared"; }
    if i_tag > 0 {
      i_to = int(i_tag / 1000) - 1;
      i_tl = i_tag % 1000;
      s_r += " @stack(" + p_str(in s_pool, i_to, i_tl) + ")";
    }
    s_out += s_r + " " + code_to_assign_op(i_a) + " " + emit_sclib_expr(i_c, in l_ex, in l_st, in l_aux, in s_pool) + ";\n";
    return;
  }
  if i_k == 2 {
    if i_d >= 0 {
      s_out += s_ind + s_nm + "[" + emit_sclib_expr(i_c, in l_ex, in l_st, in l_aux, in s_pool) + ", " + emit_sclib_expr(i_d, in l_ex, in l_st, in l_aux, in s_pool) + "] " + code_to_assign_op(i_a) + " " + emit_sclib_expr(i_e, in l_ex, in l_st, in l_aux, in s_pool) + ";\n";
    } else {
      s_out += s_ind + s_nm + "[" + emit_sclib_expr(i_c, in l_ex, in l_st, in l_aux, in s_pool) + "] " + code_to_assign_op(i_a) + " " + emit_sclib_expr(i_e, in l_ex, in l_st, in l_aux, in s_pool) + ";\n";
    }
    return;
  }
  if i_k == 3 {
    s_r = s_ind + "clear ";
    for i_m in 0..i_c {
      if i_m > 0 { s_r += ", "; }
      i_n = i_a + i_m * 5;
      i_cap = int(l_aux[i_n]);
      s_sn = p_str(in s_pool, int(l_aux[i_n + 1]), int(l_aux[i_n + 2]));
      if i_cap == 2 {
        s_r += s_sn + "[" + str(int(l_aux[i_n + 3])) + ".." + str(int(l_aux[i_n + 4])) + "]";
      } else if i_cap == 4 {
        s_r += s_sn + "[" + emit_sclib_expr(int(l_aux[i_n + 3]), in l_ex, in l_st, in l_aux, in s_pool) + ".." + emit_sclib_expr(int(l_aux[i_n + 4]), in l_ex, in l_st, in l_aux, in s_pool) + "]";
      } else if i_cap == 5 {
        s_r += s_sn + ".tail(" + emit_sclib_expr(int(l_aux[i_n + 3]), in l_ex, in l_st, in l_aux, in s_pool) + ")";
      } else if i_cap == 6 {
        s_r += s_sn + ".head(" + emit_sclib_expr(int(l_aux[i_n + 3]), in l_ex, in l_st, in l_aux, in s_pool) + ")";
      } else if i_cap == 7 {
        s_r += s_sn + ".keep(" + emit_sclib_expr(int(l_aux[i_n + 3]), in l_ex, in l_st, in l_aux, in s_pool) + ")";
      } else if i_cap == 8 {
        s_r += "@stack(" + s_sn + ")";
      } else {
        s_r += s_sn;
      }
    }
    s_out += s_r + ";\n";
    return;
  }
  if i_k == 4 {
    if i_a == 1 {
      s_op = "pin"; if i_f == 1 { s_op = "prefetch"; }
      s_r = s_ind + s_op + " " + emit_sclib_expr(i_c, in l_ex, in l_st, in l_aux, in s_pool) + " -> @cache";
      if i_d >= 0 { s_r += "[" + str(i_d) + "]"; }
      s_out += s_r + ";\n";
    } else if i_a == 2 {
      s_r = s_ind + "flush " + emit_sclib_expr(i_c, in l_ex, in l_st, in l_aux, in s_pool);
      if i_e >= 0 { s_r += " -> " + p_str(in s_pool, i_e, i_f); }
      s_out += s_r + ";\n";
    } else {
      s_out += s_ind + "evict " + emit_sclib_expr(i_c, in l_ex, in l_st, in l_aux, in s_pool) + ";\n";
    }
    return;
  }
  if i_k == 5 {
    s_r = s_ind;
    if str_len(s_nm) > 0 {
      if i_f >= 4 { s_r += "let "; }
      s_r += s_nm + " = ";
    }
    s_r += "region";
    if i_d >= 0 { s_r += " @cache(" + str(i_d) + "B)"; }
    if i_tag > 0 {
      i_to = int(i_tag / 1000) - 1;
      i_tl = i_tag % 1000;
      s_r += " @stack(" + p_str(in s_pool, i_to, i_tl) + ")";
    }
    if i_e == 1 { s_r += " @wipe"; }
    s_out += s_r + " {\n";
    for i_m in 0..i_c {
      emit_sclib_stmt(int(l_aux[i_a + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
    }
    if str_len(s_nm) > 0 { s_out += s_ind + "};\n"; }
    else { s_out += s_ind + "}\n"; }
    return;
  }
  if i_k == 6 {
    s_out += s_ind + "par {\n";
    for i_m in 0..i_c {
      i_ae = int(l_aux[i_a + i_m]);
      s_sn = p_str(in s_pool, int(l_aux[i_ae]), int(l_aux[i_ae + 1]));
      i_cap = int(l_aux[i_ae + 2]);
      s_r = s_ind + "  " + s_sn + "(";
      for i_n in 0..i_cap {
        if i_n > 0 { s_r += ", "; }
        i_fi = int(l_aux[i_ae + 4 + i_n * 3]);
        i_aid = int(l_aux[i_ae + 4 + i_n * 3 + 1]);
        if i_fi == 4 {
          if int(l_aux[i_ae + 4 + i_n * 3 + 2]) == 1 { s_r += "reduce(*) "; }
          else { s_r += "reduce(+) "; }
        } else if i_fi != 0 {
          s_r += code_to_mode(i_fi) + " ";
        }
        s_r += emit_sclib_expr(i_aid, in l_ex, in l_st, in l_aux, in s_pool);
      }
      s_out += s_r + ");\n";
    }
    s_out += s_ind + "}\n";
    return;
  }
  if i_k == 9 {
    s_r = s_ind + "dispatch(" + s_nm + ", " + emit_sclib_expr(i_a, in l_ex, in l_st, in l_aux, in s_pool) + ", " + emit_sclib_expr(i_c, in l_ex, in l_st, in l_aux, in s_pool);
    for i_m in 0..i_e {
      i_fi = int(l_aux[i_d + i_m * 3]);
      i_aid = int(l_aux[i_d + i_m * 3 + 1]);
      s_r += ", ";
      if i_fi != 0 { s_r += code_to_mode(i_fi) + " "; }
      s_r += emit_sclib_expr(i_aid, in l_ex, in l_st, in l_aux, in s_pool);
    }
    s_out += s_r + ");\n";
    return;
  }
  if i_k == 10 {
    s_out += s_ind + "if " + emit_sclib_expr(i_a, in l_ex, in l_st, in l_aux, in s_pool) + " {\n";
    for i_m in 0..i_d {
      emit_sclib_stmt(int(l_aux[i_c + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
    }
    if i_f > 0 {
      s_out += s_ind + "} else {\n";
      for i_m in 0..i_f {
        emit_sclib_stmt(int(l_aux[i_e + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
      }
    }
    s_out += s_ind + "}\n";
    return;
  }
  if i_k == 20 {
    s_out += s_ind + "switch " + emit_sclib_expr(i_a, in l_ex, in l_st, in l_aux, in s_pool) + " {\n";
    for i_m in 0..int(l_st[i_sid * 12 + 7]) {
      i_ae = i_e + i_m * 4;
      s_out += s_ind + "  case " + str(int(l_aux[int(l_aux[i_ae])])) + " => {\n";
      for i_n in 0..int(l_aux[i_ae + 3]) {
        emit_sclib_stmt(int(l_aux[int(l_aux[i_ae + 2]) + i_n]), in s_ind + "    ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
      }
      s_out += s_ind + "  }\n";
    }
    if int(l_st[i_sid * 12 + 6]) > 0 {
      s_out += s_ind + "  default => {\n";
      for i_m in 0..int(l_st[i_sid * 12 + 6]) { emit_sclib_stmt(int(l_aux[i_f + i_m]), in s_ind + "    ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool); }
      s_out += s_ind + "  }\n";
    }
    s_out += s_ind + "}\n";
    return;
  }
  if i_k == 11 {
    s_r = s_ind + "for " + s_nm + " in " + emit_sclib_expr(i_a, in l_ex, in l_st, in l_aux, in s_pool) + ".." + emit_sclib_expr(i_c, in l_ex, in l_st, in l_aux, in s_pool);
    if i_d >= 0 { s_r += " step " + emit_sclib_expr(i_d, in l_ex, in l_st, in l_aux, in s_pool); }
    s_out += s_r + " {\n";
    for i_m in 0..i_f {
      emit_sclib_stmt(int(l_aux[i_e + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
    }
    s_out += s_ind + "}\n";
    return;
  }
  if i_k == 12 {
    s_r = s_ind + "while ";
    if i_c > 0 { s_r += "@bound(" + str(i_c) + ") "; }
    s_out += s_r + "(" + emit_sclib_expr(i_a, in l_ex, in l_st, in l_aux, in s_pool) + ") {\n";
    for i_m in 0..i_e {
      emit_sclib_stmt(int(l_aux[i_d + i_m]), in s_ind + "  ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
    }
    s_out += s_ind + "}\n";
    return;
  }
  if i_k == 13 {
    if i_a >= 0 { s_out += s_ind + "return " + emit_sclib_expr(i_a, in l_ex, in l_st, in l_aux, in s_pool) + ";\n"; }
    else { s_out += s_ind + "return;\n"; }
    return;
  }
  if i_k == 14 {
    s_out += s_ind + "yield " + emit_sclib_expr(i_a, in l_ex, in l_st, in l_aux, in s_pool) + ";\n";
    return;
  }
  if i_k == 15 { s_out += s_ind + "break;\n"; return; }
  if i_k == 16 { s_out += s_ind + "continue;\n"; return; }
  if i_k == 17 {
    s_out += s_ind + emit_sclib_expr(i_a, in l_ex, in l_st, in l_aux, in s_pool) + ";\n";
    return;
  }
}

fn emit_sclib_self(in s_mod_name, in l_sp, in l_ex, in l_st, in l_aux, in l_fn, in s_pool) -> str {
  s_out = "module " + str_quote(s_mod_name) + ";\n";
  s_out += "// stackC Functional-Range Library (files=" + str(c_max(1, int(l_sp[34]))) + ", opt_folded=" + str(int(l_sp[12])) + ", opt_fma=" + str(int(l_sp[13])) + ", locks=0)\n\n";
  i_fc = l_fn.len() / 22;
  i_fi = 0; i_pi = 0; i_ps = 0; i_pc = 0; i_bs = 0; i_sc = 0;
  i_mc = 0; i_no = 0; i_nl = 0; i_rop = 0;
  i_wx = 0; i_wy = 0; i_bm = 0; i_bc = 0; i_bca = 0; i_md = 0;
  s_fnm = ""; s_kw = ""; s_pars = ""; s_bp = "";
  for i_fi in 0..i_fc {
    if int(l_fn[i_fi * 22 + 5]) == 0 && int(l_fn[i_fi * 22 + 19]) == 1 {
      s_fnm = p_str(in s_pool, int(l_fn[i_fi * 22]), int(l_fn[i_fi * 22 + 1]));
      if s_fnm != "main" {
        s_out += "export component " + s_fnm + " {\n";
        i_bm = int(l_fn[i_fi * 22 + 13]);
        i_bc = int(l_fn[i_fi * 22 + 14]);
        i_bca = int(l_fn[i_fi * 22 + 15]);
        if i_bm >= 0 || i_bc >= 0 || i_bca >= 0 {
          s_bp = "";
          if i_bm >= 0 { s_bp += "mem: " + str(i_bm) + "B"; }
          if i_bc >= 0 { if str_len(s_bp) > 0 { s_bp += ", "; } s_bp += "cache: " + str(i_bc) + "B"; }
          if i_bca >= 0 { if str_len(s_bp) > 0 { s_bp += ", "; } s_bp += "call: " + str(i_bca) + "B"; }
          s_out += "  @budget(" + s_bp + ")\n";
        }
        i_md = int(l_fn[i_fi * 22 + 16]);
        if i_md >= 0 { s_out += "  @max_depth(" + str(i_md) + ")\n"; }
        i_wx = int(l_fn[i_fi * 22 + 10]);
        i_wy = int(l_fn[i_fi * 22 + 11]);
        if i_wx > 0 { s_out += "  @gpu(" + str(i_wx) + ", " + str(i_wy) + ")\n"; }
        s_kw = "fn";
        if int(l_fn[i_fi * 22 + 3]) == 1 { s_kw = "functio"; }
        i_ps = int(l_fn[i_fi * 22 + 6]);
        i_pc = int(l_fn[i_fi * 22 + 7]);
        s_pars = "";
        for i_pi in 0..i_pc {
          if i_pi > 0 { s_pars += ", "; }
          i_mc = int(l_aux[i_ps + i_pi * 7]);
          i_no = int(l_aux[i_ps + i_pi * 7 + 1]);
          i_nl = int(l_aux[i_ps + i_pi * 7 + 2]);
          i_rop = int(l_aux[i_ps + i_pi * 7 + 6]);
          if i_mc == 4 {
            if i_rop == 1 { s_pars += "reduce(*) "; } else { s_pars += "reduce(+) "; }
          } else if i_mc != 0 {
            s_pars += code_to_mode(i_mc) + " ";
          }
          s_pars += p_str(in s_pool, i_no, i_nl);
        }
        s_out += "  " + s_kw + " " + s_fnm + "(" + s_pars + ") -> " + code_to_ty(int(l_fn[i_fi * 22 + 2])) + " {\n";
        i_bs = int(l_fn[i_fi * 22 + 8]);
        i_sc = int(l_fn[i_fi * 22 + 9]);
        for i_pi in 0..i_sc {
          emit_sclib_stmt(int(l_aux[i_bs + i_pi]), in "    ", inout s_out, in l_ex, in l_st, in l_aux, in s_pool);
        }
        s_out += "  }\n}\n\n";
      }
    }
  }
  return s_out;
}

// ============================================================================
// SECTION 7: AI Telemetry Formatters & Native CLI Entry (`main`)
// ============================================================================

fn build_summary_json_self(in l_sp) -> str {
  s_ok = "true";
  if int(l_sp[4]) > 0 { s_ok = "false"; }
  s_bot = "none";
  if int(l_sp[4]) > 0 { s_bot = "compile_error"; }
  else if int(l_sp[22]) * 2 > int(l_sp[2]) { s_bot = "cache_pressure"; }
  else if int(l_sp[8]) > 0 { s_bot = "gpu_dispatch"; }
  s_j = "{\"ok\":" + s_ok;
  s_j += ",\"files\":" + str(c_max(1, int(l_sp[34])));
  s_j += ",\"stacks\":" + str(int(l_sp[35]));
  s_j += ",\"mem\":[" + str(int(l_sp[21])) + "," + str(int(l_sp[1])) + "]";
  s_j += ",\"cache\":[" + str(int(l_sp[22])) + "," + str(int(l_sp[2])) + "]";
  s_j += ",\"call\":[" + str(int(l_sp[23])) + "," + str(int(l_sp[3])) + "]";
  s_j += ",\"icache_b\":" + str(int(l_sp[18]));
  s_j += ",\"saved_icache_b\":" + str(int(l_sp[19]));
  s_j += ",\"pruned_fns\":" + str(int(l_sp[16]));
  s_j += ",\"par_lanes\":" + str(int(l_sp[7]));
  s_j += ",\"locks\":0";
  s_j += ",\"gpu_kernels\":" + str(int(l_sp[8]));
  s_j += ",\"simd_ops\":" + str(int(l_sp[9]));
  s_j += ",\"fma_ops\":" + str(int(l_sp[10]));
  s_j += ",\"warp_divergences\":" + str(int(l_sp[11]));
  s_j += ",\"opt_folded\":" + str(int(l_sp[12]));
  s_j += ",\"opt_fma_fused\":" + str(int(l_sp[13]));
  s_j += ",\"opt_strength_red\":" + str(int(l_sp[14]));
  s_j += ",\"opt_dce_stmts\":" + str(int(l_sp[15]));
  s_j += ",\"gc_stacks\":" + str(int(l_sp[37]));
  s_j += ",\"gc_auto_reclaims\":" + str(int(l_sp[38]));
  s_j += ",\"gc_saved_b\":" + str(int(l_sp[39]));
  s_j += ",\"bottleneck\":" + str_quote(s_bot) + "}";
  return s_j;
}

fn format_diags_self(in s_fmt, in l_sp, in l_diag, in s_pool) -> str {
  s_out = "";
  i_dc = l_diag.len() / 12;
  i_di = 0; i_b = 0; i_lvl = 0; i_ln = 0; i_need = 0; i_cap = 0;
  s_code = ""; s_sym = ""; s_msg = ""; s_fix = ""; s_ls = "";
  for i_di in 0..i_dc {
    i_b = i_di * 12;
    i_lvl = int(l_diag[i_b]);
    s_code = p_str(in s_pool, int(l_diag[i_b + 1]), int(l_diag[i_b + 2]));
    i_ln = int(l_diag[i_b + 3]);
    s_sym = p_str(in s_pool, int(l_diag[i_b + 4]), int(l_diag[i_b + 5]));
    s_msg = p_str(in s_pool, int(l_diag[i_b + 6]), int(l_diag[i_b + 7]));
    s_fix = p_str(in s_pool, int(l_diag[i_b + 8]), int(l_diag[i_b + 9]));
    i_need = int(l_diag[i_b + 10]);
    i_cap = int(l_diag[i_b + 11]);
    s_ls = "err"; if i_lvl == 1 { s_ls = "warn"; }
    if s_fmt == "jsonl" {
      s_out += "{\"lvl\":" + str_quote(s_ls) + ",\"code\":" + str_quote(s_code) + ",\"ln\":" + str(i_ln) + ",\"sym\":" + str_quote(s_sym);
      if i_need >= 0 { s_out += ",\"need\":" + str(i_need); }
      if i_cap >= 0 { s_out += ",\"cap\":" + str(i_cap); }
      if str_len(s_fix) > 0 { s_out += ",\"fix\":" + str_quote(s_fix); }
      else { s_out += ",\"msg\":" + str_quote(s_msg); }
      s_out += "}\n";
    } else if s_fmt == "line" {
      s_out += s_ls + " L" + str(i_ln) + " " + s_code + " " + s_sym + ": " + s_msg + "\n";
    } else {
      s_out += "[" + s_ls + " " + s_code + " @ line " + str(i_ln) + "] " + s_sym + ": " + s_msg;
      if str_len(s_fix) > 0 { s_out += " (fix: " + s_fix + ")"; }
      s_out += "\n";
    }
  }
  s_out += build_summary_json_self(in l_sp);
  return s_out;
}

fn format_ai_pack_self(in s_src_path, in l_sp, in l_diag, in s_pool) -> str {
  s_out = "SC_AI_PACK file=" + s_src_path + "\n";
  s_out += "BUDGET @mem=" + str(int(l_sp[21])) + "/" + str(int(l_sp[1])) + " @cache=" + str(int(l_sp[22])) + "/" + str(int(l_sp[2])) + " @call=" + str(int(l_sp[23])) + "/" + str(int(l_sp[3])) + "\n";
  s_out += format_diags_self(in "jsonl", in l_sp, in l_diag, in s_pool);
  return s_out;
}

fn init_compiler_state(inout l_sp) -> void {
  i_k = 0;
  for i_k in 0..320 { l_sp.push(0); }
  l_sp[1] = 65536;
  l_sp[2] = 8192;
  l_sp[3] = 4096;
  l_sp[34] = 1;
}

fn compile_unit_into(
  in s_src, in s_src_path,
  inout l_sp, inout l_tk, inout l_ex, inout l_st, inout l_aux,
  inout l_diag, inout l_fn, inout l_inc, inout l_cmp, inout l_top, inout s_pool
) -> void {
  l_tk.clear();
  l_sp[0] = 0;
  l_sp[26] = 0;
  s_lex_err = lex_source_soa(in s_src, inout l_tk);
  if str_len(s_lex_err) > 0 {
    add_diag(inout l_diag, inout s_pool, inout l_sp, 0, "E_SYNTAX", 1, "lex", s_lex_err, "fix_syntax", -1, -1);
    return;
  }
  parse_program_top(in s_src, in s_src_path, in l_tk, inout l_sp, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout s_pool, inout l_fn, inout l_inc, inout l_cmp, inout l_top);
}

fn compile_source_self(
  in s_src, in s_src_path,
  inout l_sp, inout l_tk, inout l_ex, inout l_st, inout l_aux,
  inout l_diag, inout l_fn, inout l_inc, inout l_cmp, inout l_top, inout s_pool
) -> void {
  init_compiler_state(inout l_sp);
  compile_unit_into(in s_src, in s_src_path, inout l_sp, inout l_tk, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout l_fn, inout l_inc, inout l_cmp, inout l_top, inout s_pool);
  verify_all_self(inout l_sp, inout l_ex, in l_st, in l_aux, inout l_fn, in l_cmp, in l_top, inout l_diag, inout s_pool);
  if int(l_sp[4]) == 0 {
    optimize_all_self(inout l_sp, inout l_ex, inout l_st, inout l_aux, in l_fn, inout s_pool);
  }
}

fn strip_sc_ext(in s_src_path) -> str {
  if str_ends_with(s_src_path, ".sclib") {
    return str_slice(s_src_path, 0, str_len(s_src_path) - 6);
  }
  if str_ends_with(s_src_path, ".sc") || str_ends_with(s_src_path, ".rc") {
    return str_slice(s_src_path, 0, str_len(s_src_path) - 3);
  }
  return s_src_path;
}

fn default_out_exe(in s_src_path) -> str {
  return strip_sc_ext(in s_src_path) + ".exe";
}

fn default_out_lib(in s_src_path) -> str {
  return strip_sc_ext(in s_src_path) + ".sclib";
}

fn default_out_sae(in s_src_path) -> str {
  return strip_sc_ext(in s_src_path) + ".sae";
}

fn derive_mod_name(in s_path) -> str {
  i_last = -1;
  i_i = 0;
  s_ch = "";
  for i_i in 0..str_len(s_path) {
    s_ch = str_slice(s_path, i_i, i_i + 1);
    if s_ch == "/" || s_ch == "\\" { i_last = i_i; }
  }
  s_stem = str_slice(s_path, i_last + 1, str_len(s_path));
  return strip_sc_ext(in s_stem);
}

fn main() -> i64 {
  i_argc = args_len();
  if i_argc < 2 {
    print("stackc.exe v4.0 (self-hosted optimizing compiler + SAE/SAI offline packager)");
    print("Usage: stackc <check|run|build|build-sae|build-sai|pack-sai|inspect-sae|inspect-sai|build-lib|emit-ir|emit-c|emit-rs|emit-wgsl|ai-pack|ide> <file> [-o out] [--name=mod] [--icon=spec] [--kind=app] [--media=dir] [--sae] [--diag=jsonl|line|human] [--profile]");
    return 0;
  }

  s_cmd = arg_at(1);
  if s_cmd == "--version" || s_cmd == "-v" {
    print("stackc 4.0.0-selfhost");
    return 0;
  }
  if s_cmd == "--help" || s_cmd == "-h" {
    print("Usage: stackc <check|run|build|build-sae|build-sai|pack-sai|inspect-sae|inspect-sai|build-lib|emit-ir|emit-c|emit-rs|emit-wgsl|ai-pack|ide> <file> [-o out] [--name=mod] [--icon=spec] [--kind=app] [--media=dir] [--sae] [--diag=jsonl|line|human] [--profile]");
    return 0;
  }
  if s_cmd == "ide" {
    s_ide = find_repo_file(in "stackide.exe", in exe_dir());
    s_a2 = "";
    if i_argc >= 3 { s_a2 = arg_at(2); }
    return exec_cmd(s_ide, s_a2);
  }
  if i_argc < 3 {
    print("Missing input file");
    return 1;
  }

  s_diag_fmt = "jsonl";
  if s_cmd == "run" { s_diag_fmt = "line"; }
  s_out_flag = "";
  s_lib_name = "";
  s_icon_flag = "";
  s_kind_flag = "";
  s_media_flag = "";
  s_files = "";
  i_nfiles = 0;
  b_profile = false;
  b_sae_mode = (s_cmd == "build-sae" || s_cmd == "build-sai");
  i_i = 2;
  s_arg = "";
  while @bound(128) (i_i < i_argc) {
    s_arg = arg_at(i_i);
    if str_starts_with(s_arg, "--diag=") {
      s_diag_fmt = str_slice(s_arg, 7, str_len(s_arg));
    } else if str_starts_with(s_arg, "--name=") {
      s_lib_name = str_slice(s_arg, 7, str_len(s_arg));
    } else if str_starts_with(s_arg, "--icon=") {
      s_icon_flag = str_slice(s_arg, 7, str_len(s_arg));
    } else if str_starts_with(s_arg, "--kind=") {
      s_kind_flag = str_slice(s_arg, 7, str_len(s_arg));
    } else if str_starts_with(s_arg, "--media=") {
      s_media_flag = str_slice(s_arg, 8, str_len(s_arg));
    } else if s_arg == "--sae" {
      b_sae_mode = true;
    } else if s_arg == "--profile" {
      b_profile = true;
    } else if (s_arg == "-o" || s_arg == "--out") && i_i + 1 < i_argc {
      s_out_flag = arg_at(i_i + 1);
      i_i += 1;
    } else if !str_starts_with(s_arg, "-") {
      if i_nfiles > 0 { s_files += "\n"; }
      s_files += s_arg;
      i_nfiles += 1;
    }
    i_i += 1;
  }

  if i_nfiles == 0 {
    print("Missing input file");
    return 1;
  }

  s_file = str_split_at(s_files, "\n", 0);
  if s_cmd == "inspect-sae" {
    print(sae_inspect(s_file));
    if sae_verify(s_file) { return 0; }
    return 1;
  }
  if s_cmd == "inspect-sai" {
    print(sae_inspect_sai(s_file));
    if sae_verify_sai(s_file) { return 0; }
    return 1;
  }
  if s_cmd == "pack-sai" {
    s_out_sai_only = s_out_flag;
    if str_len(s_out_sai_only) == 0 { s_out_sai_only = strip_sc_ext(in str_replace(s_file, ".sae", "")) + ".sai"; }
    if sae_pack_sai(s_file, s_media_flag, s_out_sai_only) != 1 {
      print("{\"ok\":false,\"code\":\"E_SAI_PACK\",\"msg\":\"Failed to pack .sai container\"}");
      return 1;
    }
    print("{\"ok\":true,\"sai\":" + str_quote(s_out_sai_only) + ",\"inspect\":" + sae_inspect_sai(s_out_sai_only) + "}");
    return 0;
  }
  s_curf = "";
  for i_i in 0..i_nfiles {
    s_curf = str_split_at(s_files, "\n", i_i);
    if !file_exists(s_curf) {
      print("{\"lvl\":\"err\",\"code\":\"E_IO\",\"ln\":0,\"sym\":" + str_quote(s_curf) + ",\"msg\":\"Failed to read input file\"}");
      return 1;
    }
  }

  l_sp[320] = [];
  l_tk[262144] = [];
  l_ex[262144] = [];
  l_st[262144] = [];
  l_aux[262144] = [];
  l_diag[4096] = [];
  l_fn[8192] = [];
  l_inc[512] = [];
  l_cmp[1024] = [];
  l_top[1024] = [];
  s_pool = "";

  init_compiler_state(inout l_sp);
  if b_sae_mode { l_sp[52] = 1; }
  l_sp[34] = i_nfiles;
  s_src = "";
  for i_i in 0..i_nfiles {
    s_curf = str_split_at(s_files, "\n", i_i);
    s_src = read_file(s_curf);
    compile_unit_into(in s_src, in s_curf, inout l_sp, inout l_tk, inout l_ex, inout l_st, inout l_aux, inout l_diag, inout l_fn, inout l_inc, inout l_cmp, inout l_top, inout s_pool);
  }
  verify_all_self(inout l_sp, inout l_ex, in l_st, in l_aux, inout l_fn, in l_cmp, in l_top, inout l_diag, inout s_pool);
  if int(l_sp[4]) == 0 {
    optimize_all_self(inout l_sp, inout l_ex, inout l_st, inout l_aux, in l_fn, inout s_pool);
  }

  if s_cmd == "check" {
    print(format_diags_self(in s_diag_fmt, in l_sp, in l_diag, in s_pool));
    if int(l_sp[4]) > 0 { return 1; }
    return 0;
  }
  if s_cmd == "ai-pack" {
    print(format_ai_pack_self(in s_file, in l_sp, in l_diag, in s_pool));
    if int(l_sp[4]) > 0 { return 1; }
    return 0;
  }

  if int(l_sp[4]) > 0 {
    print(format_diags_self(in s_diag_fmt, in l_sp, in l_diag, in s_pool));
    return 1;
  }

  s_out = "";
  if s_cmd == "build-lib" || s_cmd == "lib" {
    s_out_lib = s_out_flag;
    if str_len(s_out_lib) == 0 { s_out_lib = default_out_lib(in s_file); }
    s_mod = s_lib_name;
    if str_len(s_mod) == 0 { s_mod = derive_mod_name(in s_out_lib); }
    s_out = emit_sclib_self(in s_mod, in l_sp, in l_ex, in l_st, in l_aux, in l_fn, in s_pool);
    write_file(s_out_lib, s_out);
    i_nfns = 0;
    for i_i in 0..(l_fn.len() / 22) {
      if int(l_fn[i_i * 22 + 5]) == 0 && int(l_fn[i_i * 22 + 19]) == 1 && p_str(in s_pool, int(l_fn[i_i * 22]), int(l_fn[i_i * 22 + 1])) != "main" {
        i_nfns += 1;
      }
    }
    print("{\"ok\":true,\"lib\":" + str_quote(s_out_lib) + ",\"module\":" + str_quote(s_mod) + ",\"files\":" + str(i_nfiles) + ",\"fns\":" + str(i_nfns) + ",\"opt_folded\":" + str(int(l_sp[12])) + ",\"opt_fma\":" + str(int(l_sp[13])) + ",\"opt_strength\":" + str(int(l_sp[14])) + "}");
    return 0;
  }
  if s_cmd == "emit-ir" {
    s_out = emit_ir_self(in l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool);
    if str_len(s_out_flag) > 0 { write_file(s_out_flag, s_out); } else { print(s_out); }
    return 0;
  }
  if s_cmd == "emit-c" {
    s_out = emit_c_self(in l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool);
    if str_len(s_out_flag) > 0 { write_file(s_out_flag, s_out); } else { print(s_out); }
    return 0;
  }
  if s_cmd == "emit-rs" {
    s_out = emit_rs_self(in s_file, inout l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool);
    if str_len(s_out_flag) > 0 { write_file(s_out_flag, s_out); } else { print(s_out); }
    return 0;
  }
  if s_cmd == "emit-wgsl" {
    s_out = emit_wgsl_self(in l_sp, in l_ex, in l_st, in l_aux, in l_fn, in s_pool);
    if str_len(s_out_flag) > 0 { write_file(s_out_flag, s_out); } else { print(s_out); }
    return 0;
  }

  s_emit_rs = "";
  s_out_exe = "";
  s_rc_out = "";
  s_out_sae = "";
  s_an = ""; s_av = "1.0"; s_ak = "app"; s_ai = "proc:default"; s_aa = "";
  s_man = ""; s_insp = "";
  s_out_final = "";
  i_rc = 0; i_pk = 0;

  if s_cmd == "build-sae" || s_cmd == "build-sai" {
    s_out_final = s_out_flag;
    if s_cmd == "build-sai" {
      if str_len(s_out_final) == 0 { s_out_final = strip_sc_ext(in s_file) + ".sai"; }
      s_out_sae = temp_dir() + "/stackc_main_" + str(pid()) + "_" + path_name(strip_sc_ext(in s_file)) + ".sae";
    } else {
      if str_len(s_out_final) == 0 { s_out_final = default_out_sae(in s_file); }
      s_out_sae = s_out_final;
    }
    s_out = emit_rs_self(in s_file, inout l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool);
    s_emit_rs = temp_dir() + "/stackc_sae_" + str(pid()) + ".rs";
    s_out_exe = temp_dir() + "/stackc_sae_" + str(pid()) + ".exe";
    write_file(s_emit_rs, s_out);
    if file_exists(s_out_exe) { remove_file(s_out_exe); }
    s_rc_out = exec_capture("rustc", "--edition\n2021\n-C\nopt-level=3\n-C\ntarget-cpu=native\n-C\nlto=thin\n-C\ncodegen-units=1\n-C\npanic=abort\n" + s_emit_rs + "\n-o\n" + s_out_exe);
    remove_file(s_emit_rs);
    if !file_exists(s_out_exe) || str_contains(s_rc_out, "error[") || str_contains(s_rc_out, "error:") {
      if file_exists(s_out_exe) { remove_file(s_out_exe); }
      print("{\"ok\":false,\"code\":\"E_RUSTC\",\"msg\":" + str_quote(s_rc_out) + "}");
      return 1;
    }
    if int(l_sp[43]) > 0 { s_an = p_str(in s_pool, int(l_sp[42]), int(l_sp[43])); }
    if str_len(s_lib_name) > 0 { s_an = s_lib_name; }
    if str_len(s_an) == 0 { s_an = derive_mod_name(in s_file); }
    if int(l_sp[45]) > 0 { s_av = p_str(in s_pool, int(l_sp[44]), int(l_sp[45])); }
    if int(l_sp[47]) > 0 { s_ak = p_str(in s_pool, int(l_sp[46]), int(l_sp[47])); }
    if str_len(s_kind_flag) > 0 { s_ak = s_kind_flag; }
    if int(l_sp[49]) > 0 { s_ai = p_str(in s_pool, int(l_sp[48]), int(l_sp[49])); }
    if str_len(s_icon_flag) > 0 { s_ai = s_icon_flag; }
    if int(l_sp[51]) > 0 { s_aa = p_str(in s_pool, int(l_sp[50]), int(l_sp[51])); }
    s_man = "{\"name\":" + str_quote(s_an) + ",\"version\":" + str_quote(s_av) + ",\"kind\":" + str_quote(s_ak) + ",\"icon\":" + str_quote(s_ai) + ",\"ai_actions\":" + str_quote(s_aa) + ",\"offline\":true,\"strict_files\":true,\"mem_cap\":" + str(int(l_sp[1])) + ",\"cache_cap\":" + str(int(l_sp[2])) + ",\"call_cap\":" + str(int(l_sp[3])) + "}";
    if str_len(s_media_flag) > 0 {
      i_pk = sae_pack_bundle(s_out_exe, s_out_sae, s_man, s_ai, s_media_flag);
    } else {
      i_pk = sae_pack(s_out_exe, s_out_sae, s_man, s_ai);
    }
    remove_file(s_out_exe);
    if i_pk != 1 {
      if s_cmd == "build-sai" && file_exists(s_out_sae) { remove_file(s_out_sae); }
      print("{\"ok\":false,\"code\":\"E_SAE_PACK\",\"msg\":\"Failed to pack .sae executable\"}");
      return 1;
    }
    if s_cmd == "build-sai" {
      i_pk = sae_pack_sai(s_out_sae, s_media_flag, s_out_final);
      remove_file(s_out_sae);
      if i_pk != 1 {
        print("{\"ok\":false,\"code\":\"E_SAI_PACK\",\"msg\":\"Failed to pack .sai archive\"}");
        return 1;
      }
      s_insp = sae_inspect_sai(s_out_final);
      print("{\"ok\":true,\"sai\":" + str_quote(s_out_final) + ",\"offline\":true,\"strict_files\":true,\"inspect\":" + s_insp + "}");
      return 0;
    }
    s_insp = sae_inspect(s_out_sae);
    print("{\"ok\":true,\"sae\":" + str_quote(s_out_sae) + ",\"offline\":true,\"strict_files\":true,\"inspect\":" + s_insp + "}");
    return 0;
  }

  if s_cmd == "build" {
    s_out_exe = s_out_flag;
    if str_len(s_out_exe) == 0 { s_out_exe = default_out_exe(in s_file); }
    s_out = emit_rs_self(in s_file, inout l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool);
    s_emit_rs = temp_dir() + "/stackc_build_" + str(pid()) + ".rs";
    write_file(s_emit_rs, s_out);
    if file_exists(s_out_exe) { remove_file(s_out_exe); }
    s_rc_out = exec_capture("rustc", "--edition\n2021\n-C\nopt-level=3\n-C\ntarget-cpu=native\n-C\nlto=thin\n-C\ncodegen-units=1\n-C\npanic=abort\n" + s_emit_rs + "\n-o\n" + s_out_exe);
    remove_file(s_emit_rs);
    if !file_exists(s_out_exe) || str_contains(s_rc_out, "error[") || str_contains(s_rc_out, "error:") {
      print("{\"ok\":false,\"code\":\"E_RUSTC\",\"msg\":" + str_quote(s_rc_out) + "}");
      return 1;
    }
    print("{\"ok\":true,\"built\":" + str_quote(s_out_exe) + ",\"files\":" + str(i_nfiles) + ",\"opt_folded\":" + str(int(l_sp[12])) + ",\"opt_fma\":" + str(int(l_sp[13])) + ",\"opt_strength\":" + str(int(l_sp[14])) + ",\"opt_dce\":" + str(int(l_sp[15])) + ",\"pruned_fns\":" + str(int(l_sp[16])) + "}");
    return 0;
  }

  if s_cmd == "run" {
    s_out = emit_rs_self(in s_file, inout l_sp, in l_ex, in l_st, in l_aux, in l_fn, in l_top, in s_pool);
    s_emit_rs = temp_dir() + "/stackc_run_" + str(pid()) + ".rs";
    s_out_exe = temp_dir() + "/stackc_run_" + str(pid()) + ".exe";
    write_file(s_emit_rs, s_out);
    s_rc_out = exec_capture("rustc", "--edition\n2021\n-O\n-C\ntarget-cpu=native\n" + s_emit_rs + "\n-o\n" + s_out_exe);
    remove_file(s_emit_rs);
    if !file_exists(s_out_exe) {
      print("rustc failed: " + s_rc_out);
      return 1;
    }
    i_rc = exec_cmd(s_out_exe, "");
    remove_file(s_out_exe);
    if b_profile {
      print("PROFILE " + build_summary_json_self(in l_sp));
    } else if s_diag_fmt == "jsonl" {
      print(build_summary_json_self(in l_sp));
    }
    return i_rc;
  }

  print("Unknown command: " + s_cmd);
  return 1;
}
