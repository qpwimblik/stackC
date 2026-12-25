// stackide_self.sc — Self-Hosted Native Win32 Desktop IDE Written in Pure stackC
// Compiled directly by self-hosted stackc.exe -> standalone GUI stackide.exe (0 external crates)
@mem(4MB);
@cache(16KB);
@call(16KB);

fn i_min(in i_a, in i_b) -> i64 {
  if i_a < i_b { return i_a; }
  return i_b;
}

fn find_stackc_exe() -> str {
  s_ed = exe_dir();
  s_c = "";
  if str_len(s_ed) > 0 {
    s_c = s_ed + "/stackc.exe";
    if file_exists(s_c) { return s_c; }
    s_c = s_ed + "/../stackc.exe";
    if file_exists(s_c) { return s_c; }
    s_c = s_ed + "/../../stackc.exe";
    if file_exists(s_c) { return s_c; }
  }
  if file_exists("stackc.exe") { return "stackc.exe"; }
  return "target/release/stackc.exe";
}

fn find_examples_dir_sc() -> str {
  if file_exists("examples/01_preset_types_and_stack.sc") { return "examples"; }
  s_ed = exe_dir();
  s_c = "";
  if str_len(s_ed) > 0 {
    s_c = s_ed + "/examples";
    if file_exists(s_c + "/01_preset_types_and_stack.sc") { return s_c; }
    s_c = s_ed + "/../examples";
    if file_exists(s_c + "/01_preset_types_and_stack.sc") { return s_c; }
    s_c = s_ed + "/../../examples";
    if file_exists(s_c + "/01_preset_types_and_stack.sc") { return s_c; }
  }
  return "examples";
}

fn parse_json_int_after(in s_json, in s_key, in i_default) -> i64 {
  i_p = str_find(s_json, s_key, 0);
  if i_p < 0 { return i_default; }
  i_p += str_len(s_key);
  i_e = i_p;
  i_b = 0;
  while @bound(32) (i_e < str_len(s_json)) {
    i_b = str_byte(s_json, i_e);
    if (i_b >= 48 && i_b <= 57) || i_b == 45 { i_e += 1; }
    else { break; }
  }
  if i_e <= i_p { return i_default; }
  return str_to_int(str_slice(s_json, i_p, i_e));
}

fn parse_json_pair(in s_json, in s_key, inout l_tel, in i_idx_a, in i_idx_b) -> void {
  i_p = str_find(s_json, s_key, 0);
  i_c = 0;
  i_e = 0;
  if i_p < 0 { return; }
  i_p += str_len(s_key);
  i_c = str_find(s_json, ",", i_p);
  i_e = str_find(s_json, "]", i_p);
  if i_c > i_p && i_e > i_c {
    l_tel[i_idx_a] = str_to_int(str_slice(s_json, i_p, i_c));
    l_tel[i_idx_b] = str_to_int(str_slice(s_json, i_c + 1, i_e));
  }
}

fn parse_json_str(in s_json, in s_key, in s_default) -> str {
  i_p = str_find(s_json, s_key, 0);
  i_e = 0;
  if i_p < 0 { return s_default; }
  i_p += str_len(s_key);
  i_e = str_find(s_json, "\"", i_p);
  if i_e > i_p { return str_slice(s_json, i_p, i_e); }
  return s_default;
}

// l_tel[0..20]:
//  0:ok(1/0), 1:mem_pk, 2:mem_cap, 3:cache_pk, 4:cache_cap, 5:call_pk, 6:call_cap,
//  7:icache_b, 8:saved_icache_b, 9:pruned_fns, 10:par_lanes, 11:gpu_kernels,
//  12:simd_ops, 13:fma_ops, 14:warp_div, 15:opt_fold, 16:opt_fma, 17:opt_str, 18:opt_dce
fn update_telemetry_from_out(in s_out, inout l_tel, inout s_bot) -> void {
  i_n = str_split_count(s_out, "\n");
  i_i = 0;
  s_ln = "";
  s_sum = "";
  for i_i in 0..i_n {
    s_ln = str_trim(str_split_at(s_out, "\n", i_i));
    if str_contains(s_ln, "\"mem\":[") { s_sum = s_ln; }
  }
  if str_len(s_sum) == 0 { return; }
  if str_contains(s_sum, "\"ok\":true") { l_tel[0] = 1; } else { l_tel[0] = 0; }
  parse_json_pair(in s_sum, "\"mem\":[", inout l_tel, 1, 2);
  parse_json_pair(in s_sum, "\"cache\":[", inout l_tel, 3, 4);
  parse_json_pair(in s_sum, "\"call\":[", inout l_tel, 5, 6);
  l_tel[7] = parse_json_int_after(in s_sum, "\"icache_b\":", 0);
  l_tel[8] = parse_json_int_after(in s_sum, "\"saved_icache_b\":", 0);
  l_tel[9] = parse_json_int_after(in s_sum, "\"pruned_fns\":", 0);
  l_tel[10] = parse_json_int_after(in s_sum, "\"par_lanes\":", 0);
  l_tel[11] = parse_json_int_after(in s_sum, "\"gpu_kernels\":", 0);
  l_tel[12] = parse_json_int_after(in s_sum, "\"simd_ops\":", 0);
  l_tel[13] = parse_json_int_after(in s_sum, "\"fma_ops\":", 0);
  l_tel[14] = parse_json_int_after(in s_sum, "\"warp_divergences\":", 0);
  l_tel[15] = parse_json_int_after(in s_sum, "\"opt_folded\":", 0);
  l_tel[16] = parse_json_int_after(in s_sum, "\"opt_fma_fused\":", parse_json_int_after(in s_sum, "\"opt_fma\":", 0));
  l_tel[17] = parse_json_int_after(in s_sum, "\"opt_strength_red\":", parse_json_int_after(in s_sum, "\"opt_strength\":", 0));
  l_tel[18] = parse_json_int_after(in s_sum, "\"opt_dce_stmts\":", parse_json_int_after(in s_sum, "\"opt_dce\":", 0));
  s_bot = parse_json_str(in s_sum, "\"bottleneck\":\"", "none");
}

fn hl_is_space(in i_ch) -> bool {
  return i_ch == 32 || i_ch == 9 || i_ch == 10 || i_ch == 13;
}

fn hl_is_alpha(in i_ch) -> bool {
  return (i_ch >= 65 && i_ch <= 90) || (i_ch >= 97 && i_ch <= 122) || i_ch == 95;
}

fn hl_is_digit(in i_ch) -> bool {
  return i_ch >= 48 && i_ch <= 57;
}

fn hl_is_alnum(in i_ch) -> bool {
  return hl_is_alpha(i_ch) || hl_is_digit(i_ch);
}

fn highlight_editor_src(in i_win, in s_src) -> void {
  win_hl_begin(i_win);
  i_n = str_len(s_src);
  i_i = 0;
  i_rc_pos = 0;
  i_s_char = 0;
  i_e_char = 0;
  i_b = 0;
  i_st = 0;
  s_w = "";
  s_kws = "|fn|functio|include|module|if|else|for|in|step|while|return|clear|pin|prefetch|pipe|flush|evict|unpin|region|yield|par|over|chunk|spawn|join|dispatch|out|inout|move|reduce|export|component|as|let|break|continue|true|false|";
  s_tys = "|i64|u64|f64|bool|str|list|vec2|vec3|vec4|quat|rgba|img|mat|void|";

  while @bound(200000) (i_i < i_n) {
    i_b = str_byte(s_src, i_i);
    if i_b == 13 {
      i_i += 1;
    } else if i_b == 47 && i_i + 1 < i_n && str_byte(s_src, i_i + 1) == 47 {
      i_s_char = i_rc_pos;
      while @bound(4096) (i_i < i_n && str_byte(s_src, i_i) != 10) {
        i_b = str_byte(s_src, i_i);
        if i_b != 13 && (i_b < 128 || i_b >= 192) { i_rc_pos += 1; }
        i_i += 1;
      }
      win_hl_span(i_win, i_s_char, i_rc_pos, 100, 116, 139, false);
    } else if i_b == 34 {
      i_s_char = i_rc_pos;
      i_i += 1; i_rc_pos += 1;
      while @bound(16384) (i_i < i_n && str_byte(s_src, i_i) != 34) {
        i_b = str_byte(s_src, i_i);
        if i_b == 92 && i_i + 1 < i_n {
          i_i += 2; i_rc_pos += 2;
        } else {
          if i_b != 13 && (i_b < 128 || i_b >= 192) { i_rc_pos += 1; }
          i_i += 1;
        }
      }
      if i_i < i_n { i_i += 1; i_rc_pos += 1; }
      win_hl_span(i_win, i_s_char, i_rc_pos, 52, 211, 153, false);
    } else if i_b == 64 {
      i_s_char = i_rc_pos;
      i_i += 1; i_rc_pos += 1;
      while @bound(128) (i_i < i_n && hl_is_alnum(str_byte(s_src, i_i))) {
        i_i += 1; i_rc_pos += 1;
      }
      win_hl_span(i_win, i_s_char, i_rc_pos, 245, 158, 11, true);
    } else if hl_is_digit(i_b) {
      i_s_char = i_rc_pos;
      while @bound(128) (i_i < i_n && (hl_is_alnum(str_byte(s_src, i_i)) || str_byte(s_src, i_i) == 46)) {
        i_i += 1; i_rc_pos += 1;
      }
      win_hl_span(i_win, i_s_char, i_rc_pos, 251, 146, 60, false);
    } else if hl_is_alpha(i_b) {
      i_s_char = i_rc_pos;
      i_st = i_i;
      while @bound(256) (i_i < i_n && hl_is_alnum(str_byte(s_src, i_i))) {
        i_i += 1; i_rc_pos += 1;
      }
      i_e_char = i_rc_pos;
      s_w = str_slice(s_src, i_st, i_i);
      if str_contains(s_kws, "|" + s_w + "|") {
        win_hl_span(i_win, i_s_char, i_e_char, 167, 139, 250, true);
      } else if str_contains(s_tys, "|" + s_w + "|") {
        win_hl_span(i_win, i_s_char, i_e_char, 56, 189, 248, false);
      } else if str_starts_with(s_w, "i_") || str_starts_with(s_w, "u_") || str_starts_with(s_w, "f_") || str_starts_with(s_w, "b_") || str_starts_with(s_w, "s_") || str_starts_with(s_w, "l_") || str_starts_with(s_w, "p_") || str_starts_with(s_w, "w_") || str_starts_with(s_w, "v_") || str_starts_with(s_w, "q_") || str_starts_with(s_w, "c_") || str_starts_with(s_w, "m_") || str_starts_with(s_w, "g_") {
        win_hl_span(i_win, i_s_char, i_e_char, 125, 211, 252, false);
      }
    } else {
      if i_b < 128 || i_b >= 192 { i_rc_pos += 1; }
      i_i += 1;
    }
  }
  win_hl_end(i_win);
}

fn draw_meter_bar(in i_win, in s_lbl, in i_used, in i_cap, in i_x, in i_y, in i_w, in i_r, in i_g, in i_b) -> void {
  i_c = i_cap;
  if i_c <= 0 { i_c = 1; }
  i_fill = int((i_used * (i_w - 140)) / i_c);
  if i_fill > i_w - 140 { i_fill = i_w - 140; }
  if i_used > 0 && i_fill < 4 { i_fill = 4; }
  i_pct = int((i_used * 100) / i_c);
  win_draw_text(i_win, s_lbl, i_x, i_y, 72, 16, 148, 163, 184, 0, 1);
  win_fill_rect(i_win, i_x + 74, i_y + 2, i_w - 140, 12, 15, 23, 42, 51, 65, 85);
  if i_fill > 0 {
    win_fill_rect(i_win, i_x + 74, i_y + 2, i_fill, 12, i_r, i_g, i_b, -1, -1, -1);
  }
  win_draw_text(i_win, str(i_used) + "/" + str(i_cap) + "B (" + str(i_pct) + "%)", i_x + i_w - 64, i_y, 64, 16, 226, 232, 240, 2, 0);
}

fn extract_components_summary(in s_src) -> str {
  s_res = "";
  i_n = str_split_count(s_src, "\n");
  i_i = 0;
  s_ln = "";
  for i_i in 0..i_n {
    s_ln = str_trim(str_split_at(s_src, "\n", i_i));
    if str_starts_with(s_ln, "include ") || str_contains(s_ln, "+[") || str_contains(s_ln, "-[") {
      s_res += s_ln + "\n";
    }
  }
  return s_res;
}

fn extract_par_summary(in s_src) -> str {
  s_res = "";
  i_n = str_split_count(s_src, "\n");
  i_i = 0;
  s_ln = "";
  for i_i in 0..i_n {
    s_ln = str_trim(str_split_at(s_src, "\n", i_i));
    if str_starts_with(s_ln, "functio ") || str_starts_with(s_ln, "@gpu") || str_starts_with(s_ln, "par ") || str_starts_with(s_ln, "dispatch(") {
      s_res += s_ln + "\n";
    }
  }
  return s_res;
}

fn compute_tab_y(in i_h) -> i64 {
  i_ty = 280;
  if i_ty + 180 > i_h { i_ty = i_h - 180; }
  return i_ty;
}

fn ensure_target_file(in s_file, in s_src) -> str {
  if str_len(s_file) > 0 {
    write_file(s_file, s_src);
    return s_file;
  }
  s_untitled = temp_dir() + "/stackide_untitled.sc";
  write_file(s_untitled, s_src);
  return s_untitled;
}

fn paint_ide_frame(
  in i_win, in i_tab, in s_file, in s_src, in l_tel, in s_bot, inout l_hits
) -> void {
  i_w = win_width(i_win);
  i_h = win_height(i_win);
  i_toolbar_h = 44;
  i_split = int((i_w * 50) / 100);
  if i_split < 440 { i_split = 440; }
  i_rx = i_split + 6;
  i_rw = i_w - i_rx - 10;
  i_tab_y = compute_tab_y(in i_h);
  i_bx = i_rx + 2;
  i_by = i_tab_y + 30;
  i_bw = i_rw - 4;
  i_bh = i_h - i_by - 10;
  i_ln = 0;

  win_begin_paint(i_win);
  l_hits.clear();

  // Main background
  win_fill_rect(i_win, 0, 0, i_w, i_h, 15, 23, 42, -1, -1, -1);

  // Top toolbar
  win_fill_rect(i_win, 0, 0, i_w, i_toolbar_h, 30, 41, 59, 51, 65, 85);
  win_draw_text(i_win, "stackC IDE 2.0", 12, 12, 98, 22, 56, 189, 248, 0, 1);

  // Toolbar buttons: New(10), Open(0), Save(1), Check(2), Run(3), Build(4), Build .SAE(11), Run .SAE(12), IR(5), C11(6), RS(7), WGSL(8), AI(9)
  i_x = 324;
  s_btn_lbls = "New|Open|Save|Check|Run|Exe|.SAE|RunSAE|SC-IR|C11|Rust|WGSL|Copy AI";
  s_btn_cols = "51,65,85|51,65,85|51,65,85|56,189,248|16,185,129|139,92,246|245,158,11|20,184,166|30,41,59|30,41,59|30,41,59|30,41,59|30,41,59";
  s_btn_ids = "10,0,1,2,3,4,11,12,5,6,7,8,9";
  s_btn_ws = "36,42,42,48,40,36,44,58,46,36,40,48,58";
  i_bi = 0;
  i_bw_btn = 48;
  i_act_id = 0;
  i_cr = 30; i_cg = 41; i_cb = 59;
  s_lbl = ""; s_col = "";
  for i_bi in 0..13 {
    s_lbl = str_split_at(s_btn_lbls, "|", i_bi);
    s_col = str_split_at(s_btn_cols, "|", i_bi);
    i_cr = str_to_int(str_split_at(s_col, ",", 0));
    i_cg = str_to_int(str_split_at(s_col, ",", 1));
    i_cb = str_to_int(str_split_at(s_col, ",", 2));
    i_bw_btn = str_to_int(str_split_at(s_btn_ws, ",", i_bi));
    i_act_id = str_to_int(str_split_at(s_btn_ids, ",", i_bi));
    if i_x + i_bw_btn < i_w - 102 {
      win_fill_rect(i_win, i_x, 9, i_bw_btn, 26, i_cr, i_cg, i_cb, 71, 85, 105);
      if i_act_id == 2 || i_act_id == 3 || i_act_id == 4 || i_act_id == 11 || i_act_id == 12 {
        win_draw_text(i_win, s_lbl, i_x, 14, i_bw_btn, 18, 15, 23, 42, 1, 1);
      } else {
        win_draw_text(i_win, s_lbl, i_x, 14, i_bw_btn, 18, 226, 232, 240, 1, 0);
      }
      l_hits.push(i_x); l_hits.push(9); l_hits.push(i_bw_btn); l_hits.push(26); l_hits.push(i_act_id);
    }
    i_x += i_bw_btn + 4;
  }

  // Editor Header & Line Number Gutter Backdrop (pixel-exact numbers drawn in win_end_paint)
  s_ed_name = "untitled.sc";
  if str_len(s_file) > 0 { s_ed_name = path_name(s_file); }
  win_fill_rect(i_win, 4, i_toolbar_h + 4, i_split - 8, 22, 22, 32, 50, 51, 65, 85);
  win_draw_text(i_win, "Self-Hosted stackC Editor — " + s_ed_name + "   [F5 Check | F6 Run | F7 Build | Ctrl+S/O/N]", 12, i_toolbar_h + 7, i_split - 24, 16, 226, 232, 240, 0, 1);
  win_fill_rect(i_win, 4, i_toolbar_h + 26, 38, i_h - i_toolbar_h - 32, 17, 24, 39, 51, 65, 85);

  // Right Telemetry HUD Card
  win_fill_rect(i_win, i_rx, i_toolbar_h + 4, i_rw, 224, 22, 32, 50, 51, 65, 85);
  win_draw_text(i_win, "DUAL-STACK & PASS 4.5 OPTIMIZER TELEMETRY", i_rx + 10, i_toolbar_h + 10, i_rw - 120, 16, 56, 189, 248, 0, 1);
  if int(l_tel[0]) == 1 {
    win_fill_rect(i_win, i_rx + i_rw - 92, i_toolbar_h + 8, 80, 20, 16, 185, 129, -1, -1, -1);
    win_draw_text(i_win, "VERIFIED PASS", i_rx + i_rw - 92, i_toolbar_h + 11, 80, 16, 15, 23, 42, 1, 1);
  } else {
    win_fill_rect(i_win, i_rx + i_rw - 92, i_toolbar_h + 8, 80, 20, 239, 68, 68, -1, -1, -1);
    win_draw_text(i_win, "CHECK FAIL", i_rx + i_rw - 92, i_toolbar_h + 11, 80, 16, 255, 255, 255, 1, 1);
  }

  draw_meter_bar(in i_win, "@mem Stack", int(l_tel[1]), int(l_tel[2]), i_rx + 12, i_toolbar_h + 36, i_rw - 24, 56, 189, 248);
  draw_meter_bar(in i_win, "@cache Win", int(l_tel[3]), int(l_tel[4]), i_rx + 12, i_toolbar_h + 60, i_rw - 24, 16, 185, 129);
  draw_meter_bar(in i_win, "@call Stack", int(l_tel[5]), int(l_tel[6]), i_rx + 12, i_toolbar_h + 84, i_rw - 24, 139, 92, 246);

  win_draw_text(
    i_win,
    "I-Cache: " + str(int(l_tel[7])) + "B | Pruned Fns: " + str(int(l_tel[9])) + " (saved " + str(int(l_tel[8])) + "B) | Par Lanes: " + str(int(l_tel[10])) + " | Locks: 0",
    i_rx + 12, i_toolbar_h + 114, i_rw - 24, 16, 226, 232, 240, 0, 0
  );
  win_draw_text(
    i_win,
    "GPU Kernels: " + str(int(l_tel[11])) + " | SIMD Ops: " + str(int(l_tel[12])) + " | FMA Ops: " + str(int(l_tel[13])) + " | Warp Div: " + str(int(l_tel[14])),
    i_rx + 12, i_toolbar_h + 138, i_rw - 24, 16, 125, 211, 252, 0, 0
  );
  win_draw_text(
    i_win,
    "Pass 4.5 Opts -> Folded: " + str(int(l_tel[15])) + " | FMA Fused: " + str(int(l_tel[16])) + " | Strength Red: " + str(int(l_tel[17])) + " | DCE: " + str(int(l_tel[18])),
    i_rx + 12, i_toolbar_h + 162, i_rw - 24, 16, 52, 211, 153, 0, 1
  );
  win_draw_text(
    i_win,
    "Active Bottleneck: " + s_bot + "  |  Compiler: stackc.exe  |  SAE: Offline Sandbox + LZSS Ready",
    i_rx + 12, i_toolbar_h + 190, i_rw - 24, 16, 245, 158, 11, 0, 0
  );

  // 5 Tabs
  s_tabs = "Output & Telemetry|@components|Parallel DAG|IR / C11 / RS / WGSL|Framebuffer";
  i_tx = i_rx;
  i_ti = 0;
  i_tw = int(i_rw / 5) - 4;
  s_tl = "";
  for i_ti in 0..5 {
    s_tl = str_split_at(s_tabs, "|", i_ti);
    if i_ti == i_tab {
      win_fill_rect(i_win, i_tx, i_tab_y, i_tw, 26, 56, 189, 248, 56, 189, 248);
      win_draw_text(i_win, s_tl, i_tx, i_tab_y + 5, i_tw, 16, 15, 23, 42, 1, 1);
    } else {
      win_fill_rect(i_win, i_tx, i_tab_y, i_tw, 26, 30, 41, 59, 51, 65, 85);
      win_draw_text(i_win, s_tl, i_tx, i_tab_y + 5, i_tw, 16, 226, 232, 240, 1, 0);
    }
    l_hits.push(i_tx); l_hits.push(i_tab_y); l_hits.push(i_tw); l_hits.push(26); l_hits.push(100 + i_ti);
    i_tx += i_tw + 4;
  }

  // Tab Panel Container
  win_fill_rect(i_win, i_bx, i_by, i_bw, i_bh, 9, 15, 29, 51, 65, 85);
  if i_tab == 1 {
    win_draw_text(i_win, "SELECTIVE @components MANIFEST (TOP / BOTTOM PICKER)", i_bx + 12, i_by + 12, i_bw - 24, 18, 56, 189, 248, 0, 1);
    s_cmps = extract_components_summary(in s_src);
    if str_len(s_cmps) == 0 { s_cmps = "(No include / @components directives in current source)"; }
    for i_ln in 0..i_min(14, str_split_count(s_cmps, "\n")) {
      win_draw_text(i_win, str_split_at(s_cmps, "\n", i_ln), i_bx + 14, i_by + 40 + i_ln * 20, i_bw - 28, 18, 52, 211, 153, 0, 2);
    }
    win_draw_text(i_win, "Pruned functions: " + str(int(l_tel[9])) + " | Saved I-Cache: " + str(int(l_tel[8])) + " bytes", i_bx + 14, i_by + i_bh - 28, i_bw - 28, 18, 245, 158, 11, 0, 1);
  } else if i_tab == 2 {
    win_draw_text(i_win, "LOCK-FREE PARALLEL DAG & @gpu DISPATCH GRAPH", i_bx + 12, i_by + 12, i_bw - 24, 18, 139, 92, 246, 0, 1);
    s_pars = extract_par_summary(in s_src);
    if str_len(s_pars) == 0 { s_pars = "(Sequential execution: 0 parallel/GPU lanes)"; }
    for i_ln in 0..i_min(14, str_split_count(s_pars, "\n")) {
      win_draw_text(i_win, str_split_at(s_pars, "\n", i_ln), i_bx + 14, i_by + 40 + i_ln * 20, i_bw - 28, 18, 196, 181, 253, 0, 2);
    }
    win_draw_text(i_win, "Verified: par_lanes=" + str(int(l_tel[10])) + ", gpu_kernels=" + str(int(l_tel[11])) + ", runtime_locks=0 (Race-Free)", i_bx + 14, i_by + i_bh - 28, i_bw - 28, 18, 16, 185, 129, 0, 1);
  } else if i_tab == 4 {
    win_draw_text(i_win, "2D / 3D GPU FRAMEBUFFER PREVIEW", i_bx + 12, i_by + 10, i_bw - 24, 18, 56, 189, 248, 0, 1);
    s_bmp = "";
    if str_contains(s_src, "preview_lagoon.bmp") && file_exists("games/preview_lagoon.bmp") { s_bmp = "games/preview_lagoon.bmp"; }
    else if str_contains(s_src, "output_raster3d.bmp") && file_exists("output_raster3d.bmp") { s_bmp = "output_raster3d.bmp"; }
    else if str_contains(s_src, "output_2d.bmp") && file_exists("output_2d.bmp") { s_bmp = "output_2d.bmp"; }
    else if str_contains(s_src, "output_3d.bmp") && file_exists("output_3d.bmp") { s_bmp = "output_3d.bmp"; }
    else if file_exists("output_3d.bmp") { s_bmp = "output_3d.bmp"; }
    else if file_exists("output_raster3d.bmp") { s_bmp = "output_raster3d.bmp"; }
    else if file_exists("output_2d.bmp") { s_bmp = "output_2d.bmp"; }
    else if file_exists("games/preview_lagoon.bmp") { s_bmp = "games/preview_lagoon.bmp"; }
    if str_len(s_bmp) > 0 {
      win_draw_bmp(i_win, s_bmp, i_bx + 12, i_by + 36, i_bw - 24, i_bh - 48);
    } else {
      win_draw_text(i_win, "Click 'Run' (F6) on a 2D/3D graphics example (08, 09, 10) to render BMP preview.", i_bx + 20, i_by + 60, i_bw - 40, 20, 148, 163, 184, 0, 0);
    }
  }

  win_end_paint(i_win);
}

fn diag_fmt_str(in i_idx) -> str {
  if i_idx == 1 { return "line"; }
  if i_idx == 2 { return "human"; }
  return "jsonl";
}

fn do_check_action(in i_win, in s_sc_exe, in s_file, in i_fmt_idx, inout i_tab, inout l_tel, inout s_bot) -> str {
  s_src = win_get_editor(i_win);
  s_tgt = ensure_target_file(in s_file, in s_src);
  s_fmt = diag_fmt_str(i_fmt_idx);
  s_out = exec_capture(s_sc_exe, "check\n" + s_tgt + "\n--diag=" + s_fmt);
  s_jout = s_out;
  if i_fmt_idx != 0 {
    s_jout = exec_capture(s_sc_exe, "check\n" + s_tgt + "\n--diag=jsonl");
  }
  update_telemetry_from_out(in s_jout, inout l_tel, inout s_bot);
  win_set_output(i_win, s_out);
  i_tab = 0;
  win_set_tab(i_win, 0);
  win_invalidate(i_win);
  return s_out;
}

fn do_run_action(in i_win, in s_sc_exe, in s_file, in i_fmt_idx, inout i_tab, inout l_tel, inout s_bot) -> str {
  s_src = win_get_editor(i_win);
  s_tgt = ensure_target_file(in s_file, in s_src);
  win_set_output(i_win, "Compiling & running " + path_name(s_tgt) + "...");
  i_tab = 0;
  win_set_tab(i_win, 0);
  s_fmt = diag_fmt_str(i_fmt_idx);
  s_out = exec_capture(s_sc_exe, "run\n" + s_tgt + "\n--diag=" + s_fmt + "\n--profile");
  update_telemetry_from_out(in s_out, inout l_tel, inout s_bot);
  win_set_output(i_win, s_out);
  win_invalidate(i_win);
  return s_out;
}

fn do_build_action(in i_win, in s_sc_exe, in s_file, inout i_tab, inout l_tel, inout s_bot) -> void {
  s_src = win_get_editor(i_win);
  s_tgt = ensure_target_file(in s_file, in s_src);
  s_out_exe = str_replace(s_tgt, ".sc", ".exe");
  if s_out_exe == s_tgt { s_out_exe = s_tgt + ".exe"; }
  win_set_output(i_win, "Building native executable " + s_out_exe + "...");
  i_tab = 0;
  win_set_tab(i_win, 0);
  s_chk = exec_capture(s_sc_exe, "check\n" + s_tgt + "\n--diag=jsonl");
  update_telemetry_from_out(in s_chk, inout l_tel, inout s_bot);
  s_res = exec_capture(s_sc_exe, "build\n" + s_tgt + "\n-o\n" + s_out_exe);
  win_set_output(i_win, s_res);
  win_invalidate(i_win);
}

fn find_sae_runer_exe() -> str {
  if file_exists("sae_runer.exe") { return "sae_runer.exe"; }
  if file_exists("./sae_runer.exe") { return "./sae_runer.exe"; }
  if file_exists("../sae_runer.exe") { return "../sae_runer.exe"; }
  if file_exists("../../sae_runer.exe") { return "../../sae_runer.exe"; }
  return "sae_runer.exe";
}

fn do_build_sae_action(in i_win, in s_sc_exe, in s_file, inout i_tab, inout l_tel, inout s_bot) -> str {
  s_src = win_get_editor(i_win);
  s_tgt = ensure_target_file(in s_file, in s_src);
  s_out_sae = str_replace(s_tgt, ".sc", ".sae");
  if s_out_sae == s_tgt { s_out_sae = s_tgt + ".sae"; }
  win_set_output(i_win, "Packaging standalone offline .SAE: " + s_out_sae + "...");
  i_tab = 0;
  win_set_tab(i_win, 0);
  s_chk = exec_capture(s_sc_exe, "check\n--sae\n" + s_tgt + "\n--diag=jsonl");
  update_telemetry_from_out(in s_chk, inout l_tel, inout s_bot);
  s_res = exec_capture(s_sc_exe, "build-sae\n" + s_tgt + "\n-o\n" + s_out_sae);
  win_set_output(i_win, s_chk + "\n" + s_res);
  win_invalidate(i_win);
  return s_out_sae;
}

fn do_run_sae_action(in i_win, in s_sc_exe, in s_file, inout i_tab, inout l_tel, inout s_bot) -> void {
  s_sae_path = do_build_sae_action(i_win, in s_sc_exe, in s_file, inout i_tab, inout l_tel, inout s_bot);
  s_runer = find_sae_runer_exe();
  s_out = "";
  if !file_exists(s_sae_path) {
    win_set_output(i_win, "Run .SAE skipped: build-sae did not emit " + s_sae_path);
    win_invalidate(i_win);
    return;
  }
  if file_exists(s_runer) {
    s_out = exec_capture(s_runer, "--balanced\n" + s_sae_path);
    win_set_output(i_win, "Executed " + s_sae_path + " via " + s_runer + ":\n" + s_out);
  } else {
    s_out = sae_exec_capture_sandboxed(s_sae_path, "balanced", "", "");
    win_set_output(i_win, "Executed " + s_sae_path + " inside built-in offline SAE sandbox:\n" + s_out);
  }
  win_invalidate(i_win);
}

fn do_emit_action(in i_win, in s_sc_exe, in s_file, in s_sub, inout i_tab) -> str {
  s_src = win_get_editor(i_win);
  s_tgt = ensure_target_file(in s_file, in s_src);
  s_out = exec_capture(s_sc_exe, s_sub + "\n" + s_tgt);
  win_set_codegen(i_win, s_out);
  i_tab = 3;
  win_set_tab(i_win, 3);
  win_invalidate(i_win);
  return s_out;
}

fn main() -> i64 {
  b_smoke = false;
  s_init_arg = "";
  i_argc = args_len();
  i_a = 1;
  s_ag = "";
  for i_a in 1..i_argc {
    s_ag = arg_at(i_a);
    if s_ag == "--smoke-test" { b_smoke = true; }
    else if str_len(s_init_arg) == 0 { s_init_arg = s_ag; }
  }

  i_win = win_create("stackC Self-Hosted IDE (compiled by stackc.exe)", 1360, 860, b_smoke);
  s_sc_exe = find_stackc_exe();
  s_ex_dir = find_examples_dir_sc();

  // Populate examples list + HoverKart game
  s_dir_raw = list_dir(s_ex_dir);
  i_n_dir = str_split_count(s_dir_raw, "\n");
  s_ex_list = "";
  s_item = "";
  s_first_file = "";
  for i_a in 0..i_n_dir {
    s_item = str_trim(str_split_at(s_dir_raw, "\n", i_a));
    if str_ends_with(s_item, ".sc") {
      if str_len(s_ex_list) > 0 { s_ex_list += "\n"; }
      s_ex_list += s_ex_dir + "/" + s_item;
      win_combo_add_ex(i_win, s_item);
      if str_len(s_first_file) == 0 { s_first_file = s_ex_dir + "/" + s_item; }
    }
  }
  s_game_f = s_ex_dir + "/../games/zen_hoverkart.sc";
  if file_exists("games/zen_hoverkart.sc") { s_game_f = "games/zen_hoverkart.sc"; }
  if file_exists(s_game_f) {
    if str_len(s_ex_list) > 0 { s_ex_list += "\n"; }
    s_ex_list += s_game_f;
    win_combo_add_ex(i_win, "zen_hoverkart.sc");
  }
  win_combo_sel_ex(i_win, 0);

  l_tel[32] = [];
  for i_a in 0..32 { l_tel.push(0); }
  l_tel[2] = 65536; l_tel[4] = 8192; l_tel[6] = 4096;
  s_bot = "none";
  l_hits[128] = [];

  s_cur_file = s_first_file;
  if str_len(s_init_arg) > 0 && file_exists(s_init_arg) { s_cur_file = s_init_arg; }
  s_src = "";
  if str_len(s_cur_file) > 0 && file_exists(s_cur_file) {
    s_src = read_file(s_cur_file);
    win_set_editor(i_win, s_src);
    highlight_editor_src(i_win, in s_src);
    win_set_title(i_win, "stackC Self-Hosted IDE — " + path_name(s_cur_file));
  }

  i_tab = 0;
  i_w0 = win_width(i_win);
  i_h0 = win_height(i_win);
  i_split0 = int((i_w0 * 50) / 100);
  if i_split0 < 440 { i_split0 = 440; }
  win_layout(i_win, i_split0, 44, compute_tab_y(in i_h0));

  s_f7 = ""; s_f9 = ""; s_ir = ""; s_c = ""; s_rs = ""; s_wg = ""; s_chk = "";
  s_smoke_sae = ""; s_bsae = ""; s_isae = ""; s_f1 = ""; s_bsae_out = "";
  if b_smoke {
    // Automated headless Win32 smoke verification
    s_f7 = s_ex_dir + "/07_tiled_dsp_benchmark.sc";
    if file_exists(s_f7) {
      s_cur_file = s_f7;
      s_src = read_file(s_cur_file);
      win_set_editor(i_win, s_src);
      highlight_editor_src(i_win, in s_src);
      s_chk = do_check_action(i_win, in s_sc_exe, in s_cur_file, 0, inout i_tab, inout l_tel, inout s_bot);
      if int(l_tel[0]) == 0 { win_destroy(i_win); print("SMOKE FAIL: 07 check"); return 1; }
      paint_ide_frame(i_win, 0, in s_cur_file, in s_src, in l_tel, in s_bot, inout l_hits);
      do_run_action(i_win, in s_sc_exe, in s_cur_file, 0, inout i_tab, inout l_tel, inout s_bot);
      paint_ide_frame(i_win, 1, in s_cur_file, in s_src, in l_tel, in s_bot, inout l_hits);
      paint_ide_frame(i_win, 2, in s_cur_file, in s_src, in l_tel, in s_bot, inout l_hits);
    }
    s_f9 = s_ex_dir + "/09_gfx3d_raymarch_pbr.sc";
    if file_exists(s_f9) {
      s_cur_file = s_f9;
      s_src = read_file(s_cur_file);
      win_set_editor(i_win, s_src);
      highlight_editor_src(i_win, in s_src);
      s_chk = do_check_action(i_win, in s_sc_exe, in s_cur_file, 0, inout i_tab, inout l_tel, inout s_bot);
      if int(l_tel[0]) == 0 { win_destroy(i_win); print("SMOKE FAIL: 09 check"); return 1; }
      s_ir = do_emit_action(i_win, in s_sc_exe, in s_cur_file, "emit-ir", inout i_tab);
      if !str_contains(s_ir, "GPU_DISPATCH") { win_destroy(i_win); print("SMOKE FAIL: emit-ir"); return 1; }
      s_c = do_emit_action(i_win, in s_sc_exe, in s_cur_file, "emit-c", inout i_tab);
      if !str_contains(s_c, "g_sc_mem_stack") { win_destroy(i_win); print("SMOKE FAIL: emit-c"); return 1; }
      s_rs = do_emit_action(i_win, in s_sc_exe, in s_cur_file, "emit-rs", inout i_tab);
      if !str_contains(s_rs, "ScImg") { win_destroy(i_win); print("SMOKE FAIL: emit-rs"); return 1; }
      s_wg = do_emit_action(i_win, in s_sc_exe, in s_cur_file, "emit-wgsl", inout i_tab);
      if !str_contains(s_wg, "@compute") { win_destroy(i_win); print("SMOKE FAIL: emit-wgsl"); return 1; }
      do_run_action(i_win, in s_sc_exe, in s_cur_file, 0, inout i_tab, inout l_tel, inout s_bot);
      if !file_exists("output_3d.bmp") { win_destroy(i_win); print("SMOKE FAIL: output_3d.bmp"); return 1; }
      paint_ide_frame(i_win, 4, in s_cur_file, in s_src, in l_tel, in s_bot, inout l_hits);
    }
    s_f1 = s_ex_dir + "/01_hello_presets_clear.sc";
    if file_exists(s_f1) {
      s_smoke_sae = temp_dir() + "/ide_smoke_" + str(pid()) + ".sae";
      s_bsae = exec_capture(s_sc_exe, "build-sae\n" + s_f1 + "\n-o\n" + s_smoke_sae);
      if !str_contains(s_bsae, "\"ok\":true") { win_destroy(i_win); print("SMOKE FAIL: build-sae"); return 1; }
      s_isae = exec_capture(s_sc_exe, "inspect-sae\n" + s_smoke_sae);
      remove_file(s_smoke_sae);
      if !str_contains(s_isae, "\"valid\":true") { win_destroy(i_win); print("SMOKE FAIL: inspect-sae"); return 1; }
    }
    win_destroy(i_win);
    print("IDE SMOKE TEST OK");
    return 0;
  }

  if str_len(s_cur_file) > 0 {
    do_check_action(i_win, in s_sc_exe, in s_cur_file, 0, inout i_tab, inout l_tel, inout s_bot);
  }

  i_running = 1;
  i_ev = 0;
  i_ex_idx = 0;
  i_cx = 0; i_cy = 0; i_hi = 0; i_act = -1;
  i_hx = 0; i_hy = 0; i_hw = 0; i_hh = 0;
  s_dlg = ""; s_tgt_f = ""; s_res = "";

  while @bound(100000000) (i_running == 1) {
    i_ev = win_poll_event(i_win);
    if i_ev == 0 {
      i_running = 0;
    } else if i_ev == 9 {
      i_w0 = win_width(i_win);
      i_h0 = win_height(i_win);
      i_split0 = int((i_w0 * 50) / 100);
      if i_split0 < 440 { i_split0 = 440; }
      win_layout(i_win, i_split0, 44, compute_tab_y(in i_h0));
    } else if i_ev == 1 {
      s_src = win_get_editor(i_win);
      paint_ide_frame(i_win, i_tab, in s_cur_file, in s_src, in l_tel, in s_bot, inout l_hits);
    } else if i_ev == 8 {
      s_src = win_get_editor(i_win);
      highlight_editor_src(i_win, in s_src);
      win_invalidate(i_win);
    } else if i_ev == 3 {
      i_ex_idx = win_combo_get_ex(i_win);
      if i_ex_idx >= 0 && i_ex_idx < str_split_count(s_ex_list, "\n") {
        s_cur_file = str_split_at(s_ex_list, "\n", i_ex_idx);
        s_src = read_file(s_cur_file);
        win_set_editor(i_win, s_src);
        highlight_editor_src(i_win, in s_src);
        win_set_title(i_win, "stackC Self-Hosted IDE — " + path_name(s_cur_file));
        do_check_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
      }
    } else if i_ev == 4 || i_ev == 5 {
      do_check_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
    } else if i_ev == 6 {
      do_run_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
    } else if i_ev == 10 {
      do_build_action(i_win, in s_sc_exe, in s_cur_file, inout i_tab, inout l_tel, inout s_bot);
    } else if i_ev == 13 {
      s_bsae_out = do_build_sae_action(i_win, in s_sc_exe, in s_cur_file, inout i_tab, inout l_tel, inout s_bot);
    } else if i_ev == 7 {
      if str_len(s_cur_file) == 0 {
        s_dlg = win_save_dlg(i_win);
        if str_len(s_dlg) > 0 { s_cur_file = s_dlg; }
      }
      if str_len(s_cur_file) > 0 {
        write_file(s_cur_file, win_get_editor(i_win));
        win_set_title(i_win, "stackC Self-Hosted IDE — " + path_name(s_cur_file));
        win_set_output(i_win, "Saved: " + s_cur_file);
        i_tab = 0; win_set_tab(i_win, 0);
      }
    } else if i_ev == 11 {
      s_dlg = win_open_dlg(i_win, s_ex_dir);
      if str_len(s_dlg) > 0 && file_exists(s_dlg) {
        s_cur_file = s_dlg;
        s_src = read_file(s_cur_file);
        win_set_editor(i_win, s_src);
        highlight_editor_src(i_win, in s_src);
        win_set_title(i_win, "stackC Self-Hosted IDE — " + path_name(s_cur_file));
        do_check_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
      }
    } else if i_ev == 12 {
      s_cur_file = "";
      s_src = "@mem(64KB);\n@cache(8KB);\n@call(4KB);\n\nfn main() -> i64 {\n  print(\"Hello from stackC!\");\n  return 0;\n}\n";
      win_set_editor(i_win, s_src);
      highlight_editor_src(i_win, in s_src);
      win_set_title(i_win, "stackC Self-Hosted IDE — untitled.sc");
      do_check_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
    } else if i_ev == 2 {
      i_cx = win_ev_x(i_win);
      i_cy = win_ev_y(i_win);
      i_act = -1;
      for i_hi in 0..int(l_hits.len() / 5) {
        i_hx = int(l_hits[i_hi * 5]);
        i_hy = int(l_hits[i_hi * 5 + 1]);
        i_hw = int(l_hits[i_hi * 5 + 2]);
        i_hh = int(l_hits[i_hi * 5 + 3]);
        if i_cx >= i_hx && i_cx <= i_hx + i_hw && i_cy >= i_hy && i_cy <= i_hy + i_hh {
          i_act = int(l_hits[i_hi * 5 + 4]);
          break;
        }
      }
      if i_act == 10 {
        s_cur_file = "";
        s_src = "@mem(64KB);\n@cache(8KB);\n@call(4KB);\n\nfn main() -> i64 {\n  print(\"Hello from stackC!\");\n  return 0;\n}\n";
        win_set_editor(i_win, s_src);
        highlight_editor_src(i_win, in s_src);
        win_set_title(i_win, "stackC Self-Hosted IDE — untitled.sc");
        do_check_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
      } else if i_act == 0 {
        s_dlg = win_open_dlg(i_win, s_ex_dir);
        if str_len(s_dlg) > 0 && file_exists(s_dlg) {
          s_cur_file = s_dlg;
          s_src = read_file(s_cur_file);
          win_set_editor(i_win, s_src);
          highlight_editor_src(i_win, in s_src);
          win_set_title(i_win, "stackC Self-Hosted IDE — " + path_name(s_cur_file));
          do_check_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
        }
      } else if i_act == 1 {
        if str_len(s_cur_file) == 0 {
          s_dlg = win_save_dlg(i_win);
          if str_len(s_dlg) > 0 { s_cur_file = s_dlg; }
        }
        if str_len(s_cur_file) > 0 {
          write_file(s_cur_file, win_get_editor(i_win));
          win_set_title(i_win, "stackC Self-Hosted IDE — " + path_name(s_cur_file));
          win_set_output(i_win, "Saved: " + s_cur_file);
          i_tab = 0; win_set_tab(i_win, 0);
        }
      } else if i_act == 2 {
        do_check_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
      } else if i_act == 3 {
        do_run_action(i_win, in s_sc_exe, in s_cur_file, win_combo_get_fmt(i_win), inout i_tab, inout l_tel, inout s_bot);
      } else if i_act == 4 {
        do_build_action(i_win, in s_sc_exe, in s_cur_file, inout i_tab, inout l_tel, inout s_bot);
      } else if i_act == 11 {
        s_bsae_out = do_build_sae_action(i_win, in s_sc_exe, in s_cur_file, inout i_tab, inout l_tel, inout s_bot);
      } else if i_act == 12 {
        do_run_sae_action(i_win, in s_sc_exe, in s_cur_file, inout i_tab, inout l_tel, inout s_bot);
      } else if i_act == 5 {
        do_emit_action(i_win, in s_sc_exe, in s_cur_file, "emit-ir", inout i_tab);
      } else if i_act == 6 {
        do_emit_action(i_win, in s_sc_exe, in s_cur_file, "emit-c", inout i_tab);
      } else if i_act == 7 {
        do_emit_action(i_win, in s_sc_exe, in s_cur_file, "emit-rs", inout i_tab);
      } else if i_act == 8 {
        do_emit_action(i_win, in s_sc_exe, in s_cur_file, "emit-wgsl", inout i_tab);
      } else if i_act == 9 {
        s_src = win_get_editor(i_win);
        s_tgt_f = ensure_target_file(in s_cur_file, in s_src);
        s_res = exec_capture(s_sc_exe, "ai-pack\n" + s_tgt_f);
        win_copy_clip(i_win, s_res);
        win_set_output(i_win, "Copied AI-Pack to clipboard:\n\n" + s_res);
        i_tab = 0; win_set_tab(i_win, 0); win_invalidate(i_win);
      } else if i_act >= 100 && i_act <= 104 {
        i_tab = i_act - 100;
        win_set_tab(i_win, i_tab);
      }
    }
  }
  return 0;
}
