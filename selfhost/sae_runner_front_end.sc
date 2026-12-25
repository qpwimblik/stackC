// sae_runner_front_end.sc — Clean Standalone Library Front-End GUI for Installed .SAE/.SAI Apps
// Installed alongside sae_runner.exe inside user/sae_lib/medium/base_exs/.
// Lists installed main .sae apps, installs .sai bundles, launches offline via sae_runner.exe,
// and lets the user read the latest plain-text Weekly Update message from sc_top_runs_deep_calc.

@mem(4MB);
@cache(16KB);
@call(16KB);

fn json_str(in s_json, in s_key) -> str {
  s_pat = "\"" + s_key + "\":\"";
  i_pos = str_find(s_json, s_pat, 0);
  if i_pos < 0 { return ""; }
  i_st = i_pos + str_len(s_pat);
  i_n = str_len(s_json);
  i_p = i_st;
  i_seg = i_st;
  i_c = 0;
  i_nx = 0;
  s_out = "";
  while @bound(4096) (i_p < i_n) {
    i_c = str_byte(s_json, i_p);
    if i_c == 92 {
      if i_p > i_seg { s_out += str_slice(s_json, i_seg, i_p); }
      if (i_p + 1) < i_n {
        i_nx = str_byte(s_json, i_p + 1);
        if i_nx == 34 { s_out += "\""; }
        else if i_nx == 92 { s_out += "\\"; }
        else if i_nx == 110 { s_out += "\n"; }
        else if i_nx == 116 { s_out += "  "; }
        else if i_nx != 114 { s_out += str_from_byte(i_nx); }
        i_p += 2;
      } else {
        i_p += 1;
      }
      i_seg = i_p;
    } else if i_c == 34 {
      if i_p > i_seg { s_out += str_slice(s_json, i_seg, i_p); }
      break;
    } else {
      i_p += 1;
    }
  }
  return s_out;
}

fn json_tok(in s_json, in s_key) -> str {
  s_pat = "\"" + s_key + "\":";
  i_pos = str_find(s_json, s_pat, 0);
  if i_pos < 0 { return ""; }
  i_st = i_pos + str_len(s_pat);
  i_n = str_len(s_json);
  i_end = i_st;
  i_ch = 0;
  if i_st < i_n && str_byte(s_json, i_st) == 34 {
    return json_str(in s_json, in s_key);
  }
  while @bound(512) (i_end < i_n) {
    i_ch = str_byte(s_json, i_end);
    if i_ch == 44 || i_ch == 125 || i_ch == 93 || i_ch == 32 { break; }
    i_end += 1;
  }
  return str_slice(s_json, i_st, i_end);
}

fn strip_sae_ext(in s_name) -> str {
  if str_ends_with(s_name, ".sae") || str_ends_with(s_name, ".SAE") {
    return str_slice(s_name, 0, str_len(s_name) - 4);
  }
  return s_name;
}

fn is_sai_file(in s_path) -> bool {
  return str_ends_with(s_path, ".sai") || str_ends_with(s_path, ".SAI");
}

fn calc_per_page(i_h) -> i64 {
  i_n = int((i_h - 182) / 62);
  if i_n < 3 { i_n = 3; }
  if i_n > 10 { i_n = 10; }
  return i_n;
}

fn calc_total_pages(i_cnt, i_per_page) -> i64 {
  if i_cnt <= 0 { return 1; }
  return int((i_cnt + i_per_page - 1) / i_per_page);
}

fn push_hit(inout l_hits, i_x, i_y, i_w, i_h, i_act) -> void {
  l_hits.push(i_x);
  l_hits.push(i_y);
  l_hits.push(i_w);
  l_hits.push(i_h);
  l_hits.push(i_act);
}

fn draw_badge(i_win, i_x, i_y, i_w, in s_txt, i_r, i_g, i_b) -> void {
  win_fill_rect(i_win, i_x, i_y, i_w, 26, i_r, i_g, i_b, i_r, i_g, i_b);
  win_draw_text(i_win, s_txt, i_x + 6, i_y + 4, i_w - 12, 18, 248, 250, 252, 1, 1);
}

fn draw_btn(i_win, i_x, i_y, i_w, i_h, in s_lbl, i_r, i_g, i_b, i_br, i_bg, i_bb) -> void {
  win_fill_rect(i_win, i_x, i_y, i_w, i_h, i_r, i_g, i_b, i_br, i_bg, i_bb);
  win_draw_text(i_win, s_lbl, i_x + 6, i_y + 2, i_w - 12, i_h - 4, 248, 250, 252, 1, 1);
}

fn collect_installed_entries(in s_lib_dir, in s_ico_prefix) -> str {
  s_paths = sae_lib_scan(s_lib_dir);
  if str_len(s_paths) == 0 { return ""; }
  i_n = str_split_count(s_paths, "\n");
  if i_n > 64 { i_n = 64; }
  s_out = "";
  i_i = 0;
  s_p = ""; s_ins = ""; s_nm = ""; s_ver = ""; s_kind = ""; s_ok = ""; s_ico = "";
  for i_i in 0..i_n {
    s_p = str_split_at(s_paths, "\n", i_i);
    s_ins = sae_inspect(s_p);
    s_ok = json_tok(in s_ins, "valid");
    if s_ok == "true" {
      s_nm = json_str(in s_ins, "name");
      if str_len(s_nm) == 0 { s_nm = strip_sae_ext(path_name(s_p)); }
      s_ver = json_str(in s_ins, "version");
      s_kind = json_str(in s_ins, "kind");
      s_ico = s_ico_prefix + "_" + str(i_i) + ".bmp";
      if sae_extract_icon(s_p, s_ico) != 1 { s_ico = ""; }
      if str_len(s_out) > 0 { s_out += "\n"; }
      s_out += s_p + "|" + s_nm + "|" + s_ver + "|" + s_kind + "|" + s_ico;
    }
  }
  return s_out;
}

fn find_row_index_by_path(in s_menu_rows, in s_target_path) -> i64 {
  if str_len(s_menu_rows) == 0 || str_len(s_target_path) == 0 { return -1; }
  i_n = str_split_count(s_menu_rows, "\n");
  i_i = 0;
  s_row = "";
  s_p = "";
  for i_i in 0..i_n {
    s_row = str_split_at(s_menu_rows, "\n", i_i);
    s_p = str_split_at(s_row, "|", 0);
    if s_p == s_target_path { return i_i; }
  }
  return -1;
}

fn find_medium_line(in s_lib_dir, in s_sae_path) -> str {
  s_stem = strip_sae_ext(path_name(s_sae_path));
  s_med = s_lib_dir + "/medium/" + s_stem;
  s_files = "";
  if file_exists(s_med) {
    s_files = list_dir(s_med);
    if str_len(s_files) == 0 { return "Media Folder: empty (" + s_stem + ")"; }
    return "Media Files: " + str_replace(s_files, "\n", ", ");
  }
  return "Package Mode: Self-contained single .SAE file";
}

fn resolve_runner_exe(in s_lib_dir) -> str {
  s_b = sae_base_exs_dir(s_lib_dir) + "/sae_runner.exe";
  if file_exists(s_b) { return s_b; }
  s_e = exe_dir() + "/sae_runner.exe";
  if file_exists(s_e) { return s_e; }
  if file_exists("sae_runner.exe") { return "sae_runner.exe"; }
  return "";
}

fn resolve_weekly_update_path(in s_lib_dir) -> str {
  s_c1 = s_lib_dir + "/DEEP_CALC_WEEKLY_UPDATE.txt";
  if file_exists(s_c1) { return s_c1; }
  s_c2 = exe_dir() + "/DEEP_CALC_WEEKLY_UPDATE.txt";
  if file_exists(s_c2) { return s_c2; }
  if file_exists("DEEP_CALC_WEEKLY_UPDATE.txt") { return "DEEP_CALC_WEEKLY_UPDATE.txt"; }
  s_par = path_dir(path_dir(exe_dir()));
  if str_len(s_par) > 0 {
    s_c4 = s_par + "/DEEP_CALC_WEEKLY_UPDATE.txt";
    if file_exists(s_c4) { return s_c4; }
  }
  return "";
}

fn weekly_seen_marker_path(in s_lib_dir) -> str {
  s_base = sae_base_exs_dir(s_lib_dir);
  if file_exists(s_base) { return s_base + "/sae_fe_weekly_seen.txt"; }
  return s_lib_dir + "/.sae_fe_weekly_seen.txt";
}

fn wrap_single_line(in s_line, i_cols) -> str {
  i_n = str_len(s_line);
  if i_n <= i_cols || i_cols < 24 { return s_line; }
  s_out = "";
  i_pos = 0;
  i_end = 0;
  i_sp = 0;
  i_k = 0;
  s_seg = "";
  while @bound(64) (i_pos < i_n) {
    if (i_n - i_pos) <= i_cols {
      if str_len(s_out) > 0 { s_out += "\n"; }
      s_out += str_slice(s_line, i_pos, i_n);
      break;
    }
    i_end = i_pos + i_cols;
    i_sp = -1;
    i_k = i_end;
    while @bound(256) (i_k > i_pos + 16) {
      if str_byte(s_line, i_k) == 32 {
        i_sp = i_k;
        break;
      }
      i_k -= 1;
    }
    if i_sp > i_pos {
      s_seg = str_slice(s_line, i_pos, i_sp);
      i_pos = i_sp + 1;
    } else {
      s_seg = str_slice(s_line, i_pos, i_end);
      i_pos = i_end;
    }
    if str_len(s_out) > 0 { s_out += "\n"; }
    s_out += s_seg;
  }
  return s_out;
}

fn wrap_text_lines(in s_raw, i_cols) -> str {
  if str_len(s_raw) == 0 { return ""; }
  i_cnt = str_split_count(s_raw, "\n");
  if i_cnt > 512 { i_cnt = 512; }
  s_out = "";
  i_i = 0;
  s_ln = "";
  s_w = "";
  for i_i in 0..i_cnt {
    s_ln = str_split_at(s_raw, "\n", i_i);
    s_w = wrap_single_line(in s_ln, i_cols);
    if i_i > 0 { s_out += "\n"; }
    s_out += s_w;
  }
  return s_out;
}

fn load_weekly_update(
  in s_lib_dir,
  inout s_weekly_path,
  inout s_weekly_raw,
  inout s_weekly_stamp,
  inout s_weekly_headline,
  inout b_weekly_unread
) -> void {
  s_weekly_path = resolve_weekly_update_path(in s_lib_dir);
  s_weekly_raw = "";
  s_weekly_stamp = "No weekly update message yet (run sc_top_runs_deep_calc).";
  s_weekly_headline = "sc_top_runs_deep_calc has not generated DEEP_CALC_WEEKLY_UPDATE.txt yet.";
  b_weekly_unread = false;

  if str_len(s_weekly_path) == 0 { return; }
  s_txt = read_file(s_weekly_path);
  if str_len(s_txt) == 0 { return; }

  s_txt = str_replace(s_txt, "\r\n", "\n");
  s_weekly_raw = s_txt;

  i_n = str_split_count(s_txt, "\n");
  if i_n > 200 { i_n = 200; }
  i_i = 0;
  s_ln = "";
  s_found_stamp = "";
  s_found_head = "";
  for i_i in 0..i_n {
    s_ln = str_trim(str_split_at(s_txt, "\n", i_i));
    if str_len(s_found_stamp) == 0 && str_starts_with(s_ln, "WEEKLY UPDATE") {
      s_found_stamp = s_ln;
    } else if str_len(s_found_head) == 0 && str_starts_with(s_ln, "HEADLINE:") {
      s_found_head = str_trim(str_slice(s_ln, 9, str_len(s_ln)));
    }
    if str_len(s_found_stamp) > 0 && str_len(s_found_head) > 0 { break; }
  }
  if str_len(s_found_stamp) > 0 { s_weekly_stamp = s_found_stamp; }
  if str_len(s_found_head) > 0 { s_weekly_headline = s_found_head; }

  s_marker = weekly_seen_marker_path(in s_lib_dir);
  s_seen = "";
  if file_exists(s_marker) { s_seen = str_trim(read_file(s_marker)); }
  if s_seen != s_weekly_stamp { b_weekly_unread = true; }
}

fn mark_weekly_seen(in s_lib_dir, in s_weekly_stamp, inout b_weekly_unread) -> void {
  b_weekly_unread = false;
  if str_len(s_weekly_stamp) == 0 { return; }
  s_marker = weekly_seen_marker_path(in s_lib_dir);
  write_file(s_marker, s_weekly_stamp);
}

fn load_sae_into_ui(
  i_win,
  in s_path,
  in s_icon_cache,
  inout s_cur_sae,
  inout s_insp,
  inout b_has_icon,
  inout s_status
) -> void {
  i_ex = 0;
  s_nm = "";
  s_ver = "";
  s_cur_sae = s_path;
  s_insp = sae_inspect(s_cur_sae);
  b_has_icon = false;
  if json_tok(in s_insp, "valid") == "true" {
    i_ex = sae_extract_icon(s_cur_sae, s_icon_cache);
    if i_ex == 1 {
      b_has_icon = true;
      win_set_icon_bmp(i_win, s_icon_cache);
    }
    s_nm = json_str(in s_insp, "name");
    if str_len(s_nm) == 0 { s_nm = strip_sae_ext(path_name(s_cur_sae)); }
    s_ver = json_str(in s_insp, "version");
    win_set_title(i_win, "SAE Library — " + s_nm);
    s_status = "Ready: " + s_nm + " (v" + s_ver + ") SHA-256 verified cleanly for offline sandboxed launch.";
  } else {
    win_set_title(i_win, "SAE Library — INVALID PACKAGE");
    s_status = "BLOCKED: Package failed SHA-256 or header verification (" + path_name(s_cur_sae) + ").";
  }
}

fn clear_selection_state(
  i_win,
  inout s_cur_sae,
  inout s_insp,
  inout b_has_icon,
  inout i_sel_idx
) -> void {
  s_cur_sae = "";
  s_insp = "";
  b_has_icon = false;
  i_sel_idx = -1;
  win_set_title(i_win, "SAE Library — Installed .SAE Launcher");
}

fn sync_selection_after_rescan(
  i_win,
  in s_menu_rows,
  i_per_page,
  in s_preferred_path,
  inout i_sel_idx,
  inout i_page,
  in s_icon_cache,
  inout s_cur_sae,
  inout s_insp,
  inout b_has_icon,
  inout s_status
) -> void {
  if str_len(s_menu_rows) == 0 {
    clear_selection_state(i_win, inout s_cur_sae, inout s_insp, inout b_has_icon, inout i_sel_idx);
    i_page = 0;
    return;
  }
  i_cnt = str_split_count(s_menu_rows, "\n");
  i_found = find_row_index_by_path(in s_menu_rows, in s_preferred_path);
  if i_found >= 0 {
    i_sel_idx = i_found;
  } else {
    if i_sel_idx < 0 { i_sel_idx = 0; }
    if i_sel_idx >= i_cnt { i_sel_idx = i_cnt - 1; }
  }
  i_page = int(i_sel_idx / i_per_page);
  s_row_p = str_split_at(str_split_at(s_menu_rows, "\n", i_sel_idx), "|", 0);
  load_sae_into_ui(i_win, in s_row_p, in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status);
}

fn cleanup_menu_icons(in s_ico_prefix) -> void {
  i_i = 0;
  s_p = "";
  for i_i in 0..64 {
    s_p = s_ico_prefix + "_" + str(i_i) + ".bmp";
    if file_exists(s_p) { remove_file(s_p); }
  }
}

fn paint_weekly_reader(
  i_win,
  i_rx,
  i_rw,
  i_btn_y,
  in s_weekly_path,
  in s_weekly_wrapped,
  i_weekly_scroll,
  inout l_hits
) -> void {
  i_top_y = 72;
  i_bot_y = i_btn_y - 12;
  i_box_h = i_bot_y - i_top_y;
  if i_box_h < 220 { i_box_h = 220; }

  // Header strip
  win_fill_rect(i_win, i_rx, i_top_y, i_rw, 56, 17, 29, 49, 56, 189, 248);
  win_draw_text(i_win, "Weekly Advances Message (Generated by sc_top_runs_deep_calc)", i_rx + 14, i_top_y + 8, i_rw - 140, 22, 56, 189, 248, 0, 1);
  if str_len(s_weekly_path) > 0 {
    win_draw_text(i_win, "File: " + s_weekly_path, i_rx + 14, i_top_y + 31, i_rw - 140, 18, 148, 163, 184, 0, 0);
  } else {
    win_draw_text(i_win, "File: DEEP_CALC_WEEKLY_UPDATE.txt (not found yet)", i_rx + 14, i_top_y + 31, i_rw - 140, 18, 251, 191, 36, 0, 0);
  }
  draw_btn(i_win, i_rx + i_rw - 114, i_top_y + 11, 100, 34, "< Back", 30, 41, 59, 96, 165, 250);
  push_hit(inout l_hits, i_rx + i_rw - 114, i_top_y + 11, 100, 34, 36);

  // Body card
  i_body_y = i_top_y + 66;
  i_body_h = i_box_h - 66;
  win_fill_rect(i_win, i_rx, i_body_y, i_rw, i_body_h, 9, 13, 22, 51, 65, 85);

  i_text_y = i_body_y + 10;
  i_line_h = 19;
  i_vis_rows = int((i_body_h - 46) / i_line_h);
  if i_vis_rows < 4 { i_vis_rows = 4; }

  i_total_lines = 0;
  if str_len(s_weekly_wrapped) > 0 {
    i_total_lines = str_split_count(s_weekly_wrapped, "\n");
  }
  i_max_scr = i_total_lines - i_vis_rows;
  if i_max_scr < 0 { i_max_scr = 0; }
  i_scr = i_weekly_scroll;
  if i_scr < 0 { i_scr = 0; }
  if i_scr > i_max_scr { i_scr = i_max_scr; }

  if i_total_lines == 0 {
    win_draw_text(
      i_win,
      "No weekly update message found yet.\nRun `sc_top_runs_deep_calc.exe --weekly-digest` or let background Deep Calc complete a cycle to generate DEEP_CALC_WEEKLY_UPDATE.txt cleanly.",
      i_rx + 16, i_text_y + 12, i_rw - 36, 90, 226, 232, 240, 3, 0
    );
  } else {
    i_shown_lns = i_total_lines - i_scr;
    if i_shown_lns > i_vis_rows { i_shown_lns = i_vis_rows; }
    i_li = 0;
    s_ln = "";
    i_ly = 0;
    i_tr = 226; i_tg = 232; i_tb = 240;
    for i_li in 0..i_shown_lns {
      s_ln = str_split_at(s_weekly_wrapped, "\n", i_scr + i_li);
      i_ly = i_text_y + i_li * i_line_h;
      i_tr = 226; i_tg = 232; i_tb = 240;
      if str_starts_with(s_ln, "====") || str_starts_with(s_ln, "----") {
        i_tr = 71; i_tg = 115; i_tb = 165;
      } else if str_starts_with(s_ln, "WEEKLY UPDATE") {
        i_tr = 56; i_tg = 189; i_tb = 248;
      } else if str_starts_with(s_ln, "HEADLINE:") {
        i_tr = 110; i_tg = 231; i_tb = 183;
      } else if str_starts_with(s_ln, "[1]") || str_starts_with(s_ln, "[2]") || str_starts_with(s_ln, "[3]") {
        i_tr = 251; i_tg = 191; i_tb = 36;
      } else if str_starts_with(s_ln, "META:") || str_starts_with(s_ln, "NOTE:") {
        i_tr = 148; i_tg = 163; i_tb = 184;
      }
      if str_len(s_ln) > 0 {
        win_draw_text(i_win, s_ln, i_rx + 14, i_ly, i_rw - 36, i_line_h, i_tr, i_tg, i_tb, 4, 3);
      }
    }

    // Simple scrollbar track on right edge when scrollable
    if i_max_scr > 0 {
      i_sb_x = i_rx + i_rw - 12;
      i_sb_h = i_body_h - 46;
      i_thumb_h = int((i_sb_h * i_vis_rows) / i_total_lines);
      if i_thumb_h < 22 { i_thumb_h = 22; }
      i_thumb_y = i_text_y + int(((i_sb_h - i_thumb_h) * i_scr) / i_max_scr);
      win_fill_rect(i_win, i_sb_x, i_text_y, 6, i_sb_h, 20, 30, 48, 30, 41, 59);
      win_fill_rect(i_win, i_sb_x, i_thumb_y, 6, i_thumb_h, 56, 189, 248, 56, 189, 248);
    }

    i_from = i_scr + 1;
    i_to = i_scr + i_shown_lns;
    win_draw_text(
      i_win,
      "Lines " + str(i_from) + "-" + str(i_to) + " of " + str(i_total_lines) + "  (Wheel / Up / Down / PgUp / PgDn)",
      i_rx + 14, i_body_y + i_body_h - 26, i_rw - 28, 18, 148, 163, 184, 0, 0
    );
  }

  // Reader Action Bar
  i_gap = 8;
  i_bw = int((i_rw - 5 * i_gap) / 6);
  i_last_w = i_rw - 5 * (i_bw + i_gap);
  draw_btn(i_win, i_rx, i_btn_y, i_bw, 40, "Top", 30, 41, 59, 71, 85, 105);
  push_hit(inout l_hits, i_rx, i_btn_y, i_bw, 40, 31);

  draw_btn(i_win, i_rx + (i_bw + i_gap), i_btn_y, i_bw, 40, "Up", 30, 41, 59, 96, 165, 250);
  push_hit(inout l_hits, i_rx + (i_bw + i_gap), i_btn_y, i_bw, 40, 32);

  draw_btn(i_win, i_rx + 2 * (i_bw + i_gap), i_btn_y, i_bw, 40, "Down", 30, 41, 59, 96, 165, 250);
  push_hit(inout l_hits, i_rx + 2 * (i_bw + i_gap), i_btn_y, i_bw, 40, 33);

  draw_btn(i_win, i_rx + 3 * (i_bw + i_gap), i_btn_y, i_bw, 40, "Reload", 14, 116, 144, 56, 189, 248);
  push_hit(inout l_hits, i_rx + 3 * (i_bw + i_gap), i_btn_y, i_bw, 40, 34);

  draw_btn(i_win, i_rx + 4 * (i_bw + i_gap), i_btn_y, i_bw, 40, "Copy", 51, 65, 85, 100, 116, 139);
  push_hit(inout l_hits, i_rx + 4 * (i_bw + i_gap), i_btn_y, i_bw, 40, 35);

  draw_btn(i_win, i_rx + 5 * (i_bw + i_gap), i_btn_y, i_last_w, 40, "Library", 5, 150, 105, 52, 211, 153);
  push_hit(inout l_hits, i_rx + 5 * (i_bw + i_gap), i_btn_y, i_last_w, 40, 36);
}

fn paint_front_end(
  i_win,
  in s_lib_dir,
  in s_menu_rows,
  i_sel_idx,
  i_page,
  in s_sae_path,
  in s_insp,
  in s_icon_bmp,
  b_has_icon,
  in s_prof,
  in s_status,
  i_view_mode,
  in s_weekly_path,
  in s_weekly_stamp,
  in s_weekly_headline,
  in s_weekly_wrapped,
  i_weekly_scroll,
  b_weekly_unread,
  inout l_hits
) -> void {
  i_w = win_width(i_win);
  i_h = win_height(i_win);
  i_left_w = 368;
  if i_w < 1000 { i_left_w = 324; }
  i_rx = i_left_w + 36;
  i_rw = i_w - i_rx - 20;
  i_btn_y = i_h - 68;
  i_prof_y = i_h - 118;

  b_valid = false;
  s_name = "No .sae App Selected (Install a .sai Package)";
  s_ver = "-";
  s_kind = "-";
  s_sha = "-";
  s_ratio = "1.00";
  s_codec = "SLZ1";
  s_raw = "0";
  s_stored = "0";
  s_med_line = "Installed Library: " + s_lib_dir;
  s_vtxt = "UNVERIFIED";
  i_vr = 100; i_vg = 116; i_vb = 139;
  i_pr_r = 30; i_pr_g = 41; i_pr_b = 59;
  i_mcnt = 0; i_mi = 0; i_cy = 108; i_gidx = 0;
  i_per_page = calc_per_page(i_h);
  i_pages = 1; i_cur_page = i_page; i_start = 0; i_shown = 0;
  s_row = ""; s_mp = ""; s_mn = ""; s_mv = ""; s_mk = ""; s_mico = "";
  i_cr = 18; i_cg = 27; i_cb = 45; i_br = 51; i_bg = 65; i_bb = 85;

  if str_len(s_sae_path) > 0 && str_len(s_insp) > 0 {
    if json_tok(in s_insp, "valid") == "true" {
      b_valid = true;
      s_vtxt = "VERIFIED";
      i_vr = 16; i_vg = 185; i_vb = 129;
      s_name = json_str(in s_insp, "name");
      if str_len(s_name) == 0 { s_name = strip_sae_ext(path_name(s_sae_path)); }
      s_ver = json_str(in s_insp, "version");
      s_kind = json_str(in s_insp, "kind");
      s_sha = json_str(in s_insp, "sha256");
      if str_len(s_sha) > 22 { s_sha = str_slice(s_sha, 0, 22) + "..."; }
      s_ratio = json_tok(in s_insp, "ratio");
      if json_tok(in s_insp, "has_rans") == "true" { s_codec = "SLZ1+rANS"; }
      else { s_codec = "SLZ1"; }
      s_raw = json_tok(in s_insp, "raw_bytes");
      s_stored = json_tok(in s_insp, "stored_bytes");
      s_med_line = find_medium_line(in s_lib_dir, in s_sae_path);
    } else {
      s_vtxt = "INVALID";
      i_vr = 220; i_vg = 38; i_vb = 38;
      s_name = strip_sae_ext(path_name(s_sae_path));
    }
  }

  l_hits.clear();
  win_begin_paint(i_win);

  // Background & Clean Top Header Bar
  win_fill_rect(i_win, 0, 0, i_w, i_h, 11, 15, 25, 11, 15, 25);
  win_fill_rect(i_win, 0, 0, i_w, 60, 17, 24, 39, 30, 41, 59);
  win_draw_text(i_win, "SAE Library  —  Installed Apps & Weekly Advances", 20, 9, i_w - 410, 24, 248, 250, 252, 0, 1);
  win_draw_text(i_win, "Library: " + s_lib_dir, 20, 35, i_w - 410, 18, 148, 163, 184, 0, 0);

  if i_view_mode == 1 {
    draw_btn(i_win, i_w - 374, 13, 184, 34, "< Back to Library", 37, 99, 235, 96, 165, 250);
  } else if b_weekly_unread {
    draw_btn(i_win, i_w - 374, 13, 184, 34, "Weekly Update [NEW]", 5, 150, 105, 52, 211, 153);
  } else {
    draw_btn(i_win, i_w - 374, 13, 184, 34, "Weekly Update", 14, 116, 144, 56, 189, 248);
  }
  push_hit(inout l_hits, i_w - 374, 13, 184, 34, 30);
  draw_badge(i_win, i_w - 178, 17, 158, "OFFLINE SANDBOX", 30, 41, 59);

  // Left Column: Paginated App List
  if str_len(s_menu_rows) > 0 { i_mcnt = str_split_count(s_menu_rows, "\n"); }
  i_pages = calc_total_pages(i_mcnt, i_per_page);
  if i_cur_page < 0 { i_cur_page = 0; }
  if i_cur_page >= i_pages { i_cur_page = i_pages - 1; }
  i_start = i_cur_page * i_per_page;
  i_shown = i_mcnt - i_start;
  if i_shown > i_per_page { i_shown = i_per_page; }
  if i_shown < 0 { i_shown = 0; }

  win_fill_rect(i_win, 20, 72, i_left_w, i_h - 90, 15, 23, 42, 30, 41, 59);
  win_draw_text(
    i_win,
    "INSTALLED APPS (" + str(i_mcnt) + ")  •  Page " + str(i_cur_page + 1) + "/" + str(i_pages),
    32, 82, i_left_w - 24, 20, 56, 189, 248, 0, 1
  );

  if i_shown > 0 {
    for i_mi in 0..i_shown {
      i_gidx = i_start + i_mi;
      s_row = str_split_at(s_menu_rows, "\n", i_gidx);
      s_mp = str_split_at(s_row, "|", 0);
      s_mn = str_split_at(s_row, "|", 1);
      s_mv = str_split_at(s_row, "|", 2);
      s_mk = str_split_at(s_row, "|", 3);
      s_mico = str_split_at(s_row, "|", 4);

      i_cy = 108 + i_mi * 62;
      i_cr = 18; i_cg = 27; i_cb = 45; i_br = 51; i_bg = 65; i_bb = 85;
      if i_gidx == i_sel_idx || s_mp == s_sae_path {
        i_cr = 23; i_cg = 46; i_cb = 78; i_br = 56; i_bg = 189; i_bb = 248;
      }
      win_fill_rect(i_win, 30, i_cy, i_left_w - 20, 54, i_cr, i_cg, i_cb, i_br, i_bg, i_bb);
      if str_len(s_mico) > 0 && file_exists(s_mico) {
        win_draw_bmp(i_win, s_mico, 38, i_cy + 6, 42, 42);
      } else {
        win_fill_rect(i_win, 38, i_cy + 6, 42, 42, 30, 41, 59, 71, 85, 105);
        win_draw_text(i_win, "SAE", 40, i_cy + 16, 38, 20, 56, 189, 248, 1, 1);
      }
      win_draw_text(i_win, s_mn, 90, i_cy + 6, i_left_w - 92, 20, 248, 250, 252, 0, 1);
      win_draw_text(i_win, "v" + s_mv + "  •  " + s_mk, 90, i_cy + 27, i_left_w - 92, 18, 148, 163, 184, 0, 0);
      push_hit(inout l_hits, 30, i_cy, i_left_w - 20, 54, 200 + i_mi);
    }
    if i_pages > 1 {
      i_pg_w = int((i_left_w - 30) / 2);
      draw_btn(i_win, 30, i_btn_y, i_pg_w, 40, "< Prev", 30, 41, 59, 96, 165, 250);
      push_hit(inout l_hits, 30, i_btn_y, i_pg_w, 40, 20);
      draw_btn(i_win, 40 + i_pg_w, i_btn_y, i_left_w - 20 - i_pg_w - 10, 40, "Next >", 30, 41, 59, 96, 165, 250);
      push_hit(inout l_hits, 40 + i_pg_w, i_btn_y, i_left_w - 20 - i_pg_w - 10, 40, 21);
    }
  } else {
    win_draw_text(
      i_win,
      "No installed .sae apps found in " + s_lib_dir + ".\n\nClick 'Install .SAI...' to add apps or games.",
      36, 120, i_left_w - 40, 90, 148, 163, 184, 3, 0
    );
  }

  // Right Column: Weekly Update Reader OR Clean Library App View
  if i_view_mode == 1 {
    paint_weekly_reader(
      i_win, i_rx, i_rw, i_btn_y,
      in s_weekly_path, in s_weekly_wrapped, i_weekly_scroll, inout l_hits
    );
  } else {
    // 1. Selected App Card
    win_fill_rect(i_win, i_rx, 72, i_rw, 134, 18, 27, 45, 51, 65, 85);
    win_fill_rect(i_win, i_rx + 14, 92, 80, 80, 15, 23, 42, 71, 85, 105);
    if b_has_icon && str_len(s_icon_bmp) > 0 && file_exists(s_icon_bmp) {
      win_draw_bmp(i_win, s_icon_bmp, i_rx + 22, 100, 64, 64);
    } else {
      win_draw_text(i_win, "SAE", i_rx + 22, 120, 64, 24, 56, 189, 248, 1, 1);
    }

    win_draw_text(i_win, s_name + "  (v" + s_ver + " • " + s_kind + ")", i_rx + 108, 84, i_rw - 246, 22, 248, 250, 252, 0, 1);
    win_draw_text(i_win, "Package: " + path_name(s_sae_path), i_rx + 108, 110, i_rw - 122, 18, 148, 163, 184, 0, 0);
    win_draw_text(i_win, "SHA-256: " + s_sha + "  |  " + s_codec + ": " + s_stored + "/" + s_raw + " B (" + s_ratio + "x)", i_rx + 108, 132, i_rw - 122, 18, 56, 189, 248, 0, 0);
    win_draw_text(i_win, s_med_line, i_rx + 108, 154, i_rw - 122, 18, 167, 243, 208, 0, 0);
    win_draw_text(i_win, "Location: " + s_sae_path, i_rx + 108, 176, i_rw - 122, 16, 148, 163, 184, 0, 0);
    draw_badge(i_win, i_rx + i_rw - 128, 82, 114, s_vtxt, i_vr, i_vg, i_vb);

    // 2. Weekly Advances Summary Card
    win_fill_rect(i_win, i_rx, 218, i_rw, 92, 15, 28, 44, 16, 185, 129);
    if b_weekly_unread {
      win_draw_text(i_win, "NEW WEEKLY ADVANCES: " + s_weekly_stamp, i_rx + 14, 226, i_rw - 196, 20, 110, 231, 183, 0, 1);
    } else {
      win_draw_text(i_win, s_weekly_stamp, i_rx + 14, 226, i_rw - 196, 20, 56, 189, 248, 0, 1);
    }
    win_draw_text(i_win, s_weekly_headline, i_rx + 14, 250, i_rw - 196, 50, 226, 232, 240, 3, 0);
    draw_btn(i_win, i_rx + i_rw - 172, 242, 158, 44, "Read Weekly Update", 5, 150, 105, 52, 211, 153);
    push_hit(inout l_hits, i_rx + i_rw - 172, 242, 158, 44, 30);

    // 3. Multi-Line Word-Wrapped Activity / Status Box
    i_status_y = 322;
    i_status_h = i_prof_y - i_status_y - 12;
    if i_status_h < 64 { i_status_h = 64; }
    win_fill_rect(i_win, i_rx, i_status_y, i_rw, i_status_h, 9, 13, 22, 51, 65, 85);
    win_draw_text(i_win, s_status, i_rx + 14, i_status_y + 12, i_rw - 28, i_status_h - 24, 226, 232, 240, 3, 0);

    // 4. Hardware Profile Selector (proportional layout)
    win_draw_text(i_win, "Profile:", i_rx, i_prof_y + 8, 66, 20, 203, 213, 225, 0, 1);
    i_pgap = 8;
    i_px0 = i_rx + 72;
    i_pw = int((i_rw - 72 - 2 * i_pgap) / 3);
    i_plast_w = (i_rx + i_rw) - (i_px0 + 2 * (i_pw + i_pgap));

    i_pr_r = 30; i_pr_g = 41; i_pr_b = 59;
    if s_prof == "budget" { i_pr_r = 14; i_pr_g = 116; i_pr_b = 144; }
    draw_btn(i_win, i_px0, i_prof_y, i_pw, 36, "Budget (Eco)", i_pr_r, i_pr_g, i_pr_b, 56, 189, 248);
    push_hit(inout l_hits, i_px0, i_prof_y, i_pw, 36, 10);

    i_pr_r = 30; i_pr_g = 41; i_pr_b = 59;
    if s_prof == "balanced" { i_pr_r = 37; i_pr_g = 99; i_pr_b = 235; }
    draw_btn(i_win, i_px0 + i_pw + i_pgap, i_prof_y, i_pw, 36, "Balanced (40/60)", i_pr_r, i_pr_g, i_pr_b, 96, 165, 250);
    push_hit(inout l_hits, i_px0 + i_pw + i_pgap, i_prof_y, i_pw, 36, 11);

    i_pr_r = 30; i_pr_g = 41; i_pr_b = 59;
    if s_prof == "high" { i_pr_r = 124; i_pr_g = 58; i_pr_b = 237; }
    draw_btn(i_win, i_px0 + 2 * (i_pw + i_pgap), i_prof_y, i_plast_w, 36, "High Detail", i_pr_r, i_pr_g, i_pr_b, 167, 139, 250);
    push_hit(inout l_hits, i_px0 + 2 * (i_pw + i_pgap), i_prof_y, i_plast_w, 36, 12);

    // 5. Primary Action Bar (proportional widths across i_rw)
    i_agap = 8;
    i_launch_w = int((i_rw * 28) / 100);
    if i_launch_w < 136 { i_launch_w = 136; }
    i_small_w = int((i_rw - i_launch_w - 4 * i_agap) / 4);
    i_launch_x = i_rx + 4 * (i_small_w + i_agap);
    i_launch_actual_w = (i_rx + i_rw) - i_launch_x;

    draw_btn(i_win, i_rx, i_btn_y, i_small_w, 40, "Refresh", 51, 65, 85, 100, 116, 139);
    push_hit(inout l_hits, i_rx, i_btn_y, i_small_w, 40, 5);

    draw_btn(i_win, i_rx + (i_small_w + i_agap), i_btn_y, i_small_w, 40, "Install .SAI", 30, 64, 175, 59, 130, 246);
    push_hit(inout l_hits, i_rx + (i_small_w + i_agap), i_btn_y, i_small_w, 40, 1);

    draw_btn(i_win, i_rx + 2 * (i_small_w + i_agap), i_btn_y, i_small_w, 40, "AI Status", 180, 83, 9, 245, 158, 11);
    push_hit(inout l_hits, i_rx + 2 * (i_small_w + i_agap), i_btn_y, i_small_w, 40, 3);

    draw_btn(i_win, i_rx + 3 * (i_small_w + i_agap), i_btn_y, i_small_w, 40, "Uninstall", 153, 27, 27, 248, 113, 113);
    push_hit(inout l_hits, i_rx + 3 * (i_small_w + i_agap), i_btn_y, i_small_w, 40, 6);

    if b_valid {
      draw_btn(i_win, i_launch_x, i_btn_y, i_launch_actual_w, 40, "Launch App", 5, 150, 105, 52, 211, 153);
    } else {
      draw_btn(i_win, i_launch_x, i_btn_y, i_launch_actual_w, 40, "Select App", 71, 85, 105, 100, 116, 139);
    }
    push_hit(inout l_hits, i_launch_x, i_btn_y, i_launch_actual_w, 40, 4);
  }

  win_draw_text(
    i_win,
    "Offline Sandbox • Zero Network DLLs • Validated Media & VSync • Double-click an app to launch",
    i_rx, i_h - 22, i_rw, 16, 100, 116, 139, 0, 0
  );

  win_end_paint(i_win);
}

fn launch_selected_app(
  in s_lib_dir,
  in s_cur_sae,
  in s_prof,
  inout s_status
) -> void {
  if str_len(s_cur_sae) == 0 || !sae_verify(s_cur_sae) {
    s_status = "Select a verified installed .sae app to launch.";
    return;
  }
  s_runner = resolve_runner_exe(in s_lib_dir);
  i_rc = 0;
  if str_len(s_runner) > 0 {
    i_rc = exec_cmd(s_runner, "__SC_DETACH__\n--" + s_prof + "\n" + s_cur_sae);
    if i_rc == 0 {
      s_status = "Launched " + strip_sae_ext(path_name(s_cur_sae)) + " cleanly (profile=" + s_prof + ") via sae_runner.exe.";
    } else {
      s_status = "Launch error via sae_runner.exe (exit=" + str(i_rc) + ").";
    }
  } else {
    i_rc = sae_exec_sandboxed(s_cur_sae, s_prof, "", "");
    s_status = "Completed offline run (profile=" + s_prof + ", exit=" + str(i_rc) + ").";
  }
}

fn run_smoke_test(in s_lib_dir) -> i64 {
  s_esc_sample = "{\"path\":\"C:\\\\sae_lib\\\\demo.sae\",\"note\":\"quoted \\\"ok\\\" text\"}";
  s_dec = json_str(in s_esc_sample, "path");
  if s_dec != "C:\\sae_lib\\demo.sae" {
    print("SAE FRONT END SMOKE FAIL: json_str backslash unescape -> " + s_dec);
    return 1;
  }
  if strip_sae_ext("DEMO.SAE") != "DEMO" {
    print("SAE FRONT END SMOKE FAIL: strip_sae_ext");
    return 1;
  }

  l_hits[256] = [];
  i_win = win_create("SAE Front-End Smoke", 1140, 720, true);
  if i_win < 0 {
    print("SAE FRONT END SMOKE FAIL: win_create");
    return 1;
  }
  win_set_canvas_mode(i_win);

  s_wk_path = ""; s_wk_raw = ""; s_wk_stamp = ""; s_wk_head = "";
  b_unread = false;
  load_weekly_update(in s_lib_dir, inout s_wk_path, inout s_wk_raw, inout s_wk_stamp, inout s_wk_head, inout b_unread);
  if str_len(s_wk_raw) == 0 {
    s_wk_raw = "WEEKLY UPDATE — WEEK 2  |  Generated: 2026-12-06 20:00 UTC\nHEADLINE: Smoke check message\n  * Clean plain text reader check.";
    s_wk_stamp = "WEEKLY UPDATE — WEEK 2";
    s_wk_head = "Smoke check message";
  }
  s_wrapped = wrap_text_lines(in s_wk_raw, 76);

  // Paint Library mode (0) and Weekly Update Reader mode (1)
  paint_front_end(
    i_win, in s_lib_dir, "", -1, 0, "", "", "", false, "balanced",
    "Front-end UI smoke painting + weekly digest reader check...",
    0, in s_wk_path, in s_wk_stamp, in s_wk_head, in s_wrapped, 0, b_unread, inout l_hits
  );
  paint_front_end(
    i_win, in s_lib_dir, "", -1, 0, "", "", "", false, "balanced",
    "Weekly reader paint",
    1, in s_wk_path, in s_wk_stamp, in s_wk_head, in s_wrapped, 0, false, inout l_hits
  );
  win_destroy(i_win);
  print("SAE FRONT END SMOKE TEST OK");
  return 0;
}

fn main() -> i64 {
  i_argc = args_len();
  if i_argc > 1 { win_attach_console(); }

  b_smoke = false;
  s_lib_dir = sae_lib_dir();
  s_prof = "balanced";
  s_ag = "";
  i_i = 1;

  while @bound(128) (i_i < i_argc) {
    s_ag = arg_at(i_i);
    if s_ag == "--smoke-test" {
      b_smoke = true;
    } else if s_ag == "--lib-dir" && (i_i + 1) < i_argc {
      i_i += 1;
      s_lib_dir = arg_at(i_i);
    } else if s_ag == "--budget" {
      s_prof = "budget";
    } else if s_ag == "--balanced" {
      s_prof = "balanced";
    } else if s_ag == "--high" {
      s_prof = "high";
    }
    i_i += 1;
  }

  if b_smoke { return run_smoke_test(in s_lib_dir); }

  i_win = win_create("SAE Library — Installed .SAE Launcher", 1140, 720, false);
  if i_win < 0 { return 1; }
  win_set_canvas_mode(i_win);

  s_ico_prefix = temp_dir() + "/sae_fe_ico_" + str(pid());
  s_icon_cache = temp_dir() + "/sae_fe_main_" + str(pid()) + ".bmp";
  s_menu_rows = collect_installed_entries(in s_lib_dir, in s_ico_prefix);
  s_cur_sae = "";
  s_insp = "";
  b_has_icon = false;
  i_sel_idx = -1;
  i_page = 0;
  i_per_page = calc_per_page(win_height(i_win));
  i_pages = 1;
  i_total = 0;
  s_status = "Showing installed .sae apps in " + s_lib_dir + ". Click 'Install .SAI' to add packages.";
  l_hits[256] = [];

  s_wk_path = ""; s_wk_raw = ""; s_wk_stamp = ""; s_wk_head = ""; s_wk_wrapped = "";
  b_wk_unread = false;
  i_view_mode = 0;
  i_wk_scroll = 0;
  i_wrap_cols = 76;

  load_weekly_update(in s_lib_dir, inout s_wk_path, inout s_wk_raw, inout s_wk_stamp, inout s_wk_head, inout b_wk_unread);
  s_wk_wrapped = wrap_text_lines(in s_wk_raw, i_wrap_cols);

  sync_selection_after_rescan(
    i_win, in s_menu_rows, i_per_page, "", inout i_sel_idx, inout i_page,
    in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status
  );

  paint_front_end(
    i_win, in s_lib_dir, in s_menu_rows, i_sel_idx, i_page,
    in s_cur_sae, in s_insp, in s_icon_cache, b_has_icon, in s_prof, in s_status,
    i_view_mode, in s_wk_path, in s_wk_stamp, in s_wk_head, in s_wk_wrapped,
    i_wk_scroll, b_wk_unread, inout l_hits
  );

  i_running = 1; i_ev = 0; i_cx = 0; i_cy = 0; i_hi = 0; i_act = -1;
  i_hx = 0; i_hy = 0; i_hw = 0; i_hh = 0;
  i_cur_w = 0; i_cur_h = 0; i_left_split = 388; i_new_cols = 76; i_rw_est = 600;
  i_vis_rows = 18; i_tot_wk_lines = 0; i_max_scr = 0;
  s_dlg = ""; s_pick = ""; s_inst_res = ""; s_runner = ""; s_stem = ""; s_prev_sel = "";

  while @bound(100000000) (i_running == 1) {
    i_ev = win_poll_event(i_win);
    if i_ev == 0 {
      i_running = 0;
    } else if i_ev == 1 || i_ev == 9 {
      i_cur_w = win_width(i_win);
      i_cur_h = win_height(i_win);
      i_per_page = calc_per_page(i_cur_h);
      if i_cur_w < 1000 { i_rw_est = i_cur_w - 380; } else { i_rw_est = i_cur_w - 424; }
      i_new_cols = int((i_rw_est - 44) / 8);
      if i_new_cols < 46 { i_new_cols = 46; }
      if i_new_cols > 110 { i_new_cols = 110; }
      if i_new_cols != i_wrap_cols {
        i_wrap_cols = i_new_cols;
        s_wk_wrapped = wrap_text_lines(in s_wk_raw, i_wrap_cols);
      }
      if str_len(s_menu_rows) > 0 {
        i_total = str_split_count(s_menu_rows, "\n");
        i_pages = calc_total_pages(i_total, i_per_page);
        if i_page >= i_pages { i_page = i_pages - 1; }
      } else {
        i_page = 0;
      }
      paint_front_end(
        i_win, in s_lib_dir, in s_menu_rows, i_sel_idx, i_page,
        in s_cur_sae, in s_insp, in s_icon_cache, b_has_icon, in s_prof, in s_status,
        i_view_mode, in s_wk_path, in s_wk_stamp, in s_wk_head, in s_wk_wrapped,
        i_wk_scroll, b_wk_unread, inout l_hits
      );
    } else if i_ev == 2 || i_ev == 22 {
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
      if i_act >= 200 && i_act < 210 {
        i_per_page = calc_per_page(win_height(i_win));
        i_sel_idx = i_page * i_per_page + (i_act - 200);
        if i_sel_idx < str_split_count(s_menu_rows, "\n") {
          s_pick = str_split_at(str_split_at(s_menu_rows, "\n", i_sel_idx), "|", 0);
          load_sae_into_ui(i_win, in s_pick, in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status);
          i_view_mode = 0;
          if i_ev == 22 {
            launch_selected_app(in s_lib_dir, in s_cur_sae, in s_prof, inout s_status);
          }
        }
        win_invalidate(i_win);
      } else if i_act == 20 {
        if i_page > 0 { i_page -= 1; }
        win_invalidate(i_win);
      } else if i_act == 21 {
        i_per_page = calc_per_page(win_height(i_win));
        i_total = str_split_count(s_menu_rows, "\n");
        i_pages = calc_total_pages(i_total, i_per_page);
        if (i_page + 1) < i_pages { i_page += 1; }
        win_invalidate(i_win);
      } else if i_act == 30 {
        if i_view_mode == 1 {
          i_view_mode = 0;
        } else {
          load_weekly_update(in s_lib_dir, inout s_wk_path, inout s_wk_raw, inout s_wk_stamp, inout s_wk_head, inout b_wk_unread);
          s_wk_wrapped = wrap_text_lines(in s_wk_raw, i_wrap_cols);
          mark_weekly_seen(in s_lib_dir, in s_wk_stamp, inout b_wk_unread);
          i_wk_scroll = 0;
          i_view_mode = 1;
        }
        win_invalidate(i_win);
      } else if i_act == 31 {
        i_wk_scroll = 0;
        win_invalidate(i_win);
      } else if i_act == 32 {
        i_wk_scroll -= 4;
        if i_wk_scroll < 0 { i_wk_scroll = 0; }
        win_invalidate(i_win);
      } else if i_act == 33 {
        i_tot_wk_lines = str_split_count(s_wk_wrapped, "\n");
        i_vis_rows = int((win_height(i_win) - 270) / 19);
        if i_vis_rows < 4 { i_vis_rows = 4; }
        i_max_scr = i_tot_wk_lines - i_vis_rows;
        if i_max_scr < 0 { i_max_scr = 0; }
        i_wk_scroll += 4;
        if i_wk_scroll > i_max_scr { i_wk_scroll = i_max_scr; }
        win_invalidate(i_win);
      } else if i_act == 34 {
        load_weekly_update(in s_lib_dir, inout s_wk_path, inout s_wk_raw, inout s_wk_stamp, inout s_wk_head, inout b_wk_unread);
        s_wk_wrapped = wrap_text_lines(in s_wk_raw, i_wrap_cols);
        mark_weekly_seen(in s_lib_dir, in s_wk_stamp, inout b_wk_unread);
        i_wk_scroll = 0;
        win_invalidate(i_win);
      } else if i_act == 35 {
        if str_len(s_wk_raw) > 0 {
          win_copy_clip(i_win, s_wk_raw);
          s_status = "Copied the plain-text Weekly Update message to clipboard.";
        }
        win_invalidate(i_win);
      } else if i_act == 36 {
        i_view_mode = 0;
        win_invalidate(i_win);
      } else if i_act == 1 {
        s_dlg = win_open_sae_dlg(i_win, ".");
        if str_len(s_dlg) > 0 {
          if is_sai_file(in s_dlg) {
            s_inst_res = sae_install_sai(s_dlg, s_lib_dir);
          } else {
            s_inst_res = sae_install_pkg(s_dlg, s_lib_dir);
          }
          cleanup_menu_icons(in s_ico_prefix);
          s_menu_rows = collect_installed_entries(in s_lib_dir, in s_ico_prefix);
          i_per_page = calc_per_page(win_height(i_win));
          if str_contains(s_inst_res, "\"ok\":true") {
            s_pick = json_str(in s_inst_res, "sae");
            sync_selection_after_rescan(
              i_win, in s_menu_rows, i_per_page, in s_pick, inout i_sel_idx, inout i_page,
              in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status
            );
            s_status = "Installed " + path_name(s_cur_sae) + " into library and verified cleanly.";
            i_view_mode = 0;
          } else {
            s_status = "INSTALL BLOCKED: " + json_str(in s_inst_res, "error");
            if str_len(json_str(in s_inst_res, "error")) == 0 { s_status = "INSTALL BLOCKED: " + s_inst_res; }
          }
        }
        win_invalidate(i_win);
      } else if i_act == 3 {
        if str_len(s_cur_sae) > 0 && sae_verify(s_cur_sae) {
          s_runner = resolve_runner_exe(in s_lib_dir);
          if str_len(s_runner) > 0 {
            s_status = "AI Status (" + s_prof + "): " + str_trim(exec_capture(s_runner, "--" + s_prof + "\n--ai-cmd\nstatus\n" + s_cur_sae));
          } else {
            s_status = "AI Status: " + sae_exec_capture_sandboxed(s_cur_sae, s_prof, "status", "");
          }
        } else {
          s_status = "Select a verified installed .sae app first.";
        }
        win_invalidate(i_win);
      } else if i_act == 4 {
        launch_selected_app(in s_lib_dir, in s_cur_sae, in s_prof, inout s_status);
        win_invalidate(i_win);
      } else if i_act == 5 {
        s_prev_sel = s_cur_sae;
        cleanup_menu_icons(in s_ico_prefix);
        s_menu_rows = collect_installed_entries(in s_lib_dir, in s_ico_prefix);
        i_per_page = calc_per_page(win_height(i_win));
        sync_selection_after_rescan(
          i_win, in s_menu_rows, i_per_page, in s_prev_sel, inout i_sel_idx, inout i_page,
          in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status
        );
        load_weekly_update(in s_lib_dir, inout s_wk_path, inout s_wk_raw, inout s_wk_stamp, inout s_wk_head, inout b_wk_unread);
        s_wk_wrapped = wrap_text_lines(in s_wk_raw, i_wrap_cols);
        s_status = "Refreshed library (" + str(str_split_count(s_menu_rows, "\n")) + " apps) and checked weekly advances update.";
        win_invalidate(i_win);
      } else if i_act == 6 {
        if str_len(s_cur_sae) > 0 {
          s_stem = strip_sae_ext(path_name(s_cur_sae));
          if sae_uninstall_pkg(s_stem, s_lib_dir) == 1 {
            cleanup_menu_icons(in s_ico_prefix);
            s_menu_rows = collect_installed_entries(in s_lib_dir, in s_ico_prefix);
            i_per_page = calc_per_page(win_height(i_win));
            sync_selection_after_rescan(
              i_win, in s_menu_rows, i_per_page, "", inout i_sel_idx, inout i_page,
              in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status
            );
            s_status = "Uninstalled " + s_stem + " cleanly.";
          } else {
            s_status = "Failed to uninstall " + s_stem + " (close app if currently running).";
          }
        } else {
          s_status = "Select an installed app to uninstall.";
        }
        win_invalidate(i_win);
      } else if i_act == 10 {
        s_prof = "budget";
        s_status = "Hardware profile set to BUDGET (Eco 40fps+ mode).";
        win_invalidate(i_win);
      } else if i_act == 11 {
        s_prof = "balanced";
        s_status = "Hardware profile set to BALANCED (40fps 600p / 60fps 720p).";
        win_invalidate(i_win);
      } else if i_act == 12 {
        s_prof = "high";
        s_status = "Hardware profile set to HIGH DETAIL (Maximum Quality).";
        win_invalidate(i_win);
      }
    } else if i_ev == 20 || i_ev == 21 {
      i_cx = win_ev_x(i_win);
      if win_width(i_win) < 1000 { i_left_split = 360; } else { i_left_split = 404; }
      if i_cx < i_left_split {
        i_per_page = calc_per_page(win_height(i_win));
        i_total = str_split_count(s_menu_rows, "\n");
        i_pages = calc_total_pages(i_total, i_per_page);
        if i_ev == 20 && i_page > 0 { i_page -= 1; }
        if i_ev == 21 && (i_page + 1) < i_pages { i_page += 1; }
      } else if i_view_mode == 1 {
        i_tot_wk_lines = str_split_count(s_wk_wrapped, "\n");
        i_vis_rows = int((win_height(i_win) - 270) / 19);
        if i_vis_rows < 4 { i_vis_rows = 4; }
        i_max_scr = i_tot_wk_lines - i_vis_rows;
        if i_max_scr < 0 { i_max_scr = 0; }
        if i_ev == 20 { i_wk_scroll -= 3; } else { i_wk_scroll += 3; }
        if i_wk_scroll < 0 { i_wk_scroll = 0; }
        if i_wk_scroll > i_max_scr { i_wk_scroll = i_max_scr; }
      }
      win_invalidate(i_win);
    } else if i_ev == 23 || i_ev == 24 || i_ev == 25 || i_ev == 26 {
      if i_view_mode == 1 {
        i_tot_wk_lines = str_split_count(s_wk_wrapped, "\n");
        i_vis_rows = int((win_height(i_win) - 270) / 19);
        if i_vis_rows < 4 { i_vis_rows = 4; }
        i_max_scr = i_tot_wk_lines - i_vis_rows;
        if i_max_scr < 0 { i_max_scr = 0; }
        if i_ev == 23 { i_wk_scroll -= 1; }
        else if i_ev == 24 { i_wk_scroll += 1; }
        else if i_ev == 25 { i_wk_scroll -= i_vis_rows; }
        else if i_ev == 26 { i_wk_scroll += i_vis_rows; }
        if i_wk_scroll < 0 { i_wk_scroll = 0; }
        if i_wk_scroll > i_max_scr { i_wk_scroll = i_max_scr; }
        win_invalidate(i_win);
      } else if str_len(s_menu_rows) > 0 {
        i_per_page = calc_per_page(win_height(i_win));
        i_total = str_split_count(s_menu_rows, "\n");
        i_pages = calc_total_pages(i_total, i_per_page);
        if i_ev == 23 {
          if i_sel_idx > 0 { i_sel_idx -= 1; }
        } else if i_ev == 24 {
          if (i_sel_idx + 1) < i_total { i_sel_idx += 1; }
        } else if i_ev == 25 {
          i_sel_idx -= i_per_page;
          if i_sel_idx < 0 { i_sel_idx = 0; }
        } else if i_ev == 26 {
          i_sel_idx += i_per_page;
          if i_sel_idx >= i_total { i_sel_idx = i_total - 1; }
        }
        i_page = int(i_sel_idx / i_per_page);
        s_pick = str_split_at(str_split_at(s_menu_rows, "\n", i_sel_idx), "|", 0);
        load_sae_into_ui(i_win, in s_pick, in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status);
        win_invalidate(i_win);
      }
    } else if i_ev == 27 {
      if i_view_mode == 0 {
        launch_selected_app(in s_lib_dir, in s_cur_sae, in s_prof, inout s_status);
        win_invalidate(i_win);
      }
    } else if i_ev == 28 {
      if i_view_mode == 1 {
        i_view_mode = 0;
        win_invalidate(i_win);
      }
    }
  }

  cleanup_menu_icons(in s_ico_prefix);
  if file_exists(s_icon_cache) { remove_file(s_icon_cache); }
  win_destroy(i_win);
  return 0;
}
