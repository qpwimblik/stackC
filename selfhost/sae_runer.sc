// sae_runer.sc — Standalone Offline Sandbox Launcher, Verifier & Clickable .SAE Library Menu
// Strictly zero network access. Scans user/sae_lib/ (and local bundles), verifies SHA-256 + custom icons,
// enforces hardware profiles (budget / balanced / high), and runs apps inside isolated medium/ sandboxes.

@mem(4MB);
@cache(16KB);
@call(16KB);

fn json_str(in s_json, in s_key) -> str {
  s_pat = "\"" + s_key + "\":\"";
  i_pos = str_find(s_json, s_pat, 0);
  if i_pos < 0 { return ""; }
  i_st = i_pos + str_len(s_pat);
  i_end = str_find(s_json, "\"", i_st);
  if i_end <= i_st { return ""; }
  return str_slice(s_json, i_st, i_end);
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
    i_end = str_find(s_json, "\"", i_st + 1);
    if i_end > i_st { return str_slice(s_json, i_st + 1, i_end); }
    return "";
  }
  while @bound(512) (i_end < i_n) {
    i_ch = str_byte(s_json, i_end);
    if i_ch == 44 || i_ch == 125 || i_ch == 93 || i_ch == 32 { break; }
    i_end += 1;
  }
  return str_slice(s_json, i_st, i_end);
}

fn draw_badge(i_win, i_x, i_y, i_w, in s_txt, i_r, i_g, i_b) -> void {
  win_fill_rect(i_win, i_x, i_y, i_w, 26, i_r, i_g, i_b, i_r, i_g, i_b);
  win_draw_text(i_win, s_txt, i_x + 6, i_y + 5, i_w - 12, 18, 248, 250, 252, 1, 1);
}

fn draw_btn(i_win, i_x, i_y, i_w, i_h, in s_lbl, i_r, i_g, i_b, i_br, i_bg, i_bb) -> void {
  win_fill_rect(i_win, i_x, i_y, i_w, i_h, i_r, i_g, i_b, i_br, i_bg, i_bb);
  win_draw_text(i_win, s_lbl, i_x + 4, i_y + 9, i_w - 8, 20, 248, 250, 252, 1, 1);
}

fn append_unique_path(inout s_list, in s_cand) -> void {
  if str_len(s_cand) == 0 { return; }
  if str_contains("\n" + s_list + "\n", "\n" + s_cand + "\n") { return; }
  if str_len(s_list) > 0 { s_list += "\n"; }
  s_list += s_cand;
}

fn collect_menu_entries(in s_lib_dir, in s_ico_prefix) -> str {
  s_paths = sae_lib_scan(s_lib_dir);
  if file_exists("games/zen_hoverkart.sae") { append_unique_path(inout s_paths, "games/zen_hoverkart.sae"); }
  if file_exists("examples/sae_studio.sae") { append_unique_path(inout s_paths, "examples/sae_studio.sae"); }
  if file_exists("zen_hoverkart.sae") { append_unique_path(inout s_paths, "zen_hoverkart.sae"); }
  if file_exists("sae_studio.sae") { append_unique_path(inout s_paths, "sae_studio.sae"); }

  if str_len(s_paths) == 0 { return ""; }
  i_n = str_split_count(s_paths, "\n");
  if i_n > 8 { i_n = 8; }
  s_out = "";
  i_i = 0;
  s_p = ""; s_ins = ""; s_nm = ""; s_ver = ""; s_kind = ""; s_ok = ""; s_ico = "";
  for i_i in 0..i_n {
    s_p = str_split_at(s_paths, "\n", i_i);
    s_ins = sae_inspect(s_p);
    s_ok = json_tok(in s_ins, "valid");
    if s_ok == "true" {
      s_nm = json_str(in s_ins, "name");
      if str_len(s_nm) == 0 { s_nm = path_name(s_p); }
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

fn find_selected_medium_info(in s_lib_dir, in s_sae_path, in s_insp) -> str {
  s_mc = json_tok(in s_insp, "media_count");
  if s_mc == "" { s_mc = "0"; }
  s_stem = str_replace(path_name(s_sae_path), ".sae", "");
  s_par = path_dir(s_sae_path);
  s_med = s_par + "/medium/" + s_stem;
  if str_len(s_par) == 0 { s_med = "medium/" + s_stem; }
  s_files = "";
  if file_exists(s_med) {
    s_files = list_dir(s_med);
    return "Installed Medium (" + s_med + "): " + str_replace(s_files, "\n", ", ");
  }
  s_med_l = s_lib_dir + "/medium/" + s_stem;
  if file_exists(s_med_l) {
    s_files = list_dir(s_med_l);
    return "Library Medium (" + s_med_l + "): " + str_replace(s_files, "\n", ", ");
  }
  if s_mc != "0" {
    return "Embedded Bundle Media: " + s_mc + " verified files (" + json_tok(in s_insp, "media_bytes") + " B)";
  }
  return "Standalone Single-File .SAE (no external medium directory needed)";
}

fn paint_runner_ui(
  i_win,
  in s_lib_dir,
  in s_menu_rows,
  i_sel_idx,
  in s_sae_path,
  in s_insp,
  in s_icon_bmp,
  b_has_icon,
  in s_prof,
  in s_status,
  inout l_hits
) -> void {
  i_w = win_width(i_win);
  i_h = win_height(i_win);
  i_left_w = 380;
  i_rx = 418;
  i_rw = i_w - i_rx - 20;
  i_btn_y = i_h - 62;
  i_prof_y = i_h - 118;
  i_log_h = i_prof_y - 294;

  b_valid = false;
  s_name = "Select an App from the .SAE Menu";
  s_ver = "-";
  s_kind = "-";
  s_sha = "-";
  s_ratio = "1.00";
  s_raw = "0";
  s_stored = "0";
  s_ai_acts = "none";
  s_med_line = "Standalone Offline Sandbox";
  s_vtxt = "UNVERIFIED";
  i_vr = 100; i_vg = 116; i_vb = 139;
  i_pr_r = 30; i_pr_g = 41; i_pr_b = 59;

  i_mcnt = 0; i_mi = 0; i_cy = 108;
  s_row = ""; s_mp = ""; s_mn = ""; s_mv = ""; s_mk = ""; s_mico = ""; s_tag = "";
  i_cr = 18; i_cg = 27; i_cb = 45; i_br = 51; i_bg = 65; i_bb = 85;

  if str_len(s_sae_path) > 0 && str_len(s_insp) > 0 {
    if json_tok(in s_insp, "valid") == "true" {
      b_valid = true;
      s_vtxt = "SHA-256 VERIFIED";
      i_vr = 16; i_vg = 185; i_vb = 129;
      s_name = json_str(in s_insp, "name");
      if str_len(s_name) == 0 { s_name = path_name(s_sae_path); }
      s_ver = json_str(in s_insp, "version");
      s_kind = json_str(in s_insp, "kind");
      s_sha = json_str(in s_insp, "sha256");
      if str_len(s_sha) > 26 { s_sha = str_slice(s_sha, 0, 26) + "..."; }
      s_ratio = json_tok(in s_insp, "ratio");
      s_raw = json_tok(in s_insp, "raw_bytes");
      s_stored = json_tok(in s_insp, "stored_bytes");
      s_ai_acts = json_str(in s_insp, "ai_actions");
      if str_len(s_ai_acts) == 0 { s_ai_acts = "status"; }
      s_med_line = find_selected_medium_info(in s_lib_dir, in s_sae_path, in s_insp);
    } else {
      s_vtxt = "TAMPER / INVALID";
      i_vr = 220; i_vg = 38; i_vb = 38;
      s_name = path_name(s_sae_path);
    }
  }

  l_hits.clear();
  win_begin_paint(i_win);

  // Dark Obsidian Canvas
  win_fill_rect(i_win, 0, 0, i_w, i_h, 11, 15, 25, 11, 15, 25);

  // Top Header Bar
  win_fill_rect(i_win, 0, 0, i_w, 60, 17, 24, 39, 30, 41, 59);
  win_draw_text(i_win, "sae_runer  —  .SAE Library Front-End & Offline Sandbox Runner", 20, 10, i_w - 260, 24, 248, 250, 252, 0, 1);
  win_draw_text(i_win, "Library: " + s_lib_dir + "   |   Zero Network DLLs   |   SLZ1 + SHA-256", 20, 36, i_w - 260, 18, 148, 163, 184, 0, 0);
  draw_badge(i_win, i_w - 216, 17, 196, "OFFLINE SANDBOX LOCKED", 14, 116, 144);

  // Left Panel: Clickable Main .SAE Library Cards
  win_fill_rect(i_win, 20, 72, i_left_w, i_h - 90, 15, 23, 42, 30, 41, 59);
  win_draw_text(i_win, "MAIN .SAE LIBRARY MENU (Click to Load):", 34, 82, i_left_w - 28, 20, 56, 189, 248, 0, 1);

  if str_len(s_menu_rows) > 0 {
    i_mcnt = str_split_count(s_menu_rows, "\n");
    if i_mcnt > 8 { i_mcnt = 8; }
    for i_mi in 0..i_mcnt {
      s_row = str_split_at(s_menu_rows, "\n", i_mi);
      s_mp = str_split_at(s_row, "|", 0);
      s_mn = str_split_at(s_row, "|", 1);
      s_mv = str_split_at(s_row, "|", 2);
      s_mk = str_split_at(s_row, "|", 3);
      s_mico = str_split_at(s_row, "|", 4);
      s_tag = "[BUNDLE]";
      if str_contains(s_mp, "sae_lib") { s_tag = "[INSTALLED]"; }

      i_cy = 108 + i_mi * 66;
      i_cr = 18; i_cg = 27; i_cb = 45; i_br = 51; i_bg = 65; i_bb = 85;
      if i_mi == i_sel_idx || s_mp == s_sae_path {
        i_cr = 23; i_cg = 46; i_cb = 78; i_br = 56; i_bg = 189; i_bb = 248;
      }
      win_fill_rect(i_win, 30, i_cy, i_left_w - 20, 58, i_cr, i_cg, i_cb, i_br, i_bg, i_bb);
      if str_len(s_mico) > 0 && file_exists(s_mico) {
        win_draw_bmp(i_win, s_mico, 38, i_cy + 7, 44, 44);
      } else {
        win_fill_rect(i_win, 38, i_cy + 7, 44, 44, 30, 41, 59, 71, 85, 105);
        win_draw_text(i_win, "SAE", 40, i_cy + 18, 40, 20, 56, 189, 248, 1, 1);
      }
      win_draw_text(i_win, s_mn, 92, i_cy + 8, i_left_w - 94, 20, 248, 250, 252, 0, 1);
      win_draw_text(i_win, "v" + s_mv + "  •  " + s_mk + "  •  " + s_tag, 92, i_cy + 30, i_left_w - 94, 18, 167, 243, 208, 0, 0);
      l_hits.push(30); l_hits.push(i_cy); l_hits.push(i_left_w - 20); l_hits.push(58); l_hits.push(200 + i_mi);
    }
  } else {
    win_draw_text(i_win, "No .sae packages found. Run sae_installer.exe or Open .SAE.", 36, 120, i_left_w - 36, 40, 148, 163, 184, 0, 0);
  }

  // Right Panel Top: Selected App Identity & Icon Card
  win_fill_rect(i_win, i_rx, 72, i_rw, 134, 18, 27, 45, 51, 65, 85);
  win_fill_rect(i_win, i_rx + 14, 92, 80, 80, 15, 23, 42, 71, 85, 105);
  if b_has_icon && str_len(s_icon_bmp) > 0 && file_exists(s_icon_bmp) {
    win_draw_bmp(i_win, s_icon_bmp, i_rx + 22, 100, 64, 64);
  } else {
    win_draw_text(i_win, "SAE", i_rx + 22, 120, 64, 24, 56, 189, 248, 1, 1);
  }

  win_draw_text(i_win, s_name + "  (v" + s_ver + " • " + s_kind + ")", i_rx + 108, 86, i_rw - 290, 22, 248, 250, 252, 0, 1);
  win_draw_text(i_win, "File: " + s_sae_path, i_rx + 108, 112, i_rw - 120, 18, 148, 163, 184, 0, 0);
  win_draw_text(i_win, "SHA-256: " + s_sha + "   |   SLZ1: " + s_stored + "/" + s_raw + " B (" + s_ratio + "x)", i_rx + 108, 134, i_rw - 120, 18, 56, 189, 248, 0, 0);
  win_draw_text(i_win, s_med_line, i_rx + 108, 156, i_rw - 120, 18, 167, 243, 208, 0, 0);
  win_draw_text(i_win, "AI Bridge Actions: " + s_ai_acts, i_rx + 108, 178, i_rw - 120, 16, 203, 213, 225, 0, 0);
  draw_badge(i_win, i_w - 196, 82, 162, s_vtxt, i_vr, i_vg, i_vb);

  // Security Policy Banner
  win_fill_rect(i_win, i_rx, 218, i_rw, 62, 15, 23, 42, 30, 41, 59);
  win_draw_text(i_win, "Strict Security & File Firewall: No ws2_32/wininet/winhttp • Relative medium/ Sandbox Jail", i_rx + 12, 226, i_rw - 24, 18, 251, 191, 36, 0, 1);
  win_draw_text(i_win, "Allowed Media: jpg, png, gif, bmp, svg (XSS/XXE safe), mp4, webm, mp3, wav, mid, txt, dat (SDAT), sqlite", i_rx + 12, 248, i_rw - 24, 18, 167, 243, 208, 0, 0);

  // Console Status Box
  if i_log_h < 80 { i_log_h = 80; }
  win_fill_rect(i_win, i_rx, 290, i_rw, i_log_h, 9, 13, 22, 51, 65, 85);
  win_draw_text(i_win, s_status, i_rx + 12, 302, i_rw - 24, i_log_h - 20, 226, 232, 240, 0, 0);

  // Profile Selector Row
  win_draw_text(i_win, "Hardware Profile:", i_rx, i_prof_y + 9, 136, 20, 203, 213, 225, 0, 1);

  i_pr_r = 30; i_pr_g = 41; i_pr_b = 59;
  if s_prof == "budget" { i_pr_r = 14; i_pr_g = 116; i_pr_b = 144; }
  draw_btn(i_win, i_rx + 142, i_prof_y, 136, 36, "Budget (Eco)", i_pr_r, i_pr_g, i_pr_b, 56, 189, 248);
  l_hits.push(i_rx + 142); l_hits.push(i_prof_y); l_hits.push(136); l_hits.push(36); l_hits.push(10);

  i_pr_r = 30; i_pr_g = 41; i_pr_b = 59;
  if s_prof == "balanced" { i_pr_r = 37; i_pr_g = 99; i_pr_b = 235; }
  draw_btn(i_win, i_rx + 288, i_prof_y, 148, 36, "Balanced (60fps)", i_pr_r, i_pr_g, i_pr_b, 96, 165, 250);
  l_hits.push(i_rx + 288); l_hits.push(i_prof_y); l_hits.push(148); l_hits.push(36); l_hits.push(11);

  i_pr_r = 30; i_pr_g = 41; i_pr_b = 59;
  if s_prof == "high" { i_pr_r = 124; i_pr_g = 58; i_pr_b = 237; }
  draw_btn(i_win, i_rx + 446, i_prof_y, 150, 36, "High (Max Detail)", i_pr_r, i_pr_g, i_pr_b, 167, 139, 250);
  l_hits.push(i_rx + 446); l_hits.push(i_prof_y); l_hits.push(150); l_hits.push(36); l_hits.push(12);

  // Action Buttons
  draw_btn(i_win, i_rx, i_btn_y, 92, 42, "Refresh", 51, 65, 85, 100, 116, 139);
  l_hits.push(i_rx); l_hits.push(i_btn_y); l_hits.push(92); l_hits.push(42); l_hits.push(5);

  draw_btn(i_win, i_rx + 98, i_btn_y, 96, 42, "Open...", 51, 65, 85, 100, 116, 139);
  l_hits.push(i_rx + 98); l_hits.push(i_btn_y); l_hits.push(96); l_hits.push(42); l_hits.push(1);

  draw_btn(i_win, i_rx + 200, i_btn_y, 108, 42, "Install Lib", 30, 64, 175, 59, 130, 246);
  l_hits.push(i_rx + 200); l_hits.push(i_btn_y); l_hits.push(108); l_hits.push(42); l_hits.push(6);

  draw_btn(i_win, i_rx + 314, i_btn_y, 98, 42, "AI Status", 180, 83, 9, 245, 158, 11);
  l_hits.push(i_rx + 314); l_hits.push(i_btn_y); l_hits.push(98); l_hits.push(42); l_hits.push(3);

  if b_valid {
    draw_btn(i_win, i_w - 210, i_btn_y, 190, 42, "Launch Safe Offline", 5, 150, 105, 52, 211, 153);
  } else {
    draw_btn(i_win, i_w - 210, i_btn_y, 190, 42, "Verify & Launch", 71, 85, 105, 100, 116, 139);
  }
  l_hits.push(i_w - 210); l_hits.push(i_btn_y); l_hits.push(190); l_hits.push(42); l_hits.push(4);

  win_end_paint(i_win);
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
  s_cur_sae = s_path;
  s_insp = sae_inspect(s_cur_sae);
  b_has_icon = false;
  if json_tok(in s_insp, "valid") == "true" {
    i_ex = sae_extract_icon(s_cur_sae, s_icon_cache);
    if i_ex == 1 {
      b_has_icon = true;
      win_set_icon_bmp(i_win, s_icon_cache);
    }
    win_set_title(i_win, "sae_runer — " + path_name(s_cur_sae));
    s_status = "Verified " + s_cur_sae + " cleanly. Ready for isolated offline execution.";
  } else {
    win_set_title(i_win, "sae_runer — INVALID PACKAGE");
    s_status = "BLOCKED: " + s_insp;
  }
}

fn cleanup_menu_icons(in s_ico_prefix) -> void {
  i_i = 0;
  s_p = "";
  for i_i in 0..8 {
    s_p = s_ico_prefix + "_" + str(i_i) + ".bmp";
    if file_exists(s_p) { remove_file(s_p); }
  }
}

fn run_smoke_test() -> i64 {
  l_hits[128] = [];
  s_lib = sae_lib_dir();
  i_win = win_create("sae_runer Smoke", 1080, 680, true);
  if i_win < 0 {
    print("SAE RUNER SMOKE FAIL: win_create");
    return 1;
  }
  win_set_canvas_mode(i_win);
  paint_runner_ui(
    i_win, in s_lib, "", -1, "", "", "", false, "budget",
    "Smoke checking clickable library UI + SHA-256 tamper rejection...",
    inout l_hits
  );
  s_bad = temp_dir() + "/sae_smoke_bad_" + str(pid()) + ".sae";
  write_file(s_bad, "NOT_A_VALID_SAE_CONTAINER_DATA");
  b_ok_bad = sae_verify(s_bad);
  remove_file(s_bad);
  win_destroy(i_win);
  if b_ok_bad {
    print("SAE RUNER SMOKE FAIL: accepted corrupt container");
    return 1;
  }
  print("SAE RUNER SMOKE TEST OK");
  return 0;
}

fn print_usage() -> void {
  print("sae_runer — Safe Offline Standalone Executable (.sae) Runner & Library Menu");
  print("Usage:");
  print("  sae_runer.exe                                  Open Clickable .SAE Library Menu");
  print("  sae_runer.exe --menu [--lib-dir <dir>]         Open Library Menu scoped to <dir>");
  print("  sae_runer.exe --gui [app.sae]                  Open UI preloaded with app.sae");
  print("  sae_runer.exe --verify <app.sae>               Verify SHA-256 & container header");
  print("  sae_runer.exe --info <app.sae>                 Print container, icon, & media JSON");
  print("  sae_runer.exe --ai-cmd <cmd> [--budget|--balanced|--high] <app.sae>");
  print("  sae_runer.exe [--budget|--balanced|--high] <app.sae> [-- <extra...>]");
  print("  sae_runer.exe --smoke-test                     Headless launcher verification");
}

fn main() -> i64 {
  i_argc = args_len();
  if i_argc > 1 { win_attach_console(); }

  b_smoke = false;
  b_help = false;
  b_verify = false;
  b_info = false;
  b_gui = false;
  b_menu = false;
  b_after_dash = false;
  s_prof = "balanced";
  s_lib_dir = sae_lib_dir();
  s_ai_cmd = "";
  s_sae_file = "";
  s_extra = "";
  s_ag = "";
  i_i = 1;

  while @bound(256) (i_i < i_argc) {
    s_ag = arg_at(i_i);
    if b_after_dash {
      if str_len(s_extra) > 0 { s_extra += "\n"; }
      s_extra += s_ag;
    } else if s_ag == "--" {
      b_after_dash = true;
    } else if s_ag == "--smoke-test" {
      b_smoke = true;
    } else if s_ag == "--help" || s_ag == "-h" {
      b_help = true;
    } else if s_ag == "--verify" {
      b_verify = true;
    } else if s_ag == "--info" {
      b_info = true;
    } else if s_ag == "--gui" {
      b_gui = true;
    } else if s_ag == "--menu" {
      b_menu = true;
    } else if s_ag == "--lib-dir" && (i_i + 1) < i_argc {
      i_i += 1;
      s_lib_dir = arg_at(i_i);
    } else if s_ag == "--budget" {
      s_prof = "budget";
    } else if s_ag == "--balanced" {
      s_prof = "balanced";
    } else if s_ag == "--high" {
      s_prof = "high";
    } else if s_ag == "--ai-cmd" && (i_i + 1) < i_argc {
      i_i += 1;
      s_ai_cmd = arg_at(i_i);
    } else if str_len(s_sae_file) == 0 {
      s_sae_file = s_ag;
    } else {
      if str_len(s_extra) > 0 { s_extra += "\n"; }
      s_extra += s_ag;
    }
    i_i += 1;
  }

  if b_smoke { return run_smoke_test(); }
  if b_help { print_usage(); return 0; }

  s_insp = "";
  s_sha = "";
  s_cap = "";
  i_rc = 0;

  if b_info {
    if str_len(s_sae_file) == 0 { print("{\"valid\":false,\"error\":\"missing .sae path\"}"); return 2; }
    s_insp = sae_inspect(s_sae_file);
    print(s_insp);
    if json_tok(in s_insp, "valid") == "true" { return 0; }
    return 2;
  }

  if b_verify {
    if str_len(s_sae_file) == 0 { print("VERIFY FAIL: missing .sae path"); return 2; }
    if sae_verify(s_sae_file) {
      s_insp = sae_inspect(s_sae_file);
      s_sha = json_str(in s_insp, "sha256");
      print("VERIFY OK: " + s_sae_file + " (sha256=" + s_sha + ")");
      return 0;
    }
    print("VERIFY FAIL: " + s_sae_file);
    return 2;
  }

  if str_len(s_ai_cmd) > 0 {
    if str_len(s_sae_file) == 0 { print("ERR: missing .sae path"); return 2; }
    if !sae_verify(s_sae_file) { print("ERR: SAE SHA-256 verification failed: " + s_sae_file); return 2; }
    s_cap = sae_exec_capture_sandboxed(s_sae_file, s_prof, s_ai_cmd, s_extra);
    print(s_cap);
    return 0;
  }

  if !b_gui && !b_menu && str_len(s_sae_file) > 0 {
    if !sae_verify(s_sae_file) {
      print("BLOCKED: SAE SHA-256 or format verification failed: " + s_sae_file);
      return 2;
    }
    i_rc = sae_exec_sandboxed(s_sae_file, s_prof, "", s_extra);
    return i_rc;
  }

  // Interactive Clickable .SAE Library Front-End UI
  i_win = win_create("sae_runer — .SAE Library & Offline Sandbox Launcher", 1080, 680, false);
  if i_win < 0 { return 1; }
  win_set_canvas_mode(i_win);

  s_ico_prefix = temp_dir() + "/sae_menu_ico_" + str(pid());
  s_menu_rows = collect_menu_entries(in s_lib_dir, in s_ico_prefix);
  s_cur_sae = "";
  s_reverify = "";
  s_icon_cache = temp_dir() + "/sae_runer_icon_" + str(pid()) + ".bmp";
  b_has_icon = false;
  i_sel_idx = -1;
  s_status = "Click any .sae card on the left Library Menu to inspect SHA-256, medium/ assets, and launch safely offline.";
  l_hits[128] = [];
  s_first_row = "";

  if str_len(s_sae_file) > 0 {
    load_sae_into_ui(i_win, in s_sae_file, in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status);
  } else if str_len(s_menu_rows) > 0 {
    i_sel_idx = 0;
    s_first_row = str_split_at(str_split_at(s_menu_rows, "\n", 0), "|", 0);
    load_sae_into_ui(i_win, in s_first_row, in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status);
  }
  paint_runner_ui(i_win, in s_lib_dir, in s_menu_rows, i_sel_idx, in s_cur_sae, in s_insp, in s_icon_cache, b_has_icon, in s_prof, in s_status, inout l_hits);

  i_running = 1;
  i_ev = 0;
  i_cx = 0; i_cy = 0; i_hi = 0; i_act = -1;
  i_hx = 0; i_hy = 0; i_hw = 0; i_hh = 0;
  s_dlg = ""; s_pick = ""; s_inst_res = "";

  while @bound(100000000) (i_running == 1) {
    i_ev = win_poll_event(i_win);
    if i_ev == 0 {
      i_running = 0;
    } else if i_ev == 1 || i_ev == 9 {
      paint_runner_ui(i_win, in s_lib_dir, in s_menu_rows, i_sel_idx, in s_cur_sae, in s_insp, in s_icon_cache, b_has_icon, in s_prof, in s_status, inout l_hits);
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
      if i_act >= 200 && i_act < 208 {
        i_sel_idx = i_act - 200;
        if i_sel_idx < str_split_count(s_menu_rows, "\n") {
          s_pick = str_split_at(str_split_at(s_menu_rows, "\n", i_sel_idx), "|", 0);
          load_sae_into_ui(i_win, in s_pick, in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status);
        }
        win_invalidate(i_win);
      } else if i_act == 1 {
        s_dlg = win_open_sae_dlg(i_win, s_lib_dir);
        if str_len(s_dlg) > 0 {
          i_sel_idx = -1;
          load_sae_into_ui(i_win, in s_dlg, in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status);
        }
        win_invalidate(i_win);
      } else if i_act == 2 {
        if str_len(s_cur_sae) > 0 {
          s_reverify = s_cur_sae;
          load_sae_into_ui(i_win, in s_reverify, in s_icon_cache, inout s_cur_sae, inout s_insp, inout b_has_icon, inout s_status);
        } else {
          s_status = "Select or open a .sae package first to run SHA-256 verification.";
        }
        win_invalidate(i_win);
      } else if i_act == 3 {
        if str_len(s_cur_sae) > 0 && sae_verify(s_cur_sae) {
          s_status = "AI Status (" + s_prof + "): " + sae_exec_capture_sandboxed(s_cur_sae, s_prof, "status", "");
        } else {
          s_status = "Cannot query AI Status: select and verify a valid .sae package first.";
        }
        win_invalidate(i_win);
      } else if i_act == 4 {
        if str_len(s_cur_sae) > 0 && sae_verify(s_sae_path_or(in s_cur_sae)) {
          i_rc = sae_exec_sandboxed(s_cur_sae, s_prof, "", "");
          s_status = "Completed offline sandbox run (profile=" + s_prof + ", exit=" + str(i_rc) + ").";
        } else {
          s_status = "REFUSED: SHA-256 verification failed or no .sae package selected.";
        }
        win_invalidate(i_win);
      } else if i_act == 5 {
        cleanup_menu_icons(in s_ico_prefix);
        s_menu_rows = collect_menu_entries(in s_lib_dir, in s_ico_prefix);
        s_status = "Refreshed .SAE Library Menu from " + s_lib_dir;
        win_invalidate(i_win);
      } else if i_act == 6 {
        if str_len(s_cur_sae) > 0 && sae_verify(s_cur_sae) {
          s_inst_res = sae_install_pkg(s_cur_sae, s_lib_dir);
          cleanup_menu_icons(in s_ico_prefix);
          s_menu_rows = collect_menu_entries(in s_lib_dir, in s_ico_prefix);
          s_status = "Installed to library: " + s_inst_res;
        } else {
          s_status = "Select a valid .sae bundle before installing.";
        }
        win_invalidate(i_win);
      } else if i_act == 10 {
        s_prof = "budget";
        s_status = "Hardware profile switched to BUDGET (eco cache/detail mode).";
        win_invalidate(i_win);
      } else if i_act == 11 {
        s_prof = "balanced";
        s_status = "Hardware profile switched to BALANCED (60fps target).";
        win_invalidate(i_win);
      } else if i_act == 12 {
        s_prof = "high";
        s_status = "Hardware profile switched to HIGH (maximum fidelity).";
        win_invalidate(i_win);
      }
    }
  }

  cleanup_menu_icons(in s_ico_prefix);
  if b_has_icon && file_exists(s_icon_cache) { remove_file(s_icon_cache); }
  win_destroy(i_win);
  return 0;
}

fn s_sae_path_or(in s_p) -> str { return s_p; }
