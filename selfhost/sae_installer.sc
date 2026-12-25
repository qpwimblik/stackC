// sae_installer.sc — System-Only Installer for sae_runner.exe & sae_runner_front_end.exe
// Installs ONLY the SAE Runner system into user/sae_lib/medium/base_exs/ (NOT games/apps).
// Optionally registers .sae / .sai file associations and adds SAE Front-End to Windows Start Menu.

@mem(4MB);
@cache(16KB);
@call(16KB);

fn draw_btn(i_win, i_x, i_y, i_w, i_h, in s_lbl, i_r, i_g, i_b, i_br, i_bg, i_bb) -> void {
  win_fill_rect(i_win, i_x, i_y, i_w, i_h, i_r, i_g, i_b, i_br, i_bg, i_bb);
  win_draw_text(i_win, s_lbl, i_x + 4, i_y + 9, i_w - 8, 20, 248, 250, 252, 1, 1);
}

fn draw_chk(i_win, i_x, i_y, i_w, in s_lbl, b_on, i_hit_id, inout l_hits) -> void {
  if b_on {
    win_fill_rect(i_win, i_x, i_y, i_w, 34, 15, 38, 60, 56, 189, 248);
    win_fill_rect(i_win, i_x + 10, i_y + 7, 20, 20, 5, 150, 105, 52, 211, 153);
    win_draw_text(i_win, "X", i_x + 11, i_y + 7, 18, 20, 248, 250, 252, 1, 1);
  } else {
    win_fill_rect(i_win, i_x, i_y, i_w, 34, 15, 23, 42, 71, 85, 105);
    win_fill_rect(i_win, i_x + 10, i_y + 7, 20, 20, 15, 23, 42, 100, 116, 139);
  }
  win_draw_text(i_win, s_lbl, i_x + 40, i_y + 7, i_w - 48, 20, 241, 245, 249, 0, 1);
  l_hits.push(i_x); l_hits.push(i_y); l_hits.push(i_w); l_hits.push(34); l_hits.push(i_hit_id);
}

fn paint_sys_installer(
  i_win,
  in s_lib,
  in s_base_exs,
  b_start_menu,
  b_assoc,
  b_installed_ok,
  in s_status,
  inout l_hits
) -> void {
  i_w = win_width(i_win);
  i_h = win_height(i_win);
  i_cw = i_w - 48;
  i_btn_y = i_h - 64;
  s_runner_p = s_base_exs + "/sae_runner.exe";
  s_front_p = s_base_exs + "/sae_runner_front_end.exe";
  s_top_p = s_base_exs + "/sc_top_runs.exe";
  s_st_runner = "[MISSING — build first]";
  s_st_front = "[MISSING — build first]";
  s_st_top = "[OPTIONAL — not found]";

  if file_exists(s_runner_p) { s_st_runner = "[INSTALLED]"; }
  else if file_exists(exe_dir() + "/sae_runner.exe") || file_exists("sae_runner.exe") { s_st_runner = "[READY TO INSTALL]"; }

  if file_exists(s_front_p) { s_st_front = "[INSTALLED]"; }
  else if file_exists(exe_dir() + "/sae_runner_front_end.exe") || file_exists("sae_runner_front_end.exe") { s_st_front = "[READY TO INSTALL]"; }

  if file_exists(s_top_p) || file_exists(exe_dir() + "/sc_top_runs.exe") || file_exists("sc_top_runs.exe") {
    s_st_top = "[READY / INSTALLED]";
  }

  l_hits.clear();
  win_begin_paint(i_win);
  win_fill_rect(i_win, 0, 0, i_w, i_h, 11, 15, 25, 11, 15, 25);

  // Header
  win_fill_rect(i_win, 0, 0, i_w, 64, 17, 24, 39, 30, 41, 59);
  win_draw_text(i_win, "sae_installer  —  SAE Runner System Setup", 24, 10, i_w - 230, 24, 248, 250, 252, 0, 1);
  win_draw_text(i_win, "Installs ONLY sae_runner & sae_runner_front_end into user/sae_lib/medium/base_exs/", 24, 38, i_w - 230, 18, 56, 189, 248, 0, 0);
  if b_installed_ok {
    win_fill_rect(i_win, i_w - 196, 18, 172, 28, 5, 150, 105, 5, 150, 105);
    win_draw_text(i_win, "SYSTEM READY", i_w - 190, 24, 160, 18, 248, 250, 252, 1, 1);
  } else {
    win_fill_rect(i_win, i_w - 196, 18, 172, 28, 37, 99, 235, 37, 99, 235);
    win_draw_text(i_win, "SETUP WIZARD", i_w - 190, 24, 160, 18, 248, 250, 252, 1, 1);
  }

  // Destination Paths & Payload Status
  win_fill_rect(i_win, 24, 80, i_cw, 172, 18, 27, 45, 51, 65, 85);
  win_draw_text(i_win, "System Install Layout (Pure Runtime Components — Games/Apps Install Separately via .SAI):", 38, 92, i_cw - 28, 20, 56, 189, 248, 0, 1);
  win_draw_text(i_win, "Library Root     : " + s_lib, 38, 120, i_cw - 28, 18, 226, 232, 240, 0, 0);
  win_draw_text(i_win, "Base Executables : " + s_base_exs, 38, 144, i_cw - 28, 18, 167, 243, 208, 0, 0);
  win_draw_text(i_win, "  1. sae_runner.exe             " + s_st_runner + "   (.sai Installer + .sae Offline Runner)", 38, 172, i_cw - 28, 18, 248, 250, 252, 0, 0);
  win_draw_text(i_win, "  2. sae_runner_front_end.exe   " + s_st_front + "   (Installed .SAE Library Launcher UI)", 38, 196, i_cw - 28, 18, 248, 250, 252, 0, 0);
  win_draw_text(i_win, "  3. sc_top_runs.exe            " + s_st_top + "   (Low-Token Batch AI Tool)", 38, 220, i_cw - 28, 18, 203, 213, 225, 0, 0);

  // Interactive Checkboxes for Start Menu & File Associations
  win_fill_rect(i_win, 24, 266, i_cw, 114, 15, 23, 42, 51, 65, 85);
  win_draw_text(i_win, "System Integration Options (Click to Toggle):", 38, 276, i_cw - 28, 20, 251, 191, 36, 0, 1);
  draw_chk(i_win, 38, 302, i_cw - 28, "Add 'SAE Library Front-End' (sae_runner_front_end.exe) to Windows Start Menu", b_start_menu, 10, inout l_hits);
  draw_chk(i_win, 38, 340, i_cw - 28, "Set sae_runner.exe as default handler for both .sae and .sai files (HKCU)", b_assoc, 11, inout l_hits);

  // Log Bar
  win_fill_rect(i_win, 24, 394, i_cw, 74, 9, 13, 22, 51, 65, 85);
  win_draw_text(i_win, s_status, 36, 406, i_cw - 24, 52, 226, 232, 240, 0, 0);

  // Action Buttons
  draw_btn(i_win, 24, i_btn_y, 260, 42, "Install SAE Runner System", 5, 150, 105, 52, 211, 153);
  l_hits.push(24); l_hits.push(i_btn_y); l_hits.push(260); l_hits.push(42); l_hits.push(1);

  draw_btn(i_win, 300, i_btn_y, 220, 42, "Open Front-End Menu", 37, 99, 235, 96, 165, 250);
  l_hits.push(300); l_hits.push(i_btn_y); l_hits.push(220); l_hits.push(42); l_hits.push(2);

  draw_btn(i_win, i_w - 160, i_btn_y, 136, 42, "Close", 51, 65, 85, 100, 116, 139);
  l_hits.push(i_w - 160); l_hits.push(i_btn_y); l_hits.push(136); l_hits.push(42); l_hits.push(3);

  win_end_paint(i_win);
}

fn run_smoke_test() -> i64 {
  l_hits[64] = [];
  s_stage = temp_dir() + "/sae_sys_inst_smoke_" + str(pid());
  s_be = sae_base_exs_dir(s_stage);
  i_win = win_create("sae_installer Smoke", 860, 560, true);
  if i_win < 0 {
    print("SAE INSTALLER SMOKE FAIL: win_create");
    return 1;
  }
  win_set_canvas_mode(i_win);
  paint_sys_installer(
    i_win, in s_stage, in s_be, true, true, false,
    "System installer smoke painting...", inout l_hits
  );
  win_destroy(i_win);

  s_res = sae_install_runner_system(".", s_stage, 0, 0);
  if file_exists("sae_runner.exe") && file_exists("sae_runner_front_end.exe") {
    if !str_contains(s_res, "\"ok\":true") || !file_exists(s_be + "/sae_runner.exe") || !file_exists(s_be + "/sae_runner_front_end.exe") {
      print("SAE INSTALLER SMOKE FAIL: " + s_res);
      return 1;
    }
  }
  print("SAE INSTALLER SMOKE TEST OK");
  return 0;
}

fn print_usage() -> void {
  print("sae_installer — System Setup for sae_runner.exe & sae_runner_front_end.exe");
  print("Installs ONLY the SAE Runner runtime into user/sae_lib/medium/base_exs/ (no games/apps).");
  print("Usage:");
  print("  sae_installer.exe                                         Open GUI Setup Wizard");
  print("  sae_installer.exe --install [--lib-dir D] [--start-menu] [--no-system]");
  print("  sae_installer.exe --smoke-test                            Headless setup self-check");
}

fn main() -> i64 {
  i_argc = args_len();
  if i_argc > 1 { win_attach_console(); }

  b_smoke = false;
  b_help = false;
  b_install = false;
  b_start_menu = true;
  b_assoc = true;
  s_lib = sae_lib_dir();
  s_src = ".";
  s_ag = "";
  i_i = 1;

  while @bound(128) (i_i < i_argc) {
    s_ag = arg_at(i_i);
    if s_ag == "--smoke-test" {
      b_smoke = true;
    } else if s_ag == "--help" || s_ag == "-h" {
      b_help = true;
    } else if s_ag == "--install" {
      b_install = true;
    } else if s_ag == "--start-menu" {
      b_start_menu = true;
    } else if s_ag == "--no-start-menu" {
      b_start_menu = false;
    } else if s_ag == "--assoc" {
      b_assoc = true;
    } else if s_ag == "--no-assoc" {
      b_assoc = false;
    } else if s_ag == "--no-system" {
      b_start_menu = false;
      b_assoc = false;
    } else if s_ag == "--lib-dir" && (i_i + 1) < i_argc {
      i_i += 1;
      s_lib = arg_at(i_i);
    } else if s_ag == "--src-dir" && (i_i + 1) < i_argc {
      i_i += 1;
      s_src = arg_at(i_i);
    }
    i_i += 1;
  }

  if b_smoke { return run_smoke_test(); }
  if b_help { print_usage(); return 0; }

  i_sm = 0; i_as = 0;
  s_res = "";
  if b_install {
    if b_start_menu { i_sm = 1; }
    if b_assoc { i_as = 1; }
    s_res = sae_install_runner_system(s_src, s_lib, i_sm, i_as);
    print(s_res);
    if str_contains(s_res, "\"ok\":true") { return 0; }
    return 1;
  }

  // Interactive Setup Wizard
  s_base_exs = sae_base_exs_dir(s_lib);
  b_done = file_exists(s_base_exs + "/sae_runner.exe") && file_exists(s_base_exs + "/sae_runner_front_end.exe");
  s_status = "Ready to install sae_runner.exe and sae_runner_front_end.exe to " + s_base_exs;
  l_hits[64] = [];

  i_win = win_create("sae_installer — SAE Runner System Setup", 860, 560, false);
  if i_win < 0 { return 1; }
  win_set_canvas_mode(i_win);
  paint_sys_installer(i_win, in s_lib, in s_base_exs, b_start_menu, b_assoc, b_done, in s_status, inout l_hits);

  i_running = 1; i_ev = 0; i_cx = 0; i_cy = 0; i_hi = 0; i_act = -1;
  i_hx = 0; i_hy = 0; i_hw = 0; i_hh = 0;
  s_fe = "";

  while @bound(100000000) (i_running == 1) {
    i_ev = win_poll_event(i_win);
    if i_ev == 0 {
      i_running = 0;
    } else if i_ev == 1 || i_ev == 9 {
      paint_sys_installer(i_win, in s_lib, in s_base_exs, b_start_menu, b_assoc, b_done, in s_status, inout l_hits);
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
        b_start_menu = !b_start_menu;
        win_invalidate(i_win);
      } else if i_act == 11 {
        b_assoc = !b_assoc;
        win_invalidate(i_win);
      } else if i_act == 1 {
        i_sm = 0; i_as = 0;
        if b_start_menu { i_sm = 1; }
        if b_assoc { i_as = 1; }
        s_res = sae_install_runner_system(s_src, s_lib, i_sm, i_as);
        if str_contains(s_res, "\"ok\":true") {
          b_done = true;
          s_status = "Installed runner system cleanly into " + s_base_exs + ". Run .sai installers with sae_runner.exe!";
        } else {
          s_status = "INSTALL ERROR: " + s_res;
        }
        win_invalidate(i_win);
      } else if i_act == 2 {
        s_fe = s_base_exs + "/sae_runner_front_end.exe";
        if !file_exists(s_fe) { s_fe = exe_dir() + "/sae_runner_front_end.exe"; }
        if !file_exists(s_fe) { s_fe = "sae_runner_front_end.exe"; }
        if file_exists(s_fe) {
          exec_cmd(s_fe, "--lib-dir\n" + s_lib);
        } else {
          s_status = "Install SAE Runner System first to place sae_runner_front_end.exe in base_exs/.";
        }
        win_invalidate(i_win);
      } else if i_act == 3 {
        i_running = 0;
      }
    }
  }

  win_destroy(i_win);
  return 0;
}
