// 20_practical_task_ledger.sc — Interactive Offline SQLite Task & Budget Ledger App
// Exercises SQLite WHERE (AND/OR/LIKE), COUNT(*)/SUM/AVG aggregates, text input typing,
// clickable filters, wheel scroll, clipboard export, and SHA-256 ledger integrity.

@app(name: "Practical Task Ledger", version: "1.0", kind: "app", ai_actions: "smoke,status,sqlite");
@sandbox(offline, strict_files);
@mem(12MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(6MB);
@stack work(1MB, cache: 16KB);

include "std/media" as md;
include "std/appkit" as ui;
include "std/compress" as cp;

@components {
  md: +[db_exec, db_query];
  ui: +[hud_card, hud_button, hud_bar, hud_badge, fmt_fixed2];
  cp: +[hash_sha256];
}

@gpu(16, 16) @budget(mem: 64KB, cache: 4KB, call: 4KB)
functio render_ledger_bg(in i_gx, in i_gy, out g_fb, in l_cfg) -> void {
  f_v = float(i_gy) / max(l_cfg[1], 1.0);
  f_stripe = select((i_gy % 44) < 22, 0.008, 0.0);
  w_c = vec3(0.036, 0.052, 0.088) + vec3(0.010, 0.018, 0.032) * (1.0 - f_v) + vec3(f_stripe, f_stripe, f_stripe * 1.4);
  g_fb.set(i_gx, i_gy, rgba(w_c.x, w_c.y, w_c.z, 1.0));
}

fn seed_ledger_db(in s_db) -> void {
  md.db_exec(in s_db, in "CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY, title TEXT, status TEXT, priority INTEGER, amount INTEGER)");
  s_cnt_q = md.db_query(in s_db, in "SELECT COUNT(*) FROM tasks");
  if str_contains(s_cnt_q, "\"COUNT(*)\":\"0\"") {
    md.db_exec(in s_db, in "INSERT INTO tasks (id, title, status, priority, amount) VALUES (1, 'GPU shader denoise cache', 'DONE', 3, 240)");
    md.db_exec(in s_db, in "INSERT INTO tasks (id, title, status, priority, amount) VALUES (2, 'RK4 pendulum slider UI', 'DONE', 2, 180)");
    md.db_exec(in s_db, in "INSERT INTO tasks (id, title, status, priority, amount) VALUES (3, 'Offline SQLite LIKE audit', 'OPEN', 3, 320)");
    md.db_exec(in s_db, in "INSERT INTO tasks (id, title, status, priority, amount) VALUES (4, '1080p DPI HUD pass', 'OPEN', 3, 410)");
    md.db_exec(in s_db, in "INSERT INTO tasks (id, title, status, priority, amount) VALUES (5, 'VM math clamp parity', 'DONE', 1, 150)");
    md.db_exec(in s_db, in "INSERT INTO tasks (id, title, status, priority, amount) VALUES (6, 'D2C-1 compiler wave pass', 'OPEN', 2, 290)");
  }
}

fn sanitize_like_term(in s_raw) -> str {
  s_a = str_replace(s_raw, "'", "");
  s_b = str_replace(s_a, ";", "");
  return str_trim(s_b);
}

fn query_ledger_rows(in s_db, in i_filter, in s_search) -> str {
  s_q = sanitize_like_term(in s_search);
  s_where = "";
  if i_filter == 1 { s_where = "status = 'OPEN'"; }
  else if i_filter == 2 { s_where = "status = 'DONE'"; }
  else if i_filter == 3 { s_where = "priority >= 3 AND status = 'OPEN'"; }

  if str_len(s_q) > 0 {
    if str_len(s_where) > 0 { s_where = s_where + " AND title LIKE '%" + s_q + "%'"; }
    else { s_where = "title LIKE '%" + s_q + "%'"; }
  }
  if str_len(s_where) > 0 {
    return md.db_query(in s_db, in "SELECT id, title, status, priority, amount FROM tasks WHERE " + s_where + " ORDER BY priority DESC");
  }
  return md.db_query(in s_db, in "SELECT id, title, status, priority, amount FROM tasks ORDER BY id ASC");
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"Offline Task & Budget Ledger\",\"version\":\"1.0\",\"kind\":\"app\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"Offline Task & Budget Ledger\",\"version\":\"1.0\",\"sqlite\":true,\"sha256\":true,\"offline\":true}");
    return 0;
  }
  b_smoke = (args_len() >= 2 && arg_at(1) == "--smoke") || s_ai == "smoke";
  i_rw = 640;
  i_rh = 360;
  g_fb @stack(fb) = img(i_rw, i_rh);

  l_cfg[8] @stack(work) = [];
  l_cfg.push(float(i_rw));
  l_cfg.push(float(i_rh));
  dispatch(render_ledger_bg, i_rw, i_rh, out g_fb, in l_cfg);

  i_win = game_create("stackC Offline SQLite Task & Budget Ledger [1280x720]", 1280, 720, b_smoke);
  b_headless = b_smoke || (i_win < 0) || (game_gpu_info(i_win) == "VM Headless");
  s_db = select(b_headless, "target/task_ledger_smoke_" + str(pid()) + ".sqlite", "target/task_ledger.sqlite");
  if b_headless && file_exists(s_db) { remove_file(s_db); }

  seed_ledger_db(in s_db);
  s_rows_all = query_ledger_rows(in s_db, in 0, in "");
  s_rows_hi = query_ledger_rows(in s_db, in 3, in "LIKE");
  s_agg_all = md.db_query(in s_db, in "SELECT COUNT(*), SUM(amount), AVG(amount) FROM tasks");
  s_agg_open = md.db_query(in s_db, in "SELECT COUNT(*), SUM(amount) FROM tasks WHERE status = 'OPEN'");
  s_hash = cp.hash_sha256(in s_rows_all + s_agg_all);

  if !b_headless {
    i_filter = 0;
    s_search = "";
    i_scroll = 0;
    s_cur_rows = s_rows_all;
    s_clip_note = "Type to filter titles | Wheel: Scroll | COPY REPORT: Export";
    while @bound(36000) (game_poll(i_win) == 1) {
      if game_key_down(27) { break; }
      s_typed = game_text_input(i_win);
      if str_len(s_typed) > 0 {
        i_tlen = str_len(s_typed);
        for i_k in 0..i_tlen {
          i_ch = str_byte(s_typed, i_k);
          if i_ch == 8 {
            i_slen = str_len(s_search);
            if i_slen > 0 { s_search = str_slice(s_search, 0, i_slen - 1); }
          } else if i_ch >= 32 && i_ch <= 126 && str_len(s_search) < 28 {
            s_search = s_search + str_from_byte(i_ch);
          }
        }
        s_cur_rows = query_ledger_rows(in s_db, in i_filter, in s_search);
        i_scroll = 0;
      }

      i_mx = game_mouse_x(i_win);
      i_my = game_mouse_y(i_win);
      i_cx = game_mouse_click_x(i_win);
      i_cy = game_mouse_click_y(i_win);
      i_wh = game_mouse_wheel(i_win);
      if i_wh != 0 {
        i_scroll = i_scroll - i_wh;
        if i_scroll < 0 { i_scroll = 0; }
        if i_scroll > 5 { i_scroll = 5; }
      }

      game_hud_begin(i_win);
      game_hud_rect(i_win, 0, 0, 1280, 68, 12, 18, 32, 230);
      game_hud_text(i_win, "TASK & BUDGET LEDGER [OFFLINE SQLITE]", 24, 22, 236, 246, 255, 2);

      if ui.hud_button(in i_win, in 460, in 14, in 105, in 40, in "ALL", in i_filter == 0, in 80, in 190, in 255, in i_mx, in i_my, in i_cx, in i_cy) { i_filter = 0; s_cur_rows = query_ledger_rows(in s_db, in i_filter, in s_search); i_scroll = 0; }
      if ui.hud_button(in i_win, in 575, in 14, in 105, in 40, in "OPEN", in i_filter == 1, in 255, in 175, in 75, in i_mx, in i_my, in i_cx, in i_cy) { i_filter = 1; s_cur_rows = query_ledger_rows(in s_db, in i_filter, in s_search); i_scroll = 0; }
      if ui.hud_button(in i_win, in 690, in 14, in 105, in 40, in "DONE", in i_filter == 2, in 95, in 225, in 165, in i_mx, in i_my, in i_cx, in i_cy) { i_filter = 2; s_cur_rows = query_ledger_rows(in s_db, in i_filter, in s_search); i_scroll = 0; }
      if ui.hud_button(in i_win, in 805, in 14, in 135, in 40, in "HIGH OPEN", in i_filter == 3, in 245, in 110, in 130, in i_mx, in i_my, in i_cx, in i_cy) { i_filter = 3; s_cur_rows = query_ledger_rows(in s_db, in i_filter, in s_search); i_scroll = 0; }
      if ui.hud_button(in i_win, in 952, in 14, in 170, in 40, in "COPY REPORT", in false, in 185, in 130, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
        game_clipboard_set(s_agg_open + "\n" + s_cur_rows + "\nsha256=" + s_hash);
        s_clip_note = "Exported ledger report & SHA-256 to clipboard!";
      }
      ui.hud_badge(in i_win, in 1134, in 20, in 126, in 28, in "SHA " + str_slice(s_hash, 0, 8), in 95, in 225, in 175);

      ui.hud_card(in i_win, in 24, in 84, in 380, in 52, in "Search LIKE Filter", in select(str_len(s_search) > 0, s_search, "<type keywords>"), in 90, in 210, in 255);
      ui.hud_card(in i_win, in 420, in 84, in 400, in 52, in "Ledger Totals", in s_agg_all, in 95, in 230, in 165);
      ui.hud_card(in i_win, in 836, in 84, in 420, in 52, in "Open Backlog", in s_agg_open, in 255, in 180, in 75);

      i_total_r = str_split_count(s_cur_rows, "},{");
      for i_row in 0..8 {
        i_idx = i_row + i_scroll;
        if i_idx < i_total_r {
          s_chunk = str_split_at(s_cur_rows, "},{", i_idx);
          i_ry = 156 + i_row * 58;
          game_hud_rect(i_win, 24, i_ry, 1232, 48, 16, 26, 44, 212);
          game_hud_rect(i_win, 24, i_ry, 6, 48, 85, 200, 255, 240);
          game_hud_text(i_win, str_slice(s_chunk, 0, 96), 42, i_ry + 16, 232, 242, 252, 1);
        }
      }

      ui.hud_bar(in i_win, in 24, in 640, in 1232, in 12, in 0.64, in 90, in 225, in 175);
      game_hud_text(i_win, s_clip_note + " | ESC: Exit", 24, 668, 205, 220, 238, 1);
      game_hud_end(i_win);
      game_present(i_win, in g_fb, -1.0, 0.0, 0.0, 0.0, true);
      game_sleep_ms(16);
    }
    game_destroy(i_win);
  } else if i_win >= 0 {
    game_destroy(i_win);
  }

  if b_headless && file_exists(s_db) { remove_file(s_db); }

  if !str_contains(s_rows_hi, "Offline SQLite LIKE audit") || !str_contains(s_agg_all, "\"COUNT(*)\":\"6\"") || !str_contains(s_agg_open, "\"SUM(amount)\":\"1020\"") {
    print("PRACTICAL_TASK_LEDGER ERR: " + s_agg_all + " | " + s_agg_open);
    return 1;
  }
  print("PRACTICAL_TASK_LEDGER OK count=6 open_sum=1020 sha=" + str_slice(s_hash, 0, 12));
  return 0;
}
