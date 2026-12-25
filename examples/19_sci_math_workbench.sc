// 19_sci_math_workbench.sc — Interactive HD Science, Dynamics & Spectral Workbench
// Features click tabs (Pendulum RK4, Signal+DFT Spectrum, Kepler+Graph Telemetry),
// interactive sliders, mouse-wheel zoom, clipboard CSV export, and linear HD UI presentation.

@app(name: "SciMath Workbench", version: "1.0", kind: "science", ai_actions: "smoke,status");
@sandbox(offline, strict_files);
@mem(16MB);
@cache(64KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(6MB);
@stack sim(2MB, cache: 32KB);

include "std/science" as sc;
include "std/appkit" as ui;
include "std/graph" as gr;

@components {
  sc: +[rk4_pendulum_step, fft_dft_mag, simpson_integrate_list, newton_poly_root, rk4_kepler_step, blackbody_rgb];
  ui: +[cmap_turbo, hud_card, hud_button, hud_slider, hud_plot_series, hud_badge, fmt_fixed2, fmt_fixed4];
  gr: +[graph_solve, graph_get_i64, graph_is_ok];
}

@gpu(16, 16) @budget(mem: 128KB, cache: 8KB, call: 4KB)
functio render_workbench_bg(in i_gx, in i_gy, out g_fb, in l_cfg) -> void {
  f_w = l_cfg[0];
  f_h = l_cfg[1];
  f_u = float(i_gx) / max(f_w, 1.0);
  f_v = float(i_gy) / max(f_h, 1.0);
  i_mode = int(l_cfg[2]);
  f_zoom = l_cfg[3];

  w_base = vec3(0.032, 0.048, 0.086) + vec3(0.014, 0.024, 0.044) * (1.0 - f_v);
  b_gx = (i_gx % 64) == 0;
  b_gy = (i_gy % 64) == 0;
  f_grid = select((b_gx || b_gy) && f_v > 0.14, 0.042, 0.0);
  w_bg = w_base + vec3(f_grid * 0.65, f_grid * 0.90, f_grid * 1.25);

  if f_v > 0.86 && f_u > 0.03 && f_u < 0.97 {
    f_band = clamp((f_u - 0.03) / 0.94, 0.0, 1.0);
    f_mod = 0.5 + 0.5 * sin(f_band * 18.0 * f_zoom + float(i_mode) * 1.4);
    w_cm = ui.cmap_turbo(in clamp(f_band * 0.72 + f_mod * 0.28, 0.0, 1.0));
    w_bg = mix(w_bg, w_cm * 0.42, 0.55);
  }
  g_fb.set(i_gx, i_gy, rgba(w_bg.x, w_bg.y, w_bg.z, 1.0));
}

fn fill_signal_and_fft(in f_freq1, in f_freq2, in f_zoom, inout l_sig, inout l_mag, out f_area, out f_p90) -> void {
  l_sig.clear();
  i_n = 64;
  f_dx = 1.0 / float(i_n);
  for i_k in 0..i_n {
    f_t = float(i_k) * f_dx * f_zoom;
    f_y = 0.85 * sin(6.2831853 * f_freq1 * f_t) + 0.45 * cos(6.2831853 * f_freq2 * f_t);
    l_sig.push(f_y * f_y);
  }
  f_area = sc.simpson_integrate_list(in l_sig, in f_dx);
  sc.fft_dft_mag(in l_sig, in 24, out l_mag);
  f_peak = 0.0;
  for i_m in 0..l_mag.len() {
    if l_mag[i_m] > f_peak { f_peak = l_mag[i_m]; }
  }
  f_p90 = f_peak;
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"Sci-Math Interactive Workbench\",\"version\":\"1.0\",\"kind\":\"science\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"Sci-Math Interactive Workbench\",\"version\":\"1.0\",\"modes\":[\"Pendulum\",\"Spectrum\",\"Kepler+D2C\"],\"offline\":true}");
    return 0;
  }
  b_smoke = (args_len() >= 2 && arg_at(1) == "--smoke") || s_ai == "smoke";
  i_rw = 640;
  i_rh = 360;
  g_fb @stack(fb) = img(i_rw, i_rh);

  l_cfg[16] @stack(sim) = [];
  for i_z in 0..16 { l_cfg.push(0.0); }
  l_cfg[0] = float(i_rw);
  l_cfg[1] = float(i_rh);
  l_cfg[2] = 0.0;
  l_cfg[3] = 1.0;

  l_theta_hist[160] @stack(sim) = [];
  l_omega_hist[160] @stack(sim) = [];
  l_sig[96] @stack(sim) = [];
  l_mag[32] @stack(sim) = [];
  l_orb_r[96] @stack(sim) = [];

  f_damp = 0.08;
  f_drive = 0.55;
  f_freq1 = 4.0;
  f_freq2 = 11.0;
  f_zoom = 1.0;
  f_time = 0.0;
  p_tv = vec2(1.25, 0.0);

  for i_s in 0..120 {
    p_tv = sc.rk4_pendulum_step(in p_tv, in 9.81, in f_damp, in f_drive, in 2.1, in f_time, in 0.02);
    f_time += 0.02;
    l_theta_hist.push(p_tv.x);
    l_omega_hist.push(p_tv.y);
  }

  f_area = 0.0;
  f_p90 = 0.0;
  fill_signal_and_fft(in f_freq1, in f_freq2, in f_zoom, inout l_sig, inout l_mag, out f_area, out f_p90);

  w_kp = vec3(2.20, 0.12, 0.0);
  w_kv = vec3(0.0, 0.08, 1.32);
  for i_k in 0..64 {
    sc.rk4_kepler_step(in w_kp, in w_kv, in 4.0, in 0.03, out w_kp, out w_kv);
    l_orb_r.push(length(w_kp));
  }
  f_root = sc.newton_poly_root(in 1.5, in 1.0, in 0.0, in -2.0, in -5.0, in 12);
  w_star = sc.blackbody_rgb(in 6400.0);
  s_gr = gr.graph_solve(in "preset=petersen");
  b_gr_ok = gr.graph_is_ok(in s_gr);
  i_gr_waves = gr.graph_get_i64(in s_gr, in "waves");

  // Poly-Numeral 4b <-> 2x2b SWAR & Zero-Decode 3-Color Diagonal Conflict Audit
  i_p4_word = 81985529216486895; // 0x0123456789ABCDEF (nibbles 0..15)
  i_p4_snk = poly4_snake_enc16(i_p4_word);
  if poly4_snake_dec16(i_p4_snk) != i_p4_word { return 1; }
  i_p4_a = poly4_split_a16(i_p4_word);
  i_p4_b = poly4_split_b16(i_p4_word);
  if poly4_fuse16(i_p4_a, i_p4_b) != i_p4_word { return 2; }
  i_p4_conf = bit_popcnt(poly4_conflict_mask16(i_p4_word));
  if i_p4_conf != 3 { return 3; }

  dispatch(render_workbench_bg, i_rw, i_rh, out g_fb, in l_cfg);

  i_win = game_create("stackC Interactive Science & Math Workbench [1280x720]", 1280, 720, b_smoke);
  i_mode = 0;
  s_clip_msg = "Click COPY CSV to export trajectory";
  if i_win >= 0 && !b_smoke && game_gpu_info(i_win) != "VM Headless" {
    b_dirty_bg = true;
    while @bound(36000) (game_poll(i_win) == 1) {
      if game_key_down(27) { break; }
      if game_key_pressed(49) { i_mode = 0; b_dirty_bg = true; }
      if game_key_pressed(50) { i_mode = 1; b_dirty_bg = true; }
      if game_key_pressed(51) { i_mode = 2; b_dirty_bg = true; }

      i_mx = game_mouse_x(i_win);
      i_my = game_mouse_y(i_win);
      i_cx = game_mouse_click_x(i_win);
      i_cy = game_mouse_click_y(i_win);
      i_mb = game_mouse_buttons(i_win);
      i_wh = game_mouse_wheel(i_win);
      if i_wh != 0 {
        f_zoom = clamp(f_zoom + float(i_wh) * 0.15, 0.5, 3.0);
        fill_signal_and_fft(in f_freq1, in f_freq2, in f_zoom, inout l_sig, inout l_mag, out f_area, out f_p90);
        b_dirty_bg = true;
      }

      if i_mode == 0 {
        p_tv = sc.rk4_pendulum_step(in p_tv, in 9.81, in f_damp, in f_drive, in 2.1, in f_time, in 0.02);
        f_time += 0.02;
        if l_theta_hist.len() >= 120 { clear l_theta_hist[0..1]; clear l_omega_hist[0..1]; }
        l_theta_hist.push(p_tv.x);
        l_omega_hist.push(p_tv.y);
      } else if i_mode == 2 {
        sc.rk4_kepler_step(in w_kp, in w_kv, in 4.0, in 0.03, out w_kp, out w_kv);
        if l_orb_r.len() >= 64 { clear l_orb_r[0..1]; }
        l_orb_r.push(length(w_kp));
      }

      if b_dirty_bg {
        l_cfg[2] = float(i_mode);
        l_cfg[3] = f_zoom;
        dispatch(render_workbench_bg, i_rw, i_rh, out g_fb, in l_cfg);
        b_dirty_bg = false;
      }

      game_hud_begin(i_win);
      game_hud_rect(i_win, 0, 0, 1280, 68, 10, 16, 28, 225);
      game_hud_text(i_win, "SCI-MATH INTERACTIVE WORKBENCH", 24, 22, 235, 245, 255, 2);

      if ui.hud_button(in i_win, in 430, in 14, in 180, in 40, in "1 PENDULUM", in i_mode == 0, in 65, in 195, in 255, in i_mx, in i_my, in i_cx, in i_cy) { i_mode = 0; b_dirty_bg = true; }
      if ui.hud_button(in i_win, in 620, in 14, in 180, in 40, in "2 SPECTRUM", in i_mode == 1, in 255, in 165, in 70, in i_mx, in i_my, in i_cx, in i_cy) { i_mode = 1; b_dirty_bg = true; }
      if ui.hud_button(in i_win, in 810, in 14, in 180, in 40, in "3 KEPLER+D2C", in i_mode == 2, in 105, in 230, in 160, in i_mx, in i_my, in i_cx, in i_cy) { i_mode = 2; b_dirty_bg = true; }
      if ui.hud_button(in i_win, in 1010, in 14, in 150, in 40, in "COPY CSV", in false, in 190, in 130, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
        game_clipboard_set("mode=" + str(i_mode) + ",theta=" + ui.fmt_fixed4(in p_tv.x) + ",area=" + ui.fmt_fixed4(in f_area) + ",root=" + ui.fmt_fixed4(in f_root));
        s_clip_msg = "Copied state CSV to clipboard!";
      }
      ui.hud_badge(in i_win, in 1172, in 20, in 90, in 28, in "60FPS DPI", in 95, in 225, in 180);

      if i_mode == 0 {
        f_damp_n = ui.hud_slider(in i_win, in 36, in 120, in 300, in 14, in "DAMPING = " + ui.fmt_fixed2(in f_damp), in f_damp, in 0.0, in 0.6, in i_mx, in i_my, in i_mb, in 70, in 195, in 255);
        f_drive_n = ui.hud_slider(in i_win, in 360, in 120, in 300, in 14, in "DRIVE AMP = " + ui.fmt_fixed2(in f_drive), in f_drive, in 0.0, in 1.5, in i_mx, in i_my, in i_mb, in 255, in 155, in 80);
        f_damp = f_damp_n; f_drive = f_drive_n;
        ui.hud_card(in i_win, in 700, in 92, in 260, in 52, in "Theta / Omega", in ui.fmt_fixed4(in p_tv.x) + " | " + ui.fmt_fixed2(in p_tv.y), in 80, in 220, in 255);
        ui.hud_card(in i_win, in 980, in 92, in 264, in 52, in "Cubic Root x^3-2x-5", in ui.fmt_fixed4(in f_root), in 250, in 210, in 95);
        ui.hud_plot_series(in i_win, in 36, in 168, in 760, in 400, in l_theta_hist, in -2.6, in 2.6, in 75, in 210, in 255);
        ui.hud_plot_series(in i_win, in 820, in 168, in 424, in 400, in l_omega_hist, in -4.2, in 4.2, in 255, in 160, in 80);
      } else if i_mode == 1 {
        f_f1_n = ui.hud_slider(in i_win, in 36, in 120, in 300, in 14, in "CARRIER HZ = " + ui.fmt_fixed2(in f_freq1), in f_freq1, in 1.0, in 14.0, in i_mx, in i_my, in i_mb, in 255, in 165, in 70);
        f_f2_n = ui.hud_slider(in i_win, in 360, in 120, in 300, in 14, in "HARMONIC HZ = " + ui.fmt_fixed2(in f_freq2), in f_freq2, in 2.0, in 22.0, in i_mx, in i_my, in i_mb, in 120, in 230, in 175);
        if abs(f_f1_n - f_freq1) > 0.01 || abs(f_f2_n - f_freq2) > 0.01 {
          f_freq1 = f_f1_n; f_freq2 = f_f2_n;
          fill_signal_and_fft(in f_freq1, in f_freq2, in f_zoom, inout l_sig, inout l_mag, out f_area, out f_p90);
        }
        ui.hud_card(in i_win, in 700, in 92, in 260, in 52, in "Simpson Energy", in ui.fmt_fixed4(in f_area), in 255, in 175, in 80);
        ui.hud_card(in i_win, in 980, in 92, in 264, in 52, in "DFT P90 Mag", in ui.fmt_fixed4(in f_p90), in 110, in 220, in 255);
        ui.hud_plot_series(in i_win, in 36, in 168, in 590, in 400, in l_sig, in 0.0, in 2.0, in 105, in 225, in 255);
        ui.hud_plot_series(in i_win, in 654, in 168, in 590, in 400, in l_mag, in 0.0, in 1.4, in 255, in 165, in 70);
      } else {
        ui.hud_card(in i_win, in 36, in 92, in 380, in 52, in "Kepler Orbit Radius r", in ui.fmt_fixed4(in length(w_kp)), in 110, in 230, in 165);
        ui.hud_card(in i_win, in 440, in 92, in 380, in 52, in "Petersen D2C-1", in "OK=" + str(b_gr_ok) + " WAVES=" + str(i_gr_waves), in 90, in 205, in 255);
        ui.hud_card(in i_win, in 844, in 92, in 400, in 52, in "Blackbody 6400K R", in ui.fmt_fixed4(in w_star.x), in 255, in 210, in 120);
        ui.hud_plot_series(in i_win, in 36, in 168, in 1208, in 400, in l_orb_r, in 1.2, in 2.6, in 105, in 235, in 165);
      }

      game_hud_text(i_win, "Mouse Wheel: Zoom=" + ui.fmt_fixed2(in f_zoom) + " | " + s_clip_msg + " | ESC: Exit", 36, 594, 210, 224, 244, 1);
      game_hud_end(i_win);
      game_present(i_win, in g_fb, -1.0, 0.0, 0.0, 0.0, true);
      game_sleep_ms(16);
    }
    game_destroy(i_win);
  } else if i_win >= 0 {
    game_destroy(i_win);
  }

  print("SCI_MATH_WORKBENCH OK theta=" + ui.fmt_fixed4(in p_tv.x) + " area=" + ui.fmt_fixed4(in f_area) + " root=" + ui.fmt_fixed4(in f_root) + " p90=" + ui.fmt_fixed4(in f_p90) + " waves=" + str(i_gr_waves) + " bbr=" + ui.fmt_fixed2(in w_star.x) + " poly4_conf=" + str(i_p4_conf));
  return 0;
}
