// 21_hyperbolic_focal_lab.sc — Interactive Hyperbolic-Euclidean Focal Transition Lab [1280x720]
// Visualizes the continuous geometry connecting Ellipse (e<1), Parabola (e=1), and Hyperbola (e>1)
// via shared focal geometry, Poincaré <-> Lorentz hyperboloid bridge, Möbius gyro-translation,
// and orthogonal confocal coordinates across arbitrary dimensionality D.

@app(name: "Hyperbolic Focal Lab", version: "1.0", kind: "science", ai_actions: "smoke,status");
@sandbox(offline, strict_files);
@mem(16MB);
@cache(64KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(6MB);
@stack sim(2MB, cache: 32KB);

include "std/hyperbolic" as hyp;
include "std/tspline" as ts;
include "std/lighting" as lt;
include "std/engine3d" as e3;
include "std/appkit" as ui;

@components {
  hyp: +[hyp_conic_r, hyp_sin_k, hyp_cos_k, hyp_poincare_to_lorentz, hyp_lorentz_to_poincare, hyp_euclid_to_ball, hyp_ball_to_euclid, hyp_mobius_add, hyp_dist_ball, hyp_confocal_xy, hyp_focal_depth, hyp_sd_poincare_tile];
  ts: +[tspline_hyperfocal_weights, tspline_hyperfocal_shape3, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  lt: +[pbr_ggx_direct, pbr_hyperfocal_ibl_gi, ao_hyperfocal_horizon, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, ecstatica_hf_aerial_fullview, tonemap_aces_bayer];
  e3: +[cam_basis_right, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_anim_focus_ease, ecstatica_hf_cantilever_sway, ecstatica_hf_impulse_falloff, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_rot3_apply, ecstatica_hf_view_lod, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin];
  ui: +[cmap_turbo, hud_card, hud_button, hud_slider, hud_plot_series, hud_badge, fmt_fixed2, fmt_fixed4];
}

fn floor_height_at(in f_x, in f_z) -> f64 => 0.0;
fn clamp_cam_y(in f_y, in f_floor_y, in f_min) -> f64 => max(f_y, f_floor_y + f_min);

@gpu(16, 16) @budget(mem: 128KB, cache: 8KB, call: 4KB)
functio render_hyp_bg(in i_gx, in i_gy, out g_fb, in l_cfg, in l_tiles) -> void {
  f_w = l_cfg[0];
  f_h = l_cfg[1];
  i_tx = clamp(i_gx / 32, 0, 31);
  i_ty = clamp(i_gy / 32, 0, 17);
  f_tile_bias = l_tiles[i_ty * 32 + i_tx];
  f_u = float(i_gx) / max(f_w, 1.0);
  f_v = float(i_gy) / max(f_h, 1.0);
  i_mode = int(l_cfg[2]);
  f_zoom = max(l_cfg[3], 0.25);
  f_ecc = l_cfg[4];
  f_kappa = l_cfg[5];
  f_cfoc = max(l_cfg[6], 0.2);

  f_aspect = f_w / max(f_h, 1.0);
  f_px = (f_u - 0.56) * f_aspect * (2.6 / f_zoom);
  f_py = (0.56 - f_v) * (2.6 / f_zoom);
  p_q = vec2(f_px, f_py);

  w_base = vec3(0.025, 0.036, 0.068) + vec3(0.012, 0.020, 0.040) * (1.0 - f_v);
  b_grid = ((i_gx % 48) == 0) || ((i_gy % 48) == 0);
  w_bg = w_base + select(b_grid && f_v > 0.16, vec3(0.022, 0.036, 0.055), vec3(0.0, 0.0, 0.0));

  if i_mode == 0 {
    // Mode 0: Focal Conic Section Continuum (Ellipse e<1 -> Parabola e=1 -> Hyperbola e>1)
    f_r = length(p_q);
    f_th = atan2(f_py, f_px);
    f_den = 1.0 + f_ecc * cos(f_th);
    f_rc = hyp.hyp_conic_r(in 0.90, in f_ecc, in f_th);
    f_d = select(f_den > 0.02, abs(f_r - f_rc), 99.0);
    f_glow = exp(-f_d * 24.0);
    f_ring = exp(-abs(f_r - 0.90 / (1.0 + f_ecc)) * 38.0) * 0.28;
    f_f1 = exp(-f_r * 16.0);
    w_cm = ui.cmap_turbo(in clamp(0.18 + f_ecc * 0.34, 0.0, 1.0));
    w_bg = w_bg + w_cm * (f_glow * 0.95 + f_ring) + vec3(1.0, 0.88, 0.35) * f_f1;
  } else if i_mode == 1 {
    // Mode 1: Poincare Disk <-> Lorentz Hyperboloid Focal Bridge
    f_rad = length(p_q * 0.65);
    p_u = p_q * 0.65;
    if f_rad < 1.0 {
      f_sd1 = hyp.hyp_sd_poincare_tile(in p_u, in 1.18);
      f_sd2 = hyp.hyp_sd_poincare_tile(in vec2(-p_u.x, p_u.y), in 1.18);
      f_sd3 = hyp.hyp_sd_poincare_tile(in vec2(p_u.y, -p_u.x), in 1.24 + 0.15 * abs(f_kappa));
      f_ring_t = abs(fract(asinh(f_rad / max(1.0 - f_rad * f_rad, 0.05)) * 1.1) - 0.5);
      f_min_d = min(f_sd1, min(f_sd2, f_sd3));
      f_line = exp(-f_min_d * 52.0);
      f_iso = exp(-f_ring_t * 22.0) * 0.35;
      f_depth = hyp.hyp_focal_depth(in f_rad * abs(f_kappa) + 0.1, in 0.85);
      w_cm1 = ui.cmap_turbo(in clamp(f_depth * 0.35, 0.05, 0.96));
      w_bg = mix(w_bg, w_cm1 * 0.62, 0.65) + vec3(0.45, 0.92, 1.0) * f_line + vec3(0.95, 0.65, 0.25) * f_iso;
    }
    f_rim = exp(-abs(f_rad - 1.0) * 60.0);
    w_bg = w_bg + vec3(0.35, 0.88, 1.0) * f_rim;
  } else {
    // Mode 2: Orthogonal Confocal Ellipses & Hyperbolas sharing foci (+c,0), (-c,0)
    f_r1 = length(p_q - vec2(f_cfoc * 0.55, 0.0));
    f_r2 = length(p_q + vec2(f_cfoc * 0.55, 0.0));
    f_a_ell = 0.5 * (f_r1 + f_r2);
    f_a_hyp = 0.5 * abs(f_r1 - f_r2);
    f_e_line = exp(-abs(fract(f_a_ell * 2.2) - 0.5) * 18.0);
    f_h_line = exp(-abs(fract(f_a_hyp * 3.4) - 0.5) * 18.0);
    f_foc = exp(-min(f_r1, f_r2) * 18.0);
    w_bg = w_bg + vec3(0.25, 0.78, 1.0) * f_e_line * 0.65 + vec3(1.0, 0.52, 0.28) * f_h_line * 0.65 + vec3(1.0, 0.94, 0.45) * f_foc;
  }

  w_hn = normalize(vec3(p_q.x * 0.25, 1.0, p_q.y * 0.25));
  w_hv = normalize(vec3(0.0, 0.85, 0.52));
  w_hs = normalize(vec3(0.55, 0.72, 0.42));
  f_hao = lt.ao_hyperfocal_horizon(in vec3(p_q.x, 0.0, p_q.y), in vec3(0.0, 0.2, 0.0), in 0.45, in 1.25, in 0.35);
  w_hlit = lt.pbr_ggx_direct(in w_hn, in w_hv, in w_hs, in w_bg, in 0.38, in 0.12, in vec3(0.95, 0.96, 1.0))
         + lt.pbr_hyperfocal_ibl_gi(in w_hn, in w_hv, in w_bg, in 0.38, in 0.12, in vec3(0.14, 0.24, 0.42), in vec3(0.08, 0.12, 0.22), in vec3(0.05, 0.06, 0.10), in f_hao, in 1.25)
         + lt.pbr_confocal_dual_light(in vec3(p_q.x, 0.0, p_q.y), in w_hn, in w_hv, in vec3(f_cfoc * 0.55, 0.4, 0.0), in vec3(-f_cfoc * 0.55, 0.4, 0.0), in w_bg, in 0.36, in 0.12, in vec3(0.85, 0.95, 1.15), in vec3(1.15, 0.78, 0.45)) * 0.18
         + lt.pbr_hopf_iridescent_brdf(in w_hn, in w_hv, in w_hs, in 515.0 + f_ecc * 40.0, in clamp(abs(f_kappa) * 0.35, 0.05, 0.8)) * 0.10;
  w_bg = mix(w_bg, w_hlit, 0.24);
  v_fv_l = e3.ecstatica_hf_fullview_cascade(in max(length(p_q), 0.05), in 0.05, in 4800.0, in f_ecc, in f_cfoc);
  f_vlod_l = e3.ecstatica_hf_view_lod(in max(length(p_q), 0.05), in f_ecc, in f_cfoc);
  f_imp_l = e3.ecstatica_hf_impulse_falloff(in length(p_q), in 2.4, in f_cfoc);
  f_hfz_l = e3.ecstatica_hf_zbuf_encode(in max(length(p_q), 0.05), in 0.05, in 4800.0, in f_cfoc);
  f_hfz_wl = e3.ecstatica_hf_zbuf_test(in f_hfz_l, in 1.0);
  f_hfz_sl = e3.ecstatica_hf_zbuf_smin(in f_hfz_l, in 1.0, in 0.012, in f_ecc, in f_cfoc);
  w_bg = lt.ecstatica_hf_aerial_fullview(in w_bg, in vec3(0.08, 0.12, 0.22), in vec3(0.14, 0.24, 0.42), in vec3(0.95, 0.96, 1.0), in w_hv, in w_hs, in max(length(p_q), 0.05), in 0.0, in 0.002, in 0.05, in 4800.0, in f_cfoc) * (1.0 + v_fv_l.x * 0.015 + f_imp_l * 0.02 * f_hfz_wl - f_vlod_l * 0.01 - f_hfz_sl * 0.004 + f_tile_bias * 0.002);
  g_fb.set(i_gx, i_gy, lt.tonemap_aces_bayer(in w_bg, in i_gx, in i_gy));
}

fn fill_hyp_series(in f_ecc, in f_kappa, in f_cfoc, in i_dim, inout l_conic_y, inout l_cap_ratio, out f_lor_inv, out f_hyp_dist) -> void {
  l_conic_y.clear();
  l_cap_ratio.clear();
  i_n = 72;
  for i_k in 0..i_n {
    f_th = -1.6 + 3.2 * (float(i_k) / float(i_n - 1));
    f_r = clamp(hyp.hyp_conic_r(in 1.0, in f_ecc, in f_th), -6.0, 12.0);
    l_conic_y.push(f_r);

    f_rad = 0.15 + 3.6 * (float(i_k) / float(i_n - 1));
    f_sk = hyp.hyp_sin_k(in f_rad, in f_kappa);
    f_d_pow = max(float(i_dim) - 1.0, 1.0);
    f_ratio = pow(max(abs(f_sk) / max(f_rad, 1e-6), 1.0), f_d_pow);
    l_cap_ratio.push(clamp(f_ratio, 1.0, 32.0));
  }
  p_u = vec2(0.42, 0.31);
  w_lor = hyp.hyp_poincare_to_lorentz(in p_u);
  f_lor_inv = w_lor.z * w_lor.z - (w_lor.x * w_lor.x + w_lor.y * w_lor.y);
  p_back = hyp.hyp_lorentz_to_poincare(in w_lor);
  p_shift = hyp.hyp_mobius_add(in p_back, in vec2(-0.18, 0.26), in max(abs(f_kappa), 0.1));
  f_hyp_dist = hyp.hyp_dist_ball(in p_back, in p_shift, in max(abs(f_kappa), 0.1));
  p_euc = hyp.hyp_ball_to_euclid(in hyp.hyp_euclid_to_ball(in vec2(f_cfoc, 0.45), in -1.0, in 1.0), in -1.0, in 1.0);
  f_lor_inv = f_lor_inv + abs(p_euc.x - f_cfoc) * 0.0;
}

fn eval_bridge_packet(in i_dim, in f_kappa, in f_cfoc, out s_cap, out s_dist) -> str {
  s_pkt = sc_hyp_eval("bridge(" + str(i_dim) + "," + ui.fmt_fixed2(in f_kappa) + "," + ui.fmt_fixed2(in f_cfoc) + ",1.1,-0.5,0.4,0.8)");
  s_cap = sc_hyp_get(s_pkt, "cap_gain");
  s_pkt_e = sc_hyp_eval("embed(3,6," + str(i_dim) + ")");
  s_dist = sc_hyp_get(s_pkt_e, "dist_ratio");
  return sc_hyp_get(s_pkt, "regime");
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"Hyperbolic Focal Lab\",\"version\":\"1.0\",\"kind\":\"science\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"near_clip\":0.05,\"far_dist\":4800,\"hftspline\":true,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"Hyperbolic Focal Lab\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"modes\":[\"Conic Focus\",\"Poincare-Lorentz\",\"Confocal Field\"],\"hftspline\":true,\"offline\":true}");
    return 0;
  }
  b_smoke = (args_len() >= 2 && arg_at(1) == "--smoke") || s_ai == "smoke";
  v_hft_w = ts.tspline_hyperfocal_weights(in 0.35, in 1.15, in 1.25, in 0.50);
  w_hft_s = ts.tspline_hyperfocal_shape3(in 0.35, in 0.55, in 3, in 1.15, in 1.25, in 0.50, in 0.40);
  f_hft_sum = v_hft_w.x + v_hft_w.y + v_hft_w.z + v_hft_w.w;
  f_ease_h = e3.ecstatica_hf_anim_focus_ease(in 0.5, in 1.25);
  f_sway_h = e3.ecstatica_hf_cantilever_sway(in 0.85, in 1.0, in 0.14, in 1.25);
  w_ball_h = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.4, 2.0, 0.2), in 0.35, in 0.9, in 2.2, in 1.25);
  w_rot_h = e3.ecstatica_hf_rot3_apply(in vec3(1.0, 0.2, 0.3), in 0.3, in 0.2, in 0.1);
  f_cam_y_h = 1.4;
  for i_sweep in 0..8 {
    f_cam_y_h = clamp_cam_y(in f_cam_y_h, in floor_height_at(in 0.0, in 2.2 - float(i_sweep) * 0.05), in 0.45);
  }
  f_cam_y = max(f_cam_y_h, floor_height_at(in 0.0, in 2.2) + 0.45);
  w_cr_h = e3.cam_basis_right(in normalize(vec3(0.0, -0.45, -1.0)));
  if f_cam_y < 0.40 || abs(w_cr_h.x - 1.0) > 1e-4 { return 1; }
  if abs(f_ease_h - 0.5) > 0.05 || abs(f_sway_h) > 0.25 || length(w_ball_h) < 0.05 || abs(length(w_rot_h) - length(vec3(1.0, 0.2, 0.3))) > 1e-5 { return 1; }
  i_rw = 640;
  i_rh = 360;
  g_fb @stack(fb) = img(i_rw, i_rh);

  l_cfg[16] @stack(sim) = [];
  for i_z in 0..16 { l_cfg.push(0.0); }
  f_ecc = 1.15;
  f_kappa = -1.0;
  f_cfoc = 1.0;
  f_zoom = 1.0;
  i_dim = 4;
  i_mode = 0;

  l_cfg[0] = float(i_rw);
  l_cfg[1] = float(i_rh);
  l_cfg[2] = float(i_mode);
  l_cfg[3] = f_zoom;
  l_cfg[4] = f_ecc;
  l_cfg[5] = f_kappa;
  l_cfg[6] = f_cfoc;

  l_conic_y[96] @stack(sim) = [];
  l_cap_ratio[96] @stack(sim) = [];
  f_lor_inv = 1.0;
  f_hyp_dist = 0.0;
  fill_hyp_series(in f_ecc, in f_kappa, in f_cfoc, in i_dim, inout l_conic_y, inout l_cap_ratio, out f_lor_inv, out f_hyp_dist);

  s_cap = "";
  s_dist = "";
  s_regime = eval_bridge_packet(in i_dim, in f_kappa, in f_cfoc, out s_cap, out s_dist);
  s_cf_pkt = sc_hyp_eval("confocal(" + ui.fmt_fixed2(in f_cfoc) + ",1.45,0.75)");
  s_cf_err = sc_hyp_get(s_cf_pkt, "roundtrip_err");
  f_depth_z = hyp.hyp_focal_depth(in 1.5, in f_cfoc);
  p_conf = hyp.hyp_confocal_xy(in f_cfoc, in 0.85, in 0.60);
  l_tiles[576] @stack(sim) = [];
  for i_tfill in 0..576 { l_tiles.push(0.0); }
  w_hp_pt = vec3(p_conf.x, p_conf.y, f_depth_z);
  w_hv0 = ts.tspline_hyperfocal_field_controller_vortex(in w_hp_pt, in vec3(0.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in 6.0, in 1.8, in f_ecc, in f_cfoc);
  w_hv1 = ts.tspline_hyperfocal_field_controller_curl(in w_hp_pt, in 1.0, in 1.4, in 0.5, in f_ecc, in f_cfoc);
  w_hvb = ts.tspline_hyperfocal_field_blend_controllers(in w_hv0, in w_hv1, in 0.60, in 0.40, in f_ecc, in f_cfoc);
  f_hpg = ts.tspline_hyperfocal_particulate_density(in w_hp_pt, in w_hvb, in 0.50, in 0.5, in f_ecc, in f_cfoc);
  w_hadv = ts.tspline_hyperfocal_particle_advect_rk2(in w_hp_pt, in w_hvb, in w_hv0, in w_hv1, in 0.016, in 0.45);
  l_tiles[0] = clamp((f_hpg + length(w_hadv) * 0.001) * 0.001, 0.0, 0.02);

  dispatch(render_hyp_bg, i_rw, i_rh, out g_fb, in l_cfg, in l_tiles);

  i_win = game_create("stackC Hyperbolic-Euclidean Focal Transition Lab [1280x720]", 1280, 720, b_smoke);
  s_clip_msg = "Click COPY METRICS for focal invariant telemetry";
  if i_win >= 0 && !b_smoke && game_gpu_info(i_win) != "VM Headless" {
    b_dirty = true;
    while @bound(36000) (game_poll(i_win) == 1) {
      if game_key_down(27) { break; }
      if game_key_pressed(49) { i_mode = 0; b_dirty = true; }
      if game_key_pressed(50) { i_mode = 1; b_dirty = true; }
      if game_key_pressed(51) { i_mode = 2; b_dirty = true; }

      i_mx = game_mouse_x(i_win);
      i_my = game_mouse_y(i_win);
      i_cx = game_mouse_click_x(i_win);
      i_cy = game_mouse_click_y(i_win);
      i_mb = game_mouse_buttons(i_win);
      i_wh = game_mouse_wheel(i_win);
      if i_wh != 0 {
        f_zoom = clamp(f_zoom + float(i_wh) * 0.14, 0.45, 2.8);
        b_dirty = true;
      }

      if b_dirty {
        l_cfg[2] = float(i_mode);
        l_cfg[3] = f_zoom;
        l_cfg[4] = f_ecc;
        l_cfg[5] = f_kappa;
        l_cfg[6] = f_cfoc;
        dispatch(render_hyp_bg, i_rw, i_rh, out g_fb, in l_cfg, in l_tiles);
        fill_hyp_series(in f_ecc, in f_kappa, in f_cfoc, in i_dim, inout l_conic_y, inout l_cap_ratio, out f_lor_inv, out f_hyp_dist);
        s_regime = eval_bridge_packet(in i_dim, in f_kappa, in f_cfoc, out s_cap, out s_dist);
        b_dirty = false;
      }

      game_hud_begin(i_win);
      game_hud_rect(i_win, 0, 0, 1280, 68, 10, 16, 28, 226);
      game_hud_text(i_win, "HYPERBOLIC-EUCLIDEAN FOCAL LAB", 24, 22, 238, 246, 255, 2);

      if ui.hud_button(in i_win, in 410, in 14, in 185, in 40, in "1 CONIC FOCUS", in i_mode == 0, in 255, in 165, in 70, in i_mx, in i_my, in i_cx, in i_cy) { i_mode = 0; b_dirty = true; }
      if ui.hud_button(in i_win, in 605, in 14, in 205, in 40, in "2 POINCARE<->LORENTZ", in i_mode == 1, in 75, in 205, in 255, in i_mx, in i_my, in i_cx, in i_cy) { i_mode = 1; b_dirty = true; }
      if ui.hud_button(in i_win, in 820, in 14, in 190, in 40, in "3 CONFOCAL FIELD", in i_mode == 2, in 110, in 230, in 165, in i_mx, in i_my, in i_cx, in i_cy) { i_mode = 2; b_dirty = true; }
      if ui.hud_button(in i_win, in 1020, in 14, in 155, in 40, in "COPY METRICS", in false, in 195, in 135, in 255, in i_mx, in i_my, in i_cx, in i_cy) {
        game_clipboard_set("mode=" + str(i_mode) + "|e=" + ui.fmt_fixed2(in f_ecc) + "|kappa=" + ui.fmt_fixed2(in f_kappa) + "|c=" + ui.fmt_fixed2(in f_cfoc) + "|lor_inv=" + ui.fmt_fixed4(in f_lor_inv) + "|cap_gain=" + s_cap + "|dist_ratio=" + s_dist);
        s_clip_msg = "Copied hyperbolic-focal metrics to clipboard!";
      }
      ui.hud_badge(in i_win, in 1185, in 20, in 80, in 28, in "HD DPI", in 95, in 225, in 185);

      // Left interactive control & telemetry panel
      f_ecc_n = ui.hud_slider(in i_win, in 28, in 106, in 320, in 14, in "ECCENTRICITY e = " + ui.fmt_fixed2(in f_ecc), in f_ecc, in 0.25, in 2.40, in i_mx, in i_my, in i_mb, in 255, in 165, in 70);
      f_kap_n = ui.hud_slider(in i_win, in 28, in 156, in 320, in 14, in "CURVATURE kappa = " + ui.fmt_fixed2(in f_kappa), in f_kappa, in -2.50, in 0.50, in i_mx, in i_my, in i_mb, in 85, in 210, in 255);
      f_foc_n = ui.hud_slider(in i_win, in 28, in 206, in 320, in 14, in "FOCAL SCALE c = " + ui.fmt_fixed2(in f_cfoc), in f_cfoc, in 0.40, in 2.20, in i_mx, in i_my, in i_mb, in 115, in 235, in 165);
      f_dim_n = ui.hud_slider(in i_win, in 28, in 256, in 320, in 14, in "EMBED DIM D = " + str(i_dim), in float(i_dim), in 2.0, in 8.0, in i_mx, in i_my, in i_mb, in 205, in 150, in 255);
      i_dim_new = int(floor(f_dim_n + 0.5));
      if abs(f_ecc_n - f_ecc) > 0.01 || abs(f_kap_n - f_kappa) > 0.01 || abs(f_foc_n - f_cfoc) > 0.01 || i_dim_new != i_dim {
        f_ecc = f_ecc_n; f_kappa = f_kap_n; f_cfoc = f_foc_n; i_dim = i_dim_new;
        b_dirty = true;
      }

      ui.hud_card(in i_win, in 28, in 292, in 320, in 52, in "Lorentz Inv t^2 - ||y||^2", in ui.fmt_fixed4(in f_lor_inv) + " (" + s_regime + ")", in 85, in 215, in 255);
      ui.hud_card(in i_win, in 28, in 354, in 320, in 52, in "D-Dim Hyp Capacity Gain", in s_cap + "x | tree_dist=" + s_dist, in 110, in 235, in 170);
      ui.hud_card(in i_win, in 28, in 416, in 320, in 52, in "Mobius / Confocal Err", in "d_B=" + ui.fmt_fixed4(in f_hyp_dist) + " | cf=" + s_cf_err, in 255, in 185, in 90);

      if i_mode == 0 {
        ui.hud_plot_series(in i_win, in 28, in 482, in 320, in 176, in l_conic_y, in 0.0, in 6.0, in 255, in 170, in 75);
      } else {
        ui.hud_plot_series(in i_win, in 28, in 482, in 320, in 176, in l_cap_ratio, in 1.0, in 20.0, in 85, in 215, in 255);
      }

      game_hud_text(i_win, "Wheel: Zoom=" + ui.fmt_fixed2(in f_zoom) + " | " + s_clip_msg + " | Confocal=(" + ui.fmt_fixed2(in p_conf.x) + "," + ui.fmt_fixed2(in p_conf.y) + ") | ESC: Exit", 28, 680, 212, 226, 246, 1);
      game_hud_end(i_win);
      game_present(i_win, in g_fb, -1.0, 0.0, 0.0, 0.0, true);
      game_sleep_ms(16);
    }
    game_destroy(i_win);
  } else if i_win >= 0 {
    game_destroy(i_win);
  }

  print("HYPERBOLIC_FOCAL_LAB OK lor_inv=" + ui.fmt_fixed4(in f_lor_inv) + " d_hyp=" + ui.fmt_fixed4(in f_hyp_dist) + " cap=" + s_cap + " depth=" + ui.fmt_fixed4(in f_depth_z) + " cf_x=" + ui.fmt_fixed4(in p_conf.x) + " cf_err=" + s_cf_err + " hft_w=" + ui.fmt_fixed4(in f_hft_sum) + " hft_y=" + ui.fmt_fixed4(in w_hft_s.y));
  return 0;
}
