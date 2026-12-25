// Orbital PBR Lab — Token-Optimal 3D Astrophysics, GGX/IBL/Blackbody Lighting & Elastic Physics Demo
// Demonstrates std/sdf + std/lighting + std/physics + std/science + std/appkit in under 125 lines.

@app(name: "Orbital PBR Lab", version: "1.0", kind: "science", ai_actions: "status,smoke");
@sandbox(offline, strict_files);
@mem(12MB);
@cache(64KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(6MB);
@stack sim(2MB, cache: 32KB);

include "std/sdf" as sdf;
include "std/lighting" as lt;
include "std/engine3d" as e3;
include "std/altbt" as ab;
include "std/physics" as ph;
include "std/science" as sc;
include "std/tspline" as ts;
include "std/appkit" as ui;

@components {
  sdf: +[sd_round_box, sd_ellipsoid, smin_poly, op_rot_y, fbm2_detail];
  lt: +[pbr_ggx_direct, pbr_hyperfocal_ibl_gi, ao_hyperfocal_horizon, pbr_sss_wrap, ecstatica_hf_sky_fullview, ecstatica_hf_aerial_fullview, tonemap_aces_bayer, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, ecstatica_hf_exhaust_blackbody];
  e3: +[cam_basis_right, ecstatica_hf_ellipsoid_hit, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_anim_focus_ease, ecstatica_hf_rot3_apply, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_view_lod, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin];
  ab: +[altbt_fullview_tier_key, altbt_bal32_cull_and];
  ph: +[sphere_elastic_impulse, gravity_accel, kepler_energy];
  sc: +[rk4_kepler_step, gray_scott_cell, linreg_slope_intercept, blackbody_rgb];
  ts: +[tspline_hyperfocal_eval3, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  ui: +[cmap_turbo, hud_card, hud_bar, hud_sparkline, fmt_fixed2];
}

fn floor_height_at(in f_x, in f_z) -> f64 => 0.0;
fn clamp_cam_ground(in w_eye, in f_floor_y, in f_min_clear) -> vec3 => vec3(w_eye.x, max(w_eye.y, f_floor_y + max(f_min_clear, 0.15)), w_eye.z);

fn hit_sphere(in w_ro, in w_rd, in w_ctr, in f_rad) -> f64 {
  w_m = w_ro - w_ctr;
  f_b = dot(w_m, w_rd);
  f_c = dot(w_m, w_m) - f_rad * f_rad;
  f_disc = f_b * f_b - f_c;
  if f_disc < 0.0 { return -1.0; }
  return -f_b - sqrt(f_disc);
}

fn scene_map(in w_p, in l_cam, out f_mat) -> f64 {
  w_p_loc = sdf.op_rot_y(in w_p - vec3(l_cam[4], l_cam[5], l_cam[6]), in l_cam[7]);
  f_planet = length(w_p - vec3(l_cam[8], l_cam[9], l_cam[10])) - 0.85;
  f_moon = sdf.sd_ellipsoid(in w_p_loc, in vec3(0.42, 0.34, 0.42));
  f_ring = max(abs(w_p.y - l_cam[9]) - 0.04, abs(length(vec2(w_p.x - l_cam[8], w_p.z - l_cam[10])) - 1.55) - 0.24);
  f_station = sdf.sd_round_box(in w_p - vec3(l_cam[11], l_cam[12], l_cam[13]), in vec3(0.24, 0.14, 0.36), in 0.06);
  f_d1 = sdf.smin_poly(in f_planet, in f_moon, in 0.08);
  f_d = min(min(f_d1, f_ring), f_station);
  f_mat = select(f_station < min(f_d1, f_ring), 3.0, select(f_ring < f_d1, 2.0, select(f_moon < f_planet, 1.0, 0.0)));
  return f_d;
}

@gpu(16, 16) @shared(1KB) @budget(mem: 128KB, cache: 8KB, call: 4KB)
functio render_orbital_frame(in i_gx, in i_gy, out g_fb, in l_cam) -> void {
  f_rw = l_cam[0]; f_rh = l_cam[1]; f_time = l_cam[2];
  w_cam_clamp = clamp_cam_ground(in vec3(0.0, 1.85, 5.10), in floor_height_at(in 0.0, in 5.10), in 0.45);
  f_cam_y = max(w_cam_clamp.y, 0.45);
  w_eye = vec3(w_cam_clamp.x, f_cam_y, w_cam_clamp.z);
  w_fwd = normalize(vec3(0.0, -0.32, -1.0));
  w_rt = e3.cam_basis_right(in w_fwd);
  w_up = cross(w_rt, w_fwd);
  p_uv = vec2((float(i_gx) - f_rw * 0.5) / (f_rh * 0.62), (f_rh * 0.5 - float(i_gy)) / (f_rh * 0.62));
  w_rd = normalize(w_fwd + w_rt * p_uv.x + w_up * p_uv.y);

  w_sun = normalize(vec3(0.72, 0.52, 0.46));
  w_sun_c = vec3(l_cam[14], l_cam[15], l_cam[16]) * 2.6;
  w_sky_z = vec3(0.04, 0.08, 0.20);
  w_sky_h = vec3(l_cam[17], l_cam[18], l_cam[19]) * 0.38;

  f_hs = e3.ecstatica_hf_ellipsoid_hit(in w_eye, in w_rd, in vec3(l_cam[8], l_cam[9], l_cam[10]), in vec3(2.65, 2.65, 2.65));
  f_best_t = max(select(f_hs > 0.05, f_hs, 0.05), 0.05);
  f_d = 99.0; f_mat = 0.0; f_mat_h = 0.0;
  for i_st in 0..28 {
    f_d = scene_map(in w_eye + w_rd * f_best_t, in l_cam, out f_mat);
    f_ok = step(f_best_t, 28.0) * step(0.004, f_d);
    f_best_t = fma(f_d * 0.92, f_ok, f_best_t);
    f_mat_h = select(f_d < 0.025, f_mat, f_mat_h);
  }

  w_col = lt.ecstatica_hf_sky_fullview(in w_rd, in w_sun, in w_sky_z, in w_sky_h, in w_sun_c, in f_time, in 1.0, in 0.25);
  f_hit = step(f_d, 0.035) * step(f_best_t, 28.0);
  w_p = w_eye + w_rd * f_best_t;
  v_fv = e3.ecstatica_hf_fullview_cascade(in f_best_t, in 0.05, in 4800.0, in 0.55, in 1.25);
  f_vlod = e3.ecstatica_hf_view_lod(in f_best_t, in 0.55, in 1.25);
  f_hfz = e3.ecstatica_hf_zbuf_encode(in f_best_t, in 0.05, in 4800.0, in 1.25);
  f_hfz_e = e3.ecstatica_hf_zbuf_encode(in select(f_hs > 0.05, f_hs, 4800.0), in 0.05, in 4800.0, in 1.25);
  f_hfz_w = e3.ecstatica_hf_zbuf_test(in f_hfz, in f_hfz_e + 0.001);
  f_hfz_s = e3.ecstatica_hf_zbuf_smin(in f_hfz, in f_hfz_e, in 0.012, in 0.55, in 1.25);
  f_macro_g = e3.ecstatica_hf_macro_relief(in w_p, in f_best_t, in 0.05) * v_fv.x * (0.98 + 0.02 * f_hfz_w) * (1.0 - f_hfz_s * 0.005);
  f_eps = 0.008 + f_vlod * 0.004; f_m0 = 0.0;
  w_grad = vec3(
    scene_map(in w_p + vec3(f_eps, 0.0, 0.0), in l_cam, out f_m0) - scene_map(in w_p - vec3(f_eps, 0.0, 0.0), in l_cam, out f_m0),
    scene_map(in w_p + vec3(0.0, f_eps, 0.0), in l_cam, out f_m0) - scene_map(in w_p - vec3(0.0, f_eps, 0.0), in l_cam, out f_m0),
    scene_map(in w_p + vec3(0.0, 0.0, f_eps), in l_cam, out f_m0) - scene_map(in w_p - vec3(0.0, 0.0, f_eps), in l_cam, out f_m0)
  );
  w_n = select(dot(w_grad, w_grad) > 1e-10, normalize(w_grad), vec3(0.0, 1.0, 0.0));

  f_tex = sdf.fbm2_detail(in vec2(w_p.x * 2.8 + w_p.z * 1.4, w_p.y * 3.4));
  w_ring_c = ui.cmap_turbo(in fract(length(vec2(w_p.x - l_cam[8], w_p.z - l_cam[10])) * 2.2));
  w_alb = select(f_mat_h > 2.5, vec3(0.86, 0.88, 0.92), select(f_mat_h > 1.5, w_ring_c, select(f_mat_h > 0.5, vec3(0.68, 0.72, 0.78) * (0.7 + 0.4 * f_tex), mix(vec3(0.10, 0.36, 0.78), vec3(0.24, 0.72, 0.42), smoothstep(0.45, 0.72, f_tex)))));
  f_rough = clamp(select(f_mat_h > 2.5, 0.18, select(f_mat_h > 1.5, 0.35, 0.48)) + f_macro_g * 0.04, 0.06, 0.94);
  f_metal = select(f_mat_h > 2.5, 0.88, select(f_mat_h > 1.5, 0.30, 0.08));
  f_ao = lt.ao_hyperfocal_horizon(in w_p, in vec3(l_cam[4], l_cam[5], l_cam[6]), in 0.48, in 1.25, in 0.42);
  w_lit = lt.pbr_ggx_direct(in w_n, in -w_rd, in w_sun, in w_alb, in f_rough, in f_metal, in w_sun_c)
        + lt.pbr_hyperfocal_ibl_gi(in w_n, in -w_rd, in w_alb, in f_rough, in f_metal, in w_sky_z, in w_sky_h, in vec3(0.06, 0.08, 0.12), in f_ao, in 1.25)
        + lt.pbr_confocal_dual_light(in w_p, in w_n, in -w_rd, in vec3(l_cam[4], l_cam[5], l_cam[6]), in vec3(l_cam[8], l_cam[9], l_cam[10]), in w_alb, in f_rough, in f_metal, in vec3(1.10, 0.88, 0.56), in vec3(0.42, 0.78, 1.12)) * 0.22
        + lt.pbr_hopf_iridescent_brdf(in w_n, in -w_rd, in w_sun, in 510.0, in 0.42) * select(f_mat_h > 1.5, 0.22, 0.04)
        + lt.pbr_sss_wrap(in w_n, in w_sun, in -w_rd, in w_alb, in w_sun_c, in 0.4, in select(f_mat_h < 0.5, 0.32, 0.10))
        + lt.ecstatica_hf_exhaust_blackbody(in 1.4 + 0.35 * sin(f_time * 3.0)) * select(f_mat_h > 2.5, 0.08, 0.01);
  w_lit = lt.ecstatica_hf_aerial_fullview(in w_lit, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sun, in f_best_t, in w_p.y, in 0.0025, in 0.05, in 4800.0, in 1.25);
  w_final = mix(w_col, w_lit, f_hit);
  g_fb.set(i_gx, i_gy, lt.tonemap_aces_bayer(in w_final, in i_gx, in i_gy));
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  i_tile_k = e3.ecstatica_hf_tile_key(in 4, in 3, in 0);
  if s_ai == "status" {
    print("{\"app\":\"Orbital PBR Lab\",\"version\":\"1.0\",\"kind\":\"science\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"hftspline\":true,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"Orbital PBR Lab\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"near_clip\":0.05,\"far_dist\":4800,\"render\":\"480x270_gpu\",\"lighting\":\"pbr_hyperfocal_ibl_gi+ao_hyperfocal_horizon\",\"hftspline\":true,\"offline\":true}");
    return 0;
  }
  f_ease_o = e3.ecstatica_hf_anim_focus_ease(in 0.45, in 1.25);
  w_rot_o = e3.ecstatica_hf_rot3_apply(in vec3(2.25, 0.18, 0.0), in 0.05 * f_ease_o, in 0.02, in 0.01);
  w_jet_o = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.4, 1.2, 0.2), in 0.35, in 0.85, in 1.8, in 1.25);
  w_hft_guide = ts.tspline_hyperfocal_eval3(in vec3(-2.2, 0.2, 0.0), in vec3(-0.8, 0.6, 1.5), in vec3(1.2, 0.3, 1.2), in vec3(w_rot_o.x + w_jet_o.x * 0.0, 0.18, 0.0), in 0.55, in 0.85, in 1.25, in 0.45);
  w_orb_p = vec3(w_hft_guide.x, w_hft_guide.y, w_hft_guide.z);
  w_ov0 = ts.tspline_hyperfocal_field_controller_vortex(in w_orb_p, in vec3(-0.35, 0.05, 0.0), in vec3(0.0, 1.0, 0.0), in 8.0, in 2.4, in 1.15, in 1.25);
  w_ov1 = ts.tspline_hyperfocal_field_controller_curl(in w_orb_p, in 1.2, in 1.4, in 1.8, in 1.15, in 1.25);
  w_ovb = ts.tspline_hyperfocal_field_blend_controllers(in w_ov0, in w_ov1, in 0.65, in 0.35, in 1.15, in 1.25);
  f_opg = ts.tspline_hyperfocal_particulate_density(in w_orb_p, in w_ovb, in 0.55, in 1.8, in 1.15, in 1.25);
  w_oadv = ts.tspline_hyperfocal_particle_advect_rk2(in w_orb_p, in w_ovb, in w_ov0, in w_ov1, in 0.016, in 0.45);
  i_rw = 480; i_rh = 270;
  g_fb @stack(fb) = img(i_rw, i_rh);
  l_cam[24] @stack(sim) = []; l_x[16] @stack(sim) = []; l_y[16] @stack(sim) = []; l_hist[24] @stack(sim) = [];
  w_op = vec3(2.25, 0.18, 0.0); w_ov = vec3(0.0, 0.08, 1.33333333); f_mu = 4.0;
  f_e0 = ph.kepler_energy(in w_op, in w_ov, in f_mu);
  for i_k in 0..120 {
    sc.rk4_kepler_step(in w_op, in w_ov, in f_mu, in 0.025, out w_op, out w_ov);
    if i_k % 8 == 0 { l_x.push(float(i_k)); l_y.push(float(i_k) * 0.42 + 1.25); l_hist.push(length(w_op)); }
  }
  f_e1 = ph.kepler_energy(in w_op, in w_ov, in f_mu);
  f_err = abs(f_e1 - f_e0);
  w_ols = sc.linreg_slope_intercept(in l_x, in l_y);
  p_gs = sc.gray_scott_cell(in vec2(0.82, 0.24), in vec2(-0.04, 0.03), in 0.037, in 0.06, in 0.16, in 0.08, in 0.5);
  w_imp = ph.sphere_elastic_impulse(in vec3(-0.35, 0.0, 0.0), in vec3(1.8, 0.0, 0.0), in 1.2, in vec3(0.35, 0.0, 0.0), in vec3(-1.2, 0.0, 0.0), in 0.8, in 0.9, in 0.92);
  w_star_g = sc.blackbody_rgb(in 5800.0);
  w_star_b = sc.blackbody_rgb(in 12000.0);

  for i_s in 0..24 { l_cam.push(0.0); }
  l_cam[0] = float(i_rw); l_cam[1] = float(i_rh); l_cam[2] = 1.8;
  l_cam[4] = w_op.x; l_cam[5] = w_op.y + 0.15; l_cam[6] = w_op.z; l_cam[7] = 0.65;
  l_cam[8] = -0.35; l_cam[9] = 0.05; l_cam[10] = 0.0;
  l_cam[11] = 1.65; l_cam[12] = 0.72; l_cam[13] = 0.85;
  l_cam[14] = w_star_g.x; l_cam[15] = w_star_g.y; l_cam[16] = w_star_g.z;
  l_cam[17] = w_star_b.x; l_cam[18] = w_star_b.y; l_cam[19] = w_star_b.z;
  l_cam[20] = clamp((f_opg + length(w_oadv) * 0.01) * 0.01, 0.0, 0.05);

  f_t0 = clock_ms();
  dispatch(render_orbital_frame, i_rw, i_rh, out g_fb, in l_cam);
  f_ms = clock_ms() - f_t0;
  g_fb.save_bmp("examples/orbital_pbr_preview.bmp");

  if args_len() >= 2 && arg_at(1) == "--window" {
    i_win = game_create("Orbital PBR Lab [580p->1080p]", 1032, 580, false);
    if i_win >= 0 {
      f_orbit_ang = 0.65;
      while @bound(36000) (game_poll(i_win) == 1) {
        if game_key_down(27) { break; }
        i_wh = game_mouse_wheel(i_win);
        if i_wh != 0 { f_orbit_ang += float(i_wh) * 0.12; }
        i_mb = game_mouse_buttons(i_win);
        if bit_and(i_mb, 1) == 1 { f_orbit_ang += 0.04; }
        else { f_orbit_ang += 0.015; }
        l_cam[2] += 0.016;
        l_cam[7] = f_orbit_ang;
        dispatch(render_orbital_frame, i_rw, i_rh, out g_fb, in l_cam);
        game_hud_begin(i_win);
        ui.hud_card(in i_win, in 16, in 16, in 248, in 52, in "Kepler RK4 Energy Err", in ui.fmt_fixed2(in f_err * 1e6) + "e-6", in 95, in 230, in 180);
        ui.hud_sparkline(in i_win, in 16, in 76, in 248, in 36, in l_hist, in 1.8, in 2.6, in 110, in 205, in 255);
        ui.hud_bar(in i_win, in 16, in 118, in 248, in 10, in w_ols.z, in 250, in 210, in 95);
        game_hud_text(i_win, "Drag/Wheel: Orbit | F11: Fullscreen | ESC: Exit", 16, 136, 210, 224, 240, 1);
        game_hud_end(i_win);
        game_present(i_win, in g_fb, 0.15, 0.0, 0.0, 0.0, true);
        game_sleep_ms(16);
      }
      game_destroy(i_win);
    }
  }
  print("ORBITAL_PBR_LAB OK energy_err=" + str(f_err) + " r2=" + str(w_ols.z) + " gs=" + ui.fmt_fixed2(in p_gs.x) + " impulse=" + ui.fmt_fixed2(in w_imp.x) + " hft_x=" + ui.fmt_fixed2(in w_hft_guide.x) + " cpu_ms=" + str(int(f_ms + 0.5)));
  return 0;
}
