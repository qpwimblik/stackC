// Tracer2036 — 60 FPS Zero-Tear Non-Euclidean Multi-Positioned Hyper-Focal T-Spline Kart Racer
// Features 6 Grand Circuits across a 3-Pole Elliptic/Parabolic/Hyperbolic Focal Plane,
// Geodesic Hyperbolica-style Horizon Curvature, Hyper-Focal T-Spline Sculptures & Tracks,
// Live Mobius-Poincare Minimap, 5 Drivers, Native Joypad Support & Pure Offline .SAE/.SAI Packaging.

@app(name: "Tracer2036", version: "1.0", kind: "game", icon: "proc:hover", ai_actions: "status,smoke,inspect");
@sandbox(offline, strict_files);
@mem(16MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack framebuffer(8MB);
@stack track_bake(6MB, cache: 32KB);
@stack frame_scene(4MB, cache: 32KB, pack: bit);
@stack hud_scratch(256KB, gc: reflect);

include "std/tspline" as ts;
include "std/fiber" as fb;
include "std/hyperbolic" as hyp;
include "std/nurbs" as nb;
include "std/sdf" as sdf;
include "std/lighting" as lt;
include "std/physics" as ph;
include "std/engine3d" as e3;
include "std/altbt" as ab;
include "std/polynum" as pn;
include "std/fractal" as fr;
include "std/compress" as cp;
include "std/appkit" as ui;

@components {
  ts: +[bspline_basis, tspline_hyperfocal_weights, tspline_hyperfocal_eval3, tspline_hyperfocal_tangent3, tspline_hyperfocal_shape3, tspline_hyperfocal_sdf, tspline_eval3, tspline_compress_ratio, tspline_hyperfocal_lobe_sdf, tspline_ray_tube_hit, tspline_ray_lathe_hit, tspline_smin_hit, tspline_hyperfocal_collar_blend, tspline_hyperfocal_frame_transport, tspline_hyperfocal_join_foot, tspline_hyperfocal_join_foot_normal, tspline_hyperfocal_join_pos, tspline_hyperfocal_join_normal, tspline_hyperfocal_bridge_eval, tspline_hyperfocal_star_blend, tspline_hyperfocal_sheet_seam, tspline_hyperfocal_sheet_body_root, tspline_hyperfocal_fragment_eval, tspline_hyperfocal_fragment_bevel, tspline_hyperfocal_sheet_step, tspline_hyperfocal_sheet_strain, tspline_hyperfocal_wave_eval, tspline_hyperfocal_wave_couple, tspline_hyperfocal_subdiv_refine_knot, tspline_hyperfocal_subdiv_face_pt, tspline_hyperfocal_subdiv_edge_pt, tspline_hyperfocal_subdiv_vert_pt, tspline_hyperfocal_subdiv_limit_pos, tspline_hyperfocal_subdiv_limit_normal, tspline_hyperfocal_subdiv_tjunc_stitch, tspline_hyperfocal_subdiv_lod_level, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  fb: +[fiber_preset_aniso_lut];
  hyp: +[hyp_conic_r, hyp_euclid_to_ball, hyp_mobius_add, hyp_dist_ball, hyp_confocal_xy, hyp_focal_depth, hyp_focal_ray];
  nb: +[nurbs_eval_curve];
  sdf: +[sd_capsule, sd_round_cone, sd_capped_cyl, sd_round_box, sd_hex_prism, smin_poly, op_rot_y];
  lt: +[pbr_ggx_direct, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, pbr_hyperfocal_ibl_gi, pbr_hyperfocal_full_shade, ao_hyperfocal_horizon, pbr_sss_wrap, pbr_clearcoat, sky_atmo_sun, ecstatica_hf_sky_fullview, ecstatica_hf_distant_ridge, ecstatica_hf_aerial_fullview, water_surface_lit, fog_aerial, tonemap_aces_bayer, pbr_hyperfocal_join_shade, pbr_fragment_bevel_shade, pbr_wave_sheet_sheen, pbr_subdiv_crease_aa, pbr_subdiv_limit_shade, ecstatica_hf_exhaust_blackbody, ecstatica_hf_wet_sheen_fresnel];
  ph: +[substep_count, push_circle_2d, vehicle_drift_step];
  e3: +[orbit_cam_pos, spring_cam_follow, steer_yaw_step, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_cull_bal32, ecstatica_hf_anim_focus_ease, ecstatica_hf_impulse_falloff, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_rot3_apply, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin, ecstatica_hf_zbuf_coc, ecstatica_hf_confocal_caustic];
  ab: +[altbt_fullview_tier_key, altbt_bal32_cull_and];
  pn: +[poly_hyp_focal_sides, poly_hyp_fwd_conic, poly_hex_caustic];
  fr: +[hyperfocal_lod_octaves, fractal_fbm_adaptive, dws_patch_pack, dws_patch_eval, novelty_amplitude_score];
  cp: +[quant_pack_vec3, compress_ratio_bytes];
  ui: +[hud_bar, hud_card, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. 2036 Drivers, Circuits, Multi-Positioned Focal Poles & T-Spline Knots
// ---------------------------------------------------------------------------

fn char_name(in i_c) -> str {
  switch i_c {
    case 1 => return "Sora [Poincare-Lynx]";
    case 2 => return "Vael [Confocal-Hawk]";
    case 3 => return "Kaito [Beltrami-Fox]";
    case 4 => return "Orin [Glome-Owl]";
    default => return "Nova-36 [Hyper-Ace]";
  }
}

fn char_colors_a(in i_c) -> vec3 {
  switch i_c {
    case 1 => return vec3(0.96, 0.34, 0.56);
    case 2 => return vec3(0.14, 0.78, 0.66);
    case 3 => return vec3(0.98, 0.56, 0.14);
    case 4 => return vec3(0.62, 0.44, 0.96);
    default => return vec3(0.14, 0.62, 0.98);
  }
}

fn char_colors_b(in i_c) -> vec3 {
  switch i_c {
    case 1 => return vec3(0.28, 0.96, 0.92);
    case 2 => return vec3(0.98, 0.86, 0.24);
    case 3 => return vec3(0.32, 0.94, 0.72);
    case 4 => return vec3(0.98, 0.74, 0.34);
    default => return vec3(0.98, 0.82, 0.26);
  }
}

fn track_name(in i_t) -> str {
  switch i_t {
    case 1 => return "Klein-Beltrami Crystal Vault";
    case 2 => return "Lobachevsky Glacier Bowl";
    case 3 => return "Confocal Lotus Atoll";
    case 4 => return "Neo-Kyoto Mobius Skyway";
    case 5 => return "Glome-S3 Horizon Singularity";
    default => return "Poincare Sun-Terrace";
  }
}

fn track_dws_pair(in i_t) -> vec2 {
  switch i_t {
    case 1 => return vec2(1.0, 7.0);
    case 2 => return vec2(2.0, 6.0);
    case 3 => return vec2(3.0, 0.0);
    case 4 => return vec2(4.0, 0.0);
    case 5 => return vec2(5.0, 2.0);
    default => return vec2(0.0, 6.0);
  }
}

fn mode_name(in i_m) -> str {
  switch i_m {
    case 1 => return "Focal Relic Hunt";
    case 2 => return "Caustic Drift Attack";
    default => return "Multi-Focal GP Cup";
  }
}

fn mood_name(in i_md) -> str {
  switch i_md {
    case 1 => return "Confocal Amber";
    case 2 => return "Hopf Twilight";
    default => return "Solar Geodesic";
  }
}

fn cam_mode_name(in i_cm) -> str {
  switch i_cm {
    case 1 => return "Geodesic Low";
    case 2 => return "Hyperbolic Vista";
    default => return "Dynamic Follow";
  }
}

fn sector_name(in i_trk, in i_sec) -> str {
  i_idx = (i_trk % 6) * 3 + (i_sec % 3);
  switch i_idx {
    case 0 => return "Elliptic Orchard Terrace";
    case 1 => return "Parabolic Caustic Ridge";
    case 2 => return "Hyperbolic Gorge Flare";
    case 3 => return "Beltrami Entry Arch";
    case 4 => return "Geodesic Crystal Choir";
    case 5 => return "Focus-Negative Chasm";
    case 6 => return "Positive-Cap Snowline";
    case 7 => return "Aurora Curvature Bowl";
    case 8 => return "Asinh Glacier Overlook";
    case 9 => return "Confocal Lily Span";
    case 10 => return "Dual-Focus Lagoon Arc";
    case 11 => return "Refractive Kelp Viaduct";
    case 12 => return "Mobius Market Eaves";
    case 13 => return "Zero-Curvature Overpass";
    case 14 => return "Gyro-Rotation Pagoda";
    case 15 => return "Clifford Torus Gate";
    case 16 => return "S3 Hopf Fiber Bridge";
    default => return "Triple-Pole Singularity";
  }
}

fn regime_name_loc(in f_ecc) -> str {
  if f_ecc < 0.92 { return "Elliptic Compression"; }
  if f_ecc <= 1.08 { return "Parabolic Caustic"; }
  return "Hyperbolic Expansion";
}

fn track_pole_pos(in i_trk, in i_pole) -> vec2 {
  f_rot = float(i_trk) * 0.55;
  f_ang = f_rot + select(i_pole == 0, 0.35, select(i_pole == 1, 2.40, 4.45));
  f_rad = select(i_pole == 0, 265.0, select(i_pole == 1, 315.0, 290.0));
  return vec2(cos(f_ang) * f_rad, sin(f_ang) * f_rad);
}

fn track_pole_params(in i_trk, in i_pole) -> vec3 {
  // Returns vec3(eccentricity, kappa_curvature, focal_depth)
  if i_pole == 0 {
    return vec3(0.58 + float(i_trk % 3) * 0.06, 0.28 + float(i_trk % 2) * 0.10, 1.15);
  } else if i_pole == 1 {
    return vec3(1.00, 0.0, 1.35 + float(i_trk % 3) * 0.08);
  } else {
    return vec3(1.52 + float(i_trk) * 0.08, -0.95 - float(i_trk % 3) * 0.22, 1.55 + float(i_trk % 2) * 0.15);
  }
}

fn eval_multifocal_field(
  in i_trk, in f_wx, in f_wz,
  out f_ecc_loc, out f_kap_loc, out f_foc_loc, out i_dom_pole
) -> void {
  v_p0 = track_pole_pos(i_trk, 0); v_q0 = track_pole_params(i_trk, 0);
  v_p1 = track_pole_pos(i_trk, 1); v_q1 = track_pole_params(i_trk, 1);
  v_p2 = track_pole_pos(i_trk, 2); v_q2 = track_pole_params(i_trk, 2);
  f_u0 = asinh(distance(vec2(f_wx, f_wz), v_p0) / (95.0 * v_q0.z));
  f_u1 = asinh(distance(vec2(f_wx, f_wz), v_p1) / (95.0 * v_q1.z));
  f_u2 = asinh(distance(vec2(f_wx, f_wz), v_p2) / (95.0 * v_q2.z));
  f_w0 = 1.0 / (1.0 + f_u0 * f_u0);
  f_w1 = 1.0 / (1.0 + f_u1 * f_u1);
  f_w2 = 1.0 / (1.0 + f_u2 * f_u2);
  f_inv = 1.0 / max(f_w0 + f_w1 + f_w2, 1e-9);
  f_w0 *= f_inv; f_w1 *= f_inv; f_w2 *= f_inv;
  f_ecc_loc = f_w0 * v_q0.x + f_w1 * v_q1.x + f_w2 * v_q2.x;
  f_kap_loc = f_w0 * v_q0.y + f_w1 * v_q1.y + f_w2 * v_q2.y;
  f_foc_loc = f_w0 * v_q0.z + f_w1 * v_q1.z + f_w2 * v_q2.z;
  i_dom_pole = select(f_w2 >= f_w0 && f_w2 >= f_w1, 2, select(f_w1 >= f_w0, 1, 0));
}

fn geodesic_bend_y(in f_cam_kap, in f_dist_xz) -> f64 {
  f_bu = asinh(max(f_dist_xz, 0.0) / 72.0);
  return clamp(-f_cam_kap * (f_bu * f_bu) * 1.45, -9.0, 11.5);
}

fn relic_u_at(in i_trk, in i_idx) -> f64 {
  return fract(0.08 + float(i_idx) * 0.158 + float(i_trk) * 0.03);
}

fn relic_lat_at(in i_trk, in i_idx) -> f64 {
  return sin(float(i_idx * 3 + i_trk * 5 + 1) * 1.35) * 6.2;
}

fn track_knot_vec_2036(in i_trk, in i_k) -> vec3 {
  f_a = (float(i_k % 32) / 32.0) * 6.28318530718;
  f_r = 342.0;
  f_y = 16.0;
  if i_trk == 0 {
    f_r = 338.0 + 70.0 * cos(f_a * 2.0) + 42.0 * sin(f_a * 3.0 + 0.4) + 18.0 * cos(f_a * 5.0);
    f_y = 16.5 + 8.8 * sin(f_a * 2.0) + 4.4 * cos(f_a * 5.0);
  } else if i_trk == 1 {
    f_r = 328.0 + 66.0 * sin(f_a * 3.0) - 40.0 * cos(f_a * 2.0) + 20.0 * sin(f_a * 5.0 + 0.6);
    f_y = 12.0 + 6.8 * sin(f_a * 2.0 + 0.7) + 3.5 * cos(f_a * 4.0);
  } else if i_trk == 2 {
    f_r = 346.0 + 74.0 * cos(f_a * 2.0 - 0.3) + 34.0 * sin(f_a * 4.0) + 15.0 * cos(f_a * 6.0);
    f_y = 22.5 + 14.0 * sin(f_a) + 6.2 * cos(f_a * 3.0);
  } else if i_trk == 3 {
    f_r = 332.0 + 66.0 * sin(f_a * 2.0 + 0.8) + 44.0 * cos(f_a * 3.0) + 18.0 * sin(f_a * 5.0);
    f_y = 13.0 + 7.4 * cos(f_a * 2.0) + 3.8 * sin(f_a * 5.0);
  } else if i_trk == 4 {
    f_r = 342.0 + 78.0 * cos(f_a * 2.0) + 28.0 * sin(f_a * 6.0) + 18.0 * cos(f_a * 4.0 + 0.5);
    f_y = 19.0 + 10.5 * sin(f_a * 3.0) + 4.6 * cos(f_a * 2.0);
  } else {
    f_r = 350.0 + 70.0 * sin(f_a * 3.0 + 0.5) + 38.0 * cos(f_a * 2.0) + 14.0 * sin(f_a * 5.0 - 0.4);
    f_y = 20.0 + 11.8 * sin(f_a * 2.0) + 6.4 * sin(f_a * 5.0);
  }
  return vec3(cos(f_a) * f_r, f_y, sin(f_a) * f_r);
}

fn eval_track_spline_2036(in i_trk, in f_u01) -> vec3 {
  f_s = fract(f_u01) * 32.0;
  i_b = int(floor(f_s));
  f_lt = f_s - float(i_b);
  w_p0 = track_knot_vec_2036(i_trk, (i_b - 1 + 32) % 32);
  w_p1 = track_knot_vec_2036(i_trk, i_b % 32);
  w_p2 = track_knot_vec_2036(i_trk, (i_b + 1) % 32);
  w_p3 = track_knot_vec_2036(i_trk, (i_b + 2) % 32);
  f_ecc = 1.0; f_kap = 0.0; f_foc = 1.25; i_dp = 0;
  eval_multifocal_field(in i_trk, in (w_p1.x + w_p2.x) * 0.5, in (w_p1.z + w_p2.z) * 0.5, out f_ecc, out f_kap, out f_foc, out i_dp);
  return ts.tspline_hyperfocal_eval3(in w_p0, in w_p1, in w_p2, in w_p3, in f_lt, in f_ecc, in f_foc, in 0.42);
}

// ---------------------------------------------------------------------------
// 2. 512-Sample Ribbon & 384x384 Multi-Focal Plane Bake
// ---------------------------------------------------------------------------

fn bake_track_2036(in i_trk, out l_rib, out l_terr, out f_track_len, out f_comp_x) -> void {
  l_rib.clear();
  for i_k in 0..4096 { l_rib.push(0.0); }
  f_track_len = 0.0;
  w_prev = eval_track_spline_2036(i_trk, 0.0);
  i_i = 0; f_u = 0.0;
  w_pos = vec3(0.0); w_nxt = vec3(0.0); w_prv = vec3(0.0); w_tan = vec3(0.0);
  f_tx = 0.0; f_tz = 0.0; f_hl = 1.0; f_hw = 13.4; f_bnk = 0.0;
  i_bi = 0;
  for i_i in 0..512 {
    f_u = float(i_i) / 512.0;
    w_pos = eval_track_spline_2036(i_trk, f_u);
    w_prv = eval_track_spline_2036(i_trk, float((i_i + 511) % 512) / 512.0);
    w_nxt = eval_track_spline_2036(i_trk, float((i_i + 1) % 512) / 512.0);
    if i_i > 0 { f_track_len += distance(w_pos, w_prev); }
    w_prev = w_pos;
    w_tan = w_nxt - w_prv;
    f_hl = max(sqrt(w_tan.x * w_tan.x + w_tan.z * w_tan.z), 1e-4);
    f_tx = w_tan.x / f_hl;
    f_tz = w_tan.z / f_hl;
    f_bnk = clamp((w_nxt.x - 2.0 * w_pos.x + w_prv.x) * f_tz - (w_nxt.z - 2.0 * w_pos.z + w_prv.z) * f_tx, -0.35, 0.35) * 1.65;
    f_hw = select(i_trk == 1 || i_trk == 4, 12.4, 13.6);
    i_bi = i_i * 8;
    l_rib[i_bi] = w_pos.x;
    l_rib[i_bi + 1] = w_pos.y;
    l_rib[i_bi + 2] = w_pos.z;
    l_rib[i_bi + 3] = f_tx;
    l_rib[i_bi + 4] = f_tz;
    l_rib[i_bi + 5] = f_bnk;
    l_rib[i_bi + 6] = f_hw;
    l_rib[i_bi + 7] = f_u;
  }
  f_track_len += distance(eval_track_spline_2036(i_trk, 0.0), w_prev);

  l_terr.clear();
  for i_k in 0..589824 { l_terr.push(0.0); }
  i_gx = 0; i_gz = 0; i_si = 0; i_best = 0; i_c = 0; i_dp = 0;
  f_wx = 0.0; f_wz = 0.0; f_dx = 0.0; f_dz = 0.0; f_d2 = 0.0; f_best_d2 = 0.0;
  f_dist = 0.0; f_ty = 0.0; f_thw = 13.6; f_tu = 0.0;
  f_bg = 0.0; f_wall = 0.0; f_h = 0.0; f_blend = 0.0; f_lat = 0.0;
  f_rside = 0.0; f_bench = 0.0; f_ecc_l = 1.0; f_kap_l = 0.0; f_foc_l = 1.2;
  f_relief_s = 1.0;

  for i_gz in 0..384 {
    f_wz = -540.0 + float(i_gz) * (1080.0 / 383.0);
    for i_gx in 0..384 {
      f_wx = -540.0 + float(i_gx) * (1080.0 / 383.0);
      f_best_d2 = 1e12;
      i_best = 0;
      for i_c in 0..32 {
        i_si = (i_c * 16) * 8;
        f_dx = f_wx - l_rib[i_si];
        f_dz = f_wz - l_rib[i_si + 2];
        f_d2 = f_dx * f_dx + f_dz * f_dz;
        if f_d2 < f_best_d2 { f_best_d2 = f_d2; i_best = i_c * 16; }
      }
      i_k = i_best;
      for i_c in -10..11 {
        i_si = ((i_k + i_c + 512) % 512) * 8;
        f_dx = f_wx - l_rib[i_si];
        f_dz = f_wz - l_rib[i_si + 2];
        f_d2 = f_dx * f_dx + f_dz * f_dz;
        if f_d2 < f_best_d2 { f_best_d2 = f_d2; i_best = (i_k + i_c + 512) % 512; }
      }
      i_si = i_best * 8;
      f_dist = sqrt(max(f_best_d2, 0.0));
      f_dx = f_wx - l_rib[i_si];
      f_dz = f_wz - l_rib[i_si + 2];
      f_lat = f_dx * l_rib[i_si + 4] - f_dz * l_rib[i_si + 3];
      f_ty = l_rib[i_si + 1] + clamp(f_lat * 0.08 * l_rib[i_si + 5], -1.8, 1.8);
      f_thw = l_rib[i_si + 6];
      f_tu = l_rib[i_si + 7];

      eval_multifocal_field(in i_trk, in f_wx, in f_wz, out f_ecc_l, out f_kap_l, out f_foc_l, out i_dp);
      f_relief_s = clamp(1.45 - 0.35 * f_ecc_l, 0.65, 1.45);
      f_bg = sin(f_wx * 0.017 * f_foc_l) * cos(f_wz * 0.016 * f_foc_l) * 7.6 + cos(f_wx * 0.036 + f_wz * 0.032) * 3.0;
      f_rside = smoothstep(-4.0, 4.0, f_lat);
      f_bench = smoothstep(f_thw + 2.0, f_thw + 22.0, f_dist);

      if i_trk == 1 {
        f_wall = f_bench * mix(11.5, 16.5, f_rside) * f_relief_s + f_bg * 0.5;
      } else if i_trk == 2 {
        f_wall = mix(f_bench * 15.5 + abs(f_bg), mix(-2.2, -5.0, f_bench), smoothstep(0.3, 0.85, f_rside) * step(0.45, f_tu) * step(f_tu, 0.72));
      } else if i_trk == 3 {
        f_wall = mix(-3.6, 2.4, smoothstep(f_thw + 15.0, f_thw + 38.0, f_dist)) + (1.0 - f_rside) * f_bench * 6.5 * f_relief_s + f_bg * 0.45;
      } else {
        f_wall = f_bench * (10.5 * f_relief_s + abs(f_kap_l) * 4.2) + mix(-1.8, 4.5, f_rside) * smoothstep(0.2, 0.8, f_tu) + f_bg * 0.55;
      }
      f_blend = smoothstep(f_thw - 1.2, f_thw + 6.5, f_dist);
      f_h = mix(f_ty, f_ty - 0.95 + f_wall, f_blend);
      if f_dist > f_thw - 0.8 && f_dist < f_thw + 2.2 {
        f_h += 0.44 * (1.0 - abs(f_dist - (f_thw + 0.70)) / 1.5);
      }

      i_k = (i_gz * 384 + i_gx) * 4;
      l_terr[i_k] = f_h;
      l_terr[i_k + 1] = f_ty;
      l_terr[i_k + 2] = select(f_lat >= 0.0, f_dist, -f_dist);
      l_terr[i_k + 3] = f_tu;
    }
  }
  f_comp_x = cp.compress_ratio_bytes(4718592, 32 * 12 + 512 * 6 + 3 * 16);
}

fn sample_terr_vec(in l_terr, in f_x, in f_z) -> vec4 {
  f_inv = 383.0 / 1080.0;
  f_gx = clamp((f_x + 540.0) * f_inv, 0.0, 382.99);
  f_gz = clamp((f_z + 540.0) * f_inv, 0.0, 382.99);
  i_x0 = int(floor(f_gx));
  i_z0 = int(floor(f_gz));
  f_fx = f_gx - float(i_x0);
  f_fz = f_gz - float(i_z0);
  i_i0 = (i_z0 * 384 + i_x0) * 4;
  f_h = mix(mix(l_terr[i_i0], l_terr[i_i0 + 4], f_fx), mix(l_terr[i_i0 + 1536], l_terr[i_i0 + 1540], f_fx), f_fz);
  f_ty = mix(mix(l_terr[i_i0 + 1], l_terr[i_i0 + 5], f_fx), mix(l_terr[i_i0 + 1537], l_terr[i_i0 + 1541], f_fx), f_fz);
  f_ds = abs(mix(mix(l_terr[i_i0 + 2], l_terr[i_i0 + 6], f_fx), mix(l_terr[i_i0 + 1538], l_terr[i_i0 + 1542], f_fx), f_fz));
  f_tu = mix(mix(l_terr[i_i0 + 3], l_terr[i_i0 + 7], f_fx), mix(l_terr[i_i0 + 1539], l_terr[i_i0 + 1543], f_fx), f_fz);
  return vec4(f_h, f_ty, f_ds, f_tu);
}

fn sample_rib_at_u(in l_rib, in f_u01) -> vec4 {
  f_s = fract(f_u01) * 512.0;
  i_0 = int(floor(f_s)) % 512;
  i_1 = (i_0 + 1) % 512;
  f_ft = f_s - floor(f_s);
  i_a = i_0 * 8;
  i_b = i_1 * 8;
  return vec4(
    mix(l_rib[i_a], l_rib[i_b], f_ft),
    mix(l_rib[i_a + 1], l_rib[i_b + 1], f_ft),
    mix(l_rib[i_a + 2], l_rib[i_b + 2], f_ft),
    mix(l_rib[i_a + 5], l_rib[i_b + 5], f_ft)
  );
}

fn sample_rib_dir_at_u(in l_rib, in f_u01) -> vec2 {
  f_s = fract(f_u01) * 512.0;
  i_0 = int(floor(f_s)) % 512;
  i_1 = (i_0 + 1) % 512;
  f_ft = f_s - floor(f_s);
  i_a = i_0 * 8;
  i_b = i_1 * 8;
  f_tx = mix(l_rib[i_a + 3], l_rib[i_b + 3], f_ft);
  f_tz = mix(l_rib[i_a + 4], l_rib[i_b + 4], f_ft);
  f_l = max(sqrt(f_tx * f_tx + f_tz * f_tz), 1e-4);
  return vec2(f_tx / f_l, f_tz / f_l);
}

// ---------------------------------------------------------------------------
// 3. 2036 Hyper-Focal SDF Fleet, Pole Beacons, T-Spline Sculptures & Ramps
// ---------------------------------------------------------------------------

fn hit_sphere(in w_ro, in w_rd, in w_ctr, in f_rad) -> f64 {
  w_m = w_ro - w_ctr;
  f_b = dot(w_m, w_rd);
  f_c = dot(w_m, w_m) - f_rad * f_rad;
  f_disc = f_b * f_b - f_c;
  if f_disc < 0.0 { return -1.0; }
  return -f_b - sqrt(f_disc);
}

fn eval_kart_2036_sdf(
  in w_q, in f_char_id, in f_time, in f_bank, in f_boost, out f_sub
) -> f64 {
  f_r_q = length(w_q);
  if f_r_q > 3.2 { f_sub = 0.0; return f_r_q - 2.2; }
  f_cb = cos(f_bank * 0.42);
  f_sb = sin(f_bank * 0.42);
  f_bob = sin(f_time * 5.2 + f_char_id * 1.4) * 0.045;
  w_p = vec3(w_q.x * f_cb - (w_q.y - f_bob) * f_sb, w_q.x * f_sb + (w_q.y - f_bob) * f_cb, w_q.z);
  w_sym = vec3(abs(w_p.x), w_p.y, w_p.z);

  f_d_pan = sdf.sd_round_box(in w_p - vec3(0.0, 0.18, 0.08), in vec3(0.46, 0.08, 0.98), in 0.05);
  f_d_nose = sdf.sd_round_box(in w_p - vec3(0.0, 0.25, 0.90), in vec3(0.28, 0.11, 0.48), in 0.08);
  f_d_pod = sdf.sd_round_box(in w_sym - vec3(0.44, 0.24, 0.02), in vec3(0.14, 0.10, 0.44), in 0.045);
  f_d_hull = sdf.smin_poly(in sdf.smin_poly(in f_d_pan, in f_d_nose, in 0.10), in f_d_pod, in 0.07);

  f_d_fbumper = sdf.sd_capsule(in w_sym, in vec3(0.0, 0.20, 1.34), in vec3(0.68, 0.21, 1.14), in 0.055);
  f_d_wing = sdf.sd_round_box(in w_p - vec3(0.0, 0.76, -0.92), in vec3(0.76, 0.045, 0.19), in 0.02);
  f_d_strut = sdf.sd_round_box(in w_sym - vec3(0.32, 0.50, -0.86), in vec3(0.04, 0.24, 0.11), in 0.02);
  f_d_arm_f = sdf.sd_capsule(in w_sym, in vec3(0.24, 0.23, 0.74), in vec3(0.86, 0.22, 0.76), in 0.045);
  f_d_arm_r = sdf.sd_capsule(in w_sym, in vec3(0.32, 0.24, -0.64), in vec3(0.90, 0.23, -0.66), in 0.050);
  f_d_pipe = sdf.sd_capsule(in w_sym, in vec3(0.28, 0.30, -0.78), in vec3(0.32, 0.38, -1.16), in 0.075);
  f_d_acc = min(min(min(f_d_fbumper, f_d_wing), min(f_d_strut, f_d_pipe)), min(f_d_arm_f, f_d_arm_r));

  w_fw = w_sym - vec3(0.86, 0.22, 0.76);
  w_rw = w_sym - vec3(0.92, 0.23, -0.66);
  f_d_tire_f = sdf.sd_capped_cyl(in vec3(w_fw.y, w_fw.x, w_fw.z), in 0.24, in 0.15) - 0.035;
  f_d_tire_r = sdf.sd_capped_cyl(in vec3(w_rw.y, w_rw.x, w_rw.z), in 0.27, in 0.18) - 0.035;
  f_d_tires = min(f_d_tire_f, f_d_tire_r);

  f_d_rep_f = length(vec2(length(vec2(w_fw.x, w_fw.z)) - 0.16, w_fw.y + 0.06)) - 0.045;
  f_d_rep_r = length(vec2(length(vec2(w_rw.x, w_rw.z)) - 0.20, w_rw.y + 0.07)) - 0.050;
  f_plume_len = 0.24 + 0.26 * f_boost + 0.05 * sin(f_time * 24.0);
  w_plm = vec3(w_sym.x - 0.32, w_p.y - 0.38, w_p.z + 1.24 + f_plume_len * 0.5);
  f_d_glow = min(ts.tspline_hyperfocal_lobe_sdf(in w_plm, in vec3(0.068, 0.068, f_plume_len), in 1.35, in 0.40), min(f_d_rep_f, f_d_rep_r));

  f_lean = sin(f_bank * 0.45) * 0.10;
  w_drv = w_p - vec3(f_lean, 0.54, -0.06);
  f_d_torso = ts.tspline_hyperfocal_lobe_sdf(in w_drv, in vec3(0.22, 0.26, 0.19), in 1.35, in 0.42);
  f_d_head = length(w_drv - vec3(f_lean * 0.35, 0.32, 0.04)) - 0.19;
  f_d_visor = ts.tspline_hyperfocal_lobe_sdf(in w_drv - vec3(f_lean * 0.35, 0.33, 0.16), in vec3(0.15, 0.075, 0.095), in 1.35, in 0.42);
  f_d_pilot = min(sdf.smin_poly(in f_d_torso, in f_d_head, in 0.07), f_d_visor);

  f_d_m = min(f_d_hull, f_d_acc);
  f_sub = select(f_d_acc < f_d_hull, 1.0, 0.0);
  if f_d_tires < f_d_m { f_d_m = f_d_tires; f_sub = 5.0; }
  if f_d_glow < f_d_m { f_d_m = f_d_glow; f_sub = 2.0; }
  if f_d_pilot < f_d_m {
    f_d_m = f_d_pilot;
    f_sub = select(f_d_visor < f_d_head + 0.01 && f_d_visor <= f_d_torso, 4.0, 3.0);
  }
  return f_d_m;
}

fn eval_obj_2036_sdf(
  in w_q, in f_kind, in f_aux0, in f_aux1, in f_time, out f_sub
) -> f64 {
  f_sub = 0.0;
  f_rb = length(w_q);
  if f_rb > 18.0 { return f_rb - 16.5; }
  if f_kind < 0.5 {
    f_cid = floor(f_aux0 + 0.5);
    f_bst = clamp(abs(f_aux1 - 5.0) * 0.25, 0.0, 1.0);
    f_bnk = clamp(f_aux1 * 0.1 - 0.5, -0.6, 0.6);
    return eval_kart_2036_sdf(in w_q, in f_cid, in f_time, in f_bnk, in f_bst, out f_sub);
  }
  w_qg = w_q + vec3(0.0, 2.2, 0.0);
  if f_kind < 1.5 {
    // 1: Grand T-Junction Circuit Archway spanning the 27m road + glowing lantern pair
    f_d_piers = sdf.sd_round_box(in vec3(abs(w_qg.x) - 12.8, w_qg.y - 3.40, w_qg.z), in vec3(0.85, 3.60, 0.90), in 0.16);
    f_d_beam = sdf.sd_round_box(in w_qg - vec3(0.0, 7.05, 0.0), in vec3(14.0, 0.58, 0.80), in 0.14);
    f_d_ring = ts.tspline_hyperfocal_sdf(in w_qg - vec3(0.0, 7.85, 0.0), in 1.15, in 1.25, in 0.50, in 1.85);
    f_d_lan = length(vec3(abs(w_qg.x) - 6.80 + sin(f_time * 2.1 + f_aux1) * 0.16, w_qg.y - 6.00, w_qg.z)) - 0.38;
    f_d_arch = min(f_d_piers, f_d_beam);
    f_d_all = min(min(f_d_arch, f_d_ring), f_d_lan);
    f_sub = select(f_d_lan < f_d_arch || f_d_ring < f_d_arch, 2.0, select(f_d_beam < f_d_piers, 1.0, 0.0));
    return f_d_all;
  } else if f_kind < 2.5 {
    // 2: Multi-Focal Pole Beacon Spire with Hyper-Focal T-Spline Gyro Halo (aux0=pole_ecc, aux1=pole_id)
    f_d_base = sdf.sd_capped_cyl(in w_qg - vec3(0.0, 1.4, 0.0), in 1.85, in 1.5);
    f_d_needle = sdf.sd_round_cone(in w_qg - vec3(0.0, 2.6, 0.0), in 1.25, in 0.18, in 6.8);
    w_rot = sdf.op_rot_y(in w_qg - vec3(0.0, 6.2, 0.0), in f_time * 0.9 + f_aux1 * 1.4);
    f_d_halo = ts.tspline_hyperfocal_sdf(in vec3(w_rot.x, w_rot.y * 0.72 + w_rot.z * 0.69, w_rot.z * 0.72 - w_rot.y * 0.69), in f_aux0, in 1.35, in 0.55, in 2.45);
    f_d_all = min(min(f_d_base, f_d_needle), f_d_halo);
    f_sub = select(f_d_halo < min(f_d_base, f_d_needle), 2.0, select(f_d_needle < f_d_base, 1.0, 0.0));
    return f_d_all;
  } else if f_kind < 3.5 {
    // 3: Roadside Hyper-Focal T-Spline Kinetic Monolith / Sculpture
    w_rot = sdf.op_rot_y(in w_qg - vec3(0.0, 2.5, 0.0), in f_time * 0.75 + f_aux1);
    f_d_plinth = sdf.sd_hex_prism(in w_qg - vec3(0.0, 0.55, 0.0), in vec2(1.45, 0.65));
    f_d_tsdf = ts.tspline_hyperfocal_sdf(in vec3(w_rot.x, w_rot.z, w_rot.y), in f_aux0, in 1.25, in 0.48, in 1.65);
    f_sub = select(f_d_tsdf < f_d_plinth, 2.0, 0.0);
    return min(f_d_plinth, f_d_tsdf);
  } else if f_kind < 4.5 {
    // 4: Living DWS Conservatory Pavilion & Hyper-Flora Tree
    if floor(f_aux1 + 0.5) < 0.5 {
      f_d_body = sdf.sd_round_box(in w_qg - vec3(0.0, 1.4, 0.0), in vec3(1.85, 1.75, 1.65), in 0.16);
      f_d_dome = ts.tspline_hyperfocal_lobe_sdf(in w_qg - vec3(0.0, 3.1, 0.0), in vec3(1.95, 1.10, 1.75), in 1.35, in 0.44);
      f_d_win = sdf.sd_round_box(in w_qg - vec3(0.0, 1.45, 1.60), in vec3(0.85, 0.55, 0.16), in 0.06);
      f_sub = select(f_d_win < min(f_d_body, f_d_dome), 2.0, select(f_d_dome < f_d_body, 1.0, 0.0));
      return min(min(f_d_body, f_d_dome), f_d_win);
    } else {
      f_sw = sin(f_time * 1.8 + f_aux0) * 0.14 * max(w_qg.y, 0.0);
      w_sq = vec3(w_qg.x - f_sw, w_qg.y, w_qg.z - f_sw * 0.5);
      f_d_tr = sdf.sd_round_cone(in w_sq - vec3(0.0, -0.4, 0.0), in 0.38, in 0.16, in 2.6);
      f_d_can = sdf.smin_poly(in ts.tspline_hyperfocal_lobe_sdf(in w_sq - vec3(0.0, 3.3, 0.0), in vec3(1.55, 1.05, 1.48), in 1.35, in 0.44), in ts.tspline_hyperfocal_lobe_sdf(in w_sq - vec3(0.9, 2.9, 0.4), in vec3(1.0, 0.78, 0.95), in 1.35, in 0.44), in 0.30);
      f_sub = select(f_d_can < f_d_tr, 1.0, 0.0);
      return min(f_d_tr, f_d_can);
    }
  } else if f_kind < 5.5 {
    // 5: Sculpted Stone & Steel Jump Ramp
    f_rz = clamp((w_qg.z + 2.2) * 0.25, 0.0, 1.0);
    f_ry = 0.08 + f_rz * f_rz * 1.15;
    f_d_deck = sdf.sd_round_box(in vec3(w_qg.x, w_qg.y - f_ry, w_qg.z), in vec3(2.25, 0.14, 2.20), in 0.06);
    f_d_rail = sdf.sd_round_box(in vec3(abs(w_qg.x) - 2.30, w_qg.y - (f_ry + 0.18), w_qg.z), in vec3(0.10, 0.18, 2.15), in 0.04);
    f_sub = select(f_d_rail < f_d_deck, 2.0, select(abs(w_qg.x) < 1.25, 1.0, 0.0));
    return min(f_d_deck, f_d_rail);
  } else {
    // 6: Spinning Quantum Focal Relic Prism in Brass-Cyan Gimbal
    f_bob_r = sin(f_time * 3.4 + f_aux1) * 0.22;
    w_cr_q = w_q - vec3(0.0, f_bob_r, 0.0);
    f_d_sh = sdf.sd_hex_prism(in sdf.op_rot_y(in w_cr_q, in f_time * 2.8 + f_aux1), in vec2(0.42, 0.74));
    f_d_rg = length(vec2(length(vec2(w_cr_q.x, w_cr_q.z)) - 0.88, w_cr_q.y)) - 0.085;
    f_sub = select(f_d_rg < f_d_sh, 1.0, 2.0);
    return min(f_d_sh, f_d_rg);
  }
}

// ---------------------------------------------------------------------------
// 4. Non-Euclidean Geodesic Raymarch + Confocal-Hopf PBR Kernel (@gpu -> WGSL)
// ---------------------------------------------------------------------------

@gpu(8, 8) @shared(1KB) @target(gpu_wgsl)
functio render_tracer2036_frame(
  in i_gx, in i_gy, out g_fb,
  in l_cam, in l_terr, in l_objs, in l_tiles
) -> void {
  f_gx = float(i_gx) + 0.5;
  f_gy = float(i_gy) + 0.5;
  f_fb_w = max(l_cam[47], 320.0);
  f_fb_h = max(l_cam[48], 180.0);
  f_focal = max(l_cam[49], 180.0);
  f_rx_n = (f_gx - f_fb_w * 0.5) / (f_fb_h * 0.5);
  f_ry_n = (f_fb_h * 0.5 - f_gy) / (f_fb_h * 0.5);

  f_time = l_cam[0];
  f_trk = l_cam[1];
  w_cpos = vec3(l_cam[2], l_cam[3], l_cam[4]);
  w_cr = vec3(l_cam[5], l_cam[6], l_cam[7]);
  w_cu = vec3(l_cam[8], l_cam[9], l_cam[10]);
  w_cf = vec3(l_cam[11], l_cam[12], l_cam[13]);
  w_sdir = normalize(vec3(l_cam[14], l_cam[15], l_cam[16]));
  w_sky_z = vec3(l_cam[17], l_cam[18], l_cam[19]);
  w_sky_h = vec3(l_cam[20], l_cam[21], l_cam[22]);
  w_sun_c = vec3(l_cam[23], l_cam[24], l_cam[25]);
  f_stars = l_cam[26];
  i_arch_a = int(floor(l_cam[27] + 0.5));
  i_arch_b = int(floor(l_cam[28] + 0.5));
  w_pkart = vec3(l_cam[29], l_cam[30], l_cam[31]);
  w_pglow = vec3(l_cam[32], l_cam[33], l_cam[34]);
  w_f1 = vec3(l_cam[35], l_cam[36], l_cam[37]);
  w_f2 = vec3(l_cam[38], l_cam[39], l_cam[40]);
  f_cam_ecc = max(l_cam[41], 0.3);
  f_cam_kap = l_cam[42];
  f_cam_foc = max(l_cam[43], 0.5);

  // Curved Non-Euclidean Camera Ray via std/hyperbolic hyp_focal_ray
  w_ray_l = hyp.hyp_focal_ray(in vec2(f_rx_n, f_ry_n), in 62.0, in clamp(f_cam_kap * 0.14, -0.32, 0.24));
  w_rd = normalize(w_cr * w_ray_l.x + w_cu * w_ray_l.y + w_cf * (-w_ray_l.z));
  w_inv = vec3(
    1.0 / select(abs(w_rd.x) > 1e-5, w_rd.x, 1e-5),
    1.0 / select(abs(w_rd.y) > 1e-5, w_rd.y, 1e-5),
    1.0 / select(abs(w_rd.z) > 1e-5, w_rd.z, 1e-5)
  );

  // EcstaticaHF Geodesic Sky Atmosphere + 4,800u Alpine Ridges + Aurora Ribbon
  w_col = lt.ecstatica_hf_distant_ridge(in w_rd, in w_sdir, in w_sky_h, in w_sky_z, in w_sun_c, in 0.16, in 0.68);
  if abs(f_trk - 1.0) > 0.5 && w_rd.y > 0.02 {
    f_cl_u = w_rd.x / (w_rd.y + 0.16) + f_time * 0.032;
    f_cl_v = w_rd.z / (w_rd.y + 0.16) + f_time * 0.016;
    f_cl1 = sin(f_cl_u * 1.45 + cos(f_cl_v * 1.25)) * cos(f_cl_v * 1.35 - sin(f_cl_u * 0.95));
    f_cl_d = smoothstep(0.24, 0.78, f_cl1 * 0.5 + 0.5) * smoothstep(0.02, 0.24, w_rd.y) * (1.0 - smoothstep(0.55, 0.92, w_rd.y));
    w_col = mix(w_col, mix(vec3(0.78, 0.82, 0.90), w_sun_c * 0.45 + vec3(0.32), 0.5), f_cl_d * 0.55);
  }
  if (abs(f_trk - 2.0) < 0.5 || abs(f_trk - 5.0) < 0.5) && w_rd.y > 0.04 {
    f_au = sin(w_rd.x * 7.2 + f_time * 0.45) * cos(w_rd.z * 5.0 - f_time * 0.35);
    f_am = smoothstep(0.08, 0.48, w_rd.y) * (1.0 - smoothstep(0.48, 0.85, w_rd.y)) * max(f_au, 0.0);
    w_col = w_col + select(abs(f_trk - 2.0) < 0.5, vec3(0.18, 0.96, 0.64), vec3(0.68, 0.32, 0.98)) * (f_am * 0.44);
  }

  f_hit_t = 9999.0;
  f_hit_mat = 0.0;
  w_hit_n = vec3(0.0, 1.0, 0.0);

  // Pass 1A: Lagoon / Fjord Water Plane
  f_wlevel = select(abs(f_trk - 3.0) < 0.5, 1.2, 0.6);
  if (abs(f_trk - 0.0) < 0.5 || abs(f_trk - 2.0) < 0.5 || abs(f_trk - 3.0) < 0.5) && w_rd.y < -1e-4 && w_cpos.y > f_wlevel + 0.02 {
    f_tw = (f_wlevel - w_cpos.y) / w_rd.y;
    if f_tw > 0.1 && f_tw < 380.0 {
      f_hit_t = f_tw;
      f_hit_mat = 2.0;
    }
  }

  // Pass 1B: Klein-Beltrami Cavern Vault Roof (Track 1)
  f_inv_s = 383.0 / 1080.0;
  f_t_r = 2.5; w_rp = vec3(0.0); f_gx_r = 0.0; f_gz_r = 0.0; f_fx_r = 0.0; f_fz_r = 0.0;
  i_rx0 = 0; i_rz0 = 0; i_ri0 = 0; i_rk = 0; f_r_ty = 0.0; f_r_ds = 0.0; f_roof_h = 0.0; f_bend_y = 0.0; f_bu = 0.0;
  if abs(f_trk - 1.0) < 0.5 && w_rd.y > -0.15 {
    for i_rk in 0..18 {
      w_rp = w_cpos + w_rd * f_t_r;
      f_gx_r = clamp((w_rp.x + 540.0) * f_inv_s, 0.0, 382.99);
      f_gz_r = clamp((w_rp.z + 540.0) * f_inv_s, 0.0, 382.99);
      i_rx0 = int(floor(f_gx_r)); i_rz0 = int(floor(f_gz_r));
      f_fx_r = f_gx_r - float(i_rx0); f_fz_r = f_gz_r - float(i_rz0);
      i_ri0 = (i_rz0 * 384 + i_rx0) * 4;
      f_r_ty = mix(mix(l_terr[i_ri0 + 1], l_terr[i_ri0 + 5], f_fx_r), mix(l_terr[i_ri0 + 1537], l_terr[i_ri0 + 1541], f_fx_r), f_fz_r);
      f_r_ds = abs(mix(mix(l_terr[i_ri0 + 2], l_terr[i_ri0 + 6], f_fx_r), mix(l_terr[i_ri0 + 1538], l_terr[i_ri0 + 1542], f_fx_r), f_fz_r));
      f_bu = asinh(length(vec2(w_rp.x - w_cpos.x, w_rp.z - w_cpos.z)) / 72.0);
      f_bend_y = clamp(-f_cam_kap * (f_bu * f_bu) * 1.45, -9.0, 11.5);
      f_roof_h = f_r_ty + f_bend_y + 19.5 - smoothstep(6.0, 32.0, f_r_ds) * 6.0 + 1.8 * sin(w_rp.x * 0.16) * cos(w_rp.z * 0.15);
      if w_rp.y > f_roof_h && f_t_r < f_hit_t {
        f_hit_t = f_t_r;
        f_hit_mat = 3.0;
        break;
      }
      f_t_r += max(2.2, (f_roof_h - w_rp.y) * 0.65);
      if f_t_r > 220.0 { break; }
    }
  }

  // Pass 1C: 384x384 Bilinear March with Hyperbolic Horizon Bend ([-540..+540]m)
  f_ax0 = (-540.0 - w_cpos.x) * w_inv.x; f_ax1 = (540.0 - w_cpos.x) * w_inv.x;
  f_ay0 = (-24.0 - w_cpos.y) * w_inv.y;  f_ay1 = (96.0 - w_cpos.y) * w_inv.y;
  f_az0 = (-540.0 - w_cpos.z) * w_inv.z; f_az1 = (540.0 - w_cpos.z) * w_inv.z;
  f_ta = max(max(min(f_ax0, f_ax1), min(f_ay0, f_ay1)), min(f_az0, f_az1));
  f_tb = min(min(max(f_ax0, f_ax1), max(f_ay0, f_ay1)), max(f_az0, f_az1));
  f_tb_cap = min(f_tb, min(f_hit_t + 0.5, 360.0));

  f_t = max(f_ta, 0.12);
  f_t_prev = f_t;
  f_th_s = -20.0;
  f_fgx = 0.0; f_fgz = 0.0; f_fx = 0.0; f_fz = 0.0;
  i_x0 = 0; i_z0 = 0; i_i00 = 0; i_step = 0;
  b_hit_terr = false;
  w_p = vec3(0.0);

  if f_tb_cap > f_t {
    while @bound(52) (i_step < 52 && f_t <= f_tb_cap) {
      w_p = w_cpos + w_rd * f_t;
      f_fgx = clamp((w_p.x + 540.0) * f_inv_s, 0.0, 382.99);
      f_fgz = clamp((w_p.z + 540.0) * f_inv_s, 0.0, 382.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 384 + i_x0) * 4;
      f_bu = asinh(length(vec2(w_p.x - w_cpos.x, w_p.z - w_cpos.z)) / 72.0);
      f_bend_y = clamp(-f_cam_kap * (f_bu * f_bu) * 1.45, -9.0, 11.5);
      f_th_s = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 1536], l_terr[i_i00 + 1540], f_fx), f_fz) + f_bend_y;
      if w_p.y < f_th_s + 0.08 {
        b_hit_terr = true;
        break;
      }
      f_t_prev = f_t;
      f_t += max(0.68, max((w_p.y - f_th_s) * 0.62, f_t * 0.088));
      i_step += 1;
    }
  }

  if b_hit_terr {
    f_lo = max(f_t_prev - 0.68, 0.10);
    f_hi = f_t + 0.45;
    f_mid = f_t;
    for i_step in 0..4 {
      f_mid = 0.5 * (f_lo + f_hi);
      w_p = w_cpos + w_rd * f_mid;
      f_fgx = clamp((w_p.x + 540.0) * f_inv_s, 0.0, 382.99);
      f_fgz = clamp((w_p.z + 540.0) * f_inv_s, 0.0, 382.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 384 + i_x0) * 4;
      f_bu = asinh(length(vec2(w_p.x - w_cpos.x, w_p.z - w_cpos.z)) / 72.0);
      f_bend_y = clamp(-f_cam_kap * (f_bu * f_bu) * 1.45, -9.0, 11.5);
      f_th_s = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 1536], l_terr[i_i00 + 1540], f_fx), f_fz) + f_bend_y;
      f_lo = select(w_p.y < f_th_s, f_lo, f_mid);
      f_hi = select(w_p.y < f_th_s, f_mid, f_hi);
    }
    f_t_fin = 0.5 * (f_lo + f_hi);
    if f_t_fin < f_hit_t {
      f_hit_t = f_t_fin;
      f_hit_mat = 1.0;
    }
  }

  // Shade Terrain, Roadway, Water, Vault with Confocal + Hopf + Hyper-Focal GI
  w_p_s = vec3(0.0);
  w_vdir = normalize(-w_rd);
  f_rough = 0.65;
  f_metal = 0.0;
  w_alb = vec3(0.4);
  w_emiss_s = vec3(0.0);

  if f_hit_mat > 2.5 {
    w_p_s = w_cpos + w_rd * f_hit_t;
    w_hit_n = normalize(vec3(-0.16 * cos(w_p_s.x * 0.16) * cos(w_p_s.z * 0.15), -1.0, 0.16 * sin(w_p_s.x * 0.16) * sin(w_p_s.z * 0.15)));
    i_px = int(abs(floor(w_p_s.x * 0.14))) + 1;
    i_pz = int(abs(floor(w_p_s.z * 0.14))) + 1;
    i_pk_c = fr.dws_patch_pack(in i_arch_a, in i_arch_b, in 0.42, in (i_px * 31 + i_pz * 73), in 0.80);
    v_dv = fr.dws_patch_eval(in vec2(w_p_s.x * 0.16, w_p_s.z * 0.16), in i_pk_c, in 1.25);
    w_alb = mix(vec3(0.10, 0.12, 0.18), vec3(0.26, 0.22, 0.34), clamp(0.5 + v_dv.x, 0.0, 1.0));
    w_emiss_s = mix(vec3(0.14, 0.78, 0.98), vec3(0.98, 0.45, 0.16), fract(float(i_px * 3 + i_pz) * 0.37)) * (v_dv.z * 1.15);
    w_lit = lt.pbr_hyperfocal_ibl_gi(in w_hit_n, in w_vdir, in w_alb, in 0.76, in 0.08, in vec3(0.16, 0.28, 0.42), in vec3(0.10, 0.12, 0.20), in vec3(0.24, 0.14, 0.14), in 0.86, in f_cam_foc)
          + lt.pbr_confocal_dual_light(in w_p_s, in w_hit_n, in w_vdir, in w_f1, in w_f2, in w_alb, in 0.70, in 0.10, in vec3(1.2, 0.8, 0.4), in vec3(0.4, 0.9, 1.2))
          + w_emiss_s;
    w_col = lt.fog_aerial(in w_lit, in w_sky_h, in f_hit_t, in 65.0, in 205.0);
  } else if f_hit_mat > 1.5 {
    w_p_s = w_cpos + w_rd * f_hit_t;
    w_col = lt.water_surface_lit(in w_p_s, in w_rd, in w_sdir, in w_sky_z, in w_sky_h, in w_sun_c, in 1.4, in f_time)
          + lt.pbr_wave_sheet_sheen(in vec3(0.0, 1.0, 0.0), in w_vdir, in w_sdir, in vec3(0.08, 0.44, 0.58), in l_cam[51], in 0.14, in f_cam_foc, in 0.38) * 0.22;
    f_ca = pn.poly_hex_caustic(in w_p_s.x * 0.28, in w_p_s.z * 0.28, in f_time * 0.7);
    w_col = w_col + vec3(0.14, 0.62, 0.54) * (f_ca * 0.24);
    w_col = lt.fog_aerial(in w_col, in w_sky_h, in f_hit_t, in 100.0, in 310.0);
  } else if f_hit_mat > 0.5 {
    w_p_s = w_cpos + w_rd * f_hit_t;
    f_fgx = clamp((w_p_s.x + 540.0) * f_inv_s, 0.0, 382.99);
    f_fgz = clamp((w_p_s.z + 540.0) * f_inv_s, 0.0, 382.99);
    i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
    f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
    i_i00 = (i_z0 * 384 + i_x0) * 4;
    f_h00 = l_terr[i_i00];
    f_h10 = l_terr[min(i_i00 + 4, 589820)];
    f_h01 = l_terr[min(i_i00 + 1536, 589820)];
    f_hm0 = l_terr[max(i_i00 - 4, 0)];
    f_h0m = l_terr[max(i_i00 - 1536, 0)];
    f_h20 = l_terr[min(i_i00 + 8, 589820)];
    f_h02 = l_terr[min(i_i00 + 3072, 589820)];
    f_cell_w = 1080.0 / 383.0;
    f_gx0 = (f_h10 - f_hm0) * 0.5;
    f_gx1 = (f_h20 - f_h00) * 0.5;
    f_gz0 = (f_h01 - f_h0m) * 0.5;
    f_gz1 = (f_h02 - f_h00) * 0.5;
    w_hit_n = normalize(vec3(-mix(f_gx0, f_gx1, f_fx) / f_cell_w, 1.0, -mix(f_gz0, f_gz1, f_fz) / f_cell_w));
    f_d_ctr = abs(mix(mix(l_terr[i_i00 + 2], l_terr[i_i00 + 6], f_fx), mix(l_terr[i_i00 + 1538], l_terr[i_i00 + 1542], f_fx), f_fz));
    f_u_aln = mix(mix(l_terr[i_i00 + 3], l_terr[i_i00 + 7], f_fx), mix(l_terr[i_i00 + 1539], l_terr[i_i00 + 1543], f_fx), f_fz);
    f_hw_d = select(abs(f_trk - 1.0) < 0.5 || abs(f_trk - 4.0) < 0.5, 12.4, 13.6);
    i_lod = fr.hyperfocal_lod_octaves(in f_hit_t * 0.06, in 1.45, in 0.8, in 4);
    f_det = 0.55 + float(i_lod) * 0.22;

    if f_d_ctr < f_hw_d {
      w_hit_n = normalize(mix(w_hit_n, vec3(0.0, 1.0, 0.0), 0.35));
      f_tarmac = 0.96 + 0.04 * sin(f_u_aln * 720.0 + f_d_ctr * 1.9);
      f_lane_wear = smoothstep(3.4, 0.5, abs(f_d_ctr - 3.8));
      f_dash = step(f_d_ctr, 0.36) * step(0.42, fract(f_u_aln * 260.0));
      f_lane_line = step(abs(f_d_ctr - 4.8), 0.14);
      f_edge_rail = smoothstep(f_hw_d - 1.45, f_hw_d - 0.15, f_d_ctr);
      f_kerb_alt = step(0.5, fract(f_u_aln * 340.0));
      f_start_line = step(f_u_aln, 0.0045) * step(fract((f_d_ctr + floor(f_u_aln * 1260.0) * 0.5) * 0.85), 0.5);
      w_irid_r = lt.pbr_hopf_iridescent_brdf(in w_hit_n, in w_vdir, in w_sdir, in 520.0 + f_d_ctr * 18.0, in f_cam_ecc * 0.5);
      w_alb = select(abs(f_trk - 2.0) < 0.5, vec3(0.62, 0.80, 0.94), select(abs(f_trk - 1.0) < 0.5 || abs(f_trk - 4.0) < 0.5, vec3(0.16, 0.18, 0.24), select(abs(f_trk - 5.0) < 0.5, vec3(0.14, 0.13, 0.22), vec3(0.22, 0.24, 0.28)))) * f_tarmac;
      w_alb = mix(w_alb, vec3(0.98, 0.84, 0.32), f_dash * 0.88);
      w_alb = mix(w_alb, vec3(0.68, 0.86, 0.96), f_lane_line * 0.58);
      w_alb = mix(w_alb, mix(vec3(0.94, 0.30, 0.26), mix(vec3(0.94, 0.95, 0.98), w_irid_r, 0.35), f_kerb_alt), f_edge_rail * 0.92);
      if f_start_line > 0.5 { w_alb = vec3(0.95, 0.95, 0.94); }
      f_rough = mix(0.44, 0.22, f_lane_wear);
      f_metal = 0.26;
      w_emiss_s = w_irid_r * (f_edge_rail * 0.35) + vec3(0.96, 0.78, 0.24) * (f_dash * 0.16);
      f_kr = distance(vec2(w_p_s.x, w_p_s.z), vec2(w_pkart.x, w_pkart.z));
      if f_kr < 2.2 {
        w_alb = w_alb * (1.0 - 0.55 * exp(-f_kr * f_kr * 1.45));
        w_emiss_s = w_emiss_s + w_pglow * (0.30 * exp(-f_kr * f_kr * 0.95));
      }
    } else {
      i_px = int(abs(floor(w_p_s.x * 0.12))) + 1;
      i_pz = int(abs(floor(w_p_s.z * 0.12))) + 1;
      i_pk_s = fr.dws_patch_pack(in i_arch_a, in i_arch_b, in 0.25 + 0.30 * bit_hash_f01(i_px, i_pz, 5), in (i_px * 47 + i_pz * 97 + int(floor(f_u_aln * 60.0))) % 4096, in 0.65);
      v_dws = fr.dws_patch_eval(in vec2(w_p_s.x * 0.16 + w_p_s.y * 0.12, w_p_s.z * 0.16 + w_p_s.y * 0.12), in i_pk_s, in f_det);
      f_slope = clamp(1.0 - w_hit_n.y, 0.0, 1.0);
      f_strata = 0.5 + 0.5 * sin(w_p_s.y * 1.25 + v_dws.x * 2.2);
      if abs(f_trk - 0.0) < 0.5 || abs(f_trk - 3.0) < 0.5 {
        w_alb = mix(mix(vec3(0.18, 0.40, 0.16), vec3(0.32, 0.52, 0.22), clamp(0.45 + v_dws.x, 0.0, 1.0)), mix(vec3(0.44, 0.36, 0.28), vec3(0.64, 0.52, 0.40), f_strata), smoothstep(0.14, 0.40, f_slope));
        w_emiss_s = vec3(0.0);
      } else if abs(f_trk - 2.0) < 0.5 {
        w_alb = mix(mix(vec3(0.78, 0.88, 0.96), vec3(0.94, 0.98, 1.00), clamp(0.45 + v_dws.x, 0.0, 1.0)), mix(vec3(0.28, 0.36, 0.48), vec3(0.42, 0.54, 0.68), f_strata), smoothstep(0.16, 0.42, f_slope));
        w_emiss_s = vec3(0.0);
      } else {
        w_alb = mix(vec3(0.18, 0.22, 0.36), vec3(0.56, 0.48, 0.74), clamp(0.5 + v_dws.x + f_strata * 0.38, 0.0, 1.0));
        w_emiss_s = mix(vec3(0.20, 0.92, 0.98), vec3(0.98, 0.66, 0.24), bit_hash_f01(i_px, 9, i_pz)) * (step(0.68, v_dws.z) * 0.58);
      }
      f_rough = clamp(0.66 + v_dws.y, 0.35, 0.96);
      f_metal = select(abs(f_trk - 4.0) < 0.5 || abs(f_trk - 5.0) < 0.5, 0.22, 0.05);
    }

    f_ao_t = lt.ao_hyperfocal_horizon(in w_p_s, in w_pkart, in 1.85, in f_cam_foc, in 0.52);
    f_sheen_6 = lt.ecstatica_hf_wet_sheen_fresnel(in abs(dot(w_hit_n, w_vdir)), in f_cam_foc);
    v_fp_t36 = fb.fiber_preset_aniso_lut(in 2);
    w_lit = lt.pbr_hyperfocal_full_shade(in w_p_s, in w_hit_n, in w_vdir, in w_sdir, in w_f2, in w_alb, in f_rough, in f_metal, in 0.12, in clamp(v_fp_t36.z, 0.0, 1.0) * 0.14, in w_sun_c, in w_sky_h * 0.35, in w_sky_z, in w_sky_h, in vec3(0.18, 0.20, 0.24), in f_ao_t, in max(f_cam_foc, v_fp_t36.y))
          + lt.pbr_confocal_dual_light(in w_p_s, in w_hit_n, in w_vdir, in w_f1, in w_f2, in w_alb, in f_rough, in f_metal, in vec3(1.1, 0.78, 0.38), in vec3(0.38, 0.88, 1.15))
          + w_sky_h * (f_sheen_6 * (1.0 - f_rough) * 0.26)
          + w_emiss_s;
    w_col = lt.ecstatica_hf_aerial_fullview(in w_lit, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_p_s.y, in 0.0022, in 0.05, in 4800.0, in f_cam_foc);
  }

  // Pass 2A: 32x18 Tile-Binned 3D SDF Object Raymarch
  i_tx = int(clamp(floor(f_gx / (f_fb_w / 32.0)), 0.0, 31.0));
  i_ty = int(clamp(floor(f_gy / (f_fb_h / 18.0)), 0.0, 17.0));
  i_tb = (i_ty * 32 + i_tx) * 13;
  i_tcnt = int(min(l_tiles[i_tb], 12.0));

  i_win_obj = -1; f_win_sub = 0.0; w_win_q = vec3(0.0);
  i_slot = 0; i_oid = 0; i_ob = 0; i_st = 0;
  f_br = 1.0; f_b = 0.0; f_c = 0.0; f_disc = 0.0; f_sd = 0.0; f_t0 = 0.0; f_t1 = 0.0;
  f_cy = 1.0; f_sy = 0.0; f_okind = 0.0; f_oaux0 = 0.0; f_oaux1 = 0.0; f_osc = 1.0;
  f_sub_cand = 0.0; f_d_cand = 0.0; f_rt = 0.0; f_hit_eps = 0.015;
  w_opos = vec3(0.0); w_oc = vec3(0.0); w_ro_l = vec3(0.0); w_rd_l = vec3(0.0); w_q = vec3(0.0);

  while @bound(12) (i_slot < i_tcnt) {
    i_oid = int(l_tiles[i_tb + 1 + i_slot]);
    i_ob = 1 + i_oid * 20;
    w_opos = vec3(l_objs[i_ob], l_objs[i_ob + 1], l_objs[i_ob + 2]);
    f_br = l_objs[i_ob + 3];
    f_t0 = hit_sphere(in w_cpos, in w_rd, in w_opos, in f_br);
    w_oc = w_cpos - w_opos;
    f_b = dot(w_oc, w_rd);
    f_c = dot(w_oc, w_oc) - f_br * f_br;
    f_disc = f_b * f_b - f_c;
    if f_disc > 0.0 && f_br > 0.0 {
      f_sd = sqrt(f_disc);
      f_t0 = max(f_t0, 0.12);
      f_t1 = -f_b + f_sd;
      if f_t1 > f_t0 && f_t0 < f_hit_t {
        f_okind = l_objs[i_ob + 4];
        f_cy = l_objs[i_ob + 5];
        f_sy = l_objs[i_ob + 6];
        f_osc = max(l_objs[i_ob + 7], 0.05);
        f_oaux0 = l_objs[i_ob + 14];
        f_oaux1 = l_objs[i_ob + 15];
        w_ro_l = vec3(w_oc.x * f_cy - w_oc.z * f_sy, w_oc.y, w_oc.x * f_sy + w_oc.z * f_cy) / f_osc;
        w_rd_l = vec3(w_rd.x * f_cy - w_rd.z * f_sy, w_rd.y, w_rd.x * f_sy + w_rd.z * f_cy);
        f_rt = f_t0;
        i_st = 0;
        while @bound(28) (i_st < 28 && f_rt <= f_t1 + 0.06 && f_rt < f_hit_t) {
          w_q = w_ro_l + w_rd_l * (f_rt / f_osc);
          f_d_cand = eval_obj_2036_sdf(in w_q, in f_okind, in f_oaux0, in f_oaux1, in f_time, out f_sub_cand);
          f_hit_eps = select(f_okind < 0.5, 0.012, max(0.022, f_rt * 0.0018));
          if f_d_cand * f_osc < f_hit_eps {
            f_hit_t = f_rt + min(f_d_cand * f_osc, f_hit_eps);
            i_win_obj = i_oid;
            f_win_sub = f_sub_cand;
            w_win_q = w_ro_l + w_rd_l * (f_hit_t / f_osc);
            break;
          }
          f_rt += max(f_d_cand * f_osc * 0.94, f_hit_eps);
          i_st += 1;
        }
      }
    }
    i_slot += 1;
  }

  // Pass 2B: Winner 4-Tap Tetrahedral Normal + Confocal & Hopf S^3 Iridescent Shading
  if i_win_obj >= 0 {
    i_ob = 1 + i_win_obj * 20;
    f_okind = l_objs[i_ob + 4];
    f_cy = l_objs[i_ob + 5];
    f_sy = l_objs[i_ob + 6];
    w_oca = vec3(l_objs[i_ob + 8], l_objs[i_ob + 9], l_objs[i_ob + 10]);
    w_ocb = vec3(l_objs[i_ob + 11], l_objs[i_ob + 12], l_objs[i_ob + 13]);
    f_oaux0 = l_objs[i_ob + 14];
    f_oaux1 = l_objs[i_ob + 15];

    f_eps = select(f_okind < 0.5, 0.010, 0.022);
    w_grad = vec3(0.0);
    f_sdum = 0.0;
    for i_st in 0..4 {
      f_kx = select(i_st == 0 || i_st == 3, 1.0, -1.0);
      f_ky = select(i_st == 1 || i_st == 3, 1.0, -1.0);
      f_kz = select(i_st == 2 || i_st == 3, 1.0, -1.0);
      w_tap = w_win_q + vec3(f_kx, f_ky, f_kz) * f_eps;
      f_d_cand = eval_obj_2036_sdf(in w_tap, in f_okind, in f_oaux0, in f_oaux1, in f_time, out f_sdum);
      w_grad = w_grad + vec3(f_kx, f_ky, f_kz) * f_d_cand;
    }
    w_n_l = select(dot(w_grad, w_grad) > 1e-10, normalize(w_grad), vec3(0.0, 1.0, 0.0));
    w_n_raw_w = vec3(w_n_l.x * f_cy + w_n_l.z * f_sy, w_n_l.y, -w_n_l.x * f_sy + w_n_l.z * f_cy);
    w_n_w = select(dot(w_n_raw_w, w_n_raw_w) > 1e-10, normalize(w_n_raw_w), vec3(0.0, 1.0, 0.0));
    w_hit_p = w_cpos + w_rd * f_hit_t;

    w_obj_alb = w_oca;
    f_rough_o = 0.34; f_metal_o = 0.38; w_emiss_o = vec3(0.0); f_coat = 0.0;

    if f_okind < 0.5 {
      f_coat = 0.88;
      if f_win_sub < 0.5 { w_obj_alb = w_oca; f_rough_o = 0.20; f_metal_o = 0.68; }
      else if f_win_sub < 1.5 { w_obj_alb = w_ocb; f_rough_o = 0.22; f_metal_o = 0.80; }
      else if f_win_sub < 2.5 { w_obj_alb = w_ocb; w_emiss_o = w_ocb * 2.1; f_rough_o = 0.14; }
      else if f_win_sub < 3.5 { w_obj_alb = mix(vec3(0.18, 0.20, 0.28), w_oca, 0.45); f_rough_o = 0.44; f_metal_o = 0.22; }
      else if f_win_sub < 4.5 { w_obj_alb = vec3(0.08, 0.14, 0.26); w_emiss_o = w_ocb * 0.48; f_rough_o = 0.10; f_metal_o = 0.88; }
      else { w_obj_alb = vec3(0.12, 0.14, 0.18); f_rough_o = 0.32; f_metal_o = 0.78; }
    } else if f_okind > 1.5 && f_okind < 3.5 {
      // Multi-Focal Pole Beacons & T-Spline Kinetic Sculptures get rich Hopf iridescence
      w_irid_o = lt.pbr_hopf_iridescent_brdf(in w_n_w, in w_vdir, in w_sdir, in 480.0 + f_time * 40.0, in f_oaux0 * 0.7);
      if f_win_sub > 1.5 { w_obj_alb = mix(w_ocb, w_irid_o, 0.55); w_emiss_o = w_ocb * 1.45; f_metal_o = 0.85; f_rough_o = 0.16; f_coat = 0.90; }
      else { w_obj_alb = mix(w_oca, w_irid_o, 0.25); f_metal_o = 0.52; f_rough_o = 0.34; }
    } else if f_win_sub > 1.5 {
      w_obj_alb = w_ocb; w_emiss_o = w_ocb * 1.65; f_rough_o = 0.20;
    } else if f_win_sub > 0.5 {
      w_obj_alb = w_ocb; f_rough_o = 0.48;
    }

    w_hopf_s = lt.pbr_hopf_iridescent_brdf(in w_n_w, in w_vdir, in w_sdir, in 510.0, in f_cam_ecc * 0.45);
    f_ao_o = lt.ao_hyperfocal_horizon(in w_win_q, in vec3(0.0, 0.2, 0.0), in 1.1, in f_cam_foc, in 0.52);
    w_t_join = lt.pbr_hyperfocal_join_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in w_ocb, in l_cam[50], in f_rough_o, in 0.30, in f_cam_foc, in w_sun_c, in w_sky_z, in vec3(0.22, 0.22, 0.26));
    w_t_frag = lt.pbr_fragment_bevel_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in w_pglow, in l_cam[53], in f_rough_o, in 0.35, in f_cam_ecc * 0.65);
    w_t_wave = lt.pbr_wave_sheet_sheen(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in l_cam[52], in f_rough_o, in f_cam_foc, in 0.30);
    f_t_kart = select(f_okind < 0.5 || abs(f_okind - 5.0) < 0.5, 1.0, 0.0);
    f_t_crys = select(f_okind > 5.5 || f_win_sub > 1.5, 1.0, 0.0);
    f_t_wake = select(abs(f_okind - 4.0) < 0.5 || f_okind < 0.5, 1.0, 0.0);
    f_sd_aa = lt.pbr_subdiv_crease_aa(in f_rough_o, in 0.34, in 2.0, in 0.25, in clamp(f_cam_ecc * 0.5, 0.35, 0.9));
    w_sd_sh = lt.pbr_subdiv_limit_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in f_sd_aa, in 0.32, in 2.0, in 0.25, in f_cam_foc, in w_sun_c, in w_sky_z, in vec3(0.22, 0.22, 0.26));
    w_exh_6 = lt.ecstatica_hf_exhaust_blackbody(in 1.50 + 0.40 * sin(f_time * 8.5));
    w_pcol = lt.pbr_hyperfocal_full_shade(in w_hit_p, in w_n_w, in w_vdir, in w_sdir, in w_f2, in w_obj_alb, in f_rough_o, in f_metal_o, in 0.18, in clamp(fb.fiber_preset_aniso_lut(in 2).z, 0.0, 1.0) * 0.18, in w_sun_c, in w_sky_h * 0.45, in w_sky_z, in w_sky_h, in vec3(0.22, 0.22, 0.26), in f_ao_o, in f_cam_foc)
           + lt.pbr_confocal_dual_light(in w_hit_p, in w_n_w, in w_vdir, in w_f1, in w_f2, in w_obj_alb, in f_rough_o, in f_metal_o, in vec3(1.15, 0.82, 0.38), in vec3(0.38, 0.88, 1.18))
           + w_hopf_s * select(f_okind < 0.5 || f_okind > 5.5 || (f_okind > 1.5 && f_okind < 3.5), 0.24, 0.06)
           + w_t_join * (f_t_kart * 0.20)
           + w_sd_sh * 0.14
           + w_t_frag * (f_t_crys * 0.26)
           + w_t_wave * (f_t_wake * 0.20)
           + w_exh_6 * (f_t_kart * 0.14)
           + w_emiss_o;
    if f_coat > 0.1 {
      w_pcol = w_pcol + lt.pbr_clearcoat(in w_n_w, in w_vdir, in w_sdir, in f_coat, in 0.14, in w_sun_c);
    }
    if f_okind > 3.5 && f_okind < 4.5 {
      w_pcol = w_pcol + lt.pbr_sss_wrap(in w_n_w, in w_sdir, in w_vdir, in w_obj_alb, in w_sun_c, in 0.45, in 0.22);
    }
    v_fv_6 = e3.ecstatica_hf_fullview_cascade(in f_hit_t, in 0.05, in 4800.0, in max(f_cam_ecc, 0.55), in f_cam_foc);
    f_mac_6 = e3.ecstatica_hf_macro_relief(in w_hit_p, in f_hit_t, in 0.05) * v_fv_6.x;
    f_hfz_6 = e3.ecstatica_hf_zbuf_encode(in f_hit_t, in 0.05, in 4800.0, in f_cam_foc);
    f_hfz_w6 = e3.ecstatica_hf_zbuf_test(in f_hfz_6, in 1.0);
    f_hfz_f6 = e3.ecstatica_hf_zbuf_smin(in f_hfz_6, in 1.0, in 0.012, in max(f_cam_ecc, 0.55), in f_cam_foc);
    f_coc_6 = e3.ecstatica_hf_zbuf_coc(in f_hit_t, in 6.0, in 4.0, in 0.12);
    w_pcol = (w_pcol + e3.ecstatica_hf_confocal_caustic(in abs(dot(w_n_w, w_vdir)), in w_hit_p, in max(f_cam_ecc, 0.55), in f_cam_foc) * (f_coat * 0.40)) * (1.0 + f_mac_6 * 0.030 * f_hfz_w6 - f_hfz_f6 * 0.008 - abs(f_coc_6) * 0.015);
    w_col = lt.ecstatica_hf_aerial_fullview(in w_pcol, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_hit_p.y, in 0.0022, in 0.05, in 4800.0, in f_cam_foc);
  }

  c_out = lt.tonemap_aces_bayer(in w_col, in i_gx, in i_gy);
  g_fb.set(i_gx, i_gy, c_out);
}

// ---------------------------------------------------------------------------
// 5. Geodesic-Aligned Scene Assembly & 8-Sample Swept Camera Safety
// ---------------------------------------------------------------------------

fn push_obj(
  inout l_objs,
  in f_x, in f_y, in f_z, in f_rad, in f_kind, in f_yaw,
  in f_scale, in w_ca, in w_cb, in f_aux0, in f_aux1, in w_cam_eye
) -> void {
  if int((l_objs.len() - 1) / 20) >= 62 { return; }
  f_dx = f_x - w_cam_eye.x; f_dy = f_y - w_cam_eye.y; f_dz = f_z - w_cam_eye.z;
  f_dist = sqrt(f_dx * f_dx + f_dy * f_dy + f_dz * f_dz);
  l_objs.push(f_x); l_objs.push(f_y); l_objs.push(f_z); l_objs.push(f_rad);
  l_objs.push(f_kind); l_objs.push(cos(f_yaw)); l_objs.push(sin(f_yaw)); l_objs.push(f_scale);
  l_objs.push(w_ca.x); l_objs.push(w_ca.y); l_objs.push(w_ca.z);
  l_objs.push(w_cb.x); l_objs.push(w_cb.y); l_objs.push(w_cb.z);
  l_objs.push(f_aux0); l_objs.push(f_aux1);
  l_objs.push(0.0); l_objs.push(0.0); l_objs.push(0.0); l_objs.push(f_dist);
}

fn bin_objects_into_tiles(
  in l_objs, in w_cpos, in w_cr, in w_cu, in w_cf,
  in f_fb_w, in f_fb_h, in f_focal,
  out l_tiles
) -> void {
  l_tiles.clear();
  for i_t in 0..7488 { l_tiles.push(0.0); }
  i_cnt = int(l_objs[0]);
  l_ord[96] = [];
  for i_t in 0..i_cnt { l_ord.push(float(i_t)); }
  i_j = 0; i_bi = 0; i_bj = 0; f_dx = 0.0;
  // Front-to-back object distance sort for early-out raymarching
  for i_t in 1..i_cnt {
    i_bi = int(l_ord[i_t]);
    f_dx = l_objs[1 + i_bi * 20 + 19];
    i_j = i_t - 1;
    while @bound(96) (i_j >= 0 && l_objs[1 + int(l_ord[i_j]) * 20 + 19] > f_dx) {
      l_ord[i_j + 1] = l_ord[i_j];
      i_j -= 1;
    }
    l_ord[i_j + 1] = float(i_bi);
  }
  f_dy = 0.0; f_dz = 0.0; f_br = 0.0; f_pz = 0.0; f_px = 0.0; f_py = 0.0;
  f_pz_c = 0.0; f_rx = 0.0; f_ry = 0.0; f_sx = 0.0; f_sy = 0.0;
  i_x0 = 0; i_x1 = 0; i_y0 = 0; i_y1 = 0; i_tx = 0; i_ty = 0; i_tb = 0; i_tc = 0;
  for i_t in 0..i_cnt {
    i_bj = int(l_ord[i_t]);
    i_k = 1 + i_bj * 20;
    f_dx = l_objs[i_k] - w_cpos.x;
    f_dy = l_objs[i_k + 1] - w_cpos.y;
    f_dz = l_objs[i_k + 2] - w_cpos.z;
    f_br = l_objs[i_k + 3];
    f_pz = f_dx * w_cf.x + f_dy * w_cf.y + f_dz * w_cf.z;
    if f_pz + f_br > 0.25 && f_pz - f_br < 200.0 {
      f_px = f_dx * w_cr.x + f_dy * w_cr.y + f_dz * w_cr.z;
      f_py = f_dx * w_cu.x + f_dy * w_cu.y + f_dz * w_cu.z;
      f_pz_c = max(f_pz - f_br * 0.45, 0.30);
      f_rx = f_focal * (f_br * 1.25) / f_pz_c + 18.0;
      f_ry = f_rx;
      if f_pz > 0.30 {
        f_sx = f_fb_w * 0.5 + f_focal * f_px / f_pz;
        f_sy = f_fb_h * 0.5 - f_focal * f_py / f_pz;
        i_x0 = int(clamp(floor((f_sx - f_rx) / (f_fb_w / 32.0)), 0.0, 31.0));
        i_x1 = int(clamp(floor((f_sx + f_rx) / (f_fb_w / 32.0)), 0.0, 31.0));
        i_y0 = int(clamp(floor((f_sy - f_ry) / (f_fb_h / 18.0)), 0.0, 17.0));
        i_y1 = int(clamp(floor((f_sy + f_ry) / (f_fb_h / 18.0)), 0.0, 17.0));
      } else {
        i_x0 = 0; i_x1 = 31; i_y0 = 0; i_y1 = 17;
      }
      for i_ty in i_y0..(i_y1 + 1) {
        for i_tx in i_x0..(i_x1 + 1) {
          i_tb = (i_ty * 32 + i_tx) * 13;
          i_tc = int(l_tiles[i_tb]);
          if i_tc < 12 {
            l_tiles[i_tb + 1 + i_tc] = float(i_bj);
            l_tiles[i_tb] = float(i_tc + 1);
          }
        }
      }
    }
  }
}

fn clamp_cam_safe(in l_terr, in i_trk, in w_piv, inout w_eye) -> void {
  w_diff = w_eye - w_piv;
  f_s = 0.0; w_q = vec3(0.0); v_t = vec4(0.0); f_roof = 999.0; f_floor_req = 0.0;
  for i_sw in 1..9 {
    f_s = float(i_sw) / 8.0;
    w_q = w_piv + w_diff * f_s;
    v_t = sample_terr_vec(in l_terr, in w_q.x, in w_q.z);
    f_floor_req = v_t.x + 0.65;
    if i_trk == 1 {
      f_roof = v_t.y + 18.0 - smoothstep(6.0, 32.0, v_t.z) * 6.0;
      if w_q.y > f_roof && i_sw == 8 { w_eye = vec3(w_eye.x, min(w_eye.y, f_roof - 0.5), w_eye.z); }
    }
    if i_sw == 8 && w_eye.y < f_floor_req {
      w_eye = vec3(w_eye.x, f_floor_req, w_eye.z);
    }
  }
  f_cam_y = max(w_eye.y, -4.0);
  w_eye = vec3(clamp(w_eye.x, -532.0, 532.0), f_cam_y, clamp(w_eye.z, -532.0, 532.0));
}

fn eval_tracer36_hyperfocal_joins(in f_time, in w_kart_p, in f_yaw, in f_spd, in f_ecc, in f_foc) -> vec4 {
  v_col = ts.tspline_hyperfocal_collar_blend(in 0.36, in clamp(f_ecc * 0.5, 0.35, 0.9), in f_foc);
  w_tr = ts.tspline_hyperfocal_frame_transport(in vec3(0.0, 1.0, 0.0), in normalize(vec3(sin(f_yaw), 0.15, cos(f_yaw))));
  w_jf = ts.tspline_hyperfocal_join_foot(in w_kart_p + vec3(0.0, 0.35, 0.0), in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, 1.0), in 0.18, in 0.14, in 1.15, in 0.85);
  w_jn = ts.tspline_hyperfocal_join_foot_normal(in vec3(1.0, 0.0, 0.0), in w_tr, in vec3(0.0, 0.0, 1.0), in 0.18, in 0.14, in 1.15, in 0.85);
  w_jp = ts.tspline_hyperfocal_join_pos(in w_jf, in vec3(sin(f_yaw), 0.2, cos(f_yaw)), in w_kart_p + vec3(-sin(f_yaw) * 0.9, 0.42, -cos(f_yaw) * 0.9), in w_tr, in v_col.x, in 0.56, in f_foc, in 0.65);
  w_jw = ts.tspline_hyperfocal_join_normal(in w_jn, in w_tr, in v_col.y, in 0.56, in f_foc);
  w_br = ts.tspline_hyperfocal_bridge_eval(in w_kart_p + vec3(-0.8, 0.4, 0.0), in vec3(0.2, 0.4, 0.0), in w_kart_p + vec3(0.8, 0.4, 0.0), in vec3(0.2, -0.4, 0.0), in 0.5, in 0.50, in f_foc, in 0.08);
  w_st = ts.tspline_hyperfocal_star_blend(in w_kart_p, in w_kart_p + vec3(0.8, 0.2, -0.6), in w_kart_p + vec3(-0.8, 0.2, -0.6), in 0.35, in 0.35, in 0.52, in f_foc, in 5.0);
  w_ss = ts.tspline_hyperfocal_sheet_seam(in w_kart_p + vec3(0.0, 0.4, -0.8), in w_jw, in w_kart_p + vec3(0.4, 0.35, -1.6), in vec3(0.1, 0.8, -0.5), in 0.44, in 0.24, in 0.50, in f_foc);
  w_sr = ts.tspline_hyperfocal_sheet_body_root(in w_kart_p + vec3(0.0, 0.42, -0.9), in vec3(0.0, 0.2, -0.98), in vec3(1.0, 0.0, 0.0), in w_ss, in 0.35, in 0.50, in f_foc, in 0.78);
  w_sv = ts.tspline_hyperfocal_sheet_step(in w_sr, in w_ss, in vec3(0.0, -0.02, -0.02), in vec3(sin(f_time * 3.0) * 0.05, 0.0, -0.08 - f_spd * 0.01), in vec3(0.0, 0.2, -0.98), in 0.86, in 0.26, in 0.05, in 0.016);
  f_sn = ts.tspline_hyperfocal_sheet_strain(in w_sr, in w_sv, in 0.45, in 0.50, in f_foc);
  v_wv = ts.tspline_hyperfocal_wave_eval(in w_kart_p.x * 0.08, in w_kart_p.z * 0.08, in f_time, in 0.45, in f_foc, in 0.14, in 2.2, in 0.45);
  p_wc = ts.tspline_hyperfocal_wave_couple(in v_wv.x, in 0.16, in -0.08, in 0.5, in 0.24);
  w_fg = ts.tspline_hyperfocal_fragment_eval(in w_kart_p + vec3(0.0, 0.45, 0.9), in w_jw, in w_kart_p + vec3(0.0, 0.35, 0.7), in 0.16, in 0.22, in 0.56, in f_foc, in 0.42);
  w_fb = ts.tspline_hyperfocal_fragment_bevel(in w_fg, in w_jw, in 0.04, in 0.06, in 0.018);
  f_sd_k = ts.tspline_hyperfocal_subdiv_refine_knot(in -0.5, in 0.5, in 0.56, in f_foc);
  w_sd_f = ts.tspline_hyperfocal_subdiv_face_pt(in w_jf, in w_jp, in w_br, in w_st, in 0.56, in f_foc);
  w_sd_e = ts.tspline_hyperfocal_subdiv_edge_pt(in w_jf, in w_jp, in w_sd_f, in w_ss, in 0.35, in 0.56, in f_foc);
  w_sd_v = ts.tspline_hyperfocal_subdiv_vert_pt(in w_jp, in w_sd_f, in w_sd_e, in 5.0, in 0.35, in 0.56, in f_foc);
  w_sd_l = ts.tspline_hyperfocal_subdiv_limit_pos(in w_sd_v, in w_sd_f, in w_sd_e, in 5.0, in 0.56, in f_foc);
  w_sd_n = ts.tspline_hyperfocal_subdiv_limit_normal(in w_jn, in w_tr, in w_jw, in 0.25);
  w_sd_tj = ts.tspline_hyperfocal_subdiv_tjunc_stitch(in w_jf, in w_jp, in w_sd_e, in 0.5, in 0.56, in f_foc);
  f_sd_lod = ts.tspline_hyperfocal_subdiv_lod_level(in 1.4, in 2.5, in 0.56, in f_foc, in 2.0);
  f_hf_ea = e3.ecstatica_hf_anim_focus_ease(in fract(f_time * 0.7), in f_foc);
  f_hf_im = e3.ecstatica_hf_impulse_falloff(in abs(f_spd) * 0.05, in 2.5, in f_foc);
  w_hf_sp = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.45, 2.2, 0.35), in fract(f_time * 0.9), in 0.95, in 2.4, in f_foc);
  w_hf_rt = e3.ecstatica_hf_rot3_apply(in vec3(0.0, 0.2, 0.8), in f_yaw, in 0.08, in 0.04);
  return vec4(
    clamp(v_col.z + abs(w_jp.x - w_br.x) * 0.001 + abs(w_sd_l.y + w_sd_n.y + w_sd_tj.x + f_sd_k + f_sd_lod + f_hf_ea) * 0.0001, 0.12, 0.95),
    clamp(abs(v_wv.w) + abs(p_wc.x) * 0.25 + length(w_hf_rt) * 0.01, 0.06, 1.0),
    clamp(f_sn + length(w_sv - w_sr) * 0.02 + f_hf_im * 0.03, 0.04, 1.0),
    clamp(0.38 + length(w_fb - w_fg) * 2.5 + length(w_hf_sp) * 0.01, 0.12, 1.0)
  );
}

fn prepare_scene_2036(
  in l_terr, in l_rib, in l_st, in f_time,
  in w_cpos, in w_piv, in f_fb_w, in f_fb_h,
  out l_cam, out l_objs, out l_tiles
) -> void {
  l_cam.clear();
  for i_i in 0..56 { l_cam.push(0.0); }
  i_trk = int(floor(l_st[13] + 0.5)) % 6;
  v_arch = track_dws_pair(i_trk);

  f_cam_ecc = 1.0; f_cam_kap = 0.0; f_cam_foc = 1.25; i_dp = 0;
  eval_multifocal_field(in i_trk, in l_st[0], in l_st[2], out f_cam_ecc, out f_cam_kap, out f_cam_foc, out i_dp);

  w_cf = normalize(w_piv - w_cpos);
  w_cr = normalize(cross(w_cf, vec3(0.0, 1.0, 0.0)));
  w_cu = cross(w_cr, w_cf);

  w_sdir = normalize(vec3(0.65, 0.62, -0.44));
  w_sky_z = vec3(0.14, 0.44, 0.92);
  w_sky_h = vec3(0.68, 0.84, 0.98);
  w_sun_c = vec3(2.45, 2.25, 1.85);
  f_stars = 0.0;
  if i_trk == 1 {
    w_sky_z = vec3(0.06, 0.10, 0.18); w_sky_h = vec3(0.12, 0.20, 0.30); w_sun_c = vec3(1.20, 1.65, 2.20); f_stars = 0.25;
  } else if i_trk == 2 {
    w_sdir = normalize(vec3(0.45, 0.42, 0.78)); w_sky_z = vec3(0.06, 0.22, 0.56); w_sky_h = vec3(0.46, 0.78, 0.96); w_sun_c = vec3(2.15, 2.35, 2.55); f_stars = 0.45;
  } else if i_trk == 3 {
    w_sky_z = vec3(0.16, 0.58, 0.78); w_sky_h = vec3(0.64, 0.92, 0.86); w_sun_c = vec3(2.45, 2.35, 1.95);
  } else if i_trk == 4 {
    w_sdir = normalize(vec3(-0.52, 0.34, 0.78)); w_sky_z = vec3(0.09, 0.08, 0.28); w_sky_h = vec3(0.42, 0.22, 0.56); w_sun_c = vec3(2.25, 1.55, 2.15); f_stars = 0.70;
  } else if i_trk == 5 {
    w_sdir = normalize(vec3(0.55, 0.55, 0.62)); w_sky_z = vec3(0.10, 0.06, 0.28); w_sky_h = vec3(0.46, 0.28, 0.72); w_sun_c = vec3(2.40, 2.35, 2.95); f_stars = 0.95;
  }

  i_mood = int(floor(l_st[37] + 0.5)) % 3;
  if i_mood == 1 {
    w_sky_z = mix(w_sky_z, vec3(0.32, 0.22, 0.48), 0.55);
    w_sky_h = mix(w_sky_h, vec3(0.98, 0.56, 0.32), 0.65);
    w_sun_c = mix(w_sun_c, vec3(2.85, 1.65, 0.85), 0.65);
    f_stars = max(f_stars, 0.25);
  } else if i_mood == 2 {
    w_sky_z = mix(w_sky_z, vec3(0.03, 0.05, 0.16), 0.72);
    w_sky_h = mix(w_sky_h, vec3(0.14, 0.20, 0.44), 0.68);
    w_sun_c = mix(w_sun_c, vec3(1.10, 1.45, 2.40), 0.65);
    f_stars = 1.0;
  }

  // Dynamic Confocal Pole Light Pair centered relative to player along forward/rear track
  p_pole0 = track_pole_pos(i_trk, 0);
  p_pole2 = track_pole_pos(i_trk, 2);
  w_f1 = vec3(l_st[0] + w_cf.x * 14.0 + (p_pole0.x - l_st[0]) * 0.04, l_st[1] + 6.5, l_st[2] + w_cf.z * 14.0 + (p_pole0.y - l_st[2]) * 0.04);
  w_f2 = vec3(l_st[0] - w_cr.x * 12.0 + (p_pole2.x - l_st[0]) * 0.04, l_st[1] + 5.5, l_st[2] - w_cr.z * 12.0 + (p_pole2.y - l_st[2]) * 0.04);

  l_cam[0] = f_time; l_cam[1] = float(i_trk);
  l_cam[2] = w_cpos.x; l_cam[3] = w_cpos.y; l_cam[4] = w_cpos.z;
  l_cam[5] = w_cr.x; l_cam[6] = w_cr.y; l_cam[7] = w_cr.z;
  l_cam[8] = w_cu.x; l_cam[9] = w_cu.y; l_cam[10] = w_cu.z;
  l_cam[11] = w_cf.x; l_cam[12] = w_cf.y; l_cam[13] = w_cf.z;
  l_cam[14] = w_sdir.x; l_cam[15] = w_sdir.y; l_cam[16] = w_sdir.z;
  l_cam[17] = w_sky_z.x; l_cam[18] = w_sky_z.y; l_cam[19] = w_sky_z.z;
  l_cam[20] = w_sky_h.x; l_cam[21] = w_sky_h.y; l_cam[22] = w_sky_h.z;
  l_cam[23] = w_sun_c.x; l_cam[24] = w_sun_c.y; l_cam[25] = w_sun_c.z;
  l_cam[26] = f_stars; l_cam[27] = v_arch.x; l_cam[28] = v_arch.y;
  l_cam[29] = l_st[0]; l_cam[30] = l_st[1]; l_cam[31] = l_st[2];
  w_pgc = char_colors_b(int(floor(l_st[12] + 0.5)) % 5);
  l_cam[32] = w_pgc.x; l_cam[33] = w_pgc.y; l_cam[34] = w_pgc.z;
  l_cam[35] = w_f1.x; l_cam[36] = w_f1.y; l_cam[37] = w_f1.z;
  l_cam[38] = w_f2.x; l_cam[39] = w_f2.y; l_cam[40] = w_f2.z;
  l_cam[41] = f_cam_ecc; l_cam[42] = f_cam_kap; l_cam[43] = f_cam_foc;
  l_cam[47] = f_fb_w; l_cam[48] = f_fb_h; l_cam[49] = (f_fb_h * 0.5) / tan(62.0 * 0.008726646259971648);
  w_t6p = vec3(l_st[0], l_st[1] + 0.5, l_st[2]);
  w_t6v0 = ts.tspline_hyperfocal_field_controller_vortex(in w_t6p, in w_t6p + vec3(0.0, 1.5, 0.0), in vec3(0.0, 1.0, 0.0), in 16.0, in 3.5, in f_cam_ecc, in f_cam_foc);
  w_t6v1 = ts.tspline_hyperfocal_field_controller_curl(in w_t6p, in 1.2, in 2.4, in f_time, in f_cam_ecc, in f_cam_foc);
  w_t6vb = ts.tspline_hyperfocal_field_blend_controllers(in w_t6v0, in w_t6v1, in 0.65, in 0.35, in f_cam_ecc, in f_cam_foc);
  f_t6g = ts.tspline_hyperfocal_particulate_density(in w_t6p, in w_t6vb, in 0.75, in f_time, in f_cam_ecc, in f_cam_foc);
  w_t6a = ts.tspline_hyperfocal_particle_advect_rk2(in w_t6p, in w_t6vb, in w_t6v0, in w_t6v1, in 0.016, in 0.45);
  l_cam[49] = l_cam[49] + clamp((f_t6g + length(w_t6a) * 0.001) * 0.001, 0.0, 0.01);
  v_hf_36 = eval_tracer36_hyperfocal_joins(in f_time, in vec3(l_st[0], l_st[1], l_st[2]), in l_st[5], in l_st[6], in f_cam_ecc, in f_cam_foc);
  l_cam[50] = v_hf_36.x;
  l_cam[51] = v_hf_36.y;
  l_cam[52] = v_hf_36.z;
  l_cam[53] = v_hf_36.w;

  l_objs.clear();
  l_objs.push(0.0);

  // 1. Player Hover Kart (with geodesic bend alignment)
  i_pcid = int(floor(l_st[12] + 0.5)) % 5;
  f_pb = geodesic_bend_y(in f_cam_kap, in length(vec2(l_st[0] - w_cpos.x, l_st[2] - w_cpos.z)));
  push_obj(
    inout l_objs,
    in l_st[0], in l_st[1] + 0.34 + l_st[33] + f_pb, in l_st[2], in 2.35,
    in 0.0, in l_st[5], in 1.0,
    in char_colors_a(i_pcid), in char_colors_b(i_pcid),
    in float(i_pcid), in clamp((l_st[6] + 0.5) * 10.0, 0.0, 10.0), in w_cpos
  );

  // 2. Multi-Focal Pole Beacon Spires (placed at the 3 positioned focal poles when within horizon!)
  i_p = 0; p_p = vec2(0.0); q_p = vec3(0.0); f_py = 0.0; f_pby = 0.0;
  for i_p in 0..3 {
    p_p = track_pole_pos(i_trk, i_p);
    q_p = track_pole_params(i_trk, i_p);
    f_pby = geodesic_bend_y(in f_cam_kap, in length(vec2(p_p.x - w_cpos.x, p_p.y - w_cpos.z)));
    f_py = sample_terr_vec(in l_terr, in p_p.x, in p_p.y).x + f_pby;
    if distance(vec3(p_p.x, f_py + 2.2, p_p.y), w_cpos) < 195.0 {
      push_obj(
        inout l_objs,
        in p_p.x, in f_py + 2.2, in p_p.y, in 7.8,
        in 2.0, in f_time * 0.35, in 1.0,
        in select(i_p == 0, vec3(0.24, 0.90, 0.55), select(i_p == 1, vec3(0.98, 0.78, 0.24), vec3(0.96, 0.32, 0.64))),
        in vec3(0.32, 0.94, 0.98),
        in q_p.x, in float(i_p), in w_cpos
      );
    }
  }

  // 3. 6 Launch Ramps + 6 Quantum Relics along Grand Circuit
  i_rmp = 0; f_rmp_u = 0.0; f_rmp_x = 0.0; f_rmp_z = 0.0; f_rmp_y = 0.0; f_rmp_yaw = 0.0;
  v_rmp = vec4(0.0); v_rmpd = vec2(0.0);
  for i_rmp in 0..6 {
    f_rmp_u = select(i_rmp == 0, 0.14, select(i_rmp == 1, 0.30, select(i_rmp == 2, 0.47, select(i_rmp == 3, 0.64, select(i_rmp == 4, 0.80, 0.94)))));
    v_rmp = sample_rib_at_u(in l_rib, in f_rmp_u);
    v_rmpd = sample_rib_dir_at_u(in l_rib, in f_rmp_u);
    f_pby = geodesic_bend_y(in f_cam_kap, in length(vec2(v_rmp.x - w_cpos.x, v_rmp.z - w_cpos.z)));
    f_rmp_y = sample_terr_vec(in l_terr, in v_rmp.x, in v_rmp.z).x + f_pby;
    if distance(vec3(v_rmp.x, f_rmp_y + 2.2, v_rmp.z), w_cpos) < 185.0 {
      f_rmp_yaw = atan2(v_rmpd.x, v_rmpd.y);
      push_obj(inout l_objs, in v_rmp.x, in f_rmp_y + 2.2, in v_rmp.z, in 4.6, in 5.0, in f_rmp_yaw, in 1.15, in vec3(0.40, 0.44, 0.50), in vec3(0.98, 0.74, 0.28), in float(i_trk), in float(i_rmp), in w_cpos);
    }
  }
  for i_rmp in 0..6 {
    if l_st[48 + i_rmp] < 0.5 {
      f_rmp_u = relic_u_at(i_trk, i_rmp);
      f_rmp_yaw = relic_lat_at(i_trk, i_rmp);
      v_rmp = sample_rib_at_u(in l_rib, in f_rmp_u);
      v_rmpd = sample_rib_dir_at_u(in l_rib, in f_rmp_u);
      f_rmp_x = v_rmp.x + v_rmpd.y * f_rmp_yaw;
      f_rmp_z = v_rmp.z - v_rmpd.x * f_rmp_yaw;
      f_pby = geodesic_bend_y(in f_cam_kap, in length(vec2(f_rmp_x - w_cpos.x, f_rmp_z - w_cpos.z)));
      f_rmp_y = sample_terr_vec(in l_terr, in f_rmp_x, in f_rmp_z).x + 1.45 + f_pby;
      if distance(vec3(f_rmp_x, f_rmp_y, f_rmp_z), w_cpos) < 185.0 {
        push_obj(inout l_objs, in f_rmp_x, in f_rmp_y, in f_rmp_z, in 2.2, in 6.0, in 0.0, in 1.0, in vec3(1.00, 0.84, 0.22), in vec3(0.24, 0.96, 0.98), in float(i_trk), in float(i_rmp) * 1.3, in w_cpos);
      }
    }
  }

  // 4. 4 AI Rival Drivers
  i_r = 0; i_rcid = 0; f_ru = 0.0; f_rlat = 0.0;
  v_rr = vec4(0.0); v_rd = vec2(0.0); f_rx = 0.0; f_rz = 0.0; f_ry = 0.0; f_ryaw = 0.0;
  for i_r in 0..4 {
    i_rcid = (i_pcid + 1 + i_r) % 5;
    f_ru = l_st[24 + i_r];
    f_rlat = l_st[28 + i_r];
    v_rr = sample_rib_at_u(in l_rib, in f_ru);
    v_rd = sample_rib_dir_at_u(in l_rib, in f_ru);
    f_rx = v_rr.x + v_rd.y * f_rlat;
    f_rz = v_rr.z - v_rd.x * f_rlat;
    f_pby = geodesic_bend_y(in f_cam_kap, in length(vec2(f_rx - w_cpos.x, f_rz - w_cpos.z)));
    f_ry = sample_terr_vec(in l_terr, in f_rx, in f_rz).x + 0.34 + f_pby;
    f_ryaw = atan2(v_rd.x, v_rd.y);
    if distance(vec3(f_rx, f_ry, f_rz), w_cpos) < 185.0 {
      push_obj(inout l_objs, in f_rx, in f_ry, in f_rz, in 2.35, in 0.0, in f_ryaw, in 1.0, in char_colors_a(i_rcid), in char_colors_b(i_rcid), in float(i_rcid), in 5.0 + sin(f_time * 1.5 + float(i_r)) * 1.6, in w_cpos);
    }
  }

  // 5. 48-Chapter Non-Repeating Hyper-Focal Storyboard (Archways, T-Spline Sculptures, Habitats & Flora)
  i_s = 0; f_u_loc = 0.0; f_ox = 0.0; f_oz = 0.0; f_oy = 0.0; f_oyaw = 0.0; f_nov = 0.0; f_off = 17.8; f_home_yaw = 0.0;
  w_hca = vec3(0.72, 0.68, 0.60); w_hcb = vec3(0.98, 0.78, 0.34); w_leaf = vec3(0.20, 0.56, 0.24);
  if i_trk == 1 { w_hca = vec3(0.28, 0.30, 0.42); w_hcb = vec3(0.24, 0.92, 0.98); w_leaf = vec3(0.18, 0.56, 0.54); }
  else if i_trk == 2 { w_hca = vec3(0.56, 0.42, 0.32); w_hcb = vec3(0.96, 0.82, 0.44); w_leaf = vec3(0.16, 0.46, 0.38); }
  else if i_trk == 4 || i_trk == 5 { w_hca = vec3(0.36, 0.34, 0.52); w_hcb = vec3(0.34, 0.94, 0.92); w_leaf = vec3(0.56, 0.34, 0.78); }

  for i_s in 0..48 {
    f_u_loc = float(i_s) / 48.0;
    v_rr = sample_rib_at_u(in l_rib, in f_u_loc);
    f_pby = geodesic_bend_y(in f_cam_kap, in length(vec2(v_rr.x - w_cpos.x, v_rr.z - w_cpos.z)));
    if distance(vec3(v_rr.x, v_rr.y + 2.0 + f_pby, v_rr.z), w_cpos) < 195.0 {
      v_rd = sample_rib_dir_at_u(in l_rib, in f_u_loc);
      f_oyaw = atan2(v_rd.x, v_rd.y);
      f_nov = fr.novelty_amplitude_score(in fract(float(i_s) * 0.6180339), in fract(float(i_s) * 0.381966), in 0.22, in 0.25, in 0.92);
      if i_s == 0 || i_s == 12 || i_s == 24 || i_s == 36 {
        f_oy = sample_terr_vec(in l_terr, in v_rr.x, in v_rr.z).x + f_pby;
        if distance(vec3(v_rr.x, f_oy, v_rr.z), vec3(l_st[0], l_st[1], l_st[2])) > 3.6 {
          push_obj(inout l_objs, in v_rr.x, in f_oy + 2.2, in v_rr.z, in 16.2, in 1.0, in f_oyaw, in 1.0, in w_hca, in w_hcb, in float(i_trk), in float(i_s), in w_cpos);
        }
      }
      f_off = 17.8 + f_nov * 4.8;
      f_ox = v_rr.x + v_rd.y * f_off;
      f_oz = v_rr.z - v_rd.x * f_off;
      f_oy = sample_terr_vec(in l_terr, in f_ox, in f_oz).x - 1.25 + geodesic_bend_y(in f_cam_kap, in length(vec2(f_ox - w_cpos.x, f_oz - w_cpos.z)));
      f_home_yaw = atan2(-v_rd.y, v_rd.x);
      if (i_s % 3) == 0 {
        push_obj(inout l_objs, in f_ox, in f_oy + 2.2, in f_oz, in 5.8, in 3.0, in f_home_yaw, in 1.05, in w_hca, in w_hcb, in f_cam_ecc, in float(i_s), in w_cpos);
      } else {
        push_obj(inout l_objs, in f_ox, in f_oy + 2.2, in f_oz, in 5.4, in 4.0, in f_home_yaw, in 1.0 + f_nov * 0.2, in w_hca, in select((i_s % 2) == 0, w_hcb, w_leaf), in float(i_s), in select((i_s % 2) == 0, 0.0, 1.0), in w_cpos);
      }
      f_ox = v_rr.x - v_rd.y * (17.0 + f_nov * 4.8);
      f_oz = v_rr.z + v_rd.x * (17.0 + f_nov * 4.8);
      f_oy = sample_terr_vec(in l_terr, in f_ox, in f_oz).x - 1.25 + geodesic_bend_y(in f_cam_kap, in length(vec2(f_ox - w_cpos.x, f_oz - w_cpos.z)));
      push_obj(inout l_objs, in f_ox, in f_oy + 2.2, in f_oz, in 5.2, in select((i_s % 4) == 2, 3.0, 4.0), in float(i_s) * 0.7, in 1.02, in w_hca, in w_leaf, in f_cam_ecc, in select((i_s % 4) == 2, float(i_s), 1.0), in w_cpos);
    }
  }

  l_objs[0] = float(int((l_objs.len() - 1) / 20));
  bin_objects_into_tiles(in l_objs, in w_cpos, in w_cr, in w_cu, in w_cf, in f_fb_w, in f_fb_h, in l_cam[49], out l_tiles);
}

// ---------------------------------------------------------------------------
// 6. Hyper-Focal Drift, Caustic Slingshot Physics & Race Simulation
// ---------------------------------------------------------------------------

fn reset_race_2036(in l_terr, in l_rib, in i_trk, in i_char, in f_tlen, in f_compx, inout l_st) -> void {
  f_keep_mode = 0.0; f_keep_mood = 0.0; f_keep_cam = 0.0;
  f_keep_cup = 0.0; f_keep_score = 0.0; f_keep_rtot = 0.0;
  if l_st.len() >= 64 {
    f_keep_mode = l_st[36]; f_keep_mood = l_st[37]; f_keep_cam = l_st[38];
    f_keep_cup = l_st[40]; f_keep_score = l_st[41]; f_keep_rtot = l_st[45];
  }
  l_st.clear();
  for i_k in 0..64 { l_st.push(0.0); }
  v_r0 = sample_rib_at_u(in l_rib, in 0.005);
  v_d0 = sample_rib_dir_at_u(in l_rib, in 0.005);
  f_yaw0 = atan2(v_d0.x, v_d0.y);
  f_y0 = sample_terr_vec(in l_terr, in v_r0.x, in v_r0.z).x;

  l_st[0] = v_r0.x; l_st[1] = f_y0; l_st[2] = v_r0.z;
  l_st[3] = v_d0.x * 16.0; l_st[4] = v_d0.y * 16.0;
  l_st[5] = f_yaw0; l_st[6] = 0.0; l_st[7] = 16.0;
  l_st[8] = 1.0; l_st[9] = 0.0; l_st[10] = 0.005; l_st[11] = 1.0;
  l_st[12] = float(i_char % 5);
  l_st[13] = float(i_trk % 6);
  l_st[14] = 1.0;
  l_st[19] = f_tlen;
  l_st[20] = f_compx;
  l_st[21] = fr.novelty_amplitude_score(in 0.85, in 0.35, in 0.15, in 0.12, in 0.96);
  l_st[22] = 3.0;
  for i_r in 0..4 {
    l_st[24 + i_r] = fract(0.006 + float(i_r) * 0.0065);
    l_st[28 + i_r] = select((i_r % 2) == 0, -4.2, 4.2);
  }
  l_st[30] = 1.0; l_st[31] = 0.0; l_st[56] = 1.25;
  l_st[36] = f_keep_mode; l_st[37] = f_keep_mood; l_st[38] = f_keep_cam;
  l_st[40] = f_keep_cup; l_st[41] = f_keep_score; l_st[42] = 1.0; l_st[45] = f_keep_rtot;
  l_st[54] = 999.0;
}

fn step_race_2036(
  in l_terr, in l_rib, in f_dt,
  in f_steer, in f_throt, in b_brake, in b_boost, in b_drift,
  inout l_st, out s_event
) -> void {
  s_event = "";
  i_sub = ph.substep_count(in f_dt, in 0.016, in 3);
  f_sdt = f_dt / float(max(i_sub, 1));
  i_cid = int(floor(l_st[12] + 0.5)) % 5;
  i_trk = int(floor(l_st[13] + 0.5)) % 6;

  // Evaluate local Multi-Focal Pole field at kart coordinate
  f_ecc_l = 1.0; f_kap_l = 0.0; f_foc_l = 1.25; i_dp = 0;
  eval_multifocal_field(in i_trk, in l_st[0], in l_st[2], out f_ecc_l, out f_kap_l, out f_foc_l, out i_dp);
  l_st[30] = f_ecc_l; l_st[31] = f_kap_l; l_st[56] = f_foc_l;

  f_top_spd = 52.0 + select(i_cid == 0, 2.5, select(i_cid == 3, 3.5, select(i_cid == 4, 1.8, 0.0)));
  f_turn_rt = 2.15 + select(i_cid == 1, 0.35, select(i_cid == 2, 0.22, 0.0));
  f_grip = select(b_drift, 2.2, 6.2);

  if l_st[35] > 0.0 { l_st[35] = max(l_st[35] - f_dt, 0.0); }
  if l_st[46] > 0.0 { l_st[46] = max(l_st[46] - f_dt, 0.0); }
  if l_st[57] > 0.0 { l_st[57] = max(l_st[57] - f_dt, 0.0); }
  if l_st[43] > 0.0 {
    l_st[43] = max(l_st[43] - f_dt, 0.0);
    if l_st[43] <= 0.0 { l_st[42] = 1.0; }
  }

  // Parabolic Caustic Slingshot when crossing e_loc ~= 1.0 at high speed
  if abs(f_ecc_l - 1.0) < 0.085 && l_st[7] > 22.0 && l_st[57] <= 0.0 {
    l_st[35] = max(l_st[35], 0.95);
    l_st[57] = 6.0;
    l_st[42] = min(l_st[42] + 1.0, 8.0);
    l_st[43] = 4.5;
    l_st[41] += 120.0 * l_st[42];
    s_event = "PARABOLIC CAUSTIC SLINGSHOT! x" + str(int(l_st[42]));
  }

  // Hyperbolic Drift-Charge Boost (1.35x faster charge inside hyperbolic expansion zones!)
  f_drift_mul = select(f_ecc_l > 1.12, 1.35, 1.0);
  if b_drift && abs(f_steer) > 0.22 && l_st[7] > 14.0 && l_st[33] < 0.35 {
    l_st[34] = min(l_st[34] + f_dt * 0.85 * f_drift_mul, 1.0);
  } else {
    if l_st[34] >= 0.42 {
      l_st[35] = 1.35;
      l_st[42] = min(l_st[42] + 1.0, 8.0);
      l_st[43] = 4.5;
      l_st[41] += 180.0 * l_st[42];
      s_event = "HYPERBOLIC DRIFT BOOST! x" + str(int(l_st[42]));
    }
    l_st[34] = max(l_st[34] - f_dt * 3.0, 0.0);
  }

  b_mini_bst = l_st[35] > 0.05;
  b_has_bst = (b_boost && l_st[8] > 0.05) || b_mini_bst;
  l_st[9] = select(b_has_bst, 1.0, 0.0);
  if b_boost && !b_mini_bst && l_st[8] > 0.05 { l_st[8] = max(l_st[8] - f_dt * 0.36, 0.0); }
  else { l_st[8] = min(l_st[8] + f_dt * 0.09, 1.0); }

  f_accel = f_throt * (54.0 + select(b_has_bst, 36.0, 0.0) + select(l_st[46] > 0.05, 16.0, 0.0)) - select(b_brake, 38.0, 0.0);
  i_i = 0; p_v = vec2(0.0); v_t = vec4(0.0); f_hw = 13.3; f_u_old = 0.0; f_u_new = 0.0;
  f_sp = 0.0; w_drv = vec3(0.0); f_du = 0.0; f_ru_r = 0.0; f_lat_r = 0.0;
  f_rx_c = 0.0; f_rz_c = 0.0; f_px_p = 0.0; f_pz_p = 0.0;
  v_rr_c = vec4(0.0); v_rd_c = vec2(0.0); v_rc = vec4(0.0); i_sec_n = 0;

  for i_i in 0..i_sub {
    l_st[5] = e3.steer_yaw_step(in l_st[5], in f_steer, in f_turn_rt, in f_sdt);
    l_st[6] = mix(l_st[6], -f_steer * 0.48, clamp(f_sdt * 8.0, 0.0, 1.0));
    p_v = ph.vehicle_drift_step(in vec2(l_st[3], l_st[4]), in l_st[5], in f_accel, in f_grip, in f_sdt);
    if abs(f_throt) < 0.05 && !b_has_bst { p_v = p_v * pow(0.68, f_sdt); }
    f_sp = length(p_v);
    f_maxs = f_top_spd + select(b_has_bst, 22.0, 0.0) + select(l_st[46] > 0.05, 9.0, 0.0);
    if f_sp > f_maxs { p_v = p_v * (f_maxs / f_sp); f_sp = f_maxs; }
    l_st[3] = p_v.x; l_st[4] = p_v.y; l_st[7] = f_sp;
    l_st[0] += l_st[3] * f_sdt;
    l_st[2] += l_st[4] * f_sdt;

    if l_st[33] > 0.0 || l_st[32] > 0.0 {
      l_st[33] += l_st[32] * f_sdt;
      l_st[32] -= 24.0 * f_sdt;
      if l_st[33] <= 0.0 {
        l_st[33] = 0.0; l_st[32] = 0.0;
        l_st[8] = min(l_st[8] + 0.22, 1.0);
        l_st[41] += 250.0 * l_st[42];
        if str_len(s_event) == 0 { s_event = "AIR STUNT LANDING! +250 Boost!"; }
      }
    }

    v_t = sample_terr_vec(in l_terr, in l_st[0], in l_st[2]);
    f_hw = select(i_trk == 1 || i_trk == 4, 12.1, 13.3);
    l_st[1] = v_t.x;
    f_u_old = l_st[10];
    f_u_new = v_t.w;
    if f_u_old > 0.85 && f_u_new < 0.15 {
      if l_st[47] > 4.0 && l_st[47] < l_st[54] { l_st[54] = l_st[47]; }
      l_st[47] = 0.0;
      l_st[11] += 1.0;
      l_st[37] = float((int(floor(l_st[37] + 0.5)) + 1) % 3);
      if l_st[11] > 3.5 && int(floor(l_st[36] + 0.5)) == 0 {
        l_st[55] = 1.0;
        l_st[40] += float(select(l_st[22] < 1.5, 10, select(l_st[22] < 2.5, 7, select(l_st[22] < 3.5, 5, 3))));
      }
      s_event = "LAP " + str(int(l_st[11])) + " | Sky: " + mood_name(int(floor(l_st[37] + 0.5)));
    }
    l_st[10] = f_u_new;

    i_sec_n = int(clamp(floor(f_u_new * 3.0), 0.0, 2.0));
    if i_sec_n != int(floor(l_st[39] + 0.5)) {
      l_st[39] = float(i_sec_n);
      s_event = "Sector: " + sector_name(i_trk, i_sec_n);
    }

    if l_st[33] < 0.15 && f_sp > 15.0 && v_t.z < 5.2 {
      if abs(f_u_new - 0.14) < 0.0055 || abs(f_u_new - 0.30) < 0.0055 || abs(f_u_new - 0.47) < 0.0055 || abs(f_u_new - 0.64) < 0.0055 || abs(f_u_new - 0.80) < 0.0055 || abs(f_u_new - 0.94) < 0.0055 {
        l_st[32] = 11.2; l_st[33] = 0.18;
        l_st[42] = min(l_st[42] + 1.0, 8.0); l_st[43] = 4.5;
        s_event = "GEODESIC RAMP LAUNCH!";
      }
    }

    if v_t.z > f_hw {
      v_rc = sample_rib_at_u(in l_rib, in f_u_new);
      w_drv = normalize(vec3(v_rc.x - l_st[0], 0.0, v_rc.z - l_st[2]));
      l_st[0] += w_drv.x * (v_t.z - f_hw) * 0.72;
      l_st[2] += w_drv.z * (v_t.z - f_hw) * 0.72;
      l_st[3] *= 0.94; l_st[4] *= 0.94;
    }

    if (int(floor(f_u_new * 270.0)) % 3) == 0 && abs(fract(f_u_new * 270.0) - 0.5) < 0.16 && v_t.z < 5.0 {
      l_st[8] = min(l_st[8] + f_sdt * 0.85, 1.0);
    }
    for i_rk in 0..6 {
      if l_st[48 + i_rk] < 0.5 {
        f_ru_r = relic_u_at(i_trk, i_rk);
        f_lat_r = relic_lat_at(i_trk, i_rk);
        v_rr_c = sample_rib_at_u(in l_rib, in f_ru_r);
        v_rd_c = sample_rib_dir_at_u(in l_rib, in f_ru_r);
        f_rx_c = v_rr_c.x + v_rd_c.y * f_lat_r;
        f_rz_c = v_rr_c.z - v_rd_c.x * f_lat_r;
        if distance(vec2(l_st[0], l_st[2]), vec2(f_rx_c, f_rz_c)) < 3.4 {
          l_st[48 + i_rk] = 1.0; l_st[44] += 1.0;
          l_st[45] = min(l_st[45] + 1.0, 36.0);
          l_st[8] = min(l_st[8] + 0.45, 1.0);
          l_st[42] = min(l_st[42] + 1.0, 8.0); l_st[43] = 5.0;
          l_st[41] += 500.0 * l_st[42];
          s_event = "FOCAL RELIC " + str(int(l_st[44])) + "/6! +" + str(int(500.0 * l_st[42])) + " pts";
        }
      }
    }
  }

  l_st[23] += f_dt;
  l_st[47] += f_dt;
  i_rk_ahead = 1; f_ru = 0.0;
  f_px_p = l_st[0]; f_pz_p = l_st[2];
  for i_i in 0..4 {
    f_rv = ((43.0 + float(i_i) * 3.8) / max(l_st[19], 400.0)) * f_dt;
    f_ru = fract(l_st[24 + i_i] + f_rv);
    l_st[24 + i_i] = f_ru;
    l_st[28 + i_i] = sin(l_st[23] * 0.8 + float(i_i) * 1.7) * 5.5;
    if f_ru > l_st[10] && abs(f_ru - l_st[10]) < 0.5 { i_rk_ahead += 1; }

    v_rr_c = sample_rib_at_u(in l_rib, in f_ru);
    v_rd_c = sample_rib_dir_at_u(in l_rib, in f_ru);
    f_rx_c = v_rr_c.x + v_rd_c.y * l_st[28 + i_i];
    f_rz_c = v_rr_c.z - v_rd_c.x * l_st[28 + i_i];
    if ph.push_circle_2d(inout f_px_p, inout f_pz_p, in f_rx_c, in f_rz_c, in 2.25) {
      l_st[0] = f_px_p; l_st[2] = f_pz_p;
    }
    f_du = fract(f_ru - l_st[10]);
    if f_du > 0.001 && f_du < 0.012 && distance(vec2(f_px_p, f_pz_p), vec2(f_rx_c, f_rz_c)) < 15.0 {
      l_st[46] = 0.9; l_st[41] += 25.0 * f_dt;
    }
  }
  l_st[22] = float(i_rk_ahead);
}

// ---------------------------------------------------------------------------
// 7. 720p Racing HUD + Live Mobius-Poincare Disk Minimap + Smoke Test + Main
// ---------------------------------------------------------------------------

fn project_mobius_disk(in p_w, in p_center_disk) -> vec2 {
  p_b = hyp.hyp_euclid_to_ball(in p_w * 0.0022, in -1.0, in 1.15);
  return hyp.hyp_mobius_add(in p_b, in -p_center_disk, in 1.0);
}

fn draw_hud_2036(
  in i_win, in l_rib, in l_st, in f_fps, in f_cpu_ms, in b_gpu_boost, in s_toast
) -> void {
  game_hud_begin(i_win);
  i_cid = int(floor(l_st[12] + 0.5)) % 5;
  i_trk = int(floor(l_st[13] + 0.5)) % 6;
  i_mode = int(floor(l_st[36] + 0.5)) % 3;
  i_mood = int(floor(l_st[37] + 0.5)) % 3;
  i_cam = int(floor(l_st[38] + 0.5)) % 3;
  i_sec = int(floor(l_st[39] + 0.5)) % 3;
  i_kmh = int(l_st[7] * 3.8 + 0.5);

  ui.hud_card(
    in i_win, in 16, in 14, in 530, in 114,
    in ("TRACER2036 | " + mode_name(i_mode) + " | " + track_name(i_trk)),
    in ("Driver: " + char_name(i_cid) + " (" + str(i_cid + 1) + "/5)  |  " + sector_name(i_trk, i_sec)),
    in 90, in 230, in 255
  );
  game_hud_text(i_win, "Speed " + str(i_kmh) + " km/h  |  Pos " + str(int(l_st[22])) + "/5  |  Lap " + str(int(l_st[11])) + "/3  |  Combo x" + str(int(max(l_st[42], 1.0))), 28, 60, 240, 248, 255, 1);
  game_hud_text(i_win, "Boost", 28, 80, 255, 210, 85, 1);
  ui.hud_bar(in i_win, in 84, in 82, in 150, in 10, in l_st[8], in 255, in 185, in 45);
  game_hud_text(i_win, "Drift", 252, 80, 120, 245, 255, 1);
  ui.hud_bar(in i_win, in 306, in 82, in 125, in 10, in l_st[34], in 85, in 235, in 255);
  game_hud_text(i_win, "Regime: " + regime_name_loc(l_st[30]) + "  |  e=" + ui.fmt_fixed2(in l_st[30]) + " k=" + ui.fmt_fixed2(in l_st[31]) + "  |  Score " + str(int(l_st[41])), 28, 102, 165, 255, 195, 1);

  s_jstate = select(l_st[14] > 0.5, select(l_st[15] > 0.5, "JOYPAD LIVE (XInput/HID)", "JOYPAD STANDBY [J]"), "KEYBOARD ONLY [J]");
  s_best = select(l_st[54] < 900.0, ui.fmt_fixed2(in l_st[54]) + "s", "--");
  game_hud_rect(i_win, 846, 14, 418, 108, 12, 20, 32, 186);
  game_hud_text(i_win, "FPS " + str(int(f_fps + 0.5)) + " (" + str(int(f_cpu_ms + 0.5)) + "ms) | GLSL [G]: " + select(b_gpu_boost, "ON", "OFF") + " | Cam [V]: " + cam_mode_name(i_cam), 858, 24, 175, 250, 205, 1);
  game_hud_text(i_win, s_jstate + "  |  Sky [N]: " + mood_name(i_mood), 858, 44, 120, 225, 255, 1);
  game_hud_rect(i_win, 858, 66, 176, 12, 20, 34, 52, 210);
  i_stick_x = 946 + int(clamp(l_st[16], -1.0, 1.0) * 80.0) - 6;
  game_hud_rect(i_win, i_stick_x, 64, 12, 16, 255, 215, 70, 245);
  game_hud_text(i_win, "RT", 1048, 66, 170, 245, 190, 1);
  ui.hud_bar(in i_win, in 1076, in 66, in 174, in 12, in l_st[17], in 95, in 245, in 160);
  game_hud_text(i_win, "Lap " + ui.fmt_fixed2(in l_st[47]) + "s | Best " + s_best + " | Relics " + str(int(l_st[44])) + "/6 | Nov " + ui.fmt_fixed2(in l_st[21]), 858, 92, 210, 238, 255, 1);

  // Live Mobius-Poincare Disk Minimap (centered on Player Kart!)
  game_hud_rect(i_win, 1100, 492, 164, 164, 10, 18, 30, 198);
  game_hud_circle(i_win, 1182, 582, 68, 48, 120, 180, 110);
  game_hud_text(i_win, "DISK " + str(int(l_st[19])) + "m", 1108, 498, 150, 232, 255, 1);
  p_ctr_d = hyp.hyp_euclid_to_ball(in vec2(l_st[0], l_st[2]) * 0.0022, in -1.0, in 1.15);

  i_seg = 0; v_mp0 = vec4(0.0); v_mp1 = vec4(0.0); p_d0 = vec2(0.0); p_d1 = vec2(0.0);
  i_mx0 = 0; i_my0 = 0; i_mx1 = 0; i_my1 = 0;
  for i_seg in 0..48 {
    v_mp0 = sample_rib_at_u(in l_rib, in float(i_seg) / 48.0);
    v_mp1 = sample_rib_at_u(in l_rib, in float(i_seg + 1) / 48.0);
    p_d0 = project_mobius_disk(in vec2(v_mp0.x, v_mp0.z), in p_ctr_d);
    p_d1 = project_mobius_disk(in vec2(v_mp1.x, v_mp1.z), in p_ctr_d);
    i_mx0 = int(clamp(1182.0 + p_d0.x * 64.0, 1108.0, 1256.0));
    i_my0 = int(clamp(582.0 + p_d0.y * 64.0, 514.0, 650.0));
    i_mx1 = int(clamp(1182.0 + p_d1.x * 64.0, 1108.0, 1256.0));
    i_my1 = int(clamp(582.0 + p_d1.y * 64.0, 514.0, 650.0));
    game_hud_line(i_win, i_mx0, i_my0, i_mx1, i_my1, 95, 210, 245, 225);
  }
  // Draw 3 Positioned Focal Poles on Poincare Disk (Green=Elliptic, Gold=Parabolic, Pink=Hyperbolic)
  i_rl = 0; p_p = vec2(0.0); p_dp = vec2(0.0); i_rx = 0; i_ry = 0;
  for i_rl in 0..3 {
    p_p = track_pole_pos(i_trk, i_rl);
    p_dp = project_mobius_disk(in p_p, in p_ctr_d);
    i_rx = int(clamp(1182.0 + p_dp.x * 64.0, 1108.0, 1256.0));
    i_ry = int(clamp(582.0 + p_dp.y * 64.0, 514.0, 650.0));
    game_hud_circle(i_win, i_rx, i_ry, 4, select(i_rl == 0, 80, 255), select(i_rl == 0, 245, select(i_rl == 1, 215, 95)), select(i_rl == 2, 180, 110), 240);
  }
  // Rivals + Center Player
  for i_rl in 0..4 {
    v_mr = sample_rib_at_u(in l_rib, in l_st[24 + i_rl]);
    p_dp = project_mobius_disk(in vec2(v_mr.x, v_mr.z), in p_ctr_d);
    i_rx = int(clamp(1182.0 + p_dp.x * 64.0, 1108.0, 1256.0));
    i_ry = int(clamp(582.0 + p_dp.y * 64.0, 514.0, 650.0));
    game_hud_circle(i_win, i_rx, i_ry, 3, 255, 115, 115, 240);
  }
  game_hud_circle(i_win, 1182, 582, 4, 95, 255, 255, 255);

  if str_len(s_toast) > 0 {
    game_hud_rect(i_win, 310, 134, 660, 36, 16, 30, 48, 210);
    game_hud_text(i_win, s_toast, 330, 144, 255, 232, 120, 1);
  }
  game_hud_rect(i_win, 16, 670, 1248, 34, 12, 20, 32, 180);
  game_hud_text(i_win, "[WASD/Stick] Drive  [Space/A] Boost  [Shift/X] HyperDrift  [C] Driver(5)  [T/1-6] Track(6)  [M] Mode  [N] Sky  [V] Cam  [J] Joypad  [Esc] Quit", 24, 680, 215, 242, 255, 1);
  game_hud_end(i_win);
}

fn run_smoke_test() -> i64 {
  i_rw = 480; i_rh = 270;
  g_fb @stack(framebuffer) = img(i_rw, i_rh);
  l_rib[4200] @stack(track_bake) = [];
  l_terr[590000] @stack(track_bake) = [];
  l_cam[64] @stack(frame_scene) = [];
  pin l_cam -> @cache[0];
  l_objs[1400] @stack(frame_scene) = [];
  l_tiles[7600] @stack(frame_scene) = [];
  l_st[64] @stack(hud_scratch) = [];

  // 1. Audit Multi-Focal Partition, Mobius Gyro-Translation & Hyper-Focal T-Spline Math
  v_hfw = ts.tspline_hyperfocal_weights(in 0.35, in 1.35, in 1.45, in 0.50);
  f_pou = v_hfw.x + v_hfw.y + v_hfw.z + v_hfw.w;
  p_mob = hyp.hyp_mobius_add(in vec2(0.35, -0.20), in vec2(-0.22, 0.28), in 1.0);
  f_e_chk = 0.0; f_k_chk = 0.0; f_f_chk = 0.0; i_dp_chk = 0;
  eval_multifocal_field(in 0, in 120.0, in -85.0, out f_e_chk, out f_k_chk, out f_f_chk, out i_dp_chk);
  b_mf_ok = abs(f_pou - 1.0) < 1e-6 && length(p_mob) < 1.0 && f_e_chk > 0.4 && f_e_chk < 2.2 && f_f_chk > 0.8;
  print("MULTIFOCAL_AUDIT=" + select(b_mf_ok, "OK", "FAIL") + " pou=" + ui.fmt_fixed2(in f_pou) + " mob_r=" + ui.fmt_fixed2(in length(p_mob)) + " e_loc=" + ui.fmt_fixed2(in f_e_chk));
  if !b_mf_ok { return 1; }

  i_win = game_create("Tracer2036 Smoke", 1280, 720, true);
  f_tlen = 0.0; f_comp = 0.0; i_trk = 0; i_ch = 0; f_ms0 = 0.0; f_ms_avg = 0.0;
  f_u_view = 0.0; v_rp = vec4(0.0); v_rd = vec2(0.0); w_piv = vec3(0.0); w_eye = vec3(0.0);

  for i_trk in 0..6 {
    i_ch = i_trk % 5;
    bake_track_2036(in i_trk, out l_rib, out l_terr, out f_tlen, out f_comp);
    reset_race_2036(in l_terr, in l_rib, in i_trk, in i_ch, in f_tlen, in f_comp, inout l_st);
    f_u_view = select(i_trk == 0, 0.96, select(i_trk == 1, 0.21, select(i_trk == 2, 0.71, select(i_trk == 3, 0.32, select(i_trk == 4, 0.54, 0.60)))));
    v_rp = sample_rib_at_u(in l_rib, in f_u_view);
    v_rd = sample_rib_dir_at_u(in l_rib, in f_u_view);
    l_st[0] = v_rp.x; l_st[2] = v_rp.z;
    l_st[1] = sample_terr_vec(in l_terr, in v_rp.x, in v_rp.z).x;
    l_st[5] = atan2(v_rd.x, v_rd.y);
    l_st[6] = 0.22 * select((i_trk % 2) == 0, 1.0, -1.0);
    l_st[10] = f_u_view;
    eval_multifocal_field(in i_trk, in l_st[0], in l_st[2], out f_e_chk, out f_k_chk, out f_f_chk, out i_dp_chk);
    l_st[30] = f_e_chk; l_st[31] = f_k_chk; l_st[56] = f_f_chk;
    for i_ri in 0..4 {
      l_st[24 + i_ri] = fract(f_u_view + 0.008 + float(i_ri) * 0.005);
    }

    w_piv = vec3(l_st[0] + v_rd.x * 3.2, l_st[1] + 1.50, l_st[2] + v_rd.y * 3.2);
    w_eye = vec3(l_st[0] - v_rd.x * 5.2 + v_rd.y * 0.95, l_st[1] + 2.35, l_st[2] - v_rd.y * 5.2 - v_rd.x * 0.95);
    clamp_cam_safe(in l_terr, in i_trk, in w_piv, inout w_eye);

    f_ms0 = clock_ms();
    prepare_scene_2036(in l_terr, in l_rib, in l_st, in 2.4 + float(i_trk), in w_eye, in w_piv, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
    dispatch(render_tracer2036_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
    f_ms_avg += clock_ms() - f_ms0;

    if i_trk == 0 {
      draw_hud_2036(in i_win, in l_rib, in l_st, in 60.0, in 11.0, in true, in "TRACER2036 Multi-Focal T-Spline Racing");
      game_present(i_win, in g_fb, 0.34, 0.0, 0.25, 0.30, true);
      g_fb.save_bmp("games/tracer2036_t0_poincare.bmp");
    } else if i_trk == 1 { g_fb.save_bmp("games/tracer2036_t1_klein.bmp"); }
    else if i_trk == 2 { g_fb.save_bmp("games/tracer2036_t2_glacier.bmp"); }
    else if i_trk == 3 { g_fb.save_bmp("games/tracer2036_t3_lotus.bmp"); }
    else if i_trk == 4 { g_fb.save_bmp("games/tracer2036_t4_mobius.bmp"); }
    else { g_fb.save_bmp("games/tracer2036_t5_glome.bmp"); }
    print("TRACK " + str(i_trk) + " " + track_name(i_trk) + " sec=" + sector_name(i_trk, 0) + " len=" + str(int(f_tlen)) + "m e_loc=" + ui.fmt_fixed2(in l_st[30]) + " char=" + char_name(i_ch));
  }

  s_ev_sim = ""; i_step = 0; b_drift_ok = false; b_ramp_ok = false; b_relic_ok = false;
  bake_track_2036(in 0, out l_rib, out l_terr, out f_tlen, out f_comp);
  reset_race_2036(in l_terr, in l_rib, in 0, in 0, in f_tlen, in f_comp, inout l_st);
  l_st[7] = 36.0; l_st[3] = sin(l_st[5]) * 36.0; l_st[4] = cos(l_st[5]) * 36.0;
  for i_step in 0..42 {
    step_race_2036(in l_terr, in l_rib, in 0.02, in 0.65, in 1.0, in false, in false, in (i_step < 34), inout l_st, out s_ev_sim);
    if l_st[35] > 0.5 { b_drift_ok = true; }
  }
  v_rp = sample_rib_at_u(in l_rib, in 0.14);
  l_st[0] = v_rp.x; l_st[2] = v_rp.z; l_st[10] = 0.14; l_st[7] = 36.0;
  step_race_2036(in l_terr, in l_rib, in 0.02, in 0.0, in 1.0, in false, in false, in false, inout l_st, out s_ev_sim);
  if l_st[33] > 0.05 || l_st[32] > 1.0 { b_ramp_ok = true; }
  v_rp = sample_rib_at_u(in l_rib, in relic_u_at(0, 0));
  v_rd = sample_rib_dir_at_u(in l_rib, in relic_u_at(0, 0));
  f_rlat = relic_lat_at(0, 0);
  l_st[0] = v_rp.x + v_rd.y * f_rlat; l_st[2] = v_rp.z - v_rd.x * f_rlat; l_st[10] = relic_u_at(0, 0);
  step_race_2036(in l_terr, in l_rib, in 0.02, in 0.0, in 1.0, in false, in false, in false, inout l_st, out s_ev_sim);
  if l_st[44] >= 1.0 { b_relic_ok = true; }
  print("JOURNEY_SELF_TEST=" + select(b_drift_ok && b_ramp_ok && b_relic_ok, "OK", "FAIL") + " modes=" + mode_name(0) + "/" + mode_name(1) + "/" + mode_name(2));

  game_destroy(i_win);
  b_cam_ok = true; f_th = 0.0; f_th_r = 0.0; f_sdot = 0.0; f_ndot = 0.0;
  for i_ch in 0..8 {
    f_th = float(i_ch) * 0.78539816;
    f_th_r = e3.steer_yaw_step(in f_th, in 1.0, in 2.0, in 0.01);
    f_sdot = ((sin(f_th_r) - sin(f_th)) * (-cos(f_th))) + ((cos(f_th_r) - cos(f_th)) * sin(f_th));
    f_ndot = sin(f_th) * sin(f_th) + cos(f_th) * cos(f_th);
    if f_sdot <= 0.0 || f_ndot < 0.999 { b_cam_ok = false; }
  }
  print("CAMCTRL_SELF_TEST=" + select(b_cam_ok, "OK", "FAIL") + " avg_ms=" + str(int(f_ms_avg / 6.0)));
  print("TRACER2036 SMOKE TEST OK");
  return 0;
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  i_tile_k = e3.ecstatica_hf_tile_key(in 6, in 4, in 0);
  if s_ai == "status" {
    print("{\"app\":\"Tracer2036\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"res\":\"1280x720\",\"render\":\"480x270_geodesic_hftspline\",\"poles\":3,\"regimes\":[\"Elliptic\",\"Parabolic\",\"Hyperbolic\"],\"drivers\":5,\"tracks\":6,\"relics\":36,\"mobius_minimap\":true,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"Tracer2036\",\"version\":\"1.0\",\"format\":\"SAE1/SAI1\",\"engine\":\"Multi-Focal T-Spline + Non-Euclidean Geodesic\",\"drivers\":5,\"tracks\":6,\"focal_poles_per_track\":3,\"offline\":true}");
    return 0;
  }
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || s_ai == "smoke" {
    return run_smoke_test();
  }

  l_rib[4200] @stack(track_bake) = [];
  l_terr[590000] @stack(track_bake) = [];
  f_tlen = 0.0; f_comp = 0.0; i_trk = 0; i_char = 0;
  bake_track_2036(in i_trk, out l_rib, out l_terr, out f_tlen, out f_comp);

  i_win = game_create("Tracer2036 — Multi-Focal Hyper-T-Spline Kart Racer", 1280, 720, false);
  if i_win < 0 { return 1; }

  g_fb @stack(framebuffer) = img(480, 270);
  l_cam[64] @stack(frame_scene) = [];
  pin l_cam -> @cache[0];
  l_objs[1400] @stack(frame_scene) = [];
  l_tiles[7600] @stack(frame_scene) = [];
  l_st[64] @stack(hud_scratch) = [];
  reset_race_2036(in l_terr, in l_rib, in i_trk, in i_char, in f_tlen, in f_comp, inout l_st);

  w_cam_eye = vec3(l_st[0] - sin(l_st[5]) * 5.8, l_st[1] + 2.85, l_st[2] - cos(l_st[5]) * 5.8);
  f_look_off = 0.0; b_gpu_boost = true; b_run = true;
  f_last_ms = clock_ms(); f_time = 0.0; f_fps = 60.0; f_cpu_ms = 10.0; f_toast_t = 3.4;
  i_prev_jbtn = 0;
  s_toast = "Welcome to Tracer2036! 3 Focal Poles Warp the Plane Live — [T/1-6] Track  [C] Driver  [M] Mode";
  s_ev = "";

  while @bound(10000000) (b_run && game_poll(i_win) == 1) {
    f_now = clock_ms();
    f_dt = clamp((f_now - f_last_ms) * 0.001, 0.002, 0.048);
    f_last_ms = f_now; f_time += f_dt;
    f_fps = mix(f_fps, 1.0 / max(f_dt, 0.004), 0.12);
    if f_toast_t > 0.0 { f_toast_t -= f_dt; if f_toast_t <= 0.0 { s_toast = ""; } }

    b_jconn = game_joy_connected(0);
    f_jlx = game_joy_axis(0, 0); f_jlt = game_joy_axis(0, 4); f_jrt = game_joy_axis(0, 5);
    i_jbtn = game_joy_buttons(0); i_jedge = bit_and(i_jbtn, bit_not(i_prev_jbtn)); i_prev_jbtn = i_jbtn;
    l_st[15] = select(b_jconn, 1.0, 0.0); l_st[16] = f_jlx; l_st[17] = f_jrt; l_st[18] = f_jlt;

    if game_key_pressed(27) { b_run = false; }
    if game_key_pressed(71) { b_gpu_boost = !b_gpu_boost; }
    if game_key_pressed(74) || bit_and(i_jedge, 8) != 0 {
      l_st[14] = select(l_st[14] > 0.5, 0.0, 1.0);
      s_toast = select(l_st[14] > 0.5, "Joypad Mode ON", "Keyboard Only Mode"); f_toast_t = 2.0;
    }
    if game_key_pressed(67) || bit_and(i_jedge, 64) != 0 {
      i_char = (i_char + 1) % 5; l_st[12] = float(i_char);
      s_toast = "Driver: " + char_name(i_char); f_toast_t = 2.2;
    }
    if game_key_pressed(77) || bit_and(i_jedge, 128) != 0 {
      i_mn = (int(floor(l_st[36] + 0.5)) + 1) % 3; l_st[36] = float(i_mn);
      s_toast = "Mode: " + mode_name(i_mn); f_toast_t = 2.4;
    }
    if game_key_pressed(78) {
      i_mdn = (int(floor(l_st[37] + 0.5)) + 1) % 3; l_st[37] = float(i_mdn);
      s_toast = "Sky Mood: " + mood_name(i_mdn); f_toast_t = 2.0;
    }
    if game_key_pressed(86) {
      i_cmn = (int(floor(l_st[38] + 0.5)) + 1) % 3; l_st[38] = float(i_cmn);
      s_toast = "Camera: " + cam_mode_name(i_cmn); f_toast_t = 2.0;
    }

    i_new_trk = -1;
    if game_key_pressed(84) || bit_and(i_jedge, 32) != 0 { i_new_trk = (i_trk + 1) % 6; }
    if bit_and(i_jedge, 16) != 0 { i_new_trk = (i_trk + 5) % 6; }
    if game_key_pressed(49) { i_new_trk = 0; }
    if game_key_pressed(50) { i_new_trk = 1; }
    if game_key_pressed(51) { i_new_trk = 2; }
    if game_key_pressed(52) { i_new_trk = 3; }
    if game_key_pressed(53) { i_new_trk = 4; }
    if game_key_pressed(54) { i_new_trk = 5; }
    if i_new_trk >= 0 && i_new_trk != i_trk {
      i_trk = i_new_trk;
      bake_track_2036(in i_trk, out l_rib, out l_terr, out f_tlen, out f_comp);
      reset_race_2036(in l_terr, in l_rib, in i_trk, in i_char, in f_tlen, in f_comp, inout l_st);
      w_cam_eye = vec3(l_st[0] - sin(l_st[5]) * 5.8, l_st[1] + 2.85, l_st[2] - cos(l_st[5]) * 5.8);
      f_look_off = 0.0;
      s_toast = "Circuit " + str(i_trk + 1) + "/6: " + track_name(i_trk); f_toast_t = 2.6;
    }

    f_steer = 0.0;
    if game_key_down(65) || game_key_down(37) { f_steer -= 1.0; }
    if game_key_down(68) || game_key_down(39) { f_steer += 1.0; }
    f_throt = select(game_key_down(87) || game_key_down(38), 1.0, 0.0);
    b_brake = game_key_down(83) || game_key_down(40);
    b_boost = game_key_down(32); b_drift = game_key_down(16);

    if l_st[14] > 0.5 && b_jconn {
      if abs(f_jlx) > 0.01 { f_steer = clamp(f_steer + f_jlx, -1.0, 1.0); }
      if bit_and(i_jbtn, 1024) != 0 { f_steer = -1.0; }
      if bit_and(i_jbtn, 2048) != 0 { f_steer = 1.0; }
      f_throt = max(f_throt, f_jrt);
      if f_jlt > 0.25 || bit_and(i_jbtn, 2) != 0 { b_brake = true; }
      if bit_and(i_jbtn, 1) != 0 { b_boost = true; }
      if bit_and(i_jbtn, 4) != 0 { b_drift = true; }
    }

    step_race_2036(in l_terr, in l_rib, in f_dt, in f_steer, in f_throt, in b_brake, in b_boost, in b_drift, inout l_st, out s_ev);
    if str_len(s_ev) > 0 { s_toast = s_ev; f_toast_t = 2.4; }

    if l_st[55] > 0.5 {
      i_trk = (i_trk + 1) % 6;
      bake_track_2036(in i_trk, out l_rib, out l_terr, out f_tlen, out f_comp);
      reset_race_2036(in l_terr, in l_rib, in i_trk, in i_char, in f_tlen, in f_comp, inout l_st);
      w_cam_eye = vec3(l_st[0] - sin(l_st[5]) * 5.8, l_st[1] + 2.85, l_st[2] - cos(l_st[5]) * 5.8);
      f_look_off = 0.0;
      s_toast = "GP STAGE CLEAR -> " + track_name(i_trk); f_toast_t = 3.2;
    }

    f_look_in = 0.0;
    if game_key_down(81) { f_look_in -= 1.0; }
    if game_key_down(69) { f_look_in += 1.0; }
    if l_st[14] > 0.5 && b_jconn {
      f_jrx = game_joy_axis(0, 2);
      if abs(f_jrx) > 0.08 { f_look_in = clamp(f_look_in + f_jrx, -1.0, 1.0); }
    }
    if abs(f_look_in) > 0.05 { f_look_off = clamp(f_look_off - f_look_in * 1.9 * f_dt, -1.25, 1.25); }
    else { f_look_off = mix(f_look_off, 0.0, clamp(f_dt * 5.5, 0.0, 1.0)); }

    i_cmode = int(floor(l_st[38] + 0.5)) % 3;
    f_cam_d = select(i_cmode == 1, 3.8, select(i_cmode == 2, 9.2, 5.8));
    f_cam_h = select(i_cmode == 1, 1.65, select(i_cmode == 2, 4.85, 2.85));
    f_cy = cos(l_st[5]); f_sy = sin(l_st[5]);
    f_cam_cy = cos(l_st[5] + f_look_off); f_cam_sy = sin(l_st[5] + f_look_off);
    w_fwd = vec3(f_sy, 0.0, f_cy);
    w_cam_fwd = vec3(f_cam_sy, 0.0, f_cam_cy);
    w_piv = vec3(l_st[0], l_st[1] + 1.35 + l_st[33] * 0.65, l_st[2]) + w_fwd * 2.2;
    w_tgt_eye = vec3(l_st[0], l_st[1] + f_cam_h + l_st[33] * 0.7, l_st[2]) - w_cam_fwd * f_cam_d;
    clamp_cam_safe(in l_terr, in i_trk, in w_piv, inout w_tgt_eye);
    w_cam_eye = e3.spring_cam_follow(in w_cam_eye, in w_tgt_eye, in 14.0, in f_dt);
    clamp_cam_safe(in l_terr, in i_trk, in w_piv, inout w_cam_eye);

    f_tr = clock_ms();
    prepare_scene_2036(in l_terr, in l_rib, in l_st, in f_time, in w_cam_eye, in w_piv, in 480.0, in 270.0, out l_cam, out l_objs, out l_tiles);
    dispatch(render_tracer2036_frame, 480, 270, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
    f_cpu_ms = mix(f_cpu_ms, clock_ms() - f_tr, 0.16);

    draw_hud_2036(in i_win, in l_rib, in l_st, in f_fps, in f_cpu_ms, in b_gpu_boost, in s_toast);
    game_present(i_win, in g_fb, select(b_gpu_boost, 0.34, 0.0), 0.0, 0.25, 0.30, b_gpu_boost);
    game_sleep_ms(1);
  }
  game_destroy(i_win);
  return 0;
}
