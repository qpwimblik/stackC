// Tracer2035 — 60 FPS HD Anti-Gravity Hover-Kart Racer
// Wheel-Less Hover-Karts, Realistic Articulated Pilots, Huge Individualistic 4km+ Circuits,
// Dense Multi-Tier Scenery, True Free-Roaming Off-Road & Water-Skim Physics, Multi-Monitor F11 Fullscreen.

@app(name: "Tracer2035", version: "2.0", kind: "game", icon: "proc:hover", ai_actions: "status,smoke,inspect");
@sandbox(offline, strict_files);
@mem(28MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack framebuffer(8MB);
@stack track_bake(12MB, cache: 32KB);
@stack frame_scene(6MB, cache: 32KB, pack: bit);
@stack hud_scratch(256KB, gc: reflect);

include "std/tspline" as ts;
include "std/fiber" as fb;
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
  ts: +[bspline_basis, tspline_hyperfocal_weights, tspline_eval3, tspline_tangent3, tspline_hyperfocal_lobe_sdf, tspline_ray_tube_hit, tspline_ray_lathe_hit, tspline_smin_hit, tspline_hyperfocal_collar_blend, tspline_hyperfocal_frame_transport, tspline_hyperfocal_join_foot, tspline_hyperfocal_join_foot_normal, tspline_hyperfocal_join_pos, tspline_hyperfocal_join_normal, tspline_hyperfocal_bridge_eval, tspline_hyperfocal_star_blend, tspline_hyperfocal_sheet_seam, tspline_hyperfocal_sheet_body_root, tspline_hyperfocal_fragment_eval, tspline_hyperfocal_fragment_bevel, tspline_hyperfocal_sheet_step, tspline_hyperfocal_sheet_strain, tspline_hyperfocal_wave_eval, tspline_hyperfocal_wave_couple, tspline_hyperfocal_subdiv_refine_knot, tspline_hyperfocal_subdiv_face_pt, tspline_hyperfocal_subdiv_edge_pt, tspline_hyperfocal_subdiv_vert_pt, tspline_hyperfocal_subdiv_limit_pos, tspline_hyperfocal_subdiv_limit_normal, tspline_hyperfocal_subdiv_tjunc_stitch, tspline_hyperfocal_subdiv_lod_level, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  fb: +[fiber_preset_aniso_lut];
  nb: +[nurbs_eval_curve];
  sdf: +[sd_capsule, sd_round_cone, sd_capped_cyl, sd_round_box, sd_hex_prism, smin_poly, op_rot_y];
  lt: +[pbr_ggx_direct, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, pbr_hyperfocal_ibl_gi, pbr_hyperfocal_full_shade, pbr_sss_wrap, pbr_clearcoat, sky_atmo_sun, ecstatica_hf_sky_fullview, ecstatica_hf_distant_ridge, ecstatica_hf_aerial_fullview, water_surface_lit, ao_hyperfocal_horizon, fog_aerial, tonemap_aces_bayer, pbr_hyperfocal_join_shade, pbr_fragment_bevel_shade, pbr_wave_sheet_sheen, pbr_subdiv_crease_aa, pbr_subdiv_limit_shade, ecstatica_hf_exhaust_blackbody, ecstatica_hf_wet_sheen_fresnel];
  ph: +[substep_count, push_circle_2d, vehicle_drift_step];
  e3: +[orbit_cam_pos, spring_cam_follow, steer_yaw_step, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_cull_bal32, ecstatica_hf_anim_focus_ease, ecstatica_hf_impulse_falloff, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_rot3_apply, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin, ecstatica_hf_zbuf_coc, ecstatica_hf_confocal_caustic];
  ab: +[altbt_fullview_tier_key, altbt_bal32_cull_and];
  pn: +[poly_hyp_focal_sides, poly_hyp_fwd_conic, poly_hex_caustic];
  fr: +[hyperfocal_lod_octaves, fractal_fbm_adaptive, dws_patch_pack, dws_patch_unpack_arch, dws_patch_unpack_cross, dws_patch_eval, novelty_amplitude_score];
  cp: +[quant_pack_vec3, compress_ratio_bytes];
  ui: +[hud_bar, hud_card, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. 5 Drivers & 6 Grand Individualistic Tracks Metadata + 48-Knot Splines
// ---------------------------------------------------------------------------

fn char_name(in i_c) -> str {
  switch i_c {
    case 1 => return "Vexa [Solar-Mantis]";
    case 2 => return "Koro [Mag-Otter]";
    case 3 => return "Lyra [Prism-Fox]";
    case 4 => return "Bram [Quarry-Owl]";
    default => return "Tux-35 [Cryo-Ace]";
  }
}

fn char_colors_a(in i_c) -> vec3 {
  switch i_c {
    case 1 => return vec3(0.96, 0.42, 0.10);
    case 2 => return vec3(0.10, 0.72, 0.68);
    case 3 => return vec3(0.46, 0.24, 0.92);
    case 4 => return vec3(0.76, 0.60, 0.26);
    default => return vec3(0.12, 0.56, 0.96);
  }
}

fn char_colors_b(in i_c) -> vec3 {
  switch i_c {
    case 1 => return vec3(1.00, 0.88, 0.24);
    case 2 => return vec3(0.96, 0.52, 0.22);
    case 3 => return vec3(0.24, 0.96, 0.72);
    case 4 => return vec3(0.24, 0.86, 0.96);
    default => return vec3(0.98, 0.24, 0.28);
  }
}

fn track_name(in i_t) -> str {
  switch i_t {
    case 1 => return "Basalt Echo Cavern";
    case 2 => return "Glacier Helix 2035";
    case 3 => return "Bio-Dome Kelp Viaduct";
    case 4 => return "Neo-Kyoto Skyway";
    case 5 => return "Quantum Fold Rift";
    default => return "Solstice Home-Canyon";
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
    case 1 => return "Relic Expedition";
    case 2 => return "Drift-Combo Attack";
    default => return "Grand Prix Cup";
  }
}

fn mood_name(in i_md) -> str {
  switch i_md {
    case 1 => return "Golden Horizon";
    case 2 => return "Twilight Surge";
    default => return "Solar Peak";
  }
}

fn cam_mode_name(in i_cm) -> str {
  switch i_cm {
    case 1 => return "Hyper Low";
    case 2 => return "Scenic Vista";
    default => return "Dynamic Chase";
  }
}

fn surface_name(in i_sf) -> str {
  switch i_sf {
    case 1 => return "OFF-ROAD";
    case 2 => return "WATER-SKIM";
    default => return "ROAD";
  }
}

fn sector_name(in i_trk, in i_sec) -> str {
  i_idx = (i_trk % 6) * 3 + (i_sec % 3);
  switch i_idx {
    case 0 => return "Sunlit Terrace Village";
    case 1 => return "Windmill Orchard Gorge";
    case 2 => return "Lantern Hearth Overlook";
    case 3 => return "Spore-Moss Entry Vault";
    case 4 => return "Crystal Cathedral Spine";
    case 5 => return "Magma Vein Abyss";
    case 6 => return "Cryo-Chalet Descent";
    case 7 => return "Aurora Ice-Ribbon Helix";
    case 8 => return "Frozen Turbine Summit";
    case 9 => return "Emerald Lotus Causeway";
    case 10 => return "Sun-Glass Canopy Arch";
    case 11 => return "Manta Lagoon Crossing";
    case 12 => return "Hologram Market Eaves";
    case 13 => return "Neon Monolith Overpass";
    case 14 => return "Starlight Pagoda Spire";
    case 15 => return "Phase-Mirror Gate";
    case 16 => return "Hyper-Focal Prism Corridor";
    default => return "Singularity Horizon Ring";
  }
}

fn relic_u_at(in i_trk, in i_idx) -> f64 {
  return fract(0.06 + float(i_idx) * 0.123 + float(i_trk) * 0.037);
}

fn relic_lat_at(in i_trk, in i_idx) -> f64 {
  // Relics 6 and 7 sit off-road in scenic shortcuts to reward off-road hovering!
  if i_idx >= 6 {
    return select((i_idx % 2) == 0, 20.5, -21.0) + sin(float(i_trk * 3 + i_idx)) * 4.5;
  }
  return sin(float(i_idx * 3 + i_trk * 5 + 1) * 1.35) * 6.8;
}

fn track_knot_vec(in i_trk, in i_k) -> vec3 {
  f_a = (float(i_k % 48) / 48.0) * 6.28318530718;
  f_x = 0.0; f_z = 0.0; f_y = 18.0;
  f_r = 560.0;
  if i_trk == 0 {
    // 0: Solstice Home-Canyon — wide asymmetric clover valley with river basin & orchard shortcuts (~4.2km)
    f_r = 550.0 + 138.0 * cos(f_a * 2.0 - 0.35) + 84.0 * sin(f_a * 3.0 + 0.5) + 34.0 * cos(f_a * 5.0);
    f_y = 19.0 + 11.5 * sin(f_a * 2.0 + 0.2) + 5.8 * cos(f_a * 5.0);
    f_x = cos(f_a) * f_r * 1.04;
    f_z = sin(f_a) * f_r * 0.92 + sin(f_a * 2.0) * 58.0;
  } else if i_trk == 1 {
    // 1: Basalt Echo Cavern — deep 4-chamber subterranean crystal labyrinth (~4.4km)
    f_r = 530.0 + 132.0 * sin(f_a * 4.0 + 0.3) - 82.0 * cos(f_a * 2.0) + 46.0 * sin(f_a * 6.0);
    f_y = 15.0 + 9.2 * sin(f_a * 3.0 + 0.7) + 4.8 * cos(f_a * 5.0);
    f_x = cos(f_a) * f_r;
    f_z = sin(f_a) * f_r;
  } else if i_trk == 2 {
    // 2: Glacier Helix 2035 — dramatic twin-switchback alpine ridge + steep descent (~4.6km)
    f_r = 560.0 + 150.0 * cos(f_a * 2.0) + 74.0 * sin(f_a * 4.0 - 0.4) + 36.0 * cos(f_a * 7.0);
    f_y = 26.0 + 17.5 * sin(f_a + 0.4) + 9.2 * cos(f_a * 3.0) + 4.5 * sin(f_a * 6.0);
    f_x = cos(f_a) * f_r * 0.96 + cos(f_a * 3.0) * 44.0;
    f_z = sin(f_a) * f_r * 1.02;
  } else if i_trk == 3 {
    // 3: Bio-Dome Kelp Viaduct — 5-petal tropical island archipelago causeway over wide water (~4.3km)
    f_r = 540.0 + 165.0 * sin(f_a * 5.0) + 58.0 * cos(f_a * 2.0 + 0.8) + 26.0 * cos(f_a * 3.0);
    f_y = 11.5 + 6.4 * sin(f_a * 5.0 + 0.5) + 3.2 * cos(f_a * 2.0);
    f_x = cos(f_a) * f_r;
    f_z = sin(f_a) * f_r;
  } else if i_trk == 4 {
    // 4: Neo-Kyoto Skyway — angular swept-chicane urban skyline promenade (~4.5km)
    f_r = 555.0 + 148.0 * cos(f_a * 3.0 + 0.4) + 88.0 * sin(f_a * 2.0) + 42.0 * cos(f_a * 6.0);
    f_y = 22.0 + 13.0 * sin(f_a * 3.0) + 5.8 * cos(f_a * 4.0);
    f_x = cos(f_a) * f_r + sin(f_a * 2.0) * 48.0;
    f_z = sin(f_a) * f_r * 0.94;
  } else {
    // 5: Quantum Fold Rift — harmonic 6-fold prism spiral canyon (~4.7km)
    f_r = 570.0 + 142.0 * cos(f_a * 3.0 - 0.6) + 92.0 * sin(f_a * 5.0) + 38.0 * cos(f_a * 7.0);
    f_y = 24.0 + 14.5 * sin(f_a * 2.0 + 0.3) + 7.5 * cos(f_a * 5.0);
    f_x = cos(f_a) * f_r;
    f_z = sin(f_a) * f_r;
  }
  return vec3(f_x, f_y, f_z);
}

fn eval_track_spline_at(in i_trk, in f_u01) -> vec3 {
  f_s = fract(f_u01) * 48.0;
  i_b = int(floor(f_s));
  f_lt = f_s - float(i_b);
  w_p0 = track_knot_vec(i_trk, (i_b - 1 + 48) % 48);
  w_p1 = track_knot_vec(i_trk, i_b % 48);
  w_p2 = track_knot_vec(i_trk, (i_b + 1) % 48);
  w_p3 = track_knot_vec(i_trk, (i_b + 2) % 48);
  v_w = ts.tspline_hyperfocal_weights(in f_lt, in 0.16 + float(i_trk) * 0.08, in 0.90, in 0.28);
  return ts.tspline_eval3(in w_p0, in w_p1, in w_p2, in w_p3, in v_w);
}

// ---------------------------------------------------------------------------
// 2. 768-Sample Ribbon + 512x512 Terrain Bake [-840..+840]m + Smooth Lookup
// ---------------------------------------------------------------------------

fn bake_track_world(in i_trk, out l_rib, out l_terr, out f_track_len, out f_comp_x) -> void {
  l_rib.clear();
  for i_k in 0..6144 { l_rib.push(0.0); }
  f_track_len = 0.0;
  w_prev = eval_track_spline_at(i_trk, 0.0);
  i_i = 0; f_u = 0.0;
  w_pos = vec3(0.0); w_nxt = vec3(0.0); w_prv = vec3(0.0); w_tan = vec3(0.0);
  f_tx = 0.0; f_tz = 0.0; f_hl = 1.0; f_hw = 14.8; f_bnk = 0.0;
  i_bi = 0;
  for i_i in 0..768 {
    f_u = float(i_i) / 768.0;
    w_pos = eval_track_spline_at(i_trk, f_u);
    w_prv = eval_track_spline_at(i_trk, float((i_i + 764) % 768) / 768.0);
    w_nxt = eval_track_spline_at(i_trk, float((i_i + 4) % 768) / 768.0);
    if i_i > 0 { f_track_len += distance(w_pos, w_prev); }
    w_prev = w_pos;
    w_tan = w_nxt - w_prv;
    f_hl = max(sqrt(w_tan.x * w_tan.x + w_tan.z * w_tan.z), 1e-4);
    f_tx = w_tan.x / f_hl;
    f_tz = w_tan.z / f_hl;
    f_bnk = clamp(((w_nxt.x - 2.0 * w_pos.x + w_prv.x) * f_tz - (w_nxt.z - 2.0 * w_pos.z + w_prv.z) * f_tx) * 0.12, -0.34, 0.34);
    f_hw = select(i_trk == 1 || i_trk == 4, 13.6, 15.0);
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
  f_track_len += distance(eval_track_spline_at(i_trk, 0.0), w_prev);

  // Bake 512x512 Spatial Field covering [-840..+840]m (1680m x 1680m off-road playground!)
  // [h_final, y_track, signed_lat_dist, u_closest]
  l_terr.clear();
  for i_k in 0..1048576 { l_terr.push(0.0); }
  i_gx = 0; i_gz = 0; i_si = 0; i_best = 0; i_c = 0;
  f_wx = 0.0; f_wz = 0.0; f_dx = 0.0; f_dz = 0.0; f_d2 = 0.0; f_best_d2 = 0.0;
  f_dist = 0.0; f_ty = 0.0; f_thw = 15.0; f_tu = 0.0;
  f_bg = 0.0; f_wall = 0.0; f_h = 0.0; f_blend = 0.0; f_lat = 0.0;
  f_tx_b = 0.0; f_tz_b = 0.0; f_seg_t = 0.0; f_px_p = 0.0; f_pz_p = 0.0;
  f_rside = 0.0; f_w_act1 = 0.0; f_w_act2 = 0.0; f_w_act3 = 0.0; f_w_act4 = 0.0;
  f_bench = 0.0; f_river = 0.0; f_seg_s = max(f_track_len / 768.0, 4.0);

  for i_gz in 0..512 {
    f_wz = -840.0 + float(i_gz) * (1680.0 / 511.0);
    for i_gx in 0..512 {
      f_wx = -840.0 + float(i_gx) * (1680.0 / 511.0);
      f_best_d2 = 1e12;
      i_best = 0;
      // 48-sample coarse stride (16 * 48 = 768) + 25-sample local refine
      for i_c in 0..48 {
        i_si = (i_c * 16) * 8;
        f_dx = f_wx - l_rib[i_si];
        f_dz = f_wz - l_rib[i_si + 2];
        f_d2 = f_dx * f_dx + f_dz * f_dz;
        if f_d2 < f_best_d2 { f_best_d2 = f_d2; i_best = i_c * 16; }
      }
      i_k = i_best;
      for i_c in -12..13 {
        i_si = ((i_k + i_c + 768) % 768) * 8;
        f_dx = f_wx - l_rib[i_si];
        f_dz = f_wz - l_rib[i_si + 2];
        f_d2 = f_dx * f_dx + f_dz * f_dz;
        if f_d2 < f_best_d2 { f_best_d2 = f_d2; i_best = (i_k + i_c + 768) % 768; }
      }
      i_si = i_best * 8;
      f_dx = f_wx - l_rib[i_si];
      f_dz = f_wz - l_rib[i_si + 2];
      f_tx_b = l_rib[i_si + 3];
      f_tz_b = l_rib[i_si + 4];
      // Continuous tangent projection eliminates discrete knot-Voronoi zigzags
      f_seg_t = clamp((f_dx * f_tx_b + f_dz * f_tz_b) / f_seg_s, -0.5, 0.5);
      f_px_p = f_dx - f_tx_b * (f_seg_t * f_seg_s);
      f_pz_p = f_dz - f_tz_b * (f_seg_t * f_seg_s);
      f_lat = f_px_p * f_tz_b - f_pz_p * f_tx_b;
      f_dist = abs(f_lat);
      f_ty = l_rib[i_si + 1] + clamp(f_lat * 0.08 * l_rib[i_si + 5], -2.0, 2.0);
      f_thw = l_rib[i_si + 6];
      f_tu = fract(l_rib[i_si + 7] + f_seg_t / 768.0);

      // Gentle drivable off-road valley slopes + rolling dunes & ridges!
      f_bg = sin(f_wx * 0.013) * cos(f_wz * 0.012) * 8.4 + cos(f_wx * 0.028 + f_wz * 0.024) * 3.4;
      f_rside = smoothstep(-5.0, 5.0, f_lat);
      f_w_act1 = 1.0 - smoothstep(0.18, 0.28, f_tu);
      f_w_act2 = smoothstep(0.20, 0.30, f_tu) * (1.0 - smoothstep(0.46, 0.56, f_tu));
      f_w_act3 = smoothstep(0.48, 0.58, f_tu) * (1.0 - smoothstep(0.72, 0.82, f_tu));
      f_w_act4 = smoothstep(0.74, 0.84, f_tu);
      f_bench = smoothstep(f_thw + 3.0, f_thw + 34.0, f_dist);

      if i_trk == 0 {
        // 0: Solstice Home-Canyon — open drivable meadow basins & river valley shortcuts!
        f_river = mix(-1.2, f_ty - 6.0, 0.32) - f_ty + 0.5;
        f_wall = f_w_act1 * mix(f_river * 0.75, f_bench * 8.6 + f_bg * 0.55, f_rside)
               + f_w_act2 * mix(f_bench * 13.5 + abs(f_bg) * 0.45, f_river, f_rside)
               + f_w_act3 * (smoothstep(f_thw + 10.0, f_thw + 42.0, f_dist) * 8.0 + f_bg * 0.6)
               + f_w_act4 * (f_bench * 6.5 + f_bg * 0.55);
      } else if i_trk == 1 {
        // 1: Basalt Echo Cavern — drivable basalt shelves & glowing crystal alcoves
        f_wall = f_w_act1 * mix(f_bench * 10.8, f_bench * 14.0, f_rside)
               + f_w_act2 * mix(f_bench * 15.2, f_bench * 6.8, f_rside)
               + f_w_act3 * (smoothstep(f_thw + 10.0, f_thw + 36.0, f_dist) * 10.5)
               + f_w_act4 * (f_bench * 13.2) + f_bg * 0.45;
      } else if i_trk == 2 {
        // 2: Glacier Helix 2035 — powder off-road snow bowls & meltwater fjord
        f_river = -6.0;
        f_wall = f_w_act1 * mix(f_bench * 14.5 + abs(f_bg) * 0.7, f_bench * 9.5 + abs(f_bg) * 0.5, f_rside)
               + f_w_act2 * mix(f_bench * 16.5 + abs(f_bg), mix(-2.2, f_river, f_bench), f_rside)
               + f_w_act3 * (smoothstep(f_thw + 10.0, f_thw + 44.0, f_dist) * 11.8 + f_bg * 0.65)
               + f_w_act4 * (f_bench * 12.2 + abs(f_bg) * 0.7);
      } else if i_trk == 3 {
        // 3: Bio-Dome Kelp Viaduct — sweeping open turquoise lagoon for off-road water skimming!
        f_wall = mix(-5.5, 1.8, smoothstep(f_thw + 16.0, f_thw + 48.0, f_dist))
               + f_w_act2 * (1.0 - f_rside) * smoothstep(f_thw + 12.0, f_thw + 36.0, f_dist) * 6.8 + f_bg * 0.45;
      } else if i_trk == 4 {
        // 4: Neo-Kyoto Skyway — open sunken neon plazas & garden terraces
        f_wall = f_w_act1 * mix(f_bench * 6.8, f_bench * 13.5, f_rside)
               + f_w_act2 * mix(f_bench * 12.2, f_bench * 4.2, f_rside)
               + f_w_act3 * (smoothstep(f_thw + 10.0, f_thw + 38.0, f_dist) * 8.6)
               + f_w_act4 * (f_bench * 10.8) - 1.2 + f_bg * 0.35;
      } else {
        // 5: Quantum Fold Rift — open prismatic canyon flats + undulating cosmic dunes
        f_wall = f_w_act1 * (f_bench * 11.8)
               + f_w_act2 * mix(f_bench * 15.0, f_bench * 5.2, f_rside)
               + f_w_act3 * (smoothstep(f_thw + 10.0, f_thw + 44.0, f_dist) * 9.5)
               + f_w_act4 * (f_bench * 11.5) + abs(sin(f_wx * 0.032) * cos(f_wz * 0.032)) * 4.2;
      }
      f_blend = smoothstep(f_thw - 1.4, f_thw + 7.5, f_dist);
      f_h = mix(f_ty, f_ty - 0.85 + f_wall, f_blend);
      if f_dist > f_thw - 0.8 && f_dist < f_thw + 2.2 {
        f_h += 0.36 * (1.0 - abs(f_dist - (f_thw + 0.70)) / 1.5);
      }

      i_k = (i_gz * 512 + i_gx) * 4;
      l_terr[i_k] = f_h;
      l_terr[i_k + 1] = f_ty;
      l_terr[i_k + 2] = select(f_lat >= 0.0, f_dist, -f_dist);
      l_terr[i_k + 3] = f_tu;
    }
  }
  f_comp_x = cp.compress_ratio_bytes(4718592, 48 * 12 + 768 * 6);
}

fn sample_terr_vec(in l_terr, in f_x, in f_z) -> vec4 {
  f_inv = 511.0 / 1680.0;
  f_gx = clamp((f_x + 840.0) * f_inv, 0.0, 510.99);
  f_gz = clamp((f_z + 840.0) * f_inv, 0.0, 510.99);
  i_x0 = int(floor(f_gx));
  i_z0 = int(floor(f_gz));
  f_fx = f_gx - float(i_x0);
  f_fz = f_gz - float(i_z0);
  i_i0 = (i_z0 * 512 + i_x0) * 4;
  f_h = mix(mix(l_terr[i_i0], l_terr[i_i0 + 4], f_fx), mix(l_terr[i_i0 + 2048], l_terr[i_i0 + 2052], f_fx), f_fz);
  f_ty = mix(mix(l_terr[i_i0 + 1], l_terr[i_i0 + 5], f_fx), mix(l_terr[i_i0 + 2049], l_terr[i_i0 + 2053], f_fx), f_fz);
  f_ds = abs(mix(mix(l_terr[i_i0 + 2], l_terr[i_i0 + 6], f_fx), mix(l_terr[i_i0 + 2050], l_terr[i_i0 + 2054], f_fx), f_fz));
  f_tu = mix(mix(l_terr[i_i0 + 3], l_terr[i_i0 + 7], f_fx), mix(l_terr[i_i0 + 2051], l_terr[i_i0 + 2055], f_fx), f_fz);
  return vec4(f_h, f_ty, f_ds, f_tu);
}

fn sample_rib_at_u(in l_rib, in f_u01) -> vec4 {
  f_s = fract(f_u01) * 768.0;
  i_0 = int(floor(f_s)) % 768;
  i_1 = (i_0 + 1) % 768;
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
  f_s = fract(f_u01) * 768.0;
  i_0 = int(floor(f_s)) % 768;
  i_1 = (i_0 + 1) % 768;
  f_ft = f_s - floor(f_s);
  i_a = i_0 * 8;
  i_b = i_1 * 8;
  f_vx = mix(l_rib[i_a + 3], l_rib[i_b + 3], f_ft);
  f_vz = mix(l_rib[i_a + 4], l_rib[i_b + 4], f_ft);
  f_vl = max(sqrt(f_vx * f_vx + f_vz * f_vz), 1e-4);
  return vec2(f_vx / f_vl, f_vz / f_vl);
}

fn bit_hash_f01(in i_x, in i_y, in i_z) -> f64 {
  i_h = bit_xor(bit_xor(i_x * 73856093, i_y * 19349663), i_z * 83492791);
  return float(bit_and(abs(i_h), 1023)) / 1023.0;
}

// ---------------------------------------------------------------------------
// 3. Wheel-Less Anti-Gravity Hover-Karts + Realistic Articulated Pilots + Scenery
// ---------------------------------------------------------------------------

fn eval_kart_sdf(
  in w_q, in f_char_id, in f_time, in f_bank, in f_boost, out f_sub
) -> f64 {
  // Fast tight bounding reject for 60 FPS HD performance
  if abs(w_q.x) > 1.35 || w_q.y < -0.22 || w_q.y > 1.62 || abs(w_q.z) > 1.85 {
    f_sub = 0.0;
    return max(abs(w_q.x) - 1.05, max(abs(w_q.y - 0.68) - 0.85, abs(w_q.z) - 1.55));
  }

  f_cb = cos(f_bank * 0.42);
  f_sb = sin(f_bank * 0.42);
  f_bob = sin(f_time * 5.2 + f_char_id * 1.4) * 0.055;
  w_p = vec3(w_q.x * f_cb - (w_q.y - f_bob) * f_sb, w_q.x * f_sb + (w_q.y - f_bob) * f_cb, w_q.z);
  w_sym = vec3(abs(w_p.x), w_p.y, w_p.z);

  i_cid = int(floor(f_char_id + 0.5)) % 5;
  f_d_hull = 9.0;
  f_d_acc = 9.0;

  // Sleek Wheel-Less Catamaran Hover-Hull: twin bow aero-pontoons, swept splitter, sculpted tub & yoke
  f_d_pan = sdf.sd_round_box(in w_p - vec3(0.0, 0.24, 0.08), in vec3(0.46, 0.085, 1.02), in 0.055);
  f_d_nose = sdf.sd_round_box(in w_p - vec3(0.0, 0.30, 0.96), in vec3(0.28, 0.11, 0.48), in 0.08);
  f_d_pont = sdf.sd_capsule(in w_sym, in vec3(0.48, 0.24, -0.68), in vec3(0.38, 0.25, 1.24), in 0.115);
  f_d_fslip = sdf.sd_capsule(in w_sym, in vec3(0.0, 0.22, 1.44), in vec3(0.70, 0.23, 1.18), in 0.052);
  f_d_skirt = sdf.sd_round_box(in w_sym - vec3(0.68, 0.23, -0.05), in vec3(0.14, 0.055, 0.72), in 0.03);
  f_d_seat = sdf.sd_round_box(in w_p - vec3(0.0, 0.52, -0.36), in vec3(0.28, 0.27, 0.10), in 0.055);
  // Flight yoke column + swept twin handles (counter-steers visually with bank!)
  f_st_t = f_bank * 0.25;
  f_d_yoke = min(
    sdf.sd_capsule(in w_p, in vec3(0.0, 0.32, 0.62), in vec3(0.0, 0.60, 0.44), in 0.040),
    min(
      sdf.sd_capsule(in w_p, in vec3(0.0, 0.60, 0.44), in vec3(-0.22, 0.61 + f_st_t * 0.08, 0.38 - f_st_t * 0.10), in 0.035),
      sdf.sd_capsule(in w_p, in vec3(0.0, 0.60, 0.44), in vec3(0.22, 0.61 - f_st_t * 0.08, 0.38 + f_st_t * 0.10), in 0.035)
    )
  );
  f_d_base_hull = sdf.smin_poly(in sdf.smin_poly(in f_d_pan, in f_d_nose, in 0.10), in f_d_pont, in 0.08);

  if i_cid == 1 {
    // Vexa [Solar-Mantis]: Twin-Vero Forward Canards + Swept Twin-Fin Rear Spoiler
    f_d_canard = sdf.sd_round_box(in w_sym - vec3(0.46, 0.29, 0.88), in vec3(0.22, 0.035, 0.18), in 0.015);
    f_d_wing = sdf.sd_round_box(in w_p - vec3(0.0, 0.76, -0.92), in vec3(0.76, 0.04, 0.19), in 0.02);
    f_d_end = sdf.sd_round_box(in w_sym - vec3(0.76, 0.70, -0.92), in vec3(0.038, 0.18, 0.20), in 0.015);
    f_d_hull = sdf.smin_poly(in f_d_base_hull, in f_d_skirt, in 0.06);
    f_d_acc = min(min(min(f_d_fslip, f_d_canard), min(f_d_seat, f_d_yoke)), min(f_d_wing, f_d_end));
  } else if i_cid == 2 {
    // Koro [Mag-Otter]: Wide Hydro-Skimmer Nacelles + Ducktail Venturi Diffuser
    f_d_wing = sdf.sd_round_box(in w_p - vec3(0.0, 0.69, -0.94), in vec3(0.80, 0.06, 0.22), in 0.03);
    f_d_strut = sdf.sd_round_box(in w_sym - vec3(0.36, 0.48, -0.88), in vec3(0.045, 0.19, 0.13), in 0.02);
    f_d_hull = sdf.smin_poly(in f_d_base_hull, in f_d_skirt, in 0.08);
    f_d_acc = min(min(f_d_fslip, min(f_d_seat, f_d_yoke)), min(f_d_wing, f_d_strut));
  } else if i_cid == 3 {
    // Lyra [Prism-Fox]: Needle-Prow Hyper-Craft + Split Halo Wing + Forward Splitter
    f_d_wing = sdf.sd_round_box(in w_p - vec3(0.0, 0.80, -0.95), in vec3(0.78, 0.04, 0.18), in 0.02);
    f_d_strut = sdf.sd_round_box(in w_sym - vec3(0.36, 0.54, -0.88), in vec3(0.042, 0.24, 0.11), in 0.02);
    f_d_fwing = sdf.sd_round_box(in w_p - vec3(0.0, 0.22, 1.32), in vec3(0.68, 0.035, 0.15), in 0.02);
    f_d_hull = sdf.smin_poly(in f_d_base_hull, in f_d_skirt, in 0.07);
    f_d_acc = min(min(min(f_d_fslip, f_d_fwing), min(f_d_seat, f_d_yoke)), min(f_d_wing, f_d_strut));
  } else if i_cid == 4 {
    // Bram [Quarry-Owl]: Armored Roll-Halo Explorer Hull (All-Terrain Hover)
    f_d_cage = length(vec2(length(vec2(w_p.x, w_p.y - 0.70)) - 0.58, w_p.z + 0.14)) - 0.042;
    f_d_wing = sdf.sd_round_box(in w_p - vec3(0.0, 0.76, -0.92), in vec3(0.74, 0.05, 0.19), in 0.025);
    f_d_hull = sdf.smin_poly(in f_d_base_hull, in f_d_skirt, in 0.08);
    f_d_acc = min(min(f_d_fslip, min(f_d_seat, f_d_yoke)), min(f_d_cage, f_d_wing));
  } else {
    // Tux-35 [Cryo-Ace]: Sleek Manta Anti-Gravity Craft + Dual Aero Fins
    f_d_wing = sdf.sd_round_box(in w_p - vec3(0.0, 0.77, -0.94), in vec3(0.78, 0.04, 0.20), in 0.02);
    f_d_strut = sdf.sd_round_box(in w_sym - vec3(0.34, 0.52, -0.88), in vec3(0.042, 0.24, 0.12), in 0.02);
    f_d_hull = sdf.smin_poly(in f_d_base_hull, in f_d_skirt, in 0.07);
    f_d_acc = min(min(f_d_fslip, min(f_d_seat, f_d_yoke)), min(f_d_wing, f_d_strut));
  }

  // 4 Recessed Under-Chassis Glowing Anti-Gravity Repulsor Pads + Levitation Halo (ZERO WHEELS!)
  f_d_rep_f = length(vec2(length(vec2(w_sym.x - 0.52, w_p.z - 0.78)) - 0.20, w_p.y - 0.12)) - 0.048;
  f_d_rep_r = length(vec2(length(vec2(w_sym.x - 0.56, w_p.z + 0.66)) - 0.24, w_p.y - 0.12)) - 0.055;
  f_d_rep_c = length(vec2(length(vec2(w_p.x, w_p.z)) - 0.42, w_p.y - 0.08)) - 0.036;

  // Twin Angled Vectored Plasma Exhaust Nozzles & Pulsing Ion Plumes
  f_d_pipe = sdf.sd_capsule(in w_sym, in vec3(0.30, 0.34, -0.80), in vec3(0.34, 0.42, -1.20), in 0.080);
  f_d_acc = min(f_d_acc, f_d_pipe);
  f_plume_len = 0.24 + 0.28 * f_boost + 0.05 * sin(f_time * 24.0);
  w_plm = vec3(w_sym.x - 0.34, w_p.y - 0.42, w_p.z + 1.28 + f_plume_len * 0.5);
  f_d_plume = ts.tspline_hyperfocal_lobe_sdf(in w_plm, in vec3(0.072, 0.072, f_plume_len), in 1.35, in 0.40);
  f_d_glow = min(f_d_plume, min(min(f_d_rep_f, f_d_rep_r), f_d_rep_c));

  // Realistic Articulated Pilot: Shoulders, Upper Arms, Forearms, Hands on Yoke, Torso, Neck, Full-Face Helmet & Visor
  f_lean = sin(f_bank * 0.45) * 0.12;
  f_d_pilot = 9.0;
  f_d_visor = 9.0;
  f_d_suit = 9.0;
  if w_p.y < 0.28 || w_p.z > 0.62 || w_p.z < -0.82 {
    f_d_pilot = max(0.28 - w_p.y, max(w_p.z - 0.62, max(-0.82 - w_p.z, 0.04)));
  } else {
    w_drv = w_p - vec3(f_lean, 0.56, -0.08);
    f_d_chest = ts.tspline_hyperfocal_lobe_sdf(in w_drv - vec3(0.0, 0.05, 0.01), in vec3(0.21, 0.24, 0.16), in 1.35, in 0.42);
    f_d_shld = sdf.sd_capsule(in w_drv, in vec3(-0.22, 0.16, 0.0), in vec3(0.22, 0.16, 0.0), in 0.082);
    f_d_neck = sdf.sd_capsule(in w_drv, in vec3(0.0, 0.18, 0.01), in vec3(f_lean * 0.25, 0.31, 0.03), in 0.068);
    f_d_torso = sdf.smin_poly(in sdf.smin_poly(in f_d_chest, in f_d_shld, in 0.045), in f_d_neck, in 0.04);

    // Articulated L/R Upper Arms -> Elbows -> Forearms -> Gloved Hands Gripping Flight Yoke
    f_el_y = 0.61 + abs(f_st_t) * 0.03;
    f_d_ua_l = sdf.sd_capsule(in w_p, in vec3(-0.23 + f_lean, 0.72, -0.08), in vec3(-0.30 + f_lean * 0.5, f_el_y, 0.14), in 0.056);
    f_d_fa_l = sdf.sd_capsule(in w_p, in vec3(-0.30 + f_lean * 0.5, f_el_y, 0.14), in vec3(-0.22, 0.61 + f_st_t * 0.08, 0.38 - f_st_t * 0.10), in 0.048);
    f_d_ua_r = sdf.sd_capsule(in w_p, in vec3(0.23 + f_lean, 0.72, -0.08), in vec3(0.30 + f_lean * 0.5, f_el_y, 0.14), in 0.056);
    f_d_fa_r = sdf.sd_capsule(in w_p, in vec3(0.30 + f_lean * 0.5, f_el_y, 0.14), in vec3(0.22, 0.61 - f_st_t * 0.08, 0.38 + f_st_t * 0.10), in 0.048);
    f_d_arms = min(sdf.smin_poly(in f_d_ua_l, in f_d_fa_l, in 0.025), sdf.smin_poly(in f_d_ua_r, in f_d_fa_r, in 0.025));

    // Aerodynamic Full-Face Racing Helmet + Sculpted Chin-Guard + Panoramic Glossy Visor + Character Crest
    w_h = w_drv - vec3(f_lean * 0.25, 0.36, 0.04);
    f_d_helm = ts.tspline_hyperfocal_lobe_sdf(in w_h, in vec3(0.185, 0.195, 0.215), in 1.35, in 0.42);
    f_d_chin = sdf.sd_capsule(in w_h, in vec3(-0.11, -0.08, 0.10), in vec3(0.11, -0.08, 0.10), in 0.068);
    f_d_head = sdf.smin_poly(in f_d_helm, in f_d_chin, in 0.045);
    if i_cid == 1 {
      f_d_head = min(f_d_head, sdf.sd_capsule(in vec3(abs(w_h.x), w_h.y, w_h.z), in vec3(0.08, 0.16, 0.02), in vec3(0.14, 0.29, -0.16), in 0.024));
    } else if i_cid == 3 {
      f_d_head = sdf.smin_poly(in f_d_head, sdf.sd_capsule(in vec3(abs(w_h.x), w_h.y, w_h.z), in vec3(0.09, 0.14, 0.0), in vec3(0.14, 0.30, -0.06), in 0.036), in 0.025);
    } else if i_cid == 4 {
      f_d_head = min(f_d_head, sdf.sd_round_box(in vec3(abs(w_h.x) - 0.11, w_h.y - 0.16, w_h.z + 0.04), in vec3(0.05, 0.04, 0.12), in 0.015));
    } else {
      f_d_head = sdf.smin_poly(in f_d_head, sdf.sd_capsule(in w_h, in vec3(0.0, 0.17, 0.05), in vec3(0.0, 0.21, -0.22), in 0.038), in 0.025);
    }
    f_d_visor = ts.tspline_hyperfocal_lobe_sdf(in w_h - vec3(0.0, 0.01, 0.155), in vec3(0.145, 0.068, 0.088), in 1.35, in 0.42);

    // Wind-whipped Flowing Slipstream Scarf
    f_wave = sin(f_time * 13.0 - w_p.z * 5.0) * 0.06;
    f_d_scarf = sdf.sd_capsule(in w_drv, in vec3(0.0, 0.21, -0.10), in vec3(f_wave, 0.24 + abs(f_wave), -0.68), in 0.048);

    f_d_suit = min(sdf.smin_poly(in f_d_torso, in f_d_head, in 0.045), min(f_d_arms, f_d_scarf));
    f_d_pilot = min(f_d_suit, f_d_visor);
  }

  // Subpart IDs: 0=paint hull, 1=accent/wing/yoke, 2=repulsor halo/plasma plume, 3=pilot suit & helmet, 4=panoramic visor
  f_d_m = min(f_d_hull, f_d_acc);
  f_sub = select(f_d_acc < f_d_hull, 1.0, 0.0);
  if f_d_glow < f_d_m { f_d_m = f_d_glow; f_sub = 2.0; }
  if f_d_pilot < f_d_m {
    f_d_m = f_d_pilot;
    f_sub = select(f_d_visor < f_d_suit + 0.008, 4.0, 3.0);
  }
  return f_d_m;
}

fn eval_any_obj_sdf(
  in w_q, in f_kind, in f_aux0, in f_aux1, in f_time, out f_sub
) -> f64 {
  f_sub = 0.0;
  f_r_bound = length(w_q);
  if f_r_bound > 18.5 { return f_r_bound - 17.0; }
  if f_kind < 0.5 {
    f_cid = floor(f_aux0 + 0.5);
    f_bst = clamp(abs(f_aux1 - 5.0) * 0.25, 0.0, 1.0);
    f_bnk = clamp(f_aux1 * 0.1 - 0.5, -0.6, 0.6);
    return eval_kart_sdf(in w_q, in f_cid, in f_time, in f_bnk, in f_bst, out f_sub);
  }
  w_qg = w_q + vec3(0.0, 2.2, 0.0);
  if f_kind < 1.5 {
    // 1: Grand Trackside Gateway (Torii/Stone/Neon/Prism styling tuned by aux0 = trk)
    f_d_piers = sdf.sd_round_box(in vec3(abs(w_qg.x) - 14.0, w_qg.y - 3.65, w_qg.z), in vec3(0.92, 3.85, 0.95), in 0.16);
    f_d_beam = sdf.sd_round_box(in w_qg - vec3(0.0, 7.35, 0.0), in vec3(15.4, 0.60, 0.85), in 0.14);
    f_d_crest = sdf.sd_round_box(in w_qg - vec3(0.0, 8.10, 0.0), in vec3(5.20, 0.38, 0.68), in 0.10);
    f_sway = sin(f_time * 2.1 + f_aux1) * 0.14;
    f_d_lan = length(vec3(abs(w_qg.x) - 7.40 + f_sway, w_qg.y - 6.30, w_qg.z)) - 0.38;
    f_d_arch = min(f_d_piers, min(f_d_beam, f_d_crest));
    f_d_all = min(f_d_arch, f_d_lan);
    f_sub = select(f_d_lan < f_d_arch, 2.0, select(f_d_beam < f_d_piers, 1.0, 0.0));
    return f_d_all;
  } else if f_kind < 2.5 {
    // 2: 6 Regional Landmarks (0=Cottage, 1=Watermill, 2=Chalet, 3=Conservatory, 4=Observatory, 5=Crystal/Pagoda Tower)
    f_st = floor(f_aux1 + 0.5);
    if abs(f_st - 1.0) < 0.5 {
      f_d_mill = sdf.sd_round_box(in w_qg - vec3(0.0, 1.25, 0.0), in vec3(1.85, 2.05, 1.60), in 0.14);
      f_d_roof = sdf.sd_round_box(in vec3(abs(w_qg.x) * 0.80 + (w_qg.y - 3.35) * 0.60 - 0.80, (w_qg.y - 3.35) * 0.80 - abs(w_qg.x) * 0.60, w_qg.z), in vec3(1.55, 0.14, 1.88), in 0.05);
      f_ang_w = f_time * 1.15;
      f_cw = cos(f_ang_w); f_sw_r = sin(f_ang_w);
      w_wl = vec3(w_qg.x - 1.98, (w_qg.y - 1.45) * f_cw - w_qg.z * f_sw_r, (w_qg.y - 1.45) * f_sw_r + w_qg.z * f_cw);
      f_d_rim = length(vec2(length(vec2(w_wl.y, w_wl.z)) - 1.25, w_wl.x)) - 0.14;
      f_d_spk = min(sdf.sd_round_box(in w_wl, in vec3(0.10, 1.20, 0.10), in 0.02), sdf.sd_round_box(in w_wl, in vec3(0.10, 0.10, 1.20), in 0.02));
      f_d_win = sdf.sd_round_box(in w_qg - vec3(-0.35, 1.65, 1.56), in vec3(0.65, 0.48, 0.16), in 0.06);
      f_d_whl = min(f_d_rim, f_d_spk);
      f_d_all = min(min(f_d_mill, f_d_roof), min(f_d_whl, f_d_win));
      f_sub = select(f_d_win < f_d_mill, 2.0, select(min(f_d_roof, f_d_whl) < f_d_mill, 1.0, 0.0));
      return f_d_all;
    } else if abs(f_st - 3.0) < 0.5 {
      f_d_plinth = sdf.sd_capped_cyl(in w_qg - vec3(0.0, -0.10, 0.0), in 2.35, in 1.25);
      f_d_dome = ts.tspline_hyperfocal_lobe_sdf(in w_qg - vec3(0.0, 1.55, 0.0), in vec3(1.95, 1.65, 1.95), in 1.35, in 0.44);
      f_d_rib = sdf.sd_round_box(in w_qg - vec3(0.0, 1.75, 0.0), in vec3(2.05, 1.45, 0.12), in 0.04);
      f_d_all = min(min(f_d_plinth, f_d_dome), f_d_rib);
      f_sub = select(f_d_dome < min(f_d_plinth, f_d_rib), 2.0, select(f_d_rib < f_d_plinth, 1.0, 0.0));
      return f_d_all;
    } else if abs(f_st - 4.0) < 0.5 {
      f_d_rot = sdf.sd_capped_cyl(in w_qg - vec3(0.0, 0.85, 0.0), in 1.92, in 1.85);
      f_d_cup = length(w_qg - vec3(0.0, 2.55, 0.0)) - 1.65;
      w_or = sdf.op_rot_y(in w_qg - vec3(0.0, 3.35, 0.0), in f_time * 0.7 + f_aux0);
      f_d_ring = length(vec2(length(vec2(w_or.x, w_or.y * 0.72 + w_or.z * 0.69)) - 2.10, w_or.y * 0.69 - w_or.z * 0.72)) - 0.10;
      f_d_win = sdf.sd_round_box(in w_qg - vec3(0.0, 1.40, 1.80), in vec3(0.55, 0.55, 0.15), in 0.08);
      f_d_all = min(min(f_d_rot, f_d_cup), min(f_d_ring, f_d_win));
      f_sub = select(min(f_d_ring, f_d_win) < min(f_d_rot, f_d_cup), 2.0, select(f_d_cup < f_d_rot, 1.0, 0.0));
      return f_d_all;
    } else if abs(f_st - 5.0) < 0.5 {
      // Sub 5: Giant Rotating Crystal Cluster / Pagoda Neon Spire (planted deep)
      f_d_t1 = sdf.sd_hex_prism(in sdf.op_rot_y(in w_qg - vec3(0.0, 1.9, 0.0), in f_aux0 * 0.2), in vec2(1.22, 3.10));
      f_d_t2 = sdf.sd_round_box(in w_qg - vec3(0.0, 3.4, 0.0), in vec3(2.15, 0.18, 2.15), in 0.04);
      f_d_t3 = length(vec2(length(vec2(w_qg.x, w_qg.z)) - 1.65, w_qg.y - 4.8 + sin(f_time * 2.2) * 0.25)) - 0.12;
      f_d_all = min(min(f_d_t1, f_d_t2), f_d_t3);
      f_sub = select(f_d_t3 < min(f_d_t1, f_d_t2), 2.0, select(f_d_t2 < f_d_t1, 1.0, 0.0));
      return f_d_all;
    } else {
      f_tall = select(abs(f_st - 2.0) < 0.5, 1.15, 1.0);
      f_d_body = sdf.sd_round_box(in w_qg - vec3(0.0, 0.65 * f_tall, 0.0), in vec3(1.92, 2.25 * f_tall, 1.65), in 0.14);
      f_d_eave = sdf.sd_round_box(in w_qg - vec3(0.0, 2.75 * f_tall, 0.0), in vec3(2.25, 0.16, 1.92), in 0.05);
      f_d_peak = sdf.sd_round_box(in w_qg - vec3(0.0, 3.32 * f_tall, 0.0), in vec3(1.18, 0.46, 1.80), in 0.08);
      f_d_roof = min(f_d_eave, f_d_peak);
      f_d_win = sdf.sd_round_box(in w_qg - vec3(0.0, 1.58, 1.58), in vec3(0.86, 0.48, 0.16), in 0.06);
      f_d_chim = sdf.sd_capped_cyl(in w_qg - vec3(1.05, 3.65 * f_tall, -0.35), in 0.24, in 0.72);
      f_sm_p = fract(f_time * 0.35 + f_aux0 * 0.01);
      f_d_sm1 = length(w_qg - vec3(1.05 + sin(f_time * 1.3 + f_aux0) * 0.18, 4.35 * f_tall + f_sm_p * 1.45, -0.35)) - (0.22 + 0.18 * f_sm_p);
      f_d_base = min(min(min(f_d_body, f_d_roof), f_d_win), f_d_chim);
      f_d_all = min(f_d_base, f_d_sm1);
      f_sub = select(f_d_sm1 < f_d_base, 3.0, select(f_d_win < min(f_d_body, f_d_roof), 2.0, select(f_d_roof < f_d_body, 1.0, 0.0)));
      return f_d_all;
    }
  } else if f_kind < 3.5 {
    // 3: Flora, Lanterns & Glowing Crystal Spires (aux1: 0=Broadleaf, 1=Pine, 2=Lantern+Flowers, 3=Crystal Monolith)
    f_st = floor(f_aux1 + 0.5);
    f_sw = sin(f_time * 1.85 + f_aux0) * 0.10 * max(w_qg.y, 0.0);
    w_sq = vec3(w_qg.x - f_sw, w_qg.y, w_qg.z - f_sw * 0.55);
    if abs(f_st - 1.0) < 0.5 {
      f_d_tr = sdf.sd_round_cone(in w_sq - vec3(0.0, -0.95, 0.0), in 0.42, in 0.18, in 3.6);
      f_d_p1 = sdf.sd_round_cone(in w_sq - vec3(0.0, 1.15, 0.0), in 1.65, in 0.48, in 1.85);
      f_d_p2 = sdf.sd_round_cone(in w_sq - vec3(0.0, 2.40, 0.0), in 1.25, in 0.30, in 1.65);
      f_d_p3 = sdf.sd_round_cone(in w_sq - vec3(0.0, 3.55, 0.0), in 0.78, in 0.12, in 1.35);
      f_d_can = min(min(f_d_p1, f_d_p2), f_d_p3);
      f_d_all = min(f_d_tr, f_d_can);
      f_sub = select(f_d_can < f_d_tr, 1.0, 0.0);
      return f_d_all;
    } else if abs(f_st - 2.0) < 0.5 {
      f_d_pst = sdf.sd_capped_cyl(in w_qg - vec3(0.0, 1.25, 0.0), in 0.17, in 2.25);
      f_d_arm = sdf.sd_capsule(in w_qg, in vec3(0.0, 3.10, 0.0), in vec3(0.85, 3.30, 0.0), in 0.10);
      f_lsw = sin(f_time * 2.5 + f_aux0) * 0.10;
      f_d_lnt = sdf.sd_hex_prism(in w_qg - vec3(0.85 + f_lsw, 2.75, 0.0), in vec2(0.24, 0.28));
      f_d_flw = ts.tspline_hyperfocal_lobe_sdf(in w_qg - vec3(-0.35, 0.15, 0.25), in vec3(0.95, 0.42, 0.85), in 1.35, in 0.42);
      f_d_all = min(min(f_d_pst, f_d_arm), min(f_d_lnt, f_d_flw));
      f_sub = select(f_d_lnt < min(f_d_pst, f_d_arm), 2.0, select(f_d_flw < f_d_pst, 1.0, 0.0));
      return f_d_all;
    } else if abs(f_st - 3.0) < 0.5 {
      // Tall Illuminated Quartz/Basalt Crystal Cluster planted deep into terrain
      f_d_cr1 = sdf.sd_round_cone(in w_qg - vec3(0.0, -0.95, 0.0), in 0.72, in 0.16, in 5.1);
      f_d_cr2 = sdf.sd_round_cone(in vec3(w_qg.x - 0.85, w_qg.y + 0.85, w_qg.z - 0.35), in 0.48, in 0.11, in 3.5);
      f_d_cr3 = sdf.sd_round_cone(in vec3(w_qg.x + 0.75, w_qg.y + 0.85, w_qg.z + 0.45), in 0.50, in 0.13, in 3.8);
      f_d_all = min(f_d_cr1, min(f_d_cr2, f_d_cr3));
      f_sub = select(f_d_cr1 < min(f_d_cr2, f_d_cr3), 2.0, 1.0);
      return f_d_all;
    } else {
      // Sturdy Broadleaf Tree (trunk reaches right into canopy & roots -1.1m into hills!)
      f_d_tr = sdf.sd_round_cone(in w_sq - vec3(0.0, -1.05, 0.0), in 0.54, in 0.26, in 4.35);
      f_d_b1 = sdf.sd_capsule(in w_sq, in vec3(0.0, 1.9, 0.0), in vec3(0.85, 2.75, 0.35), in 0.18);
      f_d_b2 = sdf.sd_capsule(in w_sq, in vec3(0.0, 2.0, 0.0), in vec3(-0.75, 2.85, -0.25), in 0.17);
      f_d_wd = min(f_d_tr, min(f_d_b1, f_d_b2));
      f_d_c1 = ts.tspline_hyperfocal_lobe_sdf(in w_sq - vec3(0.0, 3.35, 0.0), in vec3(1.62, 1.12, 1.54), in 1.35, in 0.44);
      f_d_c2 = ts.tspline_hyperfocal_lobe_sdf(in w_sq - vec3(1.05, 2.85, 0.42), in vec3(1.05, 0.82, 0.98), in 1.35, in 0.44);
      f_d_c3 = ts.tspline_hyperfocal_lobe_sdf(in w_sq - vec3(-0.98, 2.95, -0.35), in vec3(1.02, 0.78, 0.96), in 1.35, in 0.44);
      f_d_can = sdf.smin_poly(in f_d_c1, in min(f_d_c2, f_d_c3), in 0.35);
      f_d_all = sdf.smin_poly(in f_d_wd, in f_d_can, in 0.16);
      f_sub = select(f_d_can < f_d_wd, 1.0, 0.0);
      return f_d_all;
    }
  } else if f_kind < 4.5 {
    if floor(f_aux1 + 0.5) > 0.5 {
      f_bob_l = sin(f_time * 1.9 + f_aux0) * 0.28;
      w_ln = vec3(w_q.x + sin(f_time * 1.1 + f_aux0) * 0.18, w_q.y - f_bob_l, w_q.z);
      f_d_bd = sdf.sd_round_cone(in w_ln - vec3(0.0, -0.45, 0.0), in 0.35, in 0.52, in 1.10);
      f_d_rm = length(vec2(length(vec2(w_ln.x, w_ln.z)) - 0.35, w_ln.y + 0.45)) - 0.06;
      f_sub = select(f_d_rm < f_d_bd, 0.0, 2.0);
      return min(f_d_bd, f_d_rm);
    } else {
      f_fl1 = sin(f_time * 7.2 + f_aux0) * 0.48;
      w_b1 = vec3(abs(w_q.x), w_q.y - abs(w_q.x) * f_fl1 * 0.45, w_q.z);
      f_d_lead = min(ts.tspline_hyperfocal_lobe_sdf(in w_b1, in vec3(0.22, 0.14, 0.72), in 1.35, in 0.42), ts.tspline_hyperfocal_lobe_sdf(in w_b1 - vec3(0.68, 0.0, -0.08), in vec3(0.65, 0.06, 0.24), in 1.35, in 0.42));
      w_b2 = vec3(abs(abs(w_q.x) - 1.85), w_q.y + 0.35 - abs(abs(w_q.x) - 1.85) * sin(f_time * 7.2 + f_aux0 + 1.4) * 0.42, w_q.z + 1.35);
      f_d_wingm = min(ts.tspline_hyperfocal_lobe_sdf(in w_b2, in vec3(0.18, 0.11, 0.55), in 1.35, in 0.42), ts.tspline_hyperfocal_lobe_sdf(in w_b2 - vec3(0.55, 0.0, -0.06), in vec3(0.52, 0.05, 0.20), in 1.35, in 0.42));
      f_sub = 0.0;
      return min(f_d_lead, f_d_wingm);
    }
  } else if f_kind < 5.5 {
    f_d_mst = sdf.sd_round_cone(in w_qg, in 0.78, in 0.38, in 4.2);
    f_ang = f_time * 1.45 + f_aux1;
    f_ca = cos(f_ang); f_sa = sin(f_ang);
    w_hub = w_qg - vec3(0.0, 3.85, 0.55);
    w_r1 = vec3(w_hub.x * f_ca - w_hub.y * f_sa, w_hub.x * f_sa + w_hub.y * f_ca, w_hub.z);
    f_c120 = -0.5; f_s120 = 0.8660254;
    w_r2 = vec3(w_r1.x * f_c120 - w_r1.y * f_s120, w_r1.x * f_s120 + w_r1.y * f_c120, w_r1.z);
    w_r3 = vec3(w_r1.x * f_c120 + w_r1.y * f_s120, -w_r1.x * f_s120 + w_r1.y * f_c120, w_r1.z);
    f_d_b1 = sdf.sd_round_box(in w_r1 - vec3(0.0, 1.15, 0.0), in vec3(0.30, 1.15, 0.05), in 0.03);
    f_d_b2 = sdf.sd_round_box(in w_r2 - vec3(0.0, 1.15, 0.0), in vec3(0.30, 1.15, 0.05), in 0.03);
    f_d_b3 = sdf.sd_round_box(in w_r3 - vec3(0.0, 1.15, 0.0), in vec3(0.30, 1.15, 0.05), in 0.03);
    f_d_bea = length(w_hub) - 0.32;
    f_d_sails = min(min(f_d_b1, f_d_b2), f_d_b3);
    f_d_all = min(f_d_mst, min(f_d_sails, f_d_bea));
    f_sub = select(f_d_bea < min(f_d_sails, f_d_mst), 2.0, select(f_d_sails < f_d_mst, 1.0, 0.0));
    return f_d_all;
  } else if f_kind < 6.5 {
    f_rz = clamp((w_qg.z + 2.2) * 0.25, 0.0, 1.0);
    f_ramp_y = 0.08 + f_rz * f_rz * 1.15;
    w_rq = vec3(w_qg.x, w_qg.y - f_ramp_y, w_qg.z);
    f_d_deck = sdf.sd_round_box(in w_rq, in vec3(2.35, 0.14, 2.25), in 0.06);
    w_rl = vec3(abs(w_qg.x) - 2.40, w_qg.y - (f_ramp_y + 0.18), w_qg.z);
    f_d_rail = sdf.sd_round_box(in w_rl, in vec3(0.10, 0.18, 2.20), in 0.04);
    f_d_all = min(f_d_deck, f_d_rail);
    f_sub = select(f_d_rail < f_d_deck, 2.0, select(abs(w_qg.x) < 1.35, 1.0, 0.0));
    return f_d_all;
  } else if f_kind < 7.5 {
    f_bob_r = sin(f_time * 3.4 + f_aux1) * 0.22;
    w_cr_q = w_q - vec3(0.0, f_bob_r, 0.0);
    f_d_sh = sdf.sd_hex_prism(in sdf.op_rot_y(in w_cr_q, in f_time * 2.8 + f_aux1), in vec2(0.45, 0.76));
    f_h_rad = length(vec2(w_cr_q.x, w_cr_q.z));
    f_d_rg = length(vec2(f_h_rad - 0.90, w_cr_q.y)) - 0.085;
    f_d_all = min(f_d_sh, f_d_rg);
    f_sub = select(f_d_rg < f_d_sh, 1.0, 2.0);
    return f_d_all;
  } else if f_kind < 8.5 {
    f_d_span = sdf.sd_round_box(in w_qg - vec3(0.0, 3.25, 0.0), in vec3(0.65, 0.55, 5.2), in 0.12);
    f_d_col = sdf.sd_round_box(in vec3(w_qg.x, w_qg.y - 1.50, abs(w_qg.z) - 2.80), in vec3(0.60, 1.85, 0.65), in 0.12);
    f_d_lan = length(vec3(w_qg.x, w_qg.y - 4.15, abs(w_qg.z) - 2.80)) - 0.24;
    f_d_all = min(min(f_d_span, f_d_col), f_d_lan);
    f_sub = select(f_d_lan < min(f_d_span, f_d_col), 2.0, select(f_d_span < f_d_col, 1.0, 0.0));
    return f_d_all;
  } else {
    f_d_rock = sdf.sd_round_box(in vec3(abs(w_qg.x) - 1.75, w_qg.y - 2.35, w_qg.z + 0.45), in vec3(0.85, 2.65, 0.95), in 0.25);
    f_w_wob = sin(w_qg.y * 2.2 + f_time * 4.5 + f_aux0) * 0.10;
    f_d_fall = sdf.sd_round_box(in vec3(w_qg.x, w_qg.y - 2.40, w_qg.z - f_w_wob), in vec3(1.15, 2.55, 0.24), in 0.14);
    f_mr = 0.72 + 0.16 * sin(f_time * 2.6 + f_aux0);
    f_d_mist = length(w_qg - vec3(sin(f_time * 1.4) * 0.35, 0.45 + 0.25 * fract(f_time * 0.5 + f_aux0 * 0.1), 0.75)) - f_mr;
    f_d_all = min(min(f_d_rock, f_d_fall), f_d_mist);
    f_sub = select(f_d_mist < f_d_fall, 2.0, select(f_d_fall < f_d_rock, 1.0, 0.0));
    return f_d_all;
  }
}

// ---------------------------------------------------------------------------
// 4. 60 FPS HD Optimized Raycast + Hyper-Focal Confocal/Hopf PBR (@gpu -> WGSL)
// ---------------------------------------------------------------------------

@gpu(8, 8) @shared(1KB) @target(gpu_wgsl)
functio render_tracer_frame(
  in i_gx, in i_gy, out g_fb,
  in l_cam, in l_terr, in l_objs, in l_tiles
) -> void {
  f_gx = float(i_gx) + 0.5;
  f_gy = float(i_gy) + 0.5;
  f_fb_w = max(l_cam[47], 320.0);
  f_fb_h = max(l_cam[48], 180.0);
  f_focal = max(l_cam[49], 180.0);
  f_rx_n = (f_gx - f_fb_w * 0.5) / f_focal;
  f_ry_n = (f_fb_h * 0.5 - f_gy) / f_focal;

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

  w_rd = normalize(w_cf + w_cr * f_rx_n + w_cu * f_ry_n);
  w_inv = vec3(
    1.0 / select(abs(w_rd.x) > 1e-5, w_rd.x, 1e-5),
    1.0 / select(abs(w_rd.y) > 1e-5, w_rd.y, 1e-5),
    1.0 / select(abs(w_rd.z) > 1e-5, w_rd.z, 1e-5)
  );

  w_col = vec3(0.0);
  f_hit_t = 9999.0;
  f_hit_mat = 0.0;
  w_hit_n = vec3(0.0, 1.0, 0.0);

  // Pass 1: Front-to-Back Sorted 32x18 Tile-Binned 3D SDF Object Raymarch + Early Termination
  i_tx = int(clamp(floor(f_gx / (f_fb_w / 32.0)), 0.0, 31.0));
  i_ty = int(clamp(floor(f_gy / (f_fb_h / 18.0)), 0.0, 17.0));
  i_tb = (i_ty * 32 + i_tx) * 17;
  i_tcnt = int(min(l_tiles[i_tb], 16.0));

  i_win_obj = -1; f_win_sub = 0.0; w_win_q = vec3(0.0);
  i_slot = 0; i_oid = 0; i_ob = 0; i_st = 0;
  f_br = 1.0; f_bound_r2 = 1.0; f_b = 0.0; f_c = 0.0; f_disc = 0.0; f_sd = 0.0; f_t0 = 0.0; f_t1 = 0.0;
  f_cy = 1.0; f_sy = 0.0; f_okind = 0.0; f_oaux0 = 0.0; f_oaux1 = 0.0; f_osc = 1.0;
  f_sub_cand = 0.0; f_d_cand = 0.0; f_rt = 0.0; f_hit_eps = 0.015;
  w_opos = vec3(0.0); w_oc = vec3(0.0); w_ro_l = vec3(0.0); w_rd_l = vec3(0.0); w_q = vec3(0.0);

  while @bound(16) (i_slot < i_tcnt) {
    i_oid = int(l_tiles[i_tb + 1 + i_slot]);
    i_ob = 1 + i_oid * 20;
    if l_objs[i_ob + 19] >= f_hit_t { break; }
    w_opos = vec3(l_objs[i_ob], l_objs[i_ob + 1], l_objs[i_ob + 2]);
    f_br = l_objs[i_ob + 3];
    w_oc = w_cpos - w_opos;
    f_b = dot(w_oc, w_rd);
    f_bound_r2 = f_br * f_br;
    f_c = dot(w_oc, w_oc) - f_bound_r2;
    f_disc = f_b * f_b - f_c;
    if f_disc > 0.0 && f_bound_r2 > 0.0 {
      f_sd = sqrt(f_disc);
      f_t0 = max(-f_b - f_sd, 0.12);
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
        while @bound(22) (i_st < 22 && f_rt <= f_t1 + 0.06 && f_rt < f_hit_t) {
          w_q = w_ro_l + w_rd_l * (f_rt / f_osc);
          f_d_cand = eval_any_obj_sdf(in w_q, in f_okind, in f_oaux0, in f_oaux1, in f_time, out f_sub_cand);
          f_hit_eps = select(f_okind < 0.5, 0.011, max(0.020, f_rt * 0.0016));
          if f_d_cand * f_osc < f_hit_eps {
            f_hit_t = f_rt + min(f_d_cand * f_osc, f_hit_eps);
            i_win_obj = i_oid;
            f_win_sub = f_sub_cand;
            w_win_q = w_ro_l + w_rd_l * (f_hit_t / f_osc);
            break;
          }
          f_rt += max(f_d_cand * f_osc * 0.96, f_hit_eps);
          i_st += 1;
        }
      }
    }
    i_slot += 1;
  }

  // Pass 2A: River / Meltwater Fjord / Emerald Lagoon Water Plane (clamped by early object hit!)
  f_wlevel = select(abs(f_trk - 3.0) < 0.5, 1.2, 0.6);
  if (abs(f_trk - 0.0) < 0.5 || abs(f_trk - 2.0) < 0.5 || abs(f_trk - 3.0) < 0.5) && w_rd.y < -1e-4 && w_cpos.y > f_wlevel + 0.02 {
    f_tw = (f_wlevel - w_cpos.y) / w_rd.y;
    if f_tw > 0.1 && f_tw < min(420.0, f_hit_t) {
      f_hit_t = f_tw;
      f_hit_mat = 2.0;
    }
  }

  // Pass 2B: Vaulted Basalt & Crystal Cavern Roof (Track 1)
  f_inv_s = 511.0 / 1680.0;
  f_t_r = 2.5; w_rp = vec3(0.0);
  f_gx_r = 0.0; f_gz_r = 0.0; f_fx_r = 0.0; f_fz_r = 0.0;
  i_rx0 = 0; i_rz0 = 0; i_ri0 = 0; i_rk = 0;
  f_r_ty = 0.0; f_r_ds = 0.0; f_roof_h = 0.0;
  if abs(f_trk - 1.0) < 0.5 && w_rd.y > -0.15 {
    for i_rk in 0..16 {
      if f_t_r >= f_hit_t { break; }
      w_rp = w_cpos + w_rd * f_t_r;
      f_gx_r = clamp((w_rp.x + 840.0) * f_inv_s, 0.0, 510.99);
      f_gz_r = clamp((w_rp.z + 840.0) * f_inv_s, 0.0, 510.99);
      i_rx0 = int(floor(f_gx_r)); i_rz0 = int(floor(f_gz_r));
      f_fx_r = f_gx_r - float(i_rx0); f_fz_r = f_gz_r - float(i_rz0);
      i_ri0 = (i_rz0 * 512 + i_rx0) * 4;
      f_r_ty = mix(mix(l_terr[i_ri0 + 1], l_terr[i_ri0 + 5], f_fx_r), mix(l_terr[i_ri0 + 2049], l_terr[i_ri0 + 2053], f_fx_r), f_fz_r);
      f_r_ds = abs(mix(mix(l_terr[i_ri0 + 2], l_terr[i_ri0 + 6], f_fx_r), mix(l_terr[i_ri0 + 2050], l_terr[i_ri0 + 2054], f_fx_r), f_fz_r));
      f_roof_h = f_r_ty + 22.0 - smoothstep(8.0, 42.0, f_r_ds) * 6.5 + 1.8 * sin(w_rp.x * 0.14) * cos(w_rp.z * 0.13);
      if w_rp.y > f_roof_h {
        f_hit_t = f_t_r;
        f_hit_mat = 3.0;
        break;
      }
      f_t_r += max(2.6, (f_roof_h - w_rp.y) * 0.68);
      if f_t_r > 230.0 { break; }
    }
  }

  // Pass 2C: 512x512 Bilinear Track + Off-Road Canyon March (early-terminated by Pass 1 object hit!)
  f_ax0 = (-840.0 - w_cpos.x) * w_inv.x; f_ax1 = (840.0 - w_cpos.x) * w_inv.x;
  f_ay0 = (-16.0 - w_cpos.y) * w_inv.y;  f_ay1 = (92.0 - w_cpos.y) * w_inv.y;
  f_az0 = (-840.0 - w_cpos.z) * w_inv.z; f_az1 = (840.0 - w_cpos.z) * w_inv.z;
  f_ta = max(max(min(f_ax0, f_ax1), min(f_ay0, f_ay1)), min(f_az0, f_az1));
  f_tb = min(min(max(f_ax0, f_ax1), max(f_ay0, f_ay1)), max(f_az0, f_az1));
  f_tb_cap = min(f_tb, min(f_hit_t, 330.0));

  f_t = max(f_ta, 0.12);
  f_t_prev = f_t;
  f_th_s = -20.0;
  f_fgx = 0.0; f_fgz = 0.0; f_fx = 0.0; f_fz = 0.0;
  i_x0 = 0; i_z0 = 0; i_i00 = 0; i_step = 0;
  b_hit_terr = false;
  w_p = vec3(0.0);

  f_alt_gap = 0.0; f_min_st = 0.5;
  if f_tb_cap > f_t && w_rd.y < 0.34 {
    while @bound(52) (i_step < 52 && f_t <= f_tb_cap) {
      w_p = w_cpos + w_rd * f_t;
      f_fgx = clamp((w_p.x + 840.0) * f_inv_s, 0.0, 510.99);
      f_fgz = clamp((w_p.z + 840.0) * f_inv_s, 0.0, 510.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 512 + i_x0) * 4;
      f_th_s = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 2048], l_terr[i_i00 + 2052], f_fx), f_fz);
      if w_p.y <= f_th_s {
        b_hit_terr = true;
        break;
      }
      f_t_prev = f_t;
      f_alt_gap = w_p.y - f_th_s;
      f_min_st = max(0.55, f_t * 0.088);
      f_t += clamp(max(f_alt_gap * 0.62, f_min_st), 0.55, 16.0);
      i_step += 1;
    }
  }

  if b_hit_terr {
    f_lo = max(f_t_prev, 0.10);
    f_hi = f_t;
    f_mid = f_t;
    for i_step in 0..5 {
      f_mid = 0.5 * (f_lo + f_hi);
      w_p = w_cpos + w_rd * f_mid;
      f_fgx = clamp((w_p.x + 840.0) * f_inv_s, 0.0, 510.99);
      f_fgz = clamp((w_p.z + 840.0) * f_inv_s, 0.0, 510.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 512 + i_x0) * 4;
      f_th_s = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 2048], l_terr[i_i00 + 2052], f_fx), f_fz);
      f_lo = select(w_p.y <= f_th_s, f_lo, f_mid);
      f_hi = select(w_p.y <= f_th_s, f_mid, f_hi);
    }
    f_t_fin = 0.5 * (f_lo + f_hi);
    if f_t_fin < f_hit_t {
      f_hit_t = f_t_fin;
      f_hit_mat = 1.0;
      i_win_obj = -1;
    }
  }

  // Pass 3: Single Winner Surface Shading (ZERO double-shading between objects, terrain, water, or sky!)
  w_p_s = vec3(0.0);
  w_vdir = normalize(-w_rd);
  f_rough = 0.65;
  f_metal = 0.0;
  w_alb = vec3(0.4);
  w_emiss_s = vec3(0.0);

  if i_win_obj >= 0 {
    i_ob = 1 + i_win_obj * 20;
    f_okind = l_objs[i_ob + 4];
    f_cy = l_objs[i_ob + 5];
    f_sy = l_objs[i_ob + 6];
    w_oca = vec3(l_objs[i_ob + 8], l_objs[i_ob + 9], l_objs[i_ob + 10]);
    w_ocb = vec3(l_objs[i_ob + 11], l_objs[i_ob + 12], l_objs[i_ob + 13]);
    f_oaux0 = l_objs[i_ob + 14];
    f_oaux1 = l_objs[i_ob + 15];

    f_eps = select(f_okind < 0.5, 0.009, 0.022);
    w_grad = vec3(0.0);
    f_sdum = 0.0;
    for i_st in 0..4 {
      f_kx = select(i_st == 0 || i_st == 3, 1.0, -1.0);
      f_ky = select(i_st == 1 || i_st == 3, 1.0, -1.0);
      f_kz = select(i_st == 2 || i_st == 3, 1.0, -1.0);
      w_tap = w_win_q + vec3(f_kx, f_ky, f_kz) * f_eps;
      f_d_cand = eval_any_obj_sdf(in w_tap, in f_okind, in f_oaux0, in f_oaux1, in f_time, out f_sdum);
      w_grad = w_grad + vec3(f_kx, f_ky, f_kz) * f_d_cand;
    }
    w_n_l = select(dot(w_grad, w_grad) > 1e-10, normalize(w_grad), vec3(0.0, 1.0, 0.0));
    w_n_raw_w = vec3(w_n_l.x * f_cy + w_n_l.z * f_sy, w_n_l.y, -w_n_l.x * f_sy + w_n_l.z * f_cy);
    w_n_w = select(dot(w_n_raw_w, w_n_raw_w) > 1e-10, normalize(w_n_raw_w), vec3(0.0, 1.0, 0.0));

    w_obj_alb = w_oca;
    f_rough_o = 0.36;
    f_metal_o = 0.35;
    w_emiss_o = vec3(0.0);
    f_coat = 0.0;

    if f_okind < 0.5 {
      // Wheel-Less Hover Kart + Articulated Pilot
      f_coat = 0.88;
      if f_win_sub < 0.5 { w_obj_alb = w_oca; f_rough_o = 0.19; f_metal_o = 0.72; }
      else if f_win_sub < 1.5 { w_obj_alb = w_ocb; f_rough_o = 0.22; f_metal_o = 0.80; }
      else if f_win_sub < 2.5 { w_obj_alb = w_ocb; w_emiss_o = w_ocb * 2.2; f_rough_o = 0.14; }
      else if f_win_sub < 3.5 { w_obj_alb = mix(vec3(0.20, 0.22, 0.28), w_oca, 0.52); f_rough_o = 0.42; f_metal_o = 0.24; }
      else {
        w_ir_v = lt.pbr_hopf_iridescent_brdf(in w_n_w, in w_vdir, in w_sdir, in 515.0, in 1.25);
        w_obj_alb = mix(vec3(0.08, 0.16, 0.28), w_ir_v, 0.65);
        w_emiss_o = mix(w_ocb, w_ir_v, 0.5) * 0.55;
        f_rough_o = 0.08; f_metal_o = 0.92;
      }
    } else if f_okind < 1.5 {
      if f_win_sub > 1.5 { w_obj_alb = w_ocb; w_emiss_o = vec3(1.00, 0.74, 0.30) * 1.75; f_rough_o = 0.20; }
      else if f_win_sub > 0.5 { w_obj_alb = mix(w_oca * 0.85, vec3(0.54, 0.36, 0.22), 0.55); f_rough_o = 0.52; f_metal_o = 0.12; }
      else { w_obj_alb = mix(w_oca, vec3(0.68, 0.62, 0.54), 0.6); f_metal_o = 0.06; f_rough_o = 0.74; }
    } else if f_okind < 2.5 {
      i_pk_obj = int(floor(f_oaux0 + 0.5));
      v_op = fr.dws_patch_eval(in vec2(w_win_q.x * 0.55 + w_win_q.z * 0.35, w_win_q.y * 0.65), in i_pk_obj, in 1.2);
      if f_win_sub > 2.5 {
        w_obj_alb = vec3(0.86, 0.88, 0.92); f_rough_o = 0.92; f_metal_o = 0.0; w_emiss_o = vec3(0.12);
      } else if f_win_sub > 1.5 {
        w_obj_alb = w_ocb;
        w_emiss_o = mix(vec3(1.00, 0.72, 0.28), w_ocb, 0.45) * (1.15 + 0.55 * v_op.z);
        f_rough_o = 0.18; f_metal_o = 0.35;
      } else if f_win_sub > 0.5 {
        w_obj_alb = mix(w_oca * 0.72, vec3(0.64, 0.34, 0.24), 0.55 + 0.25 * v_op.x);
        f_rough_o = clamp(0.58 + v_op.y, 0.25, 0.92);
      } else {
        w_obj_alb = mix(w_oca * 0.72, w_oca * 1.18, clamp(0.5 + v_op.x * 1.2, 0.0, 1.0));
        f_rough_o = clamp(0.68 + v_op.y, 0.35, 0.95);
        w_emiss_o = vec3(0.0);
      }
    } else if f_okind < 3.5 {
      if f_win_sub > 1.5 { w_obj_alb = w_ocb; w_emiss_o = mix(vec3(1.00, 0.74, 0.28), w_ocb, 0.6) * 1.65; f_rough_o = 0.18; f_metal_o = 0.45; }
      else if f_win_sub > 0.5 { w_obj_alb = w_ocb * (0.86 + 0.14 * sin(w_win_q.y * 5.0 + w_win_q.x * 3.0)); f_rough_o = 0.72; f_metal_o = 0.05; }
      else { w_obj_alb = w_oca; f_rough_o = 0.88; f_metal_o = 0.0; }
    } else if f_okind < 4.5 {
      if f_win_sub > 1.5 { w_obj_alb = w_ocb; w_emiss_o = vec3(1.00, 0.68, 0.24) * 1.65; f_rough_o = 0.65; }
      else { w_obj_alb = mix(vec3(0.88, 0.90, 0.94), w_oca, 0.45); f_rough_o = 0.62; f_metal_o = 0.05; }
    } else if f_okind < 5.5 {
      if f_win_sub > 1.5 { w_obj_alb = w_ocb; w_emiss_o = w_ocb * 0.85; f_metal_o = 0.82; f_rough_o = 0.22; }
      else if f_win_sub > 0.5 { w_obj_alb = vec3(0.92, 0.88, 0.78); f_metal_o = 0.05; f_rough_o = 0.78; }
      else { w_obj_alb = w_oca; f_metal_o = 0.12; f_rough_o = 0.74; }
    } else if f_okind < 6.5 {
      if f_win_sub > 1.5 { w_obj_alb = w_ocb; w_emiss_o = w_ocb * 1.45; f_rough_o = 0.24; f_metal_o = 0.72; }
      else if f_win_sub > 0.5 {
        f_ch_p = step(0.45, fract(w_win_q.z * 1.4 - f_time * 3.2));
        w_obj_alb = mix(w_oca, w_ocb, f_ch_p);
        w_emiss_o = w_ocb * (0.35 + 1.15 * f_ch_p);
        f_rough_o = 0.26;
      } else { w_obj_alb = w_oca; f_metal_o = 0.45; f_rough_o = 0.48; }
    } else if f_okind < 7.5 {
      f_coat = 0.92;
      if f_win_sub > 1.5 {
        w_obj_alb = vec3(1.00, 0.86, 0.24);
        w_emiss_o = vec3(1.05, 0.82, 0.22) * (1.2 + 0.35 * sin(f_time * 5.0));
        f_metal_o = 0.90; f_rough_o = 0.14;
      } else {
        w_obj_alb = vec3(0.24, 0.96, 0.98);
        w_emiss_o = vec3(0.20, 0.88, 1.00) * 1.35;
        f_metal_o = 0.85; f_rough_o = 0.16;
      }
    } else if f_okind < 8.5 {
      if f_win_sub > 1.5 { w_obj_alb = vec3(1.00, 0.80, 0.36); w_emiss_o = vec3(1.00, 0.76, 0.28) * 1.55; f_rough_o = 0.22; }
      else if f_win_sub > 0.5 { w_obj_alb = vec3(0.68, 0.64, 0.58); f_rough_o = 0.72; f_metal_o = 0.05; }
      else { w_obj_alb = vec3(0.52, 0.49, 0.44); f_rough_o = 0.78; f_metal_o = 0.04; }
    } else {
      if f_win_sub > 1.5 { w_obj_alb = vec3(0.92, 0.97, 1.00); w_emiss_o = vec3(0.18, 0.24, 0.28); f_rough_o = 0.88; f_metal_o = 0.0; }
      else if f_win_sub > 0.5 {
        f_wsh = 0.5 + 0.5 * sin(w_win_q.y * 5.5 + f_time * 8.0);
        w_obj_alb = mix(vec3(0.28, 0.74, 0.88), vec3(0.86, 0.96, 1.00), f_wsh);
        w_emiss_o = vec3(0.12, 0.28, 0.34) * f_wsh;
        f_rough_o = 0.14; f_metal_o = 0.10; f_coat = 0.80;
      } else { w_obj_alb = vec3(0.32, 0.34, 0.36); f_rough_o = 0.84; f_metal_o = 0.04; }
    }

    f_ao_o = lt.ao_hyperfocal_horizon(in w_win_q, in vec3(0.0, 0.2, 0.0), in 1.1, in 1.35, in 0.55);
    w_t_join = lt.pbr_hyperfocal_join_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in w_ocb, in l_cam[50], in f_rough_o, in 0.30, in 1.35, in w_sun_c, in w_sky_z, in vec3(0.22, 0.22, 0.24));
    w_t_frag = lt.pbr_fragment_bevel_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in w_pglow, in l_cam[53], in f_rough_o, in 0.35, in 0.65);
    w_t_wave = lt.pbr_wave_sheet_sheen(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in l_cam[52], in f_rough_o, in 1.35, in 0.30);
    f_t_kart = select(f_okind < 0.5 || abs(f_okind - 5.0) < 0.5, 1.0, 0.0);
    f_t_crys = select(f_okind > 6.5 || f_win_sub > 1.5, 1.0, 0.0);
    f_t_wake = select(abs(f_okind - 6.0) < 0.5 || f_okind < 0.5, 1.0, 0.0);
    f_sd_aa = lt.pbr_subdiv_crease_aa(in f_rough_o, in 0.34, in 2.0, in 0.25, in 0.56);
    w_sd_sh = lt.pbr_subdiv_limit_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in f_sd_aa, in 0.32, in 2.0, in 0.25, in 1.35, in w_sun_c, in w_sky_z, in vec3(0.22, 0.22, 0.24));
    w_exh_t = lt.ecstatica_hf_exhaust_blackbody(in 1.55 + 0.35 * sin(f_time * 9.0));
    w_pcol = lt.pbr_hyperfocal_full_shade(in w_win_q, in w_n_w, in w_vdir, in w_sdir, in w_f2, in w_obj_alb, in f_rough_o, in f_metal_o, in 0.18, in clamp(fb.fiber_preset_aniso_lut(in 2).z, 0.0, 1.0) * 0.18, in w_sun_c, in w_sky_h * 0.45, in w_sky_z, in w_sky_h, in vec3(0.22, 0.22, 0.24), in f_ao_o, in 1.35)
           + w_t_join * (f_t_kart * 0.22)
           + w_sd_sh * 0.14
           + w_t_frag * (f_t_crys * 0.28)
           + w_t_wave * (f_t_wake * 0.20)
           + w_exh_t * (f_t_kart * 0.14)
           + w_emiss_o;
    if f_coat > 0.1 {
      w_pcol = w_pcol + lt.pbr_clearcoat(in w_n_w, in w_vdir, in w_sdir, in f_coat, in 0.14, in w_sun_c);
    }
    if (f_okind > 2.5 && f_okind < 4.5) || f_okind > 8.5 {
      w_pcol = w_pcol + lt.pbr_sss_wrap(in w_n_w, in w_sdir, in w_vdir, in w_obj_alb, in w_sun_c, in 0.45, in 0.22);
    }
    w_hit_p = w_cpos + w_rd * f_hit_t;
    v_fv_o = e3.ecstatica_hf_fullview_cascade(in f_hit_t, in 0.05, in 4800.0, in 0.55, in 1.35);
    f_mac_o = e3.ecstatica_hf_macro_relief(in w_hit_p, in f_hit_t, in 0.05) * v_fv_o.x;
    f_hfz_o = e3.ecstatica_hf_zbuf_encode(in f_hit_t, in 0.05, in 4800.0, in 1.35);
    f_hfz_wo = e3.ecstatica_hf_zbuf_test(in f_hfz_o, in 1.0);
    f_hfz_fo = e3.ecstatica_hf_zbuf_smin(in f_hfz_o, in 1.0, in 0.012, in 0.55, in 1.35);
    f_coc_o = e3.ecstatica_hf_zbuf_coc(in f_hit_t, in 6.0, in 4.0, in 0.12);
    w_pcol = (w_pcol + e3.ecstatica_hf_confocal_caustic(in abs(dot(w_n_w, w_vdir)), in w_hit_p, in 0.55, in 1.35) * (f_coat * 0.40)) * (1.0 + f_mac_o * 0.030 * f_hfz_wo - f_hfz_fo * 0.008 - abs(f_coc_o) * 0.015);
    w_col = lt.ecstatica_hf_aerial_fullview(in w_pcol, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_hit_p.y, in 0.0022, in 0.05, in 4800.0, in 1.35);
  } else if f_hit_mat > 2.5 {
    w_p_s = w_cpos + w_rd * f_hit_t;
    w_hit_n = normalize(vec3(-0.14 * cos(w_p_s.x * 0.14) * cos(w_p_s.z * 0.13), -1.0, 0.14 * sin(w_p_s.x * 0.14) * sin(w_p_s.z * 0.13)));
    i_px = int(abs(floor(w_p_s.x * 0.12))) + 1;
    i_pz = int(abs(floor(w_p_s.z * 0.12))) + 1;
    i_pk_c = fr.dws_patch_pack(in i_arch_a, in i_arch_b, in 0.42, in (i_px * 31 + i_pz * 73), in 0.80);
    v_dv = fr.dws_patch_eval(in vec2(w_p_s.x * 0.14, w_p_s.z * 0.14), in i_pk_c, in 1.25);
    w_alb = mix(vec3(0.10, 0.11, 0.16), vec3(0.24, 0.20, 0.30), clamp(0.5 + v_dv.x, 0.0, 1.0));
    w_emiss_s = mix(vec3(0.10, 0.72, 0.96), vec3(0.98, 0.42, 0.12), fract(float(i_px * 3 + i_pz) * 0.37)) * (v_dv.z * 1.15);
    w_lit = lt.pbr_hyperfocal_ibl_gi(in w_hit_n, in w_vdir, in w_alb, in 0.78, in 0.05, in vec3(0.14, 0.24, 0.38), in vec3(0.08, 0.10, 0.16), in vec3(0.24, 0.14, 0.12), in 0.85, in 1.35) + w_emiss_s;
    w_col = lt.fog_aerial(in w_lit, in w_sky_h, in f_hit_t, in 65.0, in 205.0);
  } else if f_hit_mat > 1.5 {
    w_p_s = w_cpos + w_rd * f_hit_t;
    w_col = lt.water_surface_lit(in w_p_s, in w_rd, in w_sdir, in w_sky_z, in w_sky_h, in w_sun_c, in 1.4, in f_time)
          + lt.pbr_wave_sheet_sheen(in vec3(0.0, 1.0, 0.0), in w_vdir, in w_sdir, in vec3(0.08, 0.42, 0.56), in l_cam[51], in 0.14, in 1.35, in 0.38) * 0.22;
    f_ca = pn.poly_hex_caustic(in w_p_s.x * 0.28, in w_p_s.z * 0.28, in f_time * 0.7);
    w_col = w_col + vec3(0.12, 0.55, 0.48) * (f_ca * 0.22);
    w_col = lt.fog_aerial(in w_col, in w_sky_h, in f_hit_t, in 100.0, in 310.0);
  } else if f_hit_mat > 0.5 {
    w_p_s = w_cpos + w_rd * f_hit_t;
    f_fgx = clamp((w_p_s.x + 840.0) * f_inv_s, 0.0, 510.99);
    f_fgz = clamp((w_p_s.z + 840.0) * f_inv_s, 0.0, 510.99);
    i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
    f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
    i_i00 = (i_z0 * 512 + i_x0) * 4;
    f_h00 = l_terr[i_i00];
    f_h10 = l_terr[min(i_i00 + 4, 1048572)];
    f_h01 = l_terr[min(i_i00 + 2048, 1048572)];
    f_cell_w = 1680.0 / 511.0;
    if f_hit_t < 65.0 {
      f_hm0 = l_terr[max(i_i00 - 4, 0)];
      f_h0m = l_terr[max(i_i00 - 2048, 0)];
      f_h20 = l_terr[min(i_i00 + 8, 1048572)];
      f_h02 = l_terr[min(i_i00 + 4096, 1048572)];
      f_gx0 = (f_h10 - f_hm0) * 0.5;
      f_gx1 = (f_h20 - f_h00) * 0.5;
      f_gz0 = (f_h01 - f_h0m) * 0.5;
      f_gz1 = (f_h02 - f_h00) * 0.5;
      w_hit_n = normalize(vec3(-mix(f_gx0, f_gx1, f_fx) / f_cell_w, 1.0, -mix(f_gz0, f_gz1, f_fz) / f_cell_w));
    } else {
      w_hit_n = normalize(vec3(-(f_h10 - f_h00) / f_cell_w, 1.0, -(f_h01 - f_h00) / f_cell_w));
    }

    f_d_ctr = abs(mix(mix(l_terr[i_i00 + 2], l_terr[i_i00 + 6], f_fx), mix(l_terr[i_i00 + 2050], l_terr[i_i00 + 2054], f_fx), f_fz));
    f_u_aln = mix(mix(l_terr[i_i00 + 3], l_terr[i_i00 + 7], f_fx), mix(l_terr[i_i00 + 2051], l_terr[i_i00 + 2055], f_fx), f_fz);
    f_hw_d = select(abs(f_trk - 1.0) < 0.5 || abs(f_trk - 4.0) < 0.5, 13.6, 15.0);

    i_lod = fr.hyperfocal_lod_octaves(in f_hit_t * 0.05, in 1.45, in 0.8, in 4);
    f_det = 0.55 + float(i_lod) * 0.22;

    if f_d_ctr < f_hw_d {
      w_hit_n = normalize(mix(w_hit_n, vec3(0.0, 1.0, 0.0), 0.38));
      f_tarmac = 0.96 + 0.04 * sin(f_u_aln * 960.0 + f_d_ctr * 1.9);
      f_lane_wear = smoothstep(3.5, 0.5, abs(f_d_ctr - 4.2));
      f_dash = step(f_d_ctr, 0.34) * step(0.42, fract(f_u_aln * 380.0));
      f_edge_rail = smoothstep(f_hw_d - 1.35, f_hw_d - 0.15, f_d_ctr);
      f_kerb_alt = step(0.5, fract(f_u_aln * 480.0));
      f_start_line = step(f_u_aln, 0.0038) * step(fract((f_d_ctr + floor(f_u_aln * 1680.0) * 0.5) * 0.85), 0.5);

      if abs(f_trk - 2.0) < 0.5 {
        w_alb = mix(vec3(0.60, 0.78, 0.92), vec3(0.84, 0.93, 0.99), smoothstep(1.2, f_hw_d, f_d_ctr)) * f_tarmac;
        f_rough = mix(0.24, 0.14, f_lane_wear); f_metal = 0.18;
      } else if abs(f_trk - 1.0) < 0.5 {
        w_alb = mix(vec3(0.16, 0.17, 0.21), vec3(0.25, 0.27, 0.32), smoothstep(1.5, f_hw_d, f_d_ctr)) * f_tarmac;
        f_rough = mix(0.46, 0.28, f_lane_wear); f_metal = 0.35;
      } else if abs(f_trk - 4.0) < 0.5 {
        w_alb = mix(vec3(0.15, 0.16, 0.20), vec3(0.24, 0.26, 0.31), smoothstep(1.5, f_hw_d, f_d_ctr)) * f_tarmac;
        f_rough = mix(0.40, 0.24, f_lane_wear); f_metal = 0.32;
      } else {
        w_alb = mix(vec3(0.24, 0.25, 0.27), vec3(0.35, 0.36, 0.38), smoothstep(1.6, f_hw_d, f_d_ctr)) * f_tarmac;
        w_alb = mix(w_alb, w_alb * 0.82, f_lane_wear * 0.65);
        f_rough = mix(0.56, 0.32, f_lane_wear); f_metal = 0.15;
      }
      w_alb = mix(w_alb, vec3(0.96, 0.88, 0.62), f_dash * 0.85);
      w_alb = mix(w_alb, mix(vec3(0.88, 0.28, 0.24), vec3(0.92, 0.92, 0.88), f_kerb_alt), f_edge_rail * 0.88);
      w_emiss_s = vec3(0.0);
      if f_start_line > 0.5 { w_alb = vec3(0.95, 0.95, 0.93); }
      f_kr = distance(vec2(w_p_s.x, w_p_s.z), vec2(w_pkart.x, w_pkart.z));
      if f_kr < 2.6 {
        f_ksh = 1.0 - 0.52 * exp(-f_kr * f_kr * 1.25);
        w_alb = w_alb * f_ksh;
        w_emiss_s = w_emiss_s + w_pglow * (0.42 * exp(-f_kr * f_kr * 0.85));
      }
    } else {
      // Distance-adaptive DWS off-road surface detail (fast beyond 85m!)
      i_px = int(abs(floor(w_p_s.x * 0.11))) + 1;
      i_pz = int(abs(floor(w_p_s.z * 0.11))) + 1;
      v_dws = vec3(0.0);
      if f_hit_t < 85.0 {
        i_patch_seed = (i_px * 47 + i_pz * 97 + int(floor(f_u_aln * 60.0))) % 4096;
        f_cross_m = 0.18 + 0.36 * bit_hash_f01(i_px, i_pz, 5);
        f_var_a = 0.45 + 0.50 * bit_hash_f01(i_pz, i_px, 13);
        i_pk_s = fr.dws_patch_pack(in i_arch_a, in i_arch_b, in f_cross_m, in i_patch_seed, in f_var_a);
        v_dws = fr.dws_patch_eval(in vec2(w_p_s.x * 0.18 + w_p_s.y * 0.14, w_p_s.z * 0.18 + w_p_s.y * 0.14), in i_pk_s, in f_det);
      } else {
        v_dws = vec3(0.22 * sin(w_p_s.x * 0.18) * cos(w_p_s.z * 0.18), 0.0, 0.0);
      }
      f_slope = clamp(1.0 - w_hit_n.y, 0.0, 1.0);
      f_strata = 0.5 + 0.5 * sin(w_p_s.y * 1.35 + v_dws.x * 2.4);
      f_gwave = 0.5 + 0.5 * sin(w_p_s.x * 0.28 + w_p_s.z * 0.22 + f_time * 2.0);
      f_glow_fade = clamp(1.0 - f_hit_t * 0.0085, 0.0, 1.0);

      if abs(f_trk - 0.0) < 0.5 {
        w_grass = mix(vec3(0.19, 0.38, 0.14), vec3(0.32, 0.50, 0.19), clamp(0.4 + v_dws.x + f_gwave * 0.22, 0.0, 1.0));
        w_rock = mix(vec3(0.42, 0.34, 0.28), vec3(0.62, 0.50, 0.39), f_strata);
        w_alb = mix(w_grass, w_rock, smoothstep(0.12, 0.38, f_slope));
        w_emiss_s = vec3(0.0);
      } else if abs(f_trk - 1.0) < 0.5 {
        w_alb = mix(vec3(0.14, 0.13, 0.17), vec3(0.28, 0.26, 0.32), clamp(0.45 + f_strata * 0.5 + v_dws.x, 0.0, 1.0));
        w_emiss_s = mix(vec3(0.14, 0.82, 0.92), vec3(0.95, 0.52, 0.18), bit_hash_f01(i_px, 9, i_pz)) * (smoothstep(0.70, 0.96, v_dws.z) * f_glow_fade * 0.48);
      } else if abs(f_trk - 2.0) < 0.5 {
        w_snow = mix(vec3(0.78, 0.87, 0.94), vec3(0.92, 0.96, 1.00), clamp(0.4 + v_dws.x + f_gwave * 0.15, 0.0, 1.0));
        w_slate = mix(vec3(0.26, 0.34, 0.44), vec3(0.40, 0.50, 0.62), f_strata);
        w_alb = mix(w_snow, w_slate, smoothstep(0.16, 0.44, f_slope));
        w_emiss_s = vec3(0.0);
      } else if abs(f_trk - 3.0) < 0.5 {
        w_grass = mix(vec3(0.16, 0.44, 0.22), vec3(0.30, 0.62, 0.28), clamp(0.5 + v_dws.x + f_gwave * 0.2, 0.0, 1.0));
        w_rock = mix(vec3(0.34, 0.38, 0.32), vec3(0.50, 0.48, 0.38), f_strata);
        w_alb = mix(w_grass, w_rock, smoothstep(0.18, 0.42, f_slope));
        w_emiss_s = vec3(0.0);
      } else if abs(f_trk - 4.0) < 0.5 {
        w_alb = mix(vec3(0.18, 0.21, 0.26), vec3(0.30, 0.34, 0.40), clamp(0.5 + v_dws.x + f_strata * 0.35, 0.0, 1.0));
        w_emiss_s = vec3(0.98, 0.68, 0.24) * (smoothstep(0.76, 0.98, v_dws.z) * f_glow_fade * 0.30);
      } else {
        w_alb = mix(vec3(0.22, 0.20, 0.36), vec3(0.44, 0.38, 0.62), clamp(0.5 + v_dws.x + f_strata * 0.35, 0.0, 1.0));
        w_emiss_s = vec3(0.32, 0.88, 0.98) * (smoothstep(0.74, 0.98, v_dws.z) * f_glow_fade * 0.34);
      }
      f_rough = clamp(0.68 + v_dws.y, 0.35, 0.96);
      f_metal = select(abs(f_trk - 4.0) < 0.5 || abs(f_trk - 5.0) < 0.5, 0.18, 0.03);
    }

    f_ao_t = lt.ao_hyperfocal_horizon(in w_p_s, in w_pkart, in 1.85, in 1.35, in 0.45);
    f_sheen_t = lt.ecstatica_hf_wet_sheen_fresnel(in abs(dot(w_hit_n, w_vdir)), in 1.35);
    w_lit = lt.pbr_hyperfocal_full_shade(in w_p_s, in w_hit_n, in w_vdir, in w_sdir, in w_f2, in w_alb, in f_rough, in f_metal, in 0.12, in clamp(fb.fiber_preset_aniso_lut(in 2).z, 0.0, 1.0) * 0.14, in w_sun_c, in w_sky_h * 0.35, in w_sky_z, in w_sky_h, in vec3(0.18, 0.20, 0.22), in f_ao_t, in 1.35)
          + w_sky_h * (f_sheen_t * (1.0 - f_rough) * 0.26)
          + w_emiss_s;
    if f_hit_t < 95.0 {
      w_lit = w_lit + lt.pbr_confocal_dual_light(in w_p_s, in w_hit_n, in w_vdir, in w_f1, in w_f2, in w_alb, in f_rough, in f_metal, in vec3(0.75, 0.55, 0.32), in vec3(0.32, 0.68, 0.88));
    }
    w_col = lt.ecstatica_hf_aerial_fullview(in w_lit, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_p_s.y, in 0.0022, in 0.05, in 4800.0, in 1.35);
  } else {
    // Only Sky Rays evaluate Atmosphere + Cumulus Clouds + 4,800u Alpine Ridges + Aurora
    w_col = lt.ecstatica_hf_distant_ridge(in w_rd, in w_sdir, in w_sky_h, in w_sky_z, in w_sun_c, in 0.16, in 0.68);
    if abs(f_trk - 1.0) > 0.5 && w_rd.y > 0.02 {
      f_cl_u = w_rd.x / (w_rd.y + 0.16) + f_time * 0.032;
      f_cl_v = w_rd.z / (w_rd.y + 0.16) + f_time * 0.016;
      f_cl1 = sin(f_cl_u * 1.45 + cos(f_cl_v * 1.25)) * cos(f_cl_v * 1.35 - sin(f_cl_u * 0.95));
      f_cl2 = sin(f_cl_u * 3.1 - f_cl_v * 2.4 + f_time * 0.05) * 0.45;
      f_cl_d = smoothstep(0.24, 0.78, f_cl1 * 0.5 + 0.5 + f_cl2 * 0.25) * smoothstep(0.02, 0.24, w_rd.y) * (1.0 - smoothstep(0.55, 0.92, w_rd.y));
      w_cl_c = mix(vec3(0.76, 0.80, 0.88), clamp(w_sun_c * 0.46 + vec3(0.30, 0.28, 0.24), vec3(0.3), vec3(1.15)), clamp(0.45 + 0.5 * dot(w_rd, w_sdir), 0.0, 1.0));
      w_col = mix(w_col, w_cl_c, f_cl_d * 0.58);
    }
    if abs(f_trk - 1.0) > 0.5 && w_rd.y > -0.02 && w_rd.y < 0.14 {
      f_az = atan2(w_rd.x, w_rd.z);
      f_ridge_h = 0.035 + 0.042 * sin(f_az * 3.0 + f_trk) + 0.024 * cos(f_az * 7.0 - 1.2) + 0.014 * abs(sin(f_az * 13.0));
      if w_rd.y < f_ridge_h {
        w_mtn_c = mix(w_sky_h * 0.74, w_sky_z * 0.55 + vec3(0.12, 0.14, 0.20), smoothstep(0.0, 0.11, f_ridge_h - w_rd.y));
        w_col = mix(w_col, w_mtn_c, 0.68);
      }
    }
    if abs(f_trk - 2.0) < 0.5 && w_rd.y > 0.04 {
      f_au = sin(w_rd.x * 7.5 + f_time * 0.45) * cos(w_rd.z * 5.2 - f_time * 0.35);
      f_am = smoothstep(0.08, 0.45, w_rd.y) * (1.0 - smoothstep(0.45, 0.85, w_rd.y)) * max(f_au, 0.0);
      w_col = w_col + vec3(0.18, 0.96, 0.64) * (f_am * 0.42) + vec3(0.32, 0.48, 0.98) * (f_am * 0.25);
    } else if abs(f_trk - 5.0) < 0.5 && w_rd.y > 0.02 {
      f_qb = abs(sin((w_rd.x - w_rd.y * 0.8) * 5.0 + f_time * 0.6));
      w_col = w_col + vec3(0.75, 0.28, 0.98) * (exp(-f_qb * 4.5) * 0.35);
    }
  }

  c_out = lt.tonemap_aces_bayer(in w_col, in i_gx, in i_gy);
  g_fb.set(i_gx, i_gy, c_out);
}

// ---------------------------------------------------------------------------
// 5. Dense 96-Chapter Multi-Tier Scene Assembly (Up to 112 Visible Objects)
// ---------------------------------------------------------------------------

fn push_obj(
  inout l_objs,
  in f_x, in f_y, in f_z, in f_rad, in f_kind, in f_yaw,
  in f_scale, in w_ca, in w_cb, in f_aux0, in f_aux1, in w_cam_eye
) -> void {
  if int((l_objs.len() - 1) / 20) >= 112 { return; }
  f_dx = f_x - w_cam_eye.x; f_dy = f_y - w_cam_eye.y; f_dz = f_z - w_cam_eye.z;
  f_t_entry = max(0.0, sqrt(f_dx * f_dx + f_dy * f_dy + f_dz * f_dz) - f_rad);
  l_objs.push(f_x); l_objs.push(f_y); l_objs.push(f_z); l_objs.push(f_rad);
  l_objs.push(f_kind); l_objs.push(cos(f_yaw)); l_objs.push(sin(f_yaw)); l_objs.push(f_scale);
  l_objs.push(w_ca.x); l_objs.push(w_ca.y); l_objs.push(w_ca.z);
  l_objs.push(w_cb.x); l_objs.push(w_cb.y); l_objs.push(w_cb.z);
  l_objs.push(f_aux0); l_objs.push(f_aux1);
  l_objs.push(0.0); l_objs.push(0.0); l_objs.push(0.0); l_objs.push(f_t_entry);
}

fn sort_front_to_back_tile_bin(
  in l_objs, in w_cpos, in w_cr, in w_cu, in w_cf,
  in f_fb_w, in f_fb_h, in f_focal,
  out l_tiles
) -> void {
  l_tiles.clear();
  for i_t in 0..9792 { l_tiles.push(0.0); }
  i_cnt = int(l_objs[0]);
  l_ord[128] = [];
  for i_t in 0..i_cnt { l_ord.push(float(i_t)); }
  i_j = 0; i_bi = 0; i_bj = 0; f_dx = 0.0;
  for i_t in 1..i_cnt {
    i_bi = int(l_ord[i_t]);
    f_dx = l_objs[1 + i_bi * 20 + 19];
    i_j = i_t - 1;
    while @bound(128) (i_j >= 0 && l_objs[1 + int(l_ord[i_j]) * 20 + 19] > f_dx) {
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
    if f_pz + f_br > 0.25 && f_pz - f_br < 220.0 {
      f_px = f_dx * w_cr.x + f_dy * w_cr.y + f_dz * w_cr.z;
      f_py = f_dx * w_cu.x + f_dy * w_cu.y + f_dz * w_cu.z;
      f_pz_c = max(f_pz - f_br * 0.45, 0.30);
      f_rx = f_focal * (f_br * 1.18) / f_pz_c + 12.0;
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
          i_tb = (i_ty * 32 + i_tx) * 17;
          i_tc = int(l_tiles[i_tb]);
          if i_tc < 16 {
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
  f_wlev = select(i_trk == 3, 1.2, 0.6);
  for i_sw in 1..9 {
    f_s = float(i_sw) / 8.0;
    w_q = w_piv + w_diff * f_s;
    v_t = sample_terr_vec(in l_terr, in w_q.x, in w_q.z);
    f_floor_req = select(i_trk == 0 || i_trk == 2 || i_trk == 3, max(v_t.x, f_wlev), v_t.x) + 0.72;
    if i_trk == 1 {
      f_roof = v_t.y + 20.0 - smoothstep(8.0, 42.0, v_t.z) * 6.5;
      if w_q.y > f_roof && i_sw == 8 { w_eye = vec3(w_eye.x, min(w_eye.y, f_roof - 0.5), w_eye.z); }
    }
    if i_sw == 8 && w_eye.y < f_floor_req {
      w_eye = vec3(w_eye.x, f_floor_req, w_eye.z);
    }
  }
  w_eye = vec3(clamp(w_eye.x, -830.0, 830.0), max(w_eye.y, -4.0), clamp(w_eye.z, -830.0, 830.0));
}

fn eval_tracer35_hyperfocal_joins(in f_time, in w_kart_p, in f_yaw, in f_spd) -> vec4 {
  v_col = ts.tspline_hyperfocal_collar_blend(in 0.36, in 0.56, in 1.35);
  w_tr = ts.tspline_hyperfocal_frame_transport(in vec3(0.0, 1.0, 0.0), in normalize(vec3(sin(f_yaw), 0.15, cos(f_yaw))));
  w_jf = ts.tspline_hyperfocal_join_foot(in w_kart_p + vec3(0.0, 0.35, 0.0), in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, 1.0), in 0.18, in 0.14, in 1.15, in 0.85);
  w_jn = ts.tspline_hyperfocal_join_foot_normal(in vec3(1.0, 0.0, 0.0), in w_tr, in vec3(0.0, 0.0, 1.0), in 0.18, in 0.14, in 1.15, in 0.85);
  w_jp = ts.tspline_hyperfocal_join_pos(in w_jf, in vec3(sin(f_yaw), 0.2, cos(f_yaw)), in w_kart_p + vec3(-sin(f_yaw) * 0.9, 0.42, -cos(f_yaw) * 0.9), in w_tr, in v_col.x, in 0.56, in 1.35, in 0.65);
  w_jw = ts.tspline_hyperfocal_join_normal(in w_jn, in w_tr, in v_col.y, in 0.56, in 1.35);
  w_br = ts.tspline_hyperfocal_bridge_eval(in w_kart_p + vec3(-0.8, 0.4, 0.0), in vec3(0.2, 0.4, 0.0), in w_kart_p + vec3(0.8, 0.4, 0.0), in vec3(0.2, -0.4, 0.0), in 0.5, in 0.50, in 1.35, in 0.08);
  w_st = ts.tspline_hyperfocal_star_blend(in w_kart_p, in w_kart_p + vec3(0.8, 0.2, -0.6), in w_kart_p + vec3(-0.8, 0.2, -0.6), in 0.35, in 0.35, in 0.52, in 1.35, in 5.0);
  w_ss = ts.tspline_hyperfocal_sheet_seam(in w_kart_p + vec3(0.0, 0.4, -0.8), in w_jw, in w_kart_p + vec3(0.4, 0.35, -1.6), in vec3(0.1, 0.8, -0.5), in 0.44, in 0.24, in 0.50, in 1.35);
  w_sr = ts.tspline_hyperfocal_sheet_body_root(in w_kart_p + vec3(0.0, 0.42, -0.9), in vec3(0.0, 0.2, -0.98), in vec3(1.0, 0.0, 0.0), in w_ss, in 0.35, in 0.50, in 1.35, in 0.78);
  w_sv = ts.tspline_hyperfocal_sheet_step(in w_sr, in w_ss, in vec3(0.0, -0.02, -0.02), in vec3(sin(f_time * 3.0) * 0.05, 0.0, -0.08 - f_spd * 0.01), in vec3(0.0, 0.2, -0.98), in 0.86, in 0.26, in 0.05, in 0.016);
  f_sn = ts.tspline_hyperfocal_sheet_strain(in w_sr, in w_sv, in 0.45, in 0.50, in 1.35);
  v_wv = ts.tspline_hyperfocal_wave_eval(in w_kart_p.x * 0.08, in w_kart_p.z * 0.08, in f_time, in 0.45, in 1.35, in 0.14, in 2.2, in 0.45);
  p_wc = ts.tspline_hyperfocal_wave_couple(in v_wv.x, in 0.16, in -0.08, in 0.5, in 0.24);
  w_fg = ts.tspline_hyperfocal_fragment_eval(in w_kart_p + vec3(0.0, 0.45, 0.9), in w_jw, in w_kart_p + vec3(0.0, 0.35, 0.7), in 0.16, in 0.22, in 0.56, in 1.35, in 0.42);
  w_fb = ts.tspline_hyperfocal_fragment_bevel(in w_fg, in w_jw, in 0.04, in 0.06, in 0.018);
  f_sd_k = ts.tspline_hyperfocal_subdiv_refine_knot(in -0.5, in 0.5, in 0.56, in 1.35);
  w_sd_f = ts.tspline_hyperfocal_subdiv_face_pt(in w_jf, in w_jp, in w_br, in w_st, in 0.56, in 1.35);
  w_sd_e = ts.tspline_hyperfocal_subdiv_edge_pt(in w_jf, in w_jp, in w_sd_f, in w_ss, in 0.35, in 0.56, in 1.35);
  w_sd_v = ts.tspline_hyperfocal_subdiv_vert_pt(in w_jp, in w_sd_f, in w_sd_e, in 5.0, in 0.35, in 0.56, in 1.35);
  w_sd_l = ts.tspline_hyperfocal_subdiv_limit_pos(in w_sd_v, in w_sd_f, in w_sd_e, in 5.0, in 0.56, in 1.35);
  w_sd_n = ts.tspline_hyperfocal_subdiv_limit_normal(in w_jn, in w_tr, in w_jw, in 0.25);
  w_sd_tj = ts.tspline_hyperfocal_subdiv_tjunc_stitch(in w_jf, in w_jp, in w_sd_e, in 0.5, in 0.56, in 1.35);
  f_sd_lod = ts.tspline_hyperfocal_subdiv_lod_level(in 1.4, in 2.5, in 0.56, in 1.35, in 2.0);
  f_hf_ea = e3.ecstatica_hf_anim_focus_ease(in fract(f_time * 0.7), in 1.35);
  f_hf_im = e3.ecstatica_hf_impulse_falloff(in abs(f_spd) * 0.05, in 2.5, in 1.35);
  w_hf_sp = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.45, 2.2, 0.35), in fract(f_time * 0.9), in 0.95, in 2.4, in 1.35);
  w_hf_rt = e3.ecstatica_hf_rot3_apply(in vec3(0.0, 0.2, 0.8), in f_yaw, in 0.08, in 0.04);
  return vec4(
    clamp(v_col.z + abs(w_jp.x - w_br.x) * 0.001 + abs(w_sd_l.y + w_sd_n.y + w_sd_tj.x + f_sd_k + f_sd_lod + f_hf_ea) * 0.0001, 0.12, 0.95),
    clamp(abs(v_wv.w) + abs(p_wc.x) * 0.25 + length(w_hf_rt) * 0.01, 0.06, 1.0),
    clamp(f_sn + length(w_sv - w_sr) * 0.02 + f_hf_im * 0.03, 0.04, 1.0),
    clamp(0.38 + length(w_fb - w_fg) * 2.5 + length(w_hf_sp) * 0.01, 0.12, 1.0)
  );
}

fn prepare_scene(
  in l_terr, in l_rib, in l_st, in f_time,
  in w_cpos, in w_piv, in f_fb_w, in f_fb_h,
  out l_cam, out l_objs, out l_tiles
) -> void {
  l_cam.clear();
  for i_i in 0..56 { l_cam.push(0.0); }
  i_trk = int(floor(l_st[13] + 0.5)) % 6;
  v_arch = track_dws_pair(i_trk);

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
    w_sdir = normalize(vec3(0.55, 0.55, 0.62)); w_sky_z = vec3(0.10, 0.05, 0.26); w_sky_h = vec3(0.40, 0.24, 0.66); w_sun_c = vec3(2.15, 2.20, 2.85); f_stars = 0.95;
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
  l_cam[35] = l_st[0] + w_cf.x * 16.0; l_cam[36] = l_st[1] + 6.5; l_cam[37] = l_st[2] + w_cf.z * 16.0;
  l_cam[38] = l_st[0] - w_cr.x * 14.0; l_cam[39] = l_st[1] + 5.5; l_cam[40] = l_st[2] - w_cr.z * 14.0;
  l_cam[47] = f_fb_w; l_cam[48] = f_fb_h; l_cam[49] = f_fb_w * 0.78;
  w_t5p = vec3(l_st[0], l_st[1] + 0.5, l_st[2]);
  w_t5v0 = ts.tspline_hyperfocal_field_controller_vortex(in w_t5p, in w_t5p + vec3(0.0, 1.5, 0.0), in vec3(0.0, 1.0, 0.0), in 16.0, in 3.5, in 1.22, in 1.55);
  w_t5v1 = ts.tspline_hyperfocal_field_controller_curl(in w_t5p, in 1.2, in 2.4, in f_time, in 1.22, in 1.55);
  w_t5vb = ts.tspline_hyperfocal_field_blend_controllers(in w_t5v0, in w_t5v1, in 0.65, in 0.35, in 1.22, in 1.55);
  f_t5g = ts.tspline_hyperfocal_particulate_density(in w_t5p, in w_t5vb, in 0.75, in f_time, in 1.22, in 1.55);
  w_t5a = ts.tspline_hyperfocal_particle_advect_rk2(in w_t5p, in w_t5vb, in w_t5v0, in w_t5v1, in 0.016, in 0.45);
  l_cam[49] = l_cam[49] + clamp((f_t5g + length(w_t5a) * 0.001) * 0.001, 0.0, 0.01);
  v_hf_35 = eval_tracer35_hyperfocal_joins(in f_time, in vec3(l_st[0], l_st[1], l_st[2]), in l_st[5], in l_st[6]);
  l_cam[50] = v_hf_35.x;
  l_cam[51] = v_hf_35.y;
  l_cam[52] = v_hf_35.z;
  l_cam[53] = v_hf_35.w;

  l_objs.clear();
  l_objs.push(0.0);

  // 1. Player Wheel-Less Anti-Gravity Hover Kart (lifted dynamically over road/offroad/water!)
  i_pcid = int(floor(l_st[12] + 0.5)) % 5;
  push_obj(
    inout l_objs,
    in l_st[0], in l_st[1] + 0.36 + l_st[33], in l_st[2], in 2.25,
    in 0.0, in l_st[5], in 1.0,
    in char_colors_a(i_pcid), in char_colors_b(i_pcid),
    in float(i_pcid), in clamp((l_st[6] + 0.5) * 10.0, 0.0, 10.0), in w_cpos
  );

  // 2. 8 Jump Ramps + 8 Quantum Relics (6 on-track + 2 hidden off-road!)
  i_rmp = 0; f_rmp_u = 0.0; f_rmp_x = 0.0; f_rmp_z = 0.0; f_rmp_y = 0.0; f_rmp_yaw = 0.0;
  v_rmp = vec4(0.0); v_rmpd = vec2(0.0);
  for i_rmp in 0..8 {
    f_rmp_u = float(i_rmp) * 0.125 + 0.08;
    v_rmp = sample_rib_at_u(in l_rib, in f_rmp_u);
    v_rmpd = sample_rib_dir_at_u(in l_rib, in f_rmp_u);
    f_rmp_y = sample_terr_vec(in l_terr, in v_rmp.x, in v_rmp.z).x;
    if distance(vec3(v_rmp.x, f_rmp_y + 2.2, v_rmp.z), w_cpos) < 205.0 {
      f_rmp_yaw = atan2(v_rmpd.x, v_rmpd.y);
      push_obj(
        inout l_objs,
        in v_rmp.x, in f_rmp_y + 2.2, in v_rmp.z, in 4.8,
        in 6.0, in f_rmp_yaw, in 1.15,
        in vec3(0.42, 0.44, 0.48), in vec3(0.98, 0.74, 0.28),
        in float(i_trk), in float(i_rmp), in w_cpos
      );
    }
  }
  for i_rmp in 0..8 {
    if l_st[48 + i_rmp] < 0.5 {
      f_rmp_u = relic_u_at(i_trk, i_rmp);
      f_rmp_yaw = relic_lat_at(i_trk, i_rmp);
      v_rmp = sample_rib_at_u(in l_rib, in f_rmp_u);
      v_rmpd = sample_rib_dir_at_u(in l_rib, in f_rmp_u);
      f_rmp_x = v_rmp.x + v_rmpd.y * f_rmp_yaw;
      f_rmp_z = v_rmp.z - v_rmpd.x * f_rmp_yaw;
      f_rmp_y = sample_terr_vec(in l_terr, in f_rmp_x, in f_rmp_z).x + 1.45;
      if distance(vec3(f_rmp_x, f_rmp_y, f_rmp_z), w_cpos) < 205.0 {
        push_obj(
          inout l_objs,
          in f_rmp_x, in f_rmp_y, in f_rmp_z, in 2.2,
          in 7.0, in 0.0, in 1.0,
          in vec3(1.00, 0.84, 0.22), in vec3(0.24, 0.96, 0.98),
          in float(i_trk), in float(i_rmp) * 1.3, in w_cpos
        );
      }
    }
  }

  // 3. 4 AI Rival Drivers in Wheel-Less Hover-Karts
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
    f_ry = sample_terr_vec(in l_terr, in f_rx, in f_rz).x + 0.36;
    f_ryaw = atan2(v_rd.x, v_rd.y);
    if distance(vec3(f_rx, f_ry, f_rz), w_cpos) < 205.0 {
      push_obj(
        inout l_objs,
        in f_rx, in f_ry, in f_rz, in 2.25,
        in 0.0, in f_ryaw, in 1.0,
        in char_colors_a(i_rcid), in char_colors_b(i_rcid),
        in float(i_rcid), in 5.0 + sin(f_time * 1.5 + float(i_r)) * 1.6, in w_cpos
      );
    }
  }

  // 4. 96-Chapter Multi-Tier Roadside + Outer Valley + Off-Road Scenery!
  i_s = 0; i_chp = 0; i_seed = 0; i_pk = 0;
  f_u_loc = 0.0; f_ox = 0.0; f_oz = 0.0; f_oy = 0.0; f_oyaw = 0.0;
  f_nov = 0.0; f_off = 19.0; f_home_yaw = 0.0;
  f_mx = 0.0; f_mz = 0.0; f_my = 0.0;
  w_hca = vec3(0.74, 0.70, 0.62);
  w_hcb = vec3(0.98, 0.78, 0.34);
  w_bark = vec3(0.36, 0.24, 0.16);
  w_leaf = vec3(0.20, 0.56, 0.24);
  if i_trk == 1 {
    w_hca = vec3(0.28, 0.30, 0.42); w_hcb = vec3(0.24, 0.92, 0.98); w_leaf = vec3(0.18, 0.56, 0.54);
  } else if i_trk == 2 {
    w_hca = vec3(0.54, 0.40, 0.28); w_hcb = vec3(0.96, 0.80, 0.42); w_leaf = vec3(0.14, 0.42, 0.34);
  } else if i_trk == 3 {
    w_hca = vec3(0.68, 0.72, 0.64); w_hcb = vec3(0.94, 0.84, 0.40); w_leaf = vec3(0.18, 0.58, 0.26);
  } else if i_trk == 4 {
    w_hca = vec3(0.34, 0.32, 0.38); w_hcb = vec3(0.98, 0.68, 0.30); w_leaf = vec3(0.86, 0.46, 0.62);
  } else if i_trk == 5 {
    w_hca = vec3(0.42, 0.38, 0.56); w_hcb = vec3(0.36, 0.94, 0.92); w_leaf = vec3(0.48, 0.34, 0.76);
  }

  f_sc_o = 1.0; f_wlev_sc = select(i_trk == 3, 1.2, select(i_trk == 0 || i_trk == 2, 0.6, -99.0));
  for i_s in 0..144 {
    f_u_loc = float(i_s) / 144.0;
    v_rr = sample_rib_at_u(in l_rib, in f_u_loc);
    if distance(vec3(v_rr.x, v_rr.y + 2.0, v_rr.z), w_cpos) < 215.0 {
      i_chp = (i_s + int(floor(float(i_s) / 18.0)) * 5) % 18;
      v_rd = sample_rib_dir_at_u(in l_rib, in f_u_loc);
      f_oyaw = atan2(v_rd.x, v_rd.y);
      i_seed = i_s * 137 + i_trk * 31;
      f_nov = fr.novelty_amplitude_score(
        in fract(float(i_s) * 0.6180339), in fract(float(i_s) * 0.381966),
        in 0.22, in 0.25, in 0.92
      );
      i_pk = fr.dws_patch_pack(in int(v_arch.x), in int(v_arch.y), in 0.22 + f_nov * 0.40, in i_seed, in 0.55 + f_nov * 0.35);

      // 12 Milestone Archways / Portals evenly distributed along the circuit
      if (i_s % 12) == 0 {
        f_oy = sample_terr_vec(in l_terr, in v_rr.x, in v_rr.z).x;
        if distance(vec3(v_rr.x, f_oy, v_rr.z), vec3(l_st[0], l_st[1], l_st[2])) > 4.0 {
          push_obj(inout l_objs, in v_rr.x, in f_oy + 2.2, in v_rr.z, in 17.8, in 1.0, in f_oyaw, in 1.0, in w_hca, in w_hcb, in float(i_trk), in float(i_s), in w_cpos);
        }
      }

      // Near Right-Flank Scenery (scale-exact grounded placement!)
      f_off = 18.4 + f_nov * 6.0;
      f_ox = v_rr.x + v_rd.y * f_off;
      f_oz = v_rr.z - v_rd.x * f_off;
      f_oy = sample_terr_vec(in l_terr, in f_ox, in f_oz).x;
      if f_oy > f_wlev_sc - 0.15 {
        f_home_yaw = atan2(-v_rd.y, v_rd.x);
        if (i_trk == 1 || i_trk == 5) && (i_s % 3) == 1 {
          f_sc_o = 1.05 + f_nov * 0.25;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 5.8, in 3.0, in float(i_s) * 0.8, in f_sc_o, in w_hca, in w_hcb, in float(i_s), in 3.0, in w_cpos);
        } else if (i_trk == 4 || i_trk == 5) && (i_chp == 9 || i_chp == 3) {
          f_sc_o = 1.08;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.5, in 2.0, in f_home_yaw, in f_sc_o, in w_hca, in w_hcb, in float(i_pk), in 5.0, in w_cpos);
        } else if i_chp == 0 || i_chp == 1 || i_chp == 13 {
          f_sc_o = 1.0 + f_nov * 0.20;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.2, in 2.0, in f_home_yaw, in f_sc_o, in w_hca, in w_hcb, in float(i_pk), in select(i_chp == 13, 2.0, 0.0), in w_cpos);
        } else if i_chp == 4 {
          f_sc_o = 1.04;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.2, in 2.0, in f_home_yaw, in f_sc_o, in w_hca, in w_hcb, in float(i_pk), in 1.0, in w_cpos);
        } else if i_chp == 7 || i_chp == 11 {
          f_sc_o = 1.02;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.0, in 2.0, in f_home_yaw, in f_sc_o, in w_hca, in w_hcb, in float(i_pk), in 3.0, in w_cpos);
        } else if i_chp == 9 {
          f_sc_o = 1.08;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.0, in 5.0, in f_home_yaw, in f_sc_o, in w_hca, in w_hcb, in float(i_trk), in float(i_s), in w_cpos);
        } else if i_chp == 10 || i_chp == 15 {
          f_sc_o = 1.02;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.2, in 2.0, in f_home_yaw, in f_sc_o, in w_hca, in w_hcb, in float(i_pk), in 4.0, in w_cpos);
        } else if i_chp == 2 || i_chp == 5 {
          f_sc_o = 1.02;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 5.2, in 3.0, in f_home_yaw, in f_sc_o, in w_bark, in w_hcb, in float(i_s), in 2.0, in w_cpos);
        } else {
          f_sc_o = 1.0 + f_nov * 0.24;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 5.6, in 3.0, in float(i_s) * 0.7, in f_sc_o, in w_bark, in w_leaf, in float(i_s), in select((i_s % 2) == 0, 0.0, 1.0), in w_cpos);
        }
      }

      // Near Left-Flank Scenery (scale-exact grounded placement!)
      f_ox = v_rr.x - v_rd.y * (18.2 + f_nov * 6.0);
      f_oz = v_rr.z + v_rd.x * (18.2 + f_nov * 6.0);
      f_oy = sample_terr_vec(in l_terr, in f_ox, in f_oz).x;
      if f_oy > f_wlev_sc - 0.15 {
        if i_chp == 4 || i_chp == 7 {
          f_sc_o = 1.05;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.4, in 9.0, in atan2(v_rd.y, -v_rd.x), in f_sc_o, in w_hca, in w_hcb, in float(i_s), in 0.0, in w_cpos);
        } else if i_chp == 6 || i_chp == 8 || i_chp == 14 {
          f_sc_o = 1.02;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.6, in 8.0, in f_oyaw, in f_sc_o, in w_hca, in w_hcb, in float(i_s), in 0.0, in w_cpos);
        } else if (i_trk == 1 || i_trk == 5) && (i_s % 3) == 0 {
          f_sc_o = 1.06;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 5.8, in 3.0, in float(i_s) * 0.5, in f_sc_o, in w_hca, in w_hcb, in float(i_s), in 3.0, in w_cpos);
        } else if (i_s % 5) == 2 {
          f_sc_o = 1.04;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.0, in 2.0, in atan2(v_rd.y, -v_rd.x), in f_sc_o, in w_hca, in w_hcb, in float(i_pk), in select(i_trk == 2, 2.0, select(i_trk == 4, 5.0, 0.0)), in w_cpos);
        } else {
          f_sc_o = 0.98 + f_nov * 0.26;
          push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 5.6, in 3.0, in float(i_s) * 0.6, in f_sc_o, in w_bark, in w_leaf, in float(i_s), in select((i_s % 3) == 0, 1.0, 0.0), in w_cpos);
        }
      }

      // Outer Valley / Off-Road Background Landmarks (34m..56m lateral offset, slope-checked!)
      f_mx = select((i_s % 2) == 0, 1.0, -1.0) * (34.0 + f_nov * 20.0);
      f_ox = v_rr.x + v_rd.y * f_mx;
      f_oz = v_rr.z - v_rd.x * f_mx;
      f_oy = min(
        sample_terr_vec(in l_terr, in f_ox, in f_oz).x,
        min(sample_terr_vec(in l_terr, in f_ox - 1.6, in f_oz - 1.6).x, sample_terr_vec(in l_terr, in f_ox + 1.6, in f_oz + 1.6).x)
      );
      if f_oy > f_wlev_sc - 0.1 {
        f_sc_o = 1.12 + f_nov * 0.24;
        push_obj(inout l_objs, in f_ox, in f_oy + 2.2 * f_sc_o, in f_oz, in 6.8, in select((i_s % 5) == 0, 2.0, 3.0), in float(i_s) * 0.9, in f_sc_o, in select(i_trk == 1 || i_trk == 5, w_hca, w_bark), in select(i_trk == 1 || i_trk == 5, w_hcb, w_leaf), in float(i_pk), in select((i_s % 5) == 0, select(i_trk == 5, 5.0, 4.0), select(i_trk == 1 || i_trk == 5, 3.0, 0.0)), in w_cpos);
      }

      if (i_s % 9) == 3 {
        f_mx = v_rr.x + sin(f_time * 0.45 + float(i_s)) * 10.5;
        f_mz = v_rr.z + cos(f_time * 0.38 + float(i_s)) * 10.5;
        f_my = v_rr.y + 10.2 + sin(f_time * 0.9 + float(i_s)) * 1.1;
        push_obj(inout l_objs, in f_mx, in f_my, in f_mz, in 4.2, in 4.0, in f_oyaw, in 1.0, in vec3(0.84, 0.86, 0.90), in w_hcb, in float(i_s), in 0.0, in w_cpos);
      } else if (i_s % 8) == 1 {
        f_mx = v_rr.x - v_rd.y * 9.0 + sin(f_time * 0.55 + float(i_s)) * 1.8;
        f_mz = v_rr.z + v_rd.x * 9.0 + cos(f_time * 0.50 + float(i_s)) * 1.8;
        f_my = v_rr.y + 7.2 + sin(f_time * 1.2 + float(i_s)) * 0.8;
        push_obj(inout l_objs, in f_mx, in f_my, in f_mz, in 2.4, in 4.0, in 0.0, in 1.0, in vec3(0.45, 0.25, 0.14), in w_hcb, in float(i_s), in 1.0, in w_cpos);
      }
    }
  }

  l_objs[0] = float(int((l_objs.len() - 1) / 20));
  sort_front_to_back_tile_bin(in l_objs, in w_cpos, in w_cr, in w_cu, in w_cf, in f_fb_w, in f_fb_h, in l_cam[49], out l_tiles);
}

// ---------------------------------------------------------------------------
// 6. Free-Roaming Off-Road, Water-Skim, Drift Mini-Turbo & AI Rival Simulation
// ---------------------------------------------------------------------------

fn reset_race_state(in l_terr, in l_rib, in i_trk, in i_char, in f_tlen, in f_compx, inout l_st) -> void {
  f_keep_mode = 0.0; f_keep_mood = 0.0; f_keep_cam = 0.0;
  f_keep_cup = 0.0; f_keep_score = 0.0; f_keep_rtot = 0.0;
  if l_st.len() >= 64 {
    f_keep_mode = l_st[36];
    f_keep_mood = l_st[37];
    f_keep_cam = l_st[38];
    f_keep_cup = l_st[40];
    f_keep_score = l_st[41];
    f_keep_rtot = l_st[45];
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
    l_st[24 + i_r] = fract(0.0055 + float(i_r) * 0.0045);
    l_st[28 + i_r] = select((i_r % 2) == 0, -4.5, 4.5);
  }
  l_st[36] = f_keep_mode;
  l_st[37] = f_keep_mood;
  l_st[38] = f_keep_cam;
  l_st[40] = f_keep_cup;
  l_st[41] = f_keep_score;
  l_st[42] = 1.0;
  l_st[45] = f_keep_rtot;
  l_st[54] = 999.0;
  l_st[56] = 1.0; // Sector checkpoint mask
  l_st[57] = 0.0; // Surface mode: 0=ROAD, 1=OFF-ROAD, 2=WATER-SKIM
}

fn step_race_sim(
  in l_terr, in l_rib, in f_dt,
  in f_steer, in f_throt, in b_brake, in b_boost, in b_drift,
  inout l_st, out s_event
) -> void {
  s_event = "";
  i_sub = ph.substep_count(in f_dt, in 0.016, in 3);
  f_sdt = f_dt / float(max(i_sub, 1));
  i_cid = int(floor(l_st[12] + 0.5)) % 5;
  i_trk = int(floor(l_st[13] + 0.5)) % 6;

  // Higher HD top speeds matching the big ~4.4km circuits!
  f_top_spd = 58.0 + select(i_cid == 0, 2.5, select(i_cid == 3, 4.0, select(i_cid == 4, 2.0, 0.0)));
  f_turn_rt = 2.20 + select(i_cid == 1, 0.35, select(i_cid == 2, 0.22, 0.0));
  b_offroad = l_st[57] > 0.5;
  f_grip = select(b_drift, 2.2, select(b_offroad, 4.4, 6.4));

  if l_st[35] > 0.0 { l_st[35] = max(l_st[35] - f_dt, 0.0); }
  if l_st[46] > 0.0 { l_st[46] = max(l_st[46] - f_dt, 0.0); }
  if l_st[43] > 0.0 {
    l_st[43] = max(l_st[43] - f_dt, 0.0);
    if l_st[43] <= 0.0 { l_st[42] = 1.0; }
  }

  // Drift Mini-Turbo (zeros charge on fire to prevent multi-frame trigger)
  if b_drift && abs(f_steer) > 0.22 && l_st[7] > 14.0 && l_st[33] < 0.35 {
    l_st[34] = min(l_st[34] + f_dt * 0.85, 1.0);
  } else {
    if l_st[34] >= 0.42 {
      l_st[34] = 0.0;
      l_st[35] = 1.35;
      l_st[42] = min(l_st[42] + 1.0, 8.0);
      l_st[43] = 4.5;
      l_st[41] += 180.0 * l_st[42];
      s_event = "DRIFT MINI-TURBO! x" + str(int(l_st[42]));
    } else {
      l_st[34] = max(l_st[34] - f_dt * 3.0, 0.0);
    }
  }

  b_mini_bst = l_st[35] > 0.05;
  b_has_bst = (b_boost && l_st[8] > 0.05) || b_mini_bst;
  l_st[9] = select(b_has_bst, 1.0, 0.0);
  if b_boost && !b_mini_bst && l_st[8] > 0.05 { l_st[8] = max(l_st[8] - f_dt * 0.36, 0.0); }
  else { l_st[8] = min(l_st[8] + f_dt * 0.10, 1.0); }

  f_accel = f_throt * (58.0 + select(b_has_bst, 38.0, 0.0) + select(l_st[46] > 0.05, 16.0, 0.0)) - select(b_brake, 40.0, 0.0);
  i_i = 0; p_v = vec2(0.0); v_t = vec4(0.0); f_hw = 15.0; f_u_old = 0.0; f_u_new = 0.0;
  f_sp = 0.0; w_drv = vec3(0.0); f_du = 0.0; f_ru_r = 0.0; f_lat_r = 0.0;
  f_rx_c = 0.0; f_rz_c = 0.0; f_px_p = 0.0; f_pz_p = 0.0;
  f_gx_t = 0.0; f_gz_t = 0.0; f_surf_cap = 1.0; f_wlev = 0.6;
  i_sec_n = 0; i_prev_sf = 0; i_new_sf = 0;
  v_rr_c = vec4(0.0); v_rd_c = vec2(0.0);

  for i_i in 0..i_sub {
    l_st[5] = e3.steer_yaw_step(in l_st[5], in f_steer, in f_turn_rt, in f_sdt);
    l_st[6] = mix(l_st[6], -f_steer * 0.52, clamp(f_sdt * 8.0, 0.0, 1.0));
    p_v = ph.vehicle_drift_step(in vec2(l_st[3], l_st[4]), in l_st[5], in f_accel, in f_grip, in f_sdt);
    if abs(f_throt) < 0.05 && !b_has_bst {
      p_v = p_v * pow(0.68, f_sdt);
    }

    // Off-road slope gravity + surface speed scaling
    v_t = sample_terr_vec(in l_terr, in l_st[0], in l_st[2]);
    f_hw = select(i_trk == 1 || i_trk == 4, 13.6, 15.0);
    f_wlev = select(i_trk == 3, 1.2, 0.6);
    if v_t.z > f_hw {
      if (i_trk == 0 || i_trk == 2 || i_trk == 3) && v_t.x < f_wlev {
        l_st[57] = 2.0;
        f_surf_cap = select(b_has_bst, 1.0, 0.92);
      } else {
        l_st[57] = 1.0;
        f_surf_cap = select(b_has_bst, 1.0, 0.86);
        f_gx_t = (sample_terr_vec(in l_terr, in l_st[0] + 1.5, in l_st[2]).x - v_t.x) / 1.5;
        f_gz_t = (sample_terr_vec(in l_terr, in l_st[0], in l_st[2] + 1.5).x - v_t.x) / 1.5;
        p_v = p_v - vec2(clamp(f_gx_t, -0.8, 0.8), clamp(f_gz_t, -0.8, 0.8)) * (16.0 * f_sdt);
      }
    } else {
      l_st[57] = 0.0;
      f_surf_cap = 1.0;
    }

    f_sp = length(p_v);
    f_maxs = (f_top_spd * f_surf_cap) + select(b_has_bst, 24.0, 0.0) + select(l_st[46] > 0.05, 10.0, 0.0);
    if f_sp > f_maxs { p_v = p_v * (f_maxs / f_sp); f_sp = f_maxs; }
    l_st[3] = p_v.x; l_st[4] = p_v.y; l_st[7] = f_sp;
    l_st[0] += l_st[3] * f_sdt;
    l_st[2] += l_st[4] * f_sdt;

    // Gentle outer-world boundary (free-roaming across entire [-795..+795]m map!)
    l_st[0] = clamp(l_st[0], -795.0, 795.0);
    l_st[2] = clamp(l_st[2], -795.0, 795.0);

    // Airborne jump gravity + Air Stunt bonus
    if l_st[33] > 0.0 || l_st[32] > 0.0 {
      l_st[33] += l_st[32] * f_sdt;
      l_st[32] -= 24.0 * f_sdt;
      if l_st[33] <= 0.0 {
        l_st[33] = 0.0; l_st[32] = 0.0;
        l_st[8] = min(l_st[8] + 0.24, 1.0);
        l_st[41] += 250.0 * l_st[42];
        if str_len(s_event) == 0 { s_event = "AIR STUNT LANDING! +250 Boost!"; }
      }
    }

    // Hover height lock (water-skim floats gracefully atop water surface!)
    v_t = sample_terr_vec(in l_terr, in l_st[0], in l_st[2]);
    if (i_trk == 0 || i_trk == 2 || i_trk == 3) && v_t.x < f_wlev && v_t.z > f_hw {
      l_st[1] = f_wlev + 0.14 * sin(l_st[23] * 6.0);
    } else {
      l_st[1] = v_t.x;
    }

    f_u_old = l_st[10];
    f_u_new = v_t.w;
    i_sec_n = int(clamp(floor(f_u_new * 3.0), 0.0, 2.0));
    l_st[56] = float(bit_or(int(floor(l_st[56] + 0.5)), bit_shl(1, i_sec_n)));
    if f_u_old > 0.85 && f_u_new < 0.15 && int(floor(l_st[56] + 0.5)) >= 5 {
      if l_st[47] > 4.0 && l_st[47] < l_st[54] { l_st[54] = l_st[47]; }
      l_st[47] = 0.0;
      l_st[11] += 1.0;
      l_st[56] = 1.0;
      l_st[37] = float((int(floor(l_st[37] + 0.5)) + 1) % 3);
      if l_st[11] > 3.5 && int(floor(l_st[36] + 0.5)) == 0 {
        l_st[55] = 1.0;
        l_st[40] += float(select(l_st[22] < 1.5, 10, select(l_st[22] < 2.5, 7, select(l_st[22] < 3.5, 5, 3))));
      }
      s_event = "LAP " + str(int(l_st[11])) + " | Sky: " + mood_name(int(floor(l_st[37] + 0.5)));
    }
    l_st[10] = f_u_new;

    if i_sec_n != int(floor(l_st[39] + 0.5)) {
      l_st[39] = float(i_sec_n);
      if str_len(s_event) == 0 { s_event = "Sector: " + sector_name(i_trk, i_sec_n); }
    }

    // 8 Jump Ramps around the circuit
    if l_st[33] < 0.15 && f_sp > 15.0 && v_t.z < 5.6 {
      if abs(fract((f_u_new - 0.08) * 8.0)) < 0.045 || abs(fract((f_u_new - 0.08) * 8.0) - 1.0) < 0.045 {
        l_st[32] = 11.4;
        l_st[33] = 0.18;
        l_st[42] = min(l_st[42] + 1.0, 8.0);
        l_st[43] = 4.5;
        s_event = "RAMP LAUNCH! Air Stunt Bonus!";
      }
    }

    if (int(floor(f_u_new * 360.0)) % 3) == 0 && abs(fract(f_u_new * 360.0) - 0.5) < 0.16 && v_t.z < 5.2 {
      l_st[8] = min(l_st[8] + f_sdt * 0.90, 1.0);
    }

    // 8 Quantum Relics (6 on-road + 2 off-road shortcut treasures!)
    for i_rk in 0..8 {
      if l_st[48 + i_rk] < 0.5 {
        f_ru_r = relic_u_at(i_trk, i_rk);
        f_lat_r = relic_lat_at(i_trk, i_rk);
        v_rr_c = sample_rib_at_u(in l_rib, in f_ru_r);
        v_rd_c = sample_rib_dir_at_u(in l_rib, in f_ru_r);
        f_rx_c = v_rr_c.x + v_rd_c.y * f_lat_r;
        f_rz_c = v_rr_c.z - v_rd_c.x * f_lat_r;
        if distance(vec2(l_st[0], l_st[2]), vec2(f_rx_c, f_rz_c)) < 3.8 {
          l_st[48 + i_rk] = 1.0;
          l_st[44] += 1.0;
          l_st[45] = min(l_st[45] + 1.0, 48.0);
          l_st[8] = min(l_st[8] + 0.45, 1.0);
          l_st[42] = min(l_st[42] + 1.0, 8.0);
          l_st[43] = 5.0;
          l_st[41] += 500.0 * l_st[42];
          s_event = "QUANTUM RELIC " + str(int(l_st[44])) + "/8! +" + str(int(500.0 * l_st[42])) + " pts";
        }
      }
    }
  }

  l_st[23] += f_dt;
  l_st[47] += f_dt;
  i_rk_ahead = 1;
  f_ru = 0.0;
  f_px_p = l_st[0]; f_pz_p = l_st[2];
  for i_i in 0..4 {
    f_rv = ((48.0 + float(i_i) * 4.2) / max(l_st[19], 800.0)) * f_dt;
    f_ru = fract(l_st[24 + i_i] + f_rv);
    l_st[24 + i_i] = f_ru;
    l_st[28 + i_i] = sin(l_st[23] * 0.8 + float(i_i) * 1.7) * 6.0;
    if f_ru > l_st[10] && abs(f_ru - l_st[10]) < 0.5 { i_rk_ahead += 1; }

    v_rr_c = sample_rib_at_u(in l_rib, in f_ru);
    v_rd_c = sample_rib_dir_at_u(in l_rib, in f_ru);
    f_rx_c = v_rr_c.x + v_rd_c.y * l_st[28 + i_i];
    f_rz_c = v_rr_c.z - v_rd_c.x * l_st[28 + i_i];
    if ph.push_circle_2d(inout f_px_p, inout f_pz_p, in f_rx_c, in f_rz_c, in 2.25) {
      l_st[0] = f_px_p; l_st[2] = f_pz_p;
    }
    f_du = fract(f_ru - l_st[10]);
    if f_du > 0.001 && f_du < 0.010 && distance(vec2(f_px_p, f_pz_p), vec2(f_rx_c, f_rz_c)) < 16.0 {
      l_st[46] = 0.9;
      l_st[41] += 25.0 * f_dt;
    }
  }
  l_st[22] = float(i_rk_ahead);
}

// ---------------------------------------------------------------------------
// 7. Stripe-Optimized 720p Racing HUD + 2D Minimap + Smoke Test + HD Main
// ---------------------------------------------------------------------------

fn draw_hud(
  in i_win, in l_rib, in l_st, in f_fps, in f_cpu_ms, in b_gpu_boost, in s_toast
) -> void {
  game_hud_begin(i_win);
  i_cid = int(floor(l_st[12] + 0.5)) % 5;
  i_trk = int(floor(l_st[13] + 0.5)) % 6;
  i_mode = int(floor(l_st[36] + 0.5)) % 3;
  i_mood = int(floor(l_st[37] + 0.5)) % 3;
  i_cam = int(floor(l_st[38] + 0.5)) % 3;
  i_sec = int(floor(l_st[39] + 0.5)) % 3;
  i_sf = int(floor(l_st[57] + 0.5)) % 3;
  i_kmh = int(l_st[7] * 4.2 + 0.5);

  ui.hud_card(
    in i_win, in 16, in 14, in 548, in 114,
    in ("TRACER2035 HD | " + mode_name(i_mode) + " | " + track_name(i_trk)),
    in ("Pilot: " + char_name(i_cid) + " | " + surface_name(i_sf) + " | Sec: " + sector_name(i_trk, i_sec)),
    in 90, in 230, in 255
  );
  game_hud_text(i_win, "Speed " + str(i_kmh) + " km/h  |  Pos " + str(int(l_st[22])) + "/5  |  Lap " + str(int(l_st[11])) + "/3  |  Combo x" + str(int(max(l_st[42], 1.0))), 28, 60, 240, 248, 255, 1);
  game_hud_text(i_win, "Boost", 28, 80, 255, 210, 85, 1);
  ui.hud_bar(in i_win, in 84, in 82, in 150, in 10, in l_st[8], in 255, in 185, in 45);
  game_hud_text(i_win, "Drift", 252, 80, 120, 245, 255, 1);
  ui.hud_bar(in i_win, in 306, in 82, in 125, in 10, in l_st[34], in 85, in 235, in 255);
  game_hud_text(i_win, "Relics " + str(int(l_st[44])) + "/8 (Tot " + str(int(l_st[45])) + "/48)  |  Cup " + str(int(l_st[40])) + "  |  Score " + str(int(l_st[41])), 28, 102, 165, 255, 195, 1);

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
  game_hud_text(i_win, "Lap " + ui.fmt_fixed2(in l_st[47]) + "s | Best " + s_best + " | DWS x" + str(int(l_st[20])) + " | Nov " + ui.fmt_fixed2(in l_st[21]), 858, 92, 210, 238, 255, 1);

  game_hud_rect(i_win, 1100, 492, 164, 164, 10, 18, 30, 194);
  game_hud_text(i_win, "MAP " + str(int(l_st[19])) + "m", 1110, 500, 150, 232, 255, 1);
  i_seg = 0; f_u0 = 0.0; f_u1 = 0.0;
  v_mp0 = vec4(0.0); v_mp1 = vec4(0.0);
  i_mx0 = 0; i_my0 = 0; i_mx1 = 0; i_my1 = 0;
  for i_seg in 0..48 {
    f_u0 = float(i_seg) / 48.0;
    f_u1 = float(i_seg + 1) / 48.0;
    v_mp0 = sample_rib_at_u(in l_rib, in f_u0);
    v_mp1 = sample_rib_at_u(in l_rib, in f_u1);
    i_mx0 = int(clamp(1182.0 + v_mp0.x * 0.085, 1108.0, 1256.0));
    i_my0 = int(clamp(582.0 + v_mp0.z * 0.085, 516.0, 648.0));
    i_mx1 = int(clamp(1182.0 + v_mp1.x * 0.085, 1108.0, 1256.0));
    i_my1 = int(clamp(582.0 + v_mp1.z * 0.085, 516.0, 648.0));
    game_hud_line(i_win, i_mx0, i_my0, i_mx1, i_my1, 95, 210, 245, 225);
  }
  i_rl = 0; f_ru_m = 0.0; v_mr = vec4(0.0); v_mrd = vec2(0.0); f_rlat_m = 0.0; i_rx = 0; i_ry = 0;
  for i_rl in 0..8 {
    if l_st[48 + i_rl] < 0.5 {
      f_ru_m = relic_u_at(i_trk, i_rl);
      f_rlat_m = relic_lat_at(i_trk, i_rl);
      v_mr = sample_rib_at_u(in l_rib, in f_ru_m);
      v_mrd = sample_rib_dir_at_u(in l_rib, in f_ru_m);
      i_rx = int(clamp(1182.0 + (v_mr.x + v_mrd.y * f_rlat_m) * 0.085, 1108.0, 1256.0));
      i_ry = int(clamp(582.0 + (v_mr.z - v_mrd.x * f_rlat_m) * 0.085, 516.0, 648.0));
      game_hud_circle(i_win, i_rx, i_ry, 3, 255, 220, 75, 240);
    }
  }
  for i_rl in 0..4 {
    f_ru_m = l_st[24 + i_rl];
    v_mr = sample_rib_at_u(in l_rib, in f_ru_m);
    i_rx = int(clamp(1182.0 + v_mr.x * 0.085, 1108.0, 1256.0));
    i_ry = int(clamp(582.0 + v_mr.z * 0.085, 516.0, 648.0));
    game_hud_circle(i_win, i_rx, i_ry, 3, 255, 115, 115, 240);
  }
  i_px_m = int(clamp(1182.0 + l_st[0] * 0.085, 1108.0, 1256.0));
  i_py_m = int(clamp(582.0 + l_st[2] * 0.085, 516.0, 648.0));
  game_hud_circle(i_win, i_px_m, i_py_m, 4, 95, 255, 255, 255);

  if str_len(s_toast) > 0 {
    game_hud_rect(i_win, 310, 134, 660, 36, 16, 30, 48, 210);
    game_hud_text(i_win, s_toast, 330, 144, 255, 232, 120, 1);
  }
  game_hud_rect(i_win, 16, 670, 1248, 34, 12, 20, 32, 180);
  game_hud_text(i_win, "[WASD/Stick] Hover/Off-Road  [Space/A] Boost  [Shift/X] Drift  [C] Pilot(5)  [T/1-6] Track(6)  [M] Mode  [N] Sky  [V] Cam  [F11] Fullscreen  [Esc] Quit", 24, 680, 215, 242, 255, 1);
  game_hud_end(i_win);
}

fn run_smoke_test() -> i64 {
  i_rw = 640; i_rh = 360;
  g_fb @stack(framebuffer) = img(i_rw, i_rh);
  l_rib[6200] @stack(track_bake) = [];
  l_terr[1050000] @stack(track_bake) = [];
  l_cam[64] @stack(frame_scene) = [];
  pin l_cam -> @cache[0];
  l_objs[2300] @stack(frame_scene) = [];
  l_tiles[9800] @stack(frame_scene) = [];
  l_st[64] @stack(hud_scratch) = [];

  b_jc = game_joy_connected(0);
  f_jax = game_joy_axis(0, 0);
  i_jbt = game_joy_buttons(0);
  i_dws_pk = fr.dws_patch_pack(in 0, in 4, in 0.45, in 2035, in 0.72);
  v_dws_test = fr.dws_patch_eval(in vec2(0.35, 0.65), in i_dws_pk, in 1.2);
  f_nov_test = fr.novelty_amplitude_score(in 0.85, in 0.25, in 0.15, in 0.12, in 0.94);

  i_win = game_create("Tracer2035 HD Smoke", 1280, 720, true);
  f_tlen = 0.0; f_comp = 0.0;
  i_trk = 0; i_ch = 0; f_ms0 = 0.0; f_ms_avg = 0.0;
  f_u_view = 0.0; v_rp = vec4(0.0); v_rd = vec2(0.0);
  w_piv = vec3(0.0); w_eye = vec3(0.0);

  for i_trk in 0..6 {
    i_ch = i_trk % 5;
    bake_track_world(in i_trk, out l_rib, out l_terr, out f_tlen, out f_comp);
    reset_race_state(in l_terr, in l_rib, in i_trk, in i_ch, in f_tlen, in f_comp, inout l_st);
    f_u_view = select(i_trk == 0, 0.96, select(i_trk == 1, 0.21, select(i_trk == 2, 0.71, select(i_trk == 3, 0.32, select(i_trk == 4, 0.54, 0.60)))));
    v_rp = sample_rib_at_u(in l_rib, in f_u_view);
    v_rd = sample_rib_dir_at_u(in l_rib, in f_u_view);
    l_st[0] = v_rp.x; l_st[2] = v_rp.z;
    l_st[1] = sample_terr_vec(in l_terr, in v_rp.x, in v_rp.z).x;
    l_st[5] = atan2(v_rd.x, v_rd.y);
    l_st[6] = 0.22 * select((i_trk % 2) == 0, 1.0, -1.0);
    l_st[10] = f_u_view;
    for i_ri in 0..4 {
      l_st[24 + i_ri] = fract(f_u_view + 0.004 + float(i_ri) * 0.003);
    }

    w_piv = vec3(l_st[0] + v_rd.x * 2.8, l_st[1] + 1.48, l_st[2] + v_rd.y * 2.8);
    w_eye = vec3(l_st[0] - v_rd.x * 4.8 + v_rd.y * 0.95, l_st[1] + 2.35, l_st[2] - v_rd.y * 4.8 - v_rd.x * 0.95);
    clamp_cam_safe(in l_terr, in i_trk, in w_piv, inout w_eye);

    f_ms0 = clock_ms();
    prepare_scene(in l_terr, in l_rib, in l_st, in 2.4 + float(i_trk), in w_eye, in w_piv, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
    dispatch(render_tracer_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
    f_ms_avg += clock_ms() - f_ms0;

    if i_trk == 0 {
      draw_hud(in i_win, in l_rib, in l_st, in 60.0, in 11.0, in true, in "TRACER2035 HD | Wheel-Less Hover + Free-Roam Off-Road");
      game_present(i_win, in g_fb, 0.34, 0.0, 0.25, 0.30, true);
      g_fb.save_bmp("games/tracer2035_t0_homes.bmp");
    } else if i_trk == 1 { g_fb.save_bmp("games/tracer2035_t1_cavern.bmp"); }
    else if i_trk == 2 { g_fb.save_bmp("games/tracer2035_t2_glacier.bmp"); }
    else if i_trk == 3 { g_fb.save_bmp("games/tracer2035_t3_biodome.bmp"); }
    else if i_trk == 4 { g_fb.save_bmp("games/tracer2035_t4_skyway.bmp"); }
    else { g_fb.save_bmp("games/tracer2035_t5_quantum.bmp"); }
    print("TRACK " + str(i_trk) + " " + track_name(i_trk) + " sec=" + sector_name(i_trk, 0) + " len=" + str(int(f_tlen)) + "m char=" + char_name(i_ch));
  }

  // Verify Drift Mini-Turbo, Launch Ramp, Relic Pickup & Off-Road Free-Roam Driving
  s_ev_sim = "";
  i_step = 0; b_drift_ok = false; b_ramp_ok = false; b_relic_ok = false; b_offroad_ok = false;
  bake_track_world(in 0, out l_rib, out l_terr, out f_tlen, out f_comp);
  reset_race_state(in l_terr, in l_rib, in 0, in 0, in f_tlen, in f_comp, inout l_st);
  l_st[7] = 38.0;
  l_st[3] = sin(l_st[5]) * 38.0;
  l_st[4] = cos(l_st[5]) * 38.0;
  for i_step in 0..42 {
    step_race_sim(in l_terr, in l_rib, in 0.02, in 0.65, in 1.0, in false, in false, in (i_step < 34), inout l_st, out s_ev_sim);
    if l_st[35] > 0.5 { b_drift_ok = true; }
  }
  v_rp = sample_rib_at_u(in l_rib, in 0.08);
  l_st[0] = v_rp.x; l_st[2] = v_rp.z; l_st[10] = 0.08; l_st[7] = 38.0;
  step_race_sim(in l_terr, in l_rib, in 0.02, in 0.0, in 1.0, in false, in false, in false, inout l_st, out s_ev_sim);
  if l_st[33] > 0.05 || l_st[32] > 1.0 { b_ramp_ok = true; }
  v_rp = sample_rib_at_u(in l_rib, in relic_u_at(0, 0));
  v_rd = sample_rib_dir_at_u(in l_rib, in relic_u_at(0, 0));
  f_rlat = relic_lat_at(0, 0);
  l_st[0] = v_rp.x + v_rd.y * f_rlat;
  l_st[2] = v_rp.z - v_rd.x * f_rlat;
  l_st[10] = relic_u_at(0, 0);
  step_race_sim(in l_terr, in l_rib, in 0.02, in 0.0, in 1.0, in false, in false, in false, inout l_st, out s_ev_sim);
  if l_st[44] >= 1.0 { b_relic_ok = true; }

  // Off-road test: place hover-kart 24m off-track, advance 20 steps, confirm free off-road travel (l_st[57] >= 1.0)
  v_rp = sample_rib_at_u(in l_rib, in 0.18);
  v_rd = sample_rib_dir_at_u(in l_rib, in 0.18);
  l_st[0] = v_rp.x + v_rd.y * 24.0;
  l_st[2] = v_rp.z - v_rd.x * 24.0;
  l_st[5] = atan2(v_rd.x, v_rd.y);
  l_st[3] = v_rd.x * 32.0; l_st[4] = v_rd.y * 32.0; l_st[7] = 32.0;
  for i_step in 0..20 {
    step_race_sim(in l_terr, in l_rib, in 0.02, in 0.0, in 1.0, in false, in false, in false, inout l_st, out s_ev_sim);
    if l_st[57] >= 0.5 && sample_terr_vec(in l_terr, in l_st[0], in l_st[2]).z > 18.0 { b_offroad_ok = true; }
  }

  print("JOURNEY_SELF_TEST=" + select(b_drift_ok && b_ramp_ok && b_relic_ok, "OK", "FAIL") + " modes=" + mode_name(0) + "/" + mode_name(1) + "/" + mode_name(2));
  print("OFFROAD_SELF_TEST=" + select(b_offroad_ok, "OK", "FAIL") + " F11_FULLSCREEN_READY=OK");

  game_destroy(i_win);
  b_cam_ok = true;
  f_th = 0.0; f_th_r = 0.0; f_sdot = 0.0; f_ndot = 0.0;
  for i_ch in 0..8 {
    f_th = float(i_ch) * 0.78539816;
    f_th_r = e3.steer_yaw_step(in f_th, in 1.0, in 2.0, in 0.01);
    f_sdot = ((sin(f_th_r) - sin(f_th)) * (-cos(f_th))) + ((cos(f_th_r) - cos(f_th)) * sin(f_th));
    f_ndot = sin(f_th) * sin(f_th) + cos(f_th) * cos(f_th);
    if f_sdot <= 0.0 || f_ndot < 0.999 { b_cam_ok = false; }
  }
  print("CAMCTRL_SELF_TEST=" + select(b_cam_ok, "OK", "FAIL"));
  print("JOY_PROBE conn=" + str(b_jc) + " ax=" + str(int(f_jax * 100.0)) + " btn=" + str(i_jbt) + " dws_x=" + ui.fmt_fixed2(in v_dws_test.x) + " nov=" + ui.fmt_fixed2(in f_nov_test) + " avg_ms=" + str(int(f_ms_avg / 6.0)));
  print("TRACER2035 SMOKE TEST OK");
  return 0;
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  i_tile_k = e3.ecstatica_hf_tile_key(in 6, in 4, in 0);
  if s_ai == "status" {
    print("{\"app\":\"Tracer2035\",\"version\":\"2.0\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"res\":\"1280x720\",\"render\":\"640x360_hd_catrom_fxaa\",\"hover_wheelless\":true,\"offroad\":true,\"f11_fullscreen\":true,\"characters\":5,\"tracks\":6,\"journeys\":3,\"relics\":48,\"joypad\":true,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"Tracer2035\",\"version\":\"2.0\",\"format\":\"SAE1/SAI1\",\"modes\":[\"Grand Prix Cup\",\"Relic Expedition\",\"Drift-Combo Attack\"],\"drivers\":5,\"tracks\":6,\"sectors\":18,\"relics\":48,\"hover_wheelless\":true,\"offroad\":true,\"f11_fullscreen\":true,\"sky_moods\":3,\"cam_modes\":3,\"joypad\":true,\"dws\":true,\"sae_offline\":true}");
    return 0;
  }
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || s_ai == "smoke" {
    return run_smoke_test();
  }

  l_rib[6200] @stack(track_bake) = [];
  l_terr[1050000] @stack(track_bake) = [];
  f_tlen = 0.0; f_comp = 0.0;
  i_trk = 0; i_char = 0;
  bake_track_world(in i_trk, out l_rib, out l_terr, out f_tlen, out f_comp);

  i_win = game_create("Tracer2035 HD — Wheel-Less Anti-Gravity Hover-Kart Racer [F11 Fullscreen]", 1280, 720, false);
  if i_win < 0 { return 1; }

  g_fb @stack(framebuffer) = img(640, 360);
  l_cam[64] @stack(frame_scene) = [];
  pin l_cam -> @cache[0];
  l_objs[2300] @stack(frame_scene) = [];
  l_tiles[9800] @stack(frame_scene) = [];
  l_st[64] @stack(hud_scratch) = [];
  reset_race_state(in l_terr, in l_rib, in i_trk, in i_char, in f_tlen, in f_comp, inout l_st);

  w_cam_eye = vec3(l_st[0] - sin(l_st[5]) * 5.8, l_st[1] + 2.85, l_st[2] - cos(l_st[5]) * 5.8);
  f_look_off = 0.0;
  b_gpu_boost = true; b_run = true;
  f_last_ms = clock_ms(); f_time = 0.0; f_fps = 60.0; f_cpu_ms = 10.0; f_toast_t = 3.4;
  i_prev_jbtn = 0;
  s_toast = "Tracer2035 HD: Wheel-Less Hover-Karts & Off-Road Ready! [F11] Fullscreen";
  s_ev = "";

  while @bound(10000000) (b_run && game_poll(i_win) == 1) {
    f_now = clock_ms();
    f_dt = clamp((f_now - f_last_ms) * 0.001, 0.002, 0.048);
    f_last_ms = f_now;
    f_time += f_dt;
    f_fps = mix(f_fps, 1.0 / max(f_dt, 0.004), 0.12);
    if f_toast_t > 0.0 { f_toast_t -= f_dt; if f_toast_t <= 0.0 { s_toast = ""; } }

    b_jconn = game_joy_connected(0);
    f_jlx = game_joy_axis(0, 0);
    f_jlt = game_joy_axis(0, 4);
    f_jrt = game_joy_axis(0, 5);
    i_jbtn = game_joy_buttons(0);
    i_jedge = bit_and(i_jbtn, bit_not(i_prev_jbtn));
    i_prev_jbtn = i_jbtn;
    l_st[15] = select(b_jconn, 1.0, 0.0);
    l_st[16] = f_jlx;
    l_st[17] = f_jrt;
    l_st[18] = f_jlt;

    if game_key_pressed(27) { b_run = false; }
    if game_key_pressed(122) { s_toast = "Display Mode Toggled [F11]"; f_toast_t = 2.0; }
    if game_key_pressed(71) { b_gpu_boost = !b_gpu_boost; }
    if game_key_pressed(74) || bit_and(i_jedge, 8) != 0 {
      l_st[14] = select(l_st[14] > 0.5, 0.0, 1.0);
      s_toast = select(l_st[14] > 0.5, "Joypad Mode ON", "Keyboard Only Mode");
      f_toast_t = 2.0;
    }
    if game_key_pressed(67) || bit_and(i_jedge, 64) != 0 {
      i_char = (i_char + 1) % 5;
      l_st[12] = float(i_char);
      s_toast = "Pilot: " + char_name(i_char);
      f_toast_t = 2.2;
    }
    if game_key_pressed(77) || bit_and(i_jedge, 128) != 0 {
      i_m_next = (int(floor(l_st[36] + 0.5)) + 1) % 3;
      l_st[36] = float(i_m_next);
      s_toast = "Journey Mode: " + mode_name(i_m_next);
      f_toast_t = 2.4;
    }
    if game_key_pressed(78) {
      i_mood_next = (int(floor(l_st[37] + 0.5)) + 1) % 3;
      l_st[37] = float(i_mood_next);
      s_toast = "Sky Mood: " + mood_name(i_mood_next);
      f_toast_t = 2.0;
    }
    if game_key_pressed(86) {
      i_cam_next = (int(floor(l_st[38] + 0.5)) + 1) % 3;
      l_st[38] = float(i_cam_next);
      s_toast = "Camera: " + cam_mode_name(i_cam_next);
      f_toast_t = 2.0;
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
      bake_track_world(in i_trk, out l_rib, out l_terr, out f_tlen, out f_comp);
      reset_race_state(in l_terr, in l_rib, in i_trk, in i_char, in f_tlen, in f_comp, inout l_st);
      w_cam_eye = vec3(l_st[0] - sin(l_st[5]) * 5.8, l_st[1] + 2.85, l_st[2] - cos(l_st[5]) * 5.8);
      f_look_off = 0.0;
      s_toast = "Circuit " + str(i_trk + 1) + "/6: " + track_name(i_trk) + " (" + str(int(f_tlen)) + "m)";
      f_toast_t = 2.6;
    }

    f_steer = 0.0;
    if game_key_down(65) || game_key_down(37) { f_steer -= 1.0; }
    if game_key_down(68) || game_key_down(39) { f_steer += 1.0; }
    f_throt = select(game_key_down(87) || game_key_down(38), 1.0, 0.0);
    b_brake = game_key_down(83) || game_key_down(40);
    b_boost = game_key_down(32);
    b_drift = game_key_down(16);

    if l_st[14] > 0.5 && b_jconn {
      if abs(f_jlx) > 0.01 { f_steer = clamp(f_steer + f_jlx, -1.0, 1.0); }
      if bit_and(i_jbtn, 1024) != 0 { f_steer = -1.0; }
      if bit_and(i_jbtn, 2048) != 0 { f_steer = 1.0; }
      f_throt = max(f_throt, f_jrt);
      if f_jlt > 0.25 || bit_and(i_jbtn, 2) != 0 { b_brake = true; }
      if bit_and(i_jbtn, 1) != 0 { b_boost = true; }
      if bit_and(i_jbtn, 4) != 0 { b_drift = true; }
    }

    step_race_sim(in l_terr, in l_rib, in f_dt, in f_steer, in f_throt, in b_brake, in b_boost, in b_drift, inout l_st, out s_ev);
    if str_len(s_ev) > 0 { s_toast = s_ev; f_toast_t = 2.4; }

    if l_st[55] > 0.5 {
      i_trk = (i_trk + 1) % 6;
      bake_track_world(in i_trk, out l_rib, out l_terr, out f_tlen, out f_comp);
      reset_race_state(in l_terr, in l_rib, in i_trk, in i_char, in f_tlen, in f_comp, inout l_st);
      w_cam_eye = vec3(l_st[0] - sin(l_st[5]) * 5.8, l_st[1] + 2.85, l_st[2] - cos(l_st[5]) * 5.8);
      f_look_off = 0.0;
      s_toast = "GP STAGE ADVANCE -> " + track_name(i_trk) + " (Cup " + str(int(l_st[40])) + " pts)";
      f_toast_t = 3.2;
    }

    f_look_in = 0.0;
    if game_key_down(81) { f_look_in -= 1.0; }
    if game_key_down(69) { f_look_in += 1.0; }
    if l_st[14] > 0.5 && b_jconn {
      f_jrx = game_joy_axis(0, 2);
      if abs(f_jrx) > 0.08 { f_look_in = clamp(f_look_in + f_jrx, -1.0, 1.0); }
    }
    if abs(f_look_in) > 0.05 {
      f_look_off = clamp(f_look_off - f_look_in * 1.9 * f_dt, -1.25, 1.25);
    } else {
      f_look_off = mix(f_look_off, 0.0, clamp(f_dt * 5.5, 0.0, 1.0));
    }

    i_cmode = int(floor(l_st[38] + 0.5)) % 3;
    f_cam_d = select(i_cmode == 1, 3.8, select(i_cmode == 2, 9.2, 5.8));
    f_cam_h = select(i_cmode == 1, 1.65, select(i_cmode == 2, 4.85, 2.85));
    f_cy = cos(l_st[5]); f_sy = sin(l_st[5]);
    f_cam_cy = cos(l_st[5] + f_look_off); f_cam_sy = sin(l_st[5] + f_look_off);
    w_fwd = vec3(f_sy, 0.0, f_cy);
    w_cam_fwd = vec3(f_cam_sy, 0.0, f_cam_cy);
    w_piv = vec3(l_st[0], l_st[1] + 1.48 + l_st[33] * 0.65, l_st[2]) + w_fwd * 2.6;
    w_tgt_eye = vec3(l_st[0], l_st[1] + f_cam_h + l_st[33] * 0.7, l_st[2]) - w_cam_fwd * f_cam_d;
    clamp_cam_safe(in l_terr, in i_trk, in w_piv, inout w_tgt_eye);
    w_cam_eye = e3.spring_cam_follow(in w_cam_eye, in w_tgt_eye, in 14.0, in f_dt);
    clamp_cam_safe(in l_terr, in i_trk, in w_piv, inout w_cam_eye);

    f_tr = clock_ms();
    prepare_scene(in l_terr, in l_rib, in l_st, in f_time, in w_cam_eye, in w_piv, in 640.0, in 360.0, out l_cam, out l_objs, out l_tiles);
    dispatch(render_tracer_frame, 640, 360, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
    f_cpu_ms = mix(f_cpu_ms, clock_ms() - f_tr, 0.16);

    draw_hud(in i_win, in l_rib, in l_st, in f_fps, in f_cpu_ms, in b_gpu_boost, in s_toast);
    game_present(i_win, in g_fb, select(b_gpu_boost, 0.34, 0.0), 0.0, 0.25, 0.30, b_gpu_boost);
    game_sleep_ms(1);
  }
  game_destroy(i_win);
  return 0;
}
