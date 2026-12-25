// Clover Glen 3D — 60 FPS Zero-Tear Interactive 3D Leprechaun Meadow & Underground Home
// Dance (Irish Jig, Clover Reel, Heel-Click Leap) & explore a flower-carpeted emerald meadow
// framed by 4 edge tree species, open the hinged oak floor door, descend the stairs, and
// relax beside the firelit Pot of Gold inside the subterranean leprechaun burrow!

@app(name: "Clover Glen 3D", version: "1.0", kind: "game", ai_actions: "status,smoke,inspect");
@sandbox(offline, strict_files);
@mem(16MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack framebuffer(8MB);
@stack meadow_map(6MB, cache: 32KB);
@stack frame_scene(4MB, cache: 32KB, pack: bit);
@stack hud_scratch(256KB, gc: reflect);

include "std/tspline" as ts;
include "std/sdf" as sdf;
include "std/lighting" as lt;
include "std/physics" as ph;
include "std/engine3d" as e3;
include "std/altbt" as ab;
include "std/polynum" as pn;
include "std/fiber" as fb;
include "std/appkit" as ui;

@components {
  ts: +[bspline_basis, tspline_hyperfocal_weights, tspline_eval3, tspline_compress_ratio, tspline_hyperfocal_lobe_sdf, tspline_ray_tube_hit, tspline_ray_lathe_hit, tspline_smin_hit, tspline_hyperfocal_collar_blend, tspline_hyperfocal_frame_transport, tspline_hyperfocal_join_foot, tspline_hyperfocal_join_foot_normal, tspline_hyperfocal_join_pos, tspline_hyperfocal_join_normal, tspline_hyperfocal_bridge_eval, tspline_hyperfocal_star_blend, tspline_hyperfocal_sheet_seam, tspline_hyperfocal_sheet_body_root, tspline_hyperfocal_fragment_eval, tspline_hyperfocal_fragment_bevel, tspline_hyperfocal_sheet_step, tspline_hyperfocal_sheet_strain, tspline_hyperfocal_wave_eval, tspline_hyperfocal_wave_couple, tspline_hyperfocal_subdiv_refine_knot, tspline_hyperfocal_subdiv_face_pt, tspline_hyperfocal_subdiv_edge_pt, tspline_hyperfocal_subdiv_vert_pt, tspline_hyperfocal_subdiv_limit_pos, tspline_hyperfocal_subdiv_limit_normal, tspline_hyperfocal_subdiv_tjunc_stitch, tspline_hyperfocal_subdiv_lod_level, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  fb: +[hf_fiber_comb_tangent, hf_fiber_strand_id, hf_fiber_clump_ao, hf_fiber_micro_normal, hf_fiber_fur_coat_shade, fiber_preset_aniso_lut];
  sdf: +[sd_capsule, sd_round_cone, sd_capped_cyl, sd_round_box, smin_poly];
  lt: +[pbr_ggx_direct, pbr_hyperfocal_ibl_gi, pbr_hyperfocal_full_shade, ao_hyperfocal_horizon, pbr_sss_wrap, sky_atmo_sun, ecstatica_hf_sky_fullview, ecstatica_hf_distant_ridge, ecstatica_hf_aerial_fullview, water_surface_lit, fog_aerial, tonemap_aces_bayer, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, pbr_hyperfocal_join_shade, pbr_fragment_bevel_shade, pbr_wave_sheet_sheen, pbr_subdiv_crease_aa, pbr_subdiv_limit_shade, ecstatica_hf_hair_marschner];
  ph: +[substep_count, push_circle_2d, push_obb_2d];
  e3: +[orbit_cam_pos, spring_cam_follow, cam_relative_move_xz, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_cull_bal32, ecstatica_hf_anim_focus_ease, ecstatica_hf_cantilever_sway, ecstatica_hf_impulse_falloff, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin, ecstatica_hf_zbuf_coc, ecstatica_hf_confocal_caustic];
  ab: +[altbt_fullview_tier_key, altbt_bal32_cull_and];
  pn: +[poly_hyp_focal_sides, poly_hyp_fwd_conic, poly_hex_caustic];
  ui: +[hud_bar, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. World Labels, Dance Modes, Flower Guide & Walkable Meadow/Burrow Physics
// ---------------------------------------------------------------------------

fn tod_name(in i_tod) -> str {
  switch i_tod {
    case 0 => return "Sunlit Morning";
    case 1 => return "Golden Rainbow Dusk";
    default => return "Firefly Starlit Night";
  }
}

fn dance_name(in i_d) -> str {
  switch i_d {
    case 1 => return "Irish Jig";
    case 2 => return "Clover Reel Spin";
    case 3 => return "Heel-Click Leap";
    default => return "Leisure Stroll";
  }
}

fn flower_species_name(in i_f) -> str {
  switch i_f {
    case 0 => return "Sunny Dandelion";
    case 1 => return "Crimson Field Poppy";
    case 2 => return "Oxeye Daisy";
    case 3 => return "Sky Forget-Me-Not";
    case 4 => return "Royal Meadow Lavender";
    case 5 => return "Golden Buttercup";
    case 6 => return "Rose Meadow Tulip";
    default => return "Four-Leaf Shamrock";
  }
}

fn zone_name_at(in f_x, in f_y, in f_z) -> str {
  if f_y < 1.35 && abs(f_x) <= 5.5 && f_z >= -6.9 && f_z <= 2.5 {
    if f_y > -1.35 && f_x > -1.25 && f_x < 1.25 && f_z >= -2.35 && f_z <= 1.15 {
      return "Oak Burrow Staircase";
    }
    if f_x < -1.8 && f_z < -2.2 { return "Hearth & Pot of Gold"; }
    if f_x > 1.8 && f_z < -2.0 { return "Cobbler Workbench"; }
    if f_x > 1.2 && f_z >= -2.0 { return "Underground Bunk & Table"; }
    return "Underground Burrow Hall";
  }
  if abs(f_x) < 3.6 && abs(f_z) < 3.6 { return "Oak Floor Door Knoll"; }
  if distance(vec2(f_x, f_z), vec2(15.5, 11.5)) < 8.5 { return "Whispering Willow Brook"; }
  if distance(vec2(f_x, f_z), vec2(-16.0, -13.0)) < 7.0 { return "Ancient Fairy Stone Ring"; }
  if sqrt(f_x * f_x + f_z * f_z) > 19.5 { return "Woodland Edge Grove"; }
  return "Wildflower Clover Meadow";
}

// Analytical terrain surface outside subterranean burrow shaft
fn analytic_meadow_raw(in f_x, in f_z, out f_path_w) -> f64 {
  f_r = sqrt(f_x * f_x + f_z * f_z);
  f_ang = atan2(f_z, f_x);

  // Rolling emerald meadow hills + gentle wooded outer rim rise
  f_h = 1.05
      + 0.42 * sin(f_x * 0.085 + 0.4) * cos(f_z * 0.080 - 0.3)
      + 0.24 * sin(f_x * 0.17 - f_z * 0.14)
      + 0.12 * cos(f_x * 0.28 + f_z * 0.24);
  f_rim = smoothstep(19.0, 36.0, f_r);
  f_h = f_h + f_rim * (1.85 + 0.55 * sin(f_ang * 3.0 + 0.8));

  // Level Burrow Mound covering entire underground room footprint [-5.6..5.6] x [-6.9..2.5]
  // with flat top y = 2.00 at trapdoor knoll (0,0) so burrow ceiling NEVER pokes above meadow grass!
  f_mound_dx = max(abs(f_x) - 5.2, 0.0);
  f_mound_dz = max(max(-f_z - 6.6, f_z - 2.2), 0.0);
  f_mound_d = sqrt(f_mound_dx * f_mound_dx + f_mound_dz * f_mound_dz);
  f_mound_w = 1.0 - smoothstep(0.0, 4.2, f_mound_d);
  f_h = max(f_h, mix(f_h, 1.78, f_mound_w));
  f_knoll = exp(-(f_x * f_x + f_z * f_z) / 14.5);
  f_flat = smoothstep(3.6, 1.4, f_r);
  f_h = mix(f_h, 2.00, clamp(f_knoll * 1.15, 0.0, 0.96));
  f_h = mix(f_h, 2.00, f_flat);

  // Carve Sparkling Meadow Brook & Lily Pond basin at (15.5, 11.5)
  f_dx_b = (f_x - 15.5) + sin(f_z * 0.22) * 1.6;
  f_dz_b = f_z - 11.5;
  f_pond_r = sqrt(f_dx_b * f_dx_b * 0.72 + f_dz_b * f_dz_b);
  f_pond_dep = exp(-(f_pond_r * f_pond_r) / 34.0) * 1.95;
  f_h = f_h - f_pond_dep;
  if f_mound_d < 0.8 { f_h = max(f_h, 1.72); }

  f_path_w = 0.0;
  return f_h;
}

fn bake_meadow_terrain(out l_terr, out f_comp_x) -> void {
  l_terr.clear();
  for i_k in 0..262144 { l_terr.push(0.0); }

  // T-Spline Winding Cobblestone Fairy Path: Door South Threshold -> South Meadow -> Brook -> Fairy Ring
  l_cp[40] = [];
  l_cp.push(0.0);   l_cp.push(1.8);    // 0: South of trapdoor stone collar
  l_cp.push(3.5);   l_cp.push(6.5);    // 1
  l_cp.push(8.5);   l_cp.push(9.5);    // 2: Approaching brook
  l_cp.push(11.5);  l_cp.push(3.5);    // 3: East flower bank
  l_cp.push(7.5);   l_cp.push(-6.5);   // 4: NE wildflowers
  l_cp.push(-2.5);  l_cp.push(-11.0);  // 5: North glade
  l_cp.push(-12.5); l_cp.push(-11.0);  // 6: Fairy stone ring edge
  l_cp.push(-14.5); l_cp.push(-3.5);   // 7: West tulip drift
  l_cp.push(-8.0);  l_cp.push(2.8);    // 8
  l_cp.push(-2.6);  l_cp.push(3.4);    // 9: Loop cleanly back onto stone path

  l_px[180] = [];
  l_pz[180] = [];
  i_sp = 0; i_s = 0; i_np = 0;
  f_u = 0.0;
  w_p0 = vec3(0.0, 0.0, 0.0); w_p1 = w_p0; w_p2 = w_p0; w_p3 = w_p0; w_pt = w_p0;
  v_bw = vec4(0.0, 0.0, 0.0, 0.0);
  for i_sp in 0..10 {
    i_0 = ((i_sp - 1 + 10) % 10) * 2;
    i_1 = i_sp * 2;
    i_2 = ((i_sp + 1) % 10) * 2;
    i_3 = ((i_sp + 2) % 10) * 2;
    w_p0 = vec3(l_cp[i_0], 0.0, l_cp[i_0 + 1]);
    w_p1 = vec3(l_cp[i_1], 0.0, l_cp[i_1 + 1]);
    w_p2 = vec3(l_cp[i_2], 0.0, l_cp[i_2 + 1]);
    w_p3 = vec3(l_cp[i_3], 0.0, l_cp[i_3 + 1]);
    for i_s in 0..16 {
      f_u = float(i_s) / 16.0;
      v_bw = ts.tspline_hyperfocal_weights(in f_u, in 0.35, in 0.90, in 0.25);
      w_pt = ts.tspline_eval3(in w_p0, in w_p1, in w_p2, in w_p3, in v_bw);
      l_px.push(w_pt.x);
      l_pz.push(w_pt.z);
      i_np += 1;
    }
  }
  f_comp_x = ts.tspline_compress_ratio(in 10, in i_np, in 16);

  // Sample 256x256 heightfield [-44..+44] with path distance blending
  i_z = 0; i_x = 0; i_p = 0; i_idx = 0;
  f_x = 0.0; f_z = 0.0; f_pdum = 0.0; f_h = 0.0;
  f_best_d2 = 999.0; f_dx = 0.0; f_dz = 0.0; f_d2 = 0.0; f_pw = 0.0;
  f_step = 88.0 / 255.0;

  for i_z in 0..256 {
    f_z = -44.0 + float(i_z) * f_step;
    for i_x in 0..256 {
      f_x = -44.0 + float(i_x) * f_step;
      f_h = analytic_meadow_raw(in f_x, in f_z, out f_pdum);
      f_best_d2 = 999.0;
      for i_p in 0..i_np {
        f_dx = f_x - l_px[i_p];
        f_dz = f_z - l_pz[i_p];
        f_d2 = f_dx * f_dx + f_dz * f_dz;
        if f_d2 < f_best_d2 { f_best_d2 = f_d2; }
      }
      f_pw = 1.0 - smoothstep(0.55, 1.15, sqrt(f_best_d2));
      if abs(f_x) < 1.12 && f_z > 1.25 && f_z < 2.35 { f_pw = max(f_pw, 0.85); }
      if abs(f_x) > 1.38 && abs(f_z) < 1.4 { f_pw = 0.0; }
      f_h = mix(f_h, f_h + 0.02, f_pw);
      i_idx = (i_z * 256 + i_x) * 4;
      l_terr[i_idx] = f_h;
      l_terr[i_idx + 3] = f_pw;
    }
  }

  // Finite-difference normals for silky terrain shading
  i_xm = 0; i_xp = 0; i_zm = 0; i_zp = 0;
  f_hl = 0.0; f_hr = 0.0; f_hd = 0.0; f_hu = 0.0; f_inv2s = 0.5 / f_step;
  for i_z in 0..256 {
    i_zm = int(max(i_z - 1, 0));
    i_zp = int(min(i_z + 1, 255));
    for i_x in 0..256 {
      i_xm = int(max(i_x - 1, 0));
      i_xp = int(min(i_x + 1, 255));
      f_hl = l_terr[(i_z * 256 + i_xm) * 4];
      f_hr = l_terr[(i_z * 256 + i_xp) * 4];
      f_hd = l_terr[(i_zm * 256 + i_x) * 4];
      f_hu = l_terr[(i_zp * 256 + i_x) * 4];
      i_idx = (i_z * 256 + i_x) * 4;
      l_terr[i_idx + 1] = (f_hl - f_hr) * f_inv2s;
      l_terr[i_idx + 2] = (f_hd - f_hu) * f_inv2s;
    }
  }
}

fn sample_terr_height(in l_terr, in f_x, in f_z) -> f64 {
  f_inv_s = 255.0 / 88.0;
  f_gx = clamp((f_x + 44.0) * f_inv_s, 0.0, 254.99);
  f_gz = clamp((f_z + 44.0) * f_inv_s, 0.0, 254.99);
  i_x0 = int(floor(f_gx)); i_z0 = int(floor(f_gz));
  f_fx = f_gx - float(i_x0); f_fz = f_gz - float(i_z0);
  i_i00 = (i_z0 * 256 + i_x0) * 4;
  return mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 1024], l_terr[i_i00 + 1028], f_fx), f_fz);
}

fn sample_terr_normal(in l_terr, in f_x, in f_z) -> vec3 {
  f_inv_s = 255.0 / 88.0;
  f_gx = clamp((f_x + 44.0) * f_inv_s, 0.0, 254.99);
  f_gz = clamp((f_z + 44.0) * f_inv_s, 0.0, 254.99);
  i_x0 = int(floor(f_gx)); i_z0 = int(floor(f_gz));
  f_fx = f_gx - float(i_x0); f_fz = f_gz - float(i_z0);
  i_i00 = (i_z0 * 256 + i_x0) * 4;
  f_nx = mix(mix(l_terr[i_i00 + 1], l_terr[i_i00 + 5], f_fx), mix(l_terr[i_i00 + 1025], l_terr[i_i00 + 1029], f_fx), f_fz);
  f_nz = mix(mix(l_terr[i_i00 + 2], l_terr[i_i00 + 6], f_fx), mix(l_terr[i_i00 + 1026], l_terr[i_i00 + 1030], f_fx), f_fz);
  w_n = vec3(f_nx, sqrt(max(1.0 - f_nx * f_nx - f_nz * f_nz, 0.05)), f_nz);
  return select(dot(w_n, w_n) > 1e-10, normalize(w_n), vec3(0.0, 1.0, 0.0));
}

// Dual-realm walkable floor height: Meadow <-> Open Trapdoor <-> 8-Step Stairs <-> Underground Burrow Floor
fn walk_floor_height(in l_terr, in f_x, in f_y_cur, in f_z, in f_door_open, out b_inside) -> f64 {
  b_inside = false;
  b_door_is_open = f_door_open > 0.55;
  b_in_hole_xz = abs(f_x) <= 0.98 && abs(f_z) <= 0.98;
  b_in_stair_corridor = abs(f_x) <= 0.96 && f_z >= -2.28 && f_z <= 1.04;
  b_in_room = abs(f_x) <= 5.32 && f_z >= -6.72 && f_z <= 2.32;

  // Descending / Ascending Stairs inside shaft & stairwell corridor
  if b_in_stair_corridor && (f_y_cur < 1.65 || (b_door_is_open && b_in_hole_xz)) {
    f_t_stair = clamp((1.00 - f_z) / 3.25, 0.0, 1.0);
    f_ramp = 1.98 - f_t_stair * 4.63;
    if f_y_cur < f_ramp + 1.25 {
      b_inside = true;
      return f_ramp;
    }
  }

  // Solid Underground Room Floor (y = -2.65)
  if b_in_room && f_y_cur < 0.75 {
    b_inside = true;
    return -2.65;
  }

  // Outdoor surface above burrow ceiling (including walking over CLOSED trapdoor!)
  if b_in_hole_xz && !b_door_is_open {
    return 2.06;
  }
  return sample_terr_height(in l_terr, in f_x, in f_z);
}

fn resolve_player_collisions(in f_y, in f_door_open, in b_inside, inout f_x, inout f_z, in f_rad) -> void {
  if b_inside || f_y < 1.15 {
    // Underground Room Solid Stone Walls & Furniture
    if f_x < -5.28 + f_rad { f_x = -5.28 + f_rad; }
    if f_x > 5.28 - f_rad { f_x = 5.28 - f_rad; }
    if f_z < -6.68 + f_rad { f_z = -6.68 + f_rad; }
    if f_z > 2.28 - f_rad { f_z = 2.28 - f_rad; }
    // If climbing into shaft above ceiling level, stay within trapdoor stone frame
    if f_y > 0.65 {
      if f_x < -0.96 + f_rad { f_x = -0.96 + f_rad; }
      if f_x > 0.96 - f_rad { f_x = 0.96 - f_rad; }
      if f_z < -0.96 + f_rad { f_z = -0.96 + f_rad; }
      if f_z > 0.96 - f_rad { f_z = 0.96 - f_rad; }
    } else {
      // Cozy Furniture Colliders (Hearth, Pot of Gold, Table, Workbench, Bed)
      ph.push_obb_2d(inout f_x, inout f_z, in -4.75, in -3.50, in 1.0, in 0.0, in 0.68, in 1.05, in f_rad);
      ph.push_circle_2d(inout f_x, inout f_z, in -3.55, in -5.25, in 0.56 + f_rad);
      ph.push_obb_2d(inout f_x, inout f_z, in 4.25, in -4.60, in 1.0, in 0.0, in 0.72, in 1.12, in f_rad);
      ph.push_circle_2d(inout f_x, inout f_z, in 2.35, in -2.10, in 0.78 + f_rad);
      ph.push_obb_2d(inout f_x, inout f_z, in 3.90, in -0.35, in 1.0, in 0.0, in 1.15, in 0.82, in f_rad);
      ph.push_obb_2d(inout f_x, inout f_z, in -1.10, in -6.10, in 1.0, in 0.0, in 1.05, in 0.45, in f_rad);
    }
    return;
  }

  // Outdoors Meadow World Bounds & Edge Tree Trunks + Fairy Stones + Collar Rim
  if f_x < -36.5 { f_x = -36.5; }
  if f_x > 36.5 { f_x = 36.5; }
  if f_z < -36.5 { f_z = -36.5; }
  if f_z > 36.5 { f_z = 36.5; }
  if f_door_open > 0.55 {
    // Prevent walking sideways into stone curb when standing beside open trapdoor edge (enter via south stair end)
    if abs(f_x) > 0.96 && abs(f_x) < 1.38 && abs(f_z) < 1.38 {
      f_x = select(f_x >= 0.0, 1.38 + f_rad, -1.38 - f_rad);
    }
  }
  // Collide cleanly with the 26 edge tree trunks & 2 willow trunks near brook
  i_t = 0; f_ang = 0.0; f_rad_t = 24.0; f_tx = 0.0; f_tz = 0.0;
  for i_t in 0..24 {
    f_ang = float(i_t) * 0.26179939 + 0.14;
    if abs(f_ang - 1.57) > 0.35 {
      f_rad_t = 22.5 + float(i_t % 3) * 3.8 + sin(f_ang * 5.0) * 1.6;
      f_tx = cos(f_ang) * f_rad_t;
      f_tz = sin(f_ang) * f_rad_t;
      ph.push_circle_2d(inout f_x, inout f_z, in f_tx, in f_tz, in 0.42 + f_rad);
    }
  }
  ph.push_circle_2d(inout f_x, inout f_z, in 11.2, in 14.8, in 0.48 + f_rad);
  ph.push_circle_2d(inout f_x, inout f_z, in 20.8, in 7.8, in 0.48 + f_rad);
}

// ---------------------------------------------------------------------------
// 2. Sculpted 3D SDF Library: Articulated Dancing Leprechaun, Trees, Flowers, Burrow Furniture
// ---------------------------------------------------------------------------

fn rot_y_vec(in w_p, in f_ang) -> vec3 {
  f_c = cos(f_ang); f_s = sin(f_ang);
  return vec3(f_c * w_p.x - f_s * w_p.z, w_p.y, f_s * w_p.x + f_c * w_p.z);
}

// Hero Articulated 3D Leprechaun (~1.18m tall with hat)
fn eval_leprechaun_sdf(
  in w_q, in f_time, in f_gait, in f_spd, in f_dance, in f_celebrate,
  in f_hyaw, in f_squash,
  out f_sub
) -> f64 {
  // f_sub: 0=emerald_coat, 1=skin, 2=ginger_beard, 3=gold_buckle, 4=black_leather, 5=cream_stripe, 6=top_hat, 7=lucky_clover
  f_sub = 0.0;
  f_run_t = clamp(f_spd / 5.0, 0.0, 1.0);
  f_is_d1 = select(f_dance > 0.5 && f_dance < 1.5, 1.0, 0.0);
  f_is_d2 = select(f_dance > 1.5 && f_dance < 2.5, 1.0, 0.0);
  f_is_d3 = select(f_dance > 2.5, 1.0, 0.0);
  f_dancing = select(f_dance > 0.5, 1.0, 0.0);

  // Rhythmic bounce, heel-click leap hop, and shoulder sways
  f_jig_t = f_time * 9.5;
  f_bounce = select(
    f_dancing > 0.5,
    abs(sin(f_jig_t)) * 0.055 * (1.0 - f_is_d3) + max(sin(f_time * 6.2), 0.0) * 0.14 * f_is_d3,
    abs(sin(f_gait)) * 0.032 * f_run_t + 0.012 * sin(f_time * 2.5)
  );
  f_squash_x = 1.0 + f_squash * 0.16;
  f_squash_y = max(1.0 - f_squash * 0.22, 0.72);
  f_tilt_body = sin(f_jig_t * 0.5) * 0.14 * f_is_d1 + f_run_t * 0.12;

  // Apply gentle jig sway / lean
  f_ct = cos(f_tilt_body); f_st = sin(f_tilt_body);
  w_p = vec3(
    (w_q.x * f_ct - (w_q.y - 0.35 - f_bounce) * f_st) / f_squash_x,
    ((w_q.x * f_st + (w_q.y - 0.35 - f_bounce) * f_ct) / f_squash_y) + 0.35,
    w_q.z / f_squash_x
  );

  // 1. Torso Coat, Coattails, Brass Buttons & Gold Belt Buckle
  f_torso = sdf.sd_capsule(in w_p, in vec3(0.0, 0.36, 0.0), in vec3(0.0, 0.61, 0.01), in 0.165);
  f_vest = ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(0.0, 0.49, 0.03), in vec3(0.145, 0.14, 0.135), in 1.35, in 0.42);
  f_tail_l = sdf.sd_round_box(in w_p - vec3(-0.08, 0.29, -0.09), in vec3(0.075, 0.11, 0.045), in 0.025);
  f_tail_r = sdf.sd_round_box(in w_p - vec3(0.08, 0.29, -0.09), in vec3(0.075, 0.11, 0.045), in 0.025);
  f_coat = sdf.smin_poly(in min(f_torso, f_vest), in min(f_tail_l, f_tail_r), in 0.05);

  f_belt = sdf.sd_capped_cyl(in w_p - vec3(0.0, 0.37, 0.0), in 0.172, in 0.034);
  f_buckle = sdf.sd_round_box(in w_p - vec3(0.0, 0.37, 0.165), in vec3(0.052, 0.040, 0.020), in 0.008);
  f_btn1 = length(w_p - vec3(0.0, 0.54, 0.155)) - 0.018;
  f_btn2 = length(w_p - vec3(0.0, 0.45, 0.162)) - 0.018;
  f_buttons = min(f_buckle, min(f_btn1, f_btn2));

  // Cream collar & waistcoat trim
  f_collar = sdf.sd_capped_cyl(in w_p - vec3(0.0, 0.625, 0.01), in 0.112, in 0.024);

  // 2. Expressive Head, Rosy Cheeks, Sculpted Ginger Beard, Smiling Mustache & Top Hat
  w_hd_rel = w_p - vec3(0.0, 0.76, 0.01);
  f_hd_ang = f_hyaw + sin(f_time * 3.8) * 0.14 * f_dancing;
  w_hd = rot_y_vec(in w_hd_rel, in f_hd_ang);
  f_head = ts.tspline_hyperfocal_lobe_sdf(in w_hd, in vec3(0.135, 0.145, 0.138), in 1.35, in 0.42);
  f_nose = ts.tspline_hyperfocal_lobe_sdf(in w_hd - vec3(0.0, 0.0, 0.138), in vec3(0.036, 0.032, 0.042), in 1.35, in 0.42);
  f_ear_l = ts.tspline_hyperfocal_lobe_sdf(in w_hd - vec3(-0.142, 0.01, -0.01), in vec3(0.025, 0.045, 0.022), in 1.35, in 0.42);
  f_ear_r = ts.tspline_hyperfocal_lobe_sdf(in w_hd - vec3(0.142, 0.01, -0.01), in vec3(0.025, 0.045, 0.022), in 1.35, in 0.42);
  f_skin_head = sdf.smin_poly(in f_head, in min(f_nose, min(f_ear_l, f_ear_r)), in 0.024);

  // Full sculpted fiery ginger beard encircling jaw + curled mustache + sideburns
  f_bd_c = ts.tspline_hyperfocal_lobe_sdf(in w_hd - vec3(0.0, -0.085, 0.085), in vec3(0.115, 0.095, 0.082), in 1.35, in 0.42);
  f_bd_l = length(w_hd - vec3(-0.105, -0.055, 0.055)) - 0.068;
  f_bd_r = length(w_hd - vec3(0.105, -0.055, 0.055)) - 0.068;
  f_must_l = ts.tspline_hyperfocal_lobe_sdf(in w_hd - vec3(-0.045, -0.028, 0.132), in vec3(0.048, 0.024, 0.028), in 1.35, in 0.42);
  f_must_r = ts.tspline_hyperfocal_lobe_sdf(in w_hd - vec3(0.045, -0.028, 0.132), in vec3(0.048, 0.024, 0.028), in 1.35, in 0.42);
  f_beard = sdf.smin_poly(in f_bd_c, in min(f_bd_l, min(f_bd_r, min(f_must_l, f_must_r))), in 0.028);

  // Tall Buckled Leprechaun Top Hat (bouncy rim + flared crown + black leather band + gold buckle + clover!)
  f_hat_y = 0.14 + 0.022 * abs(sin(f_jig_t)) * f_dancing + f_celebrate * 0.06;
  w_hat = w_hd - vec3(0.0, f_hat_y, -0.01);
  f_brim = sdf.sd_capped_cyl(in w_hat - vec3(0.0, -0.02, 0.0), in 0.235, in 0.020);
  f_crown_y = clamp(w_hat.y - 0.11, -0.14, 0.14);
  f_crown_r = 0.125 + max(w_hat.y, 0.0) * 0.14;
  f_crown = length(vec2(w_hat.x, w_hat.z)) - f_crown_r;
  f_crown = max(f_crown, abs(w_hat.y - 0.13) - 0.14);
  f_hat_main = sdf.smin_poly(in f_brim, in f_crown, in 0.015);
  f_hat_band = sdf.sd_capped_cyl(in w_hat - vec3(0.0, 0.022, 0.0), in 0.134, in 0.024);
  f_hat_buckle = sdf.sd_round_box(in w_hat - vec3(0.0, 0.024, 0.132), in vec3(0.040, 0.032, 0.016), in 0.006);
  f_clv_a = length(w_hat - vec3(0.115, 0.060, 0.075)) - 0.025;
  f_clv_b = length(w_hat - vec3(0.142, 0.088, 0.065)) - 0.025;
  f_hat_clover = min(f_clv_a, f_clv_b);

  // 3. Dynamic Arms (Walking Swing / Jig Hands-on-Hips / Reel Outstretched / Celebrate)
  f_arm_sw_l = sin(f_gait) * 0.18 * f_run_t + sin(f_jig_t) * 0.16 * f_is_d1;
  f_arm_sw_r = -sin(f_gait) * 0.18 * f_run_t - sin(f_jig_t) * 0.16 * f_is_d1;
  f_arm_up_l = 0.18 * f_is_d2 + 0.24 * max(sin(f_time * 6.2), 0.0) * f_is_d3 + 0.26 * f_celebrate;
  f_arm_up_r = 0.18 * f_is_d2 + 0.24 * max(sin(f_time * 6.2), 0.0) * f_is_d3 + 0.26 * f_celebrate;
  f_arm_out = 0.16 * f_is_d2 + 0.14 * f_is_d3 + 0.12 * f_celebrate;

  w_el_l = vec3(-0.22 - f_arm_out * 0.45, 0.44 + f_arm_up_l * 0.7, 0.03 + f_arm_sw_l * 0.6);
  w_hd_l = vec3(-0.20 - f_arm_out, 0.34 + f_arm_up_l * 1.1, 0.09 + f_arm_sw_l);
  w_el_r = vec3(0.22 + f_arm_out * 0.45, 0.44 + f_arm_up_r * 0.7, 0.03 + f_arm_sw_r * 0.6);
  w_hd_r = vec3(0.20 + f_arm_out, 0.34 + f_arm_up_r * 1.1, 0.09 + f_arm_sw_r);

  f_arms = min(
    sdf.sd_capsule(in w_p, in vec3(-0.155, 0.56, 0.0), in w_el_l, in 0.048),
    sdf.sd_capsule(in w_p, in vec3(0.155, 0.56, 0.0), in w_el_r, in 0.048)
  );
  f_arms = min(f_arms, min(
    sdf.sd_capsule(in w_p, in w_el_l, in w_hd_l, in 0.042),
    sdf.sd_capsule(in w_p, in w_el_r, in w_hd_r, in 0.042)
  ));
  f_hands = min(length(w_p - w_hd_l) - 0.045, length(w_p - w_hd_r) - 0.045);

  // 4. Bipedal Legs, Striped Stockings & Buckled Cobbler Shoes (High Irish Jig Knee Kicks!)
  f_kick_l = max(sin(f_jig_t), 0.0) * 0.16 * f_is_d1 + sin(f_gait) * 0.16 * f_run_t;
  f_kick_r = max(-sin(f_jig_t), 0.0) * 0.16 * f_is_d1 - sin(f_gait) * 0.16 * f_run_t;
  f_lift_l = max(sin(f_jig_t), 0.0) * 0.14 * f_is_d1 + max(sin(f_gait), 0.0) * 0.08 * f_run_t + 0.08 * f_is_d2 * max(cos(f_jig_t), 0.0);
  f_lift_r = max(-sin(f_jig_t), 0.0) * 0.14 * f_is_d1 + max(-sin(f_gait), 0.0) * 0.08 * f_run_t + 0.08 * f_is_d2 * max(-cos(f_jig_t), 0.0);
  f_click_x = select(f_is_d3 > 0.5, 0.065 * abs(sin(f_time * 6.2)), 0.085);

  w_ft_l = vec3(-f_click_x, 0.055 + f_lift_l, 0.02 + f_kick_l);
  w_ft_r = vec3(f_click_x, 0.055 + f_lift_r, 0.02 + f_kick_r);
  w_kn_l = vec3(-f_click_x * 0.95, 0.21 + f_lift_l * 0.65, 0.04 + f_kick_l * 0.65);
  w_kn_r = vec3(f_click_x * 0.95, 0.21 + f_lift_r * 0.65, 0.04 + f_kick_r * 0.65);

  f_breeches = min(
    sdf.sd_capsule(in w_p, in vec3(-0.08, 0.34, 0.0), in w_kn_l, in 0.062),
    sdf.sd_capsule(in w_p, in vec3(0.08, 0.34, 0.0), in w_kn_r, in 0.062)
  );
  f_stockings = min(
    sdf.sd_capsule(in w_p, in w_kn_l, in w_ft_l, in 0.046),
    sdf.sd_capsule(in w_p, in w_kn_r, in w_ft_r, in 0.046)
  );
  f_shoe_l = sdf.sd_round_box(in w_p - (w_ft_l + vec3(0.0, -0.02, 0.042)), in vec3(0.050, 0.036, 0.082), in 0.015);
  f_shoe_r = sdf.sd_round_box(in w_p - (w_ft_r + vec3(0.0, -0.02, 0.042)), in vec3(0.050, 0.036, 0.082), in 0.015);
  f_shoes = min(f_shoe_l, f_shoe_r);
  f_shoe_bkl = min(
    sdf.sd_round_box(in w_p - (w_ft_l + vec3(0.0, 0.018, 0.055)), in vec3(0.028, 0.016, 0.012), in 0.004),
    sdf.sd_round_box(in w_p - (w_ft_r + vec3(0.0, 0.018, 0.055)), in vec3(0.028, 0.016, 0.012), in 0.004)
  );

  // Compose & classify material sub-ID cleanly
  f_d_coat = min(sdf.smin_poly(in f_coat, in f_arms, in 0.035), f_breeches);
  f_d_skin = min(f_skin_head, f_hands);
  f_d_gold = min(f_buttons, min(f_hat_buckle, f_shoe_bkl));
  f_d_leather = min(f_belt, min(f_hat_band, f_shoes));
  f_d_cream = min(f_collar, f_stockings);

  f_best = f_d_coat; f_sub = 0.0;
  if f_d_skin < f_best { f_best = f_d_skin; f_sub = 1.0; }
  if f_beard < f_best { f_best = f_beard; f_sub = 2.0; }
  if f_d_gold < f_best { f_best = f_d_gold; f_sub = 3.0; }
  if f_d_leather < f_best { f_best = f_d_leather; f_sub = 4.0; }
  if f_d_cream < f_best { f_best = f_d_cream; f_sub = 5.0; }
  if f_hat_main < f_best { f_best = f_hat_main; f_sub = 6.0; }
  if f_hat_clover < f_best { f_best = f_hat_clover; f_sub = 7.0; }
  return f_best;
}

// 4 Distinct Edge Tree Species (f_kind = 2.0; f_aux0 = 0 Oak, 1 Silver Birch, 2 Weeping Willow, 3 Blossom/Pine)
fn eval_tree_sdf(in w_q, in f_species, in f_seed, in f_time, out f_sub) -> f64 {
  f_sw = sin(f_time * 1.45 + f_seed * 2.1 + w_q.y * 0.5) * 0.075 * smoothstep(0.4, 3.8, w_q.y);
  w_p = vec3(w_q.x - f_sw, w_q.y, w_q.z - f_sw * 0.55);
  f_sub = 0.0;

  if f_species < 0.5 {
    // 0: Gnarled Meadow Oak
    f_tr = sdf.sd_round_cone(in vec3(w_q.x, w_q.y - 0.1, w_q.z), in 0.42, in 0.24, in 2.15);
    f_br1 = sdf.sd_capsule(in w_p, in vec3(0.0, 1.7, 0.0), in vec3(0.85, 2.55, 0.3), in 0.14);
    f_br2 = sdf.sd_capsule(in w_p, in vec3(0.0, 1.75, 0.0), in vec3(-0.78, 2.48, -0.35), in 0.14);
    f_wood = min(f_tr, min(f_br1, f_br2));
    f_c0 = length(w_p - vec3(0.0, 3.05, 0.0)) - 1.52;
    f_c1 = length(w_p - vec3(0.95, 2.65, 0.35)) - 1.05;
    f_c2 = length(w_p - vec3(-0.88, 2.58, -0.42)) - 1.08;
    f_c3 = length(w_p - vec3(0.15, 2.75, -0.82)) - 0.96;
    f_fol = min(min(f_c0, f_c1), min(f_c2, f_c3));
    if f_fol < f_wood { f_sub = 1.0; return f_fol; }
    return f_wood;
  } else if f_species < 1.5 {
    // 1: Slender Silver Birch
    f_tr = sdf.sd_capsule(in w_p, in vec3(0.0, 0.0, 0.0), in vec3(0.14, 3.25, 0.08), in 0.16);
    f_c0 = ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(0.15, 3.15, 0.05), in vec3(1.10, 1.48, 1.10), in 1.35, in 0.44);
    f_c1 = ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(-0.48, 2.65, -0.35), in vec3(0.84, 1.05, 0.84), in 1.35, in 0.44);
    f_fol = sdf.smin_poly(in f_c0, in f_c1, in 0.25);
    if f_fol < f_tr { f_sub = 1.0; return f_fol; }
    return f_tr;
  } else if f_species < 2.5 {
    // 2: Weeping Meadow Willow near Brook
    f_tr = sdf.sd_capsule(in w_p, in vec3(0.0, 0.0, 0.0), in vec3(-0.22, 2.35, 0.15), in 0.30);
    f_br1 = sdf.sd_capsule(in w_p, in vec3(-0.20, 2.25, 0.12), in vec3(0.65, 2.75, -0.25), in 0.15);
    f_wood = min(f_tr, f_br1);
    f_dome = ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(0.05, 2.95, 0.0), in vec3(1.68, 0.92, 1.68), in 1.35, in 0.44);
    f_curt = sdf.sd_capped_cyl(in w_p - vec3(0.05, 1.95, 0.0), in 1.55, in 1.02);
    f_curt = max(f_curt, -(length(vec2(w_p.x - 0.05, w_p.z)) - 1.10));
    f_curt = f_curt + 0.08 * sin(atan2(w_p.z, w_p.x) * 10.0 + w_p.y * 1.4);
    f_fol = min(f_dome, f_curt);
    if f_fol < f_wood { f_sub = 1.0; return f_fol; }
    return f_wood;
  } else {
    // 3: Blossoming Wild Hawthorne & Conifer Mix
    f_tr = sdf.sd_round_cone(in w_q, in 0.24, in 0.10, in 2.60);
    f_c0 = sdf.sd_round_cone(in w_p - vec3(0.0, 1.15, 0.0), in 1.25, in 0.25, in 1.45);
    f_c1 = sdf.sd_round_cone(in w_p - vec3(0.0, 2.15, 0.0), in 0.98, in 0.18, in 1.35);
    f_c2 = sdf.sd_round_cone(in w_p - vec3(0.0, 3.05, 0.0), in 0.66, in 0.08, in 1.15);
    f_fol = min(f_c0, min(f_c1, f_c2));
    if f_fol < f_tr { f_sub = 1.0; return f_fol; }
    return f_tr;
  }
}

// Hero 3D Meadow Flower Clusters & Collectible Golden 4-Leaf Clovers (f_kind = 3.0)
fn eval_flower_3d_sdf(in w_q, in f_ftype, in f_seed, in f_time, out f_sub) -> f64 {
  f_sw = sin(f_time * 2.4 + f_seed * 1.7) * 0.045 * smoothstep(0.05, 0.50, w_q.y);
  w_p = vec3(w_q.x - f_sw, w_q.y, w_q.z - f_sw * 0.7);
  f_sub = 0.0;

  if f_ftype > 2.5 {
    // Collectible Glowing Lucky Golden 4-Leaf Clover Spinning Slowly
    w_sp_rel = w_q - vec3(0.0, 0.28 + 0.06 * sin(f_time * 3.0 + f_seed), 0.0);
    f_sp_ang = f_time * 1.8 + f_seed;
    w_spin = rot_y_vec(in w_sp_rel, in f_sp_ang);
    f_stem = sdf.sd_capsule(in w_spin, in vec3(0.0, -0.24, 0.0), in vec3(0.0, 0.0, 0.0), in 0.024);
    f_l1 = length(vec3(w_spin.x - 0.10, w_spin.y * 2.4, w_spin.z)) - 0.095;
    f_l2 = length(vec3(w_spin.x + 0.10, w_spin.y * 2.4, w_spin.z)) - 0.095;
    f_l3 = length(vec3(w_spin.x, w_spin.y * 2.4, w_spin.z - 0.10)) - 0.095;
    f_l4 = length(vec3(w_spin.x, w_spin.y * 2.4, w_spin.z + 0.10)) - 0.095;
    f_leaves = min(min(f_l1, f_l2), min(f_l3, f_l4));
    if f_leaves < f_stem { f_sub = 2.0; return f_leaves; }
    return f_stem;
  }

  // Twin sculpted flower stalks + leaves + sculpted petal blossom heads
  f_s1 = sdf.sd_capsule(in w_p, in vec3(-0.08, 0.0, 0.02), in vec3(-0.09, 0.34, 0.04), in 0.022);
  f_s2 = sdf.sd_capsule(in w_p, in vec3(0.08, 0.0, -0.02), in vec3(0.10, 0.28, -0.04), in 0.020);
  f_leaf = ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(0.0, 0.06, 0.0), in vec3(0.14, 0.035, 0.09), in 1.35, in 0.42);
  f_stem = min(f_s1, min(f_s2, f_leaf));

  if f_ftype < 0.5 {
    // 0: Poppy / Rose Cup Blossoms
    f_b1 = length(vec3((w_p.x + 0.09) * 0.9, (w_p.y - 0.37) * 1.4, (w_p.z - 0.04) * 0.9)) - 0.095;
    f_b2 = length(vec3((w_p.x - 0.10) * 0.9, (w_p.y - 0.31) * 1.4, (w_p.z + 0.04) * 0.9)) - 0.082;
    f_blm = min(f_b1, f_b2);
    if f_blm < f_stem { f_sub = 1.0; return f_blm; }
    return f_stem;
  } else if f_ftype < 1.5 {
    // 1: Fluffy White Dandelion Seed Puffball / Oxeye Daisy Globe
    f_b1 = length(w_p - vec3(-0.09, 0.38, 0.04)) - 0.105;
    f_b2 = length(w_p - vec3(0.10, 0.31, -0.04)) - 0.085;
    f_blm = min(f_b1, f_b2);
    if f_blm < f_stem { f_sub = 1.0; return f_blm; }
    return f_stem;
  } else {
    // 2: Tall Foxglove / Lavender Blossom Spire
    f_b1 = sdf.sd_round_cone(in w_p - vec3(-0.08, 0.24, 0.02), in 0.085, in 0.028, in 0.24);
    f_b2 = sdf.sd_round_cone(in w_p - vec3(0.09, 0.20, -0.03), in 0.070, in 0.022, in 0.20);
    f_blm = min(f_b1, f_b2);
    if f_blm < f_stem { f_sub = 1.0; return f_blm; }
    return f_stem;
  }
}

// Cozy Underground Home 3D Furniture & Meadow Fairy Accents (f_kind = 4.0 interior, 5.0 fairy stones / butterflies)
fn eval_prop_sdf(in w_q, in f_kind, in f_aux0, in f_aux1, in f_time, out f_sub) -> f64 {
  f_sub = 0.0;
  if f_kind < 2.5 { return eval_tree_sdf(in w_q, in f_aux0, in f_aux1, in f_time, out f_sub); }
  if f_kind < 3.5 { return eval_flower_3d_sdf(in w_q, in f_aux0, in f_aux1, in f_time, out f_sub); }
  if f_kind < 4.5 {
    // Underground Furniture
    if f_aux0 < 0.5 {
      // 0: Stone Hearth Fireplace + Crackling Embers
      f_stone = sdf.sd_round_box(in w_q - vec3(0.0, 0.85, 0.0), in vec3(0.55, 0.90, 0.85), in 0.08);
      f_hollow = sdf.sd_round_box(in w_q - vec3(0.24, 0.42, 0.0), in vec3(0.40, 0.42, 0.52), in 0.05);
      f_h_body = max(f_stone, -f_hollow);
      f_ember = length(w_q - vec3(0.10, 0.20, 0.0)) - (0.24 + 0.03 * sin(f_time * 12.0));
      if f_ember < f_h_body { f_sub = 2.0; return f_ember; }
      return f_h_body;
    } else if f_aux0 < 1.5 {
      // 1: Brimming Cast-Iron Pot of Gold
      f_pot = max(length(w_q - vec3(0.0, 0.34, 0.0)) - 0.42, w_q.y - 0.52);
      f_rim = max(abs(length(vec2(w_q.x, w_q.z)) - 0.36) - 0.045, abs(w_q.y - 0.53) - 0.045);
      f_gold = ts.tspline_hyperfocal_lobe_sdf(in w_q - vec3(0.0, 0.52, 0.0), in vec3(0.32, 0.16, 0.32), in 1.35, in 0.42);
      f_iron = min(f_pot, f_rim);
      if f_gold < f_iron { f_sub = 1.0; return f_gold; }
      return f_iron;
    } else if f_aux0 < 2.5 {
      // 2: Oak Cobbler Workbench + Glowing Lantern
      f_top = sdf.sd_round_box(in w_q - vec3(0.0, 0.68, 0.0), in vec3(0.55, 0.06, 0.95), in 0.02);
      f_leg1 = sdf.sd_round_box(in w_q - vec3(-0.35, 0.34, -0.75), in vec3(0.08, 0.34, 0.08), in 0.01);
      f_leg2 = sdf.sd_round_box(in w_q - vec3(-0.35, 0.34, 0.75), in vec3(0.08, 0.34, 0.08), in 0.01);
      f_lamp = length(w_q - vec3(-0.15, 0.88, -0.55)) - 0.13;
      f_wood = min(f_top, min(f_leg1, f_leg2));
      if f_lamp < f_wood { f_sub = 2.0; return f_lamp; }
      return f_wood;
    } else if f_aux0 < 3.5 {
      // 3: Round Dining Table + Glowing Teapot Lamp
      f_tbl = min(sdf.sd_capped_cyl(in w_q - vec3(0.0, 0.60, 0.0), in 0.68, in 0.055), sdf.sd_capped_cyl(in w_q - vec3(0.0, 0.30, 0.0), in 0.14, in 0.30));
      f_cup = sdf.sd_capped_cyl(in w_q - vec3(0.0, 0.76, 0.0), in 0.14, in 0.12);
      if f_cup < f_tbl { f_sub = 1.0; return f_cup; }
      return f_tbl;
    } else if f_aux0 < 4.5 {
      // 4: Cozy Patchwork Bunk Bed
      f_frm = sdf.sd_round_box(in w_q - vec3(0.0, 0.28, 0.0), in vec3(0.95, 0.24, 0.62), in 0.04);
      f_quilt = sdf.sd_round_box(in w_q - vec3(-0.10, 0.44, 0.0), in vec3(0.72, 0.16, 0.56), in 0.08);
      if f_quilt < f_frm { f_sub = 1.0; return f_quilt; }
      return f_frm;
    } else {
      // 5: Glowing Mushroom Wall Sconce / Moss Bookshelf
      f_sh = length(vec3(w_q.x, (w_q.y - 0.12) * 1.4, w_q.z)) - 0.22;
      f_sub = 2.0;
      return f_sh;
    }
  }
  // f_kind == 5.0 -> 0=Mossy Fairy Standing Stone, 1=Fluttering Meadow Butterfly / Firefly
  if f_aux0 < 0.5 {
    return sdf.sd_round_box(in w_q - vec3(0.0, 0.72, 0.0), in vec3(0.38, 0.86, 0.32), in 0.10);
  }
  f_flap = abs(sin(f_time * 14.0 + f_aux1)) * 0.06;
  f_wl = length(vec3((w_q.x + 0.08) * 1.1, (w_q.y - f_flap) * 4.5, w_q.z * 0.9)) - 0.095;
  f_wr = length(vec3((w_q.x - 0.08) * 1.1, (w_q.y - f_flap) * 4.5, w_q.z * 0.9)) - 0.095;
  f_sub = 2.0;
  return min(f_wl, f_wr);
}

fn eval_any_obj_sdf(
  in w_q, in f_okind, in f_oaux0, in f_oaux1, in f_time,
  in f_gait, in f_spd, in f_dance, in f_celeb, in f_hyaw, in f_squash,
  out f_sub
) -> f64 {
  if f_okind < 0.5 {
    // Bounding sphere centered at +0.58m waist so tall buckled top hat (1.17m) NEVER clips!
    return eval_leprechaun_sdf(in w_q + vec3(0.0, 0.58, 0.0), in f_time, in f_gait, in f_spd, in f_dance, in f_celeb, in f_hyaw, in f_squash, out f_sub);
  }
  if f_okind < 2.5 {
    // Tree bounding sphere centered at +2.0m so tall canopy crowns NEVER clip!
    return eval_prop_sdf(in w_q + vec3(0.0, 2.00, 0.0), in f_okind, in f_oaux0, in f_oaux1, in f_time, out f_sub);
  }
  return eval_prop_sdf(in w_q, in f_okind, in f_oaux0, in f_oaux1, in f_time, out f_sub);
}

// ---------------------------------------------------------------------------
// 3. Analytic Subterranean Burrow + Hinged Oak Floor Door + 8-Step Staircase
// ---------------------------------------------------------------------------

fn ray_aabb_hit(
  in w_ro, in w_inv, in w_bmin, in w_bmax,
  inout f_best_t, out w_n_out
) -> bool {
  w_t0 = (w_bmin - w_ro) * w_inv;
  w_t1 = (w_bmax - w_ro) * w_inv;
  w_tmin = min(w_t0, w_t1);
  w_tmax = max(w_t0, w_t1);
  f_t_enter = max(max(w_tmin.x, w_tmin.y), w_tmin.z);
  f_t_exit = min(min(w_tmax.x, w_tmax.y), w_tmax.z);
  if f_t_exit > max(f_t_enter, 0.02) && f_t_enter < f_best_t {
    f_best_t = f_t_enter;
    if w_tmin.y >= w_tmin.x && w_tmin.y >= w_tmin.z {
      w_n_out = vec3(0.0, select(w_inv.y < 0.0, 1.0, -1.0), 0.0);
    } else if w_tmin.x >= w_tmin.z {
      w_n_out = vec3(select(w_inv.x < 0.0, 1.0, -1.0), 0.0, 0.0);
    } else {
      w_n_out = vec3(0.0, 0.0, select(w_inv.z < 0.0, 1.0, -1.0));
    }
    return true;
  }
  w_n_out = vec3(0.0, 1.0, 0.0);
  return false;
}

fn eval_burrow_arch(
  in w_ro, in w_rd, in w_inv, in f_door_ang,
  inout f_best_t, out w_best_n, out f_mat_id
) -> void {
  // f_mat_id: 4=oak_floor, 5=burrow_stone_wall, 6=stair_oak, 7=door_oak, 8=brass_ring, 9=ceiling_beam
  w_best_n = vec3(0.0, 1.0, 0.0);
  f_mat_id = 0.0;
  w_n_cand = vec3(0.0, 1.0, 0.0);

  // 1. Exact Hinged Oak Floor Trapdoor (pivot at north hinge y = 2.02, z = -1.04)
  f_ca = cos(f_door_ang);
  f_sa = sin(f_door_ang);
  w_rrel = w_ro - vec3(0.0, 2.02, -1.04);
  w_r_loc = vec3(w_rrel.x, -w_rrel.z * f_sa + w_rrel.y * f_ca, w_rrel.z * f_ca + w_rrel.y * f_sa);
  w_d_loc = vec3(w_rd.x, -w_rd.z * f_sa + w_rd.y * f_ca, w_rd.z * f_ca + w_rd.y * f_sa);
  w_inv_d = vec3(
    1.0 / select(abs(w_d_loc.x) > 1e-5, w_d_loc.x, 1e-5),
    1.0 / select(abs(w_d_loc.y) > 1e-5, w_d_loc.y, 1e-5),
    1.0 / select(abs(w_d_loc.z) > 1e-5, w_d_loc.z, 1e-5)
  );
  if ray_aabb_hit(in w_r_loc, in w_inv_d, in vec3(-1.04, -0.055, -0.02), in vec3(1.04, 0.055, 2.08), inout f_best_t, out w_n_cand) {
    w_best_n = vec3(w_n_cand.x, w_n_cand.z * f_sa + w_n_cand.y * f_ca, w_n_cand.z * f_ca - w_n_cand.y * f_sa);
    f_mat_id = 7.0;
    // Check brass pull ring on top outer edge
    w_dh = w_r_loc + w_d_loc * f_best_t;
    if abs(w_dh.x) < 0.16 && w_dh.z > 1.72 && w_dh.z < 1.96 { f_mat_id = 8.0; }
  }

  // 2. Raised Mossy Stone Collar Framing Trapdoor Shaft (y = 1.92..2.12 around [-1.05..+1.05])
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.35, 1.88, -1.35), in vec3(1.35, 2.10, -1.04), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.35, 1.88, 1.04), in vec3(1.35, 2.10, 1.35), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.35, 1.88, -1.05), in vec3(-1.04, 2.10, 1.05), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(1.04, 1.88, -1.05), in vec3(1.35, 2.10, 1.05), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }

  // 3. Only evaluate Interior Burrow Box & Stairs if ray enters [-5.6, -2.8, -7.0]..[5.6, 2.05, 2.6]
  w_b0 = (vec3(-5.6, -2.8, -7.0) - w_ro) * w_inv;
  w_b1 = (vec3(5.6, 2.05, 2.6) - w_ro) * w_inv;
  f_te = max(max(min(w_b0.x, w_b1.x), min(w_b0.y, w_b1.y)), min(w_b0.z, w_b1.z));
  f_tx = min(min(max(w_b0.x, w_b1.x), max(w_b0.y, w_b1.y)), max(w_b0.z, w_b1.z));
  if f_tx <= max(f_te, 0.0) || f_te >= f_best_t {
    return;
  }

  // Vertical Entry Shaft Walls (y = 0.92..2.02 framing the hole)
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.18, 0.92, -1.18), in vec3(1.18, 2.02, -1.04), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.18, 0.92, 1.04), in vec3(1.18, 2.02, 1.18), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.18, 0.92, -1.06), in vec3(-1.04, 2.02, 1.06), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(1.04, 0.92, -1.06), in vec3(1.18, 2.02, 1.06), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }

  // Underground Room Floor & Perimeter Stone-Timber Walls
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-5.55, -2.85, -6.95), in vec3(5.55, -2.65, 2.55), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 4.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-5.60, -2.70, -6.95), in vec3(-5.40, 1.08, 2.55), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(5.40, -2.70, -6.95), in vec3(5.60, 1.08, 2.55), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-5.55, -2.70, -7.00), in vec3(5.55, 1.08, -6.80), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-5.55, -2.70, 2.40), in vec3(5.55, 1.08, 2.60), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 5.0;
  }

  // Underground Ceiling Timber Slabs with [-1.05..+1.05]x[-1.05..+1.05] Trapdoor Opening
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-5.55, 0.92, -6.95), in vec3(5.55, 1.15, -1.04), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 9.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-5.55, 0.92, 1.04), in vec3(5.55, 1.15, 2.55), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 9.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-5.55, 0.92, -1.06), in vec3(-1.04, 1.15, 1.06), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 9.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(1.04, 0.92, -1.06), in vec3(5.55, 1.15, 1.06), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 9.0;
  }

  // 8-Step Oak Staircase Descending from Trapdoor (+z) into Underground Room (-z)
  i_s = 0; f_sy0 = 0.0; f_sz1 = 0.0;
  for i_s in 0..8 {
    f_sy0 = 1.68 - float(i_s) * 0.56;
    f_sz1 = 1.00 - float(i_s) * 0.40;
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-0.98, f_sy0 - 0.16, f_sz1 - 0.44), in vec3(0.98, f_sy0, f_sz1), inout f_best_t, out w_n_cand) {
      w_best_n = w_n_cand; f_mat_id = 6.0;
    }
  }
  // Staircase timber handrail / banister posts at sides
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.04, -2.65, -2.30), in vec3(-0.95, 0.95, -2.18), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 6.0;
  }
  if ray_aabb_hit(in w_ro, in w_inv, in vec3(0.95, -2.65, -2.30), in vec3(1.04, 0.95, -2.18), inout f_best_t, out w_n_cand) {
    w_best_n = w_n_cand; f_mat_id = 6.0;
  }
}

// ---------------------------------------------------------------------------
// 4. Photorealistic 60 FPS Multi-Core Raycast + SDF Tile Kernel (@gpu -> WGSL)
// ---------------------------------------------------------------------------

@gpu(8, 8) @shared(1KB) @target(gpu_wgsl)
functio render_meadow_frame(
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
  f_tod = l_cam[1];
  w_cpos = vec3(l_cam[2], l_cam[3], l_cam[4]);
  w_cr = vec3(l_cam[5], l_cam[6], l_cam[7]);
  w_cu = vec3(l_cam[8], l_cam[9], l_cam[10]);
  w_cf = vec3(l_cam[11], l_cam[12], l_cam[13]);
  w_sdir = normalize(vec3(l_cam[14], l_cam[15], l_cam[16]));
  w_sky_z = vec3(l_cam[17], l_cam[18], l_cam[19]);
  w_sky_h = vec3(l_cam[20], l_cam[21], l_cam[22]);
  w_sun_c = vec3(l_cam[23], l_cam[24], l_cam[25]);
  w_water_s = vec3(l_cam[26], l_cam[27], l_cam[28]);
  f_stars = l_cam[29];
  f_door_ang = l_cam[30];
  f_door_open = clamp(f_door_ang / 1.85, 0.0, 1.0);

  // Leprechaun kinematic state
  f_gait = l_cam[32];
  f_spd = l_cam[33];
  f_dance = l_cam[34];
  f_celeb = l_cam[35];
  f_hyaw = l_cam[36];
  f_squash = l_cam[37];
  w_lep_p = vec3(l_cam[41], l_cam[42], l_cam[43]);

  w_rd = normalize(w_cf + w_cr * f_rx_n + w_cu * f_ry_n);
  w_inv = vec3(
    1.0 / select(abs(w_rd.x) > 1e-5, w_rd.x, 1e-5),
    1.0 / select(abs(w_rd.y) > 1e-5, w_rd.y, 1e-5),
    1.0 / select(abs(w_rd.z) > 1e-5, w_rd.z, 1e-5)
  );

  // EcstaticaHF Full-View Sky Dome + 4,800u Emerald Ridges + Shimmering Meadow Rainbow Arch!
  w_col = lt.ecstatica_hf_distant_ridge(in w_rd, in w_sdir, in w_sky_h, in w_sky_z, in w_sun_c, in 0.16, in 0.72);
  if f_tod < 1.5 && w_rd.y > 0.02 {
    f_rb_ang = length(vec2(w_rd.x + 0.12, w_rd.y - 0.14));
    f_rb_t = clamp((f_rb_ang - 0.42) / 0.11, 0.0, 1.0);
    f_rb_mask = smoothstep(0.41, 0.435, f_rb_ang) * (1.0 - smoothstep(0.515, 0.54, f_rb_ang)) * smoothstep(0.02, 0.16, w_rd.y);
    w_rb_c = select(f_rb_t < 0.25, vec3(0.52, 0.22, 0.96), select(f_rb_t < 0.50, vec3(0.18, 0.78, 0.96), select(f_rb_t < 0.75, vec3(0.32, 0.96, 0.36), vec3(1.00, 0.52, 0.16))));
    w_col = w_col + w_rb_c * (f_rb_mask * 0.26);
  }

  f_hit_t = 9999.0;
  f_hit_mat = 0.0; // 0=sky, 1=meadow, 2=brook, 4..9=burrow_arch
  w_hit_n = vec3(0.0, 1.0, 0.0);

  // --- Pass 1A: Analytical Brook/Pond Water Plane (y = 0.35 near (15.5, 11.5)) ---
  if w_rd.y < -1e-4 && w_cpos.y > 0.36 {
    f_tw = (0.35 - w_cpos.y) / w_rd.y;
    if f_tw > 0.05 && f_tw < 140.0 {
      w_wp = w_cpos + w_rd * f_tw;
      if distance(vec2(w_wp.x, w_wp.z), vec2(15.5, 11.5)) < 7.8 {
        f_hit_t = f_tw;
        f_hit_mat = 2.0;
      }
    }
  }

  // --- Pass 1B: Analytic Underground Burrow Room + Openable Hinged Oak Floor Door + Stairs ---
  f_arch_t = f_hit_t;
  w_arch_n = vec3(0.0, 1.0, 0.0);
  f_arch_mat = 0.0;
  eval_burrow_arch(in w_cpos, in w_rd, in w_inv, in f_door_ang, inout f_arch_t, out w_arch_n, out f_arch_mat);
  if f_arch_mat > 0.5 && f_arch_t < f_hit_t {
    f_hit_t = f_arch_t;
    f_hit_mat = f_arch_mat;
    w_hit_n = w_arch_n;
  }

  // --- Pass 1C: 256x256 Bilinear Wildflower Meadow Terrain March (full 44m horizon + skips trapdoor shaft!) ---
  f_ax0 = (-44.0 - w_cpos.x) * w_inv.x; f_ax1 = (44.0 - w_cpos.x) * w_inv.x;
  f_ay0 = (-0.6 - w_cpos.y) * w_inv.y;  f_ay1 = (5.8 - w_cpos.y) * w_inv.y;
  f_az0 = (-44.0 - w_cpos.z) * w_inv.z; f_az1 = (44.0 - w_cpos.z) * w_inv.z;
  f_ta = max(max(min(f_ax0, f_ax1), min(f_ay0, f_ay1)), min(f_az0, f_az1));
  f_tb = min(min(max(f_ax0, f_ax1), max(f_ay0, f_ay1)), max(f_az0, f_az1));
  f_tb_cap = min(f_tb, f_hit_t + 0.5);

  f_t = max(f_ta, 0.08);
  f_t_prev = f_t;
  f_th_s = -10.0;
  f_inv_s = 255.0 / 88.0;
  f_fgx = 0.0; f_fgz = 0.0; f_fx = 0.0; f_fz = 0.0;
  i_x0 = 0; i_z0 = 0; i_i00 = 0; i_step = 0;
  b_hit_terr = false;
  w_p = vec3(0.0, 0.0, 0.0);

  if f_tb_cap > f_t && w_cpos.y > 0.35 {
    while @bound(42) (i_step < 42 && f_t <= f_tb_cap) {
      w_p = w_cpos + w_rd * f_t;
      f_fgx = clamp((w_p.x + 44.0) * f_inv_s, 0.0, 254.99);
      f_fgz = clamp((w_p.z + 44.0) * f_inv_s, 0.0, 254.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 256 + i_x0) * 4;
      f_th_s = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 1024], l_terr[i_i00 + 1028], f_fx), f_fz);
      if w_p.y < f_th_s + 0.06 && (abs(w_p.x) > 1.04 || abs(w_p.z) > 1.04) {
        b_hit_terr = true;
        break;
      }
      f_t_prev = f_t;
      f_t += max(0.45, max((w_p.y - f_th_s) * 0.72, f_t * 0.095));
      i_step += 1;
    }
  }

  if b_hit_terr {
    f_lo = max(f_t_prev - 0.45, 0.06);
    f_hi = f_t + 0.40;
    f_mid = f_t;
    for i_step in 0..4 {
      f_mid = 0.5 * (f_lo + f_hi);
      w_p = w_cpos + w_rd * f_mid;
      f_fgx = clamp((w_p.x + 44.0) * f_inv_s, 0.0, 254.99);
      f_fgz = clamp((w_p.z + 44.0) * f_inv_s, 0.0, 254.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 256 + i_x0) * 4;
      f_th_s = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 1024], l_terr[i_i00 + 1028], f_fx), f_fz);
      f_lo = select(w_p.y < f_th_s, f_lo, f_mid);
      f_hi = select(w_p.y < f_th_s, f_mid, f_hi);
    }
    f_t_fin = 0.5 * (f_lo + f_hi);
    w_pf = w_cpos + w_rd * f_t_fin;
    if f_t_fin < f_hit_t && (abs(w_pf.x) > 1.04 || abs(w_pf.z) > 1.04) {
      f_hit_t = f_t_fin;
      f_hit_mat = 1.0;
    }
  }

  // --- Shade Terrain (8-Species Flower Carpet!), Brook Water, or Underground Burrow Architecture ---
  w_p_s = vec3(0.0, 0.0, 0.0);
  w_vdir = normalize(-w_rd);
  w_fire_pos = vec3(-4.75, -2.15, -3.50);
  w_sc1 = vec3(4.9, -0.8, -4.5);
  w_sc2 = vec3(4.9, -0.8, 0.2);

  if f_hit_mat > 3.5 {
    // Underground Room, Staircase, Stone Collar, or Hinged Oak Floor Door
    w_p_s = w_cpos + w_rd * f_hit_t;
    f_rough = 0.65; f_metal = 0.0;
    w_alb = vec3(0.45, 0.30, 0.16);
    if f_hit_mat < 4.5 {
      // Oak Plank Floor + Emerald-Gold Celtic Woven Rug
      f_plk = smoothstep(0.03, 0.08, abs(fract(w_p_s.x * 2.5) - 0.5));
      w_alb = mix(vec3(0.32, 0.20, 0.10), vec3(0.54, 0.35, 0.18), f_plk);
      if abs(w_p_s.x) < 1.95 && w_p_s.z > -5.35 && w_p_s.z < -2.45 {
        f_pat = abs(fract(w_p_s.x * 2.2) - 0.5) + abs(fract(w_p_s.z * 2.2) - 0.5);
        w_alb = mix(vec3(0.10, 0.46, 0.20), vec3(0.92, 0.74, 0.22), smoothstep(0.44, 0.52, f_pat));
        f_rough = 0.88;
      }
    } else if f_hit_mat < 5.5 {
      // Warm Hand-Chiseled Stone Walls & Cozy Wainscot Timber Base Inside Burrow
      f_m_row = smoothstep(0.018, 0.055, abs(fract(w_p_s.y * 2.1) - 0.5));
      f_m_col = smoothstep(0.018, 0.055, abs(fract((w_p_s.x + w_p_s.z) * 1.15 + 0.5 * floor(w_p_s.y * 2.1)) - 0.5));
      f_stone_v = 0.88 + 0.12 * sin(w_p_s.x * 5.0 + w_p_s.z * 4.5);
      w_alb = mix(vec3(0.42, 0.38, 0.34), vec3(0.58, 0.53, 0.46) * f_stone_v, min(f_m_row, f_m_col));
      if w_p_s.y < -1.55 {
        f_wain = smoothstep(0.02, 0.07, abs(fract((w_p_s.x + w_p_s.z) * 2.6) - 0.5));
        w_alb = mix(vec3(0.28, 0.17, 0.09), vec3(0.46, 0.29, 0.15), f_wain);
      }
      if w_p_s.y > 1.85 { w_alb = mix(w_alb, vec3(0.18, 0.50, 0.18), 0.42); }
      f_rough = 0.82;
    } else if f_hit_mat < 7.5 {
      // Honey-Oak Stair Treads & Hinged Floor Trapdoor with Wrought-Iron Hinges
      f_plk = smoothstep(0.03, 0.09, abs(fract(w_p_s.x * 3.0) - 0.5));
      w_alb = mix(vec3(0.38, 0.24, 0.12), vec3(0.64, 0.42, 0.22), f_plk);
      if f_hit_mat > 6.5 && abs(abs(w_p_s.x) - 0.65) < 0.08 {
        w_alb = vec3(0.14, 0.15, 0.18); f_metal = 0.75; f_rough = 0.40;
      }
    } else if f_hit_mat < 8.5 {
      // Gleaming Brass Pull-Ring on Trapdoor
      w_alb = vec3(0.96, 0.78, 0.24); f_metal = 0.92; f_rough = 0.22;
    } else {
      // Timber Ceiling & Exposed Roof Beams
      f_bm = smoothstep(0.05, 0.14, abs(fract(w_p_s.x * 0.85) - 0.5));
      w_alb = mix(vec3(0.26, 0.17, 0.09), vec3(0.42, 0.28, 0.15), f_bm);
      f_rough = 0.78;
    }

    // Dual-Realm Lighting: Skylight shaft sunlight when trapdoor open + Hearth Fireplace + Mushroom Sconces!
    b_out_part = w_p_s.y > 1.80;
    f_shaft_lit = select(abs(w_p_s.x) < 1.45 && w_p_s.z > -2.45 && w_p_s.z < 1.35, 0.18 + 0.82 * f_door_open, 0.08);
    f_sun_vis = select(b_out_part, 1.0, f_shaft_lit);
    f_ao = lt.ao_hyperfocal_horizon(in w_p_s, in w_lep_p + vec3(0.0, 0.35, 0.0), in 0.52, in 1.35, in 0.58);

    // Hearth Firelight + Twin Bioluminescent Sconces inside Burrow
    w_fl = w_fire_pos - w_p_s;
    f_fd2 = max(dot(w_fl, w_fl), 0.35);
    f_flicker = 0.88 + 0.12 * sin(f_time * 13.5);
    w_hearth = vec3(3.10, 1.52, 0.54) * (max(dot(w_hit_n, normalize(w_fl)), 0.15) * f_flicker / (1.0 + f_fd2 * 0.16)) * select(w_p_s.y < 1.35, 1.0, 0.02);

    w_sl1 = w_sc1 - w_p_s; w_sl2 = w_sc2 - w_p_s;
    w_sconce = (vec3(1.15, 0.96, 0.44) * (max(dot(w_hit_n, normalize(w_sl1)), 0.18) / (1.0 + dot(w_sl1, w_sl1) * 0.14))
              + vec3(0.85, 1.15, 0.52) * (max(dot(w_hit_n, normalize(w_sl2)), 0.18) / (1.0 + dot(w_sl2, w_sl2) * 0.14))) * select(w_p_s.y < 1.35, 1.0, 0.02);

    v_fp_c1 = fb.fiber_preset_aniso_lut(in 1);
    w_lit = lt.pbr_hyperfocal_full_shade(in w_p_s, in w_hit_n, in w_vdir, in w_sdir, in w_sc1, in w_alb, in f_rough, in f_metal, in 0.14, in clamp(v_fp_c1.z, 0.0, 1.0) * 0.14, in w_sun_c * f_sun_vis, in vec3(0.45, 0.92, 0.56), in w_sky_z, in w_sky_h, in vec3(0.24, 0.20, 0.14), in f_ao, in v_fp_c1.y) * select(b_out_part, 1.0, 0.42 + 0.25 * f_door_open)
          + lt.pbr_confocal_dual_light(in w_p_s, in w_hit_n, in w_vdir, in w_fire_pos, in w_sc1, in w_alb, in f_rough, in f_metal, in vec3(1.15, 0.72, 0.34), in vec3(0.45, 0.92, 0.56)) * 0.16
          + lt.pbr_hopf_iridescent_brdf(in w_hit_n, in w_vdir, in w_sdir, in 515.0, in 0.36) * select(f_hit_mat > 6.5, 0.14, 0.02)
          + w_alb * (w_hearth + w_sconce);
    w_col = lt.ecstatica_hf_aerial_fullview(in w_lit, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_p_s.y, in 0.0040, in 0.05, in 4800.0, in 1.35);
  } else if f_hit_mat > 1.5 {
    // Sparkling Lily Brook Water
    w_p_s = w_cpos + w_rd * f_hit_t;
    w_col = lt.water_surface_lit(in w_p_s, in w_rd, in w_sdir, in w_sky_z, in w_sky_h, in w_sun_c, in 1.1, in f_time)
          + lt.pbr_wave_sheet_sheen(in vec3(0.0, 1.0, 0.0), in -w_rd, in w_sdir, in w_water_s, in l_cam[53], in 0.18, in 1.35, in 0.42) * 0.28;
    // Floating emerald lilypads & pink water-lilies
    f_lp = length(vec2(fract(w_p_s.x * 0.65) - 0.5, fract(w_p_s.z * 0.65) - 0.5));
    if f_lp < 0.18 && distance(vec2(w_p_s.x, w_p_s.z), vec2(15.5, 11.5)) < 6.2 {
      w_pad_c = select(f_lp < 0.055, vec3(0.98, 0.72, 0.84), vec3(0.14, 0.54, 0.22));
      w_col = mix(w_col, w_pad_c, smoothstep(0.18, 0.12, f_lp));
    }
    w_col = lt.ecstatica_hf_aerial_fullview(in w_col, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_p_s.y, in 0.0040, in 0.05, in 4800.0, in 1.35);
  } else if f_hit_mat > 0.5 {
    // Wildflower Meadow Terrain with 8 Procedural Botanical Species & T-Spline Path
    w_p_s = w_cpos + w_rd * f_hit_t;
    f_fgx = clamp((w_p_s.x + 44.0) * f_inv_s, 0.0, 254.99);
    f_fgz = clamp((w_p_s.z + 44.0) * f_inv_s, 0.0, 254.99);
    i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
    f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
    i_i00 = (i_z0 * 256 + i_x0) * 4;
    f_nx = mix(mix(l_terr[i_i00 + 1], l_terr[i_i00 + 5], f_fx), mix(l_terr[i_i00 + 1025], l_terr[i_i00 + 1029], f_fx), f_fz);
    f_nz = mix(mix(l_terr[i_i00 + 2], l_terr[i_i00 + 6], f_fx), mix(l_terr[i_i00 + 1026], l_terr[i_i00 + 1030], f_fx), f_fz);
    f_pw = mix(mix(l_terr[i_i00 + 3], l_terr[i_i00 + 7], f_fx), mix(l_terr[i_i00 + 1027], l_terr[i_i00 + 1031], f_fx), f_fz);
    w_n_raw = vec3(f_nx, sqrt(max(1.0 - f_nx * f_nx - f_nz * f_nz, 0.05)), f_nz);
    w_hit_n = select(dot(w_n_raw, w_n_raw) > 1e-10, normalize(w_n_raw), vec3(0.0, 1.0, 0.0));

    // Lush Velvet Emerald Turf + Micro Clover Blades + Cobblestone Path
    f_mic = 0.5 + 0.30 * sin(w_p_s.x * 2.4 + cos(w_p_s.z * 2.1)) + 0.16 * sin(w_p_s.x * 6.2 - w_p_s.z * 5.8);
    f_blade = (bit_hash_f01(int(floor(w_p_s.x * 12.0)), 3, int(floor(w_p_s.z * 12.0))) - 0.5) * 0.08;
    w_grass = mix(vec3(0.11, 0.44, 0.14), vec3(0.24, 0.64, 0.18), clamp(f_mic + f_blade, 0.0, 1.0));
    w_moss = mix(vec3(0.08, 0.36, 0.18), vec3(0.16, 0.52, 0.24), clamp(f_mic, 0.0, 1.0));
    w_grass = mix(w_grass, w_moss, smoothstep(14.0, 28.0, length(w_p_s.xz)) * 0.45);
    f_cob = smoothstep(0.14, 0.55, abs(sin(w_p_s.x * 3.1 + 0.4 * sin(w_p_s.z * 2.6))) * abs(sin(w_p_s.z * 3.1)));
    w_path_c = mix(vec3(0.50, 0.46, 0.38), vec3(0.78, 0.72, 0.60), f_cob);
    w_alb = mix(w_grass, w_path_c, smoothstep(0.20, 0.58, f_pw));

    // Rich 8-Species Meadow Wildflower Carpet (Dandelions, Poppies, Daisies, Bluebells, Lavender, Buttercups, Tulips, Shamrocks!)
    f_tatten = 1.0 / (1.0 + f_hit_t * 0.042);
    f_sw_x = w_p_s.x + 0.03 * sin(f_time * 2.4 + w_p_s.z * 0.8);
    f_sw_z = w_p_s.z + 0.02 * cos(f_time * 2.1 + w_p_s.x * 0.8);
    f_ux = fract(f_sw_x * 2.8) - 0.5;
    f_uz = fract(f_sw_z * 2.8) - 0.5;
    i_cx = int(abs(floor(f_sw_x * 2.8))) + 1;
    i_cz = int(abs(floor(f_sw_z * 2.8))) + 1;
    i_fseed = poly_sq_enc(i_cx, i_cz);
    f_fl_h = bit_hash_f01(i_fseed, i_cx, 11);
    f_jx = (bit_hash_f01(i_fseed, 5, i_cz) - 0.5) * 0.36;
    f_jz = (bit_hash_f01(i_fseed, i_cx, 19) - 0.5) * 0.36;
    f_fd = length(vec2(f_ux - f_jx, f_uz - f_jz));
    f_fang = atan2(f_uz - f_jz, f_ux - f_jx);
    f_petal_wave = 0.03 * sin(f_fang * 5.0 + float(i_fseed % 7));
    f_fmask = step(0.46, f_fl_h) * (1.0 - smoothstep(0.08, 0.155 + f_petal_wave, f_fd)) * (1.0 - smoothstep(0.20, 0.45, f_pw)) * f_tatten;
    f_not_water = step(0.42, w_p_s.y);

    // Zone-guided smooth species mixing (0..7)
    i_sp_id = int(floor(fract(sin(floor(w_p_s.x * 0.24) * 12.7 + floor(w_p_s.z * 0.24) * 31.3) * 437.58 + bit_hash_f01(i_fseed, 9, i_cz) * 0.45) * 8.0)) % 8;
    w_fl_col = vec3(1.00, 0.88, 0.14); // 0: Sunny Dandelion
    if i_sp_id == 1 {
      // 1: Crimson Field Poppy with Dark Center
      w_fl_col = select(f_fd < 0.042, vec3(0.09, 0.06, 0.07), vec3(0.95, 0.16, 0.14));
    } else if i_sp_id == 2 {
      // 2: Oxeye Daisy (White Petals + Gold Heart)
      w_fl_col = select(f_fd < 0.048, vec3(0.98, 0.78, 0.12), vec3(0.98, 0.98, 0.95));
    } else if i_sp_id == 3 {
      // 3: Sky-Blue Forget-Me-Not
      w_fl_col = select(f_fd < 0.036, vec3(0.98, 0.88, 0.30), vec3(0.28, 0.64, 0.99));
    } else if i_sp_id == 4 {
      // 4: Royal Purple Lavender
      w_fl_col = vec3(0.62, 0.34, 0.94);
    } else if i_sp_id == 5 {
      // 5: Warm Marigold / Buttercup
      w_fl_col = vec3(1.00, 0.56, 0.10);
    } else if i_sp_id == 6 {
      // 6: Rose-Pink Meadow Tulip
      w_fl_col = vec3(0.98, 0.36, 0.66);
    } else if i_sp_id == 7 {
      // 7: Glowing Lucky Emerald Clover Patch
      w_fl_col = vec3(0.20, 0.88, 0.36);
    }
    w_alb = mix(w_alb, w_fl_col, clamp(f_fmask * f_not_water * 0.94, 0.0, 1.0));

    // Grounded Contact Shadow & Dance Golden Ring Ripple Beneath Leprechaun
    f_dlep = length(vec2(w_p_s.x - w_lep_p.x, w_p_s.z - w_lep_p.z)) + max(w_lep_p.y - w_p_s.y, 0.0) * 0.4;
    f_ao = mix(0.42, 1.0, smoothstep(0.16, 0.68, f_dlep));
    f_hemi = 0.5 + 0.5 * w_hit_n.y;
    f_ndotl = max(dot(w_hit_n, w_sdir), 0.0);
    w_lit = w_alb * (w_sun_c * f_ndotl * (0.45 + 0.55 * f_ao) + mix(vec3(0.14, 0.24, 0.14), w_sky_z * 0.68 + w_sky_h * 0.32, f_hemi) * 0.62 * f_ao);

    if f_dance > 0.5 {
      f_ring = abs(f_dlep - (0.45 + 0.55 * fract(f_time * 1.4)));
      w_lit = w_lit + vec3(1.0, 0.84, 0.24) * exp(-f_ring * 12.0) * 0.85;
    }
    w_col = lt.ecstatica_hf_aerial_fullview(in w_lit, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_p_s.y, in 0.0038, in 0.05, in 4800.0, in 1.35);
  }

  // --- Pass 2A: 32x18 Screen-Space Tile-Binned 3D SDF Search (Leprechaun, Trees, 3D Flowers, Burrow Props!) ---
  i_tx = int(clamp(floor(f_gx / (f_fb_w / 32.0)), 0.0, 31.0));
  i_ty = int(clamp(floor(f_gy / (f_fb_h / 18.0)), 0.0, 17.0));
  i_tb = (i_ty * 32 + i_tx) * 13;
  i_tcnt = int(min(l_tiles[i_tb], 12.0));

  i_win_obj = -1;
  f_win_sub = 0.0;
  w_win_q = vec3(0.0, 0.0, 0.0);
  i_slot = 0; i_oid = 0; i_ob = 0; i_st = 0;
  f_br = 1.0; f_b = 0.0; f_c = 0.0; f_disc = 0.0; f_sd = 0.0; f_t0 = 0.0; f_t1 = 0.0;
  f_cy = 1.0; f_sy = 0.0; f_okind = 0.0; f_oaux0 = 0.0; f_oaux1 = 0.0; f_osc = 1.0;
  f_sub_cand = 0.0; f_d_cand = 0.0; f_rt = 0.0; f_hit_eps = 0.012;
  w_opos = vec3(0.0, 0.0, 0.0); w_oc = vec3(0.0, 0.0, 0.0); w_ro_l = vec3(0.0, 0.0, 0.0); w_rd_l = vec3(0.0, 0.0, 0.0); w_q = vec3(0.0, 0.0, 0.0);

  while @bound(12) (i_slot < i_tcnt) {
    i_oid = int(l_tiles[i_tb + 1 + i_slot]);
    i_ob = 1 + i_oid * 20;
    w_opos = vec3(l_objs[i_ob], l_objs[i_ob + 1], l_objs[i_ob + 2]);
    f_br = l_objs[i_ob + 3];
    w_oc = w_cpos - w_opos;
    f_b = dot(w_oc, w_rd);
    f_c = dot(w_oc, w_oc) - f_br * f_br;
    f_disc = f_b * f_b - f_c;
    if f_disc > 0.0 {
      f_sd = sqrt(f_disc);
      f_t0 = max(-f_b - f_sd, 0.08);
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
        while @bound(20) (i_st < 20 && f_rt <= f_t1 + 0.04 && f_rt < f_hit_t) {
          w_q = w_ro_l + w_rd_l * (f_rt / f_osc);
          f_d_cand = eval_any_obj_sdf(in w_q, in f_okind, in f_oaux0, in f_oaux1, in f_time, in f_gait, in f_spd, in f_dance, in f_celeb, in f_hyaw, in f_squash, out f_sub_cand);
          f_hit_eps = select(f_okind < 0.5, 0.008, max(0.015, f_rt * 0.0014));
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

  // --- Pass 2B: Winner 4-Tap Tetrahedral SDF Normal + PBR + Hearth / SSS Shading ---
  if i_win_obj >= 0 {
    i_ob = 1 + i_win_obj * 20;
    f_okind = l_objs[i_ob + 4];
    f_cy = l_objs[i_ob + 5];
    f_sy = l_objs[i_ob + 6];
    f_osc = max(l_objs[i_ob + 7], 0.05);
    w_oca = vec3(l_objs[i_ob + 8], l_objs[i_ob + 9], l_objs[i_ob + 10]);
    w_ocb = vec3(l_objs[i_ob + 11], l_objs[i_ob + 12], l_objs[i_ob + 13]);
    f_oaux0 = l_objs[i_ob + 14];
    f_oaux1 = l_objs[i_ob + 15];

    f_eps = select(f_okind < 0.5, 0.008, 0.018);
    w_grad = vec3(0.0, 0.0, 0.0);
    f_sdum = 0.0;
    for i_st in 0..4 {
      f_kx = select(i_st == 0 || i_st == 3, 1.0, -1.0);
      f_ky = select(i_st == 1 || i_st == 3, 1.0, -1.0);
      f_kz = select(i_st == 2 || i_st == 3, 1.0, -1.0);
      w_tap = w_win_q + vec3(f_kx, f_ky, f_kz) * f_eps;
      f_d_cand = eval_any_obj_sdf(in w_tap, in f_okind, in f_oaux0, in f_oaux1, in f_time, in f_gait, in f_spd, in f_dance, in f_celeb, in f_hyaw, in f_squash, out f_sdum);
      w_grad = w_grad + vec3(f_kx, f_ky, f_kz) * f_d_cand;
    }
    w_n_l = select(dot(w_grad, w_grad) > 1e-10, normalize(w_grad), vec3(0.0, 1.0, 0.0));
    w_n_raw_w = vec3(w_n_l.x * f_cy + w_n_l.z * f_sy, w_n_l.y, -w_n_l.x * f_sy + w_n_l.z * f_cy);
    w_n_w = select(dot(w_n_raw_w, w_n_raw_w) > 1e-10, normalize(w_n_raw_w), vec3(0.0, 1.0, 0.0));

    w_obj_alb = w_oca;
    f_rough = 0.55; f_metal = 0.0; w_emiss = vec3(0.0, 0.0, 0.0);
    if f_okind < 0.5 {
      // Leprechaun Velvet Emerald Coat, Face Eyes & Rosy Cheeks, Fiery Ginger Beard, Gold Buckles
      f_lep_y = w_win_q.y + 0.58;
      if f_win_sub < 0.5 { w_obj_alb = vec3(0.06, 0.52, 0.22); f_rough = 0.62; }
      else if f_win_sub < 1.5 {
        w_obj_alb = vec3(0.96, 0.78, 0.66); f_rough = 0.48;
        if f_lep_y > 0.72 && w_win_q.z > 0.09 {
          f_chk = length(vec2(abs(w_win_q.x) - 0.075, f_lep_y - 0.76));
          if f_chk < 0.04 { w_obj_alb = mix(w_obj_alb, vec3(0.98, 0.48, 0.46), 0.55); }
          f_ey = length(vec2(abs(w_win_q.x) - 0.048, f_lep_y - 0.81));
          if f_ey < 0.022 { w_obj_alb = select(f_ey < 0.011, vec3(0.04, 0.06, 0.08), vec3(0.16, 0.80, 0.34)); }
        }
      } else if f_win_sub < 2.5 {
        w_obj_alb = vec3(0.84, 0.32, 0.08) * (0.90 + 0.10 * sin(f_lep_y * 45.0)); f_rough = 0.78;
      } else if f_win_sub < 3.5 {
        w_obj_alb = vec3(1.00, 0.82, 0.18); f_metal = 0.92; f_rough = 0.20; w_emiss = vec3(0.18, 0.12, 0.02);
      } else if f_win_sub < 4.5 {
        w_obj_alb = vec3(0.10, 0.10, 0.13); f_rough = 0.36;
      } else if f_win_sub < 5.5 {
        f_st_c = step(0.5, fract(f_lep_y * 18.0));
        w_obj_alb = select(f_lep_y > 0.50, vec3(0.95, 0.94, 0.88), select(f_st_c > 0.5, vec3(0.96, 0.96, 0.92), vec3(0.12, 0.56, 0.22)));
      } else if f_win_sub < 6.5 {
        w_obj_alb = vec3(0.07, 0.46, 0.18); f_rough = 0.54;
      } else {
        w_obj_alb = vec3(0.24, 0.92, 0.32); w_emiss = vec3(0.12, 0.28, 0.08);
      }
    } else if f_okind < 2.5 {
      // Edge Trees: Birch horizontal bark markings or Lush Foliage
      if f_win_sub > 0.5 {
        f_fol_tex = 0.88 + 0.14 * sin(w_win_q.x * 8.5 + w_win_q.z * 7.2) * cos((w_win_q.y + 2.00) * 7.0);
        w_obj_alb = w_ocb * (0.74 + 0.32 * clamp(w_n_w.y, 0.0, 1.0)) * f_fol_tex; f_rough = 0.78;
      } else if abs(f_oaux0 - 1.0) < 0.5 {
        f_mk = step(0.82, fract((w_win_q.y + 2.00) * 4.2 + sin(w_win_q.x * 6.0) * 0.2));
        w_obj_alb = mix(w_oca, vec3(0.16, 0.16, 0.18), f_mk);
      }
    } else if f_okind < 3.5 {
      if f_win_sub > 1.5 { w_obj_alb = vec3(1.00, 0.86, 0.22); f_metal = 0.85; f_rough = 0.22; w_emiss = vec3(0.55, 0.42, 0.08); }
      else if f_win_sub > 0.5 { w_obj_alb = w_ocb; }
    } else {
      if f_win_sub > 1.5 { w_emiss = vec3(1.85, 0.85, 0.22); w_obj_alb = w_ocb; }
      else if f_win_sub > 0.5 { w_obj_alb = w_ocb; f_metal = select(abs(f_oaux0 - 1.0) < 0.5, 0.92, 0.0); f_rough = 0.24; }
    }

    w_wp_obj = w_cpos + w_rd * f_hit_t;
    b_in_b = w_wp_obj.y < 1.35 && abs(w_wp_obj.x) < 5.5 && w_wp_obj.z > -6.9 && w_wp_obj.z < 2.5;
    f_sun_o = select(b_in_b, select(abs(w_wp_obj.x) < 1.3 && w_wp_obj.z > -2.4, 0.22 + 0.78 * f_door_open, 0.12), 1.0);
    w_fl_o = w_fire_pos - w_wp_obj;
    w_hearth_o = vec3(2.8, 1.35, 0.45) * (max(dot(w_n_w, normalize(w_fl_o)), 0.20) / (1.0 + dot(w_fl_o, w_fl_o) * 0.18)) * select(b_in_b, 1.0, 0.0);
    w_obj_irid = lt.pbr_hopf_iridescent_brdf(in w_n_w, in w_vdir, in w_sdir, in 525.0 + f_time * 18.0, in 0.42);
    w_obj_join = lt.pbr_hyperfocal_join_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in w_ocb, in l_cam[52], in f_rough, in 0.30, in 1.35, in w_sun_c * f_sun_o, in w_sky_z, in vec3(0.24, 0.22, 0.14));
    w_obj_frag = lt.pbr_fragment_bevel_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in vec3(1.00, 0.86, 0.22), in l_cam[55], in f_rough, in 0.35, in 0.65);
    w_obj_wave = lt.pbr_wave_sheet_sheen(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in l_cam[54], in f_rough, in 1.35, in 0.32);
    f_m_lep = select(f_okind < 0.5 || abs(f_okind - 1.0) < 0.5, 1.0, 0.0);
    f_m_gld = select(f_okind > 2.5 && f_win_sub > 1.5, 1.0, 0.0);
    f_m_clv = select(abs(f_okind - 2.0) < 0.5 || f_okind < 0.5, 1.0, 0.0);
    f_sd_aa = lt.pbr_subdiv_crease_aa(in f_rough, in 0.34, in 2.0, in 0.25, in 0.58);
    w_sd_sh = lt.pbr_subdiv_limit_shade(in w_n_w, in w_vdir, in w_sdir, in w_obj_alb, in f_sd_aa, in 0.32, in 2.0, in 0.25, in 1.35, in w_sun_c * f_sun_o, in w_sky_z, in vec3(0.24, 0.22, 0.14));
    w_lep_comb = fb.hf_fiber_comb_tangent(in w_n_w, in normalize(vec3(0.25, -0.82, 0.50)), in 0.35, in w_wp_obj);
    f_lep_lin = select(f_m_lep > 0.5, 0.86, 0.08);
    w_lep_n = select(f_m_lep > 0.5, fb.hf_fiber_micro_normal(in w_n_w, in w_lep_comb, in w_wp_obj, in 42.0, in 0.12, in 0.86), w_n_w);
    f_lep_ao = select(f_m_lep > 0.5, fb.hf_fiber_clump_ao(in w_wp_obj, in w_lep_comb, in 34.0, in 0.86), 1.0);
    f_lep_sid = fb.hf_fiber_strand_id(in w_wp_obj, in w_lep_comb, in 48.0, in f_lep_lin);
    w_lep_alb = select(f_m_lep > 0.5, mix(w_obj_alb * 0.86, w_obj_alb * 1.14, f_lep_sid) * f_lep_ao, w_obj_alb);
    w_lep_fur = lt.ecstatica_hf_hair_marschner(in w_lep_n, in w_lep_comb, in w_vdir, in w_sdir, in w_lep_alb, in clamp(f_rough, 0.28, 0.78))
              + fb.hf_fiber_fur_coat_shade(in w_lep_n, in w_lep_comb, in w_vdir, in w_sdir, in w_lep_alb, in w_wp_obj, in clamp(f_rough, 0.28, 0.78), in 0.86, in 1.25, in 1.35) * 0.40;
    v_fp_c2 = fb.fiber_preset_aniso_lut(in 0);
    w_pcol = lt.pbr_hyperfocal_full_shade(in w_wp_obj, in w_lep_n, in w_vdir, in w_sdir, in w_fire_pos, in w_lep_alb, in f_rough, in f_metal, in 0.26, in select(f_m_lep > 0.5, clamp(v_fp_c2.z, 0.2, 1.0), 0.06), in w_sun_c * f_sun_o, in vec3(1.10, 0.72, 0.32), in w_sky_z, in w_sky_h, in vec3(0.24, 0.22, 0.14), in f_lep_ao, in v_fp_c2.y) * select(b_in_b, 0.48 + 0.25 * f_door_open, 1.0)
           + lt.pbr_confocal_dual_light(in w_wp_obj, in w_lep_n, in w_vdir, in w_fire_pos, in vec3(0.0, 2.2, 0.4), in w_lep_alb, in f_rough, in f_metal, in vec3(1.10, 0.72, 0.32), in vec3(0.45, 0.90, 0.52)) * 0.14
           + w_obj_irid * select(f_okind > 2.5, 0.22, 0.04)
           + w_obj_join * (f_m_lep * 0.22)
           + w_lep_fur * (f_m_lep * 0.24)
           + w_sd_sh * 0.14
           + w_obj_frag * (f_m_gld * 0.28)
           + w_obj_wave * (f_m_clv * 0.20)
           + w_obj_alb * w_hearth_o + w_emiss;
    if f_okind < 0.5 || f_okind < 3.5 {
      w_pcol = w_pcol + lt.pbr_sss_wrap(in w_n_w, in w_sdir, in w_vdir, in w_obj_alb, in w_sun_c * f_sun_o, in 0.45, in 0.18);
    }
    v_fv_c = e3.ecstatica_hf_fullview_cascade(in f_hit_t, in 0.05, in 4800.0, in 0.52, in 1.35);
    f_mac_c = e3.ecstatica_hf_macro_relief(in w_wp_obj, in f_hit_t, in 0.05) * v_fv_c.x;
    f_hfz_c = e3.ecstatica_hf_zbuf_encode(in f_hit_t, in 0.05, in 4800.0, in 1.35);
    f_hfz_wc = e3.ecstatica_hf_zbuf_test(in f_hfz_c, in 1.0);
    f_hfz_fc = e3.ecstatica_hf_zbuf_smin(in f_hfz_c, in 1.0, in 0.012, in 0.52, in 1.35);
    f_coc_c = e3.ecstatica_hf_zbuf_coc(in f_hit_t, in 4.5, in 5.6, in 0.10);
    w_pcol = (w_pcol + e3.ecstatica_hf_confocal_caustic(in abs(dot(w_lep_n, w_vdir)), in w_wp_obj, in 0.52, in v_fp_c2.y) * 0.25) * (1.0 + f_mac_c * 0.032 * f_hfz_wc - f_hfz_fc * 0.008 - abs(f_coc_c) * 0.015);
    w_col = lt.ecstatica_hf_aerial_fullview(in w_pcol, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_wp_obj.y, in 0.0038, in 0.05, in 4800.0, in 1.35);
  }

  c_out = lt.tonemap_aces_bayer(in w_col, in i_gx, in i_gy);
  g_fb.set(i_gx, i_gy, c_out);
}

// ---------------------------------------------------------------------------
// 5. Scene Population, Screen-Space 32x18 Object Binning & Dual-Realm Camera
// ---------------------------------------------------------------------------

fn push_obj(
  inout l_objs,
  in f_x, in f_y, in f_z, in f_rad, in f_kind, in f_yaw,
  in f_scale, in w_ca, in w_cb, in f_aux0, in f_aux1, in w_cam_eye
) -> void {
  if int((l_objs.len() - 1) / 20) >= 94 { return; }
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
    if f_pz + f_br > 0.20 && f_pz - f_br < 110.0 {
      f_px = f_dx * w_cr.x + f_dy * w_cr.y + f_dz * w_cr.z;
      f_py = f_dx * w_cu.x + f_dy * w_cu.y + f_dz * w_cu.z;
      f_pz_c = max(f_pz - f_br * 0.45, 0.25);
      f_rx = f_focal * (f_br * 1.08) / f_pz_c;
      f_ry = f_rx;
      if f_pz > 0.25 {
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

fn eval_clover_hyperfocal_joins(in f_time, in w_lep_p, in f_spd, in f_dance, in f_door_open) -> vec4 {
  v_col_w = ts.tspline_hyperfocal_collar_blend(in 0.36, in 0.58, in 1.35);
  w_tr = ts.tspline_hyperfocal_frame_transport(in vec3(0.0, 1.0, 0.0), in normalize(vec3(sin(f_time * 3.0) * 0.18, 0.35, 0.92)));
  w_jf = ts.tspline_hyperfocal_join_foot(in w_lep_p + vec3(0.0, 0.42, -0.14), in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, -1.0), in 0.05, in 0.05, in 1.10, in 0.80);
  w_jn = ts.tspline_hyperfocal_join_foot_normal(in vec3(1.0, 0.0, 0.0), in w_tr, in vec3(0.0, 0.0, -1.0), in 0.05, in 0.05, in 1.10, in 0.80);
  w_jp = ts.tspline_hyperfocal_join_pos(in w_jf, in vec3(0.0, 0.25, -0.95), in w_lep_p + vec3(0.0, 0.22, -0.34), in w_tr, in v_col_w.x, in 0.58, in 1.35, in 0.65);
  w_jw = ts.tspline_hyperfocal_join_normal(in w_jn, in w_tr, in v_col_w.y, in 0.58, in 1.35);
  w_br = ts.tspline_hyperfocal_bridge_eval(in vec3(13.8, 0.40, 11.5), in vec3(0.35, 0.20, 0.0), in vec3(17.2, 0.42, 11.5), in vec3(0.35, -0.20, 0.0), in 0.5, in 0.48, in 1.35, in 0.12);
  w_st = ts.tspline_hyperfocal_star_blend(in vec3(0.0, 2.8, 0.0), in vec3(0.8, 3.6, 0.5), in vec3(-0.7, 3.5, -0.6), in 0.35, in 0.35, in 0.54, in 1.35, in 5.0);
  w_ss = ts.tspline_hyperfocal_sheet_seam(in w_lep_p + vec3(0.0, 0.72, -0.08), in w_jw, in w_lep_p + vec3(0.18, 0.56, -0.18), in vec3(0.1, 0.8, -0.6), in 0.42, in 0.24, in 0.50, in 1.35);
  w_sr = ts.tspline_hyperfocal_sheet_body_root(in w_lep_p + vec3(0.0, 0.76, -0.05), in vec3(0.0, 0.2, -0.98), in vec3(1.0, 0.0, 0.0), in w_ss, in 0.35, in 0.50, in 1.35, in 0.72);
  w_sv = ts.tspline_hyperfocal_sheet_step(in w_sr, in w_ss, in vec3(0.0, -0.02, 0.01), in vec3(sin(f_time * 2.5 + f_dance) * 0.05, 0.0, -0.02 - f_spd * 0.02), in vec3(0.0, 0.2, -0.98), in 0.85, in 0.28, in 0.05, in 0.016);
  f_sn = ts.tspline_hyperfocal_sheet_strain(in w_sr, in w_sv, in 0.36, in 0.50, in 1.35);
  v_wv = ts.tspline_hyperfocal_wave_eval(in 15.5 + sin(f_time * 0.4) * 0.3, in 11.5, in f_time, in 0.46, in 1.35, in 0.09, in 2.4, in 0.45);
  p_wc = ts.tspline_hyperfocal_wave_couple(in v_wv.x, in 0.14, in -0.06, in f_door_open * 0.6 + 0.2, in 0.22);
  w_fg = ts.tspline_hyperfocal_fragment_eval(in vec3(15.5, 0.52, 11.5), in w_jw, in vec3(15.5, 0.35, 11.5), in 0.16, in 0.22, in 0.58, in 1.35, in 0.40);
  w_fb = ts.tspline_hyperfocal_fragment_bevel(in w_fg, in w_jw, in 0.035, in 0.05, in 0.016);
  f_sd_k = ts.tspline_hyperfocal_subdiv_refine_knot(in -0.5, in 0.5, in 0.58, in 1.35);
  w_sd_f = ts.tspline_hyperfocal_subdiv_face_pt(in w_jf, in w_jp, in w_br, in w_st, in 0.58, in 1.35);
  w_sd_e = ts.tspline_hyperfocal_subdiv_edge_pt(in w_jf, in w_jp, in w_sd_f, in w_ss, in 0.35, in 0.58, in 1.35);
  w_sd_v = ts.tspline_hyperfocal_subdiv_vert_pt(in w_jp, in w_sd_f, in w_sd_e, in 5.0, in 0.35, in 0.58, in 1.35);
  w_sd_l = ts.tspline_hyperfocal_subdiv_limit_pos(in w_sd_v, in w_sd_f, in w_sd_e, in 5.0, in 0.58, in 1.35);
  w_sd_n = ts.tspline_hyperfocal_subdiv_limit_normal(in w_jn, in w_tr, in w_jw, in 0.25);
  w_sd_tj = ts.tspline_hyperfocal_subdiv_tjunc_stitch(in w_jf, in w_jp, in w_sd_e, in 0.5, in 0.58, in 1.35);
  f_sd_lod = ts.tspline_hyperfocal_subdiv_lod_level(in 1.4, in 2.5, in 0.58, in 1.35, in 2.0);
  f_hf_ea = e3.ecstatica_hf_anim_focus_ease(in fract(f_time * 0.65), in 1.35);
  f_hf_sw = e3.ecstatica_hf_cantilever_sway(in 0.88, in f_time * 2.4 + f_dance, in 0.16, in 1.35);
  f_hf_im = e3.ecstatica_hf_impulse_falloff(in abs(f_dance) + 0.15, in 2.0, in 1.35);
  w_hf_sp = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.42, 2.15, 0.30), in fract(f_time * 0.8), in 0.90, in 2.2, in 1.35);
  return vec4(
    clamp(v_col_w.z + abs(w_jp.x - w_br.x) * 0.001 + abs(w_sd_l.y + w_sd_n.y + w_sd_tj.x + f_sd_k + f_sd_lod + f_hf_ea) * 0.0001, 0.12, 0.95),
    clamp(abs(v_wv.w) + abs(p_wc.x) * 0.25 + abs(f_hf_sw) * 0.08, 0.06, 1.0),
    clamp(f_sn + length(w_sv - w_sr) * 0.02 + f_hf_im * 0.04, 0.04, 1.0),
    clamp(0.38 + length(w_fb - w_fg) * 2.5 + length(w_hf_sp) * 0.01, 0.12, 1.0)
  );
}

fn prepare_scene(
  in l_terr, in l_st, in f_time,
  in w_cam_eye, in w_cam_look, in f_tod,
  in f_fb_w, in f_fb_h,
  out l_cam, out l_objs, out l_tiles
) -> void {
  l_cam.clear();
  l_objs.clear();
  w_sdir = vec3(0.55, 0.60, -0.58);
  w_sz = vec3(0.16, 0.50, 0.88);
  w_sh = vec3(0.76, 0.90, 0.97);
  w_sc = vec3(1.12, 1.06, 0.94);
  w_ws = vec3(0.10, 0.68, 0.72);
  f_stars = 0.0;
  if f_tod > 0.5 && f_tod < 1.5 {
    w_sdir = vec3(-0.68, 0.28, -0.68);
    w_sz = vec3(0.26, 0.32, 0.58);
    w_sh = vec3(0.98, 0.68, 0.44);
    w_sc = vec3(1.18, 0.80, 0.48);
    f_stars = 0.0;
  } else if f_tod >= 1.5 {
    w_sdir = vec3(-0.32, 0.40, -0.86);
    w_sz = vec3(0.04, 0.09, 0.22);
    w_sh = vec3(0.14, 0.22, 0.36);
    w_sc = vec3(0.46, 0.58, 0.80);
    f_stars = 1.0;
  }
  w_sdir = normalize(w_sdir);

  w_cf = normalize(w_cam_look - w_cam_eye);
  w_cr_raw = cross(w_cf, vec3(0.0, 1.0, 0.0));
  w_cr = select(dot(w_cr_raw, w_cr_raw) > 1e-8, normalize(w_cr_raw), vec3(1.0, 0.0, 0.0));
  w_cu = cross(w_cr, w_cf);

  for i_k in 0..56 { l_cam.push(0.0); }
  f_focal = f_fb_h * 0.96333333;
  l_cam[0] = f_time; l_cam[1] = f_tod;
  l_cam[2] = w_cam_eye.x; l_cam[3] = w_cam_eye.y; l_cam[4] = w_cam_eye.z;
  l_cam[5] = w_cr.x; l_cam[6] = w_cr.y; l_cam[7] = w_cr.z;
  l_cam[8] = w_cu.x; l_cam[9] = w_cu.y; l_cam[10] = w_cu.z;
  l_cam[11] = w_cf.x; l_cam[12] = w_cf.y; l_cam[13] = w_cf.z;
  l_cam[14] = w_sdir.x; l_cam[15] = w_sdir.y; l_cam[16] = w_sdir.z;
  l_cam[17] = w_sz.x; l_cam[18] = w_sz.y; l_cam[19] = w_sz.z;
  l_cam[20] = w_sh.x; l_cam[21] = w_sh.y; l_cam[22] = w_sh.z;
  l_cam[23] = w_sc.x; l_cam[24] = w_sc.y; l_cam[25] = w_sc.z;
  l_cam[26] = w_ws.x; l_cam[27] = w_ws.y; l_cam[28] = w_ws.z;
  l_cam[29] = f_stars;
  l_cam[30] = l_st[10]; // floor door angle
  l_cam[32] = l_st[5];  // gait
  l_cam[33] = l_st[6];  // speed
  l_cam[34] = l_st[7];  // dance mode
  l_cam[35] = l_st[9];  // celebrate timer
  l_cam[36] = l_st[11]; // head yaw
  l_cam[37] = l_st[12]; // landing squash
  l_cam[41] = l_st[0]; l_cam[42] = l_st[1]; l_cam[43] = l_st[2];
  l_cam[47] = f_fb_w; l_cam[48] = f_fb_h; l_cam[49] = f_focal;
  w_cp0 = vec3(l_st[0], l_st[1] + 0.6, l_st[2]);
  w_cv0 = ts.tspline_hyperfocal_field_controller_vortex(in w_cp0, in vec3(0.0, 1.2, 0.0), in vec3(0.0, 1.0, 0.0), in 12.0, in 2.1, in 1.15, in 1.35);
  w_cv1 = ts.tspline_hyperfocal_field_controller_curl(in w_cp0, in 1.1, in 1.5, in f_time, in 1.15, in 1.35);
  w_cvb = ts.tspline_hyperfocal_field_blend_controllers(in w_cv0, in w_cv1, in 0.62, in 0.38, in 1.15, in 1.35);
  f_cpg = ts.tspline_hyperfocal_particulate_density(in w_cp0, in w_cvb, in 0.65, in f_time, in 1.15, in 1.35);
  w_cadv = ts.tspline_hyperfocal_particle_advect_rk2(in w_cp0, in w_cvb, in w_cv0, in w_cv1, in 0.016, in 0.45);
  l_cam[49] = f_focal + clamp((f_cpg + length(w_cadv) * 0.001) * 0.001, 0.0, 0.01);
  v_hf_cl = eval_clover_hyperfocal_joins(in f_time, in vec3(l_st[0], l_st[1], l_st[2]), in l_st[6], in l_st[7], in clamp(l_st[10] / 1.85, 0.0, 1.0));
  l_cam[52] = v_hf_cl.x;
  l_cam[53] = v_hf_cl.y;
  l_cam[54] = v_hf_cl.z;
  l_cam[55] = v_hf_cl.w;

  l_objs.push(0.0);

  // 0: THE DANCING ARTICULATED 3D LEPRECHAUN (sphere centered at waist +0.58m with radius 0.96 -> zero hat clip!)
  f_vis_yaw = l_st[4] + select(abs(l_st[7] - 2.0) < 0.5, f_time * 6.2, 0.0);
  push_obj(inout l_objs, l_st[0], l_st[1] + 0.58, l_st[2], 0.96, 0.0, f_vis_yaw, 1.0, vec3(0.06, 0.52, 0.22), vec3(0.84, 0.32, 0.08), 0.0, 0.0, w_cam_eye);

  // 1..24: 24 Perimeter Trees (4 Species: Ancient Oak, Silver Birch, Weeping Willow, Flowering Hawthorne)
  i_t = 0; f_ang = 0.0; f_rt = 23.0; f_tx = 0.0; f_tz = 0.0; f_th = 2.0; i_sp = 0;
  for i_t in 0..24 {
    f_ang = float(i_t) * 0.26179939 + 0.14;
    if abs(f_ang - 1.57) > 0.35 {
      f_rt = 22.5 + float(i_t % 3) * 3.8 + sin(f_ang * 5.0) * 1.6;
      f_tx = cos(f_ang) * f_rt;
      f_tz = sin(f_ang) * f_rt;
      f_th = sample_terr_height(in l_terr, in f_tx, in f_tz);
      i_sp = i_t % 4;
      w_bark = vec3(0.36, 0.24, 0.14);
      w_leaf = vec3(0.14, 0.52, 0.18);
      if i_sp == 1 { w_bark = vec3(0.92, 0.90, 0.86); w_leaf = vec3(0.38, 0.70, 0.20); }
      else if i_sp == 2 { w_bark = vec3(0.32, 0.26, 0.16); w_leaf = vec3(0.20, 0.60, 0.22); }
      else if i_sp == 3 { w_bark = vec3(0.30, 0.20, 0.14); w_leaf = vec3(0.94, 0.56, 0.72); }
      f_tsc = 1.0 + float(i_t % 2) * 0.22;
      push_obj(inout l_objs, f_tx, f_th + 2.00 * f_tsc, f_tz, 3.6 * f_tsc, 2.0, float(i_t) * 0.9, f_tsc, w_bark, w_leaf, float(i_sp), float(i_t), w_cam_eye);
    }
  }
  // Extra Twin Weeping Willows by the Sparkling Brook
  push_obj(inout l_objs, 11.2, sample_terr_height(in l_terr, in 11.2, in 14.8) + 2.10, 14.8, 3.8, 2.0, 0.4, 1.05, vec3(0.32, 0.26, 0.16), vec3(0.18, 0.62, 0.24), 2.0, 9.0, w_cam_eye);
  push_obj(inout l_objs, 20.8, sample_terr_height(in l_terr, in 20.8, in 7.8) + 2.00, 7.8, 3.6, 2.0, 1.9, 1.0, vec3(0.32, 0.26, 0.16), vec3(0.18, 0.62, 0.24), 2.0, 12.0, w_cam_eye);

  // 25..42: 18 Sculpted 3D Hero Wildflower Clusters distributed cleanly across Hyperbolic Conic Shells
  i_opt_s = pn.poly_hyp_focal_sides(in 4, in 24, in 1.35);
  i_fl = 0; f_fx = 0.0; f_fz = 0.0; f_fh = 1.0; f_ftype = 0.0;
  for i_fl in 0..18 {
    p_hyp = pn.poly_hyp_fwd_conic(in i_opt_s, in (i_fl + 2) * 3, in 1.35, in 1.0);
    f_ang = float(i_fl) * 0.34906585 + 0.28;
    f_rad_fl = 4.6 + fract(abs(p_hyp.x) * 0.37) * 11.5;
    f_fx = cos(f_ang) * f_rad_fl;
    f_fz = sin(f_ang) * f_rad_fl;
    if distance(vec2(f_fx, f_fz), vec2(15.5, 11.5)) < 6.8 { f_fx = -f_fx; }
    f_fh = sample_terr_height(in l_terr, in f_fx, in f_fz);
    f_ftype = float(i_fl % 3);
    w_fc = vec3(0.95, 0.18, 0.16);
    if i_fl % 3 == 1 { w_fc = vec3(0.98, 0.96, 0.92); }
    else if i_fl % 3 == 2 { w_fc = vec3(0.58, 0.34, 0.94); }
    push_obj(inout l_objs, f_fx, f_fh, f_fz, 0.88, 3.0, float(i_fl), 1.35, vec3(0.14, 0.56, 0.20), w_fc, f_ftype, float(i_fl), w_cam_eye);
  }

  // 43..49: 7 Collectible Glowing Lucky Golden 4-Leaf Clovers (index i_c = 0..6 in l_st[16..22])
  i_cl = 0; f_cx = 0.0; f_cz = 0.0; f_ch = 1.0;
  for i_cl in 0..7 {
    if l_st[16 + i_cl] < 0.5 {
      if i_cl < 5 {
        f_ang = float(i_cl) * 1.2566 + 0.5;
        f_cx = cos(f_ang) * (5.5 + float(i_cl) * 2.1);
        f_cz = sin(f_ang) * (5.5 + float(i_cl) * 2.1);
        f_ch = sample_terr_height(in l_terr, in f_cx, in f_cz);
      } else if i_cl == 5 {
        f_cx = 10.5; f_cz = 9.5; f_ch = sample_terr_height(in l_terr, in f_cx, in f_cz);
      } else {
        f_cx = -2.2; f_cz = -4.2; f_ch = -2.65; // 1 secret lucky clover inside underground home!
      }
      push_obj(inout l_objs, f_cx, f_ch, f_cz, 0.72, 3.0, float(i_cl), 1.45, vec3(0.18, 0.74, 0.26), vec3(1.0, 0.86, 0.22), 3.0, float(i_cl), w_cam_eye);
    }
  }

  // 50..55: Cozy Underground Home 3D Furniture (Hearth, Pot of Gold, Workbench, Table, Bed, Glow Sconces)
  push_obj(inout l_objs, -4.75, -2.65, -3.50, 1.55, 4.0, 0.0, 1.0, vec3(0.42, 0.38, 0.34), vec3(1.0, 0.58, 0.14), 0.0, 0.0, w_cam_eye);
  push_obj(inout l_objs, -3.55, -2.65, -5.25, 0.85, 4.0, 0.2, 1.0, vec3(0.16, 0.16, 0.18), vec3(1.0, 0.84, 0.16), 1.0, 0.0, w_cam_eye);
  push_obj(inout l_objs, 4.25, -2.65, -4.60, 1.35, 4.0, 0.0, 1.0, vec3(0.50, 0.34, 0.18), vec3(1.0, 0.88, 0.42), 2.0, 0.0, w_cam_eye);
  push_obj(inout l_objs, 2.35, -2.65, -2.10, 1.05, 4.0, 0.0, 1.0, vec3(0.54, 0.36, 0.18), vec3(0.92, 0.52, 0.22), 3.0, 0.0, w_cam_eye);
  push_obj(inout l_objs, 3.90, -2.65, -0.35, 1.35, 4.0, 0.0, 1.0, vec3(0.46, 0.30, 0.16), vec3(0.14, 0.60, 0.26), 4.0, 0.0, w_cam_eye);
  push_obj(inout l_objs, 4.90, -0.80, -4.50, 0.48, 4.0, 0.0, 1.0, vec3(0.24, 0.58, 0.32), vec3(1.0, 0.92, 0.48), 5.0, 0.0, w_cam_eye);
  push_obj(inout l_objs, 4.90, -0.80, 0.20, 0.48, 4.0, 0.0, 1.0, vec3(0.24, 0.58, 0.32), vec3(0.75, 1.0, 0.52), 5.0, 1.0, w_cam_eye);

  // Fairy Standing Stones Ring (-16, -13) + Animated Meadow Butterflies
  for i_st_k in 0..4 {
    f_sa = float(i_st_k) * 1.5708 + 0.4;
    f_sx = -16.0 + cos(f_sa) * 3.8; f_sz = -13.0 + sin(f_sa) * 3.8;
    push_obj(inout l_objs, f_sx, sample_terr_height(in l_terr, in f_sx, in f_sz), f_sz, 1.35, 5.0, f_sa, 1.0, vec3(0.42, 0.44, 0.42), vec3(0.22, 0.52, 0.26), 0.0, float(i_st_k), w_cam_eye);
  }
  for i_bf in 0..5 {
    f_bx = -5.5 + float(i_bf) * 3.0 + sin(f_time * 1.6 + float(i_bf)) * 1.6;
    f_bz = 4.2 + float(i_bf % 2) * 3.5 + cos(f_time * 1.3 + float(i_bf)) * 1.4;
    f_bh = sample_terr_height(in l_terr, in f_bx, in f_bz) + 0.65 + 0.22 * sin(f_time * 3.2 + float(i_bf));
    push_obj(inout l_objs, f_bx, f_bh, f_bz, 0.32, 5.0, f_time + float(i_bf), 1.0, vec3(0.98, 0.72, 0.18), vec3(0.98, 0.58, 0.88), 1.0, float(i_bf), w_cam_eye);
  }

  i_total = int(min(float((l_objs.len() - 1) / 20), 94.0));
  l_objs[0] = float(i_total);
  bin_objects_into_tiles(in l_objs, in w_cam_eye, in w_cr, in w_cu, in w_cf, in f_fb_w, in f_fb_h, in f_focal, out l_tiles);
}

// ---------------------------------------------------------------------------
// 6. State Management, Physics Step & Dual-Realm Anti-Clip Camera
// ---------------------------------------------------------------------------

fn reset_lep_state(out l_st, in l_terr) -> void {
  l_st.clear();
  // 0..2: pos xyz, 3: vy, 4: yaw, 5: gait, 6: speed, 7: dance_mode(0..3), 8: inside(0/1),
  // 9: celebrate_timer, 10: door_ang(0..1.85), 11: head_yaw, 12: squash, 13: door_target(0/1.85),
  // 14: tod(0..2), 15: clovers_collected, 16..22: clover_flags, 23: flowers_discovered, 24..31: species_flags, 32: grounded
  for i_k in 0..36 { l_st.push(0.0); }
  f_h0 = sample_terr_height(in l_terr, in -1.8, in 2.8);
  l_st[0] = -1.8; l_st[1] = f_h0; l_st[2] = 2.8;
  l_st[4] = 2.60;
  l_st[7] = 1.0; // Start happily dancing the Irish Jig in front of his burrow knoll!
  l_st[10] = 0.0; l_st[13] = 0.0;
  l_st[23] = 1.0; l_st[24] = 1.0;
  l_st[32] = 1.0;
}

fn clamp_cam_dual_realm(in l_terr, in w_pivot, in f_lep_y, inout w_eye) -> void {
  b_in_underground = f_lep_y < 1.15;
  if b_in_underground {
    // Clamp camera comfortably inside underground burrow room OR staircase shaft
    f_cy = clamp(w_eye.y, -2.35, 0.78);
    if abs(w_pivot.x) < 1.1 && w_pivot.z > -1.4 && w_pivot.z < 1.2 && f_lep_y > -0.6 {
      f_cy = clamp(w_eye.y, -1.2, 2.8);
    }
    w_eye = vec3(
      clamp(w_eye.x, -5.15, 5.15),
      f_cy,
      clamp(w_eye.z, -6.55, 2.15)
    );
    return;
  }
  f_safe = 1.0;
  f_t = 0.0; w_p = w_eye; f_th = 0.0;
  for i_k in 1..13 {
    f_t = float(i_k) / 12.0;
    w_p = mix(w_pivot, w_eye, f_t);
    f_th = max(sample_terr_height(in l_terr, in w_p.x, in w_p.z), 0.35);
    if w_p.y < f_th + 0.42 {
      f_safe = min(f_safe, max((float(i_k - 1) / 12.0) * 0.90, 0.16));
    }
  }
  if f_safe < 0.999 { w_eye = mix(w_pivot, w_eye, f_safe); }
  f_min_y = max(sample_terr_height(in l_terr, in w_eye.x, in w_eye.z), 0.35) + 0.48;
  if w_eye.y < f_min_y { w_eye = vec3(w_eye.x, f_min_y, w_eye.z); }
}

fn step_lep_sim(
  in l_terr, in f_dt,
  in f_mx, in f_mz, in b_sprint, in b_jump,
  in f_cam_yaw, inout l_st
) -> void {
  // Smoothly animate Hinged Oak Floor Door toward target (0.0 closed <-> 1.85 open)
  l_st[10] = mix(l_st[10], l_st[13], clamp(f_dt * 6.5, 0.0, 1.0));
  if l_st[9] > 0.0 { l_st[9] = max(l_st[9] - f_dt * 1.6, 0.0); }
  l_st[12] = mix(l_st[12], 0.0, clamp(f_dt * 10.0, 0.0, 1.0));

  f_in_len = sqrt(f_mx * f_mx + f_mz * f_mz);
  f_max_spd = select(b_sprint, 7.8, 5.2);
  f_tgt_spd = 0.0;
  if f_in_len > 0.08 {
    p_mv = e3.cam_relative_move_xz(in vec3(sin(f_cam_yaw), 0.0, cos(f_cam_yaw)), in f_mx, in f_mz);
    f_tgt_yaw = atan2(p_mv.x, p_mv.y);
    f_dyaw = modf(f_tgt_yaw - l_st[4] + 3.1415926535, 6.283185307) - 3.1415926535;
    l_st[4] = l_st[4] + f_dyaw * clamp(f_dt * 10.0, 0.0, 1.0);
    f_tgt_spd = f_max_spd * clamp(f_in_len, 0.0, 1.0);
    if l_st[7] > 0.5 && f_tgt_spd > 0.4 { l_st[7] = 0.0; } // Moving gently transitions out of stationary dance
  }

  l_st[6] = mix(l_st[6], f_tgt_spd, clamp(f_dt * 9.0, 0.0, 1.0));
  l_st[5] += (l_st[6] * 2.6) * f_dt;

  i_sub = ph.substep_count(in f_dt, in 0.0167, in 4);
  f_sdt = f_dt / float(i_sub);
  b_in_home = false;
  for i_s in 0..i_sub {
    f_nx = l_st[0] + sin(l_st[4]) * l_st[6] * f_sdt;
    f_nz = l_st[2] + cos(l_st[4]) * l_st[6] * f_sdt;
    resolve_player_collisions(l_st[1], l_st[10], l_st[8] > 0.5, inout f_nx, inout f_nz, in 0.34);
    f_ny = l_st[1] + l_st[3] * f_sdt;
    l_st[3] -= 18.0 * f_sdt;
    f_floor_h = walk_floor_height(in l_terr, in f_nx, in f_ny, in f_nz, in l_st[10], out b_in_home);
    if f_ny <= f_floor_h + 0.02 {
      if l_st[3] < -4.2 { l_st[12] = clamp(-l_st[3] * 0.10, 0.0, 0.85); }
      f_ny = f_floor_h;
      l_st[3] = 0.0;
      l_st[32] = 1.0;
    } else {
      l_st[32] = 0.0;
    }
    l_st[0] = f_nx; l_st[1] = f_ny; l_st[2] = f_nz;
    l_st[8] = select(b_in_home, 1.0, 0.0);
  }
  if b_jump && l_st[32] > 0.5 {
    l_st[3] = 6.8;
    l_st[32] = 0.0;
    l_st[9] = max(l_st[9], 0.45);
  }

  // Check Lucky Golden 4-Leaf Clover Pickups & Automatic Meadow Botanical Discovery
  i_cl = 0; f_cx = 0.0; f_cz = 0.0;
  for i_cl in 0..7 {
    if l_st[16 + i_cl] < 0.5 {
      if i_cl < 5 {
        f_ang = float(i_cl) * 1.2566 + 0.5;
        f_cx = cos(f_ang) * (5.5 + float(i_cl) * 2.1);
        f_cz = sin(f_ang) * (5.5 + float(i_cl) * 2.1);
      } else if i_cl == 5 { f_cx = 10.5; f_cz = 9.5; }
      else { f_cx = -2.2; f_cz = -4.2; }
      if distance(vec2(l_st[0], l_st[2]), vec2(f_cx, f_cz)) < 0.95 && (i_cl < 6 || l_st[1] < 0.0) {
        l_st[16 + i_cl] = 1.0;
        l_st[15] += 1.0;
        l_st[9] = 1.0;
      }
    }
  }
  if l_st[8] < 0.5 {
    i_zone_sp = int(floor(fract(sin(floor(l_st[0] * 0.24) * 12.7 + floor(l_st[2] * 0.24) * 31.3) * 437.58) * 8.0)) % 8;
    if i_zone_sp >= 0 && i_zone_sp < 8 && l_st[24 + i_zone_sp] < 0.5 {
      l_st[24 + i_zone_sp] = 1.0;
      l_st[23] += 1.0;
    }
  }
}

// ---------------------------------------------------------------------------
// 7. Native 720p Crisp Glass HUD + Interactive Smoke Test + Game Loop
// ---------------------------------------------------------------------------

fn draw_hud(
  in i_win, in l_st, in f_fps, in f_cpu_ms, in b_gpu_boost, in s_hint, in s_toast
) -> void {
  game_hud_begin(i_win);
  game_hud_rect(i_win, 18, 16, 470, 86, 12, 24, 18, 178);
  game_hud_text(i_win, "CLOVER GLEN 3D | " + dance_name(int(l_st[7])), 32, 26, 165, 255, 185, 2);
  s_door = "DOOR: CLOSED [E]"; if l_st[13] > 0.5 { s_door = "DOOR: OPEN [E]"; }
  game_hud_text(i_win, zone_name_at(l_st[0], l_st[1], l_st[2]) + " | " + s_door, 32, 54, 245, 242, 210, 1);
  game_hud_text(i_win, "Clovers " + str(int(l_st[15])) + "/7  |  Wildflowers " + str(int(l_st[23])) + "/8  |  " + tod_name(int(l_st[14])), 32, 78, 255, 224, 120, 1);

  s_g = "ON"; if !b_gpu_boost { s_g = "OFF"; }
  game_hud_rect(i_win, 898, 16, 364, 54, 12, 24, 18, 178);
  game_hud_text(i_win, "FPS " + str(int(f_fps + 0.5)) + " (" + str(int(f_cpu_ms + 0.5)) + "ms) | GLSL [G]: " + s_g, 912, 26, 172, 248, 200, 1);
  game_hud_text(i_win, "[WASD] Walk  [J/1/2/3] Dance  [E] Floor Door  [N] Time", 912, 46, 205, 228, 210, 1);

  if str_len(s_toast) > 0 {
    game_hud_rect(i_win, 360, 114, 560, 42, 18, 38, 24, 205);
    game_hud_text(i_win, s_toast, 386, 128, 255, 232, 130, 2);
  }
  game_hud_rect(i_win, 18, 668, 1244, 36, 12, 24, 18, 170);
  game_hud_text(i_win, s_hint, 34, 678, 215, 245, 225, 1);
  game_hud_end(i_win);
}

fn run_smoke_test() -> i64 {
  i_rw = 480; i_rh = 270;
  g_fb @stack(framebuffer) = img(i_rw, i_rh);
  l_terr[263000] @stack(meadow_map) = [];
  l_cam[64] @stack(frame_scene) = [];
  pin l_cam -> @cache[0];
  l_objs[2000] @stack(frame_scene) = [];
  l_tiles[7600] @stack(frame_scene) = [];
  l_st[40] @stack(hud_scratch) = [];

  f_comp = 0.0;
  bake_meadow_terrain(out l_terr, out f_comp);
  reset_lep_state(out l_st, in l_terr);
  i_win = game_create("Clover Glen 3D Smoke", 1280, 720, true);

  // Scene 1: Wildflower Meadow + Dancing Leprechaun in front of Closed Oak Floor Door
  w_piv = vec3(l_st[0], l_st[1] + 0.72, l_st[2]);
  w_eye = w_piv + e3.orbit_cam_pos(in vec3(0.0, 0.0, 0.0), in 2.65, in 0.24, in 4.35);
  clamp_cam_dual_realm(in l_terr, in w_piv, in l_st[1], inout w_eye);
  f_t0 = clock_ms();
  prepare_scene(in l_terr, in l_st, in 1.2, in w_eye, in w_piv, in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_meadow_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  f_ms1 = clock_ms() - f_t0;
  g_fb.save_bmp("games/clover_glen_meadow.bmp");
  print("SCENE 1 MEADOW ms=" + str(int(f_ms1 + 0.5)) + " tspline_comp=" + str(int(f_comp)) + "x");

  // Scene 2: Meadow Hero Irish Jig + Heel-Click Close-Up amid Poppies, Daisies & Edge Trees
  l_st[0] = 3.2; l_st[2] = 5.4; l_st[1] = sample_terr_height(in l_terr, in l_st[0], in l_st[2]);
  l_st[4] = 2.75; l_st[7] = 1.0;
  w_piv = vec3(l_st[0], l_st[1] + 0.72, l_st[2]);
  w_eye = w_piv + e3.orbit_cam_pos(in vec3(0.0, 0.0, 0.0), in 3.05, in 0.22, in 3.25);
  clamp_cam_dual_realm(in l_terr, in w_piv, in l_st[1], inout w_eye);
  prepare_scene(in l_terr, in l_st, in 2.35, in w_eye, in w_piv, in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_meadow_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  g_fb.save_bmp("games/clover_glen_dance.bmp");
  print("SCENE 2 DANCE OK");

  // Scene 3: Hinged Oak Floor Door SWUNG OPEN showing Descending 8-Step Oak Staircase into Underground Home
  l_st[0] = -1.35; l_st[2] = 1.85; l_st[1] = sample_terr_height(in l_terr, in l_st[0], in l_st[2]);
  l_st[4] = 1.10; l_st[7] = 0.0; l_st[10] = 1.82; l_st[13] = 1.85;
  w_piv = vec3(0.15, 1.55, 0.20);
  w_eye = vec3(0.85, 4.10, 3.60);
  prepare_scene(in l_terr, in l_st, in 3.0, in w_eye, in w_piv, in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_meadow_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  g_fb.save_bmp("games/clover_glen_door_open.bmp");
  print("SCENE 3 DOOR OPEN OK");

  // Scene 4: Inside Cozy Underground Burrow Home (Leprechaun Dancing by Fireplace, Pot of Gold, Rug & Open Skylight Stairs)
  l_st[0] = -0.55; l_st[1] = -2.65; l_st[2] = -3.85; l_st[4] = 0.35; l_st[7] = 2.0; l_st[8] = 1.0; l_st[10] = 1.82;
  w_piv = vec3(-1.45, -1.65, -3.95);
  w_eye = vec3(3.15, -0.45, -0.65);
  clamp_cam_dual_realm(in l_terr, in w_piv, in l_st[1], inout w_eye);
  prepare_scene(in l_terr, in l_st, in 4.1, in w_eye, in w_piv, in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_meadow_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  g_fb.save_bmp("games/clover_glen_home_inside.bmp");
  print("SCENE 4 HOME INSIDE OK");

  // Scene 5: Golden Rainbow Dusk Vista over Full Meadow, Brook & Edge Trees + HUD Present
  l_st[0] = 5.5; l_st[2] = 6.5; l_st[1] = sample_terr_height(in l_terr, in l_st[0], in l_st[2]);
  l_st[4] = 2.5; l_st[7] = 3.0; l_st[8] = 0.0; l_st[14] = 1.0;
  w_piv = vec3(l_st[0], l_st[1] + 0.80, l_st[2]);
  w_eye = vec3(-2.5, 4.6, 13.5);
  prepare_scene(in l_terr, in l_st, in 5.2, in w_eye, in w_piv, in 1.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_meadow_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  draw_hud(i_win, in l_st, 60.0, f_ms1, true, in "Smoke Vista", in "Lucky 4-Leaf Clover Found!");
  game_present(i_win, in g_fb, 0.34, 0.0, 0.25, 0.30, true);
  g_fb.save_bmp("games/clover_glen_twilight.bmp");

  print("SCENE 5 DUSK RAINBOW OK | HUD_GC=" + reflect_stack_info("hud_scratch"));
  game_destroy(i_win);
  print("CLOVER GLEN 3D SMOKE TEST OK");
  return 0;
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  i_tile_k = e3.ecstatica_hf_tile_key(in 5, in 3, in 0);
  if s_ai == "status" {
    print("{\"app\":\"Clover Glen 3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"res\":\"1280x720\",\"render\":\"480x270_catrom_fxaa\",\"offline\":true}");
    return 0;
  }
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || s_ai == "smoke" {
    return run_smoke_test();
  }

  l_terr[263000] @stack(meadow_map) = [];
  f_comp = 0.0;
  bake_meadow_terrain(out l_terr, out f_comp);

  i_win = game_create("Clover Glen 3D — Leprechaun Meadow & Underground Home", 1280, 720, false);
  if i_win < 0 { return 1; }

  g_fb @stack(framebuffer) = img(480, 270);
  l_cam[64] @stack(frame_scene) = [];
  pin l_cam -> @cache[0];
  l_objs[2000] @stack(frame_scene) = [];
  l_tiles[7600] @stack(frame_scene) = [];
  l_st[40] @stack(hud_scratch) = [];
  reset_lep_state(out l_st, in l_terr);

  f_cam_yaw = 2.95; f_cam_pitch = 0.28; f_cam_dist = 4.4;
  w_cam_eye = vec3(l_st[0], l_st[1] + 2.0, l_st[2] + 4.4);
  b_gpu_boost = true; b_run = true; b_drag = false; i_pmx = -1; i_pmy = -1;
  f_last_ms = clock_ms(); f_time = 0.0; f_fps = 60.0; f_cpu_ms = 10.0; f_toast_t = 2.8;
  s_toast = "Welcome to Clover Glen! Press [E] at the oak door to explore underground!";
  s_hint = "[WASD] Walk  [Shift] Sprint  [Space] Leap  [J/1/2/3] Jig/Reel/Click  [E] Open/Close Oak Floor Door  [Mouse Drag/Wheel] Orbit  [N] Sky  [Esc] Quit";

  while @bound(10000000) (b_run && game_poll(i_win) == 1) {
    f_now = clock_ms();
    f_dt = clamp((f_now - f_last_ms) * 0.001, 0.002, 0.048);
    f_last_ms = f_now;
    f_time += f_dt;
    f_fps = mix(f_fps, 1.0 / max(f_dt, 0.004), 0.12);
    if f_toast_t > 0.0 { f_toast_t -= f_dt; if f_toast_t <= 0.0 { s_toast = ""; } }

    if game_key_pressed(27) { b_run = false; }
    if game_key_pressed(71) { b_gpu_boost = !b_gpu_boost; }
    if game_key_pressed(78) { l_st[14] = float((int(l_st[14]) + 1) % 3); s_toast = "Time of Day: " + tod_name(int(l_st[14])); f_toast_t = 2.0; }
    if game_key_pressed(74) {
      i_nd = int(l_st[7]) + 1;
      if i_nd > 3 { i_nd = 0; }
      l_st[7] = float(i_nd);
      s_toast = "Dance Style: " + dance_name(i_nd);
      f_toast_t = 2.0;
    }
    if game_key_pressed(49) { l_st[7] = 1.0; s_toast = "Irish Jig!"; f_toast_t = 1.6; }
    if game_key_pressed(50) { l_st[7] = 2.0; s_toast = "Clover Reel Spin!"; f_toast_t = 1.6; }
    if game_key_pressed(51) { l_st[7] = 3.0; s_toast = "Heel-Click Leap!"; f_toast_t = 1.6; }
    if game_key_pressed(69) {
      // Open/Close Oak Floor Door if near knoll/stairs, or scoop Gold Coin from Pot of Gold inside!
      if distance(vec2(l_st[0], l_st[2]), vec2(-3.55, -5.25)) < 1.85 && l_st[8] > 0.5 {
        l_st[9] = 1.0; l_st[7] = 3.0; s_toast = "Pot o' Gold Cheers! Lucky Leprechaun!"; f_toast_t = 2.4;
      } else {
        if l_st[13] < 0.5 { l_st[13] = 1.85; s_toast = "Oak Floor Door Opened! Walk into the doorway to descend!"; }
        else { l_st[13] = 0.0; s_toast = "Oak Floor Door Closed!"; }
        f_toast_t = 2.6;
      }
    }

    if game_key_down(81) { f_cam_yaw += 1.8 * f_dt; }
    if game_key_down(82) { f_cam_yaw -= 1.8 * f_dt; }
    i_mbtn = game_mouse_buttons(i_win);
    i_mx = game_mouse_x(i_win);
    i_my = game_mouse_y(i_win);
    if (i_mbtn % 2) == 1 && i_mx >= 0 && i_my >= 0 {
      if b_drag {
        f_cam_yaw -= float(i_mx - i_pmx) * 0.008;
        f_cam_pitch = clamp(f_cam_pitch + float(i_my - i_pmy) * 0.006, 0.06, 1.15);
      }
      b_drag = true; i_pmx = i_mx; i_pmy = i_my;
    } else { b_drag = false; }
    i_wh = game_mouse_wheel(i_win);
    if i_wh != 0 { f_cam_dist = clamp(f_cam_dist - float(i_wh) * 0.35, 2.2, 8.5); }

    f_mx = 0.0; f_mz = 0.0;
    if game_key_down(87) || game_key_down(38) { f_mz += 1.0; }
    if game_key_down(83) || game_key_down(40) { f_mz -= 1.0; }
    if game_key_down(65) || game_key_down(37) { f_mx -= 1.0; }
    if game_key_down(68) || game_key_down(39) { f_mx += 1.0; }
    b_spr = game_key_down(16);
    b_jmp = game_key_pressed(32);

    step_lep_sim(in l_terr, in f_dt, in f_mx, in f_mz, in b_spr, in b_jmp, in f_cam_yaw, inout l_st);

    w_piv = vec3(l_st[0], l_st[1] + 0.72, l_st[2]);
    f_eff_dist = select(l_st[8] > 0.5, min(f_cam_dist, 3.35), f_cam_dist);
    w_tgt_eye = w_piv + e3.orbit_cam_pos(in vec3(0.0, 0.0, 0.0), in f_cam_yaw + 3.14159265, in f_cam_pitch, in f_eff_dist);
    clamp_cam_dual_realm(in l_terr, in w_piv, in l_st[1], inout w_tgt_eye);
    w_cam_eye = e3.spring_cam_follow(in w_cam_eye, in w_tgt_eye, in 14.0, in f_dt);
    clamp_cam_dual_realm(in l_terr, in w_piv, in l_st[1], inout w_cam_eye);

    f_tr = clock_ms();
    prepare_scene(in l_terr, in l_st, in f_time, in w_cam_eye, in w_piv, in l_st[14], in 480.0, in 270.0, out l_cam, out l_objs, out l_tiles);
    dispatch(render_meadow_frame, 480, 270, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
    f_cpu_ms = mix(f_cpu_ms, clock_ms() - f_tr, 0.16);

    draw_hud(i_win, in l_st, f_fps, f_cpu_ms, b_gpu_boost, in s_hint, in s_toast);
    game_present(i_win, in g_fb, select(b_gpu_boost, 0.34, 0.0), 0.0, 0.25, 0.30, b_gpu_boost);
    game_sleep_ms(1);
  }
  game_destroy(i_win);
  return 0;
}
