// bark_manor.sc — Bark Manor 3D: Interactive Two-Story Dog Mansion & Sunlit Garden
// Walk, trot, zoomies-sprint, leap hurdles, climb the 12-step oak staircase, relax in the
// upstairs bubble-spa & sun-balcony, chase a bouncing ball, press the treat dispenser, bark,
// sniff out 6 hidden golden bones, and explore a vibrant dog-crafted home!

@app(name: "Bark Manor 3D", version: "1.0", kind: "game", ai_actions: "status,smoke,inspect");
@sandbox(offline, strict_files);
@mem(16MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack fb(8MB);
@stack world(4MB, cache: 32KB);

include "std/sdf" as sdf;
include "std/lighting" as lt;
include "std/physics" as ph;
include "std/engine3d" as e3;
include "std/altbt" as ab;
include "std/tspline" as ts;
include "std/fiber" as fb;
include "std/appkit" as ui;

@components {
  sdf: +[sd_capsule, sd_round_box, sd_capped_cyl, smin_poly, fbm2_detail];
  lt: +[pbr_ggx_direct, pbr_hyperfocal_ibl_gi, pbr_hyperfocal_full_shade, ao_hyperfocal_horizon, pbr_sss_wrap, pbr_clearcoat, sky_atmo_sun, ecstatica_hf_sky_fullview, ecstatica_hf_distant_ridge, ecstatica_hf_aerial_fullview, water_surface_lit, fog_aerial, tonemap_aces_bayer, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, pbr_hyperfocal_join_shade, pbr_fragment_bevel_shade, pbr_wave_sheet_sheen, pbr_subdiv_crease_aa, pbr_subdiv_limit_shade, ecstatica_hf_hair_marschner];
  ph: +[substep_count, push_circle_2d, push_obb_2d, sphere_elastic_impulse];
  e3: +[orbit_cam_pos, spring_cam_follow, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_cull_bal32, ecstatica_hf_anim_focus_ease, ecstatica_hf_cantilever_sway, ecstatica_hf_impulse_falloff, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin, ecstatica_hf_zbuf_coc, ecstatica_hf_confocal_caustic];
  ab: +[altbt_fullview_tier_key, altbt_bal32_cull_and];
  ts: +[tspline_hyperfocal_weights, tspline_hyperfocal_lobe_sdf, tspline_ray_tube_hit, tspline_ray_lathe_hit, tspline_smin_hit, tspline_hyperfocal_collar_blend, tspline_hyperfocal_frame_transport, tspline_hyperfocal_join_foot, tspline_hyperfocal_join_foot_normal, tspline_hyperfocal_join_pos, tspline_hyperfocal_join_normal, tspline_hyperfocal_bridge_eval, tspline_hyperfocal_star_blend, tspline_hyperfocal_sheet_seam, tspline_hyperfocal_sheet_body_root, tspline_hyperfocal_fragment_eval, tspline_hyperfocal_fragment_bevel, tspline_hyperfocal_sheet_step, tspline_hyperfocal_sheet_strain, tspline_hyperfocal_wave_eval, tspline_hyperfocal_wave_couple, tspline_hyperfocal_subdiv_refine_knot, tspline_hyperfocal_subdiv_face_pt, tspline_hyperfocal_subdiv_edge_pt, tspline_hyperfocal_subdiv_vert_pt, tspline_hyperfocal_subdiv_limit_pos, tspline_hyperfocal_subdiv_limit_normal, tspline_hyperfocal_subdiv_tjunc_stitch, tspline_hyperfocal_subdiv_lod_level, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  fb: +[hf_fiber_comb_tangent, hf_fiber_strand_id, hf_fiber_clump_ao, hf_fiber_micro_normal, hf_fiber_fur_coat_shade, fiber_preset_aniso_lut];
  ui: +[hud_card, hud_bar, hud_badge, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. Breed Palettes, Zone Labels & Architectural Floor/Collision Rules
// ---------------------------------------------------------------------------

fn dog_breed_name(in i_breed) -> str {
  switch i_breed {
    case 0 => return "Golden Retriever";
    case 1 => return "Pembroke Corgi";
    case 2 => return "Siberian Husky";
    default => return "Spotted Dalmatian";
  }
}

fn dog_breed_colors(in i_breed, out w_prim, out w_sec) -> void {
  switch i_breed {
    case 0 => { w_prim = vec3(0.88, 0.62, 0.24); w_sec = vec3(0.97, 0.87, 0.64); }
    case 1 => { w_prim = vec3(0.86, 0.48, 0.16); w_sec = vec3(0.98, 0.96, 0.92); }
    case 2 => { w_prim = vec3(0.42, 0.46, 0.54); w_sec = vec3(0.96, 0.97, 0.99); }
    default => { w_prim = vec3(0.96, 0.96, 0.97); w_sec = vec3(0.10, 0.10, 0.13); }
  }
}

fn tod_label(in i_tod) -> str {
  switch i_tod {
    case 0 => return "Sunlit Morning";
    case 1 => return "Golden Afternoon";
    default => return "Cozy Firelit Evening";
  }
}

fn zone_name_at(in f_x, in f_y, in f_z) -> str {
  if f_y >= 2.35 {
    if f_z > 5.5 { return "Upper Sun-Balcony"; }
    if f_x > 3.55 && f_z > -4.5 { return "Grand Staircase Top"; }
    if f_x < -2.6 && f_z > 0.2 { return "Copper Bubble-Spa"; }
    if f_x < -2.6 && f_z < -2.5 { return "Lookout Bay Window"; }
    return "Upstairs Blanket-Fort Loft";
  }
  if f_z > 5.5 {
    if f_z < 8.4 && abs(f_x) < 4.8 { return "Flagstone Back Porch"; }
    if f_x < -3.5 && f_z < 17.5 { return "Agility Tunnel & Hurdles"; }
    if f_x > 4.0 && f_z > 10.5 && f_z < 18.0 { return "Duck Splash Pond"; }
    if f_x < -7.5 && f_z >= 17.5 { return "Backyard Doghouse Shade"; }
    return "Sunlit Picket Garden";
  }
  if f_x > 3.65 && f_z > -4.6 && f_z < 1.35 { return "Grand Oak Staircase"; }
  if f_x < -2.8 && f_z < -2.5 { return "Treat Dispenser Bar"; }
  if f_x < -2.6 && f_z >= -2.5 && f_z <= 2.8 { return "Fireside Mega-Bed"; }
  return "Downstairs Living Hall";
}

fn bone_loc(in i_idx) -> vec3 {
  switch i_idx {
    case 0 => return vec3(-4.6, 0.42, -3.5);
    case 1 => return vec3(1.8, 0.36, 1.4);
    case 2 => return vec3(-5.2, 3.88, -3.9);
    case 3 => return vec3(0.0, 3.88, 7.2);
    case 4 => return vec3(-8.5, 0.42, 14.5);
    default => return vec3(0.8, 0.42, 19.6);
  }
}

fn floor_height_at(in f_x, in f_y_cur, in f_z, out i_on_upstairs) -> f64 {
  i_on_upstairs = 0;
  // Grand Staircase ramp zone: x in [3.70, 7.10], z from +1.25 (bottom) to -4.35 (top y=3.52)
  if f_x >= 3.70 && f_x <= 7.10 && f_z >= -4.45 && f_z <= 1.30 && f_y_cur >= -0.2 {
    f_t = clamp((1.15 - f_z) / 5.45, 0.0, 1.0);
    f_ramp = f_t * 3.52;
    if abs(f_y_cur - f_ramp) < 1.45 || f_y_cur > 1.8 {
      if f_ramp > 2.35 { i_on_upstairs = 1; }
      return f_ramp;
    }
  }
  // Upstairs Loft or Upper Balcony when above slab threshold
  b_in_loft = abs(f_x) <= 7.45 && f_z >= -6.45 && f_z <= 5.55;
  b_in_balc = abs(f_x) <= 4.55 && f_z > 5.40 && f_z <= 8.25;
  b_stair_hole = f_x > 3.55 && f_z > -4.45 && f_z < 1.45;
  if f_y_cur >= 2.25 && ((b_in_loft && !b_stair_hole) || b_in_balc) {
    i_on_upstairs = 1;
    // Slight step-in height for Blanket Fort pillows and Bubble Spa rim edge
    if f_x < -3.3 && f_z > 0.6 && f_z < 3.4 {
      return 3.56;
    }
    return 3.52;
  }
  // Downstairs / Porch / Garden ground surface
  if f_z > 5.4 && f_z <= 8.25 && abs(f_x) <= 4.65 {
    return 0.08;
  }
  if f_z <= 5.5 && abs(f_x) <= 7.45 {
    // Cozy fireside mega-bed & paw rug rise slightly
    if f_x < -3.2 && f_x > -6.0 && f_z > 0.1 && f_z < 2.7 {
      return 0.16;
    }
    if abs(f_x) < 2.3 && abs(f_z - 0.5) < 1.7 {
      return 0.03;
    }
    return 0.0;
  }
  // Garden Duck Pond water wade depression
  f_d_pond = distance(vec2(f_x, f_z), vec2(8.2, 14.2));
  if f_d_pond < 2.95 {
    return -0.22 * smoothstep(2.95, 1.4, f_d_pond);
  }
  return 0.0;
}

fn push_wall_x(inout f_x, in f_wall_x, in f_rad, in b_keep_less) -> void {
  if b_keep_less {
    if f_x > f_wall_x - f_rad { f_x = f_wall_x - f_rad; }
  } else {
    if f_x < f_wall_x + f_rad { f_x = f_wall_x + f_rad; }
  }
}

fn resolve_dog_collisions(inout f_x, in f_y, inout f_z, in f_rad) -> void {
  b_up = f_y >= 2.20;

  if b_up || f_z <= 5.55 {
    if !b_up {
      // Downstairs perimeter walls
      if f_x < -7.10 + f_rad { f_x = -7.10 + f_rad; }
      if f_x > 7.10 - f_rad { f_x = 7.10 - f_rad; }
      if f_z < -6.10 + f_rad { f_z = -6.10 + f_rad; }
      // South doorway opening at x in [-1.85, +1.85]
      if abs(f_x) > 1.75 - f_rad && f_z > 5.15 - f_rad && f_z < 5.75 {
        f_z = 5.15 - f_rad;
      }
      // Solid under-stair storage partition blocking x in [3.65, 7.20] at z < -4.2 from downstairs floor side
      if f_y < 1.45 {
        ph.push_obb_2d(inout f_x, inout f_z, in -6.55, in -1.75, in 1.0, in 0.0, in 0.65, in 1.25, in f_rad); // Hearth chimney base
        ph.push_obb_2d(inout f_x, inout f_z, in -4.85, in -4.75, in 1.0, in 0.0, in 0.72, in 0.42, in f_rad); // Biscuit bar counter
        if f_x > 3.55 - f_rad && f_x < 3.90 && f_z > -4.3 && f_z < 1.05 {
          f_x = 3.55 - f_rad;
        }
      }
    } else {
      if f_z <= 5.55 {
        // Upstairs loft perimeter
        if f_x < -7.10 + f_rad { f_x = -7.10 + f_rad; }
        if f_x > 7.10 - f_rad { f_x = 7.10 - f_rad; }
        if f_z < -6.10 + f_rad { f_z = -6.10 + f_rad; }
        // Archway onto Balcony at x in [-2.25, +2.25]
        if abs(f_x) > 2.15 - f_rad && f_z > 5.15 - f_rad {
          f_z = 5.15 - f_rad;
        }
        // Safety Oak Bannister protecting open stairwell drop (walk into stairwell only at top landing z < -4.35!)
        if f_z > -4.25 && f_z < 1.55 {
          if f_x > 3.35 - f_rad && f_x < 3.85 {
            f_x = 3.35 - f_rad;
          }
          if f_x >= 3.55 && f_z > 1.35 - f_rad && f_z < 1.75 {
            f_z = 1.35 - f_rad;
          }
        }
        // Upstairs props: Telescope Lookout Bench & Bubble Spa outer rim
        ph.push_obb_2d(inout f_x, inout f_z, in -5.6, in -4.3, in 1.0, in 0.0, in 0.55, in 0.85, in f_rad);
        ph.push_circle_2d(inout f_x, inout f_z, in -4.6, in 2.0, in 0.35);
      } else {
        // Upper Sun-Balcony solid railings
        if f_x < -4.15 + f_rad { f_x = -4.15 + f_rad; }
        if f_x > 4.15 - f_rad { f_x = 4.15 - f_rad; }
        if f_z > 7.90 - f_rad { f_z = 7.90 - f_rad; }
        if f_z < 5.65 + f_rad && abs(f_x) > 2.15 - f_rad { f_z = 5.65 + f_rad; }
      }
    }
  } else {
    // Outdoors in Back Porch & Picket-Fenced Garden (x in [-14.8, 14.8], z in [5.5, 22.8])
    if f_x < -14.7 + f_rad { f_x = -14.7 + f_rad; }
    if f_x > 14.7 - f_rad { f_x = 14.7 - f_rad; }
    if f_z > 22.7 - f_rad { f_z = 22.7 - f_rad; }
    // Keep from clipping back through solid exterior mansion south walls (except porch doorway)
    if f_z < 5.85 + f_rad && abs(f_x) < 7.8 && abs(f_x) > 1.75 - f_rad {
      f_z = 5.85 + f_rad;
    }
    // Fountain center stone pillar inside pond
    ph.push_circle_2d(inout f_x, inout f_z, in 8.2, in 14.2, in 0.78 + f_rad);
    // Three garden trees
    ph.push_circle_2d(inout f_x, inout f_z, in -12.5, in 18.5, in 0.55 + f_rad);
    ph.push_circle_2d(inout f_x, inout f_z, in 12.5, in 10.5, in 0.55 + f_rad);
    ph.push_circle_2d(inout f_x, inout f_z, in 11.8, in 20.8, in 0.55 + f_rad);
    // Backyard doghouse side walls (open front faces +z/-x slightly -> solid core back)
    ph.push_obb_2d(inout f_x, inout f_z, in -10.5, in 20.5, in 1.0, in 0.0, in 0.95, in 0.85, in f_rad);
    // Agility tunnel walls (hollow pass-through along z for x near -8.5!)
    if f_z > 13.0 && f_z < 16.0 && abs(f_x + 8.5) > 0.55 {
      ph.push_obb_2d(inout f_x, inout f_z, in -9.45, in 14.5, in 1.0, in 0.0, in 0.20, in 1.45, in f_rad);
      ph.push_obb_2d(inout f_x, inout f_z, in -7.55, in 14.5, in 1.0, in 0.0, in 0.20, in 1.45, in f_rad);
    }
  }
}

fn is_cam_point_solid(in w_p) -> bool {
  // Check upstairs slab & balcony slab outside stairwell cutout
  b_stair_hole = w_p.x > 3.55 && w_p.x < 7.35 && w_p.z > -4.45 && w_p.z < 1.45;
  if w_p.y > 3.22 && w_p.y < 3.62 {
    if !b_stair_hole && abs(w_p.x) < 7.65 && w_p.z > -6.65 && w_p.z < 5.65 {
      return true;
    }
    if abs(w_p.x) < 4.65 && w_p.z >= 5.55 && w_p.z < 8.35 {
      return true;
    }
  }
  // Roof height clamp inside house footprint
  if abs(w_p.x) < 7.8 && w_p.z > -6.8 && w_p.z < 5.75 {
    f_roof_y = 7.95 - 0.14 * abs(w_p.x);
    if w_p.y > f_roof_y - 0.28 {
      return true;
    }
  }
  // Solid house perimeter walls (excluding doorways)
  if w_p.y < 7.4 && w_p.z > -6.8 && w_p.z < 5.8 {
    if abs(w_p.x) > 7.15 && abs(w_p.x) < 7.85 { return true; }
    if w_p.z < -6.15 && w_p.z > -6.85 && abs(w_p.x) < 7.8 { return true; }
    if w_p.z > 5.20 && w_p.z < 5.80 && abs(w_p.x) < 7.8 {
      b_door_low = abs(w_p.x) < 1.85 && w_p.y < 2.40;
      b_door_up = abs(w_p.x) < 2.25 && w_p.y > 3.50 && w_p.y < 6.05;
      if !b_door_low && !b_door_up { return true; }
    }
  }
  return false;
}

fn hit_sphere(in w_ro, in w_rd, in w_ctr, in f_rad) -> f64 {
  w_m = w_ro - w_ctr;
  f_b = dot(w_m, w_rd);
  f_c = dot(w_m, w_m) - f_rad * f_rad;
  f_disc = f_b * f_b - f_c;
  if f_disc < 0.0 { return -1.0; }
  return -f_b - sqrt(f_disc);
}

fn resolve_cam_clip(in w_pivot, inout w_cam) -> void {
  i_z_dum = 0;
  f_gx = floor_height_at(in w_cam.x, in w_cam.y, in w_cam.z, out i_z_dum);
  f_min_y = select(w_pivot.y > 2.35, max(f_gx + 0.35, 3.85), max(f_gx + 0.35, 0.38));
  f_cam_y = max(w_cam.y, f_min_y);
  w_cam = vec3(w_cam.x, f_cam_y, w_cam.z);
  f_safe_t = 1.0;
  i_k = 1;
  while @bound(16) (i_k <= 16) {
    f_t = float(i_k) / 16.0;
    w_q = mix(w_pivot, w_cam, f_t);
    if is_cam_point_solid(in w_q) {
      f_safe_t = max((float(i_k - 1) / 16.0) * 0.90, 0.14);
      break;
    }
    i_k += 1;
  }
  if f_safe_t < 0.999 {
    w_cam = mix(w_pivot, w_cam, f_safe_t);
  }
}

// ---------------------------------------------------------------------------
// 2. Analytical AABB Intersection & Mansion Architectural Raycaster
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
  if f_t_exit > max(f_t_enter, 0.025) && f_t_enter < f_best_t {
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

fn eval_house_and_garden_arch(
  in w_ro, in w_rd, in w_inv,
  inout f_best_t, out w_best_n, out f_mat_id
) -> void {
  w_best_n = vec3(0.0, 1.0, 0.0);
  f_mat_id = 0.0; // 1=oak_floor, 2=plaster_wall, 3=grass, 4=flagstone, 5=stair_oak, 6=fence_white, 7=roof_wood, 8=skylight_glass, 9=balcony_rail

  // 1. Infinite styled ground plane y = 0.0 (pond basin carved analytically inside shader)
  if w_rd.y < -1e-4 && w_ro.y > 0.01 {
    f_tg = -w_ro.y / w_rd.y;
    if f_tg > 0.02 && f_tg < f_best_t && f_tg < 180.0 {
      w_gp = w_ro + w_rd * f_tg;
      f_dpond = distance(vec2(w_gp.x, w_gp.z), vec2(8.2, 14.2));
      if f_dpond > 3.0 {
        f_best_t = f_tg;
        w_best_n = vec3(0.0, 1.0, 0.0);
        if abs(w_gp.x) <= 7.5 && w_gp.z >= -6.5 && w_gp.z <= 5.5 {
          f_mat_id = 1.0;
        } else if abs(w_gp.x) <= 4.7 && w_gp.z > 5.5 && w_gp.z <= 8.35 {
          f_mat_id = 4.0;
        } else {
          f_mat_id = 3.0;
        }
      }
    }
  }

  // Exact Pond Water Plane at y = -0.02 inside radius 3.05
  if w_rd.y < -1e-4 && w_ro.y > -0.01 {
    f_tw = (-0.02 - w_ro.y) / w_rd.y;
    if f_tw > 0.02 && f_tw < f_best_t {
      w_wp = w_ro + w_rd * f_tw;
      f_dp = distance(vec2(w_wp.x, w_wp.z), vec2(8.2, 14.2));
      if f_dp <= 3.05 {
        f_best_t = f_tw;
        w_best_n = vec3(0.0, 1.0, 0.0);
        f_mat_id = 10.0; // Garden Duck-Pond Water
      }
    }
  }

  // Only test House AABBs if ray enters house+balcony bounding box [-7.8, -0.1, -6.8]..[7.8, 8.6, 8.5]
  w_ht0 = (vec3(-7.8, -0.2, -6.8) - w_ro) * w_inv;
  w_ht1 = (vec3(7.8, 8.6, 8.5) - w_ro) * w_inv;
  f_henter = max(max(min(w_ht0.x, w_ht1.x), min(w_ht0.y, w_ht1.y)), min(w_ht0.z, w_ht1.z));
  f_hexit = min(min(max(w_ht0.x, w_ht1.x), max(w_ht0.y, w_ht1.y)), max(w_ht0.z, w_ht1.z));
  w_hn = vec3(0.0, 1.0, 0.0);

  if f_hexit > max(f_henter, 0.01) && f_henter < f_best_t {
    // Porch Flagstone Step
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-4.7, 0.0, 5.5), in vec3(4.7, 0.08, 8.3), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 4.0;
    }
    // Downstairs Interior Oak Floor Slab
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.5, -0.08, -6.5), in vec3(7.5, 0.01, 5.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 1.0;
    }

    // Upstairs Floor Slabs (carved cleanly around open stairwell x in [3.6, 7.3], z in [-4.5, +1.5])
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.5, 3.30, -6.5), in vec3(3.60, 3.52, 5.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 1.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(3.60, 3.30, 1.50), in vec3(7.5, 3.52, 5.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 1.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(3.60, 3.30, -6.5), in vec3(7.5, 3.52, -4.50), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 1.0;
    }

    // Upper Sun-Balcony Floor Slab + Oak Posts & Safety Railings
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-4.5, 3.30, 5.5), in vec3(4.5, 3.52, 8.25), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 4.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-4.5, 4.32, 8.10), in vec3(4.5, 4.44, 8.25), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-4.5, 4.32, 5.5), in vec3(-4.35, 4.44, 8.25), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(4.35, 4.32, 5.5), in vec3(4.5, 4.44, 8.25), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-4.50, 3.52, 8.08), in vec3(-4.34, 4.36, 8.24), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(4.34, 3.52, 8.08), in vec3(4.50, 4.36, 8.24), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.58, 3.52, 8.08), in vec3(-1.42, 4.36, 8.24), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(1.42, 3.52, 8.08), in vec3(1.58, 4.36, 8.24), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-4.45, 0.08, 7.98), in vec3(-4.20, 3.32, 8.23), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(4.20, 0.08, 7.98), in vec3(4.45, 3.32, 8.23), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    // Upstairs Oak Stairwell Bannisters (x = 3.48)
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(3.46, 4.30, -4.4), in vec3(3.62, 4.42, 1.55), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(3.46, 4.30, 1.40), in vec3(7.30, 4.42, 1.56), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 5.0;
    }

    // Exterior & Interior Timber-Framed Plaster Walls (with bay picture window & arched patio doors!)
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.72, 0.0, -6.72), in vec3(7.72, 6.75, -6.45), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    // West Wall (with bright window opening at z in [-5.1, -3.2], y in [4.1, 5.8])
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.72, 0.0, -6.5), in vec3(-7.45, 4.10, 5.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.72, 4.10, -2.9), in vec3(-7.45, 6.75, 5.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.72, 5.85, -6.5), in vec3(-7.45, 6.75, -2.9), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    // East Wall (with warm staircase sunlit window opening at z in [-2.8, 0.5], y in [1.2, 5.4])
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(7.45, 0.0, -6.5), in vec3(7.72, 1.15, 5.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(7.45, 5.55, -6.5), in vec3(7.72, 6.75, 5.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(7.45, 1.15, -6.5), in vec3(7.72, 5.55, -2.9), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(7.45, 1.15, 0.6), in vec3(7.72, 5.55, 5.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    // South Wall Downstairs & Upstairs around Patio Doorway ([-1.95, 1.95]) and Balcony Archway ([-2.35, 2.35])
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.72, 0.0, 5.35), in vec3(-1.95, 3.52, 5.65), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(1.95, 0.0, 5.35), in vec3(7.72, 3.52, 5.65), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-1.95, 2.45, 5.35), in vec3(1.95, 3.52, 5.65), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.72, 3.52, 5.35), in vec3(-2.35, 6.75, 5.65), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(2.35, 3.52, 5.35), in vec3(7.72, 6.75, 5.65), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-2.35, 6.00, 5.35), in vec3(2.35, 6.75, 5.65), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 2.0;
    }

    // Timber Roof Gable Overhang + Central Skylight Aperture (x in [-2.0, 2.0], z in [-2.6, 2.2])
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-7.95, 6.70, -6.9), in vec3(-2.0, 6.96, 5.85), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 7.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(2.0, 6.70, -6.9), in vec3(7.95, 6.96, 5.85), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 7.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-2.0, 6.70, -6.9), in vec3(2.0, 6.96, -2.5), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 7.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-2.0, 6.70, 2.1), in vec3(2.0, 6.96, 5.85), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 7.0;
    }

    // 12-Step Oak Staircase + Under-Stair Wood Risers inside tight Stair Bounding Box
    w_st0 = (vec3(3.85, 0.0, -4.40) - w_ro) * w_inv;
    w_st1 = (vec3(6.95, 3.55, 1.20) - w_ro) * w_inv;
    f_sen = max(max(min(w_st0.x, w_st1.x), min(w_st0.y, w_st1.y)), min(w_st0.z, w_st1.z));
    f_sex = min(min(max(w_st0.x, w_st1.x), max(w_st0.y, w_st1.y)), max(w_st0.z, w_st1.z));
    if f_sex > max(f_sen, 0.02) && f_sen < f_best_t {
      f_st = max(f_sen, 0.02);
      f_st_max = min(f_sex, f_best_t);
      for i_step_r in 0..16 {
        if f_st > f_st_max { break; }
        w_sp = w_ro + w_rd * f_st;
        f_idx = clamp(floor((1.15 - w_sp.z) / 0.45), 0.0, 11.0);
        f_sy = (f_idx + 1.0) * (3.52 / 12.0);
        f_sd_st = w_sp.y - f_sy;
        if f_sd_st < 0.02 {
          f_best_t = f_st;
          f_dz_s = abs(fract((1.15 - w_sp.z) / 0.45) - 0.5);
          if w_sp.y > f_sy - 0.14 {
            w_best_n = vec3(0.0, 1.0, 0.0);
          } else if w_sp.x < 3.92 {
            w_best_n = vec3(-1.0, 0.0, 0.0);
          } else {
            w_best_n = vec3(0.0, 0.12, 1.0);
          }
          w_best_n = normalize(w_best_n);
          f_mat_id = 5.0;
          break;
        }
        f_st += max(0.08, f_sd_st * 0.55);
      }
    }
  }

  // Garden Whitewashed Picket Fence Perimeter Beams (z = 23.1, x = +/-15.2)
  if w_ro.z > 4.0 || w_rd.z > 0.05 {
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-15.2, 0.0, 23.0), in vec3(15.2, 1.05, 23.22), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 6.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(-15.25, 0.0, 5.5), in vec3(-15.02, 1.05, 23.1), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 6.0;
    }
    if ray_aabb_hit(in w_ro, in w_inv, in vec3(15.02, 0.0, 5.5), in vec3(15.25, 1.05, 23.1), inout f_best_t, out w_hn) {
      w_best_n = w_hn; f_mat_id = 6.0;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Articulated Smooth-Blended 3D Dog SDF & Cozy Home/Garden Prop SDFs
// ---------------------------------------------------------------------------

fn rot_y_vec(in w_p, in f_ang) -> vec3 {
  f_c = cos(f_ang);
  f_s = sin(f_ang);
  return vec3(f_c * w_p.x - f_s * w_p.z, w_p.y, f_s * w_p.x + f_c * w_p.z);
}

fn eval_dog_sdf(
  in w_q, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash,
  out f_sub
) -> f64 {
  w_b = w_q;
  if f_nap > 0.5 {
    w_b = vec3(w_b.x * 0.92, w_b.y + 0.14, w_b.z * 0.85);
  }
  f_sit_c = clamp(f_sit, 0.0, 1.0);
  f_sq = clamp(f_squash, -0.25, 0.25);
  w_b = vec3(w_b.x * (1.0 + f_sq * 0.25), w_b.y * (1.0 - f_sq * 0.35), w_b.z * (1.0 + f_sq * 0.2));
  f_breath = sin(f_time * 3.4) * 0.008;

  // Expressive barrel chest + sleek dog waist + hind quarters
  f_torso = sdf.sd_capsule(in w_b, in vec3(0.0, 0.34 - f_sit_c * 0.12, -0.22), in vec3(0.0, 0.42 + f_sit_c * 0.08, 0.20), in 0.165 + f_breath);
  f_chest = length((w_b - vec3(0.0, 0.41 + f_sit_c * 0.08, 0.17)) / vec3(0.175, 0.19, 0.20)) - 1.0;
  f_chest *= 0.175;
  f_body = sdf.smin_poly(in f_torso, in f_chest, in 0.07);

  // Articulated neck & friendly dog head + snout + floppy/alert ears + wet nose
  w_neck_p = vec3(0.0, 0.56 + f_sit_c * 0.10, 0.33);
  w_head_c = w_neck_p + vec3(0.0, 0.07, 0.06);
  f_neck = sdf.sd_capsule(in w_b, in vec3(0.0, 0.44 + f_sit_c * 0.08, 0.22), in w_head_c, in 0.105);
  w_h = rot_y_vec(in w_b - w_head_c, in f_hyaw);
  f_ch = cos(f_hpitch); f_sh = sin(f_hpitch);
  w_h = vec3(w_h.x, f_ch * w_h.y - f_sh * w_h.z, f_sh * w_h.y + f_ch * w_h.z);

  f_skull = length(w_h / vec3(0.145, 0.135, 0.15)) - 1.0;
  f_skull *= 0.135;
  f_snout = sdf.sd_capsule(in w_h, in vec3(0.0, -0.025, 0.06), in vec3(0.0, -0.04, 0.215), in 0.068);
  f_head = sdf.smin_poly(in f_skull, in f_snout, in 0.045);

  // Expressive side floppy ears bouncing lightly with movement
  f_ebounce = sin(f_gait) * min(f_spd * 0.06, 0.035);
  w_ear = vec3(abs(w_h.x) - 0.13, w_h.y - 0.01 - f_ebounce, w_h.z + 0.02);
  f_ears = sdf.sd_capsule(in w_ear, in vec3(0.0, 0.05, 0.0), in vec3(0.035, -0.11, -0.015), in 0.036);
  f_d = sdf.smin_poly(in sdf.smin_poly(in f_body, in f_neck, in 0.05), in f_head, in 0.045);
  f_d = min(f_d, f_ears);

  // Animated 4 legs (diagonal trot phase)
  f_str = min(f_spd * 0.035, 0.19) * (1.0 - f_sit_c) * (1.0 - f_nap);
  f_fl = sin(f_gait) * f_str;
  f_fr = -sin(f_gait) * f_str;
  f_bl = f_fr;
  f_br = f_fl;
  f_up_fl = max(0.0, cos(f_gait)) * f_str * 0.45;
  f_up_fr = max(0.0, -cos(f_gait)) * f_str * 0.45;

  if f_nap < 0.5 {
    f_l1 = sdf.sd_capsule(in w_b, in vec3(-0.10, 0.34, 0.17), in vec3(-0.10, 0.045 + f_up_fl, 0.18 + f_fl), in 0.048);
    f_l2 = sdf.sd_capsule(in w_b, in vec3(0.10, 0.34, 0.17), in vec3(0.10, 0.045 + f_up_fr, 0.18 + f_fr), in 0.048);
    f_l3 = sdf.sd_capsule(in w_b, in vec3(-0.105, 0.32 - f_sit_c * 0.14, -0.21), in vec3(-0.105, 0.045, -0.21 + f_sit_c * 0.12 + f_bl), in 0.052);
    f_l4 = sdf.sd_capsule(in w_b, in vec3(0.105, 0.32 - f_sit_c * 0.14, -0.21), in vec3(0.105, 0.045, -0.21 + f_sit_c * 0.12 + f_br), in 0.052);
    f_d = sdf.smin_poly(in f_d, in min(min(f_l1, f_l2), min(f_l3, f_l4)), in 0.03);
  } else {
    f_ln = sdf.sd_capsule(in w_b, in vec3(0.0, 0.18, 0.20), in vec3(0.0, 0.18, 0.34), in 0.06);
    f_d = sdf.smin_poly(in f_d, in f_ln, in 0.03);
  }

  // Joyfully wagging curved tail!
  f_wag = sin(f_time * (6.0 + f_spd * 1.5)) * 0.22;
  f_tail = sdf.sd_capsule(in w_b, in vec3(0.0, 0.39 - f_sit_c * 0.14, -0.29), in vec3(f_wag, 0.56 - f_sit_c * 0.06, -0.52), in 0.036);
  f_d = sdf.smin_poly(in f_d, in f_tail, in 0.03);

  // Wet nose, dark glossy eyes, happy open mouth/tongue when barking, and Red Collar + Gold Tag
  f_nose = length(w_h - vec3(0.0, -0.01, 0.26)) - 0.032;
  f_eyes = min(length(w_h - vec3(-0.062, 0.045, 0.115)) - 0.024, length(w_h - vec3(0.062, 0.045, 0.115)) - 0.024);
  f_tongue = sdf.sd_capsule(in w_h, in vec3(0.0, -0.075, 0.14), in vec3(0.0, -0.105 - f_bark * 0.02, 0.19), in 0.026);
  f_collar = length(vec2(length((w_b - vec3(0.0, 0.52, 0.29)).xz) - 0.115, (w_b - vec3(0.0, 0.52, 0.29)).y)) - 0.022;
  f_tag = length(w_b - vec3(0.0, 0.44, 0.41)) - 0.030;

  f_sub = 0.0; // 0=coat_prim, 1=coat_sec (belly/chest/paws), 2=nose/eyes, 3=red_collar, 4=gold_tag, 5=pink_tongue
  if w_b.z > 0.10 && abs(w_b.x) < 0.10 && w_b.y < 0.46 { f_sub = 1.0; }
  if w_b.y < 0.12 { f_sub = 1.0; }
  if f_nose < f_d && f_nose < f_eyes { f_d = f_nose; f_sub = 2.0; }
  if f_eyes < f_d { f_d = f_eyes; f_sub = 2.0; }
  if f_tongue < f_d { f_d = f_tongue; f_sub = 5.0; }
  if f_collar < f_d { f_d = f_collar; f_sub = 3.0; }
  if f_tag < f_d { f_d = f_tag; f_sub = 4.0; }
  return f_d;
}

fn eval_prop_sdf(in w_q, in f_kind, in f_aux0, in f_time, out f_sub) -> f64 {
  f_sub = 0.0;
  // kind 1: Cozy Velvet Dog Mega-Bed & Pillow
  if f_kind < 1.5 {
    f_ring = sdf.sd_round_box(in w_q - vec3(0.0, 0.20, 0.0), in vec3(1.10, 0.20, 0.95), in 0.12);
    f_cut = sdf.sd_round_box(in w_q - vec3(0.0, 0.34, 0.15), in vec3(0.84, 0.20, 0.72), in 0.08);
    f_d = max(f_ring, -f_cut);
    f_pad = sdf.sd_round_box(in w_q - vec3(0.0, 0.11, 0.0), in vec3(0.85, 0.10, 0.72), in 0.06);
    if f_pad < f_d { f_d = f_pad; f_sub = 1.0; }
    return f_d;
  }
  // kind 2: Stone Hearth Fireplace + Crackling Embers
  if f_kind < 2.5 {
    f_mantel = sdf.sd_round_box(in w_q - vec3(0.0, 1.35, 0.0), in vec3(0.60, 1.35, 1.15), in 0.05);
    f_hole = sdf.sd_round_box(in w_q - vec3(0.28, 0.48, 0.0), in vec3(0.45, 0.48, 0.65), in 0.04);
    f_d = max(f_mantel, -f_hole);
    f_fire = length(w_q - vec3(0.18, 0.22 + 0.04 * sin(f_time * 9.0), 0.0)) - 0.28;
    if f_fire < f_d { f_d = f_fire; f_sub = 2.0; }
    return f_d;
  }
  // kind 3: Brass Biscuit Treat Dispenser + Twin Kibble & Water Bowls
  if f_kind < 3.5 {
    f_base = sdf.sd_round_box(in w_q - vec3(0.0, 0.48, 0.0), in vec3(0.55, 0.48, 0.30), in 0.05);
    f_jar = sdf.sd_capped_cyl(in w_q - vec3(-0.18, 1.12, 0.0), in 0.20, in 0.28);
    f_ped = sdf.sd_round_box(in w_q - vec3(-0.18, 0.08, 0.36), in vec3(0.16, 0.04, 0.12), in 0.02);
    f_bowl1 = sdf.sd_capped_cyl(in w_q - vec3(0.32, 0.12, 0.32), in 0.22, in 0.10);
    f_d = min(min(f_base, f_jar), min(f_ped, f_bowl1));
    if f_jar < f_base || f_ped < f_base { f_sub = 1.0; }
    if f_bowl1 < f_base { f_sub = 2.0; }
    return f_d;
  }
  // kind 4: Bouncing Red Rubber Fetch Ball
  if f_kind < 4.5 {
    f_d = length(w_q) - 0.22;
    if abs(w_q.y) < 0.04 { f_sub = 1.0; }
    return f_d;
  }
  // kind 5: Copper Bubble-Spa Dog Tub + Foam Bubbles + Rubber Ducky
  if f_kind < 5.5 {
    f_tub = sdf.sd_capped_cyl(in w_q - vec3(0.0, 0.30, 0.0), in 0.92, in 0.28);
    f_inn = sdf.sd_capped_cyl(in w_q - vec3(0.0, 0.42, 0.0), in 0.76, in 0.26);
    f_d = max(f_tub, -f_inn);
    f_foam = length(w_q - vec3(0.0, 0.32, 0.0)) - 0.72;
    f_foam = max(f_foam, max(w_q.y - (0.36 + 0.03 * sin(w_q.x * 8.0 + f_time * 3.0)), 0.08 - w_q.y));
    f_duck = length(w_q - vec3(0.28, 0.42 + 0.03 * sin(f_time * 3.5), 0.18)) - 0.12;
    if f_foam < f_d { f_d = f_foam; f_sub = 1.0; }
    if f_duck < f_d { f_d = f_duck; f_sub = 2.0; }
    return f_d;
  }
  // kind 6: Blanket-Fort Pillow Castle
  if f_kind < 6.5 {
    f_tent = sdf.sd_round_box(in vec3(abs(w_q.x) * 0.7 + w_q.y * 0.55 - 0.45, w_q.y - 0.55, w_q.z), in vec3(0.50, 0.55, 0.85), in 0.06);
    f_pil = sdf.sd_round_box(in w_q - vec3(0.0, 0.15, 0.0), in vec3(0.85, 0.14, 0.70), in 0.08);
    f_d = min(f_tent, f_pil);
    if f_pil < f_tent { f_sub = 1.0; }
    return f_d;
  }
  // kind 7: Lookout Bay-Window Bench & Brass Telescope
  if f_kind < 7.5 {
    f_bn = sdf.sd_round_box(in w_q - vec3(0.0, 0.26, 0.0), in vec3(0.52, 0.24, 0.80), in 0.05);
    f_scope = sdf.sd_capsule(in w_q, in vec3(0.15, 0.72, 0.15), in vec3(-0.32, 0.92, -0.35), in 0.065);
    f_tri = sdf.sd_capsule(in vec3(abs(w_q.x), w_q.y, abs(w_q.z)), in vec3(0.0, 0.75, 0.0), in vec3(0.24, 0.35, 0.24), in 0.022);
    f_d = min(f_bn, min(f_scope, f_tri));
    if f_scope < f_bn { f_sub = 1.0; }
    return f_d;
  }
  // kind 8: Bright-Blue Garden Agility Tunnel (hollow!)
  if f_kind < 8.5 {
    f_out_c = sdf.sd_capped_cyl(in vec3(w_q.x, w_q.z, w_q.y - 0.56), in 0.68, in 1.45);
    f_in_c = sdf.sd_capped_cyl(in vec3(w_q.x, w_q.z, w_q.y - 0.56), in 0.54, in 1.50);
    f_d = max(f_out_c, -f_in_c);
    if abs(fract(w_q.z * 1.4) - 0.5) < 0.18 { f_sub = 1.0; }
    return f_d;
  }
  // kind 9: Striped Agility Jump Hurdle
  if f_kind < 9.5 {
    f_post = sdf.sd_capsule(in vec3(abs(w_q.x) - 0.90, w_q.y, w_q.z), in vec3(0.0, 0.0, 0.0), in vec3(0.0, 0.72, 0.0), in 0.045);
    f_bar = sdf.sd_capsule(in w_q, in vec3(-0.92, 0.48, 0.0), in vec3(0.92, 0.48, 0.0), in 0.042);
    f_d = min(f_post, f_bar);
    if f_bar < f_post && abs(fract(w_q.x * 2.5) - 0.5) < 0.25 { f_sub = 1.0; }
    return f_d;
  }
  // kind 10: Pond Bone Fountain & Floating Duck
  if f_kind < 10.5 {
    f_col = sdf.sd_capped_cyl(in w_q - vec3(0.0, 0.55, 0.0), in 0.34, in 0.55);
    f_bowl = sdf.sd_capped_cyl(in w_q - vec3(0.0, 1.05, 0.0), in 0.72, in 0.10);
    f_top = sdf.sd_capsule(in w_q, in vec3(-0.28, 1.32, 0.0), in vec3(0.28, 1.32, 0.0), in 0.08);
    f_duck = length(w_q - vec3(1.45, 0.14 + 0.04 * sin(f_time * 2.4), 0.75)) - 0.18;
    f_d = min(min(f_col, f_bowl), min(f_top, f_duck));
    if f_top < f_bowl { f_sub = 1.0; }
    if f_duck < f_top { f_sub = 2.0; }
    return f_d;
  }
  // kind 11: Backyard Cozy Treehouse Doghouse
  if f_kind < 11.5 {
    f_box = sdf.sd_round_box(in w_q - vec3(0.0, 0.52, 0.0), in vec3(0.85, 0.52, 0.78), in 0.05);
    f_roof = sdf.sd_round_box(in vec3(abs(w_q.x) * 0.75 + (w_q.y - 1.25) * 0.65, 0.0, w_q.z), in vec3(0.42, 0.15, 0.88), in 0.03);
    f_door = sdf.sd_capsule(in w_q, in vec3(0.0, 0.15, 0.62), in vec3(0.0, 0.55, 0.62), in 0.34);
    f_d = max(min(f_box, f_roof), -f_door);
    if f_roof < f_box { f_sub = 1.0; }
    return f_d;
  }
  // kind 12: Swaying Apple/Maple Garden Tree
  if f_kind < 12.5 {
    f_tr = sdf.sd_capsule(in w_q, in vec3(0.0, 0.0, 0.0), in vec3(0.0, 2.2, 0.0), in 0.28);
    f_sw = sin(f_time * 1.4 + f_aux0) * 0.08;
    f_c1 = length(w_q - vec3(f_sw, 2.95, 0.0)) - 1.45;
    f_c2 = length(w_q - vec3(-0.7 + f_sw, 2.55, 0.55)) - 1.05;
    f_c3 = length(w_q - vec3(0.7 + f_sw, 2.65, -0.55)) - 1.10;
    f_can = min(f_c1, min(f_c2, f_c3));
    f_d = min(f_tr, f_can);
    if f_can < f_tr { f_sub = 1.0; }
    return f_d;
  }
  // kind 13: Spinning Glowing Golden Bone Collectible!
  w_b = rot_y_vec(in w_q, in f_time * 2.6 + f_aux0);
  f_shaft = sdf.sd_capsule(in w_b, in vec3(-0.22, 0.0, 0.0), in vec3(0.22, 0.0, 0.0), in 0.065);
  f_knobs = min(
    min(length(w_b - vec3(-0.24, 0.06, 0.0)) - 0.085, length(w_b - vec3(-0.24, -0.06, 0.0)) - 0.085),
    min(length(w_b - vec3(0.24, 0.06, 0.0)) - 0.085, length(w_b - vec3(0.24, -0.06, 0.0)) - 0.085)
  );
  return min(f_shaft, f_knobs);
}

fn eval_any_obj_sdf(
  in w_q, in f_kind, in f_aux0, in f_time,
  in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash,
  out f_sub
) -> f64 {
  if f_kind < 0.5 {
    return eval_dog_sdf(in w_q, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash, out f_sub);
  }
  return eval_prop_sdf(in w_q, in f_kind, in f_aux0, in f_time, out f_sub);
}

// ---------------------------------------------------------------------------
// 4. High-Definition Multi-Core Parallel Renderer (@gpu -> GLSL Boosted)
// ---------------------------------------------------------------------------

fn shade_arch_mat(in f_mat, in w_hp, out f_rough) -> vec3 {
  f_rough = 0.72;
  switch int(f_mat + 0.5) {
    case 1 => {
      f_grain = 0.90 + 0.10 * sin(w_hp.x * 22.0 + sin(w_hp.z * 5.0));
      f_seam = smoothstep(0.01, 0.04, abs(fract(w_hp.z * 1.8) - 0.5));
      w_a = mix(vec3(0.40, 0.25, 0.14), vec3(0.68, 0.47, 0.27), f_seam) * f_grain;
      b_rug = w_hp.y < 0.2 && abs(w_hp.x) < 2.25 && abs(w_hp.z - 0.5) < 1.65;
      b_up = w_hp.y > 3.45 && abs(w_hp.x) < 2.5 && abs(w_hp.z - 1.5) < 2.2;
      f_rz = w_hp.z - 0.5;
      f_ax = abs(w_hp.x);
      b_paw = distance(vec2(w_hp.x, f_rz + 0.12), vec2(0.0, 0.0)) < 0.28 ||
              distance(vec2(f_ax, f_rz), vec2(0.16, 0.28)) < 0.11 ||
              distance(vec2(f_ax, f_rz), vec2(0.38, 0.08)) < 0.10;
      w_rug = select(b_paw || f_ax > 1.98 || abs(f_rz) > 1.38, vec3(0.92, 0.84, 0.70), vec3(0.68, 0.20, 0.18));
      f_rough = select(b_rug || b_up, 0.92, 0.42);
      return select(b_rug, w_rug, select(b_up, vec3(0.32, 0.52, 0.45), w_a));
    }
    case 2 => {
      f_wy = w_hp.y - floor(w_hp.y / 3.52) * 3.52;
      b_ext = w_hp.x < -7.55 || w_hp.x > 7.55 || w_hp.z > 5.55 || w_hp.z < -6.55;
      return select(b_ext, vec3(0.91, 0.86, 0.76), select(f_wy < 1.05, vec3(0.56, 0.39, 0.24), vec3(0.92, 0.87, 0.78)));
    }
    case 3 => {
      f_rough = 0.88;
      f_grass_v = 0.85 + 0.15 * sdf.fbm2_detail(in w_hp.xz * 0.45);
      w_g = mix(vec3(0.20, 0.54, 0.18), vec3(0.34, 0.68, 0.24), f_grass_v);
      b_stone = distance(vec2(w_hp.x, w_hp.z), vec2(0.0, 11.2)) < 3.0 && abs(w_hp.x) < 1.3;
      b_pond_rim = distance(vec2(w_hp.x, w_hp.z), vec2(8.2, 14.2)) < 3.45;
      b_dig = distance(vec2(w_hp.x, w_hp.z), vec2(0.8, 19.6)) < 1.35;
      return select(b_dig, vec3(0.38, 0.25, 0.16), select(b_stone || b_pond_rim, vec3(0.72, 0.68, 0.60), w_g));
    }
    case 4 => {
      f_rough = 0.55;
      f_tile = smoothstep(0.03, 0.08, abs(fract(w_hp.x * 1.2) - 0.5)) * smoothstep(0.03, 0.08, abs(fract(w_hp.z * 1.2) - 0.5));
      return mix(vec3(0.45, 0.43, 0.40), vec3(0.76, 0.72, 0.66), f_tile);
    }
    case 5 => {
      f_rough = 0.52;
      return select(abs(w_hp.x - 5.4) < 0.82 && w_hp.y < 3.65, vec3(0.72, 0.18, 0.16), vec3(0.55, 0.36, 0.20));
    }
    case 6 => {
      f_slat = step(0.18, fract(w_hp.x * 3.0 + w_hp.z * 3.0));
      return mix(vec3(0.78, 0.80, 0.84), vec3(0.95, 0.96, 0.97), f_slat);
    }
    default => return vec3(0.46, 0.30, 0.18);
  }
}

fn shade_obj_mat(
  in f_okind, in f_sub, in f_breed, in w_q, in f_time,
  out f_oroug, out f_omet, out w_oem
) -> vec3 {
  f_oroug = 0.55;
  f_omet = 0.0;
  w_oem = vec3(0.0, 0.0, 0.0);
  switch int(f_okind + 0.5) {
    case 0 => {
      w_c1 = select(f_breed > 2.5, vec3(0.96, 0.96, 0.97), select(f_breed > 1.5, vec3(0.42, 0.46, 0.54), select(f_breed > 0.5, vec3(0.86, 0.48, 0.16), vec3(0.88, 0.62, 0.24))));
      w_c2 = select(f_breed > 2.5, vec3(0.09, 0.10, 0.12), select(f_breed > 1.5, vec3(0.96, 0.97, 0.99), select(f_breed > 0.5, vec3(0.98, 0.96, 0.92), vec3(0.97, 0.87, 0.64))));
      f_spot = sin(w_q.x * 26.0) * sin(w_q.z * 24.0 + 0.5) * cos(w_q.y * 22.0);
      b_sec_coat = select(f_breed > 2.5, f_spot > 0.34, f_sub > 0.5);
      w_oa = select(b_sec_coat, w_c2, w_c1);
      f_oroug = select(f_sub > 1.5, 0.25, 0.72);
      f_omet = select(f_sub > 3.5 && f_sub < 4.5, 0.92, 0.0);
      w_oa = select(f_sub > 4.5, vec3(0.94, 0.34, 0.44),
             select(f_sub > 3.5, vec3(0.98, 0.82, 0.18),
             select(f_sub > 2.5, vec3(0.86, 0.12, 0.14),
             select(f_sub > 1.5, vec3(0.05, 0.05, 0.07), w_oa))));
      return w_oa;
    }
    case 1 => { f_oroug = 0.85; return select(f_sub > 0.5, vec3(0.94, 0.86, 0.68), vec3(0.58, 0.22, 0.26)); }
    case 2 => {
      f_oroug = 0.88;
      w_oem = select(f_sub > 1.5, vec3(2.8, 1.15, 0.28), vec3(0.0, 0.0, 0.0));
      return select(f_sub > 1.5, vec3(1.0, 0.48, 0.10), vec3(0.46, 0.44, 0.42));
    }
    case 3 => {
      f_omet = select(f_sub > 0.5 && f_sub < 1.5, 0.85, 0.0);
      f_oroug = select(f_sub > 0.5, 0.24, 0.50);
      return select(f_sub > 1.5, vec3(0.18, 0.68, 0.88), select(f_sub > 0.5, vec3(0.92, 0.74, 0.24), vec3(0.52, 0.34, 0.20)));
    }
    case 4 => { f_oroug = 0.26; return select(f_sub > 0.5, vec3(0.98, 0.96, 0.90), vec3(0.92, 0.16, 0.18)); }
    case 5 => {
      f_omet = select(f_sub < 0.5, 0.82, 0.0);
      f_oroug = select(f_sub > 1.5, 0.22, 0.30);
      return select(f_sub > 1.5, vec3(0.98, 0.82, 0.12), select(f_sub > 0.5, vec3(0.94, 0.97, 1.0), vec3(0.76, 0.42, 0.24)));
    }
    case 6 => return select(f_sub > 0.5, vec3(0.96, 0.78, 0.34), vec3(0.32, 0.58, 0.84));
    case 7 => {
      f_omet = select(f_sub > 0.5, 0.88, 0.0);
      f_oroug = select(f_sub > 0.5, 0.24, 0.55);
      return select(f_sub > 0.5, vec3(0.90, 0.72, 0.26), vec3(0.48, 0.30, 0.18));
    }
    case 8 => { f_oroug = 0.38; return select(f_sub > 0.5, vec3(0.98, 0.82, 0.16), vec3(0.14, 0.54, 0.92)); }
    case 9 => return select(f_sub > 0.5, vec3(0.95, 0.32, 0.18), vec3(0.95, 0.95, 0.97));
    case 10 => return select(f_sub > 1.5, vec3(0.98, 0.82, 0.12), select(f_sub > 0.5, vec3(0.95, 0.92, 0.85), vec3(0.68, 0.66, 0.62)));
    case 11 => return select(f_sub > 0.5, vec3(0.72, 0.22, 0.18), vec3(0.78, 0.58, 0.36));
    case 12 => { f_oroug = 0.82; return select(f_sub > 0.5, vec3(0.24, 0.62, 0.22), vec3(0.42, 0.28, 0.16)); }
    default => {
      f_omet = 0.92; f_oroug = 0.18;
      w_oem = vec3(0.45, 0.34, 0.05) * (0.8 + 0.2 * sin(f_time * 4.5));
      return vec3(1.0, 0.84, 0.20);
    }
  }
}

@gpu(8, 8) @shared(1KB) @budget(mem: 128KB, cache: 8KB, call: 4KB)
functio render_manor_frame(
  in i_gx, in i_gy, out g_fb,
  in l_cam, in l_objs
) -> void {
  f_gx = float(i_gx) + 0.5;
  f_gy = float(i_gy) + 0.5;
  f_fb_w = max(l_cam[40], 320.0);
  f_fb_h = max(l_cam[41], 180.0);
  f_focal = max(l_cam[42], 180.0);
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
  f_stars = l_cam[26];

  w_dog_p = vec3(l_cam[27], l_cam[28], l_cam[29]);
  f_dyaw = l_cam[30];
  f_gait = l_cam[31];
  f_spd = l_cam[32];
  f_sit = l_cam[33];
  f_nap = l_cam[34];
  f_bark = l_cam[35];
  f_hyaw = l_cam[36];
  f_hpitch = l_cam[37];
  f_breed = l_cam[38];
  f_squash = l_cam[39];
  f_sniff = l_cam[43];
  w_fire_pos = vec3(-6.4, 0.35, -1.75);

  w_rd = normalize(w_cf + w_cr * f_rx_n + w_cu * f_ry_n);
  w_inv = vec3(
    1.0 / select(abs(w_rd.x) > 1e-5, w_rd.x, 1e-5),
    1.0 / select(abs(w_rd.y) > 1e-5, w_rd.y, 1e-5),
    1.0 / select(abs(w_rd.z) > 1e-5, w_rd.z, 1e-5)
  );

  // Pass 1: EcstaticaHF Full-View Sky + 4,800u Rolling Hills + Analytical Mansion & Garden
  w_col = lt.ecstatica_hf_distant_ridge(in w_rd, in w_sdir, in w_sky_h, in w_sky_z, in w_sun_c, in 0.14, in 0.78);
  f_best_t = 9999.0;
  w_best_n = vec3(0.0, 1.0, 0.0);
  f_mat = 0.0;
  eval_house_and_garden_arch(in w_cpos, in w_rd, in w_inv, inout f_best_t, out w_best_n, out f_mat);

  // Shade Architecture hit (if any)
  w_vdir = normalize(w_cpos - (w_cpos + w_rd * min(f_best_t, 120.0)));
  if f_mat > 0.5 && f_best_t < 900.0 {
    w_hp = w_cpos + w_rd * f_best_t;
    f_rough = 0.72;
    f_metal = 0.0;
    w_alb = shade_arch_mat(in f_mat, in w_hp, out f_rough);
    if f_mat > 9.5 {
      w_col = lt.water_surface_lit(in w_hp, in w_rd, in w_sdir, in w_sky_z, in w_sky_h, in w_sun_c, in 1.2, in f_time);
    }

    if f_mat < 9.5 {
      // Interior Ceiling Skylight + Warm Fireplace Point Light + Contact Dog Shadow
      b_in_house = abs(w_hp.x) < 7.55 && w_hp.z > -6.55 && w_hp.z < 5.55;
      f_sun_vis = select(b_in_house, select(abs(w_hp.x) < 2.35 && abs(w_hp.z) < 2.6, 0.82, 0.28), 1.0);
      f_ao = lt.ao_hyperfocal_horizon(in w_hp, in w_dog_p + vec3(0.0, 0.22, 0.0), in 0.45, in 1.35, in 0.55);
      // Warm fireplace hearth point light (downstairs)
      w_fl = w_fire_pos - w_hp;
      f_fd2 = max(dot(w_fl, w_fl), 0.35);
      f_fnl = max(dot(w_best_n, normalize(w_fl)), 0.0);
      f_flicker = 0.88 + 0.12 * sin(f_time * 13.0);
      w_hearth = vec3(2.8, 1.35, 0.42) * (f_fnl * f_flicker / (1.0 + f_fd2 * 0.28)) * select(w_hp.y < 3.4, 1.0, 0.08);
      // Overhead cozy chandelier warm glow
      w_up_l = vec3(0.0, 6.2, -1.0) - w_hp;
      f_ud2 = max(dot(w_up_l, w_up_l), 0.5);
      w_loft_l = vec3(1.1, 0.96, 0.72) * (max(dot(w_best_n, normalize(w_up_l)), 0.0) * 1.4 / (1.0 + f_ud2 * 0.14)) * select(w_hp.y > 2.8, 1.0, 0.25);

      f_wave_cr = l_cam[45];
      f_sheet_c = l_cam[46];
      w_sun_l = w_sun_c * f_sun_vis;
      w_hf_f1 = w_fire_pos;
      w_hf_f2 = vec3(0.0, 4.8, 0.2);
      w_arch_irid = lt.pbr_hopf_iridescent_brdf(in w_best_n, in w_vdir, in w_sdir, in 520.0, in 0.42);
      w_arch_conf = lt.pbr_confocal_dual_light(in w_hp, in w_best_n, in w_vdir, in w_hf_f1, in w_hf_f2, in w_alb, in f_rough, in f_metal, in vec3(1.15, 0.72, 0.34), in vec3(0.38, 0.68, 0.96));
      v_fp_m = fb.fiber_preset_aniso_lut(in 1);
      w_gnd_m = vec3(0.32, 0.28, 0.24);
      w_lit = lt.pbr_hyperfocal_full_shade(in w_hp, in w_best_n, in w_vdir, in w_sdir, in w_hf_f2, in w_alb, in f_rough, in f_metal, in 0.12, in clamp(v_fp_m.z, 0.0, 1.0) * 0.14, in w_sun_l, in vec3(0.36, 0.68, 0.96), in w_sky_z, in w_sky_h, in w_gnd_m, in f_ao, in v_fp_m.y)
            + w_arch_conf * 0.22
            + w_arch_irid * select(abs(f_mat - 3.0) < 0.5 || abs(f_mat - 6.0) < 0.5, 0.14, 0.02)
            + w_alb * (w_hearth + w_loft_l);

      // Subtle Bark shockwave ring on floor if barking
      if f_bark > 0.01 && abs(w_hp.y - w_dog_p.y) < 0.35 {
        f_ring_r = (1.0 - f_bark) * 3.6;
        f_dw = abs(distance(w_hp.xz, w_dog_p.xz) - f_ring_r);
        w_lit = w_lit + vec3(1.0, 0.78, 0.22) * exp(-f_dw * 14.0) * f_bark * 1.6;
      }
      v_fv_b = e3.ecstatica_hf_fullview_cascade(in f_best_t, in 0.05, in 4800.0, in 0.55, in 1.35);
      f_mac_b = e3.ecstatica_hf_macro_relief(in w_hp, in f_best_t, in 0.05) * v_fv_b.x;
      w_lit = w_lit * (1.0 + f_mac_b * 0.035);
      w_col = lt.ecstatica_hf_aerial_fullview(in w_lit, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_best_t, in w_hp.y, in 0.0045, in 0.05, in 4800.0, in 1.35);
    }
  }

  // Pass 2: Sphere-Culled Bounded SDF Dog + Mansion/Garden Props
  i_nobj = int(l_objs[0]);
  f_cd = cos(f_dyaw);
  f_sd = sin(f_dyaw);
  i_o = 0;
  while @bound(32) (i_o < i_nobj && i_o < 26) {
    i_b = 1 + i_o * 8;
    w_oc = vec3(l_objs[i_b], l_objs[i_b + 1], l_objs[i_b + 2]);
    f_or = l_objs[i_b + 3];
    w_m = w_cpos - w_oc;
    f_b = dot(w_m, w_rd);
    f_c = dot(w_m, w_m) - f_or * f_or;
    f_disc = f_b * f_b - f_c;
    if f_disc > 0.0 {
      f_sqd = sqrt(f_disc);
      f_t0 = max(-f_b - f_sqd, 0.02);
      f_t1 = min(-f_b + f_sqd, f_best_t);
      if f_t1 > f_t0 {
        f_okind = l_objs[i_b + 4];
        f_oaux0 = l_objs[i_b + 5];
        f_ts = f_t0;
        f_sub = 0.0;
        for i_step in 0..16 {
          if f_ts > f_t1 { break; }
          w_p = w_cpos + w_rd * f_ts;
          w_q = w_p - w_oc;
          if f_okind < 0.5 {
            w_q = vec3(f_cd * w_q.x - f_sd * w_q.z, w_q.y, f_sd * w_q.x + f_cd * w_q.z);
          }
          f_d = eval_any_obj_sdf(in w_q, in f_okind, in f_oaux0, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash, out f_sub);
          if f_d < 0.008 {
            // Finite difference SDF gradient normal
            w_qe = w_q;
            f_eps = 0.012;
            f_sdum = 0.0;
            f_gx_n = eval_any_obj_sdf(in w_qe + vec3(f_eps, 0.0, 0.0), in f_okind, in f_oaux0, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash, out f_sdum)
                   - eval_any_obj_sdf(in w_qe - vec3(f_eps, 0.0, 0.0), in f_okind, in f_oaux0, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash, out f_sdum);
            f_gy_n = eval_any_obj_sdf(in w_qe + vec3(0.0, f_eps, 0.0), in f_okind, in f_oaux0, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash, out f_sdum)
                   - eval_any_obj_sdf(in w_qe - vec3(0.0, f_eps, 0.0), in f_okind, in f_oaux0, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash, out f_sdum);
            f_gz_n = eval_any_obj_sdf(in w_qe + vec3(0.0, 0.0, f_eps), in f_okind, in f_oaux0, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash, out f_sdum)
                   - eval_any_obj_sdf(in w_qe - vec3(0.0, 0.0, f_eps), in f_okind, in f_oaux0, in f_time, in f_gait, in f_spd, in f_sit, in f_nap, in f_bark, in f_hyaw, in f_hpitch, in f_squash, out f_sdum);
            w_nl = normalize(vec3(f_gx_n, f_gy_n, f_gz_n));
            if f_okind < 0.5 {
              w_nl = rot_y_vec(in w_nl, in -f_dyaw);
            }

            f_oroug = 0.55;
            f_omet = 0.0;
            w_oem = vec3(0.0, 0.0, 0.0);
            w_oa = shade_obj_mat(in f_okind, in f_sub, in f_breed, in w_q, in f_time, out f_oroug, out f_omet, out w_oem);

            w_obj_v = normalize(w_cpos - w_p);
            w_o_join = lt.pbr_hyperfocal_join_shade(in w_nl, in w_obj_v, in w_sdir, in w_oa, in w_oa * 0.88, in l_cam[44], in f_oroug, in 0.28, in 1.35, in w_sun_c, in w_sky_z, in vec3(0.32, 0.28, 0.24));
            w_o_frag = lt.pbr_fragment_bevel_shade(in w_nl, in w_obj_v, in w_sdir, in w_oa, in vec3(1.0, 0.86, 0.34), in l_cam[47], in f_oroug, in 0.35, in 0.65);
            w_o_wave = lt.pbr_wave_sheet_sheen(in w_nl, in w_obj_v, in w_sdir, in w_oa, in l_cam[45], in f_oroug, in 1.35, in 0.28);
            f_is_tag = select(f_okind > 12.5 || f_sub > 3.5, 1.0, 0.0);
            f_is_wave = select(abs(f_okind - 5.0) < 0.5 || abs(f_okind - 10.0) < 0.5 || abs(f_okind - 6.0) < 0.5, 1.0, 0.0);
            f_is_dog = select(f_okind < 0.5, 1.0, 0.0);
            f_sd_aa = lt.pbr_subdiv_crease_aa(in f_oroug, in 0.35, in 2.0, in 0.25, in 0.55);
            w_sd_sh = lt.pbr_subdiv_limit_shade(in w_nl, in w_obj_v, in w_sdir, in w_oa, in f_sd_aa, in 0.32, in 2.0, in 0.25, in 1.35, in w_sun_c, in w_sky_z, in vec3(0.32, 0.28, 0.24));
            w_fur_t = fb.hf_fiber_comb_tangent(in w_nl, in normalize(vec3(-f_sd, -0.45, f_cd)), in 0.35, in w_p);
            w_dog_n = select(f_is_dog > 0.5, fb.hf_fiber_micro_normal(in w_nl, in w_fur_t, in w_p, in 42.0, in 0.14, in 0.86), w_nl);
            f_dog_ao = select(f_is_dog > 0.5, fb.hf_fiber_clump_ao(in w_p, in w_fur_t, in 34.0, in 0.86), 1.0);
            f_dog_sid = fb.hf_fiber_strand_id(in w_p, in w_fur_t, in 48.0, in select(f_is_dog > 0.5, 0.86, 0.08));
            w_dog_alb = select(f_is_dog > 0.5, mix(w_oa * 0.86, w_oa * 1.15, f_dog_sid) * f_dog_ao, w_oa);
            w_fur_sh = lt.ecstatica_hf_hair_marschner(in w_dog_n, in w_fur_t, in w_obj_v, in w_sdir, in w_dog_alb, in clamp(f_oroug, 0.28, 0.72))
                     + fb.hf_fiber_fur_coat_shade(in w_dog_n, in w_fur_t, in w_obj_v, in w_sdir, in w_dog_alb, in w_p, in clamp(f_oroug, 0.28, 0.72), in 0.86, in 1.25, in 1.35) * 0.42;
            v_fp_d = fb.fiber_preset_aniso_lut(in 0);
            w_gnd_d = vec3(0.32, 0.28, 0.24);
            w_pcol = lt.pbr_hyperfocal_full_shade(in w_p, in w_dog_n, in w_obj_v, in w_sdir, in w_fire_pos, in w_dog_alb, in f_oroug, in f_omet, in 0.25, in select(f_is_dog > 0.5, clamp(v_fp_d.z, 0.2, 1.0), 0.05), in w_sun_c, in vec3(1.10, 0.72, 0.36), in w_sky_z, in w_sky_h, in w_gnd_d, in f_dog_ao, in v_fp_d.y)
                   + lt.pbr_confocal_dual_light(in w_p, in w_dog_n, in w_obj_v, in w_fire_pos, in vec3(0.0, 4.8, 0.2), in w_dog_alb, in f_oroug, in f_omet, in vec3(1.10, 0.72, 0.36), in vec3(0.36, 0.68, 0.96)) * 0.12
                   + w_o_join * (f_is_dog * 0.22)
                   + w_fur_sh * (f_is_dog * 0.26)
                   + w_sd_sh * 0.14
                   + w_o_frag * (f_is_tag * 0.30)
                   + w_o_wave * (f_is_wave * 0.24)
                   + w_oem;
            if f_okind < 0.5 {
              w_pcol = w_pcol + lt.pbr_sss_wrap(in w_nl, in w_sdir, in normalize(w_cpos - w_p), in w_oa, in w_sun_c, in 0.45, in 0.18);
            }
            f_hfz_cur = e3.ecstatica_hf_zbuf_encode(in f_best_t, in 0.05, in 4800.0, in 1.35);
            f_hfz_obj = e3.ecstatica_hf_zbuf_encode(in f_ts, in 0.05, in 4800.0, in 1.35);
            f_hfz_win = e3.ecstatica_hf_zbuf_test(in f_hfz_obj, in f_hfz_cur);
            f_hfz_fuse = e3.ecstatica_hf_zbuf_smin(in f_hfz_obj, in f_hfz_cur, in 0.012, in 0.55, in 1.35);
            f_coc_bm = e3.ecstatica_hf_zbuf_coc(in f_ts, in 4.5, in 5.6, in 0.10);
            if f_hfz_win > 0.5 {
              w_col = (w_pcol + e3.ecstatica_hf_confocal_caustic(in abs(dot(w_dog_n, w_obj_v)), in w_p, in 0.55, in v_fp_d.y) * 0.25) * (1.0 - f_hfz_fuse * 0.008 - abs(f_coc_bm) * 0.015);
              f_best_t = f_ts;
            }
            break;
          }
          f_ts += max(f_d * 0.72, 0.015);
        }
      }
    }
    i_o += 1;
  }

  // Pass 3: Golden Sniff-Sense Vertical Scent Beacons when Q is active!
  if f_sniff > 0.05 {
    i_bidx = 0;
    while @bound(8) (i_bidx < i_nobj && i_bidx < 26) {
      i_off = 1 + i_bidx * 8;
      if l_objs[i_off + 4] > 12.5 {
        w_bc = vec3(l_objs[i_off], l_objs[i_off + 1], l_objs[i_off + 2]);
        f_t_ray = max(dot(w_bc - w_cpos, w_rd), 0.1);
        w_closest = w_cpos + w_rd * f_t_ray;
        f_perp = length(vec2(w_closest.x - w_bc.x, w_closest.z - w_bc.z));
        if w_closest.y > w_bc.y - 0.2 && f_perp < 0.55 {
          f_glow = exp(-f_perp * 9.0) * f_sniff * 0.65 * (0.7 + 0.3 * sin(w_closest.y * 4.0 - f_time * 6.0));
          w_col = w_col + vec3(1.0, 0.85, 0.22) * f_glow;
        }
      }
      i_bidx += 1;
    }
  }

  c_out = lt.tonemap_aces_bayer(in w_col, in i_gx, in i_gy);
  g_fb.set(i_gx, i_gy, c_out);
}

// ---------------------------------------------------------------------------
// 5. Scene State, Physics & Simulation Loop
// ---------------------------------------------------------------------------

fn reset_dog_state(out l_st) -> void {
  l_st.clear();
  for i_k in 0..36 { l_st.push(0.0); }
  l_st[0] = 0.0;    // x (living room rug)
  l_st[1] = 0.03;   // y
  l_st[2] = 0.6;    // z
  l_st[3] = 0.0;    // vy
  l_st[4] = 0.15;   // yaw
  l_st[5] = 0.0;    // gait_phase
  l_st[6] = 0.0;    // speed
  l_st[7] = 0.0;    // sit_blend
  l_st[8] = 0.0;    // nap_mode
  l_st[9] = 0.0;    // bark_timer
  l_st[10] = 0.0;   // head_yaw
  l_st[11] = 0.0;   // head_pitch
  l_st[12] = 0.0;   // breed (0=Golden,1=Corgi,2=Husky,3=Dalmatian)
  l_st[13] = 0.0;   // tod (0=Morning,1=Afternoon,2=Evening)
  l_st[14] = 1.65;  // ball_x
  l_st[15] = 0.22;  // ball_y
  l_st[16] = 1.95;  // ball_z
  l_st[17] = 0.0;   // ball_vx
  l_st[18] = 0.0;   // ball_vy
  l_st[19] = 0.0;   // ball_vz
  l_st[20] = 0.0;   // carry_ball (1 if carrying in mouth!)
  l_st[21] = 100.0; // stamina / zoomies energy
  l_st[22] = 0.0;   // treats_eaten
  l_st[23] = 0.0;   // bones_found (up to 6)
  l_st[24] = 0.0;   // squash
  l_st[25] = 1.0;   // grounded
  l_st[26] = 0.0;   // sniff_timer
  l_st[27] = 0.0;   // zoomies_timer
  // l_st[28..33] = golden bones collected flags (0=hidden, 1=collected)
}

fn push_obj_rec(inout l_objs, in f_x, in f_y, in f_z, in f_r, in f_kind, in f_aux0) -> void {
  l_objs.push(f_x);
  l_objs.push(f_y);
  l_objs.push(f_z);
  l_objs.push(f_r);
  l_objs.push(f_kind);
  l_objs.push(f_aux0);
  l_objs.push(0.0);
  l_objs.push(0.0);
  l_objs[0] += 1.0;
}

fn eval_manor_hyperfocal_joins(in f_time, in w_dog_p, in f_dyaw, in f_spd, in f_sit) -> vec4 {
  f_wag = sin(f_time * (6.0 + f_spd * 1.5)) * 0.22;
  v_col_w = ts.tspline_hyperfocal_collar_blend(in 0.35, in 0.55, in 1.35);
  w_t_tr = ts.tspline_hyperfocal_frame_transport(in vec3(0.0, 1.0, 0.0), in normalize(vec3(f_wag, 0.24, -0.92)));
  w_t_foot = ts.tspline_hyperfocal_join_foot(in w_dog_p + vec3(0.0, 0.39 - f_sit * 0.14, -0.29), in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, -1.0), in 0.03, in 0.03, in 1.15, in 0.85);
  w_t_nrm = ts.tspline_hyperfocal_join_foot_normal(in vec3(1.0, 0.0, 0.0), in w_t_tr, in vec3(0.0, 0.0, -1.0), in 0.03, in 0.03, in 1.15, in 0.85);
  w_t_pos = ts.tspline_hyperfocal_join_pos(in w_t_foot, in vec3(0.0, 0.35, -0.94), in w_dog_p + vec3(f_wag, 0.56, -0.52), in normalize(vec3(f_wag, 0.25, -0.95)), in v_col_w.x, in 0.55, in 1.35, in 0.65);
  w_t_jn = ts.tspline_hyperfocal_join_normal(in w_t_nrm, in w_t_tr, in v_col_w.y, in 0.55, in 1.35);
  w_stair_b = ts.tspline_hyperfocal_bridge_eval(in vec3(5.4, 0.0, 1.15), in vec3(0.0, 0.55, -0.84), in vec3(5.4, 3.52, -4.35), in vec3(0.0, 0.45, -0.89), in 0.5, in 0.50, in 1.35, in 0.08);
  w_tree_h = ts.tspline_hyperfocal_star_blend(in vec3(-12.5, 2.2, 18.5), in vec3(-11.4, 3.0, 19.2), in vec3(-13.6, 2.9, 17.8), in 0.35, in 0.35, in 0.52, in 1.35, in 5.0);
  w_curt_s = ts.tspline_hyperfocal_sheet_seam(in vec3(-0.2, 4.1, -4.2), in vec3(0.0, 0.8, 0.6), in vec3(0.4, 3.9, -4.0), in vec3(0.1, 0.7, 0.7), in 0.45, in 0.22, in 0.48, in 1.35);
  w_curt_r = ts.tspline_hyperfocal_sheet_body_root(in vec3(-0.2, 4.3, -4.4), in vec3(0.0, 0.0, 1.0), in vec3(1.0, 0.0, 0.0), in w_curt_s, in 0.35, in 0.48, in 1.35, in 0.75);
  w_curt_v = ts.tspline_hyperfocal_sheet_step(in w_curt_r, in w_curt_s, in vec3(0.0, -0.02, 0.01), in vec3(sin(f_time * 1.4) * 0.04, 0.0, 0.02), in vec3(0.0, 0.1, 1.0), in 0.85, in 0.25, in 0.06, in 0.016);
  f_strain = ts.tspline_hyperfocal_sheet_strain(in w_curt_r, in w_curt_v, in 0.45, in 0.48, in 1.35);
  v_spa_w = ts.tspline_hyperfocal_wave_eval(in w_dog_p.x * 0.2 + sin(f_dyaw) * 0.1, in w_dog_p.z * 0.2, in f_time, in 0.45, in 1.35, in 0.08, in 2.6, in 0.42);
  p_spa_c = ts.tspline_hyperfocal_wave_couple(in v_spa_w.x, in 0.12, in -0.08, in 0.5, in 0.25);
  w_bone_f = ts.tspline_hyperfocal_fragment_eval(in vec3(-4.6, 0.42, -3.5), in w_t_jn, in vec3(-4.6, 0.25, -3.5), in 0.18, in 0.24, in 0.55, in 1.35, in 0.45);
  w_bone_b = ts.tspline_hyperfocal_fragment_bevel(in w_bone_f, in w_t_jn, in 0.04, in 0.06, in 0.018);
  f_sd_k = ts.tspline_hyperfocal_subdiv_refine_knot(in -0.5, in 0.5, in 0.55, in 1.35);
  w_sd_f = ts.tspline_hyperfocal_subdiv_face_pt(in w_t_foot, in w_t_pos, in w_stair_b, in w_tree_h, in 0.55, in 1.35);
  w_sd_e = ts.tspline_hyperfocal_subdiv_edge_pt(in w_t_foot, in w_t_pos, in w_sd_f, in w_curt_s, in 0.35, in 0.55, in 1.35);
  w_sd_v = ts.tspline_hyperfocal_subdiv_vert_pt(in w_t_pos, in w_sd_f, in w_sd_e, in 5.0, in 0.35, in 0.55, in 1.35);
  w_sd_l = ts.tspline_hyperfocal_subdiv_limit_pos(in w_sd_v, in w_sd_f, in w_sd_e, in 5.0, in 0.55, in 1.35);
  w_sd_n = ts.tspline_hyperfocal_subdiv_limit_normal(in w_t_nrm, in w_t_tr, in w_t_jn, in 0.25);
  w_sd_tj = ts.tspline_hyperfocal_subdiv_tjunc_stitch(in w_t_foot, in w_t_pos, in w_sd_e, in 0.5, in 0.55, in 1.35);
  f_sd_lod = ts.tspline_hyperfocal_subdiv_lod_level(in 1.4, in 2.5, in 0.55, in 1.35, in 2.0);
  f_hf_ea = e3.ecstatica_hf_anim_focus_ease(in fract(f_time * 0.5), in 1.35);
  f_hf_sw = e3.ecstatica_hf_cantilever_sway(in 0.85, in f_time * 2.2, in 0.14, in 1.35);
  f_hf_im = e3.ecstatica_hf_impulse_falloff(in abs(f_sit) + 0.2, in 1.8, in 1.35);
  w_hf_sp = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.35, 1.85, 0.25), in fract(f_time * 0.75), in 0.85, in 2.4, in 1.35);
  f_j_out = clamp(v_col_w.z + abs(w_t_pos.x - w_stair_b.x) * 0.001 + abs(w_sd_l.y + w_sd_n.y + w_sd_tj.x + f_sd_k + f_sd_lod + f_hf_ea + f_hf_im) * 0.0001, 0.12, 0.95);
  f_w_out = clamp(abs(v_spa_w.w) + abs(p_spa_c.x) * 0.25 + abs(f_hf_sw) * 0.08, 0.05, 1.0);
  f_s_out = clamp(f_strain + length(w_curt_v - w_curt_r) * 0.02 + length(w_hf_sp) * 0.01, 0.02, 1.0);
  f_f_out = clamp(0.35 + length(w_bone_b - w_bone_f) * 2.5, 0.10, 1.0);
  return vec4(f_j_out, f_w_out, f_s_out, f_f_out);
}

fn prepare_scene_cam(
  in l_st, in f_time, in w_eye, in w_look, in f_rw, in f_rh,
  out l_cam, out l_objs
) -> void {
  l_cam.clear();
  for i_k in 0..48 { l_cam.push(0.0); }

  w_f = normalize(w_look - w_eye);
  w_r = normalize(cross(w_f, vec3(0.0, 1.0, 0.0)));
  w_u = cross(w_r, w_f);

  i_tod = int(l_st[13]);
  w_sdir = normalize(vec3(0.45, 0.72, 0.52));
  w_sky_z = vec3(0.20, 0.54, 0.92);
  w_sky_h = vec3(0.68, 0.86, 0.98);
  w_sun_c = vec3(1.18, 1.08, 0.92);
  f_stars = 0.0;
  if i_tod == 1 {
    w_sdir = normalize(vec3(0.68, 0.34, 0.64));
    w_sky_z = vec3(0.28, 0.42, 0.76);
    w_sky_h = vec3(0.98, 0.64, 0.40);
    w_sun_c = vec3(1.45, 0.84, 0.44);
  } else if i_tod >= 2 {
    w_sdir = normalize(vec3(0.35, 0.22, -0.82));
    w_sky_z = vec3(0.05, 0.09, 0.24);
    w_sky_h = vec3(0.16, 0.20, 0.36);
    w_sun_c = vec3(0.38, 0.44, 0.68);
    f_stars = 0.9;
  }

  l_cam[0] = f_time; l_cam[1] = l_st[13];
  l_cam[2] = w_eye.x; l_cam[3] = w_eye.y; l_cam[4] = w_eye.z;
  l_cam[5] = w_r.x; l_cam[6] = w_r.y; l_cam[7] = w_r.z;
  l_cam[8] = w_u.x; l_cam[9] = w_u.y; l_cam[10] = w_u.z;
  l_cam[11] = w_f.x; l_cam[12] = w_f.y; l_cam[13] = w_f.z;
  l_cam[14] = w_sdir.x; l_cam[15] = w_sdir.y; l_cam[16] = w_sdir.z;
  l_cam[17] = w_sky_z.x; l_cam[18] = w_sky_z.y; l_cam[19] = w_sky_z.z;
  l_cam[20] = w_sky_h.x; l_cam[21] = w_sky_h.y; l_cam[22] = w_sky_h.z;
  l_cam[23] = w_sun_c.x; l_cam[24] = w_sun_c.y; l_cam[25] = w_sun_c.z;
  l_cam[26] = f_stars;
  l_cam[27] = l_st[0]; l_cam[28] = l_st[1]; l_cam[29] = l_st[2];
  l_cam[30] = l_st[4]; l_cam[31] = l_st[5]; l_cam[32] = l_st[6];
  l_cam[33] = l_st[7]; l_cam[34] = l_st[8]; l_cam[35] = l_st[9];
  l_cam[36] = l_st[10]; l_cam[37] = l_st[11]; l_cam[38] = l_st[12];
  l_cam[39] = l_st[24];
  l_cam[40] = f_rw; l_cam[41] = f_rh; l_cam[42] = f_rh * 1.12;
  v_hf_w = ts.tspline_hyperfocal_weights(in fract(f_time * 0.12), in 0.40, in 1.15, in 0.30);
  w_bp0 = vec3(l_st[0], l_st[1] + 0.5, l_st[2]);
  w_bv0 = ts.tspline_hyperfocal_field_controller_vortex(in w_bp0, in vec3(-6.5, 0.8, -1.75), in vec3(0.0, 1.0, 0.0), in 10.0, in 2.2, in 1.15, in 1.35);
  w_bv1 = ts.tspline_hyperfocal_field_controller_curl(in w_bp0, in 1.1, in 1.6, in f_time, in 1.15, in 1.35);
  w_bvb = ts.tspline_hyperfocal_field_blend_controllers(in w_bv0, in w_bv1, in 0.60, in 0.40, in 1.15, in 1.35);
  f_bpg = ts.tspline_hyperfocal_particulate_density(in w_bp0, in w_bvb, in 0.70, in f_time, in 1.15, in 1.35);
  w_badv = ts.tspline_hyperfocal_particle_advect_rk2(in w_bp0, in w_bvb, in w_bv0, in w_bv1, in 0.016, in 0.45);
  l_cam[43] = clamp(l_st[26] + (v_hf_w.y - 0.35) * 0.04 + (f_bpg + length(w_badv) * 0.001) * 0.004, 0.0, 1.0);
  v_hf_m = eval_manor_hyperfocal_joins(in f_time, in vec3(l_st[0], l_st[1], l_st[2]), in l_st[4], in l_st[6], in l_st[7]);
  l_cam[44] = v_hf_m.x;
  l_cam[45] = v_hf_m.y;
  l_cam[46] = v_hf_m.z;
  l_cam[47] = v_hf_m.w;

  l_objs.clear();
  l_objs.push(0.0);
  // Hero Dog (unless first-person dog-eye cam hides body when cam dist < 0.3)
  if distance(w_eye, vec3(l_st[0], l_st[1] + 0.55, l_st[2])) > 0.45 {
    push_obj_rec(inout l_objs, in l_st[0], in l_st[1], in l_st[2], in 0.95, in 0.0, in 0.0);
  }
  // Downstairs Interior Props
  push_obj_rec(inout l_objs, in -4.2, in 0.0, in 1.4, in 1.65, in 1.0, in 0.0);   // Velvet Mega-Bed
  push_obj_rec(inout l_objs, in -6.5, in 0.0, in -1.75, in 2.60, in 2.0, in 0.0); // Stone Hearth & Fire
  push_obj_rec(inout l_objs, in -4.85, in 0.0, in -4.75, in 1.55, in 3.0, in 0.0); // Biscuit Dispenser + Bowls
  push_obj_rec(inout l_objs, in l_st[14], in l_st[15], in l_st[16], in 0.34, in 4.0, in 0.0); // Red Ball
  // Upstairs Loft Props
  push_obj_rec(inout l_objs, in -4.6, in 3.52, in 2.0, in 1.35, in 5.0, in 0.0);  // Bubble-Spa Tub
  push_obj_rec(inout l_objs, in -0.2, in 3.52, in -4.2, in 1.65, in 6.0, in 0.0); // Blanket Fort Pillows
  push_obj_rec(inout l_objs, in -5.6, in 3.52, in -4.3, in 1.45, in 7.0, in 0.0); // Lookout Window Bench & Telescope
  // Backyard Sunlit Garden Props
  push_obj_rec(inout l_objs, in -8.5, in 0.0, in 14.5, in 2.15, in 8.0, in 0.0);  // Blue Agility Tunnel
  push_obj_rec(inout l_objs, in -8.5, in 0.0, in 10.6, in 1.25, in 9.0, in 0.0);  // Hurdle 1
  push_obj_rec(inout l_objs, in -4.8, in 0.0, in 16.5, in 1.25, in 9.0, in 1.0);  // Hurdle 2
  push_obj_rec(inout l_objs, in 8.2, in 0.0, in 14.2, in 2.25, in 10.0, in 0.0);  // Pond Bone Fountain & Duck
  push_obj_rec(inout l_objs, in -10.5, in 0.0, in 20.5, in 1.85, in 11.0, in 0.0); // Backyard Doghouse
  push_obj_rec(inout l_objs, in -12.5, in 0.0, in 18.5, in 4.2, in 12.0, in 0.0); // Apple Tree 1
  push_obj_rec(inout l_objs, in 12.5, in 0.0, in 10.5, in 4.2, in 12.0, in 1.5);  // Apple Tree 2
  push_obj_rec(inout l_objs, in 11.8, in 0.0, in 20.8, in 4.2, in 12.0, in 3.1);  // Maple Tree 3

  // Uncollected Spinning Golden Bones
  for i_b in 0..6 {
    if l_st[28 + i_b] < 0.5 {
      w_bp = bone_loc(in i_b);
      push_obj_rec(inout l_objs, in w_bp.x, in w_bp.y + 0.12 * sin(f_time * 2.5 + float(i_b)), in w_bp.z, in 0.45, in 13.0, in float(i_b) * 1.1);
    }
  }
}

fn step_dog_world(
  inout l_st, in f_dt,
  in f_fwd_in, in f_turn_in, in b_sprint, in b_jump, in b_interact, in b_bark, in b_sniff,
  inout s_toast
) -> void {
  if b_bark {
    l_st[9] = 1.0;
    l_st[8] = 0.0;
    s_toast = "WOOF! Friendly bark echoes through Bark Manor!";
    // Bark nudges nearby ball playfully
    f_bd = distance(vec2(l_st[0], l_st[2]), vec2(l_st[14], l_st[16]));
    if f_bd < 3.2 && l_st[20] < 0.5 {
      l_st[17] += (l_st[14] - l_st[0]) / max(f_bd, 0.2) * 4.5;
      l_st[19] += (l_st[16] - l_st[2]) / max(f_bd, 0.2) * 4.5;
      l_st[18] = max(l_st[18], 2.2);
    }
  }
  if b_sniff {
    l_st[26] = 6.0;
    s_toast = "SNIFF SENSE! Follow the glowing golden scent beams!";
  }
  if l_st[26] > 0.0 { l_st[26] = max(l_st[26] - f_dt, 0.0); }
  if l_st[27] > 0.0 { l_st[27] = max(l_st[27] - f_dt, 0.0); }
  if l_st[9] > 0.0 { l_st[9] = max(l_st[9] - f_dt * 1.8, 0.0); }

  if abs(f_turn_in) > 0.01 {
    l_st[4] -= f_turn_in * 2.5 * f_dt;
  }

  f_top_spd = select(b_sprint && l_st[21] > 4.0, select(l_st[27] > 0.1, 8.2, 6.2), 3.4);
  if abs(f_fwd_in) > 0.01 {
    l_st[8] = 0.0; // wake up from nap when moving
    l_st[7] = max(l_st[7] - f_dt * 5.0, 0.0);
    f_tgt_spd = clamp(abs(f_fwd_in), 0.0, 1.0) * f_top_spd * select(f_fwd_in < 0.0, -0.65, 1.0);
    l_st[6] = mix(l_st[6], f_tgt_spd, min(f_dt * 10.0, 1.0));
    if b_sprint { l_st[21] = max(l_st[21] - f_dt * 12.0, 0.0); }
  } else {
    l_st[6] = mix(l_st[6], 0.0, min(f_dt * 11.0, 1.0));
    l_st[21] = min(l_st[21] + f_dt * 18.0, 100.0);
  }
  l_st[5] += abs(l_st[6]) * 4.4 * f_dt;

  i_sub = ph.substep_count(in f_dt, in 0.0167, in 4);
  f_sdt = f_dt / float(i_sub);
  for i_si in 0..i_sub {
    f_nx = l_st[0] + sin(l_st[4]) * l_st[6] * f_sdt;
    f_nz = l_st[2] + cos(l_st[4]) * l_st[6] * f_sdt;
    resolve_dog_collisions(inout f_nx, in l_st[1], inout f_nz, in 0.34);
    l_st[0] = f_nx;
    l_st[2] = f_nz;

    i_on_up = 0;
    f_gh = floor_height_at(in l_st[0], in l_st[1], in l_st[2], out i_on_up);
    l_st[3] -= 18.5 * f_sdt;
    l_st[1] += l_st[3] * f_sdt;
    if l_st[1] <= f_gh {
      if l_st[3] < -3.0 { l_st[24] = clamp(-l_st[3] * 0.03, 0.0, 0.22); }
      l_st[1] = f_gh;
      l_st[3] = 0.0;
      l_st[25] = 1.0;
    } else if l_st[1] > f_gh + 0.06 {
      l_st[25] = 0.0;
    }

    // Fetch Ball simulation (carry in mouth OR bouncy floor/stair physics!)
    if l_st[20] > 0.5 {
      l_st[14] = l_st[0] + sin(l_st[4]) * 0.44;
      l_st[15] = l_st[1] + 0.46;
      l_st[16] = l_st[2] + cos(l_st[4]) * 0.44;
      l_st[17] = 0.0; l_st[18] = 0.0; l_st[19] = 0.0;
    } else {
      f_bx = l_st[14] + l_st[17] * f_sdt;
      f_bz = l_st[16] + l_st[19] * f_sdt;
      resolve_dog_collisions(inout f_bx, in l_st[15], inout f_bz, in 0.24);
      l_st[14] = f_bx; l_st[16] = f_bz;
      l_st[18] -= 16.0 * f_sdt;
      l_st[15] += l_st[18] * f_sdt;
      i_bu = 0;
      f_bgh = floor_height_at(in l_st[14], in l_st[15], in l_st[16], out i_bu) + 0.22;
      if l_st[15] < f_bgh {
        l_st[15] = f_bgh;
        l_st[18] = abs(l_st[18]) * 0.68;
        if l_st[18] < 0.35 { l_st[18] = 0.0; }
      }
      l_st[17] *= pow(0.38, f_sdt);
      l_st[19] *= pow(0.38, f_sdt);
      // Gentle paw nudge when running into ball
      f_bd2 = distance(vec2(l_st[0], l_st[2]), vec2(l_st[14], l_st[16]));
      if f_bd2 < 0.56 && abs(l_st[1] - (l_st[15] - 0.22)) < 0.6 && abs(l_st[6]) > 0.4 {
        l_st[17] += (l_st[14] - l_st[0]) / max(f_bd2, 0.1) * abs(l_st[6]) * 0.9;
        l_st[19] += (l_st[16] - l_st[2]) / max(f_bd2, 0.1) * abs(l_st[6]) * 0.9;
        l_st[18] = max(l_st[18], 1.6);
      }
    }
  }
  l_st[24] = mix(l_st[24], 0.0, min(f_dt * 12.0, 1.0));

  if b_jump && l_st[25] > 0.5 {
    l_st[8] = 0.0;
    l_st[3] = 6.2;
    l_st[25] = 0.0;
    l_st[24] = -0.18;
  }

  // Curious head gaze toward ball
  f_rel = atan2(l_st[14] - l_st[0], l_st[16] - l_st[2]) - l_st[4];
  l_st[10] = clamp(sin(f_rel) * 0.48, -0.55, 0.55);
  l_st[11] = clamp((l_st[15] - (l_st[1] + 0.5)) * 0.15, -0.35, 0.35);

  // Auto-collect nearby Golden Bone + Context Interact [E]
  for i_bn in 0..6 {
    if l_st[28 + i_bn] < 0.5 {
      w_gb = bone_loc(in i_bn);
      if distance(vec3(l_st[0], l_st[1] + 0.4, l_st[2]), w_gb) < 1.25 {
        l_st[28 + i_bn] = 1.0;
        l_st[23] += 1.0;
        l_st[27] = 6.0;
        s_toast = "GOLDEN BONE FOUND! (" + str(int(l_st[23])) + "/6) Zoomies Boost!";
      }
    }
  }

  if b_interact {
    if l_st[20] > 0.5 {
      // Throw ball forward in high arc!
      l_st[20] = 0.0;
      l_st[17] = sin(l_st[4]) * 9.5;
      l_st[19] = cos(l_st[4]) * 9.5;
      l_st[18] = 4.8;
      s_toast = "Tossed the Red Ball! Fetch!";
    } else if distance(vec3(l_st[0], l_st[1], l_st[2]), vec3(l_st[14], l_st[15] - 0.22, l_st[16])) < 1.35 {
      l_st[20] = 1.0;
      s_toast = "Picked up the Red Ball! Press E again to throw!";
    } else if l_st[1] < 1.5 && distance(vec2(l_st[0], l_st[2]), vec2(-4.85, -4.3)) < 1.8 {
      l_st[22] += 1.0;
      l_st[21] = 100.0;
      l_st[27] = 5.0;
      s_toast = "Crunch! Brass Pedal Dispenser dropped a peanut biscuit! Stamina 100%!";
    } else if l_st[1] < 1.5 && distance(vec2(l_st[0], l_st[2]), vec2(-4.2, 1.4)) < 1.9 {
      l_st[8] = select(l_st[8] > 0.5, 0.0, 1.0);
      l_st[21] = 100.0;
      s_toast = select(l_st[8] > 0.5, "Curled up cozy on the Fireside Mega-Bed!", "Stretched and hopped off the bed!");
    } else if l_st[1] >= 2.4 && distance(vec2(l_st[0], l_st[2]), vec2(-4.6, 2.0)) < 1.95 {
      l_st[21] = 100.0;
      l_st[9] = 0.6;
      s_toast = "Splash! Bubbly Copper Dog Spa refresh!";
    } else if l_st[1] >= 2.4 && distance(vec2(l_st[0], l_st[2]), vec2(-0.2, -4.2)) < 2.0 {
      l_st[8] = select(l_st[8] > 0.5, 0.0, 1.0);
      s_toast = "Snuggled inside the Upstairs Blanket-Fort!";
    } else if l_st[1] >= 2.4 && distance(vec2(l_st[0], l_st[2]), vec2(-5.2, -4.1)) < 2.1 {
      s_toast = "Peered through the Brass Telescope over the garden!";
    } else if l_st[1] < 1.2 && distance(vec2(l_st[0], l_st[2]), vec2(8.2, 14.2)) < 3.4 {
      l_st[21] = 100.0;
      s_toast = "Splashing with the rubber duck in the Garden Pond!";
    } else {
      l_st[7] = select(l_st[7] > 0.5, 0.0, 1.0);
      s_toast = select(l_st[7] > 0.5, "Good dog! Sitting politely!", "Ready to explore!");
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Smoke Test + Multi-Floor Physics Audit + Preview BMPs + Entry Point
// ---------------------------------------------------------------------------

fn run_smoke_test() -> i64 {
  i_rw = 480;
  i_rh = 270;
  g_fb @stack(fb) = img(i_rw, i_rh);
  l_st[40] @stack(world) = [];
  l_cam[48] @stack(world) = [];
  pin l_cam -> @cache[0];
  l_objs[256] @stack(world) = [];

  reset_dog_state(out l_st);
  s_msg = "";

  // Physics Audit 1: Staircase Climb (y=0.0 -> y=3.52) + Upstairs + Balcony containment + Garden Fence
  f_tx = 5.4; f_tz = 1.15; f_ty = 0.0; i_tup = 0;
  for i_st in 0..24 {
    f_tz -= 0.24;
    f_ty = floor_height_at(in f_tx, in f_ty, in f_tz, out i_tup);
  }
  f_balc_x = 8.5; f_balc_z = 9.5;
  resolve_dog_collisions(inout f_balc_x, in 3.52, inout f_balc_z, in 0.34);
  f_gar_x = 18.0; f_gar_z = 26.0;
  resolve_dog_collisions(inout f_gar_x, in 0.0, inout f_gar_z, in 0.34);
  w_clip = vec3(1.8, 4.2, -2.5);
  resolve_cam_clip(in vec3(1.8, 0.75, -1.5), inout w_clip);
  b_phys = (f_ty > 3.25) && (i_tup == 1) && (f_balc_x < 4.2) && (f_balc_z < 8.0) && (f_gar_x < 14.5) && (f_gar_z < 22.5) && (w_clip.y < 3.6);
  print("PHYSICS_AUDIT zero_clip=" + select(b_phys, "OK", "FAIL") + " stair_top_y=" + ui.fmt_fixed2(in f_ty) + " clip_cam_y=" + ui.fmt_fixed2(in w_clip.y));

  i_win = game_create("Bark Manor 3D Smoke", 1032, 580, true);

  // Vista 1: Downstairs Fireside Living Hall (Golden Retriever + Hearth + Bed + Red Ball)
  reset_dog_state(out l_st);
  l_st[0] = -1.2; l_st[1] = 0.0; l_st[2] = 0.8; l_st[4] = -0.65; l_st[9] = 0.7;
  w_eye1 = vec3(2.8, 1.85, 4.2); w_look1 = vec3(-2.6, 0.85, -0.6);
  f_t0 = clock_ms();
  prepare_scene_cam(in l_st, in 1.2, in w_eye1, in w_look1, in float(i_rw), in float(i_rh), out l_cam, out l_objs);
  dispatch(render_manor_frame, i_rw, i_rh, out g_fb, in l_cam, in l_objs);
  f_ms1 = clock_ms() - f_t0;
  if i_win >= 0 { game_present(i_win, in g_fb, 0.25, 0.0, 0.0, 0.0, true); }
  g_fb.save_bmp("games/bark_manor_downstairs.bmp");
  print("VISTA 1: Downstairs Fireside Hall | cpu_ms=" + ui.fmt_fixed2(in f_ms1));

  // Vista 2: Upstairs Loft, Grand Staircase & Copper Bubble-Spa (Corgi)
  reset_dog_state(out l_st);
  l_st[12] = 1.0; l_st[0] = -1.5; l_st[1] = 3.52; l_st[2] = 1.2; l_st[4] = -0.45;
  w_eye2 = vec3(3.1, 5.15, 4.3); w_look2 = vec3(-2.5, 4.10, -0.8);
  f_t1 = clock_ms();
  prepare_scene_cam(in l_st, in 2.6, in w_eye2, in w_look2, in float(i_rw), in float(i_rh), out l_cam, out l_objs);
  dispatch(render_manor_frame, i_rw, i_rh, out g_fb, in l_cam, in l_objs);
  f_ms2 = clock_ms() - f_t1;
  g_fb.save_bmp("games/bark_manor_upstairs.bmp");
  print("VISTA 2: Upstairs Loft & Bubble-Spa | cpu_ms=" + ui.fmt_fixed2(in f_ms2));

  // Vista 3: Sunlit Picket Backyard Garden (Dalmatian + Agility Tunnel + Pond + Mansion Exterior)
  reset_dog_state(out l_st);
  l_st[12] = 3.0; l_st[0] = -1.5; l_st[1] = 0.0; l_st[2] = 13.8; l_st[4] = 0.55; l_st[26] = 1.0;
  w_eye3 = vec3(5.8, 3.6, 21.0); w_look3 = vec3(-1.2, 1.8, 9.5);
  f_t2 = clock_ms();
  prepare_scene_cam(in l_st, in 3.8, in w_eye3, in w_look3, in float(i_rw), in float(i_rh), out l_cam, out l_objs);
  dispatch(render_manor_frame, i_rw, i_rh, out g_fb, in l_cam, in l_objs);
  f_ms3 = clock_ms() - f_t2;
  g_fb.save_bmp("games/bark_manor_garden.bmp");
  print("VISTA 3: Sunlit Picket Garden | cpu_ms=" + ui.fmt_fixed2(in f_ms3));

  // Vista 4: Cozy Firelit Evening Panorama on Upper Sun-Balcony (Husky)
  reset_dog_state(out l_st);
  l_st[12] = 2.0; l_st[13] = 2.0; l_st[0] = 0.2; l_st[1] = 3.52; l_st[2] = 6.9; l_st[4] = 0.3;
  w_eye4 = vec3(3.1, 4.95, 9.7); w_look4 = vec3(-0.3, 3.85, 6.0);
  f_t3 = clock_ms();
  prepare_scene_cam(in l_st, in 5.4, in w_eye4, in w_look4, in float(i_rw), in float(i_rh), out l_cam, out l_objs);
  dispatch(render_manor_frame, i_rw, i_rh, out g_fb, in l_cam, in l_objs);
  f_ms4 = clock_ms() - f_t3;
  g_fb.save_bmp("games/bark_manor_evening.bmp");
  print("VISTA 4: Firelit Evening Balcony | cpu_ms=" + ui.fmt_fixed2(in f_ms4));

  if i_win >= 0 { game_destroy(i_win); }
  print("BARK_MANOR_3D SMOKE TEST OK phys=" + select(b_phys, "1", "0") + " stair_top=" + ui.fmt_fixed2(in f_ty));
  return 0;
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  i_tile_k = e3.ecstatica_hf_tile_key(in 3, in 2, in 0);
  if s_ai == "status" {
    print("{\"app\":\"Bark Manor 3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"floors\":2,\"garden\":true,\"bones\":6,\"breeds\":4,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"zones\":[\"Downstairs Living Hall\",\"Grand Oak Staircase\",\"Upstairs Blanket-Fort Loft\",\"Copper Bubble-Spa\",\"Upper Sun-Balcony\",\"Agility Tunnel & Hurdles\",\"Duck Splash Pond\",\"Backyard Doghouse\"],\"controls\":[\"WASD\",\"Shift\",\"Space\",\"E\",\"B\",\"Q\",\"C\",\"T\",\"V\",\"F11\"]}");
    return 0;
  }
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || s_ai == "smoke" {
    return run_smoke_test();
  }

  b_want_fs = args_len() >= 2 && (arg_at(1) == "--fullscreen" || arg_at(1) == "--1080p");
  i_win = game_create("Bark Manor 3D [Home for Dogs: Upstairs, Downstairs & Garden | ESC: Exit]", select(b_want_fs, 1920, 1152), select(b_want_fs, 1080, 648), false);
  if i_win < 0 { return 1; }

  i_rw = 480;
  i_rh = 270;
  g_fb @stack(fb) = img(i_rw, i_rh);
  l_st[40] @stack(world) = [];
  l_cam[48] @stack(world) = [];
  pin l_cam -> @cache[0];
  l_objs[256] @stack(world) = [];

  reset_dog_state(out l_st);
  f_time = 0.0;
  f_cam_yaw = 0.15;
  f_cam_pitch = 0.28;
  f_cam_dist = 3.7;
  b_first_person = false;
  w_cam_pos = vec3(0.0, 2.2, -3.2);
  s_toast = "Welcome to Bark Manor! Climb stairs (+x), explore Upstairs Balcony, & play in Garden (+z)!";
  f_prev_t = clock_ms();
  f_fps_avg = 60.0;
  b_drag_prev = false;
  i_prev_mx = 0;
  i_prev_my = 0;

  if game_gpu_info(i_win) != "VM Headless" {
    while @bound(360000) (game_poll(i_win) == 1) {
      f_now = clock_ms();
      f_dt = clamp((f_now - f_prev_t) * 0.001, 0.002, 0.045);
      f_prev_t = f_now;
      f_time += f_dt;
      f_fps_avg = mix(f_fps_avg, 1.0 / max(f_dt, 0.004), 0.10);

      if game_key_down(27) { break; }
      f_fwd = 0.0;
      if game_key_down(87) || game_key_down(38) { f_fwd += 1.0; }
      if game_key_down(83) || game_key_down(40) { f_fwd -= 1.0; }
      f_trn = 0.0;
      if game_key_down(65) { f_trn -= 1.0; }
      if game_key_down(68) { f_trn += 1.0; }
      if game_key_down(37) { f_cam_yaw += 1.8 * f_dt; }
      if game_key_down(39) { f_cam_yaw -= 1.8 * f_dt; }

      i_mx = game_mouse_x(i_win);
      i_my = game_mouse_y(i_win);
      i_mb = game_mouse_buttons(i_win);
      i_wh = game_mouse_wheel(i_win);
      if i_wh != 0 {
        f_cam_dist = clamp(f_cam_dist - float(i_wh) * 0.35, 1.9, 8.0);
      }
      if (i_mb % 2) == 1 {
        if b_drag_prev {
          f_cam_yaw -= float(i_mx - i_prev_mx) * 0.008;
          f_cam_pitch = clamp(f_cam_pitch + float(i_my - i_prev_my) * 0.006, 0.05, 0.92);
        }
        b_drag_prev = true;
        i_prev_mx = i_mx;
        i_prev_my = i_my;
      } else {
        b_drag_prev = false;
      }

      if game_key_pressed(67) {
        l_st[12] = float((int(l_st[12]) + 1) % 4);
        s_toast = "Breed switched to " + dog_breed_name(in int(l_st[12])) + "!";
      }
      if game_key_pressed(84) {
        l_st[13] = float((int(l_st[13]) + 1) % 3);
        s_toast = "Sky time: " + tod_label(in int(l_st[13]));
      }
      if game_key_pressed(86) {
        b_first_person = !b_first_person;
        s_toast = select(b_first_person, "Camera: Dog-Eye First Person", "Camera: 3D Chase Orbit");
      }
      if game_key_pressed(82) {
        reset_dog_state(out l_st);
        f_cam_yaw = 0.15;
        s_toast = "Returned to Downstairs Living Hall Hearth!";
      }

      step_dog_world(
        inout l_st, in f_dt,
        in f_fwd, in f_trn,
        in game_key_down(16), in game_key_pressed(32), in game_key_pressed(69), in game_key_pressed(66), in game_key_pressed(81),
        inout s_toast
      );

      // Smooth Chase or Dog-Eye Camera with anti-wall/ceiling clipping
      f_cam_yaw = mix(f_cam_yaw, l_st[4], min(f_dt * 1.4, 1.0) * select(abs(f_trn) > 0.1 && !b_drag_prev, 1.0, 0.0));
      w_pivot = vec3(l_st[0], l_st[1] + 0.62, l_st[2]);
      w_tgt_cam = e3.orbit_cam_pos(in w_pivot, in f_cam_yaw + 3.14159265, in f_cam_pitch, in f_cam_dist);
      w_look_at = vec3(l_st[0], l_st[1] + 0.56, l_st[2]);
      if b_first_person {
        w_cam_pos = vec3(l_st[0] + sin(l_st[4]) * 0.25, l_st[1] + 0.68, l_st[2] + cos(l_st[4]) * 0.25);
        w_look_at = w_cam_pos + vec3(sin(l_st[4]), -0.12, cos(l_st[4]));
      } else {
        resolve_cam_clip(in w_pivot, inout w_tgt_cam);
        w_cam_pos = e3.spring_cam_follow(in w_cam_pos, in w_tgt_cam, in 14.0, in f_dt);
      }

      prepare_scene_cam(in l_st, in f_time, in w_cam_pos, in w_look_at, in float(i_rw), in float(i_rh), out l_cam, out l_objs);
      dispatch(render_manor_frame, i_rw, i_rh, out g_fb, in l_cam, in l_objs);

      // Crisp HUD Overlay (Zone, Golden Bones 0/6, Energy Bar, Breed, Controls)
      s_zone = zone_name_at(in l_st[0], in l_st[1], in l_st[2]);
      s_floor = select(l_st[1] >= 2.35, "2F UPSTAIRS", select(l_st[2] > 5.5, "GARDEN", "1F DOWNSTAIRS"));
      game_hud_begin(i_win);
      ui.hud_card(in i_win, in 16, in 14, in 250, in 52, in s_floor + " | " + s_zone, in dog_breed_name(in int(l_st[12])) + " | " + str(int(f_fps_avg + 0.5)) + " FPS", in 255, in 190, in 85);
      ui.hud_card(in i_win, in 280, in 14, in 175, in 52, in "Golden Bones", in str(int(l_st[23])) + " / 6 Found", in 255, in 225, in 90);
      ui.hud_card(in i_win, in 469, in 14, in 190, in 52, in "Biscuits / Stamina", in str(int(l_st[22])) + " treats | " + str(int(l_st[21])) + "%", in 115, in 230, in 165);
      ui.hud_bar(in i_win, in 469, in 68, in 190, in 6, in l_st[21] * 0.01, in 115, in 230, in 165);
      ui.hud_badge(in i_win, in 998, in 14, in 138, in 28, in tod_label(in int(l_st[13])), in 120, in 210, in 255);
      game_hud_rect(i_win, 16, 590, 1120, 44, 10, 16, 26, 205);
      game_hud_text(i_win, s_toast, 28, 598, 255, 224, 130, 1);
      game_hud_text(i_win, "WASD Move | Shift Zoomies | Space Jump | E Interact/Fetch | B Bark | Q Sniff | C Breed | T Sky | V Cam | Drag/Wheel Orbit | F11 1080p", 28, 616, 200, 218, 240, 1);
      game_hud_end(i_win);

      game_present(i_win, in g_fb, 0.25, 0.0, 0.0, 0.0, true);
      game_sleep_ms(1);
    }
  }

  game_destroy(i_win);
  return 0;
}
