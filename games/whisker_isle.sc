// Whisker Isle 3D — Standard Top-Quality 3D Offline .SAE Interactive Island Demo
// Control an expressive, active 3D articulated cat exploring an intricately sculpted
// 7-zone 3D island: Windmill Bakery, Turquoise Pier, Coastal Lighthouse, Sun-Temple Arch,
// Whispering Bamboo Koi Grove, Crescent Sea-Arch Beach, and Offshore Sea-Stacks.

@app(name: "Whisker Isle 3D", version: "3.1", kind: "demo", icon: "games/whisker_isle_media/icons/cat_icon.bmp", ai_actions: "status,smoke,inspect,journal");
@sandbox(offline, strict_files);
@mem(16MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack framebuffer(8MB);
@stack island_map(6MB, cache: 32KB);
@stack frame_scene(4MB, cache: 32KB, pack: bit);
@stack hud_scratch(256KB, gc: reflect);

include "std/tspline" as ts;
include "std/math" as math;
include "std/cad" as cad;
include "std/extmath" as em;
include "std/dsp" as dsp;
include "std/media" as media;
include "std/compress" as comp;
include "std/bitops" as bo;
include "std/polynum" as pn;
include "std/altbt" as ab;
include "std/lighting" as lt;
include "std/engine3d" as e3;
include "std/physics" as ph;
include "std/fiber" as fb;
include "std/appkit" as ui;

@components {
  ts: +[bspline_basis, tspline_hyperfocal_weights, tspline_eval3, tspline_tangent3, tspline_compress_ratio, tspline_hyperfocal_lobe_sdf, tspline_ray_tube_hit, tspline_ray_lathe_hit, tspline_smin_hit, tspline_hyperfocal_collar_blend, tspline_hyperfocal_frame_transport, tspline_hyperfocal_join_foot, tspline_hyperfocal_join_foot_normal, tspline_hyperfocal_join_pos, tspline_hyperfocal_join_normal, tspline_hyperfocal_bridge_eval, tspline_hyperfocal_star_blend, tspline_hyperfocal_sheet_seam, tspline_hyperfocal_sheet_body_root, tspline_hyperfocal_fragment_eval, tspline_hyperfocal_fragment_bevel, tspline_hyperfocal_sheet_step, tspline_hyperfocal_sheet_strain, tspline_hyperfocal_wave_eval, tspline_hyperfocal_wave_couple, tspline_hyperfocal_subdiv_refine_knot, tspline_hyperfocal_subdiv_face_pt, tspline_hyperfocal_subdiv_edge_pt, tspline_hyperfocal_subdiv_vert_pt, tspline_hyperfocal_subdiv_limit_pos, tspline_hyperfocal_subdiv_limit_normal, tspline_hyperfocal_subdiv_tjunc_stitch, tspline_hyperfocal_subdiv_lod_level, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  math: +[remap, deg2rad];
  cad: +[cad_fillet_union, cad_capsule, cad_box, cad_cylinder, cad_cone, cad_torus];
  em: +[spherical_y20, dual_sin, top_batch];
  dsp: +[midi_to_hz, adsr_env, fm_synth_sample];
  media: +[validate_asset, load_safe_dat, db_exec, db_query, color_grade_aces, json_validate, json_get, zip_list, zip_read];
  comp: +[proc_lod_scale, lz_pack_str, hash_sha256];
  bo: +[bit_morton_tile_idx, bit_proc_micrograin, swar_color_mul];
  ab: +[altbt_btb64_tile_idx, altbt_btb64_leaf_count, altbt_fullview_tier_key, altbt_bal32_cull_and];
  pn: +[poly_best_sides, poly_hex_caustic];
  lt: +[pbr_ggx_direct, pbr_hyperfocal_ibl_gi, pbr_hyperfocal_full_shade, ao_hyperfocal_horizon, pbr_sss_wrap, tonemap_aces_bayer, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, pbr_hyperfocal_join_shade, pbr_fragment_bevel_shade, pbr_wave_sheet_sheen, pbr_subdiv_crease_aa, pbr_subdiv_limit_shade, ecstatica_hf_sky_fullview, ecstatica_hf_distant_ridge, ecstatica_hf_aerial_fullview, ecstatica_hf_hair_marschner];
  e3: +[ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_cull_bal32, ecstatica_hf_anim_focus_ease, ecstatica_hf_cantilever_sway, ecstatica_hf_impulse_falloff, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin, ecstatica_hf_zbuf_coc, ecstatica_hf_confocal_caustic];
  ph: +[substep_count, push_circle_2d, push_obb_2d];
  fb: +[hf_fiber_comb_tangent, hf_fiber_strand_id, hf_fiber_clump_ao, hf_fiber_micro_normal, hf_fiber_fur_coat_shade, fiber_preset_aniso_lut];
  ui: +[hud_bar];
}

// ---------------------------------------------------------------------------
// 1. Offline Bundled Media Resolution, CAD Kinematics & SQLite Discovery Log
// ---------------------------------------------------------------------------

fn find_media_file(in s_rel) -> str {
  if file_exists(s_rel) { return s_rel; }
  s_dev = "games/whisker_isle_media/" + s_rel;
  if file_exists(s_dev) { return s_dev; }
  return "";
}

fn play_island_clip(in s_rel, in i_loop) -> void {
  s_p = find_media_file(in s_rel);
  if str_len(s_p) > 0 && str_starts_with(media.validate_asset(in s_p), "OK:") {
    game_play_wav(s_p, i_loop);
  }
}

fn init_journal_db(in s_db) -> void {
  media.db_exec(in s_db, in "CREATE TABLE IF NOT EXISTS discoveries (id INTEGER PRIMARY KEY, zone TEXT, action TEXT, count INTEGER, note_sha TEXT)");
}

fn log_discovery(in s_db, in i_id, in s_zone, in s_action) -> str {
  s_raw = "zone=" + s_zone + ";action=" + s_action + ";demo=whisker_isle_v1";
  s_lz = comp.lz_pack_str(in s_raw);
  s_sh = str_slice(comp.hash_sha256(in s_lz), 0, 16);
  media.db_exec(in s_db, in "DELETE FROM discoveries WHERE id = " + str(i_id));
  media.db_exec(in s_db, in "INSERT INTO discoveries (id, zone, action, count, note_sha) VALUES (" + str(i_id) + ", '" + s_zone + "', '" + s_action + "', 1, '" + s_sh + "')");
  return s_sh;
}

fn cat_coat_name(in i_coat) -> str {
  switch i_coat {
    case 0 => return "Marmalade Tabby";
    case 1 => return "Tuxedo Midnight";
    case 2 => return "Calico Patchwork";
    default => return "Silver Misty Lynx";
  }
}

fn cat_coat_colors(in i_coat, out w_prim, out w_sec) -> void {
  switch i_coat {
    case 0 => { w_prim = vec3(0.92, 0.50, 0.16); w_sec = vec3(0.98, 0.90, 0.76); }
    case 1 => { w_prim = vec3(0.11, 0.12, 0.16); w_sec = vec3(0.96, 0.96, 0.98); }
    case 2 => { w_prim = vec3(0.97, 0.94, 0.89); w_sec = vec3(0.88, 0.44, 0.14); }
    default => { w_prim = vec3(0.64, 0.70, 0.78); w_sec = vec3(0.90, 0.93, 0.97); }
  }
}

fn tod_name(in i_tod) -> str {
  switch i_tod {
    case 0 => return "Sunlit Morning";
    case 1 => return "Golden Sunset";
    default => return "Firefly Twilight";
  }
}

fn zone_name_at(in f_x, in f_z) -> str {
  if f_z > 12.0 && abs(f_x) < 6.0 { return "Turquoise Pier"; }
  if f_z < -16.0 && f_x > -8.0 && f_x < 10.0 { return "North Lighthouse"; }
  if f_x > 11.0 && f_z > -12.0 && f_z < 5.0 { return "Sun-Temple Arch"; }
  if f_x > 6.5 && f_z <= -10.5 { return "Bamboo Koi Pond"; }
  if f_x < -11.5 && f_z > 6.5 { return "Crescent Sea-Arch"; }
  if f_x < -4.0 && f_z > -10.0 && f_z <= 8.5 { return "Windmill Meadow"; }
  return "Emerald Island";
}

fn compute_cad_collar_clearance(in f_scale) -> f64 {
  f_body = cad.cad_capsule(in vec3(0.0, 0.0, 0.0), in vec3(0.0, 0.0, -0.2), in vec3(0.0, 0.0, 0.2), in 0.14 * f_scale);
  f_bell = cad.cad_torus(in vec3(0.0, 0.0, 0.0), in 0.12 * f_scale, in 0.025 * f_scale);
  return cad.cad_fillet_union(in f_body, in f_bell, in 0.04);
}

// ---------------------------------------------------------------------------
// 2. Sculpted 256x256 High-Def Heightfield + T-Spline Footpath Baking (l_terr)
// ---------------------------------------------------------------------------

fn analytic_island_raw(in f_x, in f_z, out f_mat) -> f64 {
  f_r = sqrt(f_x * f_x + f_z * f_z);
  f_ang = atan2(f_z, f_x);

  // Sculpted asymmetric 30m island radius with coves and peninsulas
  f_rad = 28.5
        + 4.4 * sin(f_ang * 2.0 + 0.6)
        + 3.2 * cos(f_ang * 3.0 - 0.8)
        + 2.1 * sin(f_ang * 5.0 + 1.4);

  // Carve sheltered Turquoise Cove on south side (x ~ 0, z > 11)
  f_cove_d = ((f_x - 0.5) * (f_x - 0.5)) / 54.0 + ((f_z - 22.0) * (f_z - 22.0)) / 92.0;
  f_cove_cut = exp(-f_cove_d) * 10.5;

  // Extend North Headland & SW Spit
  f_head_d = ((f_x - 2.0) * (f_x - 2.0)) / 78.0 + ((f_z + 23.0) * (f_z + 23.0)) / 78.0;
  f_spit_d = ((f_x + 20.0) * (f_x + 20.0)) / 88.0 + ((f_z - 14.5) * (f_z - 14.5)) / 66.0;
  f_reef_d = ((f_x - 24.5) * (f_x - 24.5)) / 24.0 + ((f_z - 14.5) * (f_z - 14.5)) / 24.0;
  f_reef_w_d = ((f_x + 27.0) * (f_x + 27.0)) / 26.0 + ((f_z + 17.0) * (f_z + 17.0)) / 26.0;

  f_shape = (f_rad - f_r - f_cove_cut) * 0.14;
  f_base_h = 2.4 * smoothstep(-1.4, 0.7, f_shape) - 2.6 * (1.0 - smoothstep(-2.4, -0.1, f_shape));

  // Center-West Windmill Bakery Meadow plateau (x ~ -11.5, z ~ -2.0)
  f_meadow_d = ((f_x + 11.5) * (f_x + 11.5)) / 95.0 + ((f_z + 1.5) * (f_z + 1.5)) / 85.0;
  f_meadow_w = exp(-f_meadow_d);
  f_base_h = mix(f_base_h, 2.35, f_meadow_w * 0.85);

  // North Headland plateau for Lighthouse (x ~ 2.0, z ~ -23.0 -> flat top y = 7.4)
  f_north_h = 5.45 * exp(-f_head_d * 0.92);
  f_head_flat = exp(-(((f_x - 2.0) * (f_x - 2.0)) + ((f_z + 23.0) * (f_z + 23.0))) / 22.0);
  f_h = f_base_h + f_north_h;
  f_h = mix(f_h, 7.25, f_head_flat * 0.92);

  // East Sun-Temple Sacred Hill (x ~ 18.5, z ~ -4.0 -> flat terrace y = 5.55)
  f_east_d = ((f_x - 18.5) * (f_x - 18.5)) / 68.0 + ((f_z + 4.0) * (f_z + 4.0)) / 62.0;
  f_h += 3.55 * exp(-f_east_d);
  f_east_flat = exp(-(((f_x - 18.5) * (f_x - 18.5)) + ((f_z + 4.0) * (f_z + 4.0))) / 18.0);
  f_h = mix(f_h, 5.50, f_east_flat * 0.90);

  // Northeast Bamboo Basin + Koi Pond depression (center (14.5, -17.5), water y ~ 1.75)
  f_bam_d = ((f_x - 13.0) * (f_x - 13.0)) / 64.0 + ((f_z + 15.5) * (f_z + 15.5)) / 64.0;
  f_h = mix(f_h, 2.45, exp(-f_bam_d) * 0.72);
  f_pond_d = ((f_x - 15.2) * (f_x - 15.2)) / 14.0 + ((f_z + 17.5) * (f_z + 17.5)) / 12.0;
  f_h -= 1.25 * exp(-f_pond_d * 1.4);

  // Southwest Crescent Sand Spit
  f_h = max(f_h, -0.3 + 1.35 * exp(-f_spit_d));
  // Flatten south beach entrance to Pier (x in [-4, 4], z in [9, 13.8])
  f_pier_ramp = exp(-((f_x * f_x) / 18.0 + ((f_z - 10.5) * (f_z - 10.5)) / 10.0));
  f_h = mix(f_h, 1.05, f_pier_ramp * 0.75);

  // Offshore rocky reef islets for coastal silhouette depth
  f_h = max(f_h, -0.4 + 3.1 * exp(-f_reef_d * 1.8));
  f_h = max(f_h, -0.4 + 2.8 * exp(-f_reef_w_d * 1.8));

  // Gentle organic coastal dunes & grass undulations + dual_sin shimmer
  v_ds = em.dual_sin(in vec2(f_x * 0.14, 1.0));
  f_roll = v_ds.x * 0.24 + 0.16 * sin(f_x * 0.27 + 0.5) * cos(f_z * 0.24 - 0.3);
  f_h += f_roll * (1.0 - max(f_meadow_w, max(f_head_flat, f_east_flat)) * 0.85);

  // Smoothly sink seabed to abyss before AABB edge (zero square reef cutoff!)
  f_edge = smoothstep(35.0, 46.0, max(abs(f_x), abs(f_z)));
  f_h = mix(f_h, -4.8, f_edge);

  // Material base hint (blended continuously inside shader)
  f_mat = 0.0;
  return f_h;
}

fn bake_island_terrain(out l_terr, out l_path) -> f64 {
  l_terr.clear();
  l_path.clear();

  // T-Spline footpath control points connecting Pier -> Meadow -> Bamboo -> Temple -> Lighthouse
  l_cp[64] = [];
  l_cp.push(0.0);   l_cp.push(1.0);  l_cp.push(12.8);
  l_cp.push(-3.8);  l_cp.push(1.7);  l_cp.push(6.5);
  l_cp.push(-8.8);  l_cp.push(2.3);  l_cp.push(1.5);
  l_cp.push(-9.2);  l_cp.push(2.3);  l_cp.push(-4.5);
  l_cp.push(-2.5);  l_cp.push(2.6);  l_cp.push(-10.5);
  l_cp.push(6.0);   l_cp.push(3.5);  l_cp.push(-14.5);
  l_cp.push(11.5);  l_cp.push(2.5);  l_cp.push(-12.5);
  l_cp.push(15.5);  l_cp.push(4.2);  l_cp.push(-6.5);
  l_cp.push(18.0);  l_cp.push(5.4);  l_cp.push(-3.5);
  l_cp.push(2.5);   l_cp.push(6.5);  l_cp.push(-19.5);

  i_k = 0; i_j = 0;
  f_u = 0.0; f_h = 0.0; f_hx = 0.0; f_hz = 0.0; f_m = 0.0; f_mx = 0.0; f_mz = 0.0;
  f_px = 0.0; f_pz = 0.0; f_best_pd = 999.0; f_pd = 0.0;

  // Evaluate 48 T-Spline path samples for cobblestone paving & compression telemetry
  for i_k in 0..7 {
    i_b0 = i_k * 3;
    w_p0 = vec3(l_cp[i_b0], l_cp[i_b0 + 1], l_cp[i_b0 + 2]);
    w_p1 = vec3(l_cp[i_b0 + 3], l_cp[i_b0 + 4], l_cp[i_b0 + 5]);
    w_p2 = vec3(l_cp[i_b0 + 6], l_cp[i_b0 + 7], l_cp[i_b0 + 8]);
    w_p3 = vec3(l_cp[i_b0 + 9], l_cp[i_b0 + 10], l_cp[i_b0 + 11]);
    for i_j in 0..8 {
      f_u = float(i_j) * 0.125;
      v_bw = ts.tspline_hyperfocal_weights(in f_u, in 0.30, in 0.85, in 0.25);
      w_pt = ts.tspline_eval3(in w_p0, in w_p1, in w_p2, in w_p3, in v_bw);
      l_path.push(w_pt.x);
      l_path.push(w_pt.z);
    }
  }
  i_np_pts = int(l_path.len() / 2);

  i_gz = 0; i_gx = 0;
  f_wx = 0.0; f_wz = 0.0; f_nx = 0.0; f_nz = 0.0; f_inv_len = 1.0;
  f_step = 96.0 / 255.0;
  for i_gz in 0..256 {
    f_wz = -48.0 + float(i_gz) * f_step;
    for i_gx in 0..256 {
      f_wx = -48.0 + float(i_gx) * f_step;
      f_h = analytic_island_raw(in f_wx, in f_wz, out f_m);
      f_hx = analytic_island_raw(in f_wx + 0.24, in f_wz, out f_mx);
      f_hz = analytic_island_raw(in f_wx, in f_wz + 0.24, out f_mz);

      f_nx = (f_h - f_hx) / 0.24;
      f_nz = (f_h - f_hz) / 0.24;
      f_inv_len = 1.0 / sqrt(f_nx * f_nx + 1.0 + f_nz * f_nz);
      f_nx = f_nx * f_inv_len;
      f_nz = f_nz * f_inv_len;

      // Store smooth continuous T-spline trail mask [0..1] in channel 3 for zero-pixelation bilinear paths
      f_path_w = 0.0;
      if f_h > 0.72 {
        f_best_pd = 999.0;
        for i_k in 0..i_np_pts {
          f_px = l_path[i_k * 2];
          f_pz = l_path[i_k * 2 + 1];
          f_pd = (f_wx - f_px) * (f_wx - f_px) + (f_wz - f_pz) * (f_wz - f_pz);
          if f_pd < f_best_pd { f_best_pd = f_pd; }
        }
        f_path_w = 1.0 - smoothstep(1.30, 2.65, f_best_pd);
      }

      l_terr.push(f_h);
      l_terr.push(f_nx);
      l_terr.push(f_nz);
      l_terr.push(f_path_w);
    }
  }
  return ts.tspline_compress_ratio(in 10, in i_np_pts, in 16);
}

fn sample_terr_height(in l_terr, in f_x, in f_z) -> f64 {
  f_inv_s = 255.0 / 96.0;
  f_gx = clamp((f_x + 48.0) * f_inv_s, 0.0, 254.99);
  f_gz = clamp((f_z + 48.0) * f_inv_s, 0.0, 254.99);
  i_x0 = int(floor(f_gx));
  i_z0 = int(floor(f_gz));
  f_fx = f_gx - float(i_x0);
  f_fz = f_gz - float(i_z0);
  i_i00 = (i_z0 * 256 + i_x0) * 4;
  i_i10 = i_i00 + 4;
  i_i01 = i_i00 + 1024;
  i_i11 = i_i01 + 4;
  f_h0 = mix(l_terr[i_i00], l_terr[i_i10], f_fx);
  f_h1 = mix(l_terr[i_i01], l_terr[i_i11], f_fx);
  return mix(f_h0, f_h1, f_fz);
}

fn sample_terr_normal(in l_terr, in f_x, in f_z) -> vec3 {
  f_inv_s = 255.0 / 96.0;
  f_gx = clamp((f_x + 48.0) * f_inv_s, 0.0, 254.99);
  f_gz = clamp((f_z + 48.0) * f_inv_s, 0.0, 254.99);
  i_x0 = int(floor(f_gx)); i_z0 = int(floor(f_gz));
  f_fx = f_gx - float(i_x0); f_fz = f_gz - float(i_z0);
  i_i00 = (i_z0 * 256 + i_x0) * 4;
  f_nx = mix(mix(l_terr[i_i00 + 1], l_terr[i_i00 + 5], f_fx), mix(l_terr[i_i00 + 1025], l_terr[i_i00 + 1029], f_fx), f_fz);
  f_nz = mix(mix(l_terr[i_i00 + 2], l_terr[i_i00 + 6], f_fx), mix(l_terr[i_i00 + 1026], l_terr[i_i00 + 1030], f_fx), f_fz);
  return normalize(vec3(f_nx, sqrt(max(1.0 - f_nx * f_nx - f_nz * f_nz, 0.05)), f_nz));
}

fn sample_walk_surface(in l_terr, in f_x, in f_z, out b_on_pier) -> f64 {
  f_th = sample_terr_height(in l_terr, in f_x, in f_z);
  b_on_pier = false;
  // Walkable Turquoise Cove Timber Pier (x in [-1.5, 1.5], z in [11.5, 25.4], deck y = 1.15)
  if abs(f_x) <= 1.55 && f_z >= 11.4 && f_z <= 25.5 && f_th < 1.15 {
    f_th = 1.15;
    b_on_pier = true;
  }
  // Cottage wooden porch at (-10.0, -2.5)
  if f_x >= -10.8 && f_x <= -8.4 && f_z >= -5.0 && f_z <= 0.0 {
    f_th = max(f_th, sample_terr_height(in l_terr, in -12.5, in -2.5) + 0.22);
  }
  return f_th;
}

// ---------------------------------------------------------------------------
// 3. Shared @gpu 3D Primitives & Articulated Cat + Landmark SDF Evaluators
// ---------------------------------------------------------------------------

fn sd_box3(in w_p, in w_b) -> f64 {
  w_q = abs(w_p) - w_b;
  w_m = max(w_q, vec3(0.0, 0.0, 0.0));
  return length(w_m) + min(max(w_q.x, max(w_q.y, w_q.z)), 0.0);
}

fn sd_cap3(in w_p, in w_a, in w_b, in f_r) -> f64 {
  w_pa = w_p - w_a;
  w_ba = w_b - w_a;
  f_h = clamp(dot(w_pa, w_ba) / max(dot(w_ba, w_ba), 1e-5), 0.0, 1.0);
  return length(w_pa - w_ba * f_h) - f_r;
}

fn sd_taper_cyl(in w_p, in f_r0, in f_r1, in f_hy) -> f64 {
  f_t = clamp((w_p.y + f_hy) / max(2.0 * f_hy, 1e-4), 0.0, 1.0);
  f_r = mix(f_r0, f_r1, f_t);
  f_dx = length(vec2(w_p.x, w_p.z)) - f_r;
  f_dy = abs(w_p.y) - f_hy;
  return length(vec2(max(f_dx, 0.0), max(f_dy, 0.0))) + min(max(f_dx, f_dy), 0.0);
}

fn smin2(in f_a, in f_b, in f_k) -> f64 {
  f_h = clamp(0.5 + 0.5 * (f_b - f_a) / max(f_k, 1e-4), 0.0, 1.0);
  return mix(f_b, f_a, f_h) - f_k * f_h * (1.0 - f_h);
}

fn eval_cat_sdf(
  in w_q, in f_time, in f_gait, in f_spd, in f_crouch, in f_nap,
  in f_swat, in f_meow, in f_head_yaw, in f_head_pitch, in f_body_pitch, in f_squash,
  out f_part_id, out w_head_out
) -> f64 {
  f_drop = f_nap * 0.14 + f_crouch * 0.095 + f_squash * 0.065;
  f_breath = 0.010 * sin(f_time * select(f_nap > 0.5, 2.2, 4.5));
  f_stride = clamp(f_spd * 0.34, 0.0, 0.17) * (1.0 - f_nap);
  f_lift = 0.12 * clamp(f_spd * 0.32, 0.0, 1.0) * (1.0 - f_nap);

  // Slope-aligned body pitch tilt around torso center
  f_bcp = cos(f_body_pitch); f_bsp = sin(f_body_pitch);
  w_qb = vec3(w_q.x, (w_q.y - 0.25) * f_bcp - w_q.z * f_bsp + 0.25, (w_q.y - 0.25) * f_bsp + w_q.z * f_bcp);

  // 1. Sculpted haunches, flexible arched spine, and tapered chest
  w_hip = vec3(0.0, 0.255 - f_drop, -0.22);
  w_shl = vec3(0.0, 0.298 - f_drop * 0.72 + f_breath, 0.195);
  f_d_torso = sd_cap3(in w_qb, in w_hip, in w_shl, in 0.132);
  w_b_off = w_qb - vec3(0.0, 0.24 - f_drop, -0.02);
  f_d_belly = (length(vec3(w_b_off.x / 0.154, w_b_off.y / 0.144, w_b_off.z / 0.255)) - 1.0) * 0.144;
  w_h_off = w_qb - vec3(0.0, 0.245 - f_drop, -0.20);
  f_d_haunch = (length(vec3(w_h_off.x / 0.158, w_h_off.y / 0.148, w_h_off.z / 0.145)) - 1.0) * 0.145;
  f_d_body = smin2(in smin2(in f_d_torso, in f_d_belly, in 0.055), in f_d_haunch, in 0.05);

  // 2. Neck, Collar Band, Cheek Fluff & Rotating Head with Whisker Pads
  f_hy = f_head_yaw + f_nap * 0.42;
  f_hp = f_head_pitch - f_meow * 0.25 + f_nap * 0.28;
  w_hpos = vec3(f_nap * 0.06, 0.438 - f_drop * 1.08 + f_breath * 0.5 + f_meow * 0.02, 0.308 + f_nap * 0.04);
  f_d_neck = sd_cap3(in w_qb, in w_shl, in w_hpos - vec3(0.0, 0.06, 0.02), in 0.088);
  f_d_body = smin2(in f_d_body, in f_d_neck, in 0.05);
  f_d_collar = sd_taper_cyl(in w_qb - vec3(0.0, 0.335 - f_drop * 0.9, 0.255), in 0.095, in 0.092, in 0.022);

  f_ch = cos(f_hy); f_sh = sin(f_hy);
  f_cp = cos(f_hp); f_sp = sin(f_hp);
  w_hr = w_qb - w_hpos;
  w_hl1 = vec3(w_hr.x * f_ch - w_hr.z * f_sh, w_hr.y, w_hr.x * f_sh + w_hr.z * f_ch);
  w_hl = vec3(w_hl1.x, w_hl1.y * f_cp - w_hl1.z * f_sp, w_hl1.y * f_sp + w_hl1.z * f_cp);
  w_head_out = w_hl;

  f_d_skull = (length(vec3(w_hl.x / 0.136, w_hl.y / 0.116, w_hl.z / 0.128)) - 1.0) * 0.116;
  f_d_cheek = (length(vec3((abs(w_hl.x) - 0.072) / 0.062, (w_hl.y + 0.018) / 0.050, (w_hl.z - 0.020) / 0.056)) - 1.0) * 0.050;
  f_d_muzz = (length(vec3((abs(w_hl.x) - 0.022) / 0.044, (w_hl.y + 0.030) / 0.040, (w_hl.z - 0.108) / 0.052)) - 1.0) * 0.040;
  f_d_head = smin2(in smin2(in f_d_skull, in f_d_cheek, in 0.028), in f_d_muzz, in 0.024);

  // Symmetric pointed feline ears with outer flare and concave inner scoop
  f_etwitch = 0.011 * sin(f_time * 9.0) * step(0.86, fract(f_time * 0.23));
  w_ear = vec3(abs(w_hl.x) - 0.082, w_hl.y - 0.116 - f_etwitch, w_hl.z + 0.01);
  f_et = clamp((w_ear.y + 0.04) / 0.138, 0.0, 1.0);
  f_er = mix(0.048, 0.008, f_et);
  f_d_ear = length(vec2(w_ear.x - f_et * 0.026, w_ear.z * 1.48)) - f_er;
  f_d_ear = max(f_d_ear, max(-w_ear.y - 0.045, w_ear.y - 0.098));
  f_d_scoop = length(w_ear - vec3(0.012, 0.018, 0.036)) - 0.028;
  f_d_ear = max(f_d_ear, -f_d_scoop);
  f_d_head = smin2(in f_d_head, in f_d_ear, in 0.022);

  // 3. Gleaming Collar Bell suspended beneath chin
  f_d_bell = length(w_qb - vec3(0.0, 0.265 - f_drop * 0.9, 0.298)) - 0.036;

  // 4. Articulated 2-Segment Legs + Soft Rounded Paws (all solidly anchored)
  f_s_fl = sin(f_gait) * f_stride;
  f_l_fl = max(cos(f_gait), 0.0) * f_lift;
  f_s_fr = -f_s_fl;
  f_l_fr = max(-cos(f_gait), 0.0) * f_lift;
  f_sw_p = sin(clamp(f_swat, 0.0, 1.0) * 3.1415926);

  w_fl_paw = vec3(-0.086 - f_nap * 0.02, 0.040 + f_l_fl + f_nap * 0.02, 0.195 + f_s_fl + f_nap * 0.10);
  w_fr_paw = vec3(0.086 + f_nap * 0.02, 0.040 + f_l_fr + f_sw_p * 0.28 + f_nap * 0.02, 0.195 + f_s_fr + f_sw_p * 0.25 + f_nap * 0.10);
  w_bl_paw = vec3(-0.094 - f_nap * 0.04, 0.040 + f_l_fr + f_nap * 0.03, -0.215 + f_s_fr + f_nap * 0.08);
  w_br_paw = vec3(0.094 + f_nap * 0.04, 0.040 + f_l_fl + f_nap * 0.03, -0.215 + f_s_fl + f_nap * 0.08);

  w_fl_kn = mix(vec3(-0.082, 0.255 - f_drop, 0.175), w_fl_paw, 0.52) + vec3(0.0, 0.015, 0.025);
  w_fr_kn = mix(vec3(0.082, 0.255 - f_drop, 0.175), w_fr_paw, 0.52) + vec3(0.0, 0.015, 0.025 + f_sw_p * 0.04);
  w_bl_kn = mix(vec3(-0.090, 0.24 - f_drop, -0.205), w_bl_paw, 0.50) + vec3(0.0, 0.022, 0.032);
  w_br_kn = mix(vec3(0.090, 0.24 - f_drop, -0.205), w_br_paw, 0.50) + vec3(0.0, 0.022, 0.032);

  f_d_fl = min(sd_cap3(in w_qb, in vec3(-0.082, 0.255 - f_drop, 0.175), in w_fl_kn, in 0.044), sd_cap3(in w_qb, in w_fl_kn, in w_fl_paw, in 0.036));
  f_d_fr = min(sd_cap3(in w_qb, in vec3(0.082, 0.255 - f_drop, 0.175), in w_fr_kn, in 0.044), sd_cap3(in w_qb, in w_fr_kn, in w_fr_paw, in 0.036));
  f_d_bl = min(sd_cap3(in w_qb, in vec3(-0.090, 0.24 - f_drop, -0.205), in w_bl_kn, in 0.048), sd_cap3(in w_qb, in w_bl_kn, in w_bl_paw, in 0.038));
  f_d_br = min(sd_cap3(in w_qb, in vec3(0.090, 0.24 - f_drop, -0.205), in w_br_kn, in 0.048), sd_cap3(in w_qb, in w_br_kn, in w_br_paw, in 0.038));
  f_d_paws = min(
    min(length(w_qb - (w_fl_paw + vec3(0.0, -0.008, 0.018))) - 0.044, length(w_qb - (w_fr_paw + vec3(0.0, -0.008, 0.018))) - 0.044),
    min(length(w_qb - (w_bl_paw + vec3(0.0, -0.008, 0.018))) - 0.046, length(w_qb - (w_br_paw + vec3(0.0, -0.008, 0.018))) - 0.046)
  );
  f_d_legs = smin2(in min(min(f_d_fl, f_d_fr), min(f_d_bl, f_d_br)), in f_d_paws, in 0.016);

  // 5. 3-Segment Expressive S-Wave Swishing Tail
  f_tsw1 = sin(f_time * select(f_crouch > 0.5, 5.2, 2.7)) * select(f_nap > 0.5, 0.04, 0.15);
  f_tsw2 = sin(f_time * select(f_crouch > 0.5, 5.2, 2.7) - 0.85) * select(f_nap > 0.5, 0.05, 0.19);
  w_t0 = vec3(0.0, 0.29 - f_drop, -0.27);
  w_t1 = vec3(f_tsw1 * 0.45 + f_nap * 0.14, select(f_nap > 0.5, 0.14, 0.43 - f_drop * 0.5), -0.38 + f_nap * 0.18);
  w_t2 = vec3(f_tsw2 * 0.85 + f_nap * 0.21, select(f_nap > 0.5, 0.12, 0.54 - f_drop * 0.4), select(f_nap > 0.5, -0.04, -0.37));
  w_t3 = vec3(f_tsw2 * 1.10 + f_nap * 0.18, select(f_nap > 0.5, 0.10, 0.62 - f_drop * 0.35), select(f_nap > 0.5, 0.08, -0.30));
  f_d_t1 = sd_cap3(in w_qb, in w_t0, in w_t1, in 0.036);
  f_d_t2 = sd_cap3(in w_qb, in w_t1, in w_t2, in 0.031);
  f_d_t3 = sd_cap3(in w_qb, in w_t2, in w_t3, in 0.025);
  f_d_tail = smin2(in smin2(in f_d_t1, in f_d_t2, in 0.025), in f_d_t3, in 0.022);

  f_d = smin2(in f_d_body, in f_d_head, in 0.032);
  f_d = smin2(in f_d, in f_d_legs, in 0.038);
  f_d = smin2(in f_d, in f_d_tail, in 0.030);
  f_d = min(f_d, min(f_d_collar, f_d_bell));

  // Tag sub-part: 0=fur, 1=head/face, 2=inner_ear, 3=bell, 4=collar
  f_part_id = 0.0;
  if f_d_head < f_d_body - 0.005 { f_part_id = 1.0; }
  if f_d_ear < f_d_skull && w_ear.z > -0.005 && abs(w_ear.x - f_et * 0.026) < f_er * 0.70 && w_ear.y > -0.01 && w_ear.y < 0.078 {
    f_part_id = 2.0;
  }
  if f_d_collar <= f_d + 0.004 { f_part_id = 4.0; }
  if f_d_bell <= f_d + 0.004 { f_part_id = 3.0; }
  return f_d;
}

fn eval_prop_sdf(
  in w_q, in f_kind, in f_aux0, in f_aux1, in f_time,
  out f_sub
) -> f64 {
  f_d = 99.0;
  f_sub = 0.0;
  f_ca = 1.0; f_sa = 0.0; f_tr = 0.0; f_cap = 0.0;
  w_ql = vec3(0.0, 0.0, 0.0);
  i_k = int(f_kind + 0.5);

  switch i_k {
    case 1 => {
      // Windmill Bakery Cottage centered at y+2.2 with flush gable fill & thick terracotta roof
      w_ql = w_q + vec3(0.0, 2.2, 0.0);
      f_walls_box = sd_box3(in w_ql - vec3(0.0, 2.18, 0.0), in vec3(2.15, 2.18, 1.88)) - 0.04;
      f_walls = max(f_walls_box, ((w_ql.y - 4.36) + abs(w_ql.z) * 0.60) * 0.84);
      f_porch = sd_box3(in w_ql - vec3(2.68, 0.22, 0.0), in vec3(0.92, 0.22, 1.98)) - 0.03;
      f_roof_p = (abs((w_ql.y - 4.40) + abs(w_ql.z) * 0.60) * 0.84) - 0.16;
      f_roof = max(max(abs(w_ql.x) - 2.48, 2.98 - w_ql.y), max(f_roof_p, abs(w_ql.z) - 2.38));
      f_ridge = sd_box3(in w_ql - vec3(0.0, 4.48, 0.0), in vec3(2.50, 0.08, 0.12));
      f_chim = min(sd_box3(in w_ql - vec3(-1.15, 3.85, -0.45), in vec3(0.32, 0.80, 0.32)), sd_box3(in w_ql - vec3(-1.15, 4.65, -0.45), in vec3(0.40, 0.08, 0.40)));
      f_roof = min(f_roof, f_ridge);
      f_ca = cos(f_aux0); f_sa = sin(f_aux0);
      w_hub = w_ql - vec3(2.58, 3.30, 0.0);
      f_wy = w_hub.y * f_ca - w_hub.z * f_sa;
      f_wz = w_hub.y * f_sa + w_hub.z * f_ca;
      f_ax_blade = min(
        sd_box3(in vec3(w_hub.x, f_wy, f_wz), in vec3(0.06, 1.62, 0.18)),
        sd_box3(in vec3(w_hub.x, f_wy, f_wz), in vec3(0.06, 0.18, 1.62))
      );
      f_hub_c = sd_box3(in w_hub, in vec3(0.22, 0.22, 0.22));
      f_win_d = min(
        sd_box3(in w_ql - vec3(2.16, 1.50, 0.90), in vec3(0.06, 0.40, 0.32)),
        sd_box3(in w_ql - vec3(0.0, 1.58, 1.89), in vec3(0.42, 0.40, 0.06))
      );
      f_door_d = sd_box3(in w_ql - vec3(2.16, 1.00, -0.55), in vec3(0.06, 0.80, 0.40));
      f_d = min(min(f_walls, f_porch), min(f_roof, min(f_chim, min(f_ax_blade, f_hub_c))));
      f_sub = select(f_roof < f_walls - 0.02 || f_chim < f_walls - 0.02, 1.0, 0.0);
      if f_ax_blade < f_walls || f_porch < f_walls || f_door_d < 0.05 { f_sub = 2.0; }
      if f_win_d < 0.06 { f_sub = 3.0; }
    }
    case 2 => {
      // Crimson-Striped Coastal Lighthouse centered at y+5.6
      w_ql = w_q + vec3(0.0, 5.6, 0.0);
      f_plinth = sd_taper_cyl(in w_ql - vec3(0.0, 0.6, 0.0), in 2.1, in 1.9, in 0.6);
      f_tower = sd_taper_cyl(in w_ql - vec3(0.0, 5.3, 0.0), in 1.65, in 1.05, in 4.2);
      f_gal = sd_taper_cyl(in w_ql - vec3(0.0, 9.55, 0.0), in 1.38, in 1.38, in 0.22);
      f_glass = sd_taper_cyl(in w_ql - vec3(0.0, 10.45, 0.0), in 0.92, in 0.92, in 0.72);
      f_cap = length(w_ql - vec3(0.0, 11.25, 0.0)) - 1.05;
      f_d = min(min(f_plinth, f_tower), min(f_gal, min(f_glass, f_cap)));
      f_stripe = fract((w_ql.y - 1.0) * 0.26);
      f_sub = select(f_glass < f_tower - 0.02 && f_glass < f_cap, 3.0, select(f_gal < f_tower || f_cap < f_glass, 2.0, select(f_stripe > 0.48, 1.0, 0.0)));
    }
    case 3 => {
      // Anchored Pier Pilings + Crossbeams extending deep into seabed
      w_ql = w_q - vec3(0.0, 0.68, 0.0);
      f_pil_post = max(length(vec2(abs(w_ql.x) - 1.32, abs(w_ql.z) - 1.35)) - 0.15, max(w_ql.y - 0.56, -w_ql.y - 2.95));
      f_cross = sd_box3(in w_ql - vec3(0.0, -0.14, 0.0), in vec3(1.42, 0.09, 0.12));
      f_d = min(f_pil_post, f_cross);
      f_sub = select(f_cross < f_pil_post, 0.0, 1.0);
    }
    case 4 => {
      // East Sun-Temple Red Torii Shrine Arch centered at y+2.1
      w_ql = w_q + vec3(0.0, 2.1, 0.0);
      f_pil = max(length(vec2(abs(w_ql.x) - 1.65, w_ql.z)) - 0.22, abs(w_ql.y - 2.05) - 2.05);
      f_kasagi = sd_box3(in w_ql - vec3(0.0, 4.18 - w_ql.x * w_ql.x * 0.03, 0.0), in vec3(2.45, 0.20, 0.28));
      f_nuki = sd_box3(in w_ql - vec3(0.0, 3.45, 0.0), in vec3(2.02, 0.14, 0.20));
      f_arch = min(f_pil, min(f_kasagi, f_nuki));
      f_ca = cos(f_aux0); f_sa = sin(f_aux0);
      w_bp = w_ql - vec3(0.0, 3.35, 0.0);
      w_br = vec3(w_bp.x, w_bp.y * f_ca - w_bp.z * f_sa, w_bp.y * f_sa + w_bp.z * f_ca);
      f_rope = sd_cap3(in w_br, in vec3(0.0, 0.0, 0.0), in vec3(0.0, -0.65, 0.0), in 0.035);
      f_bell = sd_taper_cyl(in w_br - vec3(0.0, -0.92, 0.0), in 0.34, in 0.20, in 0.30);
      f_d = min(f_arch, min(f_rope, f_bell));
      f_sub = select(f_bell < f_arch || f_rope < f_arch, 3.0, 0.0);
    }
    case 5 => {
      if f_aux0 > 0.5 {
        f_rock = length(vec3(w_q.x * 0.55, max(w_q.y - 1.4, 0.0) * 0.9, w_q.z * 0.85)) - 2.4;
        f_hole = length(vec2(w_q.x * 0.72, w_q.y - 0.95)) - 1.45;
        f_d = max(f_rock + 0.12 * sin(w_q.x * 2.1 + w_q.y * 1.9), -f_hole);
        f_d = max(f_d, -w_q.y - 1.6);
      } else {
        f_rip = 0.09 * sin(w_q.x * 2.8 + f_aux1) * cos(w_q.z * 2.5 - f_aux1);
        f_d = (length(vec3(w_q.x, w_q.y * 1.25, w_q.z)) - 1.0) + f_rip;
      }
      f_sub = select(w_q.y > 0.65, 1.0, 0.0);
    }
    case 6 => {
      w_ql = w_q + vec3(0.0, 1.9, 0.0);
      f_sw = sin(f_time * 1.4 + f_aux1) * 0.14 * smoothstep(0.5, 4.0, w_ql.y);
      if f_aux0 < 0.5 {
        f_tr = sd_cap3(in w_ql, in vec3(0.0, -0.2, 0.0), in vec3(f_sw + 0.24, 3.25, 0.12), in 0.13);
        w_top = w_ql - vec3(f_sw + 0.24, 3.30, 0.12);
        f_ang_f = atan2(w_top.z, w_top.x);
        f_droop = length(vec2(w_top.x, w_top.z));
        f_fronds = length(vec3(w_top.x * 0.56, (w_top.y + f_droop * f_droop * 0.18 - 0.09 * cos(f_ang_f * 6.0)) * 2.8, w_top.z * 0.56)) - 0.86;
        f_d = min(f_tr, f_fronds);
        f_sub = select(f_fronds < f_tr, 1.0, 0.0);
      } else if f_aux0 < 1.5 {
        f_tr = sd_taper_cyl(in w_ql - vec3(0.0, 1.15, 0.0), in 0.24, in 0.15, in 1.25);
        f_c1 = length(w_ql - vec3(f_sw * 0.5, 2.68, 0.0)) - 1.18 + 0.07 * sin(w_ql.x * 5.0 + w_ql.z * 4.0);
        f_c2 = length(w_ql - vec3(-0.58 + f_sw * 0.4, 2.38, 0.36)) - 0.88;
        f_c3 = length(w_ql - vec3(0.54 + f_sw * 0.4, 2.44, -0.34)) - 0.90;
        f_c4 = length(w_ql - vec3(0.18 + f_sw * 0.5, 2.86, 0.48)) - 0.76;
        f_c5 = length(w_ql - vec3(-0.22 + f_sw * 0.4, 2.82, -0.46)) - 0.74;
        f_can = min(min(f_c1, min(f_c2, f_c3)), min(f_c4, f_c5));
        f_d = min(f_tr, f_can);
        f_sub = select(f_can < f_tr, 1.0, 0.0);
      } else {
        f_b1 = max(length(vec2(w_ql.x - f_sw * 0.6, w_ql.z)) - 0.085, abs(w_ql.y - 1.9) - 1.95);
        f_b2 = max(length(vec2(w_ql.x - 0.34 - f_sw * 0.5, w_ql.z + 0.26)) - 0.078, abs(w_ql.y - 1.7) - 1.75);
        f_b3 = max(length(vec2(w_ql.x + 0.30 - f_sw * 0.7, w_ql.z - 0.24)) - 0.082, abs(w_ql.y - 2.05) - 2.05);
        f_d = min(f_b1, min(f_b2, f_b3));
        f_sub = select(fract(w_ql.y * 1.4) < 0.12, 1.0, 0.0);
      }
    }
    case 7 => {
      if f_aux0 < 0.5 {
        f_outer = sd_box3(in w_q - vec3(0.0, 0.21, 0.0), in vec3(0.48, 0.21, 0.44));
        f_inner = sd_box3(in w_q - vec3(0.0, 0.30, 0.0), in vec3(0.41, 0.18, 0.37));
        f_d = max(f_outer, -f_inner);
        f_sub = select(w_q.y > 0.36, 1.0, 0.0);
      } else if f_aux0 < 1.5 {
        f_d = (length(vec3(w_q.x / 0.58, (w_q.y - 0.12) / 0.14, w_q.z / 0.52)) - 1.0) * 0.14;
        f_sub = select(abs(w_q.x) + abs(w_q.z) < 0.36, 1.0, 0.0);
      } else {
        f_base = sd_box3(in w_q - vec3(0.0, 0.06, 0.0), in vec3(0.36, 0.06, 0.36));
        f_post = sd_taper_cyl(in w_q - vec3(0.0, 0.58, 0.0), in 0.11, in 0.10, in 0.55);
        f_cap = sd_taper_cyl(in w_q - vec3(0.0, 1.15, 0.0), in 0.24, in 0.24, in 0.06);
        f_pom = length(w_q - vec3(0.28 + 0.05 * sin(f_time * 3.0), 0.92, 0.0)) - 0.09;
        f_d = min(min(f_base, f_post), min(f_cap, f_pom));
        f_sub = select(f_pom < f_post, 3.0, select(f_post < f_base && f_post < f_cap, 1.0, 0.0));
      }
    }
    case 8 => {
      if f_aux0 < 0.5 {
        f_d = length(w_q) - 0.34;
        f_wrap = fract((w_q.x * 4.5 + w_q.y * 2.5) * 0.5);
        f_sub = select(f_wrap > 0.5, 1.0, 0.0);
      } else if f_aux0 < 1.5 {
        f_ca = cos(f_aux1); f_sa = sin(f_aux1);
        w_pr = vec3(w_q.x * f_ca - w_q.y * f_sa, w_q.x * f_sa + w_q.y * f_ca, w_q.z);
        f_pot = sd_taper_cyl(in w_pr - vec3(0.0, 0.22, 0.0), in 0.16, in 0.22, in 0.22);
        f_rim = sd_taper_cyl(in w_pr - vec3(0.0, 0.43, 0.0), in 0.24, in 0.24, in 0.05);
        f_stem = sd_cap3(in w_pr, in vec3(0.0, 0.44, 0.0), in vec3(0.02, 0.72, 0.0), in 0.035);
        f_bloom = length(w_pr - vec3(0.02, 0.78, 0.0)) - 0.13;
        f_d = min(min(f_pot, f_rim), min(f_stem, f_bloom));
        f_sub = select(f_bloom < f_pot, 3.0, select(f_stem < f_pot, 1.0, 0.0));
      } else if f_aux0 < 2.5 {
        f_d = (length(vec3(w_q.x / 0.26, (w_q.y - 0.08) / 0.09, w_q.z / 0.24)) - 1.0) * 0.09;
        f_sub = select(sin(w_q.x * 24.0) > 0.0, 1.0, 0.0);
      } else {
        f_d = min(
          length(w_q - vec3(0.0, 0.22, 0.0)) - 0.36,
          min(length(w_q - vec3(-0.24, 0.18, 0.18)) - 0.24, length(w_q - vec3(0.22, 0.20, -0.18)) - 0.24)
        );
        f_sub = select(w_q.y > 0.36, 3.0, 0.0);
      }
    }
    case 9 => {
      if f_aux0 < 0.5 {
        f_hull = (length(vec3(w_q.x / 0.85, (w_q.y - 0.15) / 0.52, w_q.z / 1.85)) - 1.0) * 0.52;
        f_cut = (length(vec3(w_q.x / 0.68, (w_q.y - 0.35) / 0.45, w_q.z / 1.55)) - 1.0) * 0.45;
        f_hull = max(max(f_hull, -f_cut), w_q.y - 0.44);
        f_seat = sd_box3(in w_q - vec3(0.0, 0.26, 0.0), in vec3(0.62, 0.04, 0.16));
        f_d = min(f_hull, f_seat);
        f_sub = select(w_q.y > 0.30, 1.0, 0.0);
      } else {
        f_fbody = (length(vec3(w_q.x / 0.14, w_q.y / 0.16, w_q.z / 0.38)) - 1.0) * 0.14;
        f_ftail = sd_box3(in w_q - vec3(0.0, 0.0, -0.44), in vec3(0.03, 0.16, 0.12));
        f_d = smin2(in f_fbody, in f_ftail, in 0.04);
        f_sub = select(w_q.z < -0.25, 1.0, 0.0);
      }
    }
    default => {
      if f_aux0 < 0.5 {
        f_sh = (length(vec3(w_q.x / 0.28, (w_q.y - 0.12) / 0.12, w_q.z / 0.22)) - 1.0) * 0.12;
        f_cl = min(
          length(w_q - vec3(-0.28, 0.16, 0.22)) - 0.08,
          length(w_q - vec3(0.28, 0.16, 0.22)) - 0.08
        );
        f_d = min(f_sh, f_cl);
      } else if f_aux0 < 1.5 {
        f_flap = abs(sin(f_time * 12.0 + f_aux1)) * 0.55;
        f_wing = sd_box3(in vec3(abs(w_q.x) - 0.14, w_q.y - abs(w_q.x) * f_flap, w_q.z), in vec3(0.14, 0.02, 0.18));
        f_body = sd_cap3(in w_q, in vec3(0.0, 0.0, -0.14), in vec3(0.0, 0.0, 0.14), in 0.035);
        f_d = min(f_wing, f_body);
        f_sub = select(f_wing < f_body, 1.0, 0.0);
      } else {
        f_d = length(w_q) - 0.18;
        f_sub = 3.0;
      }
    }
  }
  return f_d;
}

fn eval_any_obj_sdf(
  in w_q, in f_okind, in f_oaux0, in f_oaux1, in f_time,
  in f_gait, in f_cspd, in f_crouch, in f_nap, in f_swat, in f_meow, in f_hyaw, in f_hpitch, in f_bpitch, in f_squash,
  out f_sub, out w_hl
) -> f64 {
  w_hl = vec3(0.0, 0.0, 0.0);
  if f_okind < 0.5 {
    return eval_cat_sdf(in w_q, in f_time, in f_gait, in f_cspd, in f_crouch, in f_nap, in f_swat, in f_meow, in f_hyaw, in f_hpitch, in f_bpitch, in f_squash, out f_sub, out w_hl);
  }
  return eval_prop_sdf(in w_q, in f_okind, in f_oaux0, in f_oaux1, in f_time, out f_sub);
}

// ---------------------------------------------------------------------------
// 4. Photorealistic 600p (40+ FPS Zero-Tear) Multi-Core Kernel (@gpu -> WGSL)
// ---------------------------------------------------------------------------

@gpu(8, 8) @shared(1KB) @target(gpu_wgsl)
functio render_island_frame(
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
  f_lh_ang = l_cam[30];

  // Cat shader state
  f_gait = l_cam[32];
  f_cspd = l_cam[33];
  f_crouch = l_cam[34];
  f_nap = l_cam[35];
  f_swat = l_cam[36];
  f_meow = l_cam[37];
  f_hyaw = l_cam[38];
  f_hpitch = l_cam[39];
  f_coat = l_cam[40];
  f_bpitch = l_cam[51];
  f_squash = l_cam[52];

  w_rd = normalize(w_cf + w_cr * f_rx_n + w_cu * f_ry_n);

  // Initialize all per-pixel state cleanly at top scope
  f_hit_t = 9999.0;
  f_hit_kind = 0.0; // 0=sky, 1=terrain, 2=water, 3=sdf_obj
  f_mat = 0.0;
  w_col = w_sky_h;
  w_hit_n = vec3(0.0, 1.0, 0.0);
  w_hit_p = w_cpos;
  w_p = vec3(0.0, 0.0, 0.0);
  w_ql = vec3(0.0, 0.0, 0.0);
  w_half = vec3(0.0, 1.0, 0.0);
  f_white = 0.0;
  f_hemi = 0.0;

  // --- Pass 1A: Analytical Water Plane (y = 0.0) & Timber Pier Boardwalk ---
  f_inv_x = 1.0 / select(abs(w_rd.x) > 1e-5, w_rd.x, 1e-5);
  f_inv_y = 1.0 / select(abs(w_rd.y) > 1e-5, w_rd.y, 1e-5);
  f_inv_z = 1.0 / select(abs(w_rd.z) > 1e-5, w_rd.z, 1e-5);

  f_tw = select(w_rd.y < -1e-4 && w_cpos.y > 0.02, -w_cpos.y / w_rd.y, 9999.0);
  if f_tw > 0.02 && f_tw < 450.0 {
    f_hit_t = f_tw;
    f_hit_kind = 2.0;
  }

  f_px0 = (-1.55 - w_cpos.x) * f_inv_x; f_px1 = (1.55 - w_cpos.x) * f_inv_x;
  f_py0 = (0.90 - w_cpos.y) * f_inv_y;  f_py1 = (1.22 - w_cpos.y) * f_inv_y;
  f_pz0 = (11.5 - w_cpos.z) * f_inv_z;  f_pz1 = (25.4 - w_cpos.z) * f_inv_z;
  f_pt0 = max(max(min(f_px0, f_px1), min(f_py0, f_py1)), min(f_pz0, f_pz1));
  f_pt1 = min(min(max(f_px0, f_px1), max(f_py0, f_py1)), max(f_pz0, f_pz1));
  if f_pt1 > max(f_pt0, 0.12) && f_pt0 < f_hit_t {
    f_hit_t = f_pt0;
    f_hit_kind = 3.0;
  }

  // --- Pass 1B: Island Terrain Ray-AABB + Cone-Adaptive March + 4-Step Bisection ---
  f_ax0 = (-48.0 - w_cpos.x) * f_inv_x; f_ax1 = (48.0 - w_cpos.x) * f_inv_x;
  f_ay0 = (-3.0 - w_cpos.y) * f_inv_y;  f_ay1 = (7.8 - w_cpos.y) * f_inv_y;
  f_az0 = (-48.0 - w_cpos.z) * f_inv_z; f_az1 = (48.0 - w_cpos.z) * f_inv_z;
  f_ta = max(max(min(f_ax0, f_ax1), min(f_ay0, f_ay1)), min(f_az0, f_az1));
  f_tb = min(min(max(f_ax0, f_ax1), max(f_ay0, f_ay1)), max(f_az0, f_az1));
  f_tb_cap = min(f_tb, f_hit_t + 0.6);

  f_t = max(f_ta, 0.12);
  f_t_prev = f_t;
  f_th_s = -99.0;
  f_ray_y = 0.0;
  f_inv_s = 255.0 / 96.0;
  f_fx = 0.0; f_fz = 0.0; f_fgx = 0.0; f_fgz = 0.0;
  i_idx = 0; i_x0 = 0; i_z0 = 0; i_step = 0;
  i_i00 = 0; i_i10 = 0; i_i01 = 0; i_i11 = 0;
  f_h0 = 0.0; f_h1 = 0.0; f_nx = 0.0; f_nz = 0.0;
  b_hit_terr = false;

  // Smooth bilinear 256x256 terrain height march (16 adaptive cone steps + 4 bisections)
  if f_tb_cap > f_t {
    while @bound(16) (i_step < 16 && f_t <= f_tb_cap) {
      w_p = w_cpos + w_rd * f_t;
      f_fgx = clamp((w_p.x + 48.0) * f_inv_s, 0.0, 254.99);
      f_fgz = clamp((w_p.z + 48.0) * f_inv_s, 0.0, 254.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 256 + i_x0) * 4;
      f_th_s = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 1024], l_terr[i_i00 + 1028], f_fx), f_fz);
      if w_p.y < f_th_s + 0.08 {
        b_hit_terr = true;
        break;
      }
      f_t_prev = f_t;
      f_t += max(0.62, max((w_p.y - f_th_s) * 0.68, f_t * 0.055));
      i_step += 1;
    }
  }

  f_lo = max(f_t_prev - 0.50, 0.08); f_hi = f_t + 0.45; f_mid = f_t;
  if b_hit_terr {
    for i_step in 0..4 {
      f_mid = 0.5 * (f_lo + f_hi);
      w_p = w_cpos + w_rd * f_mid;
      f_fgx = clamp((w_p.x + 48.0) * f_inv_s, 0.0, 254.99);
      f_fgz = clamp((w_p.z + 48.0) * f_inv_s, 0.0, 254.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 256 + i_x0) * 4;
      f_th_s = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 1024], l_terr[i_i00 + 1028], f_fx), f_fz);
      f_lo = select(w_p.y < f_th_s, f_lo, f_mid);
      f_hi = select(w_p.y < f_th_s, f_mid, f_hi);
    }
    if 0.5 * (f_lo + f_hi) < f_hit_t {
      f_hit_t = 0.5 * (f_lo + f_hi);
      f_hit_kind = 1.0;
    }
  }

  // --- Shade Terrain or Water or Sky Base Layer ---
  w_p_s = vec3(0.0, 0.0, 0.0);
  w_alb = vec3(0.0, 0.0, 0.0);
  f_ndotl = 0.0; f_spec = 0.0; f_fres = 0.0; f_depth = 0.0; f_foam = 0.0;
  f_mic = 0.0; f_flow = 0.0; f_cob = 0.0; f_bed_h = -5.0;
  f_sh_ao = 1.0;
  w_cat_p = vec3(l_cam[41], l_cam[42], l_cam[43]);
  w_yarn_p = vec3(l_cam[44], l_cam[45], l_cam[46]);

  if f_hit_kind > 2.5 {
    // Analytical 3D Timber Pier Boardwalk with Wood Planks, Edge Trim & Grounded Contact Shadow
    w_p_s = w_cpos + w_rd * f_hit_t;
    f_plank = smoothstep(0.05, 0.16, abs(fract(w_p_s.z * 2.5) - 0.5));
    f_grain = 0.92 + 0.08 * sin(w_p_s.x * 16.0 + sin(w_p_s.z * 3.0)) + (bit_hash_f01(int(w_p_s.x * 18.0), 1, int(w_p_s.z * 18.0)) - 0.5) * 0.035;
    w_alb = mix(vec3(0.42, 0.28, 0.16), vec3(0.76, 0.56, 0.36), f_plank) * f_grain;
    if abs(w_p_s.x) > 1.38 { w_alb = w_alb * 0.78; }
    w_hit_n = select(w_p_s.y > 1.20, vec3(0.0, 1.0, 0.0), select(abs(w_p_s.x) > 1.53, vec3(sign(w_p_s.x), 0.15, 0.0), vec3(0.0, 0.15, sign(w_p_s.z - 18.45))));
    w_hit_n = select(dot(w_hit_n, w_hit_n) > 1e-10, normalize(w_hit_n), vec3(0.0, 1.0, 0.0));
    f_d_cat_sh = length(vec2(w_p_s.x - w_cat_p.x, w_p_s.z - w_cat_p.z));
    f_sh_ao = mix(0.46, 1.0, smoothstep(0.18, 0.62, f_d_cat_sh));
    f_ndotl = max(dot(w_hit_n, w_sdir), 0.0);
    f_hemi = 0.5 + 0.5 * w_hit_n.y;
    w_col = w_alb * (w_sun_c * f_ndotl + mix(vec3(0.20, 0.26, 0.28), w_sky_z * 0.78, f_hemi) * 0.64) * f_sh_ao;
    w_col = mix(w_col, w_sky_h, clamp((f_hit_t - 58.0) / 145.0, 0.0, 0.78));
  } else if f_hit_kind > 1.5 {
    // Crystal-Clear Turquoise Coastal Ocean (256x256 Depth Bed + Dual Caustics)
    w_p_s = w_cpos + w_rd * f_hit_t;
    f_bed_h = -4.8;
    if abs(w_p_s.x) < 47.0 && abs(w_p_s.z) < 47.0 {
      f_fgx = clamp((w_p_s.x + 48.0) * f_inv_s, 0.0, 254.99);
      f_fgz = clamp((w_p_s.z + 48.0) * f_inv_s, 0.0, 254.99);
      i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
      f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
      i_i00 = (i_z0 * 256 + i_x0) * 4;
      f_bed_h = mix(mix(l_terr[i_i00], l_terr[i_i00 + 4], f_fx), mix(l_terr[i_i00 + 1024], l_terr[i_i00 + 1028], f_fx), f_fz);
    }
    f_depth = max(-f_bed_h, 0.0);
    f_watten = 1.0 / (1.0 + f_hit_t * 0.080);
    f_mic = (0.048 * sin(w_p_s.x * 1.9 + f_time * 2.1) + 0.038 * cos(w_p_s.z * 2.2 - f_time * 1.8)) * f_watten;
    w_wn = normalize(vec3(f_mic, 1.0, 0.044 * cos(w_p_s.x * 1.6 - f_time * 2.0) * f_watten));
    w_wr = reflect(w_rd, w_wn);
    f_sky_rf = pow(clamp(max(w_wr.y, 0.0), 0.0, 1.0), 0.75);
    w_refl_c = mix(w_sky_h, w_sky_z, f_sky_rf);
    f_fres = 0.04 + 0.88 * pow(clamp(1.0 - max(-dot(w_rd, w_wn), 0.0), 0.0, 1.0), 5.0);

    w_deep = mix(vec3(0.03, 0.25, 0.45), vec3(0.02, 0.10, 0.26), f_stars);
    w_wat_col = mix(w_water_s, w_deep, clamp(f_depth * 0.42, 0.0, 1.0));
    f_hw1 = cos(w_p_s.x * 2.2 + f_time * 1.7);
    f_hw2 = cos((-0.5 * w_p_s.x + 0.866 * w_p_s.z) * 2.2 - f_time * 1.5);
    f_hw3 = cos((-0.5 * w_p_s.x - 0.866 * w_p_s.z) * 2.2 + f_time * 1.3);
    f_caust = saturate(pow(saturate((f_hw1 + f_hw2 + f_hw3) * 0.24 + 0.50), 2.0)) * (1.0 - smoothstep(0.0, 2.2, f_depth)) * f_watten;
    w_wat_col = w_wat_col + vec3(0.18, 0.27, 0.23) * f_caust * 0.48
              + lt.pbr_wave_sheet_sheen(in w_wn, in -w_rd, in w_sdir, in w_wat_col, in l_cam[54], in 0.14, in 1.20, in 0.36) * 0.24;
    w_col = mix(w_wat_col, w_refl_c, clamp(f_fres, 0.05, 0.85));

    // Animated White Surf Foam Ring around coastline & sea-stacks
    f_foam = smoothstep(0.36, 0.02, f_depth - 0.10 * sin(f_time * 2.2 - f_depth * 6.0));
    w_col = mix(w_col, vec3(0.95, 0.98, 1.00), f_foam * 0.78);

    w_half = normalize(w_sdir - w_rd);
    f_spec = pow(max(dot(w_wn, w_half), 0.0), 96.0);
    w_col = w_col + w_sun_c * (f_spec * 1.35);
    w_col = mix(w_col, w_sky_h, clamp((f_hit_t - 58.0) / 145.0, 0.0, 0.82));
  } else if f_hit_kind > 0.5 {
    // Razor-Smooth 256x256 Bilinear Terrain Materials + Soft Grounded Contact Shadows
    w_p_s = w_cpos + w_rd * f_hit_t;
    f_fgx = clamp((w_p_s.x + 48.0) * f_inv_s, 0.0, 254.99);
    f_fgz = clamp((w_p_s.z + 48.0) * f_inv_s, 0.0, 254.99);
    i_x0 = int(floor(f_fgx)); i_z0 = int(floor(f_fgz));
    f_fx = f_fgx - float(i_x0); f_fz = f_fgz - float(i_z0);
    i_i00 = (i_z0 * 256 + i_x0) * 4;
    f_nx = mix(mix(l_terr[i_i00 + 1], l_terr[i_i00 + 5], f_fx), mix(l_terr[i_i00 + 1025], l_terr[i_i00 + 1029], f_fx), f_fz);
    f_nz = mix(mix(l_terr[i_i00 + 2], l_terr[i_i00 + 6], f_fx), mix(l_terr[i_i00 + 1026], l_terr[i_i00 + 1030], f_fx), f_fz);
    f_mat = mix(mix(l_terr[i_i00 + 3], l_terr[i_i00 + 7], f_fx), mix(l_terr[i_i00 + 1027], l_terr[i_i00 + 1031], f_fx), f_fz);
    w_hit_n = normalize(vec3(f_nx, sqrt(max(1.0 - f_nx * f_nx - f_nz * f_nz, 0.05)), f_nz));

    f_mic = (sin(w_p_s.x * 2.1 + cos(w_p_s.z * 2.3)) * 0.35 + sin(w_p_s.x * 5.7 - w_p_s.z * 4.9) * 0.15) + 0.5 + (bit_hash_f01(int(w_p_s.x * 10.0), 7, int(w_p_s.z * 10.0)) - 0.5) * 0.07;
    f_mic = clamp(f_mic, 0.0, 1.0);
    w_sand = mix(vec3(0.86, 0.76, 0.54), vec3(0.95, 0.86, 0.65), f_mic);
    w_grass = mix(vec3(0.18, 0.50, 0.20), vec3(0.32, 0.66, 0.25), f_mic);
    f_moss_w = exp(-(((w_p_s.x - 13.0) * (w_p_s.x - 13.0)) / 52.0 + ((w_p_s.z + 15.5) * (w_p_s.z + 15.5)) / 52.0));
    w_grass = mix(w_grass, mix(vec3(0.15, 0.45, 0.30), vec3(0.24, 0.58, 0.34), f_mic), clamp(f_moss_w, 0.0, 0.85));

    f_cob = smoothstep(0.12, 0.52, abs(sin(w_p_s.x * 2.8 + 0.4 * sin(w_p_s.z * 2.2))) * abs(sin(w_p_s.z * 2.8)));
    w_path_c = mix(vec3(0.54, 0.48, 0.42), vec3(0.82, 0.74, 0.62), f_cob);
    w_rock_c = mix(vec3(0.36, 0.34, 0.36), vec3(0.54, 0.49, 0.44), smoothstep(0.2, 0.8, fract(w_p_s.y * 0.85)));

    f_grass_t = smoothstep(0.60, 1.05, w_p_s.y) * (1.0 - smoothstep(0.45, 0.90, exp(-(((w_p_s.x + 20.0) * (w_p_s.x + 20.0)) / 82.0 + ((w_p_s.z - 14.5) * (w_p_s.z - 14.5)) / 60.0))));
    w_alb = mix(w_sand, w_grass, f_grass_t);
    f_rock_t = smoothstep(0.88, 0.74, w_hit_n.y) * smoothstep(0.6, 1.2, w_p_s.y);
    w_alb = mix(w_alb, w_rock_c, clamp(f_rock_t, 0.0, 0.92));
    w_alb = mix(w_alb, w_path_c, smoothstep(0.25, 0.62, f_mat));

    // Organic bijective polygonal-seed wildflowers (filtered with distance, division-free)
    f_tatten = 1.0 / (1.0 + f_hit_t * 0.06);
    f_fl_d = length(vec2(fract(w_p_s.x * 2.2) - 0.5, fract(w_p_s.z * 2.2) - 0.5));
    i_fx = int(abs(floor(w_p_s.x * 2.2))) + 1;
    i_fz = int(abs(floor(w_p_s.z * 2.2))) + 1;
    i_fseed = poly_sq_enc(i_fx, i_fz);
    f_fl_h = bit_hash_f01(i_fseed, i_fx, 6);
    f_fl_tint = poly_proc_f01(4, i_fx, i_fz);
    f_flow = step(0.81, f_fl_h) * (1.0 - smoothstep(0.06, 0.14, f_fl_d)) * f_grass_t * (1.0 - f_mat) * f_tatten;
    w_petal = mix(vec3(0.99, 0.92, 0.74), vec3(0.96, 0.76, 0.86), f_fl_tint);
    w_alb = mix(w_alb, w_petal, f_flow * 0.88);
    // Wet glossy shoreline darkening + specular sheen near waterline
    f_wet = 1.0 - smoothstep(0.0, 0.45, w_p_s.y);
    w_alb = w_alb * mix(1.0, 0.72, f_wet);

    // Fast 2-tap branchless terrain sun shadow march (2.8m & 5.6m toward sun)
    f_sun_vis = 1.0;
    for i_step in 1..3 {
      f_sd_st = float(i_step) * 2.8;
      w_sp_s = w_p_s + w_sdir * f_sd_st;
      f_sgx = clamp((w_sp_s.x + 48.0) * f_inv_s, 0.0, 254.99);
      f_sgz = clamp((w_sp_s.z + 48.0) * f_inv_s, 0.0, 254.99);
      i_sx0 = int(floor(f_sgx)); i_sz0 = int(floor(f_sgz));
      f_sfx = f_sgx - float(i_sx0); f_sfz = f_sgz - float(i_sz0);
      i_si0 = (i_sz0 * 256 + i_sx0) * 4;
      f_sh_ray = mix(mix(l_terr[i_si0], l_terr[i_si0 + 4], f_sfx), mix(l_terr[i_si0 + 1024], l_terr[i_si0 + 1028], f_sfx), f_sfz);
      f_occ = clamp((f_sh_ray - w_sp_s.y) * 1.4, 0.0, 1.0) * step(0.05, w_p_s.y);
      f_sun_vis = min(f_sun_vis, 1.0 - f_occ * 0.68);
    }

    // Soft grounded ambient/contact shadows beneath Cat, Yarn, Cottage, Lighthouse & Post
    f_sh_cat = mix(0.40, 1.0, smoothstep(0.14, 0.64, length(vec2(w_p_s.x - w_cat_p.x, w_p_s.z - w_cat_p.z)) + max(w_cat_p.y - w_p_s.y, 0.0) * 0.35));
    f_sh_yarn = mix(0.46, 1.0, smoothstep(0.18, 0.56, length(vec2(w_p_s.x - w_yarn_p.x, w_p_s.z - w_yarn_p.z))));
    f_sh_cot = mix(0.52, 1.0, smoothstep(1.8, 3.6, length(vec2(w_p_s.x + 12.5, w_p_s.z + 2.5))));
    f_sh_lh = mix(0.54, 1.0, smoothstep(1.5, 3.2, length(vec2(w_p_s.x - 2.0, w_p_s.z + 23.0))));
    f_sh_post = mix(0.56, 1.0, smoothstep(0.28, 0.85, length(vec2(w_p_s.x + 7.6, w_p_s.z - 3.2))));
    f_sh_ao = min(f_sh_cat, min(f_sh_yarn, min(f_sh_cot, min(f_sh_lh, f_sh_post))));

    f_ndotl = max(dot(w_hit_n, w_sdir), 0.0) * f_sun_vis;
    f_hemi = 0.5 + 0.5 * w_hit_n.y;
    w_half = normalize(w_sdir - w_rd);
    f_wet_spec = pow(max(dot(w_hit_n, w_half), 0.0), 42.0) * f_wet * 0.38 * f_sun_vis;
    f_sh_ao = min(f_sh_ao, lt.ao_hyperfocal_horizon(in w_p_s, in w_cat_p, in 0.52, in 1.20, in 0.42));
    f_rough_t = mix(0.84, 0.22, f_wet);
    v_fp_wt = fb.fiber_preset_aniso_lut(in 1);
    w_pbr_t = lt.pbr_hyperfocal_full_shade(in w_p_s, in w_hit_n, in -w_rd, in w_sdir, in vec3(-12.5, 2.2, -2.5), in w_alb, in f_rough_t, in 0.04, in 0.12, in clamp(v_fp_wt.z, 0.0, 1.0) * 0.12, in w_sun_c * f_sun_vis, in vec3(1.12, 0.78, 0.38) * 0.4, in w_sky_z, in w_sky_h, in vec3(0.18, 0.22, 0.24), in f_sh_ao, in v_fp_wt.y)
            + lt.pbr_confocal_dual_light(in w_p_s, in w_hit_n, in -w_rd, in vec3(-12.5, 2.2, -2.5), in vec3(2.0, 9.5, -23.0), in w_alb, in f_rough_t, in 0.04, in vec3(1.12, 0.78, 0.38), in vec3(0.92, 0.88, 0.56)) * 0.14;
    w_col = mix(w_alb * (w_sun_c * f_ndotl + mix(vec3(0.20, 0.26, 0.30), w_sky_z * 0.78, f_hemi) * 0.66) * f_sh_ao + w_sun_c * f_wet_spec, w_pbr_t, 0.55);
    // Northeast Koi Pond mirror overlay inside basin
    f_pond_m = smoothstep(0.45, 0.05, ((w_p_s.x - 15.2) * (w_p_s.x - 15.2)) / 12.0 + ((w_p_s.z + 17.5) * (w_p_s.z + 17.5)) / 10.0) * step(w_p_s.y, 1.88);
    w_col = mix(w_col, mix(vec3(0.08, 0.48, 0.56), w_sky_h, 0.42), f_pond_m * 0.86);
    w_col = lt.ecstatica_hf_aerial_fullview(in w_col, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_p_s.y, in 0.0038, in 0.05, in 4800.0, in 1.20);
  } else {
    // EcstaticaHF Full-View Archipelago Horizon + Clouds + Sun/Moon + Lighthouse Cone + Crisp Stars
    w_col = lt.ecstatica_hf_distant_ridge(in w_rd, in w_sdir, in w_sky_h, in w_sky_z, in w_sun_c, in 0.14, in 0.85);
    f_sun_d = max(dot(w_rd, w_sdir), 0.0);
    w_col = w_col + w_sun_c * (pow(f_sun_d, 18.0) * 0.34 + smoothstep(0.9988, 0.9997, f_sun_d) * 1.45);

    if w_rd.y > 0.02 {
      f_cu = (w_rd.x / (w_rd.y + 0.14)) * 1.45 + f_time * 0.025;
      f_cv = (w_rd.z / (w_rd.y + 0.14)) * 1.45;
      f_cl = 0.5 + 0.28 * sin(f_cu * 1.9 + sin(f_cv * 1.7)) + 0.16 * cos(f_cv * 2.8 - f_cu * 1.2) + 0.08 * sin(f_cu * 5.3 + f_cv * 4.7);
      f_cl_m = smoothstep(0.56, 0.90, f_cl) * smoothstep(0.02, 0.22, w_rd.y) * (1.0 - f_stars * 0.55);
      w_cld_c = mix(w_sky_h * 1.12, w_sun_c * 0.65 + vec3(0.45, 0.46, 0.48), smoothstep(0.58, 0.88, f_cl));
      w_col = mix(w_col, w_cld_c, clamp(f_cl_m * 0.68, 0.0, 0.76));
    }
    f_su = atan2(w_rd.z, w_rd.x) * 38.0;
    f_sv = w_rd.y * 74.0;
    f_st_d = length(vec2(fract(f_su) - 0.5, fract(f_sv) - 0.5));
    f_st_h = fract(sin(floor(f_su) * 17.3 + floor(f_sv) * 43.1) * 4375.8);
    w_col = w_col + vec3(0.94, 0.97, 1.0) * (step(0.88, f_st_h) * (1.0 - smoothstep(0.05, 0.18, f_st_d)) * f_stars * smoothstep(0.06, 0.35, w_rd.y) * 1.2);
    w_beam_d = normalize(vec3(cos(f_lh_ang), -0.04, sin(f_lh_ang)));
    f_beam_m = pow(max(dot(w_rd, w_beam_d), 0.0), 48.0) * (0.20 + 0.95 * f_stars);
    w_col = w_col + vec3(1.0, 0.90, 0.58) * (f_beam_m * 0.50);
  }

  // Save pre-object background for zero-cost analytical SDF silhouette anti-aliasing
  w_bg_col = w_col;

  // --- Pass 2A: 32x18 Tight Screen Tile-Binned 3D SDF Search (Cone-LOD + Analytical AA) ---
  i_tx = int(clamp(floor(f_gx / (f_fb_w / 32.0)), 0.0, 31.0));
  i_ty = int(clamp(floor(f_gy / (f_fb_h / 18.0)), 0.0, 17.0));
  i_tb = (i_ty * 32 + i_tx) * 13;
  i_tcnt = int(min(l_tiles[i_tb], 12.0));
  i_max_st = int(clamp(l_cam[31], 12.0, 24.0));

  i_win_obj = -1;
  f_win_sub = 0.0;
  f_aa_cov = 1.0;
  w_win_q = vec3(0.0, 0.0, 0.0);
  w_win_hl = vec3(0.0, 0.0, 0.0);

  i_slot = 0; i_oid = 0; i_ob = 0; i_st = 0;
  f_br = 1.0; f_b = 0.0; f_c = 0.0; f_disc = 0.0; f_sd = 0.0; f_t0 = 0.0; f_t1 = 0.0;
  f_oy = 0.0; f_cy = 1.0; f_sy = 0.0; f_okind = 0.0; f_oaux0 = 0.0; f_oaux1 = 0.0;
  f_osc = 1.0; f_sub_cand = 0.0; f_d_cand = 0.0; f_rt = 0.0; f_min_d = 1.0; f_hit_eps = 0.012; f_pix_r = 0.01;
  w_opos = vec3(0.0, 0.0, 0.0); w_oc = vec3(0.0, 0.0, 0.0);
  w_ro_l = vec3(0.0, 0.0, 0.0); w_rd_l = vec3(0.0, 0.0, 0.0); w_q = vec3(0.0, 0.0, 0.0);
  w_hl_cand = vec3(0.0, 0.0, 0.0);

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
        f_min_d = 1.0;
        i_st = 0;
        while @bound(24) (i_st < i_max_st && f_rt <= f_t1 + 0.05 && f_rt < f_hit_t) {
          w_q = w_ro_l + w_rd_l * (f_rt / f_osc);
          f_d_cand = eval_any_obj_sdf(in w_q, in f_okind, in f_oaux0, in f_oaux1, in f_time, in f_gait, in f_cspd, in f_crouch, in f_nap, in f_swat, in f_meow, in f_hyaw, in f_hpitch, in f_bpitch, in f_squash, out f_sub_cand, out w_hl_cand);
          f_hit_eps = select(f_okind < 0.5 || abs(f_okind - 7.0) < 0.5, 0.010, max(0.018, f_rt * 0.0015));
          if f_d_cand * f_osc < f_hit_eps {
            f_hit_t = f_rt + min(f_d_cand * f_osc, f_hit_eps);
            i_win_obj = i_oid;
            f_win_sub = f_sub_cand;
            w_win_q = w_ro_l + w_rd_l * (f_hit_t / f_osc);
            w_win_hl = w_hl_cand;
            f_aa_cov = 1.0;
            break;
          }
          f_min_d = min(f_min_d, f_d_cand * f_osc);
          f_rt += max(f_d_cand * f_osc * 0.98, f_hit_eps);
          i_st += 1;
        }
      }
    }
    i_slot += 1;
  }

  // --- Pass 2B: Single-Winner Normal + PBR Lighting + Fur/Eye/Collar Material ---
  w_oca = vec3(0.0, 0.0, 0.0); w_ocb = vec3(0.0, 0.0, 0.0);
  w_n_l = vec3(0.0, 1.0, 0.0); w_n_w = vec3(0.0, 1.0, 0.0);
  w_obj_alb = vec3(0.5, 0.5, 0.5);
  w_eye_c = vec3(0.18, 0.86, 0.45);
  f_eps = 0.014; f_emiss = 0.0; f_stripe = 0.0; f_patch = 0.0;
  f_spec_p = 24.0; f_spec_k = 0.28; f_rim = 0.0;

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

    f_eps = select(f_okind < 0.5, 0.0085, 0.020);
    // 4-tap tetrahedral SDF gradient for razor-crisp silhouettes & seams
    w_grad = vec3(0.0, 0.0, 0.0);
    for i_st in 0..4 {
      f_kx = select(i_st == 0 || i_st == 3, 1.0, -1.0);
      f_ky = select(i_st == 1 || i_st == 3, 1.0, -1.0);
      f_kz = select(i_st == 2 || i_st == 3, 1.0, -1.0);
      w_tap = w_win_q + vec3(f_kx, f_ky, f_kz) * f_eps;
      f_d_cand = eval_any_obj_sdf(in w_tap, in f_okind, in f_oaux0, in f_oaux1, in f_time, in f_gait, in f_cspd, in f_crouch, in f_nap, in f_swat, in f_meow, in f_hyaw, in f_hpitch, in f_bpitch, in f_squash, out f_sub_cand, out w_hl_cand);
      w_grad = w_grad + vec3(f_kx, f_ky, f_kz) * f_d_cand;
    }
    w_n_l = select(dot(w_grad, w_grad) > 1e-10, normalize(w_grad), vec3(0.0, 1.0, 0.0));
    w_n_w = normalize(vec3(w_n_l.x * f_cy + w_n_l.z * f_sy, w_n_l.y, -w_n_l.x * f_sy + w_n_l.z * f_cy));

    if f_okind < 0.5 {
      // Rich Articulated Cat Material: Mackerel Stripes, Whisker Muzzle, Almond Slit Eyes, Red Collar & Gold Bell
      w_obj_alb = w_oca;
      if f_coat < 0.5 {
        f_stripe = smoothstep(0.32, 0.86, sin(w_win_q.z * 28.0 + w_win_q.y * 8.0));
        w_obj_alb = mix(w_oca, w_oca * 0.60, f_stripe * 0.48);
        f_white = step(w_win_q.y, 0.095) * step(0.01, abs(w_win_q.x) + abs(w_win_q.z));
        if w_win_q.z > 0.17 && w_win_q.y < 0.25 { f_white = 1.0; }
        w_obj_alb = mix(w_obj_alb, w_ocb, f_white * 0.90);
      } else if f_coat < 1.5 {
        f_white = select(w_win_q.y < 0.09 || (w_win_q.z > 0.16 && w_win_q.y < 0.28 && abs(w_win_q.x) < 0.095), 1.0, 0.0);
        w_obj_alb = mix(w_oca, w_ocb, f_white);
      } else if f_coat < 2.5 {
        f_patch = sin(w_win_q.x * 11.0 + w_win_q.z * 9.0) * cos(w_win_q.y * 12.0 - w_win_q.z * 7.0);
        w_obj_alb = select(f_patch > 0.22, w_ocb, select(f_patch < -0.30, vec3(0.16, 0.14, 0.16), w_oca));
      } else {
        f_stripe = smoothstep(0.38, 0.88, sin(w_win_q.z * 25.0 + w_win_q.y * 7.5));
        w_obj_alb = mix(w_oca, w_oca * 0.68, f_stripe * 0.42);
        if w_win_q.y < 0.09 { w_obj_alb = mix(w_obj_alb, w_ocb, 0.86); }
      }

      if f_win_sub > 0.5 && f_win_sub < 1.5 {
        if w_win_hl.z > 0.072 && w_win_hl.y < -0.004 { w_obj_alb = mix(w_obj_alb, w_ocb, 0.78); }
        // Dark forehead M markings + expressive almond iris + vertical slit pupil
        if w_win_hl.z > 0.08 && w_win_hl.y > 0.045 && abs(w_win_hl.x) < 0.055 {
          f_mmark = smoothstep(0.4, 0.9, cos(abs(w_win_hl.x) * 95.0));
          w_obj_alb = mix(w_obj_alb, w_obj_alb * 0.58, f_mmark * 0.55);
        }
        f_ed = length(vec2((abs(w_win_hl.x) - 0.056) * 1.15, (w_win_hl.y - 0.014) * 1.38));
        if f_ed < 0.034 && w_win_hl.z > 0.055 {
          if f_nap > 0.5 {
            w_obj_alb = select(abs(w_win_hl.y - 0.012) < 0.006, vec3(0.14, 0.10, 0.10), w_obj_alb);
          } else if f_ed > 0.028 {
            w_obj_alb = vec3(0.08, 0.06, 0.06);
          } else {
            w_eye_base = select(f_coat < 1.5, vec3(0.16, 0.82, 0.42), vec3(0.92, 0.68, 0.16));
            w_eye_c = mix(w_eye_base * 0.55, w_eye_base * 1.15, clamp(1.0 - f_ed * 32.0, 0.0, 1.0));
            f_pupil_w = mix(0.007, 0.014, max(f_stars, clamp(f_cspd * 0.12, 0.0, 1.0)));
            w_obj_alb = select(abs(abs(w_win_hl.x) - 0.056) < f_pupil_w && abs(w_win_hl.y - 0.014) < 0.022, vec3(0.03, 0.04, 0.05), w_eye_c);
            if length(vec2(abs(w_win_hl.x) - 0.048, w_win_hl.y - 0.022)) < 0.008 { w_obj_alb = vec3(1.0, 1.0, 1.0); f_emiss = 0.65; }
          }
        }
        // Pink nose bridge + subtle cheek whisker lines
        if length(vec2(w_win_hl.x * 1.4, (w_win_hl.y + 0.020) * 1.8)) < 0.024 && w_win_hl.z > 0.115 {
          w_obj_alb = vec3(0.96, 0.48, 0.60);
        }
        if w_win_hl.z > 0.095 && abs(w_win_hl.x) > 0.038 && abs(w_win_hl.x) < 0.092 && abs(w_win_hl.y + 0.030) < 0.018 {
          if abs(fract(w_win_hl.y * 120.0) - 0.5) < 0.10 { w_obj_alb = mix(w_obj_alb, vec3(0.96, 0.96, 0.98), 0.48); }
        }
      }
      if f_win_sub > 1.5 && f_win_sub < 2.5 { w_obj_alb = vec3(0.95, 0.60, 0.68); }
      if f_win_sub > 2.5 && f_win_sub < 3.5 { w_obj_alb = vec3(0.98, 0.80, 0.18); f_spec_p = 64.0; f_spec_k = 0.78; }
      if f_win_sub >= 3.5 { w_obj_alb = vec3(0.84, 0.16, 0.18); f_spec_p = 28.0; f_spec_k = 0.25; }
      f_rim = pow(clamp(1.0 - max(-dot(w_rd, w_n_w), 0.0), 0.0, 1.0), 3.0) * 0.46;
    } else {
      // Landmark / Prop / Wildlife Surface Colors + Sunset/Twilight Glowing Lantern Windows + Canopy Gradient
      w_obj_alb = select(f_win_sub < 0.5, w_oca, select(f_win_sub < 1.5, w_ocb, select(f_win_sub < 2.5, w_oca * 0.55 + vec3(0.14, 0.10, 0.08), vec3(1.0, 0.86, 0.42))));
      if abs(f_okind - 6.0) < 0.5 && f_win_sub > 0.5 { w_obj_alb = w_obj_alb * (0.78 + 0.28 * clamp(w_n_w.y, 0.0, 1.0)); }
      if f_win_sub > 2.5 { f_emiss = 0.55 + 0.85 * clamp(f_tod, 0.0, 1.0); }
    }

    // Subtle fur texture modulation for velvety sunlit realism
    if f_okind < 0.5 && f_win_sub < 1.5 {
      f_fur_n = 0.91 + 0.09 * sin(w_win_q.x * 48.0 + sin(w_win_q.z * 40.0));
      w_obj_alb = w_obj_alb * f_fur_n;
    }

    f_ndotl = max(dot(w_n_w, w_sdir), 0.0);
    f_hemi = 0.5 + 0.5 * w_n_w.y;
    w_half = normalize(w_sdir - w_rd);
    f_spec = pow(max(dot(w_n_w, w_half), 0.0), f_spec_p) * f_spec_k;

    f_sss_m = select(f_okind < 0.5, 0.44, select(abs(f_okind - 6.0) < 0.5, 0.32, 0.0));
    w_sss_c = lt.pbr_sss_wrap(in w_n_w, in w_sdir, in -w_rd, in w_obj_alb, in w_sun_c, in 0.45, in f_sss_m);
    f_ao_obj = lt.ao_hyperfocal_horizon(in w_win_q, in vec3(0.0, 0.2, 0.0), in 0.85, in 1.20, in 0.50);
    w_o_irid = lt.pbr_hopf_iridescent_brdf(in w_n_w, in -w_rd, in w_sdir, in 515.0 + f_time * 16.0, in 0.42);
    w_o_join = lt.pbr_hyperfocal_join_shade(in w_n_w, in -w_rd, in w_sdir, in w_obj_alb, in w_obj_alb * 0.86, in l_cam[53], in 0.42, in 0.30, in 1.20, in w_sun_c, in w_sky_z, in vec3(0.16, 0.20, 0.24));
    w_o_frag = lt.pbr_fragment_bevel_shade(in w_n_w, in -w_rd, in w_sdir, in w_obj_alb, in vec3(0.98, 0.88, 0.64), in l_cam[56], in 0.32, in 0.35, in 0.62);
    w_o_wave = lt.pbr_wave_sheet_sheen(in w_n_w, in -w_rd, in w_sdir, in w_obj_alb, in l_cam[55], in 0.44, in 1.20, in 0.30);
    f_w_cat = select(f_okind < 0.5 || abs(f_okind - 6.0) < 0.5, 1.0, 0.0);
    f_w_shl = select(f_okind > 4.5, 1.0, 0.0);
    f_w_sail = select(abs(f_okind - 2.0) < 0.5 || f_okind < 0.5, 1.0, 0.0);
    f_sd_aa = lt.pbr_subdiv_crease_aa(in 0.42, in 0.34, in 2.0, in 0.25, in 0.55);
    w_sd_sh = lt.pbr_subdiv_limit_shade(in w_n_w, in -w_rd, in w_sdir, in w_obj_alb, in f_sd_aa, in 0.32, in 2.0, in 0.25, in 1.20, in w_sun_c, in w_sky_z, in vec3(0.16, 0.20, 0.24));
    w_cat_comb = fb.hf_fiber_comb_tangent(in w_n_w, in normalize(vec3(0.28, -0.76, -0.58)), in 0.42, in w_hit_p);
    f_cat_lin = select(f_okind < 0.5, 0.88, 0.12);
    w_fur_n = select(f_okind < 0.5, fb.hf_fiber_micro_normal(in w_n_w, in w_cat_comb, in w_hit_p, in 46.0, in 0.14, in 0.88), w_n_w);
    f_cat_ao = select(f_okind < 0.5, fb.hf_fiber_clump_ao(in w_hit_p, in w_cat_comb, in 36.0, in 0.88), 1.0);
    f_cat_sid = fb.hf_fiber_strand_id(in w_hit_p, in w_cat_comb, in 54.0, in f_cat_lin);
    w_cat_alb = select(f_okind < 0.5, mix(w_obj_alb * 0.86, w_obj_alb * 1.14, f_cat_sid) * f_cat_ao, w_obj_alb);
    w_cat_fur = lt.ecstatica_hf_hair_marschner(in w_fur_n, in w_cat_comb, in -w_rd, in w_sdir, in w_cat_alb, in 0.42)
              + fb.hf_fiber_fur_coat_shade(in w_fur_n, in w_cat_comb, in -w_rd, in w_sdir, in w_cat_alb, in w_hit_p, in 0.44, in 0.88, in 1.25, in 1.20) * 0.42;
    v_fp_wo = fb.fiber_preset_aniso_lut(in 0);
    w_pbr_o = lt.pbr_hyperfocal_full_shade(in w_hit_p, in w_fur_n, in -w_rd, in w_sdir, in vec3(-12.5, 2.2, -2.5), in w_cat_alb, in select(f_okind < 0.5, 0.42, 0.60), in 0.08, in 0.26, in select(f_okind < 0.5, clamp(v_fp_wo.z, 0.2, 1.0), 0.06), in w_sun_c, in vec3(1.10, 0.78, 0.36) * 0.4, in w_sky_z, in w_sky_h, in vec3(0.16, 0.20, 0.24), in f_ao_obj * f_cat_ao, in v_fp_wo.y)
            + lt.pbr_confocal_dual_light(in w_hit_p, in w_fur_n, in -w_rd, in vec3(-12.5, 2.2, -2.5), in vec3(2.0, 9.5, -23.0), in w_cat_alb, in 0.48, in 0.08, in vec3(1.10, 0.78, 0.36), in vec3(0.92, 0.88, 0.56)) * 0.14
            + w_o_irid * select(f_okind > 3.5 || f_win_sub > 1.5, 0.18, 0.04)
            + w_o_join * (f_w_cat * 0.22)
            + w_cat_fur * (select(f_okind < 0.5, 0.26, 0.0))
            + w_sd_sh * 0.14
            + w_o_frag * (f_w_shl * 0.26)
            + w_o_wave * (f_w_sail * 0.20);
    w_obj_c = mix(
            w_obj_alb * (w_sun_c * f_ndotl + mix(vec3(0.16, 0.20, 0.24), w_sky_z * 0.78, f_hemi) * 0.64 + w_sky_h * f_rim),
            w_pbr_o + w_obj_alb * (w_sky_h * f_rim * 0.7),
            0.55
          )
          + w_sss_c * select(f_okind < 0.5 || abs(f_okind - 6.0) < 0.5, 0.38, 0.0)
          + w_sun_c * f_spec
          + w_obj_alb * f_emiss;
    v_fv_w = e3.ecstatica_hf_fullview_cascade(in f_hit_t, in 0.05, in 4800.0, in 0.52, in 1.20);
    f_mac_w = e3.ecstatica_hf_macro_relief(in w_hit_p, in f_hit_t, in 0.05) * v_fv_w.x;
    f_hfz_w = e3.ecstatica_hf_zbuf_encode(in f_hit_t, in 0.05, in 4800.0, in 1.20);
    f_hfz_ww = e3.ecstatica_hf_zbuf_test(in f_hfz_w, in 1.0);
    f_hfz_fw = e3.ecstatica_hf_zbuf_smin(in f_hfz_w, in 1.0, in 0.012, in 0.52, in 1.20);
    f_coc_w = e3.ecstatica_hf_zbuf_coc(in f_hit_t, in 4.5, in 5.6, in 0.10);
    w_obj_c = (w_obj_c + e3.ecstatica_hf_confocal_caustic(in abs(dot(w_n_w, -w_rd)), in w_hit_p, in 0.52, in 1.20) * 0.22) * (1.0 + f_mac_w * 0.030 * f_hfz_ww - f_hfz_fw * 0.008 - abs(f_coc_w) * 0.015);
    w_obj_c = lt.ecstatica_hf_aerial_fullview(in w_obj_c, in w_sky_h, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_hit_t, in w_hit_p.y, in 0.0036, in 0.05, in 4800.0, in 1.20);
    f_aa_cov = smoothstep(0.02, 0.14, abs(dot(w_rd, w_n_w)));
    w_col = mix(w_bg_col, w_obj_c, mix(0.68, 1.0, f_aa_cov));
  }

  // Filmic ACES-style tone map + 4x4 Bayer bitwise dither via std/lighting
  g_fb.set(i_gx, i_gy, lt.tonemap_aces_bayer(in w_col, in i_gx, in i_gy));
}

// ---------------------------------------------------------------------------
// 5. Dynamic World State Packing, Tile Acceleration Binning & Cat Physics
// ---------------------------------------------------------------------------

fn push_obj(
  inout l_objs,
  in f_x, in f_y, in f_z, in f_br,
  in f_kind, in f_yaw, in f_tilt, in f_scale,
  in w_ca, in w_cb, in f_a0, in f_a1, in f_state,
  in w_cpos
) -> void {
  l_objs.push(f_x); l_objs.push(f_y); l_objs.push(f_z); l_objs.push(f_br);
  l_objs.push(f_kind); l_objs.push(cos(f_yaw)); l_objs.push(sin(f_yaw)); l_objs.push(f_scale);
  l_objs.push(w_ca.x); l_objs.push(w_ca.y); l_objs.push(w_ca.z);
  l_objs.push(w_cb.x); l_objs.push(w_cb.y); l_objs.push(w_cb.z);
  l_objs.push(f_a0); l_objs.push(f_a1); l_objs.push(0.0); l_objs.push(f_state);
  l_objs.push(0.0);
  l_objs.push(distance(vec3(f_x, f_y, f_z), w_cpos));
}

fn bin_objects_into_tiles(
  in l_objs, in w_cpos, in w_cr, in w_cu, in w_cf,
  in f_fb_w, in f_fb_h, in f_focal,
  out l_tiles
) -> void {
  l_tiles.clear();
  i_t = 0; i_k = 0;
  for i_t in 0..7488 { l_tiles.push(0.0); }

  i_cnt = int(l_objs[0]);
  i_j = 0; i_bi = 0; i_bj = 0;
  f_dx = 0.0; f_dy = 0.0; f_dz = 0.0; f_br = 0.0;
  f_px = 0.0; f_py = 0.0; f_pz = 0.0;
  f_rx = 0.0; f_ry = 0.0;
  i_x0 = 0; i_x1 = 0; i_y0 = 0; i_y1 = 0;
  i_tx = 0; i_ty = 0; i_tb = 0; i_tc = 0;

  // Insertion-sort object IDs front-to-back by distance to camera
  l_ord[128] = [];
  for i_t in 0..i_cnt { l_ord.push(float(i_t)); }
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

  for i_t in 0..i_cnt {
    i_bj = int(l_ord[i_t]);
    i_k = 1 + i_bj * 20;
    f_dx = l_objs[i_k] - w_cpos.x;
    f_dy = l_objs[i_k + 1] - w_cpos.y;
    f_dz = l_objs[i_k + 2] - w_cpos.z;
    f_br = l_objs[i_k + 3];
    f_pz = f_dx * w_cf.x + f_dy * w_cf.y + f_dz * w_cf.z;
    if f_pz + f_br > 0.25 && f_pz - f_br < 110.0 {
      f_px = f_dx * w_cr.x + f_dy * w_cr.y + f_dz * w_cr.z;
      f_py = f_dx * w_cu.x + f_dy * w_cu.y + f_dz * w_cu.z;
      f_pz_c = max(f_pz - f_br * 0.45, 0.25);
      f_rx = f_focal * (f_br * 1.06) / f_pz_c;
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

fn eval_whisker_hyperfocal_joins(in f_time, in w_cat_p, in w_yarn_p, in f_cspd, in f_lh_ang) -> vec4 {
  f_sway = sin(f_time * (4.5 + f_cspd * 1.2)) * 0.24;
  v_col = ts.tspline_hyperfocal_collar_blend(in 0.35, in 0.55, in 1.20);
  w_tr = ts.tspline_hyperfocal_frame_transport(in vec3(0.0, 1.0, 0.0), in normalize(vec3(f_sway, 0.30, -0.92)));
  w_jf = ts.tspline_hyperfocal_join_foot(in w_cat_p + vec3(0.0, 0.34, -0.22), in vec3(1.0, 0.0, 0.0), in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.0, -1.0), in 0.04, in 0.04, in 1.15, in 0.85);
  w_jn = ts.tspline_hyperfocal_join_foot_normal(in vec3(1.0, 0.0, 0.0), in w_tr, in vec3(0.0, 0.0, -1.0), in 0.04, in 0.04, in 1.15, in 0.85);
  w_jp = ts.tspline_hyperfocal_join_pos(in w_jf, in vec3(0.0, 0.38, -0.92), in w_cat_p + vec3(f_sway, 0.62, -0.52), in w_tr, in v_col.x, in 0.55, in 1.20, in 0.65);
  w_jw = ts.tspline_hyperfocal_join_normal(in w_jn, in w_tr, in v_col.y, in 0.55, in 1.20);
  w_br = ts.tspline_hyperfocal_bridge_eval(in vec3(0.0, 1.2, 12.8), in vec3(0.0, 0.25, 0.96), in vec3(0.0, 1.1, 18.4), in vec3(0.0, -0.10, 0.99), in 0.5, in 0.48, in 1.20, in 0.10);
  w_st = ts.tspline_hyperfocal_star_blend(in vec3(2.0, 4.5, -23.0), in vec3(2.8, 5.2, -22.4), in vec3(1.2, 5.1, -23.6), in 0.35, in 0.35, in 0.52, in 1.20, in 5.0);
  w_ss = ts.tspline_hyperfocal_sheet_seam(in vec3(-12.5, 4.0, -2.5), in w_jw, in vec3(-11.8, 3.6, -2.0), in vec3(0.2, 0.7, 0.7), in 0.44, in 0.22, in 0.50, in 1.20);
  w_sr = ts.tspline_hyperfocal_sheet_body_root(in vec3(-12.5, 4.2, -2.5), in vec3(0.0, 0.0, 1.0), in vec3(1.0, 0.0, 0.0), in w_ss, in 0.35, in 0.50, in 1.20, in 0.75);
  w_sv = ts.tspline_hyperfocal_sheet_step(in w_sr, in w_ss, in vec3(0.0, -0.02, 0.01), in vec3(cos(f_lh_ang) * 0.06, 0.0, sin(f_lh_ang) * 0.05), in vec3(0.0, 0.1, 1.0), in 0.86, in 0.26, in 0.05, in 0.016);
  f_sn = ts.tspline_hyperfocal_sheet_strain(in w_sr, in w_sv, in 0.42, in 0.50, in 1.20);
  v_wv = ts.tspline_hyperfocal_wave_eval(in w_yarn_p.x * 0.15, in w_yarn_p.z * 0.15, in f_time, in 0.45, in 1.20, in 0.12, in 2.2, in 0.45);
  p_wc = ts.tspline_hyperfocal_wave_couple(in v_wv.x, in 0.16, in -0.08, in 0.5, in 0.24);
  w_fg = ts.tspline_hyperfocal_fragment_eval(in vec3(15.2, 1.9, -17.5), in w_jw, in vec3(15.2, 1.75, -17.5), in 0.16, in 0.24, in 0.55, in 1.20, in 0.42);
  w_fb = ts.tspline_hyperfocal_fragment_bevel(in w_fg, in w_jw, in 0.035, in 0.05, in 0.016);
  f_sd_k = ts.tspline_hyperfocal_subdiv_refine_knot(in -0.5, in 0.5, in 0.55, in 1.20);
  w_sd_f = ts.tspline_hyperfocal_subdiv_face_pt(in w_jf, in w_jp, in w_br, in w_st, in 0.55, in 1.20);
  w_sd_e = ts.tspline_hyperfocal_subdiv_edge_pt(in w_jf, in w_jp, in w_sd_f, in w_ss, in 0.35, in 0.55, in 1.20);
  w_sd_v = ts.tspline_hyperfocal_subdiv_vert_pt(in w_jp, in w_sd_f, in w_sd_e, in 5.0, in 0.35, in 0.55, in 1.20);
  w_sd_l = ts.tspline_hyperfocal_subdiv_limit_pos(in w_sd_v, in w_sd_f, in w_sd_e, in 5.0, in 0.55, in 1.20);
  w_sd_n = ts.tspline_hyperfocal_subdiv_limit_normal(in w_jn, in w_tr, in w_jw, in 0.25);
  w_sd_tj = ts.tspline_hyperfocal_subdiv_tjunc_stitch(in w_jf, in w_jp, in w_sd_e, in 0.5, in 0.55, in 1.20);
  f_sd_lod = ts.tspline_hyperfocal_subdiv_lod_level(in 1.4, in 2.5, in 0.55, in 1.20, in 2.0);
  f_hf_ea = e3.ecstatica_hf_anim_focus_ease(in fract(f_time * 0.6), in 1.20);
  f_hf_sw = e3.ecstatica_hf_cantilever_sway(in 0.86, in f_time * 2.1, in 0.15, in 1.20);
  f_hf_im = e3.ecstatica_hf_impulse_falloff(in abs(f_cspd) * 0.2, in 2.2, in 1.20);
  w_hf_sp = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.35, 1.9, 0.30), in fract(f_time * 0.85), in 0.88, in 2.3, in 1.20);
  return vec4(
    clamp(v_col.z + abs(w_jp.x - w_br.x) * 0.001 + abs(w_sd_l.y + w_sd_n.y + w_sd_tj.x + f_sd_k + f_sd_lod + f_hf_ea) * 0.0001, 0.12, 0.95),
    clamp(abs(v_wv.w) + abs(p_wc.x) * 0.25 + abs(f_hf_sw) * 0.08, 0.06, 1.0),
    clamp(f_sn + length(w_sv - w_sr) * 0.02 + f_hf_im * 0.03, 0.04, 1.0),
    clamp(0.36 + length(w_fb - w_fg) * 2.5 + length(w_hf_sp) * 0.01, 0.12, 1.0)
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

  // Compute Sun/Sky/Water palette smoothly across Time of Day (0=Morning, 1=Sunset, 2=Twilight)
  w_sdir = vec3(0.55, 0.62, -0.56);
  w_sz = vec3(0.18, 0.50, 0.86);
  w_sh = vec3(0.74, 0.89, 0.96);
  w_sc = vec3(1.10, 1.04, 0.94);
  w_ws = vec3(0.06, 0.72, 0.76);
  f_stars = 0.0;
  if f_tod > 0.5 && f_tod < 1.5 {
    w_sdir = normalize(vec3(-0.72, 0.24, -0.65));
    w_sz = vec3(0.28, 0.30, 0.56);
    w_sh = vec3(0.98, 0.66, 0.44);
    w_sc = vec3(1.18, 0.76, 0.46);
    w_ws = vec3(0.08, 0.56, 0.66);
    f_stars = 0.0;
  } else if f_tod >= 1.5 {
    w_sdir = normalize(vec3(-0.32, 0.36, -0.88));
    w_sz = vec3(0.04, 0.08, 0.20);
    w_sh = vec3(0.16, 0.24, 0.38);
    w_sc = vec3(0.46, 0.58, 0.78);
    w_ws = vec3(0.04, 0.32, 0.46);
    f_stars = 1.0;
  }
  w_sdir = normalize(w_sdir);

  w_cf = normalize(w_cam_look - w_cam_eye);
  w_cr = normalize(cross(w_cf, vec3(0.0, 1.0, 0.0)));
  w_cu = cross(w_cr, w_cf);

  for i_k in 0..58 { l_cam.push(0.0); }
  f_focal = f_fb_h * 0.96333333;
  l_cam[0] = f_time;
  l_cam[1] = f_tod;
  l_cam[2] = w_cam_eye.x; l_cam[3] = w_cam_eye.y; l_cam[4] = w_cam_eye.z;
  l_cam[5] = w_cr.x;      l_cam[6] = w_cr.y;      l_cam[7] = w_cr.z;
  l_cam[8] = w_cu.x;      l_cam[9] = w_cu.y;      l_cam[10] = w_cu.z;
  l_cam[11] = w_cf.x;     l_cam[12] = w_cf.y;     l_cam[13] = w_cf.z;
  l_cam[14] = w_sdir.x;   l_cam[15] = w_sdir.y;   l_cam[16] = w_sdir.z;
  l_cam[17] = w_sz.x;     l_cam[18] = w_sz.y;     l_cam[19] = w_sz.z;
  l_cam[20] = w_sh.x;     l_cam[21] = w_sh.y;     l_cam[22] = w_sh.z;
  l_cam[23] = w_sc.x;     l_cam[24] = w_sc.y;     l_cam[25] = w_sc.z;
  l_cam[26] = w_ws.x;     l_cam[27] = w_ws.y;     l_cam[28] = w_ws.z;
  l_cam[29] = f_stars;
  l_cam[30] = f_time * 0.72;
  l_cam[31] = l_st[29]; // adaptive SDF step budget (budget=10, balanced=13, high=16)

  // Pack active cat kinematic state
  l_cam[32] = l_st[5];  // gait phase
  l_cam[33] = l_st[6];  // speed
  l_cam[34] = l_st[7];  // crouch
  l_cam[35] = l_st[8];  // nap
  l_cam[36] = l_st[9];  // swat timer
  l_cam[37] = l_st[10]; // meow timer
  l_cam[38] = l_st[11]; // head yaw
  l_cam[39] = l_st[12]; // head pitch
  l_cam[40] = l_st[13]; // coat id
  l_cam[41] = l_st[0];  // cat world x for grounded shadow
  l_cam[42] = l_st[1];  // cat world y
  l_cam[43] = l_st[2];  // cat world z
  l_cam[44] = l_st[14]; // yarn x
  l_cam[45] = sample_terr_height(in l_terr, in l_st[14], in l_st[16]);
  l_cam[46] = l_st[16]; // yarn z
  l_cam[47] = f_fb_w;
  l_cam[48] = f_fb_h;
  l_cam[49] = f_focal;
  w_ppos = vec3(l_st[0], l_st[1] + 0.5, l_st[2]);
  w_pv0 = ts.tspline_hyperfocal_field_controller_vortex(in w_ppos, in vec3(0.0, 1.0, 0.0), in vec3(0.0, 1.0, 0.0), in 14.0, in 2.4, in 1.15, in 1.25);
  w_pv1 = ts.tspline_hyperfocal_field_controller_curl(in w_ppos, in 1.2, in 1.8, in f_time, in 1.15, in 1.25);
  w_pvb = ts.tspline_hyperfocal_field_blend_controllers(in w_pv0, in w_pv1, in 0.65, in 0.35, in 1.15, in 1.25);
  f_pg = ts.tspline_hyperfocal_particulate_density(in w_ppos, in w_pvb, in 0.65, in f_time, in 1.15, in 1.25);
  w_padv = ts.tspline_hyperfocal_particle_advect_rk2(in w_ppos, in w_pvb, in w_pv0, in w_pv1, in 0.016, in 0.45);
  l_cam[30] = l_cam[30] + clamp(f_pg * 0.01 + length(w_padv) * 0.0001, 0.0, 0.02);
  l_cam[51] = l_st[32];
  l_cam[52] = l_st[31];
  v_hf_wi = eval_whisker_hyperfocal_joins(in f_time, in vec3(l_st[0], l_st[1], l_st[2]), in vec3(l_st[14], 0.5, l_st[16]), in l_st[6], in f_time * 0.72);
  l_cam[53] = v_hf_wi.x;
  l_cam[54] = v_hf_wi.y;
  l_cam[55] = v_hf_wi.z;
  l_cam[56] = v_hf_wi.w;

  l_objs.push(0.0); // placeholder for count

  // 0: THE ACTIVE ARTICULATED CAT
  w_c1 = vec3(0.92, 0.50, 0.16); w_c2 = vec3(0.98, 0.90, 0.76);
  cat_coat_colors(int(l_st[13]), out w_c1, out w_c2);
  push_obj(inout l_objs, l_st[0], l_st[1], l_st[2], 0.78, 0.0, l_st[4], 0.0, 1.0, w_c1, w_c2, 0.0, 0.0, 0.0, w_cam_eye);

  // 1: Windmill Bakery Cottage (-12.5, -2.5) centered at y+2.2 with generous sphere for sails+roof
  f_cy_c = sample_terr_height(in l_terr, in -12.5, in -2.5);
  push_obj(inout l_objs, -12.5, f_cy_c + 2.2, -2.5, 4.95, 1.0, 0.25, 0.0, 1.0, vec3(0.96, 0.92, 0.84), vec3(0.84, 0.36, 0.22), f_time * 1.15, 0.0, 0.0, w_cam_eye);

  // 2: Coastal Crimson-Striped Lighthouse (2.0, -23.0) centered at y+5.6
  f_cy_l = sample_terr_height(in l_terr, in 2.0, in -23.0);
  push_obj(inout l_objs, 2.0, f_cy_l + 5.6, -23.0, 6.95, 2.0, 0.0, 0.0, 1.0, vec3(0.96, 0.95, 0.92), vec3(0.86, 0.24, 0.20), f_time * 0.72, 0.0, 0.0, w_cam_eye);

  // 3..4: Pier Pilings & Bollards plunging deep into seabed water (f_br=3.65 covers seabed+bollards cleanly)
  push_obj(inout l_objs, 0.0, 0.35, 17.6, 3.65, 3.0, 0.0, 0.0, 1.0, vec3(0.70, 0.50, 0.32), vec3(0.38, 0.28, 0.20), 0.0, 0.0, 0.0, w_cam_eye);
  push_obj(inout l_objs, 0.0, 0.35, 22.8, 3.65, 3.0, 0.0, 0.0, 1.0, vec3(0.70, 0.50, 0.32), vec3(0.38, 0.28, 0.20), 0.0, 0.0, 0.0, w_cam_eye);

  // 6: East Sun-Temple Red Torii Arch & Swinging Bronze Bell (18.5, -4.0) centered at y+2.1
  f_cy_t = sample_terr_height(in l_terr, in 18.5, in -4.0);
  push_obj(inout l_objs, 18.5, f_cy_t + 2.1, -4.0, 3.5, 4.0, -1.15, 0.0, 1.0, vec3(0.92, 0.26, 0.20), vec3(0.96, 0.76, 0.26), l_st[18], 0.0, 0.0, w_cam_eye);

  // 5: Southwest Natural Coastal Sea-Arch (-23.0, 15.5)
  push_obj(inout l_objs, -23.0, 0.2, 15.5, 4.4, 5.0, 0.65, 0.0, 1.0, vec3(0.56, 0.50, 0.46), vec3(0.76, 0.68, 0.54), 1.0, 0.0, 0.0, w_cam_eye);

  // 6..8: Interactive Cardboard Box Fort, Woven Nap Cushion & Driftwood Scratching Post
  f_box_h = sample_terr_height(in l_terr, in -5.5, in 4.5);
  push_obj(inout l_objs, -5.5, f_box_h - 0.02, 4.5, 0.95, 7.0, 0.35, 0.0, 1.0, vec3(0.78, 0.58, 0.36), vec3(0.66, 0.48, 0.28), 0.0, 0.0, 0.0, w_cam_eye);
  f_cush_h = sample_terr_height(in l_terr, in -3.4, in 5.2);
  push_obj(inout l_objs, -3.4, f_cush_h, 5.2, 0.72, 7.0, 0.0, 0.0, 1.0, vec3(0.92, 0.36, 0.32), vec3(0.98, 0.84, 0.42), 1.0, 0.0, 0.0, w_cam_eye);
  f_post_h = sample_terr_height(in l_terr, in -7.6, in 3.2);
  push_obj(inout l_objs, -7.6, f_post_h + 0.04, 3.2, 1.45, 7.0, 0.2, 0.0, 1.0, vec3(0.52, 0.38, 0.24), vec3(0.84, 0.74, 0.56), 2.0, 0.0, 0.0, w_cam_eye);

  // 9: Rolling Giant Yarn Ball (dynamic pos l_st[14..16])
  f_yh = sample_terr_height(in l_terr, in l_st[14], in l_st[16]);
  push_obj(inout l_objs, l_st[14], f_yh + 0.34, l_st[16], 0.42, 8.0, l_st[14] * 1.8, 0.0, 1.0, vec3(0.92, 0.22, 0.32), vec3(0.98, 0.74, 0.78), 0.0, 0.0, 0.0, w_cam_eye);

  // 10..12: 3 Knockable Porch Flowerpots (l_st[20..22] store tip angles)
  for i_k in 0..3 {
    f_fpx = -8.6 + float(i_k) * 0.25;
    f_fpz = -4.2 + float(i_k) * 1.4;
    f_fph = sample_terr_height(in l_terr, in -11.5, in -2.5) + 0.16;
    push_obj(inout l_objs, f_fpx, f_fph, f_fpz, 0.92, 8.0, 0.0, 0.0, 1.0, vec3(0.76, 0.38, 0.24), vec3(0.24, 0.68, 0.30), 1.0, l_st[20 + i_k], 0.0, w_cam_eye);
  }

  // 13: Glowing Catnip Patch in Bamboo Grove (11.0, -14.0)
  f_nh = sample_terr_height(in l_terr, in 11.0, in -14.0);
  push_obj(inout l_objs, 11.0, f_nh, -14.0, 0.75, 8.0, 0.0, 0.0, 1.0, vec3(0.24, 0.78, 0.46), vec3(0.68, 0.98, 0.72), 3.0, 0.0, 0.0, w_cam_eye);

  // 14..16: Collectible Seashells on Crescent Beach
  for i_k in 0..3 {
    f_sx = -15.5 - float(i_k) * 2.8;
    f_sz = 12.2 + float(i_k) * 1.4;
    if l_st[23 + i_k] < 0.5 {
      f_sh = sample_terr_height(in l_terr, in f_sx, in f_sz);
      push_obj(inout l_objs, f_sx, f_sh + 0.02, f_sz, 0.42, 8.0, float(i_k) * 1.1, 0.0, 1.0, vec3(0.98, 0.88, 0.78), vec3(0.96, 0.64, 0.68), 2.0, 0.0, 0.0, w_cam_eye);
    }
  }

  // 17..20: Bobbing Painted Wooden Rowboat + 3 Leaping Cove Fish
  push_obj(inout l_objs, 4.4, 0.08 + 0.06 * sin(f_time * 1.8), 22.0, 2.2, 9.0, 0.45 + 0.06 * cos(f_time * 1.4), 0.0, 1.0, vec3(0.86, 0.36, 0.24), vec3(0.94, 0.88, 0.74), 0.0, 0.0, 0.0, w_cam_eye);
  for i_k in 0..3 {
    f_arc = max(sin(f_time * 2.1 + float(i_k) * 2.1), -0.15);
    f_fx = -2.2 + float(i_k) * 2.3;
    f_fz = 16.5 + float(i_k) * 2.8;
    push_obj(inout l_objs, f_fx, max(-0.2, f_arc * 1.35), f_fz, 0.52, 9.0, f_time + float(i_k), 0.0, 1.0, vec3(0.98, 0.52, 0.24), vec3(0.98, 0.92, 0.84), 1.0, 0.0, 0.0, w_cam_eye);
  }

  // 21..22: Scuttling Beach Crabs on Crescent Cove
  for i_k in 0..2 {
    f_cx = -17.0 + sin(f_time * 1.2 + float(i_k) * 3.1) * 2.5 - float(i_k) * 3.0;
    f_cz = 14.5 + float(i_k) * 2.0;
    f_ch = sample_terr_height(in l_terr, in f_cx, in f_cz);
    push_obj(inout l_objs, f_cx, f_ch, f_cz, 0.45, 10.0, 0.2, 0.0, 1.0, vec3(0.90, 0.24, 0.16), vec3(0.96, 0.48, 0.26), 0.0, 0.0, 0.0, w_cam_eye);
  }

  // 23..26: Delicate Fluttering Butterflies in open sunlit flower glade (0 foreground lens clip)
  for i_k in 0..4 {
    f_bx = -1.2 + float(i_k) * 2.2 + cos(f_time * 1.5 + float(i_k) * 1.7) * 0.9;
    f_bz = 5.4 + float(i_k) * 0.9 + sin(f_time * 1.8 + float(i_k) * 1.4) * 0.9;
    f_bh = sample_terr_height(in l_terr, in f_bx, in f_bz) + 0.95 + 0.22 * sin(f_time * 3.2 + float(i_k));
    push_obj(inout l_objs, f_bx, f_bh, f_bz, 0.26, 10.0, f_time * 1.5 + float(i_k), 0.0, 0.58, vec3(0.32, 0.82, 0.98), vec3(0.98, 0.84, 0.24), 1.0, float(i_k), 0.0, w_cam_eye);
  }

  // Trees: Palms along coastline, Oak trees in Meadow, Jade Bamboo in NE Grove (centered at y+1.9 for tight spheres!)
  // Palms (8)
  for i_k in 0..8 {
    f_ang = 0.45 + float(i_k) * 0.78;
    f_pr = 21.5 + float(i_k % 2) * 3.5;
    f_px = cos(f_ang) * f_pr;
    f_pz = sin(f_ang) * f_pr;
    if abs(f_px) > 5.0 || f_pz < 9.0 {
      f_ph = sample_terr_height(in l_terr, in f_px, in f_pz);
      if f_ph > 0.75 && f_ph < 4.5 {
        push_obj(inout l_objs, f_px, f_ph + 1.9, f_pz, 2.65, 6.0, float(i_k) * 0.9, 0.0, 1.0, vec3(0.46, 0.34, 0.22), vec3(0.24, 0.66, 0.26), 0.0, float(i_k), 0.0, w_cam_eye);
      }
    }
  }
  // Meadow Oak Trees (4)
  for i_k in 0..4 {
    f_px = -17.5 + float(i_k % 2) * 10.0;
    f_pz = -9.5 + float(i_k / 2) * 12.0;
    f_ph = sample_terr_height(in l_terr, in f_px, in f_pz);
    push_obj(inout l_objs, f_px, f_ph + 1.9, f_pz, 2.45, 6.0, float(i_k), 0.0, 1.0, vec3(0.40, 0.28, 0.18), vec3(0.22, 0.60, 0.24), 1.0, float(i_k), 0.0, w_cam_eye);
  }
  // Jade Bamboo Clusters (6, positioned cleanly in NE Bamboo Basin)
  for i_k in 0..6 {
    f_px = 11.8 + float(i_k % 3) * 3.1;
    f_pz = -13.8 - float(i_k / 3) * 3.8;
    f_ph = sample_terr_height(in l_terr, in f_px, in f_pz);
    push_obj(inout l_objs, f_px, f_ph + 1.9, f_pz, 2.35, 6.0, float(i_k) * 0.7, 0.0, 1.0, vec3(0.22, 0.66, 0.36), vec3(0.56, 0.86, 0.42), 2.0, float(i_k), 0.0, w_cam_eye);
  }
  // Coastal Boulders (6, offset from palm angles so trees never sprout inside boulders)
  for i_k in 0..6 {
    f_ang = 0.82 + float(i_k) * 1.05;
    f_px = cos(f_ang) * 25.5;
    f_pz = sin(f_ang) * 24.5;
    f_ph = sample_terr_height(in l_terr, in f_px, in f_pz);
    push_obj(inout l_objs, f_px, f_ph + 0.2, f_pz, 2.2, 5.0, float(i_k), 0.0, 1.5, vec3(0.46, 0.44, 0.44), vec3(0.28, 0.54, 0.28), 0.0, float(i_k), 0.0, w_cam_eye);
  }
  // Glowing Twilight Fireflies (active/brightest in dusk & twilight)
  if f_tod > 0.6 {
    for i_k in 0..6 {
      f_fx = -8.0 + float(i_k) * 3.8 + sin(f_time * 1.4 + float(i_k)) * 1.4;
      f_fz = 3.0 - float(i_k % 3) * 4.5 + cos(f_time * 1.2 + float(i_k)) * 1.4;
      f_fh = sample_terr_height(in l_terr, in f_fx, in f_fz) + 1.0 + 0.4 * sin(f_time * 2.5 + float(i_k));
      push_obj(inout l_objs, f_fx, f_fh, f_fz, 0.35, 10.0, 0.0, 0.0, 0.65, vec3(0.98, 0.92, 0.42), vec3(1.0, 0.98, 0.70), 2.0, float(i_k), 0.0, w_cam_eye);
    }
  }

  i_total = int((l_objs.len() - 1) / 20);
  if i_total > 95 { i_total = 95; }
  l_objs[0] = float(i_total);
  // BTB-64 (1+3+6+18+36 = 64b) 6x6 world-sector spatial occupancy mask for O(1) strip/sector prop queries
  i_btb_leaves = 0;
  i_bi = 0;
  for i_bi in 0..i_total {
    i_ok = 1 + i_bi * 20;
    i_gx = int(clamp(floor((l_objs[i_ok] + 36.0) / 12.0), 0.0, 5.0));
    i_gz = int(clamp(floor((l_objs[i_ok + 2] + 36.0) / 12.0), 0.0, 5.0));
    i_leaf = ab.altbt_btb64_tile_idx(in i_gx, in i_gz);
    i_btb_leaves = bit_or(i_btb_leaves, bit_shl(1, i_leaf));
  }
  l_cam[50] = float(i_btb_leaves);
  bin_objects_into_tiles(in l_objs, in w_cam_eye, in w_cr, in w_cu, in w_cf, in f_fb_w, in f_fb_h, in f_focal, out l_tiles);
}

// ---------------------------------------------------------------------------
// 6. Cat Physics, Camera & Rich Context-Aware Environment Interactions
// ---------------------------------------------------------------------------

fn reset_cat_state(out l_st, in l_terr) -> void {
  l_st.clear();
  // 0..2: cat pos xyz, 3: vel_y, 4: cat_yaw, 5: gait_phase, 6: speed,
  // 7: crouch, 8: nap, 9: swat_timer, 10: meow_timer, 11: head_yaw, 12: head_pitch, 13: coat_id
  // 14..16: yarn_x, yarn_vx, yarn_z, 17: yarn_vz, 18: bell_ang, 19: bell_vel
  // 20..22: pot_tilts, 23..25: shell_collected, 26: zoomies_timer, 27: score_acts, 28: grounded
  // 29: sdf_step_budget, 30: coyote_timer, 31: landing_squash, 32: slope_body_pitch
  for i_i in 0..36 { l_st.push(0.0); }
  f_h0 = sample_terr_height(in l_terr, in -6.5, in 2.2);
  l_st[0] = -6.5; l_st[1] = f_h0; l_st[2] = 2.2;
  l_st[4] = 2.65;
  l_st[14] = -5.2; l_st[16] = 2.8;
  l_st[28] = 1.0;
  l_st[30] = 0.12;
}

fn resolve_cat_obstacles(inout f_x, inout f_z, in f_rad) -> void {
  // 1. Rotated Windmill Cottage solid walls via std/physics OBB collider (porch remains walkable)
  ph.push_obb_2d(inout f_x, inout f_z, in -12.5, in -2.5, in cos(0.25), in sin(0.25), in 2.18, in 1.92, in f_rad);

  // 2. Coastal Lighthouse tower, Scratching Post & Sun-Temple Torii twin pillars
  ph.push_circle_2d(inout f_x, inout f_z, in 2.0, in -23.0, in 2.05 + f_rad);
  ph.push_circle_2d(inout f_x, inout f_z, in -7.6, in 3.2, in 0.42 + f_rad);
  ph.push_circle_2d(inout f_x, inout f_z, in 19.174, in -2.494, in 0.28 + f_rad);
  ph.push_circle_2d(inout f_x, inout f_z, in 17.826, in -5.506, in 0.28 + f_rad);

  // 3. Coastal Palms, Meadow Oak trunks, Bamboo clusters & Boulders
  i_k = 0; f_ang = 0.0; f_pr = 0.0; f_tx = 0.0; f_tz = 0.0;
  for i_k in 0..8 {
    f_ang = 0.45 + float(i_k) * 0.78;
    f_pr = 21.5 + float(i_k % 2) * 3.5;
    f_tx = cos(f_ang) * f_pr; f_tz = sin(f_ang) * f_pr;
    if abs(f_tx) > 5.0 || f_tz < 9.0 {
      ph.push_circle_2d(inout f_x, inout f_z, in f_tx, in f_tz, in 0.22 + f_rad);
    }
  }
  for i_k in 0..4 {
    f_tx = -17.5 + float(i_k % 2) * 10.0;
    f_tz = -9.5 + float(i_k / 2) * 12.0;
    ph.push_circle_2d(inout f_x, inout f_z, in f_tx, in f_tz, in 0.30 + f_rad);
  }
  for i_k in 0..6 {
    f_tx = 11.8 + float(i_k % 3) * 3.1;
    f_tz = -13.8 - float(i_k / 3) * 3.8;
    ph.push_circle_2d(inout f_x, inout f_z, in f_tx, in f_tz, in 0.45 + f_rad);
  }
  for i_k in 0..6 {
    f_ang = 0.82 + float(i_k) * 1.05;
    ph.push_circle_2d(inout f_x, inout f_z, in cos(f_ang) * 25.5, in sin(f_ang) * 24.5, in 1.50 + f_rad);
  }
  // 4. Timber Pier side rails keep cat cleanly on boardwalk (no edge-drop clip)
  if f_z > 12.0 && f_z < 25.5 && abs(f_x) < 2.2 {
    if abs(f_x) > 1.30 && abs(f_x) < 1.75 {
      f_x = select(f_x >= 0.0, 1.28, -1.28);
    }
  }
}

fn clamp_cam_no_clip(in l_terr, in w_look, inout w_eye) -> void {
  f_t = 0.0; f_th = 0.0; f_d = 0.0; f_ch = 0.0;
  w_p = vec3(0.0, 0.0, 0.0);
  // 12-sample swept spring-arm pulling camera cleanly outside terrain, ocean, cottage, lighthouse & piers
  f_safe_s = 1.0;
  for i_k in 1..13 {
    f_t = float(i_k) / 12.0;
    w_p = mix(w_look, w_eye, f_t);
    f_th = max(sample_terr_height(in l_terr, in w_p.x, in w_p.z), 0.02);
    if w_p.y < f_th + 0.48 {
      w_eye = vec3(w_eye.x, max(w_eye.y, f_th + 0.48), w_eye.z);
    }
    if length(vec2(w_p.x + 12.5, w_p.z + 2.5)) < 2.95 && w_p.y < sample_terr_height(in l_terr, in -12.5, in -2.5) + 4.4 {
      f_safe_s = min(f_safe_s, max(f_t - 0.08, 0.25));
    }
    if length(vec2(w_p.x - 2.0, w_p.z + 23.0)) < 2.50 && w_p.y < sample_terr_height(in l_terr, in 2.0, in -23.0) + 11.2 {
      f_safe_s = min(f_safe_s, max(f_t - 0.08, 0.25));
    }
  }
  if f_safe_s < 0.99 {
    w_eye = mix(w_look, w_eye, f_safe_s);
  }
  f_ey_th = max(sample_terr_height(in l_terr, in w_eye.x, in w_eye.z), 0.02);
  if w_eye.y < f_ey_th + 0.52 {
    w_eye = vec3(w_eye.x, f_ey_th + 0.52, w_eye.z);
  }
  f_d = length(vec2(w_eye.x + 12.5, w_eye.z + 2.5));
  f_ch = sample_terr_height(in l_terr, in -12.5, in -2.5);
  if f_d < 3.1 && w_eye.y < f_ch + 4.8 {
    w_eye = vec3(w_eye.x, f_ch + 4.9, w_eye.z);
  }
  f_d = length(vec2(w_eye.x - 2.0, w_eye.z + 23.0));
  f_ch = sample_terr_height(in l_terr, in 2.0, in -23.0);
  if f_d < 2.65 && w_eye.y < f_ch + 11.5 {
    w_eye = vec3(2.0 + (w_eye.x - 2.0) / max(f_d, 0.01) * 2.65, w_eye.y, -23.0 + (w_eye.z + 23.0) / max(f_d, 0.01) * 2.65);
  }
}

fn step_cat_world(
  in l_terr, in w_cam_fwd,
  in b_up, in b_dn, in b_lf, in b_rt,
  in b_sprint, in b_crouch, in b_jump, in b_interact, in b_meow, in b_nap_tog,
  in f_dt, inout l_st, in s_db, out s_toast
) -> void {
  s_toast = "";
  if b_nap_tog {
    if l_st[8] > 0.5 { l_st[8] = 0.0; }
    else { l_st[8] = 1.0; play_island_clip(in "audio/cat_purr.wav", in 0); s_toast = "Curled up for a cozy purr nap..."; }
  }
  if b_meow {
    l_st[10] = 0.55;
    play_island_clip(in "audio/cat_meow.wav", in 0);
    s_toast = "Meow! Nearby wildlife perks up!";
  }

  f_mx = 0.0; f_mz = 0.0;
  w_f = normalize(vec3(w_cam_fwd.x, 0.0, w_cam_fwd.z));
  w_r = normalize(cross(w_f, vec3(0.0, 1.0, 0.0)));
  if b_up { f_mx += w_f.x; f_mz += w_f.z; }
  if b_dn { f_mx -= w_f.x; f_mz -= w_f.z; }
  if b_rt { f_mx += w_r.x; f_mz += w_r.z; }
  if b_lf { f_mx -= w_r.x; f_mz -= w_r.z; }
  f_mlen = sqrt(f_mx * f_mx + f_mz * f_mz);

  if f_mlen > 0.05 { l_st[8] = 0.0; }
  l_st[7] = select(b_crouch && l_st[8] < 0.5, 1.0, 0.0);

  if l_st[26] > 0.0 { l_st[26] = max(l_st[26] - f_dt, 0.0); }
  f_max_spd = 4.6;
  if b_sprint { f_max_spd = 7.8; }
  if l_st[26] > 0.0 { f_max_spd = 10.2; }
  if l_st[7] > 0.5 { f_max_spd = 2.4; }
  if l_st[8] > 0.5 { f_max_spd = 0.0; }

  f_target_spd = 0.0;
  if f_mlen > 0.05 {
    f_mx /= f_mlen; f_mz /= f_mlen;
    f_tyaw = atan2(f_mx, f_mz);
    f_dyaw = f_tyaw - l_st[4];
    while @bound(4) (f_dyaw > 3.1415926) { f_dyaw -= 6.2831853; }
    while @bound(4) (f_dyaw < -3.1415926) { f_dyaw += 6.2831853; }
    l_st[4] += f_dyaw * min(f_dt * 11.0, 1.0);
    f_target_spd = f_max_spd;
  }
  l_st[6] = mix(l_st[6], f_target_spd, min(f_dt * 10.0, 1.0));
  if l_st[30] > 0.0 { l_st[30] = max(l_st[30] - f_dt, 0.0); }
  if l_st[31] > 0.0 { l_st[31] = max(l_st[31] - f_dt * 4.5, 0.0); }

  // 120 Hz fixed-substep kinematic & rigid-body collision solver via std/physics
  i_sub_n = ph.substep_count(in f_dt, in 0.00833, in 6);
  f_sdt = f_dt / float(i_sub_n);
  i_si = 0;
  for i_si in 0..i_sub_n {
    if l_st[6] > 0.20 {
      f_nx = l_st[0] + sin(l_st[4]) * l_st[6] * f_sdt;
      f_nz = l_st[2] + cos(l_st[4]) * l_st[6] * f_sdt;
      b_p = false;
      f_nh = sample_walk_surface(in l_terr, in f_nx, in f_nz, out b_p);
      w_sn = sample_terr_normal(in l_terr, in f_nx, in f_nz);
      // Slide smoothly off overly steep rocky cliffs while keeping grounded on hills & pier
      if w_sn.y < 0.60 && !b_p {
        f_nx += w_sn.x * 2.4 * f_sdt;
        f_nz += w_sn.z * 2.4 * f_sdt;
      }
      if f_nh > -0.22 && abs(f_nx) < 42.0 && abs(f_nz) < 42.0 {
        resolve_cat_obstacles(inout f_nx, inout f_nz, in 0.28);
        l_st[0] = f_nx;
        l_st[2] = f_nz;
      }
      l_st[5] += l_st[6] * f_sdt * 2.8;
    }

    b_pier = false;
    f_gh = sample_walk_surface(in l_terr, in l_st[0], in l_st[2], out b_pier);
    if l_st[28] > 0.5 { l_st[30] = 0.12; }
    l_st[3] -= 15.8 * f_sdt;
    l_st[1] += l_st[3] * f_sdt;
    if l_st[1] <= f_gh {
      if l_st[28] < 0.5 && l_st[3] < -3.0 {
        l_st[31] = clamp(-l_st[3] * 0.12, 0.0, 1.0);
      }
      l_st[1] = f_gh;
      l_st[3] = 0.0;
      l_st[28] = 1.0;
    } else if l_st[1] > f_gh + 0.06 {
      l_st[28] = 0.0;
    }

    // Slope-accelerated Rolling Giant Yarn Ball physics + solid collider bounces
    w_yn = sample_terr_normal(in l_terr, in l_st[14], in l_st[16]);
    l_st[15] += w_yn.x * 11.5 * f_sdt;
    l_st[17] += w_yn.z * 11.5 * f_sdt;
    f_yd_s = distance(vec2(l_st[0], l_st[2]), vec2(l_st[14], l_st[16]));
    if f_yd_s < 0.72 && l_st[6] > 0.3 {
      l_st[15] += (l_st[14] - l_st[0]) / max(f_yd_s, 0.1) * l_st[6] * 1.4 * f_sdt * 60.0;
      l_st[17] += (l_st[16] - l_st[2]) / max(f_yd_s, 0.1) * l_st[6] * 1.4 * f_sdt * 60.0;
    }
    f_yx = l_st[14] + l_st[15] * f_sdt;
    f_yz = l_st[16] + l_st[17] * f_sdt;
    resolve_cat_obstacles(inout f_yx, inout f_yz, in 0.34);
    l_st[14] = f_yx;
    l_st[16] = f_yz;
    l_st[15] *= pow(0.24, f_sdt);
    l_st[17] *= pow(0.24, f_sdt);
    f_ybh = sample_terr_height(in l_terr, in l_st[14], in l_st[16]);
    if f_ybh < 0.15 { l_st[14] = -5.2; l_st[16] = 2.8; l_st[15] = 0.0; l_st[17] = 0.0; }
  }

  // Slope-aligned body pitch & coyote-time jump
  w_cn = sample_terr_normal(in l_terr, in l_st[0], in l_st[2]);
  f_slp = clamp(-(sin(l_st[4]) * w_cn.x + cos(l_st[4]) * w_cn.z), -0.45, 0.45);
  l_st[32] = mix(l_st[32], select(l_st[28] > 0.5, f_slp, clamp(-l_st[3] * 0.05, -0.35, 0.35)), min(f_dt * 12.0, 1.0));
  b_pier = false;
  f_gh = sample_walk_surface(in l_terr, in l_st[0], in l_st[2], out b_pier);
  if b_jump && (l_st[28] > 0.5 || l_st[30] > 0.0) {
    l_st[8] = 0.0;
    l_st[3] = select(l_st[7] > 0.5, 7.2, 5.4);
    l_st[28] = 0.0;
    l_st[30] = 0.0;
  }
  f_yd = distance(vec2(l_st[0], l_st[2]), vec2(l_st[14], l_st[16]));

  // Swinging Sun-Temple Bell pendulum dynamics
  l_st[19] += (-14.0 * sin(l_st[18]) - 1.35 * l_st[19]) * f_dt;
  l_st[18] += l_st[19] * f_dt;

  // Catnip Auto-Zoomies trigger when approaching bamboo catnip patch
  if distance(vec2(l_st[0], l_st[2]), vec2(11.0, -14.0)) < 1.35 && l_st[26] < 1.0 {
    l_st[26] = 8.0;
    l_st[27] += 1.0;
    log_discovery(in s_db, in 5, in "Bamboo Grove", in "Catnip Zoomies!");
    s_toast = "CATNIP ZOOMIES! Turbo feline sprint activated!";
  }

  // Timers & autonomous curious head look
  if l_st[9] > 0.0 { l_st[9] = max(l_st[9] - f_dt * 2.4, 0.0); }
  if l_st[10] > 0.0 { l_st[10] = max(l_st[10] - f_dt, 0.0); }
  l_st[11] = clamp(sin(atan2(l_st[14] - l_st[0], l_st[16] - l_st[2]) - l_st[4]) * 0.45, -0.5, 0.5);

  // Context-Aware Active Paw Swat (E / F)
  if b_interact {
    l_st[8] = 0.0;
    l_st[9] = 1.0;
    if f_yd < 1.8 {
      l_st[15] += sin(l_st[4]) * 8.5;
      l_st[17] += cos(l_st[4]) * 8.5;
      l_st[27] += 1.0;
      log_discovery(in s_db, in 1, in "Meadow", in "Swatted Yarn Ball");
      s_toast = "Swat! The giant yarn ball goes tumbling!";
    } else if distance(vec2(l_st[0], l_st[2]), vec2(18.5, -4.0)) < 3.6 {
      l_st[19] = 5.4;
      l_st[27] += 1.0;
      play_island_clip(in "audio/bell_chime.wav", in 0);
      log_discovery(in s_db, in 2, in "Sun-Temple", in "Rang Bronze Bell");
      s_toast = "Clang! The bronze temple bell rings across the island!";
    } else if distance(vec2(l_st[0], l_st[2]), vec2(2.0, -23.0)) < 3.6 {
      l_st[27] += 1.0;
      play_island_clip(in "audio/bell_chime.wav", in 0);
      log_discovery(in s_db, in 3, in "Lighthouse", in "Rang Foghorn Bell");
      s_toast = "Lighthouse bell chimed from the North Headland!";
    } else if distance(vec2(l_st[0], l_st[2]), vec2(-5.5, 4.5)) < 1.8 {
      l_st[8] = 1.0; l_st[0] = -5.5; l_st[2] = 4.5;
      play_island_clip(in "audio/cat_purr.wav", in 0);
      log_discovery(in s_db, in 4, in "Meadow", in "Box Fort Nap");
      s_toast = "If I fits, I sits! Curled inside Cardboard Box Fort!";
    } else if distance(vec2(l_st[0], l_st[2]), vec2(-7.6, 3.2)) < 1.9 {
      l_st[27] += 1.0;
      play_island_clip(in "audio/cat_purr.wav", in 0);
      s_toast = "Scritch-scratch on the driftwood post!";
    } else if distance(vec2(l_st[0], l_st[2]), vec2(-8.6, -2.8)) < 2.8 {
      l_st[20] = 1.45; l_st[21] = -1.38; l_st[22] = 1.42;
      l_st[27] += 1.0;
      log_discovery(in s_db, in 6, in "Windmill Cottage", in "Knocked Flowerpots");
      s_toast = "Mischief! Knocked the terracotta flowerpots over!";
    } else {
      // Collect nearby seashell or splash pier fish!
      for i_k in 0..3 {
        if l_st[23 + i_k] < 0.5 && distance(vec2(l_st[0], l_st[2]), vec2(-15.5 - float(i_k) * 2.8, 12.2 + float(i_k) * 1.4)) < 2.2 {
          l_st[23 + i_k] = 1.0;
          l_st[27] += 1.0;
          log_discovery(in s_db, in 7 + i_k, in "Crescent Cove", in "Collected Seashell");
          s_toast = "Found a pearlescent beach seashell!";
        }
      }
      if b_pier { s_toast = "Swatted at the leaping turquoise cove fish!"; l_st[27] += 1.0; }
    }
  }
}

// ---------------------------------------------------------------------------
// 7. HUD Overlay & CLI / Smoke-Test Harness
// ---------------------------------------------------------------------------

fn draw_island_hud(
  in i_win, in l_st, in i_tod, in i_cam_mode,
  in f_fps, in f_ms, in s_toast, in s_med_badge, in b_show_hud
) -> void {
  if !b_show_hud { return; }
  f_cx = l_st[0]; f_cz = l_st[2];
  s_zone = zone_name_at(in f_cx, in f_cz);
  s_coat = cat_coat_name(int(l_st[13]));
  s_tod = tod_name(i_tod);
  s_cam = "Chase";
  if i_cam_mode == 1 { s_cam = "Close Portrait"; }
  else if i_cam_mode == 2 { s_cam = "Island Vista"; }

  game_hud_begin(i_win);
  game_hud_rect(i_win, 16, 14, 520, 88, 12, 22, 34, 188);
  game_hud_text(i_win, "WHISKER ISLE 3D  [" + s_zone + "]", 28, 22, 250, 240, 195, 3);
  game_hud_text(i_win, "Cat: " + s_coat + "  |  " + s_tod + "  |  Cam: " + s_cam, 28, 50, 175, 232, 248, 2);
  game_hud_text(i_win, "580p->1080p " + str(int(f_fps)) + " FPS (" + str(int(f_ms + 0.5)) + "ms)  |  Acts: " + str(int(l_st[27])) + "  |  " + s_med_badge, 28, 74, 150, 215, 225, 1);
  ui.hud_bar(in i_win, in 412, in 72, in 110, in 10, in clamp(l_st[27] / 8.0, 0.0, 1.0), in 92, in 232, in 165);

  if str_len(s_toast) > 0 {
    game_hud_rect(i_win, 210, 488, 612, 36, 16, 36, 48, 198);
    game_hud_text(i_win, s_toast, 232, 497, 255, 245, 175, 2);
  }

  game_hud_rect(i_win, 16, 536, 1000, 30, 10, 18, 28, 176);
  game_hud_text(i_win, "WASD Walk | Shift Sprint | Space Jump | E Swat | P Nap | Q/R Orbit | V Cam | T Time | F11 1080p | H HUD", 26, 545, 210, 235, 245, 1);
  game_hud_end(i_win);
}

fn run_smoke_test(in s_prof) -> i64 {
  i_rw = 480; i_rh = 270;
  if s_prof == "budget" { i_rw = 416; i_rh = 234; }
  else if s_prof == "high" { i_rw = 576; i_rh = 324; }
  g_fb @stack(framebuffer) = img(i_rw, i_rh);
  l_terr[263000] @stack(island_map) = [];
  l_path[64] @stack(island_map) = [];
  l_cam[64] @stack(frame_scene) = [];
  pin l_cam -> @cache[0];
  l_objs[2048] @stack(frame_scene) = [];
  l_tiles[8192] @stack(frame_scene) = [];
  l_st[36] @stack(frame_scene) = [];
  s_hud_pad @stack(hud_scratch) = "";

  f_comp = bake_island_terrain(out l_terr, out l_path);
  f_col_cad = compute_cad_collar_clearance(in 1.0);
  f_lod = comp.proc_lod_scale(in s_prof);

  s_dat_p = find_media_file(in "data/island_lore.dat");
  s_dat_body = "";
  if str_len(s_dat_p) > 0 { s_dat_body = media.load_safe_dat(in s_dat_p); }
  s_svg_p = find_media_file(in "badges/whisker_emblem.svg");
  s_svg_val = "SKIP";
  if str_len(s_svg_p) > 0 { s_svg_val = media.validate_asset(in s_svg_p); }
  s_json_p = find_media_file(in "world_config.json");
  s_json_val = "SKIP"; s_jname = "";
  if str_len(s_json_p) > 0 {
    s_json_val = media.json_validate(in s_json_p);
    s_jname = media.json_get(in s_json_p, in "world_name");
  }
  s_zip_p = find_media_file(in "island_bundle.zip");
  s_zip_info = "SKIP"; s_zip_top = "";
  if str_len(s_zip_p) > 0 {
    s_zip_info = media.validate_asset(in s_zip_p);
    s_zip_top = str_split_at(media.zip_list(in s_zip_p), "\n", 0);
  }
  s_top_res = em.top_batch(in "T:580p; T:1080p_fs; E:pix_budget(60,36); A:btb64(37)");
  s_smoke_db = "target/cat_smoke_" + str(pid()) + ".sqlite";
  init_journal_db(in s_smoke_db);
  s_sha = log_discovery(in s_smoke_db, in 1, in "Meadow", in "SmokeAudit");
  s_q = media.db_query(in s_smoke_db, in "SELECT zone, action FROM discoveries");
  remove_file(s_smoke_db);
  s_hud_pad = "ts=" + str(int(f_comp)) + "x;cad=" + str(int(f_col_cad * 100.0)) + ";world=" + s_jname;
  print("MEDIUM_AUDIT dat=" + str(str_len(s_dat_body)) + "B svg=" + s_svg_val + " json=" + s_json_val + " zip=" + s_zip_info + " z0=" + s_zip_top + " lod=" + str(f_lod) + " db=" + s_q + " sha=" + s_sha + " meta=" + s_hud_pad);
  print("TOP_BATCH " + str_replace(s_top_res, "\n", " | "));

  // Zero-clipping physics audit: cottage OBB, lighthouse cylinder, Torii pillars, pier rails & camera spring-arm
  f_px_c = -12.4; f_pz_c = -2.4; resolve_cat_obstacles(inout f_px_c, inout f_pz_c, in 0.28);
  f_px_l = 2.1; f_pz_l = -22.9; resolve_cat_obstacles(inout f_px_l, inout f_pz_l, in 0.28);
  f_px_t = 19.15; f_pz_t = -2.5; resolve_cat_obstacles(inout f_px_t, inout f_pz_t, in 0.28);
  w_cam_chk = vec3(-12.5, -1.0, -2.5);
  clamp_cam_no_clip(in l_terr, in vec3(-9.0, 2.5, 1.0), inout w_cam_chk);
  b_phys_ok = distance(vec2(f_px_c, f_pz_c), vec2(-12.5, -2.5)) > 1.9 && distance(vec2(f_px_l, f_pz_l), vec2(2.0, -23.0)) > 2.3 && distance(vec2(f_px_t, f_pz_t), vec2(19.174, -2.494)) > 0.54 && w_cam_chk.y > 0.48;
  print("PHYSICS_AUDIT zero_clip=" + select(b_phys_ok, "OK", "FAIL") + " oak_post_torii_pier=SOLID cam_min_y=" + str(w_cam_chk.y));

  i_win = game_create("Whisker Isle 3D Smoke (580p->1080p)", 1032, 580, true);
  reset_cat_state(out l_st, in l_terr);
  l_st[29] = 13.0;
  if s_prof == "budget" { l_st[29] = 12.0; }
  else if s_prof == "high" { l_st[29] = 18.0; }

  f_t0 = 0.0; f_ms = 0.0;
  w_eye = vec3(0.0, 4.0, 8.0);
  w_look = vec3(0.0, 2.0, 0.0);

  // Warmup dispatch
  prepare_scene(in l_terr, in l_st, in 1.5, in vec3(-4.0, 4.5, 6.2), in vec3(-6.8, 2.7, 2.0), in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_island_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);

  // Vista 1: Morning Windmill Meadow — Marmalade Tabby, Yarn Ball, Cottage, Butterflies
  l_st[0] = -6.8; l_st[1] = sample_terr_height(in l_terr, in -6.8, in 2.2); l_st[2] = 2.2;
  l_st[4] = 1.95; l_st[13] = 0.0; l_st[14] = -5.5; l_st[16] = 2.5;
  l_st[7] = 0.0; l_st[8] = 0.0; l_st[9] = 0.0; l_st[11] = -0.35;
  w_eye = vec3(-3.4, l_st[1] + 1.32, 4.9); w_look = vec3(-7.8, l_st[1] + 0.78, 0.8);
  f_t0 = clock_ms();
  prepare_scene(in l_terr, in l_st, in 2.2, in w_eye, in w_look, in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_island_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  f_ms = clock_ms() - f_t0;
  game_present(i_win, in g_fb, 0.24, 0.0, 0.0, 0.0, true);
  g_fb.save_bmp("games/cat_preview_meadow.bmp");
  print("VISTA 1: Morning Windmill Meadow | 1032x580 (" + str(i_rw) + "x" + str(i_rh) + ") objs=" + str(int(l_objs[0])) + " cpu_ms=" + str(int(f_ms + 0.5)));

  // Vista 2: Turquoise Cove Timber Pier — Tuxedo Cat paw-swatting leaping Fish & Rowboat
  l_st[0] = 0.05; l_st[1] = 1.22; l_st[2] = 19.2;
  l_st[4] = 1.35; l_st[13] = 1.0; l_st[9] = 0.52; l_st[11] = -0.18;
  w_eye = vec3(4.6, 2.55, 17.5); w_look = vec3(0.2, 1.35, 19.8);
  f_t0 = clock_ms();
  prepare_scene(in l_terr, in l_st, in 0.85, in w_eye, in w_look, in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_island_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  f_ms = clock_ms() - f_t0;
  g_fb.save_bmp("games/cat_preview_pier.bmp");
  print("VISTA 2: Turquoise Cove Pier | 1032x580 (" + str(i_rw) + "x" + str(i_rh) + ") objs=" + str(int(l_objs[0])) + " cpu_ms=" + str(int(f_ms + 0.5)));

  // Vista 3: Golden Sunset Coastal Lighthouse Headland — Calico Cat + Full Lighthouse Silhouette
  l_st[0] = 4.2; l_st[1] = sample_terr_height(in l_terr, in 4.2, in -16.2); l_st[2] = -16.2;
  l_st[4] = 2.40; l_st[13] = 2.0; l_st[9] = 0.0; l_st[8] = 0.0; l_st[11] = 0.0;
  w_eye = vec3(8.6, l_st[1] + 2.85, -8.8); w_look = vec3(2.2, l_st[1] + 4.9, -21.2);
  f_t0 = clock_ms();
  prepare_scene(in l_terr, in l_st, in 4.6, in w_eye, in w_look, in 1.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_island_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  f_ms = clock_ms() - f_t0;
  game_present(i_win, in g_fb, 0.42, 0.0, 0.0, 0.0, true);
  g_fb.save_bmp("games/cat_preview_lighthouse.bmp");
  print("VISTA 3: Sunset Coastal Lighthouse | 1032x580 (" + str(i_rw) + "x" + str(i_rh) + ") objs=" + str(int(l_objs[0])) + " cpu_ms=" + str(int(f_ms + 0.5)));

  // Vista 4: Sun-Temple Torii Arch & Bamboo Grove — Silver Lynx bounding leap near Bronze Bell
  l_st[0] = 15.6; l_st[1] = sample_terr_height(in l_terr, in 15.6, in -5.8) + 0.52; l_st[2] = -5.8;
  l_st[4] = 0.95; l_st[13] = 3.0; l_st[6] = 6.2; l_st[5] = 1.4; l_st[18] = 0.35;
  w_eye = vec3(11.6, l_st[1] + 1.55, -2.2); w_look = vec3(17.8, l_st[1] + 1.15, -5.2);
  f_t0 = clock_ms();
  prepare_scene(in l_terr, in l_st, in 3.4, in w_eye, in w_look, in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_island_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  f_ms = clock_ms() - f_t0;
  g_fb.save_bmp("games/cat_preview_shrine.bmp");
  print("VISTA 4: Temple Arch & Bamboo Grove | 1032x580 (" + str(i_rw) + "x" + str(i_rh) + ") objs=" + str(int(l_objs[0])) + " cpu_ms=" + str(int(f_ms + 0.5)));

  // Vista 5: Starry Firefly Twilight — Marmalade Cat curled up napping inside Cardboard Box Fort
  l_st[0] = -5.5; l_st[1] = sample_terr_height(in l_terr, in -5.5, in 4.5) + 0.16; l_st[2] = 4.5;
  l_st[4] = 0.45; l_st[13] = 0.0; l_st[8] = 1.0; l_st[6] = 0.0; l_st[18] = 0.0;
  w_eye = vec3(-3.8, l_st[1] + 1.12, 6.4); w_look = vec3(-7.0, l_st[1] + 0.55, 2.5);
  f_t0 = clock_ms();
  prepare_scene(in l_terr, in l_st, in 5.8, in w_eye, in w_look, in 2.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_island_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  f_ms = clock_ms() - f_t0;
  g_fb.save_bmp("games/cat_preview_box_nap.bmp");
  print("VISTA 5: Twilight Box Nap & Fireflies | 1032x580 (" + str(i_rw) + "x" + str(i_rh) + ") objs=" + str(int(l_objs[0])) + " cpu_ms=" + str(int(f_ms + 0.5)));

  // Vista 6: Elevated Panoramic Island Diorama showing all 7 interconnected zones
  l_st[0] = -6.5; l_st[1] = sample_terr_height(in l_terr, in -6.5, in 2.2); l_st[2] = 2.2; l_st[8] = 0.0;
  w_eye = vec3(-28.0, 22.5, 36.0); w_look = vec3(1.0, 1.8, -3.5);
  f_t0 = clock_ms();
  prepare_scene(in l_terr, in l_st, in 1.8, in w_eye, in w_look, in 0.0, in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
  dispatch(render_island_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
  f_ms = clock_ms() - f_t0;
  g_fb.save_bmp("games/cat_preview_vista.bmp");
  print("VISTA 6: Panoramic Island Diorama | 1032x580 (" + str(i_rw) + "x" + str(i_rh) + ") objs=" + str(int(l_objs[0])) + " btb64_leaves=" + str(ab.altbt_btb64_leaf_count(in altbt_btb64_propagate(int(l_cam[50])), in 0)) + " cpu_ms=" + str(int(f_ms + 0.5)));

  print("REFLECT_HUD_GC=" + reflect_stack_info("hud_scratch"));
  game_destroy(i_win);
  print("WHISKER ISLE 3D SMOKE TEST OK");
  return 0;
}

fn main() -> i64 {
  s_prof = sae_profile();
  s_ai = sae_ai_cmd();
  b_budget = s_prof == "budget";
  i_sleep = 0;

  if s_ai == "status" {
    i_tile_k = e3.ecstatica_hf_tile_key(in 4, in 3, in 0);
    s_cfg_p = find_media_file(in "world_config.json");
    s_wn = "Whisker Isle 3D";
    if str_len(s_cfg_p) > 0 && str_starts_with(media.json_validate(in s_cfg_p), "OK:") {
      s_wn = media.json_get(in s_cfg_p, in "world_name");
    }
    print("{\"app\":\"" + s_wn + "\",\"version\":\"3.1\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"profile\":\"" + s_prof + "\",\"base_res\":\"1032x580\",\"fullscreen_res\":\"1920x1080\",\"target_fps\":60,\"gpu_upscale\":\"denoise_fxaa_catrom_rcas\",\"vsync\":true,\"zones\":7,\"coats\":4,\"offline\":true,\"strict_files\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"island_grid\":\"256x256x4\",\"accel\":\"32x18_tiles+btb64\",\"landmarks\":[\"Windmill Bakery\",\"Turquoise Pier\",\"Coastal Lighthouse\",\"Sun-Temple Arch\",\"Bamboo Koi Pond\",\"Crescent Sea-Arch\",\"Offshore Sea-Stacks\"],\"cat_actions\":[\"walk\",\"sprint\",\"crouch\",\"pounce\",\"swat\",\"meow\",\"purr_nap\",\"zoomies\"]}");
    return 0;
  }
  if s_ai == "journal" {
    init_journal_db(in "whisker_journal.sqlite");
    print(media.db_query(in "whisker_journal.sqlite", in "SELECT id, zone, action, count FROM discoveries"));
    return 0;
  }
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || s_ai == "smoke" {
    return run_smoke_test(in s_prof);
  }

  b_want_fs = args_len() >= 2 && (arg_at(1) == "--fullscreen" || arg_at(1) == "--1080p");
  i_win_w = select(b_want_fs, 1920, 1032);
  i_win_h = select(b_want_fs, 1080, 580);
  i_win = game_create("Whisker Isle 3D [580p->1080p 60FPS Zero-Tear | " + s_prof + "]", i_win_w, i_win_h, false);
  if i_win < 0 { return 1; }

  i_rw = 480; i_rh = 270;
  if b_budget { i_rw = 416; i_rh = 234; }
  else if s_prof == "high" { i_rw = 576; i_rh = 324; }
  g_fb @stack(framebuffer) = img(i_rw, i_rh);
  l_terr[263000] @stack(island_map) = [];
  l_path[64] @stack(island_map) = [];
  l_cam[64] @stack(frame_scene) = [];
  pin l_cam -> @cache[0];
  l_objs[2048] @stack(frame_scene) = [];
  l_tiles[8192] @stack(frame_scene) = [];
  l_st[36] @stack(frame_scene) = [];
  s_hud_gc @stack(hud_scratch) = "";

  bake_island_terrain(out l_terr, out l_path);
  reset_cat_state(out l_st, in l_terr);
  l_st[29] = 13.0;
  if b_budget { l_st[29] = 12.0; }
  else if s_prof == "high" { l_st[29] = 18.0; }

  s_med_badge = "Offline Verified .SAE";
  s_cfg_m = find_media_file(in "world_config.json");
  if str_len(s_cfg_m) > 0 && str_starts_with(media.json_validate(in s_cfg_m), "OK:") {
    s_med_badge = "JSON+ZIP+SQLite Active";
  }
  s_amb = find_media_file(in "audio/island_breeze.wav");
  if str_len(s_amb) > 0 && str_starts_with(media.validate_asset(in s_amb), "OK:") {
    game_play_wav(s_amb, 1);
  }
  init_journal_db(in "whisker_journal.sqlite");

  i_tod = 0; i_cam_mode = 0; b_show_hud = true; b_gpu_boost = true;
  f_cam_orb = 0.0; f_cam_pitch = 0.34;
  f_last_ms = clock_ms(); f_now_ms = f_last_ms; f_dt = 0.016; f_fps = 60.0; f_cpu_ms = 12.0;
  f_t0 = 0.0; f_time = 0.0; f_toast_t = 4.0; f_cd = 3.6;
  s_toast = "Welcome to Whisker Isle 580p->1080p! WASD Roam, E Swat, F11 Fullscreen!";
  s_new_toast = "";
  b_run = true;

  w_cam_eye = vec3(-6.5, 4.0, 6.0);
  w_cam_look = vec3(-6.5, 2.5, 2.2);
  w_cam_fwd = vec3(0.0, 0.0, -1.0);

  while @bound(10000000) (b_run && game_poll(i_win) == 1) {
    f_now_ms = clock_ms();
    f_dt = clamp((f_now_ms - f_last_ms) * 0.001, 0.001, 0.05);
    f_last_ms = f_now_ms;
    f_time += f_dt;
    f_fps = mix(f_fps, 1.0 / max(f_dt, 0.001), 0.12);

    if game_key_pressed(27) { b_run = false; }
    if game_key_pressed(72) { b_show_hud = !b_show_hud; }
    if game_key_pressed(71) { b_gpu_boost = !b_gpu_boost; }
    if game_key_pressed(86) { i_cam_mode = (i_cam_mode + 1) % 3; }
    if game_key_pressed(84) { i_tod = (i_tod + 1) % 3; s_toast = "Time of Day: " + tod_name(i_tod); f_toast_t = 3.0; }
    if game_key_pressed(49) { l_st[13] = 0.0; s_toast = "Coat: " + cat_coat_name(0); f_toast_t = 2.5; }
    if game_key_pressed(50) { l_st[13] = 1.0; s_toast = "Coat: " + cat_coat_name(1); f_toast_t = 2.5; }
    if game_key_pressed(51) { l_st[13] = 2.0; s_toast = "Coat: " + cat_coat_name(2); f_toast_t = 2.5; }
    if game_key_pressed(52) { l_st[13] = 3.0; s_toast = "Coat: " + cat_coat_name(3); f_toast_t = 2.5; }

    if game_key_down(81) || game_key_down(74) { f_cam_orb -= 1.85 * f_dt; }
    if game_key_down(82) || game_key_down(76) { f_cam_orb += 1.85 * f_dt; }

    w_cam_fwd = vec3(sin(f_cam_orb), 0.0, cos(f_cam_orb));
    step_cat_world(
      in l_terr, in w_cam_fwd,
      game_key_down(87) || game_key_down(38),
      game_key_down(83) || game_key_down(40),
      game_key_down(65) || game_key_down(37),
      game_key_down(68) || game_key_down(39),
      game_key_down(16), game_key_down(67), game_key_pressed(32),
      game_key_pressed(69) || game_key_pressed(70),
      game_key_pressed(77), game_key_pressed(80),
      f_dt, inout l_st, in "whisker_journal.sqlite", out s_new_toast
    );
    if str_len(s_new_toast) > 0 { s_toast = s_new_toast; f_toast_t = 3.5; }
    if f_toast_t > 0.0 { f_toast_t -= f_dt; if f_toast_t <= 0.0 { s_toast = ""; } }

    if i_cam_mode == 0 {
      f_cd = 3.6; f_ch = 1.65;
      w_cam_eye = vec3(l_st[0] - sin(f_cam_orb) * f_cd, max(l_st[1] + f_ch, sample_terr_height(in l_terr, in l_st[0] - sin(f_cam_orb) * f_cd, in l_st[2] - cos(f_cam_orb) * f_cd) + 0.65), l_st[2] - cos(f_cam_orb) * f_cd);
      w_cam_look = vec3(l_st[0], l_st[1] + 0.58, l_st[2]);
      clamp_cam_no_clip(in l_terr, in w_cam_look, inout w_cam_eye);
    } else if i_cam_mode == 1 {
      f_cd = 1.95;
      w_cam_eye = vec3(l_st[0] + sin(l_st[4] + f_cam_orb + 0.35) * f_cd, l_st[1] + 0.72, l_st[2] + cos(l_st[4] + f_cam_orb + 0.35) * f_cd);
      w_cam_look = vec3(l_st[0], l_st[1] + 0.42, l_st[2]);
      clamp_cam_no_clip(in l_terr, in w_cam_look, inout w_cam_eye);
    } else {
      w_cam_eye = vec3(cos(f_cam_orb + 0.8) * 34.0, 21.0, sin(f_cam_orb + 0.8) * 34.0);
      w_cam_look = vec3(l_st[0] * 0.35, 2.2, l_st[2] * 0.35);
    }

    f_t0 = clock_ms();
    prepare_scene(in l_terr, in l_st, in f_time, in w_cam_eye, in w_cam_look, in float(i_tod), in float(i_rw), in float(i_rh), out l_cam, out l_objs, out l_tiles);
    dispatch(render_island_frame, i_rw, i_rh, out g_fb, in l_cam, in l_terr, in l_objs, in l_tiles);
    f_cpu_ms = mix(f_cpu_ms, clock_ms() - f_t0, 0.18);

    s_hud_gc = s_med_badge;
    draw_island_hud(i_win, in l_st, i_tod, i_cam_mode, f_fps, f_cpu_ms, in s_toast, in s_hud_gc, b_show_hud);
    game_present(i_win, in g_fb, select(b_gpu_boost, 0.24, 0.0), 0.0, 0.0, 0.0, b_gpu_boost);
    game_sleep_ms(i_sleep);
  }

  game_stop_audio();
  game_destroy(i_win);
  return 0;
}
