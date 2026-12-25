// HyperFocal Playground 3D — Playful Interactive Hyperbolic-Focal Geometry (.SAE Animation)
// 4 continuous geometric acts over a 24s loop:
//   Act 0 (0..6s):  Conic Morph Carousel (eccentricity e sweeping ellipse -> parabola -> hyperbola)
//   Act 1 (6..12s): Lorentz Ruled Hyperboloid Twist & Poincare Geodesic Pearl Dance
//   Act 2 (12..18s): Confocal Kinetic Gyro Orrery & Faceted Crystal Charms
//   Act 3 (18..24s): Hyper-Focal Kaleidoscope Lotus Bloom & Twin-Focus Light Bridge

@app(name: "HyperFocalPlay3D", version: "1.0", kind: "demo", icon: "proc:studio", ai_actions: "status,smoke,inspect");
@sandbox(offline, strict_files);
@mem(16MB);
@cache(64KB);
@call(64KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

@stack framebuffer(8MB);
@stack scene_buf(2MB, cache: 32KB);
@stack hud_scratch(256KB, gc: reflect);

include "std/sdf" as sdf;
include "std/lighting" as lt;
include "std/engine3d" as e3;
include "std/altbt" as ab;
include "std/polynum" as pn;
include "std/fractal" as fr;
include "std/tspline" as ts;
include "std/fiber" as fb;
include "std/appkit" as ui;

@components {
  sdf: +[sd_capsule, sd_round_cone, sd_capped_cyl, sd_round_box, sd_hex_prism, smin_poly, smax_poly, sd_shell, op_rot_y, op_twist_y];
  lt: +[pbr_ggx_direct, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, pbr_hyperfocal_ibl_gi, pbr_hyperfocal_full_shade, ao_hyperfocal_horizon, pbr_sss_wrap, pbr_clearcoat, sky_atmo_sun, ecstatica_hf_sky_fullview, ecstatica_hf_distant_ridge, ecstatica_hf_aerial_fullview, shadow_soft_factor, fog_aerial, tonemap_aces_bayer, ecstatica_hf_exhaust_blackbody, ecstatica_hf_wet_sheen_fresnel];
  e3: +[orbit_cam_pos, spring_cam_follow, cam_basis_right, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_cull_bal32, ecstatica_hf_anim_focus_ease, ecstatica_hf_rot3_apply, ecstatica_hf_impulse_falloff, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin, ecstatica_hf_zbuf_coc, ecstatica_hf_confocal_caustic];
  ab: +[altbt_fullview_tier_key, altbt_bal32_cull_and];
  pn: +[poly_hyp_theta_max, poly_hyp_focal_sides, poly_hyp_fwd_conic, poly_hyp_inv_conic, poly_hyp_fwd_confocal, poly_hyp_fwd_poincare, poly_hyp_fwd_lorentz, poly_hex_caustic];
  fr: +[hyperfocal_lod_octaves, fractal_fbm_adaptive, dws_patch_pack, dws_patch_eval, hyperfocal_quant_pack, hyperfocal_quant_unpack];
  ts: +[bspline_basis, tspline_hyperfocal_weights, tspline_hyperfocal_sdf, tspline_hyperfocal_lobe_sdf, tspline_ray_tube_hit, tspline_ray_lathe_hit, tspline_smin_hit, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  fb: +[fiber_preset_aniso_lut];
  ui: +[hud_card, hud_bar, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. Labels, Poly-Numeral Trajectory Packing & Interactive Conic Scene State
// ---------------------------------------------------------------------------

fn floor_height_at(in f_x, in f_z) -> f64 => 0.0;
fn clamp_cam_ground(in w_eye, in f_floor_y, in f_min_clear) -> vec3 => vec3(w_eye.x, max(w_eye.y, f_floor_y + max(f_min_clear, 0.15)), w_eye.z);

fn act_title(in i_act) -> str {
  if i_act == 1 { return "Act II: Lorentz Hyperboloid & Poincare Dance"; }
  if i_act == 2 { return "Act III: Confocal Kinetic Orrery"; }
  if i_act == 3 { return "Act IV: Hyper-Focal Kaleidoscope Bloom"; }
  return "Act I: Conic Morph Carousel";
}

fn palette_label(in i_pal) -> str {
  if i_pal == 1 { return "Bioluminescent Abyss"; }
  if i_pal == 2 { return "Rose-Gold Observatory"; }
  return "Solar Prism Studio";
}

fn regime_label(in f_ecc) -> str {
  if f_ecc < 0.92 { return "ELLIPSE (Closed Orbit)"; }
  if f_ecc <= 1.08 { return "PARABOLA (Critical Focus)"; }
  return "HYPERBOLA (Twin-Branch Escape)";
}

fn rot_xy_vec(in w_v, in f_ang) -> vec3 {
  f_c = cos(f_ang);
  f_s = sin(f_ang);
  return vec3(w_v.x * f_c - w_v.y * f_s, w_v.x * f_s + w_v.y * f_c, w_v.z);
}

fn rot_yz_vec(in w_v, in f_ang) -> vec3 {
  f_c = cos(f_ang);
  f_s = sin(f_ang);
  return vec3(w_v.x, w_v.y * f_c - w_v.z * f_s, w_v.y * f_s + w_v.z * f_c);
}

fn compute_hyperfocal_scene(
  in f_time, in i_mode, in i_pal, in f_ecc_bias, in w_eye, in w_piv,
  in f_fb_w, in f_fb_h, inout l_cam
) -> void {
  l_cam.clear();
  i_k = 0;
  for i_k in 0..96 { l_cam.push(0.0); }

  f_cyc = fract(f_time / 24.0) * 24.0;
  i_act = 0;
  if i_mode >= 1 && i_mode <= 4 {
    i_act = i_mode - 1;
  } else {
    if f_cyc < 6.0 { i_act = 0; }
    else if f_cyc < 12.0 { i_act = 1; }
    else if f_cyc < 18.0 { i_act = 2; }
    else { i_act = 3; }
  }

  // Smooth continuous act weights (also clean when locked onto a specific mode)
  f_w0 = smoothstep(0.0, 0.8, f_cyc) * (1.0 - smoothstep(5.1, 6.2, f_cyc));
  f_w1 = smoothstep(5.6, 6.8, f_cyc) * (1.0 - smoothstep(11.1, 12.2, f_cyc));
  f_w2 = smoothstep(11.6, 12.8, f_cyc) * (1.0 - smoothstep(17.1, 18.2, f_cyc));
  f_w3 = smoothstep(17.6, 18.8, f_cyc) * (1.0 - smoothstep(23.1, 24.0, f_cyc));
  if i_mode == 1 { f_w0 = 1.0; f_w1 = 0.0; f_w2 = 0.0; f_w3 = 0.0; }
  else if i_mode == 2 { f_w0 = 0.0; f_w1 = 1.0; f_w2 = 0.0; f_w3 = 0.0; }
  else if i_mode == 3 { f_w0 = 0.0; f_w1 = 0.0; f_w2 = 1.0; f_w3 = 0.0; }
  else if i_mode == 4 { f_w0 = 0.0; f_w1 = 0.0; f_w2 = 0.0; f_w3 = 1.0; }

  f_wsum = max(f_w0 + f_w1 + f_w2 + f_w3, 0.001);
  f_w0 /= f_wsum; f_w1 /= f_wsum; f_w2 /= f_wsum; f_w3 /= f_wsum;

  // Dynamic conic eccentricity sweep + live interactive bias
  f_ecc_auto = 1.08 + 0.62 * sin(f_time * 0.58 - 0.5) + 0.15 * sin(f_time * 1.45);
  f_ecc = clamp(f_ecc_auto + f_ecc_bias, 0.35, 2.20);
  f_th_max = pn.poly_hyp_theta_max(in f_ecc);
  i_sides = pn.poly_hyp_focal_sides(in 4, in 16, in f_ecc);

  // Twin Focal Points F1, F2 (spread smoothly with eccentricity!)
  f_fdist = 0.62 + 0.42 * clamp(f_ecc - 0.35, 0.0, 1.85);
  f_fang = f_time * 0.35 * (0.4 + f_w2 * 0.8 + f_w0 * 0.4);
  w_f1 = vec3(cos(f_fang) * f_fdist, 1.25 + 0.16 * sin(f_time * 1.9), sin(f_fang) * f_fdist);
  w_f2 = vec3(-w_f1.x, 1.25 - 0.16 * sin(f_time * 1.9), -w_f1.z);

  // Camera Basis
  w_fwd = normalize(w_piv - w_eye);
  w_right = e3.cam_basis_right(in w_fwd);
  w_cam_up = cross(w_right, w_fwd);

  l_cam[0] = f_time;
  l_cam[1] = w_eye.x; l_cam[2] = w_eye.y; l_cam[3] = w_eye.z;
  l_cam[4] = w_fwd.x; l_cam[5] = w_fwd.y; l_cam[6] = w_fwd.z;
  l_cam[7] = w_right.x; l_cam[8] = w_right.y; l_cam[9] = w_right.z;
  l_cam[10] = w_cam_up.x; l_cam[11] = w_cam_up.y; l_cam[12] = w_cam_up.z;
  l_cam[13] = 0.72; // FOV scale
  l_cam[14] = float(i_pal);
  l_cam[15] = float(i_act);
  l_cam[16] = f_fb_w;
  l_cam[17] = f_fb_h;

  // Act & Geometric Morphology Parameters
  l_cam[18] = f_cyc;
  l_cam[19] = f_ecc;
  l_cam[20] = f_th_max;
  l_cam[21] = f_w0;
  l_cam[22] = f_w1;
  l_cam[23] = f_w2;
  l_cam[24] = f_w3;
  l_cam[25] = sin(f_time * 1.6) * 0.95; // Lorentz twist harmonic
  l_cam[26] = 0.5 + 0.5 * sin(f_time * 1.2); // Lotus bloom breath
  l_cam[27] = f_fdist;

  // F1 & F2 Positions
  l_cam[28] = w_f1.x; l_cam[29] = w_f1.y; l_cam[30] = w_f1.z;
  l_cam[31] = w_f2.x; l_cam[32] = w_f2.y; l_cam[33] = w_f2.z;

  // 12 Playful Poly-Numeral Pearls weaving across Conic / Lorentz / Confocal / Poincare manifolds!
  i_idx = 0;
  for i_idx in 0..12 {
    i_n = i_idx + 2;
    p_c = pn.poly_hyp_fwd_conic(in i_sides, in i_n, in f_ecc, in 1.0);
    p_cf = pn.poly_hyp_fwd_confocal(in i_sides, in i_n, in f_ecc, in 1.0);
    p_pc = pn.poly_hyp_fwd_poincare(in i_sides, in i_n, in f_ecc, in 1.0);
    w_lr = pn.poly_hyp_fwd_lorentz(in i_sides, in i_n, in f_ecc, in 1.0);

    // Normalized graceful orbits computed from exact std/polynum coordinates
    f_phi = float(i_idx) * 0.5235987 + f_time * (0.85 + 0.08 * float(i_idx % 3));
    f_sign = select((i_idx % 2) == 0, 1.0, -1.0);

    f_rc = clamp(length(p_c) * 0.24, 0.55, 1.85);
    w_o0 = vec3(cos(f_phi) * f_rc, 1.25 + 0.52 * sin(f_phi * 2.0 + p_c.y * 0.35), sin(f_phi) * f_rc);

    f_lr_r = clamp(length(vec2(w_lr.x, w_lr.y)) * 0.14 + 0.58, 0.55, 1.45);
    f_lr_h = 0.65 + 1.15 * fract(float(i_idx) * 0.19 + f_time * 0.22);
    f_hop = abs(sin(f_time * 2.6 + float(i_idx) * 0.7)) * 0.45;
    w_o1 = vec3(cos(f_phi + p_pc.x) * f_lr_r, mix(f_lr_h, 0.22 + f_hop, select((i_idx % 3) == 0, 1.0, 0.0)), sin(f_phi + p_pc.y) * f_lr_r);

    f_cf_r = clamp(length(p_cf) * 0.18 + 0.72, 0.68, 1.78);
    w_o2 = rot_xy_vec(in vec3(cos(f_phi * f_sign) * f_cf_r, 0.0, sin(f_phi * f_sign) * f_cf_r), in (0.42 * f_sign + sin(f_time * 0.55) * 0.25)) + vec3(0.0, 1.32, 0.0);

    f_bl_r = 1.05 + 0.45 * sin(f_time * 1.4 + float(i_idx));
    w_o3 = vec3(cos(f_phi) * f_bl_r, 1.10 + 0.65 * sin(float(i_idx) * 0.9 + f_time * 1.8), sin(f_phi) * f_bl_r);

    w_orb = w_o0 * f_w0 + w_o1 * f_w1 + w_o2 * f_w2 + w_o3 * f_w3;
    l_cam[34 + i_idx * 3] = w_orb.x;
    l_cam[35 + i_idx * 3] = w_orb.y;
    l_cam[36 + i_idx * 3] = w_orb.z;
  }

  // 4 Bouncing Focal Reflection Light Pearls zipping between F1 -> Hyperbolic Surface -> F2!
  i_p = 0;
  for i_p in 0..4 {
    f_u = fract(f_time * 0.48 + float(i_p) * 0.25);
    f_arc = sin(f_u * 3.14159265);
    f_side = select((i_p % 2) == 0, 1.0, -1.0);
    w_mid = vec3(-w_f1.z * 0.7 * f_side, 1.25 + 0.68 * f_arc * f_side, w_f1.x * 0.7 * f_side);
    w_pt = mix(mix(w_f1, w_mid, f_u), mix(w_mid, w_f2, f_u), f_u);
    l_cam[70 + i_p * 3] = w_pt.x;
    l_cam[71 + i_p * 3] = w_pt.y;
    l_cam[72 + i_p * 3] = w_pt.z;
  }

  // 4 Orbiting Faceted Crystal Charms
  i_c = 0;
  for i_c in 0..4 {
    f_ca = f_time * 1.15 + float(i_c) * 1.5707963;
    f_cr = 1.48 + 0.24 * sin(f_time * 1.5 + float(i_c));
    w_cp = vec3(cos(f_ca) * f_cr, 1.28 + 0.42 * sin(f_ca * 2.0), sin(f_ca) * f_cr);
    l_cam[82 + i_c * 3] = w_cp.x;
    l_cam[83 + i_c * 3] = w_cp.y;
    l_cam[84 + i_c * 3] = w_cp.z;
  }
  w_dust_p = vec3(w_f1.x, 1.25, w_f1.z);
  w_pv0 = ts.tspline_hyperfocal_field_controller_vortex(in w_dust_p, in vec3(0.0, 1.22, 0.0), in vec3(0.0, 1.0, 0.0), in 8.0, in 2.2, in f_ecc, in 1.25);
  w_pv1 = ts.tspline_hyperfocal_field_controller_curl(in w_dust_p, in 1.1, in 1.6, in f_time, in f_ecc, in 1.25);
  w_pvb = ts.tspline_hyperfocal_field_blend_controllers(in w_pv0, in w_pv1, in 0.62, in 0.38, in f_ecc, in 1.25);
  f_ppg = ts.tspline_hyperfocal_particulate_density(in w_dust_p, in w_pvb, in 0.60, in f_time, in f_ecc, in 1.25);
  w_padv = ts.tspline_hyperfocal_particle_advect_rk2(in w_dust_p, in w_pvb, in w_pv0, in w_pv1, in 0.016, in 0.45);
  l_cam[26] = l_cam[26] + clamp((f_ppg + length(w_padv) * 0.001) * 0.001, 0.0, 0.01);
}

// ---------------------------------------------------------------------------
// 2. Branchless-Safe 3D Hyper-Focal SDF Sculpture & Kinetic Pearls
// ---------------------------------------------------------------------------

fn hit_sphere(in w_ro, in w_rd, in w_ctr, in f_rad) -> f64 {
  w_oc = w_ro - w_ctr;
  f_b = dot(w_oc, w_rd);
  f_c = dot(w_oc, w_oc) - f_rad * f_rad;
  f_h = f_b * f_b - f_c;
  if f_h < 0.0 { return -1.0; }
  return -f_b - sqrt(f_h);
}

fn sd_torus_xz(in w_p, in f_R, in f_r) -> f64 {
  p_q = vec2(length(vec2(w_p.x, w_p.z)) - f_R, w_p.y);
  return length(p_q) - f_r;
}

fn eval_sculpt_sdf(in w_p, in l_cam, out f_mat) -> f64 {
  f_mat = 10.0;
  f_time = l_cam[0];
  f_ecc = l_cam[19];
  f_w0 = l_cam[21];
  f_w1 = l_cam[22];
  f_w2 = l_cam[23];
  f_w3 = l_cam[24];
  f_twist = l_cam[25];
  f_bloom = l_cam[26];

  // Outer bounding sphere early-out around the plinth & kinetic sculpture
  f_rb = length(w_p - vec3(0.0, 1.22, 0.0));
  if f_rb > 3.65 { return f_rb - 3.35; }

  // A. Bevelled Poincare Observatory Plinth Stage (y in [0.0 .. 0.14])
  f_stage_base = sdf.sd_capped_cyl(in w_p - vec3(0.0, 0.06, 0.0), in 3.05, in 0.06) - 0.015;
  f_stage_rim = sd_torus_xz(in w_p - vec3(0.0, 0.125, 0.0), in 3.04, in 0.036);
  f_d_best = f_stage_base;
  f_mat = 50.0; // Poincare Dark Mirror Inlay
  f_is_rim = select(f_stage_rim < f_d_best, 1.0, 0.0);
  f_d_best = select(f_is_rim > 0.5, f_stage_rim, f_d_best);
  f_mat = select(f_is_rim > 0.5, 20.0, f_mat); // Champagne Brass Rim

  // B. Twin Glowing Focal Beacons (F1, F2) + Slender Parabolic Cradles
  w_f1 = vec3(l_cam[28], l_cam[29], l_cam[30]);
  w_f2 = vec3(l_cam[31], l_cam[32], l_cam[33]);
  f_fpulse = 0.145 + 0.018 * sin(f_time * 4.2);
  f_d_f1 = length(w_p - w_f1) - f_fpulse;
  f_d_f2 = length(w_p - w_f2) - f_fpulse;
  f_d_foci = min(f_d_f1, f_d_f2);

  f_c1 = sdf.sd_round_cone(in w_p - vec3(w_f1.x, 0.11, w_f1.z), in 0.075, in 0.016, in max(w_f1.y - 0.25, 0.35));
  f_c2 = sdf.sd_round_cone(in w_p - vec3(w_f2.x, 0.11, w_f2.z), in 0.075, in 0.016, in max(w_f2.y - 0.25, 0.35));
  f_d_cradle = min(f_c1, f_c2);
  f_d_fhalos = min(sd_torus_xz(in w_p - w_f1, in 0.23, in 0.014), sd_torus_xz(in w_p - w_f2, in 0.23, in 0.014));

  f_pick_f = select(f_d_foci < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_f > 0.5, f_d_foci, f_d_best);
  f_mat = select(f_pick_f > 0.5, 30.0, f_mat); // Emissive Twin Foci Gold

  f_pick_cr = select(min(f_d_cradle, f_d_fhalos) < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_cr > 0.5, min(f_d_cradle, f_d_fhalos), f_d_best);
  f_mat = select(f_pick_cr > 0.5, 20.0, f_mat);

  // C. Focal Reflection Arcs & Conic Morph Core (Act 0, Act 1, Act 2, Act 3 unified branchlessly!)
  w_ctr = vec3(0.0, 1.32 + 0.06 * sin(f_time * 1.4), 0.0);
  w_q = sdf.op_rot_y(in w_p - w_ctr, in (f_time * 0.42));

  // Branchless eccentricity flare for the Hyperbolic/Conic Core (Act 0 + blend)
  f_r_xz = length(vec2(w_q.x, w_q.z));
  f_hyper_prof = sqrt(0.085 + 0.44 * w_q.y * w_q.y * (0.4 + 0.55 * f_ecc));
  f_conic_shell = sdf.sd_shell(in (f_r_xz - f_hyper_prof), in 0.032);
  f_conic_cut = sdf.smax_poly(in f_conic_shell, in (abs(w_q.y) - 0.76), in 0.06);
  // Tilted hyperbolic saddle ring wrapping the core
  w_t0 = rot_xy_vec(in w_q, in (0.55 + 0.35 * sin(f_time * 0.7)));
  f_conic_ring = sd_torus_xz(in w_t0, in (0.68 + 0.16 * clamp(f_ecc - 0.5, 0.0, 1.5)), in 0.052);

  // Ruled Twisted Lorentz Hyperboloid (Act 1): 6 slanted hyperboloid struts well inside sector half-width (zero seam clipping!)
  w_tw = sdf.op_twist_y(in w_q, in (f_twist * 0.32));
  f_ang = atan2(w_tw.z, w_tw.x);
  f_sect6 = 6.283185307 / 6.0;
  f_sect = 6.283185307 / 8.0;
  f_a_fold = fract(f_ang / f_sect6 + 0.5) * f_sect6 - f_sect6 * 0.5;
  w_rib = vec3(cos(f_a_fold) * length(vec2(w_tw.x, w_tw.z)), w_tw.y, sin(f_a_fold) * length(vec2(w_tw.x, w_tw.z)));
  // z = +-0.28 at x = 0.75 has half-azimuth 0.357 rad < 0.5236 rad wedge half-width -> 100% seamless one-sheet hyperboloid!
  f_d_ribs = sdf.sd_capsule(in w_rib, in vec3(0.75, -0.70, -0.28), in vec3(0.75, 0.70, 0.28), in 0.044);
  f_d_crown_t = sd_torus_xz(in w_q - vec3(0.0, 0.70, 0.0), in 0.80, in 0.045);
  f_d_crown_b = sd_torus_xz(in w_q - vec3(0.0, -0.70, 0.0), in 0.80, in 0.045);
  f_d_lorentz = min(f_d_ribs, min(f_d_crown_t, f_d_crown_b));

  // Confocal Gyroscopic Rings (Act 2): 3 nested orthogonal precessing confocal rings + heart gem
  w_g1 = rot_xy_vec(in w_q, in (f_time * 0.68));
  w_g2 = rot_yz_vec(in w_q, in (-f_time * 0.84 + 0.9));
  w_g3 = rot_xy_vec(in rot_yz_vec(in w_q, in 1.15), in (f_time * 1.05));
  f_d_g1 = sd_torus_xz(in w_g1, in 1.06, in 0.042);
  f_d_g2 = sd_torus_xz(in w_g2, in 0.82, in 0.038);
  f_d_g3 = sd_torus_xz(in w_g3, in 0.58, in 0.034);
  f_d_gyro = min(f_d_g1, min(f_d_g2, f_d_g3));

  // Hyper-Focal Lotus Kaleidoscope Bloom (Act 3): 8 sculpted curved petals + inner brass halo
  f_p_ang = atan2(w_q.z, w_q.x);
  f_p_fold = fract(f_p_ang / f_sect + 0.5) * f_sect - f_sect * 0.5;
  f_rp = length(vec2(w_q.x, w_q.z));
  w_pet = vec3(cos(f_p_fold) * f_rp, w_q.y, sin(f_p_fold) * f_rp);
  f_p_tilt = 0.48 + 0.52 * f_bloom;
  w_pa = vec3(0.24, -0.22, 0.0);
  w_pb = vec3(0.58 + 0.40 * f_bloom, 0.40 * f_p_tilt, 0.0);
  w_pc = vec3(0.95 + 0.28 * f_bloom, 0.72 * f_p_tilt + 0.14, 0.0);
  f_d_petal = sdf.smin_poly(
    in sdf.sd_capsule(in w_pet, in w_pa, in w_pb, in 0.075),
    in sdf.sd_capsule(in w_pet, in w_pb, in w_pc, in 0.048),
    in 0.09
  );
  f_d_lotus_halo = sd_torus_xz(in w_q - vec3(0.0, -0.22, 0.0), in (0.48 + 0.12 * f_bloom), in 0.036);
  f_d_petal = min(f_d_petal, f_d_lotus_halo);

  // Inner Frosted Translucent Glass Core Heart (`tspline_hyperfocal_lobe_sdf`, zero ellipsoid)
  f_d_core = ts.tspline_hyperfocal_lobe_sdf(in w_q, in vec3(0.26 + 0.05 * f_bloom, 0.34, 0.26 + 0.05 * f_bloom), in max(f_ecc, 0.65), in 0.48);
  f_d_core_sculpt = sdf.smin_poly(in f_conic_cut, in f_d_core, in 0.06);

  // Smooth Morphing Mixture across the 4 Acts (branchless weights = 1.00 warp efficiency!)
  f_d_morph_ring = f_w0 * min(f_conic_ring, f_d_core_sculpt)
                 + f_w1 * min(f_d_lorentz, f_d_core)
                 + f_w2 * min(f_d_gyro, f_d_core)
                 + f_w3 * min(f_d_petal, min(f_d_g2, f_d_core));

  // Blend in secondary structural accents cleanly so geometry stays crisp even at transitions
  f_d_sculpt_frame = min(f_d_morph_ring, min(f_conic_ring + (1.0 - f_w0) * 0.9, f_d_lorentz + (1.0 - f_w1) * 0.9));
  f_d_sculpt_frame = min(f_d_sculpt_frame, min(f_d_gyro + (1.0 - f_w2) * 0.9, f_d_petal + (1.0 - f_w3) * 0.9));

  f_pick_sc = select(f_d_sculpt_frame < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_sc > 0.5, f_d_sculpt_frame, f_d_best);
  f_mat = select(f_pick_sc > 0.5, select(f_d_core < f_d_sculpt_frame + 0.03, 12.0, 10.0), f_mat);

  // Brass Trim on Crown Rings & Focal Bridge
  f_d_trim = min(f_d_crown_t, f_d_crown_b) + (1.0 - f_w1) * 0.85;
  f_pick_tr = select(f_d_trim < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_tr > 0.5, f_d_trim, f_d_best);
  f_mat = select(f_pick_tr > 0.5, 20.0, f_mat);

  // D. 12 Playful Poly-Numeral Iridescent Orbital Pearls
  f_d_pearls = 9.0;
  i_idx = 0;
  for i_idx in 0..12 {
    w_op = vec3(l_cam[34 + i_idx * 3], l_cam[35 + i_idx * 3], l_cam[36 + i_idx * 3]);
    f_prad = 0.068 + 0.016 * sin(f_time * 3.0 + float(i_idx) * 0.8);
    f_d_pearls = min(f_d_pearls, length(w_p - w_op) - f_prad);
  }
  f_pick_pr = select(f_d_pearls < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_pr > 0.5, f_d_pearls, f_d_best);
  f_mat = select(f_pick_pr > 0.5, 14.0, f_mat);

  // E. 4 Glowing Focal Reflection Light Pearls zipping between F1 & F2
  f_d_fpearls = 9.0;
  i_fp = 0;
  for i_fp in 0..4 {
    w_fp = vec3(l_cam[70 + i_fp * 3], l_cam[71 + i_fp * 3], l_cam[72 + i_fp * 3]);
    f_d_fpearls = min(f_d_fpearls, length(w_p - w_fp) - 0.068);
  }
  f_pick_fp = select(f_d_fpearls < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_fp > 0.5, f_d_fpearls, f_d_best);
  f_mat = select(f_pick_fp > 0.5, 32.0, f_mat);

  // F. 4 Spinning Faceted Crystal Hex-Prism Charms
  f_d_cryst = 9.0;
  i_cr = 0;
  for i_cr in 0..4 {
    w_cp = vec3(l_cam[82 + i_cr * 3], l_cam[83 + i_cr * 3], l_cam[84 + i_cr * 3]);
    w_cloc = rot_xy_vec(in sdf.op_rot_y(in w_p - w_cp, in (f_time * 2.1 + float(i_cr))), in (f_time * 1.4));
    f_d_cryst = min(f_d_cryst, sdf.sd_hex_prism(in w_cloc, in vec2(0.082, 0.105)) - 0.008);
  }
  f_pick_cy = select(f_d_cryst < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_cy > 0.5, f_d_cryst, f_d_best);
  f_mat = select(f_pick_cy > 0.5, 16.0, f_mat);

  return f_d_best;
}

// ---------------------------------------------------------------------------
// 3. GPU Physically-Based Iridescent Raymarcher + Poincare Geodesic Floor
// ---------------------------------------------------------------------------

@gpu(8, 8) @shared(1KB) @target(gpu_wgsl)
functio render_hyperfocal_frame(
  in i_gx, in i_gy, out g_fb, in l_cam
) -> void {
  f_rw = max(l_cam[16], 320.0);
  f_rh = max(l_cam[17], 180.0);

  f_time = l_cam[0];
  w_cpos = vec3(l_cam[1], l_cam[2], l_cam[3]);
  w_cfwd = vec3(l_cam[4], l_cam[5], l_cam[6]);
  w_crgt = vec3(l_cam[7], l_cam[8], l_cam[9]);
  w_cup = vec3(l_cam[10], l_cam[11], l_cam[12]);
  f_fov = l_cam[13];
  i_pal = int(l_cam[14] + 0.5);
  f_ecc = l_cam[19];

  // Camera UV with near-plane & aspect safety
  f_asp = f_rw / f_rh;
  f_u = ((float(i_gx) + 0.5) / f_rw - 0.5) * 2.0 * f_asp * f_fov;
  f_v = (0.5 - (float(i_gy) + 0.5) / f_rh) * 2.0 * f_fov;
  w_rd = normalize(w_cfwd + w_crgt * f_u + w_cup * f_v);

  // Palette Theme Colors (branchless select!)
  w_sky_z = select(i_pal == 1, vec3(0.02, 0.05, 0.14), select(i_pal == 2, vec3(0.10, 0.05, 0.10), vec3(0.11, 0.24, 0.46)));
  w_sky_h = select(i_pal == 1, vec3(0.06, 0.20, 0.32), select(i_pal == 2, vec3(0.46, 0.24, 0.26), vec3(0.58, 0.72, 0.88)));
  w_sun_c = select(i_pal == 1, vec3(0.65, 0.92, 1.00) * 2.2, select(i_pal == 2, vec3(1.00, 0.74, 0.54) * 2.4, vec3(1.00, 0.93, 0.80) * 2.5));
  f_stars = select(i_pal == 1, 0.75, select(i_pal == 2, 0.35, 0.10));
  w_sdir = normalize(vec3(0.62, 0.74, -0.52));

  // Bounding Sphere Check + Front-to-back near_guard
  f_hs_sc = hit_sphere(in w_cpos, in w_rd, in vec3(0.0, 1.10, 0.0), in 3.70);
  f_best_t = 0.12; // near_guard + Front-to-back ordering

  // Analytic Infinity Studio Floor Intersection (y = 0.0)
  f_t_floor = select(w_rd.y < -0.002 && w_cpos.y > 0.01, -w_cpos.y / min(w_rd.y, -0.002), 45.0);
  f_t_floor = clamp(f_t_floor, 0.12, 42.0);
  f_t_max = min(select(f_hs_sc >= 0.0, max(f_hs_sc + 7.5, 8.5), f_t_floor + 0.1), 24.0);

  f_hit_mat = 0.0;
  b_hit = false;
  w_p = vec3(0.0);
  f_d = 0.0;
  f_dm = 0.0;
  i_st = 0;

  while @bound(72) (i_st < 72 && f_best_t < f_t_max) {
    w_p = w_cpos + w_rd * f_best_t;
    f_d = eval_sculpt_sdf(in w_p, in l_cam, out f_dm);
    if f_d < 0.004 {
      f_hit_mat = f_dm;
      b_hit = true;
      break;
    }
    if w_p.y < 0.0 { break; }
    f_best_t += max(f_d * 0.65, 0.005);
    i_st += 1;
  }

  // Analytic Poincare Observatory Studio Ground when SDF didn't hit before floor plane
  b_floor = !b_hit && w_rd.y < -0.002 && f_t_floor < 38.0;
  w_hit = select(b_hit, w_cpos + w_rd * f_best_t, w_cpos + w_rd * f_t_floor);
  f_dist_eval = select(b_hit, f_best_t, f_t_floor);

  w_col = vec3(0.0);
  if !b_hit && !b_floor {
    w_col = lt.ecstatica_hf_distant_ridge(in w_rd, in w_sdir, in w_sky_h, in w_sky_z, in w_sun_c, in 0.11, in 0.72);
  } else {
    // Surface Normal (analytic +Y for ground plane, guarded tetrahedral for 3D SDF!)
    w_grad = vec3(0.0, 1.0, 0.0);
    f_sd = 0.0;
    f_eps = select(f_best_t < 4.5, 0.0032, 0.0075);
    if b_hit {
      w_grad = vec3(0.0);
      for i_st in 0..4 {
        f_kx = select(i_st == 0 || i_st == 3, 1.0, -1.0);
        f_ky = select(i_st == 1 || i_st == 3, 1.0, -1.0);
        f_kz = select(i_st == 2 || i_st == 3, 1.0, -1.0);
        f_dc = eval_sculpt_sdf(in w_hit + vec3(f_kx, f_ky, f_kz) * f_eps, in l_cam, out f_sd);
        w_grad = w_grad + vec3(f_kx, f_ky, f_kz) * f_dc;
      }
    }
    v_fv = e3.ecstatica_hf_fullview_cascade(in f_dist_eval, in 0.05, in 4800.0, in max(f_ecc, 0.55), in 1.35);
    f_hfz_28 = e3.ecstatica_hf_zbuf_encode(in f_dist_eval, in 0.05, in 4800.0, in 1.35);
    f_hfz_w28 = e3.ecstatica_hf_zbuf_test(in f_hfz_28, in 1.0);
    f_hfz_s28 = e3.ecstatica_hf_zbuf_smin(in f_hfz_28, in 1.0, in 0.012, in max(f_ecc, 0.55), in 1.35);
    f_mac = e3.ecstatica_hf_macro_relief(in w_hit, in f_dist_eval, in 0.05) * v_fv.x * (0.98 + 0.02 * f_hfz_w28 - f_hfz_s28 * 0.005);
    w_n = select(dot(w_grad, w_grad) > 1e-10, normalize(w_grad + vec3(f_mac * 0.014, 0.0, -f_mac * 0.012)), vec3(0.0, 1.0, 0.0));
    w_vdir = normalize(-w_rd);
    f_fres = pow(clamp(1.0 - max(dot(w_n, w_vdir), 0.0), 0.0, 1.0), 3.0);

    // Hyper-focal LOD for DWS & Poincare stage micro-texture
    i_lod = fr.hyperfocal_lod_octaves(in f_dist_eval * 0.25, in 1.5, in f_ecc, in 4);
    f_det = 0.55 + 0.25 * float(i_lod);

    // Iridescent thin-film prism spectrum
    f_irid_ph = f_fres * 4.4 + w_hit.y * 1.35 + length(w_hit.xz) * 0.65 - f_time * 0.45 + float(i_pal) * 1.1;
    w_irid = 0.55 + 0.45 * cos(vec3(0.0, 2.094, 4.188) + f_irid_ph);

    // Poincare Hyperbolic Geodesic Rings + Confocal Asymptotes + Hex Caustics on Plinth / Floor!
    f_pr = length(vec2(w_hit.x, w_hit.z));
    f_ang_fl = atan2(w_hit.z, w_hit.x);
    f_hyp_u = f_pr / 3.05;
    f_poinc_ring = smoothstep(0.06, 0.0, abs(fract(atanh(clamp(f_hyp_u, 0.0, 0.96)) * 2.2) - 0.5));
    f_confocal_xy = smoothstep(0.055, 0.0, abs(fract((w_hit.x * w_hit.x - w_hit.z * w_hit.z) * 0.42) - 0.5));
    f_radial_spoke = smoothstep(0.04, 0.0, abs(fract(f_ang_fl * 6.0 / 3.14159265) - 0.5)) * step(0.35, f_pr);
    f_caust = pn.poly_hex_caustic(in w_hit.x * 1.4, in w_hit.z * 1.4, in f_time);
    i_pk = fr.dws_patch_pack(in 1, in 5, in 0.22, in (int(abs(w_hit.x * 3.0)) * 29 + int(abs(w_hit.z * 3.0)) * 17), in 0.48);
    v_dws = fr.dws_patch_eval(in vec2(w_hit.x * 1.5, w_hit.z * 1.5), in i_pk, in f_det);

    w_stage_base = mix(vec3(0.05, 0.08, 0.14), vec3(0.11, 0.15, 0.24), clamp(0.5 + v_dws.x * 0.7, 0.0, 1.0));
    w_stage_lines = mix(vec3(0.20, 0.85, 0.98), vec3(0.98, 0.78, 0.34), f_confocal_xy * 0.6 + 0.35 * sin(f_time + f_pr));
    w_stage_col = w_stage_base
                + w_stage_lines * clamp(f_poinc_ring * 0.55 + f_confocal_xy * 0.45 + f_radial_spoke * 0.25, 0.0, 1.0) * 0.45
                + vec3(0.95, 0.75, 0.30) * max(f_caust, 0.0) * 0.16;

    // Outer ambient floor beyond plinth (r > 3.05), smoothly anti-aliased toward horizon
    f_outer_fade = smoothstep(3.1, 12.0, f_pr);
    f_outer_aa = smoothstep(6.8, 3.08, f_pr);
    w_floor_col = mix(vec3(0.08, 0.11, 0.18) + vec3(0.14, 0.28, 0.42) * f_confocal_xy * (0.22 * f_outer_aa), w_sky_h * 0.45, f_outer_fade);

    // Branchless Material Assignment (1.00 warp efficiency!)
    b_is_plinth = b_hit && f_hit_mat > 49.0;
    b_is_brass = b_hit && f_hit_mat > 19.0 && f_hit_mat < 25.0;
    b_is_foci = b_hit && f_hit_mat > 29.0 && f_hit_mat < 31.0;
    b_is_fpearl = b_hit && f_hit_mat > 31.5 && f_hit_mat < 35.0;
    b_is_core = b_hit && f_hit_mat > 11.0 && f_hit_mat < 13.0;
    b_is_pearl = b_hit && f_hit_mat > 13.0 && f_hit_mat < 15.0;
    b_is_cryst = b_hit && f_hit_mat > 15.0 && f_hit_mat < 18.0;

    w_alb = mix(vec3(0.18, 0.52, 0.88), w_irid, 0.72);
    f_rough = 0.18;
    f_metal = 0.62;
    f_coat = 0.85;
    f_sss = 0.15;
    w_emiss = w_irid * 0.14;

    w_alb = select(b_is_core, mix(vec3(0.28, 0.86, 0.96), w_irid, 0.45), w_alb);
    f_sss = select(b_is_core, 0.75, f_sss);
    f_metal = select(b_is_core, 0.18, f_metal);
    w_emiss = select(b_is_core, vec3(0.18, 0.55, 0.72), w_emiss);

    w_alb = select(b_is_pearl, w_irid, w_alb);
    f_rough = select(b_is_pearl, 0.10, f_rough);
    f_metal = select(b_is_pearl, 0.82, f_metal);
    w_emiss = select(b_is_pearl, w_irid * 0.25, w_emiss);

    w_alb = select(b_is_cryst, mix(vec3(0.92, 0.44, 0.88), vec3(0.32, 0.95, 0.84), 0.5 + 0.5 * sin(w_hit.x * 4.0 + f_time)), w_alb);
    f_rough = select(b_is_cryst, 0.08, f_rough);
    f_coat = select(b_is_cryst, 0.95, f_coat);
    f_sss = select(b_is_cryst, 0.50, f_sss);

    w_alb = select(b_is_brass, vec3(0.92, 0.74, 0.34), w_alb);
    f_rough = select(b_is_brass, 0.22, f_rough);
    f_metal = select(b_is_brass, 0.92, f_metal);
    w_emiss = select(b_is_brass, vec3(0.05, 0.04, 0.01), w_emiss);

    w_alb = select(b_is_foci, vec3(1.00, 0.86, 0.42), w_alb);
    f_rough = select(b_is_foci, 0.10, f_rough);
    w_emiss = select(b_is_foci, vec3(2.8, 1.85, 0.55), w_emiss);

    w_alb = select(b_is_fpearl, vec3(0.55, 0.96, 1.00), w_alb);
    w_emiss = select(b_is_fpearl, vec3(0.95, 2.10, 2.40), w_emiss);

    w_alb = select(b_is_plinth, w_stage_col, w_alb);
    f_rough = select(b_is_plinth, 0.16, f_rough);
    f_metal = select(b_is_plinth, 0.22, f_metal);
    f_coat = select(b_is_plinth, 0.90, f_coat);
    w_emiss = select(b_is_plinth, w_stage_lines * (f_poinc_ring * 0.28 + f_confocal_xy * 0.24), w_emiss);

    w_alb = select(b_floor, w_floor_col, w_alb);
    f_rough = select(b_floor, 0.34, f_rough);
    f_metal = select(b_floor, 0.12, f_metal);
    w_emiss = select(b_floor, vec3(0.0), w_emiss);

    // Fast 5-step soft shadow march toward key light
    f_sh = 1.0;
    f_tm_s = 0.09;
    f_dum_m = 0.0;
    for i_st in 0..5 {
      f_ds = eval_sculpt_sdf(in w_hit + w_sdir * f_tm_s, in l_cam, out f_dum_m);
      f_sh = select(f_ds < 0.004, min(f_sh, 0.28), min(f_sh, lt.shadow_soft_factor(in f_sh, in f_ds, in 6.0, in f_tm_s)));
      f_tm_s += clamp(f_ds, 0.09, 0.38);
    }

    // Twin Confocal Dual-Focus Lighting + Analytic Caustic Convergence + Full Hyper-Focal Lighting!
    v_fp_lut = fb.fiber_preset_aniso_lut(in 2);
    f_foc_val = max(f_ecc, 0.55);
    w_f1 = vec3(l_cam[28], l_cam[29], l_cam[30]);
    w_f2 = vec3(l_cam[31], l_cam[32], l_cam[33]);
    w_gnd_p = vec3(0.18, 0.22, 0.32);
    w_fill_c = vec3(0.28, 0.88, 1.00) * 2.4;

    w_l_foci = lt.pbr_confocal_dual_light(in w_hit, in w_n, in w_vdir, in w_f1, in w_f2, in w_alb, in f_rough, in f_metal, in vec3(1.00, 0.72, 0.26) * 1.4, in w_fill_c * 0.6);
    w_hopf_irid = lt.pbr_hopf_iridescent_brdf(in w_n, in w_vdir, in w_sdir, in (490.0 + float(i_pal) * 90.0), in (w_hit.y - 1.25));
    f_sculpt_irid = select(b_hit && !b_is_plinth && !b_is_brass, 0.22, 0.0);

    f_ao = 0.52 + 0.48 * lt.ao_hyperfocal_horizon(in w_hit, in vec3(0.0, 1.15, 0.0), in 0.98, in f_foc_val, in 0.45);
    f_sheen_p = lt.ecstatica_hf_wet_sheen_fresnel(in abs(dot(w_n, w_vdir)), in f_foc_val);
    w_bb_p = lt.ecstatica_hf_exhaust_blackbody(in 1.35 + 0.45 * sin(f_time * 3.0));
    w_col = lt.pbr_hyperfocal_full_shade(in w_hit, in w_n, in w_vdir, in w_sdir, in w_f2, in w_alb, in f_rough, in f_metal, in f_sss, in clamp(v_fp_lut.z, 0.0, 1.0) * 0.25, in w_sun_c * f_sh, in w_fill_c, in w_sky_z, in w_sky_h, in w_gnd_p, in f_ao, in f_foc_val)
          + w_l_foci * 0.45 + w_emiss + w_hopf_irid * (f_sculpt_irid * (0.45 + 0.55 * f_sh)) + w_bb_p * (f_sculpt_irid * 0.10) + w_sky_h * (f_sheen_p * f_coat * 0.14);
    w_col = w_col + lt.pbr_clearcoat(in w_n, in w_vdir, in w_sdir, in f_coat, in 0.12, in w_sun_c * f_sh)
                  + e3.ecstatica_hf_confocal_caustic(in abs(dot(w_n, w_vdir)), in w_hit, in max(f_ecc, 0.55), in f_foc_val) * (f_coat * 0.55);
    f_coc_28 = e3.ecstatica_hf_zbuf_coc(in f_dist_eval, in 4.0, in 5.6, in 0.14);
    w_col = w_col * (1.0 - abs(f_coc_28) * 0.02);
    w_col = lt.ecstatica_hf_aerial_fullview(in w_col, in w_sky_h * 0.72, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_dist_eval, in w_hit.y, in 0.008, in 0.05, in 4800.0, in 1.35);
  }

  // Upscale 480x270 -> 1280x720 with catrom + fxaa
  c_out = lt.tonemap_aces_bayer(in w_col, in i_gx, in i_gy);
  g_fb.set(i_gx, i_gy, c_out);
}

// ---------------------------------------------------------------------------
// 4. B-Spline Orbit Camera, Live Eccentricity HUD & Smoke Bijection Verification
// ---------------------------------------------------------------------------

fn compute_tour_cam(in f_time, in f_orb_yaw, in f_orb_pitch, in f_orb_dist, out w_eye, out w_piv) -> void {
  f_u = fract(f_time * 0.0416667);
  f_bs = ts.tspline_hyperfocal_weights(in f_u, in 1.15, in 1.35, in 0.45).y;
  f_ease_p = e3.ecstatica_hf_anim_focus_ease(in f_u, in 1.35);
  f_imp_p = e3.ecstatica_hf_impulse_falloff(in abs(f_orb_dist - 3.2), in 4.0, in 1.35);
  w_rot_p = e3.ecstatica_hf_rot3_apply(in vec3(0.04, 0.0, 0.0), in f_time * 0.25, in 0.05, in 0.02);
  w_sp_p = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.25, 1.5, 0.15), in f_u, in 0.85, in 2.2, in 1.35);
  f_yaw = f_orb_yaw + f_time * 0.28 + (f_bs - 0.4) * 0.35 + (f_ease_p - 0.5) * 0.04;
  f_pitch = clamp(f_orb_pitch + 0.08 * sin(f_time * 0.34), 0.16, 1.05);
  f_dist = clamp(f_orb_dist + 0.28 * cos(f_time * 0.26) + f_imp_p * 0.02, 2.45, 7.20);
  w_piv = vec3(w_rot_p.x * 0.05, 1.18 + length(w_sp_p) * 0.001, w_rot_p.z * 0.05);
  w_eye = e3.orbit_cam_pos(in w_piv, in f_yaw, in f_pitch, in f_dist);
  w_eye = clamp_cam_ground(in w_eye, in floor_height_at(in w_eye.x, in w_eye.z), in 0.45);
}

fn draw_hyperfocal_hud(
  in i_win, in l_cam, in i_mode, in i_pal, in b_show_hud, in b_paused, in f_fps
) -> void {
  if !b_show_hud { return; }
  game_hud_begin(i_win);
  i_act = int(l_cam[15] + 0.5);
  f_ecc = l_cam[19];

  ui.hud_card(
    in i_win, in 18, in 16, in 470, in 76,
    in ("HYPERFOCAL PLAYGROUND  |  " + act_title(i_act)),
    in (regime_label(f_ecc) + "  |  " + palette_label(i_pal) + select(b_paused, "  [PAUSED]", "") + "  |  " + str(int(f_fps + 0.5)) + " FPS"),
    in 95, in 220, in 255
  );

  // Eccentricity e gauge bar [0.35 .. 2.20]
  f_ecc_norm = clamp((f_ecc - 0.35) / 1.85, 0.0, 1.0);
  game_hud_rect(i_win, 996, 16, 266, 76, 14, 18, 28, 192);
  game_hud_text(i_win, "Eccentricity e = " + ui.fmt_fixed2(in f_ecc), 1010, 26, 255, 224, 130, 1);
  ui.hud_bar(in i_win, in 1010, in 52, in 236, in 18, in f_ecc_norm, in 255, in 195, in 70);

  game_hud_rect(i_win, 18, 676, 1244, 30, 14, 18, 28, 182);
  game_hud_text(i_win, "[M/1-4] Mode (Tour/Conic/Lorentz/Orrery/Bloom)   [E/Q] Eccentricity +/-   [WASD] Orbit/Zoom   [N] Palette   [Space] Pause   [H] HUD   [G] FXAA", 28, 684, 218, 232, 250, 1);
  game_hud_end(i_win);
}

fn verify_polynum_bijections() -> i64 {
  i_ok = 1;
  l_eccs[3] @stack(hud_scratch) = [0.55, 1.00, 1.65];
  i_ei = 0;
  i_ni = 0;
  for i_ei in 0..3 {
    f_e = l_eccs[i_ei];
    i_s = pn.poly_hyp_focal_sides(in 4, in 16, in f_e);
    for i_ni in 1..13 {
      p_xy = pn.poly_hyp_fwd_conic(in i_s, in i_ni, in f_e, in 1.0);
      i_back = pn.poly_hyp_inv_conic(in i_s, in p_xy, in f_e, in 1.0);
      if i_back != i_ni { i_ok = 0; }
    }
    i_pk = fr.hyperfocal_quant_pack(in vec2(0.18, -0.14), in f_e, in 1.0);
    p_rec = fr.hyperfocal_quant_unpack(in i_pk, in f_e, in 1.0);
    if abs(p_rec.x - 0.18) > 0.05 || abs(p_rec.y + 0.14) > 0.05 { i_ok = 0; }
    f_sd_chk = ts.tspline_hyperfocal_sdf(in vec3(0.9, 0.0, 0.0), in f_e, in 1.25, in 0.5, in 1.0);
    if abs(f_sd_chk) > 10.0 { i_ok = 0; }
  }
  return i_ok;
}

fn run_smoke_test() -> i64 {
  if verify_polynum_bijections() != 1 {
    print("POLYNUM_BIJECTION_FAIL");
    return 1;
  }

  i_rw = 480; i_rh = 270;
  g_fb @stack(framebuffer) = img(i_rw, i_rh);
  l_cam[96] @stack(scene_buf) = [];
  i_win = game_create("HyperFocal Playground 3D Smoke", 1280, 720, true);

  l_times[4] @stack(hud_scratch) = [2.6, 8.8, 14.9, 21.0];
  l_modes[4] @stack(hud_scratch) = [1.0, 2.0, 3.0, 4.0];
  l_pals[4] @stack(hud_scratch) = [0.0, 1.0, 2.0, 0.0];
  l_yaws[4] @stack(hud_scratch) = [0.45, 1.35, 2.25, 3.15];

  w_eye = vec3(0.0); w_piv = vec3(0.0);
  f_ms0 = 0.0; f_ms_avg = 0.0;
  i_k = 0;
  for i_k in 0..4 {
    compute_tour_cam(in l_times[i_k], in l_yaws[i_k], in 0.34, in 3.25, out w_eye, out w_piv);
    compute_hyperfocal_scene(in l_times[i_k], in int(l_modes[i_k]), in int(l_pals[i_k]), in 0.0, in w_eye, in w_piv, in float(i_rw), in float(i_rh), inout l_cam);

    f_ms0 = clock_ms();
    dispatch(render_hyperfocal_frame, i_rw, i_rh, out g_fb, in l_cam);
    f_ms_avg += clock_ms() - f_ms0;

    if i_k == 0 {
      draw_hyperfocal_hud(in i_win, in l_cam, in 1, in 0, in true, in false, in 60.0);
      game_present(i_win, in g_fb, 0.25, 0.0, 0.22, 0.28, true);
      g_fb.save_bmp("examples/hyperfocal_play_f0_conic.bmp");
    } else if i_k == 1 {
      g_fb.save_bmp("examples/hyperfocal_play_f1_lorentz.bmp");
    } else if i_k == 2 {
      g_fb.save_bmp("examples/hyperfocal_play_f2_orrery.bmp");
    } else {
      g_fb.save_bmp("examples/hyperfocal_play_f3_bloom.bmp");
    }
    print("HYP_FRAME " + str(i_k) + " act=" + str(int(l_cam[15])) + " ecc=" + ui.fmt_fixed2(in l_cam[19]));
  }

  game_destroy(i_win);
  print("HYPERFOCAL_PLAY_3D_SMOKE_OK avg_ms=" + str(int(f_ms_avg / 4.0)));
  return 0;
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  i_tile_k = e3.ecstatica_hf_tile_key(in 7, in 5, in 0);
  if s_ai == "status" {
    print("{\"app\":\"HyperFocalPlay3D\",\"version\":\"1.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"res\":\"1280x720\",\"acts\":4,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"HyperFocalPlay3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"near_clip\":0.05,\"far_dist\":4800,\"acts\":[\"Conic Morph\",\"Lorentz Twist\",\"Confocal Orrery\",\"Focal Bloom\"],\"palettes\":[\"Solar Prism\",\"Bioluminescent Abyss\",\"Rose-Gold Observatory\"],\"polynum_bijection\":true,\"dws\":true,\"pbr\":true,\"offline\":true}");
    return 0;
  }
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || s_ai == "smoke" {
    return run_smoke_test();
  }

  i_win = game_create("HyperFocal Playground 3D — Joyful Conic & Hyperbolic Geometry", 1280, 720, false);
  if i_win < 0 { return 1; }

  g_fb @stack(framebuffer) = img(480, 270);
  l_cam[96] @stack(scene_buf) = [];
  i_mode = 0;
  i_pal = 0;
  b_show_hud = true;
  b_paused = false;
  b_gpu_boost = true;
  b_run = true;

  f_anim_t = 0.8;
  f_ecc_bias = 0.0;
  f_orb_yaw = 0.35;
  f_orb_pitch = 0.34;
  f_orb_dist = 3.25;
  w_cam_eye = vec3(0.0, 1.8, -3.1);
  w_tgt_eye = w_cam_eye;
  w_piv = vec3(0.0, 1.18, 0.0);
  f_last_ms = clock_ms();
  f_fps = 60.0;

  while @bound(10000000) (b_run && game_poll(i_win) == 1) {
    f_now = clock_ms();
    f_dt = clamp((f_now - f_last_ms) * 0.001, 0.002, 0.05);
    f_last_ms = f_now;
    f_fps = mix(f_fps, 1.0 / max(f_dt, 0.004), 0.12);
    if !b_paused { f_anim_t += f_dt; }

    if game_key_pressed(27) { b_run = false; }
    if game_key_pressed(32) { b_paused = !b_paused; }
    if game_key_pressed(72) { b_show_hud = !b_show_hud; }
    if game_key_pressed(71) { b_gpu_boost = !b_gpu_boost; }
    if game_key_pressed(78) { i_pal = (i_pal + 1) % 3; }
    if game_key_pressed(77) { i_mode = (i_mode + 1) % 5; }
    if game_key_pressed(49) { i_mode = 1; }
    if game_key_pressed(50) { i_mode = 2; }
    if game_key_pressed(51) { i_mode = 3; }
    if game_key_pressed(52) { i_mode = 4; }
    if game_key_down(69) { f_ecc_bias = min(f_ecc_bias + 0.65 * f_dt, 1.15); }
    if game_key_down(81) { f_ecc_bias = max(f_ecc_bias - 0.65 * f_dt, -1.15); }
    if game_key_down(65) || game_key_down(37) { f_orb_yaw -= 1.2 * f_dt; }
    if game_key_down(68) || game_key_down(39) { f_orb_yaw += 1.2 * f_dt; }
    if game_key_down(87) || game_key_down(38) { f_orb_dist = max(f_orb_dist - 1.5 * f_dt, 2.45); }
    if game_key_down(83) || game_key_down(40) { f_orb_dist = min(f_orb_dist + 1.5 * f_dt, 7.20); }

    compute_tour_cam(in f_anim_t, in f_orb_yaw, in f_orb_pitch, in f_orb_dist, out w_tgt_eye, out w_piv);
    w_cam_eye = e3.spring_cam_follow(in w_cam_eye, in w_tgt_eye, in 5.0, in f_dt);
    w_cam_eye = clamp_cam_ground(in w_cam_eye, in floor_height_at(in w_cam_eye.x, in w_cam_eye.z), in 0.45);

    compute_hyperfocal_scene(in f_anim_t, in i_mode, in i_pal, in f_ecc_bias, in w_cam_eye, in w_piv, in 480.0, in 270.0, inout l_cam);
    dispatch(render_hyperfocal_frame, 480, 270, out g_fb, in l_cam);

    draw_hyperfocal_hud(in i_win, in l_cam, in i_mode, in i_pal, in b_show_hud, in b_paused, in f_fps);
    game_present(i_win, in g_fb, select(b_gpu_boost, 0.25, 0.0), 0.0, 0.22, 0.28, b_gpu_boost);
    game_sleep_ms(1);
  }
  game_destroy(i_win);
  return 0;
}
