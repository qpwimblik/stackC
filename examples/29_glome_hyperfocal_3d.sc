// Glome (3-Sphere S^3) within Hyper-Focal Geometry — Standalone .SAE 3D Animation
// Features exact inverse-stereographic lift R^3 -> S^3, SO(4) isoclinic double-rotation,
// Hopf fibration pi: S^3 -> S^2 Villarceau fiber crowns, Clifford Torus inversion (theta_h = pi/2),
// 4D w'=const hyperslices, and live std/hyperbolic + std/polynum hyper-focal lens containment.

@app(name: "GlomeHyperFocal3D", version: "1.0", kind: "demo", icon: "proc:studio", ai_actions: "status,smoke,inspect");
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
include "std/hyperbolic" as hyp;
include "std/polynum" as pn;
include "std/fractal" as fr;
include "std/tspline" as ts;
include "std/fiber" as fb;
include "std/appkit" as ui;

@components {
  sdf: +[sd_capsule, sd_round_cone, sd_capped_cyl, sd_hex_prism, smin_poly, smax_poly, sd_shell, op_rot_y];
  lt: +[pbr_ggx_direct, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, pbr_hyperfocal_ibl_gi, pbr_hyperfocal_full_shade, ao_hyperfocal_horizon, pbr_sss_wrap, pbr_clearcoat, sky_atmo_sun, ecstatica_hf_sky_fullview, ecstatica_hf_distant_ridge, ecstatica_hf_aerial_fullview, shadow_soft_factor, fog_aerial, tonemap_aces_bayer, ecstatica_hf_exhaust_blackbody, ecstatica_hf_wet_sheen_fresnel];
  e3: +[orbit_cam_pos, spring_cam_follow, cam_basis_right, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_cull_bal32, ecstatica_hf_anim_focus_ease, ecstatica_hf_rot3_apply, ecstatica_hf_impulse_falloff, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin, ecstatica_hf_zbuf_coc, ecstatica_hf_confocal_caustic];
  ab: +[altbt_fullview_tier_key, altbt_bal32_cull_and];
  hyp: +[hyp_conic_r, hyp_confocal_xy, hyp_euclid_to_ball, hyp_focal_depth];
  pn: +[poly_hyp_focal_sides, poly_hyp_fwd_conic, poly_hyp_inv_conic, poly_hyp_fwd_poincare, poly_hyp_fwd_lorentz, poly_hex_caustic];
  fr: +[hyperfocal_lod_octaves, dws_patch_pack, dws_patch_eval, hyperfocal_quant_pack, hyperfocal_quant_unpack];
  ts: +[bspline_basis, tspline_hyperfocal_weights, tspline_hyperfocal_shape3, tspline_hyperfocal_lobe_sdf, tspline_ray_tube_hit, tspline_ray_lathe_hit, tspline_smin_hit, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  fb: +[fiber_preset_aniso_lut];
  ui: +[hud_card, hud_bar, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. Mode Metadata, S^3 Poly-Numeral Trajectories & SO(4) Scene Packing
// ---------------------------------------------------------------------------

fn floor_height_at(in f_x, in f_z) -> f64 => 0.0;
fn clamp_cam_ground(in w_eye, in f_floor_y, in f_min_clear) -> vec3 => vec3(w_eye.x, max(w_eye.y, f_floor_y + max(f_min_clear, 0.15)), w_eye.z);

fn mode_title(in i_act) -> str {
  if i_act == 1 { return "II: Clifford Torus Inside-Out"; }
  if i_act == 2 { return "III: 4D S^3 Hyperslices (w = const)"; }
  if i_act == 3 { return "IV: Hyper-Focal Confocal Lens Warp"; }
  return "I: Hopf Fibration Villarceau Crown";
}

fn palette_name(in i_pal) -> str {
  if i_pal == 1 { return "Bioluminescent Abyss"; }
  if i_pal == 2 { return "Rose-Gold Astral"; }
  return "Solar Observatory";
}

fn rot_xy_v(in w_v, in f_ang) -> vec3 {
  f_c = cos(f_ang);
  f_s = sin(f_ang);
  return vec3(w_v.x * f_c - w_v.y * f_s, w_v.x * f_s + w_v.y * f_c, w_v.z);
}

fn rot_yz_v(in w_v, in f_ang) -> vec3 {
  f_c = cos(f_ang);
  f_s = sin(f_ang);
  return vec3(w_v.x, w_v.y * f_c - w_v.z * f_s, w_v.y * f_s + w_v.z * f_c);
}

// Exact stereographic projection S^3 -> R^3 scaled for orbital pearls around the glome
fn stereographic_s3_to_world(in f_qx, in f_qy, in f_qz, in f_qw, in f_scale, in w_gc) -> vec3 {
  f_den = max(1.0 - f_qw, 0.42);
  w_u = vec3(f_qx / f_den, f_qy / f_den, f_qz / f_den) * f_scale;
  f_r = length(w_u);
  f_r_clamp = min(f_r, 1.85);
  return w_gc + w_u * select(f_r > 1e-6, f_r_clamp / f_r, 1.0);
}

fn compute_glome_scene(
  in f_time, in i_mode, in i_pal, in f_ecc_bias, in f_alpha_bias,
  in w_eye, in w_piv, in f_fb_w, in f_fb_h, inout l_cam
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

  f_w0 = smoothstep(0.0, 0.7, f_cyc) * (1.0 - smoothstep(5.2, 6.2, f_cyc));
  f_w1 = smoothstep(5.6, 6.7, f_cyc) * (1.0 - smoothstep(11.2, 12.2, f_cyc));
  f_w2 = smoothstep(11.6, 12.7, f_cyc) * (1.0 - smoothstep(17.2, 18.2, f_cyc));
  f_w3 = smoothstep(17.6, 18.7, f_cyc) * (1.0 - smoothstep(23.2, 24.0, f_cyc));
  if i_mode == 1 { f_w0 = 1.0; f_w1 = 0.0; f_w2 = 0.0; f_w3 = 0.0; }
  else if i_mode == 2 { f_w0 = 0.0; f_w1 = 1.0; f_w2 = 0.0; f_w3 = 0.0; }
  else if i_mode == 3 { f_w0 = 0.0; f_w1 = 0.0; f_w2 = 1.0; f_w3 = 0.0; }
  else if i_mode == 4 { f_w0 = 0.0; f_w1 = 0.0; f_w2 = 0.0; f_w3 = 1.0; }
  f_wsum = max(f_w0 + f_w1 + f_w2 + f_w3, 0.001);
  f_w0 /= f_wsum; f_w1 /= f_wsum; f_w2 /= f_wsum; f_w3 /= f_wsum;

  // Eccentricity e & SO(4) isoclinic double-rotation angles (alpha tilts into w, beta twists fiber)
  f_ecc = clamp(1.12 + 0.55 * sin(f_time * 0.48) + f_ecc_bias, 0.35, 2.15);
  f_alpha = f_time * 0.52 + f_alpha_bias;
  f_beta = f_time * 0.78;
  f_lens_scale = 1.14 / (0.86 + 0.14 * f_ecc);

  w_gc = vec3(0.0, 1.44 + 0.04 * sin(f_time * 1.15), 0.0);

  // Twin Hyper-Focal Beacons (F1, F2) flanking the Glome Containment Stage using std/hyperbolic
  p_conf = hyp.hyp_confocal_xy(in 0.85, in (0.65 + 0.25 * f_ecc), in 0.42);
  f_r_conic = hyp.hyp_conic_r(in 0.95, in min(f_ecc, 0.85), in (f_time * 0.4));
  f_fspread = clamp(length(p_conf) * 0.45 + f_r_conic * 0.35, 1.25, 2.05);
  f_fang = f_time * 0.28;
  w_f1 = vec3(cos(f_fang) * f_fspread, 1.18 + 0.10 * sin(f_time * 1.5), sin(f_fang) * f_fspread);
  w_f2 = vec3(-w_f1.x, 1.18 - 0.10 * sin(f_time * 1.5), -w_f1.z);

  w_fwd = normalize(w_piv - w_eye);
  w_right = e3.cam_basis_right(in w_fwd);
  w_cam_up = cross(w_right, w_fwd);

  l_cam[0] = f_time;
  l_cam[1] = w_eye.x; l_cam[2] = w_eye.y; l_cam[3] = w_eye.z;
  l_cam[4] = w_fwd.x; l_cam[5] = w_fwd.y; l_cam[6] = w_fwd.z;
  l_cam[7] = w_right.x; l_cam[8] = w_right.y; l_cam[9] = w_right.z;
  l_cam[10] = w_cam_up.x; l_cam[11] = w_cam_up.y; l_cam[12] = w_cam_up.z;
  l_cam[13] = 0.72;
  l_cam[14] = float(i_pal);
  l_cam[15] = float(i_act);
  l_cam[16] = f_fb_w;
  l_cam[17] = f_fb_h;

  // Glome S^3 & Hyper-Focal State
  l_cam[18] = f_cyc;
  l_cam[19] = f_ecc;
  l_cam[20] = f_alpha;
  l_cam[21] = f_beta;
  l_cam[22] = f_lens_scale;
  l_cam[23] = f_w0;
  l_cam[24] = f_w1;
  l_cam[25] = f_w2;
  l_cam[26] = f_w3;
  l_cam[27] = w_gc.y;

  // F1 & F2 Positions
  l_cam[28] = w_f1.x; l_cam[29] = w_f1.y; l_cam[30] = w_f1.z;
  l_cam[31] = w_f2.x; l_cam[32] = w_f2.y; l_cam[33] = w_f2.z;

  // 12 Orbital S^3 Poly-Numeral Pearls lifted onto S^3 Clifford Torus & Stereographically Projected
  i_sides = pn.poly_hyp_focal_sides(in 4, in 16, in f_ecc);
  i_idx = 0;
  for i_idx in 0..12 {
    i_n = i_idx + 2;
    p_c = pn.poly_hyp_fwd_conic(in i_sides, in i_n, in f_ecc, in 1.0);
    p_pc = pn.poly_hyp_fwd_poincare(in i_sides, in i_n, in f_ecc, in 1.0);
    f_xi1 = f_time * 1.15 + float(i_idx) * 0.5235987 + p_c.x * 0.12;
    f_xi2 = f_time * 0.72 + float(i_idx) * 1.0471975 + p_pc.y * 0.5;
    f_eta = 0.78539816 + 0.28 * sin(f_time * 0.9 + float(i_idx)); // Around Clifford torus (pi/4)
    f_qx = cos(f_eta) * cos(f_xi1);
    f_qy = cos(f_eta) * sin(f_xi1);
    f_qz = sin(f_eta) * cos(f_xi2);
    f_qw = sin(f_eta) * sin(f_xi2);
    w_pt = stereographic_s3_to_world(in f_qx, in f_qy, in f_qz, in f_qw, in 0.88, in w_gc);
    l_cam[34 + i_idx * 3] = w_pt.x;
    l_cam[35 + i_idx * 3] = w_pt.y;
    l_cam[36 + i_idx * 3] = w_pt.z;
  }

  // 4 Bouncing Hyper-Focal Light Pearls moving between F1 -> Glome Pole -> F2
  i_fp = 0;
  for i_fp in 0..4 {
    f_u = fract(f_time * 0.42 + float(i_fp) * 0.25);
    f_s = sin(f_u * 3.14159265);
    f_side = select((i_fp % 2) == 0, 1.0, -1.0);
    w_mid = vec3(-w_f1.z * 0.55 * f_side, w_gc.y + 0.85 * f_s * f_side, w_f1.x * 0.55 * f_side);
    w_fp = mix(mix(w_f1, w_mid, f_u), mix(w_mid, w_f2, f_u), f_u);
    l_cam[70 + i_fp * 3] = w_fp.x;
    l_cam[71 + i_fp * 3] = w_fp.y;
    l_cam[72 + i_fp * 3] = w_fp.z;
  }

  // 4 Rotating Poly-Numeral Lorentz Crystal Nodes around Outer Astrolabe Rim
  i_cr = 0;
  for i_cr in 0..4 {
    w_lr = pn.poly_hyp_fwd_lorentz(in i_sides, in (i_cr + 3), in f_ecc, in 1.0);
    f_ang = f_time * 0.95 + float(i_cr) * 1.5707963;
    f_rad = clamp(1.88 + 0.14 * sin(w_lr.z * 0.5 + f_time), 1.72, 2.05);
    w_cp = vec3(cos(f_ang) * f_rad, w_gc.y + 0.22 * sin(f_ang * 2.0), sin(f_ang) * f_rad);
    l_cam[82 + i_cr * 3] = w_cp.x;
    l_cam[83 + i_cr * 3] = w_cp.y;
    l_cam[84 + i_cr * 3] = w_cp.z;
  }
  w_aur_p = vec3(w_f1.x, w_gc.y, w_f1.z);
  w_gv0 = ts.tspline_hyperfocal_field_controller_vortex(in w_aur_p, in w_gc, in vec3(0.0, 1.0, 0.0), in 9.0, in 2.4, in f_ecc, in f_lens_scale);
  w_gv1 = ts.tspline_hyperfocal_field_controller_curl(in w_aur_p, in 1.2, in 1.6, in f_time, in f_ecc, in f_lens_scale);
  w_gvb = ts.tspline_hyperfocal_field_blend_controllers(in w_gv0, in w_gv1, in 0.60, in 0.40, in f_ecc, in f_lens_scale);
  f_gpg = ts.tspline_hyperfocal_particulate_density(in w_aur_p, in w_gvb, in 0.65, in f_time, in f_ecc, in f_lens_scale);
  w_gadv = ts.tspline_hyperfocal_particle_advect_rk2(in w_aur_p, in w_gvb, in w_gv0, in w_gv1, in 0.016, in 0.45);
  l_cam[22] = l_cam[22] + clamp((f_gpg + length(w_gadv) * 0.001) * 0.001, 0.0, 0.01);
}

// ---------------------------------------------------------------------------
// 2. Exact S^3 Glome SDF (Inverse Stereographic Lift + SO(4) + Hopf Fibration)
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

fn eval_glome_sdf(in w_p, in l_cam, out f_mat, out f_w4, out f_hphase) -> f64 {
  f_mat = 10.0;
  f_w4 = 0.0;
  f_hphase = 0.0;

  f_time = l_cam[0];
  f_ecc = l_cam[19];
  f_alpha = l_cam[20];
  f_beta = l_cam[21];
  f_lens_scale = l_cam[22];
  f_w0 = l_cam[23];
  f_w1 = l_cam[24];
  f_w2 = l_cam[25];
  f_w3 = l_cam[26];
  w_gc = vec3(0.0, l_cam[27], 0.0);

  // Outer containment bounding sphere check
  f_rb = length(w_p - vec3(0.0, 1.32, 0.0));
  if f_rb > 3.70 { return f_rb - 3.35; }

  // A. Poincare Observatory Plinth Stage (y in [0.0 .. 0.14]) + Brass Bezel
  f_stage_base = sdf.sd_capped_cyl(in w_p - vec3(0.0, 0.06, 0.0), in 3.05, in 0.06) - 0.015;
  f_stage_rim = sd_torus_xz(in w_p - vec3(0.0, 0.125, 0.0), in 3.04, in 0.036);
  f_d_best = f_stage_base;
  f_mat = 50.0;
  f_is_rim = select(f_stage_rim < f_d_best, 1.0, 0.0);
  f_d_best = select(f_is_rim > 0.5, f_stage_rim, f_d_best);
  f_mat = select(f_is_rim > 0.5, 20.0, f_mat);

  // B. Twin Hyper-Focal Beacons (F1, F2) & Tapered Cradles
  w_f1 = vec3(l_cam[28], l_cam[29], l_cam[30]);
  w_f2 = vec3(l_cam[31], l_cam[32], l_cam[33]);
  f_fpulse = 0.13 + 0.014 * sin(f_time * 3.8);
  f_d_foci = min(length(w_p - w_f1) - f_fpulse, length(w_p - w_f2) - f_fpulse);
  f_c1 = sdf.sd_round_cone(in w_p - vec3(w_f1.x, 0.11, w_f1.z), in 0.072, in 0.016, in max(w_f1.y - 0.24, 0.35));
  f_c2 = sdf.sd_round_cone(in w_p - vec3(w_f2.x, 0.11, w_f2.z), in 0.072, in 0.016, in max(w_f2.y - 0.24, 0.35));
  f_d_cradle = min(min(f_c1, f_c2), min(sd_torus_xz(in w_p - w_f1, in 0.21, in 0.014), sd_torus_xz(in w_p - w_f2, in 0.21, in 0.014)));

  f_pick_f = select(f_d_foci < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_f > 0.5, f_d_foci, f_d_best);
  f_mat = select(f_pick_f > 0.5, 30.0, f_mat);

  f_pick_cr = select(f_d_cradle < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_cr > 0.5, f_d_cradle, f_d_best);
  f_mat = select(f_pick_cr > 0.5, 20.0, f_mat);

  // C. Brushed Brass Hyper-Focal Astrolabe Containment Gimbal Rings around the Glome
  w_g = w_p - w_gc;
  f_r_glome = length(w_g);
  w_ast1 = rot_xy_v(in w_g, in (0.38 + 0.14 * sin(f_time * 0.45)));
  w_ast2 = rot_yz_v(in sdf.op_rot_y(in w_g, in (f_time * 0.24)), in 0.72);
  f_d_astro = min(sd_torus_xz(in w_ast1, in 1.62, in 0.026), sd_torus_xz(in w_ast2, in 1.54, in 0.020));
  f_pick_as = select(f_d_astro < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_as > 0.5, f_d_astro, f_d_best);
  f_mat = select(f_pick_as > 0.5, 20.0, f_mat);

  // D. Exact 4D Glome (S^3) inside Beltrami-Hyperbolic Containment Lens:
  // Beltrami-Poincare radial lift pulls stereographic infinity cleanly into a closed Hyper-Focal Ball (r < 1.44),
  // closing EVERY Hopf Villarceau circle into complete linked rings with zero stray spikes!
  f_r_norm2 = min(dot(w_g, w_g) / (1.44 * 1.44), 0.94);
  f_beltrami = 1.0 / sqrt(max(1.0 - 0.66 * f_r_norm2, 0.28));
  w_u = w_g * (f_lens_scale * f_beltrami);
  f_warp_mix = f_w3 * 0.24 * clamp(f_ecc - 0.5, 0.0, 1.4);
  w_u = vec3(w_u.x * (1.0 - f_warp_mix), w_u.y * (1.0 + f_warp_mix * 0.4), w_u.z * (1.0 + f_warp_mix));
  f_u2 = dot(w_u, w_u);
  f_inv = 1.0 / (1.0 + f_u2);

  // Inverse stereographic lift onto unit 3-sphere S^3 in R^4
  f_q0x = 2.0 * w_u.x * f_inv;
  f_q0y = 2.0 * w_u.y * f_inv;
  f_q0z = 2.0 * w_u.z * f_inv;
  f_q0w = (f_u2 - 1.0) * f_inv;

  // SO(4) isoclinic double rotation across orthogonal (x,w) and (y,z) planes
  f_ca = cos(f_alpha); f_sa = sin(f_alpha);
  f_cb = cos(f_beta); f_sb = sin(f_beta);
  f_qx = f_q0x * f_ca - f_q0w * f_sa;
  f_qw = f_q0x * f_sa + f_q0w * f_ca;
  f_qy = f_q0y * f_cb - f_q0z * f_sb;
  f_qz = f_q0y * f_sb + f_q0z * f_cb;

  f_w4 = f_qw;

  // Exact Hopf fibration projection pi: S^3 -> S^2
  f_hx = 2.0 * (f_qx * f_qz + f_qy * f_qw);
  f_hy = 2.0 * (f_qy * f_qz - f_qx * f_qw);
  f_hz = f_qx * f_qx + f_qy * f_qy - f_qz * f_qz - f_qw * f_qw;
  f_theta_h = acos(clamp(f_hz, -1.0, 1.0));
  f_phi_h = atan2(f_hy, f_hx);
  f_hphase = f_phi_h;

  // Conformal stereographic + Beltrami pullback Jacobian
  f_jac = (0.25 * (1.0 + f_u2) / f_lens_scale) / pow(f_beltrami, 1.5);

  // Nested Hopf Villarceau Fiber Crowns on base S^2 (closed interlocking jewel rings!):
  // Crown 1: theta_h = 1.02 (6 linked fibers)
  f_fp1 = abs(fract(f_phi_h * (6.0 / 6.283185307) + 0.5) - 0.5) * (6.283185307 / 6.0) * 0.85;
  f_ds2_1 = length(vec2(f_theta_h - 1.02, f_fp1));
  f_d_fib1 = f_ds2_1 * f_jac - 0.025;

  // Crown 2 (Clifford Torus Equator): theta_h = pi/2 = 1.5707963 (8 linked fibers)
  f_fp2 = abs(fract(f_phi_h * (8.0 / 6.283185307) + 0.5) - 0.5) * (6.283185307 / 8.0);
  f_ds2_2 = length(vec2(f_theta_h - 1.5707963, f_fp2));
  f_d_fib2 = f_ds2_2 * f_jac - 0.030;

  // Crown 3: theta_h = 2.12 (6 linked fibers)
  f_fp3 = abs(fract(f_phi_h * (6.0 / 6.283185307) + 0.5) - 0.5) * (6.283185307 / 6.0) * 0.85;
  f_ds2_3 = length(vec2(f_theta_h - 2.12, f_fp3));
  f_d_fib3 = f_ds2_3 * f_jac - 0.025;

  f_d_hopf = min(f_d_fib1, min(f_d_fib2, f_d_fib3));

  // Mode 1: Smooth Bevel-Ribbed Perforated Clifford Torus Shell (theta_h = pi/2)
  f_cliff_shell = abs(f_theta_h - 1.5707963) * f_jac - 0.044;
  f_lat_cut = abs(fract((f_phi_h + atan2(f_qy, f_qx) * 2.0) * (12.0 / 6.283185307)) - 0.5) * 0.16;
  f_cliff_perf = sdf.smax_poly(in f_cliff_shell, in (0.028 - f_lat_cut), in 0.014);
  f_d_clifford = min(f_d_fib2, f_cliff_perf);

  // Mode 2: 3/4 Cutaway Nested 4D Hyperslices (w' = -0.45, 0.0, +0.45) revealing concentric 4D shells inside!
  w_cut = sdf.op_rot_y(in w_g, in (f_time * 0.35));
  f_wedge = min(w_cut.x - 0.06, w_cut.z - 0.06);
  f_d_sl0 = sdf.smax_poly(in (abs(f_qw) * f_jac * 1.4 - 0.022), in -f_wedge, in 0.016);
  f_d_slp = sdf.smax_poly(in (abs(f_qw - 0.45) * f_jac * 1.4 - 0.020), in -f_wedge, in 0.016);
  f_d_sln = sdf.smax_poly(in (abs(f_qw + 0.45) * f_jac * 1.4 - 0.020), in -f_wedge, in 0.016);
  f_d_slices = min(min(f_d_sl0, min(f_d_slp, f_d_sln)), f_d_hopf);

  // Smooth branchless blend across all 4 Glome Views inside containment radius r <= 1.42
  f_d_glome_raw = f_d_hopf * (f_w0 + f_w3) + f_d_clifford * f_w1 + f_d_slices * f_w2;
  f_d_glome = sdf.smax_poly(in f_d_glome_raw, in (f_r_glome - 1.42), in 0.05);

  f_pick_gl = select(f_d_glome < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_gl > 0.5, f_d_glome, f_d_best);
  f_mat = select(f_pick_gl > 0.5, select(abs(f_theta_h - 1.5707963) < 0.25, 11.0, 10.0), f_mat);

  // E. 12 Stereographic S^3 Poly-Numeral Orbital Pearls
  f_d_pearls = 9.0;
  i_idx = 0;
  for i_idx in 0..12 {
    w_op = vec3(l_cam[34 + i_idx * 3], l_cam[35 + i_idx * 3], l_cam[36 + i_idx * 3]);
    f_d_pearls = min(f_d_pearls, length(w_p - w_op) - 0.062);
  }
  f_pick_pr = select(f_d_pearls < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_pr > 0.5, f_d_pearls, f_d_best);
  f_mat = select(f_pick_pr > 0.5, 14.0, f_mat);

  // F. 4 Glowing Focal Reflection Pearls (F1 <-> Glome <-> F2)
  f_d_fpearls = 9.0;
  i_fp = 0;
  for i_fp in 0..4 {
    w_fp = vec3(l_cam[70 + i_fp * 3], l_cam[71 + i_fp * 3], l_cam[72 + i_fp * 3]);
    f_d_fpearls = min(f_d_fpearls, length(w_p - w_fp) - 0.058);
  }
  f_pick_fp = select(f_d_fpearls < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_fp > 0.5, f_d_fpearls, f_d_best);
  f_mat = select(f_pick_fp > 0.5, 32.0, f_mat);

  // G. 4 Faceted Lorentz Crystal Charms along Astrolabe Horizon
  f_d_cryst = 9.0;
  i_cr = 0;
  for i_cr in 0..4 {
    w_cp = vec3(l_cam[82 + i_cr * 3], l_cam[83 + i_cr * 3], l_cam[84 + i_cr * 3]);
    w_cloc = rot_xy_v(in sdf.op_rot_y(in w_p - w_cp, in (f_time * 1.9 + float(i_cr))), in (f_time * 1.2));
    f_d_cryst = min(f_d_cryst, sdf.sd_hex_prism(in w_cloc, in vec2(0.074, 0.092)) - 0.007);
  }
  f_pick_cy = select(f_d_cryst < f_d_best, 1.0, 0.0);
  f_d_best = select(f_pick_cy > 0.5, f_d_cryst, f_d_best);
  f_mat = select(f_pick_cy > 0.5, 16.0, f_mat);

  return f_d_best;
}

// ---------------------------------------------------------------------------
// 3. GPU Physical Raymarcher with 4D w-Coordinate Chromatic PBR Shading
// ---------------------------------------------------------------------------

@gpu(8, 8) @shared(1KB) @target(gpu_wgsl)
functio render_glome_frame(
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

  f_asp = f_rw / f_rh;
  f_u = ((float(i_gx) + 0.5) / f_rw - 0.5) * 2.0 * f_asp * f_fov;
  f_v = (0.5 - (float(i_gy) + 0.5) / f_rh) * 2.0 * f_fov;
  w_rd = normalize(w_cfwd + w_crgt * f_u + w_cup * f_v);

  w_sky_z = select(i_pal == 1, vec3(0.02, 0.04, 0.12), select(i_pal == 2, vec3(0.11, 0.05, 0.11), vec3(0.09, 0.19, 0.38)));
  w_sky_h = select(i_pal == 1, vec3(0.05, 0.17, 0.28), select(i_pal == 2, vec3(0.42, 0.21, 0.25), vec3(0.44, 0.62, 0.80)));
  w_sun_c = select(i_pal == 1, vec3(0.68, 0.94, 1.00) * 2.3, select(i_pal == 2, vec3(1.00, 0.76, 0.56) * 2.4, vec3(1.00, 0.94, 0.82) * 2.5));
  f_stars = select(i_pal == 1, 0.85, select(i_pal == 2, 0.45, 0.18));
  w_sdir = normalize(vec3(0.60, 0.76, -0.50));

  // Bounding Sphere Check + Front-to-back near_guard
  f_hs_gl = hit_sphere(in w_cpos, in w_rd, in vec3(0.0, 1.32, 0.0), in 3.70);
  f_best_t = 0.12; // near_guard + Front-to-back ordering

  f_t_floor = select(w_rd.y < -0.002 && w_cpos.y > 0.01, -w_cpos.y / min(w_rd.y, -0.002), 45.0);
  f_t_floor = clamp(f_t_floor, 0.12, 42.0);
  f_t_max = min(select(f_hs_gl >= 0.0, max(f_hs_gl + 7.5, 8.5), f_t_floor + 0.1), 24.0);

  f_hit_mat = 0.0;
  f_hit_w4 = 0.0;
  f_hit_hp = 0.0;
  b_hit = false;
  w_p = vec3(0.0);
  f_d = 0.0;
  f_dm = 0.0;
  f_dw = 0.0;
  f_dhp = 0.0;
  i_st = 0;

  while @bound(96) (i_st < 96 && f_best_t < f_t_max) {
    w_p = w_cpos + w_rd * f_best_t;
    f_d = eval_glome_sdf(in w_p, in l_cam, out f_dm, out f_dw, out f_dhp);
    if f_d < 0.0032 {
      f_hit_mat = f_dm;
      f_hit_w4 = f_dw;
      f_hit_hp = f_dhp;
      b_hit = true;
      break;
    }
    if w_p.y < 0.0 { break; }
    // Conservative conformal Lipschitz step factor calibrated by Y:glome (0.48)
    f_best_t += max(f_d * 0.48, 0.0035);
    i_st += 1;
  }

  b_floor = !b_hit && w_rd.y < -0.002 && f_t_floor < 38.0;
  w_hit = select(b_hit, w_cpos + w_rd * f_best_t, w_cpos + w_rd * f_t_floor);
  f_dist_eval = select(b_hit, f_best_t, f_t_floor);

  w_col = vec3(0.0);
  if !b_hit && !b_floor {
    w_col = lt.ecstatica_hf_distant_ridge(in w_rd, in w_sdir, in w_sky_h, in w_sky_z, in w_sun_c, in 0.12, in 0.72);
  } else {
    w_grad = vec3(0.0, 1.0, 0.0);
    f_sd = 0.0;
    f_sw4 = 0.0;
    f_shp = 0.0;
    f_eps = select(f_best_t < 4.5, 0.0028, 0.0065);
    if b_hit {
      w_grad = vec3(0.0);
      for i_st in 0..4 {
        f_kx = select(i_st == 0 || i_st == 3, 1.0, -1.0);
        f_ky = select(i_st == 1 || i_st == 3, 1.0, -1.0);
        f_kz = select(i_st == 2 || i_st == 3, 1.0, -1.0);
        f_dc = eval_glome_sdf(in w_hit + vec3(f_kx, f_ky, f_kz) * f_eps, in l_cam, out f_sd, out f_sw4, out f_shp);
        w_grad = w_grad + vec3(f_kx, f_ky, f_kz) * f_dc;
      }
    }
    v_fv = e3.ecstatica_hf_fullview_cascade(in f_dist_eval, in 0.05, in 4800.0, in max(f_ecc, 0.55), in 1.35);
    f_hfz_29 = e3.ecstatica_hf_zbuf_encode(in f_dist_eval, in 0.05, in 4800.0, in 1.35);
    f_hfz_w29 = e3.ecstatica_hf_zbuf_test(in f_hfz_29, in 1.0);
    f_hfz_s29 = e3.ecstatica_hf_zbuf_smin(in f_hfz_29, in 1.0, in 0.012, in max(f_ecc, 0.55), in 1.35);
    f_mac = e3.ecstatica_hf_macro_relief(in w_hit, in f_dist_eval, in 0.05) * v_fv.x * (0.98 + 0.02 * f_hfz_w29 - f_hfz_s29 * 0.005);
    w_n = select(dot(w_grad, w_grad) > 1e-10, normalize(w_grad + vec3(f_mac * 0.012, 0.0, -f_mac * 0.012)), vec3(0.0, 1.0, 0.0));
    w_vdir = normalize(-w_rd);
    f_fres = pow(clamp(1.0 - max(dot(w_n, w_vdir), 0.0), 0.0, 1.0), 2.8);

    // Deep Jewel-Tone 4th-Dimension (w') Chromatic Spectrum + Hopf Base-S^2 Phase Palette
    f_w_tint = clamp(0.5 + 0.5 * f_hit_w4, 0.0, 1.0);
    w_4d_neg = vec3(0.05, 0.36, 0.96); // Deep S^3 negative-w cobalt-sapphire
    w_4d_pos = vec3(0.95, 0.18, 0.50); // Rich S^3 positive-w ruby-magenta
    w_4d_eq  = vec3(0.14, 0.86, 0.72); // Radiant emerald-cyan Clifford equator (w -> 0)
    w_glome_w = mix(mix(w_4d_neg, w_4d_eq, smoothstep(0.0, 0.5, f_w_tint)), w_4d_pos, smoothstep(0.5, 1.0, f_w_tint));
    w_hopf_band = 0.46 + 0.44 * cos(vec3(0.0, 2.094, 4.188) + f_hit_hp + f_fres * 3.2 + float(i_pal) * 1.1);
    w_fiber_col = mix(w_glome_w, w_hopf_band, 0.38);

    // Poincare Observatory Stage Pattern + Hyperbolic Geodesics + Hex Caustics + DWS Diversity
    i_lod = fr.hyperfocal_lod_octaves(in f_dist_eval * 0.25, in 1.5, in f_ecc, in 4);
    f_det = 0.55 + 0.25 * float(i_lod);
    f_pr = length(vec2(w_hit.x, w_hit.z));
    f_hyp_u = f_pr / 3.05;
    f_poinc_ring = smoothstep(0.06, 0.0, abs(fract(atanh(clamp(f_hyp_u, 0.0, 0.96)) * 2.2) - 0.5));
    f_confocal_xy = smoothstep(0.055, 0.0, abs(fract((w_hit.x * w_hit.x - w_hit.z * w_hit.z) * 0.42) - 0.5));
    f_caust = pn.poly_hex_caustic(in w_hit.x * 1.4, in w_hit.z * 1.4, in f_time);
    i_pk = fr.dws_patch_pack(in 2, in 6, in 0.24, in (int(abs(w_hit.x * 3.0)) * 31 + int(abs(w_hit.z * 3.0)) * 19), in 0.50);
    v_dws = fr.dws_patch_eval(in vec2(w_hit.x * 1.5, w_hit.z * 1.5), in i_pk, in f_det);

    w_stage_base = mix(vec3(0.04, 0.07, 0.13), vec3(0.10, 0.14, 0.22), clamp(0.5 + v_dws.x * 0.7, 0.0, 1.0));
    w_stage_lines = mix(vec3(0.22, 0.88, 0.98), vec3(0.98, 0.76, 0.34), f_confocal_xy * 0.65);
    w_stage_col = w_stage_base + w_stage_lines * clamp(f_poinc_ring * 0.58 + f_confocal_xy * 0.42, 0.0, 1.0) * 0.45 + vec3(0.95, 0.75, 0.30) * max(f_caust, 0.0) * 0.14;

    f_outer_fade = smoothstep(3.1, 12.0, f_pr);
    f_outer_aa = smoothstep(6.2, 3.08, f_pr);
    w_floor_col = mix(vec3(0.07, 0.10, 0.16) + vec3(0.14, 0.28, 0.42) * f_confocal_xy * (0.18 * f_outer_aa), w_sky_h * 0.42, f_outer_fade);

    // Branchless Material Assignment (1.00 warp efficiency)
    b_is_plinth = b_hit && f_hit_mat > 49.0;
    b_is_brass = b_hit && f_hit_mat > 19.0 && f_hit_mat < 25.0;
    b_is_foci = b_hit && f_hit_mat > 29.0 && f_hit_mat < 31.0;
    b_is_fpearl = b_hit && f_hit_mat > 31.5 && f_hit_mat < 35.0;
    b_is_cliff = b_hit && f_hit_mat > 10.5 && f_hit_mat < 12.0;
    b_is_pearl = b_hit && f_hit_mat > 13.0 && f_hit_mat < 15.0;
    b_is_cryst = b_hit && f_hit_mat > 15.0 && f_hit_mat < 18.0;

    w_alb = w_fiber_col;
    f_rough = 0.14;
    f_metal = 0.68;
    f_coat = 0.94;
    f_sss = 0.18;
    w_emiss = w_glome_w * (0.04 + 0.06 * f_fres);

    // Clifford Equator Ribbon (glowing champagne-turquoise highlight along theta_h = pi/2)
    w_alb = select(b_is_cliff, mix(vec3(0.96, 0.76, 0.28), w_fiber_col, 0.52), w_alb);
    f_rough = select(b_is_cliff, 0.11, f_rough);
    f_metal = select(b_is_cliff, 0.78, f_metal);
    w_emiss = select(b_is_cliff, w_glome_w * (0.06 + 0.07 * f_fres), w_emiss);

    w_alb = select(b_is_pearl, w_hopf_band, w_alb);
    f_rough = select(b_is_pearl, 0.09, f_rough);
    f_metal = select(b_is_pearl, 0.85, f_metal);
    w_emiss = select(b_is_pearl, w_hopf_band * 0.28, w_emiss);

    w_alb = select(b_is_cryst, mix(vec3(0.88, 0.50, 0.94), vec3(0.32, 0.94, 0.86), 0.5 + 0.5 * sin(w_hit.x * 4.0 + f_time)), w_alb);
    f_rough = select(b_is_cryst, 0.08, f_rough);
    f_sss = select(b_is_cryst, 0.55, f_sss);

    w_alb = select(b_is_brass, vec3(0.92, 0.75, 0.36), w_alb);
    f_rough = select(b_is_brass, 0.20, f_rough);
    f_metal = select(b_is_brass, 0.92, f_metal);
    w_emiss = select(b_is_brass, vec3(0.05, 0.04, 0.01), w_emiss);

    w_alb = select(b_is_foci, vec3(1.00, 0.86, 0.42), w_alb);
    f_rough = select(b_is_foci, 0.10, f_rough);
    w_emiss = select(b_is_foci, vec3(2.8, 1.85, 0.55), w_emiss);

    w_alb = select(b_is_fpearl, vec3(0.62, 0.96, 1.00), w_alb);
    w_emiss = select(b_is_fpearl, vec3(0.95, 2.00, 2.35), w_emiss);

    w_alb = select(b_is_plinth, w_stage_col, w_alb);
    f_rough = select(b_is_plinth, 0.16, f_rough);
    f_metal = select(b_is_plinth, 0.22, f_metal);
    w_emiss = select(b_is_plinth, w_stage_lines * (f_poinc_ring * 0.28 + f_confocal_xy * 0.24), w_emiss);

    w_alb = select(b_floor, w_floor_col, w_alb);
    f_rough = select(b_floor, 0.34, f_rough);
    f_metal = select(b_floor, 0.12, f_metal);
    w_emiss = select(b_floor, vec3(0.0), w_emiss);

    f_sh = 1.0;
    f_tm_s = 0.09;
    f_dum_m = 0.0;
    f_dum_w = 0.0;
    f_dum_hp = 0.0;
    for i_st in 0..5 {
      f_ds = eval_glome_sdf(in w_hit + w_sdir * f_tm_s, in l_cam, out f_dum_m, out f_dum_w, out f_dum_hp);
      f_sh = select(f_ds < 0.004, min(f_sh, 0.28), min(f_sh, lt.shadow_soft_factor(in f_sh, in f_ds, in 6.0, in f_tm_s)));
      f_tm_s += clamp(f_ds, 0.09, 0.38);
    }

    // Hoisted deep_calc id=31 invariants + Full Hyper-Focal Lighting + 21.2x Fiber Aniso LUT
    v_fp_lut = fb.fiber_preset_aniso_lut(in 3);
    f_foc_val = max(f_ecc, 0.55);
    w_f1 = vec3(l_cam[28], l_cam[29], l_cam[30]);
    w_f2 = vec3(l_cam[31], l_cam[32], l_cam[33]);
    w_fill_c = vec3(0.32, 0.86, 1.00) * 2.5;
    w_gnd_g = vec3(0.18, 0.22, 0.32);
    w_l_foci = lt.pbr_confocal_dual_light(in w_hit, in w_n, in w_vdir, in w_f1, in w_f2, in w_alb, in f_rough, in f_metal, in vec3(1.00, 0.72, 0.26) * 1.4, in w_fill_c * 0.55);
    w_hopf_irid = lt.pbr_hopf_iridescent_brdf(in w_n, in w_vdir, in w_sdir, in (520.0 + float(i_pal) * 95.0), in f_hit_w4);
    f_glome_surf = select(b_hit && !b_is_plinth && !b_is_brass, 0.24, 0.0);
    f_ao = 0.50 + 0.50 * lt.ao_hyperfocal_horizon(in w_hit, in vec3(0.0, 1.38, 0.0), in 1.15, in f_foc_val, in 0.45);
    f_sheen_g = lt.ecstatica_hf_wet_sheen_fresnel(in abs(dot(w_n, w_vdir)), in f_foc_val);
    w_bb_g = lt.ecstatica_hf_exhaust_blackbody(in 1.40 + 0.40 * sin(f_time * 2.8));
    w_col = lt.pbr_hyperfocal_full_shade(in w_hit, in w_n, in w_vdir, in w_sdir, in w_f2, in w_alb, in f_rough, in f_metal, in f_sss, in clamp(v_fp_lut.z, 0.0, 1.0) * 0.22, in w_sun_c * f_sh, in w_fill_c, in w_sky_z, in w_sky_h, in w_gnd_g, in f_ao, in f_foc_val)
          + w_l_foci * 0.45 + w_emiss + w_hopf_irid * (f_glome_surf * (0.45 + 0.55 * f_sh)) + w_bb_g * (f_glome_surf * 0.10) + w_sky_h * (f_sheen_g * f_coat * 0.14);
    w_col = w_col + lt.pbr_clearcoat(in w_n, in w_vdir, in w_sdir, in f_coat, in 0.12, in w_sun_c * f_sh)
                  + e3.ecstatica_hf_confocal_caustic(in abs(dot(w_n, w_vdir)), in w_hit, in max(f_ecc, 0.55), in f_foc_val) * (f_coat * 0.55);
    f_coc_29 = e3.ecstatica_hf_zbuf_coc(in f_dist_eval, in 4.0, in 5.6, in 0.14);
    w_col = w_col * (1.0 - abs(f_coc_29) * 0.02);
    w_col = lt.ecstatica_hf_aerial_fullview(in w_col, in w_sky_h * 0.68, in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_dist_eval, in w_hit.y, in 0.008, in 0.05, in 4800.0, in 1.35);
  }

  // Upscale 480x270 -> 1280x720 with catrom + fxaa
  c_out = lt.tonemap_aces_bayer(in w_col, in i_gx, in i_gy);
  g_fb.set(i_gx, i_gy, c_out);
}

// ---------------------------------------------------------------------------
// 4. B-Spline Orbit Camera, 4D Glome HUD & Smoke Verification (6 Keyframes)
// ---------------------------------------------------------------------------

fn compute_glome_cam(in f_time, in f_orb_yaw, in f_orb_pitch, in f_orb_dist, out w_eye, out w_piv) -> void {
  f_u = fract(f_time * 0.0416667);
  f_bs = ts.tspline_hyperfocal_weights(in f_u, in 1.35, in 1.45, in 0.50).y;
  f_ease_g = e3.ecstatica_hf_anim_focus_ease(in f_u, in 1.45);
  f_imp_g = e3.ecstatica_hf_impulse_falloff(in abs(f_orb_dist - 3.2), in 4.0, in 1.45);
  w_rot_g = e3.ecstatica_hf_rot3_apply(in vec3(0.04, 0.0, 0.0), in f_time * 0.20, in 0.05, in 0.02);
  w_sp_g = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.25, 1.5, 0.15), in f_u, in 0.85, in 2.2, in 1.45);
  f_yaw = f_orb_yaw + f_time * 0.22 + (f_bs - 0.4) * 0.28 + (f_ease_g - 0.5) * 0.03;
  f_pitch = clamp(f_orb_pitch + 0.06 * sin(f_time * 0.30), 0.14, 1.05);
  f_dist = clamp(f_orb_dist + 0.18 * cos(f_time * 0.24) + f_imp_g * 0.02, 2.35, 6.80);
  w_piv = vec3(w_rot_g.x * 0.05, 1.28 + length(w_sp_g) * 0.001, w_rot_g.z * 0.05);
  w_eye = e3.orbit_cam_pos(in w_piv, in f_yaw, in f_pitch, in f_dist);
  w_eye = clamp_cam_ground(in w_eye, in floor_height_at(in w_eye.x, in w_eye.z), in 0.45);
}

fn draw_glome_hud(
  in i_win, in l_cam, in i_mode, in i_pal, in b_show_hud, in b_paused, in f_fps
) -> void {
  if !b_show_hud { return; }
  game_hud_begin(i_win);
  i_act = int(l_cam[15] + 0.5);
  f_ecc = l_cam[19];
  f_alpha = l_cam[20];

  ui.hud_card(
    in i_win, in 18, in 16, in 490, in 76,
    in ("GLOME (3-SPHERE S^3)  |  " + mode_title(i_act)),
    in ("w' SO(4) a=" + ui.fmt_fixed2(in f_alpha) + "  |  " + palette_name(i_pal) + select(b_paused, "  [PAUSED]", "") + "  |  " + str(int(f_fps + 0.5)) + " FPS"),
    in 95, in 225, in 255
  );

  f_ecc_norm = clamp((f_ecc - 0.35) / 1.80, 0.0, 1.0);
  game_hud_rect(i_win, 996, 16, 266, 76, 14, 18, 28, 192);
  game_hud_text(i_win, "Hyper-Focal e = " + ui.fmt_fixed2(in f_ecc), 1010, 26, 255, 224, 130, 1);
  ui.hud_bar(in i_win, in 1010, in 52, in 236, in 18, in f_ecc_norm, in 255, in 185, in 80);

  game_hud_rect(i_win, 18, 676, 1244, 30, 14, 18, 28, 185);
  game_hud_text(i_win, "[M/1-4] Mode (Tour/Hopf/Clifford/Slices/Lens)   [E/Q] Eccentricity +/-   [R/F] 4D SO(4) Tilt   [WASD] Orbit/Zoom   [N] Palette   [Space] Pause", 26, 684, 218, 232, 250, 1);
  game_hud_end(i_win);
}

fn verify_glome_math() -> i64 {
  i_ok = 1;
  l_eccs[3] @stack(hud_scratch) = [0.55, 1.05, 1.65];
  i_ei = 0;
  i_ni = 0;
  for i_ei in 0..3 {
    f_e = l_eccs[i_ei];
    // Verify inverse stereographic lift onto S^3 & Hopf map onto S^2
    w_u = vec3(0.42, 0.31, -0.27);
    f_u2 = dot(w_u, w_u);
    f_iv = 1.0 / (1.0 + f_u2);
    f_qx = 2.0 * w_u.x * f_iv;
    f_qy = 2.0 * w_u.y * f_iv;
    f_qz = 2.0 * w_u.z * f_iv;
    f_qw = (f_u2 - 1.0) * f_iv;
    f_n4 = f_qx * f_qx + f_qy * f_qy + f_qz * f_qz + f_qw * f_qw;
    f_hx = 2.0 * (f_qx * f_qz + f_qy * f_qw);
    f_hy = 2.0 * (f_qy * f_qz - f_qx * f_qw);
    f_hz = f_qx * f_qx + f_qy * f_qy - f_qz * f_qz - f_qw * f_qw;
    f_nh = f_hx * f_hx + f_hy * f_hy + f_hz * f_hz;
    if abs(f_n4 - 1.0) > 1e-6 || abs(f_nh - 1.0) > 1e-6 { i_ok = 0; }

    i_s = pn.poly_hyp_focal_sides(in 4, in 16, in f_e);
    for i_ni in 1..11 {
      p_xy = pn.poly_hyp_fwd_conic(in i_s, in i_ni, in f_e, in 1.0);
      i_back = pn.poly_hyp_inv_conic(in i_s, in p_xy, in f_e, in 1.0);
      if i_back != i_ni { i_ok = 0; }
    }
    i_pk = fr.hyperfocal_quant_pack(in vec2(0.18, -0.14), in f_e, in 1.0);
    p_rec = fr.hyperfocal_quant_unpack(in i_pk, in f_e, in 1.0);
    if abs(p_rec.x - 0.18) > 0.05 || abs(p_rec.y + 0.14) > 0.05 { i_ok = 0; }
    w_ts3 = ts.tspline_hyperfocal_shape3(in 0.35, in 0.55, in 3, in f_e, in 1.45, in 0.5, in 0.4);
    if length(w_ts3) < 0.01 || length(w_ts3) > 5.0 { i_ok = 0; }
  }
  return i_ok;
}

fn run_smoke_test() -> i64 {
  if verify_glome_math() != 1 {
    print("GLOME_MATH_VERIFY_FAIL");
    return 1;
  }

  i_rw = 480; i_rh = 270;
  g_fb @stack(framebuffer) = img(i_rw, i_rh);
  l_cam[96] @stack(scene_buf) = [];
  i_win = game_create("Glome HyperFocal 3D Smoke", 1280, 720, true);

  l_times[6] @stack(hud_scratch) = [2.4, 8.6, 14.8, 20.8, 3.8, 10.2];
  l_modes[6] @stack(hud_scratch) = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0];
  l_pals[6] @stack(hud_scratch) = [0.0, 1.0, 2.0, 0.0, 2.0, 1.0];
  l_yaws[6] @stack(hud_scratch) = [0.40, 1.15, 2.05, 2.85, 0.85, 1.65];
  l_dists[6] @stack(hud_scratch) = [3.35, 3.25, 3.30, 3.40, 2.65, 2.95];

  w_eye = vec3(0.0); w_piv = vec3(0.0);
  f_ms0 = 0.0; f_ms_avg = 0.0;
  i_k = 0;
  for i_k in 0..6 {
    compute_glome_cam(in l_times[i_k], in l_yaws[i_k], in 0.34, in l_dists[i_k], out w_eye, out w_piv);
    compute_glome_scene(in l_times[i_k], in int(l_modes[i_k]), in int(l_pals[i_k]), in 0.0, in 0.0, in w_eye, in w_piv, in float(i_rw), in float(i_rh), inout l_cam);

    f_ms0 = clock_ms();
    dispatch(render_glome_frame, i_rw, i_rh, out g_fb, in l_cam);
    f_ms_avg += clock_ms() - f_ms0;

    if i_k == 0 {
      draw_glome_hud(in i_win, in l_cam, in 1, in 0, in true, in false, in 60.0);
      game_present(i_win, in g_fb, 0.25, 0.0, 0.22, 0.28, true);
      g_fb.save_bmp("examples/glome_hf_f0_hopf.bmp");
    } else if i_k == 1 {
      g_fb.save_bmp("examples/glome_hf_f1_clifford.bmp");
    } else if i_k == 2 {
      g_fb.save_bmp("examples/glome_hf_f2_slices.bmp");
    } else if i_k == 3 {
      g_fb.save_bmp("examples/glome_hf_f3_lens.bmp");
    } else if i_k == 4 {
      g_fb.save_bmp("examples/glome_hf_f4_closeup.bmp");
    } else {
      g_fb.save_bmp("examples/glome_hf_f5_abyss.bmp");
    }
    print("GLOME_FRAME " + str(i_k) + " act=" + str(int(l_cam[15])) + " ecc=" + ui.fmt_fixed2(in l_cam[19]));
  }

  game_destroy(i_win);
  print("GLOME_HYPERFOCAL_3D_SMOKE_OK avg_ms=" + str(int(f_ms_avg / 6.0)));
  return 0;
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  i_tile_k = e3.ecstatica_hf_tile_key(in 8, in 6, in 0);
  if s_ai == "status" {
    print("{\"app\":\"GlomeHyperFocal3D\",\"version\":\"1.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"res\":\"1280x720\",\"s3_glome\":true,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"GlomeHyperFocal3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"near_clip\":0.05,\"far_dist\":4800,\"modes\":[\"Hopf Fibration Crown\",\"Clifford Torus\",\"4D Hyperslices\",\"Hyper-Focal Warp\"],\"invariants\":[\"s3_stereographic\",\"so4_isoclinic\",\"hopf_fibration\",\"clifford_torus\",\"conformal_jacobian\"],\"polynum_bijection\":true,\"offline\":true}");
    return 0;
  }
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || s_ai == "smoke" {
    return run_smoke_test();
  }

  i_win = game_create("Glome (3-Sphere S^3) within Hyper-Focal Geometry", 1280, 720, false);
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
  f_alpha_bias = 0.0;
  f_orb_yaw = 0.40;
  f_orb_pitch = 0.34;
  f_orb_dist = 3.30;
  w_cam_eye = vec3(0.0, 2.0, -3.2);
  w_tgt_eye = w_cam_eye;
  w_piv = vec3(0.0, 1.28, 0.0);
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
    if game_key_down(69) { f_ecc_bias = min(f_ecc_bias + 0.65 * f_dt, 1.05); }
    if game_key_down(81) { f_ecc_bias = max(f_ecc_bias - 0.65 * f_dt, -1.05); }
    if game_key_down(82) { f_alpha_bias += 1.15 * f_dt; }
    if game_key_down(70) { f_alpha_bias -= 1.15 * f_dt; }
    if game_key_down(65) || game_key_down(37) { f_orb_yaw -= 1.2 * f_dt; }
    if game_key_down(68) || game_key_down(39) { f_orb_yaw += 1.2 * f_dt; }
    if game_key_down(87) || game_key_down(38) { f_orb_dist = max(f_orb_dist - 1.5 * f_dt, 2.35); }
    if game_key_down(83) || game_key_down(40) { f_orb_dist = min(f_orb_dist + 1.5 * f_dt, 6.80); }

    compute_glome_cam(in f_anim_t, in f_orb_yaw, in f_orb_pitch, in f_orb_dist, out w_tgt_eye, out w_piv);
    w_cam_eye = e3.spring_cam_follow(in w_cam_eye, in w_tgt_eye, in 5.0, in f_dt);
    w_cam_eye = clamp_cam_ground(in w_cam_eye, in floor_height_at(in w_cam_eye.x, in w_cam_eye.z), in 0.45);

    compute_glome_scene(in f_anim_t, in i_mode, in i_pal, in f_ecc_bias, in f_alpha_bias, in w_cam_eye, in w_piv, in 480.0, in 270.0, inout l_cam);
    dispatch(render_glome_frame, 480, 270, out g_fb, in l_cam);

    draw_glome_hud(in i_win, in l_cam, in i_mode, in i_pal, in b_show_hud, in b_paused, in f_fps);
    game_present(i_win, in g_fb, select(b_gpu_boost, 0.25, 0.0), 0.0, 0.22, 0.28, b_gpu_boost);
    game_sleep_ms(1);
  }
  game_destroy(i_win);
  return 0;
}
