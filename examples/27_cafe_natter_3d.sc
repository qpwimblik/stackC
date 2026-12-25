// The Corner Cafe — Two Ladies Having a Natter (Standalone .SAE 3D Animation)
// Expressive 24s conversational loop between Clara (burgundy cardigan, chestnut bob)
// and Maeve (ochre knit, sage scarf, tortoiseshell glasses, silver chignon) over tea
// & warm croissants in a sunlit oak-and-plaster corner cafe.

@app(name: "CafeNatter3D", version: "1.0", kind: "demo", icon: "proc:studio", ai_actions: "status,smoke,inspect");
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
include "std/fractal" as fr;
include "std/tspline" as ts;
include "std/fiber" as fb;
include "std/appkit" as ui;

@components {
  sdf: +[sd_capsule, sd_round_cone, sd_capped_cyl, sd_round_box, sd_hex_prism, smin_poly, smax_poly, op_rot_y];
  lt: +[pbr_ggx_direct, pbr_hyperfocal_ibl_gi, pbr_hyperfocal_full_shade, pbr_sss_wrap, pbr_clearcoat, sky_atmo_sun, ecstatica_hf_sky_fullview, ecstatica_hf_distant_ridge, ecstatica_hf_aerial_fullview, ao_hyperfocal_horizon, shadow_soft_factor, fog_aerial, tonemap_aces_bayer, pbr_confocal_dual_light, pbr_hopf_iridescent_brdf, ecstatica_hf_hair_marschner, ecstatica_hf_wet_sheen_fresnel];
  e3: +[orbit_cam_pos, spring_cam_follow, cam_basis_right, ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_tile_key, ecstatica_hf_cull_bal32, ecstatica_hf_anim_focus_ease, ecstatica_hf_cantilever_sway, ecstatica_hf_ballistic_drag_pos, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin, ecstatica_hf_zbuf_coc, ecstatica_hf_confocal_caustic];
  ab: +[altbt_fullview_tier_key, altbt_bal32_cull_and];
  fr: +[dws_patch_pack, dws_patch_eval, hyperfocal_lod_octaves];
  ts: +[bspline_basis, tspline_hyperfocal_weights, tspline_hyperfocal_lobe_sdf, tspline_ray_tube_hit, tspline_ray_lathe_hit, tspline_smin_hit, tspline_hyperfocal_field_controller_vortex, tspline_hyperfocal_field_controller_curl, tspline_hyperfocal_field_blend_controllers, tspline_hyperfocal_particulate_density, tspline_hyperfocal_particle_advect_rk2];
  fb: +[hf_fiber_comb_tangent, hf_fiber_micro_normal, hf_fiber_fur_coat_shade, fiber_preset_aniso_lut];
  ui: +[hud_card, hud_bar, fmt_fixed2];
}

// ---------------------------------------------------------------------------
// 1. Conversational Storytelling Beats, Lip/Eye/Hand Choreography & Camera Spline
// ---------------------------------------------------------------------------

fn floor_height_at(in f_x, in f_z) -> f64 => 0.0;
fn clamp_cam_ground(in w_eye, in f_floor_y, in f_min_clear) -> vec3 => vec3(w_eye.x, max(w_eye.y, f_floor_y + max(f_min_clear, 0.15)), w_eye.z);

fn beat_subtitle(in i_beat) -> str {
  if i_beat == 0 {
    return "Clara: \"...and you should have seen the robin pinch the last scone right off the sill!\"";
  } else if i_beat == 1 {
    return "Clara & Maeve share a warm laugh over fresh Earl Grey.";
  } else if i_beat == 2 {
    return "Maeve: \"Wait till I tell you what Arthur planted beside the greenhouse!\"";
  } else {
    return "Afternoon sunbeams drift across the cafe table as steam curls from their cups.";
  }
}

fn mood_label(in i_mood) -> str {
  if i_mood == 1 { return "Golden Afternoon"; }
  if i_mood == 2 { return "Cozy Rainy Dusk"; }
  return "Morning Sun";
}

fn cam_label(in i_cam) -> str {
  if i_cam == 1 { return "Wide 2-Shot"; }
  if i_cam == 2 { return "Clara Close-Up"; }
  if i_cam == 3 { return "Maeve Close-Up"; }
  if i_cam == 4 { return "Table & Steam"; }
  return "Auto Director";
}

fn compute_natter_pose(
  in f_time, in i_mood, in w_eye, in w_piv, in f_fb_w, in f_fb_h,
  inout l_cam
) -> void {
  l_cam.clear();
  for i_i in 0..64 { l_cam.push(0.0); }

  f_cyc = fract(f_time / 24.0) * 24.0;
  i_beat = 3;
  if f_cyc < 6.0 { i_beat = 0; }
  else if f_cyc < 12.0 { i_beat = 1; }
  else if f_cyc < 18.0 { i_beat = 2; }

  // Beat weights with smooth bell transitions
  f_w_b0 = smoothstep(0.0, 0.9, f_cyc) * (1.0 - smoothstep(5.2, 6.2, f_cyc));
  f_w_b1 = smoothstep(5.8, 6.8, f_cyc) * (1.0 - smoothstep(11.0, 12.0, f_cyc));
  f_w_b2 = smoothstep(11.8, 12.8, f_cyc) * (1.0 - smoothstep(17.2, 18.2, f_cyc));
  f_w_b3 = smoothstep(17.8, 18.8, f_cyc) * (1.0 - smoothstep(23.0, 24.0, f_cyc));

  // Shared laugh & natural blinks
  f_laugh = smoothstep(6.0, 6.7, f_cyc) * (1.0 - smoothstep(7.7, 8.6, f_cyc));
  f_bc_ph = fract(f_time / 3.7);
  f_bm_ph = fract((f_time + 1.4) / 4.3);
  f_blink_c = select(f_bc_ph > 0.955, 1.0, 0.0);
  f_blink_m = select(f_bm_ph > 0.955, 1.0, 0.0);

  // Talking mouth modulation + Tea sip envelopes
  f_clara_sip = smoothstep(7.8, 8.9, f_cyc) * (1.0 - smoothstep(10.0, 11.2, f_cyc));
  f_maeve_sip = smoothstep(19.2, 20.4, f_cyc) * (1.0 - smoothstep(21.6, 22.8, f_cyc));

  f_clara_talk = (f_w_b0 + f_w_b3 * 0.45) * (0.5 + 0.5 * sin(f_time * 9.5 + sin(f_time * 3.1)));
  f_maeve_talk = (f_w_b2 + f_w_b1 * 0.35) * (0.5 + 0.5 * sin(f_time * 8.8 + cos(f_time * 2.7)));

  // Head nods & warm conversational tilts
  f_c_nod = 0.05 * sin(f_time * 2.3) + 0.08 * f_w_b0 - 0.10 * f_clara_sip + 0.06 * f_laugh * sin(f_time * 12.0);
  f_c_yaw = 0.14 * sin(f_time * 0.9) - 0.08 * f_w_b1;
  f_m_nod = 0.06 * sin(f_time * 2.1 + 1.2) + 0.09 * f_w_b2 - 0.10 * f_maeve_sip + 0.06 * f_laugh * sin(f_time * 12.0 + 0.5);
  f_m_yaw = 0.13 * sin(f_time * 0.85 + 1.8) + 0.08 * f_w_b2;

  f_c_lean = 0.07 * f_w_b0 + 0.05 * f_laugh * sin(f_time * 9.0) + 0.03 * sin(f_time * 1.4);
  f_m_lean = 0.08 * f_w_b2 + 0.05 * f_laugh * sin(f_time * 9.0 + 0.4) + 0.03 * sin(f_time * 1.3 + 0.7);

  // Teacup positions (resting smoothly on saucers or lifted to lips during sip)
  w_cup_c_rest = vec3(-0.41, 0.80, -0.07);
  w_cup_c_sip = vec3(-0.55, 1.13, -0.01);
  w_cup_c = mix(w_cup_c_rest, w_cup_c_sip, f_clara_sip);

  w_cup_m_rest = vec3(0.41, 0.80, 0.07);
  w_cup_m_sip = vec3(0.55, 1.13, 0.01);
  w_cup_m = mix(w_cup_m_rest, w_cup_m_sip, f_maeve_sip);

  // Articulated Hand Coordinates (conversational arcs + cup holding)
  w_ch_r_rest = vec3(-0.44, 0.80, -0.14);
  w_ch_r_gest = vec3(-0.34, 0.95 + 0.06 * sin(f_time * 4.2), -0.19 + 0.05 * cos(f_time * 3.1));
  w_ch_r = mix(w_ch_r_rest, w_ch_r_gest, clamp(f_w_b0 * 0.92 + f_w_b3 * 0.45, 0.0, 1.0));
  w_ch_r = mix(w_ch_r, w_cup_c + vec3(0.03, 0.01, -0.04), f_clara_sip);

  w_ch_l = vec3(-0.48 + 0.04 * f_w_b0 * sin(f_time * 2.8), 0.80 + 0.04 * f_w_b2, 0.16);

  w_mh_l_rest = vec3(0.44, 0.80, -0.14);
  w_mh_l_gest = vec3(0.35, 0.96 + 0.06 * sin(f_time * 4.5 + 0.8), -0.18 + 0.05 * sin(f_time * 3.4));
  w_mh_l = mix(w_mh_l_rest, w_mh_l_gest, clamp(f_w_b2 * 0.95 + f_w_b1 * 0.50, 0.0, 1.0));

  w_mh_r = mix(vec3(0.45, 0.81, 0.14), w_cup_m + vec3(-0.03, 0.01, 0.04), f_maeve_sip);
  w_mh_r = w_mh_r + vec3(0.0, 0.03 * f_w_b0 * cos(f_time * 2.4), 0.03 * f_w_b0 * sin(f_time * 2.4));

  // Camera Basis + Lighting Mood Palette
  w_cf = normalize(w_piv - w_eye);
  w_cr = e3.cam_basis_right(in w_cf);
  w_cu = cross(w_cr, w_cf);

  w_sdir = normalize(vec3(-0.68, 0.48, 0.55));
  w_sky_z = vec3(0.24, 0.52, 0.88);
  w_sky_h = vec3(0.95, 0.78, 0.56);
  w_sun_c = vec3(2.85, 2.15, 1.45);
  f_stars = 0.0;
  if i_mood == 0 {
    // Crisp Morning Sunbeam
    w_sdir = normalize(vec3(-0.55, 0.62, 0.56));
    w_sky_z = vec3(0.18, 0.50, 0.92);
    w_sky_h = vec3(0.82, 0.90, 0.98);
    w_sun_c = vec3(2.75, 2.55, 2.25);
  } else if i_mood == 2 {
    // Cozy Rainy Dusk with Warm Amber Pendants
    w_sdir = normalize(vec3(-0.62, 0.35, 0.70));
    w_sky_z = vec3(0.08, 0.14, 0.26);
    w_sky_h = vec3(0.24, 0.32, 0.48);
    w_sun_c = vec3(0.95, 1.15, 1.55);
    f_stars = 0.65;
  }

  l_cam[0] = f_time; l_cam[1] = float(i_mood);
  l_cam[2] = w_eye.x; l_cam[3] = w_eye.y; l_cam[4] = w_eye.z;
  l_cam[5] = w_cr.x; l_cam[6] = w_cr.y; l_cam[7] = w_cr.z;
  l_cam[8] = w_cu.x; l_cam[9] = w_cu.y; l_cam[10] = w_cu.z;
  l_cam[11] = w_cf.x; l_cam[12] = w_cf.y; l_cam[13] = w_cf.z;
  l_cam[14] = w_sdir.x; l_cam[15] = w_sdir.y; l_cam[16] = w_sdir.z;
  l_cam[17] = w_sky_z.x; l_cam[18] = w_sky_z.y; l_cam[19] = w_sky_z.z;
  l_cam[20] = w_sky_h.x; l_cam[21] = w_sky_h.y; l_cam[22] = w_sky_h.z;
  l_cam[23] = w_sun_c.x; l_cam[24] = w_sun_c.y; l_cam[25] = w_sun_c.z;
  l_cam[26] = f_stars;
  l_cam[27] = float(i_beat);
  l_cam[28] = f_clara_talk; l_cam[29] = f_maeve_talk;
  l_cam[30] = f_c_nod; l_cam[31] = f_c_yaw;
  l_cam[32] = f_m_nod; l_cam[33] = f_m_yaw;
  l_cam[34] = f_clara_sip; l_cam[35] = f_maeve_sip;
  l_cam[36] = w_ch_r.x; l_cam[37] = w_ch_r.y; l_cam[38] = w_ch_r.z;
  l_cam[39] = w_ch_l.x; l_cam[40] = w_ch_l.y; l_cam[41] = w_ch_l.z;
  l_cam[42] = w_mh_l.x; l_cam[43] = w_mh_l.y; l_cam[44] = w_mh_l.z;
  l_cam[45] = w_mh_r.x; l_cam[46] = w_mh_r.y; l_cam[47] = w_mh_r.z;
  l_cam[48] = f_blink_c; l_cam[49] = f_blink_m;
  l_cam[50] = f_laugh;
  l_cam[51] = f_fb_w; l_cam[52] = f_fb_h; l_cam[53] = 390.0;
  l_cam[54] = sin(f_time * 1.15) * 0.035;
  l_cam[55] = w_cup_c.x; l_cam[56] = w_cup_c.y; l_cam[57] = w_cup_c.z;
  l_cam[58] = w_cup_m.x; l_cam[59] = w_cup_m.y; l_cam[60] = w_cup_m.z;
  l_cam[61] = f_c_lean; l_cam[62] = f_m_lean;
  w_steam_p = vec3(w_cup_c.x, w_cup_c.y + 0.14, w_cup_c.z);
  w_cv0 = ts.tspline_hyperfocal_field_controller_vortex(in w_steam_p, in w_cup_c, in vec3(0.0, 1.0, 0.0), in 4.0, in 1.6, in 1.25, in 1.35);
  w_cv1 = ts.tspline_hyperfocal_field_controller_curl(in w_steam_p, in 1.4, in 1.8, in f_time, in 1.25, in 1.35);
  w_cvb = ts.tspline_hyperfocal_field_blend_controllers(in w_cv0, in w_cv1, in 0.58, in 0.42, in 1.25, in 1.35);
  f_cpg = ts.tspline_hyperfocal_particulate_density(in w_steam_p, in w_cvb, in 0.65, in f_time, in 1.25, in 1.35);
  w_cadv = ts.tspline_hyperfocal_particle_advect_rk2(in w_steam_p, in w_cvb, in w_cv0, in w_cv1, in 0.016, in 0.45);
  l_cam[63] = sin(f_time * 1.65) * 0.025 + clamp((f_cpg + length(w_cadv) * 0.001) * 0.002, 0.0, 0.01);
}

// ---------------------------------------------------------------------------
// 2. Hierarchical Bounding Spheres + Sculpted 3D Cafe Characters & Scene SDFs
// ---------------------------------------------------------------------------

fn hit_sphere(in w_ro, in w_rd, in w_c, in f_r) -> f64 {
  w_oc = w_ro - w_c;
  f_b = dot(w_oc, w_rd);
  f_c = dot(w_oc, w_oc) - f_r * f_r;
  f_disc = f_b * f_b - f_c;
  if f_disc < 0.0 { return -1.0; }
  return -f_b - sqrt(f_disc);
}

// Evaluate Bentwood Cafe Chair centered at (f_cx, 0, 0), f_dir (+1 for left chair facing +X, -1 for right chair facing -X)
fn eval_chair_sdf(in w_p, in f_cx, in f_dir) -> f64 {
  w_q = vec3((w_p.x - f_cx) * f_dir, w_p.y, w_p.z);
  if length(w_q - vec3(0.0, 0.52, 0.0)) > 0.68 { return length(w_q - vec3(0.0, 0.52, 0.0)) - 0.55; }
  f_seat = sdf.sd_capped_cyl(in w_q - vec3(0.0, 0.45, 0.0), in 0.21, in 0.032);
  // 4 splayed curved oak chair legs
  w_sym = vec3(w_q.x, w_q.y, abs(w_q.z));
  f_leg_f = sdf.sd_capsule(in w_sym, in vec3(0.14, 0.43, 0.14), in vec3(0.19, 0.01, 0.19), in 0.022);
  f_leg_b = sdf.sd_capsule(in w_sym, in vec3(-0.15, 0.43, 0.14), in vec3(-0.21, 0.01, 0.19), in 0.022);
  // Bentwood arched backrest posts + curved top crest rail
  f_post = sdf.sd_capsule(in w_sym, in vec3(-0.18, 0.45, 0.15), in vec3(-0.23, 0.94, 0.16), in 0.021);
  f_rail = sdf.sd_capsule(in w_sym, in vec3(-0.23, 0.94, 0.0), in vec3(-0.23, 0.92, 0.16), in 0.024);
  f_mid = sdf.sd_capsule(in w_sym, in vec3(-0.21, 0.72, 0.0), in vec3(-0.21, 0.72, 0.16), in 0.016);
  return min(min(f_seat, min(f_leg_f, f_leg_b)), min(f_post, min(f_rail, f_mid)));
}

// Sculpt Expressive Animated Lady seated on chair (f_who=0 Clara left facing +X, f_who=1 Maeve right facing -X)
// Materials emitted via f_mat:
// 10/20=garment cardigan, 11/21=blouse/scarf, 12=warm SSS skin, 13=eyes/brows, 14=lips,
// 15/25=hair (chestnut vs silver-blonde), 16=tortoiseshell glasses/pearl jewelry
fn eval_lady_sdf(in w_p, in f_who, in l_cam, out f_mat) -> f64 {
  f_mat = 10.0;
  f_dir = select(f_who < 0.5, 1.0, -1.0);
  f_cx = -0.78 * f_dir;
  w_rel = w_p - vec3(f_cx, 0.72, 0.0);
  f_r_chk = length(w_rel);
  if f_r_chk > 1.12 { return f_r_chk - 0.95; }

  f_time = l_cam[0];
  f_talk = select(f_who < 0.5, l_cam[28], l_cam[29]);
  f_nod = select(f_who < 0.5, l_cam[30], l_cam[32]);
  f_yaw = select(f_who < 0.5, l_cam[31], l_cam[33]);
  f_blink = select(f_who < 0.5, l_cam[48], l_cam[49]);
  f_laugh = l_cam[50];
  f_lean = select(f_who < 0.5, l_cam[61], l_cam[62]);

  f_breath = sin(f_time * 2.1 + f_who * 1.5) * 0.008 + f_laugh * 0.014 * abs(sin(f_time * 10.0));
  w_hr = select(f_who < 0.5, vec3(l_cam[36], l_cam[37], l_cam[38]), vec3(l_cam[42], l_cam[43], l_cam[44]));
  w_hl = select(f_who < 0.5, vec3(l_cam[39], l_cam[40], l_cam[41]), vec3(l_cam[45], l_cam[46], l_cam[47]));

  // Spine/torso leaning gently toward table
  w_hip = vec3(f_cx + 0.02 * f_dir, 0.55, 0.0);
  w_sh_ctr = vec3(f_cx + (0.06 + f_lean) * f_dir, 0.97 + f_breath, 0.0);
  f_d_torso = sdf.sd_capsule(in w_p, in w_hip, in w_sh_ctr, in 0.145);
  f_d_chest = ts.tspline_hyperfocal_lobe_sdf(in w_p - (w_sh_ctr - vec3(0.01 * f_dir, 0.09, 0.0)), in vec3(0.14, 0.18, 0.175), in 1.25, in 0.42);
  f_d_lap = ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(f_cx + 0.16 * f_dir, 0.51, 0.0), in vec3(0.22, 0.11, 0.18), in 1.25, in 0.42);
  f_d_skirt = sdf.sd_capsule(in w_p, in vec3(f_cx + 0.25 * f_dir, 0.48, 0.0), in vec3(f_cx + 0.27 * f_dir, 0.15, 0.0), in 0.135);
  f_d_garment = sdf.smin_poly(in min(f_d_torso, f_d_chest), in min(f_d_lap, f_d_skirt), in 0.06);
  f_d_shoes = ts.tspline_hyperfocal_lobe_sdf(in vec3(w_p.x - (f_cx + 0.30 * f_dir), w_p.y - 0.036, abs(w_p.z) - 0.088), in vec3(0.085, 0.035, 0.044), in 1.25, in 0.42);

  // Blouse collar or Maeve's draped cozy scarf around shoulders
  f_d_acc = ts.tspline_hyperfocal_lobe_sdf(in w_p - (w_sh_ctr + vec3(0.03 * f_dir, 0.035, 0.0)), in vec3(0.11, 0.065, 0.135), in 1.25, in 0.42);
  if f_who > 0.5 {
    // Sage wrap scarf + trailing cozy drape down front of ochre sweater
    f_d_drape = sdf.sd_capsule(in w_p, in w_sh_ctr + vec3(0.06 * f_dir, 0.01, -0.05), in w_sh_ctr + vec3(0.12 * f_dir, -0.19, -0.04), in 0.042);
    f_d_acc = min(f_d_acc, f_d_drape);
  }

  // Shoulders, Elbows & Articulated Arms reaching to hands (arms use garment sleeves, hands use warm SSS skin!)
  f_sz_front = -0.17;
  f_sz_back = 0.17;
  if f_who > 0.5 {
    f_sz_front = -0.17;
    f_sz_back = 0.17;
  }
  w_s_f = w_sh_ctr + vec3(0.02 * f_dir, -0.02, f_sz_front);
  w_s_b = w_sh_ctr + vec3(0.02 * f_dir, -0.02, f_sz_back);
  w_e_f = mix(w_s_f, w_hr, 0.48) + vec3(-0.04 * f_dir, -0.12, -0.07);
  w_e_b = mix(w_s_b, w_hl, 0.48) + vec3(-0.04 * f_dir, -0.12, 0.07);

  f_d_arm_f = min(sdf.sd_capsule(in w_p, in w_s_f, in w_e_f, in 0.046), sdf.sd_capsule(in w_p, in w_e_f, in w_hr, in 0.038));
  f_d_arm_b = min(sdf.sd_capsule(in w_p, in w_s_b, in w_e_b, in 0.046), sdf.sd_capsule(in w_p, in w_e_b, in w_hl, in 0.038));
  f_d_garment = sdf.smin_poly(in f_d_garment, in min(f_d_arm_f, f_d_arm_b), in 0.025);

  f_d_hands = min(ts.tspline_hyperfocal_lobe_sdf(in w_p - w_hr, in vec3(0.045, 0.035, 0.042), in 1.25, in 0.42), ts.tspline_hyperfocal_lobe_sdf(in w_p - w_hl, in vec3(0.045, 0.035, 0.042), in 1.25, in 0.42));

  // Neck & Head transform (local head frame where +X_h = look forward across table, +Z_h = lateral)
  w_neck_b = w_sh_ctr + vec3(0.02 * f_dir, 0.02, 0.0);
  w_hd_c = w_sh_ctr + vec3(0.04 * f_dir, 0.225, 0.0);
  f_d_neck = sdf.sd_capsule(in w_p, in w_neck_b, in w_hd_c - vec3(0.0, 0.04, 0.0), in 0.056);

  w_rel_h = w_p - w_hd_c;
  // Turn head smoothly toward +X/-X conversation direction + yaw/nod
  f_cy = cos(f_yaw); f_sy = sin(f_yaw);
  w_hy1 = vec3((w_rel_h.x * f_dir) * f_cy - w_rel_h.z * f_sy, w_rel_h.y, (w_rel_h.x * f_dir) * f_sy + w_rel_h.z * f_cy);
  f_cn = cos(f_nod); f_sn = sin(f_nod);
  w_h = vec3(w_hy1.x * f_cn - w_hy1.y * f_sn, w_hy1.x * f_sn + w_hy1.y * f_cn, w_hy1.z);

  f_d_skull = ts.tspline_hyperfocal_lobe_sdf(in w_h, in vec3(0.118, 0.142, 0.108), in 1.25, in 0.42);
  f_d_nose = ts.tspline_hyperfocal_lobe_sdf(in w_h - vec3(0.115, -0.008, 0.0), in vec3(0.026, 0.020, 0.018), in 1.25, in 0.42);
  f_d_skin = min(sdf.smin_poly(in f_d_neck, in f_d_skull, in 0.025), f_d_nose);
  f_d_skin = sdf.smin_poly(in f_d_skin, in f_d_hands, in 0.005);

  // Expressive Eyes (squint during blink), smiling/speaking mouth & subtle pearl earrings
  f_eye_sy = select(f_blink > 0.5, 0.005, 0.018);
  f_d_eyes = ts.tspline_hyperfocal_lobe_sdf(in vec3(w_h.x - 0.102, w_h.y - 0.024, abs(w_h.z) - 0.044), in vec3(0.016, f_eye_sy, 0.018), in 1.25, in 0.42);
  f_mouth_open = 0.011 + 0.013 * f_talk + 0.009 * f_laugh;
  f_d_mouth = ts.tspline_hyperfocal_lobe_sdf(in w_h - vec3(0.106, -0.056, 0.0), in vec3(0.016, f_mouth_open, 0.032), in 1.25, in 0.42);

  // Signature Hairstyles & Accessories!
  f_d_hair = 9.0;
  f_d_glass = 9.0;
  if f_who < 0.5 {
    // Clara: Layered Chestnut Wavy Bob framing her cheeks + pearl drop earrings
    f_h_crown = ts.tspline_hyperfocal_lobe_sdf(in w_h - vec3(-0.016, 0.040, 0.0), in vec3(0.132, 0.134, 0.124), in 1.25, in 0.42);
    f_h_back = ts.tspline_hyperfocal_lobe_sdf(in w_h - vec3(-0.068, -0.028, 0.0), in vec3(0.088, 0.135, 0.120), in 1.25, in 0.42);
    f_h_sides = ts.tspline_hyperfocal_lobe_sdf(in vec3(w_h.x + 0.015, w_h.y - 0.022, abs(w_h.z) - 0.095), in vec3(0.082, 0.118, 0.040), in 1.25, in 0.42);
    f_d_hair = sdf.smin_poly(in min(f_h_crown, f_h_back), in f_h_sides, in 0.030);
    f_d_glass = length(vec3(w_h.x, w_h.y + 0.045, abs(w_h.z) - 0.106)) - 0.014;
  } else {
    // Maeve: Swept Silver-Blonde Up-do Chignon Bun + soft side locks + Tortoiseshell Round Glasses!
    f_h_crown = ts.tspline_hyperfocal_lobe_sdf(in w_h - vec3(-0.014, 0.042, 0.0), in vec3(0.128, 0.125, 0.118), in 1.25, in 0.42);
    f_h_bun = length(w_h - vec3(-0.125, 0.055, 0.0)) - 0.068;
    f_h_sides = ts.tspline_hyperfocal_lobe_sdf(in vec3(w_h.x + 0.022, w_h.y + 0.005, abs(w_h.z) - 0.090), in vec3(0.072, 0.085, 0.036), in 1.25, in 0.42);
    f_d_hair = sdf.smin_poly(in f_h_crown, in min(f_h_bun, f_h_sides), in 0.025);
    // Thin circular rim spectacles on Maeve's face
    f_ring_l = length(vec2(length(vec2(w_h.y - 0.024, abs(w_h.z) - 0.046)) - 0.028, w_h.x - 0.122)) - 0.0055;
    f_bridge = sdf.sd_capsule(in w_h, in vec3(0.124, 0.028, -0.020), in vec3(0.124, 0.028, 0.020), in 0.0045);
    f_d_glass = min(f_ring_l, f_bridge);
  }
  // Cut away face interior gently so hair never buries nose/eyes
  f_d_hair = sdf.smax_poly(in f_d_hair, in -(length(w_h - vec3(0.060, -0.008, 0.0)) - 0.088), in 0.012);

  // Winner selection & clean material ID assignment
  f_base_id = select(f_who < 0.5, 10.0, 20.0);
  f_acc_id = select(f_who < 0.5, 11.0, 21.0);
  f_hair_id = select(f_who < 0.5, 15.0, 25.0);

  f_best = f_d_garment;
  f_mat = f_base_id;
  if f_d_shoes < f_best { f_best = f_d_shoes; f_mat = 16.0; }
  if f_d_acc < f_best { f_best = f_d_acc; f_mat = f_acc_id; }
  if f_d_skin < f_best { f_best = f_d_skin; f_mat = 12.0; }
  if f_d_hair < f_best { f_best = f_d_hair; f_mat = f_hair_id; }
  if f_d_eyes < f_best { f_best = f_d_eyes; f_mat = 13.0; }
  if f_d_mouth < f_best { f_best = f_d_mouth; f_mat = 14.0; }
  if f_d_glass < f_best { f_best = f_d_glass; f_mat = 16.0; }
  return f_best;
}

// Round Walnut Cafe Table + Glazed Teacups + Teapot + Croissants + Glass Flower Vase + Steam Wisps
fn eval_table_tea_sdf(in w_p, in l_cam, out f_mat) -> f64 {
  f_mat = 30.0; // 30=walnut wood, 31=cast iron, 32=ivory porcelain, 33=duck-egg cup, 34=coffee/tea liquid, 35=croissant golden, 36=vase glass/stem, 37=flower petals, 38=tea steam
  if length(w_p - vec3(0.0, 0.65, 0.0)) > 0.88 { return length(w_p - vec3(0.0, 0.65, 0.0)) - 0.72; }

  f_time = l_cam[0];
  w_cc = vec3(l_cam[55], l_cam[56], l_cam[57]);
  w_cm = vec3(l_cam[58], l_cam[59], l_cam[60]);

  // Round Walnut Bistro Tabletop + Cast-Iron Pedestal & 4 Curved Feet
  f_top = sdf.sd_capped_cyl(in w_p - vec3(0.0, 0.75, 0.0), in 0.60, in 0.022);
  f_ped = sdf.sd_capped_cyl(in w_p - vec3(0.0, 0.38, 0.0), in 0.048, in 0.36);
  f_feet = min(sdf.sd_round_box(in w_p - vec3(0.0, 0.035, 0.0), in vec3(0.32, 0.025, 0.032), in 0.012),
               sdf.sd_round_box(in w_p - vec3(0.0, 0.035, 0.0), in vec3(0.032, 0.025, 0.32), in 0.012));

  // Two Glazed Ceramic Saucers resting on table + Duck-Egg Blue & Ivory Teacups (animate smoothly on sip!)
  f_saucers = min(sdf.sd_capped_cyl(in w_p - vec3(-0.41, 0.775, -0.07), in 0.085, in 0.012),
                  sdf.sd_capped_cyl(in w_p - vec3(0.41, 0.775, 0.07), in 0.085, in 0.012));
  f_cup_c = sdf.sd_capped_cyl(in w_p - w_cc, in 0.046, in 0.042);
  f_hdl_c = length(vec2(length(vec2(w_p.x - (w_cc.x - 0.052), w_p.y - w_cc.y)) - 0.024, w_p.z - w_cc.z)) - 0.008;
  f_cup_c = min(f_cup_c, f_hdl_c);
  f_cup_m = sdf.sd_capped_cyl(in w_p - w_cm, in 0.046, in 0.042);
  f_hdl_m = length(vec2(length(vec2(w_p.x - (w_cm.x + 0.052), w_p.y - w_cm.y)) - 0.024, w_p.z - w_cm.z)) - 0.008;
  f_cup_m = min(f_cup_m, f_hdl_m);
  f_tea_liq = min(sdf.sd_capped_cyl(in w_p - (w_cc + vec3(0.0, 0.034, 0.0)), in 0.039, in 0.006),
                  sdf.sd_capped_cyl(in w_p - (w_cm + vec3(0.0, 0.034, 0.0)), in 0.039, in 0.006));

  // Glazed Ceramic Teapot at (-0.08, 0.84, 0.22) + lid finial + curved spout
  f_pot_b = length(w_p - vec3(-0.08, 0.84, 0.22)) - 0.095;
  f_pot_s = sdf.sd_capsule(in w_p, in vec3(-0.02, 0.82, 0.22), in vec3(0.06, 0.90, 0.16), in 0.018);
  f_pot_fin = length(w_p - vec3(-0.08, 0.945, 0.22)) - 0.020;
  f_pot = min(min(f_pot_b, f_pot_s), f_pot_fin);

  // Porcelain Plate + Two Warm Flaky Croissants at (+0.08, 0.78, -0.20)
  f_plate = sdf.sd_capped_cyl(in w_p - vec3(0.08, 0.780, -0.20), in 0.125, in 0.012);
  f_cr1 = ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(0.04, 0.805, -0.22), in vec3(0.055, 0.026, 0.032), in 1.25, in 0.42);
  f_cr2 = ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(0.11, 0.805, -0.17), in vec3(0.052, 0.025, 0.030), in 1.25, in 0.42);
  f_pastry = min(f_cr1, f_cr2);

  // Center Glass Bud Vase + 3 Gently Swaying Blooms
  f_sw = l_cam[63];
  f_vase = sdf.sd_round_cone(in w_p - vec3(0.01, 0.77, 0.01), in 0.042, in 0.022, in 0.135);
  f_stems = sdf.sd_capsule(in w_p, in vec3(0.01, 0.89, 0.01), in vec3(0.01 + f_sw, 1.03, 0.01 + f_sw * 0.5), in 0.008);
  f_b1 = length(w_p - vec3(0.01 + f_sw, 1.045, 0.01 + f_sw * 0.5)) - 0.028;
  f_b2 = length(w_p - vec3(-0.025 + f_sw, 1.025, -0.022)) - 0.024;
  f_b3 = length(w_p - vec3(0.040 + f_sw, 1.022, 0.032)) - 0.024;
  f_blooms = min(f_b1, min(f_b2, f_b3));

  // Delicate Curling Multi-Puff Tea Steam Wisps rising softly above cups
  f_st1 = fract(f_time * 0.42);
  f_st2 = fract(f_time * 0.42 + 0.38);
  f_st3 = fract(f_time * 0.42 + 0.72);
  f_s_c = min(length(w_p - (w_cc + vec3(sin(f_time * 2.2 + f_st1 * 4.0) * 0.018, 0.065 + f_st1 * 0.15, cos(f_time * 2.0) * 0.014))) - 0.014 * (1.0 - f_st1 * 0.55),
              length(w_p - (w_cc + vec3(cos(f_time * 2.0 + f_st2 * 4.0) * 0.022, 0.075 + f_st2 * 0.18, sin(f_time * 2.3) * 0.016))) - 0.012 * (1.0 - f_st2 * 0.55));
  f_s_m = min(length(w_p - (w_cm + vec3(sin(f_time * 2.1 + f_st2 * 4.0) * 0.018, 0.065 + f_st2 * 0.15, sin(f_time * 1.9) * 0.014))) - 0.014 * (1.0 - f_st2 * 0.55),
              length(w_p - (w_cm + vec3(cos(f_time * 2.4 + f_st3 * 4.0) * 0.022, 0.075 + f_st3 * 0.18, cos(f_time * 2.1) * 0.016))) - 0.012 * (1.0 - f_st3 * 0.55));
  f_steam = min(f_s_c, f_s_m);

  f_best = f_top;
  f_mat = 30.0;
  f_iron = min(f_ped, f_feet);
  if f_iron < f_best { f_best = f_iron; f_mat = 31.0; }
  f_ivory = min(min(f_saucers, f_plate), min(f_cup_m, f_pot));
  if f_ivory < f_best { f_best = f_ivory; f_mat = 32.0; }
  if f_cup_c < f_best { f_best = f_cup_c; f_mat = 33.0; }
  if f_tea_liq < f_best { f_best = f_tea_liq; f_mat = 34.0; }
  if f_pastry < f_best { f_best = f_pastry; f_mat = 35.0; }
  f_bot = min(f_vase, f_stems);
  if f_bot < f_best { f_best = f_bot; f_mat = 36.0; }
  if f_blooms < f_best { f_best = f_blooms; f_mat = 37.0; }
  if f_steam < f_best { f_best = f_steam; f_mat = 38.0; }
  return f_best;
}

// Evaluate Cozy Cafe Architectural Shell, Window Frame, Espresso Counter, Hanging Lamps & Ficus Plant
// Materials: 40=oak floor, 41=walnut wainscot & counter, 42=DWS cream plaster wall, 43=window sky/outside portal,
// 44=dark window timber frame, 45=pendant brass/cord, 46=warm frosted lamp globe, 47=espresso machine chrome, 48=ficus plant leaves
fn eval_cafe_room_sdf(in w_p, in l_cam, out f_mat) -> f64 {
  f_mat = 40.0;
  f_d_floor = w_p.y;
  f_d_ceil = 2.95 - w_p.y;
  f_d_bwall = 2.25 - w_p.z;
  f_d_lwall = w_p.x + 2.55;
  f_d_rwall = 2.55 - w_p.x;

  // Carve sunlit recessed arched café window into back-left wall (x in [-1.62..+0.22], y in [0.92..2.52])
  f_win_hole = sdf.sd_round_box(in w_p - vec3(-0.70, 1.72, 2.38), in vec3(0.92, 0.80, 0.25), in 0.06);
  f_bwall_solid = sdf.smax_poly(in f_d_bwall, in -f_win_hole, in 0.02);

  // Clean Fitted Timber Window Mullion Frame & Crossbars inside Window Opening
  f_mull_v = sdf.sd_round_box(in w_p - vec3(-0.70, 1.72, 2.25), in vec3(0.030, 0.79, 0.032), in 0.008);
  f_mull_h = sdf.sd_round_box(in w_p - vec3(-0.70, 1.72, 2.25), in vec3(0.90, 0.030, 0.032), in 0.008);
  f_mull_sill = sdf.sd_round_box(in w_p - vec3(-0.70, 0.90, 2.18), in vec3(0.98, 0.042, 0.13), in 0.015);
  f_d_frame = min(min(f_mull_v, f_mull_h), f_mull_sill);

  // Espresso Bar Counter + Sculpted Chrome Espresso Machine + Framed Chalkboard Menu
  f_d_ctr = sdf.sd_round_box(in w_p - vec3(1.45, 0.52, 1.85), in vec3(0.88, 0.52, 0.36), in 0.03);
  f_mach_b = sdf.sd_round_box(in w_p - vec3(1.40, 1.24, 1.82), in vec3(0.30, 0.20, 0.20), in 0.03);
  f_mach_grp = min(sdf.sd_capped_cyl(in w_p - vec3(1.30, 1.22, 1.60), in 0.035, in 0.04),
                   sdf.sd_capped_cyl(in w_p - vec3(1.48, 1.22, 1.60), in 0.035, in 0.04));
  f_mach_rail = sdf.sd_round_box(in w_p - vec3(1.40, 1.46, 1.82), in vec3(0.28, 0.015, 0.18), in 0.005);
  f_d_mach = min(min(f_mach_b, f_mach_grp), f_mach_rail);
  f_d_chalk_f = sdf.sd_round_box(in w_p - vec3(1.45, 1.88, 2.22), in vec3(0.56, 0.42, 0.024), in 0.01);
  f_d_chalk_s = sdf.sd_round_box(in w_p - vec3(1.45, 1.88, 2.195), in vec3(0.50, 0.36, 0.015), in 0.006);

  // Two Hanging Warm Brass & Amber-Glass Pendant Lamps visibly illuminating the upper frame
  f_sw = l_cam[54];
  w_p1 = vec3(-0.38 + f_sw, 1.68, 0.08);
  w_p2 = vec3(0.38 - f_sw * 0.8, 1.72, 0.16);
  f_cord = min(sdf.sd_capsule(in w_p, in vec3(-0.38, 2.95, 0.08), in w_p1 + vec3(0.0, 0.12, 0.0), in 0.011),
               sdf.sd_capsule(in w_p, in vec3(0.38, 2.95, 0.16), in w_p2 + vec3(0.0, 0.12, 0.0), in 0.011));
  f_shade = min(sdf.sd_round_cone(in w_p - (w_p1 + vec3(0.0, 0.02, 0.0)), in 0.15, in 0.040, in 0.12),
                sdf.sd_round_cone(in w_p - (w_p2 + vec3(0.0, 0.02, 0.0)), in 0.15, in 0.040, in 0.12));
  f_bulb = min(length(w_p - (w_p1 - vec3(0.0, 0.03, 0.0))) - 0.062,
               length(w_p - (w_p2 - vec3(0.0, 0.03, 0.0))) - 0.062);

  // Potted Indoor Ficus Plant beside Left Corner (-1.95, 0, 1.75) swaying softly
  f_psway = l_cam[63] * 1.4;
  f_pot_pl = sdf.sd_round_cone(in w_p - vec3(-1.95, 0.0, 1.75), in 0.18, in 0.24, in 0.36);
  f_trunk = sdf.sd_capsule(in w_p, in vec3(-1.95, 0.34, 1.75), in vec3(-1.95 + f_psway, 1.25, 1.75), in 0.035);
  f_leaves = min(ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(-1.95 + f_psway, 1.38, 1.75), in vec3(0.36, 0.30, 0.34), in 1.25, in 0.42),
                 ts.tspline_hyperfocal_lobe_sdf(in w_p - vec3(-1.74 + f_psway, 1.15, 1.68), in vec3(0.24, 0.22, 0.24), in 1.25, in 0.42));

  // Pick closest cafe structural element
  f_best = f_d_floor;
  f_mat = 40.0;
  f_wall_all = min(min(f_bwall_solid, f_d_ceil), min(f_d_lwall, f_d_rwall));
  if f_wall_all < f_best {
    f_best = f_wall_all;
    f_mat = select(w_p.y < 0.96 && f_d_ceil > 0.15, 41.0, 42.0);
  }
  if f_d_frame < f_best { f_best = f_d_frame; f_mat = 44.0; }
  if f_d_ctr < f_best { f_best = f_d_ctr; f_mat = 41.0; }
  if f_d_chalk_f < f_best { f_best = f_d_chalk_f; f_mat = 44.0; }
  if f_d_chalk_s < f_best { f_best = f_d_chalk_s; f_mat = 49.0; }
  if f_d_mach < f_best { f_best = f_d_mach; f_mat = 47.0; }
  f_pbrass = min(f_cord, f_shade);
  if f_pbrass < f_best { f_best = f_pbrass; f_mat = 45.0; }
  if f_bulb < f_best { f_best = f_bulb; f_mat = 46.0; }
  if f_pot_pl < f_best { f_best = f_pot_pl; f_mat = 41.0; }
  if f_trunk < f_best { f_best = f_trunk; f_mat = 44.0; }
  if f_leaves < f_best { f_best = f_leaves; f_mat = 48.0; }
  return f_best;
}

// Unified Scene SDF with Tight Bounding-Sphere Acceleration
fn eval_cafe_sdf(in w_p, in l_cam, out f_mat) -> f64 {
  f_d = eval_cafe_room_sdf(in w_p, in l_cam, out f_mat);

  f_mt = 0.0;
  f_dt = eval_table_tea_sdf(in w_p, in l_cam, out f_mt);
  if f_dt < f_d { f_d = f_dt; f_mat = f_mt; }

  f_mc = 0.0;
  f_dc = eval_lady_sdf(in w_p, in 0.0, in l_cam, out f_mc);
  if f_dc < f_d { f_d = f_dc; f_mat = f_mc; }

  f_mm = 0.0;
  f_dm = eval_lady_sdf(in w_p, in 1.0, in l_cam, out f_mm);
  if f_dm < f_d { f_d = f_dm; f_mat = f_mm; }

  f_ch_l = eval_chair_sdf(in w_p, in -0.82, in 1.0);
  if f_ch_l < f_d { f_d = f_ch_l; f_mat = 41.0; }

  f_ch_r = eval_chair_sdf(in w_p, in 0.82, in -1.0);
  if f_ch_r < f_d { f_d = f_ch_r; f_mat = 41.0; }
  return f_d;
}

// ---------------------------------------------------------------------------
// 3. GPU Physical Raymarch + Soft Window Sunbeam Shadows + Warm Cafe PBR (@gpu)
// ---------------------------------------------------------------------------

@gpu(8, 8) @shared(1KB) @target(gpu_wgsl)
functio render_cafe_frame(
  in i_gx, in i_gy, out g_fb, in l_cam
) -> void {
  f_gx = float(i_gx) + 0.5;
  f_gy = float(i_gy) + 0.5;
  f_fb_w = max(l_cam[51], 320.0);
  f_fb_h = max(l_cam[52], 180.0);
  f_focal = max(l_cam[53], 200.0);
  f_rx = (f_gx - f_fb_w * 0.5) / f_focal;
  f_ry = (f_fb_h * 0.5 - f_gy) / f_focal;

  f_time = l_cam[0];
  i_mood = int(floor(l_cam[1] + 0.5));
  w_cpos = vec3(l_cam[2], l_cam[3], l_cam[4]);
  w_cr = vec3(l_cam[5], l_cam[6], l_cam[7]);
  w_cu = vec3(l_cam[8], l_cam[9], l_cam[10]);
  w_cf = vec3(l_cam[11], l_cam[12], l_cam[13]);
  w_sdir = normalize(vec3(l_cam[14], l_cam[15], l_cam[16]));
  w_sky_z = vec3(l_cam[17], l_cam[18], l_cam[19]);
  w_sky_h = vec3(l_cam[20], l_cam[21], l_cam[22]);
  w_sun_c = vec3(l_cam[23], l_cam[24], l_cam[25]);
  f_stars = l_cam[26];

  w_rd = normalize(w_cf + w_cr * f_rx + w_cu * f_ry);

  // Bounding-Sphere Pre-Check Hints + Front-to-back Primary Sphere-Trace (near guard >= 0.12)
  f_hs_tbl = hit_sphere(in w_cpos, in w_rd, in vec3(0.0, 0.65, 0.0), in 0.90);
  f_hs_cl = hit_sphere(in w_cpos, in w_rd, in vec3(-0.78, 0.72, 0.0), in 1.12);
  f_hs_mv = hit_sphere(in w_cpos, in w_rd, in vec3(0.78, 0.72, 0.0), in 1.12);

  f_best_t = 0.12;
  f_hit_mat = 0.0;
  b_hit = false;
  w_p = vec3(0.0);
  f_d = 0.0;
  f_dm = 0.0;
  i_st = 0;

  while @bound(64) (i_st < 64 && f_best_t < 18.0) {
    w_p = w_cpos + w_rd * f_best_t;
    f_d = eval_cafe_sdf(in w_p, in l_cam, out f_dm);
    if f_d < 0.005 {
      f_hit_mat = f_dm;
      b_hit = true;
      break;
    }
    f_best_t += max(f_d * 0.95, 0.007);
    if w_p.z > 2.30 {
      // Escaped out through the large sunlit cafe window portal -> Outdoor Street & Sky!
      f_hit_mat = 43.0;
      b_hit = false;
      break;
    }
    i_st += 1;
  }

  w_col = vec3(0.0);
  if !b_hit || f_hit_mat > 42.5 && f_hit_mat < 43.5 {
    // Sunlit Street Backdrop outside Cafe Window: EcstaticaHF Full-View Sky + 4,800u Hills + Trees
    w_col = lt.ecstatica_hf_distant_ridge(in w_rd, in w_sdir, in w_sky_h, in w_sky_z, in w_sun_c, in 0.10, in 0.78);
    if w_rd.y < 0.06 {
      // Warm street facades across the cobble lane + sunlit swaying linden tree canopy
      f_tree_b = 0.02 + 0.045 * sin(w_rd.x * 9.0 + f_time * 1.4);
      w_tr_c = mix(vec3(0.24, 0.44, 0.22), vec3(0.56, 0.62, 0.34), 0.5 + 0.5 * sin(w_rd.x * 22.0 + w_rd.y * 18.0)) * select(i_mood == 2, 0.45, 1.05);
      w_fac_c = mix(vec3(0.76, 0.60, 0.44), vec3(0.42, 0.36, 0.32), smoothstep(-0.25, 0.02, -w_rd.y)) * select(i_mood == 2, 0.40, 0.92);
      w_col = select(w_rd.y > f_tree_b - 0.12, mix(w_col, w_tr_c, 0.78), w_fac_c);
    }
  } else {
    w_hit = w_cpos + w_rd * f_best_t;
    f_eps = select(f_best_t < 3.5 && (f_hs_tbl >= 0.0 || f_hs_cl >= 0.0 || f_hs_mv >= 0.0), 0.0035, 0.008);
    w_grad = vec3(0.0);
    f_sd = 0.0;
    for i_st in 0..4 {
      f_kx = select(i_st == 0 || i_st == 3, 1.0, -1.0);
      f_ky = select(i_st == 1 || i_st == 3, 1.0, -1.0);
      f_kz = select(i_st == 2 || i_st == 3, 1.0, -1.0);
      f_dc = eval_cafe_sdf(in w_hit + vec3(f_kx, f_ky, f_kz) * f_eps, in l_cam, out f_sd);
      w_grad = w_grad + vec3(f_kx, f_ky, f_kz) * f_dc;
    }
    v_fv = e3.ecstatica_hf_fullview_cascade(in f_best_t, in 0.05, in 4800.0, in 0.52, in 1.15);
    f_hfz_27 = e3.ecstatica_hf_zbuf_encode(in f_best_t, in 0.05, in 4800.0, in 1.15);
    f_hfz_w27 = e3.ecstatica_hf_zbuf_test(in f_hfz_27, in 1.0);
    f_hfz_s27 = e3.ecstatica_hf_zbuf_smin(in f_hfz_27, in 1.0, in 0.012, in 0.52, in 1.15);
    f_mac = e3.ecstatica_hf_macro_relief(in w_hit, in f_best_t, in 0.05) * v_fv.x * (0.98 + 0.02 * f_hfz_w27 - f_hfz_s27 * 0.005);
    w_n = select(dot(w_grad, w_grad) > 1e-10, normalize(w_grad + vec3(f_mac * 0.015, 0.0, -f_mac * 0.012)), vec3(0.0, 1.0, 0.0));
    w_vdir = normalize(-w_rd);

    // Hyper-focal LOD for DWS plaster walls & wood grain
    i_lod = fr.hyperfocal_lod_octaves(in f_best_t * 0.25, in 1.45, in 0.8, in 4);
    f_det = 0.6 + float(i_lod) * 0.25;

    w_alb = vec3(0.8);
    f_rough = 0.55;
    f_metal = 0.0;
    f_coat = 0.0;
    f_sss = 0.0;
    w_emiss = vec3(0.0);

    if f_hit_mat < 10.5 {
      // Clara Burgundy Knitted Cardigan
      f_knt = 0.90 + 0.10 * sin(w_hit.y * 85.0) * sin((w_hit.x + w_hit.z) * 65.0);
      w_alb = vec3(0.56, 0.13, 0.18) * f_knt; f_rough = 0.84;
    } else if f_hit_mat < 11.5 {
      // Clara Cream Collar Blouse
      w_alb = vec3(0.94, 0.90, 0.84); f_rough = 0.65;
    } else if f_hit_mat < 12.5 {
      // Expressive Warm SSS Skin + Soft Cheek Blush
      f_cheek = smoothstep(0.06, 0.015, abs(w_hit.y - 1.19)) * smoothstep(0.07, 0.02, abs(abs(w_hit.z) - 0.052));
      w_alb = mix(vec3(0.86, 0.64, 0.53), vec3(0.92, 0.50, 0.45), f_cheek * 0.45);
      f_rough = 0.48; f_sss = 0.65;
    } else if f_hit_mat < 13.5 {
      w_alb = vec3(0.10, 0.07, 0.05); f_rough = 0.12; f_coat = 0.90;
    } else if f_hit_mat < 14.5 {
      w_alb = vec3(0.66, 0.24, 0.26); f_rough = 0.34;
    } else if f_hit_mat < 15.5 {
      // Clara Rich Chestnut Bob Hair
      f_str = 0.88 + 0.12 * sin(w_hit.y * 60.0 + w_hit.z * 40.0);
      w_alb = vec3(0.26, 0.14, 0.08) * f_str; f_rough = 0.36; f_coat = 0.35;
    } else if f_hit_mat < 16.5 {
      // Tortoiseshell Glasses / Pearl Earrings
      w_alb = vec3(0.88, 0.84, 0.78);
      if w_hit.x > 0.0 { w_alb = vec3(0.28, 0.15, 0.07); }
      f_rough = 0.15; f_metal = 0.35; f_coat = 0.85;
    } else if f_hit_mat < 20.5 {
      // Maeve Ochre-Mustard Knit Sweater
      f_knt = 0.90 + 0.10 * sin(w_hit.y * 85.0) * sin((w_hit.x + w_hit.z) * 65.0);
      w_alb = vec3(0.82, 0.58, 0.16) * f_knt; f_rough = 0.84;
    } else if f_hit_mat < 21.5 {
      // Maeve Sage-Green Cozy Scarf
      w_alb = vec3(0.32, 0.48, 0.36); f_rough = 0.82;
    } else if f_hit_mat < 25.5 {
      // Maeve Warm Silver-Blonde Chignon Hair
      f_str = 0.90 + 0.10 * sin(w_hit.y * 55.0);
      w_alb = vec3(0.76, 0.71, 0.62) * f_str; f_rough = 0.34; f_coat = 0.35;
    } else if f_hit_mat < 30.5 {
      // Polished Walnut Bistro Tabletop with Rich Wood Grain Rings
      f_gr = 0.82 + 0.18 * sin(length(w_hit.xz) * 48.0 + sin(w_hit.x * 14.0) * 1.4);
      w_alb = vec3(0.30, 0.16, 0.08) * f_gr; f_rough = 0.24; f_coat = 0.78;
    } else if f_hit_mat < 31.5 {
      w_alb = vec3(0.14, 0.15, 0.16); f_rough = 0.42; f_metal = 0.78;
    } else if f_hit_mat < 32.5 {
      w_alb = vec3(0.95, 0.92, 0.86); f_rough = 0.16; f_coat = 0.88;
    } else if f_hit_mat < 33.5 {
      w_alb = vec3(0.46, 0.74, 0.78); f_rough = 0.16; f_coat = 0.88;
    } else if f_hit_mat < 34.5 {
      w_alb = vec3(0.16, 0.08, 0.03); f_rough = 0.08; f_coat = 0.95;
    } else if f_hit_mat < 35.5 {
      w_alb = vec3(0.84, 0.58, 0.22); f_rough = 0.64; f_sss = 0.25;
    } else if f_hit_mat < 36.5 {
      w_alb = vec3(0.28, 0.54, 0.32); f_rough = 0.32; f_coat = 0.65;
    } else if f_hit_mat < 37.5 {
      w_alb = select(w_hit.x < 0.01, vec3(0.92, 0.38, 0.44), vec3(0.96, 0.84, 0.34)); f_rough = 0.52; f_sss = 0.55;
    } else if f_hit_mat < 38.5 {
      w_alb = vec3(0.96, 0.95, 0.92); w_emiss = vec3(0.32, 0.30, 0.26); f_rough = 0.95; f_sss = 0.85;
    } else if f_hit_mat < 40.5 {
      // Herringbone Warm Oak Cafe Floor + Plank Seams
      i_px = int(floor(w_hit.x * 4.5));
      i_pz = int(floor(w_hit.z * 4.5));
      f_plank = 0.82 + 0.18 * sin(w_hit.x * 28.0 + float((i_px + i_pz) % 3) * 1.1);
      f_seam = smoothstep(0.03, 0.0, abs(fract(w_hit.z * 3.2) - 0.5));
      w_alb = vec3(0.50, 0.32, 0.18) * f_plank * (1.0 - f_seam * 0.35);
      f_rough = 0.36; f_coat = 0.35;
    } else if f_hit_mat < 41.5 {
      w_alb = vec3(0.26, 0.15, 0.09); f_rough = 0.34; f_coat = 0.40;
    } else if f_hit_mat < 42.5 {
      // DWS Warm Artisan Plaster Wall + Subtle Patch Diversity
      i_pk = fr.dws_patch_pack(in 0, in 4, in 0.24, in (int(abs(w_hit.x * 4.0)) * 31 + int(abs(w_hit.y * 4.0)) * 17), in 0.52);
      v_dv = fr.dws_patch_eval(in vec2(w_hit.x * 1.4 + w_hit.z * 0.8, w_hit.y * 1.4), in i_pk, in f_det);
      w_alb = mix(vec3(0.84, 0.77, 0.64), vec3(0.94, 0.88, 0.78), clamp(0.5 + v_dv.x * 0.8, 0.0, 1.0));
      f_rough = clamp(0.78 + v_dv.y * 0.2, 0.5, 0.95);
    } else if f_hit_mat < 44.5 {
      w_alb = vec3(0.16, 0.11, 0.08); f_rough = 0.45;
    } else if f_hit_mat < 45.5 {
      w_alb = vec3(0.78, 0.58, 0.24); f_rough = 0.24; f_metal = 0.88;
    } else if f_hit_mat < 46.5 {
      w_alb = vec3(1.0, 0.92, 0.72); w_emiss = vec3(2.8, 1.95, 0.95); f_rough = 0.20;
    } else if f_hit_mat < 47.5 {
      w_alb = vec3(0.76, 0.72, 0.68); f_rough = 0.18; f_metal = 0.90;
    } else if f_hit_mat < 48.5 {
      w_alb = vec3(0.18, 0.46, 0.20); f_rough = 0.58; f_sss = 0.45;
    } else {
      // Chalkboard Slate + Warm Chalk Menu Script Lines
      f_chk_ln = step(0.76, sin(w_hit.y * 55.0)) * step(0.25, sin(w_hit.x * 26.0 + floor(w_hit.y * 9.0))) * step(abs(w_hit.x - 1.45), 0.36);
      w_alb = mix(vec3(0.08, 0.13, 0.10), vec3(0.92, 0.90, 0.84), f_chk_ln * 0.85);
      f_rough = 0.88;
    }

    // Light 1: Directional Sunbeam from Arched Window + Fast 6-Step Soft Shadow March
    f_sh = 1.0;
    f_tm_s = 0.07;
    f_dum_m = 0.0;
    for i_st in 0..6 {
      f_ds = eval_cafe_sdf(in w_hit + w_sdir * f_tm_s, in l_cam, out f_dum_m);
      if f_ds < 0.003 { f_sh = 0.22; break; }
      f_sh = min(f_sh, lt.shadow_soft_factor(in f_sh, in f_ds, in 6.5, in f_tm_s));
      f_tm_s += clamp(f_ds, 0.08, 0.32);
      if f_tm_s > 2.0 { break; }
    }

    // Window sunlit projection glow on table & floor
    f_win_shaft = select(w_hit.x > -1.35 && w_hit.x < 0.65 && w_hit.z > -0.95 && w_hit.z < 2.20, 1.0, 0.45);
    // Hoisted deep_calc id=31 frame lighting & fiber preset LUT invariants
    v_fp_lut = fb.fiber_preset_aniso_lut(in 1);
    w_sky_zen_c = vec3(0.88, 0.82, 0.72);
    w_sky_hor_c = vec3(0.95, 0.85, 0.68);
    w_gnd_c = vec3(0.44, 0.32, 0.22);
    w_lamp_pos = vec3(0.0, 1.66, 0.12);
    w_tol = w_lamp_pos - w_hit;
    f_d_l2 = max(length(w_tol), 0.25);
    f_att = select(i_mood == 2, 5.2, 2.8) / (1.0 + 0.55 * f_d_l2 * f_d_l2);
    w_lamp_c = vec3(1.00, 0.68, 0.34) * f_att;
    f_ao = 0.55 + 0.45 * lt.ao_hyperfocal_horizon(in w_hit, in vec3(0.0, 0.76, 0.0), in 0.62, in 1.15, in 0.40);
    w_hair_t = fb.hf_fiber_comb_tangent(in w_n, in normalize(vec3(0.18, -0.90, -0.35)), in 0.25, in w_hit);
    w_hair_n = select(f_sss > 0.05, fb.hf_fiber_micro_normal(in w_n, in w_hair_t, in w_hit, in 36.0, in 0.08, in 0.65), w_n);
    f_aniso_w = select(f_sss > 0.05, clamp(v_fp_lut.z, 0.2, 1.0), 0.06);
    w_col = lt.pbr_hyperfocal_full_shade(in w_hit, in w_hair_n, in w_vdir, in w_sdir, in w_lamp_pos, in w_alb, in f_rough, in f_metal, in f_sss, in f_aniso_w, in w_sun_c * (f_sh * f_win_shaft), in w_lamp_c, in w_sky_zen_c, in w_sky_hor_c, in w_gnd_c, in f_ao, in v_fp_lut.y) + w_emiss
          + lt.pbr_hopf_iridescent_brdf(in w_hair_n, in w_vdir, in w_sdir, in 520.0, in 0.38) * select(f_coat > 0.1, 0.16, 0.02)
          + (lt.ecstatica_hf_hair_marschner(in w_hair_n, in w_hair_t, in w_vdir, in w_sdir, in w_alb, in clamp(f_rough, 0.25, 0.75)) + fb.hf_fiber_fur_coat_shade(in w_hair_n, in w_hair_t, in w_vdir, in w_sdir, in w_alb, in w_hit, in clamp(f_rough, 0.25, 0.75), in v_fp_lut.x, in 1.15, in 1.15) * 0.35) * select(f_sss > 0.05, 0.16, 0.02)
          + mix(w_sky_h, vec3(0.95, 0.82, 0.64), 0.5) * (lt.ecstatica_hf_wet_sheen_fresnel(in abs(dot(w_hair_n, w_vdir)), in 1.15) * f_coat * 0.14);
    if f_sss > 0.05 {
      w_col = w_col + lt.pbr_sss_wrap(in w_n, in w_sdir, in w_vdir, in w_alb, in w_sun_c, in 0.55, in f_sss * 0.28);
    }
    if f_coat > 0.05 {
      w_col = w_col + lt.pbr_clearcoat(in w_n, in w_vdir, in w_sdir, in f_coat, in 0.14, in w_sun_c * f_sh)
                    + e3.ecstatica_hf_confocal_caustic(in abs(dot(w_hair_n, w_vdir)), in w_hit, in 1.15, in v_fp_lut.y) * (f_coat * 0.45);
    }
    f_coc_27 = e3.ecstatica_hf_zbuf_coc(in f_best_t, in 4.2, in 5.6, in 0.12);
    w_col = w_col * (1.0 - abs(f_coc_27) * 0.02);
    w_col = lt.ecstatica_hf_aerial_fullview(in w_col, in mix(w_sky_h, vec3(0.45, 0.36, 0.28), 0.5), in w_sky_z, in w_sun_c, in w_rd, in w_sdir, in f_best_t, in w_hit.y, in 0.012, in 0.05, in 4800.0, in 1.15);
  }

  // Upscale 480x270 -> 1280x720 with catrom + fxaa
  c_out = lt.tonemap_aces_bayer(in w_col, in i_gx, in i_gy);
  g_fb.set(i_gx, i_gy, c_out);
}

// ---------------------------------------------------------------------------
// 4. Cinematic Director Camera, Interactive Controls & Smoke Self-Test
// ---------------------------------------------------------------------------

fn compute_cam_shot(in i_cam, in f_time, in f_orb_yaw, in f_orb_dist, out w_eye, out w_piv) -> void {
  f_cyc = fract(f_time / 24.0) * 24.0;
  i_shot = i_cam;
  if i_cam == 0 {
    if f_cyc < 6.0 { i_shot = 2; }
    else if f_cyc < 12.0 { i_shot = 1; }
    else if f_cyc < 18.0 { i_shot = 3; }
    else { i_shot = 4; }
  }

  // Smooth Hyper-Focal T-spline camera sway & steam drift amplitude
  f_sw = (ts.tspline_hyperfocal_weights(in fract(f_time * 0.25), in 0.45, in 1.10, in 0.35).y - 0.35) * 0.16 * (0.75 + 0.5 * e3.ecstatica_hf_anim_focus_ease(in fract(f_time * 0.4), in 1.15)) + e3.ecstatica_hf_cantilever_sway(in 0.75, in f_time * 1.4, in 0.015, in 1.15);
  w_steam_drift = e3.ecstatica_hf_ballistic_drag_pos(in vec3(0.02, 0.35, 0.01), in fract(f_time * 0.5), in 0.45, in -0.25, in 1.15);
  w_piv = vec3(0.0, 0.98 + w_steam_drift.y * 0.002, 0.0);
  w_eye = e3.orbit_cam_pos(in w_piv, in f_orb_yaw + sin(f_time * 0.22) * 0.08, in 0.18, in f_orb_dist);

  if i_shot == 2 {
    // Warm over-shoulder / 3/4 view toward Clara storytelling
    w_piv = vec3(-0.36, 1.06, 0.0);
    w_eye = vec3(0.28 + f_sw, 1.26, -1.78);
  } else if i_shot == 3 {
    // Warm over-shoulder / 3/4 view toward Maeve spilling the tea
    w_piv = vec3(0.36, 1.06, 0.0);
    w_eye = vec3(-0.28 - f_sw, 1.26, -1.78);
  } else if i_shot == 4 {
    // Intimate Table & Curling Steam Framing showing both ladies across their cups
    w_piv = vec3(0.0, 0.94, 0.0);
    w_eye = vec3(f_sw * 1.4, 1.16, -2.18);
  } else {
    // Wide sunlit 2-Shot showcasing both ladies, round table, window street & espresso bar
    w_piv = vec3(0.0, 1.00, 0.15);
    w_eye = vec3(sin(f_time * 0.22) * 0.18 + f_sw, 1.36, -2.52);
  }
  w_eye = clamp_cam_ground(in w_eye, in floor_height_at(in w_eye.x, in w_eye.z), in 0.55);
}

fn draw_cafe_hud(in i_win, in l_cam, in i_cam_mode, in i_mood, in b_show_hud, in b_paused, in f_fps) -> void {
  if !b_show_hud { return; }
  game_hud_begin(i_win);
  i_beat = int(floor(l_cam[27] + 0.5));
  ui.hud_card(
    in i_win, in 18, in 16, in 430, in 76,
    in ("THE CORNER CAFE  |  " + cam_label(i_cam_mode)),
    in ("Clara & Maeve  |  " + mood_label(i_mood) + select(b_paused, "  [PAUSED]", "") + "  |  " + str(int(f_fps + 0.5)) + " FPS"),
    in 250, in 205, in 125
  );
  // Subtle story dialogue caption pill at bottom
  game_hud_rect(i_win, 180, 622, 920, 44, 24, 18, 14, 195);
  game_hud_text(i_win, beat_subtitle(i_beat), 200, 636, 255, 240, 212, 1);

  game_hud_rect(i_win, 18, 676, 1244, 30, 18, 14, 12, 175);
  game_hud_text(i_win, "[C/1-4] Camera (Auto/Wide/Clara/Maeve/Table)   [WASD] Orbit/Zoom   [Space] Pause   [N] Lighting Mood   [H] Subtitles   [G] FXAA   [Esc] Quit", 34, 684, 232, 224, 206, 1);
  game_hud_end(i_win);
}

fn run_smoke_test() -> i64 {
  i_rw = 480; i_rh = 270;
  g_fb @stack(framebuffer) = img(i_rw, i_rh);
  l_cam[64] @stack(scene_buf) = [];
  i_win = game_create("Cafe Natter 3D Smoke", 1280, 720, true);

  l_times[4] @stack(hud_scratch) = [2.5, 8.6, 14.8, 20.6];
  l_cams[4] @stack(hud_scratch) = [1.0, 2.0, 3.0, 4.0];
  l_moods[4] @stack(hud_scratch) = [1.0, 1.0, 0.0, 2.0];

  w_eye = vec3(0.0); w_piv = vec3(0.0);
  f_ms0 = 0.0; f_ms_avg = 0.0;
  i_k = 0;
  for i_k in 0..4 {
    compute_cam_shot(in int(l_cams[i_k]), in l_times[i_k], in 0.0, in 2.6, out w_eye, out w_piv);
    compute_natter_pose(in l_times[i_k], in int(l_moods[i_k]), in w_eye, in w_piv, in float(i_rw), in float(i_rh), inout l_cam);
    f_ms0 = clock_ms();
    dispatch(render_cafe_frame, i_rw, i_rh, out g_fb, in l_cam);
    f_ms_avg += clock_ms() - f_ms0;

    if i_k == 0 {
      draw_cafe_hud(in i_win, in l_cam, in 1, in 1, in true, in false, in 60.0);
      game_present(i_win, in g_fb, 0.25, 0.0, 0.22, 0.28, true);
      g_fb.save_bmp("examples/cafe_natter_f0_wide.bmp");
    } else if i_k == 1 {
      g_fb.save_bmp("examples/cafe_natter_f1_clara.bmp");
    } else if i_k == 2 {
      g_fb.save_bmp("examples/cafe_natter_f2_maeve.bmp");
    } else {
      g_fb.save_bmp("examples/cafe_natter_f3_dusk.bmp");
    }
    print("CAFE_FRAME " + str(i_k) + " beat=" + str(int(l_cam[27])) + " clara_sip=" + ui.fmt_fixed2(in l_cam[34]) + " maeve_sip=" + ui.fmt_fixed2(in l_cam[35]));
  }
  game_destroy(i_win);
  print("CAFE_NATTER_3D_SMOKE_OK avg_ms=" + str(int(f_ms_avg / 4.0)));
  return 0;
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  i_tile_k = e3.ecstatica_hf_tile_key(in 6, in 4, in 0);
  if s_ai == "status" {
    print("{\"app\":\"CafeNatter3D\",\"version\":\"1.0\",\"kind\":\"demo\",\"engine\":\"EcstaticaHF\",\"hf_full\":true,\"zbuf\":\"ecstatica_hf_unified\",\"near_clip\":0.05,\"far_dist\":4800,\"tile_key\":" + str(i_tile_k) + ",\"res\":\"1280x720\",\"characters\":2,\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"CafeNatter3D\",\"version\":\"1.0\",\"engine\":\"EcstaticaHF\",\"near_clip\":0.05,\"far_dist\":4800,\"characters\":[\"Clara\",\"Maeve\"],\"beats\":4,\"moods\":[\"Morning Sun\",\"Golden Afternoon\",\"Cozy Rainy Dusk\"],\"cameras\":5,\"dws\":true,\"pbr\":true,\"offline\":true}");
    return 0;
  }
  if (args_len() >= 2 && arg_at(1) == "--smoke-test") || s_ai == "smoke" {
    return run_smoke_test();
  }

  i_win = game_create("The Corner Cafe — Two Ladies Having a Natter (3D)", 1280, 720, false);
  if i_win < 0 { return 1; }

  g_fb @stack(framebuffer) = img(480, 270);
  l_cam[64] @stack(scene_buf) = [];
  i_cam_mode = 0;
  i_mood = 1;
  b_show_hud = true;
  b_paused = false;
  b_gpu_boost = true;
  b_run = true;

  f_anim_t = 1.5;
  f_orb_yaw = 0.0;
  f_orb_dist = 2.60;
  w_cam_eye = vec3(0.0, 1.32, -2.45);
  w_tgt_eye = w_cam_eye;
  w_piv = vec3(0.0, 1.0, 0.0);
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
    if game_key_pressed(78) { i_mood = (i_mood + 1) % 3; }
    if game_key_pressed(67) { i_cam_mode = (i_cam_mode + 1) % 5; }
    if game_key_pressed(49) { i_cam_mode = 1; }
    if game_key_pressed(50) { i_cam_mode = 2; }
    if game_key_pressed(51) { i_cam_mode = 3; }
    if game_key_pressed(52) { i_cam_mode = 4; }
    if game_key_down(65) || game_key_down(37) { f_orb_yaw -= 1.1 * f_dt; }
    if game_key_down(68) || game_key_down(39) { f_orb_yaw += 1.1 * f_dt; }
    if game_key_down(87) || game_key_down(38) { f_orb_dist = max(f_orb_dist - 1.2 * f_dt, 1.45); }
    if game_key_down(83) || game_key_down(40) { f_orb_dist = min(f_orb_dist + 1.2 * f_dt, 3.20); }

    compute_cam_shot(in i_cam_mode, in f_anim_t, in f_orb_yaw, in f_orb_dist, out w_tgt_eye, out w_piv);
    w_cam_eye = e3.spring_cam_follow(in w_cam_eye, in w_tgt_eye, in 4.5, in f_dt);
    w_cam_eye = clamp_cam_ground(in w_cam_eye, in floor_height_at(in w_cam_eye.x, in w_cam_eye.z), in 0.55);

    compute_natter_pose(in f_anim_t, in i_mood, in w_cam_eye, in w_piv, in 480.0, in 270.0, inout l_cam);
    dispatch(render_cafe_frame, 480, 270, out g_fb, in l_cam);

    draw_cafe_hud(in i_win, in l_cam, in i_cam_mode, in i_mood, in b_show_hud, in b_paused, in f_fps);
    game_present(i_win, in g_fb, select(b_gpu_boost, 0.25, 0.0), 0.0, 0.22, 0.28, b_gpu_boost);
    game_sleep_ms(1);
  }
  game_destroy(i_win);
  return 0;
}
