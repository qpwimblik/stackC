// Example 09: Branch-Free 3D SDF Raymarcher + Cook-Torrance PBR (@gpu + @shared + WGSL)
@mem(256KB);
@cache(8KB);
@call(4KB);

include "std/gfx3d" as gfx3d;
include "std/engine3d" as e3;

fn scene_sdf(in w_p) -> f64 {
  f_sph = gfx3d.sd_sphere(in w_p - vec3(0.0, 0.38, 0.0), in 0.62);
  f_tor = gfx3d.sd_torus(in w_p - vec3(0.0, 0.25, 0.0), in vec2(0.92, 0.19));
  f_obj = gfx3d.op_smooth_union(in f_sph, in f_tor, in 0.28);
  f_flr = gfx3d.sd_plane(in w_p, in -0.55);
  return min(f_obj, f_flr);
}

@gpu(8, 8) @shared(1KB) @target(gpu_wgsl) @budget(mem: 8KB, cache: 1KB, call: 1KB)
functio render_3d(in i_gx, in i_gy, in i_w, in i_h, out g_fb) -> void {
  w_sky_zenith @shared = vec3(0.09, 0.20, 0.48);
  w_sky_horizon @shared = vec3(0.68, 0.80, 0.94);

  p_uv = vec2((2.0 * i_gx - i_w) / i_h, 1.0 - 2.0 * i_gy / i_h);
  w_ro = vec3(0.0, 0.95, 3.25);
  w_rd = normalize(vec3(p_uv.x, p_uv.y - 0.16, -1.75));
  w_light = normalize(vec3(0.62, 0.78, 0.52));

  // Branch-free fixed-step sphere tracing with EcstaticaHF near clip 0.05 (warp_eff = 1.0)
  f_t = 0.05;
  f_d = 10.0;
  for i_step in 0..28 {
    w_q = fma(w_rd, vec3(f_t, f_t, f_t), w_ro);
    f_sd = scene_sdf(in w_q);
    f_d = f_sd;
    f_step_ok = step(f_t, 12.0) * step(0.002, f_sd);
    f_t = fma(f_sd, f_step_ok, f_t);
  }

  f_hit = step(f_d, 0.025) * step(f_t, 12.0);
  w_pos = fma(w_rd, vec3(f_t, f_t, f_t), w_ro);
  v_fv = e3.ecstatica_hf_fullview_cascade(in f_t, in 0.05, in 4800.0, in 0.55, in 1.25);
  f_mac = e3.ecstatica_hf_macro_relief(in w_pos, in f_t, in 0.05) * v_fv.x;
  f_ease = e3.ecstatica_hf_anim_focus_ease(in clamp(f_t * 0.1, 0.0, 1.0), in 1.25);
  f_hfz = e3.ecstatica_hf_zbuf_encode(in f_t, in 0.05, in 4800.0, in 1.25);
  f_hfz_w = e3.ecstatica_hf_zbuf_test(in f_hfz, in 1.0);
  f_hfz_s = e3.ecstatica_hf_zbuf_smin(in f_hfz, in 1.0, in 0.012, in 0.55, in 1.25);
  f_e = 0.004;
  w_n = normalize(vec3(
    scene_sdf(in w_pos + vec3(f_e, 0.0, 0.0)) - scene_sdf(in w_pos - vec3(f_e, 0.0, 0.0)),
    scene_sdf(in w_pos + vec3(0.0, f_e, 0.0)) - scene_sdf(in w_pos - vec3(0.0, f_e, 0.0)),
    scene_sdf(in w_pos + vec3(0.0, 0.0, f_e)) - scene_sdf(in w_pos - vec3(0.0, 0.0, f_e))
  ));

  // Checker floor vs metallic sculpture material selection via smooth step
  f_is_floor = step(w_pos.y, -0.52);
  f_chk = modf(floor(w_pos.x * 1.5) + floor(w_pos.z * 1.5), 2.0);
  w_floor_col = mix(vec3(0.16, 0.19, 0.25), vec3(0.52, 0.56, 0.64), abs(f_chk));
  w_obj_col = vec3(0.92, 0.68, 0.24);
  w_albedo = mix(w_obj_col, w_floor_col, f_is_floor);
  f_rough = mix(0.22, 0.72, f_is_floor);
  f_metal = mix(0.88, 0.05, f_is_floor);

  // Branch-free soft shadow march
  f_sh = 1.0;
  f_st = 0.08;
  for i_si in 0..8 {
    w_sp = fma(w_light, vec3(f_st, f_st, f_st), w_pos + w_n * 0.02);
    f_hs = scene_sdf(in w_sp);
    f_sh = min(f_sh, saturate(6.0 * f_hs / max(f_st, 0.05)));
    f_st += clamp(f_hs, 0.08, 0.45);
  }

  w_pbr = gfx3d.pbr_shade(in w_n, in -w_rd, in w_light, in w_albedo, in f_rough, in f_metal) * 0.55
        + e3.ecstatica_hf_pbr_fullview(in w_pos, in w_n, in -w_rd, in w_albedo, in clamp(f_rough + f_mac * 0.03, 0.06, 0.95), in f_metal, in w_light, in f_t, in 1.25) * 0.45;
  w_amb = w_albedo * vec3(0.16, 0.20, 0.28) * (0.94 + 0.08 * f_ease * f_hfz_w - f_hfz_s * 0.008);
  w_lit = fma(w_pbr, vec3(f_sh * 2.4, f_sh * 2.4, f_sh * 2.4), w_amb);
  w_sky = mix(w_sky_horizon, w_sky_zenith, saturate(w_rd.y * 1.6 + 0.2));
  w_hdr = mix(w_sky, w_lit, f_hit);
  c_out = gfx3d.aces_tonemap(in w_hdr);
  g_fb.set(i_gx, i_gy, c_out);
}

fn main() -> i64 {
  i_w = 160;
  i_h = 120;
  g_fb = img(160, 120);
  dispatch(render_3d, i_w, i_h, in i_w, in i_h, out g_fb);
  i_ok = g_fb.save_bmp("output_3d.bmp");
  i_tk = e3.ecstatica_hf_tile_key(in 4, in 3, in 0);
  c_mid = g_fb.get(80, 60);
  print("3D PBR raymarch saved:", i_ok, "tile:", i_tk, "center RGBA:", c_mid);
  clear g_fb;
  return i_ok;
}

@components {
  gfx3d: +[sd_sphere, sd_torus, sd_plane, op_smooth_union, pbr_shade, fresnel_schlick, ggx_ndf, aces_tonemap], -[sd_box3d];
  e3: +[ecstatica_hf_fullview_cascade, ecstatica_hf_macro_relief, ecstatica_hf_pbr_fullview, ecstatica_hf_anim_focus_ease, ecstatica_hf_tile_key, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin];
}
