// Example 08: Pure-stackC 2D SDF Procedural Canvas (@gpu lock-free dispatch -> output_2d.bmp)
@mem(256KB);
@cache(8KB);
@call(4KB);

include "std/math" as math;
include "std/gfx2d" as gfx2d;

@gpu(8, 8) @target(gpu_wgsl) @budget(mem: 4KB, cache: 512B, call: 512B)
functio render_2d(in i_gx, in i_gy, in i_w, in i_h, out g_fb) -> void {
  f_aspect = i_w / max(i_h, 1.0);
  p_uv = vec2((2.0 * i_gx - i_w) / i_h, 1.0 - 2.0 * i_gy / i_h);
  f_px = 2.0 / i_h;

  // Procedural sky + subtle FBM stars/nebula backdrop
  f_neb = math.fbm2d(in p_uv * 2.4 + vec2(1.7, 0.9));
  c_bg = rgba(0.05 + 0.12 * f_neb, 0.08 + 0.14 * f_neb, 0.18 + 0.28 * f_neb, 1.0);

  // Smooth-blended SDF core: circle + rounded orbital box + accent arc segment
  f_d_orb = gfx2d.sd_circle(in p_uv - vec2(-0.35, 0.08), in 0.34);
  f_d_box = gfx2d.sd_box(in p_uv - vec2(0.32, -0.06), in vec2(0.28, 0.22));
  f_d_blob = gfx2d.smin(in f_d_orb, in f_d_box, in 0.24);
  f_fill_m = gfx2d.aa_fill(in f_d_blob, in f_px);
  f_rim_m = gfx2d.aa_stroke(in f_d_blob, in 0.018, in f_px);

  f_d_bar = gfx2d.sd_segment(in p_uv, in vec2(-0.65 * f_aspect * 0.6, -0.52), in vec2(0.65 * f_aspect * 0.6, -0.52));
  f_bar_m = gfx2d.aa_fill(in f_d_bar - 0.025, in f_px);

  w_grad = mix(vec3(0.14, 0.68, 0.98), vec3(0.95, 0.38, 0.72), saturate(0.5 + 0.5 * p_uv.x));
  c_blob = rgba(w_grad.x, w_grad.y, w_grad.z, f_fill_m);
  c_rim = rgba(0.96, 0.99, 1.0, f_rim_m * 0.92);
  c_bar = rgba(0.22, 0.95, 0.68, f_bar_m);

  c_out = gfx2d.blend_over(in c_bg, in c_blob);
  c_out = gfx2d.blend_over(in c_out, in c_rim);
  c_out = gfx2d.blend_over(in c_out, in c_bar);
  g_fb.set(i_gx, i_gy, c_out);
}

fn main() -> i64 {
  i_w = 160;
  i_h = 120;
  g_fb = img(160, 120);
  dispatch(render_2d, i_w, i_h, in i_w, in i_h, out g_fb);
  i_ok = g_fb.save_bmp("output_2d.bmp");
  c_center = g_fb.get(80, 60);
  print("2D SDF canvas saved:", i_ok, "center RGBA:", c_center);
  clear g_fb;
  return i_ok;
}

@components {
  math:  +[fbm2d, noise2d, hash12, fma, sin], -[abs, clamp, lerp, sqrt, pow, exp, cos, log, deg2rad, rad2deg, remap];
  gfx2d: +[sd_circle, sd_box, sd_segment, smin, aa_fill, aa_stroke, blend_over], -[tonemap_gamma];
}
