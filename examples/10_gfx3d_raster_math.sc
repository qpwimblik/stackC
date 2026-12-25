// Example 10: Pure-stackC 3D Linear Algebra, Quaternions & Barycentric Triangle Rasterizer
@mem(384KB);
@cache(8KB);
@call(4KB);

include "std/linalg" as la;
include "std/engine3d" as e3;

fn raster_tri(
  in p_a, in p_b, in p_c,
  in f_za, in f_zb, in f_zc,
  in w_col,
  inout g_fb, inout m_zbuf, in i_w, in i_h
) -> void {
  i_x0 = int(clamp(min(p_a.x, min(p_b.x, p_c.x)), 0.0, i_w - 1.0));
  i_x1 = int(clamp(max(p_a.x, max(p_b.x, p_c.x)) + 1.0, 0.0, i_w - 1.0));
  i_y0 = int(clamp(min(p_a.y, min(p_b.y, p_c.y)), 0.0, i_h - 1.0));
  i_y1 = int(clamp(max(p_a.y, max(p_b.y, p_c.y)) + 1.0, 0.0, i_h - 1.0));

  for i_y in i_y0..(i_y1 + 1) {
    for i_x in i_x0..(i_x1 + 1) {
      w_bary = la.barycentric2d(in vec2(i_x + 0.5, i_y + 0.5), in p_a, in p_b, in p_c);
      if w_bary.x >= 0.0 && w_bary.y >= 0.0 && w_bary.z >= 0.0 {
        f_depth = w_bary.x * f_za + w_bary.y * f_zb + w_bary.z * f_zc;
        if f_depth < m_zbuf[i_y, i_x] {
          m_zbuf[i_y, i_x] = f_depth;
          g_fb.set(i_x, i_y, rgba(w_col.x, w_col.y, w_col.z, 1.0));
        }
      }
    }
  }
}

fn ndc_to_screen(in w_ndc, in i_w, in i_h) -> vec2 {
  return vec2((w_ndc.x * 0.5 + 0.5) * i_w, (0.5 - w_ndc.y * 0.5) * i_h);
}

fn main() -> i64 {
  i_w = 160;
  i_h = 120;
  g_fb = img(160, 120);
  g_fb.clear_img(rgba(0.05, 0.08, 0.14, 1.0));
  m_zbuf = mat(120, 160, 100.0);

  // Camera & MVP setup with mat4 + quaternions
  q_a = la.quat_from_euler(in 0.2, in 0.1, in 0.0);
  q_b = la.quat_from_euler(in 0.9, in 0.35, in 0.15);
  q_spin = quat_slerp(q_a, q_b, 0.65);

  f_ease_r = e3.ecstatica_hf_anim_focus_ease(in 0.65, in 1.25);
  i_tk_r = e3.ecstatica_hf_tile_key(in 4, in 3, in 0);
  f_hfz_r = e3.ecstatica_hf_zbuf_encode(in 3.2, in 0.05, in 4800.0, in 1.25);
  f_hfz_rw = e3.ecstatica_hf_zbuf_test(in f_hfz_r, in 1.0);
  f_hfz_rs = e3.ecstatica_hf_zbuf_smin(in f_hfz_r, in 1.0, in 0.012, in 0.55, in 1.25);
  w_eye = la.orbit_camera(in 0.55 + (f_ease_r - 0.5) * 0.08 + (f_hfz_rw - f_hfz_rs) * 0.0, in 0.35, in 3.2);
  m_view = mat4_lookat(w_eye, vec3(0.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));
  m_proj = mat4_perspective(1.0472, i_w / i_h, 0.05, 4800.0);
  m_mvp = la.mvp_matrix(in mat4_identity(), in m_view, in m_proj);
  w_light = normalize(vec3(0.55, 0.80, 0.45));

  // Rotated octahedron vertices transformed via quat_rotate + EcstaticaHF rot3 & MVP
  w_top = e3.ecstatica_hf_rot3_apply(in quat_rotate(q_spin, vec3(0.0, 1.05, 0.0)), in 0.06, in 0.03, in 0.01);
  w_bot = e3.ecstatica_hf_rot3_apply(in quat_rotate(q_spin, vec3(0.0, -1.05, 0.0)), in 0.06, in 0.03, in 0.01);
  w_px  = e3.ecstatica_hf_rot3_apply(in quat_rotate(q_spin, vec3(0.95, 0.0, 0.0)), in 0.06, in 0.03, in 0.01);
  w_nx  = e3.ecstatica_hf_rot3_apply(in quat_rotate(q_spin, vec3(-0.95, 0.0, 0.0)), in 0.06, in 0.03, in 0.01);
  w_pz  = e3.ecstatica_hf_rot3_apply(in quat_rotate(q_spin, vec3(0.0, 0.0, 0.95)), in 0.06, in 0.03, in 0.01);
  w_nz  = e3.ecstatica_hf_rot3_apply(in quat_rotate(q_spin, vec3(0.0, 0.0, -0.95)), in 0.06, in 0.03, in 0.01);

  w_n_top = la.transform_point(in m_mvp, in w_top);
  w_n_bot = la.transform_point(in m_mvp, in w_bot);
  w_n_px  = la.transform_point(in m_mvp, in w_px);
  w_n_nx  = la.transform_point(in m_mvp, in w_nx);
  w_n_pz  = la.transform_point(in m_mvp, in w_pz);
  w_n_nz  = la.transform_point(in m_mvp, in w_nz);

  p_top = ndc_to_screen(in w_n_top, in i_w, in i_h);
  p_bot = ndc_to_screen(in w_n_bot, in i_w, in i_h);
  p_px  = ndc_to_screen(in w_n_px,  in i_w, in i_h);
  p_nx  = ndc_to_screen(in w_n_nx,  in i_w, in i_h);
  p_pz  = ndc_to_screen(in w_n_pz,  in i_w, in i_h);
  p_nz  = ndc_to_screen(in w_n_nz,  in i_w, in i_h);

  // Rasterize 8 octahedron faces with EcstaticaHF Hyper-Focal Full-View PBR shading
  raster_tri(in p_top, in p_pz, in p_px, in w_n_top.z, in w_n_pz.z, in w_n_px.z, in clamp(e3.ecstatica_hf_pbr_fullview(in (w_top + w_pz + w_px) * 0.33, in normalize(cross(w_pz - w_top, w_px - w_top)), in normalize(w_eye), in vec3(0.22, 0.72, 0.98), in 0.28, in 0.15, in w_light, in 3.2, in 1.25), vec3(0.0), vec3(1.0)), inout g_fb, inout m_zbuf, in i_w, in i_h);
  raster_tri(in p_top, in p_px, in p_nz, in w_n_top.z, in w_n_px.z, in w_n_nz.z, in clamp(e3.ecstatica_hf_pbr_fullview(in (w_top + w_px + w_nz) * 0.33, in normalize(cross(w_px - w_top, w_nz - w_top)), in normalize(w_eye), in vec3(0.32, 0.88, 0.74), in 0.28, in 0.15, in w_light, in 3.2, in 1.25), vec3(0.0), vec3(1.0)), inout g_fb, inout m_zbuf, in i_w, in i_h);
  raster_tri(in p_top, in p_nz, in p_nx, in w_n_top.z, in w_n_nz.z, in w_n_nx.z, in clamp(e3.ecstatica_hf_pbr_fullview(in (w_top + w_nz + w_nx) * 0.33, in normalize(cross(w_nz - w_top, w_nx - w_top)), in normalize(w_eye), in vec3(0.65, 0.55, 0.96), in 0.28, in 0.15, in w_light, in 3.2, in 1.25), vec3(0.0), vec3(1.0)), inout g_fb, inout m_zbuf, in i_w, in i_h);
  raster_tri(in p_top, in p_nx, in p_pz, in w_n_top.z, in w_n_nx.z, in w_n_pz.z, in clamp(e3.ecstatica_hf_pbr_fullview(in (w_top + w_nx + w_pz) * 0.33, in normalize(cross(w_nx - w_top, w_pz - w_top)), in normalize(w_eye), in vec3(0.96, 0.48, 0.72), in 0.28, in 0.15, in w_light, in 3.2, in 1.25), vec3(0.0), vec3(1.0)), inout g_fb, inout m_zbuf, in i_w, in i_h);

  raster_tri(in p_bot, in p_px, in p_pz, in w_n_bot.z, in w_n_px.z, in w_n_pz.z, in clamp(e3.ecstatica_hf_pbr_fullview(in (w_bot + w_px + w_pz) * 0.33, in normalize(cross(w_px - w_bot, w_pz - w_bot)), in normalize(w_eye), in vec3(0.18, 0.58, 0.85), in 0.32, in 0.12, in w_light, in 3.2, in 1.25), vec3(0.0), vec3(1.0)), inout g_fb, inout m_zbuf, in i_w, in i_h);
  raster_tri(in p_bot, in p_nz, in p_px, in w_n_bot.z, in w_n_nz.z, in w_n_px.z, in clamp(e3.ecstatica_hf_pbr_fullview(in (w_bot + w_nz + w_px) * 0.33, in normalize(cross(w_nz - w_bot, w_px - w_bot)), in normalize(w_eye), in vec3(0.24, 0.72, 0.62), in 0.32, in 0.12, in w_light, in 3.2, in 1.25), vec3(0.0), vec3(1.0)), inout g_fb, inout m_zbuf, in i_w, in i_h);
  raster_tri(in p_bot, in p_nx, in p_nz, in w_n_bot.z, in w_n_nx.z, in w_n_nz.z, in clamp(e3.ecstatica_hf_pbr_fullview(in (w_bot + w_nx + w_nz) * 0.33, in normalize(cross(w_nx - w_bot, w_nz - w_bot)), in normalize(w_eye), in vec3(0.52, 0.42, 0.82), in 0.32, in 0.12, in w_light, in 3.2, in 1.25), vec3(0.0), vec3(1.0)), inout g_fb, inout m_zbuf, in i_w, in i_h);
  raster_tri(in p_bot, in p_pz, in p_nx, in w_n_bot.z, in w_n_pz.z, in w_n_nx.z, in clamp(e3.ecstatica_hf_pbr_fullview(in (w_bot + w_pz + w_nx) * 0.33, in normalize(cross(w_pz - w_bot, w_nx - w_bot)), in normalize(w_eye), in vec3(0.84, 0.36, 0.58), in 0.32, in 0.12, in w_light, in 3.2, in 1.25), vec3(0.0), vec3(1.0)), inout g_fb, inout m_zbuf, in i_w, in i_h);

  i_ok = g_fb.save_bmp("output_raster3d.bmp");
  print("3D rasterizer saved:", i_ok, "tile:", i_tk_r, "center RGBA:", g_fb.get(80, 60));
  clear g_fb;
  return i_ok;
}

@components {
  linalg: +[barycentric2d, mvp_matrix, transform_point, orbit_camera, quat_from_euler], -[vec2_rot, vec3_project];
  e3: +[ecstatica_hf_rot3_apply, ecstatica_hf_anim_focus_ease, ecstatica_hf_pbr_fullview, ecstatica_hf_tile_key, ecstatica_hf_zbuf_encode, ecstatica_hf_zbuf_test, ecstatica_hf_zbuf_smin];
}
