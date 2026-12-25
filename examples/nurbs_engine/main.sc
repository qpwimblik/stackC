// Multi-Stack & Multi-.rc NURBS + T-Spline Curved 3D Engine Demo
@mem(4MB);
@cache(16KB);
@call(16KB);

@stack geom(4MB, cache: 16KB);
@stack frame(8MB);
@stack scratch(1MB);

include "std/nurbs" as nurbs;
include "std/tspline" as tsp;
include "std/compress" as comp;
include "std/engine3d" as e3d;

fn main() -> i64 {
  // 1. Named @stack(geom): evaluate bicubic NURBS shell & T-spline hydrofoil geometry
  l_cps[128] @stack(geom) = [];
  i_u = 0; i_v = 0;
  f_px = 0.0; f_pz = 0.0; f_py = 0.0;
  for i_v in 0..4 {
    for i_u in 0..4 {
      f_px = (float(i_u) - 1.5) * 1.8;
      f_pz = (float(i_v) - 1.5) * 1.8;
      f_py = 1.2 * cos(f_px * 0.45) * cos(f_pz * 0.45);
      l_cps.push(f_px);
      l_cps.push(f_py);
      l_cps.push(f_pz);
      l_cps.push((i_u == 1 || i_u == 2) ? 1.414 : 1.0);
    }
  }
  w_nurbs_pt = nurbs.nurbs_eval_patch_list(in l_cps, in 0, in 0.5, in 0.5);
  w_tsp_pt = tsp.tspline_surface_patch(in l_cps, in 0, in 0.5, in 0.5, in 0.65);
  f_arc_err = eval_circle_arc_err(in 0.37, in 2.5);

  // 2. Named @stack(scratch): verify Q10 + Octahedral mesh & palette procedural compression
  l_raw[64] @stack(scratch) = [];
  for i_u in 0..8 {
    p_pk = pack_scene_patch(in float(i_u) / 7.0, in 0.5, in 10.0);
    l_raw.push(p_pk.x);
    l_raw.push(p_pk.y);
  }
  f_comp_ratio = comp.compress_ratio_bytes(in 8 * 48, in 8 * 8);
  f_pbr_lum = length(e3d.pbr_ibl_lit(in w_nurbs_pt, in vec3(0.0, 1.0, 0.0), in vec3(0.0, 0.5, 1.0), in vec3(0.8, 0.7, 0.5), in 0.3, in 0.1, in vec3(0.5, 0.8, 0.4)));
  clear @stack(scratch);

  // 3. Named @stack(frame): render high-fidelity 3D NURBS/T-spline frame via @gpu renderer3d.rc
  i_w = 480;
  i_h = 270;
  g_fb @stack(frame) = img(i_w, i_h);
  dispatch(render_nurbs_3d, i_w, i_h, in i_w, in i_h, in 0.65, out g_fb);
  i_saved = g_fb.save_bmp("output_nurbs3d.bmp");

  print("NURBS3D_DEMO saved=" + str(i_saved) + " size=" + str(i_w) + "x" + str(i_h) + " comp=" + str(f_comp_ratio) + "x arc_err=" + str(f_arc_err) + " pbr_lum=" + str(f_pbr_lum));
  print("PATCH_CENTER nurbs=" + str(w_nurbs_pt.y) + " tspline=" + str(w_tsp_pt.y) + " rc_surf=" + str(nurbs_surf_pos(in 0.5, in 0.5).y));
  return 0;
}
