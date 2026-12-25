// Token-Compact AI Benchmark: Pipelines (|>), Ternary (?:), Expression-Bodied Functions (=>),
// Comma Multi-Init, Single-Arg Vector Splats, Extended Swizzles, Named @stack & Compression Codecs
@mem(2MB);
@cache(8KB);
@call(8KB);

@stack math_buf(256KB, cache: 8KB);
@stack tmp_arena(64KB);

include "std/nurbs" as nurbs;
include "std/compress" as comp;

fn sq_add(in f_x, in f_b) -> f64 => f_x * f_x + f_b;
fn clamp_unit(in f_x) -> f64 => clamp(f_x, 0.0, 1.0);

fn main() -> i64 {
  // 1. Comma multi-init & broadcast
  f_a, f_b, f_c = 2.0, 3.0, 4.0;
  f_x0, f_y0 = 1.0;

  // 2. Pipeline (|>) + expression-bodied fns + ternary (?:)
  f_pipe = f_a |> sq_add(f_b) |> clamp_unit;
  f_sel = f_c > f_b ? (f_x0 + 10.0) : (f_y0 - 5.0);

  // 3. Single-arg vec splat + extended swizzles + 3D compression codec roundtrip
  w_v = vec3(0.25) + vec3(0.4, -0.3, 0.5);
  p_xz = w_v.xz;
  i_q = comp.quant_pack_vec3(in w_v, in 2.0);
  w_dec = comp.quant_unpack_vec3(in i_q, in 2.0);
  f_qerr = length(w_v - w_dec);

  w_n = normalize(vec3(0.35, 0.85, -0.42));
  i_on = comp.normal_pack_i32(in w_n);
  w_ndec = comp.normal_unpack_i32(in i_on);
  f_nerr = length(w_n - w_ndec);

  // 4. Rational NURBS exact quarter circle accuracy
  v_c0 = nurbs.nurbs_circle_cp(in 0, in 1.0);
  v_c1 = nurbs.nurbs_circle_cp(in 1, in 1.0);
  v_c2 = nurbs.nurbs_circle_cp(in 2, in 1.0);
  w_arc = nurbs.nurbs_eval_curve(in vec3(v_c0.x, v_c0.y, v_c0.z), in vec3(v_c1.x, v_c1.y, v_c1.z), in vec3(v_c2.x, v_c2.y, v_c2.z), in v_c0.w, in v_c1.w, in v_c2.w, in 0.42);
  f_rad_err = abs(length(w_arc) - 1.0);

  // 5. Named @stack buffer + delta/list_dot + stack clear
  l_vals[32] @stack(math_buf) = [1.0, 3.0, 6.0, 10.0];
  l_dlt[32] @stack(tmp_arena) = [];
  l_rec[32] @stack(tmp_arena) = [];
  comp.delta_encode_list(in l_vals, out l_dlt);
  comp.delta_decode_list(in l_dlt, out l_rec);
  f_dlt_dot = list_dot(l_vals, l_rec);
  clear @stack(tmp_arena);

  print("AI_COMPACT pipe=" + str(f_pipe) + " sel=" + str(f_sel) + " xz=" + str(p_xz.x) + "," + str(p_xz.y) + " qerr=" + str(f_qerr) + " nerr=" + str(f_nerr) + " rad_err=" + str(f_rad_err) + " dot=" + str(f_dlt_dot));
  return 0;
}
