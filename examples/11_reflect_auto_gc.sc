// examples/11_reflect_auto_gc.sc
// Demonstrates Optional Per-Stack Automatic Garbage Collection (gc: auto / gc: reflect)
// paired with Zero-Allocation Dynamic Reflection — zero stop-the-world pauses, zero heap boxes.

@mem(64KB);
@cache(4KB);
@call(4KB);

// Stack 1: Manual stack (gc: off by default) -> ZERO GC/drop overhead
@stack manual_geom(4KB);
// Stack 2: Automatic Last-Use GC -> compiler reclaims dead buffers immediately after last use
@stack auto_pool(2KB, gc: auto);
// Stack 3: Reflection-guided GC -> full runtime telemetry + metadata introspection
@stack smart_scene(2KB, cache: 512B, gc: reflect);

fn compute_wave(in f_phase, in i_scale) -> f64 {
  return sin(f_phase) * float(i_scale);
}

fn demo_auto_gc() -> f64 {
  f_acc = 0.0;
  // Allocate 6 sequential 64-element lists (6 * 528B = 3,168B total!) inside a 2KB GC stack.
  // Without gc: auto this fails statically (E_STACK_OVF) and overflows at runtime;
  // with gc: auto each buffer is deterministically freed right after its last read.
  l_b1[64] @stack(auto_pool) = [1.0, 2.0, 3.0, 4.0];
  f_acc += list_sum(l_b1);

  l_b2[64] @stack(auto_pool) = [5.0, 6.0, 7.0, 8.0];
  f_acc += list_sum(l_b2);

  l_b3[64] @stack(auto_pool) = [9.0, 10.0, 11.0, 12.0];
  f_acc += list_sum(l_b3);

  l_b4[64] @stack(auto_pool) = [13.0, 14.0, 15.0, 16.0];
  f_acc += list_sum(l_b4);

  l_b5[64] @stack(auto_pool) = [17.0, 18.0, 19.0, 20.0];
  f_acc += list_sum(l_b5);

  l_b6[64] @stack(auto_pool) = [21.0, 22.0, 23.0, 24.0];
  f_acc += list_sum(l_b6);

  return f_acc;
}

fn demo_reflection() -> void {
  // Manual stack allocation (no auto-GC overhead)
  w_pos @stack(manual_geom) = vec3(1.0, 2.0, 3.0);
  m_xf @stack(manual_geom) = mat(4, 4);

  // Scoped reflection-guided stack allocation
  region @stack(smart_scene) {
    l_pts[64] = [0.25, 0.5, 0.75, 1.0];
    f_w = list_sum(l_pts);
    print("smart_scene live bytes inside region = " + str(reflect_stack_live("smart_scene")) + " (sum=" + str(f_w) + ")");
  }

  print("--- Compile-Time + Flat Dynamic Reflection ---");
  print("typeof(w_pos)  = " + typeof(w_pos) + ", sizeof = " + str(sizeof(w_pos)) + "B, fields = " + str(reflect_fields_count(w_pos)) + ", stack = " + stack_of(w_pos));
  print("typeof(m_xf)   = " + typeof(m_xf) + ", sizeof = " + str(sizeof(m_xf)) + "B, fields = " + str(reflect_fields_count(m_xf)) + ", stack = " + stack_of(m_xf));
  print("fn sig         = " + reflect_fn_sig("compute_wave"));

  print("--- Stack Introspection ---");
  print("manual_geom : " + reflect_stack_info("manual_geom"));
  print("auto_pool   : " + reflect_stack_info("auto_pool"));
  print("smart_scene : " + reflect_stack_info("smart_scene"));
  print("auto_pool cap=" + str(reflect_stack_cap("auto_pool")) + "B, live=" + str(reflect_stack_live("auto_pool")) + "B, reclaimed=" + str(reflect_stack_reclaimed("auto_pool")) + "B, efficiency=" + str(reflect_gc_efficiency("auto_pool")));
  i_swept = reflect_gc_sweep("smart_scene");
  print("smart_scene sweep reclaimed = " + str(i_swept) + "B");
}

fn main() -> i64 {
  f_sum = demo_auto_gc();
  print("auto_pool 6x528B (3168B) in 2048B sum = " + str(f_sum) + " + wave=" + str(compute_wave(0.5, 2)));
  demo_reflection();
  return 0;
}
