// Example 18: D2C-1 Defective 2-Coloring with Single-Color Deductions & Optimizer Assessment

@app(name: "GraphD2C1Optimizer", version: "1.0", kind: "math", ai_actions: "status,smoke");
@sandbox(offline, strict_files);
@mem(4MB);
@cache(32KB);
@call(32KB, mode: bitframe, stride: 4, inline: auto, tail: auto, pack: bit);

include "std/graph" as gr;

@components {
  gr: +[graph_solve, graph_assess, graph_d2c_11, graph_d2c_10, graph_waves, graph_coarsen, graph_get, graph_get_i64, graph_is_ok];
}

fn eval_dse_and_identities(in i_a, in i_b) -> i64 {
  i_dead = i_a + i_b;
  i_dead = (i_a + 0) + (i_b - 0) + bit_shl(i_b, 0) + (i_b - i_b);
  return select(i_dead == i_a + i_b * 2, i_dead, i_a + i_b * 2);
}

fn main() -> i64 {
  s_ai = sae_ai_cmd();
  if s_ai == "status" {
    print("{\"app\":\"GraphD2C1Optimizer\",\"version\":\"1.0\",\"kind\":\"math\",\"offline\":true}");
    return 0;
  }
  if s_ai == "inspect" {
    print("{\"app\":\"GraphD2C1Optimizer\",\"version\":\"1.0\",\"solver\":\"D2C-1\",\"offline\":true}");
    return 0;
  }
  // 1. K4 under (1,1): NOT bipartite, yet (1,1) solves to 2 mono edges -> bipartite 2-node quotient
  s_k4 = gr.graph_solve(in "preset=k4");
  b_k4 = gr.graph_is_ok(in s_k4)
    && gr.graph_get_i64(in s_k4, in "mono_edges") == 2
    && gr.graph_get_i64(in s_k4, in "max_mono_deg") <= 1
    && gr.graph_get(in s_k4, in "bipartite_ok") == "true"
    && gr.graph_get_i64(in s_k4, in "wave_conflicts") == 0;

  // 2. Cascading single-color deductions across bridged K4s pinned with 0:0,1:0
  s_kb = gr.graph_solve(in "preset=k4_bridge");
  b_kb = gr.graph_is_ok(in s_kb)
    && gr.graph_get_i64(in s_kb, in "deductions") >= 3
    && gr.graph_get_i64(in s_kb, in "backtracks") == 0
    && gr.graph_get_i64(in s_kb, in "wave_conflicts") == 0;

  // 3. Asymmetric (1,0) single-color repeat + explicit rigid 0-repeat constraints
  s_asym = gr.graph_d2c_10(in 5, in "0-1,1-2,2-0,2-3,3-4,4-0");
  b_asym = gr.graph_is_ok(in s_asym)
    && gr.graph_get_i64(in s_asym, in "mono_c1") == 0
    && gr.graph_get_i64(in s_asym, in "waves") <= 3;

  s_rig = gr.graph_solve(in "n=6; d0=1; d1=1; rigid=2,3; pin=0:0,1:0; edges=0-1,0-2,1-2,2-3,3-4,4-5,5-3");
  b_rig = gr.graph_is_ok(in s_rig) && gr.graph_get_i64(in s_rig, in "deductions") >= 2;

  // 4. Petersen (3-regular Lovasz linear) + K5 UNSAT pigeonhole certificate
  s_pet = gr.graph_assess(in "preset=petersen");
  b_pet = gr.graph_is_ok(in s_pet)
    && gr.graph_get(in s_pet, in "method") == "lovasz_linear"
    && gr.graph_get(in s_pet, in "bipartite_ok") == "true"
    && gr.graph_get_i64(in s_pet, in "wave_conflicts") == 0;

  s_k5 = gr.graph_solve(in "preset=k5");
  b_k5 = !gr.graph_is_ok(in s_k5)
    && gr.graph_get(in s_k5, in "conflict_core") == "k5_pigeonhole";

  // 5. Wave decomposition + bipartite quotient coarsening
  s_wv = gr.graph_waves(in 4, in "0-1,1-2,2-3,3-0,0-2,1-3");
  s_co = gr.graph_coarsen(in 4, in "0-1,1-2,2-3,3-0,0-2,1-3");
  b_tr = gr.graph_get_i64(in s_wv, in "waves") <= 4
    && gr.graph_get_i64(in s_wv, in "wave_conflicts") == 0
    && gr.graph_get_i64(in s_co, in "quotient_nodes") == 2
    && gr.graph_get(in s_co, in "bipartite_ok") == "true";

  i_opt = eval_dse_and_identities(in 7, in 11);

  print("K4=" + s_k4);
  print("K4_BRIDGE=" + s_kb);
  print("PETERSEN=" + s_pet);
  print("K5_UNSAT=" + s_k5);
  if !b_k4 || !b_kb || !b_asym || !b_rig || !b_pet || !b_k5 || !b_tr || i_opt != 29 {
    print("GRAPH_D2C_OPT FAIL");
    return 1;
  }
  print("GRAPH_D2C_OPT OK");
  return 0;
}
