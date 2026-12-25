// Example 01: Preset Variable Labels, Extendable Lists & Controlled clear GC
@mem(8KB);
@cache(2KB);
@call(1KB);

fn main() -> void {
  // Preset labels infer static types and @mem footprints automatically:
  i_count = 4;
  f_gain = 1.5;
  b_ready = true;
  s_tag = "preset-gc-demo";
  v_weights = vec(1.0, 2.0, 3.0, 4.0);

  // Numbered temporary buffers for range & wildcard clearing
  i_buf1 = 10;
  i_buf2 = 20;
  i_buf3 = 30;
  i_tmp_a = 99;
  f_tmp_b = 3.14;

  // Extendable stack list with bounded capacity [32]
  l_scores[32] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
  l_scores.push(70.0);
  l_scores.push(80.0);
  print(s_tag, "initial len:", l_scores.len(), "vec[2]:", v_weights[2]);

  // 1. Multi-variable + wildcard + numbered range clear
  clear i_tmp_a f_tmp_b;
  clear i_buf[1..3];

  // 2. Partial extendable list clearing (in-place stack compaction)
  clear l_scores[0..2];     // removes indices 0, 1 -> [30..80]
  clear l_scores.tail(2);   // drops last 2 items -> [30, 40, 50, 60]
  print("after partial clears len:", l_scores.len(), "first:", l_scores[0]);

  clear l_scores.keep(2);   // keeps first 2 items only -> [30, 40]
  print("after keep(2):", l_scores);

  clear i_count f_gain b_ready s_tag v_weights l_scores;
}
