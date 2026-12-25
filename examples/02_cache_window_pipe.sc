// Example 02: Explicit Lower @cache Window Integration & Direct pipe() Streaming
@mem(32KB);
@cache(4KB);
@call(1KB);

fn main() -> f64 {
  l_signal[256] = [];
  for i_i in 0..256 {
    l_signal.push(i_i * 0.25);
  }

  // Hot coefficients pinned permanently in lower @cache slot 0
  l_kernel[16] @cache = [0.25, 0.5, 0.25, 0.125];
  f_energy = 0.0;

  // Tile 256-element stream through @cache window in 64-element windows
  for i_base in 0..256 step 64 {
    prefetch l_signal[i_base..i_base + 64] -> @cache[1];
    pin l_signal[i_base..i_base + 64] -> @cache[1];

    for i_k in 0..64 {
      // pipe() streams directly from pinned @cache window to ALU
      f_s = pipe(l_signal[i_base + i_k]);
      f_w = pipe(l_kernel[i_k % 4]);
      f_energy += f_s * f_w;
    }

    flush l_signal[i_base..i_base + 64];
    evict l_signal;
  }

  evict l_kernel;
  print("streamed cache-window energy:", f_energy);
  return f_energy;
}
