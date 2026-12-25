"""Part II (Chapters 4-6) of the Human Explanatory Guide."""
from __future__ import annotations

from .guide_styles import (
    callout,
    code_block,
    diagram_box,
    side_by_side,
    svg_cache_wall,
    svg_rc_tree_shaking,
    svg_zero_lock_dag,
)


def render_h_ch4() -> str:
    cache_code = code_block(
        """@mem(64KB); @cache(4KB); @call(2KB);

fn convolve(in l_sig) -> f64 {
  l_taps[16] @cache = [0.25, 0.5, 0.25, 0.125]; // Lives in L1 @cache
  f_acc = 0.0;
  for i_base in 0..256 step 64 {
    prefetch l_sig[i_base..i_base + 64] -> @cache[1];
    pin l_sig[i_base..i_base + 64] -> @cache[1];
    for i_k in 0..64 {
      f_acc += pipe(l_sig[i_base + i_k]) * pipe(l_taps[i_k % 4]);
    }
    evict l_sig;
  }
  return f_acc;
}""",
        title="Cache-Window Tiling With Static Proof of Fit",
    )

    return f"""
<section class="chapter">
  <span class="part-tag">Part II • Hardware Locality, Zero-Lock Concurrency &amp; Scale</span>
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 4</div>
    <h1 class="chapter-title">Teaching AI to Respect Silicon: The @cache Window &amp; pipe()</h1>
  </div>

  <p>
    Here is an open secret of modern computing: arithmetic on a CPU is almost free compared to reading main RAM. An L1 cache hit takes roughly 3–4 CPU cycles; a cold DRAM miss wastes 150–250 cycles while the arithmetic units sit idle. Yet in Python, C#, or naive C++/Rust, cache behavior is completely invisible to both the programmer and the compiler.
  </p>

  <p>
    An AI writing typical C++ might write a clean double loop that accidentally thrashes the L1 cache by 16 KB, losing 5&times; performance—and the compiler cheerfully says <em>&ldquo;Build succeeded.&rdquo;</em>
  </p>

  {diagram_box(svg_cache_wall(), "Figure 4.1", "Explicit @cache window management: instead of hoping hardware prefetchers guess correctly, stackC lets the AI stage exact 64B-aligned tiles and measures pipe utilization statically.")}

  <h2>4.1 Explicit Cache Directives Instead of Blind Hope</h2>
  <p>
    <strong>stackC</strong> exposes L1 SRAM capacity as an explicit lower partition of memory called the <strong><code>@cache</code> window</strong> (plus optional per-stack cache budgets on named <code>@stack</code> arenas):
  </p>
  <ul>
    <li><strong>Declare hot data in place:</strong> Mark small lookup tables or NURBS control knots with <code>@cache</code> so they stay resident.</li>
    <li><strong>Stage streaming tiles explicitly:</strong> <code>pin</code> and <code>prefetch</code> bring a slice of a large <code>@mem</code> array into a numbered cache slot before a hot inner loop starts, and <code>evict</code> frees the slot when the tile finishes.</li>
    <li><strong>Measure inner-loop efficiency statically:</strong> Reading via <code>pipe(l_tile[i])</code> asserts that the datum is hot in <code>@cache</code>. If an AI forgets to pin a buffer before calling <code>pipe()</code>, Pass 3 warns <code>W_PIPE_MISS</code>; if total pinned bytes exceed <code>@cache(...)</code>, compilation halts immediately with <code>E_CACHE_OVF</code> and exact byte deficits.</li>
  </ul>

  {cache_code}

  {callout("takeaway", "Why This Matters for AI", "An AI cannot attach a hardware VTune profiler during code generation, but it CAN read W_PIPE_MISS and E_CACHE_OVF from compiler telemetry—turning cache locality into an algebraic constraint it solves in one edit.")}
</section>
"""


def render_h_ch5() -> str:
    bad_par = code_block(
        """// Typical AI concurrency trap in Rust/C++:
let shared = Arc::new(Mutex::new(vec![]));
// Risk 1: Forgotten lock drop -> deadlock
// Risk 2: Contended lock -> 10x slower
// Risk 3: Wrong join order -> flaky float sum""",
        title="Runtime Locks & Contention Traps",
        lang="rust",
    )
    good_par = code_block(
        """functio add_chunk(in l_x, out l_dst,
                  reduce(+) f_tot) -> void {
  l_dst.push(l_x[0] * 2.0);
  f_tot += l_x[0];
}
// Proven disjoint -> OS threads, locks: 0
par {
  functio add_chunk(in l_a, out l_o1, reduce(+) f_sum);
  functio add_chunk(in l_b, out l_o2, reduce(+) f_sum);
}""",
        title="stackC Lock-Free Contract & Verified par",
        lang="stackc",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 5</div>
    <h1 class="chapter-title">Concurrency Without Deadlocks: functio Contracts &amp; par DAGs</h1>
  </div>

  <p>
    Parallel programming is notoriously treacherous because a data race can pass 99 runs and corrupt memory on the 100th. When an AI tries to parallelize C++ or Java/C#, it defaults to scattering mutexes—often creating lock contention slower than single-threaded execution, or non-deterministic float summation order across runs.
  </p>

  <p>
    <strong>stackC</strong> eliminates concurrency locks entirely by separating ordinary functions (<code>fn</code>) from parallel contract workers (<strong><code>functio</code></strong>) checked by a compile-time <strong>Disjoint Access Graph</strong>.
  </p>

  {diagram_box(svg_zero_lock_dag(), "Figure 5.1", "Compile-time disjointness verification: every functio argument states its exact mutability contract (in, out, inout, move, reduce), letting the compiler lower par blocks to lock-free std::thread::scope lanes.")}

  <h2>5.1 Five Parameter Modes Give the Compiler Perfect Visibility</h2>
  <ul>
    <li><code>in</code>: Strictly read-only shared input—safe for any number of parallel workers to read concurrently.</li>
    <li><code>out</code> / <code>inout</code>: Exclusive write ownership—the Disjoint Access Graph guarantees no two concurrent lanes touch the same target (otherwise rejecting with <code>E_RACE_CONFLICT</code>).</li>
    <li><code>move</code>: Transfers ownership completely to a spawned lane; subsequent caller access triggers <code>E_USE_AFTER_MOVE</code>.</li>
    <li><code>reduce(+)</code> / <code>reduce(*)</code>: Gives every thread a private register accumulator and folds them back in exact deterministic source order after joining—preserving bit-reproducible floating-point sums with zero atomics.</li>
  </ul>

  {side_by_side("Mutexes & Unpredictable Contention", bad_par, "Static Proof + std::thread::scope (0 Locks)", good_par)}

  {callout("hood", "Real Performance Impact", "Both stackC's 2D/3D GPU-style dispatch(...) kernel launcher and Zen Hoverkart's 1280x720 software renderer execute across multi-core row bands using this exact zero-lock model—keeping Telemetry locks: 0 across every build.")}
</section>
"""


def render_h_ch6() -> str:
    kit_code = code_block(
        """// Build reusable kit from multiple .rc units:
// stackc build-lib nurbs_scene.rc renderer3d.rc --name=custom/nurbs_kit -o nurbs_kit.sclib

@mem(32KB); @cache(4KB); @call(4KB);
include "examples/nurbs_engine/nurbs_kit.sclib" as kit;

fn main() -> f64 {
  w_p = kit.nurbs_surf_pos(in 0.5, in 0.5);
  p_k = kit.pack_scene_patch(in 0.5, in 0.5, in 10.0);
  return w_p.y + (p_k.x > 0.0 ? 1.0 : 0.0);
}
// Bottom manifest emitted AFTER AI finishes writing main():
@components { kit: +[nurbs_surf_pos, pack_scene_patch]; }""",
        title="Verified Client Importing Only 2 of 6 Library Functions (pruned_fns: 4, saved_icache_b: 1504)",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 6</div>
    <h1 class="chapter-title">Scaling Multi-File AI Codebases: .rc Units, build-lib &amp; Pruning</h1>
  </div>

  <p>
    Once a project grows past one file—say a 3D engine split into geometry generation, PBR shading, and main simulation—conventional toolchains force an AI to juggle build scripts, header/forward-declaration sync, and bloated library imports that spill out of CPU instruction caches.
  </p>

  <p>
    <strong>stackC v3.0</strong> gives AI agents two complementary scaling primitives: direct multi-file <code>.sc</code>/<code>.rc</code> linking and selective component libraries (<code>.sclib</code>).
  </p>

  {diagram_box(svg_rc_tree_shaking(), "Figure 6.1", "Bottom-up @components manifests match left-to-right LLM emission and tree-shake unused library functions before I-Cache budgeting or Rust codegen.")}

  <h2>6.1 Multi-File <code>.rc</code> Merging &amp; <code>build-lib</code></h2>
  <p>
    An AI can split domain components cleanly across <code>.rc</code> files (using <code>export fn</code> or <code>export @gpu(8, 8) functio</code>) and compile them directly into one binary via positional arguments:
  </p>
  <p>
    <code>stackc build main.sc nurbs_scene.rc renderer3d.rc -o nurbs_demo.exe</code>
  </p>
  <p>
    Or package those same <code>.rc</code> units into a redistributable module with <code>stackc build-lib</code>:
  </p>
  <p>
    <code>stackc build-lib nurbs_scene.rc renderer3d.rc --name=custom/nurbs_kit -o nurbs_kit.sclib</code>
  </p>

  <h2>6.2 Why Bottom-of-File <code>@components</code> Matches Autoregressive AI</h2>
  <p>
    In Python, Rust, or TypeScript, imports belong at the top of the file—requiring the AI to predict every helper function it will end up needing <em>before</em> writing the algorithm. Often it emits unused imports or misses one and hits a compile cycle. Because <strong>stackC</strong> allows <code>@components &#123; ... &#125;</code> at the <em>bottom</em> of the file, the AI writes the algorithm first and lists only the exact component subset it actually called. Unused library functions are pruned immediately—lowering instruction-cache pressure (<code>saved_icache_b</code>) and <code>@call</code> overhead automatically.
  </p>

  {kit_code}

  {callout("takeaway", "Verified Tree-Shaking Run", "Compiling the snippet above with self-hosted stackc.exe reports ok:true, icache_b:608, saved_icache_b:1504, pruned_fns:4—cutting over 71% of unused library code cleanly.")}
</section>
"""
