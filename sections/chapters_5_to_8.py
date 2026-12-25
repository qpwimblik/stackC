"""Chapters 5-8 of the stackC AI Programming Manual."""
from __future__ import annotations

from .styles_and_svgs import (
    callout,
    code_block,
    diagram_box,
    svg_compile_time_verifier,
    svg_component_picker,
    svg_functio_par_dataflow,
    svg_region_lifecycle,
    table,
)


def render_ch5() -> str:
    inc_code = code_block(
        """@mem(16KB); @cache(4KB); @call(1KB);
include "std/math" as math;
include "std/dsp" as dsp;

fn main() -> f64 {
  l_wave = [0.2, 0.9, 1.8, 0.6, -1.2, 0.4, 0.1, -0.5];
  f_peak = dsp.normalize(inout l_wave);
  f_r = dsp.rms(in l_wave);
  return math.sqrt(in f_r);
}

// Placed at the BOTTOM for single-pass AI generation:
// Compiler keeps normalize (+ transitive _clamp_unit), rms, and sqrt;
// 12 unused functions across std/dsp & std/math are pruned (4,896B I-Cache saved)!
@components {
  dsp: +[normalize, rms], -[fir4, ema_filter, peak_detect];
  math: +[sqrt], -[sin, cos, exp, log, pow];
}""",
        title="5.1 Bottom-of-File @components Manifest with Selective Pruning",
    )

    lib_code = code_block(
        """// Authoring a .sclib library with private helpers & export components
module "std/dsp";

@budget(mem: 64B, cache: 0B, call: 96B)
fn _clamp_unit(in f_v) -> f64 {
  if f_v > 1.0 { return 1.0; }
  if f_v < -1.0 { return -1.0; }
  return f_v;
}

export component normalize {
  @budget(mem: 1024B, cache: 512B, call: 256B)
  fn normalize(inout l_sig) -> f64 { /* calls _clamp_unit transitively */ }
}""",
        title="5.2 Exporting Granular Components in stdlib/dsp.sclib",
    )

    impact_table = table(
        ["Include Mode", "Functions Loaded", "I-Cache Footprint", "@call Savings", "Error on Unpicked Call?"],
        [
            ["Full unpruned include", "15 functions", "6,912 B", "0 B", "No (dead bloat in I-Cache)"],
            ["Top-of-file <code>@components</code>", "3 picked + 1 helper", "2,016 B", "768 B", "Yes (<code>E_COMP_UNPICKED</code> / <code>E_COMP_BANNED</code>)"],
            ["Bottom-of-file <code>@components</code>", "3 picked + 1 helper", "2,016 B", "768 B", "Yes (single-pass AI optimal)"],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 5</div>
    <h1 class="chapter-title">Selective Includes (.sclib) &amp; @components Settings</h1>
  </div>

  <p>
    Importing an entire library in C or Rust pulls dozens of unused functions into the AST and forces conservative call-stack and I-Cache sizing. In <strong>stackC</strong>, every <code>.sclib</code> library is partitioned into named <code>export component</code> blocks. Your source file includes the library and uses a <code>@components</code> block—placed at either the <strong>top</strong> or the <strong>bottom</strong> of the file—to pick only the functions you want and exclude the rest.
  </p>

  {diagram_box(svg_component_picker(), "Figure 5.1", "The @components manifest prunes unused library functions in Pass 1 before @call stack budgeting and I-Cache emission.")}

  <h2>5.1 Top vs. Bottom Placement &amp; Transitive Resolution</h2>
  <ul>
    <li><strong>Bottom Placement (Recommended for AI):</strong> The AI writes its kernel first, sees the exact library functions it called, and emits <code>@components &#123; ... &#125;</code> at the bottom in one clean pass.</li>
    <li><strong>Top Placement:</strong> Placed right after <code>include</code> statements when locking down shared module policies.</li>
    <li><strong>Transitive Closure:</strong> If a picked component like <code>dsp.normalize</code> calls private helper <code>_clamp_unit</code>, Pass 1 automatically includes <code>_clamp_unit</code>—unless it was explicitly banned in <code>-[...]</code>, which raises <code>E_COMP_CONFLICT</code>.</li>
  </ul>

  {impact_table}
  {inc_code}
  {lib_code}
</section>
"""


def render_ch6() -> str:
    equations = code_block(
        """// Static High-Water-Mark Equations Evaluated by stackc Pass 3:
// 1. Sequential regions / cleared variables:
//    Peak(R1; R2) = max(Peak(R1), Peak(R2))
//    After `clear x;`: LiveMem -= sizeof(x); LiveCache -= cache_bytes(x);
//
// 2. Function calls across Stack 2 (@call):
//    PeakCall(A -> B) = FrameCall(A) + PeakCall(B)
//    PeakMem(A -> B)  = LiveMem(A) + PeakMem(B)
//
// 3. Conditional branches:
//    Peak(if c { T } else { E }) = max(Peak(T), Peak(E))
//
// 4. Bounded recursion:
//    @max_depth(K) fn R -> PeakCall = K * FrameCall(R)""",
        title="6.1 Mathematical Watermark Rules Verified at Compile Time",
    )

    verified_ex = code_block(
        """@mem(8KB); @cache(2KB); @call(512B);

@budget(mem: 1KB, cache: 0B, call: 512B)
@max_depth(6) // Proves bounded @call depth: 6 * 48B = 288B <= 512B
fn rec_sum(in l_xs, in i_idx) -> f64 {
  if i_idx >= l_xs.len() || i_idx >= 6 { return 0.0; }
  return l_xs[i_idx] + rec_sum(in l_xs, in i_idx + 1);
}

fn main() -> f64 {
  l_vals[8] = [1.0, 2.0, 3.0, 4.0];
  return rec_sum(in l_vals, in 0);
}""",
        title="6.2 Compile-Time Bounded Recursion & Budget Proof",
    )

    mig_table = table(
        ["Legacy Runtime Failure", "Runtime Penalty", "stackC Compile-Time Guardrail"],
        [
            ["Runtime stack canary / segfault", "Crash in production", "<code>@mem(...)</code> / <code>@call(...)</code> + <code>@budget(...)</code> proof"],
            ["Per-element bounds branch", "Branch mispredicts; kills SIMD", "Constant index proof (<code>E_IDX_OOB</code>) + bounded <code>for</code>"],
            ["Unbounded <code>while</code> loop", "Non-termination / unknown depth", "Mandatory <code>while @bound(K)</code> (<code>E_UNBOUNDED_WHILE</code>)"],
            ["Unbounded recursion", "Stack overflow", "Mandatory <code>@max_depth(K)</code> (<code>E_UNBOUNDED_RECURSION</code>)"],
            ["Silent L1 cache eviction", "20&times; latency cliff", "Compile-time <code>@cache</code> fit check (<code>E_CACHE_OVF</code>)"],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 6</div>
    <h1 class="chapter-title">Compile-Time @mem, @cache &amp; @call Overflow Verification</h1>
  </div>

  <p>
    Checking stack or cache overflows at runtime forces extra branch instructions into hot loops and gives AI agents zero feedback until execution fails. <strong>stackC moves every <code>@mem</code>, <code>@cache</code>, and <code>@call</code> overflow check to compile time</strong>, giving AI agents hard mathematical guardrails and zero runtime bounds-checking overhead.
  </p>

  {diagram_box(svg_compile_time_verifier(), "Figure 6.1", "Pass 3 solves static watermark equations across all regions, clear statements, and call paths before code generation.")}

  <h2>6.1 Watermark Solving &amp; Hard Guardrails</h2>
  <p>
    When an AI allocates too large a buffer (e.g., <code>l_big[512] @cache</code> inside a <code>1KB</code> <code>@cache</code> budget), Pass 3 immediately rejects it with <code>E_CACHE_OVF</code> and reports exact byte counts (<code>need: 4160, cap: 1024, fix: "tile_or_evict:3136B"</code>).
  </p>
  {equations}
  {verified_ex}
  {mig_table}
</section>
"""


def render_ch7() -> str:
    region_code = code_block(
        """@mem(4KB); @cache(2KB); @call(1KB);

fn main() -> f64 {
  l_input[64] = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0];

  // Region 1 uses ~1.1 KB inside @cache; automatically wiped on '}'!
  f_stage1_peak = region @cache(1536B) {
    l_tmp_a[128] @cache = [];
    f_tmp_max = 0.0;
    for i_i in 0..l_input.len() {
      f_tmp_v = l_input[i_i] * 1.25;
      l_tmp_a.push(f_tmp_v);
      if f_tmp_v > f_tmp_max { f_tmp_max = f_tmp_v; }
    }
    yield f_tmp_max;
  };

  // Region 2 reuses the exact same SP0 -> Peak(R1; R2) = max(R1, R2) <= 2KB!
  f_norm_sum = region @cache(1536B) @wipe {
    l_tmp_b[128] @cache = [];
    f_tmp_acc = 0.0;
    for i_j in 0..l_input.len() {
      f_tmp_n = l_input[i_j] / f_stage1_peak;
      l_tmp_b.push(f_tmp_n);
      f_tmp_acc += f_tmp_n * f_tmp_n;
    }
    yield f_tmp_acc;
  };
  return f_norm_sum;
}""",
        title="7.1 Sequential region {} Blocks Reusing One 2KB @cache Window",
    )

    escape_code = code_block(
        """// INVALID: Trying to yield a region-local list/matrix out of region {}
fn bad_escape() -> list {
  l_ret = region {
    l_tmp_local[16] = [1.0, 2.0];
    yield l_tmp_local; // COMPILE ERROR: E_REGION_ESCAPE
  };
  return l_ret;
}""",
        title="7.2 Compile-Time Escape Prevention (E_REGION_ESCAPE)",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 7</div>
    <h1 class="chapter-title">Lightweight region &#123;&#125; Blocks &amp; *_tmp* Auto-Wipe</h1>
  </div>

  <p>
    Even with <code>clear *_tmp*;</code>, an AI generating a long function can forget to free temporary arrays on an early branch. The lightweight <code>region &#123; ... &#125;</code> block solves this in two tokens: every variable created inside a <code>region</code> is <strong>automatically wiped from both <code>@mem</code> and <code>@cache</code> the moment the block exits</strong>—zero GC pauses, zero leaks, and fewer tokens.
  </p>

  {diagram_box(svg_region_lifecycle(), "Figure 7.1", "Entering a region saves SP0; exiting resets SP to SP0 automatically so sequential regions share the same stack footprint max(R1, R2).")}

  <h2>7.1 Region Variants &amp; Escape Rules</h2>
  <ul>
    <li><strong><code>region &#123; ... &#125;</code>:</strong> Scopes all <code>*_tmp*</code> allocations to the block; resets stack pointers on exit.</li>
    <li><strong><code>region @cache(SIZE) &#123; ... &#125;</code>:</strong> Enforces a dedicated lower <code>@cache</code> sub-budget for the phase.</li>
    <li><strong><code>region @wipe &#123; ... &#125;</code>:</strong> Explicitly zeros scratch bytes before resetting <code>SP0</code>.</li>
    <li><strong><code>yield expr;</code>:</strong> Returns a scalar or <code>vec4</code> out of the region; yielding a region-local <code>l_*</code> or <code>m_*</code> container triggers <code>E_REGION_ESCAPE</code>.</li>
  </ul>
  {region_code}
  {escape_code}
</section>
"""


def render_ch8() -> str:
    io_table = table(
        ["Contract", "Permission", "Disjointness Proof Rule", "Locks Needed"],
        [
            ["<code>in l_x</code>", "Read-only", "Multiple concurrent <code>functio</code> lanes may share <code>in</code> safely.", "<strong>0 locks</strong>"],
            ["<code>out l_y</code>", "Write-only", "Must be 100% disjoint from all sibling <code>in</code>/<code>out</code>/<code>inout</code> targets.", "<strong>0 locks</strong>"],
            ["<code>inout l_z</code>", "Read + Write", "Exclusive access to a single lane for the duration of the <code>par</code>/<code>spawn</code>.", "<strong>0 locks</strong>"],
            ["<code>move l_m</code>", "Ownership transfer", "Caller loses access after spawn (<code>E_USE_AFTER_MOVE</code> if touched later).", "<strong>0 locks</strong>"],
            ["<code>reduce(op) f_r</code>", "Associative fold (<code>+</code>,<code>*</code>,<code>min</code>,<code>max</code>)", "Each lane updates a private accumulator; joined deterministically in order.", "<strong>0 locks</strong>"],
        ],
    )

    par_code = code_block(
        """@mem(16KB); @cache(4KB); @call(2KB);

@budget(mem: 4KB, cache: 2KB, call: 256B)
functio scale_lane(in l_src, out l_dst, in f_gain, reduce(+) f_energy) -> void {
  region @cache(1KB) {
    pin l_src -> @cache[0];
    for i_i in 0..l_src.len() {
      f_tmp_v = pipe(l_src[i_i]) * f_gain;
      l_dst.push(f_tmp_v);
      f_energy += f_tmp_v * f_tmp_v;
    }
  }
}

fn main() -> f64 {
  l_left = [1.0, 2.0, 3.0, 4.0];
  l_right = [5.0, 6.0, 7.0, 8.0];
  l_out_a[16] = []; l_out_b[16] = []; l_out_c[16] = [];
  f_total = 0.0;

  // 1. Concurrent par block (0 locks proven statically)
  par {
    functio scale_lane(in l_left,  out l_out_a, in 2.0, reduce(+) f_total);
    functio scale_lane(in l_right, out l_out_b, in 2.0, reduce(+) f_total);
  }

  // 2. Explicit background thread handle via spawn / join
  l_extra = [9.0, 10.0];
  t1 = spawn scale_lane(in l_extra, out l_out_c, in 0.5, reduce(+) f_total);
  join t1;
  return f_total;
}""",
        title="8.1 Lock-Free functio Parallelism via par, spawn/join & reduce(+)",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 8</div>
    <h1 class="chapter-title">Lock-Free Parallel Computing with functio &amp; par</h1>
  </div>

  <p>
    Mutexes, condition variables, and subtle data races are among the hardest bugs for AI coding agents to avoid. <strong>stackC</strong> drops concurrency locks entirely by putting direct I/O contracts in every <code>functio</code> signature and proving a race-free <strong>Disjoint Access Graph</strong> in Pass 4.
  </p>

  {diagram_box(svg_functio_par_dataflow(), "Figure 8.1", "Each functio worker receives private @mem/@cache/@call frames; disjoint out contracts and associative reduce(op) lanes execute with zero locks.")}

  <h2>8.1 Direct I/O Rules &amp; Thread Syntax</h2>
  {io_table}
  <p>
    Three complementary parallel patterns keep syntax minimal for AI agents: <strong>(1)</strong> <code>par &#123; functio ...; functio ...; &#125;</code> for heterogeneous parallel tasks, <strong>(2)</strong> <code>t1 = spawn worker(...); ... join t1;</code> for explicit asynchronous thread handles, and <strong>(3)</strong> <code>par over l_src chunk N as l_slice -&gt; out l_dst &#123; ... &#125;</code> for automatic chunked data-parallelism. Any overlapping write or read-write alias fails compile time immediately with <code>E_RACE_CONFLICT</code>.
  </p>
  {par_code}
</section>
"""
