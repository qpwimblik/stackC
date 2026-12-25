"""Cover, Table of Contents, and Chapters 1-4 of the stackC AI Programming Manual."""
from __future__ import annotations

from .styles_and_svgs import (
    callout,
    code_block,
    diagram_box,
    svg_dual_stack_cache,
    svg_preset_clear_gc,
    table,
)


def render_cover_and_toc() -> str:
    pillars = [
        ("1. Preset Labels & AI Compact Syntax", "Prefixes (i_, f_, l_, p_, w_, v_, m_) + |>, ?:, =>, splats, & multi-init cut AI tokens ~40-55%.", ""),
        ("2. Controlled clear GC", "Reclaim vars, wildcards (i_tmp*), ranges, list slices, and entire named @stack arenas in O(1).", "teal"),
        ("3. Named Multiple @stack + @cache", "No heap: configure @mem, @cache, @call plus isolated @stack arenas (e.g. geom, frame, scratch).", "indigo"),
        ("4. Multi-File .sc/.rc & build-lib", "Link multiple .sc/.rc units directly into an .exe or bundle pruned export components into .sclib.", "amber"),
        ("5. Compile-Time Overflow Proofs", "Static @mem, @cache, @call, and @stack checks eliminate runtime bounds checks and catch leaks statically.", ""),
        ("6. Lightweight region {} Auto-Wipe", "Every *_tmp* scratch variable inside region {} is wiped on exit—zero GC pauses, zero leaks.", "teal"),
        ("7. Lock-Free functio & par", "Direct in/out/inout/move/reduce contracts prove disjointness at compile time with zero locks.", "indigo"),
        ("8. Self-Hosted Toolchain & 3D Engine", "3-stage SHA-256 bit-identical stackc.exe & stackide.exe + NURBS, T-spline, compress & WGSL.", "amber"),
    ]
    cards = "".join(
        f'<div class="pillar-card {cls}">'
        f'<div class="pillar-title">{t}</div>'
        f'<p class="pillar-desc">{d}</p>'
        f'</div>'
        for t, d, cls in pillars
    )

    cover = f"""
<section class="cover-page">
  <div>
    <div class="cover-header-band">
      <div class="cover-kicker">Language Specification, Compiler Architecture &amp; AI Handbook • Edition 4.0</div>
      <h1 class="cover-title"><span class="accent">stackC</span> Programming Language</h1>
      <p class="cover-subtitle">
        A deterministic, preset-typed, multi-stack &amp; cache-windowed language engineered for
        <strong>autonomous AI code generation</strong>, minimal token usage, modular <code>.rc</code> linking,
        procedural NURBS/T-spline compression, offline <code>.SAE/.SAI</code> delivery, <code>sc_top_runs</code>
        batch reasoning, and mathematically proven safety.
      </p>
      <div class="cover-meta-row">
        <span class="cover-pill">Preset Labels + |&gt; ?: =&gt;</span>
        <span class="cover-pill">Named @stack + reflect GC</span>
        <span class="cover-pill">Offline .SAE / .SAI + base_exs</span>
        <span class="cover-pill">sc_top_runs AI Batch</span>
        <span class="cover-pill">Zero-Tear 40/60 FPS 3D</span>
      </div>
    </div>

    <div class="pillar-grid">
      {cards}
    </div>
  </div>

  <div class="cover-footer">
    <div>
      <strong>Primary Audience:</strong> Autonomous AI Coding Agents, Compiler Loops &amp; Systems Engineers<br/>
      <strong>Self-Hosted Suite:</strong> <code>stackc.exe</code>, <code>stackide.exe</code>, <code>sae_runner.exe</code>, <code>sae_runner_front_end.exe</code>, <code>sae_installer.exe</code> &amp; <code>sc_top_runs.exe</code>
    </div>
    <div style="text-align:right;">
      <strong>Document ID:</strong> STACKC-AI-MANUAL-4.0<br/>
      <strong>Verification:</strong> Multi-Stack Proofs + 3-Stage Fixed Point
    </div>
  </div>
</section>
"""

    toc_entries = [
        ("Chapter 1", "Design Philosophy & AI-Optimal Language Economics", "Why C/C++/Rust waste LLM tokens, the 4-language synthesis, and token benchmarks."),
        ("Chapter 2", "Preset Variable Labels, Extendable Lists & Controlled clear GC", "Prefix typing (i_..g_), stack lists, comma multi-init, and all clear forms."),
        ("Chapter 3", "Dual-Stack Architecture (@mem + Lower @cache Window & @call)", "Sizing @mem/@cache/@call, pin/prefetch/pipe/flush/evict, and stack isolation."),
        ("Chapter 4", "Core Syntax, Control Flow & Formal LL(2) EBNF Grammar", "C#-clean brace syntax, bounded loops, |>, ?:, =>, and complete v3.0 EBNF."),
        ("Chapter 5", "Selective Includes (.sclib) & @components Function Picking", "Top vs. bottom-of-file @components manifests, transitive closure, and I-Cache pruning."),
        ("Chapter 6", "Compile-Time @mem, @cache & @call Overflow Verification", "Static watermark equations, @budget/@max_depth, and zero runtime bounds overhead."),
        ("Chapter 7", "Lightweight region {} Blocks & Automatic *_tmp* Auto-Wipe", "Bump-pointer scratch scopes, sequential reuse max(R1,R2), @wipe, and E_REGION_ESCAPE."),
        ("Chapter 8", "Lock-Free Parallel Computing with functio, par & spawn/join", "Direct in/out/inout/move/reduce contracts and compile-time Disjoint Access Graph proofs."),
        ("Chapter 9", "Compact JSONL & Single-Line Telemetry for AI Repair Loops", "--diag=jsonl / --diag=line schemas, @stack diagnostics, and closed-loop tuning."),
        ("Chapter 10", "Optimizing Compiler, Self-Hosted Win32 IDE & Model Pairing", "Stage 0 Rust + self-hosted stackc_self.sc & stackide_self.sc + Frontier/Loop AI pairing."),
        ("Chapter 11", "Complete Runnable Programs & Core Standard Library Reference", "Verified DSP/SIMD benchmark and core scalar/SIMD/list/DSP/IO modules."),
        ("Chapter 12", "AI Coding Playbook, Anti-Patterns & Quick-Reference Cheat Sheet", "Step-by-step AI workflow, anti-patterns, v3.0 CLI (build-lib), and syntax card."),
        ("Chapter 13", "Strong Math, Linear Algebra, Quaternions & Pure-stackC 2D/3D Graphics", "vec2/vec3/vec4/quat/rgba/img, extended swizzles, bit/quant intrinsics & gfx stdlibs."),
        ("Chapter 14", "CPU SIMD/FMA & GPU Compute (@gpu, @shared, dispatch, WGSL)", "Branchless warp_eff=1.0, strength reduction, FMA fusion, WGSL emitter & live IDE Framebuffer."),
        ("Chapter 15", "Token-Compact AI Syntax & Optimizer Strength Reduction (v3.0)", "|> pipelines, ?: ternary, => bodies, multi-init, 1-arg splats & algebraic rewrites."),
        ("Chapter 16", "Named Multiple @stack Arenas, Multi-File .rc Linking & build-lib", "@stack declarations, clear @stack(name), E_STACK_OVF, merging .sc/.rc & .sclib output."),
        ("Chapter 17", "Procedural Compression, Zero-Tear 3D, Hoverkart & Whisker Isle", "Q10/fBm codecs, std/nurbs/tspline/engine3d, DwmFlush+Vsync, 600p/40fps & 720p/60fps."),
        ("Chapter 18", "Self-Hosted Fixed Point, .SAE/.SAI Ecosystem & sc_top_runs", "Stage 2 == Stage 3 SHA-256, sae_runner/front_end/base_exs, strict JSON/ZIP & sc_top_runs."),
    ]
    toc_rows = "".join(
        f'<li class="toc-item">'
        f'<span class="toc-ch">{ch}</span>'
        f'<span class="toc-name">{name}<span class="toc-sub">{sub}</span></span>'
        f'</li>'
        for ch, name, sub in toc_entries
    )

    toc = f"""
<section class="toc-page">
  <h1 class="toc-title">Table of Contents</h1>
  <p>This manual is both the formal specification of <strong>stackC v3.0</strong> and an operational coding handbook for AI agents using the self-hosted native executables <code>stackc.exe</code> and <code>stackide.exe</code>.</p>
  <ul class="toc-list">
    {toc_rows}
  </ul>
  {callout("important", "Golden Rules for AI Agents Writing stackC", "1) Configure <code>@mem(...)</code>, <code>@cache(...)</code>, and <code>@call(...)</code> at file top. 2) Name every variable with a valid preset prefix (<code>i_</code>, <code>u_</code>, <code>f_</code>, <code>b_</code>, <code>s_</code>, <code>l_</code>, <code>v_</code>, <code>m_</code>). 3) Wrap temporary buffers in <code>region &#123; ... &#125;</code> or reclaim them via <code>clear</code>. 4) Pin hot buffers to <code>@cache</code> before calling <code>pipe(...)</code>. 5) Place <code>@components</code> at the bottom of single-pass files and verify with <code>stackc.exe check file.sc --diag=jsonl</code>.")}
</section>
"""
    return cover + toc


def render_ch1() -> str:
    comp_table = table(
        ["Dimension", "C++23", "Rust", "C#", "stackC (v3.0)"],
        [
            ["Variable type &amp; multi-init", "Verbose types + templates", "<code>let mut x: Vec&lt;f64&gt;</code>", "<code>List&lt;double&gt; x = new();</code>", "<strong>Preset prefix + comma multi-init</strong>"],
            ["Expressive terse chaining", "Nested calls / lambdas", "Verbose trait chains", "LINQ allocations", "<strong><code>|&gt;</code> pipe, <code>?:</code> mux, <code>=&gt;</code> arrow fns</strong>"],
            ["Memory &amp; scratch cleanup", "Manual <code>delete</code> / RAII", "<code>Drop</code> lifetimes", "Non-deterministic GC heap", "<strong>Named <code>@stack</code> + <code>clear</code> + <code>region &#123;&#125;</code></strong>"],
            ["L1 Cache Window control", "Manual intrinsics / UB", "Unsafe / opaque", "None (GC heap)", "<strong>Explicit <code>@cache</code> + <code>pin</code>/<code>pipe</code></strong>"],
            ["Modular linking &amp; libs", "Full header AST", "Full crate compile", "Full assembly ref", "<strong>Multi-<code>.rc</code> merge + <code>build-lib</code> picker</strong>"],
            ["Parallel race freedom", "Mutexes / UB", "<code>Arc&lt;Mutex&gt;</code>", "Locks / runtime races", "<strong>Lock-free <code>functio</code> I/O DAG</strong>"],
            ["Compiler feedback cost", "300–1,500 prose tokens", "250–900 prose tokens", "150–500 prose tokens", "<strong>~25–35 tokens JSONL/line</strong>"],
        ],
    )

    intro_code = code_block(
        """@mem(16KB); @cache(4KB); @call(1KB);
include "std/dsp" as dsp;

@budget(mem: 4KB, cache: 2KB, call: 256B)
functio lane_energy(in l_sig, out l_filt, reduce(+) f_tot) -> void {
  region @cache(1KB) {
    pin l_sig -> @cache[0];
    l_tmp_taps[8] @cache = [0.4, 0.3, 0.2, 0.1];
    dsp.fir4(in l_sig, in l_tmp_taps, out l_filt);
    pin l_filt -> @cache[1];
    for i_i in 0..4 {
      f_tmp_v = pipe(l_filt[i_i]);
      f_tot += f_tmp_v * f_tmp_v;
    }
  } // l_tmp_taps and f_tmp_v wiped automatically on '}'
}

@components { dsp: +[fir4], -[rms, normalize, ema_filter, peak_detect]; }""",
        title="1.1 Complete Lock-Free Cache-Windowed Kernel (~125 Tokens)",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 1</div>
    <h1 class="chapter-title">Design Philosophy &amp; AI-Optimal Language Economics</h1>
  </div>

  <p>
    Conventional systems languages were optimized for human keyboard habits and general-purpose OS heaps—not for AI models generating deterministic, hardware-efficient code inside finite context windows. In C++, Rust, or C#, an AI burns hundreds of tokens repeating type annotations, lifetime bounds, mutex guards, header boilerplate, and manual cleanup—and then burns thousands more tokens parsing multi-page prose error logs.
  </p>
  <p>
    <strong>stackC</strong> eliminates that waste by fusing C#-clean readability with a deterministic hardware model built from the ground up for AI generation:
  </p>

  <h2>1.1 The Four-Language Synthesis</h2>
  <ul>
    <li><strong>From C#:</strong> Crisp brace structure, clean expressions, dot-methods on lists/matrices (<code>l_a.push(...)</code>, <code>l_a.len()</code>), and minimal punctuation noise.</li>
    <li><strong>From Rust:</strong> Aliasing safety without lifetime sigils—replaced by direct <code>in</code>, <code>out</code>, <code>inout</code>, <code>move</code>, and <code>reduce(op)</code> contracts on parallel <code>functio</code> declarations.</li>
    <li><strong>From Zig / Embedded C:</strong> Zero hidden heap allocations, explicit byte budgets (<code>@mem</code>, <code>@cache</code>, <code>@call</code>), and compile-time size verification.</li>
    <li><strong>From Halide / DSP Kernels:</strong> Explicit separation of compute and data placement via the lower <code>@cache</code> window (<code>pin</code>, <code>prefetch</code>, <code>pipe</code>, <code>flush</code>, <code>evict</code>).</li>
  </ul>

  <h2>1.2 Why stackC Maximizes Technical Output per AI Token</h2>
  <ol>
    <li><strong>Preset Variable Labels:</strong> Naming a variable <code>i_count</code>, <code>f_gain</code>, or <code>l_buf1[128]</code> encodes its static type and byte size directly in its identifier—eliminating redundant type-keyword boilerplate.</li>
    <li><strong>Zero-Backtracking Bottom <code>@components</code>:</strong> Because LLMs emit code left-to-right, placing <code>@components &#123; ... &#125;</code> at the bottom of the file lets the AI write the code first and emit the exact picked library subset afterward in one pass.</li>
    <li><strong>Machine-Compact Telemetry:</strong> <code>stackc check --diag=jsonl</code> reports exact byte deficits and <code>fix</code> keys in ~30 tokens so an AI repairs and optimizes in a tight loop.</li>
  </ol>

  {comp_table}
  {intro_code}
</section>
"""


def render_ch2() -> str:
    preset_table = table(
        ["Prefix", "Static Type", "Default @mem Size", "Customizable Sizing", "Example"],
        [
            ["<code>i_</code>", "<code>i64</code> (signed 64-bit int)", "8 B", "Fixed 8 B", "<code>i_count = 16;</code>"],
            ["<code>u_</code>", "<code>u64</code> (unsigned 64-bit int)", "8 B", "Fixed 8 B", "<code>u_mask = 0xFF;</code>"],
            ["<code>f_</code>", "<code>f64</code> (IEEE-754 float)", "8 B", "Fixed 8 B", "<code>f_gain = 1.25;</code>"],
            ["<code>b_</code>", "<code>bool</code> (boolean flag)", "8 B (aligned)", "Fixed 8 B", "<code>b_ready = true;</code>"],
            ["<code>s_</code>", "<code>str</code> (bounded string)", "64 B", "<code>s_msg[128] = \"hi\";</code>", "<code>s_tag = \"dsp\";</code>"],
            ["<code>l_</code>", "<code>list</code> (extendable stack list)", "528 B (16 + 64&times;8B)", "<code>l_buf[cap] = [...];</code>", "<code>l_scores[32] = [1, 2];</code>"],
            ["<code>p_</code>", "<code>vec2</code> (2&times;<code>f64</code> point/UV)", "16 B", "Fixed 16 B", "<code>p_uv = vec2(0.5, 0.5);</code>"],
            ["<code>w_</code>", "<code>vec3</code> (3D vector/RGB)", "32 B", "Fixed 32 B", "<code>w_n = normalize(w_p);</code>"],
            ["<code>v_</code>", "<code>vec4</code> (4&times;<code>f64</code> SIMD)", "32 B", "Fixed 32 B", "<code>v_w = vec(1,2,3,4);</code>"],
            ["<code>q_</code>", "<code>quat</code> (unit quaternion)", "32 B", "Fixed 32 B", "<code>q_r = quat_axis_angle(...);</code>"],
            ["<code>c_</code>", "<code>rgba</code> (linear RGBA color)", "32 B", "Fixed 32 B", "<code>c_px = rgba(1,0,0,1);</code>"],
            ["<code>m_</code>", "<code>mat</code> (2D row-major matrix)", "528 B (16 + 8&times;8&times;8B)", "<code>m_tile[r,c] = mat(r,c,0);</code>", "<code>m_mvp[4,4] = mat4_identity();</code>"],
            ["<code>g_</code>", "<code>img</code> (2D RGBA framebuffer)", "16 + W&times;H&times;4 B", "<code>g_fb = img(160, 120);</code>", "<code>g_fb.save_bmp(\"out.bmp\");</code>"],
        ],
    )

    clear_table = table(
        ["Clear Form", "Syntax", "Compile-Time &amp; Runtime Effect"],
        [
            ["Single / Multi-var", "<code>clear i_tmp1 f_tmp2 l_buf1;</code>", "Frees every listed variable from <code>@mem</code> and <code>@cache</code> immediately."],
            ["Wildcard prefix/suffix", "<code>clear i_tmp*;</code> or <code>clear *_tmp*;</code>", "Frees all non-parameter live variables matching the glob pattern."],
            ["Numbered range", "<code>clear i_buf[1..4];</code>", "Frees <code>i_buf1</code>, <code>i_buf2</code>, <code>i_buf3</code>, <code>i_buf4</code> in one statement."],
            ["Partial list slice", "<code>clear l_data[0..16];</code>", "Removes elements <code>[0..16)</code> and compacts the stack list in place."],
            ["List tail / head / keep", "<code>clear l_data.tail(8);</code> / <code>.head(4)</code> / <code>.keep(10)</code>", "Drops last <code>k</code>, drops first <code>k</code>, or keeps only first <code>k</code> elements."],
        ],
    )

    demo_code = code_block(
        """@mem(1KB); @cache(512B); @call(512B);

fn main() -> void {
  // l_a[64] occupies 528B on @mem. Clearing it frees all 528B for l_b[64]!
  l_a[64] = [10, 20, 30, 40, 50, 60];
  clear l_a;

  l_b[64] = [10, 20, 30, 40, 50, 60];
  clear l_b[1..3];      // compacts in place -> [10, 40, 50, 60]
  clear l_b.tail(1);    // drops last 1      -> [10, 40, 50]
  clear l_b.head(1);    // drops first 1     -> [40, 50]
  l_b.push(99);         // extendable push   -> [40, 50, 99]
  clear l_b.keep(2);    // retains first 2   -> [40, 50]

  i_tmp1 = 1; i_tmp2 = 2; i_buf1 = 7; i_buf2 = 8;
  clear i_tmp* i_buf[1..2]; // wildcard + numbered range in 1 line!
  print(l_b, "len:", l_b.len());
}""",
        title="2.1 Preset Labels, Stack Extendable Lists & Controlled clear GC (Fits in 1KB @mem!)",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 2</div>
    <h1 class="chapter-title">Preset Variable Labels, Extendable Lists &amp; Controlled clear GC</h1>
  </div>

  <p>
    Every variable in <strong>stackC</strong> carries a mandatory two-character <strong>preset label prefix</strong>. Rather than emitting separate type keywords on every declaration, the prefix immediately informs both the AI and the compiler of the variable's static type and exact byte size on the <code>@mem</code> stack. Declaring an unlabeled variable fails Pass 2 with <code>E_BAD_PREFIX</code>.
  </p>

  {diagram_box(svg_preset_clear_gc(), "Figure 2.1", "Preset prefixes encode static types in zero extra tokens, while deterministic clear statements reclaim variables, wildcard groups, ranges, and partial list slices directly on the @mem stack.")}

  <h2>2.1 Preset Variable Label Table</h2>
  {preset_table}

  <h2>2.2 Stack-Resident Extendable Lists (<code>l_*</code>)</h2>
  <p>
    Unlike C arrays (fixed length) or C# <code>List&lt;T&gt;</code> (GC heap), a <code>l_*</code> variable is a <strong>capacity-bounded extendable stack list</strong>. You initialize it with <code>l_data[128] = [1, 2, 3];</code> (or default capacity 64), append items with <code>l_data.push(val)</code> or <code>l_data.extend(l_other)</code>, pop with <code>l_data.pop()</code>, and query <code>l_data.len()</code> and <code>l_data.cap()</code>.
  </p>

  <h2>2.3 Controlled Garbage Collection via <code>clear</code></h2>
  <p>
    In <code>stackC</code>, garbage collection is <strong>explicit, deterministic, and zero-pause</strong>. Using <code>clear</code> reclaims both <code>@mem</code> and <code>@cache</code> footprints at compile time and runtime, allowing subsequent variables in the same function to reuse the freed stack budget immediately:
  </p>
  {clear_table}
  {demo_code}
  {callout("tip", "Scratch Naming Convention (*_tmp*)", "Variables containing <code>_tmp</code> (e.g., <code>i_tmp1</code>, <code>f_tmp_sum</code>, <code>l_tmp_tile</code>) are recognized by the compiler as scratch temporaries. Either wrap them in a <code>region &#123;&#125;</code> block (Chapter 7) or wipe them with <code>clear *_tmp*;</code>; otherwise Pass 3 emits <code>W_TMP_OUTSIDE_REGION</code>.")}
</section>
"""


def render_ch3() -> str:
    mem_code = code_block(
        """@mem(32KB);
@cache(4KB);
@call(1KB);

fn main() -> f64 {
  l_signal[256] = [];
  for i_i in 0..256 { l_signal.push(i_i * 0.25); }

  // Pin kernel coefficients permanently into lower @cache slot 0
  l_kernel[16] @cache = [0.25, 0.5, 0.25, 0.125];
  f_energy = 0.0;

  // Stream 256 elements in 64-element windows through @cache slot 1
  for i_base in 0..256 step 64 {
    prefetch l_signal[i_base..i_base + 64] -> @cache[1];
    pin l_signal[i_base..i_base + 64] -> @cache[1];
    for i_k in 0..64 {
      // pipe() streams directly from pinned @cache window to ALU
      f_energy += pipe(l_signal[i_base + i_k]) * pipe(l_kernel[i_k % 4]);
    }
    flush l_signal[i_base..i_base + 64];
    evict l_signal;
  }
  evict l_kernel;
  return f_energy;
}""",
        title="3.1 Explicit Lower @cache Window Integration (pin, prefetch, pipe, flush, evict)",
    )

    res_table = table(
        ["Primitive", "Syntax", "Hardware / Compiler Semantics", "When AI Should Use It"],
        [
            ["<code>@cache</code> attr", "<code>l_k[16] @cache = [...];</code>", "Allocates variable directly in 64B-aligned lower <code>@cache</code> window.", "Small hot LUTs, filter taps, accumulators."],
            ["<code>pin</code>", "<code>pin l_x[a..b] -> @cache[slot];</code>", "Logs slice into lower <code>@cache</code> window at compile &amp; runtime.", "Inner-loop tiles before entering hot loops."],
            ["<code>prefetch</code>", "<code>prefetch l_x[next] -> @cache[1];</code>", "Non-blocking cache-line stage overlapping active compute.", "Streaming large buffers across tile steps."],
            ["<code>pipe(...)</code>", "<code>pipe(l_x[i])</code> / <code>@pipe(...)</code>", "Streams directly from <code>@cache</code> window down to compute pipe.", "All inner-loop reads; warns <code>W_PIPE_MISS</code> if unpinned."],
            ["<code>flush</code>", "<code>flush l_x[a..b];</code>", "Commits dirty <code>@cache</code> tile back to primary <code>@mem</code>.", "At end of tile writeback before <code>evict</code>."],
            ["<code>evict</code> / <code>unpin</code>", "<code>evict l_x;</code>", "Frees lower <code>@cache</code> window slot immediately.", "Before pinning next phase's working tile."],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 3</div>
    <h1 class="chapter-title">Dual-Stack Architecture &amp; The Lower Cache Window</h1>
  </div>

  <p>
    <strong>stackC</strong> has <strong>no heap</strong>. Instead, memory is partitioned across two strictly separated, statically sized stacks configured at the top of the program (<code>@mem(SIZE); @cache(SIZE); @call(SIZE);</code>) relative to available system memory:
  </p>

  {diagram_box(svg_dual_stack_cache(), "Figure 3.1", "Stack 1 (@mem) holds program data and its lower 64B-aligned @cache window feeding the processor pipe; Stack 2 (@call) isolates function call frames relative to available memory and pruned @components I-Cache.")}

  <h2>3.1 Stack 1: Unified <code>@mem</code> Stack &amp; Lower <code>@cache</code> Window</h2>
  <p>
    You may allocate <code>@mem</code> any size up to available system memory (e.g., <code>@mem(64KB)</code>, <code>@mem(16MB)</code>). The lower section of <code>@mem</code> is the <strong><code>@cache</code> window</strong>: a 64-byte-aligned staging area sized to match L1D/SRAM capacity. Your code decides <em>what</em> enters the cache window and <em>when</em> it streams down through <code>pipe(...)</code> to the processor compute pipe.
  </p>
  {res_table}

  <h2>3.2 Stack 2: The Secondary Call Stack (<code>@call</code>)</h2>
  <p>
    Loading a function pushes its control frame onto <strong>Stack 2 (<code>@call</code>)</strong>, completely isolated from <code>@mem</code> data buffers. Because <code>@call</code> frames do not mix with arrays or lists, buffer overruns cannot corrupt return addresses, and Pass 3 computes exact call-chain watermarks relative to available memory and pruned <code>@components</code> code footprints.
  </p>
  {mem_code}
</section>
"""


def render_ch4() -> str:
    ebnf = code_block(
        """program      := { top_dir | include_stmt | mod_stmt | fn_decl | comp_manifest | stmt } ;
top_dir      := ( "@mem" | "@cache" | "@call" ) "(" SIZE ")" [ ";" ]
              | "@stack" IDENT "(" SIZE [ "," [ "cache" ":" ] SIZE ] ")" [ ";" ] ;
include_stmt := "include" STRING [ "as" IDENT ] ";" ;
mod_stmt     := "module" STRING ";" ;
comp_manifest:= "@components" "{" { IDENT ":" [ "+" "[" ids "]" ] [ "," ]
                [ "-" "[" ids "]" ] [ ";" ] } "}" ;
fn_decl      := [ "export" ] { attr } ( "fn" | "functio" ) IDENT "(" [ param_list ] ")"
                [ "->" type ] ( "=>" expr ";" | block ) ;
param        := [ "in"|"out"|"inout"|"move"|"reduce" "(" op ")" ] IDENT [ "[" INT "]" ] ;
attr         := "@budget" "(" kvs ")" | "@max_depth" "(" INT ")"
              | "@gpu" "(" INT "," INT ")" | "@shared" "(" SIZE ")" ;
stmt         := multi_assign | idx_assign | clear_stmt | cache_stmt | region_stmt
              | par_stmt | spawn_stmt | join_stmt | if_stmt | for_stmt | while_stmt
              | "return" [ expr ] ";" | "yield" expr ";" ;
multi_assign := [ "let" ] IDENT { "," IDENT } [ "@stack" "(" IDENT ")" ]
                assign_op expr { "," expr } ";" ;
clear_tgt    := "@stack" "(" IDENT ")" | pattern | IDENT "." fn "(" expr ")"
              | IDENT "[" expr ".." expr "]" ;
expr         := expr "?" expr ":" expr | expr "|>" call_target | bin_expr | primary ;""",
        title="4.1 Formal LL(2) Core Grammar of stackC (v3.0)",
        lang="ebnf",
    )

    ctrl_code = code_block(
        """@mem(8KB); @cache(2KB); @call(1KB);

fn step_sim(in f_dt, inout l_pos, in i_iters) -> f64 {
  f_sum = 0.0;
  for i_i in 0..l_pos.len() step 1 {
    l_pos[i_i] = l_pos[i_i] + f_dt * (i_i + 1);
    f_sum += l_pos[i_i];
  }
  i_k = 0;
  while @bound(32) (i_k < i_iters && f_sum > 0.0) {
    f_sum *= 0.99;
    i_k += 1;
  }
  return f_sum;
}""",
        title="4.2 C#-Clean Expressions, Bounded Loops & Preset Parameters",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 4</div>
    <h1 class="chapter-title">Core Syntax, Control Flow &amp; Formal Grammar</h1>
  </div>

  <p>
    <strong>stackC</strong> adopts a strict, unambiguous LL(2) grammar inspired by C# brace syntax. Every loop either iterates over a bounded range (<code>for i_i in 0..N step K</code>) or carries an explicit <code>@bound(MAX_ITERS)</code> annotation on <code>while</code> so the static analyzer never faces undecidable halting paths.
  </p>

  <h2>4.1 Statements, Operators &amp; Builtins</h2>
  <ul>
    <li><strong>Operators:</strong> Arithmetic (<code>+</code>, <code>-</code>, <code>*</code>, <code>/</code>, <code>%</code>), compound assignment (<code>+=</code>, <code>-=</code>, <code>*=</code>, <code>/=</code>), comparisons (<code>==</code>, <code>!=</code>, <code>&lt;</code>, <code>&lt;=</code>, <code>&gt;</code>, <code>&gt;=</code>), and logical (<code>&amp;&amp;</code>, <code>||</code>, <code>!</code>).</li>
    <li><strong>Vector &amp; Matrix Literals:</strong> <code>vec(a, b, c, d)</code> constructs a 4-lane <code>vec4</code>; <code>mat(rows, cols, fill)</code> initializes a row-major <code>m_*</code> tile indexed via <code>m_tile[r, c]</code>.</li>
    <li><strong>Core Builtins:</strong> <code>print(...)</code>, <code>len(x)</code>, <code>min(...)</code>, <code>max(...)</code>, <code>abs(x)</code>, <code>int(x)</code>, <code>float(x)</code>, <code>str(x)</code>, and <code>clock_ms()</code>.</li>
  </ul>
  {ctrl_code}
  {ebnf}
</section>
"""
