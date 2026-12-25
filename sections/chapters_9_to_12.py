"""Chapters 9-12 of the stackC AI Programming Manual."""
from __future__ import annotations

from .styles_and_svgs import (
    callout,
    code_block,
    diagram_box,
    svg_ai_telemetry_loop,
    svg_compiler_ide_arch,
    table,
)


def render_ch9() -> str:
    diag_ex = code_block(
        """// Compile with: stackc.exe check examples/06_compile_time_errors_demo.sc --diag=jsonl
{"lvl":"err","code":"E_COMP_BANNED","ln":26,"sym":"math.sin","fix":"pick_component:+[sin]"}
{"lvl":"err","code":"E_REGION_ESCAPE","ln":17,"sym":"l_tmp_local","fix":"yield_scalar_or_write_to_outer_out_param"}
{"lvl":"err","code":"E_RACE_CONFLICT","ln":29,"sym":"l_shared","fix":"disjoint_out_vars_or_reduce(+):l_shared"}
{"lvl":"err","code":"E_CACHE_OVF","ln":1,"sym":"@cache","need":4160,"cap":1024,"fix":"tile_or_evict:3136B"}
{"ok":false,"mem":[4744,16384],"cache":[4160,1024],"call":[144,1024],"icache_b":240,"pruned_fns":9,"par_lanes":2,"locks":0,"pipe_util":1.0,"bottleneck":"cache_pressure"}

// Ultra-compact single-line summary: stackc.exe check examples/07_tiled_dsp_benchmark.sc --diag=line
OK mem=1576/32768 cache=704/4096 call=280/2048 icache=768B pruned=11 par=2 locks=0 pipe=1.00 bn=none""",
        title="9.1 Real Output from stackc.exe --diag=jsonl and --diag=line",
        lang="jsonl",
    )

    codes_table = table(
        ["Code", "Level", "Meaning", "Actionable AI Fix"],
        [
            ["<code>E_BAD_PREFIX</code>", "err", "Variable lacks preset prefix (<code>i_..g_</code>).", "Rename variable with matching preset prefix."],
            ["<code>E_MEM_OVF</code>", "err", "Static <code>@mem</code> peak exceeds <code>@mem(...)</code> or <code>@budget</code>.", "Use <code>clear</code>, wrap in <code>region &#123;&#125;</code>, or raise <code>@mem</code>."],
            ["<code>E_STACK_OVF</code> / <code>UNKNOWN</code>", "err", "Named <code>@stack(name)</code> overflows or is undeclared.", "Declare <code>@stack name(SIZE);</code> or call <code>clear @stack(name);</code>."],
            ["<code>E_STACK_CACHE_OVF</code>", "err", "Named stack's <code>@cache</code> sub-window overflows.", "Raise cache cap in <code>@stack name(M, cache: C);</code> or evict."],
            ["<code>E_CACHE_OVF</code>", "err", "Lower <code>@cache</code> peak exceeds <code>@cache(...)</code> or <code>region @cache</code>.", "Tile smaller, <code>evict</code> earlier, or use <code>region</code>."],
            ["<code>E_CALL_OVF</code>", "err", "Call-graph <code>@call</code> watermark exceeds budget.", "Prune unused fns via <code>@components</code> or lower <code>@max_depth</code>."],
            ["<code>E_UNBOUNDED_RECURSION</code>", "err", "Recursive cycle has no <code>@max_depth(K)</code>.", "Add <code>@max_depth(K)</code> above recursive <code>fn</code>."],
            ["<code>E_UNBOUNDED_WHILE</code>", "err", "<code>while</code> loop lacks <code>@bound(N)</code>.", "Add <code>@bound(N)</code> after <code>while</code>."],
            ["<code>E_REGION_ESCAPE</code>", "err", "Region-local <code>l_*</code> or <code>m_*</code> yielded out of <code>region</code>.", "Yield a scalar/<code>vec4</code> or write to outer <code>out</code> param."],
            ["<code>E_RACE_CONFLICT</code>", "err", "Two <code>par</code>/<code>spawn</code> lanes share write or read-write target.", "Split into disjoint <code>out</code> buffers or use <code>reduce(op)</code>."],
            ["<code>E_USE_AFTER_MOVE</code>", "err", "Variable accessed after being passed as <code>move</code>.", "Pass as <code>in</code> or stop referencing after spawn."],
            ["<code>E_COMP_UNPICKED</code> / <code>BANNED</code>", "err", "Module call missing from <code>+[...]</code> or listed in <code>-[...]</code>.", "Update bottom/top <code>@components</code> manifest."],
            ["<code>W_PIPE_MISS</code>", "warn", "<code>pipe(var)</code> reads unpinned <code>@mem</code> variable.", "Add <code>pin var -&gt; @cache[slot];</code> before loop."],
            ["<code>W_TMP_OUTSIDE_REGION</code>", "warn", "<code>*_tmp*</code> variable created outside <code>region</code> and not cleared.", "Move inside <code>region &#123;&#125;</code> or add <code>clear *_tmp*;</code>."],
        ],
        allow_break=True,
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 9</div>
    <h1 class="chapter-title">Compact Telemetry (--diag=jsonl / --diag=line) &amp; Self-Optimization</h1>
  </div>

  <p>
    Human-formatted error prose wastes hundreds of context-window tokens per compile iteration. <strong>stackC</strong> defaults to machine-compact JSONL (<code>--diag=jsonl</code>) and single-line (<code>--diag=line</code>) telemetry reporting exact byte deficits, line numbers, merged file counts (<code>files</code>), named stack counts (<code>stacks</code>), lock counts, pipe utilization, optimizer counters, and bottleneck tags.
  </p>

  {diagram_box(svg_ai_telemetry_loop(), "Figure 9.1", "Closed-loop AI optimization using stackc --diag=jsonl: exact bottleneck telemetry drives minimal-token repairs until ok=true and pipe_util=1.0.")}

  <h2>9.1 Real Telemetry Schemas</h2>
  {diag_ex}

  <h2>9.2 Complete Compiler Diagnostic Code Table</h2>
  {codes_table}
</section>
"""


def render_ch10() -> str:
    arch_table = table(
        ["Layer", "Implemented Architecture &amp; Model Choice", "Why It Is Optimal for stackC"],
        [
            ["<strong>Self-Hosted Compiler</strong>", "<strong>Stage 0 Rust + Self-Hosted <code>stackc.exe</code></strong> (<code>selfhost/stackc_self.sc</code>)", "Pure-Rust Stage 0 bootstraps the self-hosted compiler through Stage 1 &rarr; Stage 2 &rarr; Stage 3 SHA-256 bit-identity with zero external crates."],
            ["<strong>Target Backends</strong>", "<strong>SC-IR, C11, WGSL, .sclib &amp; Native Rust &rarr; <code>.exe</code></strong>", "Emits SC-IR, C11, WebGPU <code>@compute</code> shaders (<code>emit-wgsl</code>), reusable libraries (<code>build-lib</code>), or optimized native executables (<code>rustc -O lto=thin</code>)."],
            ["<strong>Multi-File &amp; Parallel VM</strong>", "<strong>Merged <code>.sc</code>/<code>.rc</code> Units + Multithreaded VM</strong>", "Links multiple <code>.sc</code>/<code>.rc</code> units in one pass and executes <code>par</code>/<code>dispatch</code> on OS threads via <code>std::thread::scope</code>."],
            ["<strong>Self-Hosted IDE</strong>", "<strong>Win32 GDI + RichEdit (<code>selfhost/stackide_self.sc</code>)</strong>", "Compiled by <code>stackc.exe</code> itself; provides live <code>@mem</code>/<code>@cache</code>/<code>@call</code> bars, <code>@components</code> picker, DAG view, and Framebuffer preview."],
            ["<strong>AI Model Pairing</strong>", "<strong>High-Reasoning Frontier Model + Fast JSONL Loop Model</strong>", "Frontier model architects <code>@stack</code>/<code>@cache</code> tiles &amp; math; fast loop model resolves <code>stackc.exe check --diag=jsonl</code> in milliseconds."],
        ],
    )

    passes_table = table(
        ["Pass", "Rust Module (<code>src/</code>)", "Responsibility"],
        [
            ["Pass 1", "<code>src/components.rs</code>", "Loads <code>.sclib</code> modules, resolves top/bottom <code>@components</code> manifests, computes transitive closure, prunes dead functions."],
            ["Pass 2", "<code>src/verifier.rs</code>", "Enforces preset variable label prefixes (<code>i_..m_</code>), extendable list capacities, and expression types."],
            ["Pass 3", "<code>src/verifier.rs</code>", "Simulates live <code>@mem</code> &amp; <code>@cache</code> watermarks across <code>clear</code>, <code>region</code>, <code>pin</code>/<code>evict</code>, and solves call-graph <code>@call</code> bounds."],
            ["Pass 4", "<code>src/verifier.rs</code>", "Builds Disjoint Access Graph over <code>par</code>/<code>spawn</code>/<code>join</code>, proving zero locks or flagging <code>E_RACE_CONFLICT</code>."],
            ["Pass 5", "<code>src/codegen.rs</code>", "Lowers verified AST to <code>SC-IR</code> (Cache-Pipe SSA IR) with explicit <code>CACHE_PIN</code>, <code>PIPE_STREAM</code>, <code>REGION_WIPE_EXIT</code>."],
            ["Pass 6", "<code>src/codegen.rs</code> &amp; <code>src/vm.rs</code>", "Emits standalone <code>C11</code> or native Rust (<code>stackc.exe build</code> &rarr; <code>.exe</code>), or executes directly on the Rust Dual-Stack VM."],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 10</div>
    <h1 class="chapter-title">Rust Compiler, Native Win32 IDE &amp; Model Architecture</h1>
  </div>

  <p>
    Both the <strong>stackC</strong> compiler suite (<code>stackc.exe</code>) and desktop IDE (<code>stackide.exe</code>) are implemented in pure Rust with zero external crate dependencies. Every layer—from LL(2) parsing and static watermark proofs to native Win32 GDI rendering and <code>.sc &rarr; .exe</code> binary compilation—runs natively on Windows.
  </p>

  {diagram_box(svg_compiler_ide_arch(), "Figure 10.1", "The 6-stage pure-Rust stackc.exe pipeline paired with the native Win32 stackide.exe desktop executable and dual-tier LLM workflow.")}

  <h2>10.1 Pure-Rust Executable Architecture &amp; AI Model Pairing</h2>
  {arch_table}

  <h2>10.2 Implemented Six-Pass Rust Compiler Pipeline</h2>
  {passes_table}
  {callout("note", "Direct .sc to Standalone .exe Compilation", "Run <code>stackc.exe build my_kernel.sc -o my_kernel.exe</code> (or click <strong>Build .exe</strong> inside <code>stackide.exe</code>) to verify all budgets, lower to lock-free Rust with <code>std::thread::scope</code>, and compile an optimized native executable via <code>rustc -O</code>.")}
</section>
"""


def render_ch11() -> str:
    ex_dsp = code_block(
        """// examples/07_tiled_dsp_benchmark.sc (Verified & Runnable!)
@mem(32KB); @cache(4KB); @call(2KB);
include "std/simd" as simd;
include "std/dsp" as dsp;

@budget(mem: 8KB, cache: 2KB, call: 512B)
functio process_band(in l_band, out l_filtered, reduce(+) f_band_rms) -> void {
  region @cache(1536B) {
    pin l_band -> @cache[0];
    l_tmp_taps[8] @cache = [0.4, 0.3, 0.2, 0.1];
    dsp.fir4(in l_band, in l_tmp_taps, out l_filtered);
    pin l_filtered -> @cache[1];
    v_tmp_a = vec(pipe(l_filtered[0]), pipe(l_filtered[1]),
                  pipe(l_filtered[2]), pipe(l_filtered[3]));
    v_tmp_sq = simd.vmul(in v_tmp_a, in v_tmp_a);
    f_band_rms += simd.vsum(in v_tmp_sq);
  }
}

fn main() -> f64 {
  l_ch0 = [1.0, 2.0, 3.0, 4.0, 2.0, 1.0];
  l_ch1 = [0.5, 1.5, 2.5, 3.5, 1.5, 0.5];
  l_out0[16] = []; l_out1[16] = []; f_total_sq = 0.0;
  par {
    functio process_band(in l_ch0, out l_out0, reduce(+) f_total_sq);
    functio process_band(in l_ch1, out l_out1, reduce(+) f_total_sq);
  }
  clear l_ch0 l_ch1;
  return f_total_sq;
}
@components { simd: +[vmul, vsum]; dsp: +[fir4]; }""",
        title="11.1 End-to-End Parallel Cache-Window DSP + SIMD Benchmark",
    )

    stdlib_table = table(
        ["Module (<code>stdlib/*.sclib</code>)", "Exported Components", "Primary Use Case"],
        [
            ["<code>std/math</code>", "<code>abs</code>, <code>clamp</code>, <code>lerp</code>, <code>fma</code>, <code>sqrt</code>, <code>pow</code>, <code>exp</code>, <code>sin</code>, <code>cos</code>, <code>log</code>", "Deterministic scalar math with zero heap."],
            ["<code>std/simd</code>", "<code>vsplat</code>, <code>vadd</code>, <code>vsub</code>, <code>vmul</code>, <code>vscale</code>, <code>vsum</code>, <code>vdot</code>, <code>vfma</code>", "4-lane <code>vec4</code> SIMD arithmetic."],
            ["<code>std/list</code>", "<code>lsum</code>, <code>lmean</code>, <code>lmax</code>, <code>lmin</code>, <code>ldot</code>, <code>lscale</code>, <code>lrev</code>", "Stack list reductions and vector transforms."],
            ["<code>std/dsp</code>", "<code>fir4</code>, <code>rms</code>, <code>normalize</code>, <code>ema_filter</code>, <code>peak_detect</code>", "Real-time FIR/EMA filtering and RMS metering."],
            ["<code>std/io</code>", "<code>fmt_metric</code>, <code>print_sep</code>", "Structured diagnostic console output."],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 11</div>
    <h1 class="chapter-title">Annotated Runnable Program &amp; Standard Library Reference</h1>
  </div>

  <p>
    Every program in the <code>examples/</code> directory is verified by <code>stackc.exe</code>, executes on the multithreaded Rust Dual-Stack VM, and can be compiled directly to a standalone Windows executable via <code>stackc.exe build</code>. Below is the flagship parallel DSP + SIMD benchmark followed by the standard library catalog.
  </p>

  <h2>11.1 Complete Parallel Cache-Window DSP Benchmark</h2>
  {ex_dsp}

  <h2>11.2 Standard Library (<code>stdlib/*.sclib</code>) Component Catalog</h2>
  {stdlib_table}
</section>
"""


def render_ch12() -> str:
    anti_table = table(
        ["#", "AI Anti-Pattern", "Compiler Diagnostic", "Optimal stackC Fix"],
        [
            ["1", "Unlabeled variable (<code>count = 5;</code>)", "<code>E_BAD_PREFIX</code>", "Use preset label: <code>i_count = 5;</code>"],
            ["2", "Keeping huge arrays live sequentially", "<code>E_MEM_OVF</code>", "Use <code>clear l_a;</code> or wrap phases in <code>region &#123;&#125;</code>"],
            ["3", "Calling <code>pipe(x[i])</code> without <code>pin</code>", "<code>W_PIPE_MISS</code>", "Add <code>pin x -&gt; @cache[0];</code> before loop"],
            ["4", "Leaving <code>*_tmp*</code> outside <code>region</code>", "<code>W_TMP_OUTSIDE_REGION</code>", "Scope inside <code>region &#123;&#125;</code> or <code>clear *_tmp*;</code>"],
            ["5", "Returning a <code>l_tmp*</code> from <code>region</code>", "<code>E_REGION_ESCAPE</code>", "<code>yield</code> scalar/<code>vec4</code> or write to <code>out</code> param"],
            ["6", "Two <code>par</code> lanes writing same <code>out</code>", "<code>E_RACE_CONFLICT</code>", "Use disjoint <code>out</code> buffers or <code>reduce(+)</code>"],
            ["7", "Using a var after <code>move</code>", "<code>E_USE_AFTER_MOVE</code>", "Pass as <code>in</code> or stop touching after spawn"],
            ["8", "Unbounded <code>while</code> or recursion", "<code>E_UNBOUNDED_WHILE/REC</code>", "Add <code>while @bound(N)</code> or <code>@max_depth(K)</code>"],
            ["9", "Calling unpicked library function", "<code>E_COMP_UNPICKED</code>", "Add function name to <code>@components +[...]</code>"],
            ["10", "Reading verbose human errors in AI loop", "Wastes context tokens", "Always run <code>stackc.exe check --diag=jsonl</code>"],
        ],
        allow_break=True,
    )

    cheat = code_block(
        """// stackC v3.0 QUICK-REFERENCE CHEAT SHEET (Self-Hosted Toolchain)
// 1. Stacks:     @mem(4MB);  @cache(16KB);  @call(16KB);  @stack geom(4MB, cache: 16KB);
// 2. Presets:    i_(i64) u_(u64) f_(f64) b_(bool) s_(str) l_(list) p_(vec2) w_(vec3) v_(vec4) q_(quat)
// 3. Compact AI: f_a,f_b = 1.0,2.0; | x |> f(a) |> g | cond ? a : b | fn sq(in f_x) -> f64 => f_x*f_x;
// 4. Clear GC:   clear i_tmp1 *_tmp* i_buf[1..4];  clear @stack(scratch);  clear l_x[0..4] .tail(2);
// 5. Cache:      l_k[16] @cache = [...]; pin l_x -> @cache[0]; pipe(l_x[i]); flush l_x; evict l_x;
// 6. Parallel:   functio w(in l_a, out l_b, reduce(+) f_s) -> void { ... }  par { functio w(...); }
// 7. Libraries:  stackc build main.sc scene.rc r3d.rc -o app.exe
//                stackc build-lib scene.rc r3d.rc --name=custom/kit -o kit.sclib""",
        title="12.1 stackC v3.0 One-Page AI Cheat Sheet & Executable Commands",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 12</div>
    <h1 class="chapter-title">AI Coding Playbook, Anti-Patterns &amp; Quick-Reference</h1>
  </div>

  <h2>12.1 Six-Step Autonomous AI Workflow</h2>
  <ol>
    <li><strong>Declare Stack Capacities:</strong> Set <code>@mem</code>, <code>@cache</code>, and <code>@call</code> at the top of the file.</li>
    <li><strong>Use Preset Prefixes Everywhere:</strong> Start every variable with <code>i_</code>, <code>u_</code>, <code>f_</code>, <code>b_</code>, <code>s_</code>, <code>l_</code>, <code>v_</code>, or <code>m_</code>, sizing lists/matrices explicitly (<code>l_buf[128]</code>).</li>
    <li><strong>Scope Scratch Memory:</strong> Put temporary work inside <code>region @cache(...) &#123; ... &#125;</code> or call <code>clear</code> across variables, wildcards, ranges, and list slices.</li>
    <li><strong>Stream Hot Loops Through <code>@cache</code>:</strong> <code>pin</code> active slices before reading them with <code>pipe(...)</code>.</li>
    <li><strong>Parallelize with <code>functio</code>:</strong> Declare explicit <code>in</code>/<code>out</code>/<code>reduce</code> contracts and run via <code>par</code> or <code>spawn</code>/<code>join</code>.</li>
    <li><strong>Emit Bottom <code>@components</code> &amp; Verify JSONL:</strong> Add <code>@components</code> at file end and iterate <code>stackc.exe check file.sc --diag=jsonl</code> until <code>ok:true</code>, then compile via <code>stackc.exe build file.sc</code>.</li>
  </ol>

  <h2>12.2 Top 10 AI Anti-Patterns &amp; Fixes</h2>
  {anti_table}

  <h2>12.3 Complete Syntax &amp; Toolchain Cheat Sheet</h2>
  {cheat}
</section>
"""
