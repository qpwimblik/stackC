"""Part III (Chapters 7-10) of the Human Explanatory Guide."""
from __future__ import annotations

from .guide_styles import (
    callout,
    code_block,
    diagram_box,
    side_by_side,
    svg_bootstrap_fixed_point,
    svg_compact_to_silicon,
    svg_jsonl_repair_loop,
    svg_procedural_compression,
    table,
)


def render_h_ch7() -> str:
    wgsl_snip = code_block(
        """// stackC kernel (branchless fma + mix + pow/rsqrt lowered cleanly)
export @gpu(8, 8) @shared(1KB) @target(gpu_wgsl)
functio render_nurbs_3d(in i_gx, in i_gy, in i_w, in i_h, in f_time, out g_fb) -> void {
  p_uv = vec2((2.0 * i_gx - i_w) / i_h, 1.0 - 2.0 * i_gy / i_h);
  w_rd = normalize(w_fwd + w_right * (p_uv.x * 0.56) + w_up * (p_uv.y * 0.56));
  // ... 32 branch-free sphere trace steps (warp_eff = 1.00) ...
}""",
        title="Single Kernel Runs on Multi-Core CPU Threads AND Emits WGSL Compute Shaders",
    )

    return f"""
<section class="chapter">
  <span class="part-tag">Part III • Optimizing Codegen, Hard Workloads &amp; Self-Hosting Proof</span>
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 7</div>
    <h1 class="chapter-title">Why Short AI Code Runs at Bare-Metal Speed</h1>
  </div>

  <p>
    A fair skepticism every experienced developer holds is: <em>&ldquo;Short scripting-like syntax usually means slow interpreted overhead.&rdquo;</em> In <strong>stackC</strong>, the exact opposite occurs. High-level algebraic forms emitted by an AI pass through dedicated optimization passes before native Rust LLVM (<code>rustc -C opt-level=3 -C target-cpu=native -C lto=thin</code>) or WebGPU WGSL compilation.
  </p>

  {diagram_box(svg_compact_to_silicon(), "Figure 7.1", "Terse mathematical expressions are lowered via strength reduction, FMA fusion, and constant folding straight into native CPU vector instructions and branch-free GPU compute shaders.")}

  <h2>7.1 Five Hardware Optimizations Applied Automatically</h2>
  <ul>
    <li><strong><code>pow(x, 2)</code> &rarr; <code>x * x</code> &amp; <code>pow(x, 0.5)</code> &rarr; <code>sqrt(x)</code>:</strong> Eliminates costly transcendental <code>powf()</code> calls automatically when an AI writes generic mathematical powers.</li>
    <li><strong><code>1.0 / sqrt(x)</code> &rarr; <code>rsqrt(x)</code>:</strong> Rewrites vector normalization patterns into reciprocal square-root primitives across both Rust and WGSL targets.</li>
    <li><strong>Arbitrary Constant Division &rarr; Reciprocal Multiplication:</strong> Rewrites <code>expr / 7.0</code> as <code>expr * 0.14285714285714285</code>, replacing high-latency floating-point divides with fast pipelined multiplies.</li>
    <li><strong>Vector-Scalar Hardware FMA Fusion:</strong> Rewrites <code>w_dir * f_t + w_origin</code> into fused multiply-add (<code>fma</code> / <code>mul_add</code>), executing multiply and add in one rounding step.</li>
    <li><strong>Branchless <code>?:</code> &amp; Constant Folding:</strong> Static conditions fold away at compile time, while runtime conditions lower to <code>sc_select</code> / WGSL <code>select</code>—preventing GPU warp stalls.</li>
  </ul>

  {wgsl_snip}

  {callout("hood", "Measured Optimization Telemetry on 3-File NURBS Engine", "Compiling examples/nurbs_engine (main.sc + nurbs_scene.rc + renderer3d.rc) reports opt_folded:55, opt_fma:18, and opt_strength:45 before invoking LLVM LTO—with zero manual intrinsics written in the source.")}
</section>
"""


def render_h_ch8() -> str:
    bench_tbl = table(
        ["Verified Benchmark", "Workload Architecture", "Measured Numbers (Self-Hosted Build)"],
        [
            [
                "<code>zen_hoverkart.exe</code>",
                "6 individual tracks, 4 hovering crafts, 1280&times;720 T-spline renderer + PBR lighting.",
                "<strong>10–13 ms/frame</strong> across all 6 tracks (60 FPS); <strong>1007x–1024x</strong> compression ratio.",
            ],
            [
                "<code>nurbs_demo.exe</code>",
                "3 files merged (<code>main.sc</code> + 2 <code>.rc</code>), 3 named <code>@stack</code> arenas, bicubic NURBS + fBm terrain.",
                "<code>480x270</code> BMP saved; NURBS quarter-circle <code>arc_err=0</code>; <code>pbr_lum=0.860355</code>.",
            ],
            [
                "<code>ai_compact_math.sc</code>",
                "Q10 vec3 codec + octahedral 32-bit normals + delta encoding + <code>|&gt;</code>, <code>?:</code>, <code>=&gt;</code>.",
                "<code>qerr=0.00195</code> (10-bit), <code>nerr=2.34e-5</code> (oct), <code>rad_err=0</code>, <code>dot=146</code>.",
            ],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 8</div>
    <h1 class="chapter-title">Built for Hard Math: NURBS, T-Splines, Compression &amp; 3D Engines</h1>
  </div>

  <p>
    Ask an AI to build a rich 3D world in C++, and it immediately hits an asset wall: an LLM cannot hand-author a 10 MB triangle mesh or a 2,048&times;2,048 texture PNG in text tokens. Wait—what an AI <em>is</em> world-class at writing is compact parametric mathematics: rational splines, bit-packed control cages, coherent noise, and analytic shaders.
  </p>

  <p>
    <strong>stackC v3.0</strong> leans straight into that asymmetry with first-class intrinsics and four dedicated standard libraries: <code>std/nurbs</code>, upgraded <code>std/tspline</code>, <code>std/compress</code>, and <code>std/engine3d</code>.
  </p>

  {diagram_box(svg_procedural_compression(), "Figure 8.1", "Instead of pushing megabytes of raw polygons through RAM, parametric splines and bit-packed Q10/octahedral frames compress geometry by >1,000x so working sets fit cleanly inside CPU @cache.")}

  <h2>8.1 Why Compressed Procedural Data Fits stackC Like a Glove</h2>
  <ul>
    <li><strong>Tiny Control Cages:</strong> Sixteen 3D control points evaluated via Cox-de Boor rational NURBS or T-spline knot blending represent sweeping, glassy architectural canopies or terrain ribbons in less than 1 KB of memory.</li>
    <li><strong>30-Bit &amp; 32-Bit Spatial Codecs:</strong> <code>pack_q10(w_pos, -scale, scale)</code> packs an entire 3D coordinate into a single 30-bit integer, while <code>oct_encode</code> + <code>pack_q16</code> packs unit normals into 32 bits with measured error of just <code>0.0000234</code>—cutting vertex storage 6&times; to 8&times;.</li>
    <li><strong>Zero-LUT Procedural Detail:</strong> Built-in <code>hash1</code>, <code>noise2/3</code>, <code>fbm2/3</code>, and cosine color palettes synthesize crisp mountain silhouettes, wood/stone grain, and atmospheric lighting mathematically at zero texture-memory cost.</li>
  </ul>

  {bench_tbl}

  {callout("takeaway", "From Parametric Math to 60 FPS", "Because 16 quantized control points occupy well under 256 bytes, the entire track geometry of Zen Hoverkart stays locked in L1 @cache while multi-core CPU row bands shade 1280x720 pixels in 10-13 milliseconds per frame.")}
</section>
"""


def render_h_ch9() -> str:
    prose_vs = side_by_side(
        "Typical Rust / C++ Error (~200+ tokens)",
        code_block(
            """error[E0308]: mismatched types
  --> src/sim.rs:42:18
   |
42 |   buf.push(val);
   |            ^^^ expected `f64`, found `i64`
   |
help: you can convert an `i64` to an `f64`...
  (plus 25 more lines of notes)""",
            title="Human Prose Format",
            lang="text",
        ),
        "stackC JSONL Error (~28 tokens)",
        code_block(
            """{"lvl":"err","code":"E_STACK_OVF",
 "ln":4,"sym":"tiny","need":528,
 "cap":64,"fix":"clear_or_raise:528B"}""",
            title="Structured AI Repair Contract",
            lang="json",
        ),
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 9</div>
    <h1 class="chapter-title">Turning 900-Token Guesswork Into a 35-Token Control Loop</h1>
  </div>

  <p>
    Even the strongest AI occasionally gets a byte budget slightly tight or leaves a race conflict between two threads. What separates a fast autonomous coding loop from an expensive failure spiral is <strong>diagnostic bandwidth efficiency</strong>.
  </p>

  <p>
    Verbose compiler prose forces an AI to reconstruct structured facts from English formatting, wasting context window space on line drawings and multi-paragraph hints. <code>stackc check --diag=jsonl</code> replaces essays with a flat JSON-Lines stream designed directly for tool-using agents.
  </p>

  {diagram_box(svg_jsonl_repair_loop(), "Figure 9.1", "Closed-loop autonomous refinement: exact byte watermarks (need/cap) and machine fix keys let even a small, fast model make surgical repairs on the first retry.")}

  <h2>9.1 Anatomy of a Machine-Actionable Telemetry Line</h2>
  <p>
    Every compile check concludes with a single summary object reporting exact quantitative bottlenecks:
  </p>
  <p>
    <code>&#123;"ok":true,"files":3,"stacks":3,"mem":[1392,4194304],"cache":[0,16384],"locks":0,"opt_folded":55,"opt_fma":18,"opt_strength":45,"bottleneck":"none"&#125;</code>
  </p>
  <p>
    Notice what this lets an AI monitor without running external profilers: Did my memory fit inside <code>4 MB</code>? How many functions did <code>@components</code> prune? Did hardware FMA kick in? Did a dynamic branch hurt <code>warp_eff</code>?
  </p>

  {prose_vs}

  {callout("hood", "Optimal Two-Model Pairing", "Because verification is sub-millisecond and feedback is ~35 tokens per diagnostic, teams can pair a frontier architect model (which designs the @stack layout and NURBS math) with a tiny, fast loop worker that repairs JSONL constraints until ok:true.")}
</section>
"""


def render_h_ch10() -> str:
    tradeoff_tbl = table(
        ["Design Tradeoff", "What stackC Gives Up", "What AI + Runtime Gains in Return"],
        [
            ["Fixed stack capacities vs infinite heap", "Buffers must declare bounded max capacities (e.g., <code>l_pts[256]</code>).", "Guaranteed zero OOM surprises, O(1) instant stack wipe, exact static memory proofs."],
            ["Mandatory 2-letter prefixes (<code>i_</code>, <code>w_</code>)", "Identifiers follow naming discipline.", "Local token type certainty—saves hundreds of type declarations and prevents type drift."],
            ["Explicit <code>@bound(N)</code> on <code>while</code>", "Unbounded infinite server loops require explicit high bounds.", "Every loop terminates cleanly; static analyzers never hang or give up."],
            ["Explicit <code>functio</code> I/O modes", "Cannot share arbitrary mutable globals across threads.", "100% compile-time race freedom with <code>locks: 0</code> across OS threads."],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 10</div>
    <h1 class="chapter-title">Trusting the Toolchain: Self-Hosting, Honest Tradeoffs &amp; Review</h1>
  </div>

  <p>
    Any tool built for autonomous agents must earn trust through reproducible proof rather than promises. Both the <strong>stackC compiler</strong> (<code>selfhost/stackc_self.sc</code>) and the full desktop/packaging suite (<code>stackide.exe</code>, <code>sae_runner.exe</code>, <code>sae_runner_front_end.exe</code>, <code>sae_installer.exe</code>) are written in pure stackC and proven through a 3-stage fixed-point bootstrap alongside <code>sc_top_runs.exe</code>.
  </p>

  {diagram_box(svg_bootstrap_fixed_point(), "Figure 10.1", "Stage 2 and Stage 3 emit byte-for-byte identical Rust source (SHA-256 284B26BD...140F), proving self-hosted compilation fidelity while compiling the offline .SAE/.SAI runner suite.")}

  <h2>10.1 What Fixed-Point SHA-256 Bit-Identity &amp; sc_top_runs Prove</h2>
  <ol>
    <li><strong>Language completeness:</strong> A toy language cannot compile a multi-pass lexer, parser, verifier, algebraic optimizer, WGSL generator, Rust codegen, and offline runner UI inside fixed static stacks.</li>
    <li><strong>Determinism:</strong> Stage 2 compiling itself produces Stage 3 Rust source with the exact same SHA-256 digest (<code>284B26BDEF014E4D868A717BFC7A3588DB1342C78BCFF58C01FD5E5B874A140F</code>)—guaranteeing zero hidden randomness across builds.</li>
    <li><strong>Low-Token Pre-Flight &amp; Dynaveo Parallel Explorer (<code>sc_top_runs.exe v5.0</code>):</strong> During initial design, an AI calls one compact batch using <code>L:</code> stdlib recipe lookup (across 24 modules including <code>std/sdf</code>, <code>std/lighting</code>, <code>std/physics</code>, <code>std/science</code>, <code>std/appkit</code>), <code>X:</code> token-density/inlining audits, <code>T:580p</code>/<code>T:1080p_fs</code>/<code>T:sci_60fps</code>/<code>T:app_hd</code> presets, <code>S:game580p</code>/<code>S:pbr_phys3d</code>/<code>S:sci_sim</code>/<code>S:data_app</code> scaffolds, <code>A:</code> alternating binary–trinary transforms, <code>D:</code> parallel binary-conditional algorithmic lists via <code>std::thread::scope</code>, and <code>K:</code> persistent neural notes (<code>DYNAVEN_NEURAL_NOTES.txt</code>).</li>
    <li><strong>Bitframe Call Stack, Alternating SWAR &amp; Poly-Numeral Engine (<code>v4.5–v4.8</code>):</strong> Enabling <code>@call(..., mode: bitframe, inline: auto, tail: auto, pack: bit)</code> &amp; <code>@stack(..., pack: bit)</code> collapses leaf frames to 16 B, applies TCO, and pairs with call-relative bitwise ops (<code>switch @call(W)</code>, <code>std/bitops</code>, SWAR, Morton, Bayer4), 21-lane 63-bit alternating binary–trinary SWAR + <code>BTB-64</code> (<code>1+3+6+18+36 = 64</code> nodes, <code>86.17%</code> density), plus exact O(1) <code>u128</code> poly-numeral bijections (<code>std/polynum</code>, <code>5.64&times;</code> tighter skewed compression).</li>
    <li><strong>Safe Offline App Delivery (<code>.SAE</code> / <code>.SAI</code> / <code>base_exs/</code>):</strong> <code>sae_installer.exe</code> installs only the runner binaries to <code>user/sae_lib/medium/base_exs/</code> (with Start Menu option and file associations); <code>sae_runner.exe</code> installs <code>.sai</code> packages and launches <code>.sae</code> apps inside a strict zero-network firewall with validated RFC 8259 <code>.json</code> and bounded CRC32/Inflate <code>.zip</code> codecs; <code>sae_runner_front_end.exe</code> provides a clean visual library launcher.</li>
  </ol>

  <h2>10.2 Honest Tradeoffs &amp; 40/60 FPS Opticode Engineering</h2>
  <p>
    A good engineer knows every tool's envelope. <strong>stackC</strong> shines for AI-authored math engines, 2D/3D procedural graphics, DSP/signal pipelines, physics, compression codecs, and offline standalone apps. Enabling opt-in <code>gc: auto</code> or <code>gc: reflect</code> on a chosen <code>@stack</code> reclaims memory deterministically without stop-the-world pauses. Combining multi-statement straight-line leaf inlining (up to 6 locals, <code>#[inline(always)]</code> up to 20 stmts), 5 domain standard libraries (<code>std/sdf</code>, <code>lighting</code>, <code>physics</code>, <code>science</code>, <code>appkit</code>), <code>wglSwapIntervalEXT(1) + DwmFlush()</code> zero-tear presentation, and <code>game_runtime.rs</code>'s 4-stage GLSL 1.20 denoiser, Sobel FXAA, and Catmull-Rom + RCAS 1080p upscaler (<code>F11</code> fullscreen) lets <em>Whisker Isle 3D</em> v3.1 hit <strong>7–15 ms</strong> balanced (<code>6–12 ms</code> budget) at <code>480&times;270</code> (&rarr; <code>1920&times;1080</code>) with SSS fur/foliage and 120 Hz zero-clip physics, lets <code>13_orbital_pbr_lab.sc</code> deliver GGX/IBL/blackbody PBR + RK4 Kepler orbits (<code>energy_err=4.45e-11</code>) in 135 lines, and earns <code>60 passed; 0 failed</code> in Rust tests. Findings live in <code>OPTICODE_GRAPHICS_NOTES.txt</code>, <code>POLY_NUMERAL_JOURNAL.txt</code>, and <code>DYNAVEN_NEURAL_NOTES.txt</code>.
  </p>
  {tradeoff_tbl}

  <h2>10.3 Five-Second Checklist for Humans Reviewing AI-Written stackC</h2>
  <ol>
    <li>Check the top <code>@stack</code> budgets: are geometry, framebuffers, and scratch arenas separated cleanly?</li>
    <li>Confirm heavy inner loops call <code>pin ... -&gt; @cache[...]</code> and read via <code>pipe(...)</code>.</li>
    <li>Inspect <code>--diag=jsonl</code>: look for <code>"ok":true</code>, <code>"locks":0</code>, nonzero <code>opt_fma_fused</code>/<code>opt_strength_red</code>, and <code>saved_icache_b</code>.</li>
    <li>For multi-file systems, check that <code>.rc</code> exports use <code>export fn</code> and unused components are pruned cleanly.</li>
  </ol>

  {callout("takeaway", "Final Synthesis", "When human clarity, AI token economy, and silicon physics point in the same direction, software stops fighting its own toolchain. That alignment is why stackC enables AI agents to author dense, verified, 60 FPS systems cleanly in pure code.")}
</section>
"""
