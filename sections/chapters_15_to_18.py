"""Chapters 15 to 18 of the stackC v3.0 AI Programming Manual."""
from __future__ import annotations

from .styles_and_svgs import (
    callout,
    code_block,
    diagram_box,
    svg_ai_token_optimizer,
    svg_multi_stack_rc_pipeline,
    svg_nurbs_tspline_compress,
    table,
)


def render_ch15() -> str:
    compact_tbl = table(
        ["Feature", "Verbose Legacy Form", "stackC v3.0 Token-Compact Form", "Compiler / Optimizer Action"],
        [
            [
                "Pipeline operator <code>|&gt;</code>",
                "<code>clamp(sq_add(f_a, f_b), 0.0, 1.0)</code>",
                "<code>f_a |&gt; sq_add(f_b) |&gt; clamp_unit</code>",
                "Desugars left-to-right into 1st arg of call or <code>m.fn(...)</code>.",
            ],
            [
                "Ternary mux <code>?:</code>",
                "<code>if f_c &gt; f_b &#123; ... &#125; else &#123; ... &#125;</code>",
                "<code>f_y = f_c &gt; f_b ? f_hi : f_lo;</code>",
                "Lowers to <code>select(cond, a, b)</code>; folds literal conditions.",
            ],
            [
                "Expression-bodied <code>=&gt;</code>",
                "<code>fn sq(in f_x) -&gt; f64 &#123; return f_x*f_x; &#125;</code>",
                "<code>fn sq(in f_x) -&gt; f64 =&gt; f_x * f_x;</code>",
                "Eliminates braces &amp; <code>return</code> boilerplate for pure kernels.",
            ],
            [
                "Comma multi-init",
                "3 separate assignment lines",
                "<code>f_a, f_b, f_c = 2.0, 3.0, 4.0;</code>",
                "Supports per-slot values or 1-value broadcast (<code>f_x, f_y = 0.0;</code>).",
            ],
            [
                "1-arg splats &amp; compose",
                "<code>vec3(s, s, s)</code> / manual unpack",
                "<code>vec3(s)</code>, <code>vec3(p_xy, z)</code>, <code>vec4(w, 1.0)</code>",
                "Zero-overhead splats &amp; lower-dimension composition.",
            ],
            [
                "Extended swizzles",
                "<code>vec2(w_p.x, w_p.z)</code>",
                "<code>w_p.xz</code>, <code>w_p.yz</code>, <code>w_col.bgr</code>",
                "Compiles directly to SIMD lane extract in Rust &amp; WGSL.",
            ],
        ],
        allow_break=True,
    )

    opt_rewrites = table(
        ["Pattern Emitted by AI", "Pass 4.5 / Selfhost Rewrite", "Measured Speed &amp; Hardware Benefit"],
        [
            ["<code>pow(x, 2.0)</code> / <code>pow(x, 1)</code> / <code>pow(x, 0)</code>", "<code>x * x</code> / <code>x</code> / <code>1.0</code>", "Removes transcendental <code>powf</code> call cleanly."],
            ["<code>pow(x, 0.5)</code>", "<code>sqrt(x)</code>", "Maps directly to single hardware <code>sqrtsd</code>."],
            ["<code>1.0 / sqrt(x)</code>", "<code>rsqrt(x)</code>", "Single fast reciprocal-sqrt step in CPU &amp; WGSL."],
            ["<code>x / C</code> (any nonzero float const)", "<code>x * (1.0 / C)</code>", "Replaces slow FP divide with pipelined multiply."],
            ["<code>w_v * f_s + w_off</code>", "<code>fma(w_v, vec3(f_s), w_off)</code>", "Fuses vector-scalar multiply + add into <code>mul_add</code>."],
            ["<code>select(true, a, b)</code>", "<code>a</code> (constant-condition fold)", "Eliminates dead branches before Rust/WGSL codegen."],
        ],
    )

    compact_code = code_block(
        """// examples/ai_compact_math.sc excerpt (Verified & Runnable)
fn sq_add(in f_x, in f_b) -> f64 => f_x * f_x + f_b;
fn clamp_unit(in f_x) -> f64 => clamp(f_x, 0.0, 1.0);

fn main() -> i64 {
  f_a, f_b, f_c = 2.0, 3.0, 4.0;
  f_x0, f_y0 = 1.0; // broadcast init
  f_pipe = f_a |> sq_add(f_b) |> clamp_unit;
  f_sel = f_c > f_b ? (f_x0 + 10.0) : (f_y0 - 5.0);
  w_v = vec3(0.25) + vec3(0.4, -0.3, 0.5);
  p_xz = w_v.xz; // 2-component swizzle
  return 0;
}""",
        title="15.1 Token-Compact Pipelines, Ternary, => Arrow Bodies & Vector Swizzles",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 15</div>
    <h1 class="chapter-title">Token-Compact AI Syntax &amp; Optimizer Strength Reduction (v3.0)</h1>
  </div>

  <p>
    Every redundant keyword, closing brace, or temporary variable an LLM emits burns output tokens and increases autoregressive error probability. <strong>stackC v3.0</strong> introduces high-density syntax tailored to left-to-right token generation, paired with algebraic optimizer passes that convert clean human/AI expressions into peak hardware primitives.
  </p>

  {diagram_box(svg_ai_token_optimizer(), "Figure 15.1", "Terse AI expressions lower deterministically through constant folding, strength reduction, and vector-scalar FMA fusion into AVX2/FMA Rust and branch-free WGSL.")}

  <h2>15.1 Compact Syntax Constructs for Minimal AI Token Count</h2>
  {compact_tbl}
  {compact_code}

  <h2>15.2 Parity Algebraic Strength Reduction (Stage 0 &amp; Self-Hosted)</h2>
  <p>
    AI models naturally emit portable math formulas such as <code>1.0 / sqrt(f_len2)</code> or <code>(f_a + f_b) / 7.0</code>. Both the Stage 0 Rust optimizer (<code>src/optimizer.rs</code>) and the self-hosted optimizer (<code>selfhost/stackc_self.sc</code>) rewrite these forms before Rust/WGSL code generation:
  </p>
  {opt_rewrites}
  {callout("tip", "Verified Benchmark: examples/ai_compact_math.sc", "Running <code>stackc.exe run examples\\ai_compact_math.sc</code> executes cleanly with output: <code>AI_COMPACT pipe=1 sel=11 xz=0.65,0.75 qerr=0.0019519770818882329 nerr=0.00002337676994837273 rad_err=0 dot=146</code>.")}
</section>
"""


def render_ch16() -> str:
    stack_tbl = table(
        ["Construct", "Syntax", "Static Verification &amp; Runtime Effect"],
        [
            ["Declare arena", "<code>@stack geom(4MB, cache: 16KB);</code>", "Registers named stack with data cap + optional cache cap."],
            ["Allocate var", "<code>l_cps[128] @stack(geom) = [];</code>", "Accounts variable bytes in <code>geom</code> (never generic <code>@mem</code>)."],
            ["Allocate region", "<code>region @stack(scratch) &#123; ... &#125;</code>", "Scopes scratch temporaries into <code>scratch</code> and auto-wipes."],
            ["Allocate framebuffer", "<code>g_fb @stack(frame) = img(480, 270);</code>", "Pins large pixel buffer on dedicated frame arena."],
            ["O(1) stack wipe", "<code>clear @stack(scratch);</code>", "Zeroes active byte watermark on <code>scratch</code> instantaneously."],
        ],
    )

    rc_tbl = table(
        ["Workflow", "CLI Command", "Result"],
        [
            [
                "Direct multi-file <code>.exe</code>",
                "<code>stackc build main.sc nurbs_scene.rc renderer3d.rc -o app.exe</code>",
                "Merges all units, tracks <code>files:3</code>, verifies all exports &amp; compiles one native binary.",
            ],
            [
                "Build reusable <code>.sclib</code>",
                "<code>stackc build-lib nurbs_scene.rc renderer3d.rc --name=custom/kit -o kit.sclib</code>",
                "Emits portable component library preserving <code>@budget</code>, <code>@gpu</code> &amp; <code>@max_depth</code>.",
            ],
            [
                "Selective client import",
                "<code>include \"kit.sclib\" as kit; @components &#123; kit: +[fn1]; &#125;</code>",
                "Prunes unused library functions to zero I-Cache waste (<code>saved_icache_b</code>).",
            ],
        ],
    )

    multi_code = code_block(
        """// examples/nurbs_engine/main.sc linked with nurbs_scene.rc + renderer3d.rc
@mem(4MB); @cache(16KB); @call(16KB);
@stack geom(4MB, cache: 16KB);
@stack frame(8MB);
@stack scratch(1MB);

include "std/nurbs" as nurbs;
include "std/compress" as comp;

fn main() -> i64 {
  l_cps[128] @stack(geom) = [];
  l_raw[64] @stack(scratch) = [];
  clear @stack(scratch); // O(1) wipe of temporary quantization buffers
  g_fb @stack(frame) = img(480, 270);
  dispatch(render_nurbs_3d, 480, 270, in 480, in 270, in 0.65, out g_fb);
  return 0;
}""",
        title="16.1 Multi-Stack Arena Partitioning Across Merged .sc and .rc Units",
    )

    gc_tbl = table(
        ["Attribute / Builtin", "Syntax / Signature", "Compile-Time &amp; Runtime Behavior"],
        [
            [
                "<code>gc: auto</code>",
                "<code>@stack pool(2KB, gc: auto);</code>",
                "Reclaims dead vars right after last use; 0 stop-the-world pauses, 0 overhead on <code>gc: off</code>.",
            ],
            [
                "<code>gc: reflect</code>",
                "<code>@stack scene(2KB, gc: reflect);</code>",
                "Enables last-use auto-GC plus live byte, reclaimed, cap &amp; efficiency introspection.",
            ],
            [
                "<code>typeof</code> / <code>sizeof</code> / <code>stack_of</code>",
                "<code>typeof(v)</code>, <code>sizeof(v)</code>, <code>stack_of(v)</code>",
                "Zero-cost compile-time reflection resolved directly from stack metadata &amp; AST types.",
            ],
            [
                "<code>reflect_fields_count</code>",
                "<code>reflect_fields_count(v) -> i64</code>",
                "Returns component lane count (<code>vec3</code>&rarr;3, <code>vec4/quat/rgba</code>&rarr;4, <code>mat(4,4)</code>&rarr;16).",
            ],
            [
                "<code>reflect_stack_*</code>",
                "<code>reflect_stack_info/live/reclaimed/cap(s)</code>",
                "Flat <code>thread_local!</code> slot query (~2 ns, zero heap boxes or pointer chasing).",
            ],
            [
                "<code>reflect_gc_*</code> &amp; <code>fn_sig</code>",
                "<code>reflect_gc_sweep(s)</code>, <code>reflect_gc_efficiency(s)</code>, <code>reflect_fn_sig(fn)</code>",
                "Returns sweep bytes, reuse efficiency ratio, and canonical function signature string.",
            ],
        ],
        allow_break=True,
    )

    gc_code = code_block(
        """// examples/11_reflect_auto_gc.sc excerpt (Verified & Runnable)
@stack manual_geom(4KB);               // gc: off (0 runtime overhead)
@stack auto_pool(2KB, gc: auto);       // last-use auto-reclaim
@stack smart_scene(2KB, gc: reflect);  // auto-GC + reflection queries

fn demo_auto_gc() -> f64 {
  // 6 x 528B = 3,168B fits inside 2KB with zero manual clear!
  l_b1[64] @stack(auto_pool) = [1.0, 2.0, 3.0, 4.0];
  f_s = list_sum(l_b1);
  l_b2[64] @stack(auto_pool) = [5.0, 6.0, 7.0, 8.0];
  f_s += list_sum(l_b2);
  // typeof/sizeof/stack_of fold at compile time (0 heap boxes)
  print("info=" + reflect_stack_info("smart_scene"));
  return f_s;
}""",
        title="16.3 Per-Stack Zero-Pause Auto-GC & Flat Dynamic Reflection",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 16</div>
    <h1 class="chapter-title">Multiple Named @stack Arenas, Auto-GC &amp; Dynamic Reflection</h1>
  </div>

  <p>
    Real-time engines naturally separate lifetime domains: static geometry outlives single-frame render targets, which outlive per-pass quantization scratch arrays. <strong>stackC v3.0</strong> lets an AI isolate each domain in its own statically verified <strong>named <code>@stack</code></strong>, optionally activate deterministic last-use GC on any stack, and query flat metadata through dynamic reflection.
  </p>

  {diagram_box(svg_multi_stack_rc_pipeline(), "Figure 16.1", "Merging multiple .rc component modules and a main.sc orchestrator validates per-stack peaks statically and supports both direct .exe builds and pruned .sclib generation.")}

  <h2>16.1 Named Multiple Stacks (<code>@stack</code>)</h2>
  {stack_tbl}
  <ul>
    <li><strong><code>E_UNKNOWN_STACK</code>:</strong> Emitted when a variable, <code>region</code>, or <code>clear</code> references an undeclared stack name.</li>
    <li><strong><code>E_STACK_OVF</code> / <code>E_STACK_CACHE_OVF</code>:</strong> Emitted with exact <code>need</code> and <code>cap</code> byte counts when a named stack or its optional cache sub-window overflows.</li>
  </ul>

  <h2>16.2 Multi-File <code>.sc</code>/<code>.rc</code> Merging &amp; <code>build-lib</code></h2>
  {rc_tbl}
  {multi_code}

  <h2>16.3 Optional Per-Stack Auto-GC &amp; Flat Dynamic Reflection</h2>
  <p>
    Unlike tracing collectors (JVM/Go/.NET) that chase heap pointers across boxed objects and freeze mutator threads, stackC compiles <code>gc: auto</code> and <code>gc: reflect</code> using <strong>compile-time last-use liveness</strong> (<code>compute_gc_last_use</code>) over stack-bounded arenas. Dead buffers drop deterministically immediately after their final read/write statement while keeping non-GC stacks (<code>gc: off</code>) at strictly zero instructions of runtime overhead. Dynamic reflection stores a single flat descriptor record per stack and function so introspection costs ~2 ns with zero heap allocations.
  </p>
  {gc_tbl}
  {gc_code}
  {callout("important", "Export Syntax for Component Libraries (.rc)", "Functions inside reusable <code>.rc</code> modules must be marked <code>export fn ...</code> or <code>export @gpu(8, 8) ... functio ...</code> so <code>merge_programs</code> and <code>stackc build-lib</code> preserve their visibility and attributes cleanly.")}
</section>
"""


def render_ch17() -> str:
    intrinsics_tbl = table(
        ["Intrinsic Category", "Function Signatures", "Bit / Precision / Algorithm"],
        [
            ["Bitwise ops", "<code>bit_and(a,b)</code>, <code>bit_or</code>, <code>bit_xor</code>, <code>bit_shl</code>, <code>bit_shr</code>", "Exact 64-bit integer mask, pack &amp; unpack shifts."],
            ["Q16 2D packing", "<code>pack_q16(x,y,lo,hi)</code>, <code>unpack_q16_x/y(p,lo,hi)</code>", "Packs 2 floats into one 32-bit lane (16+16 bits)."],
            ["Q10 3D packing", "<code>pack_q10(w_v,lo,hi)</code>, <code>unpack_q10(p,lo,hi)</code>", "Packs 3D vector into 30 bits (10+10+10, ~0.002 err)."],
            ["Octahedral normals", "<code>oct_encode(w_n)</code> &rarr; <code>vec2</code>, <code>oct_decode(p_oct)</code> &rarr; <code>vec3</code>", "Area-uniform sphere mapping (&lt; 2.4e-5 err w/ Q16)."],
            ["Procedural noise", "<code>hash1(x)</code>, <code>noise2(p)</code>, <code>noise3(w)</code>, <code>fbm2(p,oct)</code>, <code>fbm3(w,oct)</code>", "Deterministic GPU/CPU coherent FBM (0 LUT bytes)."],
            ["List reductions", "<code>list_sum(l_a)</code>, <code>list_dot(l_a, l_b)</code>", "Hardware-FMA dot products &amp; sums on <code>ScList</code>."],
        ],
    )

    std_new = table(
        ["Stdlib Module", "Key Exported Components", "Verified Domain Capabilities"],
        [
            [
                "<code>std/nurbs</code>",
                "<code>nurbs_basis_deg2</code>, <code>nurbs_basis_deg3</code>, <code>nurbs_eval_curve</code>, <code>nurbs_eval_tangent</code>, <code>nurbs_eval_patch_list</code>, <code>nurbs_patch_normal</code>, <code>nurbs_circle_cp</code>, <code>nurbs_tess_curve</code>",
                "Exact Cox-de Boor bases, rational curves with <code>arc_err = 0</code>, analytic normals &amp; 4&times;4 patches.",
            ],
            [
                "<code>std/tspline</code>",
                "8 hull/basis fns + <code>tspline_surface_patch</code>, <code>tspline_surface_normal</code>, <code>tspline_subdiv_steps</code>, <code>tspline_pack_cp</code>, <code>tspline_unpack_pos</code>",
                "Local T-junction knot sharpness, adaptive subdiv &amp; Q10 CP compression.",
            ],
            [
                "<code>std/compress</code>",
                "<code>quant_pack_vec3</code>, <code>normal_pack_i32</code>, <code>delta_encode/decode_list</code>, <code>rle_encode/decode_list</code>, <code>proc_terrain_sample</code>, <code>proc_palette_cos</code>, <code>compress_ratio_bytes</code>",
                "Quantized vertex/normal codecs, prefix-sum delta/RLE &amp; cosine palettes.",
            ],
            [
                "<code>std/engine3d</code>",
                "<code>cam_ray</code>, <code>aabb_intersect</code>, <code>sphere_intersect</code>, <code>tri_intersect</code>, <code>frustum_cull_sphere</code>, <code>project_screen</code>, <code>tri_edge_fn</code>, <code>pbr_ibl_lit</code>, <code>lod_select</code>",
                "Branchless slab/ray-tri intersections, culling, IBL PBR &amp; LOD tiers.",
            ],
        ],
        allow_break=True,
    )

    perf_tbl = table(
        ["Workload / Target", "Viewport &amp; Internal Grid", "Measured Frame Time", "Key Opticode Techniques"],
        [
            [
                "<strong>Zen Hoverkart v4</strong> (720p / 60 FPS)",
                "<code>1280&times;720</code> (FXAA + ACES GL)",
                "<strong>10–13 ms</strong> (&le;16.6 ms)",
                "<code>Q10</code> spline gates, <code>rsqrt</code>, lock-free <code>functio</code>, <code>1007x+</code> pack.",
            ],
            [
                "<strong>Whisker Isle 3D v3.1</strong> Balanced (580p&rarr;1080p)",
                "<code>1032&times;580</code> / <code>1920&times;1080</code> FS (<code>480&times;270</code>, <code>4.0&times;</code> up)",
                "<strong>7–15 ms</strong> (&le;16.6 ms / 60 FPS)",
                "<code>std/lighting</code> SSS + ACES/Bayer, <code>std/physics</code> OBB/circle, 4-stage GLSL upscaler.",
            ],
            [
                "<strong>Whisker Isle 3D v3.1</strong> Budget (60+ FPS)",
                "<code>1032&times;580</code> / <code>1920&times;1080</code> (<code>416&times;234</code> internal)",
                "<strong>6–12 ms</strong> (80–160 FPS headroom)",
                "<code>12</code>-step SDF + <code>16</code>-step terrain march + multi-stmt leaf inline (<code>opt_inlined=9</code>).",
            ],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 17</div>
    <h1 class="chapter-title">Procedural Compression, NURBS, T-Splines &amp; 3D Engines</h1>
  </div>

  <p>
    Rather than storing multi-megabyte triangle meshes and uncompressed texture atlases, an AI using <strong>stackC</strong> stores tiny 16-point rational NURBS/T-spline control cages, Q10/octahedral quantized frames, and deterministic procedural fBm fields—fitting active working sets inside L1 <code>@cache</code> for real-time 40/60 FPS synthesis.
  </p>

  {diagram_box(svg_nurbs_tspline_compress(), "Figure 17.1", "Procedural compression pipeline: quantized 10-bit positions and 16-bit octahedral normals feed std/nurbs, std/tspline, and std/engine3d at over 1,000x data compression on Hoverkart tracks.")}

  <h2>17.1 Compression, Quantization &amp; Procedural Noise Intrinsics</h2>
  {intrinsics_tbl}

  <h2>17.2 Four Dedicated Curved-Surface, Compression &amp; 3D Engine Modules</h2>
  {std_new}

  <h2>17.3 Zero-Tear Presentation, 580p&rarr;1080p 60 FPS &amp; Whisker Isle 3D v3.0</h2>
  <p>
    To render crisp <strong>60 FPS 1080p borderless fullscreen</strong> (<code>F11</code> / <code>--1080p</code>) from a <code>1032&times;580</code> base window (<code>480&times;270</code> internal buffer, exact <code>4.0&times;</code> integer scale) without tearing, <code>game_runtime.rs</code> runs a 4-stage GLSL 1.20 pipeline (<code>denoiseEdge</code> 3&times;3 cross-bilateral denoiser &rarr; <code>fxaaDir</code> Sobel directional AA &rarr; ringing-clamped 5-tap <code>upscaleCatRomRcas</code> &rarr; twilight bloom &amp; dither) synced via <code>wglSwapIntervalEXT(1) + DwmFlush()</code>. Expensive procedural noise heightfields are pre-baked into a <code>256&times;256</code> bilinear LUT and paired with 120 Hz fixed-substep zero-clip physics. All findings are tracked in <code>OPTICODE_GRAPHICS_NOTES.txt</code>.
  </p>
  {perf_tbl}
  {callout("note", "Verified Benchmarks (Hoverkart, Whisker Isle, Orbital Lab &amp; NURBS 3D)", "<code>whisker_isle.sae</code> v3.1 hits <strong>7–15 ms</strong> across all 6 vistas at <code>480&times;270</code> (<strong>6–12 ms</strong> budget) with <code>PHYSICS_AUDIT zero_clip=OK</code> and <code>warp_eff=1.00</code>; <code>13_orbital_pbr_lab.sc</code> builds to <code>orbital_pbr_lab.sae</code> in 135 lines with <code>energy_err=4.45e-11</code> and <code>r2=0.9999999999999992</code>; <code>zen_hoverkart.sae</code> runs 10–13 ms at 720p.")}
</section>
"""


def render_ch18() -> str:
    boot_tbl = table(
        ["Stage", "Builder -> Binary", "Verification Proof"],
        [
            ["Stage 0", "<code>cargo build --release</code> &rarr; Rust bootstrap <code>stackc.exe</code> + <code>sc_top_runs.exe</code>", "Zero external crates; passes full Rust integration test suite."],
            ["Stage 1", "Stage 0 compiles <code>selfhost/stackc_self.sc</code> &rarr; <code>stackc_stage1.exe</code>", "Proves self-host compiler obeys <code>@mem(32MB) @cache(64KB) @call(256KB)</code>."],
            ["Stage 2", "Stage 1 self-compiles <code>stackc_self.sc</code> &rarr; <code>stackc.exe</code>", "Exercises full lexer/parser/verifier/optimizer/codegen on itself."],
            ["Stage 3", "Stage 2 emits Rust for <code>stackc_self.sc</code> &amp; hashes output", "<strong>SHA-256 bit-identity:</strong> Stage 2 == Stage 3 (<code>284B26BD...140F</code>)!"],
            ["Standalone Apps", "Self-hosted <code>stackc.exe</code> compiles <code>stackide</code>, <code>sae_runner</code>, <code>sae_runner_front_end</code> &amp; <code>sae_installer</code>", "All smoke tests pass offline with strict zero-network security guarantees."],
        ],
    )

    ecosystem_tbl = table(
        ["Artifact / Executable", "Install Path &amp; Role", "Safety &amp; Capabilities"],
        [
            [
                "<code>sae_installer.exe</code>",
                "Initial system setup &rarr; installs <strong>only</strong> base executables to <code>user/sae_lib/medium/base_exs/</code>",
                "Registers <code>.sae</code> &amp; <code>.sai</code> handlers and offers Start Menu shortcut (no pre-bundled games).",
            ],
            [
                "<code>sae_runner.exe</code>",
                "<code>base_exs/sae_runner.exe</code> — unified runner for both <code>.sai</code> installers &amp; <code>.sae</code> apps",
                "Installs <code>.sai</code> packages to <code>user/sae_lib/</code> + <code>medium/&lt;slug&gt;/</code>; enforces strict media firewall.",
            ],
            [
                "<code>sae_runner_front_end.exe</code>",
                "<code>base_exs/sae_runner_front_end.exe</code> — GUI library front-end",
                "Scans installed <code>.sae</code> manifests, displays procedural/BMP icons &amp; launches via <code>sae_runner.exe</code>.",
            ],
            [
                "<code>sc_top_runs.exe</code>",
                "<code>base_exs/sc_top_runs.exe</code> &amp; VM builtins (<code>sc_top_eval</code> / <code>sc_top_batch</code> / <code>sc_dynaveo</code>)",
                "Executes <code>E:..A:/D:/K:</code> batches, alternating BT/TB/BBT/BTB transforms, Dynaveo lists, and <code>NeuralBank</code> notes.",
            ],
        ],
        allow_break=True,
    )

    bitframe_tbl = table(
        ["v4.5 – v4.8 Optimization Layer", "Syntax / Builtins", "Measured Gain"],
        [
            [
                "<strong>Programmable Call &amp; Bit Stacks</strong>",
                "<code>@call(..., mode: bitframe, inline: auto, tail: auto, pack: bit)</code>, <code>@stack(..., pack: bit)</code>",
                "16B leaf frames, TCO, bool bit-pack (<code>8B&rarr;1B</code>), selective <code>ScCallGuard</code>; Whisker Isle <code>saved_call_b=43080</code>.",
            ],
            [
                "<strong>Call-Relative Bitwise &amp; SWAR</strong>",
                "<code>call_depth</code>, <code>call_shl/shr/ror/slice</code>, <code>bit_popcnt/pdep/pext</code>, <code>morton2/3</code>, <code>swar_*</code>, <code>std/bitops</code>",
                "Zero-alloc 4-lane RGBA lerp, Z-order tiling, <code>bit_bayer4</code> dither, <code>bit_pack_sdf64</code>, Grain/GF(2^8)/FFT.",
            ],
            [
                "<strong>Optimized Switch Dispatch</strong>",
                "<code>switch</code>, <code>switch @call(W)</code>, <code>switch @bit</code>, auto-promoted <code>else if</code> chains",
                "Constant folding + uniform Rust <code>match</code> / C11 <code>switch</code> / WGSL <code>switch</code> (<code>warp_eff=1.00</code>).",
            ],
            [
                "<strong>Poly-Numeral Bijections (<code>v4.6–v4.7</code>)</strong>",
                "<code>poly_enc/dec</code> (incl. shift <code>d=16,32</code>), <code>poly_tri/sq/hex/tet/pyr/cube</code>, <code>poly_best_pow2_sides</code>",
                "O(1) u128 exact bijections; skewed <code>s=18</code> (<code>>> 4</code>) gives <strong>5.64x</strong> smaller IDs; HoverKart v4.2 <strong>10–12 ms</strong> 720p.",
            ],
            [
                "<strong>Dynaveo &amp; Neural Notes (<code>v4.7</code>)</strong>",
                "<code>D:seq|par bits=... L0[...]</code>, <code>cjump</code>, <code>ngate</code>, <code>goto</code>, <code>in(@prev) use(...)</code>, <code>K:</code> / <code>std/dynaveo</code>",
                "Parallel <code>std::thread::scope</code> deterministic routing (FNV-64 hash), selective chaining (<code>ignored=26+</code>), persistent notes.",
            ],
            [
                "<strong>Alternating Binary-Trinary (<code>v4.8</code>)</strong>",
                "<code>altbt_pack/unpack</code> (<code>BT/TB/BBT/BTB</code>), <code>altbt_swar_*</code> (21 lanes), <code>altbt_btb64_*</code>, <code>std/altbt</code>, <code>A:</code>",
                "21 <code>(bit,trit)</code> pairs in 63b (<strong>86.17%</strong> density); <code>BTB-64</code> (<code>1+3+6+18+36=64</code>) <code>6&times;6</code> tree in 1 <code>u64</code>; <code>BBT-57</code> + 7b tag.",
            ],
            [
                "<strong>5-Domain Stdlibs, Leaf Inline &amp; <code>L:/X:</code> (<code>v5.0</code>)</strong>",
                "<code>std/sdf</code>, <code>lighting</code>, <code>physics</code>, <code>science</code>, <code>appkit</code>; multi-stmt inline (&le;64n); <code>L:</code>/<code>X:</code>/<code>S:</code>",
                "<code>24</code> stdlib modules; Whisker Isle <code>opt_inlined=9</code> (<strong>7–15 ms</strong>); Orbital Lab 135L (<code>4.45e-11</code>); <strong>60/60</strong> tests pass.",
            ],
        ],
        allow_break=True,
    )

    soa_code = code_block(
        """// v5.0 5-Domain Stdlibs, Multi-Stmt Leaf Inline, L:/X: & 580p->1080p 60FPS:
include "std/sdf" as sdf; include "std/lighting" as lt; include "std/physics" as ph;
include "std/science" as sc; include "std/appkit" as ui; // 24 stdlib modules
sc.rk4_kepler_step(in w_p, in w_v, in 4.0, in 0.025, out w_p, out w_v); // 4.5e-11
// sc_top_runs --batch "L:all;; L:physics;; X:games\\whisker_isle.sc;; S:game580p"
// Whisker Isle v3.1 (7-15ms) | 13_orbital_pbr_lab (135 lines) | 60/60 tests pass""",
        title="18.1 Domain Standard Libraries, Multi-Stmt Inlining, L:/X: & 580p->1080p (v5.0):",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 18</div>
    <h1 class="chapter-title">Self-Hosted Fixed Point, .SAE/.SAI &amp; sc_top_runs</h1>
  </div>

  <p>
    A compiler language cannot claim production-grade generality until it compiles its entire suite offline with zero regressions. Both <strong>stackc.exe</strong> and the full desktop/installer suite (<code>stackide.exe</code>, <code>sae_runner.exe</code>, <code>sae_runner_front_end.exe</code>, <code>sae_installer.exe</code>) are written in stackC using SoA integer arenas and compile to offline-verified executables.
  </p>

  <h2>18.1 The 3-Stage Fixed-Point Bootstrap Pipeline</h2>
  {boot_tbl}

  <h2>18.2 Offline .SAE / .SAI Ecosystem, Strict JSON/ZIP Firewall &amp; sc_top_runs</h2>
  <p>
    Every distributable demo, game, or offline studio app builds to both a compressed standalone <code>.sae</code> binary and an installable <code>SAI1</code> archive (<code>.sai</code>). Network APIs (<code>std::net</code>, WinInet, WinHTTP, sockets) are statically excluded. Media validation blocks polyglots (allowing legitimate <code>.zip</code> archives while scanning traversal paths, entry counts &le;512, and decoded bounds &le;32 MB via pure-Rust CRC32 + RFC 1951 Inflate) and validates UTF-8 RFC 8259 <code>.json</code> payloads with key lookup.
  </p>
  {ecosystem_tbl}
  {bitframe_tbl}
  {soa_code}

  <h2>18.3 Optimal End-to-End AI Engineering Loop</h2>
  <ol>
    <li><strong>Map Compactly with sc_top_runs:</strong> Run a single <code>sc_top_runs.exe --batch "W:...;; C:...;; P:...;; S:bitgame600p"</code> command during planning to audit <code>@call</code> bitframe compression, bitwise math, grid packing, and scaffolds in a fraction of normal tokens.</li>
    <li><strong>Emit Dense Opticode:</strong> Combine <code>@call(mode: bitframe, pack: bit)</code>, <code>switch @call(W)</code>/<code>@bit</code>, <code>std/bitops</code> SWAR &amp; Morton helpers, <code>|&gt;</code> chains, <code>=&gt;</code> leaf helpers, and <code>bit_bayer4</code> ordered dithering.</li>
    <li><strong>Iterate &amp; Package:</strong> Fix any 35-token <code>--diag=jsonl</code> diagnostic, compile <code>stackc build-sae</code> &amp; <code>stackc pack-sai</code>, and install cleanly via <code>sae_runner.exe</code>.</li>
  </ol>
  {callout("tip", "Companion Deep-Dive Guide for Engineers", "To understand the architectural intuition behind why stackC maximizes AI token economy, offline security, and 40/60 FPS hardware efficiency, read <code>stackC_Why_Optimal_For_AI_Guide.pdf</code>.")}
</section>
"""
