"""Cover page, Executive Roadmap, and Part I (Chapters 1-3) of the Human Guide."""
from __future__ import annotations

from .guide_styles import (
    callout,
    code_block,
    diagram_box,
    kpi_strip,
    side_by_side,
    svg_llm_bottlenecks,
    svg_local_attention_prefixes,
    svg_multistack_vs_heap,
    table,
)


def render_guide_cover_and_toc() -> str:
    theses = [
        (
            "1. Co-Designed for Token Prediction",
            "LLMs emit tokens left-to-right under finite attention. stackC puts types inside prefixes (w_pos, i_count), puts components at the bottom, and uses |>, ?:, => to cut syntax noise ~40-55%.",
            "",
        ),
        (
            "2. Static Proofs Beat Runtime Crutches",
            "An AI should never guess if memory fits or threads race. stackC computes exact @mem, @cache, @call, and @stack peaks plus lock-free disjointness mathematically before code ever runs.",
            "teal",
        ),
        (
            "3. Zero-Guess Hardware Leverage",
            "Terse high-level math like 1/sqrt(x) or x/7.0 lowers automatically to rsqrt, reciprocal multiply, FMA3 mul_add, AVX2 native binaries, and divergence-free WGSL shaders.",
            "sky",
        ),
        (
            "4. 35-Token Repair Loops & Proof of Trust",
            "Compiler errors arrive as compact JSONL with exact byte deficits and machine fix keys, while a 3-stage SHA-256 self-hosted bootstrap proves stackc.exe reproduces itself bit-for-bit.",
            "amber",
        ),
    ]
    cards = "".join(
        f'<div class="thesis-card {cls}">'
        f'<div class="thesis-title">{t}</div>'
        f'<p class="thesis-desc">{d}</p>'
        f'</div>'
        for t, d, cls in theses
    )

    cover = f"""
<section class="cover-page">
  <div>
    <div class="cover-band">
      <div class="cover-kicker">Deep Architectural &amp; Systems Guide • For Software &amp; AI Engineers</div>
      <h1 class="cover-title">Why <span class="accent">stackC</span> Is Optimal for AI Programming</h1>
      <p class="cover-subtitle">
        Every mainstream programming language—C, C++, Rust, Python, C#—was shaped around human fingers on a keyboard and general-purpose OS heaps. This book explains, from transformer token mechanics down to L1 cache lines, offline <code>.SAE/.SAI</code> delivery, and <code>sc_top_runs</code> AI multi-run planning, how <strong>stackC (v4.0)</strong> co-designs language, runtime, and packaging specifically so an AI writes less, breaks less, fixes faster, and ships safe bare-metal apps.
      </p>
      <div class="cover-pills">
        <span class="cover-pill">Token-Dense Grammar</span>
        <span class="cover-pill">Named @stack + reflect GC</span>
        <span class="cover-pill">Offline .SAE / .SAI + JSON/ZIP</span>
        <span class="cover-pill">sc_top_runs Batch AI</span>
        <span class="cover-pill">Zero-Tear 40/60 FPS 3D</span>
        <span class="cover-pill">SHA-256 Self-Hosted</span>
      </div>
    </div>

    <div class="thesis-grid">
      {cards}
    </div>
  </div>

  <div class="cover-footer">
    <div>
      <strong>Intended Reader:</strong> Engineers with a solid grasp of LLMs and programming languages<br/>
      <strong>Companion Spec:</strong> <code>stackC_AI_Manual.pdf</code> (Edition 4.0 Language Reference)
    </div>
    <div style="text-align:right;">
      <strong>Document ID:</strong> STACKC-HUMAN-GUIDE-4.0<br/>
      <strong>Scope:</strong> Verified Benchmarks, Offline Suite &amp; AI Tooling
    </div>
  </div>
</section>
"""

    roadmap = [
        ("Part I • Foundations of AI Token & Memory Fit", "", ""),
        ("Chapter 1", "How LLMs Actually Write Code & Where Normal Languages Fight Them", "Autoregressive attention limits, boilerplate tax, and why human ergonomics hurt AI output."),
        ("Chapter 2", "Packing Meaning Into Every Token: Prefixes & Compact Syntax", "Self-typing prefixes (i_..g_), |>, ?:, =>, multi-init, splats, and extended swizzles."),
        ("Chapter 3", "Ending the #1 AI Bug Class: Named @stack Arenas & region {} Auto-Wipe", "Eliminating heap fragmentation, lifetime puzzles, and leaks with O(1) deterministic arenas."),
        ("Part II • Hardware Locality, Zero-Lock Concurrency & Scale", "", ""),
        ("Chapter 4", "Teaching AI to Respect Silicon: The @cache Window & pipe()", "Why L1 cache dominates speed and how pin/prefetch/pipe make cache misses visible at compile time."),
        ("Chapter 5", "Concurrency Without Deadlocks: functio Contracts & par DAGs", "Replacing Mutex/Arc guesswork with compile-time disjointness proofs (locks: 0)."),
        ("Chapter 6", "Scaling Multi-File AI Codebases: .rc Units, build-lib & Pruning", "Splitting large projects cleanly across .rc modules and tree-shaking dead code from I-Cache."),
        ("Part III • Optimizing Codegen, Hard Workloads & Self-Hosting Proof", "", ""),
        ("Chapter 7", "Why Short AI Code Runs at Bare-Metal Speed", "Strength reduction (pow/rsqrt/reciprocals), vector FMA fusion, Rust LTO, and WGSL shaders."),
        ("Chapter 8", "Built for Hard Math: NURBS, T-Splines, Compression & 3D Engines", "How parametric splines + Q10/octahedral packing + fBm achieve 1000x compression at 60 FPS."),
        ("Chapter 9", "Turning 900-Token Guesswork Into a 35-Token Control Loop", "Why JSONL telemetry + machine fix keys beat human compiler essays inside agent loops."),
        ("Chapter 10", "Trusting the Toolchain: 3-Stage Self-Hosting, Tradeoffs & Mental Model", "SHA-256 bit-identity of stackc.exe & stackide.exe, honest limits, and how to review AI code."),
    ]

    rows = []
    for ch, title, sub in roadmap:
        if not sub:
            rows.append(f'<li class="toc-item" style="background:#eef2ff;border-bottom:1.5px solid #6366f1;"><span class="toc-name" style="color:#3730a3;font-size:9.3pt;">{ch}</span></li>')
        else:
            rows.append(
                f'<li class="toc-item">'
                f'<span class="toc-ch">{ch}</span>'
                f'<span class="toc-name">{title}<span class="toc-sub">{sub}</span></span>'
                f'</li>'
            )

    toc = f"""
<section class="toc-page">
  <h1 class="toc-title">Reader's Roadmap &amp; Key Verified Metrics</h1>
  <p>
    You do not need compiler-theory PhD jargon to follow this guide. If you understand two core facts—first, that an AI predicts one token at a time inside a limited attention window, and second, that modern CPUs/GPUs spend far more time waiting on RAM and locks than on math—every design choice in <strong>stackC</strong> clicks immediately.
  </p>
  {kpi_strip([
      ("40-55%", "Fewer AI Output Tokens"),
      ("0 Locks", "Proven Parallel Race Freedom"),
      ("10-13 ms", "1280x720 Hoverkart Frame Time"),
      ("2 / 2", "SHA-256 Bit-Identical Stages"),
  ])}
  <ul class="toc-list">{"".join(rows)}</ul>
  {callout("takeaway", "Core Thesis in One Sentence", "Legacy languages ask an AI to satisfy human syntax rituals and guess invisible hardware limits; <strong>stackC</strong> encodes types, lifetimes, cache placement, and thread safety directly into short, local syntactic invariants that the compiler proves mathematically and lowers to bare-metal code.")}
</section>
"""
    return cover + toc


def render_h_ch1() -> str:
    friction_tbl = table(
        ["Task Needed by Code", "What an LLM Must Do in C++ / Rust", "Why LLMs Struggle There", "How stackC Solves It"],
        [
            ["Track variable type", "Remember declaration 200 lines earlier or infer <code>auto</code>/traits.", "Attention weakens over distance; type drift causes cascading errors.", "Type is encoded in the first 2 characters (<code>w_vel</code>, <code>i_idx</code>, <code>l_pts</code>)."],
            ["Avoid memory leaks", "Write <code>free()</code>, smart pointers, or lifetime annotations (<code>&apos;a</code>).", "Multi-file lifetimes create non-local compiler puzzles.", "Zero heap: named <code>@stack</code> + <code>region &#123;&#125;</code> wipe all scratch in O(1)."],
            ["Safe multi-threading", "Wrap shared state in <code>Arc&lt;Mutex&lt;T&gt;&gt;</code>; lock in consistent order.", "Subtle deadlocks and data races pass syntax checks silently.", "<code>functio</code> parameters declare <code>in/out/reduce</code>; compiler proves <code>locks:0</code>."],
            ["Import helper libs", "Include giant headers/crates or remember exact imports upfront.", "Left-to-right emission forces guessing imports before writing the body.", "<code>@components</code> sits at the bottom and prunes unused functions cleanly."],
            ["Fix compile errors", "Parse 300-1,500 tokens of formatted prose and ASCII art.", "Floods the context window; model patches symptoms instead of root cause.", "<code>--diag=jsonl</code> returns ~35 tokens with exact byte <code>need/cap</code> and <code>fix</code> key."],
        ],
        allow_break=True,
    )

    return f"""
<section class="chapter">
  <span class="part-tag">Part I • Foundations of AI Token &amp; Memory Fit</span>
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 1</div>
    <h1 class="chapter-title">How LLMs Actually Write Code &amp; Where Normal Languages Fight Them</h1>
  </div>

  <p>
    To appreciate why <strong>stackC</strong> was invented, look closely at the two constraints that govern every coding AI—whether a massive frontier reasoning model or a fast local 7B loop agent:
  </p>
  <ol>
    <li><strong>Left-to-right token generation:</strong> An AI cannot scroll up to edit line 3 while emitting line 90 inside a single completion pass. Every token it writes becomes immutable history that shapes the next token.</li>
    <li><strong>Token &amp; iteration cost:</strong> Output tokens are the slow, expensive half of inference. Every forced type keyword, closing brace, lifetime sigil, header list, and verbose compiler error multiplies latency and failure probability.</li>
  </ol>

  <p>
    Human languages were optimized for a completely different brain. Humans use IDEs with jump-to-definition, hover type tooltips, and visual debuggers. A human does not care that writing <code>std::shared_ptr&lt;std::vector&lt;glm::vec3&gt;&gt;</code> costs 15 tokens or that a Rust borrow-checker error spans 40 lines—because humans skim visually and click around. An AI cannot skim; it digests every character serially as tokens.
  </p>

  {diagram_box(svg_llm_bottlenecks(), "Figure 1.1", "Comparing the agent coding loop: conventional systems languages lose tokens on ceremony and multi-page error logs, whereas stackC pairs terse, locally checkable syntax with static proofs and 35-token JSONL feedback.")}

  <h2>1.1 Five Structural Friction Points Eliminated by Design</h2>
  {friction_tbl}

  <h2>1.2 Fewer Degrees of Freedom = Higher First-Pass Accuracy</h2>
  <p>
    In C++, there are ten incompatible ways to pass an array, allocate temporary memory, or launch threads. That flexibility spreads an LLM's probability distribution thin: slightly inconsistent idioms across lines 10 and 80 break compilation or hide UB. <strong>stackC</strong> narrows the grammar to one canonical, hardware-honest idiom per concept—an unambiguous <code>LL(2)</code> surface where high code density and static verifiability reinforce each other instead of fighting.
  </p>

  {callout("hood", "Under the Hood: Language + Compiler Co-Design", "Most 'AI coding tools' bolt an LLM prompt onto C++ or Python. stackC changes the contract at the language boundary itself: the lexer, parser, 6-pass static verifier, optimizer, and runtime share exact knowledge of stack capacities, cache tiles, lock-free DAGs, and SIMD lanes.")}
</section>
"""


def render_h_ch2() -> str:
    cmp_bad = code_block(
        """// C++/Rust-style ceremony (many tokens)
let mut a: f64 = 3.0;
let mut b: f64 = 4.0;
let pipe = clamp_u(sq_add(a, b));
let sel = if pipe > 10.0 { a + 1.0 }
          else { b - 1.0 };
let v = Vec3::new(1.5, 1.5, 1.5)
      + Vec3::new(0.4, -0.3, 0.5);
let xz = Vec2::new(v.x, v.z);""",
        title="Verbose Imperative Code (~82 tokens)",
        lang="rust",
    )
    cmp_good = code_block(
        """// stackC v3.0 (dense, typed by prefix)
f_a, f_b = 3.0, 4.0;
f_pipe = f_a |> sq_add(f_b) |> clamp_u;
f_sel = f_pipe > 10.0 ? (f_a + 1.0)
                      : (f_b - 1.0);
w_v = vec3(1.5) + vec3(0.4, -0.3, 0.5);
p_xz = w_v.xz;""",
        title="stackC Compact Equivalent (~45 tokens)",
        lang="stackc",
    )

    prefix_tbl = table(
        ["Prefix", "Type &amp; Alignment", "Why AI Agents Love It"],
        [
            ["<code>i_</code> / <code>u_</code>", "<code>i64</code> / <code>u64</code> (8 B)", "Loop indices, bitmasks, packed Q10/Q16 codes are unambiguous scalars."],
            ["<code>f_</code> / <code>b_</code>", "<code>f64</code> / <code>bool</code> (8 B)", "Distinguishes float math (auto-promotes ints cleanly) from flags."],
            ["<code>p_</code> / <code>w_</code> / <code>v_</code>", "<code>vec2</code> / <code>vec3</code> / <code>vec4</code>", "Dimensions (2D UV vs 3D world vs 4D homogeneous) are visible at every use site."],
            ["<code>q_</code> / <code>c_</code>", "<code>quat</code> / <code>rgba</code> (32 B)", "Never confuses a rotation quaternion with a linear pixel color."],
            ["<code>l_</code> / <code>m_</code> / <code>g_</code>", "<code>list</code> / <code>mat</code> / <code>img</code>", "Stack collections and framebuffers carry explicit byte bounds (<code>l_buf[128]</code>)."],
        ],
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 2</div>
    <h1 class="chapter-title">Packing Meaning Into Every Token: Prefixes &amp; Compact Syntax</h1>
  </div>

  <p>
    Information theory gives a simple metric for an AI language: <strong>useful semantics delivered per generated token</strong>. If two tokens carry the work of six—and simultaneously make local type errors impossible—the LLM writes programs in nearly half the tokens with dramatically fewer silent type mismatches.
  </p>

  {diagram_box(svg_local_attention_prefixes(), "Figure 2.1", "Preset prefixes keep the variable's exact type and byte footprint visible inside a 1-token local window, defeating long-range attention decay.")}

  <h2>2.1 Why Preset Prefixes Beat Separate Type Declarations</h2>
  <p>
    In Python, an LLM writes concise code—until line 140 crashes at runtime because a variable held a list instead of a 3D vector. In C++ or Rust, the compiler catches the bug, but only after forcing explicit type annotations. <strong>stackC</strong> gets the best of both worlds by unifying the variable name and static type into a 2-character prefix (or optional <code>x: f64</code> override when explicitly needed):
  </p>
  {prefix_tbl}

  <h2>2.2 Five v3.0 Shorthands Built Specifically for Token Economy</h2>
  <ul>
    <li><strong>Pipeline Operator (<code>|&gt;</code>):</strong> Instead of nesting <code>d(c(b(a, k), m))</code> inside-out (which forces an LLM to predict the outermost wrapper before emitting the inner input!), <code>a |&gt; b(k) |&gt; c(m) |&gt; d</code> follows exact top-to-bottom thought order.</li>
    <li><strong>Branchless Ternary (<code>?:</code>):</strong> Compiles directly to hardware conditional select (<code>sc_select</code> / WGSL <code>select</code>) instead of verbose 4-line <code>if/else</code> blocks, keeping GPU warp efficiency at <code>1.00</code>.</li>
    <li><strong>Expression-Bodied Helpers (<code>=&gt;</code>):</strong> One-line math helpers like <code>fn sq(in f_x) -&gt; f64 =&gt; f_x * f_x;</code> save braces and <code>return</code> keywords on every small utility function.</li>
    <li><strong>Comma Multi-Init &amp; Broadcast:</strong> <code>f_a, f_b, f_c = 1.0, 2.0, 3.0;</code> or broadcast <code>f_x, f_y = 0.0;</code> eliminates repetitive setup lines.</li>
    <li><strong>Single-Arg Splats &amp; Extended Swizzles:</strong> <code>vec3(1.5)</code>, <code>vec3(p_uv, 0.0)</code>, and <code>w_p.xz</code> / <code>w_col.bgr</code> match HLSL/GLSL/WGSL intuition without conversion boilerplate.</li>
  </ul>

  {side_by_side("Conventional Verbose Emission", cmp_bad, "stackC v3.0 Token-Compact Code", cmp_good)}

  {callout("takeaway", "Key Takeaway", "Compactness in stackC never means cryptic Perl-style symbols or dynamic guesswork. Every shorthand lowers deterministically in the parser to strongly typed SSA expressions.")}
</section>
"""


def render_h_ch3() -> str:
    arena_code = code_block(
        """@stack geom(4MB, cache: 16KB);   // Static splines/meshes
@stack frame(8MB);               // Pixel framebuffer target
@stack scratch(1MB);             // Temporary per-pass buffers

fn render_step() -> void {
  l_cps[128] @stack(geom) = [];
  region @stack(scratch) {       // Auto-wipes on '}'
    l_tmp_pts[64] = [];
    // ... compute pass ...
  }
  clear @stack(scratch);         // O(1) total arena reset
  g_fb @stack(frame) = img(480, 270);
}""",
        title="Deterministic Memory Separation Across Named @stack Arenas",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 3</div>
    <h1 class="chapter-title">Ending the #1 AI Bug Class: Named @stack Arenas &amp; region {{}}</h1>
  </div>

  <p>
    Ask any systems engineer what breaks AI-generated C, C++, or Rust first on non-trivial programs: <strong>memory lifetime management</strong>. Either the AI forgets to free heap memory, creates dangling references, stalls real-time frame rates with stop-the-world GC pauses, or stalls for 5 repair turns fighting borrow-checker lifetime errors across struct boundaries.
  </p>

  <p>
    <strong>stackC</strong> removes the general-purpose runtime heap altogether. In exchange, it gives the AI something simpler, faster, and mathematically provable: <strong>named, statically bounded memory stacks</strong> paired with <strong>automatic scratch regions</strong>.
  </p>

  {diagram_box(svg_multistack_vs_heap(), "Figure 3.1", "Conventional heaps mix every object lifetime into one fragmented pool. stackC isolates data lifetimes into named @stack arenas and keeps return addresses on an untouchable @call stack.")}

  <h2>3.1 Three Distinct Stack Mechanisms Working Together</h2>
  <ol>
    <li><strong>Unified Data Stack (<code>@mem</code>) + Isolated Call Stack (<code>@call</code>):</strong> Local arrays/lists live on <code>@mem</code>, while function return frames live separately on <code>@call</code>. Even a bug in array math cannot smash return addresses, and recursion depth is statically bounded by <code>@max_depth(K)</code>.</li>
    <li><strong>Multiple Named Stacks (<code>@stack name(SIZE);</code>):</strong> Instead of cramming geometry, pixel framebuffers, and temporary encoder buffers into one giant bucket, an AI binds each domain to its own arena (e.g., <code>@stack(geom)</code>, <code>@stack(frame)</code>, <code>@stack(scratch)</code>). Clearing <code>@stack(scratch)</code> resets that whole arena in O(1) without disturbing <code>geom</code> or <code>frame</code>.</li>
    <li><strong>Automatic <code>region &#123; ... &#125;</code> &amp; Controlled <code>clear</code>:</strong> Inside a <code>region</code>, temporary buffers live via bump allocation and vanish cleanly at <code>&#125;</code>. Sequential regions share watermarks, and <code>clear</code> can reset variables, wildcards, or slices explicitly.</li>
    <li><strong>Optional Per-Stack Auto-GC + Flat Dynamic Reflection (<code>gc: auto | reflect</code>):</strong> Need automatic reclamation on a temporary pool without stop-the-world pauses? Mark that stack <code>@stack pool(2KB, gc: auto);</code> (or <code>gc: reflect</code>). The verifier proves last-use liveness statically and drops dead buffers right after their final use, while <code>typeof</code>, <code>sizeof</code>, <code>stack_of</code>, and <code>reflect_stack_*</code> read flat stack descriptors in ~2 ns—while manual <code>gc: off</code> stacks incur literally zero runtime GC instructions.</li>
  </ol>

  {arena_code}

  {callout("hood", "Why This Turns Lifetimes Into Simple Arithmetic", "When an AI accidentally returns a temporary list from a region (E_REGION_ESCAPE) or allocates 512 KB into a 256 KB arena (E_STACK_OVF), the compiler catches it statically at Pass 3 with exact byte numbers—never as a mysterious segfault two hours later.")}
</section>
"""
