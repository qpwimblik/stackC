"""Chapters 13 and 14 of the stackC AI Programming Manual."""
from __future__ import annotations

from .styles_and_svgs import (
    callout,
    code_block,
    diagram_box,
    svg_cpu_gpu_gfx_pipeline,
    table,
)


def render_ch13() -> str:
    gfx_types = table(
        ["Prefix", "Type", "Size", "Swizzles &amp; Operators", "AI Graphics Role"],
        [
            ["<code>p_</code>", "<code>vec2</code>", "16 B", "<code>.x .y .xy .yx .rg</code>, <code>vec2(s)</code>, <code>+=</code>", "2D coordinates, UVs, SDF probes, segments."],
            ["<code>w_</code>", "<code>vec3</code>", "32 B", "<code>.x .y .z .xy .xz .yz .rgb .bgr</code>, <code>vec3(s)</code>, <code>+=</code>", "3D positions, rays, normals, linear RGB light."],
            ["<code>v_</code>", "<code>vec4</code>", "32 B", "<code>.x .y .z .w .xy .xz .xyz .rgb</code>, <code>vec4(w,a)</code>, <code>+=</code>", "4-lane SIMD, NURBS weights, homogeneous coords."],
            ["<code>q_</code>", "<code>quat</code>", "32 B", "<code>.x .y .z .w .xyz</code>", "Gimbal-free 3D rotations &amp; spherical <code>quat_slerp</code>."],
            ["<code>c_</code>", "<code>rgba</code>", "32 B", "<code>.r .g .b .a .rgb .bgr</code>", "Frame-ready linear RGBA colors for <code>g_*</code>."],
            ["<code>g_</code>", "<code>img</code>", "16+4WH", "<code>.width .height .set .get .save_bmp</code>", "2D RGBA framebuffer stored directly on <code>@mem</code>/<code>@stack</code>."],
        ],
    )

    math_builtins = table(
        ["Domain", "Built-in Intrinsics (VM + Rust Native + WGSL)", "Typical Use"],
        [
            ["FMA &amp; Branchless", "<code>fma(a,b,c)</code>, <code>select(cond,a,b)</code>, <code>?:</code>, <code>clamp</code>, <code>saturate</code>", "1-cycle hardware FMA &amp; divergence-free MUX"],
            ["Interpolation", "<code>mix(a,b,t)</code>, <code>step(e,x)</code>, <code>smoothstep(a,b,x)</code>, <code>fract</code>", "Anti-aliased SDF edges &amp; shader masks"],
            ["Transcendental", "<code>sin cos tan asin acos atan2 exp log pow sqrt rsqrt</code>", "Trigonometry, reciprocal sqrt, specular lobes"],
            ["Vector &amp; Ray", "<code>dot cross length distance normalize reflect refract</code>", "Raymarching, finite-diff normals, reflections"],
            ["Compression &amp; Noise", "<code>bit_and/or/xor/shl/shr</code>, <code>pack_q16/unpack_q16_*</code>, <code>pack_q10/unpack_q10</code>, <code>oct_encode/decode</code>, <code>hash1</code>, <code>noise2/3</code>, <code>fbm2/3</code>, <code>list_sum/dot</code>", "Q10/Q16 mesh compression, octahedral normals, fBm terrain"],
            ["4&times;4 Matrices &amp; Quat", "<code>mat4_identity/mul/mul_vec/perspective/lookat</code>, <code>quat*</code>", "MVP camera transforms &amp; smooth 3D rotation"],
        ],
    )

    stdlib_tbl = table(
        ["Module", "Exported Components", "Primary Domain"],
        [
            ["<code>std/math</code>", "<code>abs clamp lerp fma sqrt pow exp sin cos log deg2rad rad2deg remap hash12 noise2d fbm2d</code>", "Scalar math &amp; procedural 2D noise"],
            ["<code>std/linalg</code>", "<code>vec2_rot vec3_project barycentric2d mvp_matrix transform_point orbit_camera quat_from_euler</code>", "Camera orbits, Euler-to-quat, barycentrics, MVP"],
            ["<code>std/gfx2d</code>", "<code>sd_circle sd_box sd_segment smin aa_fill aa_stroke blend_over tonemap_gamma</code>", "Anti-aliased 2D SDF primitives &amp; Porter-Duff"],
            ["<code>std/gfx3d</code>", "<code>sd_sphere sd_box3d sd_torus sd_plane op_smooth_union fresnel_schlick ggx_ndf pbr_shade aces_tonemap</code>", "3D signed distance fields &amp; PBR"],
            ["<code>std/nurbs</code>", "<code>nurbs_basis_deg2 nurbs_basis_deg3 nurbs_eval_curve nurbs_eval_tangent nurbs_eval_patch_list nurbs_patch_normal nurbs_circle_cp nurbs_tess_curve</code>", "Exact rational NURBS curves &amp; 4&times;4 bicubic patches"],
            ["<code>std/tspline</code>", "8 hull/basis fns + <code>tspline_surface_patch tspline_surface_normal tspline_subdiv_steps tspline_pack_cp tspline_unpack_pos</code>", "T-spline local knot blending, subdiv &amp; Q10 packing"],
            ["<code>std/compress</code>", "<code>quant_pack_vec3 quant_unpack_vec3 normal_pack_i32 normal_unpack_i32 delta_* rle_* proc_terrain_sample proc_palette_cos compress_ratio_bytes</code>", "Bit-packed geometry/normals, delta/RLE &amp; palettes"],
            ["<code>std/engine3d</code>", "<code>cam_ray aabb_intersect sphere_intersect tri_intersect frustum_cull_sphere project_screen tri_edge_fn pbr_ibl_lit lod_select</code>", "Ray/AABB/tri intersections, culling, IBL PBR &amp; LOD"],
        ],
        allow_break=True,
    )

    raster_snippet = code_block(
        """include "std/linalg" as la;

q_rot = quat_slerp(la.quat_from_euler(in 0.2, in 0.1, in 0.0),
                   la.quat_from_euler(in 0.9, in 0.35, in 0.15), 0.65);
w_eye = la.orbit_camera(in 0.55, in 0.35, in 3.2);
m_view = mat4_lookat(w_eye, vec3(0.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));
m_proj = mat4_perspective(1.0472, i_w / i_h, 0.1, 50.0);
m_mvp = la.mvp_matrix(in mat4_identity(), in m_view, in m_proj);
w_ndc = la.transform_point(in m_mvp, in quat_rotate(q_rot, vec3(0.0, 1.0, 0.0)));
w_bary = la.barycentric2d(in vec2(i_x + 0.5, i_y + 0.5), in p_a, in p_b, in p_c);""",
        title="13.1 Pure-stackC Quaternion + MVP Projection + Barycentric 3D Math (0 External Crates)",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 13</div>
    <h1 class="chapter-title">Strong Math, Linear Algebra &amp; Pure-stackC 2D/3D Graphics</h1>
  </div>

  <p>
    An AI agent writing real-time 2D canvases or 3D engines needs dense mathematical primitives without importing external dependencies or overflowing heap allocators. <strong>stackC</strong> builds first-class vector, quaternion, 4&times;4 matrix, and RGBA framebuffer types directly into its lexer, static stack verifier, multi-core VM, native Rust codegen, and WGSL emitter.
  </p>

  <h2>13.1 Dedicated Math &amp; Graphics Preset Labels</h2>
  {gfx_types}

  <h2>13.2 Hardware-Mapped Math &amp; Transform Builtins</h2>
  {math_builtins}

  <h2>13.3 Procedural Noise, Linear Algebra, 2D SDF &amp; 3D PBR Standard Libraries</h2>
  {stdlib_tbl}
  {raster_snippet}
  {callout("tip", "Static @mem Sizing for Framebuffers (g_*)", "A <code>160&times;120</code> RGBA framebuffer consumes <code>16 + 160&times;120&times;4 = 76,816 B</code> on <code>@mem</code>. Always declare <code>@mem(256KB);</code> or higher before calling <code>g_fb = img(160, 120);</code> and reclaim it with <code>clear g_fb;</code> once saved via <code>g_fb.save_bmp(\"out.bmp\")</code>.")}
</section>
"""


def render_ch14() -> str:
    gpu_table = table(
        ["Directive / Feature", "Compile-Time Verification", "CPU &amp; GPU Execution Effect"],
        [
            ["<code>@gpu(wx, wy)</code>", "Marks <code>functio</code> as 2D SIMT compute kernel", "Emits <code>@compute @workgroup_size(wx, wy, 1)</code> in WGSL; tracks <code>gpu_kernels</code>."],
            ["<code>@shared(SIZE)</code>", "Statically enforces <code>E_SHARED_OVF</code>", "Emits <code>var&lt;workgroup&gt;</code> in WGSL &amp; proofs on-chip workgroup SRAM budget."],
            ["<code>@target(gpu_wgsl)</code>", "Tracks SIMD/FMA ops &amp; branch divergence", "Triggers <code>W_WARP_DIVERGE</code> on dynamic <code>if</code>/<code>while</code>; enforces <code>warp_eff</code>."],
            ["<code>dispatch(k, W, H, ...)</code>", "Verifies kernel signature &amp; 0-lock safety", "Runs lock-free row-banded threads on CPU via <code>std::thread::scope</code>."],
        ],
    )

    kernel_code = code_block(
        """@gpu(8, 8) @shared(1KB) @target(gpu_wgsl) @budget(mem: 8KB, cache: 1KB, call: 1KB)
functio render_3d(in i_gx, in i_gy, in i_w, in i_h, out g_fb) -> void {
  w_sky_zenith @shared = vec3(0.09, 0.20, 0.48);
  p_uv = vec2((2.0 * i_gx - i_w) / i_h, 1.0 - 2.0 * i_gy / i_h);
  w_rd = normalize(vec3(p_uv.x, p_uv.y - 0.16, -1.75));
  f_hit = step(f_d, 0.025) * step(f_t, 12.0);
  w_pbr = gfx3d.pbr_shade(in w_n, in -w_rd, in w_l, in w_alb, in f_r, in f_m);
  c_out = gfx3d.aces_tonemap(in mix(w_sky_zenith, w_pbr, f_hit));
  g_fb.set(i_gx, i_gy, c_out);
}""",
        title="14.1 Branchless @gpu Kernel (warp_eff = 1.00, Zero Locks, Emits WGSL & Native Thread Bands)",
    )

    cli_cmds = code_block(
        """stackc.exe run examples\\08_gfx2d_sdf_canvas.sc --diag=jsonl --profile
stackc.exe run examples\\09_gfx3d_raymarch_pbr.sc --diag=jsonl --profile
stackc.exe emit-wgsl examples\\09_gfx3d_raymarch_pbr.sc -o shader.wgsl
stackc.exe build examples\\09_gfx3d_raymarch_pbr.sc -o raymarch3d.exe
stackc.exe run examples\\10_gfx3d_raster_math.sc --diag=line
stackide.exe examples\\09_gfx3d_raymarch_pbr.sc""",
        title="14.2 Graphics, WGSL Compute & Native Build Commands",
        lang="text",
    )

    opt_table = table(
        ["Pass 4.5 Transform", "Rule &amp; Scope", "Emitted Telemetry Field"],
        [
            ["Constant &amp; Select Folding", "Folds literal arithmetic, booleans, double negations &amp; <code>select(true/false)</code>", "<code>opt_folded</code>"],
            ["Strength Reduction", "<code>pow(x,2)->x*x</code>, <code>pow(x,0.5)->sqrt(x)</code>, <code>1/sqrt->rsqrt</code>, arbitrary <code>x/C</code> reciprocal", "<code>opt_strength_red</code>"],
            ["Hardware FMA Fusion", "Rewrites scalar and <code>vec*scalar</code> <code>a*b+c</code> into <code>fma(a,b,c)</code> / <code>mul_add</code>", "<code>opt_fma_fused</code>"],
            ["Dead Code Elimination", "Prunes unreachable statements after <code>return</code> &amp; unpicked functions", "<code>opt_dce_stmts</code>"],
            ["Native Rust + LTO", "Adds <code>#[inline(always)]</code> leaf hints + <code>-C opt-level=3 -C lto=thin</code>", "<code>pruned_fns</code>"],
        ],
    )

    bootstrap_cmds = code_block(
        """powershell -ExecutionPolicy Bypass -File .\\bootstrap.ps1
# Stage 0 (cargo) -> Stage 1 (stackc_stage1.exe)
# Stage 1 -> Stage 2 (.\\stackc.exe, self-hosted)
# Stage 1 emit-rs == Stage 2 emit-rs (SHA-256 bit-identical fixed point)
.\\stackc.exe build selfhost\\stackide_self.sc -o .\\stackide.exe
.\\stackide.exe --smoke-test""",
        title="14.3 3-Stage Self-Hosting Bootstrap (stackc.exe & stackide.exe)",
        lang="powershell",
    )

    return f"""
<section class="chapter">
  <div class="chapter-banner">
    <div class="chapter-num">Chapter 14</div>
    <h1 class="chapter-title">CPU SIMD/FMA &amp; GPU Compute (@gpu, @shared, dispatch, WGSL)</h1>
  </div>

  <p>
    To give an AI maximum hardware leverage from a single source file, <code>stackC</code> bridges multi-core CPU SIMD/FMA execution and WebGPU compute shaders (<code>emit-wgsl</code>). Every branch inside a <code>@gpu</code> kernel lowers your reported <code>warp_eff</code> metric via <code>W_WARP_DIVERGE</code>—guiding the agent to replace branching with branchless <code>select()</code>, <code>step()</code>, <code>smoothstep()</code>, and <code>fma()</code> instructions.
  </p>

  {diagram_box(svg_cpu_gpu_gfx_pipeline(), "Figure 14.1", "Unified stackC execution pipeline: strongly typed 2D/3D math compiles to lock-free CPU row-banded threads, native Rust executables, WGSL @compute shaders, BMP files, and the live IDE Framebuffer tab.")}

  <h2>14.1 GPU Directives &amp; Lock-Free 2D Kernel Dispatch</h2>
  {gpu_table}
  {kernel_code}

  <h2>14.2 Live Framebuffer &amp; Telemetry in stackide.exe</h2>
  <p>
    In the native Win32 IDE (<code>stackide.exe</code>), press <strong>Run F6</strong> on any graphics example and switch to the <strong>Framebuffer</strong> tab to inspect the rendered RGBA image directly via hardware GDI <code>StretchDIBits</code>. Click <strong>WGSL</strong> in the toolbar to inspect the generated <code>@compute</code> shader alongside real-time <code>gpu_kernels</code>, <code>simd_ops</code>, <code>fma_ops</code>, and <code>warp_eff</code> readouts.
  </p>
  {cli_cmds}

  <h2>14.3 Pass 4.5 Optimizing Compiler &amp; Self-Hosted Toolchain</h2>
  <p>
    Both the compiler (<code>selfhost/stackc_self.sc</code>) and the native Win32 Desktop IDE (<code>selfhost/stackide_self.sc</code>) are written in pure <strong>stackC</strong> and compiled by <code>stackc.exe</code> itself through a 3-stage bootstrap fixed-point pipeline with zero external Cargo dependencies.
  </p>
  {opt_table}
  {bootstrap_cmds}
  {callout("important", "Closed-Loop AI Optimization Target", "For GPU &amp; SIMD kernels, aim for <code>\"ok\":true</code>, <code>\"locks\":0</code>, <code>\"warp_eff\":1.0</code>, and nonzero <code>\"fma_ops\"</code> in <code>--diag=jsonl</code> output before emitting <code>emit-wgsl</code> or compiling natively with <code>stackc.exe build</code>.")}
</section>
"""
