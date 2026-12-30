# HyperUnreal v4.0.1 (HyperPath): Analytic-First Global Illumination, Disentangled Pyramidal Optical Flow, Demodulated Temporal Super Resolution, and Toolchain Acceleration for Unreal Engine 5

**Author:** Quoss Pliagiaous Wimblik  
**Date:** December 30, 2026  
**License:** MIT  
**Repository:** https://github.com/qpwimblik/stackC (commit `439369b`)  
**Companion Paper:** RustBoost v2.0 — https://doi.org/10.5281/zenodo.25766101  

---

## Abstract

We present **HyperUnreal v4.0.1 (`HyperPath`)**, an open-source, zero-external-crate Unreal Engine 5.0–5.7+ research prototype and developer toolchain comprising an 8,814-line Rust host utility (`hyper_unreal.exe`, CLI + Per-Monitor DPI v2 Win32 GUI) and a 22-file compile-ready UE5 C++/RDG/SM6 HLSL plugin (`HyperUnrealBoost`). HyperUnreal targets three coupled bottlenecks on consumer and workstation AMD/NVIDIA GPUs:

1. **Software Lumen ray-marching cost and secondary-ray divergence**, addressed via closed-form projective quadric and tapered swept-tube capsule intersection, sound 2-symbol affine-arithmetic tile culling, conservative ray bounding-cone rejection, direction-first 6D Plücker–Morton-23 ray sorting, and 1-SPP analytic light transport (Kulla–Conty multi-scatter GGX, 4D Zonal-Harmonic + Glome $S^3$ bounce probes, curvature-driven SSS, Beer–Lambert confocal caustics, $S^3$ Hopf thin-film iridescence, and Marschner fiber sheen).
2. **Temporal upscaling ghosting and specular shimmer**, addressed via **HyperOptiFlow 2.0** (3-level cross-vendor SM6 LDS Census+SAD pyramid, ±28 px/frame search, disentangled virtual-image reflection flow), **`HuReservoirGI`** (Jacobian-clamped RIS/MIS spatiotemporal reuse with 5-tier adaptive VRRT up to 2× supersampling), and demodulated **HyperTSR 6.0** (unit 4D $S^3$ stereographic lift, ZCBF firefly/dark-hole barriers, 2×2 structure-tensor anisotropic EWA, zero-multiply steerable ternary micro-SR, 1-step iterative back-projection, and full-res albedo re-multiplication).
3. **UE5 build, DDC, and packaging friction**, addressed via schema-valid UBT/UBA XML merging, Zen/Local DDC relocation, last-key-wins reversible INI tuning, a 2-phase Compile-vs-PIE governor, a certified E-Graph HLSL/C++ superoptimizer, a `CsvProfiler` stutter classifier, a PSO kit, and IoStore/Oodle packaging hygiene.

All five `HyperPath` SM6 compute shaders pass live `dxc.exe -WX -O3` compilation in both standalone register and UE5 RDG `HU_UE_SHADER_PARAMS` modes, all six plugin headers pass live MSVC `cl.exe /W4 /WX` builds across C++20/AVX2, C++17, and `PLATFORM_WINDOWS=0` (exact swept-capsule HLSL/C++ parity residual `0.00e+00`), and **20/20** unit tests pass with zero warnings.

**Keywords:** Unreal Engine 5, Lumen, Temporal Super Resolution, Optical Flow, Real-Time Ray Tracing, HLSL SM6, Reservoir GI, Render Dependency Graph, UBT, Zen DDC

---

## 1. Introduction & Research Scope

This technical note deliberately separates *mathematically and compiler-verified artifacts* from *full-scene runtime profiling*. Every shader, header, algebraic identity, and host-side config merger described here is implemented in the public repository, compiled warning-free with live `dxc.exe` (SM6) and MSVC `cl.exe` (C++17/20), and covered by automated unit and invariant tests. We do **not** claim synthetic in-game FPS gains here; full-scene UE5 GPU profiler (`stat gpu` / Unreal Insights) captures on standard reference projects (*City Sample*, *Lyra*) are explicitly left as an open community benchmark step.

## 2. Architecture & Pareto Operating-Point Solver

The host utility spans 8,814 lines of zero-dependency Rust (`src/hyper_unreal_{core,compat,tsr,lumen,path,dev,pkg,gui}.rs` and `src/bin/hyper_unreal.rs`). `solve_hyperpath_plan_for` evaluates discrete candidates across internal resolution scale `{50, 58, 67, 75}%`, probe downsample `{16, 32}`, lighting mode `{0, 1, 2}` (when hardware RT is enabled), pyramid depth `{2, 3}`, and reservoir temporal cap `{8, 12, 16}`, pruning candidates exceeding `vram_ratio > 0.94` and maximizing:

$$S = w_{\text{vis}} V(s, p_{ds}, l_m, M, P) + w_{\text{fps}} \frac{\min(1.25, T_{\text{budget}} / T_{\text{est}})}{1.25} + w_{\text{vram}} \operatorname{clamp}(1 - R_{\text{vram}}, 0, 1)$$

Preset weights: `quality (0.62, 0.22, 0.16)`, `balanced (0.46, 0.34, 0.20)`, `perf (0.30, 0.50, 0.20)`, `ultra (0.20, 0.60, 0.20)`.

## 3. Analytic-First Geometry, Culling & Ray Coherence

- **Projective Quadrics (`HuIntersectProjQuadric`, `HuQuadricNormal`):** Solves $p^\top A p + 2B^\top p + C = 0$ analytically with normal $\operatorname{normalize}(Ap + B)$, replacing 32–64 SDF marching steps.
- **Tapered Swept-Tube Capsules (`HuIntersectSweptTubeCapsule`):** Solves the exact tangent-cone quadratic $d_2\|p(t)\|^2 - (p(t)\cdot v)^2 + 2r_a r_r (p(t)\cdot v) - r_a^2 m_0 = 0$ with $v = b - a$, $r_r = r_a - r_b$, $m_0 = \|v\|^2$, $d_2 = m_0 - r_r^2$, outward normal $\operatorname{normalize}(d_2 p(t) - y v)$, and $C^1$ rounded spherical endcaps. HLSL/C++ parity residual: `0.00e+00`.
- **Sound 2-Symbol Affine Arithmetic (`HuAffineF32`, `HuAffineQuadricTileCull`)** & **Bounding-Cone Rejection (`HuRayBoundingConeReject`):** Conservative zero-false-reject pre-culling.
- **6D Plücker–Morton-23 Sorting (`HuPluckerMorton23Key`) & Morton-30 Radiance Hash (`HuMorton23RadianceHash`):** 3-bit roughness tier packed above 23-bit interleaved Morton code using non-truncating 7-bit direction-first coordinates `((d & 0xF) << 3) | (m & 0x7)`.

## 4. Zero-Variance 1-SPP Light Transport & `HuReservoirGI`

- `HuKullaContyGgxMultiScatter` (energy scale clamped to `[1.0, 1.48]`)
- `Hu4dZonalBounceProbe` (`L0`, `Up/Dn`, dominant `GlomeDir` with zero `+Y` bias)
- `HuCurvatureToksvigRoughness`, `HuCurvatureSssPreint`, `HuBeerLambertCaustic` (`<= 0.90`), `HuHopfS3Iridescence` (`650/532/460 nm`), `HuMarschnerFiberLobe` (`p in [2, 96]`)
- `HuReservoirGI` RIS/MIS merge gated on `flowConf > 0.15` with clamped Jacobian $J \in [0, 8]$ and `std::isfinite`-guarded `HyperPathBudgetGovernor`.

## 5. HyperOptiFlow 2.0 & Demodulated HyperTSR 6.0

- **Pyramid & Reflection Flow:** `HuOptiFlowDownsample2xCS`, `HuOptiFlowPyramidLevelCS` (`gsPyrPrev[24][24]`, `gsPyrCurr[18][18]`, balanced-ternary Census + SAD, ±28 px/frame, forward-backward Gaussian confidence), and `HuDisentangledReflFlowCS` emitting disentangled virtual-image reflection vectors and **5-tier adaptive VRRT (`0..4`, `4 = 2x` supersampling)**.
- **Demodulated Resolve (`HuHyperTsr6ResolveCS`):** 4-tap clamped bilinear motion-compensated history fetch (`HuLoadBilinearClamped`), unit 4D $S^3$ inverse stereographic color lift $\phi(c) = (2c/(\|c\|^2+1), (\|c\|^2-1)/(\|c\|^2+1))$, SFB-J ZCBF barrier, 2×2 structure-tensor anisotropic EWA (`HuStructureTensorEwa3x3`), zero-multiply steerable ternary micro-SR (`HuSteerableW158A8MicroSr`), 1-step IBP (`HuIbpBackProjectStep`), and full-res albedo re-multiplication.

## 6. UE 5.0–5.7+ RDG Plugin & Host Toolchain

Exports 22 compile-ready files under `Plugins/HyperUnrealBoost/` (including `FSceneViewExtensionBase` with `Version.h` & UE 5.1+ `DataDrivenShaderPlatformInfo.h`, dual-mode `#ifdef HU_UE_SHADER_PARAMS` with `int2`/`FIntPoint` dims, `"Renderer"` module dep, `IsValid()` & `IsRunningCommandlet()` guards, and C++17/20 headers `Math.h`, `XPBD.h`, `AudioDSP.h`, `ItSec.h`, `RayOpt.h`, `Path.h`). Host CLI/GUI provides schema-valid UBT/UBA `BuildConfiguration.xml` merging, `[Zen.AutoLaunch]` / DDC relocation, end-of-section last-key-wins INI tuning with clean restore, 2-phase Compile-vs-PIE governor, E-Graph HLSL/C++ superoptimizer, `CsvProfiler` stutter classifier, PSO precaching kit, and IoStore/Oodle Kraken packaging hygiene.

## 7. Verification Summary (Commit `439369b`)

| Verification Target | Tool / Configuration | Result |
| :--- | :--- | :--- |
| Rust host & solver unit suite | `cargo test` (`hyper_unreal_*`) | **20 / 20 passed** (0 warnings) |
| SM6 Compute Shaders (standalone) | `dxc.exe -T cs_6_0 -WX -O3` | **5 / 5 passed** |
| SM6 Compute Shaders (UE5 RDG mode) | `dxc.exe -T cs_6_0 -WX -O3 -DHU_UE_SHADER_PARAMS=1` | **5 / 5 passed** |
| C++ plugin headers & math parity | MSVC `cl.exe /W4 /WX /std:c++20 /arch:AVX2` | **Passed** (residual `0.00e+00`) |
| C++17 & non-Windows portability | MSVC `cl.exe /W4 /WX` (`/std:c++17`, `/DPLATFORM_WINDOWS=0`) | **Passed** |
| Workspace static & perf audit | `clippy::perf/correctness/suspicious` + `sc_top_runs` | **0 warnings**; `ARCH 100/100`; `DEEP_BUG_HUNT open=0` |
| MSI Packaging | `hyper_unreal.msi` (v4.0.1, x64, `Upgrade.Attributes=768`) | **655,360 B** |

### Limitations & Call for Community Benchmarks

In-engine UE5 GPU profiler (`stat gpu` / Unreal Insights) captures on standard reference projects (*City Sample*, *Lyra*) are the primary open evaluation step. `HuBeerLambertCaustic` and `Hu4dZonalBounceProbe` intentionally trade full multi-bounce path-traced accuracy for deterministic 1-SPP stability. The host CLI targets Windows x64, while the exported C++ headers build cleanly with `PLATFORM_WINDOWS=0`.

## 8. References

1. Wimblik, Q. P. (2026). *RustBoost v2.0*. Zenodo. `10.5281/zenodo.25766101`.
2. Wright, D., Narkowicz, K., & Patrick, K. (2022). *Lumen: Real-Time Global Illumination in Unreal Engine 5*. SIGGRAPH 2022.
3. Karis, B., Stubbe, R., & Wihlidal, G. (2021). *A Deep Dive into Nanite Virtualized Geometry*. SIGGRAPH 2021.
4. Kulla, C., & Conty, A. (2017). *Revisiting Physically Based Shading at Imageworks*. SIGGRAPH 2017.
5. Bitterli, B. et al. (2020). *Spatiotemporal Reservoir Resampling (ReSTIR)*. ACM TOG 39(4).
6. Ouyang, Y. et al. (2021). *ReSTIR GI: Path Resampling for Real-Time Path Tracing*. CGF 40(8).
7. Marschner, S. R. et al. (2003). *Light Scattering from Human Hair Fibers*. ACM TOG 22(3).
8. Toksvig, M. (2005). *Mipmapping Normal Maps*. JGT 10(3).
9. Willsey, M. et al. (2021). *egg: Fast and Extensible Equality Saturation*. POPL 2021.
