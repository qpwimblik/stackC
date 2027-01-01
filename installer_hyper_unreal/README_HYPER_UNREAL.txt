HyperUnreal v4.1.0 (HyperPath) — UE 5.0-5.7+ Compatibility Edition (AMD & NVIDIA, x64)
======================================================================================

New in v4.1.0 (Full Cross-Codebase Audit & MSI Hardening)
---------------------------------------------------------
- Tightened `async_compute` gating across NVIDIA, AMD, Intel, and portable profiles
- Added `SYSTEM` / `\systemprofile` safety guard on `--from-installer`
- Hardened MSI: `FindRelatedProducts@100 < LaunchConditions@200`, `VersionNT64 >= 603`,
  `NOT NEWER_VERSION_FOUND`, `FilesInUse` dialog, ICE64 `RemoveFile NULL`, `NOT Installed`
  post-install CA guard, and `-BuildProfile release-max` static-CRT default

New in v4.0.1 (Deep Compatibility & Bug-Fix Audit)
--------------------------------------------------
- INI/XML/Backup correctness:
  * End-of-section INI insertion so HyperUnreal CVars win UE5 last-key-wins precedence (zero duplicate headers)
  * Section-scoped `ini_has_key_in_section` ignoring comments & spaces around `=`
  * Fixed `restore_project_configs` typo (`&s6` -> `&s7`) that previously left `hyperpath` block in place
  * `apply-hyperpath` cleanly replaces any superseded `lumen` managed block
  * `merge_ubt_xml_preserving_siblings` cleanly strips UBA tags when re-run without `--uba`
  * `apply_ubt_boost` skips `.bak` creation on already-managed XML; `apply_zen_ddc_config` trims trailing `/` & quotes spaced `DataPath`
  * Deterministic symlink-safe `.uproject` discovery & `%ProgramFiles%` LLVM/Epic Games detection
- HLSL / Geometry / Motion compensation fixes:
  * Fixed exact tangent-cone quadratic & outward normal in `HuIntersectSweptTubeCapsule` (HLSL & C++ parity)
  * Added 4-tap clamped bilinear motion-compensated history fetch + `reflConf` wiring in `HuHyperTsr6ResolveCS`
  * Dual-mode UE5 RDG shader params (`HU_UE_SHADER_PARAMS=1`) + standalone DXC SM6 registers, `int2` dims, and safe clamp max bounds
- UE 5.0-5.7+ C++ plugin compatibility:
  * Added `"Renderer"` dep to `Build.cs`, `Version.h` / `DataDrivenShaderPlatformInfo.h` (UE 5.1+), `PostProcessInputs.h`, `Engine/Engine.h`, `IsValid()` shader guards, `IsRunningCommandlet()` guard, and missing `CVarHuReservoirCap`
  * Exposed `FHuOptiFlowDownsample2xCS` & `FHuDisentangledReflFlowCS` with minimal per-shader `FParameters`
  * Zero `+Y` bias in `ZonalBounceProbe4D::DomDir`, `std::isfinite` guards in `HyperPathBudgetGovernor`/`ReservoirGI`, and bounds guards in `XpbdSolveDistance`
  * `install_plugin_to_project` checks `Plugins` array scope only; `export_ue5_plugin` uses Perforce-safe `write_text_checked`
- Auditor & GUI fixes:
  * Path-boundary heavy header matching (`MyEngine.h` no longer false-positives), float `% 3.5` skipped in `opt-hlsl`, `WM_COMMAND` notification filtering, CRLF normalization, and surfaced restore errors

Previous v4.0.0 Highlights (HyperPath: HyperLumen 2.0 + HyperOptiFlow 2.0 + HyperTSR 6.0 + RDG)
----------------------------------------------------------------------------------
- Analytic C^2 geometry & pre-culling (Shaders/Private/HyperUnrealPath.ush):
  * HuRayBoundingConeReject (conservative O(1) zero-false-reject cone culling)
  * HuIntersectSweptTubeCapsule (closed-form tapered swept-tube/capsule hits, zero marching)
- Zero-variance 1-SPP analytic light transport:
  * Kulla-Conty multi-scatter GGX energy compensation
  * 4D Zonal-Harmonic + Glome S^3 multi-bounce irradiance probes (Hu4dZonalBounceProbe)
  * Curvature-driven pre-integrated Skin/Foliage/Porcelain SSS
  * Beer-Lambert absorption + bounded 1-SPP confocal caustics
  * S^3 Hopf thin-film iridescence & Marschner anisotropic hair/fiber sheen
- OptiFlow-guided spatiotemporal reservoir path reuse (HuReservoirGI):
  * Unbiased RIS/MIS merge with Jacobian validation, disocclusion gating & 5-tier adaptive VRRT (0..4, 4=2x SS)
- HyperOptiFlow 2.0 (3-level coarse-to-fine SM6 LDS pyramid, +-28 px/frame cross-vendor) +
  disentangled specular/reflection virtual-image flow (HuOptiFlowDownsample2xCS, HuOptiFlowPyramidLevelCS, HuDisentangledReflFlowCS)
- Demodulated HyperTSR 6.0 (HuHyperTsr6ResolveCS):
  * Separate diffuse irradiance + specular radiance accumulation, 2x2 Structure-Tensor Anisotropic EWA,
    0-mul steerable W1.58A8 micro-SR, 1-step Iterative Back-Projection (IBP), full-res albedo re-multiplication
- Real UE5 RDG & FSceneViewExtensionBase plugin wiring (22 compile-ready files exported):
  * HyperUnrealViewExtension.h/.cpp, HyperUnrealOptiFlowPyramid.usf, HyperUnrealTSR6.usf, HyperUnrealPath.h
  * New BlueprintPure nodes: ComputeAdaptiveVrrtTier, RayBoundingConeReject
- New Pareto operating-point solver, CLI commands & GUI button:
  * `hyperpath-solve [--preset=...] [--hw-rt|--sw-lumen]`
  * `apply-hyperpath <project_dir> [--preset=...] [--hw-rt|--sw-lumen]`
  * Dashboard `Apply HyperPath` button (with zero-duplicate INI merge & clean restore)

Previous v3.3.2 Highlights (Comprehensive Compatibility, Multi-Platform & Bug-Fix Audit)
----------------------------------------------------------------------------------------
- Multi-drive/non-C: discovery: ProgramData/ProgramFiles(x86) env vars, KitsRoot10 registry fallback,
  and GetLogicalDrives+DRIVE_FIXED filtering (no network/SMB drive stalls)
- Accurate .uproject parsing: bounded Plugins array slice (no Modules leak), Engine/Build/Build.version
  fallback for GitHub source-build GUIDs, empty `{}` JSON comma safety, and auto re-enable of disabled plugin entries
- Installed & source UE5 DDC relocation: quoted paths with spaces + [Zen.AutoLaunch],
  [DerivedDataBackendGraph], and [InstalledDerivedDataBackendGraph]
- Order-independent zero-duplicate TSR/Lumen INI merging (both apply-tsr->apply-lumen and apply-lumen->apply-tsr)
- Cross-platform C++ plugin headers: PLATFORM_WINDOWS=0 guard in HyperUnrealItSec.h, NaN/zero-dt guards in
  HyperUnrealXPBD.h & HyperUnrealAudioDSP.h, bAllowLTCG+IsMSVC() in Shipping *.Target.cs snippet
- HLSL/Ray-Opt accuracy: non-convex parabolic sub-pixel guard + photometric scene-cut confidence gate in
  HyperOptiFlow, full Morton-30 radiance probe hashing (zero wrap/even-cell collisions), VRAM-tiered Lumen lighting modes
- Native UE5 -PGOProfile/-PGOOptimize flags, ProxyCreationDelayStrategy=1 + safe PSO script, quote-aware
  CsvProfiler parsing, EditorActive governor core-restore phase, and cached CreateDXGIFactory1
- Full DPI-scaled Win32 dashboard (Segoe UI/Consolas, CoUninitialize, 512 KiB log limit, quoted paths,
  and 18 buttons including Optimize Pkg & Defender Script)

Previous v3.3.1 Highlights (Deep Audit, GPU/HLSL & Math Optimality Release)
---------------------------------------------------------------------------
- Fixed HuLiftS3 to true unit 4D S^3 stereographic lift (eliminates dark/shadow shimmer in HyperTSR 5.0)
- Upgraded HuOptiFlowBidirectionalCS to true gsPrevLuma[24][24] LDS tile reuse (eliminates redundant global VRAM loads),
  illumination-invariant 8-neighbor balanced-ternary Census + SAD cost, 3x3 backward patch consistency probe,
  and full 4-tier VRRT rate output (0..3)
- Fixed HyperTsrCatmullRom5Tap linear HDR clamping (preserves specular highlights > 1.0)
- Fixed HuPluckerMorton23Key & C++ PluckerMorton23Key to non-truncating 7-bit direction-first parity (4-bit dir MSB | 3-bit moment LSB)
- Fixed PgaMotor3D TransformPointByMotor (full M[7] dual translation), Study orthogonalization in SclerpPgaMotor,
  and added MakePgaMotorRotTrans helper
- Eliminated duplicate INI keys when both apply-tsr and apply-lumen run on the same project
- Added UTF-8 BOM stripping & E-Graph memoization to opt-hlsl, OnceLock SetProcessInformation caching in governor,
  symlink/junction-safe directory walkers, and HyperLumen/plugin status checks in doctor

Previous v3.3.0 Highlights (HyperLumen + HyperOptiFlow + HyperTSR 5.0)
----------------------------------------------------------------------
- HyperLumen analytic-first RT/GI evolution (Shaders/Private/HyperUnrealLumen.ush, SM6 HLSL):
  * Closed-form ProjQuadric3D ray intersection & analytic normals (replaces 32-64 SDF steps)
  * Sound AffineF32 conservative tile culling (zero false rejects)
  * 6D Plucker + Morton-23 secondary ray sort key & O(1) spatial radiance probe cache hash
  * Curvature Toksvig specular AA, conformal 4D Glome S^3 indirect bounce & 1-SPP confocal caustics
  * BalTrit64-style VRRT rate classifier driven by optical-flow disocclusion
- HyperOptiFlow bidirectional SM6 async-compute optical flow (Shaders/Private/HyperUnrealOptiFlow.ush):
  * Cooperative 18x18 groupshared luma tile + balanced-ternary 24-tap Census descriptor
  * Forward-backward disocclusion confidence & optional RTX NVOF 4x4 flow seeding
  * HyperTSR 5.0 dual-motion fusion (geom vs optical flow), SFB-J ZCBF firefly/dark-hole suppression,
    linear-light chroma-invariant micro-clarity, and bit-exact static-HUD lock
  * Half-rate warped Lumen GI radiance reuse helper
- Zero-dep C++17/20 HyperUnrealRayOpt.h header + Blueprint Library nodes (PluckerMorton23Key, ComputeVrrtRate)
- HyperUnrealBoost v3.3 plugin now exports 16 compile-ready files (DXC SM6 ps_6_0/cs_6_0 -WX + MSVC /W4 /WX verified)
- New CLI commands & GUI button: `lumen-solve`, `apply-lumen <project_dir> [--preset=...] [--hw-rt|--sw-lumen]`,
  and reversible `lumen` managed block stripping in `restore-project`

Previous v3.2.0 Highlights
--------------------------
- Schema-valid UE 5.0-5.7+ BuildConfiguration.xml merger (preserves WindowsPlatform, --uba for UE 5.5+)
- Modern UE 5.4-5.7+ ZenLocal + FileSystem DDC relocation ([Zen.AutoLaunch] + [DerivedDataBackendGraph])
- Accurate Oodle IoStore packaging INI keys & UE 5.3-5.7+ TSR / PSO Precaching CVars
- Read-only/Perforce-checked writes, vswhere -prerelease, MSVC toolset detection, UE_ROOT/UE_6. discovery
- Live Governor keeps zenserver.exe responsive; Per-Monitor DPI v2 native Win32 dashboard

Install Modes
-------------
  Per-machine (default, Admin): msiexec /i hyper_unreal.msi
  Per-user (no Admin required): msiexec /i hyper_unreal.msi ALLUSERS=2 MSIINSTALLPERUSER=1

License: MIT (part of the stackC project)
