HyperUnreal v3.3.2 — UE 5.0-5.7+ Compatibility Edition (AMD & NVIDIA, x64)
===========================================================================

New in v3.3.2 (Comprehensive Compatibility, Multi-Platform & Bug-Fix Audit)
---------------------------------------------------------------------------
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
