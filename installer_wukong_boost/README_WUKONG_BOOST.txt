WukongBoost v3.6.1 — Standalone Cross-PC Black Myth: Wukong Optimizer (Any 64-bit PC)
======================================================================================

New in v3.6.1 (Full Cross-Codebase Audit & Research Harvest)
------------------------------------------------------------
- Expanded GPU TFLOPs table (2080/2070/2060 Super, Max-Q, RTX Pro/Ada, Quadro RTX, Radeon VII,
  7900M/7700S/7600M/6800M/5700M, Adreno X2, Z2 Extreme).
- Injected certified E-Graph HLSL helpers (`WbFastRcp`, `WbFastRsqrt`, `WbFastSaturateFma`) into
  `WukongHyperPathMod` devkit shaders + NVAPI DRS `PS_SHADERDISKCACHE` (`0x0019_8FFF = 1`).
- Hardened XPBD/SWE HLSL shaders (`if (EI >= gTotalEdges) return;` & `max(gDamp*, 0.0)`),
  OS hygiene script `Enable-MMAgent -MemoryCompression` backup/revert (`Test-NoReparse`),
  GUI single-instance `FindWindowW` focus & RAII `BusyResetGuard`, CLI `--` flag guard,
  and ICE64 `RemoveFile` (`FileName=NULL`, `On=2`) MSI cleanup.

New in v3.6.0 (Deep Cross-PC 64-Bit Audit: Perf, HDR10/ReBAR, CUDA Safety, DevKit, WBKZ Rollback & UAC MSI)
-----------------------------------------------------------------------------------------------------------
- Critical Rendering, VRR & Backup Fixes: kept `r.OneFrameThreadLag=1` across all tiers/profiles
  (restoring Game/Render thread pipelining); fixed `DXGI_COLOR_SPACE_TYPE` HDR10 detection
  (`1|12|13|14|16`, removing SDR `10`); decoupled high-Hz VRR ceilings from `DynamicRes`
  `FrameTimeBudget` and clamped 2x Frame Gen to `display_hz`; fixed fresh-install `Engine.ini`
  backup poisoning (`skip_if_managed=true` + `PHYS_MANAGED_BEGIN`); fixed `Scalability.ini`
  inverted `r.StaticMeshLODDistanceScale` & `@Cine` `foliage.LODDistanceScale`; fixed GUS
  `Hdr=1`/`bUseHDRDisplayOutput=True` and stale 4K `ResolutionSizeX/Y` reset.
- Hardware, Storage & Solver Upgrades: real D3D12 `OPTIONS16` `GPUUploadHeapSupported` ReBAR
  probe for discrete Intel Arc; single-pass DXGI adapter+display enumeration; TDR-safe adaptive
  D3D11 Roofline occupancy; fixed AMD Strix Point vs X3D V-Cache CCD mask; `classify_gpu_tier`
  UMA `SharedSystemMemory * 3/4` fix; deterministic Balanced>Eco tie-break + cross-group VRAM
  coupling + OOM `stream_pool` shrink + hoisted `WbIngamePrefs`; VMD/RAID/UFS storage probe,
  read-only `load-bench` fallback (no buffered RAM cache poisoning); battery Reflex Mode `1`;
  `wb_write_atomic_str_core` atomic caches; Epic/WeGame `性能测试` filter & `\\?\UNC\` norm.
- CUDA, Physics, DevKit & Data Integrity: `LOAD_LIBRARY_SEARCH_SYSTEM32` for `nvcuda.dll`;
  blocking default CUDA stream + `sync()` + leak-free allocs + shared `sm_50/60/75/80` PTX
  selector; `swept_ccd_vs_tsplines` inside-tube root fix + `step_clock_240hz` NaN guard;
  `WukongHyperPathMod` `WhiteDummy` OOB black-screen fix, `Renderer/Private` include,
  `GetContents()`, UE5 velocity decode, SM6/SceneCapture guards, real
  `HyperWukongLumenZonalDenoiseCS`, Z-up smoke buoyancy & safe hair normalize; SM5.0 S^3
  `65504` clamp; NVAPI DRS `NV_INIT_LOCK` + `NV_DRS_PARTIAL`; WBKZ v2 two-phase `.wbk_prev`
  rollback, 4 GiB zip-bomb cap, long-path `MoveFileExW`, SplitMix64 Gear CDC, zero-clone LRU;
  Admin-ACL `System32\WukongBoostBak` hygiene script with MMCSS whitelist & multi-plan ASPM.
- Runtime, GUI, CLI & UAC-Compliant x64 MSI: fixed `LoadingBurst` `SetThreadSelectedCpuSets`
  clearing, `b1-Win64-Shipping.exe` PID priority, real DXGI VRAM headroom pressure, race-free
  `is_wukong_io_bursting()`, `ShellExecuteW` launch + detached Stage-2 forwarding,
  `wb_saved_dir_from_config` Defender guard, `Ctrl+C` helper restoration; GUI mixed-DPI
  monitor workarea + `AdjustWindowRectExForDpi` + worker join + `TASK_BUSY` guards; CLI
  `--pause` terminal check, `--gpu`/`--budget-mb` propagation, `--from-installer` SYSTEM skip;
  256x256 HiDPI icon; MSI `PID_WORDCOUNT=10`, `FilesInUse` (`ICE20`), `RemoveFile NULL`
  (`ICE64`), Major-Upgrade profile preservation, and ASCII-staged `makecab` build.

New in v3.5.0 (Deep Cross-PC 64-Bit Compatibility, Correctness & Installer Hardening Audit)
-------------------------------------------------------------------------------------------
- Cross-PC Hardware, Solver & UE5.0/5.1 CVar Fixes: vendor-scoped `estimate_gpu_tflops` tables
  (added RTX 5050 Laptop, Z2 Go, 8040S, 860M/840M/820M, Arc(TM) Graphics, Adreno X1-85/X1-45,
  GTX 880M/780M/680M/760M), RDNA 1 (RX 5500/5600/5700) async-compute safety, hardware-gated
  DLSS & DLSS-G (RTX 40/50 + HAGS), 8 GB UMA BIOS carve-out accounting, live DXGI VRAM budget
  fix, Steam VDF `"apps"` byte-size filter, Epic `LaunchExecutable`/localized manifest support,
  TDR-safe Roofline benchmark retries, real Wukong upscaler map (`1=DLSS, 2=FSR, 3=TSR, 4=XeSS`)
  and `Rtx`+`RtxLevel` preference sync, safe UE 5.0 synchronous physics default, and corrected
  CVar polarities (`IrradianceFormat`, `VolumetricRenderTarget.Mode`, `WPODisableDistance.LodBias`).
- INI, HDR10 & Drift Audit Hardening: borderless-safe ScRGB HDR10 (`OutputDevice=5`,
  `CompositeMode=1`), `[SystemSettings]` + `[ConsoleVariables]` deduplication, unclosed-section
  truncation fix, case-insensitive `UISettingData=` parsing, BOM-safe prefs loader, and expanded
  `audit_wukong_boost_drift` coverage.
- GPU/Physics/Data Security & Correctness: fixed SM5.0 S^3 `pow(neg, 2.0)` NaN (`dY * dY`) with
  full-array finiteness + odd-pixel darkening check; `load_sys32_strict` for `d3dcompiler_*` &
  `nvapi64.dll`; `AtomicBool` NVAPI init + DRS `SaveSettings`/error checks + `PRERENDERLIMIT_ID`;
  dynamic `.target sm_XX` CUDA XPBD PTX + `step_graph_exec` check; `HyperWukongViewExtension`
  DevKit header rename + symlink checks; hardened WBKZ v2 Zip-Slip/overflow/codec-OOM/`sync_all()`;
  `resolve_wukong_saves_dir`; atomic readonly-retry commit; PowerShell curly-quote/CRLF escaping
  in WOF, Hygiene & Defender scripts.
- Runtime, GUI, CLI & x64 MSI Hardening: throttled `is_wukong_io_bursting()`, Win11 timer-res
  power-throttling toggle, cached `pdh.dll`, DWM Independent Flip calibration guard, detached
  Stage-2 pre-warm child, UTF-8-safe GUI log truncation, busy-guard & Auto upscaler/bias slots,
  DPI workarea clamping, `--help`/`--version`/`--pause`/`--out` CLI fixes, PE `Machine==0x8664`
  check, MSI `Signature` table, downgrade guard, `BrowseDlg` indirect flags, full `ErrorDlg`
  buttons, `CancelDlg`, deferred `RestoreWukongBoostOnRemove`, and repair/install guards.

New in v3.4.0 (Quality/Perf/Optimality Fixes, Deep SW Lumen/TSR/Clouds/Sky/LOD, E-Graph & 15-Pt Doctor)
--------------------------------------------------------------------------------------------------------
- Fixed v3.3.0 Quality & Solver Regressions: `Scalability.ini` now preserves `r.Tonemapper.Sharpen`
  and flagship `200%` TSR history instead of clamping to `0`/`100%`; `solve_wukong_boost_plan_opts`
  now scales `eff_tf` by cached sustained `throttle_ratio`; `--respect-ingame` honors user `Rtx`,
  `SuperResolutionSampling`, `InsertFrame`, and `MotionBlur`; `r.DynamicRes.OperationMode` auto-
  disables at native `100%`, `Hdr4k30`, or fixed-scale runs.
- Mathematical Optimality Upgrade: headroom-aware MaxSAT target margin (`1.35x` Perf / `1.08x`
  Balanced / `1.00x` Quality) prevents scale-jump negative `dFPS`; exact non-dominated 3D Pareto
  frontier pruning (`wb_prune_pareto_3d`); dual Cost X-Ray (`explain`) reports both `Fix=` pure
  toggle cost and `Auto=` re-solved delta (`scale%`, `dFPS`, `dVRAM`, `dHV%`).
- Deep UE 5.0/5.1-Safe Quality, Performance & Anti-Stutter CVars (0 forbidden keys):
  Software Lumen (`IrradianceFormat`, `MaxFastUpdateModeAmount`, `ShortRangeAO.MaxMultibounceAlbedo`,
  `FoliageOcclusionStrength`, `RadianceCache` clipmap/grid/keep-frames, `MaxRoughnessToTraceForFoliage`,
  `ScreenSpaceReconstruction`, `TranslucencyReflections.FrontLayer.Allow`, `FarField`, `CardCaptureFactor`,
  `CardTexelDensityScale`), TSR (`ThinGeometryDetection`, `Velocity.HoleFilling`, `ExposureOffset`,
  `SeparateTranslucency`, `r.Upscale.Quality`), `r.Nanite.VSMInvalidateOnLODDelta=0`, Volumetric Clouds
  (`EmptySpaceSkipping`, step/sample caps, RT mode, filtering), `SkyAtmosphere` FastSkyLUT/small LUT,
  `VolumetricFog.Jitter=1`, `Water.SingleLayer.TiledComposite=1`, LOD/draw-distance scaling,
  `r.pso.EnableAsyncCacheConsolidation=1`, `s.AsyncLoadingUseFullTimeLimit=1`, full `Scalability.ini`
  parity across `@0..@Cine`, plus `render_lumen_cinematic` and `render_boss_clarity` live presets.
- Certified E-Graph Preflight, 15-Signal Doctor & Render Hints: `preflight` and `doctor` [15]
  surface `verify_hyperpath_egraph_kernels()`; `watch` filters `LoadingBurst` frames from
  `session_calib` and emits `WUKONG_RENDER_HINT` when GPU- or VRAM-bound.

New in v3.3.0 (Async Slow-Mo Fix, Retail Cloth/Niagara/Water/WPO, Multigrid/Sleep/Plucker & 23-File DevKit)
-----------------------------------------------------------------------------------------------------------
- Critical Async Physics & Solver Consistency Fixes: keeps `MaxPhysicsDeltaTime=0.050000`
  when `bTickPhysicsAsync=True` + `AsyncFixedTimeStepSize` (preventing 0.5x slow-motion clamping
  under DLSS-G/FSR3 Frame Gen); eliminates pre-/post-MaxSAT `chaos_async_physics` mismatch;
  sanitizes 9 stale/dangerous Chaos keys (incl. `p.Chaos.StartVDRecording`, `PushOutIterations`,
  `p.ChaosCloth.ParallelSimulation`, `p.Chaos.Solver.AsyncInterpolationMultiplier`).
- Deep UE 5.0/5.1 Retail Cloth, Rigid-Body, RBAN, Niagara GlobalSDF, Water & VSM WPO CVars:
  tier-scaled `p.ChaosCloth.Solver.NumSubsteps` (`1`/`2`/`3`) & `MaxNumIterations` (`2`/`3`/`4`),
  `AllowManifoldReuse`, `UseShockPropagation`, `Joint.UseLinearSolver`, `Deterministic=0`,
  component-space `RBAN`, `ForceParallelAnimUpdate`, `Niagara.AsyncGpuTrace.GlobalSdfEnabled`,
  `AllowAsyncTick`, `BatchGPUTickSubmit`, single-layer water prepass/refraction/VSM filtering,
  VSM WPO clipmap caching, `Scalability.ini` HairStrands/Niagara parity, and 4 new live presets
  (`physics_ch2_sand`, `physics_ch3_snow`, `physics_ch5_fire`, `physics_boss_parry`).
- Untapped Next-Gen Physics Engines Wired In: 4x4x4 Morton-23 sparse `HfBrickField` 2-level
  Red-Black Multigrid + `BalTrit64` air-skip + 35x fiber anisotropy, `XpbdWorld` 3-state
  `BalTrit64` island sleeping + `SweptTube` staff contact, zero-trig `PluckerLine3D` parry/clash
  + 8-wide AVX2+FMA `PgaMotor3D`/`ProjQuadric3D` parity, plus CUDA GPU broadphase recall &
  sparse fluid timing inside the shared non-fatal NVIDIA probe.
- Physics-Aware Runtime Governor & GUI Parity: promotes `ChaosPhysics`/`PhysicsThread` to
  `THREAD_PRIORITY_ABOVE_NORMAL` in Gameplay (auto-reverted on `LoadingBurst`/exit), emits
  `WUKONG_PHYS_HINT` on CPU-bound 1% low jitter, adds clickable `AsyncPhys`, `Cloth`,
  `Run Full Physics Suite`, and `Live Console Physics Presets` GUI buttons, and expands
  `WukongHyperPathMod` devkit to **23 files** (`HyperWukongSparseSmokeCS.usf`,
  `HyperWukongHairGroomCS.usf`, `HyperWukongPluckerParry.h`, `HyperWukongBalTritSleep.h`).

New in v3.2.0 (Deep Physics Engine, Async Chaos Fixes, SWE/Snow/CCD/Gyro & 19-File DevKit)
------------------------------------------------------------------------------------------
- Fixed UE 5.0/5.1 Async Chaos Physics & Harmonic Cadence: mutually exclusive
  `bTickPhysicsAsync=True` + `AsyncFixedTimeStepSize` + `bSubstepping=False` when async is on,
  deduplicating all 6 `PhysicsSettings` keys, stripping stale `p.AsyncInterpolationMultiplier`
  when disabled, fixing `p.Chaos.Solver.Iterations.Velocity` to use `chaos_pushout_iterations`,
  and locking `phys_harmonic_hz` to Frame-Gen `presented_fps_target` (up to 240 Hz).
- Deep Groom, Cloth, CCD, Destruction & AABB CVars + `--cloth=auto|on|off`: safe hair simulation
  substeps/iterations/single-guide culling, tight CCD bounding boxes, `BreakOnlyStrained`,
  root-proxy GC, dynamic AABB tree slack, cloth tethers, and Chapter 5/Boss-Rush cluster budgets,
  all reflected in the coupled FPS/VRAM solver and `explain` Cost X-Ray.
- Expanded Cross-Vendor SM5.0 + CPU + Optional CUDA Physics Verification: shared-device D3D11
  SM5.0 3-iter XPBD + 32x32 SWE fluid wake/ripple + 32x32 snow/sand depression + curl-wind
  foliage/shockwave shaders, analytical `HfTSplineSoA` `SweptTube` CCD + 240 Hz decoupled clock,
  PGA3D Catto 3x3 implicit gyro + `ScLERP(0.5)`, and optional non-fatal NVIDIA persistent CUDA
  Graph XPBD probe.
- Expanded Critical Thread Pinning & 19-File `WukongHyperPathMod` DevKit: pins `physicsthread`,
  `clothtask`, and `foregroundworker` alongside `gamethread`/`renderthread`/`rhithread`/
  `chaosphysics`; upgrades `HyperWukongXpbdColorCS.usf` to full 5-pass and exports SWE Fluid,
  Snow Deform, Foliage Clipmap, and Swept-CCD headers (19 files total).

New in v3.1.0 (Full ArkBoost v2.12.1 Parity + Coupled 36-Var Solver & DevKit)
------------------------------------------------------------------------------
- Truly Coupled 36-Var MaxSAT Solver & Live Cost X-Ray: all subsystem bits (Lumen, Hair, VSM,
  Fog, Nanite, Post, Physics) feed back into CVars, FPS/VRAM budgets, full-frontier 3D Pareto
  hypervolume, `explain`, and `simulate` — plus 6 chapter scene profiles (`--chapter=ch1..ch6`).
- Expanded UE 5.0/5.1-Safe CVars (~200+ CVars, 0 forbidden keys): RDG pass culling/merging,
  D3D12 command batching/discard, hardware-gated VRS Tier 2, HDR10 output, deeper SW Lumen &
  ShortRangeAO & Translucency, VSM moving-shadow & coarse-page tuning, Chaos ISPC/SIMD/RBAN/Cloth,
  GC clustering, and `[Live]`/`[Restart]` mutability tags in `diff-ini` & `live-cvars`.
- 2-Stage Non-Contending Fast Loading & Real `.utoc` Headers: blocking Stage-1 (`<=128 MiB`) +
  yielding Stage-2 background pre-warm capped to 25% live RAM and storage QD; unbuffered seq+rand
  `load-bench` + `load-profile` + `launch --no-prewarm|--wait-stage2`.
- Closed-Loop PDH GPU 3D% + Foreground-Gated DWM Telemetry: calibrates `fps_calib_factor` relative
  to `est_base_fps` only when GPU-bound (`>=70%` GPU3D).
- Shared-Device Preflight + Multi-GPU Matrix + Opt-In DevKit: runs SM5.0 S^3 OptiFlow, HyperLumen
  2.1 denoiser, and 3-iter XPBD on one shared D3D11 device; adds `multigpu-preflight`,
  `data-bench` (SHA-NI, BC7, PZR1, PTZ-LZ2), dual-codec WBKZ v2 (`MoveFileExW` atomic commit),
  strict CLI flag validation, guarded `repair-cache`, full GUI parity, and `export-devkit`.

New in v3.0.0 (ArkBoost v2.12.1 Parity + UE 5.0/5.1 Safe Deep Upgrade)
----------------------------------------------------------------------
- 36-Variable Coupled Weighted MaxSAT Solver: scales [33..100%] (native/DLAA unlock on flagship
  RTX 4090/5090), upscaler sweet-spot snapping, 4-state 3D Pareto frontier, Ultrawide aspect,
  Desktop VRAM reserve, CPU-bound free GPU quality reinvestment, and self-healing b1.log parser.
- Profiles, Quality Bias, Frame Gen & Conditional Full RT: `--profile=standard|boss-rush|scenic|path-tracing`,
  `--bias=balanced|quality|perf`, `--fg=auto|off|dlss-g|fsr3|dual`, `--rt=off|low|medium|high`
  (Full RT controlled safely via GameUserSettings `Rtx`, while preserving UE 5.0 19-key Engine.ini blocklist).
- Fast Loading, WBKZ v2 Save Backups & Reversible Scripts: IO Dispatcher + `.utoc` header scan +
  persisted unbuffered `load-bench`, parallel launch-while-prewarming, FastCDC + PTZ-LZ2 + SHA-256
  deduplicated save backups (`backup-saves` / `restore-saves`), reversible WOF (`compact.exe /u /exe`)
  and OS Memory/ASPM/MMCSS hygiene scripts, plus `-Revert` Defender exclusion script.
- Cross-Vendor 64-Bit Physics Suite & Windows CPU Sets: live D3D11 SM5.0 3-iter persistent `gLambda`
  XPBD + ZCBF verifier, Morton-23 exact broadphase, PGA3D Catto 3x3 implicit gyro, combined
  OptiFlow + Physics pre-flight, soft Windows CPU Sets (auto-clearing process + thread pins on
  `LoadingBurst`), and closed-loop DWM `cFrame` telemetry (`session_calib_cache.txt v=2`).
- Hardened Security, GUI, Doctor & MSI: `LOAD_LIBRARY_SEARCH_SYSTEM32` DLL loading, 14-signal
  Doctor with Win11 Defender ACL handling, async worker-thread GUI (`IsDialogMessageW`, `WM_DPICHANGED`,
  `diff-ini`, `explain`, `simulate`, `dx-prefs`), static-CRT `release-max` MSI default with
  per-user `SetPerUserInstallDir` + `SetTargetPath` + 9-row `Error` table.

Highlights from v2.3.0 (Deep Bug & Optimization Audit)
------------------------------------------------------
- Fair MaxSAT Solver & Grounded UE5 VRAM Model: removed `idx==0` bounds asymmetry and replaced
  overestimated VRAM heuristic with exact pool/RT/VSM/atlas accounting so 6 GB GPUs (e.g. RTX 4050)
  pick optimal scales without falling through to clamps; `4K30 HDR TV` reports `30.00 Hz`.
- Clock-Ramp Roofline Warm-Up & Error-Safe Timestamp Queries: wakes idle P8 dGPU clocks before
  sizing passes and fixes `wait_query_u64` error handling; UMA `NON_LOCAL` live VRAM fallback
  without disturbing discrete Intel Arc ReBAR detection.
- Quote/Tuple-Safe `UISettingData` & Complete `Hdr4k30` GUS Sync: stops malformed tuples from
  swallowing adjacent keys, escapes `\` and `"`, syncs `LastUserConfirmedDesiredScreen*`, sets
  `ResolutionSizeX/Y=3840x2160` + `bUseHDRDisplayOutput=True` + `("Hdr","1")` in 4K30 mode, and
  switches drift detection to active non-comment line matching.
- Full Per-Monitor DPI v2 GUI Re-Layout, Audit Cache & GPU/Display Cycling: `WM_DPICHANGED`
  dynamically re-lays out all buttons and fonts; cached host audit makes tab/upscaler switches
  instant; interactive GPU & Display selector buttons right on the dashboard.
- Faster, Safer Runtime, Opt, CLI & MSI Upgrades: heap-allocated NVAPI structs, multi-pixel
  `S^3` shader execution proof, collision-proof cache backup dirs, deduplicated shader-first
  pre-warming, on-demand 1 ms timer & real `dt_secs` in `watch`, space-separated CLI flag support
  with numeric validation, and `AppSearch`/`RegLocator` major-upgrade GUI shutdown before
  `InstallValidate`.

Highlights from v2.2.0 (Deep Compatibility Audit & Static-CRT Release)
-------------------------------------------------------------
- Standalone Static-CRT Binary (`+crt-static`): zero VC++ Redistributable (`VCRUNTIME140.dll`)
  required on bare Windows 8.1 / 10 / 11 PCs; enforced by MSI PE import-table verification.
- Strict UE5.0 Power-of-2 Lumen CVars: `DownsampleFactor` in {16,32,64} & `AtlasSize` in
  {1024,2048,4096} across every GPU tier, Roofline class, and `Scalability.ini` preset.
- UTF-16 LE/BE + BOM-less INI Reader, Quote-Aware `UISettingData` Parser & Byte-Preserving
  Atomic Restore (preserves audio/device strings with parentheses and original file encoding).
- Full Handheld/APU/ARM64/Virtual-Adapter Support: detects carved-VRAM AMD 780M/890M/8060S/Z1/Z2,
  Intel Arc 130T/140T/140V, and Snapdragon Adreno; filters Parsec/WARP/DisplayLink virtual GPUs;
  HDR10 FP16@100% history guard; 30/40/50 Hz TV & Deck auto-cap; `d3dcompiler` 47->46->43 fallback.
- Enhanced Discovery & Console-Free DPI-Safe GUI: `SHGetKnownFolderPath` LocalAppData fallback,
  legacy Steam VDF + `appmanifest_2358720.acf`, WeGame registry scan, `--config-dir`/`--game-dir`
  CLI overrides, UTF-8 BOM Defender script, `FreeConsole()` on launch & taskbar-safe work-area fit.

Highlights from v2.1.0
-----------------------------------------------------------
- Real Black Myth: Wukong `GameUserSettings.ini` Patching: targets `[/Script/GSGameSettings.GSGameUserSettings]`,
  `UISettingData=(...)` in place, 12 `[ScalabilityGroups]` keys, `[RayTracing]`, and `[GSRenderSetting]`.
- Hardware-Timestamped Dual-Axis D3D11 Roofline Benchmark (`roofline` / `bench-gpu`): 8-accumulator
  bounded FMA + zero-barrier SRV->UAV streaming BW (128 MiB on >=4 GB GPUs), `v=2` multi-GPU cache.
- Fixed AMD 3D V-Cache `CACHE_RELATIONSHIP` GroupMask offset (40..48), `OnceLock` DLL handle caching,
  NvAPI negative LOD bias (`Allow`), Reflex/Low-Latency deconfliction, `WM_CLOSE`+Wait MSI upgrades
  (moved before `InstallValidate`), bounded 64 KiB storage entropy reads, and GUI upscaler selector.

Highlights from v2.0.0
---------------------------------------------------------
- Dual-Axis D3D11 SM5.0 Roofline Benchmark (`roofline` / `bench-gpu`): 3-sample trimmed
  median FP32 Compute (TFLOPs) AND Streaming VRAM/UMA Bandwidth (GB/s, 32 MiB triad
  working set), cached in `%LOCALAPPDATA%\WukongBoost\roofline_cache.txt`.
- Continuous Roofline + Exact 3D Pareto Hypervolume Solver (`profile-diff`): eliminates
  hard tier cliffs, adapts automatically for Bandwidth-Bound vs Compute-Bound GPUs, and
  reports exact 3D Pareto HV gain over stock Wukong.
- Sharper UE5.0 Visual Quality & Anti-Ghosting: `r.ViewTextureMipBias.Offset` +
  `Quantization=1024`, FPS-matched TSR flicker periods (2 at 30-40 FPS, 3 at 60+),
  `SpatialFilterProbes=1`, Roofline-scaled Lumen Lighting/Radiosity update factors, and
  tiered `HairStrands.Visibility.MSAA.SamplePerPixel` (1/2/4) + SkyLighting samples.
- Windows 11 EcoQoS Anti-Throttling (`SetProcessInformation`): disables power throttling
  on Wukong while throttling benign helpers (`SearchIndexer`/`TiWorker`) + mid-session
  dynamic LoadingBurst cache pre-warming.
- 10-Signal System Doctor (`doctor`), reversible PSO cache repair (`repair-cache [--apply]`),
  isolated app-only NVIDIA NVAPI DRS (`nv-drs`, never touches Base profile), and
  cross-vendor SM5.0 S^3 live clarity verification (`live --verify`, 0 ms on Tier 0/1).

CLI Usage
---------
  wukong_boost [--gui]                                Launch native DPI-scaled dashboard
  wukong_boost roofline | bench-gpu [--gpu=N]         3-sample compute + bandwidth calibration
  wukong_boost doctor [--mode=...]                    10-signal health & safety check
  wukong_boost profile-diff [--mode=...]              Stock vs Boosted + 3D Pareto HV gain
  wukong_boost repair-cache [--apply]                 Dry-run / reversible PSO cache reset
  wukong_boost nv-drs [--mode=...]                    Isolated app-only NVIDIA DRS profile
  wukong_boost live [--verify]                        Verify SM5.0 S^3 clarity (0 ms Tier 0/1)
  wukong_boost audit | solve | apply | guard | restore | gpu-pref | export-report
  wukong_boost prewarm | watch | launch | storage-audit | defender-script

Install Modes
-------------
  Per-machine (Admin):          msiexec /i wukong_boost.msi
  Per-user (no Admin required): msiexec /i wukong_boost.msi ALLUSERS=2 MSIINSTALLPERUSER=1

License: MIT (part of the stackC project)
