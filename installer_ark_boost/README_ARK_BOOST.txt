ArkBoost v2.13.0 — Universal ARK: Survival Ascended (UE 5.5) Optimizer
=====================================================================

New in v2.13.0 (Acyclic Modular Split + Full WukongBoost v3.6.0 Parity Audit)
- Modularized core & INI engine into strictly acyclic modules (`ark_boost_types`,
  `ark_boost_probe`, `ark_boost_solver`, `ark_boost_report`, `ark_boost_ini`,
  `ark_boost_runtime`, `ark_boost_winrt`), all `fan_out <= 4`, `cycles = 0`.
- Ported WukongBoost v3.6.0 fixes: single-pass DXGI adapter+display probe & `!rebar_likely`,
  UMA `((shared*3)/4).max(vram)`, expanded GPU TFLOPs/async-compute/DLSS guards,
  `r.OneFrameThreadLag=1`, VRR/FG-decoupled `DynamicRes`, post-clamp OOM `stream_pool` trim,
  `NV_INIT_LOCK` + full exe DRS lookup + runtime battery + skip `SaveSettings` on `ok_n==0`,
  `SetConsoleCtrlHandler` clean watch exit, `System32\ArkBoostBak` + `Test-NoReparse` +
  runtime battery hygiene script, 4 GiB archive cap + `.ark_prev` atomic rollback, FastCDC 64B
  warmup, WOF `-Revert` `$skipMask` guard, HLSL `max(gDamp*, 0.0)`, `ide_win32` DPI v2,
  GUI `IS_CLOSING` + `WORKER_HANDLE` join, and CLI `--` flag rejection.

New in v2.12.1 (64-Bit Cross-PC Deep Audit + Physics Suite + Static MSI Default)
- Physics CLI & controls: `--physics=auto|compact|balanced|high|ultra`, `--async-physics=auto|on|off`,
  and zero-restart live console strip `--preset=physics_combat` (alias `physics`).
- 17-file ARK DevKit `HyperPhysics` export: UE 5.5 Z-up `HyperXpbdColorCS.usf` (with `ResetLambdaCS`
  and `StructuredBuffer<FXpbdEdge>`), Lax-Friedrichs `HyperSweFluidCS.usf`, Z-up `XY`
  `HyperFoliageClipmapCS.usf`, `HyperXpbdPhysics.h`, `HyperPga3DMotor.h` (Catto 3x3 implicit Euler
  gyroscopic stability), and `HyperMorton23Broadphase.h`.
- Cross-PC deep audit fixes: 3-iteration persistent `gLambda` D3D11 SM5.0 XPBD+ZCBF verification,
  `LOAD_LIBRARY_SEARCH_SYSTEM32` loader hardening, multi-group (`>64T`) L3 V-Cache detection with
  8-byte aligned `ERROR_INSUFFICIENT_BUFFER` retry, Win11 non-admin Defender ACL `[INFO]` handling,
  D3D11 microbench OOM fallback, and MSI default `BuildProfile = 'release-max'` with static CRT check.
- Live telemetry fixes: DWM_TIMING_INFO now reads live cFrame@56 (resets on Alt-Tab)
  instead of always-zero hwnd=NULL cFrameDisplayed@124; PDH GPU 3D checks CStatus<=1,
  buffer bounds, prime-then-collect, retries PDH_MORE_DATA once, and closes leaked queries.
- Fixed UE 5.5 CVar names: removed bogus `r.` prefix on `D3D12.ResidencyManagement`,
  `D3D12.AdjustTexturePoolSizeBasedOnBudget`, `D3D12.TexturePoolOnlyAccountStreamableTexture`;
  fixed `cave` live console preset to `r.LumenScene.Radiosity.UpdateFactor`.
- Solver & parity fixes: moved FG/HW-RT VRAM & FPS overhead ahead of MaxSAT/dyn_ceil,
  gated HW RT off under PvP/Perf/GPU-hang-heal, modeled Hit Lighting (`0.68x`) vs Surface
  Cache (`0.82x`), fixed CPU-bound reinvestment `dyn_res_max_pct` & 4K TSR 200% VRAM budget,
  fixed `cpu_bound_likely`, filtered Eco states under Keep-All-ON, added GUI `Profile:` button
  & background task generation guard.
- Storage/Archive/DevKit fixes: ARKZ v2 stages all files before atomic commit with
  deterministic LRU order, cursor-based FastCDC windowing, uncompressed `.ucas` entropy scan,
  exact `depGate` FMA & pre-entry E-Graph helpers, Morton origin clamp, and per-user MSI
  `SetPerUserInstallDir` + `SetTargetPath` + 9 standard MSI `Error` rows.

New in v2.12.0 (Per-PID Telemetry, Anti-Stutter CVars, INI Diff, Profiles & 3-Pass E-Graph)
- Fixed live telemetry & cost accounting: per-PID PDH GPU 3D engine filtering
  (`PdhGetFormattedCounterArrayW` matching `pid_<ark_pid>`), foreground-window-gated DWM
  timing (`user32.dll` loaded dynamically), plus real Ultrawide horizontal-FOV (`aspect > 1.95`),
  HW RT BVH (+520 MB / 0.82x FPS, auto-clamped if over VRAM), and Frame-Gen surface VRAM/ms.
- Free GPU-quality reinvestment when CPU-bound (`cpu_bound_reinvested` in `Auto` mode lifts
  `scale_pct` / TSR 200% whenever GPU time stays under CPU frame time).
- 24 newly wired safe UE 5.5 anti-stutter & quality CVars (`r.SkyLight.RealTimeReflectionCapture.TimeSlice`,
  `wp.Runtime.BlockOnSlowStreaming=0`, `r.Streaming.OverlapAssetAndLevelStreaming`,
  `r.D3D12.ResidencyManagement`, `AdjustTexturePoolSizeBasedOnBudget`,
  `TexturePoolOnlyAccountStreamableTexture`, moving-shadow VSM LOD bias & coarse pages,
  conditional HW RT `LightingMode`/`MaxIterations`/`PullbackBias`, `r.SSS.Checkerboard`,
  `r.GTAO.ThicknessBlend`, `r.TSR.Velocity.HoleFilling`, `r.OcclusionCullParallelPrimFetch`,
  `r.MeshDrawCommands.UseCachedMeshDrawCommands`, `r.Bloom.AsyncCompute`,
  `r.SkyAtmosphere.TransmittanceLUT.UseSmallFormat`, `r.VolumetricCloud.SkyAO.Filtering`,
  `fx.Niagara.ForceAutoPooling`, `TotalConcurrentEmitterBudget`, `r.Decal.FadeScreenSizeMult`),
  mirrored across all 10 `Scalability.ini` groups (`@0..@Cine`).
- Real discrete 4-state 3D Pareto frontier (`Eco`, `Mid`, `Solved`, `Ultra`) + true `Keep-All-ON`
  visual parity elevation (waste-free cloud shadow + sky AO + water reflection, UMA-safe).
- Read-only `ark_boost diff-ini` dry-run preview (also Row-7 GUI `INI Dry-Run Diff`), named
  gameplay profiles (`--profile=standard|pvp|pve-scenic|boss-raid|modded-heavy`), and certified
  E-Graph ALU helpers emitted into ALL 3 DevKit `.usf` shaders (`HyperUnrealOptiFlowPyramid.usf`,
  `HyperUnrealTSR6.usf`, `HyperLumenZonalDenoiser.usf`, still 15 files).

New in v2.11.0 (Coupled Cost/VRAM MaxSAT, RDG/D3D12/HW-RT, Cost X-Ray & Live Console)
- Truly coupled `(Δms, ΔMB, ΔJND)` pricing across all 7 MaxSAT subsystem groups + pairwise
  high-scale budget guards + dynamic `Auto` headroom unlock (`max_s` scales up on spare
  Roofline FPS/VRAM; `Performance` bias buys 1% low frametime margin), recomputing
  `est_base_fps`, `est_vram_mb`, and 3D Pareto frontier directly from the solved 9-group vector.
- 25 newly emitted safe UE 5.5 CVars: Render-Graph (`r.RDG.CullPasses`, `MergeRenderPasses`,
  `ParallelSetup`, `ParallelExecute`), D3D12 (`GCommandListBatching`, `AllowDiscardResources`,
  `r.RHITransientResourceAllocator`, `r.AllowMultiThreadedShaderCreation`),
  `r.Nanite.Streaming.AsyncCompute`, explicit `r.Lumen.HardwareRayTracing` (flagship 16GB+ only),
  `ScreenSpaceReconstruction`, `CardCaptureFactor`, biome-sized `ClipmapWorldExtent`,
  `r.Water.SingleLayer.TiledComposite`, Cloud spatial filtering/HQ aerial, VSM ray angle &
  page eviction, Landscape/Foliage/Grass/Niagara spike guards, `r.TSR.History.SeparateTranslucency`,
  and `r.Upscale.Quality`.
- CurseForge mod-list & active `.ark` save complexity awareness (`mod_vram_reserved_mb` shown
  in Doctor `12_PSO_CACHE`, boosting `pso_keep_graphics_max` +25% and `io_disp_cache_mb` +64MB).
- Closed-loop session calibration `v=2` (`session_calib_cache.txt`, backward-compatible with `v=1`)
  using runtime-loaded `dwmapi.dll` + `pdh.dll` (`DwmGetCompositionTimingInfo` & GPU 3D engine
  utilization) to track `avg_fps`, `p01_low_fps`, `gpu_util_pct`, and `fps_calib_factor`.
- Per-setting Cost X-Ray (`ark_boost explain` / Row-7 GUI), zero-restart BattlEye-safe live
  console strips (`ark_boost live-cvars [--preset=combat|balanced|cave|scenic|all]`),
  cross-vendor driver/upscaler parity (`ark_boost vendor-parity`), and certified E-Graph ALU
  helpers injected directly into exported `HyperLumenZonalDenoiser.usf` (still 15 files).

New in v2.10.0 (Joint 37-Var MaxSAT, Monotonic 10-Group Scalability & What-If Matrix)
- 37-variable coupled Weighted MaxSAT solver (`scales=[35,40,45,50,58,62,67,72,77,85,92,100]`):
  eliminates the Tier 2 scale dead-zone, wires back ALL 9 solved subsystem groups (Lumen,
  Clouds, Fog, VSM, Nanite/VRS, Interaction, Post/Water), adds vendor upscaler sweet-spot
  snapping (`DLSS`/`FSR 3`/`XeSS` -> `50/58/67/77/100%`), and computes a true multi-subsystem
  3D Pareto frontier (`PerfSub` / `SolvedSub` / `QualSub`).
- Monotonically graded all-10-group `Scalability.ini` (`@0 < @1 < @2 < @3 <= @Cine`) strictly
  VRAM-capped at plan ceilings, plus `; Upscaler=...` annotation in `[AntiAliasingQuality@*]`.
- 19 newly wired safe UE 5.5 runtime CVars (`r.RenderTargetPool.AllowMultipleAliasing`,
  `r.Nanite.VSMInvalidateOnLODDelta`, `r.ParallelPrePass`, `r.ParallelPostProcessing`,
  `r.ShaderPipelineCache.LazyLoadShadersWhenPSOCacheIsPresent`,
  `r.Lumen.ScreenProbeGather.ScreenTraces.HZBTraversal.FullResDepth`,
  `r.Lumen.ScreenProbeGather.Temporal.MaxFastUpdateModeAmount`, `r.LumenScene.FarField`,
  `r.LumenScene.SurfaceCache.CardTexelDensityScale`, `r.Water.SingleLayer.RefractionDownsampleFactor`,
  `r.Water.SingleLayer.ShadersSupportVSMFiltering`, `r.SkyAtmosphere.SampleCountMax`,
  `r.SkyAtmosphere.AerialPerspectiveLUT.Width`, `r.VolumetricCloud.SampleMinCount`,
  `r.VolumetricCloud.DistanceToSampleMaxCount`, `r.Shadow.Virtual.Cache.MaxLightAge`,
  `r.Shadow.RadiusThreshold`, `r.LightMaxDrawDistanceScale`, `r.TSR.ShadingRejection.ExposureOffset`).
- Map-aware biome weighting (`AberrationCave`, `OceanForest`, `DesertExpanse`, `Generic`) via
  `--map` or auto-detected active `*.ark` save file in `Saved/SavedArksLocal`.
- Pre-launch desktop VRAM accounting (`desktop_vram_reserved_mb` shown in Doctor `02_VRAM_HEADROOM`),
  self-healing `ShooterGame.log` calibration (disables `async_compute` & tightens VRAM on hangs),
  and sustained cold+warm thermal Roofline (`ark_boost roofline --sustained`).
- Bidirectional sub-pixel SM5.0 OptiFlow + forward/backward occlusion consistency + `S^3` ZCBF
  shader verifier (with exact static-HUD lock and disocclusion test).
- New 9-cell What-If Pareto Matrix via `ark_boost simulate` and Row-3 GUI `What-If Matrix` button.

New in v2.9.0 (Any-Setting-ON Optimality, Quality & Performance Upgrade)
- All 10 UE 5.5 Scalability.ini groups (`@0..@Cine`): adds `ViewDistanceQuality`,
  `EffectsQuality`, `PostProcessQuality`, `ShadingQuality`, and `TextureQuality`
  hard-capped to VRAM-safe ceilings so any in-game slider position stays optimal and OOM-safe.
- Coupled 35-variable Weighted MaxSAT + Cardinality solver (`hsat_mx_encode_cardinality`)
  over Resolution Scale, TSR History (`R11G11B10`/`FP16 100%`/`FP16 200%`), Lumen,
  Volumetric Clouds, Volumetric Fog, VSM/SMRT, Nanite/VRS, Foliage/Fluid Interaction,
  and Post/AO/SSS/Water — plus exact multi-point 3D Pareto frontier evaluation.
- New Any-Setting-ON controls (CLI + Row-6 GUI): `--keep-all-on`, `--respect-ingame`
  (parses `GameUserSettings.ini`), `--clouds=auto|on|off`, `--fog=auto|on|off`,
  `--interactions=auto|on|off`, `--bias=balanced|quality|perf`, and `dx-prefs [--set|--clear]`
  (cross-vendor `SwapEffectUpgradeEnable=1` + `VRROptimizeEnable=1` for AMD/Intel/NVIDIA).
- Waste-free UE 5.5 CVars when settings are ON: quarter-res temporal Volumetric Clouds
  (`RenderTarget.Mode=0`, `EmptySpaceSkipping=1`), Conservative-Depth Volumetric Fog
  (`ConservativeDepth=1`, `InjectShadowedLightsSeparately=0`, `Jitter=1`), VSM Receiver Mask,
  One-Pass Projection, Adaptive SMRT, HZB Invalidation, `r.Water.SingleLayer.DepthPrepass=1`,
  and CPU parallel draw/init/shadow passes (`r.MeshDrawCommands.ParallelPassSetup=1`).
- Cross-setting invariant matrix: `0.0` mip bias at 100% native, gentle DLSS/FSR/XeSS bias +
  `DynamicRes.OperationMode=1`, TSR 200% history unlocked on 12 GB 1440p TSR, HDR10 sharpen
  cap (`<= 0.25`), and `OneFrameThreadLag=0` whenever 2x Frame Gen is active.
- Continuous Roofline + CPU-ceiling model, persisted `load-bench` physical disk cache
  (`storage_bench_cache.txt`), closed-loop session calibration (`session_calib_cache.txt`),
  `ShooterGame.log` GPU-hang detection, soft `SetProcessDefaultCpuSets` biasing (works on
  4-6 P-core hybrids & >64-thread X3D CPUs), and live battery/RAM polling in `watch`.
- True 2D 9-tap cross-gradient SM5.0 OptiFlow + `S^3` ZCBF verifier and certified
  `deep_egraph`/`deep_egraph_opt` HLSL kernel verification (`4/4`) in `preflight-all`.

New in v2.8.4 (Round-4 Deep Cross-64-Bit Audit, Hardening & Optimizations)
- Desktop/VM no-battery guard (`classify_battery_power_state`): ignores `BATTERY_FLAG_NO_BATTERY`
  (`0x80`) and unknown (`0xFF`) so desktops/VMs never falsely trigger Battery Eco Mode.
- Expanded `GetVolumePathNameW` mount-point buffer (`260 -> 1024` UTF-16 units) for
  `LongPathsEnabled=1` NTFS volume GUID probing.
- Ghost-install skip (`pick_best_ark_install`): skips leftover `Paks`-only folders (`exe: None`)
  when scanning Steam libraries, fixed drives, and `%USERPROFILE%\XboxGames`.
- Fixed `nvof_silicon_available` false positive on GTX 10/16 & MX GPUs (`gpu_supports_nvof_silicon`
  requires RTX), ranked `secondary` GPU by estimated TFLOPS before VRAM, and raised `EpicHighEnd`
  `stream_pool` upper clamp to `6144 MB` on `>=15 GB` discrete GPUs.
- Preserved BattlEye loading-burst state (`classify_govern_phase` -> `battleye_loading_burst`)
  so `watch_ark_session` records `LOAD_PROFILE` bursts even when process policy writes are denied.
- Zero-clone parallel `ARKZ v2` restore (`decode_and_verify_arkz2_chunk` borrows `&[u8]`),
  WOF script `ok`/`skip` counters, async `ID_RESTORE`/`ID_GUARD` serialized via `TASK_BUSY`,
  and single-pass `WM_DPICHANGED` font recreation (`recreate_fonts_for_dpi(hwnd, eff_dpi_x, cur_dpi)`).

New in v2.8.3 (Round-3 Deep Cross-64-Bit Audit, Hardening & Optimizations)
- Mounted NTFS volume GUID storage detection (`GetVolumePathNameW` + `GetVolumeNameForVolumeMountPointW`
  opening `\\?\Volume{GUID}` with drive-letter fallback) so junction-mounted NVMe libraries detect NVMe accurately.
- Expanded UMA/GPU/VRS tables (`Intel(R) Graphics`, `Radeon(TM) Vega`, `RTX 2060/2070/2080 Max-Q`,
  `Radeon PRO W6600/W6800/W7500-W7900`, `610M`/`820M`/`6550`/`6850` VRS Tier 2), plus fractional
  refresh-rate detection for 143.98 / 239.96 / 359.94 / 479.96 / 539.96 Hz displays.
- Unlocked full 360/480/540 Hz VRR pacing (`fps_cap <= 537`, OptiFlow 2x `<= 268`, `budget_ms >= 1.85`),
  enabled HDR10 FP16 history on >=4.5 GB discrete GPUs, added battery-aware Reflex (`Mode=1` on battery vs
  `Mode=2` Boost on AC), and made Tier 5 solver notes reflect actual VRAM-scaled TSR/atlas values.
- Yielding `wait_query_u64` + `OnceLock`-cached DXBC Roofline shaders (`wukong_boost_hw.rs`, fixing
  its pre-existing clippy `type_complexity` lint); BattlEye read-only `PROCESS_QUERY_LIMITED_INFORMATION`
  I/O fallback; hybrid U-series/Lunar Lake starvation guard (`p_core >= 8`, `vcache >= 6`); malformed
  `ARK_PHYS_BEGIN` marker recovery; `Scalability.ini` `IrradianceFormat`/`ShortRangeAO`/`SSAO` parity
  & drift checks; greedy byte-balanced NVMe pre-warm workers; RAM-capped Stage-2 pre-warm.
- Unwrapped Xbox `Content\` roots and `gamelaunchhelper.exe`, cleared stale `--game-dir` fields,
  forwarded `--fast-load` into the GUI, re-queried monitor work area on multi-monitor DPI startup,
  repainted before initial audit, used `resolve_ark_saved_dir` for `backup-saves`, returned proper
  `ExitCode::FAILURE` on `NV_DRS_ERR|`, and guarded `-Revert` `powercfg /setactive` in hygiene scripts.

New in v2.8.2 (Round-2 Deep Cross-64-Bit Audit, Hardening & Optimizations)
- Guarded CPUID leaf 7 subleaf 1 (`AVX-VNNI`) behind `cpuid(0).eax >= 7 && cpuid(7,0).eax >= 1`
  for pre-2013 x86_64 CPUs.
- Fixed NTFS mount-point free space probing (`GetDiskFreeSpaceExW` walks closest existing ancestor
  directory with drive-root fallback) and discovered modern `LocalLow` GPU shader caches
  (`LocalLow\Intel\ShaderCache`, `LocalLow\NVIDIA\PerDriverVersion\DXCache`, `Local\AMD\VkCache`,
  `LocalLow\AMD\DxCache`) with case-insensitive deduplication.
- Extracted `select_preferred_gpu_index` to break equal-VRAM dual-dGPU ties by estimated TFLOPS,
  raised display Hz clamp (`480 -> 540`) and `out_mp` VRAM clamp (`4.5 -> 8.5` for dual-4K),
  fixed no-op `live_vram_budget_mb` cap on discrete GPUs, unified `pagefile_risk` across Doctor
  checks 03 & 16, and upgraded report scrubbing for forward slashes and Microsoft Account
  `%USERPROFILE%` folder names.
- WinGDK launching now prefers `gamelaunchhelper.exe` with explicit `.current_dir(...)` and
  `CREATE_NO_WINDOW` on `cmd /C start`; mixed-drive HDD pre-warm sorts by `(drive, lcn, path)`;
  drift audit now trims whitespace around `=` and checks `Scalability.ini` values.
- `OptiFlow` SM5.0 verifier now times GPU dispatch/readback only (excluding first-call compile);
  Win32 GUI sets `BASE_W = 964`, rescales UI font when `eff_dpi_x` shrinks, uses
  `MonitorFromWindow`+`GetMonitorInfoW` for `WM_GETMINMAXINFO`, and moves `ID_CACHE_REP` off
  the UI thread.

New in v2.8.1 (Deep Cross-64-Bit PC Audit, Bug Fixes & Optimizations)
- Fixed Win32 `prefetch_files_standby_batched_win32` 64 KiB `MapViewOfFile` wave-boundary alignment
  to prevent `ERROR_MAPPED_ALIGNMENT=1132` on large `.ucas`/`.ark` files.
- Expanded virtual/remote adapter filtering (`Meta Virtual Monitor`, `LuminonCore`, `VDD by MTT`,
  `Hyper-V`, `Sunshine`/`Apollo`, `QXL`/`VirtIO`, `AnyDesk`, etc.) and UMA GPU detection
  (`AMD Radeon 820M`, `Qualcomm Adreno X2`).
- Fixed Intel Iris Xe DX12 VRS Tier 2 false positive (Gen12 LP is Tier 1 only), added 4 GB dGPU
  OOM clamp (`rt_pool_min_mb=256`, clouds off, 1024 atlas/VSM), gated Tier 5 `tsr_history_pct=200`
  on `>=16 GB` VRAM, and added RTX 2050 / RTX Pro 4000-6000 / RX 6850M / 6550M / 820M / Adreno X2.
- Fixed UE 5.5 Lumen `Reflections.DownsampleFactor` (`4 -> 2`), eliminated `ShortRangeAO=0` vs
  `BentNormal=1` contradiction across Auto/Balanced/Perf presets, and clamped `io_disp_decomp_workers`
  to `2..12` on 4-thread CPUs.
- Added WinGDK CurseForge `Mods\83374` discovery & Defender exclusions, cleared stale Steam
  `launch_uri` on WinGDK/standalone overrides, and guarded >64-thread multi-group affinity +
  multi-PID I/O sampling in the governor.
- Fixed `load-bench` to target ASA's drive with `sync_all()` flush, enabled map-aware Stage-2
  overlapped pre-warming, cached compiled SM5.0 DXBC bytecode (`OnceLock`) with GPU-only `LumenCS`
  timing, expanded save extensions (`.profilebak`/`.tribebak`), and added battery/S0ix ASPM guards.
- Made the Win32 GUI horizontally responsive across 1280x800@150% / 1366x768@125% / 4K@200%,
  clamped `WM_GETMINMAXINFO` to work area, added explicit `WM_DPICHANGED` relayout, guarded
  `CoUninitialize`, moved `ID_NV_DRS` off the UI thread, refreshed status after `ID_DGPU`, and
  forwarded CLI startup flags (`--mode`/`--policy`/`--upscaler`/`--fg`/`--lumen`/`--gpu`/`--display`).

New in v2.8.0 (Deep Lumen Ray/SDF/Radiance/Water Tuning, Solver-Integrated Preset & Live SM5.0 LumenCS Check)
- Added 13 verified UE 5.5 deep Lumen controls:
  `r.Lumen.ScreenProbeGather.TracingOctahedronResolution` (`4`/`8`/`12` — 4x fewer rays on 1-2 TF),
  `.AdaptiveProbeAllocationFraction` (`0.25`/`0.50`/`0.75`), `.IrradianceFormat` (Oct/SH3),
  `r.Lumen.TraceMeshSDFs` + `.TraceDistance` (`80`/`120`/`240` cm),
  `r.LumenScene.Heightfield.MaxTracingSteps` (`16`/`24`/`48`),
  `r.LumenScene.SurfaceCache.CardMaxResolution` (`128`/`256`/`512`),
  `r.Lumen.ScreenProbeGather.RadianceCache.GridResolution` (`32`/`48`/`64`) &
  `.NumFramesToKeepCachedProbes` (`48`/`32`/`16`),
  `r.Lumen.TranslucencyReflections.FrontLayer.Allow`,
  `r.Lumen.TranslucencyVolume.GridSizeZ` (`32`/`64`/`128`) & `.TraceFromVolume`, and
  `r.Lumen.Reflections.Temporal.DistanceThreshold` (`0.040`/`0.025`/`0.015`).
- Folded `--lumen=auto|perf|balanced|cinematic` directly inside `solve_ark_boost_plan_with_lumen`
  so the 3D MaxSAT/Pareto solver reinvests Lumen Perf savings into higher resolution/FPS and prices
  `CardMaxResolution` VRAM + ray costs accurately; added 1-click `Lumen: Auto` button on Row 2.
- Added live SM5.0 `HyperLumen 2.1` GPU verification (`LumenCS`) onto the same shared
  `ID3D11Device` inside `Pre-Flight All`, confirming finite bent-normal multi-bounce energy and
  `S^3` ZCBF normal-divergence disocclusion rejection (`zcbf_disoccl=true`).
- Synced deep Lumen CVars across `Scalability.ini` (`@0..@Cine`), added drift checks on
  `TracingOctahedronResolution` and `TraceMeshSDFs`, and added `LumenRay` readout (`<= 104` chars).

New in v2.7.0 (Lumen Quality, Optimality & Performance Overhaul + DevKit HyperLumen 2.1)
- Fixed critical inverted/misnamed Surface Cache update-factor bug: replaced legacy
  `r.LumenScene.Lighting.UpdateFactor=0.45..1.00` (stripped on patch & caught by drift guard)
  with real UE 5.5 integer divisors `r.LumenScene.DirectLighting.UpdateFactor` (`64`/`32`/`16`)
  and `r.LumenScene.Radiosity.UpdateFactor` (`128`/`64`/`32`) where higher = cheaper.
- Added Short-Range AO bent normals & ASA foliage flicker controls:
  `r.Lumen.ScreenProbeGather.ShortRangeAO.BentNormal`, `.DownsampleFactor`, `.Temporal=1`,
  `.FoliageOcclusionStrength` (`0.45..0.65`), and `.MaxMultibounceAlbedo=0.85`.
- Eliminated wasted foliage & matte ray tracing via
  `r.Lumen.Reflections.MaxRoughnessToTraceForFoliage` (`0.00..0.20`),
  `r.Lumen.ScreenProbeGather.MaxRoughnessToEvaluateRoughSpecular` (`0.40..0.80`),
  `r.Lumen.Reflections.SmoothBias` (`0.12`/`0.00`), and `.BilateralFilter=1`.
- Added tier-optimal `r.Lumen.ScreenProbeGather.StochasticInterpolation`,
  `r.LumenScene.Radiosity.ProbeSpacing` (`8`/`4`/`2`), `r.LumenScene.GlobalSDF.Resolution`
  (`128`/`252`/`384`), and `r.Lumen.TranslucencyVolume.GridPixelSize` (`64`/`32`/`16`),
  priced into the 3D MaxSAT/Pareto solver & VRAM estimator, synced across `Scalability.ini`
  (`@0..@Cine` incl. `[ReflectionQuality*]`), and exposed via `--lumen=auto|perf|balanced|cinematic`.
- Expanded `ArkHyperPathMod` DevKit export from 14 to 15 files with SM6 compute shader
  `Shaders/Private/HyperLumenZonalDenoiser.usf` (bent-normal multi-bounce + 3x3 variance
  clamp + S^3 ZCBF normal-divergence barrier + `Hu4dZonalBounceProbe` zonal reuse).

New in v2.6.0 (Next-Gen Fast-Loading Suite: Batched Prefetch, CurseForge Mods, .utoc & Physical Disk Bench)
- Added multi-file batched `PrefetchVirtualMemory` (`prefetch_files_standby_batched_win32`,
  waves up to 32 views / 256 MiB with 1 contiguous entry per view) plus physical NTFS LCN
  sorting (`FSCTL_GET_RETRIEVAL_POINTERS`) for HDD seek minimization.
- Added zero-crate UE 5.5 `.utoc` (`FIoStoreTocHeader`) binary inspector to align
  `s.IoDispatcherBufferSizeKB` to container block size, rank `global.ucas` and highest-entry
  containers first during pre-warm, and auto-skip Oodle-compressed `.ucas` files in WOF scans.
- Added ASA CurseForge mod tree discovery (`Mods\83374` + `ModsUserData\83374\library.json`),
  warming active mod `.utoc`/`.ucas` lead blocks, reporting `cf_mods` & `saved_cache` in
  `doctor`/`audit`/`load-profile`, excluding `Mods\83374` + `ModsUserData\83374` + `Saved\Cache`
  in `defender-script`, and reversibly archiving `Saved\Cache` in `repair-cache`.
- Added two-stage overlapped "Warm-While-Booting" launch (`prewarm_ark_stage1_critical` <=128 MiB
  blocking, then background Stage-2 streaming that yields if ASA crosses >=20 MB/s read I/O),
  available via GUI `Pre-Warm + Launch` and CLI `launch --parallel-prewarm`.
- Added verified UE 5.5 CVars: `s.IoDispatcherCanDecompressOnStarvation=1`,
  `r.PSOPrecache.Resources=0`, `r.PSOPrecaching.WaitForHighPriorityRequestsOnly` (with `--fast-load`),
  NVIDIA `r.PSOPrecache.KeepInMemoryUntilUsed=1` (+ RAM-scaled Graphics/Compute caps), and
  RAM-gated `s.ForceGCAfterLevelStreamedOut` / `s.ContinuouslyIncrementalGCWhileLevelsPendingPurge`.
- Upgraded `load-bench` with a 4 KiB-aligned `FILE_FLAG_NO_BUFFERING` physical disk read pass
  (calibrating recommended QD & `IoDispatcherBufferSizeKB`), added `watch` load-burst duration
  profiling (`LOAD_PROFILE|burst_secs=...`), and added read-only `load-profile` CLI scanning
  `Saved/Logs/ShooterGame.log` for slow mods / shader stalls plus Steam `-NoSplash` tip.

New in v2.5.0 (Fast-Loading Suite: IoDispatcher, Async PSO Precaching & Active-Map Pre-Warmer)
- Tuned UE 5.5 IoDispatcher (`s.IoDispatcherBufferMemoryMB`, `s.IoDispatcherBufferSizeKB`,
  `s.IoDispatcherCacheSizeMB`, `s.IoDispatcherDecompressionWorkerCount`, `s.IoDispatcherSortRequestsByOffset`)
  and level-streaming granularity (`s.AsyncLoadingUseFullTimeLimit=1`,
  `s.UnregisterComponentsTimeLimit=5.0`, registration/unregistration batching).
- Enabled full UE 5.5 automated async PSO precaching (`r.PSOPrecaching=1`,
  `r.PSOPrecache.Components=1`, `r.PSOPrecache.GlobalShaders=1`,
  `r.PSOPrecache.ProxyCreationWhenPSOReady=1`, `r.PSOPrecache.ProxyCreationDelayStrategy`,
  `r.pso.EnableAsyncCacheConsolidation=1`) and replaced raw `D3D12.PSO.DriverOptimizedDiskCache`
  with the INI-mapped `r.D3D12.PSO.DriverOptimizedDiskCache=1`.
- Upgraded `PrefetchVirtualMemory` chunk size from 4 MiB to 16 MiB and tuned storage queue
  depth (`NVMe=12`, `SATA=4`, `HDD=1`) with live available-RAM budget capping.
- Upgraded `prewarm` to discover the active `.ark` save map, warm matching `.ucas` lead blocks
  (up to 8x 128 MiB) plus `Paks/Mods` & `ShooterGame/Mods` `.utoc`/`.pak` headers, and added
  `--map=NAME` and `--no-splash` flags.
- Replaced the hardcoded 35s startup burst timer in the runtime governor with live
  `GetProcessIoCounters` read-bytes/s detection (`uptime < 45s || io_mb_s >= 20.0`), unpinning
  all cores at `HIGH_PRIORITY_CLASS` during map loads and server transitions.
- Added auxiliary NVIDIA DRS `PS_SHADERDISKCACHE` (`0x00198FFF`) check, extended
  `defender-script` with `SavedArksLocal`/`Mods`, added NVIDIA shader cache (>=10 GB) & NTFS
  `DisableLastAccess` guidance in `sys-hygiene-script`, and added `load-bench` CLI + GUI button.

New in v2.4.6 (Sixth-Pass Forensic Audit, UE 5.5 CVar Verification & Parallel Restore)
- Replaced invalid UE 5.5 CVar `r.Lumen.Reflections.ScreenTraces.MaxSteps` with the
  real engine CVar `r.Lumen.Reflections.HierarchicalScreenTraces.MaxIterations` (and
  strips legacy `ScreenTraces.MaxSteps` on re-patch).
- Fixed Xbox/Game Pass (`WinGDK`) package collision: explicitly excludes
  ARK: Survival Evolved UWP (`4558480580BB9`) and prefers `Ascended` packages.
- Added shared `resolve_ark_saved_dir` validator (prevents flat `--config-dir` overrides
  like `C:\MyCfg` from walking up into `C:\`) across Doctor check `12_PSO_CACHE`,
  `prewarm_ark_caches` Tier 0c, and `repair_ark_shader_cache`.
- Fixed 2025-2026 GPU detection: tightened `"ryzen z1"/"z1 extreme"/"z2 extreme"/"z2 go"`
  (no discrete `"Z1"` false-match), replaced bare `"mx"` with `is_legacy_geforce_mx`
  (fixes RTX Ada/A-series MXM modules), added `5050 laptop`, `840M`, `860M`, `8040S`,
  picked strongest secondary GPU on 3-GPU rigs, and unlocked higher pools/physics tiers
  for high-RAM unified-memory APUs (`>= 24-48 GB`, Tier 2-3 like 890M/140V/8050S/8060S).
- Upgraded `ARKZ v2` restore with 256 KiB buffered sequential reads + multi-core parallel
  `PTZ-LZ2` decode & SHA-NI verification, intermediate symlink-component traversal guard
  (`ensure_no_symlink_components`), and bare-relative `parent()` guards in `deep_io.rs`,
  `ark_boost_data.rs`, and `ark_boost.rs`.
- Reused the single D3D11 constant buffer across BOTH XPBD and ZCBF dispatches, added
  `<intrin.h>` to `HyperXpbdPhysics.h` for MSVC standalone builds, simplified redundant
  entropy guard in `HyperDataPzr1.h`, added panic/post-failure-safe `BusyResetGuard`
  and async `Pre-Warm + Launch` in the GUI, expanded `audit_ark_boost_drift` to cover
  `Nanite.Tessellation`, `VRS.ContrastAdaptiveShading`, `HierarchicalScreenTraces`,
  `sg.ResolutionQuality`, `FrameRateLimit`, and `bDisableVolumetricClouds`, and shortened
  `Pools/VSM` log output so `VRS=true` fits unclipped at 960px.

New in v2.4.5 (Fifth-Pass Forensic Audit & Deep Performance Optimization)
- Replaced PowerShell `Get-MpPreference` (~545 ms) in `read_defender_exclusions_lower`
  with direct `advapi32` `RegOpenKeyExW` + `RegEnumValueW` enumeration across both
  Defender policy & local exclusion registry keys (<0.2 ms), slashing `doctor`
  latency by >10x.
- Added runtime-dispatched Intel/AMD hardware SHA-NI SHA-256 (`_mm_sha256rnds2_epu32`,
  `_mm_sha256msg1_epu32`, `_mm_sha256msg2_epu32`) with scalar parity fallback and
  full block-boundary test coverage.
- Optimized `ARKZ v2` save archiver: zero-clone `flush_cdc_batch` (`Option<Vec<u8>>`),
  core-scaled batch cap (`clamp(16, 64)`), 4x FastCDC sliding window (`CDC_MAX * 4`),
  64-slot LRU restore cache, and fixed bare-relative filename self-exclusion (`""` -> `"."`).
- Added UE 5.5 `r.Nanite.Tessellation` gating (off on Tier 0-1 / MaxFPS / clamped UMA)
  and hardware-gated DX12 Tier 2 Variable Rate Shading CAS (`supports_vrs_tier2`:
  RTX/GTX 16, RDNA2-4, Iris Xe/Arc/Lunar Lake; off on Tier 4-5 & unsupported GPUs),
  stripped cook-time `r.Nanite.AllowTessellation`, skipped redundant byte-identical
  INI rewrites + fixed exact `settings_written` count, and upgraded `prewarm_ark_caches`
  Tier 0b to scan 512 `Paks/` entries prioritized by `(ext != "utoc", Reverse(sz), path)`.
- Reused a single D3D11 constant buffer via `ID3D11DeviceContext::UpdateSubresource`
  (slot 48) in `verify_xpbd_sm5_on_device` instead of allocating per color batch.
- Moved slow GUI actions (`Live Roofline`, `Pre-Flight All`, `Multi-GPU Bench`,
  `Data / WOF Scan`, `Apply Boost`, `Self-Test`, `Doctor`) onto a non-blocking
  background worker thread posting `WM_ARK_TASK_DONE` (`WM_APP + 1`).

New in v2.4.4 (Fourth-Pass Dependency, Codec & Hardware Audit)
- Fixed Intel Core Ultra (`Intel(R) Arc(TM) Graphics`) and non-`(TM)` AMD Ryzen
  (`AMD Radeon Graphics`) iGPU UMA classification and TFLOP estimation (prevents
  false discrete-GPU tiering and false Intel Arc ReBAR warnings on laptops).
- Made Windows `UserGpuPreferences` set/clear non-destructive: preserves sibling
  Windows 11 flags (`AutoHDREnable`, `SwapEffectUpgradeEnable`, `VRROptimizeEnable`)
  and matches exact semicolon-delimited `GpuPreference=2` tokens.
- Hardened shared codecs (`ptz_lz2_decode`, `decode_parallel_rans_32way`,
  `decompress_bc7_blocks`) with checked arithmetic, substream bounds validation,
  pre-allocation caps, and early `dslot > 48` rejection against crafted inputs.
- Fixed Defender exclusion detection (`10_CACHE_DEFENDER`) to match exact paths
  or parent folders with backslash boundaries (no prefix false positives).
- Updated `apply_ark_nvapi_drs_isolated` to use official `PRERENDERLIMIT_ID`
  (`0x007BA09E`) and always write all 5 per-app settings explicitly (0/1 for
  P-state & Low Latency) so toggling battery/Reflex never leaves stale driver
  overrides behind.

New in v2.4.3 (Third-Pass Forensic Audit & UE 5.5 Alignment)
- Fixed UE 5.5 CVars: switched Reflex to `t.Streamline.Reflex.Enable/Mode`,
  emitted `r.Lumen.ScreenProbeGather.ShortRangeAO` before `DiffuseIndirect.SSAO`,
  replaced `r.TSR.ThinGeometryDetection.ShadingRate` with `r.TSR.ThinGeometryDetection`,
  removed deprecated `r.TSR.History.GrandReprojection`, kept 8-bit anti-banding
  dithering (`r.Tonemapper.GrainQuantization=1`), and fixed inverted
  `r.Shadow.Virtual.Clipmap.WPODisableDistance.LodBias` (0 on Tier 0-1 -> 3 on Tier 5).
- Fixed pre-first-launch Xbox/Game Pass (`WinGDK`) config discovery and
  parent-aware `normalize_ark_game_root` handling for `Config\Windows`, `Config\WinGDK`,
  `Binaries\Win64/WinGDK`, `Saved`, and `ArkAscended.exe`.
- Upgraded DevKit export (`ArkHyperPathMod`) to 14 compile-ready UE 5.5 files:
  added `ArkHyperPathMod.Build.cs` & `ArkHyperPathModModule.cpp` (virtual shader
  directory mapping), aligned `HyperUnrealViewExtension.h/.cpp` & `.usf` filenames,
  and replaced `HYPERUNREALBOOST_API` / `/Plugin/HyperUnrealBoost/`.
- Hardened save archiver (`backup-saves`/`restore-saves`) against directory/symlink
  archive or file destination paths; hardened CLI multi-occurrence enum validation,
  `--set` / `--clear` mutual exclusion, and atomic `export-report`.
- Guarded GUI DPI font replacement against null GDI handles, added immediate
  repaint feedback on Apply/Self-Test, fixed MSI `SetupDlg` tab ring, and added
  complete `ErrorDlg` buttons (`O,Y,N,C,R,I,A`).
- Eliminated the sole `cargo clippy --tests` warning across all `ark_boost*` files.

New in v2.4.2 (Second-Pass Forensic Audit & Hardening)
- Fixed >64-core multi-group CPU affinity masking (`group == 0` filter) and
  concurrent `write_atomic_bytes` unique temp sequencing + symlink-safe RO clear.
- Eliminated SMB hang on offline UNC shares, sanitized NaN/Inf audit floats,
  fixed 30 Hz + 2x FG physics harmonic cadence (`base_fps >= 12`), added legacy
  Steam VDF `baseinstallfolder_*` & `Program Files\Steam` discovery, and
  case-insensitive username scrubbing in diagnostic reports.
- Guarded unclosed managed blocks in `Engine.ini` patch/restore so following
  sections can never be deleted; blocked symlink overwrites in INI & save tools.
- Added BattlEye `ERROR_ACCESS_DENIED` telemetry to `govern_ark_once`, accurate
  `NV_DRS_WARN` when save fails, raised save cluster caps (depth 6 / 16,384 files),
  GUI repaint feedback + minimized `WM_SIZE` & negative-coord monitor fixes,
  and global `--help` / `--version` handling (`ark_boost solve --help`).
- Fixed discrete AMD Radeon RX Vega 56/64/Frontier UMA misclassification and
  added workstation RTX Ada / A-series, RX 5600M-7900M & RTX 20x0 SUPER specs.
- Hardened ARKZ v1/v2 save archiver: checked arithmetic & pre-allocation caps
  (OOM/overflow proof), Windows reserved-name/illegal-char rejection, RAII temp
  cleanup, self-inclusion exclusion, and read-only target atomic overwrite.
- Fixed UTF-8 multi-byte boundary panic in GUI log clipping, refreshed status
  bar after Apply/Restore/Guard, guarded work-area sizing & icon cleanup.
- Hardened UE 5.5 INI drift audit (exact line matching, GC/Net checks, missing
  file checks), atomic .bak backup/restore, cache pre-warm deduplication &
  symlink guards, battery/30Hz Optical Flow caps, and complete Beyond-Epic clamping.
- Hardened D3D11 SM5.0 shared-device verification (secondary->primary fallback,
  full CB/CS/UAV unbind, failed batch detection), UNC/extended-length storage
  probing, strict CLI flag validation, and MSI uninstall PATH cleanup (`=-*PATH`).
- Unified all module/DevKit/script version tags to v2.4.1 with zero Clippy warnings.

Key Guarantees
- 100% BattlEye-Safe (Zero DLL injection, zero API hooks, zero .exe/.pak edits).
- Strict Policy Isolation: MultiplayerSafe (default) omits aggressive fog/grass/GI
  culling CVars; SinglePlayerMax enables them only when explicitly selected.
- Zero external runtime dependencies (static CRT x64 binary; no VC++ / .NET / Python).
- Multi-Storefront: Auto-detects Steam (AppID 2399830) and Xbox/Game Pass (WinGDK).
- Reversible: Automatic .pre_ark_boost.bak backups + 1-click byte-exact Restore.

Modes
- Auto Mode            : Detects GPU tier, RAM/UMA budget, display Hz, battery & Roofline.
- 1-2TF Perceived-Epic : Keeps Epic textures + sharp MipBias + Software Lumen +
                         R11G11B10 TSR (1/2 bandwidth) + clouds off + tight UMA pool guard.
- 1-2TF Max-FPS        : Strips clouds/fog, trims foliage WPO for max FPS stability.
- Balanced APU / Mid   : Balanced Software Lumen + volumetric atmosphere + VSM caching.
- Epic High-End        : Full Epic quality + VRR/G-Sync (Hz - 3) + Reflex pacing.
- 35+TF Beyond-Epic    : Tier 5 flagship suite: 200% FP16 TSR, Lumen ProbeDS=8 /
                         Rad=32 / 8K Atlas (VRAM-scaled), 8K VSM (-0.50 bias),
                         full-res GTAO & SSS, 0.50px Nanite, 10GB streaming &
                         isolated per-app NVIDIA NVAPI DRS (ArkAscended.exe).
- 4K30 HDR             : Locked 30 FPS (33.33 ms) cadence + sharp negative LOD bias.

CLI Quick Reference
  ark_boost --gui
  ark_boost audit
  ark_boost roofline
  ark_boost solve --mode=1tf-epic --policy=mp
  ark_boost solve --mode=beyond-epic --policy=mp
  ark_boost doctor --mode=beyond-epic
  ark_boost profile-diff --mode=beyond-epic
  ark_boost apply --mode=1tf-epic --policy=mp
  ark_boost nv-drs --mode=beyond-epic
  ark_boost guard --mode=1tf-epic
  ark_boost prewarm
  ark_boost watch --ticks=5 --interval-ms=2000
  ark_boost restore
  ark_boost optiflow
  ark_boost preflight-all
  ark_boost physics
  ark_boost data-bench
  ark_boost scan-storage [dir] [--export-wof]
  ark_boost backup-saves [src_dir] [out.arkz]
  ark_boost restore-saves <in.arkz> <dest_dir>
  ark_boost sys-hygiene-script
  ark_boost repair-cache [--apply]
  ark_boost export-devkit [out_dir]
  ark_boost self-test
