WukongBoost v2.3.0 — Standalone Cross-PC Black Myth: Wukong Optimizer (Any 64-bit PC)
======================================================================================

New in v2.3.0 (Deep Bug & Optimization Audit)
---------------------------------------------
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
