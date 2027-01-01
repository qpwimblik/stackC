ArkBoost v2.2.0 — Universal ARK: Survival Ascended (UE 5.5) Optimizer
====================================================================

Designed to deliver "Perceived-Epic" visuals and crash-free stability on
1-2 TFLOP no-dGPU / iGPU systems (Intel UHD / Iris Xe, AMD Vega / 660M / 680M)
while scaling seamlessly to strong APUs, handhelds, and 35+ TFLOP flagship
RTX 4070S+/4080/4090/5080/5090 & RX 7800 XT/7900 XTX/9070 XT systems.

New in v2.2.0
- Data Efficiency, Storage & Streaming Suite: unprivileged NVMe/SATA/HDD
  detection, amortized UE 5.5 streaming/Nanite/VT/Lumen-card CVars, and
  storage-QD priority-tiered standby pre-warming (.exe/.utoc/.pak + PSO).
- BalTrit64 + 12 KB Shannon entropy scanner (scan-storage --export-wof) for
  reversible transparent NTFS WOF LZX/XPRESS8K compression.
- Crash-proof 32-way parallel PZR1 + SHA-256 save-world archiver (backup-saves
  / restore-saves) & live BC7/BC6H supercompression pre-flight (data-bench).
- 15-signal Doctor (adds 15_DATA_STREAMING), GUI audit cache, and 12-file
  ARK DevKit HyperPath + HyperPhysics + HyperData plugin exporter.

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
  ark_boost physics
  ark_boost data-bench
  ark_boost scan-storage [dir] [--export-wof]
  ark_boost backup-saves [src_dir] [out.arkz]
  ark_boost restore-saves <in.arkz> <dest_dir>
  ark_boost repair-cache [--apply]
  ark_boost export-devkit [out_dir]
  ark_boost self-test
