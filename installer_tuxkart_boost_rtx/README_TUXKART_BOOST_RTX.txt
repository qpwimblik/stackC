TuxKartBoost-RTX v1.0.0 — SuperTuxKart 1.5 HyperPath Graphics & XPBD Physics Booster
===================================================================================

Standalone zero-external-crate, static-CRT Windows x64 dashboard & CLI for boosting
SuperTuxKart 1.5 on RTX laptops/desktops (1080p 144Hz & 4K HDR) via a 100%
non-destructive SUPERTUXKART_DATADIR NTFS-junction overlay (never modifies Program Files!).

Graphics Upgrades (8 Drop-In GLSL Shaders on OpenGL 4.6 Antarctica PBR — STK 1.4 & 1.5 Safe):
- 2-Ray HyperPath Multi-Bounce Diffuse GI + Adaptive 1-2 Ray Glossy SSR with metric thickness rejection (IBL.frag)
- Perspective-Exact 4D Homogeneous Clip-Space RayCastHyperPathRtx (utils/screen_space_reflection.frag)
- 8-Step Metric 4D Clip-Space Tire & Bumper Contact Shadows on shadowless (sunlight.frag), Witness PCF (sunlightshadow.frag), and NaN-safe PCSS soft shadows (sunlightshadowpcss.frag)
- 8-Sample Golden-Spiral Horizon-Based Multi-Bounce GTAO with uniform 2x2 quad derivatives (ssao.frag)
- 5-Tap Perceptual Reinhard Structure-Tensor Anisotropic EWA + AgX Filmic Tonemapping (tonemap.frag)
- Symmetric Depth-Weighted Optical-Flow Nitro Boost with zero off-boost overhead (motion_blur.frag)

Cross-RTX-System Compatibility & Runtime Safety:
- Adaptive tiering for 4GB / 6-8GB / 10-32GB RTX GPUs across 1080p, 1440p/Ultrawide, 4K HDR & 60-360 Hz
- Writes complete <Video>/<GFX> settings (max_fps, vsync, pcss, Degraded_IBL, non_ge_fullscreen_desktop, max_texture_size)
- Uninstall-registry, Steam, custom-drive & --stk-dir=<path> discovery; fresh-install config.xml seeding
- Optimus Eco/Sleep detection + battery warning + Windows High-Performance dGPU preference
- Native Win32 UTF-16 NTFS junctions (FSCTL_SET_REPARSE_POINT; Unicode/space/& safe) with non-NTFS copy fallback
- Smart affinity pinning: AMD X3D V-Cache CCD, Intel Hybrid P-cores, multi-group safe (>64 threads)
- Launches with --render-driver=gl and blocks config/overlay mutation while supertuxkart.exe is running

Physics Presets (Bullet-Calibrated Critically-Damped Progressive Suspension + Drift & Solver Tuning):
- Online-Safe (leaves kart_characteristics.xml & stk_config.xml 100% untouched)
- Pro Grip & Precision Drift (k=360, wdr=44, wdc=22, time-till-max=0.34, solver-iterations=8)
- Hyper-Velocity 144Hz Turbo (k=420, wdr=48, wdc=26, time-till-max=0.28, solver-iterations=8)
- Realistic Heavy Sim-Kart (k=310, wdr=40, wdc=20, time-till-max=0.44, solver-iterations=8)

CLI Commands:
  tuxkart_boost_rtx --gui | audit | self-test | apply [--gfx=rtx144|cinema4k|esports|balanced] [--phys=online|progrip|turbo|simheavy] [--stk-dir=<path>]
  tuxkart_boost_rtx build-overlay [--phys=...] [--stk-dir=<path>] | prewarm | launch [--stk-dir=<path>] | restore

Automatic 1-time config.xml backup (config.xml.tuxkartboost_rtx.orig) & 1-click restore.
License: MIT (part of the stackC project)