TuxKartBoost-Pi4 v1.0.0 — SuperTuxKart Max Settings & HyperPath-Lite Path Tracing for Raspberry Pi 4 / Pi 400
=============================================================================================================

Install on Raspberry Pi OS (64-bit / ARM64):
  sudo apt install ./tuxkartboost-pi4_1.0.0_all.deb

Launch GUI:
  tuxkartboost-pi4 --gui
  (or from Start Menu -> Games -> TuxKartBoost-Pi4)

What TuxKartBoost-Pi4 Includes:
- HyperSAT + BalTrit64 16-lane conflict-free solver for 4 profiles:
  1. pi5feel    — Pi 5-Feel 60 FPS (48-60 FPS, scale_rtts=0.67, shadows=512)
  2. max        — Pi 4 Max-Settings Compatible (ALL Max toggles ON: Bloom, Glow, Light Shafts, SSAO, SSR, Shadows 1024)
  3. hyperpath  — HyperPath-Lite Real-Time Software Multi-Bounce Path Tracing (clip-space stochastic bounce GI + glossy reflections + 360 SH9 fallback)
  4. split4     — 4-Player Split-Screen Smooth
- Non-destructive GLSL ES 3.10 / Core 3.3 shader overlay (~/.local/share/tuxkartboost-pi4/stk_overlay_data) upgrading:
  * utils/screen_space_reflection.frag (perspective-exact 4D homogeneous clip-space RayCastHyperPath, zero inner mat4*vec4)
  * IBL.frag (multi-bounce diffuse GI + Duff ONB + glossy SSR with metric thickness rejection + skybox/distance early-out)
  * tonemap.frag (HyperTSR-Lite 5-tap perceptual Reinhard CAS sharpening + Poly4 fast vignette)
  * ssao.frag (mediump linear-depth 4-sample golden-angle SAO matching STK's dtex meters contract)
- Morton23 Z-ordered 3D SH9 radiance probe baker for off-screen bounce fallback
- Parallel QD=6 Linux posix_fadvise page-cache & Mesa v3d shader-cache pre-warmer
- Reversible original backup (config.xml.tuxkartboost.orig) & 1-click restore
- Optional ZRAM/CMA/CPU governor script & GPLv3 Cortex-A72 + NEON + LTO STK build script

CLI Commands:
  tuxkartboost-pi4 --audit
  tuxkartboost-pi4 --apply --profile=hyperpath|max|pi5feel|split4
  tuxkartboost-pi4 --install-shaders
  tuxkartboost-pi4 --prewarm
  tuxkartboost-pi4 --bake-sh9
  tuxkartboost-pi4 --export-scripts
  tuxkartboost-pi4 --restore
  tuxkartboost-pi4 --launch
  tuxkartboost-pi4 --self-test

License: MIT (part of the stackC project)
