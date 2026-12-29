Budget Media Player v1.1.0 — 4K HDR10 HyperTSR + Optical Flow + 96kHz/24-bit
===========================================================================

Built specifically for very low-budget 64-bit Windows PCs (Intel N100/Celeron/UHD,
AMD Vega iGPUs, 4-8 GB RAM, no NVIDIA/CUDA required).

Core Technologies (Zero External Crates)
----------------------------------------
- Zero-CUDA Direct3D 11 + HLSL SM5.0/SM4.0 pipeline (runs on every DX10+ GPU & WARP,
  explicit no-cull rasterizer, 4-tier swapchain ladder, per-monitor DPI v2)
- Video HyperTSR: 5-tap Catmull-Rom bicubic + 4D Glome S^3 temporal history +
  zero-halo clamped micro-clarity sharpening (clean sRGB feedback loop)
- 1/8-Resolution Bidirectional Optical Flow: Flow-Before-4K synthesis at continuous
  fractional time t in [0,1] for ANY screen refresh rate (30/60/75/120/144 Hz / VRR),
  curved 3-frame trajectory, scene-cut blend safeguard & static-subtitle lock
- Fused 4K HDR10 Output: Rec.709 -> Rec.2020 + branchless asinh highlight expansion
  + ST.2084 PQ into R10G10B10A2_UNORM (single-pass present, automatic SDR fallback)
- 96 kHz / 24-bit Hi-Fi Audio: 31-tap Blackman-Harris half-band 2x AVX2+FMA
  upsampler (48->96 kHz), 16-tap Kaiser sinc (arbitrary rate -> 96/48 kHz),
  BalTrit64 silence gate, optional S^3 Harmonic Air, asinh true-peak limiter
  (-0.5 dBFS), 24-bit ultrasonic noise-shaped dither, and WASAPI Exclusive /
  Shared (f32/i16, mono/stereo/surround) audio-master A/V sync
- Native Windows Media Foundation decode (NV12/YUY2/I420/IYUV/RGB32 + F32/PCM,
  macroblock height alignment & IMF2DBuffer pitch) + pure-Rust WAV + hidden
  FFmpeg universal fallback (MKV, WebM, FLV, TS, OGG, Opus, AVI, 10-bit)

Install Modes
-------------
  Per-machine (default, Admin): msiexec /i budget_media_player.msi
  Per-user (no Admin required): msiexec /i budget_media_player.msi ALLUSERS=2 MSIINSTALLPERUSER=1

Keyboard & Mouse Controls
-------------------------
  Space               Play / Pause
  O or Ctrl+O         Open video or audio file (or drag & drop onto window)
  D                   Play built-in live HDR / Optical Flow / 96kHz demo
  F11 / Alt+Enter     Toggle Fullscreen (or double-click window)
  Left / Right        Seek -/+ 5s (hold Shift for -/+ 30s)
  Up / Down / Wheel   Volume
  M                   Mute
  H                   Toggle HDR10 output
  T                   Toggle Video HyperTSR
  G                   Toggle Optical Flow frame generation
  A                   Cycle Audio Air Mode (Purist / NaturalAir / WarmMaster)
  Q                   Cycle Quality Tier (Auto / Ultra4K / Balanced / Eco)
  Esc                 Exit Fullscreen / Quit

CLI Diagnostics
---------------
  budget_media_player --audit                 # Probe GPU, display Hz/HDR10, WASAPI & MF
  budget_media_player --bench                 # Live 1080p->4K HDR10 + 96kHz/24-bit benchmark
  budget_media_player --probe <file>          # Open & decode first packets to verify playback
  budget_media_player --verify-render <file>  # Decode + D3D11 render + pixel readback check
  budget_media_player --demo                  # Launch straight into live demo

License: MIT (part of the stackC project)
