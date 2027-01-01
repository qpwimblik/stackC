HyperCutout v1.6.0 — Cinema Non-Blue-Screen 2-/3-Layer Video Studio & Encoder
=================================================================================

Overview
--------
HyperCutout composites a cut-out presenter (no green/blue screen required) onto:
  * Built-in 3-Layer Starter Studio Backgrounds (Sunlit Loft, Soft Office, Dark Podcast,
    Golden Sunset, Neon Stage) with zero downloads
  * Any PICTURE background in 2-Layer (Fast) or 3-Layer (Depth Occluder + Inpainted Far Plate)
  * Any VIDEO background in 2-Layer (Dynamic Live Relighting)

What's New in v1.6.0
--------------------
  * Forensic Audit Hardening (Waves 1, 2 & 3 — 80 Verified Fixes):
      - GPU / CUDA / NVENC: Maxwell/Pascal sm_50 PTX compatibility (.version 6.0),
        even-dimension + 16K guards, multi-GPU CUDA/DXGI adapter selection, CUDA
        driver-versioned cubin cache, zero-leak CUDA context/DLL/pinned/VRAM cleanup,
        NVENC 13.0+ zero-copy gating, error propagation on drain, 1-frame verified
        FFmpeg HW encoder probing across all adapters.
      - Optical & Matting Accuracy: resolution-normalized bokeh/wrap/feather radii
        across CPU/CUDA/D3D11, smooth Vogel disc bokeh, unbiased vertical blur rounding,
        weighted 8-sector light probe fix, multi-face topology seeding, persistent
        ORT DLL cache with explicit float/float16 validation, bilinear depth upsample,
        f32 EMA adaptive convergence, and masked Auto-Match Scene.
      - Encoder & Media Reliability: RAII child/temp-file guards with FFmpeg stderr
        capture, dynamic H.264 level (4.2/5.1/5.2), bg audio ducked mix across MP4 &
        VP9 alpha WebM, HEVC TS AU count check + voice-master-preserving fallback,
        full VFR/real-frame loop, border-free auto-reframe via subject_offset_x,
        wall-clock paced webcam recording, batch stem collision disambiguation,
        rotating thread-safe session log, and streaming ONNX integrity verification.
      - Studio UI, Preview & Windows Packaging: aspect-matched preview canvas,
        manual brush fix on GPU Clean-Plate, millisecond frame-step bucket, separate
        encode/model-install message channels with clean cancel+join on close,
        fixed-point bilinear preview scaling, positive-only Simple Edge Polish,
        embedded window icon, DPI-aware sizing & WM_GETMINMAXINFO, standalone
        "Open With" file loading, hardened Win10/11 long-path UTF-8 manifest, and
        upgrade-safe MSI installer with downgrade blocking & complete ErrorDlg.

What's New in v1.5.0
--------------------
  * Massive Performance Upgrades:
      - Multi-core worker scaling (`hc_worker_threads()`, 2-12 cores) across CPU
        matting, bokeh, blur, reframing, and BT.709 color conversion
      - Cache-line sequential O(1) sliding-window vertical CPU box blur
      - 4-tile parallel O(1) GPU sliding-window blur kernels + full pinned-DMA
        async staging for FG, alpha, BGRA, and YUV transfers
      - Multi-threaded fixed-point integer BT.709 BGRA -> NV12 converter
      - D3D11 SM5.0 USAGE_DYNAMIC + WRITE_DISCARD per-frame texture/CB uploads
      - Lazy ORT/DirectML init in PreviewSession (instant startup!) + persistent
        Media Foundation video stream reader for smooth random-access scrubbing
  * Universal Windows Hardware, Media & Player Compatibility:
      - Native ZERO-FFMPEG Windows Media Foundation H.264 MP4 encoder
        (`IMFSinkWriter`, `--codec mf-h264`, HW/SW MFT auto-fallback) and
        persistent `MfVideoStreamReader` / `mf_probe_video_meta`
      - 3-tier resilient reader (FFmpeg HW -> FFmpeg SW -> Windows MF)
      - Vendor-gated FFmpeg HW encoder probing (prevents AMD/Intel/NVIDIA stub
        encoder crashes!)
      - Apple QuickTime / iOS / Chrome HEVC `hvc1` MP4 tag + H.264 High@4.2
      - SDK-verified MF/WIC COM vtable fixes, negative/padded RGB32 stride,
        multi-camera non-IR fallback & video-processing enabled for YUY2/NV12/MJPG
      - WIC EXIF auto-orientation (all 8 transforms) for phone/DSLR photos
      - DXGI high-performance adapter selection + D3D11 HLSL SM5.0 GPU Clean-Plate
        `S^3` matte shader for AMD & Intel GPUs
      - Expanded FFmpeg & exe-relative ONNX model discovery + `--compat-check`
      - 9-check `--self-test` verifying zero-FFmpeg MF round-trip & `hvc1` tag

What's New in v1.4.0
--------------------
  * Major Core Matting Effectiveness Upgrades (CPU & CUDA PTX v1.4):
      - Full 3-channel RGB 3x3 covariance Color Guided Filter (snaps hair/edges on
        isoluminant foreground/background boundaries)
      - Face-anchored connected-component topology cleanup (removes detached room
        clutter islands and fills enclosed torso holes)
      - Clean-Plate exposure & white-balance drift compensation (trimmed median RGB
        gain across 96 border pixels) + pixel-exact clean-plate foreground unmixing
      - 12+4 cluster GrabCut-style S3 Adaptive matting (100% GPU kernel path)
      - 4-thread RVM high-res upsampling & progressive background learning
  * Zero-Stall GPU Pipeline & Optical Quality Upgrades:
      - Zero full-frame alpha D2H transfer: GPU per-CTU Alpha-QP & scene stats
        kernel downloads only ~2 KB qp_map + 48 B stats
      - Dedicated CUDA stream + pinned host staging + O(1) sliding-window GPU blur
      - Zero-allocation 3-slot recycled ring buffer pool + FFmpeg -hwaccel auto
      - Bilinear subject resampling when scaled/shifted + soft 3-tap grounded
        contact shadow (parity across CPU, CUDA PTX, and D3D11 HLSL)
      - Precomputed LUT + 4-thread disc bokeh & 3-channel guided L2 occluder mask
      - Studio UI live Webcam toggle button (`Cam` / `LIVE`) + steady-state FPS telemetry
      - Self-test [2/8] Matting Effectiveness QA & Full-GPU 1080p E2E benchmark

What's New in v1.3.0
--------------------
  * Approachable [Simple | Pro] Studio UI (defaults to Simple Mode):
      - 3 numbered media cards with live 80x45 thumbnails
      - 5 instant Starter Studio background swatches
      - One-click AUTO-MATCH SCENE button
      - 3 friendly sliders (Background Blur, Lighting Blend, Edge Polish)
      - 1-click "+ Install AI Models" button (downloads RVM + Depth-Anything-V2 ONNX)
      - Creator Export Presets: YouTube 1080p, YouTube 4K, Shorts 9:16, Square 1:1,
        Alpha WebM (VP9 yuva420p), Matte+Fill (side-by-side)
      - Voice Master -14 LUFS broadcast audio toggle (highpass + denoise + loudnorm)
      - Draggable [In / Out] Trim handles on timeline & 4-corner subject framing handles
      - 40-step Undo/Redo (Ctrl+Z / Ctrl+Y), .hcut project Save/Load (Ctrl+S / Ctrl+O)
      - Shortcut Help Overlay (? / F1) & rotating 1 MB session log
  * Cinema Optical Compositor (CUDA PTX v1.3 / D3D11 SM5.0 / CPU parity <= 3 u8):
      - Original-room wall spill unmixing from semi-transparent hair
      - Skin-safe exposure matching & directional left/right 8-sector split irradiance
      - 2-band linear-light wrap (tight hair wrap + wide atmospheric spill)
      - Disc bokeh with specular highlight bloom for static plates
      - GPU/CPU edge choke & feather + manual L2 Brush (+FG / -BG)
      - 10-bit triangular dithering on P010LE & container-level BT.709 color tags
  * Native Windows Zero-FFmpeg Input & Live Webcam:
      - Windows WIC image decoder (PNG/JPG/WebP/TIFF/BMP)
      - Windows Media Foundation video frame probe/seek & Live UVC Webcam capture
      - Multi-frame Clean Plate averaging (up to 6 empty-room frames)
      - Embedded PE Icon, VERSIONINFO 1.3.0.0 & Per-Monitor-V2 DPI manifest

Keyboard Shortcuts
------------------
  Space              Play / Pause preview
  1 - 5              Result / Compare Wipe / Cutout Alpha / Quality QP-ROI / Depth Split
  W / G / R          Toggle Compare Wipe / Rule-of-Thirds Grid / Reset Framing
  I / O              Set Trim In / Out point
  Ctrl+Z / Ctrl+Y    Undo / Redo (40 steps)
  Ctrl+S / Ctrl+O    Save / Load .hcut project
  Ctrl+E             Start Export Video
  ? / F1             Toggle Keyboard Shortcuts overlay
  Esc                Close help overlay or cancel active encode

CLI Examples
------------
  hyper_cutout --audit
  hyper_cutout --bench
  hyper_cutout --verify-gui
  hyper_cutout --self-test
  hyper_cutout --install-models
  hyper_cutout --qa-sheet qa.bmp
  hyper_cutout --webcam-record live.mp4 --seconds 5 --starter-bg office
  hyper_cutout --demo-encode shorts.mp4 --export-preset shorts --starter-bg sunset --auto-match
  hyper_cutout --batch ./clips ./out --export-preset yt1080 --starter-bg loft --auto-match
  hyper_cutout --encode --subject me.mp4 --bg room.jpg --clean-plate-frame0 --auto-match --out final.mp4
