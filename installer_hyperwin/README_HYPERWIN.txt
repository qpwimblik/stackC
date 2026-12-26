HYPERWIN GOVERNOR 4.6.2 + HYPERCONVERTER + HYPERRWKV CHAT (64-bit Windows 10/11)
===============================================================================

Native pure-Rust Win32 system governor, embedded PE daemon identity
("HyperWin Governor"), silent tray host, HyperConverter GPU 4K/1080p
HDR10 / Dolby Vision 8.1 / AV1 / HEVC upscaler & encoder (60 Hz & Native FPS),
HyperRWKV isolated second RWKV-7 3B latent-space chat with 2 GiB Extended Memory
& fixed RAG, DirectX iGPU/RTX router, Display/VRR/HAGS & Full Stats sparklines,
Wi-Fi scan-lock & SWAR21 Pareto DNS, Security Shield, and Sniffnet Monitor.

HYPERRWKV LATENT CHAT (hyper_rwkv_chat.exe)
-------------------------------------------
- Isolated second RWKV-7 3B (BT7M0007) chat studio stored under
  %LOCALAPPDATA%\HyperWinRWKV\ (never overwrites Deep Calc's own model/vault).
- Auto-downloads a fresh rwkv7-g1l-2.9b-Q4_K_M.gguf (~1.8 GB) from HuggingFace,
  reformats it into Deep Calc's exact BT7M0007 format, cleans temp files, and
  initializes the fixed 2048-token context, fixed RAG, and latent bridge.
- Features: saved/new/deleted chats, strict per-thread isolation, 16M-token
  (16,777,216) Coherent Memory (persistent per-thread WKV state snapshots,
  append-only SoA BalTrit64+BM25 index, 4K->64K->1M summary pyramid, and
  HyperSAT temporal fact superseding), attach/drop documents anywhere
  (.txt/UTF-16, .md, code, .html/.xml, .docx, .pptx, .xlsx, .odt, .rtf,
  .pdf w/ FlateDecode+ToUnicode), 2 GiB Extended Memory cap, GPU Soft-Thinking
  continuous latent-space reasoning (LN0(Emb) superposition + branch scoring),
  4x256 MiB (1 GiB) shared-latent Assistant Bot (1 GiB Extended Memory +
  5-stage readiness Judge S0:SEED -> S4:IN ACTION trained relative to your chats),
  live dual-model tokens/sec telemetry refreshed every 2 seconds, and opt-in
  Continuous Learning Mode (strictly OFF at system startup & idle unless
  chatting; toggle ON/OFF manually, hard-capped at <= 1 MB/s bandwidth and
  BelowNormal background priority, auto-yields while chatting).
- CLI: hyper_rwkv_chat.exe --setup-model | --status | --chat "..." | --learn-once | --self-test

HYPERCONVERTER (hyper_converter.exe)
------------------------------------
- Bundled in C:\Program Files\HyperWin Governor\hyper_converter.exe with Start
  Menu & Desktop shortcuts ("HyperConverter 4K HDR").
- 4K & 1080p HDR10 / Dolby Vision 8.1 / SDR output via direct zero-copy NVIDIA
  NVENC HEVC 10-bit or AV1 10-bit (RTX 40/50 for AV1; RTX 20/30 for HEVC/VSR).
- Output frame rate toggle: 60 Hz (Ada OFA) or Native FPS (exact source rate
  such as 23.976 / 24 / 25 / 29.97 / 30 / 50 / 59.94 fps, 1:1 frames).
- 24-bit / 96 kHz FLAC audio upscaling & frame-accurate A/V sync across formats.
- External prerequisite: FFmpeg on PATH -> winget install Gyan.FFmpeg
- Optional AI models (Real-ESRGAN / GFPGAN / AI Director):
  %LOCALAPPDATA%\Programs\HyperVideo\ (falls back to RTX VSR / CUDA if absent).
- CLI examples:
    hyper_converter.exe video input.mp4 --preset youtube4k60hdr --fps native
    hyper_converter.exe video input.mp4 --preset youtube4k60hdr --enc av1 --fps 60
    hyper_converter.exe self-test

KEY CAPABILITIES
----------------
1. Hybrid P-Core / E-Core + Win32 EcoQoS + Memory Priority Governor
2. Game Rendering Pipeline, Full Stats & 60-Sample Sparklines (Tab 2)
   - Audits live Display Hz vs max Hz, HAGS, Flip-Model, VRR, MMCSS Games,
     RTX 4050 clocks/power/PState, live net KB/s, and DLSS DLL inventory.
   - One-click [COPY FULL STATS] and [ENABLE WIN11 FLIP+VRR].
   - Auto-launches at installer Finish, promotes its Windows 11 taskbar tray
     icon automatically, and supports clean upgrades/removal via --stop-daemon.
3. Role-Aware Browser & Foreground Game Boost Guard
4. DirectX iGPU Router, RTX 4050 Thermal Slope & HyperSAT Guard
5. Wi-Fi Scan Lock, Gateway Bufferbloat Radar & SWAR21 DNS Pareto
6. Defense-in-Depth Security Shield (Tab 8)
7. BalTrit64 Search, Cold .ptz Archiver & NVMe/Crashpad Hygiene
8. NVIDIA RTX Video / VSR, Pinned 3S NV12 & Portrait 9:16 TikTok Suite (Tab 9)
   - Ping-Pong Pinned 3-Stream CUDA + `ld.global.nc.u16` UV + `-81%` H2D upload vs 2x RGBA
   - `BalTrit64` Portrait (`9:16`) Auto-ROI + TikTok HUD/Caption Ghost-Guard + `NV_OF_ROI_RECT`
   - Orientation-agnostic persistent NV12 CUDA pool + `hf_bgra_roi_to_nv12` + `AutoOrientation`
   - Fractional DWM Cadence PLL (`25->60` = 5/12 S^3 warp & `-4%` PAL Purist `speed=0.96` 6:1 144Hz lock)
   - Optimus-Safe `IDXGIFactory6` MINIMUM_POWER Desktop Duplication + `GdiRoiCapturer` fallback
   - W1.58A8 {-1, 0, +1} 0-Mul Ternary Super-Resolution + Portrait Dual-Pole Foveation (`0.50,0.42`/`0.72`)
9. Hi-Fi 24-bit / 96-192 kHz WASAPI, 8-Wide AVX2 DSP & Pro-Audio Scheduler (Tab 10)
   - Live Win32 WASAPI COM hardware prober (`IAudioClient` / `IAudioClient3`, 24-bit/48/88.2/96/192 kHz)
   - 8-Wide AVX2+FMA 31-tap Blackman-Harris half-band `2x` upsampler + `BalTrit64` silence/transient gate
   - `-0.50 dBFS` `asinh` True-Peak limiter (avoids Shared-Mode `CAudioLimiter`) + `Poly4` 2nd-order ultrasonic TPDF 24-bit dither
   - Live `audiodg.exe` P-Core affinity pinning + UAC MMCSS `Pro Audio`/`Audio` Priority=6 tuning & Foobar2000/mpv/ASIO WASAPI kit export
10. Universal Video Format/FPS, P010 HDR & Whole-System Optimality (Tab 11)
   - Live Zero-Copy D3D11<->CUDA texture registration + Ada 24 MB L2 persistence window
   - 10-bit `P010` BT.2020 HDR PQ-proxy -> `asinh` single-pass CUDA PTX (-62.5% VRAM BW vs FP16 RGBA)
   - Dual-Silicon D3D11 Video Decoder matrix (RTX NVDEC + Intel QSV HEVC 10-bit 4:2:2 / VP9 / AV1)
   - Universal Rational Cadence PLL (23.976 +1001ppm lock, 25/50 PAL 0.96, 60/72/90/120 & VFR) + `BalTrit64` 3:2 IVTC
   - BAR1/VRAM spill radar, safe >14d stale GPU cache pruning, idle helper WorkingSet trimmer & Flip+VRR+NVMe TRIM
11. Data/DB Efficiency, Memory/Pagefile, Browser Turbo & Blender/UE5 Creator (Tab 12)
   - `SoA` + `BalTrit64` 2 bpw pre-filter (-84.4% memory footprint) & SQLite WAL + 256MB mmap preset
   - Chrome/Edge Memory Saver + Sleeping Tabs + 512MB cache cap policies, TCP ECN + CUBIC + Intel iGPU browser offload
   - Blender Cycles OptiX + Unreal Engine 5 (`r.Streaming.PoolSize=2800`, `TdrDelay=20`) + Fixed 8GB `pagefile.sys` tuner
12. Extreme SIMD Math, LLVM 22 / rust-lld Compiler & Full-System Runtime (Tab 12 [MATH/COMP 3.3])
   - Host Alder Lake CPUID ISA probe (`AVX2`, `FMA`, `BMI2`, `AVX-VNNI`, `GFNI`, `ADX`, `SHA-NI`)
   - 8-wide `AVX2+FMA` Remez/Cody-Waite/Estrin `fast_asinh_8x_slice`, `fast_rsqrt_8x_slice` & `fast_exp_8x_slice`
   - Division-free Barrett/Lemire `FastModU32`, hardware `BMI2` `PDEP`/`PEXT` Morton, `#[repr(align(64))]` 8-thread P-Core pool
   - `optimizer.rs` `pow()` strength reduction (`x*x`, `sqrt`, `rsqrt`) + Rust/LLVM `rust-lld` / Cargo jobs / Large Pages + Defender exclusion & PGO kit export
13. All-Era PC Game Compatibility v3.9 & DLSS 4 / HAGS Diagnostics
   - Live HKCU Game Mode, Flip/VRR, RTX 4050 per-game GPU routing & 32-bit `~ HIGHDPIAWARE` wrappers
   - DLSS 4 / HAGS / TDR UAC repair kit & runtime/DirectX/VC++ kit export
14. Information-Theoretic Security v4.0 (IT-Sec)
   - Locked RAM (`VirtualLock`), multi-source TRNG (`BCryptGenRandom` + `RDSEED` + `RDTSC`), PTZ-LZ2 compressed OTP + zero-reuse shred ledger
   - `AVX2` Shamir (2,3) + streaming register-resident `PCLMULQDQ` Carter-Wegman GF(2^128) + AES-256-NI + `HyperSAT` equilibrium verifier
15. HyperDroid Governor v4.0 Companion Wi-Fi ADB Bridge
   - Pairs & deploys `HyperDroid_Governor.apk` (ARM64 Rust JNI + Java) over wireless ADB with Private DNS, Wi-Fi/4G handover & BT HD codecs
16. AAA Perf-per-Watt Pacer, 6 GB VRAM Auto-Tuner, BalTrit64 VRS & 32-Way rANS (v4.1)
   - `RlsLinUcb` + `HyperSAT` RTX 4050 perf-per-watt knee selector (`141` FPS VRR cap, Reflex=1) & UE5 6 GB `Engine.ini` kit
   - Entropy-aware commercial game folder `WOF` (`XPRESS8K`/`LZX`) scanner skipping `.pak`/`.mp4`/anti-cheat binaries
   - Engine suite: `BalTrit64` 2-bit VRS tile map, 64-bit `VisBuf64`, 12-byte packed geometry, SFU-free CUDA post-process & 32-way `PZR1` rANS / BC7 supercompression
17. Deep Calc AI & RWKV-7 / Inkling-2-Mini Inference Optimizer (v4.2)
   - L1d-resident `BalTrit64` RAG index (`23.9 KB` for 1,495 shards) + `PZR1` compressed vault, zero-alloc AVX2+FMA arena, KV-prefix caching & RWKV verify-first speculative escalation
   - Ollama `q4_0` KV + `MAX_LOADED_MODELS=1` + P-core hybrid CPU threading & 100% GPU `rwkv7:3b` offload

CLI OPTIONS
-----------
  hyperwin_governor.exe                          Launch GUI dashboard + tray icon
  hyperwin_governor.exe --tray                   Start silently in Windows tray
  hyperwin_governor.exe --from-installer         Post-install launch + Win11 tray promotion
  hyperwin_governor.exe --stop-daemon            Stop running tray daemon cleanly
  hyperwin_governor.exe --status                 Print live v4.2 telemetry line
  hyperwin_governor.exe --deep-ai-opt            Print Deep Calc AI memory, AVX2/CUDA & RWKV/Inkling inference bench
  hyperwin_governor.exe --aaa-v41-bench          Print v4.1 AAA Perf/W, WOF, VRS & rANS32 benchmark
  hyperwin_governor.exe --export-aaa-v41-kit     Export v4.1 UE5/WOF/Perf-per-Watt AAA kit
  hyperwin_governor.exe --game-ultra-bench       Print Hyper-Focal VRS, VisBuf64 & CUDA fused post bench
  hyperwin_governor.exe --rans32-bench           Print 32-way PZR1 rANS & BC7 supercompression bench
  hyperwin_governor.exe --full-stats             Print full multi-section report
  hyperwin_governor.exe --rtx-vsr                Print full RTX Video / VSR report
  hyperwin_governor.exe --video-fps-bench        Print Cadence, BalTrit64 & seam_trit64 FPS Lab
  hyperwin_governor.exe --video-sync-bench       Print DWM VBlank PLL & 1080p CUDA/AVX2 report
  hyperwin_governor.exe --ultra-fps-bench        Print Ultra-FPS CUDA 2D/NV12, W1.58A8, MCFI & 3D report
  hyperwin_governor.exe --nvof-fg-bench          Print Ada NVOF 144FPS Frame-Gen & Optimus DXGI/GDI report
  hyperwin_governor.exe --nv12-25to60-bench      Print Fractional 25->60/144Hz & 720p-4K NV12 CUDA report
  hyperwin_governor.exe --portrait-bench         Print TikTok/Portrait 9:16 Auto-ROI & Ping-Pong CUDA report
  hyperwin_governor.exe --audio-hifi-bench       Print Hi-Fi 24-bit/96-192kHz WASAPI, AVX2 DSP & MMCSS report
  hyperwin_governor.exe --universal-opt-bench    Print Universal P010 HDR, Zero-Copy D3D11-CUDA, FPS PLL & Sys Opt report
  hyperwin_governor.exe --creator-web-bench      Print Data/DB SoA, Browser/Web Turbo, Pagefile & Blender/UE5 report
  hyperwin_governor.exe --math-compiler-bench    Print SIMD AVX2+FMA/BMI2/Barrett Math & Rust/LLVM Compiler report
  hyperwin_governor.exe --apply-once             Apply one P/E + EcoQoS + MemPrio pass
  hyperwin_governor.exe --render-preview out.bmp
  hyperwin_governor.exe --render-preview-stats out.bmp
  hyperwin_governor.exe --render-preview-net out.bmp
  hyperwin_governor.exe --render-preview-sec out.bmp
  hyperwin_governor.exe --render-preview-vsr out.bmp
  hyperwin_governor.exe --render-preview-audio out.bmp
  hyperwin_governor.exe --render-preview-uniopt out.bmp
  hyperwin_governor.exe --render-preview-creator out.bmp
  hyperwin_governor.exe --render-preview-math out.bmp
