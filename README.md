<p align="center">
  <img src="docs/assets/social_preview.png" alt="stackC — Zero-Dependency Rust, CUDA PTX, NVENC & HyperWin Governor" width="100%" />
</p>

<h1 align="center">stackC</h1>

<p align="center">
  <a href="https://github.com/qpwimblik/stackC/actions/workflows/ci.yml"><img src="https://github.com/qpwimblik/stackC/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2dd4bf?style=flat-square" alt="MIT License" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/External_Crates-0-6f42c1?style=flat-square" alt="Zero External Crates" /></a>
  <a href="https://qpwimblik.github.io/stackC/"><img src="https://img.shields.io/badge/Showcase-GitHub_Pages-0d6efd?style=flat-square" alt="Live Showcase Site" /></a>
  <a href="https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Demo.html"><img src="https://img.shields.io/badge/PNT--3NK-Live_Demo-059669?style=flat-square" alt="PNT-3NK Live Demo" /></a>
  <a href="proofs/PNT_3NK_Asymmetric_Quota_Proof.lean"><img src="https://img.shields.io/badge/Lean_4.37.1-184_Theorems_%C2%B7_0_sorry-0ea5e9?style=flat-square" alt="Lean 4.37.1 184 Theorems 0 sorry" /></a>
  <a href="https://github.com/qpwimblik/stackC/releases/latest"><img src="https://img.shields.io/github/v/release/qpwimblik/stackC?style=flat-square" alt="Latest Release" /></a>
  <a href="https://github.com/qpwimblik/stackC/discussions"><img src="https://img.shields.io/badge/Community-Discussions-238636?style=flat-square" alt="GitHub Discussions" /></a>
  <a href="https://doi.org/10.5281/zenodo.25817050"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25817050.svg" alt="PNT-3NK v2.0 Zenodo DOI" /></a>
  <a href="https://doi.org/10.5281/zenodo.25775806"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25775806.svg" alt="HyperUnreal v4.0.1 Zenodo DOI" /></a>
  <a href="https://doi.org/10.5281/zenodo.25766101"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25766101.svg" alt="RustBoost v2.0 Zenodo DOI" /></a>
</p>

**stackC** is a zero-external-dependency Rust workspace (`edition = "2021"`) by `qpwimblik` uniting the **stackC** compiler and IDE, real-time Windows and Android system governors (**HyperWin Governor** & **HyperDroid Governor**), a GPU-accelerated 4K 60 Hz HDR10 / Dolby Vision / AV1 upscaler (**HyperConverter**), **HyperDOS 4+**, the **PTZ** archiver, **HyperSing** / **HyperMIDI** audio synthesis, deep-research engines (**sc_top_runs**), interactive 3D ray-tracing demos, and formal Lean 4 mathematical proofs.

> Zero third-party Rust crate dependencies are used across the workspace — the root `Cargo.toml` leaves `[dependencies]` empty and every crate links strictly to internal path crates. Browse the live **[stackC Showcase Site](https://qpwimblik.github.io/stackC/)**.

---

## Featured Spotlight: PNT-3NK v2.0 — Information-Theoretic 3-Noisy-Key Cryptography & Lean 4.37.1 Proof

<p align="center">
  <a href="https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Demo.html">
    <img src="docs/assets/pnt_3nk_demo.png" alt="PNT-3NK v2.0 interactive 5-tab HTML5 cryptography workbench" width="100%" />
  </a>
</p>

**PNT-3NK v2.0** is a hardened three-noisy-key asymmetric encryption and lawful quota-escrow construction (`K_C`, `K_W`, `K_R`) over **`F_p`** (`p = 998,244,353`, `g = 3`) with a zero-dependency interactive HTML5 workbench and a **pure Lean 4.37.1 `Init` proof** (**3,104 lines, 184 public theorems, 185/185 `#print axioms` clean, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms**):

- **Live 5-Tab HTML5 Workbench:** [Open on GitHub Pages](https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Demo.html) · [Local file (`PNT_3NK_Asymmetric_Quota_Demo.html`)](PNT_3NK_Asymmetric_Quota_Demo.html)
- **Machine-Verified Lean 4.37.1 Proof:** [`proofs/PNT_3NK_Asymmetric_Quota_Proof.lean`](proofs/PNT_3NK_Asymmetric_Quota_Proof.lean) (184 public theorems + `pntPrimeCtx` = 185/185 audited: 17 zero-axiom, 45 `propext`-only, 123 standard 3)
- **5-Page Formal Proof Paper:** [Read HTML on GitHub Pages](https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Proof.html) · [Download PDF (`PNT_3NK_Asymmetric_Quota_Proof.pdf`)](PNT_3NK_Asymmetric_Quota_Proof.pdf) · [IACR Preprint PDF (`PNT_3NK_IACR_ePrint.pdf`)](PNT_3NK_IACR_ePrint.pdf)
- **Zenodo Preprint / DOI:** [`10.5281/zenodo.25817050`](https://doi.org/10.5281/zenodo.25817050) ([Zenodo record](https://zenodo.org/records/25817050))
- **Exact-Arithmetic Python Verifier:** [`verify_pnt_3nk_proof.py`](verify_pnt_3nk_proof.py) (**10/10 PASS**)

| Core Security Claim | Verified Lean 4.37.1 Witness (`PNT_3NK.*`) |
| --- | --- |
| Prime field & NTT root inverse (`3⁻¹ = 332,748,118`) | `pnt_998244353_prime`, `pntPrimeCtx`, `pntPrimeCtx_inv_three` |
| Arbitrary-`freeDim` fiber & `P_W ⊥ P_R` independence | `rank_nullity_fiber_arbitrary_dim`, `projW_projR_independent` |
| 5-fold deg-`(32,1)` HSZI USS vs. Arbiter (`1/p⁵ < 2⁻¹⁴⁹`) | `ussDegL_fiber_bijection_canonical`, `read_cannot_forge_k_fold_uss_any`, `kr_self_passing_forgery_iff_exact_slope` |
| Public-seed Toeplitz 2-universality & exact LHL | `toeplitz_row_2_universal`, `lhl_from_min_entropy_and_2univ` |
| Pre-quota immunity (`q < D ⇒ I = 0 bits`) & isolation | `quota_below_D_secret_bijection_canonical`, `target_clues_independent_of_innocent` |
| Exact `O(D²)` Lagrange unlock at `q = D` | `lagrangeEvalZeroDirect_recovers_secret`, `lagrangeWeightAtZero_eq_basis_zero` |

```powershell
# Machine-check Lean 4.37.1 proof (0 errors, 0 warnings, ~5s)
lean.exe proofs\PNT_3NK_Asymmetric_Quota_Proof.lean
# Run exact-arithmetic Python stdlib verifier (10/10 PASS)
python verify_pnt_3nk_proof.py
```

---

## Visual Gallery

| HyperWin Governor | HyperDOS 4+ (3Dfx) |
| :---: | :---: |
| <img src="docs/assets/hyperwin_governor.png" alt="HyperWin Governor dashboard" width="460" /> | <img src="docs/assets/hyperdos_3dfx.png" alt="HyperDOS 4+ 3Dfx runtime" width="460" /> |
| **Pure-Rust Hyper-Focal Ray Tracer** | **HyperSing / HyperMIDI Studio** |
| <img src="docs/assets/raytracer_starlight.png" alt="Pure-Rust ray tracer starlight render" width="460" /> | <img src="docs/assets/hypersing_studio.png" alt="HyperSing Studio UI" width="460" /> |

---

## Measured Benchmarks

Measured on **NVIDIA RTX 4050 Laptop (6 GB VRAM) · Intel Core i5-12450H (4P+4E) · 16 GB RAM · Windows 11**:

| Subsystem | Metric | Result |
| --- | --- | --- |
| **Workspace Dependencies** | Third-party crates in root `Cargo.toml` | **`0`** (pure `std` + Win32 / CUDA PTX / NVENC FFI) |
| **Shader Standby Pre-Loader** | Parallel `QD=6` Win32 `PrefetchVirtualMemory` | **`2,560 MB` (`60.6%`) @ `508.6 MB/s`** (up from `32 MB` / `< 0.8%`) |
| **CUDA Module Startup** | Native Ada `sm_89` `.cubin` disk cache | **`49.44 ms` cold → `5.50 ms` warm (`9.0×` faster)** |
| **60 Hz 10-bit AV1/HEVC Recorder** | Total VRAM & per-frame pipeline time | **`31.65 MB` VRAM · `4.02 ms/frame`** (zero game hitch) |
| **Architecture & Bug Audit** | `sc_top_runs` (`U:arch(scan)` / `U:deep(bug_hunt)`) | **`100/100` (`monoliths=0, dups=0, cycles=0`) · `open=0`** |

---

## Published Research Papers (Zenodo)

| Paper | Scope | Zenodo DOI | Repository Files |
| --- | --- | --- | --- |
| **PNT-3NK v2.0** | Three-noisy-key asymmetric encryption & lawful quota-escrow over `F_p` (`p = 998,244,353`), 5-fold deg-`(32,1)` HSZI USS (`1/p⁵ < 2⁻¹⁴⁹`), Toeplitz LHL, `q < D` zero-leak bijection, and pure-`Init` Lean 4.37.1 proof (184 public theorems, 0 errors, 0 warnings, 0 `sorry`) | [10.5281/zenodo.25817050](https://zenodo.org/records/25817050) | [Proof PDF](PNT_3NK_Asymmetric_Quota_Proof.pdf) · [IACR PDF](PNT_3NK_IACR_ePrint.pdf) · [Lean 4](proofs/PNT_3NK_Asymmetric_Quota_Proof.lean) · [HTML5 Demo](https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Demo.html) |
| **HyperUnreal v4.0.1 (`HyperPath`)** | Analytic-first Software Lumen (`HyperLumen 2.0`), 3-level cross-vendor `HyperOptiFlow 2.0` + disentangled reflection flow, `HuReservoirGI`, demodulated `HyperTSR 6.0`, 22-file UE 5.0–5.7+ RDG/SM6 plugin, and UBT/Zen DDC/IoStore toolchain | [10.5281/zenodo.25775806](https://zenodo.org/records/25775806) | [PDF](docs/papers/HyperUnreal_v4_Research_Paper.pdf) · [MD](docs/papers/hyper_unreal_paper.md) · [HTML](docs/papers/hyper_unreal_paper.html) |
| **RustBoost v2.0** | Zero-dependency Rust toolchain accelerator, certified E-Graph superoptimizer (`opt-rs`), `FastModU32`, and runtime-dispatched AVX2+FMA / IT-security library (`rust_boost_rt`) | [10.5281/zenodo.25766101](https://zenodo.org/records/25766101) | [PDF](docs/papers/RustBoost_v2_Technical_Paper.pdf) · [MD](docs/papers/rust_boost_paper.md) · [HTML](docs/papers/rust_boost_paper.html) |

---

## Downloads (Windows 10/11 x64)

> **How to Explore & Repurpose with an AI:** Start with the zero-install [PNT-3NK HTML5 demo](https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Demo.html), the [Lean 4.37.1 proof](proofs/PNT_3NK_Asymmetric_Quota_Proof.lean), or the standalone booster MSIs. For **HyperWin Governor** and **`sc_top_runs` / `deep_calc`**, cloning this zero-dependency Rust workspace (`0` external crates) lets you and an AI adapt the modules directly to your own GPU, hardware, or codebase.

[![Download HyperWin Governor v4.8.9 (MSI)](https://img.shields.io/badge/Download-HyperWin_Governor_v4.8.9_(x64_.msi)-6f42c1?style=for-the-badge&logo=windows)](https://github.com/qpwimblik/stackC/releases/latest/download/HyperWin_Governor_Setup_x64.msi)
[![Download HyperDOS 4+ v4.23.0 (MSI)](https://img.shields.io/badge/Download-HyperDOS_4%2B_v4.23.0_(x64_.msi)-0d6efd?style=for-the-badge&logo=windows)](https://github.com/qpwimblik/stackC/releases/latest/download/HyperDOS4_Setup_x64.msi)

Every link below always points directly to the **latest** published GitHub Release asset:

| Installer | Version | Size | What's Included |
| --- | --- | --- | --- |
| **[HyperWin_Governor_Setup_x64.msi](https://github.com/qpwimblik/stackC/releases/latest/download/HyperWin_Governor_Setup_x64.msi)** | `v4.8.9` | `20.31 MB` | **HyperWin Governor** (First-class **`4K @ 30 Hz HDR10`** support: Win32 DisplayConfig HDR10 probe, `TV_STUCK_30HZ` HDR guard, exact 30 Hz Tropical/VBlank lock, `--apply-wukong-tsr-4k30-hdr`, 30 Hz display-matched recorder; Wukong **TSR-Ultra 2.0–6.0** + 18-key UE5.0 sanitizer, safe `16,384–24,576 MB` expandable pagefile on 16 GB RAM, **4-stage parallel `QD=6` `PrefetchVirtualMemory` shader loader**, **Ada `sm_89` `.cubin` disk cache** `9.0×` faster, **2-phase Loading-Burst/Gameplay CPU governor**, **60/30 Hz Ada NVENC 10-bit AV1/HEVC** low-VRAM `31.65 MB` recorder + **MS GameDVR 60 Hz Optimizer**, thread-safe CUDA runtime), **HyperConverter** (4K HDR10 / DoVi 8.1 / AV1 / HEVC, 60 Hz & Native FPS), **HyperRWKV** (RWKV-7 3B 16M-token coherent memory, on-manifold chat protocol, DRY + loop guards, strict web RAG, **SFB-J** summarizer, `user_info_flow.profile`, `4×256 MiB` Assistant Bot), and **Sniffnet** |
| **[hyper_unreal.msi](https://github.com/qpwimblik/stackC/releases/latest/download/hyper_unreal.msi)** | `v4.0.1` | `0.63 MB` | **HyperUnreal (`HyperPath`)** — UE 5.0–5.7+ optimizer for AMD & NVIDIA x64 (`HyperLumen 2.0`, `HyperOptiFlow 2.0`, `HyperTSR 6.0`, UBT/Zen DDC/IoStore toolchain) |
| **[wukong_boost.msi](https://github.com/qpwimblik/stackC/releases/latest/download/wukong_boost.msi)** | `v2.3.0` | `0.45 MB` | **WukongBoost** — Standalone cross-PC *Black Myth: Wukong* optimizer (MaxSAT/Roofline solver, Lumen + TSR, grounded VRAM model, DPI v2 GUI) |
| **[rust_boost.msi](https://github.com/qpwimblik/stackC/releases/latest/download/rust_boost.msi)** | `v2.2.0` | `0.47 MB` | **RustBoost** — Portable Rust compile-speed, E-Graph superoptimizer & SIMD toolkit |
| **[blood_booster.msi](https://github.com/qpwimblik/stackC/releases/latest/download/blood_booster.msi)** | `v1.3.0` | `0.58 MB` | **BloodBooster** — Portable Blood language speed, compatibility & FFI toolkit |
| **[budget_media_player.msi](https://github.com/qpwimblik/stackC/releases/latest/download/budget_media_player.msi)** | `v1.1.0` | `0.30 MB` | **Budget Media Player** — 4K HDR10 HyperTSR + Optical Flow + 96 kHz/24-bit audio for low-budget 64-bit PCs |
| **[HyperDOS4_Setup_x64.msi](https://github.com/qpwimblik/stackC/releases/latest/download/HyperDOS4_Setup_x64.msi)** | `v4.23.0` | `1.16 MB` | **HyperDOS 4+ Workstation** — retro DOS, 3Dfx, Mode 13h runtime, and ZPT Studio |
| [sae_sai_installer.msi](https://github.com/qpwimblik/stackC/releases/latest/download/sae_sai_installer.msi) | `v1.2.0` | `3.86 MB` | stackC SAE Library & Auto-Updater |
| [sc_top_runs_deep_calc.msi](https://github.com/qpwimblik/stackC/releases/latest/download/sc_top_runs_deep_calc.msi) | `v1.5.0` | `3.11 MB` | SC Bot / Deep Calc Research Engine (**SFB-J** CUDA Graph + `U:arch(scan)=100/100`) |
| [PTZ_Archiver_Setup_x64.msi](https://github.com/qpwimblik/stackC/releases/latest/download/PTZ_Archiver_Setup_x64.msi) | `v2.2.0` | `0.58 MB` | PTZ Archiver CLI & GUI |
| [HyperSing_Studio_Setup_x64.msi](https://github.com/qpwimblik/stackC/releases/latest/download/HyperSing_Studio_Setup_x64.msi) | `v1.0.0` | `0.26 MB` | HyperSing / HyperMIDI Studio |

Verify integrity with [SHA256SUMS.txt](https://github.com/qpwimblik/stackC/releases/latest/download/SHA256SUMS.txt) or browse all builds on the [Releases page](https://github.com/qpwimblik/stackC/releases/latest).

**Install Notes**
- **SmartScreen:** Because these MSIs are not EV code-signed, Windows SmartScreen may show a warning on first launch — click **More info → Run anyway** after verifying against `SHA256SUMS.txt`.
- **HyperRWKV Model Setup:** On first launch on an NVIDIA GPU system, HyperRWKV automatically downloads and formats its isolated RWKV-7 3B (`BT7M0007`) checkpoint under `%LOCALAPPDATA%\HyperWinRWKV\`. Continuous Learning Mode starts **OFF** by default and is hard-capped at `<= 1 MB/s`.
- **Optional FFmpeg (HyperConverter):** Run `winget install Gyan.FFmpeg` for GPU 4K/1080p HDR video encoding.

---

## Key Highlights

- **Zero-Dependency Rust Workspace**: Self-contained compiler, system tooling, GPU media pipelines, audio synthesis, and 3D renderers built purely on the Rust standard library and platform APIs.
- **HyperConverter (4K 60 Hz HDR10 / Dolby Vision 8.1 / HEVC / AV1)**:
  - Direct NVIDIA NVENC GPU encoding with a pre-registered CUDA input surface ring and per-slot `qpDeltaMap` ring.
  - NVIDIA Video Super Resolution (VSR) and Real-ESRGAN upscaling paths targeting `240p`/`360p`/`480p` and higher inputs up to 4K 60 Hz HDR10 / Dolby Vision 8.1.
  - Pure-Rust streaming MPEG-TS muxer preserving exact 90 kHz PTS/DTS for B-frame HEVC, paired with CFR and async audio resampling for frame-accurate A/V synchronization across all output formats.
- **HyperWin Governor & HyperDroid Governor**: Real-time Windows performance, GPU/DLSS, frame-generation, ray-tracing, and VSR optimization daemon, **HyperRWKV** (isolated RWKV-7 3B 16M-token coherent memory latent chat with `4×256 MiB` Assistant Bot, multi-format document RAG, and **Symplectic Fiber-Bundle J-Space (SFB-J)** `IWHP`/`ZCBF`/`POSSM`/`LoHA` CUDA PTX Graph shielding), plus an Android companion app (`hyperdroid_app/`) powered by a Rust `aarch64-linux-android` core.
- **HyperDOS 4+ & ZPT Studio**: Retro DOS, 3Dfx, and Mode 13h runtime environment alongside ZPT graphics studio tools.
- **PTZ Archiver & Media Synthesis**: Custom `PTZ` compression archiver (`ptz`, `ptz_gui`) and **HyperSing** / **HyperMIDI** Klatt-LF speech and music synthesis tools.
- **Formal Proofs & Research**: Autonomous codebase audit and deep-calculation engine (`sc_top_runs`, `sc_top_runs_deep_calc`), Lean 4 formal proofs, and technical manuals/papers.

---

## Workspace Crates & Binaries

### Root Crate (`stackc`)
| Binary | Purpose |
| --- | --- |
| `stackc` | `stackC` compiler |
| `stackide` | `stackC` integrated development environment |
| `sae_updater`, `build_sae_msi` | Updater and MSI installer builder |
| `ptz`, `ptz_gui` | PTZ compression archiver CLI and GUI |
| `hypersing`, `hypermidi` | Klatt-LF vocal synthesis and high-resolution MIDI rendering |
| `ecstatica_hf_models`, `hf_linpack_bench`, `hf_ecstatica_simd_demo` | Hyper-focal modeling, LINPACK benchmark, and SIMD demos |

### `crates/stackc-hyperwin`
| Binary | Purpose |
| --- | --- |
| `hyperwin_governor` | Windows system, GPU, DLSS, frame-generation, ray-tracing, and VSR optimization governor |
| `hyper_converter` | GPU 4K 60 Hz HDR10 / Dolby Vision 8.1 / HEVC / AV1 upscaler and encoder with A/V sync verification |
| `hyper_rwkv_chat` | Isolated second RWKV-7 3B (`BT7M0007`) latent-space chat studio with 16M-token coherent memory, document RAG, and `4×256 MiB` Assistant Bot |

### `crates/stackc-bot`
| Binary | Purpose |
| --- | --- |
| `sc_top_runs` | Autonomous research and optimization runner |
| `sc_top_runs_deep_calc` | Deep-calculation and architecture auditing engine |
| `build_deep_calc_msi` | MSI packager for the deep-calculation suite |

### `crates/stackc-ai` & `crates/stackc-lm`
- Internal libraries for AI inference, language modeling, and continuous video/physics synthesis research.

### `crates/stackc-dos`
| Binary | Purpose |
| --- | --- |
| `hyperdos4` | HyperDOS 4+ runtime |
| `zpt_studio`, `zpt_tool` | ZPT graphics studio and utility CLI |

### `crates/stackc-games`
Interactive 3D ray-tracing, hyper-focal rendering, and game demos:
- `tracer_2035`, `tracer_2036`
- `bark_manor`, `cafe_natter_3d`, `clover_glen`, `glome_hyperfocal_3d`
- `hyperfocal_head_teapot_studio`, `hyperfocal_play_3d`
- `lady_dancing`, `real_garden`, `solis_drift`, `whisker_isle`

### Android Companion (`hyperdroid_app/`)
- **HyperDroid Governor** Android application combining Java UI/VPN/radio telemetry services with a compiled Rust `aarch64-linux-android` native core (`hyperdroid_app/rust_core/`).

### Formal Proofs & Documentation
- [`PNT_3NK_Asymmetric_Quota_Proof.pdf`](PNT_3NK_Asymmetric_Quota_Proof.pdf) / [`PNT_3NK_Asymmetric_Quota_Proof.html`](https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Proof.html) — PNT-3NK v2.0 (Hardened & 2-Pass Proof-Audited) 3-noisy-key asymmetric encryption & lawful quota-escrow formal proof paper (5-page A4, audit matrix, 3 vector diagrams, 185/185 Lean 4.37.1 axiom audit; [PDF on Pages](https://qpwimblik.github.io/stackC/papers/PNT_3NK_Asymmetric_Quota_Proof.pdf))
- [`proofs/PNT_3NK_Asymmetric_Quota_Proof.lean`](proofs/PNT_3NK_Asymmetric_Quota_Proof.lean) — Machine-verified Lean 4.37.1 proof (pure `Init`, zero Mathlib, 3,104 lines, 184 public theorems / 185/185 audited, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms; includes Fermat's Little Theorem + Proth–Pocklington primality & non-vacuous `pntPrimeCtx : PrimeFieldCtx 998244353`, `pntPrimeCtx_inv_three`, `ussDegL_fiber_bijection_canonical`, `kr_self_passing_forgery_iff_exact_slope`, `lhl_from_min_entropy_and_2univ`, `rank_nullity_fiber_arbitrary_dim`, `lagrangeEvalZeroDirect_recovers_secret`, & `lagrangeWeightAtZero_eq_basis_zero`)
- [`PNT_3NK_Asymmetric_Quota_Demo.html`](https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Demo.html) ([repo copy](PNT_3NK_Asymmetric_Quota_Demo.html)) — Zero-dependency offline 5-tab interactive HTML5 workbench (v2.0 hardened: zero raw `K_C` on writer, 256-bit CSPRNG nonces, public-seed dual-mode LHL `IT-CERTIFIED`/`HYBRID-256`, 5-fold deg-32 USS `1/p⁵ < 2⁻¹⁴⁹`, full-transcript 256-bit `KEYMAC`, 12/12 audit)
- [`verify_pnt_3nk_proof.py`](verify_pnt_3nk_proof.py) — Exact-arithmetic Python stdlib verifier for PNT-3NK v2.0 (10/10 PASS)
- `docs/papers/HyperUnreal_v4_Research_Paper.pdf` — HyperUnreal v4.0.1 (`HyperPath`) technical note (Zenodo: [`10.5281/zenodo.25775806`](https://zenodo.org/records/25775806))
- `docs/papers/RustBoost_v2_Technical_Paper.pdf` — RustBoost v2.0 technical note (Zenodo: [`10.5281/zenodo.25766101`](https://zenodo.org/records/25766101))
- `proofs/PNT_BNK_Proof.lean` — Lean 4 proof
- `proofs/Lattice_Weakness_Proof.lean` — Lean 4 proof
- `docs/hyper_focal_neural_optimization_paper.html` — Research paper on hyper-focal neural optimization
- `stackC_AI_Manual.pdf` / `stackC_AI_Manual.html` — Technical manual
- `stackC_Why_Optimal_For_AI_Guide.pdf` / `stackC_Why_Optimal_For_AI_Guide.html` — Architecture guide

---

## Quick Start

### Prerequisites
- **Rust** toolchain supporting `edition = "2021"`
- **Windows 10/11 x64** for Windows GUI, governor, and NVENC binaries
- *(Optional)* **NVIDIA GPU** with CUDA/NVENC support and **FFmpeg** for GPU video upscaling and encoding

### Build & Test
```powershell
# Build the stackC compiler with full LTO optimizations
cargo build --profile release-max --bin stackc

# Build HyperWin Governor and HyperConverter
cargo build --profile release-max -p stackc-hyperwin

# Run HyperWin / HyperConverter unit tests
cargo test -p stackc-hyperwin

# Run HyperConverter self-test
.\target\release-max\hyper_converter.exe self-test
```

---

## Repository Layout

```text
stackC/
├── Cargo.toml                 # Zero-dependency workspace manifest
├── src/                       # Core stackc library and root binaries
├── crates/
│   ├── stackc-ai/             # AI & synthesis research library
│   ├── stackc-bot/            # sc_top_runs & deep_calc engines
│   ├── stackc-dos/            # HyperDOS 4+ & ZPT tools
│   ├── stackc-games/          # 3D ray-tracing & game demos
│   ├── stackc-hyperwin/       # HyperWin Governor & HyperConverter
│   └── stackc-lm/             # Language model core library
├── stdlib/                    # stackC standard library
├── selfhost/                  # Self-hosting compiler components
├── examples/                  # Language & feature examples
├── tests/                     # Test suite
├── apps/                      # Companion applications
├── hyperdroid_app/            # Android HyperDroid Governor (Java + Rust)
├── docs/                      # Research papers & documentation
├── proofs/                    # Formal Lean 4 proofs
├── installer/                 # Windows installer definitions
├── installer_hyperwin/        # HyperWin Governor installer assets
├── installer_pi400/           # Pi 400 installer assets
└── installer_ptz/             # PTZ Archiver installer assets
```

---

## Feedback & Contact

Thoughts, feedback, questions, and suggestions on **stackC** are very welcome:

- **Email:** [qpwimblik@hotmail.co.uk](mailto:qpwimblik@hotmail.co.uk)
- **GitHub Discussions:** [qpwimblik/stackC/discussions](https://github.com/qpwimblik/stackC/discussions)
- **GitHub Issues:** [qpwimblik/stackC/issues](https://github.com/qpwimblik/stackC/issues)
- **Showcase Site:** [qpwimblik.github.io/stackC](https://qpwimblik.github.io/stackC/)

---

## License

This project is licensed under the **[MIT License](LICENSE)** — Copyright (c) 2026 Quoss Pliagiaous Wimblik (`qpwimblik`).
