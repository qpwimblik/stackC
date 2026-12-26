# stackC

**stackC** is a zero-external-dependency Rust workspace (`edition = "2021"`) by `qpwimblik` uniting the **stackC** compiler and IDE, real-time Windows and Android system governors (**HyperWin Governor** & **HyperDroid Governor**), a GPU-accelerated 4K 60 Hz HDR10 / Dolby Vision / AV1 upscaler (**HyperConverter**), **HyperDOS 4+**, the **PTZ** archiver, **HyperSing** / **HyperMIDI** audio synthesis, deep-research engines (**sc_top_runs**), interactive 3D ray-tracing demos, and formal Lean 4 mathematical proofs.

> Zero third-party Rust crate dependencies are used across the workspace — the root `Cargo.toml` leaves `[dependencies]` empty and every crate links strictly to internal path crates.

---

## Key Highlights

- **Zero-Dependency Rust Workspace**: Self-contained compiler, system tooling, GPU media pipelines, audio synthesis, and 3D renderers built purely on the Rust standard library and platform APIs.
- **HyperConverter (4K 60 Hz HDR10 / Dolby Vision 8.1 / HEVC / AV1)**:
  - Direct NVIDIA NVENC GPU encoding with a pre-registered CUDA input surface ring and per-slot `qpDeltaMap` ring.
  - NVIDIA Video Super Resolution (VSR) and Real-ESRGAN upscaling paths targeting `240p`/`360p`/`480p` and higher inputs up to 4K 60 Hz HDR10 / Dolby Vision 8.1.
  - Pure-Rust streaming MPEG-TS muxer preserving exact 90 kHz PTS/DTS for B-frame HEVC, paired with CFR and async audio resampling for frame-accurate A/V synchronization across all output formats.
- **HyperWin Governor & HyperDroid Governor**: Real-time Windows performance, GPU/DLSS, frame-generation, ray-tracing, and VSR optimization daemon, plus an Android companion app (`hyperdroid_app/`) powered by a Rust `aarch64-linux-android` core.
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
- **GitHub Issues:** [qpwimblik/stackC/issues](https://github.com/qpwimblik/stackC/issues)
