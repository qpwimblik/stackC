RustBoost v2.2.0 — Portable Rust Compile-Speed, E-Graph & SIMD Toolkit
=======================================================================

What RustBoost Installs
-----------------------
- rust_boost.exe (zero external crates, portable 64-bit CLI + dynamic LLD proxy)
- Adds RustBoost to PATH (machine-wide for admin installs, per-user for non-admin installs;
  removed cleanly on uninstall)
- Automatically detects your local rustc, host triple (Windows MSVC/GNU/ARM64, Linux, macOS),
  bundled rust-lld, llvm-profdata, llvm-objdump, CPU hybrid/uniform topology (P/E-cores),
  ISA tier (x86-64 / v2 / v3 / v4 / aarch64), RAM (up to 32 parallel jobs), sccache, and
  cargo-nextest (zero hardcoded user paths; falls back to ~/.cargo/bin when PATH is minimal).
- Applies safe, verified, reversible settings to %USERPROFILE%\.cargo\config.toml using a
  4-tier live-verified LLD ladder (linker-features=+lld -> dynamic rust_boost LLD proxy ->
  direct rust-lld -> host linker baseline). Never writes ephemeral target/ proxy paths or
  conflicting LLD flags over unmanaged custom linkers.
- Automatically restores your previous Cargo config when uninstalled.

Install Modes
-------------
  Per-machine (default, Admin): msiexec /i rust_boost.msi
  Per-user (no Admin required): msiexec /i rust_boost.msi ALLUSERS=2 MSIINSTALLPERUSER=1

Human, CI & AI-Agent Commands
-----------------------------
  rust_boost audit [--json]
  rust_boost doctor . [--json]         # Check shadowing configs, env, Cargo.toml, Defender & tools
  rust_boost project-init . [--v3] [--dry-run] [--json]
                                       # Write CI-safe zero-path multi-platform 64-bit .cargo/config.toml
  rust_boost apply [--dry-run] [--json]# Portable: 4-tier LLD + linker GC + optimal jobs
  rust_boost apply --v3                # Opt in to x86-64-v3 (AVX2+FMA+BMI2) codegen
  rust_boost apply --v4                # Opt in to x86-64-v4 (AVX-512) codegen
  rust_boost apply --native-cpu        # Opt in to host-native CPU codegen (local PC only)
  rust_boost apply --no-lld            # Keep host baseline linker with GC flags
  rust_boost restore [--json]          # Restore backup or remove RustBoost-managed lines
  rust_boost bench [--json]            # Run SIMD, BMI2 Morton, FastMod & align(64) benchmarks
  rust_boost egraph "((x * 1) + 0) + ((x * 1) + 0)" --cost=fma [--json]
  rust_boost opt-rs path\to\file_or_dir [--json]
                                       # Parallel certified E-Graph scan + FastModU32 candidates
  rust_boost prewarm . --budget-mb=512 [--json]
                                       # Parallel QD=6 Standby RAM build pre-warmer
  rust_boost measure . [--json]        # Fair pre-compiled .rlib A/B link-time & objdump audit
  rust_boost export-crate my_rt [--with-itsec] [--json]
                                       # Export standalone zero-dep rust_boost_rt v2.2.0 crate
  rust_boost pgo . [--json]            # Generate portable llvm-profdata PGO script (.ps1 / .sh)
  rust_boost defender-script . [--json]# Generate auditable Windows Defender exclusion script

Install summary log (created by installer):
  %LOCALAPPDATA%\RustBoost\install_summary.txt

License: MIT (part of the stackC project)
