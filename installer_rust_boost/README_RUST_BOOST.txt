RustBoost v2.1.0 — Portable Rust Compile-Speed, E-Graph & SIMD Toolkit
=======================================================================

What RustBoost Installs
-----------------------
- rust_boost.exe (zero external crates, portable x86-64 Windows CLI + dynamic LLD proxy)
- Adds RustBoost to PATH (machine-wide for admin installs, per-user for non-admin installs;
  removed cleanly on uninstall)
- Automatically detects your local rustc, host triple (msvc or gnu), bundled rust-lld.exe,
  llvm-profdata.exe, llvm-objdump.exe, CPU hybrid/uniform topology (P/E-cores), ISA tier
  (x86-64 / v2 / v3 / v4), RAM, sccache, and cargo-nextest (zero hardcoded user paths).
- Applies safe, verified, reversible settings to %USERPROFILE%\.cargo\config.toml using a
  4-tier live-verified LLD ladder (linker-features=+lld -> dynamic rust_boost LLD proxy ->
  direct rust-lld.exe -> host linker baseline).
- Automatically restores your previous Cargo config when uninstalled.

Install Modes
-------------
  Per-machine (default, Admin): msiexec /i rust_boost.msi
  Per-user (no Admin required): msiexec /i rust_boost.msi ALLUSERS=2 MSIINSTALLPERUSER=1

Common Commands
---------------
  rust_boost audit
  rust_boost doctor .                  # Check shadowing configs, Defender, RAM & tools
  rust_boost project-init . [--v3]     # Write CI-safe zero-path .cargo/config.toml
  rust_boost apply                     # Portable: 4-tier LLD + linker GC + optimal jobs
  rust_boost apply --v3                # Opt in to x86-64-v3 (AVX2+FMA+BMI2) codegen
  rust_boost apply --v4                # Opt in to x86-64-v4 (AVX-512) codegen
  rust_boost apply --native-cpu        # Opt in to host-native CPU codegen (local PC only)
  rust_boost apply --no-lld            # Keep MSVC/GNU baseline linker with GC flags
  rust_boost restore                   # Restore backup or remove RustBoost-managed lines
  rust_boost bench                     # Run SIMD, BMI2 Morton, FastMod & align(64) benchmarks
  rust_boost egraph "((x * 1) + 0) + ((x * 1) + 0)" --cost=fma
  rust_boost opt-rs path\to\file_or_dir # Certified E-Graph scan + FastModU32 candidates
  rust_boost prewarm . --budget-mb=512 # Parallel QD=6 Standby RAM build pre-warmer
  rust_boost measure .                 # Real A/B link-time & llvm-objdump instruction audit
  rust_boost export-crate my_rt        # Export standalone zero-dep rust_boost_rt v2.1 crate
  rust_boost export-crate my_rt --with-itsec  # Include ITS TRNG, CW-MAC & Shamir (k,n)
  rust_boost pgo .                     # Generate portable llvm-profdata PGO build script
  rust_boost defender-script .         # Generate auditable Windows Defender exclusion script

Install summary log (created by installer):
  %LOCALAPPDATA%\RustBoost\install_summary.txt

License: MIT (part of the stackC project)
