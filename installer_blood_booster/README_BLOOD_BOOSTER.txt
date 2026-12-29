BloodBooster v1.3.0 — Portable Blood Language Speed, Compatibility & FFI Toolkit
===================================================================================

What BloodBooster Installs
--------------------------
- blood_booster.exe (zero external crates, portable 64-bit CLI + symlink/copy clang/lld proxy)
- Adds BloodBooster to PATH (machine-wide for admin installs, per-user for non-admin installs;
  removed cleanly on uninstall).
- Detects both anomalyco/blood (`blood`) and jkindrix/blood (`bloodc`), Clang 16+, lld-link /
  ld.lld, wasm-ld (wasm32-freestanding), llvm-objdump, MSVC Build Tools + Windows SDK, CPU
  hybrid topology (P/E cores + p_core_mask), full ISA tier (AVX2/FMA/BMI2/AVX-512/AVX-VNNI/
  GFNI/AES/SHA), RAM, and %LOCALAPPDATA%\blood\cache.
- Automatically guards older 64-bit CPUs against SIGILL crashes by setting BLOOD_CPU=generic
  when AVX2/FMA/BMI2 are absent (auto-vectorized FMA+BMI2 smoke-tested and reversible).
- Single-binary portable C-ABI FFI runtime (zero SIGILL on pre-AVX2 CPUs) dispatching full
  AVX2+FMA math (subnormal-safe rsqrt, alias-safe sincos), 4-wide 106-bit EFT sum2/dot2,
  dot_f32, saxpy_f32, rmsnorm_f32, softmax_f32, 64-way W1.58A8 BalTrit64 GEMV, Goldilocks
  F_p multiply, Poly4 Snake-Chebyshev SWAR, 32-byte AVX2 xor_bytes, streaming PCLMULQDQ GHASH,
  and 32-wide PSHUFB Shamir at runtime on modern CPUs.
- 4-worker clause-sharing SAT portfolio (`--strategy=portfolio`), 32-way parallel rANS `PZR1`
  `pack`/`unpack`, hybrid P-core affinity `run-boosted --pin-pcores --prewarm`, and memoized
  certified E-Graph .blood optimizer supporting multi-statement & `async fn` bodies.

Install Modes
-------------
  Per-machine (default, Admin): msiexec /i blood_booster.msi
  Per-user (no Admin required): msiexec /i blood_booster.msi ALLUSERS=2 MSIINSTALLPERUSER=1

Human, CI & AI-Agent Commands
-----------------------------
  blood_booster audit [--json]
  blood_booster doctor . [--json]
  blood_booster apply [--cpu=auto|generic|v3|v4|native] [--dry-run] [--json]
  blood_booster restore [--json]
  blood_booster project-init . [--dry-run] [--json]
  blood_booster agent-skill . [--json]         # Writes BLOOD_BOOST_SKILL.md (skill.copy flow)
  blood_booster opt-blood path\to\dir [--json] # Parallel certified E-Graph + FastModU32 scan
  blood_booster egraph "((x * 1) + 0) + ((x * 1) + 0)" [--json]
  blood_booster verify-sat "<cnf_file|cnf|preset>" [--strategy=auto|cdcl|probsat] [--json]
  blood_booster prewarm . --budget-mb=512 [--json]
  blood_booster measure . [--json]
  blood_booster bench [--json]
  blood_booster run-boosted [--bloodc] -- <args...>
  blood_booster export-ffi ./blood_boost_rt [--with-itsec] [--json]
                                               # Full AVX2+FMA, BMI2, PCLMULQDQ, 32-wide Shamir C11 + Blood FFI
  blood_booster defender-script . [--json]
  blood_booster toolchain-script . [--json]

Install summary log (created by installer):
  %LOCALAPPDATA%\BloodBooster\install_summary.txt

License: MIT (part of the stackC project)
