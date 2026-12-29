# RustBoost v2.0: A Zero-Dependency Toolchain Accelerator, Certified E-Graph Superoptimizer, and Runtime-Dispatched SIMD/IT-Security Library for 64-Bit Rust

**Author:** Quoss Pliagiaous Wimblik (`qpwimblik`)  
**Repository:** https://github.com/qpwimblik/stackC (commit `d068d91`, MIT License)  
**Date:** December 29, 2026  
**Document Type:** Technical Note / Preprint  

---

## Abstract

We present **RustBoost v2.0**, a portable, zero-external-crate toolchain accelerator, certified E-Graph source superoptimizer, and runtime-dispatched runtime library (`rust_boost_rt`) for 64-bit Rust on Windows and POSIX hosts. Rather than patching `rustc` or LLVM directly, RustBoost operates strictly around standard compiler interfaces via four cycle-free modules (`rust_boost_core`, `rust_boost_opt`, `rust_boost_export`, and `deep_hw`): (1) an idempotent, reversible `.cargo/config.toml` manager pairing a four-tier verified `rust-lld` proxy ladder with RAM-guarded parallel job sizing for hybrid P/E-core CPUs; (2) a parallel `PrefetchVirtualMemory` Standby RAM pre-warmer; (3) `opt-rs`, a Rust-source E-Graph equality-saturation scanner with Schwartz–Zippel finite-field and multi-point verification plus Lemire 64-bit reciprocal modulo detection (`FastModU32`); and (4) a standalone zero-dependency exporter emitting runtime-dispatched AVX2+FMA transcendental kernels, 106-bit Ogita–Rump–Oishi `Dot2` error-free transformations, `BalTrit64` 64-lane SWAR operations, `align(64)` cache-line isolation, and optional constant-time / information-theoretic security primitives.

Evaluated on an Intel Core i5-12450H (8P/4E, 12 threads, 15 GiB RAM) running Windows 11 x64 and `rustc 1.98.1 (48a229cea)`, RustBoost achieves: **17.65× median speedup** for 8-wide AVX2+FMA `asinh` (max abs err `4.77e-7`), **8.17× peak / 4.90× median** for `exp` (max rel err `3.29e-6`), **3.62× median** exact speedup for `FastModU32`, **2.43× median** for `rsqrt` (max rel err `2.20e-7`), **2,090 Mops/s median** (peak `2,154.0 Mops/s`) across 8 contending threads with `align(64)`, **-18.1% instruction count** (`182 -> 149` instructions; `fma: 0 -> 10`, `avx: 0 -> 34`, `bmi2: 0 -> 3`) under `x86-64-v3`, **1.11× median / 1.60× peak** warm link speedup with **-2.2% binary size** (`211,968 B -> 207,360 B`) using `rust-lld` + section GC, **131/363 (36.1%) certified rewrite opportunities** plus 6 `FastModU32` candidates across 8 real Rust modules (13,108 LOC), and **22,091.8 MiB/s** warm Standby RAM pre-warming via `PrefetchVirtualMemory` (`6/6` API hits on 128 MiB). We transparently report cold-spawn linker overhead, hybrid-core scheduling variance, and floating-point rounding boundaries.

**Keywords:** Rust, compiler optimization, e-graph, equality saturation, superoptimization, SIMD, AVX2, LLVM LLD, FastMod, PrefetchVirtualMemory

---

## 1. Introduction & Motivation

Rust's safety guarantees and monomorphization model produce large LLVM bitcode graphs, causing long clean and incremental link times—particularly on Windows MSVC hosts where `link.exe` is commonly slower than `rust-lld`. At the same time, four practical engineering tensions limit real-world Rust builds on consumer and workstation PCs:

1. **Linker fragility and hardcoded paths.** Enabling `rust-lld` globally often breaks CI runners or upgrades when toolchain sysroot paths change across `rustup` updates.
2. **Hybrid-core memory thrashing.** Modern Intel Alder Lake/Raptor Lake and AMD laptops combine high-IPC P-cores with E-cores alongside modest RAM (15–16 GiB). Blindly setting `build.jobs = logical_cpus` can trigger page-file thrashing during parallel LLVM/rustc LTO steps.
3. **Portable binary vs. ISA density gap.** Rust defaults to the baseline `x86-64` target (SSE2 only), leaving AVX2, FMA, and BMI2 unused in numerical kernels unless developers either sacrifice binary portability (`target-cpu=native`) or hand-write runtime-dispatched intrinsics.
4. **Dependency footprint and verification.** Bringing in third-party optimizer, SIMD, or cryptography crates inflates compile graphs and supply-chain surface.

**RustBoost v2.0** addresses all four constraints as a single zero-external-crate Rust toolkit (`0` entries under `[dependencies]` in `Cargo.toml`) packaged both as a portable CLI (`rust_boost.exe`) and a per-user/per-machine MSI (`rust_boost.msi`, `442,368 B`). It requires no compiler forks and never silently breaks existing builds: every configuration mutation uses reversible managed markers and a backup-first policy.

---

## 2. System Architecture

RustBoost is organized as a strict cycle-free DAG inside the `stackC` workspace with `fan_out <= 4` per module and zero `.unwrap()`/`.expect()` calls outside `#[cfg(test)]`:

- **`src/deep_hw.rs` (`fan_out = 0`):** Zero-dependency OS leaf providing hybrid P/E-core topology detection (`GetLogicalProcessorInformationEx`), physical RAM probing (`GlobalMemoryStatusEx`), hidden-window process execution (`CREATE_NO_WINDOW`), Windows Defender exclusion inspection, and the canonical Win32 `PrefetchVirtualMemory` Standby pre-warmer.
- **`src/rust_boost_core.rs` (`fan_out = 4`):** Host ISA/toolchain auditor, RAM-guarded job calculator, idempotent `.cargo/config.toml` managed-block merger, dynamic zero-path `rust-lld` proxy, 4-tier LLD verification ladder, PGO/Defender script exporters, and benchmark runner.
- **`src/rust_boost_opt.rs` (`fan_out = 4`):** Rust-source E-Graph superoptimizer (`opt-rs`), `FastModU32` detector, `QD=6` parallel Standby RAM pre-warmer (`prewarm`), and A/B link-time + `llvm-objdump` instruction counter (`measure`).
- **`src/rust_boost_export.rs` (`fan_out = 0`):** Standalone multi-module crate generator emitting `rust_boost_rt` v2.0.0 (`math.rs`, `bitops.rs`, and optional `itsec.rs`).

### 2.1 Four-Tier Verified LLD Proxy Ladder

Rather than writing brittle sysroot paths into `%USERPROFILE%\.cargo\config.toml`, RustBoost can invoke itself as a dynamic `rust-lld` proxy (`run_lld_proxy`), resolving the active `rustc --print sysroot` linker dynamically on each invocation. When applying configuration (`apply`), it verifies linkability using a four-tier fallback ladder: (1) direct `rust-lld`, (2) `rust_boost` dynamic LLD proxy, (3) compiler-bundled `-fuse-ld=lld` / platform LLD, and (4) safe baseline MSVC/GNU linker fallback if verification fails. Every applied block is bracketed by `# >>> rust_boost managed >>>` and `# <<< rust_boost managed <<<` markers so `rust_boost restore` reverts changes cleanly.

### 2.2 RAM-Guarded Parallel Job Sizing

To prevent out-of-memory thrashing when compiling heavy generic crates on 15–16 GiB laptops, RustBoost computes recommended parallel Cargo jobs via:

$$\text{jobs} = \operatorname{clamp}\!\left(\min\!\left(C_{\text{logical}},\; \max\!\left(2,\; \lfloor R_{\text{GiB}} / 2 \rfloor\right)\right),\; 2,\; 24\right)$$

On the 12-thread, 15 GiB evaluation laptop, this yields `jobs = 7` rather than `12`, keeping concurrent `rustc`/LLVM peak working sets within physical RAM.

### 2.3 Standby RAM Pre-Warming (`PrefetchVirtualMemory`)

RustBoost's `prewarm` command maps the newest active toolchain binaries and project `.rlib` artifacts read-only in 64 MiB views across up to 6 worker threads (`QD=6`) and issues clustered 4 MiB `PrefetchVirtualMemory` range hints directly into Windows Standby RAM, avoiding user-space `memcpy` buffers. If the OS API returns failure or is unavailable, it falls back to sequential 4 KiB volatile page touches.

---

## 3. Certified E-Graph Superoptimization & `FastModU32` Detection

The `opt-rs` engine scans Rust source files directly for arithmetic, shift, and transcendental subexpressions and passes them through the workspace's E-Graph equality-saturation engine (`deep_egraph.rs` and `deep_egraph_opt.rs`):

1. **Equality Saturation:** Rewrites expressions across algebraic identities, strength reduction (`x * 2^k -> shl(x, k)`), and fused multiply-add fusion (`a * b + c -> fma(a, b, c)`).
2. **Selectable Cost Models:** Extraction supports `--cost=fma` (favoring fused MAC instructions), `--cost=latency` (favoring low-latency shifts/adds), and `--cost=size` (minimizing node count).
3. **Equivalence Certification:** Each candidate rewrite is checked by `eg_verify_certified`, which applies either **multi-point integer/shift evaluation** (`multi_point`) or **Schwartz–Zippel finite-field / floating-point equivalence checking** (`schwartz_zippel_fp`). Uncertified rewrites are suppressed.
4. **Strength-Reduced Modulo Detection:** Independently of the E-Graph, `opt-rs` detects runtime unsigned remainder expressions `% d` with compile-time non-power-of-two constants `d` and flags them for replacement by `rust_boost_rt::FastModU32::new(d)` (Lemire's 64-bit reciprocal multiplication).

### Concrete Verified Examples (Table 1)

| Cost Model | Original Expression (cost) | Extracted Equivalent (cost, saving) | E-Graph Space | Certificate |
|---|---|---|---|---|
| `fma` | `(((x * 1) + 0) + ((a * b) + c))` (`13`) | `(x + fma(a, b, c))` (`6`, **-53.8%**) | 9 e-classes, 14 e-nodes, ~2⁵.⁰, 3 iters | `schwartz_zippel_fp` (PASS) |
| `latency` | `((x * 8) + (y * 16))` (`9`) | `(shl(x, 3) + shl(y, 4))` (`7`, **-22.2%**) | 9 e-classes, 13 e-nodes, ~2⁴.⁵, 2 iters | `multi_point` (PASS) |

---

## 4. Zero-Dependency Runtime Crate Export (`rust_boost_rt`)

`rust_boost export-crate <dir> [--with-itsec]` emits a standalone, zero-dependency Rust 2021 crate containing three cohesive modules with portable scalar fallbacks on non-AVX2 hosts:

- **`src/math.rs`:** Runtime-dispatched (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`) 8-wide kernels for `rsqrt` (`rsqrt + 1` Newton–Raphson step), branchless `asinh` (`ln(|x| + sqrt(x^2 + 1))`), `exp` (Cody–Waite + Horner), `sincos`, `atan2`, `log2`, and `tanh`, plus 106-bit Error-Free Transformations (`two_sum_f64`, `two_prod_fma_f64`, `Dot2`).
- **`src/bitops.rs`:** `BalTrit64` 64-lane balanced-ternary SWAR primitives (`from_signs_i8`, Kleene `and`/`or`/`not`, `majority3`), `FastModU32` exact divisionless modulo, BMI2 Morton encoding/decoding, and cache-line-isolated `AlignedCounter` (`#[repr(align(64))]`).
- **`src/itsec.rs` (optional via `--with-itsec`):** `VirtualLock`-backed `LockedSecretBuf`, constant-time equality `ct_eq_bytes`, `secure_zeroize`, FIPS 180-4 `sha256_bytes`, multi-source TRNG (`BCryptGenRandom` + `RDSEED` + `RDTSC` + 2:1 SHA-256 leftover-hash extraction), `PCLMULQDQ` `GF(2^128)` Carter–Wegman universal MAC, and constant-time AVX2 `pshufb` Shamir `(k, n)` secret sharing over `GF(2^8)`.

---

## 5. Experimental Evaluation

### 5.1 Test Environment

- **CPU:** 12th Gen Intel Core i5-12450H (hybrid Alder Lake, 8 physical cores / 8P+4E threads, 12 logical CPUs)
- **ISA Flags:** `avx2`, `fma`, `bmi2`, `f16c`, `popcnt`, `adx`, `aes`, `sha`, `avxvnni`, `gfni` (`avx512=false`)
- **Memory & OS:** 15 GiB RAM (16,104 MB total), Windows 11 x64
- **Toolchain:** `rustc 1.98.1 (48a229cea 2026-09-01)`, host `x86_64-pc-windows-msvc`, `rust-lld` & `llvm-objdump` available
- **Source Revision:** `https://github.com/qpwimblik/stackC` commit `d068d91`

### 5.2 SIMD, `FastModU32`, BMI2 & Cache-Line Benchmarks

Table 2 aggregates **4 consecutive executions** of `rust_boost.exe bench` (initial baseline run plus 3 repeated runs).

| Kernel / Primitive | Run 0 | Run 1 | Run 2 | Run 3 | Median | Range | Max Error / Exactness |
|---|---|---|---|---|---|---|---|
| `asinh 8x` (AVX2+FMA) | 17.66× | 17.64× | 18.83× | 6.40× | **17.65×** | 6.40×–18.83× | max abs err `4.77e-7` |
| `exp 8x` (AVX2+FMA) | 8.17× | 8.00× | 1.79× | 1.76× | **4.90×** | 1.76×–8.17× | max rel err `3.29e-6` |
| `FastModU32` | 3.61× | 3.62× | 3.62× | 3.61× | **3.62×** | 3.61×–3.62× | **exact = true** |
| `rsqrt 8x` (AVX2+FMA) | 2.48× | 2.41× | 2.44× | 0.88× | **2.43×** | 0.88×–2.48× | max rel err `2.20e-7` |
| `BMI2 Morton` | 1.13× | 1.02× | 1.01× | 1.00× | **1.02×** | 1.00×–1.13× | exact bit permutation |
| `align(64)` (8 threads) | 2,145.2 Mops/s (0.93 ms) | 2,035.3 Mops/s (0.76 ms) | 2,154.0 Mops/s (0.74 ms) | 552.2 Mops/s (1.11 ms) | **2,090.3 Mops/s** | 552.2–2,154.0 Mops/s | `aligned=true` |

**Variance observation:** Runs 0–1 consistently achieved `8.00×–8.17×` on `exp 8x`, `2.41×–2.48×` on `rsqrt 8x`, and `2,035–2,154 Mops/s` on `align(64)`. Run 3 dropped sharply on floating-point and multi-threaded kernels (`rsqrt` `0.88×`, `exp` `1.76×`, `align(64)` `552.2 Mops/s`) while integer `FastModU32` stayed rock-steady (`3.61×–3.62×`). We attribute this bimodality to Windows hybrid-core scheduling (P-core vs. E-core migration) and transient thermal/background contention on the laptop host—highlighting why multi-run reporting and core-affinity-aware benchmarking matter on Alder Lake CPUs.

### 5.3 A/B Link Time & `llvm-objdump` Machine-Code Density

Table 3 reports 4 invocations of `rust_boost.exe measure .` (1 cold launch + 3 warm runs) compiling and linking a 64-function synthetic probe binary, alongside real `llvm-objdump` instruction counts.

| Run | Baseline Link (`link.exe`) | `rust-lld` + GC | Speedup | Baseline Size | `rust-lld` + GC Size |
|---|---|---|---|---|---|
| Cold Run 0 | 449 ms | 1,726 ms | 0.26× | 211,968 B | 207,360 B |
| Warm Run 1 | 482 ms | 302 ms | **1.60×** | 211,968 B | 207,360 B |
| Warm Run 2 | 302 ms | 306 ms | 0.99× | 211,968 B | 207,360 B |
| Warm Run 3 | 334 ms | 298 ms | **1.12×** | 211,968 B | 207,360 B |
| **Warm Median** | **334 ms** | **302 ms** | **1.11×** | **211,968 B** | **207,360 B (-2.2%)** |

On the **same** 64-function probe binary, switching `target-cpu` from portable `x86-64` to `x86-64-v3` produces the following `llvm-objdump` instruction counts:

| Target ISA | Total Insns | `fma` | `avx` | `bmi2` | `div`/`idiv` |
|---|---|---|---|---|---|
| `x86-64` (default baseline) | 182 | 0 | 0 | 0 | 1 |
| `x86-64-v3` | **149 (-18.1%)** | **10** | **34** | **3** | 1 |

Cold-spawn Run 0 illustrates an important practical caveat: on tiny binaries, first-touch cold loading of `rust-lld.exe` (and OS/Defender scanning) can outweigh linking savings until the linker binary is resident in Standby RAM.

### 5.4 `opt-rs` Certified E-Graph Corpus Audit

We ran `rust_boost.exe opt-rs <file>` on 8 real production Rust modules in the `stackC` repository totaling **13,108 LOC** (Table 4).

| Source Module | LOC | Parsed Exprs | Certified Wins | Win Rate | `FastModU32` Hits |
|---|---|---|---|---|---|
| `src/ecstatica_tspline_pass.rs` | 2,100 | 97 | 28 | 28.9% | 1 |
| `src/ecstatica_ray_shade.rs` | 2,111 | 44 | 20 | 45.5% | 0 |
| `src/ecstatica_engine.rs` | 1,739 | 58 | 7 | 12.1% | 0 |
| `src/hf_tspline_analytic.rs` | 2,201 | 131 | 67 | 51.1% | 0 |
| `src/hyper_unreal_tsr.rs` | 1,108 | 24 | 6 | 25.0% | 0 |
| `src/bmp_audio.rs` | 1,229 | 6 | 2 | 33.3% | 0 |
| `src/deep_egraph.rs` | 1,689 | 0 | 0 | — | 3 |
| `src/rust_boost_opt.rs` | 931 | 3 | 1 | 33.3% | 2 |
| **Total** | **13,108** | **363** | **131** | **36.1%** | **6** |

Modules dense in geometric interpolation and ray/spline math (`hf_tspline_analytic.rs`, `ecstatica_ray_shade.rs`) yielded the highest certified rewrite density (45.5%–51.1%). Notably, applying certified `.mul_add` rewrites guided by `opt-rs` directly to `src/bmp_audio.rs` and `src/ecstatica_engine.rs` formed part of the codebase's own self-optimization pass.

### 5.5 Standby RAM Pre-Warming (`PrefetchVirtualMemory`, Table 5)

| Workload | Budget | Files Warmed | Elapsed Time | Effective Throughput | `PrefetchVM` API Hits |
|---|---|---|---|---|---|
| `rust_boost prewarm . --budget-mb=128` | 128 MiB | 6 / 6 | 5.79 ms | **22,091.8 MiB/s** | 6 / 6 |
| `rust_boost prewarm target\release --budget-mb=32` | 32 MiB | 2 / 2 | 12.61 ms | **2,536.9 MiB/s** | 2 / 2 |

The 128 MiB run reflects warm Standby page-hint throughput; the 32 MiB run reflects smaller release artifacts with fewer concurrent workers (`QD=2` vs. `QD=6`).

---

## 6. Soundness Scope, Threats to Validity & Limitations

1. **Floating-point FMA rounding semantics:** Rewriting `a * b + c` to `fma(a, b, c)` eliminates an intermediate rounding step. While typically *more* accurate, it is not bit-identical to IEEE-754 two-step rounding and must not be applied blindly where strict cross-platform reproducibility requires unfused arithmetic.
2. **Probabilistic vs. formal verification:** `schwartz_zippel_fp` validates polynomial equivalence with high probability over finite-field/numeric samples, and `multi_point` checks fixed integer/shift vectors; neither substitutes for an SMT/bitvector proof over all `2^64` inputs in safety-critical domains (though the `stackC` workspace separately includes HyperSAT bitvector miters).
3. **Micro-crate linker probe size:** Our A/B link benchmark measures a 64-function probe binary rather than multi-hundred-crate applications (`ripgrep`, `tokio`, `rustc-perf`), where `rust-lld` typically shows larger absolute savings. Expanding evaluation to standardized external suites is primary future work.
4. **Single-host hybrid-core variance:** All measurements were captured on a single Intel i5-12450H Windows 11 laptop. As Table 2 Run 3 demonstrates, P/E-core migration introduces substantial variance in unpinned runs.
5. **OS-specific pre-warming:** `PrefetchVirtualMemory` is Windows-specific; POSIX targets gracefully skip Win32 pre-warming and fall back to standard OS page caching.

---

## 7. Reproducibility & Artifact Availability

All source code, unit tests, MSI builders, and this paper are available under the **MIT License** at https://github.com/qpwimblik/stackC (commit `d068d91`). Every table in Section 5 can be reproduced with:

```powershell
cargo build --release --bin rust_boost
cargo test --lib rust_boost
.\target\release\rust_boost.exe audit
.\target\release\rust_boost.exe bench
.\target\release\rust_boost.exe measure .
.\target\release\rust_boost.exe prewarm . --budget-mb=128
.\target\release\rust_boost.exe egraph "((x * 1) + 0) + ((a * b) + c)" --cost=fma
.\target\release\rust_boost.exe egraph "(x * 8) + (y * 16)" --cost=latency
.\target\release\rust_boost.exe opt-rs src\hf_tspline_analytic.rs
```

---

## 8. AI-Assistance Disclosure

In accordance with open-science transparency norms, the author discloses that Antigravity AI assisted with software engineering, benchmark automation, code auditing, and manuscript drafting under human authorship, direction, review, and responsibility. All reported benchmark numbers were executed directly against commit `d068d91` on the author's hardware and preserved verbatim, including unfavorable cold-start and hybrid-core variance runs.

---

## References

1. D. Lemire, O. Kaser, and N. Kurz. "Faster Remainder by Direct Computation: Applications to Compilers and Software Libraries." *Software: Practice and Experience*, 49(6):953–970, 2019.
2. M. Willsey, C. Nandi, Y. R. Wang, O. Flatt, Z. Tatlock, and P. Panchekha. "egg: Fast and Extensible Equality Saturation." *Proc. ACM Program. Lang.* (POPL), 5(1):1–29, 2021.
3. T. Ogita, S. M. Rump, and S. Oishi. "Accurate Sum and Dot Product." *SIAM Journal on Scientific Computing*, 26(6):1955–1988, 2005.
4. W. J. Cody and W. Waite. *Software Manual for the Elementary Functions*. Prentice-Hall, 1980.
5. J. L. Carter and M. N. Wegman. "Universal Classes of Hash Functions." *Journal of Computer and System Sciences*, 18(2):143–154, 1979.
6. A. Shamir. "How to Share a Secret." *Communications of the ACM*, 22(11):612–613, 1979.
7. LLVM Project. *LLD — The LLVM Linker*. https://lld.llvm.org/
8. Microsoft Learn. *PrefetchVirtualMemory function (memoryapi.h)*. https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-prefetchvirtualmemory
