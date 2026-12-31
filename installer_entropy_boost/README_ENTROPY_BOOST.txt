EntropyBoost v1.0.0 — Adaptive Entropy Chaser & Extended Randomness Suite (x64)
==================================================================================

Standalone zero-dependency Windows x64 installer (static CRT — no VC++ runtime).
Bundles entropy_boost.exe (GUI + CLI) and EntropyBoost_ZCBF_LHL_Proof.lean
(pure Lean 4.37.1 Init proof).

CAPABILITIES
------------
- Adaptive Noisy-Signal Chaser: Haar/IWHP orthogonal residual, LSB diff, POSSM
  multi-lag tap scored by NIST 800-90B RCT/APT/MCV + Bierman UDUT SqrtRlsLinUcb
  + SWAR21 Pareto + Discrete ZCBF min-entropy barrier (margin >= 0).
- Two High-Speed Extractors: Pure 2-universal/SHA-256 LHL and Hybrid Reseeded
  ChaCha20-LHL (re-keyed every 64 KB) + live 1 MB throughput benchmark.
- Extended Randomness Proofing Suite (20 rigorous tests): NIST SP 800-90B (3),
  NIST SP 800-22 & classical (11), plus 6 novel stackC adversarial tests:
  Bierman RLS predictor, HyperSAT GF(2) algebraic, S^3 Glome isotropy,
  Morton23 dispersion, BalTrit64 multi-lag, and PTZ incompressibility.
- SHA-256 tamper-evident proof certificate sealing.

CLI: entropy_boost [--gui | self-test | chase [file] | bench-1mb | compare |
     proof-lhl [file] | proof-hybrid [file] | generate-1mb <out.bin>]
