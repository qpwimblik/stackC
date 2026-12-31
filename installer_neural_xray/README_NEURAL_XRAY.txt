Neural X-Ray Workshop Suite v1.0.0 — Model Auditor & Formal Proof (x64)
========================================================================

Standalone zero-dependency Windows x64 installer (static CRT — no VC++ runtime
required). Bundles three complementary tools from the stackC research suite:

1. INTERACTIVE 5-TAB HTML5 WORKBENCH (Neural_XRay_Model_Auditor.html)
   Opens offline in your default browser — zero install or cloud required.
   Visualizes weight health, layer outliers, activation X-ray trajectories,
   belief-consistency MUS conflicts, and a 10/10 verification dashboard.
   Live online mirror:
     https://qpwimblik.github.io/stackC/Neural_XRay_Model_Auditor.html

2. NATIVE GGUF & MODEL AUDITOR CLI (neural_xray.exe)
   Zero-dependency Rust binary supporting:
     neural_xray launch-workshop
     neural_xray self-test
     neural_xray demo-audit [--json-out=report.json]
     neural_xray audit-gguf <file.gguf> [--max-tensors=16] [--max-rows=128] [--json-out=PATH]
     neural_xray diff-gguf <base.gguf> <mod.gguf> [--max-tensors=16] [--max-rows=128]
     neural_xray trace-activations [--steps=16] [--inject-anomaly=9]
     neural_xray check-consistency [--contradiction]
     neural_xray --version | --help   (add --pause for interactive console hold)

3. FORMAL LEAN 4.37.1 PROOF (Neural_XRay_Monitor_Proof.lean)
   Pure Lean 4.37.1 `Init` proof — 582 lines, 31 public theorems,
   31/31 `#print axioms` clean, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms.

QUICK START
-----------
- Double-click "Neural X-Ray Workshop" on the Desktop (or Start Menu) to open
  the interactive 5-tab HTML5 workbench offline.
- Use Start Menu shortcuts to run Demo Model Audit, Trace Activation X-Ray,
  Check Belief Consistency (MUS), or open the Lean 4.37.1 proof directly.
