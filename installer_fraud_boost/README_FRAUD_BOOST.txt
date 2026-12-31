FraudBoost v1.0.0 — Offline Fraud Detection & Forensic Investigation Suite (x64)
=================================================================================

100% OFFLINE & PRIVACY-SAFE: Zero cloud calls, zero telemetry, static CRT x64.
Sensitive transactions, PII, and SAR evidence never leave your workstation.

SIX FORENSIC ENGINES (stackC)
-----------------------------
1. Bierman UDUT SqrtRlsLinUcb<6> + S^3 Glome Drift + Live Analyst Feedback
   Adapts online in O(D^2) whenever an investigator marks a case FRAUD or LEGIT,
   preserving strictly positive-definite covariance and escalating uncertain
   zero-day anomalies to senior review.

2. SWAR21 3-Objective Pareto + Certified Conic BnB + ZCBF False-Decline Guard
   Balances Fraud Dollars Stopped vs. Genuine Customers Preserved vs. Analyst
   Queue Efficiency, enforcing a hard discrete ZCBF false-decline ceiling.

3. ChromaSAT (color3) K4 Mule-Ring Proof + Poly4 Pods + Morton23 Travel Index
   Proves interlocked 4-account collusion rings (exact UNSAT, k4_found=true),
   routes remaining cases into Poly4-verified conflict-free investigator pods,
   and detects impossible travel (>900 km/h) and burst drop-zone clusters.

4. HyperSAT CDCL Policy & Case-Conflict Debugger (Exact Minimal UNSAT-Core)
   Audits AML/KYC/VIP/velocity rules and extracts the irreducible verified-
   minimal conflicting rule set (MUS) with remediations for audit defense.

5. BalTrit64 SWAR Duplicate-Invoice & Shell-Vendor Detector
   Order-invariant 64-trit balanced ternary signatures catching renamed or
   reordered duplicate vendor invoices and synthetic entity descriptions.

6. SAE1 SHA-256 Tamper-Evident Evidence Sealing
   Seals exported SAR investigation reports with a SHA-256 digest and verifies
   offline chain-of-custody integrity via `fraud_boost verify-seal <file>`.

QUICK START (GUI)
-----------------
Launch "FraudBoost" from the Desktop or Start Menu.
- Select a posture (Balanced Ops, Zero False-Decline, High-Security AML, Audit/SAR).
- Click "Open CSV..." to investigate your own transactions or invoices.
- Click "Mark Top Case FRAUD (+RLS)" or "LEGIT (+RLS)" to retrain live.
- Click "Simulate VIP Conflict (MUS)" to inspect policy conflict debugging.
- Click "Export Sealed SAR..." to save a tamper-evident evidence report.

CLI COMMANDS
------------
  fraud_boost --gui
  fraud_boost self-test
  fraud_boost demo [--policy=balanced|zero-fp|aml|audit] [--feedback=TXN-ID=FRAUD|LEGIT]
  fraud_boost audit-csv <in.csv> [--policy=...] [--out-queue=q.csv] [--out-sar=sar.txt]
  fraud_boost export-sample <out.csv>
  fraud_boost rings [in.csv]
  fraud_boost check-policy [in.csv] [--conflict]
  fraud_boost dup-invoices [in.csv]
  fraud_boost rls-drift [in.csv] [--feedback=TXN=FRAUD]
  fraud_boost verify-seal <sealed_report.txt>

Bundled file: sample_fraud_casebook.csv (36-transaction realistic demo casebook).
