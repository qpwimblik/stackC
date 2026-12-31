#!/usr/bin/env python3
"""
Generate PNT_3NK_IACR_ePrint.html and PNT_3NK_IACR_ePrint.pdf —
Classic single-column academic cryptography preprint formatted for submission to
the IACR Cryptology ePrint Archive (serif typography, numbered sections, formal
Definition / Theorem / Proof Sketch / Remark environments, zero marketing chrome).
"""

from __future__ import annotations
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC")
HTML_PATH = ROOT / "PNT_3NK_IACR_ePrint.html"
PDF_PATH = ROOT / "PNT_3NK_IACR_ePrint.pdf"

PREPRINT_CSS = """
@page {
  size: A4 portrait;
  margin: 22mm 20mm 22mm 20mm;
  @bottom-center {
    content: counter(page);
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9.5pt;
    color: #222;
  }
}
* { box-sizing: border-box; }
body {
  font-family: Georgia, "Cambria", "Times New Roman", serif;
  color: #111;
  background: #fff;
  font-size: 9.8pt;
  line-height: 1.44;
  margin: 0;
  padding: 0;
  text-align: justify;
  hyphens: auto;
}
.title-block {
  text-align: center;
  margin: 0 0 16pt 0;
  padding-bottom: 10pt;
  border-bottom: 0.75pt solid #444;
}
h1.paper-title {
  font-size: 15.2pt;
  font-weight: 700;
  line-height: 1.24;
  margin: 0 0 8pt 0;
  letter-spacing: -0.01em;
}
.author {
  font-size: 10.6pt;
  margin: 0 0 2pt 0;
}
.affil {
  font-size: 9.2pt;
  color: #333;
  margin: 0 0 3pt 0;
}
.date {
  font-size: 9pt;
  color: #444;
  margin: 0;
}
.abstract {
  margin: 12pt 16pt 14pt 16pt;
  font-size: 9.1pt;
  line-height: 1.38;
}
.abstract-heading {
  text-align: center;
  font-weight: 700;
  font-size: 9.6pt;
  margin-bottom: 4pt;
  letter-spacing: 0.02em;
}
.keywords {
  margin-top: 6pt;
  font-size: 8.8pt;
}
h2 {
  font-size: 11.4pt;
  font-weight: 700;
  margin: 14pt 0 5pt 0;
  border-bottom: 0.4pt solid #aaa;
  padding-bottom: 1.5pt;
  page-break-after: avoid;
  text-align: left;
}
h3 {
  font-size: 10pt;
  font-weight: 700;
  margin: 9pt 0 3pt 0;
  page-break-after: avoid;
  text-align: left;
}
p {
  margin: 0 0 5.5pt 0;
}
ul, ol {
  margin: 3pt 0 6pt 18pt;
  padding: 0;
}
li {
  margin-bottom: 2.5pt;
}
code, .tt {
  font-family: "Courier New", Consolas, monospace;
  font-size: 8.2pt;
}
.eq {
  text-align: center;
  margin: 5.5pt 0;
  font-size: 9.4pt;
  page-break-inside: avoid;
}
.env {
  margin: 7pt 0 6.5pt 0;
  padding-left: 9pt;
  border-left: 1.5pt solid #555;
  page-break-inside: avoid;
}
.env-head {
  font-weight: 700;
  font-style: normal;
}
.env-body {
  font-style: italic;
}
.proof {
  margin: 3pt 0 7pt 0;
  padding-left: 9pt;
  border-left: 0.75pt solid #bbb;
  page-break-inside: avoid;
}
.proof-head {
  font-style: italic;
  font-weight: 700;
}
.qed {
  float: right;
  font-size: 9pt;
}
.clear { clear: both; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 7pt 0 9pt 0;
  font-size: 8.15pt;
  line-height: 1.28;
  page-break-inside: avoid;
  text-align: left;
}
th, td {
  padding: 3.2pt 4.5pt;
  vertical-align: top;
  border-bottom: 0.4pt solid #ccc;
}
thead th {
  border-top: 1pt solid #111;
  border-bottom: 0.8pt solid #111;
  font-weight: 700;
}
tbody tr:last-child td {
  border-bottom: 1pt solid #111;
}
table.compact {
  font-size: 7.5pt;
  line-height: 1.22;
}
table.compact th, table.compact td {
  padding: 2pt 3.5pt;
}
.refs {
  font-size: 8.6pt;
  line-height: 1.34;
  text-align: left;
}
.refs p {
  padding-left: 20pt;
  text-indent: -20pt;
  margin-bottom: 3.5pt;
}
.small { font-size: 8.5pt; color: #333; }
a { color: #111; text-decoration: underline; text-decoration-color: #888; }
"""

HTML_BODY = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>PNT-3NK: A Three-Noisy-Key Asymmetric Encryption and Threshold Quota-Escrow Scheme with Machine-Checked Lean 4 Proofs</title>
<style>__PREPRINT_CSS__</style>
</head>
<body>

<div class="title-block">
  <h1 class="paper-title">PNT-3NK: A Three-Noisy-Key Asymmetric Encryption and<br/>Threshold Quota-Escrow Scheme with<br/>Machine-Checked Lean 4 Proofs</h1>
  <p class="author">Quoss Pliagiaous Wimblik</p>
  <p class="affil">Independent Researcher &middot; <code>qpwimblik@hotmail.co.uk</code></p>
  <p class="affil">Artifact Repository: <a href="https://github.com/qpwimblik/stackC">https://github.com/qpwimblik/stackC</a></p>
  <p class="date">December 31, 2026 &middot; Revision v2.0 (Pass-2 Formally Audited)</p>
</div>

<div class="abstract">
  <div class="abstract-heading">Abstract</div>
  <p>
    We specify <b>PNT-3NK v2.0</b>, a three-noisy-key asymmetric encryption and threshold quota-escrow
    construction defined over the NTT-friendly prime field F<sub><i>p</i></sub> with
    <i>p</i> = 998,244,353 = 119 &middot; 2<sup>23</sup> + 1 and primitive root <i>g</i> = 3.
    A custodian holds a high-entropy noisy vector <i>K<sub>C</sub></i> &isin; F<sub><i>p</i></sub><sup><i>M</i></sup>
    and issues two strictly smaller noisy user keys: a write-only key <i>K<sub>W</sub></i> receiving an
    affine projection <i>P<sub>W</sub>K<sub>C</sub></i> and a read-only key <i>K<sub>R</sub></i> receiving a
    disjoint projection <i>P<sub>R</sub>K<sub>C</sub></i>, without ever distributing raw <i>K<sub>C</sub></i> to
    either endpoint. Confidentiality combines globally injective poly-numeric <i>s</i>-gonal shell encodings
    and a 4-round keyed Feistel permutation with uniform masking derived via public-seed Toeplitz
    2-universal hashing under the Leftover Hash Lemma. Message authenticity against an independent
    Arbiter uses a 5-fold degree-(32,1) Hanaoka&ndash;Shikata&ndash;Zheng&ndash;Imai (HSZI) unconditionally secure
    signature scheme (forgery probability &le; 1/<i>p</i><sup>5</sup> &lt; 2<sup>&minus;149</sup> for up to
    <i>L</i> = 32 messages per key). For lawful escrow, each epoch embeds a masked evaluation of a
    user-specific degree-(<i>D</i> &minus; 1) Shamir polynomial; holding <i>K<sub>C</sub></i> and any
    <i>q</i> &lt; <i>D</i> target evaluations yields exactly zero mutual information about the user root
    secret (<i>I</i> = 0 bits, invariant to unbounded, ASIC, or quantum adversaries), independent innocent
    users remain completely isolated, and reaching exactly <i>q</i> = <i>D</i> distinct evaluations permits
    unique polynomial-time Lagrange recovery in 2<i>D</i><sup>2</sup> field multiplications.
  </p>
  <p>
    We explicitly separate unconditional information-theoretic guarantees from computational layers
    (forward-ratchet <code>SHA-256</code> state erasure and <code>HYBRID-256</code> stream expansion).
    All algebraic, rank-nullity, extraction, authentication, threshold-secrecy, isolation, and
    polynomial-time recovery theorems are formalized without <code>Mathlib</code> in 3,104 lines of pure
    Lean 4.37.1 <code>Init</code> (<b>184 public theorems</b>, <b>185/185</b> <code>#print axioms</code> verified,
    <b>0 errors</b>, <b>0 warnings</b>, <b>0 <code>sorry</code></b>, <b>0 custom axioms</b>), including a
    machine-checked Proth&ndash;Pocklington primality proof instantiating a non-vacuous
    <code>PrimeFieldCtx 998244353</code>.
  </p>
  <p class="keywords"><b>Keywords:</b> information-theoretic security, asymmetric key separation, rank-nullity fiber, leftover hash lemma, unconditionally secure signatures, threshold secret sharing, lawful quota escrow, Lean 4 formal verification.</p>
</div>

<h2>1. Introduction and Threat Model</h2>
<p>
  Lawful-access mechanisms frequently fail in one of two opposite ways: either a central escrow key
  immediately compromises all users retroactively without bound, or asymmetric encryption leaves no
  auditable threshold mechanism that resists mass surveillance. This paper studies a minimal algebraic
  model&mdash;<b>PNT-3NK</b>&mdash;designed to enforce both role separation (write vs. read) and strict
  per-user threshold disclosure:
</p>
<ul>
  <li><b>Custodian / State (holds <i>K<sub>C</sub></i> only):</b> Can unmask one per-epoch escrow share for a specific targeted user under warrant by recomputing <i>P<sub>W,tgt</sub>K<sub>C</sub></i>, but possesses neither <i>K<sub>W</sub></i> nor <i>K<sub>R</sub></i>. Until <i>q</i> = <i>D</i> distinct target shares are accumulated, the target&rsquo;s root secret remains information-theoretically undetermined (<i>I</i> = 0 bits). Innocent users have disjoint projections and independent polynomials.</li>
  <li><b>Write Endpoint (holds <i>K<sub>W</sub></i> only, zero raw <i>K<sub>C</sub></i>):</b> Encrypts and signs forward-ratcheted messages using <i>P<sub>W</sub>K<sub>C</sub></i>, a 128-limb noisy user pad source, and 5-fold degree-(32,1) HSZI signing polynomials. After erasing prior ratchet state, <i>K<sub>W</sub></i> cannot decrypt earlier ciphertexts.</li>
  <li><b>Read Endpoint (holds <i>K<sub>R</sub></i> only) &amp; Independent Arbiter:</b> <i>K<sub>R</sub></i> decrypts ciphertexts and verifies its own slice <i>v<sub>R,j</sub></i>(<i>x</i>), while an independent Arbiter evaluates a distinct slice <i>y<sub>VA,j</sub></i> &not;&equiv; <i>y<sub>VR,j</sub></i> (mod <i>p</i>) so that even a malicious reader holding <i>K<sub>R</sub></i> cannot forge messages acceptable to the Arbiter.</li>
  <li><b>Colluding User Endpoints (<i>K<sub>W</sub></i>, <i>K<sub>R</sub></i>):</b> Cannot deduce <i>K<sub>C</sub></i> because the combined projection matrix [<i>P<sub>W</sub></i>; <i>P<sub>R</sub></i>] leaves a high-dimensional kernel of size <i>p</i><sup><i>M</i> &minus; 2<i>m<sub>U</sub></i></sup>.</li>
</ul>

<div class="env">
  <span class="env-head">Remark 1 (Honest Security Boundary).</span>
  <span class="env-body">
    We strictly distinguish unconditional information-theoretic (IT) claims from computational components.
  </span>
  <ul>
    <li><b>Unconditionally IT (valid against unbounded, ASIC, and quantum adversaries):</b> primality and integral-domain structure of F<sub><i>p</i></sub>; rank-nullity fiber cardinality <i>p</i><sup><i>M</i> &minus; 2<i>m<sub>U</sub></i></sup> and independence of <i>P<sub>W</sub>K<sub>C</sub></i> from <i>P<sub>R</sub>K<sub>C</sub></i>; public-seed Toeplitz 2-universality (collision probability 1/<i>p</i>) and finite-sample Leftover Hash Lemma total-variation bound whenever extracted length satisfies <i>k</i> &minus; &ell; &ge; 128; multi-message 5-fold degree-(32,1) HSZI USS soundness against an independent Arbiter (forgery probability &le; 1/<i>p</i><sup>5</sup> &lt; 2<sup>&minus;149</sup> for <i>t</i> &le; 32 messages); exact zero mutual information <i>I</i>(<i>R<sub>user</sub></i>; clues &mid; <i>K<sub>C</sub></i>) = 0 for all <i>q</i> &lt; <i>D</i>; innocent-user isolation; and unique <i>O</i>(<i>D</i><sup>2</sup>) recovery at <i>q</i> = <i>D</i>.</li>
    <li><b>Computational / idealized layer:</b> forward-ratchet <code>SHA-256</code> state erasure (modeled as an ideal erasure producing an independent uniform pad in the Lean theorem <code>write_cannot_read_without_kr</code>), 256-bit <code>KEYMAC</code> transcript tags, and <code>HYBRID-256</code> stream expansion when payload size exceeds the min-entropy budget of a single 128-limb noisy pad. For pure IT operation on arbitrary payload lengths, the pad source must be replenished with fresh pre-shared OTP entropy.</li>
  </ul>
</div>

<h2>2. Algebraic Preliminaries over F<sub><i>p</i></sub></h2>
<p>
  All arithmetic takes place in the prime field F<sub><i>p</i></sub> where
</p>
<div class="eq">
  <i>p</i> = 998,244,353 = 119 &middot; 2<sup>23</sup> + 1, &nbsp;&nbsp;&nbsp; <i>g</i> = 3, &nbsp;&nbsp;&nbsp; <i>g</i><sup>&minus;1</sup> &equiv; 332,748,118 (mod <i>p</i>).
</div>
<p>
  Because (<i>p</i> &minus; 1)<sup>2</sup> &lt; 2<sup>63</sup> &minus; 1, modular multiplication avoids 64-bit signed overflow, and
  2<sup>23</sup> &mid; (<i>p</i> &minus; 1) supports native radix-2 Number-Theoretic Transforms (NTTs) for fast
  Toeplitz matrix-vector products. In the formal proof, we avoid assuming primality as an axiom:
  we formalize structural fuel-based modular exponentiation (<code>powModFuel</code>), extended Euclidean
  inversion (<code>extGcdAux</code>, <code>modInv</code>), Fermat&rsquo;s Little Theorem via the binomial
  theorem (<code>fermat_little</code>), and a symbolic Proth&ndash;Pocklington primality criterion
  (<code>proth_pocklington_prime</code>). Instantiating these for <i>p</i> = 119 &middot; 2<sup>23</sup> + 1 with
  witness <i>a</i> = 3 yields a non-vacuous field instance <code>pntPrimeCtx : PrimeFieldCtx 998244353</code>
  together with the proved canonical inverse <code>pntPrimeCtx.inv 3 = 332748118</code>.
</p>

<h2>3. Specification of PNT-3NK v2.0</h2>

<h3>3.1 Key Generation and Projection Structure</h3>
<p>
  Sample <i>K<sub>C</sub></i> &isin; F<sub><i>p</i></sub><sup><i>M</i></sup> (with <i>M</i> &isin; {256, 512, 1024})
  and full-row-rank projection matrices <i>P<sub>W</sub></i>, <i>P<sub>R</sub></i> &isin;
  F<sub><i>p</i></sub><sup><i>m<sub>U</sub></i> &times; <i>M</i></sup> having disjoint pivot columns
  (e.g., <i>m<sub>U</sub></i> = 32, leaving free dimension <i>freeDim</i> = <i>M</i> &minus; 2<i>m<sub>U</sub></i> = 192
  for <i>M</i> = 256). The write key receives <i>P<sub>W</sub>K<sub>C</sub></i> (never raw <i>K<sub>C</sub></i>)
  plus its signing polynomials <i>F<sub>j</sub></i>(<i>x, y</i>) and 128-limb noisy pad source; the read key
  receives <i>P<sub>R</sub>K<sub>C</sub></i>, its verifier evaluation points <i>y<sub>VR,j</sub></i>, and the user
  root secret <i>R<sub>user</sub></i> &isin; F<sub><i>p</i></sub><sup>9</sup>.
</p>

<h3>3.2 Poly-Numeric Transitional Encoding and Masking</h3>
<p>
  Before modular masking over F<sub><i>p</i></sub>, plaintext blocks pass through invertible transitional
  bijections: a 16-bit Chebyshev bijection, two 24-bit cubic bijections, and a 4-round keyed Feistel
  permutation composed with <i>s</i>-gonal shell encoding <code>polyEnc</code>(<i>d, a, b</i>) for
  <i>s</i> &isin; {4, 6, 10, 18} (<i>d</i> = <i>s</i> &minus; 2). Disjoint shell intervals
  (<i>S</i>(<i>k</i> &minus; 1), <i>S</i>(<i>k</i>)] guarantee global injectivity even when the shell index
  <i>k</i> is unknown to the decoder. Composing any exact bijection &pi; with modular addition
  <i>c</i> = &pi;(<i>m</i>) + <i>z</i> (mod <i>p</i>) preserves both lossless invertibility and exact
  Shannon perfect secrecy for uniform <i>z</i>.
</p>

<h3>3.3 Public-Seed Dual-Mode Leftover Hash Extraction</h3>
<p>
  Per message, a 256-bit CSPRNG nonce derives a public Toeplitz seed <i>S<sub>pub</sub></i>.
  In <code>IT-CERTIFIED</code> mode (when output length satisfies the min-entropy slack bound
  <i>k</i> &minus; &ell; &ge; 128), the pad is extracted directly over F<sub><i>p</i></sub> from the
  128-limb noisy user source via Toeplitz multiplication. When a payload exceeds single-pad min-entropy,
  the implementation explicitly labels the packet <code>HYBRID-256</code> and expands a 9-limb extracted
  seed computationally.
</p>

<h3>3.4 Multi-Message 5-Fold Degree-(32,1) HSZI Authentication</h3>
<p>
  An earlier v1.0 draft used degree-(1,1) bivariate polynomials, which are linearly recoverable after
  two signed messages. PNT-3NK v2.0 replaces this with <i>k</i> = 5 independent degree-(<i>L</i>, 1)
  HSZI bivariate polynomials (<i>L</i> = 32):
</p>
<div class="eq">
  <i>F<sub>j</sub></i>(<i>x, y</i>) = <i>A<sub>j</sub></i>(<i>x</i>) + <i>B<sub>j</sub></i>(<i>x</i>) &middot; <i>y</i>,
  &nbsp;&nbsp;&nbsp; deg(<i>A<sub>j</sub></i>), deg(<i>B<sub>j</sub></i>) &le; <i>L</i>, &nbsp;&nbsp;&nbsp; <i>j</i> = 1, &hellip;, 5.
</div>
<p>
  A signature on full-transcript hash <i>h</i> = <i>H</i>(<code>PNT3NKv2|epoch|len|polyOv|sr|nonce|ct|clue</code>)
  (unbiased 64-bit modular reduction, bias &lt; 2<sup>&minus;34</sup>) outputs
  (<i>A<sub>j</sub></i>(<i>h</i>), <i>B<sub>j</sub></i>(<i>h</i>)). The reader verifies against
  <i>v<sub>R,j</sub></i>(<i>h</i>) = <i>F<sub>j</sub></i>(<i>h, y<sub>VR,j</sub></i>), while an independent
  Arbiter holds <i>y<sub>VA,j</sub></i> &not;&equiv; <i>y<sub>VR,j</sub></i> (mod <i>p</i>) and checks
  <i>v<sub>A,j</sub></i>(<i>h</i>). Packets additionally carry a full-transcript 256-bit <code>KEYMAC</code>
  covering headers and escrow clues.
</p>

<h3>3.5 Threshold Quota Escrow</h3>
<p>
  For each target user, nine independent degree-(<i>D</i> &minus; 1) Shamir polynomials <i>P<sub>i</sub></i>(<i>x</i>)
  satisfy <i>P<sub>i</sub></i>(0) = <i>R<sub>user,i</sub></i>. Epoch <i>t</i> + 1 publishes an escrow clue
  <i>P<sub>i</sub></i>(<i>t</i> + 1) masked strictly by <i>P<sub>W,tgt</sub>K<sub>C</sub></i> (never raw
  <i>K<sub>C</sub></i>). The custodian can unmask at most one clue per warranted epoch; innocent users employ
  disjoint projections <i>P<sub>W,inn</sub></i> and independent polynomials.
</p>

<h2>4. Security Theorems and Proof Sketches</h2>
<p>
  Every theorem below corresponds directly to a machine-checked identifier in
  <code>proofs/PNT_3NK_Asymmetric_Quota_Proof.lean</code> (namespace <code>PNT_3NK</code>).
</p>

<div class="env">
  <span class="env-head">Theorem 1 (Primality and Canonical NTT Inverse).</span>
  <span class="env-body">
    <i>p</i> = 998,244,353 is prime, admits a constructive non-vacuous field context
    <code>pntPrimeCtx : PrimeFieldCtx 998244353</code> whose extended-GCD inverse satisfies
    <code>modInv p a &lt; p</code>, and satisfies <code>pntPrimeCtx.inv 3 = 332748118</code>.
  </span>
</div>
<div class="proof">
  <span class="proof-head">Proof sketch.</span>
  Structural <code>powModFuel 30</code> verifies 3<sup><i>p</i>&minus;1</sup> &equiv; 1 (mod <i>p</i>) and
  3<sup>(<i>p</i>&minus;1)/2</sup> &not;&equiv; 1 (mod <i>p</i>) in kernel reduction. Symbolic
  Proth&ndash;Pocklington (<code>proth_pocklington_prime</code>) forces any prime divisor <i>q</i> of <i>p</i>
  to satisfy 2<sup>23</sup> &mid; (<i>q</i> &minus; 1), contradicting <i>q</i> &le; &radic;<i>p</i>.
  Left-cancellation in <code>pntPrimeCtx</code> uniquely identifies 3<sup>&minus;1</sup> = 332,748,118.
  <span class="qed">&#9633;</span><div class="clear"></div>
</div>

<div class="env">
  <span class="env-head">Theorem 2 (Global <i>s</i>-Gonal Injectivity, Feistel Bijection, and Shannon Secrecy).</span>
  <span class="env-body">
    For any <i>d</i> = <i>s</i> &minus; 2 &ge; 1, <code>polyEnc d a b</code> is globally injective without
    side-channel knowledge of the shell index <i>k</i>. For any exact bijection (&pi;, &pi;<sup>&minus;1</sup>)
    into {0, &hellip;, <i>p</i> &minus; 1}, modular masking satisfies exact round-trip decryption and equal
    preimage counts for every pair of plaintexts <i>m</i><sub>0</sub>, <i>m</i><sub>1</sub> and ciphertext <i>c</i>.
  </span>
</div>
<div class="proof">
  <span class="proof-head">Proof sketch.</span>
  Strict monotonicity of shell boundaries (<code>polyShell_strict_mono</code>) and exact containment
  (<i>S</i>(<i>k</i> &minus; 1), <i>S</i>(<i>k</i>)] force equal shell indices before applying
  <code>polyDec_polyEnc</code> (<code>polyEnc_injective</code>). Modular cancellation and unique additive
  preimages yield <code>poly_transitional_roundtrip_and_secrecy</code>.
  <span class="qed">&#9633;</span><div class="clear"></div>
</div>

<div class="env">
  <span class="env-head">Theorem 3 (Arbitrary-Dimension Rank-Nullity Fiber and <i>P<sub>W</sub></i> &perp; <i>P<sub>R</sub></i> Independence).</span>
  <span class="env-body">
    For any free dimension <code>freeDim</code> independent of the constraint count (e.g., <i>M</i> = 256,
    <i>m<sub>U</sub></i> = 32, <code>freeDim</code> = 192), any two distinct free tails
    <i>free</i><sub>1</sub> &ne; <i>free</i><sub>2</sub> &isin; F<sub><i>p</i></sub><sup><code>freeDim</code></sup>
    yield two distinct canonical vectors <i>K<sub>C,1</sub></i> &ne; <i>K<sub>C,2</sub></i> (every coordinate
    strictly below <i>p</i>) satisfying the exact same projection target vector mod <i>p</i>. Moreover, fixing
    <i>P<sub>R</sub>K<sub>C</sub></i> reveals zero bits of <i>P<sub>W</sub>K<sub>C</sub></i>.
  </span>
</div>
<div class="proof">
  <span class="proof-head">Proof sketch.</span>
  Solving each coupled row via <code>reconstructPivots</code> produces pivot coordinates in [0, <i>p</i>)
  matching target projections identically. Equality of appended vectors implies equality of tails via
  <code>List.drop</code> (<code>rank_nullity_fiber_arbitrary_dim</code>); disjoint pivot blocks give
  <code>projW_projR_independent</code> and cardinality <i>p</i><sup><i>M</i> &minus; 2<i>m<sub>U</sub></i></sup>
  (<code>company_key_fiber_cardinality</code>).
  <span class="qed">&#9633;</span><div class="clear"></div>
</div>

<div class="env">
  <span class="env-head">Theorem 4 (Exact Toeplitz 2-Universality and End-to-End Integer LHL).</span>
  <span class="env-body">
    For any distinct inputs differing at coordinate <i>i</i> mod <i>p</i>, a uniformly random Toeplitz
    seed coordinate yields collision probability exactly 1/<i>p</i>. For any discrete source distribution
    with multiplicities <i>w<sub>x</sub></i> &le; <i>w<sub>max</sub></i> hashed by a 2-universal family to
    <i>n</i> bins with frequencies <i>f<sub>i</sub></i> and total mass <i>T</i> = &sum;<i>f<sub>i</sub></i>,
    ( &sum; |<i>n f<sub>i</sub></i> &minus; <i>T</i>| )<sup>2</sup> &le; <i>n</i><sup>3</sup> &middot; <i>w<sub>max</sub></i> &middot; &sum;<i>w<sub>x</sub></i>.
  </span>
</div>
<div class="proof">
  <span class="proof-head">Proof sketch.</span>
  Splitting the inner product at index <i>i</i> reduces collision to a non-degenerate linear equation solved
  uniquely in F<sub><i>p</i></sub> (<code>toeplitz_row_2_universal</code>). Chaining
  <code>collision_le_min_entropy</code> (&sum;<i>w<sub>x</sub></i><sup>2</sup> &le; <i>w<sub>max</sub></i>&sum;<i>w<sub>x</sub></i>)
  with <code>centered_l2_identity</code> and discrete Cauchy&ndash;Schwarz (<code>leftover_hash_lemma_exact</code>)
  yields <code>lhl_from_min_entropy_and_2univ</code>; dividing by (2<i>nT</i>)<sup>2</sup> recovers the
  standard bound &Delta;<sub>TV</sub> &le; &frac12;&radic;(|<i>Z</i>| &middot; 2<sup>&minus;<i>H</i><sub>&infin;</sub>(<i>X</i>)</sup>)
  when <i>T</i> = &sum;<i>w<sub>x</sub></i>.
  <span class="qed">&#9633;</span><div class="clear"></div>
</div>

<div class="env">
  <span class="env-head">Theorem 5 (Multi-Message Deg-(<i>L</i>,1) HSZI USS Bijection and Forgery Bounds).</span>
  <span class="env-body">
    After observing up to <i>t</i> &le; <i>L</i> valid signatures at <i>hs</i> and knowing the reader&rsquo;s
    entire polynomial <i>v<sub>R</sub></i>(<i>x</i>), for any fresh <i>h</i>* &notin; <i>hs</i> (mod <i>p</i>),
    independent Arbiter <i>y<sub>VA</sub></i> &not;&equiv; <i>y<sub>VR</sub></i> (mod <i>p</i>), and any
    target <i>t</i><sub>1</sub> &isin; F<sub><i>p</i></sub>, the shift map <code>shiftUssTarget</code> preserves
    degree <i>L</i> + 1, all <i>t</i> past signatures, and all of <i>v<sub>R</sub></i>(<i>x</i>), maps
    <i>v<sub>A</sub></i>(<i>h</i>*) to <i>t</i><sub>1</sub> mod <i>p</i>, and strictly reverts to (<i>F.A, F.B</i>)
    when coefficients are canonical. Across <i>k</i> independent folds, any invalid forgery passes with at most
    1/<i>p<sup>k</sup></i> probability across <i>all</i> slopes (998,244,353<sup>5</sup> &gt; 2<sup>149</sup> for <i>k</i> = 5).
    Moreover, any forgery passing <i>K<sub>R</sub></i>&rsquo;s own slice fools the Arbiter if and only if it
    matches the exact secret slope mod <i>p</i>.
  </span>
</div>
<div class="proof">
  <span class="proof-head">Proof sketch.</span>
  Adding (&minus;<i>y<sub>VR</sub></i>&delta;<i>v</i>(<i>x</i>), &delta;<i>v</i>(<i>x</i>)) where
  <i>v</i>(<i>x</i>) = &prod;<sub><i>h</i>&isin;<i>hs</i></sub>(<i>x</i> &minus; <i>h</i>) cancels identically at
  <i>h</i> &isin; <i>hs</i> and on slice <i>y<sub>VR</sub></i> while inverting uniquely on slice <i>y<sub>VA</sub></i>.
  Negating &delta; proves literal involution (<code>ussDegL_fiber_bijection_canonical</code>). Handling equal
  slopes (0 hits) and distinct slopes (1 hit) yields <code>read_cannot_forge_k_fold_uss_any</code> and
  <code>kr_self_passing_forgery_iff_exact_slope</code>.
  <span class="qed">&#9633;</span><div class="clear"></div>
</div>

<div class="env">
  <span class="env-head">Theorem 6 (Pre-Quota Zero Leakage, Isolation, and Verified <i>O</i>(<i>D</i><sup>2</sup>) Recovery).</span>
  <span class="env-body">
    (a) For any <i>q</i> &lt; <i>D</i> distinct nonzero clues, <code>shiftSecretPoly</code> provides a canonical
    literal involution mapping the true secret <i>s</i><sub>0</sub> to any candidate <i>s</i><sub>1</sub> &isin; F<sub><i>p</i></sub>
    while leaving all <i>q</i> clues unchanged (<i>p</i><sup><i>D</i> &minus; 1 &minus; <i>q</i></sup> witnesses per
    secret; <i>I</i> = 0 bits). (b) Independent innocent polynomials retain this bijection even when a target
    reaches <i>q</i> = <i>D</i>. (c) At <i>q</i> = <i>D</i> distinct clues, the direct scalar evaluator
    <code>lagrangeEvalZeroDirect</code> (and helper <code>lagrangeWeightAtZero</code>) recovers <i>f</i>(0)
    uniquely in at most 2<i>D</i><sup>2</sup> multiplications.
  </span>
</div>
<div class="proof">
  <span class="proof-head">Proof sketch.</span>
  Parts (a) and (b) follow from <code>vanishPolyFp_eval_zero_ne</code>,
  <code>quota_below_D_secret_bijection_canonical</code>, and <code>target_clues_independent_of_innocent</code>.
  Part (c) combines synthetic division uniqueness (<code>quota_at_D_secret_unique</code>) with structural
  equivalence to polynomial interpolation (<code>lagrangeEvalZeroDirect_eq_interp</code>,
  <code>lagrangeWeightAtZero_eq_basis_zero</code>) and recursive multiplication counting
  (<code>lagrangeDirectMuls_le_quadratic</code>).
  <span class="qed">&#9633;</span><div class="clear"></div>
</div>

<h2>5. Machine Verification in Pure Lean 4.37.1 <code>Init</code></h2>
<p>
  The complete formalization resides in <code>proofs/PNT_3NK_Asymmetric_Quota_Proof.lean</code>
  (3,104 lines, zero <code>Mathlib</code>, pure Lean 4.37.1 <code>Init</code>). Running
  <code>lean.exe proofs/PNT_3NK_Asymmetric_Quota_Proof.lean</code> exits with status <code>0</code> in
  <b>4.87 s</b> with <b>0 errors and 0 warnings</b> (empty output). An exhaustive automated
  <code>#print axioms</code> audit across all <b>184 public theorems plus <code>pntPrimeCtx</code>
  (185/185 items)</b> reports <b>17 zero-axiom</b> theorems, <b>45 <code>propext</code>-only</b> theorems,
  <b>123 standard</b> theorems (<code>[propext, Classical.choice, Quot.sound]</code>),
  <b>0 <code>sorryAx</code></b>, and <b>0 custom axioms</b>.
</p>

<table class="compact">
  <thead>
    <tr>
      <th style="width:24%">Property / Component</th>
      <th style="width:49%">Key Lean 4.37.1 Identifiers (<code>PNT_3NK.*</code>)</th>
      <th style="width:17%">Axiom Profile</th>
      <th style="width:10%">Ref.</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Primality &amp; <code>PrimeFieldCtx</code></td><td><code>pnt_998244353_prime</code>, <code>pntPrimeCtx</code>, <code>pntPrimeCtx_inv_three</code>, <code>modInv_lt</code></td><td><code>std</code> / <code>propext</code></td><td>Thm. 1</td></tr>
    <tr><td>Poly-numeric &amp; secrecy</td><td><code>polyEnc_injective</code>, <code>feistel4Inv_feistel4</code>, <code>poly_transitional_roundtrip_and_secrecy</code></td><td><code>std</code></td><td>Thm. 2</td></tr>
    <tr><td>Rank-nullity &amp; isolation</td><td><code>rank_nullity_fiber_arbitrary_dim</code>, <code>projW_projR_independent</code>, <code>company_key_fiber_cardinality</code></td><td><code>std</code> / <code>propext</code></td><td>Thm. 3</td></tr>
    <tr><td>Toeplitz &amp; exact LHL</td><td><code>toeplitz_row_2_universal</code>, <code>centered_l2_identity</code>, <code>lhl_from_min_entropy_and_2univ</code></td><td><code>std</code></td><td>Thm. 4</td></tr>
    <tr><td>5-fold deg-(32,1) USS</td><td><code>ussDegL_fiber_bijection_canonical</code>, <code>read_cannot_forge_k_fold_uss_any</code>, <code>kr_self_passing_forgery_iff_exact_slope</code>, <code>pnt_five_fold_uss_space</code></td><td><code>std</code> / zero</td><td>Thm. 5</td></tr>
    <tr><td>Pre-quota &amp; <i>O</i>(<i>D</i><sup>2</sup>) unlock</td><td><code>quota_below_D_secret_bijection_canonical</code>, <code>target_clues_independent_of_innocent</code>, <code>lagrangeEvalZeroDirect_recovers_secret</code>, <code>lagrangeWeightAtZero_eq_basis_zero</code></td><td><code>std</code></td><td>Thm. 6</td></tr>
  </tbody>
</table>

<p class="small" style="text-align:left">
  <b>Companion artifacts &amp; reproducibility.</b> Alongside the Lean 4.37.1 proof, the repository provides
  an exact-arithmetic Python verifier (<code>verify_pnt_3nk_proof.py</code>, <b>10/10 PASS</b>) and a
  zero-dependency offline 5-tab HTML5 workbench (<code>PNT_3NK_Asymmetric_Quota_Demo.html</code>,
  <b>12/12 browser audit checks PASS</b>, live at
  <a href="https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Demo.html">https://qpwimblik.github.io/stackC/PNT_3NK_Asymmetric_Quota_Demo.html</a>;
  release archive at
  <a href="https://github.com/qpwimblik/stackC/releases/tag/v4.8.9">https://github.com/qpwimblik/stackC/releases/tag/v4.8.9</a>;
  permanent archival deposit &amp; DOI:
  <a href="https://doi.org/10.5281/zenodo.25817050">https://doi.org/10.5281/zenodo.25817050</a>).
  Feedback, cryptanalysis, and formal-proof review are warmly welcomed.
</p>

<h2>References</h2>
<div class="refs">
  <p>[1] C. E. Shannon. Communication theory of secrecy systems. <i>Bell System Technical Journal</i>, 28(4):656&ndash;715, 1949.</p>
  <p>[2] J. L. Carter and M. N. Wegman. Universal classes of hash functions. <i>Journal of Computer and System Sciences</i>, 18(2):143&ndash;154, 1979.</p>
  <p>[3] A. Shamir. How to share a secret. <i>Communications of the ACM</i>, 22(11):612&ndash;613, 1979.</p>
  <p>[4] R. Impagliazzo, L. A. Levin, and M. Luby. Pseudo-random generation from one-way functions. In <i>Proc. 21st Annual ACM Symposium on Theory of Computing (STOC)</i>, pp. 12&ndash;24, 1989.</p>
  <p>[5] J. H&aring;stad, R. Impagliazzo, L. A. Levin, and M. Luby. A pseudorandom generator from any one-way function. <i>SIAM Journal on Computing</i>, 28(4):1364&ndash;1396, 1999.</p>
  <p>[6] G. Hanaoka, J. Shikata, Y. Zheng, and H. Imai. Unconditionally secure digital signature schemes admitting transferability. In <i>Advances in Cryptology &mdash; ASIACRYPT 2000</i>, LNCS 1976, pp. 130&ndash;142. Springer, 2000.</p>
  <p>[7] H. C. Pocklington. The determination of the prime or composite nature of large numbers by Fermat&rsquo;s theorem. <i>Proc. Cambridge Philosophical Society</i>, 18:29&ndash;30, 1914. (See also F. Proth, <i>Comptes Rendus</i> 87, 1878.)</p>
  <p>[8] L. de Moura and S. Ullrich. The Lean 4 theorem prover and programming language. In <i>Proc. 28th International Conference on Automated Deduction (CADE 28)</i>, LNCS 12699, pp. 625&ndash;635. Springer, 2021.</p>
</div>

</body>
</html>
"""


def find_browser_exe() -> Path:
    for p in (
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ):
        if p.exists():
            return p
    raise FileNotFoundError("Chrome/Edge executable not found for headless PDF generation.")


def count_pdf_pages(pdf_path: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", pdf_path.read_bytes()))


def main() -> None:
    html = HTML_BODY.replace("__PREPRINT_CSS__", PREPRINT_CSS)
    HTML_PATH.write_text(html, encoding="utf-8")
    browser = find_browser_exe()
    profile_dir = Path(tempfile.mkdtemp(prefix="edge_iacr_"))
    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            HTML_PATH.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not PDF_PATH.exists():
            raise RuntimeError(f"PDF generation failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)
    pages = count_pdf_pages(PDF_PATH)
    print(f"Wrote HTML: {HTML_PATH} ({HTML_PATH.stat().st_size} bytes)")
    print(f"Wrote PDF:  {PDF_PATH} ({PDF_PATH.stat().st_size} bytes, {pages} pages)")


if __name__ == "__main__":
    main()
