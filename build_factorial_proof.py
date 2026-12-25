#!/usr/bin/env python3
"""
Generate FACT_BPK_Factorial_Proof.pdf — formal mathematical proof, complexity analysis,
and empirical verification report for the FACT-BPK n! algorithm.
"""

from __future__ import annotations
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC")
HTML_PATH = ROOT / "FACT_BPK_Factorial_Proof.html"
PDF_PATH = ROOT / "FACT_BPK_Factorial_Proof.pdf"

PROOF_CSS = """
@page {
  size: A4 portrait;
  margin: 14mm 14mm 15mm 14mm;
  @bottom-center {
    content: "FACT-BPK Algorithm Formal Proof  |  Page " counter(page) " of " counter(pages);
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9px;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", Arial, sans-serif;
  color: #1e293b;
  font-size: 11px;
  line-height: 1.48;
  margin: 0;
  padding: 0;
}
h1, h2, h3 {
  color: #0f172a;
  margin: 12px 0 6px 0;
  page-break-after: avoid;
}
h2 {
  font-size: 15px;
  border-bottom: 2px solid #cbd5e1;
  padding-bottom: 3px;
}
h3 { font-size: 12.5px; color: #1e3a8a; }
p { margin: 6px 0; }
ul, ol { margin: 5px 0 8px 18px; padding: 0; }
li { margin-bottom: 4px; }
code {
  font-family: Consolas, "Courier New", monospace;
  font-size: 10px;
  background: #f1f5f9;
  padding: 1px 4px;
  border-radius: 3px;
  color: #0f172a;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8px 0 12px 0;
  font-size: 10.2px;
  page-break-inside: avoid;
}
th {
  background: #0f172a;
  color: #f8fafc;
  text-align: left;
  padding: 6px 8px;
  font-weight: 600;
}
td {
  border-bottom: 1px solid #cbd5e1;
  padding: 5px 8px;
  vertical-align: top;
}
tr:nth-child(even) td { background: #f8fafc; }
.callout {
  border-left: 4px solid #2563eb;
  background: #eff6ff;
  padding: 9px 12px;
  border-radius: 0 6px 6px 0;
  margin: 10px 0;
  page-break-inside: avoid;
}
.thm-box {
  border: 1px solid #cbd5e1;
  border-left: 4px solid #0284c7;
  background: #f8fafc;
  padding: 9px 12px;
  border-radius: 0 6px 6px 0;
  margin: 9px 0 4px 0;
  page-break-inside: avoid;
}
.thm-title {
  font-weight: 700;
  color: #0369a1;
  margin-bottom: 3px;
}
.proof-box {
  border: 1px solid #e2e8f0;
  border-left: 4px solid #10b981;
  background: #ffffff;
  padding: 8px 12px;
  border-radius: 0 6px 6px 0;
  margin: 0 0 10px 0;
}
.qed {
  float: right;
  font-weight: 700;
  color: #0f172a;
}
.math-eq {
  display: block;
  text-align: center;
  font-family: "Cambria Math", "Times New Roman", serif;
  font-style: italic;
  background: #f1f5f9;
  padding: 6px 10px;
  border-radius: 5px;
  margin: 7px 0;
  color: #0f172a;
}
.diagram-box {
  text-align: center;
  margin: 10px 0;
  page-break-inside: avoid;
}
.diagram-cap {
  font-size: 9.8px;
  color: #475569;
  margin-top: 4px;
}
.code-wrap {
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  overflow: hidden;
  margin: 8px 0 12px 0;
  page-break-inside: avoid;
}
.code-title {
  background: #1e293b;
  color: #e2e8f0;
  padding: 5px 10px;
  font-size: 10px;
  font-weight: 600;
}
.code-pre {
  background: #0f172a;
  color: #f8fafc;
  padding: 8px 10px;
  margin: 0;
  font-family: Consolas, "Courier New", monospace;
  font-size: 9.4px;
  line-height: 1.38;
  overflow-x: hidden;
  white-space: pre;
}
"""


def svg_bpk_pipeline() -> str:
    return """<svg viewBox="0 0 760 190" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="0" width="760" height="190" rx="8" fill="#0f172a"/>
  <text x="380" y="24" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="bold">FACT-BPK Four-Stage Zero-Stripped Bit-Plane Factorial Pipeline</text>
  <rect x="16" y="42" width="160" height="110" rx="7" fill="#1e293b" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="96" y="64" text-anchor="middle" fill="#38bdf8" font-size="12" font-weight="bold">1. 10^v5 Zero Strip</text>
  <text x="96" y="84" text-anchor="middle" fill="#cbd5e1" font-size="10">v2 = n - popcnt(n) O(1)</text>
  <text x="96" y="101" text-anchor="middle" fill="#cbd5e1" font-size="10">v5 = sum floor(n / 5^j)</text>
  <text x="96" y="118" text-anchor="middle" fill="#94a3b8" font-size="10">Pull 10^v5 outside core</text>
  <text x="96" y="138" text-anchor="middle" fill="#4ade80" font-size="10" font-weight="bold">~7.0% limb reduction</text>
  <line x1="176" y1="97" x2="198" y2="97" stroke="#94a3b8" stroke-width="2"/>
  <polygon points="198,92 208,97 198,102" fill="#94a3b8"/>
  <rect x="208" y="42" width="172" height="110" rx="7" fill="#1e293b" stroke="#a78bfa" stroke-width="1.6"/>
  <text x="294" y="64" text-anchor="middle" fill="#a78bfa" font-size="12" font-weight="bold">2. Odd Prime Bit-Planes</text>
  <text x="294" y="84" text-anchor="middle" fill="#cbd5e1" font-size="10">Sieve p odd != 5 &#8804; n</text>
  <text x="294" y="101" text-anchor="middle" fill="#cbd5e1" font-size="10">Pack 30-bit chunks &#8804;10^9</text>
  <text x="294" y="118" text-anchor="middle" fill="#94a3b8" font-size="10">Group bit_b(e_p) == 1</text>
  <text x="294" y="138" text-anchor="middle" fill="#4ade80" font-size="10" font-weight="bold">Only 12 planes at 10k!</text>
  <line x1="380" y1="97" x2="402" y2="97" stroke="#94a3b8" stroke-width="2"/>
  <polygon points="402,92 412,97 402,102" fill="#94a3b8"/>
  <rect x="412" y="42" width="170" height="110" rx="7" fill="#1e293b" stroke="#f59e0b" stroke-width="1.6"/>
  <text x="497" y="64" text-anchor="middle" fill="#f59e0b" font-size="12" font-weight="bold">3. Karatsuba Tree</text>
  <text x="497" y="84" text-anchor="middle" fill="#cbd5e1" font-size="10">Bottom-up pair merge</text>
  <text x="497" y="101" text-anchor="middle" fill="#cbd5e1" font-size="10">Base 10^9 in flat arena</text>
  <text x="497" y="118" text-anchor="middle" fill="#94a3b8" font-size="10">Horner: acc = acc^2 * P_b</text>
  <text x="497" y="138" text-anchor="middle" fill="#4ade80" font-size="10" font-weight="bold">O(N^1.585) work-stack</text>
  <line x1="582" y1="97" x2="604" y2="97" stroke="#94a3b8" stroke-width="2"/>
  <polygon points="604,92 614,97 604,102" fill="#94a3b8"/>
  <rect x="614" y="42" width="130" height="110" rx="7" fill="#1e293b" stroke="#34d399" stroke-width="1.6"/>
  <text x="679" y="64" text-anchor="middle" fill="#34d399" font-size="12" font-weight="bold">4. 2^(v2-v5) Core</text>
  <text x="679" y="84" text-anchor="middle" fill="#cbd5e1" font-size="10">Fast pow2 Karatsuba</text>
  <text x="679" y="101" text-anchor="middle" fill="#cbd5e1" font-size="10">Single multiply merge</text>
  <text x="679" y="118" text-anchor="middle" fill="#94a3b8" font-size="10">n! = core * 10^v5</text>
  <text x="679" y="138" text-anchor="middle" fill="#4ade80" font-size="10" font-weight="bold">Exact 0-alloc result</text>
  <text x="380" y="174" text-anchor="middle" fill="#94a3b8" font-size="10">Zero heap malloc | Max intermediate limb accumulator &#8804; 10^18 &lt; 2^60 | Exact bit-identical to n!</text>
</svg>"""


def svg_complexity_scaling() -> str:
    return """<svg viewBox="0 0 760 205" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="0" width="760" height="205" rx="8" fill="#0f172a"/>
  <text x="380" y="24" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="bold">Measured Native Wall-Clock Time (ms): Sequential BigInt vs FACT-BPK</text>
  <rect x="115" y="48" width="535" height="20" rx="4" fill="#1e293b"/>
  <rect x="115" y="48" width="5" height="20" rx="2" fill="#f87171"/>
  <text x="105" y="62" text-anchor="end" fill="#cbd5e1" font-size="10">Naive 1,000!</text>
  <text x="128" y="62" fill="#fca5a5" font-size="10">1.10 ms (2,568 digits)</text>
  <rect x="115" y="73" width="535" height="20" rx="4" fill="#1e293b"/>
  <rect x="115" y="73" width="2" height="20" rx="2" fill="#34d399"/>
  <text x="105" y="87" text-anchor="end" fill="#cbd5e1" font-size="10">BPK 1,000!</text>
  <text x="125" y="87" fill="#4ade80" font-size="10" font-weight="bold">0.25 ms (4.40x faster)</text>
  <rect x="115" y="103" width="535" height="20" rx="4" fill="#1e293b"/>
  <rect x="115" y="103" width="122" height="20" rx="4" fill="#f87171"/>
  <text x="105" y="117" text-anchor="end" fill="#cbd5e1" font-size="10">Naive 5,000!</text>
  <text x="244" y="117" fill="#fca5a5" font-size="10">34.28 ms (16,326 digits)</text>
  <rect x="115" y="128" width="535" height="20" rx="4" fill="#1e293b"/>
  <rect x="115" y="128" width="22" height="20" rx="4" fill="#34d399"/>
  <text x="105" y="142" text-anchor="end" fill="#cbd5e1" font-size="10">BPK 5,000!</text>
  <text x="144" y="142" fill="#4ade80" font-size="10" font-weight="bold">6.17 ms (5.56x faster, 1,249 zeros stripped)</text>
  <rect x="115" y="158" width="535" height="20" rx="4" fill="#1e293b"/>
  <rect x="115" y="158" width="535" height="20" rx="4" fill="#f87171"/>
  <text x="105" y="172" text-anchor="end" fill="#cbd5e1" font-size="10">Naive 10,000!</text>
  <text x="656" y="172" fill="#fca5a5" font-size="10">150.56 ms</text>
  <rect x="115" y="182" width="535" height="18" rx="4" fill="#1e293b"/>
  <rect x="115" y="182" width="87" height="18" rx="4" fill="#34d399"/>
  <text x="105" y="195" text-anchor="end" fill="#cbd5e1" font-size="10">BPK 10,000!</text>
  <text x="208" y="195" fill="#4ade80" font-size="10" font-weight="bold">24.39 ms (6.17x faster, 35,660 digits) | 20,000! (77,338 dig): 103.88 ms</text>
</svg>"""


def svg_bitplane_tree() -> str:
    return """<svg viewBox="0 0 760 175" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="0" width="760" height="175" rx="8" fill="#0f172a"/>
  <text x="380" y="23" text-anchor="middle" fill="#e2e8f0" font-size="12.5" font-weight="bold">Bit-Plane Decomposition of Prime Exponents &amp; Balanced Karatsuba Merge</text>
  <rect x="24" y="40" width="215" height="112" rx="6" fill="#1e293b" stroke="#38bdf8"/>
  <text x="131" y="59" text-anchor="middle" fill="#38bdf8" font-size="11" font-weight="bold">Exponent Bit-Planes (1000!)</text>
  <text x="34" y="79" fill="#cbd5e1" font-size="10">e_3 = 498  = 111110010_2</text>
  <text x="34" y="96" fill="#cbd5e1" font-size="10">e_7 = 164  = 010100100_2</text>
  <text x="34" y="113" fill="#cbd5e1" font-size="10">e_11 = 98  = 001100010_2</text>
  <text x="34" y="130" fill="#94a3b8" font-size="10">... (p=5 stripped via 10^v5)</text>
  <line x1="239" y1="96" x2="275" y2="96" stroke="#94a3b8" stroke-width="2"/>
  <polygon points="275,91 285,96 275,101" fill="#94a3b8"/>
  <rect x="285" y="40" width="220" height="112" rx="6" fill="#1e293b" stroke="#f59e0b"/>
  <text x="395" y="59" text-anchor="middle" fill="#f59e0b" font-size="11" font-weight="bold">Balanced Chunk Tree P_b</text>
  <text x="296" y="79" fill="#cbd5e1" font-size="10">Leaf chunks c_i &#8804; 10^9</text>
  <text x="296" y="96" fill="#cbd5e1" font-size="10">[c0*c1]  [c2*c3]  [c4*c5]</text>
  <text x="296" y="113" fill="#cbd5e1" font-size="10">  \\  /     \\  /     |</text>
  <text x="296" y="130" fill="#4ade80" font-size="10">Balanced halves -> O(N^1.585)</text>
  <line x1="505" y1="96" x2="541" y2="96" stroke="#94a3b8" stroke-width="2"/>
  <polygon points="541,91 551,96 541,101" fill="#94a3b8"/>
  <rect x="551" y="40" width="185" height="112" rx="6" fill="#1e293b" stroke="#34d399"/>
  <text x="643" y="59" text-anchor="middle" fill="#34d399" font-size="11" font-weight="bold">Horner Bit Reconstruction</text>
  <text x="562" y="80" fill="#cbd5e1" font-size="10">for b = H down to 0:</text>
  <text x="562" y="98" fill="#cbd5e1" font-size="10">  acc = acc^2 * P_b</text>
  <text x="562" y="116" fill="#cbd5e1" font-size="10">core = acc * 2^(v2 - v5)</text>
  <text x="562" y="136" fill="#4ade80" font-size="10" font-weight="bold">n! = core * 10^v5 exact!</text>
</svg>"""


def code_block(text: str, title: str) -> str:
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return (
        f'<div class="code-wrap"><div class="code-title">{title}</div>'
        f'<pre class="code-pre"><code>{safe}</code></pre></div>'
    )


def render_document() -> str:
    core_snippet = """// FACT-BPK Horner Bit-Plane Loop (examples/16_factorial_bpk.sc, <= 95 chars/line)
while @bound(32) (i_b >= 0) {
  if b_started {
    i_nl = arena_mul_fast(inout l_arena, in i_acc, in i_al, in i_acc, in i_al, in i_t, in i_s);
    arena_copy(inout l_arena, in i_t, in i_nl, in i_acc);
    i_al = i_nl;
  }
  // Pack odd primes != 5 where bit_b(e_p)==1 into <=10^9 chunks -> Karatsuba tree -> acc*P_b
  i_b -= 1;
}"""

    html = """
<section class="chapter">
  <div style="padding: 26px 22px; background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: #f8fafc; border-radius: 10px; margin-bottom: 16px;">
    <div style="font-size: 11px; letter-spacing: 2px; text-transform: uppercase; color: #93c5fd; margin-bottom: 8px;">stackC Mathematical Foundations &amp; Algorithm Monograph</div>
    <h1 style="color: #ffffff; font-size: 25px; margin: 0 0 8px 0; line-height: 1.2;">The <code>FACT-BPK</code> Fast Exact Factorial Algorithm</h1>
    <p style="color: #cbd5e1; font-size: 13px; margin: 0 0 12px 0;">Odd-Prime Legendre Bit-Planes, 10<sup>v<sub>5</sub></sup> Trailing-Zero Stripping, Iterative Arena Karatsuba Product Trees, and Formal Correctness &amp; Complexity Proofs</p>
    <div style="font-size: 11px; color: #93c5fd;">Verified Implementation: <code>examples/16_factorial_bpk.sc</code> &rarr; <code>factorial_bpk.exe</code> | Explored via <code>sc_top_runs.exe</code></div>
  </div>

  <div class="callout">
    <strong>Abstract &amp; Honest Complexity Positioning.</strong> Writing all exact decimal digits of <em>n</em>! requires producing <em>D</em>(<em>n</em>) = &Theta;(<em>n</em> log <em>n</em>) digits (<em>B</em> = &Theta;(<em>n</em> log <em>n</em>) bits), imposing an absolute &Omega;(<em>n</em> log <em>n</em>) information-theoretic lower bound. Within this bound, <strong>FACT-BPK</strong> computes exact <em>n</em>! using: (1) closed-form Legendre valuation stripping <em>v</em><sub>2</sub>(<em>n</em>!) = <em>n</em> &minus; popcnt(<em>n</em>) and <em>v</em><sub>5</sub>(<em>n</em>!) to factor out 10<sup><em>v</em><sub>5</sub></sup> and <em>p</em> = 5 upfront; (2) binary exponent bit-planes over odd primes <em>p</em> &notin; {2, 5} packed into 30-bit chunks (&le; 10<sup>9</sup>) with balanced binary product trees; and (3) an explicit work-stack multi-level Karatsuba multiplier in a flat base-10<sup>9</sup> arena (zero heap allocation). Theoretically, FACT-BPK belongs to the Borwein/Luschny prime-factorization family: <em>O</em>(<em>B</em><sup>log<sub>2</sub> 3</sup> log <em>n</em>) &approx; <em>O</em>(<em>n</em><sup>1.585</sup> log<sup>2.585</sup> <em>n</em>) bit work under Karatsuba (matching Schonhage–Strassen / Furer <em>O</em>(<em>n</em> log<sup>2</sup> <em>n</em> log log <em>n</em>) if NTT limbs replace Karatsuba), strictly beating naive <em>O</em>(<em>n</em><sup>2</sup> / log <em>n</em>) sequential loops while eliminating ~7.0% of decimal digits via 10<sup><em>v</em><sub>5</sub></sup> stripping. Empirically, FACT-BPK computes 10,000! (35,660 exact digits) in <strong>24.39 ms</strong> (<strong>6.17&times;</strong> faster than sequential base-10<sup>9</sup> multiplication at 150.56 ms) and 20,000! (77,338 digits) in <strong>103.88 ms</strong>.
  </div>

  <h2>1. Comparative Asymptotic Complexity</h2>
  <table>
    <thead><tr><th>Algorithm Family</th><th>Bit Complexity (w/ <em>M</em>(<em>B</em>))</th><th>With Karatsuba / NTT</th><th>Trailing-Zero &amp; Memory Notes</th></tr></thead>
    <tbody>
      <tr><td><strong>Sequential Multiply (<code>2..n</code>)</strong></td><td>&Theta;(<em>n</em> &middot; <em>B</em> / log <em>n</em>)</td><td>&Theta;(<em>n</em><sup>2</sup> / log <em>n</em>)</td><td>Unbalanced <em>B</em> &times; 1-limb ops; carries all <em>v</em><sub>5</sub> trailing zeros</td></tr>
      <tr><td><strong>Divide &amp; Conquer Range Tree</strong></td><td><em>O</em>(<em>M</em>(<em>B</em>) log <em>n</em>)</td><td><em>O</em>(<em>n</em><sup>1.585</sup>) / <em>O</em>(<em>n</em> log<sup>2</sup> <em>n</em> log log <em>n</em>)</td><td>Still multiplies factors of 2 and 5 across full tree height</td></tr>
      <tr><td><strong>Luschny Prime-Swing</strong></td><td><em>O</em>(<em>M</em>(<em>B</em>) log <em>n</em>)</td><td><em>O</em>(<em>n</em><sup>1.585</sup>) / NTT near-opt</td><td>Drops powers of 2 via swing numbers; requires final shift</td></tr>
      <tr><td><strong>FACT-BPK (Ours)</strong></td><td><strong><em>O</em>(<em>M</em>(<em>B</em>) log <em>n</em>)</strong></td><td><strong><em>O</em>(<em>B</em><sup>1.585</sup> log <em>n</em>) Karatsuba</strong></td><td><strong>Strips 10<sup><em>v</em><sub>5</sub></sup> (~7.0% smaller core), 0 heap alloc, iterative work-stack</strong></td></tr>
    </tbody>
  </table>

  <h2>2. Algorithm Architecture &amp; Bit-Plane Formulation</h2>
  <div class="diagram-box">__PIPE_SVG__<div class="diagram-cap"><strong>Figure 1.</strong> Four-stage FACT-BPK pipeline separating 10<sup>v5</sup> trailing zeros, odd-prime binary bit-planes, balanced Karatsuba chunk trees, and final 2^(v2-v5) scaling.</div></div>
  <div class="diagram-box">__TREE_SVG__<div class="diagram-cap"><strong>Figure 2.</strong> Binary exponent bit-plane decomposition of odd primes (<em>p</em> &ne; 2, 5) with Horner squaring.</div></div>

  __CORE_CODE__

  <h2>3. Formal Proofs</h2>

  <div class="thm-box">
    <div class="thm-title">Lemma 1 (Exact Base-10 Zero-Stripping Decomposition &amp; 2-Adic Valuation Identity).</div>
    For every integer <em>n</em> &ge; 0, let <em>v</em><sub>2</sub>(<em>n</em>!) = <em>n</em> &minus; popcnt(<em>n</em>) and <em>v</em><sub>5</sub>(<em>n</em>!) = &sum;<sub><em>j</em>&ge;1</sub> &lfloor;<em>n</em>/5<sup><em>j</em></sup>&rfloor;. Then <em>v</em><sub>2</sub>(<em>n</em>!) &ge; <em>v</em><sub>5</sub>(<em>n</em>!) holds unconditionally, and <em>n</em>! factors uniquely as
    <span class="math-eq">n! = 10<sup>v<sub>5</sub></sup> &middot; C(n), &nbsp;&nbsp;&nbsp; C(n) = 2<sup>v<sub>2</sub> &minus; v<sub>5</sub></sup> &middot; &prod;<sub>3 &le; p &le; n, p &ne; 5</sub> p<sup>e<sub>p</sub>(n)</sup>, &nbsp;&nbsp; e<sub>p</sub>(n) = &sum;<sub>j&ge;1</sub> &lfloor;n / p<sup>j</sup>&rfloor;,</span>
    where <em>C</em>(<em>n</em>) &not;&equiv; 0 (mod 10) has exactly <em>v</em><sub>5</sub> fewer decimal digits than <em>n</em>! and requires no division at all to form base-10 trailing zeros.
  </div>
  <div class="proof-box">
    <strong>Proof.</strong> By Legendre's formula, for any prime <em>p</em>, the <em>p</em>-adic valuation of <em>n</em>! is <em>v<sub>p</sub></em>(<em>n</em>!) = &sum;<sub><em>j</em>&ge;1</sub> &lfloor;<em>n</em>/<em>p<sup>j</sup></em>&rfloor;. Let the base-2 expansion of <em>n</em> be &sum;<sub><em>k</em>&ge;0</sub> <em>b<sub>k</sub></em> 2<sup><em>k</em></sup> (so popcnt(<em>n</em>) = &sum; <em>b<sub>k</sub></em>). Each bit <em>b<sub>k</sub></em> contributes &sum;<sub>1&le;<em>j</em>&le;<em>k</em></sub> 2<sup><em>k</em>&minus;<em>j</em></sup> = 2<sup><em>k</em></sup> &minus; 1 to &sum;<sub><em>j</em>&ge;1</sub> &lfloor;<em>n</em>/2<sup><em>j</em></sup>&rfloor;, yielding <em>v</em><sub>2</sub>(<em>n</em>!) = &sum; <em>b<sub>k</sub></em>(2<sup><em>k</em></sup> &minus; 1) = <em>n</em> &minus; popcnt(<em>n</em>). Next, since &lfloor;<em>n</em>/5<sup><em>j</em></sup>&rfloor; &le; &lfloor;<em>n</em>/2<sup><em>j</em></sup>&rfloor; term-by-term for every <em>j</em> &ge; 1, <em>v</em><sub>5</sub>(<em>n</em>!) &le; <em>v</em><sub>2</sub>(<em>n</em>!) unconditionally. Factoring 10<sup><em>v</em><sub>5</sub></sup> = 2<sup><em>v</em><sub>5</sub></sup> &middot; 5<sup><em>v</em><sub>5</sub></sup> leaves 2<sup><em>v</em><sub>2</sub>&minus;<em>v</em><sub>5</sub></sup> and zero factors of 5 inside <em>C</em>(<em>n</em>), so gcd(<em>C</em>(<em>n</em>), 5) = 1 and hence 10 &nmid; <em>C</em>(<em>n</em>). Asymptotically <em>v</em><sub>5</sub>(<em>n</em>!) = <em>n</em>/4 + <em>O</em>(log <em>n</em>) while log<sub>10</sub>(<em>n</em>!) = <em>n</em> log<sub>10</sub>(<em>n</em>/<em>e</em>) + <em>O</em>(log <em>n</em>), cutting limb size across every squaring and tree merge (e.g., 2,499/35,660 = 7.01% at <em>n</em> = 10<sup>4</sup>). <span class="qed">&#9633;</span>
  </div>

  <div class="thm-box">
    <div class="thm-title">Lemma 2 (Overflow-Free Base-10<sup>9</sup> Carry Invariant &amp; Iterative Karatsuba Validity).</div>
    Inside the flat arena <code>l_arena</code> with base <em>B</em> = 10<sup>9</sup>, if every operand limb satisfies 0 &le; <em>a<sub>i</sub></em>, <em>b<sub>j</sub></em> &lt; 10<sup>9</sup>, then (a) every intermediate accumulator <code>i_cur</code> inside <code>arena_schoolbook_mul</code> satisfies 0 &le; <code>i_cur</code> &le; 10<sup>18</sup> &minus; 1 &lt; 2<sup>60</sup> &lt; 2<sup>63</sup> &minus; 1 (zero signed 64-bit overflow and exact quotient via <code>idiv64</code>); and (b) splitting <em>A</em> = <em>A</em><sub>0</sub> + <em>A</em><sub>1</sub><em>B<sup>m</sup></em>, <em>B</em><sub>num</sub> = <em>B</em><sub>0</sub> + <em>B</em><sub>1</sub><em>B<sup>m</sup></em> yields non-negative <em>P</em><sub>3</sub> &minus; <em>Z</em><sub>0</sub> &minus; <em>Z</em><sub>2</sub> = <em>A</em><sub>0</sub><em>B</em><sub>1</sub> + <em>A</em><sub>1</sub><em>B</em><sub>0</sub> &ge; 0 computed disjointly in upper arena slots.
  </div>
  <div class="proof-box">
    <strong>Proof.</strong> Because carry propagation runs on every inner <em>j</em>-iteration, before the update at index <em>d</em> = <em>i</em> + <em>j</em> we have 0 &le; <code>l_arena[d]</code> &le; 10<sup>9</sup> &minus; 1 and 0 &le; <code>i_carry</code> &le; 10<sup>9</sup> &minus; 1. Therefore <code>i_cur</code> &le; (10<sup>9</sup> &minus; 1) + (10<sup>9</sup> &minus; 1)<sup>2</sup> + (10<sup>9</sup> &minus; 1) = 10<sup>18</sup> &minus; 1 &lt; 2<sup>60</sup> &lt; 2<sup>62</sup>, remaining strictly inside signed 64-bit <code>i64</code> (max 9.223 &times; 10<sup>18</sup>) for arbitrary operand lengths and ensuring <code>i_carry_new = floor(i_cur / 10^9) &le; 10^9 - 1</code> by induction. Next, in <code>arena_mul_fast</code>, Z<sub>0</sub> = <em>A</em><sub>0</sub><em>B</em><sub>0</sub> &ge; 0 and Z<sub>2</sub> = <em>A</em><sub>1</sub><em>B</em><sub>1</sub> &ge; 0 are written to disjoint ranges [<em>do</em>, <em>do</em>+2<em>m</em>) and [<em>do</em>+2<em>m</em>, <em>do</em>+<em>al</em>+<em>bl</em>), while P<sub>3</sub> = (<em>A</em><sub>0</sub>+<em>A</em><sub>1</sub>)(<em>B</em><sub>0</sub>+<em>B</em><sub>1</sub>) = Z<sub>0</sub> + Z<sub>2</sub> + (<em>A</em><sub>0</sub><em>B</em><sub>1</sub> + <em>A</em><sub>1</sub><em>B</em><sub>0</sub>) &ge; Z<sub>0</sub> + Z<sub>2</sub> prevents underflow in borrow propagation. The explicit 3-stage stack writes children into strictly higher monotonically advancing scratch regions [<em>scr</em>, &infin;), precluding aliasing. <span class="qed">&#9633;</span>
  </div>

  <div class="thm-box">
    <div class="thm-title">Theorem 1 (Unconditional Exactness of FACT-BPK Odd-Prime Bit-Plane Factorization).</div>
    For every integer <em>n</em> &ge; 0, algorithm <code>fact_bpk_exact</code> produces exact <em>C</em>(<em>n</em>) = <em>n</em>!/10<sup><em>v</em><sub>5</sub></sup> and exact trailing-zero count <em>v</em><sub>5</sub>(<em>n</em>!).
  </div>
  <div class="proof-box">
    <strong>Proof.</strong> By Lemma 1, <em>C</em>(<em>n</em>) = 2<sup><em>v</em><sub>2</sub>&minus;<em>v</em><sub>5</sub></sup> &prod;<sub><em>p</em>&isin;&Rho;<sub><em>n</em></sub></sub> <em>p</em><sup><em>e<sub>p</sub></em></sup> where &Rho;<sub><em>n</em></sub> = {3 &le; <em>p</em> &le; <em>n</em> prime, <em>p</em> &ne; 5}. Let <em>H</em> = &lfloor;log<sub>2</sub> max<sub><em>p</em></sub> <em>e<sub>p</sub></em>&rfloor; = 63 &minus; clz(<em>e</em><sub>max</sub>). Expand each exponent in binary: <em>e<sub>p</sub></em> = &sum;<sub><em>b</em>=0</sub><sup><em>H</em></sup> &beta;<sub><em>p,b</em></sub> 2<sup><em>b</em></sup> (&beta;<sub><em>p,b</em></sub> &isin; {0, 1}). Define the bit-plane prime product <em>P<sub>b</sub></em> = &prod;<sub><em>p</em>&isin;&Rho;<sub><em>n</em></sub>, &beta;<sub><em>p,b</em></sub>=1</sub> <em>p</em>. Because chunk packing multiplies only positive integers &le; 10<sup>9</sup> (strictly below 2<sup>30</sup>, so chunk products never overflow <code>i64</code>) and the balanced binary tree computes their exact associative product, each <em>P<sub>b</sub></em> is exact by Lemma 2. Iterating downward from <em>b</em> = <em>H</em> to 0 with invariant <em>A</em><sub><em>b</em>+1</sub> = &prod;<sub><em>p</em></sub> <em>p</em><sup>&lfloor;<em>e<sub>p</sub></em>/2<sup><em>b</em>+1</sup>&rfloor;</sup> gives <em>A<sub>b</sub></em> = <em>A</em><sub><em>b</em>+1</sub><sup>2</sup> &middot; <em>P<sub>b</sub></em> = &prod;<sub><em>p</em></sub> <em>p</em><sup>2&lfloor;<em>e<sub>p</sub></em>/2<sup><em>b</em>+1</sup>&rfloor; + &beta;<sub><em>p,b</em></sub></sup> = &prod;<sub><em>p</em></sub> <em>p</em><sup>&lfloor;<em>e<sub>p</sub></em>/2<sup><em>b</em></sup>&rfloor;</sup>. At <em>b</em> = 0, <em>A</em><sub>0</sub> equals exact &prod;<sub><em>p</em>&isin;&Rho;<sub><em>n</em></sub></sub> <em>p</em><sup><em>e<sub>p</sub></em></sup>. Finally, multiplying once by 2<sup><em>v</em><sub>2</sub>&minus;<em>v</em><sub>5</sub></sup> via repeated binary squaring yields exact <em>C</em>(<em>n</em>). <span class="qed">&#9633;</span>
  </div>

  <div class="thm-box">
    <div class="thm-title">Theorem 2 (Asymptotic Runtime Bound &amp; Why FACT-BPK Accelerates over Naive Multiplication).</div>
    Let <em>B</em> = log<sub>2</sub>(<em>n</em>!) = &Theta;(<em>n</em> log <em>n</em>). Sequential loop multiplication incurs &Theta;(<em>n</em><sup>2</sup> / log <em>n</em>) bit operations, whereas balanced Karatsuba bit-plane prime factorization runs in <em>O</em>(<em>B</em><sup>log<sub>2</sub> 3</sup> log <em>n</em>) &approx; <em>O</em>(<em>n</em><sup>1.585</sup> log<sup>2.585</sup> <em>n</em>) bit operations (&Theta;(<em>n</em><sup>0.415</sup> / log<sup>3.585</sup> <em>n</em>) asymptotic factor improvement), compounded by 10<sup><em>v</em><sub>5</sub></sup> zero stripping (~7% fewer limbs) and greedy 30-bit prime chunk packing (reducing tree leaves by ~7&times;).
  </div>
  <div class="proof-box">
    <strong>Proof.</strong> Naive iteration multiplies a growing accumulator of <em>k</em> log <em>k</em> bits by <em>k</em> &le; <em>n</em>, requiring &Theta;(&sum;<sub><em>k</em>=1..<em>n</em></sub> (<em>k</em> log <em>k</em> / log <em>B</em>)) = &Theta;(<em>n</em><sup>2</sup> / log <em>n</em>) word operations. In FACT-BPK, across bit-planes <em>b</em> = 0..<em>H</em> with <em>H</em> = &Theta;(log <em>n</em>), the total bit-length of all chunks appearing in plane <em>b</em> is <em>S<sub>b</sub></em> &le; <em>B</em> / 2<sup><em>b</em></sup> (in fact, bit-plane <em>b</em> holds primes &le; <em>n</em>/2<sup><em>b</em></sup> whose log-sum is bounded by <em>O</em>(<em>n</em> log <em>n</em> / 2<sup><em>b</em></sup>)). Within plane <em>b</em>, a balanced binary tree of Karatsuba multiplies over total size <em>S<sub>b</sub></em> satisfies <em>W</em>(<em>S<sub>b</sub></em>) = 2<em>W</em>(<em>S<sub>b</sub></em>/2) + <em>O</em>(<em>S<sub>b</sub></em><sup>log<sub>2</sub> 3</sup>) = <em>O</em>(<em>S<sub>b</sub></em><sup>log<sub>2</sub> 3</sup>). Summing geometric squarings + plane merges over <em>b</em> = 0..<em>H</em> converges to &sum;<sub><em>b</em>&ge;0</sub> <em>O</em>((<em>B</em> / 2<sup><em>b</em></sup>)<sup>1.585</sup>) + <em>O</em>(log <em>n</em> &middot; <em>B</em><sup>1.585</sup>) = <em>O</em>(<em>B</em><sup>1.585</sup> log <em>n</em>). Replacing sequential single-prime products with 30-bit packed chunks (&le; 10<sup>9</sup>) collapses multiple prime multiplies into single CPU <code>i64</code> products before entering the arena, explaining the observed widening speedup from 4.40&times; at 10<sup>3</sup>! to 6.17&times; at 10<sup>4</sup>!. <span class="qed">&#9633;</span>
  </div>

  <h2>4. Empirical Native Verification &amp; Speedup Benchmarks</h2>
  <div class="diagram-box">__SCALE_SVG__<div class="diagram-cap"><strong>Figure 3.</strong> Native wall-clock runtime comparison (<code>factorial_bpk.exe --smoke-test</code>) verifying bit-identical outputs between <code>FACT-BPK</code> and sequential multiplication while speedup widens cleanly from 4.40&times; (1,000!) to 6.17&times; (10,000!).</div></div>

  <table>
    <thead><tr><th>Factorial Query</th><th>Total Digits</th><th>Stripped 10<sup>v<sub>5</sub></sup></th><th>Exact Head / Non-Zero Tail</th><th>FACT-BPK ms</th><th>Naive Seq ms</th><th>Speedup</th></tr></thead>
    <tbody>
      <tr><td><strong>20!</strong></td><td>19</td><td>4</td><td><code>24329020081766...</code> (verified exact)</td><td>&lt; 0.01 ms</td><td>&mdash;</td><td>Exact</td></tr>
      <tr><td><strong>100!</strong></td><td>158</td><td>24</td><td><code>933262154439441526...185210916864</code></td><td>&lt; 0.01 ms</td><td>&mdash;</td><td>Exact</td></tr>
      <tr><td><strong>1,000!</strong></td><td>2,568</td><td>249</td><td><code>402387260077093773...970027753472</code></td><td><strong>0.25 ms</strong></td><td>1.10 ms</td><td><strong>4.40&times;</strong></td></tr>
      <tr><td><strong>5,000!</strong></td><td>16,326</td><td>1,249</td><td><code>422857792660554352...550937833472</code></td><td><strong>6.17 ms</strong></td><td>34.28 ms</td><td><strong>5.56&times;</strong></td></tr>
      <tr><td><strong>10,000!</strong></td><td>35,660</td><td>2,499</td><td><code>284625968091705451...948001579008</code></td><td><strong>24.39 ms</strong></td><td>150.56 ms</td><td><strong>6.17&times;</strong></td></tr>
      <tr><td><strong>20,000!</strong></td><td>77,338</td><td>4,999</td><td>77,338 exact digits (bit-plane core)</td><td><strong>103.88 ms</strong></td><td>~630 ms (est)</td><td><strong>~6.1&times;+</strong></td></tr>
    </tbody>
  </table>
</section>
"""
    return (
        html.replace("__PIPE_SVG__", svg_bpk_pipeline())
        .replace("__TREE_SVG__", svg_bitplane_tree())
        .replace("__CORE_CODE__", code_block(core_snippet, "Listing 1. Core FACT-BPK Horner Bit-Plane Reconstruction & Karatsuba Tree Dispatch (stackC):"))
        .replace("__SCALE_SVG__", svg_complexity_scaling())
    )


def validate_svgs(html_text: str) -> int:
    svgs = re.findall(r"<svg\b.*?</svg>", html_text, flags=re.DOTALL)
    for svg in svgs:
        ET.fromstring(svg)
    return len(svgs)


def validate_code_line_widths(html_text: str) -> list[str]:
    warnings: list[str] = []
    blocks = re.findall(r'<pre class="code-pre"><code>(.*?)</code></pre>', html_text, flags=re.DOTALL)
    for b_idx, raw in enumerate(blocks, start=1):
        plain = re.sub(r"<[^>]+>", "", raw)
        plain = plain.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        for l_idx, line in enumerate(plain.splitlines(), start=1):
            if len(line) > 95:
                warnings.append(f"Block #{b_idx} line {l_idx} length={len(line)}: {line[:60]}...")
    return warnings


def find_browser() -> Path:
    for p in (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ):
        if p.exists():
            return p
    raise FileNotFoundError("Chrome/Edge not found for PDF printing.")


def count_pdf_pages(pdf_path: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", pdf_path.read_bytes()))


def main() -> int:
    body = render_document()
    full_html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8" />\n'
        "<title>The FACT-BPK Fast Factorial Algorithm — Formal Proof</title>\n"
        f"<style>{PROOF_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        + body
        + "\n</body>\n</html>\n"
    )

    svg_count = validate_svgs(full_html)
    print(f"Validated {svg_count} inline SVG diagrams (XML clean).")
    width_warnings = validate_code_line_widths(full_html)
    if width_warnings:
        for w in width_warnings:
            print("WIDTH WARN:", w)
    else:
        print("All code lines <= 95 chars.")

    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"Wrote HTML: {HTML_PATH} ({HTML_PATH.stat().st_size} bytes)")

    browser = find_browser()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"PDF print failed with code {proc.returncode}")

    pages = count_pdf_pages(PDF_PATH)
    print(f"Wrote PDF: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes, {pages} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
