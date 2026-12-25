"""Shared CSS, syntax highlighting, card helpers, and 10 SVG diagrams for the Human Guide."""
from __future__ import annotations

import html
import re

CSS = r"""
@page {
  size: letter;
  margin: 0.72in 0.70in 0.76in 0.70in;
  @top-left {
    content: "Why stackC Is Optimal for AI Programming • Deep Engineering Guide";
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 8.5pt;
    color: #64748b;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @top-right {
    content: "Language + Compiler Co-Design (v3.0)";
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 8.5pt;
    color: #4f46e5;
    font-weight: 600;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @bottom-left {
    content: "A Practical Guide for Engineers • LLM Token Economics to Bare-Metal Silicon";
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 8pt;
    color: #94a3b8;
  }
  @bottom-right {
    content: "Page " counter(page) " of " counter(pages);
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 8.5pt;
    font-weight: 600;
    color: #334155;
  }
}

@page :first {
  margin: 0.52in 0.62in 0.52in 0.62in;
  @top-left { content: none; border: none; }
  @top-right { content: none; border: none; }
  @bottom-left { content: none; }
  @bottom-right { content: none; }
}

* { box-sizing: border-box; }

body {
  font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 10.2pt;
  line-height: 1.56;
  color: #1e293b;
  margin: 0;
  padding: 0;
  background: #ffffff;
}

.cover-page {
  min-height: 9.75in;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 0.2in 0.08in;
  break-after: page;
}

.cover-band {
  background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 52%, #064e3b 100%);
  color: #f8fafc;
  border-radius: 14px;
  padding: 34px 36px 30px 36px;
  box-shadow: 0 10px 28px rgba(15, 23, 42, 0.2);
}

.cover-kicker {
  text-transform: uppercase;
  letter-spacing: 1.5px;
  font-size: 8.8pt;
  font-weight: 700;
  color: #5eead4;
  margin-bottom: 10px;
}

.cover-title {
  font-size: 27pt;
  font-weight: 800;
  line-height: 1.14;
  margin: 0 0 12px 0;
  color: #ffffff;
}

.cover-title .accent { color: #38bdf8; }

.cover-subtitle {
  font-size: 11.4pt;
  line-height: 1.52;
  color: #cbd5e1;
  margin: 0 0 18px 0;
  max-width: 96%;
}

.cover-pills { display: flex; flex-wrap: wrap; gap: 8px; }

.cover-pill {
  background: rgba(255, 255, 255, 0.11);
  border: 1px solid rgba(255, 255, 255, 0.22);
  color: #f1f5f9;
  font-size: 8.4pt;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
}

.thesis-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 11px;
  margin-top: 20px;
}

.thesis-card {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 4px solid #4f46e5;
  border-radius: 8px;
  padding: 11px 13px;
}

.thesis-card.teal { border-left-color: #0d9488; }
.thesis-card.sky { border-left-color: #0284c7; }
.thesis-card.amber { border-left-color: #d97706; }

.thesis-title {
  font-size: 9.8pt;
  font-weight: 700;
  color: #0f172a;
  margin: 0 0 4px 0;
}

.thesis-desc {
  font-size: 8.8pt;
  color: #475569;
  margin: 0;
  line-height: 1.44;
}

.cover-footer {
  border-top: 1px solid #cbd5e1;
  padding-top: 11px;
  font-size: 8.6pt;
  color: #475569;
  display: flex;
  justify-content: space-between;
}

.toc-page { break-after: page; }

.toc-title {
  font-size: 20pt;
  font-weight: 800;
  color: #0f172a;
  margin: 0 0 8px 0;
  padding-bottom: 8px;
  border-bottom: 2.5px solid #4f46e5;
}

.toc-list { list-style: none; padding: 0; margin: 12px 0 18px 0; }

.toc-item {
  display: flex;
  align-items: baseline;
  padding: 7px 6px;
  border-bottom: 1px dashed #cbd5e1;
  break-inside: avoid;
}

.toc-ch {
  font-weight: 800;
  color: #4f46e5;
  min-width: 82px;
  font-size: 9.6pt;
}

.toc-name { font-weight: 600; color: #0f172a; font-size: 9.8pt; }

.toc-sub {
  display: block;
  font-weight: 400;
  font-size: 8.6pt;
  color: #475569;
  margin-top: 1px;
}

.chapter { break-before: page; }

.part-tag {
  display: inline-block;
  background: #e0e7ff;
  color: #3730a3;
  font-size: 7.8pt;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 1px;
  padding: 2px 8px;
  border-radius: 4px;
  margin-bottom: 6px;
}

.chapter-banner {
  border-left: 5px solid #4f46e5;
  padding: 5px 0 5px 14px;
  margin-bottom: 14px;
  background: linear-gradient(90deg, #eef2ff 0%, #ffffff 78%);
}

.chapter-num {
  text-transform: uppercase;
  letter-spacing: 1.2px;
  font-size: 8.5pt;
  font-weight: 800;
  color: #4f46e5;
}

.chapter-title {
  font-size: 18pt;
  font-weight: 800;
  color: #0f172a;
  margin: 2px 0 0 0;
  line-height: 1.2;
}

h2 {
  font-size: 12.6pt;
  font-weight: 700;
  color: #0f172a;
  margin: 18px 0 7px 0;
  padding-bottom: 4px;
  border-bottom: 1px solid #cbd5e1;
  break-after: avoid;
}

h3 {
  font-size: 10.6pt;
  font-weight: 700;
  color: #1e293b;
  margin: 13px 0 5px 0;
  break-after: avoid;
}

p { margin: 0 0 9px 0; text-align: left; }
ul, ol { margin: 4px 0 11px 0; padding-left: 20px; }
li { margin-bottom: 4px; }

code {
  font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
  font-size: 8.9pt;
  background: #f1f5f9;
  color: #0f172a;
  padding: 1px 4px;
  border-radius: 3px;
}

.kpi-row {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 8px;
  margin: 10px 0 14px 0;
  break-inside: avoid;
}

.kpi-box {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  padding: 8px 10px;
  text-align: center;
}

.kpi-val {
  font-size: 13.5pt;
  font-weight: 800;
  color: #4f46e5;
  line-height: 1.15;
}

.kpi-lbl { font-size: 7.9pt; color: #475569; margin-top: 2px; }

.sbs-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  margin: 10px 0 12px 0;
  break-inside: avoid;
}

.sbs-card {
  border: 1px solid #cbd5e1;
  border-radius: 7px;
  padding: 10px 12px;
  background: #f8fafc;
}

.sbs-card.good {
  background: #ecfdf5;
  border-color: #6ee7b7;
}

.sbs-card.bad {
  background: #fff1f2;
  border-color: #fda4af;
}

.sbs-head {
  font-size: 9pt;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.6px;
  margin-bottom: 5px;
  color: #0f172a;
}

.code-card {
  margin: 10px 0 12px 0;
  border-radius: 7px;
  overflow: hidden;
  border: 1px solid #334155;
  background: #0f172a;
  break-inside: avoid;
}

.code-header {
  background: #1e293b;
  color: #e2e8f0;
  font-size: 8.4pt;
  font-weight: 600;
  padding: 5px 12px;
  display: flex;
  justify-content: space-between;
  border-bottom: 1px solid #334155;
}

.code-lang {
  color: #5eead4;
  text-transform: uppercase;
  font-size: 7.8pt;
  letter-spacing: 0.8px;
}

.code-pre {
  margin: 0;
  padding: 10px 12px;
  font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
  font-size: 8.2pt;
  line-height: 1.44;
  color: #e2e8f0;
  white-space: pre;
  overflow-x: hidden;
}

.code-pre code { background: transparent; color: inherit; padding: 0; font-size: inherit; }

.tok-kw { color: #7dd3fc; font-weight: 600; }
.tok-sig { color: #f472b6; font-weight: 600; }
.tok-par { color: #5eead4; font-weight: 700; }
.tok-ty { color: #fde68a; }
.tok-str { color: #86efac; }
.tok-num { color: #c4b5fd; }
.tok-com { color: #64748b; font-style: italic; }
.tok-tmp { color: #fda4af; }
.tok-jkey { color: #7dd3fc; }
.tok-jstr { color: #86efac; }
.tok-jnum { color: #c4b5fd; }
.tok-jbool { color: #fde68a; font-weight: 600; }

.callout {
  border-radius: 7px;
  padding: 10px 13px;
  margin: 11px 0 13px 0;
  border-left: 4px solid #4f46e5;
  background: #eef2ff;
  break-inside: avoid;
}

.callout.takeaway { border-left-color: #059669; background: #ecfdf5; }
.callout.hood { border-left-color: #0284c7; background: #f0f9ff; }
.callout.tradeoff { border-left-color: #d97706; background: #fffbeb; }

.callout-title {
  font-size: 9.2pt;
  font-weight: 800;
  margin: 0 0 4px 0;
  color: #0f172a;
}

.callout-body { font-size: 9.3pt; margin: 0; color: #1e293b; }

.diagram-card {
  margin: 12px 0 15px 0;
  padding: 10px;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  background: #ffffff;
  break-inside: avoid;
}

.diagram-card svg { width: 100%; height: auto; display: block; }

.diagram-caption {
  font-size: 8.6pt;
  color: #475569;
  margin-top: 7px;
  padding-top: 5px;
  border-top: 1px dashed #e2e8f0;
  text-align: center;
}

table.spec-table {
  width: 100%;
  border-collapse: collapse;
  margin: 10px 0 14px 0;
  font-size: 8.8pt;
}

table.spec-table.no-break { break-inside: avoid; }
table.spec-table thead { display: table-header-group; }
table.spec-table tr { break-inside: avoid; }

table.spec-table th {
  background: #1e293b;
  color: #f8fafc;
  font-weight: 700;
  text-align: left;
  padding: 6px 9px;
  border: 1px solid #334155;
}

table.spec-table td {
  padding: 5.5px 9px;
  border: 1px solid #cbd5e1;
  vertical-align: top;
}

table.spec-table tbody tr:nth-child(even) { background: #f8fafc; }
"""

_STACKC_TOKEN_RE = re.compile(
    r"(?P<com>//[^\n]*)"
    r"|(?P<str>\"(?:\\.|[^\"\\])*\")"
    r"|(?P<sig>@[a-zA-Z_][a-zA-Z0-9_]*|\|>|=>)"
    r"|(?P<par>\b(?:functio|par|region|dispatch|in|out|inout|move|reduce|over|chunk|pipe|spawn|join|clear)\b)"
    r"|(?P<kw>\b(?:fn|include|module|if|else|for|step|while|return|yield|pin|prefetch|flush|evict|unpin|export|component|as|let|break|continue|true|false|select|rsqrt|fma|vec|vec2|vec3|vec4|rgba|quat|img|mat|bit_and|bit_or|bit_xor|bit_shl|bit_shr|pack_q16|unpack_q16_x|unpack_q16_y|pack_q10|unpack_q10|oct_encode|oct_decode|hash1|noise2|noise3|fbm2|fbm3|list_sum|list_dot)\b)"
    r"|(?P<ty>\b(?:i64|u64|f64|bool|str|list|vec2|vec3|vec4|quat|rgba|img|mat|void|thread)\b)"
    r"|(?P<tmp>\b[a-z]+_tmp[a-zA-Z0-9_]*\b)"
    r"|(?P<num>\b(?:0x[0-9a-fA-F_]+|[0-9]+(?:\.[0-9]+)?(?:KiB|MiB|GiB|KB|MB|GB|B)?)\b)"
)

_CPP_RUST_RE = re.compile(
    r"(?P<com>//[^\n]*)"
    r"|(?P<str>\"(?:\\.|[^\"\\])*\")"
    r"|(?P<kw>\b(?:fn|let|mut|pub|struct|impl|std|template|typename|const|auto|for|if|else|return|use|Arc|Mutex|Vec|double|float|void|int)\b)"
    r"|(?P<num>\b[0-9]+(?:\.[0-9]+)?\b)"
)

_JSON_TOKEN_RE = re.compile(
    r"(?P<jkey>\"(?:\\.|[^\"\\])*\"\s*(?=:))"
    r"|(?P<jstr>\"(?:\\.|[^\"\\])*\")"
    r"|(?P<jbool>\b(?:true|false|null)\b)"
    r"|(?P<jnum>-?\b[0-9]+(?:\.[0-9]+)?\b)"
)


def _highlight(code: str, pattern: re.Pattern[str], cmap: dict[str, str]) -> str:
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(code):
        if m.start() > pos:
            out.append(html.escape(code[pos:m.start()], quote=False))
        cls = cmap.get(m.lastgroup or "", "")
        txt = html.escape(m.group(0), quote=False)
        out.append(f'<span class="{cls}">{txt}</span>' if cls else txt)
        pos = m.end()
    if pos < len(code):
        out.append(html.escape(code[pos:], quote=False))
    return "".join(out)


def highlight_stackc(code: str) -> str:
    return _highlight(
        code,
        _STACKC_TOKEN_RE,
        {
            "com": "tok-com",
            "str": "tok-str",
            "sig": "tok-sig",
            "par": "tok-par",
            "kw": "tok-kw",
            "ty": "tok-ty",
            "tmp": "tok-tmp",
            "num": "tok-num",
        },
    )


def code_block(code: str, title: str = "", lang: str = "stackc") -> str:
    clean = code.strip("\n")
    if lang == "stackc":
        body = highlight_stackc(clean)
    elif lang in ("json", "jsonl"):
        body = _highlight(clean, _JSON_TOKEN_RE, {"jkey": "tok-jkey", "jstr": "tok-jstr", "jbool": "tok-jbool", "jnum": "tok-jnum"})
    elif lang in ("rust", "cpp", "c++"):
        body = _highlight(clean, _CPP_RUST_RE, {"com": "tok-com", "str": "tok-str", "kw": "tok-kw", "num": "tok-num"})
    else:
        body = html.escape(clean, quote=False)

    header = ""
    if title or lang:
        header = f'<div class="code-header"><span>{html.escape(title)}</span><span class="code-lang">{html.escape(lang)}</span></div>'
    return f'<div class="code-card">{header}<pre class="code-pre"><code>{body}</code></pre></div>'


def callout(kind: str, title: str, body_html: str) -> str:
    return (
        f'<div class="callout {html.escape(kind)}">'
        f'<div class="callout-title">{html.escape(title)}</div>'
        f'<p class="callout-body">{body_html}</p>'
        f'</div>'
    )


def diagram_box(svg_html: str, fig_num: str, caption: str) -> str:
    return (
        f'<div class="diagram-card">'
        f'{svg_html}'
        f'<div class="diagram-caption"><strong>{html.escape(fig_num)}:</strong> {html.escape(caption)}</div>'
        f'</div>'
    )


def table(headers: list[str], rows: list[list[str]], allow_break: bool = False) -> str:
    cls = "spec-table" if allow_break else "spec-table no-break"
    ths = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>'


def kpi_strip(items: list[tuple[str, str]]) -> str:
    boxes = "".join(
        f'<div class="kpi-box"><div class="kpi-val">{html.escape(v)}</div><div class="kpi-lbl">{html.escape(l)}</div></div>'
        for v, l in items
    )
    return f'<div class="kpi-row">{boxes}</div>'


def side_by_side(bad_title: str, bad_html: str, good_title: str, good_html: str) -> str:
    return (
        '<div class="sbs-grid">'
        f'<div class="sbs-card bad"><div class="sbs-head">{html.escape(bad_title)}</div>{bad_html}</div>'
        f'<div class="sbs-card good"><div class="sbs-head">{html.escape(good_title)}</div>{good_html}</div>'
        '</div>'
    )


# ---------------------------------------------------------------------------
# 10 Bespoke Inline SVG Conceptual Diagrams (Strict Valid XML)
# ---------------------------------------------------------------------------

def svg_llm_bottlenecks() -> str:
    return """<svg viewBox="0 0 760 230" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="g-arr-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#e11d48"/>
    </marker>
    <marker id="g-arr-e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="226" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">How an LLM Writes &amp; Fixes Code: Conventional Languages vs. stackC</text>

  <!-- Top track: Legacy -->
  <rect x="18" y="42" width="145" height="62" rx="7" fill="#fff1f2" stroke="#e11d48" stroke-width="1.5"/>
  <text x="90" y="64" text-anchor="middle" font-size="9.5" font-weight="700" fill="#9f1239">1. LLM Generates</text>
  <text x="90" y="80" text-anchor="middle" font-size="8.3" fill="#be123c">Verbose types, lifetimes,</text>
  <text x="90" y="94" text-anchor="middle" font-size="8.3" fill="#be123c">Arc/Mutex, top headers</text>
  <line x1="165" y1="73" x2="195" y2="73" stroke="#e11d48" stroke-width="1.8" marker-end="url(#g-arr-r)"/>

  <rect x="198" y="42" width="165" height="62" rx="7" fill="#fff1f2" stroke="#e11d48" stroke-width="1.5"/>
  <text x="280" y="64" text-anchor="middle" font-size="9.5" font-weight="700" fill="#9f1239">2. Hidden Bugs Appear</text>
  <text x="280" y="80" text-anchor="middle" font-size="8.3" fill="#be123c">Distant type lookup, data</text>
  <text x="280" y="94" text-anchor="middle" font-size="8.3" fill="#be123c">races, cache misses, leaks</text>
  <line x1="365" y1="73" x2="395" y2="73" stroke="#e11d48" stroke-width="1.8" marker-end="url(#g-arr-r)"/>

  <rect x="398" y="42" width="170" height="62" rx="7" fill="#ffe4e6" stroke="#e11d48" stroke-width="1.5"/>
  <text x="483" y="64" text-anchor="middle" font-size="9.5" font-weight="700" fill="#9f1239">3. 800-Token Prose Error</text>
  <text x="483" y="80" text-anchor="middle" font-size="8.3" fill="#881337">ASCII carets + note hints</text>
  <text x="483" y="94" text-anchor="middle" font-size="8.3" fill="#881337">pollute context window</text>
  <line x1="570" y1="73" x2="600" y2="73" stroke="#e11d48" stroke-width="1.8" marker-end="url(#g-arr-r)"/>

  <rect x="603" y="42" width="140" height="62" rx="7" fill="#fecdd3" stroke="#be123c" stroke-width="1.5"/>
  <text x="673" y="67" text-anchor="middle" font-size="9.8" font-weight="800" fill="#881337">High Cost / Slow</text>
  <text x="673" y="84" text-anchor="middle" font-size="8.2" fill="#881337">Multi-turn retry churn</text>

  <!-- Bottom track: stackC -->
  <rect x="18" y="132" width="145" height="72" rx="7" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="90" y="153" text-anchor="middle" font-size="9.5" font-weight="700" fill="#065f46">1. Compact Token Emit</text>
  <text x="90" y="169" text-anchor="middle" font-size="8.3" fill="#047857">Prefixes carry types,</text>
  <text x="90" y="183" text-anchor="middle" font-size="8.3" fill="#047857">|&gt;, ?:, =&gt;, multi-init,</text>
  <text x="90" y="197" text-anchor="middle" font-size="8.3" fill="#047857">bottom @components</text>
  <line x1="165" y1="168" x2="195" y2="168" stroke="#059669" stroke-width="1.8" marker-end="url(#g-arr-e)"/>

  <rect x="198" y="132" width="165" height="72" rx="7" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="280" y="153" text-anchor="middle" font-size="9.5" font-weight="700" fill="#065f46">2. Static Proof Before Run</text>
  <text x="280" y="169" text-anchor="middle" font-size="8.3" fill="#047857">Exact @stack byte math,</text>
  <text x="280" y="183" text-anchor="middle" font-size="8.3" fill="#047857">zero-lock DAG, GPU warp</text>
  <text x="280" y="197" text-anchor="middle" font-size="8.3" fill="#047857">divergence scored upfront</text>
  <line x1="365" y1="168" x2="395" y2="168" stroke="#059669" stroke-width="1.8" marker-end="url(#g-arr-e)"/>

  <rect x="398" y="132" width="170" height="72" rx="7" fill="#0f172a" stroke="#10b981" stroke-width="1.6"/>
  <text x="483" y="153" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5eead4">3. ~35-Token JSONL Fix</text>
  <text x="483" y="170" text-anchor="middle" font-family="Consolas, monospace" font-size="8.0" fill="#e2e8f0">{"code":"E_STACK_OVF",</text>
  <text x="483" y="184" text-anchor="middle" font-family="Consolas, monospace" font-size="8.0" fill="#86efac">"need":128,"cap":64}</text>
  <text x="483" y="198" text-anchor="middle" font-size="8.0" fill="#94a3b8">Deterministic exact fix key</text>
  <line x1="570" y1="168" x2="600" y2="168" stroke="#059669" stroke-width="1.8" marker-end="url(#g-arr-e)"/>

  <rect x="603" y="132" width="140" height="72" rx="7" fill="#d1fae5" stroke="#047857" stroke-width="1.8"/>
  <text x="673" y="158" text-anchor="middle" font-size="9.8" font-weight="800" fill="#064e3b">Native .exe / WGSL</text>
  <text x="673" y="175" text-anchor="middle" font-size="8.2" fill="#065f46">1-2 turns • 40-55% less</text>
  <text x="673" y="190" text-anchor="middle" font-size="8.2" fill="#065f46">token spend</text>
</svg>"""


def svg_local_attention_prefixes() -> str:
    return """<svg viewBox="0 0 760 205" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <rect x="2" y="2" width="756" height="201" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Why Preset Prefixes Help Transformer Attention Stay Accurate</text>

  <!-- Left: Normal language -->
  <rect x="18" y="40" width="352" height="148" rx="8" fill="#fff1f2" stroke="#f43f5e" stroke-width="1.5"/>
  <text x="194" y="60" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9f1239">Standard Language: Type Lives Far Away</text>
  <rect x="32" y="72" width="324" height="28" rx="4" fill="#ffffff" stroke="#fda4af"/>
  <text x="42" y="90" font-family="Consolas, monospace" font-size="8.5" fill="#334155">Line 18:  let pos: Vec&lt;[f64; 3]&gt; = ...;</text>
  <text x="194" y="114" text-anchor="middle" font-size="8.5" fill="#be123c">... 180 lines of math &amp; loops in between ...</text>
  <rect x="32" y="124" width="324" height="30" rx="4" fill="#ffffff" stroke="#fda4af"/>
  <text x="42" y="143" font-family="Consolas, monospace" font-size="8.5" fill="#9f1239">Line 204: dot(pos, norm)  &lt;- f64? vec3? list?</text>
  <text x="194" y="174" text-anchor="middle" font-size="8.3" fill="#9f1239">Attention must scan long distance; easy to drift</text>

  <!-- Right: stackC -->
  <rect x="390" y="40" width="352" height="148" rx="8" fill="#ecfdf5" stroke="#10b981" stroke-width="1.5"/>
  <text x="566" y="60" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">stackC: Type Is Baked Into Every Name</text>
  <rect x="404" y="72" width="324" height="34" rx="4" fill="#0f172a" stroke="#10b981"/>
  <text x="414" y="93" font-family="Consolas, monospace" font-size="8.8" fill="#e2e8f0">dot(<tspan fill="#5eead4" font-weight="700">w_pos</tspan>, <tspan fill="#5eead4" font-weight="700">w_norm</tspan>) + <tspan fill="#fde68a" font-weight="700">i_idx</tspan> * <tspan fill="#7dd3fc" font-weight="700">f_dt</tspan></text>
  <text x="566" y="125" text-anchor="middle" font-size="8.6" font-weight="700" fill="#047857">0 lines of context scanning required:</text>
  <text x="414" y="144" font-family="Consolas, monospace" font-size="8.4" fill="#064e3b">w_* = vec3 (32B)    p_* = vec2 (16B)    v_* = vec4 (32B)</text>
  <text x="414" y="160" font-family="Consolas, monospace" font-size="8.4" fill="#064e3b">i_* = i64  (8B)     f_* = f64  (8B)     l_* = list (cap)</text>
  <text x="566" y="177" text-anchor="middle" font-size="8.3" fill="#065f46">Local token ambiguity drops to nearly zero</text>
</svg>"""


def svg_multistack_vs_heap() -> str:
    return """<svg viewBox="0 0 760 220" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <rect x="2" y="2" width="756" height="216" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Named Multi-Stack Arenas vs. Unbounded OS Heap &amp; Pause-Heavy GC</text>

  <!-- Left: Heap Chaos -->
  <rect x="18" y="42" width="238" height="162" rx="8" fill="#fff1f2" stroke="#e11d48" stroke-width="1.5"/>
  <text x="137" y="61" text-anchor="middle" font-size="10.3" font-weight="700" fill="#9f1239">Typical OS Heap (malloc / GC)</text>
  <rect x="32" y="74" width="60" height="22" rx="3" fill="#fda4af"/><rect x="100" y="74" width="42" height="22" rx="3" fill="#e2e8f0"/><rect x="150" y="74" width="90" height="22" rx="3" fill="#fb7185"/>
  <rect x="32" y="102" width="92" height="22" rx="3" fill="#e2e8f0"/><rect x="132" y="102" width="68" height="22" rx="3" fill="#fda4af"/><rect x="206" y="102" width="34" height="22" rx="3" fill="#e2e8f0"/>
  <text x="137" y="144" text-anchor="middle" font-size="8.4" fill="#881337">Fragmented holes • Invisible leaks</text>
  <text x="137" y="160" text-anchor="middle" font-size="8.4" fill="#881337">Pointer aliasing • Stop-the-world GC</text>
  <text x="137" y="182" text-anchor="middle" font-size="8.5" font-weight="700" fill="#be123c">Compiler cannot prove memory peak</text>

  <!-- Right: 4 Clean Deterministic Stacks -->
  <rect x="274" y="42" width="468" height="162" rx="8" fill="#ffffff" stroke="#4f46e5" stroke-width="1.6"/>
  <text x="508" y="61" text-anchor="middle" font-size="10.4" font-weight="700" fill="#3730a3">stackC v3.0 Multi-Stack Partitioning (Zero Heap)</text>

  <rect x="288" y="74" width="102" height="114" rx="6" fill="#eef2ff" stroke="#6366f1"/>
  <text x="339" y="91" text-anchor="middle" font-size="9" font-weight="700" fill="#3730a3">@stack geom</text>
  <text x="339" y="107" text-anchor="middle" font-size="8" fill="#4338ca">NURBS cages</text>
  <text x="339" y="122" text-anchor="middle" font-size="8" fill="#4338ca">Lives full run</text>
  <rect x="296" y="140" width="86" height="36" rx="4" fill="#c7d2fe"/>
  <text x="339" y="162" text-anchor="middle" font-size="8.2" font-weight="700" fill="#1e1b4b">Static cap proven</text>

  <rect x="400" y="74" width="102" height="114" rx="6" fill="#ecfdf5" stroke="#10b981"/>
  <text x="451" y="91" text-anchor="middle" font-size="9" font-weight="700" fill="#065f46">@stack frame</text>
  <text x="451" y="107" text-anchor="middle" font-size="8" fill="#047857">g_fb pixel target</text>
  <text x="451" y="122" text-anchor="middle" font-size="8" fill="#047857">Reused per frame</text>
  <rect x="408" y="140" width="86" height="36" rx="4" fill="#a7f3d0"/>
  <text x="451" y="162" text-anchor="middle" font-size="8.2" font-weight="700" fill="#064e3b">No GC jitter</text>

  <rect x="512" y="74" width="104" height="114" rx="6" fill="#fef3c7" stroke="#f59e0b"/>
  <text x="564" y="91" text-anchor="middle" font-size="9" font-weight="700" fill="#92400e">@stack scratch</text>
  <text x="564" y="107" text-anchor="middle" font-size="8" fill="#78350f">Temp codecs</text>
  <text x="564" y="122" text-anchor="middle" font-size="8" fill="#78350f">clear @stack -&gt; 0</text>
  <rect x="520" y="140" width="88" height="36" rx="4" fill="#fde68a"/>
  <text x="564" y="162" text-anchor="middle" font-size="8.2" font-weight="700" fill="#78350f">O(1) instant wipe</text>

  <rect x="626" y="74" width="102" height="114" rx="6" fill="#0f172a" stroke="#38bdf8"/>
  <text x="677" y="91" text-anchor="middle" font-size="9" font-weight="700" fill="#38bdf8">@call Stack 2</text>
  <text x="677" y="107" text-anchor="middle" font-size="8" fill="#e2e8f0">Return frames</text>
  <text x="677" y="122" text-anchor="middle" font-size="8" fill="#e2e8f0">Isolated from</text>
  <text x="677" y="135" text-anchor="middle" font-size="8" fill="#e2e8f0">data buffers</text>
  <text x="677" y="168" text-anchor="middle" font-size="8" font-weight="700" fill="#5eead4">@max_depth safe</text>
</svg>"""


def svg_cache_wall() -> str:
    return """<svg viewBox="0 0 760 195" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="g-arr-c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0284c7"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="191" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Crossing the Memory Wall: Why Explicit pin / @cache / pipe() Beats Blind RAM</text>

  <rect x="18" y="44" width="175" height="132" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.6"/>
  <text x="105" y="64" text-anchor="middle" font-size="10.2" font-weight="700" fill="#1d4ed8">Main @mem Arena</text>
  <text x="105" y="84" text-anchor="middle" font-size="8.4" fill="#1e3a8a">MBs of tracks, splines,</text>
  <text x="105" y="99" text-anchor="middle" font-size="8.4" fill="#1e3a8a">framebuffers, matrices</text>
  <rect x="32" y="114" width="147" height="46" rx="5" fill="#dbeafe"/>
  <text x="105" y="134" text-anchor="middle" font-size="8.3" font-weight="700" fill="#1e40af">Latency: ~150-250 cycles</text>
  <text x="105" y="150" text-anchor="middle" font-size="8" fill="#1e3a8a">Slow if scanned unpinned</text>

  <line x1="195" y1="110" x2="255" y2="110" stroke="#0284c7" stroke-width="2.2" marker-end="url(#g-arr-c)"/>
  <text x="225" y="96" text-anchor="middle" font-family="Consolas, monospace" font-size="8.4" font-weight="700" fill="#0369a1">pin /</text>
  <text x="225" y="128" text-anchor="middle" font-family="Consolas, monospace" font-size="8.4" font-weight="700" fill="#0369a1">prefetch</text>

  <rect x="260" y="44" width="230" height="132" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.8"/>
  <text x="375" y="64" text-anchor="middle" font-size="10.2" font-weight="700" fill="#065f46">64B-Aligned @cache Window</text>
  <text x="375" y="84" text-anchor="middle" font-size="8.4" fill="#047857">Explicit L1/SRAM active tile</text>
  <text x="375" y="100" text-anchor="middle" font-family="Consolas, monospace" font-size="8.2" fill="#064e3b">pin l_tile -&gt; @cache[0];</text>
  <rect x="278" y="114" width="194" height="46" rx="5" fill="#d1fae5"/>
  <text x="375" y="134" text-anchor="middle" font-size="8.3" font-weight="700" fill="#065f46">Latency: ~3-4 cycles</text>
  <text x="375" y="150" text-anchor="middle" font-size="8" fill="#047857">Compiler proves fit (E_CACHE_OVF)</text>

  <line x1="492" y1="110" x2="546" y2="110" stroke="#0284c7" stroke-width="2.2" marker-end="url(#g-arr-c)"/>
  <text x="519" y="98" text-anchor="middle" font-family="Consolas, monospace" font-size="8.4" font-weight="700" fill="#0369a1">pipe()</text>

  <rect x="550" y="44" width="192" height="132" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="1.8"/>
  <text x="646" y="64" text-anchor="middle" font-size="10.2" font-weight="700" fill="#38bdf8">CPU FMA / SIMD Pipe</text>
  <text x="646" y="88" text-anchor="middle" font-size="8.4" fill="#e2e8f0">pipe_util = 1.00 proven</text>
  <text x="646" y="106" text-anchor="middle" font-size="8.4" fill="#5eead4">W_PIPE_MISS flags cold</text>
  <text x="646" y="122" text-anchor="middle" font-size="8.4" fill="#5eead4">unpinned reads statically</text>
  <text x="646" y="154" text-anchor="middle" font-size="8.6" font-weight="700" fill="#fde68a">flush -&gt; evict -&gt; next tile</text>
</svg>"""


def svg_zero_lock_dag() -> str:
    return """<svg viewBox="0 0 760 205" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="g-arr-d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4f46e5"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="201" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Compile-Time Disjoint Access Graph: True Multi-Core With Zero Locks</text>

  <rect x="18" y="42" width="210" height="145" rx="8" fill="#eef2ff" stroke="#6366f1" stroke-width="1.6"/>
  <text x="123" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#3730a3">1. Contract-Typed fn</text>
  <text x="30" y="82" font-family="Consolas, monospace" font-size="8.2" fill="#1e1b4b">functio work(</text>
  <text x="40" y="98" font-family="Consolas, monospace" font-size="8.2" fill="#047857">in     l_src,     // read</text>
  <text x="40" y="114" font-family="Consolas, monospace" font-size="8.2" fill="#0284c7">out    l_dst,     // unique</text>
  <text x="40" y="130" font-family="Consolas, monospace" font-size="8.2" fill="#b45309">reduce(+) f_tot   // thread-local</text>
  <text x="30" y="146" font-family="Consolas, monospace" font-size="8.2" fill="#1e1b4b">)</text>
  <text x="123" y="172" text-anchor="middle" font-size="8.2" fill="#4338ca">No Mutex / no Arc / no Atomics</text>

  <line x1="230" y1="114" x2="264" y2="114" stroke="#4f46e5" stroke-width="2" marker-end="url(#g-arr-d)"/>

  <rect x="268" y="42" width="240" height="145" rx="8" fill="#0f172a" stroke="#6366f1" stroke-width="1.6"/>
  <text x="388" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#a5b4fc">2. Compiler Disjoint Check</text>
  <rect x="282" y="74" width="212" height="44" rx="5" fill="#064e3b" stroke="#10b981"/>
  <text x="388" y="92" text-anchor="middle" font-size="8.4" font-weight="700" fill="#a7f3d0">out l_o1 != out l_o2  =&gt; OK</text>
  <text x="388" y="108" text-anchor="middle" font-size="8.1" fill="#d1fae5">std::thread::scope spawns lanes</text>
  <rect x="282" y="128" width="212" height="44" rx="5" fill="#4c0519" stroke="#f43f5e"/>
  <text x="388" y="146" text-anchor="middle" font-size="8.4" font-weight="700" fill="#fda4af">out l_s == out l_s  =&gt; REJECT</text>
  <text x="388" y="162" text-anchor="middle" font-size="8.1" fill="#fecdd3">Compile err: E_RACE_CONFLICT</text>

  <line x1="510" y1="114" x2="544" y2="114" stroke="#4f46e5" stroke-width="2" marker-end="url(#g-arr-d)"/>

  <rect x="548" y="42" width="194" height="145" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="645" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#065f46">3. Runtime Speedup</text>
  <text x="645" y="88" text-anchor="middle" font-size="8.6" fill="#064e3b">• Zero lock contention</text>
  <text x="645" y="106" text-anchor="middle" font-size="8.6" fill="#064e3b">• Deterministic join order</text>
  <text x="645" y="124" text-anchor="middle" font-size="8.6" fill="#064e3b">• Bit-exact reduction sum</text>
  <text x="645" y="164" text-anchor="middle" font-size="9" font-weight="800" fill="#047857">locks: 0 in every report</text>
</svg>"""


def svg_rc_tree_shaking() -> str:
    return """<svg viewBox="0 0 760 205" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="g-arr-t" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0284c7"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="201" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Modular Scale: Multi-.rc Merging, build-lib &amp; I-Cache Tree-Shaking</text>

  <rect x="18" y="42" width="212" height="144" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.6"/>
  <text x="124" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#1d4ed8">nurbs_kit.sclib (6 fns)</text>
  <rect x="30" y="74" width="188" height="22" rx="4" fill="#bbf7d0" stroke="#059669"/>
  <text x="124" y="89" text-anchor="middle" font-family="Consolas, monospace" font-size="8.2" fill="#064e3b">nurbs_surf_pos     (+ KEEP)</text>
  <rect x="30" y="102" width="188" height="22" rx="4" fill="#bbf7d0" stroke="#059669"/>
  <text x="124" y="117" text-anchor="middle" font-family="Consolas, monospace" font-size="8.2" fill="#064e3b">pack_scene_patch   (+ KEEP)</text>
  <rect x="30" y="132" width="188" height="40" rx="4" fill="#fee2e2" stroke="#f87171"/>
  <text x="124" y="148" text-anchor="middle" font-size="8.2" fill="#991b1b">4 unused functions pruned:</text>
  <text x="124" y="163" text-anchor="middle" font-size="8" fill="#b91c1c">tspline_wing, normal, arc, gpu</text>

  <line x1="232" y1="114" x2="270" y2="114" stroke="#0284c7" stroke-width="2" marker-end="url(#g-arr-t)"/>

  <rect x="274" y="42" width="236" height="144" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="392" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#38bdf8">Bottom @components Manifest</text>
  <text x="288" y="84" font-family="Consolas, monospace" font-size="8.2" fill="#e2e8f0">include "nurbs_kit.sclib" as kit;</text>
  <text x="288" y="102" font-family="Consolas, monospace" font-size="8.2" fill="#94a3b8">// AI writes logic left-to-right...</text>
  <text x="288" y="120" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">@components {</text>
  <text x="288" y="136" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">  kit: +[nurbs_surf_pos,</text>
  <text x="288" y="152" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">         pack_scene_patch];</text>
  <text x="288" y="168" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">}</text>

  <line x1="512" y1="114" x2="550" y2="114" stroke="#0284c7" stroke-width="2" marker-end="url(#g-arr-t)"/>

  <rect x="554" y="42" width="188" height="144" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="648" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#065f46">Measured Pruning</text>
  <text x="648" y="92" text-anchor="middle" font-family="Consolas, monospace" font-size="8.8" font-weight="700" fill="#047857">pruned_fns: 4</text>
  <text x="648" y="114" text-anchor="middle" font-family="Consolas, monospace" font-size="8.8" font-weight="700" fill="#047857">icache_b: 608 B</text>
  <text x="648" y="136" text-anchor="middle" font-family="Consolas, monospace" font-size="8.8" font-weight="700" fill="#047857">saved_icache_b: 1504</text>
  <text x="648" y="166" text-anchor="middle" font-size="8.2" fill="#065f46">No backtracking at top</text>
</svg>"""


def svg_compact_to_silicon() -> str:
    return """<svg viewBox="0 0 760 205" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="g-arr-s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="201" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Short AI Tokens In -&gt; Peak Silicon Instructions Out (Optimizer Lowering)</text>

  <rect x="18" y="42" width="212" height="144" rx="8" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.6"/>
  <text x="124" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#5b21b6">Compact Math Source</text>
  <text x="28" y="84" font-family="Consolas, monospace" font-size="8.2" fill="#4c1d95">f_d = 1.0 / sqrt(f_r2);</text>
  <text x="28" y="102" font-family="Consolas, monospace" font-size="8.2" fill="#4c1d95">f_s = (f_a + f_b) / 7.0;</text>
  <text x="28" y="120" font-family="Consolas, monospace" font-size="8.2" fill="#4c1d95">f_q = pow(f_x, 2.0);</text>
  <text x="28" y="138" font-family="Consolas, monospace" font-size="8.2" fill="#4c1d95">w_p = w_dir * f_t + w_ro;</text>
  <text x="28" y="156" font-family="Consolas, monospace" font-size="8.2" fill="#4c1d95">f_m = b_ok ? f_hi : f_lo;</text>

  <line x1="232" y1="114" x2="266" y2="114" stroke="#7c3aed" stroke-width="2" marker-end="url(#g-arr-s)"/>

  <rect x="270" y="42" width="234" height="144" rx="8" fill="#0f172a" stroke="#a78bfa" stroke-width="1.6"/>
  <text x="387" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#c4b5fd">Optimizer Algebra Engine</text>
  <text x="282" y="84" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">1.0/sqrt  =&gt; rsqrt(f_r2)</text>
  <text x="282" y="102" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">/ 7.0     =&gt; * 0.142857142857</text>
  <text x="282" y="120" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">pow(x, 2) =&gt; f_x * f_x</text>
  <text x="282" y="138" font-family="Consolas, monospace" font-size="8.2" fill="#fde68a">w * t + r =&gt; fma(w, vec3(t), r)</text>
  <text x="282" y="156" font-family="Consolas, monospace" font-size="8.2" fill="#7dd3fc">cond?a:b  =&gt; select (0-branch)</text>

  <line x1="506" y1="114" x2="540" y2="114" stroke="#7c3aed" stroke-width="2" marker-end="url(#g-arr-s)"/>

  <rect x="544" y="42" width="198" height="144" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="643" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#065f46">Native / GPU Machine</text>
  <text x="643" y="88" text-anchor="middle" font-size="8.5" fill="#064e3b">• Hardware FMA3 mul_add</text>
  <text x="643" y="106" text-anchor="middle" font-size="8.5" fill="#064e3b">• Zero slow FP divides</text>
  <text x="643" y="124" text-anchor="middle" font-size="8.5" fill="#064e3b">• AVX2/target-cpu=native</text>
  <text x="643" y="142" text-anchor="middle" font-size="8.5" fill="#064e3b">• WebGPU @compute WGSL</text>
  <text x="643" y="168" text-anchor="middle" font-size="8.3" font-weight="700" fill="#047857">55 fold, 18 FMA, 45 str on NURBS</text>
</svg>"""


def svg_procedural_compression() -> str:
    return """<svg viewBox="0 0 760 205" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="g-arr-p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="201" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Why AI Thrives With Math + Splines Instead of Raw Megabyte Assets</text>

  <rect x="18" y="42" width="225" height="144" rx="8" fill="#fff1f2" stroke="#f43f5e" stroke-width="1.5"/>
  <text x="130" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#9f1239">Raw Polygon &amp; Texture Data</text>
  <text x="130" y="88" text-anchor="middle" font-size="8.6" fill="#881337">250k triangles + 512 KB PNGs</text>
  <text x="130" y="108" text-anchor="middle" font-size="8.6" fill="#881337">Blows past L1 cache (32-64 KB)</text>
  <text x="130" y="128" text-anchor="middle" font-size="8.6" fill="#881337">Forces heap/disk asset blobs</text>
  <text x="130" y="160" text-anchor="middle" font-size="8.5" font-weight="700" fill="#be123c">1,000,000+ bytes per track</text>

  <line x1="245" y1="114" x2="278" y2="114" stroke="#0d9488" stroke-width="2" marker-end="url(#g-arr-p)"/>

  <rect x="282" y="42" width="222" height="144" rx="8" fill="#0f172a" stroke="#14b8a6" stroke-width="1.6"/>
  <text x="393" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#5eead4">stackC Parametric Compression</text>
  <text x="294" y="84" font-family="Consolas, monospace" font-size="8.1" fill="#e2e8f0">16 NURBS / T-spline CPs</text>
  <text x="294" y="102" font-family="Consolas, monospace" font-size="8.1" fill="#99f6e4">+ pack_q10 (30b xyz)</text>
  <text x="294" y="120" font-family="Consolas, monospace" font-size="8.1" fill="#99f6e4">+ oct_encode + pack_q16 (32b)</text>
  <text x="294" y="138" font-family="Consolas, monospace" font-size="8.1" fill="#99f6e4">+ fbm2/3 + cosine palettes</text>
  <text x="393" y="166" text-anchor="middle" font-size="8.4" font-weight="700" fill="#fde68a">Fits inside 64B @cache tiles!</text>

  <line x1="506" y1="114" x2="540" y2="114" stroke="#0d9488" stroke-width="2" marker-end="url(#g-arr-p)"/>

  <rect x="544" y="42" width="198" height="144" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="643" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#065f46">Measured Output</text>
  <text x="643" y="88" text-anchor="middle" font-size="8.6" fill="#064e3b">Hoverkart 6 tracks 1280x720:</text>
  <text x="643" y="105" text-anchor="middle" font-size="9" font-weight="700" fill="#047857">1007x-1024x compression</text>
  <text x="643" y="123" text-anchor="middle" font-size="9" font-weight="700" fill="#047857">10-13 ms/frame (60 FPS)</text>
  <text x="643" y="144" text-anchor="middle" font-size="8.3" fill="#064e3b">NURBS arc_err = 0.0</text>
  <text x="643" y="162" text-anchor="middle" font-size="8.3" fill="#064e3b">Oct normal err = 2.34e-5</text>
</svg>"""


def svg_jsonl_repair_loop() -> str:
    return """<svg viewBox="0 0 760 195" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="g-arr-j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4f46e5"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="191" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Closed-Loop Autonomous Repair: Machine JSONL Replacing Compiler Essays</text>

  <rect x="18" y="42" width="160" height="132" rx="8" fill="#eef2ff" stroke="#4f46e5" stroke-width="1.6"/>
  <text x="98" y="63" text-anchor="middle" font-size="10" font-weight="700" fill="#3730a3">1. AI Agent Draft</text>
  <text x="98" y="88" text-anchor="middle" font-size="8.4" fill="#1e293b">Writes compact .sc/.rc</text>
  <text x="98" y="106" text-anchor="middle" font-size="8.4" fill="#1e293b">with explicit @stack</text>
  <text x="98" y="124" text-anchor="middle" font-size="8.4" fill="#1e293b">and functio contracts</text>
  <text x="98" y="152" text-anchor="middle" font-family="Consolas, monospace" font-size="8" fill="#4f46e5">stackc check --diag=jsonl</text>

  <line x1="180" y1="108" x2="212" y2="108" stroke="#4f46e5" stroke-width="2" marker-end="url(#g-arr-j)"/>

  <rect x="216" y="42" width="322" height="132" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="377" y="63" text-anchor="middle" font-size="10" font-weight="700" fill="#38bdf8">2. Exact JSONL Telemetry (~35 Tokens)</text>
  <text x="228" y="86" font-family="Consolas, monospace" font-size="7.9" fill="#fca5a5">{"lvl":"err","code":"E_CACHE_OVF","ln":1,</text>
  <text x="228" y="101" font-family="Consolas, monospace" font-size="7.9" fill="#fca5a5"> "need":4160,"cap":1024,"fix":"tile:3136B"}</text>
  <text x="228" y="123" font-family="Consolas, monospace" font-size="7.9" fill="#86efac">{"ok":true,"files":3,"stacks":3,"locks":0,</text>
  <text x="228" y="138" font-family="Consolas, monospace" font-size="7.9" fill="#86efac"> "opt_folded":55,"opt_fma":18,"opt_str":45}</text>
  <text x="377" y="160" text-anchor="middle" font-size="8.1" fill="#94a3b8">Exact line, symbol, byte delta &amp; machine fix key</text>

  <line x1="540" y1="108" x2="572" y2="108" stroke="#4f46e5" stroke-width="2" marker-end="url(#g-arr-j)"/>

  <rect x="576" y="42" width="166" height="132" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="659" y="63" text-anchor="middle" font-size="10" font-weight="700" fill="#065f46">3. Surgical Patch</text>
  <text x="659" y="90" text-anchor="middle" font-size="8.5" fill="#064e3b">Zero guessing:</text>
  <text x="659" y="110" text-anchor="middle" font-size="8.4" fill="#047857">Adjust tile by exact</text>
  <text x="659" y="126" text-anchor="middle" font-size="8.4" fill="#047857">deficit (3136 B) or</text>
  <text x="659" y="142" text-anchor="middle" font-size="8.4" fill="#047857">apply fix token</text>
  <text x="659" y="162" text-anchor="middle" font-size="8.2" font-weight="700" fill="#059669">~20x fewer error tokens</text>
</svg>"""


def svg_bootstrap_fixed_point() -> str:
    return r"""<svg viewBox="0 0 760 190" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="g-arr-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="186" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Trusting the Self-Hosted Toolchain: 3-Stage SHA-256 Bit-Identical Fixed Point</text>

  <rect x="16" y="44" width="154" height="122" rx="7" fill="#eef2ff" stroke="#6366f1" stroke-width="1.5"/>
  <text x="93" y="64" text-anchor="middle" font-size="9.6" font-weight="700" fill="#3730a3">Stage 0 (Rust)</text>
  <text x="93" y="84" text-anchor="middle" font-size="8.2" fill="#334155">cargo build --release</text>
  <text x="93" y="102" text-anchor="middle" font-size="8.2" fill="#334155">22/22 tests pass</text>
  <text x="93" y="122" text-anchor="middle" font-size="8" fill="#4338ca">Compiles stackc_self.sc</text>
  <text x="93" y="148" text-anchor="middle" font-size="8.2" font-weight="700" fill="#3730a3">-&gt; stackc_stage1.exe</text>

  <line x1="172" y1="105" x2="198" y2="105" stroke="#059669" stroke-width="1.8" marker-end="url(#g-arr-b)"/>

  <rect x="202" y="44" width="158" height="122" rx="7" fill="#ecfdf5" stroke="#10b981" stroke-width="1.5"/>
  <text x="281" y="64" text-anchor="middle" font-size="9.6" font-weight="700" fill="#065f46">Stage 1 -&gt; Stage 2</text>
  <text x="281" y="84" text-anchor="middle" font-size="8.2" fill="#064e3b">Stage 1 compiles</text>
  <text x="281" y="100" text-anchor="middle" font-size="8.2" fill="#064e3b">stackc_self.sc itself</text>
  <text x="281" y="122" text-anchor="middle" font-size="8" fill="#047857">Emits Stage 2 Rust IR</text>
  <text x="281" y="148" text-anchor="middle" font-size="8.2" font-weight="700" fill="#065f46">-&gt; .\stackc.exe</text>

  <line x1="362" y1="105" x2="388" y2="105" stroke="#059669" stroke-width="1.8" marker-end="url(#g-arr-b)"/>

  <rect x="392" y="44" width="174" height="122" rx="7" fill="#0f172a" stroke="#10b981" stroke-width="1.8"/>
  <text x="479" y="64" text-anchor="middle" font-size="9.6" font-weight="700" fill="#5eead4">Stage 2 == Stage 3</text>
  <text x="479" y="86" text-anchor="middle" font-size="8.2" fill="#e2e8f0">Stage 2 re-emits itself:</text>
  <text x="479" y="106" text-anchor="middle" font-family="Consolas, monospace" font-size="8.2" fill="#86efac">SHA256(S2) == SHA256(S3)</text>
  <text x="479" y="124" text-anchor="middle" font-family="Consolas, monospace" font-size="7.6" fill="#7dd3fc">CA4E8B5DD3A7DE62...CCE7</text>
  <text x="479" y="148" text-anchor="middle" font-size="8.2" font-weight="700" fill="#a7f3d0">Bit-Identical Fixed Point</text>

  <line x1="568" y1="105" x2="594" y2="105" stroke="#059669" stroke-width="1.8" marker-end="url(#g-arr-b)"/>

  <rect x="598" y="44" width="146" height="122" rx="7" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.6"/>
  <text x="671" y="64" text-anchor="middle" font-size="9.6" font-weight="700" fill="#92400e">Self-Hosted IDE</text>
  <text x="671" y="86" text-anchor="middle" font-size="8.2" fill="#78350f">stackc builds</text>
  <text x="671" y="102" text-anchor="middle" font-size="8.2" fill="#78350f">stackide_self.sc</text>
  <text x="671" y="124" text-anchor="middle" font-size="8.2" fill="#b45309">-&gt; .\stackide.exe</text>
  <text x="671" y="148" text-anchor="middle" font-size="8.2" font-weight="700" fill="#92400e">IDE SMOKE TEST OK</text>
</svg>"""
