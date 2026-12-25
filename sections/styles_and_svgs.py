"""Shared CSS, syntax highlighting, layout helpers, and inline SVG diagrams for stackC Manual."""
from __future__ import annotations

import html
import re

CSS = r"""
@page {
  size: letter;
  margin: 0.72in 0.68in 0.75in 0.68in;
  @top-left {
    content: "stackC Language Specification & AI Programming Manual";
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 8.5pt;
    color: #64748b;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @top-right {
    content: "v3.0 • Self-Hosted AI-Optimal Systems & 3D Graphics Language";
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 8.5pt;
    color: #64748b;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @bottom-left {
    content: "Multi-Stack (@mem/@cache/@call/@stack) • .rc Linking • NURBS/T-Spline • Self-Hosted";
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
  margin: 0.55in 0.65in 0.55in 0.65in;
  @top-left { content: none; border: none; }
  @top-right { content: none; border: none; }
  @bottom-left { content: none; }
  @bottom-right { content: none; }
}

* {
  box-sizing: border-box;
}

body {
  font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 10pt;
  line-height: 1.52;
  color: #1e293b;
  margin: 0;
  padding: 0;
  background: #ffffff;
}

/* Cover Page */
.cover-page {
  min-height: 9.7in;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 0.25in 0.1in;
  break-after: page;
}

.cover-header-band {
  background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f4c5c 100%);
  color: #f8fafc;
  border-radius: 12px;
  padding: 34px 36px 32px 36px;
  border-left: 8px solid #0ea5e9;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
}

.cover-kicker {
  font-size: 9pt;
  font-weight: 700;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: #38bdf8;
  margin-bottom: 10px;
}

.cover-title {
  font-size: 34pt;
  font-weight: 800;
  line-height: 1.08;
  margin: 0 0 12px 0;
  letter-spacing: -0.6px;
  color: #ffffff;
}

.cover-title span.accent {
  color: #38bdf8;
}

.cover-subtitle {
  font-size: 13pt;
  font-weight: 400;
  line-height: 1.45;
  color: #cbd5e1;
  margin: 0 0 18px 0;
  max-width: 92%;
}

.cover-meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 14px;
}

.cover-pill {
  background: rgba(56, 189, 248, 0.15);
  border: 1px solid rgba(56, 189, 248, 0.4);
  color: #e0f2fe;
  font-size: 8.5pt;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
}

.pillar-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 11px;
  margin: 20px 0;
}

.pillar-card {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-top: 3px solid #0284c7;
  border-radius: 8px;
  padding: 11px 13px;
}

.pillar-card.teal { border-top-color: #0d9488; }
.pillar-card.indigo { border-top-color: #4f46e5; }
.pillar-card.amber { border-top-color: #d97706; }

.pillar-title {
  font-size: 9.5pt;
  font-weight: 700;
  color: #0f172a;
  margin: 0 0 4px 0;
}

.pillar-desc {
  font-size: 8.7pt;
  color: #475569;
  margin: 0;
  line-height: 1.4;
}

.cover-footer {
  border-top: 1.5px solid #cbd5e1;
  padding-top: 14px;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  font-size: 8.5pt;
  color: #475569;
}

.cover-footer strong {
  color: #0f172a;
}

/* TOC */
.toc-page {
  break-after: page;
}

.toc-title {
  font-size: 20pt;
  font-weight: 800;
  color: #0f172a;
  border-bottom: 2.5px solid #0284c7;
  padding-bottom: 6px;
  margin: 0 0 16px 0;
}

.toc-list {
  list-style: none;
  padding: 0;
  margin: 0;
}

.toc-item {
  border-bottom: 1px dashed #cbd5e1;
  padding: 7px 0;
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
}

.toc-ch {
  font-weight: 700;
  color: #0369a1;
  min-width: 82px;
  font-size: 9.5pt;
}

.toc-name {
  font-weight: 600;
  color: #0f172a;
  flex: 1;
  font-size: 9.8pt;
}

.toc-sub {
  font-size: 8.5pt;
  color: #64748b;
  display: block;
  font-weight: 400;
  margin-top: 2px;
}

/* Chapter & Headings */
.chapter {
  break-before: page;
}

.chapter-banner {
  background: #f1f5f9;
  border-left: 6px solid #0284c7;
  border-radius: 0 8px 8px 0;
  padding: 12px 16px;
  margin: 0 0 16px 0;
}

.chapter-num {
  font-size: 8.5pt;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 1.4px;
  color: #0284c7;
  margin: 0 0 2px 0;
}

h1.chapter-title {
  font-size: 18.5pt;
  font-weight: 800;
  color: #0f172a;
  margin: 0;
  line-height: 1.2;
}

h2 {
  font-size: 12.8pt;
  font-weight: 700;
  color: #0f172a;
  margin: 18px 0 7px 0;
  padding-bottom: 3px;
  border-bottom: 1px solid #e2e8f0;
  break-after: avoid;
}

h3 {
  font-size: 10.8pt;
  font-weight: 700;
  color: #0369a1;
  margin: 13px 0 5px 0;
  break-after: avoid;
}

p {
  margin: 0 0 8px 0;
}

ul, ol {
  margin: 4px 0 10px 0;
  padding-left: 20px;
}

li {
  margin-bottom: 4px;
}

code {
  font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
  font-size: 8.8pt;
  background: #f1f5f9;
  color: #0f172a;
  padding: 1px 4px;
  border-radius: 3px;
  border: 0.5px solid #e2e8f0;
}

/* Code Blocks */
.code-card {
  margin: 10px 0 13px 0;
  border: 1px solid #cbd5e1;
  border-radius: 7px;
  overflow: hidden;
  background: #0f172a;
  break-inside: avoid;
}

.code-header {
  background: #1e293b;
  color: #cbd5e1;
  padding: 5px 11px;
  font-size: 8.2pt;
  font-weight: 600;
  display: flex;
  justify-content: space-between;
  align-items: center;
  border-bottom: 1px solid #334155;
}

.code-lang {
  background: #0284c7;
  color: #ffffff;
  font-size: 7.2pt;
  font-weight: 700;
  text-transform: uppercase;
  padding: 1px 6px;
  border-radius: 4px;
  letter-spacing: 0.6px;
}

pre.code-pre {
  margin: 0;
  padding: 10px 12px;
  font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
  font-size: 8.2pt;
  line-height: 1.42;
  color: #e2e8f0;
  white-space: pre-wrap;
  word-break: break-word;
  overflow-wrap: anywhere;
}

pre.code-pre code {
  background: transparent;
  color: inherit;
  padding: 0;
  border: none;
  font-size: inherit;
}

/* Syntax Tokens */
.tok-kw { color: #38bdf8; font-weight: 600; }
.tok-par { color: #c084fc; font-weight: 700; }
.tok-sig { color: #fbbf24; font-weight: 600; }
.tok-ty { color: #34d399; }
.tok-tmp { color: #fb7185; font-style: italic; }
.tok-num { color: #f472b6; }
.tok-str { color: #a7f3d0; }
.tok-com { color: #94a3b8; font-style: italic; }
.tok-op { color: #7dd3fc; }
.tok-jkey { color: #38bdf8; }
.tok-jstr { color: #a7f3d0; }
.tok-jnum { color: #f472b6; }
.tok-jbool { color: #fbbf24; font-weight: 600; }

/* Callout Boxes */
.callout {
  margin: 10px 0 12px 0;
  padding: 9px 12px;
  border-radius: 6px;
  border-left: 4px solid #0284c7;
  background: #f0f9ff;
  break-inside: avoid;
}

.callout.tip { border-left-color: #0d9488; background: #f0fdfa; }
.callout.important { border-left-color: #4f46e5; background: #eef2ff; }
.callout.warning { border-left-color: #d97706; background: #fffbeb; }
.callout.rule { border-left-color: #be123c; background: #fff1f2; }

.callout-title {
  font-size: 8.8pt;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.6px;
  margin: 0 0 4px 0;
  color: #0369a1;
}

.callout.tip .callout-title { color: #0f766e; }
.callout.important .callout-title { color: #4338ca; }
.callout.warning .callout-title { color: #b45309; }
.callout.rule .callout-title { color: #be123c; }

.callout-body {
  font-size: 9.2pt;
  color: #1e293b;
  margin: 0;
}

/* Tables */
table.spec-table {
  width: 100%;
  border-collapse: collapse;
  margin: 10px 0 14px 0;
  font-size: 8.6pt;
  break-inside: avoid;
}

table.spec-table.allow-break {
  break-inside: auto;
}

table.spec-table thead {
  display: table-header-group;
}

table.spec-table tr {
  break-inside: avoid;
}

table.spec-table th {
  background: #0f172a;
  color: #f8fafc;
  text-align: left;
  padding: 6px 8px;
  font-weight: 700;
  border: 1px solid #1e293b;
}

table.spec-table td {
  padding: 5.5px 8px;
  border: 1px solid #cbd5e1;
  vertical-align: top;
}

table.spec-table tbody tr:nth-child(even) {
  background: #f8fafc;
}

/* SVG Figures */
.diagram-figure {
  margin: 12px 0 14px 0;
  padding: 10px;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  background: #ffffff;
  text-align: center;
  break-inside: avoid;
}

.diagram-figure svg {
  width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
}

.diagram-caption {
  margin-top: 7px;
  font-size: 8.5pt;
  color: #475569;
  text-align: left;
  border-top: 1px solid #e2e8f0;
  padding-top: 5px;
}

.diagram-caption strong {
  color: #0f172a;
}

.two-col {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  align-items: start;
}

.compact-kpi-row {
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
  font-size: 14pt;
  font-weight: 800;
  color: #0284c7;
  line-height: 1.15;
}

.kpi-lbl {
  font-size: 7.8pt;
  color: #475569;
  margin-top: 2px;
}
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

_JSON_TOKEN_RE = re.compile(
    r"(?P<jkey>\"(?:\\.|[^\"\\])*\"\s*(?=:))"
    r"|(?P<jstr>\"(?:\\.|[^\"\\])*\")"
    r"|(?P<jbool>\b(?:true|false|null)\b)"
    r"|(?P<jnum>-?\b[0-9]+(?:\.[0-9]+)?\b)"
)


def _highlight_with_regex(code: str, pattern: re.Pattern[str], class_map: dict[str, str]) -> str:
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(code):
        if m.start() > pos:
            out.append(html.escape(code[pos:m.start()], quote=False))
        kind = m.lastgroup or ""
        cls = class_map.get(kind, "")
        text = html.escape(m.group(0), quote=False)
        if cls:
            out.append(f'<span class="{cls}">{text}</span>')
        else:
            out.append(text)
        pos = m.end()
    if pos < len(code):
        out.append(html.escape(code[pos:], quote=False))
    return "".join(out)


def highlight_stackc(code: str) -> str:
    return _highlight_with_regex(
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


def highlight_json(code: str) -> str:
    return _highlight_with_regex(
        code,
        _JSON_TOKEN_RE,
        {
            "jkey": "tok-jkey",
            "jstr": "tok-jstr",
            "jbool": "tok-jbool",
            "jnum": "tok-jnum",
        },
    )


def code_block(code: str, title: str = "", lang: str = "stackc") -> str:
    clean = code.strip("\n")
    if lang == "stackc":
        body = highlight_stackc(clean)
    elif lang in ("json", "jsonl"):
        body = highlight_json(clean)
    else:
        body = html.escape(clean, quote=False)

    header = ""
    if title or lang:
        t_html = html.escape(title or "Example")
        l_html = html.escape(lang)
        header = (
            f'<div class="code-header">'
            f'<span>{t_html}</span>'
            f'<span class="code-lang">{l_html}</span>'
            f'</div>'
        )
    return f'<div class="code-card">{header}<pre class="code-pre"><code>{body}</code></pre></div>'


def callout(kind: str, title: str, body_html: str) -> str:
    cls = f"callout {html.escape(kind)}"
    return (
        f'<div class="{cls}">'
        f'<div class="callout-title">{html.escape(title)}</div>'
        f'<div class="callout-body">{body_html}</div>'
        f'</div>'
    )


def diagram_box(svg_html: str, fig_num: str, caption: str) -> str:
    return (
        f'<figure class="diagram-figure">'
        f'{svg_html}'
        f'<figcaption class="diagram-caption">'
        f'<strong>{html.escape(fig_num)}:</strong> {caption}'
        f'</figcaption>'
        f'</figure>'
    )


def table(headers: list[str], rows: list[list[str]], allow_break: bool = False) -> str:
    cls = "spec-table allow-break" if allow_break else "spec-table"
    ths = "".join(f"<th>{h}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{c}</td>" for c in r)
        trs.append(f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def _svg_defs() -> str:
    return """
  <defs>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0284c7"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>
    </marker>
    <marker id="arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
    </marker>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
  </defs>"""


def svg_dual_stack_cache() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 330" font-family="Segoe UI, Arial, sans-serif">
  {_svg_defs()}
  <rect x="0" y="0" width="760" height="330" rx="8" fill="#f8fafc"/>
  <text x="380" y="24" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">stackC Dual-Stack Memory Model &amp; Lower Cache Window Integration</text>

  <!-- Left: Primary Data Stack (@mem + @cache) -->
  <rect x="22" y="42" width="335" height="270" rx="8" fill="#ffffff" stroke="#0284c7" stroke-width="2"/>
  <text x="189" y="63" text-anchor="middle" font-size="12" font-weight="700" fill="#0369a1">Stack 1: Primary Data Stack (@mem)</text>

  <!-- Upper @mem -->
  <rect x="38" y="76" width="303" height="84" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
  <text x="189" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">Upper @mem: Bulk Buffers &amp; Region Frames</text>
  <text x="189" y="114" text-anchor="middle" font-size="10" fill="#334155">Streaming arrays, structs, region &#123; i_tmp* &#125; scratch</text>
  <text x="189" y="130" text-anchor="middle" font-size="9.5" fill="#475569">SP resets deterministically on block/region exit</text>
  <text x="189" y="148" text-anchor="middle" font-size="9.5" font-weight="600" fill="#0369a1">Static Watermark Checked at Compile Time</text>

  <!-- Pin / Pipe / Evict arrow -->
  <line x1="125" y1="162" x2="125" y2="192" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-blue)"/>
  <text x="132" y="181" font-size="9.5" font-weight="600" fill="#0369a1">pin / prefetch</text>
  <line x1="255" y1="192" x2="255" y2="162" stroke="#d97706" stroke-width="2" marker-end="url(#arr-amber)"/>
  <text x="262" y="181" font-size="9.5" font-weight="600" fill="#b45309">flush / evict</text>

  <!-- Lower @cache Window -->
  <rect x="38" y="196" width="303" height="102" rx="6" fill="#ecfdf5" stroke="#0d9488" stroke-width="2"/>
  <text x="189" y="216" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f766e">Lower Section: @cache Window (64B-Aligned)</text>
  <text x="189" y="234" text-anchor="middle" font-size="10" fill="#134e4a">Code explicitly logs hot slices &amp; tiles into @cache</text>
  <rect x="52" y="246" width="84" height="38" rx="4" fill="#ccfbf1" stroke="#14b8a6"/>
  <text x="94" y="263" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f766e">Tile A (64B)</text>
  <text x="94" y="277" text-anchor="middle" font-size="8.5" fill="#115e59">pin @cache</text>
  <rect x="147" y="246" width="84" height="38" rx="4" fill="#ccfbf1" stroke="#14b8a6"/>
  <text x="189" y="263" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f766e">Tile B (64B)</text>
  <text x="189" y="277" text-anchor="middle" font-size="8.5" fill="#115e59">@pipe stream</text>
  <rect x="242" y="246" width="84" height="38" rx="4" fill="#ccfbf1" stroke="#14b8a6"/>
  <text x="284" y="263" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f766e">Accum C</text>
  <text x="284" y="277" text-anchor="middle" font-size="8.5" fill="#115e59">flush on exit</text>

  <!-- Pipe arrow from @cache to CPU Pipe -->
  <line x1="344" y1="248" x2="412" y2="248" stroke="#0d9488" stroke-width="2.5" marker-end="url(#arr-teal)"/>
  <text x="378" y="238" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f766e">@pipe</text>
  <text x="378" y="263" text-anchor="middle" font-size="8.5" fill="#475569">0-stall</text>

  <!-- Right Top: Stack 2 (@call) -->
  <rect x="418" y="42" width="320" height="128" rx="8" fill="#ffffff" stroke="#7c3aed" stroke-width="2"/>
  <text x="578" y="63" text-anchor="middle" font-size="12" font-weight="700" fill="#5b21b6">Stack 2: Function Call Stack (@call)</text>
  <text x="578" y="81" text-anchor="middle" font-size="10" fill="#334155">Isolated from bulk @mem data; bounded relative to</text>
  <text x="578" y="96" text-anchor="middle" font-size="10" fill="#334155">available memory &amp; pruned @components I-Cache</text>
  <rect x="436" y="108" width="284" height="48" rx="5" fill="#f5f3ff" stroke="#a78bfa"/>
  <text x="578" y="127" text-anchor="middle" font-size="10" font-weight="700" fill="#5b21b6">main -&gt; kernel_tile -&gt; simd_fma (@max_depth)</text>
  <text x="578" y="143" text-anchor="middle" font-size="9" fill="#6d28d9">Return addr + saved regs + @call watermark proof</text>

  <!-- Right Bottom: Hardware Compute Pipe -->
  <rect x="418" y="186" width="320" height="126" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="2"/>
  <text x="578" y="208" text-anchor="middle" font-size="12" font-weight="700" fill="#38bdf8">Hardware Processor Compute Pipe</text>
  <rect x="436" y="220" width="84" height="74" rx="5" fill="#1e293b" stroke="#0d9488"/>
  <text x="478" y="246" text-anchor="middle" font-size="10.5" font-weight="700" fill="#5eead4">L1D Cache</text>
  <text x="478" y="264" text-anchor="middle" font-size="9" fill="#cbd5e1">32-64 KiB</text>
  <text x="478" y="279" text-anchor="middle" font-size="8.5" fill="#94a3b8">Lines pinned</text>

  <line x1="522" y1="257" x2="540" y2="257" stroke="#38bdf8" stroke-width="2" marker-end="url(#arr-blue)"/>

  <rect x="544" y="220" width="84" height="74" rx="5" fill="#1e293b" stroke="#38bdf8"/>
  <text x="586" y="246" text-anchor="middle" font-size="10.5" font-weight="700" fill="#7dd3fc">SIMD Pipe</text>
  <text x="586" y="264" text-anchor="middle" font-size="9" fill="#cbd5e1">f32x8 / FMA</text>
  <text x="586" y="279" text-anchor="middle" font-size="8.5" fill="#94a3b8">Vector ALUs</text>

  <line x1="630" y1="257" x2="648" y2="257" stroke="#38bdf8" stroke-width="2" marker-end="url(#arr-blue)"/>

  <rect x="652" y="220" width="70" height="74" rx="5" fill="#1e293b" stroke="#fbbf24"/>
  <text x="687" y="246" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fde68a">Retire</text>
  <text x="687" y="264" text-anchor="middle" font-size="9" fill="#cbd5e1">Writeback</text>
  <text x="687" y="279" text-anchor="middle" font-size="8.5" fill="#94a3b8">Zero locks</text>

  <!-- Arrow from @call to SIMD/Retire -->
  <line x1="578" y1="170" x2="578" y2="184" stroke="#7c3aed" stroke-width="2" marker-end="url(#arr-purple)"/>
</svg>"""


def svg_component_picker() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 250" font-family="Segoe UI, Arial, sans-serif">
  {_svg_defs()}
  <rect x="0" y="0" width="760" height="250" rx="8" fill="#f8fafc"/>
  <text x="380" y="23" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Selective Include &amp; @components Pruning Before @call / I-Cache Load</text>

  <!-- Include Library -->
  <rect x="20" y="42" width="195" height="190" rx="7" fill="#ffffff" stroke="#64748b" stroke-width="1.5"/>
  <text x="117" y="62" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">Include Library: std/math.sc</text>
  <rect x="34" y="74" width="167" height="26" rx="4" fill="#dcfce7" stroke="#16a34a"/>
  <text x="117" y="91" text-anchor="middle" font-size="9.5" font-weight="600" fill="#166534">+ fast_fma (picked)</text>
  <rect x="34" y="106" width="167" height="26" rx="4" fill="#dcfce7" stroke="#16a34a"/>
  <text x="117" y="123" text-anchor="middle" font-size="9.5" font-weight="600" fill="#166534">+ vec_dot (picked)</text>
  <rect x="34" y="138" width="167" height="26" rx="4" fill="#fee2e2" stroke="#dc2626" stroke-dasharray="3 2"/>
  <text x="117" y="155" text-anchor="middle" font-size="9.5" fill="#991b1b">- svd_solve (dropped)</text>
  <rect x="34" y="170" width="167" height="26" rx="4" fill="#fee2e2" stroke="#dc2626" stroke-dasharray="3 2"/>
  <text x="117" y="187" text-anchor="middle" font-size="9.5" fill="#991b1b">- big_fft_16k (dropped)</text>
  <text x="117" y="218" text-anchor="middle" font-size="8.5" fill="#64748b">24 total components in module</text>

  <line x1="217" y1="137" x2="262" y2="137" stroke="#0284c7" stroke-width="2.2" marker-end="url(#arr-blue)"/>

  <!-- Top or Bottom @components Manifest -->
  <rect x="266" y="42" width="228" height="190" rx="7" fill="#0f172a" stroke="#0284c7" stroke-width="2"/>
  <text x="380" y="64" text-anchor="middle" font-size="11" font-weight="700" fill="#38bdf8">@components Manifest</text>
  <text x="380" y="80" text-anchor="middle" font-size="9" fill="#94a3b8">Placed at TOP or BOTTOM of file</text>
  <rect x="280" y="92" width="200" height="86" rx="5" fill="#1e293b" stroke="#334155"/>
  <text x="290" y="110" font-family="Consolas, monospace" font-size="9" fill="#fbbf24">@components &#123;</text>
  <text x="298" y="126" font-family="Consolas, monospace" font-size="9" fill="#a7f3d0">std/math: +[fast_fma, vec_dot],</text>
  <text x="298" y="142" font-family="Consolas, monospace" font-size="9" fill="#fda4af">          -[svd_solve, big_fft];</text>
  <text x="290" y="158" font-family="Consolas, monospace" font-size="9" fill="#fbbf24">&#125;</text>
  <text x="380" y="196" text-anchor="middle" font-size="9" font-weight="600" fill="#7dd3fc">Bottom manifest = 1-pass AI generation</text>
  <text x="380" y="212" text-anchor="middle" font-size="8.5" fill="#cbd5e1">(Zero top-of-file backtracking)</text>

  <line x1="496" y1="137" x2="540" y2="137" stroke="#0d9488" stroke-width="2.2" marker-end="url(#arr-teal)"/>

  <!-- Result: Compact @call & I-Cache -->
  <rect x="544" y="42" width="196" height="190" rx="7" fill="#ecfdf5" stroke="#0d9488" stroke-width="2"/>
  <text x="642" y="64" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">Pruned Executable Unit</text>
  <rect x="560" y="78" width="164" height="58" rx="5" fill="#ffffff" stroke="#14b8a6"/>
  <text x="642" y="98" text-anchor="middle" font-size="10" font-weight="700" fill="#0f766e">L1 I-Cache Footprint</text>
  <text x="642" y="114" text-anchor="middle" font-size="9.5" fill="#134e4a">Only 1.4 KiB loaded</text>
  <text x="642" y="128" text-anchor="middle" font-size="8.5" fill="#0d9488">(vs 42 KiB full library)</text>

  <rect x="560" y="148" width="164" height="68" rx="5" fill="#f5f3ff" stroke="#8b5cf6"/>
  <text x="642" y="168" text-anchor="middle" font-size="10" font-weight="700" fill="#5b21b6">@call Stack Budget</text>
  <text x="642" y="185" text-anchor="middle" font-size="9.5" fill="#4c1d95">Depth capped at 4 frames</text>
  <text x="642" y="201" text-anchor="middle" font-size="8.5" fill="#6d28d9">Unpicked fns rejected statically</text>
</svg>"""


def svg_compile_time_verifier() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 225" font-family="Segoe UI, Arial, sans-serif">
  {_svg_defs()}
  <rect x="0" y="0" width="760" height="225" rx="8" fill="#f8fafc"/>
  <text x="380" y="23" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Compile-Time @mem, @cache &amp; @call Overflow Verification Pipeline</text>

  <rect x="20" y="46" width="155" height="118" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
  <text x="97" y="68" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0369a1">1. Static Inputs</text>
  <text x="97" y="88" text-anchor="middle" font-size="9" fill="#334155">@budget(mem,cache,call)</text>
  <text x="97" y="105" text-anchor="middle" font-size="9" fill="#334155">T[N] &amp; @bound(K) loops</text>
  <text x="97" y="122" text-anchor="middle" font-size="9" fill="#334155">region &#123;&#125; &amp; i_tmp* sizes</text>
  <text x="97" y="139" text-anchor="middle" font-size="9" fill="#334155">@max_depth(D) recursion</text>

  <line x1="177" y1="105" x2="207" y2="105" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-blue)"/>

  <rect x="211" y="46" width="175" height="118" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
  <text x="298" y="68" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e40af">2. Watermark Solver</text>
  <text x="298" y="88" text-anchor="middle" font-size="9" fill="#1e3a8a">Seq: max(R1, R2)</text>
  <text x="298" y="105" text-anchor="middle" font-size="9" fill="#1e3a8a">Nested: sum(frames)</text>
  <text x="298" y="122" text-anchor="middle" font-size="9" fill="#1e3a8a">Branch: max(then, else)</text>
  <text x="298" y="139" text-anchor="middle" font-size="9" fill="#1e3a8a">Call: longest path in DAG</text>

  <line x1="388" y1="105" x2="418" y2="105" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-blue)"/>

  <!-- Decision Diamond / Box -->
  <rect x="422" y="56" width="142" height="98" rx="7" fill="#fffbeb" stroke="#d97706" stroke-width="2"/>
  <text x="493" y="82" text-anchor="middle" font-size="10.5" font-weight="700" fill="#92400e">3. Guardrail Check</text>
  <text x="493" y="102" text-anchor="middle" font-size="9" fill="#78350f">peak_mem &lt;= @mem</text>
  <text x="493" y="118" text-anchor="middle" font-size="9" fill="#78350f">peak_cache &lt;= @cache</text>
  <text x="493" y="134" text-anchor="middle" font-size="9" fill="#78350f">peak_call &lt;= @call</text>

  <!-- Pass Path -->
  <line x1="566" y1="84" x2="596" y2="84" stroke="#0d9488" stroke-width="2" marker-end="url(#arr-teal)"/>
  <rect x="600" y="42" width="142" height="72" rx="6" fill="#ecfdf5" stroke="#16a34a" stroke-width="1.8"/>
  <text x="671" y="64" text-anchor="middle" font-size="10" font-weight="700" fill="#166534">PASS: Proven Safe</text>
  <text x="671" y="81" text-anchor="middle" font-size="8.8" fill="#15803d">0 runtime bounds checks</text>
  <text x="671" y="96" text-anchor="middle" font-size="8.8" fill="#15803d">Direct SIMD machine code</text>

  <!-- Fail Path -->
  <line x1="566" y1="128" x2="596" y2="148" stroke="#dc2626" stroke-width="2"/>
  <rect x="600" y="126" width="142" height="72" rx="6" fill="#fff1f2" stroke="#dc2626" stroke-width="1.8"/>
  <text x="671" y="147" text-anchor="middle" font-size="10" font-weight="700" fill="#991b1b">FAIL: Compile Error</text>
  <text x="671" y="164" text-anchor="middle" font-size="8.5" fill="#b91c1c">E_MEM_OVF / E_CACHE_OVF</text>
  <text x="671" y="179" text-anchor="middle" font-size="8.5" fill="#b91c1c">JSONL delta to AI agent</text>

  <text x="380" y="206" text-anchor="middle" font-size="9.5" font-weight="600" fill="#475569">Result: Runtime stack/cache overflow is mathematically unrepresentable in compiled stackC binaries.</text>
</svg>"""


def svg_region_lifecycle() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 230" font-family="Segoe UI, Arial, sans-serif">
  {_svg_defs()}
  <rect x="0" y="0" width="760" height="230" rx="8" fill="#f8fafc"/>
  <text x="380" y="23" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Lightweight region &#123;&#125; Lifecycle &amp; Automatic i_tmp* Stack Reset</text>

  <!-- Timeline bar -->
  <rect x="24" y="45" width="712" height="162" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>

  <!-- Step 1 -->
  <rect x="40" y="64" width="150" height="106" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
  <text x="115" y="84" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">Enter Function</text>
  <text x="115" y="103" text-anchor="middle" font-size="9" fill="#334155">Persistent frame:</text>
  <text x="115" y="119" text-anchor="middle" font-family="Consolas, monospace" font-size="9" fill="#0f172a">SP0 = 128 B</text>
  <text x="115" y="138" text-anchor="middle" font-size="8.5" fill="#475569">Long-lived locals only</text>

  <line x1="192" y1="117" x2="218" y2="117" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-blue)"/>

  <!-- Step 2 -->
  <rect x="222" y="64" width="160" height="106" rx="6" fill="#fdf2f8" stroke="#db2777" stroke-width="1.5"/>
  <text x="302" y="84" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9d174d">region R1 &#123; ... &#125;</text>
  <text x="302" y="103" text-anchor="middle" font-family="Consolas, monospace" font-size="8.8" fill="#831843">let i_tmp_buf: f32[512]</text>
  <text x="302" y="120" text-anchor="middle" font-family="Consolas, monospace" font-size="8.8" fill="#831843">let i_tmp_acc: f32x8</text>
  <text x="302" y="139" text-anchor="middle" font-size="8.8" font-weight="600" fill="#be185d">SP = SP0 + 2080 B</text>
  <text x="302" y="156" text-anchor="middle" font-size="8.5" fill="#475569">1-cycle bump alloc</text>

  <line x1="384" y1="117" x2="410" y2="117" stroke="#0d9488" stroke-width="2" marker-end="url(#arr-teal)"/>

  <!-- Step 3 -->
  <rect x="414" y="64" width="142" height="106" rx="6" fill="#ecfdf5" stroke="#0d9488" stroke-width="1.8"/>
  <text x="485" y="84" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f766e">Exit R1 (Auto-Wipe)</text>
  <text x="485" y="103" text-anchor="middle" font-size="9" fill="#134e4a">yield scalar/value</text>
  <text x="485" y="121" text-anchor="middle" font-family="Consolas, monospace" font-size="9" font-weight="700" fill="#0f766e">SP &lt;- SP0 (128 B)</text>
  <text x="485" y="140" text-anchor="middle" font-size="8.5" fill="#115e59">All i_tmp* invalidated</text>
  <text x="485" y="155" text-anchor="middle" font-size="8.5" fill="#115e59">0 GC • 0 free() tokens</text>

  <line x1="558" y1="117" x2="584" y2="117" stroke="#7c3aed" stroke-width="2" marker-end="url(#arr-purple)"/>

  <!-- Step 4 -->
  <rect x="588" y="64" width="134" height="106" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="655" y="84" text-anchor="middle" font-size="10.5" font-weight="700" fill="#5b21b6">region R2 Reuses</text>
  <text x="655" y="103" text-anchor="middle" font-size="9" fill="#4c1d95">Starts at SP0 again!</text>
  <text x="655" y="121" text-anchor="middle" font-size="9" font-weight="700" fill="#5b21b6">Peak = max(R1, R2)</text>
  <text x="655" y="140" text-anchor="middle" font-size="8.5" fill="#6d28d9">Not R1 + R2</text>
  <text x="655" y="155" text-anchor="middle" font-size="8.5" fill="#6d28d9">Escape = E_REGION_ESCAPE</text>

  <text x="380" y="194" text-anchor="middle" font-size="9.3" font-weight="600" fill="#334155">region @wipe &#123; ... &#125; additionally zeros sensitive i_tmp* cache lines before resetting SP.</text>
</svg>"""


def svg_functio_par_dataflow() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 265" font-family="Segoe UI, Arial, sans-serif">
  {_svg_defs()}
  <rect x="0" y="0" width="760" height="265" rx="8" fill="#f8fafc"/>
  <text x="380" y="23" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Lock-Free functio &amp; par Execution via Direct I/O Contracts</text>

  <!-- Caller -->
  <rect x="22" y="45" width="155" height="196" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
  <text x="99" y="66" text-anchor="middle" font-size="11" font-weight="700" fill="#0369a1">Caller Frame</text>
  <rect x="34" y="80" width="131" height="36" rx="4" fill="#eff6ff" stroke="#93c5fd"/>
  <text x="99" y="96" text-anchor="middle" font-size="9" font-weight="700" fill="#1e3a8a">in: src[0..4096]</text>
  <text x="99" y="110" text-anchor="middle" font-size="8.3" fill="#475569">Immutable broadcast</text>

  <rect x="34" y="126" width="131" height="50" rx="4" fill="#ecfdf5" stroke="#5eead4"/>
  <text x="99" y="143" text-anchor="middle" font-size="9" font-weight="700" fill="#0f766e">out: dst[0..4096]</text>
  <text x="99" y="157" text-anchor="middle" font-size="8.3" fill="#115e59">Disjoint 64B chunks</text>
  <text x="99" y="170" text-anchor="middle" font-size="8.3" fill="#115e59">(chunk 256)</text>

  <rect x="34" y="186" width="131" height="40" rx="4" fill="#f5f3ff" stroke="#c4b5fd"/>
  <text x="99" y="203" text-anchor="middle" font-size="9" font-weight="700" fill="#5b21b6">reduce(+): energy</text>
  <text x="99" y="217" text-anchor="middle" font-size="8.3" fill="#6d28d9">Private lane accum</text>

  <!-- Fan out arrows -->
  <line x1="178" y1="98" x2="245" y2="75" stroke="#0284c7" stroke-width="1.8" marker-end="url(#arr-blue)"/>
  <line x1="178" y1="145" x2="245" y2="145" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
  <line x1="178" y1="198" x2="245" y2="215" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#arr-purple)"/>

  <!-- Workers -->
  <rect x="250" y="42" width="286" height="58" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="393" y="61" text-anchor="middle" font-size="10.5" font-weight="700" fill="#38bdf8">functio Worker 0 (Core 0)</text>
  <text x="393" y="78" text-anchor="middle" font-family="Consolas, monospace" font-size="8.8" fill="#e2e8f0">in src[0..256] -&gt; out dst[0..256] | @cache 8K</text>
  <text x="393" y="92" text-anchor="middle" font-size="8.2" fill="#94a3b8">Own @call stack + own @cache slice</text>

  <rect x="250" y="112" width="286" height="58" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="393" y="131" text-anchor="middle" font-size="10.5" font-weight="700" fill="#38bdf8">functio Worker 1 (Core 1)</text>
  <text x="393" y="148" text-anchor="middle" font-family="Consolas, monospace" font-size="8.8" fill="#e2e8f0">in src[256..512] -&gt; out dst[256..512] | @cache 8K</text>
  <text x="393" y="162" text-anchor="middle" font-size="8.2" fill="#94a3b8">Zero shared writes • Zero mutexes • Zero atomics</text>

  <rect x="250" y="182" width="286" height="58" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="393" y="201" text-anchor="middle" font-size="10.5" font-weight="700" fill="#38bdf8">functio Worker N (Core N)</text>
  <text x="393" y="218" text-anchor="middle" font-family="Consolas, monospace" font-size="8.8" fill="#e2e8f0">in src[k..k+256] -&gt; out dst[k..k+256] | @cache 8K</text>
  <text x="393" y="232" text-anchor="middle" font-size="8.2" fill="#94a3b8">64B cache-line aligned chunks prevent false sharing</text>

  <!-- Join -->
  <line x1="538" y1="71" x2="585" y2="132" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
  <line x1="538" y1="141" x2="585" y2="141" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
  <line x1="538" y1="211" x2="585" y2="152" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#arr-purple)"/>

  <rect x="590" y="68" width="150" height="148" rx="7" fill="#ecfdf5" stroke="#0d9488" stroke-width="2"/>
  <text x="665" y="90" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f766e">Deterministic Join</text>
  <text x="665" y="111" text-anchor="middle" font-size="9" fill="#134e4a">Disjoint Proof Passed</text>
  <text x="665" y="131" text-anchor="middle" font-size="9" fill="#134e4a">Tree-reduce(+) folds</text>
  <text x="665" y="147" text-anchor="middle" font-size="9" fill="#134e4a">lane accumulators</text>
  <rect x="604" y="164" width="122" height="36" rx="4" fill="#ffffff" stroke="#14b8a6"/>
  <text x="665" y="180" text-anchor="middle" font-size="9" font-weight="700" fill="#0f766e">0 Locks Dropped</text>
  <text x="665" y="194" text-anchor="middle" font-size="8.2" fill="#0d9488">E_PAR_ALIAS if overlap</text>
</svg>"""


def svg_ai_telemetry_loop() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 220" font-family="Segoe UI, Arial, sans-serif">
  {_svg_defs()}
  <rect x="0" y="0" width="760" height="220" rx="8" fill="#f8fafc"/>
  <text x="380" y="23" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Token-Compact Compiler Telemetry &amp; AI Self-Optimization Loop</text>

  <rect x="22" y="48" width="160" height="86" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
  <text x="102" y="70" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0369a1">1. AI Emits stackC</text>
  <text x="102" y="89" text-anchor="middle" font-size="9" fill="#334155">Compact code + bottom</text>
  <text x="102" y="104" text-anchor="middle" font-size="9" fill="#334155">@components manifest</text>
  <text x="102" y="119" text-anchor="middle" font-size="8.5" fill="#64748b">(~40% fewer tokens)</text>

  <line x1="184" y1="91" x2="218" y2="91" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-blue)"/>

  <rect x="222" y="48" width="160" height="86" rx="7" fill="#0f172a" stroke="#38bdf8" stroke-width="1.8"/>
  <text x="302" y="70" text-anchor="middle" font-size="10.5" font-weight="700" fill="#38bdf8">2. stackc --diag=jsonl</text>
  <text x="302" y="89" text-anchor="middle" font-size="9" fill="#e2e8f0">Watermark proofs +</text>
  <text x="302" y="104" text-anchor="middle" font-size="9" fill="#e2e8f0">Static pipe simulator</text>
  <text x="302" y="119" text-anchor="middle" font-size="8.5" fill="#94a3b8">(~32 tokens per diag)</text>

  <line x1="384" y1="91" x2="418" y2="91" stroke="#d97706" stroke-width="2" marker-end="url(#arr-amber)"/>

  <rect x="422" y="48" width="164" height="86" rx="7" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>
  <text x="504" y="70" text-anchor="middle" font-size="10.5" font-weight="700" fill="#92400e">3. Bottleneck JSONL</text>
  <text x="504" y="88" text-anchor="middle" font-family="Consolas, monospace" font-size="8.2" fill="#78350f">&#123;"c":"W_CACHE_THRASH",</text>
  <text x="504" y="102" text-anchor="middle" font-family="Consolas, monospace" font-size="8.2" fill="#78350f">"need":48K,"cap":32K,</text>
  <text x="504" y="116" text-anchor="middle" font-family="Consolas, monospace" font-size="8.2" fill="#78350f">"fix":"tile=64"&#125;</text>

  <line x1="588" y1="91" x2="618" y2="91" stroke="#0d9488" stroke-width="2" marker-end="url(#arr-teal)"/>

  <rect x="622" y="48" width="118" height="86" rx="7" fill="#ecfdf5" stroke="#16a34a" stroke-width="1.8"/>
  <text x="681" y="72" text-anchor="middle" font-size="10.5" font-weight="700" fill="#166534">4. Converged</text>
  <text x="681" y="91" text-anchor="middle" font-size="9" fill="#15803d">0 Errors</text>
  <text x="681" y="106" text-anchor="middle" font-size="9" fill="#15803d">94% Pipe Util</text>
  <text x="681" y="121" text-anchor="middle" font-size="8.5" fill="#166534">Native binary</text>

  <!-- Feedback loop -->
  <path d="M 504 136 L 504 176 L 102 176 L 102 138" fill="none" stroke="#7c3aed" stroke-width="2" marker-end="url(#arr-purple)"/>
  <rect x="210" y="162" width="190" height="24" rx="12" fill="#f5f3ff" stroke="#8b5cf6"/>
  <text x="305" y="178" text-anchor="middle" font-size="9" font-weight="700" fill="#5b21b6">AI patches exact line/hint in &lt;40 tokens</text>
</svg>"""


def svg_compiler_ide_arch() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 275" font-family="Segoe UI, Arial, sans-serif">
  {_svg_defs()}
  <rect x="0" y="0" width="760" height="275" rx="8" fill="#f8fafc"/>
  <text x="380" y="23" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">6-Stage stackc Compiler Pipeline &amp; AI-Native IDE Architecture</text>

  <!-- Top Row: 6 Compiler Passes -->
  <rect x="20" y="42" width="108" height="78" rx="6" fill="#ffffff" stroke="#0284c7" stroke-width="1.6"/>
  <text x="74" y="61" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0369a1">Pass 1</text>
  <text x="74" y="77" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Component</text>
  <text x="74" y="91" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Pruner</text>
  <text x="74" y="108" text-anchor="middle" font-size="8" fill="#64748b">@components AST</text>

  <line x1="130" y1="81" x2="142" y2="81" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-slate)"/>

  <rect x="145" y="42" width="108" height="78" rx="6" fill="#ffffff" stroke="#0284c7" stroke-width="1.6"/>
  <text x="199" y="61" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0369a1">Pass 2</text>
  <text x="199" y="77" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Comptime</text>
  <text x="199" y="91" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Evaluator</text>
  <text x="199" y="108" text-anchor="middle" font-size="8" fill="#64748b">Unroll &amp; tile math</text>

  <line x1="255" y1="81" x2="267" y2="81" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-slate)"/>

  <rect x="270" y="42" width="108" height="78" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
  <text x="324" y="61" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e40af">Pass 3</text>
  <text x="324" y="77" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Dual-Stack</text>
  <text x="324" y="91" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Prover</text>
  <text x="324" y="108" text-anchor="middle" font-size="8" fill="#1e3a8a">@mem/@cache/@call</text>

  <line x1="380" y1="81" x2="392" y2="81" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-slate)"/>

  <rect x="395" y="42" width="108" height="78" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.8"/>
  <text x="449" y="61" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5b21b6">Pass 4</text>
  <text x="449" y="77" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Disjointness</text>
  <text x="449" y="91" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Prover</text>
  <text x="449" y="108" text-anchor="middle" font-size="8" fill="#5b21b6">Lock-free functio</text>

  <line x1="505" y1="81" x2="517" y2="81" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-slate)"/>

  <rect x="520" y="42" width="108" height="78" rx="6" fill="#ecfdf5" stroke="#0d9488" stroke-width="1.8"/>
  <text x="574" y="61" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f766e">Pass 5</text>
  <text x="574" y="77" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">Cache-Pipe</text>
  <text x="574" y="91" text-anchor="middle" font-size="9" font-weight="600" fill="#0f172a">SC-IR</text>
  <text x="574" y="108" text-anchor="middle" font-size="8" fill="#0f766e">Pin/prefetch/SIMD</text>

  <line x1="630" y1="81" x2="642" y2="81" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-slate)"/>

  <rect x="645" y="42" width="96" height="78" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.8"/>
  <text x="693" y="61" text-anchor="middle" font-size="9.5" font-weight="700" fill="#38bdf8">Pass 6</text>
  <text x="693" y="77" text-anchor="middle" font-size="9" font-weight="600" fill="#f8fafc">Backend &amp;</text>
  <text x="693" y="91" text-anchor="middle" font-size="9" font-weight="600" fill="#f8fafc">Pipe Sim</text>
  <text x="693" y="108" text-anchor="middle" font-size="8" fill="#94a3b8">ELF/PE + JSONL</text>

  <!-- IDE & Agent Layer -->
  <rect x="20" y="148" width="721" height="110" rx="8" fill="#0f172a" stroke="#0284c7" stroke-width="2"/>
  <text x="380" y="170" text-anchor="middle" font-size="11.5" font-weight="700" fill="#38bdf8">AI-Native Native Win32 stackC IDE (stackide.exe)</text>

  <rect x="36" y="182" width="215" height="62" rx="5" fill="#1e293b" stroke="#334155"/>
  <text x="143" y="201" text-anchor="middle" font-size="9.5" font-weight="700" fill="#7dd3fc">Live Watermark Gauges</text>
  <text x="143" y="218" text-anchor="middle" font-family="Consolas, monospace" font-size="8.5" fill="#cbd5e1">@mem 12K/64K | @cache 24K/32K</text>
  <text x="143" y="233" text-anchor="middle" font-family="Consolas, monospace" font-size="8.5" fill="#cbd5e1">@call 384B/4K (depth 4)</text>

  <rect x="272" y="182" width="215" height="62" rx="5" fill="#1e293b" stroke="#334155"/>
  <text x="379" y="201" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5eead4">Compact Component Index</text>
  <text x="379" y="218" text-anchor="middle" font-size="8.5" fill="#cbd5e1">Feeds AI only picked signatures</text>
  <text x="379" y="233" text-anchor="middle" font-size="8.5" fill="#cbd5e1">+ cache/call footprint per fn</text>

  <rect x="508" y="182" width="217" height="62" rx="5" fill="#1e293b" stroke="#334155"/>
  <text x="616" y="201" text-anchor="middle" font-size="9.5" font-weight="700" fill="#fbbf24">Agent RPC &amp; Telemetry Loop</text>
  <text x="616" y="218" text-anchor="middle" font-size="8.5" fill="#cbd5e1">In-memory AST check &lt; 8 ms</text>
  <text x="616" y="233" text-anchor="middle" font-size="8.5" fill="#cbd5e1">Streams JSONL bottleneck hints</text>

  <!-- Connector arrows between compiler and IDE -->
  <line x1="324" y1="120" x2="324" y2="146" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)"/>
  <line x1="693" y1="120" x2="693" y2="146" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
</svg>"""


def svg_preset_clear_gc() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 245" font-family="Segoe UI, Arial, sans-serif">
  {_svg_defs()}
  <rect x="0" y="0" width="760" height="245" rx="8" fill="#f8fafc"/>
  <text x="380" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Preset Variable Labels, Extendable Lists &amp; Controlled clear Garbage Collection</text>

  <!-- Left: Preset Label Inference -->
  <rect x="20" y="40" width="218" height="186" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
  <text x="129" y="60" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0369a1">1. Preset Variable Labels</text>
  <text x="34" y="82" font-family="Consolas, monospace" font-size="9" fill="#0f172a">i_n = 16;      // i64 (8B)</text>
  <text x="34" y="100" font-family="Consolas, monospace" font-size="9" fill="#0f172a">f_gain = 1.5;  // f64 (8B)</text>
  <text x="34" y="118" font-family="Consolas, monospace" font-size="9" fill="#0f172a">v_w = vec(...);// vec4 (32B)</text>
  <text x="34" y="136" font-family="Consolas, monospace" font-size="9" fill="#0f766e">l_x[64] = [];  // list (528B)</text>
  <text x="34" y="154" font-family="Consolas, monospace" font-size="9" fill="#b45309">i_tmp1 = 9;    // scratch</text>
  <text x="129" y="180" text-anchor="middle" font-size="8.6" fill="#475569">Zero type-keyword tokens!</text>
  <text x="129" y="196" text-anchor="middle" font-size="8.6" fill="#475569">Exact byte size known statically</text>
  <text x="129" y="212" text-anchor="middle" font-size="8.6" font-weight="600" fill="#0369a1">E_BAD_PREFIX if unlabeled</text>

  <line x1="240" y1="133" x2="268" y2="133" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-blue)"/>

  <!-- Middle: Multi/Wildcard/Range Clear -->
  <rect x="272" y="40" width="224" height="186" rx="7" fill="#0f172a" stroke="#38bdf8" stroke-width="1.8"/>
  <text x="384" y="60" text-anchor="middle" font-size="10.8" font-weight="700" fill="#38bdf8">2. Deterministic clear GC</text>
  <rect x="286" y="72" width="196" height="44" rx="4" fill="#1e293b" stroke="#334155"/>
  <text x="294" y="89" font-family="Consolas, monospace" font-size="8.6" fill="#fde68a">clear i_tmp1 f_tmp2 l_buf1;</text>
  <text x="294" y="105" font-family="Consolas, monospace" font-size="8.6" fill="#7dd3fc">clear i_tmp*;  // wildcard</text>

  <rect x="286" y="124" width="196" height="44" rx="4" fill="#1e293b" stroke="#334155"/>
  <text x="294" y="141" font-family="Consolas, monospace" font-size="8.6" fill="#a7f3d0">clear i_buf[1..4]; // range</text>
  <text x="294" y="157" font-family="Consolas, monospace" font-size="8.6" fill="#fda4af">clear l_d[0..4]; l_d.tail(2);</text>

  <text x="384" y="190" text-anchor="middle" font-size="8.6" fill="#e2e8f0">Frees BOTH @mem &amp; @cache slots</text>
  <text x="384" y="206" text-anchor="middle" font-size="8.6" fill="#5eead4">Reclaimed bytes reusable next line</text>

  <line x1="498" y1="133" x2="526" y2="133" stroke="#0d9488" stroke-width="2" marker-end="url(#arr-teal)"/>

  <!-- Right: Partial List Compaction -->
  <rect x="530" y="40" width="210" height="186" rx="7" fill="#ecfdf5" stroke="#0d9488" stroke-width="1.8"/>
  <text x="635" y="60" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f766e">3. Extendable List Compact</text>
  <text x="635" y="80" text-anchor="middle" font-size="8.8" fill="#134e4a">Before: [10, 20, 30, 40, 50, 60]</text>
  <rect x="546" y="92" width="28" height="22" rx="3" fill="#fee2e2" stroke="#dc2626"/>
  <text x="560" y="107" text-anchor="middle" font-size="8.5" fill="#991b1b">10</text>
  <rect x="577" y="92" width="28" height="22" rx="3" fill="#fee2e2" stroke="#dc2626"/>
  <text x="591" y="107" text-anchor="middle" font-size="8.5" fill="#991b1b">20</text>
  <rect x="608" y="92" width="28" height="22" rx="3" fill="#ccfbf1" stroke="#0d9488"/>
  <text x="622" y="107" text-anchor="middle" font-size="8.5" fill="#0f766e">30</text>
  <rect x="639" y="92" width="28" height="22" rx="3" fill="#ccfbf1" stroke="#0d9488"/>
  <text x="653" y="107" text-anchor="middle" font-size="8.5" fill="#0f766e">40</text>
  <rect x="670" y="92" width="28" height="22" rx="3" fill="#fee2e2" stroke="#dc2626"/>
  <text x="684" y="107" text-anchor="middle" font-size="8.5" fill="#991b1b">50</text>
  <rect x="701" y="92" width="28" height="22" rx="3" fill="#fee2e2" stroke="#dc2626"/>
  <text x="715" y="107" text-anchor="middle" font-size="8.5" fill="#991b1b">60</text>

  <text x="635" y="136" text-anchor="middle" font-family="Consolas, monospace" font-size="8.5" fill="#0f766e">clear l_x[0..2]; l_x.tail(2);</text>
  <rect x="586" y="148" width="45" height="24" rx="3" fill="#a7f3d0" stroke="#059669"/>
  <text x="608" y="164" text-anchor="middle" font-size="9" font-weight="700" fill="#065f46">30</text>
  <rect x="636" y="148" width="45" height="24" rx="3" fill="#a7f3d0" stroke="#059669"/>
  <text x="658" y="164" text-anchor="middle" font-size="9" font-weight="700" fill="#065f46">40</text>
  <text x="635" y="196" text-anchor="middle" font-size="8.6" fill="#134e4a">In-place memmove on stack</text>
  <text x="635" y="212" text-anchor="middle" font-size="8.6" font-weight="700" fill="#0f766e">Zero heap • Zero GC pauses</text>
</svg>"""


def svg_cpu_gpu_gfx_pipeline() -> str:
    return """<svg viewBox="0 0 760 265" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="arr-sky" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0284c7"/>
    </marker>
    <marker id="arr-vio" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
    <marker id="arr-em" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="261" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Unified stackC CPU SIMD/FMA + GPU Compute + Live g_* Framebuffer Pipeline</text>

  <!-- Left: Pure stackC Source & Types -->
  <rect x="18" y="42" width="210" height="202" rx="8" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
  <text x="123" y="62" text-anchor="middle" font-size="11" font-weight="700" fill="#0369a1">1. Math &amp; Gfx Types</text>
  <text x="30" y="82" font-family="Consolas, monospace" font-size="8.6" fill="#0f172a">p_uv  (vec2, 16B)  .xy</text>
  <text x="30" y="98" font-family="Consolas, monospace" font-size="8.6" fill="#0f172a">w_pos (vec3, 32B)  .xyz</text>
  <text x="30" y="114" font-family="Consolas, monospace" font-size="8.6" fill="#0f172a">q_rot (quat, 32B)  slerp</text>
  <text x="30" y="130" font-family="Consolas, monospace" font-size="8.6" fill="#0f172a">c_col (rgba, 32B)  .rgb/.a</text>
  <text x="30" y="146" font-family="Consolas, monospace" font-size="8.6" fill="#0f766e">g_fb  (img, W*H*4B)</text>
  <rect x="28" y="160" width="190" height="44" rx="4" fill="#e0f2fe" stroke="#38bdf8"/>
  <text x="123" y="177" text-anchor="middle" font-family="Consolas, monospace" font-size="8.5" fill="#0c4a6e">fma(a,b,c) • select(c,a,b)</text>
  <text x="123" y="193" text-anchor="middle" font-family="Consolas, monospace" font-size="8.5" fill="#0c4a6e">mat4_lookat / perspective</text>
  <text x="123" y="226" text-anchor="middle" font-size="8.5" font-weight="600" fill="#0369a1">std/linalg • std/gfx2d • std/gfx3d</text>

  <line x1="230" y1="100" x2="264" y2="100" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-sky)"/>
  <line x1="230" y1="184" x2="264" y2="184" stroke="#7c3aed" stroke-width="2" marker-end="url(#arr-vio)"/>

  <!-- Middle: CPU SIMD vs GPU WGSL -->
  <rect x="268" y="42" width="236" height="96" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="1.8"/>
  <text x="386" y="61" text-anchor="middle" font-size="10.8" font-weight="700" fill="#38bdf8">2a. CPU Banded SIMD/FMA</text>
  <text x="280" y="80" font-family="Consolas, monospace" font-size="8.5" fill="#e2e8f0">dispatch(kernel, W, H, out g_fb);</text>
  <text x="280" y="96" font-family="Consolas, monospace" font-size="8.5" fill="#7dd3fc">std::thread::scope row bands (0 locks)</text>
  <text x="280" y="112" font-family="Consolas, monospace" font-size="8.5" fill="#5eead4">mul_add FMA + 64B @cache tiles</text>
  <text x="280" y="128" font-family="Consolas, monospace" font-size="8.5" fill="#94a3b8">stackc run  /  stackc build -&gt; .exe</text>

  <rect x="268" y="148" width="236" height="96" rx="8" fill="#1e1b4b" stroke="#8b5cf6" stroke-width="1.8"/>
  <text x="386" y="167" text-anchor="middle" font-size="10.8" font-weight="700" fill="#c4b5fd">2b. @gpu WGSL Compute</text>
  <text x="280" y="186" font-family="Consolas, monospace" font-size="8.5" fill="#ede9fe">@gpu(8, 8) @shared(1KB) @target(gpu_wgsl)</text>
  <text x="280" y="202" font-family="Consolas, monospace" font-size="8.5" fill="#fda4af">E_SHARED_OVF + W_WARP_DIVERGE checks</text>
  <text x="280" y="218" font-family="Consolas, monospace" font-size="8.5" fill="#a7f3d0">select() keeps warp_eff == 1.00</text>
  <text x="280" y="234" font-family="Consolas, monospace" font-size="8.5" fill="#c4b5fd">stackc emit-wgsl -&gt; @compute shader</text>

  <line x1="506" y1="100" x2="540" y2="132" stroke="#059669" stroke-width="2" marker-end="url(#arr-em)"/>
  <line x1="506" y1="184" x2="540" y2="152" stroke="#059669" stroke-width="2" marker-end="url(#arr-em)"/>

  <!-- Right: Framebuffer Outputs & IDE Preview -->
  <rect x="544" y="42" width="198" height="202" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.8"/>
  <text x="643" y="62" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">3. Pixel &amp; IDE Outputs</text>
  <rect x="558" y="76" width="170" height="48" rx="5" fill="#ffffff" stroke="#10b981"/>
  <text x="643" y="96" text-anchor="middle" font-size="9.2" font-weight="700" fill="#047857">g_fb.save_bmp / save_ppm</text>
  <text x="643" y="113" text-anchor="middle" font-size="8.4" fill="#334155">Zero external crates (pure std)</text>
  <rect x="558" y="134" width="170" height="54" rx="5" fill="#0f172a" stroke="#38bdf8"/>
  <text x="643" y="154" text-anchor="middle" font-size="9.2" font-weight="700" fill="#38bdf8">stackide.exe Tab 5</text>
  <text x="643" y="170" text-anchor="middle" font-size="8.3" fill="#e2e8f0">Live Framebuffer Preview</text>
  <text x="643" y="182" text-anchor="middle" font-size="8.1" fill="#6ee7b7">Win32 GDI StretchDIBits</text>
  <text x="643" y="210" text-anchor="middle" font-size="8.5" fill="#065f46">JSONL Telemetry: gpu_kernels,</text>
  <text x="643" y="226" text-anchor="middle" font-size="8.5" fill="#065f46">simd_ops, fma_ops, warp_eff</text>
</svg>"""


def svg_ai_token_optimizer() -> str:
    return """<svg viewBox="0 0 760 235" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="arr-opt" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0284c7"/>
    </marker>
    <marker id="arr-opt-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="231" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Token-Compact AI Syntax -&gt; Strength Reduction &amp; FMA Hardware Lowering</text>

  <rect x="16" y="40" width="225" height="176" rx="8" fill="#ffffff" stroke="#0284c7" stroke-width="1.6"/>
  <text x="128" y="60" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0369a1">1. High-Density AI Syntax</text>
  <text x="26" y="80" font-family="Consolas, monospace" font-size="8.3" fill="#0f172a">f_a, f_b = 3.0, 4.0;</text>
  <text x="26" y="96" font-family="Consolas, monospace" font-size="8.3" fill="#0f172a">f_k = x |&gt; f(a) |&gt; clamp01;</text>
  <text x="26" y="112" font-family="Consolas, monospace" font-size="8.3" fill="#0f172a">f_y = c &gt; 0 ? t_val : f_val;</text>
  <text x="26" y="128" font-family="Consolas, monospace" font-size="8.3" fill="#0f172a">fn sq(in f_x) -&gt; f64 =&gt; f_x*f_x;</text>
  <text x="26" y="144" font-family="Consolas, monospace" font-size="8.3" fill="#0f172a">w_v = vec3(1.5); p = w_v.xz;</text>
  <text x="128" y="176" text-anchor="middle" font-size="8.4" font-weight="700" fill="#0284c7">~40-55% Fewer Output Tokens</text>
  <text x="128" y="194" text-anchor="middle" font-size="8.1" fill="#475569">Zero ambiguity • Left-to-right</text>

  <line x1="243" y1="128" x2="275" y2="128" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-opt)"/>

  <rect x="278" y="40" width="220" height="176" rx="8" fill="#0f172a" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="388" y="60" text-anchor="middle" font-size="10.8" font-weight="700" fill="#38bdf8">2. Optimizer Rewrites</text>
  <text x="290" y="82" font-family="Consolas, monospace" font-size="8.2" fill="#e2e8f0">pow(x, 2)     -&gt; x * x</text>
  <text x="290" y="99" font-family="Consolas, monospace" font-size="8.2" fill="#e2e8f0">pow(x, 0.5)   -&gt; sqrt(x)</text>
  <text x="290" y="116" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">1.0 / sqrt(x) -&gt; rsqrt(x)</text>
  <text x="290" y="133" font-family="Consolas, monospace" font-size="8.2" fill="#5eead4">x / C         -&gt; x * (1.0/C)</text>
  <text x="290" y="150" font-family="Consolas, monospace" font-size="8.2" fill="#fde68a">w * s + c     -&gt; fma(w,vec3(s),c)</text>
  <text x="290" y="167" font-family="Consolas, monospace" font-size="8.2" fill="#c4b5fd">true ? a : b  -&gt; a (DCE prune)</text>
  <text x="388" y="194" text-anchor="middle" font-size="8.3" fill="#94a3b8">Identical in Stage 0 &amp; stackc_self</text>

  <line x1="500" y1="128" x2="532" y2="128" stroke="#059669" stroke-width="2" marker-end="url(#arr-opt-g)"/>

  <rect x="535" y="40" width="208" height="176" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="639" y="60" text-anchor="middle" font-size="10.8" font-weight="700" fill="#065f46">3. Native &amp; GPU Codegen</text>
  <text x="547" y="82" font-family="Consolas, monospace" font-size="8.3" fill="#064e3b">rustc -O target-cpu=native</text>
  <text x="547" y="100" font-family="Consolas, monospace" font-size="8.3" fill="#064e3b">mul_add() hardware FMA3</text>
  <text x="547" y="118" font-family="Consolas, monospace" font-size="8.3" fill="#064e3b">sc_select() zero-branch mux</text>
  <text x="547" y="136" font-family="Consolas, monospace" font-size="8.3" fill="#064e3b">WGSL select() / fma()</text>
  <text x="639" y="174" text-anchor="middle" font-size="8.6" font-weight="700" fill="#047857">720p 60 FPS on CPU + GPU</text>
  <text x="639" y="194" text-anchor="middle" font-size="8.1" fill="#065f46">warp_eff=1.00 • locks=0</text>
</svg>"""


def svg_multi_stack_rc_pipeline() -> str:
    return """<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="arr-ms" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4f46e5"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="246" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Multiple Named @stack Arenas + Multi-File .rc/.sc Linking &amp; build-lib</text>

  <!-- Left: Multi-file inputs -->
  <rect x="16" y="42" width="205" height="58" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
  <text x="118" y="61" text-anchor="middle" font-size="10" font-weight="700" fill="#1d4ed8">nurbs_scene.rc</text>
  <text x="118" y="79" text-anchor="middle" font-family="Consolas, monospace" font-size="8.1" fill="#1e3a8a">export fn nurbs_surf_pos(...)</text>
  <text x="118" y="92" text-anchor="middle" font-family="Consolas, monospace" font-size="8.1" fill="#1e3a8a">export fn pack_scene_patch(...)</text>

  <rect x="16" y="108" width="205" height="58" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="118" y="127" text-anchor="middle" font-size="10" font-weight="700" fill="#5b21b6">renderer3d.rc</text>
  <text x="118" y="145" text-anchor="middle" font-family="Consolas, monospace" font-size="8.1" fill="#4c1d95">@gpu(8,8) export functio</text>
  <text x="118" y="158" text-anchor="middle" font-family="Consolas, monospace" font-size="8.1" fill="#4c1d95">render_nurbs_3d(...)</text>

  <rect x="16" y="174" width="205" height="58" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="118" y="193" text-anchor="middle" font-size="10" font-weight="700" fill="#047857">main.sc (Orchestrator)</text>
  <text x="118" y="211" text-anchor="middle" font-family="Consolas, monospace" font-size="8.1" fill="#064e3b">@stack geom(4MB); frame(8MB);</text>
  <text x="118" y="224" text-anchor="middle" font-family="Consolas, monospace" font-size="8.1" fill="#064e3b">@stack scratch(1MB);</text>

  <line x1="223" y1="71" x2="258" y2="120" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#arr-ms)"/>
  <line x1="223" y1="137" x2="258" y2="137" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#arr-ms)"/>
  <line x1="223" y1="203" x2="258" y2="154" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#arr-ms)"/>

  <!-- Center: Linker + Verifier -->
  <rect x="262" y="42" width="234" height="190" rx="8" fill="#0f172a" stroke="#6366f1" stroke-width="1.8"/>
  <text x="379" y="63" text-anchor="middle" font-size="10.8" font-weight="700" fill="#a5b4fc">Merge + Per-Stack Verifier</text>
  <text x="276" y="85" font-size="8.7" fill="#e2e8f0">1. merge_programs / compile_unit_into</text>
  <text x="276" y="103" font-size="8.7" fill="#5eead4">2. Tracks each @stack(name) peak:</text>
  <text x="288" y="119" font-family="Consolas, monospace" font-size="8.1" fill="#7dd3fc">geom:    1120 / 4194304 B</text>
  <text x="288" y="135" font-family="Consolas, monospace" font-size="8.1" fill="#7dd3fc">scratch: clear @stack -&gt; 0 B</text>
  <text x="288" y="151" font-family="Consolas, monospace" font-size="8.1" fill="#7dd3fc">frame:   518416 / 8388608 B</text>
  <text x="276" y="172" font-size="8.6" fill="#fca5a5">3. Proofs: E_UNKNOWN_STACK,</text>
  <text x="288" y="187" font-size="8.6" fill="#fca5a5">E_STACK_OVF, E_STACK_CACHE_OVF</text>
  <text x="379" y="216" text-anchor="middle" font-size="8.4" font-weight="700" fill="#a7f3d0">files:3 • stacks:3 • locks:0</text>

  <line x1="498" y1="95" x2="532" y2="95" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#arr-ms)"/>
  <line x1="498" y1="185" x2="532" y2="185" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#arr-ms)"/>

  <!-- Right: Two outputs -->
  <rect x="536" y="42" width="208" height="88" rx="8" fill="#ffffff" stroke="#059669" stroke-width="1.6"/>
  <text x="640" y="62" text-anchor="middle" font-size="10.2" font-weight="700" fill="#065f46">stackc build -&gt; .exe</text>
  <text x="640" y="81" text-anchor="middle" font-family="Consolas, monospace" font-size="8.0" fill="#0f172a">nurbs_demo.exe</text>
  <text x="640" y="98" text-anchor="middle" font-size="8.2" fill="#334155">Combined optimized binary</text>
  <text x="640" y="114" text-anchor="middle" font-size="8.1" fill="#047857">Zero locks • O(1) stack wipe</text>

  <rect x="536" y="144" width="208" height="88" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.6"/>
  <text x="640" y="164" text-anchor="middle" font-size="10.2" font-weight="700" fill="#92400e">stackc build-lib -&gt; .sclib</text>
  <text x="640" y="183" text-anchor="middle" font-family="Consolas, monospace" font-size="8.0" fill="#78350f">custom/nurbs_kit.sclib</text>
  <text x="640" y="200" text-anchor="middle" font-size="8.2" fill="#78350f">Reusable export components</text>
  <text x="640" y="216" text-anchor="middle" font-size="8.1" fill="#b45309">Tree-shaken via @components</text>
</svg>"""


def svg_nurbs_tspline_compress() -> str:
    return """<svg viewBox="0 0 760 225" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="arr-nc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="756" height="221" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="380" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">NURBS / T-Spline Evaluation &amp; Procedural Compression Engine</text>

  <rect x="16" y="42" width="222" height="164" rx="8" fill="#ffffff" stroke="#0f766e" stroke-width="1.6"/>
  <text x="127" y="61" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0f766e">1. Quantized Control Cage</text>
  <text x="28" y="82" font-family="Consolas, monospace" font-size="8.1" fill="#0f172a">pack_q10(w_pos, -S, S)  -&gt; 30b</text>
  <text x="28" y="99" font-family="Consolas, monospace" font-size="8.1" fill="#0f172a">oct_encode(w_n) + pack_q16 -&gt; 32b</text>
  <text x="28" y="116" font-family="Consolas, monospace" font-size="8.1" fill="#0f172a">delta_encode / rle_encode streams</text>
  <text x="28" y="133" font-family="Consolas, monospace" font-size="8.1" fill="#0f172a">fbm2 / fbm3 + proc_palette_cos</text>
  <rect x="28" y="148" width="198" height="44" rx="5" fill="#ccfbf1" stroke="#14b8a6"/>
  <text x="127" y="167" text-anchor="middle" font-size="8.6" font-weight="700" fill="#134e4a">16 CPs + 32B params vs MBs mesh</text>
  <text x="127" y="182" text-anchor="middle" font-size="8.2" fill="#0f766e">1007x-1024x verified track ratio</text>

  <line x1="240" y1="124" x2="274" y2="124" stroke="#0f766e" stroke-width="2" marker-end="url(#arr-nc)"/>

  <rect x="278" y="42" width="224" height="164" rx="8" fill="#0f172a" stroke="#14b8a6" stroke-width="1.6"/>
  <text x="390" y="61" text-anchor="middle" font-size="10.4" font-weight="700" fill="#5eead4">2. Curved Surface Stdlib</text>
  <text x="290" y="83" font-family="Consolas, monospace" font-size="8.1" fill="#e2e8f0">std/nurbs:    basis_deg2/3,</text>
  <text x="290" y="98" font-family="Consolas, monospace" font-size="8.1" fill="#99f6e4">  eval_curve/tangent/patch_list</text>
  <text x="290" y="116" font-family="Consolas, monospace" font-size="8.1" fill="#e2e8f0">std/tspline:  surface_patch/normal,</text>
  <text x="290" y="131" font-family="Consolas, monospace" font-size="8.1" fill="#99f6e4">  subdiv_steps, pack_cp/unpack_pos</text>
  <text x="290" y="149" font-family="Consolas, monospace" font-size="8.1" fill="#e2e8f0">std/compress: quant/normal/delta/rle</text>
  <text x="290" y="167" font-family="Consolas, monospace" font-size="8.1" fill="#e2e8f0">std/engine3d: aabb/tri/pbr_ibl_lit</text>
  <text x="390" y="192" text-anchor="middle" font-size="8.3" fill="#fde68a">Exact rational circle arc_err = 0</text>

  <line x1="504" y1="124" x2="538" y2="124" stroke="#0f766e" stroke-width="2" marker-end="url(#arr-nc)"/>

  <rect x="542" y="42" width="202" height="164" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="643" y="61" text-anchor="middle" font-size="10.4" font-weight="700" fill="#065f46">3. Verified Runtime</text>
  <text x="554" y="85" font-size="8.5" fill="#064e3b">• output_nurbs3d.bmp (480x270)</text>
  <text x="554" y="104" font-size="8.5" fill="#064e3b">• nerr = 2.3e-5, qerr = 0.00195</text>
  <text x="554" y="123" font-size="8.5" fill="#064e3b">• zen_hoverkart 1280x720:</text>
  <text x="564" y="140" font-family="Consolas, monospace" font-size="8.2" fill="#047857">6 tracks at 10-13 ms/frame</text>
  <text x="554" y="161" font-size="8.5" fill="#064e3b">• Single-node WGSL shader</text>
  <text x="643" y="190" text-anchor="middle" font-size="8.5" font-weight="700" fill="#059669">CPU Cache-Fit + GPU Parallel</text>
</svg>"""
