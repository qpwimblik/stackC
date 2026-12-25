"""Build script for 'Why stackC Is Optimal for AI Programming' Human Guide (HTML + PDF)."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from guide_sections.guide_styles import CSS
from guide_sections.part1_chapters_1_to_3 import (
    render_guide_cover_and_toc,
    render_h_ch1,
    render_h_ch2,
    render_h_ch3,
)
from guide_sections.part2_chapters_4_to_6 import render_h_ch4, render_h_ch5, render_h_ch6
from guide_sections.part3_chapters_7_to_10 import (
    render_h_ch10,
    render_h_ch7,
    render_h_ch8,
    render_h_ch9,
)

HTML_PATH = ROOT / "stackC_Why_Optimal_For_AI_Guide.html"
PDF_PATH = ROOT / "stackC_Why_Optimal_For_AI_Guide.pdf"


def validate_svgs(html_text: str) -> int:
    svgs = re.findall(r"<svg\b.*?</svg>", html_text, flags=re.DOTALL)
    for idx, svg in enumerate(svgs, start=1):
        try:
            ET.fromstring(svg)
        except ET.ParseError as exc:
            raise RuntimeError(f"Invalid XML in SVG #{idx}: {exc}") from exc
    return len(svgs)


def validate_code_line_widths(html_text: str) -> list[str]:
    warnings: list[str] = []
    blocks = re.findall(r'<pre class="code-pre"><code>(.*?)</code></pre>', html_text, flags=re.DOTALL)
    for b_idx, raw in enumerate(blocks, start=1):
        plain = re.sub(r"<[^>]+>", "", raw)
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
    raise FileNotFoundError("Neither Chrome nor Edge was found for headless PDF printing.")


def count_pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", data))


def main() -> int:
    parts = [
        render_guide_cover_and_toc(),
        render_h_ch1(),
        render_h_ch2(),
        render_h_ch3(),
        render_h_ch4(),
        render_h_ch5(),
        render_h_ch6(),
        render_h_ch7(),
        render_h_ch8(),
        render_h_ch9(),
        render_h_ch10(),
    ]
    full_html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8" />\n'
        "<title>Why stackC Is Optimal for AI Programming</title>\n"
        f"<style>{CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        + "\n".join(parts)
        + "\n</body>\n</html>\n"
    )

    svg_count = validate_svgs(full_html)
    print(f"Validated {svg_count} inline SVG diagrams (XML clean).")

    width_warnings = validate_code_line_widths(full_html)
    if width_warnings:
        print(f"Line-width notes ({len(width_warnings)} wrapped lines >95 chars):")
        for w in width_warnings[:5]:
            print("  ", w)
    else:
        print("All code lines <= 95 chars (no horizontal clipping risk).")

    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"Wrote HTML: {HTML_PATH} ({HTML_PATH.stat().st_size} bytes)")

    browser = find_browser()
    profile_dir = ROOT / "_chrome_guide_profile"
    if profile_dir.exists():
        shutil.rmtree(profile_dir, ignore_errors=True)
    profile_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--user-data-dir={profile_dir}",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not PDF_PATH.exists():
            print("Browser stdout:", proc.stdout)
            print("Browser stderr:", proc.stderr)
            raise RuntimeError(f"PDF print failed with code {proc.returncode}")
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)

    pages = count_pdf_pages(PDF_PATH)
    print(f"Wrote PDF: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes, {pages} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
