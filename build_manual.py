"""Build script for the stackC Language Specification & AI Programming Manual (HTML + PDF)."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sections.chapters_1_to_4 import (
    render_ch1,
    render_ch2,
    render_ch3,
    render_ch4,
    render_cover_and_toc,
)
from sections.chapters_5_to_8 import render_ch5, render_ch6, render_ch7, render_ch8
from sections.chapters_9_to_12 import render_ch9, render_ch10, render_ch11, render_ch12
from sections.chapters_13_to_14 import render_ch13, render_ch14
from sections.chapters_15_to_18 import render_ch15, render_ch16, render_ch17, render_ch18
from sections.styles_and_svgs import CSS

HTML_PATH = ROOT / "stackC_AI_Manual.html"
PDF_PATH = ROOT / "stackC_AI_Manual.pdf"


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


def verify_bundled_examples() -> int:
    examples_dir = ROOT / "examples"
    stackc_exe = ROOT / "stackc.exe"
    if not stackc_exe.exists():
        raise FileNotFoundError(f"Native compiler executable not found: {stackc_exe}")
    checked = 0
    for sc in sorted(examples_dir.glob("*.sc")):
        if sc.name.startswith("06_"):
            continue
        proc = subprocess.run([str(stackc_exe), "check", str(sc), "--diag=line"], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Example {sc.name} failed stackc.exe verification: {proc.stdout}\n{proc.stderr}")
        checked += 1
    nurbs_dir = examples_dir / "nurbs_engine"
    if nurbs_dir.exists():
        multi_cmd = [
            str(stackc_exe),
            "check",
            str(nurbs_dir / "main.sc"),
            str(nurbs_dir / "nurbs_scene.rc"),
            str(nurbs_dir / "renderer3d.rc"),
            "--diag=line",
        ]
        proc = subprocess.run(multi_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Multi-file nurbs_engine failed verification: {proc.stdout}\n{proc.stderr}")
        checked += 1
    return checked


def find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Neither Chrome nor Edge was found for headless PDF printing.")


def count_pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    matches = re.findall(rb"/Type\s*/Page(?![a-zA-Z])", data)
    return len(matches)


def main() -> int:
    verified_count = verify_bundled_examples()
    print(f"Verified {verified_count} runnable stackC examples against compiler.")

    body_parts = [
        render_cover_and_toc(),
        render_ch1(),
        render_ch2(),
        render_ch3(),
        render_ch4(),
        render_ch5(),
        render_ch6(),
        render_ch7(),
        render_ch8(),
        render_ch9(),
        render_ch10(),
        render_ch11(),
        render_ch12(),
        render_ch13(),
        render_ch14(),
        render_ch15(),
        render_ch16(),
        render_ch17(),
        render_ch18(),
    ]
    full_html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8" />\n'
        "<title>stackC v3.0 Language Specification &amp; AI Programming Manual</title>\n"
        f"<style>{CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        + "\n".join(body_parts)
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
    profile_dir = ROOT / "_chrome_pdf_profile"
    if profile_dir.exists():
        shutil.rmtree(profile_dir, ignore_errors=True)
    profile_dir.mkdir(parents=True, exist_ok=True)

    file_uri = HTML_PATH.as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--user-data-dir={profile_dir}",
        f"--print-to-pdf={PDF_PATH}",
        file_uri,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not PDF_PATH.exists():
            print("Browser stdout:", proc.stdout)
            print("Browser stderr:", proc.stderr)
            raise RuntimeError(f"PDF print failed with code {proc.returncode}")
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)

    pdf_size = PDF_PATH.stat().st_size
    pages = count_pdf_pages(PDF_PATH)
    print(f"Wrote PDF: {PDF_PATH} ({pdf_size} bytes, {pages} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
