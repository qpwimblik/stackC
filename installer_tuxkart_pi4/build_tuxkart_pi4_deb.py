#!/usr/bin/env python3
"""
Deterministic Debian `.deb` Package Builder for `TuxKartBoost-Pi4 v1.0.0`.
Matches `installer_pi400/build_pi400_debs.py`: GNU `ar`, `debian-binary`,
USTAR `control.tar.gz` + `data.tar.gz`, `root:root`, LF-only text/scripts,
accurate `md5sums` + `Installed-Size`, and 256x256 RGBA PNG kart/path-trace icon.
"""

import gzip
import hashlib
import io
import math
from pathlib import Path
import shutil
import struct
import tarfile
import time
from typing import List, Tuple
import zlib


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
SRC_DIR = SCRIPT_DIR / "tuxkartboost"
BUILD_TS = int(time.time())


def make_png_256() -> bytes:
    w, h = 256, 256
    buf = bytearray(w * h * 4)
    for y in range(h):
        t = y / (h - 1)
        bg_r = int(12 * (1 - t) + 20 * t)
        bg_g = int(24 * (1 - t) + 46 * t)
        bg_b = int(42 * (1 - t) + 64 * t)
        for x in range(w):
            dx = min(x, w - 1 - x)
            dy = min(y, h - 1 - y)
            if dx < 28 and dy < 28 and (28 - dx) ** 2 + (28 - dy) ** 2 > 28 * 28:
                continue
            on_edge = dx < 4 or dy < 4 or (dx < 32 and dy < 32 and (28 - dx) ** 2 + (28 - dy) ** 2 >= 24 * 24)
            idx = (y * w + x) * 4
            if on_edge:
                buf[idx:idx + 4] = bytes((245, 196, 67, 255))
            else:
                buf[idx:idx + 4] = bytes((bg_r, bg_g, bg_b, 255))

    def fill_rect(x0: int, y0: int, x1: int, y1: int, rgba: Tuple[int, int, int, int]) -> None:
        r, g, b, a = rgba
        for yy in range(max(0, y0), min(h, y1)):
            for xx in range(max(0, x0), min(w, x1)):
                i = (yy * w + xx) * 4
                buf[i:i + 4] = bytes((r, g, b, a))

    def fill_circle(cx: float, cy: float, rad: float, rgba: Tuple[int, int, int, int]) -> None:
        r, g, b, a = rgba
        r2 = rad * rad
        for yy in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 1)):
            for xx in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 1)):
                if (xx - cx) ** 2 + (yy - cy) ** 2 <= r2:
                    i = (yy * w + xx) * 4
                    buf[i:i + 4] = bytes((r, g, b, a))

    # Glowing path-traced sun sphere + light bounce rays + stylized kart silhouette
    fill_circle(182, 74, 34, (245, 196, 67, 255))
    fill_circle(182, 74, 22, (255, 240, 170, 255))
    for k in range(3):
        for s in range(0, 120):
            px = int(172 - s * (0.9 + k * 0.25))
            py = int(94 + s * (0.65 - k * 0.12))
            if 24 < px < 232 and 24 < py < 190:
                fill_rect(px, py, px + 3, py + 3, (110, 231, 183, 255))
    # Stylized racing kart body + wheels + checkered strip
    fill_rect(48, 138, 196, 176, (16, 185, 129, 255))
    fill_rect(78, 114, 152, 144, (56, 189, 248, 255))
    fill_circle(76, 182, 22, (20, 24, 32, 255))
    fill_circle(76, 182, 10, (245, 196, 67, 255))
    fill_circle(168, 182, 22, (20, 24, 32, 255))
    fill_circle(168, 182, 10, (245, 196, 67, 255))
    for i in range(8):
        col = (255, 255, 255, 255) if i % 2 == 0 else (15, 23, 42, 255)
        fill_rect(36 + i * 23, 214, 36 + (i + 1) * 23, 232, col)

    raw_rows = bytearray()
    for y in range(h):
        raw_rows.append(0)
        raw_rows.extend(buf[y * w * 4:(y + 1) * w * 4])

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw_rows), 9)) + chunk(b"IEND", b"")


def to_lf(data: bytes, is_text: bool) -> bytes:
    return data.replace(b"\r\n", b"\n") if is_text else data


def build_tar_gz(entries: List[Tuple[str, bytes, int, bool]]) -> bytes:
    raw_tar = io.BytesIO()
    seen_dirs = {"."}

    def add_dir(tf: tarfile.TarFile, dpath: str) -> None:
        parts = [p for p in dpath.strip("./").split("/") if p]
        cur = "."
        for p in parts:
            cur = f"{cur}/{p}"
            if cur not in seen_dirs:
                seen_dirs.add(cur)
                ti = tarfile.TarInfo(name=cur + "/")
                ti.type = tarfile.DIRTYPE
                ti.mode = 0o755
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = "root"
                ti.mtime = BUILD_TS
                tf.addfile(ti)

    with tarfile.open(fileobj=raw_tar, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        root_ti = tarfile.TarInfo(name="./")
        root_ti.type = tarfile.DIRTYPE
        root_ti.mode = 0o755
        root_ti.uid = root_ti.gid = 0
        root_ti.uname = root_ti.gname = "root"
        root_ti.mtime = BUILD_TS
        tf.addfile(root_ti)
        for rel, payload, mode, is_text in sorted(entries, key=lambda e: e[0]):
            norm_rel = "./" + rel.lstrip("./")
            parent = "/".join(norm_rel.split("/")[:-1])
            if parent:
                add_dir(tf, parent)
            clean = to_lf(payload, is_text)
            ti = tarfile.TarInfo(name=norm_rel)
            ti.type = tarfile.REGTYPE
            ti.mode = mode
            ti.size = len(clean)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = "root"
            ti.mtime = BUILD_TS
            tf.addfile(ti, io.BytesIO(clean))

    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=BUILD_TS) as gz:
        gz.write(raw_tar.getvalue())
    return out.getvalue()


def pack_deb_ar(control_tgz: bytes, data_tgz: bytes) -> bytes:
    buf = bytearray(b"!<arch>\n")
    for name, payload in [("debian-binary", b"2.0\n"), ("control.tar.gz", control_tgz), ("data.tar.gz", data_tgz)]:
        hdr = f"{name:<16}{BUILD_TS:<12}{'0':<6}{'0':<6}{'100644':<8}{len(payload):<10}`\n".encode("ascii")
        assert len(hdr) == 60
        buf.extend(hdr)
        buf.extend(payload)
        if len(payload) % 2 == 1:
            buf.append(0x0A)
    return bytes(buf)


def main() -> int:
    icon_bytes = make_png_256()
    (SCRIPT_DIR / "tuxkartboost_pi4_icon.png").write_bytes(icon_bytes)

    launcher_sh = b"#!/bin/bash\nexec python3 /opt/tuxkartboost-pi4/tuxkart_gui.py \"$@\"\n"
    desktop_entry = """[Desktop Entry]
Type=Application
Version=1.0
Name=TuxKartBoost-Pi4
GenericName=SuperTuxKart Pi 4 Optimizer
Comment=Max Settings, HyperPath-Lite Path Tracing, HyperTSR-Lite & ZCBF Thermal Governor for Pi 4 / Pi 400
Exec=/usr/bin/tuxkartboost-pi4 --gui
Icon=tuxkartboost-pi4
Terminal=false
Categories=Game;Utility;
Keywords=supertuxkart;pi4;pi400;pathtracing;shader;fps;
""".encode("utf-8")

    data_files: List[Tuple[str, bytes, int, bool]] = [
        ("opt/tuxkartboost-pi4/tuxkart_solver.py", (SRC_DIR / "tuxkart_solver.py").read_bytes(), 0o644, True),
        ("opt/tuxkartboost-pi4/tuxkart_shaders.py", (SRC_DIR / "tuxkart_shaders.py").read_bytes(), 0o644, True),
        ("opt/tuxkartboost-pi4/tuxkart_runtime.py", (SRC_DIR / "tuxkart_runtime.py").read_bytes(), 0o644, True),
        ("opt/tuxkartboost-pi4/tuxkart_gui.py", (SRC_DIR / "tuxkart_gui.py").read_bytes(), 0o755, True),
        ("opt/tuxkartboost-pi4/README_TUXKART_PI4.txt", (SCRIPT_DIR / "README_TUXKART_PI4.txt").read_bytes(), 0o644, True),
        ("usr/bin/tuxkartboost-pi4", launcher_sh, 0o755, True),
        ("usr/share/applications/tuxkartboost-pi4.desktop", desktop_entry, 0o644, True),
        ("usr/share/icons/hicolor/256x256/apps/tuxkartboost-pi4.png", icon_bytes, 0o644, False),
    ]

    normalized = []
    md5_lines = []
    total_kb = 0
    for rel, raw, mode, is_text in sorted(data_files, key=lambda x: x[0]):
        clean = to_lf(raw, is_text)
        normalized.append((rel, clean, mode, False))
        md5_lines.append(f"{hashlib.md5(clean).hexdigest()}  {rel.lstrip('./')}")
        total_kb += max(1, (len(clean) + 1023) // 1024)

    control_txt = "\n".join([
        "Package: tuxkartboost-pi4",
        "Version: 1.0.0",
        "Architecture: all",
        "Maintainer: stackC / TuxKartBoost-Pi4 Team <pi4@stackc.local>",
        f"Installed-Size: {total_kb}",
        "Section: games",
        "Priority: optional",
        "Depends: python3 (>= 3.8)",
        "Recommends: python3-tk, supertuxkart, mesa-utils, vulkan-tools",
        "Homepage: https://github.com/qpwimblik/stackC",
        "Description: SuperTuxKart Max Settings & HyperPath-Lite Path Tracing for Pi 4/400",
        " Conflict-free HyperSAT + BalTrit64 optimizer, HyperPath-Lite multi-bounce",
        " GLSL ES 3.10 screen-space path tracing overlay, HyperTSR-Lite CAS upscaling,",
        " E-Graph GLSL rewriter, Morton23 3D SH9 probes, QD=6 pre-warmer, and ZCBF",
        " thermal barrier governor for Raspberry Pi 4 and Pi 400.",
    ]) + "\n"

    postinst_sh = """#!/bin/bash
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
SRC="/usr/share/applications/tuxkartboost-pi4.desktop"
if [ -f "$SRC" ]; then
    for UHOME in /home/*; do
        if [ -d "$UHOME/Desktop" ]; then
            cp -f "$SRC" "$UHOME/Desktop/tuxkartboost-pi4.desktop"
            chmod 0755 "$UHOME/Desktop/tuxkartboost-pi4.desktop"
            OWNER=$(stat -c '%U:%G' "$UHOME")
            chown "$OWNER" "$UHOME/Desktop/tuxkartboost-pi4.desktop" 2>/dev/null || true
        fi
    done
fi
echo "TuxKartBoost-Pi4 v1.0.0 installed. Run: tuxkartboost-pi4 --gui"
exit 0
"""
    prerm_sh = """#!/bin/bash
set -e
if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
    for UHOME in /home/*; do
        rm -f "$UHOME/Desktop/tuxkartboost-pi4.desktop" || true
    done
fi
exit 0
"""

    control_entries = [
        ("control", control_txt.encode("utf-8"), 0o644, True),
        ("md5sums", ("\n".join(md5_lines) + "\n").encode("utf-8"), 0o644, True),
        ("postinst", postinst_sh.encode("utf-8"), 0o755, True),
        ("prerm", prerm_sh.encode("utf-8"), 0o755, True),
    ]
    deb_bytes = pack_deb_ar(build_tar_gz(control_entries), build_tar_gz(normalized))
    deb_name = "tuxkartboost-pi4_1.0.0_all.deb"
    out_local = SCRIPT_DIR / deb_name
    out_root = ROOT_DIR / deb_name
    out_local.write_bytes(deb_bytes)
    shutil.copy2(out_local, out_root)
    print(f"DEB_BUILD_OK|pkg={deb_name}|bytes={len(deb_bytes)}|installed_kb={total_kb}|sha256={hashlib.sha256(deb_bytes).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
