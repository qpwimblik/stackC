#!/usr/bin/env python3
"""
Strict Debian `.deb` Binary Verifier & Headless Self-Test Runner (`verify_pi400_debs.py`).
Verifies both `hyperwine-pi400_2.0.0_all.deb` and `hyperdos4-pi400_2.0.0_all.deb`:
1. Parses GNU `ar` archive members (`debian-binary`, `control.tar.gz`, `data.tar.gz`)
2. Verifies 100% `DEBIAN/md5sums` parity against extracted `data.tar.gz` files
3. Verifies zero `\r\n` (CRLF) in every script, `.desktop`, XML, Python, and control file
4. Verifies `0755` executable modes on `/usr/bin/*`, `postinst`, `prerm`
5. Runs `py_compile` + `--self-test` on extracted modules cleanly, then deletes temp folder.
"""

import hashlib
import io
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tarfile
from typing import Dict, Tuple


ROOT_DIR = Path(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC")
DEBS = [
    ("hyperwine-pi400_2.0.0_all.deb", "opt/hyperwine-pi400/hyperwine_gui.py"),
    ("hyperdos4-pi400_2.0.0_all.deb", "opt/hyperdos4-pi400/hyperdos4_pi400.py"),
]


def parse_ar(raw: bytes) -> Dict[str, bytes]:
    if not raw.startswith(b"!<arch>\n"):
        raise AssertionError("Missing GNU ar magic !<arch>\\n")
    off = 8
    members: Dict[str, bytes] = {}
    while off < len(raw):
        hdr = raw[off:off + 60]
        if len(hdr) != 60 or hdr[58:60] != b"`\n":
            raise AssertionError(f"Corrupt ar member header at offset {off}")
        name = hdr[:16].decode("ascii").strip().rstrip("/")
        size = int(hdr[48:58].decode("ascii").strip())
        off += 60
        payload = raw[off:off + size]
        if len(payload) != size:
            raise AssertionError(f"Truncated ar member {name}")
        members[name] = payload
        off += size + (size % 2)
    return members


def verify_single_deb(deb_path: Path, entry_script_rel: str) -> None:
    if not deb_path.exists():
        raise AssertionError(f"Missing deb: {deb_path}")
    members = parse_ar(deb_path.read_bytes())
    assert list(members.keys()) == ["debian-binary", "control.tar.gz", "data.tar.gz"], f"Bad member order: {list(members.keys())}"
    assert members["debian-binary"] == b"2.0\n", "Bad debian-binary"

    ctrl_files: Dict[str, Tuple[bytes, int]] = {}
    with tarfile.open(fileobj=io.BytesIO(members["control.tar.gz"]), mode="r:gz") as ctf:
        for ti in ctf.getmembers():
            assert ti.uid == 0 and ti.gid == 0, f"Expected root:root on {ti.name}"
            if ti.isfile():
                ctrl_files[ti.name.lstrip("./")] = (ctf.extractfile(ti).read(), ti.mode & 0o777)

    for req in ("control", "md5sums", "postinst", "prerm"):
        assert req in ctrl_files, f"Missing DEBIAN/{req}"
        raw_c, mode = ctrl_files[req]
        assert b"\r\n" not in raw_c, f"CRLF detected in DEBIAN/{req}"
        if req in ("postinst", "prerm"):
            assert mode == 0o755, f"Expected 0755 on {req}, got {oct(mode)}"

    expected_md5: Dict[str, str] = {}
    for line in ctrl_files["md5sums"][0].decode("utf-8").splitlines():
        if line.strip():
            h, p = line.split("  ", 1)
            expected_md5[p] = h

    tmp = ROOT_DIR / "target" / f"deb_verify_{deb_path.stem}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        actual_md5: Dict[str, str] = {}
        with tarfile.open(fileobj=io.BytesIO(members["data.tar.gz"]), mode="r:gz") as dtf:
            for ti in dtf.getmembers():
                assert ti.uid == 0 and ti.gid == 0, f"Expected root:root on {ti.name}"
                if not ti.isfile():
                    continue
                rel = ti.name.lstrip("./")
                payload = dtf.extractfile(ti).read()
                mode = ti.mode & 0o777
                if rel.startswith("usr/bin/"):
                    assert mode == 0o755, f"Expected 0755 on {rel}, got {oct(mode)}"
                if rel.endswith((".py", ".desktop", ".xml", ".txt", ".rs")) or rel.startswith("usr/bin/"):
                    assert b"\r\n" not in payload, f"CRLF detected in {rel}"
                actual_md5[rel] = hashlib.md5(payload).hexdigest()
                dst = tmp / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(payload)

        assert actual_md5 == expected_md5, f"md5sums mismatch in {deb_path.name}"
        print(f"DEB_STRUCTURE_OK|{deb_path.name}|files={len(actual_md5)}|md5sums=100%|lf_only=true")

        # Bytecode compile every Python file & run headless --self-test
        for pyf in tmp.rglob("*.py"):
            py_compile.compile(str(pyf), doraise=True)
        entry_py = tmp / entry_script_rel
        res = subprocess.run([sys.executable, str(entry_py), "--self-test"], capture_output=True, text=True, check=True)
        print(res.stdout.strip())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    for deb_name, entry in DEBS:
        verify_single_deb(ROOT_DIR / deb_name, entry)
    print("ALL_PI400_DEBS_VERIFIED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
