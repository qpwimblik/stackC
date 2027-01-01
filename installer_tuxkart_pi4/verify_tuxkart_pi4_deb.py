#!/usr/bin/env python3
"""
Strict Debian `.deb` Binary Verifier & Self-Test Runner for `tuxkartboost-pi4_1.0.0_all.deb`.
"""

import hashlib
import io
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tarfile
from typing import Dict, Tuple


ROOT_DIR = Path(r"C:\Users\qpwim\.gemini\antigravity\scratch\stackC")
DEB_PATH = ROOT_DIR / "tuxkartboost-pi4_1.0.0_all.deb"


def parse_ar(raw: bytes) -> Dict[str, bytes]:
    if not raw.startswith(b"!<arch>\n"):
        raise AssertionError("Missing GNU ar magic")
    off = 8
    members: Dict[str, bytes] = {}
    while off < len(raw):
        hdr = raw[off:off + 60]
        if len(hdr) != 60 or hdr[58:60] != b"`\n":
            raise AssertionError(f"Corrupt ar header at {off}")
        name = hdr[:16].decode("ascii").strip().rstrip("/")
        size = int(hdr[48:58].decode("ascii").strip())
        off += 60
        payload = raw[off:off + size]
        if len(payload) != size:
            raise AssertionError(f"Truncated member {name}")
        members[name] = payload
        off += size + (size % 2)
    return members


def main() -> int:
    assert DEB_PATH.is_file(), f"Missing {DEB_PATH}"
    members = parse_ar(DEB_PATH.read_bytes())
    assert list(members.keys()) == ["debian-binary", "control.tar.gz", "data.tar.gz"]
    assert members["debian-binary"] == b"2.0\n"

    ctrl: Dict[str, Tuple[bytes, int]] = {}
    with tarfile.open(fileobj=io.BytesIO(members["control.tar.gz"]), mode="r:gz") as ctf:
        for ti in ctf.getmembers():
            assert ti.uid == 0 and ti.gid == 0
            if ti.isfile():
                ctrl[ti.name.lstrip("./")] = (ctf.extractfile(ti).read(), ti.mode & 0o777)

    for req in ("control", "md5sums", "postinst", "prerm"):
        assert req in ctrl
        assert b"\r\n" not in ctrl[req][0], f"CRLF in DEBIAN/{req}"
        if req in ("postinst", "prerm"):
            assert ctrl[req][1] == 0o755

    expected_md5 = {}
    for line in ctrl["md5sums"][0].decode("utf-8").splitlines():
        if line.strip():
            h, p = line.split("  ", 1)
            expected_md5[p] = h

    tmp = ROOT_DIR / "target" / "deb_verify_tuxkart_pi4"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        actual_md5 = {}
        with tarfile.open(fileobj=io.BytesIO(members["data.tar.gz"]), mode="r:gz") as dtf:
            for ti in dtf.getmembers():
                assert ti.uid == 0 and ti.gid == 0
                if not ti.isfile():
                    continue
                rel = ti.name.lstrip("./")
                payload = dtf.extractfile(ti).read()
                mode = ti.mode & 0o777
                if rel.startswith("usr/bin/"):
                    assert mode == 0o755, f"Expected 0755 on {rel}"
                if rel.endswith((".py", ".desktop", ".txt")) or rel.startswith("usr/bin/"):
                    assert b"\r\n" not in payload, f"CRLF in {rel}"
                actual_md5[rel] = hashlib.md5(payload).hexdigest()
                dst = tmp / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(payload)

        assert actual_md5 == expected_md5, "md5sums mismatch"
        for pyf in tmp.rglob("*.py"):
            py_compile.compile(str(pyf), doraise=True)
        res = subprocess.run(
            [sys.executable, str(tmp / "opt" / "tuxkartboost-pi4" / "tuxkart_gui.py"), "--self-test"],
            capture_output=True, text=True, check=True,
        )
        print(f"DEB_STRUCTURE_OK|{DEB_PATH.name}|files={len(actual_md5)}|md5sums=100%|lf_only=true")
        print(res.stdout.strip())
        print("TUXKART_PI4_DEB_VERIFIED_OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
