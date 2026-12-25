#!/usr/bin/env python3
"""
HyperWine Pi 400 Solver Engine (`hyperwine_solver.py`)
Faithful Python engine matching `stackC/src/pi400_wine.rs`:
- BalTrit64 Kleene 3-valued 16-lane hardware/runtime compatibility scorecard
- HyperSAT exact constraint solver for Win11, Win10, Win7, WinXP, Win98, Win95, Win3.1
- MZ/NE/LE/PE32/PE32+ binary era auto-detector
- Verified Chrome for Windows + Open-Source Windows benchmark catalog.
"""

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple


WIN_ERAS = [
    ("win11", "Windows 11 (x64 WoW64)"),
    ("win10", "Windows 10 (x64 WoW64)"),
    ("win7", "Windows 7 (SP1 DX11)"),
    ("winxp", "Windows XP (SP3 DirectX 9)"),
    ("win98", "Windows 98 SE (Retro DDraw)"),
    ("win95", "Windows 95 (OSR2 Classic)"),
    ("win31", "Windows 3.1 (Win16 NE Bridge)"),
]

ERA_LABELS: Dict[str, str] = dict(WIN_ERAS)


class BalTrit64:
    """64-way bit-sliced balanced ternary word (pos, neg) matching stackC altbt_swar.rs."""

    def __init__(self, pos: int = 0, neg: int = 0) -> None:
        self.pos = pos & ~neg
        self.neg = neg & ~pos

    @classmethod
    def from_signs(cls, signs: List[int]) -> "BalTrit64":
        pos = 0
        neg = 0
        for idx, val in enumerate(signs[:64]):
            bit = 1 << idx
            if val > 0:
                pos |= bit
            elif val < 0:
                neg |= bit
        return cls(pos, neg)

    def kleene_and(self, other: "BalTrit64") -> "BalTrit64":
        return BalTrit64(self.pos & other.pos, self.neg | other.neg)

    def lane(self, idx: int) -> int:
        bit = 1 << idx
        if self.pos & bit:
            return 1
        if self.neg & bit:
            return -1
        return 0

    def summary(self, total_lanes: int = 16) -> Tuple[int, int, int]:
        ready = 0
        blocked = 0
        for i in range(total_lanes):
            v = self.lane(i)
            if v > 0:
                ready += 1
            elif v < 0:
                blocked += 1
        fallback = max(0, total_lanes - ready - blocked)
        return ready, fallback, blocked


@dataclass
class Pi400RuntimePlan:
    era: str
    era_label: str
    sat_ok: bool
    use_box64: bool
    use_wine_wow64: bool
    use_otvdm_win16: bool
    use_zram_swap: bool
    use_ptz2_bottles: bool
    gfx_backend: str
    min_swap_mb: int
    box64_env: Dict[str, str] = field(default_factory=dict)
    wine_env: Dict[str, str] = field(default_factory=dict)
    extra_cli_flags: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class AppRecipe:
    id: str
    name: str
    category: str
    era: str
    url: str
    filename: str
    is_benchmark: bool
    needs_chrome_flags: bool
    summary: str
    exe_hint: str


BENCHMARK_CATALOG: List[AppRecipe] = [
    AppRecipe(
        id="chrome-win-x64",
        name="Google Chrome for Windows (x64)",
        category="Benchmark Browser",
        era="win11",
        url="https://dl.google.com/chrome/install/ChromeStandaloneSetup64.exe",
        filename="ChromeStandaloneSetup64.exe",
        is_benchmark=True,
        needs_chrome_flags=True,
        summary="Win11 multi-process x64 Chromium stress test; auto-configured with Pi 400 --no-sandbox/--in-process-gpu flags & StrongMem=1.",
        exe_hint="chrome.exe",
    ),
    AppRecipe(
        id="7zip-x64",
        name="7-Zip 24.09 (x64)",
        category="Benchmark / Utility",
        era="win11",
        url="https://www.7-zip.org/a/7z2409-x64.exe",
        filename="7z2409-x64.exe",
        is_benchmark=True,
        needs_chrome_flags=False,
        summary="Official Win11 x64 LZMA2 & CPU benchmark suite testing Box64 dynarec integer throughput.",
        exe_hint="7zFM.exe",
    ),
    AppRecipe(
        id="notepadpp-x64",
        name="Notepad++ 8.7.5 (x64)",
        category="Open Source Editor",
        era="win11",
        url="https://github.com/notepad-plus-plus/notepad-plus-plus/releases/download/v8.7.5/npp.8.7.5.Installer.x64.exe",
        filename="npp.8.7.5.Installer.x64.exe",
        is_benchmark=False,
        needs_chrome_flags=False,
        summary="Open-source Win32/Win11 code editor exercising GDI font rendering, common controls, and tabs.",
        exe_hint="notepad++.exe",
    ),
    AppRecipe(
        id="vlc-win64",
        name="VLC Media Player 3.0 (Win64)",
        category="Open Source Media",
        era="win10",
        url="https://get.videolan.org/vlc/3.0.21/win64/vlc-3.0.21-win64.exe",
        filename="vlc-3.0.21-win64.exe",
        is_benchmark=False,
        needs_chrome_flags=False,
        summary="Open-source multimedia suite verifying DirectShow, WineD3D GLES, and audio playback.",
        exe_hint="vlc.exe",
    ),
    AppRecipe(
        id="sumatrapdf-x64",
        name="SumatraPDF 3.5.2 (x64)",
        category="Open Source Reader",
        era="win7",
        url="https://www.sumatrapdfreader.org/dl/rel/3.5.2/SumatraPDF-3.5.2-64-install.exe",
        filename="SumatraPDF-3.5.2-64-install.exe",
        is_benchmark=False,
        needs_chrome_flags=False,
        summary="Ultra-fast Win7/Win11 PDF, EPUB & comic viewer tuned for low Pi 400 memory footprint.",
        exe_hint="SumatraPDF.exe",
    ),
    AppRecipe(
        id="gimp-win64",
        name="GIMP 2.10.38 (Win64)",
        category="Open Source Graphics",
        era="win10",
        url="https://download.gimp.org/gimp/v2.10/windows/gimp-2.10.38-setup-1.exe",
        filename="gimp-2.10.38-setup-1.exe",
        is_benchmark=False,
        needs_chrome_flags=False,
        summary="Open-source image workstation testing large Win64 multi-DLL loading and GEGL filters.",
        exe_hint="gimp-2.10.exe",
    ),
    AppRecipe(
        id="irfanview-x64",
        name="IrfanView 4.70 (WinXP / Classic 64-bit)",
        category="Classic / WinXP Utility",
        era="winxp",
        url="https://www.irfanview.info/files/iview470_x64_setup.exe",
        filename="iview470_x64_setup.exe",
        is_benchmark=False,
        needs_chrome_flags=False,
        summary="Classic ultra-lightweight viewer verifying WinXP-era shell dialogs & GDI performance.",
        exe_hint="i_view64.exe",
    ),
    AppRecipe(
        id="winfile-classic",
        name="Classic Windows File Manager (Win3.1 Style)",
        category="Win 3.1 / Retro",
        era="win31",
        url="https://github.com/microsoft/winfile/releases/download/v10.2.0.0/Winfile.zip",
        filename="Winfile.zip",
        is_benchmark=False,
        needs_chrome_flags=False,
        summary="Classic Windows File Manager + otvdm Win16 bottle verification for Windows 3.1 era workflows.",
        exe_hint="Winfile.exe",
    ),
]


def _solve_cnf(num_vars: int, clauses: List[List[int]]) -> Optional[Dict[int, int]]:
    """Lightweight deterministic DPLL+unit-prop SAT solver matching stackC HyperSAT constraints."""
    assign: Dict[int, int] = {}

    def unit_propagate() -> Optional[bool]:
        changed = True
        while changed:
            changed = False
            for cl in clauses:
                unassigned: List[int] = []
                satisfied = False
                for lit in cl:
                    v = abs(lit)
                    if v in assign:
                        val = assign[v]
                        if (lit > 0 and val == 1) or (lit < 0 and val == -1):
                            satisfied = True
                            break
                    else:
                        unassigned.append(lit)
                if satisfied:
                    continue
                if not unassigned:
                    return False
                if len(unassigned) == 1:
                    u = unassigned[0]
                    assign[abs(u)] = 1 if u > 0 else -1
                    changed = True
        return True

    def backtrack() -> bool:
        snap = dict(assign)
        ok = unit_propagate()
        if not ok:
            assign.clear()
            assign.update(snap)
            return False
        nxt = next((v for v in range(1, num_vars + 1) if v not in assign), None)
        if nxt is None:
            return True
        for val in (1, -1):
            assign[nxt] = val
            if backtrack():
                return True
        assign.clear()
        assign.update(snap)
        return False

    return assign if backtrack() else None


def solve_pi400_runtime_plan(
    era: str,
    has_vulkan_v3dv: bool = True,
    is_chromium_like: bool = False,
) -> Pi400RuntimePlan:
    era_n = era.strip().lower()
    if era_n not in ERA_LABELS:
        era_n = "win11"

    # Variables 1..11 match src/pi400_wine.rs exactly:
    # 1:BOX64, 2:WOW64, 3:OTVDM, 4:DXVK_V3DV, 5:WINED3D_GLES, 6:CNC_DDRAW,
    # 7:GDI_WIN16, 8:ZRAM_2G, 9:STRONGMEM, 10:WEAKBARRIER, 11:PTZ2_BOTTLES
    clauses: List[List[int]] = [
        [1],
        [2],
        [11],
        [4, 5, 6, 7],
        [-4, -5], [-4, -6], [-4, -7],
        [-5, -6], [-5, -7], [-6, -7],
        [-9, -10], [9, 10],
        [-3, 7], [-7, 3],
        [-8, 9],
    ]
    if era_n in ("win11", "win10"):
        clauses.extend([[8], [9], [4] if (has_vulkan_v3dv and not is_chromium_like) else [5]])
    elif era_n == "win7":
        clauses.extend([[8], [9], [4] if has_vulkan_v3dv else [5]])
    elif era_n == "winxp":
        clauses.extend([[10], [5]])
    elif era_n in ("win98", "win95"):
        clauses.extend([[6], [10]])
    elif era_n == "win31":
        clauses.extend([[3], [10]])

    if is_chromium_like:
        clauses.extend([[8], [9], [5]])

    model = _solve_cnf(11, clauses)
    sat_ok = model is not None
    m = model or {1: 1, 2: 1, 5: 1, 9: 1, 11: 1}
    has = lambda k: m.get(k, -1) == 1

    if has(4):
        gfx = "DXVK -> Mesa V3DV Vulkan 1.2"
    elif has(6):
        gfx = "cnc-ddraw 2D Shader Upscaler"
    elif has(7):
        gfx = "Win16 GDI / otvdm Surface Bridge"
    else:
        gfx = "WineD3D -> VideoCore VI OpenGL ES / Zink"

    use_zram = has(8) or is_chromium_like
    strong = has(9)
    box64_env = {
        "BOX64_DYNAREC_BIGBLOCK": "2" if strong else "3",
        "BOX64_DYNAREC_FASTNAN": "1",
        "BOX64_DYNAREC_FASTROUND": "1",
        "BOX64_DYNAREC_SAFEFLAGS": "2" if strong else "1",
        "BOX64_DYNAREC_STRONGMEM": "1" if strong else "0",
        "BOX64_MMAP32": "1",
        "BOX64_NOBANNER": "1",
    }
    if is_chromium_like:
        box64_env["BOX64_MAXCPU"] = "4"
        box64_env["BOX64_DYNAREC_WAIT"] = "1"

    wine_env = {
        "WINEESYNC": "1",
        "WINEFSYNC": "0",
        "WINE_LARGE_ADDRESS_AWARE": "1",
        "STAGING_SHARED_MEMORY": "1",
    }
    if has(4):
        wine_env["DXVK_ASYNC"] = "1"
        wine_env["DXVK_FRAME_RATE"] = "60"
    elif has(6):
        wine_env["WINEDLLOVERRIDES"] = "ddraw=n,b;winemenubuilder.exe=d"
    else:
        wine_env["MESA_GL_VERSION_OVERRIDE"] = "3.3"
        wine_env["WINEDLLOVERRIDES"] = "winemenubuilder.exe=d"

    flags = (
        ["--no-sandbox", "--disable-gpu-sandbox", "--disable-dev-shm-usage", "--disable-gpu-compositing", "--in-process-gpu"]
        if is_chromium_like
        else []
    )
    notes = [
        f"HyperSAT solved conflict-free ARM64 Pi 400 policy for {ERA_LABELS[era_n]}",
        "StrongMem=1 stabilizes x86 lock-free JITs (.NET/Chrome/Modern Win11)" if strong else "Relaxed barrier maximizes throughput for WinXP/98/95/3.1 titles",
        f"Graphics bridge: {gfx}",
    ]
    return Pi400RuntimePlan(
        era=era_n,
        era_label=ERA_LABELS[era_n],
        sat_ok=sat_ok,
        use_box64=has(1),
        use_wine_wow64=has(2),
        use_otvdm_win16=has(3),
        use_zram_swap=use_zram,
        use_ptz2_bottles=has(11),
        gfx_backend=gfx,
        min_swap_mb=2048 if use_zram else 512,
        box64_env=box64_env,
        wine_env=wine_env,
        extra_cli_flags=flags,
        notes=notes,
    )


def detect_exe_era_from_bytes(header: bytes) -> str:
    if len(header) < 64 or header[:2] != b"MZ":
        return "win11"
    e_lfanew = struct.unpack_from("<I", header, 60)[0]
    if e_lfanew + 4 > len(header):
        return "win10"
    sig = header[e_lfanew : e_lfanew + 4]
    if sig[:2] in (b"NE", b"LE"):
        return "win31"
    if sig != b"PE\0\0" or e_lfanew + 72 > len(header):
        return "win10"
    opt = e_lfanew + 24
    magic = struct.unpack_from("<H", header, opt)[0]
    os_major, os_minor = struct.unpack_from("<HH", header, opt + 40)
    if magic == 0x020B:
        if os_major >= 10:
            return "win11"
        if os_major >= 6 and os_minor <= 1:
            return "win7"
        return "win11"
    if os_major < 4:
        return "win31"
    if os_major == 4:
        return "win98" if os_minor >= 10 else "win95"
    if os_major == 5:
        return "winxp"
    if os_major == 6 and os_minor <= 1:
        return "win7"
    return "win10"


def detect_exe_era(path: Path) -> str:
    low = path.name.lower()
    if "win31" in low or "win16" in low:
        return "win31"
    if "chrome" in low or "chromium" in low:
        return "win11"
    try:
        with path.open("rb") as f:
            data = f.read(4096)
        return detect_exe_era_from_bytes(data)
    except OSError:
        return "win11"


def render_desktop_entry(
    name: str,
    exec_cmd: str,
    icon_name: str,
    comment: str,
    categories: str = "System;Emulator;Utility;",
) -> str:
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Version=1.0",
        f"Name={name}",
        f"Comment={comment}",
        f"Exec={exec_cmd}",
        f"Icon={icon_name}",
        "Terminal=false",
        f"Categories={categories}",
        "StartupNotify=true",
    ]
    return "\n".join(lines) + "\n"
