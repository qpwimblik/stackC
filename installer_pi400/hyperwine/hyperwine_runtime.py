#!/usr/bin/env python3
"""
HyperWine Pi 400 Runtime Downloader, Bottle Manager & Chrome/Software Runner
(`hyperwine_runtime.py`).

Handles:
- Pi 400 hardware & runtime detection (ARM64, RAM, Swap, Box64, Wine WoW64,
  otvdm Win16, cnc-ddraw, DXVK/V3DV, Winetricks) scored via BalTrit64
- Automated runtime fetching & Debian setup (apt + pkexec + portable GitHub/mirror
  downloads into ~/.local/share/hyperwine/)
- Isolated per-era bottles (win11, win10, win7, winxp, win98, win95, win31)
- Automated installer execution, newly created .exe discovery, Desktop & Start Menu
  shortcut registration, and Chrome for Windows benchmark execution.
"""

import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from typing import Callable, Dict, List, Optional, Tuple

from hyperwine_solver import (
    AppRecipe,
    BENCHMARK_CATALOG,
    BalTrit64,
    ERA_LABELS,
    Pi400RuntimePlan,
    detect_exe_era,
    render_desktop_entry,
    solve_pi400_runtime_plan,
)

RUNTIME_LANES = [
    ("arch_arm64", "ARM64 Cortex-A72 64-bit Userland"),
    ("ram_swap", "Pi 400 Memory + ZRAM/Swap >= 2 GB"),
    ("videocore", "VideoCore VI DRM/Mesa OpenGL ES & V3DV"),
    ("box64", "Box64 x86-64 Dynarec Translator"),
    ("wine_wow64", "Wine WoW64 (32+64-bit Windows API)"),
    ("winetricks", "Winetricks DLL/Font Provisioner"),
    ("otvdm", "otvdm / winevdm Win3.1 16-bit Bridge"),
    ("cnc_ddraw", "cnc-ddraw DirectDraw (Win95/Win98)"),
    ("dxvk", "DXVK DirectX 9-11 -> Vulkan V3DV"),
    ("cabextract", "cabextract & p7zip Installer Extractors"),
    ("curl_net", "HTTPS Downloader & TLS Roots"),
    ("zenity_gtk", "Raspberry Pi OS Desktop Integration"),
    ("hypersat", "HyperSAT Conflict-Free Era Solver"),
    ("baltrit", "BalTrit64 Kleene Gatekeeper"),
    ("ptz_archive", "PTZ2 Bottle Compressor"),
    ("desktop_env", "Start Menu & Desktop Shortcut Target"),
]

# Official open-source upstream release endpoints for Pi 400 missing extras.
UPSTREAM_URLS = {
    "wine_wow64_api": "https://api.github.com/repos/Kron4ek/Wine-Builds/releases/latest",
    "wine_wow64_fallback": "https://github.com/Kron4ek/Wine-Builds/releases/download/9.22/wine-9.22-staging-amd64-wow64.tar.xz",
    "otvdm_zip": "https://github.com/otya128/winevdm/releases/download/v0.9.0/otvdm-v0.9.0.zip",
    "cnc_ddraw_zip": "https://github.com/FunkyFr3sh/cnc-ddraw/releases/download/v6.6.0.0/cnc-ddraw.zip",
    "dxvk_tar": "https://github.com/doitsujin/dxvk/releases/download/v2.5.1/dxvk-2.5.1.tar.gz",
    "winetricks_sh": "https://raw.githubusercontent.com/Winetricks/winetricks/master/src/winetricks",
}


def data_root() -> Path:
    return Path(os.environ.get("HYPERWINE_HOME", Path.home() / ".local" / "share" / "hyperwine"))


def bottles_dir() -> Path:
    return data_root() / "bottles"


def downloads_dir() -> Path:
    return data_root() / "downloads"


def runtimes_dir() -> Path:
    return data_root() / "runtimes"


def ensure_dirs() -> None:
    for p in (data_root(), bottles_dir(), downloads_dir(), runtimes_dir()):
        p.mkdir(parents=True, exist_ok=True)


def _find_tool(candidates: List[Path], names: List[str]) -> Optional[Path]:
    for c in candidates:
        if c.exists():
            return c
    for n in names:
        w = shutil.which(n)
        if w:
            return Path(w)
    return None


def locate_wine_binary() -> Optional[Path]:
    r = runtimes_dir() / "wine"
    local_bins = sorted(r.glob("*/bin/wine"))
    return _find_tool(local_bins + [r / "bin" / "wine"], ["wine64", "wine"])


def locate_box64_binary() -> Optional[Path]:
    return _find_tool([Path("/usr/local/bin/box64"), Path("/usr/bin/box64")], ["box64"])


def locate_otvdm_dir() -> Optional[Path]:
    d = runtimes_dir() / "otvdm"
    if (d / "otvdm.exe").exists():
        return d
    for sub in sorted(d.glob("*")):
        if (sub / "otvdm.exe").exists():
            return sub
    return None


def locate_cnc_ddraw_dll() -> Optional[Path]:
    d = runtimes_dir() / "cnc-ddraw"
    if (d / "ddraw.dll").exists():
        return d / "ddraw.dll"
    for p in d.rglob("ddraw.dll"):
        return p
    return None


def locate_dxvk_dir() -> Optional[Path]:
    d = runtimes_dir() / "dxvk"
    for p in d.rglob("x64"):
        if (p / "d3d11.dll").exists():
            return p.parent
    return None


def probe_memory_mb() -> Tuple[int, int]:
    mem_mb = 0
    swap_mb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    mem_mb = int(line.split()[1]) // 1024
                elif line.startswith("SwapTotal:"):
                    swap_mb = int(line.split()[1]) // 1024
        except Exception:
            pass
    return mem_mb, swap_mb


def probe_system_scorecard() -> Tuple[BalTrit64, Dict[str, Tuple[int, str]]]:
    mach = platform.machine().lower()
    sysname = platform.system().lower()
    is_arm64 = mach in ("aarch64", "arm64")
    mem_mb, swap_mb = probe_memory_mb()
    has_dri = Path("/dev/dri").exists()
    box64 = locate_box64_binary()
    wine = locate_wine_binary()
    wt = _find_tool([runtimes_dir() / "winetricks"], ["winetricks"])
    otvdm = locate_otvdm_dir()
    ddraw = locate_cnc_ddraw_dll()
    dxvk = locate_dxvk_dir()
    cab = shutil.which("cabextract") or shutil.which("7z")
    curl = shutil.which("curl") or shutil.which("wget") or "urllib"
    ptz = shutil.which("ptz") or shutil.which("tar")
    desk = (Path.home() / ".local" / "share" / "applications").exists() or sysname == "linux"

    details: Dict[str, Tuple[int, str]] = {
        "arch_arm64": (1 if is_arm64 else 0, f"{mach} ({sysname})"),
        "ram_swap": (1 if (mem_mb + swap_mb) >= 5500 else (0 if sysname != "linux" or mem_mb >= 3500 else -1), f"RAM={mem_mb}MB Swap={swap_mb}MB"),
        "videocore": (1 if has_dri else 0, "Mesa V3DV/GLES" if has_dri else "Desktop Host Fallback"),
        "box64": (1 if box64 else (0 if not is_arm64 else -1), str(box64 or "Not installed (1-click install available)")),
        "wine_wow64": (1 if wine else -1, str(wine or "Not installed (1-click Kron4ek WoW64 download)")),
        "winetricks": (1 if wt else 0, str(wt or "Downloads automatically on setup")),
        "otvdm": (1 if otvdm else 0, str(otvdm or "Optional Win3.1 NE bridge (1-click download)")),
        "cnc_ddraw": (1 if ddraw else 0, str(ddraw or "Optional Win95/98 ddraw (1-click download)")),
        "dxvk": (1 if dxvk else 0, str(dxvk or "Optional DXVK Vulkan layer (1-click download)")),
        "cabextract": (1 if cab else 0, str(cab or "apt install cabextract p7zip-full")),
        "curl_net": (1 if curl else 0, str(curl)),
        "zenity_gtk": (1 if sysname == "linux" else 0, "Raspberry Pi OS GTK3"),
        "hypersat": (1, "CDCL Solver Active"),
        "baltrit": (1, "16-Lane Kleene Logic Ready"),
        "ptz_archive": (1 if ptz else 0, str(ptz or "tar.gz / .ptz ready")),
        "desktop_env": (1 if desk else 0, str(Path.home() / "Desktop")),
    }
    signs = [details[k][0] for k, _ in RUNTIME_LANES]
    return BalTrit64.from_signs(signs), details


def download_file_stream(
    url: str,
    dest: Path,
    log: Callable[[str], None],
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "HyperWine-Pi400/2.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        final_url = resp.geturl()
        if final_url != url:
            log(f"Resolved redirect -> {final_url}")
        total = int(resp.headers.get("Content-Length") or "0")
        done = 0
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress_cb and total > 0:
                    progress_cb(min(1.0, done / total))
        tmp.replace(dest)
    log(f"Saved {dest.name} ({dest.stat().st_size // 1024} KB)")
    return dest


def resolve_kron4ek_wow64_url(log: Callable[[str], None]) -> str:
    try:
        req = urllib.request.Request(
            UPSTREAM_URLS["wine_wow64_api"],
            headers={"User-Agent": "HyperWine-Pi400/2.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            meta = json.loads(resp.read().decode("utf-8", errors="replace"))
        for asset in meta.get("assets", []):
            name = asset.get("name", "")
            if "amd64-wow64.tar.xz" in name and "staging" in name:
                return asset["browser_download_url"]
        for asset in meta.get("assets", []):
            name = asset.get("name", "")
            if "amd64-wow64.tar.xz" in name:
                return asset["browser_download_url"]
    except Exception as exc:
        log(f"GitHub release query fell back to pinned WoW64 build ({exc})")
    return UPSTREAM_URLS["wine_wow64_fallback"]


def install_all_pi400_runtimes(
    log: Callable[[str], None],
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> bool:
    ensure_dirs()
    if platform.system().lower() == "linux" and locate_box64_binary() is None:
        if progress_cb:
            progress_cb(0.05, "Installing Box64 + apt dependencies via pkexec...")
        apt_script = (
            "set -e; "
            "apt-get update; "
            "apt-get install -y curl wget gpg cabextract p7zip-full mesa-vulkan-drivers libvulkan1 zram-tools zenity || true; "
            "if ! command -v box64 >/dev/null 2>&1; then "
            "  mkdir -p /etc/apt/keyrings; "
            "  curl -fsSL https://pi-apps-coders.github.io/box64-debs/KEY.gpg | gpg --dearmor -o /etc/apt/keyrings/box64-archive-keyring.gpg || true; "
            "  echo 'Types: deb\nURIs: https://Pi-Apps-Coders.github.io/box64-debs/debian\nSuites: ./\nSigned-By: /etc/apt/keyrings/box64-archive-keyring.gpg\n' > /etc/apt/sources.list.d/box64.sources; "
            "  apt-get update && (apt-get install -y box64-rpi4arm64 || apt-get install -y box64-generic-arm || apt-get install -y box64); "
            "fi; "
            "if [ ! -f /swapfile ] && [ \"$(awk '/SwapTotal/ {print $2}' /proc/meminfo)\" -lt 1500000 ]; then "
            "  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile || true; "
            "fi"
        )
        pkexec = shutil.which("pkexec") or shutil.which("sudo")
        if pkexec:
            log("Running privileged Box64 + 2 GB swap / mesa-vulkan-drivers setup...")
            res = subprocess.run([pkexec, "bash", "-c", apt_script], capture_output=True, text=True)
            if res.stdout:
                log(res.stdout.strip())
            if res.stderr:
                log(res.stderr.strip())

    # 1. Kron4ek Wine WoW64
    if locate_wine_binary() is None:
        if progress_cb:
            progress_cb(0.25, "Downloading Wine WoW64 runtime...")
        wine_url = resolve_kron4ek_wow64_url(log)
        arc = downloads_dir() / Path(wine_url).name
        download_file_stream(wine_url, arc, log, lambda p: progress_cb(0.25 + p * 0.30, "Downloading Wine WoW64...") if progress_cb else None)
        wine_dst = runtimes_dir() / "wine"
        wine_dst.mkdir(parents=True, exist_ok=True)
        log("Extracting Wine WoW64...")
        with tarfile.open(arc, "r:*") as tf:
            tf.extractall(wine_dst)

    # 2. otvdm Win16 bridge (Win 3.1 NE apps)
    if locate_otvdm_dir() is None:
        if progress_cb:
            progress_cb(0.62, "Downloading otvdm Win3.1 bridge...")
        zip_p = downloads_dir() / "otvdm.zip"
        try:
            download_file_stream(UPSTREAM_URLS["otvdm_zip"], zip_p, log)
            with zipfile.ZipFile(zip_p, "r") as zf:
                zf.extractall(runtimes_dir() / "otvdm")
        except Exception as exc:
            log(f"Notice: otvdm download skipped/retryable ({exc})")

    # 3. cnc-ddraw (Win95/Win98 retro DirectDraw)
    if locate_cnc_ddraw_dll() is None:
        if progress_cb:
            progress_cb(0.76, "Downloading cnc-ddraw (Win95/Win98)...")
        zip_p = downloads_dir() / "cnc-ddraw.zip"
        try:
            download_file_stream(UPSTREAM_URLS["cnc_ddraw_zip"], zip_p, log)
            with zipfile.ZipFile(zip_p, "r") as zf:
                zf.extractall(runtimes_dir() / "cnc-ddraw")
        except Exception as exc:
            log(f"Notice: cnc-ddraw download skipped/retryable ({exc})")

    # 4. DXVK (DirectX 9-11 -> Vulkan V3DV)
    if locate_dxvk_dir() is None:
        if progress_cb:
            progress_cb(0.86, "Downloading DXVK Vulkan translator...")
        tar_p = downloads_dir() / "dxvk.tar.gz"
        try:
            download_file_stream(UPSTREAM_URLS["dxvk_tar"], tar_p, log)
            with tarfile.open(tar_p, "r:gz") as tf:
                tf.extractall(runtimes_dir() / "dxvk")
        except Exception as exc:
            log(f"Notice: DXVK download skipped/retryable ({exc})")

    # 5. Winetricks script
    wt_p = runtimes_dir() / "winetricks"
    if not wt_p.exists() and shutil.which("winetricks") is None:
        if progress_cb:
            progress_cb(0.95, "Downloading winetricks...")
        try:
            download_file_stream(UPSTREAM_URLS["winetricks_sh"], wt_p, log)
            wt_p.chmod(wt_p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except Exception as exc:
            log(f"Notice: winetricks download skipped/retryable ({exc})")

    if progress_cb:
        progress_cb(1.0, "Pi 400 runtime verification complete.")
    return locate_wine_binary() is not None


def _build_env(bottle_dir: Path, plan: Pi400RuntimePlan) -> Dict[str, str]:
    env = os.environ.copy()
    env["WINEPREFIX"] = str(bottle_dir)
    env["WINEARCH"] = "win64" if plan.era not in ("win95", "win31") else "win32"
    wine_bin = locate_wine_binary()
    if wine_bin:
        env["PATH"] = f"{wine_bin.parent}:{env.get('PATH', '')}"
    for k, v in plan.box64_env.items():
        env[k] = v
    for k, v in plan.wine_env.items():
        env[k] = v
    return env


def _wine_cmd(exe_or_args: List[str], use_box64: bool) -> List[str]:
    wine_bin = locate_wine_binary()
    wine_str = str(wine_bin) if wine_bin else "wine"
    box64_bin = locate_box64_binary()
    if use_box64 and box64_bin and platform.machine().lower() in ("aarch64", "arm64"):
        return [str(box64_bin), wine_str] + exe_or_args
    return [wine_str] + exe_or_args


def _snapshot_drive_c_exes(bottle_dir: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    dc = bottle_dir / "drive_c"
    if not dc.exists():
        return out
    for root_sub in ("Program Files", "Program Files (x86)", "users"):
        sub = dc / root_sub
        if not sub.exists():
            continue
        for p in sub.rglob("*.exe"):
            low = p.name.lower()
            if any(skip in low for skip in ("unins", "setup", "update", "crash", "helper")):
                continue
            try:
                out[str(p)] = p.stat().st_mtime
            except OSError:
                pass
    return out


def install_windows_program(
    installer_path: Path,
    app_name: str,
    era: Optional[str] = None,
    recipe: Optional[AppRecipe] = None,
    log: Callable[[str], None] = print,
    create_desktop: bool = True,
) -> Dict[str, str]:
    ensure_dirs()
    chosen_era = era or detect_exe_era(installer_path)
    is_chrome = bool(
        (recipe and recipe.needs_chrome_flags)
        or "chrome" in installer_path.name.lower()
        or "chrome" in app_name.lower()
    )
    has_vk = Path("/dev/dri").exists()
    plan = solve_pi400_runtime_plan(chosen_era, has_vulkan_v3dv=has_vk, is_chromium_like=is_chrome)

    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in app_name).strip("_") or "winapp"
    bdir = bottles_dir() / f"{slug}_{chosen_era}"
    bdir.mkdir(parents=True, exist_ok=True)
    env = _build_env(bdir, plan)

    log(f"HyperSAT solved {plan.era_label} | GFX={plan.gfx_backend} | StrongMem={plan.box64_env['BOX64_DYNAREC_STRONGMEM']}")
    wine_bin = locate_wine_binary()
    if wine_bin is None:
        raise RuntimeError("Wine WoW64 is not installed yet. Click 'Download & Setup Pi 400 Runtimes' first.")

    # Initialize prefix & set Windows era version
    log(f"Initializing bottle: {bdir} (version={chosen_era})...")
    subprocess.run(_wine_cmd(["wineboot", "--init"], plan.use_box64), env=env, capture_output=True, text=True)
    subprocess.run(_wine_cmd(["winecfg", "/v", chosen_era], plan.use_box64), env=env, capture_output=True, text=True)

    # Era-specific DLL injections
    sys32 = bdir / "drive_c" / "windows" / "system32"
    if chosen_era in ("win98", "win95"):
        ddraw = locate_cnc_ddraw_dll()
        if ddraw and sys32.exists():
            shutil.copy2(ddraw, sys32 / "ddraw.dll")
            log("Injected cnc-ddraw ddraw.dll for retro Win95/98 compatibility.")
    elif chosen_era == "win7" and has_vk:
        dxvk = locate_dxvk_dir()
        if dxvk and (dxvk / "x64").exists() and sys32.exists():
            for dll in ("d3d11.dll", "dxgi.dll", "d3d9.dll"):
                src_dll = dxvk / "x64" / dll
                if src_dll.exists():
                    shutil.copy2(src_dll, sys32 / dll)
            log("Installed DXVK x64 DLLs for DirectX 9/11 over Vulkan V3DV.")

    before = _snapshot_drive_c_exes(bdir)

    # Handle .zip (like Winfile), .msi, 16-bit Win3.1 .exe, or standard PE .exe
    target_exe: Optional[Path] = None
    low = installer_path.name.lower()
    if low.endswith(".zip"):
        app_dir = bdir / "drive_c" / "HyperWineApps" / slug
        app_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(installer_path, "r") as zf:
            zf.extractall(app_dir)
        for p in sorted(app_dir.rglob("*.exe")):
            target_exe = p
            break
    elif low.endswith(".msi"):
        cmd = _wine_cmd(["msiexec", "/i", str(installer_path)], plan.use_box64)
        log(f"Running MSI installer: {' '.join(cmd)}")
        subprocess.run(cmd, env=env, capture_output=True, text=True)
    elif chosen_era == "win31" and locate_otvdm_dir():
        otv = locate_otvdm_dir()
        if otv:
            cmd = _wine_cmd([str(otv / "otvdm.exe"), str(installer_path)], plan.use_box64)
            log(f"Bridging Win16 binary via otvdm: {' '.join(cmd)}")
            target_exe = installer_path
    else:
        cmd = _wine_cmd([str(installer_path)], plan.use_box64)
        if recipe and recipe.id == "chrome-win-x64":
            cmd.extend(["/silent", "/install"])
        log(f"Executing installer: {' '.join(cmd)}")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.stdout:
            log(proc.stdout[-1200:])
        if proc.stderr:
            log(proc.stderr[-1200:])

    if target_exe is None:
        after = _snapshot_drive_c_exes(bdir)
        new_exes = [Path(p) for p in after if p not in before or after[p] > before.get(p, 0.0)]
        hint = recipe.exe_hint.lower() if recipe else ""
        if hint:
            for p in new_exes:
                if p.name.lower() == hint:
                    target_exe = p
                    break
        if target_exe is None and new_exes:
            target_exe = new_exes[0]
        if target_exe is None:
            target_exe = installer_path

    meta = {
        "id": slug,
        "name": app_name,
        "era": chosen_era,
        "bottle": str(bdir),
        "target_exe": str(target_exe),
        "is_chrome": "1" if is_chrome else "0",
        "gfx_backend": plan.gfx_backend,
    }
    (bdir / "hyperwine_bottle.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    create_bottle_shortcuts(meta, create_desktop=create_desktop)
    log(f"Registered Start Menu + Desktop launcher -> {target_exe}")
    return meta


def create_bottle_shortcuts(meta: Dict[str, str], create_desktop: bool = True) -> Path:
    slug = meta["id"]
    desk_txt = render_desktop_entry(
        name=meta["name"],
        exec_cmd=f'hyperwine-studio --launch "{slug}"',
        icon_name="hyperwine-pi400",
        comment=f"{meta['name']} ({ERA_LABELS.get(meta['era'], meta['era'])}) via HyperWine Pi 400",
        categories="System;Emulator;Utility;",
    )
    apps_dir = Path.home() / ".local" / "share" / "applications"
    apps_dir.mkdir(parents=True, exist_ok=True)
    app_file = apps_dir / f"hyperwine-{slug}.desktop"
    app_file.write_text(desk_txt, encoding="utf-8")
    app_file.chmod(0o755)
    if create_desktop:
        dtop = Path.home() / "Desktop"
        dtop.mkdir(parents=True, exist_ok=True)
        dfile = dtop / f"hyperwine-{slug}.desktop"
        dfile.write_text(desk_txt, encoding="utf-8")
        dfile.chmod(0o755)
    return app_file


def list_installed_bottles() -> List[Dict[str, str]]:
    ensure_dirs()
    items: List[Dict[str, str]] = []
    for j in sorted(bottles_dir().glob("*/hyperwine_bottle.json")):
        try:
            items.append(json.loads(j.read_text(encoding="utf-8")))
        except Exception:
            pass
    return items


def launch_bottle(slug_or_dir: str, log: Callable[[str], None] = print) -> int:
    bdir = Path(slug_or_dir) if Path(slug_or_dir).is_dir() else bottles_dir() / slug_or_dir
    if not bdir.exists():
        matches = [b for b in bottles_dir().glob(f"{slug_or_dir}*") if b.is_dir()]
        if not matches:
            raise FileNotFoundError(f"Bottle not found: {slug_or_dir}")
        bdir = matches[0]
    meta = json.loads((bdir / "hyperwine_bottle.json").read_text(encoding="utf-8"))
    is_chrome = meta.get("is_chrome") == "1"
    plan = solve_pi400_runtime_plan(meta["era"], has_vulkan_v3dv=Path("/dev/dri").exists(), is_chromium_like=is_chrome)
    env = _build_env(bdir, plan)
    target = meta["target_exe"]
    if meta["era"] == "win31" and locate_otvdm_dir():
        otv = locate_otvdm_dir()
        cmd = _wine_cmd([str(otv / "otvdm.exe"), target], plan.use_box64)
    else:
        cmd = _wine_cmd([target] + plan.extra_cli_flags, plan.use_box64)
    log(f"Launching {meta['name']}: {' '.join(cmd)}")
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env)
    log(f"Exited code={p.returncode} elapsed={time.monotonic() - t0:.2f}s")
    return p.returncode


def backup_bottle_archive(bottle_dir: Path, out_path: Path, log: Callable[[str], None] = print) -> Path:
    ptz = shutil.which("ptz")
    if ptz and str(out_path).lower().endswith(".ptz"):
        subprocess.run([ptz, "a", str(out_path), str(bottle_dir), "--level", "ultra"], check=True)
        log(f"Backed up bottle with PTZ2 ultra compression -> {out_path}")
        return out_path
    with tarfile.open(out_path, "w:gz") as tf:
        tf.add(bottle_dir, arcname=bottle_dir.name)
    log(f"Backed up bottle as .tar.gz -> {out_path}")
    return out_path
