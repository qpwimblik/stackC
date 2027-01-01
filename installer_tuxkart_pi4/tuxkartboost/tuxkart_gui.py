#!/usr/bin/env python3
"""
TuxKartBoost-Pi4 v1.0.0 — Raspberry Pi 4 / Pi 400 SuperTuxKart Optimizer
CLI + Tkinter Desktop Dashboard (Zero external dependencies).
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from tuxkart_runtime import (
    build_mesa_launch_env,
    export_pi4_scripts,
    optimize_textures_etc2_plan,
    prewarm_stk_assets_qd6,
    simulate_zcbf_thermal_governor,
)
from tuxkart_shaders import (
    SHADER_PACK,
    bake_morton23_sh9_probe_file,
    egraph_optimize_glsl,
    install_shader_overlay,
    validate_shader_pack,
)
from tuxkart_solver import (
    PROFILES,
    TUXKART_PI4_VERSION,
    apply_plan_to_config_xml,
    detect_pi4_board,
    format_audit_report,
    restore_stk_config,
    solve_tuxkart_pi4_plan,
)


def _find_supertuxkart_bin() -> Optional[str]:
    found = shutil.which("supertuxkart")
    if found:
        return found
    for cand in ("/usr/games/supertuxkart", "/usr/local/bin/supertuxkart", "/usr/bin/supertuxkart"):
        p = Path(cand)
        if p.is_file():
            return str(p)
    return None


def _ensure_overlay_ready() -> Path:
    ov = Path.home() / ".local" / "share" / "tuxkartboost-pi4" / "stk_overlay_data"
    if not (ov / "shaders" / "IBL.frag").is_file():
        ov, _n = install_shader_overlay(out_overlay_dir=ov)
    return ov


def run_self_test() -> int:
    spec = detect_pi4_board()
    for slug, _lbl in PROFILES:
        plan = solve_tuxkart_pi4_plan(spec, slug)
        assert plan.sat_ok, f"SAT failed for {slug}"
        assert plan.blocked_lanes == 0, f"Blocked lanes for {slug}"
        assert "particles-effecs" in plan.gfx_attrs

    ok_sh, errs = validate_shader_pack()
    assert ok_sh, f"Shader validation failed: {errs}"

    opt, n_rw = egraph_optimize_glsl("float v = pow(vignette, 0.8); float s = pow(ndh, 2.0) + 1.0 / sqrt(d);")
    assert n_rw == 3 and "stk_fast_pow08" in opt and "inversesqrt" in opt

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cfg = td_p / "config.xml"
        cfg.write_text('<?xml version="1.0"?><stkconfig version="8"><Video ssr="false"/><GFX ssao="false"/></stkconfig>', encoding="utf-8")
        plan = solve_tuxkart_pi4_plan(spec, "hyperpath")
        target, backup = apply_plan_to_config_xml(plan, cfg)
        txt = target.read_text(encoding="utf-8")
        assert 'ssr="true"' in txt and 'ssao="true"' in txt and 'particles-effecs="2"' in txt
        assert backup.is_file()
        restore_stk_config(cfg)
        assert 'ssr="false"' in cfg.read_text(encoding="utf-8")

        ov_dir, written = install_shader_overlay(stk_data_dir=td_p / "missing", out_overlay_dir=td_p / "overlay")
        assert written == len(SHADER_PACK) and (ov_dir / "shaders" / "IBL.frag").is_file()

        sh9_path, cells = bake_morton23_sh9_probe_file(td_p / "sh9.json", grid_n=4)
        assert sh9_path.is_file() and cells == 64

    sim = simulate_zcbf_thermal_governor(ambient_c=26.0, actively_cooled=False)
    assert sim.stayed_under_80c and sim.clamped_steps > 0

    print(
        f"TUXKART_PI4_SELF_TEST|status=PASS|profiles=4/4_SAT|shaders={len(SHADER_PACK)}/4_VALID|"
        f"egraph_rewrites={n_rw}|sh9_cells=64|zcbf_max_c={sim.max_temp_c}|clamped={sim.clamped_steps}|backup_restore=OK"
    )
    return 0


def launch_gui() -> int:
    import tkinter as tk
    from tkinter import scrolledtext

    root = tk.Tk()
    root.title(f"TuxKartBoost-Pi4 v{TUXKART_PI4_VERSION} — Max Settings & HyperPath-Lite Path Tracing")
    root.geometry("920x620")
    root.configure(bg="#0d1520")

    spec_var = {"spec": detect_pi4_board(), "profile": "hyperpath"}

    hdr = tk.Frame(root, bg="#132234", padx=14, pady=10)
    hdr.pack(fill="x")
    tk.Label(
        hdr,
        text=f"TuxKartBoost-Pi4 v{TUXKART_PI4_VERSION}",
        font=("DejaVu Sans", 15, "bold"),
        fg="#f5c443",
        bg="#132234",
    ).pack(side="left")
    tk.Label(
        hdr,
        text="  Pi 4 / Pi 400  |  HyperPath-Lite SSPT  |  HyperTSR-Lite  |  E-Graph GLSL  |  ZCBF Governor",
        font=("DejaVu Sans", 9),
        fg="#6ee7b7",
        bg="#132234",
    ).pack(side="left", padx=8)

    prof_frame = tk.Frame(root, bg="#0d1520", padx=14, pady=8)
    prof_frame.pack(fill="x")
    prof_btns = {}

    log = scrolledtext.ScrolledText(
        root,
        bg="#08101a",
        fg="#d8e8f8",
        insertbackground="#f5c443",
        font=("Consolas", 10),
        relief="flat",
        padx=10,
        pady=10,
    )

    def write_log(text: str) -> None:
        log.config(state="normal")
        log.delete("1.0", "end")
        log.insert("1.0", text)
        log.config(state="disabled")

    def refresh_audit() -> None:
        spec_var["spec"] = detect_pi4_board()
        plan = solve_tuxkart_pi4_plan(spec_var["spec"], spec_var["profile"])
        sim = simulate_zcbf_thermal_governor(ambient_c=26.0, actively_cooled=spec_var["spec"].actively_cooled)
        rep = format_audit_report(spec_var["spec"], plan)
        rep += (
            f"\nZCBF Thermal Barrier Simulation (120 heavy race frames):\n"
            f"  Max Temp={sim.max_temp_c:.2f} C (stayed<80C={sim.stayed_under_80c}) | "
            f"Scale Range={sim.min_scale:.2f}..{sim.final_scale:.2f} | Clamped={sim.clamped_steps}\n"
        )
        write_log(rep)

    def select_profile(slug: str) -> None:
        spec_var["profile"] = slug
        for k, b in prof_btns.items():
            b.config(bg="#f5c443" if k == slug else "#1d3147", fg="#0d1520" if k == slug else "#e2ecf8")
        refresh_audit()

    for slug, lbl in PROFILES:
        btn = tk.Button(
            prof_frame,
            text=lbl,
            font=("DejaVu Sans", 9, "bold"),
            relief="flat",
            padx=10,
            pady=6,
            command=lambda s=slug: select_profile(s),
        )
        btn.pack(side="left", padx=4, expand=True, fill="x")
        prof_btns[slug] = btn

    act_frame = tk.Frame(root, bg="#0d1520", padx=14, pady=4)
    act_frame.pack(fill="x")

    def do_apply() -> None:
        plan = solve_tuxkart_pi4_plan(spec_var["spec"], spec_var["profile"])
        t, b = apply_plan_to_config_xml(plan)
        write_log(f"APPLIED PROFILE: {plan.profile_label}\n  config.xml : {t}\n  backup     : {b}\n\n" + format_audit_report(spec_var["spec"], plan))

    def do_shaders() -> None:
        ok, errs = validate_shader_pack()
        ov, n = install_shader_overlay()
        write_log(f"HYPERPATH-LITE GLSL OVERLAY INSTALLED\n  Valid   : {ok} (errors={errs})\n  Written : {n} shaders\n  Overlay : {ov}\n  Files   : {', '.join(SHADER_PACK.keys())}\n")

    def do_prewarm() -> None:
        r = prewarm_stk_assets_qd6()
        etc = optimize_textures_etc2_plan()
        write_log(f"QD=6 PRE-WARM & ETC2 SCAN COMPLETE\n  Files Found  : {r.files_found} | Warmed: {r.files_warmed} ({r.warmed_mb:.2f} MB in {r.elapsed_ms:.1f} ms)\n  fadvise used : {r.fadvise_used}\n  ETC2 Tools   : {etc['tools_found'] or 'none installed (sudo apt install toktx/etc2comp optional)'}\n  PNG Scanned  : {etc['textures_scanned']} | Duplicates: {etc['duplicates_found']}\n")

    def do_sh9() -> None:
        p, cells = bake_morton23_sh9_probe_file()
        write_log(f"MORTON23 3D SH9 PROBE FALLBACK BAKED\n  Cells : {cells} (Z-order sorted)\n  File  : {p}\n")

    def do_scripts() -> None:
        s1, s2 = export_pi4_scripts()
        write_log(f"EXPORTED REVERSIBLE PI 4 SCRIPTS\n  ZRAM/CMA/Gov : {s1}\n  Cortex-A72   : {s2}\n")

    def do_restore() -> None:
        r = restore_stk_config()
        write_log(f"RESTORE RESULT: {r if r else 'No original backup found yet.'}\n")

    def do_launch() -> None:
        stk = _find_supertuxkart_bin()
        if not stk:
            write_log("supertuxkart binary not found on PATH or /usr/games.\nInstall on Raspberry Pi with: sudo apt install supertuxkart\n")
            return
        ov = _ensure_overlay_ready()
        env = build_mesa_launch_env(ov)
        subprocess.Popen([stk], env=env)
        write_log(f"Launched SuperTuxKart ({stk}) with mesa_glthread=true & overlay={ov}\n")

    buttons = [
        ("Apply Profile", do_apply, "#10b981"),
        ("Install HyperPath Shaders", do_shaders, "#0ea5e9"),
        ("Pre-Warm QD=6", do_prewarm, "#6366f1"),
        ("Bake SH9 Probes", do_sh9, "#8b5cf6"),
        ("Export Scripts", do_scripts, "#d97706"),
        ("Restore Backup", do_restore, "#64748b"),
        ("Launch STK", do_launch, "#f59e0b"),
    ]
    for txt, fn, col in buttons:
        tk.Button(act_frame, text=txt, command=fn, bg=col, fg="#08101a", font=("DejaVu Sans", 8, "bold"), relief="flat", padx=8, pady=6).pack(side="left", padx=3, expand=True, fill="x")

    log.pack(fill="both", expand=True, padx=14, pady=10)
    select_profile("hyperpath")
    root.mainloop()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="TuxKartBoost-Pi4 v1.0.0")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--profile", default="hyperpath")
    ap.add_argument("--config", default=None)
    ap.add_argument("--install-shaders", action="store_true")
    ap.add_argument("--stk-data", default=None)
    ap.add_argument("--prewarm", action="store_true")
    ap.add_argument("--bake-sh9", action="store_true")
    ap.add_argument("--export-scripts", action="store_true")
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--launch", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.audit:
        spec = detect_pi4_board()
        print(format_audit_report(spec, solve_tuxkart_pi4_plan(spec, args.profile)))
        return 0
    if args.apply:
        spec = detect_pi4_board()
        plan = solve_tuxkart_pi4_plan(spec, args.profile)
        t, b = apply_plan_to_config_xml(plan, Path(args.config) if args.config else None)
        print(f"APPLIED|profile={plan.profile}|config={t}|backup={b}")
        return 0
    if args.install_shaders:
        ok, errs = validate_shader_pack()
        ov, n = install_shader_overlay(Path(args.stk_data) if args.stk_data else None)
        print(f"SHADERS|valid={ok}|written={n}|overlay={ov}|errs={errs}")
        return 0 if ok else 1
    if args.prewarm:
        r = prewarm_stk_assets_qd6()
        print(f"PREWARM|found={r.files_found}|warmed={r.files_warmed}|mb={r.warmed_mb:.2f}|ms={r.elapsed_ms:.1f}|fadvise={r.fadvise_used}")
        return 0
    if args.bake_sh9:
        p, cells = bake_morton23_sh9_probe_file()
        print(f"SH9_BAKED|cells={cells}|path={p}")
        return 0
    if args.export_scripts:
        s1, s2 = export_pi4_scripts()
        print(f"SCRIPTS|tune={s1}|build={s2}")
        return 0
    if args.restore:
        r = restore_stk_config(Path(args.config) if args.config else None)
        print(f"RESTORED={r}")
        return 0
    if args.launch:
        stk = _find_supertuxkart_bin()
        if not stk:
            print("supertuxkart not found on PATH or /usr/games", file=sys.stderr)
            return 1
        ov = _ensure_overlay_ready()
        return subprocess.call([stk], env=build_mesa_launch_env(ov))
    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())
