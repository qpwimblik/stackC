#!/usr/bin/env python3
"""
HyperWine Pi 400 Studio (`hyperwine_gui.py`):
Raspberry Pi OS Desktop GTK3 Workstation & CLI for running Windows 11/10/7/XP/98/95/3.1
software on Raspberry Pi 400 (ARM64 Cortex-A72 + Box64 + Wine WoW64 + otvdm + cnc-ddraw + DXVK).
"""

import argparse
from pathlib import Path
import shutil
import sys
import threading
from typing import Callable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyperwine_runtime import (
    RUNTIME_LANES,
    backup_bottle_archive,
    bottles_dir,
    create_bottle_shortcuts,
    download_file_stream,
    downloads_dir,
    install_all_pi400_runtimes,
    install_windows_program,
    launch_bottle,
    list_installed_bottles,
    probe_system_scorecard,
)
from hyperwine_solver import (
    BENCHMARK_CATALOG,
    ERA_LABELS,
    WIN_ERAS,
    detect_exe_era,
    detect_exe_era_from_bytes,
    render_desktop_entry,
    solve_pi400_runtime_plan,
)


def run_self_test() -> int:
    # 1. HyperSAT across all 7 Windows eras + Chromium
    for era, _label in WIN_ERAS:
        plan = solve_pi400_runtime_plan(era, has_vulkan_v3dv=True, is_chromium_like=(era == "win11"))
        assert plan.sat_ok, f"HyperSAT failed on {era}"
        assert plan.use_box64 and plan.use_wine_wow64 and plan.use_ptz2_bottles
        if era == "win31":
            assert plan.use_otvdm_win16
        if era == "win11":
            assert plan.use_zram_swap and plan.min_swap_mb >= 2048
            assert "--no-sandbox" in plan.extra_cli_flags

    # 2. BalTrit64 system scorecard probe
    bword, details = probe_system_scorecard()
    ready, fb, blk = bword.summary(16)
    assert ready + fb + blk == 16, "Expected 16 BalTrit64 lanes"

    # 3. Binary PE32+/PE32/NE era auto-detection
    ne = bytearray(128)
    ne[0:2] = b"MZ"
    ne[60] = 64
    ne[64:66] = b"NE"
    assert detect_exe_era_from_bytes(bytes(ne)) == "win31"

    pe64 = bytearray(256)
    pe64[0:2] = b"MZ"
    pe64[60] = 64
    pe64[64:68] = b"PE\0\0"
    pe64[88:90] = (0x020B).to_bytes(2, "little")
    pe64[128:130] = (10).to_bytes(2, "little")
    assert detect_exe_era_from_bytes(bytes(pe64)) == "win11"

    pe_xp = bytearray(pe64)
    pe_xp[88:90] = (0x010B).to_bytes(2, "little")
    pe_xp[128:130] = (5).to_bytes(2, "little")
    pe_xp[130:132] = (1).to_bytes(2, "little")
    assert detect_exe_era_from_bytes(bytes(pe_xp)) == "winxp"

    # 4. Verify benchmark catalog & desktop generator
    ids = {r.id for r in BENCHMARK_CATALOG}
    assert "chrome-win-x64" in ids and "7zip-x64" in ids and "winfile-classic" in ids
    dtxt = render_desktop_entry("Chrome Test", "hyperwine-studio --launch chrome", "hyperwine-pi400", "Test")
    assert "Type=Application\n" in dtxt and "Terminal=false\n" in dtxt and "\r" not in dtxt
    print(f"HYPERWINE_SELF_TEST_OK|eras={len(WIN_ERAS)}|recipes={len(BENCHMARK_CATALOG)}|baltrit={ready}/{fb}/{blk}")
    return 0


def launch_gtk_gui(initial_file: Optional[Path] = None, initial_era: Optional[str] = None) -> int:
    try:
        import gi
        gi.require_version("Gtk", "3.0")
        from gi.repository import Gdk, GLib, Gtk
    except Exception as exc:
        print(f"GTK3 GUI unavailable ({exc}). Use --self-test, --solve <era>, --setup-all, or --install <file>.", file=sys.stderr)
        return 1

    css = b"""
    window { background-color: #0e1726; color: #e2eeff; }
    notebook tab { padding: 8px 14px; font-weight: bold; }
    .hw-header { background: #132238; border-bottom: 1px solid #2b4c7e; padding: 12px 16px; }
    .hw-title { font-size: 18px; font-weight: bold; color: #67e8b5; }
    .hw-sub { font-size: 12px; color: #9ec5f0; }
    .hw-card { background: #142033; border: 1px solid #2b4570; border-radius: 6px; padding: 10px; }
    button.suggested-action { background: #1c8554; color: #ffffff; font-weight: bold; }
    """
    provider = Gtk.CssProvider()
    provider.load_from_data(css)
    Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

    class HyperWineWindow(Gtk.Window):
        def __init__(self) -> None:
            super().__init__(title="HyperWine Pi 400 Studio (Windows 3.1 -> 11)")
            self.set_default_size(1020, 680)
            self.connect("destroy", Gtk.main_quit)

            vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            self.add(vbox)

            # Header
            hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
            hdr.get_style_context().add_class("hw-header")
            tbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            lbl_t = Gtk.Label(label="HYPERWINE PI 400 STUDIO", xalign=0)
            lbl_t.get_style_context().add_class("hw-title")
            lbl_s = Gtk.Label(label="Box64 + Wine WoW64 + otvdm (Win3.1) + cnc-ddraw (Win95/98) + DXVK + HyperSAT & BalTrit64", xalign=0)
            lbl_s.get_style_context().add_class("hw-sub")
            tbox.pack_start(lbl_t, False, False, 0)
            tbox.pack_start(lbl_s, False, False, 0)
            hdr.pack_start(tbox, True, True, 0)

            self.setup_btn = Gtk.Button(label="Download & Setup Pi 400 Runtimes")
            self.setup_btn.get_style_context().add_class("suggested-action")
            self.setup_btn.connect("clicked", self.on_setup_all)
            hdr.pack_end(self.setup_btn, False, False, 0)
            vbox.pack_start(hdr, False, False, 0)

            # Notebook
            self.nb = Gtk.Notebook()
            vbox.pack_start(self.nb, True, True, 8)

            self.log_buf = Gtk.TextBuffer()
            self._build_apps_tab()
            self._build_install_tab(initial_file, initial_era)
            self._build_store_tab()
            self._build_runtimes_tab()
            self._build_tuning_tab()
            self._build_logs_tab()

            # Progress / status bar
            foot = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            foot.set_margin_start(12)
            foot.set_margin_end(12)
            foot.set_margin_bottom(8)
            self.prog = Gtk.ProgressBar()
            self.prog.set_show_text(True)
            self.prog.set_text("Ready — BalTrit64 + HyperSAT active")
            foot.pack_start(self.prog, True, True, 0)
            vbox.pack_end(foot, False, False, 0)

            # Drag & drop .exe/.msi anywhere onto window
            self.drag_dest_set(Gtk.DestDefaults.ALL, [], Gdk.DragAction.COPY)
            self.drag_dest_add_uri_targets()
            self.connect("drag-data-received", self.on_drop_uri)

            self.refresh_apps()
            self.refresh_runtimes()

        def log(self, msg: str) -> None:
            def _ui() -> bool:
                it = self.log_buf.get_end_iter()
                self.log_buf.insert(it, msg + "\n")
                return False
            GLib.idle_add(_ui)

        def set_progress(self, frac: float, text: str) -> None:
            def _ui() -> bool:
                self.prog.set_fraction(max(0.0, min(1.0, frac)))
                self.prog.set_text(text)
                return False
            GLib.idle_add(_ui)

        def _build_apps_tab(self) -> None:
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            box.set_margin_start(12); box.set_margin_end(12); box.set_margin_top(10); box.set_margin_bottom(10)
            top = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            btn_ref = Gtk.Button(label="Refresh")
            btn_ref.connect("clicked", lambda *_: self.refresh_apps())
            btn_launch = Gtk.Button(label="Launch Selected")
            btn_launch.get_style_context().add_class("suggested-action")
            btn_launch.connect("clicked", self.on_launch_selected)
            btn_pin = Gtk.Button(label="Create Desktop & Start Menu Icon")
            btn_pin.connect("clicked", self.on_pin_selected)
            btn_bkp = Gtk.Button(label="Backup Bottle (.tar.gz / .ptz)")
            btn_bkp.connect("clicked", self.on_backup_selected)
            btn_del = Gtk.Button(label="Delete Bottle")
            btn_del.connect("clicked", self.on_delete_selected)
            for b in (btn_launch, btn_pin, btn_bkp, btn_del, btn_ref):
                top.pack_start(b, False, False, 0)
            box.pack_start(top, False, False, 0)

            self.apps_store = Gtk.ListStore(str, str, str, str, str)
            self.apps_view = Gtk.TreeView(model=self.apps_store)
            for idx, title in enumerate(["App Name", "Era", "Graphics Backend", "Target Binary", "Bottle"]):
                col = Gtk.TreeViewColumn(title, Gtk.CellRendererText(), text=idx)
                col.set_resizable(True)
                self.apps_view.append_column(col)
            sw = Gtk.ScrolledWindow()
            sw.add(self.apps_view)
            box.pack_start(sw, True, True, 0)
            self.nb.append_page(box, Gtk.Label(label="My Windows Apps"))

        def _build_install_tab(self, initial_file: Optional[Path], initial_era: Optional[str]) -> None:
            grid = Gtk.Grid(column_spacing=10, row_spacing=10)
            grid.set_margin_start(16); grid.set_margin_end(16); grid.set_margin_top(14); grid.set_margin_bottom(14)

            self.inst_path_entry = Gtk.Entry()
            self.inst_path_entry.set_hexpand(True)
            self.inst_path_entry.set_placeholder_text("Select or drop a Windows .exe, .msi, or .zip...")
            btn_pick = Gtk.Button(label="Browse Installer...")
            btn_pick.connect("clicked", self.on_pick_installer)
            grid.attach(Gtk.Label(label="Windows File:", xalign=0), 0, 0, 1, 1)
            grid.attach(self.inst_path_entry, 1, 0, 1, 1)
            grid.attach(btn_pick, 2, 0, 1, 1)

            self.inst_name_entry = Gtk.Entry()
            self.inst_name_entry.set_placeholder_text("e.g. Chrome Windows, Adobe Photo Deluxe, Doom 95, SimCity 2000")
            grid.attach(Gtk.Label(label="App Title:", xalign=0), 0, 1, 1, 1)
            grid.attach(self.inst_name_entry, 1, 1, 2, 1)

            self.era_combo = Gtk.ComboBoxText()
            for eid, elbl in WIN_ERAS:
                self.era_combo.append(eid, elbl)
            self.era_combo.set_active_id(initial_era or "win11")
            btn_auto = Gtk.Button(label="Auto-Detect Era (PE/NE)")
            btn_auto.connect("clicked", self.on_auto_detect_era)
            grid.attach(Gtk.Label(label="Windows Era:", xalign=0), 0, 2, 1, 1)
            grid.attach(self.era_combo, 1, 2, 1, 1)
            grid.attach(btn_auto, 2, 2, 1, 1)

            self.chk_desktop = Gtk.CheckButton(label="Create Start Menu + Desktop Shortcut automatically")
            self.chk_desktop.set_active(True)
            grid.attach(self.chk_desktop, 1, 3, 2, 1)

            btn_go = Gtk.Button(label="Install into Isolated Pi 400 Bottle")
            btn_go.get_style_context().add_class("suggested-action")
            btn_go.connect("clicked", self.on_run_install)
            grid.attach(btn_go, 1, 4, 2, 1)

            if initial_file:
                self.inst_path_entry.set_text(str(initial_file))
                self.inst_name_entry.set_text(initial_file.stem)
                if not initial_era:
                    self.era_combo.set_active_id(detect_exe_era(initial_file))

            self.nb.append_page(grid, Gtk.Label(label="Install .EXE / .MSI"))

        def _build_store_tab(self) -> None:
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            box.set_margin_start(12); box.set_margin_end(12); box.set_margin_top(10); box.set_margin_bottom(10)
            info = Gtk.Label(
                label="Curated Benchmarks & Open-Source Windows Apps (1-click download, bottle setup, Start Menu + Desktop icons):",
                xalign=0,
            )
            box.pack_start(info, False, False, 0)
            self.store_list = Gtk.ListStore(str, str, str, str, str)
            for r in BENCHMARK_CATALOG:
                self.store_list.append([r.name, r.category, ERA_LABELS.get(r.era, r.era), r.summary, r.id])
            tv = Gtk.TreeView(model=self.store_list)
            for idx, title in enumerate(["Application", "Category", "Era", "Notes"]):
                col = Gtk.TreeViewColumn(title, Gtk.CellRendererText(), text=idx)
                col.set_resizable(True)
                tv.append_column(col)
            self.store_view = tv
            sw = Gtk.ScrolledWindow()
            sw.add(tv)
            box.pack_start(sw, True, True, 0)

            btn_dl = Gtk.Button(label="Download & Install Selected Benchmark / Software")
            btn_dl.get_style_context().add_class("suggested-action")
            btn_dl.connect("clicked", self.on_download_install_recipe)
            box.pack_start(btn_dl, False, False, 0)
            self.nb.append_page(box, Gtk.Label(label="Chrome & Benchmarks"))

        def _build_runtimes_tab(self) -> None:
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            box.set_margin_start(12); box.set_margin_end(12); box.set_margin_top(10); box.set_margin_bottom(10)
            self.rt_summary = Gtk.Label(label="", xalign=0)
            box.pack_start(self.rt_summary, False, False, 0)
            self.rt_store = Gtk.ListStore(str, str, str)
            tv = Gtk.TreeView(model=self.rt_store)
            for idx, title in enumerate(["Capability Lane", "BalTrit64 State", "Detected Detail"]):
                col = Gtk.TreeViewColumn(title, Gtk.CellRendererText(), text=idx)
                col.set_resizable(True)
                tv.append_column(col)
            sw = Gtk.ScrolledWindow()
            sw.add(tv)
            box.pack_start(sw, True, True, 0)
            self.nb.append_page(box, Gtk.Label(label="Pi 400 Runtimes"))

        def _build_tuning_tab(self) -> None:
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            box.set_margin_start(12); box.set_margin_end(12); box.set_margin_top(10); box.set_margin_bottom(10)
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self.tune_combo = Gtk.ComboBoxText()
            for eid, elbl in WIN_ERAS:
                self.tune_combo.append(eid, elbl)
            self.tune_combo.set_active_id("win11")
            self.chk_chrome_tune = Gtk.CheckButton(label="Chromium / Win11 Heavy Process Policy")
            self.chk_chrome_tune.set_active(True)
            row.pack_start(Gtk.Label(label="Inspect Solved Policy for Era:"), False, False, 0)
            row.pack_start(self.tune_combo, False, False, 0)
            row.pack_start(self.chk_chrome_tune, False, False, 0)
            box.pack_start(row, False, False, 0)

            self.tune_tv = Gtk.TextView()
            self.tune_tv.set_editable(False)
            self.tune_tv.set_monospace(True)
            sw = Gtk.ScrolledWindow()
            sw.add(self.tune_tv)
            box.pack_start(sw, True, True, 0)
            self.tune_combo.connect("changed", lambda *_: self.refresh_tuning())
            self.chk_chrome_tune.connect("toggled", lambda *_: self.refresh_tuning())
            self.refresh_tuning()
            self.nb.append_page(box, Gtk.Label(label="HyperSAT Tuning"))

        def _build_logs_tab(self) -> None:
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            box.set_margin_start(12); box.set_margin_end(12); box.set_margin_top(10); box.set_margin_bottom(10)
            tv = Gtk.TextView(buffer=self.log_buf)
            tv.set_editable(False)
            tv.set_monospace(True)
            sw = Gtk.ScrolledWindow()
            sw.add(tv)
            box.pack_start(sw, True, True, 0)
            self.nb.append_page(box, Gtk.Label(label="Logs"))

        def refresh_apps(self) -> None:
            self.apps_store.clear()
            for m in list_installed_bottles():
                self.apps_store.append([
                    m.get("name", ""),
                    ERA_LABELS.get(m.get("era", ""), m.get("era", "")),
                    m.get("gfx_backend", ""),
                    m.get("target_exe", ""),
                    m.get("bottle", ""),
                ])

        def refresh_runtimes(self) -> None:
            self.rt_store.clear()
            bword, details = probe_system_scorecard()
            ready, fb, blk = bword.summary(16)
            self.rt_summary.set_text(
                f"BalTrit64 Kleene Readiness: +1 Ready={ready}/16 | 0 Fallback={fb}/16 | -1 Missing={blk}/16"
            )
            state_lbl = {1: "+1 READY", 0: "0 FALLBACK", -1: "-1 MISSING"}
            for k, title in RUNTIME_LANES:
                st, msg = details[k]
                self.rt_store.append([title, state_lbl[st], msg])

        def refresh_tuning(self) -> None:
            eid = self.tune_combo.get_active_id() or "win11"
            is_chr = self.chk_chrome_tune.get_active()
            plan = solve_pi400_runtime_plan(eid, has_vulkan_v3dv=True, is_chromium_like=is_chr)
            lines = [
                f"Era            : {plan.era_label}",
                f"HyperSAT Status: {'SAT (Conflict-Free)' if plan.sat_ok else 'FALLBACK'}",
                f"GFX Backend    : {plan.gfx_backend}",
                f"Box64 Dynarec  : {plan.use_box64}  |  Wine WoW64: {plan.use_wine_wow64}  |  otvdm Win16: {plan.use_otvdm_win16}",
                f"Min Swap Target: {plan.min_swap_mb} MB",
                "",
                "[BOX64 ENVIRONMENT]",
            ]
            for k, v in plan.box64_env.items():
                lines.append(f"  {k}={v}")
            lines.append("")
            lines.append("[WINE / GFX ENVIRONMENT]")
            for k, v in plan.wine_env.items():
                lines.append(f"  {k}={v}")
            if plan.extra_cli_flags:
                lines.append("")
                lines.append("[CHROMIUM / WIN11 BENCHMARK FLAGS]")
                lines.append("  " + " ".join(plan.extra_cli_flags))
            self.tune_tv.get_buffer().set_text("\n".join(lines))

        def _selected_bottle(self) -> Optional[Tuple[str, str]]:
            sel = self.apps_view.get_selection()
            model, it = sel.get_selected()
            if it is None:
                return None
            return model[it][0], model[it][4]

        def on_drop_uri(self, _widget, _ctx, _x, _y, data, _info, _time) -> None:
            uris = data.get_uris()
            if uris:
                p = Path(uris[0].replace("file://", ""))
                self.inst_path_entry.set_text(str(p))
                self.inst_name_entry.set_text(p.stem)
                self.era_combo.set_active_id(detect_exe_era(p))
                self.nb.set_current_page(1)

        def on_pick_installer(self, *_) -> None:
            dlg = Gtk.FileChooserDialog(title="Choose Windows .EXE / .MSI / .ZIP", parent=self, action=Gtk.FileChooserAction.OPEN)
            dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
            if dlg.run() == Gtk.ResponseType.OK:
                p = Path(dlg.get_filename())
                self.inst_path_entry.set_text(str(p))
                if not self.inst_name_entry.get_text().strip():
                    self.inst_name_entry.set_text(p.stem)
                self.era_combo.set_active_id(detect_exe_era(p))
            dlg.destroy()

        def on_auto_detect_era(self, *_) -> None:
            txt = self.inst_path_entry.get_text().strip()
            if txt:
                era = detect_exe_era(Path(txt))
                self.era_combo.set_active_id(era)
                self.set_progress(0.0, f"Detected binary target: {ERA_LABELS.get(era, era)}")

        def on_setup_all(self, *_) -> None:
            def _work() -> None:
                try:
                    ok = install_all_pi400_runtimes(self.log, self.set_progress)
                    GLib.idle_add(self.refresh_runtimes)
                    self.set_progress(1.0, "Pi 400 runtimes ready!" if ok else "Partial setup (check Logs tab).")
                except Exception as exc:
                    self.log(f"ERROR: {exc}")
                    self.set_progress(0.0, f"Setup error: {exc}")
            threading.Thread(target=_work, daemon=True).start()

        def on_run_install(self, *_) -> None:
            p = Path(self.inst_path_entry.get_text().strip())
            name = self.inst_name_entry.get_text().strip() or p.stem
            era = self.era_combo.get_active_id() or "win11"
            dtop = self.chk_desktop.get_active()
            if not p.exists():
                self.set_progress(0.0, "Pick a valid .exe, .msi, or .zip file first.")
                return
            def _work() -> None:
                try:
                    self.set_progress(0.3, f"Installing {name} ({era})...")
                    install_windows_program(p, name, era=era, log=self.log, create_desktop=dtop)
                    GLib.idle_add(self.refresh_apps)
                    self.set_progress(1.0, f"Installed {name} + shortcuts created!")
                except Exception as exc:
                    self.log(f"INSTALL ERROR: {exc}")
                    self.set_progress(0.0, f"Install error: {exc}")
            threading.Thread(target=_work, daemon=True).start()

        def on_download_install_recipe(self, *_) -> None:
            sel = self.store_view.get_selection()
            model, it = sel.get_selected()
            if it is None:
                return
            rid = model[it][4]
            recipe = next((r for r in BENCHMARK_CATALOG if r.id == rid), None)
            if recipe is None:
                return
            def _work() -> None:
                try:
                    dest = downloads_dir() / recipe.filename
                    if not dest.exists():
                        download_file_stream(
                            recipe.url,
                            dest,
                            self.log,
                            lambda f: self.set_progress(0.1 + f * 0.5, f"Downloading {recipe.name}..."),
                        )
                    self.set_progress(0.7, f"Provisioning {recipe.name} bottle...")
                    install_windows_program(dest, recipe.name, era=recipe.era, recipe=recipe, log=self.log, create_desktop=True)
                    GLib.idle_add(self.refresh_apps)
                    self.set_progress(1.0, f"{recipe.name} ready on Desktop & Start Menu!")
                except Exception as exc:
                    self.log(f"STORE ERROR: {exc}")
                    self.set_progress(0.0, f"Error: {exc}")
            threading.Thread(target=_work, daemon=True).start()

        def on_launch_selected(self, *_) -> None:
            picked = self._selected_bottle()
            if not picked:
                return
            name, bdir = picked
            def _work() -> None:
                self.set_progress(0.5, f"Running {name}...")
                try:
                    rc = launch_bottle(bdir, self.log)
                    self.set_progress(1.0, f"{name} exited cleanly (code {rc})")
                except Exception as exc:
                    self.log(f"LAUNCH ERROR: {exc}")
                    self.set_progress(0.0, f"Launch error: {exc}")
            threading.Thread(target=_work, daemon=True).start()

        def on_pin_selected(self, *_) -> None:
            picked = self._selected_bottle()
            if not picked:
                return
            import json
            meta = json.loads((Path(picked[1]) / "hyperwine_bottle.json").read_text(encoding="utf-8"))
            create_bottle_shortcuts(meta, create_desktop=True)
            self.set_progress(1.0, f"Created Start Menu & Desktop icon for {meta['name']}")

        def on_backup_selected(self, *_) -> None:
            picked = self._selected_bottle()
            if not picked:
                return
            name, bdir = picked
            ext = ".ptz" if shutil.which("ptz") else ".tar.gz"
            out = Path.home() / f"{Path(bdir).name}{ext}"
            threading.Thread(target=lambda: backup_bottle_archive(Path(bdir), out, self.log), daemon=True).start()
            self.set_progress(1.0, f"Backing up {name} -> {out}")

        def on_delete_selected(self, *_) -> None:
            picked = self._selected_bottle()
            if not picked:
                return
            shutil.rmtree(picked[1], ignore_errors=True)
            self.refresh_apps()
            self.set_progress(1.0, f"Removed bottle {picked[0]}")

    win = HyperWineWindow()
    win.show_all()
    Gtk.main()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="hyperwine-studio")
    ap.add_argument("target", nargs="?", help="Optional .exe/.msi/.zip or bottle")
    ap.add_argument("--era", help="win11|win10|win7|winxp|win98|win95|win31")
    ap.add_argument("--launch", help="Launch installed bottle slug directly")
    ap.add_argument("--install", help="Headless install Windows .exe/.msi/.zip into bottle")
    ap.add_argument("--setup-all", action="store_true", help="Download & configure Pi 400 Wine/Box64/otvdm/cnc-ddraw")
    ap.add_argument("--solve", help="Print HyperSAT JSON-like runtime plan for given era")
    ap.add_argument("--self-test", action="store_true", help="Run headless verification tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.solve:
        p = solve_pi400_runtime_plan(args.solve, has_vulkan_v3dv=True, is_chromium_like=(args.solve.lower() in ("win11", "chrome")))
        print(f"ERA={p.era_label} SAT={p.sat_ok} GFX={p.gfx_backend} SWAP>={p.min_swap_mb}MB BOX64={p.box64_env} WINE={p.wine_env}")
        return 0 if p.sat_ok else 1
    if args.setup_all:
        return 0 if install_all_pi400_runtimes(print) else 1
    if args.launch:
        return launch_bottle(args.launch, print)
    if args.install:
        ip = Path(args.install)
        install_windows_program(ip, ip.stem, era=args.era, log=print)
        return 0
    return launch_gtk_gui(Path(args.target) if args.target else None, args.era)


if __name__ == "__main__":
    raise SystemExit(main())
