//! HyperUnreal v2.0.0 — Lightweight Native Win32 GUI Dashboard (Zero External Crates).
//!
//! `fan_out = 5`: `crate::hyper_unreal_core`, `crate::hyper_unreal_dev`,
//! `crate::hyper_unreal_pkg`, `crate::hyper_unreal_tsr`, `crate::ide_win32`.

#[cfg(windows)]
mod win_gui {
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::hyper_unreal_compat::{
        apply_zen_ddc_config, audit_vcs_and_precook, export_uat_shipping_script,
        format_vcs_precook,
    };
    use crate::hyper_unreal_core::{
        apply_ubt_boost, default_ubt_config_path, export_ue_defender_script, format_hu_audit,
        prewarm_unreal_workspace, probe_hyper_unreal_host, restore_ubt_config,
        run_hyper_unreal_doctor, HYPER_UNREAL_VERSION,
    };
    use crate::hyper_unreal_dev::{
        apply_pso_kit, audit_cpp_project, format_cpp_audit, format_tree_opt,
        govern_ue_processes_once, opt_project_tree,
    };
    use crate::hyper_unreal_path::{apply_hyperpath_to_project, solve_hyperpath_plan};
    use crate::hyper_unreal_pkg::{
        apply_pkg_size_config, audit_ue_package_dir, format_pkg_audit,
    };
    use crate::hyper_unreal_tsr::{
        apply_tsr_to_project, install_plugin_to_project, restore_project_configs,
        solve_ue_tsr_plan, TsrPreset,
    };
    use crate::ide_win32::{to_wide, HWND, LPARAM, LRESULT, MSG, WNDCLASSEXW, WPARAM};

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_BORDER: u32 = 0x0080_0000;
    const WS_VSCROLL: u32 = 0x0020_0000;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_READONLY: u32 = 0x0800;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_COMMAND: u32 = 0x0111;
    const WM_SETFONT: u32 = 0x0030;
    const EM_SETLIMITTEXT: u32 = 0x00C5;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;

    const ID_PATH: usize = 100;
    const ID_BROWSE: usize = 101;
    const ID_AUDIT: usize = 201;
    const ID_DOCTOR: usize = 202;
    const ID_UBT: usize = 203;
    const ID_TSR: usize = 204;
    const ID_PSO: usize = 205;
    const ID_PLUGIN: usize = 206;
    const ID_CPP: usize = 207;
    const ID_OPTTREE: usize = 208;
    const ID_PKG: usize = 209;
    const ID_PREWARM: usize = 210;
    const ID_GOVERN: usize = 211;
    const ID_RESTORE: usize = 212;
    const ID_VCS: usize = 213;
    const ID_UAT: usize = 214;
    const ID_ZEN: usize = 215;
    const ID_LUMEN: usize = 216;
    const ID_OPTPKG: usize = 217;
    const ID_DEFENDER: usize = 218;
    const ID_LOG: usize = 300;

    #[repr(C)]
    struct BrowseInfoW {
        hwnd_owner: HWND,
        pidl_root: *mut c_void,
        psz_display_name: *mut u16,
        lpsz_title: *const u16,
        ul_flags: u32,
        lpfn: *mut c_void,
        l_param: LPARAM,
        i_image: i32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(hmod: isize, sym: *const u8) -> *const c_void;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(
            ex: u32,
            cls: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: HWND,
            menu: *mut c_void,
            inst: *mut c_void,
            param: *mut c_void,
        ) -> HWND;
        fn DefWindowProcW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn GetMessageW(msg: *mut MSG, hwnd: HWND, mn: u32, mx: u32) -> i32;
        fn TranslateMessage(msg: *const MSG) -> i32;
        fn DispatchMessageW(msg: *const MSG) -> LRESULT;
        fn PostQuitMessage(code: i32);
        fn GetWindowTextW(hwnd: HWND, buf: *mut u16, max: i32) -> i32;
        fn SetWindowTextW(hwnd: HWND, text: *const u16) -> i32;
        fn SendMessageW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn GetSysColorBrush(idx: i32) -> *mut c_void;
        fn LoadCursorW(inst: *mut c_void, name: *const u16) -> *mut c_void;
        fn MoveWindow(hwnd: HWND, x: i32, y: i32, w: i32, h: i32, repaint: i32) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateFontW(
            height: i32,
            width: i32,
            escapement: i32,
            orientation: i32,
            weight: i32,
            italic: u32,
            underline: u32,
            strikeout: u32,
            charset: u32,
            out_prec: u32,
            clip_prec: u32,
            quality: u32,
            pitch_family: u32,
            face: *const u16,
        ) -> *mut c_void;
        fn DeleteObject(obj: *mut c_void) -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(bi: *mut BrowseInfoW) -> *mut c_void;
        fn SHGetPathFromIDListW(pidl: *const c_void, path: *mut u16) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoUninitialize();
        fn CoTaskMemFree(p: *mut c_void);
    }

    static H_PATH: AtomicUsize = AtomicUsize::new(0);
    static H_BROWSE: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);

    #[inline]
    fn sc(px: i32, dpi: i32) -> i32 {
        (px * dpi + 48) / 96
    }

    unsafe fn query_hwnd_dpi(hwnd: HWND) -> i32 {
        type FnGetDpi = unsafe extern "system" fn(HWND) -> u32;
        let u32_mod = GetModuleHandleW(to_wide("user32.dll").as_ptr());
        if !u32_mod.is_null() {
            let p = GetProcAddress(u32_mod as isize, c"GetDpiForWindow".as_ptr().cast());
            if !p.is_null() {
                // SAFETY: `p` is non-null `GetDpiForWindow` from `user32.dll`.
                let f: FnGetDpi = std::mem::transmute_copy(&p);
                let d = f(hwnd) as i32;
                if (72..=384).contains(&d) {
                    return d;
                }
            }
        }
        96
    }

    unsafe fn get_project_dir() -> PathBuf {
        let hp = H_PATH.load(Ordering::Relaxed) as HWND;
        if hp.is_null() {
            return std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        }
        let mut buf = [0u16; 1024];
        let n = GetWindowTextW(hp, buf.as_mut_ptr(), 1024);
        if n > 0 {
            let s = String::from_utf16_lossy(&buf[..n as usize])
                .trim()
                .trim_matches('"')
                .trim()
                .to_string();
            if !s.is_empty() {
                return PathBuf::from(s);
            }
        }
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    unsafe fn set_log(text: &str) {
        let hl = H_LOG.load(Ordering::Relaxed) as HWND;
        if hl.is_null() {
            return;
        }
        let norm = text.replace("\r\n", "\n").replace('\n', "\r\n");
        let w = to_wide(&norm);
        SetWindowTextW(hl, w.as_ptr());
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_DESTROY => {
                let fu = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void;
                let fm = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void;
                if !fu.is_null() {
                    DeleteObject(fu);
                }
                if !fm.is_null() {
                    DeleteObject(fm);
                }
                H_PATH.store(0, Ordering::Relaxed);
                H_BROWSE.store(0, Ordering::Relaxed);
                H_LOG.store(0, Ordering::Relaxed);
                PostQuitMessage(0);
                0
            }
            WM_SIZE => {
                let cw = (lp as usize & 0xFFFF) as i32;
                let ch = ((lp as usize >> 16) & 0xFFFF) as i32;
                let dpi = CUR_DPI.load(Ordering::Relaxed) as i32;
                if cw >= sc(320, dpi) && ch >= sc(260, dpi) {
                    let hp = H_PATH.load(Ordering::Relaxed) as HWND;
                    let hb = H_BROWSE.load(Ordering::Relaxed) as HWND;
                    let hl = H_LOG.load(Ordering::Relaxed) as HWND;
                    let edit_w = (cw - sc(200, dpi) - sc(110, dpi)).max(sc(100, dpi));
                    if !hp.is_null() {
                        MoveWindow(hp, sc(200, dpi), sc(12, dpi), edit_w, sc(26, dpi), 1);
                    }
                    if !hb.is_null() {
                        MoveWindow(hb, sc(208, dpi) + edit_w, sc(12, dpi), sc(86, dpi), sc(26, dpi), 1);
                    }
                    if !hl.is_null() {
                        MoveWindow(hl, sc(14, dpi), sc(156, dpi), (cw - sc(28, dpi)).max(sc(200, dpi)), (ch - sc(170, dpi)).max(sc(80, dpi)), 1);
                    }
                }
                0
            }
            WM_COMMAND => {
                let notif = (wp >> 16) & 0xFFFF;
                if notif != 0 {
                    return 0;
                }
                let id = wp & 0xFFFF;
                let dir = get_project_dir();
                match id {
                    ID_BROWSE => {
                        let mut disp = [0u16; 260];
                        let title = to_wide("Select UE5 Project Folder");
                        let mut bi = BrowseInfoW {
                            hwnd_owner: hwnd,
                            pidl_root: null_mut(),
                            psz_display_name: disp.as_mut_ptr(),
                            lpsz_title: title.as_ptr(),
                            ul_flags: 0x0041, // BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE
                            lpfn: null_mut(),
                            l_param: 0,
                            i_image: 0,
                        };
                        let pidl = SHBrowseForFolderW(&mut bi);
                        if !pidl.is_null() {
                            let mut out = [0u16; 1024];
                            if SHGetPathFromIDListW(pidl, out.as_mut_ptr()) != 0 {
                                let end = out.iter().position(|&c| c == 0).unwrap_or(1024);
                                let s = String::from_utf16_lossy(&out[..end]);
                                let ws = to_wide(&s);
                                let hp = H_PATH.load(Ordering::Relaxed) as HWND;
                                if !hp.is_null() {
                                    SetWindowTextW(hp, ws.as_ptr());
                                }
                            }
                            CoTaskMemFree(pidl);
                        }
                    }
                    ID_AUDIT => set_log(&format_hu_audit(&probe_hyper_unreal_host(None))),
                    ID_DOCTOR => set_log(&run_hyper_unreal_doctor(&dir, None)),
                    ID_UBT => match apply_ubt_boost(&default_ubt_config_path(), None, false) {
                        Ok(r) => set_log(&format!("UBT Boost Applied:\nConfig: {}\nJobs: {}\nMemory/Action: {} MiB\nUBA: {}", r.config_path, r.jobs, r.memory_per_action_mb, r.enable_uba)),
                        Err(e) => set_log(&format!("UBT Boost Error: {e}")),
                    },
                    ID_TSR => {
                        let plan = solve_ue_tsr_plan(TsrPreset::Balanced);
                        match apply_tsr_to_project(&dir, &plan) {
                            Ok(ini) => set_log(&format!("Applied TSR-Ultra ({}) to:\n{}\nScale: {}% | LOD Bias: {:.3}", plan.vendor.label(), ini, plan.screen_pct, plan.mip_lod_bias)),
                            Err(e) => set_log(&format!("TSR Apply Error: {e}")),
                        }
                    }
                    ID_PSO => match apply_pso_kit(&dir) {
                        Ok((ini, ps1)) => set_log(&format!("PSO Kit Applied:\nINI: {ini}\nScript: {ps1}")),
                        Err(e) => set_log(&format!("PSO Kit Error: {e}")),
                    },
                    ID_PLUGIN => match install_plugin_to_project(&dir) {
                        Ok(p) => set_log(&format!("Installed HyperUnrealBoost v{HYPER_UNREAL_VERSION} (22 files):\n{p}")),
                        Err(e) => set_log(&format!("Install Plugin Error: {e}")),
                    },
                    ID_LUMEN => {
                        let plan = solve_hyperpath_plan("balanced", None);
                        match apply_hyperpath_to_project(&dir, &plan) {
                            Ok(ini) => set_log(&format!(
                                "HyperPath v{HYPER_UNREAL_VERSION} Applied ({}, scale={}%, hw_rt={}, lm={}, pyr={}, resv={}, ibp={:.2}, vrrt2x={}):\n{ini}",
                                plan.preset, plan.internal_scale_pct, plan.hw_ray_tracing, plan.hw_lighting_mode,
                                plan.pyramid_levels, plan.reservoir_temporal_cap, plan.ibp_strength, plan.vrrt_adaptive_2x
                            )),
                            Err(e) => set_log(&format!("HyperPath Error: {e}")),
                        }
                    },
                    ID_OPTPKG => match apply_pkg_size_config(&dir, false) {
                        Ok(ini) => set_log(&format!("Package Size Tuning Applied (IoStore + Oodle + Shared Shaders):\n{ini}")),
                        Err(e) => set_log(&format!("Optimize Pkg Error: {e}")),
                    },
                    ID_DEFENDER => match export_ue_defender_script(&dir) {
                        Ok(p) => set_log(&format!("Exported UE5 Defender Exclusion Script:\n{p}\nRun elevated PowerShell to review & apply.")),
                        Err(e) => set_log(&format!("Defender Script Error: {e}")),
                    },
                    ID_VCS => match audit_vcs_and_precook(&dir, false) {
                        Ok(r) => set_log(&format_vcs_precook(&r)),
                        Err(e) => set_log(&format!("VCS Audit Error: {e}")),
                    },
                    ID_UAT => match export_uat_shipping_script(&dir, true) {
                        Ok(p) => set_log(&format!("Exported RunUAT Shipping Script:\n{p}")),
                        Err(e) => set_log(&format!("UAT Export Error: {e}")),
                    },
                    ID_ZEN => match apply_zen_ddc_config(&dir, &dir.join("DerivedDataCache")) {
                        Ok(ini) => set_log(&format!("Updated DDC config in:\n{ini}")),
                        Err(e) => set_log(&format!("Zen DDC Error: {e}")),
                    },
                    ID_CPP => match audit_cpp_project(&dir) {
                        Ok(r) => set_log(&format_cpp_audit(&r)),
                        Err(e) => set_log(&format!("C++ Audit Error: {e}")),
                    },
                    ID_OPTTREE => match opt_project_tree(&dir, "fma") {
                        Ok(r) => set_log(&format_tree_opt(&r)),
                        Err(e) => set_log(&format!("Tree Opt Error: {e}")),
                    },
                    ID_PKG => match audit_ue_package_dir(&dir) {
                        Ok(r) => set_log(&format_pkg_audit(&r)),
                        Err(e) => set_log(&format!("Pkg Audit Error: {e}")),
                    },
                    ID_PREWARM => {
                        let r = prewarm_unreal_workspace(&dir, 256);
                        set_log(&format!("Standby Prewarm (QD={}):\nWarmed: {}/{} files ({:.2} MiB in {:.1} ms, {:.1} MiB/s)\nPrefetchVM hits: {}", r.worker_threads, r.files_warmed, r.files_found, r.warmed_mb, r.elapsed_ms, r.throughput_mb_s, r.prefetch_api_hits));
                    }
                    ID_GOVERN => set_log(&format!("Hybrid Governor Tick:\n{}", govern_ue_processes_once().summary)),
                    ID_RESTORE => {
                        let u = restore_ubt_config(&default_ubt_config_path())
                            .unwrap_or_else(|e| format!("Error: {e}"));
                        let p = restore_project_configs(&dir)
                            .unwrap_or_else(|e| format!("Error: {e}"));
                        set_log(&format!("Restore Complete:\nUBT: {u}\nProject: {p}"));
                    }
                    _ => {}
                }
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    pub fn launch_hyper_unreal_gui() -> i32 {
        unsafe {
            crate::deep_hw::enable_per_monitor_dpi_v2();
            let _ = CoInitializeEx(null_mut(), 2); // COINIT_APARTMENTTHREADED for SHBrowseForFolderW
            let inst = GetModuleHandleW(null());
            let cls = to_wide("HyperUnrealDashWnd");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 3,
                lpfnWndProc: wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: inst,
                hIcon: null_mut(),
                hCursor: LoadCursorW(null_mut(), 32512usize as *const u16),
                hbrBackground: GetSysColorBrush(15),
                lpszMenuName: null(),
                lpszClassName: cls.as_ptr(),
                hIconSm: null_mut(),
            };
            RegisterClassExW(&wc);
            let title = to_wide(&format!(
                "HyperUnreal v{HYPER_UNREAL_VERSION} — AMD & NVIDIA UE5 Optimizer Dashboard"
            ));
            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                920,
                600,
                null_mut(),
                null_mut(),
                inst,
                null_mut(),
            );
            if hwnd.is_null() {
                CoUninitialize();
                return 1;
            }
            let dpi = query_hwnd_dpi(hwnd);
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            MoveWindow(hwnd, sc(120, dpi), sc(80, dpi), sc(920, dpi), sc(600, dpi), 0);
            let ui_font = CreateFontW(-sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mono_font = CreateFontW(-sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_font as usize, Ordering::Relaxed);
            H_FONT_MONO.store(mono_font as usize, Ordering::Relaxed);
            let lbl_cls = to_wide("STATIC");
            let edit_cls = to_wide("EDIT");
            let btn_cls = to_wide("BUTTON");

            let lbl = CreateWindowExW(0, lbl_cls.as_ptr(), to_wide("UE5 Project / Package Folder:").as_ptr(), WS_CHILD | WS_VISIBLE, sc(14, dpi), sc(16, dpi), sc(185, dpi), sc(22, dpi), hwnd, null_mut(), inst, null_mut());
            SendMessageW(lbl, WM_SETFONT, ui_font as usize, 1);

            let cur_dir = std::env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| ".".to_string());
            let hp = CreateWindowExW(0, edit_cls.as_ptr(), to_wide(&cur_dir).as_ptr(), WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, sc(200, dpi), sc(12, dpi), sc(600, dpi), sc(26, dpi), hwnd, ID_PATH as *mut c_void, inst, null_mut());
            SendMessageW(hp, WM_SETFONT, ui_font as usize, 1);
            H_PATH.store(hp as usize, Ordering::Relaxed);

            let browse = CreateWindowExW(0, btn_cls.as_ptr(), to_wide("Browse...").as_ptr(), WS_CHILD | WS_VISIBLE, sc(808, dpi), sc(12, dpi), sc(86, dpi), sc(26, dpi), hwnd, ID_BROWSE as *mut c_void, inst, null_mut());
            SendMessageW(browse, WM_SETFONT, ui_font as usize, 1);
            H_BROWSE.store(browse as usize, Ordering::Relaxed);

            let buttons: [(usize, &str, i32, i32); 18] = [
                (ID_AUDIT,    "Audit Host",      14,  50),
                (ID_DOCTOR,   "Doctor",          162, 50),
                (ID_UBT,      "Boost UBT",       310, 50),
                (ID_TSR,      "Apply TSR-Ultra", 458, 50),
                (ID_PSO,      "Apply PSO Kit",   606, 50),
                (ID_PLUGIN,   "Install Plugin",  754, 50),
                (ID_CPP,      "Audit C++",       14,  84),
                (ID_OPTTREE,  "Opt HLSL/C++",    162, 84),
                (ID_PKG,      "Audit Package",   310, 84),
                (ID_PREWARM,  "Prewarm Standby", 458, 84),
                (ID_GOVERN,   "Govern Once",     606, 84),
                (ID_RESTORE,  "Restore Backups", 754, 84),
                (ID_VCS,      "Audit VCS",       14,  118),
                (ID_UAT,      "Export RunUAT",   162, 118),
                (ID_ZEN,      "Zen DDC Tune",    310, 118),
                (ID_LUMEN,    "Apply HyperPath", 458, 118),
                (ID_OPTPKG,   "Optimize Pkg",    606, 118),
                (ID_DEFENDER, "Defender Script", 754, 118),
            ];
            for (id, text, x, y) in buttons {
                let b = CreateWindowExW(0, btn_cls.as_ptr(), to_wide(text).as_ptr(), WS_CHILD | WS_VISIBLE, sc(x, dpi), sc(y, dpi), sc(140, dpi), sc(28, dpi), hwnd, id as *mut c_void, inst, null_mut());
                SendMessageW(b, WM_SETFONT, ui_font as usize, 1);
            }

            let hl = CreateWindowExW(
                0,
                edit_cls.as_ptr(),
                to_wide(&format!(
                    "HyperUnreal v{HYPER_UNREAL_VERSION} ready.\r\nSelect a UE5 project folder and click any tool button above."
                ))
                .as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY,
                sc(14, dpi),
                sc(156, dpi),
                sc(880, dpi),
                sc(386, dpi),
                hwnd,
                ID_LOG as *mut c_void,
                inst,
                null_mut(),
            );
            SendMessageW(hl, WM_SETFONT, mono_font as usize, 1);
            SendMessageW(hl, EM_SETLIMITTEXT, 512 * 1024, 0);
            H_LOG.store(hl as usize, Ordering::Relaxed);

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            CoUninitialize();
            0
        }
    }
}

pub fn run_hyper_unreal_gui() -> i32 {
    #[cfg(windows)]
    {
        win_gui::launch_hyper_unreal_gui()
    }
    #[cfg(not(windows))]
    {
        eprintln!("HyperUnreal GUI requires Windows");
        1
    }
}
