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
        apply_ubt_boost, default_ubt_config_path, format_hu_audit, prewarm_unreal_workspace,
        probe_hyper_unreal_host, restore_ubt_config, run_hyper_unreal_doctor, HYPER_UNREAL_VERSION,
    };
    use crate::hyper_unreal_dev::{
        apply_pso_kit, audit_cpp_project, format_cpp_audit, format_tree_opt,
        govern_ue_processes_once, opt_project_tree,
    };
    use crate::hyper_unreal_pkg::{audit_ue_package_dir, format_pkg_audit};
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
        fn GetStockObject(i: i32) -> *mut c_void;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(bi: *mut BrowseInfoW) -> *mut c_void;
        fn SHGetPathFromIDListW(pidl: *const c_void, path: *mut u16) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoTaskMemFree(p: *mut c_void);
    }

    static H_PATH: AtomicUsize = AtomicUsize::new(0);
    static H_BROWSE: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);

    unsafe fn get_project_dir() -> PathBuf {
        let hp = H_PATH.load(Ordering::Relaxed) as HWND;
        if hp.is_null() {
            return std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        }
        let mut buf = [0u16; 1024];
        let n = GetWindowTextW(hp, buf.as_mut_ptr(), 1024);
        if n > 0 {
            let s = String::from_utf16_lossy(&buf[..n as usize]).trim().to_string();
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
        let norm = text.replace('\n', "\r\n");
        let w = to_wide(&norm);
        SetWindowTextW(hl, w.as_ptr());
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            WM_SIZE => {
                let cw = (lp as usize & 0xFFFF) as i32;
                let ch = ((lp as usize >> 16) & 0xFFFF) as i32;
                if cw >= 320 && ch >= 260 {
                    let hp = H_PATH.load(Ordering::Relaxed) as HWND;
                    let hb = H_BROWSE.load(Ordering::Relaxed) as HWND;
                    let hl = H_LOG.load(Ordering::Relaxed) as HWND;
                    let edit_w = (cw - 200 - 110).max(100);
                    if !hp.is_null() {
                        MoveWindow(hp, 200, 12, edit_w, 26, 1);
                    }
                    if !hb.is_null() {
                        MoveWindow(hb, 208 + edit_w, 12, 86, 26, 1);
                    }
                    if !hl.is_null() {
                        MoveWindow(hl, 14, 156, (cw - 28).max(200), (ch - 170).max(80), 1);
                    }
                }
                0
            }
            WM_COMMAND => {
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
                        Ok(p) => set_log(&format!("Installed HyperUnrealBoost v3.2 (13 files):\n{p}")),
                        Err(e) => set_log(&format!("Install Plugin Error: {e}")),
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
                        let u = restore_ubt_config(&default_ubt_config_path()).unwrap_or_default();
                        let p = restore_project_configs(&dir).unwrap_or_default();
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
                return 1;
            }
            let ui_font = GetStockObject(17); // DEFAULT_GUI_FONT
            let mono_font = GetStockObject(13); // SYSTEM_FIXED_FONT
            let lbl_cls = to_wide("STATIC");
            let edit_cls = to_wide("EDIT");
            let btn_cls = to_wide("BUTTON");

            let lbl = CreateWindowExW(0, lbl_cls.as_ptr(), to_wide("UE5 Project / Package Folder:").as_ptr(), WS_CHILD | WS_VISIBLE, 14, 16, 185, 22, hwnd, null_mut(), inst, null_mut());
            SendMessageW(lbl, WM_SETFONT, ui_font as usize, 1);

            let cur_dir = std::env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| ".".to_string());
            let hp = CreateWindowExW(0, edit_cls.as_ptr(), to_wide(&cur_dir).as_ptr(), WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, 200, 12, 600, 26, hwnd, ID_PATH as *mut c_void, inst, null_mut());
            SendMessageW(hp, WM_SETFONT, ui_font as usize, 1);
            H_PATH.store(hp as usize, Ordering::Relaxed);

            let browse = CreateWindowExW(0, btn_cls.as_ptr(), to_wide("Browse...").as_ptr(), WS_CHILD | WS_VISIBLE, 808, 12, 86, 26, hwnd, ID_BROWSE as *mut c_void, inst, null_mut());
            SendMessageW(browse, WM_SETFONT, ui_font as usize, 1);
            H_BROWSE.store(browse as usize, Ordering::Relaxed);

            let buttons: [(usize, &str, i32, i32); 15] = [
                (ID_AUDIT,   "Audit Host",      14,  50),
                (ID_DOCTOR,  "Doctor",          162, 50),
                (ID_UBT,     "Boost UBT",       310, 50),
                (ID_TSR,     "Apply TSR-Ultra", 458, 50),
                (ID_PSO,     "Apply PSO Kit",   606, 50),
                (ID_PLUGIN,  "Install Plug v3.2", 754, 50),
                (ID_CPP,     "Audit C++",       14,  84),
                (ID_OPTTREE, "Opt HLSL/C++",    162, 84),
                (ID_PKG,     "Audit Package",   310, 84),
                (ID_PREWARM, "Prewarm Standby", 458, 84),
                (ID_GOVERN,  "Govern Once",     606, 84),
                (ID_RESTORE, "Restore Backups", 754, 84),
                (ID_VCS,     "Audit VCS",       14,  118),
                (ID_UAT,     "Export RunUAT",   162, 118),
                (ID_ZEN,     "Zen DDC Tune",    310, 118),
            ];
            for (id, text, x, y) in buttons {
                let b = CreateWindowExW(0, btn_cls.as_ptr(), to_wide(text).as_ptr(), WS_CHILD | WS_VISIBLE, x, y, 140, 28, hwnd, id as *mut c_void, inst, null_mut());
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
                14,
                156,
                880,
                386,
                hwnd,
                ID_LOG as *mut c_void,
                inst,
                null_mut(),
            );
            SendMessageW(hl, WM_SETFONT, mono_font as usize, 1);
            H_LOG.store(hl as usize, Ordering::Relaxed);

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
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
