//! TuxKartBoost-RTX v1.0.0 — Console-Free Per-Monitor DPI v2 Win32 Dashboard.

#[cfg(windows)]
mod win_gui {
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::ide_win32::{to_wide, UpdateWindow, HWND, LPARAM, LRESULT, MSG, WNDCLASSEXW, WPARAM};
    use crate::tuxkart_rtx_core::{
        apply_stk_user_config, audit_host_and_stk_with_override, build_stk_rtx_overlay_for_tier,
        default_overlay_root, format_audit_report, is_stk_running, launch_stk_boosted,
        prewarm_stk_rtx_caches, restore_stk_user_config, run_self_test, solve_tuxkart_rtx_plan,
        TkGfxProfile, TkPhysicsPreset, TUXKART_RTX_VERSION,
    };

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_BORDER: u32 = 0x0080_0000;
    const WS_VSCROLL: u32 = 0x0020_0000;
    const WS_HSCROLL: u32 = 0x0010_0000;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const ES_READONLY: u32 = 0x0800;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_CLOSE: u32 = 0x0010;
    const WM_DPICHANGED: u32 = 0x02E0;
    const WM_COMMAND: u32 = 0x0111;
    const WM_SETFONT: u32 = 0x0030;
    const EM_SETLIMITTEXT: u32 = 0x00C5;
    const SPI_GETWORKAREA: u32 = 0x0030;
    const BN_CLICKED: usize = 0;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;

    const ID_GFX_RTX144: usize = 101;
    const ID_GFX_4K: usize = 102;
    const ID_GFX_ESPORTS: usize = 103;
    const ID_GFX_BAL: usize = 104;
    const ID_AUDIT: usize = 105;
    const ID_PH_ONLINE: usize = 201;
    const ID_PH_PROGRIP: usize = 202;
    const ID_PH_TURBO: usize = 203;
    const ID_PH_HEAVY: usize = 204;
    const ID_APPLY: usize = 301;
    const ID_PREWARM: usize = 302;
    const ID_LAUNCH: usize = 303;
    const ID_RESTORE: usize = 304;
    const ID_SELF_TEST: usize = 305;
    const ID_STATUS_LBL: usize = 501;
    const ID_LOG: usize = 502;

    const WIN_CLS_NAME: &str = "TuxKartBoostRtxDashboard";
    const BASE_W: i32 = 960;
    const BASE_H: i32 = 660;
    const LAYOUT: &[(usize, i32, i32, i32, i32)] = &[
        (ID_STATUS_LBL, 14, 12, 920, 20),
        (ID_GFX_RTX144, 14, 40, 178, 28), (ID_GFX_4K, 200, 40, 178, 28), (ID_GFX_ESPORTS, 386, 40, 178, 28), (ID_GFX_BAL, 572, 40, 178, 28), (ID_AUDIT, 758, 40, 176, 28),
        (ID_PH_ONLINE, 14, 76, 224, 28), (ID_PH_PROGRIP, 246, 76, 224, 28), (ID_PH_TURBO, 478, 76, 224, 28), (ID_PH_HEAVY, 710, 76, 224, 28),
        (ID_APPLY, 14, 112, 178, 28), (ID_PREWARM, 200, 112, 178, 28), (ID_LAUNCH, 386, 112, 178, 28), (ID_RESTORE, 572, 112, 178, 28), (ID_SELF_TEST, 758, 112, 176, 28),
    ];

    #[repr(C)] #[derive(Default)] struct TkRect { left: i32, top: i32, right: i32, bottom: i32 }
    #[link(name = "kernel32")] extern "system" { fn GetModuleHandleW(n: *const u16) -> *mut c_void; fn GetProcAddress(h: isize, s: *const u8) -> *const c_void; fn GetConsoleProcessList(l: *mut u32, c: u32) -> u32; fn FreeConsole() -> i32; }
    #[link(name = "user32")] extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(ex: u32, cls: *const u16, n: *const u16, st: u32, x: i32, y: i32, w: i32, h: i32, p: HWND, m: *mut c_void, i: *mut c_void, pr: *mut c_void) -> HWND;
        fn DefWindowProcW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn GetMessageW(m: *mut MSG, h: HWND, a: u32, b: u32) -> i32;
        fn TranslateMessage(m: *const MSG) -> i32;
        fn DispatchMessageW(m: *const MSG) -> LRESULT;
        fn PostQuitMessage(c: i32);
        fn PostMessageW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> i32;
        fn FindWindowW(cls: *const u16, t: *const u16) -> HWND;
        fn SetWindowTextW(h: HWND, t: *const u16) -> i32;
        fn SendMessageW(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn MoveWindow(h: HWND, x: i32, y: i32, w: i32, hh: i32, r: i32) -> i32;
        fn GetDlgItem(h: HWND, id: i32) -> HWND;
        fn LoadCursorW(i: *mut c_void, n: *const u16) -> *mut c_void;
        fn LoadImageW(i: *mut c_void, n: *const u16, ty: u32, cx: i32, cy: i32, l: u32) -> *mut c_void;
        fn DestroyIcon(h: *mut c_void) -> i32;
        fn GetSystemMetrics(i: i32) -> i32;
        fn SystemParametersInfoW(a: u32, p: u32, pv: *mut c_void, wi: u32) -> i32;
    }
    #[link(name = "gdi32")] extern "system" { fn CreateFontW(h: i32, w: i32, e: i32, o: i32, wt: i32, it: u32, ul: u32, st: u32, cs: u32, op: u32, cp: u32, q: u32, pf: u32, f: *const u16) -> *mut c_void; fn DeleteObject(o: *mut c_void) -> i32; }
    #[link(name = "ole32")] extern "system" { fn CoInitializeEx(r: *mut c_void, c: u32) -> i32; fn CoUninitialize(); }

    static SEL_GFX: Mutex<TkGfxProfile> = Mutex::new(TkGfxProfile::RtxHyperPath144);
    static SEL_PHYS: Mutex<TkPhysicsPreset> = Mutex::new(TkPhysicsPreset::ProGripDrift);
    static STK_DIR_OVERRIDE: Mutex<Option<PathBuf>> = Mutex::new(None);
    fn cur_audit() -> crate::tuxkart_rtx_core::TkHostAudit {
        let ov = STK_DIR_OVERRIDE.lock().ok().and_then(|x| x.clone());
        audit_host_and_stk_with_override(ov.as_deref())
    }
    static H_ICON: AtomicUsize = AtomicUsize::new(0);
    static H_MAIN: AtomicUsize = AtomicUsize::new(0);
    static H_LOG: AtomicUsize = AtomicUsize::new(0);
    static H_LBL: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_UI: AtomicUsize = AtomicUsize::new(0);
    static H_FONT_MONO: AtomicUsize = AtomicUsize::new(0);
    static CUR_DPI: AtomicUsize = AtomicUsize::new(96);

    #[inline] fn sc(px: i32, dpi: i32) -> i32 { (px * dpi + 48) / 96 }
    unsafe fn enable_dpi_v2() { let m = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize; if m != 0 { let p = GetProcAddress(m, b"SetProcessDpiAwarenessContext\0".as_ptr()); if !p.is_null() { let f: extern "system" fn(isize) -> i32 = std::mem::transmute(p); let _ = f(-4); } } }
    unsafe fn query_dpi(h: HWND) -> i32 { let m = GetModuleHandleW(to_wide("user32.dll").as_ptr()) as isize; if m != 0 { let p = GetProcAddress(m, b"GetDpiForWindow\0".as_ptr()); if !p.is_null() { let f: extern "system" fn(HWND) -> u32 = std::mem::transmute(p); let d = f(h) as i32; if (72..=384).contains(&d) { return d; } } } 96 }
    unsafe fn set_log(t: &str) { let h = H_LOG.load(Ordering::Relaxed) as HWND; if !h.is_null() { SetWindowTextW(h, to_wide(&t.replace("\r\n", "\n").replace('\n', "\r\n")).as_ptr()); } }
    fn cur_selection() -> (TkGfxProfile, TkPhysicsPreset) {
        let g = SEL_GFX.lock().map(|x| *x).unwrap_or(TkGfxProfile::RtxHyperPath144);
        let p = SEL_PHYS.lock().map(|x| *x).unwrap_or(TkPhysicsPreset::ProGripDrift);
        (g, p)
    }
    unsafe fn sync_selection_buttons(hwnd: HWND) {
        if hwnd.is_null() { return; }
        let (g, p) = cur_selection();
        for &(id, base, prof) in &[
            (ID_GFX_RTX144, "RTX HyperPath 144Hz", TkGfxProfile::RtxHyperPath144),
            (ID_GFX_4K, "RTX Cinema 4K HDR", TkGfxProfile::RtxCinema4kHdr),
            (ID_GFX_ESPORTS, "Esports 144Hz", TkGfxProfile::Competitive144),
            (ID_GFX_BAL, "Portable Balanced", TkGfxProfile::PortableBalanced),
        ] {
            let hc = GetDlgItem(hwnd, id as i32);
            if !hc.is_null() {
                let lbl = if g == prof { format!("[*] {base}") } else { base.to_string() };
                SetWindowTextW(hc, to_wide(&lbl).as_ptr());
            }
        }
        for &(id, base, preset) in &[
            (ID_PH_ONLINE, "Phys: Online-Safe", TkPhysicsPreset::OnlineSafe),
            (ID_PH_PROGRIP, "Phys: Pro Grip+Drift", TkPhysicsPreset::ProGripDrift),
            (ID_PH_TURBO, "Phys: 144Hz Turbo", TkPhysicsPreset::HyperVelocity144),
            (ID_PH_HEAVY, "Phys: Heavy Sim-Kart", TkPhysicsPreset::RealisticHeavy),
        ] {
            let hc = GetDlgItem(hwnd, id as i32);
            if !hc.is_null() {
                let lbl = if p == preset { format!("[*] {base}") } else { base.to_string() };
                SetWindowTextW(hc, to_wide(&lbl).as_ptr());
            }
        }
    }
    unsafe fn refresh_header_and_audit() {
        let (g, p) = cur_selection();
        sync_selection_buttons(H_MAIN.load(Ordering::Relaxed) as HWND);
        let hl = H_LBL.load(Ordering::Relaxed) as HWND;
        if !hl.is_null() {
            SetWindowTextW(hl, to_wide(&format!("TuxKartBoost-RTX v{TUXKART_RTX_VERSION}  |  GFX: {}  |  Physics: {}  |  Non-Destructive Overlay", g.label(), p.label())).as_ptr());
        }
        let a = cur_audit();
        let plan = solve_tuxkart_rtx_plan(&a, g, p);
        set_log(&format_audit_report(&a, &plan));
    }
    unsafe fn relayout(hwnd: HWND, dpi: i32) {
        let ou = H_FONT_UI.load(Ordering::Relaxed) as *mut c_void; let om = H_FONT_MONO.load(Ordering::Relaxed) as *mut c_void;
        let nu = CreateFontW(-sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
        let nm = CreateFontW(-sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
        let uu = if !nu.is_null() { nu } else { ou }; let um = if !nm.is_null() { nm } else { om };
        for &(id, x, y, w, h) in LAYOUT { let hc = GetDlgItem(hwnd, id as i32); if !hc.is_null() { MoveWindow(hc, sc(x, dpi), sc(y, dpi), sc(w, dpi), sc(h, dpi), 1); if !uu.is_null() { SendMessageW(hc, WM_SETFONT, uu as usize, 1); } } }
        let hl = H_LOG.load(Ordering::Relaxed) as HWND; if !hl.is_null() && !um.is_null() { SendMessageW(hl, WM_SETFONT, um as usize, 1); }
        if !nu.is_null() { H_FONT_UI.store(nu as usize, Ordering::Relaxed); if !ou.is_null() { DeleteObject(ou); } }
        if !nm.is_null() { H_FONT_MONO.store(nm as usize, Ordering::Relaxed); if !om.is_null() { DeleteObject(om); } }
    }
    unsafe fn handle_cmd(id: usize) {
        match id {
            ID_GFX_RTX144 => { if let Ok(mut g) = SEL_GFX.lock() { *g = TkGfxProfile::RtxHyperPath144; } refresh_header_and_audit(); }
            ID_GFX_4K => { if let Ok(mut g) = SEL_GFX.lock() { *g = TkGfxProfile::RtxCinema4kHdr; } refresh_header_and_audit(); }
            ID_GFX_ESPORTS => { if let Ok(mut g) = SEL_GFX.lock() { *g = TkGfxProfile::Competitive144; } refresh_header_and_audit(); }
            ID_GFX_BAL => { if let Ok(mut g) = SEL_GFX.lock() { *g = TkGfxProfile::PortableBalanced; } refresh_header_and_audit(); }
            ID_AUDIT => refresh_header_and_audit(),
            ID_PH_ONLINE => { if let Ok(mut p) = SEL_PHYS.lock() { *p = TkPhysicsPreset::OnlineSafe; } refresh_header_and_audit(); }
            ID_PH_PROGRIP => { if let Ok(mut p) = SEL_PHYS.lock() { *p = TkPhysicsPreset::ProGripDrift; } refresh_header_and_audit(); }
            ID_PH_TURBO => { if let Ok(mut p) = SEL_PHYS.lock() { *p = TkPhysicsPreset::HyperVelocity144; } refresh_header_and_audit(); }
            ID_PH_HEAVY => { if let Ok(mut p) = SEL_PHYS.lock() { *p = TkPhysicsPreset::RealisticHeavy; } refresh_header_and_audit(); }
            ID_APPLY => {
                let (g, p) = cur_selection(); let mut a = cur_audit(); let plan = solve_tuxkart_rtx_plan(&a, g, p);
                let mut msg = String::new();
                if let Some(cfg) = &a.config_xml {
                    match apply_stk_user_config(cfg, &plan) {
                        Ok(bk) => msg.push_str(&format!("Applied {} to config.xml\nBackup: {}\n", g.label(), bk.display())),
                        Err(e) => msg.push_str(&format!("config.xml ERROR: {e}\n")),
                    }
                }
                if let Some(exe) = &a.stk_exe {
                    match crate::wukong_boost_hw::set_windows_high_perf_gpu_pref(exe) {
                        Ok(()) => { msg.push_str("Set Windows High-Performance dGPU preference for supertuxkart.exe\n"); a.dgpu_pref_set = true; }
                        Err(e) => msg.push_str(&format!("dGPU pref WARNING: {e}\n")),
                    }
                }
                if let Some(dd) = &a.stk_data_dir {
                    match build_stk_rtx_overlay_for_tier(dd, &default_overlay_root(), p, plan.shader_tier) {
                        Ok(ov) => {
                            let fb = if ov.dirs_copied_fallback > 0 { format!(" | FallbackCopies: {}", ov.dirs_copied_fallback) } else { String::new() };
                            msg.push_str(&format!("Overlay Ready: {}\n  Tier: {} | Junctions: {}{fb} | GLSL: {} | Phys: {} | {:.1} ms\n\n", ov.overlay_dir.display(), ov.shader_tier.label(), ov.junctions_created, ov.shaders_upgraded, ov.physics_patched, ov.elapsed_ms));
                        }
                        Err(e) => msg.push_str(&format!("Overlay ERROR: {e}\n")),
                    }
                }
                msg.push_str(&format_audit_report(&a, &plan));
                set_log(&msg);
            }
            ID_PREWARM => {
                let r = prewarm_stk_rtx_caches(&cur_audit(), 512);
                set_log(&format!("=== QD=6 WIN32 PRE-WARM COMPLETE ===\nFiles Found : {}\nFiles Warmed: {} ({:.2} MB in {:.1} ms)\nAPI Hits    : {}", r.files_found, r.files_warmed, r.warmed_mb, r.elapsed_ms, r.api_hits));
            }
            ID_LAUNCH => {
                let (g, p) = cur_selection();
                match launch_stk_boosted(&cur_audit(), g, p) { Ok(m) => set_log(&m), Err(e) => set_log(&format!("LAUNCH ERROR: {e}")) }
            }
            ID_RESTORE => {
                if is_stk_running() {
                    set_log("RESTORE BLOCKED: Close SuperTuxKart before restoring config.xml (STK overwrites it on exit).");
                } else {
                    let a = cur_audit();
                    match a.config_xml.as_ref().map(|c| restore_stk_user_config(c)) {
                        Some(Ok(true)) => {
                            let (g, p) = cur_selection();
                            let a2 = cur_audit();
                            let plan = solve_tuxkart_rtx_plan(&a2, g, p);
                            set_log(&format!("Restored original config.xml from backup cleanly.\n\n{}", format_audit_report(&a2, &plan)));
                        }
                        Some(Ok(false)) => set_log("No original backup file found yet."),
                        Some(Err(e)) => set_log(&format!("Restore ERROR: {e}")),
                        None => set_log("config.xml path unavailable."),
                    }
                }
            }
            ID_SELF_TEST => { let (ok, m) = run_self_test(); set_log(&format!("=== TUXKARTBOOST-RTX SELF-TEST ===\nResult: {}\n\n{m}", if ok { "ALL PASS" } else { "FAILED" })); }
            _ => {}
        }
    }
    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_SIZE => { let cw = (lp & 0xFFFF) as i32; let ch = ((lp >> 16) & 0xFFFF) as i32; let d = CUR_DPI.load(Ordering::Relaxed) as i32; let hl = H_LOG.load(Ordering::Relaxed) as HWND; if !hl.is_null() { MoveWindow(hl, sc(14, d), sc(152, d), (cw - 2 * sc(14, d)).max(160), (ch - sc(152, d) - sc(14, d)).max(120), 1); } 0 }
            WM_DPICHANGED => { let d = (wp & 0xFFFF) as i32; if (72..=384).contains(&d) { CUR_DPI.store(d as usize, Ordering::Relaxed); relayout(hwnd, d); if lp != 0 { let r = &*(lp as *const TkRect); MoveWindow(hwnd, r.left, r.top, (r.right - r.left).max(480), (r.bottom - r.top).max(360), 1); } UpdateWindow(hwnd); } 0 }
            WM_COMMAND => { if ((wp >> 16) & 0xFFFF) == BN_CLICKED { handle_cmd(wp & 0xFFFF); } 0 }
            WM_DESTROY => { let hi = H_ICON.swap(0, Ordering::Relaxed) as *mut c_void; if !hi.is_null() { DestroyIcon(hi); } let fu = H_FONT_UI.swap(0, Ordering::Relaxed) as *mut c_void; if !fu.is_null() { DeleteObject(fu); } let fm = H_FONT_MONO.swap(0, Ordering::Relaxed) as *mut c_void; if !fm.is_null() { DeleteObject(fm); } PostQuitMessage(0); 0 }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }
    pub fn stop_other_instances() { unsafe { let h = FindWindowW(to_wide(WIN_CLS_NAME).as_ptr(), null()); if !h.is_null() { PostMessageW(h, WM_CLOSE, 0, 0); } } }
    pub fn launch_tk_dashboard(stk_dir: Option<PathBuf>) -> i32 {
        if let Ok(mut slot) = STK_DIR_OVERRIDE.lock() {
            *slot = stk_dir;
        }
        unsafe {
            let mut pids = [0u32; 4]; if GetConsoleProcessList(pids.as_mut_ptr(), 4) == 1 { FreeConsole(); }
            enable_dpi_v2(); let co_ok = CoInitializeEx(null_mut(), 2) >= 0;
            let inst = GetModuleHandleW(null()); let cls = to_wide(WIN_CLS_NAME);
            let hico = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("TuxKartBoostRTX.ico"))).filter(|p| p.is_file())
                .map(|p| LoadImageW(null_mut(), to_wide(&p.display().to_string()).as_ptr(), 1, 0, 0, 0x10 | 0x40)).unwrap_or(null_mut());
            H_ICON.store(hico as usize, Ordering::Relaxed);
            let wc = WNDCLASSEXW { cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32, style: 3, lpfnWndProc: wnd_proc, cbClsExtra: 0, cbWndExtra: 0, hInstance: inst, hIcon: hico, hCursor: LoadCursorW(null_mut(), 32512 as *const u16), hbrBackground: 16 as *mut c_void, lpszMenuName: null(), lpszClassName: cls.as_ptr(), hIconSm: hico };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(0, cls.as_ptr(), to_wide(&format!("TuxKartBoost-RTX v{TUXKART_RTX_VERSION} — SuperTuxKart 1.5 HyperPath Graphics & Physics")).as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT, BASE_W, BASE_H, null_mut(), null_mut(), inst, null_mut());
            if hwnd.is_null() { if co_ok { CoUninitialize(); } return 1; }
            H_MAIN.store(hwnd as usize, Ordering::Relaxed);
            let raw_dpi = query_dpi(hwnd); let mut wa = TkRect::default();
            let (wl, wt, ww, wh) = if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut TkRect).cast(), 0) != 0 && wa.right > wa.left { (wa.left, wa.top, wa.right - wa.left, wa.bottom - wa.top) } else { (0, 0, GetSystemMetrics(0).max(640), GetSystemMetrics(1).max(480)) };
            let dpi = raw_dpi.min(((ww - 24) * 96 / BASE_W).max(72)).min(((wh - 24) * 96 / BASE_H).max(72));
            CUR_DPI.store(dpi as usize, Ordering::Relaxed);
            let w_px = sc(BASE_W, dpi).min((ww - 16).max(600)); let h_px = sc(BASE_H, dpi).min((wh - 16).max(420));
            MoveWindow(hwnd, wl + ((ww - w_px) / 2).max(0), wt + ((wh - h_px) / 2).max(0), w_px, h_px, 0);
            let ui_f = CreateFontW(-sc(13, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Segoe UI").as_ptr());
            let mo_f = CreateFontW(-sc(12, dpi), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, to_wide("Consolas").as_ptr());
            H_FONT_UI.store(ui_f as usize, Ordering::Relaxed); H_FONT_MONO.store(mo_f as usize, Ordering::Relaxed);
            let hl = CreateWindowExW(0, to_wide("STATIC").as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE, sc(14, dpi), sc(12, dpi), sc(920, dpi), sc(20, dpi), hwnd, ID_STATUS_LBL as *mut c_void, inst, null_mut());
            SendMessageW(hl, WM_SETFONT, ui_f as usize, 1); H_LBL.store(hl as usize, Ordering::Relaxed);
            for &(id, txt, x, y, w) in &[
                (ID_GFX_RTX144, "RTX HyperPath 144Hz", 14, 40, 178), (ID_GFX_4K, "RTX Cinema 4K HDR", 200, 40, 178), (ID_GFX_ESPORTS, "Esports 144Hz", 386, 40, 178), (ID_GFX_BAL, "Portable Balanced", 572, 40, 178), (ID_AUDIT, "Audit PC && STK", 758, 40, 176),
                (ID_PH_ONLINE, "Phys: Online-Safe", 14, 76, 224), (ID_PH_PROGRIP, "Phys: Pro Grip+Drift", 246, 76, 224), (ID_PH_TURBO, "Phys: 144Hz Turbo", 478, 76, 224), (ID_PH_HEAVY, "Phys: Heavy Sim-Kart", 710, 76, 224),
                (ID_APPLY, "Apply + Build Overlay", 14, 112, 178), (ID_PREWARM, "Pre-Warm QD=6", 200, 112, 178), (ID_LAUNCH, "Launch Boosted STK", 386, 112, 178), (ID_RESTORE, "Restore Config", 572, 112, 178), (ID_SELF_TEST, "Run Self-Test", 758, 112, 176),
            ] {
                let b = CreateWindowExW(0, to_wide("BUTTON").as_ptr(), to_wide(txt).as_ptr(), WS_CHILD | WS_VISIBLE, sc(x, dpi), sc(y, dpi), sc(w, dpi), sc(28, dpi), hwnd, id as *mut c_void, inst, null_mut());
                SendMessageW(b, WM_SETFONT, ui_f as usize, 1);
            }
            let hlog = CreateWindowExW(0, to_wide("EDIT").as_ptr(), to_wide("").as_ptr(), WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_READONLY, sc(14, dpi), sc(152, dpi), sc(BASE_W - 28, dpi), sc(BASE_H - 196, dpi), hwnd, ID_LOG as *mut c_void, inst, null_mut());
            SendMessageW(hlog, WM_SETFONT, mo_f as usize, 1); SendMessageW(hlog, EM_SETLIMITTEXT, 512 * 1024, 0);
            H_LOG.store(hlog as usize, Ordering::Relaxed);
            refresh_header_and_audit();
            let mut msg = MSG::default(); while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 { TranslateMessage(&msg); DispatchMessageW(&msg); }
            if co_ok { CoUninitialize(); }
            0
        }
    }
}

pub fn stop_other_tuxkart_rtx_instances() { #[cfg(windows)] win_gui::stop_other_instances(); }
pub fn run_tuxkart_rtx_gui_with_stk_dir(stk_dir: Option<std::path::PathBuf>) -> i32 {
    #[cfg(windows)] { win_gui::launch_tk_dashboard(stk_dir) }
    #[cfg(not(windows))] { let _ = stk_dir; 1 }
}
pub fn run_tuxkart_rtx_gui() -> i32 { run_tuxkart_rtx_gui_with_stk_dir(None) }
