//! `ptz_gui.exe`: Standalone Everyday Win32 GUI Archiver for `.ptz` ("Poly-Trit-Zip") Files.
//!
//! Works smoothly like Windows' built-in compression + top third-party archivers:
//! - Drag & drop files/folders anywhere (or click the drop zone) to stage items
//! - Choose speed/ratio (`FAST`, `BALANCED`, `ULTRA`, `MAX`) with non-blocking progress bar
//! - Single-instance `WM_COPYDATA` batch collector so Explorer right-click / Send-To on multiple
//!   selected files combines all selections into one `.ptz` archive
//! - Inspect `PTZ2` solid blocks, verify SHA-256, open folder, reveal in Explorer, or double-click a file.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use stackc::ecstatica_core::ParallelPool;
use stackc::hyperfocal::write_bmp_rgba;
use stackc::ptz_archive::{
    ptz_compress_inputs_with_progress, ptz_extract_archive_with_progress,
    ptz_verify_archive_with_progress, PtzArchiveReport, PtzLevel, PtzProgress,
};
use stackc::ptz_gui_core::{
    ptz_map_client, PtzField, PtzGuiState, PtzTab, PtzUiRequest, PTZ_H, PTZ_W,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PtzLaunchAction {
    Normal,
    StageBatch,
    QuickCompress,
    QuickExtractHere,
    QuickExtractFolder,
    ExtractDialog,
    VerifyArchive,
}

#[cfg(windows)]
mod win32_ptz_app {
    use super::*;
    use std::cell::RefCell;
    use stackc::ide_win32::{
        to_wide, BeginPaint, CreateWindowExW, DefWindowProcW, DispatchMessageW, EndPaint,
        GetClientRect, GetMessageW, GetModuleHandleW, GetOpenFileNameW, GetSaveFileNameW,
        InvalidateRect, LoadCursorW, PostQuitMessage, RegisterClassExW, ShowWindow,
        TranslateMessage, HWND, IDC_ARROW, LPARAM, LRESULT, MSG, OPENFILENAMEW, PAINTSTRUCT, POINT,
        RECT, WNDCLASSEXW, WPARAM,
    };
    use stackc::win_gdi_hud::blit_rgba_gdi_scaled;

    #[repr(C)]
    struct BrowseInfoW {
        hwnd_owner: HWND,
        pidl_root: *const std::ffi::c_void,
        psz_display_name: *mut u16,
        lpsz_title: *const u16,
        ul_flags: u32,
        lpfn: *const std::ffi::c_void,
        lparam: isize,
        i_image: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct WINDOWPLACEMENT {
        length: u32,
        flags: u32,
        show_cmd: u32,
        pt_min_position: POINT,
        pt_max_position: POINT,
        rc_normal_position: RECT,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct MONITORINFO {
        cb_size: u32,
        rc_monitor: RECT,
        rc_work: RECT,
        dw_flags: u32,
    }

    #[repr(C)]
    struct COPYDATASTRUCT {
        dw_data: usize,
        cb_data: u32,
        lp_data: *const std::ffi::c_void,
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(lpbi: *mut BrowseInfoW) -> *mut std::ffi::c_void;
        fn SHGetPathFromIDListW(pidl: *const std::ffi::c_void, psz_path: *mut u16) -> i32;
        fn DragAcceptFiles(hwnd: HWND, f_accept: i32);
        fn DragQueryFileW(h_drop: *mut std::ffi::c_void, i_file: u32, lpsz_file: *mut u16, cch: u32) -> u32;
        fn DragFinish(h_drop: *mut std::ffi::c_void);
        fn ShellExecuteW(
            hwnd: HWND,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> isize;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pv_reserved: *mut std::ffi::c_void, dw_co_init: u32) -> i32;
        fn CoUninitialize();
        fn CoTaskMemFree(pv: *mut std::ffi::c_void);
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetWindowLongW(hwnd: HWND, n_index: i32) -> i32;
        fn SetWindowLongW(hwnd: HWND, n_index: i32, dw_new_long: i32) -> i32;
        fn GetWindowPlacement(hwnd: HWND, lpwndpl: *mut WINDOWPLACEMENT) -> i32;
        fn SetWindowPlacement(hwnd: HWND, lpwndpl: *const WINDOWPLACEMENT) -> i32;
        fn SetWindowPos(hwnd: HWND, h_after: HWND, x: i32, y: i32, cx: i32, cy: i32, u_flags: u32) -> i32;
        fn MonitorFromWindow(hwnd: HWND, dw_flags: u32) -> *mut std::ffi::c_void;
        fn GetMonitorInfoW(hmonitor: *mut std::ffi::c_void, lpmi: *mut MONITORINFO) -> i32;
        fn SetProcessDPIAware() -> i32;
        fn SetTimer(hwnd: HWND, id_event: usize, elapse: u32, lp_timer_func: *const std::ffi::c_void) -> usize;
        fn KillTimer(hwnd: HWND, id_event: usize) -> i32;
        fn SetCapture(hwnd: HWND) -> HWND;
        fn ReleaseCapture() -> i32;
        fn GetKeyState(n_virt_key: i32) -> i16;
        fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> HWND;
        fn SendMessageW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn SetForegroundWindow(hwnd: HWND) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> isize;
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const std::ffi::c_void;
        fn FreeConsole() -> i32;
        fn CreateMutexW(lp_attr: *const std::ffi::c_void, b_initial: i32, lp_name: *const u16) -> isize;
        fn WaitForSingleObject(h_handle: isize, dw_ms: u32) -> u32;
        fn ReleaseMutex(h_mutex: isize) -> i32;
        fn CloseHandle(h_obj: isize) -> i32;
    }

    enum PtzWorkerDone {
        Compress(Result<PtzArchiveReport, String>, PathBuf),
        Verify(Result<PtzArchiveReport, String>),
        Extract(Result<usize, String>, Option<String>, PathBuf),
    }

    struct PtzActiveWorker {
        progress: Arc<PtzProgress>,
        rx: Receiver<PtzWorkerDone>,
    }

    struct PtzHostState {
        gui: PtzGuiState,
        pool: Arc<ParallelPool>,
        is_fullscreen: bool,
        saved_style: i32,
        saved_placement: WINDOWPLACEMENT,
        suppress_next_char: bool,
        worker: Option<PtzActiveWorker>,
        batch_quick_pending: bool,
    }

    thread_local! {
        static PTZ_APP: RefCell<Option<PtzHostState>> = const { RefCell::new(None) };
    }

    const WM_DESTROY: u32 = 0x0002;
    const WM_PAINT: u32 = 0x000F;
    const WM_COPYDATA: u32 = 0x004A;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const WM_TIMER: u32 = 0x0113;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_LBUTTONDBLCLK: u32 = 0x0203;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WM_DROPFILES: u32 = 0x0233;
    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_POPUP: u32 = 0x8000_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const GWL_STYLE: i32 = -16;
    const SW_SHOW: i32 = 5;
    const VK_RETURN: u32 = 0x0D;
    const VK_CONTROL: i32 = 0x11;
    const VK_DELETE: u32 = 0x2E;
    const VK_F11: u32 = 0x7A;
    const TIMER_WORKER: usize = 1;
    const TIMER_BATCH: usize = 2;
    const PTZ_IPC_MAGIC: usize = 0x5054_5A32;

    fn ptz_enable_dpi() {
        type SetDpiCtxFn = unsafe extern "system" fn(isize) -> i32;
        // SAFETY: Dynamically queries user32 SetProcessDpiAwarenessContext with safe SetProcessDPIAware fallback.
        unsafe {
            let u32_mod = stackc::deep_hw::load_system_dll_a(b"user32.dll\0");
            if u32_mod != 0 {
                let p = GetProcAddress(u32_mod, b"SetProcessDpiAwarenessContext\0".as_ptr());
                if !p.is_null() {
                    // SAFETY: Verified non-null stdcall function pointer from user32.dll.
                    let f: SetDpiCtxFn = std::mem::transmute::<*const std::ffi::c_void, SetDpiCtxFn>(p);
                    if f(-4isize) != 0 {
                        return;
                    }
                }
            }
            let _ = SetProcessDPIAware();
        }
    }

    fn pick_ptz_dir(owner: HWND, caption: &str) -> Option<PathBuf> {
        let title = to_wide(caption);
        let mut disp = vec![0u16; 260];
        let mut bi = BrowseInfoW {
            hwnd_owner: owner,
            pidl_root: std::ptr::null(),
            psz_display_name: disp.as_mut_ptr(),
            lpsz_title: title.as_ptr(),
            ul_flags: 0x0041,
            lpfn: std::ptr::null(),
            lparam: 0,
            i_image: 0,
        };
        // SAFETY: Initialize COM STA for SHBrowseForFolderW and uninitialize only if we initialized it (S_OK/S_FALSE).
        unsafe {
            struct ComGuard(bool);
            impl Drop for ComGuard {
                fn drop(&mut self) {
                    if self.0 {
                        unsafe { CoUninitialize() };
                    }
                }
            }
            let hr = CoInitializeEx(std::ptr::null_mut(), 0x2); // COINIT_APARTMENTTHREADED
            let _com_guard = ComGuard(hr == 0 || hr == 1);
            let pidl = SHBrowseForFolderW(&mut bi);
            if pidl.is_null() {
                return None;
            }
            let mut buf = vec![0u16; 1024];
            let ok = SHGetPathFromIDListW(pidl, buf.as_mut_ptr());
            CoTaskMemFree(pidl);
            if ok != 0 {
                let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                return Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])));
            }
            None
        }
    }

    fn pick_multi_files_dialog(owner: HWND) -> Vec<PathBuf> {
        let mut buf = vec![0u16; 16384];
        let filter: Vec<u16> = "All Files (*.*)\0*.*\0\0".encode_utf16().collect();
        let title = to_wide("Select File(s) to Compress into .PTZ");
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwndOwner: owner,
            hInstance: std::ptr::null_mut(),
            lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: std::ptr::null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(),
            nMaxFile: buf.len() as u32,
            lpstrFileTitle: std::ptr::null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: std::ptr::null(),
            lpstrTitle: title.as_ptr(),
            Flags: 0x0008_0200 | 0x0000_1008,
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: std::ptr::null(),
            lCustData: 0,
            lpfnHook: std::ptr::null(),
            lpTemplateName: std::ptr::null(),
            pvReserved: std::ptr::null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        // SAFETY: Valid OPENFILENAMEW struct with zeroed 16 KiB UTF-16 output buffer.
        let ok = unsafe { GetOpenFileNameW(&mut ofn) };
        if ok == 0 {
            return Vec::new();
        }
        let mut parts: Vec<String> = Vec::new();
        let mut cur = 0usize;
        while cur < buf.len() {
            let end = buf[cur..].iter().position(|&c| c == 0).unwrap_or(0);
            if end == 0 {
                break;
            }
            parts.push(String::from_utf16_lossy(&buf[cur..cur + end]));
            cur += end + 1;
        }
        if parts.is_empty() {
            Vec::new()
        } else if parts.len() == 1 {
            vec![PathBuf::from(&parts[0])]
        } else {
            let dir = PathBuf::from(&parts[0]);
            parts[1..].iter().map(|f| dir.join(f)).collect()
        }
    }

    fn pick_ptz_archive_dialog(owner: HWND, save_mode: bool, caption: &str) -> Option<PathBuf> {
        let mut buf = vec![0u16; 1024];
        let filter: Vec<u16> = "PTZ Archives (*.ptz)\0*.ptz\0All Files (*.*)\0*.*\0\0"
            .encode_utf16()
            .collect();
        let def_ext = to_wide("ptz");
        let title = to_wide(caption);
        let mut ofn = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwndOwner: owner,
            hInstance: std::ptr::null_mut(),
            lpstrFilter: filter.as_ptr(),
            lpstrCustomFilter: std::ptr::null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(),
            nMaxFile: buf.len() as u32,
            lpstrFileTitle: std::ptr::null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: std::ptr::null(),
            lpstrTitle: title.as_ptr(),
            Flags: if save_mode { 0x0000_080A } else { 0x0008_1008 },
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: def_ext.as_ptr(),
            lCustData: 0,
            lpfnHook: std::ptr::null(),
            lpTemplateName: std::ptr::null(),
            pvReserved: std::ptr::null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };
        // SAFETY: Valid OPENFILENAMEW struct with initialized buffers.
        unsafe {
            let ok = if save_mode { GetSaveFileNameW(&mut ofn) } else { GetOpenFileNameW(&mut ofn) };
            if ok != 0 {
                let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
            } else {
                None
            }
        }
    }

    fn ptz_open_in_shell(hwnd: HWND, path: &Path, select_in_explorer: bool) {
        let abs = std::fs::canonicalize(path).unwrap_or_else(|_| {
            if path.is_absolute() {
                path.to_path_buf()
            } else {
                env::current_dir().map(|d| d.join(path)).unwrap_or_else(|_| path.to_path_buf())
            }
        });
        let raw_s = abs.display().to_string();
        let clean_s = raw_s.strip_prefix("\\\\?\\").unwrap_or(&raw_s);
        if select_in_explorer {
            use std::os::windows::process::CommandExt;
            let safe = clean_s.replace('"', "");
            let arg = format!("/select,\"{}\"", safe);
            let _ = std::process::Command::new("explorer.exe").raw_arg(arg).spawn();
        } else {
            let _ = std::fs::create_dir_all(clean_s);
            let op = to_wide("open");
            let wpath = to_wide(clean_s);
            // SAFETY: Valid null-terminated wide strings passed to ShellExecuteW.
            unsafe {
                ShellExecuteW(hwnd, op.as_ptr(), wpath.as_ptr(), std::ptr::null(), std::ptr::null(), SW_SHOW);
            }
        }
    }

    fn set_ptz_fullscreen(hwnd: HWND, st: &mut PtzHostState, enable: bool) {
        if enable == st.is_fullscreen {
            st.gui.fullscreen_active = enable;
            return;
        }
        // SAFETY: Valid HWND on UI thread with initialized WINDOWPLACEMENT and MONITORINFO.
        unsafe {
            if enable {
                let mut wp = WINDOWPLACEMENT {
                    length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
                    ..WINDOWPLACEMENT::default()
                };
                if GetWindowPlacement(hwnd, &mut wp) != 0 {
                    st.saved_placement = wp;
                }
                st.saved_style = GetWindowLongW(hwnd, GWL_STYLE);
                let hmon = MonitorFromWindow(hwnd, 2);
                let mut mi = MONITORINFO {
                    cb_size: std::mem::size_of::<MONITORINFO>() as u32,
                    ..MONITORINFO::default()
                };
                if !hmon.is_null() && GetMonitorInfoW(hmon, &mut mi) != 0 {
                    let borderless = (st.saved_style & !(WS_OVERLAPPEDWINDOW as i32)) | (WS_POPUP as i32) | (WS_VISIBLE as i32);
                    SetWindowLongW(hwnd, GWL_STYLE, borderless);
                    SetWindowPos(
                        hwnd,
                        std::ptr::null_mut(),
                        mi.rc_monitor.left,
                        mi.rc_monitor.top,
                        mi.rc_monitor.right - mi.rc_monitor.left,
                        mi.rc_monitor.bottom - mi.rc_monitor.top,
                        0x0224,
                    );
                    st.is_fullscreen = true;
                }
            } else {
                let restore = if st.saved_style != 0 { st.saved_style } else { (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as i32 };
                SetWindowLongW(hwnd, GWL_STYLE, restore);
                if st.saved_placement.length != 0 {
                    SetWindowPlacement(hwnd, &st.saved_placement);
                }
                SetWindowPos(hwnd, std::ptr::null_mut(), 0, 0, 0, 0, 0x0227);
                st.is_fullscreen = false;
            }
        }
        st.gui.fullscreen_active = st.is_fullscreen;
    }

    fn ptz_spawn_job(hwnd: HWND, st: &mut PtzHostState, req: PtzUiRequest) {
        if st.worker.is_some() {
            return;
        }
        let prog = Arc::new(PtzProgress::new());
        let (tx, rx) = mpsc::channel::<PtzWorkerDone>();
        let pool = Arc::clone(&st.pool);
        match req {
            PtzUiRequest::StartCompress => {
                if st.gui.staged_inputs.is_empty() {
                    st.gui.ptz_set_status("Add files or folders before compressing.".into(), true);
                    return;
                }
                if st.gui.out_ptz.trim().is_empty() {
                    st.gui.ptz_set_status("Specify an output .ptz archive filename.".into(), true);
                    return;
                }
                let inputs = st.gui.staged_inputs.clone();
                let out_p = PathBuf::from(st.gui.out_ptz.trim());
                let level = st.gui.level;
                let comment = st.gui.comment.clone();
                st.gui.busy_progress = Some((0.02, format!("Compressing ({})...", level.label())));
                let pw = Arc::clone(&prog);
                std::thread::spawn(move || {
                    let res = ptz_compress_inputs_with_progress(&inputs, &out_p, level, &comment, &pool, Some(&pw));
                    let _ = tx.send(PtzWorkerDone::Compress(res, out_p));
                });
            }
            PtzUiRequest::StartVerify => {
                if st.gui.in_ptz.trim().is_empty() {
                    st.gui.ptz_set_status("Choose a .ptz archive first.".into(), true);
                    return;
                }
                let in_p = PathBuf::from(st.gui.in_ptz.trim());
                st.gui.busy_progress = Some((0.05, "Verifying SHA-256 & solid blocks...".into()));
                let pw = Arc::clone(&prog);
                std::thread::spawn(move || {
                    let res = ptz_verify_archive_with_progress(&in_p, &pool, Some(&pw));
                    let _ = tx.send(PtzWorkerDone::Verify(res));
                });
            }
            PtzUiRequest::StartExtractAll => {
                if st.gui.in_ptz.trim().is_empty() || st.gui.extract_dir.trim().is_empty() {
                    st.gui.ptz_set_status("Select source .ptz and destination folder.".into(), true);
                    return;
                }
                let in_p = PathBuf::from(st.gui.in_ptz.trim());
                let out_d = PathBuf::from(st.gui.extract_dir.trim());
                st.gui.busy_progress = Some((0.05, "Extracting archive...".into()));
                let pw = Arc::clone(&prog);
                std::thread::spawn(move || {
                    let res = ptz_extract_archive_with_progress(&in_p, &out_d, None, &pool, Some(&pw));
                    let _ = tx.send(PtzWorkerDone::Extract(res, None, out_d));
                });
            }
            PtzUiRequest::StartExtractSelected => {
                let rel = st.gui.ptz_selected_entry_rel();
                if st.gui.in_ptz.trim().is_empty() || st.gui.extract_dir.trim().is_empty() {
                    st.gui.ptz_set_status("Select source .ptz and destination folder.".into(), true);
                    return;
                }
                let in_p = PathBuf::from(st.gui.in_ptz.trim());
                let out_d = PathBuf::from(st.gui.extract_dir.trim());
                st.gui.busy_progress = Some((0.05, "Extracting selected item...".into()));
                let pw = Arc::clone(&prog);
                std::thread::spawn(move || {
                    let res = ptz_extract_archive_with_progress(&in_p, &out_d, rel.as_deref(), &pool, Some(&pw));
                    let _ = tx.send(PtzWorkerDone::Extract(res, rel, out_d));
                });
            }
            _ => return,
        }
        st.worker = Some(PtzActiveWorker { progress: prog, rx });
        // SAFETY: Valid HWND and timer id for background progress polling.
        unsafe {
            SetTimer(hwnd, TIMER_WORKER, 33, std::ptr::null());
        }
    }

    fn ptz_poll_worker(hwnd: HWND, st: &mut PtzHostState) -> bool {
        let mut finished: Option<PtzWorkerDone> = None;
        if let Some(ref w) = st.worker {
            match w.rx.try_recv() {
                Ok(done) => finished = Some(done),
                Err(mpsc::TryRecvError::Empty) => {
                    st.gui.busy_progress = Some((w.progress.fraction(), w.progress.phase()));
                    return true;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    st.worker = None;
                    st.gui.busy_progress = None;
                    st.gui.ptz_set_status("Worker aborted unexpectedly.".into(), true);
                    // SAFETY: Kills UI progress timer on valid HWND.
                    unsafe { KillTimer(hwnd, TIMER_WORKER); }
                    return true;
                }
            }
        }
        if let Some(done) = finished {
            st.worker = None;
            st.gui.busy_progress = None;
            // SAFETY: Kills UI progress timer on valid HWND.
            unsafe { KillTimer(hwnd, TIMER_WORKER); }
            match done {
                PtzWorkerDone::Compress(res, out_p) => {
                    let _ = st.gui.ptz_apply_compress_result(res, &out_p);
                }
                PtzWorkerDone::Verify(res) => {
                    let _ = st.gui.ptz_apply_verify_result(res);
                }
                PtzWorkerDone::Extract(res, sel, out_d) => match res {
                    Ok(n) => {
                        st.gui.verified_state = Some(true);
                        let msg = if let Some(rel) = sel {
                            format!("Extracted '{}' -> {}", rel, out_d.display())
                        } else {
                            format!("Extracted {} item(s) -> {}", n, out_d.display())
                        };
                        st.gui.ptz_set_status(msg, false);
                    }
                    Err(e) => st.gui.ptz_set_status(format!("Extract error: {}", e), true),
                },
            }
            return true;
        }
        false
    }

    fn ptz_dispatch_request(hwnd: HWND, action: PtzUiRequest) {
        match action {
            PtzUiRequest::AddFiles => {
                let files = pick_multi_files_dialog(hwnd);
                PTZ_APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        for f in files {
                            st.gui.ptz_stage_path(&f);
                        }
                    }
                });
            }
            PtzUiRequest::AddFolder => {
                if let Some(dir) = pick_ptz_dir(hwnd, "Select Folder to Add to .PTZ Archive") {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.gui.ptz_stage_path(&dir);
                        }
                    });
                }
            }
            PtzUiRequest::SaveOutPtz => {
                if let Some(out) = pick_ptz_archive_dialog(hwnd, true, "Save .PTZ Archive As") {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.gui.out_ptz = out.display().to_string();
                            st.gui.ptz_set_status(format!("Output .ptz set: {}", out.display()), false);
                        }
                    });
                }
            }
            PtzUiRequest::OpenInPtz => {
                if let Some(in_f) = pick_ptz_archive_dialog(hwnd, false, "Open .PTZ Archive") {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.gui.ptz_open_archive(&in_f);
                        }
                    });
                }
            }
            PtzUiRequest::BrowseExtractDir => {
                if let Some(dir) = pick_ptz_dir(hwnd, "Select Destination Folder to Extract .PTZ Files") {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.gui.extract_dir = dir.display().to_string();
                            st.gui.ptz_set_status(format!("Extract folder set: {}", dir.display()), false);
                        }
                    });
                }
            }
            PtzUiRequest::ToggleFullscreen => {
                PTZ_APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        let next = !st.is_fullscreen;
                        set_ptz_fullscreen(hwnd, st, next);
                    }
                });
            }
            PtzUiRequest::RevealOutPtz => {
                let target = PTZ_APP.with(|cell| {
                    cell.borrow().as_ref().map(|st| PathBuf::from(st.gui.out_ptz.trim()))
                });
                if let Some(p) = target {
                    ptz_open_in_shell(hwnd, &p, true);
                }
            }
            PtzUiRequest::OpenExtractDir => {
                let target = PTZ_APP.with(|cell| {
                    cell.borrow().as_ref().map(|st| PathBuf::from(st.gui.extract_dir.trim()))
                });
                if let Some(p) = target {
                    if !p.as_os_str().is_empty() {
                        ptz_open_in_shell(hwnd, &p, false);
                    }
                }
            }
            req @ (PtzUiRequest::StartCompress
            | PtzUiRequest::StartVerify
            | PtzUiRequest::StartExtractAll
            | PtzUiRequest::StartExtractSelected) => {
                PTZ_APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        ptz_spawn_job(hwnd, st, req);
                    }
                });
            }
        }
    }

    fn ptz_client_to_surface(hwnd: HWND, lparam: LPARAM) -> Option<(i32, i32)> {
        let cx = (lparam & 0xFFFF) as i16 as i32;
        let cy = ((lparam >> 16) & 0xFFFF) as i16 as i32;
        let mut r = RECT::default();
        // SAFETY: Valid HWND and RECT pointer on UI thread.
        unsafe { GetClientRect(hwnd, &mut r); }
        ptz_map_client(cx, cy, (r.right - r.left).max(1), (r.bottom - r.top).max(1), "aspect")
    }

    unsafe extern "system" fn ptz_main_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_PAINT => {
                let mut ps = std::mem::zeroed::<PAINTSTRUCT>();
                let _hdc = BeginPaint(hwnd, &mut ps);
                PTZ_APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        let px = st.gui.render_ptz_gui();
                        blit_rgba_gdi_scaled(hwnd as isize, PTZ_W, PTZ_H, px, "aspect");
                    }
                });
                EndPaint(hwnd, &ps);
                0
            }
            WM_TIMER => {
                if wparam == TIMER_WORKER {
                    let redraw = PTZ_APP.with(|cell| {
                        cell.borrow_mut().as_mut().map(|st| ptz_poll_worker(hwnd, st)).unwrap_or(false)
                    });
                    if redraw {
                        InvalidateRect(hwnd, std::ptr::null(), 0);
                    }
                } else if wparam == TIMER_BATCH {
                    KillTimer(hwnd, TIMER_BATCH);
                    let fire = PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            if st.batch_quick_pending && st.worker.is_none() {
                                st.batch_quick_pending = false;
                                return true;
                            }
                        }
                        false
                    });
                    if fire {
                        ptz_dispatch_request(hwnd, PtzUiRequest::StartCompress);
                        InvalidateRect(hwnd, std::ptr::null(), 0);
                    }
                }
                0
            }
            WM_COPYDATA => {
                if lparam == 0 {
                    return 0;
                }
                // SAFETY: Windows delivers valid COPYDATASTRUCT in lparam during synchronous SendMessageW(WM_COPYDATA).
                let cds = &*(lparam as *const COPYDATASTRUCT);
                if cds.dw_data == PTZ_IPC_MAGIC && !cds.lp_data.is_null() && cds.cb_data > 0 && cds.cb_data <= 1_048_576 {
                    // SAFETY: Verified non-null bounded buffer from Win32 WM_COPYDATA payload.
                    let slice = std::slice::from_raw_parts(cds.lp_data as *const u8, cds.cb_data as usize);
                    if let Ok(msg_str) = std::str::from_utf8(slice) {
                        let mut lines = msg_str.lines();
                        if let Some(hdr) = lines.next() {
                            let parts: Vec<&str> = hdr.split('|').collect();
                            let is_quick = parts.first().copied() == Some("QUICK");
                            let lvl_opt = parts.get(1).map(|s| PtzLevel::level_from_name(s));
                            PTZ_APP.with(|cell| {
                                if let Some(ref mut st) = *cell.borrow_mut() {
                                    if let Some(lv) = lvl_opt {
                                        st.gui.level = lv;
                                    }
                                    for ln in lines {
                                        if !ln.trim().is_empty() {
                                            st.gui.ptz_stage_path(Path::new(ln.trim()));
                                        }
                                    }
                                    if is_quick {
                                        st.batch_quick_pending = true;
                                        SetTimer(hwnd, TIMER_BATCH, 200, std::ptr::null());
                                    }
                                }
                            });
                            SetForegroundWindow(hwnd);
                            InvalidateRect(hwnd, std::ptr::null(), 0);
                        }
                    }
                }
                1
            }
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                let vk = (wparam & 0xFFFF) as u32;
                let is_repeat = (lparam & (1 << 30)) != 0;
                let is_alt = (lparam & (1 << 29)) != 0;
                let ctrl_down = (GetKeyState(VK_CONTROL) as u16 & 0x8000) != 0;
                if (vk == VK_F11 && !is_repeat) || (msg == WM_SYSKEYDOWN && vk == VK_RETURN && is_alt && !is_repeat) {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            let next = !st.is_fullscreen;
                            set_ptz_fullscreen(hwnd, st, next);
                        }
                    });
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                    return 0;
                }
                if vk == VK_DELETE && !is_repeat {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            if st.gui.active_field == PtzField::None {
                                st.gui.ptz_remove_selected_staged();
                            }
                        }
                    });
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                    return 0;
                }
                if ctrl_down && vk == (b'O' as u32) && !is_repeat {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.suppress_next_char = true;
                        }
                    });
                    ptz_dispatch_request(hwnd, PtzUiRequest::OpenInPtz);
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                    return 0;
                }
                if msg == WM_SYSKEYDOWN { DefWindowProcW(hwnd, msg, wparam, lparam) } else { 0 }
            }
            WM_CHAR => {
                let suppressed = PTZ_APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        if st.suppress_next_char {
                            st.suppress_next_char = false;
                            return true;
                        }
                    }
                    false
                });
                if suppressed { return 0; }
                let mut req: Option<PtzUiRequest> = None;
                if let Some(ch) = char::from_u32((wparam & 0xFFFF) as u32) {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            req = st.gui.ptz_gui_char(ch, &st.pool);
                        }
                    });
                }
                if let Some(r) = req {
                    ptz_dispatch_request(hwnd, r);
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_MOUSEMOVE => {
                if let Some((sx, sy)) = ptz_client_to_surface(hwnd, lparam) {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.gui.ptz_gui_mouse_move(sx, sy);
                        }
                    });
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_LBUTTONUP => {
                ReleaseCapture();
                PTZ_APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        st.gui.ptz_gui_mouse_up();
                    }
                });
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_LBUTTONDBLCLK => {
                let mut req: Option<PtzUiRequest> = None;
                if let Some((sx, sy)) = ptz_client_to_surface(hwnd, lparam) {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            req = st.gui.ptz_gui_dblclick(sx, sy);
                        }
                    });
                }
                if let Some(r) = req {
                    ptz_dispatch_request(hwnd, r);
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_MOUSEWHEEL => {
                let delta = ((wparam >> 16) as u16 as i16) as i32;
                PTZ_APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        st.gui.ptz_gui_wheel(delta);
                    }
                });
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_DROPFILES => {
                let hdrop = wparam as *mut std::ffi::c_void;
                let count = DragQueryFileW(hdrop, 0xFFFF_FFFF, std::ptr::null_mut(), 0);
                let mut dropped = Vec::new();
                for idx in 0..count {
                    let mut buf = vec![0u16; 1024];
                    let len = DragQueryFileW(hdrop, idx, buf.as_mut_ptr(), buf.len() as u32) as usize;
                    if len > 0 {
                        dropped.push(PathBuf::from(String::from_utf16_lossy(&buf[..len])));
                    }
                }
                DragFinish(hdrop);
                if !dropped.is_empty() {
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            st.gui.ptz_handle_dropped_paths(&dropped);
                        }
                    });
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                0
            }
            WM_LBUTTONDOWN => {
                let mut req: Option<PtzUiRequest> = None;
                if let Some((sx, sy)) = ptz_client_to_surface(hwnd, lparam) {
                    let mut need_cap = false;
                    PTZ_APP.with(|cell| {
                        if let Some(ref mut st) = *cell.borrow_mut() {
                            req = st.gui.ptz_gui_click(sx, sy, &st.pool);
                            need_cap = st.gui.scroll_drag != stackc::ptz_gui_core::PtzScrollDrag::None;
                        }
                    });
                    if need_cap {
                        SetCapture(hwnd);
                    }
                }
                if let Some(action) = req {
                    ptz_dispatch_request(hwnd, action);
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
                0
            }
            WM_DESTROY => {
                KillTimer(hwnd, TIMER_WORKER);
                KillTimer(hwnd, TIMER_BATCH);
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn try_forward_to_existing(action: PtzLaunchAction, level: PtzLevel, paths: &[PathBuf]) -> bool {
        if !matches!(action, PtzLaunchAction::StageBatch | PtzLaunchAction::QuickCompress) || paths.is_empty() {
            return false;
        }
        let cls = to_wide("PtzArchiverMainWnd");
        // SAFETY: Queries top-level window by class name and forwards UTF-8 payload via synchronous SendMessageW(WM_COPYDATA).
        unsafe {
            let existing = FindWindowW(cls.as_ptr(), std::ptr::null());
            if existing.is_null() {
                return false;
            }
            let tag = if action == PtzLaunchAction::QuickCompress { "QUICK" } else { "STAGE" };
            let mut body = format!("{}|{}", tag, level.label());
            for p in paths {
                body.push('\n');
                body.push_str(&p.display().to_string());
            }
            let bytes = body.as_bytes();
            let cds = COPYDATASTRUCT {
                dw_data: PTZ_IPC_MAGIC,
                cb_data: bytes.len() as u32,
                lp_data: bytes.as_ptr() as *const std::ffi::c_void,
            };
            SendMessageW(existing, WM_COPYDATA, 0, &cds as *const COPYDATASTRUCT as LPARAM);
            true
        }
    }

    pub fn run_ptz_window(
        gui: PtzGuiState,
        pool: ParallelPool,
        start_fs: bool,
        keep_console: bool,
        launch_action: PtzLaunchAction,
        batch_paths: &[PathBuf],
    ) -> i32 {
        ptz_enable_dpi();
        if !keep_console {
            // SAFETY: Detaches auto-allocated console when launched from Windows Explorer or Start Menu.
            unsafe { let _ = FreeConsole(); }
        }

        let mtx_name = to_wide("Local\\PtzArchiverBatchInitMutex");
        // SAFETY: Named Win32 mutex serializes FindWindowW + CreateWindowExW when Explorer spawns multiple instances.
        let hmutex = unsafe { CreateMutexW(std::ptr::null(), 0, mtx_name.as_ptr()) };
        if hmutex != 0 {
            // SAFETY: Valid mutex handle waited briefly during single-instance batch lookup.
            unsafe { WaitForSingleObject(hmutex, 3000); }
        }
        let forwarded = try_forward_to_existing(launch_action, gui.level, batch_paths);
        if forwarded {
            if hmutex != 0 {
                // SAFETY: Releases mutex before early exit on forwarded slave instance.
                unsafe { ReleaseMutex(hmutex); CloseHandle(hmutex); }
            }
            return 0;
        }

        PTZ_APP.with(|c| {
            *c.borrow_mut() = Some(PtzHostState {
                gui,
                pool: Arc::new(pool),
                is_fullscreen: false,
                saved_style: (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as i32,
                saved_placement: WINDOWPLACEMENT::default(),
                suppress_next_char: false,
                worker: None,
                batch_quick_pending: launch_action == PtzLaunchAction::QuickCompress,
            });
        });

        let class_name = to_wide("PtzArchiverMainWnd");
        let title = to_wide("PTZ Archiver (.ptz) - Solid High-Ratio Compressor");
        // SAFETY: Standard Win32 window registration, creation, and UI message loop on main thread.
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x000B,
                lpfnWndProc: ptz_main_wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut(),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: std::ptr::null_mut(),
                lpszMenuName: std::ptr::null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                96,
                64,
                (PTZ_W as i32) + 16,
                (PTZ_H as i32) + 40,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            );
            if hmutex != 0 {
                ReleaseMutex(hmutex);
                CloseHandle(hmutex);
            }
            if hwnd.is_null() {
                return 1;
            }
            ShowWindow(hwnd, SW_SHOW);
            DragAcceptFiles(hwnd, 1);
            if start_fs {
                PTZ_APP.with(|cell| {
                    if let Some(ref mut st) = *cell.borrow_mut() {
                        set_ptz_fullscreen(hwnd, st, true);
                    }
                });
            }
            match launch_action {
                PtzLaunchAction::QuickCompress => {
                    SetTimer(hwnd, TIMER_BATCH, 200, std::ptr::null());
                }
                PtzLaunchAction::QuickExtractHere | PtzLaunchAction::QuickExtractFolder => {
                    ptz_dispatch_request(hwnd, PtzUiRequest::StartExtractAll);
                }
                PtzLaunchAction::VerifyArchive => {
                    ptz_dispatch_request(hwnd, PtzUiRequest::StartVerify);
                }
                _ => {}
            }
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            PTZ_APP.with(|c| *c.borrow_mut() = None);
            0
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let pool = ParallelPool::new(None);
    let mut gui = PtzGuiState::new();
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut action = PtzLaunchAction::Normal;
    let mut compress_now: Option<PathBuf> = None;
    let mut extract_here: Option<PathBuf> = None;
    let mut verify_target: Option<PathBuf> = None;
    let mut do_compress = false;
    let mut do_extract = false;
    let mut smoke = false;
    let mut fullscreen = false;
    let mut keep_console = false;
    let mut snap: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--add" if i + 1 < args.len() => {
                i += 1;
                positional.push(PathBuf::from(&args[i]));
            }
            "--out" if i + 1 < args.len() => {
                i += 1;
                gui.out_ptz = args[i].clone();
            }
            "--open" if i + 1 < args.len() => {
                i += 1;
                gui.ptz_open_archive(Path::new(&args[i]));
            }
            "--extract-to" if i + 1 < args.len() => {
                i += 1;
                gui.extract_dir = args[i].clone();
            }
            "--level" if i + 1 < args.len() => {
                i += 1;
                gui.level = PtzLevel::level_from_name(&args[i]);
            }
            "--workdir" if i + 1 < args.len() => {
                i += 1;
                gui.ptz_stage_path(Path::new(&args[i]));
            }
            "--stage" => action = PtzLaunchAction::StageBatch,
            "--quick-compress" | "--sendto" => action = PtzLaunchAction::QuickCompress,
            "--quick-extract-here" if i + 1 < args.len() => {
                i += 1;
                let p = PathBuf::from(&args[i]);
                gui.ptz_open_archive(&p);
                gui.extract_dir = p
                    .parent()
                    .filter(|par| !par.as_os_str().is_empty())
                    .map(|par| par.display().to_string())
                    .unwrap_or_else(|| ".".into());
                action = PtzLaunchAction::QuickExtractHere;
            }
            "--quick-extract-folder" if i + 1 < args.len() => {
                i += 1;
                gui.ptz_open_archive(Path::new(&args[i]));
                action = PtzLaunchAction::QuickExtractFolder;
            }
            "--extract-dialog" if i + 1 < args.len() => {
                i += 1;
                gui.ptz_open_archive(Path::new(&args[i]));
                gui.active_field = PtzField::ExtractDir;
                gui.tab = PtzTab::Extract;
                action = PtzLaunchAction::ExtractDialog;
            }
            "--compress-now" if i + 1 < args.len() => {
                i += 1;
                compress_now = Some(PathBuf::from(&args[i]));
            }
            "--extract-here" if i + 1 < args.len() => {
                i += 1;
                extract_here = Some(PathBuf::from(&args[i]));
            }
            "--verify" if i + 1 < args.len() => {
                i += 1;
                verify_target = Some(PathBuf::from(&args[i]));
                action = PtzLaunchAction::VerifyArchive;
            }
            "--run-compress" => do_compress = true,
            "--run-extract" => do_extract = true,
            "--smoke" => smoke = true,
            "--fullscreen" => fullscreen = true,
            "--keep-console" => keep_console = true,
            "--snapshot" if i + 1 < args.len() => {
                i += 1;
                snap = Some(args[i].clone());
            }
            other if !other.starts_with('-') => {
                positional.push(PathBuf::from(other));
            }
            _ => {}
        }
        i += 1;
    }

    if !positional.is_empty() {
        gui.ptz_handle_dropped_paths(&positional);
    }
    if let Some(ref p) = compress_now {
        gui.ptz_stage_path(p);
        if let Err(e) = gui.ptz_do_compress(&pool) {
            eprintln!("PTZ_GUI_ERR|{}", e);
            if smoke {
                return ExitCode::from(1);
            }
        }
    }
    if let Some(ref p) = extract_here {
        gui.ptz_open_archive(p);
        if let Err(e) = gui.ptz_do_extract_all(&pool) {
            eprintln!("PTZ_GUI_ERR|{}", e);
            if smoke {
                return ExitCode::from(1);
            }
        }
    }
    if let Some(ref p) = verify_target {
        gui.ptz_open_archive(p);
        if smoke || snap.is_some() {
            let _ = gui.ptz_do_verify(&pool);
        }
    }
    if do_compress {
        if let Err(e) = gui.ptz_do_compress(&pool) {
            eprintln!("PTZ_GUI_COMPRESS_ERR|{}", e);
            return ExitCode::from(1);
        }
    }
    if do_extract {
        if let Err(e) = gui.ptz_do_extract_all(&pool) {
            eprintln!("PTZ_GUI_EXTRACT_ERR|{}", e);
            return ExitCode::from(1);
        }
    }

    if let Some(ref bmp) = snap {
        let px = gui.render_ptz_gui();
        if let Err(e) = write_bmp_rgba(bmp, PTZ_W, PTZ_H, px, true) {
            eprintln!("PTZ_GUI_SNAP_ERR|{}", e);
            return ExitCode::from(1);
        }
        println!("PTZ_GUI_SNAPSHOT|ok=true|path={}", bmp);
    }

    if smoke || snap.is_some() {
        let px = gui.render_ptz_gui();
        println!(
            "PTZ_GUI_SMOKE|ok=true|bytes={}|tab={:?}|status={}",
            px.len(),
            gui.tab,
            gui.status_msg
        );
        return ExitCode::SUCCESS;
    }

    #[cfg(windows)]
    {
        let code = win32_ptz_app::run_ptz_window(gui, pool, fullscreen, keep_console, action, &positional);
        return ExitCode::from(code as u8);
    }
    #[cfg(not(windows))]
    {
        let _ = action;
        ExitCode::SUCCESS
    }
}
