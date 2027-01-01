//! Shared Daemon Lifecycle, Config Resolution, Console Attach, and Clipboard Utilities.
//! Leaf module depending only on `crate::deep_io` (`cycles=0`, zero external crates).

use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use crate::deep_io::now_secs;

#[cfg(windows)]
mod win_daemon_ffi {
    use std::ffi::c_void;

    pub type HANDLE = *mut c_void;
    pub type HWND = *mut c_void;
    pub type HGLOBAL = *mut c_void;
    pub const ERROR_ALREADY_EXISTS: u32 = 183;
    pub const SYNCHRONIZE: u32 = 0x0010_0000;
    pub const GMEM_MOVEABLE: u32 = 0x0002;
    pub const CF_UNICODETEXT: u32 = 13;
    pub const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5;
    pub const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateMutexW(
            lpMutexAttributes: *mut c_void,
            bInitialOwner: i32,
            lpName: *const u16,
        ) -> HANDLE;
        pub fn OpenMutexW(dwDesiredAccess: u32, bInheritHandle: i32, lpName: *const u16) -> HANDLE;
        pub fn CloseHandle(hObject: HANDLE) -> i32;
        pub fn GetLastError() -> u32;
        pub fn GetStdHandle(nStdHandle: u32) -> HANDLE;
        pub fn GetFileType(hFile: HANDLE) -> u32;
        pub fn AttachConsole(dwProcessId: u32) -> i32;
        pub fn GlobalAlloc(uFlags: u32, dwBytes: usize) -> HGLOBAL;
        pub fn GlobalFree(hMem: HGLOBAL) -> HGLOBAL;
        pub fn GlobalLock(hMem: HGLOBAL) -> *mut c_void;
        pub fn GlobalUnlock(hMem: HGLOBAL) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        pub fn OpenClipboard(hWndNewOwner: HWND) -> i32;
        pub fn EmptyClipboard() -> i32;
        pub fn SetClipboardData(uFormat: u32, hMem: HGLOBAL) -> HANDLE;
        pub fn CloseClipboard() -> i32;
    }

    pub fn to_wide(s: &str) -> Vec<u16> {
        let mut w: Vec<u16> = s.encode_utf16().collect();
        w.push(0);
        w
    }
}

/// Cross-process single-instance mutex guard.
pub struct NamedMutexGuard {
    #[cfg(windows)]
    handle_addr: usize,
    #[cfg(not(windows))]
    _dummy: u8,
}

impl NamedMutexGuard {
    /// Attempts to create and own a named mutex; returns `None` if already held.
    pub fn try_acquire_named(mutex_name: &str) -> Option<Self> {
        #[cfg(windows)]
        {
            let wname = win_daemon_ffi::to_wide(mutex_name);
            unsafe {
                let h = win_daemon_ffi::CreateMutexW(std::ptr::null_mut(), 0, wname.as_ptr());
                if h.is_null() {
                    return None;
                }
                if win_daemon_ffi::GetLastError() == win_daemon_ffi::ERROR_ALREADY_EXISTS {
                    win_daemon_ffi::CloseHandle(h);
                    return None;
                }
                Some(Self {
                    handle_addr: h as usize,
                })
            }
        }
        #[cfg(not(windows))]
        {
            let _ = mutex_name;
            Some(Self { _dummy: 0 })
        }
    }

    /// Creates or opens a shared named mutex handle held for the guard's lifetime (even if already held).
    pub fn hold_shared_named(mutex_name: &str) -> Self {
        #[cfg(windows)]
        {
            let wname = win_daemon_ffi::to_wide(mutex_name);
            let h = unsafe {
                win_daemon_ffi::CreateMutexW(std::ptr::null_mut(), 0, wname.as_ptr())
            };
            Self {
                handle_addr: h as usize,
            }
        }
        #[cfg(not(windows))]
        {
            let _ = mutex_name;
            Self { _dummy: 0 }
        }
    }

    /// Explicitly releases the underlying mutex handle early.
    pub fn release(mut self) {
        #[cfg(windows)]
        unsafe {
            if self.handle_addr != 0 {
                win_daemon_ffi::CloseHandle(self.handle_addr as win_daemon_ffi::HANDLE);
                self.handle_addr = 0;
            }
        }
        let _ = &mut self;
    }
}

impl Drop for NamedMutexGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if self.handle_addr != 0 {
                win_daemon_ffi::CloseHandle(self.handle_addr as win_daemon_ffi::HANDLE);
                self.handle_addr = 0;
            }
        }
    }
}

/// Returns true if a named mutex is currently held by a running process.
pub fn is_named_mutex_held(mutex_name: &str) -> bool {
    #[cfg(windows)]
    {
        let wname = win_daemon_ffi::to_wide(mutex_name);
        unsafe {
            let h = win_daemon_ffi::OpenMutexW(win_daemon_ffi::SYNCHRONIZE, 0, wname.as_ptr());
            if !h.is_null() {
                win_daemon_ffi::CloseHandle(h);
                return true;
            }
            // ERROR_ACCESS_DENIED (5) means the mutex exists under an elevated owner.
            #[link(name = "kernel32")]
            extern "system" {
                fn GetLastError() -> u32;
            }
            if GetLastError() == 5 {
                return true;
            }
        }
    }
    #[cfg(not(windows))]
    let _ = mutex_name;
    false
}

pub fn write_stop_signal(install_dir: &Path, stop_file_name: &str) -> Result<(), String> {
    fs::create_dir_all(install_dir).map_err(|e| format!("mkdir_err:{}", e))?;
    let stop_file = install_dir.join(stop_file_name);
    fs::write(&stop_file, format!("stop={}\n", now_secs()))
        .map_err(|e| format!("write_stop_err:{}", e))
}

pub fn clear_stop_signal_file(install_dir: &Path, stop_file_name: &str) {
    let _ = fs::remove_file(install_dir.join(stop_file_name));
}

pub fn is_stop_signal_present(install_dir: &Path, stop_file_name: &str) -> bool {
    install_dir.join(stop_file_name).exists()
}

/// Cleans up leftover `.prev.exe` / `.new.exe` binaries after an atomic self-update.
pub fn cleanup_staged_prev_exe(current_exe: &Path, default_stem: &str) {
    let Some(dir) = current_exe.parent() else {
        return;
    };
    let stem = current_exe
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(default_stem);
    let prev = dir.join(format!("{}.prev.exe", stem));
    let staged = dir.join(format!("{}.new.exe", stem));
    if prev.exists() {
        for _ in 0..10 {
            if fs::remove_file(&prev).is_ok() {
                break;
            }
            thread::sleep(Duration::from_millis(80));
        }
    }
    if staged.exists() {
        let _ = fs::remove_file(&staged);
    }
    let ts_prefix = format!("{}.prev.", stem);
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_file() {
                continue;
            }
            if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                if let Some(mid) = fname.strip_prefix(&ts_prefix).and_then(|s| s.strip_suffix(".exe")) {
                    if !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit()) {
                        let _ = fs::remove_file(&p);
                    }
                }
            }
        }
    }
}

/// Resolves the stackC workspace root using CWD marker, exe-local config file, or `target/release`.
pub fn resolve_workspace_root(marker_rel: &Path, cfg_file_name: &str, fallback_ws: Option<&str>) -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("Cargo.toml").exists() && cwd.join(marker_rel).exists() {
            return cwd;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cfg_file = dir.join(cfg_file_name);
            if let Ok(txt) = fs::read_to_string(&cfg_file) {
                for line in txt.lines() {
                    if let Some((k, v)) = line.trim().split_once('=') {
                        if k.trim() == "workspace" && !v.trim().is_empty() {
                            let p = PathBuf::from(v.trim());
                            if fallback_ws.is_none() || p.exists() {
                                return p;
                            }
                        }
                    }
                }
            }
            if let Some(p2) = dir.parent().and_then(|p| p.parent()) {
                if p2.join("Cargo.toml").exists() {
                    return p2.to_path_buf();
                }
            }
        }
    }
    fallback_ws.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

/// Resolves the default workspace root for stackC tools/daemons from `cfg_file_name`.
pub fn resolve_stackc_workspace(
    marker_dir: &str,
    marker_file: &str,
    cfg_file_name: &str,
    fallback_ws: Option<&str>,
) -> PathBuf {
    resolve_workspace_root(
        Path::new(marker_dir).join(marker_file).as_path(),
        cfg_file_name,
        fallback_ws,
    )
}

/// Resolves config file path and install directory given an optional CLI override.
pub fn resolve_config_file_path(
    override_path: Option<&Path>,
    default_install_dir: &Path,
    cfg_file_name: &str,
    fallback_in_ws: Option<&Path>,
) -> (PathBuf, PathBuf) {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| default_install_dir.to_path_buf());
    let chosen = override_path.map(PathBuf::from).unwrap_or_else(|| {
        let near_exe = exe_dir.join(cfg_file_name);
        if near_exe.is_file() {
            return near_exe;
        }
        let installed = default_install_dir.join(cfg_file_name);
        if installed.is_file() {
            return installed;
        }
        if let Some(ws_cfg) = fallback_in_ws {
            return ws_cfg.to_path_buf();
        }
        near_exe
    });
    let install_dir = chosen
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(PathBuf::from)
        .unwrap_or(exe_dir);
    (chosen, install_dir)
}

/// Parses `key=value` pairs from a configuration file, skipping blank lines and `#` comments.
pub fn parse_kv_config_file(path: &Path) -> Vec<(String, String)> {
    let Ok(txt) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in txt.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            out.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    out
}

/// Attaches the parent console for Windows subsystem GUI executables when invoked from CLI.
#[cfg(windows)]
pub fn attach_parent_console_if_needed() {
    unsafe {
        let h = win_daemon_ffi::GetStdHandle(win_daemon_ffi::STD_OUTPUT_HANDLE);
        if h.is_null()
            || h == (-1isize as win_daemon_ffi::HANDLE)
            || win_daemon_ffi::GetFileType(h) == 0
        {
            let _ = win_daemon_ffi::AttachConsole(win_daemon_ffi::ATTACH_PARENT_PROCESS);
        }
    }
}

#[cfg(not(windows))]
pub fn attach_parent_console_if_needed() {}

/// Copies UTF-16 text to the Windows clipboard for `hwnd`.
#[cfg(windows)]
pub unsafe fn copy_utf16_clipboard(hwnd: *mut std::ffi::c_void, text: &str) -> bool {
    if win_daemon_ffi::OpenClipboard(hwnd) == 0 {
        return false;
    }
    win_daemon_ffi::EmptyClipboard();
    let w = win_daemon_ffi::to_wide(text);
    let bytes = w.len() * 2;
    let hmem = win_daemon_ffi::GlobalAlloc(win_daemon_ffi::GMEM_MOVEABLE, bytes);
    let mut copied = false;
    if !hmem.is_null() {
        let ptr = win_daemon_ffi::GlobalLock(hmem) as *mut u16;
        if !ptr.is_null() {
            // SAFETY: ptr is non-null GlobalLock pointer of w.len()*2 bytes from GlobalAlloc.
            std::ptr::copy_nonoverlapping(w.as_ptr(), ptr, w.len());
            win_daemon_ffi::GlobalUnlock(hmem);
            let set_ok = !win_daemon_ffi::SetClipboardData(win_daemon_ffi::CF_UNICODETEXT, hmem).is_null();
            if set_ok {
                copied = true;
            } else {
                win_daemon_ffi::GlobalFree(hmem);
            }
        } else {
            win_daemon_ffi::GlobalFree(hmem);
        }
    }
    win_daemon_ffi::CloseClipboard();
    copied
}
