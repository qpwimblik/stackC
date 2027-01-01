//! Shared Pure-Rust Native Windows Installer (.msi) FFI & Database Helpers.
//! Leaf module used by `build_deep_calc_msi` and `build_sae_msi` (`cycles=0`, zero external crates).

#[cfg(windows)]
use std::path::Path;

use crate::sae;

#[cfg(windows)]
pub mod msi_ffi {
    pub type MsiHandle = u32;
    pub const MSIDBOPEN_CREATE: usize = 3;
    pub const VT_I4: u32 = 3;
    pub const VT_LPSTR: u32 = 30;

    pub const PID_TITLE: u32 = 2;
    pub const PID_SUBJECT: u32 = 3;
    pub const PID_AUTHOR: u32 = 4;
    pub const PID_KEYWORDS: u32 = 5;
    pub const PID_COMMENTS: u32 = 6;
    pub const PID_TEMPLATE: u32 = 7;
    pub const PID_REVNUMBER: u32 = 9;
    pub const PID_PAGECOUNT: u32 = 14;
    pub const PID_WORDCOUNT: u32 = 15;
    pub const PID_APPNAME: u32 = 18;
    pub const PID_SECURITY: u32 = 19;

    #[link(name = "msi")]
    extern "system" {
        pub fn MsiOpenDatabaseW(
            szDatabasePath: *const u16,
            szPersist: *const u16,
            phDatabase: *mut MsiHandle,
        ) -> u32;
        pub fn MsiDatabaseOpenViewW(
            hDatabase: MsiHandle,
            szQuery: *const u16,
            phView: *mut MsiHandle,
        ) -> u32;
        pub fn MsiViewExecute(hView: MsiHandle, hRecord: MsiHandle) -> u32;
        pub fn MsiViewClose(hView: MsiHandle) -> u32;
        pub fn MsiCreateRecord(cParams: u32) -> MsiHandle;
        pub fn MsiRecordSetStringW(hRecord: MsiHandle, iField: u32, szValue: *const u16) -> u32;
        pub fn MsiRecordSetStreamW(hRecord: MsiHandle, iField: u32, szFilePath: *const u16) -> u32;
        pub fn MsiDatabaseCommit(hDatabase: MsiHandle) -> u32;
        pub fn MsiGetSummaryInformationW(
            hDatabase: MsiHandle,
            szDatabasePath: *const u16,
            uiUpdateCount: u32,
            phSummaryInfo: *mut MsiHandle,
        ) -> u32;
        pub fn MsiSummaryInfoSetPropertyW(
            hSummaryInfo: MsiHandle,
            uiProperty: u32,
            uiDataType: u32,
            iValue: i32,
            pftValue: *const std::ffi::c_void,
            szValue: *const u16,
        ) -> u32;
        pub fn MsiSummaryInfoPersist(hSummaryInfo: MsiHandle) -> u32;
        pub fn MsiCloseHandle(hAny: MsiHandle) -> u32;
    }

    pub fn to_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }
}

#[cfg(windows)]
pub fn msi_exec_sql(db: msi_ffi::MsiHandle, sql: &str) -> Result<(), String> {
    let wq = msi_ffi::to_wide(sql);
    let mut view: msi_ffi::MsiHandle = 0;
    let rc = unsafe { msi_ffi::MsiDatabaseOpenViewW(db, wq.as_ptr(), &mut view) };
    if rc != 0 {
        return Err(format!("MsiDatabaseOpenViewW failed rc={} sql={}", rc, sql));
    }
    let rc_ex = unsafe { msi_ffi::MsiViewExecute(view, 0) };
    unsafe {
        let _ = msi_ffi::MsiViewClose(view);
        let _ = msi_ffi::MsiCloseHandle(view);
    }
    if rc_ex != 0 {
        return Err(format!("MsiViewExecute failed rc={} sql={}", rc_ex, sql));
    }
    Ok(())
}

#[cfg(windows)]
pub fn sql_quote(s: &str) -> String {
    s.replace('\'', "''")
}

#[cfg(windows)]
pub fn msi_insert_stream(
    db: msi_ffi::MsiHandle,
    name: &str,
    file_path: &Path,
) -> Result<(), String> {
    let wq = msi_ffi::to_wide("INSERT INTO `_Streams` (`Name`, `Data`) VALUES (?, ?)");
    let mut view: msi_ffi::MsiHandle = 0;
    let rc = unsafe { msi_ffi::MsiDatabaseOpenViewW(db, wq.as_ptr(), &mut view) };
    if rc != 0 {
        return Err(format!("open _Streams view failed rc={}", rc));
    }
    let rec = unsafe { msi_ffi::MsiCreateRecord(2) };
    if rec == 0 {
        unsafe { msi_ffi::MsiCloseHandle(view) };
        return Err("MsiCreateRecord failed".into());
    }
    let wname = msi_ffi::to_wide(name);
    let wpath = msi_ffi::to_wide(&file_path.to_string_lossy());
    let r1 = unsafe { msi_ffi::MsiRecordSetStringW(rec, 1, wname.as_ptr()) };
    let r2 = if r1 == 0 {
        unsafe { msi_ffi::MsiRecordSetStreamW(rec, 2, wpath.as_ptr()) }
    } else {
        0
    };
    let r3 = if r1 == 0 && r2 == 0 {
        unsafe { msi_ffi::MsiViewExecute(view, rec) }
    } else {
        0
    };
    unsafe {
        let _ = msi_ffi::MsiViewClose(view);
        let _ = msi_ffi::MsiCloseHandle(rec);
        let _ = msi_ffi::MsiCloseHandle(view);
    }
    if r1 != 0 || r2 != 0 || r3 != 0 {
        return Err(format!("_Streams insert failed r1={} r2={} r3={}", r1, r2, r3));
    }
    Ok(())
}

pub fn deterministic_guid(tag: &str, seed_hex: &str) -> String {
    let h = sae::sc_sha256_str(&format!("{}|{}", tag, seed_hex));
    let b = h.as_bytes();
    let hex_slice = |s: usize, e: usize| -> String {
        String::from_utf8_lossy(&b[s..e]).to_ascii_uppercase()
    };
    format!(
        "{{{}-{}-4{}-8{}-{}}}",
        hex_slice(0, 8),
        hex_slice(8, 12),
        hex_slice(13, 16),
        hex_slice(17, 20),
        hex_slice(20, 32)
    )
}

/// Runs `makecab.exe` from a clean PID-scoped ASCII stage directory to avoid non-ASCII path failures.
#[cfg(windows)]
pub fn run_makecab_ascii_staged(
    ddf_contents: &str,
    files: &[(&std::path::Path, &str)],
    out_cab: &std::path::Path,
) -> Result<(), String> {
    let stage = std::env::temp_dir().join(format!("sc_msi_stage_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&stage);
    std::fs::create_dir_all(&stage).map_err(|e| format!("stage mkdir {}: {e}", stage.display()))?;
    for &(src, staged_name) in files {
        std::fs::copy(src, stage.join(staged_name))
            .map_err(|e| format!("stage copy {} -> {staged_name}: {e}", src.display()))?;
    }
    let ddf_path = stage.join("pkg.ddf");
    std::fs::write(&ddf_path, ddf_contents).map_err(|e| format!("write pkg.ddf: {e}"))?;
    let out = std::process::Command::new("makecab.exe")
        .args(["/F", "pkg.ddf"])
        .current_dir(&stage)
        .output()
        .map_err(|e| format!("makecab_spawn_err:{e}"))?;
    if !out.status.success() {
        let _ = std::fs::remove_dir_all(&stage);
        return Err(format!(
            "makecab_failed: status={} stdout={} stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ));
    }
    let cab_src = stage.join(out_cab.file_name().unwrap_or_else(|| std::ffi::OsStr::new("disk1.cab")));
    if !cab_src.is_file() {
        let _ = std::fs::remove_dir_all(&stage);
        return Err(format!("makecab did not produce expected cabinet {}", cab_src.display()));
    }
    let copy_res = std::fs::copy(&cab_src, out_cab);
    let _ = std::fs::remove_dir_all(&stage);
    copy_res.map_err(|e| format!("copy cab {} -> {}: {e}", cab_src.display(), out_cab.display()))?;
    Ok(())
}
