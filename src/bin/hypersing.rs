//! `hypersing.exe` — HyperSing Studio 1.0 (`.mid` + Sound + `.txt`/Words Autotuning Singing Voice App).
//!
//! Pure Rust `std` + Win32 FFI (`user32`, `gdi32`, `comdlg32`, `winmm`, `shell32`, `msi`).
//! Supports interactive GUI (`1120x720` piano-roll + pitch trace + live karaoke + editable lyrics),
//! drag-and-drop (`.mid`, `.wav`/`.mp3`, `.txt`), headless CLI rendering, and standalone `.msi` packaging.

#![windows_subsystem = "windows"]
#![allow(non_snake_case, non_camel_case_types, dead_code, clashing_extern_declarations)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Instant;

use stackc::daemon_common::attach_parent_console_if_needed;
use stackc::hyperfocal::write_bmp_rgba;
use stackc::hypersing_engine::{
    sing_build_demo_midi, sing_decode_sound_file, sing_parse_smf_midi, sing_render_project,
    SingConfig, SingHarmonyMode, SingRenderResult, SingScale, SingVoiceMode,
    DEMO_HYPERSING_LYRICS,
};
use stackc::hypersing_gui_core::{
    sing_map_client, HyperSingAction, HyperSingGuiState, SING_H, SING_W,
};
use stackc::hyperwin_speech::stop_speaking;

fn parse_sing_cli_flags(args: &[String]) -> SingConfig {
    let mut cfg = SingConfig::default();
    let get_val = |k: &str| -> Option<String> {
        args.iter()
            .position(|a| a == k)
            .and_then(|p| args.get(p + 1).cloned())
    };
    if let Some(m) = get_val("--mode") {
        cfg.voice_mode = match m.to_ascii_lowercase().as_str() {
            "winvoice" | "vocoder" => SingVoiceMode::WinVoiceVocoder,
            "autotune" | "psola" => SingVoiceMode::AudioAutotune,
            _ => SingVoiceMode::KlattSinger,
        };
    }
    if let Some(s) = get_val("--scale") {
        cfg.scale = match s.to_ascii_lowercase().as_str() {
            "auto" => SingScale::Auto,
            "minor" => SingScale::Minor,
            "pentatonic" => SingScale::Pentatonic,
            "chromatic" => SingScale::Chromatic,
            _ => SingScale::Major,
        };
    }
    if let Some(h) = get_val("--harmony") {
        cfg.harmony = match h.to_ascii_lowercase().as_str() {
            "solo" => SingHarmonyMode::Solo,
            "choir" => SingHarmonyMode::MidiChoir,
            _ => SingHarmonyMode::TrioChord,
        };
    }
    if let Some(r) = get_val("--retune").and_then(|v| v.parse::<f32>().ok()) {
        cfg.retune_ms = r.clamp(0.0, 95.0);
    }
    cfg
}

#[cfg(windows)]
mod hypersing_msi {
    use super::*;
    use stackc::win_tray_common::{encode_ico_32x32, generate_orb_rgba, TrayState};
    use stackc::msi_common::{
        deterministic_guid, msi_exec_sql, msi_ffi, msi_insert_stream, sql_quote,
    };

    fn sing_msi_tables(db: msi_ffi::MsiHandle) -> Result<(), String> {
        let ddls = [
            "CREATE TABLE `Property` (`Property` CHAR(72) NOT NULL, `Value` LONGCHAR NOT NULL PRIMARY KEY `Property`)",
            "CREATE TABLE `Directory` (`Directory` CHAR(72) NOT NULL, `Directory_Parent` CHAR(72), `DefaultDir` CHAR(255) NOT NULL LOCALIZABLE PRIMARY KEY `Directory`)",
            "CREATE TABLE `Feature` (`Feature` CHAR(38) NOT NULL, `Feature_Parent` CHAR(38), `Title` CHAR(64) LOCALIZABLE, `Description` CHAR(255) LOCALIZABLE, `Display` SHORT, `Level` SHORT NOT NULL, `Directory_` CHAR(72), `Attributes` SHORT NOT NULL PRIMARY KEY `Feature`)",
            "CREATE TABLE `Component` (`Component` CHAR(72) NOT NULL, `ComponentId` CHAR(38), `Directory_` CHAR(72) NOT NULL, `Attributes` SHORT NOT NULL, `Condition` CHAR(255), `KeyPath` CHAR(72) PRIMARY KEY `Component`)",
            "CREATE TABLE `FeatureComponents` (`Feature_` CHAR(38) NOT NULL, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Feature_`, `Component_`)",
            "CREATE TABLE `File` (`File` CHAR(72) NOT NULL, `Component_` CHAR(72) NOT NULL, `FileName` CHAR(255) NOT NULL LOCALIZABLE, `FileSize` LONG NOT NULL, `Version` CHAR(72), `Language` CHAR(20), `Attributes` SHORT, `Sequence` SHORT NOT NULL PRIMARY KEY `File`)",
            "CREATE TABLE `Media` (`DiskId` SHORT NOT NULL, `LastSequence` SHORT NOT NULL, `DiskPrompt` CHAR(64) LOCALIZABLE, `Cabinet` CHAR(255), `VolumeLabel` CHAR(32), `Source` CHAR(72) PRIMARY KEY `DiskId`)",
            "CREATE TABLE `Registry` (`Registry` CHAR(72) NOT NULL, `Root` SHORT NOT NULL, `Key` CHAR(255) NOT NULL LOCALIZABLE, `Name` CHAR(255) LOCALIZABLE, `Value` LONGCHAR LOCALIZABLE, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Registry`)",
            "CREATE TABLE `Shortcut` (`Shortcut` CHAR(72) NOT NULL, `Directory_` CHAR(72) NOT NULL, `Name` CHAR(128) NOT NULL LOCALIZABLE, `Component_` CHAR(72) NOT NULL, `Target` CHAR(72) NOT NULL, `Arguments` CHAR(255), `Description` CHAR(255) LOCALIZABLE, `Hotkey` SHORT, `Icon_` CHAR(72), `IconIndex` SHORT, `ShowCmd` SHORT, `WkDir` CHAR(72) PRIMARY KEY `Shortcut`)",
            "CREATE TABLE `RemoveFile` (`FileKey` CHAR(72) NOT NULL, `Component_` CHAR(72) NOT NULL, `FileName` CHAR(255) LOCALIZABLE, `DirProperty` CHAR(72) NOT NULL, `InstallMode` SHORT NOT NULL PRIMARY KEY `FileKey`)",
            "CREATE TABLE `Icon` (`Name` CHAR(72) NOT NULL, `Data` OBJECT PRIMARY KEY `Name`)",
            "CREATE TABLE `Upgrade` (`UpgradeCode` CHAR(38) NOT NULL, `VersionMin` CHAR(20), `VersionMax` CHAR(20), `Language` CHAR(255), `Attributes` LONG NOT NULL, `Remove` CHAR(255), `ActionProperty` CHAR(72) NOT NULL PRIMARY KEY `UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`)",
            "CREATE TABLE `InstallExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
            "CREATE TABLE `InstallUISequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
            "CREATE TABLE `AdminExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
        ];
        for d in ddls {
            msi_exec_sql(db, d)?;
        }
        Ok(())
    }

    fn sing_msi_icon(db: msi_ffi::MsiHandle, ico_path: &Path) -> Result<(), String> {
        let wq = msi_ffi::to_wide("INSERT INTO `Icon` (`Name`, `Data`) VALUES (?, ?)");
        let mut view: msi_ffi::MsiHandle = 0;
        let rc = unsafe { msi_ffi::MsiDatabaseOpenViewW(db, wq.as_ptr(), &mut view) };
        if rc != 0 {
            return Err(format!("open Icon view rc={}", rc));
        }
        let rec = unsafe { msi_ffi::MsiCreateRecord(2) };
        if rec == 0 {
            unsafe {
                let _ = msi_ffi::MsiViewClose(view);
                let _ = msi_ffi::MsiCloseHandle(view);
            }
            return Err("MsiCreateRecord(2) failed".into());
        }
        let wname = msi_ffi::to_wide("HyperSingIcon.ico");
        let wpath = msi_ffi::to_wide(&ico_path.to_string_lossy());
        let r1 = unsafe { msi_ffi::MsiRecordSetStringW(rec, 1, wname.as_ptr()) };
        let r2 = unsafe { msi_ffi::MsiRecordSetStreamW(rec, 2, wpath.as_ptr()) };
        let r3 = unsafe { msi_ffi::MsiViewExecute(view, rec) };
        unsafe {
            let _ = msi_ffi::MsiViewClose(view);
            let _ = msi_ffi::MsiCloseHandle(rec);
            let _ = msi_ffi::MsiCloseHandle(view);
        }
        if r1 != 0 || r2 != 0 || r3 != 0 {
            return Err(format!("Icon insert failed r1={} r2={} r3={}", r1, r2, r3));
        }
        Ok(())
    }

    pub fn sing_build_msi_installer(exe_src: &Path, out_msi: &Path) -> Result<String, String> {
        let stage = std::env::temp_dir().join(format!("hypersing_msi_stage_{}", std::process::id()));
        let _ = fs::remove_dir_all(&stage);
        fs::create_dir_all(&stage).map_err(|e| format!("stage_mkdir:{}", e))?;
        if let Some(par) = out_msi.parent() {
            fs::create_dir_all(par).map_err(|e| format!("out_mkdir:{}", e))?;
        }

        let exe_stage = stage.join("hypersing.exe");
        fs::copy(exe_src, &exe_stage).map_err(|e| format!("copy_exe:{}", e))?;
        let exe_sz = fs::metadata(&exe_stage).map(|m| m.len()).unwrap_or(0) as i32;

        let mid_stage = stage.join("demo_song.mid");
        fs::write(&mid_stage, sing_build_demo_midi()).map_err(|e| format!("write_mid:{}", e))?;
        let mid_sz = fs::metadata(&mid_stage).map(|m| m.len()).unwrap_or(0) as i32;

        let lyr_stage = stage.join("demo_lyrics.txt");
        fs::write(&lyr_stage, DEMO_HYPERSING_LYRICS).map_err(|e| format!("write_txt:{}", e))?;
        let lyr_sz = fs::metadata(&lyr_stage).map(|m| m.len()).unwrap_or(0) as i32;

        let ico_stage = stage.join("HyperSingIcon.ico");
        fs::write(&ico_stage, encode_ico_32x32(&generate_orb_rgba(TrayState::TurboIdle)))
            .map_err(|e| format!("write_ico:{}", e))?;

        let cab_path = stage.join("hypersing.cab");
        let ddf_path = stage.join("hypersing.ddf");
        let ddf = format!(
            ".OPTION EXPLICIT\r\n.Set CabinetNameTemplate=hypersing.cab\r\n.Set DiskDirectoryTemplate=.\r\n.Set CompressionType=LZX\r\n.Set CompressionMemory=21\r\n.Set Cabinet=ON\r\n.Set Compress=ON\r\n.Set MaxDiskSize=0\r\n\"{}\" File_SingExe\r\n\"{}\" File_DemoMid\r\n\"{}\" File_DemoTxt\r\n",
            exe_stage.display(),
            mid_stage.display(),
            lyr_stage.display()
        );
        fs::write(&ddf_path, ddf).map_err(|e| format!("write_ddf:{}", e))?;
        let mut cab_cmd = Command::new("makecab.exe");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cab_cmd.creation_flags(0x0800_0000);
        }
        let cab_out = cab_cmd
            .args(["/F", &ddf_path.to_string_lossy()])
            .current_dir(&stage)
            .output()
            .map_err(|e| format!("makecab_spawn:{}", e))?;
        if !cab_out.status.success() || !cab_path.is_file() {
            return Err(format!(
                "makecab_failed: {}",
                String::from_utf8_lossy(&cab_out.stdout)
            ));
        }

        let _ = fs::remove_file(out_msi);
        let wm = msi_ffi::to_wide(&out_msi.to_string_lossy());
        let mut db: msi_ffi::MsiHandle = 0;
        let rc = unsafe { msi_ffi::MsiOpenDatabaseW(wm.as_ptr(), msi_ffi::MSIDBOPEN_CREATE as *const u16, &mut db) };
        if rc != 0 || db == 0 {
            return Err(format!("MsiOpenDatabaseW failed rc={}", rc));
        }

        let upgrade_code = "{A8E24B12-6C74-4D3A-91E0-883F229A5C10}";
        let prod_code = deterministic_guid("HyperSingProd", "1.0.0");
        let pkg_code = deterministic_guid("HyperSingPkg", "1.0.0");

        let res = (|| -> Result<(), String> {
            sing_msi_tables(db)?;
            sing_msi_icon(db, &ico_stage)?;

            for (k, v) in [
                ("ProductName", "HyperSing Studio 1.0"),
                ("ProductVersion", "1.0.0"),
                ("Manufacturer", "stackC / EcstaticaHF"),
                ("UpgradeCode", upgrade_code),
                ("ProductCode", prod_code.as_str()),
                ("ProductLanguage", "1033"),
                ("ALLUSERS", "1"),
                ("MSIINSTALLPERUSER", "0"),
                ("SecureCustomProperties", "OLD_VERSION_FOUND"),
                ("ARPPRODUCTICON", "HyperSingIcon.ico"),
                ("ARPCOMMENTS", "Autotuning Singing Voice Synthesizer & TD-PSOLA Audio Autotuner for .mid, sound files & .txt lyrics"),
            ] {
                msi_exec_sql(db, &format!("INSERT INTO `Property` (`Property`, `Value`) VALUES ('{}', '{}')", sql_quote(k), sql_quote(v)))?;
            }

            for (dir, par, def) in [
                ("TARGETDIR", "NULL", "SourceDir"),
                ("ProgramFiles64Folder", "'TARGETDIR'", ".:PFiles64"),
                ("INSTALLDIR", "'ProgramFiles64Folder'", "HYPRSNG|HyperSing Studio"),
                ("ProgramMenuFolder", "'TARGETDIR'", ".:Programs"),
                ("AppMenuDir", "'ProgramMenuFolder'", "HYPRSNG|HyperSing Studio"),
                ("DesktopFolder", "'TARGETDIR'", ".:Desktop"),
            ] {
                msi_exec_sql(db, &format!("INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES ('{}', {}, '{}')", dir, par, def))?;
            }

            msi_exec_sql(db, "INSERT INTO `Feature` (`Feature`, `Feature_Parent`, `Title`, `Description`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES ('SingMain', NULL, 'HyperSing Studio', 'Autotuning MIDI & Sound Singing App', 2, 1, 'INSTALLDIR', 0)")?;

            for (cid, dir, attr, kp) in [
                ("CompSingExe", "INSTALLDIR", 256, "File_SingExe"),
                ("CompSingMid", "INSTALLDIR", 256, "File_DemoMid"),
                ("CompSingTxt", "INSTALLDIR", 256, "File_DemoTxt"),
                ("CompSingMenu", "AppMenuDir", 260, "RegSingMenu"),
                ("CompSingDesktop", "DesktopFolder", 260, "RegSingDesktop"),
            ] {
                let g = deterministic_guid(cid, upgrade_code);
                msi_exec_sql(db, &format!("INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `Condition`, `KeyPath`) VALUES ('{}', '{}', '{}', {}, NULL, '{}')", cid, g, dir, attr, kp))?;
                msi_exec_sql(db, &format!("INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES ('SingMain', '{}')", cid))?;
            }

            for (fk, comp, fnm, sz, seq) in [
                ("File_SingExe", "CompSingExe", "HYPSNG.EXE|hypersing.exe", exe_sz, 1),
                ("File_DemoMid", "CompSingMid", "DEMOSNG.MID|demo_song.mid", mid_sz, 2),
                ("File_DemoTxt", "CompSingTxt", "DEMOLYR.TXT|demo_lyrics.txt", lyr_sz, 3),
            ] {
                msi_exec_sql(db, &format!("INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Attributes`, `Sequence`) VALUES ('{}', '{}', '{}', {}, NULL, NULL, 16384, {})", fk, comp, fnm, sz, seq))?;
            }

            msi_exec_sql(db, "INSERT INTO `Media` (`DiskId`, `LastSequence`, `DiskPrompt`, `Cabinet`, `VolumeLabel`, `Source`) VALUES (1, 3, NULL, '#hypersing.cab', NULL, NULL)")?;
            msi_insert_stream(db, "hypersing.cab", &cab_path)?;

            for (rk, nm, val, comp) in [
                ("RegSingInstall", "InstallDir", "[INSTALLDIR]", "CompSingExe"),
                ("RegSingMenu", "MenuShortcut", "1", "CompSingMenu"),
                ("RegSingDesktop", "DesktopShortcut", "1", "CompSingDesktop"),
            ] {
                msi_exec_sql(db, &format!("INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES ('{}', 2, 'Software\\stackC\\HyperSingStudio', '{}', '{}', '{}')", rk, nm, val, comp))?;
            }

            msi_exec_sql(db, "INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ('ScStartMenu', 'AppMenuDir', 'HYPSNG|HyperSing Studio', 'CompSingMenu', '[INSTALLDIR]hypersing.exe', NULL, 'Launch HyperSing Studio Autotuning Singing App', 0, 'HyperSingIcon.ico', 0, 1, 'INSTALLDIR')")?;
            msi_exec_sql(db, "INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ('ScDesktop', 'DesktopFolder', 'HYPSNG|HyperSing Studio', 'CompSingDesktop', '[INSTALLDIR]hypersing.exe', NULL, 'Launch HyperSing Studio Autotuning Singing App', 0, 'HyperSingIcon.ico', 0, 1, 'INSTALLDIR')")?;
            msi_exec_sql(db, "INSERT INTO `RemoveFile` (`FileKey`, `Component_`, `FileName`, `DirProperty`, `InstallMode`) VALUES ('RemSingMenu', 'CompSingMenu', NULL, 'AppMenuDir', 2)")?;
            msi_exec_sql(db, "INSERT INTO `RemoveFile` (`FileKey`, `Component_`, `FileName`, `DirProperty`, `InstallMode`) VALUES ('RemSingDir', 'CompSingExe', NULL, 'INSTALLDIR', 2)")?;
            msi_exec_sql(db, &format!("INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES ('{}', '0.0.0', '0.9.9', NULL, 256, NULL, 'OLD_VERSION_FOUND')", upgrade_code))?;

            for (act, seq) in [
                ("FindRelatedProducts", 100), ("LaunchConditions", 400), ("ValidateProductID", 700),
                ("CostInitialize", 800), ("FileCost", 900), ("CostFinalize", 1000),
                ("InstallValidate", 1400), ("InstallInitialize", 1500), ("RemoveExistingProducts", 1525),
                ("ProcessComponents", 1600), ("UnpublishFeatures", 1800), ("RemoveRegistryValues", 2600),
                ("RemoveShortcuts", 3200), ("RemoveFiles", 3500), ("RemoveFolders", 3600),
                ("CreateFolders", 3700), ("InstallFiles", 4000), ("CreateShortcuts", 4500),
                ("WriteRegistryValues", 5000), ("RegisterUser", 6000), ("RegisterProduct", 6100),
                ("PublishFeatures", 6300), ("PublishProduct", 6400), ("InstallFinalize", 6600),
            ] {
                msi_exec_sql(db, &format!("INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', NULL, {})", act, seq))?;
            }
            for (act, seq) in [("FindRelatedProducts", 100), ("CostInitialize", 800), ("FileCost", 900), ("CostFinalize", 1000), ("ExecuteAction", 1300)] {
                msi_exec_sql(db, &format!("INSERT INTO `InstallUISequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', NULL, {})", act, seq))?;
            }
            for (act, seq) in [("CostInitialize", 800), ("FileCost", 900), ("CostFinalize", 1000), ("InstallValidate", 1400), ("InstallInitialize", 1500), ("InstallFiles", 4000), ("InstallFinalize", 6600)] {
                msi_exec_sql(db, &format!("INSERT INTO `AdminExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', NULL, {})", act, seq))?;
            }

            let mut si: msi_ffi::MsiHandle = 0;
            if unsafe { msi_ffi::MsiGetSummaryInformationW(db, std::ptr::null(), 14, &mut si) } == 0 && si != 0 {
                let props_si = [
                    (msi_ffi::PID_TITLE, "HyperSing Studio 1.0 Installer"),
                    (msi_ffi::PID_SUBJECT, "HyperSing Studio Autotuning Singing App"),
                    (msi_ffi::PID_AUTHOR, "stackC / EcstaticaHF"),
                    (msi_ffi::PID_KEYWORDS, "Installer,MSI,HyperSing,MIDI,Autotune,Klatt"),
                    (msi_ffi::PID_TEMPLATE, "x64;1033"),
                    (msi_ffi::PID_REVNUMBER, &pkg_code),
                    (msi_ffi::PID_APPNAME, "stackC hypersing --build-msi"),
                ];
                for (pid, val) in props_si {
                    let w = msi_ffi::to_wide(val);
                    unsafe { msi_ffi::MsiSummaryInfoSetPropertyW(si, pid, msi_ffi::VT_LPSTR, 0, std::ptr::null(), w.as_ptr()) };
                }
                unsafe {
                    msi_ffi::MsiSummaryInfoSetPropertyW(si, msi_ffi::PID_PAGECOUNT, msi_ffi::VT_I4, 500, std::ptr::null(), std::ptr::null());
                    msi_ffi::MsiSummaryInfoSetPropertyW(si, msi_ffi::PID_WORDCOUNT, msi_ffi::VT_I4, 2, std::ptr::null(), std::ptr::null());
                    msi_ffi::MsiSummaryInfoSetPropertyW(si, msi_ffi::PID_SECURITY, msi_ffi::VT_I4, 2, std::ptr::null(), std::ptr::null());
                    msi_ffi::MsiSummaryInfoPersist(si);
                    msi_ffi::MsiCloseHandle(si);
                }
            }
            if unsafe { msi_ffi::MsiDatabaseCommit(db) } != 0 {
                return Err("MsiDatabaseCommit failed".to_string());
            }
            Ok(())
        })();
        unsafe {
            let _ = msi_ffi::MsiCloseHandle(db);
        }
        let _ = fs::remove_dir_all(&stage);
        res?;
        Ok(format!("MSI_OK|path={}|exe_bytes={}", out_msi.display(), exe_sz))
    }
}

#[cfg(windows)]
mod hypersing_win {
    use super::*;
    use std::cell::RefCell;
    use stackc::ide_win32::{
        to_wide, BeginPaint, CreateWindowExW, DefWindowProcW, DispatchMessageW, EndPaint,
        GetClientRect, GetMessageW, GetModuleHandleW, GetOpenFileNameW, GetSaveFileNameW,
        InvalidateRect, LoadCursorW, PostQuitMessage, RegisterClassExW, ShowWindow,
        TranslateMessage, HWND, IDC_ARROW, LPARAM, LRESULT, MSG, OPENFILENAMEW, PAINTSTRUCT, RECT,
        WNDCLASSEXW, WPARAM,
    };
    use stackc::win_gdi_hud::{blit_rgba_gdi_scaled, compute_viewport_rect};

    #[link(name = "user32")]
    extern "system" {
        fn MoveWindow(hwnd: HWND, x: i32, y: i32, w: i32, h: i32, repaint: i32) -> i32;
        fn GetWindowTextLengthW(hwnd: HWND) -> i32;
        fn GetWindowTextW(hwnd: HWND, buf: *mut u16, max_cnt: i32) -> i32;
        fn SetWindowTextW(hwnd: HWND, txt: *const u16) -> i32;
        fn SendMessageW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn SetTimer(hwnd: HWND, id: usize, ms: u32, func: *const std::ffi::c_void) -> usize;
        fn KillTimer(hwnd: HWND, id: usize) -> i32;
        fn DestroyWindow(hwnd: HWND) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn GetStockObject(i: i32) -> *mut std::ffi::c_void;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn DragAcceptFiles(hwnd: HWND, f_accept: i32);
        fn DragQueryFileW(h_drop: *mut std::ffi::c_void, i_file: u32, lpsz_file: *mut u16, cch: u32) -> u32;
        fn DragFinish(h_drop: *mut std::ffi::c_void);
    }

    #[link(name = "winmm")]
    extern "system" {
        fn PlaySoundW(psz_sound: *const u16, hmod: *mut std::ffi::c_void, fdw_sound: u32) -> i32;
    }

    struct SingAppShell {
        gui: HyperSingGuiState,
        edit_hwnd: HWND,
        render_rx: Option<Receiver<Result<SingRenderResult, String>>>,
        play_rx: Option<Receiver<()>>,
        play_started_at: Option<Instant>,
    }

    thread_local! {
        static SING_SHELL: RefCell<Option<SingAppShell>> = const { RefCell::new(None) };
    }

    fn sing_file_dialog(hwnd: HWND, filter_pairs: &[(&str, &str)], save_mode: bool) -> Option<PathBuf> {
        let mut f_wide: Vec<u16> = Vec::new();
        for (lbl, pat) in filter_pairs {
            f_wide.extend(lbl.encode_utf16());
            f_wide.push(0);
            f_wide.extend(pat.encode_utf16());
            f_wide.push(0);
        }
        f_wide.push(0);
        let mut buf = vec![0u16; 520];
        let def_ext = to_wide(if save_mode { "wav" } else { "" });
        let mut ofn: OPENFILENAMEW = unsafe { std::mem::zeroed() };
        ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
        ofn.hwndOwner = hwnd;
        ofn.lpstrFilter = f_wide.as_ptr();
        ofn.lpstrFile = buf.as_mut_ptr();
        ofn.nMaxFile = buf.len() as u32;
        ofn.lpstrDefExt = def_ext.as_ptr();
        ofn.Flags = if save_mode { 0x0000_0002 | 0x0000_0800 } else { 0x0000_1000 | 0x0000_0800 };
        let ok = unsafe { if save_mode { GetSaveFileNameW(&mut ofn) } else { GetOpenFileNameW(&mut ofn) } };
        if ok != 0 {
            let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            Some(PathBuf::from(String::from_utf16_lossy(&buf[..n])))
        } else {
            None
        }
    }

    fn read_lyrics_edit(edit: HWND) -> String {
        if edit.is_null() {
            return String::new();
        }
        let len = unsafe { GetWindowTextLengthW(edit) }.clamp(0, 4096) as usize;
        if len == 0 {
            return String::new();
        }
        let mut buf = vec![0u16; len + 2];
        let got = unsafe { GetWindowTextW(edit, buf.as_mut_ptr(), (len + 1) as i32) }.max(0) as usize;
        String::from_utf16_lossy(&buf[..got]).trim().to_string()
    }

    fn write_lyrics_edit(edit: HWND, txt: &str) {
        if !edit.is_null() {
            let w = to_wide(&txt.replace('\n', "\r\n"));
            unsafe {
                let _ = SetWindowTextW(edit, w.as_ptr());
            }
        }
    }

    fn layout_lyrics_edit(hwnd: HWND, edit: HWND) {
        if edit.is_null() {
            return;
        }
        let mut r = RECT { left: 0, top: 0, right: SING_W as i32, bottom: SING_H as i32 };
        unsafe {
            let _ = GetClientRect(hwnd, &mut r);
        }
        let ww = (r.right - r.left).max(1);
        let wh = (r.bottom - r.top).max(1);
        let (dx, dy, dw, dh) = compute_viewport_rect(ww, wh, SING_W, SING_H, "aspect");
        let ex = dx + (22 * dw) / (SING_W as i32);
        let ey = dy + (596 * dh) / (SING_H as i32);
        let ew = ((758 * dw) / (SING_W as i32)).max(120);
        let eh = ((76 * dh) / (SING_H as i32)).max(36);
        unsafe {
            let _ = MoveWindow(edit, ex, ey, ew, eh, 1);
        }
    }

    fn begin_sing_play_wav(sh: &mut SingAppShell, wav_bytes: Vec<u8>) {
        stop_speaking();
        unsafe {
            let _ = PlaySoundW(std::ptr::null(), std::ptr::null_mut(), 0);
        }
        let (tx, rx) = mpsc::channel();
        sh.gui.playing = true;
        sh.gui.playhead_sec = 0.0;
        sh.play_rx = Some(rx);
        sh.play_started_at = Some(Instant::now());
        thread::spawn(move || {
            unsafe {
                let _ = PlaySoundW(wav_bytes.as_ptr() as *const u16, std::ptr::null_mut(), 0x0004 | 0x0002);
            }
            let _ = tx.send(());
        });
    }

    fn trigger_async_sing_render(sh: &mut SingAppShell) {
        if sh.gui.rendering_busy {
            return;
        }
        let edited = read_lyrics_edit(sh.edit_hwnd);
        if !edited.is_empty() {
            sh.gui.lyrics = edited;
        }
        let midi_c = sh.gui.midi.clone();
        let sound_c = sh.gui.sound_pcm.clone();
        let lyrics_c = sh.gui.lyrics.clone();
        let cfg_c = sh.gui.cfg.clone();
        let (tx, rx) = mpsc::channel();
        sh.gui.rendering_busy = true;
        sh.gui.status_line = format!("Rendering {} + Hi-Fi 48kHz vocal master...", cfg_c.voice_mode.sing_mode_label());
        sh.render_rx = Some(rx);
        thread::spawn(move || {
            let res = sing_render_project(midi_c.as_ref(), sound_c.as_ref(), &lyrics_c, &cfg_c);
            let _ = tx.send(res);
        });
    }

    fn load_path_into_shell(sh: &mut SingAppShell, p: &Path) {
        let ext = p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
        if ext == "mid" || ext == "midi" {
            match fs::read(p).ok().and_then(|b| sing_parse_smf_midi(&b, &p.file_name().and_then(|n| n.to_str()).unwrap_or("MIDI")).ok()) {
                Some(song) => {
                    sh.gui.status_line = format!("Loaded MIDI: {} ({} notes, lead track #{})", song.title, song.notes.len(), song.best_lead_track);
                    sh.gui.midi = Some(song);
                }
                None => sh.gui.status_line = format!("Could not parse MIDI file {}", p.display()),
            }
        } else if ext == "txt" {
            if let Ok(txt) = fs::read_to_string(p) {
                sh.gui.lyrics = txt.trim().to_string();
                write_lyrics_edit(sh.edit_hwnd, &sh.gui.lyrics);
                sh.gui.status_line = format!("Loaded lyrics from {}", p.display());
            }
        } else {
            match sing_decode_sound_file(p) {
                Ok((pcm, sr)) => {
                    let dur = (pcm.len() as f64) / (sr as f64);
                    sh.gui.sound_label = p.file_name().and_then(|n| n.to_str()).unwrap_or("Audio").to_string();
                    sh.gui.sound_pcm = Some((pcm, sr));
                    if sh.gui.midi.is_none() {
                        sh.gui.cfg.voice_mode = SingVoiceMode::AudioAutotune;
                    }
                    sh.gui.status_line = format!("Loaded sound: {} ({}Hz, {:.1}s) — click SING & PLAY!", sh.gui.sound_label, sr, dur);
                }
                Err(e) => sh.gui.status_line = format!("Sound load failed: {}", e),
            }
        }
    }

    fn dispatch_sing_action(hwnd: HWND, sh: &mut SingAppShell, act: HyperSingAction) {
        match act {
            HyperSingAction::NoOp => return,
            HyperSingAction::LoadMidi => {
                if let Some(p) = sing_file_dialog(hwnd, &[("MIDI Files (*.mid;*.midi)", "*.mid;*.midi")], false) {
                    load_path_into_shell(sh, &p);
                }
            }
            HyperSingAction::LoadSound => {
                if let Some(p) = sing_file_dialog(hwnd, &[("Audio Files (*.wav;*.mp3;*.m4a;*.ogg)", "*.wav;*.mp3;*.m4a;*.ogg")], false) {
                    load_path_into_shell(sh, &p);
                }
            }
            HyperSingAction::LoadLyricsTxt => {
                if let Some(p) = sing_file_dialog(hwnd, &[("Text Lyrics (*.txt)", "*.txt")], false) {
                    load_path_into_shell(sh, &p);
                }
            }
            HyperSingAction::LoadDemoSong => {
                sh.gui = HyperSingGuiState::new_with_demo();
                write_lyrics_edit(sh.edit_hwnd, &sh.gui.lyrics);
            }
            HyperSingAction::ExportWav => {
                if sh.gui.rendered.is_none() {
                    let edited = read_lyrics_edit(sh.edit_hwnd);
                    if !edited.is_empty() { sh.gui.lyrics = edited; }
                    if let Ok(r) = sing_render_project(sh.gui.midi.as_ref(), sh.gui.sound_pcm.as_ref(), &sh.gui.lyrics, &sh.gui.cfg) {
                        sh.gui.rendered = Some(r);
                    }
                }
                if let Some(ref r) = sh.gui.rendered {
                    if let Some(out) = sing_file_dialog(hwnd, &[("WAV Audio (*.wav)", "*.wav")], true) {
                        sh.gui.status_line = match fs::write(&out, &r.wav_bytes) {
                            Ok(()) => format!("Exported mastered {}Hz WAV to {}", r.sample_rate, out.display()),
                            Err(e) => format!("Export failed: {}", e),
                        };
                    }
                }
            }
            HyperSingAction::SingAndPlay => trigger_async_sing_render(sh),
            HyperSingAction::StopPlayback => {
                stop_speaking();
                unsafe { let _ = PlaySoundW(std::ptr::null(), std::ptr::null_mut(), 0); }
                sh.gui.playing = false;
                sh.play_rx = None;
                sh.play_started_at = None;
                sh.gui.status_line = "Playback stopped.".to_string();
            }
            HyperSingAction::ToggleLoop => { sh.gui.loop_play = !sh.gui.loop_play; }
            HyperSingAction::CycleVoiceMode => { sh.gui.cfg.voice_mode = sh.gui.cfg.voice_mode.sing_mode_cycle(); }
            HyperSingAction::CycleScale => { sh.gui.cfg.scale = sh.gui.cfg.scale.sing_scale_cycle(); }
            HyperSingAction::CycleRootKey => { sh.gui.cfg.root_pc = (sh.gui.cfg.root_pc + 1) % 12; }
            HyperSingAction::CycleRetuneSpeed => {
                sh.gui.cfg.retune_ms = match sh.gui.cfg.retune_ms as i32 {
                    0 => 12.0,
                    1..=15 => 35.0,
                    16..=45 => 75.0,
                    _ => 0.0,
                };
            }
            HyperSingAction::CycleHarmony => { sh.gui.cfg.harmony = sh.gui.cfg.harmony.sing_harmony_cycle(); }
            HyperSingAction::CycleFormant => {
                sh.gui.cfg.formant_shift = match (sh.gui.cfg.formant_shift * 100.0).round() as i32 {
                    85..=95 => 1.0,
                    96..=105 => 1.12,
                    106..=120 => 1.24,
                    _ => 0.88,
                };
            }
            HyperSingAction::CycleVibrato => {
                sh.gui.cfg.vibrato_depth = if sh.gui.cfg.vibrato_depth < 0.05 { 0.25 } else if sh.gui.cfg.vibrato_depth < 0.45 { 0.60 } else { 0.0 };
            }
            HyperSingAction::CycleBackingMix => {
                sh.gui.cfg.backing_mix = if sh.gui.cfg.backing_mix < 0.1 { 0.38 } else if sh.gui.cfg.backing_mix < 0.5 { 0.70 } else { 0.0 };
            }
            HyperSingAction::ToggleHiFi48k => { sh.gui.cfg.hifi_master_48k = !sh.gui.cfg.hifi_master_48k; }
            HyperSingAction::CycleLeadTrack => {
                if let Some(ref song) = sh.gui.midi {
                    let cur = sh.gui.cfg.lead_track_override.unwrap_or(song.best_lead_track);
                    sh.gui.cfg.lead_track_override = Some((cur + 1) % song.track_count.max(1));
                }
            }
        }
        sh.gui.draw_hypersing_dashboard();
        unsafe { let _ = InvalidateRect(hwnd, std::ptr::null(), 0); }
    }

    unsafe extern "system" fn sing_wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            0x0005 => {
                SING_SHELL.with(|cell| {
                    if let Some(ref sh) = *cell.borrow() {
                        layout_lyrics_edit(hwnd, sh.edit_hwnd);
                    }
                });
                0
            }
            0x0113 => {
                SING_SHELL.with(|cell| {
                    let mut dirty = false;
                    if let Some(ref mut sh) = *cell.borrow_mut() {
                        if let Some(ref rx) = sh.render_rx {
                            if let Ok(res) = rx.try_recv() {
                                sh.render_rx = None;
                                sh.gui.rendering_busy = false;
                                match res {
                                    Ok(r) => {
                                        let wav = r.wav_bytes.clone();
                                        sh.gui.status_line = format!("Playing: {}", r.summary);
                                        sh.gui.rendered = Some(r);
                                        begin_sing_play_wav(sh, wav);
                                    }
                                    Err(e) => sh.gui.status_line = format!("Render err: {}", e),
                                }
                                dirty = true;
                            }
                        }
                        if let Some(ref rx) = sh.play_rx {
                            if rx.try_recv().is_ok() {
                                sh.play_rx = None;
                                sh.play_started_at = None;
                                sh.gui.playing = false;
                                sh.gui.playhead_sec = 0.0;
                                dirty = true;
                                if sh.gui.loop_play {
                                    if let Some(ref r) = sh.gui.rendered {
                                        let wav = r.wav_bytes.clone();
                                        begin_sing_play_wav(sh, wav);
                                    }
                                }
                            } else if let Some(t0) = sh.play_started_at {
                                sh.gui.playhead_sec = t0.elapsed().as_secs_f64();
                                dirty = true;
                            }
                        }
                        if dirty {
                            sh.gui.draw_hypersing_dashboard();
                            let _ = InvalidateRect(hwnd, std::ptr::null(), 0);
                        }
                    }
                });
                0
            }
            0x0200 => {
                let cx = ((lp & 0xFFFF) as i16) as i32;
                let cy = (((lp >> 16) & 0xFFFF) as i16) as i32;
                let mut rect = RECT { left: 0, top: 0, right: 1, bottom: 1 };
                let _ = GetClientRect(hwnd, &mut rect);
                if let Some(pt) = sing_map_client(cx, cy, rect.right - rect.left, rect.bottom - rect.top) {
                    SING_SHELL.with(|cell| {
                        if let Some(ref mut sh) = *cell.borrow_mut() {
                            if sh.gui.hover_xy != Some(pt) {
                                sh.gui.hover_xy = Some(pt);
                                sh.gui.draw_hypersing_dashboard();
                                let _ = InvalidateRect(hwnd, std::ptr::null(), 0);
                            }
                        }
                    });
                }
                0
            }
            0x0201 => {
                let cx = ((lp & 0xFFFF) as i16) as i32;
                let cy = (((lp >> 16) & 0xFFFF) as i16) as i32;
                let mut rect = RECT { left: 0, top: 0, right: 1, bottom: 1 };
                let _ = GetClientRect(hwnd, &mut rect);
                if let Some((sx, sy)) = sing_map_client(cx, cy, rect.right - rect.left, rect.bottom - rect.top) {
                    let act = SING_SHELL.with(|cell| {
                        cell.borrow().as_ref().map(|sh| sh.gui.sing_hit_test(sx, sy))
                    });
                    if let Some(act) = act {
                        match act {
                            HyperSingAction::LoadMidi => {
                                if let Some(p) = sing_file_dialog(hwnd, &[("MIDI Files (*.mid;*.midi)", "*.mid;*.midi")], false) {
                                    SING_SHELL.with(|cell| {
                                        if let Some(ref mut sh) = *cell.borrow_mut() {
                                            load_path_into_shell(sh, &p);
                                            sh.gui.draw_hypersing_dashboard();
                                            let _ = InvalidateRect(hwnd, std::ptr::null(), 0);
                                        }
                                    });
                                }
                            }
                            HyperSingAction::LoadSound => {
                                if let Some(p) = sing_file_dialog(hwnd, &[("Audio Files (*.wav;*.mp3;*.m4a;*.ogg)", "*.wav;*.mp3;*.m4a;*.ogg")], false) {
                                    SING_SHELL.with(|cell| {
                                        if let Some(ref mut sh) = *cell.borrow_mut() {
                                            load_path_into_shell(sh, &p);
                                            sh.gui.draw_hypersing_dashboard();
                                            let _ = InvalidateRect(hwnd, std::ptr::null(), 0);
                                        }
                                    });
                                }
                            }
                            HyperSingAction::LoadLyricsTxt => {
                                if let Some(p) = sing_file_dialog(hwnd, &[("Text Lyrics (*.txt)", "*.txt")], false) {
                                    SING_SHELL.with(|cell| {
                                        if let Some(ref mut sh) = *cell.borrow_mut() {
                                            load_path_into_shell(sh, &p);
                                            sh.gui.draw_hypersing_dashboard();
                                            let _ = InvalidateRect(hwnd, std::ptr::null(), 0);
                                        }
                                    });
                                }
                            }
                            HyperSingAction::ExportWav => {
                                let wav_data = SING_SHELL.with(|cell| {
                                    let mut guard = cell.borrow_mut();
                                    let sh = guard.as_mut()?;
                                    if sh.gui.rendered.is_none() {
                                        let edited = read_lyrics_edit(sh.edit_hwnd);
                                        if !edited.is_empty() { sh.gui.lyrics = edited; }
                                        if let Ok(r) = sing_render_project(sh.gui.midi.as_ref(), sh.gui.sound_pcm.as_ref(), &sh.gui.lyrics, &sh.gui.cfg) {
                                            sh.gui.rendered = Some(r);
                                        }
                                    }
                                    sh.gui.rendered.as_ref().map(|r| (r.sample_rate, r.wav_bytes.clone()))
                                });
                                if let Some((sr, bytes)) = wav_data {
                                    if let Some(out) = sing_file_dialog(hwnd, &[("WAV Audio (*.wav)", "*.wav")], true) {
                                        let status = match fs::write(&out, &bytes) {
                                            Ok(()) => format!("Exported mastered {}Hz WAV to {}", sr, out.display()),
                                            Err(e) => format!("Export failed: {}", e),
                                        };
                                        SING_SHELL.with(|cell| {
                                            if let Some(ref mut sh) = *cell.borrow_mut() {
                                                sh.gui.status_line = status;
                                                sh.gui.draw_hypersing_dashboard();
                                                let _ = InvalidateRect(hwnd, std::ptr::null(), 0);
                                            }
                                        });
                                    }
                                }
                            }
                            _ => {
                                SING_SHELL.with(|cell| {
                                    if let Some(ref mut sh) = *cell.borrow_mut() {
                                        dispatch_sing_action(hwnd, sh, act);
                                    }
                                });
                            }
                        }
                    }
                }
                0
            }
            0x0233 => {
                let hdrop = wp as *mut std::ffi::c_void;
                let cnt = DragQueryFileW(hdrop, 0xFFFF_FFFF, std::ptr::null_mut(), 0);
                let mut dropped = Vec::new();
                for i in 0..cnt {
                    let need = DragQueryFileW(hdrop, i, std::ptr::null_mut(), 0);
                    let mut buf = vec![0u16; (need as usize) + 2];
                    let got = DragQueryFileW(hdrop, i, buf.as_mut_ptr(), buf.len() as u32) as usize;
                    if got > 0 {
                        dropped.push(PathBuf::from(String::from_utf16_lossy(&buf[..got])));
                    }
                }
                DragFinish(hdrop);
                SING_SHELL.with(|cell| {
                    if let Some(ref mut sh) = *cell.borrow_mut() {
                        for p in dropped {
                            load_path_into_shell(sh, &p);
                        }
                        sh.gui.draw_hypersing_dashboard();
                        let _ = InvalidateRect(hwnd, std::ptr::null(), 0);
                    }
                });
                0
            }
            0x000F => {
                let mut ps: PAINTSTRUCT = std::mem::zeroed();
                let _ = BeginPaint(hwnd, &mut ps);
                SING_SHELL.with(|cell| {
                    if let Some(ref sh) = *cell.borrow() {
                        blit_rgba_gdi_scaled(hwnd as isize, SING_W, SING_H, &sh.gui.rgba, "aspect");
                    }
                });
                let _ = EndPaint(hwnd, &ps);
                0
            }
            0x0010 => {
                stop_speaking();
                let _ = PlaySoundW(std::ptr::null(), std::ptr::null_mut(), 0);
                let _ = KillTimer(hwnd, 1);
                let _ = DestroyWindow(hwnd);
                0
            }
            0x0002 => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    pub fn sing_launch_gui() -> ExitCode {
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let cls = to_wide("HyperSingStudioWnd");
            let wnd = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0x0003,
                lpfnWndProc: sing_wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut(),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: std::ptr::null_mut(),
                lpszMenuName: std::ptr::null(),
                lpszClassName: cls.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            let _ = RegisterClassExW(&wnd);
            let title = to_wide("HyperSing Studio 1.0 — Autotuning MIDI & Sound Singing Voice");
            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                0x00CF_0000 | 0x0200_0000, // WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                1140,
                765,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            );
            if hwnd.is_null() {
                return ExitCode::FAILURE;
            }
            let edit_cls = to_wide("EDIT");
            let empty_w = to_wide("");
            let edit_hwnd = CreateWindowExW(
                0x0000_0200,
                edit_cls.as_ptr(),
                empty_w.as_ptr(),
                0x4000_0000 | 0x1000_0000 | 0x0080_0000 | 0x0004 | 0x0040 | 0x0020_0000, // WS_CHILD|WS_VISIBLE|WS_BORDER|ES_MULTILINE|ES_AUTOVSCROLL|WS_VSCROLL
                22,
                596,
                758,
                76,
                hwnd,
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            );
            if !edit_hwnd.is_null() {
                let font = GetStockObject(17); // DEFAULT_GUI_FONT
                if !font.is_null() {
                    let _ = SendMessageW(edit_hwnd, 0x0030, font as usize, 1);
                }
            }
            let gui = HyperSingGuiState::new_with_demo();
            write_lyrics_edit(edit_hwnd, &gui.lyrics);
            SING_SHELL.with(|cell| {
                *cell.borrow_mut() = Some(SingAppShell {
                    gui,
                    edit_hwnd,
                    render_rx: None,
                    play_rx: None,
                    play_started_at: None,
                });
            });
            DragAcceptFiles(hwnd, 1);
            layout_lyrics_edit(hwnd, edit_hwnd);
            let _ = ShowWindow(hwnd, 5);
            let _ = SetTimer(hwnd, 1, 33, std::ptr::null());
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                let _ = TranslateMessage(&msg);
                let _ = DispatchMessageW(&msg);
            }
        }
        ExitCode::SUCCESS
    }
    const CW_USEDEFAULT: i32 = i32::MIN;
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| {
        matches!(
            a.as_str(),
            "--help" | "-h" | "--render-demo" | "--sing" | "--render-preview" | "--build-msi"
        )
    }) {
        attach_parent_console_if_needed();
    }

    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "HyperSing Studio 1.0 (.mid / Sound / .txt Autotuning Singing Engine)\n\
             Usage:\n\
               hypersing.exe                       Launch GUI (drag-drop .mid/.wav/.txt)\n\
               hypersing.exe --render-demo <wav>   Synthesize demo C-Major mastered WAV\n\
               hypersing.exe --sing <mid_or_wav> --lyrics <txt_or_file> --out <wav> [--mode klatt|winvoice|autotune] [--retune 0] [--scale major|minor|pentatonic|chromatic|auto]\n\
               hypersing.exe --render-preview <bmp>\n\
               hypersing.exe --build-msi <out.msi>"
        );
        return ExitCode::SUCCESS;
    }

    if let Some(pos) = args.iter().position(|a| a == "--render-demo") {
        let out = args.get(pos + 1).map(String::as_str).unwrap_or("hypersing_demo.wav");
        let mid = sing_build_demo_midi();
        let Ok(song) = sing_parse_smf_midi(&mid, "Demo_C_Major.mid") else {
            return ExitCode::FAILURE;
        };
        let cfg = parse_sing_cli_flags(&args);
        match sing_render_project(Some(&song), None, DEMO_HYPERSING_LYRICS, &cfg) {
            Ok(res) => {
                if let Err(e) = fs::write(out, &res.wav_bytes) {
                    eprintln!("HYPERSING_ERR|{}", e);
                    return ExitCode::FAILURE;
                }
                println!("HYPERSING_DEMO_OK|path={}|bytes={}|{}", out, res.wav_bytes.len(), res.summary);
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("HYPERSING_ERR|{}", e);
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(pos) = args.iter().position(|a| a == "--render-preview") {
        let out = args.get(pos + 1).map(String::as_str).unwrap_or("hypersing_studio_preview.bmp");
        let st = HyperSingGuiState::new_with_demo();
        match write_bmp_rgba(out, SING_W, SING_H, &st.rgba, true) {
            Ok(()) => {
                println!("HYPERSING_PREVIEW_OK|path={}|w={}|h={}", out, SING_W, SING_H);
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("HYPERSING_ERR|{}", e);
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(pos) = args.iter().position(|a| a == "--sing") {
        let Some(src) = args.get(pos + 1).map(PathBuf::from) else {
            eprintln!("HYPERSING_ERR|missing_input_file");
            return ExitCode::FAILURE;
        };
        let out = args
            .iter()
            .position(|a| a == "--out")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
            .unwrap_or("hypersing_out.wav");
        let lyr_arg = args
            .iter()
            .position(|a| a == "--lyrics")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
            .unwrap_or(DEMO_HYPERSING_LYRICS);
        let lyr_path = Path::new(lyr_arg);
        let lyrics = if lyr_path.is_file() {
            fs::read_to_string(lyr_path).unwrap_or_else(|_| lyr_arg.to_string())
        } else {
            lyr_arg.to_string()
        };
        let ext = src.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
        let (midi_opt, sound_opt) = if ext == "mid" || ext == "midi" {
            let Ok(b) = fs::read(&src) else {
                eprintln!("HYPERSING_ERR|cannot_read_midi");
                return ExitCode::FAILURE;
            };
            (sing_parse_smf_midi(&b, &src.to_string_lossy()).ok(), None)
        } else {
            (None, sing_decode_sound_file(&src).ok())
        };
        let cfg = parse_sing_cli_flags(&args);
        match sing_render_project(midi_opt.as_ref(), sound_opt.as_ref(), &lyrics, &cfg) {
            Ok(res) => {
                if let Err(e) = fs::write(out, &res.wav_bytes) {
                    eprintln!("HYPERSING_ERR|{}", e);
                    return ExitCode::FAILURE;
                }
                println!("HYPERSING_OK|out={}|{}", out, res.summary);
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("HYPERSING_ERR|{}", e);
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(pos) = args.iter().position(|a| a == "--build-msi") {
        #[cfg(windows)]
        {
            let out_msi = args
                .get(pos + 1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("HyperSing_Studio_Setup_x64.msi"));
            let exe = env::current_exe().unwrap_or_else(|_| PathBuf::from("hypersing.exe"));
            match hypersing_msi::sing_build_msi_installer(&exe, &out_msi) {
                Ok(msg) => {
                    println!("{}", msg);
                    return ExitCode::SUCCESS;
                }
                Err(e) => {
                    eprintln!("HYPERSING_MSI_ERR|{}", e);
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    #[cfg(windows)]
    {
        hypersing_win::sing_launch_gui()
    }
    #[cfg(not(windows))]
    {
        ExitCode::SUCCESS
    }
}
