//! Pure-Rust Native Windows Installer (.msi) Packager for `sc_top_runs_deep_calc`.
//! Links Windows SDK `msi.lib` (`msi.dll` at runtime) + invokes `makecab.exe` with zero
//! external crates or WiX dependencies. Produces `installer/sc_top_runs_deep_calc.msi`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use stackc_ai::deep_calc::{default_config_for_dir, format_config_text, now_epoch_secs};
use stackc_bot::deep_calc_tray::{encode_ico_32x32, generate_orb_rgba, TrayState};
#[cfg(windows)]
use stackc::msi_common::{deterministic_guid, msi_exec_sql, msi_ffi, msi_insert_stream, sql_quote};
use stackc::sae;

#[cfg(windows)]
struct MsiGuids {
    upgrade_code: &'static str,
    product_code: String,
    package_code: String,
}

#[cfg(windows)]
fn msi_create_schema_tables(db: msi_ffi::MsiHandle) -> Result<(), String> {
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
        "CREATE TABLE `CustomAction` (`Action` CHAR(72) NOT NULL, `Type` SHORT NOT NULL, `Source` CHAR(72), `Target` CHAR(255) PRIMARY KEY `Action`)",
        "CREATE TABLE `InstallExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
        "CREATE TABLE `InstallUISequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
        "CREATE TABLE `AdminExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
    ];
    for d in ddls {
        msi_exec_sql(db, d)?;
    }
    Ok(())
}

#[cfg(windows)]
fn msi_insert_app_icon(db: msi_ffi::MsiHandle, ico_stage: &Path) -> Result<(), String> {
    let wq = msi_ffi::to_wide("INSERT INTO `Icon` (`Name`, `Data`) VALUES (?, ?)");
    let mut view: msi_ffi::MsiHandle = 0;
    let rc = unsafe { msi_ffi::MsiDatabaseOpenViewW(db, wq.as_ptr(), &mut view) };
    if rc != 0 {
        return Err(format!("open Icon view failed rc={}", rc));
    }
    let rec = unsafe { msi_ffi::MsiCreateRecord(2) };
    if rec == 0 {
        unsafe { let _ = msi_ffi::MsiCloseHandle(view); }
        return Err("MsiCreateRecord failed for Icon".into());
    }
    let wname = msi_ffi::to_wide("AppIcon.ico");
    let wpath = msi_ffi::to_wide(&ico_stage.to_string_lossy());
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

#[cfg(windows)]
fn msi_populate_package_rows(
    db: msi_ffi::MsiHandle,
    ws: &Path,
    exe_size: i32,
    cfg_size: i32,
    readme_size: i32,
    cmd_size: i32,
    guids: &MsiGuids,
) -> Result<(), String> {
    let props = [
        ("ProductName", "SC Bot (sc_top_runs Deep Calc & SAE Updater)"),
        ("ProductVersion", "1.5.0"),
        ("Manufacturer", "stackC / EcstaticaHF"),
        ("UpgradeCode", guids.upgrade_code),
        ("ProductCode", guids.product_code.as_str()),
        ("ProductLanguage", "1033"),
        ("MSIINSTALLPERUSER", "1"),
        ("ARPNOMODIFY", "1"),
        ("ARPPRODUCTICON", "AppIcon.ico"),
        ("ARPCOMMENTS", "Consolidated SC Bot tray companion: Stats, SAE Installs & Updates, and Internet-Assisted AI Chat"),
        ("SecureCustomProperties", "OLD_VERSION_FOUND"),
    ];
    for (k, v) in props {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `Property` (`Property`, `Value`) VALUES ('{}', '{}')",
                sql_quote(k),
                sql_quote(v)
            ),
        )?;
    }

    let dirs = [
        ("TARGETDIR", "NULL", "SourceDir"),
        ("LocalAppDataFolder", "'TARGETDIR'", "."),
        ("ProgramsDir", "'LocalAppDataFolder'", "Programs"),
        ("INSTALLDIR", "'ProgramsDir'", "sc_to~1|sc_top_runs_deep_calc"),
        ("ProgramMenuFolder", "'TARGETDIR'", "."),
        ("AppMenuDir", "'ProgramMenuFolder'", "SCBot|SC Bot"),
    ];
    for (dir, par, def) in dirs {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES ('{}', {}, '{}')",
                dir, par, def
            ),
        )?;
    }

    msi_exec_sql(
        db,
        "INSERT INTO `Feature` (`Feature`, `Feature_Parent`, `Title`, `Description`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES ('MainFeature', NULL, 'SC Bot', 'Consolidated Stats, SAE Installs & Updates, and Internet-Assisted Chat companion', 2, 1, 'INSTALLDIR', 0)",
    )?;

    let c_exe_id = deterministic_guid("CompExe", guids.upgrade_code);
    let c_cfg_id = deterministic_guid("CompConfig", guids.upgrade_code);
    let c_auto_id = deterministic_guid("CompAutoStart", guids.upgrade_code);
    let c_sc_id = deterministic_guid("CompShortcut", guids.upgrade_code);
    let comps = [
        ("CompExe", c_exe_id.as_str(), "INSTALLDIR", 260, "RegCompExe"),
        ("CompConfig", c_cfg_id.as_str(), "INSTALLDIR", 260, "RegCompConfig"),
        ("CompAutoStart", c_auto_id.as_str(), "INSTALLDIR", 260, "RegAutoRun"),
        ("CompShortcut", c_sc_id.as_str(), "AppMenuDir", 260, "RegCompShortcut"),
    ];
    for (cid, guid, dir, attr, kp) in comps {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `Condition`, `KeyPath`) VALUES ('{}', '{}', '{}', {}, NULL, '{}')",
                cid, guid, dir, attr, kp
            ),
        )?;
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES ('MainFeature', '{}')",
                cid
            ),
        )?;
    }

    let files = [
        ("File_Exe", "CompExe", "sc_to~1.exe|sc_top_runs_deep_calc.exe", exe_size, "NULL", "NULL", 16384, 1),
        ("File_Cfg", "CompConfig", "deep_~1.txt|deep_calc_config.txt", cfg_size, "NULL", "NULL", 16384, 2),
        ("File_Readme", "CompConfig", "READM~1.TXT|README_DEEP_CALC.txt", readme_size, "NULL", "NULL", 16384, 3),
        ("File_StatusCmd", "CompConfig", "statu~1.cmd|deep_calc_status.cmd", cmd_size, "NULL", "NULL", 16384, 4),
    ];
    for (fk, comp, fname, sz, ver, lang, attr, seq) in files {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Attributes`, `Sequence`) VALUES ('{}', '{}', '{}', {}, {}, {}, {}, {})",
                fk, comp, fname, sz, ver, lang, attr, seq
            ),
        )?;
    }

    msi_exec_sql(
        db,
        "INSERT INTO `Media` (`DiskId`, `LastSequence`, `DiskPrompt`, `Cabinet`, `VolumeLabel`, `Source`) VALUES (1, 4, NULL, '#deepcalc.cab', NULL, NULL)",
    )?;

    let regs = [
        ("RegCompExe", 1, "Software\\stackC\\sc_top_runs_deep_calc", "InstallDir", "[INSTALLDIR]", "CompExe"),
        ("RegCompConfig", 1, "Software\\stackC\\sc_top_runs_deep_calc", "Workspace", &ws.to_string_lossy(), "CompConfig"),
        ("RegAutoRun", 1, "Software\\Microsoft\\Windows\\CurrentVersion\\Run", "sc_top_runs_deep_calc", "\"[INSTALLDIR]sc_top_runs_deep_calc.exe\" --daemon", "CompAutoStart"),
        ("RegCompShortcut", 1, "Software\\stackC\\sc_top_runs_deep_calc", "MenuInstalled", "1", "CompShortcut"),
    ];
    for (rk, root, key, name, val, comp) in regs {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES ('{}', {}, '{}', '{}', '{}', '{}')",
                rk,
                root,
                sql_quote(key),
                sql_quote(name),
                sql_quote(val),
                comp
            ),
        )?;
    }

    msi_exec_sql(
        db,
        "INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ('ShortcutStatus', 'AppMenuDir', 'statu~1|SC Bot Status', 'CompShortcut', '[INSTALLDIR]deep_calc_status.cmd', NULL, 'Inspect SC Bot status, SAE updater status, and KB results', 0, 'AppIcon.ico', 0, 1, 'INSTALLDIR')",
    )?;
    msi_exec_sql(
        db,
        "INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ('ShortcutTray', 'AppMenuDir', 'scbot~1|SC Bot (Tray)', 'CompShortcut', '[INSTALLDIR]sc_top_runs_deep_calc.exe', '--daemon', 'Launch SC Bot (Stats, SAE Installs & Updates, AI Chat) tray companion', 0, 'AppIcon.ico', 0, 1, 'INSTALLDIR')",
    )?;

    let rem_files = [
        ("RemPrevExe", "CompExe", "'*.prev.exe'", "INSTALLDIR"),
        ("RemNewExe", "CompExe", "'*.new.exe'", "INSTALLDIR"),
        ("RemLog", "CompExe", "'deep_calc.log'", "INSTALLDIR"),
        ("RemStop", "CompExe", "'deep_calc.stop'", "INSTALLDIR"),
        ("RemTrayState", "CompExe", "'deep_calc_tray.state'", "INSTALLDIR"),
        ("RemMenuDir", "CompShortcut", "NULL", "AppMenuDir"),
        ("RemInstallDir", "CompExe", "NULL", "INSTALLDIR"),
    ];
    for (fk, comp, pat, dirp) in rem_files {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `RemoveFile` (`FileKey`, `Component_`, `FileName`, `DirProperty`, `InstallMode`) VALUES ('{}', '{}', {}, '{}', 2)",
                fk, comp, pat, dirp
            ),
        )?;
    }
    Ok(())
}

#[cfg(windows)]
fn msi_populate_sequences(db: msi_ffi::MsiHandle, upgrade_code: &str) -> Result<(), String> {
    msi_exec_sql(
        db,
        &format!(
            "INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES ('{}', '0.0.0', '1.5.0', NULL, 768, NULL, 'OLD_VERSION_FOUND')",
            upgrade_code
        ),
    )?;
    msi_exec_sql(
        db,
        "INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES ('StopDeepCalcDaemon', 82, 'File_Exe', '--stop-daemon')",
    )?;
    msi_exec_sql(
        db,
        "INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES ('LaunchDeepCalcDaemon', 210, 'File_Exe', '--daemon')",
    )?;

    let exec_seq = [
        ("FindRelatedProducts", "NULL", 100),
        ("LaunchConditions", "NULL", 400),
        ("ValidateProductID", "NULL", 700),
        ("CostInitialize", "NULL", 800),
        ("FileCost", "NULL", 900),
        ("CostFinalize", "NULL", 1000),
        ("StopDeepCalcDaemon", "'Installed'", 1350),
        ("InstallValidate", "NULL", 1400),
        ("InstallInitialize", "NULL", 1500),
        ("RemoveExistingProducts", "NULL", 1525),
        ("ProcessComponents", "NULL", 1600),
        ("UnpublishFeatures", "NULL", 1800),
        ("RemoveRegistryValues", "NULL", 2600),
        ("RemoveShortcuts", "NULL", 3200),
        ("RemoveFiles", "NULL", 3500),
        ("RemoveFolders", "NULL", 3600),
        ("CreateFolders", "NULL", 3700),
        ("InstallFiles", "NULL", 4000),
        ("CreateShortcuts", "NULL", 4500),
        ("WriteRegistryValues", "NULL", 5000),
        ("RegisterUser", "NULL", 6000),
        ("RegisterProduct", "NULL", 6100),
        ("PublishFeatures", "NULL", 6300),
        ("PublishProduct", "NULL", 6400),
        ("InstallFinalize", "NULL", 6600),
        ("LaunchDeepCalcDaemon", "'NOT REMOVE~=\"ALL\"'", 6650),
    ];
    for (act, cond, seq) in exec_seq {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', {}, {})",
                act, cond, seq
            ),
        )?;
    }

    for (act, seq) in [
        ("FindRelatedProducts", 100),
        ("CostInitialize", 800),
        ("FileCost", 900),
        ("CostFinalize", 1000),
        ("ExecuteAction", 1300),
    ] {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `InstallUISequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', NULL, {})",
                act, seq
            ),
        )?;
    }

    for (act, seq) in [
        ("CostInitialize", 800),
        ("FileCost", 900),
        ("CostFinalize", 1000),
        ("InstallValidate", 1400),
        ("InstallInitialize", 1500),
        ("InstallFiles", 4000),
        ("InstallFinalize", 6600),
    ] {
        msi_exec_sql(
            db,
            &format!(
                "INSERT INTO `AdminExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', NULL, {})",
                act, seq
            ),
        )?;
    }
    Ok(())
}

#[cfg(windows)]
fn msi_write_summary_info(db: msi_ffi::MsiHandle, package_code: &str) -> Result<(), String> {
    let mut si: msi_ffi::MsiHandle = 0;
    let rc_si = unsafe { msi_ffi::MsiGetSummaryInformationW(db, std::ptr::null(), 14, &mut si) };
    if rc_si != 0 || si == 0 {
        return Err(format!("MsiGetSummaryInformationW failed rc={}", rc_si));
    }
    let set_str = |pid: u32, s: &str| -> Result<(), String> {
        let w = msi_ffi::to_wide(s);
        let r = unsafe {
            msi_ffi::MsiSummaryInfoSetPropertyW(si, pid, msi_ffi::VT_LPSTR, 0, std::ptr::null(), w.as_ptr())
        };
        if r != 0 {
            Err(format!("SummaryInfo str pid={} rc={}", pid, r))
        } else {
            Ok(())
        }
    };
    let set_i4 = |pid: u32, v: i32| -> Result<(), String> {
        let r = unsafe {
            msi_ffi::MsiSummaryInfoSetPropertyW(si, pid, msi_ffi::VT_I4, v, std::ptr::null(), std::ptr::null())
        };
        if r != 0 {
            Err(format!("SummaryInfo int pid={} rc={}", pid, r))
        } else {
            Ok(())
        }
    };
    let si_res = (|| {
        set_str(msi_ffi::PID_TITLE, "sc_top_runs_deep_calc Installer")?;
        set_str(msi_ffi::PID_SUBJECT, "sc_top_runs Offline Background Deep Calc Engine")?;
        set_str(msi_ffi::PID_AUTHOR, "stackC / EcstaticaHF")?;
        set_str(msi_ffi::PID_KEYWORDS, "Installer,MSI,sc_top_runs,deep_calc")?;
        set_str(msi_ffi::PID_COMMENTS, "Per-user offline high-medium background calculation companion linked to sc_top_runs")?;
        set_str(msi_ffi::PID_TEMPLATE, "x64;1033")?;
        set_str(msi_ffi::PID_REVNUMBER, package_code)?;
        set_i4(msi_ffi::PID_PAGECOUNT, 500)?;
        set_i4(msi_ffi::PID_WORDCOUNT, 10)?;
        set_str(msi_ffi::PID_APPNAME, "stackC build_deep_calc_msi")?;
        set_i4(msi_ffi::PID_SECURITY, 2)?;
        let rp = unsafe { msi_ffi::MsiSummaryInfoPersist(si) };
        if rp != 0 {
            return Err(format!("MsiSummaryInfoPersist rc={}", rp));
        }
        Ok(())
    })();
    unsafe {
        let _ = msi_ffi::MsiCloseHandle(si);
    }
    si_res
}

#[cfg(windows)]
fn build_msi_package(ws: &Path, exe_src: &Path, out_msi: &Path) -> Result<String, String> {
    let stage = ws.join("target").join("msi_stage");
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage).map_err(|e| format!("stage_mkdir_err:{}", e))?;
    if let Some(par) = out_msi.parent() {
        fs::create_dir_all(par).map_err(|e| format!("out_mkdir_err:{}", e))?;
    }

    let exe_stage = stage.join("sc_top_runs_deep_calc.exe");
    fs::copy(exe_src, &exe_stage).map_err(|e| format!("copy_exe_err:{}", e))?;
    let exe_size = fs::metadata(&exe_stage).map(|m| m.len()).unwrap_or(0) as i32;
    let exe_sha = sae::sc_sha256_file(&exe_stage.to_string_lossy());

    let default_install_dir = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:\\Users\\Public"))
        .join("Programs")
        .join("sc_top_runs_deep_calc");
    let cfg = default_config_for_dir(&default_install_dir, ws);
    let cfg_stage = stage.join("deep_calc_config.txt");
    fs::write(&cfg_stage, format_config_text(&cfg)).map_err(|e| format!("write_cfg_err:{}", e))?;
    let cfg_size = fs::metadata(&cfg_stage).map(|m| m.len()).unwrap_or(0) as i32;

    let readme_txt = format!(
        "sc_top_runs_deep_calc v1.5.0 — Hardware-Aware Deep-Calc Companion & AlphaEvolve\r\n\
==============================================================================\r\n\
\r\n\
1. Linked Workspace: {}\r\n\
2. Auto-Update Source (Offline): {}\r\n\
3. Shared Knowledge Base: {}\r\n\
4. Power & Idle Policy: high_medium_idle_turbo (~70% AC active, ~90% AC+Idle Turbo, ~35% battery)\r\n\
5. Power-Loss Resilience: phase-level atomic checkpoint + .bak recovery on restart.\r\n\
6. Daily SOTA Research & Weekly Codebase Guide: free arXiv/OpenAlex daily log + weekly guide.\r\n\
7. Foreground Yield: pauses immediately whenever sc_top_runs is executing.\r\n\
\r\n\
Commands:\r\n\
  sc_top_runs_deep_calc.exe --dashboard\r\n\
  sc_top_runs_deep_calc.exe --status\r\n\
  sc_top_runs_deep_calc.exe --sota-research\r\n\
  sc_top_runs_deep_calc.exe --codebase-guide\r\n\
  sc_top_runs_deep_calc.exe --stop-daemon\r\n",
        cfg.workspace.display(),
        cfg.update_source.display(),
        cfg.kb_path.display()
    );
    let readme_stage = stage.join("README_DEEP_CALC.txt");
    fs::write(&readme_stage, readme_txt).map_err(|e| format!("write_readme_err:{}", e))?;
    let readme_size = fs::metadata(&readme_stage).map(|m| m.len()).unwrap_or(0) as i32;

    let cmd_txt = "@echo off\r\n\"%~dp0sc_top_runs_deep_calc.exe\" --status | more\r\npause\r\n";
    let cmd_stage = stage.join("deep_calc_status.cmd");
    fs::write(&cmd_stage, cmd_txt).map_err(|e| format!("write_cmd_err:{}", e))?;
    let cmd_size = fs::metadata(&cmd_stage).map(|m| m.len()).unwrap_or(0) as i32;

    let ico_bytes = encode_ico_32x32(&generate_orb_rgba(TrayState::Active));
    let ico_stage = stage.join("AppIcon.ico");
    fs::write(&ico_stage, ico_bytes).map_err(|e| format!("write_ico_err:{}", e))?;

    // Build embedded LZX cabinet via makecab.exe with CAB keys matching File table primary keys
    let cab_path = stage.join("deepcalc.cab");
    let ddf_path = stage.join("deepcalc.ddf");
    let ddf_content = format!(
        ".OPTION EXPLICIT\r\n\
.Set CabinetNameTemplate=deepcalc.cab\r\n\
.Set DiskDirectoryTemplate=.\r\n\
.Set CompressionType=LZX\r\n\
.Set CompressionMemory=21\r\n\
.Set Cabinet=ON\r\n\
.Set Compress=ON\r\n\
.Set MaxDiskSize=0\r\n\
\"sc_top_runs_deep_calc.exe\" File_Exe\r\n\
\"deep_calc_config.txt\" File_Cfg\r\n\
\"README_DEEP_CALC_INSTALLER.txt\" File_Readme\r\n\
\"deep_calc_status.cmd\" File_StatusCmd\r\n"
    );
    fs::write(&ddf_path, ddf_content).map_err(|e| format!("write_ddf_err:{}", e))?;

    let mc_out = Command::new("makecab.exe")
        .current_dir(&stage)
        .args(["/F", "deepcalc.ddf"])
        .output()
        .map_err(|e| format!("makecab_spawn_err:{}", e))?;
    if !mc_out.status.success() || !cab_path.is_file() {
        return Err(format!(
            "makecab_failed: status={} stdout={} stderr={}",
            mc_out.status,
            String::from_utf8_lossy(&mc_out.stdout),
            String::from_utf8_lossy(&mc_out.stderr)
        ));
    }
    let cab_size = fs::metadata(&cab_path).map(|m| m.len()).unwrap_or(0);

    if out_msi.exists() {
        let _ = fs::remove_file(out_msi);
    }

    let w_msi = msi_ffi::to_wide(&out_msi.to_string_lossy());
    let mut db: msi_ffi::MsiHandle = 0;
    let rc_open = unsafe {
        msi_ffi::MsiOpenDatabaseW(
            w_msi.as_ptr(),
            msi_ffi::MSIDBOPEN_CREATE as *const u16,
            &mut db,
        )
    };
    if rc_open != 0 || db == 0 {
        return Err(format!("MsiOpenDatabaseW failed rc={}", rc_open));
    }

    let upgrade_code = "{8B4F2C10-9E73-4A5D-B214-7D6E1C0A39F1}";
    let guids = MsiGuids {
        upgrade_code,
        product_code: deterministic_guid("PRODUCT_1_4_0", &exe_sha),
        package_code: deterministic_guid(&format!("PKG_{}", now_epoch_secs()), &exe_sha),
    };

    let populate = || -> Result<(), String> {
        msi_create_schema_tables(db)?;
        msi_populate_package_rows(db, ws, exe_size, cfg_size, readme_size, cmd_size, &guids)?;
        msi_insert_app_icon(db, &ico_stage)?;
        msi_populate_sequences(db, upgrade_code)?;
        msi_insert_stream(db, "deepcalc.cab", &cab_path)?;
        msi_write_summary_info(db, &guids.package_code)?;
        let rc_com = unsafe { msi_ffi::MsiDatabaseCommit(db) };
        if rc_com != 0 {
            return Err(format!("MsiDatabaseCommit failed rc={}", rc_com));
        }
        Ok(())
    };

    let res = populate();
    unsafe {
        let _ = msi_ffi::MsiCloseHandle(db);
    }
    let _ = fs::remove_dir_all(&stage);
    res?;

    let msi_bytes = fs::metadata(out_msi).map(|m| m.len()).unwrap_or(0);
    let msi_sha = sae::sc_sha256_file(&out_msi.to_string_lossy());
    Ok(format!(
        "BUILD_MSI_OK|path={}|bytes={}|cab_bytes={}|exe_bytes={}|exe_sha256={}|msi_sha256={}",
        out_msi.display(),
        msi_bytes,
        cab_size,
        exe_size,
        exe_sha,
        msi_sha
    ))
}

#[cfg(not(windows))]
fn build_msi_package(_ws: &Path, _exe_src: &Path, _out_msi: &Path) -> Result<String, String> {
    Err("Windows-only MSI builder".into())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut exe_src = ws.join("target").join("release").join("sc_top_runs_deep_calc.exe");
    let mut out_msi = ws.join("installer").join("sc_top_runs_deep_calc.msi");

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--exe" if i + 1 < args.len() => {
                i += 1;
                exe_src = PathBuf::from(&args[i]);
            }
            "-o" | "--out" if i + 1 < args.len() => {
                i += 1;
                out_msi = PathBuf::from(&args[i]);
            }
            _ => {}
        }
        i += 1;
    }

    if !exe_src.is_file() {
        eprintln!("BUILD_MSI_ERR|missing_exe:{}", exe_src.display());
        return ExitCode::from(1);
    }
    match build_msi_package(&ws, &exe_src, &out_msi) {
        Ok(line) => {
            println!("{}", line);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("BUILD_MSI_ERR|{}", e);
            ExitCode::from(1)
        }
    }
}
