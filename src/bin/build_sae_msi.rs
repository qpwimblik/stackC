//! Pure-Rust Native Windows Installer (.msi) Packager for the Consolidated
//! SAE Library Front-End, Offline Runner & Auto-Updater.
//! Links Windows SDK `msi.lib` (`msi.dll` at runtime) + invokes `makecab.exe` with zero
//! external crates or WiX dependencies. Produces `installer/sae_sai_installer.msi`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use stackc::win_tray_common::encode_ico_32x32;
#[cfg(windows)]
use stackc::msi_common::{deterministic_guid, msi_exec_sql, msi_ffi, msi_insert_stream, sql_quote};
use stackc::sae;
use stackc::sae_updater::{
    default_config_for_dir, format_config_text, now_epoch_secs, resolve_default_workspace,
    resolve_newest_valid_pe, runner_candidates,
};
use stackc::sae_updater_tray::{generate_sae_icon_rgba, SaeTrayState};

#[cfg(windows)]
fn msi_create_tables_and_props(
    db: msi_ffi::MsiHandle,
    version: &str,
    upgrade_code: &str,
    product_code: &str,
) -> Result<(), String> {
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
        "CREATE TABLE `LaunchCondition` (`Condition` CHAR(255) NOT NULL, `Description` CHAR(255) NOT NULL LOCALIZABLE PRIMARY KEY `Condition`)",
        "CREATE TABLE `Upgrade` (`UpgradeCode` CHAR(38) NOT NULL, `VersionMin` CHAR(20), `VersionMax` CHAR(20), `Language` CHAR(255), `Attributes` LONG NOT NULL, `Remove` CHAR(255), `ActionProperty` CHAR(72) NOT NULL PRIMARY KEY `UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`)",
        "CREATE TABLE `CustomAction` (`Action` CHAR(72) NOT NULL, `Type` SHORT NOT NULL, `Source` CHAR(72), `Target` CHAR(255) PRIMARY KEY `Action`)",
        "CREATE TABLE `InstallExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
        "CREATE TABLE `InstallUISequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
        "CREATE TABLE `AdminExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)",
    ];
    for d in ddls {
        msi_exec_sql(db, d)?;
    }
    let props = [
        ("ProductName", "stackC SAE Library & Auto-Updater"),
        ("ProductVersion", version),
        ("Manufacturer", "stackC / EcstaticaHF"),
        ("UpgradeCode", upgrade_code),
        ("ProductCode", product_code),
        ("ProductLanguage", "1033"),
        ("MSIINSTALLPERUSER", "1"),
        ("ARPNOMODIFY", "1"),
        ("ARPNOREPAIR", "1"),
        ("ARPPRODUCTICON", "AppIcon.ico"),
        ("ARPCOMMENTS", "Consolidated SAE Library UI, offline SAE/SAI runner, file associations, and automatic updater"),
        ("SecureCustomProperties", "OLD_VERSION_FOUND;NEWER_VERSION_FOUND"),
    ];
    for (k, v) in props {
        msi_exec_sql(db, &format!("INSERT INTO `Property` (`Property`, `Value`) VALUES ('{}', '{}')", sql_quote(k), sql_quote(v)))?;
    }
    let dirs = [
        ("TARGETDIR", "NULL", "SourceDir"),
        ("LocalAppDataFolder", "'TARGETDIR'", "."),
        ("ProgramsDir", "'LocalAppDataFolder'", "Programs"),
        ("INSTALLDIR", "'ProgramsDir'", "saerun~1|SAE_Runner"),
        ("ProgramMenuFolder", "'TARGETDIR'", "."),
        ("AppMenuDir", "'ProgramMenuFolder'", "saemn~1|stackC SAE Runner"),
    ];
    for (dir, par, def) in dirs {
        msi_exec_sql(db, &format!("INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES ('{}', {}, '{}')", dir, par, def))?;
    }
    msi_exec_sql(db, "INSERT INTO `Feature` (`Feature`, `Feature_Parent`, `Title`, `Description`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES ('MainFeature', NULL, 'SAE Library & Auto-Updater', 'Consolidated offline SAE/SAI library UI, sandboxed runtime, and automatic workspace updater', 2, 1, 'INSTALLDIR', 0)")?;
    Ok(())
}

fn msi_write_sequences_and_summary(
    db: msi_ffi::MsiHandle,
    version: &str,
    upgrade_code: &str,
    package_code: &str,
    cab_path: &Path,
) -> Result<(), String> {
    msi_exec_sql(db, &format!("INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES ('{}', '0.0.0', '{}', NULL, 768, NULL, 'OLD_VERSION_FOUND')", upgrade_code, version))?;
    msi_exec_sql(db, &format!("INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES ('{}', '{}', NULL, NULL, 2, NULL, 'NEWER_VERSION_FOUND')", upgrade_code, version))?;
    msi_exec_sql(db, "INSERT INTO `LaunchCondition` (`Condition`, `Description`) VALUES ('VersionNT64 >= 603', 'SAE Runner requires 64-bit Windows 8.1 / 10 / 11 or newer.')")?;
    msi_exec_sql(db, "INSERT INTO `LaunchCondition` (`Condition`, `Description`) VALUES ('NOT NEWER_VERSION_FOUND', 'A newer version of SAE Runner is already installed.')")?;
    // Type 82 = sync EXE from File table + ignore rc; Type 210 = async EXE from File table + no wait
    msi_exec_sql(db, "INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES ('StopSaeUpdaterDaemon', 82, 'File_Updater', '--stop-daemon')")?;
    msi_exec_sql(db, "INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES ('InitialSaeSync', 82, 'File_Updater', '--sync-now --no-self-update')")?;
    msi_exec_sql(db, "INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES ('LaunchSaeUpdaterDaemon', 210, 'File_Updater', '--daemon')")?;

    let exec_seq = [
        ("FindRelatedProducts", "NULL", 100), ("LaunchConditions", "NULL", 400),
        ("ValidateProductID", "NULL", 700), ("CostInitialize", "NULL", 800),
        ("FileCost", "NULL", 900), ("CostFinalize", "NULL", 1000),
        ("InstallValidate", "NULL", 1400), ("InstallInitialize", "NULL", 1500),
        ("RemoveExistingProducts", "NULL", 1525), ("StopSaeUpdaterDaemon", "'Installed'", 1350),
        ("ProcessComponents", "NULL", 1600), ("UnpublishFeatures", "NULL", 1800),
        ("RemoveRegistryValues", "NULL", 2600), ("RemoveShortcuts", "NULL", 3200),
        ("RemoveFiles", "NULL", 3500), ("RemoveFolders", "NULL", 3600),
        ("CreateFolders", "NULL", 3700), ("InstallFiles", "NULL", 4000),
        ("CreateShortcuts", "NULL", 4500), ("WriteRegistryValues", "NULL", 5000),
        ("RegisterUser", "NULL", 6000), ("RegisterProduct", "NULL", 6100),
        ("PublishFeatures", "NULL", 6300), ("PublishProduct", "NULL", 6400),
        ("InstallFinalize", "NULL", 6600), ("InitialSaeSync", "'NOT REMOVE~=\"ALL\"'", 6640),
        ("LaunchSaeUpdaterDaemon", "'NOT REMOVE~=\"ALL\"'", 6650),
    ];
    for (act, cond, seq) in exec_seq {
        msi_exec_sql(db, &format!("INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', {}, {})", act, cond, seq))?;
    }
    for (act, seq) in [("FindRelatedProducts", 100), ("CostInitialize", 800), ("FileCost", 900), ("CostFinalize", 1000), ("ExecuteAction", 1300)] {
        msi_exec_sql(db, &format!("INSERT INTO `InstallUISequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', NULL, {})", act, seq))?;
    }
    for (act, seq) in [("CostInitialize", 800), ("FileCost", 900), ("CostFinalize", 1000), ("InstallValidate", 1400), ("InstallInitialize", 1500), ("InstallFiles", 4000), ("InstallFinalize", 6600)] {
        msi_exec_sql(db, &format!("INSERT INTO `AdminExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ('{}', NULL, {})", act, seq))?;
    }
    msi_insert_stream(db, "saerun.cab", cab_path)?;

    let mut si: msi_ffi::MsiHandle = 0;
    let rc_si = unsafe { msi_ffi::MsiGetSummaryInformationW(db, std::ptr::null(), 14, &mut si) };
    if rc_si != 0 || si == 0 {
        return Err(format!("MsiGetSummaryInformationW failed rc={}", rc_si));
    }
    let set_str = |pid: u32, s: &str| -> Result<(), String> {
        let w = msi_ffi::to_wide(s);
        let r = unsafe { msi_ffi::MsiSummaryInfoSetPropertyW(si, pid, msi_ffi::VT_LPSTR, 0, std::ptr::null(), w.as_ptr()) };
        if r != 0 { Err(format!("SummaryInfo str pid={} rc={}", pid, r)) } else { Ok(()) }
    };
    let set_i4 = |pid: u32, v: i32| -> Result<(), String> {
        let r = unsafe { msi_ffi::MsiSummaryInfoSetPropertyW(si, pid, msi_ffi::VT_I4, v, std::ptr::null(), std::ptr::null()) };
        if r != 0 { Err(format!("SummaryInfo int pid={} rc={}", pid, r)) } else { Ok(()) }
    };
    let si_res = (|| {
        set_str(msi_ffi::PID_TITLE, "stackC SAE/SAI Runner & Auto-Updater")?;
        set_str(msi_ffi::PID_SUBJECT, "SAE/SAI Runner System and Auto-Updater")?;
        set_str(msi_ffi::PID_AUTHOR, "stackC / EcstaticaHF")?;
        set_str(msi_ffi::PID_KEYWORDS, "Installer,MSI,SAE,SAI,stackC")?;
        set_str(msi_ffi::PID_COMMENTS, "Per-user offline SAE/SAI runner installer and automatic runner + game/demo updater")?;
        set_str(msi_ffi::PID_TEMPLATE, "x64;1033")?;
        set_str(msi_ffi::PID_REVNUMBER, package_code)?;
        set_i4(msi_ffi::PID_PAGECOUNT, 500)?;
        set_i4(msi_ffi::PID_WORDCOUNT, 10)?;
        set_str(msi_ffi::PID_APPNAME, "stackC build_sae_msi")?;
        set_i4(msi_ffi::PID_SECURITY, 2)?;
        let rp = unsafe { msi_ffi::MsiSummaryInfoPersist(si) };
        if rp != 0 { return Err(format!("MsiSummaryInfoPersist rc={}", rp)); }
        Ok(())
    })();
    unsafe { let _ = msi_ffi::MsiCloseHandle(si); }
    si_res
}

fn build_sae_msi_package(ws: &Path, out_msi: &Path, version: &str) -> Result<String, String> {
    let updater_src = resolve_newest_valid_pe(&runner_candidates(ws, "sae_updater.exe"))
        .ok_or_else(|| "missing valid sae_updater.exe (run cargo build --release --bins)".to_string())?;
    let runner_src = resolve_newest_valid_pe(&runner_candidates(ws, "sae_runner.exe"))
        .ok_or_else(|| "missing valid sae_runner.exe".to_string())?;
    let topruns_src = resolve_newest_valid_pe(&runner_candidates(ws, "sc_top_runs.exe"))
        .ok_or_else(|| "missing valid sc_top_runs.exe".to_string())?;

    let stage = ws
        .join("target")
        .join(format!("sae_msi_stage_{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage).map_err(|e| format!("stage_mkdir_err:{}", e))?;
    struct StageGuard(PathBuf);
    impl Drop for StageGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _stage_guard = StageGuard(stage.clone());
    if let Some(par) = out_msi.parent() {
        fs::create_dir_all(par).map_err(|e| format!("out_mkdir_err:{}", e))?;
    }

    let updater_stage = stage.join("sae_updater.exe");
    let runner_stage = stage.join("sae_runner.exe");
    let topruns_stage = stage.join("sc_top_runs.exe");

    fs::copy(&updater_src, &updater_stage).map_err(|e| format!("copy_updater_err:{}", e))?;
    fs::copy(&runner_src, &runner_stage).map_err(|e| format!("copy_runner_err:{}", e))?;
    fs::copy(&topruns_src, &topruns_stage).map_err(|e| format!("copy_topruns_err:{}", e))?;

    let updater_size = fs::metadata(&updater_stage).map(|m| m.len()).unwrap_or(0) as i32;
    let runner_size = fs::metadata(&runner_stage).map(|m| m.len()).unwrap_or(0) as i32;
    let topruns_size = fs::metadata(&topruns_stage).map(|m| m.len()).unwrap_or(0) as i32;

    let updater_sha = sae::sc_sha256_file(&updater_stage.to_string_lossy());
    let runner_sha = sae::sc_sha256_file(&runner_stage.to_string_lossy());
    let combo_seed = sae::sc_sha256_str(&format!("{}|{}|{}", version, updater_sha, runner_sha));

    let default_install_dir = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:\\Users\\Public"))
        .join("Programs")
        .join("SAE_Runner");
    let cfg = default_config_for_dir(&default_install_dir, ws);
    let cfg_stage = stage.join("sae_updater_config.txt");
    fs::write(&cfg_stage, format_config_text(&cfg)).map_err(|e| format!("write_cfg_err:{}", e))?;
    let cfg_size = fs::metadata(&cfg_stage).map(|m| m.len()).unwrap_or(0) as i32;

    let readme_txt = format!(
        "stackC SAE Library & Offline Auto-Updater v{}\r\n\
========================================================\r\n\
\r\n\
1. Linked Workspace: {}\r\n\
2. SAE Library Directory: {}\r\n\
3. Installed Binaries: sae_updater.exe (Consolidated Library GUI + Auto-Updater), sae_runner.exe, sc_top_runs.exe\r\n\
4. Synchronized Targets: both %LOCALAPPDATA%\\Programs\\SAE_Runner and %USERPROFILE%\\sae_lib\\medium\\base_exs\\\r\n\
5. Automatic App & Weekly Digest Sync: monitors workspace games/*.sai, examples/*.sai, and DEEP_CALC_WEEKLY_UPDATE.txt.\r\n\
6. Offline-Only: Zero network sockets; safe to run when internet is disconnected.\r\n\
\r\n\
Commands:\r\n\
  sae_updater.exe           (Open consolidated SAE Library & Auto-Updater UI)\r\n\
  sae_updater.exe --status\r\n\
  sae_updater.exe --sync-now\r\n\
  sae_updater.exe --check\r\n\
  sae_updater.exe --stop-daemon\r\n\
  sae_runner.exe --smoke-test\r\n",
        version,
        cfg.workspace.display(),
        cfg.sae_lib_dir.display()
    );
    let readme_stage = stage.join("README_SAE_INSTALLER.txt");
    fs::write(&readme_stage, readme_txt).map_err(|e| format!("write_readme_err:{}", e))?;
    let readme_size = fs::metadata(&readme_stage).map(|m| m.len()).unwrap_or(0) as i32;

    let status_cmd = "@echo off\r\n\"%~dp0sae_updater.exe\" --status\r\npause\r\n";
    let status_cmd_stage = stage.join("sae_updater_status.cmd");
    fs::write(&status_cmd_stage, status_cmd).map_err(|e| format!("write_status_cmd_err:{}", e))?;
    let status_cmd_size = fs::metadata(&status_cmd_stage).map(|m| m.len()).unwrap_or(0) as i32;

    let sync_cmd = "@echo off\r\n\"%~dp0sae_updater.exe\" --sync-now\r\npause\r\n";
    let sync_cmd_stage = stage.join("sae_sync_now.cmd");
    fs::write(&sync_cmd_stage, sync_cmd).map_err(|e| format!("write_sync_cmd_err:{}", e))?;
    let sync_cmd_size = fs::metadata(&sync_cmd_stage).map(|m| m.len()).unwrap_or(0) as i32;

    let ico_bytes = encode_ico_32x32(&generate_sae_icon_rgba(SaeTrayState::Synced));
    let ico_stage = stage.join("AppIcon.ico");
    fs::write(&ico_stage, ico_bytes).map_err(|e| format!("write_ico_err:{}", e))?;

    let cab_path = stage.join("saerun.cab");
    let ddf_path = stage.join("saerun.ddf");
    let ddf_content = "\
.OPTION EXPLICIT\r\n\
.Set CabinetNameTemplate=saerun.cab\r\n\
.Set DiskDirectoryTemplate=.\r\n\
.Set DiskDirectory1=.\r\n\
.Set CompressionType=LZX\r\n\
.Set CompressionMemory=21\r\n\
.Set Cabinet=ON\r\n\
.Set Compress=ON\r\n\
.Set MaxDiskSize=0\r\n\
\"sae_updater.exe\" File_Updater\r\n\
\"sae_runner.exe\" File_Runner\r\n\
\"sc_top_runs.exe\" File_TopRuns\r\n\
\"sae_updater_config.txt\" File_Cfg\r\n\
\"README_SAE_INSTALLER.txt\" File_Readme\r\n\
\"sae_updater_status.cmd\" File_StatusCmd\r\n\
\"sae_sync_now.cmd\" File_SyncCmd\r\n";
    fs::write(&ddf_path, ddf_content).map_err(|e| format!("write_ddf_err:{}", e))?;

    let mut mc_cmd = Command::new("makecab.exe");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        mc_cmd.creation_flags(0x0800_0000);
    }
    let mc_out = mc_cmd
        .current_dir(&stage)
        .args(["/F", "saerun.ddf"])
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

    let populate = || -> Result<(), String> {
        let upgrade_code = "{B8F24E10-7C39-4E8A-9D12-5A6C3F018E42}";
        let product_code = deterministic_guid(&format!("SAE_PROD_{}", version), &combo_seed);
        let package_code = deterministic_guid(&format!("SAE_PKG_{}", now_epoch_secs()), &combo_seed);
        msi_create_tables_and_props(db, version, upgrade_code, &product_code)?;

        let comp_specs = [
            ("CompUpdater", "INSTALLDIR", "RegCompUpdater"),
            ("CompRunner", "INSTALLDIR", "RegCompRunner"),
            ("CompTopRuns", "INSTALLDIR", "RegCompTopRuns"),
            ("CompConfig", "INSTALLDIR", "RegCompConfig"),
            ("CompAssoc", "INSTALLDIR", "RegCompAssoc"),
            ("CompAutoStart", "INSTALLDIR", "RegAutoRun"),
            ("CompShortcut", "AppMenuDir", "RegCompShortcut"),
        ];
        for (cid, dir, kp) in comp_specs {
            let guid = deterministic_guid(cid, upgrade_code);
            msi_exec_sql(
                db,
                &format!(
                    "INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `Condition`, `KeyPath`) VALUES ('{}', '{}', '{}', 260, NULL, '{}')",
                    cid, guid, dir, kp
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
            ("File_Updater", "CompUpdater", "saeup~1.exe|sae_updater.exe", updater_size, 1),
            ("File_Runner", "CompRunner", "saeru~1.exe|sae_runner.exe", runner_size, 2),
            ("File_TopRuns", "CompTopRuns", "sctop~1.exe|sc_top_runs.exe", topruns_size, 3),
            ("File_Cfg", "CompConfig", "saecf~1.txt|sae_updater_config.txt", cfg_size, 4),
            ("File_Readme", "CompConfig", "READM~1.TXT|README_SAE_INSTALLER.txt", readme_size, 5),
            ("File_StatusCmd", "CompConfig", "saest~1.cmd|sae_updater_status.cmd", status_cmd_size, 6),
            ("File_SyncCmd", "CompConfig", "saesy~1.cmd|sae_sync_now.cmd", sync_cmd_size, 7),
        ];
        for (fk, comp, fname, sz, seq) in files {
            msi_exec_sql(
                db,
                &format!(
                    "INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Attributes`, `Sequence`) VALUES ('{}', '{}', '{}', {}, NULL, NULL, 16384, {})",
                    fk, comp, fname, sz, seq
                ),
            )?;
        }

        msi_exec_sql(
            db,
            "INSERT INTO `Media` (`DiskId`, `LastSequence`, `DiskPrompt`, `Cabinet`, `VolumeLabel`, `Source`) VALUES (1, 7, NULL, '#saerun.cab', NULL, NULL)",
        )?;

        let regs: [(&str, i32, &str, Option<&str>, &str, &str); 13] = [
            ("RegCompUpdater", 1, "Software\\stackC\\SAERunner", Some("InstallDir"), "[INSTALLDIR]", "CompUpdater"),
            ("RegCompRunner", 1, "Software\\stackC\\SAERunner", Some("RunnerInstalled"), "1", "CompRunner"),
            ("RegCompTopRuns", 1, "Software\\stackC\\SAERunner", Some("TopRunsInstalled"), "1", "CompTopRuns"),
            ("RegCompConfig", 1, "Software\\stackC\\SAERunner", Some("ConfigInstalled"), "1", "CompConfig"),
            ("RegCompAssoc", 1, "Software\\stackC\\SAERunner", Some("AssocRegistered"), "1", "CompAssoc"),
            ("RegExtSae", 1, "Software\\Classes\\.sae", None, "StackC.SAEFile", "CompAssoc"),
            ("RegExtSai", 1, "Software\\Classes\\.sai", None, "StackC.SAIFile", "CompAssoc"),
            ("RegProgSae", 1, "Software\\Classes\\StackC.SAEFile", None, "stackC Safe Standalone Executable (.sae)", "CompAssoc"),
            ("RegProgSai", 1, "Software\\Classes\\StackC.SAIFile", None, "stackC Safe Application Installer (.sai)", "CompAssoc"),
            ("RegCmdSae", 1, "Software\\Classes\\StackC.SAEFile\\shell\\open\\command", None, "\"[INSTALLDIR]sae_runner.exe\" \"%1\"", "CompAssoc"),
            ("RegCmdSai", 1, "Software\\Classes\\StackC.SAIFile\\shell\\open\\command", None, "\"[INSTALLDIR]sae_runner.exe\" \"%1\"", "CompAssoc"),
            ("RegAutoRun", 1, "Software\\Microsoft\\Windows\\CurrentVersion\\Run", Some("StackCSaeAutoUpdater"), "\"[INSTALLDIR]sae_updater.exe\" --daemon", "CompAutoStart"),
            ("RegCompShortcut", 1, "Software\\stackC\\SAERunner", Some("MenuInstalled"), "1", "CompShortcut"),
        ];
        for (rk, root, key, name_opt, val, comp) in regs {
            let name_sql = match name_opt {
                Some(n) => format!("'{}'", sql_quote(n)),
                None => "NULL".to_string(),
            };
            msi_exec_sql(
                db,
                &format!(
                    "INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES ('{}', {}, '{}', {}, '{}', '{}')",
                    rk,
                    root,
                    sql_quote(key),
                    name_sql,
                    sql_quote(val),
                    comp
                ),
            )?;
        }

        let shortcuts = [
            ("ShortcutLibrary", "saefe~1|SAE Library & Auto-Updater", "[INSTALLDIR]sae_updater.exe", "NULL", "Open the consolidated stackC SAE Library & Offline Auto-Updater"),
            ("ShortcutSync", "saesy~1|SAE Sync Updates Now", "[INSTALLDIR]sae_sync_now.cmd", "NULL", "Immediately synchronize updated runners, games, and demos"),
            ("ShortcutStatus", "saest~1|SAE Auto-Updater Status", "[INSTALLDIR]sae_updater_status.cmd", "NULL", "Inspect SAE/SAI Auto-Updater status and tracked versions"),
        ];
        for (sid, name, target, args, desc) in shortcuts {
            msi_exec_sql(
                db,
                &format!(
                    "INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ('{}', 'AppMenuDir', '{}', 'CompShortcut', '{}', {}, '{}', 0, 'AppIcon.ico', 0, 1, 'INSTALLDIR')",
                    sid, name, target, args, desc
                ),
            )?;
        }

        let rem_files = [
            ("RemLegacyFrontEnd", "CompUpdater", "'sae_runner_front_end.exe'", "INSTALLDIR"),
            ("RemPrevExe", "CompUpdater", "'*.prev.exe'", "INSTALLDIR"),
            ("RemNewExe", "CompUpdater", "'*.new.exe'", "INSTALLDIR"),
            ("RemLog", "CompUpdater", "'sae_updater.log'", "INSTALLDIR"),
            ("RemStop", "CompUpdater", "'sae_updater.stop'", "INSTALLDIR"),
            ("RemTrayState", "CompUpdater", "'sae_updater_tray.state'", "INSTALLDIR"),
            ("RemStateTxt", "CompUpdater", "'sae_updater_state.txt'", "INSTALLDIR"),
            ("RemStatusTxt", "CompUpdater", "'sae_updater_status.txt'", "INSTALLDIR"),
            ("RemMenuDir", "CompShortcut", "NULL", "AppMenuDir"),
            ("RemInstallDir", "CompUpdater", "NULL", "INSTALLDIR"),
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

        {
            let wq = msi_ffi::to_wide("INSERT INTO `Icon` (`Name`, `Data`) VALUES (?, ?)");
            let mut view: msi_ffi::MsiHandle = 0;
            let rc = unsafe { msi_ffi::MsiDatabaseOpenViewW(db, wq.as_ptr(), &mut view) };
            if rc != 0 {
                return Err(format!("open Icon view failed rc={}", rc));
            }
            let rec = unsafe { msi_ffi::MsiCreateRecord(2) };
            if rec == 0 {
                unsafe {
                    let _ = msi_ffi::MsiViewClose(view);
                    let _ = msi_ffi::MsiCloseHandle(view);
                }
                return Err("MsiCreateRecord(2) failed".into());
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
        }

        msi_write_sequences_and_summary(db, version, upgrade_code, &package_code, &cab_path)?;

        let rc_c = unsafe { msi_ffi::MsiDatabaseCommit(db) };
        if rc_c != 0 {
            return Err(format!("MsiDatabaseCommit rc={}", rc_c));
        }
        Ok(())
    };

    let res = populate();
    unsafe {
        let _ = msi_ffi::MsiCloseHandle(db);
    }
    let _ = fs::remove_dir_all(&stage);
    res?;

    let msi_size = fs::metadata(out_msi).map(|m| m.len()).unwrap_or(0);
    let msi_sha = sae::sc_sha256_file(&out_msi.to_string_lossy());
    Ok(format!(
        "MSI_BUILD_OK|path={}|version={}|size={}|cab_size={}|product_code={}|sha256={}",
        out_msi.display(),
        version,
        msi_size,
        cab_size,
        deterministic_guid(&format!("SAE_PROD_{}", version), &combo_seed),
        msi_sha
    ))
}

#[cfg(windows)]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut ws = resolve_default_workspace();
    let mut out_msi: Option<PathBuf> = None;
    let mut version = "1.2.0".to_string();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--workspace" if i + 1 < args.len() => {
                i += 1;
                ws = PathBuf::from(&args[i]);
            }
            "--output" if i + 1 < args.len() => {
                i += 1;
                out_msi = Some(PathBuf::from(&args[i]));
            }
            "--version" if i + 1 < args.len() => {
                i += 1;
                version = args[i].clone();
            }
            _ => {}
        }
        i += 1;
    }

    let out_path = out_msi.unwrap_or_else(|| ws.join("installer").join("sae_sai_installer.msi"));
    match build_sae_msi_package(&ws, &out_path, &version) {
        Ok(msg) => {
            println!("{}", msg);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("MSI_BUILD_ERR|{}", e);
            ExitCode::from(1)
        }
    }
}

#[cfg(not(windows))]
fn main() -> ExitCode {
    eprintln!("build_sae_msi requires Windows msi.dll and makecab.exe");
    ExitCode::from(1)
}
