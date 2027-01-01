//! Embeds Windows PE VERSIONINFO ("HyperWin Governor") and application icon into `hyperwin_governor.exe`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_windows_rc_exe() -> Option<PathBuf> {
    let sdk_bin = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if sdk_bin.is_dir() {
        if let Ok(rd) = fs::read_dir(sdk_bin) {
            let mut dirs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for d in dirs.into_iter().rev() {
                let cand = d.join("x64").join("rc.exe");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    Some(PathBuf::from("rc.exe"))
}

fn main() {
    println!("cargo:rerun-if-changed=../../installer_hyperwin/HyperWin_Governor.ico");
    println!("cargo:rerun-if-changed=build.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let Ok(out_dir) = env::var("OUT_DIR") else {
        return;
    };
    let out_path = PathBuf::from(&out_dir);
    let ico_path = Path::new("../../installer_hyperwin").join("HyperWin_Governor.ico");
    let mut rc_body = String::new();
    if ico_path.is_file() {
        let abs_ico = fs::canonicalize(&ico_path).unwrap_or(ico_path);
        let raw_s = abs_ico.to_string_lossy();
        let clean_s = raw_s.strip_prefix(r"\\?\").unwrap_or(&raw_s);
        let escaped = clean_s.replace('\\', "\\\\");
        rc_body.push_str(&format!("1 ICON \"{}\"\n\n", escaped));
    }

    rc_body.push_str(
        r#"1 VERSIONINFO
FILEVERSION 3,3,0,0
PRODUCTVERSION 3,3,0,0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "HyperWin Governor / stackC Project\0"
            VALUE "FileDescription", "HyperWin Governor\0"
            VALUE "FileVersion", "3.3.0.0\0"
            VALUE "InternalName", "HyperWin Governor\0"
            VALUE "OriginalFilename", "hyperwin_governor.exe\0"
            VALUE "ProductName", "HyperWin Governor\0"
            VALUE "ProductVersion", "3.3.0.0\0"
            VALUE "Comments", "HyperWin Governor 3.3 Extreme SIMD Math, LLVM 22/rust-lld Compiler, Data/DB SoA+BalTrit64, Browser Turbo & Blender/UE5 Daemon\0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#,
    );

    let rc_file = out_path.join("hyperwin_governor.rc");
    let res_file = out_path.join("hyperwin_governor.res");
    if fs::write(&rc_file, rc_body.as_bytes()).is_err() {
        return;
    }

    let Some(rc_exe) = find_windows_rc_exe() else {
        return;
    };
    let status = Command::new(&rc_exe)
        .arg("/nologo")
        .arg("/fo")
        .arg(&res_file)
        .arg(&rc_file)
        .status();
    if status.is_ok_and(|s| s.success()) && res_file.is_file() {
        println!("cargo:rustc-link-arg-bin=hyperwin_governor={}", res_file.display());
    }

    // --- HyperCutout v1.6.0 PE Icon + VERSIONINFO + Hardened Per-Monitor-V2 DPI Manifest ---
    println!("cargo:rerun-if-changed=../../installer_hyper_cutout/HyperCutout.ico");
    let hc_ico = Path::new("../../installer_hyper_cutout").join("HyperCutout.ico");
    let hc_manifest = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0" xmlns:asmv3="urn:schemas-microsoft-com:asm.v3">
  <assemblyIdentity version="1.6.0.0" processorArchitecture="amd64" name="HyperCutout.Studio" type="win32"/>
  <description>HyperCutout Studio v1.6</description>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
    </application>
  </compatibility>
  <asmv3:application>
    <asmv3:windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/PM</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>
      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
      <activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings">UTF-8</activeCodePage>
    </asmv3:windowsSettings>
  </asmv3:application>
  <dependency>
    <dependentAssembly>
      <assemblyIdentity type="win32" name="Microsoft.Windows.Common-Controls" version="6.0.0.0" processorArchitecture="*" publicKeyToken="6595b64144ccf1df" language="*"/>
    </dependentAssembly>
  </dependency>
</assembly>
"#;
    let manifest_file = out_path.join("hyper_cutout.manifest");
    if fs::write(&manifest_file, hc_manifest.as_bytes()).is_ok() {
        let mut hc_rc = String::new();
        if hc_ico.is_file() {
            let abs_ico = fs::canonicalize(&hc_ico).unwrap_or(hc_ico);
            let raw_s = abs_ico.to_string_lossy();
            let clean_s = raw_s.strip_prefix(r"\\?\").unwrap_or(&raw_s);
            let escaped = clean_s.replace('\\', "\\\\");
            hc_rc.push_str(&format!("1 ICON \"{}\"\n", escaped));
        }
        let abs_mf = fs::canonicalize(&manifest_file).unwrap_or(manifest_file.clone());
        let mf_raw = abs_mf.to_string_lossy();
        let mf_clean = mf_raw.strip_prefix(r"\\?\").unwrap_or(&mf_raw);
        let mf_esc = mf_clean.replace('\\', "\\\\");
        hc_rc.push_str(&format!("1 24 \"{}\"\n\n", mf_esc));
        hc_rc.push_str(
            r#"1 VERSIONINFO
FILEVERSION 1,6,0,0
PRODUCTVERSION 1,6,0,0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "stackC / HyperCutout\0"
            VALUE "FileDescription", "HyperCutout Studio & Encoder\0"
            VALUE "FileVersion", "1.6.0.0\0"
            VALUE "InternalName", "hyper_cutout\0"
            VALUE "OriginalFilename", "hyper_cutout.exe\0"
            VALUE "ProductName", "HyperCutout\0"
            VALUE "ProductVersion", "1.6.0.0\0"
            VALUE "Comments", "HyperCutout v1.6.0 Forensic Audit Hardening: Pascal/Maxwell sm_50 PTX, Multi-GPU CUDA/DXGI, Zero-Leak COM/ORT/NVENC, True 1-Frame HW Encoder Verify, Audio Mix & Win10/11 Long-Path UTF-8 Studio\0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#,
        );
        let hc_rc_file = out_path.join("hyper_cutout.rc");
        let hc_res_file = out_path.join("hyper_cutout.res");
        if fs::write(&hc_rc_file, hc_rc.as_bytes()).is_ok() {
            let st2 = Command::new(&rc_exe)
                .arg("/nologo")
                .arg("/fo")
                .arg(&hc_res_file)
                .arg(&hc_rc_file)
                .status();
            if st2.is_ok_and(|s| s.success()) && hc_res_file.is_file() {
                println!("cargo:rustc-link-arg-bin=hyper_cutout={}", hc_res_file.display());
            }
        }
    }
}
