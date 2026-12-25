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
}
